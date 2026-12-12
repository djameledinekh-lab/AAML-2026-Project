`timescale 1ns / 1ps
//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : npu_ew.v  (elementwise engine; instantiated by NPU.v, shares its  //
//                     AXI reader and writer with the GEMM datapath)          //
//----------------------------------------------------------------------------//
// WHAT IT COMPUTES                                                           //
//   One EW RUN computes a quantized binary elementwise operator over a       //
//   rows x cols int8 output, bit-exact with TFLite Micro's int8 kernels:     //
//                                                                            //
//     out[e] = clamp( MBQM( comb( T1[x_e], T2[y_e] ), o_mult, o_shift )      //
//                     + zp,  act_min, act_max )          e = r * cols + c    //
//                                                                            //
//   T1 and T2 are 256-entry int32 tables indexed by the int8 input byte:     //
//     ADD, SUB, SQD : T[v] = MBQM( (v + off) << lshift, in_mult, in_shift )  //
//                     (TFLite's per-input rescale, which depends on one      //
//                      int8 value only, so 256 entries cover every input)    //
//     MUL           : T[v] = v + off                                         //
//   comb: ADD t1 + t2 | SUB t1 - t2 | MUL t1 * t2 | SQD (t1 - t2)^2          //
//   These are exactly AddFunc (integer_ops/add.h), SubElementwise           //
//   (reference/sub.h), MulElementwise (integer_ops/mul.h) and               //
//   SquaredDifference (micro/kernels/squared_difference.cc).                 //
//                                                                            //
// BROADCASTING (the shapes BERT-Medium uses)                                 //
//   Each input has a mode that says which element feeds output (r, c):       //
//     FULL   x[r*cols + c]  (same shape as the output; streamed in chunks)   //
//     ROW    x[c]           (a [cols] vector repeated on every row)          //
//     COL    x[r]           (a [rows, 1] column repeated along each row)     //
//     SCAL   x[0]           (a single value)                                 //
//   ROW/COL/SCAL inputs are loaded once into the input's buffer (<= 4 KiB).  //
//                                                                            //
// HOW (three cooperating state machines, all started by `go`)                //
//   TABLE BUILD (TB): fills T1 then T2. For ADD/SUB/SQD the 256 values of    //
//     each table go through this engine's own requantiser (the same MBQM     //
//     pipeline as the output), so the CPU computes no table. MUL tables are  //
//     written directly (v + off).                                            //
//   FETCH (EF): requests the broadcast vectors, then the FULL inputs in      //
//     chunks of 2048 bytes into one half of the double-buffered input        //
//     buffers while the compute side works on the other half.               //
//   COMPUTE (EC): once the tables, vectors and a chunk are ready, issues one //
//     element per cycle into a fixed pipeline:                               //
//       P0 buffer read address  -> P1 byte select, table address             //
//       -> P2 table values, add/sub/difference -> P3 multiply (one DSP48)    //
//       -> P4 select -> requantiser (7 stages) -> packer                     //
//     The packer collects 16 output bytes and pushes one 16-byte segment to  //
//     the writer (strobes cut the last, partial segment).                    //
//   ROW SUMS: every output byte is also added (as int8) to a running sum of  //
//     its output row; at the row's last column the sum is stored in the     //
//     row-sum RAM (1024 x int32, row r at address r mod 1024). The CPU reads //
//     it with the SUMRD instruction (NPU.v): a following MEAN over the last  //
//     axis of this output then needs no pass over the data.                 //
//                                                                            //
// SOFTWARE CONTRACT (checked by the driver, npu_driver.cc)                   //
//   x_addr, y_addr multiples of 4; o_addr multiple of 16; ROW/COL vector     //
//   length <= 4096; rows * cols >= 1; ADD/SUB/SQD shifts <= 0. Coherence as  //
//   for the GEMM (D-cache written back before, output lines invalidated      //
//   after).                                                                  //
//                                                                            //
// Tested by: sim/tb_npu.cpp (random shapes, modes, operators and parameters  //
// against a C++ model that uses TFLM's MultiplyByQuantizedMultiplier).       //
//============================================================================//
module npu_ew (
    input             clk,
    input             rst_n,               // asynchronous, active low (control)
    input             go,                  // one-cycle pulse: EW RUN starts
    output reg        done,                // one-cycle pulse: every byte is in DDR3

    // ---------------- configuration (stable during the RUN) ----------------
    input      [31:0] x_addr,              // input 1 (byte address, 4-aligned)
    input      [31:0] y_addr,              // input 2 (byte address, 4-aligned)
    input      [31:0] o_addr,              // output  (byte address, 16-aligned)
    input      [15:0] rows,                // output rows
    input      [15:0] cols,                // output columns
    input      [ 1:0] op,                  // 0 ADD, 1 SUB, 2 MUL, 3 SQD
    input      [ 1:0] xmode,               // 0 FULL, 1 ROW, 2 COL, 3 SCAL
    input      [ 1:0] ymode,
    input      [ 4:0] lshift,              // left shift of the table input
    input      [31:0] x_off,               // input offsets (-zero point)
    input      [31:0] y_off,
    input      [31:0] x_mult,              // table multipliers / shifts
    input      [ 7:0] x_shift,
    input      [31:0] y_mult,
    input      [ 7:0] y_shift,
    input      [31:0] o_mult,              // output requantisation
    input      [ 7:0] o_shift,
    input      [31:0] zp,
    input      [31:0] act_min,
    input      [31:0] act_max,

    // ---------------- reader request port (to npu_reader via NPU.v) --------
    output reg        rq_valid,
    input             rq_ready,
    output reg [31:0] rq_addr,
    output reg [15:0] rq_rw,               // words (one row, contiguous)
    output reg [ 3:0] rq_dest,

    // ---------------- labelled read beats -----------------------------------
    input             bo_valid,
    input      [ 3:0] bo_dest,
    input      [15:0] bo_kw,               // word index inside the stream
    input      [31:0] bo_data,
    input             sd_valid,            // a stream has completed
    input      [ 3:0] sd_dest,
    input             rd_idle,

    // ---------------- writer queue port -------------------------------------
    output            wq_valid,
    output     [31:0] wq_addr,
    output    [127:0] wq_data,
    output     [15:0] wq_strb,
    input      [ 3:0] wq_count,
    input             wr_idle,

    output            busy,                // an element was issued this cycle

    // ---------------- row sums (read port for NPU.v's SUMRD) ----------------
    input      [ 9:0] sum_raddr,           // row index (sampled every cycle)
    output     [31:0] sum_rdata            // its sum, one cycle later
);
    //========================================================================
    // Constants
    //========================================================================
    localparam [1:0] OP_ADD = 2'd0, OP_SUB = 2'd1, OP_MUL = 2'd2, OP_SQD = 2'd3;
    localparam [1:0] M_FULL = 2'd0, M_ROW = 2'd1, M_COL = 2'd2, M_SCAL = 2'd3;
    // Reader destination tags of this engine (the GEMM uses 0..4).
    localparam [3:0] D_EX0 = 4'd8,  D_EX1 = 4'd9,      // x chunk -> half 0 / 1
                     D_EY0 = 4'd10, D_EY1 = 4'd11,     // y chunk -> half 0 / 1
                     D_EXV = 4'd12, D_EYV = 4'd13;     // broadcast vectors
    localparam [1:0] ST_EMPTY = 2'd0, ST_LOADING = 2'd1, ST_FULL = 2'd2;

    //========================================================================
    // Values derived once per RUN (registered on go; the state machines
    // start one cycle later, on go_d, and only read the registered copies)
    //========================================================================
    reg        go_d;
    reg [31:0] r_n;                        // elements = rows * cols
    reg [15:0] r_nchunks;                  // ceil(n / 2048)
    reg [10:0] r_last_m1;                  // (length of the last chunk) - 1
    reg [15:0] r_xv_words, r_yv_words;     // words of the broadcast vectors
    wire [31:0] n_w = rows * cols;         // used on the go cycle only
    // length of a broadcast vector in bytes: ROW -> cols, COL -> rows, SCAL -> 1
    wire [15:0] xv_len = (xmode == M_ROW) ? cols : (xmode == M_COL) ? rows : 16'd1;
    wire [15:0] yv_len = (ymode == M_ROW) ? cols : (ymode == M_COL) ? rows : 16'd1;
    always @(posedge clk) begin
        if (go) begin
            r_n        <= n_w;
            r_nchunks  <= (n_w + 32'd2047) >> 11;
            r_last_m1  <= n_w[10:0] - 11'd1;              // (n - 1) mod 2048
            r_xv_words <= (xv_len + 16'd3) >> 2;
            r_yv_words <= (yv_len + 16'd3) >> 2;
        end
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) go_d <= 1'b0;
        else        go_d <= go;
    end

    //========================================================================
    // Input buffers: 1024 words each. FULL inputs use two halves of 512 words
    // (2048 bytes) as a double buffer; ROW/COL/SCAL inputs keep their whole
    // vector (up to 4096 bytes) from word 0.
    //========================================================================
    wire        xb_we = bo_valid && (bo_dest == D_EX0 || bo_dest == D_EX1 || bo_dest == D_EXV);
    wire        yb_we = bo_valid && (bo_dest == D_EY0 || bo_dest == D_EY1 || bo_dest == D_EYV);
    // write address: half bit (bit 9) for chunks, plain word index for vectors
    wire [9:0]  xb_wa = (bo_dest == D_EXV) ? bo_kw[9:0] : {(bo_dest == D_EX1), bo_kw[8:0]};
    wire [9:0]  yb_wa = (bo_dest == D_EYV) ? bo_kw[9:0] : {(bo_dest == D_EY1), bo_kw[8:0]};
    wire [11:0] x_ba, y_ba;                // byte addresses read at P0 (below)
    wire [31:0] xb_rd, yb_rd;              // words, valid at P1
    npu_sdp_ram #(.WIDTH(32), .DEPTH(1024), .AW(10)) u_xbuf (
        .clk(clk), .we(xb_we), .waddr(xb_wa), .wdata(bo_data),
        .raddr(x_ba[11:2]), .rdata(xb_rd));
    npu_sdp_ram #(.WIDTH(32), .DEPTH(1024), .AW(10)) u_ybuf (
        .clk(clk), .we(yb_we), .waddr(yb_wa), .wdata(bo_data),
        .raddr(y_ba[11:2]), .rdata(yb_rd));

    //========================================================================
    // Buffer state. hst[h] : EMPTY -> LOADING (fetch requested the chunk) ->
    // FULL (every FULL input of the chunk arrived) -> EMPTY (compute done).
    // hx_ok/hy_ok[h] : that input of half h is present (or not needed).
    // xv_ok/yv_ok    : broadcast vector present (or not needed).
    //========================================================================
    reg [1:0] hst [0:1];
    reg [1:0] hx_ok, hy_ok;
    reg       xv_ok, yv_ok;
    reg       ef_mark;                     // fetch: half ef_h starts loading
    reg       ef_h;                        // half the fetch side fills next
    reg       ec_rel;                      // compute: half ec_rel_h is free again
    reg       ec_rel_h;                    //   (ec_h has already moved on)
    reg       ec_h;                        // half the compute side reads
    integer   hh;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            hst[0] <= ST_EMPTY; hst[1] <= ST_EMPTY;
            hx_ok <= 2'b00; hy_ok <= 2'b00;
            xv_ok <= 1'b0;  yv_ok <= 1'b0;
        end else if (go_d) begin
            hst[0] <= ST_EMPTY; hst[1] <= ST_EMPTY;
            hx_ok <= 2'b00; hy_ok <= 2'b00;
            xv_ok <= (xmode == M_FULL);    // nothing to load for a FULL input
            yv_ok <= (ymode == M_FULL);
        end else begin
            for (hh = 0; hh < 2; hh = hh + 1) begin
                if (ef_mark && ef_h == hh) begin
                    hst[hh]   <= ST_LOADING;
                    hx_ok[hh] <= (xmode != M_FULL);       // only FULL inputs stream
                    hy_ok[hh] <= (ymode != M_FULL);
                end else begin
                    if (sd_valid && sd_dest == (hh ? D_EX1 : D_EX0)) hx_ok[hh] <= 1'b1;
                    if (sd_valid && sd_dest == (hh ? D_EY1 : D_EY0)) hy_ok[hh] <= 1'b1;
                    // FULL once both inputs of the chunk are in the buffers
                    if (hst[hh] == ST_LOADING && hx_ok[hh] && hy_ok[hh]) hst[hh] <= ST_FULL;
                    else if (ec_rel && ec_rel_h == hh)                   hst[hh] <= ST_EMPTY;
                end
            end
            if (sd_valid && sd_dest == D_EXV) xv_ok <= 1'b1;
            if (sd_valid && sd_dest == D_EYV) yv_ok <= 1'b1;
        end
    end

    //========================================================================
    // FETCH state machine: [x vector] [y vector] then, per chunk k,
    // wait for half k%2 to be EMPTY, mark it LOADING, request the x chunk
    // and the y chunk (FULL inputs only).
    //========================================================================
    localparam [2:0] EF_IDLE = 3'd0,       // nothing to fetch
                     EF_XV   = 3'd1,       // request the x broadcast vector
                     EF_YV   = 3'd2,       // request the y broadcast vector
                     EF_WAIT = 3'd3,       // wait for a free half
                     EF_X    = 3'd4,       // request x chunk k
                     EF_Y    = 3'd5;       // request y chunk k, then next chunk
    reg [2:0]  ef_state;
    reg [15:0] ef_k;                       // next chunk to fetch
    reg [31:0] ef_xa, ef_ya;               // DDR3 address of chunk k
    // words of chunk k: 512, or the rounded-up length of the last chunk
    wire [15:0] ef_words = (ef_k == r_nchunks - 16'd1) ? ({5'd0, r_last_m1} + 16'd4) >> 2
                                                       : 16'd512;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ef_state <= EF_IDLE;
            rq_valid <= 1'b0;
            rq_addr  <= 32'd0;
            rq_rw    <= 16'd0;
            rq_dest  <= 4'd0;
            ef_k     <= 16'd0;
            ef_xa    <= 32'd0;
            ef_ya    <= 32'd0;
            ef_h     <= 1'b0;
            ef_mark  <= 1'b0;
        end else begin
            ef_mark <= 1'b0;
            case (ef_state)
                EF_IDLE: if (go_d) begin
                    ef_k  <= 16'd0;
                    ef_xa <= x_addr;
                    ef_ya <= y_addr;
                    ef_h  <= 1'b0;
                    ef_state <= EF_XV;
                end
                // A request is held (rq_valid = 1) until the reader takes it
                // (rq_ready = 1 in the same cycle), then the next one follows.
                EF_XV: begin
                    if (xmode == M_FULL) ef_state <= EF_YV;
                    else if (!rq_valid) begin
                        rq_valid <= 1'b1; rq_addr <= x_addr;
                        rq_rw <= r_xv_words; rq_dest <= D_EXV;
                    end else if (rq_ready) begin
                        rq_valid <= 1'b0; ef_state <= EF_YV;
                    end
                end
                EF_YV: begin
                    if (ymode == M_FULL) ef_state <= EF_WAIT;
                    else if (!rq_valid) begin
                        rq_valid <= 1'b1; rq_addr <= y_addr;
                        rq_rw <= r_yv_words; rq_dest <= D_EYV;
                    end else if (rq_ready) begin
                        rq_valid <= 1'b0; ef_state <= EF_WAIT;
                    end
                end
                EF_WAIT: begin
                    if (ef_k == r_nchunks)              ef_state <= EF_IDLE;   // all fetched
                    else if (hst[ef_h] == ST_EMPTY && !ef_mark) begin
                        ef_mark  <= 1'b1;              // half ef_h -> LOADING
                        ef_state <= EF_X;
                    end
                end
                EF_X: begin
                    if (xmode != M_FULL) ef_state <= EF_Y;
                    else if (!rq_valid) begin
                        rq_valid <= 1'b1; rq_addr <= ef_xa;
                        rq_rw <= ef_words; rq_dest <= ef_h ? D_EX1 : D_EX0;
                    end else if (rq_ready) begin
                        rq_valid <= 1'b0; ef_state <= EF_Y;
                    end
                end
                EF_Y: begin
                    if (ymode != M_FULL || (rq_valid && rq_ready)) begin
                        rq_valid <= 1'b0;
                        ef_k  <= ef_k + 16'd1;          // chunk k fully requested
                        ef_xa <= ef_xa + 32'd2048;
                        ef_ya <= ef_ya + 32'd2048;
                        ef_h  <= ~ef_h;
                        ef_state <= EF_WAIT;
                    end else if (!rq_valid) begin
                        rq_valid <= 1'b1; rq_addr <= ef_ya;
                        rq_rw <= ef_words; rq_dest <= ef_h ? D_EY1 : D_EY0;
                    end
                end
                default: ef_state <= EF_IDLE;
            endcase
        end
    end

    //========================================================================
    // Tables T1, T2 (256 x int32 each), read by the element pipeline at P1.
    //========================================================================
    // Write ports: (t_we1/t_we2, t_wa, t_wd) carry requantiser results and the
    // MUL entries of T1; (m2_*) carry the MUL entries of T2, written in the
    // same cycle as the T1 entry with the same index.
    reg         t_we1, t_we2;
    reg  [ 7:0] t_wa;
    reg  [31:0] t_wd;
    reg         m2_we;
    reg  [ 7:0] m2_wa;
    reg  [31:0] m2_wd;
    wire        t2_we_m = m2_we | t_we2;
    wire [ 7:0] t2_wa_m = m2_we ? m2_wa : t_wa;
    wire [31:0] t2_wd_m = m2_we ? m2_wd : t_wd;
    wire [ 7:0] t1_ra, t2_ra;
    wire [31:0] t1_rd, t2_rd;
    npu_sdp_ram #(.WIDTH(32), .DEPTH(256), .AW(8)) u_t1 (
        .clk(clk), .we(t_we1), .waddr(t_wa), .wdata(t_wd), .raddr(t1_ra), .rdata(t1_rd));
    npu_sdp_ram #(.WIDTH(32), .DEPTH(256), .AW(8)) u_t2 (
        .clk(clk), .we(t2_we_m), .waddr(t2_wa_m), .wdata(t2_wd_m), .raddr(t2_ra), .rdata(t2_rd));

    //========================================================================
    // Requantiser (shared by table build and elements; never both at once).
    // Tag: [9] 1 = table entry, [8] which table, [7:0] entry index.
    //========================================================================
    reg         rqi_valid;                 // driven below (registered)
    reg  [31:0] rqi_acc;
    reg  [ 9:0] rqi_tag;
    wire        rqo_valid;
    wire [ 7:0] rqo_q;
    wire [31:0] rqo_raw;
    wire [ 9:0] rqo_tag;

    //========================================================================
    // TABLE BUILD state machine
    //========================================================================
    localparam [2:0] TB_IDLE = 3'd0,       // no RUN
                     TB_T1   = 3'd1,       // feed the 256 inputs of T1
                     TB_W1   = 3'd2,       // wait until they left the pipeline
                     TB_T2   = 3'd3,       // feed the 256 inputs of T2
                     TB_W2   = 3'd4,       // wait again
                     TB_MUL  = 3'd5,       // MUL: write v + off directly
                     TB_DONE = 3'd6;       // tables ready
    reg  [2:0]  tb_state;
    reg  [8:0]  tb_i;                      // entry being produced, 0..256
    reg  [3:0]  tb_infl;                   // table entries inside the requantiser
    wire signed [31:0] tb_v = {{24{tb_i[7]}}, tb_i[7:0]};   // int8 value of entry
    // During T1/W1 the requantiser runs with the x parameters, during T2/W2
    // with the y ones, otherwise with the output ones. The W states make sure
    // the pipeline is empty before the parameters change.
    wire        tb_x = (tb_state == TB_T1) || (tb_state == TB_W1);
    wire        tb_y = (tb_state == TB_T2) || (tb_state == TB_W2);
    wire [31:0] rq_mult  = tb_x ? x_mult  : tb_y ? y_mult  : o_mult;
    wire [ 7:0] rq_shift = tb_x ? x_shift : tb_y ? y_shift : o_shift;
    wire        tb_feed  = (tb_state == TB_T1) || (tb_state == TB_T2);
    wire        tb_ret   = rqo_valid && rqo_tag[9];     // a table entry comes out

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tb_state <= TB_IDLE;
            tb_i     <= 9'd0;
            tb_infl  <= 4'd0;
        end else begin
            tb_infl <= tb_infl + (tb_feed ? 4'd1 : 4'd0) - (tb_ret ? 4'd1 : 4'd0);
            case (tb_state)
                TB_IDLE, TB_DONE: if (go_d) begin
                    tb_i     <= 9'd0;
                    tb_state <= (op == OP_MUL) ? TB_MUL : TB_T1;
                end
                TB_T1: begin                   // one entry per cycle
                    tb_i <= tb_i + 9'd1;
                    if (tb_i == 9'd255) tb_state <= TB_W1;
                end
                TB_W1: if (tb_infl == 4'd0 && !tb_ret) begin
                    tb_i     <= 9'd0;
                    tb_state <= TB_T2;
                end
                TB_T2: begin
                    tb_i <= tb_i + 9'd1;
                    if (tb_i == 9'd255) tb_state <= TB_W2;
                end
                TB_W2: if (tb_infl == 4'd0 && !tb_ret) tb_state <= TB_DONE;
                TB_MUL: begin
                    tb_i <= tb_i + 9'd1;
                    if (tb_i == 9'd255) tb_state <= TB_DONE;
                end
                default: tb_state <= TB_IDLE;
            endcase
        end
    end

    // Table write port: MUL entries directly, the others from the requantiser.
    always @(posedge clk) begin
        if (tb_state == TB_MUL) begin
            // T1 entry here, the T2 entry of the same index through m2_*
            t_we1 <= 1'b1; t_we2 <= 1'b0;
            t_wa  <= tb_i[7:0];
            t_wd  <= tb_v + x_off;
        end else if (tb_ret) begin
            t_we1 <= ~rqo_tag[8];
            t_we2 <=  rqo_tag[8];
            t_wa  <= rqo_tag[7:0];
            t_wd  <= rqo_raw;
        end else begin
            t_we1 <= 1'b0; t_we2 <= 1'b0;
        end
    end
    always @(posedge clk) begin
        m2_we <= (tb_state == TB_MUL);
        m2_wa <= tb_i[7:0];
        m2_wd <= tb_v + y_off;
    end

    //========================================================================
    // COMPUTE state machine: one element per cycle while a chunk is ready
    // and the writer queue has room.
    //========================================================================
    localparam [1:0] EC_IDLE  = 2'd0,      // no RUN
                     EC_WAIT  = 2'd1,      // wait: tables, vectors, chunk ec_k
                     EC_RUN   = 2'd2,      // issue the elements of chunk ec_k
                     EC_FLUSH = 2'd3;      // wait until every byte is written
    reg  [1:0]  ec_state;
    reg  [15:0] ec_k;                      // chunk being computed
    reg  [10:0] ec_i;                      // element inside the chunk, 0..2047
    reg  [10:0] ec_len_m1;                 // last index of this chunk
    reg  [15:0] ec_r, ec_c;                // output (row, column) of element ec_i
    reg  [ 4:0] el_infl;                   // elements between P0 and the packer
    wire        room  = (wq_count <= 4'd4);    // writer queue (8 deep) has space
    wire        issue = (ec_state == EC_RUN) && room;
    assign busy = issue;

    // Byte address of the element's input in its buffer (12 bits = 4 KiB).
    function [11:0] vaddr(input [1:0] mode, input h, input [10:0] i,
                          input [15:0] r, input [15:0] c);
        case (mode)
            M_FULL:  vaddr = {h, i};           // chunk half h, byte i
            M_ROW:   vaddr = c[11:0];          // vector index = column
            M_COL:   vaddr = r[11:0];          // vector index = row
            default: vaddr = 12'd0;            // scalar
        endcase
    endfunction
    assign x_ba = vaddr(xmode, ec_h, ec_i, ec_r, ec_c);
    assign y_ba = vaddr(ymode, ec_h, ec_i, ec_r, ec_c);

    wire el_out = rqo_valid && !rqo_tag[9];  // an element leaves the requantiser

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ec_state  <= EC_IDLE;
            ec_k      <= 16'd0;
            ec_i      <= 11'd0;
            ec_len_m1 <= 11'd0;
            ec_r      <= 16'd0;
            ec_c      <= 16'd0;
            ec_h      <= 1'b0;
            ec_rel    <= 1'b0;
            ec_rel_h  <= 1'b0;
            el_infl   <= 5'd0;
            done      <= 1'b0;
        end else begin
            ec_rel  <= 1'b0;
            done    <= 1'b0;
            el_infl <= el_infl + (issue ? 5'd1 : 5'd0) - (el_out ? 5'd1 : 5'd0);
            case (ec_state)
                EC_IDLE: if (go_d) begin
                    ec_k <= 16'd0; ec_h <= 1'b0;
                    ec_r <= 16'd0; ec_c <= 16'd0;
                    ec_state <= EC_WAIT;
                end
                EC_WAIT: if (tb_state == TB_DONE && xv_ok && yv_ok &&
                             hst[ec_h] == ST_FULL) begin
                    ec_i      <= 11'd0;
                    ec_len_m1 <= (ec_k == r_nchunks - 16'd1) ? r_last_m1 : 11'd2047;
                    ec_state  <= EC_RUN;
                end
                EC_RUN: if (room) begin
                    // element ec_i is issued this cycle (x_ba / y_ba above)
                    if (ec_c == cols - 16'd1) begin      // next output position
                        ec_c <= 16'd0;
                        ec_r <= ec_r + 16'd1;
                    end else begin
                        ec_c <= ec_c + 16'd1;
                    end
                    if (ec_i == ec_len_m1) begin         // chunk finished
                        ec_rel   <= 1'b1;                // its half is free
                        ec_rel_h <= ec_h;
                        ec_h     <= ~ec_h;
                        ec_k   <= ec_k + 16'd1;
                        ec_state <= (ec_k == r_nchunks - 16'd1) ? EC_FLUSH : EC_WAIT;
                    end else begin
                        ec_i <= ec_i + 11'd1;
                    end
                end
                // Every element issued; wait for the pipeline, the writer
                // (queue empty, all B responses) and the reader.
                EC_FLUSH: if (el_infl == 5'd0 && !el_out && !issue && wr_idle && rd_idle &&
                              ef_state == EF_IDLE) begin
                    done     <= 1'b1;
                    ec_state <= EC_IDLE;
                end
                default: ec_state <= EC_IDLE;
            endcase
        end
    end

    //========================================================================
    // ELEMENT PIPELINE (datapath, no reset: only valid bits are reset)
    //========================================================================
    // P1: buffer words arrive; select the byte, it addresses the tables.
    reg        v1, v2, v3, v4;
    reg [1:0]  xs1, ys1;                   // byte lane of the element (P0 -> P1)
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) {v1, v2, v3, v4} <= 4'd0;
        else        {v1, v2, v3, v4} <= {issue, v1, v2, v3};
    end
    always @(posedge clk) begin
        xs1 <= x_ba[1:0];
        ys1 <= y_ba[1:0];
    end
    assign t1_ra = xb_rd[8*xs1 +: 8];      // the int8 input byte = table index
    assign t2_ra = yb_rd[8*ys1 +: 8];

    // P2 -> P3: table values arrive (t1_rd, t2_rd); add / subtract / difference.
    reg signed [31:0] s3;                  // t1 + t2 or t1 - t2
    reg signed [17:0] ma3, mb3;            // multiplier operands
    wire signed [31:0] t1s = t1_rd, t2s = t2_rd;
    wire signed [31:0] d2  = t1s - t2s;    // SQD: |d| < 2^15 (TFLite bound)
    always @(posedge clk) begin
        s3  <= (op == OP_SUB) ? d2 : (t1s + t2s);
        ma3 <= (op == OP_MUL) ? t1s[17:0] : d2[17:0];   // MUL: |t| <= 255
        mb3 <= (op == OP_MUL) ? t2s[17:0] : d2[17:0];   // SQD: d * d
    end

    // P3 -> P4: the product (one DSP48E1, 18 x 18) and the sum in parallel.
    (* use_dsp = "yes" *) reg signed [35:0] p4;
    reg signed [31:0] s4;
    always @(posedge clk) begin
        p4 <= ma3 * mb3;
        s4 <= s3;
    end

    // P4 -> requantiser input register (also the table-build feed).
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) rqi_valid <= 1'b0;
        else        rqi_valid <= tb_feed | v4;
    end
    always @(posedge clk) begin
        if (tb_feed) begin
            // table entry: (v + off) << lshift, with the x or y offset
            rqi_acc <= ((tb_v + (tb_state == TB_T1 ? x_off : y_off)) << lshift);
            rqi_tag <= {1'b1, (tb_state == TB_T2), tb_i[7:0]};
        end else begin
            rqi_acc <= (op == OP_MUL || op == OP_SQD) ? p4[31:0] : s4;
            rqi_tag <= 10'd0;
        end
    end

    npu_requant #(.TAGW(10)) u_requant (
        .clk(clk), .rst_n(rst_n),
        .mult(rq_mult), .shift(rq_shift), .zp(zp),
        .act_min(act_min), .act_max(act_max),
        .in_valid(rqi_valid), .in_acc(rqi_acc), .in_tag(rqi_tag),
        .out_valid(rqo_valid), .out_q(rqo_q), .out_raw(rqo_raw), .out_tag(rqo_tag));

    //========================================================================
    // PACKER: byte e of the output goes to lane e % 16 of segment e / 16
    // (o_addr is 16-aligned). A segment is pushed when its 16th byte arrives
    // or with the very last element (strobes cover only the bytes written).
    //========================================================================
    reg  [127:0] pk_data;
    reg  [  3:0] pk_cnt;                   // bytes already in the segment
    reg  [ 31:0] pk_seg_addr;              // address of the current segment
    reg  [ 31:0] out_cnt;                  // elements already packed
    wire         pk_last = (out_cnt == r_n - 32'd1);
    wire [127:0] pk_merged;                // pk_data with this element's byte
    genvar gl;
    generate
        for (gl = 0; gl < 16; gl = gl + 1) begin : g_lane
            assign pk_merged[8*gl +: 8] = (pk_cnt == gl) ? rqo_q : pk_data[8*gl +: 8];
        end
    endgenerate
    wire [16:0] strb_full = (17'd1 << ({1'b0, pk_cnt} + 5'd1)) - 17'd1;  // lanes 0..pk_cnt

    assign wq_valid = el_out && (pk_cnt == 4'd15 || pk_last);
    assign wq_addr  = pk_seg_addr;
    assign wq_data  = pk_merged;
    assign wq_strb  = strb_full[15:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pk_cnt      <= 4'd0;
            pk_seg_addr <= 32'd0;
            out_cnt     <= 32'd0;
        end else if (go_d) begin
            pk_cnt      <= 4'd0;
            pk_seg_addr <= o_addr;
            out_cnt     <= 32'd0;
        end else if (el_out) begin
            out_cnt <= out_cnt + 32'd1;
            if (wq_valid) begin
                pk_cnt      <= 4'd0;
                pk_seg_addr <= pk_seg_addr + 32'd16;
            end else begin
                pk_cnt <= pk_cnt + 4'd1;
            end
        end
    end
    always @(posedge clk) begin
        if (el_out) pk_data <= pk_merged;
    end

    //========================================================================
    // ROW SUMS: (out_r, out_c) = output position of the byte leaving the
    // requantiser (outputs leave in element order). rs_acc holds the sum of
    // the row's bytes so far; with the row's last byte, rs_acc + byte is
    // written to the RAM at out_r and the accumulator restarts at 0.
    //========================================================================
    reg  [15:0] out_r, out_c;
    reg  signed [31:0] rs_acc;
    wire signed [31:0] rs_byte = {{24{rqo_q[7]}}, rqo_q};   // int8 -> int32
    wire        rs_last = (out_c == cols - 16'd1);           // last column
    reg         rs_we;
    reg  [ 9:0] rs_wa;
    reg  [31:0] rs_wd;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_r  <= 16'd0;
            out_c  <= 16'd0;
            rs_acc <= 32'sd0;
            rs_we  <= 1'b0;
        end else begin
            rs_we <= 1'b0;
            if (go_d) begin
                out_r  <= 16'd0;
                out_c  <= 16'd0;
                rs_acc <= 32'sd0;
            end else if (el_out) begin
                if (rs_last) begin
                    rs_we  <= 1'b1;                  // row complete: store it
                    rs_acc <= 32'sd0;
                    out_c  <= 16'd0;
                    out_r  <= out_r + 16'd1;
                end else begin
                    rs_acc <= rs_acc + rs_byte;
                    out_c  <= out_c + 16'd1;
                end
            end
        end
    end
    // Write address/data of the completed row (datapath, no reset).
    always @(posedge clk) begin
        if (el_out && rs_last) begin
            rs_wa <= out_r[9:0];
            rs_wd <= rs_acc + rs_byte;
        end
    end
    npu_sdp_ram #(.WIDTH(32), .DEPTH(1024), .AW(10)) u_rowsum (
        .clk(clk), .we(rs_we), .waddr(rs_wa), .wdata(rs_wd),
        .raddr(sum_raddr), .rdata(sum_rdata));
endmodule
