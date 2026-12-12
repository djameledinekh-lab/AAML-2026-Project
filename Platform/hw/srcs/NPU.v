`timescale 1ns / 1ps
//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : NPU.v  (top; instantiates npu_reader, npu_writer, npu_pe_array,  //
//                  npu_requant, npu_sdp_ram, npu_ew)                         //
// team   : Team 3                                                            //
//----------------------------------------------------------------------------//
// WHAT THIS MODULE COMPUTES                                                  //
//   One instruction (RUN) computes a whole quantized matrix product in DDR3: //
//                                                                            //
//     C[m][n] = clamp( MBQM( bias[n] + sum_k (A[m][k] + a_off)               //
//                                          * (B[n][k] + b_off),              //
//                            mult, shift ) + zp,  act_min, act_max )         //
//                                                                            //
//   m < M, n < N, k < K. A is M x K and B is N x K, both int8 and row-major  //
//   with row strides lda / ldb; C is M x N int8 with row stride ldc. MBQM is //
//   TFLite's MultiplyByQuantizedMultiplier. This one operation covers        //
//     * FULLY_CONNECTED : A = input, B = weights [out][in], a_off = -in_zp,  //
//                         b_off = 0 (symmetric weights), bias = int32 bias   //
//     * BATCH_MATMUL    : per head, A = LHS rows, B = RHS^T rows, both       //
//                         offsets = -zero points, no bias                    //
//   so the CPU does no per-element work at all for these two operators.      //
//                                                                            //
// HOW (dataflow)                                                             //
//   * A block of up to MBLK rows of A is loaded once into buffer A (128 KiB, //
//     P_M banks: row r -> bank r % P_M).                                     //
//   * B is streamed in tiles of P_N = 16 rows (16 output channels) into one  //
//     half of the double-buffered buffer B while the array computes on the   //
//     other half, so the weight stream (the only large DDR3 traffic) is      //
//     overlapped with computation.                                           //
//   * The P_M x P_N array (npu_pe_array) computes P_M output rows x 16       //
//     columns at a time ("group"): K/4 cycles, one 4-byte k-word per cycle,  //
//     4 * P_M * P_N MACs per cycle.                                          //
//   * Each finished group (P_M x 16 int32) is drained through one pipelined  //
//     requantiser (npu_requant, 1 value/cycle) and packed into 16-byte row   //
//     segments that npu_writer sends as 4-beat bursts.                       //
//   * Large K (FFN2, K = 2048) does not fit 125 rows in buffer A: rows are   //
//     processed in blocks of MBLK rows and B is streamed once per block.     //
//                                                                            //
// INSTRUCTION MAP (CUSTOM-0, R-type; funct3 1/2 are left to the platform's   //
// software-CFU convention, so the NPU uses 0, 4, 5, 6)                       //
//   funct3 0 : rd = rs1 + rs2 + funct7           (platform's stock test op)  //
//   funct3 4 : SETREG  cfg[funct7] = rs1, cfg[funct7 + 1] = rs2              //
//   funct3 5 : RUN     the GEMM above; rd = cycles the RUN took              //
//   funct3 6 : STAT    rd = statistics counter funct7 of the last RUN        //
//                      (0 total, 1 array busy, 2 wait for B, 3 wait drain,   //
//                       4 wait for A)                                        //
//   funct3 7 : EWRUN   elementwise ADD/SUB/MUL/SQUARED_DIFFERENCE over a     //
//                      rows x cols int8 tensor (npu_ew.v); rd = cycles       //
//   funct3 3 : SUMRD   rd = sum of the int8 outputs of row rs1 of the last   //
//                      EWRUN (rows < 1024)                                   //
//   Every instruction blocks the CPU until NPU_done (one-cycle pulse).       //
//                                                                            //
// CONFIGURATION REGISTERS (cfg index : meaning)                              //
//    0 A_ADDR   1 A_STRIDE (lda)  2 B_ADDR   3 B_STRIDE (ldb)                //
//    4 C_ADDR   5 C_STRIDE (ldc)  6 BIAS_ADDR                                //
//    7 FLAGS    bit 0 bias enable, bit 1 A already in buffer A (reuse)       //
//    8 M        9 N              10 K (multiple of 4, <= 2048)               //
//   11 OFFS     [9:0] a_off, [25:16] b_off (10-bit signed)                   //
//   12 MULT    13 SHIFT (signed)  14 ZP (signed)                             //
//   15 ACT      [7:0] act_min, [15:8] act_max (int8)                         //
//   16 MBLK     rows per A block (multiple of P_M, MBLK * K/4 <= 32768)      //
//   EWRUN reuses 0 (x address), 2 (y address), 4 (output address), 8 (rows), //
//   9 (cols), 12..15 (output MULT, SHIFT, ZP, ACT) and adds                  //
//   18 EW_MODE  [1:0] op (0 ADD 1 SUB 2 MUL 3 SQD), [3:2] x mode, [5:4] y    //
//               mode (0 FULL 1 ROW 2 COL 3 SCALAR), [12:8] table left shift  //
//   19 X_OFF   20 Y_OFF   21 X_MULT   22 X_SHIFT   23 Y_MULT   24 Y_SHIFT    //
//                                                                            //
// SOFTWARE CONTRACT (checked by the driver, npu_driver.cc)                   //
//   A_ADDR, B_ADDR, BIAS_ADDR, lda, ldb multiples of 4; C_ADDR multiple of   //
//   16 and (M == 1 or ldc multiple of 16); coherence: the driver writes the  //
//   D-cache back (fence.i) before RUN and invalidates C's lines after it.    //
//                                                                            //
// Tested by: sim/tb_npu.cpp (Verilator: random GEMMs against a C model that  //
// calls TFLM's own requantisation, random AXI latencies/stalls), then the    //
// board (BERT-Medium golden tests).                                          //
//============================================================================//
module NPU (
    input clk,
    input rst_n,                           // asynchronous, active low

    // ---------------- CPU interface (CUSTOM-0) ----------------
    input      [31:0] rs1_i,               // registered by Backend_top, stable
    input      [31:0] rs2_i,               //   for the whole instruction
    output reg [31:0] NPU_out,             // result, sampled in the NPU_done cycle
    input             NPU_start,           // one-cycle pulse: new instruction
    output reg        NPU_done,            // one-cycle pulse: instruction finished

    input [ 3:0] funct3_i,
    input [31:0] funct7_i,                 // [6:0] = funct7

    // ---------------- AXI4 master (to DDR3) ----------------
    output [31:0] M_AXI_AWADDR,
    output [ 7:0] M_AXI_AWLEN,
    output [ 2:0] M_AXI_AWSIZE,
    output [ 1:0] M_AXI_AWBURST,
    output        M_AXI_AWLOCK,
    output [ 3:0] M_AXI_AWCACHE,
    output [ 2:0] M_AXI_AWPROT,
    output [ 3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output        M_AXI_AWVALID,
    input         M_AXI_AWREADY,
    output [31:0] M_AXI_WDATA,
    output [ 3:0] M_AXI_WSTRB,
    output        M_AXI_WLAST,
    output        M_AXI_WVALID,
    input         M_AXI_WREADY,
    input  [ 1:0] M_AXI_BRESP,
    input         M_AXI_BVALID,
    output        M_AXI_BREADY,
    output [31:0] M_AXI_ARADDR,
    output [ 7:0] M_AXI_ARLEN,
    output [ 2:0] M_AXI_ARSIZE,
    output [ 1:0] M_AXI_ARBURST,
    output        M_AXI_ARLOCK,
    output [ 3:0] M_AXI_ARCACHE,
    output [ 2:0] M_AXI_ARPROT,
    output [ 3:0] M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output        M_AXI_ARVALID,
    input         M_AXI_ARREADY,
    input  [ 3:0] M_AXI_RID,
    input  [31:0] M_AXI_RDATA,
    input  [ 1:0] M_AXI_RRESP,
    input         M_AXI_RLAST,
    input         M_AXI_RVALID,
    output        M_AXI_RREADY
);

    //========================================================================
    // Local reset (asynchronous assert, synchronous de-assert).
    // The SoC drives CPU_0/rst_n and NPU_0/rst_n from one net (cpu_psr). If
    // the ~1k control flip-flops of the NPU hung on that net, its fan-out and
    // route delay would grow and the CPU's own reset paths would miss timing
    // (seen in the first implementation: WNS -0.145 ns on cpu_psr -> CPU
    // divider registers). Here the SoC net drives two flip-flops only; the
    // NPU logic uses their output rst_n_l. Reset still asserts immediately
    // (asynchronously); release is delayed by 2 clock cycles, long before
    // the CPU can issue its first NPU instruction.
    //========================================================================
    reg [1:0] rst_sync;                    // shift register of the release
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) rst_sync <= 2'b00;     // assert at once
        else        rst_sync <= {rst_sync[0], 1'b1};   // release after 2 clocks
    end
    wire rst_n_l = rst_sync[1];            // NPU-internal reset, active low
    //========================================================================
    // Array geometry and buffer sizes
    //========================================================================
    localparam P_M     = 2;                // array rows (A rows per group)
    localparam LOG_PM  = 1;
    localparam P_N     = 16;               // array columns (outputs per tile)
    localparam A_WORDS = 32768;            // buffer A: 128 KiB of 32-bit words
    localparam A_BANKW = A_WORDS / P_M;    // words per A bank
    localparam A_AW    = 14;               // log2(A_BANKW)
    localparam B_HALFW = 512;              // words per B bank and half (K<=2048)
    localparam B_AW    = 10;               // log2(2 * B_HALFW)

    // Reader destination tags.
    localparam [3:0] D_A = 4'd0, D_B0 = 4'd1, D_B1 = 4'd2, D_BIAS0 = 4'd3, D_BIAS1 = 4'd4;
    // (npu_ew uses tags 8..13 for its own buffers)

    //========================================================================
    // AXI constant fields: 4-byte beats, INCR bursts, normal accesses.
    //========================================================================
    assign M_AXI_AWSIZE  = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;
    assign M_AXI_ARSIZE  = 3'b010;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;

    //========================================================================
    // Configuration registers (written by SETREG, read during RUN)
    //========================================================================
    reg [31:0] cfg [0:24];
    wire [31:0] c_a_addr   = cfg[0];
    wire [31:0] c_lda      = cfg[1];
    wire [31:0] c_b_addr   = cfg[2];
    wire [31:0] c_ldb      = cfg[3];
    wire [31:0] c_c_addr   = cfg[4];
    wire [31:0] c_ldc      = cfg[5];
    wire [31:0] c_bias     = cfg[6];
    wire        c_bias_en  = cfg[7][0];
    wire        c_reuse_a  = cfg[7][1];
    wire [15:0] c_m        = cfg[8][15:0];
    wire [15:0] c_n        = cfg[9][15:0];
    wire [15:0] c_kw       = {2'b00, cfg[10][15:2]};   // words per row = K/4
    wire [ 9:0] c_a_off    = cfg[11][9:0];
    wire [ 9:0] c_b_off    = cfg[11][25:16];
    wire [31:0] c_mult     = cfg[12];
    wire [ 7:0] c_shift    = cfg[13][7:0];
    wire [31:0] c_zp       = cfg[14];
    wire [31:0] c_act_min  = {{24{cfg[15][7]}},  cfg[15][7:0]};
    wire [31:0] c_act_max  = {{24{cfg[15][15]}}, cfg[15][15:8]};
    wire [15:0] c_mblk     = cfg[16][15:0];
    // elementwise engine (EWRUN)
    wire [ 1:0] c_ew_op    = cfg[18][1:0];
    wire [ 1:0] c_ew_xmode = cfg[18][3:2];
    wire [ 1:0] c_ew_ymode = cfg[18][5:4];
    wire [ 4:0] c_ew_lsh   = cfg[18][12:8];
    wire [31:0] c_ew_xoff  = cfg[19];
    wire [31:0] c_ew_yoff  = cfg[20];
    wire [31:0] c_ew_xmult = cfg[21];
    wire [ 7:0] c_ew_xsh   = cfg[22][7:0];
    wire [31:0] c_ew_ymult = cfg[23];
    wire [ 7:0] c_ew_ysh   = cfg[24][7:0];

    //========================================================================
    // Instruction decode
    //========================================================================
    localparam [2:0] F3_ADD = 3'd0, F3_SET = 3'd4, F3_RUN = 3'd5, F3_STAT = 3'd6,
                     F3_EW  = 3'd7, F3_SUMRD = 3'd3;
    wire [2:0] funct3 = funct3_i[2:0];
    wire [6:0] funct7 = funct7_i[6:0];

    reg        run_active;                 // a RUN is in progress
    reg        run_go;                     // one-cycle pulse: RUN starts
    reg        run_finish;                 // one-cycle pulse: RUN is complete
    reg        ew_mode;                    // the RUN in progress is an EWRUN
    // SUMRD timing: the row-sum RAM's read address is rs1 itself, so the RAM
    // reads row rs1 at the clock edge that ends the NPU_start cycle; in the
    // next cycle (sum_pend = 1) its output holds the sum and becomes NPU_out
    // with NPU_done one edge later. (The RAM also reads in every other cycle;
    // those values are simply not used.)
    reg        sum_pend;                   // SUMRD: the RAM read was issued
    wire [9:0] sum_raddr = rs1_i[9:0];     // row address (to npu_ew)
    wire [31:0] sum_rdata;                 // row sum, one cycle after the address
    reg        ew_go;                      // one-cycle pulse: EWRUN starts
    wire       ew_done;                    // one-cycle pulse: EWRUN is complete
    reg [31:0] st_total, st_busy, st_wait_b, st_wait_drain, st_wait_a;

    integer ci;
    always @(posedge clk or negedge rst_n_l) begin
        if (!rst_n_l) begin
            NPU_done   <= 1'b0;
            NPU_out    <= 32'd0;
            run_active <= 1'b0;
            run_go     <= 1'b0;
            ew_mode    <= 1'b0;
            ew_go      <= 1'b0;
            sum_pend   <= 1'b0;
            for (ci = 0; ci < 25; ci = ci + 1) cfg[ci] <= 32'd0;
        end else begin
            NPU_done <= 1'b0;
            run_go   <= 1'b0;
            ew_go    <= 1'b0;
            sum_pend <= 1'b0;
            // SUMRD, second cycle: the row-sum RAM has returned the value.
            if (sum_pend) begin
                NPU_out  <= sum_rdata;
                NPU_done <= 1'b1;
            end
            if (NPU_start) begin
                case (funct3)
                    F3_ADD: begin                      // stock platform op
                        NPU_out  <= rs1_i + rs2_i + {25'd0, funct7};
                        NPU_done <= 1'b1;
                    end
                    F3_SET: begin                      // two registers at once
                        if (funct7 < 7'd25) cfg[funct7]        <= rs1_i;
                        if (funct7 < 7'd24) cfg[funct7 + 7'd1] <= rs2_i;
                        NPU_out  <= 32'd0;
                        NPU_done <= 1'b1;
                    end
                    F3_RUN: begin                      // start; done comes later
                        run_active <= 1'b1;
                        run_go     <= 1'b1;
                    end
                    F3_EW: begin                       // elementwise; done later
                        run_active <= 1'b1;
                        ew_mode    <= 1'b1;
                        ew_go      <= 1'b1;
                    end
                    F3_SUMRD: begin                    // data next cycle (sum_pend)
                        sum_pend  <= 1'b1;
                    end
                    F3_STAT: begin
                        case (funct7)
                            7'd0:    NPU_out <= st_total;
                            7'd1:    NPU_out <= st_busy;
                            7'd2:    NPU_out <= st_wait_b;
                            7'd3:    NPU_out <= st_wait_drain;
                            7'd4:    NPU_out <= st_wait_a;
                            default: NPU_out <= 32'd0;
                        endcase
                        NPU_done <= 1'b1;
                    end
                    default: begin                     // unknown: no-op
                        NPU_out  <= 32'd0;
                        NPU_done <= 1'b1;
                    end
                endcase
            end
            if (run_finish || ew_done) begin
                run_active <= 1'b0;
                ew_mode    <= 1'b0;
                NPU_out    <= st_total;                // rd = cycles of the RUN
                NPU_done   <= 1'b1;
            end
        end
    end

    //========================================================================
    // Values derived once per RUN (registered at run_go, stable afterwards)
    //========================================================================
    reg [15:0] r_nt;                       // number of N tiles = ceil(N / 16)
    reg [31:0] r_blk_lda;                  // MBLK * lda : A address step per block
    reg [31:0] r_blk_ldc;                  // MBLK * ldc : C address step per block
    reg [31:0] r_grp_ldc;                  // P_M * ldc  : C address step per group
    always @(posedge clk) begin
        if (run_go) begin
            r_nt      <= (c_n + 16'd15) >> 4;
            r_blk_lda <= c_mblk * c_lda;
            r_blk_ldc <= c_mblk * c_ldc;
            r_grp_ldc <= c_ldc << LOG_PM;
        end
    end

    //========================================================================
    // Buffers
    //========================================================================
    // ---- reader beat output ----
    wire        bo_valid;
    wire [ 3:0] bo_dest;
    wire [15:0] bo_row, bo_kw, bo_grp;
    wire [31:0] bo_data;
    wire        sd_valid;
    wire [ 3:0] sd_dest;

    // ---- buffer A: P_M banks, row r in bank r % P_M at (r / P_M)*KW + kw ----
    wire [A_AW-1:0]      a_raddr;          // same address for every bank
    wire [P_M*32-1:0]    a_rdata;
    genvar gb;
    generate
        for (gb = 0; gb < P_M; gb = gb + 1) begin : g_abank
            wire we = bo_valid && (bo_dest == D_A) && (bo_row[LOG_PM-1:0] == gb);
            npu_sdp_ram #(.WIDTH(32), .DEPTH(A_BANKW), .AW(A_AW)) u_ram (
                .clk(clk), .we(we),
                .waddr(bo_grp[A_AW-1:0] + bo_kw[A_AW-1:0]), .wdata(bo_data),
                .raddr(a_raddr), .rdata(a_rdata[32*gb +: 32]));
        end
    endgenerate

    // ---- buffer B: P_N banks (one per tile row), two halves of 512 words ----
    wire [B_AW-1:0]      b_raddr;
    wire [P_N*32-1:0]    b_rdata;
    generate
        for (gb = 0; gb < P_N; gb = gb + 1) begin : g_bbank
            wire we = bo_valid && ((bo_dest == D_B0) || (bo_dest == D_B1)) &&
                      (bo_row[3:0] == gb);
            wire [B_AW-1:0] wa = {(bo_dest == D_B1), bo_kw[B_AW-2:0]};
            npu_sdp_ram #(.WIDTH(32), .DEPTH(2*B_HALFW), .AW(B_AW)) u_ram (
                .clk(clk), .we(we), .waddr(wa), .wdata(bo_data),
                .raddr(b_raddr), .rdata(b_rdata[32*gb +: 32]));
        end
    endgenerate

    // ---- bias registers: 16 int32 per half (bias of the tile's columns) ----
    reg [2*P_N*32-1:0] bias_bus;
    always @(posedge clk) begin
        if (bo_valid && (bo_dest == D_BIAS0)) bias_bus[(0*P_N + bo_kw[3:0])*32 +: 32] <= bo_data;
        if (bo_valid && (bo_dest == D_BIAS1)) bias_bus[(1*P_N + bo_kw[3:0])*32 +: 32] <= bo_data;
        // Without bias the accumulators must start from 0: clear at RUN start.
        if (run_go && !c_bias_en) bias_bus <= {2*P_N*32{1'b0}};
    end

    //========================================================================
    // Buffer state flags shared by the fetch planner and the compute side.
    //   half_st[h] : 0 EMPTY, 1 LOADING (requested), 2 FULL (all beats in)
    //   a_st       : 0 EMPTY, 1 LOADING, 2 FULL
    //========================================================================
    localparam [1:0] ST_EMPTY = 2'd0, ST_LOADING = 2'd1, ST_FULL = 2'd2;
    reg [1:0] half_st [0:1];
    reg [1:0] a_st;

    // Events that change them (driven below).
    reg       fp_mark_a_loading;           // planner requested an A block
    reg       fp_mark_h_loading;           // planner requested B tile into fp_h
    reg       cs_release_h;                // compute finished reading half cs_h_rel
    reg       cs_h_rel;
    reg       cs_release_a;                // compute finished reading buffer A
    reg       fp_h;                        // half the planner is filling
    wire      sd_b0 = sd_valid && (sd_dest == D_B0);
    wire      sd_b1 = sd_valid && (sd_dest == D_B1);
    wire      sd_a  = sd_valid && (sd_dest == D_A);

    always @(posedge clk or negedge rst_n_l) begin
        if (!rst_n_l) begin
            half_st[0] <= ST_EMPTY;
            half_st[1] <= ST_EMPTY;
            a_st       <= ST_EMPTY;
        end else if (run_go) begin
            half_st[0] <= ST_EMPTY;
            half_st[1] <= ST_EMPTY;
            a_st       <= c_reuse_a ? ST_FULL : ST_EMPTY;   // reuse: A is there
        end else begin
            // B halves
            if (fp_mark_h_loading && fp_h == 1'b0) half_st[0] <= ST_LOADING;
            else if (sd_b0)                       half_st[0] <= ST_FULL;
            else if (cs_release_h && !cs_h_rel)   half_st[0] <= ST_EMPTY;
            if (fp_mark_h_loading && fp_h == 1'b1) half_st[1] <= ST_LOADING;
            else if (sd_b1)                       half_st[1] <= ST_FULL;
            else if (cs_release_h && cs_h_rel)    half_st[1] <= ST_EMPTY;
            // buffer A
            if (fp_mark_a_loading)                a_st <= ST_LOADING;
            else if (sd_a)                        a_st <= ST_FULL;
            else if (cs_release_a)                a_st <= ST_EMPTY;
        end
    end

    //========================================================================
    // FETCH PLANNER: issues the reader requests in the order the array needs
    // them: [A block] [bias, B tile 0] [bias, B tile 1] ... per block.
    //========================================================================
    localparam [2:0] FP_IDLE = 3'd0, FP_A = 3'd1, FP_WAITH = 3'd2, FP_BIAS = 3'd3,
                     FP_B = 3'd4, FP_NEXT = 3'd5, FP_WAITA = 3'd6;
    reg  [2:0]  fp_state;
    reg  [31:0] fp_a_addr;                 // address of row 0 of the current block
    reg  [15:0] fp_rows_left;              // rows of A not yet loaded (from block)
    reg  [15:0] fp_t;                      // tile index within the block
    reg  [15:0] fp_n0;                     // first column of the tile
    reg  [31:0] fp_b_addr;                 // address of B row fp_n0
    reg  [31:0] fp_bias_addr;              // address of bias[fp_n0]
    reg         fp_first_blk;              // the block being planned is block 0

    // Reader request port (driven by the planner).
    reg         rq_valid;
    reg  [31:0] rq_addr;
    reg  [15:0] rq_rows;
    reg  [15:0] rq_rw;
    reg  [31:0] rq_stride;
    reg  [ 3:0] rq_dest;
    wire        rq_ready;                  // = reader ready, GEMM mode only

    wire [15:0] blk_rows  = (fp_rows_left < c_mblk) ? fp_rows_left : c_mblk;
    wire [15:0] n_left    = c_n - fp_n0;
    wire [15:0] tile_rows = (n_left < 16'd16) ? n_left : 16'd16;

    always @(posedge clk or negedge rst_n_l) begin
        if (!rst_n_l) begin
            fp_state          <= FP_IDLE;
            rq_valid          <= 1'b0;
            rq_addr           <= 32'd0;
            rq_rows           <= 16'd0;
            rq_rw             <= 16'd0;
            rq_stride         <= 32'd0;
            rq_dest           <= 4'd0;
            fp_mark_a_loading <= 1'b0;
            fp_mark_h_loading <= 1'b0;
            fp_h              <= 1'b0;
            fp_a_addr         <= 32'd0;
            fp_rows_left      <= 16'd0;
            fp_t              <= 16'd0;
            fp_n0             <= 16'd0;
            fp_b_addr         <= 32'd0;
            fp_bias_addr      <= 32'd0;
            fp_first_blk      <= 1'b0;
        end else begin
            fp_mark_a_loading <= 1'b0;
            fp_mark_h_loading <= 1'b0;
            if (rq_valid && rq_ready) rq_valid <= 1'b0;     // request taken

            case (fp_state)
                FP_IDLE: if (run_go) begin
                    fp_a_addr    <= c_a_addr;
                    fp_rows_left <= c_m;
                    fp_h         <= 1'b0;
                    fp_first_blk <= 1'b1;
                    fp_state     <= FP_A;
                end

                // Load the A block (skipped for block 0 when A is reused).
                FP_A: if (!rq_valid) begin
                    if (!(fp_first_blk && c_reuse_a)) begin
                        rq_valid  <= 1'b1;
                        rq_addr   <= fp_a_addr;
                        rq_rows   <= blk_rows;
                        rq_rw     <= c_kw;
                        rq_stride <= c_lda;
                        rq_dest   <= D_A;
                        fp_mark_a_loading <= 1'b1;
                    end
                    fp_t         <= 16'd0;
                    fp_n0        <= 16'd0;
                    fp_b_addr    <= c_b_addr;
                    fp_bias_addr <= c_bias;
                    fp_state     <= FP_WAITH;
                end

                // Wait until the half to fill has been released by the array.
                FP_WAITH: if (!rq_valid && half_st[fp_h] == ST_EMPTY && !fp_mark_h_loading)
                    fp_state <= c_bias_en ? FP_BIAS : FP_B;

                // 16 bias words of this tile's columns.
                FP_BIAS: if (!rq_valid) begin
                    rq_valid  <= 1'b1;
                    rq_addr   <= fp_bias_addr;
                    rq_rows   <= 16'd1;
                    rq_rw     <= 16'd16;
                    rq_stride <= 32'd64;
                    rq_dest   <= fp_h ? D_BIAS1 : D_BIAS0;
                    fp_state  <= FP_B;
                end

                // The tile: rows n0 .. n0+tile_rows-1 of B, K/4 words each.
                FP_B: if (!rq_valid) begin
                    rq_valid  <= 1'b1;
                    rq_addr   <= fp_b_addr;
                    rq_rows   <= tile_rows;
                    rq_rw     <= c_kw;
                    rq_stride <= c_ldb;
                    rq_dest   <= fp_h ? D_B1 : D_B0;
                    fp_mark_h_loading <= 1'b1;
                    fp_state  <= FP_NEXT;
                end

                FP_NEXT: begin
                    fp_h         <= ~fp_h;                   // alternate halves
                    fp_t         <= fp_t + 16'd1;
                    fp_n0        <= fp_n0 + 16'd16;
                    fp_b_addr    <= fp_b_addr + (c_ldb << 4);
                    fp_bias_addr <= fp_bias_addr + 32'd64;
                    if (fp_t + 16'd1 == r_nt) fp_state <= FP_WAITA;
                    else                      fp_state <= FP_WAITH;
                end

                // Block planned. Next block (if any) once the array is done
                // with buffer A.
                FP_WAITA: begin
                    if (fp_rows_left <= c_mblk) begin
                        fp_state <= FP_IDLE;                 // last block
                    end else if (a_st == ST_EMPTY && !cs_release_a) begin
                        fp_rows_left <= fp_rows_left - c_mblk;
                        fp_a_addr    <= fp_a_addr + r_blk_lda;
                        fp_first_blk <= 1'b0;
                        fp_state     <= FP_A;
                    end
                end

                default: fp_state <= FP_IDLE;
            endcase
        end
    end

    //========================================================================
    // COMPUTE SEQUENCER: walks blocks -> tiles -> groups -> k-words and
    // feeds the array one k-word per cycle.
    //========================================================================
    localparam [2:0] CS_IDLE = 3'd0, CS_WAITA = 3'd1, CS_WAITB = 3'd2,
                     CS_GROUP = 3'd3, CS_TILEND = 3'd4, CS_FLUSH = 3'd5;
    reg  [2:0]  cs_state;
    reg  [15:0] cs_rows_left;              // rows not yet computed (from block)
    reg  [15:0] cs_blk_rows;               // rows of the current block
    reg  [15:0] cs_t;                      // tile index within the block
    reg  [15:0] cs_n0;                     // first column of the tile
    reg         cs_h;                      // half of the current tile
    reg  [15:0] cs_g_row;                  // first row (in block) of the group
    reg  [15:0] cs_g_base;                 // buffer-A address of the group
    reg  [15:0] cs_kw;                     // k-word being issued
    reg  [31:0] cs_c_blk;                  // C address of row 0 of the block
    reg  [31:0] cs_c_grp;                  // C address of the group's row 0, col n0
    reg  [ 3:0] cs_rel_cnt;                // delay before releasing a half
    reg         cs_rel_pending;

    // drain hand-shake (see the drain section)
    reg         last_inflight;             // a group's last k-word is in the array
    wire        drain_busy;
    reg         pe_out_valid_d;

    // Array control, registered once: it is valid in the cycle after the RAM
    // address was presented, i.e. together with the RAM's read data.
    reg  is_valid, is_first, is_last, is_half;

    // Tag of the group whose last k-word is in flight.
    reg  [31:0] pend_c_addr;
    reg  [15:0] pend_cmask;
    reg  [LOG_PM:0] pend_rvalid;

    wire [LOG_PM:0] PM_W     = P_M;                        // P_M as a sized value
    wire [15:0] g_rows_left = cs_blk_rows - cs_g_row;      // rows left in block
    wire [15:0] cs_n_left   = c_n - cs_n0;
    wire        is_last_kw  = (cs_kw == c_kw - 16'd1);
    wire        is_last_grp = (cs_g_row + P_M >= cs_blk_rows);
    wire        is_last_til = (cs_t + 16'd1 == r_nt);
    // The last k-word of a group may enter the array only when the previous
    // group's results have been taken by the drain (see drain section).
    wire        stall_last  = is_last_kw && (last_inflight || drain_busy || pe_out_valid_d);
    wire        issue       = (cs_state == CS_GROUP) && !stall_last;

    assign a_raddr = cs_g_base[A_AW-1:0] + cs_kw[A_AW-1:0];
    assign b_raddr = {cs_h, cs_kw[B_AW-2:0]};

    // Output pipeline idle (used at the end of a RUN).
    wire rq_busy;           // requantiser/packer still hold values
    wire wr_idle, rd_idle;

    always @(posedge clk or negedge rst_n_l) begin
        if (!rst_n_l) begin
            cs_state       <= CS_IDLE;
            cs_rows_left   <= 16'd0;
            cs_blk_rows    <= 16'd0;
            cs_t           <= 16'd0;
            cs_n0          <= 16'd0;
            cs_h           <= 1'b0;
            cs_g_row       <= 16'd0;
            cs_g_base      <= 16'd0;
            cs_kw          <= 16'd0;
            cs_c_blk       <= 32'd0;
            cs_c_grp       <= 32'd0;
            cs_rel_cnt     <= 4'd0;
            cs_rel_pending <= 1'b0;
            cs_release_h   <= 1'b0;
            cs_h_rel       <= 1'b0;
            cs_release_a   <= 1'b0;
            run_finish     <= 1'b0;
            is_valid <= 1'b0; is_first <= 1'b0; is_last <= 1'b0; is_half <= 1'b0;
            last_inflight  <= 1'b0;
            pend_c_addr    <= 32'd0;
            pend_cmask     <= 16'd0;
            pend_rvalid    <= {(LOG_PM+1){1'b0}};
        end else begin
            cs_release_h <= 1'b0;
            cs_release_a <= 1'b0;
            run_finish   <= 1'b0;

            // Array control for the k-word issued this cycle (data next cycle).
            is_valid <= issue;
            is_first <= issue && (cs_kw == 16'd0);
            is_last  <= issue && is_last_kw;
            is_half  <= cs_h;

            // last_inflight: set when a last k-word is issued, cleared when
            // the array reports the finished group.
            if (issue && is_last_kw) last_inflight <= 1'b1;
            else if (pe_out_valid_d) last_inflight <= 1'b0;

            // Delayed release of a B half: the bias of a tile is read by the
            // array 6 cycles after the tile's first k-word is issued, so wait
            // a little before letting the planner overwrite it.
            if (cs_rel_pending) begin
                if (cs_rel_cnt == 4'd0) begin
                    cs_release_h   <= 1'b1;
                    cs_rel_pending <= 1'b0;
                end else begin
                    cs_rel_cnt <= cs_rel_cnt - 4'd1;
                end
            end

            case (cs_state)
                CS_IDLE: if (run_go) begin
                    cs_rows_left <= c_m;
                    cs_c_blk     <= c_c_addr;
                    cs_h         <= 1'b0;
                    cs_state     <= CS_WAITA;
                end

                // Wait for the block of A rows.
                // (!cs_release_a: a_st still shows the old block's FULL in
                // the cycle right after the release pulse.)
                CS_WAITA: if (a_st == ST_FULL && !cs_release_a) begin
                    cs_blk_rows <= (cs_rows_left < c_mblk) ? cs_rows_left : c_mblk;
                    cs_t        <= 16'd0;
                    cs_n0       <= 16'd0;
                    cs_state    <= CS_WAITB;
                end

                // Wait for the B tile (and its bias) in half cs_h.
                CS_WAITB: if (half_st[cs_h] == ST_FULL && !cs_rel_pending) begin
                    cs_g_row  <= 16'd0;
                    cs_g_base <= 16'd0;
                    cs_kw     <= 16'd0;
                    cs_c_grp  <= cs_c_blk + {16'd0, cs_n0};
                    cs_state  <= CS_GROUP;
                end

                // One k-word per cycle; at the end of a group go to the next.
                CS_GROUP: if (issue) begin
                    if (is_last_kw) begin
                        // Tag for the drain: where the group's rows go and
                        // which rows/columns are real.
                        pend_c_addr <= cs_c_grp;
                        pend_cmask  <= (cs_n_left >= 16'd16) ? 16'hFFFF
                                     : ((16'd1 << cs_n_left[3:0]) - 16'd1);
                        pend_rvalid <= (g_rows_left >= P_M) ? PM_W
                                     : g_rows_left[LOG_PM:0];
                        cs_kw <= 16'd0;
                        if (is_last_grp) begin
                            cs_state <= CS_TILEND;
                        end else begin
                            cs_g_row  <= cs_g_row + P_M;
                            cs_g_base <= cs_g_base + c_kw;
                            cs_c_grp  <= cs_c_grp + r_grp_ldc;
                        end
                    end else begin
                        cs_kw <= cs_kw + 16'd1;
                    end
                end

                // Tile done: release its half (after a delay), next tile or
                // next block or the end.
                CS_TILEND: begin
                    cs_rel_pending <= 1'b1;
                    cs_rel_cnt     <= 4'd8;
                    cs_h_rel       <= cs_h;
                    cs_h           <= ~cs_h;
                    if (!is_last_til) begin
                        cs_t     <= cs_t + 16'd1;
                        cs_n0    <= cs_n0 + 16'd16;
                        cs_state <= CS_WAITB;
                    end else begin
                        // Block done: buffer A is free again.
                        cs_release_a <= 1'b1;
                        if (cs_rows_left > c_mblk) begin
                            cs_rows_left <= cs_rows_left - c_mblk;
                            cs_c_blk     <= cs_c_blk + r_blk_ldc;
                            cs_state     <= CS_WAITA;
                        end else begin
                            cs_state <= CS_FLUSH;
                        end
                    end
                end

                // Wait until every result is in DDR3.
                CS_FLUSH: if (!last_inflight && !pe_out_valid_d && !drain_busy &&
                              !rq_busy && wr_idle && rd_idle && !cs_rel_pending) begin
                    run_finish <= 1'b1;
                    cs_state   <= CS_IDLE;
                end

                default: cs_state <= CS_IDLE;
            endcase
        end
    end

    //========================================================================
    // THE ARRAY
    //========================================================================
    wire                    pe_out_valid;
    wire [P_M*P_N*32-1:0]   pe_out_acc;
    npu_pe_array #(.P_M(P_M), .P_N(P_N)) u_array (
        .clk(clk), .rst_n(rst_n_l),
        .in_valid(is_valid), .in_first(is_first), .in_last(is_last), .in_half(is_half),
        .a_words(a_rdata), .b_words(b_rdata),
        .a_off(c_a_off), .b_off(c_b_off), .bias_bus(bias_bus),
        .out_valid(pe_out_valid), .out_acc(pe_out_acc));

    //========================================================================
    // DRAIN: on pe_out_valid take the group's tag, then feed the
    // requantiser one value per cycle, row by row (P_M x P_N values).
    //========================================================================
    reg                   dr_active;       // values still to feed
    reg  [LOG_PM-1:0]     dr_r;            // row being fed
    reg  [3:0]            dr_c;            // column being fed
    reg                   dr_par;          // ping-pong index of the group tag
    reg  [31:0]           tg_addr  [0:1];  // C address of row 0, column n0
    reg  [15:0]           tg_cmask [0:1];  // valid columns
    reg  [LOG_PM:0]       tg_rvalid[0:1];  // valid rows

    // Writer queue room: the drain starts a row only when the row it will
    // produce (plus the ones still in the requantiser) will fit.
    wire [3:0] wq_count;
    wire       room = (wq_count <= 4'd4);  // depth 8, at most 2 rows in flight

    assign drain_busy = dr_active;

    always @(posedge clk or negedge rst_n_l) begin
        if (!rst_n_l) begin
            pe_out_valid_d <= 1'b0;
            dr_active <= 1'b0;
            dr_r      <= {LOG_PM{1'b0}};
            dr_c      <= 4'd0;
            dr_par    <= 1'b0;
        end else begin
            pe_out_valid_d <= 1'b0;
            if (pe_out_valid) begin
                // Take the group: copy values, store its tag, start feeding.
                tg_addr[~dr_par]   <= pend_c_addr;
                tg_cmask[~dr_par]  <= pend_cmask;
                tg_rvalid[~dr_par] <= pend_rvalid;
                dr_par    <= ~dr_par;
                dr_active <= 1'b1;
                dr_r      <= {LOG_PM{1'b0}};
                dr_c      <= 4'd0;
                pe_out_valid_d <= 1'b1;
            end else if (dr_active && (dr_c != 4'd0 || room)) begin
                // Feed value (dr_r, dr_c) this cycle.
                if (dr_c == 4'd15) begin
                    dr_c <= 4'd0;
                    if (dr_r == P_M - 1) dr_active <= 1'b0;
                    else                 dr_r <= dr_r + 1'b1;
                end else begin
                    dr_c <= dr_c + 4'd1;
                end
            end
        end
    end

    wire        rq_in_valid = dr_active && !pe_out_valid && (dr_c != 4'd0 || room);
    // pe_out_acc is stable during the drain: the next group's last k-word
    // is held back (stall_last) until the drain has finished.
    wire [31:0] rq_in_acc   = pe_out_acc[({dr_r, 4'b0000} + dr_c)*32 +: 32];
    wire [LOG_PM+4:0] rq_in_tag = {dr_par, dr_r, dr_c};
    wire        rq_out_valid;
    wire [7:0]  rq_out_q;
    wire [LOG_PM+4:0] rq_out_tag;

    npu_requant #(.TAGW(LOG_PM + 5)) u_requant (
        .clk(clk), .rst_n(rst_n_l),
        .mult(c_mult), .shift(c_shift), .zp(c_zp),
        .act_min(c_act_min), .act_max(c_act_max),
        .in_valid(rq_in_valid), .in_acc(rq_in_acc), .in_tag(rq_in_tag),
        .out_valid(rq_out_valid), .out_q(rq_out_q), .out_raw(), .out_tag(rq_out_tag));

    //========================================================================
    // PACKER: collect the 16 bytes of one output row segment, then push one
    // writer entry (skipped for padding rows beyond M).
    //========================================================================
    reg  [127:0] pk_data;
    reg  [  3:0] rq_inflight;              // values inside the requantiser
    wire         pk_par = rq_out_tag[LOG_PM+4];
    wire [LOG_PM-1:0] pk_r = rq_out_tag[LOG_PM+3:4];
    wire [3:0]   pk_c   = rq_out_tag[3:0];
    wire [127:0] pk_full = {rq_out_q, pk_data[127:8]};   // byte c lands at bits 8c
    wire         pk_push = rq_out_valid && (pk_c == 4'd15) &&
                           ({1'b0, pk_r} < tg_rvalid[pk_par]);
    wire [31:0]  pk_addr = tg_addr[pk_par] + pk_r * c_ldc;

    always @(posedge clk) begin
        if (rq_out_valid) pk_data <= pk_full;              // shift bytes in
    end
    always @(posedge clk or negedge rst_n_l) begin
        if (!rst_n_l) rq_inflight <= 4'd0;
        else rq_inflight <= rq_inflight + (rq_in_valid ? 4'd1 : 4'd0)
                                        - (rq_out_valid ? 4'd1 : 4'd0);
    end
    assign rq_busy = (rq_inflight != 4'd0) || rq_in_valid;

    // Writer strobes: byte c of the segment is written only if column n0+c < N.
    wire [15:0] pk_strb = tg_cmask[pk_par];

    //========================================================================
    // ELEMENTWISE ENGINE (EWRUN). It owns the reader and the writer while
    // ew_mode = 1; the GEMM state machines are idle then (and vice versa).
    //========================================================================
    wire         ew_rq_valid;
    wire [31:0]  ew_rq_addr;
    wire [15:0]  ew_rq_rw;
    wire [ 3:0]  ew_rq_dest;
    wire         ew_wq_valid;
    wire [31:0]  ew_wq_addr;
    wire [127:0] ew_wq_data;
    wire [15:0]  ew_wq_strb;
    wire         ew_busy;
    wire         rd_req_ready;             // the reader's req_ready
    assign rq_ready = rd_req_ready & ~ew_mode;

    npu_ew u_ew (
        .clk(clk), .rst_n(rst_n_l), .go(ew_go), .done(ew_done),
        .x_addr(c_a_addr), .y_addr(c_b_addr), .o_addr(c_c_addr),
        .rows(c_m), .cols(c_n),
        .op(c_ew_op), .xmode(c_ew_xmode), .ymode(c_ew_ymode), .lshift(c_ew_lsh),
        .x_off(c_ew_xoff), .y_off(c_ew_yoff),
        .x_mult(c_ew_xmult), .x_shift(c_ew_xsh), .y_mult(c_ew_ymult), .y_shift(c_ew_ysh),
        .o_mult(c_mult), .o_shift(c_shift), .zp(c_zp),
        .act_min(c_act_min), .act_max(c_act_max),
        .rq_valid(ew_rq_valid), .rq_ready(rd_req_ready & ew_mode), .rq_addr(ew_rq_addr),
        .rq_rw(ew_rq_rw), .rq_dest(ew_rq_dest),
        .bo_valid(bo_valid), .bo_dest(bo_dest), .bo_kw(bo_kw), .bo_data(bo_data),
        .sd_valid(sd_valid), .sd_dest(sd_dest), .rd_idle(rd_idle),
        .wq_valid(ew_wq_valid), .wq_addr(ew_wq_addr), .wq_data(ew_wq_data),
        .wq_strb(ew_wq_strb), .wq_count(wq_count), .wr_idle(wr_idle),
        .busy(ew_busy),
        .sum_raddr(sum_raddr), .sum_rdata(sum_rdata));

    // Writer queue input: the GEMM packer or the EW packer.
    wire         w_valid = ew_mode ? ew_wq_valid : pk_push;
    wire [31:0]  w_addr  = ew_mode ? ew_wq_addr  : pk_addr;
    wire [127:0] w_data  = ew_mode ? ew_wq_data  : pk_full;
    wire [15:0]  w_strb  = ew_mode ? ew_wq_strb  : pk_strb;

    npu_writer #(.LOGD(3)) u_writer (
        .clk(clk), .rst_n(rst_n_l),
        .wq_valid(w_valid), .wq_addr(w_addr), .wq_data(w_data), .wq_strb(w_strb),
        .wq_count(wq_count),
        .awaddr(M_AXI_AWADDR), .awlen(M_AXI_AWLEN), .awvalid(M_AXI_AWVALID), .awready(M_AXI_AWREADY),
        .wdata(M_AXI_WDATA), .wstrb(M_AXI_WSTRB), .wlast(M_AXI_WLAST), .wvalid(M_AXI_WVALID),
        .wready(M_AXI_WREADY), .bvalid(M_AXI_BVALID), .bready(M_AXI_BREADY),
        .idle(wr_idle));

    //========================================================================
    // READER
    //========================================================================
    npu_reader #(.MAX_OUT(4), .LOG_PM(LOG_PM)) u_reader (
        .clk(clk), .rst_n(rst_n_l),
        // request port: the GEMM fetch planner, or npu_ew (one contiguous row)
        .req_valid(ew_mode ? ew_rq_valid : rq_valid), .req_ready(rd_req_ready),
        .req_addr(ew_mode ? ew_rq_addr : rq_addr),
        .req_rows(ew_mode ? 16'd1 : rq_rows),
        .req_row_words(ew_mode ? ew_rq_rw : rq_rw),
        .req_stride(ew_mode ? {14'd0, ew_rq_rw, 2'b00} : rq_stride),
        .req_dest(ew_mode ? ew_rq_dest : rq_dest),
        .araddr(M_AXI_ARADDR), .arlen(M_AXI_ARLEN), .arvalid(M_AXI_ARVALID), .arready(M_AXI_ARREADY),
        .rdata(M_AXI_RDATA), .rlast(M_AXI_RLAST), .rvalid(M_AXI_RVALID), .rready(M_AXI_RREADY),
        .bo_valid(bo_valid), .bo_dest(bo_dest), .bo_row(bo_row), .bo_kw(bo_kw),
        .bo_grp_base(bo_grp), .bo_data(bo_data),
        .sd_valid(sd_valid), .sd_dest(sd_dest), .idle(rd_idle));

    //========================================================================
    // STATISTICS of the last RUN (read with STAT)
    //========================================================================
    always @(posedge clk or negedge rst_n_l) begin
        if (!rst_n_l) begin
            st_total <= 32'd0; st_busy <= 32'd0; st_wait_b <= 32'd0;
            st_wait_drain <= 32'd0; st_wait_a <= 32'd0;
        end else if (run_go || ew_go) begin           // a new RUN or EWRUN
            st_total <= 32'd1; st_busy <= 32'd0; st_wait_b <= 32'd0;
            st_wait_drain <= 32'd0; st_wait_a <= 32'd0;
        end else if (run_active && !run_finish) begin
            st_total <= st_total + 32'd1;
            if (issue || ew_busy)                        st_busy       <= st_busy + 32'd1;
            if (cs_state == CS_WAITB)                    st_wait_b     <= st_wait_b + 32'd1;
            if (cs_state == CS_GROUP && stall_last)      st_wait_drain <= st_wait_drain + 32'd1;
            if (cs_state == CS_WAITA)                    st_wait_a     <= st_wait_a + 32'd1;
        end
    end
endmodule
