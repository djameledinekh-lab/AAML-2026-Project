`timescale 1ns / 1ps
//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : npu_reader.v                                                      //
//----------------------------------------------------------------------------//
// AXI4 read engine of the NPU: turns "stream" requests into INCR bursts and  //
// labels every returned beat with where it belongs.                          //
//                                                                            //
// A stream request describes a 2-D block of 32-bit words in DDR3:            //
//   rows      : number of rows                                               //
//   row_words : words per row (the logical row length, e.g. K/4)             //
//   stride    : bytes from one row start to the next (multiple of 4)         //
//   addr      : byte address of row 0 (multiple of 4)                        //
//   dest      : a tag that tells NPU.v which buffer the beats go to          //
//                                                                            //
// AR side (address generation)                                               //
//   * If the rows are back to back (stride == 4 * row_words) the block is    //
//     one contiguous segment, otherwise one segment per row.                  //
//   * Each segment is cut into bursts of at most 256 beats (AXI4 INCR limit) //
//     that never cross a 4 KiB boundary (AXI4 rule).                          //
//   * Up to MAX_OUT bursts may be in flight (issued, last beat not yet       //
//     received), so the DDR3 latency of one burst hides behind the data of   //
//     the others.                                                            //
//                                                                            //
// R side (data labelling)                                                    //
//   AXI returns the beats of bursts with the same ID in order, and this      //
//   master always uses ID 0, so beats arrive exactly in request order. A     //
//   small FIFO holds {dest, rows, row_words} of every accepted stream; the R //
//   side walks (row, kw) through the head entry and pops it after the last   //
//   beat of the stream. Each beat leaves on bo_* with                        //
//     bo_row      : row index inside the stream                              //
//     bo_kw       : word index inside the row                                //
//     bo_grp_base : (bo_row / P_M) * row_words, the buffer-A word address of //
//                   column 0 of that row (buffer A stores row r in bank      //
//                   r % P_M), computed incrementally (no multiplier)         //
//   and sd_valid pulses with the dest tag when a stream is complete.         //
//   RREADY is always 1: every destination is a RAM that can always accept.   //
//   NPU.v only requests a stream when its destination is free.              //
//                                                                            //
// Tested by: sim/tb_npu.cpp (random AR/R latencies and RVALID gaps).          //
//============================================================================//
module npu_reader #(
    parameter MAX_OUT = 4,                 // bursts in flight at most
    parameter LOG_PM  = 1                  // log2(P_M): rows per buffer-A group
) (
    input             clk,
    input             rst_n,               // asynchronous, active low
    // ---- stream request (valid/ready handshake) ----
    input             req_valid,
    output            req_ready,
    input      [31:0] req_addr,
    input      [15:0] req_rows,
    input      [15:0] req_row_words,
    input      [31:0] req_stride,
    input      [ 3:0] req_dest,
    // ---- AXI4 AR channel ----
    output reg [31:0] araddr,
    output reg [ 7:0] arlen,
    output reg        arvalid,
    input             arready,
    // ---- AXI4 R channel ----
    input      [31:0] rdata,
    input             rlast,
    input             rvalid,
    output            rready,
    // ---- labelled beats ----
    output reg        bo_valid,
    output reg [ 3:0] bo_dest,
    output reg [15:0] bo_row,
    output reg [15:0] bo_kw,
    output reg [15:0] bo_grp_base,
    output reg [31:0] bo_data,
    // ---- stream completion ----
    output reg        sd_valid,
    output reg [ 3:0] sd_dest,
    // ---- status ----
    output            idle                 // nothing requested and not finished
);
    assign rready = 1'b1;

    //========================================================================
    // Stream FIFO: {dest, rows, row_words} of accepted streams, 4 entries.
    //========================================================================
    reg  [ 3:0] sf_dest [0:3];
    reg  [15:0] sf_rows [0:3];
    reg  [15:0] sf_rw   [0:3];
    reg  [ 2:0] sf_wp, sf_rp;              // 3-bit pointers: bit 2 = wrap
    wire        sf_empty = (sf_wp == sf_rp);
    wire        sf_full  = (sf_wp[1:0] == sf_rp[1:0]) && (sf_wp[2] != sf_rp[2]);

    //========================================================================
    // AR side
    //========================================================================
    localparam [1:0] AR_IDLE = 2'd0,       // no request being cut into bursts
                     AR_CALC = 2'd1,       // compute the next burst
                     AR_SEND = 2'd2;       // ARVALID = 1, waiting for ARREADY

    reg  [ 1:0] ar_state;
    reg  [31:0] seg_addr;                  // byte address of the next burst
    reg  [31:0] seg_left;                  // words left in the current segment
    reg  [31:0] seg_words;                 // words per segment
    reg  [15:0] segs_left;                 // segments left, including current
    reg  [31:0] row_addr;                  // start of the current segment
    reg  [31:0] stride_r;                  // row stride (bytes)
    reg  [ 8:0] burst_len;                 // beats of the burst being sent
    reg  [ 3:0] outstanding;               // bursts issued, RLAST not seen

    // Accept a request only from AR_IDLE and when its descriptor fits.
    assign req_ready = (ar_state == AR_IDLE) && !sf_full;
    wire   req_fire  = req_valid && req_ready;

    // Burst length = min(words left, 256, words to the next 4 KiB boundary).
    wire [10:0] to_4k   = 11'd1024 - {1'b0, seg_addr[11:2]};    // 1..1024
    wire [31:0] cap_a   = (seg_left < 32'd256) ? seg_left : 32'd256;
    wire [31:0] len_w   = (cap_a < {21'd0, to_4k}) ? cap_a : {21'd0, to_4k};

    wire ar_fire = arvalid && arready;
    wire r_fire  = rvalid && rready;
    wire r_end   = r_fire && rlast;        // a burst has finished

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ar_state  <= AR_IDLE;
            arvalid   <= 1'b0;
            araddr    <= 32'd0;
            arlen     <= 8'd0;
            seg_addr  <= 32'd0;
            seg_left  <= 32'd0;
            seg_words <= 32'd0;
            segs_left <= 16'd0;
            row_addr  <= 32'd0;
            stride_r  <= 32'd0;
            burst_len <= 9'd0;
        end else begin
            case (ar_state)
                AR_IDLE: if (req_fire) begin
                    // Contiguous rows -> one segment of rows*row_words words.
                    if (req_stride == {14'd0, req_row_words, 2'b00}) begin
                        seg_words <= req_rows * req_row_words;
                        seg_left  <= req_rows * req_row_words;
                        segs_left <= 16'd1;
                    end else begin
                        seg_words <= {16'd0, req_row_words};
                        seg_left  <= {16'd0, req_row_words};
                        segs_left <= req_rows;
                    end
                    seg_addr <= req_addr;
                    row_addr <= req_addr;
                    stride_r <= req_stride;
                    ar_state <= AR_CALC;
                end

                AR_CALC: if (outstanding < MAX_OUT) begin
                    // Room for one more burst: put it on the AR channel.
                    araddr    <= seg_addr;
                    arlen     <= len_w[7:0] - 8'd1;   // AXI: beats - 1
                    burst_len <= len_w[8:0];
                    arvalid   <= 1'b1;
                    ar_state  <= AR_SEND;
                end

                AR_SEND: if (ar_fire) begin
                    arvalid <= 1'b0;
                    if (seg_left == {23'd0, burst_len}) begin
                        // Segment finished: next row, or the request is done.
                        if (segs_left == 16'd1) begin
                            ar_state <= AR_IDLE;
                        end else begin
                            segs_left <= segs_left - 16'd1;
                            row_addr  <= row_addr + stride_r;
                            seg_addr  <= row_addr + stride_r;
                            seg_left  <= seg_words;
                            ar_state  <= AR_CALC;
                        end
                    end else begin
                        seg_addr <= seg_addr + {21'd0, burst_len, 2'b00};
                        seg_left <= seg_left - {23'd0, burst_len};
                        ar_state <= AR_CALC;
                    end
                end

                default: ar_state <= AR_IDLE;
            endcase
        end
    end

    // Bursts in flight: +1 on an AR handshake, -1 on the last beat of a burst.
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) outstanding <= 4'd0;
        else outstanding <= outstanding + (ar_fire ? 4'd1 : 4'd0) - (r_end ? 4'd1 : 4'd0);
    end

    //========================================================================
    // Stream FIFO write (AR side accepts) and read (R side finishes)
    //========================================================================
    reg  [15:0] r_row, r_kw, r_grp;        // position of the next beat
    wire [ 1:0] hd = sf_rp[1:0];           // head entry
    wire        row_end    = (r_kw  == sf_rw[hd]   - 16'd1);
    wire        stream_end = row_end && (r_row == sf_rows[hd] - 16'd1);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sf_wp <= 3'd0;
        end else if (req_fire) begin
            sf_dest[sf_wp[1:0]] <= req_dest;
            sf_rows[sf_wp[1:0]] <= req_rows;
            sf_rw  [sf_wp[1:0]] <= req_row_words;
            sf_wp <= sf_wp + 3'd1;
        end
    end

    //========================================================================
    // R side: label each beat, advance (row, kw), pop finished streams.
    //========================================================================
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sf_rp       <= 3'd0;
            r_row       <= 16'd0;
            r_kw        <= 16'd0;
            r_grp       <= 16'd0;
            bo_valid    <= 1'b0;
            bo_dest     <= 4'd0;
            bo_row      <= 16'd0;
            bo_kw       <= 16'd0;
            bo_grp_base <= 16'd0;
            bo_data     <= 32'd0;
            sd_valid    <= 1'b0;
            sd_dest     <= 4'd0;
        end else begin
            bo_valid <= 1'b0;
            sd_valid <= 1'b0;
            if (r_fire && !sf_empty) begin
                // Label this beat with the position it was computed for.
                bo_valid    <= 1'b1;
                bo_dest     <= sf_dest[hd];
                bo_row      <= r_row;
                bo_kw       <= r_kw;
                bo_grp_base <= r_grp;
                bo_data     <= rdata;
                if (stream_end) begin
                    // Last beat of the stream: report it, pop the descriptor.
                    sd_valid <= 1'b1;
                    sd_dest  <= sf_dest[hd];
                    sf_rp    <= sf_rp + 3'd1;
                    r_row    <= 16'd0;
                    r_kw     <= 16'd0;
                    r_grp    <= 16'd0;
                end else if (row_end) begin
                    // Next row. Buffer-A group base moves on after the last
                    // row of a group of P_M rows.
                    r_kw  <= 16'd0;
                    r_row <= r_row + 16'd1;
                    if (&r_row[LOG_PM-1:0]) r_grp <= r_grp + sf_rw[hd];
                end else begin
                    r_kw <= r_kw + 16'd1;
                end
            end
        end
    end

    assign idle = (ar_state == AR_IDLE) && (outstanding == 4'd0) && sf_empty && !req_valid;
endmodule
