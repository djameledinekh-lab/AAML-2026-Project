`timescale 1ns / 1ps
//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : npu_writer.v                                                      //
//----------------------------------------------------------------------------//
// AXI4 write engine of the NPU. Each queue entry is one 16-byte output row   //
// segment (P_N = 16 int8 results of one output row) and becomes one          //
// 4-beat INCR burst:                                                         //
//   AW : address = entry address (16-byte aligned, so the burst never        //
//        crosses a 4 KiB boundary), AWLEN = 3                                //
//   W  : 4 beats of 32 bits, WSTRB from the entry (a 0 strobe bit leaves     //
//        that byte of memory untouched: used for the columns beyond N)       //
//   B  : responses are only counted (BREADY = 1)                             //
//                                                                            //
// The queue is a DEPTH-entry circular buffer with three pointers:            //
//   wp : next free entry (producer, the packer in NPU.v)                     //
//   ap : next entry whose AW has not been sent                               //
//   dp : next entry whose W beats have not been sent (dp <= ap <= wp)        //
// AW runs ahead of W (allowed by AXI, and it hides the AW handshake), and W  //
// of an entry starts only after its AW was accepted. An entry is free again //
// after its last W beat. idle = queue empty and every B response received,   //
// i.e. every byte is in DDR3: NPU.v waits for it before NPU_done.            //
//                                                                            //
// Tested by: sim/tb_npu.cpp (random AWREADY/WREADY/BVALID delays).           //
//============================================================================//
module npu_writer #(
    parameter LOGD = 3                     // queue depth = 2**LOGD entries
) (
    input              clk,
    input              rst_n,              // asynchronous, active low
    // ---- queue input ----
    input              wq_valid,           // push one entry this cycle
    input      [ 31:0] wq_addr,            // 16-byte aligned byte address
    input      [127:0] wq_data,            // beat j = bits [32j +: 32]
    input      [ 15:0] wq_strb,            // beat j = bits [4j +: 4]
    output     [LOGD:0] wq_count,          // entries in use (producer flow control)
    // ---- AXI4 AW ----
    output     [ 31:0] awaddr,
    output     [  7:0] awlen,
    output             awvalid,
    input              awready,
    // ---- AXI4 W ----
    output     [ 31:0] wdata,
    output     [  3:0] wstrb,
    output             wlast,
    output             wvalid,
    input              wready,
    // ---- AXI4 B ----
    input              bvalid,
    output             bready,
    // ---- status ----
    output             idle
);
    localparam DEPTH = (1 << LOGD);

    // Queue storage (small: distributed RAM / registers).
    reg [ 31:0] q_addr [0:DEPTH-1];
    reg [127:0] q_data [0:DEPTH-1];
    reg [ 15:0] q_strb [0:DEPTH-1];

    reg [LOGD:0] wp, ap, dp;               // extra MSB distinguishes full/empty
    reg [   1:0] beat;                     // W beat of entry dp being sent
    reg [   7:0] b_pend;                   // AWs sent whose B has not arrived

    assign wq_count = wp - dp;

    // ---- producer side ----
    always @(posedge clk) begin
        if (wq_valid) begin
            q_addr[wp[LOGD-1:0]] <= wq_addr;
            q_data[wp[LOGD-1:0]] <= wq_data;
            q_strb[wp[LOGD-1:0]] <= wq_strb;
        end
    end

    // ---- AW channel: entry ap, as soon as it exists ----
    assign awvalid = (ap != wp);
    assign awaddr  = q_addr[ap[LOGD-1:0]];
    assign awlen   = 8'd3;                 // 4 beats
    wire   aw_fire = awvalid && awready;

    // ---- W channel: entry dp, only after its AW was accepted (dp != ap) ----
    assign wvalid = (dp != ap);
    assign wdata  = q_data[dp[LOGD-1:0]][32*beat +: 32];
    assign wstrb  = q_strb[dp[LOGD-1:0]][ 4*beat +:  4];
    assign wlast  = (beat == 2'd3);
    wire   w_fire = wvalid && wready;

    assign bready = 1'b1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wp     <= {(LOGD+1){1'b0}};
            ap     <= {(LOGD+1){1'b0}};
            dp     <= {(LOGD+1){1'b0}};
            beat   <= 2'd0;
            b_pend <= 8'd0;
        end else begin
            if (wq_valid) wp <= wp + 1'b1;
            if (aw_fire)  ap <= ap + 1'b1;
            if (w_fire) begin
                beat <= beat + 2'd1;           // wraps 3 -> 0 after WLAST
                if (wlast) dp <= dp + 1'b1;    // entry fully sent, free it
            end
            b_pend <= b_pend + (aw_fire ? 8'd1 : 8'd0) - (bvalid ? 8'd1 : 8'd0);
        end
    end

    assign idle = (wp == dp) && (b_pend == 8'd0);
endmodule
