`timescale 1ns / 1ps
//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : npu_pe_array.v                                                    //
//----------------------------------------------------------------------------//
// P_M x P_N output-stationary array of int8 4-wide dot-product PEs.          //
//                                                                            //
// Every cycle with in_valid = 1 the array receives                           //
//   * one 32-bit A word per row r    : A[m0 + r][4kw .. 4kw+3]  (4 int8)     //
//   * one 32-bit B word per column c : B[n0 + c][4kw .. 4kw+3]  (4 int8)     //
// and PE(r, c) accumulates                                                   //
//   acc(r, c) += sum_{i=0..3} (a_i + a_off) * (b_i + b_off)                  //
// The A word of row r is shared by the P_N PEs of that row and the B word of //
// column c by the P_M PEs of that column: P_M + P_N words feed               //
// 4 * P_M * P_N multiply-accumulates per cycle (2 x 16 -> 128 MAC/cycle).    //
//                                                                            //
// in_first marks the first k-word of an output group: the accumulator then  //
// starts from the bias of its column instead of from its old value, so the   //
// bias add costs nothing. in_last marks the last k-word: the finished sums   //
// are copied to out_acc and out_valid pulses for one cycle. The consumer     //
// (the drain in NPU.v) must have read out_acc before the next in_last        //
// reaches the end of the pipeline; NPU.v guarantees that.                    //
//                                                                            //
// Operand ranges: a, b are int8; a_off, b_off are the TFLite offsets         //
// (-zero_point, so -127..+128). a + a_off is in -255..+255, which needs 9    //
// bits; 10-bit signed arithmetic is used for margin. One product fits in 19  //
// bits, the sum of four in 21, and |acc| <= 512 words * 4 * 255 * 255 + bias //
// stays far inside int32 for K <= 2048.                                      //
//                                                                            //
// Pipeline (cycle 0 = the words are on the inputs):                          //
//   S1 (1) register the inputs                                               //
//   S2 (2) add the offsets          (once per row / per column, shared)      //
//   S3 (3) 4 products per PE        (DSP48E1 multipliers)                     //
//   S4 (4) sum of the 4 products                                             //
//   S5 (5) accumulate; on in_last also copy to out_acc, out_valid = 1        //
//                                                                            //
// Tested by: sim/tb_npu.cpp (random GEMMs through NPU.v, bit-exact checks).   //
//============================================================================//
module npu_pe_array #(
    parameter P_M = 2,                     // rows of the array (A rows per group)
    parameter P_N = 16                     // columns (B rows = output channels per tile)
) (
    input                        clk,
    input                        rst_n,     // asynchronous, active low (control only)
    // operand stream
    input                        in_valid,  // words below are valid this cycle
    input                        in_first,  // first k-word of an output group
    input                        in_last,   // last k-word of an output group
    input                        in_half,   // which bias bank belongs to this group
    input      [P_M*32-1:0]      a_words,   // row r in bits [32r +: 32]
    input      [P_N*32-1:0]      b_words,   // column c in bits [32c +: 32]
    // constants of the RUN
    input      [9:0]             a_off,     // signed offset added to every A byte
    input      [9:0]             b_off,     // signed offset added to every B byte
    input      [2*P_N*32-1:0]    bias_bus,  // {half 1, half 0}, column c of half h
                                            //   in bits [(h*P_N + c)*32 +: 32]
    // results
    output reg                   out_valid, // out_acc holds a finished group
    output reg [P_M*P_N*32-1:0]  out_acc    // PE(r,c) in bits [(r*P_N + c)*32 +: 32]
);
    //------------------------------------------------------------------------
    // Control pipeline: {valid, first, last, half} travels with the data.
    // ctl_sK = control of the data held in stage K's registers.
    //------------------------------------------------------------------------
    reg [3:0] ctl_s1, ctl_s2, ctl_s3, ctl_s4;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ctl_s1 <= 4'd0; ctl_s2 <= 4'd0; ctl_s3 <= 4'd0; ctl_s4 <= 4'd0;
        end else begin
            ctl_s1 <= {in_valid, in_first, in_last, in_half};
            ctl_s2 <= ctl_s1;
            ctl_s3 <= ctl_s2;
            ctl_s4 <= ctl_s3;
        end
    end
    wire v4 = ctl_s4[3];                   // stage-4 data is valid
    wire f4 = ctl_s4[2];                   //   ... and starts a group
    wire l4 = ctl_s4[1];                   //   ... and ends a group
    wire h4 = ctl_s4[0];                   //   ... bias half of that group

    //------------------------------------------------------------------------
    // S1: register the incoming words (they come straight from block RAM, so
    // this register absorbs the RAM-to-array routing delay).
    //------------------------------------------------------------------------
    reg [P_M*32-1:0] a_s1;
    reg [P_N*32-1:0] b_s1;
    always @(posedge clk) begin
        a_s1 <= a_words;
        b_s1 <= b_words;
    end

    //------------------------------------------------------------------------
    // S2: byte + offset, computed once per row word and once per column word
    // (the result is shared by all PEs of that row / column).
    // a_s2[(r*4 + i)*10 +: 10] = int8(byte i of row r) + a_off
    //------------------------------------------------------------------------
    reg [P_M*4*10-1:0] a_s2;
    reg [P_N*4*10-1:0] b_s2;
    genvar r, c, i;
    generate
        for (r = 0; r < P_M; r = r + 1) begin : g_aoff
            for (i = 0; i < 4; i = i + 1) begin : g_byte
                // sign-extend the byte to 10 bits, then add the 10-bit offset
                wire signed [9:0] a10 = {{2{a_s1[32*r + 8*i + 7]}}, a_s1[32*r + 8*i +: 8]};
                always @(posedge clk) a_s2[(r*4 + i)*10 +: 10] <= a10 + $signed(a_off);
            end
        end
        for (c = 0; c < P_N; c = c + 1) begin : g_boff
            for (i = 0; i < 4; i = i + 1) begin : g_byte
                wire signed [9:0] b10 = {{2{b_s1[32*c + 8*i + 7]}}, b_s1[32*c + 8*i +: 8]};
                always @(posedge clk) b_s2[(c*4 + i)*10 +: 10] <= b10 + $signed(b_off);
            end
        end
    endgenerate

    //------------------------------------------------------------------------
    // S3..S5: the PEs.
    //------------------------------------------------------------------------
    generate
        for (r = 0; r < P_M; r = r + 1) begin : g_row
            for (c = 0; c < P_N; c = c + 1) begin : g_col
                // operands of this PE (shared wires, no extra logic)
                wire signed [9:0] a0 = a_s2[(r*4 + 0)*10 +: 10];
                wire signed [9:0] a1 = a_s2[(r*4 + 1)*10 +: 10];
                wire signed [9:0] a2 = a_s2[(r*4 + 2)*10 +: 10];
                wire signed [9:0] a3 = a_s2[(r*4 + 3)*10 +: 10];
                wire signed [9:0] b0 = b_s2[(c*4 + 0)*10 +: 10];
                wire signed [9:0] b1 = b_s2[(c*4 + 1)*10 +: 10];
                wire signed [9:0] b2 = b_s2[(c*4 + 2)*10 +: 10];
                wire signed [9:0] b3 = b_s2[(c*4 + 3)*10 +: 10];

                // S3: four 10 x 10 signed products, one DSP48E1 each.
                (* use_dsp = "yes" *) reg signed [19:0] p0, p1, p2, p3;
                always @(posedge clk) begin
                    p0 <= a0 * b0;
                    p1 <= a1 * b1;
                    p2 <= a2 * b2;
                    p3 <= a3 * b3;
                end

                // S4: dot product of the four lanes.
                reg signed [21:0] dot;
                always @(posedge clk) dot <= (p0 + p1) + (p2 + p3);

                // S5: accumulate. A group starts from the column's bias.
                reg  signed [31:0] acc;
                wire signed [31:0] bias_c = bias_bus[(h4*P_N + c)*32 +: 32];
                wire signed [31:0] base   = f4 ? bias_c : acc;    // value to add to
                wire signed [31:0] sum    = base + dot;           // dot sign-extends
                always @(posedge clk) begin
                    if (v4) acc <= sum;                            // hold when idle
                    if (v4 && l4) out_acc[(r*P_N + c)*32 +: 32] <= sum;
                end
            end
        end
    endgenerate

    // out_valid: one pulse per finished group (same cycle out_acc is written,
    // so the consumer sees valid data together with out_valid = 1).
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) out_valid <= 1'b0;
        else        out_valid <= v4 & l4;
    end
endmodule
