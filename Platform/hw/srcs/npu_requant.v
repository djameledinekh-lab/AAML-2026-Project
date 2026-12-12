`timescale 1ns / 1ps
//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : npu_requant.v                                                     //
//----------------------------------------------------------------------------//
// Pipelined int32 -> int8 requantiser, bit-exact with TFLite Micro's         //
//                                                                            //
//   out = clamp( MultiplyByQuantizedMultiplier(acc, mult, shift) + zp,       //
//                act_min, act_max )                                          //
//                                                                            //
// where MultiplyByQuantizedMultiplier is the gemmlowp ("double rounding")    //
// version in tensorflow/lite/kernels/internal/common.h (this TFLM build does //
// not define TFLITE_SINGLE_ROUNDING):                                        //
//                                                                            //
//   left  = shift > 0 ? shift : 0      right = shift > 0 ? 0 : -shift        //
//   x     = acc << left                                (int32, wraps)        //
//   ab    = (int64) x * mult                                                 //
//   nudge = ab >= 0 ? 2^30 : 1 - 2^30                                        //
//   h     = (ab + nudge) / 2^31        (C division: truncates toward zero)   //
//   mask  = 2^right - 1, rem = h & mask                                      //
//   thr   = (mask >> 1) + (h < 0 ? 1 : 0)                                    //
//   q     = (h >> right) + (rem > thr ? 1 : 0)   (>> arithmetic)             //
//                                                                            //
// SaturatingRoundingDoublingHighMul's overflow case (x == mult == INT32_MIN) //
// cannot happen: TFLite's QuantizeMultiplier always returns mult >= 0.       //
//                                                                            //
// One value enters per cycle (in_valid), it leaves LAT = 7 cycles later with //
// the same tag. mult/shift/zp/act_* are configuration registers that stay    //
// constant during a RUN, so they are not pipelined.                          //
//                                                                            //
// Tested by: sim/tb_npu.cpp against TFLM's own MultiplyByQuantizedMultiplier //
// (random acc/mult/shift, plus every GEMM result of the random GEMM tests).  //
//============================================================================//
module npu_requant #(
    parameter TAGW = 8                     // width of the user tag carried along
) (
    input                    clk,
    input                    rst_n,        // asynchronous, active low (control only)
    // configuration (constant during a RUN)
    input      [31:0]        mult,         // quantized multiplier, >= 0
    input      [ 7:0]        shift,        // signed exponent, -31 .. +30
    input      [31:0]        zp,           // output zero point (sign-extended int8)
    input      [31:0]        act_min,      // lower clamp (sign-extended int8)
    input      [31:0]        act_max,      // upper clamp (sign-extended int8)
    // input stream
    input                    in_valid,     // acc is valid this cycle
    input      [31:0]        in_acc,       // int32 accumulator (bias already added)
    input      [TAGW-1:0]    in_tag,       // carried unchanged to the output
    // output stream (LAT = 7 cycles after the input)
    output                   out_valid,
    output     [ 7:0]        out_q,        // int8 result
    output     [31:0]        out_raw,      // MBQM result before zp/clamp (same
                                           //   cycle as out_q; used by npu_ew
                                           //   to build its input tables)
    output     [TAGW-1:0]    out_tag
);
    //------------------------------------------------------------------------
    // Static decode of the shift (configuration, so plain wires).
    //------------------------------------------------------------------------
    wire signed [7:0] shift_s   = shift;
    wire        [4:0] left_sh   = (shift_s > 0) ? shift_s[4:0] : 5'd0;      // 0..30
    wire        [5:0] right_amt = (shift_s > 0) ? 6'd0 : (-shift_s);          // 0..31
    wire        [4:0] right_sh  = right_amt[4:0];
    // mask = 2^right - 1 and threshold base = mask >> 1 (both >= 0).
    wire       [31:0] rmask     = (32'd1 << right_sh) - 32'd1;
    wire       [31:0] rthr0     = rmask >> 1;

    //------------------------------------------------------------------------
    // Valid/tag pipeline: 7 stages, one per datapath register stage below.
    //------------------------------------------------------------------------
    reg [6:0]       v_pipe;                // v_pipe[i] = stage i+1 holds a value
    reg [TAGW-1:0]  t_pipe [0:6];          // tags, same alignment
    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) v_pipe <= 7'd0;
        else        v_pipe <= {v_pipe[5:0], in_valid};
    end
    always @(posedge clk) begin
        t_pipe[0] <= in_tag;
        for (i = 1; i < 7; i = i + 1) t_pipe[i] <= t_pipe[i-1];
    end
    assign out_valid = v_pipe[6];
    assign out_tag   = t_pipe[6];

    //------------------------------------------------------------------------
    // Datapath. No reset: values are only meaningful when their valid bit is.
    //------------------------------------------------------------------------
    // R1: x = acc << left (two's complement wrap, like the C code's int32).
    reg signed [31:0] x_r;
    always @(posedge clk) x_r <= in_acc << left_sh;

    // R2: register the multiplier operands (lets Vivado use DSP input regs).
    reg signed [31:0] xa_r, mb_r;
    always @(posedge clk) begin
        xa_r <= x_r;
        mb_r <= mult;
    end

    // R3: 32 x 32 signed product (4 DSP48E1 slices).
    (* use_dsp = "yes" *) reg signed [63:0] ab_r;
    always @(posedge clk) ab_r <= xa_r * mb_r;

    // R4: add the rounding nudge. ab >= 0 -> +2^30, ab < 0 -> 1 - 2^30.
    reg signed [63:0] t_r;
    always @(posedge clk)
        t_r <= ab_r + (ab_r[63] ? 64'sd1 - 64'sd1073741824 : 64'sd1073741824);

    // R5: h = t / 2^31 truncated toward zero. For t < 0 an arithmetic shift
    // would round toward -infinity, so add 2^31 - 1 first. The result always
    // fits in 32 bits (|x * mult| < 2^62).
    reg signed [31:0] h_r;
    wire signed [63:0] t_adj = t_r + (t_r[63] ? 64'sd2147483647 : 64'sd0);
    always @(posedge clk) h_r <= t_adj[62:31];

    // R6: rounding divide by 2^right (gemmlowp RoundingDivideByPOT).
    reg signed [31:0] q_r;
    wire       [31:0] rem = h_r & rmask;                       // h mod 2^right
    wire       [31:0] thr = rthr0 + {31'd0, h_r[31]};          // +1 if h < 0
    always @(posedge clk) q_r <= (h_r >>> right_sh) + ((rem > thr) ? 32'sd1 : 32'sd0);

    // R7: add the output zero point and clamp to the activation range.
    reg [7:0] y_r;
    wire signed [31:0] y_full = q_r + $signed(zp);
    always @(posedge clk) begin
        if (y_full < $signed(act_min))      y_r <= act_min[7:0];
        else if (y_full > $signed(act_max)) y_r <= act_max[7:0];
        else                                y_r <= y_full[7:0];
    end
    assign out_q = y_r;

    // Raw MBQM value aligned with out_q (one more register after R6).
    reg [31:0] raw_r;
    always @(posedge clk) raw_r <= q_r;
    assign out_raw = raw_r;
endmodule
