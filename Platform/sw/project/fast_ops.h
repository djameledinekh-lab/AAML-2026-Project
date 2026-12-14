//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : sw/project/fast_ops.h                                             //
//----------------------------------------------------------------------------//
// Bit-exact fast versions of the non-GEMM int8 operators of BERT-Medium.     //
// Each function computes exactly the integer arithmetic of the TFLM          //
// reference kernel it replaces (same formulas, same rounding, same order),  //
// only organised differently:                                                //
//                                                                            //
// * Binary elementwise ADD / SUB / MUL / SQUARED_DIFFERENCE.                 //
//   In the reference, each input is offset and rescaled independently       //
//   before the two are combined:  scaled_i = MBQM_i((x_i + off_i) << ls).    //
//   scaled_i depends on one int8 value only, so it is tabulated once per    //
//   call (256 entries per input); per element there remain two table reads, //
//   one combine (+, -, *, (.)^2) and the output requantisation. Broadcast    //
//   shapes are walked with strides instead of the reference's per-element   //
//   index arithmetic (BroadcastXxx4DSlow).                                   //
//   When one input is a single value (constant scalar), the output is a     //
//   function of one int8: a 256-byte output table, one load per element.    //
//   Large outputs whose broadcast pattern is one of the NPU elementwise      //
//   engine's layouts (same shape, row vector, column vector, scalar) are     //
//   sent to the engine instead (npu_driver.h, NpuEw), which builds the same  //
//   tables in hardware and produces one output byte per cycle.               //
// * SOFTMAX int8 -> int8: exp() of the 256 possible (x - row max) values is  //
//   tabulated once per call instead of being evaluated twice per element.   //
//   With diff_min = 0 (all of BERT-Medium) only the number of row maxima     //
//   matters, and no exp() is needed (softmax_uniform.h).                     //
// * MEAN over the last axis: plain row sums, then a search in a table of    //
//   thresholds built with the reference's float formula (mean_table.h).     //
// * TRANSPOSE of 4-D int8 tensors that keep the last axis: memcpy of rows.  //
//                                                                            //
// Checked bit for bit against the reference build on the host               //
// (Platform/sw/host: 5 public + random inputs, whole model).                 //
//============================================================================//
#ifndef PLATFORM_SW_PROJECT_FAST_OPS_H_
#define PLATFORM_SW_PROJECT_FAST_OPS_H_

#include <stdint.h>

#include "tensorflow/lite/kernels/internal/types.h"

namespace fast_ops {

enum BinaryKind { kAdd = 0, kSub = 1, kMul = 2, kSqDiff = 3 };

// Evaluates the reference arithmetic of `kind` for one pair of int8 values
// (used for constant detection at Prepare time and by the table builders).
int8_t BinaryScalar(BinaryKind kind, const tflite::ArithmeticParams& p, int8_t x,
                    int8_t y);

// out = kind(in1, in2) with TFLite broadcasting (up to 5-D, any pattern).
// Runs on the NPU elementwise engine when the output has at least
// kNpuEwMinElements bytes and the job fits the engine, else on the CPU.
// Returns false if the shapes are not supported (caller falls back).
constexpr int kNpuEwMinElements = 1024;
bool BinaryInt8(BinaryKind kind, const tflite::ArithmeticParams& p,
                const tflite::RuntimeShape& s1, const int8_t* d1,
                const tflite::RuntimeShape& s2, const int8_t* d2,
                const tflite::RuntimeShape& so, int8_t* out);

// True if kind(x, y) gives the same value for all 256 x (y fixed, the
// constant operand) when `const_is_second`, or all 256 y otherwise.
bool BinaryConstantOutput(BinaryKind kind, const tflite::ArithmeticParams& p,
                          int8_t const_value, bool const_is_second, int8_t* out_value);

// Softmax int8 -> int8 over the last axis (reference_ops::Softmax).
void SoftmaxInt8(const tflite::SoftmaxParams& params, const tflite::RuntimeShape& shape,
                 const int8_t* in, int8_t* out);

// MEAN of int8 over the last axis only (keep_dims or not). Mirrors
// reference_ops::QuantizedMeanOrSum (scales differ) or reference_ops::Mean
// (same scale and zero point). Returns false if not applicable.
// row_sums: the int8 row sums of `in` if already known (NpuRowSums), else
// nullptr (the rows are summed here).
// thresholds: table built at Prepare time (mean_table.h) that replaces the
// float formula when the scales differ, or nullptr.
bool MeanLastAxisInt8(const int8_t* in, int rows, int depth, int8_t* out,
                      bool same_quant, int32_t input_zp, float input_scale,
                      int32_t output_zp, float output_scale,
                      const int32_t* row_sums = nullptr,
                      const int32_t* thresholds = nullptr);

// Row sums of `data` (rows x cols int8) kept by the NPU elementwise engine,
// if `data` is exactly the output of the last elementwise job and that job
// was run by the operator that ran just before the caller (op sequence of
// bert_plan.h); nullptr otherwise. The caller must also have checked, with
// BertPlanInputFromPreviousOp, that no unpatched operator ran in between.
const int32_t* NpuRowSums(const int8_t* data, int rows, int cols);

// 4-D int8 transpose whose permutation keeps the last axis (perm[3] == 3):
// copies contiguous runs of the last dimension. Tensors of at least
// kNpuCopyMinBytes with 4-byte runs are copied by the NPU (one GEMM per
// head against an identity matrix, an exact strided copy); otherwise memcpy.
// Returns false if the permutation moves the last axis.
constexpr int kNpuCopyMinBytes = 8192;
// out_slice_axis >= 0: only the elements at index 0 of that OUTPUT axis are
// written (row-0-only tensors, bert_plan.h); -1: the whole tensor.
bool TransposeInt8(const int32_t* perm, int rank, const tflite::RuntimeShape& in_shape,
                   const int8_t* in, int8_t* out, int out_slice_axis = -1);

// Copies only index 0 of `axis` of a tensor of the given shape (RESHAPE of a
// row-0-only tensor: same element order in input and output).
void CopySlice0(const tflite::RuntimeShape& shape, int axis, const int8_t* in, int8_t* out);

// Swaps the last two axes of an int8 tensor [..., R, C] -> [..., C, R] (the
// RHS transposition of TFLM's BATCH_MATMUL when adj_y is false). On the NPU
// when R * C >= kNpuCopyMinBytes and C % 4 == 0, C <= 128: per batch entry
// one GEMM out[c][r] = sum_k I[c][k] * in[r][k] = in[r][c] (identity
// requantisation, see TransposeInt8). Returns false if not applicable.
bool TransposeLast2Int8(const tflite::RuntimeShape& shape, const int8_t* in, int8_t* out);

// BATCH_MATMUL int8 whose left operand holds the same value c in every
// element (a constant softmax output). replicate = false writes output row 0
// of each batch only (row-0-only output, bert_plan.h). For every output row m:
//   out[b][m][n] = requant( sum_k (c + in_off) * (rhs[b][k][n] + f_off) )
//                = requant( (c + in_off) * (colsum_b[n] + K * f_off) ),
// exact in int32 (distributivity), so one column sum of the right operand
// per batch replaces the K x M x N products. rhs is [B][K][N]
// (rhs_transposed = false) or [B][N][K] (adj_y, rhs_transposed = true).
// Offsets as in reference_ops::BatchMatMul: in_off = -lhs_zp, f_off =
// -rhs_zp. Returns false if N is too large for the scratch buffer.
bool BatchMatMulConstLhsInt8(int8_t c, int batches, int m, int k, int n,
                             const int8_t* rhs, bool rhs_transposed,
                             int32_t in_off, int32_t f_off, int32_t out_mult,
                             int out_shift, int32_t out_off, int32_t act_min,
                             int32_t act_max, int8_t* out, bool replicate = true);

// BATCH_MATMUL int8 whose left operand has, in each row, only its zero point
// and one other value (attention after a diff_min = 0 softmax): sums of rows
// of the right operand instead of products (masked_matmul.h). rhs is
// [B][K][N]. Returns false if the left operand is not of that form; `out` may
// then be partly written and the caller must compute it entirely.
bool BatchMatMulMaskedLhsInt8(const int8_t* lhs, const int8_t* rhs, int batches, int m,
                              int k, int n, int32_t in_off, int32_t f_off,
                              int32_t out_mult, int out_shift, int32_t out_off,
                              int32_t act_min, int32_t act_max, int8_t* out);

// out rows 1..rows-1 = out row 0 (row length `len` bytes). Large copies run
// on the NPU elementwise engine (identity MUL, see CopyInt8).
void ReplicateRow0(int8_t* out, int rows, int len);

// out[0..n) = in[0..n). Copies of at least kNpuCopyMinBytes with in 4-byte
// and out 16-byte aligned run on the NPU elementwise engine as an identity
// MUL: out = MBQM(x * 1, 2^30, 1) = x exactly (zero points 0, no clamp);
// smaller or unaligned copies use memcpy.
void CopyInt8(const int8_t* in, int8_t* out, int n);

}  // namespace fast_ops

#endif  // PLATFORM_SW_PROJECT_FAST_OPS_H_
