//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : sw/project/softmax_uniform.h                                      //
//----------------------------------------------------------------------------//
// int8 SOFTMAX when diff_min == 0 (all 8 SOFTMAX of BERT-Medium).            //
//                                                                            //
// The reference (reference_ops::Softmax) ignores every element x with        //
// x - max < diff_min: it adds nothing to the sum and its output is -128.     //
// diff_min depends on the model's quantisation only, not on the input. When  //
// it is 0, the only elements left are those equal to the row maximum, all    //
// with the same exp(0). So, with n = number of elements equal to the max:    //
//                                                                            //
//   output(x) = V(n)  if x == max                                            //
//             = -128  otherwise                                              //
//                                                                            //
// V(n) is computed with the reference's own fixed-point formula and does not //
// depend on the model: each n is computed once, then read from a table.      //
// Checked against the reference by sw/host/softmax_uniform_test.cc.          //
//============================================================================//
#ifndef PLATFORM_SW_PROJECT_SOFTMAX_UNIFORM_H_
#define PLATFORM_SW_PROJECT_SOFTMAX_UNIFORM_H_

#include <stdint.h>
#include <string.h>

#include <algorithm>

#include "fixedpoint/fixedpoint.h"
#include "tensorflow/lite/kernels/internal/common.h"

namespace fast_ops {

constexpr int kSoftmaxUniformMaxDepth = 256;

// V(n) for the values of n seen so far (zero-initialised: nothing known).
struct SoftmaxUniformTable {
  int8_t value[kSoftmaxUniformMaxDepth + 1];
  uint8_t known[kSoftmaxUniformMaxDepth + 1];
};

// V(n): the reference's operations for n elements with input_diff = 0.
inline int8_t SoftmaxUniformValue(int n) {
  constexpr int kAccumulationIntegerBits = 12;
  using FixedPointScaledDiff = gemmlowp::FixedPoint<int32_t, 5>;
  using FixedPoint0 = gemmlowp::FixedPoint<int32_t, 0>;
  const FixedPoint0 exp0 =
      gemmlowp::exp_on_negative_values(FixedPointScaledDiff::FromRaw(0));
  // n additions of the same raw value (int32 addition in the reference).
  const int32_t sum = n * gemmlowp::Rescale<kAccumulationIntegerBits>(exp0).raw();
  int num_bits_over_unit;
  const FixedPoint0 shifted_scale = FixedPoint0::FromRaw(
      tflite::GetReciprocal(sum, kAccumulationIntegerBits, &num_bits_over_unit));
  const int32_t unsat = gemmlowp::RoundingDivideByPOT(
      (shifted_scale * exp0).raw(), num_bits_over_unit + 31 - 8);
  return static_cast<int8_t>(
      std::max(std::min(unsat - 128, (int32_t)127), (int32_t)-128));
}

// True if the `depth` bytes of x are all equal. Compares 4 bytes at a time:
// most attention rows are constant, so this decides the common case.
inline bool RowIsConstant(const int8_t* x, int depth) {
  const int8_t v = x[0];
  int c = 0;
  for (; c < depth && ((uintptr_t)(x + c) & 3) != 0; ++c)
    if (x[c] != v) return false;
  const uint32_t pattern = (uint8_t)v * 0x01010101u;
  for (; c + 4 <= depth; c += 4)
    if (*reinterpret_cast<const uint32_t*>(x + c) != pattern) return false;
  for (; c < depth; ++c)
    if (x[c] != v) return false;
  return true;
}

// Writes the largest of the `depth` (>= 1) values of x to *max and returns
// how many elements are equal to it.
inline int CountMax(const int8_t* x, int depth, int8_t* max) {
  *max = x[0];
  int count = 0;
  for (int i = 0; i < depth; ++i) {
    if (x[i] > *max) {
      *max = x[i];
      count = 1;
    } else if (x[i] == *max) {
      count += 1;
    }
  }
  return count;
}

// Softmax of `rows` rows of `depth` values. Returns false if depth is not
// supported (the caller keeps the general code).
inline bool SoftmaxUniformInt8(const int8_t* in, int rows, int depth, int8_t* out,
                               SoftmaxUniformTable* table) {
  if (depth < 1 || depth > kSoftmaxUniformMaxDepth) return false;
  for (int r = 0; r < rows; ++r) {
    const int8_t* x = in + r * depth;
    int8_t* y = out + r * depth;
    int8_t max = x[0];
    const bool constant = RowIsConstant(x, depth);
    const int n = constant ? depth : CountMax(x, depth, &max);
    if (!table->known[n]) {
      table->value[n] = SoftmaxUniformValue(n);
      table->known[n] = 1;
    }
    const int8_t v = table->value[n];
    if (constant) {
      memset(y, v, depth);
    } else {
      for (int c = 0; c < depth; ++c) y[c] = x[c] == max ? v : (int8_t)-128;
    }
  }
  return true;
}

}  // namespace fast_ops

#endif  // PLATFORM_SW_PROJECT_SOFTMAX_UNIFORM_H_
