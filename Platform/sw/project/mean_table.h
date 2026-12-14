//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : sw/project/mean_table.h                                           //
//----------------------------------------------------------------------------//
// Integer replacement for the float rescale of int8 MEAN over one axis.      //
//                                                                            //
// The reference (reference_ops::QuantizedMeanOrSum) turns each row sum s     //
// into an int8 output with float arithmetic, which this CPU (no FPU) runs in //
// software. The output depends on s only, and it never decreases when s      //
// increases: every step (int -> float, / depth, * scale with scale > 0,      //
// + bias, round, + zero point, clamp) is non-decreasing, and float rounding  //
// preserves order. The function is therefore fully described by the sums     //
// where the output changes:                                                  //
//                                                                            //
//   thr[i] = smallest sum s whose output is at least -127 + i  (i = 0..254)  //
//   output(s) = -128 + (number of thresholds <= s)                           //
//                                                                            //
// The thresholds are computed once, at Prepare time, with the reference's    //
// own float formula, so the result is bit-exact. Eval is then a search in a  //
// sorted table, without any float operation.                                 //
// Checked by sw/host/mean_table_test.cc (every possible sum).                //
//============================================================================//
#ifndef PLATFORM_SW_PROJECT_MEAN_TABLE_H_
#define PLATFORM_SW_PROJECT_MEAN_TABLE_H_

#include <stdint.h>

#include <limits>

#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/kernels/internal/max.h"
#include "tensorflow/lite/kernels/internal/min.h"

namespace fast_ops {

constexpr int kMeanThresholds = 255;

// The reference's formula for one output (same operations, same order).
inline int8_t MeanFloat(int32_t sum, int depth, float scale, float bias,
                        int32_t output_zp) {
  const float float_mean = static_cast<float>(sum) / static_cast<float>(depth);
  float result = tflite::TfLiteMin(
      tflite::TfLiteRound(float_mean * scale + bias) + output_zp,
      static_cast<float>(std::numeric_limits<int8_t>::max()));
  result = tflite::TfLiteMax(result,
                             static_cast<float>(std::numeric_limits<int8_t>::min()));
  return static_cast<int8_t>(result);
}

// Fills thr[0..254] (non-decreasing). A level that no sum reaches gets
// INT32_MAX. Returns false, and the caller keeps the float formula, if the
// parameters are outside the range where the argument above holds.
inline bool BuildMeanThresholds(int depth, int32_t input_zp, float input_scale,
                                int32_t output_zp, float output_scale,
                                int32_t* thr) {
  // depth <= 65536: |s| <= 2^23, so int -> float is exact.
  if (depth <= 0 || depth > 65536) return false;
  if (!(input_scale > 0.0f) || !(output_scale > 0.0f)) return false;
  const float scale = input_scale / output_scale;
  const float bias = -input_zp * scale;
  const int32_t smin = -128 * depth, smax = 127 * depth;
  const int8_t qmin = MeanFloat(smin, depth, scale, bias, output_zp);
  const int8_t qmax = MeanFloat(smax, depth, scale, bias, output_zp);
  for (int i = 0; i < kMeanThresholds; ++i) {
    const int q = -127 + i;
    if (q <= qmin) { thr[i] = smin; continue; }
    if (q > qmax) { thr[i] = std::numeric_limits<int32_t>::max(); continue; }
    // Here output(smin) < q <= output(smax). Start from the real-valued
    // solution, then walk to the exact threshold (a few steps). The guess
    // only affects the number of steps, never the result.
    const float guess =
        ((static_cast<float>(q - output_zp) - 0.5f) - bias) / scale * depth;
    int32_t s = guess <= static_cast<float>(smin)   ? smin + 1
                : guess >= static_cast<float>(smax) ? smax
                                                    : static_cast<int32_t>(guess);
    if (s <= smin) s = smin + 1;
    while (MeanFloat(s, depth, scale, bias, output_zp) < q) ++s;
    while (MeanFloat(s - 1, depth, scale, bias, output_zp) >= q) --s;
    thr[i] = s;
  }
  return true;
}

// Output for row sum `sum`: -128 + (number of thresholds <= sum).
inline int8_t MeanFromSum(const int32_t* thr, int32_t sum) {
  // lo..hi brackets the number of thresholds <= sum.
  int lo = 0, hi = kMeanThresholds;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (thr[mid] <= sum) lo = mid + 1;
    else hi = mid;
  }
  return static_cast<int8_t>(-128 + lo);
}

}  // namespace fast_ops

#endif  // PLATFORM_SW_PROJECT_MEAN_TABLE_H_
