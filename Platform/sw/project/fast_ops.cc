//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : sw/project/fast_ops.cc  (see fast_ops.h)                          //
//----------------------------------------------------------------------------//
// Reference formulas reproduced here (TFLM, this repository's version):      //
//   ADD  reference_integer_ops::AddFunc            (integer_ops/add.h)       //
//   SUB  reference_ops::SubElementwise             (reference/sub.h)         //
//   MUL  reference_integer_ops::MulElementwise     (integer_ops/mul.h)       //
//   SQD  SquaredDifference(int8, int8, params)     (micro/kernels/           //
//                                                   squared_difference.cc)   //
//   SOFTMAX reference_ops::Softmax<int8_t,int8_t>  (reference/softmax.h)     //
//   MEAN reference_ops::QuantizedMeanOrSum / Mean  (reference/reduce.h)      //
// MBQM = tflite::MultiplyByQuantizedMultiplier (gemmlowp double rounding);    //
// MultiplyByQuantizedMultiplierSmallerThanOneExp is the same function for    //
// shift <= 0, which is always the case where it is used.                     //
//============================================================================//
#include "fast_ops.h"

#include <string.h>

#include "bert_plan.h"
#include "fast_requant.h"
#include "masked_matmul.h"
#include "mean_table.h"
#include "npu_driver.h"
#include "softmax_uniform.h"

#include <algorithm>
#include <limits>

#include "fixedpoint/fixedpoint.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/kernels/internal/max.h"
#include "tensorflow/lite/kernels/internal/min.h"

namespace fast_ops {
namespace {

using tflite::ArithmeticParams;
using tflite::RuntimeShape;

// Element offset of 5-D index (a..e) in a broadcast descriptor.
inline int Idx5(const tflite::NdArrayDesc<5>& d, int a, int b, int c, int e3, int e4) {
  return a * d.strides[0] + b * d.strides[1] + c * d.strides[2] + e3 * d.strides[3] +
         e4 * d.strides[4];
}

// Input pre-scaling of ADD / SUB / SQD (depends on one int8 value only).
inline int32_t ScaleInput(int32_t x, int32_t offset, int left_shift, int32_t mult,
                          int shift) {
  const int32_t v = (offset + x) * (1 << left_shift);
  return tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(v, mult, shift);
}

// Fixed-point requantisation of the combined value, specialised once per
// call: left/right shift amounts split from the TFLM shift exponent.
struct Requant {
  int32_t mult;
  int left, right;
  int32_t mask, thr0;
  int32_t offset, amin, amax;
  void Init(int32_t m, int shift, int32_t off, int32_t lo, int32_t hi) {
    mult = m;
    left = shift > 0 ? shift : 0;
    right = shift > 0 ? 0 : -shift;
    mask = (int32_t)((1ll << right) - 1);
    thr0 = mask >> 1;
    offset = off;
    amin = lo;
    amax = hi;
  }
  // Same operations as SaturatingRoundingDoublingHighMul + RoundingDivideByPOT.
  inline int8_t Apply(int32_t x) const {
    const int32_t a = (int32_t)((uint32_t)x << left);
    const bool overflow = (a == mult) && (a == std::numeric_limits<int32_t>::min());
    const int64_t ab = (int64_t)a * (int64_t)mult;
    const int32_t nudge = ab >= 0 ? (1 << 30) : (1 - (1 << 30));
    int32_t hi = (int32_t)((ab + nudge) / (1ll << 31));
    if (overflow) hi = std::numeric_limits<int32_t>::max();
    const int32_t rem = hi & mask;
    const int32_t thr = thr0 + (hi < 0 ? 1 : 0);
    int32_t y = (hi >> right) + (rem > thr ? 1 : 0) + offset;
    y = y < amin ? amin : y;
    y = y > amax ? amax : y;
    return (int8_t)y;
  }
};

// Per-call state of a binary op: the two 256-entry input tables (indexed by
// the uint8 bit pattern of the int8 value) and the output requantisation.
struct BinaryTables {
  BinaryKind kind;
  int32_t t1[256];
  int32_t t2[256];
  Requant rq;
  void Build(BinaryKind k, const ArithmeticParams& p) {
    kind = k;
    for (int i = 0; i < 256; ++i) {
      const int32_t x = (int8_t)i;
      if (k == kMul) {
        t1[i] = p.input1_offset + x;
        t2[i] = p.input2_offset + x;
      } else {
        t1[i] = ScaleInput(x, p.input1_offset, p.left_shift, p.input1_multiplier,
                           p.input1_shift);
        t2[i] = ScaleInput(x, p.input2_offset, p.left_shift, p.input2_multiplier,
                           p.input2_shift);
      }
    }
    rq.Init(p.output_multiplier, p.output_shift, p.output_offset,
            p.quantized_activation_min, p.quantized_activation_max);
  }
  inline int32_t Combine(int32_t u, int32_t v) const {
    switch (kind) {
      case kAdd: return u + v;
      case kSub: return u - v;
      case kMul: return u * v;
      default: { const int32_t d = u - v; return d * d; }
    }
  }
  inline int8_t Eval(int8_t x, int8_t y) const {
    return rq.Apply(Combine(t1[(uint8_t)x], t2[(uint8_t)y]));
  }
};

// Large per-call scratch (tables) lives in .bss, not on the stack.
BinaryTables g_tab;
int8_t g_lut8[256];

// Inner loop over n elements with element strides s1, s2 (0 or 1).
template <BinaryKind K>
inline void InnerLoop(const BinaryTables& T, const int8_t* a, int s1, const int8_t* b,
                      int s2, int8_t* o, int n) {
  const int32_t* t1 = T.t1;
  const int32_t* t2 = T.t2;
  const Requant& rq = T.rq;
  for (int i = 0; i < n; ++i) {
    const int32_t u = t1[(uint8_t)*a];
    const int32_t v = t2[(uint8_t)*b];
    int32_t r;
    if (K == kAdd) r = u + v;
    else if (K == kSub) r = u - v;
    else if (K == kMul) r = u * v;
    else { const int32_t d = u - v; r = d * d; }
    o[i] = rq.Apply(r);
    a += s1;
    b += s2;
  }
}

void Inner(const BinaryTables& T, const int8_t* a, int s1, const int8_t* b, int s2,
           int8_t* o, int n) {
  switch (T.kind) {
    case kAdd: InnerLoop<kAdd>(T, a, s1, b, s2, o, n); break;
    case kSub: InnerLoop<kSub>(T, a, s1, b, s2, o, n); break;
    case kMul: InnerLoop<kMul>(T, a, s1, b, s2, o, n); break;
    default: InnerLoop<kSqDiff>(T, a, s1, b, s2, o, n); break;
  }
}

// The last elementwise job that wrote a whole operator output (for the row
// sums of NpuRowSums): its output, shape and the operator sequence number.
struct EwRecord {
  const int8_t* out;
  int rows, cols;
  uint32_t seq;
  bool valid;
};
EwRecord g_ew_rec;
int32_t g_rowsum[1024];

void RecordEwJob(const int8_t* out, int rows, int cols) {
  g_ew_rec.out = out;
  g_ew_rec.rows = rows;
  g_ew_rec.cols = cols;
  g_ew_rec.seq = BertPlanOpSeq();
  g_ew_rec.valid = rows <= 1024;                  // the RAM holds 1024 rows
}

// Layout of one input in the rows x cols view of the output (both shapes
// extended to 5-D; cols = last output dimension, rows = the product of the
// other four). -1 when the broadcast pattern is none of the engine's.
int EwLayout(const RuntimeShape& ei, const RuntimeShape& eo) {
  bool lead_same = true, lead_one = true;
  for (int d = 0; d < 4; ++d) {
    if (ei.Dims(d) != eo.Dims(d)) lead_same = false;
    if (ei.Dims(d) != 1) lead_one = false;
  }
  const bool last_same = ei.Dims(4) == eo.Dims(4);
  const bool last_one = ei.Dims(4) == 1;
  if (lead_same && last_same) return kEwFull;   // x[r * cols + c]
  if (lead_one && last_one) return kEwScal;     // x[0]
  if (lead_one && last_same) return kEwRow;     // x[c]
  if (lead_same && last_one) return kEwCol;     // x[r]
  return -1;
}

// Tries the NPU elementwise engine; false = not applicable (CPU path).
bool TryNpuEw(BinaryKind kind, const ArithmeticParams& p, const RuntimeShape& s1,
              const int8_t* d1, const RuntimeShape& s2, const int8_t* d2,
              const RuntimeShape& so, int8_t* out) {
  const int no = so.FlatSize();
  if (no < kNpuEwMinElements) return false;
  const RuntimeShape e1 = RuntimeShape::ExtendedShape(5, s1);
  const RuntimeShape e2 = RuntimeShape::ExtendedShape(5, s2);
  const RuntimeShape eo = RuntimeShape::ExtendedShape(5, so);
  const int l1 = EwLayout(e1, eo), l2 = EwLayout(e2, eo);
  if (l1 < 0 || l2 < 0) return false;
  NpuEwParams q;
  q.op = (NpuEwOp)kind;                         // same numbering (0..3)
  q.cols = eo.Dims(4);
  q.rows = no / q.cols;
  q.x = d1; q.xmode = (NpuEwMode)l1;
  q.y = d2; q.ymode = (NpuEwMode)l2;
  q.out = out;
  q.left_shift = (kind == kMul) ? 0 : p.left_shift;
  q.x_offset = p.input1_offset;
  q.y_offset = p.input2_offset;
  q.x_multiplier = p.input1_multiplier; q.x_shift = p.input1_shift;
  q.y_multiplier = p.input2_multiplier; q.y_shift = p.input2_shift;
  q.out_multiplier = p.output_multiplier;
  q.out_shift = p.output_shift;
  q.out_offset = p.output_offset;
  q.act_min = p.quantized_activation_min;
  q.act_max = p.quantized_activation_max;
  if (!NpuEwFits(q)) return false;
  NpuEw(q);
  RecordEwJob(out, q.rows, q.cols);
  return true;
}

}  // namespace

int8_t BinaryScalar(BinaryKind kind, const ArithmeticParams& p, int8_t x, int8_t y) {
  const int32_t in1 = p.input1_offset + x;
  const int32_t in2 = p.input2_offset + y;
  int32_t out;
  if (kind == kMul) {
    out = p.output_offset +
          tflite::MultiplyByQuantizedMultiplier(in1 * in2, p.output_multiplier,
                                                p.output_shift);
  } else {
    const int32_t s1 = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
        in1 * (1 << p.left_shift), p.input1_multiplier, p.input1_shift);
    const int32_t s2 = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
        in2 * (1 << p.left_shift), p.input2_multiplier, p.input2_shift);
    int32_t raw;
    if (kind == kAdd) raw = s1 + s2;
    else if (kind == kSub) raw = s1 - s2;
    else { const int32_t d = s1 - s2; raw = d * d; }
    out = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
              raw, p.output_multiplier, p.output_shift) + p.output_offset;
  }
  out = std::min(p.quantized_activation_max, std::max(p.quantized_activation_min, out));
  return (int8_t)out;
}

bool BinaryConstantOutput(BinaryKind kind, const ArithmeticParams& p, int8_t c,
                          bool const_is_second, int8_t* out_value) {
  const int8_t first = const_is_second ? BinaryScalar(kind, p, -128, c)
                                       : BinaryScalar(kind, p, c, -128);
  for (int v = -127; v <= 127; ++v) {
    const int8_t r = const_is_second ? BinaryScalar(kind, p, (int8_t)v, c)
                                     : BinaryScalar(kind, p, c, (int8_t)v);
    if (r != first) return false;
  }
  *out_value = first;
  return true;
}

bool BinaryInt8(BinaryKind kind, const ArithmeticParams& p, const RuntimeShape& s1,
                const int8_t* d1, const RuntimeShape& s2, const int8_t* d2,
                const RuntimeShape& so, int8_t* out) {
  if (s1.DimensionsCount() > 5 || s2.DimensionsCount() > 5 || so.DimensionsCount() > 5)
    return false;
  const int n1 = s1.FlatSize(), n2 = s2.FlatSize(), no = so.FlatSize();

  // Large outputs with an engine-supported broadcast: NPU elementwise engine.
  if (TryNpuEw(kind, p, s1, d1, s2, d2, so, out)) return true;

  // One operand is a single value: output = table of the other operand.
  if ((n1 == 1 || n2 == 1) && no >= 256) {
    const bool second_const = (n2 == 1);
    const int8_t c = second_const ? d2[0] : d1[0];
    const int8_t* v = second_const ? d1 : d2;
    for (int i = 0; i < 256; ++i)
      g_lut8[i] = second_const ? BinaryScalar(kind, p, (int8_t)i, c)
                               : BinaryScalar(kind, p, c, (int8_t)i);
    if ((second_const ? n1 : n2) != no) return false;   // (n == no in BERT)
    for (int i = 0; i < no; ++i) out[i] = g_lut8[(uint8_t)v[i]];
    return true;
  }

  // Small outputs: tables would cost more than they save.
  if (no < 256) {
    tflite::NdArrayDesc<5> e1, e2;
    tflite::NdArrayDescsForElementwiseBroadcast(s1, s2, &e1, &e2);
    const RuntimeShape eo = RuntimeShape::ExtendedShape(5, so);
    int k = 0;
    for (int a = 0; a < eo.Dims(0); ++a)
      for (int b = 0; b < eo.Dims(1); ++b)
        for (int c = 0; c < eo.Dims(2); ++c)
          for (int d = 0; d < eo.Dims(3); ++d)
            for (int e = 0; e < eo.Dims(4); ++e)
              out[k++] = BinaryScalar(kind, p, d1[Idx5(e1, a, b, c, d, e)],
                                      d2[Idx5(e2, a, b, c, d, e)]);
    return true;
  }

  g_tab.Build(kind, p);

  // Same element count everywhere: plain elementwise (shapes may differ only
  // by leading 1s, e.g. [125,512] and [1,125,512]).
  if (n1 == no && n2 == no) {
    Inner(g_tab, d1, 1, d2, 1, out, no);
    return true;
  }

  // General broadcast: 5-D walk, innermost dimension with strides 0/1.
  tflite::NdArrayDesc<5> e1, e2;
  tflite::NdArrayDescsForElementwiseBroadcast(s1, s2, &e1, &e2);
  const RuntimeShape eo = RuntimeShape::ExtendedShape(5, so);
  const int inner = eo.Dims(4);
  const int st1 = e1.strides[4], st2 = e2.strides[4];   // 0 or 1
  int8_t* o = out;
  for (int a = 0; a < eo.Dims(0); ++a)
    for (int b = 0; b < eo.Dims(1); ++b)
      for (int c = 0; c < eo.Dims(2); ++c)
        for (int d = 0; d < eo.Dims(3); ++d) {
          const int8_t* p1 = d1 + Idx5(e1, a, b, c, d, 0);
          const int8_t* p2 = d2 + Idx5(e2, a, b, c, d, 0);
          Inner(g_tab, p1, st1, p2, st2, o, inner);
          o += inner;
        }
  return true;
}

// --------------------------------------------------------------------------
// SOFTMAX
// --------------------------------------------------------------------------
namespace {
// Index k = row max - x = -diff (0..255). For k beyond diff_min (the
// reference skips those elements: they add nothing to the sum and their
// output is -128) both entries are 0, which gives exactly that: adding 0 to
// the sum, and an output of 0 - 128 = -128 (see the proof at the output loop).
struct SoftmaxTables {
  int32_t exp_raw[256];     // FixedPoint0 raw of exp(scaled diff), 0 if invalid
  int32_t acc_raw[256];     // the same rescaled to the accumulator format
  uint8_t valid[256];       // diff >= diff_min
};
SoftmaxTables g_sm;
SoftmaxUniformTable g_sm_uniform;
}  // namespace

void SoftmaxInt8(const tflite::SoftmaxParams& params, const RuntimeShape& shape,
                 const int8_t* in, int8_t* out) {
  // diff_min = 0: only the row maxima count (softmax_uniform.h).
  const int last = shape.Dims(shape.DimensionsCount() - 1);
  if (params.diff_min == 0 &&
      SoftmaxUniformInt8(in, shape.FlatSize() / last, last, out, &g_sm_uniform))
    return;

  static const int kScaledDiffIntegerBits = 5;
  static const int kAccumulationIntegerBits = 12;
  using FixedPointScaledDiff = gemmlowp::FixedPoint<int32_t, kScaledDiffIntegerBits>;
  using FixedPointAccum = gemmlowp::FixedPoint<int32_t, kAccumulationIntegerBits>;
  using FixedPoint0 = gemmlowp::FixedPoint<int32_t, 0>;

  // Tables over the 256 possible diffs (x - max is in -255..0).
  for (int k = 0; k < 256; ++k) {
    const int32_t diff = -k;
    g_sm.valid[k] = diff >= params.diff_min;
    g_sm.exp_raw[k] = 0;
    g_sm.acc_raw[k] = 0;
    if (g_sm.valid[k]) {
      const int32_t rescaled = tflite::MultiplyByQuantizedMultiplierGreaterThanOne(
          diff, params.input_multiplier, params.input_left_shift);
      const FixedPoint0 e =
          gemmlowp::exp_on_negative_values(FixedPointScaledDiff::FromRaw(rescaled));
      g_sm.exp_raw[k] = e.raw();
      g_sm.acc_raw[k] = gemmlowp::Rescale<kAccumulationIntegerBits>(e).raw();
    }
  }
  const int depth = shape.Dims(shape.DimensionsCount() - 1);
  const int rows = shape.FlatSize() / depth;
  for (int r = 0; r < rows; ++r) {
    const int8_t* x = in + r * depth;
    int8_t* y = out + r * depth;
    int8_t mx = std::numeric_limits<int8_t>::min();
    for (int c = 0; c < depth; ++c) mx = std::max(mx, x[c]);
    // FixedPointAccum addition is a plain int32 addition of raw values.
    int32_t sum_raw = 0;
    for (int c = 0; c < depth; ++c) sum_raw += g_sm.acc_raw[(int)mx - (int)x[c]];
    const FixedPointAccum sum = FixedPointAccum::FromRaw(sum_raw);
    int num_bits_over_unit;
    const FixedPoint0 shifted_scale = FixedPoint0::FromRaw(
        tflite::GetReciprocal(sum.raw(), kAccumulationIntegerBits, &num_bits_over_unit));
    const int exponent = num_bits_over_unit + 31 - 8;
    // Fast exact output loop. With a = shifted_scale.raw() > 0 and
    // b = exp_raw[k] >= 0 (both < 2^31):
    //   SaturatingRoundingDoublingHighMul(a, b): no overflow case (a == b ==
    //     INT32_MIN is impossible), a*b >= 0 so nudge = 2^30, and the signed
    //     division by 2^31 of a non-negative value is a right shift:
    //     h = (a*b + 2^30) >> 31, computed in uint64 (a*b < 2^62), h < 2^31;
    //   RoundingDivideByPOT(h, e) with h >= 0: threshold = mask >> 1, so
    //     q = (h >> e) + ((h & mask) > (mask >> 1)).
    // q >= 0, so q - 128 >= -128 and only the upper clamp is needed.
    // b = 0 (invalid diff) gives h = 0, q = 0, output -128 as the reference.
    if (shifted_scale.raw() > 0 && exponent >= 0 && exponent <= 31) {
      const uint64_t a = (uint32_t)shifted_scale.raw();
      const uint32_t mask = (uint32_t)((1ull << exponent) - 1);
      const uint32_t half = mask >> 1;
      for (int c = 0; c < depth; ++c) {
        const uint64_t ab = a * (uint32_t)g_sm.exp_raw[(int)mx - (int)x[c]];
        const uint32_t h = (uint32_t)((ab + (1ull << 30)) >> 31);
        const int32_t q = (int32_t)((h >> exponent) + ((h & mask) > half ? 1u : 0u));
        const int32_t v = q - 128;
        y[c] = (int8_t)(v > 127 ? 127 : v);
      }
      continue;
    }
    for (int c = 0; c < depth; ++c) {
      const int k = (int)mx - (int)x[c];
      if (g_sm.valid[k]) {
        const int32_t unsat = gemmlowp::RoundingDivideByPOT(
            (shifted_scale * FixedPoint0::FromRaw(g_sm.exp_raw[k])).raw(), exponent);
        int32_t v = unsat - 128;
        v = std::max(std::min(v, (int32_t)127), (int32_t)-128);
        y[c] = (int8_t)v;
      } else {
        y[c] = -128;
      }
    }
  }
}

// --------------------------------------------------------------------------
// MEAN over the last axis
// --------------------------------------------------------------------------
// Sum of n int8 values. When the row is 4-byte aligned, 4 bytes are added
// per 32-bit load (SWAR): each byte is made unsigned by flipping its sign bit
// (x ^ 0x80 = x + 128, as an unsigned byte), and bytes 0/2 and 1/3 of the
// word are added into two 16-bit lanes of `acc`. One word adds at most
// 2 * 255 = 510 to a lane, so 128 words (512 bytes) cannot overflow 65535;
// the lanes are folded into the int32 total every 128 words. At the end the
// 128 added to every byte is subtracted again. The result is the exact
// integer sum (same value as the byte loop).
inline int32_t SumInt8(const int8_t* x, int n) {
  int32_t total = 0;
  int i = 0;
  if (((uintptr_t)x & 3) == 0) {
    const uint32_t* w = (const uint32_t*)x;
    const int words = n >> 2;
    int k = 0;
    while (k < words) {
      const int end = std::min(words, k + 128);
      uint32_t acc = 0;
      for (; k + 4 <= end; k += 4) {               // 4 words per iteration
        const uint32_t u0 = w[k] ^ 0x80808080u, u1 = w[k + 1] ^ 0x80808080u;
        const uint32_t u2 = w[k + 2] ^ 0x80808080u, u3 = w[k + 3] ^ 0x80808080u;
        acc += (u0 & 0x00FF00FFu) + ((u0 >> 8) & 0x00FF00FFu);
        acc += (u1 & 0x00FF00FFu) + ((u1 >> 8) & 0x00FF00FFu);
        acc += (u2 & 0x00FF00FFu) + ((u2 >> 8) & 0x00FF00FFu);
        acc += (u3 & 0x00FF00FFu) + ((u3 >> 8) & 0x00FF00FFu);
      }
      for (; k < end; ++k) {
        const uint32_t u = w[k] ^ 0x80808080u;
        acc += (u & 0x00FF00FFu) + ((u >> 8) & 0x00FF00FFu);
      }
      total += (int32_t)(acc & 0xFFFFu) + (int32_t)(acc >> 16);
    }
    total -= 128 * (words << 2);                    // undo the +128 per byte
    i = words << 2;
  }
  for (; i < n; ++i) total += x[i];                 // tail / unaligned rows
  return total;
}

const int32_t* NpuRowSums(const int8_t* data, int rows, int cols) {
  const EwRecord& r = g_ew_rec;
  // The caller has started Eval (seq incremented): the producer is seq - 1.
  if (!r.valid || r.out != data || r.rows != rows || r.cols != cols ||
      r.seq + 1 != BertPlanOpSeq())
    return nullptr;
  for (int i = 0; i < rows; ++i) g_rowsum[i] = NpuEwRowSum(i);
  return g_rowsum;
}

bool MeanLastAxisInt8(const int8_t* in, int rows, int depth, int8_t* out,
                      bool same_quant, int32_t input_zp, float input_scale,
                      int32_t output_zp, float output_scale, const int32_t* row_sums,
                      const int32_t* thresholds) {
  if (depth <= 0) return false;
  const float scale = input_scale / output_scale;
  const float bias = -input_zp * scale;
  for (int r = 0; r < rows; ++r) {
    const int8_t* x = in + r * depth;
    const int32_t s = row_sums ? row_sums[r] : SumInt8(x, depth);
    if (same_quant) {
      out[r] = (int8_t)(s / depth);                 // reference_ops::Mean
    } else if (thresholds) {                        // same result, no float
      out[r] = MeanFromSum(thresholds, s);
    } else {                                        // QuantizedMeanOrSum
      out[r] = MeanFloat(s, depth, scale, bias, output_zp);
    }
  }
  return true;
}

// --------------------------------------------------------------------------
// TRANSPOSE keeping the last axis
// --------------------------------------------------------------------------
namespace {
// Identity matrix for NPU copies: m[n][k] = (n == k), built for the current
// run length n (K = N = run <= 128).
//
// The size `n` lives in the same struct as the matrix ON PURPOSE. A lone
// `int g_ident_n = 0;` is a 4-byte object, which GCC puts in .sbss (small
// data: objects of at most 8 bytes), and this platform's crt0 zeroes only
// .bss (__bss_start..__bss_end in runtime/linker.ld). .sbss is placed after
// __bss_end, so it starts with whatever the previous program left in DDR3.
// If that leftover equals the requested n, BuildIdentity() returns without
// building the matrix (still all zeros) and every NPU copy writes zeros.
// Inside this 16 KiB struct, `n` is in .bss and starts at 0, as C++ requires.
// Same rule as bert_plan.cc: no small zero-initialised globals.
struct IdentityMatrix {
  alignas(16) int8_t m[128 * 128];  // the matrix, rows of n bytes
  int n;                            // size it is built for; 0 = not built
};
IdentityMatrix g_ident;

void BuildIdentity(int n) {
  if (g_ident.n == n) return;                 // already built for this size
  memset(g_ident.m, 0, sizeof(g_ident.m));
  for (int i = 0; i < n; ++i) g_ident.m[i * n + i] = 1;
  g_ident.n = n;
}

// Copies `rows` runs of `run` bytes, run r read at a + r * lda and written to
// c + r * ldc, with one NPU GEMM against the identity matrix:
//   C[r][n] = MBQM(sum_k A[r][k] * I[n][k], 2^30, 1) = MBQM(A[r][n], 2^30, 1)
// and MBQM(x, 2^30, 1) = x exactly for every int32 x (x * 2 * 2^30 / 2^31,
// rounded: the half-way nudge never moves an exact integer), zero point 0,
// clamp to int8 never active. So the NPU acts as a strided copy engine.
// Returns false when the NPU's alignment rules are not met.
bool NpuStridedCopy(const int8_t* a, int lda, int8_t* c, int ldc, int rows, int run) {
  NpuGemmParams q;
  q.a = a; q.lda = lda;
  q.b = g_ident.m; q.ldb = run;
  q.c = c; q.ldc = ldc;
  q.bias = nullptr;
  q.m = rows; q.n = run; q.k = run;
  q.a_offset = 0; q.b_offset = 0;
  q.out_multiplier = 1 << 30; q.out_shift = 1; q.out_offset = 0;
  q.act_min = -128; q.act_max = 127;
  if (!NpuGemmFits(q)) return false;
  NpuGemm(q);
  return true;
}
}  // namespace

bool TransposeLast2Int8(const RuntimeShape& shape, const int8_t* in, int8_t* out) {
  const int rank = shape.DimensionsCount();
  if (rank < 2) return false;
  const int R = shape.Dims(rank - 2), C = shape.Dims(rank - 1);
  if (R < 1 || C < 1 || C % 4 != 0 || C > 128 || R * C < kNpuCopyMinBytes) return false;
  const int batches = shape.FlatSize() / (R * C);
  BuildIdentity(C);
  for (int b = 0; b < batches; ++b) {
    // C' (C x R) = I (C x C, rows of C bytes) times B = in rows (R rows of C
    // bytes): C'[c][r] = in[r][c]. NpuGemmAny stages the R-byte output rows
    // through an aligned buffer when R is not a multiple of 16.
    NpuGemmParams q;
    q.a = g_ident.m; q.lda = C;
    q.b = in + b * R * C; q.ldb = C;
    q.c = out + b * R * C; q.ldc = R;
    q.bias = nullptr;
    q.m = C; q.n = R; q.k = C;
    q.a_offset = 0; q.b_offset = 0;
    q.out_multiplier = 1 << 30; q.out_shift = 1; q.out_offset = 0;
    q.act_min = -128; q.act_max = 127;
    NpuGemmAny(q);
  }
  return true;
}

void CopySlice0(const RuntimeShape& shape, int axis, const int8_t* in, int8_t* out) {
  // Elements with index 0 on `axis`: `before` blocks of `after` contiguous
  // bytes, block i at i * dim * after (same offsets in input and output).
  int before = 1, after = 1;
  for (int i = 0; i < axis; ++i) before *= shape.Dims(i);
  for (int i = axis + 1; i < shape.DimensionsCount(); ++i) after *= shape.Dims(i);
  const int dim = shape.Dims(axis);
  for (int i = 0; i < before; ++i)
    memcpy(out + i * dim * after, in + i * dim * after, after);
}

bool TransposeInt8(const int32_t* perm, int rank, const RuntimeShape& in_shape,
                   const int8_t* in, int8_t* out, int out_slice_axis) {
  if (rank < 2 || rank > 4 || perm[rank - 1] != rank - 1) return false;
  if (out_slice_axis >= rank - 1) return false;      // the run axis: not handled
  // Extend to 4-D (leading size-1 axes, permutation shifted).
  int dims[4], p4[4];
  const int pad = 4 - rank;
  for (int i = 0; i < 4; ++i) {
    dims[i] = i < pad ? 1 : in_shape.Dims(i - pad);
    p4[i] = i < pad ? i : perm[i - pad] + pad;
  }
  int stride[4];
  stride[3] = 1;
  for (int i = 2; i >= 0; --i) stride[i] = stride[i + 1] * dims[i + 1];
  const int run = dims[3];
  const int o0 = dims[p4[0]], o1 = dims[p4[1]], o2 = dims[p4[2]];
  const int s0 = stride[p4[0]], s1 = stride[p4[1]], s2 = stride[p4[2]];

  // NPU path for large tensors: output (a, b, c) -> out + ((a*o1 + b)*o2 + c)
  // * run. The larger of the b and c loops becomes the GEMM's row index
  // (input stride s1 or s2, output stride o2*run or run); the other loops
  // issue one GEMM each (8 GEMMs per BERT head transpose).
  // Row-0-only output: the loop of that output axis (4-D index) runs once;
  // the output offsets below still use the full extents (o1, o2), so the
  // slice lands where the readers expect it.
  const int sl = out_slice_axis >= 0 ? out_slice_axis + pad : -1;
  const int n0 = sl == 0 ? 1 : o0, n1 = sl == 1 ? 1 : o1, n2 = sl == 2 ? 1 : o2;
  if (sl >= 0) {
    for (int a = 0; a < n0; ++a)
      for (int b = 0; b < n1; ++b)
        for (int c = 0; c < n2; ++c)
          memcpy(out + ((a * o1 + b) * o2 + c) * run, in + a * s0 + b * s1 + c * s2, run);
    return true;
  }
  const int total = o0 * o1 * o2 * run;
  if (total >= kNpuCopyMinBytes && run % 4 == 0 && run <= 128) {
    BuildIdentity(run);
    bool ok = true;
    if (o2 >= o1) {          // rows = c: in stride s2, out stride run
      for (int a = 0; ok && a < o0; ++a)
        for (int b = 0; ok && b < o1; ++b)
          ok = NpuStridedCopy(in + a * s0 + b * s1, s2, out + (a * o1 + b) * o2 * run,
                              run, o2, run);
    } else {                 // rows = b: in stride s1, out stride o2 * run
      for (int a = 0; ok && a < o0; ++a)
        for (int c = 0; ok && c < o2; ++c)
          ok = NpuStridedCopy(in + a * s0 + c * s2, s1, out + (a * o1 * o2 + c) * run,
                              o2 * run, o1, run);
    }
    // If a GEMM was refused (alignment), the CPU loop below redoes the whole
    // copy: same bytes, and the lines the NPU wrote were invalidated, so the
    // CPU's writes and the NPU's results cannot be mixed up.
    if (ok) return true;
  }

  int8_t* o = out;
  for (int a = 0; a < o0; ++a)
    for (int b = 0; b < o1; ++b)
      for (int c = 0; c < o2; ++c) {
        memcpy(o, in + a * s0 + b * s1 + c * s2, run);
        o += run;
      }
  return true;
}

// --------------------------------------------------------------------------
// BATCH_MATMUL with a constant left operand
// --------------------------------------------------------------------------
namespace {
int32_t g_colsum[2048];
}  // namespace

bool BatchMatMulConstLhsInt8(int8_t c, int batches, int m, int k, int n,
                             const int8_t* rhs, bool rhs_transposed,
                             int32_t in_off, int32_t f_off, int32_t out_mult,
                             int out_shift, int32_t out_off, int32_t act_min,
                             int32_t act_max, int8_t* out, bool replicate) {
  if (n > (int)(sizeof(g_colsum) / sizeof(g_colsum[0])) || n < 1 || m < 1) return false;
  const int32_t a = (int32_t)c + in_off;          // the constant left value
  for (int b = 0; b < batches; ++b) {
    const int8_t* r = rhs + b * k * n;
    int8_t* o = out + b * m * n;
    for (int j = 0; j < n; ++j) g_colsum[j] = k * f_off;
    if (!rhs_transposed && n % 16 == 0 && k <= 257 && ((uintptr_t)r & 3) == 0) {
      // Column sums, 16 columns (4 words) at a time with 8 accumulators in
      // registers. SWAR as in SumInt8: each byte is made unsigned (x + 128 by
      // flipping the sign bit) and bytes 0/2 and 1/3 of a word are added into
      // 16-bit lanes; k <= 257 rows add at most 257 * 255 < 65536 per lane.
      for (int j0 = 0; j0 < n; j0 += 16) {
        uint32_t lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0, lo2 = 0, hi2 = 0, lo3 = 0, hi3 = 0;
        const uint32_t* w = (const uint32_t*)(r + j0);
        const int wstride = n >> 2;                 // words per rhs row
        for (int kk = 0; kk < k; ++kk, w += wstride) {
          const uint32_t u0 = w[0] ^ 0x80808080u, u1 = w[1] ^ 0x80808080u;
          const uint32_t u2 = w[2] ^ 0x80808080u, u3 = w[3] ^ 0x80808080u;
          lo0 += u0 & 0x00FF00FFu; hi0 += (u0 >> 8) & 0x00FF00FFu;
          lo1 += u1 & 0x00FF00FFu; hi1 += (u1 >> 8) & 0x00FF00FFu;
          lo2 += u2 & 0x00FF00FFu; hi2 += (u2 >> 8) & 0x00FF00FFu;
          lo3 += u3 & 0x00FF00FFu; hi3 += (u3 >> 8) & 0x00FF00FFu;
        }
        // Word q holds columns 4q..4q+3: lo lanes = bytes 0 and 2, hi lanes =
        // bytes 1 and 3. Subtract the 128 added to each of the k bytes.
        const uint32_t lo[4] = {lo0, lo1, lo2, lo3}, hi[4] = {hi0, hi1, hi2, hi3};
        for (int q = 0; q < 4; ++q) {
          int32_t* cs = g_colsum + j0 + 4 * q;
          cs[0] += (int32_t)(lo[q] & 0xFFFFu) - 128 * k;
          cs[1] += (int32_t)(hi[q] & 0xFFFFu) - 128 * k;
          cs[2] += (int32_t)(lo[q] >> 16) - 128 * k;
          cs[3] += (int32_t)(hi[q] >> 16) - 128 * k;
        }
      }
    } else if (!rhs_transposed) {
      for (int kk = 0; kk < k; ++kk)              // rhs[kk][j], row by row
        for (int j = 0; j < n; ++j) g_colsum[j] += r[kk * n + j];
    } else {
      for (int j = 0; j < n; ++j)                 // rhs[j][kk]
        for (int kk = 0; kk < k; ++kk) g_colsum[j] += r[j * k + kk];
    }
    for (int j = 0; j < n; ++j) {                 // output row 0
      int32_t v = tflite::MultiplyByQuantizedMultiplier(a * g_colsum[j], out_mult,
                                                        out_shift) + out_off;
      v = std::max(v, act_min);
      v = std::min(v, act_max);
      o[j] = (int8_t)v;
    }
    if (replicate) ReplicateRow0(o, m, n);        // rows 1..m-1 equal row 0
  }
  return true;
}

bool BatchMatMulMaskedLhsInt8(const int8_t* lhs, const int8_t* rhs, int batches, int m,
                              int k, int n, int32_t in_off, int32_t f_off,
                              int32_t out_mult, int out_shift, int32_t out_off,
                              int32_t act_min, int32_t act_max, int8_t* out) {
  // |acc| <= 257 * 255 * 255 < 2^24 (masked_matmul.h: at most 257 rows).
  FastRequant fast;
  if (fast.Init(out_mult, out_shift, out_off, act_min, act_max))
    return MaskedMatMulInt8(lhs, rhs, batches, m, k, n, in_off, f_off,
                            [&fast](int32_t acc) { return fast.Apply(acc); }, out);
  Requant rq;
  rq.Init(out_mult, out_shift, out_off, act_min, act_max);
  return MaskedMatMulInt8(lhs, rhs, batches, m, k, n, in_off, f_off,
                          [&rq](int32_t acc) { return rq.Apply(acc); }, out);
}

namespace {
// The scalar 1 for identity MULs (4-byte aligned, in DDR3 like any data).
alignas(16) int8_t g_one[16] = {1};

// Identity elementwise job: out[r][c] = x[layout(r, c)] * 1, exactly.
bool NpuEwIdentity(const int8_t* x, NpuEwMode xmode, int8_t* out, int rows, int cols) {
  NpuEwParams q;
  q.op = kEwMul;
  q.rows = rows; q.cols = cols;
  q.x = x; q.xmode = xmode;
  q.y = g_one; q.ymode = kEwScal;
  q.out = out;
  q.left_shift = 0;
  q.x_offset = 0; q.y_offset = 0;
  q.x_multiplier = 0; q.x_shift = 0; q.y_multiplier = 0; q.y_shift = 0;
  q.out_multiplier = 1 << 30; q.out_shift = 1; q.out_offset = 0;   // MBQM = identity
  q.act_min = -128; q.act_max = 127;
  if (!NpuEwFits(q)) return false;
  NpuEw(q);
  g_ew_rec.valid = false;          // the row-sum RAM now holds this copy's sums
  return true;
}
}  // namespace

void CopyInt8(const int8_t* in, int8_t* out, int n) {
  // Chunks of at most 65520 bytes (multiple of 16: keeps `out` aligned), one
  // row each (the engine's rows/cols are 16-bit).
  if (n >= kNpuCopyMinBytes) {
    int done = 0;
    while (done < n) {
      const int len = std::min(n - done, 65520);
      if (!NpuEwIdentity(in + done, kEwFull, out + done, 1, len)) break;
      done += len;
    }
    if (done == n) return;
    memcpy(out + done, in + done, n - done);       // refused part (alignment)
    return;
  }
  memcpy(out, in, n);
}

void ReplicateRow0(int8_t* out, int rows, int len) {
  // Rows 1..rows-1 = the ROW layout of row 0 (vector of len <= 4096 bytes).
  if (rows > 1 && (rows - 1) * len >= kNpuCopyMinBytes && rows - 1 < 65536 &&
      NpuEwIdentity(out, kEwRow, out + len, rows - 1, len))
    return;
  for (int r = 1; r < rows; ++r) memcpy(out + r * len, out, len);
}

}  // namespace fast_ops
