//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : sw/project/fast_requant.h                                         //
//----------------------------------------------------------------------------//
// MultiplyByQuantizedMultiplier + offset + clamp for small accumulators, in  //
// fewer operations than the reference, with the same result.                 //
//                                                                            //
// The reference (gemmlowp) rounds twice:                                     //
//  1. h = x * mult / 2^31, rounded (SaturatingRoundingDoublingHighMul). It   //
//     adds 2^30 to a product >= 0, or 1 - 2^30 to a negative one, and then   //
//     divides by 2^31 towards zero. Both cases equal                         //
//     floor((x * mult + 2^30) / 2^31), i.e. one addition and one arithmetic  //
//     shift. (Its saturation case, x = mult = INT32_MIN, needs mult < 0.)    //
//  2. y = h / 2^right, rounded (RoundingDivideByPOT): see RoundShift.        //
// Checked by sw/host/requant_test.cc.                                        //
//============================================================================//
#ifndef PLATFORM_SW_PROJECT_FAST_REQUANT_H_
#define PLATFORM_SW_PROJECT_FAST_REQUANT_H_

#include <stdint.h>

namespace fast_ops {

// x / 2^s rounded to the nearest integer; a value exactly half-way between
// two integers goes away from zero. 1 <= s <= 30, |x| <= 2^30,
// so x + 2^(s-1) fits in 32 bits.
inline int32_t RoundShift(int32_t x, int s) {
  if (x >= 0) {
    x += 1 << (s - 1);
  } else {
    x += (1 << (s - 1)) - 1;      // >> rounds down: -1.5 must give -2
  }
  return x >> s;
}

struct FastRequant {
  int32_t mult, offset, amin, amax;
  int right;
  // Largest |x| that Apply accepts.
  static constexpr int32_t kMaxAcc = 1 << 24;

  // Returns false if the parameters are outside the range handled here.
  bool Init(int32_t m, int shift, int32_t off, int32_t lo, int32_t hi) {
    mult = m;
    right = -shift;
    offset = off;
    amin = lo;
    amax = hi;
    return m >= 0 && right >= 1 && right <= 30;
  }
  inline int8_t Apply(int32_t x) const {
    const int32_t h = (int32_t)(((int64_t)x * mult + (1 << 30)) >> 31);
    int32_t y = RoundShift(h, right) + offset;
    y = y < amin ? amin : y;
    y = y > amax ? amax : y;
    return (int8_t)y;
  }
};

}  // namespace fast_ops

#endif  // PLATFORM_SW_PROJECT_FAST_REQUANT_H_
