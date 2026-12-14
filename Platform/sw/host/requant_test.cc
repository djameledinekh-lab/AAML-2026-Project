//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : sw/host/requant_test.cc                                           //
//----------------------------------------------------------------------------//
// Check of project/fast_requant.h against the reference: RoundShift against  //
// gemmlowp::RoundingDivideByPOT, then FastRequant against                    //
// MultiplyByQuantizedMultiplier + offset + clamp.                            //
// Run with: make -C Platform/sw/host requant_test                            //
//============================================================================//
#include <algorithm>
#include <cstdio>
#include <random>

#include "fast_requant.h"
#include "fixedpoint/fixedpoint.h"
#include "tensorflow/lite/kernels/internal/common.h"

int main() {
  std::mt19937 rng(2026);
  long n = 0, bad = 0;
  auto shift_check = [&](int32_t x, int s) {
    const int32_t ref = gemmlowp::RoundingDivideByPOT(x, s);
    const int32_t got = fast_ops::RoundShift(x, s);
    ++n;
    if (ref != got && bad++ < 4)
      printf("ERROR: RoundShift(%ld, %d) = %ld, expected %ld (exact value %.3f)\n", (long)x,
             s, (long)got, (long)ref, (double)x / (double)(1ll << s));
  };
  for (int s = 1; s <= 30; ++s) {
    for (int32_t x = -20000; x <= 20000; ++x) shift_check(x, s);
    const int64_t unit = 1ll << s;                 // around every kind of half-way point
    for (int t = 0; t < 20000; ++t) {
      const int64_t q = (int64_t)(rng() % 2001) - 1000;
      const int64_t x = q * unit + unit / 2 + (int64_t)(rng() % 3) - 1;
      if (x >= -(1 << 30) && x <= (1 << 30)) shift_check((int32_t)x, s);
    }
    shift_check(1 << 30, s);
    shift_check(-(1 << 30), s);
  }
  printf("RoundShift: %ld values, %ld wrong\n", n, bad);
  const long bad_shift = bad;
  n = bad = 0;
  for (int t = 0; t < 400; ++t) {
    const int32_t mult = t == 0 ? 0x7fffffff : (1 << 30) + (int32_t)(rng() % (1u << 30));
    const int shift = -1 - (int)(rng() % 20);
    const int32_t off = (int32_t)(rng() % 256) - 128;
    const int32_t lo = t % 4 ? -128 : -100, hi = t % 4 ? 127 : 90;
    fast_ops::FastRequant rq;
    if (!rq.Init(mult, shift, off, lo, hi)) { ++bad; printf("parameters refused\n"); continue; }
    const int32_t m = fast_ops::FastRequant::kMaxAcc;
    for (int i = 0; i < 100000; ++i) {
      // whole range, then the part where the output is not clamped
      const int64_t live = std::min<int64_t>(m, 300ll << -shift);
      const int32_t x = i < 2 ? (i ? m : -m)
                        : i % 4 == 0 ? (int32_t)(rng() % (2u * m + 1)) - m
                                     : (int32_t)((int64_t)(rng() % (uint32_t)(2 * live + 1)) - live);
      int32_t ref = tflite::MultiplyByQuantizedMultiplier(x, mult, shift) + off;
      ref = std::min(hi, std::max(lo, ref));
      ++n;
      if (rq.Apply(x) != ref && bad++ < 2)
        printf("ERROR: FastRequant(%ld) mult %ld shift %d: %d, expected %ld\n", (long)x,
               (long)mult, shift, rq.Apply(x), (long)ref);
    }
  }
  fast_ops::FastRequant rq;
  if (rq.Init(1 << 30, 0, 0, -128, 127) || rq.Init(1 << 30, -31, 0, -128, 127) || rq.Init(-5, -3, 0, -128, 127)) {
    ++bad;
    printf("unsupported parameters accepted\n");
  }
  bad += bad_shift;
  printf("%s: %ld requantisations, %ld wrong in total\n", bad ? "FAIL" : "PASS", n, bad);
  return bad != 0;
}
