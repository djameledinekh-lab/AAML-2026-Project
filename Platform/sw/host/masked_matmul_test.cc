//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : sw/host/masked_matmul_test.cc                                     //
//----------------------------------------------------------------------------//
// Check of project/masked_matmul.h against the reference triple loop, on     //
// random two-valued P (every count of selected rows), random V and random    //
// quantisation. Also counts the rows of V read for the non-constant rows of  //
// P: never more than half of them should be needed.                          //
// Run with: make -C Platform/sw/host masked_test                             //
//============================================================================//
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

#define MASKED_MATMUL_COUNT 1
#include "masked_matmul.h"
#include "tensorflow/lite/kernels/internal/common.h"

static std::mt19937 rng(2026);
static int Rand(int lo, int hi) { return lo + (int)(rng() % (unsigned)(hi - lo + 1)); }

int main() {
  long products = 0, rows = 0, wrong_rows = 0, too_slow = 0;
  for (int t = 0; t < 3000; ++t) {
    const bool bert = t % 2 == 0;                  // BERT shapes every other time
    const int batches = bert ? 2 : Rand(1, 3), k = bert ? 125 : Rand(1, 257);
    const int n = bert ? 64 : 4 * Rand(1, 32), m = bert ? 125 : Rand(1, 20);
    const int zp_p = t % 3 ? -128 : Rand(-128, 100), in_off = -zp_p;
    const int f_off = Rand(-127, 128);
    const int32_t mult = Rand(1 << 30, 0x7fffffff), zp_o = Rand(-128, 127);
    const int shift = -Rand(3, 14);
    auto requant = [&](int32_t acc) {
      const int32_t y = tflite::MultiplyByQuantizedMultiplier(acc, mult, shift) + zp_o;
      return (int8_t)std::min(127, std::max(-128, y));
    };
    alignas(16) static int8_t v[3 * 257 * 128];
    std::vector<int8_t> p(batches * m * k), out(batches * m * n), ref(batches * m * n);
    const bool extreme = t % 10 == 0;              // lanes at their limits
    for (int i = 0; i < batches * k * n; ++i) v[i] = extreme ? (t % 20 ? 127 : -128) : Rand(-128, 127);
    long budget = 0;                               // rows of V that are enough
    for (int b = 0; b < batches; ++b) {
      budget += k;                                 // the column sums
      for (int r = 0; r < m; ++r) {
        int8_t* row = &p[(b * m + r) * k];
        const int count = Rand(0, 3) ? k : Rand(1, k);
        const int hi = Rand(zp_p + 1, std::min(127, zp_p + 4));
        for (int kk = 0; kk < k; ++kk) row[kk] = kk < count ? hi : zp_p;
        std::shuffle(row, row + k, rng);
        if (count < k) budget += std::min(count, k - count);
      }
    }
    for (int b = 0; b < batches; ++b)
      for (int r = 0; r < m; ++r)
        for (int j = 0; j < n; ++j) {
          int32_t acc = 0;
          for (int kk = 0; kk < k; ++kk)
            acc += (p[(b * m + r) * k + kk] + in_off) * (v[(b * k + kk) * n + j] + f_off);
          ref[(b * m + r) * n + j] = requant(acc);
        }
    fast_ops::g_lane_rows = 0;
    const bool ok = fast_ops::MaskedMatMulInt8(p.data(), v, batches, m, k, n, in_off,
                                               f_off, requant, out.data());
    if (fast_ops::g_lane_rows > budget) ++too_slow;
    ++products;
    for (int r = 0; r < batches * m; ++r, ++rows) {
      if (ok && memcmp(&ref[r * n], &out[r * n], n) == 0) continue;
      if (wrong_rows++ == 0) {
        const int8_t* row = &p[r * k];
        const int8_t hi = *std::max_element(row, row + k);
        printf("FIRST ERROR: product %d (k %d, n %d), row %d, %d selected of %d, accepted %d\n",
               t, k, n, r, (int)std::count(row, row + k, hi), k, ok);
        for (int j = 0; j < 4; ++j)
          printf("  out[%d] expected %4d  got %4d\n", j, ref[r * n + j], out[r * n + j]);
      }
    }
  }
  // Three values in a row of P: must be refused.
  alignas(16) int8_t v3[16] = {0};
  const int8_t p3[4] = {-128, 5, 7, 7};
  int8_t o3[4];
  auto id = [](int32_t a) { return (int8_t)a; };
  const bool refused = !fast_ops::MaskedMatMulInt8(p3, v3, 1, 1, 4, 4, 128, 0, id, o3);
  if (!refused) printf("a row with three values was accepted\n");
  const bool pass = wrong_rows == 0 && refused && too_slow == 0;
  if (too_slow) printf("%ld products read more rows of V than needed\n", too_slow);
  printf("%s: %ld products, %ld rows, %ld wrong, %ld too slow\n", pass ? "PASS" : "FAIL",
         products, rows, wrong_rows, too_slow);
  return !pass;
}
