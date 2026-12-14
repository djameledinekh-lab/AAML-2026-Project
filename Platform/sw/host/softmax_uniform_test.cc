//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : sw/host/softmax_uniform_test.cc                                   //
//----------------------------------------------------------------------------//
// Check of project/softmax_uniform.h against reference_ops::Softmax with     //
// diff_min = 0: every depth 1..256 with every count of maxima, every value   //
// of the maximum, then random rows at every alignment.                       //
// Run with: make -C Platform/sw/host softmax_test                            //
//============================================================================//
#include <cstdio>
#include <random>
#include <vector>

#include "softmax_uniform.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"

static fast_ops::SoftmaxUniformTable g_table;
static long g_rows = 0, g_bad = 0;

static void Check(const char* name, const int8_t* x, int rows, int depth) {
  tflite::SoftmaxParams p = {};
  p.input_multiplier = 1 << 30;      // any value: only used with input_diff = 0
  p.input_left_shift = 20;
  p.diff_min = 0;
  const int32_t dims[2] = {rows, depth};
  const tflite::RuntimeShape shape(2, dims);
  std::vector<int8_t> ref(rows * depth), out(rows * depth + 4, 99);
  tflite::reference_ops::Softmax(p, shape, x, shape, ref.data());
  const bool ok = fast_ops::SoftmaxUniformInt8(x, rows, depth, out.data(), &g_table);
  for (int r = 0; r < rows; ++r, ++g_rows) {
    if (ok && memcmp(&ref[r * depth], &out[r * depth], depth) == 0) continue;
    if (g_bad++ == 0) {
      printf("FIRST ERROR: %s, depth %d, row %d\n", name, depth, r);
      for (int c = 0; c < depth && c < 8; ++c)
        printf("  x[%d] = %4d  expected %4d  got %4d\n", c, x[r * depth + c],
               ref[r * depth + c], out[r * depth + c]);
    }
  }
  for (int i = 0; i < 4; ++i)
    if (out[rows * depth + i] != 99) { ++g_bad; printf("write past the end\n"); }
}

int main() {
  std::mt19937 rng(2026);
  std::vector<int8_t> buf(4 + 64 * 256);
  for (int depth = 1; depth <= 256; ++depth) {
    for (int n = 1; n <= depth; ++n) {           // n maxima at random places
      const int max = (int)(rng() % 255) - 127;
      for (int c = 0; c < depth; ++c)
        buf[c] = c < n ? max : -128 + (int)(rng() % (max + 128));
      std::shuffle(buf.begin(), buf.begin() + depth, rng);
      Check("count of maxima", buf.data(), 1, depth);
    }
  }
  for (int max = -128; max <= 127; ++max) {      // constant, one max first / last
    for (int c = 0; c < 125; ++c) buf[c] = max;
    Check("constant row", buf.data(), 1, 125);
    if (max == -128) continue;
    for (int c = 0; c < 125; ++c) buf[c] = c == 0 ? max : max - 1;
    Check("max first", buf.data(), 1, 125);
    for (int c = 0; c < 125; ++c) buf[c] = c == 124 ? max : max - 1;
    Check("max last", buf.data(), 1, 125);
  }
  for (int t = 0; t < 4000; ++t) {               // BERT-like blocks, unaligned
    const int off = rng() % 4, levels = 1 + rng() % 5;
    const int depth = t % 2 ? 125 : 1 + rng() % 256;
    for (int i = 0; i < 64 * depth; ++i)
      buf[off + i] = rng() % 40 ? 5 : (int)(rng() % levels) * 37 - 80;
    Check("random rows", buf.data() + off, 64, depth);
  }
  printf("%s: %ld rows, %ld wrong\n", g_bad ? "FAIL" : "PASS", g_rows, g_bad);
  return g_bad != 0;
}
