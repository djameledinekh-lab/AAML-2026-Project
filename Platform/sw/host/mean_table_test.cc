//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : sw/host/mean_table_test.cc                                        //
//----------------------------------------------------------------------------//
// Exhaustive check of project/mean_table.h against the reference's float     //
// formula: for every MEAN of the model, then for random quantisation         //
// parameters, every possible row sum (-128 * depth .. 127 * depth).          //
// Run with: make -C Platform/sw/host mean_test                               //
//============================================================================//
#include <cstdio>
#include <random>

#include "mean_table.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/schema/schema_utils.h"

extern "C" const uint8_t g_model[];

static long g_sums = 0;

// Returns the number of wrong outputs (prints the first one).
static long Check(const char* name, int id, int depth, int zi, float si, int zo, float so) {
  int32_t thr[fast_ops::kMeanThresholds];
  if (!fast_ops::BuildMeanThresholds(depth, zi, si, zo, so, thr)) {
    printf("%s %d: table refused\n", name, id);
    return 1;
  }
  const float scale = si / so, bias = -zi * scale;
  long bad = 0;
  for (int32_t s = -128 * depth; s <= 127 * depth; ++s, ++g_sums) {
    const int want = fast_ops::MeanFloat(s, depth, scale, bias, zo);
    const int got = fast_ops::MeanFromSum(thr, s);
    if (want != got && bad++ == 0)
      printf("%s %d: sum %d gives %d, expected %d\n", name, id, (int)s, got, want);
  }
  return bad;
}

int main() {
  long bad = 0;
  int n = 0;
  const tflite::Model* m = tflite::GetModel(g_model);
  const tflite::SubGraph* sg = m->subgraphs()->Get(0);
  for (const tflite::Operator* op : *sg->operators()) {
    if (tflite::GetBuiltinCode(m->operator_codes()->Get(op->opcode_index())) !=
        tflite::BuiltinOperator_MEAN)
      continue;
    const tflite::Tensor* in = sg->tensors()->Get(op->inputs()->Get(0));
    const tflite::Tensor* out = sg->tensors()->Get(op->outputs()->Get(0));
    const auto *qi = in->quantization(), *qo = out->quantization();
    bad += Check("model MEAN", n++, in->shape()->Get(in->shape()->size() - 1),
                 (int)qi->zero_point()->Get(0), qi->scale()->Get(0),
                 (int)qo->zero_point()->Get(0), qo->scale()->Get(0));
  }
  printf("model: %d MEAN operators checked\n", n);

  std::mt19937 rng(2026);
  std::uniform_int_distribution<int> zp(-128, 127), dep(1, 600);
  std::uniform_real_distribution<float> lg(-4.0f, 2.0f);
  for (int t = 0; t < 300; ++t) {
    const float so = std::pow(10.0f, lg(rng)), si = so * std::pow(10.0f, lg(rng) + 1.0f);
    const int zi = zp(rng), zo = zp(rng), depth = dep(rng);
    bad += Check("random", t, depth, zi, si, zo, so);
  }
  printf("%s: %ld sums checked, %ld wrong\n", bad ? "FAIL" : "PASS", g_sums, bad);
  return bad ? 1 : 0;
}
