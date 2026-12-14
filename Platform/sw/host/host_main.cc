//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : sw/host/host_main.cc  (PC-side test runner, not part of the       //
//          RISC-V build: sw/Makefile only compiles app/ and project/)        //
//----------------------------------------------------------------------------//
// Runs the BERT-Medium model with TFLM on the host (x86), in one of two      //
// builds made by sw/host/Makefile:                                           //
//   REF : TFLM + the TAs' tflm_patches only (the reference behaviour)        //
//   NPU : TFLM + our tflm_patches + project/npu_driver.cc, whose host build  //
//         replaces the NPU by a bit-exact C++ model of its arithmetic        //
// Usage                                                                      //
//   bert_host                 5 public test cases vs golden (tolerance 1e-4) //
//   bert_host rand N SEED     N random inputs (random tokens, random valid   //
//                             length); prints the outputs in hex-float form  //
//                             so two builds can be compared with diff: any  //
//                             difference in any bit is visible.             //
//============================================================================//
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

#include "public_testbench.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#ifdef AAML_NPU_HOST
#include "bert_plan.h"  // static plan (NPU build only)
#endif
#include "tensorflow/lite/schema/schema_generated.h"

extern "C" const uint8_t g_model[];   // C linkage, as in the target build
extern "C" const int g_model_len;
extern "C" void DebugLog(const char* s) { fputs(s, stderr); }

alignas(16) static uint8_t arena[8000000];

// Model inputs: input(0) = attention mask, input(1) = token ids, both
// int32[1,125] (same order as models/bert_stream_fe_profile.cc falls back to).
static void set_inputs(tflite::MicroInterpreter& it, const int32_t* ids,
                       const int32_t* mask) {
  memcpy(it.input(1)->data.i32, ids, 125 * 4);
  memcpy(it.input(0)->data.i32, mask, 125 * 4);
}

int main(int argc, char** argv) {
  const tflite::Model* model = tflite::GetModel(g_model);
  tflite::MicroMutableOpResolver<20> r;
  r.AddAdd(); r.AddBatchMatMul(); r.AddCast(); r.AddDequantize();
  r.AddFullyConnected(); r.AddGather(); r.AddMean(); r.AddMul(); r.AddQuantize();
  r.AddReshape(); r.AddRsqrt(); r.AddSoftmax(); r.AddSquaredDifference();
  r.AddStridedSlice(); r.AddSub(); r.AddTanh(); r.AddTranspose(); r.AddRelu();
#ifdef AAML_NPU_HOST
  BertPlanSetModel(model);  // as the target runner: before AllocateTensors()
#endif
  tflite::MicroInterpreter it(model, r, arena, sizeof(arena));
  if (it.AllocateTensors() != kTfLiteOk) { printf("AllocateTensors failed\n"); return 1; }

  if (argc >= 2 && strcmp(argv[1], "rand") == 0) {
    // Random inputs: [CLS] tokens... [SEP] then padding, mask = 1 on the
    // valid prefix (the format the TAs confirmed for hidden tests).
    const int n = argc > 2 ? atoi(argv[2]) : 20;
    std::mt19937 rng(argc > 3 ? atoi(argv[3]) : 1);
    for (int t = 0; t < n; ++t) {
      int32_t ids[125], mask[125];
      const int len = std::uniform_int_distribution<int>(2, 125)(rng);
      for (int i = 0; i < 125; ++i) {
        mask[i] = i < len ? 1 : 0;
        ids[i] = i >= len ? 0 : (i == 0 ? 101 : (i == len - 1 ? 102
                 : std::uniform_int_distribution<int>(999, 30521)(rng)));
      }
      set_inputs(it, ids, mask);
      if (it.Invoke() != kTfLiteOk) { printf("Invoke failed\n"); return 1; }
      const float* o = it.output(0)->data.f;
      printf("rand %3d len %3d out %a %a\n", t, len, o[0], o[1]);
    }
    return 0;
  }

  int pass = 0;
  for (int s = 0; s < 5; ++s) {
    set_inputs(it, public_input_ids[s], public_attention_mask[s]);
    auto t0 = std::chrono::steady_clock::now();
    if (it.Invoke() != kTfLiteOk) { printf("Invoke failed\n"); return 1; }
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
    const float* o = it.output(0)->data.f;
    bool ok = true;
    for (int k = 0; k < 2; ++k) ok &= fabsf(o[k] - public_golden_output[s][k]) <= 1e-4f;
    printf("case %d out %.6f %.6f (%a %a) golden %.6f %.6f %s (%.0f ms)\n", s,
           o[0], o[1], o[0], o[1], public_golden_output[s][0],
           public_golden_output[s][1], ok ? "PASS" : "FAIL", ms);
    pass += ok;
  }
  printf("PASS %d/5\n", pass);
#ifdef AAML_NPU_HOST
  BertPlanPrintSummary();  // ops skipped / filled over the 5 cases
#endif
  return pass == 5 ? 0 : 1;
}
