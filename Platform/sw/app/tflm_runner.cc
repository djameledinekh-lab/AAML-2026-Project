#include "tflm_runner.h"

#include <malloc.h>  // mallopt (see tflm_run_inference)
#include <stdint.h>
#include <stdio.h>

#include "model_data.h"
#include "model_io.h"
#include "perf.h"
#include "platform_config.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"
#include "op_profiler.h"
#include "npu_driver.h"
#include "bert_plan.h"  // static execution plan (project/bert_plan.h)

#include <new>

extern void reset_profile_state();
extern void print_profile_summary();

#ifndef TENSOR_ARENA_SIZE
#define TENSOR_ARENA_SIZE PLATFORM_DEFAULT_TENSOR_ARENA_SIZE
#endif

#ifndef MODEL_NAME
#define MODEL_NAME "unknown"
#endif

namespace {

alignas(16) uint8_t tensor_arena[TENSOR_ARENA_SIZE];

#if defined(OP_PROFILE) && OP_PROFILE
// No global object with a constructor: the linker script does not keep
// .init_array, so the vtable would never be set. Constructed at run time.
alignas(OpProfiler) uint8_t g_op_profiler_buf[sizeof(OpProfiler)];
OpProfiler* g_op_profiler = nullptr;
const char* const kProfileDetail[] = {"FULLY_CONNECTED", "BATCH_MATMUL"};
#define OP_PROFILER_PTR (g_op_profiler = new (g_op_profiler_buf) OpProfiler())
#else
#define OP_PROFILER_PTR nullptr
#endif

void print_duration(uint64_t cycles) {
  printf("Cycles: ");
  perf_print_cycles(cycles);
  putchar('\n');
  perf_print_time_ms(cycles);
}

}  // namespace

void tflm_run_inference(void) {
  // newlib's malloc pads every heap request with __malloc_top_pad (default 0).
  // That variable is in .sbss, which crt0 does not zero (it clears .bss only),
  // so it starts with whatever the previous program left in DDR3. On the board
  // it was measured at 0x0740c1ea (about 122 MB, more than the 64 MB heap):
  // every malloc then failed, and printf("%f") wrote its digits through a null
  // pointer, so the golden-test lines printed NUL bytes instead of the values.
  // mallopt() sets it to its intended value. Outside the measured Invoke().
  mallopt(M_TOP_PAD, 0);

  reset_profile_state();

  printf("\n=== TFLM Functional Verification ===\n");
  printf("Model: %s (%d bytes)\n", MODEL_NAME, g_model_len);
  printf("Tensor arena: %u bytes\n", (unsigned)sizeof(tensor_arena));
  model_io_print_profile();

  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    printf("Model schema mismatch: got %d, expected %d\n", model->version(),
           TFLITE_SCHEMA_VERSION);
    return;
  }

  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);

  // Static plan: the patched kernels record constant tensors while
  // AllocateTensors() runs their Prepare; dead/constant ops are then skipped
  // or filled at Eval (bert_plan.h). Must run before AllocateTensors().
  BertPlanSetModel(model);

  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                       sizeof(tensor_arena), nullptr,
                                       OP_PROFILER_PTR);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("AllocateTensors failed.\n");
    return;
  }

  TfLiteTensor* input_0 = interpreter.input(0);
  TfLiteTensor* input_1 = interpreter.input(1);
  TfLiteTensor* output = interpreter.output(0);

  if (input_0 == nullptr || input_1 == nullptr || output == nullptr) {
    printf("Model tensors are not available.\n");
    return;
  }

  const size_t sample_count = model_io_sample_count();
  uint64_t total_cycles = 0;

  for (size_t sample_index = 0; sample_index < sample_count; ++sample_index) {
    printf("\n========== Running Test Case %u ==========\n", (unsigned)sample_index);
    
    model_io_prepare_input(input_0, sample_index);
    model_io_prepare_input(input_1, sample_index);

    printf("Running inference...\n");
#if defined(OP_PROFILE) && OP_PROFILE
    g_op_profiler->Reset();
    NpuStatsReset();  // NPU counters of this inference (npu_driver.h)
#endif
    uint64_t start_cycles = perf_get_mcycle64();
    TfLiteStatus status = interpreter.Invoke();
    uint64_t cycles = perf_get_mcycle64() - start_cycles;
    
    total_cycles += cycles;

    if (status != kTfLiteOk) {
      printf("Invoke failed.\n");
      print_duration(cycles);
      return;
    }

    printf("Inference complete.\n");
    printf("Output type: %d\n", (int)output->type);
    printf("Output bytes: %u\n", (unsigned)output->bytes);
        
    model_io_verify_output(output, sample_index);
    print_duration(cycles);
#if defined(OP_PROFILE) && OP_PROFILE
    g_op_profiler->Print(cycles, kProfileDetail,
                        sizeof(kProfileDetail) / sizeof(kProfileDetail[0]));
    NpuStatsPrint();
    BertPlanPrintSummary();  // skipped / filled ops of this inference
#endif
  }

  print_profile_summary();
  if (sample_count > 1) {
    printf("\nTotal for %u samples:\n", (unsigned)sample_count);
    print_duration(total_cycles);
  }
}