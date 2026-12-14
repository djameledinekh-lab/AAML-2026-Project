/* Copyright 2022 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

//----------------------------------------------------------------------------//
// AAML 2026 final project (Team 3): patched copy of the TFLM kernel.          //
// Changes are marked "AAML:"; everything else is the stock TFLM code.         //
//  - Eval: skip dead ops / fill constant outputs (static plan, bert_plan.h),  //
//    then the fast path (fast_ops.h); the stock code remains the fallback.    //
//  - Prepare: thresholds that replace MEAN's float rescale (mean_table.h).    //
//----------------------------------------------------------------------------//
#include "tensorflow/lite/kernels/internal/reference/reduce.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mean.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/reduce.h"
#include "tensorflow/lite/micro/micro_utils.h"
#include "kernel_hooks.h"  // AAML: plan + fast paths
#include "mean_table.h"    // AAML: MEAN without float

namespace tflite {

// AAML: the stock op data first (the stock helpers see an OpDataReduce*),
// followed by the MEAN thresholds, or nullptr to keep the float formula.
struct OpDataReduceAaml {
  OpDataReduce base;
  int32_t* mean_thresholds;
};

void* InitReduce(TfLiteContext* context, const char* buffer, size_t length) {
  void* data = context->AllocatePersistentBuffer(context, sizeof(OpDataReduceAaml));
  if (data) static_cast<OpDataReduceAaml*>(data)->mean_thresholds = nullptr;
  return data;
}

TfLiteStatus PrepareMax(TfLiteContext* context, TfLiteNode* node) {
  return PrepareMaxHelper(context, node,
                          static_cast<OpDataReduce*>(node->user_data));
}

TfLiteStatus PrepareMeanOrSum(TfLiteContext* context, TfLiteNode* node) {
  return PrepareMeanOrSumHelper(context, node,
                                static_cast<OpDataReduce*>(node->user_data));
}

// AAML: stock Prepare, then the threshold table of an int8 MEAN over the last
// axis whose input and output scales differ (the case that used float in Eval).
TfLiteStatus PrepareMean(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_OK(context, PrepareMeanOrSum(context, node));
  OpDataReduceAaml* data = static_cast<OpDataReduceAaml*>(node->user_data);
  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* input = micro_context->AllocateTempInputTensor(node, 0);
  TfLiteTensor* axis = micro_context->AllocateTempInputTensor(node, 1);
  bool last_axis = false;
  int depth = 0;
  if (input->type == kTfLiteInt8 && IsConstantTensor(axis) && NumElements(axis) == 1) {
    const int rank = NumDimensions(input);
    const int a = GetTensorData<int32_t>(axis)[0];
    last_axis = rank >= 1 && (a == rank - 1 || a == -1);
    if (last_axis) depth = SizeOfDimension(input, rank - 1);
  }
  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(axis);
  const OpDataReduce& d = data->base;
  if (!last_axis || (d.input_zp == d.output_zp && d.input_scale == d.output_scale))
    return kTfLiteOk;
  int32_t* thr = static_cast<int32_t*>(context->AllocatePersistentBuffer(
      context, fast_ops::kMeanThresholds * sizeof(int32_t)));
  if (thr && fast_ops::BuildMeanThresholds(depth, d.input_zp, d.input_scale, d.output_zp,
                                           d.output_scale, thr))
    data->mean_thresholds = thr;
  return kTfLiteOk;
}

TfLiteStatus EvalMean(TfLiteContext* context, TfLiteNode* node) {
  OpDataReduce* op_data = static_cast<OpDataReduce*>(node->user_data);
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  const TfLiteEvalTensor* axis = tflite::micro::GetEvalInput(context, node, 1);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);

  // AAML: dead op -> nothing; constant output -> fill (static plan).
  if (BertPlanHandle(node, output)) return kTfLiteOk;

  // AAML: int8 MEAN over the last axis only (the LayerNorm statistics of
  // BERT): row sums, then the same per-output formula as the reference
  // (integer Mean when input and output quantisation are equal, otherwise
  // QuantizedMeanOrSum's float rescale).
  if (input->type == kTfLiteInt8 && ElementCount(*axis->dims) == 1) {
    const int rank = input->dims->size;
    int a = tflite::micro::GetTensorData<int32_t>(axis)[0];
    if (a < 0) a += rank;
    if (rank >= 1 && a == rank - 1) {
      const int depth = input->dims->data[rank - 1];
      // One output per row; a row-0-only output needs only its used prefix
      // of rows (bert_plan.h, 4.).
      int used_axis = -1;
      const int rows = aaml::UsedPrefix(node, tflite::micro::GetTensorShape(output),
                                        &used_axis);
      const bool same = op_data->input_zp == op_data->output_zp &&
                        op_data->input_scale == op_data->output_scale;
      // Row sums already computed by the NPU elementwise engine when the
      // previous operator produced this input with one elementwise job
      // (LayerNorm: residual ADD -> MEAN, SQUARED_DIFFERENCE -> MEAN).
      const int8_t* in_data = tflite::micro::GetTensorData<int8_t>(input);
      const int32_t* sums = BertPlanInputFromPreviousOp(node, 0)
                                ? fast_ops::NpuRowSums(in_data, rows, depth)
                                : nullptr;
      if (fast_ops::MeanLastAxisInt8(in_data, rows, depth,
                                     tflite::micro::GetTensorData<int8_t>(output),
                                     same, op_data->input_zp, op_data->input_scale,
                                     op_data->output_zp, op_data->output_scale, sums,
                                     static_cast<OpDataReduceAaml*>(node->user_data)
                                         ->mean_thresholds))
        return kTfLiteOk;
    }
  }
  return EvalMeanHelper(context, node, op_data);
}

TfLiteStatus EvalMax(TfLiteContext* context, TfLiteNode* node) {
  OpDataReduce* op_data = static_cast<OpDataReduce*>(node->user_data);
  return EvalMaxHelper(context, node, op_data);
}

TfLiteStatus EvalSum(TfLiteContext* context, TfLiteNode* node) {
  return EvalSumHelper(context, node,
                       static_cast<OpDataReduce*>(node->user_data));
}

TfLiteRegistration Register_MEAN() {
  return tflite::micro::RegisterOp(InitReduce, PrepareMean, EvalMean);
}

TfLiteRegistration Register_REDUCE_MAX() {
  return tflite::micro::RegisterOp(InitReduce, PrepareMax, EvalMax);
}
/*
TfLiteRegistration Register_SUM() {
  return tflite::micro::RegisterOp(InitReduce, PrepareMeanOrSum, EvalSum);
}
*/
TfLiteRegistration Register_SUM() {
  return {/*init=*/InitReduce,
          /*free=*/nullptr,
          /*prepare=*/PrepareMeanOrSum,
          /*invoke=*/EvalSum,
          /*profiling_string=*/nullptr,
          /*builtin_code=*/0,
          /*custom_name=*/nullptr,
          /*version=*/0};
}


}  // namespace tflite
