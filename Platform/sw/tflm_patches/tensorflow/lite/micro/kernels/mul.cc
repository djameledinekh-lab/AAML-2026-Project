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
//  - Prepare: constant-output detection for the static plan (bert_plan.h).    //
//  - Eval: skip/fill from the plan, then the bit-exact fast path              //
//    (fast_ops.h); the stock reference code remains as the fallback.          //
//----------------------------------------------------------------------------//
#include "tensorflow/lite/micro/kernels/mul.h"

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/mul.h"
#include "tensorflow/lite/kernels/internal/reference/process_broadcast_shapes.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "kernel_hooks.h"  // AAML: plan + fast paths

namespace tflite {

// AAML: the ArithmeticParams of an int8 MUL, built exactly as the stock
// EvalMulQuantizedReference (mul_common.cc) builds them.
static tflite::ArithmeticParams AamlMulParams(const OpDataMul* data) {
  tflite::ArithmeticParams op_params = {};
  op_params.quantized_activation_min = data->output_activation_min;
  op_params.quantized_activation_max = data->output_activation_max;
  op_params.input1_offset = -data->input1_zero_point;
  op_params.input2_offset = -data->input2_zero_point;
  op_params.output_offset = data->output_zero_point;
  op_params.output_multiplier = data->output_multiplier;
  op_params.output_shift = data->output_shift;
  return op_params;
}

TfLiteStatus MulEval(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<TfLiteMulParams*>(node->builtin_data);

  TFLITE_DCHECK(node->user_data != nullptr);
  const OpDataMul* data = static_cast<const OpDataMul*>(node->user_data);

  const TfLiteEvalTensor* input1 =
      tflite::micro::GetEvalInput(context, node, kMulInput1Tensor);
  const TfLiteEvalTensor* input2 =
      tflite::micro::GetEvalInput(context, node, kMulInput2Tensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kMulOutputTensor);

  // AAML: dead op -> nothing; constant output -> fill (static plan).
  if (BertPlanHandle(node, output)) return kTfLiteOk;
  // AAML: table-driven bit-exact int8 MUL (any broadcast); false = fall back.
  if (input1->type == kTfLiteInt8 && output->type == kTfLiteInt8 &&
      aaml::BinaryInt8Node(node, fast_ops::kMul, AamlMulParams(data),
                           tflite::micro::GetTensorShape(input1),
                           tflite::micro::GetTensorData<int8_t>(input1),
                           tflite::micro::GetTensorShape(input2),
                           tflite::micro::GetTensorData<int8_t>(input2),
                           tflite::micro::GetTensorShape(output),
                           tflite::micro::GetTensorData<int8_t>(output)))
    return kTfLiteOk;

  switch (input1->type) {
    case kTfLiteInt8:
    case kTfLiteInt16:
    case kTfLiteInt32:
      EvalMulQuantizedReference(context, node, data, input1, input2, output);
      break;
    case kTfLiteFloat32:
      EvalMulFloatReference(context, node, params, data, input1, input2,
                            output);
      break;
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  TfLiteTypeGetName(input1->type), input1->type);
      return kTfLiteError;
  }

  return kTfLiteOk;
}

// AAML: stock Prepare, then constant detection with the Eval parameters.
TfLiteStatus AamlMulPrepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_STATUS(MulPrepare(context, node));
  aaml::HookBinaryPrepare(context, node, fast_ops::kMul,
                          AamlMulParams(static_cast<const OpDataMul*>(node->user_data)));
  return kTfLiteOk;
}

TfLiteRegistration Register_MUL() {
  return tflite::micro::RegisterOp(MulInit, AamlMulPrepare, MulEval);  // AAML
}

}  // namespace tflite
