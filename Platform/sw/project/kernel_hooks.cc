//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : sw/project/kernel_hooks.cc  (see kernel_hooks.h)                  //
//============================================================================//
#include "kernel_hooks.h"

#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_context.h"

namespace aaml {
namespace {

// Value of input `i` if it is constant for any model input:
//  - a constant tensor of the model (weights buffer) whose elements are all
//    equal (a scalar in BERT), or
//  - a tensor the plan already recorded as constant (an earlier op).
bool InputConstant(TfLiteContext* context, TfLiteNode* node, int i, int8_t* v) {
  const int t = node->inputs->data[i];
  if (BertPlanGetConst(t, v)) return true;
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  TfLiteTensor* x = mc->AllocateTempInputTensor(node, i);
  if (x == nullptr) return false;
  bool ok = false;
  if (x->type == kTfLiteInt8 && tflite::IsConstantTensor(x) && x->data.int8 != nullptr) {
    const int n = tflite::NumElements(x);
    ok = n >= 1;
    for (int k = 1; ok && k < n; ++k) ok = x->data.int8[k] == x->data.int8[0];
    if (ok) *v = x->data.int8[0];
  }
  mc->DeallocateTempTfLiteTensor(x);
  return ok;
}

// Output tensor is int8 (the only type the plan tracks).
bool OutputInt8(TfLiteContext* context, TfLiteNode* node) {
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  TfLiteTensor* y = mc->AllocateTempOutputTensor(node, 0);
  if (y == nullptr) return false;
  const bool ok = y->type == kTfLiteInt8;
  mc->DeallocateTempTfLiteTensor(y);
  return ok;
}

int8_t g_row[2048];   // one constant softmax row (Prepare time only)

}  // namespace

void HookBinaryPrepare(TfLiteContext* context, TfLiteNode* node,
                       fast_ops::BinaryKind kind, const tflite::ArithmeticParams& p) {
  if (node->inputs->size != 2 || !OutputInt8(context, node)) return;
  int8_t c1 = 0, c2 = 0, v = 0;
  const bool k1 = InputConstant(context, node, 0, &c1);
  const bool k2 = InputConstant(context, node, 1, &c2);
  const int out = node->outputs->data[0];
  if (k1 && k2) {
    BertPlanSetConst(out, fast_ops::BinaryScalar(kind, p, c1, c2));
  } else if (k2 && fast_ops::BinaryConstantOutput(kind, p, c2, /*const_is_second=*/true, &v)) {
    BertPlanSetConst(out, v);   // same result for all 256 values of input 1
  } else if (k1 && fast_ops::BinaryConstantOutput(kind, p, c1, /*const_is_second=*/false, &v)) {
    BertPlanSetConst(out, v);   // same result for all 256 values of input 2
  }
}

void HookSoftmaxPrepare(TfLiteContext* context, TfLiteNode* node,
                        const tflite::SoftmaxParams& params) {
  int8_t c = 0;
  if (!OutputInt8(context, node) || !InputConstant(context, node, 0, &c)) return;
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  TfLiteTensor* x = mc->AllocateTempInputTensor(node, 0);
  if (x == nullptr) return;
  const int depth = x->dims->data[x->dims->size - 1];
  mc->DeallocateTempTfLiteTensor(x);
  if (depth < 1 || depth > (int)sizeof(g_row)) return;
  // One row of `depth` equal values through the same arithmetic as Eval.
  for (int k = 0; k < depth; ++k) g_row[k] = c;
  const int32_t dims[2] = {1, depth};
  const tflite::RuntimeShape shape(2, dims);
  fast_ops::SoftmaxInt8(params, shape, g_row, g_row);
  BertPlanSetConst(node->outputs->data[0], g_row[0]);   // all elements equal
}

int UsedPrefix(const TfLiteNode* node, const tflite::RuntimeShape& out_shape, int* axis) {
  *axis = -1;
  const int n = out_shape.FlatSize();
  int ax = -1;
  if (!node || !node->outputs || node->outputs->size < 1 ||
      !BertPlanRow0Only(node->outputs->data[0], &ax))
    return n;
  if (ax < 0 || ax >= out_shape.DimensionsCount()) return n;
  for (int i = 0; i < ax; ++i)
    if (out_shape.Dims(i) != 1) return n;        // index 0 is not a prefix
  *axis = ax;
  return n / out_shape.Dims(ax);
}

bool BinaryInt8Node(const TfLiteNode* node, fast_ops::BinaryKind kind,
                    const tflite::ArithmeticParams& p, const tflite::RuntimeShape& s1,
                    const int8_t* d1, const tflite::RuntimeShape& s2, const int8_t* d2,
                    const tflite::RuntimeShape& so, int8_t* out) {
  int ax = -1;
  UsedPrefix(node, so, &ax);
  if (ax < 0) return fast_ops::BinaryInt8(kind, p, s1, d1, s2, d2, so, out);
  // Cut axis `ax` of the output (and the aligned axis of each input that is
  // not broadcast along it) to size 1. The dimensions before `ax` are 1, so
  // index 0 of `ax` is the start of every buffer: the data pointers stay.
  const int ro = so.DimensionsCount();
  tflite::RuntimeShape o2(so), a2(s1), b2(s2);
  o2.SetDim(ax, 1);
  const int pa = ax - (ro - s1.DimensionsCount());
  const int pb = ax - (ro - s2.DimensionsCount());
  if (pa >= 0 && s1.Dims(pa) == so.Dims(ax)) a2.SetDim(pa, 1);
  if (pb >= 0 && s2.Dims(pb) == so.Dims(ax)) b2.SetDim(pb, 1);
  return fast_ops::BinaryInt8(kind, p, a2, d1, b2, d2, o2, out);
}

}  // namespace aaml
