//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : sw/project/kernel_hooks.h                                         //
//----------------------------------------------------------------------------//
// Small helpers called from the patched TFLM kernels (tflm_patches/), so     //
// that each kernel file only gains a few clearly marked lines.               //
//                                                                            //
// Prepare time: constant detection (see bert_plan.h, point 1).               //
//   HookBinaryPrepare  ADD / SUB / MUL / SQUARED_DIFFERENCE                 //
//   HookSoftmaxPrepare SOFTMAX                                               //
// Eval time: the plan's skip/fill decision is BertPlanHandle(); the fast     //
//   kernels are in fast_ops.h.                                               //
//============================================================================//
#ifndef PLATFORM_SW_PROJECT_KERNEL_HOOKS_H_
#define PLATFORM_SW_PROJECT_KERNEL_HOOKS_H_

#include "bert_plan.h"
#include "fast_ops.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/types.h"

namespace aaml {

// After the stock Prepare of a binary int8 op: if the output is the same for
// every possible value of the non-constant input (or both inputs are
// constant), record the output tensor as constant in the plan.
// `p` holds the op's offsets, multipliers, shifts and activation range, as
// the stock Eval would build them.
void HookBinaryPrepare(TfLiteContext* context, TfLiteNode* node,
                       fast_ops::BinaryKind kind, const tflite::ArithmeticParams& p);

// After the stock SOFTMAX Prepare: a constant input row gives a constant
// output row (every element equal); its value is computed once here with the
// same arithmetic as Eval.
void HookSoftmaxPrepare(TfLiteContext* context, TfLiteNode* node,
                        const tflite::SoftmaxParams& params);

// Number of leading elements of the node's output that its readers use:
// the whole tensor, or, for a row-0-only output (bert_plan.h, 4.) whose
// axis has only size-1 axes before it, the prefix flat_size / dims[axis]
// (index 0 of that axis). *axis = that axis or -1.
int UsedPrefix(const TfLiteNode* node, const tflite::RuntimeShape& out_shape, int* axis);

// fast_ops::BinaryInt8 for a node: when only index 0 of an output axis is
// read, the three shapes are cut to size 1 on that axis (inputs that are
// broadcast along it keep their size 1), so only the used prefix of the
// output is computed. Same arithmetic per element.
bool BinaryInt8Node(const TfLiteNode* node, fast_ops::BinaryKind kind,
                    const tflite::ArithmeticParams& p, const tflite::RuntimeShape& s1,
                    const int8_t* d1, const tflite::RuntimeShape& s2, const int8_t* d2,
                    const tflite::RuntimeShape& so, int8_t* out);

}  // namespace aaml

#endif  // PLATFORM_SW_PROJECT_KERNEL_HOOKS_H_
