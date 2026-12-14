//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : sw/project/bert_plan.h                                            //
//----------------------------------------------------------------------------//
// Static execution plan: work that can be skipped because it provably does   //
// not change the model's output for ANY input (TA ruling, Discord            //
// #final-project, 3 Dec 2026: "dynamic skipping based on the input or the    //
// quantization parameters is allowed if the output is identical for any     //
// input").                                                                   //
//                                                                            //
// 1. Constant tensors (decided at Prepare time by the patched kernels).      //
//    An int8 ADD/SUB/MUL whose other operand is a constant scalar is        //
//    evaluated, with the kernel's own integer arithmetic, on all 256         //
//    possible int8 values; if all 256 results are equal, the output tensor  //
//    is constant (it does not depend on the input at all). Ops whose inputs //
//    are all constant (ADD/SUB/MUL/SOFTMAX) are evaluated once.             //
//    In BERT-Medium this is the case for the attention-scale MUL of layers  //
//    0, 2, 3, 5, 6 and 7 (output scale 39.3 makes every scaled score round  //
//    to the zero point) and for the attention-mask path (1 - mask rounds to //
//    0 at scale 39.2), so in those layers the softmax input is constant.    //
//                                                                            //
// 2. Dead operators (decided once, at the first Eval, from the model graph). //
//    Backward liveness: a tensor is live if it is a model output or a live  //
//    operator reads it; an operator is live if one of its outputs is live; a //
//    live operator whose outputs are constant does not read its inputs (it  //
//    only fills the constant). Dead operators are skipped. In BERT-Medium:  //
//    Q and K projections, their RESHAPE/TRANSPOSE and Q.K^T of the six      //
//    layers above.                                                           //
//                                                                            //
// 3. Row-identical tensors (same pass). A BATCH_MATMUL whose left operand is //
//    constant gives identical rows; TRANSPOSE/RESHAPE move that property     //
//    along; a FULLY_CONNECTED whose input rows are all identical then        //
//    computes one row and copies it.                                         //
//                                                                            //
// 4. Row-0-only tensors (backward pass). If every reader of a tensor reads   //
//    only index 0 of one axis, the producer computes only that slice: the   //
//    other elements are never read. A reader "reads index 0 of axis a" when //
//    it is                                                                   //
//      * a FULLY_CONNECTED on row-identical input (3.: it reads row 0), or  //
//        whose own output is row-0-only (it computes only those rows);      //
//      * an elementwise ADD/SUB/MUL/SQUARED_DIFFERENCE, RSQRT or last-axis  //
//        MEAN whose output is row-0-only along the matching axis (inputs    //
//        broadcast along it are read whole);                                 //
//      * a RESHAPE/TRANSPOSE that maps index 0 of its output axis to index  //
//        0 of an input axis;                                                 //
//      * a STRIDED_SLICE that keeps only index 0 of one axis (the [CLS]      //
//        token before the classifier).                                       //
//    In BERT-Medium: the P.V product, its TRANSPOSE and RESHAPE in the six  //
//    constant-attention layers, and the whole last encoder layer after the  //
//    attention (only token 0 reaches the classifier): its output FC, the    //
//    residual ADDs, both LayerNorms and both FFN FCs compute one row of 125.//
//                                                                            //
// 5. Constant tensors whose bytes nobody reads (same backward pass). The     //
//    left operand of a BATCH_MATMUL in a constant-attention layer: the      //
//    kernel uses the recorded value, so the SOFTMAX that produces it does   //
//    not need to fill its output (125,000 bytes in each of the six layers). //
//                                                                            //
// Operators are identified by their first output tensor index               //
// (node->outputs->data[0]), which is unique in the graph.                    //
// The runner calls BertPlanSetModel() before AllocateTensors(); if it does  //
// not, the first plan call attaches the built-in model (g_model).            //
//============================================================================//
#ifndef PLATFORM_SW_PROJECT_BERT_PLAN_H_
#define PLATFORM_SW_PROJECT_BERT_PLAN_H_

#include <stdint.h>

#include "tensorflow/lite/c/common.h"

namespace tflite {
struct Model;
}

// Called by the runner once, before AllocateTensors().
void BertPlanSetModel(const tflite::Model* model);

// ---- Prepare time (patched kernels) ----------------------------------------
// Records that tensor `t` holds the value v in every element, for any input.
void BertPlanSetConst(int t, int8_t v);
// True (and *v) if tensor `t` was recorded constant.
bool BertPlanGetConst(int t, int8_t* v);

// ---- Eval time ----------------------------------------------------------------
enum BertOpAction {
  kBertRun = 0,   // execute normally
  kBertSkip = 1,  // dead, or constant and never read (5.): do nothing
  kBertFill = 2,  // outputs are constant: fill with *fill_value
};
BertOpAction BertPlanAction(const TfLiteNode* node, int8_t* fill_value);

// True if every row of tensor `t` (all dimensions but the last flattened
// into rows) is identical, for any input.
bool BertPlanRowsIdentical(int t);

// True if only the slice at index 0 of `*axis` of tensor `t` is ever read
// (see 4.); the producer may then compute that slice only.
bool BertPlanRow0Only(int t, int* axis);

// Helper for kernels: applies kBertSkip / kBertFill to the node's first
// output. Returns true if the kernel must return immediately.
bool BertPlanHandle(const TfLiteNode* node, TfLiteEvalTensor* output);

// Number of patched operators that have started Eval (BertPlanHandle calls)
// since start-up: lets a kernel tell which operator produced a value.
uint32_t BertPlanOpSeq();

// True if input `k` of `node` is produced by the operator immediately before
// `node` in the model's execution order (so no other operator ran between).
bool BertPlanInputFromPreviousOp(const TfLiteNode* node, int k);

// Counters (printed by the runner under OP_PROFILE).
void BertPlanPrintSummary();

#endif  // PLATFORM_SW_PROJECT_BERT_PLAN_H_
