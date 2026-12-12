//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : sw/project/npu_driver.h                                           //
//----------------------------------------------------------------------------//
// Software interface of the NPU (hw/srcs/NPU.v). One call = one quantized    //
// matrix product computed entirely by the NPU in DDR3:                       //
//                                                                            //
//   C[m][n] = clamp( MBQM( bias[n] + sum_k (A[m][k] + a_offset)              //
//                                       * (B[n][k] + b_offset),              //
//                          out_multiplier, out_shift ) + out_offset,         //
//                    act_min, act_max )                                      //
//                                                                            //
// with A (m x k) and B (n x k) row-major int8, C (m x n) int8, MBQM =         //
// tflite::MultiplyByQuantizedMultiplier. FULLY_CONNECTED and BATCH_MATMUL    //
// (int8) are both this operation (see reference/fully_connected.h and        //
// reference/batch_matmul.h in tflm_patches).                                 //
//                                                                            //
// On the RISC-V target the driver issues the CUSTOM-0 instructions and does  //
// the cache maintenance; on a host build (no __riscv) it runs a bit-exact    //
// C++ model of the NPU instead, so the whole TFLM flow can be checked on a   //
// PC (Platform/sw/host/) before a board run.                                 //
//============================================================================//
#ifndef PLATFORM_SW_PROJECT_NPU_DRIVER_H_
#define PLATFORM_SW_PROJECT_NPU_DRIVER_H_

#include <stddef.h>
#include <stdint.h>

// One GEMM job. Pointers are byte addresses in DDR3; strides are in bytes.
struct NpuGemmParams {
  const int8_t* a;          // A: m rows of k bytes, row r at a + r * lda
  int32_t lda;
  const int8_t* b;          // B: n rows of k bytes, row c at b + c * ldb
  int32_t ldb;
  int8_t* c;                // C: m rows of n bytes, row r at c + r * ldc
  int32_t ldc;
  const int32_t* bias;      // n int32 values, or nullptr (no bias)
  int32_t m, n, k;
  int32_t a_offset;         // added to every A byte (-zero point of A)
  int32_t b_offset;         // added to every B byte (-zero point of B)
  int32_t out_multiplier;   // requantisation (TFLM conventions)
  int32_t out_shift;
  int32_t out_offset;       // output zero point
  int32_t act_min, act_max; // clamp range (int8)
};

// True when the NPU can run the job directly (alignment and size rules of the
// hardware: k % 4 == 0, k <= 2048, A/B/bias addresses and lda/ldb multiples
// of 4, C address multiple of 16 and ldc multiple of 16 unless m == 1,
// offsets in -256..255, n, m < 65536).
bool NpuGemmFits(const NpuGemmParams& p);

// Runs the job on the NPU (the caller has checked NpuGemmFits). Handles the
// cache coherence: dirty D-cache lines are written back before the NPU reads
// DDR3, and C's lines are invalidated afterwards, so the CPU reads the NPU's
// results. Returns the NPU's own cycle count of the RUN (0 on a host build).
uint32_t NpuGemm(const NpuGemmParams& p);

// GEMM with any shape/alignment: runs on the NPU when NpuGemmFits(p), else
// stages the operands through aligned scratch buffers (row stride rounded up
// to 16, k padded to a multiple of 4 with A's zero point so the padding adds
// nothing) when they fit, else computes on the CPU (reference loop).
void NpuGemmAny(const NpuGemmParams& p);

// Same mathematics on the CPU (TFLM reference loop order and arithmetic).
void CpuGemmReference(const NpuGemmParams& p);

//----------------------------------------------------------------------------
// Elementwise engine (EWRUN, hw/srcs/npu_ew.v): one call computes a quantized
// int8 ADD / SUB / MUL / SQUARED_DIFFERENCE over an output of rows x cols
// bytes (row-major, contiguous), bit-exact with TFLM's int8 kernels:
//   ADD/SUB/SQD: out = clamp(MBQM(comb(S1(x), S2(y)), out_mult, out_shift)
//                            + out_offset)
//                Si(v) = MBQM((v + in_offset_i) << left_shift, in_mult_i,
//                             in_shift_i);  comb = +, -, (a - b)^2
//   MUL:         out = clamp(MBQM((x + off1) * (y + off2), out_mult,
//                            out_shift) + out_offset)
// Each input is read in one of four layouts (broadcasting):
//   kEwFull  x[r * cols + c]      same shape as the output
//   kEwRow   x[c]                 a cols-long vector repeated on every row
//   kEwCol   x[r]                 a rows-long column repeated along rows
//   kEwScal  x[0]                 one value
//----------------------------------------------------------------------------
enum NpuEwOp { kEwAdd = 0, kEwSub = 1, kEwMul = 2, kEwSqd = 3 };
enum NpuEwMode { kEwFull = 0, kEwRow = 1, kEwCol = 2, kEwScal = 3 };

struct NpuEwParams {
  NpuEwOp op;
  int32_t rows, cols;
  const int8_t* x;          // input 1 and its layout
  NpuEwMode xmode;
  const int8_t* y;          // input 2 and its layout
  NpuEwMode ymode;
  int8_t* out;              // rows * cols bytes
  int32_t left_shift;       // ADD/SUB/SQD only (TFLM ArithmeticParams)
  int32_t x_offset, y_offset;
  int32_t x_multiplier, x_shift;   // ADD/SUB/SQD only
  int32_t y_multiplier, y_shift;
  int32_t out_multiplier, out_shift, out_offset;
  int32_t act_min, act_max;
};

// True when the engine computes the job exactly: x, y 4-byte aligned, out
// 16-byte aligned, broadcast vectors <= 4096 bytes, parameter ranges in which
// the engine's 32-bit / 18-bit datapath cannot differ from TFLM's int32
// arithmetic (see npu_driver.cc).
bool NpuEwFits(const NpuEwParams& p);

// Runs the job (the caller has checked NpuEwFits); same coherence protocol as
// NpuGemm. Returns the engine's cycle count (0 on a host build, which runs a
// bit-exact C++ model instead).
uint32_t NpuEw(const NpuEwParams& p);

// Sum of the int8 outputs of row r (< 1024) of the last NpuEw job, kept by
// the engine (SUMRD instruction). Host builds return the model's sums.
int32_t NpuEwRowSum(int32_t r);

// Statistics since the last NpuStatsReset() (printed by the runner).
struct NpuStats {
  uint32_t calls;           // NPU RUN instructions
  uint32_t staged_calls;    // of which needed scratch staging
  uint32_t cpu_calls;       // jobs that fell back to the CPU
  uint64_t npu_cycles;      // sum of NPU RUN cycles (NPU's own counter)
  uint64_t macs;            // m * n * k summed over NPU jobs
  uint32_t ew_calls;        // EWRUN instructions
  uint64_t ew_elems;        // output bytes produced by EWRUN
  uint64_t ew_cycles;       // sum of EWRUN cycles
};
extern NpuStats g_npu_stats;
void NpuStatsReset();
void NpuStatsPrint();

#endif  // PLATFORM_SW_PROJECT_NPU_DRIVER_H_
