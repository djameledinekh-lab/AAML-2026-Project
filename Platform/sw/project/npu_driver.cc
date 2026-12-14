//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : sw/project/npu_driver.cc                                          //
//----------------------------------------------------------------------------//
// Implementation of npu_driver.h.                                            //
//                                                                            //
// Instruction encoding (CUSTOM-0 = opcode 0x0B, R-type; see NPU.v header):   //
//   funct3 4  SETREG  cfg[funct7] = rs1, cfg[funct7+1] = rs2                 //
//   funct3 5  RUN     rd = NPU cycles of the run (CPU stalls until done)     //
//   funct3 6  STAT    rd = statistics counter funct7                          //
//   funct3 7  EWRUN   rd = cycles of an elementwise run (npu_ew.v)           //
//   funct3 3  SUMRD   rd = sum of the outputs of row rs1 of the last EWRUN    //
//                                                                            //
// Cache coherence (the NPU's AXI master bypasses the CPU's write-back        //
// D-cache, 32-byte lines):                                                   //
//   before RUN  fence.i      writes every dirty D-cache line back to DDR3    //
//                            (this platform's fence.i = clean-all walk),     //
//               lb + andi    a load cannot leave ID while MEM is busy with   //
//                            the walk, and RUN takes the load's result as    //
//                            an operand, so RUN cannot start before every    //
//                            write-back has reached DDR3 (Lab 2 finding:     //
//                            CUSTOM-0 may overtake in-flight memory ops)     //
//   after RUN   cbo.inval    on every line of C, so later loads miss and     //
//                            read the NPU's results from DDR3. Lines are     //
//                            clean at this point (fence.i before, CPU        //
//                            stalled during RUN), so dropping the bytes of   //
//                            other data that share a line with C is safe.    //
//============================================================================//
#include "npu_driver.h"

#include <stdio.h>
#include <string.h>

#include <algorithm>

#include "tensorflow/lite/kernels/internal/common.h"   // MultiplyByQuantizedMultiplier

#if defined(__riscv)
#include "cbo.h"
#include "cfu.h"
#endif

NpuStats g_npu_stats;

namespace {

// Hardware limits (NPU.v localparams).
constexpr int32_t kAWords = 32768;          // buffer A capacity, 32-bit words
constexpr int32_t kMaxK = 2048;             // buffer B half = 512 words per row
constexpr int32_t kPM = 2;                  // array rows: MBLK must be a multiple
constexpr uint32_t kLine = 32;              // D-cache line size (bytes)

// cfg register indices (NPU.v "CONFIGURATION REGISTERS"). Plain numbers, not
// an enum: cfu_raw_op_hw() stringifies funct7 into the .insn directive.
#define kRegAAddr 0   /* A_ADDR,    A_STRIDE */
#define kRegBAddr 2   /* B_ADDR,    B_STRIDE */
#define kRegCAddr 4   /* C_ADDR,    C_STRIDE */
#define kRegBias  6   /* BIAS_ADDR, FLAGS    */
#define kRegM     8   /* M,         N        */
#define kRegK     10  /* K,         OFFSETS  */
#define kRegMult  12  /* MULT,      SHIFT    */
#define kRegZp    14  /* ZP,        ACT      */
#define kRegMblk  16  /* MBLK,      (unused) */
#define kRegEwMode 18 /* EW_MODE,   X_OFF    */
#define kRegEwYOff 20 /* Y_OFF,     X_MULT   */
#define kRegEwXSh  22 /* X_SHIFT,   Y_MULT   */
#define kRegEwYSh  24 /* Y_SHIFT,   (none: cfg[25] does not exist, ignored) */

// Rows of A per block: as many as fit in buffer A (multiple of kPM).
inline int32_t MaxBlockRows(int32_t k) {
  int32_t rows = kAWords / (k / 4);
  rows -= rows % kPM;
  return rows > 65534 ? 65534 : rows;
}

#if defined(__riscv)
// SETREG pair: cfg[IDX] = a, cfg[IDX + 1] = b. IDX must be a constant (it is
// encoded in the instruction's funct7 field).
#define NPU_SET(IDX, a, b) cfu_raw_op_hw(4, IDX, (uint32_t)(a), (uint32_t)(b))

// Write back the whole D-cache, then wait until the write-backs are done.
// Returns 0, computed from a loaded value so that the caller can make the
// RUN instruction data-dependent on the barrier load.
inline uint32_t WritebackDcacheAndFence(const void* any_valid_addr) {
  uint32_t zero;
  __asm__ volatile(
      "fence.i\n\t"              // clean-all walk of the D-cache
      "lb   %0, 0(%1)\n\t"       // held in ID until MEM (the walk) is idle
      "andi %0, %0, 0\n\t"       // zero that still depends on the load
      : "=&r"(zero)
      : "r"(any_valid_addr)
      : "memory");
  return zero;
}

// Invalidate every D-cache line that overlaps [p, p + bytes).
inline void InvalidateRange(const void* p, uint32_t bytes) {
  uintptr_t line = (uintptr_t)p & ~(uintptr_t)(kLine - 1);
  const uintptr_t end = (uintptr_t)p + bytes;
  for (; line < end; line += kLine) cbo_invalidate((const void*)line);
}
#endif

// Bit-exact model of one NPU RUN (host builds). Same arithmetic as the RTL:
// int32 accumulation from the bias, gemmlowp requantisation, clamp.
void ModelRun(const NpuGemmParams& p) {
  for (int32_t r = 0; r < p.m; ++r) {
    for (int32_t c = 0; c < p.n; ++c) {
      int32_t acc = p.bias ? p.bias[c] : 0;
      const int8_t* ar = p.a + r * p.lda;
      const int8_t* bc = p.b + c * p.ldb;
      for (int32_t k = 0; k < p.k; ++k)
        acc += (ar[k] + p.a_offset) * (bc[k] + p.b_offset);
      int32_t y = tflite::MultiplyByQuantizedMultiplier(acc, p.out_multiplier,
                                                        p.out_shift);
      y += p.out_offset;
      y = std::max(y, p.act_min);
      y = std::min(y, p.act_max);
      p.c[r * p.ldc + c] = (int8_t)y;
    }
  }
}

// Scratch buffers for jobs whose operands break the alignment rules (e.g.
// attention: k = 125, output rows of 125 bytes). 16-byte aligned.
constexpr int32_t kScratchA = 128 * 1024;
constexpr int32_t kScratchB = 64 * 1024;
constexpr int32_t kScratchC = 64 * 1024;
alignas(16) int8_t g_scratch_a[kScratchA];
alignas(16) int8_t g_scratch_b[kScratchB];
alignas(16) int8_t g_scratch_c[kScratchC];

inline bool Aligned(const void* p, uint32_t a) { return ((uintptr_t)p & (a - 1)) == 0; }
inline int32_t RoundUp(int32_t x, int32_t a) { return (x + a - 1) / a * a; }

}  // namespace

bool NpuGemmFits(const NpuGemmParams& p) {
  if (p.m <= 0 || p.n <= 0 || p.k <= 0) return false;
  if (p.m > 65535 || p.n > 65535) return false;
  if (p.k % 4 != 0 || p.k > kMaxK) return false;
  if (!Aligned(p.a, 4) || !Aligned(p.b, 4)) return false;
  if (p.lda % 4 != 0 || p.ldb % 4 != 0) return false;
  if (p.bias && !Aligned(p.bias, 4)) return false;
  if (!Aligned(p.c, 16)) return false;
  if (p.m > 1 && p.ldc % 16 != 0) return false;
  if (p.a_offset < -256 || p.a_offset > 255) return false;
  if (p.b_offset < -256 || p.b_offset > 255) return false;
  if (p.act_min < -128 || p.act_max > 127 || p.act_min > p.act_max) return false;
  return true;
}

uint32_t NpuGemm(const NpuGemmParams& p) {
  g_npu_stats.calls++;
  g_npu_stats.macs += (uint64_t)p.m * p.n * p.k;
#if defined(__riscv)
  const int32_t mblk = std::min(MaxBlockRows(p.k), RoundUp(p.m, kPM));
  // Configuration (register pairs, see NPU.v). Sent before the cache
  // write-back: SETREG does not touch memory.
  NPU_SET(kRegAAddr, p.a, p.lda);
  NPU_SET(kRegBAddr, p.b, p.ldb);
  NPU_SET(kRegCAddr, p.c, p.ldc);
  NPU_SET(kRegBias, p.bias, p.bias ? 1u : 0u);                 // FLAGS bit 0
  NPU_SET(kRegM, p.m, p.n);
  NPU_SET(kRegK, p.k, ((uint32_t)(p.b_offset & 0x3FF) << 16) |
                          (uint32_t)(p.a_offset & 0x3FF));
  NPU_SET(kRegMult, p.out_multiplier, p.out_shift);
  NPU_SET(kRegZp, p.out_offset, ((uint32_t)(p.act_max & 0xFF) << 8) |
                                    (uint32_t)(p.act_min & 0xFF));
  NPU_SET(kRegMblk, mblk, 0);
  // Coherence before the NPU reads A, B and bias.
  const uint32_t zero = WritebackDcacheAndFence(p.a);
  // RUN: rs1 = zero depends on the barrier load (see the file header).
  const uint32_t cycles = cfu_raw_op_hw(5, 0, zero, 0);
  // Coherence after the NPU wrote C.
  const uint32_t c_bytes = (uint32_t)((p.m - 1) * p.ldc + p.n);
  InvalidateRange(p.c, c_bytes);
  g_npu_stats.npu_cycles += cycles;
  return cycles;
#else
  ModelRun(p);
  return 0;
#endif
}

void CpuGemmReference(const NpuGemmParams& p) {
  g_npu_stats.cpu_calls++;
  ModelRun(p);
}

void NpuGemmAny(const NpuGemmParams& p) {
  if (NpuGemmFits(p)) {
    NpuGemm(p);
    return;
  }
  // Staging: copy A and B to scratch with 4-aligned rows of k4 = k rounded
  // up to 4 bytes. Padding bytes: A gets its zero point (-a_offset) so that
  // (pad + a_offset) = 0 and the padded products vanish; B gets 0.
  const int32_t k4 = RoundUp(p.k, 4);
  const int32_t ldc16 = RoundUp(p.n, 16);
  const bool offsets_ok = p.a_offset >= -127 && p.a_offset <= 128 &&
                          p.b_offset >= -256 && p.b_offset <= 255;
  if (!offsets_ok || k4 > kMaxK || p.m * k4 > kScratchA || p.n * k4 > kScratchB ||
      p.m * ldc16 > kScratchC || (p.bias && !Aligned(p.bias, 4))) {
    CpuGemmReference(p);
    return;
  }
  g_npu_stats.staged_calls++;
  NpuGemmParams q = p;
  // A: copy unless already usable as is.
  if (!(Aligned(p.a, 4) && p.lda % 4 == 0 && p.k % 4 == 0)) {
    const int8_t pad = (int8_t)(-p.a_offset);
    for (int32_t r = 0; r < p.m; ++r) {
      int8_t* dst = g_scratch_a + r * k4;
      memcpy(dst, p.a + r * p.lda, p.k);
      for (int32_t i = p.k; i < k4; ++i) dst[i] = pad;
    }
    q.a = g_scratch_a;
    q.lda = k4;
  }
  // B: same.
  if (!(Aligned(p.b, 4) && p.ldb % 4 == 0 && p.k % 4 == 0)) {
    for (int32_t c = 0; c < p.n; ++c) {
      int8_t* dst = g_scratch_b + c * k4;
      memcpy(dst, p.b + c * p.ldb, p.k);
      for (int32_t i = p.k; i < k4; ++i) dst[i] = 0;
    }
    q.b = g_scratch_b;
    q.ldb = k4;
  }
  q.k = k4;
  // C: write to scratch when the destination breaks the 16-byte rules.
  const bool c_direct = Aligned(p.c, 16) && (p.m == 1 || p.ldc % 16 == 0);
  if (!c_direct) {
    q.c = g_scratch_c;
    q.ldc = ldc16;
  }
  NpuGemm(q);
  if (!c_direct) {
    for (int32_t r = 0; r < p.m; ++r)
      memcpy(p.c + r * p.ldc, g_scratch_c + r * ldc16, p.n);
  }
}

//----------------------------------------------------------------------------
// Elementwise engine
//----------------------------------------------------------------------------
namespace {

// Bytes of an input in a given layout.
inline int32_t EwInputBytes(NpuEwMode m, int32_t rows, int32_t cols) {
  switch (m) {
    case kEwFull: return rows * cols;
    case kEwRow:  return cols;
    case kEwCol:  return rows;
    default:      return 1;
  }
}

// Index of the input element feeding output (r, c).
inline int32_t EwIndex(NpuEwMode m, int32_t r, int32_t c, int32_t cols) {
  switch (m) {
    case kEwFull: return r * cols + c;
    case kEwRow:  return c;
    case kEwCol:  return r;
    default:      return 0;
  }
}

// Upper bound of |MBQM((v + off) << ls, mult, shift)| over int8 v, shift <= 0:
// |v + off| * 2^ls * (mult / 2^31) * 2^shift, plus 1 for the rounding.
inline int64_t EwTableBound(int32_t off, int32_t ls, int32_t mult, int32_t shift) {
  const int64_t vmax = 128 + (off < 0 ? -(int64_t)off : (int64_t)off);
  const int64_t scaled = (vmax << ls) >> (-shift);     // shift <= 0 here
  return ((scaled * (int64_t)mult) >> 31) + 1;
}

// One output element, TFLM arithmetic (host model of the engine).
int8_t EwModelElement(const NpuEwParams& p, int8_t x, int8_t y) {
  int32_t out;
  if (p.op == kEwMul) {
    out = tflite::MultiplyByQuantizedMultiplier((x + p.x_offset) * (y + p.y_offset),
                                                p.out_multiplier, p.out_shift);
  } else {
    const int32_t s1 = tflite::MultiplyByQuantizedMultiplier(
        (x + p.x_offset) * (1 << p.left_shift), p.x_multiplier, p.x_shift);
    const int32_t s2 = tflite::MultiplyByQuantizedMultiplier(
        (y + p.y_offset) * (1 << p.left_shift), p.y_multiplier, p.y_shift);
    const int32_t raw = (p.op == kEwAdd) ? s1 + s2
                      : (p.op == kEwSub) ? s1 - s2
                                         : (s1 - s2) * (s1 - s2);
    out = tflite::MultiplyByQuantizedMultiplier(raw, p.out_multiplier, p.out_shift);
  }
  out += p.out_offset;
  out = std::max(out, p.act_min);
  out = std::min(out, p.act_max);
  return (int8_t)out;
}

// Host model of the engine's row-sum RAM (rows modulo 1024).
int32_t g_model_rowsum[1024];

}  // namespace

int32_t NpuEwRowSum(int32_t r) {
#if defined(__riscv)
  // No memory access involved: the value comes from the NPU's own RAM.
  return (int32_t)cfu_raw_op_hw(3, 0, (uint32_t)r, 0);
#else
  return g_model_rowsum[r & 1023];
#endif
}

bool NpuEwFits(const NpuEwParams& p) {
  if (p.rows <= 0 || p.cols <= 0 || p.rows > 65535 || p.cols > 65535) return false;
  if (!Aligned(p.x, 4) || !Aligned(p.y, 4) || !Aligned(p.out, 16)) return false;
  // Broadcast vectors are held whole in a 4 KiB input buffer.
  if (p.xmode != kEwFull && EwInputBytes(p.xmode, p.rows, p.cols) > 4096) return false;
  if (p.ymode != kEwFull && EwInputBytes(p.ymode, p.rows, p.cols) > 4096) return false;
  if (p.act_min < -128 || p.act_max > 127 || p.act_min > p.act_max) return false;
  if (p.out_shift < -31 || p.out_shift > 30) return false;
  if (p.op == kEwMul) {
    // Table entries v + off must fit the 18-bit multiplier inputs, and the
    // product the 32-bit accumulator: |v + off| <= 256 guarantees both.
    if (p.x_offset < -128 || p.x_offset > 128 || p.y_offset < -128 || p.y_offset > 128)
      return false;
    return true;
  }
  // ADD / SUB / SQD: the table input (v + off) << left_shift must fit int32,
  // shifts must be <= 0 (TFLM's ...SmallerThanOneExp), and for SQD the
  // difference must fit the 18-bit multiplier and its square int32.
  if (p.left_shift < 0 || p.left_shift > 20) return false;
  if (p.x_offset < -128 || p.x_offset > 128 || p.y_offset < -128 || p.y_offset > 128)
    return false;
  if (p.x_shift > 0 || p.y_shift > 0 || p.out_shift > 0) return false;
  if (p.x_shift < -31 || p.y_shift < -31) return false;
  if (p.op == kEwSqd) {
    const int64_t d = EwTableBound(p.x_offset, p.left_shift, p.x_multiplier, p.x_shift) +
                      EwTableBound(p.y_offset, p.left_shift, p.y_multiplier, p.y_shift);
    if (d > 46340) return false;                  // 46340^2 < 2^31
  }
  return true;
}

uint32_t NpuEw(const NpuEwParams& p) {
  g_npu_stats.ew_calls++;
  g_npu_stats.ew_elems += (uint64_t)p.rows * p.cols;
#if defined(__riscv)
  // Configuration. The pairs that the GEMM uses as (address, stride) carry
  // (address, unused 0) here.
  NPU_SET(kRegAAddr, p.x, 0);
  NPU_SET(kRegBAddr, p.y, 0);
  NPU_SET(kRegCAddr, p.out, 0);
  NPU_SET(kRegM, p.rows, p.cols);
  NPU_SET(kRegMult, p.out_multiplier, p.out_shift);
  NPU_SET(kRegZp, p.out_offset, ((uint32_t)(p.act_max & 0xFF) << 8) |
                                    (uint32_t)(p.act_min & 0xFF));
  // EW_MODE: [1:0] op, [3:2] x layout, [5:4] y layout, [12:8] left shift.
  const uint32_t mode = (uint32_t)p.op | ((uint32_t)p.xmode << 2) |
                        ((uint32_t)p.ymode << 4) | ((uint32_t)p.left_shift << 8);
  NPU_SET(kRegEwMode, mode, p.x_offset);
  NPU_SET(kRegEwYOff, p.y_offset, p.x_multiplier);
  NPU_SET(kRegEwXSh, p.x_shift, p.y_multiplier);
  NPU_SET(kRegEwYSh, p.y_shift, 0);
  // Coherence before the engine reads x and y (see the file header).
  const uint32_t zero = WritebackDcacheAndFence(p.x);
  const uint32_t cycles = cfu_raw_op_hw(7, 0, zero, 0);
  // Coherence after the engine wrote the output.
  InvalidateRange(p.out, (uint32_t)(p.rows * p.cols));
  g_npu_stats.ew_cycles += cycles;
  return cycles;
#else
  for (int32_t r = 0; r < p.rows; ++r) {
    int32_t sum = 0;
    for (int32_t c = 0; c < p.cols; ++c) {
      const int8_t v = EwModelElement(p, p.x[EwIndex(p.xmode, r, c, p.cols)],
                                      p.y[EwIndex(p.ymode, r, c, p.cols)]);
      p.out[r * p.cols + c] = v;
      sum += v;
    }
    g_model_rowsum[r & 1023] = sum;
  }
  return 0;
#endif
}

void NpuStatsReset() { memset(&g_npu_stats, 0, sizeof(g_npu_stats)); }

void NpuStatsPrint() {
  printf("NPU: %lu runs (%lu staged), %lu CPU fallbacks, %lu kMAC, NPU busy %lu kcycles\n",
         (unsigned long)g_npu_stats.calls, (unsigned long)g_npu_stats.staged_calls,
         (unsigned long)g_npu_stats.cpu_calls,
         (unsigned long)(g_npu_stats.macs / 1000),
         (unsigned long)(g_npu_stats.npu_cycles / 1000));
  printf("NPU EW: %lu runs, %lu kelements, EW busy %lu kcycles\n",
         (unsigned long)g_npu_stats.ew_calls,
         (unsigned long)(g_npu_stats.ew_elems / 1000),
         (unsigned long)(g_npu_stats.ew_cycles / 1000));
}
