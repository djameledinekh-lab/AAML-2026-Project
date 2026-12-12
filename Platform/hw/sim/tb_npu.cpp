//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : tb_npu.cpp  (Verilator testbench for hw/srcs/NPU.v)               //
//----------------------------------------------------------------------------//
// What it does                                                               //
//   * Plays the CPU: issues SETREG / RUN / STAT instructions through the     //
//     NPU_start / NPU_done handshake, exactly as Backend_top does.            //
//   * Plays DDR3: an AXI4 slave with a byte-addressed memory, several        //
//     outstanding read bursts returned in order, random ARREADY / RVALID /   //
//     AWREADY / WREADY / BVALID behaviour and random latencies.               //
//   * Checks the AXI rules the NPU must respect: INCR bursts of 4-byte beats,//
//     at most 256 beats, no burst crossing a 4 KiB boundary, WLAST on the    //
//     last beat, W only after AW.                                            //
//   * Runs random GEMMs (shapes, strides, offsets, bias, requantisation,     //
//     M-blocking, reuse of buffer A) and compares every output byte with a   //
//     C++ model that uses TFLM's MultiplyByQuantizedMultiplier arithmetic;   //
//     also checks that no byte outside the output was modified.              //
//   * Runs random elementwise jobs (EWRUN: ADD/SUB/MUL/SQUARED_DIFFERENCE,   //
//     every broadcast mode, chunk boundaries) against TFLM's own formulas    //
//     (AddFunc, SubElementwise, MulElementwise, SquaredDifference), which    //
//     do not use tables: an independent check of the table method.          //
//     Also checks the per-row output sums read back with SUMRD.             //
//                                                                            //
// Build and run: hw/sim/run_sim.sh  (prints PASS/FAIL per test and a cycle   //
// summary of the BERT-Medium shapes).                                         //
//============================================================================//
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <vector>

#include "VNPU.h"
#include "verilated.h"

//---------------------------------------------------------------------------
// TFLM integer arithmetic (gemmlowp double-rounding version, the one the
// platform's TFLM build uses: TFLITE_SINGLE_ROUNDING is not defined).
//---------------------------------------------------------------------------
static int32_t SaturatingRoundingDoublingHighMul(int32_t a, int32_t b) {
  bool overflow = a == b && a == INT32_MIN;
  int64_t ab = (int64_t)a * (int64_t)b;
  int32_t nudge = ab >= 0 ? (1 << 30) : (1 - (1 << 30));
  int32_t hi = (int32_t)((ab + nudge) / (1ll << 31));   // C division: toward 0
  return overflow ? INT32_MAX : hi;
}
static int32_t RoundingDivideByPOT(int32_t x, int exponent) {
  const int32_t mask = (int32_t)((1ll << exponent) - 1);
  const int32_t remainder = x & mask;
  const int32_t threshold = (mask >> 1) + (x < 0 ? 1 : 0);
  return (x >> exponent) + (remainder > threshold ? 1 : 0);
}
static int32_t MultiplyByQuantizedMultiplier(int32_t x, int32_t mult, int shift) {
  int left = shift > 0 ? shift : 0;
  int right = shift > 0 ? 0 : -shift;
  return RoundingDivideByPOT(
      SaturatingRoundingDoublingHighMul((int32_t)((uint32_t)x << left), mult), right);
}

//---------------------------------------------------------------------------
// Simulation state
//---------------------------------------------------------------------------
static VNPU* top;
static uint64_t cycle = 0;
static std::mt19937 rng(12345);
static int rnd(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); }

static const uint32_t MEM_BYTES = 8u << 20;            // 8 MiB of "DDR3"
static std::vector<uint8_t> mem(MEM_BYTES);

// AXI slave behaviour knobs (changed per test).
struct SlaveCfg {
  int ar_ready_pct;    // probability ARREADY = 1
  int r_gap_pct;       // probability of a cycle without RVALID inside a burst
  int r_lat_min, r_lat_max;   // AR accepted -> first R beat
  int aw_ready_pct, w_ready_pct;
  int b_lat_max;
} scfg;

struct RBurst { uint32_t addr; int len; uint64_t ready_at; int beat; };
static std::deque<RBurst> rq;                          // accepted read bursts
struct WBurst { uint32_t addr; int len; int beat; };
static std::deque<WBurst> wq;                          // accepted AW, W pending
static std::deque<uint64_t> bq;                        // pending B responses
static int axi_errors = 0;
static uint64_t r_beats = 0, w_beats = 0;

static void axi_check_burst(const char* ch, uint32_t addr, int len, int size, int burst) {
  if (size != 2 || burst != 1 || (addr & 3)) {
    printf("AXI ERROR %s: size=%d burst=%d addr=%08x\n", ch, size, burst, addr); axi_errors++;
  }
  if (len > 255) { printf("AXI ERROR %s: len %d\n", ch, len); axi_errors++; }
  if ((addr & 0xFFF) + (uint32_t)(len + 1) * 4 > 4096) {
    printf("AXI ERROR %s: 4KiB crossing addr=%08x len=%d\n", ch, addr, len); axi_errors++;
  }
  if (addr + (len + 1) * 4 > MEM_BYTES) {
    printf("AXI ERROR %s: out of memory addr=%08x\n", ch, addr); axi_errors++;
  }
}

// Drive the slave's outputs for the coming cycle (from the model state).
static bool r_gap_now = false;
static void slave_drive() {
  top->M_AXI_ARREADY = rnd(0, 99) < scfg.ar_ready_pct;
  top->M_AXI_AWREADY = rnd(0, 99) < scfg.aw_ready_pct;
  top->M_AXI_WREADY  = rnd(0, 99) < scfg.w_ready_pct;
  r_gap_now = rnd(0, 99) < scfg.r_gap_pct;
  if (!rq.empty() && rq.front().ready_at <= cycle && !r_gap_now) {
    RBurst& b = rq.front();
    uint32_t a = b.addr + 4u * b.beat;
    uint32_t w; memcpy(&w, &mem[a], 4);
    top->M_AXI_RVALID = 1;
    top->M_AXI_RDATA = w;
    top->M_AXI_RLAST = (b.beat == b.len);
    top->M_AXI_RRESP = 0;
    top->M_AXI_RID = 0;
  } else {
    top->M_AXI_RVALID = 0;
    top->M_AXI_RLAST = rnd(0, 1);          // garbage when not valid
    top->M_AXI_RDATA = rng();
  }
  top->M_AXI_BVALID = (!bq.empty() && bq.front() <= cycle);
  top->M_AXI_BRESP = 0;
}

// One clock cycle: sample handshakes before the rising edge, then update the
// slave model with what was transferred.
static void tick() {
  slave_drive();
  top->clk = 0; top->eval();
  bool ar = top->M_AXI_ARVALID && top->M_AXI_ARREADY;
  uint32_t araddr = top->M_AXI_ARADDR; int arlen = top->M_AXI_ARLEN;
  int arsize = top->M_AXI_ARSIZE, arburst = top->M_AXI_ARBURST;
  bool r = top->M_AXI_RVALID && top->M_AXI_RREADY;
  bool aw = top->M_AXI_AWVALID && top->M_AXI_AWREADY;
  uint32_t awaddr = top->M_AXI_AWADDR; int awlen = top->M_AXI_AWLEN;
  int awsize = top->M_AXI_AWSIZE, awburst = top->M_AXI_AWBURST;
  bool w = top->M_AXI_WVALID && top->M_AXI_WREADY;
  uint32_t wdata = top->M_AXI_WDATA; int wstrb = top->M_AXI_WSTRB; int wlast = top->M_AXI_WLAST;
  bool b = top->M_AXI_BVALID && top->M_AXI_BREADY;
  top->clk = 1; top->eval();
  cycle++;

  if (ar) {
    axi_check_burst("AR", araddr, arlen, arsize, arburst);
    rq.push_back({araddr, arlen, cycle + (uint64_t)rnd(scfg.r_lat_min, scfg.r_lat_max), 0});
  }
  if (r) {
    r_beats++;
    if (++rq.front().beat > rq.front().len) rq.pop_front();
  }
  if (w) {
    // W of a burst whose AW was already accepted earlier (writer rule) or in
    // this same cycle.
    if (wq.empty() && !aw) { printf("AXI ERROR W before AW\n"); axi_errors++; }
    if (wq.empty() && aw) { wq.push_back({awaddr, awlen, 0}); aw = false;
      axi_check_burst("AW", awaddr, awlen, awsize, awburst); }
    WBurst& wb = wq.front();
    uint32_t a = wb.addr + 4u * wb.beat;
    for (int i = 0; i < 4; i++)
      if (wstrb & (1 << i)) mem[a + i] = (uint8_t)(wdata >> (8 * i));
    w_beats++;
    if ((wb.beat == wb.len) != (wlast != 0)) { printf("AXI ERROR WLAST mismatch\n"); axi_errors++; }
    if (++wb.beat > wb.len) { wq.pop_front(); bq.push_back(cycle + rnd(1, scfg.b_lat_max)); }
  }
  if (aw) {
    axi_check_burst("AW", awaddr, awlen, awsize, awburst);
    wq.push_back({awaddr, awlen, 0});
  }
  if (b) bq.pop_front();
}

// One NPU instruction: NPU_start pulse, then wait for the NPU_done pulse.
static uint32_t npu(int f3, int f7, uint32_t rs1, uint32_t rs2) {
  top->rs1_i = rs1; top->rs2_i = rs2; top->funct3_i = f3; top->funct7_i = f7;
  top->NPU_start = 1;
  tick();
  top->NPU_start = 0;
  uint64_t t0 = cycle;
  while (!top->NPU_done) {
    tick();
    if (cycle - t0 > 50000000ull) { printf("TIMEOUT f3=%d\n", f3); exit(1); }
  }
  uint32_t out = top->NPU_out;
  tick();
  return out;
}

//---------------------------------------------------------------------------
// One GEMM job
//---------------------------------------------------------------------------
struct Job {
  int M, N, K, lda, ldb, ldc, mblk;
  uint32_t A, B, C, bias;
  bool bias_en, reuse;
  int a_off, b_off;
  int32_t mult; int shift; int zp; int amin, amax;
};

static void set2(int idx, uint32_t a, uint32_t b) { npu(4, idx, a, b); }

static uint32_t run_job(const Job& j) {
  set2(0, j.A, j.lda);
  set2(2, j.B, j.ldb);
  set2(4, j.C, j.ldc);
  set2(6, j.bias, (j.bias_en ? 1u : 0u) | (j.reuse ? 2u : 0u));
  set2(8, j.M, j.N);
  set2(10, j.K, ((uint32_t)(j.b_off & 0x3FF) << 16) | (uint32_t)(j.a_off & 0x3FF));
  set2(12, (uint32_t)j.mult, (uint32_t)j.shift);
  set2(14, (uint32_t)j.zp, ((uint32_t)(j.amax & 0xFF) << 8) | (uint32_t)(j.amin & 0xFF));
  set2(16, j.mblk, 0);
  return npu(5, 0, 0, 0);
}

// Golden output of the job, from the memory contents before the run.
static void golden(const Job& j, const std::vector<uint8_t>& m, std::vector<int8_t>& out) {
  out.assign((size_t)j.M * j.N, 0);
  for (int r = 0; r < j.M; r++)
    for (int n = 0; n < j.N; n++) {
      int32_t acc = 0;
      if (j.bias_en) memcpy(&acc, &m[j.bias + 4 * n], 4);
      for (int k = 0; k < j.K; k++) {
        int a = (int8_t)m[j.A + (size_t)r * j.lda + k];
        int b = (int8_t)m[j.B + (size_t)n * j.ldb + k];
        acc += (a + j.a_off) * (b + j.b_off);
      }
      int32_t y = MultiplyByQuantizedMultiplier(acc, j.mult, j.shift) + j.zp;
      if (y < j.amin) y = j.amin;
      if (y > j.amax) y = j.amax;
      out[(size_t)r * j.N + n] = (int8_t)y;
    }
}

static int fails = 0, tests = 0;

// Runs the job, checks outputs and that nothing else in memory changed.
static uint32_t check_job(const Job& j, const char* name, bool verbose) {
  std::vector<uint8_t> before = mem;
  std::vector<int8_t> gold;
  golden(j, before, gold);
  r_beats = w_beats = 0;
  uint32_t cyc = run_job(j);
  int bad = 0;
  std::vector<uint8_t> expect = before;
  for (int r = 0; r < j.M; r++)
    for (int n = 0; n < j.N; n++) expect[j.C + (size_t)r * j.ldc + n] = (uint8_t)gold[(size_t)r * j.N + n];
  for (uint32_t i = 0; i < MEM_BYTES; i++)
    if (mem[i] != expect[i]) {
      if (bad < 5) printf("  mismatch @%08x got %d exp %d\n", i, (int8_t)mem[i], (int8_t)expect[i]);
      bad++;
    }
  tests++;
  if (bad || axi_errors) fails++;
  if (verbose || bad || axi_errors)
    printf("%-28s M=%4d N=%4d K=%4d mblk=%3d bias=%d reuse=%d  cycles=%8u  "
           "rbeats=%7llu wbeats=%6llu  %s (%d bad bytes)\n",
           name, j.M, j.N, j.K, j.mblk, j.bias_en, j.reuse, cyc,
           (unsigned long long)r_beats, (unsigned long long)w_beats,
           (bad || axi_errors) ? "FAIL" : "PASS", bad);
  axi_errors = 0;
  return cyc;
}

static void fill_random(uint32_t addr, size_t n) {
  for (size_t i = 0; i < n; i++) mem[addr + i] = (uint8_t)rng();
}

// Random job with the given shape (addresses and parameters random).
static Job make_job(int M, int N, int K, bool bias_en, int mblk) {
  Job j{};
  j.M = M; j.N = N; j.K = K;
  j.lda = K + 4 * rnd(0, 1) * rnd(0, 8);
  j.ldb = K + 4 * rnd(0, 1) * rnd(0, 8);
  j.ldc = (M == 1) ? N + rnd(0, 7) : ((N + 15) / 16) * 16 + 16 * rnd(0, 1);
  j.mblk = mblk;
  j.A    = 0x000000 + 4 * rnd(0, 1023);
  j.B    = 0x200000 + 4 * rnd(0, 1023);
  j.C    = 0x600000 + 16 * rnd(0, 255);
  j.bias = 0x7F0000 + 4 * rnd(0, 255);
  j.bias_en = bias_en;
  j.reuse = false;
  j.a_off = rnd(-127, 128);
  j.b_off = rnd(0, 3) ? 0 : rnd(-127, 128);
  j.mult = rnd(1 << 30, 0x7FFFFFFF);
  j.shift = rnd(-14, 1);
  j.zp = rnd(-128, 127);
  if (rnd(0, 2) == 0) { j.amin = j.zp < -128 ? -128 : j.zp; j.amax = 127; }   // ReLU
  else { j.amin = -128; j.amax = 127; }
  fill_random(j.A, (size_t)M * j.lda);
  fill_random(j.B, (size_t)N * j.ldb);
  fill_random(j.bias, 4 * N);
  for (int n = 0; n < N; n++) {            // realistic bias magnitudes
    int32_t bv = rnd(-40000, 40000); memcpy(&mem[j.bias + 4 * n], &bv, 4);
  }
  return j;
}


//---------------------------------------------------------------------------
// One elementwise (EWRUN) job
//---------------------------------------------------------------------------
enum { OP_ADD = 0, OP_SUB = 1, OP_MUL = 2, OP_SQD = 3 };
enum { M_FULL = 0, M_ROW = 1, M_COL = 2, M_SCAL = 3 };
struct EwJob {
  int op, R, C, xmode, ymode, lshift;
  uint32_t X, Y, O;
  int xoff, yoff; int32_t xmult, ymult; int xshift, yshift;
  int32_t omult; int oshift; int zp, amin, amax;
};

static uint32_t run_ew(const EwJob& j) {
  set2(0, j.X, 0);
  set2(2, j.Y, 0);
  set2(4, j.O, 0);
  set2(8, j.R, j.C);
  set2(12, (uint32_t)j.omult, (uint32_t)j.oshift);
  set2(14, (uint32_t)j.zp, ((uint32_t)(j.amax & 0xFF) << 8) | (uint32_t)(j.amin & 0xFF));
  uint32_t mode = j.op | (j.xmode << 2) | (j.ymode << 4) | (j.lshift << 8);
  set2(18, mode, (uint32_t)j.xoff);
  set2(20, (uint32_t)j.yoff, (uint32_t)j.xmult);
  set2(22, (uint32_t)j.xshift, (uint32_t)j.ymult);
  set2(24, (uint32_t)j.yshift, 0);
  return npu(7, 0, 0, 0);
}

// Index of input element for output (r, c) in the given mode.
static size_t ew_idx(int mode, int r, int c, int C) {
  switch (mode) {
    case M_FULL: return (size_t)r * C + c;
    case M_ROW:  return (size_t)c;
    case M_COL:  return (size_t)r;
    default:     return 0;
  }
}

// TFLM's formulas, element by element (no tables).
static int8_t ew_ref(const EwJob& j, int8_t x, int8_t y) {
  int32_t out;
  if (j.op == OP_MUL) {
    out = j.zp + MultiplyByQuantizedMultiplier((x + j.xoff) * (y + j.yoff), j.omult, j.oshift);
  } else {
    int32_t s1 = MultiplyByQuantizedMultiplier((x + j.xoff) * (1 << j.lshift), j.xmult, j.xshift);
    int32_t s2 = MultiplyByQuantizedMultiplier((y + j.yoff) * (1 << j.lshift), j.ymult, j.yshift);
    int32_t raw = (j.op == OP_ADD) ? s1 + s2 : (j.op == OP_SUB) ? s1 - s2 : (s1 - s2) * (s1 - s2);
    out = MultiplyByQuantizedMultiplier(raw, j.omult, j.oshift) + j.zp;
  }
  if (out < j.amin) out = j.amin;
  if (out > j.amax) out = j.amax;
  return (int8_t)out;
}

static uint32_t check_ew(const EwJob& j, const char* name, bool verbose) {
  std::vector<uint8_t> expect = mem;
  for (int r = 0; r < j.R; r++)
    for (int c = 0; c < j.C; c++) {
      int8_t x = (int8_t)mem[j.X + ew_idx(j.xmode, r, c, j.C)];
      int8_t y = (int8_t)mem[j.Y + ew_idx(j.ymode, r, c, j.C)];
      expect[j.O + (size_t)r * j.C + c] = (uint8_t)ew_ref(j, x, y);
    }
  r_beats = w_beats = 0;
  uint32_t cyc = run_ew(j);
  int bad = 0;
  for (uint32_t i = 0; i < MEM_BYTES; i++)
    if (mem[i] != expect[i]) {
      if (bad < 5) printf("  mismatch @%08x got %d exp %d\n", i, (int8_t)mem[i], (int8_t)expect[i]);
      bad++;
    }
  // Row sums (SUMRD, funct3 3): sum of the int8 outputs of each row (the
  // RAM keeps rows modulo 1024; checked when all rows fit).
  if (j.R <= 1024) {
    for (int r = 0; r < j.R; r++) {
      int32_t ref = 0;
      for (int c = 0; c < j.C; c++) ref += (int8_t)expect[j.O + (size_t)r * j.C + c];
      const int32_t got = (int32_t)npu(3, 0, (uint32_t)r, 0);
      if (got != ref) {
        if (bad < 5) printf("  row sum %d got %d exp %d\n", r, got, ref);
        bad++;
      }
    }
  }
  tests++;
  if (bad || axi_errors) fails++;
  if (verbose || bad || axi_errors)
    printf("%-28s op=%d R=%4d C=%4d x=%d y=%d  cycles=%8u  rbeats=%7llu wbeats=%6llu  %s (%d bad bytes)\n",
           name, j.op, j.R, j.C, j.xmode, j.ymode, cyc, (unsigned long long)r_beats,
           (unsigned long long)w_beats, (bad || axi_errors) ? "FAIL" : "PASS", bad);
  axi_errors = 0;
  return cyc;
}

// Random job: realistic TFLite parameter ranges per operator.
static EwJob make_ew(int op, int R, int C, int xmode, int ymode) {
  EwJob j{};
  j.op = op; j.R = R; j.C = C; j.xmode = xmode; j.ymode = ymode;
  j.X = 0x000000 + 4 * rnd(0, 4095);
  j.Y = 0x200000 + 4 * rnd(0, 4095);
  j.O = 0x600000 + 16 * rnd(0, 1023);
  j.xoff = rnd(-127, 128); j.yoff = rnd(-127, 128);
  j.xmult = rnd(1 << 30, 0x7FFFFFFF); j.ymult = rnd(1 << 30, 0x7FFFFFFF);
  j.omult = rnd(1 << 30, 0x7FFFFFFF);
  if (op == OP_MUL) {
    j.lshift = 0; j.oshift = rnd(-16, 2);
  } else if (op == OP_SQD) {
    j.lshift = 7; j.xshift = rnd(-8, -1); j.yshift = rnd(-8, -1); j.oshift = rnd(-24, 0);
  } else {
    j.lshift = 20; j.xshift = rnd(-12, -1); j.yshift = rnd(-12, -1); j.oshift = rnd(-24, 0);
  }
  j.zp = rnd(-128, 127);
  if (rnd(0, 3) == 0) { j.amin = rnd(-128, 0); j.amax = rnd(0, 127); }
  else { j.amin = -128; j.amax = 127; }
  auto len = [&](int mode) -> size_t {
    return mode == M_FULL ? (size_t)R * C : mode == M_ROW ? C : mode == M_COL ? R : 1; };
  fill_random(j.X, len(xmode));
  fill_random(j.Y, len(ymode));
  return j;
}

static int max_mblk(int K) {             // largest legal multiple of 2
  int m = 32768 / (K / 4);
  m &= ~1;
  return m > 65534 ? 65534 : m;
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  top = new VNPU;
  int n_random = argc > 1 ? atoi(argv[1]) : 60;

  // Reset.
  scfg = {70, 20, 2, 40, 70, 70, 20};
  top->rst_n = 0; top->NPU_start = 0;
  for (int i = 0; i < 5; i++) tick();
  top->rst_n = 1;
  for (int i = 0; i < 3; i++) tick();

  // 1) Stock operation (platform test): rs1 + rs2 + funct7.
  {
    uint32_t r = npu(0, 5, 100, 200);
    tests++;
    if (r != 305) { printf("stock op FAIL: %u\n", r); fails++; }
    else printf("stock op (funct3 0)           PASS (100+200+5 = %u)\n", r);
  }

  // 2) Random jobs under random AXI behaviour.
  for (int t = 0; t < n_random; t++) {
    scfg.ar_ready_pct = rnd(30, 100);
    scfg.r_gap_pct = rnd(0, 40);
    scfg.r_lat_min = rnd(1, 20);
    scfg.r_lat_max = scfg.r_lat_min + rnd(0, 60);
    scfg.aw_ready_pct = rnd(30, 100);
    scfg.w_ready_pct = rnd(30, 100);
    scfg.b_lat_max = rnd(1, 30);
    int K = 4 * rnd(1, (t % 5 == 0) ? 512 : 64);
    int M = rnd(1, (t % 3 == 0) ? 130 : 40);
    int N = rnd(1, (t % 4 == 0) ? 70 : 40);
    int mm = max_mblk(K);
    int mblk = 2 * rnd(1, std::max(1, std::min(mm, M + 4) / 2));
    if (mblk > mm) mblk = mm;
    Job j = make_job(M, N, K, rnd(0, 1), mblk);
    char name[64]; snprintf(name, sizeof name, "random #%d", t);
    check_job(j, name, false);
    // Reuse of buffer A: same A, new B, only when one block holds all rows.
    if (M <= mblk && rnd(0, 1)) {
      // make_job() writes new random A bytes, possibly over j's A region:
      // save j's A bytes and put them back, so DDR3 still matches buffer A.
      std::vector<uint8_t> a_saved(mem.begin() + j.A, mem.begin() + j.A + (size_t)M * j.lda);
      Job j2 = make_job(M, N, K, rnd(0, 1), mblk);
      std::copy(a_saved.begin(), a_saved.end(), mem.begin() + j.A);
      j2.A = j.A; j2.lda = j.lda; j2.reuse = true;
      snprintf(name, sizeof name, "random #%d reuse-A", t);
      check_job(j2, name, false);
    }
  }
  printf("random tests: %d run, %d failed\n", tests, fails);

  // 2b) Random elementwise jobs: every operator and broadcast mode, sizes
  //     that cross the 2048-byte chunk boundary, random AXI behaviour.
  for (int t = 0; t < n_random; t++) {
    scfg.ar_ready_pct = rnd(30, 100);
    scfg.r_gap_pct = rnd(0, 40);
    scfg.r_lat_min = rnd(1, 20);
    scfg.r_lat_max = scfg.r_lat_min + rnd(0, 60);
    scfg.aw_ready_pct = rnd(30, 100);
    scfg.w_ready_pct = rnd(30, 100);
    scfg.b_lat_max = rnd(1, 30);
    int op = rnd(0, 3);
    int R = rnd(1, (t % 3 == 0) ? 130 : 20);
    int C = rnd(1, (t % 4 == 0) ? 700 : 64);
    int xm = rnd(0, 3), ym = rnd(0, 3);
    EwJob j = make_ew(op, R, C, xm, ym);
    char name[64]; snprintf(name, sizeof name, "ew random #%d", t);
    check_ew(j, name, false);
  }
  printf("random tests incl. elementwise: %d run, %d failed\n", tests, fails);

  // 3) BERT-Medium shapes with a DDR3-like slave (no stalls, ~50-cycle
  //    latency), to estimate cycles. Every result is still checked.
  scfg = {100, 0, 45, 55, 100, 100, 10};
  struct S { const char* name; int M, N, K; bool bias; int mblk; int count; } shapes[] = {
    {"FC  Q/K/V/out 125x512x512", 125, 512, 512, true, 126, 32},
    {"FC  FFN1 125x2048x512",     125, 2048, 512, true, 126, 8},
    {"FC  FFN2 125x512x2048",     125, 512, 2048, true, 64, 8},
    {"BMM QK^T 125x125(128)x64",  125, 125, 64, false, 126, 64},
    {"BMM PV 125x64x128",         125, 64, 128, false, 126, 64},
    {"FC  pooler 1x512x512",        1, 512, 512, true, 2, 1},
    {"FC  classifier 1x2x512",      1, 2, 512, false, 2, 1},
  };
  double total = 0;
  for (auto& s : shapes) {
    Job j = make_job(s.M, s.N, s.K, s.bias, s.mblk);
    uint32_t c = check_job(j, s.name, true);
    total += (double)c * s.count;
  }
  printf("estimated GEMM cycles per inference (all layers, x count): %.0f\n", total);

  // 4) BERT-Medium elementwise shapes (count = calls per inference).
  struct E { const char* name; int op, R, C, xm, ym, count; } eshapes[] = {
    {"EW ADD 125x512 full+full",   OP_ADD, 125, 512, M_FULL, M_FULL, 26},
    {"EW SQD 125x512 full-col",    OP_SQD, 125, 512, M_FULL, M_COL, 17},
    {"EW MUL 125x512 col*row",     OP_MUL, 125, 512, M_COL, M_ROW, 17},
    {"EW MUL 125x512 full*full",   OP_MUL, 125, 512, M_FULL, M_FULL, 17},
    {"EW MUL 125x512 col*full",    OP_MUL, 125, 512, M_COL, M_FULL, 17},
    {"EW SUB 125x512 row-full",    OP_SUB, 125, 512, M_ROW, M_FULL, 17},
    {"EW MUL 1000x125 full*scal",  OP_MUL, 1000, 125, M_FULL, M_SCAL, 2},
    {"EW ADD 1000x125 full+row",   OP_ADD, 1000, 125, M_FULL, M_ROW, 2},
    {"EW ADD 1000x125 full+scal",  OP_ADD, 1000, 125, M_FULL, M_SCAL, 2},
  };
  double etotal = 0;
  for (auto& e : eshapes) {
    EwJob j = make_ew(e.op, e.R, e.C, e.xm, e.ym);
    uint32_t c = check_ew(j, e.name, true);
    etotal += (double)c * e.count;
  }
  printf("estimated elementwise cycles per inference (NPU part): %.0f\n", etotal);
  printf("TOTAL: %d tests, %d failed\n", tests, fails);
  top->final();
  delete top;
  return fails ? 1 : 0;
}
