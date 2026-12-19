# Measured results

All numbers below come from real runs. Board runs use the five golden test cases
of the platform (`make prog && make run`, Arty A7-100T, 65 MHz). Cycle counts
are the platform's `mcycle` measurement around `interpreter.Invoke()`.
Unmeasured entries are marked `[NOT RUN YET]`.

## 1. Latency

| Version | Hardware | Software | Correct | Total cycles (5 samples) | Per inference |
|---|---|---|---|---|---|
| CPU only (specification's example output) | stock | stock | 5/5 | 263,170,316,212 | ~52.63 G cycles (~809.8 s) |
| v1 (board, OP_PROFILE on) | GEMM NPU (bitstream v1, WNS -0.145 ns: not valid for submission) | plan + fast CPU kernels | 5/5 PASS | 3,695,158,761 | 738.3-739.6 M cycles (~11.4 s) |
| v3 (board, OP_PROFILE on) | GEMM NPU + elementwise engine + row sums (bitstream v3) | plan (incl. index-0-only) + NPU elementwise + fast kernels | 5/5 PASS | 399,313,584 | 79.68-80.43 M cycles (~1.23 s) |
| **v3 (board, graded configuration: distributed `project.mk`, no profiler)** | same | same | **5/5 PASS** | **397,896,138** | **79.39-80.16 M cycles (~1.22 s)** |
| **v3 + MEAN thresholds (board, graded configuration)** | same bitstream v3 | v3 software + MEAN without float (`project/mean_table.h`) | **5/5 PASS** | **356,635,737** | **71.13-71.88 M cycles (~1.10 s)** |
| **v3 + MEAN + SOFTMAX on the row maxima (board, graded configuration)** | same bitstream v3 | previous row + `project/softmax_uniform.h` | **5/5 PASS** | **288,971,393** | **57.54-58.38 M cycles (~0.89 s)** |
| v3 + MEAN + SOFTMAX + P.V as row sums (board, graded configuration) | same bitstream v3 | previous row + `project/masked_matmul.h` | 5/5 PASS | 287,225,293 | 56.66-58.74 M cycles (~0.88 s) |
| **v3 + all of the above + no unread fill + fast requantisation (board, graded configuration)** | same bitstream v3 | previous row + `bert_plan` (5.) + `project/fast_requant.h` | **5/5 PASS** | **269,117,974** | **53.13-54.91 M cycles (~0.83 s)** |

Speed-up of v3 (graded configuration) over the CPU-only template:
263,170,316,212 / 397,896,138 = **661x**. v1 to v3, both with the profiler:
3,695,158,761 / 399,313,584 = 9.25x; the profiler itself costs 0.35 %.

Board logs, 13 Dec 2026, bitstream v3 (WNS +0.211 ns, WHS +0.013 ns):
* profiler on: the development tree with `APP_DEFINES += -DOP_PROFILE=1`;
* graded configuration: a fresh clone of commit `2b2dda8` with the distributed
  `project.mk` copied in unchanged, plus the `fast_ops.cc` change of the same
  day (the identity-matrix size moved out of `.sbss`, see the comment there),
  `make sw_clean` and a full software build. Per test case: 80,160,356 /
  79,406,885 / 79,407,619 / 79,391,545 / 79,529,733 cycles.

MEAN thresholds, 14 Dec 2026: same bitstream v3, rebuilt and run on a second
PC and board. The v3 software measured there the same day gives 397,830,165
cycles (5/5 PASS), so the change saves 10.4 % (263,170,316,212 / 356,635,737 =
**738x** over the CPU template). Per test case: 71,882,858 / 71,128,699 /
71,155,253 / 71,185,440 / 71,283,487 cycles. With the profiler (test case 0,
72,434,250 cycles), MEAN takes 966,559 cycles instead of 8,875,273. Host check:
5/5 public inputs and 200/200 random inputs (seeds 7 and 2026) bit-identical;
`mean_test`: 28,745,209 sums, 0 wrong. The time added to Prepare was not
measured.

SOFTMAX on the row maxima, 14 Dec 2026: same bitstream v3, same PC and board as
the MEAN run. All 8 SOFTMAX of the model have diff_min = 0, so only the elements
equal to the row maximum have an output other than -128, and they all have the
same one, which depends on their number only (`project/softmax_uniform.h`). The
change saves 19.0 % (356,635,737 to 288,971,393 cycles; 263,170,316,212 /
288,971,393 = **911x** over the CPU template). Per test case: 58,378,255 /
57,539,351 / 57,557,505 / 57,640,292 / 57,855,990 cycles. With the profiler
(test case 0, 58,866,887 cycles), SOFTMAX takes 5,528,394 cycles instead of
19,047,280 in the v3 profile below. Host check: 5/5 public inputs and 200/200
random inputs (seeds 7 and 2026) bit-identical; `softmax_test`: 289,662 rows, 0
wrong. On the PC, 78 to 89 % of the rows of the two SOFTMAX that are still
computed in full are constant (5 public inputs).

P.V as row sums, 14 Dec 2026 (same bitstream, PC and board): after such a
SOFTMAX, a row of P holds only its zero point and one other value, so P.V is a
sum of rows of V, computed on the CPU instead of the NPU
(`project/masked_matmul.h`). Alone it saves only 0.6 % (288,971,393 to
287,225,293 cycles), and test case 4 was slower (58,740,487 instead of
57,855,990 cycles). Per test case: 57,872,696 / 56,664,378 / 56,730,151 /
57,217,581 / 58,740,487 cycles.

Cycle counters around each phase (development build, not in the repository)
then gave, for the two P.V products of test case 0 (6.25 M cycles):
requantisation 27 % (87 cycles per output byte), sums of the selected rows
22 %, first scan of P 16 %, column sums of V 16 %, maximum and count 11 %, copy
of the constant rows 7 %. They also showed that about half of SOFTMAX was the
plan filling six constant outputs (125,000 bytes each) that nobody reads.

No unread fill and fast requantisation, 14 Dec 2026 (same bitstream, PC and
board): these outputs are no longer written (`bert_plan.h`, 5.), and P.V uses a
shorter form of the same rounding (`project/fast_requant.h`). Together they save
6.3 % (287,225,293 to 269,117,974 cycles; 263,170,316,212 / 269,117,974 =
**978x** over the CPU template). Per test case: 54,284,636 / 53,133,430 /
53,203,689 / 53,583,666 / 54,912,553 cycles. With the profiler (test case 0,
54,807,231 cycles), SOFTMAX goes from 5,497,540 to 2,967,870 cycles and
BATCH_MATMUL from 11,575,510 to 10,662,117. Host check: 5/5 public inputs and
200/200 random inputs (seeds 7 and 2026) bit-identical; `masked_test`: 407,241
rows, 0 wrong; `requant_test`: 40,000,000 values, 0 wrong.

Re-check of `main`, 18 Dec 2026 (the PC and board of 13 Dec; fresh clone with
the distributed `project.mk`; bitstream rebuilt from the repository with
`make prog`: WNS +0.211 ns, WHS +0.013 ns, all constraints met). Host check:
5/5 public inputs, 100/100 random inputs (seed 7) and 200/200 (seed 2026,
lengths 2 to 125) bit-identical. On the board, commit `7cf72f7` gave 5/5 PASS
and 269,208,832 cycles, but printed the `Actual=` and `Golden=` values as NUL
bytes: newlib's `__malloc_top_pad` is never initialised (see
[`software-walkthrough.md`](software-walkthrough.md), section 6). With
`mallopt(M_TOP_PAD, 0)` in `tflm_runner.cc`: 5/5 PASS, all values printed,
268,850,268 cycles, within 0.1 % of the measurement above (263,170,316,212 /
268,850,268 = 979x). Per test case: 54,231,364 / 53,085,821 / 53,151,450 /
53,533,505 / 54,848,128 cycles.

## 2. Per-operator profile

### CPU template (test case 0, 52.64 G cycles; board, 12 Dec 2026, stock kernels + OP_PROFILE)

Invoke: 52,635,691,786 cycles (the specification's example output for the same
test case: 52,635,942,199). 358 operator calls of 17 types; profiled total
52,635,089,323 cycles (99.9 % of Invoke).

| Operator | Calls | Cycles | Share |
|---|---|---|---|
| FULLY_CONNECTED | 50 | 46,787,578,999 | 88.8 % |
| BATCH_MATMUL | 16 | 2,427,296,419 | 4.6 % |
| SOFTMAX | 8 | 955,012,120 | 1.8 % |
| ADD | 67 | 859,098,594 | 1.6 % |
| MUL | 60 | 572,282,694 | 1.0 % |
| MEAN | 34 | 398,948,801 | 0.7 % |
| SQUARED_DIFFERENCE | 17 | 294,735,922 | 0.5 % |
| SUB | 18 | 294,729,683 | 0.5 % |
| TRANSPOSE | 32 | 31,700,817 | 0.0 % |
| RESHAPE | 33 | 11,235,752 | 0.0 % |
| RSQRT, TANH, GATHER, QUANTIZE, CAST, STRIDED_SLICE, DEQUANTIZE | 23 | 2,469,522 | 0.0 % |

The two required operators are 93.4 % of the template's time (one FC
512 -> 512 takes about 486 M cycles, one FFN FC about 1.95 G).

Shares in this section are the profiler's own (fraction of Invoke,
truncated). The presentation's figure groups the operators and uses the
profiled total as denominator (GEMM 93.5 %, 5.7 %, 42.6 %, 59.7 % for the
template, v1, v3 and v3 with the new CPU kernels).

### v1 (test case 0, 739.6 M cycles; GEMMs on the NPU, elementwise on the CPU)

| Operator | Calls | Cycles | Share |
|---|---|---|---|
| MUL | 60 | 244,787,254 | 33.0 % |
| ADD | 67 | 209,537,452 | 28.3 % |
| SQUARED_DIFFERENCE | 17 | 87,321,154 | 11.8 % |
| SUB | 18 | 85,692,648 | 11.5 % |
| MEAN | 34 | 25,674,496 | 3.4 % |
| SOFTMAX | 8 | 25,130,861 | 3.3 % |
| FULLY_CONNECTED | 50 | 24,880,667 | 3.3 % |
| BATCH_MATMUL | 16 | 16,990,100 | 2.2 % |
| TRANSPOSE | 32 | 9,135,098 | 1.2 % |
| RESHAPE | 33 | 7,424,265 | 1.0 % |
| RSQRT | 17 | 1,724,812 | 0.2 % |
| TANH | | 427,595 | |
| GATHER | | 262,373 | |

Static plan (v1 software): 26 constant tensors, 12 row-identical tensors, 64 dead
operators, 7 constant operators. This profile motivated the elementwise engine:
the four elementwise operators were 84.6 % of the remaining time.

### v3 (test case 0, 80.43 M cycles; profiled total 79.90 M = 99.3 % of Invoke)

| Operator | Calls | Cycles | Share | Runs on |
|---|---|---|---|---|
| FULLY_CONNECTED | 50 | 21,871,666 | 27.1 % | NPU (GEMM) |
| SOFTMAX | 8 | 19,047,280 | 23.6 % | CPU (exact tables) |
| BATCH_MATMUL | 16 | 12,189,804 | 15.1 % | NPU (GEMM) + NPU transposes |
| MEAN | 34 | 8,875,273 | 11.0 % | CPU, NPU row sums |
| MUL | 60 | 4,945,120 | 6.1 % | NPU (EW) |
| ADD | 67 | 4,609,092 | 5.7 % | NPU (EW) |
| TRANSPOSE | 32 | 2,338,908 | 2.9 % | NPU copies / CPU |
| RESHAPE | 33 | 1,979,584 | 2.4 % | NPU copies / CPU |
| SUB | 18 | 1,615,620 | 2.0 % | NPU (EW) |
| SQUARED_DIFFERENCE | 17 | 1,552,382 | 1.9 % | NPU (EW) |
| TANH | 1 | 426,731 | 0.5 % | CPU (stock) |
| GATHER | 1 | 263,562 | 0.3 % | CPU (stock) |
| RSQRT | 17 | 94,288 | 0.1 % | CPU (table) |
| QUANTIZE, CAST, STRIDED_SLICE, DEQUANTIZE | 4 | 91,812 | 0.1 % | CPU (stock) |

NPU counters per inference (identical for the 5 cases): GEMM 182 RUNs (32 with
staged operands), 0 CPU fallbacks, 2,387,421 k MAC, NPU busy 21,977 k cycles;
elementwise 130 EWRUNs, 8,683 k elements, engine busy 8,841 k cycles. Static
plan: 26 constant tensors, 12 row-identical tensors, 43 index-0-only tensors,
62 operators skipped and 7 filled per inference.

Remaining CPU-bound work in this profile: SOFTMAX (23.6 %) and MEAN (11.0 %).
Both were reduced afterwards (section 1 and next table).

### v3 with the new CPU kernels (test case 0, 54.81 M cycles; profiled total 54.31 M = 99.1 % of Invoke; board, 14 Dec 2026)

| Operator | Calls | Cycles | Share | Runs on |
|---|---|---|---|---|
| FULLY_CONNECTED | 50 | 21,765,199 | 39.7 % | NPU (GEMM) |
| BATCH_MATMUL | 16 | 10,662,117 | 19.4 % | QK^T: NPU (GEMM); P.V: CPU (sums of rows) |
| MUL | 60 | 4,944,979 | 9.0 % | NPU (EW) |
| ADD | 67 | 4,613,815 | 8.4 % | NPU (EW) |
| SOFTMAX | 8 | 2,967,870 | 5.4 % | CPU (row maxima) |
| TRANSPOSE | 32 | 2,359,032 | 4.3 % | NPU copies / CPU |
| RESHAPE | 33 | 2,004,583 | 3.6 % | NPU copies / CPU |
| SUB | 18 | 1,616,045 | 2.9 % | NPU (EW) |
| SQUARED_DIFFERENCE | 17 | 1,547,999 | 2.8 % | NPU (EW) |
| MEAN | 34 | 952,958 | 1.7 % | CPU (thresholds), NPU row sums |
| TANH | 1 | 433,777 | 0.7 % | CPU (stock) |
| GATHER | 1 | 263,623 | 0.4 % | CPU (stock) |
| RSQRT | 17 | 88,511 | 0.1 % | CPU (table) |
| QUANTIZE, CAST, STRIDED_SLICE, DEQUANTIZE | 4 | 91,261 | 0.1 % | CPU (stock) |

5 samples with the profiler: 271,752,458 cycles (53.67-55.43 M per sample), 1.0 %
more than without. NPU counters per inference (identical for the 5 cases): GEMM
166 RUNs (16 with staged operands), 0 CPU fallbacks, 2,371,037 k MAC, NPU busy
21,748 k cycles; elementwise 130 EWRUNs, 8,683 k elements, engine busy 8,842 k
cycles. Static plan: 68 operators skipped and 1 filled per inference.

## 3. Simulation estimates (Verilator, DDR3-like memory model)

Not board measurements; used to size the design.

* Elementwise engine: about 1 element per cycle (about 64-65 k cycles per 64 k
  elements, about 125.7 k cycles per 125 k elements); all elementwise jobs of
  one inference about 7.9 M cycles.
* GEMM path: all FULLY_CONNECTED and BATCH_MATMUL RUNs of one inference about
  28.6 M cycles (before the static plan removes the dead and row-identical work).

## 4. Host check (software, bit-exact)

`make -C Platform/sw/host check`: 5/5 public inputs PASS and 100/100 random
inputs bit-identical to the stock TFLM kernels (software of the v3 board run; static plan:
26 constant tensors, 12 row-identical tensors, 43 index-0-only tensors, 64 dead
operators, 7 constant operators).

## 5. Implementation (Vivado 2024.1, post-route, 65 MHz)

| Bitstream | Content | WNS (ns) | WHS (ns) | SoC LUT | SoC FF | SoC BRAM tiles | NPU LUT | NPU FF | NPU RAMB36 / RAMB18 | NPU DSP |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 | GEMM NPU | -0.145 | | | | | | | | |
| v1b | GEMM NPU + local reset synchroniser | +0.025 | +0.013 | 34,485 (54.4 %) | 35,948 | 67 | 5,879 | 5,247 | 48 / - | 137 |
| v2 | + elementwise engine | +0.385 | +0.013 | 36,439 (57.5 %) | 36,935 | 70 | 7,843 | 6,234 | 50 / 2 | 145 |
| **v3** | + row sums (SUMRD) | **+0.211** | +0.013 | 36,396 (57.4 %) | 37,031 (29.2 %) | 71 (52.6 %) | 7,780 | 6,330 | 51 / 2 | 145 |

Neither limiting path is in the NPU. In v3 the worst slack is the recovery check
of the CPU's reset net (`cpu_psr` to the CPU register file, 7.0 ns of routing);
in v2 it was a CPU pipeline path (16 logic levels, 14.8 ns of the 15.385 ns
period). A higher clock (70 MHz) would therefore need CPU changes.
