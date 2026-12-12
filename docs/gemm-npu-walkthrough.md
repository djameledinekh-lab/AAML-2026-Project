# GEMM path of the NPU: design walkthrough

This document explains `Platform/hw/srcs/NPU.v` (GEMM part) and the modules it
uses: `npu_reader.v`, `npu_pe_array.v`, `npu_requant.v`, `npu_writer.v` and
`npu_sdp_ram.v`. The elementwise engine (`npu_ew.v`) has its own walkthrough,
[`ew-engine-walkthrough.md`](ew-engine-walkthrough.md).

## 1. What one RUN instruction computes

One `RUN` instruction (CUSTOM-0, funct3 = 5) computes a whole quantized matrix
product directly in DDR3:

```
C[m][n] = clamp( MBQM( bias[n] + sum_k (A[m][k] + a_off) * (B[n][k] + b_off),
                       mult, shift ) + zp,  act_min, act_max )
```

* `A` is `M x K`, `B` is `N x K` (both int8, row-major, row strides `lda`,
  `ldb`), `C` is `M x N` int8 with row stride `ldc`.
* `MBQM` is TFLite's `MultiplyByQuantizedMultiplier` (gemmlowp double rounding),
  reproduced bit-exactly by `npu_requant.v`.
* `FULLY_CONNECTED`: A = input activations, B = weights `[out][in]`,
  `a_off = -input_zero_point`, `b_off = 0`, bias = the int32 bias.
* `BATCH_MATMUL`: one RUN per head; A = LHS rows, B = rows of RHS transposed,
  both offsets = minus the zero points, no bias.

The CPU writes the operands' addresses and parameters with `SETREG`
(funct3 = 4, two registers per instruction), then issues `RUN`. The CPU is
stalled until the NPU raises `NPU_done`; `rd` then holds the number of cycles the
RUN took.

| cfg | name | meaning |
|---|---|---|
| 0, 1 | A_ADDR, lda | address and row stride of A (bytes, multiples of 4) |
| 2, 3 | B_ADDR, ldb | address and row stride of B |
| 4, 5 | C_ADDR, ldc | address (multiple of 16) and row stride of C |
| 6 | BIAS_ADDR | int32 bias vector |
| 7 | FLAGS | bit 0 bias enable, bit 1 "A is already in buffer A" |
| 8, 9, 10 | M, N, K | sizes (K multiple of 4, at most 2048) |
| 11 | OFFS | `[9:0]` a_off, `[25:16]` b_off |
| 12, 13, 14 | MULT, SHIFT, ZP | output requantisation |
| 15 | ACT | `[7:0]` act_min, `[15:8]` act_max |
| 16 | MBLK | rows of A per block (multiple of P_M, MBLK * K/4 <= 32768) |

## 2. Dataflow in one picture

```
            DDR3 (AXI4, 32-bit)
              |  AR/R                                         AW/W/B
              v                                                 ^
        +-------------+   beats tagged {dest,row,kw}        +----------+
        | npu_reader  |-----------------+                   |npu_writer|
        +-------------+                 |                   +----------+
              ^ stream requests         v                        ^ 16-byte row segments
        +-------------+     +---------------------------+   +---------+
        | FETCH       |     | buffer A  (2 banks, 128 KiB)|  | PACKER  |
        | PLANNER FSM |     | buffer B  (16 banks, 2 halves)| +---------+
        +-------------+     | bias regs (2 x 16 int32)  |        ^ int8
              ^  half/a     +---------------------------+   +-----------+
              |  state flags        |  1 A word / row,      | requant   |
        +-------------+             |  1 B word / column    | (7 stages)|
        | COMPUTE     |------------>v  per cycle            +-----------+
        | SEQUENCER   |      +--------------+  out_acc       ^ 1 int32/cycle
        +-------------+      | PE array 2x16|--------------->| DRAIN     |
                             | 128 MAC/cycle|                +-----------+
                             +--------------+
```

* **Output-stationary array.** PE(r, c) keeps the accumulator of output
  `C[m0 + r][n0 + c]`. Each cycle the array receives one 32-bit word (4 int8
  values of the K dimension) per row of A and one per column (row of B), and
  every PE adds four products. 2 rows x 16 columns x 4 = **128 MAC per cycle**.
* **Buffer A** holds a block of up to MBLK rows of A (the activations), loaded
  once. Row `r` is in bank `r % 2` at word `(r / 2) * K/4 + kw`, so both rows of
  a group are read in the same cycle at the same address.
* **Buffer B** holds one *tile*: 16 rows of B (16 output channels), K/4 words
  each, one bank per tile row. It has two halves: while the array computes on
  one half, the reader fills the other with the next tile. The weight stream,
  the only large DDR3 traffic, is overlapped with computation.
* **Bias registers**: the 16 int32 biases of the tile, one set per half.
* The finished 2 x 16 int32 sums of a group are drained through one pipelined
  requantiser (1 value per cycle) and packed into 16-byte row segments, which the
  writer sends as 4-beat AXI bursts.

The loop order is: **block** of A rows -> **tile** of 16 columns -> **group** of
2 rows -> **k-word**. For BERT-Medium's FFN2 (K = 2048) the 125 rows do not fit
in buffer A, so MBLK rows are processed per block and B is streamed once per
block. For the other GEMMs the whole A fits and B is streamed exactly once.

## 3. The three state machines and how they talk

Three FSMs run concurrently. They communicate only through **state flags**:

* `half_st[0]`, `half_st[1]` (one per B half) and `a_st` (buffer A), each
  `EMPTY` -> `LOADING` -> `FULL` -> `EMPTY`.
* Events that move them:

| event | set by | effect |
|---|---|---|
| `fp_mark_a_loading` | fetch planner, when it requests an A block | `a_st <= LOADING` |
| `sd_valid && sd_dest == D_A` | reader, last beat of the A stream | `a_st <= FULL` |
| `cs_release_a` | compute sequencer, block finished | `a_st <= EMPTY` |
| `fp_mark_h_loading` | planner, B tile requested into half `fp_h` | `half_st[fp_h] <= LOADING` |
| `sd_valid && sd_dest == D_B0/D_B1` | reader, last beat of the tile | `half_st[h] <= FULL` |
| `cs_release_h` | sequencer, 8 cycles after a tile ended | `half_st[cs_h_rel] <= EMPTY` |

At `run_go` all flags are reset to EMPTY (or `a_st = FULL` when FLAGS bit 1 says
A is reused from the previous RUN: the Q, K and V projections share their input,
so A is loaded once for three RUNs).

### 3.1 Fetch planner (`fp_state`)

It issues the reader requests in the order the array will need the data.

| state | what it does | leaves when |
|---|---|---|
| `FP_IDLE` | waits | `run_go`: latch A address, M -> `FP_A` |
| `FP_A` | requests the A block (`rows = min(rows_left, MBLK)`, `K/4` words per row, stride `lda`, dest `D_A`), unless block 0 is reused; resets the tile counters | next cycle -> `FP_WAITH` |
| `FP_WAITH` | waits until the half it will fill (`fp_h`) is EMPTY (the array has released it) | -> `FP_BIAS` (bias enabled) or `FP_B` |
| `FP_BIAS` | requests 16 bias words into `D_BIAS0/1` | -> `FP_B` |
| `FP_B` | requests the tile: `min(16, N - n0)` rows of B, K/4 words each, into half `fp_h`; marks it LOADING | -> `FP_NEXT` |
| `FP_NEXT` | flips `fp_h`, advances `n0 += 16`, B address `+= 16 * ldb`, bias `+= 64` | last tile -> `FP_WAITA`, else `FP_WAITH` |
| `FP_WAITA` | last block: back to idle. Otherwise waits until the array released buffer A, then advances the A address by `MBLK * lda` | -> `FP_IDLE` or `FP_A` |

Every request uses a valid/ready handshake with the reader: the planner sets
`rq_valid` and the registers; it is cleared when `rq_valid && rq_ready`. Each
state that requests waits for `!rq_valid` (the previous request was taken).

### 3.2 Compute sequencer (`cs_state`)

It walks blocks, tiles, groups and k-words, and drives the array.

| state | what it does | leaves when |
|---|---|---|
| `CS_IDLE` | waits | `run_go` -> `CS_WAITA` |
| `CS_WAITA` | waits for `a_st == FULL` | -> `CS_WAITB` (block size latched) |
| `CS_WAITB` | waits for `half_st[cs_h] == FULL` | -> `CS_GROUP` (group 0, k-word 0) |
| `CS_GROUP` | issues **one k-word per cycle**: buffer-A address `g_base + kw`, buffer-B address `{cs_h, kw}`. At the last k-word it stores the group's output tag (C address, valid columns, valid rows) | last group -> `CS_TILEND`, else next group |
| `CS_TILEND` | schedules the release of half `cs_h` (after 8 cycles: the array reads the bias a few cycles after the first k-word), flips `cs_h` | next tile -> `CS_WAITB`; last tile of a block -> releases A, next block -> `CS_WAITA` or `CS_FLUSH` |
| `CS_FLUSH` | waits until the array, drain, requantiser, writer and reader are all idle (every byte in DDR3) | pulses `run_finish` -> `CS_IDLE` |

The array control signals (`is_valid`, `is_first`, `is_last`, `is_half`) are
registered once, so they arrive at the array **together with the RAM read data**
(the RAMs have one cycle of read latency).

**Back-pressure (`stall_last`).** The array has only one copy of its output
register `out_acc`. The last k-word of a group (which makes the array copy its
sums into `out_acc`) may enter the array only if the previous group's sums have
already been taken by the drain. So the sequencer holds the last k-word while
`last_inflight || drain_busy || pe_out_valid_d`. With K/4 >= 32 cycles per
group and a 32-cycle drain this stall is rare (it is counted by `STAT 3`).

### 3.3 Drain, requantiser and packer

* On `pe_out_valid` the drain copies the group's tag into one of two tag slots
  (`dr_par` ping-pong) and then feeds the requantiser one value per cycle, row
  by row, 16 columns per row.
* It starts a new row only when the writer queue has room (`wq_count <= 4` of
  8 entries); this is the only back-pressure from the AXI write channel.
* `npu_requant` is a 7-stage pipeline (left shift, 32x32 multiply split over
  DSP48E1s, nudge, divide by 2^31, rounding right shift, zero point, clamp). A
  tag `{parity, row, column}` travels with each value.
* The packer shifts the bytes into a 128-bit register. At column 15 it pushes
  one writer entry: address `tag_addr + row * ldc`, the 16 bytes, and a byte
  strobe (columns beyond N are masked, so a partial last tile never overwrites
  memory). Padding rows beyond M are not pushed at all.

### 3.4 Reader and writer (AXI4)

* `npu_reader` turns a 2-D stream request into INCR bursts: one segment if the
  rows are contiguous, otherwise one per row; bursts of at most 256 beats that
  never cross a 4 KiB boundary; up to 4 bursts in flight. All bursts use ID 0,
  so the beats return in request order and a small FIFO of stream descriptors
  is enough to label each beat with `{dest, row, kw}`. `RREADY` is always 1:
  every destination is a RAM that the planner made free before requesting.
* `npu_writer` sends each 16-byte entry as one 4-beat burst (16-byte aligned,
  so it never crosses 4 KiB). AW runs ahead of W; `idle` means queue empty and
  every B response received.

## 4. Cycle-by-cycle timeline of one tile

Example: FC with K = 512 (K/4 = 128 words), N = 512, M = 125.

| cycle (relative) | event |
|---|---|
| 0 | `CS_WAITB` sees `half_st[0] == FULL` -> `CS_GROUP` |
| 1 | k-word 0 of group 0 issued: RAM addresses presented |
| 2 | RAM data + `is_first` reach the array (S1) |
| 1 ... 128 | k-words 0 ... 127 issued, one per cycle |
| 129 | k-word 0 of group 1 (rows 2, 3) issued, no bubble |
| ~133 | group 0's sums leave the array (`pe_out_valid`), drain starts (32 values, 32 cycles) |
| ... | 63 groups of 2 rows (125 rows, the last group has 1 valid row) |
| ~8,064 | `CS_TILEND`: tile 0 finished; tile 1 is already in half 1 |

Meanwhile the reader has fetched tile 1 (16 x 512 bytes = 2,048 words) into the
other half, which takes ~2,100 cycles at one 32-bit beat per cycle: far less
than the ~8,064 cycles of compute, so the array never waits for B in this case.
For one FC 512 -> 512 the NPU needs about 32 tiles x 8,064 = 258k cycles of
compute; the measured value per call is in `docs/RESULTS.md`.

## 5. Why the result is bit-exact

* The array computes exactly `bias + sum (a + a_off)(b + b_off)` in int32
  (10-bit signed operands, 19-bit products, sums far inside int32 for K <= 2048).
* `npu_requant` implements the same integer formula as TFLM's
  `MultiplyByQuantizedMultiplier` (double rounding), checked against TFLM's own
  function in the Verilator testbench (random accumulators, multipliers and
  shifts, plus every output of the random GEMMs).
* Rounding, saturation and the activation clamp are therefore identical to
  `reference_integer_ops::FullyConnected` and to TFLM's `BatchMatMul`.

## 6. Resources and timing (Arty A7-100T, 65 MHz)

The measured numbers of each bitstream (WNS, LUT, FF, BRAM, DSP of the NPU and
of the whole SoC) are in [`RESULTS.md`](RESULTS.md).

## 7. How it is verified

1. **Verilator** (`Platform/hw/sim/run_sim.sh`): `tb_npu.cpp` drives the real
   `NPU.v` through a cycle-accurate AXI4 memory model with random latencies, gaps
   and stalls, runs directed and random GEMMs (including partial tiles,
   M = 1, K = 2048 with blocking, A reuse) and compares every output byte with a
   C model that calls TFLM's own requantisation.
2. **Host check** (`Platform/sw/host`): the full TFLM BERT model on the PC, with
   the NPU replaced by a bit-exact C model of the instruction set; the outputs
   must be identical to the stock kernels for 100 random inputs.
3. **Board**: `make prog && make run`, 5/5 golden tests.
