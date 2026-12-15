# Elementwise engine (`npu_ew.v`): cycle-by-cycle walkthrough

This note explains the elementwise engine block by block: what each state machine does, which
signal moves in which cycle, and why the result is bit-exact with TFLite Micro. Read it with
`Platform/hw/srcs/npu_ew.v` open.

## 1. What problem it solves

Once the matrix products run on the NPU, the largest remaining CPU cost of BERT-Medium is
elementwise int8 arithmetic: the residual ADDs, the LayerNorm chain (SQUARED_DIFFERENCE, MUL,
SUB, ADD) and the attention scale/mask operations. These come to about 7 million output
bytes per inference. On the RV32IM CPU every output byte costs tens of cycles: two loads, two
input rescalings, a 32×32→64-bit multiply and a rounding shift. The engine produces **one
output byte per clock cycle** in hardware.

## 2. The arithmetic and why tables are exact

TFLite's int8 ADD (`AddFunc`), SUB (`SubElementwise`) and SQUARED_DIFFERENCE all have this
form:

```
s1 = MBQM((x + off1) << left_shift, mult1, shift1)      depends on x only
s2 = MBQM((y + off2) << left_shift, mult2, shift2)      depends on y only
raw = s1 + s2 | s1 - s2 | (s1 - s2)^2
out = clamp(MBQM(raw, out_mult, out_shift) + zp, act_min, act_max)
```

`x` is an int8, so `s1` can take only 256 values. The engine computes them once per call into
table **T1** (and `s2` into **T2**). Per element, only `T1[x]`, `T2[y]`, the combination and
the output rescaling are left. This rearrangement is exact: every element still gets
the same integer as in the reference.

MUL (`MulElementwise`) multiplies the offset inputs directly:
`out = clamp(MBQM((x + off1) * (y + off2), out_mult, out_shift) + zp)`. For MUL the tables
hold `x + off1` and `y + off2`.

## 3. Broadcasting

The output is seen as `rows × cols` (cols = last dimension). Each input has a *layout*:

| layout | element for output (r, c) | used by |
|---|---|---|
| FULL | `x[r*cols + c]` | residual ADD, LayerNorm MULs |
| ROW  | `x[c]` | gamma, beta, attention mask |
| COL  | `x[r]` | per-row mean and 1/σ of LayerNorm |
| SCAL | `x[0]` | attention scale, epsilon |

ROW, COL and SCAL vectors are loaded once into the input's buffer (≤ 4 KiB). FULL inputs are
streamed.

## 4. Three state machines

All three start on `go_d`, one cycle after the EWRUN instruction (`go`). In the `go` cycle
the engine registers the derived sizes (`r_n`, `r_nchunks`, `r_last_m1`, vector word counts).

### 4.1 Table build (TB)

| state | what happens each cycle | leaves when |
|---|---|---|
| `TB_IDLE`/`TB_DONE` | nothing | `go_d`: to `TB_MUL` (MUL) or `TB_T1` |
| `TB_T1` | sends entry `tb_i` = `(v + x_off) << lshift` with tag `{1, 0, tb_i}` into the requantiser, which uses `x_mult`/`x_shift` | `tb_i == 255` |
| `TB_W1` | waits until the 256 entries have left the requantiser (`tb_infl == 0`) | then `TB_T2` |
| `TB_T2`, `TB_W2` | same for T2 with `y_off`, `y_mult`, `y_shift` | → `TB_DONE` |
| `TB_MUL` | writes `v + x_off` to T1 and `v + y_off` to T2 directly, one index per cycle | `tb_i == 255` → `TB_DONE` |

Each table entry comes out of the requantiser 8 cycles later, carrying its tag. The tag says
"table entry, table 1 or 2, index i", and the write port stores `out_raw` (the MBQM result
before zero point and clamp) at that index. The W states guarantee that the requantiser's
multiplier/shift inputs change only when the pipeline is empty. The requantiser runs with the
x parameters in T1/W1, the y parameters in T2/W2, and the output parameters otherwise.

Cost: about 2 × (256 + 9) ≈ 530 cycles per call (256 for MUL). Fetching the first chunk
proceeds in parallel.

### 4.2 Fetch (EF)

| state | action |
|---|---|
| `EF_IDLE` | on `go_d`: chunk 0, half 0 → `EF_XV` |
| `EF_XV` | x is ROW/COL/SCAL: request its vector (`rq_valid` held until `rq_ready`), dest `D_EXV` |
| `EF_YV` | same for y, dest `D_EYV` |
| `EF_WAIT` | all chunks requested → `EF_IDLE`; else wait until half `ef_h` is EMPTY, mark it LOADING |
| `EF_X` | x is FULL: request chunk k (≤ 2048 bytes) into half `ef_h` |
| `EF_Y` | y is FULL: request chunk k; then k+1, addresses +2048, other half |

A request is a single contiguous "row" for `npu_reader` (rows = 1), which splits it into AXI
INCR bursts that never cross 4 KiB. Each returned beat carries a destination tag (`bo_dest`)
and its word index (`bo_kw`). The engine writes it into its buffer at
`{half, word index}` for chunks or `word index` for vectors. `sd_valid`/`sd_dest` say that a
whole stream has arrived.

### 4.3 Buffer status (double buffering)

Each half `h` (2048 bytes of x and of y) has a status: EMPTY → LOADING (fetch marked it) →
FULL (both FULL inputs of the chunk arrived: `hx_ok[h] && hy_ok[h]`) → EMPTY (compute
released it with `ec_rel`). While compute works on half 0, fetch fills half 1, so after the
first chunk the DDR3 reads are hidden behind computation.

### 4.4 Compute (EC)

| state | action |
|---|---|
| `EC_IDLE` | on `go_d`: chunk 0, half 0, (r, c) = (0, 0) |
| `EC_WAIT` | waits for: tables ready, vectors present, half `ec_h` FULL |
| `EC_RUN` | if the writer queue has room (`wq_count <= 4`): issues element `ec_i` and advances (r, c). At the chunk end it releases the half (`ec_rel`), switches halves, and goes to `EC_WAIT`, or to `EC_FLUSH` after the last chunk |
| `EC_FLUSH` | waits until the pipeline is empty, the writer has received every B response and the reader is idle; then pulses `done` |

## 5. The element pipeline (one element per cycle)

| stage | cycle | what happens |
|---|---|---|
| P0 | t | `x_ba`/`y_ba` = byte address in the buffer (from layout, half, i, r, c); the buffer RAM read starts |
| P1 | t+1 | the 32-bit word arrives; the byte lane selected by the address's low 2 bits is the int8 value, which addresses T1/T2 |
| P2 | t+2 | `T1[x]`, `T2[y]` arrive; sum or difference; multiplier operands chosen (MUL: t1, t2; SQD: d, d) |
| P3 | t+3 | 18×18 signed product in one DSP48 (registered) |
| P4 | t+4 | select sum or product → requantiser input register |
| R1–R7 | t+5…t+11 | `npu_requant`: SRDHM (64-bit product, nudge, high word), rounding right shift, + zero point, clamp |
| pack | t+12 | byte stored in lane `pk_cnt` of the 16-byte segment; at the 16th byte (or the last element) the segment goes to the writer queue with its byte strobes |

The valid bit travels with the data (`v1…v4`, then the requantiser's own valid). An element
issued in cycle t leaves the requantiser 12 cycles later. Because one element enters each
cycle and nothing stalls inside the pipeline, the engine's only back-pressure is the issue
condition `wq_count <= 4`: the writer queue (8 entries) always has room for the ≤ 4 segments
that can still be inside the pipeline.

## 6. Why the 18-bit multiplier and 32-bit sums are exact

* MUL: `|x + off| ≤ 256`, so table values fit 18 bits and the product fits 32 bits. The
  driver checks the offsets.
* SQD: TFLite scales both inputs by at most 1/2 of the larger scale, so
  `|s1 - s2| < 2^15`. The driver bounds it (≤ 46340, so the square fits int32) before
  using the engine.
* ADD/SUB: 32-bit sums, the same int32 arithmetic as the reference.

## 7. Row sums (SUMRD) for the LayerNorm means

LayerNorm computes `MEAN` over the last axis twice: of the residual sum (`ADD`) and of the
squared differences (`SQUARED_DIFFERENCE`). Both are produced by an EWRUN just before the
`MEAN`, so the engine adds up each output row while it writes it:

* `(out_r, out_c)` count the position of the byte leaving the requantiser (outputs leave
  in element order). `rs_acc` accumulates the sign-extended int8 outputs of the row.
* With the row's last byte (`out_c == cols - 1`), `rs_acc + byte` is written into a
  1024 x 32-bit RAM (`u_rowsum`) at address `out_r`, and the accumulator restarts at 0.
* `SUMRD` (CUSTOM-0, funct3 = 3) returns row `rs1`: the RAM's read address is `rs1` itself,
  so the value is read at the end of the `NPU_start` cycle and returned with `NPU_done` two
  cycles after the start.

The `MEAN` kernel uses these sums only if its input was produced by the immediately
preceding operator in one elementwise job with the same address and shape (otherwise it
sums the rows on the CPU). The output of each row is then found in a table of
thresholds computed with TFLite's own formula (`project/mean_table.h`), so the
result is identical.

## 8. How it was verified

1. **Verilator** (`Platform/hw/sim/run_sim.sh`): random operators, layouts, shapes crossing
   the 2048-byte chunk boundary, random offsets/multipliers/shifts/clamps, random AXI stalls
   and latencies. The expected output comes from TFLite's formulas evaluated element by
   element (not from tables), so the table method is checked independently. Every byte
   outside the output is checked to be unchanged, and every row sum is read back with
   `SUMRD` and compared.
2. **Host build** (`Platform/sw/host`): the whole BERT model with the driver's bit-exact C++
   model of the engine, compared with the unmodified TFLite reference on the 5 public
   inputs and 100 random inputs.
3. **Board**: the golden tests of the platform.
