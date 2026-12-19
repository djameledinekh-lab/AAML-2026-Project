# Software walkthrough

All files are under `Platform/sw/`. Every kernel gives the same output bytes as
the TFLite Micro reference; where a fast path does not apply, the stock code
runs.

## 1. NPU driver (`project/npu_driver.h/.cc`)

* `NPU_SET(reg, a, b)` issues SETREG (two configuration registers per
  instruction). `cfu_raw_op_hw(funct3, funct7, rs1, rs2)` issues the CUSTOM-0
  instruction; funct3/funct7 must be literal constants.
* `NpuGemm` / `NpuGemmAny`: checks the contract (alignment, K multiple of 4,
  K <= 2048, buffer sizes), chooses MBLK (rows of A per block) so that a block fits
  in the 128 KiB buffer A, writes the D-cache back, issues RUN, then invalidates
  the cache lines of C. Operands that break the alignment contract (e.g. the
  attention products with K = 125) are staged through aligned scratch buffers,
  K padded to a multiple of 4 with values that add nothing. (The hardware also
  supports keeping A in its buffer across RUNs, FLAGS bit 1; the driver does
  not use it.)
* `NpuEw`: the same for EWRUN (`NpuEwFits` checks the engine's limits: vector
  sizes, offsets, shifts, the SQUARED_DIFFERENCE magnitude bound).
* `NpuEwRowSum(r)`: SUMRD.
* Host build (`AAML_NPU_HOST`): the same functions run a C++ model of each
  instruction, so the whole model can be checked on the PC.

## 2. GEMM operators (required modifications)

* `reference/fully_connected.h`: an int8 x int8 overload of
  `reference_ops::FullyConnected` maps the operator to one RUN
  (A = input, B = weights, bias, `a_off = -input_zp`, output requantisation and
  activation clamp from the op parameters).
* `reference/batch_matmul.h`: the int8 `BatchMatMul` issues one RUN per batch
  (head). TFLM's kernel transposes the right operand first when needed
  (`kernels/batch_matmul.cc`); that transpose also runs on the NPU
  (`fast_ops::TransposeLast2Int8`: a GEMM against an identity matrix, which with
  zero offsets and multiplier 2^30 / shift 1 is an exact copy).

## 3. Static execution plan (`project/bert_plan.*`, `project/kernel_hooks.*`)

Rules (each one exact for every input; full description in `bert_plan.h`):

1. **Constant tensors** (Prepare time). An int8 ADD/SUB/MUL with a constant
   scalar operand is evaluated with the kernel's own arithmetic on all 256 int8
   inputs; if all results are equal, the output is constant. In BERT-Medium the
   attention-score scaling of layers 0, 2, 3, 5, 6, 7 and the attention-mask path
   round to a single value, so the softmax input of those layers is constant and
   its output is computed once.
2. **Dead operators** (graph pass at the first Eval): backward liveness from the
   model outputs; an operator with constant outputs does not read its inputs.
   Q/K projections and Q.K^T of those six layers are never executed.
3. **Row-identical tensors**: P.V with a constant P gives identical rows; the
   property is followed through TRANSPOSE/RESHAPE; the next FULLY_CONNECTED
   computes one row.
4. **Index-0-only tensors**: if every reader of a tensor reads only index 0 of
   one axis, the producer computes only that slice. This covers the copies of
   the identical rows in rule 3, and the last encoder layer after its attention:
   only token 0 ([CLS]) reaches the classifier (`STRIDED_SLICE`), so its output
   projection, residual ADDs, LayerNorms and FFN compute 1 row instead of 125.

The plan is attached by `tflm_runner.cc` before `AllocateTensors()` (or, if an
application does not do it, by the first plan call, from the built-in model).

## 4. Fast kernels (`project/fast_ops.*`)

* **Binary elementwise** (`BinaryInt8`): large tensors in one of the engine's
  layouts (same shape, row vector, column vector, scalar) go to the NPU
  (EWRUN); small ones use 256-entry tables on the CPU (the per-input rescaling
  depends on one int8 value only).
* **SOFTMAX**: `exp` of the 256 possible differences `x - max` is tabulated
  once per call; the final rescaling uses an exact 64-bit form of the reference's
  fixed-point multiply.
  All 8 SOFTMAX of the model have `diff_min = 0` and take a shorter path: the
  reference then ignores every element below the row maximum (output -128), and
  the elements equal to it all get the same value, which depends on their number
  only. Constant rows are found 4 bytes at a time and filled at once
  (`project/softmax_uniform.h`). `make -C Platform/sw/host softmax_test`
  compares it with the reference. In the six constant-attention layers the
  output is not even written: the only reader, BATCH_MATMUL, uses the recorded
  constant (`bert_plan.h`, 5.).
* **BATCH_MATMUL P.V** (attention times values): after such a SOFTMAX, each row
  of P holds only its zero point and one other value p, so an output row is p
  times the sum of the selected rows of V. The sum starts from zero or from the
  sum of all rows, whichever reads fewer rows of V; equal constant rows of P are
  copied (`project/masked_matmul.h`, host target `masked_test`). The output
  stage is the reference's double rounding in fewer operations
  (`project/fast_requant.h`, host target `requant_test`).
* **MEAN** over the last axis: row sums from the NPU (SUMRD) when the input was
  produced by the previous elementwise job, otherwise word-parallel (SWAR) sums
  on the CPU; then the output of each row. The reference rescales the sum in
  float, which this CPU (no FPU) emulates in software. The output is a
  non-decreasing function of the integer row sum, so Prepare computes, with the
  reference's own float formula, the smallest sum that reaches each of the 255
  output levels above -128; Eval is a binary search in that table (8 steps, no
  float, `project/mean_table.h`). `make -C Platform/sw/host mean_test` compares
  it with the float formula for every possible sum of the 34 MEANs.
* **RSQRT** (`kernels/elementwise.cc`): a 256-entry table built at Prepare time
  with TFLM's own function.
* **TRANSPOSE / RESHAPE**: large copies run on the NPU (GEMM against an identity
  matrix, or EWRUN multiplying by the scalar 1), small ones use `memcpy` of rows.

## 5. Host check (`host/`)

`make -C Platform/sw/host check` builds the model twice on the PC: with the
template's kernels (reference) and with all our patches plus the NPU model. It
runs the 5 public inputs and 100 random inputs through both and requires
identical outputs, bit for bit.

The targets `mean_test`, `softmax_test`, `masked_test` and `requant_test` compare
one kernel at a time with the reference. If the path of the repository contains
spaces, add `OUT=<directory without spaces>`.

## 6. Notes for changing the software

* Run the host check first, then the board. A binary that uses an instruction
  needs a bitstream that has it: SUMRD (funct3 3) exists from the v3 bitstream on
  ([`RESULTS.md`](RESULTS.md)).
* Per-operator profile on the board: add `APP_DEFINES += -DOP_PROFILE=1` to
  `Platform/sw/project.mk` (local file, not committed). The graded build has no
  profiler.
* No small zero-initialised globals. GCC puts objects of at most 8 bytes in
  `.sbss`, and the platform's `crt0.s` zeroes only `.bss` (`__bss_start` to
  `__bss_end` in `runtime/linker.ld`), so such a variable starts with whatever
  the previous program left in DDR3. Our state is kept in larger structs
  (`bert_plan.cc`, `fast_ops.cc`). Check a build with
  `riscv64-unknown-elf-objdump -t build/sw/main.elf | grep sbss`: only the
  variables of the template, TFLM and newlib may appear. One of newlib's,
  `__malloc_top_pad` (the padding `malloc` adds to each request for heap
  space, normally 0), held 0x0740c1ea on the board on 18 Dec, more than the
  64 MB heap: every `malloc` failed, and `printf("%f")` printed the
  golden-test values as NUL bytes (the verdicts and cycles were right).
  `tflm_runner.cc` therefore calls `mallopt(M_TOP_PAD, 0)` before the tests.
