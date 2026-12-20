# Final Project: BERT-Medium Accelerator

Team 3, AAML 2026 (NYCU 535511). INT8 BERT-Medium (sequence length 125) on the
TinyRISC-V SoC (Arty A7-100T, 65 MHz) with a custom NPU.

## Summary

* **NPU GEMM engine** (`Platform/hw/srcs/NPU.v`): one instruction computes a
  complete quantized matrix product in DDR3 (bias, zero points and TFLite
  requantisation included). A 2 x 16 output-stationary array of 4-wide int8
  dot-product PEs (128 MAC/cycle), a double-buffered weight buffer overlapped
  with computation, and AXI4 burst reader/writer engines. Used by
  `FULLY_CONNECTED` and `BATCH_MATMUL`. (In BERT-Medium, the attention products
  P.V reduce to sums of rows of V and are computed on the CPU: see
  `docs/software-walkthrough.md`, section 4.)
* **NPU elementwise engine** (`Platform/hw/srcs/npu_ew.v`): int8
  `ADD`/`SUB`/`MUL`/`SQUARED_DIFFERENCE` with broadcasting, one element per
  cycle, bit-exact with TFLite, plus per-row sums of its output (used by the
  LayerNorm `MEAN`s).
* **Software** (`Platform/sw/project`, `Platform/sw/tflm_patches`): a static
  execution plan that skips work proven identical for any input (constant
  tensors, dead operators, row-identical and index-0-only tensors), fast exact
  CPU kernels for the remaining operators (softmax, mean, RSQRT table), and the
  NPU driver.
* Every output is **bit-exact** with the stock TFLite Micro kernels (5/5 golden
  tests on the board; 200/200 random inputs identical on the host check).

Board result (bitstream v3, 65 MHz, WNS +0.211 ns, the distributed
`project.mk`, no profiler): 5/5 golden tests PASS, 268,850,268 cycles for the
5 samples, that is 4.14 s at 65 MHz (about 53.8 M cycles or 0.83 s per
inference), 979x faster than the CPU-only template. Details (profile, utilisation, timing):
[`docs/RESULTS.md`](docs/RESULTS.md).

## Build and run

Unchanged from the template, with the `Platform/sw/project.mk` distributed for
the project (BERT-Medium model, 8,000,000-byte tensor arena):

```
cd Platform
make prog && make run
```

Optional checks (not needed for grading):

* `Platform/hw/sim/run_sim.sh`: Verilator testbench of the NPU (random GEMMs and
  elementwise jobs under random AXI timing, bit-exact against a C model).
* `make -C Platform/sw/host check`: the full model on the PC with a bit-exact C
  model of the NPU, compared with the stock kernels on the golden tests and on
  100 random inputs.

## Repository layout

```
Platform/hw/srcs/NPU.v, npu_*.v      NPU RTL (GEMM path + elementwise engine)
Platform/hw/sim/                     Verilator testbench (run_sim.sh)
Platform/sw/project/                 driver, static plan, fast kernels, profiler
Platform/sw/tflm_patches/            patched TFLM kernels (copied over TFLM at build)
Platform/sw/host/                    PC build of the model for bit-exact checks
Platform/sw/app/tflm_runner.cc       attaches the static plan; prints NPU stats
docs/                                design documents and measured results
presentation/                        slides (LaTeX source and PDF)
submission/                          the files uploaded to E3 (team_3.txt with the repository link, slides PDF)
```

## Documentation

All the documents below are also in one PDF:
[`docs/AAML2026_Team3_documentation.pdf`](docs/AAML2026_Team3_documentation.pdf)
(made from these files by `docs/build_pdf.py`).

| File | Content |
|---|---|
| [`docs/DESIGN.md`](docs/DESIGN.md) | Overview: profiling, strategy, hardware and software architecture, instruction set |
| [`docs/gemm-npu-walkthrough.md`](docs/gemm-npu-walkthrough.md) | GEMM path of the NPU, state machine by state machine |
| [`docs/ew-engine-walkthrough.md`](docs/ew-engine-walkthrough.md) | Elementwise engine and row sums |
| [`docs/software-walkthrough.md`](docs/software-walkthrough.md) | Static plan, kernels and driver |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Measured latency, profile, utilisation and timing |
| [`presentation/`](presentation/) | Final presentation slides (LaTeX source and PDF); the PDF is also in `submission/` |

## Additional Comment

* Original model and memory layout (no custom `.tflite`, no custom memory
  layout). Clock frequency unchanged: 65 MHz (`PLATFORM_CLOCK_HZ`).
* `project.mk` is unchanged and not committed.
* Hardware changes: `Platform/hw/srcs/NPU.v` and the new modules
  `npu_reader.v`, `npu_writer.v`, `npu_pe_array.v`, `npu_requant.v`,
  `npu_sdp_ram.v`, `npu_ew.v` in the same folder. The AXI interface is
  unchanged.
* Software changes: `Platform/sw/project/` (driver, plan, fast kernels),
  `Platform/sw/tflm_patches/` (`reference/batch_matmul.h`,
  `reference/fully_connected.h` and the kernel files of the operators listed
  in `docs/DESIGN.md`), and `Platform/sw/app/tflm_runner.cc` (attaches the
  static plan before `AllocateTensors()`, prints the NPU statistics under
  `OP_PROFILE`, and resets newlib's malloc top pad, which `crt0` leaves
  uninitialised in `.sbss`: without it, depending on what the previous
  program left in DDR3, `printf("%f")` can print the golden-test values as NUL
  bytes; see the comment there). The measured region (`mcycle` around
  `Invoke()`) is unchanged.
* Work that is skipped is skipped only when the output is provably identical
  for every input (static analysis of the graph and of the quantisation
  parameters; `Platform/sw/project/bert_plan.h` documents each rule).
* Work done in Prepare (inside `AllocateTensors()`, once, before the measured
  `Invoke()` calls), as the TAs asked to state:
  * constant detection for int8 `ADD`, `SUB`, `MUL` and `SQUARED_DIFFERENCE`
    with a constant operand: the operator's own integer arithmetic is
    evaluated on the 256 possible int8 values of the other input
    (`Platform/sw/project/kernel_hooks.cc`, called from the patched kernels'
    Prepare);
  * `SOFTMAX` whose input row is constant: the constant output row is
    computed once, with the stock arithmetic;
  * `RSQRT`: a 256-entry table of the kernel's own `RsqrtEvalQuantized()`
    (`tflm_patches/.../kernels/elementwise.cc`);
  * `MEAN` over the last axis: a table of 255 thresholds on the row sum,
    computed with the reference's own float formula, which Eval searches
    instead of computing in float (`Platform/sw/project/mean_table.h`,
    `tflm_patches/.../kernels/reduce.cc`).

  The graph passes of the plan (dead operators, row-identical and row-0-only
  tensors) run once, at the first `Eval`, inside the first measured
  inference. No weights are rearranged and the model file is the original
  one.
