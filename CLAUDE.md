# Project context (for team members and coding agents)

> Until the submission (24 Dec 2026, 10:00): the steps left are in `ONBOARDING.md`. Read it first.

AAML 2026 final project, Team 3: BERT-Medium INT8 accelerator on the TinyRISC-V
SoC (Arty A7-100T). Specification: course lab site, `project/final_project.md`.
Read `README.md`, then `docs/DESIGN.md`.

## Rules of the assignment (from the specification and the TA answers on Discord)

* Required: NPU acceleration of `BATCH_MATMUL` and `FULLY_CONNECTED`
  (`reference/batch_matmul.h`, `reference/fully_connected.h`, `NPU.v`). Other
  TFLM kernels may be patched; patched copies live in `Platform/sw/tflm_patches`.
* All golden tests must pass; latency is ranked; the clock must be a multiple of
  5 MHz; **post-route slack must be non-negative** (otherwise the score is 0).
* Do not change: the `mcycle` measurement, `build_SoC.tcl`, the AXI settings,
  the memory map, the `.xdc`. `make prog && make run` must keep working.
* Allowed (TA answers): skipping work whose result is identical for any input,
  CPU changes, fused kernels, offline graph transforms.
* Hidden tests: sequence length 125, contiguous attention mask.
* Submission: the last commit on **main** before 2026-12-24 10:00 counts; repo
  link and slides on E3 (one submission per team); the repository must be made
  public after 2026-12-24 10:00.

## Layout

```
Platform/hw/srcs/NPU.v, npu_*.v      NPU RTL (GEMM path + elementwise engine)
Platform/hw/sim/                     Verilator testbench (run_sim.sh)
Platform/sw/project/                 driver, static plan, fast kernels, profiler
Platform/sw/tflm_patches/            patched TFLM kernels (copied over TFLM at build)
Platform/sw/host/                    PC build of the model for bit-exact checks
Platform/sw/app/tflm_runner.cc       attaches the static plan; prints NPU stats
docs/                                design documents and measured results
presentation/                        slides, briefing and spoken text (LaTeX + PDF; presentation/README.md)
submission/                          the files uploaded to E3 (repo link, slides PDF)
```

## How to build and check

* Board: `cd Platform && make prog && make run` (Vivado 2024.1, RISC-V GCC;
  `Platform/sw/project.mk` = the file distributed for the project on Discord:
  BERT-Medium model, 8,000,000-byte arena; it is gitignored). A full bitstream takes
  about 25 min; check `build/reports/post_route_timing_summary.rpt` (WNS >= 0).
* RTL only: `Platform/hw/sim/run_sim.sh [n_random]` (Verilator >= 5).
* Software only: `make -C Platform/sw/host check OUT=<dir without spaces>`
  (5 public inputs + 100 random inputs must be bit-exact with the stock kernels).
* Per-operator profile on the board: add `APP_DEFINES += -DOP_PROFILE=1` to
  `Platform/sw/project.mk` (local only; the graded build has no profiler).

## Conventions

* Every change must be bit-exact with the stock TFLM kernels; verify with the
  host check before building a bitstream, then on the board.
* RTL: every FSM state, handshake and address computation is commented; any new
  instruction is documented in the header of `NPU.v` and in `docs/DESIGN.md`.
* A binary that uses an instruction must only run on a bitstream that has it
  (SUMRD, funct3 3, exists from the v3 bitstream on; see `docs/RESULTS.md`).
* Measured numbers go into `docs/RESULTS.md` with the bitstream/software version
  they belong to; nothing unmeasured is reported as measured.
* No small zero-initialised globals in our code. GCC puts objects of at most
  8 bytes in `.sbss`, and the platform's `crt0.s` zeroes only `.bss`
  (`__bss_start`..`__bss_end` in `runtime/linker.ld`), so a `.sbss` variable
  starts with whatever the previous program left in DDR3. Put such state in a
  larger struct (as `bert_plan.cc` and `fast_ops.cc` do). Check a build with
  `riscv64-unknown-elf-objdump -t build/sw/main.elf | grep sbss`: only the
  template's, TFLM's and newlib's variables may appear.
