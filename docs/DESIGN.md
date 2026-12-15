# Design overview

## 1. Profiling: where the time goes

The template runs BERT-Medium (INT8, 8 encoder layers, hidden size 512, 8 heads,
FFN 2048, sequence length 125) on the CPU with TFLite Micro. The per-operator
profiler (`OP_PROFILE`, `Platform/sw/project/op_profiler.*`) gives the cost of
each operator type. Two facts drive the design:

1. `FULLY_CONNECTED` and `BATCH_MATMUL` (the required operators) dominate the
   baseline. They are matrix products: a systolic-style array with on-chip
   buffers and burst DMA removes the CPU from them completely.
2. Once they run on the NPU, the **elementwise** operators of LayerNorm and of
   the residual connections (`ADD`, `SUB`, `MUL`, `SQUARED_DIFFERENCE`, about
   160 calls per inference, mostly on 125 x 512 tensors) become the largest cost: the reference
   kernels evaluate two or three fixed-point rescalings per element. They get
   their own NPU engine.

The remaining CPU operators (`SOFTMAX`, `MEAN`, `RSQRT`, `TRANSPOSE`,
`RESHAPE`) are made fast in software with exact table methods, and work whose
result is known before the input is seen is not done at all (static plan).
Measured profiles of each step are in [`RESULTS.md`](RESULTS.md).

## 2. Hardware

```
 CPU (RV32IM) --CUSTOM-0--> NPU.v
                             |-- config registers (cfg 0..24, SETREG)
                             |-- GEMM path:  fetch planner -> npu_reader -> buffer A / buffer B (2 halves)
                             |               compute sequencer -> npu_pe_array (2 x 16 x 4 MAC)
                             |               drain -> npu_requant -> packer -> npu_writer
                             |-- npu_ew.v:   tables -> element pipeline -> npu_requant -> packer
                             |               (shares npu_reader / npu_writer), row-sum RAM
                             '-- AXI4 master (32-bit) to DDR3
```

| funct3 | instruction | operation |
|---|---|---|
| 0 | (stock) | `rd = rs1 + rs2 + funct7` (platform test) |
| 3 | SUMRD | `rd` = sum of output row `rs1` of the last EWRUN |
| 4 | SETREG | `cfg[funct7] = rs1`, `cfg[funct7 + 1] = rs2` |
| 5 | RUN | quantized GEMM `C = requant(A x B^T + bias)`; `rd` = cycles |
| 6 | STAT | statistics counter `funct7` of the last RUN |
| 7 | EWRUN | elementwise `ADD`/`SUB`/`MUL`/`SQD` with broadcasting; `rd` = cycles |

* GEMM details: [`gemm-npu-walkthrough.md`](gemm-npu-walkthrough.md).
* Elementwise engine and row sums: [`ew-engine-walkthrough.md`](ew-engine-walkthrough.md).
* Coherence: the NPU reads and writes DDR3 directly. The driver writes the
  D-cache back (`fence.i`) before each RUN/EWRUN and invalidates the output's
  cache lines (`cbo.inval`) after it.

## 3. Software

| Part | Files | Role |
|---|---|---|
| Driver | `project/npu_driver.*` | Instruction encoding, parameter checks, cache maintenance; on the host build, a bit-exact C++ model of every instruction |
| GEMM kernels | `tflm_patches/.../reference/fully_connected.h`, `reference/batch_matmul.h` | int8 overloads that send the product to the NPU (required modifications) |
| Static plan | `project/bert_plan.*`, `project/kernel_hooks.*` | Constant tensors, dead operators, row-identical and index-0-only tensors |
| Fast kernels | `project/fast_ops.*`, `mean_table.h`, `softmax_uniform.h`, `masked_matmul.h`, `fast_requant.h` | Elementwise dispatch to the NPU, softmax, mean, attention product P.V, transposes and copies |
| Kernel patches | `tflm_patches/.../kernels/*.cc` | Call the plan and the fast kernels; fall back to the stock code otherwise |

Details: [`software-walkthrough.md`](software-walkthrough.md).

## 4. Correctness argument

Every kernel gives the same output bytes as the TFLite Micro reference kernel
it replaces; nothing is approximated. Three levels of checks:

1. Verilator: random GEMM and elementwise jobs under random AXI timing,
   compared byte for byte with C models that use TFLite's own requantisation.
2. Host: the whole model with the NPU model, compared with the stock kernels on
   the 5 public inputs and 200 random inputs (identical outputs, bit for bit).
   Each new CPU kernel is also compared alone with the reference.
3. Board: `make prog && make run`, 5/5 golden tests.
