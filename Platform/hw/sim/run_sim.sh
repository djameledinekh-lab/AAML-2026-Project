#!/bin/bash
#==============================================================================#
# AAML 2026 Final Project - BERT-Medium NPU                                    #
# file   : hw/sim/run_sim.sh                                                   #
# Builds the Verilator model of hw/srcs/NPU.v (+ npu_*.v) with tb_npu.cpp and  #
# runs it. Usage (from anywhere, on Linux/WSL with Verilator >= 5):            #
#     Platform/hw/sim/run_sim.sh [number_of_random_tests]                     #
# Build products go to $OBJ (default: /tmp/npu_sim_obj), not into the repo.    #
#==============================================================================#
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$HERE/../srcs"
OBJ="${OBJ:-/tmp/npu_sim_obj}"
verilator --cc --exe --build -j 8 -O3 --x-assign fast --x-initial fast \
  -Wno-fatal -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC -Wno-UNUSEDSIGNAL -Wno-DECLFILENAME \
  --top-module NPU -Mdir "$OBJ" \
  "$SRC/NPU.v" "$SRC"/npu_*.v "$HERE/tb_npu.cpp" \
  -CFLAGS "-O2 -std=c++17" > "$OBJ.build.log" 2>&1 || { cat "$OBJ.build.log"; exit 1; }
grep -E "%Warning|%Error" "$OBJ.build.log" | head -40 || true
"$OBJ/VNPU" "${1:-60}"
