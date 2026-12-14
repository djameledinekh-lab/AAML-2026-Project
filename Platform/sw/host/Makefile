#==============================================================================#
# AAML 2026 Final Project - host (x86 Linux/WSL) build of TFLM + BERT-Medium    #
# file : Platform/sw/host/Makefile                                              #
#------------------------------------------------------------------------------#
# Two builds of the same model on the PC, to check the software side of the    #
# accelerator without the board:                                               #
#   make -C Platform/sw/host ref   TFLM + the TA template's tflm_patches (from  #
#                                  the repository's first commit): reference    #
#   make -C Platform/sw/host npu   TFLM + our tflm_patches + project/*.cc       #
#                                  (the NPU replaced by its bit-exact C++ model,#
#                                  static plan and fast kernels included)       #
#   make -C Platform/sw/host check both, then the 5 public cases and 100 random #
#                                  inputs; the two builds must agree bit for    #
#                                  bit (diff of the hex-float outputs).         #
# Build products go to $(OUT) (default /tmp/aaml_host), never into the repo.    #
# Needs g++, python3 and git. Run from a path without spaces (e.g. WSL ~/...).  #
#==============================================================================#
HERE   := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
REPO   := $(abspath $(HERE)/../../..)
OUT    ?= /tmp/aaml_host
CXX    := g++
CXXFLAGS := -O2 -std=c++17 -fno-rtti -fno-exceptions -fpermissive -w -fno-pie
MODEL  := $(REPO)/Platform/sw/models/bert_medium_int8.tflite
EXCL   := test|_benchmark.cc|arc_mli|ethosu|/tools/|/examples/|fft2d|debug_log.cc|/testing/|test_helper|mock_micro|fake_micro|recording_micro|kernel_runner|all_ops_resolver|spectrogram
FIRST_COMMIT := $(shell git -C $(REPO) rev-list --max-parents=0 HEAD | tail -1)
PATCH_FILES  := $(shell find $(REPO)/Platform/sw/tflm_patches -type f)
PROJ         := $(REPO)/Platform/sw/project
DRIVER       := $(PROJ)/npu_driver.cc $(PROJ)/bert_plan.cc $(PROJ)/fast_ops.cc \
                $(PROJ)/kernel_hooks.cc
PROJ_HDRS    := $(wildcard $(PROJ)/*.h)

.PHONY: ref npu check mean_test softmax_test masked_test requant_test clean objs

ref: ; $(MAKE) -f $(HERE)/Makefile V=ref $(OUT)/ref/bert_host
npu: ; $(MAKE) -f $(HERE)/Makefile V=npu $(OUT)/npu/bert_host

# ---- sources of each variant ------------------------------------------------
# ref: tflite-micro + the template's tflm_patches as they were in git's first
#      commit (so it stays the reference after our patches are added).
# npu: tflite-micro + the working tree's tflm_patches; rebuilt when they change.
$(OUT)/ref/src.stamp:
	rm -rf $(OUT)/ref && mkdir -p $(OUT)/ref/src
	cp -r $(REPO)/tflite-micro/tensorflow $(REPO)/tflite-micro/third_party $(OUT)/ref/src/
	git -C $(REPO) archive $(FIRST_COMMIT) Platform/sw/tflm_patches | tar -x -C $(OUT)/ref/src --strip-components=3
	touch $@
$(OUT)/npu/src.stamp: $(PATCH_FILES) $(PROJ_HDRS)
	rm -rf $(OUT)/npu/src && mkdir -p $(OUT)/npu/src
	cp -r $(REPO)/tflite-micro/tensorflow $(REPO)/tflite-micro/third_party $(OUT)/npu/src/
	cp -r $(REPO)/Platform/sw/tflm_patches/. $(OUT)/npu/src/
	touch $@

# ---- objects of variant $(V) (a recursive make lists them after the copy) ---
ifneq ($(V),)
SRC  := $(OUT)/$(V)/src
INC  := -I$(SRC) -I$(SRC)/third_party/flatbuffers/include -I$(SRC)/third_party/gemmlowp \
        -I$(SRC)/third_party/ruy -I$(REPO)/Platform/sw/models -I$(REPO)/Platform/sw/app
ifeq ($(V),npu)
INC  += -I$(PROJ) -DAAML_NPU_HOST=1
EXTRA := $(DRIVER)
endif
OBJS = $(patsubst $(SRC)/%.cc,$(OUT)/$(V)/obj/%.o,$(shell find $(SRC)/tensorflow -name "*.cc" 2>/dev/null | grep -vE "$(EXCL)"))
$(OUT)/$(V)/obj/%.o: $(SRC)/%.cc $(OUT)/$(V)/src.stamp
	@mkdir -p $(dir $@)
	@$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@
objs: $(OBJS)
$(OUT)/$(V)/bert_host: $(OUT)/$(V)/src.stamp $(OUT)/model_data.o $(HERE)/host_main.cc $(EXTRA)
	$(MAKE) -f $(HERE)/Makefile V=$(V) -j16 objs
	$(CXX) $(CXXFLAGS) $(INC) $(HERE)/host_main.cc $(EXTRA) $(OUT)/model_data.o \
	  `find $(OUT)/$(V)/obj -name "*.o"` -no-pie -o $@
endif

# The model as a C array (same bytes and C linkage as the target build's
# model_data.c; bert_plan.cc refers to g_model).
$(OUT)/model_data.o: $(MODEL)
	mkdir -p $(OUT)
	python3 -c "import sys; d=open(sys.argv[1],'rb').read(); print('#include <stdint.h>\nextern \"C\" { extern const uint8_t g_model[]; extern const int g_model_len; }\nalignas(16) const uint8_t g_model[] = {'+','.join(str(b) for b in d)+'};\nconst int g_model_len='+str(len(d))+';')" $< > $(OUT)/model_data.cc
	$(CXX) -O0 -fno-pie -c $(OUT)/model_data.cc -o $@

# MEAN threshold table (project/mean_table.h) against the float formula, for
# every possible row sum.
mean_test: npu
	$(CXX) $(CXXFLAGS) -I$(OUT)/npu/src -I$(OUT)/npu/src/third_party/flatbuffers/include \
	  -I$(OUT)/npu/src/third_party/gemmlowp -I$(PROJ) $(HERE)/mean_table_test.cc \
	  $(OUT)/model_data.o `find $(OUT)/npu/obj -name "schema_utils.o"` -no-pie -o $(OUT)/mean_test
	$(OUT)/mean_test

# SOFTMAX with diff_min = 0 (project/softmax_uniform.h) against the reference.
softmax_test: npu
	$(CXX) $(CXXFLAGS) -I$(OUT)/npu/src -I$(OUT)/npu/src/third_party/gemmlowp \
	  -I$(OUT)/npu/src/third_party/ruy -I$(PROJ) $(HERE)/softmax_uniform_test.cc \
	  `find $(OUT)/npu/obj -path "*kernels/internal/common.o"` -no-pie -o $(OUT)/softmax_test
	$(OUT)/softmax_test

# P.V with a two-valued P (project/masked_matmul.h) against the reference.
masked_test: npu
	$(CXX) $(CXXFLAGS) -I$(OUT)/npu/src -I$(OUT)/npu/src/third_party/gemmlowp \
	  -I$(OUT)/npu/src/third_party/ruy -I$(PROJ) $(HERE)/masked_matmul_test.cc \
	  `find $(OUT)/npu/obj -path "*kernels/internal/common.o"` -no-pie -o $(OUT)/masked_test
	$(OUT)/masked_test

# Output stage of P.V (project/fast_requant.h) against the reference.
requant_test: npu
	$(CXX) $(CXXFLAGS) -I$(OUT)/npu/src -I$(OUT)/npu/src/third_party/gemmlowp \
	  -I$(OUT)/npu/src/third_party/ruy -I$(PROJ) $(HERE)/requant_test.cc \
	  `find $(OUT)/npu/obj -path "*kernels/internal/common.o"` -no-pie -o $(OUT)/requant_test
	$(OUT)/requant_test

check: ref npu
	$(OUT)/ref/bert_host
	$(OUT)/npu/bert_host
	$(OUT)/ref/bert_host rand 100 7 > $(OUT)/ref_rand.txt
	$(OUT)/npu/bert_host rand 100 7 > $(OUT)/npu_rand.txt
	diff $(OUT)/ref_rand.txt $(OUT)/npu_rand.txt && echo "BIT-EXACT: 100/100 random inputs identical"

clean:
	rm -rf $(OUT)
