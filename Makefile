# SPDX-License-Identifier: AGPL-3.0-or-later
# Anemone: build and checks. Everything is built and run on the server, never on a development laptop.
#
#   make debug      -O1, address and undefined-behaviour sanitizers, every hook
#   make thread     the same code under the thread sanitizer, every hook
#   make profile    the flags of release, with the timing hooks (timers, counters, their report) left in
#   make release    optimised and hardened, every hook compiled out: what ships
#   make check      lint + header_check + analysis + tests + self_test; each target below says what it proves
#   make card_tests the tests that need the cards (each <name>_card_test.c below tests/): run from a batch, with
#                   nothing else on them
#   make clean

SHELL := /bin/sh
.DELETE_ON_ERROR:

# CC, HOST_ARCHITECTURE and CUDA_DIRECTORY: make's command line, else the environment, else these; one given empty is
# not given. (make has a CC of its own, cc, which ?= would keep.) A changed value builds the host's objects again
# (HOST_STAMP); the kernels of another CUDA toolkit need a make clean.
override CC := $(or $(if $(filter default,$(origin CC)),,$(strip $(CC))),gcc)
override CUDA_DIRECTORY := $(or $(strip $(CUDA_DIRECTORY)),/usr/local/cuda)
ifneq ($(words $(CUDA_DIRECTORY)),1)
$(error CUDA_DIRECTORY=$(CUDA_DIRECTORY): make reads no path with a space; give a link without one)
endif
NVCC := $(CUDA_DIRECTORY)/bin/nvcc
COMPUTE_SANITIZER := $(CUDA_DIRECTORY)/bin/compute-sanitizer
CUOBJDUMP := $(CUDA_DIRECTORY)/bin/cuobjdump
CPPCHECK := cppcheck
CLANG_TIDY := clang-tidy
STRIP := strip

# ---- What is built ---------------------------------------------------------------------------------------------
# Found, never listed: a file in these directories is compiled, analysed and tested, and layout_lint.py refuses an
# engine or test file anywhere else. Engine files lie in the module folders below source/, each with a module.mk
# that says what the layout cannot (the modules its files may include; its kernels' build classes, required traps
# and checked instances); generated/ holds the pinned generated tables, included where they are used. A basename
# is the tree's once, and every list is in the order of the names (by_name; a renamed source, kernel or test file
# sorts by the name it had, tools/build/link_order.mk), so that the link, the kernel table and what a file's
# name names (a kernel module, a test program) depend on neither its folder nor a rename. source/main.c is the
# program, $(BUILD)/<build>/anemone; every other .c below source/ is linked into it and into every test program.
# A <name>_test.c below tests/ holds a main and becomes the test program <name>_test; any other .c below tests/ is
# linked into every test program, but below tests/tools/convert/: the converters' tests, which alone link those and the
# converters' C files (Encoder libraries). A test named <name>_card_test needs the cards: `make tests` builds it and
# `make card_tests` runs it. tests/check_cases/ holds the checks' own cases, which these lists leave out.
BUILD ?= build
CASES := tests/check_cases
ENCODER_TESTS := tests/tools/convert
find_files = $(sort $(foreach entry,$(wildcard $(1)/*),$(call find_files,$(entry),$(2)) $(filter $(2),$(entry))))
include tools/build/link_order.mk
# a file's key: the basename it had before a rename (tools/build/link_order.mk), else its own, then '!', which sorts
# before every character of a name, and its path
link_key = $(or $(LINK_NAME_$(notdir $(1))),$(notdir $(1)))!$(1)
by_name = $(foreach key,$(sort $(foreach path,$(1),$(call link_key,$(path)))),$(lastword $(subst !, ,$(key))))
# What each module.mk adds to (see Kernels).
NATIVE_KERNEL_SOURCES :=
SM_80_ONLY_KERNEL_SOURCES :=
NATIVE_ONLY_KERNEL_SOURCES :=
REGISTER_CHECKED_INSTANCES :=
WIDE_SLICE_INSTANCES :=
# The build's models: MODELS, by default every model folder below source/models (a module.mk beside it) in their names'
# order, the first the default model; `make MODELS=` builds none (make no_models builds and tests that in a folder of
# its own). A model folder not in MODELS, and its
# tests, are neither compiled, linked nor tested: in_build leaves them out of every list, its module.mk included.
MODEL_FOLDERS := $(sort $(patsubst %/module.mk,%,$(wildcard source/models/*/module.mk)))
MODELS ?= $(notdir $(MODEL_FOLDERS))
OTHER_MODELS := $(filter-out $(addprefix source/models/,$(MODELS)),$(MODEL_FOLDERS))
in_build = $(filter-out $(foreach model,$(OTHER_MODELS),$(model)/% $(patsubst source/%,tests/%,$(model))/%),$(1))
# A model folder outside source/models (make second_model's stub, below tests/check_cases/): MODEL_DIRECTORY_<model>,
# read only when MODELS names the model; its module.mk, headers and sources join the build's as a model folder's do.
MODEL_DIRECTORIES := $(foreach model,$(MODELS),$(MODEL_DIRECTORY_$(model)))
# Its tests, outside tests/models: MODEL_TEST_DIRECTORY_<model>, read only when MODELS names the model; each
# <name>_test.c there a test program, as below tests/.
MODEL_TEST_DIRECTORIES := $(foreach model,$(MODELS),$(MODEL_TEST_DIRECTORY_$(model)))
model_directory_files = $(foreach folder,$(MODEL_DIRECTORIES),$(call find_files,$(folder),$(1)))
include $(call in_build,$(call find_files,source,%/module.mk)) $(addsuffix /module.mk,$(MODEL_DIRECTORIES))
HEADERS := $(call by_name,$(call in_build,$(call find_files,source,%.h) \
    $(filter-out $(CASES)/%,$(call find_files,tests,%.h))) $(call model_directory_files,%.h))
PROGRAM_SOURCE := source/main.c
HOST_SOURCES := $(call by_name,$(filter-out $(PROGRAM_SOURCE),$(call in_build,$(call find_files,source,%.c))) \
    $(call model_directory_files,%.c))
MODEL_QUALITY_CASES := $(foreach model,$(MODELS),$(MODEL_QUALITY_CASES_$(model)))
TEST_PROGRAM_SOURCES := $(call by_name,$(call in_build,$(filter-out $(CASES)/%,$(call find_files,tests,%_test.c))) \
    $(foreach folder,$(MODEL_TEST_DIRECTORIES),$(call find_files,$(folder),%_test.c)))
TEST_SUPPORT_SOURCES := $(call by_name,$(call in_build,$(filter-out $(TEST_PROGRAM_SOURCES) $(CASES)/% \
    $(MODEL_QUALITY_CASES) $(ENCODER_TESTS)/%,\
    $(call find_files,tests,%.c))))
KERNEL_SOURCES := $(call by_name,$(call in_build,$(call find_files,source,%.cu)))
# The converters' code (tools/convert/, `make encoders`): its headers, C files (the CPU references) and CUDA files,
# checked as the engine's: lint takes the three, header_check the headers, analysis the C files and headers (as the
# engine's own kernel files, the CUDA ones are not analysed). Their tests: those below ENCODER_TESTS, with the
# folder's other .c files.
ENCODER_HEADERS := $(sort $(wildcard tools/convert/*.h))
ENCODER_C_SOURCES := $(sort $(wildcard tools/convert/*.c))
ENCODER_CODE_FILES := $(ENCODER_HEADERS) $(ENCODER_C_SOURCES) $(sort $(wildcard tools/convert/*.cu))
ENCODER_TEST_SOURCES := $(filter $(ENCODER_TESTS)/%,$(TEST_PROGRAM_SOURCES))
ENCODER_TEST_SUPPORT_SOURCES := $(filter-out $(ENCODER_TEST_SOURCES),$(call find_files,$(ENCODER_TESTS),%.c))
# The models of MODELS as one C list (tools/build/write_model_list.sh: <prefix>_model_entry each, in MODELS' order),
# and their PROMPT_FORMATS and PRETOKENIZERS as two more, linked into every program as the kernel table is:
# models/model_registry.h, models/model_prompt.h and engine/input/tokenizer/tokenizer.h read them. One file for the
# four builds.
MODEL_LIST := $(BUILD)/model_list.c
# The list's stamp: MODELS and their folders as this build folder last listed them. Its rule runs at every make and
# writes the stamp only when they changed, so that a build of other MODELS in the same folder writes the list again
# and every program links the models it names (`make MODELS=` then `make`, and the reverse; make no_models keeps a
# folder of its own).
MODELS_STAMP := $(BUILD)/models.stamp
MODELS_STAMPED := $(strip $(MODELS) $(MODEL_DIRECTORIES))
quoted = '$(subst ','\'',$(1))'
# The host objects' stamp, by the same rule: the compiler, what it says of the processor it builds for (its version and
# every instruction set, so that HOST_ARCHITECTURE=native is another build on another machine) and the test defines.
HOST_STAMP := $(BUILD)/host.stamp
# The kernel modules as one C table (tools/build/embed_kernel_images.c): the release set for profile and release, the
# checked set for debug and thread (see Kernels). anemone carries the table itself. The test programs load it from one
# shared library a set, beside them or in the set's folder: the table is over 100 MB, and there are hundreds of tests.
TEST_KERNEL_IMAGES := libkernel_images.so
KERNEL_SET_debug := kernels_checked
KERNEL_SET_thread := kernels_checked
KERNEL_SET_profile := kernels
KERNEL_SET_release := kernels
CANARY_SOURCE := $(CASES)/sanitizers/sanitizer_canary.c
ifeq ($(and $(HEADERS),$(HOST_SOURCES),$(TEST_PROGRAM_SOURCES)),)
$(error no header, source or test program found: make runs in the engine directory)
endif

# ---- Flags -----------------------------------------------------------------------------------------------------
# The host this build is tuned for; override with the command line or the environment, e.g. HOST_ARCHITECTURE=x86-64-v3
# on a host without AVX-512 (source/main.c refuses to start on a processor without the build's instruction sets).
override HOST_ARCHITECTURE := $(or $(strip $(HOST_ARCHITECTURE)),znver4)
WARNINGS := -Wall -Wextra -Wpedantic -Wconversion -Wdouble-promotion -Wshadow -Wstrict-prototypes \
            -Wmissing-prototypes -Wpointer-arith -Wcast-qual -Wcast-align=strict -Wwrite-strings -Wformat=2 \
            -Wformat-signedness -Wswitch-enum -Wvla -Walloca -Wnull-dereference -Wundef -Werror
# Linux is the only platform: direct reads and what the kernel tells about a drive are behind this level.
SYSTEM_LEVEL := -D_GNU_SOURCE
# The include roots: an engine header is spelled from source/ (engine/runtime/step/step.h), a generated table from
# generated/, and in a test's object a test header from tests/ (support/step_fixture.h) or a converter's from
# tools/convert/ (fitq_trellis.h); a header beside its includer is spelled bare. -isystem: the CUDA driver interface, a
# C header that only backend_cuda.c includes.
INCLUDE_FLAGS := -iquote source -iquote generated -isystem $(CUDA_DIRECTORY)/include
TEST_INCLUDE_FLAGS := -iquote tests -iquote tools/convert
# -ffp-contract=off: a result never depends on what the compiler chose to fuse. A fused multiply-add is written
# fma() where it is wanted.
# TEST_DEFINES (empty): a test build's defines from make's command line, e.g.
# TEST_DEFINES=-DDS41F_SAME_WIDTH_GROUPS=1 (ds41f_tp_stage.h).
TEST_DEFINES :=
COMMON_FLAGS := -std=c11 $(SYSTEM_LEVEL) $(INCLUDE_FLAGS) -march=$(HOST_ARCHITECTURE) -ffp-contract=off -pthread \
                $(WARNINGS) $(TEST_DEFINES)
DEPENDENCY_FLAGS := -MMD -MP
# The compile-time firewall: a model's numbers header refuses a unit without the model's unit
# macro (its module.mk's MODEL_UNIT_DEFINE_<model>), which only the model's own objects and kernel modules define,
# and its module.mk's MODEL_UNIT_GUESTS_<model> (the generic units and headers that still reach them). UNIT_FLAGS is
# the object and kernel recipes', recursively expanded: the pattern-specific rules of the firewall section set it.
UNIT_FLAGS =
MODEL_UNIT_DEFINES := $(foreach model,$(MODELS),$(if $(MODEL_UNIT_DEFINE_$(model)),-D$(MODEL_UNIT_DEFINE_$(model))))
# The CUDA driver library: part of the driver, not of the toolkit.
LIBRARIES := -lcuda -lm

# The two hook switches of hooks.h. Checking hooks: assertions, fault points, and the information,
# debug and trace logs. Timing hooks: timers, counters and their report. Either switch enables logging;
# both zero compile out error/warning logs too. thread has the switches of debug, so
# debug, profile and release are every combination a build uses.
HOOKS_debug := -DCHECKING_HOOKS_ENABLED=1 -DTIMING_HOOKS_ENABLED=1
HOOKS_thread := $(HOOKS_debug)
HOOKS_profile := -DCHECKING_HOOKS_ENABLED=0 -DTIMING_HOOKS_ENABLED=1
HOOKS_release := -DCHECKING_HOOKS_ENABLED=0 -DTIMING_HOOKS_ENABLED=0
SWITCH_COMBINATIONS := debug profile release

# Sanitizer builds. gcc's "undefined" leaves out float-cast-overflow and bounds-strict; a numeric engine wants both.
SANITIZED := -O1 -g -fno-omit-frame-pointer -U_FORTIFY_SOURCE -fno-sanitize-recover=all
UNDEFINED_BEHAVIOUR := undefined,float-cast-overflow,bounds-strict
# Optimised builds: one flag set, so that profile times what release ships. The hardening is stated here, not
# inherited from however the compiler was configured.
HARDENING := -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=3 -fstack-protector-strong -fstack-clash-protection \
             -fcf-protection=full -fPIE
HARDENED_LINK := -pie -Wl,-z,relro,-z,now,-z,noexecstack
# -fno-tree-vectorize: gcc 15.2's vectorizer (-O3 -flto -march=znver4) miscompiled host loops of the program builder
# on 25 October 2026: a release build dropped QUERY_NORMED's chunk offset in rows_select (every slab of a full program
# read slab 0's normed queries; seen under gdb), where -O1, the profile build and this flag computed it right
# (the 0.2 plan of 25-26 Oct 2026, section 9). The host code is control, not arithmetic: no loop of it needs the vectorizer, and a
# silent wrong answer costs more than any of them saves. The kernels are nvcc's.
OPTIMISED := -O3 -fno-tree-vectorize -flto=auto -fno-plt -DNDEBUG $(HARDENING)

COMPILE_debug := $(SANITIZED) -fsanitize=address,$(UNDEFINED_BEHAVIOUR) $(HOOKS_debug)
COMPILE_thread := $(SANITIZED) -fsanitize=thread,$(UNDEFINED_BEHAVIOUR) $(HOOKS_thread)
COMPILE_profile := $(OPTIMISED) -g -fno-omit-frame-pointer $(HOOKS_profile)
COMPILE_release := $(OPTIMISED) $(HOOKS_release)
LINK_debug :=
LINK_thread :=
LINK_profile := $(HARDENED_LINK)
LINK_release := $(HARDENED_LINK)

# Whether a sanitizer report stops the program is decided here, for every recipe: neither the environment nor the
# command line of make can switch a report off.
ADDRESS_SANITIZER_OPTIONS := abort_on_error=1:detect_leaks=1:strict_string_checks=1:detect_stack_use_after_return=1
override export ASAN_OPTIONS := $(ADDRESS_SANITIZER_OPTIONS)
override export UBSAN_OPTIONS := halt_on_error=1:print_stacktrace=1
override export TSAN_OPTIONS := halt_on_error=1:second_deadlock_stack=1

# ---- The four builds -------------------------------------------------------------------------------------------
BUILD_TYPES := debug thread profile release
.PHONY: all $(BUILD_TYPES) kernels lint header_check analysis tests card_tests self_test check clean
all: release

# CLI help/axis tables are pinned source/cli_*_data.h; no generators are needed.

# An object depends on its source, on every header it included (the .d file the compiler writes beside it) and on
# this Makefile: a changed flag rebuilds everything, and no check passes on objects of the flags before.
define BUILD_RULES
ENGINE_OBJECTS_$(1) := $$(patsubst %.c,$(BUILD)/$(1)/%.o,$$(HOST_SOURCES) $(BUILD)/$$(KERNEL_SET_$(1))/kernel_images.c \
    $(MODEL_LIST))
TEST_SUPPORT_OBJECTS_$(1) := $$(patsubst %.c,$(BUILD)/$(1)/%.o,$$(TEST_SUPPORT_SOURCES))
TEST_PROGRAMS_$(1) := $$(foreach test,$$(TEST_PROGRAM_SOURCES),$(BUILD)/$(1)/$$(basename $$(notdir $$(test))))
PROGRAM_$(1) := $(BUILD)/$(1)/anemone
$(1): $$(TEST_PROGRAMS_$(1)) $$(PROGRAM_$(1))
$(BUILD)/$(1)/source/engine/cli/cli_axes.o: generated/engine/cli/cli_axes.inc
$(BUILD)/$(1)/%.o: %.c Makefile $(HOST_STAMP)
	@mkdir -p $$(dir $$@)
	$$(CC) $$(COMMON_FLAGS) $$(COMPILE_$(1)) $$(UNIT_FLAGS) $$(DEPENDENCY_FLAGS) -c $$< -o $$@
$(BUILD)/$(1)/tests/%.o: tests/%.c Makefile $(HOST_STAMP)
	@mkdir -p $$(dir $$@)
	$$(CC) $$(COMMON_FLAGS) $$(TEST_INCLUDE_FLAGS) $$(COMPILE_$(1)) $$(UNIT_FLAGS) $$(DEPENDENCY_FLAGS) -c $$< -o $$@
$$(PROGRAM_$(1)): $(BUILD)/$(1)/$$(PROGRAM_SOURCE:.c=.o) $$(ENGINE_OBJECTS_$(1)) Makefile
	$$(CC) $$(COMMON_FLAGS) $$(COMPILE_$(1)) $$(LINK_$(1)) $$(filter %.o,$$^) $$(LIBRARIES) -o $$@
$(BUILD)/$(1)/check_cases/sanitizer_canary: $(BUILD)/$(1)/$$(CANARY_SOURCE:.c=.o) Makefile
	@mkdir -p $$(dir $$@)
	$$(CC) $$(COMMON_FLAGS) $$(COMPILE_$(1)) $$(LINK_$(1)) $$< -o $$@
endef
$(foreach build_type,$(BUILD_TYPES),$(eval $(call BUILD_RULES,$(build_type))))
# A test program is named by its file's name: $(BUILD)/<build>/<name>_test, wherever below tests/ it lies.
define TEST_PROGRAM_RULE
$(BUILD)/$(1)/$(basename $(notdir $(2))): $(BUILD)/$(1)/$(2:.c=.o) \
    $$(filter-out %/kernel_images.o,$$(ENGINE_OBJECTS_$(1))) $$(TEST_SUPPORT_OBJECTS_$(1)) \
    $(BUILD)/$(1)/$(BUILD)/$$(KERNEL_SET_$(1))/kernel_images_asked.o \
    $(BUILD)/$$(KERNEL_SET_$(1))/$$(TEST_KERNEL_IMAGES) Makefile
	$$(CC) $$(COMMON_FLAGS) $$(COMPILE_$(1)) $$(LINK_$(1)) $$(filter %.o %.so,$$^) $$(LIBRARIES) \
	    -Wl,-rpath,'$$$$ORIGIN:$$$$ORIGIN/../$$(KERNEL_SET_$(1))' -o $$@
endef
$(foreach build_type,$(BUILD_TYPES),$(foreach test,$(TEST_PROGRAM_SOURCES),\
    $(eval $(call TEST_PROGRAM_RULE,$(build_type),$(test)))))
# A converter's test links its folder's other .c files and the converters' C files as well.
$(foreach build_type,$(BUILD_TYPES),$(foreach test,$(ENCODER_TEST_SOURCES),\
    $(eval $(BUILD)/$(build_type)/$(basename $(notdir $(test))): \
        $(patsubst %.c,$(BUILD)/$(build_type)/%.o,$(ENCODER_TEST_SUPPORT_SOURCES) $(ENCODER_C_SOURCES)))))
TEST_PROGRAMS := $(foreach build_type,$(BUILD_TYPES),$(TEST_PROGRAMS_$(build_type)))
-include $(foreach build_type,$(BUILD_TYPES),$(patsubst %.c,$(BUILD)/$(build_type)/%.d,\
    $(HOST_SOURCES) $(PROGRAM_SOURCE) $(BUILD)/$(KERNEL_SET_$(build_type))/kernel_images.c $(MODEL_LIST) \
    $(TEST_PROGRAM_SOURCES) \
    $(TEST_SUPPORT_SOURCES) $(ENCODER_TEST_SUPPORT_SOURCES) $(ENCODER_C_SOURCES) $(CANARY_SOURCE)))

# ---- Kernels ---------------------------------------------------------------------------------------------------
# Device code only. Each .cu below source/ becomes one module per architecture, named by its file's name
# (build/<set>/<architecture>/<name>.cubin, found through vpath), which the backend loads when it opens a card.
# --fmad=false: as on the host, nothing is fused unless the source says so. Two sets: build/kernels/ with the
# device checks compiled out (CHECKING_HOOKS_ENABLED=0), for profile and release, and build/kernels_checked/
# with them, for debug and thread. Each set is written into one C table of the same name, so that a program carries
# its kernels and reads none from a path. Beside every module lies the assembler's report (.report); a spill, any
# use of local memory, or an instance of a product kernel whose registers do not fit its block fails the build.
KERNEL_ARCHITECTURES := sm_80 sm_120a
KERNEL_SETS := kernels kernels_checked
KERNEL_HOOKS_kernels := -DCHECKING_HOOKS_ENABLED=0 -DNDEBUG
KERNEL_HOOKS_kernels_checked := -DCHECKING_HOOKS_ENABLED=1
vpath %.cu $(sort $(dir $(KERNEL_SOURCES)))
NVCC_FLAGS := -O3 -std=c++17 -Isource -Igenerated --fmad=false -Werror all-warnings \
              -Xcompiler -Wall,-Wextra,-Wconversion,-Wshadow,-Werror \
              -Xptxas -v,--warn-on-spills,--warn-on-local-memory-usage,--warning-as-error
# The build classes of the kernel files, which each module.mk gives its own:
# - NATIVE_KERNEL_SOURCES: the PRO's own arithmetic (class 120 native, backend_seam.h; commands.c's default): the
#   kernel files whose sums emulate class 80 on class 120 are built a second time for sm_120a with
#   LINEAR_CLASS_FORMS, as <file>_native, the module a card of that class takes (linear.c, ds41f_attention_core.c,
#   exl3.c). The plain sm_120a builds stay class 120's emulation (--pro_emulation=1), the sm_80 builds class 80's own.
# - SM_80_ONLY_KERNEL_SOURCES: the trunk and expert ordered/relaxed modules use class 80's operands and are never
#   selected on the PRO. The EXL3 tensor-parallel products (kernel_exl3_product) serve only the CMP ranks of
#   TP4_EXL3: a PRO in a tensor-parallel stage would need them converted to kernel_exl3_mma.cuh as kernel_exl3.cu is.
# - NATIVE_ONLY_KERNEL_SOURCES: kernel_exl3_wide's products do not fit class 120's emulation of class 80 without
#   local memory: class 120 takes them in its own arithmetic only (*_native), and its emulation kernel_exl3's
#   retained products, the same words (exl3.c).
KERNEL_SOURCES_OF = $(if $(filter sm_80,$(1)),$(KERNEL_SOURCES),\
    $(filter-out $(SM_80_ONLY_KERNEL_SOURCES) $(NATIVE_ONLY_KERNEL_SOURCES),$(KERNEL_SOURCES)))
KERNEL_MODULES_OF = $(foreach architecture,$(KERNEL_ARCHITECTURES),\
    $(patsubst %.cu,build/$(1)/$(architecture)/%.cubin,$(notdir $(call KERNEL_SOURCES_OF,$(architecture))))) \
    $(patsubst %.cu,build/$(1)/sm_120a/%_native.cubin,$(notdir $(NATIVE_KERNEL_SOURCES)))
KERNEL_MODULES := $(foreach kernel_set,$(KERNEL_SETS),$(call KERNEL_MODULES_OF,$(kernel_set)))
# An instance of S slices of a product kernel has a block of 32 S threads (gate with up, the producer and the
# attention's output groups: 64 S, linear_records.h, expert_producer_records.h,
# ds41f_attention_output_records.h; the wide and interleaved trunk instances as the thin ones, the shared join as
# the trunk's): the registers the assembler gave it, in the register file's units of 8, must fit the file for
# that block, or every launch of it would fail at run time.
# registers_fit reads a report and fails naming each instance that does not.
REGISTER_FILE := 65536
REGISTER_UNIT := 8
THREADS_PER_SLICE := 32
GATE_UP_THREADS_PER_SLICE := 64
# The instance families come from the module.mk files: REGISTER_CHECKED_INSTANCES (extended regular expressions)
# and WIDE_SLICE_INSTANCES (those of 64 threads a slice).
empty :=
space := $(empty) $(empty)
INSTANCE_NAME := ^($(subst $(space),|,$(strip $(REGISTER_CHECKED_INSTANCES))))_[0-9]+$$
WIDE_SLICE_NAME := $(subst $(space),|,$(strip $(WIDE_SLICE_INSTANCES)))
registers_fit = awk '/Function properties for/ { name = $$NF } /Used [0-9]+ registers/ && name ~ /$(INSTANCE_NAME)/ { \
    for (field = 1; field < NF; field++) if ($$field == "Used") registers = $$(field + 1); \
    registers = int((registers + $(REGISTER_UNIT) - 1) / $(REGISTER_UNIT)) * $(REGISTER_UNIT); \
    threads = substr(name, match(name, /[0-9]+$$/)) * \
              (name ~ /$(WIDE_SLICE_NAME)/ ? $(GATE_UP_THREADS_PER_SLICE) : $(THREADS_PER_SLICE)); \
    if (registers * threads > $(REGISTER_FILE)) { print name " takes " registers " registers in a block of " threads; \
                                                 wrong = 1 } } END { exit wrong }' $(1)
define KERNEL_RULES
build/$(1)/$(2)/%.cubin: %.cu Makefile
	@mkdir -p $$(dir $$@)
	$$(NVCC) $$(NVCC_FLAGS) $$(KERNEL_HOOKS_$(1)) $$(UNIT_FLAGS) -arch=$(2) -cubin \
	    -MMD -MP -MF $$(@:.cubin=.cubin.d) $$< -o $$@ \
	    > $$(@:.cubin=.report) 2>&1 || { cat $$(@:.cubin=.report); exit 1; }
	@$$(call registers_fit,$$(@:.cubin=.report))
endef
$(foreach kernel_set,$(KERNEL_SETS),$(foreach architecture,$(KERNEL_ARCHITECTURES),\
    $(eval $(call KERNEL_RULES,$(kernel_set),$(architecture)))))
# The pinned generated tables lie in generated/ (make regenerate writes them, make check_generated compares them) and
# are included in place through -iquote generated and -Igenerated: the vision kernel's RoPE corrections and the
# vision GEMM policy's splits.

define NATIVE_KERNEL_RULES
build/$(1)/sm_120a/%_native.cubin: %.cu Makefile
	@mkdir -p $$(dir $$@)
	$$(NVCC) $$(NVCC_FLAGS) $$(KERNEL_HOOKS_$(1)) $$(UNIT_FLAGS) -DLINEAR_CLASS_FORMS -arch=sm_120a -cubin \
	    -MMD -MP -MF $$(@:.cubin=.cubin.d) $$< -o $$@ \
	    > $$(@:.cubin=.report) 2>&1 || { cat $$(@:.cubin=.report); exit 1; }
	@$$(call registers_fit,$$(@:.cubin=.report))
endef
$(foreach kernel_set,$(KERNEL_SETS),$(eval $(call NATIVE_KERNEL_RULES,$(kernel_set))))
EMBED_KERNEL_IMAGES := build/tools/embed_kernel_images
.PHONY: models_stamp_check
models_stamp_check:
$(MODELS_STAMP): models_stamp_check
	@mkdir -p $(dir $@)
	@[ "$$(cat $@ 2> /dev/null)" = '$(MODELS_STAMPED)' ] || printf '%s\n' '$(MODELS_STAMPED)' > $@
.PHONY: host_stamp_check
host_stamp_check:
$(HOST_STAMP): host_stamp_check
	@mkdir -p $(dir $@)
	@new=$@.$$$$; { printf '%s\n' $(call quoted,$(CC) -march=$(HOST_ARCHITECTURE) $(CUDA_DIRECTORY) $(TEST_DEFINES)) && \
	    $(CC) -march=$(HOST_ARCHITECTURE) -dM -E -x c /dev/null; } > $$new || { rm -f $$new; \
	    echo "make: no host build: is CC=$(CC) a compiler, and HOST_ARCHITECTURE=$(HOST_ARCHITECTURE) a name that its" \
	    "-march= takes? (BUILD.md)" >&2; exit 1; }; \
	if cmp -s $$new $@; then rm $$new; else mv -f $$new $@ && echo "host build: $(CC) -march=$(HOST_ARCHITECTURE)"; fi
$(MODEL_LIST): tools/build/write_model_list.sh Makefile $(call find_files,source,%/module.mk) \
    $(addsuffix /module.mk,$(MODEL_DIRECTORIES)) $(MODELS_STAMP)
	@mkdir -p $(dir $@)
	sh tools/build/write_model_list.sh $@ $(foreach model,$(MODELS),$(model):$(MODEL_PREFIX_$(model)) \
	    $(addprefix format=,$(PROMPT_FORMATS_$(model))) \
	    $(addprefix pretokenizer=,$(PRETOKENIZERS_$(model))))
$(EMBED_KERNEL_IMAGES): tools/build/embed_kernel_images.c Makefile
	@mkdir -p $(dir $@)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror $< -o $@
define KERNEL_IMAGES_RULE
$(BUILD)/$(1)/kernel_images.c: $(call KERNEL_MODULES_OF,$(1)) $(EMBED_KERNEL_IMAGES) Makefile
	@mkdir -p $$(dir $$@)
	$(EMBED_KERNEL_IMAGES) $$@ $(call KERNEL_MODULES_OF,$(1))
endef
$(foreach kernel_set,$(KERNEL_SETS),$(eval $(call KERNEL_IMAGES_RULE,$(kernel_set))))
# The library names its table by the table's digest (a second symbol, kernel_images_of_<digest>), and a test program
# holds that symbol's address: the loader does not start a test with other kernels than those of its own build.
KERNEL_IMAGES_NAME = kernel_images_of_$$(sha256sum $< | cut -c1-16)
$(KERNEL_SETS:%=$(BUILD)/%/$(TEST_KERNEL_IMAGES)): $(BUILD)/%/$(TEST_KERNEL_IMAGES): $(BUILD)/%/kernel_images.c Makefile \
    $(HOST_STAMP)
	$(CC) $(COMMON_FLAGS) -fPIC -shared -Wl,-soname,$(notdir $@) \
	    -Wl,--defsym,$(KERNEL_IMAGES_NAME)=cuda_kernel_images $< -o $@
$(KERNEL_SETS:%=$(BUILD)/%/kernel_images_asked.c): $(BUILD)/%/kernel_images_asked.c: $(BUILD)/%/kernel_images.c Makefile
	name=$(KERNEL_IMAGES_NAME); printf 'extern const char %s;\n%s = &%s;\n' $$name \
	    '__attribute__((used)) static const char *const asked' $$name > $@
kernels: $(KERNEL_MODULES)
# A cubin's dependency file is <module>.cubin.d, with a phony target a header (-MP): a <module>.d the flat tree
# wrote names sources that moved, and is never read.
-include $(KERNEL_MODULES:=.d)

# ---- Encoder libraries -----------------------------------------------------------------------------------------
# The converters' searches and sums on the cards (tools/convert/), which their Python drives through ctypes: one
# shared library each, $(BUILD)/encoders/lib<name>.so, for both card classes. libfitq_trellis_cuda.so: FITQ's trellis
# and beam searches, the exact Hessians and factors (ozaki_gram) and the refit's sums (fitq_ldlq.py's --library);
# libexl3_encode.so: the EXL3 tile quantizer, its block LDLQ and the exact Hessians and factors (exl3_ldlq.py's
# --library); liba4nx_encode.so: the A4NX tile search. Each carries its CPU
# reference (the normative form of its kernels). The kernels are built as their identity with the references was
# proved on the cards: nvcc's default contraction, for the targets of sm_80 and sm_120 (the FP16 numerics of EXL3
# take nvcc's fused products as exllamav3 does; every exact sum writes its fused multiply-adds), their spills as
# proved (the widest searches' local arrays; the assembler's report, .report, beside each object). The references
# are C11 without contraction (-ffp-contract=off): their sums are those the kernels write. `make encoders` builds the
# three.
ENCODERS := $(BUILD)/encoders
ENCODER_LIBRARIES := fitq_trellis_cuda exl3_encode a4nx_encode
ENCODER_SOURCES_fitq_trellis_cuda := fitq_trellis.cu fitq_beam.cu ozaki_gram.cu fitq_refit.cu ozaki_gram_reference.c \
    fitq_refit_reference.c
ENCODER_SOURCES_exl3_encode := exl3_encode.cu exl3_ldlq.cu ozaki_gram.cu exl3_encode_reference.c \
    exl3_ldlq_reference.c ozaki_gram_reference.c
ENCODER_SOURCES_a4nx_encode := a4nx_encode.cu a4nx_encode_reference.c
ENCODER_TARGETS := -gencode arch=compute_80,code=sm_80 -gencode arch=compute_120,code=sm_120
ENCODER_NVCC_FLAGS := -O3 -std=c++17 $(ENCODER_TARGETS) -Werror all-warnings \
                      -Xcompiler -fPIC,-ffp-contract=off,-Wall,-Wextra,-Werror \
                      -Xptxas -v
ENCODER_C_FLAGS := -std=c11 -O3 -fPIC -ffp-contract=off $(SYSTEM_LEVEL) $(WARNINGS)
ENCODER_LIBRARY_FILES := $(patsubst %,$(ENCODERS)/lib%.so,$(ENCODER_LIBRARIES))
encoder_objects = $(patsubst %,$(ENCODERS)/objects/%.o,$(ENCODER_SOURCES_$(1)))
$(ENCODERS)/objects/%.cu.o: tools/convert/%.cu Makefile
	@mkdir -p $(dir $@)
	$(NVCC) $(ENCODER_NVCC_FLAGS) -MMD -MP -MF $(@:.o=.d) -c $< -o $@ > $(@:.o=.report) 2>&1 || \
	    { cat $(@:.o=.report); exit 1; }
$(ENCODERS)/objects/%.c.o: tools/convert/%.c Makefile $(HOST_STAMP)
	@mkdir -p $(dir $@)
	$(CC) $(ENCODER_C_FLAGS) $(DEPENDENCY_FLAGS) -c $< -o $@
$(foreach library,$(ENCODER_LIBRARIES),\
    $(eval $(ENCODERS)/lib$(library).so: $(call encoder_objects,$(library)) Makefile))
$(ENCODER_LIBRARY_FILES):
	$(NVCC) -shared $(ENCODER_TARGETS) $(filter %.o,$^) -o $@
.PHONY: encoders
encoders: $(ENCODER_LIBRARY_FILES)
-include $(foreach library,$(ENCODER_LIBRARIES),$(patsubst %.o,%.d,$(call encoder_objects,$(library))))
# A converter's card test (<name>_card_test below ENCODER_TESTS: the cards against the CPU references, bit for bit)
# links the encoders' CUDA objects as well, as `make encoders` builds them, and the CUDA runtime, statically, as the
# libraries do.
ENCODER_CARD_TEST_PROGRAMS := $(foreach build_type,$(BUILD_TYPES),\
    $(patsubst %.c,$(BUILD)/$(build_type)/%,$(notdir $(filter %_card_test.c,$(ENCODER_TEST_SOURCES)))))
ENCODER_CUDA_OBJECTS := $(patsubst tools/convert/%.cu,$(ENCODERS)/objects/%.cu.o,$(sort $(wildcard tools/convert/*.cu)))
$(ENCODER_CARD_TEST_PROGRAMS): $(ENCODER_CUDA_OBJECTS)
$(ENCODER_CARD_TEST_PROGRAMS): private LIBRARIES += -L$(CUDA_DIRECTORY)/lib64 -lcudart_static -lstdc++ -ldl -lrt \
    -lpthread
# The converters' host tests (ENCODER_TESTS) compare the CPU references' outputs with tools/convert/fixtures/ (a file
# an encoder, a SHA-256 a case: encoder_fixture.h) in the four builds; `make encoder_fixtures` writes the fixtures,
# each host test of the release build run with --write.
.PHONY: encoder_fixtures
encoder_fixtures: $(foreach test,$(filter-out %_card_test.c,$(ENCODER_TEST_SOURCES)),\
    $(BUILD)/release/$(basename $(notdir $(test))))
	@mkdir -p tools/convert/fixtures
	@set -e; for test_program in $^; do $$test_program --write; done

# ---- The compile-time firewall ------------------------------------------------------------------------------
# A model's objects (host, test and tool, below its folders) and its kernel modules (named by its prefix) define its
# unit macro; so do its guests' objects, modules and quality case programs. Private: a guest program's prerequisites
# (the engine's objects) do not inherit it.
model_unit_targets = $(foreach build_type,$(BUILD_TYPES),$(BUILD)/$(build_type)/source/models/$(1)/%.o \
    $(BUILD)/$(build_type)/tests/models/$(1)/%.o $(BUILD)/$(build_type)/tools/models/$(1)/%.o) \
    $(patsubst $(MODEL_PREFIX_$(1))_%.c,build/debug/check_cases/quality/%,$(notdir $(MODEL_QUALITY_CASES_$(1)))) \
    $(foreach kernel_set,$(KERNEL_SETS),$(foreach architecture,$(KERNEL_ARCHITECTURES),\
    build/$(kernel_set)/$(architecture)/$(MODEL_PREFIX_$(1))_%.cubin))
model_unit_guest_targets = $(foreach build_type,$(BUILD_TYPES),$(patsubst %.c,$(BUILD)/$(build_type)/%.o,\
    $(filter %.c,$(MODEL_UNIT_GUESTS_$(1))))) $(foreach kernel_set,$(KERNEL_SETS),$(foreach architecture,\
    $(KERNEL_ARCHITECTURES),$(patsubst %.cu,build/$(kernel_set)/$(architecture)/%.cubin,\
    $(notdir $(filter %.cu,$(MODEL_UNIT_GUESTS_$(1))))))) \
    $(patsubst $(CASES)/quality/%.c,build/debug/check_cases/quality/%,\
    $(filter $(CASES)/quality/%.c,$(MODEL_UNIT_GUESTS_$(1))))
# a guest row whose file does not exist is refused: the file left, so its row leaves too
$(foreach model,$(MODELS),$(foreach guest,$(MODEL_UNIT_GUESTS_$(model)),$(if $(wildcard $(guest)),,\
    $(error $(model)'s module.mk: MODEL_UNIT_GUESTS_$(model) names $(guest), which does not exist))))
$(foreach model,$(MODELS),$(if $(MODEL_UNIT_DEFINE_$(model)),\
    $(eval $(call model_unit_targets,$(model)): private UNIT_FLAGS += -D$(MODEL_UNIT_DEFINE_$(model)))))
$(foreach model,$(MODELS),$(if $(filter %.c %.cu,$(MODEL_UNIT_GUESTS_$(model))),\
    $(eval $(call model_unit_guest_targets,$(model)): private UNIT_FLAGS += -D$(MODEL_UNIT_DEFINE_$(model)))))
# header_check's: a model's headers and its guest headers take its unit macro (a shell case of the header's path)
close := )
UNIT_HEADER_CASES := $(foreach model,$(MODELS),$(if $(MODEL_UNIT_DEFINE_$(model)),source/models/$(model)/* | \
    tests/models/$(model)/*$(foreach guest,$(filter %.h,$(MODEL_UNIT_GUESTS_$(model))), | $(guest))$(close) \
    unit=-D$(MODEL_UNIT_DEFINE_$(model)) ;;))
# ---- The start check's objects ----------------------------------------------------------------------------------
# The start check runs before anything is known of the processor: these objects take every x86-64 processor's
# instructions alone (also where CC itself names more: -mno-sse3 takes back every wider vector set), and stay out of the
# link-time optimisation, which could move others into them (common/processor.h).
# The third object holds the build's processor by name.
START_CHECK_OBJECTS := $(foreach build_type,$(BUILD_TYPES),$(BUILD)/$(build_type)/source/main.o \
    $(BUILD)/$(build_type)/source/common/processor.o)
$(START_CHECK_OBJECTS): private UNIT_FLAGS += -march=x86-64 -mtune=generic -mno-sse3 -mno-popcnt -mno-lzcnt \
    -mno-bmi -mno-bmi2 -mno-movbe -fno-lto
$(foreach build_type,$(BUILD_TYPES),$(BUILD)/$(build_type)/source/common/processor_build.o): \
    private UNIT_FLAGS += -DBUILD_PROCESSOR='"$(HOST_ARCHITECTURE)"'

# ---- Snapshot checks ---------------------------------------------------------
TEST_BUILD ?= release
HEADER_ALONE := $(CC) $(COMMON_FLAGS) $(TEST_INCLUDE_FLAGS) -fsyntax-only -x c
.PHONY: host_tests host_test_fixtures no_models lint analysis self_test check
# A model's host test fixtures: its module.mk's HOST_TEST_FIXTURE_WRITER_<model> (a C program, built here) writes them
# into HOST_TEST_FIXTURE_FOLDER_<model>; host_test_fixtures runs each model of MODELS's.
BUILD_TOOLS := build/tools
define HOST_TEST_FIXTURE_RULES
$(BUILD_TOOLS)/write_host_fixtures_$(1): $(HOST_TEST_FIXTURE_WRITER_$(1)) Makefile
	@mkdir -p $$(dir $$@)
	$$(CC) -std=c11 -O2 -Wall -Wextra -Werror $$< -o $$@
host_test_fixtures_$(1): $(BUILD_TOOLS)/write_host_fixtures_$(1)
	@mkdir -p $(HOST_TEST_FIXTURE_FOLDER_$(1))
	$(BUILD_TOOLS)/write_host_fixtures_$(1)
endef
$(foreach model,$(MODELS),$(if $(HOST_TEST_FIXTURE_WRITER_$(model)),$(eval $(call HOST_TEST_FIXTURE_RULES,$(model)))))
host_test_fixtures: $(foreach model,$(MODELS),$(if $(HOST_TEST_FIXTURE_WRITER_$(model)),host_test_fixtures_$(model)))
# no_models: the engine with no model at all, in its own build folder (the cubins are shared): the program links with
# the empty lists, and every host test passes (a part of make check)
no_models:
	$(MAKE) MODELS= BUILD=build/no_models release host_tests
host_tests: $(TEST_BUILD) host_test_fixtures
	@set -e; for test_program in $(filter-out %_card_test,$(TEST_PROGRAMS_$(TEST_BUILD))); do \
	    echo "HOST_TEST $$test_program"; $$test_program; done

# header_check proves that every header compiles alone, under each combination of the hook switches.
HEADER_CHECK_TARGETS := $(addprefix header_check_,$(SWITCH_COMBINATIONS))
.PHONY: $(HEADER_CHECK_TARGETS)
header_check: $(HEADER_CHECK_TARGETS)
$(HEADER_CHECK_TARGETS): header_check_%:
	@echo "header_check ($*): $(words $(HEADERS) $(ENCODER_HEADERS)) headers, each compiled alone"
	@set -e; for header in $(HEADERS) $(ENCODER_HEADERS); do unit=; case $$header in $(UNIT_HEADER_CASES) esac; \
	    $(HEADER_ALONE) $(HOOKS_$*) $$unit $$header; done

tests: host_tests

# card_tests proves that every test of the cards passes on every card of this machine: under the address and
# undefined-behaviour sanitizers, with the timing hooks only, with no hook, and then with every access of the
# kernels to card memory checked by compute-sanitizer (which is told not to count a driver call that answers with
# an error: the tests ask for a kernel that does not exist and for other refusals on purpose, and hold every such
# answer to its status themselves). The cards must be free: a batch that stops whatever else
# uses them runs this target, `make check` does not. (Not under the thread sanitizer: the driver library is not
# built for it. What the loader does with threads is proved by `make tests` against a backend in host memory.)
# Before a release every one runs in the build with no hook, alone: make card_tests CARD_TEST_BUILD_TYPES=release
CARD_TEST_BUILD_TYPES := debug profile release
# The driver maps memory where the address sanitizer keeps a protected gap: a program that opens a card needs that
# gap unprotected, or the driver's start-up fails for lack of memory. Only this target lifts it.
card_tests: override export ASAN_OPTIONS := $(ADDRESS_SANITIZER_OPTIONS):protect_shadow_gap=0
CARD_TEST_PROGRAMS := $(filter %_card_test,$(foreach build_type,$(CARD_TEST_BUILD_TYPES),$(TEST_PROGRAMS_$(build_type))))
SANITIZED_PROGRAMS := $(if $(filter profile,$(CARD_TEST_BUILD_TYPES)),$(filter %_card_test,$(TEST_PROGRAMS_profile)))
# The gate of the linear compares with what the reference captured from a real pack, which a machine may not hold:
# LINEAR_GATE="<gate file> <pack copy>..." gives it its arguments in every build; without them it says that it
# compared nothing, as the replays of official captures do without theirs. card_tests counts such a run apart from those
# that passed and names it at its end (tools/check/card_test_run.sh). It is not run under compute-sanitizer, which takes
# a program that never calls the driver for a failure: its kernels, and the model's shapes, are those of the tests that
# are.
LINEAR_GATE ?=
GATE_TEST := %linear_gate_card_test
# The trunk tests open the one card they see at the PCI address they are given (--bus=): each runs on every class-80
# card in turn (compute capability 8.0 as nvidia-smi lists the cards, numbered in PCI order), that card alone visible.
ONE_CARD_TESTS := %_trunk_chunk_card_test %_trunk_relaxed_card_test
ONE_CARD_RUN = nvidia-smi --query-gpu=index,pci.bus_id,compute_cap --format=csv,noheader | \
	while IFS=', ' read -r card bus capability; do [ "$$capability" = 8.0 ] || continue; \
	bus=$$(echo "$$bus" | sed -E 's/^0*([0-9A-Fa-f]{4}:)/\1/' | tr A-F a-f); \
	echo "$(strip $(1) $(2)) --bus=$$bus (card $$card alone)"; \
	CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$$card $(CARD_TEST_RUN) $(1) $(2) --bus=$$bus \
	< /dev/null; done
# The vision, image-routing and index-selection tests open the one card they see: each runs on every CMP 170HX and RTX
# PRO 6000 in turn (compute capability 8.0 or 12.0, numbered in PCI order), that card alone visible.
ONE_VISIBLE_CARD_TESTS := %_vision_card_test %_vision_wide_card_test %_vision_merge_card_test \
	%_image_routing_card_test %_index_select_split_card_test
ONE_VISIBLE_CARD_RUN = nvidia-smi --query-gpu=index,compute_cap --format=csv,noheader | \
	while IFS=', ' read -r card capability; do case "$$capability" in 8.0 | 12.0) ;; *) continue ;; esac; \
	echo "$(strip $(1) $(2)) (card $$card alone)"; \
	CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$$card $(CARD_TEST_RUN) $(1) $(2) $(3) < /dev/null; done
# The index selection's deep pools (512K and 1M entries) and its chunks of 16 and 32 rows over them: in the plain runs,
# not under compute-sanitizer, which would pass the test's time limit.
DEEP_TEST := %_index_select_split_card_test
DEEP_ARGUMENTS := --deep --wide
# compute-sanitizer passes a program that makes no driver call (a replay test without its fixture says so and
# compares nothing), and tells the backend tests it runs them: the tool keeps memory of its own on a card past the
# card's close, so they do not compare a closed card's free memory under it (its --leak-check full finds no
# allocation of theirs left behind).
SANITIZED_CARD_TEST := CARD_TEST_UNDER_COMPUTE_SANITIZER=1 $(COMPUTE_SANITIZER) --error-exitcode 1 \
	--report-api-errors no --require-cuda-init no
CARD_TEST_RUNS := $(BUILD)/card_tests.txt
CARD_TEST_RUN := tools/check/card_test_run.sh $(CARD_TEST_RUNS)
card_tests: $(CARD_TEST_BUILD_TYPES)
	@: > $(CARD_TEST_RUNS)
	@set -e; for test_program in $(filter-out $(GATE_TEST) $(ONE_CARD_TESTS) $(ONE_VISIBLE_CARD_TESTS),\
	    $(CARD_TEST_PROGRAMS)); do echo "$$test_program"; $(CARD_TEST_RUN) $$test_program; done
	@set -e; for test_program in $(filter $(ONE_CARD_TESTS),$(CARD_TEST_PROGRAMS)); do \
	    $(call ONE_CARD_RUN,,$$test_program); done
	@set -e; for test_program in $(filter-out $(DEEP_TEST),$(filter $(ONE_VISIBLE_CARD_TESTS),\
	    $(CARD_TEST_PROGRAMS))); do $(call ONE_VISIBLE_CARD_RUN,,$$test_program); done
	@set -e; for test_program in $(filter $(DEEP_TEST),$(CARD_TEST_PROGRAMS)); do \
	    $(call ONE_VISIBLE_CARD_RUN,,$$test_program,$(DEEP_ARGUMENTS)); done
	@set -e; for test_program in $(filter $(GATE_TEST),$(CARD_TEST_PROGRAMS)); do \
	    echo "$$test_program $(LINEAR_GATE)"; $(CARD_TEST_RUN) $$test_program $(LINEAR_GATE); done
	@set -e; for test_program in $(filter-out $(GATE_TEST) $(ONE_CARD_TESTS) $(ONE_VISIBLE_CARD_TESTS),\
	    $(SANITIZED_PROGRAMS)); do echo "compute-sanitizer $$test_program"; \
	    $(CARD_TEST_RUN) $(SANITIZED_CARD_TEST) $$test_program; done
	@set -e; for test_program in $(filter $(ONE_CARD_TESTS),$(SANITIZED_PROGRAMS)); do \
	    $(call ONE_CARD_RUN,$(SANITIZED_CARD_TEST),$$test_program); done
	@set -e; for test_program in $(filter $(ONE_VISIBLE_CARD_TESTS),$(SANITIZED_PROGRAMS)); do \
	    $(call ONE_VISIBLE_CARD_RUN,$(SANITIZED_CARD_TEST),$$test_program); done
	@$(CARD_TEST_RUN)

clean:
	rm -rf build

# Explicit development checks and regeneration; no implicit Python prerequisites.
ifneq ($(wildcard tools/development.mk),)
include tools/development.mk
else
lint analysis self_test check:
	@echo "Repository-only audit target; development tooling is excluded from this snapshot." >&2
	@exit 2
endif
