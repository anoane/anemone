# SPDX-License-Identifier: AGPL-3.0-or-later
# Development-only targets. Release uses only the pinned snapshot inputs.
PYTHON := python3
.PHONY: regenerate regenerate_axes regenerate_engram regenerate_help regenerate_vision check_generated \
        python_tests host_tests_all release_audit

# Pinned files remain ordinary build inputs. Regeneration is an explicit operation.
regenerate_axes:
	$(PYTHON) tools/cli/generate_axes.py
regenerate_help: regenerate_axes
	$(PYTHON) tools/cli/generate_help.py
VISION_TABLES := generated/models/deepseek_v41_flash/vision
regenerate_vision:
	$(PYTHON) tools/models/deepseek_v41_flash/vision/embed_vision_gemm_policy.py \
		tools/models/deepseek_v41_flash/vision/fixtures/gemm_policy.json \
	    $(VISION_TABLES)/ds41f_vision_gemm_splits.inc
	$(PYTHON) tools/models/deepseek_v41_flash/vision/embed_vision_rope_corrections.py \
		tools/models/deepseek_v41_flash/vision/fixtures/rope_correction.hex \
	    $(VISION_TABLES)/ds41f_vision_rope_corrections.inc
# Not part of regenerate: PYTHON must have the tokenizers module, whose Unicode tables these are.
regenerate_engram:
	$(PYTHON) tools/convert/engram_fold_tables.py generated/engine/engram/engram_fold_tables.inc
regenerate: regenerate_help regenerate_vision

check_generated:
	$(PYTHON) tools/cli/generate_axes.py --check
	$(PYTHON) tools/cli/generate_help.py --check
	@mkdir -p build/regeneration
	$(PYTHON) tools/models/deepseek_v41_flash/vision/embed_vision_gemm_policy.py \
		tools/models/deepseek_v41_flash/vision/fixtures/gemm_policy.json \
	    build/regeneration/ds41f_vision_gemm_splits.inc
	$(PYTHON) tools/models/deepseek_v41_flash/vision/embed_vision_rope_corrections.py \
		tools/models/deepseek_v41_flash/vision/fixtures/rope_correction.hex \
	    build/regeneration/ds41f_vision_rope_corrections.inc
	cmp $(VISION_TABLES)/ds41f_vision_gemm_splits.inc build/regeneration/ds41f_vision_gemm_splits.inc
	cmp $(VISION_TABLES)/ds41f_vision_rope_corrections.inc build/regeneration/ds41f_vision_rope_corrections.inc

# The Messages contract's CPU servers: the generic fixture, then the first model's that has one.
MESSAGES_FIXTURES := $(filter %/server_messages_test,$(TEST_PROGRAMS_debug)) \
    $(firstword $(filter %_server_messages_test,$(TEST_PROGRAMS_debug)))
python_tests: $(MESSAGES_FIXTURES)
	$(PYTHON) tools/cli/axes_registry_test.py
	$(PYTHON) tools/cli/generate_help_test.py
	$(PYTHON) tools/golden_score_test.py
	$(PYTHON) tools/measure/speed_table_test.py
	$(PYTHON) tools/golden/golden_capture_score_test.py
	$(PYTHON) tools/golden/make_golden_root_test.py
	$(PYTHON) tools/models/deepseek_v41_flash/convert/make_virtual_pack_test.py
	$(PYTHON) tools/models/deepseek_v41_flash/convert/fitq_calibration_test.py
	$(PYTHON) tools/models/deepseek_v41_flash/convert/fitq_allocate_test.py
	$(PYTHON) tools/models/deepseek_v41_flash/convert/fitq_ldlq_test.py
	$(PYTHON) tools/models/deepseek_v41_flash/convert/exl3_ldlq_test.py
	$(PYTHON) -m unittest discover -s tools/models/deepseek_v41_flash/oracle -p 'test_*.py'
	$(PYTHON) $(CASES)/quality/structural_test.py
	$(PYTHON) $(CASES)/quality/slot_width_test.py
	$(PYTHON) tools/check/sass_equal_test.py
	$(PYTHON) tools/check/metrics_path_cost_test.py
	$(PYTHON) tools/convert/fitq_file_test.py $(FITQ_VECTORS)
	@mkdir -p build/storage_test
	TMPDIR=$(abspath build/storage_test) ANEMONE_STORAGE_ENGINE=$(abspath $(BUILD)/release/anemone) \
	    $(PYTHON) tools/storage/host_test.py
	$(PYTHON) tools/serving/messages_contract_test.py $(MESSAGES_FIXTURES)
# python_tests' FITQ_VECTORS: FITQ's conformance vectors folder (Morrowmake/fitq's vectors/, CC-BY-4.0, not in
# the tree), read where it lies by fitq_file_test.py; unset, its vector test is skipped.

# A failure-injection fixture that includes the implementation under test omits that implementation's ordinary
# object (QUALITY_OMIT_<case>; snapshot_paths fakes through server_sessions.h's checking seam instead); every case
# links every other object with the address/undefined-behaviour sanitizer build, including test support.
QUALITY_CASE_NAMES := snapshot_size snapshot_paths tp_load_null tp_load_callback engine_descriptor \
                      replica_receipt_binding replica_lag_choice oracle_child_files format_without_cut codebook_made_up
# the generic cases, then each model's of MODELS (MODEL_QUALITY_CASES_<model>): a case is its source's path, its
# program build/debug/check_cases/quality/<its name>, a model's without its model's prefix (the names they had here)
QUALITY_CASE_SOURCES := $(patsubst %,$(CASES)/quality/%.c,$(QUALITY_CASE_NAMES)) $(MODEL_QUALITY_CASES)
quality_case_name = $(basename $(notdir $(foreach model,$(MODELS),$(patsubst \
    $(dir $(1))$(MODEL_PREFIX_$(model))_%,%,$(filter $(MODEL_QUALITY_CASES_$(model)),$(1))))$(filter $(CASES)/%,$(1))))
QUALITY_CASE_PROGRAMS := $(foreach source,$(QUALITY_CASE_SOURCES),\
    build/debug/check_cases/quality/$(call quality_case_name,$(source)))
QUALITY_OMIT_snapshot_size := build/debug/source/engine/server/server_sessions.o
QUALITY_OMIT_tp_load_null := build/debug/source/engine/storage/load/tp_load.o
QUALITY_OMIT_tp_load_callback := build/debug/source/engine/storage/load/tp_load.o
QUALITY_OMIT_replica_receipt_binding := build/debug/source/engine/storage/replicas/replica_prepare.o
QUALITY_OMIT_replica_lag_choice := build/debug/source/engine/storage/replicas/replica_prepare.o
QUALITY_OMIT_oracle_child_files := build/debug/source/engine/cli/cli_run.o
QUALITY_OMIT_format_without_cut := build/debug/source/engine/formats/weights/weight_format.o
QUALITY_OMIT_codebook_made_up := build/debug/source/engine/library/exl3/exl3_codebooks.o
define QUALITY_CASE_RULE
build/debug/check_cases/quality/$(call quality_case_name,$(1)): $(1) \
    $$(filter-out $$(QUALITY_OMIT_$(call quality_case_name,$(1))),$$(ENGINE_OBJECTS_debug)) \
    $$(TEST_SUPPORT_OBJECTS_debug) \
    Makefile tools/development.mk $(HOST_STAMP)
	@mkdir -p $$(dir $$@)
	$$(CC) $$(COMMON_FLAGS) -Itests $$(COMPILE_debug) $$(UNIT_FLAGS) $$(DEPENDENCY_FLAGS) \
	    -MF $$(dir $$@)$(notdir $(1)).d $$< $$(filter %.o,$$^) $$(LIBRARIES) -o $$@
endef
$(foreach quality_case,$(QUALITY_CASE_SOURCES),$(eval $(call QUALITY_CASE_RULE,$(quality_case))))
# a case's dependencies are named after its source, so a case that moves leaves its old ones unread
-include $(foreach source,$(QUALITY_CASE_SOURCES),build/debug/check_cases/quality/$(notdir $(source)).d)
.PHONY: quality_regressions
quality_regressions: $(QUALITY_CASE_PROGRAMS)
	$(PYTHON) $(CASES)/quality/regressions_test.py $(notdir $(QUALITY_CASE_PROGRAMS))
python_tests: quality_regressions $(BUILD)/release/anemone # the storage tests run the executable

host_tests_all: $(BUILD_TYPES) host_test_fixtures quality_regressions
	@set -e; for test_program in $(filter-out %_card_test,$(TEST_PROGRAMS)); do \
	    echo "HOST_TEST $$test_program"; $$test_program; done

# Each module's required traps (REQUIRED_TRAPS_<module>, its module.mk): the launch and resource guards and the
# communication deadlines its release functions keep.
comma := ,
REQUIRED_TRAP_MODULES = $(sort $(patsubst REQUIRED_TRAPS_%,%,$(filter REQUIRED_TRAPS_%,$(.VARIABLES))))
REQUIRED_TRAP_ARGUMENTS = $(foreach module,$(REQUIRED_TRAP_MODULES),\
    --required $(module)=$(subst $(space),$(comma),$(strip $(REQUIRED_TRAPS_$(module)))))
release_audit: release
	$(RELEASE_HAS_NO_HOOKS) $(BUILD)/release
	$(RELEASE_KERNELS_HAVE_NO_HOOKS) $(REQUIRED_TRAP_ARGUMENTS) $(call KERNEL_MODULES_OF,kernels)

# sass_equal proves that a change meant to leave the machine code alone did (a refactor, a moved flag, a reordering):
# every kernel of this tree's kernel modules and encoder objects against those below SASS_BASE (the build folder of
# another tree, say a git archive of the commit before, after its `make kernels encoders`), kernel by kernel and
# architecture by architecture (tools/check/sass_equal.py). Not a part of check: the base is the caller's.
SASS_BASE ?=
.PHONY: sass_equal
sass_equal: kernels encoders
	@test -n "$(SASS_BASE)" || { echo "sass_equal: name the build folder to compare with, SASS_BASE=<folder>" >&2; \
	    exit 2; }
	$(PYTHON) tools/check/sass_equal.py $(SASS_BASE)/kernels build/kernels
	$(PYTHON) tools/check/sass_equal.py $(SASS_BASE)/encoders/objects $(ENCODERS)/objects

LAYOUT_LINT := $(PYTHON) tools/check/layout_lint.py
LAYERING_LINT := $(PYTHON) tools/check/layering_lint.py
MODEL_WORDS_LINT := $(PYTHON) tools/check/model_words_lint.py
LITERAL_LINT := $(PYTHON) tools/check/literal_lint.py
RELEASE_HAS_NO_HOOKS := $(PYTHON) tools/check/release_has_no_hooks.py
RELEASE_KERNELS_HAVE_NO_HOOKS := $(PYTHON) tools/check/release_kernels_have_no_hooks.py
ANALYSED_FILES := $(HEADERS) $(HOST_SOURCES) $(PROGRAM_SOURCE) $(TEST_PROGRAM_SOURCES) $(TEST_SUPPORT_SOURCES) \
    $(MODEL_QUALITY_CASES) $(ENCODER_HEADERS) $(ENCODER_C_SOURCES) $(ENCODER_TEST_SUPPORT_SOURCES)
# a model's quality case is a case of the checking hooks (its #error without them): analysed where they are on, as it
# is built (debug), and left out of the combinations that compile them out
analysed_files = $(if $(findstring CHECKING_HOOKS_ENABLED=1,$(HOOKS_$(1))),$(ANALYSED_FILES),\
    $(filter-out $(MODEL_QUALITY_CASES),$(ANALYSED_FILES)))
HEADER_ALONE := $(CC) $(COMMON_FLAGS) $(TEST_INCLUDE_FLAGS) -fsyntax-only -x c
# cppcheck is not given the CUDA header: it analyses the engine's code, and what it cannot resolve it leaves alone.
# It analyses every branch (--check-level=exhaustive): at the normal level it limits them and says so in an
# information note (normalCheckLevelMaxBranches), which --error-exitcode counts as a finding.
# It runs CPPCHECK_JOBS processes (-j): by default a share of the processors among the hook combinations, which
# make -j3 analysis runs side by side (exhaustive, one process took 24 min a combination on the reference workstation).
CPPCHECK_JOBS ?= $(shell expr $$(nproc) / $(words $(SWITCH_COMBINATIONS)) + 1)
CPPCHECK_C := $(CPPCHECK) --quiet --language=c --std=c11 --enable=warning,performance,portability \
              --check-level=exhaustive --error-exitcode=1 -j $(CPPCHECK_JOBS) $(SYSTEM_LEVEL) $(MODEL_UNIT_DEFINES) \
              -Isource -Igenerated -Itests -Itools/convert
CLANG_TIDY_FLAGS := -x c -std=c11 $(SYSTEM_LEVEL) $(INCLUDE_FLAGS) $(TEST_INCLUDE_FLAGS) $(MODEL_UNIT_DEFINES)
# clang-tidy runs CLANG_TIDY_JOBS processes side by side, a file each (by default as many as cppcheck's); their
# output keeps no order across files, so a finding is judged by its line.
CLANG_TIDY_JOBS ?= $(CPPCHECK_JOBS)

# lint proves, for the engine, the tests and the converters' code (ENCODER_CODE_FILES): no line over 120 columns, no
# file or directory the build would not compile; no bare number, no escape hatch, no side effect in the argument of
# a hook, no status without MUST_CHECK. No count of lines: the code is as long as what it needs (STYLE.md).
lint:
	$(PYTHON) tools/cli/generate_help.py --check
	$(PYTHON) tools/cli/generate_axes.py --check
	$(LAYOUT_LINT) .
	$(LITERAL_LINT) source tests $(ENCODER_CODE_FILES)
	$(LAYERING_LINT) --includes .
	$(MODEL_WORDS_LINT) .

# layering proves, from what the compiler did, that no generic object reached a model's file (the .d files of the
# debug objects and the checked kernels) and that no generic object uses a model's symbol, nor a model's object the
# runtime's, the server's or the cli's (nm of the debug objects, which have no LTO)
.PHONY: layering
layering: debug kernels
	$(LAYERING_LINT) --built . build/debug build/kernels_checked

# second_model proves that a second model needs no change of generic code: the stub of
# SECOND_MODEL_DIRECTORY built beside the build's first model into build/second_model (the cubins are shared); the
# layering (its includes, and what the debug objects reached) and the model words with the stub read as a model
# folder; and second_model_check.py: the first model's dry runs byte-identical on both programs, the stub's knob rows
# after the engine's in its help, a pack of the first model refused under the stub's --model (its toy pack needs
# NumPy, as python_tests do); and the stub's own test, of a TP split's serve programs (no tail program, none of 0 rows)
SECOND_MODEL := tst2m
SECOND_MODEL_DIRECTORY := $(CASES)/second_model/$(SECOND_MODEL)
SECOND_MODEL_BUILD := build/second_model
SECOND_MODEL_TEST := $(SECOND_MODEL_BUILD)/debug/$(SECOND_MODEL)_serve_programs_test
.PHONY: second_model
second_model: $(BUILD)/release/anemone
	$(MAKE) MODELS="$(firstword $(MODELS)) $(SECOND_MODEL)" \
	    MODEL_DIRECTORY_$(SECOND_MODEL)=$(SECOND_MODEL_DIRECTORY) \
	    MODEL_TEST_DIRECTORY_$(SECOND_MODEL)=$(SECOND_MODEL_DIRECTORY)_tests BUILD=$(SECOND_MODEL_BUILD) \
	    $(SECOND_MODEL_BUILD)/release/anemone $(SECOND_MODEL_BUILD)/debug/anemone $(SECOND_MODEL_TEST)
	$(SECOND_MODEL_TEST)
	$(LAYERING_LINT) --model-folder $(SECOND_MODEL_DIRECTORY) --includes .
	$(LAYERING_LINT) --model-folder $(SECOND_MODEL_DIRECTORY) --built . $(SECOND_MODEL_BUILD)/debug \
	    build/kernels_checked
	$(MODEL_WORDS_LINT) --model-folder $(SECOND_MODEL_DIRECTORY) .
	$(PYTHON) tools/check/second_model_check.py $(BUILD)/release/anemone $(SECOND_MODEL_BUILD)/release/anemone \
	    --first $(firstword $(MODELS)) --second $(SECOND_MODEL) --knob=--$(SECOND_MODEL)_depth --knob=--tp_code_wire

# analysis proves that cppcheck (which takes no suppression from a source file) and clang-tidy (.clang-tidy: names,
# magic numbers, bug patterns, the analyzer; diagnostics inside headers are kept) find nothing in any header,
# source or test, under each combination of the hook switches, so both sides of every #if are analysed.
ANALYSIS_TARGETS := $(addprefix analysis_,$(SWITCH_COMBINATIONS))
.PHONY: $(ANALYSIS_TARGETS)
analysis: $(ANALYSIS_TARGETS)
# Under -j cppcheck checks across files (ctunullpointer and the like) only with a work folder: each combination
# has its own, emptied first, so that no run reuses another's results; a caller that runs one combination several
# times at once gives each run its own CPPCHECK_WORK_FOLDER.
CPPCHECK_WORK_FOLDER = build/cppcheck_$*
$(ANALYSIS_TARGETS): analysis_%:
	rm -rf -- '$(CPPCHECK_WORK_FOLDER)' && mkdir -p -- '$(CPPCHECK_WORK_FOLDER)'
	$(CPPCHECK_C) --cppcheck-build-dir='$(CPPCHECK_WORK_FOLDER)' $(HOOKS_$*) $(call analysed_files,$*)
	printf '%s\n' $(call analysed_files,$*) | \
	    xargs -P $(CLANG_TIDY_JOBS) -I {} $(CLANG_TIDY) --quiet {} -- $(CLANG_TIDY_FLAGS) $(HOOKS_$*)

TRAP_INSTRUCTION := BPT.TRAP
no_trap_in = { status=0; for module in $(1); do \
    if ! $(CUOBJDUMP) -sass $$module > $$module.sass || ! grep -q -F 'Function :' $$module.sass; then \
        echo $$module is not disassembled; status=1; \
    elif grep -q -F '$(TRAP_INSTRUCTION)' $$module.sass; then echo $$module holds a trap; status=1; fi; \
    done; [ $$status = 0 ]; }
# self_test proves that the checks above can fail: each is run once on a case under tests/check_cases/ that was made
# to break it. A case passes only if the check fails AND says what the case was made for, so a missing tool, a
# crash or an unrelated error is not taken for the failure.
#   $(call reports_exactly,<file>,<command>)   the command fails, and its list of problems (what it writes to
#                                              standard error) is exactly the file: nothing missed, nothing more
#   $(call shown_failing,<text>,<command>)     the command fails, and its output holds the text
SELF_TEST_DIRECTORY := build/self_test
WHAT_IT_SAID := $(SELF_TEST_DIRECTORY)/output
define reports_exactly
@if $(2) > /dev/null 2> $(SELF_TEST_DIRECTORY)/problems; then echo "self_test: this had to fail: $(2)"; exit 1; fi
@diff -u $(1) $(SELF_TEST_DIRECTORY)/problems
@echo "shown failing: every line of $(1)"
endef
define shown_failing
@if $(2) > $(WHAT_IT_SAID) 2>&1; then echo "self_test: this had to fail: $(2)"; exit 1; fi
@grep -q -F -e '$(1)' $(WHAT_IT_SAID) || { cat $(WHAT_IT_SAID); echo "self_test: no '$(1)' from: $(2)"; exit 1; }
@echo "shown failing: $(1)"
endef
layout_case = $(call reports_exactly,$(CASES)/layout/$(1)/expected_problems,$(LAYOUT_LINT) $(CASES)/layout/$(1))
compile_case = $(CC) $(COMMON_FLAGS) $(COMPILE_debug) -c $(CASES)/compiler/$(1) -o $(SELF_TEST_DIRECTORY)/case.o
tidy_case = $(CLANG_TIDY) --quiet $(CASES)/clang_tidy/$(1) -- $(CLANG_TIDY_FLAGS) $(HOOKS_debug)
HOOKS_HEADER_WITHOUT_TIMING_SWITCH := $(HEADER_ALONE) -DCHECKING_HOOKS_ENABLED=1 source/common/hooks.h
HOOKS_HEADER_WITHOUT_CHECKING_SWITCH := $(HEADER_ALONE) -DTIMING_HOOKS_ENABLED=1 source/common/hooks.h
FUSING_CASE := $(CC) $(COMMON_FLAGS) $(COMPILE_release) $(LINK_release) $(CASES)/contraction/fused_multiply_add.c
SPILLING_CASE := $(NVCC) $(NVCC_FLAGS) $(KERNEL_HOOKS_kernels) -arch=sm_80 -cubin $(CASES)/kernels/spilling_kernel.cu \
                 -o $(SELF_TEST_DIRECTORY)/spilling_kernel.cubin
SPILL_MESSAGE := Registers are spilled
REGISTERS_REPORT := $(SELF_TEST_DIRECTORY)/register_hungry_kernel.report
REGISTERS_CASE := $(NVCC) $(NVCC_FLAGS) $(KERNEL_HOOKS_kernels) -arch=sm_80 -cubin \
                  $(CASES)/kernels/register_hungry_kernel.cu -o $(SELF_TEST_DIRECTORY)/register_hungry_kernel.cubin
CHECKED_PRODUCT_MODULES := $(foreach architecture,$(KERNEL_ARCHITECTURES),$(foreach file,expert trunk,\
    build/kernels_checked/$(architecture)/kernel_$(file)_linear.cubin))
CANARY_debug := $(BUILD)/debug/check_cases/sanitizer_canary
CANARY_thread := $(BUILD)/thread/check_cases/sanitizer_canary
self_test: $(BUILD_TYPES) $(CANARY_debug) $(CANARY_thread)
	@mkdir -p $(SELF_TEST_DIRECTORY)/stripped
# the lint: every case of tests/check_cases/literal_lint/ in one run, then nothing it can read
	$(call reports_exactly,$(CASES)/literal_lint.expected,$(LITERAL_LINT) $(CASES)/literal_lint)
	$(call shown_failing,neither a file nor a directory,$(LITERAL_LINT) $(CASES)/no_such_directory)
	$(call shown_failing,no file to lint,$(LITERAL_LINT) $(CASES)/layout/empty)
# the layering and model-word lints: a tree that breaks every rule once (a test in its mirror folder included)
	$(call reports_exactly,$(CASES)/layering/every_rule/expected_includes,$(LAYERING_LINT) --includes \
	    $(CASES)/layering/every_rule)
	$(call reports_exactly,$(CASES)/layering/every_rule/expected_words,$(MODEL_WORDS_LINT) $(CASES)/layering/every_rule)
# the model words' ratchet (debt D-l5): a comment its baseline holds passes; a word added to a generic comment, an
# identifier (never held) and the rows that match no token fail
	$(call reports_exactly,$(CASES)/layering/ratchet/expected_words,$(MODEL_WORDS_LINT) $(CASES)/layering/ratchet)
# the layering's symbols (--built, L3): a model's object that uses engine/cli's symbol refused, its model's test not; a
# generic object that uses calloc, which that test defines for its own program, not refused, but with a function only
# that test has, or a name of the C library that the model's test support defines, it is
	@mkdir -p $(addprefix $(SELF_TEST_DIRECTORY)/built_rule/,source/engine/cli source/models/omega tests/models/omega)
	$(foreach case,source/engine/cli/cli_case source/models/omega/omega_case tests/models/omega/omega_case_test \
	    tests/models/omega/omega_case_support,\
	    $(CC) -std=c11 -c $(CASES)/layering/built_rule/$(case).c -o $(SELF_TEST_DIRECTORY)/built_rule/$(case).o &&) :
	$(call reports_exactly,$(CASES)/layering/built_rule/expected_built,$(LAYERING_LINT) --built \
	    $(CASES)/layering/built_rule $(SELF_TEST_DIRECTORY)/built_rule)
# the layout lint: a tree that breaks every rule once, and a tree with no engine file
	$(call layout_case,every_rule)
	$(call layout_case,empty)
# header_check: a header that needs another one, and hooks.h with either switch left undefined
	$(call shown_failing,unknown type name,$(HEADER_ALONE) $(HOOKS_debug) $(CASES)/header_check/header_not_alone.h)
	$(call shown_failing,TIMING_HOOKS_ENABLED,$(HOOKS_HEADER_WITHOUT_TIMING_SWITCH))
	$(call shown_failing,CHECKING_HOOKS_ENABLED,$(HOOKS_HEADER_WITHOUT_CHECKING_SWITCH))
# the compiler: a dropped result_status, from a direct call, from a call through a table, and cast to void
	$(call shown_failing,unused-result,$(call compile_case,ignored_status_direct.c))
	$(call shown_failing,unused-result,$(call compile_case,ignored_status_through_a_table.c))
	$(call shown_failing,unused-result,$(call compile_case,ignored_status_cast_to_void.c))
# the second model's layering: a planted second model whose file includes a header of the first model (L2)
	$(call shown_failing,tst2p_reach.c,$(LAYERING_LINT) --model-folder $(CASES)/second_model/tst2p --includes .)
# the firewall's guest list: a planted guest row (an existing file) refused by guests_empty
	$(call shown_failing,still names,$(MAKE) -s --no-print-directory guests_empty \
	    MODEL_UNIT_GUESTS_$(firstword $(MODELS))=Makefile)
# the firewall: a generic unit that includes a model's numbers, refused by the release compile
	$(call shown_failing,for the model units only,$(CC) $(COMMON_FLAGS) $(COMPILE_release) \
	    -c $(CASES)/firewall/generic_unit.c -o $(SELF_TEST_DIRECTORY)/firewall.o)
# -ffp-contract=off: with the flags of release nothing is fused; with the flag turned round the case sees it
# (-fno-lto there, so that no merging of options at link time decides which of the two flags holds)
	$(FUSING_CASE) -o $(SELF_TEST_DIRECTORY)/not_fused
	$(SELF_TEST_DIRECTORY)/not_fused
	$(FUSING_CASE) -ffp-contract=fast -fno-lto -o $(SELF_TEST_DIRECTORY)/fused
	$(call shown_failing,were fused,$(SELF_TEST_DIRECTORY)/fused)
# cppcheck: an error it must report although a comment in the file asks it not to
	$(call shown_failing,arrayIndexOutOfBounds,$(CPPCHECK_C) $(CASES)/cppcheck/out_of_bounds_with_a_suppression.c)
# clang-tidy: one case for each option of .clang-tidy, because a misspelt option is ignored without a word
	$(call shown_failing,2 is a magic number,$(call tidy_case,magic_integer.c))
	$(call shown_failing,100.0 is a magic number,$(call tidy_case,magic_float.c))
	$(call shown_failing,3 is a magic number,$(call tidy_case,bit_field_width.c))
	$(call shown_failing,invalid case style for union,$(call tidy_case,union_name.c))
	$(call shown_failing,side effect in ASSERT,$(call tidy_case,assert_side_effect.c))
	$(call shown_failing,invalid case style for function,$(call tidy_case,name_in_a_header.c))
# the converters' headers are kept too (HeaderFilterRegex's tools/convert/): the same case copied where neither
# source/ nor tests/ names a folder of its path
	@mkdir -p $(SELF_TEST_DIRECTORY)/tools/convert
	@cp $(CASES)/clang_tidy/name_in_a_header.c $(CASES)/clang_tidy/name_in_a_header.h \
	    $(SELF_TEST_DIRECTORY)/tools/convert/
	$(call shown_failing,invalid case style for function,$(CLANG_TIDY) --quiet \
	    $(SELF_TEST_DIRECTORY)/tools/convert/name_in_a_header.c -- $(CLANG_TIDY_FLAGS) $(HOOKS_debug))
# the sanitizers: one deliberate fault each, in the builds whose test runs rely on them
	$(call shown_failing,heap-buffer-overflow,$(CANARY_debug) heap_overflow)
	$(call shown_failing,signed integer overflow,$(CANARY_debug) signed_overflow)
	$(call shown_failing,outside the range of representable values,$(CANARY_debug) float_cast_overflow)
	$(call shown_failing,signed integer overflow,$(CANARY_thread) signed_overflow)
	$(call shown_failing,data race,$(CANARY_thread) data_race)
# release_has_no_hooks: the builds that do hold hooks, and a release executable stripped of its symbols
	$(call shown_failing,hooks_test_timer,$(RELEASE_HAS_NO_HOOKS) build/profile)
	$(call shown_failing,neither must this,$(RELEASE_HAS_NO_HOOKS) build/debug)
	$(STRIP) -o $(SELF_TEST_DIRECTORY)/stripped/hooks_test build/release/hooks_test
	$(call shown_failing,no symbol main,$(RELEASE_HAS_NO_HOOKS) $(SELF_TEST_DIRECTORY)/stripped)
	$(NVCC) -O3 -std=c++17 --fmad=false -Werror all-warnings -arch=sm_80 -cubin \
	    $(CASES)/kernels/logging_canary.cu \
	    -o $(SELF_TEST_DIRECTORY)/logging_canary.cubin
	$(call shown_failing,optional device instrumentation,$(RELEASE_KERNELS_HAVE_NO_HOOKS) \
	    $(SELF_TEST_DIRECTORY)/logging_canary.cubin)
# the kernels: each checked module of the products, on each architecture, holds the traps the release set must not;
# a kernel made to spill is not built; an instance that takes more registers than its block may have is named
	@for module in $(CHECKED_PRODUCT_MODULES); do \
	    if $(call no_trap_in,$$module) > $(WHAT_IT_SAID) 2>&1; then echo "self_test: no trap in $$module"; exit 1; fi; \
	    grep -q -F "$$module holds a trap" $(WHAT_IT_SAID) || { cat $(WHAT_IT_SAID); exit 1; }; done
	@echo "shown failing: holds a trap, in each checked module of the products"
	$(call shown_failing,$(SPILL_MESSAGE),$(SPILLING_CASE))
	$(REGISTERS_CASE) > $(REGISTERS_REPORT) 2>&1
	$(call shown_failing,expert_gate_up_16 takes,$(call registers_fit,$(REGISTERS_REPORT)))

# guests_empty proves that the firewall holds with no exception left: every model's MODEL_UNIT_GUESTS_<model> (its
# module.mk) is empty, so no generic unit reaches a model's numbers
guests_left = $(strip $(foreach model,$(MODELS),$(if $(MODEL_UNIT_GUESTS_$(model)),\
    $(model)'s MODEL_UNIT_GUESTS_$(model) still names $(MODEL_UNIT_GUESTS_$(model));)))
.PHONY: guests_empty
guests_empty:
	@$(if $(guests_left),echo "$(guests_left)" >&2; exit 1,echo "guests_empty: $(words $(MODELS)) models, no guest left")

check: lint header_check analysis layering no_models second_model guests_empty host_tests_all \
    python_tests release_audit self_test
	@echo "check passed"
