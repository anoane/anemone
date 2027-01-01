# SPDX-License-Identifier: AGPL-3.0-or-later
# source/models/deepseek_v41_flash/: DeepSeek-V4.1-Flash.
# One module with its part folders. What the layout cannot say: the modules it may include, its prefix, words,
# tensor patterns and distinct facts (the lints), and its kernels' build classes, required traps and
# register-checked instances, which the root Makefile gathers.
models/deepseek_v41_flash_REQUIRES := common engine/backend engine/topology engine/program engine/formats/weights \
    engine/formats/digest engine/formats/pack engine/formats/exl3 engine/formats/snapshot engine/library engine/library/block_scaled_linear \
    engine/library/bf16_linear engine/library/exl3 engine/library/fitq2 engine/library/moe engine/library/collectives engine/library/rings \
    engine/library/wire_codecs engine/library/tensor_parallel engine/library/sampling engine/storage engine/storage/io \
    engine/storage/load engine/engram engine/input/tokenizer engine/input/image models
MODEL_PREFIX_deepseek_v41_flash := ds41f
# the firewall's unit macro: the root Makefile defines it for the model's objects alone, and its numbers' header
# (ds41f_geometry.h) refuses a unit without it
MODEL_UNIT_DEFINE_deepseek_v41_flash := DS41F_UNIT
# the generic units and headers that still reach its numbers (the check cases a goal compiles among them), which
# define it too until each no longer does
MODEL_UNIT_GUESTS_deepseek_v41_flash :=
# its quality cases (tools/development.mk's QUALITY_CASE_RULE): failure-injection programs of the model's units,
# built in debug with the model only and run by quality_regressions, each program named without the prefix
MODEL_QUALITY_CASES_deepseek_v41_flash := tests/models/deepseek_v41_flash/quality/ds41f_exl3_allocation.c \
    tests/models/deepseek_v41_flash/quality/ds41f_router_failure.c
PROMPT_FORMATS_deepseek_v41_flash := ds41f_prompt_format_v41_1017
PRETOKENIZERS_deepseek_v41_flash := ds41f_pretokenizer_kind_0
# its host tests' vision fixtures (the root Makefile's host_test_fixtures)
HOST_TEST_FIXTURE_WRITER_deepseek_v41_flash := tools/models/deepseek_v41_flash/vision/write_host_fixtures.c
HOST_TEST_FIXTURE_FOLDER_deepseek_v41_flash := tools/models/deepseek_v41_flash/vision/fixtures
MODEL_WORDS_deepseek_v41_flash := deepseek ds41f dspark dsml v41
MODEL_TENSOR_PATTERNS_deepseek_v41_flash := layers\.[0-9]+\.ffn\.experts markov_head confidence_head hc_attn hc_ffn \
    tid2eid mtp\.[0-9] attn\.wq_a attn\.wkv
MODEL_DISTINCT_FACTS_deepseek_v41_flash := 5120 2304 129280 129264 128799 15360 5376 2414 3968
NATIVE_KERNEL_SOURCES += source/models/deepseek_v41_flash/attention/ds41f_attention_core.cu
NATIVE_KERNEL_SOURCES += source/models/deepseek_v41_flash/attention/ds41f_attention_output.cu
REGISTER_CHECKED_INSTANCES += attention_(groups|projection)
# the shared join (hyper_connection/ds41f_shared_join.cu): the trunk's product fused with the join, built as the trunk
# is (class 120 native too), its instances checked as the trunk's
NATIVE_KERNEL_SOURCES += source/models/deepseek_v41_flash/hyper_connection/ds41f_shared_join.cu
REGISTER_CHECKED_INSTANCES += expert_shared_join
WIDE_SLICE_INSTANCES += attention_groups
REQUIRED_TRAPS_ds41f_index_scan := ds41f_index_ring_entry
REQUIRED_TRAPS_ds41f_index_scan_native := ds41f_index_ring_entry
REQUIRED_TRAPS_ds41f_draft_share := draft_share_wait
REQUIRED_TRAPS_ds41f_sum_card := sum_wait sum_arrive
# the TP exchange instance (tensor_parallel/ds41f_tp_exchange.cu): its body's required traps
REQUIRED_TRAPS_ds41f_tp_exchange = $(TP_EXCHANGE_REQUIRED_TRAPS)
SM_80_ONLY_KERNEL_SOURCES += source/models/deepseek_v41_flash/tensor_parallel/ds41f_tp_row_fold.cu
# the relaxed trunk instance (linear/ds41f_trunk_relaxed.cu) uses class 80's operands, as its body
SM_80_ONLY_KERNEL_SOURCES += source/models/deepseek_v41_flash/linear/ds41f_trunk_relaxed.cu
SM_80_ONLY_KERNEL_SOURCES += source/models/deepseek_v41_flash/linear/ds41f_prefill_math.cu
# the EXL3 tensor-core MoE instances (moe/ds41f_exl3_tc.cu, its keep-pairs twins moe/ds41f_exl3_tc_keep.cu,
# moe/ds41f_exl3_tcp.cu, and the operands of both at FITQ's 1,024-wide input rotation, _h1024.cu), sm_80 only as their bodies; the prefill body's required traps
SM_80_ONLY_KERNEL_SOURCES += source/models/deepseek_v41_flash/moe/ds41f_exl3_tc.cu
SM_80_ONLY_KERNEL_SOURCES += source/models/deepseek_v41_flash/moe/ds41f_exl3_tc_keep.cu
SM_80_ONLY_KERNEL_SOURCES += source/models/deepseek_v41_flash/moe/ds41f_exl3_tcp.cu
SM_80_ONLY_KERNEL_SOURCES += source/models/deepseek_v41_flash/moe/ds41f_exl3_tc_h1024.cu
SM_80_ONLY_KERNEL_SOURCES += source/models/deepseek_v41_flash/moe/ds41f_exl3_tcp_h1024.cu
REQUIRED_TRAPS_ds41f_exl3_tcp = $(EXL3_TCP_REQUIRED_TRAPS)
NATIVE_KERNEL_SOURCES += source/models/deepseek_v41_flash/indexer/ds41f_index_scan.cu
# the FITQ 2.0 launches: a code that is not among a kernel's own stops it (the program build gives it none)
REQUIRED_TRAPS_ds41f_fitq2_moe := fitq2_rows_digit_down fitq2_rows_digit_gate fitq2_rows_digit_quarter_down \
    fitq2_rows_digit_quarter_gate fitq2_rows_digit_short_down fitq2_rows_down fitq2_rows_gate \
    fitq2_rows_quarter_down fitq2_rows_quarter_gate fitq2_rows_short_down fitq2_rows_wide_down fitq2_rows_wide_gate \
    fitq2_rows_wide_short_down
REQUIRED_TRAPS_ds41f_fitq2_chunk_down := fitq2_pro_down fitq2_pro_down_low fitq2_pro_down_narrow fitq2_pro_down_wide \
    fitq2_pro_gate_up fitq2_pro_gate_up_low fitq2_pro_gate_up_narrow fitq2_pro_gate_up_wide
