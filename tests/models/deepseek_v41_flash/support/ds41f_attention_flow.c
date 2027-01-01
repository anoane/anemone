/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_attention_flow: the data flow of a tensor-parallel program's attention (ds41f_attention_flow.h) */
#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "engine/backend/copy_records.h"
#include "engine/library/bf16_linear/dense_linear_records.h"
#include "engine/library/bf16_linear/trunk_mma_records.h"
#include "engine/library/block_scaled_linear/linear_records.h"
#include "engine/library/block_scaled_linear/relaxed_linear_records.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "engine/library/fitq2/fitq2_dense_fast_records.h"
#include "engine/library/fitq2/fitq2_dense_records.h"
#include "engine/library/fitq2/fitq2_moe_records.h"
#include "engine/library/moe/moe_dispatch_records.h"
#include "engine/library/rings/exact_ring_records.h"
#include "engine/library/tensor_parallel/tp_join_records.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_core_records.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_output_records.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_state_records.h"
#include "models/deepseek_v41_flash/hyper_connection/ds41f_hyper_connection_records.h"
#include "models/deepseek_v41_flash/hyper_connection/ds41f_site_front_records.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_scan_records.h"
#include "models/deepseek_v41_flash/linear/ds41f_prefill_math_records.h"
#include "models/deepseek_v41_flash/linear/ds41f_linear_records.h"
#include "models/deepseek_v41_flash/support/ds41f_attention_flow.h"
#include "models/deepseek_v41_flash/support/ds41f_span_names.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_stage.h"
#include "support/host_memory_backend.h"

#define FLOW_GRID_0 UINT32_MAX /* flow_access.rows_at: the launch's grid[0] */
#define FLOW_GRID_1 (UINT32_MAX - 1u) /* and its grid[1] */
#define FLOW_WORKSPACE \
	(UINT32_MAX - 2u) /* a scratch: of the core's arrays every row */
#define FLOW_PACKED_IN_A_ROW 2u /* BF16 rows in a float32 one */
#define FLOW_NO_LAUNCH UINT32_MAX
#define FLOW_NO_ROW UINT32_MAX
#define FLOW_CARRIED \
	32u /* the places not held whose rows are followed at once */
#define FLOW_LAUNCH_ARRAYS 6u /* the most arrays a launch reads and writes */
#define FLOW_EXPERTS_STEM "exl3_tcp_" /* the EXL3 experts of a prompt's chunk */
#define FLOW_SMALL_EXPERTS_STEM \
	"exl3_tc_" /* and those of steps and small chunks */
/* FITQ 2.0's experts, whose records all begin with fitq2_moe_record: the plain launches, a chunk's, those of a tensor
 * split's slices, the PRO's and a step's */
#define FLOW_FITQ2_PLAIN_STEM "fitq2_moe_"
#define FLOW_FITQ2_CHUNK_STEM "fitq2_chunk_"
#define FLOW_FITQ2_SLICE_STEM "fitq2_slice_"
#define FLOW_FITQ2_PRO_STEM "fitq2_pro_"
#define FLOW_FITQ2_STEP_STEM "fitq2_rows_"
/* its dense products: the operands' launch, then the outputs', by the matrix's code */
#define FLOW_FITQ2_DENSE_STEM "fitq2_dense_"
#define FLOW_FITQ2_OPERANDS_STEM "fitq2_dense_operands"
#define FLOW_FITQ2_CODES_STEM "fitq2_dense_fq"
#define FLOW_FITQ2_BYTES_STEM "fitq2_dense_plain8"
#define FLOW_FITQ2_PRODUCTS "fitq2_dense_products"
#define FLOW_CORE_STEM \
	"attention_core_" /* every launch of the core: one record */
#define FLOW_SCORES_STEM "attention_core_scores_"
#define FLOW_VALUES_STEM "attention_core_values_"
#define FLOW_TRUNK_STEM \
	"trunk_mma_" /* the thin forms by their records' sizes; the 64-row form is named whole */
#define FLOW_AT(record, field) ((uint32_t)offsetof(struct record, field))
#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))

/* The arrays' places in flow_arrays that the checks name */
enum flow_held {
	FLOW_HIDDEN = 0,
	FLOW_QUERY_NORMED = 3,
	FLOW_HEADS = 4,
	FLOW_QUERIES = 5,
	FLOW_OUTPUT = 6,
	FLOW_COMPRESSOR_KV = 10,
	FLOW_COMPACT_HEADS = 13,
	FLOW_COMPACT_OUTPUT = 14,
	FLOW_STEP_ROWS = 15, /* not an array: the step rows a launch reads */
	FLOW_CHANGES = 16
};
static const struct flow_array {
	enum ds41f_array array, made_from; /* itself: the hidden rows */
} flow_arrays[DS41F_ATTENTION_FLOW_ARRAYS] = {
	[FLOW_HIDDEN] = { DS41F_ARRAY_HIDDEN, DS41F_ARRAY_HIDDEN },
	{ DS41F_ARRAY_QUERY_RANK, DS41F_ARRAY_HIDDEN },
	{ DS41F_ARRAY_WINDOW_INPUT, DS41F_ARRAY_HIDDEN },
	[FLOW_QUERY_NORMED] = { DS41F_ARRAY_QUERY_NORMED,
				DS41F_ARRAY_QUERY_RANK },
	[FLOW_HEADS] = { DS41F_ARRAY_HEADS, DS41F_ARRAY_QUERY_NORMED },
	[FLOW_QUERIES] = { DS41F_ARRAY_QUERIES, DS41F_ARRAY_HEADS },
	[FLOW_OUTPUT] = { DS41F_ARRAY_ATTENTION_OUTPUT, DS41F_ARRAY_QUERIES },
	{ DS41F_ARRAY_INDEX_HEADS, DS41F_ARRAY_QUERY_NORMED },
	{ DS41F_ARRAY_INDEX_QUERIES, DS41F_ARRAY_INDEX_HEADS },
	{ DS41F_ARRAY_INDEX_WEIGHTS, DS41F_ARRAY_HIDDEN },
	[FLOW_COMPRESSOR_KV] = { DS41F_ARRAY_COMPRESSOR_KV,
				 DS41F_ARRAY_HIDDEN },
	{ DS41F_ARRAY_LATENT, DS41F_ARRAY_COMPRESSOR_KV },
	{ DS41F_ARRAY_KEY_INPUT, DS41F_ARRAY_LATENT },
	/* the stage's compact rows, a rank's heads or its core's output: what was written there last, read once */
	[FLOW_COMPACT_HEADS] = { DS41F_ARRAY_HEADS, DS41F_ARRAY_QUERY_NORMED },
	[FLOW_COMPACT_OUTPUT] = { DS41F_ARRAY_ATTENTION_OUTPUT,
				  DS41F_ARRAY_QUERIES },
};

/* The arrays' bytes a row, of their own table (ds41f_tensors.h) */
#define FLOW_ROW_BYTES(array, row_bytes, fixed_bytes, holder, rows) \
	[DS41F_ARRAY_##array] = (uint64_t)(row_bytes),
static const uint64_t flow_row_bytes[DS41F_ARRAY_COUNT] = { DS41F_ARRAYS(
	FLOW_ROW_BYTES) };
#undef FLOW_ROW_BYTES
#define FLOW_NAME(array, row_bytes, fixed_bytes, holder, rows) \
	[DS41F_ARRAY_##array] = #array,
static const char *const flow_names[DS41F_ARRAY_COUNT] = { DS41F_ARRAYS(
	FLOW_NAME) };
#undef FLOW_NAME

/* The offsets of the kernels' records (functions whose names start with function) that name rows of those arrays, or
 * rows between two kernels in a place not held (a product's operands and partial sums), which are followed from the
 * one to the other. What a launch makes stands behind what it is made of, and a product's outputs behind its partial
 * sums: where it leaves those, it writes no output. */
#define FLOW_COUNTED(record, field) \
	FLOW_AT(record, field), FLOW_AT(record, row_count)
#define FLOW_FRONT(field)                           \
	FLOW_AT(ds41f_site_front_arguments, field), \
		FLOW_AT(ds41f_site_front_arguments, select.row_count)
/* the core in one launch, or its scores, their softmax and its values apart: only what ends it writes the output */
#define FLOW_CORE(function, field, is_write)                               \
	{ function, FLOW_AT(ds41f_attention_core_arguments_record, field), \
	  FLOW_GRID_0, is_write, 0 }
#define FLOW_FITQ2_WORKSPACE(stem)                                           \
	{ stem, FLOW_AT(fitq2_moe_record, workspace_offset), FLOW_WORKSPACE, \
	  true, 0 }
#define FLOW_FITQ2_DENSE(stem, field, is_write)                    \
	{ stem, FLOW_COUNTED(fitq2_dense_record, field), is_write, \
	  sizeof(struct fitq2_dense_record) }
#define FLOW_FITQ2_OUTPUTS(stem)                         \
	FLOW_FITQ2_DENSE(stem, workspace_offset, false), \
		FLOW_FITQ2_DENSE(stem, output_offset, true)
#define FLOW_FITQ2_PAIR(field, is_write)                                  \
	{ FLOW_FITQ2_DENSE_STEM, FLOW_AT(fitq2_dense_pair_record, field), \
	  FLOW_AT(fitq2_dense_pair_record, gate.row_count), is_write,     \
	  sizeof(struct fitq2_dense_pair_record) }
static const struct flow_access {
	const char *function;
	uint32_t offset_at; /* the byte of the offset in the record */
	uint32_t rows_at; /* the byte of the row count, or FLOW_GRID_* */
	bool is_write;
	uint32_t record_bytes; /* 0, or of the function's kernels those whose record has so many bytes */
} flow_accesses[] = {
	{ DS41F_KERNEL_HYPER_MIX_FINISH,
	  FLOW_AT(ds41f_hyper_finish_arguments, hidden_offset), FLOW_GRID_1,
	  true, 0 },
	{ DS41F_KERNEL_SITE_FRONT_STEM, FLOW_FRONT(hidden_offset), true, 0 },
	{ DS41F_KERNEL_SITE_FRONT_STEM, FLOW_FRONT(operands_offset), true, 0 },
	{ DS41F_KERNEL_FFN_FRONT_STEM, FLOW_FRONT(hidden_offset), true, 0 },
	{ DS41F_KERNEL_FFN_FRONT_STEM, FLOW_FRONT(operands_offset), true, 0 },
	{ DS41F_KERNEL_ATTENTION_PREPARE,
	  FLOW_AT(ds41f_attention_prepare_arguments, query_rank_offset),
	  FLOW_GRID_0, false, 0 },
	{ DS41F_KERNEL_ATTENTION_PREPARE,
	  FLOW_AT(ds41f_attention_prepare_arguments, window_input_offset),
	  FLOW_GRID_0, false, 0 },
	{ DS41F_KERNEL_ATTENTION_PREPARE,
	  FLOW_AT(ds41f_attention_prepare_arguments, query_normed_offset),
	  FLOW_GRID_0, true, 0 },
	{ DS41F_KERNEL_ATTENTION_WINDOW,
	  FLOW_AT(ds41f_attention_prepare_arguments, window_input_offset),
	  FLOW_GRID_0, false, 0 },
	{ DS41F_KERNEL_ATTENTION_QUERIES,
	  FLOW_AT(ds41f_attention_queries_arguments, heads_offset), FLOW_GRID_1,
	  false, 0 },
	{ DS41F_KERNEL_ATTENTION_QUERIES,
	  FLOW_AT(ds41f_attention_queries_arguments, index_heads_offset),
	  FLOW_GRID_1, false, 0 },
	{ DS41F_KERNEL_ATTENTION_QUERIES,
	  FLOW_AT(ds41f_attention_queries_arguments, queries_offset),
	  FLOW_GRID_1, true, 0 },
	{ DS41F_KERNEL_ATTENTION_QUERIES,
	  FLOW_AT(ds41f_attention_queries_arguments, index_queries_offset),
	  FLOW_GRID_1, true, 0 },
	{ DS41F_KERNEL_ATTENTION_COMPRESSOR,
	  FLOW_AT(ds41f_attention_compressor_arguments, kv_offset), FLOW_GRID_0,
	  false, 0 },
	{ DS41F_KERNEL_ATTENTION_COMPRESSOR,
	  FLOW_AT(ds41f_attention_compressor_arguments, latent_offset),
	  FLOW_GRID_0, true, 0 },
	{ DS41F_KERNEL_ATTENTION_KEY,
	  FLOW_AT(ds41f_attention_key_arguments, key_input_offset), FLOW_GRID_0,
	  false, 0 },
	{ DS41F_KERNEL_INDEX_SCAN,
	  FLOW_COUNTED(ds41f_index_scan_arguments_record, queries_offset),
	  false, 0 },
	{ DS41F_KERNEL_INDEX_SCAN,
	  FLOW_COUNTED(ds41f_index_scan_arguments_record, weights_offset),
	  false, 0 },
	FLOW_CORE(DS41F_KERNEL_ATTENTION_CORE, queries_offset, false),
	FLOW_CORE(DS41F_KERNEL_ATTENTION_CORE, output_offset, true),
	FLOW_CORE(DS41F_KERNEL_ATTENTION_CORE_BLOCK, queries_offset, false),
	FLOW_CORE(DS41F_KERNEL_ATTENTION_CORE_BLOCK, output_offset, true),
	FLOW_CORE(FLOW_SCORES_STEM, queries_offset, false),
	FLOW_CORE(FLOW_SCORES_STEM, scores_offset, true),
	FLOW_CORE(DS41F_KERNEL_ATTENTION_CORE_SOFTMAX, scores_offset, false),
	FLOW_CORE(DS41F_KERNEL_ATTENTION_CORE_SOFTMAX, scores_offset, true),
	FLOW_CORE(FLOW_VALUES_STEM, scores_offset, false),
	FLOW_CORE(FLOW_VALUES_STEM, output_offset, true),
	FLOW_CORE(DS41F_KERNEL_ATTENTION_CORE_WEIGHTED_VALUES, scores_offset,
		  false),
	FLOW_CORE(DS41F_KERNEL_ATTENTION_CORE_WEIGHTED_VALUES, output_offset,
		  true),
	FLOW_CORE(DS41F_KERNEL_ATTENTION_CORE_RANK_ONLINE, queries_offset,
		  false),
	FLOW_CORE(DS41F_KERNEL_ATTENTION_CORE_RANK_ONLINE, output_offset, true),
	/* The conversion carries the input rows to the next product. */
	{ DS41F_MATH_VALUES, FLOW_AT(ds41f_projection_arguments, input),
	  FLOW_AT(ds41f_projection_arguments, rows), false, 0 },
	{ DS41F_MATH_VALUES, FLOW_AT(ds41f_projection_arguments, converted),
	  FLOW_AT(ds41f_projection_arguments, rows), true, 0 },
	{ DS41F_MATH_PROJECT, FLOW_AT(ds41f_projection_arguments, converted),
	  FLOW_AT(ds41f_projection_arguments, rows), false, 0 },
	{ DS41F_MATH_PROJECT, FLOW_AT(ds41f_projection_arguments, output),
	  FLOW_AT(ds41f_projection_arguments, rows), true, 0 },
	FLOW_CORE(DS41F_KERNEL_ATTENTION_CORE_RANK_SCORES, queries_offset,
		  false),
	FLOW_CORE(DS41F_KERNEL_ATTENTION_CORE_RANK_SCORES, scores_offset, true),
	FLOW_CORE(DS41F_KERNEL_ATTENTION_CORE_RANK_VALUES, scores_offset,
		  false),
	FLOW_CORE(DS41F_KERNEL_ATTENTION_CORE_RANK_VALUES, output_offset, true),
	{ DS41F_KERNEL_ATTENTION_GROUPS_STEM,
	  FLOW_COUNTED(ds41f_attention_groups_arguments, values_offset), false,
	  0 },
	{ KERNEL_DENSE_LINEAR_STEM,
	  FLOW_COUNTED(dense_linear_arguments, rows_offset), false, 0 },
	{ KERNEL_DENSE_LINEAR_STEM,
	  FLOW_COUNTED(dense_linear_arguments, output_offset), true, 0 },
	{ KERNEL_ACTIVATION_QUANTIZE,
	  FLOW_AT(activation_quantize_arguments, values_offset), FLOW_GRID_1,
	  false, 0 },
	{ KERNEL_ACTIVATION_QUANTIZE,
	  FLOW_AT(activation_quantize_arguments, operands_offset), FLOW_GRID_1,
	  true, 0 },
	{ KERNEL_TRUNK_LINEAR_QUANTIZED_STEM,
	  FLOW_COUNTED(trunk_linear_quantized_arguments, operands_offset),
	  false, 0 },
	{ KERNEL_TRUNK_LINEAR_QUANTIZED_STEM,
	  FLOW_COUNTED(trunk_linear_quantized_arguments, output_offset[0]),
	  true, 0 },
	{ KERNEL_TRUNK_LINEAR_QUANTIZED_STEM,
	  FLOW_COUNTED(trunk_linear_quantized_arguments, output_offset[1]),
	  true, 0 },
	{ KERNEL_TRUNK_LINEAR_BFLOAT16_STEM,
	  FLOW_COUNTED(trunk_linear_bfloat16_arguments, values_offset), false,
	  0 },
	{ KERNEL_TRUNK_LINEAR_BFLOAT16_STEM,
	  FLOW_COUNTED(trunk_linear_bfloat16_arguments, output_offset), true,
	  0 },
	{ KERNEL_ORDERED_WIDE_QUANTIZED_SMALL,
	  FLOW_COUNTED(trunk_relaxed_quantized_arguments, operands_offset),
	  false, 0 },
	{ KERNEL_ORDERED_WIDE_QUANTIZED_SMALL,
	  FLOW_COUNTED(trunk_relaxed_quantized_arguments, partials_offset),
	  true, 0 },
	{ KERNEL_ORDERED_WIDE_QUANTIZED_SMALL,
	  FLOW_COUNTED(trunk_relaxed_quantized_arguments, output_offset[0]),
	  true, 0 },
	{ KERNEL_ORDERED_WIDE_QUANTIZED_SMALL,
	  FLOW_COUNTED(trunk_relaxed_quantized_arguments, output_offset[1]),
	  true, 0 },
	{ FLOW_TRUNK_STEM,
	  FLOW_COUNTED(trunk_linear_bfloat16_arguments, values_offset), false,
	  sizeof(struct trunk_linear_bfloat16_arguments) },
	{ FLOW_TRUNK_STEM,
	  FLOW_COUNTED(trunk_linear_bfloat16_arguments, output_offset), true,
	  sizeof(struct trunk_linear_bfloat16_arguments) },
	{ FLOW_TRUNK_STEM,
	  FLOW_AT(trunk_mma_pair_arguments, first.values_offset),
	  FLOW_AT(trunk_mma_pair_arguments, first.row_count), false,
	  sizeof(struct trunk_mma_pair_arguments) },
	{ FLOW_TRUNK_STEM,
	  FLOW_AT(trunk_mma_pair_arguments, first.output_offset),
	  FLOW_AT(trunk_mma_pair_arguments, first.row_count), true,
	  sizeof(struct trunk_mma_pair_arguments) },
	{ FLOW_TRUNK_STEM,
	  FLOW_AT(trunk_mma_pair_arguments, second.values_offset),
	  FLOW_AT(trunk_mma_pair_arguments, second.row_count), false,
	  sizeof(struct trunk_mma_pair_arguments) },
	{ FLOW_TRUNK_STEM,
	  FLOW_AT(trunk_mma_pair_arguments, second.output_offset),
	  FLOW_AT(trunk_mma_pair_arguments, second.row_count), true,
	  sizeof(struct trunk_mma_pair_arguments) },
	{ DS41F_KERNEL_GROUPS_HALF,
	  FLOW_COUNTED(trunk_relaxed_bfloat16_arguments, values_offset), false,
	  0 },
	{ TRUNK_MMA_WIDE_KERNEL,
	  FLOW_COUNTED(trunk_relaxed_bfloat16_arguments, values_offset), false,
	  0 },
	{ TRUNK_MMA_WIDE_KERNEL,
	  FLOW_COUNTED(trunk_relaxed_bfloat16_arguments, partials_offset), true,
	  0 },
	{ TRUNK_MMA_WIDE_KERNEL,
	  FLOW_COUNTED(trunk_relaxed_bfloat16_arguments, output_offset), true,
	  0 },
	{ KERNEL_ORDERED_WIDE_BFLOAT16_SMALL,
	  FLOW_COUNTED(trunk_relaxed_bfloat16_arguments, values_offset), false,
	  0 },
	{ KERNEL_ORDERED_WIDE_BFLOAT16_SMALL,
	  FLOW_COUNTED(trunk_relaxed_bfloat16_arguments, partials_offset), true,
	  0 },
	{ KERNEL_ORDERED_WIDE_BFLOAT16_SMALL,
	  FLOW_COUNTED(trunk_relaxed_bfloat16_arguments, output_offset), true,
	  0 },
	{ DS41F_KERNEL_ORDERED_PAIR,
	  FLOW_AT(trunk_ordered_pair_arguments, second_output_offset),
	  FLOW_AT(trunk_ordered_pair_arguments, first.row_count), true, 0 },
	{ KERNEL_RELAXED_REDUCE,
	  FLOW_COUNTED(trunk_relaxed_reduce_arguments, partials_offset), false,
	  0 },
	{ KERNEL_RELAXED_REDUCE,
	  FLOW_COUNTED(trunk_relaxed_reduce_arguments, output_offset[0]), true,
	  0 },
	{ KERNEL_RELAXED_REDUCE,
	  FLOW_COUNTED(trunk_relaxed_reduce_arguments, output_offset[1]), true,
	  0 },
	{ FLOW_EXPERTS_STEM, FLOW_AT(exl3_tcp_record, workspace_offset),
	  FLOW_WORKSPACE, true, 0 },
	{ FLOW_SMALL_EXPERTS_STEM, FLOW_AT(exl3_tc_record, workspace_offset),
	  FLOW_WORKSPACE, true, sizeof(struct exl3_tc_record) },
	FLOW_FITQ2_WORKSPACE(FLOW_FITQ2_PLAIN_STEM),
	FLOW_FITQ2_WORKSPACE(FLOW_FITQ2_CHUNK_STEM),
	FLOW_FITQ2_WORKSPACE(FLOW_FITQ2_SLICE_STEM),
	FLOW_FITQ2_WORKSPACE(FLOW_FITQ2_PRO_STEM),
	FLOW_FITQ2_WORKSPACE(FLOW_FITQ2_STEP_STEM),
	FLOW_FITQ2_DENSE(FLOW_FITQ2_OPERANDS_STEM, values_offset, false),
	FLOW_FITQ2_DENSE(FLOW_FITQ2_OPERANDS_STEM, workspace_offset, true),
	FLOW_FITQ2_OUTPUTS(FLOW_FITQ2_CODES_STEM),
	FLOW_FITQ2_OUTPUTS(FLOW_FITQ2_BYTES_STEM),
	FLOW_FITQ2_OUTPUTS(FLOW_FITQ2_PRODUCTS),
	FLOW_FITQ2_PAIR(gate.values_offset, false),
	FLOW_FITQ2_PAIR(gate.output_offset, true),
	FLOW_FITQ2_PAIR(up_output_offset, true),
	{ KERNEL_TP2_JOIN, FLOW_COUNTED(tp2_join_arguments, source_offset),
	  false, 0 },
	{ KERNEL_TP2_JOIN, FLOW_COUNTED(tp2_join_arguments, output_offset),
	  true, 0 },
};

/* What the core's one record, and a dense FITQ 2.0 product's, names for its other launches: these neither read nor
 * write it; and a word of a row count and a decoder layer, or of cycles, which can have the value of an array's
 * address */
#define FLOW_IDLE(function, field) \
	{ function, FLOW_AT(ds41f_attention_core_arguments_record, field) }
static const struct flow_idle {
	const char *function;
	uint32_t offset_at;
} flow_idles[] = {
	/* The in-place conversion carries the product's output in the
     * record. Only the next launch accesses it. */
	{ DS41F_KERNEL_GROUPS_HALF,
	  FLOW_AT(trunk_relaxed_bfloat16_arguments, output_offset) },
	/* Expansion touches only weights. Conversion and projection share the record. */
	{ DS41F_MATH_WEIGHTS, FLOW_AT(ds41f_projection_arguments, input) },
	{ DS41F_MATH_WEIGHTS, FLOW_AT(ds41f_projection_arguments, output) },
	{ DS41F_MATH_VALUES, FLOW_AT(ds41f_projection_arguments, output) },
	{ DS41F_MATH_PROJECT, FLOW_AT(ds41f_projection_arguments, input) },
	FLOW_IDLE(FLOW_SCORES_STEM, output_offset),
	FLOW_IDLE(DS41F_KERNEL_ATTENTION_CORE_SOFTMAX, queries_offset),
	FLOW_IDLE(DS41F_KERNEL_ATTENTION_CORE_SOFTMAX, output_offset),
	FLOW_IDLE(FLOW_VALUES_STEM, queries_offset),
	FLOW_IDLE(DS41F_KERNEL_ATTENTION_CORE_WEIGHTED_VALUES, queries_offset),
	FLOW_IDLE(DS41F_KERNEL_ATTENTION_CORE_RANK_SCORES, output_offset),
	FLOW_IDLE(DS41F_KERNEL_ATTENTION_CORE_RANK_VALUES, queries_offset),
	{ FLOW_FITQ2_OPERANDS_STEM,
	  FLOW_AT(fitq2_dense_record, output_offset) },
	{ FLOW_FITQ2_CODES_STEM, FLOW_AT(fitq2_dense_record, values_offset) },
	{ FLOW_FITQ2_BYTES_STEM, FLOW_AT(fitq2_dense_record, values_offset) },
	{ FLOW_FITQ2_PRODUCTS, FLOW_AT(fitq2_dense_record, values_offset) },
	{ KERNEL_ROUTER_WIDE_CONE,
	  FLOW_AT(router_wide_cone_arguments, row_count) },
	{ KERNEL_EXACT_RING, FLOW_AT(exact_ring_arguments, deadline_cycles) },
};

/* The step rows that a launch of these kernels reads begin at its record's step_offset, the first member; the launch's
 * row 0 is the one row_first of them in (row_first_at: its byte in the record, FLOW_NO_ROW for the first). */
static const struct flow_step_rows {
	const char *function;
	uint32_t row_first_at;
} flow_step_rows[] = {
	{ DS41F_KERNEL_ATTENTION_PREPARE, FLOW_NO_ROW },
	{ DS41F_KERNEL_ATTENTION_WINDOW, FLOW_NO_ROW },
	{ DS41F_KERNEL_ATTENTION_COMPRESSOR, FLOW_NO_ROW },
	{ DS41F_KERNEL_ATTENTION_KEY, FLOW_NO_ROW },
	{ FLOW_CORE_STEM,
	  FLOW_AT(ds41f_attention_core_arguments_record, step_row_first) },
	{ DS41F_KERNEL_INDEX_SCAN,
	  FLOW_AT(ds41f_index_scan_arguments_record, row_first) },
};

/* Rows somewhere on the card, each by the hidden row it descends from: 1 + launch * DS41F_ATTENTION_FLOW_MOST_ROWS +
 * row, launch the one that wrote it and row the program's; 0: nobody's */
struct flow_rows {
	uint32_t held; /* the array of flow_arrays they are, or for a place not held were made from */
	uint32_t count, rows[DS41F_ATTENTION_FLOW_MOST_ROWS];
};

/* What a walk over one card's launches knows */
struct flow_card {
	const struct ds41f_plan *plan;
	const struct ds41f_tp2_stage_plan *stage;
	const struct program_card_record *made;
	uint32_t card;
	uint32_t rows[DS41F_ATTENTION_FLOW_ARRAYS]
		     [DS41F_ATTENTION_FLOW_MOST_ROWS];
	uint32_t writers[DS41F_ATTENTION_FLOW_ARRAYS]
			[DS41F_ATTENTION_FLOW_MOST_ROWS];
	struct flow_rows taken
		[FLOW_LAUNCH_ARRAYS]; /* the rows of the arrays that the launch at hand read, or wrote */
	uint32_t taken_count;
	uint64_t carried_offset[FLOW_CARRIED];
	struct flow_rows carried[FLOW_CARRIED];
	uint32_t carried_next;
};
static struct flow_card flow_own;

/* Where an access of a launch lies */
struct flow_place {
	uint32_t held; /* in flow_arrays; DS41F_ATTENTION_FLOW_ARRAYS: a place not held */
	uint32_t first, count;
	uint64_t offset;
};

/* The record's 32-bit word at a byte of it */
static uint32_t flow_word_of(const struct kernel_launch *launch, uint32_t at)
{
	uint32_t word = 0;
	memcpy(&word, launch->argument + at, sizeof(word));
	return word;
}

/* Whether the launch takes the compressor's products packed as BF16 (a source of one row an entry), half the float32
 * row of their array */
static bool flow_is_packed(const struct kernel_launch *launch,
			   const struct flow_access *access)
{
	if (access->record_bytes == sizeof(struct fitq2_dense_record) &&
	    strncmp(access->function, FLOW_FITQ2_DENSE_STEM,
		    strlen(FLOW_FITQ2_DENSE_STEM)) == 0)
		return (flow_word_of(launch,
				     FLOW_AT(fitq2_dense_record, flags)) &
			FITQ2_DENSE_FLOAT32) == 0;
	return strcmp(access->function, DS41F_KERNEL_ATTENTION_COMPRESSOR) ==
			       0 ?
		       flow_word_of(
			       launch,
			       FLOW_AT(ds41f_attention_compressor_arguments,
				       ratio)) == DS41F_DIRECT_RATIO :
		       flow_word_of(launch, FLOW_AT(dense_linear_arguments,
						    output_type)) ==
			       DENSE_BFLOAT16;
}

/* What an access takes the compact rows for: the products write heads there and read the core's output; the queries,
 * the core and the copies between them and the full rows do the reverse. */
static uint32_t flow_compact_of(const struct flow_access *access)
{
	const bool is_product =
		strcmp(access->function, DS41F_KERNEL_ATTENTION_QUERIES) != 0 &&
		strncmp(access->function, FLOW_CORE_STEM,
			strlen(FLOW_CORE_STEM)) != 0 &&
		strcmp(access->function, KERNEL_TP2_JOIN) != 0;
	return is_product == access->is_write ? FLOW_COMPACT_HEADS :
						FLOW_COMPACT_OUTPUT;
}

/* The array of flow_arrays whose rows on the card hold offset, *start_out its start; DS41F_ATTENTION_FLOW_ARRAYS for
 * none; FLOW_COMPACT_HEADS for the compact rows, whatever they hold */
static uint32_t flow_array_at(const struct flow_card *own, uint64_t offset,
			      uint64_t *start_out)
{
	const struct linear_range compact = own->stage->compact;
	for (uint32_t held = 0; held < FLOW_COMPACT_HEADS; held++) {
		const enum ds41f_array array = flow_arrays[held].array;
		*start_out = own->plan->cards[own->card].array_offset[array];
		const uint32_t capacity = own->plan->limits.row_capacity;
		const uint64_t rows =
			own->plan->half_scratch && ds41f_half_array(array) ?
				capacity / DS41F_CHUNK_HALVES :
			array == DS41F_ARRAY_HEADS && own->plan->heads_narrow ?
				ds41f_site_rows(capacity) :
				capacity;
		if (*start_out != PROGRAM_NOWHERE && offset >= *start_out &&
		    offset - *start_out < rows * flow_row_bytes[array])
			return held;
	}
	*start_out = compact.byte_offset;
	return offset >= compact.byte_offset && offset - compact.byte_offset <
							compact.byte_count ?
		       FLOW_COMPACT_HEADS :
		       DS41F_ATTENTION_FLOW_ARRAYS;
}

static struct flow_place flow_place_of(const struct flow_card *own,
				       const struct kernel_launch *launch,
				       const struct flow_access *access)
{
	struct flow_place place = { 0 };
	uint64_t start = 0;
	memcpy(&place.offset, launch->argument + access->offset_at,
	       sizeof(place.offset));
	if (access->rows_at == FLOW_GRID_0 || access->rows_at == FLOW_GRID_1)
		place.count =
			launch->grid[access->rows_at == FLOW_GRID_0 ? 0 : 1];
	else if (access->rows_at != FLOW_WORKSPACE)
		place.count = flow_word_of(launch, access->rows_at);
	if (strncmp(access->function, FLOW_TRUNK_STEM,
		    strlen(FLOW_TRUNK_STEM)) == 0)
		place.count *= launch->grid[1]; /* the launch's row sets */
	place.held = flow_array_at(own, place.offset, &start);
	if (place.held == DS41F_ATTENTION_FLOW_ARRAYS)
		return place;
	const bool is_compact = place.held == FLOW_COMPACT_HEADS;
	const bool is_packed = place.held == FLOW_COMPRESSOR_KV &&
			       flow_is_packed(launch, access);
	const uint64_t row_bytes =
		is_compact ? own->stage->compact.byte_count /
				     own->stage->channel_rows :
			     flow_row_bytes[flow_arrays[place.held].array] /
				     (is_packed ? FLOW_PACKED_IN_A_ROW : 1u);
	place.first = (uint32_t)((place.offset - start) / row_bytes);
	place.held = is_compact ? flow_compact_of(access) : place.held;
	return place;
}

/* The program's row of the launch's row 0 by the step rows it reads; FLOW_NO_ROW: it reads none, or a draft's */
static uint32_t flow_step_row(const struct flow_card *own,
			      const struct kernel_launch *launch,
			      const char *function)
{
	for (uint32_t at = 0; at < COUNT_OF(flow_step_rows); at++) {
		const struct flow_step_rows *const step = &flow_step_rows[at];
		uint64_t offset = 0;
		uint32_t row_first = 0;
		if (strncmp(function, step->function, strlen(step->function)) !=
		    0)
			continue;
		memcpy(&offset, launch->argument, sizeof(offset));
		if (step->row_first_at != FLOW_NO_ROW)
			row_first = flow_word_of(launch, step->row_first_at);
		if (offset == own->made->step_offset)
			return row_first;
		for (uint32_t view = 0; view < own->made->view_count; view++) {
			if (own->made->views[view].block_offset == offset)
				return own->made->views[view].first_row +
				       row_first;
		}
		return FLOW_NO_ROW;
	}
	return FLOW_NO_ROW;
}

/* The rows of a place as they are, kept for what the launch makes of them; NULL: rows of a place not held that no array
 * held went into, or more rows than there can be */
static const struct flow_rows *flow_take(struct flow_card *own,
					 const struct flow_place *place)
{
	const struct flow_rows *from = NULL;
	struct flow_rows *const read = &own->taken[own->taken_count];
	if (place->count > DS41F_ATTENTION_FLOW_MOST_ROWS ||
	    place->first > DS41F_ATTENTION_FLOW_MOST_ROWS - place->count ||
	    own->taken_count == FLOW_LAUNCH_ARRAYS)
		return NULL;
	for (uint32_t slot = 0;
	     place->held == DS41F_ATTENTION_FLOW_ARRAYS && slot < FLOW_CARRIED;
	     slot++) {
		if (own->carried[slot].count >= place->count &&
		    own->carried_offset[slot] == place->offset)
			from = &own->carried[slot];
	}
	if (place->held == DS41F_ATTENTION_FLOW_ARRAYS && from == NULL)
		return NULL;
	read->held = from != NULL ? from->held : place->held;
	read->count = place->count;
	memcpy(read->rows,
	       from != NULL ? from->rows :
			      &own->rows[place->held][place->first],
	       place->count * sizeof(read->rows[0]));
	own->taken_count++;
	return read;
}

/* Whether the rows read are the program's rows from row on, of the hidden rows there now. A slab's launch takes 8 rows
 * where the program's or the draft's last slab has fewer: those behind its first may be nobody's. */
static bool flow_read_holds(const struct flow_card *own,
			    const struct flow_rows *read, uint32_t row)
{
	for (uint32_t at = 0; at < read->count; at++) {
		const uint32_t hidden = read->rows[at];
		if (hidden == 0)
			return at != 0 && read->count == LINEAR_MAXIMUM_ROWS;
		if ((hidden - 1u) % DS41F_ATTENTION_FLOW_MOST_ROWS !=
			    row + at ||
		    own->rows[FLOW_HIDDEN][row + at] != hidden)
			return false;
	}
	return read->count != 0;
}

/* The rows that launch index writes to a place: hidden rows of its own, or those of what it took last of the array that
 * the place's is made from or copied from (nobody's, if it took none). */
static void flow_write(struct flow_card *own, const struct flow_place *place,
		       uint32_t index)
{
	const bool is_held = place->held != DS41F_ATTENTION_FLOW_ARRAYS;
	const struct flow_rows *from = NULL;
	struct flow_rows *to = NULL;
	for (uint32_t at = 0; at < own->taken_count; at++) {
		const struct flow_rows *const taken = &own->taken[at];
		const enum ds41f_array array = flow_arrays[taken->held].array;
		/* a place not held carries the array its rows were made from */
		if (!is_held || array == flow_arrays[place->held].made_from ||
		    array == flow_arrays[place->held].array)
			from = taken;
	}
	if (place->count > DS41F_ATTENTION_FLOW_MOST_ROWS ||
	    place->first > DS41F_ATTENTION_FLOW_MOST_ROWS - place->count)
		return;
	if (!is_held) {
		uint32_t slot = 0;
		while (slot < FLOW_CARRIED &&
		       own->carried_offset[slot] != place->offset)
			slot++;
		if (slot == FLOW_CARRIED)
			slot = own->carried_next++ % FLOW_CARRIED;
		to = &own->carried[slot];
		own->carried_offset[slot] = place->offset;
		to->count = 0;
		if (from != NULL) {
			to->held = from->held;
			to->count = from->count < place->count ? from->count :
								 place->count;
			memcpy(to->rows, from->rows,
			       to->count * sizeof(to->rows[0]));
		}
		return;
	}
	for (uint32_t at = 0; at < place->count; at++) {
		const uint32_t row = place->first + at;
		own->rows[place->held][row] =
			place->held == FLOW_HIDDEN ?
				1u + index * DS41F_ATTENTION_FLOW_MOST_ROWS +
					row :
			from != NULL && at < from->count ? from->rows[at] :
							   0;
		own->writers[place->held][row] = index;
		if (place->held == FLOW_COMPACT_HEADS ||
		    place->held == FLOW_COMPACT_OUTPUT)
			own->rows[place->held == FLOW_COMPACT_HEADS ?
					  FLOW_COMPACT_OUTPUT :
					  FLOW_COMPACT_HEADS][row] = 0;
	}
}

/* A walk's change to the program: launch leaves out its write of held, or (held FLOW_STEP_ROWS) reads the step's rows
 * one further on */
struct flow_change {
	uint32_t launch, held;
};
static const struct flow_change flow_as_made = { FLOW_NO_LAUNCH, 0 };

/* What flow_walk found of one card's launches */
struct flow_found {
	uint32_t reads
		[DS41F_ATTENTION_FLOW_ARRAYS]; /* the launches that read each array */
	uint32_t wrong;
	uint32_t first_launch, first_held; /* of the first wrong read */
	uint32_t last[FLOW_CHANGES]; /* of each array the launch whose rows its last read takes (a draft's context
				      * commit writes a qr that nothing reads), and the last to read step rows; or
				      * FLOW_NO_LAUNCH */
	uint32_t unknown,
		unknown_held; /* the launches that name an array held where the table has none, the first's */
	uint32_t misjudged; /* the cone's launches that flow_cone_is_judged refuses */
	char first_function[TEST_HOST_MEMORY_BACKEND_FUNCTION_NAME_CAPACITY],
		unknown_function[TEST_HOST_MEMORY_BACKEND_FUNCTION_NAME_CAPACITY];
};

static void flow_wrong_note(struct flow_found *found, uint32_t index,
			    uint32_t held, const char *function)
{
	if (found->wrong++ != 0)
		return;
	found->first_launch = index;
	found->first_held = held;
	(void)snprintf(found->first_function, sizeof(found->first_function),
		       "%s", function);
}

/* One access of launch index; row: the program's row of the launch's row 0, or FLOW_NO_ROW until a read names it */
static void flow_access_take(struct flow_card *own,
			     const struct flow_place *place, bool is_write,
			     uint32_t index, const char *function,
			     uint32_t *row, struct flow_found *found)
{
	const bool is_held = place->held != DS41F_ATTENTION_FLOW_ARRAYS;
	const bool is_stepped = *row != FLOW_NO_ROW && own->taken_count == 0;
	if (is_write) {
		flow_write(own, place, index);
		if (is_held)
			(void)flow_take(own, place);
		return;
	}
	const struct flow_rows *const read = flow_take(own, place);
	if (is_stepped && (is_held || read != NULL))
		found->last[FLOW_STEP_ROWS] = index;
	if (!is_held) {
		/* the core's scores, against the step rows that its values take; rows that nothing held went into are
		 * nobody's in what the launch makes of them */
		if (is_stepped && read != NULL &&
		    !flow_read_holds(own, read, *row))
			flow_wrong_note(found, index, FLOW_QUERIES, function);
		return;
	}
	found->reads[place->held]++;
	if (read != NULL && (place->held == FLOW_COMPACT_HEADS ||
			     place->held == FLOW_COMPACT_OUTPUT))
		memset(&own->rows[place->held][place->first], 0,
		       place->count * sizeof(own->rows[0][0]));
	if (read != NULL && read->count != 0 && read->rows[0] != 0 &&
	    *row == FLOW_NO_ROW)
		*row = (read->rows[0] - 1u) % DS41F_ATTENTION_FLOW_MOST_ROWS;
	if (read != NULL && flow_read_holds(own, read, *row)) {
		found->last[place->held] =
			own->writers[place->held][place->first];
		return;
	}
	flow_wrong_note(found, index, place->held, function);
}

static bool flow_is_of(const struct flow_access *access,
		       const struct test_host_memory_backend_kernel *kernel)
{
	return strncmp(kernel->function_name, access->function,
		       strlen(access->function)) == 0 &&
	       (access->record_bytes == 0 ||
		access->record_bytes == kernel->argument_byte_count);
}

/* A word of a record that two counts share (an input's size and 12 rows, 12 << 32), which can have the value of an
 * array's address: no launch names a place with so small a low half, but for one array in 65,536 */
static bool flow_is_counts(uint64_t word)
{
	return word > UINT32_MAX && (uint32_t)word <= UINT16_MAX;
}

/* The array held that the launch's record names where the table has no access of its kernel, but for the hidden rows,
 * which the experts and the head read too; DS41F_ATTENTION_FLOW_ARRAYS for none */
static uint32_t
flow_unknown_of(const struct flow_card *own, const struct kernel_launch *launch,
		const struct test_host_memory_backend_kernel *kernel)
{
	for (uint32_t at = 0;
	     at + sizeof(uint64_t) <= kernel->argument_byte_count;
	     at += (uint32_t)sizeof(uint64_t)) {
		uint64_t word = 0, start = 0;
		memcpy(&word, launch->argument + at, sizeof(word));
		bool is_known = flow_is_counts(word);
		const uint32_t held = flow_array_at(own, word, &start);
		for (uint32_t access = 0;
		     access < COUNT_OF(flow_accesses) && !is_known; access++)
			is_known = flow_accesses[access].offset_at == at &&
				   flow_is_of(&flow_accesses[access], kernel);
		for (uint32_t idle = 0;
		     idle < COUNT_OF(flow_idles) && !is_known; idle++)
			is_known = flow_idles[idle].offset_at == at &&
				   strncmp(kernel->function_name,
					   flow_idles[idle].function,
					   strlen(flow_idles[idle].function)) ==
					   0;
		if (!is_known && held != FLOW_HIDDEN &&
		    held != DS41F_ATTENTION_FLOW_ARRAYS)
			return held;
	}
	return DS41F_ATTENTION_FLOW_ARRAYS;
}

/* Whether the rule above judges the cone's record by its places, with the address of the heads in one word after the
 * other: its picks and its step rows there are found, its row count and layer of that value are not */
static bool
flow_cone_is_judged(const struct flow_card *own,
		    const struct kernel_launch *launch,
		    const struct test_host_memory_backend_kernel *kernel)
{
	static const uint32_t places[] = {
		FLOW_AT(router_wide_cone_arguments, picks_offset),
		FLOW_AT(router_wide_cone_arguments, step_offset),
		FLOW_AT(router_wide_cone_arguments, row_count)
	};
	const uint64_t heads =
		own->plan->cards[own->card].array_offset[DS41F_ARRAY_HEADS];
	bool is_judged = true;
	for (uint32_t at = 0; at < COUNT_OF(places) && heads != PROGRAM_NOWHERE;
	     at++) {
		struct kernel_launch planted = *launch;
		memcpy(planted.argument + places[at], &heads, sizeof(heads));
		const bool is_place =
			places[at] !=
			FLOW_AT(router_wide_cone_arguments, row_count);
		is_judged = is_judged &&
			    flow_unknown_of(own, &planted, kernel) ==
				    (is_place ? (uint32_t)FLOW_HEADS :
						DS41F_ATTENTION_FLOW_ARRAYS);
	}
	return is_judged;
}

/* Fixed shapes keep the general kernel's record and its reads and writes. The reduction's name
 * starts with the product's stem too. */
static const char *
flow_record_name(const struct test_host_memory_backend_kernel *kernel)
{
	const char *const name = kernel->function_name;
	if (kernel->argument_byte_count ==
		    TRUNK_RELAXED_QUANTIZED_ARGUMENT_BYTES &&
	    (strcmp(name, DS41F_KERNEL_DRAFT_TILE_QKV) == 0 ||
	     strcmp(name, DS41F_KERNEL_DRAFT_TILE_WO_B) == 0))
		return KERNEL_ORDERED_WIDE_QUANTIZED_SMALL;
	if (kernel->argument_byte_count ==
		    TRUNK_RELAXED_REDUCE_ARGUMENT_BYTES &&
	    strncmp(name, TRUNK_MMA_RUN_REDUCE_STEM,
		    strlen(TRUNK_MMA_RUN_REDUCE_STEM)) == 0)
		return KERNEL_RELAXED_REDUCE;
	if (kernel->argument_byte_count ==
		    TRUNK_RELAXED_BFLOAT16_ARGUMENT_BYTES &&
	    strncmp(name, TRUNK_MMA_RUN_STEM, strlen(TRUNK_MMA_RUN_STEM)) == 0)
		return TRUNK_MMA_WIDE_KERNEL;
	if (kernel->argument_byte_count ==
		    sizeof(struct trunk_ordered_pair_arguments) &&
	    strcmp(name, DS41F_KERNEL_PAIR_PRODUCT) == 0)
		return DS41F_KERNEL_ORDERED_PAIR;
	if (kernel->argument_byte_count ==
		    TRUNK_RELAXED_BFLOAT16_ARGUMENT_BYTES &&
	    (strcmp(name, DS41F_KERNEL_RANK_QUERY) == 0 ||
	     strcmp(name, DS41F_KERNEL_RANK_OUTPUT) == 0 ||
	     strcmp(name, DS41F_KERNEL_QUERY_PRODUCT) == 0 ||
	     strcmp(name, DS41F_KERNEL_GROUPS_PRODUCT) == 0))
		return KERNEL_ORDERED_WIDE_BFLOAT16_SMALL;
	return ds41f_test_usual_name(name);
}

/* The reads of the card's launches that find rows of another hidden row (the header's contract), with one change. */
static void flow_walk(const struct execution_program *program,
		      const struct ds41f_plan *plan,
		      const struct ds41f_tp2_stage_plan *stage, uint32_t card,
		      struct flow_change change, struct flow_found *found)
{
	struct flow_card *const own = &flow_own;
	memset(own, 0, sizeof(*own));
	own->plan = plan;
	own->stage = stage;
	own->made = &program->cards[card];
	own->card = card;
	memset(found, 0, sizeof(*found));
	for (uint32_t held = 0; held < FLOW_CHANGES; held++)
		found->last[held] = FLOW_NO_LAUNCH;
	for (uint32_t index = 0; index < own->made->launch_count; index++) {
		const struct kernel_launch *const launch =
			&own->made->launches[index];
		struct test_host_memory_backend_kernel prepared, kernel;
		struct exchange_copy_arguments copy;
		uint64_t start = 0;
		memcpy(&copy, launch->argument, sizeof(copy));
		if (launch->kernel == BACKEND_COPY &&
		    flow_array_at(own, copy.source.offset, &start) ==
			    FLOW_COMPRESSOR_KV)
			memcpy(own->rows[FLOW_COMPRESSOR_KV],
			       own->rows[FLOW_HIDDEN],
			       sizeof(own->rows[FLOW_HIDDEN]));
		if (!test_host_memory_backend_kernel_of(card, launch->kernel,
							&prepared))
			continue;
		kernel = prepared;
		(void)snprintf(kernel.function_name,
			       sizeof(kernel.function_name), "%s",
			       flow_record_name(&prepared));
		uint32_t row = flow_step_row(own, launch, kernel.function_name);
		if (row != FLOW_NO_ROW) {
			row += change.launch == index &&
					       change.held == FLOW_STEP_ROWS ?
				       1u :
				       0u;
		}
		own->taken_count = 0;
		bool has_partials = false;
		const uint32_t unknown =
			change.launch == FLOW_NO_LAUNCH ?
				flow_unknown_of(own, launch, &kernel) :
				DS41F_ATTENTION_FLOW_ARRAYS;
		if (change.launch == FLOW_NO_LAUNCH &&
		    strcmp(kernel.function_name, KERNEL_ROUTER_WIDE_CONE) ==
			    0 &&
		    !flow_cone_is_judged(own, launch, &kernel))
			found->misjudged++;
		if (unknown != DS41F_ATTENTION_FLOW_ARRAYS &&
		    found->unknown++ == 0) {
			found->unknown_held = unknown;
			(void)snprintf(found->unknown_function,
				       sizeof(found->unknown_function), "%s",
				       kernel.function_name);
		}
		for (uint32_t at = 0; at < COUNT_OF(flow_accesses); at++) {
			const struct flow_access *const access =
				&flow_accesses[at];
			if (!flow_is_of(access, &kernel))
				continue;
			const struct flow_place place =
				flow_place_of(own, launch, access);
			if (place.offset == 0 || /* the record has none */
			    (access->is_write &&
			     (has_partials || (change.launch == index &&
					       change.held == place.held))))
				continue;
			if (access->rows_at == FLOW_WORKSPACE) {
				if (place.held >= FLOW_HEADS &&
				    place.held <= FLOW_OUTPUT)
					memset(own->rows[FLOW_HEADS], 0,
					       (FLOW_OUTPUT - FLOW_HEADS + 1u) *
						       sizeof(own->rows[0]));
				continue;
			}
			has_partials = access->is_write &&
				       place.held ==
					       DS41F_ATTENTION_FLOW_ARRAYS;
			flow_access_take(own, &place, access->is_write, index,
					 kernel.function_name, &row, found);
		}
	}
}

/* The changes that each card's program is walked again with, each of which must make a read wrong */
static const struct flow_control {
	uint32_t held;
	const char *what;
} flow_controls[] = {
	{ FLOW_QUERY_NORMED, "the last write of qr that is read" },
	{ FLOW_COMPACT_HEADS, "the last compact heads that are read" },
	{ FLOW_COMPACT_OUTPUT,
	  "the last compact rows of the core's output that are read" },
	{ FLOW_STEP_ROWS,
	  "the right step rows of the last launch that takes any" },
};

uint32_t
ds41f_attention_flow_failures(const struct execution_program *program,
			      const struct ds41f_plan *const *views,
			      const struct ds41f_tp2_stage_plan *const *stages,
			      const char *title,
			      struct ds41f_attention_flow_totals *totals)
{
	uint32_t failures = 0, checked = 0;
	for (uint32_t card = 0; card < program->card_count; card++) {
		struct flow_found own, altered;
		flow_walk(program, views[card], stages[card], card,
			  flow_as_made, &own);
		if (own.wrong != 0) {
			(void)fprintf(
				stderr,
				"%s: card %" PRIu32 ": %" PRIu32
				" reads of the attention's arrays find rows of a layer before, of another row or of "
				"none, first launch %" PRIu32
				" (%s), array %s%s\n",
				title, card, own.wrong, own.first_launch,
				own.first_function,
				flow_names[flow_arrays[own.first_held].array],
				own.first_held < FLOW_COMPACT_HEADS ?
					"" :
					" (compact)");
			failures++;
		}
		if (own.unknown != 0) {
			(void)fprintf(
				stderr,
				"%s: card %" PRIu32 ": %" PRIu32
				" launches name the attention's arrays where the data flow's table knows none, the "
				"first %s, array %s\n",
				title, card, own.unknown, own.unknown_function,
				flow_names[flow_arrays[own.unknown_held].array]);
			failures++;
		}
		if (own.misjudged != 0) {
			(void)fprintf(
				stderr,
				"%s: card %" PRIu32 ": %" PRIu32
				" launches of the cone with the heads' address planted in a word are judged wrong\n",
				title, card, own.misjudged);
			failures++;
		}
		if (own.last[FLOW_QUERY_NORMED] == FLOW_NO_LAUNCH) {
			/* a card without a layer in this program; one whose core reads queries has a kernel that
			 * the table does not know */
			if (own.reads[FLOW_QUERIES] != 0) {
				(void)fprintf(
					stderr,
					"%s: card %" PRIu32
					": its core reads queries, and no read of qr is known\n",
					title, card);
				failures++;
			}
			continue;
		}
		checked++;
		for (uint32_t held = 0; held < DS41F_ATTENTION_FLOW_ARRAYS;
		     held++)
			totals->reads[held] += own.reads[held];
		for (uint32_t at = 0; at < COUNT_OF(flow_controls); at++) {
			const struct flow_change change = {
				own.last[flow_controls[at].held],
				flow_controls[at].held
			};
			if (change.launch == FLOW_NO_LAUNCH)
				continue;
			flow_walk(program, views[card], stages[card], card,
				  change, &altered);
			totals->altered += altered.wrong;
			if (altered.wrong != 0)
				continue;
			(void)fprintf(stderr,
				      "%s: card %" PRIu32
				      ": without %s, no read is found wrong\n",
				      title, card, flow_controls[at].what);
			failures++;
		}
	}
	if (checked == 0) {
		(void)fprintf(
			stderr,
			"%s: no card runs an attention: nothing was checked\n",
			title);
		failures++;
	}
	return failures;
}
