/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_attention_core.c: the launch of the attention core, prepared from a description. Contract:
 * ds41f_attention_core.h; the kernel, its record and its launch: ds41f_attention_core_records.h.
 *
 *   - The counts are checked first, then the ranges (prepare_checks.h), then the launch is filled. Nothing is written
 *     before every check has passed, and each check that fails writes the one error line of the refusal.
 *   - The order picks the kernels: the fixed order's one launch, the reference order's two (its scores, then its
 *     softmax and values) or three (the softmax apart, once a row), every launch of the same record but
 *     heads_per_block (ds41f_attention_core_records.h).
 *   - A byte count here cannot pass 64 bits: rows are at most 8, a context at most 16,384 tokens, sessions fewer
 *     than 2^32 (asserted below).
 */
#include "ds41f_attention_core.h"

#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include "common/hooks.h"
#include "engine/library/prepare_checks.h"

#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))
#define RANGES_OF_THE_POOL 2u /* the pool and the selection */
#define RANGES_OF_EVERY_LAUNCH 6u
#define HEADS_STEP 2u /* the heads of a block go by powers of 2 */
/* the block core's rows a launch: a BATCH step's (a batched draft's whole rows, --batch_draft_wide=3); each block, a
 * session's run of consecutive positions, a draft's R rows (STEP_DRAFT_MOST at most) */
#define BLOCK_MOST_ROWS 64u
#define VALUE_TILES_FROM_ROWS 4u /* class 80's value blocks of 16 heads */
#define CLASS_120_SCORE_TILES_MOST \
	2u /* in the forms of class 120: its 99 KiB a block */
#define SOFTMAX_HEADS                         \
	(DS41F_ATTENTION_CORE_SOFTMAX_TILES * \
	 DS41F_ATTENTION_CORE_HEADS_PER_BLOCK) /* of the softmax's block, once a row */
#define WEIGHTED_HEADS_MOST                         \
	(DS41F_ATTENTION_CORE_WEIGHTED_TILES_MOST * \
	 DS41F_ATTENTION_CORE_HEADS_PER_BLOCK)
#define SINKS_BYTES ((uint64_t)DS41F_HEADS_VALUE * sizeof(float))
#define USE_BYTES                             \
	((uint64_t)DS41F_ROTATION_ROW_BYTES / \
	 DS41F_ROTATION_USES) /* of one use */

_Static_assert(
	(uint64_t)DS41F_CONTEXT_MOST *DS41F_STATE_ROW_BYTES <= UINT32_MAX &&
		DS41F_RING_SESSION_BYTES <= UINT32_MAX,
	"a session's pool and ring times 2^32 sessions stay below 2^64 bytes");
_Static_assert(DS41F_ATTENTION_CORE_ARGUMENT_BYTES <= LAUNCH_ARGUMENT_BYTES,
	       "the record fits the argument of a launch");

/* The heads of class 120's value blocks in the exact profile by the program's rows (measured: 1 at a row, then the
 * fewest blocks that keep the PRO's 188 multiprocessors fed). */
static const uint32_t exact_value_heads[LINEAR_MAXIMUM_ROWS + 1u] = {
	1u, 1u, 2u, 4u, 4u, 2u, 2u, 2u, 2u
};

/* The most heads, at most wanted and halving from it, that divide head_count (a multiple of 8). */
static uint32_t most_heads_dividing(uint32_t wanted, uint32_t head_count)
{
	uint32_t heads = wanted;
	while (head_count % heads != 0) {
		heads /= HEADS_STEP;
	}
	return heads;
}

/* One kernel of the file into handle_out, or its status behind the error line that names it. */
MUST_CHECK static result_status
kernel_prepare(const struct backend_operations *backend,
	       struct device_card *card, const char *file_name,
	       const char *function_name, uint32_t *handle_out)
{
	const result_status status = backend->kernel_prepare(
		card, file_name, function_name, DS41F_ATTENTION_CORE_ARGUMENT_BYTES,
		handle_out);
	if (status != STATUS_OK) {
		LOG_ERROR(
			"the kernels of the attention core: %s of %s is not prepared: %s",
			function_name, file_name, status_text(status));
	}
	return status;
}

result_status ds41f_attention_core_kernels_prepare(
	const struct backend_operations *backend, struct device_card *card,
	uint32_t arithmetic_class, struct ds41f_attention_core_kernels *kernels_out)
{
	const char *const file_name =
		arithmetic_class == ARITHMETIC_CLASS_SM_120_NATIVE ?
			DS41F_MODULE_ATTENTION_CORE_NATIVE :
			DS41F_MODULE_ATTENTION_CORE;
	struct ds41f_attention_core_kernels kernels = {
		BACKEND_NO_KERNEL, BACKEND_NO_KERNEL, BACKEND_NO_KERNEL,
		BACKEND_NO_KERNEL, BACKEND_NO_KERNEL, BACKEND_NO_KERNEL,
		BACKEND_NO_KERNEL, BACKEND_NO_KERNEL, BACKEND_NO_KERNEL,
		BACKEND_NO_KERNEL, BACKEND_NO_KERNEL, BACKEND_NO_KERNEL,
		BACKEND_NO_KERNEL, BACKEND_NO_KERNEL
	};
	if (backend == NULL || backend->kernel_prepare == NULL ||
	    card == NULL || kernels_out == NULL) {
		LOG_ERROR(
			"the kernels of the attention core: a missing argument");
		return STATUS_INVALID_ARGUMENT;
	}
	result_status status = kernel_prepare(backend, card, file_name,
					      DS41F_KERNEL_ATTENTION_CORE,
					      &kernels.attention_core);
	if (status == STATUS_OK) {
		status = kernel_prepare(backend, card, file_name,
					DS41F_KERNEL_ATTENTION_CORE_SCORES,
					&kernels.attention_core_scores);
	}
	if (status == STATUS_OK) {
		status = kernel_prepare(backend, card, file_name,
					DS41F_KERNEL_ATTENTION_CORE_VALUES,
					&kernels.attention_core_values);
	}
	const bool softmax_once = arithmetic_class == ARITHMETIC_CLASS_SM_80;
	if (status == STATUS_OK && softmax_once) {
		status = kernel_prepare(backend, card, file_name,
					DS41F_KERNEL_ATTENTION_CORE_SOFTMAX,
					&kernels.attention_core_softmax);
	}
	if (status == STATUS_OK && softmax_once) {
		status = kernel_prepare(
			backend, card, file_name,
			DS41F_KERNEL_ATTENTION_CORE_WEIGHTED_VALUES,
			&kernels.attention_core_weighted_values);
	}
	if (status == STATUS_OK && softmax_once) {
		status = kernel_prepare(backend, card, file_name,
					DS41F_KERNEL_ATTENTION_CORE_ROW_SCORES,
					&kernels.attention_core_row_scores);
	}
	if (status == STATUS_OK && softmax_once) {
		status = kernel_prepare(backend, card, file_name,
					DS41F_KERNEL_ATTENTION_CORE_ROW_VALUES,
					&kernels.attention_core_row_values);
	}
	if (status == STATUS_OK && softmax_once) {
		status = kernel_prepare(
			backend, card, file_name,
			DS41F_KERNEL_ATTENTION_CORE_ROW_JOINED_VALUES,
			&kernels.attention_core_row_joined_values);
	}
	if (status == STATUS_OK && softmax_once) {
		status = kernel_prepare(backend, card, file_name,
					DS41F_KERNEL_ATTENTION_CORE_SPAN_SCORES,
					&kernels.attention_core_span_scores);
	}
	if (status == STATUS_OK && softmax_once) {
		status = kernel_prepare(backend, card, file_name,
					DS41F_KERNEL_ATTENTION_CORE_RANK_SCORES,
					&kernels.attention_core_rank_scores);
	}
	if (status == STATUS_OK && softmax_once) {
		status = kernel_prepare(backend, card, file_name,
					DS41F_KERNEL_ATTENTION_CORE_RANK_VALUES,
					&kernels.attention_core_rank_values);
	}
	if (status == STATUS_OK) {
		*kernels_out = kernels;
	}
	return status;
}

result_status ds41f_attention_core_records_prepare(
	const struct backend_operations *backend, struct device_card *card,
	uint32_t arithmetic_class, struct ds41f_attention_core_kernels *kernels)
{
	if (backend == NULL || backend->kernel_prepare == NULL ||
	    card == NULL || kernels == NULL) {
		LOG_ERROR(
			"the kernels of the attention core: a missing argument");
		return STATUS_INVALID_ARGUMENT;
	}
	if (arithmetic_class == ARITHMETIC_CLASS_SM_120) {
		LOG_ERROR(
			"the kernels of the attention core: the pool's FP4 records on class 120's emulation of "
			"class 80 (--pro_emulation=1): not built");
		return STATUS_UNSUPPORTED;
	}
	const char *const file_name =
		arithmetic_class == ARITHMETIC_CLASS_SM_120_NATIVE ?
			DS41F_MODULE_ATTENTION_CORE_NATIVE :
			DS41F_MODULE_ATTENTION_CORE;
	result_status status =
		kernel_prepare(backend, card, file_name,
			       DS41F_KERNEL_ATTENTION_CORE_SCORES_RECORDS,
			       &kernels->attention_core_scores_records);
	if (status == STATUS_OK) {
		status = kernel_prepare(
			backend, card, file_name,
			DS41F_KERNEL_ATTENTION_CORE_VALUES_RECORDS,
			&kernels->attention_core_values_records);
	}
	return status;
}

/* pool_records: 0, or 1 with a pool in the reference order on a card of its own arithmetic; else one line. */
MUST_CHECK static result_status
records_are_valid(const char *what,
		  const struct ds41f_attention_core_description *description)
{
	if (description->pool_records == 0)
		return STATUS_OK;
	if (description->pool_records > 1u || description->pool_ratio == 0 ||
	    description->order != LINEAR_ORDER_REFERENCE ||
	    description->arithmetic_class == ARITHMETIC_CLASS_SM_120) {
		LOG_ERROR(
			"%s: pool_records %" PRIu32 " (ratio %" PRIu32
			", order %" PRIu32 ", class %" PRIu32
			"): 0, or 1 on a layer with a pool in the reference order (--linear_order=1) on a card "
			"of its own arithmetic (not --pro_emulation=1)",
			what, description->pool_records,
			description->pool_ratio, (uint32_t)description->order,
			description->arithmetic_class);
		return description->pool_records > 1u ?
			       STATUS_INVALID_ARGUMENT :
			       STATUS_UNSUPPORTED;
	}
	return STATUS_OK;
}

/* The counts of ds41f_attention_core.h, refused together by one error line that states them all. */
static bool
counts_are_valid(const char *what,
		 const struct ds41f_attention_core_description *description)
{
	const uint32_t limit = description->context_token_limit,
		       ratio = description->pool_ratio;
	const uint32_t first_head = description->first_head,
		       head_count = description->head_count;
	const bool is_block = description->window_mode ==
			      DS41F_ATTENTION_CORE_WINDOW_BLOCK;
	if ((uint32_t)description->order > LINEAR_ORDER_REFERENCE ||
	    description->window_mode > DS41F_ATTENTION_CORE_WINDOW_BLOCK ||
	    (is_block &&
	     (ratio != 0 || description->order != LINEAR_ORDER_FIXED ||
	      description->step_row_first != 0)) ||
	    description->row_count == 0 ||
	    description->row_count >
		    (is_block ? BLOCK_MOST_ROWS : LINEAR_WIDE_MOST_ROWS) ||
	    description->session_capacity == 0 || limit == 0 ||
	    limit % DS41F_CONTEXT_GRANULE != 0 || limit > DS41F_CONTEXT_MOST ||
	    (ratio != 0 && ratio != DS41F_DIRECT_RATIO &&
	     ratio != DS41F_POOLED_RATIO) ||
	    head_count == 0 ||
	    description->most_heads_per_block %
			    DS41F_ATTENTION_CORE_HEADS_PER_BLOCK !=
		    0 ||
	    first_head % DS41F_ATTENTION_CORE_HEADS_PER_BLOCK != 0 ||
	    head_count % DS41F_ATTENTION_CORE_HEADS_PER_BLOCK != 0 ||
	    first_head > DS41F_HEADS_VALUE ||
	    head_count > DS41F_HEADS_VALUE - first_head) {
		LOG_ERROR(
			"%s: order %" PRIu32 ", window %" PRIu32 ", %" PRIu32
			" rows, %" PRIu32 " sessions, %" PRIu32
			" tokens, ratio %" PRIu32 ", %" PRIu32
			" heads from %" PRIu32 ": order %" PRIu32 " or %" PRIu32
			", window %u or %u (the block: order %" PRIu32
			", ratio 0, no rows of the step ahead); 1 to %u "
			"rows; a session or more; whole granules of %u tokens, at most %u; ratio 0, %u or %u; "
			"whole blocks of %u heads, at least one, among the %u",
			what, (uint32_t)description->order,
			description->window_mode, description->row_count,
			description->session_capacity, limit, ratio, head_count,
			first_head, (uint32_t)LINEAR_ORDER_FIXED,
			(uint32_t)LINEAR_ORDER_REFERENCE,
			DS41F_ATTENTION_CORE_WINDOW_CAUSAL,
			DS41F_ATTENTION_CORE_WINDOW_BLOCK,
			(uint32_t)LINEAR_ORDER_FIXED, BLOCK_MOST_ROWS,
			DS41F_CONTEXT_GRANULE, DS41F_CONTEXT_MOST,
			DS41F_DIRECT_RATIO, DS41F_POOLED_RATIO,
			DS41F_ATTENTION_CORE_HEADS_PER_BLOCK, DS41F_HEADS_VALUE);
		return false;
	}
	return true;
}

/* softmax_once where it applies: class 80 (its shared memory a block: 163 KiB), whose kernels it has, an FP16 pool or
 * none, and heads in whole blocks of the softmax that no cap divides further. */
static bool
softmax_once_applies(const struct ds41f_attention_core_description *description,
		     const struct ds41f_attention_core_kernels *kernels)
{
	return description->softmax_once != 0 &&
	       description->order == LINEAR_ORDER_REFERENCE &&
	       description->arithmetic_class == ARITHMETIC_CLASS_SM_80 &&
	       description->pool_records == 0 &&
	       description->most_heads_per_block == 0 &&
	       description->head_count % SOFTMAX_HEADS == 0 &&
	       kernels->attention_core_softmax != BACKEND_NO_KERNEL &&
	       kernels->attention_core_weighted_values != BACKEND_NO_KERNEL;
}

/* The launch of the softmax once a row. */
static void
softmax_fill(const struct ds41f_attention_core_description *description,
	     const struct ds41f_attention_core_kernels *kernels,
	     struct ds41f_attention_core_arguments_record *record,
	     struct kernel_launch *launch_out)
{
	record->heads_per_block = SOFTMAX_HEADS;
	prepare_launch_fill(launch_out, kernels->attention_core_softmax,
			    description->row_count,
			    description->head_count / SOFTMAX_HEADS,
			    DS41F_ATTENTION_CORE_VALUE_THREADS,
			    DS41F_ATTENTION_CORE_SOFTMAX_SHARED_BYTES, record,
			    DS41F_ATTENTION_CORE_ARGUMENT_BYTES);
}

/* row_blocks where it applies: where the softmax runs once a row, every head in one launch, or a rank's. */
static bool
row_blocks_apply(const struct ds41f_attention_core_description *description,
		 const struct ds41f_attention_core_kernels *kernels)
{
	if (description->row_blocks == 0 ||
	    !softmax_once_applies(description, kernels))
		return false;
	if (description->row_blocks == DS41F_ATTENTION_CORE_ROWS_RANK)
		return description->head_count == DS41F_STEP_CORE_HEADS &&
		       kernels->attention_core_rank_scores !=
			       BACKEND_NO_KERNEL &&
		       kernels->attention_core_rank_values != BACKEND_NO_KERNEL;
	return description->first_head == 0 &&
	       description->head_count == DS41F_HEADS_VALUE &&
	       kernels->attention_core_row_scores != BACKEND_NO_KERNEL &&
	       kernels->attention_core_row_values != BACKEND_NO_KERNEL &&
	       (description->row_blocks < DS41F_ATTENTION_CORE_ROWS_JOINED ||
		kernels->attention_core_row_joined_values !=
			BACKEND_NO_KERNEL) &&
	       (description->row_blocks != DS41F_ATTENTION_CORE_ROWS_SPAN ||
		kernels->attention_core_span_scores != BACKEND_NO_KERNEL);
}

/* The launches of a rank's row form (ds41f_attention_core_records.h), their count. */
static uint32_t rank_blocks_fill(
	const struct ds41f_attention_core_description *description,
	const struct ds41f_attention_core_kernels *kernels,
	struct ds41f_attention_core_arguments_record *record,
	struct kernel_launch launches_out[DS41F_ATTENTION_CORE_MOST_LAUNCHES])
{
	record->heads_per_block = DS41F_STEP_CORE_HEADS;
	prepare_launch_fill(&launches_out[0],
			    kernels->attention_core_rank_scores,
			    description->row_count, 1,
			    DS41F_ATTENTION_CORE_THREADS,
			    DS41F_ATTENTION_CORE_RANK_SCORES_SHARED_BYTES,
			    record, DS41F_ATTENTION_CORE_ARGUMENT_BYTES);
	launches_out[0].grid[LAUNCH_DIMENSIONS - 1] =
		DS41F_ATTENTION_CORE_SPAN_SCORE_BLOCKS;
	prepare_launch_fill(&launches_out[1],
			    kernels->attention_core_rank_values,
			    description->row_count, 1,
			    DS41F_ATTENTION_CORE_ROW_VALUE_THREADS,
			    DS41F_ATTENTION_CORE_RANK_VALUES_SHARED_BYTES,
			    record, DS41F_ATTENTION_CORE_ARGUMENT_BYTES);
	return DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES;
}

/* The row form's launches (ds41f_attention_core_records.h), their count: the softmax's block is the softmax once a
 * row's, or its values' own. */
static uint32_t row_blocks_fill(
	const struct ds41f_attention_core_description *description,
	const struct ds41f_attention_core_kernels *kernels,
	struct ds41f_attention_core_arguments_record *record,
	struct kernel_launch launches_out[DS41F_ATTENTION_CORE_MOST_LAUNCHES])
{
	const bool is_span = description->row_blocks ==
			     DS41F_ATTENTION_CORE_ROWS_SPAN;
	if (description->row_blocks == DS41F_ATTENTION_CORE_ROWS_RANK)
		return rank_blocks_fill(description, kernels, record,
					launches_out);
	record->heads_per_block = DS41F_HEADS_VALUE;
	prepare_launch_fill(&launches_out[0],
			    is_span ? kernels->attention_core_span_scores :
				      kernels->attention_core_row_scores,
			    description->row_count, 1,
			    DS41F_ATTENTION_CORE_ROW_SCORE_THREADS,
			    DS41F_ATTENTION_CORE_ROW_SCORES_SHARED_BYTES,
			    record, DS41F_ATTENTION_CORE_ARGUMENT_BYTES);
	if (is_span)
		launches_out[0].grid[LAUNCH_DIMENSIONS - 1] =
			DS41F_ATTENTION_CORE_SPAN_SCORE_BLOCKS;
	if (description->row_blocks >= DS41F_ATTENTION_CORE_ROWS_JOINED) {
		prepare_launch_fill(
			&launches_out[1],
			kernels->attention_core_row_joined_values,
			description->row_count, 1,
			DS41F_ATTENTION_CORE_ROW_VALUE_THREADS,
			DS41F_ATTENTION_CORE_ROW_JOINED_SHARED_BYTES, record,
			DS41F_ATTENTION_CORE_ARGUMENT_BYTES);
		return DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES;
	}
	softmax_fill(description, kernels, record, &launches_out[1]);
	record->heads_per_block = DS41F_HEADS_VALUE;
	prepare_launch_fill(
		&launches_out[DS41F_ATTENTION_CORE_SOFTMAX_LAUNCHES],
		kernels->attention_core_row_values, description->row_count, 1,
		DS41F_ATTENTION_CORE_ROW_VALUE_THREADS,
		DS41F_ATTENTION_CORE_ROW_VALUES_SHARED_BYTES, record,
		DS41F_ATTENTION_CORE_ARGUMENT_BYTES);
	return DS41F_ATTENTION_CORE_MOST_LAUNCHES;
}

/* The reference order's launches behind its scores with the softmax once a row (ds41f_attention_core_records.h). */
static void softmax_once_fill(
	const struct ds41f_attention_core_description *description,
	const struct ds41f_attention_core_kernels *kernels,
	struct ds41f_attention_core_arguments_record *record,
	struct kernel_launch launches_out[DS41F_ATTENTION_CORE_SOFTMAX_LAUNCHES])
{
	const uint32_t heads = description->head_count;
	softmax_fill(description, kernels, record, &launches_out[0]);
	record->heads_per_block = heads % WEIGHTED_HEADS_MOST == 0 ?
					  WEIGHTED_HEADS_MOST :
					  SOFTMAX_HEADS;
	prepare_launch_fill(&launches_out[1],
			    kernels->attention_core_weighted_values,
			    description->row_count,
			    heads / record->heads_per_block,
			    DS41F_ATTENTION_CORE_VALUE_THREADS,
			    DS41F_ATTENTION_CORE_WEIGHTED_SHARED_BYTES(
				    record->heads_per_block /
				    DS41F_ATTENTION_CORE_HEADS_PER_BLOCK),
			    record, DS41F_ATTENTION_CORE_ARGUMENT_BYTES);
	launches_out[1].grid[LAUNCH_DIMENSIONS - 1] =
		DS41F_HEAD_DIMS / DS41F_ATTENTION_CORE_TILE_DIMS;
}

result_status ds41f_attention_core_prepare(
	const struct ds41f_attention_core_description *description,
	uint64_t arena_byte_count, const struct ds41f_attention_core_kernels *kernels,
	struct kernel_launch launches_out[DS41F_ATTENTION_CORE_MOST_LAUNCHES],
	uint32_t *launch_count_out)
{
	static const char what[] = "the attention core";
	if (!prepare_arguments_are_given(what, description, kernels,
					 launches_out) ||
	    !prepare_arguments_are_given(what, description, kernels,
					 launch_count_out) ||
	    !counts_are_valid(what, description)) {
		return STATUS_INVALID_ARGUMENT;
	}
	if (description->output_compact > 1u ||
	    description->softmax_once > 1u ||
	    description->row_blocks > DS41F_ATTENTION_CORE_ROWS_RANK ||
	    (description->cone_layer != 0 &&
	     (description->cone_layer < DS41F_DECODER_FIRST_LAYER ||
	      description->cone_layer >= DS41F_LAYERS))) {
		LOG_ERROR("%s: output_compact %" PRIu32
			  ": 0 or 1; softmax_once %" PRIu32
			  ": 0 or 1; row_blocks %" PRIu32
			  ": 0 to 4; cone_layer %" PRIu32
			  ": 0 or a decoder layer",
			  what, description->output_compact,
			  description->softmax_once, description->row_blocks,
			  description->cone_layer);
		return STATUS_INVALID_ARGUMENT;
	}
	const result_status records_status =
		records_are_valid(what, description);
	if (records_status != STATUS_OK)
		return records_status;
	const bool is_reference = description->order == LINEAR_ORDER_REFERENCE;
	const bool is_records = description->pool_records != 0;
	const bool is_block = description->window_mode ==
			      DS41F_ATTENTION_CORE_WINDOW_BLOCK;
	const uint32_t scores_kernel =
		is_records ? kernels->attention_core_scores_records :
			     kernels->attention_core_scores;
	const uint32_t values_kernel =
		is_records ? kernels->attention_core_values_records :
			     kernels->attention_core_values;
	const uint32_t fixed_kernel = is_block ? kernels->attention_core_block :
						 kernels->attention_core;
	if (is_reference ?
		    !prepare_kernel_is_prepared(
			    what, scores_kernel,
			    is_records ?
				    DS41F_KERNEL_ATTENTION_CORE_SCORES_RECORDS :
				    DS41F_KERNEL_ATTENTION_CORE_SCORES) ||
			    !prepare_kernel_is_prepared(
				    what, values_kernel,
				    is_records ?
					    DS41F_KERNEL_ATTENTION_CORE_VALUES_RECORDS :
					    DS41F_KERNEL_ATTENTION_CORE_VALUES) :
		    !prepare_kernel_is_prepared(
			    what, fixed_kernel,
			    is_block ? DS41F_KERNEL_ATTENTION_CORE_BLOCK :
				       DS41F_KERNEL_ATTENTION_CORE)) {
		return STATUS_INVALID_ARGUMENT;
	}
	const uint64_t rows = description->row_count;
	const uint64_t step_rows = description->step_row_first + rows;
	const uint64_t sessions = description->session_capacity;
	const bool has_pool = description->pool_ratio != 0;
	const uint64_t pool_stride =
		has_pool ? description->context_token_limit /
				   description->pool_ratio *
				   DS41F_POOL_ENTRY_BYTES(is_records) :
			   0;
	struct checked_range ranges[] = {
		{ "the step area", &description->step,
		  STEP_BLOCK_BYTES_VALUE + step_rows * STEP_ROW_BYTES_VALUE,
		  false },
		{ "the queries", &description->queries,
		  rows * DS41F_HEADS_ROW_BYTES, false },
		{ "the ring", &description->ring, sessions * DS41F_RING_SESSION_BYTES,
		  false },
		{ "the sinks", &description->sinks, SINKS_BYTES, false },
		{ "the rotation", &description->rotation,
		  rows * DS41F_ROTATION_ROW_BYTES, false },
		{ "the output", &description->output,
		  description->output_compact != 0 ?
			  rows * description->head_count *
				  DS41F_STATE_ROW_BYTES :
			  rows * DS41F_HEADS_ROW_BYTES,
		  false },
		{ "the pool", &description->pool, sessions * pool_stride,
		  false },
		{ "the selection", &description->selection,
		  rows * DS41F_SELECTION_ROW_BYTES, false },
		{ "the scores", &description->scores,
		  rows * DS41F_ATTENTION_CORE_SCORES_ROW_BYTES, false },
	};
	uint32_t range_count =
		RANGES_OF_EVERY_LAUNCH + (has_pool ? RANGES_OF_THE_POOL : 0u);
	if (is_reference) { /* the scores, behind the pool's or in their place */
		ranges[range_count++] = ranges[COUNT_OF(ranges) - 1u];
	}
	if (!prepare_ranges_are_valid(what, ranges, range_count,
				      arena_byte_count)) {
		return STATUS_INVALID_ARGUMENT;
	}
	struct ds41f_attention_core_arguments_record record = {
		.step_offset = description->step.byte_offset,
		.queries_offset = description->queries.byte_offset,
		.ring_offset = description->ring.byte_offset,
		.ring_session_stride = DS41F_RING_SESSION_BYTES,
		.pool_offset = has_pool ? description->pool.byte_offset : 0,
		.pool_session_stride = pool_stride,
		.selection_offset =
			has_pool ? description->selection.byte_offset : 0,
		.sinks_offset = description->sinks.byte_offset,
		.rotation_offset =
			description->rotation.byte_offset +
			(has_pool ? USE_BYTES : 0), /* theta 1 with a pool */
		.output_offset = description->output.byte_offset,
		.scores_offset =
			is_reference ? description->scores.byte_offset : 0,
		.context_token_limit = description->context_token_limit,
		.session_capacity = description->session_capacity,
		.pool_ratio = description->pool_ratio,
		.first_head = description->first_head,
		.heads_per_block = DS41F_ATTENTION_CORE_HEADS_PER_BLOCK,
		.output_row_heads = description->output_compact != 0 ?
					    description->head_count :
					    0u,
		.cone_layer = description->cone_layer,
		.step_row_first = description->step_row_first,
	};
	const uint32_t heads = description->head_count;
	if (!is_reference) {
		prepare_launch_fill(&launches_out[0], fixed_kernel,
				    description->row_count,
				    heads / DS41F_ATTENTION_CORE_HEADS_PER_BLOCK,
				    DS41F_ATTENTION_CORE_THREADS,
				    DS41F_ATTENTION_CORE_SHARED_BYTES_VALUE, &record,
				    DS41F_ATTENTION_CORE_ARGUMENT_BYTES);
		*launch_count_out = 1;
		return STATUS_OK;
	}
	if (row_blocks_apply(description, kernels)) {
		*launch_count_out = row_blocks_fill(description, kernels,
						    &record, launches_out);
		return STATUS_OK;
	}
#if defined(LINEAR_CLASS_FORMS)
	const bool is_emulated = false;
#else /* the reference order on class 120 sums as class 80 without its tensor cores; 120 native uses its own */
	const bool is_emulated = description->arithmetic_class ==
				 ARITHMETIC_CLASS_SM_120;
#endif
	const bool is_class_120 =
		description->arithmetic_class == ARITHMETIC_CLASS_SM_120 ||
		description->arithmetic_class == ARITHMETIC_CLASS_SM_120_NATIVE;
	/* a launch of more than 8 rows (a chunk's core, ds41f_tp_stage.h's chunk_core): an 8-row launch's blocks,
	 * one row each, over every row */
	const uint32_t row_count = description->row_count <
						   LINEAR_MAXIMUM_ROWS ?
					   description->row_count :
					   LINEAR_MAXIMUM_ROWS;
	uint32_t score_heads = DS41F_ATTENTION_CORE_EXACT_SCORE_HEADS,
		 value_heads = exact_value_heads[row_count];
	if (!is_emulated) {
		uint32_t score_tiles = 1,
			 value_tiles = row_count >= VALUE_TILES_FROM_ROWS ?
					       DS41F_ATTENTION_CORE_VALUE_TILES_MOST :
					       1u;
		while (score_tiles * HEADS_STEP <= row_count &&
		       score_tiles * HEADS_STEP <=
			       (is_class_120 ?
					CLASS_120_SCORE_TILES_MOST :
					DS41F_ATTENTION_CORE_SCORE_TILES_MOST)) {
			score_tiles *= HEADS_STEP;
		}
		score_heads = most_heads_dividing(
			score_tiles * DS41F_ATTENTION_CORE_HEADS_PER_BLOCK, heads);
		value_heads = most_heads_dividing(
			(is_class_120 ? 1u : value_tiles) *
				DS41F_ATTENTION_CORE_HEADS_PER_BLOCK,
			heads);
	}
	value_heads = most_heads_dividing(value_heads, heads);
	if (!is_emulated && description->most_heads_per_block != 0) { /* a cap: more blocks, each head's sums its own */
		score_heads = most_heads_dividing(score_heads < description->most_heads_per_block ?
							  score_heads : description->most_heads_per_block, heads);
		value_heads = most_heads_dividing(value_heads < description->most_heads_per_block ?
							  value_heads : description->most_heads_per_block, heads);
	}
	record.heads_per_block = score_heads;
	prepare_launch_fill(
		&launches_out[0], scores_kernel, description->row_count,
		heads / score_heads, DS41F_ATTENTION_CORE_THREADS,
		is_emulated ? DS41F_ATTENTION_CORE_EXACT_SCORES_SHARED_BYTES :
			      DS41F_ATTENTION_CORE_SCORES_SHARED_BYTES(
				      score_heads /
				      DS41F_ATTENTION_CORE_HEADS_PER_BLOCK),
		&record, DS41F_ATTENTION_CORE_ARGUMENT_BYTES);
	launches_out[0].grid[LAUNCH_DIMENSIONS - 1] =
		DS41F_ATTENTION_CORE_KEYS / (is_emulated ?
					       DS41F_ATTENTION_CORE_EXACT_TILE_KEYS :
					       DS41F_ATTENTION_CORE_TILE_KEYS);
	if (softmax_once_applies(description, kernels)) {
		softmax_once_fill(description, kernels, &record,
				  &launches_out[1]);
		*launch_count_out = DS41F_ATTENTION_CORE_MOST_LAUNCHES;
		return STATUS_OK;
	}
	record.heads_per_block = value_heads;
	prepare_launch_fill(
		&launches_out[1], values_kernel, description->row_count,
		heads / value_heads,
		is_emulated ? DS41F_ATTENTION_CORE_THREADS :
			      DS41F_ATTENTION_CORE_VALUE_THREADS,
		is_emulated ?
			DS41F_ATTENTION_CORE_EXACT_VALUES_SHARED_BYTES :
			DS41F_ATTENTION_CORE_VALUES_SHARED_BYTES(
				value_heads /
				DS41F_ATTENTION_CORE_HEADS_PER_BLOCK) +
				(is_records ?
					 DS41F_ATTENTION_CORE_VALUES_RECORDS_BYTES :
					 0u),
		&record, DS41F_ATTENTION_CORE_ARGUMENT_BYTES);
	launches_out[1].grid[LAUNCH_DIMENSIONS - 1] =
		DS41F_HEAD_DIMS / DS41F_ATTENTION_CORE_TILE_DIMS;
	*launch_count_out = DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES;
	return STATUS_OK;
}

bool ds41f_attention_core_scores_hold(
	const struct ds41f_attention_core_description *description,
	uint32_t held_kernel, struct kernel_launch *launches,
	uint32_t launch_count)
{
	if (held_kernel == BACKEND_NO_KERNEL ||
	    launch_count != DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES ||
	    description->order != LINEAR_ORDER_REFERENCE ||
	    description->arithmetic_class != ARITHMETIC_CLASS_SM_80 ||
	    description->pool_ratio == 0 || description->pool_records != 0 ||
	    description->softmax_once != 0 ||
	    launches[1].dynamic_shared_byte_count !=
		    DS41F_ATTENTION_CORE_VALUES_SHARED_BYTES(
			    DS41F_ATTENTION_CORE_VALUE_TILES_MOST)) {
		return false; /* or blocks of 8 heads */
	}
	launches[1].kernel = held_kernel;
	launches[1].dynamic_shared_byte_count =
		DS41F_ATTENTION_CORE_HELD_SHARED_BYTES;
	return true;
}

/* The scores of the reference order's launch, whose prepare also checks every range, then the fixed order's own chains
 * over strips of the values (core_step_values): the bits of the fixed order's one launch. */
result_status ds41f_attention_core_step_prepare(
	const struct ds41f_attention_core_description *description,
	uint64_t arena_byte_count,
	const struct ds41f_attention_core_kernels *kernels,
	struct kernel_launch launches_out[DS41F_ATTENTION_CORE_MOST_LAUNCHES],
	uint32_t *launch_count_out)
{
	if (description == NULL || kernels == NULL ||
	    description->arithmetic_class != ARITHMETIC_CLASS_SM_80 ||
	    description->row_count > LINEAR_MAXIMUM_ROWS ||
	    description->pool_ratio == 0 || description->pool_records != 0 ||
	    description->window_mode != DS41F_ATTENTION_CORE_WINDOW_CAUSAL ||
	    description->row_blocks != 0 || description->softmax_once != 0 ||
	    description->most_heads_per_block != 0 ||
	    description->scores.byte_count <
		    (uint64_t)description->row_count *
			    DS41F_ATTENTION_CORE_SCORES_ROW_BYTES ||
	    description->order != LINEAR_ORDER_FIXED ||
	    description->output_compact == 0 ||
	    description->head_count != DS41F_STEP_CORE_HEADS) {
		return ds41f_attention_core_prepare(description,
						    arena_byte_count, kernels,
						    launches_out,
						    launch_count_out);
	}
	if (!prepare_kernel_is_prepared("the attention core of a step",
					kernels->attention_core,
					DS41F_KERNEL_ATTENTION_CORE))
		return STATUS_INVALID_ARGUMENT;
	/* of the reference order the scores alone: the second launch is made below, in the fixed order */
	struct ds41f_attention_core_description split = *description;
	split.order = LINEAR_ORDER_REFERENCE;
	split.most_heads_per_block = DS41F_STEP_CORE_HEADS;
	const result_status status =
		ds41f_attention_core_prepare(&split, arena_byte_count, kernels,
					     launches_out, launch_count_out);
	if (status != STATUS_OK)
		return status;
	const uint32_t tiles = description->row_count >=
					       DS41F_STEP_CORE_WIDE_ROWS ?
				       DS41F_STEP_CORE_WIDE_TILES :
				       1u,
		       heads = tiles * DS41F_ATTENTION_CORE_HEADS_PER_BLOCK;
	struct kernel_launch *const values = &launches_out[1];
	values->kernel = kernels->attention_core;
	values->grid[1] = description->head_count / heads;
	values->grid[LAUNCH_DIMENSIONS - 1] =
		DS41F_HEAD_DIMS / DS41F_STEP_CORE_STRIP_DIMS;
	values->block[0] = heads * DS41F_STEP_CORE_GROUPS;
	values->dynamic_shared_byte_count = DS41F_STEP_CORE_SHARED_BYTES(tiles);
	struct ds41f_attention_core_arguments_record record;
	memcpy(&record, values->argument, sizeof(record));
	record.heads_per_block = heads;
	memcpy(values->argument, &record, sizeof(record));
	return STATUS_OK;
}
