/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_attention_state.c: the launches of the attention state, prepared from descriptions. Contract:
 * ds41f_attention_state.h; the kernels, their records and launches: ds41f_attention_state_records.h.
 *
 *   - As linear.c: the counts, then every range against what the launches touch and the arena, then the launches;
 *     nothing is written before every check has passed. A byte count is a product in 64 bits that stops at
 *     UINT64_MAX (linear.h's count functions), which no range holds.
 *   - A layer's ranges are one list, so that no two of its arrays share a byte. A pool implies an indexer and ratio
 *     2 a pool, so the ranges a layer has are a prefix of the list: the window, the indexer, the pool, ratio 2's.
 */
#include "ds41f_attention_state.h"

#include <inttypes.h>
#include <stdbool.h>
#include <string.h>

#include "common/hooks.h"
#include "engine/library/prepare_checks.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_share_records.h"

#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))
enum { WINDOW_RANGES = 10, INDEX_RANGES = 12, RATIO_ONE_RANGES = 19, RANGES = 21 };  /* each kind's prefix */
enum {
	HEADLESS_RANGES = 8
}; /* the ranges before the four of the queries, INDEX_RANGES' last */
enum {
	POOL_ONE_RANGES = 9
}; /* ds41f_attention_pool_prepare's ranges of ratio 1 (no score, no slots) */
enum { QUERY_RANGES_WITHOUT_INDEX = 3 };                /* the queries alone: the index ranges are the last two */
#define ROTATION_FLOATS ((uint64_t)DS41F_ROTATION_USES * DS41F_ROTATED_DIMS)
#define SLOT_FLOATS ((uint64_t)DS41F_ATTENTION_SLOT_VECTORS * DS41F_HEAD_DIMS)
#define TWO_TO_ONE DS41F_POOLED_RATIO
#define HEAD_DIMS DS41F_HEAD_DIMS /* short names for the list of ranges */
#define INDEX_DIMS DS41F_INDEX_HEAD_DIMS
#define DRAFT_KERNELS 1u                        /* window, behind the table's: ds41f_dspark.h prepares it */
#define RECORDS_KERNELS \
	3u /* behind window: compressor_records; key_records, queries_rounded: the two records prepares */

struct kernel_name {
    const char *function_name;
    uint32_t argument_byte_count;
};
static const struct kernel_name kernel_names[] = {
	/* the order of struct ds41f_attention_state_kernels */
	{ DS41F_KERNEL_ATTENTION_ROTATION, DS41F_ATTENTION_ROTATION_ARGUMENT_BYTES },
	{ DS41F_KERNEL_ATTENTION_PREPARE, DS41F_ATTENTION_PREPARE_ARGUMENT_BYTES },
	{ DS41F_KERNEL_ATTENTION_QUERIES, DS41F_ATTENTION_QUERIES_ARGUMENT_BYTES },
	{ DS41F_KERNEL_ATTENTION_COMPRESSOR, DS41F_ATTENTION_COMPRESSOR_ARGUMENT_BYTES },
	{ DS41F_KERNEL_ATTENTION_KEY, DS41F_ATTENTION_KEY_ARGUMENT_BYTES },
};
_Static_assert(
	sizeof(struct ds41f_attention_state_kernels) ==
		(COUNT_OF(kernel_names) + DRAFT_KERNELS + RECORDS_KERNELS) *
			sizeof(uint32_t),
	"one handle per kernel, in the order of the table, then the draft's, then the records'");

result_status
ds41f_attention_state_kernels_prepare(const struct backend_operations *backend,
				struct device_card *card,
				struct ds41f_attention_state_kernels *kernels_out)
{
	uint32_t handles[COUNT_OF(kernel_names) + DRAFT_KERNELS +
			 RECORDS_KERNELS];
	if (backend == NULL || backend->kernel_prepare == NULL ||
	    card == NULL || kernels_out == NULL) {
		LOG_ERROR(
			"the kernels of the attention state: a missing argument");
		return STATUS_INVALID_ARGUMENT;
	}
	for (uint32_t later = 0; later < DRAFT_KERNELS + RECORDS_KERNELS;
	     later++) {
		handles[COUNT_OF(kernel_names) + later] = BACKEND_NO_KERNEL;
	}
    for (uint32_t kernel_index = 0; kernel_index < COUNT_OF(kernel_names); kernel_index++) {
        const struct kernel_name *const kernel = &kernel_names[kernel_index];
	handles[kernel_index] =
		BACKEND_NO_KERNEL; /* a backend that answers OK and gives no handle */
	const result_status status = backend->kernel_prepare(
		card, DS41F_MODULE_ATTENTION_STATE, kernel->function_name,
		kernel->argument_byte_count, &handles[kernel_index]);
	if (status != STATUS_OK) {
		LOG_ERROR(
			"the kernels of the attention state: %s is not prepared: %s",
			kernel->function_name, status_text(status));
		return status;
	}
    }
    memcpy(kernels_out, handles, sizeof(*kernels_out));
    return STATUS_OK;
}

result_status ds41f_attention_state_records_prepare(
	const struct backend_operations *backend, struct device_card *card,
	struct ds41f_attention_state_kernels *kernels)
{
	if (backend == NULL || backend->kernel_prepare == NULL ||
	    card == NULL || kernels == NULL) {
		LOG_ERROR(
			"the kernels of the attention state: a missing argument");
		return STATUS_INVALID_ARGUMENT;
	}
	const result_status status = backend->kernel_prepare(
		card, DS41F_MODULE_ATTENTION_STATE,
		DS41F_KERNEL_ATTENTION_COMPRESSOR_RECORDS,
		DS41F_ATTENTION_COMPRESSOR_ARGUMENT_BYTES,
		&kernels->compressor_records);
	if (status != STATUS_OK) {
		LOG_ERROR(
			"the kernels of the attention state: %s is not prepared: %s",
			DS41F_KERNEL_ATTENTION_COMPRESSOR_RECORDS,
			status_text(status));
	}
	return status;
}

result_status ds41f_attention_state_key_records_prepare(
	const struct backend_operations *backend, struct device_card *card,
	struct ds41f_attention_state_kernels *kernels)
{
	if (backend == NULL || backend->kernel_prepare == NULL ||
	    card == NULL || kernels == NULL) {
		LOG_ERROR(
			"the kernels of the index keys' records: a missing argument");
		return STATUS_INVALID_ARGUMENT;
	}
	const struct kernel_name names[] = {
		{ DS41F_KERNEL_ATTENTION_KEY_RECORDS,
		  DS41F_ATTENTION_KEY_ARGUMENT_BYTES },
		{ DS41F_KERNEL_ATTENTION_QUERIES_ROUNDED,
		  DS41F_ATTENTION_QUERIES_ARGUMENT_BYTES },
	};
	uint32_t *const handles[COUNT_OF(names)] = {
		&kernels->key_records, &kernels->queries_rounded
	};
	result_status status = STATUS_OK;
	for (uint32_t kernel = 0;
	     kernel < COUNT_OF(names) && status == STATUS_OK; kernel++) {
		status = backend->kernel_prepare(
			card, DS41F_MODULE_ATTENTION_STATE,
			names[kernel].function_name,
			names[kernel].argument_byte_count, handles[kernel]);
		if (status != STATUS_OK)
			LOG_ERROR(
				"the kernels of the index keys' records: %s is not prepared: %s",
				names[kernel].function_name,
				status_text(status));
	}
	return status;
}

/* The upper bound depends on which parts of the state a launch writes. */
static bool rows_are_valid(const char *what, uint32_t row_count, uint32_t most)
{
    if (row_count == 0 || row_count > most) {
	    LOG_ERROR("%s: %" PRIu32 " rows: a launch takes 1 to %" PRIu32,
		      what, row_count, most);
	    return false;
    }
    return true;
}

static uint64_t step_byte_count(uint32_t row_count)
{
	return STEP_BLOCK_BYTES_VALUE +
	       (uint64_t)row_count * STEP_ROW_BYTES_VALUE;
}

result_status ds41f_attention_rotation_prepare(
	const struct ds41f_attention_rotation_description *description,
	uint64_t arena_byte_count,
	const struct ds41f_attention_state_kernels *kernels,
	struct kernel_launch *launch_out)
{
    static const char what[] = "the rotation step";
    if (!prepare_arguments_are_given(what, description, kernels, launch_out)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    const uint32_t row_count = description->row_count;
    const struct checked_range ranges[] = {
	    { "the step area", &description->step, step_byte_count(row_count),
	      false },
	    { "the frequencies", &description->frequencies,
	      linear_sums_byte_count(DS41F_THETAS, DS41F_FREQUENCIES), false },
	    { "the rotation", &description->rotation,
	      linear_sums_byte_count(row_count, ROTATION_FLOATS), false },
    };
    if (!prepare_kernel_is_prepared(what, kernels->rotation,
				    DS41F_KERNEL_ATTENTION_ROTATION) ||
	!prepare_reserved_is_zero(what, description->reserved_zero) ||
	!rows_are_valid(what, row_count, STEP_WIDE_MOST_ROWS) ||
	!prepare_ranges_are_valid(what, ranges, COUNT_OF(ranges),
				  arena_byte_count)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    const struct ds41f_attention_rotation_arguments record = {
	    .step_offset = description->step.byte_offset,
	    .frequencies_offset = description->frequencies.byte_offset,
	    .rotation_offset = description->rotation.byte_offset
    };
    prepare_launch_fill(launch_out, kernels->rotation, row_count, 1,
			DS41F_ATTENTION_ROTATION_THREADS, 0, &record, sizeof(record));
    return STATUS_OK;
}

/* The queries' launch of a description (ds41f_attention_state_records.h), the state's and the queries alone's. */
static void
queries_launch_fill(struct kernel_launch *launch, uint32_t kernel,
		    const struct ds41f_attention_queries_description *queries)
{
    const bool has_index = queries->has_index != 0, compact = queries->heads_compact != 0;
    const struct ds41f_attention_queries_arguments record = {
	    .rotation_offset = queries->rotation.byte_offset,
	    .heads_offset = queries->heads.byte_offset,
	    .queries_offset = queries->queries.byte_offset,
	    .index_heads_offset = has_index ? queries->index_heads.byte_offset :
					      0,
	    .index_queries_offset =
		    has_index ? queries->index_queries.byte_offset : 0,
	    .first_head = queries->first_head,
	    .head_count = queries->head_count,
	    .index_head_count = has_index ? DS41F_INDEX_HEADS : 0,
	    .rotation_use = queries->theta == 0 ?
				    DS41F_ATTENTION_ROTATION_WINDOW_ONLY :
				    DS41F_ATTENTION_ROTATION_POOLED,
	    .heads_row_heads = compact ? queries->head_count :
					 DS41F_HEADS_VALUE,
	    .heads_first_head = compact ? 0 : queries->first_head
    };
    prepare_launch_fill(launch, kernel,
			queries->head_count + record.index_head_count,
			queries->row_count, DS41F_ATTENTION_STATE_THREADS, 0, &record,
			sizeof(record));
}

/* The bytes of `entries` pool entries, FP16 values or (pool_records) FP4 records, saturated as linear.h counts. */
static uint64_t pool_byte_count(uint64_t entries, uint32_t pool_records)
{
	return pool_records != 0 ?
		       linear_codes_byte_count(entries,
					       DS41F_POOL_FP4_ENTRY_BYTES) :
		       linear_values_byte_count(entries, HEAD_DIMS);
}

/* pool_records: 0, or 1 on a layer with a pool, its records' kernel prepared; else one line. */
static bool
pool_records_are_valid(const char *what,
		       const struct ds41f_attention_state_description *layer,
		       const struct ds41f_attention_state_kernels *kernels)
{
	if (layer->pool_records == 0)
		return true;
	if (layer->pool_records != 1u || layer->pool_ratio == 0) {
		LOG_ERROR("%s: pool_records %" PRIu32 " of pool ratio %" PRIu32
			  ": 0, or 1 on a layer with a pool",
			  what, layer->pool_records, layer->pool_ratio);
		return false;
	}
	return prepare_kernel_is_prepared(
		what, kernels->compressor_records,
		DS41F_KERNEL_ATTENTION_COMPRESSOR_RECORDS);
}

/* The bytes of `entries` index keys, FP16 values or (key_records) FP4 records, saturated likewise. */
static uint64_t key_byte_count(uint64_t entries, uint32_t key_records)
{
	return key_records != 0 ?
		       linear_codes_byte_count(entries, DS41F_KEY_FP4_BYTES) :
		       linear_values_byte_count(entries, INDEX_DIMS);
}

/* A session's keys on the card: of its pool's entries those of the layer's key_share. */
static uint64_t
session_key_bytes(const struct ds41f_attention_state_description *layer)
{
	return layer->pool_ratio == 0 ?
		       0 :
		       key_byte_count(ds41f_key_entries_held(
					      layer->context_token_limit /
						      layer->pool_ratio,
					      layer->key_share),
				      layer->key_records);
}

/* key_share: 0, or 1 to DS41F_KEY_SHARES on a layer with a pool; else one line. */
static bool
key_share_is_valid(const char *what,
		   const struct ds41f_attention_state_description *layer)
{
	const bool is_valid = layer->key_share == 0 ||
			      (layer->key_share <= DS41F_KEY_SHARES &&
			       layer->pool_ratio != 0);
	if (!is_valid)
		LOG_ERROR("%s: key share %" PRIu32 " of pool ratio %" PRIu32
			  ": 0, or 1 to %u on a layer with a pool",
			  what, layer->key_share, layer->pool_ratio,
			  DS41F_KEY_SHARES);
	return is_valid;
}

/* key_records: 0, or 1 on a layer with an indexer, the rounded queries' kernel prepared and, on one with a pool, the
 * records'; else one line. */
static bool
key_records_are_valid(const char *what, uint32_t key_records,
		      uint32_t has_index, uint32_t pool_ratio,
		      const struct ds41f_attention_state_kernels *kernels)
{
	if (key_records == 0)
		return true;
	if (key_records != 1u || has_index == 0) {
		LOG_ERROR("%s: key_records %" PRIu32 " with indexer %" PRIu32
			  ": 0, or 1 on a layer with an indexer",
			  what, key_records, has_index);
		return false;
	}
	return prepare_kernel_is_prepared(
		       what, kernels->queries_rounded,
		       DS41F_KERNEL_ATTENTION_QUERIES_ROUNDED) &&
	       (pool_ratio == 0 ||
		prepare_kernel_is_prepared(what, kernels->key_records,
					   DS41F_KERNEL_ATTENTION_KEY_RECORDS));
}

/* The counts and choices of a layer, each refusal one line. */
static bool layer_is_valid(const char *what,
			   const struct ds41f_attention_state_description *layer,
			   const struct ds41f_attention_state_kernels *kernels)
{
    const uint32_t ratio = layer->pool_ratio;
    const bool front = ratio == 1u && layer->head_count == 0;
    if (!rows_are_valid(what, layer->row_count,
			front ? STEP_WIDE_MOST_ROWS : LINEAR_MAXIMUM_ROWS) ||
	!pool_records_are_valid(what, layer, kernels) ||
	!key_records_are_valid(what, layer->key_records, layer->has_index,
			       ratio, kernels) ||
	!key_share_is_valid(what, layer) ||
	!prepare_kernel_is_prepared(what, kernels->prepare,
				    DS41F_KERNEL_ATTENTION_PREPARE) ||
	!prepare_kernel_is_prepared(what, kernels->queries,
				    DS41F_KERNEL_ATTENTION_QUERIES) ||
	(ratio != 0 &&
	 !prepare_kernel_is_prepared(what, kernels->compressor,
				     DS41F_KERNEL_ATTENTION_COMPRESSOR)) ||
	(ratio != 0 &&
	 !prepare_kernel_is_prepared(what, kernels->key,
				     DS41F_KERNEL_ATTENTION_KEY))) {
	    return false;
    }
    if (layer->session_capacity == 0 || layer->context_token_limit == 0 ||
	layer->context_token_limit % DS41F_CONTEXT_GRANULE != 0 ||
	layer->head_count > DS41F_HEADS_VALUE ||
	layer->first_head > DS41F_HEADS_VALUE - layer->head_count ||
	layer->theta > 1 || layer->has_index > 1 || ratio > TWO_TO_ONE ||
	(ratio != 0 && layer->has_index == 0) ||
	(layer->theta == 0 && (ratio != 0 || layer->has_index != 0))) {
	    LOG_ERROR(
		    "%s: %" PRIu32 " sessions of %" PRIu32 " tokens, %" PRIu32
		    " heads from head %" PRIu32 ", theta %" PRIu32
		    ", indexer %" PRIu32 ", pool ratio %" PRIu32
		    ": a session or more, tokens "
		    "a multiple of %u, heads all below %u; theta and indexer 0 or 1, a ratio up to "
		    "%u, a pool only with an indexer, neither of theta 0",
		    what, layer->session_capacity, layer->context_token_limit,
		    layer->head_count, layer->first_head, layer->theta,
		    layer->has_index, ratio, DS41F_CONTEXT_GRANULE,
		    DS41F_HEADS_VALUE, TWO_TO_ONE);
	    return false;
    }
    return true;
}

/* The compressor and key launches of a layer with a pool (its rows: one block each). */
static void pool_launches_fill(const struct ds41f_attention_state_description *layer,
			       const struct ds41f_attention_state_kernels *kernels,
			       struct kernel_launch *launches_out)
{
    const uint64_t ratio = layer->pool_ratio, entries = layer->context_token_limit / ratio;
    const struct ds41f_attention_compressor_arguments compressor = {
	    .step_offset = layer->step.byte_offset,
	    .rotation_offset = layer->rotation.byte_offset,
	    .kv_offset = layer->pool_input.byte_offset,
	    .score_offset =
		    ratio == TWO_TO_ONE ? layer->pool_score.byte_offset : 0,
	    .slots_offset = ratio == TWO_TO_ONE ? layer->slots.byte_offset : 0,
	    .slots_session_stride = DS41F_ATTENTION_SLOTS_SESSION_BYTES,
	    .norm_offset = layer->pool_norm.byte_offset,
	    .latent_offset = layer->latent.byte_offset,
	    .pool_offset = layer->pool.byte_offset,
	    .pool_session_stride =
		    pool_byte_count(entries, layer->pool_records),
	    .ratio = layer->pool_ratio,
	    .session_capacity = layer->session_capacity,
	    .context_token_limit = layer->context_token_limit
    };
    const struct ds41f_attention_key_arguments key = {
	    .step_offset = layer->step.byte_offset,
	    .rotation_offset = layer->rotation.byte_offset,
	    .key_input_offset = layer->key_input.byte_offset,
	    .norm_offset = layer->key_norm.byte_offset,
	    .keys_offset = layer->keys.byte_offset,
	    .keys_session_stride = session_key_bytes(layer),
	    .ratio = layer->pool_ratio,
	    .session_capacity = layer->session_capacity,
	    .context_token_limit = layer->context_token_limit,
	    .key_share = layer->key_share
    };
    prepare_launch_fill(&launches_out[DS41F_ATTENTION_STATE_COMPRESSOR],
			layer->pool_records != 0 ? kernels->compressor_records :
						   kernels->compressor,
			layer->row_count, 1, DS41F_ATTENTION_STATE_THREADS, 0,
			&compressor, sizeof(compressor));
    prepare_launch_fill(&launches_out[DS41F_ATTENTION_STATE_KEY],
			layer->key_records != 0 ? kernels->key_records :
						  kernels->key,
			layer->row_count, 1, DS41F_ATTENTION_STATE_THREADS, 0,
			&key, sizeof(key));
}

result_status
ds41f_attention_state_prepare(const struct ds41f_attention_state_description *description,
			uint64_t arena_byte_count,
			const struct ds41f_attention_state_kernels *kernels,
			struct kernel_launch *launches_out)
{
    static const char what[] = "the attention state of a layer";
    if (!prepare_arguments_are_given(what, description, kernels,
				     launches_out) ||
	!layer_is_valid(what, description, kernels)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    const struct ds41f_attention_state_description *const layer = description;
    const uint64_t rows = layer->row_count, sessions = layer->session_capacity, ratio = layer->pool_ratio;
    const uint64_t entries = ratio == 0 ? 0 : layer->context_token_limit / ratio;     /* of a session's pool */
    const uint64_t heads = (uint64_t)DS41F_HEADS_VALUE *
			   HEAD_DIMS; /* a row of the queries: every head */
    const uint64_t index_bytes = rows * DS41F_INDEX_QUERIES_ROW_BYTES;
    struct checked_range ranges[] = {
	    { "the step area", &layer->step, step_byte_count(layer->row_count),
	      false },
	    { "the rotation", &layer->rotation,
	      linear_sums_byte_count(rows, ROTATION_FLOATS), false },
	    { "wq_a's output", &layer->query_rank,
	      linear_values_byte_count(rows, DS41F_QUERY_RANK), false },
	    { "q_norm", &layer->query_norm, RECORD_HALVES(DS41F_QUERY_RANK),
	      true },
	    { "qr", &layer->query_normed,
	      linear_values_byte_count(rows, DS41F_QUERY_RANK), false },
	    { "wkv's output", &layer->window_input,
	      linear_values_byte_count(rows, HEAD_DIMS), false },
	    { "kv_norm", &layer->window_norm, RECORD_HALVES(HEAD_DIMS), true },
	    { "the ring", &layer->ring,
	      linear_values_byte_count(sessions * DS41F_RING_SLOTS, HEAD_DIMS),
	      false },
	    { "wq_b's output", &layer->heads,
	      linear_values_byte_count(rows, heads), false },
	    { "the queries", &layer->queries,
	      linear_values_byte_count(rows, heads), false },
	    { "the indexer's wq_b output", &layer->index_heads, index_bytes,
	      false },
	    { "the index queries", &layer->index_queries, index_bytes, false },
	    { "the compressor's norm", &layer->pool_norm,
	      RECORD_HALVES(HEAD_DIMS), true },
	    { "the latent", &layer->latent,
	      linear_values_byte_count(rows, HEAD_DIMS), false },
	    { "the pool", &layer->pool,
	      pool_byte_count(sessions * entries, layer->pool_records), false },
	    { "wk's output", &layer->key_input,
	      linear_values_byte_count(rows, INDEX_DIMS), false },
	    { "k_norm", &layer->key_norm, RECORD_HALVES(INDEX_DIMS), true },
	    { "the keys", &layer->keys, sessions * session_key_bytes(layer),
	      false },
	    { "the pooled product", &layer->pool_input,
	      ratio == TWO_TO_ONE ? linear_sums_byte_count(rows, HEAD_DIMS) :
				    linear_values_byte_count(rows, HEAD_DIMS),
	      false },
	    { "the pooled score", &layer->pool_score,
	      linear_sums_byte_count(rows, HEAD_DIMS), false },
	    { "the compressor's slots", &layer->slots,
	      linear_sums_byte_count(
		      sessions * DS41F_ATTENTION_COMPRESSOR_SLOTS, SLOT_FLOATS),
	      false },
    };
    _Static_assert(COUNT_OF(ranges) == RANGES, "the ranges of every kind of layer are a prefix of the list");
    uint32_t range_count = (uint32_t)(ratio == TWO_TO_ONE   ? RANGES :
				      ratio != 0	    ? RATIO_ONE_RANGES :
				      layer->has_index != 0 ? INDEX_RANGES :
							      WINDOW_RANGES);
    if (layer->head_count == 0) {
	    memmove(&ranges[HEADLESS_RANGES], &ranges[INDEX_RANGES],
		    (RANGES - INDEX_RANGES) * sizeof(ranges[0]));
	    range_count = HEADLESS_RANGES +
			  (ratio == 0 ? 0u : range_count - INDEX_RANGES);
    }
    if (!prepare_ranges_are_valid(what, ranges, range_count,
				  arena_byte_count)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    const uint32_t use = layer->theta == 0 ? DS41F_ATTENTION_ROTATION_WINDOW_ONLY :
					     DS41F_ATTENTION_ROTATION_POOLED;
    const struct ds41f_attention_prepare_arguments prepare = {
	    .step_offset = layer->step.byte_offset,
	    .rotation_offset = layer->rotation.byte_offset,
	    .query_rank_offset = layer->query_rank.byte_offset,
	    .query_norm_offset = layer->query_norm.byte_offset,
	    .query_normed_offset = layer->query_normed.byte_offset,
	    .window_input_offset = layer->window_input.byte_offset,
	    .window_norm_offset = layer->window_norm.byte_offset,
	    .ring_offset = layer->ring.byte_offset,
	    .ring_session_stride =
		    linear_values_byte_count(DS41F_RING_SLOTS, HEAD_DIMS),
	    .rotation_use = use,
	    .session_capacity = layer->session_capacity,
	    .context_token_limit = layer->context_token_limit
    };
    const struct ds41f_attention_queries_description queries = {
	    layer->rotation,
	    layer->heads,
	    layer->queries,
	    layer->index_heads,
	    layer->index_queries,
	    layer->row_count,
	    layer->theta,
	    layer->first_head,
	    layer->head_count,
	    layer->has_index,
	    0,
	    layer->key_records
    };
    memset(launches_out, 0,
	   DS41F_ATTENTION_STATE_LAUNCH_COUNT * sizeof(*launches_out));
    prepare_launch_fill(&launches_out[DS41F_ATTENTION_STATE_PREPARE],
			kernels->prepare, layer->row_count,
			DS41F_ATTENTION_PREPARE_PARTS, DS41F_ATTENTION_STATE_THREADS, 0,
			&prepare, sizeof(prepare));
    if (layer->head_count != 0)
	    queries_launch_fill(&launches_out[DS41F_ATTENTION_STATE_QUERIES],
				layer->key_records != 0 ?
					kernels->queries_rounded :
					kernels->queries,
				&queries);
    if (ratio != 0)
        pool_launches_fill(layer, kernels, launches_out);
    return STATUS_OK;
}

result_status
ds41f_attention_pool_prepare(const struct ds41f_attention_state_description *description,
		       uint64_t arena_byte_count,
		       const struct ds41f_attention_state_kernels *kernels,
		       struct kernel_launch *launches_out)
{
    static const char what[] = "the pool entries and keys of a chunk";
    if (!prepare_arguments_are_given(what, description, kernels,
				     launches_out) ||
	!rows_are_valid(what, description->row_count, STEP_WIDE_MOST_ROWS) ||
	!pool_records_are_valid(what, description, kernels) ||
	!key_records_are_valid(what, description->key_records,
			       description->has_index, description->pool_ratio,
			       kernels) ||
	!key_share_is_valid(what, description) ||
	!prepare_kernel_is_prepared(what, kernels->compressor,
				    DS41F_KERNEL_ATTENTION_COMPRESSOR) ||
	!prepare_kernel_is_prepared(what, kernels->key,
				    DS41F_KERNEL_ATTENTION_KEY)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    const struct ds41f_attention_state_description *const layer = description;
    const uint64_t rows = layer->row_count, sessions = layer->session_capacity, ratio = layer->pool_ratio;
    if (sessions == 0 || layer->context_token_limit == 0 ||
	layer->context_token_limit % DS41F_CONTEXT_GRANULE != 0 || ratio == 0 ||
	ratio > TWO_TO_ONE || layer->theta != 1 || layer->has_index != 1) {
	    LOG_ERROR(
		    "%s: %" PRIu64 " sessions of %" PRIu32
		    " tokens, pool ratio %" PRIu64 ", theta %" PRIu32
		    ", indexer %" PRIu32
		    ": a session or more, tokens a multiple of %u, a ratio of 1 or 2, theta "
		    "and indexer 1",
		    what, sessions, layer->context_token_limit, ratio,
		    layer->theta, layer->has_index, DS41F_CONTEXT_GRANULE);
	    return STATUS_INVALID_ARGUMENT;
    }
    const uint64_t entries = layer->context_token_limit / ratio;
    const struct checked_range ranges[] = {
	    { "the step area", &layer->step, step_byte_count(layer->row_count),
	      false },
	    { "the rotation", &layer->rotation,
	      linear_sums_byte_count(rows, ROTATION_FLOATS), false },
	    { "the compressor's norm", &layer->pool_norm,
	      RECORD_HALVES(HEAD_DIMS), true },
	    { "the latent", &layer->latent,
	      linear_values_byte_count(rows, HEAD_DIMS), false },
	    { "the pool", &layer->pool,
	      pool_byte_count(sessions * entries, layer->pool_records), false },
	    { "wk's output", &layer->key_input,
	      linear_values_byte_count(rows, INDEX_DIMS), false },
	    { "k_norm", &layer->key_norm, RECORD_HALVES(INDEX_DIMS), true },
	    { "the keys", &layer->keys, sessions * session_key_bytes(layer),
	      false },
	    { "the pooled product", &layer->pool_input,
	      ratio == TWO_TO_ONE ? linear_sums_byte_count(rows, HEAD_DIMS) :
				    linear_values_byte_count(rows, HEAD_DIMS),
	      false },
	    { "the pooled score", &layer->pool_score,
	      linear_sums_byte_count(rows, HEAD_DIMS), false },
	    { "the compressor's slots", &layer->slots,
	      linear_sums_byte_count(
		      sessions * DS41F_ATTENTION_COMPRESSOR_SLOTS, SLOT_FLOATS),
	      false },
    };
    if (!prepare_ranges_are_valid(what, ranges,
				  ratio == TWO_TO_ONE ? COUNT_OF(ranges) :
							POOL_ONE_RANGES,
				  arena_byte_count)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    memset(launches_out, 0,
	   DS41F_ATTENTION_STATE_LAUNCH_COUNT * sizeof(*launches_out));
    pool_launches_fill(layer, kernels, launches_out);
    return STATUS_OK;
}

result_status ds41f_attention_queries_prepare(
	const struct ds41f_attention_queries_description *description,
	uint64_t arena_byte_count,
	const struct ds41f_attention_state_kernels *kernels,
	struct kernel_launch *launch_out)
{
    static const char what[] = "the queries alone";
    if (!prepare_arguments_are_given(what, description, kernels, launch_out)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    const uint64_t rows = description->row_count,
		   heads = (uint64_t)DS41F_HEADS_VALUE * HEAD_DIMS;
    const uint64_t read_heads = description->heads_compact != 0 ?
					description->head_count :
					DS41F_HEADS_VALUE;
    const struct checked_range ranges[] = {
	    { "the rotation", &description->rotation,
	      linear_sums_byte_count(rows, ROTATION_FLOATS), false },
	    { "wq_b's output", &description->heads,
	      linear_values_byte_count(rows, read_heads * HEAD_DIMS), false },
	    { "the queries", &description->queries,
	      linear_values_byte_count(rows, heads), false },
	    { "the indexer's wq_b output", &description->index_heads,
	      rows * DS41F_INDEX_QUERIES_ROW_BYTES, false },
	    { "the index queries", &description->index_queries,
	      rows * DS41F_INDEX_QUERIES_ROW_BYTES, false },
    };
    if (!prepare_kernel_is_prepared(what, kernels->queries,
				    DS41F_KERNEL_ATTENTION_QUERIES) ||
	!key_records_are_valid(what, description->key_records,
			       description->has_index, 0, kernels) ||
	!rows_are_valid(what, description->row_count, STEP_WIDE_MOST_ROWS)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    if (description->head_count == 0 ||
	description->head_count > DS41F_HEADS_VALUE ||
	description->first_head > DS41F_HEADS_VALUE - description->head_count ||
	description->theta > 1 || description->has_index > 1 ||
	(description->theta == 0 && description->has_index != 0) ||
	description->heads_compact > 1) {
	    LOG_ERROR(
		    "%s: %" PRIu32 " heads from head %" PRIu32
		    ", theta %" PRIu32 ", indexer %" PRIu32 ", compact %" PRIu32
		    ": heads 1 or more, all below %u; theta, indexer and compact 0 or 1, "
		    "no indexer of theta 0",
		    what, description->head_count, description->first_head,
		    description->theta, description->has_index,
		    description->heads_compact, DS41F_HEADS_VALUE);
	    return STATUS_INVALID_ARGUMENT;
    }
    if (!prepare_ranges_are_valid(what, ranges,
				  description->has_index != 0 ?
					  COUNT_OF(ranges) :
					  QUERY_RANGES_WITHOUT_INDEX,
				  arena_byte_count)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    queries_launch_fill(launch_out,
			description->key_records != 0 ?
				kernels->queries_rounded :
				kernels->queries,
			description);
    return STATUS_OK;
}

result_status ds41f_attention_query_norm_prepare(
	const struct ds41f_attention_query_norm_description *description,
	uint64_t arena_byte_count,
	const struct ds41f_attention_state_kernels *kernels,
	struct kernel_launch *launch_out)
{
    static const char what[] = "qr alone";
    if (!prepare_arguments_are_given(what, description, kernels, launch_out)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    const uint32_t row_count = description->row_count;
    const uint64_t rank_bytes =
	    linear_values_byte_count(row_count, DS41F_QUERY_RANK);
    const struct checked_range ranges[] = {
	    { "wq_a's output", &description->query_rank, rank_bytes, false },
	    { "q_norm", &description->query_norm,
	      RECORD_HALVES(DS41F_QUERY_RANK), true },
	    { "qr", &description->query_normed, rank_bytes, false },
    };
    if (!prepare_kernel_is_prepared(what, kernels->prepare,
				    DS41F_KERNEL_ATTENTION_PREPARE) ||
	!prepare_reserved_is_zero(what, description->reserved_zero) ||
	!rows_are_valid(what, row_count, STEP_WIDE_MOST_ROWS) ||
	!prepare_ranges_are_valid(what, ranges, COUNT_OF(ranges),
				  arena_byte_count)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    /* the prepare's grid y 0 alone: its other offsets are not read there */
    const struct ds41f_attention_prepare_arguments record = {
	    .query_rank_offset = description->query_rank.byte_offset,
	    .query_norm_offset = description->query_norm.byte_offset,
	    .query_normed_offset = description->query_normed.byte_offset
    };
    prepare_launch_fill(launch_out, kernels->prepare, row_count, 1,
			DS41F_ATTENTION_STATE_THREADS, 0, &record, sizeof(record));
    return STATUS_OK;
}

result_status
ds41f_attention_window_prepare(const struct ds41f_attention_window_description *description,
			 uint64_t arena_byte_count,
			 const struct ds41f_attention_state_kernels *kernels,
			 struct kernel_launch *launch_out)
{
    static const char what[] = "the window alone";
    if (!prepare_arguments_are_given(what, description, kernels, launch_out)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    const uint32_t row_count = description->row_count;
    const uint64_t rows = row_count, sessions = description->session_capacity;
    const struct checked_range ranges[] = {
	    { "the step area", &description->step, step_byte_count(row_count),
	      false },
	    { "the rotation", &description->rotation,
	      linear_sums_byte_count(rows, ROTATION_FLOATS), false },
	    { "wkv's output", &description->window_input,
	      linear_values_byte_count(rows, HEAD_DIMS), false },
	    { "kv_norm", &description->window_norm, RECORD_HALVES(HEAD_DIMS),
	      true },
	    { "the ring", &description->ring,
	      linear_values_byte_count(sessions * DS41F_RING_SLOTS, HEAD_DIMS),
	      false },
    };
    if (!prepare_kernel_is_prepared(what, kernels->window,
				    DS41F_KERNEL_ATTENTION_WINDOW) ||
	!prepare_reserved_is_zero(what, description->reserved_zero) ||
	!rows_are_valid(what, row_count, STEP_WIDE_MOST_ROWS)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    if (description->session_capacity == 0 ||
	description->context_token_limit == 0 ||
	description->context_token_limit % DS41F_CONTEXT_GRANULE != 0 ||
	description->rotation_use > DS41F_ATTENTION_ROTATION_GROUP_START) {
	    LOG_ERROR(
		    "%s: %" PRIu32 " sessions of %" PRIu32
		    " tokens, rotation use %" PRIu32
		    ": a session or more, tokens a multiple of %u, a use up to %u",
		    what, description->session_capacity,
		    description->context_token_limit, description->rotation_use,
		    DS41F_CONTEXT_GRANULE,
		    (uint32_t)DS41F_ATTENTION_ROTATION_GROUP_START);
	    return STATUS_INVALID_ARGUMENT;
    }
    if (!prepare_ranges_are_valid(what, ranges, COUNT_OF(ranges),
				  arena_byte_count)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    /* the prepare's window part alone: its qr offsets are not read there */
    const struct ds41f_attention_prepare_arguments record = {
	    .step_offset = description->step.byte_offset,
	    .rotation_offset = description->rotation.byte_offset,
	    .window_input_offset = description->window_input.byte_offset,
	    .window_norm_offset = description->window_norm.byte_offset,
	    .ring_offset = description->ring.byte_offset,
	    .ring_session_stride =
		    linear_values_byte_count(DS41F_RING_SLOTS, HEAD_DIMS),
	    .rotation_use = description->rotation_use,
	    .session_capacity = description->session_capacity,
	    .context_token_limit = description->context_token_limit
    };
    prepare_launch_fill(launch_out, kernels->window, row_count, 1,
			DS41F_ATTENTION_STATE_THREADS, 0, &record, sizeof(record));
    return STATUS_OK;
}
