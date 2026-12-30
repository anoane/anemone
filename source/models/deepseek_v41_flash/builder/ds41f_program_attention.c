/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_program_attention.c: a layer's attention and Engram launches.
 */
#include "common/checked_size.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/tensors/ds41f_tensors.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_layer.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_program.h"
#include "models/model_registry.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "models/deepseek_v41_flash/attention/ds41f_attention_core.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_output.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_state.h"
#include "engine/backend/fill_records.h"
#include "engine/library/bf16_linear/dense_linear.h"
#include "models/deepseek_v41_flash/official/ds41f_official_hc.h"
#include "models/deepseek_v41_flash/official/ds41f_official_reference.h"
#include "engine/library/bf16_linear/dense_stream_records.h"
#include "models/deepseek_v41_flash/draft/ds41f_dspark.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_draft_share_records.h"
#include "models/deepseek_v41_flash/engram/ds41f_engram_rows.h"
#include "engine/backend/copy_records.h"
#include "engine/library/block_scaled_linear/expert_relaxed.h"
#include "engine/library/exl3/exl3.h"
#include "engine/library/exl3/exl3_tc.h"
#include "engine/library/exl3/exl3_tp.h"
#include "engine/library/moe/expert_producer.h"
#include "common/hooks.h"
#include "models/deepseek_v41_flash/hyper_connection/ds41f_hyper_connection.h"
#include "engine/library/tensor_parallel/peer_row_copy.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_scan.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_share.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_stage.h"
#include "models/deepseek_v41_flash/vision/ds41f_image_routing.h"
#include "models/deepseek_v41_flash/moe/ds41f_router.h"
#include "engine/library/block_scaled_linear/relaxed_linear.h"
#include "engine/library/sampling/sampler.h"
#include "engine/library/sampling/sampler_shard_records.h"
#include "models/deepseek_v41_flash/hyper_connection/ds41f_site_front.h"
#include "engine/library/tensor_parallel/tp_join.h"
#include "engine/library/moe/ep_filter.h"
#include "engine/library/rings/exact_ring_records.h"
#include "engine/library/wire_codecs/quantized_wire_records.h"
#include "engine/library/tensor_parallel/tp_exchange.h"
#include "engine/library/collectives/ordered_push_parallel.h"
#include "engine/library/prepare_checks.h"

#include "ds41f_builder.h"
#include "ds41f_program_internal.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_sum_trunk.h"

/* The segments of a step's scan of a whole pool on a CMP card, at most: the launch follows the pool's capacity, and
 * every block past the session's entries starts for nothing. A lone row's blocks take four times the keys */
#define STEP_INDEX_LONE_SEGMENTS 256u
#define RANK_CORE_LEAST_ROWS \
	512u /* half of the least wide chunk that --tp_split_overlap cuts: measured from there */
#define STEP_INDEX_SEGMENTS 1024u
#define STEP_SHELL_INDEX_SEGMENTS 256u

/* index_share: the scan of a rank's two rows of a thin step or of a BATCH step's slab, its scores and split annex from
 * the arrays' start; a rank past the step's or the slab's rows has none (row_count 0) */
static struct ds41f_index_scan_description
index_share_rows(struct ds41f_index_scan_description scan, uint32_t rank,
		 uint64_t row_scores)
{
	const uint32_t first = rank * DS41F_INDEX_SHARE_ROWS;
	const uint32_t left = first < scan.row_count ? scan.row_count - first :
						       0u;
	const uint32_t rows =
		left < DS41F_INDEX_SHARE_ROWS ? left : DS41F_INDEX_SHARE_ROWS;
	scan.row_count = rows;
	scan.step_row_first = first;
	scan.queries = (struct linear_range){
		scan.queries.byte_offset +
			(uint64_t)first * DS41F_INDEX_QUERIES_ROW_BYTES,
		(uint64_t)rows * DS41F_INDEX_QUERIES_ROW_BYTES
	};
	scan.weights = (struct linear_range){
		scan.weights.byte_offset +
			(uint64_t)first * DS41F_INDEX_WEIGHTS_ROW_BYTES,
		(uint64_t)rows * DS41F_INDEX_WEIGHTS_ROW_BYTES
	};
	scan.scores.byte_count = rows * row_scores * DS41F_INDEX_SCORE_BYTES;
	scan.selection = (struct linear_range){
		scan.selection.byte_offset +
			(uint64_t)first * DS41F_SELECTION_ROW_BYTES,
		(uint64_t)rows * DS41F_SELECTION_ROW_BYTES
	};
	if (scan.candidate_role == DS41F_INDEX_CANDIDATES_SOURCE)
		scan.candidates = (struct linear_range){
			scan.candidates.byte_offset +
				(uint64_t)first * DS41F_CANDIDATES_ROW_BYTES,
			(uint64_t)rows * DS41F_CANDIDATES_ROW_BYTES
		};
	return scan;
}

/* Key shares (ds41f_index_share_records.h): behind the card's own scan of its rows, scan's, the selection from every
 * card's keys. SCAN_PICKS puts the card's picks alone, at the rows' places in the chunk, which index_gather takes to
 * every card, and SCAN_MERGE the merge of the picks there; else both and between them the lossless ring in its own
 * bank, eight rows at a time, whatever the launch's, so that the bank keeps one geometry. */
MUST_CHECK static result_status
key_shares_selection(struct ds41f_builder *b,
		     const struct ds41f_index_scan_description *scan,
		     uint32_t steps)
{
	const struct ds41f_tp2_layer_plan *const tensor = b->tensor_layer;
	const bool apart = (steps & (DS41F_SCAN_PICKS | DS41F_SCAN_MERGE)) != 0;
	const uint32_t rows = scan->row_count,
		       most = apart ? rows : LINEAR_MAXIMUM_ROWS;
	const uint64_t score_bytes =
		(uint64_t)ds41f_key_entries_held(scan->context_token_limit /
							 scan->ratio,
						 scan->key_share) *
		DS41F_INDEX_SCORE_BYTES;
	if (tensor == NULL || tensor->key_picks == 0)
		return STATUS_INVALID_ARGUMENT;
	struct ds41f_index_share_description own = {
		.step = scan->step,
		.picks = { tensor->key_picks +
				   (apart ? (uint64_t)b->first_row *
						    DS41F_INDEX_PICKS_ROW_BYTES :
					    0u),
			   0 },
		.share_stride = ds41f_key_picks_stride(
			apart ? b->plan->limits.row_capacity : most),
		.context_token_limit = scan->context_token_limit,
		.ratio = scan->ratio,
		.key_share = scan->key_share
	};
	result_status status = DS41F_OK;
	for (uint32_t first = 0; first < rows && status == DS41F_OK;
	     first += most) {
		own.row_count = rows - first < most ? rows - first : most;
		own.step_row_first = scan->step_row_first + first;
		own.scores =
			(struct linear_range){ scan->scores.byte_offset +
						       first * score_bytes,
					       own.row_count * score_bytes };
		own.selection = (struct linear_range){
			scan->selection.byte_offset +
				(uint64_t)first * DS41F_SELECTION_ROW_BYTES,
			(uint64_t)own.row_count * DS41F_SELECTION_ROW_BYTES
		};
		own.picks.byte_count =
			(DS41F_KEY_SHARES - 1u) * own.share_stride +
			(uint64_t)own.row_count * DS41F_INDEX_PICKS_ROW_BYTES;
		if ((steps & DS41F_SCAN_MERGE) == 0)
			status = ds41f_index_picks_prepare(
				&own, b->arena, &b->scan, ds41f_slots(b, 1));
		if (!apart)
			status = DS41F_THEN(ds41f_key_picks_gather(b));
		if ((steps & DS41F_SCAN_PICKS) == 0)
			status = DS41F_THEN(ds41f_index_merge_prepare(
				&own, b->arena, &b->scan, ds41f_slots(b, 1)));
	}
	return status;
}

/* wk over the selected rows, a piece of at most LINEAR_WIDE_MOST_ROWS of them a launch, and those rows selected
 * again: the pool entries and keys around it take a chunk of any size at once. */
MUST_CHECK static result_status key_products(struct ds41f_builder *b,
					     const struct ds41f_tensor *weights)
{
	const uint32_t view = b->view, first_row = b->first_row, rows = b->rows;
	const bool is_whole = rows <= LINEAR_WIDE_MOST_ROWS;
	result_status status = DS41F_OK;
	for (uint32_t into = 0; into < rows && status == DS41F_OK;
	     into += LINEAR_WIDE_MOST_ROWS) {
		const uint32_t left = rows - into;
		if (!is_whole)
			ds41f_rows_select(b, view, first_row + into,
					  left < LINEAR_WIDE_MOST_ROWS ?
						  left :
						  LINEAR_WIDE_MOST_ROWS);
		status = ds41f_dense(b, weights, DS41F_ARRAY(LATENT),
				     DS41F_ARRAY(KEY_INPUT), DS41F_ELEMENT_BF16,
				     0, 1.0f);
	}
	if (!is_whole)
		ds41f_rows_select(b, view, first_row, rows);
	return status;
}

/* The products of wq_a and wkv. A matrix of a FITQ 2.0 folder and, in a layer of the BF16 recipe, any other read the
 * rows of HIDDEN; the original's their quantized form, which the folder's operands overwrite: they come first. */
MUST_CHECK static result_status
input_products(struct ds41f_builder *b, const struct ds41f_tensor *query,
	       const struct ds41f_tensor *window, bool bf16_rows)
{
	const struct {
		const struct ds41f_tensor *matrix;
		struct linear_range output;
	} products[] = { { query, DS41F_ARRAY(QUERY_RANK) },
			 { window, DS41F_ARRAY(WINDOW_INPUT) } };
	const bool reads_codes = !bf16_rows && !ds41f_fitq2_matrix(query),
		   window_reads_codes = !bf16_rows &&
					!ds41f_fitq2_matrix(window);
	result_status status = DS41F_OK;
	if (reads_codes && window_reads_codes)
		return ds41f_trunk(b, query, products[0].output, window,
				   products[1].output);
	if (reads_codes || window_reads_codes) {
		const uint32_t own = reads_codes ? 0u : 1u;
		status = ds41f_trunk(b, products[own].matrix,
				     products[own].output, NULL,
				     ds41f_no_range);
	}
	for (uint32_t at = 0; at < sizeof(products) / sizeof(products[0]); at++)
		if (bf16_rows || ds41f_fitq2_matrix(products[at].matrix))
			status = DS41F_THEN(ds41f_exl3_trunk_bfloat16(
				b, products[at].matrix, DS41F_ARRAY(HIDDEN),
				products[at].output, false));
	if (status == DS41F_OK && !reads_codes && !window_reads_codes)
		/* one launch where both took the pair form's kernel */
		ds41f_trunk_mma_pair_merge(b);
	return status;
}

/* The products of wq_b and, in an index layer, of the index's own over the normed query rows, each from the rows its
 * matrix reads (input_products); a TP rank's heads that no launch reads compact are copied into the full rows. */
MUST_CHECK static result_status
query_products(struct ds41f_builder *b, const struct ds41f_tensor *up,
	       const struct ds41f_tensor *index_up, bool bf16_rows,
	       bool copies_heads, uint32_t first_head, uint32_t head_count)
{
	const struct {
		const struct ds41f_tensor *matrix;
		struct linear_range output;
	} products[] = { { up, b->tensor_layer == NULL ?
				       DS41F_ARRAY(HEADS) :
				       b->tensor_layer->compact },
			 { index_up, DS41F_ARRAY(INDEX_HEADS) } };
	bool has_codes = false;
	result_status status = DS41F_OK;
	for (uint32_t at = 0; at < sizeof(products) / sizeof(products[0]);
	     at++) {
		if (products[at].matrix == NULL)
			continue;
		if (bf16_rows || ds41f_fitq2_matrix(products[at].matrix)) {
			status = DS41F_THEN(ds41f_exl3_trunk_bfloat16(
				b, products[at].matrix,
				DS41F_ARRAY(QUERY_NORMED), products[at].output,
				index_up == NULL));
		} else {
			status = has_codes ?
					 status :
					 DS41F_THEN(ds41f_quantize(
						 b, DS41F_ARRAY(QUERY_NORMED),
						 DS41F_QUERY_RANK));
			has_codes = true;
			status = DS41F_THEN(ds41f_trunk(b, products[at].matrix,
							products[at].output,
							NULL, ds41f_no_range));
		}
		if (at == 0 && copies_heads) {
			struct linear_range heads = DS41F_ARRAY(HEADS);
			const uint64_t into = (uint64_t)first_head *
					      DS41F_HEAD_DIMS * DS41F_BF16;
			heads.byte_offset += into;
			heads.byte_count -= into;
			status = DS41F_THEN(ds41f_tensor_row_copy(
				b, products[at].output, heads,
				head_count * DS41F_HEAD_DIMS,
				head_count * DS41F_HEAD_DIMS,
				DS41F_HEADS_VALUE * DS41F_HEAD_DIMS));
		}
	}
	return status;
}

/* A queries launch of the layer over the selected rows was put: it joins the ones right before it */
static void queries_note(struct ds41f_builder *b, uint32_t layer)
{
	if (b->queries_layer != layer || b->queries_end != b->first_row)
		b->queries_first = b->first_row;
	b->queries_layer = layer;
	b->queries_end = b->first_row + b->rows;
}

/* Where a FITQ 2.0 wo_a lays its operands: a rank's groups in the quantized rows' array; one card's, wider than that
 * array's rows, a chunk's in the experts' workspace (ds41f_site_workspace), a step's in the heads' array. Rule: the
 * launch that writes them comes behind the last reader of those rows of the heads, the layer's queries launch, in the
 * card's one chain of launches (the core reads the queries, wo_a the core's output). A step whose queries launch was
 * not put for all its rows gets no range, which the prepare refuses, as it does a range smaller than the operands
 * (fitq2_dense.c, for every range of every dense launch). */
static struct linear_range groups_workspace(const struct ds41f_builder *b,
					    uint32_t layer)
{
	const bool heads_are_read = b->queries_layer == layer &&
				    b->queries_first <= b->first_row &&
				    b->first_row + b->rows <= b->queries_end;
	return b->tensor_layer != NULL ?
		       ds41f_scratch_range(b, DS41F_ARRAY_ROW_OPERANDS) :
		       ds41f_site_workspace(
			       b, heads_are_read ?
					  ds41f_scratch_range(
						  b, DS41F_ARRAY_HEADS) :
					  ds41f_no_range);
}

/* core_joined_beside: whether the core takes DS41F_ATTENTION_CORE_ROWS_SPAN, a pooled layer's span of a chunk beside
 * decoders (core_tiles). The other terms are ds41f_row_blocks_apply's; the order and the pool's form are checked where
 * such a program is made (ds41f_beside_program_prepare). */
static bool span_is_joined(const struct ds41f_builder *b, uint32_t ratio)
{
	return b->plan->core_joined_beside && b->core_tiles &&
	       ds41f_span_core_applies(b) &&
	       b->plan->cards[b->card].core_span_rows != 0 &&
	       b->slab_count > 1u && b->rows == DS41F_SPAN_ROWS &&
	       b->arithmetic_class == ARITHMETIC_CLASS_SM_80 &&
	       ratio == DS41F_POOLED_RATIO;
}

/* core_rank_joined: whether the core takes DS41F_ATTENTION_CORE_ROWS_RANK, a pooled layer of a FITQ 2.0 map in a wide
 * chunk's half, or in one that runs whole. The other terms are ds41f_attention_core_prepare's (class, order, the pool's
 * form, the heads) */
static bool rank_is_joined(const struct ds41f_builder *b, uint32_t layer,
			   uint32_t ratio)
{
	return b->plan->core_rank_joined && b->tensor_layer != NULL &&
	       (b->made->program.kind == PROGRAM_WIDE ||
		(b->made->program.padded_full &&
		 (b->program_rows > STEP_HALF_MOST_ROWS || b->sum != NULL) &&
		 layer < DS41F_DECODER_FIRST_LAYER)) &&
	       b->rows >= RANK_CORE_LEAST_ROWS && ratio == DS41F_POOLED_RATIO &&
	       ds41f_fitq2_layer(b->plan, layer);
}

/* The attention steps of layer with the pool of source, the latest source at or before the layer, and the selection
 * of group, the latest index layer (0 for none: layer 0 is neither). The selections are of the rows the launches
 * take. The site's and the state's launches are prepared again for each call that puts one of them. */
MUST_CHECK static result_status
attention_launches(struct ds41f_builder *b, uint32_t layer, uint32_t source,
		   uint32_t group, uint32_t steps)
{
	const uint64_t selection_into =
		(uint64_t)b->first_row * DS41F_SELECTION_ROW_BYTES;
	const struct ds41f_plan *const plan = b->plan;
	const struct ds41f_card *const card = &plan->cards[b->card];
	const struct ds41f_tensor *const weights = plan->layer_tensors[layer];
	const bool is_draft = layer >= DS41F_DRAFT_FIRST_LAYER;
	const bool is_thin = b->slab_count == 1u;
	/* an EXL3 tensor layer's BF16 recipe (a hybrid map's original layer on TP4_EXL3 too: ds41f_bf16_rows_layer);
	 * PP5_A4NX's layers keep the original attention (only their routed experts are EXL3: DS41F_PP_EXL3_TC) */
	const bool is_exl3 = ds41f_bf16_rows_layer(b->plan, layer) &&
			     DS41F_PP_EXL3_TC(b->plan->limits) == 0;
	/* draft_bf16_rows: a draft layer's wq_a, wkv, wq_b and wo_b of its BF16 rows, as an EXL3 layer's
	 * (drafts
	 * only) */
	const bool bf16_rows = is_exl3 || (is_draft && b->draft_bf16_rows);
	/* a FITQ 2.0 folder's matrices read BF16 rows on every split (--fitq2_dense), each beside the original's */
	const bool is_output_fitq2 = ds41f_fitq2_matrix(DS41F_WEIGHTS(OUTPUT));
	const bool fused_projection =
		DS41F_OFFICIAL_REFERENCE(b->plan->limits) == 0 && is_thin &&
		!bf16_rows && !is_output_fitq2 && b->tensor_layer == NULL &&
		!ds41f_trunk_is_relaxed(b, DS41F_WEIGHTS(OUTPUT));

	const uint32_t ratio =
		(DS41F_SOURCE_LAYERS >> source & 1u) == 0 ? 0 :
		(DS41F_POOLED_LAYERS >> source & 1u) != 0 ? DS41F_POOLED_RATIO :
							    DS41F_DIRECT_RATIO;
	const bool has_index = group == layer && layer != 0,
		   writes_pool = source == layer && ratio != 0;
	const float index_weights_scale = DS41F_INDEX_WEIGHTS_SCALE;
	const uint64_t sessions = plan->limits.session_capacity, rows = b->rows;
	const uint32_t key_share = has_index ? ds41f_key_share_of(card, layer) :
					       0u;
	const uint32_t context = plan->limits.context_token_limit,
		       entries = ratio == 0 ?
					 0 :
					 ds41f_key_entries_held(context / ratio,
								key_share);
	const struct linear_range pool = {
		card->pool_offset[source],
		sessions * plan->pool_session_bytes[source]
	};
	const struct linear_range keys = {
		card->key_tiles_offset[source],
		sessions * plan->key_session_bytes[source]
	};
	const struct linear_range ring = {
		card->ring_offset[layer], sessions * DS41F_RING_SESSION_BYTES
	};
	/* wkv's product, packed at its row: float32 at ratio 2, bfloat16 at 1 (ds41f_tensors.h) */
	const uint64_t kv_row_bytes =
		(uint64_t)DS41F_HEAD_DIMS *
		(ratio == DS41F_POOLED_RATIO ? DS41F_F32 : DS41F_BF16);
	const struct linear_range pool_input =
		ds41f_packed_rows(b, DS41F_ARRAY_COMPRESSOR_KV, kv_row_bytes);
	struct kernel_launch site[DS41F_HYPER_SITE_LAUNCH_COUNT],
		state[DS41F_ATTENTION_STATE_LAUNCH_COUNT];
	struct kernel_launch index_launches[DS41F_INDEX_SCAN_LAUNCH_COUNT];
	struct kernel_launch core_launches[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	uint32_t index_launch_count = 0, core_launch_count = 0;
	const uint32_t head_count =
		b->tensor_layer == NULL ?
			DS41F_HEADS_VALUE :
			DS41F_HEADS_VALUE / b->tensor_layer->rank_count;
	const uint32_t first_head = b->tensor_layer == NULL ?
					    0 :
					    b->tensor_layer->rank * head_count;
	const struct ds41f_attention_state_description state_description = {
		DS41F_ARRAY(STEP),
		DS41F_ARRAY(ROTATION),
		DS41F_ARRAY(QUERY_RANK),
		DS41F_WEIGHTS(QUERY_NORM)->stored,
		DS41F_ARRAY(QUERY_NORMED),
		DS41F_ARRAY(WINDOW_INPUT),
		DS41F_WEIGHTS(WINDOW_NORM)->stored,
		ring,
		{ 0 },
		{ 0 },
		{ 0 },
		{ 0 },
		pool_input,
		DS41F_ARRAY(COMPRESSOR_SCORE),
		{ card->compressor_offset[layer],
		  sessions * DS41F_COMPRESSOR_SESSION_BYTES },
		DS41F_WEIGHTS(COMPRESSOR_NORM)->stored,
		DS41F_ARRAY(LATENT),
		pool,
		DS41F_ARRAY(KEY_INPUT),
		DS41F_WEIGHTS(KEY_NORM)->stored,
		keys,
		b->rows,
		(uint32_t)sessions,
		context,
		ratio != 0 ? 1u : 0u,
		0,
		0, /* the queries are a launch of their own, below: a chunk's may be no range here (heads_narrow) */
		has_index ? 1u : 0u,
		writes_pool ? ratio : 0,
		writes_pool ? plan->pool_records : 0u,
		has_index ? plan->key_records : 0u,
		writes_pool ? key_share : 0u
	};
	const struct ds41f_attention_query_norm_description query_norm = {
		DS41F_ARRAY(QUERY_RANK), DS41F_WEIGHTS(QUERY_NORM)->stored,
		DS41F_ARRAY(QUERY_NORMED), b->rows, 0
	};
	const struct ds41f_attention_queries_description queries = {
		DS41F_ARRAY(ROTATION),
		DS41F_ARRAY(HEADS),
		DS41F_ARRAY(QUERIES),
		DS41F_ARRAY(INDEX_HEADS),
		DS41F_ARRAY(INDEX_QUERIES),
		b->rows,
		ratio != 0 ? 1u : 0u,
		first_head,
		head_count,
		has_index ? 1u : 0u,
		0,
		has_index ? plan->key_records : 0u
	};
	const uint32_t candidate_role =
		layer == DS41F_CANDIDATE_SOURCE ?
			DS41F_INDEX_CANDIDATES_SOURCE :
		(DS41F_CANDIDATE_READERS >> layer & 1u) != 0 ?
			DS41F_INDEX_CANDIDATES_READER :
			DS41F_INDEX_CANDIDATES_NONE;
	const uint64_t row_scores =
		candidate_role == DS41F_INDEX_CANDIDATES_READER ?
			DS41F_CONTEXT_WITHOUT_CANDIDATES :
			entries;
	/* index_span, span_core: a span's rows of the view from index_row_first on, their scores in a TP stage's
	 * attention core scratch (index_scans) or a PP card's own array (attention_spans) */
	const bool grouped = b->index_grouped;
	const struct ds41f_index_scan_description scan = {
		DS41F_ARRAY(STEP),
		keys,
		DS41F_ARRAY(INDEX_QUERIES),
		DS41F_ARRAY(INDEX_WEIGHTS),
		{ grouped && b->tensor_layer != NULL ?
			  b->tensor_layer->index_scores.byte_offset :
			  DS41F_ARRAY(INDEX_SCORES).byte_offset,
		  rows * row_scores * DS41F_INDEX_SCORE_BYTES },
		{ card->selection_offset[layer] + selection_into,
		  rows * DS41F_SELECTION_ROW_BYTES },
		candidate_role != DS41F_INDEX_CANDIDATES_NONE ?
			DS41F_ARRAY(CANDIDATES) :
			ds41f_no_range,
		context,
		(uint32_t)sessions,
		ratio,
		b->rows,
		candidate_role,
		grouped ? b->index_row_first : 0u,
		grouped ? LINEAR_MAXIMUM_ROWS : 0u,
		b->arithmetic_class == ARITHMETIC_CLASS_SM_80 &&
				b->rows >= DS41F_INDEX_CUT_LEAST_ROWS ?
			plan->index_scan_segments :
		ds41f_step_shell_scan(b) && !is_draft &&
				plan->key_records == 0 ?
			STEP_SHELL_INDEX_SEGMENTS :
		is_thin && !is_draft && plan->key_records == 0 &&
				b->arithmetic_class == ARITHMETIC_CLASS_SM_80 &&
				b->rows <= LINEAR_MAXIMUM_ROWS ?
			(b->rows == 1u ? STEP_INDEX_LONE_SEGMENTS :
					 STEP_INDEX_SEGMENTS) :
			0u,
		has_index ? plan->key_records : 0u,
		key_share,
		/* a prompt chunk's span of a pooled layer, whole or half (--index_span_kernels) */
		b->scan.span_scan != BACKEND_NO_KERNEL &&
				b->rows >= DS41F_INDEX_SPAN_LEAST_ROWS &&
				ratio == DS41F_POOLED_RATIO ?
			1u :
			0u
	};
	/* index_share: a layer that scores every entry in a program that shares (the bank), two rows a rank */
	const bool index_shared =
		has_index && b->tensor_layer != NULL &&
		b->tensor_layer->index_share_bank != 0 && key_share == 0 &&
		candidate_role != DS41F_INDEX_CANDIDATES_READER &&
		entries >= DS41F_INDEX_SHARE_LEAST_ENTRIES;
	const struct ds41f_index_scan_description scanned =
		index_shared ? index_share_rows(scan, b->tensor_layer->rank,
						row_scores) :
			       scan;
	const struct ds41f_attention_core_description core = {
		DS41F_ARRAY(STEP),
		DS41F_ARRAY(QUERIES),
		ring,
		pool,
		{ card->selection_offset[group] + selection_into,
		  rows * DS41F_SELECTION_ROW_BYTES },
		DS41F_WEIGHTS(SINK)->stored,
		DS41F_ARRAY(ROTATION),
		DS41F_ARRAY(ATTENTION_OUTPUT),
		DS41F_ARRAY(ATTENTION_SCORES),
		b->rows,
		(uint32_t)sessions,
		context,
		ratio,
		first_head,
		head_count,
		is_draft ? LINEAR_ORDER_FIXED : b->plan->limits.linear_order,
		b->arithmetic_class,
		is_draft ? DS41F_ATTENTION_CORE_WINDOW_BLOCK :
			   DS41F_ATTENTION_CORE_WINDOW_CAUSAL,
		0,
		0,
		b->core_heads,
		ratio != 0 ? plan->pool_records : 0u,
		b->core_row_first,
		/* a chunk's core; a slab's and a thin step's keep the fewer launches */
		plan->core_softmax_once && b->rows >= DS41F_SPAN_ROWS ? 1u : 0u,
		span_is_joined(b, ratio) ? DS41F_ATTENTION_CORE_ROWS_SPAN :
		rank_is_joined(b, layer, ratio) ?
					   DS41F_ATTENTION_CORE_ROWS_RANK :
		!ds41f_row_blocks_apply(b, b->rows) ? 0u :
		plan->core_row_joined ? DS41F_ATTENTION_CORE_ROWS_JOINED :
					1u
	};
	struct linear_trunk_bfloat16_description groups = {
		.values = DS41F_ARRAY(ATTENTION_OUTPUT),
		.output = DS41F_ARRAY(GROUPS),
		.row_count = b->rows,
		.segment_count = b->tensor_layer == NULL ?
					 DS41F_OUTPUT_GROUPS :
					 DS41F_OUTPUT_GROUPS /
						 b->tensor_layer->rank_count
	};
	/* front_branch, a thin TP step's whole attention site: its front as the input front, then the coefficient front
     * as a graph side branch (it reads the streams, which nothing writes before the site's post, and writes post,
     * comb and the next pre, which the input front read before it) beside the products, the core and the sum,
     * joined at the post: the same launches' bits (ds41f_site_front_records.h), the mix project off the chain */
	const bool front_branch =
		DS41F_OFFICIAL_HC_ROWS(b->plan->limits) == 0 && is_thin &&
		b->front_branch != 0 && b->tensor_layer != NULL &&
		!fused_projection &&
		(steps & (DS41F_SITE_MIX | DS41F_SITE_POST)) ==
			(DS41F_SITE_MIX | DS41F_SITE_POST);
	const uint32_t side_launch = b->made->cards[b->card].launch_count +
				     1u; /* the coefficient front's place */
	result_status status =
		front_branch ?
			ds41f_site_front_of(b, weights, false, NULL,
					    DS41F_SITE_FRONT_KIND_INPUT) :
			DS41F_OK;
	status = front_branch ? DS41F_THEN(ds41f_site_front_of(
					b, weights, false, NULL,
					DS41F_SITE_FRONT_KIND_COEFFICIENTS)) :
				status;
	status = front_branch ?
			 status :
		 (steps & DS41F_SITE_MIX) != 0 ?
			 (is_thin && DS41F_OFFICIAL_HC_ROWS(b->plan->limits) ==
						  0 ?
				  ds41f_site_front(b, weights, false, NULL) :
				  ds41f_site_begin(b, weights, false, site))

		 :
		 (steps & (DS41F_SITE_POST | DS41F_SITE_POST_ONLY)) != 0 ?
			 ds41f_site_prepare(b, weights, false, site) :
			 DS41F_OK;
	/* draft_bf16_operands: a thin draft site front's rows carried again (the front's own operands are E4M3) */
	if (is_draft && is_thin && !front_branch &&
	    (steps & DS41F_SITE_MIX) != 0 &&
	    b->draft_carry_kernel != BACKEND_NO_KERNEL)
		status = DS41F_THEN(
			ds41f_quantize(b, DS41F_ARRAY(HIDDEN), DS41F_HIDDEN));
	if (is_thin && !fused_projection && (steps & DS41F_SITE_POST) != 0) {
		status =
			DS41F_THEN(ds41f_site_prepare(b, weights, false, site));
	}
	status = (steps & (DS41F_STATE_WRITES | DS41F_STATE_POOL)) == 0 ?
			 status :
			 DS41F_THEN(ds41f_attention_state_prepare(
				 &state_description, b->arena, &b->state,
				 state));
	if ((steps & DS41F_INPUT_PRODUCTS) != 0) {
		/* wq_a and wkv that read the hidden BF16 rows (an EXL3 layer's by exl3_trunk_bfloat16, a FITQ 2.0
		 * folder's): no quantization of them in a chunked or BATCH step (an n-gram layer quantizes its own
		 * values; launches_untrimmed: as before) */
		const bool unread =
			(ds41f_fitq2_matrix(DS41F_WEIGHTS(QUERY_DOWN)) &&
			 ds41f_fitq2_matrix(DS41F_WEIGHTS(WINDOW))) ||
			(is_exl3 && b->tensor_layer != NULL &&
			 !b->tensor_layer->launches_untrimmed);
		status = (is_thin &&
			  DS41F_OFFICIAL_HC_ROWS(b->plan->limits) == 0) ||
					 unread ?
				 status :
				 DS41F_THEN(ds41f_quantize(
					 b, DS41F_ARRAY(HIDDEN), DS41F_HIDDEN));
		status = DS41F_THEN(input_products(b, DS41F_WEIGHTS(QUERY_DOWN),
						   DS41F_WEIGHTS(WINDOW),
						   bf16_rows));
	}
	if (status == DS41F_OK &&
	    DS41F_OFFICIAL_REFERENCE(b->plan->limits) != 0) {
		state[DS41F_ATTENTION_STATE_PREPARE].kernel =
			b->official.window;
		state[DS41F_ATTENTION_STATE_PREPARE].grid[0] =
			state[DS41F_ATTENTION_STATE_PREPARE].grid[1] = 1;
		state[DS41F_ATTENTION_STATE_PREPARE].block[0] =
			DS41F_OFFICIAL_STATE_THREADS;
		state[DS41F_ATTENTION_STATE_COMPRESSOR].kernel =
			b->official.compressor;
		state[DS41F_ATTENTION_STATE_COMPRESSOR].block[0] =
			DS41F_OFFICIAL_STATE_THREADS;
		state[DS41F_ATTENTION_STATE_KEY].kernel = b->official.key;
		state[DS41F_ATTENTION_STATE_KEY].block[0] =
			DS41F_OFFICIAL_STATE_THREADS;
	}
	if ((steps & DS41F_STATE_WRITES) != 0) {
		if (DS41F_OFFICIAL_REFERENCE(b->plan->limits) != 0)
			status = DS41F_THEN(ds41f_official_norm(
				b, DS41F_ARRAY(QUERY_RANK),
				DS41F_WEIGHTS(QUERY_NORM)->stored,
				DS41F_ARRAY(QUERY_NORMED), DS41F_QUERY_RANK));
		status = DS41F_THEN(
			ds41f_put(b, &state[DS41F_ATTENTION_STATE_PREPARE]));
	}
	if ((steps & DS41F_WINDOW_WRITES) !=
	    0) { /* the prepare's window part by its device code (its qr: QUERY_NORM's) */
		const struct ds41f_attention_window_description window = {
			DS41F_ARRAY(STEP),
			DS41F_ARRAY(ROTATION),
			DS41F_ARRAY(WINDOW_INPUT),
			DS41F_WEIGHTS(WINDOW_NORM)->stored,
			ring,
			b->rows,
			(uint32_t)sessions,
			context,
			ratio != 0 ? DS41F_ATTENTION_ROTATION_POOLED :
				     DS41F_ATTENTION_ROTATION_WINDOW_ONLY,
			0
		};
		status = DS41F_THEN(ds41f_attention_window_prepare(
			&window, b->arena, &b->state, ds41f_slots(b, 1)));
	}
	if ((steps & DS41F_POOL_PRODUCTS) != 0 &&
	    writes_pool) { /* the pool's entry's products (2.1 launch 10) */
		/* pool_gather: the rank's part of the half's rows (gather_share's), then those rows gathered */
		const bool gathered = ds41f_pool_gather_applies(b);
		const uint32_t view = b->view, first = b->first_row,
			       all_rows = b->rows;
		uint32_t own_first = 0, own_rows = all_rows;
		if (gathered) {
			ds41f_gather_share(b, all_rows, LINEAR_MAXIMUM_ROWS,
					   &own_first, &own_rows);
			ds41f_rows_select(b, view, first + own_first, own_rows);
		}
		const struct linear_range products =
			gathered ?
				ds41f_packed_rows(b, DS41F_ARRAY_COMPRESSOR_KV,
						  kv_row_bytes) :
				pool_input;
		status = own_rows == 0 ? status :
					 DS41F_THEN(ds41f_dense(
						 b, DS41F_WEIGHTS(COMPRESSOR),
						 DS41F_ARRAY(HIDDEN), products,
						 ratio == DS41F_POOLED_RATIO ?
							 DS41F_ELEMENT_F32 :
							 DS41F_ELEMENT_BF16,
						 0, 1.0f));
		status = ratio != DS41F_POOLED_RATIO || own_rows == 0 ?
				 status :
				 DS41F_THEN(ds41f_dense(
					 b, DS41F_WEIGHTS(COMPRESSOR_GATE),
					 DS41F_ARRAY(HIDDEN),
					 DS41F_ARRAY(COMPRESSOR_SCORE),
					 DS41F_ELEMENT_F32, 0, 1.0f));
		if (gathered) {
			ds41f_rows_select(b, view, first, all_rows);
			status = DS41F_THEN(ds41f_pool_rows_gather(
				b, kv_row_bytes, first + own_first, own_rows,
				ratio == DS41F_POOLED_RATIO));
		}
	}
	status = (steps & DS41F_POOL_CHUNK) == 0 || !writes_pool ?
			 status :
			 DS41F_THEN(ds41f_attention_pool_prepare(
				 &state_description, b->arena, &b->state,
				 state));
	/* the pool's entry, its key (2.1: 11 to 13) */
	if ((steps &
	     (DS41F_STATE_WRITES | DS41F_STATE_POOL | DS41F_POOL_CHUNK)) != 0 &&
	    writes_pool) {
		const bool deferred_slots = (steps & DS41F_POOL_CHUNK) != 0 &&
					    b->made->program.kind ==
						    PROGRAM_BATCH &&
					    ratio == DS41F_POOLED_RATIO;
		struct ds41f_attention_compressor_arguments compressor;
		if (deferred_slots) {
			memcpy(&compressor,
			       state[DS41F_ATTENTION_STATE_COMPRESSOR].argument,
			       sizeof(compressor));
			compressor.slot_mode =
				DS41F_ATTENTION_COMPRESSOR_SLOTS_DEFER;
			memcpy(state[DS41F_ATTENTION_STATE_COMPRESSOR].argument,
			       &compressor, sizeof(compressor));
		}
		status = DS41F_THEN(
			ds41f_put(b, &state[DS41F_ATTENTION_STATE_COMPRESSOR]));
		if (deferred_slots) {
			compressor.slot_mode =
				DS41F_ATTENTION_COMPRESSOR_SLOTS_KEEP;
			memcpy(state[DS41F_ATTENTION_STATE_COMPRESSOR].argument,
			       &compressor, sizeof(compressor));
			status = DS41F_THEN(ds41f_put(
				b, &state[DS41F_ATTENTION_STATE_COMPRESSOR]));
		}
		status = DS41F_THEN(key_products(b, DS41F_WEIGHTS(KEY)));
		status = DS41F_THEN(
			ds41f_put(b, &state[DS41F_ATTENTION_STATE_KEY]));
	}
	if ((steps & DS41F_QUERY_NORM) != 0) {
		status = DS41F_OFFICIAL_REFERENCE(b->plan->limits) != 0 ?
				 DS41F_THEN(ds41f_official_norm(
					 b, DS41F_ARRAY(QUERY_RANK),
					 DS41F_WEIGHTS(QUERY_NORM)->stored,
					 DS41F_ARRAY(QUERY_NORMED),
					 DS41F_QUERY_RANK)) :
				 DS41F_THEN(ds41f_attention_query_norm_prepare(
					 &query_norm, b->arena, &b->state,
					 ds41f_slots(b, 1)));
	}
	if ((steps & DS41F_QUERY_PRODUCTS) != 0) {
		/* a TP rank's wq_b writes its heads compact; its queries read them there when they take these rows: in
		 * this
         * call, or a chunk of one span and one piece (its queries over the span, the products over the piece); else
         * (and launches_untrimmed) the heads copied into the full rows */
		const bool compact_heads =
			b->tensor_layer != NULL &&
			!b->tensor_layer->launches_untrimmed &&
			((steps & DS41F_QUERIES) != 0 ||
			 (b->slab_count > 1u && b->half_view_first == 0 &&
			  b->chunk_rows <= DS41F_SPAN_ROWS &&
			  b->first_row == b->chunk_first &&
			  b->rows == b->chunk_rows));
		b->compact_layer = layer;
		b->compact_first_row = b->first_row;
		b->compact_rows = compact_heads ? b->rows : 0u;
		status = DS41F_THEN(query_products(
			b, DS41F_WEIGHTS(QUERY_UP),
			has_index ? DS41F_WEIGHTS(INDEX_QUERY_UP) : NULL,
			bf16_rows, b->tensor_layer != NULL && !compact_heads,
			first_head, head_count));
	}
	if ((steps & DS41F_INDEX_WEIGHTS_PRODUCT) != 0 &&
	    has_index) { /* the indexer's weights (2.1 launch 8) */
		status = DS41F_THEN(ds41f_dense(
			b, DS41F_WEIGHTS(INDEX_WEIGHTS), DS41F_ARRAY(HIDDEN),
			DS41F_ARRAY(INDEX_WEIGHTS), DS41F_ELEMENT_BF16, 0,
			index_weights_scale));
	}
	if ((steps & DS41F_QUERIES) !=
	    0) { /* the queries (2.1 launch 9): the state's QUERIES launch alone */
		struct ds41f_attention_queries_description read = queries;
		if (b->compact_rows != 0 &&
		    b->compact_layer ==
			    layer) { /* wq_b's compact rows: these rows, or refused */
			read.heads =
				b->tensor_layer != NULL &&
						b->first_row ==
							b->compact_first_row &&
						b->rows == b->compact_rows ?
					b->tensor_layer->compact :
					ds41f_no_range;
			read.heads_compact = 1;
		}
		if (DS41F_OFFICIAL_REFERENCE(b->plan->limits) != 0) {
			const struct ds41f_official_rope_description rotated = {
				DS41F_ARRAY(HEADS),
				{ DS41F_ARRAY(ROTATION).byte_offset +
					  (uint64_t)(ratio != 0 ? 1u : 0u) *
						  (uint64_t)
							  DS41F_OFFICIAL_ROPE_WIDTH *
						  sizeof(float),
				  (size_t)DS41F_OFFICIAL_ROPE_WIDTH *
					  sizeof(float) },
				DS41F_ARRAY(QUERIES),
				DS41F_HEAD_DIMS,
				DS41F_HEADS_VALUE,
				1,
				0
			};
			status = DS41F_THEN(ds41f_official_rope_prepare(
				&rotated, b->arena, b->official.rope,
				ds41f_slots(b, 1)));
			if (has_index && status == DS41F_OK) {
				struct kernel_launch launch;
				status = ds41f_attention_queries_prepare(
					&read, b->arena, &b->state, &launch);
				launch.kernel = b->official.index_queries;
				launch.grid[0] = DS41F_INDEX_HEADS;
				launch.grid[1] =
					launch.grid[LAUNCH_DIMENSIONS - 1u] = 1;
				launch.block[0] = DS41F_OFFICIAL_STATE_THREADS;
				status = DS41F_THEN(ds41f_put(b, &launch));
			}
		} else {
			status = DS41F_THEN(ds41f_attention_queries_prepare(
				&read, b->arena, &b->state, ds41f_slots(b, 1)));
		}
		queries_note(b, layer);
	}
	if (key_share != 0 && (steps & DS41F_SCAN_MERGE) != 0)
		status = DS41F_THEN(key_shares_selection(b, &scan, steps));
	if ((steps & (DS41F_CORE | DS41F_SCAN | DS41F_CORE_ALONE)) !=
	    0) { /* the scan, the core (chunk_core: either alone) */
		if (has_index && (steps & DS41F_CORE_ALONE) == 0 &&
		    DS41F_OFFICIAL_REFERENCE(b->plan->limits) != 0) {
			status = DS41F_THEN(ds41f_official_index_prepare(
				&scan, b->arena, b->official.index,
				&index_launches[0]));
			index_launch_count = 1;
		} else {
			status = has_index && (steps & DS41F_CORE_ALONE) == 0 &&
						 scanned.row_count != 0 ?
					 DS41F_THEN(ds41f_index_scan_prepare(
						 &scanned, b->arena, &b->scan,
						 index_launches,
						 &index_launch_count)) :
					 status;
		}
		for (uint32_t launch = 0;
		     status == DS41F_OK && launch < index_launch_count;
		     launch++) {
			status = ds41f_put(b, &index_launches[launch]);
		}
		if (key_share != 0 && (steps & DS41F_CORE_ALONE) == 0)
			status = DS41F_THEN(
				key_shares_selection(b, &scan, steps));
		if (index_shared && (steps & DS41F_CORE_ALONE) == 0) {
			const uint64_t bank = b->tensor_layer->index_share_bank;
			status = DS41F_THEN(ds41f_index_share_gather(
				b, bank, scan.selection.byte_offset,
				DS41F_SELECTION_ROW_BYTES));
			if (candidate_role == DS41F_INDEX_CANDIDATES_SOURCE)
				status = DS41F_THEN(ds41f_index_share_gather(
					b,
					bank + ds41f_index_share_bank_bytes(
						       DS41F_SELECTION_ROW_BYTES),
					scan.candidates.byte_offset,
					DS41F_CANDIDATES_ROW_BYTES));
		}
		/* a TP rank's core writes its heads into the compact rows alone when wo_a takes them next from there:
		 * in this
         * call, or a chunk of one piece (its slabs' cores at their rows in, wo_a over the piece); else (and
         * launches_untrimmed) the full rows and the copy */
		struct ds41f_attention_core_description written =
			core; /* core_heads: more blocks, the same bits */
		/* a full program's decoder layer: the rows the engine's prefill cone marks past it run no core */
		written.cone_layer =
			b->made->program.kind == PROGRAM_FULL && !is_draft &&
					layer >= DS41F_DECODER_FIRST_LAYER &&
					layer < DS41F_LAYERS ?
				layer :
				0u;
		/* core_compact_halves (ds41f_tp_stage.h): a split half's core too (a half selected: its wo_a takes the
         * rows from the half's first; a chunk's core of a program with half views keeps the copy, its wo_a may run a
         * half at a time: a non-pipelined split layer) */
		const bool halves_compact =
			b->tp_description != NULL && b->tensor_layer != NULL &&
			b->chunk_view != 0 &&
			b->tp_description->stages[b->card]
				->description.core_compact_halves;
		const bool chunk_compact =
			b->slab_count > 1u && ds41f_piece_count_of(b) == 1u &&
			(b->half_view_first == 0 || halves_compact);
		b->core_compact =
			b->tensor_layer != NULL &&
			!b->tensor_layer->launches_untrimmed &&
			((steps & DS41F_OUTPUT_PRODUCTS) != 0 || chunk_compact);
		b->core_compact_layer = layer;
		b->core_compact_first = (steps & DS41F_OUTPUT_PRODUCTS) == 0 &&
							chunk_compact ?
						b->chunk_first :
						b->first_row;
		if (b->core_compact && (steps & DS41F_SCAN) == 0) {
			const uint64_t row_bytes = (uint64_t)head_count *
						   DS41F_HEAD_DIMS * DS41F_BF16;
			const uint64_t into =
				(uint64_t)(b->first_row -
					   b->core_compact_first) *
				row_bytes;
			written.output =
				b->tensor_layer->compact.byte_count >=
						into + b->rows * row_bytes ?
					(struct linear_range){
						b->tensor_layer->compact
								.byte_offset +
							into,
						b->rows * row_bytes
					} :
					ds41f_no_range;
			written.output_compact = 1;
		}
		if ((steps & DS41F_SCAN) == 0 && b->plan->math_overlay &&
		    ds41f_prefill_math(b, DS41F_FAST_DENSE) &&
		    !written.output_compact)
			return STATUS_INVALID_ARGUMENT;
		if ((steps & DS41F_SCAN) == 0 &&
		    DS41F_OFFICIAL_REFERENCE(b->plan->limits) != 0) {
			status = DS41F_THEN(ds41f_official_attention_prepare(
				&written,
				DS41F_OFFICIAL_ATTENTION_QUERY_BFLOAT16 |
					DS41F_OFFICIAL_ATTENTION_RING_BFLOAT16,
				b->arena, b->official.attention,
				&core_launches[0]));
			core_launch_count = 1;
		} else if (is_thin && !is_draft && (steps & DS41F_SCAN) == 0) {
			status = DS41F_THEN(ds41f_attention_core_step_prepare(
				&written, b->arena, &b->core, core_launches,
				&core_launch_count));
		} else {
			status =
				(steps & DS41F_SCAN) != 0 ?
					status :
					DS41F_THEN(ds41f_attention_core_prepare(
						&written, b->arena, &b->core,
						core_launches,
						&core_launch_count));
		}
		/* Only an actual rank pair has the FP16 pool, order and head shape of the online kernel.
		 * Keep its checked record, including compact output and row offsets. */
		if (status == DS41F_OK &&
		    written.row_blocks == DS41F_ATTENTION_CORE_ROWS_RANK &&
		    ds41f_prefill_math(b, DS41F_FAST_ATTENTION) &&
		    core_launch_count ==
			    DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES &&
		    core_launches[0].kernel ==
			    b->core.attention_core_rank_scores) {
			struct kernel_launch *const online = &core_launches[0];
			status = b->backend->kernel_prepare(
				b->cards[b->card], DS41F_MODULE_ATTENTION_CORE,
				DS41F_KERNEL_ATTENTION_CORE_RANK_ONLINE,
				DS41F_ATTENTION_CORE_ARGUMENT_BYTES,
				&online->kernel);
			online->grid[LAUNCH_DIMENSIONS - 1] = 1u;
			online->block[0] = DS41F_ATTENTION_CORE_ONLINE_THREADS;
			online->dynamic_shared_byte_count =
				DS41F_ATTENTION_CORE_ONLINE_SHARED_BYTES;
			core_launch_count = 1;
		}
		if (status == DS41F_OK)
			ds41f_step_shell_core(b, &written, core_launches,
					      core_launch_count);
		for (uint32_t launch = 0;
		     status == DS41F_OK && launch < core_launch_count;
		     launch++) {
			status = ds41f_put(b, &core_launches[launch]);
		}
	}
	if ((steps & DS41F_OUTPUT_PRODUCTS) != 0) {
		if (DS41F_OFFICIAL_REFERENCE(b->plan->limits) != 0)
			status = DS41F_THEN(ds41f_official_roundtrip(
				b, DS41F_ARRAY(ATTENTION_OUTPUT),
				DS41F_HEADS_VALUE * DS41F_HEAD_DIMS));
		const bool core_compact = b->tensor_layer != NULL &&
					  b->core_compact &&
					  b->core_compact_layer == layer;
		if (core_compact) /* the core's compact rows from this step's first row, or refused */
			groups.values = b->first_row == b->core_compact_first ?
						b->tensor_layer->compact :
						ds41f_no_range;
		if (b->tensor_layer != NULL && !core_compact) {
			struct linear_range core_values =
				DS41F_ARRAY(ATTENTION_OUTPUT);
			const uint64_t into = (uint64_t)first_head *
					      DS41F_HEAD_DIMS * DS41F_BF16;
			core_values.byte_offset += into;
			core_values.byte_count -= into;
			groups.values = b->tensor_layer->compact;
			status = DS41F_THEN(ds41f_tensor_row_copy(
				b, core_values, groups.values,
				head_count * DS41F_HEAD_DIMS,
				DS41F_HEADS_VALUE * DS41F_HEAD_DIMS,
				head_count * DS41F_HEAD_DIMS));
		}
		status = DS41F_THEN(ds41f_matrix_of(
			b, DS41F_WEIGHTS(OUTPUT_GROUPS),
			LINEAR_FAMILY_TRUNK_BFLOAT16, &groups.matrix));
		const bool exact_dense = b->tensor_layer != NULL &&
					 b->tensor_layer->exact_dense;
		if (exact_dense) {
			/* the rank's two groups (full-K wo_a rows) into its owner slot; all eight gathered row-major;
             * wo_b's 1280 owned outputs over the full K = 8192 into the slot again; the complete sublayer output
             * gathered */
			const uint32_t group_width =
				groups.matrix.shape.output_size;
			const uint32_t owned =
				DS41F_WEIGHTS(OUTPUT)->shape.output_size;
			/* a piece of a chunked step (more than 8 rows): the products over the piece, the gathers a slab
			 * at
		     * a time */
			const bool wide = b->rows > LINEAR_MAXIMUM_ROWS;
			groups.output = wide ? ds41f_dense_own(b, group_width) :
					       ds41f_dense_slot(b, group_width);
			status = DS41F_THEN(ds41f_groups_product(
				b, &groups, groups_workspace(b, layer),
				DS41F_WEIGHTS(OUTPUT_GROUPS)->fold_reference));
			status = DS41F_THEN(
				wide ? ds41f_dense_gather_slabs(
					       b, 0, group_width,
					       DS41F_ARRAY(GROUPS)) :
				       ds41f_dense_gather(b, 0, group_width,
							  DS41F_ARRAY(GROUPS)));
			const struct linear_range own_outputs =
				wide ? ds41f_dense_own(b, owned) :
				       ds41f_dense_slot(b, owned);
			if (is_exl3) {
				status = DS41F_THEN(ds41f_exl3_trunk_bfloat16(
					b, DS41F_WEIGHTS(OUTPUT),
					DS41F_ARRAY(GROUPS), own_outputs,
					false));
			} else {
				status = DS41F_THEN(ds41f_quantize(
					b, DS41F_ARRAY(GROUPS),
					DS41F_WEIGHTS(OUTPUT)
						->shape.input_size));
				status = DS41F_THEN(ds41f_trunk(
					b, DS41F_WEIGHTS(OUTPUT), own_outputs,
					NULL, ds41f_no_range));
			}
			status = DS41F_THEN(
				wide ? ds41f_dense_gather_slabs(
					       b, 1, owned,
					       DS41F_ARRAY(SUBLAYER_OUTPUT)) :
				       ds41f_dense_gather(
					       b, 1, owned,
					       DS41F_ARRAY(SUBLAYER_OUTPUT)));
		} else if (DS41F_OFFICIAL_REFERENCE(b->plan->limits) == 0 &&
			   is_thin &&
			   !ds41f_fitq2_matrix(DS41F_WEIGHTS(OUTPUT_GROUPS)) &&
			   b->arithmetic_class ==
				   ARITHMETIC_CLASS_SM_120_NATIVE) {
			const struct ds41f_attention_groups_description
				fused_groups = { groups.matrix,
						 groups.values,
						 groups.output,
						 DS41F_ARRAY(ROW_CODES),
						 DS41F_ARRAY(ROW_EXPONENTS),
						 DS41F_ARRAY(ROW_OPERANDS),
						 b->rows,
						 groups.segment_count };
			status = DS41F_THEN(ds41f_attention_groups_prepare(
				&fused_groups, b->arena, &b->linear, &b->output,
				ds41f_slots(b, 1)));
		} else {
			status = DS41F_THEN(ds41f_groups_product(
				b, &groups, groups_workspace(b, layer),
				DS41F_WEIGHTS(OUTPUT_GROUPS)->fold_reference));
			/* an EXL3 layer's wo_b (exl3_trunk_bfloat16 below) and a FITQ 2.0 folder's read the
			 * groups' BF16 rows: no quantization of them (launches_untrimmed: as before) */
			const bool unread =
				is_output_fitq2 ||
				(bf16_rows && !fused_projection &&
				 b->tensor_layer != NULL &&
				 !b->tensor_layer->launches_untrimmed);
			status = unread ? status :
					  DS41F_THEN(ds41f_quantize(
						  b, DS41F_ARRAY(GROUPS),
						  DS41F_WEIGHTS(OUTPUT)
							  ->shape.input_size));
		}
		if (exact_dense) {
			/* wo_b and its gather are above */
		} else if (fused_projection) {
			struct ds41f_attention_projection_description
				projection = {
					.codes = DS41F_ARRAY(ROW_CODES),
					.exponents = DS41F_ARRAY(ROW_EXPONENTS),
					.operands = DS41F_ARRAY(ROW_OPERANDS),
					.output = DS41F_ARRAY(SUBLAYER_OUTPUT),
					.streams = DS41F_ARRAY(STREAMS),
					.post = DS41F_ARRAY(POST),
					.comb = DS41F_ARRAY(COMB),
					.row_count = b->rows
				};
			status = DS41F_THEN(ds41f_matrix_of(
				b, DS41F_WEIGHTS(OUTPUT), DS41F_TRUNK,
				&projection.matrix));
			status = DS41F_THEN(ds41f_attention_projection_prepare(
				&projection, b->arena, &b->linear, &b->output,
				ds41f_slots(b, 1)));
		} else if (bf16_rows || is_output_fitq2) {
			status = DS41F_THEN(ds41f_exl3_trunk_bfloat16(
				b, DS41F_WEIGHTS(OUTPUT), DS41F_ARRAY(GROUPS),
				DS41F_ARRAY(SUBLAYER_OUTPUT), true));
		} else {
			status = DS41F_THEN(
				ds41f_trunk(b, DS41F_WEIGHTS(OUTPUT),
					    DS41F_ARRAY(SUBLAYER_OUTPUT), NULL,
					    ds41f_no_range));
		}
	}
	if ((steps & (DS41F_SITE_POST | DS41F_SITE_SUM)) != 0 &&
	    b->tensor_layer != NULL && !b->tensor_layer->exact_dense)
		status = DS41F_THEN(ds41f_tensor_complete_slabs(
			b, 0, DS41F_ARRAY(SUBLAYER_OUTPUT), ds41f_no_range));
	status =
		(steps & (DS41F_SITE_POST | DS41F_SITE_POST_ONLY)) != 0 &&
				!fused_projection ?
			DS41F_THEN(ds41f_put(b, &site[DS41F_HYPER_SITE_POST])) :
			status;
	if (front_branch &&
	    status ==
		    DS41F_OK) /* the side run (the coefficient front), its resume and its join (the post) */
		ds41f_front_branch_mark(b, side_launch);
	return status;
}

/* The steps of layer's n-gram rows (an n-gram layer's) and attention site, in that order. */
MUST_CHECK result_status ds41f_layer_steps(struct ds41f_builder *b,
					   uint32_t layer, uint32_t source,
					   uint32_t group, uint32_t steps)
{
	if (b->sum != NULL) {
		if (ds41f_sum_has_qa(b->sum, layer))
			steps &= ~(uint32_t)DS41F_INPUT_PRODUCTS;
		if (steps == DS41F_SITE_POST_ONLY)
			return ds41f_sum_join(b, false);
		if (layer != 0)
			steps &= ~(uint32_t)(DS41F_ENGRAM_STEPS |
					     DS41F_SITE_MIX);
	}
	const bool has_engram = (DS41F_ENGRAM_LAYERS >> layer & 1u) != 0;
	b->launch_layer = layer + 1u;
	result_status status = has_engram && (steps & DS41F_ENGRAM_STEPS) != 0 ?
				       ds41f_engram_launches(b, layer, steps) :
				       DS41F_OK;
	/* a full program's decoder layer after the first: its wide trunks leave the rows whose output at the layer
     * before nothing reads (the engine's prefill cone: none of the layer's own outputs or window rows of them is
     * read) */
	const uint32_t cone_before = b->trunk_cone_layer;
	b->trunk_cone_layer =
		b->made->program.kind == PROGRAM_FULL &&
				layer > DS41F_DECODER_FIRST_LAYER &&
				layer < DS41F_LAYERS ?
			layer - 1u :
			0u;
	status = (steps & ~(uint32_t)DS41F_ENGRAM_STEPS) != 0 ?
			 DS41F_THEN(attention_launches(b, layer, source, group,
						       steps)) :
			 status;
	b->trunk_cone_layer = cone_before;
	return status;
}
