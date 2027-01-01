/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "ds41f_tp_row_weights.h"
#include "ds41f_tp_model.h"
#include "ds41f_tp_vision.h"
#include "ds41f_sum_card.h"

#include <inttypes.h>
#include <pthread.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "common/hooks.h"
#include "common/refusal.h"
#include "models/deepseek_v41_flash/builder/ds41f_builder.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/exl3/exl3_tc.h"
#include "engine/library/exl3/exl3_tc_load.h"
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_geometry.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_expert_groups.h"
#include "models/model_tensor.h"

#define TP2_MODEL_CARDS DS41F_TP2_PROGRAM_CARDS
#define TP2_MODEL_PRO DS41F_TP2_PRO_CARD
#define TP2_MODEL_SECOND_PAIR DS41F_TP2_PAIR_B_CARD
#define TP2_MODEL_MINIMUM_DRAFT 5u
#define TP2_MODEL_MAXIMUM_DRAFT 7u
#define TP2_FRONT_END_NAME "front_end.tables"

struct initialise_workspace {
	void *memory;
	uint64_t bytes;
	bool borrowed;
	bool bad_free;
};
static _Thread_local struct initialise_workspace *initialise_current;

struct stage_geometry {
	uint32_t first, count, rank, ranks;
};

static const struct stage_geometry
	geometries[DS41F_TP_LAYOUT_COLD_COUNT][TP2_MODEL_CARDS] = {
		{ { 0, 14, 0, 2 },
		  { 0, 14, 1, 2 },
		  { 14, 15, 0, 2 },
		  { 14, 15, 1, 2 },
		  { 29, 11, 0, 1 } },
		{ { 0, 29, 0, 4 },
		  { 0, 29, 1, 4 },
		  { 0, 29, 2, 4 },
		  { 0, 29, 3, 4 },
		  { 29, 11, 0, 1 } },
		{ { 0, 14, 0, 2 },
		  { 0, 14, 1, 2 },
		  { 14, 7, 0, 1 },
		  { 21, 8, 0, 1 },
		  { 29, 11, 0, 1 } },
		{ { 0, DS41F_LAYERS, 0, DS41F_TP4_RANKS },
		  { 0, DS41F_LAYERS, 1, DS41F_TP4_RANKS },
		  { 0, DS41F_LAYERS, DS41F_TP2_RANKS, DS41F_TP4_RANKS },
		  { 0, DS41F_LAYERS, DS41F_TP4_RANKS - 1u, DS41F_TP4_RANKS },
		  { 0, 0, 0, 0 } }
	};

static uint32_t
model_card_count(const struct ds41f_tp2_model_description *description)
{
	return description->tensor_layout == DS41F_TP_LAYOUT_QUAD_ALL ?
		       DS41F_TP4_RANKS :
		       TP2_MODEL_CARDS;
}

static uint32_t
model_result_card(const struct ds41f_tp2_model_description *description)
{
	return description->tensor_layout == DS41F_TP_LAYOUT_QUAD_ALL ?
		       0u :
		       TP2_MODEL_PRO;
}

static uint32_t primary_card(const struct ds41f_tp2_model *model,
			     uint32_t layer)
{
	if (layer >= DS41F_LAYERS)
		return model_result_card(&model->description);
	for (uint32_t card = 0; card < model_card_count(&model->description);
	     card++) {
		const struct stage_geometry *const geometry =
			&geometries[model->description.tensor_layout][card];
		if (geometry->rank == 0 && layer >= geometry->first &&
		    layer - geometry->first < geometry->count)
			return card;
	}
	return TP2_MODEL_CARDS;
}

/* The limits a tensor split takes, or false with the one it does not */
static bool limits_fit(const struct ds41f_tp2_model_description *description)
{
	const struct program_limits *const limits = &description->limits;
	const uint32_t
		rows = limits->row_capacity,
		most_rows =
			rows == DS41F_TP_LARGE_ROWS &&
					description->tensor_layout ==
						DS41F_TP_LAYOUT_QUAD_ALL &&
					description->split_overlap ==
						DS41F_SPLIT_PIPELINE &&
					description->wide_exchange ==
						DS41F_TP_EXCHANGE_CE_RINGS &&
					description->compact_scratch &&
					description->chunk_core &&
					description->exl3_wide_entry &&
					description->queries_piece &&
					description->trunk_mma &&
					!description->exact_output_shards ?
				DS41F_TP_LARGE_ROWS :
			description->split_overlap != 0 ?
				DS41F_TP_SPLIT_MOST_ROWS :
				LINEAR_WIDE_MOST_ROWS;
	const struct {
		const char *what;
		uint32_t value, least, most;
	} limit_of[] = {
		{ "tokens of a context", limits->context_token_limit,
		  DS41F_CONTEXT_WITHOUT_CANDIDATES, UINT32_MAX },
		{ "for the state's width", limits->state_width, STATE_WIDTH_16,
		  STATE_WIDTH_16 },
		{ "for the order of the sums", limits->cmp_order,
		  CMP_ORDER_REFERENCE, CMP_ORDER_REFERENCE },
		{ "draft positions", limits->draft_positions,
		  TP2_MODEL_MINIMUM_DRAFT, TP2_MODEL_MAXIMUM_DRAFT },
		{ description->split_overlap != 0 ?
			  "rows of a chunk in halves (--tp_split_overlap)" :
			  "rows of a chunk without --tp_split_overlap",
		  rows,
		  rows > LINEAR_MAXIMUM_ROWS ? STEP_WIDE_LEAST_ROWS :
					       limits->draft_positions,
		  most_rows }
	};
	for (size_t at = 0; at < sizeof(limit_of) / sizeof(limit_of[0]); at++)
		if (limit_of[at].value < limit_of[at].least ||
		    limit_of[at].value > limit_of[at].most) {
			REFUSED("a tensor split takes %" PRIu32 " to %" PRIu32
				" %s, not %" PRIu32,
				limit_of[at].least, limit_of[at].most,
				limit_of[at].what, limit_of[at].value);
			return false;
		}
	return true;
}

static bool
description_fits(const struct ds41f_tp2_model_description *description)
{
	const struct program_limits *const limits = &description->limits;
	if (description->wire_format > ORDERED_PUSH_BF16 ||
	    description->tensor_layout >= DS41F_TP_LAYOUT_COLD_COUNT ||
	    (description->original_batch &&
	     (description->tensor_layout != DS41F_TP_LAYOUT_QUAD ||
	      !description->batch)) ||
	    (description->original_wide_experts &&
	     (description->tensor_layout != DS41F_TP_LAYOUT_QUAD ||
	      !description->exact_output_shards ||
	      description->original_code_wire ||
	      description->wire_format != 0 || description->batch ||
	      description->split_overlap != 0 ||
	      description->full_split_overlap != 0 ||
	      description->exl3_wide_entry || description->exl3_tc_moe ||
	      limits->row_capacity < STEP_WIDE_LEAST_ROWS ||
	      limits->linear_profile != LINEAR_PROFILE_PRECISION ||
	      limits->linear_order != LINEAR_ORDER_REFERENCE)) ||
	    (description->attention_owner &&
	     !description->exact_output_shards) ||
	    (description->exact_output_shards &&
	     ((description->tensor_layout != DS41F_TP_LAYOUT_QUAD &&
	       description->tensor_layout != DS41F_TP_LAYOUT_QUAD_ALL) ||
	      description->wire_format != 0)) ||
	    (description->tensor_layout == DS41F_TP_LAYOUT_QUAD_ALL &&
	     (description->original_code_wire || description->attention_owner ||
	      description->wire_format != (description->exact_output_shards ?
						   0u :
						   ORDERED_PUSH_BF16) ||
	      (!description->exact_output_shards &&
	       description->exl3_product_order != EXL3_REFERENCE_ORDER))) ||
	    (description->exl3_product_order != EXL3_REFERENCE_ORDER &&
	     (description->tensor_layout != DS41F_TP_LAYOUT_QUAD_ALL ||
	      description->exl3_product_order != EXL3_EIGHT_PART_ORDER)) ||
	    (description->head_shards &&
	     description->tensor_layout != DS41F_TP_LAYOUT_QUAD_ALL) ||
	    (description->exact_dense &&
	     (description->tensor_layout != DS41F_TP_LAYOUT_QUAD_ALL ||
	      !description->exact_output_shards)) ||
	    (description->draft_shards && !description->head_shards) ||
	    (description->draft_layers &&
	     (!description->draft_shards ||
	      !description->replicated_embedding ||
	      description->exact_output_shards ||
	      (description->batch && (!description->batch_draft_rows ||
				      !description->batch_wide_head)))) ||
	    (description->batch &&
	     ((!description->original_batch &&
	       description->tensor_layout != DS41F_TP_LAYOUT_QUAD_ALL) ||
	      description->limits.row_capacity < LINEAR_MAXIMUM_ROWS + 1u)) ||
	    ((description->batch_wide_head ||
	      description->batch_context_slabs) &&
	     !description->batch) ||
	    (description->batch_draft_rows &&
	     (!description->batch ||
	      (description->draft_shards && !description->batch_wide_head))) ||
	    (description->head_stream &&
	     description->tensor_layout != DS41F_TP_LAYOUT_QUAD_ALL) ||
	    description->wide_exchange > DS41F_TP_EXCHANGE_CE_RINGS ||
	    (description->replicated_embedding &&
	     description->tensor_layout != DS41F_TP_LAYOUT_QUAD_ALL) ||
	    (description->embedding_in_host &&
	     !description->replicated_embedding) ||
	    (description->index_key_shares && description->decode_lane) ||
	    (description->images &&
	     (!description->replicated_embedding || description->batch ||
	      description->exact_output_shards || description->decode_lane ||
	      description->image_card >= DS41F_TP4_RANKS))) {
		REFUSED("a tensor split: options that do not go together (layout %" PRIu32
			", wire format %" PRIu32 ", wide exchange %" PRIu32
			", batch %d, images %d)",
			(uint32_t)description->tensor_layout,
			(uint32_t)description->wire_format,
			(uint32_t)description->wide_exchange,
			description->batch, description->images);
		return false;
	}
	if (!limits_fit(description))
		return false;
	for (uint32_t card = 0; card < model_card_count(description); card++) {
		if (description->cards[card].arithmetic_class !=
			    (description->tensor_layout !=
						     DS41F_TP_LAYOUT_QUAD_ALL &&
					     card == TP2_MODEL_PRO ?
				     ARITHMETIC_CLASS_SM_120_NATIVE :
				     ARITHMETIC_CLASS_SM_80) ||
		    description->cards[card].memory_free_bytes >
			    description->cards[card].memory_total_bytes)
			return false;
	}
	return true;
}

/* --session_pool=elastic: the bytes of card's arena its growing session ranges take (the pool backs them as sessions
 * grow), every slot of them, less what the fit keeps backable: one slot's whole context and every other slot's first
 * floor_tokens, in granules of MODEL_TENSOR_POOL_FIT_GRANULE_BYTES and one more, session_range_granules' count, the
 * pool's need (step_pool_need) */
MUST_CHECK static result_status
elastic_growing_bytes(const struct ds41f_plan *plan, uint32_t card,
		      uint32_t floor_tokens, uint64_t *bytes_out)
{
	struct session_range *const ranges =
		calloc((size_t)DS41F_MOST_SESSION_RANGES, sizeof(*ranges));
	if (ranges == NULL)
		return STATUS_OUT_OF_MEMORY;
	const uint32_t count = ds41f_session_ranges_make(plan, ranges);
	const uint64_t granule = MODEL_TENSOR_POOL_FIT_GRANULE_BYTES;
	uint64_t bytes = 0;
	for (uint32_t index = 0; index < count; index++) {
		const struct session_range *const range = &ranges[index];
		if (range->card != card || !session_range_grows(range))
			continue;
		const uint64_t slots = plan->limits.session_capacity;
		const uint64_t whole = session_range_granules(
			range, plan->limits.context_token_limit, granule);
		const uint64_t first =
			session_range_granules(range, floor_tokens, granule);
		const uint64_t every = slots * range->session_stride;
		const uint64_t backed =
			(whole + (slots - 1u) * first) * granule;
		bytes += every > backed ? every - backed : 0;
	}
	free(ranges);
	*bytes_out = bytes;
	return STATUS_OK;
}

MUST_CHECK static result_status stages_create(const struct pack_record *pack,
					      struct ds41f_tp2_model *model)
{
	for (uint32_t card = 0; card < model_card_count(&model->description);
	     card++) {
		const struct stage_geometry *const geometry =
			&geometries[model->description.tensor_layout][card];
		struct ds41f_tp2_stage_description description = {
			.limits = model->description.limits,
			.card = card,
			.rank = geometry->rank,
			.rank_count = geometry->ranks,
			.first_target_layer = geometry->first,
			.target_layer_count = geometry->count,
			.include_embedding =
				card == 0 ||
				(model->description.replicated_embedding &&
				 geometry->first == 0 &&
				 geometry->ranks == DS41F_TP4_RANKS),
			.embedding_in_host =
				model->description.embedding_in_host,
			.include_head_and_draft =
				card == model_result_card(&model->description),
			.exl3_all_targets = model->description.tensor_layout ==
					    DS41F_TP_LAYOUT_QUAD_ALL,
			.exl3_product_order =
				model->description.exl3_product_order,
			.exact_output_shards =
				model->description.exact_output_shards,
			.original_wide_experts =
				model->description.original_wide_experts &&
				card != TP2_MODEL_PRO,
			.original_batch = model->description.original_batch,
			.attention_owner = model->description.attention_owner &&
					   card != TP2_MODEL_PRO,
			.original_code_wire =
				model->description.original_code_wire,
			.head_shards = model->description.head_shards,
			.exact_dense = model->description.exact_dense,
			.draft_shards = model->description.draft_shards,
			.draft_layers = model->description.draft_layers,
			.images = model->description.images,
			.image_encoder = model->description.images &&
					 model->description.image_card == card,
			.batch = model->description.batch,
			.batch_most_rows = model->description.batch_most_rows,
			.batch_wide_head = model->description.batch_wide_head,
			.batch_draft_rows = model->description.batch_draft_rows,
			.batch_context_slabs =
				model->description.batch_context_slabs,
			.batch_thin_bits = model->description.batch_thin_bits,
			.batch_grouped_rows =
				model->description.batch_grouped_rows,
			.batch_tc_paired = model->description.batch_tc_paired,
			.batch_draft_slots_head =
				model->description.batch_draft_slots_head,
			.batch_row_sets = model->description.batch_row_sets,
			.batch_core_once = model->description.batch_core_once,
			.front_branch = model->description.front_branch,
			.core_heads = model->description.core_heads,
			.decode_round_once =
				model->description.decode_round_once,
			.draft_bf16_rows = model->description.draft_bf16_rows,
			.batch_draft_wide = model->description.batch_draft_wide,
			.draft_bf16_operands =
				model->description.draft_bf16_operands,
			.ring_column_owners =
				model->description.ring_column_owners,
			.ring_live_rows = model->description.ring_live_rows,
			.head_stream = model->description.head_stream,
			.exl3_fast_products =
				model->description.exl3_fast_products,
			.exl3_wide_entry = model->description.exl3_wide_entry,
			.exl3_tc_moe = model->description.exl3_tc_moe,
			.exl3_tc_product_blocks =
				model->description.exl3_tc_product_blocks,
			.exl3_expert_rotation =
				model->description.exl3_expert_rotation,
			.trunk_shape_slices =
				model->description.trunk_shape_slices,
			.head_mma = model->description.head_mma,
			.trunk_mma = model->description.trunk_mma,
			.trunk_mma_fused = model->description.trunk_mma_fused,
			.trunk_mma_thin_splits =
				model->description.trunk_mma_thin_splits,
			.router_mma = model->description.router_mma,
			.router_mma_wide = model->description.router_mma_wide,
			.gather_balance = model->description.gather_balance,
			.pool_chunk = model->description.pool_chunk,
			.pool_gather = model->description.pool_gather,
			.router_first_whole =
				model->description.router_first_whole,
			.router_gather_rows =
				model->description.router_gather_rows,
			.tcp_two_blocks = model->description.tcp_two_blocks,
			.tcp_row_sums = model->description.tcp_row_sums,
			.tcp_form = model->description.tcp_form,
			.exl3_tcp_form = model->description.exl3_tcp_form,
			.tc_form = model->description.tc_form,
			.fitq_k_order = model->description.fitq_k_order,
			.fitq_two_blocks = model->description.fitq_two_blocks,
			.fitq_pointer_passes =
				model->description.fitq_pointer_passes,
			.fitq_lean_items = model->description.fitq_lean_items,
			.fitq_activate_ahead =
				model->description.fitq_activate_ahead,
			.fitq_integer_sums =
				model->description.fitq_integer_sums,
			.fitq_down_stash = model->description.fitq_down_stash,
			.fitq_half_activation =
				model->description.fitq_half_activation,
			.exl3_group_combine =
				model->description.exl3_group_combine,
			.a4nx_pointer_steps =
				model->description.a4nx_pointer_steps,
			.fitq_shared_rows = model->description.fitq_shared_rows,
			.layer_scales = model->description.layer_scales,
			.queries_piece = model->description.queries_piece,
			.index_span = model->description.index_span,
			.core_compact_halves =
				model->description.core_compact_halves,
			.dense_skinny_bf16 =
				model->description.dense_skinny_bf16,
			.dense_skinny_f32 = model->description.dense_skinny_f32,
			.dense_staged = model->description.dense_staged,
			.graph_parts = model->description.graph_parts,
			.ordered_wide = model->description.ordered_wide,
			.graph_branches = model->description.graph_branches,
			.piece_rings = model->description.piece_rings,
			.bf16_slab_rings = model->description.bf16_slab_rings,
			.wide_exchange = model->description.wide_exchange,
			.split_overlap = model->description.split_overlap,
			.split_least_rows = model->description.split_least_rows,
			.launches_untrimmed =
				model->description.launches_untrimmed,
			.full_split_overlap =
				model->description.full_split_overlap,
			.tail_rows = model->description.tail_rows,
			.tail_overlay = model->description.tail_overlay,
			.compact_scratch = model->description.compact_scratch,
			.exchange_priority =
				model->description.exchange_priority,
			.index_share = model->description.index_share,
			.engram_split = model->description.engram_split,
			.index_key_shares = model->description.index_key_shares,
			.tail_sets = model->description.tail_sets,
			.thin_tail = model->description.thin_tail,
			.full_cone_behind = model->description.full_cone_behind,
			.dead_rows_trimmed =
				model->description.dead_rows_trimmed,
			.chunk_core = model->description.chunk_core,
			.wire_format = model->description.wire_format
		};
		if (card != model_result_card(&model->description) &&
		    !model->description.draft_layers)
			description.limits.draft_positions = 0;
		result_status status = ds41f_tp2_stage_plan_create(
			pack, &description, &model->stages[card]);
		if (status != STATUS_OK)
			return status;
		if (model->description.decode_lane)
			status = ds41f_tp2_stage_lane_room(model->stages[card]);
		if (status == STATUS_OK && model->description.sum_card)
			status = ds41f_tp2_stage_sum_room(model->stages[card]);
		if (status != STATUS_OK)
			return status;
		const struct card_description_record *const reported =
			&model->description.cards[card];
		/* the backend's reserve and the step graphs' room (original BATCH: measured without) */
		const uint64_t reserved = ds41f_tp_reserved_bytes(
			reported->memory_reserved_bytes,
			model->description.batch &&
					!model->description.original_batch ?
				ds41f_tp_batch_graph_bytes(
					model->description.limits.row_capacity,
					model->description.tail_rows) :
				0u,
			model->description.thin_graphs ||
					model->description.image_graphs ?
				ds41f_tp_thin_graph_bytes(
					model->description.limits.row_capacity,
					model->description.limits
						.context_token_limit,
					model->description.second_thin) :
				0u,
			model->description.thin_graphs ?
				DS41F_TP_STATIC_GRAPH_FLOOR_BYTES :
				0u,
			model->description.elastic_sessions);
		const struct ds41f_plan *const planned =
			model->stages[card]->model;
		uint64_t growing = 0;
		status =
			model->description.elastic_sessions ?
				elastic_growing_bytes(
					planned, card,
					model->description.elastic_floor_tokens,
					&growing) :
				STATUS_OK;
		if (status != STATUS_OK)
			return status;
		/* the elastic pool's first card keeps the split's least free there too (cli_engine_start.c) */
		const uint64_t kept =
			model->description.kept_free_bytes +
			(model->description.elastic_sessions && card == 0 ?
				 model->description.elastic_first_kept_bytes :
				 0);
		if (kept > reported->memory_free_bytes ||
		    reserved > reported->memory_free_bytes - kept ||
		    planned->cards[card].arena_byte_count - growing >
			    reported->memory_free_bytes - kept - reserved)
			return STATUS_OUT_OF_MEMORY;
		/* what the fit leaves the card before its step graphs: the startup's "TP card" line, beside the
		 * measured */
		model->fit_free_bytes[card] =
			reported->memory_free_bytes -
			reported->memory_reserved_bytes -
			(planned->cards[card].arena_byte_count - growing);
	}
	return STATUS_OK;
}

MUST_CHECK static result_status metadata_merge(struct ds41f_tp2_model *model)
{
	model->canonical = malloc(sizeof(*model->canonical));
	if (model->canonical == NULL)
		return STATUS_OUT_OF_MEMORY;
	struct ds41f_plan *const canonical = model->canonical;
	*canonical = *model->stages[0]->model;
	canonical->limits = model->description.limits;
	canonical->card_count = model_card_count(&model->description);
	canonical->embedding_card = 0;
	canonical->result_card = model_result_card(&model->description);
	for (uint32_t card = 0; card < canonical->card_count; card++) {
		const struct ds41f_plan *const stage =
			model->stages[card]->model;
		if (memcmp(canonical->pool_session_bytes,
			   stage->pool_session_bytes,
			   sizeof(canonical->pool_session_bytes)) != 0 ||
		    memcmp(canonical->key_session_bytes,
			   stage->key_session_bytes,
			   sizeof(canonical->key_session_bytes)) != 0)
			return STATUS_INVALID_ARGUMENT;
		canonical->cards[card] = stage->cards[card];
	}
	for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++) {
		const uint32_t card = primary_card(model, layer);
		const struct ds41f_plan *const stage =
			model->stages[card]->model;
		canonical->layer_card[layer] = card;
		(void)memcpy(canonical->layer_tensors[layer],
			     stage->layer_tensors[layer],
			     sizeof(canonical->layer_tensors[layer]));
		canonical->experts[layer] = stage->experts[layer];
		canonical->exl3_widths[layer] = stage->exl3_widths[layer];
		canonical->exl3_codebook[layer] = stage->exl3_codebook[layer];
		canonical->exl3_input_rotation[layer] =
			stage->exl3_input_rotation[layer];
		canonical->exl3_order[layer] = stage->exl3_order[layer];
		canonical->original_bf16[layer] = stage->original_bf16[layer];
		(void)memcpy(canonical->expert_tables[layer],
			     stage->expert_tables[layer],
			     sizeof(canonical->expert_tables[layer]));
		(void)memcpy(canonical->host_expert_offsets[layer],
			     stage->host_expert_offsets[layer],
			     sizeof(canonical->host_expert_offsets[layer]));
		canonical->host_expert_count[layer] =
			stage->host_expert_count[layer];
		canonical->expert_folds_admitted[layer] =
			stage->expert_folds_admitted[layer];
	}
	for (uint32_t tensor = 1; tensor < DS41F_TENSOR_GLOBALS; tensor++)
		canonical->globals[tensor] =
			model->stages[canonical->result_card]
				->model->globals[tensor];
	(void)memcpy(
		canonical->draft_globals,
		model->stages[canonical->result_card]->model->draft_globals,
		sizeof(canonical->draft_globals));
	if (model->description.images)
		ds41f_tp_vision_merge(&canonical->vision, model->stages,
				      model->description.image_card);
	for (uint32_t card = 0; card < canonical->card_count; card++) {
		model->views[card] = malloc(sizeof(*model->views[card]));
		if (model->views[card] == NULL)
			return STATUS_OUT_OF_MEMORY;
		struct ds41f_plan *const view = model->views[card];
		*view = *model->stages[card]->model;
		view->limits = canonical->limits;
		view->card_count = canonical->card_count;
		view->embedding_card = canonical->embedding_card;
		view->result_card = canonical->result_card;
		(void)memcpy(view->cards, canonical->cards,
			     sizeof(view->cards));
		(void)memcpy(view->globals, canonical->globals,
			     sizeof(view->globals));
		if (model->stages[card]
			    ->description
			    .include_embedding) /* replicated_embedding: the rank's own copy */
			view->globals[DS41F_TENSOR_EMBEDDING] =
				model->stages[card]
					->model->globals[DS41F_TENSOR_EMBEDDING];
		if (model->stages[card]->description.head_shards &&
		    card != canonical->result_card) {
			/* head_shards: the rank's own norm and head rows */
			view->globals[DS41F_TENSOR_NORM] =
				model->stages[card]
					->model->globals[DS41F_TENSOR_NORM];
			view->globals[DS41F_TENSOR_HEAD] =
				model->stages[card]
					->model->globals[DS41F_TENSOR_HEAD];
		}
		(void)memcpy(view->draft_globals, canonical->draft_globals,
			     sizeof(view->draft_globals));
		if (model->stages[card]->description.draft_shards &&
		    card != canonical->result_card) {
			/* draft_shards: the rank's own Markov tables */
			view->draft_globals[DS41F_TENSOR_DRAFT_MARKOV_EMBEDDING] =
				model->stages[card]->model->draft_globals
					[DS41F_TENSOR_DRAFT_MARKOV_EMBEDDING];
			view->draft_globals[DS41F_TENSOR_DRAFT_MARKOV_HEAD] =
				model->stages[card]->model->draft_globals
					[DS41F_TENSOR_DRAFT_MARKOV_HEAD];
		}
		if (model->stages[card]->description.draft_layers &&
		    card != canonical->result_card) {
			/* draft_layers: the rank's own main_proj, main_norm and final norm */
			static const uint32_t own[] = {
				DS41F_TENSOR_DRAFT_MAIN_PROJECTION,
				DS41F_TENSOR_DRAFT_MAIN_NORM,
				DS41F_TENSOR_DRAFT_NORM
			};
			for (uint32_t index = 0;
			     index < sizeof(own) / sizeof(own[0]); index++)
				view->draft_globals[own[index]] =
					model->stages[card]
						->model
						->draft_globals[own[index]];
		}
		(void)memcpy(view->layer_card, canonical->layer_card,
			     sizeof(view->layer_card));
		(void)memcpy(view->pool_session_bytes,
			     canonical->pool_session_bytes,
			     sizeof(view->pool_session_bytes));
		(void)memcpy(view->key_session_bytes,
			     canonical->key_session_bytes,
			     sizeof(view->key_session_bytes));
	}
	return STATUS_OK;
}

MUST_CHECK static result_status jobs_merge(const struct pack_record *pack,
					   struct ds41f_tp2_model *model)
{
	struct tp_load_job_list lists[TP2_MODEL_CARDS] = { { 0 } };
	for (uint32_t card = 0; card < model->canonical->card_count; card++)
		lists[card] = (struct tp_load_job_list){
			model->stages[card]->jobs,
			model->stages[card]->job_count
		};
	uint32_t count = 0;
	const result_status merged =
		tp_load_jobs_merge(pack, lists, model->canonical->card_count,
				   &model->jobs, &count);
	if (merged != STATUS_OK)
		return merged;
	struct tp_load_description description = {
		.pack = pack,
		.jobs = model->jobs,
		.job_count = count,
		.card_count = model->canonical->card_count,
		.maximum_extent_byte_count = TP_LOAD_MAXIMUM_EXTENT_BYTES
	};
	for (uint32_t card = 0; card < model->canonical->card_count; card++)
		description.card_arena_byte_count[card] =
			model->canonical->cards[card].arena_byte_count;
	const result_status status =
		tp_load_prepare(&description, &model->gpu_load);
	model->output_workspace_bytes =
		model->gpu_load.output_workspace_byte_count;
	for (uint32_t card = 0;
	     card < model->canonical->card_count && status == STATUS_OK;
	     card++) {
		const uint64_t bytes =
			model->canonical->cards[card].image_byte_count;
		model->output_workspace_bytes =
			bytes > model->output_workspace_bytes ?
				bytes :
				model->output_workspace_bytes;
	}
	model->output_workspace_bytes =
		model->output_workspace_bytes <
				DS41F_EMBEDDING_COPY_PIECE_BYTES ?
			DS41F_EMBEDDING_COPY_PIECE_BYTES :
			model->output_workspace_bytes;
	return status;
}

result_status
ds41f_tp2_model_create(const struct pack_record *pack,
		       const struct ds41f_tp2_model_description *description,
		       struct ds41f_tp2_model **model_out)
{
	if (pack == NULL || description == NULL || model_out == NULL ||
	    !description_fits(description))
		return STATUS_INVALID_ARGUMENT;
	struct ds41f_tp2_model *const model = calloc(1, sizeof(*model));
	if (model == NULL)
		return STATUS_OUT_OF_MEMORY;
	model->description = *description;
	model->recipe_identity =
		(description->exact_output_shards ? DS41F_TP4_EXACT_RECIPE :
						    DS41F_TP2_PROGRAM_RECIPE) ^
		DS41F_TP2_DEFAULT_SLICES ^
		(description->wire_format != 0 &&
				 (description->tensor_layout ==
					  DS41F_TP_LAYOUT_QUAD ||
				  description->tensor_layout ==
					  DS41F_TP_LAYOUT_QUAD_ALL) ?
			 DS41F_TP4_RING_IDENTITY :
			 0) ^
		((uint64_t)description->wire_format
		 << DS41F_TP2_WIRE_IDENTITY_SHIFT) ^
		((uint64_t)description->tensor_layout
		 << DS41F_TP_LAYOUT_IDENTITY_SHIFT) ^
		(description->limits.row_capacity > LINEAR_MAXIMUM_ROWS ?
			 DS41F_TP_WIDE_IDENTITY :
			 0) ^
		(description->tensor_layout == DS41F_TP_LAYOUT_QUAD ?
			 DS41F_TP4_ALIGNED_IDENTITY :
			 0) ^
		(description->attention_owner ?
			 DS41F_TP4_ATTENTION_OWNER_IDENTITY :
			 0);
	if (description->tensor_layout == DS41F_TP_LAYOUT_QUAD_ALL)
		model->recipe_identity ^=
			DS41F_TP4_EXL3_IDENTITY ^
			((uint64_t)description->exl3_product_order
			 << DS41F_TP4_EXL3_ORDER_SHIFT);
	result_status status = stages_create(pack, model);
	if (status == STATUS_OK && description->row_replicas)
		status = ds41f_tp_row_reserve(model);
	if (status == STATUS_OK)
		status = metadata_merge(model);
	if (status == STATUS_OK)
		status = jobs_merge(pack, model);
	if (status == STATUS_OK) {
		const uint32_t count = pack_header_of(pack)->extent_count;
		model->extent_offsets =
			calloc(count, sizeof(*model->extent_offsets));
		status = model->extent_offsets == NULL ?
				 STATUS_OUT_OF_MEMORY :
				 tp_host_load_prepare(pack,
						      model->extent_offsets,
						      count, &model->host_load);
	}
	if (status == STATUS_OK)
		*model_out = model;
	else
		ds41f_tp2_model_destroy(model);
	return status;
}

/* One model's plans and memory, its decode lane's apart. */
static void model_ended(struct ds41f_tp2_model *model)
{
	ds41f_sum_close(model->sum);
	tp_host_arena_release(&model->host_memory);
	if (model->embedding_memory != NULL)
		model->embedding_backend->exchange_free(
			model->embedding_memory);
	free(model->row_attention);
	free(model->extent_offsets);
	free(model->jobs);
	free(model->canonical);
	for (uint32_t card = 0; card < TP2_MODEL_CARDS; card++) {
		free(model->views[card]);
		ds41f_tp2_stage_plan_destroy(model->stages[card]);
	}
	free(model);
}

void ds41f_tp2_model_destroy(struct ds41f_tp2_model *model)
{
	if (model == NULL)
		return;
	if (model->lane != NULL) /* which has none of its own */
		model_ended(model->lane);
	model_ended(model);
}

result_status ds41f_tp2_model_program_description(
	const struct ds41f_tp2_model *model,
	struct ds41f_tp2_program_description *description_out)
{
	if (model == NULL || description_out == NULL ||
	    model->canonical == NULL)
		return STATUS_INVALID_ARGUMENT;
	struct ds41f_tp2_program_description description = {
		.sum = model->sum,
		.canonical = model->canonical,
		.slice_count = DS41F_TP2_DEFAULT_SLICES
	};
	for (uint32_t card = 0; card < model->canonical->card_count; card++) {
		description.views[card] = model->views[card];
		description.stages[card] = model->stages[card];
	}
	*description_out = description;
	return STATUS_OK;
}

MUST_CHECK static result_status initialise_allocate(uint64_t bytes,
						    void **memory_out)
{
	if (initialise_current == NULL || memory_out == NULL || bytes == 0)
		return STATUS_INVALID_ARGUMENT;
	if (initialise_current->borrowed)
		return STATUS_BUSY_VALUE;
	if (bytes > initialise_current->bytes)
		return STATUS_OUT_OF_MEMORY;
	initialise_current->borrowed = true;
	*memory_out = initialise_current->memory;
	return STATUS_OK;
}

static void initialise_free(void *memory)
{
	if (initialise_current == NULL)
		return;
	initialise_current->bad_free = initialise_current->bad_free ||
				       memory != initialise_current->memory;
	if (memory == initialise_current->memory)
		initialise_current->borrowed = false;
}

uint32_t ds41f_tp2_growing_extents(const struct ds41f_plan *plan,
				   const struct session_range *ranges,
				   uint32_t range_count, uint32_t card,
				   uint64_t (*extents)[BACKEND_EXTENT_WORDS])
{
	uint32_t count = 0;
	for (uint32_t index = 0; index < range_count; index++) {
		const struct session_range *const range = &ranges[index];
		if (range->card != card || !session_range_grows(range))
			continue;
		const uint64_t from = range->offset;
		const uint64_t to = from + plan->limits.session_capacity *
						   range->session_stride;
		uint32_t at = count++;
		for (; at != 0 && extents[at - 1u][0] > from; at--) {
			extents[at][0] = extents[at - 1u][0];
			extents[at][1] = extents[at - 1u][1];
		}
		extents[at][0] = from;
		extents[at][1] = to;
	}
	return count;
}

/* An elastic description's holes a card of the canonical plan (ds41f_arena_initialise_holes), in extents (room for
 * DS41F_MOST_SESSION_RANGES a card) through ranges (as many); none otherwise. */
static void canonical_holes(const struct ds41f_tp2_model *model,
			    struct session_range *ranges,
			    uint64_t (*extents)[BACKEND_EXTENT_WORDS],
			    struct arena_holes *holes)
{
	const struct ds41f_plan *const plan = model->canonical;
	const uint32_t range_count = ds41f_session_ranges_make(plan, ranges);
	for (uint32_t card = 0; card < plan->card_count; card++) {
		uint64_t (*const own)[BACKEND_EXTENT_WORDS] =
			extents +
			(size_t)card * (size_t)DS41F_MOST_SESSION_RANGES;
		holes[card] = (struct arena_holes){
			(const uint64_t (*)[BACKEND_EXTENT_WORDS])own,
			ds41f_tp2_growing_extents(plan, ranges, range_count,
						  card, own)
		};
	}
}

MUST_CHECK static result_status
canonical_initialise(struct ds41f_tp2_model *model,
		     const struct ds41f_tp2_model_load_request *request,
		     void *output)
{
	if (initialise_current != NULL)
		return STATUS_BUSY_VALUE;
	struct arena_holes holes[DS41F_TP2_PROGRAM_CARDS] = { { 0 } };
	const bool elastic = model->description.elastic_sessions;
	struct session_range *const ranges =
		elastic ? calloc((size_t)DS41F_MOST_SESSION_RANGES,
				 sizeof(*ranges)) :
			  NULL;
	uint64_t (*const extents)[BACKEND_EXTENT_WORDS] =
		ranges != NULL ?
			calloc((size_t)DS41F_TP2_PROGRAM_CARDS *
				       (size_t)DS41F_MOST_SESSION_RANGES,
			       sizeof(*extents)) :
			NULL;
	if (elastic && (extents == NULL || model->canonical->card_count >
						   DS41F_TP2_PROGRAM_CARDS)) {
		free(extents);
		free(ranges);
		return extents == NULL ? STATUS_OUT_OF_MEMORY :
					 STATUS_INVALID_ARGUMENT;
	}
	if (elastic)
		canonical_holes(model, ranges, extents, holes);
	struct initialise_workspace workspace = {
		.memory = output, .bytes = model->output_workspace_bytes
	};
	struct backend_operations backend = *request->backend;
	backend.staging_allocate = initialise_allocate;
	backend.staging_free = initialise_free;
	initialise_current = &workspace;
	result_status status = ds41f_arena_initialise_holes(
		model->canonical, &backend, request->cards,
		request->wait_limit_nanoseconds, elastic ? holes : NULL);
	initialise_current = NULL;
	free(extents);
	free(ranges);
	if (status == STATUS_OK && (workspace.borrowed || workspace.bad_free))
		status = STATUS_DEVICE_ERROR;
	/* the canonical plan's finding (ds41f_plan.fitq2_step_floor) for every card's builder */
	const float *const floors = model->canonical->fitq2_step_floor;
	const size_t bytes = sizeof(model->canonical->fitq2_step_floor);
	for (uint32_t card = 0; card < model->canonical->card_count; card++) {
		memcpy(model->views[card]->fitq2_step_floor, floors, bytes);
		memcpy(model->stages[card]->model->fitq2_step_floor, floors,
		       bytes);
	}
	return status;
}

static bool request_fits(const struct ds41f_tp2_model *model,
			 const struct ds41f_tp2_model_load_request *request)
{
	if (model == NULL || request == NULL || request->backend == NULL ||
	    request->cards == NULL || request->storage == NULL ||
	    request->reader == NULL ||
	    request->storage->reader_describe == NULL ||
	    request->storage->reader_read == NULL ||
	    request->wait_limit_nanoseconds == 0)
		return false;
	const struct backend_operations *const backend = request->backend;
	if (backend->staging_allocate == NULL ||
	    backend->staging_free == NULL || backend->staging_retire == NULL ||
	    backend->upload_begin == NULL || backend->upload_wait == NULL ||
	    backend->download_begin == NULL || backend->digest == NULL ||
	    backend->kernel_prepare == NULL || backend->launch_run == NULL ||
	    backend->launch_wait == NULL || backend->peer_connect == NULL)
		return false;
	for (uint32_t card = 0; card < model->canonical->card_count; card++) {
		if (request->cards[card] == NULL)
			return false;
		const struct ds41f_tp2_stage_description *const stage =
			&model->stages[card]->description;
		const uint32_t group_mask = ((1u << stage->rank_count) - 1u)
					    << (card - stage->rank);
		const uint32_t peers = group_mask & ~(1u << card);
		if ((request->qualified_writer_masks[card] & peers) != peers)
			return false;
	}
	return true;
}

MUST_CHECK static result_status
peer_tables_attach(const struct ds41f_tp2_model *model,
		   const struct ds41f_tp2_model_load_request *request,
		   void *workspace)
{
	for (uint32_t card = 0; card < model->canonical->card_count; card++) {
		const struct ds41f_tp2_stage_plan *const local =
			model->stages[card];
		if (local == NULL)
			return STATUS_INVALID_ARGUMENT;
		const uint32_t ranks = local->description.rank_count;
		if (ranks == 1u)
			continue;
		if (ranks > ORDERED_COLLECTIVE_MAXIMUM_RANKS)
			return STATUS_INVALID_ARGUMENT;
		const uint32_t pair = card - local->description.rank;
		for (uint32_t index = 0; index < local->channel_count;
		     index++) {
			uint64_t regions[ORDERED_COLLECTIVE_MAXIMUM_RANKS] = {
				0
			};
			for (uint32_t rank = 0; rank < ranks; rank++) {
				const struct ds41f_tp2_stage_plan *const remote =
					model->stages[pair + rank];
				if (index >= remote->channel_count ||
				    local->channels[index].layer !=
					    remote->channels[index].layer ||
				    local->channels[index].site !=
					    remote->channels[index].site)
					return STATUS_INVALID_ARGUMENT;
				regions[rank] = remote->channels[index]
							.collective.arguments
							.region_offset;
			}
			const result_status status = ordered_push_peers_attach(
				request->backend, &request->cards[pair],
				&local->channels[index].collective.arguments,
				regions, workspace,
				request->wait_limit_nanoseconds);
			if (status != STATUS_OK)
				return status;
		}
	}
	return STATUS_OK;
}

/* head_shards (sampler_shard_records.h): each rank's table of the four ranks' exchange areas (and with
 * --sampler_top_k_single their top-k areas); the result card's table of the four ranks' settings copies (its settings
 * push writes them). */
result_status ds41f_tp2_model_sampler_peers_attach(
	const struct ds41f_tp2_model *model,
	const struct ds41f_tp2_model_load_request *request)
{
	if (model == NULL || request == NULL || model->canonical == NULL ||
	    !model->description.head_shards ||
	    model->canonical->card_count != DS41F_TP4_RANKS ||
	    request->backend == NULL || request->cards == NULL ||
	    request->backend->peer_connect == NULL ||
	    request->backend->launch_wait == NULL ||
	    request->wait_limit_nanoseconds == 0)
		return STATUS_INVALID_ARGUMENT;
	for (uint32_t card = 0; card < DS41F_TP4_RANKS; card++)
		if (model->stages[card] == NULL || request->cards[card] == NULL)
			return STATUS_INVALID_ARGUMENT;
	const uint32_t result = model->canonical->result_card;
	result_status status = STATUS_OK;
	for (uint32_t card = 0;
	     card < model->canonical->card_count && status == STATUS_OK;
	     card++) {
		const struct ds41f_tp2_stage_plan *const local =
			model->stages[card];
		for (uint32_t rank = 0;
		     rank < DS41F_TP4_RANKS && status == STATUS_OK; rank++) {
			status = request->backend->peer_connect(
				request->cards[card], request->cards[rank],
				model->stages[rank]
					->sampler_exchange.byte_offset,
				local->sampler_peers.byte_offset +
					rank * sizeof(uint64_t));
			if (status == STATUS_OK)
				status = request->backend->peer_connect(
					request->cards[card],
					request->cards[rank],
					model->stages[rank]
						->sampler_entry.byte_offset,
					local->sampler_peers.byte_offset +
						(DS41F_TP4_RANKS + rank) *
							sizeof(uint64_t));
			if (status == STATUS_OK &&
			    local->sampler_top_k_peers.byte_count != 0)
				status = request->backend->peer_connect(
					request->cards[card],
					request->cards[rank],
					model->stages[rank]
						->sampler_top_k.byte_offset,
					local->sampler_top_k_peers.byte_offset +
						rank * sizeof(uint64_t));
		}
		for (uint32_t rank = 0; rank < DS41F_TP4_RANKS &&
					status == STATUS_OK && card == result;
		     rank++)
			status = request->backend->peer_connect(
				request->cards[card], request->cards[rank],
				model->stages[rank]
					->sampler_settings.byte_offset,
				local->sampler_settings_peers.byte_offset +
					rank * sizeof(uint64_t));
		for (uint32_t rank = 0;
		     rank < DS41F_TP4_RANKS && status == STATUS_OK &&
		     card == result && local->description.draft_shards;
		     rank++) {
			if (rank !=
			    result) /* draft_shards: the result card's table of the other ranks' share areas */
				status = request->backend->peer_connect(
					request->cards[card],
					request->cards[rank],
					model->stages[rank]
						->draft_area.byte_offset,
					local->draft_peers.byte_offset +
						rank * sizeof(uint64_t));
		}
		if (status == STATUS_OK)
			status = request->backend->launch_wait(
				request->cards[card],
				request->wait_limit_nanoseconds);
	}
	return status;
}

/* The host arena's load, on a thread of its own beside the cards' or inline. */
struct host_load_thread {
	struct tp_host_load_request request;
	struct tp_host_load_result result;
	struct tp_host_load_request
		embedding; /* embedding_in_host: first, host_arena its memory; else NULL there */
	uint32_t embedding_extent;
	struct tp_host_load_result embedding_result;
	result_status status;
	pthread_t thread;
};

static void *host_load_run(void *context)
{
	struct host_load_thread *const host = context;
	TIMER_BEGIN(tp_model_host_load);
	host->status = host->embedding.host_arena == NULL ?
			       STATUS_OK :
			       tp_host_extent_run(&host->embedding,
						  host->embedding_extent,
						  &host->embedding_result);
	if (host->status == STATUS_OK)
		host->status = tp_host_load_run(&host->request, &host->result);
	TIMER_END(tp_model_host_load);
	return NULL;
}

/* --exl3_expert_rotation: the card's records' rotation in layer (ds41f_exl3_tc_layer_rotation, the loader's) */
static uint32_t card_rotation_of(const struct ds41f_tp2_model *model,
				 uint32_t card, uint32_t layer)
{
	const struct ds41f_tp2_stage_description *const stage =
		&model->stages[card]->description;
	return ds41f_exl3_tc_layer_rotation(
		stage->exl3_expert_rotation, stage->rank, stage->rank_count,
		layer,
		ds41f_exl3_pair_bits(model->views[card], layer, 0,
				     DS41F_TENSOR_GATE));
}

/* A routed expert's inner width on a card (its gate and up outputs, its down inputs): where --exl3_expert_rotation
 * moves its chunk (ds41f_exl3_tc_expert_chunk, the loader's chunk_rank: a rotated layer's per expert, the
 * alternation's) that chunk's, else the shared expert's (the rank's own chunk, or a whole draft layer's) */
static uint32_t routed_inner_of(const struct ds41f_tp2_model *model,
				uint32_t card, uint32_t layer, uint32_t expert)
{
	const struct ds41f_tp2_stage_description *const stage =
		&model->stages[card]->description;
	const struct ds41f_plan *const view = model->views[card];
	const bool rotated = ds41f_exl3_tc_layer_rotated(
		stage->exl3_expert_rotation, stage->rank_count, layer,
		ds41f_exl3_pair_bits(view, layer, 0, DS41F_TENSOR_GATE));
	const uint32_t chunk = stage->rank_count == DS41F_TP4_RANKS ?
				       ds41f_exl3_tc_expert_chunk(
					       stage->exl3_expert_rotation,
					       stage->draft_layers, stage->rank,
					       layer, rotated, expert) :
				       stage->rank;
	return rotated || chunk != stage->rank ?
		       ds41f_exl3_tc_chunk_width(chunk) :
		       (uint32_t)view
			       ->layer_tensors[layer][DS41F_TENSOR_SHARED_GATE]
			       .shape.output_size;
}

/* The input rotation shared by every routed gate and up, as on rank zero. */
uint64_t ds41f_tp_gate_signs(const struct ds41f_tp2_model *model,
			     uint32_t layer)
{
	const struct ds41f_plan *const p = model->views[0];
	const uint64_t once = p->cards[0].layer_scales_offset[layer];
	return once ? once :
		      p->expert_tables[layer][0][DS41F_TENSOR_GATE] +
			       exl3_stored_suh_offset(
				       EXL3_CODEBOOK_FITQ2, DS41F_HIDDEN,
				       routed_inner_of(model, 0, layer, 0),
				       ds41f_exl3_matrix_bits(
					       p, layer, 0, DS41F_TENSOR_GATE));
}

static struct exl3_tc_load_site
load_site_of(const struct ds41f_tp2_model *model,
	     const struct ds41f_tp2_model_load_request *request, uint32_t card,
	     void *staging)
{
	return (struct exl3_tc_load_site){
		.backend = request->backend,
		.card = request->cards[card],
		.arena_byte_count =
			model->canonical->cards[card].arena_byte_count,
		.wait_limit_nanoseconds = request->wait_limit_nanoseconds,
		.staging = staging,
		.staging_byte_count = model->output_workspace_bytes
	};
}

/* The layers whose order on a card says so (ds41f_plan.exl3_order: --fitq_decode_k_order=3 on a FITQ layer): the expert
 * matrices repacked to the lane stream (exl3_tc_layer_repack), once, behind the arena's initialisation (the expert
 * tables on the card): the decode's lane-stream products and the prefill's stream calls read them after it. A grouped
 * layer's table a group at a time over the card's TC workspace, free at load. */
MUST_CHECK static result_status
lane_stream_repack(const struct ds41f_tp2_model *model,
		   const struct ds41f_tp2_model_load_request *request,
		   void *staging)
{
	static const struct exl3_moe_geometry geometry =
		DS41F_EXL3_MOE_GEOMETRY;
	result_status status = STATUS_OK;
	for (uint32_t card = 0;
	     card < model->canonical->card_count && status == STATUS_OK;
	     card++) {
		const struct ds41f_plan *const view = model->views[card];
		const struct exl3_tc_load_site site =
			load_site_of(model, request, card, staging);
		bool any_repacked = false;
		for (uint32_t layer = 0;
		     layer < DS41F_WALK_LAYERS && status == STATUS_OK;
		     layer++) {
			if (view->exl3_order[layer].lane_stream == 0)
				continue;
			any_repacked = true;
			const uint32_t rotation =
				card_rotation_of(model, card, layer);
			const struct exl3_tc_repack_layer repack = {
				.matrices = view->expert_tables[layer],
				.table_offset =
					view->cards[card]
						.expert_table_offset[layer],
				.groups = ds41f_tp_expert_groups(
					view, layer, rotation,
					(struct linear_range){ 0 }),
				/* a layer of one chunk: its width (the rank's own, or the alternation's) */
				.slice = routed_inner_of(model, card, layer, 0),
				.workspace =
					model->stages[card]->exl3_tc_workspace
			};
			status =
				exl3_tc_layer_repack(&repack, &geometry, &site);
		}
		status = status != STATUS_OK || !any_repacked ?
				 status :
				 request->backend->launch_wait(
					 request->cards[card],
					 request->wait_limit_nanoseconds);
	}
	return status;
}

/* --fitq_shared_operand_rows with the lane forms (I8X2 at k order 2 or 3): each FITQ layer's routed gate and up suh (w1
 * and w3 of every expert) read back from the layer's first card behind the load, BACKEND_MAXIMUM_UPLOADS_IN_FLIGHT
 * copies at a time into the staging block, and their bytes compared with the first (exl3_tc_suh_rows_shared). A layer
 * where all match is marked on the canonical plan, every view and every stage plan (ds41f_plan.exl3_shared_suh); every
 * other layer keeps the per-pair operands. Each card's copy of a matrix's suh is the pack's one range, so one card's
 * bytes answer for the layer. A layer that keeps one suh a card (ds41f_tp_layer_scales.h) is marked without a read:
 * its shards compared every matrix's as they were cut. */
MUST_CHECK static result_status
shared_suh_compare(struct ds41f_tp2_model *model,
		   const struct ds41f_tp2_model_load_request *request,
		   void *staging)
{
	const struct ds41f_tp2_model_description *const description =
		&model->description;
	if (!description->fitq_shared_rows || !description->exl3_tc_moe ||
	    description->tc_form != EXL3_TC_FORM_I8X2 ||
	    (description->fitq_k_order != EXL3_TC_LANE_TILES &&
	     description->fitq_k_order != EXL3_TC_LANE_STREAM))
		return STATUS_OK;
	result_status status = STATUS_OK;
	for (uint32_t layer = 0;
	     layer < DS41F_WALK_LAYERS && status == STATUS_OK; layer++) {
		const uint32_t card = model->canonical->layer_card[layer];
		if (card >= model->canonical->card_count ||
		    model->views[card]->exl3_order[layer].suh_last == 0)
			continue;
		const struct ds41f_plan *const view = model->views[card];
		const uint32_t experts = layer < DS41F_LAYERS ?
						 DS41F_EXPERTS :
						 DS41F_DRAFT_EXPERTS,
			       rows = experts * EXL3_TC_PROJECTIONS;
		const bool once =
			view->cards[card].layer_scales_offset[layer] != 0;
		uint64_t offsets[DS41F_EXPERTS * EXL3_TC_PROJECTIONS];
		for (uint32_t row = 0; row < rows; row++) {
			const uint32_t expert = row / EXL3_TC_PROJECTIONS,
				       matrix = row % EXL3_TC_PROJECTIONS == 0 ?
							DS41F_TENSOR_GATE :
							DS41F_TENSOR_UP;
			offsets[row] =
				view->expert_tables[layer][expert][matrix] +
				exl3_card_suh_offset(
					view->exl3_order[layer],
					view->exl3_codebook[layer],
					DS41F_HIDDEN,
					routed_inner_of(model, card, layer,
							expert),
					ds41f_exl3_matrix_bits(view, layer,
							       expert, matrix));
		}
		const struct exl3_tc_load_site site =
			load_site_of(model, request, card, staging);
		bool shared = once;
		if (!once)
			status = exl3_tc_suh_compare(
				offsets, rows, DS41F_HIDDEN, &site, &shared);
		if (status != STATUS_OK)
			break;
		model->fitq_layers_compared++;
		model->fitq_shared_suh_layers += shared ? 1u : 0u;
		model->fitq_one_suh_layers += once ? 1u : 0u;
		model->canonical->exl3_shared_suh[layer] = shared;
		for (uint32_t each = 0; each < model->canonical->card_count;
		     each++) {
			model->views[each]->exl3_shared_suh[layer] = shared;
			model->stages[each]->model->exl3_shared_suh[layer] =
				shared;
		}
	}
	return status;
}

/* model->lane behind the load, whose findings the lane's plans copy with the model's: its stages, and the canonical
 * plan and views at the lane's rows with the lane's cards; then its groups' own peer tables. */
MUST_CHECK static result_status
lane_attach(struct ds41f_tp2_model *model,
	    const struct ds41f_tp2_model_load_request *request, void *workspace)
{
	struct ds41f_tp2_model *const lane = calloc(1, sizeof(*lane));
	if (lane == NULL)
		return STATUS_OUT_OF_MEMORY;
	model->lane = lane;
	lane->description = model->description;
	lane->description.limits.row_capacity =
		model->stages[0]->model->lane_rows;
	lane->canonical = malloc(sizeof(*lane->canonical));
	if (lane->canonical == NULL)
		return STATUS_OUT_OF_MEMORY;
	*lane->canonical = *model->canonical;
	lane->canonical->limits = lane->description.limits;
	for (uint32_t card = 0; card < model->canonical->card_count; card++) {
		const result_status status = ds41f_tp2_stage_lane_create(
			model->stages[card], &lane->stages[card]);
		if (status != STATUS_OK)
			return status;
		lane->canonical->cards[card] =
			lane->stages[card]->model->cards[card];
	}
	for (uint32_t card = 0; card < model->canonical->card_count; card++) {
		struct ds41f_plan *const view = malloc(sizeof(*view));
		if (view == NULL)
			return STATUS_OUT_OF_MEMORY;
		*view = *model->views[card];
		view->limits = lane->canonical->limits;
		(void)memcpy(view->cards, lane->canonical->cards,
			     sizeof(view->cards));
		lane->views[card] = view;
	}
	const result_status status =
		peer_tables_attach(lane, request, workspace);
	return status == STATUS_OK && lane->description.head_shards ?
		       ds41f_tp2_model_sampler_peers_attach(lane, request) :
		       status;
}

/* embedding_in_host: exchange memory for embed.weight's extent, the model's, and the host load of it */
MUST_CHECK static result_status
embedding_memory_take(struct ds41f_tp2_model *model,
		      const struct ds41f_tp2_model_load_request *request,
		      struct host_load_thread *host)
{
	const struct pack_record *const pack = model->host_load.pack;
	const struct backend_operations *const backend = request->backend;
	const char *const name =
		ds41f_global_rules[DS41F_TENSOR_EMBEDDING].name;
	const uint32_t found =
		pack_find_tensor(pack, name, (uint32_t)strlen(name));
	if (backend->exchange_allocate == NULL ||
	    backend->exchange_attach == NULL || backend->exchange_free == NULL)
		return STATUS_UNSUPPORTED;
	if (found == PACK_NOT_FOUND ||
	    pack_tensors_of(pack)[found].byte_offset_in_extent %
			    DS41F_ARRAY_ALIGNMENT_BYTES !=
		    0)
		return STATUS_CORRUPT_PACK;
	const uint32_t extent = pack_tensors_of(pack)[found].extent_index;
	const uint64_t bytes = pack_extents_of(pack)[extent].byte_count;
	const result_status status =
		backend->exchange_allocate(bytes, &model->embedding_memory);
	model->embedding_backend = backend;
	model->embedding_offset =
		pack_tensors_of(pack)[found].byte_offset_in_extent;
	host->embedding = host->request;
	host->embedding.host_arena = model->embedding_memory;
	host->embedding.host_arena_byte_count = bytes;
	host->embedding_extent = extent;
	return status;
}

/* embedding_in_host: every card's address word, behind its arena's initialisation */
MUST_CHECK static result_status
embedding_attach(const struct ds41f_tp2_model *model,
		 const struct ds41f_tp2_model_load_request *request)
{
	result_status status = STATUS_OK;
	for (uint32_t card = 0;
	     card < model->canonical->card_count && status == STATUS_OK; card++)
		status = request->backend->exchange_attach(
			request->cards[card],
			(const unsigned char *)model->embedding_memory +
				model->embedding_offset,
			model->views[card]
				->globals[DS41F_TENSOR_EMBEDDING]
				.stored.byte_offset);
	return status;
}

result_status
ds41f_tp2_model_load(struct ds41f_tp2_model *model,
		     const struct ds41f_tp2_model_load_request *request)
{
	if (initialise_current != NULL)
		return STATUS_BUSY_VALUE;
	if (!request_fits(model, request) || model->load_attempted)
		return STATUS_INVALID_ARGUMENT;
	model->load_attempted = true;
	void *source = NULL, *output = NULL;
	result_status status = request->backend->staging_allocate(
		model->gpu_load.source_workspace_byte_count, &source);
	if (status == STATUS_OK)
		status = request->backend->staging_allocate(
			model->output_workspace_bytes, &output);
	/* the host arena (the n-gram tables a step gathers rows of at random) in 2 MiB pages, as loader.c maps its own;
	 * with external tables unaccounted (loader.h) */
	bool external_tables = false;
	for (uint32_t extent = 0; request->external_host_extents != NULL &&
				  extent < model->host_load.extent_count;
	     extent++)
		external_tables = external_tables ||
				  request->external_host_extents[extent] != 0;
	struct tp_host_arena arena = { 0 };
	if (status == STATUS_OK)
		status =
			tp_host_arena_allocate(model->host_load.host_byte_count,
					       external_tables, &arena);
	void *const host_arena = arena.bytes;
	if (host_arena != NULL &&
	    madvise(host_arena, arena.byte_count, MADV_HUGEPAGE) != 0)
		LOG_WARNING_ENTRY(
			"no 2 MiB pages for the TP host arena: the n-gram rows read through small pages");
	/* one choice of copy for both loads (tp_load.h); the serial loads read the copies in order */
	const bool choosing =
		request->load_threads != 0 && status == STATUS_OK &&
		tp_load_copies_init(&model->copies,
				    request->load_reads_per_copy) == STATUS_OK;
	struct tp_load_copies *const copies = choosing ? &model->copies : NULL;
	if (copies != NULL) {
		copies->split = request->load_copy_split;
		copies->host_reads_most = request->load_host_reads_per_copy;
		memcpy(copies->tuned_weights, request->load_copy_weights,
		       sizeof(copies->tuned_weights));
	}
	struct host_load_thread host = {
		.request = { .plan = &model->host_load,
			     .external_host_extents =
				     request->external_host_extents,
			     .storage = request->storage,
			     .reader = request->reader,
			     .host_arena = host_arena,
			     .host_arena_byte_count =
				     model->host_load.host_byte_count,
			     .worker_count =
				     request->load_host_threads != 0 ?
					     request->load_host_threads :
					     request->load_threads,
			     .copies = copies,
			     .chunk_bytes = request->load_piece_bytes },
		.status = status
	};
	if (status == STATUS_OK && model->description.embedding_in_host)
		status = host.status =
			embedding_memory_take(model, request, &host);
	/* the host arena beside the cards' loads (load_threads != 0), else first, inline (also when no thread
	 * starts) */
	const bool host_beside =
		status == STATUS_OK && request->load_threads != 0 &&
		pthread_create(&host.thread, NULL, host_load_run, &host) == 0;
	if (status == STATUS_OK && !host_beside)
		(void)host_load_run(&host);
	status = host_beside ? STATUS_OK : host.status;
	struct tp_load_result gpu_result = { 0 };
	const struct tp_load_request gpu_request = {
		.plan = &model->gpu_load,
		.storage = request->storage,
		.reader = request->reader,
		.backend = request->backend,
		.cards = request->cards,
		.source_workspace = source,
		.output_workspace = output,
		.source_workspace_byte_count =
			model->gpu_load.source_workspace_byte_count,
		.output_workspace_byte_count = model->output_workspace_bytes,
		.wait_limit_nanoseconds = request->wait_limit_nanoseconds,
		.worker_count = request->load_threads,
		.copies = copies
	};
	TIMER_BEGIN(tp_model_gpu_load);
	if (status == STATUS_OK)
		status = tp_load_run(&gpu_request, &gpu_result);
	TIMER_END(tp_model_gpu_load);
	/* a product output, as the failed step's line: release compiles the log hooks out */
	if (status == STATUS_UNSUPPORTED &&
	    model->description.layer_scales != NULL)
		(void)fprintf(
			stderr,
			"a FITQ layer's gate and up matrices hold another suh than the plan's one for the layer: "
			"the map has several there, or the plan read a damaged copy of the weights; "
			"--fitq_layer_input_scales=0 leaves each matrix its own\n");
	if (host_beside) {
		(void)pthread_join(host.thread, NULL);
		status = host.status != STATUS_OK ?
				 host.status :
				 status; /* the serial order's first failure */
	}
	tp_load_copies_destroy(copies); /* its counters stay readable */
	TIMER_BEGIN(tp_model_initialise);
	TIMER_BEGIN(tp_model_canonical_initialise);
	if (status == STATUS_OK)
		status = canonical_initialise(model, request, output);
	TIMER_END(tp_model_canonical_initialise);
	TIMER_BEGIN(tp_model_peer_tables);
	if (status == STATUS_OK)
		status = peer_tables_attach(model, request, output);
	if (status == STATUS_OK && model->description.embedding_in_host)
		status = embedding_attach(model, request);
	TIMER_END(tp_model_peer_tables);
	TIMER_BEGIN(tp_model_sampler_peers);
	if (status == STATUS_OK && model->description.head_shards)
		status = ds41f_tp2_model_sampler_peers_attach(model, request);
	TIMER_END(tp_model_sampler_peers);
	TIMER_BEGIN(tp_model_shared_suh);
	if (status == STATUS_OK)
		status = shared_suh_compare(model, request, output);
	TIMER_END(tp_model_shared_suh);
	TIMER_BEGIN(tp_model_lane_stream);
	if (status == STATUS_OK)
		status = lane_stream_repack(model, request, output);
	TIMER_END(tp_model_lane_stream);
	if (status == STATUS_OK && model->description.decode_lane)
		status = lane_attach(model, request, output);
	if (status == STATUS_OK && model->row_attention != NULL)
		status = ds41f_tp_row_replicate(model, request);
	TIMER_END(tp_model_initialise);
	/* Every attempted card is drained even when a different card failed. Failed waits are not retirement. */
	for (uint32_t card = 0; card < model->canonical->card_count; card++) {
		const result_status waited = request->backend->launch_wait(
			request->cards[card], request->wait_limit_nanoseconds);
		status = status == STATUS_OK ? waited : status;
	}
	request->backend->staging_retire(output);
	request->backend->staging_retire(source);
	if (status == STATUS_OK) {
		model->gpu_result = gpu_result;
		model->host_result = host.result;
		model->embedding_result = host.embedding_result;
		model->host_arena = host_arena;
		model->host_memory = arena;
		model->host_offsets = model->extent_offsets;
		model->host_bytes = model->host_load.host_byte_count;
		model->ready = true;
	} else {
		tp_host_arena_release(&arena);
	}
	return status;
}

result_status
ds41f_tp2_model_front_end_match(const struct ds41f_tp2_model *model,
				const void *external_tables,
				uint64_t external_bytes)
{
	if (model == NULL || !model->ready || external_tables == NULL ||
	    external_bytes == 0 || external_bytes > SIZE_MAX ||
	    model->host_offsets == NULL || model->host_bytes > SIZE_MAX)
		return STATUS_INVALID_ARGUMENT;
	const struct pack_record *const pack = model->host_load.pack;
	const uint32_t found = pack_find_tensor(
		pack, TP2_FRONT_END_NAME, sizeof(TP2_FRONT_END_NAME) - 1u);
	if (found == PACK_NOT_FOUND)
		return STATUS_UNSUPPORTED;
	const struct pack_tensor *const tensor = &pack_tensors_of(pack)[found];
	if (tensor->extent_index >= model->host_load.extent_count ||
	    tensor->element_type != PACK_ELEMENT_UINT8 ||
	    tensor->dimension_count != 1 ||
	    tensor->dimensions[0] != tensor->byte_count ||
	    tensor->weight_format != WEIGHT_FORMAT_NONE ||
	    tensor->bits_per_weight != 0)
		return STATUS_CORRUPT_PACK;
	const struct pack_extent *const extent =
		&pack_extents_of(pack)[tensor->extent_index];
	const struct pack_unit_record_2 *const unit =
		&pack_units_of(pack)[extent->unit_index];
	const uint64_t offset = model->host_offsets[tensor->extent_index];
	if (unit->unit_kind != PLACEMENT_UNIT_HOST_ONLY ||
	    unit->layer_index != PACK_NO_LAYER || unit->extent_count != 1 ||
	    model->host_arena == NULL || offset > model->host_bytes ||
	    extent->byte_count > model->host_bytes - offset ||
	    tensor->byte_offset_in_extent > extent->byte_count ||
	    tensor->byte_count >
		    extent->byte_count - tensor->byte_offset_in_extent)
		return STATUS_CORRUPT_PACK;
	if (tensor->byte_count != external_bytes)
		return STATUS_INVALID_ARGUMENT;
	const unsigned char *const packed =
		(const unsigned char *)model->host_arena + offset +
		tensor->byte_offset_in_extent;
	return memcmp(external_tables, packed, external_bytes) == 0 ?
		       STATUS_OK :
		       STATUS_INVALID_ARGUMENT;
}
