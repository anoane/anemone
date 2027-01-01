/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_tp_stage_plan.c: the TP2 stage plans.
 */
#include "ds41f_tp_row_weights.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "models/deepseek_v41_flash/official/ds41f_official_hc.h"
#include "models/deepseek_v41_flash/official/ds41f_official_reference.h"
#include "ds41f_tp_layer.h"
#include "ds41f_tp_stage.h"
#include "ds41f_sum_card.h"
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_geometry.h"
#include "engine/library/rings/exact_ring_records.h"
#include "engine/library/exl3/exl3.h"
#include "engine/library/exl3/exl3_codebooks.h"
#include "engine/library/exl3/exl3_tc_choices.h"
#include "models/deepseek_v41_flash/draft/ds41f_dspark_records.h"
#include "ds41f_draft_share_records.h"
#include "engine/library/sampling/sampler_shard_records.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/checked_size.h"
#include "engine/backend/fill_records.h"
#include "engine/library/block_scaled_linear/expert_relaxed.h"
#include "common/hooks.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_scan.h"
#include "engine/formats/digest/pack_digest.h"
#include "engine/library/block_scaled_linear/relaxed_linear.h"
#include "engine/library/prepare_checks.h"

#include "models/deepseek_v41_flash/plan/ds41f_plan.h"
#include "ds41f_tp_layer_scales.h"
#include "ds41f_tp_plan_internal.h"
#include "ds41f_tp_vision.h"
#include "models/deepseek_v41_flash/tensors/ds41f_tensors.h"
#include "models/deepseek_v41_flash/hyper_connection/ds41f_site_front_records.h"

/* Cold stage inventory: intentionally separate from the PP and executable layer-zero entry points above. */
struct tp2_stage_pending {
	struct ds41f_tp2_pending_tensor tensor;
	uint32_t layer;
	bool is_expert;
};

static const struct ds41f_tensor_rule *tp2_stage_rule(uint32_t layer,
						      uint32_t tensor)
{
	return layer >= DS41F_DRAFT_FIRST_LAYER &&
			       tensor >= DS41F_TENSOR_ROUTER &&
			       tensor <= DS41F_TENSOR_ROUTER_BIAS ?
		       &ds41f_draft_router_rules[tensor - DS41F_TENSOR_ROUTER] :
		       &ds41f_layer_rules[tensor];
}

static int tp2_stage_pending_compare(const void *first, const void *second)
{
	const struct tp2_stage_pending *const left = first, *const right =
								    second;
	return ds41f_tp2_pending_compare(&left->tensor, &right->tensor);
}

/* batch_rows: a batched draft's rows behind a share area, over the thin draft's cut logits (draft_area's next part) */
_Static_assert(DS41F_DRAFT_SHARE_BATCH_ROWS == DS41F_BATCH_DRAFT_ROWS &&
		       (uint64_t)DS41F_DRAFT_SHARE_BATCH_ROWS *
				       DS41F_HIDDEN_ROW_BYTES <=
			       (uint64_t)STEP_DRAFT_MOST *
				       (DS41F_VOCABULARY_VALUE /
					TP_GROUP_MOST_RANKS) *
				       sizeof(float),
	       "a batched draft's rows fit the thin draft's cut logits");

#define TP2_STAGE_MARKOV_TABLES \
	2u /* draft_shards' ranks 1-3: the Markov head's embedding and head */
#define TP2_STAGE_RANK_DRAFT_GLOBALS \
	3u /* draft_layers' ranks 1-3: main_proj, main_norm and the draft's norm */
/* the stage's TC MoE workspaces: of the widest records (exl3_tc_records.h: rotated records keep the 640 layout) */
#define TC_WIDEST_INTERMEDIATE 640u
#ifndef DS41F_SAME_WIDTH_GROUPS
#define DS41F_SAME_WIDTH_GROUPS 0
#endif

bool ds41f_tp_same_width_groups = DS41F_SAME_WIDTH_GROUPS != 0;

/* head_shards' ranks 1-3: the final norm and their rows of the head (ds41f_tp_stage.h). */
static bool
tp2_stage_head_rows(const struct ds41f_tp2_stage_description *description)
{
	return description->head_shards && !description->include_head_and_draft;
}

static uint32_t
tp2_stage_jobs(uint64_t walked,
	       const struct ds41f_tp2_stage_description *description)
{
	uint32_t count = description->include_embedding &&
					 !description->embedding_in_host ?
				 1u :
				 0u;
	count += tp2_stage_head_rows(description) ? DS41F_TENSOR_GLOBALS - 1u :
						    0u;
	count += tp2_stage_head_rows(description) && description->draft_shards ?
			 TP2_STAGE_MARKOV_TABLES :
			 0u;
	count +=
		description->include_head_and_draft ?
			DS41F_TENSOR_GLOBALS - 1u + DS41F_TENSOR_DRAFT_GLOBALS :
			0;
	count += description->draft_layers &&
				 !description->include_head_and_draft ?
			 TP2_STAGE_RANK_DRAFT_GLOBALS :
			 0;
	for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++) {
		if ((walked & DS41F_BIT(layer)) == 0)
			continue;
		for (uint32_t tensor = 0; tensor < DS41F_TENSOR_LAYER_COUNT;
		     tensor++)
			count += (tp2_stage_rule(layer, tensor)->layers &
				  DS41F_BIT(layer)) != 0 ?
					 1u :
					 0u;
		count += description->engram_split && (DS41F_ENGRAM_LAYERS &
						       DS41F_BIT(layer)) != 0 ?
				 1u :
				 0u;
		count += (layer >= DS41F_DRAFT_FIRST_LAYER ?
				  DS41F_DRAFT_EXPERTS :
				  DS41F_EXPERTS) *
			 DS41F_EXPERT_MATRICES;
	}
	count += ds41f_tp_vision_jobs(description);
	return count;
}

/* Populate global source geometry before the single card layout, including sources owned by earlier stages. */
static void tp2_stage_holders(struct ds41f_plan *model, uint32_t card_index,
			      uint64_t targets, bool draft, bool draft_copy)
{
	struct ds41f_card *const card = &model->cards[card_index];
	card->layers = targets;
	card->holders =
		(uint32_t)(DS41F_BIT(DS41F_HOLDER_TRUNK) |
			   DS41F_BIT(DS41F_HOLDER_LAYER) |
			   (draft ? DS41F_BIT(DS41F_HOLDER_RESULT) |
					    DS41F_BIT(DS41F_HOLDER_DRAFT) :
				    0) |
			   (draft_copy ? DS41F_BIT(DS41F_HOLDER_DRAFT_COPY) :
					 0));
	uint32_t table = 0;
	for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++) {
		model->layer_card[layer] =
			(ds41f_walk_layers(card) & DS41F_BIT(layer)) != 0 ?
				card_index :
				BACKEND_MAXIMUM_CARDS;
		for (uint32_t tensor = 0; tensor < DS41F_TENSOR_LAYER_COUNT;
		     tensor++)
			model->layer_tensors[layer][tensor].card =
				BACKEND_MAXIMUM_CARDS;
		if ((DS41F_SOURCE_LAYERS & DS41F_BIT(layer)) != 0) {
			const uint64_t entries =
				model->limits.context_token_limit /
				((DS41F_POOLED_LAYERS & DS41F_BIT(layer)) != 0 ?
					 DS41F_POOLED_RATIO :
					 DS41F_DIRECT_RATIO);
			model->pool_session_bytes[layer] =
				entries *
				DS41F_POOL_ENTRY_BYTES(model->pool_records);
			model->key_session_bytes[layer] =
				(uint64_t)ds41f_key_entries_held(
					(uint32_t)entries,
					ds41f_key_share_of(card, layer)) *
				DS41F_KEY_ENTRY_BYTES(model->key_records);
		}
		if ((targets & DS41F_BIT(layer)) != 0) {
			card->holders |=
				(uint32_t)((DS41F_INDEX_LAYERS &
					    DS41F_BIT(layer)) != 0 ?
						   DS41F_BIT(
							   DS41F_HOLDER_INDEX) :
						   0);
			card->holders |=
				(uint32_t)((DS41F_SOURCE_LAYERS &
					    DS41F_BIT(layer)) != 0 ?
						   DS41F_BIT(
							   DS41F_HOLDER_SOURCE) :
						   0);
			card->holders |=
				(uint32_t)((DS41F_POOLED_LAYERS &
					    DS41F_BIT(layer)) != 0 ?
						   DS41F_BIT(
							   DS41F_HOLDER_POOLED) :
						   0);
			card->holders |=
				(uint32_t)(layer == DS41F_CANDIDATE_SOURCE ||
							   (DS41F_CANDIDATE_READERS &
							    DS41F_BIT(layer)) !=
								   0 ?
						   DS41F_BIT(
							   DS41F_HOLDER_CANDIDATES) :
						   0);
		}
		if ((DS41F_ENGRAM_LAYERS & DS41F_BIT(layer)) != 0) {
			if ((targets & DS41F_BIT(layer)) != 0) {
				card->holders |= (uint32_t)DS41F_BIT(
					DS41F_HOLDER_ENGRAM);
				card->engram_tables |=
					(uint32_t)DS41F_BIT(table);
			}
			table++;
		}
	}
}

/* chunk_rank of chunk_count: the inner chunk a routed expert's matrices take (exl3_expert_rotation's
 * ds41f_exl3_tc_expert_chunk; the stage's rank of its ranks otherwise), or a part of engram.wkv's outputs. */
MUST_CHECK static result_status tp2_stage_tensor_add(
	const struct pack_record *pack, struct ds41f_tp2_stage_plan *stage,
	struct tp2_stage_pending *pending, uint32_t capacity, const char *name,
	const struct ds41f_tensor_rule *rule, bool split_outputs,
	bool split_inputs, struct ds41f_tensor *tensor_out, uint32_t layer,
	uint64_t *expert_offset, uint32_t chunk_rank, uint32_t chunk_count)
{
	if (stage->job_count >= capacity)
		return STATUS_INVALID_ARGUMENT;
	struct tp2_stage_pending *const item = &pending[stage->job_count];
	const struct ds41f_tp2_stage_description *const description =
		&stage->description;
	const bool whole = layer >= DS41F_DRAFT_FIRST_LAYER &&
			   !description->draft_layers;
	const result_status status = ds41f_tp2_tensor_find(
		pack, name, rule, description->card, whole ? 0u : chunk_rank,
		whole ? 1u : chunk_count, split_outputs, split_inputs,
		description->exact_output_shards, tensor_out, &item->tensor);
	if (status == STATUS_OK) {
		item->layer = layer;
		item->is_expert = expert_offset != NULL;
		item->tensor.expert_offset = expert_offset;
		stage->job_count++;
	}
	return status;
}

/* The most entries an index layer of the card scores (card_lay_out's INDEX_SCORES row). */
static uint64_t card_index_entries(const struct ds41f_plan *plan,
				   const struct ds41f_card *card)
{
	uint64_t entries = 0;
	for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++) {
		const uint32_t source =
			ds41f_latest_of(DS41F_SOURCE_LAYERS, layer);
		const uint64_t scored =
			source < DS41F_LAYERS ?
				plan->key_session_bytes[source] /
					DS41F_KEY_ENTRY_BYTES(
						plan->key_records) :
				0u;
		entries = (card->layers & DS41F_INDEX_LAYERS &
			   DS41F_BIT(layer)) != 0 &&
					  scored > entries ?
				  scored :
				  entries;
	}
	return entries;
}

/* The end of areas that a stage's card took from its arena's end up to next (arena_cursor.h): the arena ends there now,
 * in the channels' records too, which peer qualification compares; are_exchanged: they are the exchanges' own. */
MUST_CHECK static result_status
stage_areas_end(struct ds41f_tp2_stage_plan *stage, uint64_t next,
		bool are_exchanged)
{
	struct ds41f_card *const card =
		&stage->model->cards[stage->description.card];
	if (next == UINT64_MAX)
		return STATUS_INVALID_ARGUMENT;
	if (are_exchanged)
		stage->communication_byte_count =
			size_add(stage->communication_byte_count,
				 next - card->arena_byte_count);
	card->arena_byte_count = next;
	for (uint32_t index = 0; index < stage->channel_count; index++)
		stage->channels[index].collective.arena_byte_count = next;
	return STATUS_OK;
}

result_status ds41f_tp_row_stage_end(struct ds41f_tp2_stage_plan *stage,
				     uint64_t end)
{
	return stage_areas_end(stage, end, false);
}

result_status ds41f_tp2_stage_sum_room(struct ds41f_tp2_stage_plan *stage)
{
	const uint64_t end =
		stage->model->cards[stage->description.card].arena_byte_count;
	return stage_areas_end(stage, size_add(end, DS41F_SUM_LINE), true);
}

MUST_CHECK static result_status
tp2_stage_channels(struct ds41f_tp2_stage_plan *stage)
{
	const struct ds41f_tp2_stage_description *const description =
		&stage->description;
	struct ds41f_card *const card = &stage->model->cards[description->card];
	if (description->rank_count == 1u)
		return STATUS_OK;
	stage->channel_rows =
		ds41f_tp_channel_rows(description->limits.row_capacity);
	/* draft_layers: the draft's stages' channels behind the 40 layers' */
	const uint32_t channel_layers =
		description->target_layer_count +
		(description->draft_layers ? DS41F_DRAFT_STAGES : 0u);
	stage->channel_count = channel_layers * DS41F_TP2_SITES;
	stage->channels =
		FAULT_POINT(model_v41_tp2_stage_channels_memory) ?
			NULL :
			calloc(stage->channel_count, sizeof(*stage->channels));
	if (stage->channels == NULL)
		return STATUS_OUT_OF_MEMORY;
	uint64_t next = card->arena_byte_count;
	if (description->original_wide_experts) {
		/* Fused fronts require zero counters across calls. The wide router writes the ordinary wide plan's
         * aliased scratch in ROUTER_PICKS, so this recipe keeps its scratch beyond the base state instead. */
		card->front_scratch_offset =
			ds41f_take(&next, DS41F_FUSED_SCRATCH_BYTES);
		card->producer_arrivals_offset =
			size_add(card->front_scratch_offset,
				 DS41F_SITE_FRONT_SCRATCH_BYTES);
	}
	const uint32_t ranks = description->rank_count;
	const uint64_t compact_bytes =
		(uint64_t)stage->channel_rows * DS41F_HEADS_ROW_BYTES / ranks;
	stage->compact =
		(struct linear_range){ ds41f_take(&next, compact_bytes),
				       compact_bytes };
	const uint64_t scratch =
			       card->array_offset[DS41F_ARRAY_ATTENTION_SCORES],
		       behind = card->array_offset[DS41F_ARRAY_GROUPS];
	if (description->index_span && scratch != PROGRAM_NOWHERE &&
	    behind != PROGRAM_NOWHERE) {
		/* a span's scores and split annex (ds41f_index_scan.h) in the attention core's scratch, which a half's
		 * core writes only behind the half's scans; candidate readers score a fixed extent at any context */
		const uint64_t keys = card_index_entries(stage->model, card);
		const uint64_t entries =
			keys > DS41F_CONTEXT_WITHOUT_CANDIDATES ?
				keys :
				DS41F_CONTEXT_WITHOUT_CANDIDATES;
		stage->index_rows = ds41f_index_span_rows(
			behind - scratch, entries, DS41F_SPAN_ROWS);
		stage->index_scores = (struct linear_range){
			scratch,
			stage->index_rows * ds41f_index_score_row_bytes(entries)
		};
	}
	/* BATCH steps, and with piece_rings any step of more than 8 rows: BF16 rings of up to 64 rows (a bank a
	 * count) */
	const bool bf16_rings = ranks == DS41F_TP4_RANKS &&
				description->wire_format == ORDERED_PUSH_BF16;
	const bool batch_rings =
		(description->batch ||
		 (description->piece_rings &&
		  description->limits.row_capacity > LINEAR_MAXIMUM_ROWS)) &&
		bf16_rings && !description->exact_output_shards;
	stage->ring_rows = !batch_rings ? LINEAR_MAXIMUM_ROWS :
			   description->batch ?
					  ds41f_tp2_batch_rows(description) :
					  PROGRAM_BATCH_MOST_ROWS;
	if (stage->ring_rows < LINEAR_MAXIMUM_ROWS)
		stage->ring_rows = LINEAR_MAXIMUM_ROWS;
	if (!description->exact_output_shards && bf16_rings) {
		/* a ring's packed rows alone: no gather of pairs or of float32 sums */
		const uint64_t packed_bytes = (uint64_t)stage->ring_rows *
					      DS41F_HIDDEN * sizeof(uint16_t);
		stage->exact_hidden =
			(struct linear_range){ ds41f_take(&next, packed_bytes),
					       packed_bytes };
	} else if (description->exact_output_shards) {
		/* exl3_wide_entry: a chunk's gathered pairs and sums (its gathers a slab at a time), else a slab's */
		const uint64_t gathered_rows =
			description->exl3_wide_entry ||
					description->original_wide_experts ?
				description->limits.row_capacity :
				LINEAR_MAXIMUM_ROWS;
		const uint64_t hidden_bytes =
			gathered_rows * DS41F_EXPERTS_PER_ROW *
			DS41F_EXPERT_INNER * sizeof(uint16_t);
		const uint64_t sum_bytes =
			gathered_rows * DS41F_HIDDEN * sizeof(float);
		stage->exact_hidden =
			(struct linear_range){ ds41f_take(&next, hidden_bytes),
					       hidden_bytes };
		stage->exact_sums =
			(struct linear_range){ ds41f_take(&next, sum_bytes),
					       sum_bytes };
	}
	if (description->exact_dense) {
		/* the thin gathers' owner-major slots, then a piece's own outputs [rows][widest own]
		 * (ds41f_program_gathers.c) */
		const uint64_t dense_input_bytes =
			(uint64_t)LINEAR_MAXIMUM_ROWS * DS41F_WIDEST_ROW *
				sizeof(uint16_t) +
			(uint64_t)description->limits.row_capacity *
				(DS41F_WIDEST_ROW / ranks) * sizeof(uint16_t);
		stage->dense_input = (struct linear_range){
			ds41f_take(&next, dense_input_bytes), dense_input_bytes
		};
	}
	const uint64_t elements = (uint64_t)stage->channel_rows * DS41F_HIDDEN;
	const uint64_t bytes = elements * sizeof(float);
	const uint64_t signals = (uint64_t)ORDERED_PUSH_PHASES * ranks *
				 ORDERED_COLLECTIVE_LINE_BYTES;
	/* compact_scratch, channels the layers share: BF16 inboxes for the BF16 wire, and one slot for both parities
	 * (ordered_push.h) */
	const bool compact = description->compact_scratch &&
			     stage->channel_rows > LINEAR_MAXIMUM_ROWS;
	const uint64_t inbox_bytes = compact && description->wire_format ==
							     ORDERED_PUSH_BF16 ?
					     elements * DS41F_BF16 :
					     bytes;
	const uint64_t stride_bytes =
		signals + DS41F_TP_LOCAL_VECTORS * bytes + ranks * inbox_bytes;
	const uint64_t stride =
		size_round_up(stride_bytes, DS41F_ARRAY_ALIGNMENT_BYTES);
	for (uint32_t index = 0; index < stage->channel_count; index++) {
		struct ds41f_tp2_stage_channel *const channel =
			&stage->channels[index];
		channel->layer = description->first_target_layer +
				 index / DS41F_TP2_SITES;
		channel->site = index % DS41F_TP2_SITES;
		if ((description->limits.row_capacity > LINEAR_MAXIMUM_ROWS ||
		     description->lane) &&
		    index >= DS41F_TP2_SITES) {
			channel->collective =
				stage->channels[channel->site].collective;
			channel->ring_offset =
				stage->channels[channel->site].ring_offset;
			channel->ring_bank_bytes =
				stage->channels[channel->site].ring_bank_bytes;
			channel->ring_row_bytes =
				stage->channels[channel->site].ring_row_bytes;
			channel->dense_ring_offset =
				stage->channels[channel->site].dense_ring_offset;
			channel->dense_ring_bank_bytes =
				stage->channels[channel->site]
					.dense_ring_bank_bytes;
			continue;
		}
		const uint64_t table_offset = ds41f_take(
			&next, (uint64_t)ranks * ORDERED_COLLECTIVE_PEER_BYTES);
		const uint64_t region = ds41f_take(
			&next,
			size_multiply(stride,
				      compact ? 1u : ORDERED_COLLECTIVE_SLOTS));
		if (description->exact_output_shards || bf16_rings) {
			const uint64_t payload_bytes =
				batch_rings ?
					(uint64_t)stage->ring_rows *
						DS41F_HIDDEN *
						sizeof(uint16_t) :
				channel->site == 0 ?
					(uint64_t)LINEAR_MAXIMUM_ROWS *
						DS41F_EXPERTS_PER_ROW *
						DS41F_EXPERT_INNER *
						sizeof(uint16_t) :
					(uint64_t)LINEAR_MAXIMUM_ROWS *
						DS41F_HIDDEN * sizeof(float);
			const uint64_t maximum_packs =
				description->exl3_all_targets &&
						channel->site == 0 &&
						!batch_rings ?
					(uint64_t)LINEAR_MAXIMUM_ROWS *
						DS41F_EXPERTS_PER_ROW *
						DS41F_TP4_LARGE_INNER *
						sizeof(uint16_t) /
						EXACT_RING_PACK_BYTES :
					payload_bytes / ranks /
						EXACT_RING_PACK_BYTES;
			/* a bank a row count: one size, the gathers' slots of the most packs (the thin banks: room for
			 * the
             * BF16 sum's of 8 rows too); batch_rings: the BF16 sum's slots of its own rows (12 a pack: 64
             * rows in a
             * gather-sized bank overran it into the next channel's peer table, pf17) */
			const uint64_t row_packs = (uint64_t)DS41F_HIDDEN *
						   sizeof(uint16_t) / ranks /
						   EXACT_RING_PACK_BYTES;
			channel->ring_row_bytes =
				batch_rings ?
					size_round_up(
						row_packs *
							exact_ring_pack_slot_bytes(
								EXACT_RING_BF16_SUM),
						DS41F_ARRAY_ALIGNMENT_BYTES) :
					0;
			channel->ring_bank_bytes = size_round_up(
				exact_ring_bank_bytes(
					batch_rings ? 0 : maximum_packs,
					EXACT_RING_GATHER),
				DS41F_ARRAY_ALIGNMENT_BYTES);
			channel->ring_offset = ds41f_take(
				&next,
				ds41f_ring_bank_start(channel->ring_bank_bytes,
						      channel->ring_row_bytes,
						      stage->ring_rows + 1u));
		}
		/* a shared layer's gather writes 8 rows of the step's arrays: a stage of fewer rows shares none */
		if (index == 0 && description->index_share != 0 &&
		    ranks == DS41F_TP4_RANKS &&
		    description->limits.row_capacity >= LINEAR_MAXIMUM_ROWS) {
			const uint64_t share_bytes =
				ds41f_index_share_bank_bytes(
					DS41F_SELECTION_ROW_BYTES) +
				ds41f_index_share_bank_bytes(
					DS41F_CANDIDATES_ROW_BYTES);
			stage->index_share_banks = (struct linear_range){
				ds41f_take(&next, share_bytes), share_bytes
			};
		}
		if (index == 0 && description->engram_split) {
			const uint64_t gate_bytes = ds41f_engram_bank_start(
				description->limits.row_capacity,
				DS41F_ENGRAM_GATE_FORMS);
			stage->engram_banks = (struct linear_range){
				ds41f_take(&next, gate_bytes), gate_bytes
			};
		}
		if (index == 0 && description->index_key_shares) {
			const uint64_t picks_bytes =
				DS41F_KEY_SHARES *
				ds41f_key_picks_stride(
					description->limits.row_capacity);
			stage->key_picks = (struct linear_range){
				ds41f_take(&next, picks_bytes), picks_bytes
			};
			stage->key_picks_bank = (struct linear_range){
				ds41f_take(&next, ds41f_key_picks_bank_bytes()),
				ds41f_key_picks_bank_bytes()
			};
		}
		if (description->exact_dense) {
			/* separate banks: a bank keeps one gather geometry per prepared row count (two-epoch slots);
			 * site 0 the
             * groups (wo_a's 8192 columns), site 1 the sublayer output (5120) */
			const uint64_t dense_payload_bytes =
				(uint64_t)LINEAR_MAXIMUM_ROWS *
				sizeof(uint16_t) *
				(channel->site == 0 ? DS41F_WIDEST_ROW :
						      DS41F_HIDDEN);
			const uint64_t dense_packs = dense_payload_bytes /
						     ranks /
						     EXACT_RING_PACK_BYTES;
			channel->dense_ring_bank_bytes = size_round_up(
				exact_ring_bank_bytes(dense_packs,
						      EXACT_RING_GATHER),
				DS41F_ARRAY_ALIGNMENT_BYTES);
			channel->dense_ring_offset = ds41f_take(
				&next, channel->dense_ring_bank_bytes *
					       LINEAR_MAXIMUM_ROWS);
		}
		channel->collective.arguments = (struct ordered_push_arguments){
			.peer_table_offset = table_offset,
			.region_offset = region,
			.input_offset = signals,
			.output_offset = signals + bytes,
			.inbox_offset =
				signals + DS41F_TP_LOCAL_VECTORS * bytes,
			.step_offset = card->array_offset[DS41F_ARRAY_STEP],
			.parity_stride = compact ? 0u : stride,
			.deadline_cycles = DS41F_TP2_DEADLINE_CYCLES,
			.inbox_rank_stride = inbox_bytes,
			.element_count = (uint32_t)elements,
			.rank_count = ranks,
			.rank = description->rank,
			.payload_format = description->wire_format
		};
	}
	return stage_areas_end(stage, next, true);
}

/* The layer's routed-expert widths, codebook and input rotation, from the pack: every expert matrix EXL3 (mul1, A4NX or
 * FITQ) of one codebook, or none EXL3 (bits 0); the gate and up matrices of one input rotation (plan's
 * exl3_input_rotation), the down matrices H128 alone; each expert's gate and up matrices of one width and its down
 * matrix of one (the pack's open refused a width this build does not decode); at most EXL3_LAYER_GROUP_PAIRS (gate and
 * up, down) width pairs a layer, or EXL3_LAYER_WIDTH_PAIRS where a job names its widths (plan->exl3_widths). A refusal
 * names the first matrix that breaks it, before anything loads. */
MUST_CHECK static result_status
tp2_stage_exl3_discover(const struct pack_record *pack, uint32_t layer,
			struct ds41f_plan *model)
{
	struct exl3_layer_widths layer_widths = { 0 };
	uint32_t layer_codebook = EXL3_CODEBOOK_MUL1, layer_rotation = 0;
	bool any_exl3 = false;
	for (uint32_t expert = 0; expert < DS41F_EXPERTS; expert++) {
		uint32_t widths[DS41F_EXPERT_MATRICES] = { 0 };
		char name[DS41F_NAME_CAPACITY];
		for (uint32_t matrix = 0; matrix < DS41F_EXPERT_MATRICES;
		     matrix++) {
			const int length = snprintf(
				name, sizeof(name),
				"layers.%u.ffn.experts.%u.%s", layer, expert,
				ds41f_expert_rules[matrix].name);
			if (length <= 0 || length >= DS41F_NAME_CAPACITY)
				return STATUS_INVALID_ARGUMENT;
			const uint32_t found =
				pack_find_tensor(pack, name, (uint32_t)length);
			if (found == PACK_NOT_FOUND)
				return STATUS_CORRUPT_PACK;
			const struct pack_tensor *const tensor =
				&pack_tensors_of(pack)[found];
			const bool trellis = exl3_format_is_trellis(
				(enum weight_format_code)tensor->weight_format);
			widths[matrix] = trellis ? tensor->bits_per_weight : 0u;
			const uint32_t codebook =
				trellis ?
					exl3_codebook_of_format(
						(enum weight_format_code)
							tensor->weight_format) :
					(uint32_t)EXL3_CODEBOOK_MUL1;
			const uint32_t rotation = exl3_rotation_of_format(
				(enum weight_format_code)tensor->weight_format);
			if (expert == 0 && matrix == 0) {
				const struct exl3_codebook_kernels *const
					kernels = exl3_codebook_kernels_of(
						codebook);
				any_exl3 = trellis;
				layer_codebook = codebook;
				layer_rotation = rotation;
				layer_widths.is_width_a_job =
					kernels != NULL && kernels->width_a_job;
			} else if (rotation != (matrix == DS41F_TENSOR_DOWN ?
							0u :
							layer_rotation)) {
				LOG_ERROR(
					"%s: input rotation %" PRIu32
					" where layer %" PRIu32
					"'s first gate has %" PRIu32
					" (0: H128): a layer's gate and up matrices take one input rotation, its "
					"down matrices H128",
					name, rotation, layer, layer_rotation);
				return STATUS_UNSUPPORTED;
			} else if (trellis != any_exl3 ||
				   codebook != layer_codebook) {
				LOG_ERROR(
					"%s: EXL3 codebook %" PRIu32
					" (format %u) differs from layer %" PRIu32
					"'s first expert matrix (%" PRIu32
					"%s): codebooks and formats within a layer are not supported by this build",
					name, codebook,
					(unsigned)tensor->weight_format, layer,
					layer_codebook,
					any_exl3 ? "" : ", not EXL3");
				return STATUS_UNSUPPORTED;
			}
		}
		/* the up matrix takes the gate's width, the down matrix its own */
		if (widths[DS41F_TENSOR_UP] != widths[DS41F_TENSOR_GATE]) {
			LOG_ERROR(
				"layers.%u.ffn.experts.%u: up width %" PRIu32
				" differs from its gate's %" PRIu32
				": an expert's gate and up matrices are one width in this build",
				layer, expert, widths[DS41F_TENSOR_UP],
				widths[DS41F_TENSOR_GATE]);
			return STATUS_UNSUPPORTED;
		}
		if (any_exl3 && !exl3_layer_widths_add(
					&layer_widths, expert,
					(struct exl3_width_pair){
						widths[DS41F_TENSOR_GATE],
						widths[DS41F_TENSOR_DOWN] })) {
			LOG_ERROR(
				"layers.%u.ffn.experts.%u: widths %" PRIu32
				" (gate and up) and %" PRIu32
				" (down), one pair too many after %" PRIu32
				"/%" PRIu32 " and %" PRIu32 "/%" PRIu32
				": a layer holds at most %u (gate and up, down) width pairs in this build",
				layer, expert, widths[DS41F_TENSOR_GATE],
				widths[DS41F_TENSOR_DOWN],
				layer_widths.pairs[0].gate_up,
				layer_widths.pairs[0].down,
				layer_widths.pairs[1].gate_up,
				layer_widths.pairs[1].down,
				layer_widths.is_width_a_job ?
					EXL3_LAYER_WIDTH_PAIRS :
					EXL3_LAYER_GROUP_PAIRS);
			return STATUS_UNSUPPORTED;
		}
	}
	if (ds41f_tp_same_width_groups && layer_widths.pair_count == 1u) {
		/* the odd experts a second pair of the same widths */
		layer_widths.pairs[1] = layer_widths.pairs[0];
		layer_widths.pair_count = EXL3_LAYER_GROUP_PAIRS;
		for (uint32_t expert = 0; expert < DS41F_EXPERTS; expert++)
			layer_widths.pair_of[expert] =
				(uint8_t)(expert % EXL3_LAYER_GROUP_PAIRS);
	}
	model->exl3_widths[layer] = layer_widths;
	model->exl3_codebook[layer] = layer_codebook;
	model->exl3_input_rotation[layer] = layer_rotation;
	return STATUS_OK;
}

/* head_shards: the sampler's exchange area, peer table and settings copy (the result card: also the table of every
 * rank's copy) behind everything else of the stage; with
 * draft_shards, ranks 1-3's draft area or rank 0's share table and counters (ds41f_tp_stage.h). */
MUST_CHECK static result_status
tp2_stage_sampler_areas(struct ds41f_tp2_stage_plan *stage)
{
	const struct ds41f_tp2_stage_description *const description =
		&stage->description;
	struct ds41f_card *const card = &stage->model->cards[description->card];
	uint64_t next = card->arena_byte_count;
	const uint64_t peers = (uint64_t)TP_GROUP_MOST_RANKS * sizeof(uint64_t);
	stage->sampler_exchange = (struct linear_range){
		ds41f_take(&next,
			   (uint64_t)SAMPLER_SHARD_DEFAULT_EXCHANGE_BYTES),
		(uint64_t)SAMPLER_SHARD_DEFAULT_EXCHANGE_BYTES
	};
	stage->sampler_peers = (struct linear_range){
		ds41f_take(&next, SAMPLER_SHARD_PEER_TABLE_BYTES),
		SAMPLER_SHARD_PEER_TABLE_BYTES
	};
	const uint64_t settings =
		SAMPLER_SETTINGS_SLOTS_OFFSET +
		(uint64_t)description->limits.session_capacity *
			SAMPLER_SETTINGS_SLOT_BYTES;
	stage->sampler_settings =
		(struct linear_range){ ds41f_take(&next, settings), settings };
	if (description->include_head_and_draft)
		stage->sampler_settings_peers =
			(struct linear_range){ ds41f_take(&next, peers),
					       peers };
	if (description->draft_shards && description->include_head_and_draft) {
		const uint64_t counters =
			(uint64_t)DS41F_DRAFT_SHARE_RANKS * sizeof(uint32_t);
		stage->draft_peers =
			(struct linear_range){ ds41f_take(&next, peers),
					       peers };
		stage->draft_counters =
			(struct linear_range){ ds41f_take(&next, counters),
					       counters };
	} else if (description->draft_shards) {
		const uint64_t draft_bytes =
			DS41F_DRAFT_SHARE_AREA_BYTES +
			(uint64_t)STEP_DRAFT_MOST *
				(DS41F_VOCABULARY_VALUE / TP_GROUP_MOST_RANKS *
					 sizeof(float) +
				 STEP_DRAFT_RESULT_BYTES +
				 DS41F_DRAFT_MARKOV_ROW_BYTES);
		stage->draft_area =
			(struct linear_range){ ds41f_take(&next, draft_bytes),
					       draft_bytes };
	}
	return stage_areas_end(stage, next, true);
}

/* --sampler_top_k_single's lists as the sampler shards take them, with DIAG_SAMPLER_NUCLEUS counted. */
static uint32_t sampler_lists(void)
{
	return ds41f_sampler_top_k_single == 0 ?
		       0u :
		       SAMPLER_SHARD_LISTS_TOP_K |
			       (ds41f_sampler_top_k_single ==
						DS41F_SAMPLER_NUCLEUS_LISTS ?
					SAMPLER_SHARD_LISTS_NUCLEUS :
					0u) |
			       (getenv("DIAG_SAMPLER_NUCLEUS") != NULL ?
					SAMPLER_SHARD_LISTS_COUNTED :
					0u);
}

/* Optional barrier storage is last, so all inherited offsets stay fixed; --sampler_top_k_single's lists behind it. */
MUST_CHECK static result_status
tp2_stage_sampler_entry(struct ds41f_tp2_stage_plan *stage)
{
	struct ds41f_card *const card =
		&stage->model->cards[stage->description.card];
	uint64_t next = card->arena_byte_count;
	stage->sampler_entry = (struct linear_range){
		ds41f_take(&next, (uint64_t)SAMPLER_SHARD_ENTRY_BYTES),
		(uint64_t)SAMPLER_SHARD_ENTRY_BYTES
	};
	const uint32_t lists = stage->model->sampler_top_k_single;
	if (lists != 0) {
		const bool counted = (lists & SAMPLER_SHARD_LISTS_COUNTED) != 0;
		const uint64_t bytes =
			(uint64_t)SAMPLER_SHARD_TOP_K_BYTES +
			(counted ? SAMPLER_SHARD_COUNTS_BYTES : 0u);
		stage->sampler_top_k =
			(struct linear_range){ ds41f_take(&next, bytes),
					       bytes };
		card->sampler_counts_offset =
			counted ? stage->sampler_top_k.byte_offset +
					  (uint64_t)SAMPLER_SHARD_TOP_K_BYTES :
				  0;
		stage->sampler_top_k_peers = (struct linear_range){
			ds41f_take(&next, SAMPLER_SHARD_TOP_K_PEER_TABLE_BYTES),
			SAMPLER_SHARD_TOP_K_PEER_TABLE_BYTES
		};
	}
	return stage_areas_end(stage, next, true);
}

/* exl3_tc_moe: the tensor-core MoE workspace (exl3_tc_records.h) of the calls it takes (at most 64 rows, a tail
 * program's tail_rows: ds41f_tp_stage.h) at the larger intermediate, then the prefill form's, behind everything
 * else; with tail_overlay a tail program's calls take theirs from the first over the second, and with compact_scratch
 * both the prefill form and the tail's calls over the attention core's arrays (ds41f_tp_stage.h). */
#define MOE_ROWS_DECIMAL_BASE 10 /* DIAG_MOE_ROWS's layers and slots */
#define MOE_ROWS_SLOTS_MARK ':' /* DIAG_MOE_ROWS=l0,l1,...:slots */
/* a rank's slots at most (the cards' memory bounds them first) */
#define MOE_ROWS_MOST_SLOTS (1u << 24)
/* DIAG_MOE_ROWS=l0,l1,...[:slots]: a rank's row slots, shared by its layers (DS41F_MOE_ROWS_CAPACITY without, or
 * with a count that does not parse) */
static uint32_t moe_rows_capacity(void)
{
	const char *const text = getenv("DIAG_MOE_ROWS");
	const char *const mark =
		text != NULL ? strchr(text, MOE_ROWS_SLOTS_MARK) : NULL;
	char *end = NULL;
	const unsigned long slots =
		mark != NULL ? strtoul(mark + 1, &end, MOE_ROWS_DECIMAL_BASE) :
			       0;
	return mark != NULL && end != mark + 1 && *end == '\0' && slots > 0 &&
			       slots <= MOE_ROWS_MOST_SLOTS ?
		       (uint32_t)slots :
		       DS41F_MOE_ROWS_CAPACITY;
}

/* DIAG_MOE_ROWS=l0,l1,...[:slots]: the layers whose rows rank r records, those at r, r + 4, ... of the list (0:
 * none, or a list that does not parse) */
static uint64_t moe_rows_layers(uint32_t card)
{
	const char *text = getenv("DIAG_MOE_ROWS");
	uint64_t layers = 0;
	for (uint32_t index = 0; text != NULL && *text != '\0'; index++) {
		char *end = NULL;
		const unsigned long layer =
			strtoul(text, &end, MOE_ROWS_DECIMAL_BASE);
		if (end == text || layer >= DS41F_LAYERS)
			return 0;
		layers |= index % DS41F_TP4_RANKS == card ? 1ull << layer : 0;
		text = *end == ',' ? end + 1 : NULL;
	}
	return layers;
}

#ifdef DIAG_FULL_STEP_ROWS
/* -DDIAG_FULL_STEP_ROWS, a stage without prefill calls (rows <= EXL3_TC_MOST_ROWS): DIAG_MOE_ROWS's regions for its
 * full programs' TC calls (exl3_tc_rows), behind its TC workspace; no sums region (prefill calls only fill it) */
static void tp2_stage_full_step_rows(struct ds41f_card *card, uint32_t rank,
				     uint64_t *next)
{
	card->moe_rows_layers =
		getenv("DIAG_MOE_STATS") != NULL ? moe_rows_layers(rank) : 0;
	const uint32_t rows_layers =
		(uint32_t)__builtin_popcountll(card->moe_rows_layers);
	card->moe_rows_slots =
		rows_layers != 0 ? moe_rows_capacity() / rows_layers : 0;
	card->moe_rows_stride =
		EXL3_TCP_ROWS_HEADER_BYTES +
		(uint64_t)card->moe_rows_slots *
			exl3_tcp_row_bytes(DS41F_EXL3_TC_HIDDEN,
					   DS41F_EXL3_TC_PAIRS_PER_ROW);
	if (rows_layers != 0)
		card->moe_rows_offset =
			ds41f_take(next, rows_layers * card->moe_rows_stride);
}
#endif

/* compact_scratch: the card's attention core arrays (its heads, queries, output and scores), which lie together */
_Static_assert(DS41F_ARRAY_QUERIES == DS41F_ARRAY_HEADS + 1 &&
		       DS41F_ARRAY_ATTENTION_OUTPUT ==
			       DS41F_ARRAY_QUERIES + 1 &&
		       DS41F_ARRAY_ATTENTION_SCORES ==
			       DS41F_ARRAY_ATTENTION_OUTPUT + 1 &&
		       DS41F_ARRAY_GROUPS == DS41F_ARRAY_ATTENTION_SCORES + 1,
	       "the attention core's arrays follow each other");
static struct linear_range
attention_core_arrays(const struct ds41f_tp2_stage_plan *stage,
		      const struct ds41f_card *card)
{
	const uint64_t first = card->array_offset[DS41F_ARRAY_HEADS],
		       end = card->array_offset[DS41F_ARRAY_GROUPS];
	return stage->description.compact_scratch && first != PROGRAM_NOWHERE &&
			       end != PROGRAM_NOWHERE && end > first ?
		       (struct linear_range){ first, end - first } :
		       (struct linear_range){ 0 };
}

/* A FITQ2 map's ranges (ds41f_tp_stage.h), in place of tp2_stage_exl3_tc_workspace's */
MUST_CHECK static result_status
tp2_stage_fitq2_ranges(struct ds41f_tp2_stage_plan *stage)
{
	const struct ds41f_card *const card =
		&stage->model->cards[stage->description.card];
	uint64_t next = card->arena_byte_count;
	const uint64_t rows = stage->channel_rows;
	const uint64_t bytes = ds41f_fitq2_workspace_bytes(
			       rows, DS41F_TP4_LARGE_INNER),
		       step_bytes = ds41f_fitq2_workspace_bytes(
			       rows < EXL3_TC_MOST_ROWS ? rows :
							  EXL3_TC_MOST_ROWS,
			       DS41F_TP4_LARGE_INNER);
	const struct linear_range core = attention_core_arrays(stage, card);
	const bool over_core = bytes <= core.byte_count;
	stage->fitq2_workspace = (struct linear_range){
		over_core ? core.byte_offset : ds41f_take(&next, bytes), bytes
	};
	stage->fitq2_step_workspace = (struct linear_range){
		over_core ? ds41f_take(&next, step_bytes) :
			    stage->fitq2_workspace.byte_offset,
		step_bytes
	};
	stage->fitq2_scratch = ds41f_fitq2_scratch_take(&next);
	stage->fitq2_counters = ds41f_fitq2_counters_take(&next);
	return stage_areas_end(stage, next, false);
}

static bool is_fitq2_map(const struct ds41f_plan *model)
{
	bool is_fitq2 = false;
	for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++)
		is_fitq2 = is_fitq2 || ds41f_fitq2_layer(model, layer);
	return is_fitq2;
}

MUST_CHECK static result_status
tp2_stage_exl3_tc_workspace(struct ds41f_tp2_stage_plan *stage)
{
	if (is_fitq2_map(stage->model))
		return tp2_stage_fitq2_ranges(stage);
	struct ds41f_card *const card =
		&stage->model->cards[stage->description.card];
	uint64_t next = card->arena_byte_count;
	const uint64_t capacity = stage->description.limits.row_capacity;
	const uint64_t tail_rows = capacity < stage->description.tail_rows ?
					   capacity :
					   stage->description.tail_rows;
	const uint64_t prefill_rows =
		capacity < EXL3_TCP_CHUNK_ROWS ? capacity : EXL3_TCP_CHUNK_ROWS;
	const bool overlay = stage->description.tail_overlay &&
			     tail_rows > EXL3_TC_MOST_ROWS &&
			     prefill_rows > EXL3_TC_MOST_ROWS;
	const uint64_t calls = !overlay && tail_rows > EXL3_TC_MOST_ROWS ?
				       tail_rows :
				       EXL3_TC_MOST_ROWS;
	const uint64_t rows = capacity < calls ? capacity : calls;
	const uint64_t bytes = exl3_tc_workspace_bytes(
		rows * DS41F_EXL3_TC_PAIRS_PER_ROW, TC_WIDEST_INTERMEDIATE,
		DS41F_EXL3_TC_HIDDEN);
	stage->exl3_tc_workspace =
		(struct linear_range){ ds41f_take(&next, bytes), bytes };
	const uint64_t tail_bytes =
		overlay ?
			exl3_tc_workspace_bytes(
				tail_rows * DS41F_EXL3_TC_PAIRS_PER_ROW,
				TC_WIDEST_INTERMEDIATE, DS41F_EXL3_TC_HIDDEN) :
			0u;
	const uint64_t prefill_bytes =
		prefill_rows > EXL3_TC_MOST_ROWS ?
			exl3_tcp_workspace_bytes(prefill_rows,
						 TC_WIDEST_INTERMEDIATE,
						 DS41F_EXL3_TC_HIDDEN,
						 DS41F_EXL3_TC_PAIRS_PER_ROW,
						 DS41F_EXL3_TCP_ROUTE_EXPERTS) :
			0u;
	const struct linear_range core = attention_core_arrays(stage, card);
	const bool over_core = prefill_bytes != 0 &&
			       prefill_bytes <= core.byte_count &&
			       tail_bytes <= core.byte_count;
	if (prefill_rows > EXL3_TC_MOST_ROWS) {
		const uint64_t behind =
			tail_bytes > bytes ?
				tail_bytes - bytes :
				0u; /* the tail call's past the first */
		const uint64_t span = prefill_bytes > behind ? prefill_bytes :
							       behind;
		stage->exl3_tcp_workspace =
			over_core ?
				(struct linear_range){ core.byte_offset,
						       prefill_bytes } :
				(struct linear_range){ ds41f_take(&next, span),
						       span };
		/* diagnostics: every layer's prefill-call sums (exl3_tcp_stats_prepare), for ds41f_state_dump; with
		 * DIAG_MOE_ROWS, its layers' rows */
		if (getenv("DIAG_MOE_STATS") != NULL)
			card->moe_stats_offset = ds41f_take(
				&next, DS41F_LAYERS *
					       exl3_tcp_stats_words(
						       DS41F_EXPERTS,
						       DS41F_EXL3_TC_HIDDEN) *
					       sizeof(float));
		card->moe_rows_layers =
			card->moe_stats_offset != 0 ?
				moe_rows_layers(stage->description.card) :
				0;
		const uint32_t rows_layers =
			(uint32_t)__builtin_popcountll(card->moe_rows_layers);
		card->moe_rows_slots =
			rows_layers != 0 ? moe_rows_capacity() / rows_layers :
					   0;
		card->moe_rows_stride =
			EXL3_TCP_ROWS_HEADER_BYTES +
			(uint64_t)card->moe_rows_slots *
				exl3_tcp_row_bytes(DS41F_EXL3_TC_HIDDEN,
						   DS41F_EXL3_TC_PAIRS_PER_ROW);
		if (rows_layers != 0)
			card->moe_rows_offset = ds41f_take(
				&next, rows_layers * card->moe_rows_stride);
	}
#ifdef DIAG_FULL_STEP_ROWS
	else
		tp2_stage_full_step_rows(card, stage->description.card, &next);
#endif
	stage->exl3_tail_workspace =
		!overlay ? stage->exl3_tc_workspace :
			   (struct linear_range){
				   over_core ?
					   core.byte_offset :
					   stage->exl3_tc_workspace.byte_offset,
				   tail_bytes
			   };
	/* a grouped layer's expert groups (moe_groups.h): their job tables for the largest TC call, picks and the
	 * second group's row sums for the largest TCP call (a mixed-width layer's TC call's groups share its
	 * workspace); a layer parted by slice width (exl3_tc_slices_part) also the
	 * second group's sums of the largest TC call */
	const struct ds41f_tp2_stage_description *const description =
		&stage->description;
	const struct ds41f_plan *const model = stage->model;
	bool mixed = false, width_groups = false;
	for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++) {
		mixed = mixed || ds41f_exl3_layer_mixed(model, layer);
		width_groups =
			width_groups ||
			exl3_tc_slices_part(
				model->exl3_codebook[layer],
				model->exl3_order[layer],
				ds41f_exl3_tc_layer_rotation(
					description->exl3_expert_rotation,
					description->rank,
					description->rank_count, layer,
					ds41f_exl3_pair_bits(
						model, layer, 0,
						DS41F_TENSOR_GATE)));
	}
	const uint64_t tc_rows = overlay && tail_rows > rows ? tail_rows : rows,
		       tcp_rows = prefill_rows > EXL3_TC_MOST_ROWS ?
					  prefill_rows :
					  0u;
	const uint64_t sums_rows =
		width_groups && tc_rows > tcp_rows ? tc_rows : tcp_rows;
	mixed = mixed || width_groups;
	const uint64_t job_bytes =
		mixed ? linear_jobs_byte_count(tc_rows *
					       MOE_DISPATCH_MOST_PICKS) :
			0u;
	const uint64_t pick_bytes =
		mixed ? tcp_rows * MOE_DISPATCH_MOST_PICKS * ROUTER_PICK_BYTES :
			0u;
	for (uint32_t group = 0; group < MOE_GROUPS; group++) {
		stage->exl3_group_jobs[group] = (struct linear_range){
			job_bytes != 0 ? ds41f_take(&next, job_bytes) : 0u,
			job_bytes
		};
		stage->exl3_group_picks[group] = (struct linear_range){
			pick_bytes != 0 ? ds41f_take(&next, pick_bytes) : 0u,
			pick_bytes
		};
	}
	const uint64_t sums_bytes =
		mixed ? sums_rows * DS41F_HIDDEN * sizeof(float) : 0u;
	stage->exl3_group_sums = (struct linear_range){
		sums_bytes != 0 ? ds41f_take(&next, sums_bytes) : 0u, sums_bytes
	};
	if (overlay && !over_core &&
	    (stage->exl3_tcp_workspace.byte_offset !=
		     stage->exl3_tc_workspace.byte_offset + bytes ||
	     stage->exl3_tail_workspace.byte_offset + tail_bytes >
		     stage->exl3_tcp_workspace.byte_offset +
			     stage->exl3_tcp_workspace.byte_count))
		return STATUS_INVALID_ARGUMENT; /* the two must lie together */
	return stage_areas_end(stage, next, false);
}

/* trunk_mma, a stage of more than 8 rows: the _64 form's float32 partials (ds41f_tp_stage.h). */
MUST_CHECK static result_status
tp2_stage_trunk_mma_partials(struct ds41f_tp2_stage_plan *stage)
{
	struct ds41f_card *const card =
		&stage->model->cards[stage->description.card];
	uint64_t next = card->arena_byte_count;
	const uint64_t bytes =
		(uint64_t)PROGRAM_BATCH_MOST_ROWS *
			DS41F_TRUNK_MMA_THIN_PARTIAL_VALUES * sizeof(float) +
		(uint64_t)DS41F_TRUNK_MMA_COUNTERS *
			sizeof(uint32_t); /* the fused form's counters at the end */
	stage->trunk_mma_partials =
		(struct linear_range){ ds41f_take(&next, bytes), bytes };
	const uint64_t capacity = stage->description.limits.row_capacity;
	const uint64_t tail_rows = capacity < stage->description.tail_rows ?
					   capacity :
					   stage->description.tail_rows;
	if (stage->description.tail_sets && tail_rows > STEP_WIDE_LEAST_ROWS) {
		const uint64_t set_bytes = tail_rows *
					   DS41F_TRUNK_MMA_PARTIAL_VALUES *
					   sizeof(float);
		stage->trunk_mma_set_partials =
			(struct linear_range){ ds41f_take(&next, set_bytes),
					       set_bytes };
	}
	return stage_areas_end(stage, next, false);
}

/* batch: one result area a slab of a BATCH program (model_program.h) on a card that samples, behind everything else. */
MUST_CHECK static result_status
tp2_stage_batch_results(struct ds41f_tp2_stage_plan *stage)
{
	struct ds41f_card *const card =
		&stage->model->cards[stage->description.card];
	uint64_t next = card->arena_byte_count;
	const uint64_t bytes = (uint64_t)PROGRAM_BATCH_MOST_ROWS /
			       LINEAR_MAXIMUM_ROWS *
			       PROGRAM_BATCH_SLAB_RESULT_BYTES;
	stage->batch_results =
		(struct linear_range){ ds41f_take(&next, bytes), bytes };
	/* the round table right behind the slab results: the step driver downloads both as one result span */
	const uint32_t positions = stage->description.limits.draft_positions;
	/* draft_layers, or draft_shards with batch_draft_rows: every rank its own round table (its verifies write one)
	 * and batched draft area (draft_shards' other ranks: no draft positions of their own, ds41f_tp_model.c) */
	const bool rounds_here = ((stage->description.include_head_and_draft ||
				   stage->description.draft_layers) &&
				  positions != 0) ||
				 (stage->description.draft_shards &&
				  stage->description.batch_draft_rows);
	const uint64_t sessions = stage->description.limits.session_capacity;
	/* a draft area for each session of a step but the first */
	const uint64_t drafting = sessions < STEP_BATCH_MAXIMUM_SESSIONS ?
					  sessions :
					  STEP_BATCH_MAXIMUM_SESSIONS;
	if (rounds_here)
		stage->batch_rounds = (struct linear_range){
			ds41f_take(&next, sessions * STEP_ROUND_BYTES),
			sessions * STEP_ROUND_BYTES
		};
	if (stage->description.batch_wide_head) {
		const uint64_t outputs =
			stage->description.head_shards ?
				DS41F_VOCABULARY_VALUE / TP_GROUP_MOST_RANKS :
				DS41F_VOCABULARY_VALUE;
		const uint64_t logits =
			(uint64_t)ds41f_tp2_batch_rows(&stage->description) *
			outputs * sizeof(float);
		stage->batch_logits =
			(struct linear_range){ ds41f_take(&next, logits),
					       logits };
	}
	if (rounds_here) {
		const uint64_t drafts =
			stage->description.batch_draft_rows ?
				0u :
				(drafting - 1u) *
					ds41f_batch_draft_offset(
						DS41F_BATCH_DRAFT_PARTS,
						positions);
		stage->batch_drafts =
			(struct linear_range){ ds41f_take(&next, drafts),
					       drafts };
		if (stage->description.batch_draft_rows) {
			const uint64_t rows = ds41f_batch_rows_offset(
				&stage->description, DS41F_BATCH_ROWS_PARTS);
			stage->batch_rows =
				(struct linear_range){ ds41f_take(&next, rows),
						       rows };
		}
	}
	return stage_areas_end(stage, next, true);
}

/* Every area behind a stage's card layout, in the arena's order. */
MUST_CHECK static result_status
tp2_stage_areas(struct ds41f_tp2_stage_plan *stage)
{
	const struct ds41f_tp2_stage_description *const description =
		&stage->description;
	struct ds41f_card *const card = &stage->model->cards[description->card];
	result_status status = STATUS_OK;
	if (description->embedding_in_host &&
	    !description->lane) { /* a lane reads the same word */
		uint64_t next = card->arena_byte_count;
		stage->model->globals[DS41F_TENSOR_EMBEDDING] =
			(struct ds41f_tensor){
				.card = description->card,
				.stored = { ds41f_take(
						    &next,
						    BACKEND_ADDRESS_WORD_BYTES),
					    BACKEND_ADDRESS_WORD_BYTES }
			};
		status = stage_areas_end(stage, next, false);
	}
	if (status == STATUS_OK)
		status = tp2_stage_channels(stage);
	if (status == STATUS_OK && description->head_shards)
		status = tp2_stage_sampler_areas(stage);
	if (status == STATUS_OK && description->batch &&
	    (description->head_shards || description->include_head_and_draft))
		status = tp2_stage_batch_results(stage);
	if (status == STATUS_OK && description->exl3_tc_moe &&
	    description->exl3_all_targets)
		status = tp2_stage_exl3_tc_workspace(stage);
	if (status == STATUS_OK && description->trunk_mma &&
	    description->limits.row_capacity > LINEAR_MAXIMUM_ROWS)
		status = tp2_stage_trunk_mma_partials(stage);
	if (status == STATUS_OK && description->router_mma &&
	    (description->batch ||
	     (description->router_mma_wide &&
	      description->limits.row_capacity > PROGRAM_BATCH_MOST_ROWS))) {
		/* router_mma: [splits][64 rows (router_mma_wide: a wide launch's 1,024)][the larger router's 384
		 * outputs] float32 */
		uint64_t router_next = card->arena_byte_count;
		const uint64_t rows =
			description->router_mma_wide &&
					description->limits.row_capacity >
						PROGRAM_BATCH_MOST_ROWS ?
				LINEAR_WIDE_MOST_ROWS :
				PROGRAM_BATCH_MOST_ROWS;
		const uint64_t bytes = (uint64_t)DS41F_ROUTER_MMA_SPLITS *
				       rows * DS41F_EXPERTS * sizeof(float);
		stage->router_partials =
			(struct linear_range){ ds41f_take(&router_next, bytes),
					       bytes };
		status = stage_areas_end(stage, router_next, false);
	}
	if (status == STATUS_OK && description->head_shards)
		status = tp2_stage_sampler_entry(stage);
	return status == STATUS_OK && description->images ?
		       ds41f_tp_vision_areas(stage) :
		       status;
}

result_status ds41f_tp2_stage_plan_create(
	const struct pack_record *pack,
	const struct ds41f_tp2_stage_description *description,
	struct ds41f_tp2_stage_plan **plan_out)
{
	if (pack == NULL || description == NULL || plan_out == NULL ||
	    description->card >= BACKEND_MAXIMUM_CARDS ||
	    (description->original_batch &&
	     !ds41f_original_batch_stage_is_valid(description)) ||
	    description->wire_format > ORDERED_PUSH_BF16 ||
	    (description->rank_count != 1u &&
	     description->rank_count != DS41F_TP2_RANKS &&
	     description->rank_count != DS41F_TP4_RANKS) ||
	    description->rank >= description->rank_count ||
	    description->first_target_layer >= DS41F_LAYERS ||
	    (description->original_wide_experts &&
	     (!description->exact_output_shards ||
	      description->original_code_wire ||
	      description->wire_format != 0 ||
	      description->rank_count != DS41F_TP4_RANKS ||
	      description->first_target_layer != 0 ||
	      description->target_layer_count !=
		      DS41F_TP4_ATTENTION_PREFIX_END ||
	      description->include_head_and_draft ||
	      description->exl3_all_targets || description->exl3_wide_entry ||
	      description->exl3_tc_moe || description->batch ||
	      description->split_overlap != 0 ||
	      description->full_split_overlap != 0 ||
	      description->limits.row_capacity < STEP_WIDE_LEAST_ROWS ||
	      description->limits.linear_profile != LINEAR_PROFILE_PRECISION ||
	      description->limits.linear_order != LINEAR_ORDER_REFERENCE ||
	      description->limits.cmp_order != CMP_ORDER_REFERENCE)) ||
	    (description->attention_owner &&
	     (!description->exact_output_shards ||
	      description->rank_count != DS41F_TP4_RANKS ||
	      description->wire_format != 0 ||
	      description->first_target_layer != 0 ||
	      description->target_layer_count !=
		      DS41F_TP4_ATTENTION_PREFIX_END ||
	      description->include_head_and_draft)) ||
	    description->target_layer_count == 0 ||
	    description->target_layer_count >
		    DS41F_LAYERS - description->first_target_layer ||
	    (description->include_embedding &&
	     (description->first_target_layer != 0 ||
	      (description->rank != 0 &&
	       description->rank_count != DS41F_TP4_RANKS))) ||
	    (description->exl3_all_targets &&
	     (description->rank_count != DS41F_TP4_RANKS ||
	      description->card != description->rank ||
	      description->first_target_layer != 0 ||
	      description->target_layer_count != DS41F_LAYERS ||
	      description->original_code_wire ||
	      description->wire_format != (description->exact_output_shards ?
						   0u :
						   ORDERED_PUSH_BF16) ||
	      description->attention_owner ||
	      (!description->exact_output_shards &&
	       description->exl3_product_order != EXL3_REFERENCE_ORDER) ||
	      (description->include_head_and_draft &&
	       description->rank != 0))) ||
	    (description->exl3_product_order != EXL3_REFERENCE_ORDER &&
	     (!description->exl3_all_targets ||
	      description->exl3_product_order != EXL3_EIGHT_PART_ORDER)) ||
	    (description->head_shards && !description->exl3_all_targets) ||
	    (description->exact_dense && (!description->exl3_all_targets ||
					  !description->exact_output_shards)) ||
	    (description->draft_shards && !description->head_shards) ||
	    (description->draft_layers &&
	     (!description->draft_shards || !description->exl3_all_targets ||
	      description->exact_output_shards ||
	      !description->include_embedding ||
	      description->limits.draft_positions == 0 ||
	      description->rank_count != DS41F_TP4_RANKS ||
	      (description->batch && (!description->batch_draft_rows ||
				      !description->batch_wide_head)))) ||
	    (description->batch && !description->exl3_all_targets &&
	     !description->original_batch) ||
	    ((description->batch_wide_head ||
	      description->batch_context_slabs) &&
	     !description->batch) ||
	    (description->images &&
	     (!description->exl3_all_targets ||
	      !description->include_embedding || description->batch ||
	      description->exact_output_shards)) ||
	    (description->image_encoder && !description->images) ||
	    (description->embedding_in_host &&
	     (!description->include_embedding ||
	      !description->exl3_all_targets)) ||
	    (description->engram_split && (!description->exl3_all_targets ||
					   description->exact_output_shards)) ||
	    (description->index_key_shares &&
	     (!description->exl3_all_targets ||
	      description->exact_output_shards || description->lane ||
	      description->rank_count != DS41F_KEY_SHARES ||
	      description->limits.row_capacity < LINEAR_MAXIMUM_ROWS ||
	      DS41F_OFFICIAL_REFERENCE(description->limits) != 0)) ||
	    (description->batch_draft_rows &&
	     (!description->batch ||
	      (description->draft_shards && !description->batch_wide_head))) ||
	    (description->head_stream && !description->exl3_all_targets) ||
	    (description->include_head_and_draft &&
	     ((description->rank_count != 1u &&
	       !description->exl3_all_targets) ||
	      description->limits.draft_positions == 0 ||
	      description->first_target_layer > DS41F_DRAFT_FIRST_TAP_LAYER ||
	      description->target_layer_count !=
		      DS41F_LAYERS - description->first_target_layer)))
		return STATUS_INVALID_ARGUMENT;
	result_status status = ds41f_model_check(pack);
	status = status == STATUS_OK ?
			 ds41f_limits_check(&description->limits) :
			 status;
	if (status == STATUS_OK && ds41f_attention_pool_fp4 != 0 &&
	    !description->exl3_all_targets) {
		LOG_ERROR(
			"%s: --attention_pool_fp4=1 on a TP split whose experts are not a map's, which keeps FP16 "
			"pool entries",
			"the TP2 stage plan");
		status = STATUS_UNSUPPORTED;
	}
	if (status == STATUS_OK && ds41f_index_keys_fp4 != 0 &&
	    !description->exl3_all_targets) {
		LOG_ERROR(
			"%s: --index_keys_fp4=1 on a TP split whose experts are not a map's, which keeps FP16 "
			"index keys",
			"the TP2 stage plan");
		status = STATUS_UNSUPPORTED;
	}
	if (status != STATUS_OK)
		return status;
	struct ds41f_tp2_stage_plan *const stage =
		FAULT_POINT(model_v41_tp2_stage_memory) ?
			NULL :
			calloc(1, sizeof(*stage));
	if (stage == NULL)
		return STATUS_OUT_OF_MEMORY;
	stage->description = *description;
	stage->vision_excluded = !description->images;
	stage->external_draft_embedding = description->include_head_and_draft &&
					  !description->include_embedding;
	const uint64_t targets =
		(DS41F_BIT(description->target_layer_count) - 1u)
		<< description->first_target_layer;
	const uint64_t walked = targets |
				(description->include_head_and_draft ||
						 description->draft_layers ?
					 DS41F_DRAFT_LAYERS :
					 0);
	uint64_t attention_layers = walked;
	if (description->attention_owner) {
		attention_layers = 0;
		for (uint32_t layer = 0; layer < DS41F_TP4_ATTENTION_PREFIX_END;
		     layer++)
			attention_layers |= ds41f_tp4_attention_owner(layer) ==
							    description->rank ?
						    DS41F_BIT(layer) :
						    0;
	}
	const uint32_t capacity = tp2_stage_jobs(walked, description);
	struct tp2_stage_pending *const pending =
		FAULT_POINT(model_v41_tp2_stage_pending_memory) ?
			NULL :
			calloc(capacity, sizeof(*pending));
	stage->jobs = FAULT_POINT(model_v41_tp2_stage_jobs_memory) ?
			      NULL :
			      calloc(capacity, sizeof(*stage->jobs));
	stage->model = FAULT_POINT(model_v41_tp2_stage_model_memory) ?
			       NULL :
			       calloc(1, sizeof(*stage->model));
	if (pending == NULL || stage->jobs == NULL || stage->model == NULL)
		status = STATUS_OUT_OF_MEMORY;
	struct ds41f_plan *const model = stage->model;
	if (status == STATUS_OK) {
		model->limits = description->limits;
		model->pool_records = ds41f_attention_pool_fp4 != 0 ? 1u : 0u;
		model->key_records = ds41f_index_keys_fp4 != 0 ? 1u : 0u;
		model->core_softmax_once = ds41f_core_softmax_once != 0;
		model->chunk_products =
			(ds41f_tp_chunk_kernels & DS41F_TP_CHUNK_PRODUCTS) != 0;
		model->slice_kernels =
			(ds41f_tp_chunk_kernels & DS41F_TP_CHUNK_SLICES) != 0;
		model->vector_down = (ds41f_tp_chunk_kernels &
				      DS41F_TP_CHUNK_VECTOR_DOWN) != 0;
		model->chunk_state =
			(ds41f_tp_chunk_kernels & DS41F_TP_CHUNK_STATE) != 0;
		model->core_rank_joined =
			(ds41f_tp_chunk_kernels & DS41F_TP_CHUNK_RANK) != 0 &&
			ds41f_core_row_blocks != 0 && model->core_softmax_once;
		/* the conditions of tp2_stage_exl3_tc_workspace and of the builder's tensor-core calls: a thin step
		 * takes the first workspace, every wider one the second */
		model->exl3_tc_only =
			description->exl3_tc_moe &&
			description->exl3_all_targets &&
			!description->exact_output_shards &&
			ds41f_tp_channel_rows(
				description->limits.row_capacity) <=
				EXL3_TCP_CHUNK_ROWS;
		model->index_scan_segments = ds41f_index_scan_segments;
		model->index_span_kernels = ds41f_index_span_kernels;
		model->expert_tile_rows = ds41f_expert_tile_rows;
		model->prompt_products = ds41f_prompt_products;
		model->prefill_fast_math = ds41f_prefill_fast_math;
		model->fitq2_fast = ds41f_fitq2_fast;
		model->routed_first = ds41f_routed_first;
		model->step_shell_kernels = ds41f_step_shell_kernels;
		ds41f_engram_rows_take(pack, model);
		model->sampler_top_k_single = sampler_lists();
		model->draft_top_p = ds41f_tp_draft_top_p != 0 ? 1u : 0u;
		/* a TP stage's: chunk_core and queries_piece read a chunk */
		model->chunk_attention_arrays = true;
		model->card_count = description->card + 1u;
		model->embedding_card = description->include_embedding ?
						description->card :
						BACKEND_MAXIMUM_CARDS;
		model->result_card = description->include_head_and_draft ?
					     description->card :
					     BACKEND_MAXIMUM_CARDS;
		for (uint32_t tensor = 0; tensor < DS41F_TENSOR_GLOBALS;
		     tensor++)
			model->globals[tensor].card = BACKEND_MAXIMUM_CARDS;
		for (uint32_t tensor = 0; tensor < DS41F_TENSOR_DRAFT_GLOBALS;
		     tensor++)
			model->draft_globals[tensor].card =
				BACKEND_MAXIMUM_CARDS;
		/* the draft's copy of embed.weight only where the result card holds none (the TP2 layouts' PRO): a TP4
		 * result card is rank 0, which embeds, so its draft reads its own embed.weight, the same bytes, 1,262.5
		 * MiB less (13 Dec 2026) */
		model->cards[description->card].key_share =
			description->index_key_shares ? description->rank + 1u :
							0u;
		tp2_stage_holders(model, description->card, targets,
				  description->include_head_and_draft ||
					  description->draft_layers,
				  stage->external_draft_embedding);
		model->cards[description->card].holders |=
			(uint32_t)(tp2_stage_head_rows(description) ?
					   DS41F_BIT(DS41F_HOLDER_RESULT) :
					   0);
	}
	for (uint32_t tensor = 0;
	     status == STATUS_OK && tensor < DS41F_TENSOR_GLOBALS; tensor++) {
		const bool head_rows = tensor != DS41F_TENSOR_EMBEDDING &&
				       tp2_stage_head_rows(description);
		if (tensor == DS41F_TENSOR_EMBEDDING ?
			    !description->include_embedding ||
				    description->embedding_in_host :
			    !description->include_head_and_draft && !head_rows)
			continue;
		/* head_shards: ranks 1-3 their rows of the head; rank 0 too where the draft is cut (draft_shards) */
		const bool head_cut = tensor == DS41F_TENSOR_HEAD &&
				      description->head_shards &&
				      (head_rows || description->draft_shards);
		status = tp2_stage_tensor_add(pack, stage, pending, capacity,
					      ds41f_global_rules[tensor].name,
					      &ds41f_global_rules[tensor],
					      head_cut, false,
					      &model->globals[tensor], 0, NULL,
					      description->rank,
					      description->rank_count);
	}
	for (uint32_t tensor = 0;
	     status == STATUS_OK && description->include_head_and_draft &&
	     tensor < DS41F_TENSOR_DRAFT_GLOBALS;
	     tensor++)
		status = tp2_stage_tensor_add(pack, stage, pending, capacity,
					      ds41f_draft_rules[tensor].name,
					      &ds41f_draft_rules[tensor], false,
					      false,
					      &model->draft_globals[tensor], 0,
					      NULL, description->rank,
					      description->rank_count);
	for (uint32_t tensor = DS41F_TENSOR_DRAFT_MARKOV_EMBEDDING;
	     status == STATUS_OK && tp2_stage_head_rows(description) &&
	     description->draft_shards &&
	     tensor < DS41F_TENSOR_DRAFT_MARKOV_EMBEDDING +
			      TP2_STAGE_MARKOV_TABLES;
	     tensor++)
		status = tp2_stage_tensor_add(pack, stage, pending, capacity,
					      ds41f_draft_rules[tensor].name,
					      &ds41f_draft_rules[tensor], false,
					      false,
					      &model->draft_globals[tensor], 0,
					      NULL, description->rank,
					      description->rank_count);
	/* draft_layers' ranks 1-3: their draft context's main_proj and main_norm, the draft's final norm */
	static const uint32_t rank_draft_globals[TP2_STAGE_RANK_DRAFT_GLOBALS] = {
		DS41F_TENSOR_DRAFT_MAIN_PROJECTION,
		DS41F_TENSOR_DRAFT_MAIN_NORM, DS41F_TENSOR_DRAFT_NORM
	};
	for (uint32_t index = 0;
	     status == STATUS_OK && description->draft_layers &&
	     !description->include_head_and_draft &&
	     index < TP2_STAGE_RANK_DRAFT_GLOBALS;
	     index++)
		status = tp2_stage_tensor_add(
			pack, stage, pending, capacity,
			ds41f_draft_rules[rank_draft_globals[index]].name,
			&ds41f_draft_rules[rank_draft_globals[index]], false,
			false, &model->draft_globals[rank_draft_globals[index]],
			0, NULL, description->rank, description->rank_count);
	uint32_t exl3_layers = 0; /* exl3_all_targets: at least one */
	for (uint32_t layer = 0;
	     status == STATUS_OK && layer < DS41F_WALK_LAYERS; layer++) {
		if ((walked & DS41F_BIT(layer)) == 0)
			continue;
		char prefix[DS41F_LAYER_PREFIX_CAPACITY];
		ds41f_layer_prefix_of(layer, prefix);
		if (layer < DS41F_LAYERS) {
			status = tp2_stage_exl3_discover(pack, layer, model);
			const struct exl3_layer_widths *const held =
				&model->exl3_widths[layer];
			const struct exl3_width_pair *const pairs = held->pairs;
			const struct exl3_codebook_kernels *const kernels =
				exl3_codebook_kernels_of(
					model->exl3_codebook[layer]);
			const bool exl3 = held->pair_count != 0,
				   split = pairs[0].down != pairs[0].gate_up;
			if (exl3)
				model->exl3_order[layer] = exl3_card_order_of(
					model->exl3_codebook[layer],
					description->fitq_k_order ==
						EXL3_TC_LANE_STREAM);
			/* exl3_all_targets: EXL3 layers, and on the BF16 recipe (not the exact one) a hybrid map's
			 * original layers (original_bf16); a split layer (its w2 at another width) on the TC MoE
			 * alone */
			model->original_bf16[layer] =
				!exl3 && description->exl3_all_targets &&
				!description->exact_output_shards;
			exl3_layers += exl3 ? 1u : 0u;
			if (status == STATUS_OK &&
			    (exl3 != description->exl3_all_targets ||
			     (split && (!description->exl3_tc_moe ||
					description->exact_output_shards))) &&
			    !model->original_bf16[layer]) {
				LOG_ERROR(
					"layers.%u.ffn.experts: %s routed experts%s: not served by this GPU split's "
					"recipe (TP4_EXL3's BF16 recipe takes a hybrid map's original layers, the "
					"tensor-core MoE a layer of two widths)",
					layer,
					exl3 ? "EXL3" : "original-format",
					split ? " of two widths" : "");
				status = STATUS_UNSUPPORTED;
			}
			/* --exl3_tc_moe: the tensor-core families decode EXL3_TC_SUPPORTED_BITS_X2 only (no K4), but
			 * one whose jobs name their widths every one it stores */
			const bool in_groups = exl3 && !held->is_width_a_job;
			if (status == STATUS_OK && description->exl3_tc_moe &&
			    in_groups &&
			    (!exl3_tc_width_supported(
				     exl3_bits_x2(pairs[0].gate_up)) ||
			     !exl3_tc_width_supported(
				     exl3_bits_x2(pairs[0].down)))) {
				LOG_ERROR(
					"layers.%u.ffn.experts.0: EXL3 stored widths %" PRIu32
					" and %" PRIu32
					" (down) have no tensor-core MoE entries in this build"
					" (--exl3_tc_moe takes K2, K2.5 and K3)",
					layer, pairs[0].gate_up, pairs[0].down);
				status = STATUS_UNSUPPORTED;
			}
			/* a mixed-width layer (a second width pair): TP4_FITQ's tensor-core MoE alone, a call each
			 * pair's experts (moe_groups.h) */
			if (status == STATUS_OK && in_groups &&
			    held->pair_count > 1u &&
			    (!description->exl3_tc_moe ||
			     description->exact_output_shards ||
			     description->rank_count != DS41F_TP4_RANKS ||
			     (description->exl3_expert_rotation != 0 &&
			      !ds41f_exl3_tc_is_by_layer(
				      description->exl3_expert_rotation)) ||
			     kernels == NULL || !kernels->mixed_layers ||
			     !exl3_tc_width_supported(
				     exl3_bits_x2(pairs[1].gate_up)) ||
			     !exl3_tc_width_supported(
				     exl3_bits_x2(pairs[1].down)))) {
				LOG_ERROR(
					"layers.%u.ffn.experts: two (gate and up, down) width pairs, %" PRIu32
					"/%" PRIu32 " (expert 0's) and %" PRIu32
					"/%" PRIu32
					": a mixed-width layer is served by TP4_FITQ's tensor-core MoE alone",
					layer, pairs[0].gate_up, pairs[0].down,
					pairs[1].gate_up, pairs[1].down);
				status = STATUS_UNSUPPORTED;
			}
			if (status == STATUS_OK && exl3 &&
			    description->exact_output_shards)
				status = exl3_output_shard_prepare(
					DS41F_HIDDEN, DS41F_EXPERT_INNER,
					pairs[0].gate_up,
					description->rank_count,
					description->rank,
					description->exl3_product_order,
					&stage->exl3_shards[layer]);
		}
		for (uint32_t tensor = 0;
		     status == STATUS_OK && tensor < DS41F_TENSOR_LAYER_COUNT;
		     tensor++) {
			const struct ds41f_tensor_rule *const rule =
				tp2_stage_rule(layer, tensor);
			/* engram_split: the key rows of the rank's stream, and the value's */
			const bool engram_value = tensor ==
						  DS41F_TENSOR_ENGRAM_VALUE,
				   engram_part =
					   description->engram_split &&
					   (DS41F_ENGRAM_LAYERS &
					    DS41F_BIT(layer)) != 0 &&
					   (engram_value ||
					    tensor == DS41F_TENSOR_ENGRAM);
			if ((rule->layers & DS41F_BIT(layer)) == 0 &&
			    !engram_part)
				continue;
			char name[DS41F_NAME_CAPACITY];
			const int length = snprintf(name, sizeof(name), "%s%s",
						    prefix, rule->name);
			if (length <= 0 || length >= DS41F_NAME_CAPACITY) {
				status = STATUS_INVALID_ARGUMENT;
				break;
			}
			/* exact_dense: wq_b by heads, wo_a by groups, wo_b by output channels, each output's full-K
		     * chain */
			const bool dense_tensor =
				tensor == DS41F_TENSOR_QUERY_UP ||
				tensor == DS41F_TENSOR_OUTPUT_GROUPS ||
				tensor == DS41F_TENSOR_OUTPUT;
			const bool split_outputs =
				engram_part ?
					true :
				description->exact_output_shards ?
					description->exact_dense &&
						dense_tensor :
					(tensor == DS41F_TENSOR_QUERY_UP ||
					 tensor == DS41F_TENSOR_OUTPUT_GROUPS ||
					 tensor == DS41F_TENSOR_SHARED_GATE ||
					 tensor == DS41F_TENSOR_SHARED_UP);
			const bool split_inputs =
				!description->exact_output_shards &&
				(tensor == DS41F_TENSOR_OUTPUT ||
				 tensor == DS41F_TENSOR_SHARED_DOWN);
			status = tp2_stage_tensor_add(
				pack, stage, pending, capacity, name, rule,
				split_outputs, split_inputs,
				&model->layer_tensors[layer][tensor], layer,
				NULL,
				engram_value ? DS41F_STREAMS :
					       description->rank,
				engram_part ? DS41F_ENGRAM_PARTS :
					      description->rank_count);
		}
		const uint32_t experts = layer >= DS41F_DRAFT_FIRST_LAYER ?
						 DS41F_DRAFT_EXPERTS :
						 DS41F_EXPERTS;
		/* a FITQ layer of one suh: in expert 0's gate matrix alone (ds41f_tp_layer_scales.h) */
		const bool one_suh = description->layer_scales != NULL &&
				     layer < DS41F_LAYERS &&
				     (description->layer_scales->layers &
				      DS41F_BIT(layer)) != 0;
		const bool rotated_layer = ds41f_exl3_tc_layer_rotated(
			description->exl3_expert_rotation,
			description->rank_count, layer,
			ds41f_exl3_pair_bits(model, layer, 0,
					     DS41F_TENSOR_GATE));
		for (uint32_t expert = 0;
		     status == STATUS_OK && expert < experts; expert++) {
			for (uint32_t matrix = 0;
			     status == STATUS_OK &&
			     matrix < DS41F_EXPERT_MATRICES;
			     matrix++) {
				char name[DS41F_NAME_CAPACITY];
				const int length = snprintf(
					name, sizeof(name),
					"%sffn.experts.%u.%s", prefix, expert,
					ds41f_expert_rules[matrix].name);
				if (length <= 0 ||
				    length >= DS41F_NAME_CAPACITY) {
					status = STATUS_INVALID_ARGUMENT;
					break;
				}
				struct ds41f_tensor_rule rule =
					ds41f_expert_rules[matrix];
				if (ds41f_exl3_layer(model, layer)) {
					rule.weight_format = exl3_format_of_rotation(
						model->exl3_codebook[layer],
						matrix == DS41F_TENSOR_DOWN ?
							0u :
							model->exl3_input_rotation
								[layer]);
					rule.bits_per_weight =
						ds41f_exl3_matrix_bits(model,
								       layer,
								       expert,
								       matrix);
				}
				/* exl3_expert_rotation: the chunk of ds41f_exl3_tc_expert_chunk (a rotated layer's per
				 * expert, the alternation's) */
				const uint32_t chunk_rank =
					description->rank_count ==
							DS41F_TP4_RANKS ?
						ds41f_exl3_tc_expert_chunk(
							description
								->exl3_expert_rotation,
							description
								->draft_layers,
							description->rank,
							layer, rotated_layer,
							expert) :
						description->rank;
				status = tp2_stage_tensor_add(
					pack, stage, pending, capacity, name,
					&rule,
					description->exact_output_shards ||
						matrix != DS41F_TENSOR_DOWN,
					!description->exact_output_shards &&
						matrix == DS41F_TENSOR_DOWN,
					NULL, layer,
					&model->expert_tables[layer][expert]
							     [matrix],
					chunk_rank, description->rank_count);
				const bool of_layer =
					one_suh && matrix != DS41F_TENSOR_DOWN;
				if (status == STATUS_OK &&
				    model->exl3_order[layer].suh_last != 0)
					status = ds41f_tp_scales_placed(
						&pending[stage->job_count - 1u]
							 .tensor,
						of_layer ?
							description
								->layer_scales
								->rows[layer] :
							NULL,
						!of_layer ||
							(expert == 0 &&
							 matrix ==
								 DS41F_TENSOR_GATE));
			}
		}
	}
	if (status == STATUS_OK && description->exl3_all_targets &&
	    exl3_layers == 0) {
		LOG_ERROR(
			"TP4_EXL3: the pack holds no EXL3 routed expert (an EXL3 map or a hybrid one is served)");
		status = STATUS_UNSUPPORTED;
	}
	for (uint32_t left = ds41f_tp_vision_jobs(description);
	     status == STATUS_OK && left > 0; left--) {
		if (stage->job_count >= capacity)
			status = STATUS_INVALID_ARGUMENT;
		else
			status = ds41f_tp_vision_job(
				pack, description, left, &model->vision,
				&pending[stage->job_count++].tensor);
	}
	if (status == STATUS_OK && stage->job_count != capacity)
		status = STATUS_INVALID_ARGUMENT;
	uint64_t next = 0;
	if (status == STATUS_OK)
		qsort(pending, stage->job_count, sizeof(*pending),
		      tp2_stage_pending_compare);
	for (uint32_t layer = 0; model != NULL && layer < DS41F_WALK_LAYERS;
	     layer++)
		model->experts[layer].byte_offset = UINT64_MAX;
	for (uint32_t index = 0;
	     status == STATUS_OK && index < stage->job_count; index++) {
		struct tp2_stage_pending *const item = &pending[index];
		item->tensor.job.destination_offset =
			ds41f_take(&next, item->tensor.byte_count);
		stage->jobs[index] = item->tensor.job;
		stage->tensor_payload_byte_count =
			size_add(stage->tensor_payload_byte_count,
				 item->tensor.byte_count);
		if (item->tensor.stored != NULL)
			*item->tensor.stored = (struct linear_range){
				item->tensor.job.destination_offset,
				item->tensor.byte_count
			};
		if (item->tensor.expert_offset != NULL)
			*item->tensor.expert_offset =
				item->tensor.job.destination_offset;
		if (item->tensor.job.shard.description.input_scales ==
			    EXL3_INPUT_SCALES_LAST &&
		    item->tensor.job.shard.description.layer_scales != NULL)
			model->cards[description->card]
				.layer_scales_offset[item->layer] =
				item->tensor.job.destination_offset +
				item->tensor.byte_count -
				(uint64_t)DS41F_HIDDEN * EXL3_HALF_BYTES;
		if (item->is_expert) {
			struct linear_range *const range =
				&model->experts[item->layer];
			range->byte_offset =
				item->tensor.job.destination_offset <
						range->byte_offset ?
					item->tensor.job.destination_offset :
					range->byte_offset;
			const uint64_t end =
				size_add(item->tensor.job.destination_offset,
					 item->tensor.byte_count);
			range->byte_count = end > range->byte_count ?
						    end :
						    range->byte_count;
		}
		if (next == UINT64_MAX ||
		    stage->tensor_payload_byte_count == UINT64_MAX)
			status = STATUS_INVALID_ARGUMENT;
	}
	free(pending);
	for (uint32_t layer = 0; model != NULL && layer < DS41F_WALK_LAYERS;
	     layer++)
		model->experts[layer] =
			model->experts[layer].byte_offset == UINT64_MAX ?
				(struct linear_range){ 0, 0 } :
				(struct linear_range){
					model->experts[layer].byte_offset,
					model->experts[layer].byte_count -
						model->experts[layer].byte_offset
				};
	if (status == STATUS_OK) {
		struct ds41f_card *const card =
			&model->cards[description->card];
		stage->aligned_weight_byte_count = card->state_offset = next;
		model->pairs_narrow = model->exl3_tc_only;
		for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++)
			model->pairs_narrow = model->pairs_narrow &&
					      ds41f_exl3_layer(model, layer);
		model->engram_split = description->engram_split;
		model->heads_narrow = model->pairs_narrow &&
				      description->queries_piece &&
				      !description->launches_untrimmed;
		model->half_scratch = description->limits.row_capacity ==
				      DS41F_TP_LARGE_ROWS;
		model->math_overlay =
			model->half_scratch && description->compact_scratch &&
			description->core_compact_halves &&
			description->split_least_rows <=
				DS41F_FAST_LEAST_ROWS &&
			(model->prefill_fast_math & DS41F_FAST_DENSE) != 0;
		if (model->half_scratch &&
		    (!model->heads_narrow || !is_fitq2_map(model))) {
			ds41f_tp2_stage_plan_destroy(stage);
			return STATUS_INVALID_ARGUMENT;
		}
		status = ds41f_card_lay_out_attention(model, card,
						      attention_layers) ?
				 STATUS_OK :
				 STATUS_INVALID_ARGUMENT;
		if (status == STATUS_OK) {
			stage->base_state_byte_count =
				card->arena_byte_count - card->state_offset;
			stage->draft_embedding_byte_count =
				stage->external_draft_embedding ?
					DS41F_DRAFT_EMBEDDING_BYTES :
					0;
			card->image =
				FAULT_POINT(model_v41_tp2_stage_image_memory) ?
					NULL :
					calloc(1, card->image_byte_count);
			if (card->image == NULL)
				status = STATUS_OUT_OF_MEMORY;
		}
		if (status == STATUS_OK) {
			float words[DS41F_THETAS][DS41F_FREQUENCIES];
			ds41f_frequency_words(words);
			memcpy(card->image +
				       card->array_offset
					       [DS41F_ARRAY_FREQUENCIES] -
				       ds41f_image_offset_of(card),
			       words, sizeof(words));
			for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS;
			     layer++) {
				if ((walked & DS41F_BIT(layer)) != 0)
					ds41f_expert_table_write(
						model, layer,
						card->image +
							card->expert_table_offset
								[layer] -
							ds41f_image_offset_of(
								card));
				if ((targets & DS41F_BIT(layer)) == 0) {
					stage->external_pool_sources |=
						card->pool_offset[layer] !=
								PROGRAM_NOWHERE ?
							DS41F_BIT(layer) :
							0;
					stage->external_key_sources |=
						card->key_tiles_offset[layer] !=
								PROGRAM_NOWHERE ?
							DS41F_BIT(layer) :
							0;
					stage->external_selection_groups |=
						card->selection_offset[layer] !=
								PROGRAM_NOWHERE ?
							DS41F_BIT(layer) :
							0;
				}
			}
			status = tp2_stage_areas(stage);
		}
		if (status == STATUS_OK) {
			struct tp_load_description load = {
				.pack = pack,
				.jobs = stage->jobs,
				.job_count = stage->job_count,
				.card_count = model->card_count,
				.maximum_extent_byte_count =
					TP_LOAD_MAXIMUM_EXTENT_BYTES
			};
			load.card_arena_byte_count[description->card] =
				card->arena_byte_count;
			status = tp_load_prepare(&load, &stage->load);
		}
	}
	if (status == STATUS_OK)
		*plan_out = stage;
	else
		ds41f_tp2_stage_plan_destroy(stage);
	return status;
}

void ds41f_tp2_stage_plan_destroy(struct ds41f_tp2_stage_plan *plan)
{
	if (plan != NULL) {
		ds41f_plan_destroy(plan->model);
		free(plan->jobs);
		free(plan->channels);
	}
	free(plan);
}

result_status
ds41f_tp2_stage_lane_create(const struct ds41f_tp2_stage_plan *stage,
			    struct ds41f_tp2_stage_plan **lane_out)
{
	if (stage == NULL || lane_out == NULL || stage->model->lane_rows == 0)
		return STATUS_INVALID_ARGUMENT;
	struct ds41f_tp2_stage_plan *const lane =
		FAULT_POINT(model_v41_tp2_stage_memory) ?
			NULL :
			calloc(1, sizeof(*lane));
	struct ds41f_plan *const model =
		FAULT_POINT(model_v41_tp2_stage_model_memory) ?
			NULL :
			malloc(sizeof(*model));
	if (lane == NULL || model == NULL) {
		free(lane);
		free(model);
		return STATUS_OUT_OF_MEMORY;
	}
	const uint32_t card = stage->description.card;
	*model = *stage->model;
	model->borrows_images = true;
	lane->model = model;
	lane->description = stage->description;
	lane->description.lane = true;
	lane->description.limits.row_capacity = model->lane_rows;
	lane->external_draft_embedding = stage->external_draft_embedding;
	lane->vision_excluded = stage->vision_excluded;
	(void)memcpy(lane->exl3_shards, stage->exl3_shards,
		     sizeof(lane->exl3_shards));
	result_status status =
		ds41f_lane_card_lay_out(model, &stage->model->cards[card],
					&model->cards[card]) ?
			STATUS_OK :
			STATUS_INVALID_ARGUMENT;
	model->limits.row_capacity = model->lane_rows;
	if (status == STATUS_OK)
		status = tp2_stage_areas(lane);
	if (status == STATUS_OK)
		*lane_out = lane;
	else
		ds41f_tp2_stage_plan_destroy(lane);
	return status;
}

result_status ds41f_tp2_stage_lane_room(struct ds41f_tp2_stage_plan *stage)
{
	if (stage->description.batch || stage->description.attention_owner)
		return STATUS_UNSUPPORTED;
	struct ds41f_card *const card =
		&stage->model->cards[stage->description.card];
	struct ds41f_tp2_stage_plan *lane = NULL;
	card->lane_offset = card->arena_byte_count;
	stage->model->lane_rows = LINEAR_MAXIMUM_ROWS;
	result_status status = ds41f_tp2_stage_lane_create(stage, &lane);
	if (status == STATUS_OK) {
		const struct ds41f_card *const thin =
			&lane->model->cards[stage->description.card];
		card->lane_sampler_counts_offset = thin->sampler_counts_offset;
		status = stage_areas_end(stage, thin->arena_byte_count, false);
		ds41f_tp2_stage_plan_destroy(lane);
	}
	return status;
}
