/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_plan.c: describe, plan create and destroy, the cards' layout.
 */
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/linear/ds41f_linear_records.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "models/deepseek_v41_flash/official/ds41f_official_hc.h"
#include "models/deepseek_v41_flash/official/ds41f_official_reference.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_layer.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_stage.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "engine/library/rings/exact_ring_records.h"
#include "engine/library/exl3/exl3.h"
#include "engine/library/fitq2/fitq2_dense.h"
#include "models/deepseek_v41_flash/engram/ds41f_engram_rows_records.h"
#include "engine/library/fitq2/fitq2_moe_records.h"
#include "engine/library/exl3/exl3_codebooks.h"
#include "engine/formats/weights/exl3_storage.h"
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_geometry.h"
#include "models/deepseek_v41_flash/draft/ds41f_dspark_records.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_draft_share_records.h"
#include "engine/library/sampling/sampler_shard_records.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/checked_size.h"
#include "engine/backend/fill_records.h"
#include "engine/backend/hold_records.h"
#include "engine/library/block_scaled_linear/expert_relaxed.h"
#include "common/hooks.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_scan.h"
#include "engine/formats/digest/pack_digest.h"
#include "engine/library/block_scaled_linear/relaxed_linear.h"
#include "engine/library/prepare_checks.h"

#include "ds41f_packing.h"
#include "ds41f_plan.h"
#include "models/deepseek_v41_flash/tensors/ds41f_tensors.h"
#include "models/deepseek_v41_flash/hyper_connection/ds41f_site_front_records.h"
#include "engine/engram/engram.h"
#include "models/deepseek_v41_flash/vision/ds41f_vision_tower.h"

#define ARRAY(array, row_bytes, fixed_bytes, holder, rows) \
	[DS41F_ARRAY_##array] = { (uint64_t)(row_bytes),   \
				  (uint64_t)(fixed_bytes), holder, rows },
static const struct array_rule {
	uint64_t row_bytes;
	uint64_t fixed_bytes;
	uint32_t holder;
	uint32_t rows; /* enum ds41f_rows */
} array_rules[DS41F_ARRAY_COUNT] = { DS41F_ARRAYS(ARRAY) };
#undef ARRAY
_Static_assert(DS41F_WIDEST_ROW >= DS41F_ENGRAM_WIDTH &&
		       DS41F_WIDEST_ROW >= DS41F_HIDDEN &&
		       DS41F_ENGRAM_WIDTH == DS41F_ENGRAM_ROWS_PER_TOKEN *
						     ENGRAM_VALUE_BYTES_VALUE,
	       "every quantized row of a layer fits the row arrays");

/* The latest layer of mask at or before layer, or DS41F_LAYERS for none. */
uint32_t ds41f_latest_of(uint64_t mask, uint32_t layer)
{
	uint32_t latest = DS41F_LAYERS;
	for (uint32_t earlier = 0; earlier <= layer; earlier++) {
		latest = (mask & DS41F_BIT(earlier)) != 0 ? earlier : latest;
	}
	return latest;
}

MUST_CHECK result_status ds41f_model_check(const struct pack_record *pack)
{
	const char *const name = pack_header_of(pack)->model_name;
	if (strncmp(name, DS41F_MODEL_NAME, sizeof(DS41F_MODEL_NAME)) != 0) {
		LOG_ERROR(
			"the pack names another model than " DS41F_MODEL_NAME);
		return STATUS_UNSUPPORTED;
	}
	return STATUS_OK;
}

MUST_CHECK result_status ds41f_limits_check(const struct program_limits *limits)
{
	const uint32_t context = limits->context_token_limit;
	const uint32_t width = (uint32_t)limits->state_width;
	const uint32_t draft =
		limits->draft_positions; /* the draft block's rows take a slab's arrays */
	const bool valid =
		context != 0 && context <= DS41F_CONTEXT_MOST &&
		context % DS41F_CONTEXT_GRANULE == 0 &&
		limits->row_capacity != 0 &&
		limits->row_capacity <= STEP_WIDE_MOST_ROWS &&
		limits->session_capacity != 0 &&
		(width == STATE_WIDTH_8 || width == STATE_WIDTH_16) &&
		(uint32_t)limits->linear_profile <= LINEAR_PROFILE_SPEED &&
		(uint32_t)limits->linear_order <= LINEAR_ORDER_REFERENCE &&
		(uint32_t)limits->cmp_order <= CMP_ORDER_RELAXED &&
		(DS41F_OFFICIAL_HC_ROWS(*limits) == 0 ||
		 DS41F_OFFICIAL_HC_ROWS(*limits) == 1 ||
		 DS41F_OFFICIAL_HC_ROWS(*limits) ==
			 DS41F_OFFICIAL_HC_ODD_PROMPT_ROWS ||
		 DS41F_OFFICIAL_HC_ROWS(*limits) == DS41F_STREAMS ||
		 DS41F_OFFICIAL_HC_ROWS(*limits) == LINEAR_MAXIMUM_ROWS) &&
		(draft == 0 ||
		 (draft >= DS41F_DRAFT_BLOCK && draft <= STEP_DRAFT_MOST &&
		  draft <= ds41f_slab_rows(limits->row_capacity)));
	if (!valid || width != STATE_WIDTH_16) {
		LOG_ERROR("limits %s: %" PRIu32 " tokens, %" PRIu32
			  " rows, %" PRIu32 " sessions, %" PRIu32
			  " bits, profile %" PRIu32 ", order %" PRIu32
			  ", CMP order %" PRIu32 ", %" PRIu32
			  " draft positions",
			  valid ? "beyond this build" : "the model has none of",
			  context, limits->row_capacity,
			  limits->session_capacity, width,
			  (uint32_t)limits->linear_profile,
			  (uint32_t)limits->linear_order,
			  (uint32_t)limits->cmp_order, draft);
		return valid ? STATUS_UNSUPPORTED : STATUS_INVALID_ARGUMENT;
	}
	if (DS41F_OFFICIAL_REFERENCE(*limits) > 1u ||
	    (DS41F_OFFICIAL_REFERENCE(*limits) != 0 &&
	     (limits->row_capacity != 1u || limits->session_capacity != 1u ||
	      DS41F_OFFICIAL_HC_ROWS(*limits) != 1u || draft != 0 ||
	      limits->context_token_limit >
		      DS41F_OFFICIAL_REFERENCE_CONTEXT_LIMIT)))
		return STATUS_UNSUPPORTED;
	if (DS41F_OFFICIAL_HC_ROWS(*limits) != 0 &&
	    (draft != 0 || limits->row_capacity > LINEAR_MAXIMUM_ROWS ||
	     limits->linear_profile != LINEAR_PROFILE_PRECISION ||
	     limits->linear_order != LINEAR_ORDER_REFERENCE ||
	     limits->cmp_order != CMP_ORDER_REFERENCE))
		return STATUS_UNSUPPORTED;
	return STATUS_OK;
}

/* The tensor of prefix and a rule's name, where the placed layout puts it. */
MUST_CHECK static result_status
tensor_place(const struct pack_record *pack,
	     const struct ds41f_placed_layout *placed, const char *prefix,
	     const struct ds41f_tensor_rule *rule,
	     struct ds41f_tensor *place_out)
{
	char name[DS41F_NAME_CAPACITY];
	const int length =
		snprintf(name, sizeof(name), "%s%s", prefix, rule->name);
	const uint32_t found =
		length > 0 && length < DS41F_NAME_CAPACITY ?
			pack_find_tensor(pack, name, (uint32_t)length) :
			PACK_NOT_FOUND;
	const struct pack_tensor *const tensor =
		found == PACK_NOT_FOUND ? NULL : &pack_tensors_of(pack)[found];
	if (tensor == NULL || !ds41f_tensor_fits(rule, tensor)) {
		LOG_ERROR("the pack holds no tensor %s of type %" PRIu32
			  ", %" PRIu32 " by %" PRIu32 ", format %" PRIu32,
			  name, rule->element_type, rule->dimensions[0],
			  rule->dimensions[1], rule->weight_format);
		return STATUS_CORRUPT_PACK;
	}
	const struct load_layout *const layout = &placed->layout;
	const uint32_t card = layout->card_of_extent[tensor->extent_index];
	struct linear_range stored;
	const uint32_t form = ds41f_placed_range(placed, tensor, &stored);
	if (card != PLACEMENT_IN_HOST_MEMORY &&
	    (card >= layout->card_count ||
	     stored.byte_offset > layout->card_byte_count[card] ||
	     stored.byte_count >
		     layout->card_byte_count[card] - stored.byte_offset)) {
		LOG_ERROR(
			"the layout puts %s beyond the weights of card %" PRIu32,
			name, card);
		return STATUS_INVALID_ARGUMENT;
	}
	*place_out = (struct ds41f_tensor){
		.stored = stored,
		.weight_format = (enum weight_format_code)tensor->weight_format,
		.shape = { rule->dimensions[0],
			   rule->dimensions[1] == 0 ? 1u : rule->dimensions[1],
			   tensor->bits_per_weight, 0 },
		.card = card,
		.scale_form = form
	};
	return STATUS_OK;
}

/* A layer's shared expert is the original's or a FITQ 2.0 folder's, whole: its launches read rows of one kind. */
static bool shared_expert_is_whole(const struct ds41f_tensor *tensors)
{
	const bool is_fitq2 =
		ds41f_fitq2_matrix(&tensors[DS41F_TENSOR_SHARED_GATE]);
	return ds41f_fitq2_matrix(&tensors[DS41F_TENSOR_SHARED_UP]) ==
		       is_fitq2 &&
	       ds41f_fitq2_matrix(&tensors[DS41F_TENSOR_SHARED_DOWN]) ==
		       is_fitq2;
}

/* Where a card's image begins: behind its slots. */
uint64_t ds41f_image_offset_of(const struct ds41f_card *card)
{
	return card->state_offset + card->slots_byte_count;
}

/* --core_row_blocks: the rows of a chunk's span whose scores, queries and index queries fit the routed experts' pair
 * arrays (struct ds41f_card): whole DS41F_SPAN_ROWS, at most DS41F_CORE_SPAN_ROWS; 0: they hold none. */
static uint32_t core_span_rows_of(const struct ds41f_plan *plan)
{
	const uint64_t span_row_bytes =
		array_rules[DS41F_ARRAY_ATTENTION_SCORES].row_bytes +
		array_rules[DS41F_ARRAY_QUERIES].row_bytes +
		array_rules[DS41F_ARRAY_INDEX_QUERIES].row_bytes;
	uint64_t pair_bytes = 0;
	for (uint32_t array = DS41F_ARRAY_PAIR_HIDDEN;
	     array <= DS41F_ARRAY_PAIR_OUTPUT; array++) {
		pair_bytes += plan->limits.row_capacity *
			      array_rules[array].row_bytes;
	}
	const uint64_t rows =
		pair_bytes / span_row_bytes / DS41F_SPAN_ROWS * DS41F_SPAN_ROWS;
	if (!plan->core_row_blocks)
		return 0;
	return rows < DS41F_CORE_SPAN_ROWS ? (uint32_t)rows :
					     DS41F_CORE_SPAN_ROWS;
}

/* The bytes of an array (ds41f_tensors.h) on a card of those holders: its kind of rows, but those sized apart. A chunk
 * of one slab runs no wide select and needs no views: their arrays take none. */
static uint64_t
array_bytes_of(const struct program_limits *limits, bool chunk_attention_arrays,
	       bool span_core, bool core_overlay, bool pairs_narrow,
	       bool heads_narrow, bool embedding_codes, bool engram_split,
	       uint32_t array, uint64_t index_entries, uint64_t span_entries,
	       uint64_t engram_tables, uint32_t holders, bool reads_candidates)
{
	const struct array_rule *const rule = &array_rules[array];
	const uint64_t rows = limits->row_capacity,
		       slab_rows = ds41f_slab_rows(limits->row_capacity);
	const uint64_t slabs = (rows + slab_rows - 1u) / slab_rows,
		       thin_jobs = slab_rows * DS41F_EXPERTS_PER_ROW;
	const uint64_t wide_jobs =
		(uint64_t)ROUTER_WIDE_JOBS(limits->row_capacity);
	const enum ds41f_rows kind = ds41f_array_rows(
		chunk_attention_arrays, span_core, core_overlay, pairs_narrow,
		heads_narrow, (enum ds41f_array)array, (enum ds41f_rows)rule->rows);
	const uint64_t kind_rows =
		kind == DS41F_ROWS_DRAFT ?
			limits->draft_positions :
		kind == DS41F_ROWS_SLAB ?
			slab_rows :
		kind == DS41F_ROWS_SPAN ?
			ds41f_span_rows(limits->row_capacity) :
		kind == DS41F_ROWS_SITE ?
			ds41f_site_rows(limits->row_capacity) :
			rows;
	const uint64_t rowed =
		size_add(rule->fixed_bytes, kind_rows * rule->row_bytes);
	const bool is_wide = slabs > 1u;
	switch (array) {
	case DS41F_ARRAY_COMPRESSOR_KV: /* a 1-to-1 source's product alone: bfloat16 */
		return (holders & DS41F_BIT(DS41F_HOLDER_POOLED)) != 0 ?
			       rowed :
			       rows * DS41F_HEAD_DIMS * DS41F_BF16;
	case DS41F_ARRAY_SESSIONS:
		return size_multiply(limits->session_capacity,
				     STEP_SESSION_BYTES);
	case DS41F_ARRAY_DRAFT_EMBEDDING:
		return embedding_codes ? DS41F_DRAFT_EMBEDDING_CODES_BYTES :
					 rowed;
	case DS41F_ARRAY_INDEX_SCORES:
		/* Candidate readers scan a fixed score extent even when their source keys have a shorter context. */
		if ((DS41F_OFFICIAL_REFERENCE(*limits) != 0 ||
		     reads_candidates) &&
		    index_entries < DS41F_CONTEXT_WITHOUT_CANDIDATES)
			index_entries = DS41F_CONTEXT_WITHOUT_CANDIDATES;
		/* Each prepared index description names its score payload. Split selection uses the annex immediately
         * after that payload; smaller layers may reuse the unused tail of this largest score allocation. Slabs,
         * layers and ordinary/candidate stages run serially on a card, so one annex suffices. span_core: at
         * least a span's rows of the card's pooled index layers (span_entries; 0: it has none). */
		{
			const uint64_t slab_bytes =
				slab_rows *
				ds41f_index_score_row_bytes(index_entries);
			const uint64_t span_bytes =
				span_core && is_wide && span_entries != 0 ?
					ds41f_span_rows(limits->row_capacity) *
						ds41f_index_score_row_bytes(
							span_entries) :
					0;
			return span_bytes > slab_bytes ? span_bytes :
							 slab_bytes;
		}
	case DS41F_ARRAY_ENGRAM_PROJECTION:
		return engram_split ?
			       ds41f_engram_area_offset(limits->row_capacity,
							DS41F_ENGRAM_AREAS) :
			       rowed;
	case DS41F_ARRAY_ENGRAM_ROWS:
		/* the original's rows, the longest of any code */
		return engram_tables * rows * DS41F_ENGRAM_ROWS_PER_TOKEN *
		       ENGRAM_ROW_BYTES;
	case DS41F_ARRAY_JOBS:
		return (wide_jobs > thin_jobs ? wide_jobs : thin_jobs) *
		       EXPERT_JOB_BYTES;
	case DS41F_ARRAY_ROUTER_COUNTS:
		return is_wide ? (rows + ROUTER_SORT_ROWS - 1u) /
					 ROUTER_SORT_ROWS * DS41F_EXPERTS *
					 sizeof(uint32_t) :
				 0;
	case DS41F_ARRAY_ROUTER_TILES:
		return is_wide ? ROUTER_WIDE_TILES(rows) *
					 sizeof(struct wide_expert_tile) :
				 0;
	case DS41F_ARRAY_VIEWS: /* the slabs' views, then split_overlap's two halves' (ds41f_tp_stage.h) */
		return is_wide ? slabs * (STEP_BLOCK_BYTES_VALUE +
					  slab_rows * STEP_ROW_BYTES_VALUE) +
					 (uint64_t)(DS41F_HALF_VIEWS *
						    STEP_BLOCK_BYTES_VALUE) +
					 rows * STEP_ROW_BYTES_VALUE :
				 0;
	case DS41F_ARRAY_ROUTER_PICKS:
	case DS41F_ARRAY_ROUTER_PAIRS:
	case DS41F_ARRAY_ROUTER_RUNS:
		return is_wide ? rowed : 0;
	default:
		return rowed;
	}
}

uint64_t ds41f_fitq2_workspace_bytes(uint64_t rows, uint64_t inner)
{
	const struct fitq2_moe_sizes sizes = { .rows = rows,
					       .routes_per_row =
						       DS41F_EXPERTS_PER_ROW,
					       .hidden = DS41F_HIDDEN,
					       .intermediate = inner };
	return fitq2_moe_workspace_bytes(&sizes);
}

struct linear_range ds41f_fitq2_scratch_take(uint64_t *next)
{
	const uint64_t bytes = (uint64_t)FITQ2_MOE_SCRATCH_PLACES *
			       DS41F_HIDDEN * sizeof(int64_t);
	return (struct linear_range){ ds41f_take(next, bytes), bytes };
}

struct linear_range ds41f_fitq2_counters_take(uint64_t *next)
{
	const uint64_t bytes =
		fitq2_dense_pair_counter_byte_count(DS41F_EXPERT_INNER);
	return (struct linear_range){ ds41f_take(next, bytes), bytes };
}

/* A pipeline card with FITQ2 layers: their workspace (struct ds41f_card) begins with the pair arrays, which end at
 * *next, and moves *next on where they are smaller */
static void fitq2_workspace_take(const struct ds41f_plan *plan,
				 struct ds41f_card *card, uint64_t *next)
{
	bool has_fitq2 = false;
	for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++)
		has_fitq2 = has_fitq2 || ((ds41f_walk_layers(card) &
					   DS41F_BIT(layer)) != 0 &&
					  ds41f_fitq2_layer(plan, layer));
	card->fitq2_workspace = (struct linear_range){ 0 };
	if (!has_fitq2 || DS41F_PP_EXL3_TC(plan->limits) == 0)
		return;
	const uint64_t bytes = ds41f_fitq2_workspace_bytes(
		plan->limits.row_capacity, DS41F_EXPERT_INNER);
	uint64_t end = card->array_offset[DS41F_ARRAY_PAIR_HIDDEN];
	card->fitq2_workspace =
		(struct linear_range){ ds41f_take(&end, bytes), bytes };
	*next = end > *next ? end : *next;
}
_Static_assert(DS41F_ARRAY_ROW_SUMS == DS41F_ARRAY_PAIR_OUTPUT + 1,
	       "the row sums follow the pair arrays");

/* A TP plan's draft context (ds41f_program_head.c: a chunk's rows, between the last layer and the draft's own) keeps
 * its products' arrays in the attention core's scratch, which no launch reads across it: a chunk's rows both. */
#define DRAFT_CONTEXT_ARRAYS 5u
#define DRAFT_CONTEXT_ROW_BYTES                           \
	(DS41F_DRAFT_FEATURES +                           \
	 DS41F_DRAFT_FEATURES / LINEAR_VALUES_PER_BLOCK + \
	 DS41F_DRAFT_FEATURES * DS41F_BF16 + 2u * DS41F_HIDDEN_ROW_BYTES)
_Static_assert(
	DS41F_ARRAY_DRAFT_MAIN_X - DS41F_ARRAY_DRAFT_TAP_CODES + 1 ==
			DRAFT_CONTEXT_ARRAYS &&
		DRAFT_CONTEXT_ROW_BYTES + DRAFT_CONTEXT_ARRAYS *
						  DS41F_ARRAY_ALIGNMENT_BYTES <=
			DS41F_HEADS_VALUE * (DS41F_WINDOW + DS41F_SELECTED) *
				DS41F_F32,
	"the draft context's arrays follow each other and fit a row of the core's scratch");
static bool in_core_scratch(const struct ds41f_plan *plan,
			    const struct ds41f_card *card, uint32_t array)
{
	return plan->chunk_attention_arrays &&
	       (card->holders & DS41F_BIT(DS41F_HOLDER_LAYER)) != 0 &&
	       array >= DS41F_ARRAY_DRAFT_TAP_CODES &&
	       array <= DS41F_ARRAY_DRAFT_MAIN_X;
}

/* The place of pair_draft_offset on the draft's card. The drafts run side by side with the draft's coded head and
 * the original's matrices alone: a folder's or an EXL3 map's products of a step share one workspace a card. The
 * second one's working rows lie in the sampler's weights of a whole step (pair_rows_select): a plan of fewer rows
 * (--wide_rows=0 with a short --rows) has no such place, and the drafts run one behind the other. */
static uint64_t pair_draft_take(const struct ds41f_plan *plan,
				const struct ds41f_card *card, uint64_t *next)
{
	bool has_place = plan->limits.row_capacity >= LINEAR_MAXIMUM_ROWS &&
			 plan->round_slots != 0 && plan->draft_codes != 0 &&
			 (card->holders & DS41F_BIT(DS41F_HOLDER_DRAFT)) != 0;
	for (uint32_t layer = DS41F_DRAFT_FIRST_LAYER;
	     layer < DS41F_WALK_LAYERS; layer++)
		has_place =
			has_place && !ds41f_exl3_layer(plan, layer) &&
			!ds41f_fitq2_dense_layer(plan->layer_tensors[layer]);
	return ds41f_take(
		next, has_place ?
			      ds41f_pair_offset(plan->pair_max_users,
						plan->limits.draft_positions) :
			      0);
}

/* Lays out a card's state from state_offset on (ds41f_plan.h); false when it does not fit 64 bits. A draft stage reads
 * no pool, selection or keys and has no n-gram table: it takes its table, ring and prompt-checkpoint window. */
bool ds41f_card_lay_out_attention(struct ds41f_plan *plan,
				  struct ds41f_card *card,
				  uint64_t attention_layers)
{
	const uint64_t rows = plan->limits.row_capacity;
	const uint64_t sessions = plan->limits.session_capacity;
	const uint64_t walked = ds41f_walk_layers(card);
	card->core_span_rows = card->layers != 0 ? core_span_rows_of(plan) : 0;
	card->slots_byte_count =
		size_multiply(card->slot_count, plan->slot_byte_count);
	uint64_t next = size_add(card->state_offset, card->slots_byte_count);
	uint64_t scratch = PROGRAM_NOWHERE; /* in_core_scratch's next */
	uint64_t sources_read = 0, sources_scored = 0, groups_read = 0,
		 index_entries = 0, span_entries = 0, engram_tables = 0;
	for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++) {
		const uint64_t on_card = card->layers & DS41F_BIT(layer);
		const uint64_t attention_on_card = attention_layers & on_card;
		const uint32_t source =
			ds41f_latest_of(DS41F_SOURCE_LAYERS, layer);
		const uint32_t group =
			ds41f_latest_of(DS41F_INDEX_LAYERS, layer);
		sources_read |= attention_on_card != 0 &&
						source != DS41F_LAYERS ?
					DS41F_BIT(source) :
					0;
		groups_read |= attention_on_card != 0 && group != DS41F_LAYERS ?
				       DS41F_BIT(group) :
				       0;
		if ((on_card & DS41F_INDEX_LAYERS) != 0 &&
		    source < DS41F_LAYERS) {
			sources_scored |=
				attention_on_card != 0 ? DS41F_BIT(source) : 0;
			const uint64_t entries =
				plan->key_session_bytes[source] /
				DS41F_KEY_ENTRY_BYTES(plan->key_records);
			index_entries = entries > index_entries ? entries :
								  index_entries;
			span_entries = (DS41F_POOLED_LAYERS >> source & 1u) !=
						       0 ?
					       entries :
					       span_entries;
		}
		engram_tables += (on_card & DS41F_ENGRAM_LAYERS) != 0 ? 1u : 0u;
		card->expert_table_offset[layer] =
			ds41f_take(&next, (walked & DS41F_BIT(layer)) != 0 ?
						  DS41F_EXPERT_OFFSETS_BYTES :
						  0);
	}
	for (uint32_t array = 0; array < DS41F_ARRAY_COUNT; array++) {
		const uint64_t bytes =
			array == DS41F_ARRAY_RESULT &&
					plan->pair_target_rows >
						LINEAR_MAXIMUM_ROWS &&
					(card->holders &
					 DS41F_BIT(DS41F_HOLDER_RESULT)) != 0 ?
				(uint64_t)(plan->pair_target_rows /
					   LINEAR_MAXIMUM_ROWS) *
					PROGRAM_BATCH_SLAB_RESULT_BYTES :
			array == DS41F_ARRAY_ROUND && plan->round_slots != 0 ?
				(uint64_t)plan->round_slots * STEP_ROUND_BYTES :
				array_bytes_of(&plan->limits,
					       plan->chunk_attention_arrays,
					       plan->span_core,
					       card->core_span_rows != 0,
					       plan->pairs_narrow,
					       plan->heads_narrow,
					       plan->embedding_codes != 0,
					       plan->engram_split, array,
					       index_entries, span_entries,
					       engram_tables, card->holders,
					       (card->layers &
						DS41F_CANDIDATE_READERS) != 0);
		const bool holds = (card->holders &
				    DS41F_BIT(array_rules[array].holder)) != 0;
		card->array_offset[array] = ds41f_take(
			in_core_scratch(plan, card, array) ? &scratch : &next,
			!holds ? 0 :
			plan->half_scratch && array == DS41F_ARRAY_VIEWS ?
				 bytes +
					 (uint64_t)DS41F_HALF_VIEWS *
						 STEP_BLOCK_BYTES_VALUE +
					 (uint64_t)DS41F_UPPER_ROWS *
						 STEP_ROW_BYTES_VALUE :
			plan->half_scratch && ds41f_half_array(array) ?
				 bytes / DS41F_CHUNK_HALVES :
				 bytes);
		if (array == DS41F_ARRAY_ATTENTION_SCORES)
			scratch = card->array_offset[array];
		if (array == DS41F_ARRAY_PAIR_OUTPUT)
			fitq2_workspace_take(plan, card, &next);
		card->index_scores_byte_count =
			array == DS41F_ARRAY_INDEX_SCORES && holds ?
				bytes :
				card->index_scores_byte_count;
		card->image_byte_count =
			array == DS41F_ARRAY_FREQUENCIES && card->layers != 0 ?
				next - ds41f_image_offset_of(card) :
				card->image_byte_count;
	}
	card->core_span_offset =
		card->core_span_rows != 0 ?
			card->array_offset[DS41F_ARRAY_PAIR_HIDDEN] :
			PROGRAM_NOWHERE;
	card->official_scratch_offset =
		DS41F_OFFICIAL_REFERENCE(plan->limits) != 0 ?
			ds41f_take(&next, DS41F_OFFICIAL_SCRATCH_BYTES) :
			PROGRAM_NOWHERE;
	card->pair_draft_offset = pair_draft_take(plan, card, &next);
	for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++) {
		const uint64_t bit = DS41F_BIT(layer);
		const bool on_card = (attention_layers & bit) != 0;
		card->selection_offset[layer] = ds41f_take(
			&next, (groups_read & bit) != 0 ?
				       rows * DS41F_SELECTION_ROW_BYTES :
				       0);
		card->ring_offset[layer] = ds41f_take(
			&next, on_card ?
				       size_multiply(sessions,
						     DS41F_RING_SESSION_BYTES) :
				       0);
		card->checkpoint_offset[layer] = ds41f_take(
			&next,
			on_card ?
				size_multiply(sessions,
					      DS41F_CHECKPOINT_SESSION_BYTES) :
				0);
		card->compressor_offset[layer] = ds41f_take(
			&next,
			on_card && (DS41F_POOLED_LAYERS & bit) != 0 ?
				size_multiply(sessions,
					      DS41F_COMPRESSOR_SESSION_BYTES) :
				0);
		card->pool_offset[layer] = ds41f_take(
			&next,
			(sources_read & bit) != 0 ?
				size_multiply(sessions,
					      plan->pool_session_bytes[layer]) :
				0);
		card->key_tiles_offset[layer] = ds41f_take(
			&next,
			(sources_scored & bit) != 0 ?
				size_multiply(sessions,
					      plan->key_session_bytes[layer]) :
				0);
	}
	card->front_scratch_offset = PROGRAM_NOWHERE;
	card->producer_arrivals_offset = PROGRAM_NOWHERE;
	if (card->layers != 0) {
		if (rows >= STEP_WIDE_LEAST_ROWS) {
			const uint64_t first =
				card->array_offset[DS41F_ARRAY_ROUTER_PICKS];
			const uint64_t end =
				card->array_offset[DS41F_ARRAY_JOBS];
			if (first == PROGRAM_NOWHERE || end < first ||
			    end - first < DS41F_FUSED_SCRATCH_BYTES) {
				return false;
			}
			card->front_scratch_offset = first;
		} else {
			card->front_scratch_offset =
				ds41f_take(&next, DS41F_FUSED_SCRATCH_BYTES);
		}
		card->producer_arrivals_offset =
			size_add(card->front_scratch_offset,
				 DS41F_SITE_FRONT_SCRATCH_BYTES);
	}
	bool has_exl3 = false; /* FITQ2's ranges are its own */
	for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++)
		has_exl3 = has_exl3 ||
			   ((card->layers & DS41F_BIT(layer)) != 0 &&
			    ds41f_exl3_layer(plan, layer) &&
			    !ds41f_fitq2_layer(plan, layer));
	/* PP5_A4NX: the tensor-core MoE's workspaces at the full intermediate, a thin step's rows (exl3_tc.h) and a
	 * chunk's (the prefill form, at most EXL3_TCP_CHUNK_ROWS), in place of the cold passes' scratch */
	const bool tensor_cores = has_exl3 &&
				  DS41F_PP_EXL3_TC(plan->limits) != 0;
	card->exl3_scratch_offset =
		has_exl3 && !tensor_cores && !plan->exl3_tc_only ?
			ds41f_take(&next, exl3_scratch_byte_count(
						  plan->limits.row_capacity *
							  DS41F_EXPERTS_PER_ROW,
						  DS41F_HIDDEN)) :
			PROGRAM_NOWHERE;
	const uint64_t thin_rows = ds41f_slab_rows(plan->limits.row_capacity),
		       chunk_rows = plan->limits.row_capacity <
						    EXL3_TCP_CHUNK_ROWS ?
					    plan->limits.row_capacity :
					    EXL3_TCP_CHUNK_ROWS;
	const uint64_t tc_bytes =
		tensor_cores ? exl3_tc_workspace_bytes(
				       thin_rows * DS41F_EXL3_TC_PAIRS_PER_ROW,
				       DS41F_EXL3_TC_FULL_SLICE,
				       DS41F_EXL3_TC_HIDDEN) :
			       0u;
	const uint64_t tcp_bytes =
		tensor_cores && plan->limits.row_capacity >=
					STEP_WIDE_LEAST_ROWS ?
			exl3_tcp_workspace_bytes(chunk_rows,
						 DS41F_EXL3_TC_FULL_SLICE,
						 DS41F_EXL3_TC_HIDDEN,
						 DS41F_EXL3_TC_PAIRS_PER_ROW,
						 DS41F_EXL3_TCP_ROUTE_EXPERTS) :
			0u;
	card->exl3_tc_workspace = (struct linear_range){
		tc_bytes != 0 ? ds41f_take(&next, tc_bytes) : 0, tc_bytes
	};
	card->exl3_tcp_workspace = (struct linear_range){
		tcp_bytes != 0 ? ds41f_take(&next, tcp_bytes) : 0, tcp_bytes
	};
	card->fitq2_scratch = card->fitq2_workspace.byte_count != 0 ?
				      ds41f_fitq2_scratch_take(&next) :
				      (struct linear_range){ 0 };
	bool has_counters = false;
	for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++)
		has_counters = has_counters || ((ds41f_walk_layers(card) &
						 DS41F_BIT(layer)) != 0 &&
						ds41f_fitq2_ffn(plan, layer));
	card->fitq2_counters = has_counters && DS41F_PP_EXL3_TC(plan->limits) !=
						       0 ?
				       ds41f_fitq2_counters_take(&next) :
				       (struct linear_range){ 0 };
	uint64_t math_bytes = (plan->prefill_fast_math & DS41F_FAST_DENSE) !=
						      0 &&
					      rows >= DS41F_FAST_LEAST_ROWS &&
					      card->layers != 0 ?
				      DS41F_ROUTE_SCRATCH(rows) :
				      0;
	if (math_bytes != 0 && math_bytes < DS41F_MIX_SCRATCH(rows))
		math_bytes = DS41F_MIX_SCRATCH(rows);
	const bool projection = math_bytes != 0 && plan->chunk_attention_arrays;
	if (projection && math_bytes < DS41F_PROJECT_VALUES(rows))
		math_bytes = DS41F_PROJECT_VALUES(rows);
	/* A compact core writes the rank's separate compact buffer. WIDE and FULL
	 * programs using these ranges must verify that choice at each core. */
	uint64_t full = card->array_offset[DS41F_ARRAY_ATTENTION_OUTPUT];
	uint64_t *const area = plan->math_overlay ? &full : &next;
	card->math_weights =
		projection ?
			(struct linear_range){ ds41f_take(area,
							  DS41F_PROJECT_BYTES),
					       DS41F_PROJECT_BYTES } :
			(struct linear_range){ 0 };
	card->math_workspace = (struct linear_range){
		math_bytes != 0 ? ds41f_take(area, math_bytes) : 0, math_bytes
	};
	if (plan->math_overlay &&
	    (!projection || full == UINT64_MAX ||
	     full > card->array_offset[DS41F_ARRAY_ATTENTION_SCORES]))
		return false;
	card->arena_byte_count = next;
	return next != UINT64_MAX;
}

bool ds41f_card_lay_out(struct ds41f_plan *plan, struct ds41f_card *card)
{
	return ds41f_card_lay_out_attention(plan, card,
					    ds41f_walk_layers(card));
}

bool ds41f_lane_card_lay_out(struct ds41f_plan *plan,
			     const struct ds41f_card *card,
			     struct ds41f_card *lane_out)
{
	const struct program_limits limits = plan->limits;
	*lane_out = *card;
	lane_out->state_offset = card->lane_offset;
	lane_out->slot_count = 0;
	lane_out->holders &= ~(uint32_t)(DS41F_BIT(DS41F_HOLDER_DRAFT_COPY) |
					 DS41F_BIT(DS41F_HOLDER_DRAFT_CODES) |
					 DS41F_BIT(DS41F_HOLDER_HEAD_SCREEN));
	plan->limits.row_capacity = plan->lane_rows;
	plan->limits.session_capacity = 0;
	const bool fits = ds41f_card_lay_out(plan, lane_out);
	plan->limits = limits;
	uint64_t next = lane_out->arena_byte_count;
	lane_out->array_offset[DS41F_ARRAY_SESSIONS] = ds41f_take(
		&next, (card->holders & DS41F_BIT(DS41F_HOLDER_RESULT)) != 0 ?
			       size_multiply(limits.session_capacity,
					     STEP_SESSION_BYTES) :
			       0);
	lane_out->arena_byte_count = next;
	lane_out->state_offset = card->state_offset;
	lane_out->slot_count = card->slot_count;
	lane_out->slots_byte_count = card->slots_byte_count;
	lane_out->image_byte_count = card->image_byte_count;
	lane_out->array_offset[DS41F_ARRAY_FREQUENCIES] =
		card->array_offset[DS41F_ARRAY_FREQUENCIES];
	lane_out->array_offset[DS41F_ARRAY_DRAFT_EMBEDDING] =
		card->array_offset[DS41F_ARRAY_DRAFT_EMBEDDING];
	lane_out->array_offset[DS41F_ARRAY_DRAFT_CODES] =
		card->array_offset[DS41F_ARRAY_DRAFT_CODES];
	lane_out->array_offset[DS41F_ARRAY_HEAD_SCREEN] =
		card->array_offset[DS41F_ARRAY_HEAD_SCREEN];
	memcpy(lane_out->expert_table_offset, card->expert_table_offset,
	       sizeof(card->expert_table_offset));
	memcpy(lane_out->layer_scales_offset, card->layer_scales_offset,
	       sizeof(card->layer_scales_offset));
	memcpy(lane_out->ring_offset, card->ring_offset,
	       sizeof(card->ring_offset));
	memcpy(lane_out->checkpoint_offset, card->checkpoint_offset,
	       sizeof(card->checkpoint_offset));
	memcpy(lane_out->compressor_offset, card->compressor_offset,
	       sizeof(card->compressor_offset));
	memcpy(lane_out->pool_offset, card->pool_offset,
	       sizeof(card->pool_offset));
	memcpy(lane_out->key_tiles_offset, card->key_tiles_offset,
	       sizeof(card->key_tiles_offset));
	return fits && next != UINT64_MAX;
}

/* The prefix of a walk layer's tensor names: "layers.<l>.", a draft stage's "mtp.<l - 40>.". */
void ds41f_layer_prefix_of(uint32_t layer,
			   char prefix[DS41F_LAYER_PREFIX_CAPACITY])
{
	const bool is_draft = layer >= DS41F_DRAFT_FIRST_LAYER;
	(void)snprintf(prefix, DS41F_LAYER_PREFIX_CAPACITY, "%s%" PRIu32 ".",
		       is_draft ? "mtp." : "layers.",
		       is_draft ? layer - DS41F_DRAFT_FIRST_LAYER : layer);
}

/* The codebook of layer's routed experts (expert 0's w1), EXL3_CODEBOOKS where they are the original format's */
static uint32_t experts_codebook(const struct pack_record *pack, uint32_t layer)
{
	char prefix[DS41F_LAYER_PREFIX_CAPACITY], name[DS41F_NAME_CAPACITY];
	ds41f_layer_prefix_of(layer, prefix);
	const int length = snprintf(name, sizeof(name), "%sffn.experts.0.%s",
				    prefix,
				    ds41f_expert_rules[DS41F_TENSOR_GATE].name);
	const uint32_t found =
		length > 0 && length < DS41F_NAME_CAPACITY ?
			pack_find_tensor(pack, name, (uint32_t)length) :
			PACK_NOT_FOUND;
	return found == PACK_NOT_FOUND ?
		       (uint32_t)EXL3_CODEBOOKS :
		       exl3_codebook_of_format(
			       (enum weight_format_code)pack_tensors_of(
				       pack)[found]
				       .weight_format);
}

void ds41f_engram_rows_take(const struct pack_record *pack,
			    struct ds41f_plan *plan)
{
	uint32_t table = 0;
	for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++) {
		if ((DS41F_ENGRAM_LAYERS & DS41F_BIT(layer)) == 0)
			continue;
		char prefix[DS41F_LAYER_PREFIX_CAPACITY],
			name[DS41F_NAME_CAPACITY];
		ds41f_layer_prefix_of(layer, prefix);
		const int length = snprintf(name, sizeof(name), "%s%s", prefix,
					    DS41F_ENGRAM_ROWS_NAME);
		const uint32_t found =
			length > 0 && length < DS41F_NAME_CAPACITY ?
				pack_find_tensor(pack, name, (uint32_t)length) :
				PACK_NOT_FOUND;
		if (found != PACK_NOT_FOUND) {
			const struct pack_tensor *const rows =
				&pack_tensors_of(pack)[found];
			plan->engram_row_code = rows->bits_per_weight;
			plan->engram_row_unit_bits[table] = rows->row_unit_bits;
		}
		table++;
	}
}

uint32_t ds41f_original_tail(const struct pack_record *pack)
{
	uint32_t tail = DS41F_LAYERS;
	while (tail > 0 && experts_codebook(pack, tail - 1u) == EXL3_CODEBOOKS)
		tail--;
	return tail;
}

uint32_t ds41f_map_codebook(const struct pack_record *pack)
{
	return experts_codebook(pack, 0);
}

#define MILLIBITS_A_BYTE 8000u
#define EXPERT_WEIGHTS \
	((uint64_t)DS41F_EXPERT_MATRICES * DS41F_HIDDEN * DS41F_EXPERT_INNER)
uint32_t ds41f_map_expert_millibits(const struct pack_record *pack)
{
	const struct pack_unit_record_2 *const units = pack_units_of(pack);
	const uint32_t tail = ds41f_original_tail(pack);
	uint64_t experts = 0, bytes = 0;
	for (uint32_t unit = 0; unit < pack_header_of(pack)->unit_count;
	     unit++) {
		if (units[unit].unit_kind != PLACEMENT_UNIT_ON_DEMAND ||
		    units[unit].layer_index >= tail)
			continue;
		experts++;
		bytes += units[unit].byte_count;
	}
	return experts == 0 ? 0 :
			      (uint32_t)(bytes * MILLIBITS_A_BYTE /
					 (experts * EXPERT_WEIGHTS));
}

/* An expert's matrix in the pack, or NULL */
static const struct pack_tensor *
expert_matrix_of(const struct pack_record *pack, const char *prefix,
		 uint32_t matrix)
{
	char name[DS41F_NAME_CAPACITY];
	const int length = snprintf(name, sizeof(name), "%s%s", prefix,
				    ds41f_expert_rules[matrix].name);
	const uint32_t found =
		length > 0 && length < DS41F_NAME_CAPACITY ?
			pack_find_tensor(pack, name, (uint32_t)length) :
			PACK_NOT_FOUND;
	return found == PACK_NOT_FOUND ? NULL : &pack_tensors_of(pack)[found];
}

/* The widths of an EXL3 layer's next expert, into its rules: expert 0's, or where a job names its widths the expert's
 * own, held among the layer's. Another width elsewhere (a mixed-width map, TP4's alone) is refused by name. */
static bool expert_widths_take(const struct pack_record *pack,
			       const char *prefix, uint32_t expert,
			       struct exl3_layer_widths *widths,
			       struct ds41f_tensor_rule *rules)
{
	uint32_t bits[DS41F_EXPERT_MATRICES];
	bool is_same = true;
	for (uint32_t matrix = 0; matrix < DS41F_EXPERT_MATRICES; matrix++) {
		const struct pack_tensor *const tensor =
			expert_matrix_of(pack, prefix, matrix);
		bits[matrix] = tensor != NULL ? tensor->bits_per_weight :
						rules[matrix].bits_per_weight;
		is_same = is_same &&
			  bits[matrix] == rules[matrix].bits_per_weight;
	}
	const struct exl3_width_pair pair = { bits[DS41F_TENSOR_GATE],
					      bits[DS41F_TENSOR_DOWN] };
	if (widths->is_width_a_job ?
		    bits[DS41F_TENSOR_UP] == pair.gate_up &&
			    exl3_layer_widths_add(widths, expert, pair) :
		    is_same) {
		for (uint32_t matrix = 0; matrix < DS41F_EXPERT_MATRICES;
		     matrix++)
			rules[matrix].bits_per_weight = bits[matrix];
		return true;
	}
	LOG_ERROR("%s: EXL3 widths %" PRIu32 ", %" PRIu32 " and %" PRIu32
		  " (gate, down, up), the layer's first %" PRIu32
		  " and %" PRIu32
		  ": a layer of such widths is not served by this GPU split",
		  prefix, pair.gate_up, pair.down, bits[DS41F_TENSOR_UP],
		  widths->pairs[0].gate_up, widths->pairs[0].down);
	return false;
}

/* The routed experts of a walk layer, before the cards are laid out: the entries of its expert table, those on its
 * card spanning plan->experts, those in host memory numbered by tag behind the slots at the end of the card's weights.
 * A draft stage's lie on its card: the draft runs no expert pause. */
MUST_CHECK static result_status
experts_place(const struct pack_record *pack,
	      const struct ds41f_placed_layout *placed, struct ds41f_plan *plan,
	      uint32_t layer)
{
	const struct load_layout *const layout = &placed->layout;
	const uint32_t card = plan->layer_card[layer];
	const bool is_draft = layer >= DS41F_DRAFT_FIRST_LAYER;
	uint64_t first = UINT64_MAX, end = 0;
	char layer_prefix[DS41F_LAYER_PREFIX_CAPACITY],
		prefix[DS41F_NAME_CAPACITY];
	ds41f_layer_prefix_of(layer, layer_prefix);
	/* the layer's routed format, its first expert's (an EXL3 map's layers are EXL3, mul1 or A4NX, or the original
	 * format: PP5_A4NX's hybrid map); every matrix of the layer must have it (tensor_place) */
	struct ds41f_tensor_rule rules[DS41F_EXPERT_MATRICES];
	memcpy(rules, ds41f_expert_rules, sizeof(rules));
	const struct pack_tensor *expert_zero[DS41F_EXPERT_MATRICES] = { NULL };
	for (uint32_t matrix = 0; matrix < DS41F_EXPERT_MATRICES && !is_draft;
	     matrix++) {
		(void)snprintf(prefix, sizeof(prefix), "%sffn.experts.0.",
			       layer_prefix);
		expert_zero[matrix] = expert_matrix_of(pack, prefix, matrix);
	}
	const struct pack_tensor *const gate = expert_zero[DS41F_TENSOR_GATE],
					*const down =
						expert_zero[DS41F_TENSOR_DOWN];
	if (gate != NULL &&
	    exl3_format_is_trellis(
		    (enum weight_format_code)gate->weight_format)) {
		/* the gate's format and width every matrix's, w2 at its own width: a split layer (its w2 at another
		 * width than w1 and w3) PP5_A4NX's tensor-core MoE alone, the other pipeline forms one width */
		const uint32_t down_bits =
			down != NULL &&
					down->weight_format ==
						gate->weight_format &&
					DS41F_PP_EXL3_TC(plan->limits) != 0 ?
				down->bits_per_weight :
				gate->bits_per_weight;
		plan->exl3_codebook[layer] = exl3_codebook_of_format(
			(enum weight_format_code)gate->weight_format);
		const struct exl3_codebook_kernels *const kernels =
			exl3_codebook_kernels_of(plan->exl3_codebook[layer]);
		plan->exl3_widths[layer] = (struct exl3_layer_widths){
			.pair_count = 1u,
			.is_width_a_job = kernels != NULL &&
					  kernels->width_a_job,
			.pairs = { { gate->bits_per_weight, down_bits } }
		};
		for (uint32_t matrix = 0; matrix < DS41F_EXPERT_MATRICES;
		     matrix++) {
			rules[matrix].weight_format = gate->weight_format;
			rules[matrix].bits_per_weight =
				matrix == DS41F_TENSOR_DOWN ?
					down_bits :
					gate->bits_per_weight;
		}
	}
	for (uint32_t expert = 0;
	     expert < (is_draft ? DS41F_DRAFT_EXPERTS : DS41F_EXPERTS);
	     expert++) {
		struct ds41f_tensor places[DS41F_EXPERT_MATRICES];
		uint64_t *const entries = plan->expert_tables[layer][expert];
		uint64_t low = UINT64_MAX, high = 0, own = 0;
		uint32_t on_card = 0, in_host = 0;
		(void)snprintf(prefix, sizeof(prefix),
			       "%sffn.experts.%" PRIu32 ".", layer_prefix,
			       expert);
		if (!is_draft && ds41f_exl3_layer(plan, layer) &&
		    !expert_widths_take(pack, prefix, expert,
					&plan->exl3_widths[layer], rules))
			return STATUS_UNSUPPORTED;
		for (uint32_t matrix = 0; matrix < DS41F_EXPERT_MATRICES;
		     matrix++) {
			const result_status status =
				tensor_place(pack, placed, prefix,
					     &rules[matrix], &places[matrix]);
			if (status != STATUS_OK) {
				return status;
			}
			const struct linear_range *const stored =
				&places[matrix].stored;
			on_card += places[matrix].card == card ? 1u : 0u;
			in_host += places[matrix].card ==
						   PLACEMENT_IN_HOST_MEMORY ?
					   1u :
					   0u;
			low = stored->byte_offset < low ? stored->byte_offset :
							  low;
			high = size_add(stored->byte_offset,
					stored->byte_count) > high ?
				       size_add(stored->byte_offset,
						stored->byte_count) :
				       high;
			own = size_add(
				own,
				size_add(stored->byte_count,
					 WEIGHT_FORMAT_MATRIX_ALIGNMENT_BYTES));
		}
		const uint32_t tag = plan->host_expert_count[layer];
		const bool is_on_card = on_card == DS41F_EXPERT_MATRICES;
		const bool is_first_in_host = !is_on_card &&
					      plan->expert_byte_count == 0;
		bool is_placed =
			is_on_card ||
			(!is_draft && in_host == DS41F_EXPERT_MATRICES &&
			 high - low < own && high <= layout->host_byte_count &&
			 (is_first_in_host ||
			  plan->expert_byte_count == high - low));
		for (uint32_t matrix = 0; matrix < DS41F_EXPERT_MATRICES;
		     matrix++) {
			is_placed = is_placed &&
				    (is_on_card || is_first_in_host ||
				     plan->expert_matrix_offsets[matrix] ==
					     places[matrix].stored.byte_offset -
						     low);
		}
		if (!is_placed) {
			LOG_ERROR(
				"expert %" PRIu32 " of %s %" PRIu32 " is %s",
				expert, is_draft ? "draft stage" : "layer",
				is_draft ? layer - DS41F_DRAFT_FIRST_LAYER :
					   layer,
				is_draft ?
					"not on the draft's card, and the draft runs no expert pause" :
					"neither on its layer's card nor whole in host memory with its matrices "
					"together as in the others");
			return STATUS_UNSUPPORTED;
		}
		for (uint32_t matrix = 0; matrix < DS41F_EXPERT_MATRICES;
		     matrix++) {
			entries[matrix] =
				is_on_card ?
					EXPERT_SCALE_ENTRY(
						places[matrix]
							.stored.byte_offset,
						places[matrix].scale_form, 0) :
					size_add(layout->card_byte_count[card],
						 (uint64_t)tag *
							 EXPERT_TAG_BYTES);
		}
		first = is_on_card && low < first ? low : first;
		end = is_on_card && high > end ? high : end;
		if (!is_on_card) {
			for (uint32_t matrix = 0;
			     matrix < DS41F_EXPERT_MATRICES; matrix++) {
				plan->expert_matrix_offsets[matrix] =
					places[matrix].stored.byte_offset - low;
			}
			plan->host_expert_offsets[layer][tag] = low;
			plan->host_expert_count[layer] = tag + 1u;
			plan->expert_byte_count = high - low;
		}
	}
	plan->experts[layer] =
		first == UINT64_MAX ?
			(struct linear_range){ 0, 0 } :
			(struct linear_range){ first, end - first };
	return STATUS_OK;
}

/* Where a layer keeps routed experts in host memory: its card's slots, and its experts' range to their end. */
static void slots_place(const struct load_layout *layout,
			struct ds41f_plan *plan)
{
	plan->slot_byte_count = size_round_up(plan->expert_byte_count,
					      DS41F_ARRAY_ALIGNMENT_BYTES);
	for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++) {
		struct ds41f_card *const card =
			&plan->cards[plan->layer_card[layer]];
		const uint64_t slots =
			layout->card_byte_count[plan->layer_card[layer]];
		if (plan->host_expert_count[layer] != 0) {
			card->slot_count =
				DS41F_EXPERTS_PER_ROW *
				ds41f_slab_rows(plan->limits.row_capacity);
			const uint64_t first =
				plan->experts[layer].byte_count == 0 ?
					slots :
					plan->experts[layer].byte_offset;
			plan->experts[layer] = (struct linear_range){
				first,
				size_add(slots,
					 size_multiply(card->slot_count,
						       plan->slot_byte_count)) -
					first
			};
		}
	}
}

/* The first tensor of the draft or of layers 37 to 39 off the head's card, which the admission's line names. */
struct apart_tensor {
	char name[DS41F_NAME_CAPACITY];
	uint32_t card;
};
static void apart_note(struct apart_tensor *apart, const char *prefix,
		       const struct ds41f_tensor_rule *rule,
		       const struct ds41f_tensor *place, uint32_t head_card)
{
	if (apart->name[0] == '\0' && place->stored.byte_count != 0 &&
	    place->card != head_card) {
		(void)snprintf(apart->name, sizeof(apart->name), "%s%s", prefix,
			       rule->name);
		apart->card = place->card;
	}
}

/* The plan of a placed layout (ds41f_plan.h): plan->limits and what the knobs say are set, plan->packing the layout's,
 * every other member zero. */
MUST_CHECK static result_status
plan_place(const struct pack_record *pack,
	   const struct ds41f_placed_layout *placed, struct ds41f_plan *plan)
{
	const struct load_layout *const layout = &placed->layout;
	float words[DS41F_THETAS][DS41F_FREQUENCIES];
	const uint32_t card_count = layout->card_count;
	const bool has_draft = plan->limits.draft_positions != 0;
	const uint32_t walk_count = has_draft ? DS41F_WALK_LAYERS :
						DS41F_LAYERS;
	result_status status = STATUS_OK;
	uint32_t apart =
		DS41F_LAYERS; /* the first layer that is not on one card */
	struct apart_tensor draft_apart = { { 0 }, 0 };
	plan->card_count = card_count;
	char prefix[DS41F_LAYER_PREFIX_CAPACITY];
	for (uint32_t tensor = 0;
	     tensor < DS41F_TENSOR_GLOBALS && status == STATUS_OK; tensor++) {
		status = tensor_place(pack, placed, "",
				      &ds41f_global_rules[tensor],
				      &plan->globals[tensor]);
	}
	const uint32_t head_card = plan->globals[DS41F_TENSOR_HEAD].card;
	for (uint32_t tensor = 0;
	     has_draft && tensor < DS41F_TENSOR_DRAFT_GLOBALS &&
	     status == STATUS_OK;
	     tensor++) {
		status = tensor_place(pack, placed, "",
				      &ds41f_draft_rules[tensor],
				      &plan->draft_globals[tensor]);
		apart_note(&draft_apart, "", &ds41f_draft_rules[tensor],
			   &plan->draft_globals[tensor], head_card);
	}
	for (uint32_t layer = 0, table = 0;
	     layer < walk_count && status == STATUS_OK; layer++) {
		const bool is_draft = layer >= DS41F_DRAFT_FIRST_LAYER;
		const bool is_drafted = has_draft &&
					(is_draft || (DS41F_DRAFT_TAP_LAYERS &
						      DS41F_BIT(layer)) != 0);
		struct ds41f_tensor *const tensors = plan->layer_tensors[layer];
		ds41f_layer_prefix_of(layer, prefix);
		for (uint32_t tensor = 0;
		     tensor < DS41F_TENSOR_LAYER_COUNT && status == STATUS_OK;
		     tensor++) {
			const struct ds41f_tensor_rule *const rule =
				is_draft && tensor >= DS41F_TENSOR_ROUTER &&
						tensor <=
							DS41F_TENSOR_ROUTER_BIAS ?
					&ds41f_draft_router_rules
						[tensor - DS41F_TENSOR_ROUTER] :
					&ds41f_layer_rules[tensor];
			status = (rule->layers & DS41F_BIT(layer)) == 0 ?
					 STATUS_OK :
					 tensor_place(pack, placed, prefix,
						      rule, &tensors[tensor]);
			apart = !is_draft && layer < apart &&
						tensors[tensor].stored
								.byte_count !=
							0 &&
						tensors[tensor].card !=
							tensors[DS41F_TENSOR_ATTENTION_NORM]
								.card ?
					layer :
					apart;
			if (is_drafted) {
				apart_note(&draft_apart, prefix, rule,
					   &tensors[tensor], head_card);
			}
		}
		plan->layer_card[layer] =
			tensors[DS41F_TENSOR_ATTENTION_NORM].card;
		if (status == STATUS_OK && !shared_expert_is_whole(tensors)) {
			LOG_ERROR(
				"layer %" PRIu32
				"'s shared expert has matrices of the original "
				"weights and of a FITQ 2.0 folder",
				layer);
			status = STATUS_UNSUPPORTED;
		}
		if (is_draft) {
			continue; /* its card is marked behind the checks */
		}
		apart = layer < apart && plan->layer_card[layer] >= card_count ?
				layer :
				apart;
		struct ds41f_card *const card =
			&plan->cards[apart < DS41F_LAYERS ?
					     0 :
					     plan->layer_card[layer]];
		card->layers |= DS41F_BIT(layer);
		card->holders |= (uint32_t)(DS41F_BIT(DS41F_HOLDER_TRUNK) |
					    DS41F_BIT(DS41F_HOLDER_LAYER));
		card->holders |=
			(uint32_t)((DS41F_INDEX_LAYERS & DS41F_BIT(layer)) !=
						   0 ?
					   DS41F_BIT(DS41F_HOLDER_INDEX) :
					   0);
		card->holders |=
			(uint32_t)((DS41F_SOURCE_LAYERS & DS41F_BIT(layer)) !=
						   0 ?
					   DS41F_BIT(DS41F_HOLDER_SOURCE) :
					   0);
		card->holders |=
			(uint32_t)((DS41F_POOLED_LAYERS & DS41F_BIT(layer)) !=
						   0 ?
					   DS41F_BIT(DS41F_HOLDER_POOLED) :
					   0);
		card->holders |=
			(uint32_t)(layer == DS41F_CANDIDATE_SOURCE ||
						   (DS41F_CANDIDATE_READERS &
						    DS41F_BIT(layer)) != 0 ?
					   DS41F_BIT(DS41F_HOLDER_CANDIDATES) :
					   0);
		if ((DS41F_ENGRAM_LAYERS & DS41F_BIT(layer)) != 0) {
			card->holders |=
				(uint32_t)DS41F_BIT(DS41F_HOLDER_ENGRAM);
			card->engram_tables |= (uint32_t)DS41F_BIT(table++);
		}
		if ((DS41F_SOURCE_LAYERS & DS41F_BIT(layer)) != 0) {
			const uint64_t entries =
				plan->limits.context_token_limit /
				((DS41F_POOLED_LAYERS & DS41F_BIT(layer)) != 0 ?
					 DS41F_POOLED_RATIO :
					 DS41F_DIRECT_RATIO);
			plan->pool_session_bytes[layer] =
				entries *
				DS41F_POOL_ENTRY_BYTES(plan->pool_records);
			plan->key_session_bytes[layer] =
				entries *
				DS41F_KEY_ENTRY_BYTES(plan->key_records);
		}
	}
	plan->embedding_card = plan->globals[DS41F_TENSOR_EMBEDDING].card;
	plan->result_card = plan->globals[DS41F_TENSOR_HEAD].card;
	if (status == STATUS_OK && apart < DS41F_LAYERS) {
		LOG_ERROR("this build runs a layer on one card: layer %" PRIu32
			  " is not",
			  apart);
		status = STATUS_UNSUPPORTED;
	} else if (status == STATUS_OK &&
		   (plan->embedding_card >= card_count ||
		    plan->result_card >= card_count ||
		    plan->globals[DS41F_TENSOR_NORM].card !=
			    plan->result_card)) {
		LOG_ERROR(
			"this build runs the embedding on a card and the head with the norm on one card");
		status = STATUS_UNSUPPORTED;
	} else if (status == STATUS_OK && draft_apart.name[0] != '\0') {
		LOG_ERROR(
			"the draft needs layers 37 to 39, the head and the draft head on one card, but %s lies on "
			"card %" PRIu32 " and the head on card %" PRIu32
			": place them together (--layout, or "
			"--card_order for the fill)",
			draft_apart.name, draft_apart.card, plan->result_card);
		status = STATUS_UNSUPPORTED;
	}
	if (status != STATUS_OK) {
		return status;
	}
	status = ds41f_model_vision_weights(pack, layout, plan->layer_card,
					    &plan->vision);
	if (status != STATUS_OK ||
	    (plan->vision.enabled && plan->embedding_card != 0)) {
		return status != STATUS_OK ? status : STATUS_UNSUPPORTED;
	}
	plan->cards[plan->embedding_card].holders |=
		(uint32_t)DS41F_BIT(DS41F_HOLDER_TRUNK);
	plan->cards[plan->result_card].holders |=
		(uint32_t)(DS41F_BIT(DS41F_HOLDER_TRUNK) |
			   DS41F_BIT(DS41F_HOLDER_RESULT) |
			   (has_draft ?
				    DS41F_BIT(DS41F_HOLDER_DRAFT) |
					    DS41F_BIT(DS41F_HOLDER_DRAFT_COPY) :
				    0) |
			   (plan->head_screen != 0 || (has_draft &&
						       plan->draft_codes != 0) ?
				    DS41F_BIT(DS41F_HOLDER_DRAFT_CODES) :
				    0) |
			   (plan->head_screen != 0 ?
				    DS41F_BIT(DS41F_HOLDER_HEAD_SCREEN) |
					    DS41F_BIT(
						    DS41F_HOLDER_SCREEN_STATE) :
				    0));
	for (uint32_t layer = 0; layer < walk_count && status == STATUS_OK;
	     layer++) {
		status = experts_place(pack, placed, plan, layer);
	}
	if (status == STATUS_OK) {
		slots_place(layout, plan);
	}
	ds41f_frequency_words(words);
	for (uint32_t card_index = 0;
	     card_index < card_count && status == STATUS_OK; card_index++) {
		struct ds41f_card *const card = &plan->cards[card_index];
		card->state_offset = layout->card_byte_count[card_index];
		const bool aligned =
			card->state_offset % DS41F_ARRAY_ALIGNMENT_BYTES == 0;
		bool fits = aligned && ds41f_card_lay_out(plan, card);
		if (fits && plan->lane_rows != 0) {
			struct ds41f_card lane;
			card->lane_offset = card->arena_byte_count;
			fits = ds41f_lane_card_lay_out(plan, card, &lane);
			card->arena_byte_count = lane.arena_byte_count;
			card->hold_offset =
				plan->lane_hold != 0 ?
					ds41f_take(&card->arena_byte_count,
						   HOLD_AREA_BYTES) :
					0;
		}
		if (!fits) {
			LOG_ERROR(
				"card %" PRIu32
				": its weights end at byte %" PRIu64 ", %s %u",
				card_index, card->state_offset,
				aligned ?
					"and no state fits 64 bits behind them on a multiple of" :
					"not on a multiple of",
				DS41F_ARRAY_ALIGNMENT_BYTES);
			status = STATUS_INVALID_ARGUMENT;
		}
		if (status == STATUS_OK && plan->vision.enabled) {
			status = ds41f_model_vision_arena(
				&plan->vision, card_index, &plan->limits,
				card->arena_byte_count,
				&card->arena_byte_count);
		}
		if (status == STATUS_OK && plan->packing != NULL) {
			const uint64_t least = ds41f_packing_arena_bytes(
				plan->packing, card_index);
			card->arena_byte_count =
				least > card->arena_byte_count ?
					least :
					card->arena_byte_count;
		}
		if (status == STATUS_OK && card->image_byte_count != 0) {
			card->image = FAULT_POINT(model_v41_image_memory) ?
					      NULL :
					      calloc(1, card->image_byte_count);
			status = card->image == NULL ? STATUS_OUT_OF_MEMORY :
						       STATUS_OK;
		}
		if (card->image != NULL) {
			memcpy(card->image +
				       (card->array_offset
						[DS41F_ARRAY_FREQUENCIES] -
					ds41f_image_offset_of(card)),
			       words, sizeof(words));
		}
		for (uint32_t layer = 0;
		     layer < DS41F_WALK_LAYERS && card->image != NULL;
		     layer++) {
			if ((ds41f_walk_layers(card) & DS41F_BIT(layer)) != 0) {
				ds41f_expert_table_write(
					plan, layer,
					card->image +
						(card->expert_table_offset[layer] -
						 ds41f_image_offset_of(card)));
			}
		}
	}
	return status;
}

void ds41f_expert_table_write(const struct ds41f_plan *plan, uint32_t layer,
			      void *table_out)
{
	uint64_t entries[DS41F_EXPERTS][DS41F_EXPERT_MATRICES];
	memcpy(entries, plan->expert_tables[layer], sizeof(entries));
	for (uint32_t expert = 0;
	     expert < DS41F_EXPERTS && ds41f_fitq2_layer(plan, layer); expert++)
		for (uint32_t matrix = 0; matrix < DS41F_EXPERT_MATRICES;
		     matrix++)
			entries[expert][matrix] = EXPERT_SCALE_CODED_ENTRY(
				entries[expert][matrix],
				ds41f_exl3_matrix_bits(plan, layer, expert,
						       matrix) -
					EXL3_FITQ2_FQ0P5);
	memcpy(table_out, entries, sizeof(entries));
}

/* The plan of the pack's layout, its experts' scale codes in the form --expert_scale_bits asks for. The references run
 * the pack's own bytes. */
MUST_CHECK static result_status plan_build(const struct pack_record *pack,
					   const struct load_layout *layout,
					   struct ds41f_plan *plan)
{
	const bool is_reference = DS41F_OFFICIAL_REFERENCE(plan->limits) != 0 ||
				  DS41F_OFFICIAL_HC_ROWS(plan->limits) != 0;
	struct ds41f_placed_layout placed;
	result_status status = ds41f_packing_create(
		pack, layout,
		is_reference || ds41f_expert_scale_bits !=
					DS41F_EXPERT_SCALE_NIBBLE_BITS ?
			EXPERT_SCALE_BYTES :
			EXPERT_SCALE_NIBBLES,
		&placed, &plan->packing);
	status = status == STATUS_OK ? plan_place(pack, &placed, plan) : status;
	ds41f_placed_layout_release(&placed);
	return status;
}

result_status ds41f_describe(const struct pack_record *pack,
			     struct model_description_record *description_out)
{
	if (pack == NULL || description_out == NULL) {
		LOG_ERROR("describe: a missing argument");
		return STATUS_INVALID_ARGUMENT;
	}
	const result_status status = ds41f_model_check(pack);
	if (status != STATUS_OK) {
		return status;
	}
	*description_out = (struct model_description_record){
		DS41F_LAYERS, DS41F_HIDDEN, DS41F_VOCABULARY_VALUE,
		DS41F_CONTEXT_MOST, DS41F_END_TOKEN
	};
	return STATUS_OK;
}

result_status ds41f_plan_create(const struct pack_record *pack,
				const struct load_layout *layout,
				const struct program_limits *limits,
				struct ds41f_plan **plan_out)
{
	struct ds41f_plan *plan = NULL;
	if (pack == NULL || layout == NULL || limits == NULL ||
	    plan_out == NULL) {
		LOG_ERROR("plan_create: a missing argument");
		return STATUS_INVALID_ARGUMENT;
	}
	result_status status = ds41f_model_check(pack);
	status = status == STATUS_OK ? ds41f_limits_check(limits) : status;
	if (status == STATUS_OK && ds41f_attention_pool_fp4 != 0 &&
	    DS41F_OFFICIAL_REFERENCE(*limits) != 0) {
		LOG_ERROR(
			"plan_create: --attention_pool_fp4=1 with the official reference, which keeps FP16 pool "
			"entries");
		status = STATUS_UNSUPPORTED;
	}
	if (status == STATUS_OK && ds41f_index_keys_fp4 != 0 &&
	    DS41F_OFFICIAL_REFERENCE(*limits) != 0) {
		LOG_ERROR(
			"plan_create: --index_keys_fp4=1 with the official reference, which keeps FP16 index keys");
		status = STATUS_UNSUPPORTED;
	}
	if (status == STATUS_OK &&
	    (layout->extent_count != pack_header_of(pack)->extent_count ||
	     layout->card_count == 0 ||
	     layout->card_count > BACKEND_MAXIMUM_CARDS)) {
		LOG_ERROR("plan_create: a layout of %" PRIu32
			  " extents on %" PRIu32 " cards",
			  layout->extent_count, layout->card_count);
		status = STATUS_INVALID_ARGUMENT;
	}
	if (status == STATUS_OK) {
		plan = FAULT_POINT(model_v41_plan_memory) ?
			       NULL :
			       calloc(1, sizeof(*plan));
		status = plan == NULL ? STATUS_OUT_OF_MEMORY : STATUS_OK;
	}
	if (status == STATUS_OK) {
		plan->limits = *limits;
		plan->pool_records = ds41f_attention_pool_fp4 != 0 ? 1u : 0u;
		plan->key_records = ds41f_index_keys_fp4 != 0 ? 1u : 0u;
		plan->sampler_top_k_single =
			ds41f_sampler_top_k_single != 0 ? 1u : 0u;
		plan->draft_codes = ds41f_draft_quantized_head;
		plan->draft_race_percent = ds41f_draft_race_percent;
		plan->embedding_codes =
			ds41f_official_reference == 0 ?
				ds41f_draft_quantized_embedding :
				0u;
		plan->span_core = ds41f_span_core != 0 &&
				  ds41f_official_reference == 0;
		plan->core_softmax_once = ds41f_core_softmax_once != 0;
		plan->core_row_blocks = ds41f_core_row_blocks != 0 &&
					plan->span_core &&
					plan->core_softmax_once;
		plan->core_by_load = plan->core_row_blocks &&
				     ds41f_core_row_blocks >=
					     DS41F_CORE_ROW_BLOCKS_BY_LOAD;
		plan->core_row_joined = plan->core_row_blocks &&
					ds41f_core_row_blocks >=
						DS41F_CORE_ROW_BLOCKS_JOINED;
		plan->core_joined_beside = plan->core_row_joined &&
					   ds41f_core_row_blocks ==
						   DS41F_CORE_ROW_BLOCKS_BESIDE;
		plan->index_scan_segments = ds41f_index_scan_segments;
		plan->index_span_kernels = ds41f_index_span_kernels;
		plan->pair_draft_top1 = ds41f_pair_draft_top1;
		plan->step_shell_kernels = ds41f_step_shell_kernels;
		plan->expert_tile_rows = ds41f_expert_tile_rows;
		plan->prompt_products = ds41f_prompt_products;
		plan->prefill_fast_math = ds41f_prefill_fast_math;
		plan->fitq2_fast = ds41f_fitq2_fast;
		plan->routed_first = ds41f_routed_first;
		ds41f_engram_rows_take(pack, plan);
		plan->dense_staged =
			ds41f_official_reference == 0 ? ds41f_dense_staged : 0u;
		/* PP5's defaults, which these recipes go without: the reference is a serial route of its own head, and
		 * the head offload's flights share the CMP cards' head areas */
		const bool plain_head = ds41f_official_reference == 0 &&
					ds41f_original_head_offload == 0;
		plan->head_screen = plain_head ? ds41f_head_screen : 0u;
		plan->pair_target_rows = ds41f_pair_target_rows;
		plan->lane_rows = plain_head && ds41f_decode_lane != 0 ?
					  (ds41f_lane_pair_users_from != 0 ?
						   plan->pair_target_rows :
						   LINEAR_MAXIMUM_ROWS) :
					  0;
		plan->lane_hold =
			plan->lane_rows != 0 ? ds41f_decode_lane_hold : 0u;
		plan->pair_max_users =
			ds41f_pair_max_users < limits->session_capacity ?
				ds41f_pair_max_users :
				limits->session_capacity;
		plan->round_slots =
			plain_head &&
					(ds41f_pair_users_from != 0 ||
					 (ds41f_lane_pair_users_from != 0 &&
					  plan->lane_rows != 0)) &&
					limits->draft_positions != 0 &&
					limits->session_capacity > 1u ?
				limits->session_capacity :
				0u;
		status = plan_build(pack, layout, plan);
	}
	uint64_t staging_bytes = 0;
	if (status == STATUS_OK &&
	    !ds41f_arena_is_planned(plan, &staging_bytes)) {
		LOG_ERROR(
			"plan_create: arenas that ds41f_arena_initialise could not set, or scales it could not read");
		status = STATUS_INVALID_ARGUMENT;
	}
	if (status == STATUS_OK) {
		*plan_out = plan;
	} else {
		ds41f_plan_destroy(plan);
	}
	return status;
}

result_status ds41f_plan_lane_create(const struct ds41f_plan *plan,
				     struct ds41f_plan **lane_out)
{
	if (plan == NULL || lane_out == NULL || plan->lane_rows == 0) {
		return plan == NULL || lane_out == NULL ?
			       STATUS_INVALID_ARGUMENT :
			       STATUS_UNSUPPORTED;
	}
	struct ds41f_plan *const lane = FAULT_POINT(model_v41_plan_memory) ?
						NULL :
						malloc(sizeof(*lane));
	if (lane == NULL) {
		return STATUS_OUT_OF_MEMORY;
	}
	*lane = *plan;
	bool fits = true;
	for (uint32_t card = 0; card < plan->card_count; card++) {
		fits = fits && ds41f_lane_card_lay_out(lane, &plan->cards[card],
						       &lane->cards[card]);
		/* the programs check their areas against the card's whole arena, which is the plan's */
		lane->cards[card].arena_byte_count =
			plan->cards[card].arena_byte_count;
	}
	lane->limits.row_capacity = plan->lane_rows;
	lane->borrows_images = true;
	if (!fits) { /* the plan laid the same areas out */
		free(lane);
		return STATUS_INVALID_ARGUMENT;
	}
	*lane_out = lane;
	return STATUS_OK;
}

void ds41f_plan_destroy(struct ds41f_plan *plan)
{
	for (uint32_t card = 0; plan != NULL && !plan->borrows_images &&
				card < BACKEND_MAXIMUM_CARDS;
	     card++) {
		free(plan->cards[card].image);
	}
	if (plan != NULL && !plan->borrows_images) {
		free(plan->packing);
	}
	free(plan);
}
