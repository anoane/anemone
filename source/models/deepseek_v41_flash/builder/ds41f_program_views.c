/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_program_views.c: plan validity, session ranges and checkpoints; row, slab, span, chunk, BATCH and draft views.
 *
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
#include "models/deepseek_v41_flash/linear/ds41f_linear_records.h"
#include "engine/backend/fill_records.h"
#include "engine/backend/hold_records.h"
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
#include "engine/engram/engram.h"

#define DS41F_BYTES_OF(array, row_bytes, fixed_bytes, holder, rows) \
	[DS41F_ARRAY_##array] = { (uint64_t)(row_bytes),            \
				  (uint64_t)(fixed_bytes), rows },
const struct ds41f_array_bytes ds41f_array_bytes[DS41F_ARRAY_COUNT] = {
	DS41F_ARRAYS(DS41F_BYTES_OF)
};
#undef DS41F_BYTES_OF

_Static_assert(EP_FILTER_HIDDEN_WIDTH == DS41F_EXPERT_INNER,
	       "EP2 uses full routed width");
_Static_assert(
	DS41F_HEADS_VALUE *DS41F_HEAD_DIMS <= TP_JOIN_MOST_WIDTH,
	"the attention output's TP join, the model's widest, fits a join row");
/* half views count from 1 behind the slabs': the second behind the first's block and rows */
/* the chunks whose products of bfloat16 rows write whole words without --core_row_blocks=3 too, as measured */
#define CHUNK_WORDS_ROWS_LEAST 1024u
#define CHUNK_WORDS_ROWS_MOST 2048u
_Static_assert(
	DS41F_COMPRESSOR_SESSION_BYTES == DS41F_ATTENTION_SLOTS_SESSION_BYTES,
	"ds41f_tensors.h sizes the compressor's slots as ds41f_attention_state_records.h lays them out");
_Static_assert(DS41F_ARRAY_DRAFT_WINDOW_2 + 1u - DS41F_ARRAY_DRAFT_WINDOW_0 ==
		       DS41F_DRAFT_STAGES,
	       "the context windows follow the draft stages in order");
_Static_assert(
	DS41F_SPAN_ROWS % LINEAR_MAXIMUM_ROWS == 0 &&
		DS41F_CORE_SPAN_ROWS % DS41F_SPAN_ROWS == 0 &&
		LINEAR_WIDE_MOST_ROWS % DS41F_CORE_SPAN_ROWS == 0,
	"a span is whole slabs, a span of the row form whole spans, a piece whole such spans");

bool ds41f_card_has_exl3(const struct ds41f_plan *plan, uint32_t card)
{
	for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++) {
		if ((plan->cards[card].layers >> layer & 1u) != 0 &&
		    ds41f_exl3_layer(plan, layer))
			return true;
	}
	return false;
}

/* --tp_index_key_shares: of each such layer a card's tiles, which are no copies of another card's: an identity a layer
 * and card, behind every other range's. A unit is the card's tile of a turn, so the units of a session's tokens hold
 * every tile that the card has of them. */
static uint32_t key_share_ranges_make(const struct ds41f_plan *plan,
				      struct session_range *ranges)
{
	uint32_t count = 0;
	const uint32_t tile =
		DS41F_KEYS_PER_TILE * DS41F_KEY_ENTRY_BYTES(plan->key_records);
	for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++) {
		const uint64_t keys = plan->key_session_bytes[layer];
		for (uint32_t card = 0; card < plan->card_count; card++) {
			const struct ds41f_card *const planned =
				&plan->cards[card];
			if (ds41f_key_share_of(planned, layer) != 0 &&
			    planned->key_tiles_offset[layer] != PROGRAM_NOWHERE)
				ranges[count++] = (struct session_range){
					planned->key_tiles_offset[layer],
					keys,
					keys / tile,
					tile,
					DS41F_POOLED_RATIO *
						DS41F_KEY_SHARE_TURN_ENTRIES,
					card,
					DS41F_WALK_LAYERS *
							DS41F_SESSION_KINDS +
						layer * BACKEND_MAXIMUM_CARDS +
						card
				};
		}
	}
	return count;
}

/* What a session keeps on the cards (model_program.h): of each walk layer, on every card that holds them, its window
 * ring,
 * its compressor slots, its pool's entries and its key tiles (a mirror's too), identity SESSION_KINDS *
 * layer + kind;
 * a draft stage has its ring alone (160, 164, 168), so a plan without the draft keeps its identities. Key tiles that
 * the cards hold in turn: key_share_ranges_make's, behind those. */
uint32_t ds41f_session_ranges_make(const struct ds41f_plan *plan,
				   struct session_range *ranges)
{
	uint32_t count = 0;
	for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++) {
		const uint32_t ratio = (DS41F_POOLED_LAYERS >> layer & 1u) !=
						       0 ?
					       DS41F_POOLED_RATIO :
					       DS41F_DIRECT_RATIO;
		const uint64_t pool = plan->pool_session_bytes[layer],
			       keys = plan->key_session_bytes[layer];
		const uint32_t entry =
			DS41F_POOL_ENTRY_BYTES(plan->pool_records);
		const uint32_t tile = DS41F_KEYS_PER_TILE *
				      DS41F_KEY_ENTRY_BYTES(plan->key_records);
		for (uint32_t kind = 0; kind < DS41F_SESSION_KINDS; kind++) {
			for (uint32_t card = 0; card < plan->card_count;
			     card++) {
				const struct ds41f_card *const planned =
					&plan->cards[card];
				const struct session_range
					kinds[DS41F_SESSION_KINDS] = {
						{ planned->ring_offset[layer],
						  DS41F_RING_SESSION_BYTES,
						  DS41F_RING_SLOTS,
						  DS41F_STATE_ROW_BYTES, 1u,
						  card, 0 },
						{ planned->compressor_offset
							  [layer],
						  DS41F_COMPRESSOR_SESSION_BYTES,
						  1u,
						  DS41F_COMPRESSOR_SESSION_BYTES,
						  0, card, 0 },
						{ planned->pool_offset[layer],
						  pool, pool / entry, entry,
						  ratio, card, 0 },
						{ planned->key_tiles_offset
							  [layer],
						  keys, keys / tile, tile,
						  ratio * DS41F_KEYS_PER_TILE,
						  card, 0 }
					};
				const bool is_shared =
					kind == DS41F_SESSION_KEYS &&
					ds41f_key_share_of(planned, layer) != 0;
				if (kinds[kind].offset != PROGRAM_NOWHERE &&
				    !is_shared) {
					ranges[count] = kinds[kind];
					ranges[count++].identity =
						layer * DS41F_SESSION_KINDS +
						kind;
				}
			}
		}
	}
	return count + key_share_ranges_make(plan, &ranges[count]);
}

void ds41f_checkpoints_make(const struct ds41f_plan *plan,
			    struct window_checkpoint *ranges)
{
	const uint32_t count = plan->limits.draft_positions != 0 ?
				       DS41F_WALK_LAYERS :
				       DS41F_LAYERS;
	for (uint32_t layer = 0; layer < count; layer++) {
		const uint32_t card = plan->layer_card[layer];
		ranges[layer] = (struct window_checkpoint){
			plan->cards[card].ring_offset[layer],
			plan->cards[card].checkpoint_offset[layer],
			DS41F_RING_SESSION_BYTES,
			DS41F_RING_SLOTS,
			DS41F_STATE_ROW_BYTES,
			DS41F_WINDOW - 1u,
			card
		};
	}
}

/* The plan puts the embedding, the head and every layer on one of its cards, and gives each card the layers and the
 * n-gram tables it puts there: so every card the walk names is the plan's, and its part of the launches holds them. */
bool ds41f_plan_is_valid(const struct ds41f_plan *plan)
{
	uint64_t layers[BACKEND_MAXIMUM_CARDS] = { 0 };
	uint32_t tables[BACKEND_MAXIMUM_CARDS] = { 0 };
	bool is_valid = plan->embedding_card < plan->card_count &&
			plan->result_card < plan->card_count;
	for (uint32_t layer = 0; layer < DS41F_LAYERS && is_valid; layer++) {
		const uint32_t card = plan->layer_card[layer];
		const uint64_t tables_before =
			DS41F_ENGRAM_LAYERS &
			((1ull << layer) - 1u); /* its table's number */
		is_valid = card < plan->card_count;
		if (is_valid) {
			layers[card] |= 1ull << layer;
			tables[card] |=
				(uint32_t)(DS41F_ENGRAM_LAYERS >> layer & 1u)
				<< __builtin_popcountll(tables_before);
		}
	}
	for (uint32_t card = 0; card < plan->card_count && is_valid; card++) {
		is_valid = plan->cards[card].layers == layers[card] &&
			   plan->cards[card].engram_tables == tables[card];
	}
	if (is_valid && plan->limits.draft_positions != 0) {
		const struct ds41f_card *const result =
			&plan->cards[plan->result_card];
		is_valid = (result->layers & DS41F_DRAFT_TAP_LAYERS) ==
				   DS41F_DRAFT_TAP_LAYERS &&
			   (result->holders >> DS41F_HOLDER_DRAFT & 1u) != 0;
		for (uint32_t layer = DS41F_DRAFT_FIRST_LAYER;
		     layer < DS41F_WALK_LAYERS; layer++) {
			is_valid = is_valid &&
				   plan->layer_card[layer] == plan->result_card;
		}
	}
	if (!is_valid) {
		LOG_ERROR(
			"program_prepare: the plan puts the embedding, the head or a layer on none of its %" PRIu32
			" cards, or gives a card other layers or n-gram tables than it puts there",
			plan->card_count);
	}
	return is_valid;
}

/* span_core (--span_core): the scans and the core of the walk's chunk take a span's rows a launch, not a slab's. The
 * state writes then run over the chunk ahead of them, so the chunk and the window before it must lie in the ring at
 * once. */
bool ds41f_span_core_applies(const struct ds41f_builder *b)
{
	return b->plan->span_core &&
	       b->chunk_rows + DS41F_WINDOW - 1u <= DS41F_RING_SLOTS;
}

/* --core_row_blocks: whether a core of so many rows of the walk's chunk takes the row form
 * (ds41f_attention_core_records.h), in place of the launches of fewer rows. */
bool ds41f_row_blocks_apply(const struct ds41f_builder *b, uint32_t rows)
{
	return !b->core_tiles && b->plan->cards[b->card].core_span_rows != 0 &&
	       b->slab_count > 1u && rows >= DS41F_SPAN_ROWS &&
	       b->arithmetic_class == ARITHMETIC_CLASS_SM_80 &&
	       b->plan->limits.linear_order == LINEAR_ORDER_REFERENCE &&
	       b->plan->pool_records == 0;
}

/* The rows of a span of the walk's chunk on the card: DS41F_SPAN_ROWS, more where its core takes the row form. */
uint32_t ds41f_span_rows_of(const struct ds41f_builder *b)
{
	return ds41f_span_core_applies(b) &&
			       ds41f_row_blocks_apply(b, b->chunk_rows) ?
		       (uint32_t)b->plan->cards[b->card].core_span_rows :
		       DS41F_SPAN_ROWS;
}

/* Where a chunk's rows of array begin on a card with core_span_rows (struct ds41f_card); PROGRAM_NOWHERE: in the
 * array's own bytes. */
static uint64_t core_span_array(const struct ds41f_card *card, uint32_t array)
{
	static const enum ds41f_array overlaid[] = {
		DS41F_ARRAY_ATTENTION_SCORES, DS41F_ARRAY_QUERIES,
		DS41F_ARRAY_INDEX_QUERIES
	};
	uint64_t offset = card->core_span_offset;
	if (card->core_span_rows == 0 ||
	    card->array_offset[array] == PROGRAM_NOWHERE)
		return PROGRAM_NOWHERE;
	for (size_t index = 0; index < sizeof(overlaid) / sizeof(overlaid[0]);
	     index++) {
		if (array == (uint32_t)overlaid[index])
			return offset;
		offset += card->core_span_rows *
			  ds41f_array_bytes[overlaid[index]].row_bytes;
	}
	return PROGRAM_NOWHERE;
}

/* The rows the next launches take: rows from first_row on, read through view (0: the step area; 1 + s: slab s's,
 * model_program.h). A chunk's array lies first_row rows in, a span's as many rows into the span (which begins on a
 * multiple of span_rows_of), a slab's from its start (ds41f_tensors.h), a chunk's core scratch where core_span_array
 * puts it; a view's launches read its block and rows in place of the step area's, which the plan lays out a slab of 8
 * rows apart. */
void ds41f_rows_select(struct ds41f_builder *b, uint32_t view,
		       uint32_t first_row, uint32_t rows)
{
	const struct ds41f_card *const planned = &b->plan->cards[b->card];
	b->view = view;
	b->first_row = first_row;
	b->rows = rows;
	const uint32_t capacity = b->plan->limits.row_capacity;
	const uint32_t span_rows = ds41f_span_rows_of(b);
	for (uint32_t array = 0; array < DS41F_ARRAY_COUNT; array++) {
		const uint64_t overlay =
			b->slab_count > 1u ? core_span_array(planned, array) :
					     PROGRAM_NOWHERE;
		const bool overlaid = overlay != PROGRAM_NOWHERE;
		const uint64_t offset = overlaid ? overlay :
						   planned->array_offset[array];
		const enum ds41f_rows kind =
			overlaid ?
				DS41F_ROWS_SPAN :
				ds41f_array_rows(
					b->plan->chunk_attention_arrays,
					b->plan->span_core,
					planned->core_span_rows != 0,
					b->plan->pairs_narrow,
					b->plan->heads_narrow,
					(enum ds41f_array)array,
					(enum ds41f_rows)ds41f_array_bytes[array]
						.rows);
		/* The preceding half has finished its core and output products. A whole
         * 4,096-row view must never pass a half-sized array to a launch. */
		const bool shared = b->plan->half_scratch &&
				    ds41f_half_array(array);
		const uint64_t into =
			shared && b->chunk_view != 0 &&
					b->made->program.padded_full &&
					b->program_rows > STEP_HALF_MOST_ROWS ?
				first_row - b->chunk_first :
			shared ? first_row % (capacity / DS41F_CHUNK_HALVES) :
			kind == DS41F_ROWS_CHUNK || kind == DS41F_ROWS_SITE ?
				 first_row :
			kind == DS41F_ROWS_SPAN ? first_row % span_rows :
						  0;
		const uint64_t array_rows =
			kind == DS41F_ROWS_DRAFT ?
				b->plan->limits.draft_positions :
				rows;
		/* an array ds41f_array_rows narrows holds no row past its span's, slab's or site's: a view beyond them
		 * is no range, so that a launch which would take one is refused at its prepare */
		const bool beyond =
			shared ?
				into + array_rows >
					capacity / DS41F_CHUNK_HALVES :
				kind != ds41f_array_bytes[array].rows &&
					into + array_rows >
						(overlaid ?
							 planned->core_span_rows :
						 kind == DS41F_ROWS_SPAN ?
							 ds41f_span_rows(
								 capacity) :
						 kind == DS41F_ROWS_SITE ?
							 ds41f_site_rows(
								 capacity) :
							 ds41f_slab_rows(
								 capacity));
		b->arrays[array] = (struct linear_range){
			offset == PROGRAM_NOWHERE || beyond ?
				PROGRAM_NOWHERE :
				offset + into * ds41f_array_bytes[array]
							 .row_bytes,
			ds41f_array_bytes[array].fixed_bytes +
				array_rows * ds41f_array_bytes[array].row_bytes
		};
	}
	/* the draft's copy by codes: its codes and scales alone (ds41f_plan.c) */
	b->arrays[DS41F_ARRAY_DRAFT_EMBEDDING].byte_count =
		b->plan->embedding_codes != 0 ?
			DS41F_DRAFT_EMBEDDING_CODES_BYTES :
			b->arrays[DS41F_ARRAY_DRAFT_EMBEDDING].byte_count;
	if (view != 0) {
		b->arrays[DS41F_ARRAY_STEP] = (struct linear_range){
			b->made->views[b->card][view - 1u].block_offset,
			STEP_BLOCK_BYTES_VALUE +
				(uint64_t)rows * STEP_ROW_BYTES_VALUE
		};
	}
	if (b->reads_draft_step) {
		b->arrays[DS41F_ARRAY_STEP] = b->arrays[DS41F_ARRAY_DRAFT_STEP];
	}
}

/* The rows the next launches take of a chunk's array whose product packs them at row_bytes, not at the array's row
 * (ds41f_tensors.h). */
struct linear_range ds41f_packed_rows(const struct ds41f_builder *b,
				      enum ds41f_array array,
				      uint64_t row_bytes)
{
	const uint64_t offset = b->plan->cards[b->card].array_offset[array];
	return (struct linear_range){ offset == PROGRAM_NOWHERE ?
					      offset :
					      offset + b->first_row * row_bytes,
				      b->rows * row_bytes };
}

/* A wide program's slab s: its rows (8, the last fewer) through its view; the whole chunk through the step area. With
 * split_overlap's half selected, slab s of the half (its slab views are the chunk's). */
void ds41f_slab_select(struct ds41f_builder *b, uint32_t slab)
{
	const uint32_t first_row = slab * LINEAR_MAXIMUM_ROWS,
		       left = b->chunk_rows - first_row;
	ds41f_rows_select(
		b, (b->chunk_first + first_row) / LINEAR_MAXIMUM_ROWS + 1u,
		b->chunk_first + first_row,
		left < LINEAR_MAXIMUM_ROWS ? left : LINEAR_MAXIMUM_ROWS);
}

/* A wide program's span s: its rows (span_rows_of, the last fewer) through the step area, which no launch of
 * a span reads. With split_overlap's half selected, span s of the half. */
void ds41f_span_select(struct ds41f_builder *b, uint32_t span)
{
	const uint32_t span_rows = ds41f_span_rows_of(b);
	const uint32_t first_row = span * span_rows,
		       left = b->chunk_rows - first_row;
	ds41f_rows_select(b, 0, b->chunk_first + first_row,
			  left < span_rows ? left : span_rows);
}

struct linear_range ds41f_scratch_range(const struct ds41f_builder *b,
					enum ds41f_array array)
{
	struct linear_range range = b->arrays[array];
	if (b->first_row == 0 && b->rows == b->program_rows &&
	    range.byte_offset != PROGRAM_NOWHERE)
		range.byte_count = ds41f_array_bytes[array].fixed_bytes +
				   (uint64_t)b->plan->limits.row_capacity *
					   ds41f_array_bytes[array].row_bytes;
	return range;
}

void ds41f_chunk_select(struct ds41f_builder *b)
{
	ds41f_rows_select(b, b->chunk_view, b->chunk_first, b->chunk_rows);
}

/* A BATCH program's slab for its heads: slab_select, or for a program of one slab (8 rows or fewer: a thin walk,
 * no
 * views, step_validation.c) its rows through the step's own block (slab_select would read view 1, never
 * written). */
void ds41f_batch_slab_select(struct ds41f_builder *b, uint32_t slab)
{
	if (b->slab_count > 1u)
		ds41f_slab_select(b, slab);
	else
		ds41f_chunk_select(b);
}

/* batch_draft_rows' walk: slab s of the batched draft (its 8 rows, its slab block as the step area, its collapse
 * rows), or with s the slab count all its rows (the step area slab 0's block: no launch over them reads it). */
void ds41f_draft_slab_select(struct ds41f_builder *b, uint32_t slab)
{
	const bool all = slab >= b->draft_slab_count;
	ds41f_rows_select(b, 0, all ? 0u : slab * LINEAR_MAXIMUM_ROWS,
			  all ? b->draft_rows : LINEAR_MAXIMUM_ROWS);
	const uint64_t first = all ? 0u : slab;
	const uint64_t slab_collapse =
		(uint64_t)LINEAR_MAXIMUM_ROWS * DS41F_HIDDEN_ROW_BYTES;
	const bool whole =
		all &&
		b->draft_wide_step; /* the block of all rows, ds41f_dspark_records.h's WIDE_STEP */
	const struct linear_range step = {
		b->draft_slab_steps + (whole ? b->draft_slab_count : first) *
					      DS41F_DRAFT_SLAB_STEP_BYTES,
		whole ? STEP_BLOCK_BYTES_VALUE +
				(uint64_t)b->draft_rows * STEP_ROW_BYTES_VALUE :
			DS41F_DRAFT_SLAB_STEP_BYTES
	};
	b->arrays[DS41F_ARRAY_STEP] = step;
	b->arrays[DS41F_ARRAY_DRAFT_STEP] = step;
	b->arrays[DS41F_ARRAY_DRAFT_COLLAPSE] = (struct linear_range){
		b->draft_slab_collapse + first * slab_collapse,
		(uint64_t)(all ? b->draft_rows : LINEAR_MAXIMUM_ROWS) *
			DS41F_HIDDEN_ROW_BYTES
	};
}

/* A wide program's chunk in pieces of at most LINEAR_WIDE_MOST_ROWS rows, a wide trunk launch's: their
 * count, and piece p's rows through the step area (which no launch of a piece reads). */
static uint32_t piece_rows(const struct ds41f_builder *b)
{
	return b->plan->half_scratch && b->chunk_rows > LINEAR_WIDE_MOST_ROWS &&
			       b->chunk_view != 0 ?
		       b->chunk_rows :
		       LINEAR_WIDE_MOST_ROWS;
}
uint32_t ds41f_piece_count_of(const struct ds41f_builder *b)
{
	return (b->chunk_rows + piece_rows(b) - 1u) / piece_rows(b);
}
void ds41f_piece_select(struct ds41f_builder *b, uint32_t piece)
{
	const uint32_t first_row = piece * piece_rows(b),
		       left = b->chunk_rows - first_row;
	ds41f_rows_select(b, b->chunk_view, b->chunk_first + first_row,
			  left < piece_rows(b) ? left : piece_rows(b));
}

/* The table of the linear, its experts' kernels those of the plan's scale codes. */
MUST_CHECK static result_status
experts_kernels_prepare(const struct ds41f_builder *b, struct device_card *card,
			uint32_t arithmetic_class,
			struct linear_kernels_record *kernels)
{
	result_status status = linear_kernels_prepare(
		b->backend, card, arithmetic_class, kernels);
	return b->plan->packing != NULL ?
		       DS41F_THEN(linear_packed_experts_kernels_prepare(
			       b->backend, card, arithmetic_class, kernels)) :
		       status;
}

/* The card whose launches follow: its arrays for the program's rows, and its kernels (a card gives a kernel prepared
 * again its handle). */
MUST_CHECK result_status ds41f_card_select(struct ds41f_builder *b,
					   uint32_t card)
{
	if (card >= b->plan->card_count || b->cards[card] == NULL) {
		LOG_ERROR("program_prepare: card %" PRIu32 " of %" PRIu32
			  " runs part of the model and is not given",
			  card, b->plan->card_count);
		return STATUS_INVALID_ARGUMENT;
	}
	struct device_card *const opened = b->cards[card];
	b->card = card;
	b->arena = b->plan->cards[card].arena_byte_count;
	b->draft_carry_kernel = BACKEND_NO_KERNEL;
	for (uint32_t kernel = 0; kernel < DS41F_STEP_SHELL_KERNELS; kernel++)
		b->step_shell_kernels[kernel] = BACKEND_NO_KERNEL;
	ds41f_chunk_select(b);
	const uint32_t arithmetic_class =
		b->descriptions[card].arithmetic_class;
	b->arithmetic_class = arithmetic_class;
	b->unequal_ring_kernel = BACKEND_NO_KERNEL;
	b->staged_router_kernel = BACKEND_NO_KERNEL;
	b->math_small = BACKEND_NO_KERNEL;
	b->math_project = BACKEND_NO_KERNEL;
	b->math_mix = BACKEND_NO_KERNEL;
	b->mix_kernel = BACKEND_NO_KERNEL;
	b->pair_product_kernel = BACKEND_NO_KERNEL;
	b->rank_query_kernel = BACKEND_NO_KERNEL;
	b->rank_output_kernel = BACKEND_NO_KERNEL;
	b->groups_half_kernel = BACKEND_NO_KERNEL;
	b->groups_product_kernel = BACKEND_NO_KERNEL;
	b->query_product_kernel = BACKEND_NO_KERNEL;
	result_status status = experts_kernels_prepare(
		b, opened, arithmetic_class, &b->linear);
	status = DS41F_THEN(
		ds41f_hyper_kernels_prepare(b->backend, opened, &b->hyper));
	status = DS41F_THEN(dense_linear_kernels_prepare(
		b->backend, opened, DS41F_MODULE_DENSE_LINEAR, &b->dense));
	status = DS41F_THEN(
		ds41f_router_kernels_prepare(b->backend, opened, &b->router));
	const bool products = b->plan->chunk_products &&
			      arithmetic_class == ARITHMETIC_CLASS_SM_80 &&
			      b->program_rows > LINEAR_MAXIMUM_ROWS;
	if (products) {
		status = DS41F_THEN(b->backend->kernel_prepare(
			opened, DS41F_MODULE_ROUTER,
			KERNEL_ROUTER_WIDE_COUNT "_atomic",
			ROUTER_WIDE_ARGUMENT_BYTES,
			&b->router.dispatch.wide_count));
		status = DS41F_THEN(b->backend->kernel_prepare(
			opened, DS41F_MODULE_ROUTER,
			KERNEL_ROUTER_WIDE_PLACE "_atomic",
			ROUTER_WIDE_ARGUMENT_BYTES,
			&b->router.dispatch.wide_place));
		status = DS41F_THEN(b->backend->kernel_prepare(
			opened, DS41F_MODULE_ROUTER,
			KERNEL_ROUTER_WIDE_SMALL "_atomic",
			ROUTER_WIDE_ARGUMENT_BYTES,
			&b->router.dispatch.wide_small));
	}
	status = DS41F_THEN(ds41f_attention_state_kernels_prepare(
		b->backend, opened, &b->state));
	/* chunk_core's window writes: the window kernel (the draft's, ds41f_dspark.h) on every card of a chunked
	 * program */
	status = b->slab_count > 1u || b->draft_wide_kernels ?
			 DS41F_THEN(b->backend->kernel_prepare(
				 opened, DS41F_MODULE_ATTENTION_STATE,
				 DS41F_KERNEL_ATTENTION_WINDOW,
				 DS41F_ATTENTION_PREPARE_ARGUMENT_BYTES,
				 &b->state.window)) :
			 status;
	status = DS41F_THEN(ds41f_index_scan_kernels_prepare(
		b->backend, opened, arithmetic_class, &b->scan));
	if (b->plan->index_span_kernels != 0 && b->plan->key_records == 0 &&
	    arithmetic_class == ARITHMETIC_CLASS_SM_80 &&
	    b->program_rows >= DS41F_INDEX_SPAN_LEAST_ROWS)
		status = DS41F_THEN(ds41f_index_span_kernels_prepare(
			b->backend, opened, arithmetic_class, &b->scan));
	status = DS41F_THEN(ds41f_attention_core_kernels_prepare(
		b->backend, opened, arithmetic_class, &b->core));
	/* the pool's FP4 records: their compressor and core kernels on every card */
	if (b->plan->pool_records != 0) {
		status = DS41F_THEN(ds41f_attention_state_records_prepare(
			b->backend, opened, &b->state));
		status = DS41F_THEN(ds41f_attention_core_records_prepare(
			b->backend, opened, arithmetic_class, &b->core));
	}
	/* the index keys' FP4 records: their writers and scan likewise */
	if (b->plan->key_records != 0) {
		status = DS41F_THEN(ds41f_attention_state_key_records_prepare(
			b->backend, opened, &b->state));
		status = DS41F_THEN(ds41f_index_scan_records_prepare(
			b->backend, opened, arithmetic_class, &b->scan));
	}
	if (b->plan->cards[card].key_share != 0)
		status = DS41F_THEN(ds41f_index_share_kernels_prepare(
			b->backend, opened, arithmetic_class, &b->scan));
	status = DS41F_THEN(ds41f_engram_rows_kernels_prepare(
		b->backend, opened, b->plan->engram_row_code, &b->engram));
	if (b->plan->engram_split)
		status = DS41F_THEN(ds41f_engram_split_kernels_prepare(
			b->backend, opened, &b->engram));
	status = DS41F_THEN(
		sampler_kernels_prepare(b->backend, opened, &b->sampler));
	if (b->vision_active) {
		status = DS41F_THEN(ds41f_image_routing_kernels_prepare(
			b->backend, opened, &b->image_routing));
		if (b->plan->engram_split)
			status = DS41F_THEN(
				ds41f_image_engram_split_kernel_prepare(
					b->backend, opened, &b->image_routing));
		/* the cards that embed: card 0, or every rank of a TP split with images */
		if (card == 0 || b->tp_description != NULL) {
			status = DS41F_THEN(ds41f_vision_kernels_prepare(
				b->backend, opened, arithmetic_class,
				&b->vision));
		}
	}
	/* Append wide products behind the thin table; retain the ordered/relaxed trunk selector below. */
	if ((b->slab_count > 1u || b->draft_wide_kernels) &&
	    b->plan->cards[card].layers != 0) {
		status = DS41F_THEN(linear_wide_kernels_prepare(
			b->backend, opened, b->plan->limits.linear_profile,
			b->plan->limits.linear_order, arithmetic_class,
			&b->linear));
		status = DS41F_THEN(dense_linear_wide_kernels_prepare(
			b->backend, opened, DS41F_MODULE_DENSE_LINEAR,
			arithmetic_class, &b->dense));
		/* dense_skinny_bf16 / _f32 (ds41f_tp_stage.h): the skinny products above 48 rows, their outputs a
	     * block */
		const struct ds41f_tp2_stage_plan *const stage =
			b->tp_description == NULL ||
					arithmetic_class !=
						ARITHMETIC_CLASS_SM_80 ?
				NULL :
				b->tp_description->stages[card];
		status = DS41F_THEN(dense_linear_skinny_kernel_prepare(
			b->backend, opened, DS41F_MODULE_DENSE_LINEAR,
			DENSE_BFLOAT16,
			stage == NULL ? 0u :
					stage->description.dense_skinny_bf16,
			&b->dense));
		status = DS41F_THEN(dense_linear_skinny_kernel_prepare(
			b->backend, opened, DS41F_MODULE_DENSE_LINEAR,
			DENSE_FLOAT32,
			stage == NULL ? 0u :
					stage->description.dense_skinny_f32,
			&b->dense));
		/* dense_staged (ds41f_tp_stage.h, ds41f_plan.h): the staged wide form of both types */
		status = DS41F_THEN(dense_linear_staged_kernels_prepare(
			b->backend, opened, DS41F_MODULE_DENSE_LINEAR,
			stage != NULL ? stage->description.dense_staged :
			b->tp_description == NULL &&
					arithmetic_class ==
						ARITHMETIC_CLASS_SM_80 ?
					b->plan->dense_staged :
					0u,
			&b->dense));
		if (status == DS41F_OK && products &&
		    b->dense.staged_products[DENSE_STAGED_WIDTHS - 1u] !=
			    BACKEND_NO_KERNEL)
			status = b->backend->kernel_prepare(
				opened, DS41F_MODULE_DENSE_LINEAR,
				DS41F_KERNEL_DENSE_ROUTER, DENSE_ARGUMENT_BYTES,
				&b->staged_router_kernel);
		if (b->tensor_layer != NULL || b->draft_wide_kernels)
			status = DS41F_THEN(
				linear_wide_reference_kernels_prepare(
					b->backend, opened, arithmetic_class,
					&b->linear));
	}
	/* EXL3's BF16 QKV shapes require the public wide-four entry in addition to the tuned WO-A policy.
     * Every replicated TP rank owns these target layers even when the canonical primary is rank0. */
	if (b->slab_count > 1u && arithmetic_class == ARITHMETIC_CLASS_SM_80 &&
	    ds41f_card_has_exl3(b->plan, card)) {
		status = DS41F_THEN(b->backend->kernel_prepare(
			opened, KERNEL_FILE_TRUNK_LINEAR,
			KERNEL_TRUNK_LINEAR_BFLOAT16_WIDE_STEM "4",
			TRUNK_LINEAR_BFLOAT16_ARGUMENT_BYTES,
			&b->linear.trunk_linear_bfloat16_wide
				 [DS41F_EXL3_ATTENTION_SLICE_INSTANCE_4]));
	}
	/* Retain the ordered/relaxed CMP handles after the ordinary and wide tables; a card of another class has none,
	 * also behind a CMP card (0: not prepared, kernel_is_long). */
	if (arithmetic_class != ARITHMETIC_CLASS_SM_80) {
		b->relaxed = (struct relaxed_linear_kernels){ 0 };
		b->expert = (struct expert_relaxed_kernels){ 0 };
	}
	status = arithmetic_class == ARITHMETIC_CLASS_SM_80 &&
				 b->plan->cards[card].layers != 0 &&
				 (b->slab_count > 1u || b->draft_wide_kernels ||
				  b->plan->limits.cmp_order ==
					  CMP_ORDER_RELAXED) ?
			 DS41F_THEN(relaxed_linear_kernels_prepare(
				 b->backend, opened, DS41F_MODULE_TRUNK_RELAXED,
				 arithmetic_class, &b->relaxed)) :
			 status;
	if (arithmetic_class == ARITHMETIC_CLASS_SM_80 &&
	    b->plan->cards[card].layers != 0 &&
	    ds41f_prefill_math(b, DS41F_FAST_DENSE)) {
		const uint32_t bytes = sizeof(struct ds41f_math_arguments);
		status = DS41F_THEN(b->backend->kernel_prepare(
			opened, DS41F_MATH_MODULE, DS41F_MATH_TALL, bytes,
			&b->math_tall));
		status = DS41F_THEN(b->backend->kernel_prepare(
			opened, DS41F_MATH_MODULE, DS41F_MATH_SMALL, bytes,
			&b->math_small));
		status = DS41F_THEN(b->backend->kernel_prepare(
			opened, DS41F_MATH_MODULE, DS41F_MATH_REDUCE, bytes,
			&b->math_reduce));
		status = DS41F_THEN(b->backend->kernel_prepare(
			opened, DS41F_MATH_MODULE, DS41F_MATH_EXPAND, bytes,
			&b->math_expand));
		status = DS41F_THEN(b->backend->kernel_prepare(
			opened, DS41F_MATH_MODULE, DS41F_MATH_MIX, bytes,
			&b->math_mix));
		status = DS41F_THEN(b->backend->kernel_prepare(
			opened, DS41F_MATH_MODULE, DS41F_MATH_FINISH, bytes,
			&b->math_finish));
		if (b->plan->cards[card].math_weights.byte_count != 0) {
			const uint32_t size =
				sizeof(struct ds41f_projection_arguments);
			status = DS41F_THEN(b->backend->kernel_prepare(
				opened, DS41F_MATH_MODULE, DS41F_MATH_WEIGHTS,
				size, &b->math_weights));
			status = DS41F_THEN(b->backend->kernel_prepare(
				opened, DS41F_MATH_MODULE, DS41F_MATH_VALUES,
				size, &b->math_values));
			status = DS41F_THEN(b->backend->kernel_prepare(
				opened, DS41F_MATH_MODULE, DS41F_MATH_PROJECT,
				size, &b->math_project));
		}
	}
	if (arithmetic_class == ARITHMETIC_CLASS_SM_80 &&
	    b->program_rows >= DS41F_PROMPT_ROWS &&
	    b->plan->cards[card].layers != 0) {
		const uint32_t mask = b->plan->prompt_products;
		if ((mask & DS41F_PROMPT_MIX) != 0)
			status = DS41F_THEN(b->backend->kernel_prepare(
				opened, DS41F_MODULE_DENSE_LINEAR,
				DS41F_KERNEL_DENSE_MIX, DENSE_ARGUMENT_BYTES,
				&b->mix_kernel));
		const bool tensor = b->tp_description != NULL;
		if (tensor && (mask & DS41F_PROMPT_PAIR) != 0)
			status = DS41F_THEN(b->backend->kernel_prepare(
				opened, DS41F_MODULE_TRUNK_RELAXED,
				DS41F_KERNEL_PAIR_PRODUCT,
				sizeof(struct trunk_ordered_pair_arguments),
				&b->pair_product_kernel));
		if ((mask &
		     (tensor ? DS41F_PROMPT_HALF : DS41F_PROMPT_GROUPS)) != 0) {
			status = DS41F_THEN(b->backend->kernel_prepare(
				opened, DS41F_MODULE_TRUNK_RELAXED,
				DS41F_KERNEL_GROUPS_HALF,
				TRUNK_RELAXED_BFLOAT16_ARGUMENT_BYTES,
				&b->groups_half_kernel));
			status = DS41F_THEN(b->backend->kernel_prepare(
				opened, DS41F_MODULE_TRUNK_RELAXED,
				tensor ? DS41F_KERNEL_RANK_QUERY :
					 DS41F_KERNEL_GROUPS_PRODUCT,
				TRUNK_RELAXED_BFLOAT16_ARGUMENT_BYTES,
				tensor ? &b->rank_query_kernel :
					 &b->groups_product_kernel));
			if (tensor)
				status = DS41F_THEN(b->backend->kernel_prepare(
					opened, DS41F_MODULE_TRUNK_RELAXED,
					DS41F_KERNEL_RANK_OUTPUT,
					TRUNK_RELAXED_BFLOAT16_ARGUMENT_BYTES,
					&b->rank_output_kernel));
		}
		if (b->tp_description == NULL &&
		    (mask & DS41F_PROMPT_QUERY) != 0)
			status = DS41F_THEN(b->backend->kernel_prepare(
				opened, DS41F_MODULE_TRUNK_RELAXED,
				DS41F_KERNEL_QUERY_PRODUCT,
				TRUNK_RELAXED_QUANTIZED_ARGUMENT_BYTES,
				&b->query_product_kernel));
	}
	/* --core_row_blocks=3: a chunk's dense products read and write whole words, by kernels in the same places */
	if (b->plan->core_row_joined && b->slab_count > 1u &&
	    b->plan->cards[card].core_span_rows != 0 &&
	    arithmetic_class == ARITHMETIC_CLASS_SM_80) {
		status = DS41F_THEN(relaxed_linear_words_prepare(
			b->backend, opened, DS41F_MODULE_TRUNK_RELAXED,
			&b->relaxed));
		status = DS41F_THEN(b->backend->kernel_prepare(
			opened, KERNEL_FILE_ACTIVATION_QUANTIZE,
			KERNEL_ACTIVATION_QUANTIZE_WORDS,
			ACTIVATION_QUANTIZE_ARGUMENT_BYTES,
			&b->linear.activation_quantize));
	} else if (products && b->plan->cards[card].layers != 0) {
		const bool words = b->program_rows == CHUNK_WORDS_ROWS_LEAST ||
				   b->program_rows == CHUNK_WORDS_ROWS_MOST;
		status = DS41F_THEN(b->backend->kernel_prepare(
			opened, DS41F_MODULE_TRUNK_RELAXED,
			words ? DS41F_KERNEL_PACKED_WORDS : DS41F_KERNEL_PACKED,
			TRUNK_RELAXED_BFLOAT16_ARGUMENT_BYTES,
			&b->relaxed.ordered_wide_bfloat16[RELAXED_TILE_SMALL]));
	}
	status = arithmetic_class == ARITHMETIC_CLASS_SM_80 &&
				 b->plan->cards[card].layers != 0 &&
				 (b->chunk_rows >= b->plan->expert_tile_rows ||
				  b->plan->limits.cmp_order ==
					  CMP_ORDER_RELAXED) ?
			 DS41F_THEN(expert_relaxed_kernels_prepare(
				 b->backend, opened, arithmetic_class,
				 b->plan->packing != NULL, &b->expert)) :
			 status;
	/* head_screen: the target's head, with a draft or without */
	if (card == b->plan->result_card && b->plan->head_screen != 0) {
		status = DS41F_THEN(
			ds41f_head_screen_class_check(arithmetic_class));
		status = DS41F_THEN(ds41f_head_screen_kernels_prepare(
			b->backend, opened, &b->head_screen));
	}
	if (status == DS41F_OK &&
	    (card == b->plan->result_card || b->draft_layers) &&
	    b->plan->limits.draft_positions != 0) {
		const uint32_t native_class =
			arithmetic_class == ARITHMETIC_CLASS_SM_120 ?
				ARITHMETIC_CLASS_SM_120_NATIVE :
				arithmetic_class;
		b->draft_linear = b->linear;
		b->draft_core = b->core;
		if (native_class != arithmetic_class) {
			status = experts_kernels_prepare(
				b, opened, native_class, &b->draft_linear);
			status =
				DS41F_THEN(ds41f_attention_core_kernels_prepare(
					b->backend, opened, native_class,
					&b->draft_core));
			status = b->slab_count > 1u ?
					 DS41F_THEN(linear_wide_kernels_prepare(
						 b->backend, opened,
						 b->plan->limits.linear_profile,
						 b->plan->limits.linear_order,
						 native_class,
						 &b->draft_linear)) :
					 status;
		}
		status = DS41F_THEN(ds41f_draft_kernels_prepare(
			b->backend, opened, native_class, &b->hyper, &b->router,
			&b->state, &b->draft_core, &b->draft));
		status = b->plan->draft_codes != 0 ?
				 DS41F_THEN(ds41f_draft_head_kernels_prepare(
					 b->backend, opened, &b->draft_head)) :
				 status;
		b->draft_carry_kernel = BACKEND_NO_KERNEL;
		const bool carries = b->tp_description != NULL &&
				     native_class == ARITHMETIC_CLASS_SM_80 &&
				     b->tp_description->stages[card]
					     ->description.draft_bf16_operands;
		status = carries ? DS41F_THEN(b->backend->kernel_prepare(
					   opened,
					   KERNEL_FILE_ACTIVATION_QUANTIZE,
					   KERNEL_ACTIVATION_CARRY,
					   ACTIVATION_QUANTIZE_ARGUMENT_BYTES,
					   &b->draft_carry_kernel)) :
				   status;
	}
	if (DS41F_OFFICIAL_HC_ROWS(b->plan->limits) != 0 &&
	    b->plan->cards[card].layers != 0)
		status = DS41F_THEN(ds41f_official_hc_kernels_prepare(
			b->backend, opened, &b->official_hc));
	if (b->plan->lane_hold != 0 && b->plan->cards[card].layers != 0)
		status = b->plan->borrows_images ?
				 DS41F_THEN(b->backend->kernel_prepare(
					 opened, KERNEL_FILE_FILL,
					 KERNEL_FILL_WORDS, FILL_RECORD_BYTES,
					 &b->fill)) :
				 DS41F_THEN(b->backend->kernel_prepare(
					 opened, KERNEL_FILE_HOLD, KERNEL_HOLD,
					 HOLD_RECORD_BYTES, &b->hold));
	/* Append fusions after every existing table. Chunk programs keep their piece-wide products. */
	/* tp4_v3's stage1 epoch02 fix (its engine 16:03): EXL3 tensor slabs take the site fronts too */
	const bool tensor_slab_front =
		b->tensor_layer != NULL &&
		(b->tensor_layer->exact_output_shards ||
		 ds41f_bf16_rows_layer(b->plan, b->tensor_layer->layer_index));
	if ((b->slab_count == 1u || tensor_slab_front ||
	     b->draft_sessions > 1u) &&
	    b->plan->cards[card].layers != 0) {
		status = DS41F_THEN(ds41f_site_front_kernels_prepare(
			b->backend, opened, &b->fronts));
		if (b->plan->limits.row_capacity >= STEP_WIDE_LEAST_ROWS) {
			status = DS41F_THEN(b->backend->kernel_prepare(
				opened, KERNEL_FILE_FILL, KERNEL_FILL_WORDS,
				FILL_RECORD_BYTES, &b->fill));
		}
		status = DS41F_THEN(ds41f_attention_output_kernels_prepare(
			b->backend, opened, arithmetic_class, &b->output));
		status = DS41F_THEN(ds41f_expert_join_kernels_prepare(
			b->backend, opened, arithmetic_class,
			b->plan->packing != NULL, &b->fused));
		b->draft_output = b->output;
		b->draft_fused = b->fused;
		if (card == b->plan->result_card &&
		    b->plan->limits.draft_positions != 0 &&
		    arithmetic_class == ARITHMETIC_CLASS_SM_120) {
			status = DS41F_THEN(
				ds41f_attention_output_kernels_prepare(
					b->backend, opened,
					ARITHMETIC_CLASS_SM_120_NATIVE,
					&b->draft_output));
			status = DS41F_THEN(ds41f_expert_join_kernels_prepare(
				b->backend, opened,
				ARITHMETIC_CLASS_SM_120_NATIVE,
				b->plan->packing != NULL, &b->draft_fused));
		}
	}
	if (DS41F_OFFICIAL_REFERENCE(b->plan->limits) != 0) {
		status = DS41F_THEN(ds41f_official_reference_kernels_prepare(
			b->backend, opened, arithmetic_class, &b->official));
		if (status == DS41F_OK)
			b->hyper.final_kept = b->official.final_kept;
	}
	return status;
}

/* The context and draft always use the card's native products, even while its target emulates class 80. */
void ds41f_draft_swap(struct ds41f_builder *b, bool begins)
{
	const struct linear_kernels_record linear = b->linear;
	const struct ds41f_attention_core_kernels core = b->core;
	const struct ds41f_attention_output_kernels output = b->output;
	const struct ds41f_expert_join_kernels fused = b->fused;
	b->output = b->draft_output;
	b->fused = b->draft_fused;
	b->draft_output = output;
	b->draft_fused = fused;

	b->linear = b->draft_linear;
	b->core = b->draft_core;
	b->draft_linear = linear;
	b->draft_core = core;
	/* draft_bf16_operands: the draft's quantizations carry its rows' BF16 values
	 * (activation_carry) */
	if (b->draft_carry_kernel != BACKEND_NO_KERNEL && begins) {
		b->draft_quantize_kernel = b->linear.activation_quantize;
		b->linear.activation_quantize = b->draft_carry_kernel;
	} else if (b->draft_carry_kernel != BACKEND_NO_KERNEL) {
		b->draft_linear.activation_quantize = b->draft_quantize_kernel;
	}
	const uint32_t target_class = b->descriptions[b->card].arithmetic_class;
	b->arithmetic_class = begins && target_class ==
						      ARITHMETIC_CLASS_SM_120 ?
				      ARITHMETIC_CLASS_SM_120_NATIVE :
				      target_class;
}

/* The card's next count launches; NULL past its part, which plan_is_valid rules out (a prepare refuses NULL). */
struct kernel_launch *ds41f_slots(struct ds41f_builder *b, uint32_t count)
{
	struct program_card_record *const card = &b->made->cards[b->card];
	const bool fits = card->launch_count + count <=
			  b->launch_capacity[b->card];
	card->launch_count += fits ? count : 0;
	return fits ? b->launches[b->card] + (card->launch_count - count) :
		      NULL;
}
