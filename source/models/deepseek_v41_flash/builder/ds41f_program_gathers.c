/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_program_gathers.c: dense slots, exchange phases, gathers, cone bounds, pool gathers, TP completion.
 *
 *
 */
#include "common/checked_size.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/tensors/ds41f_tensors.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_layer.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_program.h"
#include "models/model_registry.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_sum_fast_records.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_sum_card.h"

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
#include "models/deepseek_v41_flash/vision/ds41f_image_routing.h"
#include "models/deepseek_v41_flash/moe/ds41f_router.h"
#include "engine/library/block_scaled_linear/relaxed_linear.h"
#include "engine/library/sampling/sampler.h"
#include "engine/library/sampling/sampler_shard_records.h"
#include "models/deepseek_v41_flash/hyper_connection/ds41f_site_front.h"
#include "engine/library/tensor_parallel/tp_join.h"
#include "engine/library/moe/ep_filter.h"
#include "engine/library/rings/exact_ring.h"
#include "engine/library/wire_codecs/quantized_wire_records.h"
#include "engine/library/tensor_parallel/tp_exchange.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_exchange_phases.h"
#include "engine/library/collectives/ordered_push_parallel.h"
#include "engine/library/prepare_checks.h"

#include "ds41f_builder.h"
#include "ds41f_program_internal.h"
#include "engine/engram/engram.h"

/* exact_dense: rank r's owner-major slot of the gather input, rows of `width` bfloat16 values. */
struct linear_range ds41f_dense_slot(const struct ds41f_builder *b,
				     uint32_t width)
{
	const uint64_t bytes =
		(uint64_t)b->rows * width * LINEAR_BFLOAT16_BYTES;
	return (struct linear_range){ b->tensor_layer->dense_input.byte_offset +
					      b->tensor_layer->rank * bytes,
				      bytes };
}

/* exact_dense: every rank's slot of `width` columns gathered into the row-major output of width x ranks columns. */
MUST_CHECK result_status ds41f_dense_gather(struct ds41f_builder *b,
					    uint32_t site, uint32_t width,
					    struct linear_range output)
{
	const struct ds41f_tp2_layer_plan *const tensor = b->tensor_layer;
	const uint32_t bytes =
		b->rows * width * tensor->rank_count * LINEAR_BFLOAT16_BYTES;
	const struct linear_range input = { tensor->dense_input.byte_offset,
					    bytes };
	return ds41f_exact_gather_bank(b, site,
				       tensor->dense_ring_offsets[site],
				       tensor->dense_ring_bank_bytes[site], 0,
				       input, output, bytes, b->rows);
}

/* exact_dense, more than 8 rows (a chunked step's piece): the rank's own outputs [rows][width] behind the slot region
 * of the thin gathers (that region the guard below the virtual bases). */
#define DENSE_SLOT_REGION_BYTES                             \
	((uint64_t)LINEAR_MAXIMUM_ROWS * DS41F_WIDEST_ROW * \
	 LINEAR_BFLOAT16_BYTES)
struct linear_range ds41f_dense_own(const struct ds41f_builder *b,
				    uint32_t width)
{
	return (struct linear_range){ b->tensor_layer->dense_input.byte_offset +
					      DENSE_SLOT_REGION_BYTES,
				      (uint64_t)b->rows * width *
					      LINEAR_BFLOAT16_BYTES };
}

/* exact_dense, a piece: each slab of 8 rows (the last its remaining rows) gathered from every rank's own outputs into
 * its rows of the row-major output. A rank reads only its own range of a gather's owner-major input, so its input
 * base is its slab's own rows less its owner prefix (inside the slot region's guard). */
MUST_CHECK result_status ds41f_dense_gather_slabs(struct ds41f_builder *b,
						  uint32_t site, uint32_t width,
						  struct linear_range output)
{
	const struct ds41f_tp2_layer_plan *const tensor = b->tensor_layer;
	const uint32_t rows = b->rows;
	const uint64_t own_row = (uint64_t)width * LINEAR_BFLOAT16_BYTES;
	const struct linear_range own = ds41f_dense_own(b, width);
	if ((uint64_t)tensor->rank * LINEAR_MAXIMUM_ROWS * own_row >
		    DENSE_SLOT_REGION_BYTES ||
	    output.byte_count < (uint64_t)rows * own_row * tensor->rank_count)
		return STATUS_INVALID_ARGUMENT;
	result_status status = DS41F_OK;
	for (uint32_t at = 0; at < rows && status == DS41F_OK;
	     at += LINEAR_MAXIMUM_ROWS) {
		const uint32_t count = rows - at < LINEAR_MAXIMUM_ROWS ?
					       rows - at :
					       LINEAR_MAXIMUM_ROWS;
		const uint32_t bytes =
			(uint32_t)(count * own_row * tensor->rank_count);
		const struct linear_range input = {
			own.byte_offset + at * own_row -
				(uint64_t)tensor->rank * count * own_row,
			bytes
		};
		const struct linear_range into = {
			output.byte_offset + at * own_row * tensor->rank_count,
			bytes
		};
		b->rows = count; /* a gather's bank is its slab's */
		status = ds41f_exact_gather_bank(
			b, site, tensor->dense_ring_offsets[site],
			tensor->dense_ring_bank_bytes[site], 0, input, into,
			bytes, count);
	}
	b->rows = rows;
	return status;
}

/* Local product rounding is part of the relaxed TP contract. The unchanged post reads a complete BF16
 * result. */
/* The sums' phase of the layer (tp_exchange_records.h): 8 l + 2, and 8 l + 4 in split_overlap's second half; its
 * pipeline's gathers below and between them, each on the channel no other exchange uses beside it: the index gathers
 * (half A: attention site, half B: FFN site), the router's of half A (FFN site, beside half B's attention sums) and of
 * half B (attention site, beside half A's FFN sums). */
#define SUMS_PHASE 2u
/* split_overlap's second half: its sums so many phases on (8 l + 2 + 2 h) */
#define SUMS_HALF_PHASES 2u
#define GATHER_ROUTER_FIRST_PHASE 1u
#define GATHER_ROUTER_SECOND_PHASE 5u
/* pool_gather's of a half, at the layer before's phase 6 (behind its channel's sums and router gather, ahead of this
 * layer's index gather): half A on the attention site's channel (beside B's FFN sums of the layer before), half B on
 * the FFN site's (beside A's attention sums) */
#define GATHER_POOL_PHASE 6u
static uint32_t exchange_phase(const struct ds41f_builder *b)
{
	return DS41F_TP_EXCHANGE_LAYER_PHASES * b->tensor_layer->layer_index +
	       SUMS_PHASE +
	       (b->half_view_first != 0 &&
				b->chunk_view == b->half_view_first + 1u ?
			SUMS_HALF_PHASES :
			0u);
}

/* An exchange's copies in their order (tp_exchange_copies_prepare), then the launch behind them, which joins those that
 * ran beside one another. */
#define EXCHANGE_MOST_COPIES (2u * DS41F_TP4_RANKS) /* two ranges */
MUST_CHECK static result_status
copies_put(struct ds41f_builder *b,
	   const struct ordered_push_arguments *arguments,
	   const struct tp_exchange_range *ranges, uint32_t range_count,
	   bool is_forked, struct kernel_launch *behind)
{
	struct kernel_launch copies[EXCHANGE_MOST_COPIES];
	uint32_t count = 0;
	result_status status = tp_exchange_copies_prepare(
		arguments, ranges, range_count, is_forked, EXCHANGE_MOST_COPIES,
		copies, &count);
	for (uint32_t index = 0; index < count && status == DS41F_OK; index++)
		status = ds41f_put(b, &copies[index]);
	behind->branch = is_forked && count > 1u ? LAUNCH_JOIN : LAUNCH_CHAIN;
	return DS41F_THEN(ds41f_put(b, behind));
}

/* split_overlap's pipeline sums by copy engines (direct routes, four ranks, BF16) on both sites' channels. */
bool ds41f_copies_apply(const struct ds41f_builder *b)
{
	const struct ds41f_tp2_layer_plan *const tensor = b->tensor_layer;
	bool apply = tensor != NULL &&
		     tensor->split_overlap >= DS41F_SPLIT_PIPELINE &&
		     tensor->shared_channels && !b->tensor_local_stub &&
		     !tensor->parallel_publish &&
		     tensor->wide_exchange >= DS41F_TP_EXCHANGE_CE_OWNER_SUMS &&
		     tensor->rank_count == DS41F_TP4_RANKS;
	for (uint32_t site = 0; site < DS41F_TP2_SITES && apply; site++)
		apply = tensor->collectives[site].arguments.incoming_host_mask ==
				0 &&
			tensor->collectives[site].arguments.payload_format ==
				ORDERED_PUSH_BF16;
	return apply;
}

/* Keep the tail's pool products, index scans and router local. At 192 rows a
 * quarter would take only 48 rows and could select a different product form. */
bool ds41f_gathers_apply(const struct ds41f_builder *b)
{
	return !b->split_tail && b->half_view_first != 0 &&
	       b->chunk_view >= b->half_view_first &&
	       b->chunk_rows % (DS41F_TP4_RANKS * LINEAR_MAXIMUM_ROWS) == 0 &&
	       ds41f_copies_apply(b);
}

/* tp_exchange.h's wide form: its launches in their order */
enum wide_exchange_launch {
	WIDE_EXCHANGE_PUBLISH,
	WIDE_EXCHANGE_READY,
	WIDE_EXCHANGE_SUM,
	WIDE_EXCHANGE_DONE
};

/* tp_exchange_wide_prepare, its launches at the stage's --tp_exchange_priority */
MUST_CHECK static result_status
wide_prepare(const struct ds41f_builder *b,
	     const struct ordered_push_description *description, uint32_t phase,
	     const uint32_t kernels[TP_EXCHANGE_WIDE_LAUNCHES], uint32_t form,
	     struct kernel_launch launches_out[TP_EXCHANGE_WIDE_LAUNCHES])
{
	const result_status status = tp_exchange_wide_prepare(
		description, phase, DS41F_TP_EXCHANGE_PHASES, DS41F_HIDDEN,
		kernels, form, launches_out);
	for (uint32_t index = 0;
	     status == DS41F_OK && index < TP_EXCHANGE_WIDE_LAUNCHES; index++)
		launches_out[index].priority =
			b->tensor_layer->exchange_priority;
	return status;
}

/* A gather of the selected half's rows: each range's copies to every peer (on the main run: no fork beside a split
 * part's), then READY and DONE on the site's channel at exchange phase `phase` (tp_exchange_records.h: 8 l + p): every
 * rank holds every rank's rows. */
MUST_CHECK result_status
ds41f_rows_gather(struct ds41f_builder *b, uint32_t site, uint32_t phase,
		  const struct tp_exchange_range *ranges, uint32_t range_count)
{
	const struct ds41f_tp2_layer_plan *const tensor = b->tensor_layer;
	struct ordered_push_description collective = tensor->collectives[site];
	struct ordered_push_arguments *const arguments = &collective.arguments;
	arguments->element_count = b->rows * DS41F_HIDDEN;
	arguments->step_offset = DS41F_ARRAY(STEP).byte_offset;
	struct kernel_launch wide[TP_EXCHANGE_WIDE_LAUNCHES];
	result_status status =
		wide_prepare(b, &collective, phase, b->tensor_ce_kernels,
			     TP_EXCHANGE_FORM_CE_OWNER_SUMS, wide);
	status = DS41F_THEN(copies_put(b, arguments, ranges, range_count, false,
				       &wide[WIDE_EXCHANGE_READY]));
	return DS41F_THEN(ds41f_put(b, &wide[WIDE_EXCHANGE_DONE]));
}

/* The first row whose output the decoder layer may need. Ordinary whole granules lie before a
 * tail (full_cone_behind). A padded program has at most program_full_padding
 * inactive rows at the right. Its checkpoint can precede the draw by
 * a partial pool group, even after an odd front. Window preparation stays in place. */
static uint32_t cone_first_row(const struct ds41f_builder *b, uint32_t layer)
{
	if (b->tp_description == NULL || b->tensor_layer == NULL ||
	    b->made->program.kind != PROGRAM_FULL ||
	    layer < DS41F_DECODER_FIRST_LAYER || layer >= DS41F_LAYERS ||
	    b->made->program.pair_first != 0 ||
	    b->program_rows < STEP_FULL_GRANULE_ROWS ||
	    b->program_rows % STEP_FULL_GRANULE_ROWS != 0 ||
	    b->half_view_first == 0)
		return 0;
	if (b->made->program.guarded.layers != 0)
		return program_cone_first(b->made->program.guarded,
					  layer - DS41F_DECODER_FIRST_LAYER);
	const uint32_t behind =
		b->tp_description->stages[b->card]->description.full_cone_behind;
	if (behind == 0)
		return 0;
	const uint32_t end =
		b->made->program.padded_full ?
			b->program_rows -
				program_full_padding(
					b->program_rows,
					b->made->program.fitted_padding) -
				(DS41F_POOLED_RATIO - 1u) :
			b->program_rows - 1u + behind;
	const uint32_t reach =
		(DS41F_LAYERS - 1u - layer) * DS41F_WINDOW_BEHIND;
	return end > reach ? end - reach : 0u;
}

bool ds41f_half_dead(const struct ds41f_builder *b, uint32_t layer,
		     uint32_t half)
{
	const uint32_t first_end =
		b->made->program.padded_full &&
				b->program_rows > STEP_HALF_MOST_ROWS &&
				layer >= DS41F_DECODER_FIRST_LAYER ?
			b->program_rows - ds41f_upper_rows(b->program_rows) /
						  DS41F_HALF_VIEWS :
			b->half_rows;
	return half <= 1u && b->half_view_first != 0 &&
	       cone_first_row(b, layer) >=
		       (half == 0 ? first_end : b->program_rows);
}

/* prefill_dead_halves 2: the first live row relative to this half. */
static uint32_t live_first_row(const struct ds41f_builder *b)
{
	if (b->tensor_layer == NULL || b->tp_description == NULL ||
	    !b->tp_description->stages[b->card]->description.dead_rows_trimmed ||
	    b->chunk_view < b->half_view_first)
		return 0;
	const uint32_t first = cone_first_row(b, b->tensor_layer->layer_index);
	if (first <= b->first_row)
		return 0;
	const uint32_t count = first - b->first_row;
	return count < b->rows ? count : b->rows;
}

/* The selected half of split_overlap's chunk: 0 (A) or 1 (B); CHUNK_HALVES without one selected. */
uint32_t ds41f_selected_half(const struct ds41f_builder *b)
{
	return b->half_view_first != 0 && b->chunk_view >= b->half_view_first ?
		       b->chunk_view - b->half_view_first :
		       DS41F_CHUNK_HALVES;
}

/* pool_gather (ds41f_tp_stage.h) applies to the selected half: split_overlap's pipeline's gathers, its whole rows
 * selected (one piece). */
bool ds41f_pool_gather_applies(const struct ds41f_builder *b)
{
	return b->tensor_layer != NULL && b->tp_description != NULL &&
	       b->tensor_layer->layer_index != 0 &&
	       b->tp_description->stages[b->card]->description.pool_gather &&
	       ds41f_gathers_apply(b) && b->first_row == b->chunk_first &&
	       b->rows == b->chunk_rows;
}

/* pool_gather: rows first .. first + rows of the compressor's products (wkv packed at kv_row_bytes, wgate's scores)
 * gathered from the ranks that computed them (gather_share's parts). */
MUST_CHECK result_status ds41f_pool_rows_gather(struct ds41f_builder *b,
						uint64_t kv_row_bytes,
						uint32_t first, uint32_t rows,
						bool scores)
{
	const struct ds41f_tp2_layer_plan *const tensor = b->tensor_layer;
	static const enum ds41f_array arrays[] = {
		DS41F_ARRAY_COMPRESSOR_KV, DS41F_ARRAY_COMPRESSOR_SCORE
	};
	struct tp_exchange_range ranges[sizeof(arrays) / sizeof(arrays[0])] = {
		0
	};
	for (uint32_t range = 0; range < sizeof(arrays) / sizeof(arrays[0]);
	     range++) {
		const uint64_t row_bytes =
			range == 0 ? kv_row_bytes :
				     ds41f_array_bytes[arrays[range]].row_bytes;
		const uint64_t into = (uint64_t)first * row_bytes;
		for (uint32_t rank = 0; rank < DS41F_TP4_RANKS; rank++) {
			const uint32_t card =
				tensor->card - tensor->rank + rank;
			ranges[range].source[rank] =
				b->plan->cards[b->card]
					.array_offset[arrays[range]] +
				into;
			ranges[range].destination[rank] =
				b->tp_description->views[card]
					->cards[card]
					.array_offset[arrays[range]] +
				into;
			ranges[range].byte_count[rank] =
				rank != tensor->rank && (range == 0 || scores) ?
					(uint64_t)rows * row_bytes :
					0u;
		}
	}
	const bool second = b->chunk_view == b->half_view_first + 1u;
	return ds41f_rows_gather(b, second ? 1u : 0u,
				 DS41F_TP_EXCHANGE_LAYER_PHASES *
						 (tensor->layer_index - 1u) +
					 GATHER_POOL_PHASE,
				 ranges, sizeof(arrays) / sizeof(arrays[0]));
}

/* A copy-engine form's exchange at a site: from skipped[d] bytes of it on, quarter d of the BF16 rows at source copied
 * into rank d's inbox for this rank (slot 0, tp_exchange.h), READY, the rank's own quarter summed into its output array
 * and copied, from its skipped bytes on, into every other rank's, DONE. A quarter skipped whole copies nothing. */
MUST_CHECK static result_status
quarters_exchange(struct ds41f_builder *b, uint32_t site,
		  const struct ordered_push_arguments *arguments,
		  uint64_t source, uint64_t quarter,
		  const uint64_t skipped[DS41F_TP4_RANKS],
		  struct kernel_launch wide[TP_EXCHANGE_WIDE_LAUNCHES])
{
	const uint32_t own = b->tensor_layer->rank;
	const uint64_t summed =
		arguments->output_offset + own * quarter + skipped[own];
	struct tp_exchange_range inboxes = { 0 }, outputs = { 0 };
	for (uint32_t rank = 0; rank < DS41F_TP4_RANKS; rank++) {
		const uint64_t region =
			rank == own ? arguments->region_offset :
				      b->tensor_layer->peer_regions[site][rank];
		const uint64_t at = rank * quarter + skipped[rank];
		inboxes.source[rank] = source + at;
		inboxes.destination[rank] =
			region + arguments->inbox_offset +
			(uint64_t)own * arguments->inbox_rank_stride + at;
		inboxes.byte_count[rank] = quarter - skipped[rank];
		outputs.source[rank] = arguments->region_offset + summed;
		outputs.destination[rank] = region + summed;
		outputs.byte_count[rank] = rank == own ? 0u :
							 quarter - skipped[own];
	}
	result_status status = copies_put(b, arguments, &inboxes, 1u, true,
					  &wide[WIDE_EXCHANGE_READY]);
	status = DS41F_THEN(ds41f_put(b, &wide[WIDE_EXCHANGE_SUM]));
	return DS41F_THEN(copies_put(b, arguments, &outputs, 1u, true,
				     &wide[WIDE_EXCHANGE_DONE]));
}

/* Bit 32 rounds both trips, only after the merged front. Slot zero is
 * already sized for BF16. Pack into its output until READY ensures that
 * every sender has finished reading it. Each owner can then replace its
 * own quarter. DONE still precedes all reads of completed quarters. */
static bool packed_upper(const struct ds41f_builder *b)
{
	return b->made->program.padded_full &&
	       b->tensor_layer->layer_index >= DS41F_DECODER_FIRST_LAYER &&
	       (b->plan->prefill_fast_math & DS41F_FAST_UPPER) != 0;
}

MUST_CHECK static result_status
upper_exchange(struct ds41f_builder *b, uint32_t site,
	       const struct ordered_push_arguments *arguments, uint64_t source,
	       struct linear_range values,
	       const uint64_t skipped[DS41F_TP4_RANKS],
	       struct kernel_launch wide[TP_EXCHANGE_WIDE_LAUNCHES], bool ring)
{
	const uint64_t output =
		arguments->region_offset + arguments->output_offset;
	const uint32_t rank = b->tensor_layer->rank;
	const uint32_t quarter = b->rows / DS41F_TP4_RANKS;
	const uint32_t blocks = DS41F_SUM_ROW_BYTES / DS41F_SUM_VECTOR_BYTES /
				DS41F_SUM_THREADS;
	const uint32_t live = live_first_row(b);
	const uint64_t bytes =
		(uint64_t)b->rows * (uint64_t)DS41F_SUM_ROW_BYTES;
	if (b->rows % TP2_JOIN_RING_SLAB_ROWS != 0 || live >= b->rows ||
	    bytes > b->arena || bytes > values.byte_count ||
	    output > b->arena - bytes || source > b->arena - bytes ||
	    values.byte_offset > b->arena - bytes ||
	    (source < output ? output - source : source - output) < bytes ||
	    (values.byte_offset < output ? output - values.byte_offset :
					   values.byte_offset - output) < bytes)
		return STATUS_INVALID_ARGUMENT;
	uint64_t offsets[DS41F_TP4_RANKS];
	for (uint32_t j = 0; j < DS41F_TP4_RANKS; j++)
		offsets[j] = skipped[j] / (uint64_t)DS41F_SUM_ROW_BYTES *
			     DS41F_SUM_CODE_BYTES;
	const uint32_t skip =
		(uint32_t)(skipped[rank] / (uint64_t)DS41F_SUM_ROW_BYTES);
	const struct ds41f_sum_pack_arguments pack = { source, output, 1u, 0u };
	const struct ds41f_upper_arguments fold = {
		.input = arguments->region_offset + arguments->inbox_offset,
		.output = output,
		.stride = arguments->inbox_rank_stride,
		.first = rank * quarter + skip,
		.rows = quarter - skip,
		.rank = rank,
		.ring = ring
	};
	const struct ds41f_upper_arguments expand = {
		.input = output,
		.output = values.byte_offset,
		.first = live,
		.rows = b->rows,
		.ring = ring
	};
	struct kernel_launch launch;
	prepare_launch_fill(&launch, b->upper_pack, b->rows * blocks, 1u,
			    DS41F_SUM_THREADS, 0u, &pack, sizeof(pack));
	result_status status = ds41f_put(b, &launch);
	prepare_launch_fill(&wide[WIDE_EXCHANGE_SUM], b->upper_fold,
			    fold.rows == 0 ? 1u : fold.rows * blocks, 1u,
			    DS41F_SUM_THREADS, 0u, &fold, sizeof(fold));
	wide[WIDE_EXCHANGE_SUM].priority = b->tensor_layer->exchange_priority;
	status = DS41F_THEN(quarters_exchange(b, site, arguments, output,
					      quarter * DS41F_SUM_CODE_BYTES,
					      offsets, wide));
	prepare_launch_fill(&launch, b->upper_expand, (b->rows - live) * blocks,
			    1u, DS41F_SUM_THREADS, 0u, &expand, sizeof(expand));
	return DS41F_THEN(ds41f_put(b, &launch));
}

/* wide_exchange CE_OWNER_SUMS, the attention site (no routed sums: the BF16 values are the push's payload
 * as they
 * are): rank d's quarter of the piece's prepared rows copied into every rank's inbox for it (slot 0, tp_exchange.h),
 * READY, the rank's quarter summed into its output array, that quarter copied into every other rank's output array,
 * DONE, and the BF16 rows copied back into values: the owner sums' bits, the bytes moved by copy
 * engines. */
MUST_CHECK static result_status tensor_complete_ce(struct ds41f_builder *b,
						   uint32_t site,
						   struct linear_range values)
{
	const struct ds41f_tp2_layer_plan *const tensor = b->tensor_layer;
	struct ordered_push_description collective = tensor->collectives[site];
	struct ordered_push_arguments *const arguments = &collective.arguments;
	arguments->element_count = b->rows * DS41F_HIDDEN;
	arguments->step_offset = b->view != 0 ? DS41F_ARRAY(STEP).byte_offset :
						arguments->step_offset;
	if (b->sum != NULL)
		return ds41f_sum_exchange(b, values.byte_offset,
					  DS41F_ARRAY(HIDDEN).byte_offset,
					  false);
	const uint64_t quarter = (uint64_t)b->rows / DS41F_TP4_RANKS *
				 DS41F_HIDDEN * LINEAR_BFLOAT16_BYTES;
	struct kernel_launch wide[TP_EXCHANGE_WIDE_LAUNCHES];
	result_status status = wide_prepare(b, &collective, exchange_phase(b),
					    b->tensor_ce_kernels,
					    TP_EXCHANGE_FORM_CE_OWNER_SUMS,
					    wide);
	/* dead_rows_trimmed: each quarter's rows from the half's first live one (live_first_row: a quarter of none
     * copies nothing; the side runs over the copies that remain) */
	const uint32_t live = live_first_row(b),
		       quarter_rows = b->rows / DS41F_TP4_RANKS;
	uint64_t skipped[DS41F_TP4_RANKS];
	for (uint32_t rank = 0; rank < DS41F_TP4_RANKS; rank++) {
		const uint32_t first = rank * quarter_rows;
		skipped[rank] = (uint64_t)(live <= first ? 0u :
					   live - first < quarter_rows ?
							   live - first :
							   quarter_rows) *
				DS41F_HIDDEN * LINEAR_BFLOAT16_BYTES;
	}
	if (packed_upper(b))
		return DS41F_THEN(upper_exchange(b, site, arguments,
						 values.byte_offset, values,
						 skipped, wide, false));
	status = DS41F_THEN(quarters_exchange(b, site, arguments,
					      values.byte_offset, quarter,
					      skipped, wide));
	const struct tp2_join_description back = {
		.source = { arguments->region_offset + arguments->output_offset,
			    quarter * DS41F_TP4_RANKS },
		.output = values,
		.width = DS41F_HIDDEN,
		.row_count = b->rows,
		.source_row_stride = DS41F_HIDDEN,
		.output_row_stride = DS41F_HIDDEN,
		.operation = TP2_JOIN_BFLOAT16_COPY
	};
	return DS41F_THEN(tp2_join_prepare(
		&back, b->arena, b->tensor_join_kernel, ds41f_slots(b, 1)));
}

/* wide_exchange CE_RINGS, the FFN site of a piece of more than 8 rows: values plus the routed sums rounded to
 * BF16
 * into the collective's input array in the ring's owner-major order (tp2_join's RING_PACK), each rank's segment d
 * copied into rank d's inbox (slot 0), READY, the rank's segment added in the ring's order into its output array,
 * copied into the other ranks' output arrays, DONE, and the rows unpacked back into values: each slab's
 * BF16 ring
 * sum, the same bits, the bytes moved by copy engines. */
MUST_CHECK result_status ds41f_tensor_complete_ce_rings(
	struct ds41f_builder *b, uint32_t site, struct linear_range values,
	struct linear_range routed)
{
	const struct ds41f_tp2_layer_plan *const tensor = b->tensor_layer;
	struct ordered_push_description collective = tensor->collectives[site];
	struct ordered_push_arguments *const arguments = &collective.arguments;
	arguments->element_count = b->rows * DS41F_HIDDEN;
	arguments->step_offset = b->view != 0 ? DS41F_ARRAY(STEP).byte_offset :
						arguments->step_offset;
	const uint64_t segment = (uint64_t)b->rows * DS41F_HIDDEN /
				 DS41F_TP4_RANKS * LINEAR_BFLOAT16_BYTES;
	const uint64_t staging =
		arguments->region_offset + arguments->input_offset;
	const uint64_t output =
		arguments->region_offset + arguments->output_offset;
	struct kernel_launch wide[TP_EXCHANGE_WIDE_LAUNCHES];
	result_status status =
		b->sum != NULL ?
			DS41F_OK :
			wide_prepare(b, &collective, exchange_phase(b),
				     b->tensor_ce_ring_kernels,
				     TP_EXCHANGE_FORM_CE_OWNER_RING_SUMS, wide);
	if (b->sum != NULL && b->sum->shared) {
		if (routed.byte_count !=
		    (uint64_t)b->rows * DS41F_HIDDEN * sizeof(float))
			return STATUS_INVALID_ARGUMENT;
		return DS41F_THEN(ds41f_sum_exchange(
			b, routed.byte_offset, DS41F_ARRAY(HIDDEN).byte_offset,
			true));
	}
	const struct tp2_join_description pack = {
		.source = values,
		.routed_sums = routed,
		.output = { staging, segment * DS41F_TP4_RANKS },
		.width = DS41F_HIDDEN,
		.row_count = b->rows,
		.source_row_stride = DS41F_HIDDEN,
		.routed_row_stride = routed.byte_count == 0 ? 0 : DS41F_HIDDEN,
		.output_row_stride = DS41F_HIDDEN,
		.operation = b->sum != NULL ?
				     TP2_JOIN_BFLOAT16_SUM_TO_BFLOAT16 :
				     TP2_JOIN_RING_PACK
	};
	status = DS41F_THEN(tp2_join_prepare(
		&pack, b->arena, b->tensor_join_kernel, ds41f_slots(b, 1)));
	if (b->sum != NULL)
		return DS41F_THEN(ds41f_sum_exchange(
			b, staging, DS41F_ARRAY(HIDDEN).byte_offset, true));
	/* dead_rows_trimmed: each segment's slabs from the one of the half's first live row on (live_first_row) */
	const uint64_t dead =
		(uint64_t)(live_first_row(b) / TP2_JOIN_RING_SLAB_ROWS) *
		TP2_JOIN_RING_SLAB_ROWS * DS41F_HIDDEN / DS41F_TP4_RANKS *
		LINEAR_BFLOAT16_BYTES;
	if (dead >= segment)
		return STATUS_INVALID_ARGUMENT; /* a half of no live row leaves its sums (half_dead) */
	const uint64_t skipped[DS41F_TP4_RANKS] = { dead, dead, dead, dead };
	if (packed_upper(b))
		return DS41F_THEN(upper_exchange(b, site, arguments, staging,
						 values, skipped, wide, true));
	status = DS41F_THEN(quarters_exchange(b, site, arguments, staging,
					      segment, skipped, wide));
	const struct tp2_join_description unpack = {
		.source = { output, segment * DS41F_TP4_RANKS },
		.output = values,
		.width = DS41F_HIDDEN,
		.row_count = b->rows,
		.source_row_stride = DS41F_HIDDEN,
		.output_row_stride = DS41F_HIDDEN,
		.operation = TP2_JOIN_RING_UNPACK
	};
	return DS41F_THEN(tp2_join_prepare(
		&unpack, b->arena, b->tensor_join_kernel, ds41f_slots(b, 1)));
}

/* The joins' step block: its sequence picks the parity slot, so a region of one slot (parity_stride 0:
 * compact_scratch, ds41f_tp_stage.h) takes none */
static struct linear_range
collective_step(const struct ds41f_builder *b,
		const struct ordered_push_arguments *arguments)
{
	struct linear_range step = { 0 };
	if (arguments->parity_stride != 0) {
		step.byte_offset = DS41F_ARRAY(STEP).byte_offset;
		step.byte_count = STEP_BLOCK_BYTES_VALUE;
	}
	return step;
}

MUST_CHECK result_status ds41f_tensor_complete(struct ds41f_builder *b,
					       uint32_t site,
					       struct linear_range values,
					       struct linear_range routed)
{
	struct ordered_push_description collective =
		b->tensor_layer->collectives[site];
	struct ordered_push_arguments *const arguments = &collective.arguments;
	arguments->element_count = b->rows * DS41F_HIDDEN;
	const uint64_t bytes =
		(uint64_t)arguments->element_count * sizeof(float);
	const struct linear_range step = collective_step(b, arguments);
	const struct linear_range input = { arguments->region_offset +
						    arguments->input_offset,
					    arguments->parity_stride + bytes };
	const struct linear_range output = { arguments->region_offset +
						     arguments->output_offset,
					     arguments->parity_stride + bytes };
	/* Reuse the prepared owner exchange and its separate READY/DONE protocol. Its BF16 publisher
	 * rounds each
     * rank's partial once; the owner adds in FP32 rank order and rounds the result once. Drafts and FULL/WIDE
     * chunks retain their collectives; prompt tails using THIN/BATCH share the new sums. This changes target bits. */
	const bool round_once = !b->reads_draft_step &&
				b->tp_description != NULL &&
				b->tp_description->stages[b->card]
					->description.decode_round_once &&
				(b->made->program.kind == PROGRAM_THIN ||
				 b->made->program.kind == PROGRAM_BATCH);
	if (round_once &&
	    (!b->tensor_layer->bf16_ring ||
	     b->tensor_layer->rank_count != DS41F_TP4_RANKS ||
	     !b->tensor_layer->shared_channels ||
	     b->tensor_layer->parallel_publish || b->tensor_local_stub ||
	     b->tensor_layer->wide_exchange < DS41F_TP_EXCHANGE_OWNER_SUMS ||
	     arguments->payload_format != ORDERED_PUSH_BF16 ||
	     arguments->incoming_host_mask != 0))
		return STATUS_UNSUPPORTED;
	if (!round_once && b->tensor_layer->bf16_ring &&
	    b->rows <= b->tensor_layer->ring_rows) {
		/* the BF16 ring: values plus the routed sums added and rounded in one pass into the
		 * packed rows (the
         * bits of the FP32 publish and the round it replaces), then the ring's BF16 sum back into values;
         * with no
         * routed sums (the attention site, or an FFN site whose combine added them: shared_sum) the values are those
         * rows already: the ring sums them in place (launches_untrimmed) */
		if (routed.byte_count == 0 &&
		    !b->tensor_layer->launches_untrimmed)
			return ds41f_exact_gather(b, site, values, values,
						  b->rows * DS41F_HIDDEN *
							  LINEAR_BFLOAT16_BYTES,
						  b->rows);
		const struct linear_range packed =
			b->tensor_layer->exact_hidden;
		const struct tp2_join_description sum = {
			.source = values,
			.routed_sums = routed,
			.output = packed,
			.width = DS41F_HIDDEN,
			.row_count = b->rows,
			.source_row_stride = DS41F_HIDDEN,
			.routed_row_stride =
				routed.byte_count == 0 ? 0 : DS41F_HIDDEN,
			.output_row_stride = DS41F_HIDDEN,
			.operation = TP2_JOIN_BFLOAT16_SUM_TO_BFLOAT16
		};
		const result_status summed =
			tp2_join_prepare(&sum, b->arena, b->tensor_join_kernel,
					 ds41f_slots(b, 1));
		return summed != DS41F_OK ?
			       summed :
			       ds41f_exact_gather(b, site, packed, values,
						  b->rows * DS41F_HIDDEN *
							  LINEAR_BFLOAT16_BYTES,
						  b->rows);
	}
	/* CE_OWNER_SUMS: the attention site's piece of whole quarters by copy engines (direct routes) */
	if (!round_once && b->tensor_layer->shared_channels &&
	    b->tensor_layer->wide_exchange >= DS41F_TP_EXCHANGE_CE_OWNER_SUMS &&
	    b->rows > LINEAR_MAXIMUM_ROWS && !b->tensor_local_stub &&
	    !b->tensor_layer->parallel_publish && routed.byte_count == 0 &&
	    arguments->incoming_host_mask == 0 &&
	    b->tensor_layer->rank_count == DS41F_TP4_RANKS &&
	    b->rows % DS41F_TP4_RANKS == 0 &&
	    arguments->payload_format == ORDERED_PUSH_BF16)
		return tensor_complete_ce(b, site, values);
	struct tp2_join_description description = {
		.source = values,
		.routed_sums = routed,
		.output = input,
		.step = step,
		.output_slot_stride = arguments->parity_stride,
		.width = DS41F_HIDDEN,
		.row_count = b->rows,
		.source_row_stride = DS41F_HIDDEN,
		.routed_row_stride = routed.byte_count == 0 ? 0 : DS41F_HIDDEN,
		.output_row_stride = DS41F_HIDDEN,
		.operation = TP2_JOIN_BFLOAT16_TO_FLOAT32
	};
	result_status status = tp2_join_prepare(&description, b->arena,
						b->tensor_join_kernel,
						ds41f_slots(b, 1));
	const bool wide = b->tensor_layer->shared_channels &&
			  b->tensor_layer->wide_exchange != 0 &&
			  (round_once || b->rows > LINEAR_MAXIMUM_ROWS) &&
			  !b->tensor_local_stub &&
			  !b->tensor_layer->parallel_publish;
	/* owner sums need direct routes (tp_exchange.h): a host route keeps the push, the same bits */
	const bool owner_sums = wide &&
				b->tensor_layer->wide_exchange >=
					DS41F_TP_EXCHANGE_OWNER_SUMS &&
				arguments->incoming_host_mask == 0;
	if (b->tensor_local_stub) {
		description = (struct tp2_join_description){
			.source = b->tensor_layer->stub_values[site],
			.output = output,
			.step = step,
			.output_slot_stride = arguments->parity_stride,
			.width = DS41F_HIDDEN,
			.row_count = b->rows,
			.source_row_stride = DS41F_HIDDEN,
			.output_row_stride = DS41F_HIDDEN,
			.operation = TP2_JOIN_FLOAT32_COPY
		};
		status = DS41F_THEN(tp2_join_prepare(&description, b->arena,
						     b->tensor_join_kernel,
						     ds41f_slots(b, 1)));
	} else if (b->tensor_layer->parallel_publish) {
		status = DS41F_THEN(ordered_push_parallel_prepare(
			&collective, b->tensor_parallel_kernels,
			ds41f_slots(b, ORDERED_PUSH_PARALLEL_LAUNCHES)));
	} else if (wide) {
		/* wide_exchange: the piece's push and sums by many CTAs (the same payload, order and bits); owner sums
		 * leave
         * the BF16 rows in the output array. Through a view (split_overlap's half) its step block's
         * rows. */
		arguments->step_offset = b->view != 0 || round_once ?
						 DS41F_ARRAY(STEP).byte_offset :
						 arguments->step_offset;
		status = DS41F_THEN(wide_prepare(
			b, &collective, exchange_phase(b),
			owner_sums ? b->tensor_owner_kernels :
				     b->tensor_exchange_kernels,
			owner_sums ? TP_EXCHANGE_FORM_OWNER_SUMS :
				     TP_EXCHANGE_FORM_PUSH,
			ds41f_slots(b, TP_EXCHANGE_WIDE_LAUNCHES)));
	} else {
		status = b->tensor_layer->shared_channels ?
				 DS41F_THEN(tp_exchange_prepare(
					 &collective, exchange_phase(b),
					 DS41F_TP_EXCHANGE_PHASES, DS41F_HIDDEN,
					 b->tensor_push_kernel,
					 ds41f_slots(b, 1))) :
				 DS41F_THEN(ordered_push_prepare(
					 &collective, b->tensor_push_kernel,
					 ds41f_slots(b, 1)));
	}
	description = (struct tp2_join_description){
		.source = output,
		.output = values,
		.step = step,
		.source_slot_stride = arguments->parity_stride,
		.width = DS41F_HIDDEN,
		.row_count = b->rows,
		.source_row_stride = DS41F_HIDDEN,
		.output_row_stride = DS41F_HIDDEN,
		.operation = owner_sums ? TP2_JOIN_BFLOAT16_COPY :
					  TP2_JOIN_FLOAT32_TO_BFLOAT16
	};
	return DS41F_THEN(tp2_join_prepare(&description, b->arena,
					   b->tensor_join_kernel,
					   ds41f_slots(b, 1)));
}

/* wide_exchange OWNER_RINGS, the FFN site of a piece of more than 8 rows: values plus the routed sums rounded to
 * BF16
 * (the ring's packed rows) into the collective's input array, the owner ring sums (tp_exchange.h: each slab's
 * BF16
 * ring sum, the same bits) and their BF16 rows copied back into values, in place of a ring a slab. */
MUST_CHECK result_status ds41f_tensor_complete_owner_rings(
	struct ds41f_builder *b, uint32_t site, struct linear_range values,
	struct linear_range routed)
{
	struct ordered_push_description collective =
		b->tensor_layer->collectives[site];
	struct ordered_push_arguments *const arguments = &collective.arguments;
	arguments->element_count = b->rows * DS41F_HIDDEN;
	const uint64_t bytes =
		(uint64_t)arguments->element_count * LINEAR_BFLOAT16_BYTES;
	const struct linear_range step = collective_step(b, arguments);
	const struct linear_range input = { arguments->region_offset +
						    arguments->input_offset,
					    arguments->parity_stride + bytes };
	const struct linear_range output = { arguments->region_offset +
						     arguments->output_offset,
					     arguments->parity_stride + bytes };
	struct tp2_join_description description = {
		.source = values,
		.routed_sums = routed,
		.output = input,
		.step = step,
		.output_slot_stride = arguments->parity_stride,
		.width = DS41F_HIDDEN,
		.row_count = b->rows,
		.source_row_stride = DS41F_HIDDEN,
		.routed_row_stride = routed.byte_count == 0 ? 0 : DS41F_HIDDEN,
		.output_row_stride = DS41F_HIDDEN,
		.operation = TP2_JOIN_BFLOAT16_SUM_TO_BFLOAT16
	};
	result_status status = tp2_join_prepare(&description, b->arena,
						b->tensor_join_kernel,
						ds41f_slots(b, 1));
	status = DS41F_THEN(wide_prepare(
		b, &collective, exchange_phase(b), b->tensor_ring_kernels,
		TP_EXCHANGE_FORM_OWNER_RING_SUMS,
		ds41f_slots(b, TP_EXCHANGE_WIDE_LAUNCHES)));
	description = (struct tp2_join_description){
		.source = output,
		.output = values,
		.step = step,
		.source_slot_stride = arguments->parity_stride,
		.width = DS41F_HIDDEN,
		.row_count = b->rows,
		.source_row_stride = DS41F_HIDDEN,
		.output_row_stride = DS41F_HIDDEN,
		.operation = TP2_JOIN_BFLOAT16_COPY
	};
	return DS41F_THEN(tp2_join_prepare(&description, b->arena,
					   b->tensor_join_kernel,
					   ds41f_slots(b, 1)));
}

/* bf16_slab_rings (ds41f_tp_stage.h), and always in a BATCH or thin-tail program (each slab the thin steps'
 * BF16
 * ring sum, not one FP32 ordered push over the sessions' rows): a piece of more than 8 rows completes a slab at a time
 * by the BF16 ring, the last slab its remaining rows; otherwise tensor_complete over the rows. */
MUST_CHECK result_status ds41f_tensor_complete_slabs(struct ds41f_builder *b,
						     uint32_t site,
						     struct linear_range values,
						     struct linear_range routed)
{
	const uint32_t rows = b->rows, first = b->first_row,
		       piece = b->tensor_layer->ring_rows;
	if (!b->tensor_layer->bf16_ring || rows <= LINEAR_MAXIMUM_ROWS ||
	    (!b->tensor_layer->bf16_slab_rings && !ds41f_thin_forms_of(b)) ||
	    rows <= piece)
		return ds41f_tensor_complete(
			b, site, values,
			routed); /* at most ring_rows rows: one BF16 ring */
	if (b->view != 0)
		return STATUS_INVALID_ARGUMENT;
	const uint64_t value_row =
		(uint64_t)DS41F_HIDDEN * LINEAR_BFLOAT16_BYTES;
	const uint64_t routed_row = (uint64_t)DS41F_HIDDEN * sizeof(float);
	result_status status = DS41F_OK;
	for (uint32_t at = 0; at < rows && status == DS41F_OK;
	     at += piece) { /* pieces of ring_rows rows (8: slabs) */
		const uint32_t count = rows - at < piece ? rows - at : piece;
		ds41f_rows_select(b, 0, first + at, count);
		status = ds41f_tensor_complete(
			b, site,
			(struct linear_range){ values.byte_offset +
						       at * value_row,
					       count * value_row },
			routed.byte_count == 0 ?
				routed :
				(struct linear_range){ routed.byte_offset +
							       at * routed_row,
						       count * routed_row });
	}
	ds41f_rows_select(b, 0, first, rows);
	return status;
}

/* A product of the n-gram rows' values: the matrix as the pack or a FITQ 2.0 folder holds it */
MUST_CHECK static result_status
engram_product(struct ds41f_builder *b, const struct ds41f_tensor *matrix,
	       struct linear_range output)
{
	return ds41f_fitq2_matrix(matrix) ?
		       ds41f_exl3_trunk_bfloat16(b, matrix,
						 DS41F_ARRAY(ENGRAM_VALUES),
						 output, false) :
		       ds41f_trunk(b, matrix, output, NULL, ds41f_no_range);
}

/* The ranks' quarters of rows, in place, to every rank by the lossless ring in a bank of their own. The bank's peers by
 * the stage's channel 0 (such banks follow its ring), not the layer's channel: on a thin stage each later layer's
 * channels lie behind the banks. */
MUST_CHECK static result_status share_ring_put(struct ds41f_builder *b,
					       struct linear_range rows,
					       uint64_t bank,
					       uint64_t bank_bytes)
{
	const struct ds41f_tp2_layer_plan *const tensor = b->tensor_layer;
	const struct exact_ring_description ring = {
		.input = rows,
		.output = rows,
		.bank = { bank, bank_bytes },
		.region_offset = tensor->index_share_region_offset,
		.peer_table_offset = tensor->index_share_peer_table_offset,
		.deadline_cycles = DS41F_TP2_DEADLINE_CYCLES,
		.byte_count = (uint32_t)rows.byte_count,
		.vectors = 1u,
		.rank = tensor->rank,
		.mode = EXACT_RING_GATHER
	};
	struct kernel_launch launch;
	const result_status status = exact_ring_prepare(
		&ring, b->arena, b->exact_ring_kernel, &launch);
	return DS41F_THEN(ds41f_put(b, &launch));
}

/* engram_split: the four ranks' gates of b->rows rows, each rank's in its quarter of gates, to every rank by the
 * lossless ring in the bank of their form. */
MUST_CHECK static result_status engram_gates_gather(struct ds41f_builder *b,
						    struct linear_range gates,
						    uint32_t form)
{
	const struct ds41f_tp2_layer_plan *const tensor = b->tensor_layer;
	const uint32_t capacity = b->plan->limits.row_capacity;
	const uint64_t first = ds41f_engram_bank_start(capacity, form),
		       end = ds41f_engram_bank_start(capacity, form + 1u);
	return share_ring_put(b, gates, tensor->engram_banks + first,
			      end - first);
}

/* engram_split: the n-gram rows' launches of a rank, all steps of them: the rows' values, the key of its stream and
 * the value, its gates, the ranks' gates, the add. In a chunk no other exchange may be in flight beside the ring:
 * split_layer puts these launches before a side run. */
MUST_CHECK static result_status
engram_split_launches(struct ds41f_builder *b, uint32_t layer, uint32_t steps,
		      const struct ds41f_engram_rows_description *whole)
{
	const struct ds41f_tensor *const weights =
		b->plan->layer_tensors[layer];
	const struct ds41f_tp2_layer_plan *const tensor = b->tensor_layer;
	const uint32_t capacity = b->plan->limits.row_capacity;
	const uint64_t array =
		b->plan->cards[b->card]
			.array_offset[DS41F_ARRAY_ENGRAM_PROJECTION];
	const uint64_t rows_bytes = (uint64_t)b->rows * DS41F_HIDDEN_ROW_BYTES,
		       into = (uint64_t)b->first_row * DS41F_HIDDEN_ROW_BYTES;
	uint32_t form = 0;
	while (form < DS41F_ENGRAM_GATE_FORMS - 1u &&
	       ds41f_engram_gate_rows(capacity, form) < b->rows)
		form++;
	if ((steps & DS41F_ENGRAM_STEPS) != DS41F_ENGRAM_STEPS ||
	    tensor == NULL || tensor->engram_banks == 0 ||
	    tensor->rank >= DS41F_STREAMS || array == PROGRAM_NOWHERE)
		return STATUS_INVALID_ARGUMENT;
	struct ds41f_engram_split_description split = {
		.rows = *whole,
		.addend = { array + into +
				    ds41f_engram_area_offset(
					    capacity, DS41F_ENGRAM_AREA_VALUE),
			    rows_bytes },
		.gates = { array + ds41f_engram_area_offset(
					   capacity, DS41F_ENGRAM_AREA_GATES),
			   0 },
		.stream = tensor->rank,
		.gate_rows = ds41f_engram_gate_rows(capacity, form)
	};
	split.rows.projection =
		(struct linear_range){ array + into, rows_bytes };
	split.gates.byte_count = ds41f_engram_gate_bytes(split.gate_rows);
	struct kernel_launch launches[DS41F_ENGRAM_SPLIT_LAUNCH_COUNT];
	result_status status =
		b->vision_active ?
			ds41f_image_engram_split_prepare(
				&split, DS41F_ARRAY(STEP), b->arena, &b->engram,
				&b->image_routing, launches) :
			ds41f_engram_split_prepare(&split, b->arena, &b->engram,
						   launches);
	status = DS41F_THEN(
		ds41f_put(b, &launches[DS41F_ENGRAM_SPLIT_VALUES_LAUNCH]));
	if (!ds41f_fitq2_matrix(DS41F_WEIGHTS(ENGRAM)))
		status = DS41F_THEN(ds41f_quantize(
			b, DS41F_ARRAY(ENGRAM_VALUES),
			DS41F_WEIGHTS(ENGRAM)->shape.input_size));
	status = DS41F_THEN(engram_product(b, DS41F_WEIGHTS(ENGRAM),
					   split.rows.projection));
	status = DS41F_THEN(
		engram_product(b, DS41F_WEIGHTS(ENGRAM_VALUE), split.addend));
	if (b->sum != NULL)
		return DS41F_THEN(
			ds41f_sum_keys(b, split.rows.projection, split.addend));
	status = DS41F_THEN(
		ds41f_put(b, &launches[DS41F_ENGRAM_SPLIT_OWN_LAUNCH]));
	status = DS41F_THEN(engram_gates_gather(b, split.gates, form));
	return DS41F_THEN(
		ds41f_put(b, &launches[DS41F_ENGRAM_SPLIT_ADD_LAUNCH]));
}

/* The n-gram steps of layer, in the card's rows of its table (model_program.h). */
MUST_CHECK result_status ds41f_engram_launches(struct ds41f_builder *b,
					       uint32_t layer, uint32_t steps)
{
	const struct ds41f_tensor *const weights =
		b->plan->layer_tensors[layer];
	const uint64_t token_bytes =
		(uint64_t)DS41F_ENGRAM_ROWS_PER_TOKEN *
		engram_row_bytes_of(b->plan->engram_row_code);
	const uint32_t table = (uint32_t)__builtin_popcountll(
		DS41F_ENGRAM_LAYERS & ((1ull << layer) - 1u));
	const uint64_t below = (uint64_t)__builtin_popcount(
		b->plan->cards[b->card].engram_tables & ((1u << table) - 1u));
	struct kernel_launch launches[DS41F_ENGRAM_ROWS_LAUNCH_COUNT];
	const struct ds41f_engram_rows_description description = {
		{ DS41F_ARRAY(ENGRAM_ROWS).byte_offset +
			  (below * b->plan->limits.row_capacity + b->first_row) *
				  token_bytes,
		  b->rows * token_bytes },
		DS41F_ARRAY(ENGRAM_VALUES),
		DS41F_ARRAY(ENGRAM_PROJECTION),
		DS41F_WEIGHTS(ENGRAM_QUERY)->stored,
		DS41F_WEIGHTS(ENGRAM_KEY)->stored,
		DS41F_ARRAY(STREAMS),
		DS41F_ENGRAM_ROWS_PER_TOKEN,
		b->rows,
		b->plan->engram_row_code,
		b->plan->engram_row_unit_bits[table]
	};
	if (b->plan->engram_split)
		return engram_split_launches(b, layer, steps, &description);
	result_status status =
		(steps & (DS41F_ENGRAM_VALUES | DS41F_ENGRAM_GATE)) == 0 ?
			DS41F_OK :
		b->vision_active ?
			ds41f_image_engram_rows_prepare(
				&description, DS41F_ARRAY(STEP), b->arena,
				&b->engram, &b->image_routing, launches) :
			ds41f_engram_rows_prepare(&description, b->arena,
						  &b->engram, launches);
	if (status == DS41F_OK &&
	    DS41F_OFFICIAL_REFERENCE(b->plan->limits) != 0) {
		launches[DS41F_ENGRAM_ROWS_GATE_LAUNCH].kernel =
			b->official.engram;
		launches[DS41F_ENGRAM_ROWS_GATE_LAUNCH].block[0] =
			DS41F_OFFICIAL_STATE_THREADS;
	}
	if ((steps & DS41F_ENGRAM_VALUES) != 0) {
		status = DS41F_THEN(ds41f_put(
			b, &launches[DS41F_ENGRAM_ROWS_VALUES_LAUNCH]));
	}
	if ((steps & DS41F_ENGRAM_PRODUCT) != 0) {
		if (!ds41f_fitq2_matrix(DS41F_WEIGHTS(ENGRAM)))
			status = DS41F_THEN(ds41f_quantize(
				b, DS41F_ARRAY(ENGRAM_VALUES),
				DS41F_WEIGHTS(ENGRAM)->shape.input_size));
		status = DS41F_THEN(
			engram_product(b, DS41F_WEIGHTS(ENGRAM),
				       DS41F_ARRAY(ENGRAM_PROJECTION)));
	}
	return (steps & DS41F_ENGRAM_GATE) != 0 ?
		       DS41F_THEN(ds41f_put(
			       b, &launches[DS41F_ENGRAM_ROWS_GATE_LAUNCH])) :
		       status;
}

/* ring_live_rows: whether a sum of `vectors` rows in `bytes` is one over a whole BATCH step of the target, its row r
 * the step's row r: what lets it carry the live rows alone. Not a slab, a view or the draft's: their rows are counted
 * elsewhere, and a slab without a live row would send nothing, which a bank's next generations may not follow. */
static bool sums_step_rows(const struct ds41f_builder *b, uint32_t bytes,
			   uint32_t vectors)
{
	return b->ring_live_rows && !b->reads_draft_step &&
	       b->made->program.kind == PROGRAM_BATCH && b->view == 0 &&
	       b->first_row == 0 && vectors == b->rows &&
	       vectors == b->program_rows &&
	       bytes == vectors * DS41F_HIDDEN * LINEAR_BFLOAT16_BYTES;
}

/* One lossless ring gather (or the BF16 recipe's ring sum) through the bank of b->rows rows of the site's
 * channel (its
 * peer table and region); a bank holds its mode's two epochs of slots or the ring is refused. */
MUST_CHECK result_status ds41f_exact_gather_bank(
	struct ds41f_builder *b, uint32_t site, uint64_t ring_offset,
	uint64_t bank_bytes, uint64_t row_bytes, struct linear_range input,
	struct linear_range output, uint32_t bytes, uint32_t vectors)
{
	const struct ds41f_tp2_layer_plan *const tensor = b->tensor_layer;
	if (tensor == NULL || site >= DS41F_TP2_SITES || bank_bytes == 0 ||
	    (!tensor->exact_output_shards && !tensor->bf16_ring) ||
	    b->rows == 0 ||
	    b->rows > (ring_offset == tensor->ring_offsets[site] ?
			       tensor->ring_rows :
			       LINEAR_MAXIMUM_ROWS))
		return STATUS_INVALID_ARGUMENT;
	const struct ordered_push_arguments *const channel =
		&tensor->collectives[site].arguments;
	const uint32_t packs =
		bytes / (DS41F_TP4_RANKS * EXACT_RING_PACK_BYTES);
	struct exact_ring_description ring = {
		.input = input,
		.output = output,
		.bank = { ring_offset + ds41f_ring_bank_start(
						bank_bytes, row_bytes, b->rows),
			  bank_bytes + row_bytes * b->rows },
		.region_offset = channel->region_offset,
		.peer_table_offset = channel->peer_table_offset,
		.deadline_cycles = DS41F_TP2_DEADLINE_CYCLES,
		.byte_count = bytes,
		.vectors = vectors,
		.rank = tensor->rank,
		/* ring_column_owners: a BF16 sum's owners the quarters of every row, not of the rows (the input
		 * row-major) */
		.mode = !tensor->bf16_ring ? EXACT_RING_GATHER :
			b->ring_column_owners && vectors != 0 &&
					packs % vectors == 0 ?
					     EXACT_RING_BF16_SUM_COLUMNS :
					     EXACT_RING_BF16_SUM
	};
	if (ring.mode == EXACT_RING_BF16_SUM_COLUMNS &&
	    sums_step_rows(b, bytes, vectors))
		ring.live_step =
			(struct linear_range){ DS41F_ARRAY(STEP).byte_offset,
					       STEP_BLOCK_BYTES_VALUE };
	struct kernel_launch launch;
	const result_status status = exact_ring_prepare(
		&ring, b->arena, b->exact_ring_kernel, &launch);
	return DS41F_THEN(ds41f_put(b, &launch));
}

/* index_share: the ranks' rows of an index layer's array (SHARE_ROWS of row_bytes each, rank after rank from offset on)
 * to every rank, in place, by the lossless ring in its own bank: always eight rows, whatever the program's, so the bank
 * keeps one geometry. */
MUST_CHECK result_status ds41f_index_share_gather(struct ds41f_builder *b,
						  uint64_t bank,
						  uint64_t offset,
						  uint64_t row_bytes)
{
	const struct linear_range rows = { offset,
					   LINEAR_MAXIMUM_ROWS * row_bytes };
	/* the ring writes whole ranks' rows: the slab's 8 lie in the arrays, whose rows are the plan's */
	return b->first_row + LINEAR_MAXIMUM_ROWS >
			       b->plan->limits.row_capacity ?
		       STATUS_INVALID_ARGUMENT :
		       share_ring_put(b, rows, bank,
				      ds41f_index_share_bank_bytes(row_bytes));
}

/* The picks and their in-place gather share one launch. Keep the eight-row bank and its stride across programs. */
MUST_CHECK result_status
ds41f_key_picks_gather(struct ds41f_builder *b,
		       const struct ds41f_index_share_description *own)
{
	const struct ds41f_tp2_layer_plan *const tensor = b->tensor_layer;
	const struct linear_range picks = {
		tensor->key_picks,
		DS41F_KEY_SHARES * ds41f_key_picks_stride(LINEAR_MAXIMUM_ROWS)
	};
	const struct exact_ring_description ring = {
		.input = picks,
		.output = picks,
		.bank = { tensor->key_picks_bank,
			  ds41f_key_picks_bank_bytes() },
		.region_offset = tensor->index_share_region_offset,
		.peer_table_offset = tensor->index_share_peer_table_offset,
		.deadline_cycles = DS41F_TP2_DEADLINE_CYCLES,
		.byte_count = (uint32_t)picks.byte_count,
		.vectors = 1u,
		.rank = tensor->rank,
		.mode = EXACT_RING_GATHER
	};
	if (own->row_count > LINEAR_MAXIMUM_ROWS ||
	    own->key_share != tensor->rank + 1u ||
	    own->share_stride != ds41f_key_picks_stride(LINEAR_MAXIMUM_ROWS) ||
	    own->picks.byte_offset != picks.byte_offset ||
	    b->scan.ring == BACKEND_NO_KERNEL)
		return STATUS_INVALID_ARGUMENT;
	struct kernel_launch launch;
	struct ds41f_index_ring_arguments arguments;
	result_status status =
		ds41f_index_picks_prepare(own, b->arena, &b->scan, &launch);
	if (status != DS41F_OK)
		return status;
	memcpy(&arguments.picks, launch.argument, sizeof(arguments.picks));
	status = exact_ring_prepare(&ring, b->arena, b->exact_ring_kernel,
				    &launch);
	if (status != DS41F_OK)
		return status;
	memcpy(&arguments.ring, launch.argument, sizeof(arguments.ring));
	prepare_launch_fill(&launch, b->scan.ring,
			    own->row_count * DS41F_INDEX_RING_PARTS, 1u,
			    DS41F_INDEX_SHARE_THREADS, 0, &arguments,
			    sizeof(arguments));
	return ds41f_put(b, &launch);
}

/* A gather's part of units (slabs, rows) the rank computes: its first and count. A quarter each; gather_balance: the
 * ranks of the narrower expert slice (their shared expert's inner rows, the routed experts' cut alike) in equal parts,
 * the last of them the rest, the wider ranks none (they set the pace at every exchange); _WEIGHTED: a wider rank
 * DS41F_GATHER_WIDE_SIXTEENTHS of the units, the narrower ones the rest alike, each part whole granules (rows: a
 * dense launch's 8-row groups), the ranks' parts in rank order. */
void ds41f_gather_share(const struct ds41f_builder *b, uint32_t units,
			uint32_t granule, uint32_t *first_out,
			uint32_t *count_out)
{
	const struct ds41f_tp2_layer_plan *const tensor = b->tensor_layer;
	*first_out = tensor->rank * (units / DS41F_TP4_RANKS);
	*count_out = units / DS41F_TP4_RANKS;
	const uint32_t balance =
		b->tp_description->stages[b->card]->description.gather_balance;
	if (balance == 0 || (balance == DS41F_GATHER_BALANCE_WIDE &&
			     b->made->program.kind != PROGRAM_WIDE))
		return;
	uint32_t widths[DS41F_TP4_RANKS], narrowest = UINT32_MAX, narrow = 0,
					  before = 0;
	for (uint32_t rank = 0; rank < DS41F_TP4_RANKS; rank++) {
		const uint32_t card = tensor->card - tensor->rank + rank;
		widths[rank] = b->tp_description->views[card]
				       ->layer_tensors[tensor->layer_index]
						      [DS41F_TENSOR_SHARED_GATE]
				       .shape.output_size;
		narrowest = widths[rank] < narrowest ? widths[rank] : narrowest;
	}
	for (uint32_t rank = 0; rank < DS41F_TP4_RANKS; rank++) {
		before += rank < tensor->rank && widths[rank] == narrowest ?
				  1u :
				  0u;
		narrow += widths[rank] == narrowest ? 1u : 0u;
	}
	if (balance == DS41F_GATHER_BALANCE_WEIGHTED) {
		const uint32_t wide_part = units / granule *
					   DS41F_GATHER_WIDE_SIXTEENTHS /
					   DS41F_GATHER_SIXTEENTHS * granule;
		const uint32_t narrow_units =
			units - (DS41F_TP4_RANKS - narrow) * wide_part;
		const uint32_t narrow_part =
			narrow_units / narrow / granule * granule;
		uint32_t first = 0, narrow_seen = 0;
		for (uint32_t rank = 0; rank <= tensor->rank; rank++) {
			narrow_seen += widths[rank] == narrowest ? 1u : 0u;
			const uint32_t count =
				widths[rank] != narrowest ?
					wide_part :
				narrow_seen == narrow ?
					narrow_units -
						(narrow - 1u) * narrow_part :
					narrow_part;
			*first_out = first;
			*count_out = count;
			first += count;
		}
		return;
	}
	const uint32_t part = units / narrow;
	*first_out = before * part;
	*count_out = widths[tensor->rank] != narrowest ? 0u :
		     before + 1u == narrow	       ? units - before * part :
							 part;
}

MUST_CHECK result_status ds41f_router_gather(struct ds41f_builder *b,
					     const struct ds41f_tensor *router)
{
	const struct ds41f_tp2_layer_plan *const tensor = b->tensor_layer;
	const uint32_t view = b->view, first = b->first_row, rows = b->rows;
	uint32_t own_first = 0,
		 quarter =
			 0; /* the rank's rows: a quarter, or gather_balance's part */
	ds41f_gather_share(b, rows, LINEAR_MAXIMUM_ROWS, &own_first, &quarter);
	ds41f_rows_select(b, view, first + own_first, quarter);
	result_status status = quarter != 0 ? ds41f_router_scores(b, router) :
					      DS41F_OK;
	ds41f_rows_select(b, view, first, rows);
	const uint64_t into =
		(uint64_t)(first + own_first) * DS41F_ROUTER_ROW_BYTES;
	struct tp_exchange_range range = { 0 };
	for (uint32_t rank = 0; rank < DS41F_TP4_RANKS; rank++) {
		const uint32_t card = tensor->card - tensor->rank + rank;
		range.source[rank] =
			b->plan->cards[b->card]
				.array_offset[DS41F_ARRAY_ROUTER_SCORES] +
			into;
		range.destination[rank] =
			b->tp_description->views[card]
				->cards[card]
				.array_offset[DS41F_ARRAY_ROUTER_SCORES] +
			into;
		range.byte_count[rank] =
			rank != tensor->rank ?
				(uint64_t)quarter * DS41F_ROUTER_ROW_BYTES :
				0u;
	}
	const bool second = b->chunk_view == b->half_view_first + 1u;
	return DS41F_THEN(ds41f_rows_gather(
		b, second ? 0u : 1u,
		DS41F_TP_EXCHANGE_LAYER_PHASES * tensor->layer_index +
			(second ? GATHER_ROUTER_SECOND_PHASE :
				  GATHER_ROUTER_FIRST_PHASE),
		&range, 1u));
}
