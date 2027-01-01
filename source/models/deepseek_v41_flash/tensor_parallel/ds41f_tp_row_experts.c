/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* A worker wave is four 512-row stripes in owner order. No new arena bytes: during the FFN the
 * attention channel holds four waves of inputs and the FFN channel four planes of owner returns.
 * The FFN channel's input and output alternate as sources of the return copies. Only direct BF16
 * channels, and a single live step using the arena, are admitted. */
#include "ds41f_tp_program_internal.h"
#include "ds41f_tp_exchange_phases.h"
#include "ds41f_tp_row_fold.h"

#define ROW_BYTES ((uint64_t)DS41F_HIDDEN_ROW_BYTES)
#define PICK_BYTES \
	((uint64_t)DS41F_EXPERTS_PER_ROW * sizeof(struct router_pick))
#define ROW_PACKET_BYTES 10288u
#define ROW_REQUEST 0u
#define ROW_RETURN 1u
#define ROW_PHASE_FIRST (DS41F_TP_EXCHANGE_LAYER_PHASES - DS41F_ROW_OWNERS)
#define ROW_WAVE_ROWS ((uint64_t)DS41F_TP_SPLIT_MOST_ROWS)
#define ROW_STRIPE (ROW_WAVE_ROWS / DS41F_ROW_OWNERS)
#define ROW_PLANES 2u

_Static_assert(ROW_BYTES + PICK_BYTES == ROW_PACKET_BYTES,
	       "one lossless row and six ordered picks");
_Static_assert(ROW_STRIPE % DS41F_ROW_SLAB == 0, "a stripe holds whole slabs");
_Static_assert(DS41F_HIDDEN % (DS41F_ROW_FOLD_THREADS * DS41F_ROW_PAIR) == 0,
	       "whole blocks");

static uint64_t worker_output(const struct ordered_push_arguments *channel,
			      uint32_t wave)
{
	return channel->region_offset + (wave % ROW_PLANES ?
						 channel->output_offset :
						 channel->input_offset);
}

static bool owner_step(const struct ds41f_builder *b, uint32_t layer)
{
	if (!b || !b->plan || !b->made || !b->tp_description ||
	    !b->tensor_layer || b->tensor_layer->layer_index != layer ||
	    layer > DS41F_DECODER_FIRST_LAYER || !ds41f_copies_apply(b) ||
	    b->sum || b->vision_active || b->program_rows != ROW_WAVE_ROWS ||
	    b->half_rows != LINEAR_WIDE_MOST_ROWS || !b->half_view_first ||
	    b->made->program.kind != PROGRAM_WIDE ||
	    b->plan->prefill_fast_math ||
	    b->tensor_layer->wide_exchange != DS41F_TP_EXCHANGE_CE_RINGS ||
	    b->tp_description->stages[b->card]->description.router_gather_rows <=
		    b->half_rows)
		return false;
	for (uint32_t site = 0; site < DS41F_TP2_SITES; site++) {
		const struct ordered_push_arguments *const ch =
			&b->tensor_layer->collectives[site].arguments;
		if (ch->element_count < ROW_WAVE_ROWS * DS41F_HIDDEN ||
		    ch->inbox_rank_stride < ROW_WAVE_ROWS * ROW_BYTES ||
		    ch->output_offset <
			    ch->input_offset + ROW_WAVE_ROWS * ROW_BYTES ||
		    ch->inbox_offset <
			    ch->output_offset + ROW_WAVE_ROWS * ROW_BYTES)
			return false;
		for (uint32_t rank = 0; rank < DS41F_ROW_OWNERS; rank++) {
			const struct ds41f_tp2_stage_plan *const stage =
				b->tp_description->stages[rank];
			const struct ordered_push_arguments *const peer =
				&stage->channels[site].collective.arguments;
			if (peer->inbox_rank_stride != ch->inbox_rank_stride ||
			    peer->inbox_offset != ch->inbox_offset ||
			    peer->output_offset != ch->output_offset ||
			    peer->region_offset !=
				    b->tensor_layer->peer_regions[site][rank] ||
			    peer->incoming_host_mask ||
			    peer->payload_format != ORDERED_PUSH_BF16)
				return false;
		}
	}
	return true;
}

/* Source and destination use different row coordinates. Keep the two contiguous fields separate
 * so that neither the worker nor the owner needs a pack kernel. Local rows use the same map. */
MUST_CHECK static result_status exchange_wave(struct ds41f_builder *b,
					      uint32_t layer, uint32_t wave,
					      uint32_t site)
{
	const struct ds41f_tp2_layer_plan *const tensor = b->tensor_layer;
	const struct ordered_push_arguments *const ch =
		&tensor->collectives[site].arguments;
	const uint64_t *const arrays = b->plan->cards[b->card].array_offset;
	const uint64_t first = wave * ROW_STRIPE;
	const uint64_t mine = tensor->rank * ROW_STRIPE;
	struct tp_exchange_range ranges[ROW_PLANES] = { 0 };
	for (uint32_t rank = 0; rank < DS41F_ROW_OWNERS; rank++) {
		const uint64_t peer = tensor->peer_regions[site][rank];
		const uint64_t inbox = peer + ch->inbox_offset;
		if (site == ROW_REQUEST) {
			ranges[0].source[rank] =
				arrays[DS41F_ARRAY_HIDDEN] + first * ROW_BYTES;
			ranges[0].destination[rank] =
				inbox + wave * ch->inbox_rank_stride +
				mine * ROW_BYTES;
			ranges[1].source[rank] =
				arrays[DS41F_ARRAY_ROUTER_PICKS] +
				first * PICK_BYTES;
			ranges[1].destination[rank] =
				peer + ch->output_offset +
				(wave * ROW_WAVE_ROWS + mine) * PICK_BYTES;
			ranges[1].byte_count[rank] = ROW_STRIPE * PICK_BYTES;
		} else {
			ranges[0].source[rank] = worker_output(ch, wave) +
						 rank * ROW_STRIPE * ROW_BYTES;
			ranges[0].destination[rank] =
				inbox + tensor->rank * ch->inbox_rank_stride +
				first * ROW_BYTES;
		}
		ranges[0].byte_count[rank] = ROW_STRIPE * ROW_BYTES;
	}
	return ds41f_rows_gather(b, site,
				 layer * DS41F_TP_EXCHANGE_LAYER_PHASES +
					 ROW_PHASE_FIRST + wave,
				 ranges, site == ROW_REQUEST ? ROW_PLANES : 1u);
}

MUST_CHECK static result_status worker_wave(struct ds41f_builder *b,
					    uint32_t layer, uint32_t wave,
					    uint32_t first_copy)
{
	const struct ordered_push_arguments *const requests =
		&b->tensor_layer->collectives[ROW_REQUEST].arguments;
	const struct ordered_push_arguments *const returns =
		&b->tensor_layer->collectives[ROW_RETURN].arguments;
	const struct ds41f_worker_rows rows = {
		.hidden = { requests->region_offset + requests->inbox_offset +
				    wave * requests->inbox_rank_stride,
			    ROW_WAVE_ROWS * ROW_BYTES },
		.picks = { requests->region_offset + requests->output_offset +
				   wave * ROW_WAVE_ROWS * PICK_BYTES,
			   ROW_WAVE_ROWS * PICK_BYTES }
	};
	const uint32_t resume = b->made->cards[b->card].launch_count;
	result_status status = ds41f_worker_experts(b, layer, &rows);
	if (status != DS41F_OK)
		return status;
	struct kernel_launch *const launches = b->launches[b->card];
	const uint32_t end = b->made->cards[b->card].launch_count;
	if (resume <= first_copy || end <= resume)
		return STATUS_INVALID_ARGUMENT;
	for (uint32_t i = first_copy; i < end; i++) {
		if (launches[i].branch != LAUNCH_CHAIN)
			return STATUS_UNSUPPORTED;
		if (i < resume)
			launches[i].branch = LAUNCH_SIDE;
	}
	launches[resume].branch = LAUNCH_RESUME;
	const struct tp2_join_description partial = {
		.source = b->arrays[DS41F_ARRAY_SHARED_OUTPUT],
		.routed_sums = b->arrays[DS41F_ARRAY_ROW_SUMS],
		.output = { worker_output(returns, wave),
			    ROW_WAVE_ROWS * ROW_BYTES },
		.width = DS41F_HIDDEN,
		.row_count = ROW_WAVE_ROWS,
		.source_row_stride = DS41F_HIDDEN,
		.routed_row_stride = DS41F_HIDDEN,
		.output_row_stride = DS41F_HIDDEN,
		.operation = TP2_JOIN_BFLOAT16_SUM_TO_BFLOAT16
	};
	struct kernel_launch launch = { 0 };
	status = tp2_join_prepare(&partial, b->arena, b->tensor_join_kernel,
				  &launch);
	launch.branch = LAUNCH_JOIN;
	return DS41F_THEN(ds41f_put(b, &launch));
}

/* The owned rows from the four workers' partials of them (ds41f_tp_row_fold.cu). */
MUST_CHECK static result_status owner_fold(struct ds41f_builder *b)
{
	const struct ordered_push_arguments *const ch =
		&b->tensor_layer->collectives[ROW_RETURN].arguments;
	const struct linear_range output = b->arrays[DS41F_ARRAY_SHARED_OUTPUT];
	const struct ds41f_row_fold_arguments args = {
		.parts = ch->region_offset + ch->inbox_offset,
		.stride = ch->inbox_rank_stride,
		.output = output.byte_offset
	};
	const uint64_t bytes = b->rows * ROW_BYTES;
	if (!bytes || bytes > args.stride || bytes > output.byte_count ||
	    bytes > b->arena || output.byte_offset > b->arena - bytes ||
	    args.parts > b->arena ||
	    args.stride > (b->arena - args.parts) / DS41F_ROW_OWNERS)
		return STATUS_INVALID_ARGUMENT;
	struct kernel_launch launch = {
		.grid = { DS41F_HIDDEN /
				  (DS41F_ROW_FOLD_THREADS * DS41F_ROW_PAIR),
			  b->rows, 1 },
		.block = { DS41F_ROW_FOLD_THREADS, 1, 1 },
		.argument_byte_count = sizeof(args)
	};
	memcpy(launch.argument, &args, sizeof(args));
	const result_status status = b->backend->kernel_prepare(
		b->cards[b->card], DS41F_ROW_FOLD_MODULE, DS41F_ROW_FOLD_ENTRY,
		sizeof(args), &launch.kernel);
	return DS41F_THEN(ds41f_put(b, &launch));
}

/* Fill request 0. While worker i runs, send back i-1 and prepare i+1. The partial join retires
 * both branches before another consumer or writer of either slot. No worker waits for a peer. */
MUST_CHECK static result_status owner_experts(struct ds41f_builder *b,
					      uint32_t layer)
{
	result_status status = DS41F_OK;
	for (uint32_t half = 0; half < DS41F_CHUNK_HALVES && status == DS41F_OK;
	     half++) {
		ds41f_tp_half_select(b, half, ROW_WAVE_ROWS);
		status = ds41f_exl3_wide_ffn_phases(
			b, layer, DS41F_FFN_FRONT | DS41F_FFN_SEND);
	}
	ds41f_tp_half_select(b, DS41F_CHUNK_HALVES, ROW_WAVE_ROWS);
	status = DS41F_THEN(exchange_wave(b, layer, 0, ROW_REQUEST));
	for (uint32_t wave = 0; wave < DS41F_ROW_OWNERS && status == DS41F_OK;
	     wave++) {
		const uint32_t first_copy =
			b->made->cards[b->card].launch_count;
		if (wave)
			status = exchange_wave(b, layer, wave - 1u, ROW_RETURN);
		if (wave + 1u < DS41F_ROW_OWNERS)
			status = DS41F_THEN(exchange_wave(b, layer, wave + 1u,
							  ROW_REQUEST));
		status = DS41F_THEN(worker_wave(b, layer, wave, first_copy));
	}
	status = DS41F_THEN(
		exchange_wave(b, layer, DS41F_ROW_OWNERS - 1u, ROW_RETURN));
	status = DS41F_THEN(owner_fold(b));
	return DS41F_THEN(ds41f_exl3_wide_ffn_phases(b, layer, DS41F_FFN_POST));
}

MUST_CHECK static result_status both_halves(struct ds41f_builder *b,
					    uint32_t layer, uint32_t steps)
{
	uint32_t source = 0, group = 0;
	for (uint32_t l = 1; l <= layer; l++) {
		if ((DS41F_SOURCE_LAYERS >> l) & 1u)
			source = l;
		if ((DS41F_INDEX_LAYERS >> l) & 1u)
			group = l;
	}
	result_status status = DS41F_OK;
	for (uint32_t half = 0; half < DS41F_CHUNK_HALVES && status == DS41F_OK;
	     half++) {
		ds41f_tp_half_select(b, half, ROW_WAVE_ROWS);
		status = ds41f_layer_steps(b, layer, source, group, steps);
	}
	ds41f_tp_half_select(b, DS41F_CHUNK_HALVES, ROW_WAVE_ROWS);
	return status;
}

result_status ds41f_tp_row_mix(struct ds41f_builder *b, uint32_t layer)
{
	return owner_step(b, layer) ? both_halves(b, layer, DS41F_SITE_MIX) :
				      STATUS_UNSUPPORTED;
}

result_status ds41f_tp_row_finish(struct ds41f_builder *b, uint32_t layer)
{
	if (!owner_step(b, layer) || layer == DS41F_DECODER_FIRST_LAYER)
		return STATUS_UNSUPPORTED;
	const result_status status =
		both_halves(b, layer, DS41F_SITE_POST_ONLY);
	return DS41F_THEN(owner_experts(b, layer));
}
