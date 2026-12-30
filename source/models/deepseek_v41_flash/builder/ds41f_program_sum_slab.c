/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* One ordered sum becomes the input to the next half-layer on the PRO.
 * It publishes the next inputs with their picks or projections. */
#include "ds41f_program_internal.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_sum_trunk.h"
#include "models/deepseek_v41_flash/linear/ds41f_linear_records.h"
#include "engine/library/bf16_linear/dense_linear_records.h"
#include "engine/library/block_scaled_linear/relaxed_linear_records.h"

static struct linear_range slice(struct linear_range area, uint32_t slot)
{
	const uint64_t bytes = area.byte_count / (uint64_t)DS41F_SUM_SLOTS;
	return (struct linear_range){ area.byte_offset + slot * bytes, bytes };
}

/* The same per-stream gates as engram_split, all present before add. */
static void engram(struct ds41f_sum_card *sum, uint32_t layer, uint32_t slot)
{
	const struct ds41f_sum_trunk *const t = sum->trunk;
	const struct linear_range *const w = t->tensors[layer];
	const uint64_t streams = slice(t->streams, slot).byte_offset;
	for (uint32_t stream = 0; stream < DS41F_STREAMS; stream++) {
		const struct ds41f_engram_own_gate_arguments own = {
			slice(t->keys[stream], slot).byte_offset,
			w[DS41F_TENSOR_ENGRAM_QUERY].byte_offset,
			w[DS41F_TENSOR_ENGRAM_KEY].byte_offset,
			streams,
			t->gates.byte_offset,
			stream,
			sum->slab
		};
		prepare_launch_fill(&sum->launches[sum->count++],
				    t->engram.own_gate, 1, sum->slab,
				    DS41F_ENGRAM_ROWS_GATE_THREADS, 0, &own,
				    sizeof(own));
	}
	const struct ds41f_engram_add_arguments add = {
		t->gates.byte_offset, slice(t->addend, slot).byte_offset,
		streams, sum->slab, 0
	};
	prepare_launch_fill(&sum->launches[sum->count++], t->engram.add,
			    DS41F_STREAMS, sum->slab,
			    DS41F_ENGRAM_ROWS_GATE_THREADS, 0, &add,
			    sizeof(add));
}

static void picks(struct ds41f_builder *b, const struct linear_range *weights)
{
	struct ds41f_sum_card *const sum = b->sum;
	const struct ds41f_sum_trunk *const t = sum->trunk;
	const struct dense_linear_arguments scores = {
		weights[DS41F_TENSOR_ROUTER].byte_offset,
		t->hidden.byte_offset,
		t->scores.byte_offset,
		0,
		DS41F_EXPERTS,
		DS41F_HIDDEN,
		sum->slab,
		DENSE_FLOAT32,
		0,
		1.0f,
		0,
		0
	};
	const struct router_wide_arguments route = {
		.step_offset = DS41F_SUM_STEP,
		.scores_offset = t->scores.byte_offset,
		.bias_offset = weights[DS41F_TENSOR_ROUTER_BIAS].byte_offset,
		.affinities_offset = t->affinities.byte_offset,
		.picks_offset = t->picks.byte_offset,
		.row_count = sum->slab,
		.reference_order = b->plan->limits.linear_order ==
				   LINEAR_ORDER_REFERENCE
	};
	const uint32_t groups = sum->slab / LINEAR_MAXIMUM_ROWS;
	prepare_launch_fill(&sum->launches[sum->count++], t->router,
			    DS41F_EXPERTS / DS41F_SUM_ROUTER_OUTPUTS, groups,
			    DENSE_STAGED_THREADS_VALUE,
			    LINEAR_MAXIMUM_ROWS * DS41F_HIDDEN_ROW_BYTES,
			    &scores, sizeof(scores));
	prepare_launch_fill(&sum->launches[sum->count++], t->select, 1, groups,
			    ROUTER_THREADS, 0, &route, sizeof(route));
}

result_status ds41f_sum_slab(struct ds41f_builder *b,
			     const struct ds41f_sum_arguments *a)
{
	struct ds41f_sum_card *const sum = b->sum;
	const struct ds41f_sum_trunk *const t = sum->trunk;
	const bool ffn = !a->ring;
	const uint32_t layer = b->tensor_layer->layer_index + (ffn ? 0u : 1u);
	const struct linear_range *const w = t->tensors[layer];
	const struct linear_range streams = slice(t->streams, a->slot);
	const struct ds41f_hyper_site_description d = {
		streams,
		slice(t->pre, a->slot),
		t->mixes,
		w[ffn ? DS41F_TENSOR_FFN_MIX_SCALE :
			DS41F_TENSOR_ATTENTION_MIX_SCALE],
		w[ffn ? DS41F_TENSOR_FFN_MIX_BASE :
			DS41F_TENSOR_ATTENTION_MIX_BASE],
		w[ffn ? DS41F_TENSOR_FFN_NORM : DS41F_TENSOR_ATTENTION_NORM],
		slice(t->post, a->slot),
		slice(t->comb, a->slot),
		t->hidden,
		{ a->output + (uint64_t)a->first * DS41F_SUM_VECTOR_BYTES,
		  t->hidden.byte_count },
		ds41f_no_range,
		sum->slab,
		0
	};
	struct kernel_launch site[DS41F_HYPER_SITE_LAUNCH_COUNT];
	result_status status =
		ds41f_hyper_site_prepare(&d, sum->bytes, &t->hyper, site);
	if (status != STATUS_OK)
		return status;
	/* The post reads the saved coefficients of the site just summed.
	 * The next finish overwrites them only after the post has run. */
	sum->launches[sum->count++] = site[DS41F_HYPER_SITE_POST];
	if (!ffn && (DS41F_ENGRAM_LAYERS >> layer & 1u) != 0)
		engram(sum, layer, a->slot);
	const struct dense_linear_arguments mix = {
		w[ffn ? DS41F_TENSOR_FFN_MIX : DS41F_TENSOR_ATTENTION_MIX]
			.byte_offset,
		streams.byte_offset,
		t->mixes.byte_offset,
		0,
		DS41F_MIXES,
		DS41F_STREAMS * DS41F_HIDDEN,
		sum->slab,
		DENSE_FLOAT32,
		DENSE_ROW_SCALE,
		1.0f,
		DS41F_NORM_EPSILON,
		0
	};
	prepare_launch_fill(&sum->launches[sum->count++], t->mix,
			    DS41F_MIXES / DENSE_OUTPUTS_PER_BLOCK,
			    sum->slab / LINEAR_MAXIMUM_ROWS,
			    DENSE_THREADS_VALUE, 0, &mix, sizeof(mix));
	sum->launches[sum->count++] = site[DS41F_HYPER_SITE_MIX_FINISH];
	if (ffn)
		picks(b, w);
	else if (ds41f_sum_has_qa(sum, layer)) {
		/* The shared product has retired. Its operand buffer holds both
         * outputs until the next publication. */
		const struct trunk_ordered_pair_arguments pair = {
			.first = { .weights_offset = w[DS41F_TENSOR_QUERY_DOWN]
							     .byte_offset,
				   .values_offset = t->hidden.byte_offset,
				   .output_offset = t->operands.byte_offset,
				   .output_size = DS41F_QUERY_RANK,
				   .input_size = DS41F_HIDDEN,
				   .row_count = sum->slab,
				   .segment_count = 1u,
				   .k_split_count = 1u },
			.second_weights_offset =
				w[DS41F_TENSOR_WINDOW].byte_offset,
			.second_output_offset =
				t->operands.byte_offset +
				(uint64_t)sum->slab * DS41F_SUM_QA_BYTES
		};
		prepare_launch_fill(&sum->launches[sum->count++], t->qa,
				    sum->slab / DS41F_SUM_TILE,
				    DS41F_SUM_QA_COLUMNS / DS41F_SUM_TILE,
				    DS41F_SUM_THREADS,
				    RELAXED_WIDE_SHARED_BYTES(DS41F_SUM_TILE,
							      DS41F_HIDDEN),
				    &pair, sizeof(pair));
	}
	return STATUS_OK;
}

/* After publishing the FFN input, use that slab for the shared product
 * while the CMPs consume it. A plane per rank survives to the next sum. */
void ds41f_sum_expert(struct ds41f_sum_card *sum, uint32_t layer, uint32_t slot)
{
	const struct ds41f_sum_trunk *const t = sum->trunk;
	const uint32_t rows = sum->slab;
	struct ds41f_sum_shared_arguments a = {
		.hidden = t->hidden.byte_offset,
		.operands = t->operands.byte_offset,
		.codes = t->codes.byte_offset,
		.exponents = t->exponents.byte_offset,
		.gate = t->gate.byte_offset,
		.up = t->up.byte_offset,
		.partial = t->partial.byte_offset + slot * t->hidden.byte_count,
		.rows = rows,
		.plane = sum->rows * DS41F_SUM_ROW_BYTES
	};
	for (uint32_t rank = 0; rank < DS41F_SUM_RANKS; rank++)
		for (uint32_t i = 0; i < DS41F_SUM_PROJECTIONS; i++)
			a.weights[rank][i] =
				t->shared[layer][rank][i].byte_offset;
	const uint32_t threads = DS41F_SUM_THREADS;
	prepare_launch_fill(&sum->launches[sum->count++], t->input,
			    rows * DS41F_HIDDEN / threads, 1, threads, 0, &a,
			    sizeof(a));
	prepare_launch_fill(
		&sum->launches[sum->count++], t->gate_up, rows / DS41F_SUM_TILE,
		LINEAR_MERGED_MATRICES * DS41F_EXPERT_INNER / DS41F_SUM_TILE,
		threads,
		RELAXED_WIDE_SHARED_BYTES(DS41F_SUM_TILE, DS41F_HIDDEN), &a,
		sizeof(a));
	prepare_launch_fill(&sum->launches[sum->count++], t->middle,
			    rows * DS41F_SUM_WIDE / threads, DS41F_SUM_RANKS,
			    threads, 0, &a, sizeof(a));
	prepare_launch_fill(
		&sum->launches[sum->count++], t->down, rows / DS41F_SUM_TILE,
		DS41F_SUM_RANKS * DS41F_HIDDEN / DS41F_SUM_TILE, threads,
		RELAXED_WIDE_SHARED_BYTES(DS41F_SUM_TILE, DS41F_SUM_WIDE), &a,
		sizeof(a));
}
