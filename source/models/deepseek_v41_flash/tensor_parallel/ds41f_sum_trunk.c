/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Load the small replicated tensors from rank zero's verified image.
 * Reuse staging only after both transfers have retired. */
#include "ds41f_sum_trunk.h"
#include "ds41f_tp_model.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "models/deepseek_v41_flash/builder/ds41f_builder.h"
#include "models/deepseek_v41_flash/linear/ds41f_linear_records.h"
#include "models/deepseek_v41_flash/moe/ds41f_router_records.h"
#include "engine/library/bf16_linear/dense_linear_records.h"

#include "engine/library/block_scaled_linear/relaxed_linear_records.h"
#include <stdlib.h>
#include <string.h>

_Static_assert((DS41F_SOURCE_LAYERS & DS41F_SUM_QA_LAYERS) == 0,
	       "pool products still read hidden");
_Static_assert(DS41F_SUM_PAIR_BYTES <= (uint64_t)DS41F_SUM_ROW_BYTES,
	       "fits the shared operand slab");

_Static_assert(DS41F_SUM_RANKS == DS41F_STREAMS, "one key per rank");
_Static_assert(__builtin_popcountll(DS41F_ENGRAM_LAYERS) == DS41F_SUM_TABLES,
	       "one matrix set per table");

static struct linear_range area(struct ds41f_sum_card *sum, uint64_t bytes)
{
	return (struct linear_range){ ds41f_take(&sum->bytes, bytes), bytes };
}

struct sum_load {
	struct ds41f_sum_card *sum;
	struct device_card **cards;
	void *scratch;
};

MUST_CHECK static result_status tensor_get(const struct sum_load *load,
					   uint32_t rank,
					   struct linear_range old,
					   struct linear_range *to)
{
	struct ds41f_sum_card *const sum = load->sum;
	if (old.byte_offset == PROGRAM_NOWHERE || old.byte_count == 0)
		return STATUS_INVALID_ARGUMENT;
	if (load->scratch == NULL) {
		*to = area(sum, old.byte_count);
		return to->byte_offset == PROGRAM_NOWHERE ?
			       STATUS_OUT_OF_MEMORY :
			       STATUS_OK;
	}
	if (to->byte_count != old.byte_count)
		return STATUS_INVALID_ARGUMENT;
	result_status status = STATUS_OK;
	for (uint64_t at = 0; at < old.byte_count && status == STATUS_OK;
	     at += DS41F_SUM_STAGING) {
		const uint64_t left = old.byte_count - at;
		const uint64_t bytes =
			left < DS41F_SUM_STAGING ? left : DS41F_SUM_STAGING;
		status = ds41f_sum_transfer(sum, load->cards[rank],
					    old.byte_offset + at, load->scratch,
					    bytes, true);
		status = DS41F_THEN(
			ds41f_sum_transfer(sum, sum->card, to->byte_offset + at,
					   load->scratch, bytes, false));
	}
	return status;
}

MUST_CHECK static result_status shared_get(const struct sum_load *load,
					   const struct ds41f_tp2_model *model,
					   uint32_t layer)
{
	struct ds41f_sum_trunk *const t = load->sum->trunk;
	result_status status = STATUS_OK;
	for (uint32_t rank = 0; rank < DS41F_SUM_RANKS; rank++) {
		const struct ds41f_tensor *const w =
			model->views[rank]->layer_tensors[layer];
		const uint32_t width = rank % DS41F_SUM_PAIR_RANKS ?
					       DS41F_SUM_WIDE :
					       DS41F_SUM_NARROW;
		for (uint32_t i = 0; i < DS41F_SUM_PROJECTIONS; i++) {
			const uint32_t id = DS41F_TENSOR_SHARED_GATE + i;
			const bool down = id == DS41F_TENSOR_SHARED_DOWN;
			if (w[id].weight_format != WEIGHT_FORMAT_E4M3_SCALED ||
			    w[id].shape.input_size !=
				    (down ? width : DS41F_HIDDEN) ||
			    w[id].shape.output_size !=
				    (down ? DS41F_HIDDEN : width))
				return STATUS_UNSUPPORTED;
			status = DS41F_THEN(
				tensor_get(load, rank, w[id].stored,
					   &t->shared[layer][rank][i]));
		}
	}
	if (load->sum->packed) {
		const struct linear_range signs = {
			ds41f_tp_gate_signs(model, layer),
			(uint64_t)DS41F_HIDDEN * EXL3_HALF_BYTES
		};
		status = DS41F_THEN(
			tensor_get(load, 0, signs, &t->signs[layer]));
	}
	return status;
}

result_status ds41f_sum_weights(struct ds41f_sum_card *sum,
				const struct ds41f_tp2_model *model,
				struct device_card **cards, void *scratch)
{
	static const uint32_t weights[] = { DS41F_TENSOR_ATTENTION_MIX,
					    DS41F_TENSOR_ATTENTION_MIX_SCALE,
					    DS41F_TENSOR_ATTENTION_MIX_BASE,
					    DS41F_TENSOR_ATTENTION_NORM,
					    DS41F_TENSOR_FFN_MIX,
					    DS41F_TENSOR_FFN_MIX_SCALE,
					    DS41F_TENSOR_FFN_MIX_BASE,
					    DS41F_TENSOR_FFN_NORM,
					    DS41F_TENSOR_ROUTER,
					    DS41F_TENSOR_ROUTER_BIAS };
	const struct sum_load load = { sum, cards, scratch };
	struct ds41f_sum_trunk *const t = sum->trunk;
	result_status status = STATUS_OK;
	for (uint32_t layer = 0;
	     layer <= DS41F_DECODER_FIRST_LAYER && status == STATUS_OK;
	     layer++) {
		const struct ds41f_tensor *const src =
			model->views[0]->layer_tensors[layer];
		struct linear_range *const dst = t->tensors[layer];
		for (uint32_t i = 0; i < sizeof(weights) / sizeof(weights[0]);
		     i++) {
			const uint32_t id = weights[i];
			if (layer == 0 && id == DS41F_TENSOR_ATTENTION_MIX)
				continue;
			if (layer == DS41F_DECODER_FIRST_LAYER &&
			    id == DS41F_TENSOR_FFN_MIX)
				break;
			status = DS41F_THEN(
				tensor_get(&load, 0, src[id].stored, &dst[id]));
		}
		if (ds41f_sum_has_qa(sum, layer)) {
			const struct ds41f_tensor
				*const q = &src[DS41F_TENSOR_QUERY_DOWN],
				       *const kv = &src[DS41F_TENSOR_WINDOW];
			if (q->weight_format != WEIGHT_FORMAT_E4M3_SCALED ||
			    kv->weight_format != WEIGHT_FORMAT_E4M3_SCALED ||
			    q->shape.input_size != DS41F_HIDDEN ||
			    kv->shape.input_size != DS41F_HIDDEN ||
			    q->shape.output_size != DS41F_QUERY_RANK ||
			    kv->shape.output_size != DS41F_HEAD_DIMS)
				return STATUS_UNSUPPORTED;
			status = DS41F_THEN(
				tensor_get(&load, 0, q->stored,
					   &dst[DS41F_TENSOR_QUERY_DOWN]));
			status = DS41F_THEN(
				tensor_get(&load, 0, kv->stored,
					   &dst[DS41F_TENSOR_WINDOW]));
		}
		if (sum->shared && layer < DS41F_DECODER_FIRST_LAYER)
			status = DS41F_THEN(shared_get(&load, model, layer));
		if ((DS41F_ENGRAM_LAYERS >> layer & 1u) == 0)
			continue;
		status = DS41F_THEN(tensor_get(
			&load, 0, src[DS41F_TENSOR_ENGRAM_QUERY].stored,
			&dst[DS41F_TENSOR_ENGRAM_QUERY]));
		status = DS41F_THEN(tensor_get(
			&load, 0, src[DS41F_TENSOR_ENGRAM_KEY].stored,
			&dst[DS41F_TENSOR_ENGRAM_KEY]));
	}
	return status;
}

/* Private graph arguments for the same arena. The loading plan puts all
 * weights after the largest writable range. */
static void workspace(struct ds41f_sum_card *sum)
{
	struct ds41f_sum_trunk *const t = sum->trunk;
	const uint64_t rows = sum->rows,
		       slab = rows / (uint64_t)DS41F_SUM_SLOTS;
	const uint64_t payload = rows * (uint64_t)DS41F_SUM_ROW_BYTES;
	sum->slab = (uint32_t)slab;
	sum->host_bytes =
		(uint64_t)DS41F_SUM_HEADER + payload + rows * DS41F_SUM_PICKS;
	sum->bytes = DS41F_SUM_INPUT + (DS41F_SUM_RANKS + 1u) * payload;
	sum->capacity = DS41F_SUM_GRAPH_NODES;
	if (sum->shared) {
		/* Unpacked routed partials are binary32. The same receive area
         * serves both sites. The BF16 output follows the widest input. */
		if (!sum->packed)
			sum->bytes += DS41F_SUM_RANKS * payload;
		t->partial = area(sum, DS41F_SUM_RANKS * payload);
		t->operands = area(sum, slab * (uint64_t)DS41F_SUM_ROW_BYTES);
		t->codes = area(sum, slab * DS41F_HIDDEN);
		t->exponents =
			area(sum, slab * DS41F_HIDDEN / DS41F_SUM_QUANT_BLOCK);
		t->gate = area(sum, slab * DS41F_EXPERT_INNER *
					    LINEAR_BFLOAT16_BYTES);
		t->up = area(sum, t->gate.byte_count);
		sum->capacity += DS41F_SUM_PAIRS * DS41F_SUM_SHARED_NODES +
				 DS41F_SUM_QA_NODES;
		if (sum->packed) {
			t->encoded = area(sum, slab * DS41F_SUM_CODE_BYTES);
			t->sums = area(sum, slab * DS41F_SUM_BLOCKS *
						    sizeof(int32_t));
			sum->capacity += DS41F_SUM_PAIRS;
		}
	}
	t->streams = area(sum, rows * DS41F_STREAMS_ROW_BYTES);
	t->pre = area(sum, rows * DS41F_SITE_ROW_BYTES);
	t->post = area(sum, rows * DS41F_SITE_ROW_BYTES);
	t->comb = area(sum, rows * DS41F_COMB_ROW_BYTES);
	for (uint32_t stream = 0; stream < DS41F_STREAMS; stream++)
		t->keys[stream] = area(sum, payload);
	t->addend = area(sum, payload);
	t->mixes = area(sum, slab * DS41F_MIXES_ROW_BYTES);
	t->hidden = area(sum, slab * DS41F_HIDDEN_ROW_BYTES);
	t->scores = area(sum, slab * DS41F_ROUTER_ROW_BYTES);
	t->affinities = area(sum, t->scores.byte_count);
	t->picks = area(sum, slab * DS41F_SUM_PICKS);
	t->gates = area(sum, ds41f_engram_gate_bytes(sum->slab));
}

result_status ds41f_sum_smaller(struct ds41f_sum_card *sum, uint32_t rows)
{
	if (sum == NULL || sum->trunk == NULL || rows == 0 ||
	    rows >= sum->rows || rows % DS41F_SUM_GRANULE != 0 ||
	    rows >= STEP_WIDE_MOST_ROWS)
		return STATUS_INVALID_ARGUMENT;
	const uint32_t index = rows / DS41F_SUM_GRANULE - 1u;
	if (sum->smaller[index] != NULL)
		return STATUS_INVALID_ARGUMENT;
	struct ds41f_sum_card *const small = malloc(sizeof(*small));
	if (small == NULL)
		return STATUS_OUT_OF_MEMORY;
	*small = *sum;
	memset((void *)small->smaller, 0, sizeof(small->smaller));
	memset(small->sums, 0, sizeof(small->sums));
	small->count = 0;
	small->program = NULL;
	small->merged = NULL;
	sum->smaller[index] = small;
	small->rows = rows;
	small->launches = calloc(sum->capacity, sizeof(*small->launches));
	small->trunk = malloc(sizeof(*small->trunk));
	if (small->launches == NULL || small->trunk == NULL)
		return STATUS_OUT_OF_MEMORY;
	*small->trunk = *sum->trunk;
	workspace(small);
	if (small->bytes > sum->trunk->gates.byte_offset +
				   sum->trunk->gates.byte_count ||
	    small->host_bytes > sum->host_bytes ||
	    small->capacity != sum->capacity)
		return STATUS_INVALID_ARGUMENT;
	/* Weights still follow the largest workspace in the shared arena. */
	small->bytes = sum->bytes;
	small->host_bytes = sum->host_bytes;
	return STATUS_OK;
}

result_status ds41f_sum_layout(struct ds41f_sum_card *sum,
			       const struct ds41f_tp2_model *model)
{
	if (!model->canonical->engram_split || sum->trunk != NULL)
		return STATUS_UNSUPPORTED;
	struct ds41f_sum_trunk *const t = calloc(1, sizeof(*t));
	if (t == NULL)
		return STATUS_OUT_OF_MEMORY;
	sum->trunk = t;
	sum->shared =
		(model->canonical->prefill_fast_math & DS41F_FAST_EXPERTS) != 0;
	sum->packed = (model->canonical->prefill_fast_math & DS41F_FAST_SUMS) !=
		      0;
	workspace(sum);
	return ds41f_sum_weights(sum, model, NULL, NULL);
}

result_status ds41f_sum_kernels(struct ds41f_sum_card *sum)
{
	struct ds41f_sum_trunk *const t = sum->trunk;
	const struct backend_operations *const backend = sum->backend;
	struct device_card *const card = sum->card;
	result_status status =
		ds41f_hyper_kernels_prepare(backend, card, &t->hyper);
	status = DS41F_THEN(
		ds41f_engram_split_kernels_prepare(backend, card, &t->engram));
	status = DS41F_THEN(backend->kernel_prepare(
		card, DS41F_MODULE_DENSE_LINEAR, "dense_linear_float32_wide_4",
		sizeof(struct dense_linear_arguments), &t->mix));
	status = DS41F_THEN(backend->kernel_prepare(
		card, DS41F_MODULE_DENSE_LINEAR, DS41F_KERNEL_DENSE_ROUTER,
		sizeof(struct dense_linear_arguments), &t->router));
	status = DS41F_THEN(backend->kernel_prepare(
		card, DS41F_MODULE_ROUTER, "router_wide_select",
		sizeof(struct router_wide_arguments), &t->select));
	if (sum->shared) {
		const struct {
			const char *name;
			uint32_t *handle;
		} shared[] = { { "sum_input", &t->input },
			       { "sum_gate", &t->gate_up },
			       { "sum_middle", &t->middle },
			       { "sum_down", &t->down } };
		for (uint32_t i = 0; i < DS41F_SUM_SHARED_NODES; i++)
			status = DS41F_THEN(backend->kernel_prepare(
				card, DS41F_SUM_NATIVE_MODULE, shared[i].name,
				DS41F_SUM_SHARED_BYTES, shared[i].handle));
		status = DS41F_THEN(backend->kernel_prepare(
			card, DS41F_SUM_NATIVE_MODULE, DS41F_SUM_QA_KERNEL,
			sizeof(struct trunk_ordered_pair_arguments), &t->qa));
		if (sum->packed)
			status = DS41F_THEN(backend->kernel_prepare(
				card, DS41F_SUM_WIRE_MODULE, "sum_encode",
				sizeof(struct ds41f_sum_return_arguments),
				&t->encode));
	}
	if (sum->shared || sum->packed)
		status = DS41F_THEN(backend->kernel_prepare(
			card, DS41F_SUM_WIRE_MODULE, "sum_fold",
			sizeof(struct ds41f_sum_fold_arguments), &t->fold));
	return status;
}
