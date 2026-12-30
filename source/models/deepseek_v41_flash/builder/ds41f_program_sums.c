/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "ds41f_program_internal.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_sum_trunk.h"
#include "engine/backend/copy_records.h"
#include "engine/library/prepare_checks.h"

static void copy_set(struct kernel_launch *launch, uint64_t from_word,
		     uint64_t from, uint64_t to_word, uint64_t to,
		     uint64_t bytes)
{
	const struct exchange_copy_arguments copy = { { from_word, from },
						      { to_word, to },
						      bytes };
	*launch = (struct kernel_launch){ .kernel = BACKEND_COPY,
					  .argument_byte_count = sizeof(copy) };
	memcpy(launch->argument, &copy, sizeof(copy));
}

/* The initial residual (after layer zero's first mix) and the n-gram
 * value are already on every rank. Each sends its own quarter, across
 * the four ranks, before posting the first slab of that half. */
MUST_CHECK static result_status seed(struct ds41f_builder *b, uint32_t rank,
				     struct linear_range from,
				     struct linear_range to)
{
	const struct ds41f_sum_card *const sum = b->sum;
	const uint64_t bytes = to.byte_count / DS41F_SUM_BANKS;
	const uint64_t part = bytes / DS41F_SUM_RANKS;
	struct kernel_launch *const launch = ds41f_slots(b, 1);
	if (launch == NULL || from.byte_count < bytes ||
	    from.byte_offset > sum->control[rank] - bytes)
		return STATUS_INVALID_ARGUMENT;
	copy_set(launch, EXCHANGE_OWN_ARENA, from.byte_offset + rank * part,
		 sum->control[rank] + offsetof(struct ds41f_sum_control, peer),
		 to.byte_offset + ds41f_selected_half(b) * bytes + rank * part,
		 part);
	return STATUS_OK;
}

result_status ds41f_sum_keys(struct ds41f_builder *b, struct linear_range key,
			     struct linear_range value)
{
	const struct ds41f_sum_card *const sum = b->sum;
	const uint32_t rank = b->card, half = ds41f_selected_half(b);
	const uint64_t bytes =
		(uint64_t)b->rows * (uint64_t)DS41F_SUM_ROW_BYTES;
	struct kernel_launch *const launch = ds41f_slots(b, 1);
	if (launch == NULL || rank >= DS41F_SUM_RANKS ||
	    half >= DS41F_SUM_BANKS || key.byte_count != bytes ||
	    key.byte_offset > sum->control[rank] - bytes ||
	    bytes * DS41F_SUM_BANKS != sum->trunk->keys[rank].byte_count)
		return STATUS_INVALID_ARGUMENT;
	copy_set(launch, EXCHANGE_OWN_ARENA, key.byte_offset,
		 sum->control[rank] + offsetof(struct ds41f_sum_control, peer),
		 sum->trunk->keys[rank].byte_offset + half * bytes, bytes);
	return seed(b, rank, value, sum->trunk->addend);
}

MUST_CHECK static result_status seeds(struct ds41f_builder *b, uint32_t rank,
				      uint32_t layer, bool ring)
{
	const struct ds41f_sum_trunk *const t = b->sum->trunk;
	if (!ring && layer == 0) {
		result_status status =
			seed(b, rank, DS41F_ARRAY(STREAMS), t->streams);
		status = DS41F_THEN(
			seed(b, rank, DS41F_ARRAY(CARRIED_PRE), t->pre));
		status = DS41F_THEN(seed(b, rank, DS41F_ARRAY(POST), t->post));
		return DS41F_THEN(seed(b, rank, DS41F_ARRAY(COMB), t->comb));
	}
	if (ring && (DS41F_ENGRAM_LAYERS >> (layer + 1u) & 1u) != 0) {
		result_status status = ds41f_tp2_layer_select(b, layer + 1u);
		status = DS41F_THEN(ds41f_engram_launches(b, layer + 1u,
							  DS41F_ENGRAM_STEPS));
		return DS41F_THEN(ds41f_tp2_layer_select(b, layer));
	}
	return STATUS_OK;
}

static uint64_t picks_at(const struct ds41f_sum_card *sum, uint32_t slot)
{
	return (uint64_t)DS41F_SUM_HEADER +
	       (uint64_t)sum->rows * (uint64_t)DS41F_SUM_ROW_BYTES +
	       (uint64_t)slot * sum->slab * DS41F_SUM_PICKS;
}

/* The last reply publishes the layer 20 mix. A WIDE step ends after
 * its state writes. A padded FULL continues from these residuals. The
 * PRO leaves them live until the next serialized front. */
MUST_CHECK static result_status suffix(struct ds41f_builder *b)
{
	const struct ds41f_sum_card *const sum = b->sum;
	const struct ds41f_sum_trunk *const t = sum->trunk;
	const uint64_t peer = sum->control[b->card] +
			      offsetof(struct ds41f_sum_control, peer);
	const struct {
		struct linear_range from;
		enum ds41f_array array;
		uint32_t width;
	} ranges[] = {
		{ t->streams, DS41F_ARRAY_STREAMS, DS41F_STREAMS_ROW_BYTES },
		{ t->pre, DS41F_ARRAY_CARRIED_PRE, DS41F_SITE_ROW_BYTES },
		{ t->post, DS41F_ARRAY_POST, DS41F_SITE_ROW_BYTES },
		{ t->comb, DS41F_ARRAY_COMB, DS41F_COMB_ROW_BYTES }
	};
	for (uint32_t i = 0; i < sizeof(ranges) / sizeof(ranges[0]); i++) {
		const uint32_t rows = ds41f_upper_rows(sum->rows);
		const uint64_t bytes = (uint64_t)rows * ranges[i].width;
		const uint64_t skip =
			(uint64_t)(sum->rows - rows) * ranges[i].width;
		const uint64_t to =
			b->plan->cards[b->card].array_offset[ranges[i].array];
		struct kernel_launch *const next = ds41f_slots(b, 1);
		if (next == NULL || ranges[i].from.byte_count != skip + bytes ||
		    b->arena < skip + bytes || to > b->arena - skip - bytes)
			return STATUS_INVALID_ARGUMENT;
		copy_set(next, peer, ranges[i].from.byte_offset + skip,
			 EXCHANGE_OWN_ARENA, to + skip, bytes);
	}
	return STATUS_OK;
}

/* The split graph joins the other half here. Use the picks, or the
 * last row of hidden or KV, as that join's copy node. */
result_status ds41f_sum_join(struct ds41f_builder *b, bool ffn)
{
	const struct ds41f_sum_card *const sum = b->sum;
	const uint32_t half = ds41f_selected_half(b);
	struct kernel_launch *const launch = ds41f_slots(b, 1);
	if (half >= DS41F_SUM_BANKS || launch == NULL ||
	    b->rows != sum->rows / DS41F_SUM_BANKS)
		return STATUS_INVALID_ARGUMENT;
	if (ffn && ds41f_sum_has_qa(sum, b->tensor_layer->layer_index + 1u)) {
		const uint64_t slot = (half + 1u) * DS41F_SUM_HALF_SLABS - 1u;
		const uint64_t host =
			(uint64_t)DS41F_SUM_HEADER +
			slot * sum->slab * (uint64_t)DS41F_SUM_ROW_BYTES +
			(uint64_t)sum->slab * DS41F_SUM_PAIR_BYTES -
			DS41F_SUM_KV_BYTES;
		const uint64_t to =
			DS41F_ARRAY(WINDOW_INPUT).byte_offset +
			(uint64_t)(b->rows - 1u) * DS41F_SUM_KV_BYTES;
		copy_set(launch, sum->control[b->card], host,
			 EXCHANGE_OWN_ARENA, to, DS41F_SUM_KV_BYTES);
		return STATUS_OK;
	}
	const uint64_t last =
		(uint64_t)(b->rows - 1u) * (uint64_t)DS41F_SUM_ROW_BYTES;
	const uint64_t host =
		ffn ? DS41F_SUM_HEADER + half * b->rows * DS41F_SUM_ROW_BYTES +
				last :
		      picks_at(sum, half * DS41F_SUM_HALF_SLABS);
	const uint64_t to = ffn ? DS41F_ARRAY(HIDDEN).byte_offset + last :
				  DS41F_ARRAY(ROUTER_PICKS).byte_offset;
	copy_set(launch, sum->control[b->card], host, EXCHANGE_OWN_ARENA, to,
		 ffn ? (uint64_t)DS41F_SUM_ROW_BYTES :
		       b->rows * DS41F_SUM_PICKS);
	if (ffn && b->made->program.padded_full &&
	    half + 1u == DS41F_SUM_BANKS &&
	    b->tensor_layer->layer_index + 1u == DS41F_DECODER_FIRST_LAYER)
		return suffix(b);
	return STATUS_OK;
}

/* One slab's forward and return legs. The receiving graph is built once
 * in rank zero's walk. Its next slab can begin as soon as the return word
 * is published. A rank downloads beside its own remaining uploads. */
MUST_CHECK static result_status slab_put(struct ds41f_builder *b,
					 const struct ds41f_sum_arguments *a,
					 uint64_t source, uint64_t output,
					 bool last)
{
	struct ds41f_sum_card *const sum = b->sum;
	const uint64_t offset = (uint64_t)a->first * DS41F_SUM_VECTOR_BYTES;
	const uint64_t bytes = sum->trunk->hidden.byte_count;
	const uint64_t host =
		(uint64_t)DS41F_SUM_HEADER + (uint64_t)a->slot * bytes;
	const bool routed = a->ring && sum->shared;
	const bool encoded = !a->ring && sum->shared && sum->packed;
	const uint64_t codes = sum->slab * DS41F_SUM_CODE_BYTES;
	const uint64_t send = sum->packed ? codes :
			      routed	  ? DS41F_SUM_FP32_RATIO * bytes :
					    bytes;
	const bool qa =
		a->ring &&
		ds41f_sum_has_qa(sum, b->tensor_layer->layer_index + 1u);
	const uint64_t receive =
		qa	? (uint64_t)sum->slab * DS41F_SUM_PAIR_BYTES :
		encoded ? codes :
			  bytes;
	const uint64_t slab = a->slot % DS41F_SUM_HALF_SLABS;
	const uint64_t stride = send * DS41F_SUM_HALF_SLABS;
	const uint32_t layer = b->tensor_layer->layer_index;
	const struct ds41f_sum_trunk *const t = sum->trunk;
	if (a->rank == 0 && sum->program == NULL) {
		const bool engram =
			a->ring &&
			(DS41F_ENGRAM_LAYERS >>
				 (b->tensor_layer->layer_index + 1u) &
			 1u) != 0;
		const uint32_t needed = DS41F_SUM_SITES_NODES +
					(!a->ring && sum->shared ?
						 DS41F_SUM_SHARED_NODES :
						 0u) +
					(encoded || qa ? 1u : 0u) +
					(!a->ring ? DS41F_SUM_ROUTE_NODES :
					 engram	  ? DS41F_SUM_ENGRAM_NODES :
						    0u);
		if (sum->launches == NULL || sum->count > sum->capacity ||
		    sum->capacity - sum->count < needed)
			return STATUS_INVALID_ARGUMENT;
		ds41f_sum_launch_set(&sum->launches[sum->count++], sum->arrive,
				     a, false);
		if (sum->packed || routed) {
			const struct ds41f_sum_fold_arguments fold = {
				a->input + slab * send,
				a->output + offset,
				routed ? t->partial.byte_offset +
						 a->slot * bytes :
					 0,
				sum->slab,
				(uint32_t)stride,
				a->ring,
				sum->packed
			};
			prepare_launch_fill(
				&sum->launches[sum->count++], t->fold,
				(uint32_t)bytes / DS41F_SUM_VECTOR_BYTES /
					DS41F_SUM_THREADS,
				1u, DS41F_SUM_THREADS, 0, &fold, sizeof(fold));
		} else
			ds41f_sum_launch_set(&sum->launches[sum->count++],
					     sum->reduce, a, true);
		const result_status status = ds41f_sum_slab(b, a);
		if (status != STATUS_OK)
			return status;
		if (!a->ring)
			copy_set(&sum->launches[sum->count++],
				 EXCHANGE_OWN_ARENA,
				 sum->trunk->picks.byte_offset, 0,
				 picks_at(sum, a->slot),
				 sum->trunk->picks.byte_count);
		if (encoded) {
			const struct ds41f_sum_return_arguments code = {
				t->hidden.byte_offset,
				t->signs[layer].byte_offset,
				t->encoded.byte_offset,
				t->sums.byte_offset,
				sum->slab,
				b->plan->fitq2_step_floor[layer]
			};
			prepare_launch_fill(&sum->launches[sum->count++],
					    t->encode, sum->slab, 1u,
					    DS41F_SUM_OPERAND_THREADS, 0, &code,
					    sizeof(code));
		}
		copy_set(&sum->launches[sum->count++], EXCHANGE_OWN_ARENA,
			 qa	 ? t->operands.byte_offset :
			 encoded ? t->encoded.byte_offset :
				   t->hidden.byte_offset,
			 0, host, receive);
		ds41f_sum_launch_set(&sum->launches[sum->count++], sum->reply,
				     a, false);
		if (!a->ring && sum->shared)
			ds41f_sum_expert(sum, layer, a->slot);
	}
	struct kernel_launch *next =
		ds41f_slots(b, DS41F_SUM_NODES + (qa ? 1u : 0u));
	if (next == NULL)
		return STATUS_INVALID_ARGUMENT;
	copy_set(next++, EXCHANGE_OWN_ARENA, source + slab * send,
		 a->control + offsetof(struct ds41f_sum_control, peer),
		 a->input + a->rank * stride + slab * send, send);
	ds41f_sum_launch_set(next, sum->post[a->rank], a, false);
	next++->priority = b->tensor_layer->exchange_priority;
	ds41f_sum_launch_set(next, sum->receive[a->rank], a, false);
	next->priority = b->tensor_layer->exchange_priority;
	next++->reply = LAUNCH_REPLY;
	if (qa) {
		const uint64_t q = (uint64_t)sum->slab * DS41F_SUM_QA_BYTES;
		const uint64_t kv = (uint64_t)sum->slab * DS41F_SUM_KV_BYTES;
		copy_set(next, a->control, host, EXCHANGE_OWN_ARENA,
			 DS41F_ARRAY(QUERY_RANK).byte_offset + slab * q, q);
		next++->reply = LAUNCH_REPLY;
		copy_set(next, a->control, host + q, EXCHANGE_OWN_ARENA,
			 DS41F_ARRAY(WINDOW_INPUT).byte_offset + slab * kv,
			 kv - (last ? DS41F_SUM_KV_BYTES : 0u));
	} else
		copy_set(next, a->control, host, EXCHANGE_OWN_ARENA,
			 output + slab * receive,
			 receive -
				 (last && a->ring ? DS41F_SUM_ROW_BYTES : 0u));
	next->reply = last ? LAUNCH_REPLY_JOIN : LAUNCH_REPLY;
	return STATUS_OK;
}

result_status ds41f_sum_exchange(struct ds41f_builder *b, uint64_t source,
				 uint64_t output, bool ring)
{
	struct ds41f_sum_card *const sum = b->sum;
	const uint32_t rank = b->tensor_layer->rank;
	const uint32_t bank = b->chunk_view - b->half_view_first;
	const uint32_t layer = b->tensor_layer->layer_index;
	const uint32_t ordinal =
		(DS41F_SUM_SITES * layer + (ring ? 1u : 0u)) * DS41F_SUM_BANKS +
		bank;
	const uint32_t bytes = b->rows * DS41F_SUM_ROW_BYTES;
	const uint32_t slabs = DS41F_SUM_HALF_SLABS;
	const bool fp32 = ring && sum->shared;
	const uint64_t input_bytes = fp32 ? DS41F_SUM_FP32_RATIO * bytes :
					    bytes;
	const uint64_t bank_bytes = sum->shared && !sum->packed ?
					    DS41F_SUM_FP32_RATIO * bytes :
					    bytes;
	if (rank != b->card || rank >= DS41F_SUM_RANKS ||
	    bank >= DS41F_SUM_BANKS || layer >= DS41F_DECODER_FIRST_LAYER ||
	    ordinal != sum->sums[rank] ||
	    b->rows != sum->rows / DS41F_SUM_BANKS ||
	    input_bytes > sum->control[rank] ||
	    source > sum->control[rank] - input_bytes ||
	    output > sum->control[rank] - bytes ||
	    b->arena < sum->control[rank] + DS41F_SUM_LINE ||
	    (source != output &&
	     (source < output ? output - source : source - output) < bytes))
		return STATUS_INVALID_ARGUMENT;
	const result_status seeded = seeds(b, rank, layer, ring);
	if (seeded != STATUS_OK)
		return seeded;
	if (sum->packed) {
		/* The old CE output is free, even when a reply into hidden
         * overlaps the remaining uploads of the same half. */
		const struct ordered_push_arguments *const inbox =
			&b->tensor_layer->collectives[ring ? 1u : 0u].arguments;
		const uint64_t scratch =
			inbox->region_offset + inbox->output_offset;
		const uint64_t packed_bytes =
			(uint64_t)b->rows * DS41F_SUM_CODE_BYTES;
		if (scratch > sum->control[rank] - packed_bytes ||
		    (output < scratch ? scratch - output < bytes :
					output - scratch < packed_bytes) ||
		    (source < scratch ? scratch - source < input_bytes :
					source - scratch < packed_bytes))
			return STATUS_INVALID_ARGUMENT;
		struct kernel_launch *const launch = ds41f_slots(b, 1);
		if (launch == NULL)
			return STATUS_INVALID_ARGUMENT;
		const struct ds41f_sum_pack_arguments pack = { source, scratch,
							       sum->slab,
							       fp32 };
		prepare_launch_fill(
			launch, sum->pack[rank],
			bytes / DS41F_SUM_VECTOR_BYTES / DS41F_SUM_THREADS, 1,
			DS41F_SUM_THREADS, 0, &pack, sizeof(pack));
		source = scratch;
	}
	for (uint32_t slab = 0; slab < slabs; slab++) {
		const struct ds41f_sum_arguments a = {
			.control = sum->control[rank],
			.step = DS41F_ARRAY(STEP).byte_offset,
			.deadline = DS41F_TP2_DEADLINE_CYCLES,
			.input = DS41F_SUM_INPUT +
				 (uint64_t)bank * DS41F_SUM_RANKS * bank_bytes,
			.output = DS41F_SUM_INPUT +
				  (uint64_t)DS41F_SUM_BANKS * DS41F_SUM_RANKS *
					  bank_bytes +
				  (uint64_t)bank * bytes,
			.slot = bank * slabs + slab,
			.rank = rank,
			.tag = ordinal * slabs + slab,
			.stride = bytes / DS41F_SUM_VECTOR_BYTES,
			.first = slab * sum->slab * DS41F_SUM_ROW_BYTES /
				 DS41F_SUM_VECTOR_BYTES,
			.ring = ring
		};
		const result_status status =
			slab_put(b, &a, source, output, slab + 1u == slabs);
		if (status != STATUS_OK)
			return status;
	}
	sum->sums[rank]++;
	return STATUS_OK;
}
