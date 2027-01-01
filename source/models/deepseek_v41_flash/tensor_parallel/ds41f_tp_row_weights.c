/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include <stdlib.h>
#include <string.h>

#include "ds41f_tp_row_weights.h"
#include "models/deepseek_v41_flash/engram/ds41f_engram_rows_records.h"
#include "engine/backend/copy_records.h"
#include "engine/program/arena_cursor.h"

#define ROW_MIB (1ull << 20u)
#define ROW_WORK_BYTES \
	(86u *         \
	 ROW_MIB) /* Between turns park streams, pre and selection here. */
#define ROW_SPARE_BYTES \
	(256u * ROW_MIB) /* graph and exchange allowances, outside the arena */

static const uint32_t matrices[DS41F_ROW_MATRICES] = {
	DS41F_TENSOR_QUERY_UP, DS41F_TENSOR_OUTPUT_GROUPS, DS41F_TENSOR_OUTPUT,
	DS41F_TENSOR_ENGRAM
};

static struct linear_range take(uint64_t *next, uint64_t bytes)
{
	return (struct linear_range){
		arena_take(next, bytes, DS41F_ARRAY_ALIGNMENT_BYTES), bytes
	};
}

static bool has_matrix(uint32_t layer, uint32_t kind)
{
	return kind != DS41F_ROW_ENGRAM_KEY ||
	       (DS41F_ENGRAM_LAYERS & DS41F_BIT(layer)) != 0;
}

result_status ds41f_tp_row_reserve(struct ds41f_tp2_model *model)
{
	const struct ds41f_tp2_model_description *const d = &model->description;
	if (!d->batch || d->tensor_layout != DS41F_TP_LAYOUT_QUAD_ALL ||
	    !d->embedding_in_host || !d->engram_split || !d->index_key_shares ||
	    d->elastic_sessions || d->decode_lane || d->sum_card || d->images ||
	    d->limits.row_capacity != DS41F_TP_SPLIT_MOST_ROWS ||
	    d->limits.context_token_limit != DS41F_CONTEXT_MOST ||
	    d->limits.session_capacity != DS41F_ROW_OWNERS)
		return STATUS_UNSUPPORTED;
	model->row_attention = calloc(1, sizeof(*model->row_attention));
	if (!model->row_attention)
		return STATUS_OUT_OF_MEMORY;
	const uint64_t held = size_add(
		d->kept_free_bytes,
		size_add(ROW_SPARE_BYTES,
			 ds41f_tp_batch_graph_bytes(d->limits.row_capacity,
						    d->tail_rows)));
	for (uint32_t dst = 0; dst < DS41F_ROW_OWNERS; dst++) {
		struct ds41f_row_weights *const w =
			&model->row_attention->card[dst];
		struct ds41f_tp2_stage_plan *const stage = model->stages[dst];
		const uint64_t base = stage->model->cards[dst].arena_byte_count;
		uint64_t next =
			size_round_up(base, DS41F_ARRAY_ALIGNMENT_BYTES);
		if (stage->model->pool_records || stage->model->key_records ||
		    d->cards[dst].arithmetic_class != ARITHMETIC_CLASS_SM_80)
			return STATUS_UNSUPPORTED;
		w->peers = take(&next, DS41F_ROW_OWNERS * sizeof(uint64_t))
				   .byte_offset;
		w->workspace = take(&next, ROW_WORK_BYTES);
		w->table_rows =
			take(&next, (uint64_t)__builtin_popcountll(
					    DS41F_ENGRAM_LAYERS) *
					    (uint64_t)DS41F_TP_SPLIT_MOST_ROWS *
					    DS41F_ENGRAM_ROWS_PER_TOKEN *
					    DS41F_ENGRAM_ROWS_ROW_BYTES);
		for (uint32_t layer = 0; layer < DS41F_CANDIDATE_SOURCE;
		     layer++) {
			if ((DS41F_KEY_SHARE_LAYERS & DS41F_BIT(layer)) != 0)
				w->dense_keys[layer] = take(
					&next,
					(uint64_t)d->limits.context_token_limit /
						DS41F_POOLED_RATIO *
						DS41F_KEY_BYTES);
			for (uint32_t kind = 0; kind < DS41F_ROW_MATRICES;
			     kind++) {
				if (!has_matrix(layer, kind))
					continue;
				for (uint32_t src = 0; src < DS41F_ROW_OWNERS;
				     src++) {
					const struct ds41f_plan *const plan =
						model->stages[src]->model;
					const struct ds41f_tensor *const tensor =
						&plan->layer_tensors
							 [layer][matrices[kind]];
					const uint64_t bytes =
						tensor->stored.byte_count;
					if (tensor->weight_format !=
						    WEIGHT_FORMAT_E4M3_SCALED ||
					    !bytes ||
					    size_add(tensor->stored.byte_offset,
						     bytes) >
						    plan->cards[src]
							    .arena_byte_count)
						return STATUS_UNSUPPORTED;
					w->matrix[layer][kind][src] =
						src == dst ? tensor->stored :
							     take(&next, bytes);
				}
			}
		}
		if (next == UINT64_MAX ||
		    size_add(next - base, held) > model->fit_free_bytes[dst])
			return STATUS_OUT_OF_MEMORY;
		const result_status status =
			ds41f_tp_row_stage_end(stage, next);
		if (status != STATUS_OK)
			return status;
		model->fit_free_bytes[dst] -= next - base;
	}
	return STATUS_OK;
}

result_status
ds41f_tp_row_replicate(const struct ds41f_tp2_model *model,
		       const struct ds41f_tp2_model_load_request *request)
{
	const struct backend_operations *const backend = request->backend;
	const struct ds41f_row_weights *const weights =
		model->row_attention->card;
	for (uint32_t src = 0; src < DS41F_ROW_OWNERS; src++) {
		for (uint32_t dst = 0; dst < DS41F_ROW_OWNERS; dst++) {
			if (src == dst)
				continue;
			const result_status status = backend->peer_connect(
				request->cards[src], request->cards[dst], 0,
				weights[src].peers + dst * sizeof(uint64_t));
			if (status != STATUS_OK)
				return status;
		}
	}
	/* Issue one layer per source in turn. No destination is read while it is being filled. */
	for (uint32_t layer = 0; layer < DS41F_CANDIDATE_SOURCE; layer++) {
		for (uint32_t src = 0; src < DS41F_ROW_OWNERS; src++) {
			struct kernel_launch copies[DS41F_ROW_MATRICES *
						    (DS41F_ROW_OWNERS - 1u)] = {
				0
			};
			uint32_t count = 0;
			for (uint32_t hop = 1; hop < DS41F_ROW_OWNERS; hop++) {
				const uint32_t dst =
					(src + hop) % DS41F_ROW_OWNERS;
				for (uint32_t kind = 0;
				     kind < DS41F_ROW_MATRICES; kind++) {
					if (!has_matrix(layer, kind))
						continue;
					const struct linear_range from =
						weights[src].matrix[layer][kind]
								   [src];
					const struct linear_range to =
						weights[dst].matrix[layer][kind]
								   [src];
					const struct exchange_copy_arguments copy = {
						{ EXCHANGE_OWN_ARENA,
						  from.byte_offset },
						{ weights[src].peers +
							  dst * sizeof(uint64_t),
						  to.byte_offset },
						from.byte_count
					};
					struct kernel_launch *const launch =
						&copies[count++];
					launch->kernel = BACKEND_COPY;
					launch->argument_byte_count =
						sizeof(copy);
					memcpy(launch->argument, &copy,
					       sizeof(copy));
				}
			}
			const result_status status = backend->launch_run(
				request->cards[src], copies, count);
			if (status != STATUS_OK)
				return status;
		}
	}
	return STATUS_OK;
}
