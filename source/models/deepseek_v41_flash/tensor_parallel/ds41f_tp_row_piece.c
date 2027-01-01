/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "ds41f_tp_row_piece.h"

#define GROUP_HEADS (DS41F_HEADS_VALUE / DS41F_ROW_OWNERS)
#define GROUP_OUTPUTS (DS41F_OUTPUT_GROUPS / DS41F_ROW_OWNERS)
#define PARTIAL_BYTES ((uint64_t)LINEAR_WIDE_MOST_ROWS * DS41F_HIDDEN_ROW_BYTES)
#define POOL_PART_ROWS (LINEAR_WIDE_MOST_ROWS / DS41F_ROW_OWNERS)
#define DENSE_ENTRIES (DS41F_CONTEXT_MOST / DS41F_POOLED_RATIO)

bool ds41f_tp_row_group_bind(const struct ds41f_row_weights *weights,
			     uint32_t layer, uint32_t rank,
			     struct ds41f_tp_row_group *group)
{
	if (!weights || !group || layer >= DS41F_CANDIDATE_SOURCE ||
	    rank >= DS41F_ROW_OWNERS ||
	    weights->workspace.byte_count < DS41F_ROW_OWNERS * PARTIAL_BYTES)
		return false;
	struct ordered_push_arguments *sum = &group->sum.collective;
	if (group->query.row_count != LINEAR_WIDE_MOST_ROWS ||
	    group->groups.row_count != LINEAR_WIDE_MOST_ROWS ||
	    group->output.row_count != LINEAR_WIDE_MOST_ROWS ||
	    group->query.output_size != GROUP_HEADS * DS41F_HEAD_DIMS ||
	    group->query.output_offset != group->rotate.heads_offset ||
	    group->rotate.head_count != GROUP_HEADS ||
	    group->rotate.heads_row_heads != GROUP_HEADS ||
	    group->rotate.heads_first_head ||
	    group->core.output_row_heads != GROUP_HEADS ||
	    group->core.queries_offset != group->rotate.queries_offset ||
	    group->core.output_offset != group->groups.values_offset ||
	    group->core.step_row_first || group->core.cone_layer ||
	    group->groups.segment_count != GROUP_OUTPUTS ||
	    group->groups.output_offset != group->output.values_offset ||
	    group->groups.output_size != group->output.input_size ||
	    group->output.output_size != DS41F_HIDDEN ||
	    sum->rank_count != DS41F_ROW_OWNERS ||
	    sum->payload_format != ORDERED_PUSH_BF16 ||
	    sum->element_count != LINEAR_WIDE_MOST_ROWS * DS41F_HIDDEN ||
	    sum->step_offset != group->core.step_offset)
		return false;
	group->query.weights_offset =
		weights->matrix[layer][DS41F_ROW_QUERY][rank].byte_offset;
	group->groups.weights_offset =
		weights->matrix[layer][DS41F_ROW_GROUPS][rank].byte_offset;
	group->output.weights_offset =
		weights->matrix[layer][DS41F_ROW_OUTPUT][rank].byte_offset;
	group->rotate.first_head = group->core.first_head = rank * GROUP_HEADS;
	if (rank != 0) {
		group->rotate.index_head_count = 0;
		group->rotate.index_heads_offset = 0;
		group->rotate.index_queries_offset = 0;
	}
	/* The original post reads this output. No intermediate BF16 join or ring reorder. */
	sum->region_offset = 0;
	sum->output_offset = group->output.output_offset;
	sum->inbox_offset = weights->workspace.byte_offset;
	sum->inbox_rank_stride = PARTIAL_BYTES;
	sum->rank = rank;
	group->output.output_offset = sum->inbox_offset + rank * PARTIAL_BYTES;
	return true;
}

bool ds41f_tp_row_gate_bind(const struct ds41f_row_weights *weights,
			    uint32_t layer, uint32_t rank,
			    struct trunk_relaxed_quantized_arguments *product,
			    struct ds41f_engram_own_gate_arguments *gate)
{
	if (!weights || !product || !gate || layer >= DS41F_CANDIDATE_SOURCE ||
	    !(DS41F_ENGRAM_LAYERS & DS41F_BIT(layer)) ||
	    rank >= DS41F_ROW_OWNERS ||
	    product->output_size[0] != DS41F_HIDDEN ||
	    product->output_size[1] ||
	    product->row_count != LINEAR_WIDE_MOST_ROWS ||
	    product->output_offset[0] != gate->key_offset)
		return false;
	product->weights_offset[0] =
		weights->matrix[layer][DS41F_ROW_ENGRAM_KEY][rank].byte_offset;
	gate->stream = rank;
	return true;
}

bool ds41f_tp_row_pool_part(struct dense_linear_arguments *product,
			    uint32_t local_rank, uint32_t part)
{
	if (!product || local_rank >= DS41F_ROW_OWNERS ||
	    part >= DS41F_ROW_OWNERS || product->row_count != POOL_PART_ROWS ||
	    product->output_size != DS41F_HEAD_DIMS ||
	    product->input_size != DS41F_HIDDEN)
		return false;
	const uint64_t input =
		(uint64_t)POOL_PART_ROWS * DS41F_HIDDEN_ROW_BYTES;
	const uint64_t output =
		(uint64_t)POOL_PART_ROWS * DS41F_HEAD_DIMS * DS41F_F32;
	if (product->rows_offset < local_rank * input ||
	    product->output_offset < local_rank * output)
		return false;
	product->rows_offset =
		product->rows_offset - local_rank * input + part * input;
	product->output_offset =
		product->output_offset - local_rank * output + part * output;
	return true;
}

static bool dense_view(const struct ds41f_row_weights *weights, uint32_t layer)
{
	return weights && layer < DS41F_CANDIDATE_SOURCE &&
	       (DS41F_KEY_SHARE_LAYERS & DS41F_BIT(layer)) &&
	       weights->dense_keys[layer].byte_count ==
		       (uint64_t)DENSE_ENTRIES * DS41F_KEY_BYTES;
}

bool ds41f_tp_row_key_bind(const struct ds41f_row_weights *weights,
			   uint32_t layer,
			   struct ds41f_attention_key_arguments *key)
{
	if (!key || !dense_view(weights, layer) ||
	    key->ratio != DS41F_POOLED_RATIO || !key->key_share ||
	    key->context_token_limit != DS41F_CONTEXT_MOST)
		return false;
	key->keys_offset = weights->dense_keys[layer].byte_offset;
	key->keys_session_stride = 0;
	key->key_share = 0;
	return true;
}

bool ds41f_tp_row_scan_bind(const struct ds41f_row_weights *weights,
			    uint32_t layer, uint64_t scratch_end,
			    struct ds41f_index_scan_arguments_record *scan,
			    struct ds41f_index_split_arguments *split)
{
	if (!scan || !split || !dense_view(weights, layer) ||
	    !scan->key_share || scan->key_share != split->key_share ||
	    scan->row_first != split->row_first ||
	    scan->step_offset != split->step_offset ||
	    scan->scores_offset != split->scores_offset ||
	    scan->ratio != DS41F_POOLED_RATIO || split->ratio != scan->ratio ||
	    scan->context_token_limit != DS41F_CONTEXT_MOST ||
	    split->context_token_limit != DS41F_CONTEXT_MOST ||
	    scan->candidates_offset != DS41F_INDEX_NO_CANDIDATES ||
	    split->candidates_offset != DS41F_INDEX_NO_CANDIDATES ||
	    split->is_block || scan->row_count != DS41F_SPAN_ROWS ||
	    scan->row_first > LINEAR_WIDE_MOST_ROWS - DS41F_SPAN_ROWS)
		return false;
	/* Expanding the extent also moves the histogram scratch behind the dense scores. */
	const uint64_t scores = (uint64_t)scan->row_count * DENSE_ENTRIES *
				DS41F_INDEX_SCORE_BYTES;
	const uint64_t histograms =
		(uint64_t)scan->row_count * DS41F_INDEX_SPLIT_ROW_BYTES;
	if (scan->scores_offset > scratch_end ||
	    scratch_end - scan->scores_offset < scores + histograms)
		return false;
	scan->keys_offset = weights->dense_keys[layer].byte_offset;
	scan->keys_session_stride = 0;
	scan->entry_capacity = DENSE_ENTRIES;
	scan->key_share = 0;
	split->scratch_offset = scan->scores_offset + scores;
	split->key_share = 0;
	return true;
}
