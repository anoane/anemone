/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Arguments for one owner's WIDE half. Bind only the normal 1024-row program on a plan with replicas.
 * Keep the local prepared kernel handles, grids and blocks. Every routine takes local templates by value
 * through its output argument. Refusal discards the entire construction before starting a front. */
#ifndef DS41F_TP_ROW_PIECE_H
#define DS41F_TP_ROW_PIECE_H

#include "ds41f_tp_row_weights.h"
#include "engine/library/bf16_linear/dense_linear_records.h"
#include "engine/library/block_scaled_linear/relaxed_linear_records.h"
#include "engine/library/tensor_parallel/tp_exchange_records.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_core_records.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_state_records.h"
#include "models/deepseek_v41_flash/engram/ds41f_engram_rows_records.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_scan_records.h"

struct ds41f_tp_row_group {
	struct trunk_relaxed_bfloat16_arguments query, groups, output;
	struct ds41f_attention_queries_arguments rotate;
	struct ds41f_attention_core_arguments_record core;
	struct tp_exchange_arguments sum;
};

/* Qa, KV and query norm once per piece. Where prepared, trunk_groups_half uses query once
 * and output for every group. The first rotate also writes any index queries. Use grid X
 * head_count + index_head_count. Run the sums only after all four Ob products. */
MUST_CHECK bool ds41f_tp_row_group_bind(const struct ds41f_row_weights *weights,
					uint32_t layer, uint32_t rank,
					struct ds41f_tp_row_group *group);

/* One Engram value product per piece. Reuse the key buffer after each gate, then add all streams. */
MUST_CHECK bool
ds41f_tp_row_gate_bind(const struct ds41f_row_weights *weights, uint32_t layer,
		       uint32_t rank,
		       struct trunk_relaxed_quantized_arguments *product,
		       struct ds41f_engram_own_gate_arguments *gate);

/* Ratio two. The compressor takes two 256-row products per quarter. Run both for each
 * part, then the original contiguous compressor, wk and key writer. */
MUST_CHECK bool ds41f_tp_row_pool_part(struct dense_linear_arguments *product,
				       uint32_t local_rank, uint32_t part);

/* All step rows must belong to the same pinned session. Only this prompt uses the dense view.
 * Publish the writer's completed keys before any dependent scan. Use one scan followed by all
 * five passes of split for each span. No picks exchange. The scratch ends at the original groups. */
MUST_CHECK bool
ds41f_tp_row_key_bind(const struct ds41f_row_weights *weights, uint32_t layer,
		      struct ds41f_attention_key_arguments *key);
MUST_CHECK bool
ds41f_tp_row_scan_bind(const struct ds41f_row_weights *weights, uint32_t layer,
		       uint64_t scratch_end,
		       struct ds41f_index_scan_arguments_record *scan,
		       struct ds41f_index_split_arguments *split);

#endif
