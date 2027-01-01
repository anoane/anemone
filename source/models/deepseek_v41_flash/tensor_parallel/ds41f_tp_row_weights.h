/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Peer replicas for four virtual attention ranks. Only the ordinary load owns file jobs.
 * matrix[layer][kind][rank] names the exact stored slice, including scales. Use the original
 * rank's descriptor for its shape and arithmetic. Never concatenate output-B's input cuts. */
#ifndef DS41F_TP_ROW_WEIGHTS_H
#define DS41F_TP_ROW_WEIGHTS_H

#include "ds41f_tp_model.h"
#include "ds41f_tp_row_front.h"

enum ds41f_row_matrix {
	DS41F_ROW_QUERY,
	DS41F_ROW_GROUPS,
	DS41F_ROW_OUTPUT,
	DS41F_ROW_ENGRAM_KEY,
	DS41F_ROW_MATRICES
};

struct ds41f_row_weights {
	struct linear_range matrix[DS41F_CANDIDATE_SOURCE][DS41F_ROW_MATRICES]
				  [DS41F_ROW_OWNERS];
	struct linear_range dense_keys
		[DS41F_CANDIDATE_SOURCE]; /* only the three shared sources */
	struct linear_range workspace, table_rows;
	uint64_t peers; /* address words for the other arenas, indexed by destination rank */
};

struct ds41f_tp_row_attention {
	struct ds41f_row_weights card[DS41F_ROW_OWNERS];
};

/* Optional, before stage merge. Destroy the trial model on failure. */
MUST_CHECK result_status ds41f_tp_row_reserve(struct ds41f_tp2_model *model);
MUST_CHECK result_status
ds41f_tp_row_stage_end(struct ds41f_tp2_stage_plan *stage, uint64_t end);

/* Only after every source has completed its normal load and direct routes are qualified.
 * The model stays unpublished until every participating queue has drained. */
MUST_CHECK result_status
ds41f_tp_row_replicate(const struct ds41f_tp2_model *model,
		       const struct ds41f_tp2_model_load_request *request);

#endif
