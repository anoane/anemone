/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The PRO's residual and carried coefficients last a front. One scratch
 * slab suffices for the sequential graph. Each rank supplies the key of its stream
 * and a quarter of the value before the sum ahead of an n-gram layer. */
#ifndef DS41F_SUM_TRUNK_H
#define DS41F_SUM_TRUNK_H
#include "ds41f_sum_card.h"
#include "ds41f_sum_fast_records.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"
#include "models/deepseek_v41_flash/hyper_connection/ds41f_hyper_connection.h"
#include "models/deepseek_v41_flash/engram/ds41f_engram_rows.h"
#include "engine/library/moe/moe_dispatch_records.h"

#define DS41F_SUM_PICKS ((uint64_t)DS41F_EXPERTS_PER_ROW * ROUTER_PICK_BYTES)
#define DS41F_SUM_TABLES 2u
#define DS41F_SUM_SITES_NODES \
	7u /* arrive, add, post, mix, finish, copy, reply */
#define DS41F_SUM_ROUTE_NODES 3u /* scores, select, copy */
#define DS41F_SUM_ENGRAM_NODES (DS41F_STREAMS + 1u)
#define DS41F_SUM_PAIRS (DS41F_DECODER_FIRST_LAYER * DS41F_SUM_SLOTS)
#define DS41F_SUM_GRAPH_NODES                                         \
	(DS41F_SUM_PAIRS * (DS41F_SUM_SITES * DS41F_SUM_SITES_NODES + \
			    DS41F_SUM_ROUTE_NODES) +                  \
	 DS41F_SUM_TABLES * DS41F_SUM_SLOTS * DS41F_SUM_ENGRAM_NODES)
#define DS41F_SUM_STAGING (UINT64_C(8) * 1024u * 1024u)

#define DS41F_SUM_QA_BYTES ((uint64_t)DS41F_QUERY_RANK * LINEAR_BFLOAT16_BYTES)
#define DS41F_SUM_KV_BYTES ((uint64_t)DS41F_HEAD_DIMS * LINEAR_BFLOAT16_BYTES)
#define DS41F_SUM_PAIR_BYTES (DS41F_SUM_QA_BYTES + DS41F_SUM_KV_BYTES)
#define DS41F_SUM_QA_NODES \
	(DS41F_SUM_SLOTS * (uint32_t)__builtin_popcountll(DS41F_SUM_QA_LAYERS))

/* Consumer layers, at both the publishing and the receiving site. */
static inline bool ds41f_sum_has_qa(const struct ds41f_sum_card *sum,
				    uint32_t layer)
{
	return sum->shared && (DS41F_SUM_QA_LAYERS >> layer & 1u) != 0;
}

struct ds41f_sum_trunk {
	struct linear_range tensors[DS41F_DECODER_FIRST_LAYER + 1u]
				   [DS41F_TENSOR_LAYER_COUNT];
	struct linear_range streams, pre, post, comb;
	struct linear_range keys[DS41F_STREAMS], addend, gates;
	struct linear_range mixes, hidden, scores, affinities, picks;
	struct ds41f_hyper_kernels_record hyper;
	struct ds41f_engram_rows_kernels engram;
	uint32_t mix, router, select;
	struct linear_range shared[DS41F_DECODER_FIRST_LAYER][DS41F_SUM_RANKS]
				  [DS41F_SUM_PROJECTIONS];
	struct linear_range signs[DS41F_DECODER_FIRST_LAYER];
	struct linear_range operands, codes, exponents, gate, up, partial,
		encoded, sums;
	uint32_t input, gate_up, middle, down, encode, fold, qa;
};

MUST_CHECK result_status ds41f_sum_layout(struct ds41f_sum_card *sum,
					  const struct ds41f_tp2_model *model);
MUST_CHECK result_status ds41f_sum_kernels(struct ds41f_sum_card *sum);
MUST_CHECK result_status ds41f_sum_weights(struct ds41f_sum_card *sum,
					   const struct ds41f_tp2_model *model,
					   struct device_card **cards,
					   void *scratch);
MUST_CHECK result_status ds41f_sum_transfer(struct ds41f_sum_card *sum,
					    struct device_card *card,
					    uint64_t at, void *memory,
					    uint64_t bytes, bool read_back);
void ds41f_sum_expert(struct ds41f_sum_card *sum, uint32_t layer,
		      uint32_t slot);
MUST_CHECK result_status ds41f_sum_slab(struct ds41f_builder *b,
					const struct ds41f_sum_arguments *a);
#endif
