/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef DS41F_TP_ROW_INTERNAL_H
#define DS41F_TP_ROW_INTERNAL_H

#include "ds41f_tp_row_run.h"
#include "engine/program/program_attach.h"
#include "ds41f_tp_row_overlap.h"
#include "ds41f_tp_row_weights.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_state_records.h"

#define DS41F_ROW_STAGES (DS41F_CANDIDATE_SOURCE / DS41F_ROW_STAGE_LAYERS)

#define DS41F_ROW_POOL_OPS 16u
#define DS41F_ROW_POOL_END 3u
struct ds41f_row_pool {
	struct kernel_launch ops[DS41F_ROW_POOL_OPS];
	struct ds41f_attention_compressor_arguments compressor;
};

struct ds41f_row_rank {
	struct device_card *main, *wire;
	uint32_t tiles;
	struct ds41f_row_pool
		pooled[__builtin_popcountll(DS41F_KEY_SHARE_LAYERS)];
	uint32_t graph[DS41F_ROW_TASK_KINDS][DS41F_CANDIDATE_SOURCE + 1u]
		      [DS41F_ROW_OWNERS];
};

struct ds41f_tp_row_run {
	const struct backend_operations *backend;
	const struct ds41f_tp2_model *model;
	const struct execution_program *wide;
	uint64_t limit;
	struct step_front_supply supply;
	struct ds41f_row_rank rank[DS41F_ROW_OWNERS];
	struct ds41f_row_schedule plan[DS41F_ROW_STAGES],
		single[DS41F_ROW_STAGES];
	uint32_t rows;
	uint32_t slot, first, stage;
	bool complete;
};

MUST_CHECK result_status ds41f_tp_row_record(
	struct ds41f_tp_row_run *run, struct device_card *const *cards,
	const struct card_description_record *descriptions);
#endif
