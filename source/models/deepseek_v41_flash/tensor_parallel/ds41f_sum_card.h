/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef DS41F_SUM_CARD_H
#define DS41F_SUM_CARD_H

#include "ds41f_sum_card_records.h"
#include "engine/backend/backend_seam.h"
#include "engine/program/arena_range.h"
#include "engine/program/step_records.h"

struct ds41f_sum_trunk;
struct ds41f_tp2_model;
struct ds41f_tp2_stage_plan;
struct model_tensor_load_request;
struct ds41f_builder;
struct execution_program;

#define DS41F_SUM_WIDTHS 4u
#define DS41F_SUM_GRANULE (STEP_WIDE_MOST_ROWS / DS41F_SUM_WIDTHS)
struct ds41f_sum_card {
	struct ds41f_sum_card *smaller[DS41F_SUM_WIDTHS - 1u];
	struct ds41f_sum_trunk *trunk;
	const struct backend_operations *backend;
	struct device_card *card;
	void *host;
	uint64_t wait, bytes, host_bytes, control[DS41F_SUM_RANKS];
	uint32_t rows, slab, graph;
	bool shared, packed;
	uint32_t pack[DS41F_SUM_RANKS], unpack[DS41F_SUM_RANKS];
	const struct execution_program *program, *merged;
	uint32_t arrive, reduce, reply;
	uint32_t post[DS41F_SUM_RANKS], receive[DS41F_SUM_RANKS];
	uint32_t sums[DS41F_SUM_RANKS];
	struct kernel_launch *launches;
	uint32_t count, capacity;
};

MUST_CHECK result_status
ds41f_tp2_stage_sum_room(struct ds41f_tp2_stage_plan *stage);
MUST_CHECK result_status ds41f_sum_plan(
	struct ds41f_tp2_model *model,
	const struct model_tensor_load_request *request, uint32_t ordinal);
MUST_CHECK result_status ds41f_sum_open(
	struct ds41f_tp2_model *model,
	const struct model_tensor_load_request *request, uint32_t ordinal);
void ds41f_sum_launch_set(struct kernel_launch *launch, uint32_t kernel,
			  const struct ds41f_sum_arguments *a, bool reduce);
MUST_CHECK result_status ds41f_sum_smaller(struct ds41f_sum_card *sum,
					   uint32_t rows);
void ds41f_sum_close(struct ds41f_sum_card *sum);
MUST_CHECK result_status ds41f_sum_keys(struct ds41f_builder *b,
					struct linear_range key,
					struct linear_range value);
MUST_CHECK result_status ds41f_sum_exchange(struct ds41f_builder *b,
					    uint64_t source, uint64_t output,
					    bool ring);
MUST_CHECK result_status ds41f_sum_join(struct ds41f_builder *b, bool ffn);
MUST_CHECK result_status ds41f_sum_capture(
	struct ds41f_sum_card *sum, const struct execution_program *program);
#endif
