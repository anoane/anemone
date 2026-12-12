/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * moe_groups.h: the launches of a mixed-width layer's two expert groups (moe_groups_records.h): the job table's
 * split, the router picks' copies and the add of the second group's row sums into the first's.
 *
 * Contract: linear.h's for prepare functions, ranges and refusals (one error line, STATUS_INVALID_ARGUMENT, the
 * launch untouched; prepare_checks.h's range rules, every range against every other). A prepare asks the card for
 * its kernel (backend->kernel_prepare: a card without the module refuses) and fills one launch. The tables and
 * copies of a group hold as many entries as the table read; the add takes a multiple of MOE_ROWS_ADD_VECTOR values.
 */
#ifndef MOE_GROUPS_H
#define MOE_GROUPS_H

#include <stdint.h>

#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/program/arena_range.h"
#include "moe_groups_records.h"

struct moe_group_jobs_description {
	struct linear_range jobs; /* struct expert_job_record [job_count] */
	struct linear_range group_jobs[MOE_GROUPS];
	uint64_t mask[MOE_GROUP_MASK_WORDS]; /* the second group's experts */
	uint32_t job_count;
};
struct moe_group_picks_description {
	struct linear_range picks; /* struct router_pick [pick_count] */
	struct linear_range group_picks[MOE_GROUPS];
	uint64_t mask[MOE_GROUP_MASK_WORDS];
	uint32_t pick_count;
};
struct moe_rows_add_description {
	struct linear_range sums, addend; /* float32 [value_count] each */
	uint64_t value_count;
};

MUST_CHECK result_status moe_group_jobs_prepare(
	const struct moe_group_jobs_description *description,
	uint64_t arena_byte_count, const struct backend_operations *backend,
	struct device_card *card, struct kernel_launch *launch_out);
MUST_CHECK result_status moe_group_picks_prepare(
	const struct moe_group_picks_description *description,
	uint64_t arena_byte_count, const struct backend_operations *backend,
	struct device_card *card, struct kernel_launch *launch_out);
MUST_CHECK result_status moe_rows_add_prepare(
	const struct moe_rows_add_description *description,
	uint64_t arena_byte_count, const struct backend_operations *backend,
	struct device_card *card, struct kernel_launch *launch_out);

#endif
