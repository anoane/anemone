/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_tc_groups: a layer's tensor-core MoE launches where its experts may take more than one call (exl3_tc.h): a call
 * runs experts of one width pair and one slice width, so a layer of two is parted into two groups of experts
 * (engine/library/moe/moe_groups.h). Every launch of the layer comes from here, in its order; the caller says what the
 * layer holds and where its arrays lie, and puts the launches into its program. Nothing of a model.
 *
 * Contract: exl3_tc.h's for prepare functions, ranges and refusals.
 */
#ifndef ENGINE_LIBRARY_EXL3_TC_GROUPS_H
#define ENGINE_LIBRARY_EXL3_TC_GROUPS_H

#include <stdbool.h>
#include <stdint.h>

#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/formats/exl3/exl3_layer_widths.h"
#include "engine/library/exl3/exl3_tc.h"
#include "engine/library/moe/moe_groups.h"
#include "engine/program/arena_range.h"

/* A width pair as a call takes it: the gate and up's bits_x2, and the down's, 0 where it is the same
 * (exl3_tc_entries.down_bits_x2) */
struct exl3_tc_pair_bits {
	uint32_t gate_up, down;
};
struct exl3_tc_pair_bits exl3_tc_pair_bits_of(struct exl3_width_pair pair);

enum exl3_tc_grouping {
	EXL3_TC_ONE_GROUP, /* one call runs the layer */
	/* a call a width pair. A step's calls share one workspace: each but the last without its combine, each but the
	 * first with the pairs of those before it (EXL3_TC_KEEP_PAIRS), so that one combine adds every route: an
	 * ungrouped call's sums. A prompt's calls cannot: whole, their row sums added as slice groups' are */
	EXL3_TC_PAIR_GROUPS,
	/* a call a slice width, whole, since the workspace's layout follows the width: the first group's row sums the
	 * layer's, the second's in an array of their own, then added; no fused shared expert */
	EXL3_TC_SLICE_GROUPS
};
/* How a layer's experts are parted, the same for its load, its steps and its prompts. What a call's experts are stored
 * as is said here alone: the widths by the layer's list, whatever the grouping, and slice groups' columns by slices */
struct exl3_tc_groups {
	enum exl3_tc_grouping grouping;
	/* the layer's: a pair a group for pair groups, one pair for the others */
	const struct exl3_layer_widths *widths;
	/* slice groups: each one's columns, and a bit an expert, set for the second's */
	uint32_t slices[MOE_GROUPS];
	uint64_t second_slice[MOE_GROUP_MASK_WORDS];
	/* the second group's row sums where groups add theirs (float32 [row_count][hidden]) */
	struct linear_range second_sums;
};
/* Whether the layer's widths fit the grouping, and a grouped layer's experts the groups' masks: asked by every call
 * below and by the load (exl3_tc_load.h) */
bool exl3_tc_groups_valid(const struct exl3_tc_groups *groups,
			  uint32_t experts);
/* The widths of a group's experts */
struct exl3_width_pair exl3_tc_group_widths(const struct exl3_tc_groups *groups,
					    uint32_t group);
/* The columns of a group's matrices on this rank: its slice, or, without slice groups, the layer's one */
uint32_t exl3_tc_group_slice(const struct exl3_tc_groups *groups,
			     uint32_t group, uint32_t layer_slice);
/* A bit an expert, set for the second group's; no meaning for a layer of one group */
void exl3_tc_second_group(const struct exl3_tc_groups *groups,
			  uint64_t mask[MOE_GROUP_MASK_WORDS]);

/* A step's rows (exl3_tc_prepare_entries) */
struct exl3_tc_decode_call {
	/* the one call; a grouped layer's calls are this one with their jobs, slice and output. The widths are the
	 * groups': the record's bits_x2 and the entries' down_bits_x2 are not read */
	struct exl3_tc_record record;
	struct exl3_tc_entries entries;
	enum exl3_tc_call_forms forms;
	struct exl3_tc_groups groups;
	struct linear_range jobs,
		group_jobs[MOE_GROUPS]; /* a grouped layer's: the job table and its copies a group */
};
/* the job split, a call a group, the sums' add */
#define EXL3_TC_DECODE_MOST_LAUNCHES (MOE_GROUPS * EXL3_TC_LAUNCHES + 2u)

MUST_CHECK result_status exl3_tc_decode_prepare(
	const struct exl3_tc_decode_call *call,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[EXL3_TC_DECODE_MOST_LAUNCHES],
	uint32_t *launch_count_out);

/* Which of a prompt chunk's launches are asked for: all; or, of a chunk whose record has half_rows, the front (up to
 * the retile) or either half's down products and combine, which a program puts at places of their own */
enum exl3_tcp_take {
	EXL3_TCP_TAKE_ALL,
	EXL3_TCP_TAKE_FRONT,
	EXL3_TCP_TAKE_FIRST_HALF,
	EXL3_TCP_TAKE_SECOND_HALF
};
/* A prompt chunk's rows (exl3_tcp_prepare_entries), their widths and slice as a step's. A grouped layer's second call
 * runs whole beside the first's front; its sums are added behind each part of the first's, that part's rows */
struct exl3_tcp_prompt_call {
	struct exl3_tcp_record record;
	struct exl3_tc_entries entries;
	enum exl3_tcp_take take;
	struct exl3_tc_groups groups;
	struct linear_range picks,
		group_picks[MOE_GROUPS]; /* a grouped layer's: the router's picks and their copies a group */
};
/* the picks' split, a call a group, the sums' add */
#define EXL3_TCP_PROMPT_MOST_LAUNCHES (MOE_GROUPS * EXL3_TCP_MOST_LAUNCHES + 2u)

MUST_CHECK result_status exl3_tcp_prompt_prepare(
	const struct exl3_tcp_prompt_call *call,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[EXL3_TCP_PROMPT_MOST_LAUNCHES],
	uint32_t *launch_count_out);

#endif
