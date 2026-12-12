/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * moe_groups_records.h: a mixed-width layer's routed experts in two groups, each the experts of one width pair: the
 * first group the experts whose bit of the mask is clear, the second those whose bit is set. Each group runs a call
 * of its own over a copy of the call's job table or router picks that holds its experts alone: a decode call's
 * groups into one workspace and one combine (exl3_tc_records.h EXL3_TC_KEEP_PAIRS), a prefill call's into row sums
 * arrays of their own, the second group's then added into the first's, in that order. The records, names and sizes
 * of the three kernels. C11 and CUDA.
 *   - moe_group_jobs: each group's jobs of the table, in the table's order, then empty jobs (row count 0) to the
 *     table's end; the table's empty jobs in neither group.
 *   - moe_group_picks: each group's copy of the picks, a pick of the other group's expert MOE_GROUP_NO_EXPERT.
 *   - moe_rows_add: float32 sums[i] = sums[i] + addend[i].
 */
#ifndef MOE_GROUPS_RECORDS_H
#define MOE_GROUPS_RECORDS_H

#include <stdint.h>

#include "common/record_layout.h"
#include "engine/library/moe/moe_dispatch_records.h"

#define KERNEL_FILE_MOE_GROUPS "kernel_moe_groups"
#define KERNEL_MOE_GROUP_JOBS "moe_group_jobs"
#define KERNEL_MOE_GROUP_PICKS "moe_group_picks"
#define KERNEL_MOE_ROWS_ADD "moe_rows_add"
#define MOE_GROUPS \
	2u /* the experts of the mask's clear bits, then of its set bits */
#define MOE_GROUP_WORD_BITS 64u /* a mask word's experts */
#define MOE_GROUP_MASK_WORDS                                      \
	((MOE_DISPATCH_MOST_EXPERTS + MOE_GROUP_WORD_BITS - 1u) / \
	 MOE_GROUP_WORD_BITS)
#define MOE_GROUP_NO_EXPERT \
	0xFFFFFFFFu /* past every expert: a pick no call routes */
#define MOE_GROUP_JOBS_THREADS 256u /* the job split's one block */
#define MOE_GROUP_THREADS 256u /* the picks' and the add's blocks */
#define MOE_GROUP_MOST_BLOCKS 1024u
#define MOE_ROWS_ADD_VECTOR 4u /* the add's float32 values a load */
#define MOE_GROUP_JOBS_ARGUMENT_BYTES 80u
#define MOE_GROUP_PICKS_ARGUMENT_BYTES 80u
#define MOE_ROWS_ADD_ARGUMENT_BYTES 24u

struct moe_group_jobs_arguments {
	uint64_t jobs_offset; /* read: struct expert_job_record [job_count] */
	uint64_t group_jobs_offset
		[MOE_GROUPS]; /* written: struct expert_job_record [job_count] a group */
	uint64_t mask[MOE_GROUP_MASK_WORDS]; /* the second group's experts, a bit an expert */
	uint32_t job_count;
	uint32_t reserved_zero;
};
RECORD_HAS(moe_group_jobs_arguments, MOE_GROUP_JOBS_ARGUMENT_BYTES);

struct moe_group_picks_arguments {
	uint64_t picks_offset; /* read: struct router_pick [pick_count] */
	uint64_t group_picks_offset
		[MOE_GROUPS]; /* written: struct router_pick [pick_count] a group */
	uint64_t mask[MOE_GROUP_MASK_WORDS];
	uint32_t pick_count;
	uint32_t reserved_zero;
};
RECORD_HAS(moe_group_picks_arguments, MOE_GROUP_PICKS_ARGUMENT_BYTES);

struct moe_rows_add_arguments {
	uint64_t sums_offset; /* read and written: float32 [value_count], the first group's sums, then both groups' */
	uint64_t addend_offset; /* read: float32 [value_count], the second group's */
	uint64_t value_count; /* a multiple of MOE_ROWS_ADD_VECTOR */
};
RECORD_HAS(moe_rows_add_arguments, MOE_ROWS_ADD_ARGUMENT_BYTES);

#endif
