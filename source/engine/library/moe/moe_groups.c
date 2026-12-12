/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "moe_groups.h"

#include <stddef.h>
#include <stdint.h>

#include "common/hooks.h"
#include "engine/library/block_scaled_linear/linear.h"
#include "engine/library/prepare_checks.h"

#define GROUP_JOBS_RANGES (1u + MOE_GROUPS)
#define GROUP_PICKS_RANGES (1u + MOE_GROUPS)
#define ROWS_ADD_RANGES 2u

/* The card's kernel `name` of the module and one launch of it: blocks of `threads`, the record behind */
MUST_CHECK static result_status
group_launch(const char *what, const char *name, uint64_t tasks,
	     uint32_t threads, const void *record, uint32_t record_bytes,
	     const struct backend_operations *backend, struct device_card *card,
	     struct kernel_launch *launch_out)
{
	if (backend == NULL || backend->kernel_prepare == NULL || card == NULL)
		return STATUS_INVALID_ARGUMENT;
	uint32_t kernel = BACKEND_NO_KERNEL;
	const result_status status = backend->kernel_prepare(
		card, KERNEL_FILE_MOE_GROUPS, name, record_bytes, &kernel);
	if (status != STATUS_OK)
		return status;
	if (!prepare_kernel_is_prepared(what, kernel, name))
		return STATUS_INVALID_ARGUMENT;
	const uint64_t blocks = (tasks + threads - 1u) / threads;
	prepare_launch_fill(launch_out, kernel,
			    blocks == 0 ? 1u :
			    blocks < MOE_GROUP_MOST_BLOCKS ?
					  (uint32_t)blocks :
					  MOE_GROUP_MOST_BLOCKS,
			    1u, threads, 0, record, record_bytes);
	return STATUS_OK;
}

result_status moe_group_jobs_prepare(
	const struct moe_group_jobs_description *description,
	uint64_t arena_byte_count, const struct backend_operations *backend,
	struct device_card *card, struct kernel_launch *launch_out)
{
	static const char what[] = "a mixed-width layer's job split";
	if (!prepare_arguments_are_given(what, description, backend,
					 launch_out) ||
	    description->job_count == 0)
		return STATUS_INVALID_ARGUMENT;
	const uint64_t bytes = linear_jobs_byte_count(description->job_count);
	const struct checked_range ranges[GROUP_JOBS_RANGES] = {
		{ "the jobs", &description->jobs, bytes, false },
		{ "the first group's jobs", &description->group_jobs[0], bytes,
		  false },
		{ "the second group's jobs", &description->group_jobs[1], bytes,
		  false }
	};
	if (!prepare_ranges_are_valid(what, ranges, GROUP_JOBS_RANGES,
				      arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	struct moe_group_jobs_arguments arguments = {
		.jobs_offset = description->jobs.byte_offset,
		.group_jobs_offset = { description->group_jobs[0].byte_offset,
				       description->group_jobs[1].byte_offset },
		.job_count = description->job_count
	};
	for (uint32_t word = 0; word < MOE_GROUP_MASK_WORDS; word++)
		arguments.mask[word] = description->mask[word];
	/* one block (moe_group_jobs) */
	return group_launch(what, KERNEL_MOE_GROUP_JOBS, MOE_GROUP_JOBS_THREADS,
			    MOE_GROUP_JOBS_THREADS, &arguments,
			    sizeof(arguments), backend, card, launch_out);
}

result_status moe_group_picks_prepare(
	const struct moe_group_picks_description *description,
	uint64_t arena_byte_count, const struct backend_operations *backend,
	struct device_card *card, struct kernel_launch *launch_out)
{
	static const char what[] = "a mixed-width layer's picks";
	if (!prepare_arguments_are_given(what, description, backend,
					 launch_out) ||
	    description->pick_count == 0)
		return STATUS_INVALID_ARGUMENT;
	const uint64_t bytes =
		(uint64_t)description->pick_count * ROUTER_PICK_BYTES;
	const struct checked_range ranges[GROUP_PICKS_RANGES] = {
		{ "the picks", &description->picks, bytes, false },
		{ "the first group's picks", &description->group_picks[0],
		  bytes, false },
		{ "the second group's picks", &description->group_picks[1],
		  bytes, false }
	};
	if (!prepare_ranges_are_valid(what, ranges, GROUP_PICKS_RANGES,
				      arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	struct moe_group_picks_arguments arguments = {
		.picks_offset = description->picks.byte_offset,
		.group_picks_offset = { description->group_picks[0].byte_offset,
					description->group_picks[1]
						.byte_offset },
		.pick_count = description->pick_count
	};
	for (uint32_t word = 0; word < MOE_GROUP_MASK_WORDS; word++)
		arguments.mask[word] = description->mask[word];
	return group_launch(what, KERNEL_MOE_GROUP_PICKS,
			    description->pick_count, MOE_GROUP_THREADS,
			    &arguments, sizeof(arguments), backend, card,
			    launch_out);
}

result_status
moe_rows_add_prepare(const struct moe_rows_add_description *description,
		     uint64_t arena_byte_count,
		     const struct backend_operations *backend,
		     struct device_card *card, struct kernel_launch *launch_out)
{
	static const char what[] = "a mixed-width layer's row sums add";
	if (!prepare_arguments_are_given(what, description, backend,
					 launch_out) ||
	    description->value_count == 0 ||
	    description->value_count % MOE_ROWS_ADD_VECTOR != 0 ||
	    description->value_count > UINT64_MAX / sizeof(float))
		return STATUS_INVALID_ARGUMENT;
	const uint64_t bytes = description->value_count * sizeof(float);
	const struct checked_range ranges[ROWS_ADD_RANGES] = {
		{ "the first group's sums", &description->sums, bytes, false },
		{ "the second group's sums", &description->addend, bytes,
		  false }
	};
	if (!prepare_ranges_are_valid(what, ranges, ROWS_ADD_RANGES,
				      arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	const struct moe_rows_add_arguments arguments = {
		description->sums.byte_offset, description->addend.byte_offset,
		description->value_count
	};
	return group_launch(what, KERNEL_MOE_ROWS_ADD,
			    description->value_count / MOE_ROWS_ADD_VECTOR,
			    MOE_GROUP_THREADS, &arguments, sizeof(arguments),
			    backend, card, launch_out);
}
