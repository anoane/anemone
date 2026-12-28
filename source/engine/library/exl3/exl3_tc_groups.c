/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include <string.h>

#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/exl3/exl3_tc_groups.h"

_Static_assert(EXL3_LAYER_GROUP_PAIRS == MOE_GROUPS,
	       "a layer's width pairs, a call each, are its groups");
_Static_assert(EXL3_LAYER_MOST_EXPERTS <= MOE_DISPATCH_MOST_EXPERTS,
	       "a group mask has a bit for every expert");

struct exl3_tc_pair_bits exl3_tc_pair_bits_of(struct exl3_width_pair pair)
{
	return (struct exl3_tc_pair_bits){
		.gate_up = exl3_bits_x2(pair.gate_up),
		.down = pair.down != pair.gate_up ? exl3_bits_x2(pair.down) : 0u
	};
}

/* What the calls of a layer share: where they are prepared and where their launches go */
struct launch_list {
	const struct exl3_moe_geometry *geometry;
	uint64_t arena_byte_count;
	const struct backend_operations *backend;
	struct device_card *card;
	struct kernel_launch *launches;
	uint32_t count;
};

bool exl3_tc_groups_valid(const struct exl3_tc_groups *groups, uint32_t experts)
{
	return groups->widths != NULL &&
	       groups->widths->pair_count ==
		       (groups->grouping == EXL3_TC_PAIR_GROUPS ? MOE_GROUPS :
								  1u) &&
	       (groups->grouping == EXL3_TC_ONE_GROUP ||
		experts <= EXL3_LAYER_MOST_EXPERTS);
}

struct exl3_width_pair exl3_tc_group_widths(const struct exl3_tc_groups *groups,
					    uint32_t group)
{
	return groups->widths
		->pairs[groups->grouping == EXL3_TC_PAIR_GROUPS ? group : 0u];
}

uint32_t exl3_tc_group_slice(const struct exl3_tc_groups *groups,
			     uint32_t group, uint32_t layer_slice)
{
	return groups->grouping == EXL3_TC_SLICE_GROUPS ?
		       groups->slices[group] :
		       layer_slice;
}

void exl3_tc_second_group(const struct exl3_tc_groups *groups,
			  uint64_t mask[MOE_GROUP_MASK_WORDS])
{
	if (groups->grouping == EXL3_TC_SLICE_GROUPS)
		memcpy(mask, groups->second_slice,
		       sizeof(groups->second_slice));
	else
		exl3_layer_widths_mask(groups->widths, 1u, mask,
				       MOE_GROUP_MASK_WORDS);
}

/* The second group's sums of rows [first, first + rows) into the first's at sums_offset (row 0's) */
MUST_CHECK static result_status sums_add(const struct exl3_tc_groups *groups,
					 uint64_t sums_offset, uint32_t first,
					 uint32_t rows,
					 struct launch_list *list)
{
	const uint64_t row_bytes =
			       (uint64_t)list->geometry->hidden * sizeof(float),
		       skipped = first * row_bytes, bytes = rows * row_bytes;
	const struct moe_rows_add_description add = {
		.sums = { sums_offset + skipped, bytes },
		.addend = { groups->second_sums.byte_offset + skipped,
			    groups->second_sums.byte_count >= skipped + bytes ?
				    bytes :
				    0u },
		.value_count = (uint64_t)rows * list->geometry->hidden
	};
	return moe_rows_add_prepare(&add, list->arena_byte_count, list->backend,
				    list->card, &list->launches[list->count++]);
}

/* ---- a step's rows ---- */

MUST_CHECK static result_status
jobs_split(const struct exl3_tc_decode_call *call, struct launch_list *list)
{
	struct moe_group_jobs_description split = {
		.jobs = call->jobs, .job_count = call->record.job_capacity
	};
	memcpy(split.group_jobs, call->group_jobs, sizeof(split.group_jobs));
	exl3_tc_second_group(&call->groups, split.mask);
	return moe_group_jobs_prepare(&split, list->arena_byte_count,
				      list->backend, list->card,
				      &list->launches[list->count++]);
}

/* A group's call behind the launches before it, without its combine where a later group's adds its pairs */
MUST_CHECK static result_status
decode_group_put(const struct exl3_tc_decode_call *call, uint32_t group,
		 struct launch_list *list)
{
	const struct exl3_tc_groups *const groups = &call->groups;
	const struct exl3_tc_pair_bits bits =
		exl3_tc_pair_bits_of(exl3_tc_group_widths(groups, group));
	struct exl3_tc_record record = call->record;
	struct exl3_tc_entries entries = call->entries;
	uint32_t kept = EXL3_TC_LAUNCHES;
	record.bits_x2 = bits.gate_up;
	entries.down_bits_x2 = bits.down;
	record.intermediate =
		exl3_tc_group_slice(groups, group, record.intermediate);
	if (groups->grouping != EXL3_TC_ONE_GROUP)
		record.jobs_offset = call->group_jobs[group].byte_offset;
	if (groups->grouping == EXL3_TC_PAIR_GROUPS) {
		record.pass = group == 0 ? 0u : EXL3_TC_KEEP_PAIRS;
		kept = group + 1u < MOE_GROUPS ? EXL3_TC_COMBINE_LAUNCH :
						 EXL3_TC_LAUNCHES;
	} else if (group != 0) {
		record.output_offset = groups->second_sums.byte_offset;
	}
	struct kernel_launch launches[EXL3_TC_LAUNCHES];
	const result_status status = exl3_tc_prepare_entries(
		&record, entries, call->forms, list->geometry,
		list->arena_byte_count, list->backend, list->card, launches);
	if (status != STATUS_OK)
		return status;
	memcpy(&list->launches[list->count], launches,
	       kept * sizeof(launches[0]));
	list->count += kept;
	return STATUS_OK;
}

result_status exl3_tc_decode_prepare(
	const struct exl3_tc_decode_call *call,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[EXL3_TC_DECODE_MOST_LAUNCHES],
	uint32_t *launch_count_out)
{
	if (call == NULL || geometry == NULL || launches_out == NULL ||
	    launch_count_out == NULL ||
	    !exl3_tc_groups_valid(&call->groups, geometry->experts) ||
	    (call->groups.grouping == EXL3_TC_SLICE_GROUPS &&
	     call->record.shared_sum != 0))
		return STATUS_INVALID_ARGUMENT;
	struct kernel_launch launches[EXL3_TC_DECODE_MOST_LAUNCHES];
	struct launch_list list = { geometry, arena_byte_count, backend,
				    card,     launches,		0u };
	const bool grouped = call->groups.grouping != EXL3_TC_ONE_GROUP;
	result_status status = grouped ? jobs_split(call, &list) : STATUS_OK;
	for (uint32_t group = 0;
	     group < (grouped ? MOE_GROUPS : 1u) && status == STATUS_OK;
	     group++)
		status = decode_group_put(call, group, &list);
	if (status == STATUS_OK &&
	    call->groups.grouping == EXL3_TC_SLICE_GROUPS)
		status = sums_add(&call->groups, call->record.output_offset, 0,
				  call->record.row_count, &list);
	if (status != STATUS_OK)
		return status;
	memcpy(launches_out, launches, list.count * sizeof(launches[0]));
	*launch_count_out = list.count;
	return STATUS_OK;
}

/* ---- a prompt chunk's rows ---- */

MUST_CHECK static result_status
picks_split(const struct exl3_tcp_prompt_call *call, struct launch_list *list)
{
	struct moe_group_picks_description split = {
		.picks = call->picks,
		.pick_count =
			call->record.row_count * list->geometry->routes_per_row
	};
	memcpy(split.group_picks, call->group_picks, sizeof(split.group_picks));
	exl3_tc_second_group(&call->groups, split.mask);
	return moe_group_picks_prepare(&split, list->arena_byte_count,
				       list->backend, list->card,
				       &list->launches[list->count++]);
}

/* The launches [first, end) of a group's prompt call behind those before it: a split call's front, its first half's,
 * its second half's. record: the group's but for its widths and slice */
MUST_CHECK static result_status
prompt_group_put(const struct exl3_tcp_prompt_call *call, uint32_t group,
		 struct exl3_tcp_record record, enum exl3_tcp_take take,
		 struct launch_list *list)
{
	const struct exl3_tc_pair_bits bits = exl3_tc_pair_bits_of(
		exl3_tc_group_widths(&call->groups, group));
	struct exl3_tc_entries entries = call->entries;
	record.bits_x2 = bits.gate_up;
	entries.down_bits_x2 = bits.down;
	record.intermediate =
		exl3_tc_group_slice(&call->groups, group, record.intermediate);
	if (call->groups.grouping != EXL3_TC_ONE_GROUP)
		record.picks_offset = call->group_picks[group].byte_offset;
	struct kernel_launch launches[EXL3_TCP_MOST_LAUNCHES];
	uint32_t count = 0;
	const result_status status = exl3_tcp_prepare_entries(
		&record, entries, EXL3_TCP_DEFAULT_FORM, list->geometry,
		list->arena_byte_count, list->backend, list->card, launches,
		&count);
	if (status != STATUS_OK)
		return status;
	const uint32_t halves = EXL3_TCP_PART_LAUNCHES +
				EXL3_TCP_SECOND_PART_LAUNCHES,
		       front = take == EXL3_TCP_TAKE_ALL ? count :
							   count - halves,
		       first = take == EXL3_TCP_TAKE_FIRST_HALF ?
				       front :
			       take == EXL3_TCP_TAKE_SECOND_HALF ?
				       front + EXL3_TCP_PART_LAUNCHES :
				       0u,
		       end = take == EXL3_TCP_TAKE_FRONT ?
				     front :
			     take == EXL3_TCP_TAKE_FIRST_HALF ?
				     front + EXL3_TCP_PART_LAUNCHES :
				     count;
	memcpy(&list->launches[list->count], &launches[first],
	       (end - first) * sizeof(launches[0]));
	list->count += end - first;
	return STATUS_OK;
}

/* The second group's call: whole, its sums apart */
MUST_CHECK static result_status
second_prompt_put(const struct exl3_tcp_prompt_call *call,
		  struct launch_list *list)
{
	struct exl3_tcp_record record = call->record;
	record.output_offset = call->groups.second_sums.byte_offset;
	record.half_rows = 0;
	return prompt_group_put(call, 1u, record, EXL3_TCP_TAKE_ALL, list);
}

result_status exl3_tcp_prompt_prepare(
	const struct exl3_tcp_prompt_call *call,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[EXL3_TCP_PROMPT_MOST_LAUNCHES],
	uint32_t *launch_count_out)
{
	/* the parts are a split chunk's, and a split chunk has no other launches */
	if (call == NULL || geometry == NULL || launches_out == NULL ||
	    launch_count_out == NULL ||
	    !exl3_tc_groups_valid(&call->groups, geometry->experts) ||
	    (call->record.half_rows == 0) != (call->take == EXL3_TCP_TAKE_ALL))
		return STATUS_INVALID_ARGUMENT;
	struct kernel_launch launches[EXL3_TCP_PROMPT_MOST_LAUNCHES];
	struct launch_list list = { geometry, arena_byte_count, backend,
				    card,     launches,		0u };
	const bool grouped = call->groups.grouping != EXL3_TC_ONE_GROUP,
		   begins = call->take == EXL3_TCP_TAKE_ALL ||
			    call->take == EXL3_TCP_TAKE_FRONT;
	result_status status = STATUS_OK;
	if (grouped && begins) {
		status = picks_split(call, &list);
		status = status == STATUS_OK ? second_prompt_put(call, &list) :
					       status;
	}
	status = status == STATUS_OK ? prompt_group_put(call, 0u, call->record,
							call->take, &list) :
				       status;
	if (status == STATUS_OK && grouped &&
	    call->take != EXL3_TCP_TAKE_FRONT) {
		const uint32_t half = call->record.half_rows,
			       rows = call->record.row_count,
			       first = call->take == EXL3_TCP_TAKE_SECOND_HALF ?
					       half :
					       0u;
		status = sums_add(&call->groups, call->record.output_offset,
				  first,
				  call->take == EXL3_TCP_TAKE_FIRST_HALF ?
					  half :
					  rows - first,
				  &list);
	}
	if (status != STATUS_OK)
		return status;
	memcpy(launches_out, launches, list.count * sizeof(launches[0]));
	*launch_count_out = list.count;
	return STATUS_OK;
}
