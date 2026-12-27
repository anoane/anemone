/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_tc_groups_test: a layer's step and prompt launches in one call, in two groups by width pair and in two by slice
 * width (exl3_tc_groups.h) on the host, launch by launch against the same calls prepared one by one, a prompt's halves
 * too, over records whose widths and slice are not the groups'; and what is refused, with nothing written. The backend
 * names a kernel by its place among the names asked for, so equal launches are equal bytes.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/block_scaled_linear/linear.h"
#include "engine/library/exl3/exl3_tc_groups.h"

#define HIDDEN 5120u
#define WIDE 640u
#define NARROW 512u
#define ROUTES 8u
#define ROWS 4u
#define JOBS (ROWS * ROUTES)
#define PROMPT_ROWS 1024u
#define HALF_ROWS 512u
#define ROUTE_EXPERTS 768u
#define LAYERS 40u
#define MOST_PAIRS 512u
#define EXPERTS 384u
#define LIMIT 10.0f
#define ARENA_BYTES (UINT64_C(1) << 32)
#define REGION_BYTES (UINT64_C(1) << 26)
#define NAMES 64u
#define NAME_BYTES 160u
#define K3 3u
#define K2_5 40u /* stored */
#define UNTOUCHED 0xA5

/* the regions of the arena; the workspace, the largest, behind the others */
enum {
	AT_JOBS,
	AT_HIDDEN,
	AT_OUTPUT,
	AT_FIRST,
	AT_SECOND,
	AT_SUMS,
	AT_SHARED,
	AT_TABLE,
	AT_WORKSPACE
};

static uint32_t failures, names;
static char known[NAMES][NAME_BYTES];

static void expect(bool holds, const char *what)
{
	if (!holds) {
		failures++;
		(void)fprintf(stderr, "FAILED: %s\n", what);
	}
}

MUST_CHECK static result_status
named_kernel(struct device_card *card, const char *module, const char *kernel,
	     uint32_t argument_bytes, uint32_t *kernel_out)
{
	(void)card;
	(void)argument_bytes;
	char name[NAME_BYTES];
	(void)snprintf(name, sizeof(name), "%s/%s", module, kernel);
	uint32_t place = 0;
	while (place < names && strcmp(known[place], name) != 0)
		place++;
	if (place == NAMES)
		return STATUS_UNSUPPORTED;
	if (place == names)
		memcpy(known[names++], name, sizeof(name));
	*kernel_out = place;
	return STATUS_OK;
}
static const struct backend_operations backend = { .kernel_prepare =
							   named_kernel };
static struct device_card *const card = (struct device_card *)(uintptr_t)1;
static const struct exl3_moe_geometry geometry = { .tc_module = "tc",
						   .tcp_module = "tcp",
						   .route_experts =
							   ROUTE_EXPERTS,
						   .layers = LAYERS,
						   .tc_keep_module = "tc_keep",
						   .hidden = HIDDEN,
						   .routes_per_row = ROUTES,
						   .most_pairs = MOST_PAIRS,
						   .experts = EXPERTS,
						   .wide_slice = WIDE,
						   .narrow_slice = NARROW };

static struct linear_range region(uint32_t place, uint64_t bytes)
{
	return (struct linear_range){ REGION_BYTES * place, bytes };
}

/* Layers of FITQ's FP16 forms: one with its odd experts K2.5 with a K3 down, the others K3; and one of K2.5 with a K3
 * down alone */
static struct exl3_layer_widths two_pairs, one_pair;
static uint64_t odd_experts[MOE_GROUP_MASK_WORDS];
static const struct exl3_tc_entries plain_entries = {
	.codebook = EXL3_CODEBOOK_FITQ,
	.form = EXL3_TC_FORM_F16,
	.order = { .suh_last = 1u }
};
/* What a group's experts are stored as and their columns, by hand */
struct shape {
	uint32_t bits_x2, down_bits_x2, intermediate;
};
static struct shape group_shape(enum exl3_tc_grouping grouping, uint32_t group)
{
	const bool even = grouping == EXL3_TC_PAIR_GROUPS && group == 0;
	return (struct shape){
		.bits_x2 = even ? EXL3_BITS_X2_K3 : EXL3_BITS_X2_K2_5,
		.down_bits_x2 = even ? 0u : EXL3_BITS_X2_K3,
		.intermediate = grouping == EXL3_TC_SLICE_GROUPS && group != 0 ?
					NARROW :
					WIDE
	};
}
/* What a caller may leave in a call's record where the groups say it: other widths, another slice */
static uint32_t record_slice(enum exl3_tc_grouping grouping)
{
	return grouping == EXL3_TC_SLICE_GROUPS ? NARROW : WIDE;
}
static struct exl3_tc_groups layer_groups(enum exl3_tc_grouping grouping,
					  uint32_t rows)
{
	struct exl3_tc_groups groups = {
		.grouping = grouping,
		.widths = grouping == EXL3_TC_PAIR_GROUPS ? &two_pairs :
							    &one_pair,
		.slices = { WIDE, NARROW },
		.second_sums =
			region(AT_SUMS, (uint64_t)rows * HIDDEN * sizeof(float))
	};
	memcpy(groups.second_slice, odd_experts, sizeof(odd_experts));
	return groups;
}
static struct exl3_tc_decode_call layer_call(enum exl3_tc_grouping grouping)
{
	const uint64_t job_bytes =
		linear_jobs_byte_count((uint64_t)ROWS * ROUTES);
	return (struct exl3_tc_decode_call){
		.record = { .jobs_offset = REGION_BYTES * AT_JOBS,
			    .hidden_offset = REGION_BYTES * AT_HIDDEN,
			    .workspace_offset = REGION_BYTES * AT_WORKSPACE,
			    .output_offset = REGION_BYTES * AT_OUTPUT,
			    .row_count = ROWS,
			    .job_capacity = JOBS,
			    .intermediate = record_slice(grouping),
			    .bits_x2 = EXL3_BITS_X2_K2,
			    .activation_limit = LIMIT },
		.entries = plain_entries,
		.forms = EXL3_TC_SHORT_FORMS,
		.groups = layer_groups(grouping, ROWS),
		.jobs = region(AT_JOBS, job_bytes),
		.group_jobs = { region(AT_FIRST, job_bytes),
				region(AT_SECOND, job_bytes) }
	};
}
static struct exl3_tcp_prompt_call prompt_call(enum exl3_tc_grouping grouping,
					       enum exl3_tcp_take take)
{
	const uint64_t pick_bytes =
		(uint64_t)PROMPT_ROWS * ROUTES * ROUTER_PICK_BYTES;
	return (struct exl3_tcp_prompt_call){
		.record = { .picks_offset = REGION_BYTES * AT_JOBS,
			    .expert_offsets_offset = REGION_BYTES * AT_TABLE,
			    .hidden_offset = REGION_BYTES * AT_HIDDEN,
			    .workspace_offset = REGION_BYTES * AT_WORKSPACE,
			    .output_offset = REGION_BYTES * AT_OUTPUT,
			    .row_count = PROMPT_ROWS,
			    .intermediate = record_slice(grouping),
			    .bits_x2 = EXL3_BITS_X2_K2,
			    .activation_limit = LIMIT,
			    .half_rows = take == EXL3_TCP_TAKE_ALL ?
						 0u :
						 HALF_ROWS },
		.entries = plain_entries,
		.take = take,
		.groups = layer_groups(grouping, PROMPT_ROWS),
		.picks = region(AT_JOBS, pick_bytes),
		.group_picks = { region(AT_FIRST, pick_bytes),
				 region(AT_SECOND, pick_bytes) }
	};
}

/* The launches of the calls prepared one by one */
struct wanted {
	struct kernel_launch launches[EXL3_TCP_PROMPT_MOST_LAUNCHES];
	uint32_t count;
};
static void want_split(struct wanted *wanted,
		       const struct exl3_tc_decode_call *call)
{
	struct moe_group_jobs_description split = { .jobs = call->jobs,
						    .job_count = JOBS };
	memcpy(split.group_jobs, call->group_jobs, sizeof(split.group_jobs));
	memcpy(split.mask, odd_experts, sizeof(odd_experts));
	expect(moe_group_jobs_prepare(&split, ARENA_BYTES, &backend, card,
				      &wanted->launches[wanted->count++]) ==
		       STATUS_OK,
	       "the job split by itself");
}
static void want_call(struct wanted *wanted, struct exl3_tc_record record,
		      struct shape shape, uint32_t kept)
{
	struct exl3_tc_entries entries = plain_entries;
	struct kernel_launch launches[EXL3_TC_LAUNCHES];
	record.bits_x2 = shape.bits_x2;
	record.intermediate = shape.intermediate;
	entries.down_bits_x2 = shape.down_bits_x2;
	expect(exl3_tc_prepare_entries(&record, entries, EXL3_TC_SHORT_FORMS,
				       &geometry, ARENA_BYTES, &backend, card,
				       launches) == STATUS_OK,
	       "a call by itself");
	memcpy(&wanted->launches[wanted->count], launches,
	       kept * sizeof(launches[0]));
	wanted->count += kept;
}

/* The second group's sums of rows [first, first + rows) into the first's */
static void want_add(struct wanted *wanted, uint32_t first, uint32_t rows)
{
	const uint64_t row_bytes = (uint64_t)HIDDEN * sizeof(float),
		       skipped = first * row_bytes;
	const struct moe_rows_add_description add = {
		.sums = { REGION_BYTES * AT_OUTPUT + skipped,
			  rows * row_bytes },
		.addend = { REGION_BYTES * AT_SUMS + skipped,
			    rows * row_bytes },
		.value_count = (uint64_t)rows * HIDDEN
	};
	expect(moe_rows_add_prepare(&add, ARENA_BYTES, &backend, card,
				    &wanted->launches[wanted->count++]) ==
		       STATUS_OK,
	       "the add by itself");
}

static void compare(const struct exl3_tc_decode_call *call,
		    const struct wanted *wanted, const char *what)
{
	struct kernel_launch launches[EXL3_TC_DECODE_MOST_LAUNCHES];
	uint32_t count = 0;
	expect(exl3_tc_decode_prepare(call, &geometry, ARENA_BYTES, &backend,
				      card, launches, &count) == STATUS_OK &&
		       count == wanted->count &&
		       memcmp(launches, wanted->launches,
			      count * sizeof(launches[0])) == 0,
	       what);
}

static void one_group_check(void)
{
	const struct exl3_tc_decode_call call = layer_call(EXL3_TC_ONE_GROUP);
	struct wanted wanted = { .count = 0 };
	want_call(&wanted, call.record, group_shape(EXL3_TC_ONE_GROUP, 0),
		  EXL3_TC_LAUNCHES);
	compare(&call, &wanted,
		"one group: the call itself, at the layer's widths");
}

static void pair_groups_check(void)
{
	const struct exl3_tc_decode_call call = layer_call(EXL3_TC_PAIR_GROUPS);
	struct wanted wanted = { .count = 0 };
	want_split(&wanted, &call);
	struct exl3_tc_record record = call.record;
	record.jobs_offset = REGION_BYTES * AT_FIRST;
	want_call(&wanted, record, group_shape(EXL3_TC_PAIR_GROUPS, 0),
		  EXL3_TC_COMBINE_LAUNCH);
	record.jobs_offset = REGION_BYTES * AT_SECOND;
	record.pass = EXL3_TC_KEEP_PAIRS;
	want_call(&wanted, record, group_shape(EXL3_TC_PAIR_GROUPS, 1u),
		  EXL3_TC_LAUNCHES);
	compare(&call, &wanted,
		"two width pairs: the split, the first without its combine, the second whole");
}

static void slice_groups_check(void)
{
	const struct exl3_tc_decode_call call =
		layer_call(EXL3_TC_SLICE_GROUPS);
	struct wanted wanted = { .count = 0 };
	want_split(&wanted, &call);
	struct exl3_tc_record record = call.record;
	record.jobs_offset = REGION_BYTES * AT_FIRST;
	want_call(&wanted, record, group_shape(EXL3_TC_SLICE_GROUPS, 0),
		  EXL3_TC_LAUNCHES);
	record.jobs_offset = REGION_BYTES * AT_SECOND;
	record.output_offset = REGION_BYTES * AT_SUMS;
	want_call(&wanted, record, group_shape(EXL3_TC_SLICE_GROUPS, 1u),
		  EXL3_TC_LAUNCHES);
	want_add(&wanted, 0, ROWS);
	compare(&call, &wanted,
		"two slice widths: the split, both whole, the second's sums added");
}

/* The launches [skipped, skipped + kept) of a prompt call by itself, or all behind skipped (kept 0) */
static uint32_t want_prompt(struct wanted *wanted,
			    struct exl3_tcp_record record, struct shape shape,
			    uint32_t skipped, uint32_t kept)
{
	struct exl3_tc_entries entries = plain_entries;
	struct kernel_launch launches[EXL3_TCP_MOST_LAUNCHES];
	uint32_t count = 0;
	record.bits_x2 = shape.bits_x2;
	record.intermediate = shape.intermediate;
	entries.down_bits_x2 = shape.down_bits_x2;
	expect(exl3_tcp_prepare_entries(&record, entries, EXL3_TCP_DEFAULT_FORM,
					&geometry, ARENA_BYTES, &backend, card,
					launches, &count) == STATUS_OK &&
		       count >= skipped + kept,
	       "a prompt call by itself");
	if (count < skipped + kept)
		return 0;
	kept = kept == 0 ? count - skipped : kept;
	memcpy(&wanted->launches[wanted->count], &launches[skipped],
	       kept * sizeof(launches[0]));
	wanted->count += kept;
	return count;
}

/* The picks' split and the second group's whole call, at its widths or its slice */
static void want_second_prompt(struct wanted *wanted,
			       const struct exl3_tcp_prompt_call *call)
{
	struct moe_group_picks_description split = {
		.picks = call->picks, .pick_count = PROMPT_ROWS * ROUTES
	};
	memcpy(split.group_picks, call->group_picks, sizeof(split.group_picks));
	memcpy(split.mask, odd_experts, sizeof(odd_experts));
	expect(moe_group_picks_prepare(&split, ARENA_BYTES, &backend, card,
				       &wanted->launches[wanted->count++]) ==
		       STATUS_OK,
	       "the picks' split by itself");
	struct exl3_tcp_record record = call->record;
	record.picks_offset = REGION_BYTES * AT_SECOND;
	record.output_offset = REGION_BYTES * AT_SUMS;
	record.half_rows = 0;
	(void)want_prompt(wanted, record,
			  group_shape(call->groups.grouping, 1u), 0, 0);
}

static void compare_prompt(const struct exl3_tcp_prompt_call *call,
			   const struct wanted *wanted, const char *what)
{
	struct kernel_launch launches[EXL3_TCP_PROMPT_MOST_LAUNCHES];
	uint32_t count = 0;
	expect(exl3_tcp_prompt_prepare(call, &geometry, ARENA_BYTES, &backend,
				       card, launches, &count) == STATUS_OK &&
		       count == wanted->count &&
		       memcmp(launches, wanted->launches,
			      count * sizeof(launches[0])) == 0,
	       what);
}

/* A chunk whole, then the same chunk's front and halves: together its launches once each, the second group's call
 * before the front, its sums behind each half */
static void prompt_check(enum exl3_tc_grouping grouping)
{
	const bool grouped = grouping != EXL3_TC_ONE_GROUP;
	const uint32_t halves =
		EXL3_TCP_PART_LAUNCHES + EXL3_TCP_SECOND_PART_LAUNCHES;
	struct exl3_tcp_prompt_call call =
		prompt_call(grouping, EXL3_TCP_TAKE_ALL);
	const struct shape shape = group_shape(grouping, 0);
	struct exl3_tcp_record first = call.record;
	first.picks_offset = REGION_BYTES * (grouped ? AT_FIRST : AT_JOBS);
	struct wanted wanted = { .count = 0 };
	if (grouped)
		want_second_prompt(&wanted, &call);
	(void)want_prompt(&wanted, first, shape, 0, 0);
	if (grouped)
		want_add(&wanted, 0, PROMPT_ROWS);
	compare_prompt(&call, &wanted, "a whole chunk");

	first.half_rows = HALF_ROWS;
	struct wanted all = { .count = 0 };
	const uint32_t count = want_prompt(&all, first, shape, 0, 0);
	expect(count > halves, "a split chunk has a front");
	const uint32_t front = count > halves ? count - halves : 1u;
	call = prompt_call(grouping, EXL3_TCP_TAKE_FRONT);
	wanted.count = 0;
	if (grouped)
		want_second_prompt(&wanted, &call);
	(void)want_prompt(&wanted, first, shape, 0, front);
	compare_prompt(&call, &wanted, "a chunk's front");
	call.take = EXL3_TCP_TAKE_FIRST_HALF;
	wanted.count = 0;
	(void)want_prompt(&wanted, first, shape, front, EXL3_TCP_PART_LAUNCHES);
	if (grouped)
		want_add(&wanted, 0, HALF_ROWS);
	compare_prompt(&call, &wanted, "its first half");
	call.take = EXL3_TCP_TAKE_SECOND_HALF;
	wanted.count = 0;
	(void)want_prompt(&wanted, first, shape, front + EXL3_TCP_PART_LAUNCHES,
			  0);
	if (grouped)
		want_add(&wanted, HALF_ROWS, PROMPT_ROWS - HALF_ROWS);
	compare_prompt(&call, &wanted, "its second half");
}

static void refused(struct exl3_tc_decode_call call, const char *what)
{
	struct kernel_launch launches[EXL3_TC_DECODE_MOST_LAUNCHES], before;
	uint32_t count = NAMES;
	memset(launches, UNTOUCHED, sizeof(launches));
	memset(&before, UNTOUCHED, sizeof(before));
	expect(exl3_tc_decode_prepare(&call, &geometry, ARENA_BYTES, &backend,
				      card, launches, &count) != STATUS_OK &&
		       count == NAMES &&
		       memcmp(launches, &before, sizeof(before)) == 0,
	       what);
}

static void refused_prompt(struct exl3_tcp_prompt_call call, const char *what)
{
	struct kernel_launch launches[EXL3_TCP_PROMPT_MOST_LAUNCHES], before;
	uint32_t count = NAMES;
	memset(launches, UNTOUCHED, sizeof(launches));
	memset(&before, UNTOUCHED, sizeof(before));
	expect(exl3_tcp_prompt_prepare(&call, &geometry, ARENA_BYTES, &backend,
				       card, launches, &count) != STATUS_OK &&
		       count == NAMES &&
		       memcmp(launches, &before, sizeof(before)) == 0,
	       what);
}

static void refusals_check(void)
{
	struct exl3_tc_decode_call call = layer_call(EXL3_TC_SLICE_GROUPS);
	call.groups.second_sums.byte_count -= sizeof(float);
	refused(call, "a second group's sums a value short");
	call = layer_call(EXL3_TC_SLICE_GROUPS);
	call.record.shared_sum = 1u;
	call.record.shared_offset = REGION_BYTES * AT_SHARED;
	refused(call, "the shared expert's rows in one of two combines");
	/* a layer's widths, for every grouping: none, or a pair more or less than its groups run */
	static const enum exl3_tc_grouping groupings[] = {
		EXL3_TC_ONE_GROUP, EXL3_TC_PAIR_GROUPS, EXL3_TC_SLICE_GROUPS
	};
	for (size_t place = 0; place < sizeof(groupings) / sizeof(groupings[0]);
	     place++) {
		const struct exl3_layer_widths *const others[] = {
			NULL, groupings[place] == EXL3_TC_PAIR_GROUPS ?
				      &one_pair :
				      &two_pairs
		};
		for (size_t other = 0;
		     other < sizeof(others) / sizeof(others[0]); other++) {
			call = layer_call(groupings[place]);
			call.groups.widths = others[other];
			refused(call,
				"a step over widths its groups do not run");
			struct exl3_tcp_prompt_call chunk = prompt_call(
				groupings[place], EXL3_TCP_TAKE_ALL);
			chunk.groups.widths = others[other];
			refused_prompt(
				chunk,
				"a chunk over widths its groups do not run");
		}
	}
	const struct exl3_tc_groups groups =
		layer_groups(EXL3_TC_SLICE_GROUPS, ROWS);
	expect(exl3_tc_groups_valid(&groups, EXPERTS) &&
		       !exl3_tc_groups_valid(&groups, EXPERTS + 1u),
	       "more experts than the groups' masks have bits");
	struct exl3_tcp_prompt_call prompt =
		prompt_call(EXL3_TC_PAIR_GROUPS, EXL3_TCP_TAKE_FRONT);
	prompt.record.half_rows = 0;
	refused_prompt(prompt, "the front of a chunk without halves");
	prompt = prompt_call(EXL3_TC_PAIR_GROUPS, EXL3_TCP_TAKE_ALL);
	prompt.record.half_rows = HALF_ROWS;
	refused_prompt(prompt, "all launches of a chunk of two halves");
}

int main(void)
{
	bool taken = true;
	for (uint32_t expert = 0; expert < EXPERTS; expert++)
		taken = exl3_layer_widths_add(
				&two_pairs, expert,
				(struct exl3_width_pair){
					(expert & 1u) != 0 ? K2_5 : K3, K3 }) &&
			exl3_layer_widths_add(&one_pair, expert,
					      (struct exl3_width_pair){ K2_5,
									K3 }) &&
			taken;
	expect(taken, "the layers' widths");
	exl3_layer_widths_mask(&two_pairs, 1u, odd_experts,
			       MOE_GROUP_MASK_WORDS);
	one_group_check();
	pair_groups_check();
	slice_groups_check();
	prompt_check(EXL3_TC_ONE_GROUP);
	prompt_check(EXL3_TC_PAIR_GROUPS);
	prompt_check(EXL3_TC_SLICE_GROUPS);
	refusals_check();
	(void)printf("exl3_tc_groups_test: %s\n",
		     failures == 0 ? "PASS" : "FAILED");
	return failures == 0 ? 0 : 1;
}
