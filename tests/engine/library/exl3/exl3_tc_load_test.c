/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_tc_load_test: a layer's load steps (exl3_tc_load.h) on the host, over a card that is a block of host memory:
 * which matrices each repacking launch is given, in one group, by width pair and by slice, each expert once; a layer
 * whose second group is empty, or whose widths are not its groups', refused; and the suh compared, over more rows than
 * copies in flight, equal and with one bit changed in any row.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/exl3/exl3_tc_load.h"

#define HIDDEN 5120u
#define WIDE 640u
#define NARROW 512u
#define ROUTES 8u
#define MOST_PAIRS 512u
#define EXPERTS 384u
#define K3 3u
#define K2_5 40u /* stored */
#define CARD_BYTES 65536u
#define TABLE_PLACE 4096u
#define WORKSPACE_PLACE 32768u
#define STAGING_WORDS 4096u
#define MOST_RUNS 4u
#define ONE_RUN 1u
#define TWO_RUNS 2u
#define LAUNCHES 2u /* a run's: gate and up, then down */
#define DOWN 2u /* the down matrix's projection */
#define MATRIX_STRIDE 16u
#define FIRST_MATRIX (UINT64_C(1) << 20) /* no launch here reads a matrix */
#define ARENA_BYTES (UINT64_C(1) << 40)
#define SUH_INPUTS 128u
#define SUH_ROWS (2u * BACKEND_MAXIMUM_UPLOADS_IN_FLIGHT + 1u)

static uint32_t failures;

static void expect(bool holds, const char *what)
{
	if (!holds) {
		failures++;
		(void)fprintf(stderr, "FAILED: %s\n", what);
	}
}

static unsigned char card_bytes[CARD_BYTES];
static uint64_t staging[STAGING_WORDS];
/* what the card was asked to run: each run's records, and the first group's or the whole table as it stood then */
static struct {
	struct exl3_tc_stream_record records[LAUNCHES];
	uint64_t table[EXPERTS][EXL3_TC_EXPERT_MATRICES];
} runs[MOST_RUNS];
static uint32_t run_count, upload_count;

MUST_CHECK static result_status
kernel_named(struct device_card *card, const char *module, const char *kernel,
	     uint32_t argument_bytes, uint32_t *kernel_out)
{
	(void)card;
	(void)module;
	(void)kernel;
	(void)argument_bytes;
	*kernel_out = 1u;
	return STATUS_OK;
}
MUST_CHECK static result_status upload(struct device_card *card, uint64_t place,
				       const void *from, uint64_t bytes,
				       uint64_t *ticket_out)
{
	(void)card;
	upload_count++;
	if (place > CARD_BYTES || bytes > CARD_BYTES - place)
		return STATUS_INVALID_ARGUMENT;
	memcpy(&card_bytes[place], from, bytes);
	*ticket_out = 1u;
	return STATUS_OK;
}
/* a copy to the host arrives when it is waited for, not before; more than the card takes at once is refused */
static struct {
	void *into;
	uint64_t place, bytes;
} pending[BACKEND_MAXIMUM_UPLOADS_IN_FLIGHT];
static uint32_t pending_count;
MUST_CHECK static result_status download(struct device_card *card,
					 uint64_t place, void *into,
					 uint64_t bytes, uint64_t *ticket_out)
{
	(void)card;
	if (place > CARD_BYTES || bytes > CARD_BYTES - place ||
	    pending_count == BACKEND_MAXIMUM_UPLOADS_IN_FLIGHT)
		return STATUS_INVALID_ARGUMENT;
	pending[pending_count].into = into;
	pending[pending_count].place = place;
	pending[pending_count++].bytes = bytes;
	*ticket_out = pending_count;
	return STATUS_OK;
}
MUST_CHECK static result_status waited(struct device_card *card,
				       uint64_t ticket, uint64_t limit)
{
	(void)card;
	(void)ticket;
	(void)limit;
	for (uint32_t copy = 0; copy < pending_count; copy++)
		memcpy(pending[copy].into, &card_bytes[pending[copy].place],
		       pending[copy].bytes);
	pending_count = 0;
	return STATUS_OK;
}
MUST_CHECK static result_status run(struct device_card *card,
				    const struct kernel_launch *launches,
				    uint32_t count)
{
	(void)card;
	if (run_count == MOST_RUNS || count != LAUNCHES)
		return STATUS_INVALID_ARGUMENT;
	for (uint32_t launch = 0; launch < count; launch++)
		memcpy(&runs[run_count].records[launch],
		       launches[launch].argument,
		       sizeof(runs[run_count].records[launch]));
	memcpy(runs[run_count].table,
	       &card_bytes[runs[run_count].records[0].expert_offsets_offset],
	       sizeof(runs[run_count].table));
	run_count++;
	return STATUS_OK;
}
MUST_CHECK static result_status idle(struct device_card *card, uint64_t limit)
{
	(void)card;
	(void)limit;
	return STATUS_OK;
}
static const struct backend_operations backend = { .kernel_prepare =
							   kernel_named,
						   .upload_begin = upload,
						   .upload_wait = waited,
						   .download_begin = download,
						   .launch_run = run,
						   .launch_wait = idle };
static const struct exl3_tc_load_site site = {
	.backend = &backend,
	.card = (struct device_card *)(uintptr_t)1,
	.arena_byte_count = ARENA_BYTES,
	.staging = staging,
	.staging_byte_count = sizeof(staging)
};
static const struct exl3_moe_geometry geometry = { .tc_module = "tc",
						   .hidden = HIDDEN,
						   .routes_per_row = ROUTES,
						   .most_pairs = MOST_PAIRS,
						   .experts = EXPERTS,
						   .wide_slice = WIDE,
						   .narrow_slice = NARROW };

static uint64_t matrices[EXPERTS][EXL3_TC_EXPERT_MATRICES];
/* the odd experts' pair another than the others'; and one pair alone */
static struct exl3_layer_widths two_pairs, one_pair;

static bool is_second(uint32_t expert)
{
	return (expert & 1u) != 0;
}

/* One run's records against its group: the table's place, the slice, the widths, and its experts in order */
static void run_check(uint32_t index, uint64_t place, uint32_t slice,
		      struct exl3_width_pair pair, uint32_t group, bool whole)
{
	const struct exl3_tc_stream_record
		*const up = &runs[index].records[0],
		       *const down = &runs[index].records[1];
	uint32_t found = 0;
	bool in_order = true;
	for (uint32_t expert = 0; expert < EXPERTS; expert++)
		if (whole || is_second(expert) == (group != 0))
			in_order = memcmp(runs[index].table[found++],
					  matrices[expert],
					  sizeof(matrices[expert])) == 0 &&
				   in_order;
	expect(in_order && up->expert_count == found &&
		       down->expert_count == found,
	       "a group's experts, each once and in order");
	expect(up->expert_offsets_offset == place &&
		       down->expert_offsets_offset == place &&
		       up->first_projection == 0 &&
		       up->projections == EXL3_TC_PROJECTIONS &&
		       down->first_projection == DOWN &&
		       down->projections == 1u,
	       "gate and up, then down, over one table");
	expect(up->intermediate == slice && down->intermediate == slice &&
		       up->bits_x2 == exl3_bits_x2(pair.gate_up) &&
		       down->bits_x2 == exl3_bits_x2(pair.down),
	       "at the group's slice and widths");
}

static struct exl3_tc_repack_layer
layer_of(enum exl3_tc_grouping grouping, const struct exl3_layer_widths *widths)
{
	struct exl3_tc_repack_layer layer = {
		.matrices =
			(const uint64_t(*)[EXL3_TC_EXPERT_MATRICES])matrices,
		.table_offset = TABLE_PLACE,
		.groups = { .grouping = grouping,
			    .widths = widths,
			    .slices = { WIDE, NARROW } },
		.slice = NARROW,
		.workspace = { WORKSPACE_PLACE, sizeof(matrices) }
	};
	exl3_layer_widths_mask(&two_pairs, 1u, layer.groups.second_slice,
			       MOE_GROUP_MASK_WORDS);
	return layer;
}
MUST_CHECK static result_status repack(enum exl3_tc_grouping grouping,
				       const struct exl3_layer_widths *widths)
{
	const struct exl3_tc_repack_layer layer = layer_of(grouping, widths);
	run_count = upload_count = 0;
	return exl3_tc_layer_repack(&layer, &geometry, &site);
}

static void repack_check(void)
{
	const struct exl3_width_pair first = two_pairs.pairs[0],
				     second = two_pairs.pairs[1],
				     alone = one_pair.pairs[0];
	expect(repack(EXL3_TC_ONE_GROUP, &one_pair) == STATUS_OK &&
		       run_count == ONE_RUN,
	       "one group: one run");
	run_check(0, TABLE_PLACE, NARROW, alone, 0, true);
	expect(repack(EXL3_TC_PAIR_GROUPS, &two_pairs) == STATUS_OK &&
		       run_count == TWO_RUNS,
	       "two width pairs: two runs");
	run_check(0, WORKSPACE_PLACE, NARROW, first, 0, false);
	run_check(1, WORKSPACE_PLACE, NARROW, second, 1u, false);
	expect(repack(EXL3_TC_SLICE_GROUPS, &one_pair) == STATUS_OK &&
		       run_count == TWO_RUNS,
	       "two slices: two runs");
	run_check(0, WORKSPACE_PLACE, WIDE, alone, 0, false);
	run_check(1, WORKSPACE_PLACE, NARROW, alone, 1u, false);
	struct exl3_layer_widths first_alone = two_pairs;
	memset(first_alone.pair_of, 0, sizeof(first_alone.pair_of));
	expect(repack(EXL3_TC_PAIR_GROUPS, &first_alone) != STATUS_OK,
	       "a second group of no expert is refused");
}

/* Refused before anything is copied or run, since a matrix repacked at another's widths is lost */
static void refusals_check(void)
{
	static const enum exl3_tc_grouping groupings[] = {
		EXL3_TC_ONE_GROUP, EXL3_TC_PAIR_GROUPS, EXL3_TC_SLICE_GROUPS
	};
	for (size_t place = 0; place < sizeof(groupings) / sizeof(groupings[0]);
	     place++) {
		const enum exl3_tc_grouping grouping = groupings[place];
		const bool by_pair = grouping == EXL3_TC_PAIR_GROUPS;
		expect(repack(grouping, NULL) == STATUS_INVALID_ARGUMENT &&
			       run_count + upload_count == 0,
		       "a layer without its widths");
		expect(repack(grouping, by_pair ? &one_pair : &two_pairs) ==
				       STATUS_INVALID_ARGUMENT &&
			       run_count + upload_count == 0,
		       "a layer whose width pairs are not its groups'");
		struct exl3_moe_geometry larger = geometry;
		larger.experts = EXPERTS + 1u;
		const struct exl3_tc_repack_layer layer =
			layer_of(grouping, by_pair ? &two_pairs : &one_pair);
		expect(grouping == EXL3_TC_ONE_GROUP ||
			       (exl3_tc_layer_repack(&layer, &larger, &site) ==
					STATUS_INVALID_ARGUMENT &&
				run_count + upload_count == 0),
		       "more experts than the groups' masks have bits");
	}
}

static void suh_check(void)
{
	uint64_t offsets[SUH_ROWS];
	const uint64_t row_bytes = (uint64_t)SUH_INPUTS * EXL3_HALF_BYTES;
	for (uint32_t row = 0; row < SUH_ROWS; row++) {
		offsets[row] = (SUH_ROWS - 1u - row) * row_bytes;
		for (uint32_t byte = 0; byte < row_bytes; byte++)
			card_bytes[offsets[row] + byte] = (unsigned char)byte;
	}
	bool shared = false;
	expect(exl3_tc_suh_compare(offsets, SUH_ROWS, SUH_INPUTS, &site,
				   &shared) == STATUS_OK &&
		       shared,
	       "equal suh");
	bool found = true;
	for (uint32_t row = 0; row < SUH_ROWS; row++) {
		unsigned char *const byte =
			&card_bytes[offsets[row] + row_bytes - 1u];
		*byte ^= 1u;
		found = exl3_tc_suh_compare(offsets, SUH_ROWS, SUH_INPUTS,
					    &site, &shared) == STATUS_OK &&
			!shared && found;
		*byte ^= 1u;
	}
	expect(found, "one bit apart in any row is found");
	struct exl3_tc_load_site small = site;
	small.staging_byte_count = SUH_ROWS * row_bytes - 1u;
	expect(exl3_tc_suh_compare(offsets, SUH_ROWS, SUH_INPUTS, &small,
				   &shared) == STATUS_INVALID_ARGUMENT,
	       "a staging block a byte short is refused");
}

int main(void)
{
	bool taken = true;
	for (uint32_t expert = 0; expert < EXPERTS; expert++) {
		for (uint32_t matrix = 0; matrix < EXL3_TC_EXPERT_MATRICES;
		     matrix++)
			matrices[expert][matrix] =
				FIRST_MATRIX +
				((uint64_t)expert * EXL3_TC_EXPERT_MATRICES +
				 matrix) *
					MATRIX_STRIDE;
		taken = exl3_layer_widths_add(
				&two_pairs, expert,
				(struct exl3_width_pair){
					is_second(expert) ? K2_5 : K3, K3 }) &&
			exl3_layer_widths_add(&one_pair, expert,
					      (struct exl3_width_pair){ K2_5,
									K3 }) &&
			taken;
	}
	expect(taken, "the layers' widths");
	memcpy(&card_bytes[TABLE_PLACE], matrices, sizeof(matrices));
	repack_check();
	refusals_check();
	suh_check();
	(void)printf("exl3_tc_load_test: %s\n",
		     failures == 0 ? "PASS" : "FAILED");
	return failures == 0 ? 0 : 1;
}
