/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_fitq2_launches_test.c: every launch that fitq2_moe_prepare makes for the model's routed experts, on the host:
 * both classes of card, the three slices, steps of a job table, wide steps and chunks from one row to the most, each
 * code alone, a chunk's sets of codes and all of them, the engine's runs and the long ones.
 *   - Each launch is one its card would take (support/kernel_limits.h) and covers exactly the outputs its record names
 *     (fitq2_launch_cover.h).
 *   - Of a chunk's products each code of the layer has one launch a pass for the short tiles and one for the long
 *     ones, which may be the same; of a step's by rows one down, the last, has the grid row for the rows without a job.
 *   - A step by rows keeps a digit a lane where that was measured to be faster, and nowhere else (samples).
 *   - The PRO reads an expert's matrices once for a step's rows where that was measured to be faster, and nowhere else.
 *   - No call of 1 to EVERY_ROWS_MOST rows gets the plain products beside the fast launches, on either class of card,
 *     but the ones plain_calls names, which do get them. A step of eight rows on the PRO once did.
 *   - A launch with an eighth of its columns, and one with more shared memory than a card has, are seen.
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/library/fitq2/fitq2_chunk_records.h"
#include "engine/library/fitq2/fitq2_launch_cover.h"
#include "engine/library/fitq2/fitq2_moe.h"
#include "engine/library/moe/moe_dispatch_records.h"
#include "engine/program/step_records.h"
#include "models/deepseek_v41_flash/moe/ds41f_fitq2_moe_geometry.h"
#include "support/host_memory_backend.h"
#include "support/kernel_limits.h"

#define CARDS 2u
#define CMP_CARD 0u
#define PRO_CARD 1u
#define CARD_BYTES 4096u
#define ARENA_BYTES (1ull << 34) /* what the ranges lie in: none is touched */
#define ALIGNMENT 256u
#define CODES (FITQ2_CODES + 1u) /* plain8 behind them */
#define EVERY_CODE ((1u << CODES) - 1u)
#define DOWN_CODE_STEP \
	5u /* the downs' codes: other ones than gate's and up's */
#define DOWN_CODE_FIRST 3u
#define HELD_COLUMNS 8u /* of cells a block of the held form takes */
#define HALF_CHUNK_ROWS 2048u
#define SHORT_SLICE_ROWS 192u
#define MID_SLICE_ROWS 768u
#define SPLIT_DOWN_GRIDS 2u /* one each for short and long tiles */
#define DOWN_FROM_END 2u /* the last down, in front of the combine */
#define ACTIVATION_LIMIT 10.0f
#define STEP_FLOOR 0x1p-7f

static const uint32_t classes[CARDS] = { [CMP_CARD] = ARITHMETIC_CLASS_SM_80,
					 [PRO_CARD] = ARITHMETIC_CLASS_SM_120 };
struct call_rows {
	uint32_t rows;
};
static const struct call_rows call_rows[] = {
	{ 1 },	  { 2 },
	{ 3 },	  { 6 },
	{ 7 },	  { 8 },
	{ 9 },	  { 24 },
	{ 64 },	  { 65 },
	{ 128 },  { 129 },
	{ 256 },  { 300 },
	{ 512 },  { 520 },
	{ 1000 }, { 1024 },
	{ 1500 }, { 2048 },
	{ 3072 }, { DS41F_FITQ2_MOST_ROWS }
};
#define SET_CODES(name, codes, tall_groups, few_groups, resident, \
		  few_gate_rows)                                  \
	{ codes },
static const struct code_set {
	uint32_t codes;
} code_sets[] = { FITQ2_CHUNK_SETS(SET_CODES){ EVERY_CODE } };
#define SETS (uint32_t)(sizeof(code_sets) / sizeof(code_sets[0]))

/* A call's way: from a job table with the scratch and without it, a chunk's, and that with a wide step's products
 * where they take it; each plain and fast */
enum call_kind {
	CALL_STEP,
	CALL_STEP_NO_SCRATCH,
	CALL_CHUNK,
	CALL_WIDE_STEP,
	CALL_KINDS
};
/* The most rows that are asked for a kind; of a wide step one more than its products take */
static const struct kind_rows {
	uint32_t most;
} kind_rows[CALL_KINDS] = {
	[CALL_STEP] = { DS41F_FITQ2_MOST_STEP_ROWS },
	[CALL_STEP_NO_SCRATCH] = { DS41F_FITQ2_MOST_STEP_ROWS },
	[CALL_CHUNK] = { DS41F_FITQ2_MOST_ROWS },
	[CALL_WIDE_STEP] = { FITQ2_WIDE_STEP_MOST_ROWS + 1u }
};
struct call {
	uint32_t card, inner, rows, codes, tall_rows;
	enum call_kind kind;
	bool is_plain, is_even; /* even: the downs have gate's and up's codes */
};

static struct device_card *cards[CARDS];
static uint32_t failures, calls_made, launches_seen;

static void expect(bool condition, const struct call *call, const char *what)
{
	if (condition)
		return;
	(void)printf("FAILED: card %" PRIu32 ", slice %" PRIu32 ", %" PRIu32
		     " rows, codes %" PRIx32 ", long runs from %" PRIu32
		     ", kind %d%s%s: %s\n",
		     call->card, call->inner, call->rows, call->codes,
		     call->tall_rows, (int)call->kind,
		     call->is_plain ? ", plain" : "",
		     call->is_even ? ", one set of codes" : "", what);
	failures++;
}

static struct linear_range range_next(uint64_t *end, uint64_t byte_count)
{
	const struct linear_range range = { *end, byte_count };
	*end += (byte_count + ALIGNMENT - 1u) / ALIGNMENT * ALIGNMENT;
	return range;
}

static uint32_t down_codes_of(uint32_t gate_up_codes)
{
	uint32_t codes = 0;
	for (uint32_t code = 0; code < CODES; code++)
		if ((gate_up_codes >> code & 1u) != 0)
			codes |= 1u
				 << (code * DOWN_CODE_STEP + DOWN_CODE_FIRST) %
					    CODES;
	return codes;
}

static struct fitq2_moe_description
description_of(const struct call *call,
	       const struct fitq2_moe_geometry *geometry)
{
	uint64_t end = ALIGNMENT;
	const uint64_t places = (uint64_t)call->rows * geometry->routes_per_row,
		       values = (uint64_t)call->rows * geometry->hidden;
	struct fitq2_moe_description description = {
		.hidden = range_next(&end, values * sizeof(uint16_t)),
		.input_signs =
			range_next(&end, geometry->hidden * sizeof(uint16_t)),
		.workspace = range_next(&end, fitq2_moe_workspace_byte_count(
						      geometry, call->rows,
						      call->inner)),
		.output = range_next(&end, values * sizeof(float)),
		.row_count = call->rows,
		.intermediate = call->inner,
		.gate_up_codes = call->codes,
		.down_codes = call->is_even ? call->codes :
					      down_codes_of(call->codes),
		.activation_limit = ACTIVATION_LIMIT,
		.step_floor = STEP_FLOOR,
		.is_plain = call->is_plain,
		.has_wide_step = call->kind == CALL_WIDE_STEP,
		.has_own_steps = call->is_even,
		.has_job_tiles = call->is_even,
		.arithmetic_class = classes[call->card]
	};
	if (call->kind >= CALL_CHUNK) {
		description.tiles = range_next(
			&end, (uint64_t)ROUTER_WIDE_TILES(call->rows) *
				      sizeof(struct wide_expert_tile));
		description.pairs =
			range_next(&end, places * sizeof(struct wide_pair));
	} else {
		description.jobs = range_next(
			&end, places * sizeof(struct expert_job_record));
	}
	if (call->kind == CALL_STEP || call->kind == CALL_WIDE_STEP)
		description.scratch = range_next(
			&end, (uint64_t)FITQ2_MOE_SCRATCH_PLACES *
				      geometry->hidden * sizeof(int64_t));
	return description;
}

/* The tiles a chunk's product may take, short and long ones apart (fitq2_chunk_records.h) */
struct tile_kind {
	uint32_t bit;
};
static const struct tile_kind tile_kinds[] = { { FITQ2_SHORT_TILES },
					       { FITQ2_LONG_TILES } };
#define TILE_KINDS (uint32_t)(sizeof(tile_kinds) / sizeof(tile_kinds[0]))

/* A pass's launches together: a chunk's take every code of it once for the short tiles and once for the long ones, a
 * step's by rows have one row of the rest */
static void check_passes(const struct call *call,
			 const struct fitq2_moe_description *description,
			 const struct kernel_launch *launches, uint32_t count)
{
	uint32_t taken[FITQ2_MOE_DOWN + 1u][TILE_KINDS] = { { 0 } };
	uint32_t rest = 0, by_rows = 0;
	bool is_once = true, has_codes = false; /* a chunk's */
	for (uint32_t at = 0; at < count; at++) {
		struct test_host_memory_backend_kernel kernel;
		struct fitq2_moe_record record;
		memcpy(&record, launches[at].argument, sizeof(record));
		if (!test_host_memory_backend_kernel_of(
			    call->card, launches[at].kernel, &kernel))
			return;
		const uint32_t codes = record.codes & EVERY_CODE;
		has_codes = has_codes || codes != 0;
		for (uint32_t kind = 0;
		     kind < TILE_KINDS && record.pass <= FITQ2_MOE_DOWN;
		     kind++) {
			if ((record.codes & tile_kinds[kind].bit) == 0)
				continue;
			is_once = is_once &&
				  (taken[record.pass][kind] & codes) == 0;
			taken[record.pass][kind] |= codes;
		}
		if (strncmp(kernel.function_name, "fitq2_rows_",
			    strlen("fitq2_rows_")) != 0)
			continue;
		by_rows++;
		rest += launches[at].grid[1] == record.tile_count + 1u ? 1u :
									 0u;
	}
	for (uint32_t kind = 0; kind < TILE_KINDS && has_codes; kind++)
		is_once = is_once &&
			  taken[FITQ2_MOE_GATE_UP][kind] ==
				  description->gate_up_codes &&
			  taken[FITQ2_MOE_DOWN][kind] ==
				  description->down_codes;
	expect(is_once, call,
	       "every code of a pass has one launch for each kind of tile");
	expect(rest == (by_rows != 0 ? 1u : 0u), call,
	       "one down has the rows without a job");
}

static void check_call(const struct call *call)
{
	struct fitq2_moe_geometry geometry = DS41F_FITQ2_MOE_GEOMETRY;
	geometry.tall_rows = call->tall_rows;
	const struct fitq2_moe_description description =
		description_of(call, &geometry);
	struct kernel_launch launches[FITQ2_MOE_LAUNCHES];
	uint32_t count = 0;
	const bool is_made =
		fitq2_moe_prepare(&description, &geometry, ARENA_BYTES,
				  &test_host_memory_backend, cards[call->card],
				  launches, &count) == STATUS_OK;
	expect(is_made && count != 0, call, "the call prepares");
	if (!is_made || count == 0)
		return;
	calls_made++;
	launches_seen += count;
	expect(test_launches_fit("the experts", call->card, launches, count),
	       call, "the card takes every launch");
	bool covers = true;
	for (uint32_t at = 0; at < count && covers; at++) {
		struct test_host_memory_backend_kernel kernel;
		covers = test_host_memory_backend_kernel_of(
				 call->card, launches[at].kernel, &kernel) &&
			 test_fitq2_launch_covers(kernel.function_name,
						  &launches[at],
						  geometry.hidden);
	}
	expect(covers, call, "every launch covers its record's outputs");
	check_passes(call, &description, launches, count);
}

/* The two faults a wrong form's numbers have, in a chunk's down */
static void check_planted(void)
{
	const struct call call = { .card = CARDS - 1u,
				   .inner = DS41F_FITQ2_FULL_SLICE,
				   .rows = DS41F_FITQ2_MOST_ROWS,
				   .codes = 1u << FITQ2_FQ1P5,
				   .tall_rows = DS41F_FITQ2_TALL_ROWS,
				   .kind = CALL_CHUNK };
	const struct fitq2_moe_geometry geometry = DS41F_FITQ2_MOE_GEOMETRY;
	const struct fitq2_moe_description description =
		description_of(&call, &geometry);
	struct kernel_launch launches[FITQ2_MOE_LAUNCHES];
	uint32_t count = 0;
	struct test_host_memory_backend_kernel kernel;
	const bool is_made =
		fitq2_moe_prepare(&description, &geometry, ARENA_BYTES,
				  &test_host_memory_backend, cards[call.card],
				  launches, &count) == STATUS_OK &&
		count > DOWN_FROM_END &&
		test_host_memory_backend_kernel_of(
			call.card, launches[count - DOWN_FROM_END].kernel,
			&kernel);
	expect(is_made, &call, "the planted call prepares");
	if (!is_made)
		return;
	struct kernel_launch planted =
		launches[count - DOWN_FROM_END]; /* its down */
	planted.grid[0] /= HELD_COLUMNS;
	expect(!test_fitq2_launch_covers(kernel.function_name, &planted,
					 geometry.hidden) &&
		       test_launches_fit("planted", call.card, &planted, 1u),
	       &call, "too few columns are seen, and by no card");
	planted = launches[count - DOWN_FROM_END];
	planted.dynamic_shared_byte_count =
		TEST_HOST_MEMORY_BACKEND_MOST_DYNAMIC_SHARED_BYTES_SM_120 + 1u;
	expect(!test_launches_fit("planted", call.card, &planted, 1u), &call,
	       "too much shared memory is seen");
}

#define EVERY_ROWS_MOST 2048u
#define EVERY_SLICE 0u
/* The calls that have no fast launches, up to FITQ2_MOE_FEW_ROWS rows; no program of a split makes one */
static const struct plain_call {
	uint32_t card, inner;
	enum call_kind kind;
} plain_calls[] = {
	/* a fast step adds its blocks' parts in the scratch */
	{ CMP_CARD, EVERY_SLICE, CALL_STEP_NO_SCRATCH },
	{ PRO_CARD, EVERY_SLICE, CALL_STEP_NO_SCRATCH },
	/* the PRO's steps are of whole matrices: the cards of a tensor split, which cut them, are of class 80 */
	{ PRO_CARD, DS41F_FITQ2_NARROW_SLICE, CALL_STEP },
	{ PRO_CARD, DS41F_FITQ2_WIDE_SLICE, CALL_STEP },
};

static bool plain_is_named(const struct call *call)
{
	bool is_named = false;
	for (size_t at = 0; at < sizeof(plain_calls) / sizeof(plain_calls[0]);
	     at++)
		is_named = is_named || (plain_calls[at].card == call->card &&
					plain_calls[at].kind == call->kind &&
					(plain_calls[at].inner == EVERY_SLICE ||
					 plain_calls[at].inner == call->inner));
	return is_named && call->rows <= FITQ2_MOE_FEW_ROWS;
}

static void check_fast(const struct call *call)
{
	const struct fitq2_moe_geometry geometry = DS41F_FITQ2_MOE_GEOMETRY;
	const struct fitq2_moe_description description =
		description_of(call, &geometry);
	struct kernel_launch launches[FITQ2_MOE_LAUNCHES];
	uint32_t count = 0;
	bool is_made = fitq2_moe_prepare(&description, &geometry, ARENA_BYTES,
					 &test_host_memory_backend,
					 cards[call->card], launches,
					 &count) == STATUS_OK &&
		       count != 0;
	bool has_plain = false;
	for (uint32_t at = 0; is_made && at < count; at++) {
		struct test_host_memory_backend_kernel kernel;
		is_made = test_host_memory_backend_kernel_of(
			call->card, launches[at].kernel, &kernel);
		has_plain = has_plain ||
			    (is_made && strcmp(kernel.function_name,
					       "fitq2_moe_products") == 0);
	}
	expect(is_made, call, "a call of any rows prepares");
	expect(!is_made || has_plain == plain_is_named(call), call,
	       has_plain ?
		       "it falls to the plain launches, which no table names" :
		       "it has fast launches, though a table says plain");
	calls_made++;
	launches_seen += count;
}

static void check_every_row(uint32_t card, uint32_t inner, uint32_t codes)
{
	for (uint32_t rows = 1; rows <= EVERY_ROWS_MOST; rows++)
		for (uint32_t kind = 0; kind < CALL_KINDS; kind++) {
			const struct call call = {
				.card = card,
				.inner = inner,
				.rows = rows,
				.codes = codes,
				.tall_rows = DS41F_FITQ2_TALL_ROWS,
				.kind = (enum call_kind)kind,
				.is_even = true
			};
			if (rows <= kind_rows[kind].most)
				check_fast(&call);
		}
}

#define THREE_CODES 7u /* neighbours, from the first on */
#define OWN_LAUNCHES 2u /* gate and up, down */
/* A step's calls on a CMP card and whether they keep a digit a lane, on both sides of the measured limits. own: the end
 * of the name of both launches' kernels, those for exactly these codes; NULL: their groups' */
struct form_sample {
	uint32_t inner, rows, codes;
	bool is_by_digit;
	const char *own;
};
static const struct form_sample form_samples[] = {
	{ DS41F_FITQ2_FULL_SLICE, 1, THREE_CODES << FITQ2_FQ2P5, false, NULL },
	{ DS41F_FITQ2_FULL_SLICE, 2, THREE_CODES << FITQ2_FQ2P5, true, NULL },
	{ DS41F_FITQ2_FULL_SLICE, 8, 1u << FITQ2_FQ1P75, true, NULL },
	{ DS41F_FITQ2_FULL_SLICE, 7, THREE_CODES << FITQ2_FQ1P75, false, NULL },
	{ DS41F_FITQ2_FULL_SLICE, 8, 1u << FITQ2_FQ4, false, NULL },
	{ DS41F_FITQ2_WIDE_SLICE, 3, THREE_CODES << FITQ2_FQ2, false, NULL },
	{ DS41F_FITQ2_WIDE_SLICE, 6, THREE_CODES << FITQ2_FQ2, true, NULL },
	{ DS41F_FITQ2_WIDE_SLICE, 6, THREE_CODES << FITQ2_FQ1P5, false, NULL },
	{ DS41F_FITQ2_NARROW_SLICE, 1, THREE_CODES << FITQ2_FQ1P5, true, NULL },
	{ DS41F_FITQ2_NARROW_SLICE, 6, 1u << FITQ2_FQ3P5, false, NULL },
	{ DS41F_FITQ2_NARROW_SLICE, 7, THREE_CODES << FITQ2_FQ2, true, NULL },
	{ DS41F_FITQ2_NARROW_SLICE, 7, THREE_CODES << FITQ2_FQ2P5, true, NULL },
	{ DS41F_FITQ2_WIDE_SLICE, 7, THREE_CODES << FITQ2_FQ3, false, NULL },
	{ DS41F_FITQ2_FULL_SLICE, 7, THREE_CODES << FITQ2_FQ2, true, NULL },
	/* eight rows, the kernels for exactly these codes, over slices and whole matrices: two rows a read, a digit a
	 * lane by another name */
	{ DS41F_FITQ2_NARROW_SLICE, 8, THREE_CODES << FITQ2_FQ2, false,
	  "_fq2_fq3" },
	{ DS41F_FITQ2_WIDE_SLICE, 8, THREE_CODES << FITQ2_FQ2, false,
	  "_fq2_fq3" },
	{ DS41F_FITQ2_NARROW_SLICE, 8, THREE_CODES << FITQ2_FQ2P5, false,
	  "_fq2p5_fq3p5" },
	{ DS41F_FITQ2_NARROW_SLICE, 8, THREE_CODES << FITQ2_FQ3, false,
	  "_fq3_fq4" },
	{ DS41F_FITQ2_WIDE_SLICE, 8, THREE_CODES << FITQ2_FQ3, false,
	  "_fq3_fq4" },
	{ DS41F_FITQ2_FULL_SLICE, 8, THREE_CODES << FITQ2_FQ2, false,
	  "_fq2_fq3" },
	{ DS41F_FITQ2_FULL_SLICE, 8, THREE_CODES << FITQ2_FQ2P5, false,
	  "_fq2p5_fq3p5" },
	{ DS41F_FITQ2_FULL_SLICE, 8, THREE_CODES << FITQ2_FQ3, false,
	  "_fq3_fq4" },
	/* with a quarter code among them too, one launch a pass */
	{ DS41F_FITQ2_FULL_SLICE, 8, THREE_CODES << FITQ2_FQ0P75, false,
	  "_fq0p75_fq1p25" },
	{ DS41F_FITQ2_NARROW_SLICE, 8, THREE_CODES << FITQ2_FQ0P75, false,
	  "_fq0p75_fq1p25" },
	{ DS41F_FITQ2_FULL_SLICE, 8, THREE_CODES << FITQ2_FQ1, false,
	  "_fq1_fq1p5" },
	{ DS41F_FITQ2_WIDE_SLICE, 8, THREE_CODES << FITQ2_FQ1, false,
	  "_fq1_fq1p5" },
	{ DS41F_FITQ2_FULL_SLICE, 8, THREE_CODES << FITQ2_FQ1P25, false,
	  "_fq1p25_fq1p75" },
	{ DS41F_FITQ2_NARROW_SLICE, 8, THREE_CODES << FITQ2_FQ1P25, false,
	  "_fq1p25_fq1p75" },
	{ DS41F_FITQ2_FULL_SLICE, 8, THREE_CODES << FITQ2_FQ1P5, false,
	  "_fq1p5_fq2" },
	{ DS41F_FITQ2_WIDE_SLICE, 8, THREE_CODES << FITQ2_FQ1P5, false,
	  "_fq1p5_fq2" },
	{ DS41F_FITQ2_FULL_SLICE, 8, THREE_CODES << FITQ2_FQ1P75, false,
	  "_fq1p75_fq2p5" },
	{ DS41F_FITQ2_NARROW_SLICE, 8, THREE_CODES << FITQ2_FQ1P75, false,
	  "_fq1p75_fq2p5" },
	{ DS41F_FITQ2_FULL_SLICE, 7, THREE_CODES << FITQ2_FQ1P5, true, NULL },
	{ DS41F_FITQ2_FULL_SLICE, 8, THREE_CODES << FITQ2_FQ0P5, false, NULL },
	/* a layer of one code from fq3p5 to fq4p5: over slices, and over whole matrices fq4p5 */
	{ DS41F_FITQ2_NARROW_SLICE, 8, 1u << FITQ2_FQ3P5, false,
	  "_fq3p5_fq4p5" },
	{ DS41F_FITQ2_WIDE_SLICE, 8, 1u << FITQ2_FQ4, false, "_fq3p5_fq4p5" },
	{ DS41F_FITQ2_NARROW_SLICE, 8, 1u << FITQ2_FQ4P5, false,
	  "_fq3p5_fq4p5" },
	{ DS41F_FITQ2_FULL_SLICE, 8, 1u << FITQ2_FQ4P5, false, "_fq3p5_fq4p5" },
	{ DS41F_FITQ2_NARROW_SLICE, 7, 1u << FITQ2_FQ4P5, false, NULL },
	{ DS41F_FITQ2_NARROW_SLICE, 8, 1u << FITQ2_FQ3, false, NULL },
	{ DS41F_FITQ2_WIDE_SLICE, 8, THREE_CODES << FITQ2_FQ3P5, false,
	  "_fq3p5_fq4p5" },
	{ DS41F_FITQ2_FULL_SLICE, 8, THREE_CODES << FITQ2_FQ3P5, false,
	  "_fq3p5_fq4p5" },
	{ DS41F_FITQ2_FULL_SLICE, 8, 1u << FITQ2_FQ3P5, true, NULL },
	{ DS41F_FITQ2_WIDE_SLICE, 8, THREE_CODES << FITQ2_FQ4, false, NULL },
};

static bool ends_with(const char *text, const char *end)
{
	const size_t most = strlen(text), length = strlen(end);
	return most >= length && strcmp(text + most - length, end) == 0;
}
/* Whether a kernel's name ends as the sample says: with these codes, or with no set's */
static bool is_as_named(const char *name, const char *own)
{
	return own != NULL ? ends_with(name, own) : strstr(name, "_fq") == NULL;
}

/* Whether a card's kernel has one of these ends */
static bool is_one_of(uint32_t card, uint32_t kernel_index,
		      const char *const *ends, size_t end_count)
{
	struct test_host_memory_backend_kernel kernel;
	bool is_one = !test_host_memory_backend_kernel_of(card, kernel_index,
							  &kernel);
	for (size_t end = 0; end < end_count && !is_one; end++)
		is_one = ends_with(kernel.function_name, ends[end]);
	return is_one;
}

/* A step's launches, those that keep a digit a lane and those named as is_as_named says; 0 of a call that is refused */
struct form_count {
	uint32_t launches, by_digit, as_named;
};
static struct form_count
forms_of(const struct call *call,
	 const struct fitq2_moe_description *description, const char *own)
{
	static const char digit_prefix[] = "fitq2_rows_digit_";
	const struct fitq2_moe_geometry geometry = DS41F_FITQ2_MOE_GEOMETRY;
	struct kernel_launch launches[FITQ2_MOE_LAUNCHES];
	struct form_count forms = { 0, 0, 0 };
	if (fitq2_moe_prepare(description, &geometry, ARENA_BYTES,
			      &test_host_memory_backend, cards[call->card],
			      launches, &forms.launches) != STATUS_OK)
		return (struct form_count){ 0, 0, 0 };
	for (uint32_t index = 0; index < forms.launches; index++) {
		struct test_host_memory_backend_kernel kernel;
		if (!test_host_memory_backend_kernel_of(
			    call->card, launches[index].kernel, &kernel))
			continue;
		forms.by_digit += strncmp(kernel.function_name, digit_prefix,
					  strlen(digit_prefix)) == 0 ?
					  1u :
					  0u;
		forms.as_named += is_as_named(kernel.function_name, own) ? 1u :
									   0u;
	}
	return forms;
}

static void check_forms(void)
{
	const struct fitq2_moe_geometry geometry = DS41F_FITQ2_MOE_GEOMETRY;
	for (size_t at = 0; at < sizeof(form_samples) / sizeof(form_samples[0]);
	     at++) {
		const struct form_sample *const sample = &form_samples[at];
		const struct call call = { .inner = sample->inner,
					   .rows = sample->rows,
					   .codes = sample->codes,
					   .tall_rows = DS41F_FITQ2_TALL_ROWS,
					   .kind = CALL_STEP,
					   .is_even = true };
		struct fitq2_moe_description description =
			description_of(&call, &geometry);
		struct form_count forms =
			forms_of(&call, &description, sample->own);
		expect(forms.launches != 0 &&
			       forms.by_digit == (sample->is_by_digit ?
							  forms.launches :
							  0u),
		       &call, "a digit a lane where it was measured faster");
		expect(forms.launches != 0 && forms.as_named == forms.launches,
		       &call,
		       "the kernels of these codes alone where they were measured faster");
		if (sample->own == NULL)
			continue;
		/* one launch a pass: the last one alone writes the rows */
		expect(forms.launches == OWN_LAUNCHES &&
			       fitq2_moe_rows_by_last(&description),
		       &call, "a set's codes in one launch a pass");
		description.down_codes <<= 1u;
		forms = forms_of(&call, &description, NULL);
		expect(forms.launches != 0 && forms.as_named == forms.launches,
		       &call, "a down of other codes: the groups' kernels");
	}
}

/* The layers of the 2.60 and the 3.25 bpw map have three neighbours for a pass, the same for both passes, the first of
 * them fq0p75 to fq3: no step of theirs takes a kernel for layers of one code or of the wide ones */
static void check_map_layers(void)
{
	static const char *const others[] = {
		"_twos_gate_fq3p5_fq4p5", "_twos_short_down_fq3p5_fq4p5",
		"_twos_down_fq3p5_fq4p5", "_twos_gate_wide", "_twos_down_wide"
	};
	static const uint32_t slices[] = { DS41F_FITQ2_NARROW_SLICE,
					   DS41F_FITQ2_WIDE_SLICE,
					   DS41F_FITQ2_FULL_SLICE };
	const struct fitq2_moe_geometry geometry = DS41F_FITQ2_MOE_GEOMETRY;
	for (uint32_t first = FITQ2_FQ0P75; first <= FITQ2_FQ3; first++)
		for (uint32_t slice = 0;
		     slice < sizeof(slices) / sizeof(slices[0]); slice++)
			for (uint32_t rows = 1;
			     rows <= DS41F_FITQ2_MOST_STEP_ROWS; rows++) {
				const struct call call = {
					.inner = slices[slice],
					.rows = rows,
					.codes = THREE_CODES << first,
					.tall_rows = DS41F_FITQ2_TALL_ROWS,
					.kind = CALL_STEP,
					.is_even = true
				};
				const struct fitq2_moe_description description =
					description_of(&call, &geometry);
				struct kernel_launch
					launches[FITQ2_MOE_LAUNCHES];
				uint32_t count = 0, taken = 0;
				const bool is_made =
					fitq2_moe_prepare(
						&description, &geometry,
						ARENA_BYTES,
						&test_host_memory_backend,
						cards[call.card], launches,
						&count) == STATUS_OK;
				for (uint32_t at = 0; is_made && at < count;
				     at++)
					taken +=
						is_one_of(
							call.card,
							launches[at].kernel,
							others,
							sizeof(others) /
								sizeof(others[0])) ?
							1u :
							0u;
				expect(is_made && count != 0 && taken == 0,
				       &call,
				       "a layer of the maps keeps its launches");
			}
}

/* Steps with codes of five bits or more and their launches in order: in one of eight rows two rows of a job share a
 * read, but for the down over a slice */
#define WIDE_STEP_LAUNCHES 4u /* the most of a sample */
struct wide_sample {
	uint32_t inner, rows, codes;
	const char *kernels[WIDE_STEP_LAUNCHES]; /* NULL behind the last */
};
static const struct wide_sample wide_samples[] = {
	{ DS41F_FITQ2_NARROW_SLICE,
	  8,
	  1u << FITQ2_FQ5,
	  { "fitq2_rows_twos_gate_wide", "fitq2_rows_wide_short_down" } },
	{ DS41F_FITQ2_WIDE_SLICE,
	  8,
	  THREE_CODES << FITQ2_FQ4,
	  { "fitq2_rows_gate", "fitq2_rows_twos_gate_wide",
	    "fitq2_rows_short_down", "fitq2_rows_wide_short_down" } },
	{ DS41F_FITQ2_WIDE_SLICE,
	  7,
	  1u << FITQ2_CODES,
	  { "fitq2_rows_wide_gate", "fitq2_rows_wide_short_down" } },
	{ DS41F_FITQ2_FULL_SLICE,
	  8,
	  1u << FITQ2_CODES,
	  { "fitq2_rows_twos_gate_wide", "fitq2_rows_twos_down_wide" } },
	{ DS41F_FITQ2_FULL_SLICE,
	  7,
	  1u << FITQ2_FQ6,
	  { "fitq2_rows_wide_gate", "fitq2_rows_wide_down" } },
};

/* Only complete prompt sets on a tensor slice opt in. Both grids of a split keep their original masks. */
static void check_vector_down(void)
{
	static const struct {
		uint32_t rows, inner, first;
		bool enabled, slices;
		uint32_t expected;
	} samples[] = { { FITQ2_TALL_SLICE_ROWS, DS41F_FITQ2_NARROW_SLICE,
			  FITQ2_FQ2, true, true, 1 },
			{ SHORT_SLICE_ROWS - 1u, DS41F_FITQ2_NARROW_SLICE,
			  FITQ2_FQ2, true, true, 0 },
			{ SHORT_SLICE_ROWS + 1u, DS41F_FITQ2_NARROW_SLICE,
			  FITQ2_FQ2, true, true, 0 },
			{ FITQ2_CHUNK_FEW_ROWS - 1u, DS41F_FITQ2_WIDE_SLICE,
			  FITQ2_FQ2P5, true, true, 0 },
			{ FITQ2_CHUNK_FEW_ROWS + 1u, DS41F_FITQ2_WIDE_SLICE,
			  FITQ2_FQ2P5, true, true, 0 },
			{ MID_SLICE_ROWS - 1u, DS41F_FITQ2_NARROW_SLICE,
			  FITQ2_FQ2, true, true, 0 },
			{ MID_SLICE_ROWS + 1u, DS41F_FITQ2_WIDE_SLICE,
			  FITQ2_FQ2P5, true, true, 0 },
			{ SHORT_SLICE_ROWS, DS41F_FITQ2_NARROW_SLICE, FITQ2_FQ2,
			  true, true, 1 },
			{ FITQ2_CHUNK_FEW_ROWS, DS41F_FITQ2_WIDE_SLICE,
			  FITQ2_FQ2P5, true, true, 1 },
			{ SHORT_SLICE_ROWS, DS41F_FITQ2_NARROW_SLICE, FITQ2_FQ2,
			  false, true, 0 },
			{ FITQ2_CHUNK_FEW_ROWS, DS41F_FITQ2_WIDE_SLICE,
			  FITQ2_FQ3, true, true, 0 },
			{ MID_SLICE_ROWS, DS41F_FITQ2_NARROW_SLICE, FITQ2_FQ2,
			  true, true, 1 },
			{ MID_SLICE_ROWS, DS41F_FITQ2_WIDE_SLICE, FITQ2_FQ2P5,
			  true, true, 1 },
			{ MID_SLICE_ROWS, DS41F_FITQ2_WIDE_SLICE, FITQ2_FQ2P5,
			  false, true, 0 },
			{ MID_SLICE_ROWS, DS41F_FITQ2_NARROW_SLICE, FITQ2_FQ2,
			  true, false, 0 },
			{ HALF_CHUNK_ROWS, DS41F_FITQ2_WIDE_SLICE, FITQ2_FQ2P5,
			  true, true, SPLIT_DOWN_GRIDS },
			{ HALF_CHUNK_ROWS, DS41F_FITQ2_WIDE_SLICE, FITQ2_FQ2P5,
			  false, true, 0 },
			{ HALF_CHUNK_ROWS, DS41F_FITQ2_NARROW_SLICE, FITQ2_FQ2,
			  true, false, 0 },
			{ FITQ2_SLICE_ROWS, DS41F_FITQ2_WIDE_SLICE, FITQ2_FQ2,
			  true, true, 0 },
			{ FITQ2_TALL_SLICE_ROWS, DS41F_FITQ2_FULL_SLICE,
			  FITQ2_FQ2, true, true, 0 },
			{ HALF_CHUNK_ROWS, DS41F_FITQ2_WIDE_SLICE, FITQ2_FQ3,
			  true, true, 0 } };
	const struct fitq2_moe_geometry geometry = DS41F_FITQ2_MOE_GEOMETRY;
	for (size_t i = 0; i < sizeof(samples) / sizeof(samples[0]); i++) {
		const struct call call = { .card = CMP_CARD,
					   .inner = samples[i].inner,
					   .rows = samples[i].rows,
					   .codes = FITQ2_THREE_CODES(
						   samples[i].first),
					   .tall_rows = DS41F_FITQ2_TALL_ROWS,
					   .kind = CALL_CHUNK,
					   .is_even = true };
		struct fitq2_moe_description description =
			description_of(&call, &geometry);
		description.short_tiles = true;
		description.slice_kernels = samples[i].slices;
		description.vector_down = samples[i].enabled;
		struct kernel_launch launches[FITQ2_MOE_LAUNCHES];
		uint32_t count = 0, found = 0;
		bool ok = fitq2_moe_prepare(&description, &geometry,
					    ARENA_BYTES,
					    &test_host_memory_backend,
					    cards[call.card], launches,
					    &count) == STATUS_OK;
		if (ok)
			check_passes(&call, &description, launches, count);
		for (uint32_t j = 0; ok && j < count; j++) {
			struct test_host_memory_backend_kernel kernel;
			ok = test_host_memory_backend_kernel_of(
				call.card, launches[j].kernel, &kernel);
			if (ok && strstr(kernel.function_name,
					 "down_held_vector_") != NULL) {
				const uint32_t groups =
					strstr(kernel.function_name,
					       "_vector_tall_") != NULL ?
						FITQ2_TALL_RUN :
						FITQ2_CHUNK_GROUPS;
				const struct fitq2_chunk_shared shared =
					fitq2_chunk_held_shared_of(
						groups, call.inner / FITQ2_BLOCK);
				expect(launches[j].dynamic_shared_byte_count ==
					       shared.byte_count,
				       &call, "held vector shared memory");
				found++;
			}
		}
		expect(ok && found == samples[i].expected, &call,
		       "vector stores only on selected down grids");
	}
}

static void check_wide_steps(void)
{
	const struct fitq2_moe_geometry geometry = DS41F_FITQ2_MOE_GEOMETRY;
	for (size_t at = 0; at < sizeof(wide_samples) / sizeof(wide_samples[0]);
	     at++) {
		const struct wide_sample *const sample = &wide_samples[at];
		const struct call call = { .inner = sample->inner,
					   .rows = sample->rows,
					   .codes = sample->codes,
					   .tall_rows = DS41F_FITQ2_TALL_ROWS,
					   .kind = CALL_STEP,
					   .is_even = true };
		const struct fitq2_moe_description description =
			description_of(&call, &geometry);
		struct kernel_launch launches[FITQ2_MOE_LAUNCHES];
		uint32_t count = 0, expected = 0, as_named = 0;
		const bool is_made =
			fitq2_moe_prepare(&description, &geometry, ARENA_BYTES,
					  &test_host_memory_backend,
					  cards[call.card], launches,
					  &count) == STATUS_OK;
		while (expected < WIDE_STEP_LAUNCHES &&
		       sample->kernels[expected] != NULL)
			expected++;
		for (uint32_t index = 0;
		     is_made && index < count && index < expected; index++) {
			struct test_host_memory_backend_kernel kernel;
			as_named +=
				test_host_memory_backend_kernel_of(
					call.card, launches[index].kernel,
					&kernel) &&
						strcmp(kernel.function_name,
						       sample->kernels[index]) ==
							0 ?
					1u :
					0u;
		}
		expect(is_made && count == expected && as_named == expected,
		       &call, "a wide code's matrix read once for two rows");
	}
}

/* A step's calls and whether they are by jobs, a matrix read once for all its rows: the four launches of that form */
#define JOB_LAUNCHES 4u
struct job_sample {
	uint32_t card, inner, rows, codes, launches;
};
static const struct job_sample job_samples[] = {
	{ PRO_CARD, DS41F_FITQ2_FULL_SLICE, 8, THREE_CODES << FITQ2_FQ3,
	  JOB_LAUNCHES },
	{ PRO_CARD, DS41F_FITQ2_FULL_SLICE, 7, THREE_CODES << FITQ2_FQ3, 0 },
	{ PRO_CARD, DS41F_FITQ2_FULL_SLICE, 8, THREE_CODES << FITQ2_FQ2P5, 0 },
	{ PRO_CARD, DS41F_FITQ2_FULL_SLICE, 8, 1u << FITQ2_FQ3, 0 },
	{ PRO_CARD, DS41F_FITQ2_WIDE_SLICE, 8, THREE_CODES << FITQ2_FQ3, 0 },
	{ CMP_CARD, DS41F_FITQ2_FULL_SLICE, 8, THREE_CODES << FITQ2_FQ3, 0 },
};

static void check_jobs(void)
{
	static const char *const names[] = { "fitq2_pro_job_operands",
					     "fitq2_pro_gate_up_fq3_fq4_step",
					     "fitq2_pro_down_fq3_fq4_step",
					     "fitq2_pro_job_sum" };
	const struct fitq2_moe_geometry geometry = DS41F_FITQ2_MOE_GEOMETRY;
	for (size_t at = 0; at < sizeof(job_samples) / sizeof(job_samples[0]);
	     at++) {
		const struct job_sample *const sample = &job_samples[at];
		const struct call call = { .card = sample->card,
					   .inner = sample->inner,
					   .rows = sample->rows,
					   .codes = sample->codes,
					   .tall_rows = DS41F_FITQ2_TALL_ROWS,
					   .kind = CALL_STEP,
					   .is_even = true };
		const struct fitq2_moe_description description =
			description_of(&call, &geometry);
		struct kernel_launch launches[FITQ2_MOE_LAUNCHES];
		uint32_t count = 0, by_jobs = 0;
		const bool is_made =
			fitq2_moe_prepare(&description, &geometry, ARENA_BYTES,
					  &test_host_memory_backend,
					  cards[call.card], launches,
					  &count) == STATUS_OK;
		for (uint32_t index = 0; is_made && index < count; index++) {
			struct test_host_memory_backend_kernel kernel;
			by_jobs +=
				index < JOB_LAUNCHES &&
						test_host_memory_backend_kernel_of(
							call.card,
							launches[index].kernel,
							&kernel) &&
						strcmp(kernel.function_name,
						       names[index]) == 0 ?
					1u :
					0u;
		}
		expect(is_made && by_jobs == sample->launches &&
			       (by_jobs == 0 || by_jobs == count),
		       &call,
		       "a matrix once for a step's rows where that was measured faster");
	}
}

static void check_calls(uint32_t card, uint32_t inner, uint32_t rows,
			uint32_t codes, bool is_even)
{
	static const uint32_t tall_rows[] = { DS41F_FITQ2_TALL_ROWS, 1u };
	for (uint32_t kind = 0; kind < CALL_KINDS; kind++)
		for (uint32_t form = 0;
		     form < 1u + sizeof(tall_rows) / sizeof(tall_rows[0]);
		     form++) {
			const bool is_plain =
				form ==
				sizeof(tall_rows) / sizeof(tall_rows[0]);
			const struct call call = {
				.card = card,
				.inner = inner,
				.rows = rows,
				.codes = codes,
				.tall_rows = tall_rows[is_plain ? 0 : form],
				.kind = (enum call_kind)kind,
				.is_plain = is_plain,
				.is_even = is_even
			};
			if (rows <= kind_rows[kind].most)
				check_call(&call);
		}
}

/* Every two-column read of gate, up or down has two writers' words, including a partial job's padding.
 * Enumerate the writes in row order and the reads in product order, up to a whole run. */
static void check_quantum_rows(uint32_t inputs)
{
	enum { MOST_ROWS = FITQ2_PRO_GROUPS * FITQ2_GROUP_ROWS, COLUMNS = 2 };
	const uint32_t blocks = inputs / FITQ2_BLOCK;
	for (uint32_t count = 1u; count <= MOST_ROWS; count++) {
		uint32_t writes[MOST_ROWS * (DS41F_HIDDEN / FITQ2_BLOCK)] = {
			0
		};
		const uint32_t rows = fitq2_chunk_quantum_rows(count);
		bool covered = rows <= MOST_ROWS && rows >= count &&
			       rows - count < FITQ2_GROUP_ROWS;
		for (uint32_t row = 0; covered && row < rows; row++)
			for (uint32_t block = 0; block < blocks; block++) {
				const uint32_t index =
					fitq2_chunk_quantum_index(row, block,
								  blocks);
				if (index >= rows * blocks) {
					covered = false;
					break;
				}
				writes[index]++;
			}
		for (uint32_t first = 0; first < count;
		     first += FITQ2_GROUP_ROWS)
			for (uint32_t block = 0; block < blocks; block++)
				for (uint32_t column = 0;
				     column < FITQ2_GROUP_ROWS;
				     column += COLUMNS) {
					const uint32_t index =
						first * blocks +
						block * FITQ2_GROUP_ROWS +
						column;
					covered = covered &&
						  writes[index] == 1u &&
						  writes[index + 1u] == 1u;
				}
		expect(covered,
		       &(struct call){ .card = PRO_CARD,
				       .inner = inputs,
				       .rows = count },
		       "both columns of every pair have exactly one factor");
	}
}

int main(void)
{
	static const uint32_t slices[] = { DS41F_FITQ2_NARROW_SLICE,
					   DS41F_FITQ2_WIDE_SLICE,
					   DS41F_FITQ2_FULL_SLICE };
	bool is_open = true;
	check_quantum_rows(DS41F_HIDDEN);
	check_quantum_rows(DS41F_FITQ2_FULL_SLICE);
	test_host_memory_backend_reset(CARDS, CARD_BYTES);
	for (uint32_t card = 0; card < CARDS; card++) {
		test_host_memory_backend_set_arithmetic_class(card,
							      classes[card]);
		is_open = test_host_memory_backend.card_open(card, CARD_BYTES,
							     &cards[card]) ==
				  STATUS_OK &&
			  is_open;
	}
	for (uint32_t card = 0; is_open && card < CARDS; card++)
		for (uint32_t slice = 0;
		     slice < sizeof(slices) / sizeof(slices[0]); slice++) {
			for (uint32_t set = 0; set < CODES + SETS; set++)
				check_every_row(
					card, slices[slice],
					set < CODES ?
						1u << set :
						code_sets[set - CODES].codes);
			for (uint32_t at = 0;
			     at < sizeof(call_rows) / sizeof(call_rows[0]);
			     at++)
				for (uint32_t set = 0; set < CODES + SETS;
				     set++) {
					const uint32_t codes =
						set < CODES ?
							1u << set :
							code_sets[set - CODES]
								.codes;
					check_calls(card, slices[slice],
						    call_rows[at].rows, codes,
						    false);
					check_calls(card, slices[slice],
						    call_rows[at].rows, codes,
						    true);
				}
		}
	if (is_open) {
		check_forms();
		check_map_layers();
		check_vector_down();
		check_wide_steps();
		check_jobs();
		check_planted();
	}
	for (uint32_t card = 0; card < CARDS; card++)
		if (cards[card] != NULL)
			test_host_memory_backend.card_close(cards[card], 0);
	(void)printf("ds41f_fitq2_launches_test: %" PRIu32 " calls, %" PRIu32
		     " launches, %" PRIu32 " failures\n",
		     calls_made, launches_seen, failures);
	return is_open && failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
