/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_dense_card_test.c: the launches of a dense FITQ 2.0 matrix (fitq2_dense.h) on one card against the host's
 * reference (fitq2_dense_reference.h), bit for bit: the operand launch's codes, quanta, corrections and units, then the
 * output rows.
 *   - Every code of the format's fifteen and plain8 on one shape, seven rows and whole runs of 32 and of 64, with a
 *     unit a row and with a norm's floor.
 *   - The shapes and codes of a real map's attention, shared experts, n-gram projection and head, whole and as a tensor
 *     split cuts them: wo_a in eight and in two segments, the head without an output rotation and with FP32 outputs.
 *     Every one of a layer's in a step, in a tail of a prompt and in its whole chunk: 2,048 rows of a card's own, a
 *     tensor split's 1,024 and its halves of 512. Whole runs again at 512 rows for every code, and up to 4,096.
 *   - The rows of fitq2_dense_reference.h, whose sums fit in 32 bits or do not: both must be seen.
 *   - The call's own plan, then the plain products and every other plan that fits: runs of 8 to 64 rows, whole and in
 *     parts of 3 to 20 blocks.
 *   - A code from fq5 to fq6 at 1,024 rows and more: once more with room for its cells behind the operands, a chunk and
 *     its halves, on a CMP by the launches that lay them and read them.
 *   - A tensor split's halves: two calls over the rows of one chunk, each with its rows of every range, behind each
 *     other in one run: together the chunk's output.
 *   - Gate and up in one launch: every code it takes, 1 to 8 rows, in parts and whole, twice over without a word from
 *     the host: its counters are zero again.
 *   - The output is cleared before every plan and every repeat.
 *   - Input signs behind the matrix, and in a range of their own.
 *   - Planted: a bit of the stored tiles, of a row scale, of an output sign and of an input sign changed on the card
 *     each change the output.
 *   - No launch writes the matrix, its rows or beyond its ranges.
 * It runs on every class of card and needs one free (gpu_run).
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/backend/backend_seam.h"
#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "engine/library/fitq2/fitq2_dense.h"
#include "engine/library/fitq2/fitq2_dense_reference.h"
#include "engine/library/fitq2/fitq2_math.h"
#include "engine/library/fitq2/fitq2_moe.h"

#define WORK_CAPACITY (1024ull << 20)
#define WEIGHTS_CAPACITY (192ull << 20)
#define TAIL_BYTES 64u /* random, behind each matrix */
#define PLAIN8 FITQ2_CODES
#define MOST_GROUPS 8u
#define NAME_BYTES 64u
#define ROW_LENGTHS 2u
#define LEAST_PART 3u /* blocks */
#define TALL_RUN 32u /* rows of the tallest run in parts */
#define PARTED_ROWS 256u /* more have no room for the smallest parts' sums */
#define HALVES 2u
#define COUNTER_ROOM 4096u
#define CODES (FITQ2_CODES + 1u)
#define FIRST_STREAM 4100u
#define STREAMS_A_CASE 16u
#define VALUES_SALT 0x101u
#define TAIL_SALT 0x404u
#define NORM_WEIGHT 2.0f /* every weight of the norm, above the rows' rms */
#define BFLOAT16_SHIFT 16u
#define SWEEP_INPUTS 1280u
#define SWEEP_OUTPUTS 640u
#define SWEEP_ROWS 7u
#define SWEEP_RUNS 64u /* two runs of 32, one of 64 */
#define FLOORS 2u
#define SWEEPS 4u /* a code's */
#define SWEEP_WINDOWS 512u /* rows of a chunk's least whole runs */
#define CELL_ROWS 1024u /* the least with a matrix's cells */
/* a byte that matters whatever its neighbours hold: a tile's last, a scale's exponent, a sign's */
#define PLANTED_BIT 0x10u
#define SCALE_BIT 0x80u
#define SIGN_BIT 0x80u
#define SCALE_BYTE_BEHIND 2u /* from the scales' end: bits 16 to 23 */

struct dense_case {
	const char *name;
	uint32_t code, inputs, outputs, segments, rows, flags;
	bool has_floor, has_own_signs, is_planted, is_halved;
};
static const struct dense_case cases[] = {
	{ "wq_a", PLAIN8, 5120, 1280, 1, 8, 0, true, false, true, false },
	{ "wkv", PLAIN8, 5120, 512, 1, 2048, 0, true, false, false, false },
	{ "wq_b", FITQ2_FQ6, 1280, 32768, 1, 1, 0, false, false, true, false },
	{ "wq_b", FITQ2_FQ5P5, 1280, 32768, 1, 5, 0, false, false, false,
	  false },
	{ "wq_b, a card's heads", FITQ2_FQ5, 1280, 8192, 1, 64, 0, false, false,
	  true, false },
	{ "indexer wq_b", PLAIN8, 1280, 4096, 1, 9, 0, false, false, false,
	  false },
	{ "wo_a", PLAIN8, 4096, 8192, 8, 3, 0, false, false, true, false },
	{ "wo_a", FITQ2_FQ6, 4096, 8192, 8, 1, 0, false, false, false, false },
	{ "wo_a, a card's groups", FITQ2_FQ6, 4096, 2048, 2, 17, 0, false,
	  false, true, false },
	{ "wo_b", FITQ2_FQ6, 8192, 5120, 1, 2, 0, false, false, false, false },
	{ "wo_b", FITQ2_FQ5P5, 8192, 5120, 1, 4, 0, false, false, true, false },
	{ "wo_b, a card's inputs", FITQ2_FQ5, 2048, 5120, 1, 33, 0, false,
	  false, false, false },
	{ "shared w1", FITQ2_FQ4, 5120, 2304, 1, 12, 0, true, true, true,
	  false },
	{ "shared w1, a card's outputs", FITQ2_FQ4, 5120, 640, 1, 200, 0, true,
	  true, false, false },
	{ "shared w2", FITQ2_FQ4, 2304, 5120, 1, 8, 0, false, false, false,
	  false },
	{ "shared w2, a card's inputs", FITQ2_FQ4P5, 512, 5120, 1, 100, 0,
	  false, false, false, false },
	{ "n-gram wkv", PLAIN8, 6144, 25600, 1, 2, 0, false, false, false,
	  false },
	{ "the head", PLAIN8, 5120, 12800, 1, 6,
	  FITQ2_DENSE_FLOAT32 | FITQ2_DENSE_UNROTATED, false, false, true,
	  false },
	{ "FP32 outputs", FITQ2_FQ4, 1280, 1280, 1, 3, FITQ2_DENSE_FLOAT32,
	  false, true, true, false },
	/* a card's own chunk */
	{ "wq_a", PLAIN8, 5120, 1280, 1, 2048, 0, false, false, true, false },
	{ "wq_b", FITQ2_FQ6, 1280, 32768, 1, 2048, 0, false, false, false,
	  false },
	{ "wq_b", FITQ2_FQ5P5, 1280, 32768, 1, 600, 0, false, false, false,
	  false },
	{ "indexer wq_b", PLAIN8, 1280, 4096, 1, 2048, 0, false, false, false,
	  false },
	{ "wo_a", PLAIN8, 4096, 8192, 8, 2048, 0, false, false, true, false },
	{ "wo_b", FITQ2_FQ6, 8192, 5120, 1, 2048, 0, false, false, true,
	  false },
	{ "wo_b", FITQ2_FQ5, 8192, 5120, 1, 1111, 0, false, false, false,
	  false },
	{ "shared w1", FITQ2_FQ4, 5120, 2304, 1, 2048, 0, true, true, true,
	  false },
	{ "shared w2", FITQ2_FQ4, 2304, 5120, 1, 2048, 0, false, false, false,
	  false },
	/* a tensor split's, and its halves */
	{ "wq_b, a card's heads", FITQ2_FQ6, 1280, 8192, 1, 1024, 0, false,
	  false, true, true },
	{ "wo_a, a card's groups", PLAIN8, 4096, 2048, 2, 1024, 0, false, false,
	  true, true },
	{ "wo_b, a card's inputs", FITQ2_FQ6, 2048, 5120, 1, 1024, 0, false,
	  false, true, true },
	{ "shared w1, a card's outputs", FITQ2_FQ4, 5120, 640, 1, 1024, 0, true,
	  true, true, true },
	{ "shared w1, a card's outputs", FITQ2_FQ4, 5120, 512, 1, 1000, 0, true,
	  true, false, true },
	{ "shared w2, a card's inputs", FITQ2_FQ4, 640, 5120, 1, 1024, 0, false,
	  false, false, true },
	{ "shared w2, a card's inputs", FITQ2_FQ4, 512, 5120, 1, 1024, 0, false,
	  false, false, true }
};

/* Behind every other case, whose streams stay: chunks of whole windows, and one row more */
static const struct dense_case window_cases[] = {
	{ "wo_a, a card's groups", FITQ2_FQ6, 4096, 256, 2, 1024, 0, false,
	  false, true, false },
	{ "wo_a", FITQ2_FQ5P5, 4096, 1024, 8, 1024, 0, false, false, false,
	  false },
	{ "wo_a", PLAIN8, 4096, 1024, 8, 512, 0, false, true, false, false },
	{ "wo_b", FITQ2_FQ5, 8192, 256, 1, 1024, 0, false, false, true, false },
	{ "wo_b", FITQ2_FQ6, 8192, 256, 1, 4096, 0, false, true, false, false },
	{ "wo_b, a card's inputs", FITQ2_FQ5P5, 2048, 640, 1, 2048, 0, false,
	  false, false, true },
	{ "wq_b", FITQ2_FQ5, 1280, 1024, 1, 1536, 0, false, false, false,
	  false },
	{ "wq_b, a card's heads", FITQ2_FQ6, 1280, 1024, 1, 2048, 0, false,
	  false, true, true },
	{ "FP32 outputs, no rotation", PLAIN8, 1024, 256, 2, 4096,
	  FITQ2_DENSE_FLOAT32 | FITQ2_DENSE_UNROTATED, false, false, false,
	  false },
	{ "shared w1", FITQ2_FQ4, 5120, 640, 1, 4096, 0, true, true, true,
	  true },
	{ "a row more", FITQ2_FQ6, 5120, 256, 1, 1025, 0, false, false, false,
	  false }
};

struct call_ranges {
	struct linear_range matrix, input_signs, values, workspace, output;
};

/* The matrix on the card, without the output signs where it has none, and its input signs behind it or alone */
static bool matrix_put(struct test_linear_card *card,
		       const struct dense_case *test, uint64_t stream,
		       const struct test_fitq2_matrix *matrix,
		       struct call_ranges *ranges)
{
	const uint64_t bytes = fitq2_dense_matrix_byte_count(test->code,
							     test->inputs,
							     test->outputs,
							     test->flags),
		       with_signs = fitq2_dense_matrix_byte_count(
			       test->code, test->inputs, test->outputs,
			       test->flags & FITQ2_DENSE_FLOAT32),
		       sign_bytes = test->inputs * sizeof(uint16_t);
	unsigned char *const whole = malloc(test_fitq2_card_bytes(matrix));
	const struct linear_range stored =
		test_linear_card_weights(card, bytes + sign_bytes + TAIL_BYTES);
	unsigned char *const image = test_linear_card_writable(card, stored);
	if (whole == NULL || image == NULL ||
	    !test_linear_expect(with_signs + sign_bytes ==
					test_fitq2_card_bytes(matrix),
				"a matrix has the pack's bytes")) {
		free(whole);
		return false;
	}
	test_fitq2_matrix_to_card(matrix, whole);
	memcpy(image, whole, bytes);
	memcpy(image + bytes, whole + with_signs, sign_bytes);
	for (uint64_t at = bytes + sign_bytes; at < stored.byte_count; at++)
		image[at] =
			(unsigned char)test_linear_hash(stream ^ TAIL_SALT, at);
	free(whole);
	ranges->matrix = stored;
	ranges->input_signs =
		(struct linear_range){ stored.byte_offset + bytes, sign_bytes };
	if (!test->has_own_signs)
		return true;
	/* a range of their own; those behind the matrix are then not read */
	ranges->input_signs = test_linear_card_weights(card, sign_bytes);
	unsigned char *const signs =
		test_linear_card_writable(card, ranges->input_signs);
	if (signs == NULL)
		return false;
	memcpy(signs, matrix->input_signs, sign_bytes);
	memset(image + bytes, 0, sign_bytes);
	return true;
}

/* One bit of the card's matrix changed: the output must change */
static bool planted_change_shows(struct test_linear_card *card,
				 struct linear_range stored, uint64_t at,
				 unsigned char bit, const char *what,
				 const struct kernel_launch *launches,
				 uint32_t launch_count,
				 struct linear_range output,
				 const void *expected)
{
	unsigned char *const image = test_linear_card_writable(card, stored);
	unsigned char *const actual = malloc(output.byte_count);
	if (image == NULL || actual == NULL) {
		free(actual);
		return false;
	}
	image[at] ^= bit;
	const bool passed =
		test_linear_card_upload(card, stored, at, 1) &&
		test_linear_card_run(card, launches, launch_count) &&
		test_linear_card_fetch(card) &&
		test_linear_card_get(card, output, 0, actual,
				     output.byte_count) &&
		test_linear_expect(
			memcmp(actual, expected, output.byte_count) != 0, what);
	free(actual);
	image[at] ^= bit;
	return test_linear_card_upload(card, stored, at, 1) && passed;
}
static bool planted_changes_show(struct test_linear_card *card,
				 const struct dense_case *test,
				 const struct call_ranges *ranges,
				 const struct kernel_launch *launches,
				 uint32_t launch_count, const void *expected)
{
	const uint64_t bytes = fitq2_dense_matrix_byte_count(test->code,
							     test->inputs,
							     test->outputs,
							     test->flags),
		       output_signs = (test->flags & FITQ2_DENSE_UNROTATED) !=
						      0 ?
					      0u :
					      test->outputs * sizeof(uint16_t),
		       scales_end = bytes - output_signs,
		       tiles_end = scales_end - test->outputs * sizeof(float);
	return planted_change_shows(card, ranges->matrix, tiles_end - 1u,
				    PLANTED_BIT,
				    "a planted bit of the tiles shows",
				    launches, launch_count, ranges->output,
				    expected) &&
	       planted_change_shows(card, ranges->matrix,
				    scales_end - SCALE_BYTE_BEHIND, SCALE_BIT,
				    "a planted bit of a row scale shows",
				    launches, launch_count, ranges->output,
				    expected) &&
	       (output_signs == 0 ||
		planted_change_shows(card, ranges->matrix, bytes - 1u, SIGN_BIT,
				     "a planted output sign shows", launches,
				     launch_count, ranges->output, expected)) &&
	       planted_change_shows(card, ranges->input_signs,
				    ranges->input_signs.byte_count - 1u,
				    SIGN_BIT, "a planted input sign shows",
				    launches, launch_count, ranges->output,
				    expected);
}

/* The output rows as the call's flags have them, from the reference's FP32 */
static void *rows_expected(const struct dense_case *test, const float *outputs)
{
	const size_t values = (size_t)test->rows * test->outputs;
	const bool is_float32 = (test->flags & FITQ2_DENSE_FLOAT32) != 0;
	if (outputs == NULL)
		return NULL;
	void *const rows = malloc(
		values * (is_float32 ? sizeof(float) : sizeof(uint16_t)));
	if (rows == NULL)
		return NULL;
	if (is_float32)
		memcpy(rows, outputs, values * sizeof(float));
	else
		for (size_t at = 0; at < values; at++)
			((uint16_t *)rows)[at] = test_linear_bfloat16_nearest(
				(double)outputs[at]);
	return rows;
}

/* The operand launch's parts against the reference's */
static bool operands_agree(struct test_linear_card *card,
			   const struct dense_case *test,
			   const struct test_fitq2_dense_result *expected,
			   struct linear_range workspace)
{
	const uint64_t rows = (uint64_t)test->rows * test->segments,
		       blocks = test->inputs / FITQ2_DENSE_BLOCK;
	const struct {
		uint32_t part;
		const void *bytes;
		uint64_t byte_count;
		const char *what;
	} parts[] = { { FITQ2_DENSE_CODES, expected->codes, rows * test->inputs,
			"the codes" },
		      { FITQ2_DENSE_UNITS, expected->units,
			rows * sizeof(float), "the units" },
		      { FITQ2_DENSE_SHORT, expected->is_short,
			rows * sizeof(uint32_t), "which rows are short" },
		      { FITQ2_DENSE_QUANTA, expected->quanta,
			rows * blocks * sizeof(int32_t), "the quanta" },
		      { FITQ2_DENSE_CORRECTIONS, expected->corrections,
			rows * sizeof(int64_t), "the corrections" } };
	for (uint32_t part = 0; part < sizeof(parts) / sizeof(parts[0]); part++)
		if (!test_linear_card_expect_bytes(
			    card, workspace,
			    fitq2_dense_part_offset(parts[part].part, rows,
						    test->inputs),
			    parts[part].bytes, parts[part].byte_count,
			    parts[part].what))
			return false;
	return true;
}

struct part_size {
	uint32_t blocks;
};
static const struct part_size part_sizes[] = { { LEAST_PART },
					       { 4u },
					       { 8u },
					       { 10u },
					       { 20u },
					       { 0u } /* the row */ };
/* The rows of a kind seen in the run: short ones and others */
static uint32_t rows_seen[ROW_LENGTHS];

/* The output as the image has it, zero: no run may pass on what the one before it left there */
static bool output_cleared(struct test_linear_card *card,
			   struct linear_range output)
{
	return test_linear_card_upload(card, output, 0, output.byte_count);
}

/* The chunk's output by two calls of half its rows, each with its half of every range */
static bool halves_agree(struct test_linear_card *card,
			 const struct fitq2_dense_description *description,
			 const void *expected)
{
	struct kernel_launch launches[HALVES * FITQ2_DENSE_LAUNCHES];
	uint32_t launch_count = 0;
	for (uint32_t half = 0; half < HALVES; half++) {
		struct fitq2_dense_description own = *description;
		struct linear_range *const ranges[] = { &own.values,
							&own.workspace,
							&own.output };
		own.row_count /= HALVES;
		for (uint32_t at = 0; at < sizeof(ranges) / sizeof(ranges[0]);
		     at++) {
			ranges[at]->byte_count /= HALVES;
			ranges[at]->byte_offset +=
				half * ranges[at]->byte_count;
		}
		uint32_t count = 0;
		if (!test_linear_expect_status(
			    fitq2_dense_prepare(&own, card->arena_byte_count,
						&backend_cuda_value, card->card,
						&launches[launch_count],
						&count),
			    STATUS_OK, "a half prepares"))
			return false;
		launch_count += count;
	}
	return output_cleared(card, description->output) &&
	       test_linear_card_run(card, launches, launch_count) &&
	       test_linear_card_fetch(card) &&
	       test_linear_card_expect_bytes(card, description->output, 0,
					     expected,
					     description->output.byte_count,
					     "the output by two halves");
}

/* The output by one plan, bit for bit */
static bool plan_agrees(struct test_linear_card *card,
			const struct fitq2_dense_description *description,
			struct fitq2_dense_plan plan, const void *expected,
			const char *room)
{
	char what[NAME_BYTES];
	struct kernel_launch launches[FITQ2_DENSE_LAUNCHES];
	uint32_t launch_count = 0;
	(void)snprintf(what, sizeof(what),
		       "the output, %u groups, parts of %u%s", plan.groups,
		       plan.part_blocks, room);
	return test_linear_expect_status(
		       fitq2_dense_prepare_as(description, plan,
					      card->arena_byte_count,
					      &backend_cuda_value, card->card,
					      launches, &launch_count),
		       STATUS_OK, what) &&
	       output_cleared(card, description->output) &&
	       test_linear_card_run(card, launches, launch_count) &&
	       test_linear_card_fetch(card) &&
	       test_linear_card_expect_bytes(card, description->output, 0,
					     expected,
					     description->output.byte_count,
					     what);
}

/* The output by every plan that fits */
static bool plans_agree(struct test_linear_card *card,
			const struct fitq2_dense_description *description,
			const void *expected, uint32_t *plan_count)
{
	const uint32_t blocks = description->inputs / FITQ2_DENSE_BLOCK,
		       size_count = sizeof(part_sizes) / sizeof(part_sizes[0]);
	*plan_count = 0;
	for (uint32_t groups = 0; groups <= MOST_GROUPS;
	     groups = groups == 0 ? 1u : FITQ2_TWICE * groups)
		for (uint32_t size = 0; size < size_count; size++) {
			const bool is_whole = part_sizes[size].blocks == 0;
			const struct fitq2_dense_plan plan = {
				groups,
				is_whole ? blocks : part_sizes[size].blocks
			};
			if (!fitq2_dense_plan_fits(description, plan) ||
			    (!is_whole &&
			     (groups == 0 || plan.part_blocks == blocks)))
				continue;
			if (!plan_agrees(card, description, plan, expected, ""))
				return false;
			++*plan_count;
		}
	return true;
}

/* Whether a call's codes have cells, and the bytes a case then has behind its workspace: each half its own */
static uint64_t cell_room(const struct dense_case *test)
{
	return test->code >= FITQ2_FQ5 && test->code <= FITQ2_FQ6 &&
			       test->rows >= CELL_ROWS ?
		       (uint64_t)HALVES * test->inputs * test->outputs :
		       0u;
}

/* The tallest whole runs with that room, and the halves */
static bool cells_agree(struct test_linear_card *card,
			const struct dense_case *test,
			const struct fitq2_dense_description *description,
			struct linear_range workspace, const void *expected)
{
	struct fitq2_dense_description roomy = *description;
	const struct fitq2_dense_plan whole = {
		MOST_GROUPS, test->inputs / FITQ2_DENSE_BLOCK
	};
	roomy.workspace = workspace;
	return cell_room(test) == 0 ||
	       (plan_agrees(card, &roomy, whole, expected, ", cells") &&
		(!test->is_halved || halves_agree(card, &roomy, expected)));
}

/* The workspace of a case: with room for the sums of the smallest parts, or for each half's operands */
static uint64_t workspace_room(const struct dense_case *test)
{
	const uint64_t parts = test->inputs / FITQ2_DENSE_BLOCK / LEAST_PART +
			       1u,
		       sums = test->rows > PARTED_ROWS ?
				      0u :
				      COUNTER_ROOM + (uint64_t)(test->rows +
								TALL_RUN) *
							     test->outputs *
							     parts *
							     sizeof(int64_t),
		       whole = sums + fitq2_dense_workspace_byte_count(
					      test->rows, test->segments,
					      test->inputs),
		       half = fitq2_dense_workspace_byte_count(
			       (test->rows + 1u) / HALVES, test->segments,
			       test->inputs);
	return whole > HALVES * half ? whole : HALVES * half;
}

static void case_run(struct test_linear_card *card,
		     const struct dense_case *test, uint64_t stream)
{
	test_linear_context("%s, code %u, %u x %u, %u rows%s", test->name,
			    test->code, test->outputs, test->inputs, test->rows,
			    test->has_floor ? ", a norm's floor" : "");
	test_linear_card_clear(card);
	const uint32_t width = test->inputs * test->segments;
	const uint64_t value_bytes =
			       (uint64_t)test->rows * width * sizeof(uint16_t),
		       output_bytes =
			       (uint64_t)test->rows * test->outputs *
			       ((test->flags & FITQ2_DENSE_FLOAT32) != 0 ?
					sizeof(float) :
					sizeof(uint16_t));
	struct test_fitq2_matrix matrix = { 0 };
	struct test_fitq2_dense_result result = { 0 };
	struct call_ranges ranges = { 0 };
	uint16_t *const values = malloc(value_bytes);
	float *const norm = malloc(test->inputs * sizeof(float));
	void *expected = NULL;
	bool passed = test_linear_expect(
		values != NULL && norm != NULL &&
			test_fitq2_matrix_make(&matrix, test->inputs,
					       test->outputs, test->code,
					       stream, NULL),
		"the host has room");
	struct test_fitq2_dense_call call = {
		.matrix = &matrix,
		.values = values,
		.rows = test->rows,
		.segment_count = test->segments,
		.is_rotated = (test->flags & FITQ2_DENSE_UNROTATED) == 0
	};
	if (passed && values != NULL && norm != NULL) {
		test_fitq2_dense_rows(values, test->rows, width,
				      stream ^ VALUES_SALT);
		for (uint32_t input = 0; input < test->inputs; input++)
			norm[input] = NORM_WEIGHT;
		call.step_floor =
			test->has_floor ?
				fitq2_moe_step_floor(norm, test->inputs) :
				0.0f;
		passed =
			test_linear_expect(test_fitq2_dense_run(&call, &result),
					   "the reference has room") &&
			(expected = rows_expected(test, result.outputs)) !=
				NULL &&
			matrix_put(card, test, stream, &matrix, &ranges);
		ranges.values = test_linear_card_work(card, value_bytes);
		ranges.workspace = test_linear_card_work(
			card, workspace_room(test) + cell_room(test));
		ranges.output = test_linear_card_work(card, output_bytes);
		passed = passed && test_linear_card_has_room(card) &&
			 test_linear_card_put(card, ranges.values, 0, values,
					      value_bytes);
	}
	const struct fitq2_dense_description description = {
		.matrix = ranges.matrix,
		.input_signs = ranges.input_signs,
		.values = ranges.values,
		.workspace = { ranges.workspace.byte_offset,
			       workspace_room(test) },
		.output = ranges.output,
		.inputs = test->inputs,
		.outputs = test->outputs,
		.segment_count = test->segments,
		.row_count = test->rows,
		.code = test->code,
		.flags = test->flags,
		.step_floor = call.step_floor,
		.arithmetic_class = card->arithmetic_class
	};
	struct kernel_launch launches[FITQ2_DENSE_LAUNCHES];
	uint32_t launch_count = 0, plan_count = 0;
	passed = passed && result.is_short != NULL;
	for (uint32_t row = 0; passed && row < test->rows * test->segments;
	     row++)
		rows_seen[result.is_short[row]]++;
	passed = passed && test_linear_card_load(card) &&
		 test_linear_expect_status(
			 fitq2_dense_prepare(&description,
					     card->arena_byte_count,
					     &backend_cuda_value, card->card,
					     launches, &launch_count),
			 STATUS_OK, "the call prepares") &&
		 test_linear_card_run(card, launches, launch_count) &&
		 test_linear_card_fetch(card) &&
		 operands_agree(card, test, &result, ranges.workspace) &&
		 test_linear_card_expect_bytes(card, ranges.output, 0, expected,
					       output_bytes, "the output") &&
		 test_linear_card_expect_untouched(card, ranges.values,
						   "the rows") &&
		 test_linear_card_expect_weights_untouched(card);
	if (passed && test->is_planted)
		passed = planted_changes_show(card, test, &ranges, launches,
					      launch_count, expected);
	passed = passed &&
		 plans_agree(card, &description, expected, &plan_count) &&
		 (!test->is_halved ||
		  halves_agree(card, &description, expected)) &&
		 cells_agree(card, test, &description, ranges.workspace,
			     expected);
	if (passed)
		(void)printf(
			"%s, code %u, %u x %u, %u rows: the same bits by %u plans%s%s%s\n",
			test->name, test->code, test->outputs, test->inputs,
			test->rows, plan_count,
			test->is_halved ? " and by two halves" : "",
			cell_room(test) != 0 ? ", with room for cells" : "",
			test->is_planted ? ", planted changes show" : "");
	free(values);
	free(norm);
	free(expected);
	test_fitq2_dense_free(&result);
	test_fitq2_matrix_free(&matrix);
}

/* Gate and up in one launch: two matrices with signs of their own over the same rows */
#define PAIR_INPUTS 5120u
#define PAIR_MATRICES 2u
#define PAIR_REPEATS 2u
struct pair_case {
	uint32_t code, outputs, rows, part_blocks;
};
static const struct pair_case pairs[] = {
	{ FITQ2_FQ4, 2304, 1, 0 },  { FITQ2_FQ4, 2304, 6, 0 },
	{ FITQ2_FQ4, 2304, 8, 5 },  { FITQ2_FQ4, 2304, 4, 40 },
	{ FITQ2_FQ4, 640, 1, 0 },   { FITQ2_FQ4, 640, 6, 3 },
	{ FITQ2_FQ4, 640, 8, 40 },  { FITQ2_FQ4, 640, 2, 1 },
	{ FITQ2_FQ4, 512, 1, 2 },   { FITQ2_FQ4, 512, 5, 0 },
	{ FITQ2_FQ2, 640, 7, 0 },   { FITQ2_FQ2P5, 640, 7, 0 },
	{ FITQ2_FQ3, 640, 7, 0 },   { FITQ2_FQ3P5, 640, 7, 0 },
	{ FITQ2_FQ4P5, 640, 7, 0 }, { FITQ2_FQ5, 640, 7, 0 },
	{ FITQ2_FQ5P5, 640, 7, 0 }, { FITQ2_FQ6, 640, 7, 0 },
	{ PLAIN8, 640, 7, 0 }
};

struct pair_run {
	struct fitq2_dense_pair description;
	struct call_ranges ranges[PAIR_MATRICES]; /* matrix, signs, output */
	void *expected[PAIR_MATRICES];
};

/* One of the pair's matrices on the card and its reference output */
static bool pair_matrix_put(struct test_linear_card *card,
			    const struct dense_case *test, uint64_t stream,
			    const uint16_t *values, float step_floor,
			    struct call_ranges *ranges, void **expected)
{
	struct test_fitq2_matrix matrix = { 0 };
	struct test_fitq2_dense_result result = { 0 };
	const struct test_fitq2_dense_call call = { .matrix = &matrix,
						    .values = values,
						    .rows = test->rows,
						    .segment_count = 1u,
						    .step_floor = step_floor,
						    .is_rotated = true };
	const bool passed =
		test_linear_expect(test_fitq2_matrix_make(
					   &matrix, test->inputs, test->outputs,
					   test->code, stream, NULL) &&
					   test_fitq2_dense_run(&call, &result),
				   "the reference has room") &&
		(*expected = rows_expected(test, result.outputs)) != NULL &&
		matrix_put(card, test, stream, &matrix, ranges);
	ranges->output = test_linear_card_work(
		card, (uint64_t)test->rows * test->outputs * sizeof(uint16_t));
	test_fitq2_dense_free(&result);
	test_fitq2_matrix_free(&matrix);
	return passed;
}

/* The launch, then again on what it left: both outputs, and the counters zero */
static bool pair_repeats_agree(struct test_linear_card *card,
			       const struct pair_run *run,
			       const struct kernel_launch *launch)
{
	const struct linear_range counters = run->description.counters;
	unsigned char *const zeros = calloc(1, counters.byte_count);
	bool passed = zeros != NULL;
	for (uint32_t pass = 0; passed && pass < PAIR_REPEATS; pass++) {
		for (uint32_t at = 0; passed && at < PAIR_MATRICES; at++)
			passed = output_cleared(card, run->ranges[at].output);
		passed = passed && test_linear_card_run(card, launch, 1u) &&
			 test_linear_card_fetch(card) &&
			 test_linear_card_expect_bytes(
				 card, counters, 0, zeros, counters.byte_count,
				 "the counters are zero again") &&
			 test_linear_card_expect_untouched(
				 card, run->description.gate.values,
				 "the rows") &&
			 test_linear_card_expect_weights_untouched(card);
		for (uint32_t at = 0; passed && at < PAIR_MATRICES; at++)
			passed = test_linear_card_expect_bytes(
				card, run->ranges[at].output, 0,
				run->expected[at],
				run->ranges[at].output.byte_count,
				at == 0 ? "gate" : "up");
	}
	free(zeros);
	return passed;
}

static void pair_case_run(struct test_linear_card *card,
			  const struct pair_case *given, uint64_t stream)
{
	const struct dense_case test = { .name = "gate and up",
					 .code = given->code,
					 .inputs = PAIR_INPUTS,
					 .outputs = given->outputs,
					 .segments = 1,
					 .rows = given->rows };
	test_linear_context(
		"gate and up in one launch, code %u, %u outputs, %u rows, parts of %u",
		given->code, given->outputs, given->rows, given->part_blocks);
	test_linear_card_clear(card);
	const uint64_t value_bytes =
		(uint64_t)given->rows * PAIR_INPUTS * sizeof(uint16_t);
	uint16_t *const values = malloc(value_bytes);
	static float norm[PAIR_INPUTS];
	for (uint32_t at = 0; at < PAIR_INPUTS; at++)
		norm[at] = NORM_WEIGHT;
	const float step_floor = fitq2_moe_step_floor(norm, PAIR_INPUTS);
	struct pair_run run = { 0 };
	const struct linear_range input =
		test_linear_card_work(card, value_bytes);
	bool passed = test_linear_expect(values != NULL, "the host has room");
	if (passed) {
		test_fitq2_dense_rows(values, given->rows, PAIR_INPUTS,
				      stream ^ VALUES_SALT);
		passed = test_linear_card_put(card, input, 0, values,
					      value_bytes);
	}
	for (uint32_t at = 0; passed && at < PAIR_MATRICES; at++)
		passed = pair_matrix_put(card, &test, stream + at, values,
					 step_floor, &run.ranges[at],
					 &run.expected[at]);
	run.description = (struct fitq2_dense_pair){
		.gate = { .matrix = run.ranges[0].matrix,
			  .input_signs = run.ranges[0].input_signs,
			  .values = input,
			  .workspace = test_linear_card_work(
				  card, sizeof(int64_t) * given->outputs *
						PAIR_MATRICES * PAIR_INPUTS /
						FITQ2_DENSE_BLOCK *
						MOST_GROUPS),
			  .output = run.ranges[0].output,
			  .inputs = PAIR_INPUTS,
			  .outputs = given->outputs,
			  .segment_count = 1,
			  .row_count = given->rows,
			  .code = given->code,
			  .step_floor = step_floor },
		.up_matrix = run.ranges[1].matrix,
		.up_input_signs = run.ranges[1].input_signs,
		.up_output = run.ranges[1].output,
		.counters = test_linear_card_work(
			card,
			fitq2_dense_pair_counter_byte_count(given->outputs))
	};
	struct kernel_launch launch;
	passed = passed && test_linear_card_has_room(card) &&
		 test_linear_card_load(card) &&
		 test_linear_expect_status(
			 fitq2_dense_pair_prepare(
				 &run.description, given->part_blocks,
				 card->arena_byte_count, &backend_cuda_value,
				 card->card, &launch),
			 STATUS_OK, "the pair prepares") &&
		 pair_repeats_agree(card, &run, &launch);
	for (uint32_t at = 0; passed && at < PAIR_MATRICES; at++)
		passed = planted_change_shows(
			card, run.ranges[at].matrix,
			fitq2_dense_matrix_byte_count(given->code, PAIR_INPUTS,
						      given->outputs, 0) -
				1u,
			SIGN_BIT, "a planted output sign shows", &launch, 1u,
			run.ranges[at].output, run.expected[at]);
	if (passed)
		(void)printf(
			"gate and up, code %u, %u outputs, %u rows: the same bits, planted changes show\n",
			given->code, given->outputs, given->rows);
	for (uint32_t at = 0; at < PAIR_MATRICES; at++)
		free(run.expected[at]);
	free(values);
}

int main(void)
{
	static struct test_linear_card card;
	if (!test_linear_card_open(&card, 0, WORK_CAPACITY, WEIGHTS_CAPACITY))
		return EXIT_FAILURE;
	uint64_t stream = FIRST_STREAM;
	static const uint32_t sweep_rows[] = { SWEEP_ROWS, SWEEP_RUNS };
	for (uint32_t at = 0; at < CODES * SWEEPS; at++) {
		const struct dense_case sweep = {
			.name = "every code",
			.code = at / SWEEPS,
			.inputs = SWEEP_INPUTS,
			.outputs = SWEEP_OUTPUTS,
			.segments = 1u,
			.rows = sweep_rows[at % SWEEPS / FLOORS],
			.has_floor = at % FLOORS != 0
		};
		case_run(&card, &sweep, stream);
		stream += STREAMS_A_CASE;
	}
	for (uint32_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		case_run(&card, &cases[index], stream);
		stream += STREAMS_A_CASE;
	}
	for (uint32_t at = 0; at < sizeof(pairs) / sizeof(pairs[0]); at++) {
		pair_case_run(&card, &pairs[at], stream);
		stream += STREAMS_A_CASE;
	}
	for (uint32_t code = 0; code < CODES; code++) {
		const struct dense_case sweep = { .name = "every code",
						  .code = code,
						  .inputs = SWEEP_INPUTS,
						  .outputs = SWEEP_OUTPUTS,
						  .segments = 1u,
						  .rows = SWEEP_WINDOWS,
						  .has_floor = code % FLOORS !=
							       0 };
		case_run(&card, &sweep, stream);
		stream += STREAMS_A_CASE;
	}
	for (uint32_t at = 0;
	     at < sizeof(window_cases) / sizeof(window_cases[0]); at++) {
		case_run(&card, &window_cases[at], stream);
		stream += STREAMS_A_CASE;
	}
	test_linear_card_close(&card);
	test_linear_context("the rows");
	(void)test_linear_expect(rows_seen[0] != 0 && rows_seen[1] != 0,
				 "short rows and others were seen");
	(void)printf("fitq2_dense_card_test: %d failures\n",
		     test_linear_failures());
	return test_linear_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
