/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_table_card_test.c: the rows of a FITQ 2.0 table into values (fitq2_table.h) on one card against the host's
 * scalar decoder (fitq2_codes.h), bit for bit.
 *   - Every code of the format's fifteen, random words with scales of both signs, zeros and the least and the largest
 *     FP16 numbers: one table row alone, several of an odd count, which begin at bytes of every remainder, and a prompt
 *     chunk's rows of an n-gram layer, whose time a launch the test prints.
 *   - Nothing else changes: no byte of the rows, none behind the values.
 *   - The comparison seen to fail: one bit of the last row's ring, then of its fine bits, changed on the card alone
 *     changes values of that row and of no other.
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "engine/backend/backend_seam.h"
#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/formats/fitq/fitq_codes.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "engine/library/fitq2/fitq2_table.h"

#define WORK_CAPACITY (128ull << 20)
#define WEIGHTS_CAPACITY (1ull << 20)
#define UNIT 0.0354977548122406f /* a real table's */
#define FIRST_STREAM 9100u
#define LAUNCHES 20u /* timed together */
#define US_PER_S 1e6
#define NS_PER_US 1e3

struct table_case {
	uint32_t rows, columns;
};
static const struct table_case cases[] = { { 1, 1 }, { 5, 3 }, { 1024, 24 } };
#define CASES (sizeof(cases) / sizeof(cases[0]))

#define ONE 0x3C00u /* the last row's scale, where a changed bit has to show */
/* zeros, the least numbers, one, the largest: both signs */
static const uint16_t scales[] = { 0x0000, 0x8000, 0x0001, 0x8001, 0x03FF,
				   ONE,	   0xBC00, 0x7BFF, 0xFBFF };
#define SCALES (sizeof(scales) / sizeof(scales[0]))
#define MAGNITUDE 0x7FFFu
#define INFINITE 0x7C00u

struct table_run {
	struct test_linear_card *card;
	struct linear_range rows, values;
	unsigned char *stored; /* the table rows, as the card has them */
	uint16_t *expected; /* their values */
	uint32_t code, row_bytes, table_rows;
};

static double microseconds(void)
{
	struct timespec now;
	(void)clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec * US_PER_S + (double)now.tv_nsec / NS_PER_US;
}

static void rows_fill(const struct table_run *run, uint64_t stream)
{
	const uint32_t halves = run->row_bytes / sizeof(uint16_t);
	for (uint32_t row = 0; row < run->table_rows; row++)
		for (uint32_t half = 0; half < halves; half++) {
			const uint64_t drawn = test_linear_hash(
				stream, (uint64_t)row * halves + half);
			uint16_t value = (uint16_t)drawn;
			if (half == halves - 1u) {
				value = row == run->table_rows - 1u ?
						ONE :
					row < SCALES ?
						scales[row] :
						(uint16_t)(drawn & MAGNITUDE) %
							INFINITE;
			}
			memcpy(run->stored + (size_t)row * run->row_bytes +
				       half * sizeof(value),
			       &value, sizeof(value));
		}
}

static void values_expect(const struct table_run *run)
{
	for (uint32_t row = 0; row < run->table_rows; row++) {
		const unsigned char *const stored =
			run->stored + (size_t)row * run->row_bytes;
		uint32_t words[FITQ2_MOST_TILE_WORDS];
		uint8_t q[FITQ2_TILE_VALUES];
		uint16_t scale = 0;
		const uint32_t word_bytes =
			run->row_bytes - FITQ2_TABLE_SCALE_BYTES;
		memcpy(words, stored, word_bytes);
		memcpy(&scale, stored + word_bytes, sizeof(scale));
		fitq2_decode_tile(run->code, words, q);
		for (uint32_t value = 0; value < FITQ2_TILE_VALUES; value++)
			run->expected[(size_t)row * FITQ2_TILE_VALUES + value] =
				test_linear_bfloat16_nearest(
					(double)fitq2_rotated_weight(
						run->code, q[value], UNIT,
						fitq_half_to_float(scale)));
	}
}

/* The launch, `count` times, and what it left. */
static bool launch_run(const struct table_run *run,
		       const struct kernel_launch *launch, uint32_t count)
{
	struct kernel_launch launches[LAUNCHES];
	for (uint32_t index = 0; index < count; index++)
		launches[index] = *launch;
	return test_linear_card_run(run->card, launches, count) &&
	       test_linear_card_fetch(run->card);
}

/* One bit of the last row's word changes on the card alone: values of that row change, the rows before stay. */
static void bit_planted(const struct table_run *run,
			const struct kernel_launch *launch, uint32_t word)
{
	const uint64_t row_values = FITQ2_TILE_VALUES * sizeof(uint16_t),
		       before = (run->table_rows - 1u) * row_values,
		       place = (uint64_t)(run->table_rows - 1u) *
				       run->row_bytes +
			       word * sizeof(uint32_t);
	unsigned char byte = run->stored[place] ^ 1u;
	unsigned char row[FITQ2_TILE_VALUES * sizeof(uint16_t)];
	if (!test_linear_card_put(run->card, run->rows, place, &byte, 1) ||
	    !test_linear_card_upload(run->card, run->rows, place, 1) ||
	    !launch_run(run, launch, 1) ||
	    !test_linear_card_get(run->card, run->values, before, row,
				  sizeof(row)))
		return;
	(void)test_linear_expect(
		memcmp(row, (const unsigned char *)run->expected + before,
		       sizeof(row)) != 0,
		"a bit of the last row changed on the card is seen");
	if (before != 0)
		(void)test_linear_card_expect_bytes(
			run->card, run->values, 0, run->expected, before,
			"the rows before the changed one");
	byte ^= 1u;
	(void)test_linear_card_put(run->card, run->rows, place, &byte, 1);
	(void)test_linear_card_upload(run->card, run->rows, place, 1);
}

static void case_run(struct test_linear_card *card, uint32_t kernel,
		     uint32_t code, const struct table_case *self,
		     uint64_t stream)
{
	const struct fitq2_code_shape *const shape = fitq2_code_shape(code);
	struct table_run run = { .card = card,
				 .code = code,
				 .row_bytes = fitq2_table_row_bytes(code),
				 .table_rows = self->rows * self->columns };
	const uint64_t row_bytes_all = (uint64_t)run.table_rows * run.row_bytes,
		       value_bytes = (uint64_t)run.table_rows *
				     FITQ2_TILE_VALUES * sizeof(uint16_t);
	test_linear_context("%s, %u x %u rows", shape->name, self->rows,
			    self->columns);
	test_linear_card_clear(card);
	run.rows = test_linear_card_work(card, row_bytes_all);
	run.values = test_linear_card_work(card, value_bytes);
	run.stored = malloc((size_t)row_bytes_all);
	run.expected = malloc((size_t)value_bytes);
	if (run.stored == NULL || run.expected == NULL) {
		test_linear_fail("the case has no memory");
		goto done;
	}
	if (!test_linear_card_has_room(card))
		goto done;
	rows_fill(&run, stream);
	values_expect(&run);
	const struct fitq2_table_description description = {
		.rows = run.rows,
		.values = run.values,
		.columns = self->columns,
		.row_count = self->rows,
		.code = code,
		.unit = UNIT
	};
	struct kernel_launch launch;
	if (!test_linear_expect_status(
		    fitq2_table_prepare(&description, card->arena_byte_count,
					kernel, &launch),
		    STATUS_OK, "the launch is prepared") ||
	    !test_linear_card_put(card, run.rows, 0, run.stored,
				  row_bytes_all) ||
	    !test_linear_card_load(card) || !launch_run(&run, &launch, 1))
		goto done;
	(void)test_linear_card_expect_bytes(card, run.values, 0, run.expected,
					    value_bytes, "the values");
	(void)test_linear_card_expect_untouched(card, run.rows, "the rows");
	bit_planted(&run, &launch, 0);
	if (shape->fine_bits != 0)
		bit_planted(&run, &launch, shape->tile_words - 1u);
	if (self == &cases[CASES - 1u]) {
		struct kernel_launch launches[LAUNCHES];
		for (uint32_t index = 0; index < LAUNCHES; index++)
			launches[index] = launch;
		const double began = microseconds();
		if (test_linear_card_run(card, launches, LAUNCHES))
			(void)printf(
				"%-6s %4u bytes a row, %u x %u rows: %.1f us a launch\n",
				shape->name, run.row_bytes, self->rows,
				self->columns,
				(microseconds() - began) / LAUNCHES);
	}
done:
	free(run.expected);
	free(run.stored);
}

int main(void)
{
	static struct test_linear_card card;
	uint32_t kernel = BACKEND_NO_KERNEL;
	if (!test_linear_card_open(&card, 0, WORK_CAPACITY, WEIGHTS_CAPACITY))
		return EXIT_FAILURE;
	test_linear_context("the kernel");
	if (test_linear_expect_status(
		    fitq2_table_kernel_prepare(&backend_cuda_value, card.card,
					       &kernel),
		    STATUS_OK, "it is prepared"))
		for (uint32_t at = 0; at < FITQ2_CODES * CASES; at++)
			case_run(&card, kernel, at / CASES, &cases[at % CASES],
				 FIRST_STREAM + at);
	test_linear_card_close(&card);
	(void)printf("fitq2_table_card_test: class %u, digest %016" PRIx64
		     ", %d failures\n",
		     card.arithmetic_class, card.digest,
		     test_linear_failures());
	return test_linear_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
