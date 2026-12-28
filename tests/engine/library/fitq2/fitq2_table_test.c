/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_table_test.c: the launch of a FITQ 2.0 table's rows (fitq2_table.h), without a card.
 *   - A row's bytes, for every code those an n-gram store reads of it (engram.h).
 *   - The kernel's name and record; the launch's grid, threads and record for every code.
 *   - Every broken description refused with the launch untouched.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/backend/backend_seam.h"
#include "engine/engram/engram.h"
#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "engine/library/fitq2/fitq2_table.h"

#define KERNEL 7u
#define ROWS 5u
#define COLUMNS 32u
#define UNIT 0.25f
#define ARENA_BYTES (1ull << 20)
#define ROWS_BYTES (1ull << 18)
#define VALUES_AT (1ull << 19)
#define LAUNCH_FILL 0xA5
#define NO_CODE FITQ2_CODES

static const char *module_asked, *kernel_asked;
static uint32_t bytes_asked;

MUST_CHECK static result_status
stub_prepare(struct device_card *card, const char *module, const char *kernel,
	     uint32_t record_bytes, uint32_t *kernel_out)
{
	(void)card;
	module_asked = module;
	kernel_asked = kernel;
	bytes_asked = record_bytes;
	*kernel_out = KERNEL;
	return STATUS_OK;
}
static const struct backend_operations stub = { .kernel_prepare =
							stub_prepare },
				       empty = { 0 };

static void kernel_case(void)
{
	/* Any address: the stub looks at none */
	struct device_card *const card = (struct device_card *)(uintptr_t)1;
	uint32_t kernel = 0;
	test_linear_context("the kernel");
	(void)test_linear_expect_status(fitq2_table_kernel_prepare(&stub, card,
								   &kernel),
					STATUS_OK, "it is prepared");
	(void)test_linear_expect(
		kernel == KERNEL &&
			strcmp(module_asked, "kernel_fitq2_table") == 0 &&
			strcmp(kernel_asked, "fitq2_table_values") == 0 &&
			bytes_asked == sizeof(struct fitq2_table_record),
		"its module, its name and its record");
	(void)test_linear_expect_status(fitq2_table_kernel_prepare(&empty, card,
								   &kernel),
					STATUS_INVALID_ARGUMENT, "no backend");
	(void)test_linear_expect_status(fitq2_table_kernel_prepare(&stub, NULL,
								   &kernel),
					STATUS_INVALID_ARGUMENT, "no card");
}

static struct fitq2_table_description description_of(uint32_t code)
{
	return (struct fitq2_table_description){
		.rows = { 0, ROWS_BYTES },
		.values = { VALUES_AT, ARENA_BYTES - VALUES_AT },
		.columns = COLUMNS,
		.row_count = ROWS,
		.code = code,
		.unit = UNIT
	};
}

static void launches_case(void)
{
	for (uint32_t code = 0; code < FITQ2_CODES; code++) {
		const struct fitq2_table_description given =
			description_of(code);
		struct kernel_launch launch;
		struct fitq2_table_record record;
		test_linear_context("%s", fitq2_code_shape(code)->name);
		(void)test_linear_expect(
			fitq2_table_row_bytes(code) ==
				engram_row_bytes_of(code + EXL3_FITQ2_FQ0P5),
			"a row is what the store reads");
		if (!test_linear_expect_status(
			    fitq2_table_prepare(&given, ARENA_BYTES, KERNEL,
						&launch),
			    STATUS_OK, "the launch is prepared"))
			continue;
		memcpy(&record, launch.argument, sizeof(record));
		(void)test_linear_expect(
			launch.kernel == KERNEL && launch.grid[0] == COLUMNS &&
				launch.grid[1] == ROWS &&
				launch.block[0] == FITQ2_TABLE_THREADS,
			"a block a table row");
		(void)test_linear_expect(
			record.rows_offset == given.rows.byte_offset &&
				record.values_offset ==
					given.values.byte_offset &&
				record.unit == given.unit &&
				record.code == code,
			"its record");
	}
	(void)test_linear_expect(fitq2_table_row_bytes(NO_CODE) == 0,
				 "no code, no row");
}

/* What each change breaks of a launch that prepares */
static void refusals_case(void)
{
	const uint64_t rows_bytes = (uint64_t)ROWS * COLUMNS *
				    fitq2_table_row_bytes(FITQ2_FQ6),
		       values_bytes = (uint64_t)ROWS * COLUMNS *
				      FITQ2_TABLE_VALUES * sizeof(uint16_t);
	const struct fitq2_table_description good = description_of(FITQ2_FQ6);
	struct fitq2_table_description broken[] = { good, good, good, good,
						    good, good, good, good,
						    good, good, good };
	uint32_t at = 0;
	broken[at++].code = NO_CODE;
	broken[at++].columns = 0;
	broken[at++].row_count = 0;
	broken[at++].unit = 0;
	broken[at++].unit = -UNIT;
	broken[at++].unit = INFINITY;
	broken[at++].unit = NAN;
	broken[at++].rows.byte_count = rows_bytes - 1u;
	broken[at++].values.byte_count = values_bytes - 1u;
	broken[at++].values.byte_offset = LINEAR_OFFSET_ALIGNMENT_BYTES;
	broken[at++].rows.byte_offset = 1u;
	struct kernel_launch launch, untouched;
	memset(&untouched, LAUNCH_FILL, sizeof(untouched));
	for (uint32_t index = 0; index < at; index++) {
		test_linear_context("broken description %u", index);
		memcpy(&launch, &untouched, sizeof(launch));
		(void)test_linear_expect_status(
			fitq2_table_prepare(&broken[index], ARENA_BYTES, KERNEL,
					    &launch),
			STATUS_INVALID_ARGUMENT, "it is refused");
		(void)test_linear_expect(memcmp(&launch, &untouched,
						sizeof(launch)) == 0,
					 "the launch is untouched");
	}
	test_linear_context("the call");
	(void)test_linear_expect_status(fitq2_table_prepare(&good, ARENA_BYTES,
							    BACKEND_NO_KERNEL,
							    &launch),
					STATUS_INVALID_ARGUMENT, "no kernel");
	(void)test_linear_expect_status(
		fitq2_table_prepare(NULL, ARENA_BYTES, KERNEL, &launch),
		STATUS_INVALID_ARGUMENT, "no description");
	(void)test_linear_expect_status(fitq2_table_prepare(&good, ARENA_BYTES,
							    KERNEL, NULL),
					STATUS_INVALID_ARGUMENT, "no launch");
}

int main(void)
{
	kernel_case();
	launches_case();
	refusals_case();
	(void)printf("fitq2_table_test: %d failures\n", test_linear_failures());
	return test_linear_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
