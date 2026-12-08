/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_refit_reference_test: the row-scale refit's CPU reference (tools/convert/fitq_refit_reference.c) against its
 * fixture (tools/convert/fixtures/fitq_refit.txt, encoder_fixture.h): U from bell factors and upper triangular bell
 * blocks at K 64 and 48 (48: lanes 16 .. 31 hold one column each), then across, own and energy of 16 rows of bell
 * values and random codes about the centre 127.5, all rows and rows 3 .. 13 alone (the arrays indexed by the record's
 * row, the rest untouched). U is 0 below the diagonal and each row's across within Cauchy-Schwarz's bound.
 * --write writes the fixture.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "encoder_fixture.h"
#include "fitq_refit_reference.h"

#define FIXTURE_PATH "tools/convert/fixtures/fitq_refit.txt"
#define MOST_COLUMNS 64L
#define TAIL_COLUMNS 48L
#define ROWS 16L
#define PART_FIRST 3L
#define PART_COUNT 11L
#define CENTRE 127.5f
#define VALUE_SCALE 32.0f
#define UNTOUCHED (-1.0) /* the rows outside a part keep it */
#define BOUND_SLACK \
	(1.0 +      \
	 0x1p-20) /* across^2 <= own energy, past the float sums' rounding */
#define SEED_FACTOR 41u
#define SEED_BLOCKS 42u
#define SEED_VALUES 43u
#define SEED_CODES 44u

static float factor[MOST_COLUMNS * MOST_COLUMNS];
static float blocks[MOST_COLUMNS * FITQ_REFIT_BLOCK];
static float u[MOST_COLUMNS * MOST_COLUMNS];
static float values[ROWS * MOST_COLUMNS];
static uint8_t codes[ROWS * MOST_COLUMNS];
static double across[ROWS], own[ROWS], energy[ROWS];
static uint32_t failures = 0;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

static void run_case(struct encoder_fixture *fixture, long columns)
{
	encoder_fixture_bells(SEED_FACTOR, 1.0f, factor,
			      (size_t)(columns * columns));
	encoder_fixture_bells(SEED_BLOCKS, 1.0f, blocks,
			      (size_t)(columns * FITQ_REFIT_BLOCK));
	for (long row = 0; row < columns; row++)
		for (long column = 0; column < row % FITQ_REFIT_BLOCK; column++)
			blocks[row * FITQ_REFIT_BLOCK + column] = 0.0f;
	encoder_fixture_bells(SEED_VALUES, VALUE_SCALE, values,
			      (size_t)(ROWS * columns));
	uint64_t state = SEED_CODES;
	for (long index = 0; index < ROWS * columns; index++)
		codes[index] = (uint8_t)encoder_fixture_next(&state);
	fitq_refit_reference_u(columns, factor, blocks, u);
	bool upper = true;
	for (long i = 0; i < columns; i++)
		for (long j = 0; j < i; j++)
			upper = upper && u[i * columns + j] == 0.0f;
	expect(upper, "U is 0 below the diagonal");
	expect(fitq_refit_reference_rows(columns, values, codes, CENTRE, u, 0,
					 ROWS, across, own, energy) == 0,
	       "the rows' sums");
	bool bounded = true;
	for (long row = 0; row < ROWS; row++)
		bounded = bounded &&
			  across[row] * across[row] <=
				  own[row] * energy[row] * BOUND_SLACK;
	expect(bounded, "across within Cauchy-Schwarz's bound");
	char name[ENCODER_FIXTURE_NAME_BYTES];
	(void)snprintf(
		name, sizeof(name),
		"fitq_refit K %ld: U and 16 rows' across, own and energy",
		columns);
	struct sha256_stream outputs;
	sha256_begin(&outputs);
	encoder_fixture_feed(&outputs, u,
			     sizeof(u[0]) * (size_t)(columns * columns));
	encoder_fixture_feed(&outputs, across, sizeof(across));
	encoder_fixture_feed(&outputs, own, sizeof(own));
	encoder_fixture_feed(&outputs, energy, sizeof(energy));
	encoder_fixture_case(fixture, name, &outputs);
	double whole_across[ROWS], whole_own[ROWS], whole_energy[ROWS];
	for (long row = 0; row < ROWS; row++) {
		whole_across[row] = across[row], whole_own[row] = own[row],
		whole_energy[row] = energy[row];
		across[row] = own[row] = energy[row] = UNTOUCHED;
	}
	expect(fitq_refit_reference_rows(columns, values, codes, CENTRE, u,
					 PART_FIRST, PART_COUNT, across, own,
					 energy) == 0,
	       "a part's sums");
	bool same = true;
	for (long row = 0; row < ROWS; row++) {
		const bool inside = row >= PART_FIRST &&
				    row < PART_FIRST + PART_COUNT;
		same = same &&
		       across[row] ==
			       (inside ? whole_across[row] : UNTOUCHED) &&
		       own[row] == (inside ? whole_own[row] : UNTOUCHED) &&
		       energy[row] == (inside ? whole_energy[row] : UNTOUCHED);
	}
	expect(same, "a part's rows equal the whole's, the rest untouched");
}

int main(int argument_count, char **arguments)
{
	static struct encoder_fixture fixture;
	if (!encoder_fixture_open(&fixture, FIXTURE_PATH, argument_count,
				  arguments))
		return 1;
	run_case(&fixture, MOST_COLUMNS);
	run_case(&fixture, TAIL_COLUMNS);
	const int fixture_status = encoder_fixture_close(&fixture);
	if (failures != 0)
		(void)fprintf(stderr, "fitq_refit_reference_test: %u failed\n",
			      failures);
	return failures == 0 && fixture_status == 0 ? 0 : 1;
}
