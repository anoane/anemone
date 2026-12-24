/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_ldlq_reference_test: block LDLQ over the EXL3 tile encoder on the CPU (tools/convert/exl3_ldlq_reference.c)
 * against its fixture (tools/convert/fixtures/exl3_ldlq.txt, encoder_fixture.h): the states of two bell matrices of
 * two tile rows by three tile columns under factors that couple their inputs, at K 2, 3 and 4. The ring's inputs and
 * outputs name each of a tile's 256 values once. Under M = I the states are the plain search's of the same tiles; under
 * the coupling factors the first block's are, some later one's are not, and the coupled error tr(dV M M^T dV^T) is
 * below the plain search's. The refusals hold (no matrix, sides not of whole tiles, K 0). --write writes the fixture.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "encoder_fixture.h"
#include "exl3_encode_reference.h"
#include "exl3_ldlq_reference.h"

#define FIXTURE_PATH "tools/convert/fixtures/exl3_ldlq.txt"
#define MATRICES 2
#define ROWS 32
#define COLUMNS 48
#define ROW_TILES (ROWS / EXL3_TILE_SIDE)
#define BLOCKS (COLUMNS / EXL3_TILE_SIDE)
#define TILES (MATRICES * BLOCKS * ROW_TILES)
#define STATE_COUNT (TILES * EXL3_TILE_VALUES)
#define FEWEST_BITS 2
#define MOST_BITS 4
#define COUPLING \
	0.125f /* a factor's entries past its own block: bells times this */
#define SEED_VALUES 1u
#define SEED_FACTORS 2u

static float values[MATRICES * ROWS * COLUMNS];
static float bells[MATRICES * COLUMNS * COLUMNS];
static float factors[MATRICES * COLUMNS * COLUMNS];
static float identity[MATRICES * COLUMNS * COLUMNS];
static float codebook[EXL3_ENCODE_STATES];
static float tile_targets[STATE_COUNT];
static uint16_t states[STATE_COUNT];
static uint16_t plain_states[STATE_COUNT];
static uint32_t failures = 0;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

/* the place in values of ring position `position` of tile `tile` (the file's order) */
static int value_place(int tile, int position)
{
	const int matrix = tile / (BLOCKS * ROW_TILES),
		  block = tile / ROW_TILES % BLOCKS,
		  row_tile = tile % ROW_TILES;
	const int row = matrix * ROWS + row_tile * EXL3_TILE_SIDE +
			exl3_ring_output(position);
	return row * COLUMNS + block * EXL3_TILE_SIDE +
	       exl3_ring_input(position);
}

static void ring_places(void)
{
	bool seen[EXL3_TILE_VALUES] = { false };
	bool once = true;
	for (int position = 0; position < EXL3_TILE_VALUES; position++) {
		const int place = exl3_ring_input(position) * EXL3_TILE_SIDE +
				  exl3_ring_output(position);
		once = once && place >= 0 && place < EXL3_TILE_VALUES &&
		       !seen[place];
		if (once)
			seen[place] = true;
	}
	expect(once, "the ring names each of a tile's values once");
}

/* tr(dV M M^T dV^T) summed over the matrices, dV the values the states stand for less V */
static double coupled_error(const uint16_t *tile_states)
{
	static float errors[MATRICES * ROWS * COLUMNS];
	for (int index = 0; index < STATE_COUNT; index++) {
		const int place = value_place(index / EXL3_TILE_VALUES,
					      index % EXL3_TILE_VALUES);
		errors[place] = codebook[tile_states[index]] - values[place];
	}
	double total = 0.0;
	for (int row = 0; row < MATRICES * ROWS; row++)
		for (int column = 0; column < COLUMNS; column++) {
			const float *const factor =
				factors +
				(long)(row / ROWS) * COLUMNS * COLUMNS;
			double sum = 0.0;
			for (int input = 0; input < COLUMNS; input++)
				sum += (double)errors[row * COLUMNS + input] *
				       (double)factor[input * COLUMNS + column];
			total += sum * sum;
		}
	return total;
}

static void run_case(struct encoder_fixture *fixture, int bits)
{
	char name[ENCODER_FIXTURE_NAME_BYTES];
	(void)snprintf(name, sizeof(name),
		       "exl3 ldlq K%d MUL1 EXACT %d matrices %dx%d", bits,
		       MATRICES, ROWS, COLUMNS);
	expect(exl3_encode_reference(bits, EXL3_ENCODE_MUL1, EXL3_ENCODE_EXACT,
				     (long)TILES, tile_targets, plain_states,
				     NULL, NULL) == 0 &&
		       exl3_ldlq_reference(bits, MATRICES, ROWS, COLUMNS,
					   values, identity, states) == 0 &&
		       memcmp(states, plain_states, sizeof(states)) == 0,
	       "M = I: the plain search's states");
	expect(exl3_ldlq_reference(bits, MATRICES, ROWS, COLUMNS, values,
				   factors, states) == 0,
	       name);
	bool first_same = true;
	for (int tile = 0; tile < TILES; tile++)
		if (tile / ROW_TILES % BLOCKS == 0)
			first_same =
				first_same &&
				memcmp(states + (long)tile * EXL3_TILE_VALUES,
				       plain_states +
					       (long)tile * EXL3_TILE_VALUES,
				       sizeof(states[0]) * EXL3_TILE_VALUES) ==
					0;
	expect(first_same, "the first block: the plain search's states");
	expect(memcmp(states, plain_states, sizeof(states)) != 0,
	       "a later block's targets moved");
	const double fed = coupled_error(states),
		     plain = coupled_error(plain_states);
	(void)printf("K %d: coupled error %.1f, the plain search's %.1f\n",
		     bits, fed, plain);
	expect(fed < plain, "the feedback lowers the coupled error");
	struct sha256_stream outputs;
	sha256_begin(&outputs);
	encoder_fixture_feed(&outputs, states, sizeof(states));
	encoder_fixture_case(fixture, name, &outputs);
}

static void refusals(void)
{
	expect(exl3_ldlq_reference(FEWEST_BITS, 0, ROWS, COLUMNS, values,
				   factors, states) == -1,
	       "no matrix refused");
	expect(exl3_ldlq_reference(FEWEST_BITS, 1, ROWS - 1, COLUMNS, values,
				   factors, states) == -1,
	       "rows not of whole tiles refused");
	expect(exl3_ldlq_reference(FEWEST_BITS, 1, ROWS, COLUMNS - 1, values,
				   factors, states) == -1,
	       "columns not of whole tiles refused");
	expect(exl3_ldlq_reference(0, 1, ROWS, COLUMNS, values, factors,
				   states) == -1,
	       "K 0 refused");
}

int main(int argument_count, char **arguments)
{
	static struct encoder_fixture fixture;
	if (!encoder_fixture_open(&fixture, FIXTURE_PATH, argument_count,
				  arguments))
		return 1;
	encoder_fixture_bells(SEED_VALUES, 1.0f, values,
			      sizeof(values) / sizeof(values[0]));
	encoder_fixture_bells(SEED_FACTORS, COUPLING, bells,
			      sizeof(bells) / sizeof(bells[0]));
	for (int index = 0; index < MATRICES * COLUMNS * COLUMNS; index++) {
		const int input = index / COLUMNS % COLUMNS,
			  column = index % COLUMNS;
		identity[index] = input == column ? 1.0f : 0.0f;
		factors[index] = column / EXL3_TILE_SIDE >
						 input / EXL3_TILE_SIDE ?
					 bells[index] :
					 identity[index];
	}
	for (int index = 0; index < STATE_COUNT; index++)
		tile_targets[index] = values[value_place(
			index / EXL3_TILE_VALUES, index % EXL3_TILE_VALUES)];
	exl3_encode_codebook(EXL3_ENCODE_MUL1, codebook);
	ring_places();
	for (int bits = FEWEST_BITS; bits <= MOST_BITS; bits++)
		run_case(&fixture, bits);
	refusals();
	const int fixture_status = encoder_fixture_close(&fixture);
	if (failures != 0)
		(void)fprintf(stderr, "exl3_ldlq_reference_test: %u failed\n",
			      failures);
	return failures == 0 && fixture_status == 0 ? 0 : 1;
}
