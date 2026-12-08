/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ozaki_gram_reference_test: the exact Hessians' CPU reference (tools/convert/ozaki_gram_reference.c) against its
 * fixture (tools/convert/fixtures/ozaki_gram.txt, encoder_fixture.h): the moduli of several bit widths and row counts;
 * the Gram of 40 weighted rows of 24 columns at b 30 and 47, each entry also the rounding of its int128 sum (the
 * residues' Garner path against the direct one); the rotated Gram of 40 rows of 128 columns under a sign word set at
 * b 40; a product of 8 and 6 rows of depth 40; the factor of a 128-column Hessian (the rotated Gram plus 4 I) and its
 * blocks; 8 rows of down's inputs from bfloat16 rows and w13; w13 from two E2M1 matrices; e^x, the SwiGLU, bfloat16
 * values and the blend on grids. Garner recovers values from their residues; inverses are inverses; the refusals
 * hold (b 0, rows whose bound passes 2^128, no rows, no columns, a factor not a whole number of panels, a Hessian not
 * positive definite: -2).
 * --write writes the fixture.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "encoder_fixture.h"
#include "ozaki_gram_reference.h"

#define FIXTURE_PATH "tools/convert/fixtures/ozaki_gram.txt"
#define GRAM_ROWS 40L
#define GRAM_COLUMNS 24L
#define ROTATED_COLUMNS 128L
#define SIGN_WORDS (ROTATED_COLUMNS / 32L)
#define PRODUCT_ROWS_A 8L
#define PRODUCT_ROWS_B 6L
#define PRODUCT_DEPTH 40L
#define FACTOR_SIZE ROTATED_COLUMNS
#define FACTOR_BLOCK_VALUES (OZAKI_FACTOR_BLOCK * OZAKI_FACTOR_BLOCK)
#define FACTOR_DIAGONAL_SHIFT 4.0
#define FACTOR_RIDGE 0.01
#define NARROW_BITS 30
#define WIDE_BITS 47
#define ROTATED_BITS 40
#define DOWN_ROWS 8L
#define DOWN_HIDDEN 64
#define DOWN_INTERMEDIATE 32
#define DOWN_LIMIT 7.0f
#define E2M1_SCALE_LEAST 121u /* scales 2^-6 .. 2^8 */
#define E2M1_SCALE_SPAN 15u
#define BF16_EXPONENT_LEAST \
	0x3800u /* bfloat16 rows of magnitude 2^-15 .. 2^0 */
#define BF16_FIELD_MASK 0x07FFu
#define BF16_SIGN 0x8000u
#define NIBBLES_A_BYTE 2
#define GRID_POINTS 81
#define W13_ROWS (2 * DOWN_INTERMEDIATE) /* w1's rows, then w3's */
enum { EXP_GRID, SWIGLU_GRID, BF16_GRID, BLEND_GRID, GRIDS };
#define GRID_CENTRE 40
#define GRID_STEP 0.37
#define GRID_UP_STEP (-0.13)
#define BLEND_SHARE 0.75
#define BLEND_TOTAL 3.0
#define MODULI_ROWS_LEAST 1L
#define MODULI_ROWS_MOST (1L << 20)
#define MODULI_ROWS_FACTOR 16L
#define MOST_BITS 53 /* a double's significand: ozaki_moduli's widest operand */
#define WRAP_ROWS (1L << 21) /* at MOST_BITS: 2 rows 2^2b reaches 2^128 */
#define INVERSE_MODULUS 251u
#define SEED_ROWS 31u
#define SEED_ROTATED 32u
#define SEED_PRODUCT 33u
#define SEED_DOWN 34u
#define SEED_W13 35u
#define ROW_WEIGHT_MASK 7u /* rows weighted by 1 .. 8 */

static double gram_rows[GRAM_ROWS * GRAM_COLUMNS];
static double gram[ROTATED_COLUMNS * ROTATED_COLUMNS];
static double rotated_rows[GRAM_ROWS * ROTATED_COLUMNS];
static double product_a[PRODUCT_ROWS_A * PRODUCT_DEPTH],
	product_b[PRODUCT_ROWS_B * PRODUCT_DEPTH];
static double product[PRODUCT_ROWS_A * PRODUCT_ROWS_B];
static float factor[FACTOR_SIZE * FACTOR_SIZE];
static float blocks[FACTOR_SIZE * OZAKI_FACTOR_BLOCK];
static uint32_t failures = 0;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

static void one_case(struct encoder_fixture *fixture, const char *name,
		     const void *bytes, size_t count)
{
	struct sha256_stream outputs;
	sha256_begin(&outputs);
	encoder_fixture_feed(&outputs, bytes, count);
	encoder_fixture_case(fixture, name, &outputs);
}

/* rows times whole weights 1 .. 8, from bell values: exact doubles */
static void weighted_rows(uint64_t seed, double *rows, long count)
{
	uint64_t state = seed;
	for (long index = 0; index < count; index++) {
		const float value = encoder_fixture_bell(&state);
		rows[index] = (double)value *
			      (double)(1u + (encoder_fixture_next(&state) &
					     ROW_WEIGHT_MASK));
	}
}

static void moduli_cases(struct encoder_fixture *fixture)
{
	static const int bits[] = { 8, 30, 40, 47, 53 };
	uint16_t moduli[OZAKI_MOST_MODULI];
	struct sha256_stream outputs;
	sha256_begin(&outputs);
	for (uint32_t index = 0; index < sizeof(bits) / sizeof(bits[0]);
	     index++)
		for (long rows = MODULI_ROWS_LEAST; rows <= MODULI_ROWS_MOST;
		     rows *= MODULI_ROWS_FACTOR) {
			memset(moduli, 0, sizeof(moduli));
			const int count =
				ozaki_moduli(bits[index], rows, moduli);
			encoder_fixture_feed(&outputs, &count, sizeof(count));
			encoder_fixture_feed(&outputs, moduli, sizeof(moduli));
		}
	encoder_fixture_case(
		fixture, "ozaki moduli of b 8 30 40 47 53 at rows 1 16 .. 2^20",
		&outputs);
	for (uint32_t m = 1; m < INVERSE_MODULUS; m++) {
		const uint32_t inverse = ozaki_inverse(m, INVERSE_MODULUS);
		expect(m * inverse % INVERSE_MODULUS == 1u,
		       "an inverse modulo 251");
	}
}

/* the residues' Garner path against the int128 sums: G = RN(G') 2^-(e_i + e_j) entry by entry */
static void gram_cases(struct encoder_fixture *fixture)
{
	static const int bits[] = { NARROW_BITS, WIDE_BITS };
	weighted_rows(SEED_ROWS, gram_rows, GRAM_ROWS * GRAM_COLUMNS);
	int exponents[GRAM_COLUMNS];
	static int64_t truncated[GRAM_ROWS * GRAM_COLUMNS];
	for (uint32_t index = 0; index < sizeof(bits) / sizeof(bits[0]);
	     index++) {
		expect(ozaki_gram_reference(GRAM_ROWS, GRAM_COLUMNS, gram_rows,
					    bits[index], gram) == 0,
		       "a Gram");
		ozaki_column_exponents(GRAM_ROWS, GRAM_COLUMNS, gram_rows,
				       bits[index], exponents);
		ozaki_truncate(GRAM_ROWS, GRAM_COLUMNS, gram_rows, exponents,
			       truncated);
		bool same = true;
		for (long i = 0; i < GRAM_COLUMNS; i++)
			for (long j = 0; j < GRAM_COLUMNS; j++) {
				const double direct =
					ldexp(ozaki_round(ozaki_gram_entry(
						      GRAM_ROWS, GRAM_COLUMNS,
						      truncated, i, j)),
					      -(exponents[i] + exponents[j]));
				same = same &&
				       direct == gram[i * GRAM_COLUMNS + j];
			}
		expect(same, "each Gram entry the rounding of its int128 sum");
		char name[ENCODER_FIXTURE_NAME_BYTES];
		(void)snprintf(
			name, sizeof(name),
			"ozaki gram of 40 weighted bell rows of 24 columns at b %d",
			bits[index]);
		one_case(fixture, name, gram,
			 sizeof(gram[0]) * GRAM_COLUMNS * GRAM_COLUMNS);
	}
	uint32_t signs[SIGN_WORDS];
	uint64_t state = SEED_ROTATED;
	for (long word = 0; word < SIGN_WORDS; word++)
		signs[word] = (uint32_t)encoder_fixture_next(&state);
	weighted_rows(SEED_ROTATED, rotated_rows, GRAM_ROWS * ROTATED_COLUMNS);
	expect(ozaki_rotated_gram_reference(GRAM_ROWS, ROTATED_COLUMNS,
					    rotated_rows, signs, ROTATED_BITS,
					    gram) == 0,
	       "a rotated Gram");
	one_case(
		fixture,
		"ozaki rotated gram of 40 weighted bell rows of 128 columns at b 40",
		gram, sizeof(gram));
	for (long i = 0; i < FACTOR_SIZE; i++)
		gram[i * FACTOR_SIZE + i] += FACTOR_DIAGONAL_SHIFT;
	expect(ozaki_factor_reference(FACTOR_SIZE, gram, FACTOR_RIDGE,
				      OZAKI_FACTOR_BITS, factor, blocks) == 0,
	       "a factor");
	struct sha256_stream outputs;
	sha256_begin(&outputs);
	encoder_fixture_feed(&outputs, factor, sizeof(factor));
	encoder_fixture_feed(&outputs, blocks, sizeof(blocks));
	encoder_fixture_case(
		fixture,
		"ozaki factor of the rotated gram plus 4 I, ridge 0.01, b 53",
		&outputs);
}

static void product_and_down_cases(struct encoder_fixture *fixture)
{
	weighted_rows(SEED_PRODUCT, product_a, PRODUCT_ROWS_A * PRODUCT_DEPTH);
	weighted_rows(SEED_PRODUCT + 1u, product_b,
		      PRODUCT_ROWS_B * PRODUCT_DEPTH);
	expect(ozaki_product_reference(PRODUCT_ROWS_A, PRODUCT_ROWS_B,
				       PRODUCT_DEPTH, product_a, product_b,
				       ROTATED_BITS, product) == 0,
	       "a product");
	one_case(
		fixture,
		"ozaki product of 8 and 6 weighted bell rows of depth 40 at b 40",
		product, sizeof(product));
	static uint16_t x[DOWN_ROWS * DOWN_HIDDEN], w13[W13_ROWS * DOWN_HIDDEN];
	static float row_weights[DOWN_ROWS];
	static double down[DOWN_ROWS * DOWN_INTERMEDIATE];
	uint64_t state = SEED_DOWN;
	for (uint32_t index = 0; index < DOWN_ROWS * DOWN_HIDDEN; index++)
		x[index] =
			(uint16_t)((BF16_EXPONENT_LEAST +
				    (encoder_fixture_next(&state) &
				     BF16_FIELD_MASK)) |
				   (encoder_fixture_next(&state) & BF16_SIGN));
	for (uint32_t index = 0; index < W13_ROWS * DOWN_HIDDEN; index++)
		w13[index] =
			(uint16_t)((BF16_EXPONENT_LEAST +
				    (encoder_fixture_next(&state) &
				     BF16_FIELD_MASK)) |
				   (encoder_fixture_next(&state) & BF16_SIGN));
	encoder_fixture_bells(SEED_DOWN, 1.0f, row_weights, DOWN_ROWS);
	for (uint32_t index = 0; index < DOWN_ROWS; index++)
		row_weights[index] = fabsf(row_weights[index]) + 1.0f;
	expect(ozaki_down_rows_reference(DOWN_ROWS, DOWN_HIDDEN,
					 DOWN_INTERMEDIATE, x, row_weights, w13,
					 DOWN_LIMIT, ROTATED_BITS, down) == 0,
	       "down's rows");
	one_case(
		fixture,
		"ozaki down rows of 8 bfloat16 rows, hidden 64, intermediate 32, limit 7, b 40",
		down, sizeof(down));
}

static void w13_case(struct encoder_fixture *fixture)
{
	enum { GROUPS = DOWN_HIDDEN / OZAKI_E2M1_GROUP };
	static uint8_t w1[DOWN_INTERMEDIATE * DOWN_HIDDEN / NIBBLES_A_BYTE +
			  DOWN_INTERMEDIATE * GROUPS];
	static uint8_t w3[sizeof(w1)];
	static int code_places[OZAKI_E2M1_TILE_ROWS * DOWN_HIDDEN],
		scale_places[OZAKI_E2M1_TILE_ROWS * GROUPS];
	static uint16_t w13[W13_ROWS * DOWN_HIDDEN];
	const size_t code_bytes =
		DOWN_INTERMEDIATE * DOWN_HIDDEN / NIBBLES_A_BYTE;
	uint64_t state = SEED_W13;
	for (size_t index = 0; index < sizeof(w1); index++) {
		const uint8_t random = (uint8_t)encoder_fixture_next(&state);
		w1[index] = index < code_bytes ?
				    random :
				    (uint8_t)(E2M1_SCALE_LEAST +
					      random % E2M1_SCALE_SPAN);
		const uint8_t other = (uint8_t)encoder_fixture_next(&state);
		w3[index] = index < code_bytes ?
				    other :
				    (uint8_t)(E2M1_SCALE_LEAST +
					      other % E2M1_SCALE_SPAN);
	}
	for (int index = 0; index < OZAKI_E2M1_TILE_ROWS * DOWN_HIDDEN; index++)
		code_places[index] = index;
	for (int index = 0; index < OZAKI_E2M1_TILE_ROWS * GROUPS; index++)
		scale_places[index] = index;
	ozaki_w13_reference(DOWN_HIDDEN, DOWN_INTERMEDIATE, w1, w3, code_places,
			    scale_places, w13);
	one_case(fixture,
		 "ozaki w13 of two E2M1 matrices 32 x 64 in place order", w13,
		 sizeof(w13));
}

static void function_cases(struct encoder_fixture *fixture)
{
	double values[GRID_POINTS * GRIDS];
	for (int point = 0; point < GRID_POINTS; point++) {
		const double x = (double)(point - GRID_CENTRE) * GRID_STEP;
		values[EXP_GRID * GRID_POINTS + point] = ozaki_exp(x);
		values[SWIGLU_GRID * GRID_POINTS + point] = ozaki_swiglu(
			x, (double)(point - GRID_CENTRE) * GRID_UP_STEP,
			(double)DOWN_LIMIT);
		values[BF16_GRID * GRID_POINTS + point] = ozaki_bf16(
			(uint16_t)(BF16_EXPONENT_LEAST + (uint32_t)point));
		values[BLEND_GRID * GRID_POINTS + point] =
			ozaki_blend(x, BLEND_TOTAL, BLEND_SHARE, (float)point);
	}
	one_case(fixture, "ozaki exp, swiglu, bf16 and blend on grids of 81",
		 values, sizeof(values));
}

static void garner_and_refusals(void)
{
	uint16_t moduli[OZAKI_MOST_MODULI];
	const int count = ozaki_moduli(WIDE_BITS, GRAM_ROWS, moduli);
	static const int64_t values[] = { 0, 1, -1, 123456789012345LL,
					  -98765432109876LL };
	for (uint32_t index = 0; index < sizeof(values) / sizeof(values[0]);
	     index++) {
		uint8_t remainders[OZAKI_MOST_MODULI] = { 0 };
		for (int modulus = 0; modulus < count; modulus++) {
			const int64_t remainder =
				values[index] % (int64_t)moduli[modulus];
			remainders[modulus] =
				(uint8_t)(remainder < 0 ?
						  remainder +
							  (int64_t)
								  moduli[modulus] :
						  remainder);
		}
		expect(ozaki_garner(count, moduli, remainders) ==
			       (ozaki_int128)values[index],
		       "Garner recovers a value from its residues");
	}
	expect(ozaki_moduli(0, GRAM_ROWS, moduli) == 0, "b 0 refused");
	expect(ozaki_moduli(MOST_BITS, WRAP_ROWS, moduli) == 0 &&
		       ozaki_moduli(MOST_BITS, WRAP_ROWS + 1, moduli) == 0,
	       "rows whose bound passes 2^128 refused, never a wrapped count");
	expect(ozaki_gram_reference(0, GRAM_COLUMNS, gram_rows, WIDE_BITS,
				    gram) == -1,
	       "no rows refused");
	expect(ozaki_gram_reference(GRAM_ROWS, 0, gram_rows, WIDE_BITS, gram) ==
		       -1,
	       "no columns refused");
	expect(ozaki_factor_reference(OZAKI_FACTOR_PANEL + 1, gram,
				      FACTOR_RIDGE, OZAKI_FACTOR_BITS, factor,
				      blocks) == -1,
	       "a factor of no whole panels refused");
	for (long i = 0; i < FACTOR_SIZE * FACTOR_SIZE; i++)
		gram[i] = i % (FACTOR_SIZE + 1) == 0 ? -1.0 : 0.0;
	expect(ozaki_factor_reference(FACTOR_SIZE, gram, 0.0, OZAKI_FACTOR_BITS,
				      factor,
				      blocks) == OZAKI_NOT_POSITIVE_DEFINITE,
	       "a Hessian not positive definite: -2");
}

int main(int argument_count, char **arguments)
{
	static struct encoder_fixture fixture;
	if (!encoder_fixture_open(&fixture, FIXTURE_PATH, argument_count,
				  arguments))
		return 1;
	moduli_cases(&fixture);
	gram_cases(&fixture);
	product_and_down_cases(&fixture);
	w13_case(&fixture);
	function_cases(&fixture);
	garner_and_refusals();
	const int fixture_status = encoder_fixture_close(&fixture);
	if (failures != 0)
		(void)fprintf(stderr, "ozaki_gram_reference_test: %u failed\n",
			      failures);
	return failures == 0 && fixture_status == 0 ? 0 : 1;
}
