/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ozaki_gram_card_test: the exact Hessians on the cards (tools/convert/ozaki_gram.cu) against their CPU reference
 * (ozaki_gram_reference.c) on every card (encoder_card.h), byte for byte: the input Gram of bfloat16 rows weighted by
 * bell weights (the reference's rows w_k x_k) at one row and column, at 63 rows of 130 columns (b 30, and b 47 with
 * zeros and subnormals; b 40 with the residue budget cut so that a launch takes a few moduli, and with only the upper
 * triangle crossing: the lower one untouched) and at 70,000 rows of 16 (past a chunk of 2^16 rows); the rotated input
 * Gram at 100 rows of 128 columns and 60 rows of 256 (zeros and subnormals); the down Gram (the rows w_k SwiGLU(w1
 * x_k, w3 x_k), ozaki_down_rows_reference's) at 50 rows, hidden 96, intermediate 40, and rotated at intermediate 128;
 * the factor of the 128-column rotated Gram plus 4 I (ridge 0.01, b 53) and the status of a Hessian that is not
 * positive definite (OZAKI_NOT_POSITIVE_DEFINITE on both).
 */
#include <cuda_runtime.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "encoder_card.h"
#include "encoder_fixture.h"
#include "ozaki_gram.h"
#include "ozaki_gram_reference.h"

#define NARROW_BITS 30
#define WIDE_BITS 47
#define WORD_BITS 32
#define BF16_EXPONENT_LEAST \
	0x3800u /* bfloat16 rows of magnitude 2^-15 .. 2^0 */
#define BF16_FIELD_MASK 0x07FFu
#define BF16_SIGN 0x8000u
#define BF16_SUBNORMAL_MASK \
	0x807Fu /* a sign and a fraction: subnormals and signed zeros */
#define WIDE_EVERY 17u /* a wide set's subnormal or zero: one value in 17 */
#define W13_MASK \
	0xFFC0u /* w13: three fraction bits, as an E2M1 value times a power of two */
#define W13_PROJECTIONS 2 /* w13: w1's rows, then w3's */
#define DOWN_LIMIT 10.0f
#define FACTOR_DIAGONAL_SHIFT 4.0
#define FACTOR_RIDGE 0.01
#define NOT_POSITIVE_FROM_LAST \
	3 /* the Hessian's diagonal entry made negative, counted from the last */
#define SMALL_BUDGET \
	(1L << 15) /* residue bytes: a few moduli of 63 x 130 a launch */
#define UNTOUCHED (-1.0)
#define SEED_INPUTS 61u
#define SEED_WEIGHTS 62u
#define WHAT_BYTES 224u

enum gram_kind { INPUT, ROTATED_INPUT, DOWN, ROTATED_DOWN };
enum gram_setting { WHOLE, SMALL_RESIDUES, UPPER_ONLY };

struct gram_case {
	long rows;
	enum gram_kind kind;
	int columns; /* the input's columns; down: the intermediate */
	int hidden; /* down: the inputs' columns */
	int bits;
	enum gram_setting setting;
	bool wide;
};

static const struct gram_case cases[] = {
	{ 1, INPUT, 1, 0, OZAKI_DEFAULT_BITS, WHOLE, false },
	{ 63, INPUT, 130, 0, NARROW_BITS, WHOLE, false },
	{ 63, INPUT, 130, 0, WIDE_BITS, WHOLE, true },
	{ 63, INPUT, 130, 0, OZAKI_DEFAULT_BITS, SMALL_RESIDUES, false },
	{ 63, INPUT, 130, 0, OZAKI_DEFAULT_BITS, UPPER_ONLY, false },
	{ 70000, INPUT, 16, 0, OZAKI_DEFAULT_BITS, WHOLE, false },
	{ 100, ROTATED_INPUT, 128, 0, OZAKI_DEFAULT_BITS, WHOLE, false },
	{ 60, ROTATED_INPUT, 256, 0, OZAKI_DEFAULT_BITS, WHOLE, true },
	{ 50, DOWN, 40, 96, OZAKI_DEFAULT_BITS, WHOLE, false },
	{ 40, ROTATED_DOWN, 128, 96, OZAKI_DEFAULT_BITS, WHOLE, false },
};

static uint32_t failures = 0;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

/* a bfloat16 of magnitude 2^-15 .. 2^0; wide: one in WIDE_EVERY a subnormal or a signed zero */
static uint16_t bfloat16_of(uint64_t *state, bool wide)
{
	const uint64_t bits = encoder_fixture_next(state);
	if (wide && bits % WIDE_EVERY == 0)
		return (uint16_t)(bits & BF16_SUBNORMAL_MASK);
	return (uint16_t)((bits & BF16_SIGN) |
			  (BF16_EXPONENT_LEAST + (bits & BF16_FIELD_MASK)));
}

/* the card's Gram of a case, its status */
static int card_gram(int card, const struct gram_case *gram_case,
		     const uint16_t *x, const float *weights,
		     const uint16_t *w13, const uint32_t *signs, double *gram)
{
	if (gram_case->kind == INPUT)
		return ozaki_cuda_input_gram(card, gram_case->rows,
					     gram_case->columns, x, weights,
					     gram_case->bits, gram);
	if (gram_case->kind == ROTATED_INPUT)
		return ozaki_cuda_rotated_input_gram(card, gram_case->rows,
						     gram_case->columns, x,
						     weights, signs,
						     gram_case->bits, gram);
	if (gram_case->kind == DOWN)
		return ozaki_cuda_down_gram(card, gram_case->rows,
					    gram_case->hidden,
					    gram_case->columns, x, weights, w13,
					    DOWN_LIMIT, gram_case->bits, gram);
	return ozaki_cuda_rotated_down_gram(
		card, gram_case->rows, gram_case->hidden, gram_case->columns, x,
		weights, w13, DOWN_LIMIT, signs, gram_case->bits, gram);
}

/* whether the card's Gram is the CPU's (upper only: its upper triangle, the lower one untouched) */
static bool same_gram(const double *card_gram_values, const double *gram,
		      int columns, bool upper_only)
{
	if (!upper_only)
		return encoder_card_same(card_gram_values, gram,
					 sizeof(double) * (size_t)columns *
						 (size_t)columns);
	bool same = true;
	for (int i = 0; i < columns; i++)
		for (int j = 0; j < columns; j++)
			same = same &&
			       (j >= i ? encoder_card_same(
						 &card_gram_values[i * columns +
								   j],
						 &gram[i * columns + j],
						 sizeof(double)) :
					 card_gram_values[i * columns + j] ==
						 UNTOUCHED);
	return same;
}

static void run_case(int cards, const struct gram_case *gram_case,
		     double *rotated_gram)
{
	static const char *const kind_names[] = { "input", "rotated input",
						  "down", "rotated down" };
	static const char *const setting_names[] = { "",
						     ", a few moduli a launch",
						     ", the upper triangle" };
	const bool down = gram_case->kind == DOWN ||
			  gram_case->kind == ROTATED_DOWN;
	const bool rotated = gram_case->kind == ROTATED_INPUT ||
			     gram_case->kind == ROTATED_DOWN;
	const int width = down ? gram_case->hidden : gram_case->columns;
	const size_t gram_count =
		(size_t)gram_case->columns * (size_t)gram_case->columns;
	uint16_t *const x = calloc((size_t)gram_case->rows * (size_t)width,
				   sizeof(uint16_t));
	uint16_t *const w13 =
		calloc((size_t)W13_PROJECTIONS * (size_t)gram_case->columns *
			       (size_t)width,
		       sizeof(uint16_t));
	float *const weights = calloc((size_t)gram_case->rows, sizeof(float));
	uint32_t *const signs = calloc(
		(size_t)gram_case->columns / WORD_BITS + 1u, sizeof(uint32_t));
	double *const a =
		calloc((size_t)gram_case->rows * (size_t)gram_case->columns,
		       sizeof(double));
	double *const gram = calloc(gram_count, sizeof(double));
	double *const card_gram_values = calloc(gram_count, sizeof(double));
	char name[WHAT_BYTES];
	(void)snprintf(name, sizeof(name),
		       "ozaki %s gram of %ld rows of %d columns at b %d%s%s",
		       kind_names[gram_case->kind], gram_case->rows, width,
		       gram_case->bits,
		       gram_case->wide ? " (zeros and subnormals)" : "",
		       setting_names[gram_case->setting]);
	if (x == NULL || w13 == NULL || weights == NULL || signs == NULL ||
	    a == NULL || gram == NULL || card_gram_values == NULL) {
		expect(false, name);
	} else {
		uint64_t state = SEED_INPUTS;
		encoder_fixture_bells(SEED_WEIGHTS, 1.0f, weights,
				      (size_t)gram_case->rows);
		for (long index = 0; index < gram_case->rows * width; index++)
			x[index] = bfloat16_of(&state, gram_case->wide);
		for (long index = 0;
		     index < (long)W13_PROJECTIONS * gram_case->columns * width;
		     index++)
			w13[index] = (uint16_t)(bfloat16_of(&state, false) &
						W13_MASK);
		for (int word = 0; word <= gram_case->columns / WORD_BITS;
		     word++)
			signs[word] = (uint32_t)encoder_fixture_next(&state);
		int status = 0;
		if (down)
			status = ozaki_down_rows_reference(
				gram_case->rows, gram_case->hidden,
				gram_case->columns, x, weights, w13, DOWN_LIMIT,
				gram_case->bits, a);
		else
			for (long row = 0; row < gram_case->rows; row++)
				for (int column = 0; column < width; column++)
					a[row * width + column] =
						(double)weights[row] *
						ozaki_bf16(
							x[row * width + column]);
		if (status == 0)
			status = rotated ? ozaki_rotated_gram_reference(
						   gram_case->rows,
						   gram_case->columns, a, signs,
						   gram_case->bits, gram) :
					   ozaki_gram_reference(
						   gram_case->rows,
						   gram_case->columns, a,
						   gram_case->bits, gram);
		expect(status == 0, name);
		if (rotated_gram != NULL && rotated && !down &&
		    gram_case->columns == OZAKI_ROTATION)
			memcpy(rotated_gram, gram, sizeof(double) * gram_count);
		for (int card = 0; card < cards; card++) {
			for (size_t index = 0; index < gram_count; index++)
				card_gram_values[index] = UNTOUCHED;
			ozaki_cuda_budget(gram_case->setting == SMALL_RESIDUES ?
						  SMALL_BUDGET :
						  OZAKI_RESIDUE_BUDGET);
			ozaki_cuda_upper(gram_case->setting == UPPER_ONLY);
			const int card_status = card_gram(card, gram_case, x,
							  weights, w13, signs,
							  card_gram_values);
			ozaki_cuda_budget(OZAKI_RESIDUE_BUDGET);
			ozaki_cuda_upper(0);
			char what[WHAT_BYTES + WHAT_BYTES];
			(void)snprintf(what, sizeof(what), "%s on card %d",
				       name, card);
			expect(card_status == 0 &&
				       same_gram(card_gram_values, gram,
						 gram_case->columns,
						 gram_case->setting ==
							 UPPER_ONLY),
			       what);
		}
	}
	free(x);
	free(w13);
	free(weights);
	free(signs);
	free(a);
	free(gram);
	free(card_gram_values);
}

/* the factor of H (positive: H plus 4 I; not: one diagonal entry made negative, no ridge) on the CPU and the cards */
static void factor_case(int cards, double *hessian, bool positive)
{
	static float factor[OZAKI_ROTATION * OZAKI_ROTATION],
		card_factor[OZAKI_ROTATION * OZAKI_ROTATION];
	static float blocks[OZAKI_ROTATION * OZAKI_FACTOR_BLOCK],
		card_blocks[OZAKI_ROTATION * OZAKI_FACTOR_BLOCK];
	const long last = OZAKI_ROTATION - NOT_POSITIVE_FROM_LAST;
	for (long i = 0; i < OZAKI_ROTATION; i++)
		hessian[i * OZAKI_ROTATION + i] += FACTOR_DIAGONAL_SHIFT;
	if (!positive)
		hessian[last * OZAKI_ROTATION + last] =
			-hessian[last * OZAKI_ROTATION + last] - 1.0;
	const double ridge = positive ? FACTOR_RIDGE : 0.0;
	const int status = ozaki_factor_reference(OZAKI_ROTATION, hessian,
						  ridge, OZAKI_FACTOR_BITS,
						  factor, blocks);
	expect(status == (positive ? 0 : OZAKI_NOT_POSITIVE_DEFINITE),
	       "the CPU's factor status");
	for (int card = 0; card < cards; card++) {
		char what[WHAT_BYTES];
		(void)snprintf(
			what, sizeof(what),
			"ozaki factor of the rotated gram plus 4 I%s on card %d",
			positive ? ", ridge 0.01, b 53" :
				   " less a negative pivot",
			card);
		const int card_status = ozaki_cuda_factor(
			card, OZAKI_ROTATION, hessian, ridge, OZAKI_FACTOR_BITS,
			card_factor, card_blocks);
		expect(card_status == status &&
			       (status != 0 ||
				(encoder_card_same(card_factor, factor,
						   sizeof(factor)) &&
				 encoder_card_same(card_blocks, blocks,
						   sizeof(blocks)))),
		       what);
	}
}

int main(void)
{
	static double rotated_gram[OZAKI_ROTATION * OZAKI_ROTATION],
		hessian[OZAKI_ROTATION * OZAKI_ROTATION];
	const int cards = encoder_card_count();
	if (cards == 0)
		return 1;
	for (uint32_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++)
		run_case(cards, &cases[index], rotated_gram);
	memcpy(hessian, rotated_gram, sizeof(hessian));
	factor_case(cards, hessian, true);
	memcpy(hessian, rotated_gram, sizeof(hessian));
	factor_case(cards, hessian, false);
	(void)printf("ozaki_gram_card_test: %d cards, %u failed\n", cards,
		     failures);
	return failures == 0 ? 0 : 1;
}
