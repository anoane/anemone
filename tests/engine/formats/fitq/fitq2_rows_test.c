/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* fitq2_rows.h against its own formula written out in FP64: a table's rows, rows turned on their inputs, and matrices
 * turned on both sides in a packed code and in plain bytes; and a changed sign, which must show. */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/formats/fitq/fitq2_rows.h"
#include "engine/formats/weights/exl3_storage.h"

#define BLOCK 128u
#define OUTPUTS (2u * BLOCK)
#define INPUTS 384u /* three blocks */
#define TILE 16u
#define HALF_TILE (TILE / 2u)
#define CENTRE 128
#define MOST_BYTES ((size_t)OUTPUTS * (size_t)INPUTS)
#define SCALE 0x1.9p-7f
#define BFLOAT16_HALF_STEP 0x1p-8 /* half its last place, relative */
#define FLOAT_ERROR \
	0x1p-17 /* of a block's largest sum: two transforms in FP32 */
#define STEP 1103515245u
#define SHIFT 16u
#define HALF_SHIFT 16u

static int failures;

static void expect(bool condition, const char *what)
{
	(void)printf("%s: %s\n", what, condition ? "right" : "WRONG");
	failures += condition ? 0 : 1;
}

static double value_of(uint16_t half)
{
	const uint32_t bits = (uint32_t)half << HALF_SHIFT;
	float value;
	memcpy(&value, &bits, sizeof(value));
	return (double)value;
}

/* An entry of the unscaled transform */
static double entry(uint32_t row, uint32_t column)
{
	return (__builtin_popcount(row % BLOCK & column % BLOCK) & 1) != 0 ?
		       -1.0 :
		       1.0;
}

static bool near(uint16_t found, double expected, double largest)
{
	return fabs(value_of(found) - expected) <=
	       fabs(expected) * BFLOAT16_HALF_STEP + largest * FLOAT_ERROR;
}

struct matrix {
	unsigned char bytes[MOST_BYTES];
	float scales[OUTPUTS], output_signs[OUTPUTS], input_signs[INPUTS];
	double values[OUTPUTS]
		     [INPUTS]; /* as the file has them, less their centre */
	double half[OUTPUTS][INPUTS];
	uint16_t rows[OUTPUTS][INPUTS];
};

static void rows_checked(struct matrix *matrix, const char *what)
{
	uint32_t wrong_table = 0, wrong_turned = 0;
	for (uint32_t row = 0; row < OUTPUTS; row++) {
		const unsigned char *const bytes =
			&matrix->bytes[row * (size_t)INPUTS];
		uint16_t table[INPUTS], turned[INPUTS];
		fitq2_row_from_bytes(bytes, INPUTS, SCALE, NULL, table);
		fitq2_row_from_bytes(bytes, INPUTS, SCALE, matrix->input_signs,
				     turned);
		for (uint32_t input = 0; input < INPUTS; input++) {
			double sum = 0.0;
			for (uint32_t at = 0; at < BLOCK; at++)
				sum += entry(input, at) *
				       (double)((int)bytes[input / BLOCK * BLOCK +
							   at] -
						CENTRE);
			wrong_table += !near(
				table[input],
				(double)SCALE * ((int)bytes[input] - CENTRE),
				0.0);
			wrong_turned += !near(
				turned[input],
				sum * (double)SCALE *
					(double)matrix->input_signs[input],
				0.0);
		}
	}
	expect(wrong_table == 0 && wrong_turned == 0, what);
}

/* The rotated matrix's rows that lie off the formula */
static uint32_t wrong_rows(struct matrix *matrix, uint32_t stored_width)
{
	const struct fitq2_rotated_matrix rotated = {
		.stored_width = stored_width,
		.outputs = OUTPUTS,
		.inputs = INPUTS,
		.values = matrix->bytes,
		.row_scales = matrix->scales,
		.output_signs = matrix->output_signs,
		.input_signs = matrix->input_signs
	};
	if (fitq2_rows_from_matrix(&rotated, matrix->rows[0]) != STATUS_OK)
		return OUTPUTS;
	double largest = 0.0;
	for (uint32_t row = 0; row < OUTPUTS; row++)
		for (uint32_t input = 0; input < INPUTS; input++) {
			double sum = 0.0;
			for (uint32_t at = 0; at < BLOCK; at++)
				sum += entry(input, at) *
				       matrix->values[row][input / BLOCK * BLOCK +
							   at];
			matrix->half[row][input] =
				sum * (double)matrix->scales[row];
			largest = fmax(largest, fabs(matrix->half[row][input]));
		}
	uint32_t wrong = 0;
	for (uint32_t row = 0; row < OUTPUTS; row++) {
		bool is_right = true;
		for (uint32_t input = 0; input < INPUTS; input++) {
			double sum = 0.0;
			for (uint32_t at = 0; at < BLOCK; at++)
				sum += entry(row, at) *
				       matrix->half[row / BLOCK * BLOCK + at]
						   [input];
			is_right =
				is_right &&
				near(matrix->rows[row][input],
				     sum * (double)matrix->output_signs[row] *
					     (double)matrix->input_signs[input],
				     largest * BLOCK);
		}
		wrong += is_right ? 0 : 1u;
	}
	return wrong;
}

static void matrix_checked(struct matrix *matrix, uint32_t stored_width,
			   const char *what)
{
	expect(wrong_rows(matrix, stored_width) == 0, what);
	const float sign = matrix->output_signs[1];
	uint16_t kept[INPUTS];
	memcpy(kept, matrix->rows[1], sizeof(kept));
	matrix->output_signs[1] = -sign;
	(void)wrong_rows(matrix, stored_width);
	expect(memcmp(kept, matrix->rows[1], sizeof(kept)) != 0,
	       "a changed output sign shows");
	matrix->output_signs[1] = sign;
}

int main(void)
{
	static struct matrix matrix;
	uint32_t state = 1u;
	for (size_t at = 0; at < MOST_BYTES; at++) {
		state = state * STEP + 1u;
		matrix.bytes[at] = (unsigned char)(state >> SHIFT);
	}
	for (uint32_t row = 0; row < OUTPUTS; row++) {
		matrix.scales[row] = SCALE * (float)(row % TILE + 1u);
		matrix.output_signs[row] =
			row % (TILE + 1u) < HALF_TILE ? -1.0f : 1.0f;
	}
	for (uint32_t input = 0; input < INPUTS; input++)
		matrix.input_signs[input] =
			input % (TILE - 1u) < HALF_TILE ? 1.0f : -1.0f;
	rows_checked(&matrix, "rows of bytes");
	for (uint32_t row = 0; row < OUTPUTS; row++)
		for (uint32_t input = 0; input < INPUTS; input++)
			matrix.values[row][input] =
				(int)matrix.bytes[(size_t)row * INPUTS + input] -
				CENTRE;
	matrix_checked(&matrix, EXL3_FITQ2_PLAIN8, "a matrix of plain bytes");

	/* the file's tiles of a code: of an input tile every output tile, a tile's values by output then input */
	const uint32_t width = EXL3_FITQ2_FQ0P5 + (uint32_t)FITQ2_FQ2P5,
		       words = exl3_tile_words(EXL3_CODEBOOK_FITQ2, width);
	for (uint32_t input = 0; input < INPUTS / TILE; input++)
		for (uint32_t output = 0; output < OUTPUTS / TILE; output++) {
			uint32_t tile[FITQ2_MOST_TILE_WORDS];
			uint8_t q[FITQ2_TILE_VALUES];
			memcpy(tile,
			       matrix.bytes +
				       ((size_t)input * (OUTPUTS / TILE) +
					output) *
					       words * sizeof(*tile),
			       words * sizeof(*tile));
			fitq2_decode_tile((uint32_t)FITQ2_FQ2P5, tile, q);
			for (uint32_t at = 0; at < FITQ2_TILE_VALUES; at++)
				matrix.values[output * TILE + at / TILE]
					     [input * TILE + at % TILE] =
					(double)fitq2_rotated_weight(
						(uint32_t)FITQ2_FQ2P5, q[at],
						1.0f, 1.0f);
		}
	matrix_checked(&matrix, width, "a matrix of a packed code");
	(void)printf("fitq2_rows_test: %d failures\n", failures);
	return failures == 0 ? 0 : 1;
}
