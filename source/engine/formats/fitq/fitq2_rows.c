/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* fitq2_rows.c: contract in fitq2_rows.h. */
#include "fitq2_rows.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include "common/hooks.h"
#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/formats/weights/exl3_storage.h"

#define BLOCK EXL3_TRANSFORM
#define BYTE_CENTRE 128
#define HALF_SHIFT 16u
#define HALF_ROUND 0x7FFFu /* and the kept lowest bit: ties to even */

static uint16_t rounded(float value)
{
	uint32_t bits;
	memcpy(&bits, &value, sizeof(bits));
	return (uint16_t)((bits + HALF_ROUND + (bits >> HALF_SHIFT & 1u)) >>
			  HALF_SHIFT);
}

/* The transform of BLOCK values that lie stride apart, unscaled */
static void transform(float *values, size_t stride)
{
	for (uint32_t half = 1; half < BLOCK; half += half)
		for (uint32_t first = 0; first < BLOCK; first += half + half)
			for (uint32_t at = first; at < first + half; at++) {
				float *const low = &values[at * stride],
					     *const high = &values[(at + half) *
								   stride];
				const float sum = *low + *high;
				*high = *low - *high;
				*low = sum;
			}
}

void fitq2_row_from_bytes(const unsigned char *bytes, uint32_t inputs,
			  float scale, const float *input_signs, uint16_t *row)
{
	for (uint32_t first = 0; first < inputs; first += BLOCK) {
		float held[BLOCK] = { 0 };
		for (uint32_t at = 0; at < BLOCK; at++)
			held[at] = (float)((int32_t)bytes[first + at] -
					   BYTE_CENTRE);
		if (input_signs != NULL)
			transform(held, 1u);
		for (uint32_t at = 0; at < BLOCK; at++) {
			const float sign = input_signs != NULL ?
						   input_signs[first + at] :
						   1.0f;
			row[first + at] = rounded(held[at] * scale * sign);
		}
	}
}

/* The values of outputs [first, first + BLOCK), as the file has them, less their code's centre */
static void values_unpack(const struct fitq2_rotated_matrix *matrix,
			  uint32_t first, float *values)
{
	if (matrix->stored_width == EXL3_FITQ2_PLAIN8) {
		const unsigned char *const bytes =
			matrix->values + (size_t)first * matrix->inputs;
		for (size_t at = 0; at < (size_t)BLOCK * matrix->inputs; at++)
			values[at] = (float)((int32_t)bytes[at] - BYTE_CENTRE);
		return;
	}
	const uint32_t code = matrix->stored_width - EXL3_FITQ2_FQ0P5,
		       words = exl3_tile_words(EXL3_CODEBOOK_FITQ2,
					       matrix->stored_width),
		       row_tiles = matrix->outputs / FITQ2_TILE;
	for (uint32_t input = 0; input < matrix->inputs / FITQ2_TILE; input++)
		for (uint32_t output = 0; output < BLOCK / FITQ2_TILE;
		     output++) {
			uint32_t tile[FITQ2_MOST_TILE_WORDS];
			uint8_t q[FITQ2_TILE_VALUES];
			const size_t place = (size_t)input * row_tiles +
					     first / FITQ2_TILE + output;
			memcpy(tile,
			       matrix->values + place * words * sizeof(*tile),
			       words * sizeof(*tile));
			fitq2_decode_tile(code, tile, q);
			for (uint32_t at = 0; at < FITQ2_TILE_VALUES; at++)
				values[(size_t)(output * FITQ2_TILE +
						at / FITQ2_TILE) *
					       matrix->inputs +
				       (size_t)input * FITQ2_TILE +
				       at % FITQ2_TILE] =
					fitq2_rotated_weight(code, q[at], 1.0f,
							     1.0f);
		}
}

result_status fitq2_rows_from_matrix(const struct fitq2_rotated_matrix *matrix,
				     uint16_t *rows_out)
{
	const uint32_t inputs = matrix->inputs;
	float *const values =
		FAULT_POINT(fitq2_pack_memory) ?
			NULL :
			calloc((size_t)BLOCK * inputs, sizeof(*values));
	if (values == NULL)
		return STATUS_OUT_OF_MEMORY;
	for (uint32_t first = 0; first < matrix->outputs; first += BLOCK) {
		values_unpack(matrix, first, values);
		for (uint32_t output = 0; output < BLOCK; output++) {
			float *const row = &values[(size_t)output * inputs];
			for (uint32_t block = 0; block < inputs; block += BLOCK)
				transform(&row[block], 1u);
			for (uint32_t input = 0; input < inputs; input++)
				row[input] *=
					matrix->row_scales[first + output] *
					matrix->input_signs[input];
		}
		for (uint32_t input = 0; input < inputs; input++)
			transform(&values[input], inputs);
		for (uint32_t output = 0; output < BLOCK; output++)
			for (uint32_t input = 0; input < inputs; input++)
				rows_out[(size_t)(first + output) * inputs +
					 input] =
					rounded(values[(size_t)output * inputs +
						       input] *
						matrix->output_signs[first +
								     output]);
	}
	free(values);
	return STATUS_OK;
}
