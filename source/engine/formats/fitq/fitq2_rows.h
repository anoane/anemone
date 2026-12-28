/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_rows.h: matrices of a FITQ 2.0 folder as the plain BF16 rows of an original checkpoint, for the tensors whose
 * kernels read those: the embedding, the head and the index keys' projection. Every weight is worked out in FP32 and
 * rounded once, ties to even; no activation is quantized.
 *
 * Contract:
 *   - A row of bytes u [inputs]: (u - 128) times the row's scale. With input_signs it is a row of a plain8 matrix whose
 *     inputs are rotated and whose outputs are not: H the transform of each 128 values, weight j is then
 *     scale (H (u - 128))_j sign_j, and the scale holds the transform's 1 / sqrt(128).
 *   - A matrix rotated on both sides, packed or plain8, its tiles in the file's order and next to each other: the
 *     weights are signs_out H (row scale (H values)) signs_in over cells of 128 x 128, the row scales with the unit
 *     and both transforms' 1 / 128 in them.
 */
#ifndef FITQ2_ROWS_H
#define FITQ2_ROWS_H

#include <stdint.h>

#include "common/status.h"

void fitq2_row_from_bytes(const unsigned char *bytes, uint32_t inputs,
			  float scale, const float *input_signs, uint16_t *row);

struct fitq2_rotated_matrix {
	uint32_t stored_width; /* enum exl3_fitq2_width */
	uint32_t outputs, inputs; /* whole blocks of 128 */
	const unsigned char *values;
	const float *row_scales, *output_signs, *input_signs;
};
/* The rows, bfloat16 [outputs][inputs], at rows_out. STATUS_OUT_OF_MEMORY: nothing is written. */
MUST_CHECK result_status fitq2_rows_from_matrix(
	const struct fitq2_rotated_matrix *matrix, uint16_t *rows_out);

#endif
