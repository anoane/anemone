/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_ldlq_reference.c: block LDLQ over the EXL3 tile encoder on the CPU (exl3_ldlq_reference.h): the searches are
 * exl3_encode_reference's, the feedback fp32 in a fixed order (a target less the sum of its row's 16 errors times
 * their factors, each product and sum one fused multiply-add from 0, inputs in order), so the cards give these states.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "exl3_encode_reference.h"
#include "exl3_ldlq_reference.h"

/* block's targets in ring order from the moved values: tile = row / 16 over every matrix's rows */
static void ring_targets(const float *moved, long tiles, int columns, int block,
			 float *targets)
{
	for (long tile = 0; tile < tiles; tile++)
		for (int position = 0; position < EXL3_TILE_VALUES; position++)
			targets[tile * EXL3_TILE_VALUES + position] =
				moved[(tile * EXL3_TILE_SIDE +
				       exl3_ring_output(position)) *
					      columns +
				      (long)EXL3_TILE_SIDE * block +
				      exl3_ring_input(position)];
}

/* the found values less V: errors [rows of every matrix][16] */
static void block_errors(const float *found, const float *values, long tiles,
			 int columns, int block, float *errors)
{
	for (long tile = 0; tile < tiles; tile++)
		for (int position = 0; position < EXL3_TILE_VALUES;
		     position++) {
			const long row = tile * EXL3_TILE_SIDE +
					 exl3_ring_output(position);
			const int input = exl3_ring_input(position);
			errors[row * EXL3_TILE_SIDE + input] =
				found[tile * EXL3_TILE_VALUES + position] -
				values[row * columns +
				       (long)EXL3_TILE_SIDE * block + input];
		}
}

/* the later blocks' moved values less the errors times M's 16 rows of this block */
static void feedback(float *moved, const float *errors, const float *factors,
		     int matrices, int rows, int columns, int block)
{
	const long factor_values = (long)columns * columns;
	for (long row = 0; row < (long)matrices * rows; row++) {
		const float *const factor =
			factors + row / rows * factor_values +
			(long)EXL3_TILE_SIDE * block * columns;
		for (int column = EXL3_TILE_SIDE * (block + 1);
		     column < columns; column++) {
			float sum = 0.0f;
			for (int input = 0; input < EXL3_TILE_SIDE; input++)
				sum = fmaf(
					errors[row * EXL3_TILE_SIDE + input],
					factor[(long)input * columns + column],
					sum);
			moved[row * columns + column] -= sum;
		}
	}
}

int exl3_ldlq_reference(int bits, int matrices, int rows, int columns,
			const float *values, const float *factors,
			uint16_t *states)
{
	if (matrices < 1 || rows < 1 || columns < 1 ||
	    rows % EXL3_TILE_SIDE != 0 || columns % EXL3_TILE_SIDE != 0)
		return -1;
	const int row_tiles = rows / EXL3_TILE_SIDE,
		  blocks = columns / EXL3_TILE_SIDE;
	const long tiles = (long)matrices * row_tiles;
	const size_t matrix_bytes = (size_t)matrices * (size_t)rows *
				    (size_t)columns * sizeof(float),
		     tile_bytes = (size_t)tiles * EXL3_TILE_VALUES;
	float *const moved = malloc(matrix_bytes),
		     *const targets = malloc(tile_bytes * sizeof(float)),
		     *const found = malloc(tile_bytes * sizeof(float)),
		     *const errors = calloc(tile_bytes, sizeof(float));
	uint16_t *const block_states = malloc(tile_bytes * sizeof(uint16_t));
	int status = -1;
	if (moved && targets && found && errors && block_states) {
		memcpy(moved, values, matrix_bytes);
		status = 0;
		for (int block = 0; block < blocks && status == 0; block++) {
			ring_targets(moved, tiles, columns, block, targets);
			status = exl3_encode_reference(bits, EXL3_ENCODE_MUL1,
						       EXL3_ENCODE_EXACT, tiles,
						       targets, block_states,
						       found, NULL);
			if (status != 0)
				break;
			for (int matrix = 0; matrix < matrices; matrix++)
				memcpy(states +
					       ((long)matrix * blocks + block) *
						       row_tiles *
						       EXL3_TILE_VALUES,
				       block_states + (long)matrix * row_tiles *
							      EXL3_TILE_VALUES,
				       (size_t)row_tiles * EXL3_TILE_VALUES *
					       sizeof(uint16_t));
			block_errors(found, values, tiles, columns, block,
				     errors);
			feedback(moved, errors, factors, matrices, rows,
				 columns, block);
		}
	}
	free(moved);
	free(targets);
	free(found);
	free(errors);
	free(block_states);
	return status;
}
