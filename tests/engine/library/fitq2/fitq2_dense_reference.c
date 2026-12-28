/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* fitq2_dense_reference.c: the host's dense FITQ 2.0 product (fitq2_dense_reference.h). */
#include "fitq2_dense_reference.h"

#include <math.h>
#include <stdlib.h>

#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "engine/library/fitq2/fitq2_dense_records.h"
#include "engine/library/fitq2/fitq2_math.h"

#define BLOCK FITQ2_DENSE_BLOCK
#define PLAIN8_CENTRE_X2 256
#define BFLOAT16_SHIFT 16u
/* the rows */
#define DRAWS_A_ROW 10000u
#define LEAST_BLOCK_SHIFT 30u
#define FLOOR_ROW_DIVISOR 1048576.0f /* 2^20: far under the floor */
#define PEAK 1.5f
#define LOW_BLOCKS 8u /* one in as many */

enum row_kind {
	ROW_PLAIN,
	ROW_OF_ZERO_BLOCKS,
	ROW_OF_ZEROS,
	ROW_UNDER_FLOOR,
	ROW_OF_FALLING_BLOCKS,
	ROW_OF_PEAKS,
	ROW_KINDS
};
_Static_assert(ROW_KINDS == TEST_FITQ2_DENSE_ROW_KINDS,
	       "the header counts the kinds of rows");
static float row_value(enum row_kind kind, uint32_t at, float value)
{
	const uint32_t block = at / BLOCK;
	switch (kind) {
	case ROW_OF_ZERO_BLOCKS:
		return block % ROW_KINDS == 0 ? 0.0f : value;
	case ROW_OF_ZEROS:
		return 0.0f;
	case ROW_UNDER_FLOOR:
		return (block & 1u) == 0 ? value / FLOOR_ROW_DIVISOR : value;
	case ROW_OF_FALLING_BLOCKS:
		return value / (float)(1u << block % LEAST_BLOCK_SHIFT);
	case ROW_OF_PEAKS: /* one value a block: every code is its largest */
		return at % BLOCK != block % BLOCK ?
			       0.0f :
		       block % LOW_BLOCKS == 0 ?
			       PEAK / (float)(1u << FITQ2_ROW_SHIFT) :
			       PEAK;
	case ROW_PLAIN:
	case ROW_KINDS:
	default:
		return value;
	}
}
void test_fitq2_dense_rows(uint16_t *rows, uint32_t row_count, uint32_t width,
			   uint64_t stream)
{
	for (uint32_t row = 0; row < row_count; row++) {
		uint16_t *const values = rows + (size_t)row * width;
		test_linear_values(values, width, stream * DRAWS_A_ROW + row,
				   TEST_LINEAR_VALUES_PLAIN);
		for (uint32_t at = 0; at < width; at++)
			values[at] =
				(uint16_t)(fitq2_bits_of(row_value(
						   (enum row_kind)(row %
								   ROW_KINDS),
						   at,
						   fitq2_float_of(
							   (uint32_t)values[at]
							   << BFLOAT16_SHIFT))) >>
					   BFLOAT16_SHIFT);
	}
}

/* An operand row of bfloat16 values: its codes, quanta, unit and correction */
static void operand_make(const struct test_fitq2_dense_call *call,
			 const uint16_t *values, int64_t centre_x2,
			 int8_t *codes, int32_t *quanta, float *unit,
			 int64_t *correction, uint32_t *is_short)
{
	const uint32_t blocks = call->matrix->inputs / BLOCK;
	float steps[FITQ2_DENSE_MOST_INPUTS / BLOCK];
	int32_t sums[FITQ2_DENSE_MOST_INPUTS / BLOCK];
	float largest = 0.0f;
	for (uint32_t block = 0; block < blocks; block++) {
		float held[BLOCK];
		for (uint32_t at = 0; at < BLOCK; at++) {
			const uint32_t input = block * BLOCK + at;
			held[at] = fitq2_signed(
				fitq2_float_of((uint32_t)values[input]
					       << BFLOAT16_SHIFT),
				call->matrix->input_signs[input]);
		}
		fitq2_transform(held);
		steps[block] = fitq2_block_codes(held, call->step_floor,
						 codes + (size_t)block * BLOCK,
						 &sums[block]);
		largest = fmaxf(largest, steps[block]);
	}
	*unit = call->step_floor != 0.0f ? call->step_floor :
					   fitq2_unit(largest);
	*correction = 0;
	bool is_even = true;
	for (uint32_t block = 0; block < blocks; block++) {
		quanta[block] = fitq2_quantum(steps[block], *unit);
		*correction += centre_x2 * quanta[block] * sums[block];
	}
	/* halved while every quantum is even (one is not 0) */
	for (;;) {
		for (uint32_t block = 0; block < blocks; block++)
			is_even = is_even && quanta[block] % FITQ2_TWICE == 0;
		if (!is_even)
			break;
		for (uint32_t block = 0; block < blocks; block++)
			quanta[block] /= FITQ2_TWICE;
		*correction /= FITQ2_TWICE;
		*unit *= FITQ2_TWICE;
	}
	int64_t bound = 0;
	for (uint32_t at = 0; at < blocks * BLOCK; at++)
		bound += centre_x2 * quanta[at / BLOCK] * abs(codes[at]);
	*is_short = bound <= INT32_MAX;
}

/* An output from a row of weights and an operand row */
static float output_of(const uint8_t *weights, const int8_t *codes,
		       const int32_t *quanta, uint32_t inputs, float unit,
		       int64_t correction, float row_scale)
{
	int64_t total = 0;
	for (uint32_t first = 0; first < inputs; first += BLOCK) {
		int32_t sum = 0;
		for (uint32_t at = first; at < first + BLOCK; at++)
			sum += weights[at] * codes[at];
		total += (int64_t)quanta[first / BLOCK] * sum;
	}
	return fitq2_wide_output(FITQ2_TWICE * total - correction, unit,
				 row_scale);
}

bool test_fitq2_dense_run(const struct test_fitq2_dense_call *call,
			  struct test_fitq2_dense_result *result)
{
	const struct test_fitq2_matrix *const matrix = call->matrix;
	const size_t inputs = matrix->inputs, outputs = matrix->outputs,
		     blocks = inputs / BLOCK,
		     operands = (size_t)call->rows * call->segment_count,
		     run = outputs / call->segment_count;
	const int64_t centre_x2 =
		matrix->code == FITQ2_CODES ?
			PLAIN8_CENTRE_X2 :
			fitq2_code_shape(matrix->code)->centre_x2;
	*result = (struct test_fitq2_dense_result){
		.codes = calloc(operands, inputs),
		.quanta = calloc(operands * blocks, sizeof(int32_t)),
		.corrections = calloc(operands, sizeof(int64_t)),
		.units = calloc(operands, sizeof(float)),
		.is_short = calloc(operands, sizeof(uint32_t)),
		.outputs = calloc(call->rows * outputs, sizeof(float))
	};
	if (result->codes == NULL || result->quanta == NULL ||
	    result->corrections == NULL || result->units == NULL ||
	    result->is_short == NULL || result->outputs == NULL) {
		test_fitq2_dense_free(result);
		return false;
	}
	for (size_t segment = 0; segment < call->segment_count; segment++)
		for (size_t row = 0; row < call->rows; row++) {
			const size_t own = segment * call->rows + row;
			operand_make(call,
				     call->values + (row * call->segment_count +
						     segment) *
							    inputs,
				     centre_x2, result->codes + own * inputs,
				     result->quanta + own * blocks,
				     &result->units[own],
				     &result->corrections[own],
				     &result->is_short[own]);
			for (size_t output = segment * run;
			     output < (segment + 1u) * run; output++)
				result->outputs[row * outputs + output] =
					output_of(matrix->values +
							  output * inputs,
						  result->codes + own * inputs,
						  result->quanta + own * blocks,
						  matrix->inputs,
						  result->units[own],
						  result->corrections[own],
						  matrix->row_scales[output]);
		}
	for (size_t row = 0; row < call->rows && call->is_rotated; row++) {
		float *const of = result->outputs + row * outputs;
		for (size_t first = 0; first < outputs; first += BLOCK)
			fitq2_transform(of + first);
		for (size_t output = 0; output < outputs; output++)
			of[output] = fitq2_signed(of[output],
						  matrix->output_signs[output]);
	}
	return true;
}

void test_fitq2_dense_free(struct test_fitq2_dense_result *result)
{
	free(result->codes);
	free(result->quanta);
	free(result->corrections);
	free(result->units);
	free(result->is_short);
	free(result->outputs);
	*result = (struct test_fitq2_dense_result){ 0 };
}
