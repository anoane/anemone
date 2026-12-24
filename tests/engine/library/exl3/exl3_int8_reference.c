/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "exl3_int8_reference.h"

#include "exl3_reference.h"
#include "support/test_numerics.h"

#define TILE 16u
#define TILE_VALUES 256u
#define STATE_BITS 16u
#define STATE_MASK 0xFFFFu
#define WORD_BITS 32u
#define TWO_WORDS_BITS 64u
#define WORD_BYTES 4u
#define BYTE_BITS 8u
#define BYTE_MASK 0xFFu
#define TILE_WORDS_MOST 64u /* K8 */
#define WHOLE_WIDTH_MOST 8u
#define HALF_WIDTH_SCALE 16u
#define MUL1_MULTIPLIER 0x83DCD12Du
#define CODE_ROUND 2u
#define CODE_STEPS 4u
#define HADAMARD 128u
#define LARGEST_BYTE 127.0
#define SECOND_PLANE 254
#define DOWN 2u
#define GATE_FLOOR (-700.0)
#define ONES_TWICE \
	6755399441055744.0 /* 1.5 x 2^52: a sum with it is an integer, ties to the even one */

static double nearest(double value)
{
	return (value + ONES_TWICE) - ONES_TWICE;
}

static uint8_t code_of_state(uint32_t state)
{
	const uint32_t hashed = state * MUL1_MULTIPLIER;
	uint32_t sum = CODE_ROUND;
	for (uint32_t shift = 0; shift < WORD_BITS; shift += BYTE_BITS)
		sum += (hashed >> shift) & BYTE_MASK;
	return (uint8_t)(sum / CODE_STEPS);
}

void test_exl3_int8_codes(const unsigned char *tiles, uint32_t inputs,
			  uint32_t outputs, uint32_t stored_width,
			  uint8_t *codes_out)
{
	/* the first ring bit of each weight's state, by the weight's ring position */
	uint32_t first_bit[TILE_VALUES], ring_bits = 0;
	for (uint32_t position = 0; position < TILE_VALUES; position++) {
		ring_bits += stored_width <= WHOLE_WIDTH_MOST ?
				     stored_width :
				     stored_width / HALF_WIDTH_SCALE +
					     (position & 1u);
		first_bit[position] = ring_bits;
	}
	uint32_t place[TILE][TILE];
	for (uint32_t input = 0; input < TILE; input++)
		for (uint32_t output = 0; output < TILE; output++)
			place[input][output] =
				(first_bit[test_exl3_position(input, output)] +
				 ring_bits - STATE_BITS) %
				ring_bits;
	const uint32_t words = ring_bits / WORD_BITS;
	const uint32_t tiles_out = outputs / TILE;
	for (uint32_t tile = 0; tile < inputs / TILE * tiles_out; tile++) {
		const unsigned char *const bytes =
			tiles + (uint64_t)tile * words * WORD_BYTES;
		uint32_t word[TILE_WORDS_MOST + 1u];
		for (uint32_t index = 0; index < words; index++) {
			word[index] = 0;
			for (uint32_t byte = 0; byte < WORD_BYTES; byte++)
				word[index] |=
					(uint32_t)
						bytes[index * WORD_BYTES + byte]
					<< (byte * BYTE_BITS);
		}
		word[words] = word[0];
		const uint32_t first_input = tile / tiles_out * TILE,
			       first_output = tile % tiles_out * TILE;
		for (uint32_t input = 0; input < TILE; input++)
			for (uint32_t output = 0; output < TILE; output++) {
				const uint32_t bit = place[input][output];
				const uint64_t two =
					(uint64_t)word[bit / WORD_BITS]
						<< WORD_BITS |
					word[bit / WORD_BITS + 1u];
				const uint32_t state =
					(uint32_t)(two >> (TWO_WORDS_BITS -
							   STATE_BITS -
							   bit % WORD_BITS)) &
					STATE_MASK;
				const uint64_t row = first_output + output;
				codes_out[row * inputs + first_input + input] =
					code_of_state(state);
			}
	}
}

/* the Hadamard matrix of order 128, a block at a time, over the root of 128 */
static void rotate(double *values, uint32_t count)
{
	const double scale = 1.0 / test_square_root((double)HADAMARD);
	for (uint32_t block = 0; block < count; block += HADAMARD) {
		double *const v = values + block;
		for (uint32_t distance = 1; distance < HADAMARD;
		     distance += distance)
			for (uint32_t index = 0; index < HADAMARD; index++) {
				if ((index & distance) != 0)
					continue;
				const double low = v[index],
					     high = v[index + distance];
				v[index] = low + high;
				v[index + distance] = low - high;
			}
		for (uint32_t index = 0; index < HADAMARD; index++)
			v[index] *= scale;
	}
}

static int32_t plane_sum(const uint8_t *codes, const int8_t *plane,
			 uint32_t inputs)
{
	int32_t total = 0;
	for (uint32_t block = 0; block < inputs; block += HADAMARD) {
		int32_t sum = 0;
		for (uint32_t index = 0; index < HADAMARD; index++)
			sum += (int32_t)codes[block + index] *
			       (int32_t)plane[block + index];
		total += sum;
	}
	return total;
}

void test_exl3_int8_product(const struct test_exl3_int8_matrix *matrix,
			    const double *input, double *output)
{
	double value[TEST_EXL3_INT8_MOST_INPUTS] = { 0.0 };
	int8_t first[TEST_EXL3_INT8_MOST_INPUTS] = { 0 },
	       second[TEST_EXL3_INT8_MOST_INPUTS] = { 0 };
	for (uint32_t index = 0; index < matrix->inputs; index++)
		value[index] = input[index] *
			       test_half_value(matrix->input_scales[index]);
	rotate(value, matrix->inputs);
	double largest = 0.0;
	for (uint32_t index = 0; index < matrix->inputs; index++) {
		const double magnitude = value[index] < 0.0 ? -value[index] :
							      value[index];
		largest = magnitude > largest ? magnitude : largest;
	}
	int64_t total = 0;
	for (uint32_t index = 0; index < matrix->inputs; index++) {
		const double scaled =
			largest == 0.0 ? 0.0 :
					 LARGEST_BYTE * value[index] / largest;
		const double whole = nearest(scaled);
		first[index] = (int8_t)whole;
		second[index] = (int8_t)nearest((double)SECOND_PLANE *
						(scaled - whole));
		total += SECOND_PLANE * (int64_t)first[index] + second[index];
	}
	const double step = largest / (LARGEST_BYTE * (double)SECOND_PLANE) *
			    TEST_EXL3_INT8_SCALE;
	for (uint32_t index = 0; index < matrix->outputs; index++) {
		const uint8_t *const codes =
			matrix->codes + (uint64_t)index * matrix->inputs;
		const int64_t sum =
			SECOND_PLANE * (int64_t)plane_sum(codes, first,
							  matrix->inputs) +
			plane_sum(codes, second, matrix->inputs);
		output[index] =
			((double)sum - TEST_EXL3_INT8_CENTRE * (double)total) *
			step;
	}
	rotate(output, matrix->outputs);
	for (uint32_t index = 0; index < matrix->outputs; index++)
		output[index] *= test_half_value(matrix->output_scales[index]);
}

double test_exl3_int8_hidden(double gate, double up, double limit)
{
	const double g = gate < limit ? gate : limit;
	const double most = up < limit ? up : limit;
	if (g < GATE_FLOOR)
		return 0.0; /* below 2^-1000 */
	return g / (1.0 + test_exponential(-g)) *
	       (most > -limit ? most : -limit);
}

void test_exl3_int8_expert(const struct test_exl3_int8_matrix *matrices,
			   const double *input, double limit,
			   double route_weight, double *output)
{
	double gate[TEST_EXL3_INT8_MOST_INPUTS] = { 0.0 },
	       up[TEST_EXL3_INT8_MOST_INPUTS] = { 0.0 },
	       down[TEST_EXL3_INT8_MOST_INPUTS] = { 0.0 };
	test_exl3_int8_product(&matrices[0], input, gate);
	test_exl3_int8_product(&matrices[1], input, up);
	for (uint32_t index = 0; index < matrices[0].outputs; index++)
		gate[index] =
			test_exl3_int8_hidden(gate[index], up[index], limit);
	test_exl3_int8_product(&matrices[DOWN], gate, down);
	for (uint32_t index = 0; index < matrices[DOWN].outputs; index++)
		output[index] += route_weight * down[index];
}
