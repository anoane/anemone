/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The INT8 reference itself (exl3_int8_reference.h) on the host: its scale and centre against the FP16 codebook, its
 * codes against the oracle's bit walk (exl3_reference.h) at every width of the prefill call, and its expert against
 * the same expert on the oracle's FP16 weights in doubles: the byte codes alone may part them. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "exl3_int8_reference.h"
#include "exl3_reference.h"
#include "support/test_numerics.h"

#define STATES 65536u
#define HIDDEN 512u
#define INNER 256u
#define HADAMARD 128u
#define MATRICES 3u
#define DOWN 2u
#define ROWS 8u
#define WIDTHS 3u
#define K_MOST 3u
#define BYTE_BITS 8u
#define BYTE_MASK 0xFFu
#define HASH_MULTIPLIER 0x83DCD12Du
#define CODE_ROUND 2u
#define CODE_STEPS 4u
#define HASH_SHIFTS 32u
#define HALF_ONE 0x3C00u
#define HALF_SIGN 0x8000u
#define HALF_MANTISSA 0x03FFu
#define SIGN_SHIFT 16u
#define RANDOM_FIRST UINT64_C(0x9E3779B97F4A7C15)
#define RANDOM_MULTIPLIER UINT64_C(0xBF58476D1CE4E5B9)
#define RANDOM_SHIFT 29u
#define ROW_STEPS 2001u /* a row's values: -1 to 1 */
#define ROW_CENTRE 1000.0
#define LIMIT 10.0
#define ROUTE_WEIGHT 0.75
#define CENTRE_MOST 1e-6
/* the rms of the difference over the rms of the row: three matrices of 0.76 % each, h a product of two */
#define ROUNDING_LEAST 0.005
#define ROUNDING_MOST 0.025

static int failures;

static void expect(bool holds, const char *what)
{
	if (!holds) {
		(void)printf("FAILED: %s\n", what);
		failures++;
	}
}

static uint32_t random_value(uint64_t *state)
{
	*state = (*state + RANDOM_FIRST) * RANDOM_MULTIPLIER;
	*state ^= *state >> RANDOM_SHIFT;
	return (uint32_t)(*state >> HASH_SHIFTS);
}

static uint8_t code_of(uint32_t state)
{
	uint32_t sum = CODE_ROUND;
	for (uint32_t shift = 0; shift < HASH_SHIFTS; shift += BYTE_BITS)
		sum += ((state * HASH_MULTIPLIER) >> shift) & BYTE_MASK;
	return (uint8_t)(sum / CODE_STEPS);
}

static void test_centre(void)
{
	double codes = 0.0, weights = 0.0, difference = 0.0;
	for (uint32_t state = 0; state < STATES; state++) {
		codes += code_of(state);
		weights += test_half_value(test_exl3_codebook(state));
	}
	difference = (codes - weights / TEST_EXL3_INT8_SCALE) / STATES -
		     TEST_EXL3_INT8_CENTRE;
	expect(difference < CENTRE_MOST && difference > -CENTRE_MOST,
	       "the centre is the mean code less the mean FP16 weight");
}

struct expert_store {
	unsigned char tiles[MATRICES][HIDDEN * INNER * K_MOST / BYTE_BITS];
	uint8_t codes[MATRICES][HIDDEN * INNER];
	double weights[MATRICES][HIDDEN * INNER]; /* [outputs][inputs] */
	uint16_t input_scales[MATRICES][HIDDEN],
		output_scales[MATRICES][HIDDEN];
	struct test_exl3_int8_matrix matrices[MATRICES];
};

static void rotate(double *values, uint32_t count)
{
	double turned[HADAMARD];
	for (uint32_t block = 0; block < count; block += HADAMARD) {
		for (uint32_t out = 0; out < HADAMARD; out++) {
			turned[out] = 0.0;
			for (uint32_t in = 0; in < HADAMARD; in++) {
				uint32_t odd = 0;
				for (uint32_t both = in & out; both != 0;
				     both &= both - 1u)
					odd ^= 1u;
				turned[out] += odd != 0 ? -values[block + in] :
							  values[block + in];
			}
		}
		for (uint32_t out = 0; out < HADAMARD; out++)
			values[block + out] =
				turned[out] /
				test_square_root((double)HADAMARD);
	}
}

static void exact_product(const struct expert_store *store, uint32_t matrix,
			  const double *input, double *output)
{
	const struct test_exl3_int8_matrix *const shape =
		&store->matrices[matrix];
	double value[HIDDEN] = { 0.0 };
	for (uint32_t index = 0; index < shape->inputs; index++)
		value[index] = input[index] *
			       test_half_value(shape->input_scales[index]);
	rotate(value, shape->inputs);
	for (uint32_t out = 0; out < shape->outputs; out++) {
		output[out] = 0.0;
		for (uint32_t in = 0; in < shape->inputs; in++)
			output[out] +=
				value[in] *
				store->weights[matrix][out * shape->inputs + in];
	}
	rotate(output, shape->outputs);
	for (uint32_t out = 0; out < shape->outputs; out++)
		output[out] *= test_half_value(shape->output_scales[out]);
}

static void store_fill(struct expert_store *store, uint32_t width,
		       uint64_t *random)
{
	uint32_t differing = 0;
	for (uint32_t matrix = 0; matrix < MATRICES; matrix++) {
		struct test_exl3_int8_matrix *const shape =
			&store->matrices[matrix];
		*shape = (struct test_exl3_int8_matrix){
			store->codes[matrix], store->input_scales[matrix],
			store->output_scales[matrix],
			matrix == DOWN ? INNER : HIDDEN,
			matrix == DOWN ? HIDDEN : INNER
		};
		for (uint32_t byte = 0; byte < sizeof(store->tiles[matrix]);
		     byte++)
			store->tiles[matrix][byte] =
				(unsigned char)random_value(random);
		for (uint32_t index = 0; index < HIDDEN; index++) {
			const uint32_t in = random_value(random),
				       out = random_value(random);
			store->input_scales[matrix][index] =
				(uint16_t)(HALF_ONE | (in & HALF_MANTISSA) |
					   ((in >> SIGN_SHIFT & 1u) != 0 ?
						    HALF_SIGN :
						    0u));
			store->output_scales[matrix][index] =
				(uint16_t)(HALF_ONE | (out & HALF_MANTISSA) |
					   ((out >> SIGN_SHIFT & 1u) != 0 ?
						    HALF_SIGN :
						    0u));
		}
		test_exl3_int8_codes(store->tiles[matrix], shape->inputs,
				     shape->outputs, width,
				     store->codes[matrix]);
		for (uint32_t out = 0; out < shape->outputs; out++)
			for (uint32_t in = 0; in < shape->inputs; in++) {
				const uint32_t state = test_exl3_state(
					store->tiles[matrix], shape->inputs,
					shape->outputs, width, in, out);
				const uint32_t at = out * shape->inputs + in;
				store->weights[matrix][at] = test_half_value(
					test_exl3_codebook(state));
				differing += store->codes[matrix][at] !=
					     code_of(state);
			}
	}
	expect(differing == 0, "every code is its state's by the bit walk");
}

static void test_expert(uint32_t width)
{
	static struct expert_store store;
	uint64_t random = width;
	store_fill(&store, width, &random);
	double square = 0.0, error = 0.0;
	for (uint32_t row = 0; row < ROWS; row++) {
		double input[HIDDEN],
			gate[HIDDEN] = { 0.0 }, up[HIDDEN] = { 0.0 },
			down[HIDDEN] = { 0.0 }, output[HIDDEN] = { 0.0 };
		for (uint32_t index = 0; index < HIDDEN; index++)
			input[index] =
				((double)(random_value(&random) % ROW_STEPS) -
				 ROW_CENTRE) /
				(ROW_CENTRE * (double)(row + 1u));
		test_exl3_int8_expert(store.matrices, input, LIMIT,
				      ROUTE_WEIGHT, output);
		exact_product(&store, 0, input, gate);
		exact_product(&store, 1u, input, up);
		for (uint32_t index = 0; index < INNER; index++)
			gate[index] = test_exl3_int8_hidden(gate[index],
							    up[index], LIMIT);
		exact_product(&store, DOWN, gate, down);
		for (uint32_t index = 0; index < HIDDEN; index++) {
			const double exact = ROUTE_WEIGHT * down[index];
			square += exact * exact;
			error += (output[index] - exact) *
				 (output[index] - exact);
		}
	}
	const double relative = test_square_root(error / square);
	(void)printf(
		"width %u: the INT8 rows' rms from the FP16 weights' %.4f\n",
		width, relative);
	expect(relative > ROUNDING_LEAST && relative < ROUNDING_MOST,
	       "the reference's rows are the FP16 weights' within the codes' rounding");
}

int main(void)
{
	static const uint32_t widths[WIDTHS] = { 2u, 40u, 3u };
	test_centre();
	for (uint32_t index = 0; index < WIDTHS; index++)
		test_expert(widths[index]);
	(void)printf("exl3_int8_reference_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
