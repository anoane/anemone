/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_int8_reference.h: the host's routed expert on a mul1 map's INT8 form (exl3_tc_entries.form EXL3_TC_FORM_I8X2,
 * --exl3_prefill_form=1), in doubles, by its definition; no kernel's layout and no order of an FP32 sum is in it.
 *   - A weight's code: u = (b + 2) / 4 rounded down, b the sum of the four bytes of its state's hash
 *     (exl3_reference.h);
 *     the weight is TEST_EXL3_INT8_SCALE x (u - TEST_EXL3_INT8_CENTRE): four of the hash sum's FP16 steps a code, and
 *     the centre that leaves the mean over the 65,536 states of the FP16 weights (exl3_int8_reference_test.c derives
 *     both from test_exl3_codebook).
 *   - A row v of a product's inputs: x times the input scales, then the Hadamard matrix of order 128 in blocks over the
 *     root of 128. With s = 127 v / (the largest magnitude of v), rounded to the even neighbour at a tie:
 *     q = round(s), q2 = round(254 (s - q)); v stands for (254 q + q2) largest / (127 x 254).
 *   - A product's output: the sum over all inputs of the weight by that value, in 64-bit integers up to the last
 *     factor; then the Hadamard matrix again and the output scales.
 *   - The expert: gate and up of the row, g = min(gate, limit), h = g / (1 + exp(-g)) x (up clamped to +-limit), then
 *     down of h; times its route weight, added to the row's outputs.
 */
#ifndef TEST_EXL3_INT8_REFERENCE_H
#define TEST_EXL3_INT8_REFERENCE_H

#include <stdint.h>

#define TEST_EXL3_INT8_SCALE 0.027069091796875
#define TEST_EXL3_INT8_CENTRE 127.692067
#define TEST_EXL3_INT8_MOST_INPUTS 5120u

/* codes_out: [outputs][inputs], of the stored tiles (exl3_storage.h) at a stored width (exl3_records.h) */
void test_exl3_int8_codes(const unsigned char *tiles, uint32_t inputs,
			  uint32_t outputs, uint32_t stored_width,
			  uint8_t *codes_out);

/* A matrix: its codes and its FP16 scales, inputs and outputs multiples of 128 */
struct test_exl3_int8_matrix {
	const uint8_t *codes;
	const uint16_t *input_scales, *output_scales;
	uint32_t inputs, outputs;
};

void test_exl3_int8_product(const struct test_exl3_int8_matrix *matrix,
			    const double *input, double *output);

/* h of a gate and an up */
double test_exl3_int8_hidden(double gate, double up, double limit);

/* matrices: gate, up, down; output: [the down's outputs], added to */
void test_exl3_int8_expert(const struct test_exl3_int8_matrix *matrices,
			   const double *input, double limit,
			   double route_weight, double *output);

#endif
