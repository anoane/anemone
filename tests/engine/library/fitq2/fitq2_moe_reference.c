/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* fitq2_moe_reference.c: the host's routed experts of a FITQ 2.0 layer (fitq2_moe_reference.h). */
#include "fitq2_moe_reference.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/formats/fitq/fitq2_order.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "engine/library/fitq2/fitq2_math.h"
#include "engine/library/fitq2/fitq2_moe_records.h"

#define ROUTES_PER_ROW 6u
#define PLAIN8 FITQ2_CODES
#define PLAIN8_CENTRE_X2 256
#define TILE FITQ2_TILE
#define HALF_PLUS_ONE 0x3C00u
#define HALF_MINUS_ONE 0xBC00u
#define INPUT_SIGN_SALT 0x11u
#define OUTPUT_SIGN_SALT 0x22u
#define SCALE_SALT 0x33u
#define SCALE_STEPS 1024u
/* a row scale: (1 + k / 1024) / 2^19, near a real map's unit x s_row / 128 */
#define SCALE_DIVISOR 524288.0f
#define BFLOAT16_SHIFT 16u
#define PLANTED_BIT 0x10u
#define WORD_BITS 32u
#define ALIGNED_SIDES \
	2u /* output tiles along the codes and against them, in turn */

static uint32_t tile_words_of(uint32_t code)
{
	return exl3_tile_words(EXL3_CODEBOOK_FITQ2, code + 1u);
}

static uint64_t tiles_byte_count(const struct test_fitq2_matrix *matrix)
{
	return exl3_tiles_bytes(matrix->inputs, matrix->outputs,
				tile_words_of(matrix->code));
}

static uint16_t sign_of(uint64_t stream, uint64_t position)
{
	return test_linear_hash(stream, position) & 1u ? HALF_MINUS_ONE :
							 HALF_PLUS_ONE;
}

/* The values from the file's words, [outputs][inputs] */
static void matrix_decode(struct test_fitq2_matrix *matrix)
{
	if (matrix->code == PLAIN8) {
		memcpy(matrix->values, matrix->file,
		       (size_t)matrix->inputs * matrix->outputs);
		return;
	}
	const uint32_t words = tile_words_of(matrix->code),
		       output_tiles = matrix->outputs / TILE;
	uint32_t tile[FITQ2_MOST_TILE_WORDS];
	uint8_t values[FITQ2_TILE_VALUES];
	for (uint32_t k = 0; k < matrix->inputs / TILE; k++)
		for (uint32_t n = 0; n < output_tiles; n++) {
			memcpy(tile,
			       matrix->file + ((size_t)k * output_tiles + n) *
						      words * sizeof(uint32_t),
			       words * sizeof(uint32_t));
			fitq2_decode_tile(matrix->code, tile, values);
			for (uint32_t output = 0; output < TILE; output++)
				memcpy(matrix->values +
					       (size_t)(n * TILE + output) *
						       matrix->inputs +
					       (size_t)k * TILE,
				       values + (size_t)output * TILE, TILE);
		}
}

bool test_fitq2_matrix_make(struct test_fitq2_matrix *matrix, uint32_t inputs,
			    uint32_t outputs, uint32_t code, uint64_t stream,
			    const uint16_t *input_signs)
{
	*matrix = (struct test_fitq2_matrix){ .inputs = inputs,
					      .outputs = outputs,
					      .code = code };
	const uint64_t bytes = tiles_byte_count(matrix);
	if (bytes == 0 || inputs == 0 || outputs == 0)
		return false;
	matrix->file = malloc(bytes);
	matrix->values = malloc((size_t)inputs * outputs);
	matrix->row_scales = malloc(outputs * sizeof(float));
	matrix->output_signs = malloc(outputs * sizeof(uint16_t));
	matrix->input_signs = malloc(inputs * sizeof(uint16_t));
	if (matrix->file == NULL || matrix->values == NULL ||
	    matrix->row_scales == NULL || matrix->output_signs == NULL ||
	    matrix->input_signs == NULL) {
		test_fitq2_matrix_free(matrix);
		return false;
	}
	for (uint64_t word = 0; word < bytes / sizeof(uint32_t); word++) {
		const uint32_t bits = (uint32_t)test_linear_hash(stream, word);
		memcpy(matrix->file + word * sizeof(bits), &bits, sizeof(bits));
	}
	for (uint32_t output = 0; output < outputs; output++) {
		matrix->row_scales[output] =
			(1.0f +
			 (float)(test_linear_hash(stream ^ SCALE_SALT, output) %
				 SCALE_STEPS) /
				 (float)SCALE_STEPS) /
			SCALE_DIVISOR;
		matrix->output_signs[output] =
			sign_of(stream ^ OUTPUT_SIGN_SALT, output);
	}
	for (uint32_t input = 0; input < inputs; input++)
		matrix->input_signs[input] =
			input_signs != NULL ?
				input_signs[input] :
				sign_of(stream ^ INPUT_SIGN_SALT, input);
	matrix_decode(matrix);
	return true;
}

void test_fitq2_matrix_free(struct test_fitq2_matrix *matrix)
{
	free(matrix->file);
	free(matrix->values);
	free(matrix->row_scales);
	free(matrix->output_signs);
	free(matrix->input_signs);
	*matrix = (struct test_fitq2_matrix){ 0 };
}

void test_fitq2_matrix_plant(struct test_fitq2_matrix *matrix, uint32_t tiles)
{
	const uint64_t end = tiles_byte_count(matrix);
	for (uint64_t at = end - (uint64_t)tiles * tile_words_of(matrix->code) *
					 sizeof(uint32_t);
	     at < end; at += sizeof(uint32_t))
		matrix->file[at] ^= PLANTED_BIT;
	matrix_decode(matrix);
}

static int32_t centre_x2_of(uint32_t code)
{
	return code == PLAIN8 ? PLAIN8_CENTRE_X2 :
				fitq2_code_shape(code)->centre_x2;
}

/* Twice what a tile adds to its output `row` over the codes of its inputs, the centre taken off */
static int32_t tile_sum(uint32_t code, const uint32_t *words, uint32_t row,
			const int8_t *codes)
{
	uint8_t values[FITQ2_TILE_VALUES];
	int32_t sum = 0;
	fitq2_decode_tile(code, words, values);
	for (uint32_t input = 0; input < TILE; input++)
		sum += codes[input] *
		       ((int32_t)FITQ2_TWICE * values[row * TILE + input] -
			centre_x2_of(code));
	return sum;
}

/* The words changed bit by bit as long as sign x tile_sum grows, from the tile's own or, where they give more, from
 * words of 0: every value is 0 then, and codes of one sign reach the format's bound against them. The first round finds
 * the bits that reach the row, the others take these alone. */
static void tile_align(uint32_t code, uint32_t *words, uint32_t row,
		       const int8_t *codes, int32_t sign)
{
	static const uint32_t zeros[FITQ2_MOST_TILE_WORDS];
	if (sign * tile_sum(code, zeros, row, codes) >
	    sign * tile_sum(code, words, row, codes))
		memcpy(words, zeros, tile_words_of(code) * sizeof(uint32_t));
	uint32_t bits[FITQ2_MOST_TILE_WORDS * WORD_BITS];
	uint32_t count = tile_words_of(code) * WORD_BITS;
	for (uint32_t at = 0; at < count; at++)
		bits[at] = at;
	int32_t best = sign * tile_sum(code, words, row, codes);
	bool grows = true, is_first = true;
	while (grows) {
		uint32_t reaching = 0;
		grows = false;
		for (uint32_t at = 0; at < count; at++) {
			const uint32_t bit = bits[at];
			uint32_t *const word = &words[bit / WORD_BITS];
			*word ^= 1u << bit % WORD_BITS;
			const int32_t sum =
				sign * tile_sum(code, words, row, codes);
			if (sum != best || !is_first)
				bits[reaching++] = bit;
			if (sum > best) {
				best = sum;
				grows = true;
			} else {
				*word ^= 1u << bit % WORD_BITS;
			}
		}
		count = reaching;
		is_first = false;
	}
}

void test_fitq2_matrix_align(struct test_fitq2_matrix *matrix, uint32_t row,
			     const int8_t *codes)
{
	const uint32_t words = tile_words_of(matrix->code),
		       output_tiles = matrix->outputs / TILE;
	for (uint32_t n = 0; n < output_tiles && matrix->code == PLAIN8; n++) {
		unsigned char *const weights =
			matrix->file +
			(size_t)(n * TILE + row) * matrix->inputs;
		for (uint32_t input = 0; input < matrix->inputs; input++)
			weights[input] =
				(codes[input] > 0) == (n % ALIGNED_SIDES == 0) ?
					UINT8_MAX :
					0;
	}
	for (uint32_t k = 0;
	     k < matrix->inputs / TILE && matrix->code != PLAIN8; k++) {
		const size_t tile_bytes = words * sizeof(uint32_t);
		unsigned char *const tiles =
			matrix->file + (size_t)k * output_tiles * tile_bytes;
		for (uint32_t side = 0; side < ALIGNED_SIDES; side++) {
			uint32_t tile[FITQ2_MOST_TILE_WORDS] = { 0 };
			memcpy(tile, tiles + side * tile_bytes, tile_bytes);
			tile_align(matrix->code, tile, row,
				   codes + (size_t)k * TILE,
				   side == 0 ? 1 : -1);
			for (uint32_t n = side; n < output_tiles;
			     n += ALIGNED_SIDES)
				memcpy(tiles + n * tile_bytes, tile,
				       tile_bytes);
		}
	}
	matrix_decode(matrix);
}

void test_fitq2_matrix_weights(struct test_fitq2_matrix *matrix,
			       const struct test_fitq2_matrix *from)
{
	memcpy(matrix->file, from->file, tiles_byte_count(matrix));
	matrix_decode(matrix);
}

void test_fitq2_matrix_level(struct test_fitq2_matrix *matrix,
			     const int8_t *codes)
{
	for (uint32_t output = 0; output < matrix->outputs; output++) {
		unsigned char *const weights =
			matrix->file + (size_t)output * matrix->inputs;
		for (uint32_t input = 0; input < matrix->inputs; input++)
			weights[input] = codes[input] > 0 ? UINT8_MAX : 0;
		matrix->row_scales[output] = matrix->row_scales[0];
		matrix->output_signs[output] = HALF_PLUS_ONE;
	}
	matrix_decode(matrix);
}

uint64_t test_fitq2_card_bytes(const struct test_fitq2_matrix *matrix)
{
	return tiles_byte_count(matrix) +
	       matrix->outputs * (sizeof(float) + sizeof(uint16_t)) +
	       matrix->inputs * sizeof(uint16_t);
}

void test_fitq2_matrix_to_card(const struct test_fitq2_matrix *matrix,
			       unsigned char *card)
{
	const struct fitq2_file_matrix file = {
		.stored_width = matrix->code + 1u,
		.row_bytes = matrix->code == PLAIN8 ?
				     matrix->inputs :
				     matrix->outputs / TILE *
					     tile_words_of(matrix->code) *
					     (uint32_t)sizeof(uint32_t)
	};
	const uint64_t tiles = tiles_byte_count(matrix),
		       cells = matrix->outputs / FITQ2_BLOCK;
	for (uint32_t cell = 0; cell < cells; cell++)
		fitq2_cells_from_file(&file, matrix->file, cell,
				      matrix->inputs / FITQ2_BLOCK,
				      card + tiles / cells * cell);
	unsigned char *next = card + tiles;
	memcpy(next, matrix->row_scales, matrix->outputs * sizeof(float));
	next += matrix->outputs * sizeof(float);
	memcpy(next, matrix->output_signs, matrix->outputs * sizeof(uint16_t));
	next += matrix->outputs * sizeof(uint16_t);
	memcpy(next, matrix->input_signs, matrix->inputs * sizeof(uint16_t));
}

/* An operand: values times signs, a block at a time */
static void operand_make(const float *values, const uint16_t *signs,
			 uint32_t inputs, float floor, int8_t *codes,
			 float *steps, int32_t *sums)
{
	float block[FITQ2_BLOCK];
	for (uint32_t first = 0; first < inputs; first += FITQ2_BLOCK) {
		for (uint32_t at = 0; at < FITQ2_BLOCK; at++)
			block[at] = fitq2_signed(values[first + at],
						 signs[first + at]);
		fitq2_transform(block);
		steps[first / FITQ2_BLOCK] =
			fitq2_block_codes(block, floor, codes + first,
					  &sums[first / FITQ2_BLOCK]);
	}
}

/* A matrix times an operand, as the product writes it; the answer is the largest magnitude of a sum */
static int64_t product(const struct test_fitq2_matrix *matrix,
		       const int8_t *codes, const float *steps,
		       const int32_t *sums, float floor, float *outputs)
{
	int64_t largest_sum = 0;
	const uint32_t blocks = matrix->inputs / FITQ2_BLOCK;
	const int64_t centre_x2 = centre_x2_of(matrix->code);
	float largest = 0.0f;
	for (uint32_t block = 0; block < blocks; block++)
		largest = fmaxf(largest, steps[block]);
	const float unit = floor != 0.0f ? floor : fitq2_unit(largest);
	for (uint32_t output = 0; output < matrix->outputs; output++) {
		const uint8_t *const values =
			matrix->values + (size_t)output * matrix->inputs;
		int64_t total = 0;
		for (uint32_t block = 0; block < blocks; block++) {
			int32_t sum = 0;
			for (uint32_t at = block * FITQ2_BLOCK;
			     at < (block + 1u) * FITQ2_BLOCK; at++)
				sum += values[at] * codes[at];
			total += (int64_t)fitq2_quantum(steps[block], unit) *
				 (FITQ2_TWICE * (int64_t)sum -
				  centre_x2 * sums[block]);
		}
		outputs[output] = fitq2_wide_output(total, unit,
						    matrix->row_scales[output]);
		const int64_t magnitude = total < 0 ? -total : total;
		if (magnitude > largest_sum)
			largest_sum = magnitude;
	}
	return largest_sum;
}
static void keep_largest(int64_t *largest, int64_t sum)
{
	if (sum > *largest)
		*largest = sum;
}
/* The outputs transformed, their signs applied */
static void outputs_finish(const struct test_fitq2_matrix *matrix,
			   float *outputs)
{
	for (uint32_t first = 0; first < matrix->outputs; first += FITQ2_BLOCK)
		fitq2_transform(outputs + first);
	for (uint32_t output = 0; output < matrix->outputs; output++)
		outputs[output] = fitq2_signed(outputs[output],
					       matrix->output_signs[output]);
}

void test_fitq2_row_codes(const uint16_t *hidden, const uint16_t *signs,
			  uint32_t size, float floor, int8_t *codes_out)
{
	float values[FITQ2_BLOCK], step;
	int32_t sum;
	for (uint32_t first = 0; first < size; first += FITQ2_BLOCK) {
		for (uint32_t at = 0; at < FITQ2_BLOCK; at++)
			values[at] = fitq2_float_of((uint32_t)hidden[first + at]
						    << BFLOAT16_SHIFT);
		operand_make(values, signs + first, FITQ2_BLOCK, floor,
			     codes_out + first, &step, &sum);
	}
}

bool test_fitq2_moe_run(const struct test_fitq2_call *call,
			struct test_fitq2_result *result)
{
	const size_t rows = call->rows, places = call->pair_count,
		     hidden = call->hidden_size, inner = call->inner;
	*result = (struct test_fitq2_result){
		.row_codes = calloc(rows, hidden),
		.place_codes = calloc(places + 1u, inner),
		.row_steps =
			calloc(rows * (hidden / FITQ2_BLOCK), sizeof(float)),
		.place_steps = calloc((places + 1u) * (inner / FITQ2_BLOCK),
				      sizeof(float)),
		.row_code_sums =
			calloc(rows * (hidden / FITQ2_BLOCK), sizeof(int32_t)),
		.place_code_sums = calloc((places + 1u) * (inner / FITQ2_BLOCK),
					  sizeof(int32_t)),
		.down_outputs = calloc((places + 1u) * hidden, sizeof(float)),
		.row_sums = calloc(rows * hidden, sizeof(float))
	};
	float *const values = malloc(hidden * sizeof(float)),
		     *const gate = malloc(inner * sizeof(float)),
		     *const up = malloc(inner * sizeof(float));
	uint32_t *const place_of =
		malloc(rows * ROUTES_PER_ROW * sizeof(uint32_t));
	const bool has_room =
		result->row_codes != NULL && result->place_codes != NULL &&
		result->row_steps != NULL && result->place_steps != NULL &&
		result->row_code_sums != NULL &&
		result->place_code_sums != NULL &&
		result->down_outputs != NULL && result->row_sums != NULL &&
		values != NULL && gate != NULL && up != NULL &&
		place_of != NULL;
	if (!has_room) {
		free(values);
		free(gate);
		free(up);
		free(place_of);
		test_fitq2_result_free(result);
		return false;
	}
	for (size_t row = 0; row < rows; row++) {
		for (size_t at = 0; at < hidden; at++)
			values[at] = fitq2_float_of(
				(uint32_t)call->hidden[row * hidden + at]
				<< BFLOAT16_SHIFT);
		/* every gate's and up's input signs are the layer's */
		operand_make(values, call->experts[0][0].input_signs,
			     call->hidden_size, call->step_floor,
			     result->row_codes + row * hidden,
			     result->row_steps + row * (hidden / FITQ2_BLOCK),
			     result->row_code_sums +
				     row * (hidden / FITQ2_BLOCK));
	}
	for (size_t at = 0; at < rows * ROUTES_PER_ROW; at++)
		place_of[at] = UINT32_MAX;
	for (size_t place = 0; place < places; place++) {
		const struct test_fitq2_pair *const pair = &call->pairs[place];
		const struct test_fitq2_matrix *const expert =
			call->experts[pair->expert];
		const size_t row = pair->row;
		place_of[row * ROUTES_PER_ROW + pair->slot] = (uint32_t)place;
		for (uint32_t side = 0; side < TEST_FITQ2_DOWN; side++) {
			float *const outputs = side == 0 ? gate : up;
			keep_largest(
				&result->largest_gate_up_sums[expert[side].code],
				product(&expert[side],
					result->row_codes + row * hidden,
					result->row_steps +
						row * (hidden / FITQ2_BLOCK),
					result->row_code_sums +
						row * (hidden / FITQ2_BLOCK),
					call->step_floor, outputs));
			outputs_finish(&expert[side], outputs);
		}
		for (size_t at = 0; at < inner; at++)
			gate[at] = fitq2_hidden(gate[at], up[at],
						call->activation_limit);
		int8_t *const codes = result->place_codes + place * inner;
		float *const steps =
			result->place_steps + place * (inner / FITQ2_BLOCK);
		int32_t *const sums =
			result->place_code_sums + place * (inner / FITQ2_BLOCK);
		operand_make(gate, expert[TEST_FITQ2_DOWN].input_signs,
			     call->inner, 0.0f, codes, steps, sums);
		keep_largest(
			&result->largest_down_sums[expert[TEST_FITQ2_DOWN].code],
			product(&expert[TEST_FITQ2_DOWN], codes, steps, sums,
				0.0f, result->down_outputs + place * hidden));
	}
	for (size_t at = 0; at < rows * ROUTES_PER_ROW; at++) {
		if (place_of[at] == UINT32_MAX)
			continue;
		float *const sums =
			result->row_sums + at / ROUTES_PER_ROW * hidden;
		const struct test_fitq2_pair *const pair =
			&call->pairs[place_of[at]];
		memcpy(values, result->down_outputs + place_of[at] * hidden,
		       hidden * sizeof(float));
		outputs_finish(&call->experts[pair->expert][TEST_FITQ2_DOWN],
			       values);
		for (size_t output = 0; output < hidden; output++)
			sums[output] = fitq2_row_sum(sums[output],
						     values[output],
						     pair->route_weight);
	}
	free(values);
	free(gate);
	free(up);
	free(place_of);
	return true;
}

void test_fitq2_result_free(struct test_fitq2_result *result)
{
	free(result->row_codes);
	free(result->place_codes);
	free(result->row_steps);
	free(result->place_steps);
	free(result->row_code_sums);
	free(result->place_code_sums);
	free(result->down_outputs);
	free(result->row_sums);
	*result = (struct test_fitq2_result){ 0 };
}
