/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* checkpoint_layout.h tile by tile against the independent layout of weight_format_reference.h: both formats, several
 * widths, unaligned buffers, and the codes that are no numbers at every place of a tile. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/formats/weights/checkpoint_layout.h"
#include "weight_format_reference.h"

#define OUTPUTS 32u /* two tiles */
#define MOST_INPUTS 448u
#define MOST_CODES (OUTPUTS * MOST_INPUTS)
#define MOST_STORED (MOST_CODES * 2u)
#define MISALIGNED 3u
#define INPUTS_PER_SCALE 32u
#define HALF_BITS 4u
#define E2M1_BITS 4u
#define E4M3_BITS 8u
#define SEED 0x9E3779B9u
#define MULTIPLIER 1664525u
#define INCREMENT 1013904223u
#define TOP_BYTE 24u
#define NO_NUMBER_SCALE 0xFFu
#define NO_NUMBER_CODE 0x7Fu
#define SIGN 0x80u
#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))

static int failures;
static uint32_t state = SEED;

static void expect(bool condition, const char *message, uint32_t input_size)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED (%u inputs): %s\n", input_size,
			      message);
		failures++;
	}
}

static uint8_t drawn(void)
{
	state = state * MULTIPLIER + INCREMENT;
	return (uint8_t)(state >> TOP_BYTE);
}

static uint8_t codes[MOST_CODES], scales[MOST_CODES], laid[MOST_STORED],
	source[MOST_CODES + MISALIGNED], made[MOST_STORED + MISALIGNED];

static void e2m1_case(uint32_t input_size)
{
	const struct matrix_shape_record shape = { .output_size = OUTPUTS,
						   .input_size = input_size,
						   .bits_per_weight =
							   E2M1_BITS };
	struct test_weight_format_sizes sizes = { 0 };
	expect(test_weight_format_sizes_of(WEIGHT_FORMAT_E2M1_SCALED, &shape,
					   &sizes) == STATUS_OK,
	       "the 4-bit sizes", input_size);
	for (uint64_t at = 0; at < sizes.weight_count; at++)
		codes[at] = drawn() >> HALF_BITS;
	for (uint64_t at = 0; at < sizes.scale_count; at++)
		scales[at] = drawn() >> 1u;
	expect(test_weight_format_lay_out(WEIGHT_FORMAT_E2M1_SCALED, &shape,
					  codes, sizes.weight_count, scales,
					  sizes.scale_count, laid,
					  sizes.stored_byte_count) == STATUS_OK,
	       "the 4-bit reference", input_size);
	/* the checkpoint's bytes: two codes each, the lower input in the low half */
	for (uint64_t at = 0; at < sizes.weight_count; at += 1u + 1u)
		source[MISALIGNED + at / (1u + 1u)] =
			(uint8_t)(codes[at] | (uint32_t)codes[at + 1u]
						      << HALF_BITS);
	const uint64_t tile = checkpoint_e2m1_codes_tile_bytes(input_size);
	for (uint32_t index = 0; index < OUTPUTS / CHECKPOINT_TILE_OUTPUTS;
	     index++)
		checkpoint_e2m1_codes_tile(made + MISALIGNED + index * tile,
					   source + MISALIGNED + index * tile,
					   input_size);
	const uint64_t code_bytes = sizes.stored_byte_count - sizes.scale_count;
	expect(memcmp(made + MISALIGNED, laid, code_bytes) == 0, "4-bit codes",
	       input_size);
	const uint64_t scale_tile =
		checkpoint_e2m1_scales_tile_bytes(input_size);
	bool is_whole = true;
	for (uint32_t index = 0; index < OUTPUTS / CHECKPOINT_TILE_OUTPUTS;
	     index++)
		is_whole = checkpoint_e2m1_scales_tile(
				   made + MISALIGNED + index * scale_tile,
				   scales + index * scale_tile, input_size) &&
			   is_whole;
	expect(is_whole && memcmp(made + MISALIGNED, laid + code_bytes,
				  sizes.scale_count) == 0,
	       "4-bit scales", input_size);
	bool is_refused = true;
	for (uint64_t at = 0; at < scale_tile; at++) {
		const uint8_t kept = scales[at];
		scales[at] = NO_NUMBER_SCALE;
		is_refused = !checkpoint_e2m1_scales_tile(made, scales,
							  input_size) &&
			     is_refused;
		scales[at] = kept;
	}
	expect(is_refused, "a scale that is no number, at every place",
	       input_size);
}

static void e4m3_case(uint32_t input_size)
{
	const struct matrix_shape_record shape = { .output_size = OUTPUTS,
						   .input_size = input_size,
						   .bits_per_weight =
							   E4M3_BITS };
	struct test_weight_format_sizes sizes = { 0 };
	expect(test_weight_format_sizes_of(WEIGHT_FORMAT_E4M3_SCALED, &shape,
					   &sizes) == STATUS_OK,
	       "the 8-bit sizes", input_size);
	for (uint64_t at = 0; at < sizes.weight_count; at++) {
		const uint8_t code = drawn();
		codes[at] = (code & NO_NUMBER_CODE) == NO_NUMBER_CODE ? 0 :
									code;
	}
	memset(scales, 0, sizes.scale_count);
	expect(test_weight_format_lay_out(WEIGHT_FORMAT_E4M3_SCALED, &shape,
					  codes, sizes.weight_count, scales,
					  sizes.scale_count, laid,
					  sizes.stored_byte_count) == STATUS_OK,
	       "the 8-bit reference", input_size);
	const uint64_t tile = checkpoint_e4m3_codes_tile_bytes(input_size);
	memcpy(source + MISALIGNED, codes, sizes.weight_count);
	bool is_whole = true;
	for (uint32_t index = 0; index < OUTPUTS / CHECKPOINT_TILE_OUTPUTS;
	     index++)
		is_whole = checkpoint_e4m3_codes_tile(
				   made + MISALIGNED + index * tile,
				   source + MISALIGNED + index * tile,
				   input_size) &&
			   is_whole;
	expect(is_whole &&
		       memcmp(made + MISALIGNED, laid, sizes.weight_count) == 0,
	       "8-bit codes", input_size);
	bool is_refused = true;
	for (uint64_t at = 0; at < tile; at++) {
		const uint8_t kept = codes[at];
		codes[at] = (uint8_t)(NO_NUMBER_CODE | (at & 1u) * SIGN);
		is_refused =
			!checkpoint_e4m3_codes_tile(made, codes, input_size) &&
			is_refused;
		codes[at] = kept;
	}
	expect(is_refused, "a code that is no number, at every place",
	       input_size);
}

int main(void)
{
	static const uint32_t e2m1_inputs[] = { 64u, 128u, 192u, MOST_INPUTS };
	static const uint32_t e4m3_inputs[] = { INPUTS_PER_SCALE, 96u, 160u,
						MOST_INPUTS };
	for (uint32_t index = 0; index < COUNT_OF(e2m1_inputs); index++)
		e2m1_case(e2m1_inputs[index]);
	for (uint32_t index = 0; index < COUNT_OF(e4m3_inputs); index++)
		e4m3_case(e4m3_inputs[index]);
	(void)printf("checkpoint_layout_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
