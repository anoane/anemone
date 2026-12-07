/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_a4nx_test: the A4NX codebook (WEIGHT_FORMAT_EXL3_A4NX, exl3_storage.h) on the host.
 *   - Known answers of the bit-walking reference (exl3_reference.h) per width: splitmix64 words (low halves, seed
 *     KAT_SEED + the stored width) of a 32 x 32 matrix, FNV-1a 64 of every weight's integer as a byte, input-major, and
 *     the first eight. The answers come from an independent decoder written from the format text alone (no code of
 *     the engine, none of the converter), which also matched this reference on 10^6 random states a width and on
 *     three published checkpoint matrices with no difference.
 *   - The kernels' decode (exl3_records.h's lane window, states and nibble sums; kernel_exl3_ring.cuh's fragment, its
 *     byte placement and FP16 subtraction emulated here) against the reference, for every lane of random tiles of
 *     each width: the four registers' eight FP16 halves are the eight weights the m16n8k16 A fragment holds.
 *   - The zero prefix: a tile of all ones gives lane 0 only the bits after the tile's start.
 *   - The format: the stored widths A4NX decodes, its bytes (mul1's at those widths), its refusals, the format's
 *     codebook, the kernels' codebook parts, and the TP shard of an A4NX matrix (the same bytes as mul1's).
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/library/exl3/exl3.h"
#include "engine/formats/exl3/exl3_format.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/formats/weights/tp_weights.h"
#include "exl3_reference.h"
#include "support/test_numerics.h"

#define KAT_SIDE 32u
#define KAT_SEED 0x5EED0000u
#define KAT_FIRST 8u
#define FNV_OFFSET UINT64_C(0xCBF29CE484222325)
#define FNV_PRIME UINT64_C(0x100000001B3)
#define SPLITMIX_INCREMENT UINT64_C(0x9E3779B97F4A7C15)
#define SPLITMIX_FIRST UINT64_C(0xBF58476D1CE4E5B9)
#define SPLITMIX_SECOND UINT64_C(0x94D049BB133111EB)
#define SPLITMIX_FIRST_SHIFT 30u
#define SPLITMIX_SECOND_SHIFT 27u
#define SPLITMIX_LAST_SHIFT 31u
#define LOW_WORD UINT64_C(0xFFFFFFFF)
#define BYTE_MASK 0xFFu
#define BYTE_BITS 8u
#define WORD_BITS 32u
#define LANES 32u
#define LANE_GROUP 4u
#define HALF_TILE 8u
#define REGISTER_HALVES 2u
#define HALF_BITS 16u
#define HALF_MASK 0xFFFFu
#define RANDOM_SIDE 128u /* random tiles of the fragment check: 64 a width */
#define RANDOM_SEED 0xA4A4A4A4u
#define TILE_WORDS_MOST 24u /* 2.0 to 3.0 bits: 16 to 24 words a tile */
#define EXPERT_HIDDEN 5120u
#define EXPERT_INNER 2304u
#define STORED_WIDTH_SCAN 300u
#define SENTINEL UINT64_C(0xBA5E)
#define SHARD_COLUMNS \
	640u /* a TP4 rank's chunk of the intermediate: whole 128-channel transforms */
#define BYTE_SELECTOR_BITS 4u
#define BYTE_SELECTOR_MASK 7u
#define PERMUTED_BYTES 4u
#define VALUE_OFFSET 15 /* a value plus 15 is its nibble sum */
#define NO_WIDTH_ZERO 0u
#define WIDTH_K4 4u
#define NO_WIDTH_NINE 9u

struct a4nx_width {
	uint32_t stored, bits_x2;
	uint64_t digest;
	int32_t first[KAT_FIRST];
	uint64_t expert_bytes; /* 2,304 x 5,120, mul1's at the width */
};

static const struct a4nx_width widths[] = {
	{ EXL3_K2,
	  EXL3_BITS_X2_K2,
	  UINT64_C(0x07cdf2e962afc047),
	  { -8, -13, 4, -1, -9, 2, 5, -6 },
	  2963968u },
	{ EXL3_K2_5,
	  EXL3_BITS_X2_K2_5,
	  UINT64_C(0x03c0efb2e8beefa8),
	  { -3, 12, 0, 1, 7, 5, 9, 3 },
	  3701248u },
	{ EXL3_K3,
	  EXL3_BITS_X2_K3,
	  UINT64_C(0x2e136916af193fc3),
	  { 1, 1, -12, 3, -9, 3, -2, 8 },
	  4438528u },
};
#define WIDTH_COUNT (sizeof(widths) / sizeof(widths[0]))

static int failures;

static void expect(bool condition, const char *what, uint32_t stored)
{
	if (!condition) {
		(void)fprintf(stderr,
			      "EXL3 A4NX failure (stored width %u): %s\n",
			      stored, what);
		failures++;
	}
}

static uint32_t splitmix_next(uint64_t *state)
{
	*state += SPLITMIX_INCREMENT;
	uint64_t mixed = *state;
	mixed = (mixed ^ (mixed >> SPLITMIX_FIRST_SHIFT)) * SPLITMIX_FIRST;
	mixed = (mixed ^ (mixed >> SPLITMIX_SECOND_SHIFT)) * SPLITMIX_SECOND;
	return (uint32_t)((mixed ^ (mixed >> SPLITMIX_LAST_SHIFT)) & LOW_WORD);
}

static uint32_t tile_words(const struct a4nx_width *width)
{
	return EXL3_TILE_VALUES * width->bits_x2 / EXL3_HALF_BITS_PER_BIT /
	       WORD_BITS;
}

static void known_answer_check(const struct a4nx_width *width)
{
	uint32_t words[(KAT_SIDE / EXL3_TILE) * (KAT_SIDE / EXL3_TILE) *
		       TILE_WORDS_MOST];
	uint64_t state = KAT_SEED + width->stored;
	const uint32_t count = (KAT_SIDE / EXL3_TILE) * (KAT_SIDE / EXL3_TILE) *
			       tile_words(width);
	for (uint32_t word = 0; word < count; word++)
		words[word] = splitmix_next(&state);
	uint64_t digest = FNV_OFFSET;
	bool first_equal = true;
	for (uint32_t input = 0; input < KAT_SIDE; input++)
		for (uint32_t output = 0; output < KAT_SIDE; output++) {
			const int32_t value = test_exl3_a4nx_integer(
				(const unsigned char *)words, KAT_SIDE,
				KAT_SIDE, width->stored, input, output);
			const uint32_t index = input * KAT_SIDE + output;
			if (index < KAT_FIRST)
				first_equal = first_equal &&
					      value == width->first[index];
			digest = (digest ^ ((uint32_t)value & BYTE_MASK)) *
				 FNV_PRIME;
		}
	expect(first_equal, "the first eight known integers", width->stored);
	expect(digest == width->digest, "the known integers' digest",
	       width->stored);
}

/* __byte_perm(x, y, selector): result byte i is byte (selector nibble i) & 7 of y:x */
static uint32_t byte_perm(uint32_t x, uint32_t y, uint32_t selector)
{
	const uint64_t both = ((uint64_t)y << WORD_BITS) | x;
	uint32_t result = 0;
	for (uint32_t byte = 0; byte < PERMUTED_BYTES; byte++) {
		const uint32_t chosen =
			(selector >> (byte * BYTE_SELECTOR_BITS)) &
			BYTE_SELECTOR_MASK;
		result |= (uint32_t)((both >> (chosen * BYTE_BITS)) & BYTE_MASK)
			  << (byte * BYTE_BITS);
	}
	return result;
}

/* __hadd2 of two FP16 pairs, each half rounded once to nearest (test_half_nearest) */
static uint32_t half_pair_sum(uint32_t first, uint32_t second)
{
	uint32_t result = 0;
	for (uint32_t half = 0; half < REGISTER_HALVES; half++) {
		const uint32_t shift = half * HALF_BITS;
		const double sum =
			test_half_value(
				(uint16_t)((first >> shift) & HALF_MASK)) +
			test_half_value(
				(uint16_t)((second >> shift) & HALF_MASK));
		result |= (uint32_t)test_half_nearest(sum) << shift;
	}
	return result;
}

/* exl3_a4nx_fragment (kernel_exl3_ring.cuh) on the host: its integer steps, its byte placement and its addition */
static void
fragment_of(uint32_t window, uint32_t bits_x2,
	    uint32_t fragment[EXL3_A4NX_LANE_STATES * REGISTER_HALVES])
{
	for (uint32_t second = 0; second < EXL3_A4NX_LANE_STATES; second++) {
		const uint32_t sums = exl3_a4nx_nibble_sums(
			exl3_a4nx_state(window, second != 0, bits_x2));
		fragment[second] =
			half_pair_sum(byte_perm(sums, EXL3_A4NX_HIGH_BYTES,
						EXL3_A4NX_LOW_VALUES),
				      EXL3_A4NX_OFFSET_PAIR);
		fragment[EXL3_A4NX_LANE_STATES + second] =
			half_pair_sum(byte_perm(sums, EXL3_A4NX_HIGH_BYTES,
						EXL3_A4NX_HIGH_VALUES),
				      EXL3_A4NX_OFFSET_PAIR);
	}
}

/* Every lane of every tile: its window as the kernels load it (two cyclic words from exl3_a4nx_lane_begin), its
 * fragment, against the reference's integers at the fragment's places */
static void fragment_check(const struct a4nx_width *width)
{
	const uint32_t words_a_tile = tile_words(width);
	const uint32_t tiles =
		(RANDOM_SIDE / EXL3_TILE) * (RANDOM_SIDE / EXL3_TILE);
	uint32_t *const words =
		malloc((size_t)tiles * words_a_tile * sizeof(*words));
	if (words == NULL) {
		failures++;
		return;
	}
	uint64_t state = RANDOM_SEED + width->stored;
	for (uint32_t word = 0; word < tiles * words_a_tile; word++)
		words[word] = splitmix_next(&state);
	bool equal = true;
	for (uint32_t tile = 0; tile < tiles; tile++) {
		const uint32_t *const ring =
			words + (size_t)tile * words_a_tile;
		const uint32_t tile_input =
			tile / (RANDOM_SIDE / EXL3_TILE) * EXL3_TILE;
		const uint32_t tile_output =
			tile % (RANDOM_SIDE / EXL3_TILE) * EXL3_TILE;
		for (uint32_t lane = 0; lane < LANES; lane++) {
			const uint32_t begin =
				exl3_a4nx_lane_begin(lane, width->bits_x2);
			const uint32_t shift = begin % WORD_BITS;
			const uint64_t packed =
				((uint64_t)ring[begin / WORD_BITS]
				 << WORD_BITS) |
				ring[(begin / WORD_BITS + 1u) % words_a_tile];
			const uint32_t window = exl3_a4nx_lane_window(
				(uint32_t)(packed >> (WORD_BITS - shift)), lane,
				width->bits_x2);
			uint32_t fragment[EXL3_A4NX_LANE_STATES *
					  REGISTER_HALVES];
			fragment_of(window, width->bits_x2, fragment);
			/* register r: output g + 8 (r % 2), inputs 2 t + 8 (r / 2) and the next, the low half first */
			for (uint32_t reg = 0;
			     reg < EXL3_A4NX_LANE_STATES * REGISTER_HALVES;
			     reg++)
				for (uint32_t half = 0; half < REGISTER_HALVES;
				     half++) {
					const uint32_t output =
						lane / LANE_GROUP +
						HALF_TILE *
							(reg % REGISTER_HALVES);
					const uint32_t input =
						lane % LANE_GROUP *
							REGISTER_HALVES +
						half +
						HALF_TILE *
							(reg / REGISTER_HALVES);
					const int32_t value =
						test_exl3_a4nx_integer(
							(const unsigned char *)
								words,
							RANDOM_SIDE,
							RANDOM_SIDE,
							width->stored,
							tile_input + input,
							tile_output + output);
					equal = equal &&
						((fragment[reg] >>
						  (half * HALF_BITS)) &
						 HALF_MASK) ==
							test_half_nearest(
								(double)value);
				}
		}
	}
	free(words);
	expect(equal,
	       "the kernels' lane windows and fragments are the reference's weights",
	       width->stored);
}

/* All ones: every state the reference walks is its L bits, but lane 0's: its first state only the step's bits, its
 * second the bits from the tile's start */
static void prefix_check(const struct a4nx_width *width)
{
	uint32_t ring[TILE_WORDS_MOST];
	for (uint32_t word = 0; word < tile_words(width); word++)
		ring[word] = UINT32_MAX;
	const uint32_t step = exl3_a4nx_step_bits(width->bits_x2);
	const uint32_t state_bits = EXL3_A4NX_WINDOW_BITS - step;
	const uint32_t first = test_exl3_a4nx_state((const unsigned char *)ring,
						    EXL3_TILE, EXL3_TILE,
						    width->stored, 0, 0);
	const uint32_t second =
		test_exl3_a4nx_state((const unsigned char *)ring, EXL3_TILE,
				     EXL3_TILE, width->stored, 0, HALF_TILE);
	const uint32_t second_bits = EXL3_A4NX_LANE_STATES * step < state_bits ?
					     EXL3_A4NX_LANE_STATES * step :
					     state_bits;
	const uint32_t window =
		exl3_a4nx_lane_window(UINT32_MAX, 0, width->bits_x2);
	expect(first == (1u << step) - 1u && second == (1u << second_bits) - 1u,
	       "lane 0's states hold only the tile's bits", width->stored);
	expect(exl3_a4nx_state(window, false, width->bits_x2) == first &&
		       exl3_a4nx_state(window, true, width->bits_x2) == second,
	       "lane 0's masked window gives the reference's states",
	       width->stored);
	expect(exl3_a4nx_lane_window(UINT32_MAX, 1u, width->bits_x2) ==
		       UINT32_MAX,
	       "another lane's window is not masked", width->stored);
}

static void format_check(const struct a4nx_width *width)
{
	const struct weight_format_operations *const a4nx =
		weight_format_operations_of(WEIGHT_FORMAT_EXL3_A4NX);
	const struct matrix_shape_record shape = { EXPERT_INNER, EXPERT_HIDDEN,
						   width->stored, 0 };
	uint64_t bytes = SENTINEL;
	expect(a4nx != NULL && strcmp(a4nx->name, "exl3_a4nx") == 0 &&
		       a4nx->stored_byte_count(&shape, &bytes) == STATUS_OK &&
		       bytes == width->expert_bytes,
	       "an expert matrix's bytes are mul1's at the width",
	       width->stored);
	struct tensor_shard_plan mul1_plan, a4nx_plan;
	const struct tensor_shard_description description = {
		.format = WEIGHT_FORMAT_EXL3_A4NX,
		.source_shape = shape,
		.first_output = SHARD_COLUMNS,
		.output_count = SHARD_COLUMNS,
		.first_input = 0,
		.input_count = EXPERT_HIDDEN
	};
	struct tensor_shard_description as_mul1 = description;
	as_mul1.format = WEIGHT_FORMAT_EXL3;
	expect(tensor_shard_prepare(&description, &a4nx_plan) == STATUS_OK &&
		       tensor_shard_prepare(&as_mul1, &mul1_plan) ==
			       STATUS_OK &&
		       a4nx_plan.shard_byte_count ==
			       mul1_plan.shard_byte_count &&
		       a4nx_plan.source_byte_count ==
			       mul1_plan.source_byte_count,
	       "an A4NX shard is mul1's bytes", width->stored);
}

static void table_check(void)
{
	for (uint32_t stored = 0; stored < STORED_WIDTH_SCAN; stored++) {
		bool listed = false;
		for (uint32_t index = 0; index < WIDTH_COUNT; index++)
			listed = listed || widths[index].stored == stored;
		expect(exl3_codebook_width_supported(EXL3_CODEBOOK_A4NX,
						     stored) == listed,
		       "A4NX decodes 2, 2.5 and 3 bits", stored);
		expect(exl3_codebook_width_supported(EXL3_CODEBOOK_MUL1,
						     stored) ==
			       exl3_width_supported(stored),
		       "mul1 decodes every EXL3 width", stored);
		expect(!exl3_codebook_width_supported(EXL3_CODEBOOKS, stored),
		       "no third codebook", stored);
	}
	const struct weight_format_operations *const a4nx =
		weight_format_operations_of(WEIGHT_FORMAT_EXL3_A4NX);
	const struct matrix_shape_record
		k4 = { EXPERT_INNER, EXPERT_HIDDEN, WIDTH_K4, 0 },
		nine = { EXPERT_INNER, EXPERT_HIDDEN, NO_WIDTH_NINE, 0 },
		zero = { EXPERT_INNER, EXPERT_HIDDEN, NO_WIDTH_ZERO, 0 },
		/* mul1's shape rule before the width: a pack's corrupt record */
		odd_k4 = { EXPERT_INNER, EXPERT_HIDDEN + 1u, WIDTH_K4, 0 };
	uint64_t bytes = SENTINEL;
	expect(a4nx != NULL &&
		       a4nx->stored_byte_count(&k4, &bytes) ==
			       STATUS_UNSUPPORTED &&
		       a4nx->stored_byte_count(&odd_k4, &bytes) ==
			       STATUS_INVALID_ARGUMENT &&
		       a4nx->stored_byte_count(&nine, &bytes) ==
			       STATUS_INVALID_ARGUMENT &&
		       a4nx->stored_byte_count(&zero, &bytes) ==
			       STATUS_INVALID_ARGUMENT &&
		       bytes == SENTINEL,
	       "K4 is unsupported, a non-width or a shape mul1 refuses invalid, the count untouched",
	       WIDTH_K4);
	expect(exl3_format_is_trellis(WEIGHT_FORMAT_EXL3) &&
		       exl3_format_is_trellis(WEIGHT_FORMAT_EXL3_A4NX) &&
		       !exl3_format_is_trellis(WEIGHT_FORMAT_E2M1_SCALED) &&
		       exl3_codebook_of_format(WEIGHT_FORMAT_EXL3) ==
			       EXL3_CODEBOOK_MUL1 &&
		       exl3_codebook_of_format(WEIGHT_FORMAT_EXL3_A4NX) ==
			       EXL3_CODEBOOK_A4NX &&
		       exl3_codebook_of_format(WEIGHT_FORMAT_E4M3_SCALED) ==
			       EXL3_CODEBOOKS,
	       "the formats' codebooks", NO_WIDTH_ZERO);
	expect(exl3_codebook_part(EXL3_CODEBOOK_MUL1) != NULL &&
		       strcmp(exl3_codebook_part(EXL3_CODEBOOK_MUL1), "") ==
			       0 &&
		       exl3_codebook_part(EXL3_CODEBOOK_A4NX) != NULL &&
		       strcmp(exl3_codebook_part(EXL3_CODEBOOK_A4NX),
			      "a4nx_") == 0 &&
		       exl3_codebook_part(EXL3_CODEBOOKS) == NULL,
	       "the kernels' codebook parts", NO_WIDTH_ZERO);
	/* the reference's values: a nibble sum less 15, every byte of a hash reached */
	bool values_hold = true;
	for (uint32_t byte = 0; byte <= BYTE_MASK; byte++) {
		const uint32_t sums = exl3_a4nx_nibble_sums(byte);
		for (uint32_t place = 0; place < TEST_EXL3_A4NX_VALUES; place++)
			values_hold = values_hold &&
				      (int32_t)((sums >> (place * BYTE_BITS)) &
						BYTE_MASK) -
						      VALUE_OFFSET ==
					      test_exl3_a4nx_value(byte, place);
	}
	expect(values_hold, "the nibble sums are the reference's values",
	       NO_WIDTH_ZERO);
}

int main(void)
{
	table_check();
	for (uint32_t index = 0; index < WIDTH_COUNT; index++) {
		known_answer_check(&widths[index]);
		fragment_check(&widths[index]);
		prefix_check(&widths[index]);
		format_check(&widths[index]);
	}
	(void)printf(
		"EXL3 A4NX %s: known integers, the kernels' fragments on %u lanes of %u tiles, the zero prefix, "
		"the bytes, shards and refusals of 2, 2.5 and 3 bits\n",
		failures == 0 ? "PASS" : "FAIL", LANES,
		(RANDOM_SIDE / EXL3_TILE) * (RANDOM_SIDE / EXL3_TILE));
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
