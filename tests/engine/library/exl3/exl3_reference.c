/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "exl3_reference.h"
#include "support/test_numerics.h"

#define STATE_BITS 16u
#define WORD_BITS 32u
#define BYTE_BITS 8u
#define BYTE_MASK 255u
#define MUL1_MULTIPLIER 0x83DCD12Du
#define MUL1_BASE 0x6400u
#define MUL1_SCALE 0x1EEEu
#define MUL1_BIAS 0xC931u
#define TILE_WIDTH 16u
#define TILE_VALUES 256u
#define WARP_LANES 32u
#define LANE_VALUES 8u
#define LANE_GROUP 4u
#define ROW_PAIR 2u
#define HIGH_ROW_BIT 2u
#define HIGH_COLUMN_BIT 4u
#define HALF_TILE 8u
#define WHOLE_WIDTH_MOST 8u
#define HALF_WIDTH_SCALE 16u
#define A4NX_STEPS 64u /* the states of a tile */
#define A4NX_STATE_WINDOW 32u /* L + KV: a state and the next step's bits */
#define A4NX_STEP_PER_BITS_X2 2u /* KV = 2 bits_x2 = 4 K */
#define A4NX_NIBBLE_BITS 4u
#define A4NX_NIBBLE_MASK 15u
#define A4NX_OFFSET 15 /* the nibble sums 0..30 are centred on it */
#define A4NX_STATES_PER_LANE 2u

uint16_t test_exl3_codebook(uint32_t state)
{
	const uint32_t hashed = state * MUL1_MULTIPLIER;
	uint32_t sum = 0;
	for (uint32_t shift = 0; shift < WORD_BITS; shift += BYTE_BITS) {
		sum += (hashed >> shift) & BYTE_MASK;
	}
	const double value = test_half_value((uint16_t)(MUL1_BASE + sum));
	return test_half_nearest(value * test_half_value(MUL1_SCALE) +
				 test_half_value(MUL1_BIAS));
}

uint32_t test_exl3_position(uint32_t input, uint32_t output)
{
	for (uint32_t lane = 0; lane < WARP_LANES; lane++) {
		for (uint32_t place = 0; place < LANE_VALUES; place++) {
			const uint32_t row =
				(lane % LANE_GROUP) * ROW_PAIR + (place & 1u) +
				((place & HIGH_ROW_BIT) != 0 ? HALF_TILE : 0);
			const uint32_t column =
				lane / LANE_GROUP +
				((place & HIGH_COLUMN_BIT) != 0 ? HALF_TILE :
								  0);
			if (row == input && column == output) {
				return lane * LANE_VALUES + place;
			}
		}
	}
	return UINT32_MAX;
}

/* Bits ring position `position` steps: a whole K's K, a half K's KA or KA + 1 (odd positions) */
static uint32_t ring_step(uint32_t stored_width, uint32_t position)
{
	return stored_width <= WHOLE_WIDTH_MOST ?
		       stored_width :
		       stored_width / HALF_WIDTH_SCALE + (position & 1u);
}

uint16_t test_exl3_state(const unsigned char *tiles, uint32_t inputs,
			 uint32_t outputs, uint32_t stored_width,
			 uint32_t input, uint32_t output)
{
	(void)inputs;
	uint32_t ring_bits = 0;
	for (uint32_t position = 0; position < TILE_VALUES; position++) {
		ring_bits += ring_step(stored_width, position);
	}
	const uint64_t tile =
		(uint64_t)(input / TILE_WIDTH) * (outputs / TILE_WIDTH) +
		output / TILE_WIDTH;
	const unsigned char *const bytes = tiles + tile * ring_bits / BYTE_BITS;
	const uint32_t position =
		test_exl3_position(input % TILE_WIDTH, output % TILE_WIDTH);
	uint32_t window_end = 0;
	for (uint32_t step = 0; step <= position; step++) {
		window_end += ring_step(stored_width, step);
	}
	uint32_t state = 0;
	for (uint32_t bit = 0; bit < STATE_BITS; bit++) {
		const uint32_t ring_bit =
			(window_end + ring_bits - STATE_BITS + bit) % ring_bits;
		/* MSB-first in little-endian uint32 words: bit 0 is a word's least significant */
		const uint32_t word_bit = WORD_BITS - 1u - ring_bit % WORD_BITS;
		const uint32_t byte =
			ring_bit / WORD_BITS * (WORD_BITS / BYTE_BITS) +
			word_bit / BYTE_BITS;
		state = state * ROW_PAIR +
			(((uint32_t)bytes[byte] >> (word_bit % BYTE_BITS)) &
			 1u);
	}
	return (uint16_t)state;
}

uint16_t test_exl3_reconstruct(const unsigned char *tiles, uint32_t inputs,
			       uint32_t outputs, uint32_t stored_width,
			       uint32_t input, uint32_t output)
{
	return test_exl3_codebook(test_exl3_state(tiles, inputs, outputs,
						  stored_width, input, output));
}

/* A4NX's bits a step (KV) and a state's length (L), from the stored width */
static uint32_t a4nx_step_bits(uint32_t stored_width)
{
	const uint32_t bits_x2 =
		stored_width <= WHOLE_WIDTH_MOST ?
			ROW_PAIR * stored_width :
			stored_width / (HALF_WIDTH_SCALE / ROW_PAIR);
	return A4NX_STEP_PER_BITS_X2 * bits_x2;
}

/* Ring bit `bit` of a tile: MSB-first in little-endian uint32 words; a bit before the tile is zero */
static uint32_t a4nx_ring_bit(const unsigned char *bytes, int64_t bit)
{
	if (bit < 0) {
		return 0;
	}
	const uint32_t word_bit = WORD_BITS - 1u - (uint32_t)(bit % WORD_BITS);
	const uint64_t byte =
		(uint64_t)bit / WORD_BITS * (WORD_BITS / BYTE_BITS) +
		word_bit / BYTE_BITS;
	return ((uint32_t)bytes[byte] >> (word_bit % BYTE_BITS)) & 1u;
}

uint32_t test_exl3_a4nx_state(const unsigned char *tiles, uint32_t inputs,
			      uint32_t outputs, uint32_t stored_width,
			      uint32_t input, uint32_t output)
{
	(void)inputs;
	const uint32_t step_bits = a4nx_step_bits(stored_width);
	const uint32_t state_bits = A4NX_STATE_WINDOW - step_bits;
	const uint64_t tile =
		(uint64_t)(input / TILE_WIDTH) * (outputs / TILE_WIDTH) +
		output / TILE_WIDTH;
	const unsigned char *const bytes =
		tiles + tile * A4NX_STEPS * step_bits / BYTE_BITS;
	/* the state and place of the weight: a walk of the 64 states' four values, as the specification lists them */
	for (uint32_t step = 0; step < A4NX_STEPS; step++) {
		const uint32_t lane = step / A4NX_STATES_PER_LANE;
		for (uint32_t place = 0; place < TEST_EXL3_A4NX_VALUES;
		     place++) {
			const uint32_t row = (lane % LANE_GROUP) * ROW_PAIR +
					     (place & 1u) +
					     (place / ROW_PAIR) * HALF_TILE;
			const uint32_t column =
				lane / LANE_GROUP +
				(step % A4NX_STATES_PER_LANE) * HALF_TILE;
			if (row != input % TILE_WIDTH ||
			    column != output % TILE_WIDTH) {
				continue;
			}
			const int64_t end = (int64_t)(step + 1u) * step_bits;
			uint32_t state = 0;
			for (uint32_t bit = 0; bit < state_bits; bit++) {
				state = state * ROW_PAIR +
					a4nx_ring_bit(bytes,
						      end - state_bits + bit);
			}
			return state;
		}
	}
	return UINT32_MAX;
}

int32_t test_exl3_a4nx_value(uint32_t state, uint32_t place)
{
	const uint32_t byte =
		((state * MUL1_MULTIPLIER) >> (place * BYTE_BITS)) & BYTE_MASK;
	return (int32_t)((byte >> A4NX_NIBBLE_BITS) +
			 (byte & A4NX_NIBBLE_MASK)) -
	       A4NX_OFFSET;
}

int32_t test_exl3_a4nx_integer(const unsigned char *tiles, uint32_t inputs,
			       uint32_t outputs, uint32_t stored_width,
			       uint32_t input, uint32_t output)
{
	const uint32_t state = test_exl3_a4nx_state(
		tiles, inputs, outputs, stored_width, input, output);
	/* the place: the value's index in its state, (input & 1) + 2 (input / 8) of the tile */
	const uint32_t in_tile = input % TILE_WIDTH;
	return test_exl3_a4nx_value(
		state, (in_tile & 1u) + (in_tile / HALF_TILE) * ROW_PAIR);
}
