/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * a4nx_encode_reference.c: the exact A4NX tile search on the CPU, the normative form of a4nx_encode.cu's (whose
 * windows and costs equal these on every card). A tile is 64 states of W = 32 - n bits (n = 2 bits_x2 new bits: K2 8,
 * K2.5 10, K3 12) from zeros (no wrap): state s's window w_s = (w_(s-1) << n | symbol_s) mod 2^W, its memory the low
 * M = W - n bits. Value c of a window is u_c - 15, u_c the sum of the two nibbles of byte c of w * 0x83DCD12D. The
 * objective is integer: X = rint(32 x) + 480 for the target x clamped to +-31.75, E = sum_c 32 u_c^2 - 2 u_c X_c a
 * state, the tile's cost sum E. The Viterbi on memories: the windows into memory m are w = f 2^M + m (f the n high
 * bits), each from memory w >> n; per m the least (cost, f), at the end the least (cost, m), then back.
 */
#include "a4nx_encode_reference.h"

#include <math.h>
#include <stdlib.h>

#define STEPS 64
#define VALUES 4
#define TARGET_STEPS 32 /* a target's 1/32 code units */
#define TARGET_CLAMP 31.75f
#define TARGET_CENTRE 480 /* 15 code units in 1/32s */
#define HASH_MULTIPLIER 0x83DCD12Du
#define NIBBLES 0x0F0F0F0Fu
#define NO_COST INT64_MAX
#define NIBBLE_BITS 4
#define BYTE_BITS 8
#define BYTE_MASK 0xFFu
#define CROSS_TERM 2 /* E: 32 (u - X / 32)^2's cross term */
#define LEAST_BITS_X2 4 /* K2 */
#define MOST_BITS_X2 6 /* K3 */
#define NEW_BITS_PER_BITS_X2 2 /* n = 2 bits_x2 */
#define WORD_BITS 32
#define COST_ROWS 2 /* a state's costs and the next one's */
#define LANE_GROUP_BITS 2 /* the fragment's lane 4 g + t */
#define LANE_IN_GROUP 3
#define FRAGMENT_PAIR 2 /* a lane's two values a row */
#define FRAGMENT_HALF 8 /* the fragment's second half: 8 inputs or outputs on */

/* X: x clamped to +-31.75 and rounded to 1/32 (32 x is exact), shifted by 15 code units */
int32_t a4nx_target_units(float x)
{
	const float clamped = x > TARGET_CLAMP	? TARGET_CLAMP :
			      x < -TARGET_CLAMP ? -TARGET_CLAMP :
						  x;
	return (int32_t)lrintf(TARGET_STEPS *
			       (clamped == clamped ? clamped : 0.0f)) +
	       TARGET_CENTRE;
}

int32_t a4nx_state_error(uint32_t window, const int32_t *units)
{
	const uint32_t product = window * HASH_MULTIPLIER;
	const uint32_t nibble_sums =
		(product & NIBBLES) + (product >> NIBBLE_BITS & NIBBLES);
	int32_t error = 0;
	for (int value = 0; value < VALUES; value++) {
		const int32_t u =
			(int32_t)(nibble_sums >> BYTE_BITS * value & BYTE_MASK);
		error += TARGET_STEPS * u * u - CROSS_TERM * u * units[value];
	}
	return error;
}

/* One state: per memory the least (cost, f) over its windows f 2^M + memory, each from memory window >> n */
static void search_step(int new_bits, int memory_bits, const int64_t *now,
			int64_t *next, uint16_t *chosen, const int32_t *units)
{
	for (uint32_t memory = 0; memory < 1u << memory_bits; memory++) {
		int64_t best = NO_COST;
		uint32_t best_choice = 0;
		for (uint32_t choice = 0; choice < 1u << new_bits; choice++) {
			const uint32_t window = choice << memory_bits | memory;
			const int64_t before = now[window >> new_bits];
			const int64_t total =
				before == NO_COST ?
					NO_COST :
					before +
						a4nx_state_error(window, units);
			if (total < best) {
				best = total;
				best_choice = choice;
			}
		}
		next[memory] = best;
		chosen[memory] = (uint16_t)best_choice;
	}
}

int a4nx_encode_reference(int bits_x2, long tiles, const float *targets,
			  uint32_t *windows, int64_t *tile_cost)
{
	if (bits_x2 < LEAST_BITS_X2 || bits_x2 > MOST_BITS_X2 || tiles < 0)
		return -1;
	const int new_bits = NEW_BITS_PER_BITS_X2 * bits_x2,
		  window_bits = WORD_BITS - new_bits,
		  memory_bits = window_bits - new_bits;
	const uint32_t memories = 1u << memory_bits;
	int64_t *cost = malloc(COST_ROWS * (size_t)memories * sizeof *cost);
	uint16_t *chosen = malloc((size_t)STEPS * memories * sizeof *chosen);
	for (long tile = 0; cost && chosen && tile < tiles; tile++) {
		const float *tile_targets =
			targets + (size_t)tile * STEPS * VALUES;
		int32_t units[STEPS * VALUES];
		for (int index = 0; index < STEPS * VALUES; index++)
			units[index] = a4nx_target_units(tile_targets[index]);
		for (uint32_t memory = 0; memory < memories; memory++)
			cost[memory] = memory ? NO_COST : 0;
		for (int step = 0; step < STEPS; step++)
			search_step(new_bits, memory_bits,
				    cost + (size_t)(step & 1) * memories,
				    cost + (size_t)((step + 1) & 1) * memories,
				    chosen + (size_t)step * memories,
				    units + (long)step * VALUES);
		const int64_t *last = cost + (size_t)(STEPS & 1) * memories;
		uint32_t memory = 0;
		for (uint32_t other = 1; other < memories; other++)
			memory = last[other] < last[memory] ? other : memory;
		if (tile_cost)
			tile_cost[tile] = last[memory];
		for (int step = STEPS - 1; step >= 0; step--) {
			const uint32_t choice =
				chosen[(size_t)step * memories + memory];
			const uint32_t window = choice << memory_bits | memory;
			windows[(size_t)tile * STEPS + (size_t)step] = window;
			memory = window >> new_bits;
		}
	}
	const int status = cost && chosen ? 0 : -1;
	free(cost);
	free(chosen);
	return status;
}

/* the engine's storage (exl3_storage.h's A4NX): 2 n little-endian words a tile, state s's low n bits at stream bits
 * [s n, (s + 1) n), most significant first (bit b of the stream is bit 31 - b % 32 of word b / 32) */
void a4nx_pack_tile(int bits_x2, const uint32_t *windows, uint32_t *words)
{
	if (bits_x2 < LEAST_BITS_X2 || bits_x2 > MOST_BITS_X2)
		return;
	const int new_bits = NEW_BITS_PER_BITS_X2 * bits_x2;
	for (int word = 0; word < STEPS * new_bits / WORD_BITS; word++)
		words[word] = 0;
	for (int step = 0; step < STEPS; step++)
		for (int bit = 0; bit < new_bits; bit++) {
			const int at = step * new_bits + bit;
			words[at / WORD_BITS] |=
				(windows[step] >> (new_bits - 1 - bit) & 1u)
				<< (WORD_BITS - 1 - at % WORD_BITS);
		}
}

/* the windows of a stored tile: each the W bits ending at its step's last, zeros before the tile */
void a4nx_unpack_tile(int bits_x2, const uint32_t *words, uint32_t *windows)
{
	if (bits_x2 < LEAST_BITS_X2 || bits_x2 > MOST_BITS_X2)
		return;
	const int new_bits = NEW_BITS_PER_BITS_X2 * bits_x2;
	uint32_t window = 0;
	for (int step = 0; step < STEPS; step++) {
		uint32_t symbol = 0;
		for (int bit = 0; bit < new_bits; bit++) {
			const int at = step * new_bits + bit;
			symbol = symbol << 1 |
				 (words[at / WORD_BITS] >>
					  (WORD_BITS - 1 - at % WORD_BITS) &
				  1u);
		}
		window = (window << new_bits | symbol) &
			 (UINT32_MAX >> new_bits); /* W = 32 - n bits */
		windows[step] = window;
	}
}

/* a tile's targets in state order from its 16 x 16 weights (input k, output n: weights[k row_stride + n]): state
 * s = 2 (4 g + t) + j's value c is input 2 t + (c & 1) + 8 (c >> 1), output g + 8 j (the m16n8k16 A fragment) */
void a4nx_tile_targets(const float *weights, long row_stride, float scale,
		       float *targets)
{
	for (int state = 0; state < STEPS; state++)
		for (int value = 0; value < VALUES; value++) {
			const int lane = state >> 1, j = state & 1;
			const int g = lane >> LANE_GROUP_BITS,
				  t = lane & LANE_IN_GROUP;
			const int input = FRAGMENT_PAIR * t + (value & 1) +
					  FRAGMENT_HALF * (value >> 1);
			const int output = g + FRAGMENT_HALF * j;
			targets[state * VALUES + value] =
				weights[input * row_stride + output] * scale;
		}
}

#define BEAM_COST_BIAS \
	0x80000000LL /* a tile's |cost| < 2^31: 64 x 4 x 61,000 */

static int compare_keys(const void *a, const void *b)
{
	const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
	return (x > y) - (x < y);
}

/* The width least memories a state by (cost, memory), each memory's least (cost, window) from them; the least
 * (cost, memory) at the end. */
int a4nx_encode_reference_beam(int bits_x2, int width, long tiles,
			       const float *targets, uint32_t *windows,
			       int64_t *tile_cost)
{
	if (bits_x2 < LEAST_BITS_X2 || bits_x2 > MOST_BITS_X2 || tiles < 0 ||
	    width < 1)
		return -1;
	const int new_bits = NEW_BITS_PER_BITS_X2 * bits_x2,
		  window_bits = WORD_BITS - new_bits,
		  memory_bits = window_bits - new_bits;
	const uint32_t memories = 1u << memory_bits, memory_mask = memories - 1;
	int64_t *cost = malloc(COST_ROWS * (size_t)memories * sizeof *cost);
	uint32_t *chosen = malloc((size_t)STEPS * memories * sizeof *chosen);
	uint64_t *kept = malloc((size_t)memories * sizeof *kept);
	for (long tile = 0; cost && chosen && kept && tile < tiles; tile++) {
		const float *tile_targets =
			targets + (size_t)tile * STEPS * VALUES;
		int32_t units[STEPS * VALUES];
		for (int index = 0; index < STEPS * VALUES; index++)
			units[index] = a4nx_target_units(tile_targets[index]);
		int64_t *now = cost, *next = cost + memories;
		uint32_t count = 1;
		kept[0] = 0;
		now[0] = 0;
		for (int step = 0; step < STEPS; step++) {
			uint32_t *step_chosen =
				chosen + (size_t)step * memories;
			for (uint32_t memory = 0; memory < memories; memory++)
				next[memory] = NO_COST;
			for (uint32_t index = 0; index < count; index++) {
				const uint32_t from = (uint32_t)kept[index] &
						      memory_mask;
				for (uint32_t symbol = 0;
				     symbol < 1u << new_bits; symbol++) {
					const uint32_t window =
						from << new_bits | symbol;
					const uint32_t memory = window &
								memory_mask;
					const int64_t total =
						now[from] +
						a4nx_state_error(
							window,
							units + (long)step *
									VALUES);
					if (total < next[memory] ||
					    (total == next[memory] &&
					     window < step_chosen[memory])) {
						next[memory] = total;
						step_chosen[memory] = window;
					}
				}
			}
			count = 0;
			for (uint32_t memory = 0; memory < memories; memory++)
				if (next[memory] != NO_COST)
					kept[count++] =
						(uint64_t)(next[memory] +
							   BEAM_COST_BIAS)
							<< WORD_BITS |
						memory;
			qsort(kept, count, sizeof *kept, compare_keys);
			count = count < (uint32_t)width ? count :
							  (uint32_t)width;
			int64_t *swap = now;
			now = next;
			next = swap;
		}
		uint32_t memory = (uint32_t)kept[0] &
				  memory_mask; /* the least (cost, memory) */
		if (tile_cost)
			tile_cost[tile] = now[memory];
		for (int step = STEPS - 1; step >= 0; step--) {
			const uint32_t window =
				chosen[(size_t)step * memories + memory];
			windows[(size_t)tile * STEPS + (size_t)step] = window;
			memory = window >> new_bits;
		}
	}
	const int status = cost && chosen && kept ? 0 : -1;
	free(cost);
	free(chosen);
	free(kept);
	return status;
}
