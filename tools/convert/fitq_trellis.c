/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_trellis.c: the search side of FITQ's monolithic codes t2, t2p5 and t3 (FORMAT.md section 6.2), written from the
 * specification: the CPU reference of fitq_trellis.cu's search (the same results up to its roundings), built as a
 * shared object and called through ctypes by a check.
 *
 * A 16 x 16 tile is one tail-biting ring of 64 steps; step t's 32-bit window w_t = (w_{t-1} << kS) | s_t (s_t the
 * step's kS new bits) gives the value word r = syav(w_t, t & 3), whose four bytes are the step's values q. The search
 * minimises sum (q - target)^2 over the tile: a beam of `keep` windows a step, every 2^kS extension of each scored,
 * the best `keep` kept (equal futures merged: one window per low 32 - kS bits). Tail-biting (QTIP's two passes):
 * pass 1 runs the ring from step 32 with an arbitrary start, the best path's window after step 63 fixes the ring's
 * last 32 - kS bits; pass 2 runs steps 0..63 from that start and forces the last steps' bits to it.
 *
 * The closure lookahead (an option): pass 2's beam does not see the forced bits until they come, so its last steps
 * are forced blind (at keep 16 that costs t2p5 18 % and t3 11 % of the squared error of pass 2 left unforced). With
 * the lookahead, from the last position after which at most 2^LOOKAHEAD_FREE_BITS completions remain, every
 * candidate is completed exhaustively and the best whole ring kept. The widened tail (an option on it): pass 2's beam
 * keeps tail_keep windows over the tail_steps positions before that one (keep 16 with 256 over 2 positions: t2p5's
 * error below keep 32's, t3's at it, at keep 16's speed).
 *
 * fitq_encode_tiles(kS, keep, tiles, targets [tiles][256] float, words [tiles][kS * 2] uint32) returns the summed
 * squared error; fitq_encode_tiles_lookahead the same with the closure lookahead, fitq_encode_tiles_tail(kS, keep,
 * tail_keep, tail_steps, ...) with the lookahead and the widened tail. Thread-safe: each call allocates its own
 * workspace.
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "fitq_trellis.h"

#define TILE_VALUES 256
#define STEP_VALUES 4
#define TILE_STEPS (TILE_VALUES / STEP_VALUES)
#define PASS_ONE_FIRST_STEP (TILE_STEPS / 2)
#define WINDOW_BITS 32
#define WORD_BITS 32
#define BYTE_BITS 8
#define BYTE_MASK 0xFFu
#define PHASES 4
#define PHASE_MASK (PHASES - 1)
#define SYAV_MASK 0x87878787u
#define SYAV_MULTIPLIER 0x11u
#define MOST_SYMBOL_BITS 12
#define MOST_KEEP 4096
#define HASH_EMPTY 0xFFFFFFFFu
#define HASH_MULTIPLIER 0x9E3779B1u
#define BYTE_VALUES 256
#define NIBBLE_BITS 4
#define SYAV_LOW_BITS 0x07u
#define INVERSE_ROUNDS 5 /* Newton steps for an odd number's inverse mod 2^32 */
#define LOOKAHEAD_FREE_BITS 4 /* closure lookahead: at most 2^4 completions */
#define HASH_EMPTY_BYTE 0xFF /* HASH_EMPTY's bytes */
#define NEWTON_SCALE 2u /* x (2 - a x) */
#define SLOTS_PER_WINDOW 2 /* the merge's hash table at most half full */
enum {
	WORD_VALUE_1 = 1,
	WORD_VALUE_2,
	WORD_VALUE_3
}; /* a step's values after its first */

static const uint32_t syav_constants[PHASES] = { 0x229C08B7u, 0x1721C301u,
						 0x1CBE79B1u, 0xEF93FDEDu };

static inline uint32_t syav_word(uint32_t window, uint32_t phase)
{
	const uint32_t hashed = window * syav_constants[phase];
	return (hashed & SYAV_MASK) * SYAV_MULTIPLIER + hashed;
}

struct beam_entry {
	uint32_t window;
	uint32_t parent; /* index into the previous step's beam */
	float cost;
};

struct workspace {
	struct beam_entry *beam[TILE_STEPS + 1];
	uint32_t *slots; /* merge table: 2 keep entries, the low 32 - kS bits of a window -> its beam index */
	uint32_t slot_mask;
	int keep; /* the beam's windows */
	/* pass 2's widened tail: its beam over the positions before the lookahead's */
	int tail_keep, tail_steps;
};

/* Byte 0 of a value word depends on byte 0 of the hash alone (no carry comes in), and as s's low 8 bits run over
 * 0..255 that byte runs over 0..255 once (the phase constant is odd). So a step's candidates are enumerated by value
 * 0: the bytes b whose value 0 lies within sqrt(bound) of the target, each with its s's high bits; an extension
 * whose value-0 error alone exceeds the bound is never scored (exact: the full error is at least that). */
struct value_order {
	uint8_t byte[BYTE_VALUES]; /* hash bytes sorted by their value 0 */
	float value[BYTE_VALUES]; /* those values */
	uint8_t inverse[PHASES]; /* each phase constant's inverse mod 256 */
};

static struct value_order make_value_order(void)
{
	struct value_order order;
	int count = 0;
	for (int value = 0; value < BYTE_VALUES; value++)
		for (int byte = 0; byte < BYTE_VALUES; byte++)
			if ((((uint32_t)byte + ((uint32_t)byte & SYAV_MASK) +
			      (((uint32_t)byte & SYAV_LOW_BITS)
			       << NIBBLE_BITS)) &
			     BYTE_MASK) == (uint32_t)value) {
				order.byte[count] = (uint8_t)byte;
				order.value[count++] = (float)value;
			}
	for (int phase = 0; phase < PHASES; phase++) {
		uint32_t inverse = 1;
		for (int round = 0; round < INVERSE_ROUNDS; round++)
			inverse *=
				NEWTON_SCALE - syav_constants[phase] * inverse;
		order.inverse[phase] = (uint8_t)inverse;
	}
	return order;
}

static inline float word_error(uint32_t word, const float *target)
{
	const float d0 = (float)(word & BYTE_MASK) - target[0];
	const float d1 =
		(float)((word >> (WORD_VALUE_1 * BYTE_BITS)) & BYTE_MASK) -
		target[WORD_VALUE_1];
	const float d2 =
		(float)((word >> (WORD_VALUE_2 * BYTE_BITS)) & BYTE_MASK) -
		target[WORD_VALUE_2];
	const float d3 = (float)(word >> (WORD_VALUE_3 * BYTE_BITS)) -
			 target[WORD_VALUE_3];
	return d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
}

/* Insert a candidate into the next beam: merge equal futures (same low state bits), else keep the best `keep` by a
 * worst-entry replacement. Returns the new size; *bound is the cost a candidate must beat (the worst kept once
 * full). */
static int beam_offer(struct workspace *space, struct beam_entry *next,
		      int count, int keep, uint32_t window, uint32_t parent,
		      float cost, uint32_t state_mask, float *bound)
{
	const uint32_t state = window & state_mask;
	uint32_t slot = (state * HASH_MULTIPLIER) & space->slot_mask;
	while (space->slots[slot] != HASH_EMPTY) {
		struct beam_entry *same = &next[space->slots[slot]];
		if ((same->window & state_mask) == state) {
			if (cost < same->cost)
				*same = (struct beam_entry){ window, parent,
							     cost };
			goto bound_update;
		}
		slot = (slot + 1) & space->slot_mask;
	}
	if (count < keep) {
		next[count] = (struct beam_entry){ window, parent, cost };
		space->slots[slot] = (uint32_t)count;
		count++;
		goto bound_update;
	}
	int worst = 0;
	for (int index = 1; index < count; index++)
		if (next[index].cost > next[worst].cost)
			worst = index;
	struct beam_entry *victim = &next[worst];
	/* remove the victim's slot, then reinsert the cluster after it (linear probing deletion) */
	uint32_t at = ((victim->window & state_mask) * HASH_MULTIPLIER) &
		      space->slot_mask;
	while (space->slots[at] != (uint32_t)worst)
		at = (at + 1) & space->slot_mask;
	space->slots[at] = HASH_EMPTY;
	for (uint32_t probe = (at + 1) & space->slot_mask;
	     space->slots[probe] != HASH_EMPTY;
	     probe = (probe + 1) & space->slot_mask) {
		const uint32_t moved = space->slots[probe];
		space->slots[probe] = HASH_EMPTY;
		uint32_t home =
			((next[moved].window & state_mask) * HASH_MULTIPLIER) &
			space->slot_mask;
		while (space->slots[home] != HASH_EMPTY)
			home = (home + 1) & space->slot_mask;
		space->slots[home] = moved;
	}
	*victim = (struct beam_entry){ window, parent, cost };
	slot = (state * HASH_MULTIPLIER) & space->slot_mask;
	while (space->slots[slot] != HASH_EMPTY)
		slot = (slot + 1) & space->slot_mask;
	space->slots[slot] = (uint32_t)worst;
bound_update:
	if (count == keep) {
		float worst_cost = next[0].cost;
		for (int index = 1; index < count; index++)
			worst_cost = next[index].cost > worst_cost ?
					     next[index].cost :
					     worst_cost;
		*bound = worst_cost;
	}
	return count;
}

static int compare_entries(const void *left, const void *right)
{
	const float a = ((const struct beam_entry *)left)->cost,
		    b = ((const struct beam_entry *)right)->cost;
	return (a > b) - (a < b);
}

/* A forced position's fixed low symbol bits (the count) and their value (the end state's bits it ends with) */
static int fixed_of(int position, int symbol_bits, uint32_t end_state,
		    uint32_t *value)
{
	const int state_bits = WINDOW_BITS - symbol_bits,
		  low = (TILE_STEPS - 1 - position) * symbol_bits;
	*value = 0;
	if (low >= state_bits)
		return 0;
	const int bits = state_bits - low < symbol_bits ? state_bits - low :
							  symbol_bits;
	*value = (end_state >> low) & ((1u << bits) - 1u);
	return bits;
}

/* The closure lookahead's position: the first one after which the forced steps leave at most 2^LOOKAHEAD_FREE_BITS
 * completions */
static int lookahead_position(int symbol_bits)
{
	int position = TILE_STEPS - 1, free_bits = 0;
	uint32_t unused;
	for (int at = TILE_STEPS - 1;
	     at >= 0 && free_bits <= LOOKAHEAD_FREE_BITS; at--) {
		position = at;
		free_bits +=
			symbol_bits - fixed_of(at, symbol_bits, 0u, &unused);
	}
	return position;
}

/* The best forced completion of positions from..63 after window (pass 2: step = position): its cost if below bound
 * (else INFINITY: a caller's cost plus the bound's remainder can round below the bound) and its symbols */
static float completion(const float *target, int symbol_bits,
			uint32_t end_state, int from, uint32_t window,
			float bound, uint32_t *symbols)
{
	if (from == TILE_STEPS)
		return 0.0f;
	uint32_t value, rest[TILE_STEPS];
	const int fixed_bits = fixed_of(from, symbol_bits, end_state, &value);
	float best = bound;
	for (uint32_t free = 0; free < (1u << (symbol_bits - fixed_bits));
	     free++) {
		const uint32_t symbol = (free << fixed_bits) | value,
			       next = (window << symbol_bits) | symbol;
		const float cost =
			word_error(syav_word(next, (uint32_t)from & PHASE_MASK),
				   target + (long)STEP_VALUES * from);
		if (cost >= best)
			continue;
		const float total = cost + completion(target, symbol_bits,
						      end_state, from + 1, next,
						      best - cost, rest);
		if (total < best) {
			best = total;
			symbols[0] = symbol;
			memcpy(symbols + 1, rest,
			       (size_t)(TILE_STEPS - 1 - from) * sizeof *rest);
		}
	}
	return best < bound ? best : INFINITY;
}

/* One pass over TILE_STEPS steps from `first` (cyclic), from window `start`. With `forced`, the window after the pass's
 * last step must hold `end_state` in its low 32 - kS bits; with `lookahead` too (pass 2: first 0), the closure
 * lookahead completes every candidate at lookahead_position. Writes the best path's windows (pass order) and returns
 * its cost. */
static float beam_pass(struct workspace *space, const struct value_order *order,
		       const float *target, int symbol_bits, int first,
		       uint32_t start, int forced, uint32_t end_state,
		       int lookahead, uint32_t *windows)
{
	const int state_bits = WINDOW_BITS - symbol_bits;
	const uint32_t state_mask = (1u << state_bits) - 1u;
	const uint32_t high_count =
		1u << (symbol_bits > BYTE_BITS ? symbol_bits - BYTE_BITS : 0);
	const uint32_t low_mask =
		symbol_bits >= BYTE_BITS ? BYTE_MASK : (1u << symbol_bits) - 1u;
	const int last = forced && lookahead ? lookahead_position(symbol_bits) :
					       TILE_STEPS - 1;
	int best_parent = 0;
	uint32_t best_window = 0, best_rest[TILE_STEPS] = { 0 },
		 rest[TILE_STEPS];
	float bound = FLT_MAX;
	space->beam[0][0] = (struct beam_entry){ start, 0, 0.0f };
	int count = 1;
	for (int position = 0; position < TILE_STEPS; position++) {
		const int step = (first + position) % TILE_STEPS;
		const uint32_t phase = (uint32_t)step & PHASE_MASK;
		const uint32_t multiplier = syav_constants[phase];
		const uint32_t high_stride = multiplier << BYTE_BITS;
		const float *step_target = target + (long)STEP_VALUES * step;
		const int from_end = TILE_STEPS - 1 - position;
		const int completing = position == last &&
				       last < TILE_STEPS - 1;
		const int widened = last < TILE_STEPS - 1 &&
				    position >= last - space->tail_steps;
		const int keep = widened ? space->tail_keep : space->keep;
		uint32_t fixed_mask = 0, fixed_value = 0;
		if (forced && from_end * symbol_bits < state_bits) {
			const int low = from_end * symbol_bits;
			const int fixed_bits = state_bits - low < symbol_bits ?
						       state_bits - low :
						       symbol_bits;
			fixed_mask = (1u << fixed_bits) - 1u;
			fixed_value = (end_state >> low) & fixed_mask;
		}
		struct beam_entry *previous = space->beam[position],
				  *next = space->beam[position + 1];
		qsort(previous, (size_t)count, sizeof *previous,
		      compare_entries);
		memset(space->slots, HASH_EMPTY_BYTE,
		       (size_t)(space->slot_mask + 1u) * sizeof *space->slots);
		int next_count = 0;
		bound = FLT_MAX;
		for (int entry = 0; entry < count; entry++) {
			const float cost = previous[entry].cost;
			if (cost >= bound)
				break; /* sorted: no later parent can enter */
			const uint32_t base = previous[entry].window
					      << symbol_bits;
			const uint32_t base_hash = base * multiplier;
			const float slack = bound - cost;
			const float radius = slack < FLT_MAX ?
						     sqrtf(slack) :
						     (float)BYTE_VALUES;
			for (int ranked = 0; ranked < BYTE_VALUES; ranked++) {
				const float value_error =
					order->value[ranked] - step_target[0];
				if (value_error < -radius)
					continue;
				if (value_error > radius)
					break;
				const float first_error =
					value_error * value_error;
				if (cost + first_error >= bound)
					continue;
				const uint32_t low =
					((uint32_t)(uint8_t)(order->byte[ranked] -
							     (uint8_t)base_hash) *
					 order->inverse[phase]) &
					BYTE_MASK;
				if (low > low_mask ||
				    (low & fixed_mask) !=
					    (fixed_value & fixed_mask &
					     low_mask))
					continue;
				uint32_t hashed = base_hash + low * multiplier;
				for (uint32_t high = 0; high < high_count;
				     high++, hashed += high_stride) {
					const uint32_t symbol =
						low | (high << BYTE_BITS);
					if ((symbol & fixed_mask) !=
					    fixed_value)
						continue;
					const uint32_t word =
						(hashed & SYAV_MASK) *
							SYAV_MULTIPLIER +
						hashed;
					float total =
						cost +
						word_error(word, step_target);
					if (total >= bound)
						continue;
					if (!completing) {
						next_count = beam_offer(
							space, next, next_count,
							keep, base | symbol,
							(uint32_t)entry, total,
							state_mask, &bound);
						continue;
					}
					total += completion(
						target, symbol_bits, end_state,
						position + 1, base | symbol,
						bound - total, rest);
					if (total < bound) {
						bound = total;
						best_parent = entry;
						best_window = base | symbol;
						memcpy(best_rest, rest,
						       sizeof best_rest);
					}
				}
			}
		}
		if (completing) { /* the best ring: its completion, then back through the beams */
			uint32_t window = windows[position] = best_window;
			for (int after = position + 1; after < TILE_STEPS;
			     after++)
				windows[after] = window =
					(window << symbol_bits) |
					best_rest[after - position - 1];
			for (int index = best_parent; position >= 1;
			     position--) {
				windows[position - 1] =
					space->beam[position][index].window;
				index = (int)space->beam[position][index].parent;
			}
			return bound;
		}
		count = next_count;
	}
	int best = 0;
	for (int index = 1; index < count; index++)
		if (space->beam[TILE_STEPS][index].cost <
		    space->beam[TILE_STEPS][best].cost)
			best = index;
	const float best_cost = space->beam[TILE_STEPS][best].cost;
	for (int position = TILE_STEPS; position >= 1; position--) {
		windows[position - 1] = space->beam[position][best].window;
		best = (int)space->beam[position][best].parent;
	}
	return best_cost;
}

/* Stream bit x of the tile's words is bit 31 - (x mod 32) of word x / 32: step t's kS bits from bit t kS, MSB first */
static void write_symbols(const uint32_t *windows, int symbol_bits,
			  uint32_t *words)
{
	const int word_count = TILE_STEPS * symbol_bits / WORD_BITS;
	memset(words, 0, (size_t)word_count * sizeof *words);
	for (int step = 0; step < TILE_STEPS; step++) {
		const uint32_t symbol = windows[step] &
					((1u << symbol_bits) - 1u);
		for (int bit = 0; bit < symbol_bits; bit++) {
			const int at = step * symbol_bits + bit;
			const uint32_t value =
				(symbol >> (symbol_bits - 1 - bit)) & 1u;
			words[at / WORD_BITS] |=
				value << (WORD_BITS - 1 - at % WORD_BITS);
		}
	}
}

static double encode_tiles(int symbol_bits, int keep, int lookahead,
			   int tail_keep, int tail_steps, long tiles,
			   const float *targets, uint32_t *words)
{
	if (symbol_bits < 1 || symbol_bits > MOST_SYMBOL_BITS || keep < 1 ||
	    keep > MOST_KEEP || tail_keep < 1 || tail_keep > MOST_KEEP ||
	    tail_steps < 0 || tail_steps > lookahead_position(symbol_bits))
		return -1.0;
	struct workspace space = { .keep = keep,
				   .tail_keep = tail_keep,
				   .tail_steps = tail_steps };
	const int most = keep > tail_keep ? keep : tail_keep;
	uint32_t slot_count = 1;
	while (slot_count < (uint32_t)(SLOTS_PER_WINDOW * most))
		slot_count <<= 1;
	space.slot_mask = slot_count - 1u;
	space.slots = malloc(slot_count * sizeof *space.slots);
	struct beam_entry *entries = malloc((size_t)(TILE_STEPS + 1) *
					    (size_t)most * sizeof *entries);
	if (!space.slots || !entries) {
		free(space.slots);
		free(entries);
		return -1.0;
	}
	for (int position = 0; position <= TILE_STEPS; position++)
		space.beam[position] =
			entries + (size_t)position * (size_t)most;
	const int word_count = TILE_STEPS * symbol_bits / WORD_BITS;
	const uint32_t state_mask = (1u << (WINDOW_BITS - symbol_bits)) - 1u;
	const struct value_order order = make_value_order();
	double total = 0.0;
	uint32_t windows[TILE_STEPS];
	for (long tile = 0; tile < tiles; tile++) {
		const float *target = targets + tile * TILE_VALUES;
		beam_pass(&space, &order, target, symbol_bits,
			  PASS_ONE_FIRST_STEP, 0u, 0, 0u, 0, windows);
		/* pass order from step 32: the window after step 63 is position 31 */
		const uint32_t ring_end =
			windows[TILE_STEPS - 1 - PASS_ONE_FIRST_STEP] &
			state_mask;
		total += (double)beam_pass(&space, &order, target, symbol_bits,
					   0, ring_end, 1, ring_end, lookahead,
					   windows);
		write_symbols(windows, symbol_bits, words + tile * word_count);
	}
	free(space.slots);
	free(entries);
	return total;
}

double fitq_encode_tiles(int symbol_bits, int keep, long tiles,
			 const float *targets, uint32_t *words)
{
	return encode_tiles(symbol_bits, keep, 0, keep, 0, tiles, targets,
			    words);
}

double fitq_encode_tiles_lookahead(int symbol_bits, int keep, long tiles,
				   const float *targets, uint32_t *words)
{
	return encode_tiles(symbol_bits, keep, 1, keep, 0, tiles, targets,
			    words);
}

double fitq_encode_tiles_tail(int symbol_bits, int keep, int tail_keep,
			      int tail_steps, long tiles, const float *targets,
			      uint32_t *words)
{
	return encode_tiles(symbol_bits, keep, 1, tail_keep, tail_steps, tiles,
			    targets, words);
}

/* The decoder for checks: values [tiles][256] of words [tiles][kS * 2] */
void fitq_decode_tiles(int symbol_bits, long tiles, const uint32_t *words,
		       uint8_t *values)
{
	const int word_count = TILE_STEPS * symbol_bits / WORD_BITS;
	const long ring_bits = (long)TILE_STEPS * symbol_bits;
	for (long tile = 0; tile < tiles; tile++) {
		const uint32_t *ring = words + tile * word_count;
		for (int step = 0; step < TILE_STEPS; step++) {
			uint32_t window = 0;
			const long end = (long)(step + 1) * symbol_bits;
			for (int bit = 0; bit < WINDOW_BITS; bit++) {
				long at = (end - WINDOW_BITS + bit) % ring_bits;
				if (at < 0)
					at += ring_bits;
				window = (window << 1) |
					 ((ring[at / WORD_BITS] >>
					   (WORD_BITS - 1 - at % WORD_BITS)) &
					  1u);
			}
			const uint32_t word =
				syav_word(window, (uint32_t)step & PHASE_MASK);
			for (int value = 0; value < STEP_VALUES; value++)
				values[tile * TILE_VALUES +
				       (long)STEP_VALUES * step + value] =
					(uint8_t)(word >> (BYTE_BITS * value));
		}
	}
}
