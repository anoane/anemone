/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_trellis.cu: fitq_trellis.c's search on the cards, one thread a tile (FORMAT.md section 6.2's t2, t2p5, t3).
 * Built with nvcc into a shared object (MODEL_DATA.md's command), which the model's fitq_encode.py calls through
 * ctypes.
 *
 * The same search as fitq_trellis.c: a beam of KEEP windows a step, every 2^kS extension of each scored, the best
 * KEEP kept, equal futures (the low 32 - kS bits) merged; QTIP's two tail-biting passes. A value's error is formed
 * without a conversion: the byte is put in the mantissa of 2^23 (bits 8..15, so a unit is 256) and the target is
 * 2^23 + 256 x rounded, so the scores are 65536 times the squared errors with x to 1/256. The CPU search keeps exact
 * float targets; the two agree on the decoded values up to those roundings (ties).
 *
 * Extensions are walked by value 0 outward from its target and cut at the bound (fitq_trellis.c's pruning).
 *
 * fitq_cuda_encode(device, kS, keep, tiles, targets [256][tiles] float, words [kS * 2][tiles] uint32, sse [tiles]):
 * 0 or the CUDA error. keep is 8, 16, 32 or 64 (64: the beam and its backtrack in local memory; wider keeps run at
 * a few hundred tiles a second). fitq_cuda_lookahead(on): the next searches with fitq_trellis.c's closure lookahead
 * (off by default: the same bits as before); fitq_cuda_tail(keep, steps): with it and pass 2's beam widened to keep
 * windows over the steps positions before it (fitq_trellis.c's fitq_encode_tiles_tail; off by default).
 * fitq_cuda_weights: the next matrices' errors weighted by column (the search's sensitivity weighting; plain by
 * default, the same bits as before). fitq_cuda_beam(on): the next searches by fitq_beam.cu's cooperative beam
 * (fitq_beam_reference.c's words; keeps 8-512; off by default). Built with fitq_beam.cu beside it.
 * fitq_cuda_values and fitq_cuda_ldlq: block LDLQ, the search of 16-column blocks in turn with the input Hessian's
 * error feedback (fitq_ldlq.py). fitq_cuda_input_gram and fitq_cuda_down_gram: an expert's input Hessians on the
 * tensor cores (fitq_ldlq.py --card-hessians); fitq_cuda_input_gram_integer and fitq_cuda_down_gram_integer: the
 * same as integer sums on the integer tensor cores, the same bits on every card (fitq_ldlq.py --integer-hessians).
 * fitq_cuda_matrix and fitq_cuda_ldlq refuse a matrix with a row decoded worse than all zeros, a row whose scale was
 * floored (floor_guard: FITQ_FLOOR_AMPLIFIED); every other matrix's outputs are as before.
 */
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <type_traits>

#include "fitq_beam.h"

#define TILE_VALUES 256
#define STEP_VALUES 4
#define TILE_STEPS (TILE_VALUES / STEP_VALUES)
#define TILE_SIDE_VALUES 16 /* a tile's columns: value p's is p % 16 */
#define PASS_ONE_FIRST_STEP (TILE_STEPS / 2)
#define WINDOW_BITS 32
#define WORD_BITS 32
#define PHASES 4
#define PHASE_MASK (PHASES - 1)
#define SYAV_MASK 0x87878787u
#define SYAV_MULTIPLIER 0x11u
#define MANTISSA_TWO_23 0x4B000000u
#define TWO_23 8388608.0f
#define VALUE_SCALE 256.0f
#define SCORE_SCALE (VALUE_SCALE * VALUE_SCALE)
#define BLOCK_THREADS 128
#define NO_PARENT 0xFFFFFFFFu
#define BYTE_BITS 8
#define BYTE_MASK 0xFFu
#define BYTE_VALUES 256
#define SYAV_LOW_BITS 0x07u
#define NIBBLE_BITS 4
#define INVERSE_ROUNDS 5 /* Newton steps for an odd number's inverse mod 2^32 */
#define LOOKAHEAD_FREE_BITS 4 /* closure lookahead: at most 2^4 completions */
#define MOST_TAIL_KEEP 256 /* fitq_cuda_tail's widest beam */
#define MOST_TAIL_STEPS 4
#define TAIL_SLOT_BITS 9 /* merge table: 2 MOST_TAIL_KEEP slots */
#define TAIL_SLOTS (1 << TAIL_SLOT_BITS)
#define TAIL_SLOT_MASK (TAIL_SLOTS - 1)
#define NO_SLOT 0xFFFFu
#define HASH_MULTIPLIER 0x9E3779B1u /* Fibonacci hashing of a window's state */
#define SYAV_PHASE_MULTIPLIER_0 0x229C08B7u
#define SYAV_PHASE_MULTIPLIER_1 0x1721C301u
#define SYAV_PHASE_MULTIPLIER_2 0x1CBE79B1u
#define SYAV_PHASE_MULTIPLIER_3 0xEF93FDEDu
#define PLACED_SELECTOR \
	0x7504u /* __byte_perm: 2^23's bytes 0, 1 and 3 about byte v of the word */
#define SELECTOR_BITS 4 /* a __byte_perm selector's bits a byte */
#define RANK_SEARCH_FIRST_STEP (BYTE_VALUES / 2)
#define HIGH_UNROLL 4
/* #pragma unroll takes a name, never a macro */
constexpr int high_unroll = HIGH_UNROLL;
#define HEAP_ARITY 2
#define NEWTON_SCALE 2u /* x (2 - a x) */
#define T2_SYMBOL_BITS 8
#define T2P5_SYMBOL_BITS 10
#define T3_SYMBOL_BITS 12
enum {
	WORD_VALUE_1 = 1,
	WORD_VALUE_2,
	WORD_VALUE_3
}; /* a step's values after its first */
enum trellis_width {
	WIDTH_8 = 8,
	WIDTH_16 = 16,
	WIDTH_32 = 32,
	WIDTH_64 = 64
}; /* the kernels' keeps */

__constant__ uint32_t syav_constants[PHASES] = { SYAV_PHASE_MULTIPLIER_0,
						 SYAV_PHASE_MULTIPLIER_1,
						 SYAV_PHASE_MULTIPLIER_2,
						 SYAV_PHASE_MULTIPLIER_3 };

/* byte v of word in bits 8..15 of 2^23's float: __byte_perm selectors (pool word, MANTISSA_TWO_23) */
__device__ __forceinline__ float placed(uint32_t word, uint32_t value)
{
	return __uint_as_float(
		__byte_perm(word, MANTISSA_TWO_23,
			    PLACED_SELECTOR | (value << SELECTOR_BITS)));
}

template <int KEEP> struct beam {
	uint32_t window[KEEP];
	float cost[KEEP];
	uint32_t parent[KEEP];
};

/* Offer a candidate to a beam kept sorted by cost: merge an equal future, else replace the last; then bubble. */
template <int KEEP>
__device__ __forceinline__ void offer(beam<KEEP> &next, uint32_t window,
				      float cost, uint32_t parent,
				      uint32_t state_mask)
{
	bool merged = false;
#pragma unroll
	for (int index = 0; index < KEEP; index++)
		if (((next.window[index] ^ window) & state_mask) == 0 &&
		    next.parent[index] != NO_PARENT) {
			merged = true;
			if (cost < next.cost[index]) {
				next.window[index] = window;
				next.cost[index] = cost;
				next.parent[index] = parent;
			}
		}
	if (!merged) {
		next.window[KEEP - 1] = window;
		next.cost[KEEP - 1] = cost;
		next.parent[KEEP - 1] = parent;
	}
#pragma unroll
	for (int index = KEEP - 1; index > 0; index--)
		if (next.cost[index] < next.cost[index - 1]) {
			const uint32_t window_swap = next.window[index],
				       parent_swap = next.parent[index];
			const float cost_swap = next.cost[index];
			next.window[index] = next.window[index - 1];
			next.cost[index] = next.cost[index - 1];
			next.parent[index] = next.parent[index - 1];
			next.window[index - 1] = window_swap;
			next.cost[index - 1] = cost_swap;
			next.parent[index - 1] = parent_swap;
		}
}

/* Value 0 of a step depends on the hash's byte 0 alone, which is s's low byte times the phase constant (mod 256): the
 * hash bytes sorted by their value 0 (host-made tables, as fitq_trellis.c's), walked outward from the target, prune
 * every extension whose value-0 error alone reaches the bound (exact: the full error is at least that). */
__constant__ uint8_t sorted_bytes[BYTE_VALUES];
__constant__ uint8_t sorted_values[BYTE_VALUES];
__constant__ uint8_t byte_inverses[PHASES];

struct tail_setting {
	int keep, steps; /* keep 0: no widened tail */
};
__constant__ tail_setting card_tail; /* fitq_cuda_tail's (load_tables) */

struct value_tables {
	uint8_t byte[BYTE_VALUES];
	float value[BYTE_VALUES]; /* 2^23 + 256 v: placed()'s scale */
};

/* A forced position's fixed low symbol bits (the end state's bits it ends with) */
template <int SYMBOL_BITS>
__host__ __device__ constexpr int fixed_bits_of(int position)
{
	constexpr int state_bits = WINDOW_BITS - SYMBOL_BITS;
	const int low = (TILE_STEPS - 1 - position) * SYMBOL_BITS;
	return low >= state_bits	      ? 0 :
	       state_bits - low < SYMBOL_BITS ? state_bits - low :
						SYMBOL_BITS;
}

/* The closure lookahead's position: the first one after which the forced steps leave at most 2^LOOKAHEAD_FREE_BITS
 * completions (t2p5 and t3: 61, t2: 60) */
template <int SYMBOL_BITS>
__host__ __device__ constexpr int lookahead_position()
{
	int position = TILE_STEPS - 1, free_bits = 0;
	for (int at = TILE_STEPS - 1;
	     at >= 0 && free_bits <= LOOKAHEAD_FREE_BITS; at--) {
		position = at;
		free_bits += SYMBOL_BITS - fixed_bits_of<SYMBOL_BITS>(at);
	}
	return position;
}

/* the steps after the lookahead position: best_ring completes them */
template <int SYMBOL_BITS> __host__ __device__ constexpr int lookahead_after()
{
	return TILE_STEPS - 1 - lookahead_position<SYMBOL_BITS>();
}

/* the free symbol bits after the lookahead position: its completions number 2^this */
template <int SYMBOL_BITS>
__host__ __device__ constexpr int lookahead_free_bits()
{
	int free_bits = 0;
	for (int at = lookahead_position<SYMBOL_BITS>() + 1; at < TILE_STEPS;
	     at++)
		free_bits += SYMBOL_BITS - fixed_bits_of<SYMBOL_BITS>(at);
	return free_bits;
}

/* The closure lookahead's best completion of a candidate at lookahead_position (window, cost so far): every free
 * choice of the forced steps after it scored (pass 2: step = position; target and weight: those steps'); its cost and
 * symbols */
template <int SYMBOL_BITS>
__device__ __forceinline__ float
best_ring(uint32_t window, float cost, uint32_t end_state,
	  const float (*target)[STEP_VALUES],
	  const float (*weight)[STEP_VALUES], uint32_t *symbols)
{
	constexpr int last = lookahead_position<SYMBOL_BITS>(),
		      after = TILE_STEPS - 1 - last;
	float best = INFINITY;
	for (uint32_t choice = 0;
	     choice < (1u << lookahead_free_bits<SYMBOL_BITS>()); choice++) {
		uint32_t at_window = window, rest = choice, completed[after];
		float ring = cost;
#pragma unroll
		for (int step = 0; step < after; step++) {
			const int at = last + 1 + step,
				  fixed = fixed_bits_of<SYMBOL_BITS>(at);
			const uint32_t forced_bits =
				(end_state >>
				 ((TILE_STEPS - 1 - at) * SYMBOL_BITS)) &
				((1u << fixed) - 1u);
			completed[step] =
				(rest & ((1u << (SYMBOL_BITS - fixed)) - 1u))
					<< fixed |
				forced_bits;
			rest >>= SYMBOL_BITS - fixed;
			at_window = at_window << SYMBOL_BITS | completed[step];
			const uint32_t hashed =
				at_window * syav_constants[at & PHASE_MASK];
			const uint32_t word =
				(hashed & SYAV_MASK) * SYAV_MULTIPLIER + hashed;
			float squares = 0.0f;
#pragma unroll
			for (int value = 0; value < STEP_VALUES; value++) {
				const float d = placed(word, value) -
						target[step][value];
				squares += weight[step][value] * d * d;
			}
			ring += squares * (1.0f / SCORE_SCALE);
		}
		if (ring < best) {
			best = ring;
#pragma unroll
			for (int step = 0; step < after; step++)
				symbols[step] = completed[step];
		}
	}
	return best;
}

/* A step's search: its targets and weights, the hash's multiplier and inverse, value 0's place in the tables' order
 * (the first sorted entry at or above its target) and a forced position's fixed low bits */
struct step_search {
	float target[STEP_VALUES], weight[STEP_VALUES];
	uint32_t multiplier, inverse, fixed_mask, fixed_value;
	int split;
};

template <int SYMBOL_BITS, bool WEIGHTED>
__device__ __forceinline__ step_search
search_of(const float *targets, long tiles, long tile, int position, int step,
	  bool forced, uint32_t end_state, const value_tables &tables,
	  const float *weights)
{
	step_search at;
	at.multiplier = syav_constants[step & PHASE_MASK];
	at.inverse = byte_inverses[step & PHASE_MASK];
#pragma unroll
	for (int value = 0; value < STEP_VALUES; value++) {
		at.target[value] = __fadd_rn(
			TWO_23,
			rintf(targets[(STEP_VALUES * step + value) * tiles +
				      tile] *
			      VALUE_SCALE));
		at.weight[value] =
			WEIGHTED ? weights[(STEP_VALUES * step + value) %
					   TILE_SIDE_VALUES] :
				   1.0f;
	}
	at.split = 0;
#pragma unroll
	for (int half = RANK_SEARCH_FIRST_STEP; half > 0; half >>= 1)
		if (tables.value[at.split + half - 1] < at.target[0])
			at.split += half;
	if (at.split == BYTE_VALUES - 1 &&
	    tables.value[at.split] < at.target[0])
		at.split = BYTE_VALUES;
	const int fixed = forced ? fixed_bits_of<SYMBOL_BITS>(position) : 0;
	at.fixed_mask = (1u << fixed) - 1u;
	at.fixed_value = fixed ? (end_state >>
				  ((TILE_STEPS - 1 - position) * SYMBOL_BITS)) &
					 at.fixed_mask :
				 0u;
	return at;
}

/* The closure lookahead's completed steps: their targets and weights (best_ring's) */
template <int SYMBOL_BITS, bool WEIGHTED>
__device__ __forceinline__ void
completion_of(const float *targets, long tiles, long tile, const float *weights,
	      float (*target)[STEP_VALUES], float (*weight)[STEP_VALUES])
{
#pragma unroll
	for (int step = 0; step < lookahead_after<SYMBOL_BITS>(); step++)
#pragma unroll
		for (int value = 0; value < STEP_VALUES; value++) {
			const int at =
				STEP_VALUES *
					(lookahead_position<SYMBOL_BITS>() + 1 +
					 step) +
				value;
			target[step][value] = __fadd_rn(
				TWO_23, rintf(targets[at * tiles + tile] *
					      VALUE_SCALE));
			weight[step][value] =
				WEIGHTED ? weights[at % TILE_SIDE_VALUES] :
					   1.0f;
		}
}

/* Every extension of a beam entry (window, cost) at a step that scores below bound() (read again: the beam fills),
 * walked by value 0 outward from its target and cut where value 0's error alone reaches the bound: visit(extended
 * window, symbol, score) */
template <int SYMBOL_BITS, bool WEIGHTED, typename Bound, typename Visit>
__device__ __forceinline__ void
extend(uint32_t window, float cost, const step_search &at,
       const value_tables &tables, Bound bound, Visit visit)
{
	constexpr int high_count = 1 << (SYMBOL_BITS - BYTE_BITS);
	const uint32_t base = window << SYMBOL_BITS;
	int up = at.split, down = at.split - 1;
	while (true) {
		const float up_error = up < BYTE_VALUES ?
					       tables.value[up] - at.target[0] :
					       INFINITY;
		const float down_error =
			down >= 0 ? at.target[0] - tables.value[down] :
				    INFINITY;
		const bool upward = up_error <= down_error;
		const float d0 = upward ? up_error : down_error;
		const float partial =
			WEIGHTED ? cost + at.weight[0] * d0 * d0 *
						   (1.0f / SCORE_SCALE) :
				   cost + d0 * d0 * (1.0f / SCORE_SCALE);
		if (!(partial < bound()))
			break;
		const uint32_t low =
			((uint32_t)tables.byte[upward ? up : down] *
			 at.inverse) &
			BYTE_MASK;
		up += upward;
		down -= !upward;
		if ((low ^ at.fixed_value) & at.fixed_mask & BYTE_MASK)
			continue;
#pragma unroll high_unroll
		for (int high = 0; high < high_count; high++) {
			const uint32_t symbol = ((uint32_t)high << BYTE_BITS) |
						low;
			if ((symbol & at.fixed_mask) != at.fixed_value)
				continue;
			const uint32_t hashed = (base | symbol) * at.multiplier;
			const uint32_t word =
				(hashed & SYAV_MASK) * SYAV_MULTIPLIER + hashed;
			const float d1 = placed(word, WORD_VALUE_1) -
					 at.target[WORD_VALUE_1];
			const float d2 = placed(word, WORD_VALUE_2) -
					 at.target[WORD_VALUE_2];
			const float d3 = placed(word, WORD_VALUE_3) -
					 at.target[WORD_VALUE_3];
			const float total =
				WEIGHTED ?
					partial + (at.weight[WORD_VALUE_1] *
							   d1 * d1 +
						   at.weight[WORD_VALUE_2] *
							   d2 * d2 +
						   at.weight[WORD_VALUE_3] *
							   d3 * d3) *
							  (1.0f / SCORE_SCALE) :
					partial +
						(d1 * d1 + d2 * d2 + d3 * d3) *
							(1.0f / SCORE_SCALE);
			if (total < bound())
				visit(base | symbol, symbol, total);
		}
	}
}

/* The widened tail's next beam: a heap by cost (its root the worst kept) and a merge table of the windows' states
 * (linear probing; each entry's slot kept, for the heap's moves) */
struct tail_beam {
	uint32_t window[MOST_TAIL_KEEP];
	float cost[MOST_TAIL_KEEP];
	uint16_t parent[MOST_TAIL_KEEP], slot[MOST_TAIL_KEEP],
		slots[TAIL_SLOTS];
	int count;
};

__device__ __forceinline__ uint32_t home_slot(uint32_t state)
{
	return (state * HASH_MULTIPLIER) >> (WORD_BITS - TAIL_SLOT_BITS);
}

__device__ __forceinline__ float tail_bound(const tail_beam &beam, int keep)
{
	return beam.count < keep ? INFINITY : beam.cost[0];
}

__device__ __forceinline__ void swap_entries(tail_beam &beam, int a, int b)
{
	const uint32_t window = beam.window[a];
	const float cost = beam.cost[a];
	const uint16_t parent = beam.parent[a], slot = beam.slot[a];
	beam.window[a] = beam.window[b];
	beam.cost[a] = beam.cost[b];
	beam.parent[a] = beam.parent[b];
	beam.slot[a] = beam.slot[b];
	beam.window[b] = window;
	beam.cost[b] = cost;
	beam.parent[b] = parent;
	beam.slot[b] = slot;
	beam.slots[beam.slot[a]] = (uint16_t)a;
	beam.slots[beam.slot[b]] = (uint16_t)b;
}

/* index's cost lowered (or a new root): down the heap's first size entries */
__device__ void sift_down(tail_beam &beam, int index, int size)
{
	for (int child; (child = HEAP_ARITY * index + 1) < size;
	     index = child) {
		if (child + 1 < size && beam.cost[child + 1] > beam.cost[child])
			child++;
		if (!(beam.cost[child] > beam.cost[index]))
			return;
		swap_entries(beam, index, child);
	}
}

__device__ void sift_up(tail_beam &beam, int index)
{
	for (int parent;
	     index > 0 &&
	     beam.cost[parent = (index - 1) / HEAP_ARITY] < beam.cost[index];
	     index = parent)
		swap_entries(beam, index, parent);
}

/* Offer a candidate below tail_bound to the widened beam (keep entries): merge an equal future, else add it, else it
 * replaces the worst (whose slot leaves the table, the probe chain after it moved back: linear probing's deletion) */
__device__ void offer_tail(tail_beam &beam, uint32_t window, float cost,
			   int parent, int keep, uint32_t state_mask)
{
	const uint32_t state = window & state_mask;
	uint32_t at = home_slot(state);
	for (; beam.slots[at] != NO_SLOT; at = (at + 1) & TAIL_SLOT_MASK) {
		const int index = beam.slots[at];
		if ((beam.window[index] & state_mask) == state) {
			if (cost < beam.cost[index]) {
				beam.window[index] = window;
				beam.cost[index] = cost;
				beam.parent[index] = (uint16_t)parent;
				sift_down(beam, index, beam.count);
			}
			return;
		}
	}
	const bool full = beam.count == keep;
	const int index = full ? 0 : beam.count++;
	if (full) {
		beam.slots[beam.slot[0]] = NO_SLOT;
		for (uint32_t probe = (beam.slot[0] + 1u) & TAIL_SLOT_MASK;
		     beam.slots[probe] != NO_SLOT;
		     probe = (probe + 1) & TAIL_SLOT_MASK) {
			const uint16_t moved = beam.slots[probe];
			uint32_t home =
				home_slot(beam.window[moved] & state_mask);
			beam.slots[probe] = NO_SLOT;
			while (beam.slots[home] != NO_SLOT)
				home = (home + 1) & TAIL_SLOT_MASK;
			beam.slots[home] = moved;
			beam.slot[moved] = (uint16_t)home;
		}
		for (at = home_slot(state); beam.slots[at] != NO_SLOT;
		     at = (at + 1) & TAIL_SLOT_MASK)
			;
	}
	beam.window[index] = window;
	beam.cost[index] = cost;
	beam.parent[index] = (uint16_t)parent;
	beam.slot[index] = (uint16_t)at;
	beam.slots[at] = (uint16_t)index;
	if (full)
		sift_down(beam, 0, beam.count);
	else
		sift_up(beam, index);
}

/* Pass 2 from position lookahead_position - card_tail.steps on: the beam there (KEEP windows, sorted) widened to
 * card_tail.keep windows over those positions, then every candidate at lookahead_position completed (fitq_trellis.c's
 * fitq_encode_tiles_tail). Returns the best ring's cost, writes its path from that position and the entry of the
 * given beam it comes from. */
template <int KEEP, int SYMBOL_BITS, bool WEIGHTED>
__device__ float widened_tail(const float *targets, long tiles, long tile,
			      uint32_t end_state, const uint32_t *start_window,
			      const float *start_cost, uint32_t *path,
			      uint32_t &start_entry, const value_tables &tables,
			      const float *weights)
{
	static_assert(KEEP <= MOST_TAIL_KEEP,
		      "the tail's beams hold the start");
	constexpr uint32_t symbol_mask = (1u << SYMBOL_BITS) - 1u;
	constexpr uint32_t state_mask =
		(1u << (WINDOW_BITS - SYMBOL_BITS)) - 1u;
	constexpr int last = lookahead_position<SYMBOL_BITS>(),
		      after = lookahead_after<SYMBOL_BITS>();
	const int keep = card_tail.keep, first = last - card_tail.steps;
	tail_beam next;
	uint32_t window[MOST_TAIL_KEEP];
	float cost[MOST_TAIL_KEEP];
	uint16_t parents[MOST_TAIL_STEPS][MOST_TAIL_KEEP],
		symbols[MOST_TAIL_STEPS][MOST_TAIL_KEEP];
	int count = KEEP;
	for (int index = 0; index < KEEP; index++) {
		window[index] = start_window[index];
		cost[index] = start_cost[index];
	}
	for (int position = first; position < last; position++) {
		const step_search at = search_of<SYMBOL_BITS, WEIGHTED>(
			targets, tiles, tile, position, position, true,
			end_state, tables, weights);
		next.count = 0;
		for (int slot = 0; slot < TAIL_SLOTS; slot++)
			next.slots[slot] = NO_SLOT;
		for (int entry = 0;
		     entry < count && cost[entry] < tail_bound(next, keep);
		     entry++)
			extend<SYMBOL_BITS, WEIGHTED>(
				window[entry], cost[entry], at, tables,
				[&] { return tail_bound(next, keep); },
				[&](uint32_t extended, uint32_t, float total) {
					offer_tail(next, extended, total, entry,
						   keep, state_mask);
				});
		/* the heap sorted by cost */
		for (int size = next.count - 1; size > 0; size--) {
			swap_entries(next, 0, size);
			sift_down(next, 0, size);
		}
		count = next.count;
		for (int index = 0; index < count; index++) {
			window[index] = next.window[index];
			cost[index] = next.cost[index];
			parents[position - first][index] = next.parent[index];
			symbols[position - first][index] =
				(uint16_t)(next.window[index] & symbol_mask);
		}
	}
	const step_search at = search_of<SYMBOL_BITS, WEIGHTED>(
		targets, tiles, tile, last, last, true, end_state, tables,
		weights);
	float completion_target[after][STEP_VALUES],
		completion_weight[after][STEP_VALUES];
	completion_of<SYMBOL_BITS, WEIGHTED>(targets, tiles, tile, weights,
					     completion_target,
					     completion_weight);
	float best = INFINITY;
	int best_entry = 0;
	uint32_t best_symbols[after + 1];
	for (int entry = 0; entry < count && cost[entry] < best; entry++)
		extend<SYMBOL_BITS, WEIGHTED>(
			window[entry], cost[entry], at, tables,
			[&] { return best; },
			[&](uint32_t extended, uint32_t symbol, float total) {
				uint32_t completed[after];
				const float ring = best_ring<SYMBOL_BITS>(
					extended, total, end_state,
					completion_target, completion_weight,
					completed);
				if (ring < best) {
					best = ring;
					best_entry = entry;
					best_symbols[0] = symbol;
#pragma unroll
					for (int index = 0; index < after;
					     index++)
						best_symbols[index + 1] =
							completed[index];
				}
			});
#pragma unroll
	for (int index = 0; index <= after; index++)
		path[last + index] = best_symbols[index];
	for (int position = last - 1; position >= first; position--) {
		path[position] = symbols[position - first][best_entry];
		best_entry = parents[position - first][best_entry];
	}
	start_entry = (uint32_t)best_entry;
	return best;
}

/* One pass (see fitq_trellis.c): returns the best cost, writes the best path's symbols in pass order. WEIGHTED: each
 * value's squared error times its column's weight (weights: the tile's 16 columns, fitq_cuda_weights). LOOKAHEAD
 * (pass 2, forced, first 0): at lookahead_position every candidate is completed exhaustively through the forced
 * steps and the best whole ring kept (fitq_trellis.c's closure lookahead); TAIL with it: widened_tail from
 * card_tail.steps positions before it. */
template <int KEEP, int SYMBOL_BITS, bool WEIGHTED, bool LOOKAHEAD, bool TAIL>
__device__ float beam_pass(const float *targets, long tiles, long tile,
			   int first, uint32_t start, bool forced,
			   uint32_t end_state, uint32_t *parents,
			   uint16_t *symbols, uint32_t *path,
			   const value_tables &tables, const float *weights)
{
	constexpr uint32_t symbol_count = 1u << SYMBOL_BITS;
	constexpr uint32_t state_mask =
		(1u << (WINDOW_BITS - SYMBOL_BITS)) - 1u;
	constexpr int last = lookahead_position<SYMBOL_BITS>(),
		      after = lookahead_after<SYMBOL_BITS>();
	/* the survivors are read by a runtime index (one entry's extensions a loop trip, not unrolled: KEEP copies of
	 * the walk would not fit the registers), the next beam stays in registers for offer */
	uint32_t current_window[KEEP];
	float current_cost[KEEP];
	beam<KEEP> next;
#pragma unroll
	for (int index = 0; index < KEEP; index++) {
		current_window[index] = start;
		current_cost[index] = index == 0 ? 0.0f : INFINITY;
	}
	for (int position = 0; position < TILE_STEPS; position++) {
		if (TAIL && forced && position == last - card_tail.steps) {
			/* the widened tail from here, then back through the beams */
			uint32_t entry;
			const float best =
				widened_tail<KEEP, SYMBOL_BITS, WEIGHTED>(
					targets, tiles, tile, end_state,
					current_window, current_cost, path,
					entry, tables, weights);
			for (int back = position - 1; back >= 0; back--) {
				path[back] = symbols[back * KEEP + entry];
				entry = parents[back * KEEP + entry];
			}
			return best;
		}
		const step_search at = search_of<SYMBOL_BITS, WEIGHTED>(
			targets, tiles, tile, position,
			(first + position) % TILE_STEPS, forced, end_state,
			tables, weights);
		/* the closure lookahead: the completed steps' targets and weights; the best ring's cost is next's
		 * last */
		const bool completing = LOOKAHEAD && forced && position == last;
		float completion_target[after][STEP_VALUES],
			completion_weight[after][STEP_VALUES];
		uint32_t best_parent = 0, best_symbols[after + 1];
		if (completing)
			completion_of<SYMBOL_BITS, WEIGHTED>(targets, tiles,
							     tile, weights,
							     completion_target,
							     completion_weight);
#pragma unroll
		for (int index = 0; index < KEEP; index++) {
			next.cost[index] = INFINITY;
			next.parent[index] = NO_PARENT;
			next.window[index] = 0;
		}
#pragma unroll 1
		for (int entry = 0; entry < KEEP; entry++) {
			const float cost = current_cost[entry];
			if (!(cost < next.cost[KEEP - 1]))
				break; /* the survivors are sorted by cost */
			extend<SYMBOL_BITS, WEIGHTED>(
				current_window[entry], cost, at, tables,
				[&] { return next.cost[KEEP - 1]; },
				[&](uint32_t window, uint32_t symbol,
				    float total) {
					if (!LOOKAHEAD || !completing) {
						offer<KEEP>(next, window, total,
							    (uint32_t)entry,
							    state_mask);
						return;
					}
					uint32_t completed[after];
					const float ring =
						best_ring<SYMBOL_BITS>(
							window, total,
							end_state,
							completion_target,
							completion_weight,
							completed);
					if (ring < next.cost[KEEP - 1]) {
						next.cost[KEEP - 1] = ring;
						best_parent = (uint32_t)entry;
						best_symbols[0] = symbol;
#pragma unroll
						for (int index = 0;
						     index < after; index++)
							best_symbols[index + 1] =
								completed[index];
					}
				});
		}
		if (completing) { /* the best ring: its completion, then back through the beams */
#pragma unroll
			for (int index = 0; index <= after; index++)
				path[last + index] = best_symbols[index];
			for (int back = last - 1; back >= 0; back--) {
				path[back] = symbols[back * KEEP + best_parent];
				best_parent =
					parents[back * KEEP + best_parent];
			}
			return next.cost[KEEP - 1];
		}
#pragma unroll
		for (int index = 0; index < KEEP; index++) {
			parents[position * KEEP + index] = next.parent[index];
			symbols[position * KEEP + index] =
				(uint16_t)(next.window[index] &
					   (symbol_count - 1u));
			current_window[index] = next.window[index];
			current_cost[index] = next.cost[index];
		}
	}
	uint32_t entry = 0;
	for (int position = TILE_STEPS - 1; position >= 0; position--) {
		path[position] = symbols[position * KEEP + entry];
		entry = parents[position * KEEP + entry];
	}
	return current_cost[0];
}

template <int KEEP, int SYMBOL_BITS, bool WEIGHTED, bool LOOKAHEAD, bool TAIL>
__global__ void __launch_bounds__(BLOCK_THREADS)
	encode_tiles(const float *targets, long tiles, uint32_t *words,
		     float *sse, const float *weights, long column_tiles)
{
	__shared__ value_tables tables;
	for (int index = threadIdx.x; index < BYTE_VALUES;
	     index += BLOCK_THREADS) {
		tables.byte[index] = sorted_bytes[index];
		tables.value[index] = __fadd_rn(
			TWO_23, (float)sorted_values[index] * VALUE_SCALE);
	}
	__syncthreads();
	const long tile = (long)blockIdx.x * BLOCK_THREADS + threadIdx.x;
	if (tile >= tiles)
		return;
	constexpr int state_bits = WINDOW_BITS - SYMBOL_BITS;
	constexpr uint32_t state_mask = (1u << state_bits) - 1u;
	constexpr int word_count = TILE_STEPS * SYMBOL_BITS / WORD_BITS;
	uint32_t parents[TILE_STEPS * KEEP];
	uint16_t symbols[TILE_STEPS * KEEP];
	uint32_t path[TILE_STEPS];
	/* the tile's 16 columns' weights: tile = (row / 16) (K / 16) + column / 16 */
	const float *const tile_weights =
		WEIGHTED ? weights + (tile % column_tiles) * TILE_SIDE_VALUES :
			   nullptr;
	beam_pass<KEEP, SYMBOL_BITS, WEIGHTED, false, false>(
		targets, tiles, tile, PASS_ONE_FIRST_STEP, 0u, false, 0u,
		parents, symbols, path, tables, tile_weights);
	/* the window after step 63 = position 31 of pass 1: its symbols from the start */
	uint32_t ring_end = 0;
	for (int position = 0; position < TILE_STEPS - PASS_ONE_FIRST_STEP;
	     position++)
		ring_end = (ring_end << SYMBOL_BITS) | path[position];
	ring_end &= state_mask;
	sse[tile] = beam_pass<KEEP, SYMBOL_BITS, WEIGHTED, LOOKAHEAD, TAIL>(
		targets, tiles, tile, 0, ring_end, true, ring_end, parents,
		symbols, path, tables, tile_weights);
	uint32_t out[word_count];
#pragma unroll
	for (int word = 0; word < word_count; word++)
		out[word] = 0;
	for (int step = 0; step < TILE_STEPS; step++)
		for (int bit = 0; bit < SYMBOL_BITS; bit++) {
			const int at = step * SYMBOL_BITS + bit;
			out[at / WORD_BITS] |=
				((path[step] >> (SYMBOL_BITS - 1 - bit)) & 1u)
				<< (WORD_BITS - 1 - at % WORD_BITS);
		}
#pragma unroll
	for (int word = 0; word < word_count; word++)
		words[word * tiles + tile] = out[word];
}

template <int KEEP, int SYMBOL_BITS, bool WEIGHTED, bool LOOKAHEAD, bool TAIL>
static cudaError_t launch_keep(long tiles, const float *targets,
			       uint32_t *words, float *sse,
			       const float *weights, long column_tiles)
{
	const unsigned blocks =
		(unsigned)((tiles + BLOCK_THREADS - 1) / BLOCK_THREADS);
	/* the formatter's C++03 splits the launches' >>> */
	/* clang-format off */
	encode_tiles<KEEP, SYMBOL_BITS, WEIGHTED, LOOKAHEAD, TAIL><<<blocks, BLOCK_THREADS>>>(
		targets, tiles, words, sse, weights, column_tiles);
	/* clang-format on */
	return cudaGetLastError();
}

template <int SYMBOL_BITS, bool WEIGHTED, bool LOOKAHEAD, bool TAIL>
static cudaError_t launch_weighted(int keep, long tiles, const float *targets,
				   uint32_t *words, float *sse,
				   const float *weights, long column_tiles)
{
	switch (keep) {
	case WIDTH_8:
		return launch_keep<WIDTH_8, SYMBOL_BITS, WEIGHTED, LOOKAHEAD,
				   TAIL>(tiles, targets, words, sse, weights,
					 column_tiles);
	case WIDTH_16:
		return launch_keep<WIDTH_16, SYMBOL_BITS, WEIGHTED, LOOKAHEAD,
				   TAIL>(tiles, targets, words, sse, weights,
					 column_tiles);
	case WIDTH_32:
		return launch_keep<WIDTH_32, SYMBOL_BITS, WEIGHTED, LOOKAHEAD,
				   TAIL>(tiles, targets, words, sse, weights,
					 column_tiles);
	case WIDTH_64:
		return launch_keep<WIDTH_64, SYMBOL_BITS, WEIGHTED, LOOKAHEAD,
				   TAIL>(tiles, targets, words, sse, weights,
					 column_tiles);
	default:
		return cudaErrorInvalidValue;
	}
}

static bool closure_lookahead = false; /* fitq_cuda_lookahead's */
static tail_setting host_tail = { 0, 0 }; /* fitq_cuda_tail's (keep 0: off) */
static bool cooperative_beam = false; /* fitq_cuda_beam's */

template <int SYMBOL_BITS, bool LOOKAHEAD, bool TAIL>
static cudaError_t launch_mode(int keep, long tiles, const float *targets,
			       uint32_t *words, float *sse,
			       const float *weights, long column_tiles)
{
	return weights != nullptr ?
		       launch_weighted<SYMBOL_BITS, true, LOOKAHEAD, TAIL>(
			       keep, tiles, targets, words, sse, weights,
			       column_tiles) :
		       launch_weighted<SYMBOL_BITS, false, LOOKAHEAD, TAIL>(
			       keep, tiles, targets, words, sse, nullptr, 1);
}

/* weights: K column weights (fitq_cuda_weights), or nullptr for plain squared errors */
template <int SYMBOL_BITS>
static cudaError_t launch(int keep, long tiles, const float *targets,
			  uint32_t *words, float *sse,
			  const float *weights = nullptr, long column_tiles = 1)
{
	if (cooperative_beam)
		return (cudaError_t)fitq_beam_encode(
			SYMBOL_BITS, keep, closure_lookahead || host_tail.keep,
			host_tail.keep ? host_tail.keep : keep, host_tail.steps,
			tiles, targets, weights, column_tiles, words, sse, 0);
	return host_tail.keep	 ? launch_mode<SYMBOL_BITS, true, true>(
					   keep, tiles, targets, words, sse,
					   weights, column_tiles) :
	       closure_lookahead ? launch_mode<SYMBOL_BITS, true, false>(
					   keep, tiles, targets, words, sse,
					   weights, column_tiles) :
				   launch_mode<SYMBOL_BITS, false, false>(
					   keep, tiles, targets, words, sse,
					   weights, column_tiles);
}

/* fitq_cuda_lookahead(on): the next searches of this process with the closure lookahead, or without */
extern "C" int fitq_cuda_lookahead(int on)
{
	closure_lookahead = on != 0;
	return 0;
}

/* fitq_cuda_beam(on): the next searches of this process by the cooperative beam (fitq_beam.cu), or not (0) */
extern "C" int fitq_cuda_beam(int on)
{
	cooperative_beam = on != 0;
	return 0;
}

/* fitq_cuda_tail(keep, steps): the next searches of this process with the closure lookahead and pass 2's beam widened
 * to keep windows (at most MOST_TAIL_KEEP) over the steps positions before it (at most MOST_TAIL_STEPS), or without
 * (keep 0) */
extern "C" int fitq_cuda_tail(int keep, int steps)
{
	if (keep < 0 || keep > MOST_TAIL_KEEP || steps < 0 ||
	    steps > MOST_TAIL_STEPS)
		return (int)cudaErrorInvalidValue;
	host_tail = { keep, steps };
	return 0;
}

/* ---- a matrix from the pack's E2M1 bytes: rotation, row scales and targets on the card (fitq_encode.py) ----
 * The stored bytes of a matrix are kernel_layouts.py's: per 16-row tile its codes' nibbles, then its scales, at the
 * places read_matrix takes them from (code_places [16][K], scale_places [16][K / 32], the caller's). Rows of a
 * stacked record (gate_up: w1's rows, then w3's) come in calls of their own at their first row. */
#define E2M1_CODES 16
#define CODES_PER_BYTE 2
#define NIBBLE_MASK 0x0Fu
#define INPUTS_PER_SCALE 32
#define SCALE_BIAS 127
#define TILE_SIDE 16
#define TRANSFORM 128
#define WARP 32
#define WARP_MASK 0xffffffffu
#define LANE_VALUES (TRANSFORM / WARP)
#define TRANSFORM_SCALE 0.08838834764831844f /* 1 / sqrt(128) */
#define SIGN_WORD_BITS 32
#define ROW_THREADS 256
#define SMALLEST_ROW_SCALE \
	6.103515625e-05f /* 2^-14: an all-zero row's (a row scale is non-zero) */
#define FITQ_FLOOR_AMPLIFIED \
	(-2) /* fitq_cuda_matrix's and fitq_cuda_ldlq's refusal: floor_guard's */
/* E2M1's magnitudes by code: exponent 0 m / 2, else (2 + m) 2^(exponent - 2) */
#define E2M1_CODE_1 0.5f
#define E2M1_CODE_3 1.5f
#define E2M1_CODE_4 2.0f
#define E2M1_CODE_5 3.0f
#define E2M1_CODE_6 4.0f
#define E2M1_CODE_7 6.0f
#define FIRST_SHUFFLE_OFFSET (WARP / 2)
#define PAIRING_STEP 2 /* each distance half the one before */

__constant__ float e2m1_values[E2M1_CODES] = {
	0.0f,	      E2M1_CODE_1,  1.0f,	  E2M1_CODE_3,
	E2M1_CODE_4,  E2M1_CODE_5,  E2M1_CODE_6,  E2M1_CODE_7,
	-0.0f,	      -E2M1_CODE_1, -1.0f,	  -E2M1_CODE_3,
	-E2M1_CODE_4, -E2M1_CODE_5, -E2M1_CODE_6, -E2M1_CODE_7
};

/* H128 of a warp's 128 values (lane holds lane + 32 i), in FP32, scaled by 1 / sqrt(128): FORMAT.md 7.1's H_b */
__device__ __forceinline__ void hadamard(float (&value)[LANE_VALUES], int lane)
{
#pragma unroll
	for (int distance = 1; distance < WARP; distance <<= 1) {
		const bool upper = (lane & distance) != 0;
#pragma unroll
		for (int index = 0; index < LANE_VALUES; index++) {
			const float other = __shfl_xor_sync(
				WARP_MASK, value[index], distance);
			value[index] = upper ? other - value[index] :
					       value[index] + other;
		}
	}
#pragma unroll
	for (int distance = 1; distance < LANE_VALUES; distance <<= 1) {
		float next[LANE_VALUES];
#pragma unroll
		for (int index = 0; index < LANE_VALUES; index++)
			next[index] =
				(index & distance) ?
					value[index ^ distance] - value[index] :
					value[index] + value[index ^ distance];
#pragma unroll
		for (int index = 0; index < LANE_VALUES; index++)
			value[index] = next[index];
	}
#pragma unroll
	for (int index = 0; index < LANE_VALUES; index++)
		value[index] *= TRANSFORM_SCALE;
}

__device__ __forceinline__ bool sign_bit(const uint32_t *bits, long index)
{
	return (bits[index / SIGN_WORD_BITS] >> (index % SIGN_WORD_BITS)) & 1u;
}

/* One warp a (row, 128-input block): the weights of `rows` rows from the stored bytes, times sigma_in, H128, into
 * rotated[first_row + row][K] */
__global__ void rotate_rows(const uint8_t *stored, long code_bytes,
			    const int *code_places, const int *scale_places,
			    int rows, int K, const uint32_t *sign_in,
			    float *rotated, int first_row)
{
	const long warp = ((long)blockIdx.x * blockDim.x + threadIdx.x) / WARP;
	const int lane = threadIdx.x % WARP, blocks = K / TRANSFORM;
	if (warp >= (long)rows * blocks)
		return;
	const int row = (int)(warp / blocks), block = (int)(warp % blocks);
	const long tile = row / TILE_SIDE, within = row % TILE_SIDE,
		   groups = K / INPUTS_PER_SCALE;
	float value[LANE_VALUES];
#pragma unroll
	for (int index = 0; index < LANE_VALUES; index++) {
		const int k = block * TRANSFORM + lane + WARP * index;
		const int place = code_places[within * K + k];
		const uint8_t byte =
			stored[tile * TILE_SIDE * K / CODES_PER_BYTE +
			       place / CODES_PER_BYTE];
		const uint32_t code = (place & 1) ? byte >> NIBBLE_BITS :
						    byte & NIBBLE_MASK;
		const uint8_t scale =
			stored[code_bytes + tile * TILE_SIDE * groups +
			       scale_places[within * groups +
					    k / INPUTS_PER_SCALE]];
		const float weight =
			ldexpf(e2m1_values[code], (int)scale - SCALE_BIAS);
		value[index] = sign_bit(sign_in, k) ? -weight : weight;
	}
	hadamard(value, lane);
#pragma unroll
	for (int index = 0; index < LANE_VALUES; index++)
		rotated[(long)(first_row + row) * K + block * TRANSFORM + lane +
			WARP * index] = value[index];
}

/* One warp a (column, 128-row block): sigma_out, H128 down the column, in place */
__global__ void rotate_columns(float *rotated, int N, int K,
			       const uint32_t *sign_out)
{
	const long warp = ((long)blockIdx.x * blockDim.x + threadIdx.x) / WARP;
	const int lane = threadIdx.x % WARP;
	if (warp >= (long)K * (N / TRANSFORM))
		return;
	const int column = (int)(warp % K), block = (int)(warp / K);
	float value[LANE_VALUES];
#pragma unroll
	for (int index = 0; index < LANE_VALUES; index++) {
		const int row = block * TRANSFORM + lane + WARP * index;
		const float weight = rotated[(long)row * K + column];
		value[index] = sign_bit(sign_out, row) ? -weight : weight;
	}
	hadamard(value, lane);
#pragma unroll
	for (int index = 0; index < LANE_VALUES; index++)
		rotated[(long)(block * TRANSFORM + lane + WARP * index) * K +
			column] = value[index];
}

/* One block a row: s_row = fp16(RMS) (RNE; 2^-14 for an all-zero row), the row's targets w / (unit s_row) + centre
 * in tile order [value p][tile], tile = (row / 16) (K / 16) + column / 16, p = 16 (row % 16) + column % 16 */
__global__ void row_targets(const float *rotated, int N, int K, float unit,
			    float centre, __half_raw *row_scales,
			    float *targets)
{
	__shared__ float partial[ROW_THREADS / WARP];
	const int row = blockIdx.x;
	const float *weights = rotated + (long)row * K;
	float sum = 0.0f;
	for (int column = threadIdx.x; column < K; column += ROW_THREADS)
		sum += weights[column] * weights[column];
	for (int distance = FIRST_SHUFFLE_OFFSET; distance > 0; distance >>= 1)
		sum += __shfl_xor_sync(WARP_MASK, sum, distance);
	if (threadIdx.x % WARP == 0)
		partial[threadIdx.x / WARP] = sum;
	__syncthreads();
	float total = 0.0f;
	for (int warp = 0; warp < ROW_THREADS / WARP; warp++)
		total += partial[warp];
	__half scale = __float2half_rn(sqrtf(total / (float)K));
	if (__half2float(scale) == 0.0f)
		scale = __float2half_rn(SMALLEST_ROW_SCALE);
	if (threadIdx.x == 0)
		row_scales[row] = scale;
	const float step = unit * __half2float(scale);
	const long tiles = (long)(N / TILE_SIDE) * (K / TILE_SIDE);
	for (int column = threadIdx.x; column < K; column += ROW_THREADS) {
		const long tile = (long)(row / TILE_SIDE) * (K / TILE_SIDE) +
				  column / TILE_SIDE;
		const int value =
			(row % TILE_SIDE) * TILE_SIDE + column % TILE_SIDE;
		targets[value * tiles + tile] = weights[column] / step + centre;
	}
}

/* The card's buffers, grown as a matrix needs them (one matrix at a time a process) */
static struct {
	int device = -1;
	size_t stored_bytes = 0, rotated_bytes = 0, words_bytes = 0, tiles = 0,
	       places = 0, rows = 0;
	uint8_t *stored = nullptr;
	float *rotated = nullptr, *targets = nullptr, *sse = nullptr;
	uint32_t *words = nullptr, *sign_in = nullptr, *sign_out = nullptr;
	int *code_places = nullptr, *scale_places = nullptr;
	__half_raw *row_scales = nullptr;
	float *weights = nullptr; /* fitq_cuda_weights' columns, weighted_columns of them (0: plain errors) */
	size_t weights_bytes = 0;
	long weighted_columns = 0;
} card;

static cudaError_t grow(void **buffer, size_t *have, size_t need)
{
	if (need <= *have)
		return cudaSuccess;
	cudaFree(*buffer);
	*have = 0;
	const cudaError_t status = cudaMalloc(buffer, need);
	if (status == cudaSuccess)
		*have = need;
	return status;
}

static cudaError_t load_tables(void);

/* fitq_cuda_rows(device, N, K, first_row, rows, stored, stored_bytes, code_places [16 K], scale_places [16 K / 32],
 * sign_in bits [K / 32]): rows first_row .. first_row + rows - 1 of an N x K record, rotated on the inputs. 0 or the
 * CUDA error. */
extern "C" int fitq_cuda_rows(int device, int N, int K, int first_row, int rows,
			      const uint8_t *stored, long stored_bytes,
			      const int *code_places, const int *scale_places,
			      const uint32_t *sign_in)
{
	cudaError_t status = cudaSetDevice(device);
	if (status == cudaSuccess && card.device != device) {
		card.device = device;
		status = load_tables();
	}
	static size_t sign_in_bytes = 0, scale_place_bytes = 0;
	const size_t rotated = (size_t)N * K * sizeof(float);
	if (status == cudaSuccess)
		status = grow((void **)&card.stored, &card.stored_bytes,
			      (size_t)stored_bytes);
	if (status == cudaSuccess)
		status = grow((void **)&card.rotated, &card.rotated_bytes,
			      rotated);
	if (status == cudaSuccess)
		status = grow((void **)&card.code_places, &card.places,
			      (size_t)TILE_SIDE * K * sizeof(int));
	if (status == cudaSuccess)
		status = grow((void **)&card.scale_places, &scale_place_bytes,
			      (size_t)TILE_SIDE * K / INPUTS_PER_SCALE *
				      sizeof(int));
	if (status == cudaSuccess)
		status = grow((void **)&card.sign_in, &sign_in_bytes,
			      (size_t)K / SIGN_WORD_BITS * sizeof(uint32_t));
	if (status == cudaSuccess)
		status = cudaMemcpy(card.stored, stored, (size_t)stored_bytes,
				    cudaMemcpyHostToDevice);
	if (status == cudaSuccess)
		status = cudaMemcpy(card.code_places, code_places,
				    (size_t)TILE_SIDE * K * sizeof(int),
				    cudaMemcpyHostToDevice);
	if (status == cudaSuccess)
		status = cudaMemcpy(card.scale_places, scale_places,
				    (size_t)TILE_SIDE * K / INPUTS_PER_SCALE *
					    sizeof(int),
				    cudaMemcpyHostToDevice);
	if (status == cudaSuccess)
		status = cudaMemcpy(card.sign_in, sign_in,
				    (size_t)K / SIGN_WORD_BITS *
					    sizeof(uint32_t),
				    cudaMemcpyHostToDevice);
	if (status != cudaSuccess)
		return (int)status;
	const long warps = (long)rows * (K / TRANSFORM);
	/* clang-format off */
	rotate_rows<<<(unsigned)((warps * WARP + ROW_THREADS - 1) / ROW_THREADS),
		      ROW_THREADS>>>(card.stored,
				       (long)rows * K / CODES_PER_BYTE,
				       card.code_places, card.scale_places,
				       rows, K, card.sign_in, card.rotated,
				       first_row);
	/* clang-format on */
	return (int)cudaGetLastError();
}

/* The scale floor's guard: each row's decoded values (FORMAT.md 6.7) against those encoded, in double; a row that is
 * not all zeros and whose squared error passes its squared sum (decoded worse than all zeros) is counted in
 * floor_amplified. In practice only a row whose scale was floored is: its RMS 0 in fp16 (SMALLEST_ROW_SCALE), its
 * values lie within a small part of a unit of the centre, where no code is (an integer q is 0.355 units from it or
 * more), while a row at its own RMS decodes far closer than its size. One thread a row of a matrix of rows x K; a
 * tile's words at word * word_stride + tile * tile_stride (the search's [word][tiles], LDLQ's file order); the
 * encoded values the rotated weights at step unit s_row (row_scales), or LDLQ's values in units (row_scales null). */
__device__ int floor_amplified;

template <int SYMBOL_BITS>
__global__ void floor_guard(const uint32_t *words, long word_stride,
			    long tile_stride, const float *encoded, long rows,
			    int K, float centre, float unit,
			    const __half_raw *row_scales)
{
	constexpr int word_count = TILE_STEPS * SYMBOL_BITS / WORD_BITS;
	constexpr int stream_bits = TILE_STEPS * SYMBOL_BITS;
	constexpr int row_steps = TILE_SIDE / STEP_VALUES;
	const long row = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (row >= rows)
		return;
	const float step_unit = row_scales == nullptr ? 1.0f : unit;
	const float row_scale = row_scales == nullptr ?
					1.0f :
					__half2float(__half(row_scales[row]));
	const long column_tiles = K / TILE_SIDE;
	double error = 0.0, energy = 0.0;
	for (long column_tile = 0; column_tile < column_tiles; column_tile++) {
		const uint32_t *const tile_words =
			words + (row / TILE_SIDE * column_tiles + column_tile) *
					tile_stride;
		for (int quarter = 0; quarter < row_steps; quarter++) {
			const int step =
				(int)(row % TILE_SIDE) * row_steps + quarter;
			const int start = ((step + 1) * SYMBOL_BITS -
					   WINDOW_BITS + stream_bits) %
					  stream_bits;
			const int first = start / WORD_BITS,
				  offset = start % WORD_BITS;
			const uint32_t high = tile_words[first * word_stride];
			const uint32_t low =
				tile_words[(first + 1) % word_count *
					   word_stride];
			const uint32_t window =
				offset == 0 ?
					high :
					(high << offset) |
						(low >> (WORD_BITS - offset));
			const uint32_t hashed =
				window * syav_constants[step & PHASE_MASK];
			const uint32_t mixed =
				(hashed & SYAV_MASK) * SYAV_MULTIPLIER + hashed;
			for (int value = 0; value < STEP_VALUES; value++) {
				const float decoded =
					((float)((mixed >> (BYTE_BITS * value)) &
						 BYTE_MASK) -
					 centre) *
					step_unit * row_scale;
				const double weight =
					encoded[row * K +
						column_tile * TILE_SIDE +
						quarter * STEP_VALUES + value];
				const double difference =
					(double)decoded - weight;
				error += difference * difference;
				energy += weight * weight;
			}
		}
	}
	if (energy > 0.0 && error > energy)
		atomicAdd(&floor_amplified, 1);
}

/* floor_guard over a searched matrix: 0, FITQ_FLOOR_AMPLIFIED or the CUDA error */
static int guard_floor(int symbol_bits, const uint32_t *words, long word_stride,
		       long tile_stride, const float *encoded, long rows, int K,
		       float centre, float unit, const __half_raw *row_scales)
{
	const int none = 0;
	int amplified = 0;
	cudaError_t status =
		cudaMemcpyToSymbol(floor_amplified, &none, sizeof(none));
	const unsigned blocks =
		(unsigned)((rows + ROW_THREADS - 1) / ROW_THREADS);
	/* clang-format off */
	if (status == cudaSuccess) {
		if (symbol_bits == T2_SYMBOL_BITS)
			floor_guard<T2_SYMBOL_BITS><<<blocks, ROW_THREADS>>>(words, word_stride, tile_stride, encoded,
									     rows, K, centre, unit, row_scales);
		else if (symbol_bits == T2P5_SYMBOL_BITS)
			floor_guard<T2P5_SYMBOL_BITS><<<blocks, ROW_THREADS>>>(words, word_stride, tile_stride,
									       encoded, rows, K, centre, unit,
									       row_scales);
		else
			floor_guard<T3_SYMBOL_BITS><<<blocks, ROW_THREADS>>>(words, word_stride, tile_stride, encoded,
									     rows, K, centre, unit, row_scales);
		status = cudaGetLastError();
	}
	/* clang-format on */
	if (status == cudaSuccess)
		status = cudaMemcpyFromSymbol(&amplified, floor_amplified,
					      sizeof(amplified));
	if (status != cudaSuccess)
		return (int)status;
	return amplified == 0 ? 0 : FITQ_FLOOR_AMPLIFIED;
}

/* fitq_cuda_matrix(device, kS, keep, N, K, sign_out bits [N / 32], unit, centre, words [tiles][kS * 2], row_scales
 * fp16 [N], sse): the rows given so far rotated on the outputs, their row scales and targets, the search; words in
 * FORMAT.md 5.1's tile order. 0, the CUDA error, or FITQ_FLOOR_AMPLIFIED (nothing written): a row decoded worse
 * than all zeros (floor_guard). */
extern "C" int fitq_cuda_matrix(int device, int symbol_bits, int keep, int N,
				int K, const uint32_t *sign_out, float unit,
				float centre, uint32_t *words_host,
				uint16_t *row_scales_host, double *sse_host)
{
	static size_t sign_out_bytes = 0, scale_bytes = 0, target_bytes = 0,
		      sse_bytes = 0;
	cudaError_t status = cudaSetDevice(device);
	const long tiles = (long)(N / TILE_SIDE) * (K / TILE_SIDE);
	const int word_count = TILE_STEPS * symbol_bits / WORD_BITS;
	if (status == cudaSuccess)
		status = grow((void **)&card.sign_out, &sign_out_bytes,
			      (size_t)N / SIGN_WORD_BITS * sizeof(uint32_t));
	if (status == cudaSuccess)
		status = grow((void **)&card.row_scales, &scale_bytes,
			      (size_t)N * sizeof(__half_raw));
	if (status == cudaSuccess)
		status = grow((void **)&card.targets, &target_bytes,
			      (size_t)tiles * TILE_VALUES * sizeof(float));
	if (status == cudaSuccess)
		status = grow((void **)&card.words, &card.words_bytes,
			      (size_t)tiles * word_count * sizeof(uint32_t));
	if (status == cudaSuccess)
		status = grow((void **)&card.sse, &sse_bytes,
			      (size_t)tiles * sizeof(float));
	if (status == cudaSuccess)
		status = cudaMemcpy(card.sign_out, sign_out,
				    (size_t)N / SIGN_WORD_BITS *
					    sizeof(uint32_t),
				    cudaMemcpyHostToDevice);
	if (status != cudaSuccess)
		return (int)status;
	const long warps = (long)K * (N / TRANSFORM);
	/* clang-format off */
	rotate_columns<<<(unsigned)((warps * WARP + ROW_THREADS - 1) /
				    ROW_THREADS),
			 ROW_THREADS>>>(card.rotated, N, K, card.sign_out);
	row_targets<<<N, ROW_THREADS>>>(card.rotated, N, K, unit, centre,
					  card.row_scales, card.targets);
	/* clang-format on */
	status = cudaGetLastError();
	/* fitq_cuda_weights' column weights when given for this K */
	const float *const weights =
		card.weighted_columns == K ? card.weights : nullptr;
	if (status == cudaSuccess)
		status = card.weighted_columns != 0 &&
					 card.weighted_columns != K ?
				 cudaErrorInvalidValue :
			 symbol_bits == T2_SYMBOL_BITS ?
				 launch<T2_SYMBOL_BITS>(
					 keep, tiles, card.targets, card.words,
					 card.sse, weights, K / TILE_SIDE) :
			 symbol_bits == T2P5_SYMBOL_BITS ?
				 launch<T2P5_SYMBOL_BITS>(
					 keep, tiles, card.targets, card.words,
					 card.sse, weights, K / TILE_SIDE) :
			 symbol_bits == T3_SYMBOL_BITS ?
				 launch<T3_SYMBOL_BITS>(
					 keep, tiles, card.targets, card.words,
					 card.sse, weights, K / TILE_SIDE) :
				 cudaErrorInvalidValue;
	if (status == cudaSuccess)
		status = cudaDeviceSynchronize();
	if (status != cudaSuccess)
		return (int)status;
	const int floor_status = guard_floor(symbol_bits, card.words, tiles, 1,
					     card.rotated, N, K, centre, unit,
					     card.row_scales);
	if (floor_status != 0)
		return floor_status;
	/* words [word][tile] on the card: to [tile][word] through the host */
	uint32_t *by_word = new uint32_t[(size_t)tiles * word_count];
	float *sse = new float[tiles];
	status = cudaMemcpy(by_word, card.words,
			    (size_t)tiles * word_count * sizeof(uint32_t),
			    cudaMemcpyDeviceToHost);
	if (status == cudaSuccess)
		status = cudaMemcpy(sse, card.sse,
				    (size_t)tiles * sizeof(float),
				    cudaMemcpyDeviceToHost);
	if (status == cudaSuccess)
		status = cudaMemcpy(row_scales_host, card.row_scales,
				    (size_t)N * sizeof(uint16_t),
				    cudaMemcpyDeviceToHost);
	if (status == cudaSuccess) {
		double total = 0.0;
		for (long tile = 0; tile < tiles; tile++) {
			for (int word = 0; word < word_count; word++)
				words_host[tile * word_count + word] =
					by_word[(size_t)word * tiles + tile];
			total += sse[tile];
		}
		*sse_host = total;
	}
	delete[] by_word;
	delete[] sse;
	return (int)status;
}

/* fitq_cuda_weights(device, K, weights [K] or NULL): the next matrices of K inputs score each value's squared error
 * times its column's weight (a sensitivity: the inputs' mean squares in the rotated basis, fitq_encode.py --stats);
 * NULL or K 0: plain squared errors. A matrix of another K than the weights' is refused. 0 or the CUDA error. */
extern "C" int fitq_cuda_weights(int device, int K, const float *weights)
{
	cudaError_t status = cudaSetDevice(device);
	if (status == cudaSuccess && card.device != device) {
		card.device = device;
		status = load_tables();
	}
	card.weighted_columns = 0;
	if (status != cudaSuccess || weights == nullptr || K == 0)
		return (int)status;
	status = grow((void **)&card.weights, &card.weights_bytes,
		      (size_t)K * sizeof(float));
	if (status == cudaSuccess)
		status = cudaMemcpy(card.weights, weights,
				    (size_t)K * sizeof(float),
				    cudaMemcpyHostToDevice);
	if (status == cudaSuccess)
		card.weighted_columns = K;
	return (int)status;
}

/* fitq_trellis.c's value order: hash bytes sorted by value 0, and each phase constant's inverse mod 256 */
static cudaError_t load_tables(void)
{
	uint8_t bytes[BYTE_VALUES], values[BYTE_VALUES], inverses[PHASES];
	int count = 0;
	for (uint32_t value = 0; value < BYTE_VALUES; value++)
		for (uint32_t byte = 0; byte < BYTE_VALUES; byte++)
			if (((byte + (byte & SYAV_MASK) +
			      ((byte & SYAV_LOW_BITS) << NIBBLE_BITS)) &
			     BYTE_MASK) == value) {
				bytes[count] = (uint8_t)byte;
				values[count++] = (uint8_t)value;
			}
	const uint32_t constants[PHASES] = { SYAV_PHASE_MULTIPLIER_0,
					     SYAV_PHASE_MULTIPLIER_1,
					     SYAV_PHASE_MULTIPLIER_2,
					     SYAV_PHASE_MULTIPLIER_3 };
	for (int phase = 0; phase < PHASES; phase++) {
		uint32_t inverse = 1;
		for (int round = 0; round < INVERSE_ROUNDS; round++)
			inverse *= NEWTON_SCALE - constants[phase] * inverse;
		inverses[phase] = (uint8_t)inverse;
	}
	cudaError_t status =
		cudaMemcpyToSymbol(sorted_bytes, bytes, sizeof bytes);
	if (status == cudaSuccess)
		status = cudaMemcpyToSymbol(sorted_values, values,
					    sizeof values);
	if (status == cudaSuccess)
		status = cudaMemcpyToSymbol(byte_inverses, inverses,
					    sizeof inverses);
	if (status == cudaSuccess)
		status = cudaMemcpyToSymbol(card_tail, &host_tail,
					    sizeof host_tail);
	return status;
}

extern "C" int fitq_cuda_encode(int device, int symbol_bits, int keep,
				long tiles, const float *targets_host,
				uint32_t *words_host, float *sse_host)
{
	cudaError_t status = cudaSetDevice(device);
	if (status != cudaSuccess)
		return (int)status;
	const int word_count = TILE_STEPS * symbol_bits / WORD_BITS;
	float *targets = nullptr, *sse = nullptr;
	uint32_t *words = nullptr;
	const size_t target_bytes = (size_t)tiles * TILE_VALUES * sizeof(float);
	if ((status = cudaMalloc(&targets, target_bytes)) != cudaSuccess ||
	    (status = cudaMalloc(&words, (size_t)tiles * word_count *
						 sizeof(uint32_t))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&sse, (size_t)tiles * sizeof(float))) !=
		    cudaSuccess)
		goto done;
	if ((status = cudaMemcpy(targets, targets_host, target_bytes,
				 cudaMemcpyHostToDevice)) != cudaSuccess ||
	    (status = load_tables()) != cudaSuccess)
		goto done;
	status = symbol_bits == T2_SYMBOL_BITS ?
			 launch<T2_SYMBOL_BITS>(keep, tiles, targets, words,
						sse) :
		 symbol_bits == T2P5_SYMBOL_BITS ?
			 launch<T2P5_SYMBOL_BITS>(keep, tiles, targets, words,
						  sse) :
		 symbol_bits == T3_SYMBOL_BITS ?
			 launch<T3_SYMBOL_BITS>(keep, tiles, targets, words,
						sse) :
			 cudaErrorInvalidValue;
	if (status == cudaSuccess)
		status = cudaDeviceSynchronize();
	if (status == cudaSuccess)
		status = cudaMemcpy(words_host, words,
				    (size_t)tiles * word_count *
					    sizeof(uint32_t),
				    cudaMemcpyDeviceToHost);
	if (status == cudaSuccess)
		status = cudaMemcpy(sse_host, sse,
				    (size_t)tiles * sizeof(float),
				    cudaMemcpyDeviceToHost);
done:
	cudaFree(targets);
	cudaFree(words);
	cudaFree(sse);
	return (int)status;
}

/* ---- block LDLQ (fitq_ldlq.py): QTIP's BlockLDLQ, the error feedback of the spec's converter. With the input
 * Hessian H = M D M^T (M unit upper block triangular in 16-column blocks), a matrix's 16-column blocks are searched in
 * turn, block j's targets the values minus the earlier blocks' errors times M's blocks above j: the proxy error
 * tr(dW H dW^T) is then each block's own search error in D's metric. Several experts' matrices step together, so a
 * launch searches experts x N / 16 tiles. ---- */
#define LDLQ_THREADS 256
#define LDLQ_BLOCK_COLUMNS 16 /* a block: a tile's columns */

/* block `block`'s targets [value p][tile] from the moved values T [experts][N][K], tile = expert N / 16 + row / 16 */
__global__ void ldlq_targets(const float *moved, long tiles, int K, int block,
			     float centre, float *targets)
{
	const long index = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (index >= tiles * TILE_VALUES)
		return;
	const long tile = index % tiles;
	const int value = (int)(index / tiles);
	const long row = tile * TILE_SIDE + value / TILE_SIDE;
	targets[index] = moved[row * K + LDLQ_BLOCK_COLUMNS * block +
			       value % TILE_SIDE] +
			 centre;
}

/* A searched tile's words [word][tiles] decoded (FORMAT.md 6.2's walk; the tail-biting window starts at the path's
 * own end state): its errors against the values V into delta [experts][N][16] and the expert's sum, its words to
 * words_out [experts][N / 16 x K / 16][word] in the file's tile order, its codes q to codes [experts][N][K] (when
 * not null). */
template <int SYMBOL_BITS>
__global__ void ldlq_settle(const uint32_t *words, long tiles, int row_tiles,
			   int K, int block, float centre, const float *values,
			   float *delta, uint32_t *words_out, float *sse,
			   uint8_t *codes)
{
	constexpr int word_count = TILE_STEPS * SYMBOL_BITS / WORD_BITS;
	constexpr uint32_t state_mask = (1u << (WINDOW_BITS - SYMBOL_BITS)) - 1u;
	const long tile = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (tile >= tiles)
		return;
	const long expert = tile / row_tiles, row_tile = tile % row_tiles;
	const long column_tiles = K / TILE_SIDE;
	uint32_t word[word_count];
	for (int index = 0; index < word_count; index++) {
		word[index] = words[index * tiles + tile];
		words_out[((expert * row_tiles + row_tile) * column_tiles +
			   block) *
				  word_count +
			  index] = word[index];
	}
	uint32_t symbols[TILE_STEPS];
	uint32_t window = 0;
	for (int step = 0; step < TILE_STEPS; step++) {
		uint32_t symbol = 0;
		for (int bit = 0; bit < SYMBOL_BITS; bit++) {
			const int at = step * SYMBOL_BITS + bit;
			symbol = (symbol << 1) |
				 ((word[at / WORD_BITS] >>
				   (WORD_BITS - 1 - at % WORD_BITS)) &
				  1u);
		}
		symbols[step] = symbol;
		window = (window << SYMBOL_BITS) | symbol;
	}
	window &= state_mask;
	float error = 0.0f;
	for (int step = 0; step < TILE_STEPS; step++) {
		window = (window << SYMBOL_BITS) | symbols[step];
		const uint32_t hashed =
			window * syav_constants[step & PHASE_MASK];
		const uint32_t mixed =
			(hashed & SYAV_MASK) * SYAV_MULTIPLIER + hashed;
		for (int value = 0; value < STEP_VALUES; value++) {
			const int place = STEP_VALUES * step + value;
			const long row = (expert * row_tiles + row_tile) *
						 TILE_SIDE +
					 place / TILE_SIDE;
			const uint32_t code =
				(mixed >> (BYTE_BITS * value)) & BYTE_MASK;
			const long at = row * K + LDLQ_BLOCK_COLUMNS * block +
					place % TILE_SIDE;
			const float difference =
				((float)code - centre) - values[at];
			if (codes != nullptr)
				codes[at] = (uint8_t)code;
			delta[row * LDLQ_BLOCK_COLUMNS + place % TILE_SIDE] =
				difference;
			error += difference * difference;
		}
	}
	atomicAdd(sse + expert, error);
}

/* T[e][row][c] -= sum_i delta[e][row][i] M[e][16 block + i][c] for every column c after block `block` */
__global__ void ldlq_feedback(float *moved, const float *delta,
			      const float *factors, int N, int K, int block,
			      long count)
{
	const long index = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (index >= count)
		return;
	const int first = LDLQ_BLOCK_COLUMNS * (block + 1),
		  remaining = K - first;
	const int column = first + (int)(index % remaining);
	const long row = index / remaining, expert = row / N;
	const float *const errors = delta + row * LDLQ_BLOCK_COLUMNS;
	const float *const factor = factors + expert * K * (long)K +
				    (long)LDLQ_BLOCK_COLUMNS * block * K +
				    column;
	float sum = 0.0f;
#pragma unroll
	for (int index_in = 0; index_in < LDLQ_BLOCK_COLUMNS; index_in++)
		sum = fmaf(errors[index_in], factor[(long)index_in * K], sum);
	moved[row * K + column] -= sum;
}

/* One block a row: values[row][K] = rotated / (unit s_row), the row's values in units before the centre */
__global__ void row_values(const float *rotated, int K, float unit,
			   const __half_raw *row_scales, float *values)
{
	const long row = blockIdx.x;
	const float step = unit * __half2float(__half(row_scales[row]));
	for (int column = threadIdx.x; column < K; column += ROW_THREADS)
		values[row * K + column] = rotated[row * K + column] / step;
}

/* fitq_cuda_values(device, N, K, sign_out bits [N / 32], unit, values [N][K] float, row_scales fp16 [N]): the rows
 * given so far (fitq_cuda_rows) rotated on the outputs, their row scales and values in units (row_targets' division,
 * without the centre). 0 or the CUDA error. */
extern "C" int fitq_cuda_values(int device, int N, int K,
				const uint32_t *sign_out, float unit,
				float *values_host, uint16_t *row_scales_host)
{
	static size_t sign_out_bytes = 0, scale_bytes = 0, target_bytes = 0,
		      values_bytes = 0;
	static float *values = nullptr;
	cudaError_t status = cudaSetDevice(device);
	const long tiles = (long)(N / TILE_SIDE) * (K / TILE_SIDE);
	if (status == cudaSuccess)
		status = grow((void **)&card.sign_out, &sign_out_bytes,
			      (size_t)N / SIGN_WORD_BITS * sizeof(uint32_t));
	if (status == cudaSuccess)
		status = grow((void **)&card.row_scales, &scale_bytes,
			      (size_t)N * sizeof(__half_raw));
	if (status == cudaSuccess)
		status = grow((void **)&card.targets, &target_bytes,
			      (size_t)tiles * TILE_VALUES * sizeof(float));
	if (status == cudaSuccess)
		status = grow((void **)&values, &values_bytes,
			      (size_t)N * K * sizeof(float));
	if (status == cudaSuccess)
		status = cudaMemcpy(card.sign_out, sign_out,
				    (size_t)N / SIGN_WORD_BITS *
					    sizeof(uint32_t),
				    cudaMemcpyHostToDevice);
	if (status != cudaSuccess)
		return (int)status;
	const long warps = (long)K * (N / TRANSFORM);
	/* clang-format off */
	rotate_columns<<<(unsigned)((warps * WARP + ROW_THREADS - 1) /
				    ROW_THREADS),
			 ROW_THREADS>>>(card.rotated, N, K, card.sign_out);
	row_targets<<<N, ROW_THREADS>>>(card.rotated, N, K, unit, 0.0f,
					  card.row_scales, card.targets);
	row_values<<<N, ROW_THREADS>>>(card.rotated, K, unit, card.row_scales,
				       values);
	/* clang-format on */
	status = cudaGetLastError();
	if (status == cudaSuccess)
		status = cudaMemcpy(values_host, values,
				    (size_t)N * K * sizeof(float),
				    cudaMemcpyDeviceToHost);
	if (status == cudaSuccess)
		status = cudaMemcpy(row_scales_host, card.row_scales,
				    (size_t)N * sizeof(uint16_t),
				    cudaMemcpyDeviceToHost);
	return (int)status;
}

template <int SYMBOL_BITS>
static cudaError_t ldlq_blocks(int keep, int experts, int N, int K,
			       float centre, const float *values, float *moved,
			       const float *factors, float *targets,
			       uint32_t *words, float *tile_sse, float *delta,
			       uint32_t *words_out, float *sse, uint8_t *codes)
{
	const int row_tiles = N / TILE_SIDE, blocks = K / LDLQ_BLOCK_COLUMNS;
	const long tiles = (long)experts * row_tiles;
	cudaError_t status = cudaSuccess;
	for (int block = 0; block < blocks && status == cudaSuccess; block++) {
		/* clang-format off */
		ldlq_targets<<<(unsigned)((tiles * TILE_VALUES + LDLQ_THREADS - 1) / LDLQ_THREADS),
			       LDLQ_THREADS>>>(moved, tiles, K, block, centre, targets);
		status = launch<SYMBOL_BITS>(keep, tiles, targets, words, tile_sse);
		if (status != cudaSuccess)
			break;
		ldlq_settle<SYMBOL_BITS><<<(unsigned)((tiles + LDLQ_THREADS - 1) / LDLQ_THREADS),
					   LDLQ_THREADS>>>(words, tiles, row_tiles, K, block, centre, values,
							   delta, words_out, sse, codes);
		const long count = (long)experts * N * (K - LDLQ_BLOCK_COLUMNS * (block + 1));
		if (count > 0)
			ldlq_feedback<<<(unsigned)((count + LDLQ_THREADS - 1) / LDLQ_THREADS),
					LDLQ_THREADS>>>(moved, delta, factors, N, K, block, count);
		/* clang-format on */
		status = cudaGetLastError();
	}
	return status;
}

/* fitq_cuda_ldlq(device, kS, keep, experts, N, K, values [experts][N][K] float (fitq_cuda_values'), factors
 * [experts][K][K] float (M, row-major), centre, words [experts][N / 16 x K / 16][kS * 2] in the file's tile order,
 * sse [experts] (units^2 against the values), codes [experts][N][K] u8 or NULL (each value's code q, the decoded
 * value q - centre: a scale refit's)): block LDLQ of `experts` matrices together. A factor of I gives
 * fitq_cuda_matrix's words. 0, the CUDA error, or FITQ_FLOOR_AMPLIFIED (nothing written): a row decoded worse than
 * all zeros (floor_guard, in units). */
extern "C" int fitq_cuda_ldlq(int device, int symbol_bits, int keep,
			      int experts, int N, int K,
			      const float *values_host,
			      const float *factors_host, float centre,
			      uint32_t *words_host, double *sse_host,
			      uint8_t *codes_host)
{
	cudaError_t status = cudaSetDevice(device);
	if (status == cudaSuccess && card.device != device) {
		card.device = device;
		status = load_tables();
	}
	if (status != cudaSuccess)
		return (int)status;
	const int word_count = TILE_STEPS * symbol_bits / WORD_BITS;
	const long tiles = (long)experts * (N / TILE_SIDE),
		   matrix = (long)experts * N * K;
	const size_t all_words = (size_t)experts * (N / TILE_SIDE) *
				 (K / TILE_SIDE) * word_count;
	float *values = nullptr, *moved = nullptr, *factors = nullptr,
	      *targets = nullptr, *tile_sse = nullptr, *delta = nullptr,
	      *sse = nullptr;
	uint32_t *words = nullptr, *words_out = nullptr;
	uint8_t *codes = nullptr;
	const long all_rows = (long)experts * N;
	/* guard_floor's: 0, FITQ_FLOOR_AMPLIFIED or the CUDA error */
	int floor_status = 0;
	float *const sums = new float[experts];
	if ((status = cudaMalloc(&values, matrix * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&moved, matrix * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&factors, (size_t)experts * K * K *
						   sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&targets, (size_t)tiles * TILE_VALUES *
						   sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&tile_sse, (size_t)tiles * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&delta, (size_t)experts * N *
						 LDLQ_BLOCK_COLUMNS *
						 sizeof(float))) != cudaSuccess ||
	    (status = cudaMalloc(&sse, (size_t)experts * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&words, (size_t)tiles * word_count *
						 sizeof(uint32_t))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&words_out, all_words * sizeof(uint32_t))) !=
		    cudaSuccess ||
	    (codes_host != nullptr &&
	     (status = cudaMalloc(&codes, (size_t)matrix)) != cudaSuccess))
		goto done;
	if ((status = cudaMemcpy(values, values_host, matrix * sizeof(float),
				 cudaMemcpyHostToDevice)) != cudaSuccess ||
	    (status = cudaMemcpy(moved, values_host, matrix * sizeof(float),
				 cudaMemcpyHostToDevice)) != cudaSuccess ||
	    (status = cudaMemcpy(factors, factors_host,
				 (size_t)experts * K * K * sizeof(float),
				 cudaMemcpyHostToDevice)) != cudaSuccess ||
	    (status = cudaMemset(sse, 0, (size_t)experts * sizeof(float))) !=
		    cudaSuccess)
		goto done;
	status = symbol_bits == T2_SYMBOL_BITS ?
			 ldlq_blocks<T2_SYMBOL_BITS>(keep, experts, N, K,
						     centre, values, moved,
						     factors, targets, words,
						     tile_sse, delta, words_out,
						     sse, codes) :
		 symbol_bits == T2P5_SYMBOL_BITS ?
			 ldlq_blocks<T2P5_SYMBOL_BITS>(keep, experts, N, K,
						       centre, values, moved,
						       factors, targets, words,
						       tile_sse, delta,
						       words_out, sse, codes) :
		 symbol_bits == T3_SYMBOL_BITS ?
			 ldlq_blocks<T3_SYMBOL_BITS>(keep, experts, N, K,
						     centre, values, moved,
						     factors, targets, words,
						     tile_sse, delta, words_out,
						     sse, codes) :
			 cudaErrorInvalidValue;
	if (status == cudaSuccess)
		status = cudaDeviceSynchronize();
	if (status == cudaSuccess)
		floor_status = guard_floor(symbol_bits, words_out, 1,
					   word_count, values, all_rows, K,
					   centre, 1.0f, nullptr);
	if (status == cudaSuccess && floor_status == 0)
		status = cudaMemcpy(words_host, words_out,
				    all_words * sizeof(uint32_t),
				    cudaMemcpyDeviceToHost);
	if (status == cudaSuccess)
		status = cudaMemcpy(sums, sse, (size_t)experts * sizeof(float),
				    cudaMemcpyDeviceToHost);
	if (status == cudaSuccess && floor_status == 0 && codes_host != nullptr)
		status = cudaMemcpy(codes_host, codes, (size_t)matrix,
				    cudaMemcpyDeviceToHost);
	for (int expert = 0;
	     expert < experts && status == cudaSuccess && floor_status == 0;
	     expert++)
		sse_host[expert] = sums[expert];
done:
	delete[] sums;
	cudaFree(values);
	cudaFree(moved);
	cudaFree(factors);
	cudaFree(targets);
	cudaFree(tile_sse);
	cudaFree(delta);
	cudaFree(sse);
	cudaFree(words);
	cudaFree(words_out);
	cudaFree(codes);
	return status != cudaSuccess ? (int)status : floor_status;
}

/* ---- Input Hessians on the tensor cores (fitq_ldlq.py --card-hessians). An expert's gate/up Hessian is
 * sum_r w_r^2 x_r x_r^T over its routed rows x (the capture's bfloat16, exact) and its down Hessian
 * sum_r w_r^2 a_r a_r^T over a = SwiGLU(w1 x, w3 x) (the native weights, exact in bfloat16; the engine's clamp).
 * Products are bfloat16 with float sums (WMMA 16 x 16 x 16); an operand that is not exact in bfloat16 (w^2 x, w a)
 * is split into hi + lo bfloat16 halves, the missing products stacked along the sum: X^T (hi + lo) = [X; X]^T [hi;
 * lo] and v v^T = [hi; hi; lo; lo]^T [hi; lo; hi; lo]. The tensor cores' float accumulation truncates (its error grows
 * with a sum's length: 2.5e-4 of the Hessian at 68,811 rows), so each GRAM_SPAN of the sum starts from zero on the
 * tensor cores and joins the float sums by a compensated (Kahan) addition, its carry kept on the card between calls.
 * Rows are taken GRAM_CHUNK_ROWS at a time (the last padded with zero rows to a warp's block); the Hessian stays on
 * the card between chunks. The basis is the original one: the caller rotates (FORMAT.md 7.1) and normalises. ---- */
#define GRAM_SIDE 16 /* a WMMA fragment's side */
#define GRAM_WARP_SIDE 32 /* a warp's block of the product: 2 x 2 fragments */
#define GRAM_FRAGMENTS (GRAM_WARP_SIDE / GRAM_SIDE)
#define GRAM_THREADS 256
#define GRAM_CHUNK_ROWS 8192 /* rows a chunk (a multiple of GRAM_WARP_SIDE) */
#define INPUT_STACK 2 /* [x; x] against [hi; lo] */
#define DOWN_STACK 4 /* [hi; hi; lo; lo] against [hi; lo; hi; lo] */
#define GRAM_SPAN 128 /* terms summed on the tensor cores at a time */
#define BF16_BYTES 2
#define W13_PROJECTIONS 2 /* w13: w1's rows (the gate), then w3's (up) */
enum stack_block {
	THIRD_BLOCK = 2,
	FOURTH_BLOCK
}; /* a stack's blocks of rows x I after its first two */

/* c [M][N] += op(a) op(b) over `depth` (a multiple of 16): op(a)(i, k) = a[k * lda + i] when A_COLUMNS (else
 * a[i * lda + k]), op(b)(k, j) = b[j * ldb + k] when B_COLUMNS (else b[k * ldb + j]); a warp a 32 x 32 block; spans of
 * GRAM_SPAN terms summed on the tensor cores, then added to c by Kahan's sum with carry [M][N] (nullptr: a carry from
 * zero, dropped at the end) */
template <bool A_COLUMNS, bool B_COLUMNS>
__global__ void gram_products(const __nv_bfloat16 *a, long lda,
			      const __nv_bfloat16 *b, long ldb, float *c,
			      float *carry, int M, int N, long depth)
{
	using namespace nvcuda;
	using a_layout = typename std::conditional<A_COLUMNS, wmma::col_major,
						   wmma::row_major>::type;
	using b_layout = typename std::conditional<B_COLUMNS, wmma::col_major,
						   wmma::row_major>::type;
	const long warp = ((long)blockIdx.x * blockDim.x + threadIdx.x) / WARP;
	const int column_blocks = N / GRAM_WARP_SIDE;
	const long row = warp / column_blocks * GRAM_WARP_SIDE,
		   column = warp % column_blocks * GRAM_WARP_SIDE;
	if (row >= M)
		return;
	using sum_fragment = wmma::fragment<wmma::accumulator, GRAM_SIDE,
					    GRAM_SIDE, GRAM_SIDE, float>;
	sum_fragment sums[GRAM_FRAGMENTS][GRAM_FRAGMENTS],
		carries[GRAM_FRAGMENTS][GRAM_FRAGMENTS],
		span[GRAM_FRAGMENTS][GRAM_FRAGMENTS];
	for (int i = 0; i < GRAM_FRAGMENTS; i++)
		for (int j = 0; j < GRAM_FRAGMENTS; j++) {
			const long at = (row + GRAM_SIDE * i) * N + column +
					GRAM_SIDE * j;
			wmma::load_matrix_sync(sums[i][j], c + at, N,
					       wmma::mem_row_major);
			if (carry != nullptr)
				wmma::load_matrix_sync(carries[i][j],
						       carry + at, N,
						       wmma::mem_row_major);
			else
				wmma::fill_fragment(carries[i][j], 0.0f);
		}
	for (long first = 0; first < depth; first += GRAM_SPAN) {
		for (int i = 0; i < GRAM_FRAGMENTS; i++)
			for (int j = 0; j < GRAM_FRAGMENTS; j++)
				wmma::fill_fragment(span[i][j], 0.0f);
		const long last =
			first + GRAM_SPAN < depth ? first + GRAM_SPAN : depth;
		for (long k = first; k < last; k += GRAM_SIDE) {
			wmma::fragment<wmma::matrix_a, GRAM_SIDE, GRAM_SIDE,
				       GRAM_SIDE, __nv_bfloat16, a_layout>
				left[GRAM_FRAGMENTS];
			wmma::fragment<wmma::matrix_b, GRAM_SIDE, GRAM_SIDE,
				       GRAM_SIDE, __nv_bfloat16, b_layout>
				right[GRAM_FRAGMENTS];
			for (int i = 0; i < GRAM_FRAGMENTS; i++) {
				const long at = row + GRAM_SIDE * i;
				wmma::load_matrix_sync(
					left[i],
					A_COLUMNS ? a + k * lda + at :
						    a + at * lda + k,
					lda);
			}
			for (int j = 0; j < GRAM_FRAGMENTS; j++) {
				const long at = column + GRAM_SIDE * j;
				wmma::load_matrix_sync(
					right[j],
					B_COLUMNS ? b + at * ldb + k :
						    b + k * ldb + at,
					ldb);
			}
			for (int i = 0; i < GRAM_FRAGMENTS; i++)
				for (int j = 0; j < GRAM_FRAGMENTS; j++)
					wmma::mma_sync(span[i][j], left[i],
						       right[j], span[i][j]);
		}
		for (int i = 0; i < GRAM_FRAGMENTS; i++)
			for (int j = 0; j < GRAM_FRAGMENTS; j++)
				for (int t = 0; t < span[i][j].num_elements;
				     t++) {
					const float term = span[i][j].x[t] -
							   carries[i][j].x[t],
						    total = sums[i][j].x[t] +
							    term;
					carries[i][j].x[t] =
						(total - sums[i][j].x[t]) -
						term;
					sums[i][j].x[t] = total;
				}
	}
	for (int i = 0; i < GRAM_FRAGMENTS; i++)
		for (int j = 0; j < GRAM_FRAGMENTS; j++) {
			const long at = (row + GRAM_SIDE * i) * N + column +
					GRAM_SIDE * j;
			wmma::store_matrix_sync(c + at, sums[i][j], N,
						wmma::mem_row_major);
			if (carry != nullptr)
				wmma::store_matrix_sync(carry + at,
							carries[i][j], N,
							wmma::mem_row_major);
		}
}

template <bool A_COLUMNS, bool B_COLUMNS>
static cudaError_t gram_launch(const __nv_bfloat16 *a, long lda,
			       const __nv_bfloat16 *b, long ldb, float *c,
			       float *carry, int M, int N, long depth)
{
	const long warps = (long)(M / GRAM_WARP_SIDE) * (N / GRAM_WARP_SIDE);
	/* clang-format off */
	gram_products<A_COLUMNS, B_COLUMNS><<<(unsigned)((warps * WARP + GRAM_THREADS - 1) / GRAM_THREADS),
					      GRAM_THREADS>>>(a, lda, b, ldb, c, carry, M, N, depth);
	/* clang-format on */
	return cudaGetLastError();
}

/* value as hi + lo bfloat16 halves */
__device__ __forceinline__ void split_halves(float value, __nv_bfloat16 *hi,
					     __nv_bfloat16 *lo)
{
	*hi = __float2bfloat16_rn(value);
	*lo = __float2bfloat16_rn(value - __bfloat162float(*hi));
}

/* the gate/up stacks of a chunk: left [2 rows][K] = [x; x], right [2 rows][K] = [hi; lo] of w^2 x */
__global__ void input_stacks(const __nv_bfloat16 *x, const float *weights,
			     long rows, int K, __nv_bfloat16 *left,
			     __nv_bfloat16 *right)
{
	const long index = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (index >= rows * K)
		return;
	const long row = index / K;
	const float weight = weights[row];
	left[index] = left[rows * K + index] = x[index];
	split_halves(weight * weight * __bfloat162float(x[index]),
		     right + index, right + rows * K + index);
}

/* the down stacks of a chunk from its products [rows][2 I] (w1's, then w3's): v = w SwiGLU, left [4 rows][I] =
 * [hi; hi; lo; lo], right = [hi; lo; hi; lo] */
__global__ void down_stacks(const float *products, const float *weights,
			    long rows, int I, float limit,
			    __nv_bfloat16 *left, __nv_bfloat16 *right)
{
	const long index = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (index >= rows * I)
		return;
	const long row = index / I, column = index % I;
	const float gate =
		fminf(products[row * W13_PROJECTIONS * I + column], limit);
	const float up = fminf(
		fmaxf(products[row * W13_PROJECTIONS * I + I + column], -limit),
		limit);
	__nv_bfloat16 hi, lo;
	split_halves(weights[row] * (gate / (1.0f + expf(-gate)) * up), &hi,
		     &lo);
	left[index] = left[rows * I + index] = right[index] =
		right[THIRD_BLOCK * rows * I + index] = hi;
	left[THIRD_BLOCK * rows * I + index] =
		left[FOURTH_BLOCK * rows * I + index] =
			right[rows * I + index] =
				right[FOURTH_BLOCK * rows * I + index] = lo;
}

/* the chunk's rows to the card, zero rows after `rows` up to the chunk's padded count */
static cudaError_t chunk_rows(const uint16_t *x_host, const float *weights_host,
			      long rows, long padded, int K,
			      __nv_bfloat16 *x, float *weights)
{
	cudaError_t status = cudaMemcpy(x, x_host,
					(size_t)rows * K * sizeof(uint16_t),
					cudaMemcpyHostToDevice);
	if (status == cudaSuccess && padded > rows)
		status = cudaMemset(x + rows * K, 0,
				    (size_t)(padded - rows) * K *
					    sizeof(uint16_t));
	if (status == cudaSuccess)
		status = cudaMemcpy(weights, weights_host,
				    (size_t)rows * sizeof(float),
				    cudaMemcpyHostToDevice);
	if (status == cudaSuccess && padded > rows)
		status = cudaMemset(weights + rows, 0,
				    (size_t)(padded - rows) * sizeof(float));
	return status;
}

/* rows padded to a warp's block (the products' rows in the down Hessian's first product) */
static long padded_rows(long rows)
{
	return (rows + GRAM_WARP_SIDE - 1) / GRAM_WARP_SIDE * GRAM_WARP_SIDE;
}

/* fitq_cuda_input_gram(device, rows, K, x bfloat16 [rows][K], weights float [rows], gram float [K][K]): gram =
 * sum_r w_r^2 x_r x_r^T on the tensor cores. 0 or the CUDA error. */
extern "C" int fitq_cuda_input_gram(int device, long rows, int K,
				    const uint16_t *x_host,
				    const float *weights_host, float *gram_host)
{
	cudaError_t status = cudaSetDevice(device);
	const long chunk = rows < GRAM_CHUNK_ROWS ? padded_rows(rows) :
						    GRAM_CHUNK_ROWS;
	__nv_bfloat16 *x = nullptr, *left = nullptr, *right = nullptr;
	float *weights = nullptr, *gram = nullptr, *carry = nullptr;
	if (status != cudaSuccess ||
	    (status = cudaMalloc(&x, (size_t)chunk * K * BF16_BYTES)) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&left, (size_t)INPUT_STACK * chunk * K *
						BF16_BYTES)) != cudaSuccess ||
	    (status = cudaMalloc(&right, (size_t)INPUT_STACK * chunk * K *
						 BF16_BYTES)) != cudaSuccess ||
	    (status = cudaMalloc(&weights, (size_t)chunk * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&gram, (size_t)K * K * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMemset(gram, 0, (size_t)K * K * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&carry, (size_t)K * K * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMemset(carry, 0, (size_t)K * K * sizeof(float))) !=
		    cudaSuccess)
		goto done;
	for (long first = 0; first < rows && status == cudaSuccess;
	     first += chunk) {
		const long taken = rows - first < chunk ? rows - first : chunk,
			   padded = padded_rows(taken);
		status = chunk_rows(x_host + first * K, weights_host + first,
				    taken, padded, K, x, weights);
		if (status != cudaSuccess)
			break;
		/* clang-format off */
		input_stacks<<<(unsigned)((padded * K + GRAM_THREADS - 1) / GRAM_THREADS),
			       GRAM_THREADS>>>(x, weights, padded, K, left, right);
		/* clang-format on */
		status = cudaGetLastError();
		if (status == cudaSuccess)
			status = gram_launch<true, false>(left, K, right, K,
							  gram, carry, K, K,
							  INPUT_STACK * padded);
	}
	if (status == cudaSuccess)
		status = cudaMemcpy(gram_host, gram,
				    (size_t)K * K * sizeof(float),
				    cudaMemcpyDeviceToHost);
done:
	cudaFree(x);
	cudaFree(left);
	cudaFree(right);
	cudaFree(weights);
	cudaFree(gram);
	cudaFree(carry);
	return (int)status;
}

/* fitq_cuda_down_gram(device, rows, D, I, x bfloat16 [rows][D], weights float [rows], w13 bfloat16 [2 I][D] (w1's
 * rows, then w3's), limit, gram float [I][I]): gram = sum_r w_r^2 a_r a_r^T, a = SwiGLU(w1 x, w3 x) with the clamp
 * limit, on the tensor cores. 0 or the CUDA error. */
extern "C" int fitq_cuda_down_gram(int device, long rows, int D, int I,
				   const uint16_t *x_host,
				   const float *weights_host,
				   const uint16_t *w13_host, float limit,
				   float *gram_host)
{
	cudaError_t status = cudaSetDevice(device);
	const long chunk = rows < GRAM_CHUNK_ROWS ? padded_rows(rows) :
						    GRAM_CHUNK_ROWS;
	__nv_bfloat16 *x = nullptr, *w13 = nullptr, *left = nullptr,
		      *right = nullptr;
	float *weights = nullptr, *products = nullptr, *gram = nullptr,
	      *carry = nullptr;
	if (status != cudaSuccess ||
	    (status = cudaMalloc(&x, (size_t)chunk * D * BF16_BYTES)) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&w13, (size_t)W13_PROJECTIONS * I * D *
					       BF16_BYTES)) != cudaSuccess ||
	    (status = cudaMalloc(&left, (size_t)DOWN_STACK * chunk * I *
						BF16_BYTES)) != cudaSuccess ||
	    (status = cudaMalloc(&right, (size_t)DOWN_STACK * chunk * I *
						 BF16_BYTES)) != cudaSuccess ||
	    (status = cudaMalloc(&weights, (size_t)chunk * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&products, (size_t)chunk * W13_PROJECTIONS *
						    I * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&gram, (size_t)I * I * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMemset(gram, 0, (size_t)I * I * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&carry, (size_t)I * I * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMemset(carry, 0, (size_t)I * I * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMemcpy(w13, w13_host,
				 (size_t)W13_PROJECTIONS * I * D * BF16_BYTES,
				 cudaMemcpyHostToDevice)) != cudaSuccess)
		goto done;
	for (long first = 0; first < rows && status == cudaSuccess;
	     first += chunk) {
		const long taken = rows - first < chunk ? rows - first : chunk,
			   padded = padded_rows(taken);
		status = chunk_rows(x_host + first * D, weights_host + first,
				    taken, padded, D, x, weights);
		if (status == cudaSuccess)
			status = cudaMemset(products, 0,
					    (size_t)padded * W13_PROJECTIONS *
						    I * sizeof(float));
		if (status == cudaSuccess)
			status = gram_launch<false, true>(
				x, D, w13, D, products, nullptr, padded,
				W13_PROJECTIONS * I, D);
		if (status != cudaSuccess)
			break;
		/* clang-format off */
		down_stacks<<<(unsigned)((padded * I + GRAM_THREADS - 1) / GRAM_THREADS),
			      GRAM_THREADS>>>(products, weights, padded, I, limit, left, right);
		/* clang-format on */
		status = cudaGetLastError();
		if (status == cudaSuccess)
			status = gram_launch<true, false>(left, I, right, I,
							  gram, carry, I, I,
							  DOWN_STACK * padded);
	}
	if (status == cudaSuccess)
		status = cudaMemcpy(gram_host, gram,
				    (size_t)I * I * sizeof(float),
				    cudaMemcpyDeviceToHost);
done:
	cudaFree(x);
	cudaFree(w13);
	cudaFree(left);
	cudaFree(right);
	cudaFree(weights);
	cudaFree(products);
	cudaFree(gram);
	cudaFree(carry);
	return (int)status;
}

/* ---- Input Hessians as integer sums: the same bits on every card (fitq_ldlq.py --integer-hessians; Main, 6 Dec 2026:
 * an expert's words must never depend on the card that encoded it, and the tensor cores' float sums above differ
 * between the PRO and a CMP). The Ozaki scheme on the integer tensor cores. A value v (gate/up: w x, one float product;
 * down: w SwiGLU(w1 x, w3 x), rounded to float once) is cut, against the power of two 2^p above the largest |v| of its
 * column in a chunk of rows, into INTEGER_SLICES int8 slices rounded to nearest: v = 2^p (q_0 2^-6 + q_1 2^-13 + q_2
 * 2^-20 + q_3 2^-27) and a remainder of at most 2^(p - 28), |q| <= 64, each step exact. The slice pairs kept (s + t <
 * INTEGER_SLICES for down's products; every pair in a Hessian, whose diagonal the dropped pairs bias: down's, 8,192
 * rows of a layer 36 expert, 2.2e-6 of float64 with s + t < 4, 2.9e-7 with s = t added, 2.0e-8 with every pair, the
 * host's float32 3.6e-7) are int8 products summed in int32 on the tensor cores, exact and in no order, all pairs of one
 * s + t in one sum (at most INTEGER_SLICES x INTEGER_CHUNK_ROWS x 64^2 < 2^31); each sum becomes a double (exact),
 * scaled by its power of two (exact) and added in s + t order, then scaled by its row's and column's powers (exact) and
 * added to the double result chunk by chunk. Every rounding is an IEEE double one in a fixed order (the _rn intrinsics:
 * no contraction), so sm_80 and sm_120 give the same bits. A Hessian is summed in its upper triangle's blocks only (its
 * (s, t) and (t, s) sums are one integer sum: exactly symmetric). Down's products w1 x, w3 x are formed the same way,
 * each row of x and of w13 against its own power of two over the inputs, and the activation in double by exp_exact
 * (fused multiply-adds, no hardware approximation). A block sums a 128 x 128 tile, its 16 warps 32 x 32 each, the
 * operands staged through shared memory 32 deep. The Hessian returns in double, its lower blocks zero: the caller
 * mirrors and rotates it. ---- */
#define INTEGER_SLICES 4
#define INTEGER_FIRST_BITS 6 /* q_0's scale: |q_0| <= 64 */
#define INTEGER_SLICE_BITS 7 /* each later q's: |q| <= 64 */
#define INTEGER_CHUNK_ROWS 8192 /* 4 x 8192 x 64^2 = 2^27 < 2^31 */
#define INTEGER_TILE 128 /* a block's output tile side */
#define INTEGER_WARPS_SIDE (INTEGER_TILE / GRAM_WARP_SIDE)
#define INTEGER_THREADS (INTEGER_WARPS_SIDE * INTEGER_WARPS_SIDE * WARP)
#define INTEGER_STAGE 32 /* the depth staged at a time */
#define INTEGER_GROUPS (INTEGER_TILE / GRAM_SIDE) /* 16-wide groups */
#define FRAGMENT_VALUES (GRAM_SIDE * GRAM_SIDE)
#define STAGE_BYTES (INTEGER_TILE * INTEGER_STAGE)
#define VECTOR_BYTES 16
#define EXP_TERMS 14 /* e^r's terms, |r| <= ln 2 / 2: the rest < 2^-60 */
#define LN2_HIGH 6.93147180369123816490e-01 /* fdlibm's two parts */
#define LN2_LOW 1.90821492927058770002e-10
#define LOG2_E 1.44269504088896338700e+00
#define EXP_MOST 709.0 /* e^x finite below */
#define EXP_LEAST -745.0 /* e^x zero below */
#define DOUBLE_INFINITY_BITS 0x7ff0000000000000LL
#define STAGE_HALVES     \
	(INTEGER_STAGE / \
	 GRAM_SIDE) /* a slab's 16-deep halves: 16-byte vectors a row */
#define STAGED_OPERANDS 2 /* a and b, staged by half the threads each */
#define STAGE_ALIGNMENT (2 * VECTOR_BYTES)
#define MOST_SLICE_ORDER \
	(2 * (INTEGER_SLICES - 1)) /* s + t of the last slice pair */
#define PAIR_FIRST_BITS (2 * INTEGER_FIRST_BITS) /* both q_0's scales */

/* e^x in double from IEEE operations alone (CUDA's exp is not promised to give the same bits on every card): x = k ln 2
 * + r (Cody and Waite's two parts of ln 2), e^r by Horner's Taylor series, times 2^k */
__device__ double exp_exact(double x)
{
	if (x > EXP_MOST)
		return __longlong_as_double(DOUBLE_INFINITY_BITS);
	if (x < EXP_LEAST)
		return 0.0;
	const double k = rint(__dmul_rn(x, LOG2_E));
	const double r = __fma_rn(-k, LN2_LOW, __fma_rn(-k, LN2_HIGH, x));
	double sum = 1.0;
	for (int term = EXP_TERMS; term > 0; term--)
		sum = __fma_rn(__ddiv_rn(r, (double)term), sum, 1.0);
	return ldexp(sum, (int)k);
}

/* v against 2^power as INTEGER_SLICES int8 slices rounded to nearest, slice s at slices[s * stride] */
__device__ __forceinline__ void cut_value(float value, int power,
					  int8_t *slices, long stride)
{
	float rest = __fmul_rn(ldexpf(value, -power),
			       (float)(1 << INTEGER_FIRST_BITS));
	for (int slice = 0; slice < INTEGER_SLICES; slice++) {
		if (slice > 0)
			rest = __fmul_rn(rest,
					 (float)(1 << INTEGER_SLICE_BITS));
		const float whole = rintf(rest);
		rest = __fsub_rn(rest, whole);
		slices[slice * stride] = (int8_t)whole;
	}
}

/* each column's power of two (largest |v| < 2^p) over rows of values [rows][columns] */
__global__ void column_powers(const float *values, long rows, int columns,
			      int *powers)
{
	const int column = blockIdx.x * blockDim.x + threadIdx.x;
	if (column >= columns)
		return;
	float largest = 0.0f;
	for (long row = 0; row < rows; row++)
		largest = fmaxf(largest, fabsf(values[row * columns + column]));
	int power;
	frexpf(largest, &power);
	powers[column] = power;
}

/* each row's power of two over its bfloat16 values [rows][columns] (a warp a row) */
__global__ void row_powers(const __nv_bfloat16 *values, long rows, int columns,
			   int *powers)
{
	const long row = ((long)blockIdx.x * blockDim.x + threadIdx.x) / WARP;
	const int lane = threadIdx.x % WARP;
	if (row >= rows)
		return;
	float largest = 0.0f;
	for (int column = lane; column < columns; column += WARP)
		largest = fmaxf(largest,
				fabsf(__bfloat162float(
					values[row * columns + column])));
	for (int offset = FIRST_SHUFFLE_OFFSET; offset > 0;
	     offset /= PAIRING_STEP)
		largest = fmaxf(largest,
				__shfl_xor_sync(WARP_MASK, largest, offset));
	int power;
	frexpf(largest, &power);
	if (lane == 0)
		powers[row] = power;
}

/* gate/up's values of a chunk: v = w x [rows][K], one float product */
__global__ void weighted_inputs(const __nv_bfloat16 *x, const float *weights,
				long rows, int K, float *values)
{
	const long index = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (index < rows * K)
		values[index] = __fmul_rn(weights[index / K],
					  __bfloat162float(x[index]));
}

/* values [rows][columns] as slices [INTEGER_SLICES][rows][columns] against their columns' powers */
__global__ void cut_columns(const float *values, long rows, int columns,
			    const int *powers, int8_t *slices)
{
	const long index = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (index < rows * columns)
		cut_value(values[index], powers[index % columns],
			  slices + index, rows * columns);
}

/* bfloat16 values [rows][columns] as slices [INTEGER_SLICES][rows][columns] against their rows' powers */
__global__ void cut_rows(const __nv_bfloat16 *values, long rows, int columns,
			 const int *powers, int8_t *slices)
{
	const long index = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (index < rows * columns)
		cut_value(__bfloat162float(values[index]),
			  powers[index / columns], slices + index,
			  rows * columns);
}

/* down's values of a chunk from its products [rows][2 I] (w1's, then w3's): v = w SwiGLU(gate, up) with the clamp, in
 * double, rounded to float once */
__global__ void swiglu_values(const double *products, const float *weights,
			      long rows, int I, double limit, float *values)
{
	const long index = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (index >= rows * I)
		return;
	const long row = index / I, column = index % I;
	const double gate =
		fmin(products[row * W13_PROJECTIONS * I + column], limit);
	const double up = fmin(
		fmax(products[row * W13_PROJECTIONS * I + I + column], -limit),
		limit);
	const double activation = __dmul_rn(
		__ddiv_rn(gate, __dadd_rn(1.0, exp_exact(-gate))), up);
	values[index] =
		__double2float_rn(__dmul_rn((double)weights[row], activation));
}

/* an operand's INTEGER_STAGE deep slab of its tile into shared memory, one 16-byte vector a thread (256 threads): as
 * [group of 16][2 halves of 16 deep][256 bytes], each fragment 256-byte aligned. ALONG_DEPTH: element (index, k) at
 * source[index * ld + k] (else source[k * ld + index]) */
template <bool ALONG_DEPTH>
__device__ __forceinline__ void stage_operand(const int8_t *source, long ld,
					      long tile, long first, int thread,
					      int8_t *stage)
{
	if (ALONG_DEPTH) {
		const int index = thread / STAGE_HALVES,
			  half = thread % STAGE_HALVES;
		*(int4 *)(stage +
			  (index / GRAM_SIDE * STAGE_HALVES + half) *
				  FRAGMENT_VALUES +
			  index % GRAM_SIDE * GRAM_SIDE) =
			*(const int4 *)(source + (tile + index) * ld + first +
					half * GRAM_SIDE);
	} else {
		const int k = thread / INTEGER_GROUPS,
			  group = thread % INTEGER_GROUPS;
		*(int4 *)(stage +
			  (group * STAGE_HALVES + k / GRAM_SIDE) *
				  FRAGMENT_VALUES +
			  k % GRAM_SIDE * GRAM_SIDE) =
			*(const int4 *)(source + (first + k) * ld + tile +
					group * GRAM_SIDE);
	}
}

/* whether the slice pair (s, t) is summed: s + t < INTEGER_SLICES, or every pair (ALL_PAIRS: a Hessian) */
template <bool ALL_PAIRS>
__device__ __forceinline__ bool kept_pair(int s, int t)
{
	return t >= 0 && t < INTEGER_SLICES &&
	       (ALL_PAIRS || s + t < INTEGER_SLICES);
}

/* a staged operand's fragment: its 16-wide group, its 16-deep half */
__device__ __forceinline__ const int8_t *fragment_at(const int8_t *stage,
						     int group, int half)
{
	return stage + (group * STAGE_HALVES + half) * FRAGMENT_VALUES;
}

/* sums [2][2] += a warp's 32 x 32 block of op(a) op(b) over `depth`, the operands staged by the block */
template <bool A_COLUMNS, bool B_COLUMNS, typename Sum>
__device__ __forceinline__ void
slice_pair(const int8_t *a, long lda, const int8_t *b, long ldb, long row_tile,
	   long column_tile, long depth, int8_t (*stages)[STAGE_BYTES],
	   Sum (&sums)[GRAM_FRAGMENTS][GRAM_FRAGMENTS])
{
	using namespace nvcuda;
	using a_layout = typename std::conditional<A_COLUMNS, wmma::col_major,
						   wmma::row_major>::type;
	using b_layout = typename std::conditional<B_COLUMNS, wmma::col_major,
						   wmma::row_major>::type;
	const int warp = threadIdx.x / WARP,
		  half_threads = INTEGER_THREADS / STAGED_OPERANDS;
	const int row_group = GRAM_FRAGMENTS * (warp / INTEGER_WARPS_SIDE),
		  column_group = GRAM_FRAGMENTS * (warp % INTEGER_WARPS_SIDE);
	for (long first = 0; first < depth; first += INTEGER_STAGE) {
		__syncthreads(); /* the last slab read */
		if (threadIdx.x < half_threads)
			stage_operand<!A_COLUMNS>(a, lda, row_tile, first,
						  threadIdx.x, stages[0]);
		else
			stage_operand<B_COLUMNS>(b, ldb, column_tile, first,
						 threadIdx.x - half_threads,
						 stages[1]);
		__syncthreads();
		for (int half = 0; half < INTEGER_STAGE / GRAM_SIDE; half++) {
			wmma::fragment<wmma::matrix_a, GRAM_SIDE, GRAM_SIDE,
				       GRAM_SIDE, signed char, a_layout>
				left[GRAM_FRAGMENTS];
			wmma::fragment<wmma::matrix_b, GRAM_SIDE, GRAM_SIDE,
				       GRAM_SIDE, signed char, b_layout>
				right[GRAM_FRAGMENTS];
			for (int i = 0; i < GRAM_FRAGMENTS; i++)
				wmma::load_matrix_sync(
					left[i],
					fragment_at(stages[0], row_group + i,
						    half),
					GRAM_SIDE);
			for (int j = 0; j < GRAM_FRAGMENTS; j++)
				wmma::load_matrix_sync(
					right[j],
					fragment_at(stages[1], column_group + j,
						    half),
					GRAM_SIDE);
			for (int i = 0; i < GRAM_FRAGMENTS; i++)
				for (int j = 0; j < GRAM_FRAGMENTS; j++)
					wmma::mma_sync(sums[i][j], left[i],
						       right[j], sums[i][j]);
		}
	}
}

/* c [M][N] (row stride ldc) += 2^(a_powers[i] + b_powers[j]) sum over the kept pairs (s, t) of 2^-(6 + 7 s + 6 + 7
 * t) op(a_s) op(b_t) over `depth` (a multiple of INTEGER_STAGE), a_s = a + s * a_slice (int8), op as gram_products';
 * a block a 128 x 128 tile (UPPER: those on or above the diagonal only). ALL_PAIRS: the Hessian's pairs. */
template <bool A_COLUMNS, bool B_COLUMNS, bool UPPER, bool ALL_PAIRS>
__global__ void __launch_bounds__(INTEGER_THREADS)
	sliced_products(const int8_t *a, long lda, long a_slice,
			const int8_t *b, long ldb, long b_slice,
			const int *a_powers, const int *b_powers, double *c,
			long ldc, long depth)
{
	using namespace nvcuda;
	using sum_fragment = wmma::fragment<wmma::accumulator, GRAM_SIDE,
					    GRAM_SIDE, GRAM_SIDE, int>;
	constexpr int elements = sum_fragment::num_elements;
	__shared__ __align__(STAGE_ALIGNMENT)
		int8_t stages[STAGED_OPERANDS][STAGE_BYTES];
	__shared__ __align__(STAGE_ALIGNMENT) int
		scratch[INTEGER_THREADS / WARP][FRAGMENT_VALUES];
	const long row_tile = (long)blockIdx.y * INTEGER_TILE,
		   column_tile = (long)blockIdx.x * INTEGER_TILE;
	if (UPPER && column_tile < row_tile)
		return;
	const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
	sum_fragment sums[GRAM_FRAGMENTS][GRAM_FRAGMENTS];
	/* where this lane's accumulator elements sit (WMMA's layout is opaque, one for the type): a stored probe */
	int places[elements];
	for (int e = 0; e < elements; e++)
		sums[0][0].x[e] = lane * elements + e;
	wmma::store_matrix_sync(scratch[warp], sums[0][0], GRAM_SIDE,
				wmma::mem_row_major);
	__syncwarp();
	for (int place = 0; place < FRAGMENT_VALUES; place++)
		for (int e = 0; e < elements; e++)
			if (scratch[warp][place] == lane * elements + e)
				places[e] = place;
	double totals[GRAM_FRAGMENTS][GRAM_FRAGMENTS][elements] = {};
	for (int order = 0; order <= MOST_SLICE_ORDER; order++) {
		bool any = false;
		for (int s = 0; s < INTEGER_SLICES; s++)
			any = any || kept_pair<ALL_PAIRS>(s, order - s);
		if (!any)
			continue;
		for (int i = 0; i < GRAM_FRAGMENTS; i++)
			for (int j = 0; j < GRAM_FRAGMENTS; j++)
				wmma::fill_fragment(sums[i][j], 0);
		for (int s = 0; s < INTEGER_SLICES; s++)
			if (kept_pair<ALL_PAIRS>(s, order - s))
				slice_pair<A_COLUMNS, B_COLUMNS>(
					a + s * a_slice, lda,
					b + (order - s) * b_slice, ldb,
					row_tile, column_tile, depth, stages,
					sums);
		const double weight = ldexp(
			1.0, -(PAIR_FIRST_BITS + order * INTEGER_SLICE_BITS));
		for (int i = 0; i < GRAM_FRAGMENTS; i++)
			for (int j = 0; j < GRAM_FRAGMENTS; j++)
				for (int e = 0; e < elements; e++)
					totals[i][j][e] = __dadd_rn(
						totals[i][j][e],
						__dmul_rn(sums[i][j].x[e],
							  weight));
	}
	const long row = row_tile +
			 GRAM_WARP_SIDE * (warp / INTEGER_WARPS_SIDE),
		   column = column_tile +
			    GRAM_WARP_SIDE * (warp % INTEGER_WARPS_SIDE);
	for (int i = 0; i < GRAM_FRAGMENTS; i++)
		for (int j = 0; j < GRAM_FRAGMENTS; j++)
			for (int e = 0; e < elements; e++) {
				const long at_row = row + GRAM_SIDE * i +
						    places[e] / GRAM_SIDE,
					   at_column = column + GRAM_SIDE * j +
						       places[e] % GRAM_SIDE;
				double *at = c + at_row * ldc + at_column;
				*at = __dadd_rn(
					*at,
					ldexp(totals[i][j][e],
					      a_powers[at_row] +
						      b_powers[at_column]));
			}
}

template <bool A_COLUMNS, bool B_COLUMNS, bool UPPER, bool ALL_PAIRS>
static cudaError_t sliced_launch(const int8_t *a, long lda, long a_slice,
				 const int8_t *b, long ldb, long b_slice,
				 const int *a_powers, const int *b_powers,
				 double *c, long M, long N, long depth)
{
	/* clang-format off */
	sliced_products<A_COLUMNS, B_COLUMNS, UPPER, ALL_PAIRS><<<dim3((unsigned)(N / INTEGER_TILE),
								      (unsigned)(M / INTEGER_TILE)),
								 INTEGER_THREADS>>>(a, lda, a_slice, b, ldb, b_slice,
										    a_powers, b_powers, c, N, depth);
	/* clang-format on */
	return cudaGetLastError();
}

/* rows padded to a block's tile */
static long tile_rows(long rows)
{
	return (rows + INTEGER_TILE - 1) / INTEGER_TILE * INTEGER_TILE;
}

static unsigned blocks_of(long count)
{
	return (unsigned)((count + GRAM_THREADS - 1) / GRAM_THREADS);
}

/* a chunk's values [rows][K] summed into the double Hessian [K][K] (its upper blocks): powers, slices, products */
static cudaError_t integer_sums(const float *values, long rows, int K,
				int *powers, int8_t *slices, double *gram)
{
	/* clang-format off */
	column_powers<<<blocks_of(K), GRAM_THREADS>>>(values, rows, K, powers);
	cut_columns<<<blocks_of(rows * K), GRAM_THREADS>>>(values, rows, K, powers, slices);
	/* clang-format on */
	cudaError_t status = cudaGetLastError();
	if (status == cudaSuccess)
		status = sliced_launch<true, false, true, true>(
			slices, K, rows * K, slices, K, rows * K, powers,
			powers, gram, K, K, rows);
	return status;
}

/* fitq_cuda_input_gram_integer(device, rows, K, x bfloat16 [rows][K], weights float [rows], gram double [K][K]): the
 * upper blocks of sum_r (w_r x_r)(w_r x_r)^T as integer sums, the same bits on every card (the lower blocks zero). 0
 * or the CUDA error. */
extern "C" int fitq_cuda_input_gram_integer(int device, long rows, int K,
					    const uint16_t *x_host,
					    const float *weights_host,
					    double *gram_host)
{
	cudaError_t status = cudaSetDevice(device);
	const long chunk = rows < INTEGER_CHUNK_ROWS ? tile_rows(rows) :
						       INTEGER_CHUNK_ROWS;
	__nv_bfloat16 *x = nullptr;
	float *weights = nullptr, *values = nullptr;
	int8_t *slices = nullptr;
	int *powers = nullptr;
	double *gram = nullptr;
	if (status != cudaSuccess ||
	    (status = cudaMalloc(&x, (size_t)chunk * K * BF16_BYTES)) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&weights, (size_t)chunk * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&values, (size_t)chunk * K * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&slices, (size_t)INTEGER_SLICES * chunk *
						  K)) != cudaSuccess ||
	    (status = cudaMalloc(&powers, (size_t)K * sizeof(int))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&gram, (size_t)K * K * sizeof(double))) !=
		    cudaSuccess ||
	    (status = cudaMemset(gram, 0, (size_t)K * K * sizeof(double))) !=
		    cudaSuccess)
		goto done;
	for (long first = 0; first < rows && status == cudaSuccess;
	     first += chunk) {
		const long taken = rows - first < chunk ? rows - first : chunk,
			   padded = tile_rows(taken);
		status = chunk_rows(x_host + first * K, weights_host + first,
				    taken, padded, K, x, weights);
		if (status != cudaSuccess)
			break;
		/* clang-format off */
		weighted_inputs<<<blocks_of(padded * K), GRAM_THREADS>>>(x, weights, padded, K, values);
		/* clang-format on */
		status = cudaGetLastError();
		if (status == cudaSuccess)
			status = integer_sums(values, padded, K, powers, slices,
					      gram);
	}
	if (status == cudaSuccess)
		status = cudaMemcpy(gram_host, gram,
				    (size_t)K * K * sizeof(double),
				    cudaMemcpyDeviceToHost);
done:
	cudaFree(x);
	cudaFree(weights);
	cudaFree(values);
	cudaFree(slices);
	cudaFree(powers);
	cudaFree(gram);
	return (int)status;
}

/* fitq_cuda_down_gram_integer(device, rows, D, I, x bfloat16 [rows][D], weights float [rows], w13 bfloat16 [2 I][D],
 * limit, gram double [I][I]): the upper blocks of sum_r (w_r a_r)(w_r a_r)^T, a = SwiGLU(w1 x, w3 x) with the clamp
 * limit, the products and sums as integer sums, the same bits on every card (the lower blocks zero). 0 or the CUDA
 * error. */
extern "C" int fitq_cuda_down_gram_integer(int device, long rows, int D, int I,
					   const uint16_t *x_host,
					   const float *weights_host,
					   const uint16_t *w13_host,
					   float limit, double *gram_host)
{
	cudaError_t status = cudaSetDevice(device);
	const long chunk = rows < INTEGER_CHUNK_ROWS ? tile_rows(rows) :
						       INTEGER_CHUNK_ROWS;
	__nv_bfloat16 *x = nullptr, *w13 = nullptr;
	float *weights = nullptr, *values = nullptr;
	int8_t *x_slices = nullptr, *w13_slices = nullptr, *slices = nullptr;
	int *x_powers = nullptr, *w13_powers = nullptr, *powers = nullptr;
	double *products = nullptr, *gram = nullptr;
	if (status != cudaSuccess ||
	    (status = cudaMalloc(&x, (size_t)chunk * D * BF16_BYTES)) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&w13, (size_t)W13_PROJECTIONS * I * D *
					       BF16_BYTES)) != cudaSuccess ||
	    (status = cudaMalloc(&weights, (size_t)chunk * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&values, (size_t)chunk * I * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&x_slices, (size_t)INTEGER_SLICES * chunk *
						    D)) != cudaSuccess ||
	    (status = cudaMalloc(&w13_slices, (size_t)INTEGER_SLICES *
						      W13_PROJECTIONS * I *
						      D)) != cudaSuccess ||
	    (status = cudaMalloc(&slices, (size_t)INTEGER_SLICES * chunk *
						  I)) != cudaSuccess ||
	    (status = cudaMalloc(&x_powers, (size_t)chunk * sizeof(int))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&w13_powers,
				 (size_t)W13_PROJECTIONS * I * sizeof(int))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&powers, (size_t)I * sizeof(int))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&products, (size_t)chunk * W13_PROJECTIONS *
						    I * sizeof(double))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&gram, (size_t)I * I * sizeof(double))) !=
		    cudaSuccess ||
	    (status = cudaMemset(gram, 0, (size_t)I * I * sizeof(double))) !=
		    cudaSuccess ||
	    (status = cudaMemcpy(w13, w13_host,
				 (size_t)W13_PROJECTIONS * I * D * BF16_BYTES,
				 cudaMemcpyHostToDevice)) != cudaSuccess)
		goto done;
	/* clang-format off */
	row_powers<<<blocks_of(W13_PROJECTIONS * (long)I * WARP), GRAM_THREADS>>>(w13, W13_PROJECTIONS * (long)I, D,
										    w13_powers);
	cut_rows<<<blocks_of(W13_PROJECTIONS * (long)I * D), GRAM_THREADS>>>(w13, W13_PROJECTIONS * (long)I, D,
									       w13_powers, w13_slices);
	/* clang-format on */
	status = cudaGetLastError();
	for (long first = 0; first < rows && status == cudaSuccess;
	     first += chunk) {
		const long taken = rows - first < chunk ? rows - first : chunk,
			   padded = tile_rows(taken);
		status = chunk_rows(x_host + first * D, weights_host + first,
				    taken, padded, D, x, weights);
		if (status == cudaSuccess)
			status = cudaMemset(products, 0,
					    (size_t)padded * W13_PROJECTIONS *
						    I * sizeof(double));
		if (status != cudaSuccess)
			break;
		/* clang-format off */
		row_powers<<<blocks_of(padded * WARP), GRAM_THREADS>>>(x, padded, D, x_powers);
		cut_rows<<<blocks_of(padded * D), GRAM_THREADS>>>(x, padded, D, x_powers, x_slices);
		/* clang-format on */
		status = cudaGetLastError();
		if (status == cudaSuccess)
			status = sliced_launch<false, true, false, false>(
				x_slices, D, padded * D, w13_slices, D,
				W13_PROJECTIONS * (long)I * D, x_powers,
				w13_powers, products, padded,
				W13_PROJECTIONS * (long)I, D);
		if (status != cudaSuccess)
			break;
		/* clang-format off */
		swiglu_values<<<blocks_of(padded * I), GRAM_THREADS>>>(products, weights, padded, I, limit, values);
		/* clang-format on */
		status = cudaGetLastError();
		if (status == cudaSuccess)
			status = integer_sums(values, padded, I, powers, slices,
					      gram);
	}
	if (status == cudaSuccess)
		status = cudaMemcpy(gram_host, gram,
				    (size_t)I * I * sizeof(double),
				    cudaMemcpyDeviceToHost);
done:
	cudaFree(x);
	cudaFree(w13);
	cudaFree(weights);
	cudaFree(values);
	cudaFree(x_slices);
	cudaFree(w13_slices);
	cudaFree(slices);
	cudaFree(x_powers);
	cudaFree(w13_powers);
	cudaFree(powers);
	cudaFree(products);
	cudaFree(gram);
	return (int)status;
}
