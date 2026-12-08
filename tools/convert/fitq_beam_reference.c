/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_beam_reference.c: the normative FITQ beam search (FORMAT.md section 6.2's t2, t2p5 and t3) in an order-free
 * form; fitq_beam.cu's kernels give its words bit for bit on every card. The search is fitq_trellis.c's: a beam of keep
 * windows a step, every 2^kS extension of each scored, equal futures (the low 32 - kS bits) merged, QTIP's two
 * tail-biting passes, the closure lookahead and the widened tail. What this file fixes:
 * - targets rounded to 1/256 (the cards' 2^23 + 256 x), so a value's difference d = v - x is exact;
 * - one rounding order: a value's error e = w (d d) (w = 1 when unweighted: the same bits), a step's cost
 *   (cost + e0) + ((e1 + e2) + e3), a completion's steps added the same way; no contraction (built with
 *   -ffp-contract=off: fitq_beam_reference_encode refuses a contracting build). Supported builds, the same words
 *   and costs on x86-64: gcc 14 -O0, -O2 and -O3 -march=native, clang 19 -O0 and -O3 -march=native, each with
 *   -ffp-contract=off (clang's default in-expression contraction emits no fused operation here either);
 * - a total order: candidates compare by (cost, parent rank, value 0, high bits), parent rank = place in the previous
 *   beam sorted by it; completions by (ring cost, the same, choice). The next beam is, per state, the least candidate,
 *   then the keep least; a pass ends with the least.
 * fitq_beam_reference_encode(kS, keep, lookahead, tail_keep, tail_steps, tiles, targets [tiles][256], weights
 * [column_tiles][16] or NULL, column_tiles, words [tiles][kS * 2], tile_cost [tiles] or NULL) returns the summed
 * costs (pass 2's), or -1 on bad arguments. Thread-safe: each call allocates its own workspace.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "fitq_beam_reference.h"

#define TILE_VALUES 256
#define STEP_VALUES 4
#define TILE_STEPS (TILE_VALUES / STEP_VALUES)
#define TILE_SIDE_VALUES 16 /* a tile's columns: value p's is p % 16 */
#define PASS_ONE_FIRST_STEP (TILE_STEPS / 2)
#define WINDOW_BITS 32
#define WORD_BITS 32
#define BYTE_BITS 8
#define BYTE_MASK 0xFFu
#define BYTE_VALUES 256
#define PHASES 4
#define PHASE_MASK (PHASES - 1)
#define SYAV_MASK 0x87878787u
#define SYAV_MULTIPLIER 0x11u
#define SYAV_LOW_BITS 0x07u
#define NIBBLE_BITS 4
#define HASH_MULTIPLIER 0x9E3779B1u /* Fibonacci hashing of a window's state */
#define INVERSE_ROUNDS 5 /* Newton steps for an odd number's inverse mod 2^32 */
#define LOOKAHEAD_FREE_BITS 4 /* closure lookahead: at most 2^4 completions */
#define VALUE_SCALE 256.0f /* targets to 1/256 */
#define LEAST_SYMBOL_BITS 8
#define MOST_SYMBOL_BITS 12
#define MOST_KEEP 4096
/* a candidate's tie: parent rank << RANK_SHIFT | value-0 rank << VALUE_SHIFT | high bits */
#define VALUE_SHIFT 4
#define RANK_SHIFT (VALUE_SHIFT + BYTE_BITS)
#define COST_SHIFT 32
#define GATHER_FACTOR 4 /* candidates gathered before a merge: 4 keep */
#define NO_BOUND UINT64_MAX /* no candidate cut yet */
#define NO_CHOICE UINT32_MAX
#define NEWTON_SCALE 2u /* x (2 - a x) */
#define SYMBOL_BITS_STEP 2 /* kS is even: t2 8, t2p5 10, t3 12 */
#define SLOTS_PER_WINDOW 2 /* the merge's hash table at most half full */
#define SLOT_ARRAYS 2 /* a slot's state and its stamp */
#define PROBE_STEP \
	0x1p-12f /* (1 + 2^-12)^2 - (1 + 2^-11): 2^-24 fused, 0 rounded first */
#define PROBE_DOUBLE_STEP 0x1p-11f
enum {
	WORD_VALUE_1 = 1,
	WORD_VALUE_2,
	WORD_VALUE_3
}; /* a step's values after its first */

static const uint32_t syav_constants[PHASES] = { 0x229C08B7u, 0x1721C301u,
						 0x1CBE79B1u, 0xEF93FDEDu };

struct node {
	uint32_t window, parent; /* parent: rank in the previous beam */
	float cost;
};

struct candidate {
	uint64_t key; /* cost bits << 32 | tie (costs are >= 0, so the bits order as the costs) */
	uint32_t window;
};

/* A step's search: its rounded targets and weights, the hash's multiplier and its inverse mod 256, value 0's place
 * (the least value at or above its target) and a forced position's fixed low bits */
struct step_search {
	float target[STEP_VALUES], weight[STEP_VALUES];
	uint32_t multiplier, inverse, fixed_mask, fixed_value, phase;
	int split;
};

/* The closure lookahead's completion: the forced steps after its position, and the least ring so far by (ring cost,
 * tie, choice) */
struct completion {
	int position;
	uint64_t best_key;
	uint32_t best_choice, best_window, best_symbols[TILE_STEPS];
	struct step_search after[TILE_STEPS];
};

struct workspace {
	int symbol_bits, keep, tail_keep, tail_steps, lookahead;
	uint32_t state_mask;
	/* value 0 of a word is a function of the hash's byte 0 alone (no carry comes in; two bytes a value): the bytes
	 * sorted by (value, byte), a rank's byte and value */
	uint8_t rank_byte[BYTE_VALUES];
	float rank_value[BYTE_VALUES];
	struct node *beam[TILE_STEPS + 1];
	int count[TILE_STEPS + 1];
	struct candidate *gathered;
	int capacity;
	/* the merge's state set: open addressing, a slot live when its stamp is the merge's */
	uint32_t *slot_state, *slot_stamp, slot_mask, stamp;
	struct completion completing;
	float target[TILE_VALUES], weight[TILE_VALUES];
};

static inline uint32_t syav_word(uint32_t window, uint32_t phase)
{
	const uint32_t hashed = window * syav_constants[phase];
	return (hashed & SYAV_MASK) * SYAV_MULTIPLIER + hashed;
}

static inline uint32_t float_bits(float value)
{
	uint32_t bits;
	memcpy(&bits, &value, sizeof bits);
	return bits;
}

static inline float cost_of(uint64_t key)
{
	const uint32_t bits = (uint32_t)(key >> COST_SHIFT);
	float value;
	memcpy(&value, &bits, sizeof value);
	return value;
}

/* The cost a candidate must not exceed to be scored (a cost equal to it can still win on its tie) */
static inline float bound_cost(uint64_t bound)
{
	return bound == NO_BOUND ? INFINITY : cost_of(bound);
}

/* A value's error: w (d d), each product rounded */
static inline float value_error(float value, float target, float weight)
{
	const float difference = value - target;
	const float square = difference * difference;
	return weight * square;
}

/* Values 1..3's error of a word: (e1 + e2) + e3 */
static inline float rest_error(uint32_t word, const struct step_search *at)
{
	const float e1 = value_error(
		(float)((word >> (WORD_VALUE_1 * BYTE_BITS)) & BYTE_MASK),
		at->target[WORD_VALUE_1], at->weight[WORD_VALUE_1]);
	const float e2 = value_error(
		(float)((word >> (WORD_VALUE_2 * BYTE_BITS)) & BYTE_MASK),
		at->target[WORD_VALUE_2], at->weight[WORD_VALUE_2]);
	const float e3 =
		value_error((float)(word >> (WORD_VALUE_3 * BYTE_BITS)),
			    at->target[WORD_VALUE_3], at->weight[WORD_VALUE_3]);
	const float pair = e1 + e2;
	return pair + e3;
}

/* A step's cost after cost: (cost + e0) + ((e1 + e2) + e3) */
static inline float step_cost(float cost, uint32_t word,
			      const struct step_search *at)
{
	const float partial = cost + value_error((float)(word & BYTE_MASK),
						 at->target[0], at->weight[0]);
	return partial + rest_error(word, at);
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

static struct step_search search_of(const struct workspace *space, int step,
				    int position, int forced,
				    uint32_t end_state)
{
	struct step_search at;
	at.phase = (uint32_t)step & PHASE_MASK;
	at.multiplier = syav_constants[at.phase];
	uint32_t inverse = 1;
	for (int round = 0; round < INVERSE_ROUNDS; round++)
		inverse *= NEWTON_SCALE - at.multiplier * inverse;
	at.inverse = inverse & BYTE_MASK;
	for (int value = 0; value < STEP_VALUES; value++) {
		at.target[value] = space->target[STEP_VALUES * step + value];
		at.weight[value] = space->weight[STEP_VALUES * step + value];
	}
	at.split = 0;
	while (at.split < BYTE_VALUES &&
	       space->rank_value[at.split] < at.target[0])
		at.split++;
	const int fixed = forced ? fixed_of(position, space->symbol_bits,
					    end_state, &at.fixed_value) :
				   0;
	if (!forced)
		at.fixed_value = 0;
	at.fixed_mask = (1u << fixed) - 1u;
	return at;
}

static int compare_candidates(const void *left, const void *right)
{
	const uint64_t a = ((const struct candidate *)left)->key,
		       b = ((const struct candidate *)right)->key;
	return (a > b) - (a < b);
}

/* The gathered candidates reduced to the keep least of their states' least, sorted by key: returns their count */
static int reduce(struct workspace *space, int count, int keep)
{
	struct candidate *gathered = space->gathered;
	qsort(gathered, (size_t)count, sizeof *gathered, compare_candidates);
	/* in key order a state's first is its least */
	const uint32_t stamp = ++space->stamp;
	int kept = 0;
	for (int index = 0; index < count && kept < keep; index++) {
		const uint32_t state = gathered[index].window &
				       space->state_mask;
		uint32_t slot = (state * HASH_MULTIPLIER) & space->slot_mask;
		while (space->slot_stamp[slot] == stamp &&
		       space->slot_state[slot] != state)
			slot = (slot + 1) & space->slot_mask;
		if (space->slot_stamp[slot] == stamp)
			continue;
		space->slot_stamp[slot] = stamp;
		space->slot_state[slot] = state;
		gathered[kept++] = gathered[index];
	}
	return kept;
}

/* Every extension of the beam's entries at a step, below the bound, walked by value 0 outward from its target and
 * cut where (cost + e0) exceeds the bound's cost (exact: the step's cost is at least that); visit(window, tie, cost)
 * returns the bound's key afterwards */
typedef uint64_t (*visit_function)(struct workspace *space, uint32_t window,
				   uint32_t tie, float cost, void *context);

static void extend(struct workspace *space, const struct node *previous,
		   int count, const struct step_search *at, uint64_t bound,
		   visit_function visit, void *context)
{
	const int symbol_bits = space->symbol_bits;
	const uint32_t high_count = 1u << (symbol_bits - BYTE_BITS);
	for (int parent = 0; parent < count; parent++) {
		const float cost = previous[parent].cost;
		if (cost > bound_cost(bound))
			break; /* sorted by key: no later parent can enter */
		const uint32_t base = previous[parent].window << symbol_bits;
		const uint32_t base_hash = base * at->multiplier;
		int up = at->split, down = at->split - 1;
		while (up < BYTE_VALUES || down >= 0) {
			const float up_error =
				up < BYTE_VALUES ?
					value_error(space->rank_value[up],
						    at->target[0],
						    at->weight[0]) :
					INFINITY;
			const float down_error =
				down >= 0 ? value_error(space->rank_value[down],
							at->target[0],
							at->weight[0]) :
					    INFINITY;
			const int upward = up_error <= down_error;
			const uint32_t rank = (uint32_t)(upward ? up : down);
			const float partial =
				cost + (upward ? up_error : down_error);
			if (partial > bound_cost(bound))
				break;
			up += upward;
			down -= !upward;
			const uint32_t low =
				((uint32_t)(uint8_t)(space->rank_byte[rank] -
						     (uint8_t)base_hash) *
				 at->inverse) &
				BYTE_MASK;
			if ((low ^ at->fixed_value) & at->fixed_mask &
			    BYTE_MASK)
				continue;
			for (uint32_t high = 0; high < high_count; high++) {
				const uint32_t symbol = (high << BYTE_BITS) |
							low;
				if ((symbol & at->fixed_mask) !=
				    at->fixed_value)
					continue;
				const uint32_t window = base | symbol;
				const float total =
					partial +
					rest_error(syav_word(window, at->phase),
						   at);
				const uint32_t tie = (uint32_t)parent
							     << RANK_SHIFT |
						     rank << VALUE_SHIFT | high;
				const uint64_t key = (uint64_t)float_bits(total)
							     << COST_SHIFT |
						     tie;
				if (key < bound)
					bound = visit(space, window, tie, total,
						      context);
			}
		}
	}
}

struct gather_context {
	int count, keep;
	uint64_t bound;
};

static uint64_t gather(struct workspace *space, uint32_t window, uint32_t tie,
		       float cost, void *context)
{
	struct gather_context *gathering = context;
	space->gathered[gathering->count++] = (struct candidate){
		(uint64_t)float_bits(cost) << COST_SHIFT | tie, window
	};
	if (gathering->count == space->capacity) {
		gathering->count =
			reduce(space, gathering->count, gathering->keep);
		if (gathering->count == gathering->keep)
			gathering->bound =
				space->gathered[gathering->keep - 1].key;
	}
	return gathering->bound;
}

/* A candidate at the closure lookahead's position completed: every free choice of the forced steps after it scored,
 * the least ring kept; returns the bound (a candidate's ring is at least its cost, so it wins only below the least) */
static uint64_t complete(struct workspace *space, uint32_t window, uint32_t tie,
			 float cost, void *context)
{
	struct completion *completing = context;
	const int symbol_bits = space->symbol_bits;
	const int from = completing->position + 1;
	int free_bits = 0;
	for (int at = from; at < TILE_STEPS; at++)
		free_bits +=
			symbol_bits - (int)__builtin_popcount(
					      completing->after[at].fixed_mask);
	for (uint32_t choice = 0; choice < (1u << free_bits); choice++) {
		uint32_t at_window = window, rest = choice, symbols[TILE_STEPS];
		float ring = cost;
		for (int at = from; at < TILE_STEPS; at++) {
			const struct step_search *step = &completing->after[at];
			const int fixed = __builtin_popcount(step->fixed_mask);
			const uint32_t symbol =
				(rest & ((1u << (symbol_bits - fixed)) - 1u))
					<< fixed |
				step->fixed_value;
			rest >>= symbol_bits - fixed;
			at_window = at_window << symbol_bits | symbol;
			symbols[at] = symbol;
			ring = step_cost(
				ring, syav_word(at_window, step->phase), step);
		}
		const uint64_t key = (uint64_t)float_bits(ring) << COST_SHIFT |
				     tie;
		if (key < completing->best_key ||
		    (key == completing->best_key &&
		     choice < completing->best_choice)) {
			completing->best_key = key;
			completing->best_choice = choice;
			completing->best_window = window;
			memcpy(completing->best_symbols + from, symbols + from,
			       (size_t)(TILE_STEPS - from) * sizeof *symbols);
		}
	}
	return completing->best_key;
}

/* One pass over TILE_STEPS steps from `first` (cyclic), from window `start`. With `forced`, the window after the
 * pass's last step must hold `end_state` in its low 32 - kS bits; with the lookahead too (pass 2: first 0), every
 * candidate at lookahead_position is completed. Writes the least path's windows (pass order) and returns its cost. */
static float beam_pass(struct workspace *space, int first, uint32_t start,
		       int forced, uint32_t end_state, uint32_t *windows)
{
	const int symbol_bits = space->symbol_bits;
	const int last = forced && space->lookahead ?
				 lookahead_position(symbol_bits) :
				 TILE_STEPS - 1;
	space->beam[0][0] = (struct node){ start, 0, 0.0f };
	space->count[0] = 1;
	for (int position = 0; position < TILE_STEPS; position++) {
		const int step = (first + position) % TILE_STEPS;
		const struct step_search at =
			search_of(space, step, position, forced, end_state);
		const struct node *previous = space->beam[position];
		if (position == last && last < TILE_STEPS - 1) {
			struct completion *completing = &space->completing;
			completing->position = position;
			completing->best_key = NO_BOUND;
			completing->best_choice = NO_CHOICE;
			for (int after = position + 1; after < TILE_STEPS;
			     after++)
				completing->after[after] = search_of(
					space, after, after, forced, end_state);
			extend(space, previous, space->count[position], &at,
			       NO_BOUND, complete, completing);
			/* the least ring: its completion, then back through the beams */
			const uint32_t tie = (uint32_t)completing->best_key;
			uint32_t window = windows[position] =
				completing->best_window;
			for (int after = position + 1; after < TILE_STEPS;
			     after++)
				windows[after] = window =
					(window << symbol_bits) |
					completing->best_symbols[after];
			for (int index = (int)(tie >> RANK_SHIFT);
			     position >= 1; position--) {
				windows[position - 1] =
					space->beam[position][index].window;
				index = (int)space->beam[position][index].parent;
			}
			return cost_of(completing->best_key);
		}
		const int widened = last < TILE_STEPS - 1 &&
				    position >= last - space->tail_steps;
		struct gather_context gathering = {
			0, widened ? space->tail_keep : space->keep, NO_BOUND
		};
		extend(space, previous, space->count[position], &at, NO_BOUND,
		       gather, &gathering);
		const int count =
			reduce(space, gathering.count, gathering.keep);
		struct node *next = space->beam[position + 1];
		for (int index = 0; index < count; index++)
			next[index] = (struct node){
				space->gathered[index].window,
				(uint32_t)space->gathered[index].key >>
					RANK_SHIFT,
				cost_of(space->gathered[index].key)
			};
		space->count[position + 1] = count;
	}
	/* the least path: the final beam's first (sorted by key) */
	const float best_cost = space->beam[TILE_STEPS][0].cost;
	for (int position = TILE_STEPS, index = 0; position >= 1; position--) {
		windows[position - 1] = space->beam[position][index].window;
		index = (int)space->beam[position][index].parent;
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

/* 1 when this build fuses a product into a sum (it must not: the cards' kernels never do) */
static int contracting_build(void)
{
	volatile float factor = 1.0f + PROBE_STEP,
		       offset = -(1.0f + PROBE_DOUBLE_STEP);
	const float a = factor, b = offset;
	const float square = a * a;
	return square + b != 0.0f;
}

double fitq_beam_reference_encode(int symbol_bits, int keep, int lookahead,
				  int tail_keep, int tail_steps, long tiles,
				  const float *targets, const float *weights,
				  long column_tiles, uint32_t *words,
				  float *tile_cost)
{
	if (contracting_build() || symbol_bits < LEAST_SYMBOL_BITS ||
	    symbol_bits > MOST_SYMBOL_BITS || symbol_bits % SYMBOL_BITS_STEP ||
	    keep < 1 || keep > MOST_KEEP || tail_keep < 1 ||
	    tail_keep > MOST_KEEP || tail_steps < 0 ||
	    tail_steps > lookahead_position(symbol_bits) ||
	    (tail_steps && !lookahead) || (weights && column_tiles < 1))
		return -1.0;
	const int most = keep > tail_keep ? keep : tail_keep;
	const int capacity = GATHER_FACTOR * most;
	uint32_t slot_count = 1;
	while (slot_count < (uint32_t)(SLOTS_PER_WINDOW * most))
		slot_count <<= 1;
	struct workspace *space = calloc(1, sizeof *space);
	struct node *nodes =
		malloc((size_t)(TILE_STEPS + 1) * (size_t)most * sizeof *nodes);
	struct candidate *gathered =
		malloc((size_t)capacity * sizeof *gathered);
	uint32_t *slots =
		calloc(SLOT_ARRAYS * (size_t)slot_count, sizeof *slots);
	if (!space || !nodes || !gathered || !slots) {
		free(space);
		free(nodes);
		free(gathered);
		free(slots);
		return -1.0;
	}
	*space = (struct workspace){
		.symbol_bits = symbol_bits,
		.keep = keep,
		.tail_keep = lookahead ? tail_keep : keep,
		.tail_steps = lookahead ? tail_steps : 0,
		.lookahead = lookahead,
		.state_mask = (1u << (WINDOW_BITS - symbol_bits)) - 1u,
		.gathered = gathered,
		.capacity = capacity,
		.slot_state = slots,
		.slot_stamp = slots + slot_count,
		.slot_mask = slot_count - 1u
	};
	for (int position = 0; position <= TILE_STEPS; position++)
		space->beam[position] = nodes + (size_t)position * (size_t)most;
	int rank = 0;
	for (uint32_t value = 0; value < BYTE_VALUES; value++)
		for (uint32_t byte = 0; byte < BYTE_VALUES; byte++)
			if (((byte + (byte & SYAV_MASK & BYTE_MASK) +
			      ((byte & SYAV_LOW_BITS) << NIBBLE_BITS)) &
			     BYTE_MASK) == value) {
				space->rank_byte[rank] = (uint8_t)byte;
				space->rank_value[rank++] = (float)value;
			}
	const int word_count = TILE_STEPS * symbol_bits / WORD_BITS;
	double total = 0.0;
	uint32_t windows[TILE_STEPS];
	for (long tile = 0; tile < tiles; tile++) {
		for (int value = 0; value < TILE_VALUES; value++) {
			space->target[value] =
				rintf(targets[tile * TILE_VALUES + value] *
				      VALUE_SCALE) /
				VALUE_SCALE;
			space->weight[value] =
				weights ? weights[(tile % column_tiles) *
							  TILE_SIDE_VALUES +
						  value % TILE_SIDE_VALUES] :
					  1.0f;
		}
		beam_pass(space, PASS_ONE_FIRST_STEP, 0u, 0, 0u, windows);
		/* pass order from step 32: the window after step 63 is position 31 */
		const uint32_t ring_end =
			windows[TILE_STEPS - 1 - PASS_ONE_FIRST_STEP] &
			space->state_mask;
		const float cost =
			beam_pass(space, 0, ring_end, 1, ring_end, windows);
		if (tile_cost)
			tile_cost[tile] = cost;
		total += (double)cost;
		write_symbols(windows, symbol_bits, words + tile * word_count);
	}
	free(space);
	free(nodes);
	free(gathered);
	free(slots);
	return total;
}
