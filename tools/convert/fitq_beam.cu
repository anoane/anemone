/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_beam.cu: fitq_beam_reference.c's search on the cards (FITQ's t2, t2p5 and t3, FORMAT.md section 6.2), bit for
 * bit on every card: a team of threads a tile (a warp up to keep 32, keep threads above), the beam in shared memory.
 *
 * The reference's order makes the search order-free: the next beam is, per state (the low 32 - kS bits of a window),
 * the least candidate by (cost, parent rank, value-0 rank, high bits), then the keep least. A step here:
 * - a bound: the previous step's reach (keep-th cost minus best parent's) from the new best parent, a quarter wider;
 * - each parent's value-0 ranks under it (two binary searches in the step's value-0 error table: the error grows away
 *   from the target on both sides), every rank with its 2^(kS - 8) high bits a unit; the team walks the units;
 * - a candidate under the bound goes into a shared table by state (the least key a state kept by a 64-bit atomicMin);
 * - the table sorted by key, the first keep the next beam. Too few states under the bound: the bound widens and the
 *   step runs again; the table full: its keep least set the bound and the step runs again. Either way exact.
 * Scores are the reference's times 65,536 (the byte in 2^23's mantissa, a unit 256; targets 2^23 + 256 x rounded),
 * with its rounding order and no contraction, so every decision is the reference's. The closure lookahead completes
 * every candidate under the best ring so far, the least (ring cost, tie, choice) kept. The widened tail runs as a
 * second segment in teams of its own keep (struct segment).
 * Two kernels give these words (fitq_beam_kernel). The fast one, the default (FAST): the rank table's bytes copied to
 * shared memory (lanes read different ranks; a rank's value from its byte), fields never live together sharing memory;
 * a thread takes (parent, value-0 rank) items, their units UNITS_A_THREAD at a time (independent), the parent's entry
 * held in registers; candidates under the limit wait in a warp's ring in sorted[] (ballots) and go into the table a
 * full warp at a time; a gather that fills the table stops (its step runs again under the keep least); the table sorted
 * in registers. The committed one (32da22cd's): a thread a unit, its parent found by a walk of the offsets, each
 * candidate inserted at once; the rank table in constant memory and the sort in shared memory. sm_80 (the CMP 170HX)
 * runs its own fast kernels for the unweighted beam at keep 32 to 256: a bitonic exchange as one compare and its
 * select, and keep 64's registers bounded for 10 blocks a multiprocessor.
 * The fast kernel appends a group's candidates to the ring at once (the default; fitq_beam_group_append).
 *
 * fitq_beam_encode(kS, keep, lookahead, tail_keep, tail_steps, tiles, targets [256][tiles], weights [column_tiles][16]
 * or NULL, column_tiles, words [kS * 2][tiles], tile_sse [tiles] or NULL, stream): device pointers (fitq_trellis.cu's
 * layouts); 0 or the CUDA error. keep and tail_keep 8, 16, 32, 64, 128, 256 or 512; a tail (tail_steps > 0, lookahead
 * on) at least keep wide. Calls share device scratch: one stream at a time. fitq_beam_kernel(kind): the next calls'
 * kernel, FITQ_BEAM_FAST (the default) or FITQ_BEAM_COMMITTED; 0 or cudaErrorInvalidValue. fitq_beam_sm80_kernels(on):
 * sm_80's own fast kernels (on, the default; 0: the kernels of other cards). fitq_beam_group_append(on): group appends
 * (on, the default; 0: a unit at a time).
 */
#include <cstdint>
#include <cuda_runtime.h>

#include "fitq_beam.h"

/* Everything but the entry is internal to this file (it links beside fitq_trellis.cu) */
namespace
{

#define TILE_VALUES 256
#define STEP_VALUES 4
#define TILE_STEPS (TILE_VALUES / STEP_VALUES)
#define TILE_SIDE_VALUES 16 /* a tile's columns: value p's is p % 16 */
#define PASS_ONE_FIRST_STEP (TILE_STEPS / 2)
#define WINDOW_BITS 32
#define WORD_BITS 32
#define WARP_THREADS 32
#define BYTE_BITS 8
#define BYTE_MASK 0xFFu
#define BYTE_VALUES 256
#define PHASES 4
#define PHASE_MASK (PHASES - 1)
#define SYAV_MASK 0x87878787u
#define SYAV_MULTIPLIER 0x11u
#define SYAV_LOW_BITS 0x07u
#define NIBBLE_BITS 4
#define INVERSE_ROUNDS 5 /* Newton steps for an odd number's inverse mod 2^32 */
#define LOOKAHEAD_FREE_BITS 4 /* closure lookahead: at most 2^4 completions */
#define MOST_AFTER_STEPS 4 /* the lookahead's completed steps (t2: 3) */
#define MANTISSA_TWO_23 0x4B000000u
#define TWO_23 8388608.0f
#define VALUE_SCALE 256.0f
#define SCORE_UNSCALE (1.0f / (VALUE_SCALE * VALUE_SCALE))
#define VALUE_SHIFT \
	4 /* a tie: parent rank << RANK_SHIFT | value-0 rank << VALUE_SHIFT | high bits */
#define RANK_SHIFT (VALUE_SHIFT + BYTE_BITS)
#define TIE_MASK 0xFFFFFFu
#define CHOICE_BITS \
	4 /* a completion's key: ring cost bits << 32 | tie << CHOICE_BITS | choice */
#define COST_SHIFT 32
#define NO_LIMIT UINT64_MAX
#define EMPTY_STATE UINT32_MAX /* states have at most 24 bits */
#define HASH_MULTIPLIER 0x9E3779B1u
#define TEAMS_OF_WARPS 4 /* warp teams a block */
#define CAPACITY_FACTOR \
	4 /* the table's states: 4 keep, at least STATES_FLOOR */
#define STATES_FLOOR 64
#define REACH_WIDENING \
	1.25f /* the predicted bound: the previous reach a quarter wider */
#define WIDEN_FACTOR 2.0f /* a bound too tight: its reach doubled */
#define WIDEN_TRIES 3 /* then no bound */
#define UNITS_A_THREAD \
	4 /* a gather's independent units a thread at a time (an item's high bits, or items) */
#define GROUP_COUNT_BITS \
	3 /* a lane's under-limit units of a group (0..UNITS_A_THREAD) in bits, a ballot a bit */
#define FULL_WARP 0xFFFFFFFFu
#define SM80_MAJOR \
	8 /* sm_80's own kernels (fitq_beam_sm80_kernels): the CMP 170HX measured faster */
#define SM80_MINOR 0
#define SM80_LEAST_KEEP \
	32 /* the unweighted fast beam's keeps with sm_80 kernels (keep 16 measured slower; 8 and 512 not measured) */
#define SM80_MOST_KEEP 256
#define SM80_BOUNDED_KEEP \
	64 /* its registers bounded for SM80_BOUNDED_BLOCKS (128 registers: 8 blocks) */
#define SM80_BOUNDED_BLOCKS 10
#define MOST_DEVICES 16 /* cards with their own scratch */
#ifndef HEAD_SCRATCH_BYTES /* the tail's head beams and histories a chunk (a test may set less) */
#define HEAD_SCRATCH_BYTES ((size_t)256 << 20)
#endif
#define SYAV_PHASE_MULTIPLIER_0 0x229C08B7u
#define SYAV_PHASE_MULTIPLIER_1 0x1721C301u
#define SYAV_PHASE_MULTIPLIER_2 0x1CBE79B1u
#define SYAV_PHASE_MULTIPLIER_3 0xEF93FDEDu
#define SLOTS_PER_STATE 2 /* the merge's hash table at most half full */
#define VECTOR_ALIGNMENT \
	16 /* a parent, and the shared memory: 16-byte accesses */
#define BEAM_BUFFERS 2 /* a step's beam and the next one's */
#define NEWTON_SCALE 2u /* x (2 - a x) */
#define RANK_SEARCH_FIRST_STEP (BYTE_VALUES / 2)
#define FIRST_SPAN 2 /* the bitonic sort's first merges: pairs */
#define QUARTERS 4
#define HALVES 2
#define RING_WARPS \
	2 /* a ring: a warp's waiting candidates and a warp's appends */
#define PASSES 2 /* the tail-biting passes */
#define BOOL_VALUES 2 /* false, true */
#define T2_SYMBOL_BITS 8
#define T2P5_SYMBOL_BITS 10
#define T3_SYMBOL_BITS 12
enum {
	WORD_VALUE_1 = 1,
	WORD_VALUE_2,
	WORD_VALUE_3
}; /* a step's values after its first */
enum beam_width {
	WIDTH_8 = 8,
	WIDTH_16 = 16,
	WIDTH_32 = 32,
	WIDTH_64 = 64,
	WIDTH_128 = 128,
	WIDTH_256 = 256,
	WIDTH_512 = 512
}; /* the kernels' keeps */

__constant__ uint32_t syav_constants[PHASES] = { SYAV_PHASE_MULTIPLIER_0,
						 SYAV_PHASE_MULTIPLIER_1,
						 SYAV_PHASE_MULTIPLIER_2,
						 SYAV_PHASE_MULTIPLIER_3 };
/* the hash's byte 0's value */
__host__ __device__ constexpr uint8_t byte_value(uint32_t byte)
{
	return (uint8_t)(byte + (byte & SYAV_MASK & BYTE_MASK) +
			 ((byte & SYAV_LOW_BITS) << NIBBLE_BITS));
}
/* the hash's byte 0 by value 0 (two bytes a value: the (value, byte) order), and each rank's value; built by the
 * compiler, so every card holds them from its module's load */
struct rank_table {
	uint8_t bytes[BYTE_VALUES], values[BYTE_VALUES];
};
constexpr rank_table make_rank_table()
{
	rank_table table = {};
	int rank = 0;
	for (uint32_t value = 0; value < BYTE_VALUES; value++)
		for (uint32_t byte = 0; byte < BYTE_VALUES; byte++)
			if (byte_value(byte) == value) {
				table.bytes[rank] = (uint8_t)byte;
				table.values[rank++] = (uint8_t)value;
			}
	return table;
}
__constant__ rank_table ranks = make_rank_table();
/* a block's copy of the bytes (lanes read different ranks); a rank's value is its byte's */
__shared__ uint8_t block_rank_bytes[BYTE_VALUES];

template <int KEEP> struct shape {
	static constexpr int threads = KEEP < WARP_THREADS ? WARP_THREADS :
							     KEEP;
	static constexpr int teams = threads == WARP_THREADS ? TEAMS_OF_WARPS :
							       1;
	static constexpr int capacity = CAPACITY_FACTOR * KEEP < STATES_FLOOR ?
						STATES_FLOOR :
						CAPACITY_FACTOR * KEEP;
	static constexpr int slots = SLOTS_PER_STATE * capacity;
	static constexpr int slot_bits = __builtin_ctz(slots);
};

/* A step's search: rounded targets (2^23 + 256 x), weights, the hash's multiplier and its inverse mod 256, value 0's
 * place among the ranks (the first at or above its target) and a forced position's fixed low bits */
struct step_search {
	float target[STEP_VALUES], weight[STEP_VALUES];
	uint32_t multiplier, inverse, fixed_mask, fixed_value, phase;
	int split;
};

/* Pass 2's widened tail runs in two segments: head teams (keep) up to the tail's first position, which leave their
 * beam and history per tile in global memory; then tail teams (tail keep) for the tail, the completion and the
 * backtrace through both histories. A whole tile is one segment. */
enum segment_role { WHOLE_TILE, HEAD_SEGMENT, TAIL_SEGMENT };

struct segment {
	int role, tail_position, head_keep;
	long first, count; /* the tiles [first, first + count) */
	/* the head's beam at tail_position ([count][head_keep]; [count]) and history
	 * ([count][TILE_STEPS + 1][head_keep]) */
	uint32_t *beam_window, *beam_count, *beam_end_state, *head_window;
	float *beam_cost, *beam_reach;
	uint16_t *head_parent;
};

/* A gather's parent: the end of its units (their exclusive prefix sum plus its own), the origin taking a unit to its
 * rank's (rank times the high bits' count), its window shifted by a symbol and its cost */
struct __align__(VECTOR_ALIGNMENT) parent_entry {
	uint32_t end, origin, base;
	float cost;
};

/* A team's shared state; the fast kernel's (FAST) also holds the gather's parents and their units. Its fields that
 * are never live together share memory: the gather's parents and the completion's unit ranges; the step's table and,
 * after a tile's last step, its lookahead's completed steps and chosen path (the next table_clear is the next tile's
 * or pass's, whose backtrace writes the path anew). */
template <int KEEP, bool FAST> struct team_memory {
	float error0[BYTE_VALUES]; /* the step's value-0 error by rank */
	uint32_t window[BEAM_BUFFERS][KEEP];
	float cost[BEAM_BUFFERS][KEEP];
	union {
		parent_entry parents[KEEP];
		struct {
			uint32_t range_low[KEEP], offset[KEEP + 1];
		};
	};
	union {
		struct {
			uint32_t slot_state[shape<KEEP>::slots];
			unsigned long long slot_key[shape<KEEP>::slots];
		};
		struct {
			uint32_t windows[TILE_STEPS]; /* the chosen path */
			/* the lookahead's completed steps */
			step_search after[MOST_AFTER_STEPS];
		};
	};
	unsigned long long sorted[shape<KEEP>::capacity];
	float weight[TILE_SIDE_VALUES];
	unsigned long long best; /* the least completion */
	uint32_t states, overflow, end_state, units,
		warp_sums[KEEP / WARP_THREADS + 1];
};
template <int KEEP> struct team_memory<KEEP, false> {
	float error0[BYTE_VALUES];
	uint32_t window[BEAM_BUFFERS][KEEP];
	float cost[BEAM_BUFFERS][KEEP];
	uint32_t range_low[KEEP], offset[KEEP + 1];
	uint32_t slot_state[shape<KEEP>::slots];
	unsigned long long slot_key[shape<KEEP>::slots];
	unsigned long long sorted[shape<KEEP>::capacity];
	uint32_t windows[TILE_STEPS];
	step_search after[MOST_AFTER_STEPS];
	float weight[TILE_SIDE_VALUES];
	unsigned long long best;
	uint32_t states, overflow, end_state,
		warp_sums[KEEP / WARP_THREADS + 1];
};

/* A rank's hash byte and value: the fast kernel's from its block's copy, the committed one's from constant memory */
template <bool FAST, typename INDEX>
__device__ __forceinline__ uint8_t rank_byte(INDEX rank)
{
	if constexpr (FAST)
		return block_rank_bytes[rank];
	else
		return ranks.bytes[rank];
}
template <bool FAST, typename INDEX>
__device__ __forceinline__ uint8_t rank_value(INDEX rank)
{
	if constexpr (FAST)
		return byte_value(block_rank_bytes[rank]);
	else
		return ranks.values[rank];
}

__device__ __forceinline__ float placed(uint32_t value) /* 2^23 + 256 value */
{
	return __uint_as_float(MANTISSA_TWO_23 | (value << BYTE_BITS));
}

__device__ __forceinline__ float value_error(float placed_value, float target,
					     float weight, bool weighted)
{
	const float difference = __fsub_rn(placed_value, target);
	const float square = __fmul_rn(difference, difference);
	return weighted ? __fmul_rn(weight, square) : square;
}

__device__ __forceinline__ float
rest_error(uint32_t word, const step_search &at, bool weighted)
{
	const float e1 = value_error(
		placed((word >> (WORD_VALUE_1 * BYTE_BITS)) & BYTE_MASK),
		at.target[WORD_VALUE_1], at.weight[WORD_VALUE_1], weighted);
	const float e2 = value_error(
		placed((word >> (WORD_VALUE_2 * BYTE_BITS)) & BYTE_MASK),
		at.target[WORD_VALUE_2], at.weight[WORD_VALUE_2], weighted);
	const float e3 = value_error(placed(word >> (WORD_VALUE_3 * BYTE_BITS)),
				     at.target[WORD_VALUE_3],
				     at.weight[WORD_VALUE_3], weighted);
	return __fadd_rn(__fadd_rn(e1, e2), e3);
}

__device__ __forceinline__ uint32_t syav_word(uint32_t window,
					      const step_search &at)
{
	const uint32_t hashed = window * at.multiplier;
	return (hashed & SYAV_MASK) * SYAV_MULTIPLIER + hashed;
}

/* A step's cost after cost: (cost + e0) + ((e1 + e2) + e3) */
__device__ __forceinline__ float step_cost(float cost, uint32_t window,
					   const step_search &at, bool weighted)
{
	const uint32_t word = syav_word(window, at);
	const float partial = __fadd_rn(
		cost, value_error(placed(word & BYTE_MASK), at.target[0],
				  at.weight[0], weighted));
	return __fadd_rn(partial, rest_error(word, at, weighted));
}

__device__ __forceinline__ unsigned long long key_of(float cost, uint32_t tie)
{
	return (unsigned long long)__float_as_uint(cost) << COST_SHIFT | tie;
}

__device__ __forceinline__ float cost_of(unsigned long long key)
{
	return key == NO_LIMIT ? INFINITY :
				 __uint_as_float((uint32_t)(key >> COST_SHIFT));
}

/* A forced position's fixed low symbol bits (the count) and their value */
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
 * completions */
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

template <int SYMBOL_BITS, bool WEIGHTED, bool FAST>
__device__ step_search search_of(const float *targets, long tiles, long tile,
				 const float *weight, int step, int position,
				 bool forced, uint32_t end_state)
{
	step_search at;
	at.phase = (uint32_t)step & PHASE_MASK;
	at.multiplier = syav_constants[at.phase];
	uint32_t inverse = 1;
#pragma unroll
	for (int round = 0; round < INVERSE_ROUNDS; round++)
		inverse *= NEWTON_SCALE - at.multiplier * inverse;
	at.inverse = inverse & BYTE_MASK;
#pragma unroll
	for (int value = 0; value < STEP_VALUES; value++) {
		at.target[value] = __fadd_rn(
			TWO_23,
			rintf(targets[(long)(STEP_VALUES * step + value) * tiles +
				      tile] *
			      VALUE_SCALE));
		at.weight[value] = WEIGHTED ?
					   weight[(STEP_VALUES * step + value) %
						  TILE_SIDE_VALUES] :
					   1.0f;
	}
	int split =
		0; /* the first rank whose value is at or above the target */
	for (int half = RANK_SEARCH_FIRST_STEP; half > 0; half >>= 1)
		if (placed(rank_value<FAST>(split + half - 1)) < at.target[0])
			split += half;
	if (split == BYTE_VALUES - 1 &&
	    placed(rank_value<FAST>(split)) < at.target[0])
		split = BYTE_VALUES;
	at.split = split;
	const int fixed = forced ? fixed_bits_of<SYMBOL_BITS>(position) : 0;
	at.fixed_mask = (1u << fixed) - 1u;
	at.fixed_value = fixed ? (end_state >>
				  ((TILE_STEPS - 1 - position) * SYMBOL_BITS)) &
					 at.fixed_mask :
				 0u;
	return at;
}

template <int KEEP> struct team {
	static constexpr int threads = shape<KEEP>::threads;
	__device__ static void sync()
	{
		if constexpr (threads == WARP_THREADS)
			__syncwarp();
		else
			__syncthreads();
	}
	__device__ static int lane()
	{
		return threads == WARP_THREADS ? threadIdx.x % WARP_THREADS :
						 threadIdx.x;
	}
};

/* The team's inclusive prefix sum of one value a thread */
template <int KEEP, bool FAST>
__device__ uint32_t team_prefix(team_memory<KEEP, FAST> &memory, uint32_t value)
{
	const int lane = team<KEEP>::lane(), warp_lane = lane % WARP_THREADS,
		  warp = lane / WARP_THREADS;
	uint32_t sum = value;
#pragma unroll
	for (int shift = 1; shift < WARP_THREADS; shift <<= 1) {
		const uint32_t lower = __shfl_up_sync(FULL_WARP, sum, shift);
		if (warp_lane >= shift)
			sum += lower;
	}
	if constexpr (team<KEEP>::threads > WARP_THREADS) {
		if (warp_lane == WARP_THREADS - 1)
			memory.warp_sums[warp] = sum;
		team<KEEP>::sync();
		uint32_t before = 0;
		for (int earlier = 0; earlier < warp; earlier++)
			before += memory.warp_sums[earlier];
		sum += before;
	}
	return sum;
}

/* The exclusive prefix sums of one value a thread (threads <= KEEP's): offset[0..n] */
template <int KEEP, bool FAST>
__device__ void team_scan(team_memory<KEEP, FAST> &memory, uint32_t value)
{
	const int lane = team<KEEP>::lane();
	const uint32_t sum = team_prefix<KEEP, FAST>(memory, value);
	if (lane < KEEP)
		memory.offset[lane + 1] = sum;
	if (lane == 0)
		memory.offset[0] = 0;
	team<KEEP>::sync();
}

/* A state's least key into the table; a new state past capacity sets overflow instead. A lost claim returns its
 * count, so at overflow the table holds at least capacity - threads >= KEEP states. */
template <int KEEP, bool FAST>
__device__ void table_insert(team_memory<KEEP, FAST> &memory, uint32_t state,
			     unsigned long long key)
{
	uint32_t slot = (state * HASH_MULTIPLIER) >>
			(WINDOW_BITS - shape<KEEP>::slot_bits);
	while (true) {
		uint32_t held = memory.slot_state[slot];
		if (held == EMPTY_STATE) {
			if (atomicAdd(&memory.states, 1u) >=
			    (uint32_t)shape<KEEP>::capacity) {
				memory.overflow = 1;
				return;
			}
			held = atomicCAS(&memory.slot_state[slot], EMPTY_STATE,
					 state);
			if (held == EMPTY_STATE)
				held = state;
			else
				atomicSub(&memory.states, 1u);
		}
		if (held == state) {
			atomicMin(&memory.slot_key[slot], key);
			return;
		}
		slot = (slot + 1) & (shape<KEEP>::slots - 1);
	}
}

template <int KEEP, bool FAST>
__device__ void table_clear(team_memory<KEEP, FAST> &memory)
{
	for (int slot = team<KEEP>::lane(); slot < shape<KEEP>::slots;
	     slot += team<KEEP>::threads) {
		memory.slot_state[slot] = EMPTY_STATE;
		memory.slot_key[slot] = NO_LIMIT;
	}
	if (team<KEEP>::lane() == 0) {
		memory.states = 0;
		memory.overflow = 0;
	}
	team<KEEP>::sync();
}

/* The first SIZE (a power of two, at least the team's threads) of the compacted keys, padded with NO_LIMIT, sorted
 * (bitonic) in registers: key r of a lane is index lane * per_lane + r; strides below per_lane within a lane, below a
 * warp's keys by shuffles, wider ones through sorted[] (two team syncs a stage). The first KEEP back into sorted[].
 * An exchange keeps the least or the greatest key; SELECT_EXCHANGE (sm_80's kernels) by one compare and its select,
 * where sm_80 forms a 64-bit min or max from two compares and two selects (no IMNMX.U64, no SEL.64). */
#define SELECT_EXCHANGED(key, other, least) \
	((((other) < (key)) == (least)) ? (other) : (key))
template <int KEEP, int SIZE, bool SELECT_EXCHANGE>
__device__ __forceinline__ void sort_registers(team_memory<KEEP, true> &memory,
					       int count)
{
	constexpr int threads = team<KEEP>::threads, per_lane = SIZE / threads,
		      warp_keys = per_lane * WARP_THREADS;
	static_assert(SIZE % threads == 0 && SIZE <= shape<KEEP>::capacity,
		      "a sort size of whole lanes within the table's capacity");
	const int lane = team<KEEP>::lane();
	unsigned long long key[per_lane];
#pragma unroll
	for (int r = 0; r < per_lane; r++) {
		const int index = lane * per_lane + r;
		key[r] = index < count ? memory.sorted[index] : NO_LIMIT;
	}
	if constexpr (SIZE > warp_keys)
		team<KEEP>::sync(); /* every key read before a wide stage writes */
#pragma unroll
	for (int span = FIRST_SPAN; span <= SIZE; span <<= 1) {
#pragma unroll
		for (int stride = span >> 1; stride > 0; stride >>= 1) {
			if (stride < per_lane) {
#pragma unroll
				for (int r = 0; r < per_lane; r++) {
					if (r & stride)
						continue;
					const int index = lane * per_lane + r;
					const unsigned long long
						a = key[r],
						b = key[r | stride];
					if ((a > b) == ((index & span) == 0)) {
						key[r] = b;
						key[r | stride] = a;
					}
				}
			} else if (stride < warp_keys) {
#pragma unroll
				for (int r = 0; r < per_lane; r++) {
					const int index = lane * per_lane + r;
					const unsigned long long other =
						__shfl_xor_sync(
							FULL_WARP, key[r],
							stride / per_lane);
					const bool lower = (index & stride) ==
							   0,
						   ascending = (index & span) ==
							       0;
					if constexpr (SELECT_EXCHANGE)
						key[r] = SELECT_EXCHANGED(
							key[r], other,
							lower == ascending);
					else
						key[r] = lower == ascending ?
								 min(key[r],
								     other) :
								 max(key[r],
								     other);
				}
			} else {
#pragma unroll
				for (int r = 0; r < per_lane; r++)
					memory.sorted[lane * per_lane + r] =
						key[r];
				team<KEEP>::sync();
#pragma unroll
				for (int r = 0; r < per_lane; r++) {
					const int index = lane * per_lane + r;
					const unsigned long long other =
						memory.sorted[index ^ stride];
					const bool lower = (index & stride) ==
							   0,
						   ascending = (index & span) ==
							       0;
					if constexpr (SELECT_EXCHANGE)
						key[r] = SELECT_EXCHANGED(
							key[r], other,
							lower == ascending);
					else
						key[r] = lower == ascending ?
								 min(key[r],
								     other) :
								 max(key[r],
								     other);
				}
				team<KEEP>::sync();
			}
		}
	}
	if constexpr (SIZE <= warp_keys)
		team<KEEP>::sync(); /* one warp: its reads before the write back */
#pragma unroll
	for (int r = 0; r < per_lane; r++)
		if (lane * per_lane + r < KEEP)
			memory.sorted[lane * per_lane + r] = key[r];
	team<KEEP>::sync();
}

/* The table's keys sorted into sorted[0..min(count, KEEP)) (the beam reads no further), count returned: compacted
 * (any order: the keys are unique and the sort total), then sorted at the least of the capacity's quarter, half or
 * whole that holds them in registers (FAST), or all of them (bitonic) in sorted[] */
template <int KEEP, bool FAST, bool SELECT_EXCHANGE>
__device__ int table_sort(team_memory<KEEP, FAST> &memory)
{
	constexpr int capacity = shape<KEEP>::capacity,
		      threads = team<KEEP>::threads;
	constexpr int quarter = capacity / QUARTERS > threads ?
					capacity / QUARTERS :
					threads,
		      half = capacity / HALVES > threads ? capacity / HALVES :
							   threads;
	const int lane = team<KEEP>::lane();
	if (lane == 0)
		memory.states = 0;
	team<KEEP>::sync();
	for (int slot = lane; slot < shape<KEEP>::slots; slot += threads)
		if (memory.slot_state[slot] != EMPTY_STATE)
			memory.sorted[atomicAdd(&memory.states, 1u)] =
				memory.slot_key[slot];
	team<KEEP>::sync();
	const int count = (int)memory.states;
	if constexpr (FAST) {
		if (count <= quarter)
			sort_registers<KEEP, quarter, SELECT_EXCHANGE>(memory,
								       count);
		else if (count <= half)
			sort_registers<KEEP, half, SELECT_EXCHANGE>(memory,
								    count);
		else
			sort_registers<KEEP, capacity, SELECT_EXCHANGE>(memory,
									count);
		return count;
	}
	int size = 1;
	while (size < count)
		size <<= 1;
	for (int index = count + lane; index < size; index += threads)
		memory.sorted[index] = NO_LIMIT;
	team<KEEP>::sync();
	for (int span = FIRST_SPAN; span <= size; span <<= 1)
		for (int stride = span >> 1; stride > 0; stride >>= 1) {
			for (int index = lane; index < size; index += threads) {
				const int partner = index ^ stride;
				if (partner > index) {
					const unsigned long long
						a = memory.sorted[index],
						b = memory.sorted[partner];
					if ((a > b) == ((index & span) == 0)) {
						memory.sorted[index] = b;
						memory.sorted[partner] = a;
					}
				}
			}
			team<KEEP>::sync();
		}
	return count;
}

/* The low symbol byte under a parent's shifted window (base) whose hash gives value 0 a rank */
template <bool FAST>
__device__ __forceinline__ uint32_t low_byte_of(uint32_t rank, uint32_t base,
						const step_search &at)
{
	return ((uint32_t)(uint8_t)(rank_byte<FAST>(rank) -
				    (uint8_t)(base * at.multiplier)) *
		at.inverse) &
	       BYTE_MASK;
}

/* A candidate's window from its key's tie and the parents' windows */
template <int SYMBOL_BITS, bool FAST>
__device__ __forceinline__ uint32_t window_of(uint32_t tie,
					      const uint32_t *parents,
					      const step_search &at)
{
	const uint32_t base = parents[tie >> RANK_SHIFT] << SYMBOL_BITS;
	if constexpr (!FAST) { /* the committed kernel's text, so its SASS */
		const uint32_t low =
			((uint32_t)(uint8_t)(ranks.bytes[(tie >> VALUE_SHIFT) &
							 BYTE_MASK] -
					     (uint8_t)(base * at.multiplier)) *
			 at.inverse) &
			BYTE_MASK;
		return base |
		       ((tie & ((1u << VALUE_SHIFT) - 1u)) << BYTE_BITS) | low;
	}
	return base | ((tie & ((1u << VALUE_SHIFT) - 1u)) << BYTE_BITS) |
	       low_byte_of<FAST>((tie >> VALUE_SHIFT) & BYTE_MASK, base, at);
}

/* Each parent's value-0 ranks whose partial cost (cost + e0) is at most bound: offsets of their units */
template <int SYMBOL_BITS, int KEEP, bool FAST>
__device__ void unit_ranges(team_memory<KEEP, FAST> &memory, int buffer,
			    int count, const step_search &at, float bound)
{
	constexpr uint32_t high_count = 1u << (SYMBOL_BITS - BYTE_BITS);
	const int lane = team<KEEP>::lane();
	uint32_t units = 0;
	if (lane < count) {
		const float cost = memory.cost[buffer][lane];
		int high = at.split - 1, low = at.split; /* ranks [low, high] */
		for (int step = BYTE_VALUES; step > 0;
		     step >>=
		     1) /* the last rank up with a partial cost in bound */
			if (high + step < BYTE_VALUES &&
			    __fadd_rn(cost, memory.error0[high + step]) <=
				    bound)
				high += step;
		for (int step = BYTE_VALUES; step > 0;
		     step >>= 1) /* the first rank down */
			if (low - step >= 0 &&
			    __fadd_rn(cost, memory.error0[low - step]) <= bound)
				low -= step;
		memory.range_low[lane] = (uint32_t)low;
		units = high >= low ? (uint32_t)(high - low + 1) * high_count :
				      0u;
	}
	team_scan<KEEP, FAST>(memory, units);
}

/* Each parent's value-0 ranks whose partial cost (cost + e0) is at most bound, as its gather entry; the units' total */
template <int SYMBOL_BITS, int KEEP>
__device__ uint32_t parent_units(team_memory<KEEP, true> &memory, int buffer,
				 int count, const step_search &at, float bound)
{
	constexpr uint32_t high_count = 1u << (SYMBOL_BITS - BYTE_BITS);
	const int lane = team<KEEP>::lane();
	uint32_t units = 0;
	int low = at.split;
	if (lane < count) {
		const float cost = memory.cost[buffer][lane];
		int high = at.split - 1; /* ranks [low, high] */
		for (int step = BYTE_VALUES; step > 0; step >>= 1)
			if (high + step < BYTE_VALUES &&
			    __fadd_rn(cost, memory.error0[high + step]) <=
				    bound)
				high += step;
		for (int step = BYTE_VALUES; step > 0; step >>= 1)
			if (low - step >= 0 &&
			    __fadd_rn(cost, memory.error0[low - step]) <= bound)
				low -= step;
		units = high >= low ? (uint32_t)(high - low + 1) * high_count :
				      0u;
	}
	const uint32_t end = team_prefix<KEEP, true>(memory, units);
	if (lane < count)
		memory.parents[lane] = {
			end, (uint32_t)low * high_count - (end - units),
			memory.window[buffer][lane] << SYMBOL_BITS,
			memory.cost[buffer][lane]
		};
	if (lane == (count > 0 ? count : 1) - 1) /* an empty beam: lane 0's 0 */
		memory.units = end;
	team<KEEP>::sync();
	return memory.units;
}

/* A warp's candidates waiting in its ring (in sorted[]: a gather does not use it), a full warp of them into the table
 * at a time. head and tail count appends, the same in every lane. */
template <int SYMBOL_BITS, int KEEP> struct candidate_ring {
	static constexpr int warps = team<KEEP>::threads / WARP_THREADS,
			     size = shape<KEEP>::capacity / warps;
	static_assert(
		size >= RING_WARPS * WARP_THREADS && (size & (size - 1)) == 0,
		"a ring holds a warp's waiting candidates and a warp's appends");
	static_assert(UNITS_A_THREAD < 1 << GROUP_COUNT_BITS,
		      "a lane's count of a group's units in GROUP_COUNT_BITS");
	unsigned long long *keys;
	uint32_t head, tail;
	__device__ void insert(team_memory<KEEP, true> &memory, int buffer,
			       const step_search &at, unsigned long long key)
	{
		constexpr uint32_t state_mask =
			(1u << (WINDOW_BITS - SYMBOL_BITS)) - 1u;
		const uint32_t window = window_of<SYMBOL_BITS, true>(
			(uint32_t)key & TIE_MASK, memory.window[buffer], at);
		table_insert<KEEP, true>(memory, window & state_mask, key);
	}
	/* a lane's candidate (under: it is one) appended; a full warp of waiting ones inserted */
	__device__ void append(team_memory<KEEP, true> &memory, int buffer,
			       const step_search &at, bool under,
			       unsigned long long key)
	{
		const int warp_lane = threadIdx.x % WARP_THREADS;
		const uint32_t ballot = __ballot_sync(FULL_WARP, under);
		if (under)
			keys[(tail + __popc(ballot & ((1u << warp_lane) - 1u))) &
			     (size - 1)] = key;
		tail += __popc(ballot);
		if (tail - head < WARP_THREADS)
			return;
		__syncwarp();
		const unsigned long long waiting =
			keys[(head + warp_lane) & (size - 1)];
		__syncwarp();
		head += WARP_THREADS;
		insert(memory, buffer, at, waiting);
	}
	/* a group's units (under: a lane's candidates) appended at once: a lane's count by GROUP_COUNT_BITS ballots,
	 * its candidates stored from its rank, then the waiting ones inserted a full warp at a time; a group the ring
	 * cannot take beside the waiting ones goes a unit at a time. Returns whether the table has overflowed (checked
	 * after inserts: only an insert sets it). */
	__device__ bool
	append_group(team_memory<KEEP, true> &memory, int buffer,
		     const step_search &at, const bool (&under)[UNITS_A_THREAD],
		     const unsigned long long (&key)[UNITS_A_THREAD])
	{
		const int warp_lane = threadIdx.x % WARP_THREADS;
		uint32_t count = 0, rank = 0, total = 0;
#pragma unroll
		for (int unit = 0; unit < UNITS_A_THREAD; unit++)
			count += under[unit];
#pragma unroll
		for (int bit = 0; bit < GROUP_COUNT_BITS; bit++) {
			const uint32_t ballot =
				__ballot_sync(FULL_WARP, count >> bit & 1u);
			rank += (uint32_t)__popc(ballot &
						 ((1u << warp_lane) - 1u))
				<< bit;
			total += (uint32_t)__popc(ballot) << bit;
		}
		if (total > (uint32_t)(size - (WARP_THREADS - 1))) {
#pragma unroll
			for (int unit = 0; unit < UNITS_A_THREAD; unit++)
				append(memory, buffer, at, under[unit],
				       key[unit]);
			return __any_sync(
				FULL_WARP,
				*(volatile uint32_t *)&memory.overflow);
		}
		uint32_t place = tail + rank;
#pragma unroll
		for (int unit = 0; unit < UNITS_A_THREAD; unit++)
			if (under[unit])
				keys[place++ & (size - 1)] = key[unit];
		tail += total;
		if (tail - head < WARP_THREADS)
			return false;
		do {
			__syncwarp();
			const unsigned long long waiting =
				keys[(head + warp_lane) & (size - 1)];
			__syncwarp();
			head += WARP_THREADS;
			insert(memory, buffer, at, waiting);
		} while (tail - head >= WARP_THREADS);
		return __any_sync(FULL_WARP,
				  *(volatile uint32_t *)&memory.overflow);
	}
	__device__ void drain(team_memory<KEEP, true> &memory, int buffer,
			      const step_search &at)
	{
		const int warp_lane = threadIdx.x % WARP_THREADS;
		__syncwarp();
		if ((uint32_t)warp_lane < tail - head)
			insert(memory, buffer, at,
			       keys[(head + warp_lane) & (size - 1)]);
	}
};

/* The step's candidates under limit (key) into the table (the committed kernel): a thread a unit, each inserted */
template <int SYMBOL_BITS, int KEEP, bool WEIGHTED>
__device__ void gather_units(team_memory<KEEP, false> &memory, int buffer,
			     int count, const step_search &at,
			     unsigned long long limit)
{
	constexpr int high_bits = SYMBOL_BITS - BYTE_BITS;
	constexpr uint32_t state_mask =
		(1u << (WINDOW_BITS - SYMBOL_BITS)) - 1u;
	unit_ranges<SYMBOL_BITS, KEEP, false>(memory, buffer, count, at,
					      cost_of(limit));
	const uint32_t total = memory.offset[count];
	int parent = 0;
	for (uint32_t unit = team<KEEP>::lane(); unit < total;
	     unit += team<KEEP>::threads) {
		while (memory.offset[parent + 1] <= unit)
			parent++;
		const uint32_t local = unit - memory.offset[parent];
		const uint32_t rank =
			memory.range_low[parent] + (local >> high_bits);
		const uint32_t high = local & ((1u << high_bits) - 1u);
		const uint32_t base = memory.window[buffer][parent]
				      << SYMBOL_BITS;
		const uint32_t low = low_byte_of<false>(rank, base, at);
		const uint32_t symbol = high << BYTE_BITS | low;
		if ((symbol & at.fixed_mask) != at.fixed_value)
			continue;
		const uint32_t window = base | symbol;
		const float partial = __fadd_rn(memory.cost[buffer][parent],
						memory.error0[rank]);
		const float total_cost =
			__fadd_rn(partial, rest_error(syav_word(window, at), at,
						      WEIGHTED));
		const unsigned long long key =
			key_of(total_cost, (uint32_t)parent << RANK_SHIFT |
						   rank << VALUE_SHIFT | high);
		if (key <= limit)
			table_insert<KEEP, false>(memory, window & state_mask,
						  key);
	}
	team<KEEP>::sync();
}

/* The step's candidates under limit (key) into the table. A thread takes an item (a parent's value-0 rank) a round and
 * its high bits' units, UNITS_A_THREAD at a time (several items a round when a rank has fewer); its parents' entries
 * stay in registers until its items pass their ends. A table that overflows stops the gather (its step runs again).
 * GROUP_APPEND: a group's units appended at once (append_group), the overflow checked after inserts, not a round. */
template <int SYMBOL_BITS, int KEEP, bool WEIGHTED, bool GROUP_APPEND>
__device__ void gather_items(team_memory<KEEP, true> &memory, int buffer,
			     int count, const step_search &at,
			     unsigned long long limit)
{
	constexpr int high_bits = SYMBOL_BITS - BYTE_BITS,
		      high_count = 1 << high_bits,
		      threads = team<KEEP>::threads;
	constexpr int items = high_count < UNITS_A_THREAD ?
				      UNITS_A_THREAD / high_count :
				      1,
		      item_units = items * high_count;
	static_assert(item_units % UNITS_A_THREAD == 0,
		      "a round's units in whole groups");
	const uint32_t total = parent_units<SYMBOL_BITS, KEEP>(
		memory, buffer, count, at, cost_of(limit));
	const uint32_t total_items = total >> high_bits,
		       rounds = (total_items + items * threads - 1) /
				(items * threads);
	const int lane = team<KEEP>::lane();
	candidate_ring<SYMBOL_BITS, KEEP> ring = {
		memory.sorted + lane / WARP_THREADS *
					candidate_ring<SYMBOL_BITS, KEEP>::size,
		0, 0
	};
	int parent[items];
	parent_entry held[items];
#pragma unroll
	for (int item = 0; item < items; item++) {
		parent[item] = 0;
		held[item] = memory.parents[0];
	}
	bool overflowed = false; /* GROUP_APPEND's */
	for (uint32_t round = 0; round < rounds; round++) {
		if constexpr (GROUP_APPEND) {
			if (overflowed)
				break;
		} else if (__any_sync(FULL_WARP,
				      *(volatile uint32_t *)&memory.overflow))
			break;
		uint32_t rank[items], low[items];
		float partial[items];
		bool real[items];
#pragma unroll
		for (int item = 0; item < items; item++) {
			const uint32_t index =
				(round * items + item) * threads + lane;
			real[item] = index < total_items;
			const uint32_t unit = index << high_bits;
			while (real[item] && held[item].end <= unit)
				held[item] = memory.parents[++parent[item]];
			rank[item] = (unit + held[item].origin) >> high_bits &
				     BYTE_MASK;
			low[item] = low_byte_of<true>(rank[item],
						      held[item].base, at);
			partial[item] = __fadd_rn(held[item].cost,
						  memory.error0[rank[item]]);
		}
#pragma unroll
		for (int first = 0; first < item_units;
		     first += UNITS_A_THREAD) {
			unsigned long long key[UNITS_A_THREAD];
			bool under[UNITS_A_THREAD];
#pragma unroll
			for (int unit = 0; unit < UNITS_A_THREAD; unit++) {
				const int item = (first + unit) / high_count;
				const uint32_t high =
					(uint32_t)(first + unit) % high_count;
				const uint32_t symbol = high << BYTE_BITS |
							low[item];
				const uint32_t window = held[item].base |
							symbol;
				key[unit] = key_of(
					__fadd_rn(partial[item],
						  rest_error(syav_word(window,
								       at),
							     at, WEIGHTED)),
					(uint32_t)parent[item] << RANK_SHIFT |
						rank[item] << VALUE_SHIFT |
						high);
				under[unit] = real[item] &&
					      (symbol & at.fixed_mask) ==
						      at.fixed_value &&
					      key[unit] <= limit;
			}
			if constexpr (GROUP_APPEND) {
				if (!overflowed)
					overflowed = ring.append_group(
						memory, buffer, at, under, key);
			} else {
#pragma unroll
				for (int unit = 0; unit < UNITS_A_THREAD;
				     unit++)
					ring.append(memory, buffer, at,
						    under[unit], key[unit]);
			}
		}
	}
	ring.drain(memory, buffer, at);
	team<KEEP>::sync();
}

/* The step's value-0 errors by rank */
template <int KEEP, bool WEIGHTED, bool FAST>
__device__ void value_errors(team_memory<KEEP, FAST> &memory,
			     const step_search &at)
{
	for (int rank = team<KEEP>::lane(); rank < BYTE_VALUES;
	     rank += team<KEEP>::threads)
		if constexpr (FAST)
			memory.error0[rank] = value_error(
				placed(rank_value<true>(rank)), at.target[0],
				at.weight[0], WEIGHTED);
		else /* the committed kernel's text, so its SASS */
			memory.error0[rank] = value_error(
				placed(ranks.values[rank]), at.target[0],
				at.weight[0], WEIGHTED);
	team<KEEP>::sync();
}

/* One step: the next beam (sorted by key) into the other buffer and the history; returns its size. reach: the
 * previous step's keep-th cost minus its best parent's (INFINITY: no bound yet), updated */
template <int SYMBOL_BITS, int KEEP, bool WEIGHTED, bool FAST,
	  bool GROUP_APPEND, bool SELECT_EXCHANGE>
__device__ int beam_step(team_memory<KEEP, FAST> &memory, int buffer, int count,
			 const step_search &at, float *reach,
			 uint32_t *history_window, uint16_t *history_parent)
{
	value_errors<KEEP, WEIGHTED, FAST>(memory, at);
	table_clear<KEEP, FAST>(memory);
	const float best_parent = memory.cost[buffer][0];
	float spread = *reach * REACH_WIDENING;
	unsigned long long limit =
		spread < INFINITY ?
			key_of(__fadd_rn(best_parent, spread), TIE_MASK) :
			NO_LIMIT;
	int tries = 0, states;
	while (true) {
		if constexpr (FAST)
			gather_items<SYMBOL_BITS, KEEP, WEIGHTED, GROUP_APPEND>(
				memory, buffer, count, at, limit);
		else
			gather_units<SYMBOL_BITS, KEEP, WEIGHTED>(
				memory, buffer, count, at, limit);
		const bool overflow = memory.overflow;
		states = table_sort<KEEP, FAST, SELECT_EXCHANGE>(memory);
		if (overflow) { /* the keep least so far bound the step: run it again under them */
			limit = memory.sorted[KEEP - 1];
			table_clear<KEEP, FAST>(memory);
			for (int index = team<KEEP>::lane(); index < KEEP;
			     index += team<KEEP>::threads) {
				const unsigned long long key =
					memory.sorted[index];
				const uint32_t window =
					window_of<SYMBOL_BITS, FAST>(
						(uint32_t)key & TIE_MASK,
						memory.window[buffer], at);
				table_insert<KEEP, FAST>(
					memory,
					window & ((1u << (WINDOW_BITS -
							  SYMBOL_BITS)) -
						  1u),
					key);
			}
			team<KEEP>::sync();
			continue;
		}
		if (states >= KEEP || limit == NO_LIMIT)
			break;
		/* too few states under the bound: widen it (the table keeps what it has) */
		spread = __fmul_rn(spread, WIDEN_FACTOR);
		limit = ++tries < WIDEN_TRIES ?
				key_of(__fadd_rn(best_parent, spread),
				       TIE_MASK) :
				NO_LIMIT;
	}
	const int kept = states < KEEP ? states : KEEP;
	const int next = buffer ^ 1;
	for (int index = team<KEEP>::lane(); index < kept;
	     index += team<KEEP>::threads) {
		const unsigned long long key = memory.sorted[index];
		const uint32_t tie = (uint32_t)key & TIE_MASK;
		const uint32_t window = window_of<SYMBOL_BITS, FAST>(
			tie, memory.window[buffer], at);
		memory.window[next][index] = window;
		memory.cost[next][index] = cost_of(key);
		history_window[index] = window;
		history_parent[index] = (uint16_t)(tie >> RANK_SHIFT);
	}
	team<KEEP>::sync();
	*reach = kept == KEEP ?
			 __fsub_rn(memory.cost[next][KEEP - 1], best_parent) :
			 INFINITY;
	return kept;
}

/* The closure lookahead at position last (pass 2): every candidate completed over the forced steps after it, the
 * least (ring cost, tie, choice) into memory.best */
template <int SYMBOL_BITS, int KEEP, bool WEIGHTED, bool FAST>
__device__ void complete(team_memory<KEEP, FAST> &memory, int buffer, int count,
			 const step_search &at, float reach)
{
	constexpr int last = lookahead_position<SYMBOL_BITS>(),
		      after = TILE_STEPS - 1 - last;
	constexpr int high_bits = SYMBOL_BITS - BYTE_BITS;
	value_errors<KEEP, WEIGHTED, FAST>(memory, at);
	if (team<KEEP>::lane() == 0)
		memory.best = NO_LIMIT;
	team<KEEP>::sync();
	const float best_parent = memory.cost[buffer][0];
	float spread = reach * REACH_WIDENING,
	      bound = spread < INFINITY ? __fadd_rn(best_parent, spread) :
					  INFINITY;
	int tries = 0;
	while (true) {
		unit_ranges<SYMBOL_BITS, KEEP, FAST>(memory, buffer, count, at,
						     bound);
		const uint32_t total = memory.offset[count];
		int parent = 0;
		for (uint32_t unit = team<KEEP>::lane(); unit < total;
		     unit += team<KEEP>::threads) {
			while (memory.offset[parent + 1] <= unit)
				parent++;
			const uint32_t local = unit - memory.offset[parent];
			const uint32_t rank =
				memory.range_low[parent] + (local >> high_bits);
			const uint32_t high = local & ((1u << high_bits) - 1u);
			const uint32_t base = memory.window[buffer][parent]
					      << SYMBOL_BITS;
			uint32_t symbol;
			if constexpr (FAST) {
				symbol = high << BYTE_BITS |
					 low_byte_of<FAST>(rank, base, at);
			} else { /* the committed kernel's order, so its SASS */
				const uint32_t low =
					low_byte_of<FAST>(rank, base, at);
				symbol = high << BYTE_BITS | low;
			}
			if ((symbol & at.fixed_mask) != at.fixed_value)
				continue;
			const uint32_t window = base | symbol;
			const float partial =
				__fadd_rn(memory.cost[buffer][parent],
					  memory.error0[rank]);
			const float cost = __fadd_rn(
				partial, rest_error(syav_word(window, at), at,
						    WEIGHTED));
			if (cost > bound ||
			    cost > cost_of(*(volatile unsigned long long
						     *)&memory.best))
				continue;
			const uint32_t tie = (uint32_t)parent << RANK_SHIFT |
					     rank << VALUE_SHIFT | high;
			int free_bits = 0;
#pragma unroll
			for (int step = 0; step < after; step++)
				free_bits +=
					SYMBOL_BITS -
					__popc(memory.after[step].fixed_mask);
			for (uint32_t choice = 0; choice < (1u << free_bits);
			     choice++) {
				uint32_t at_window = window, rest = choice;
				float ring = cost;
#pragma unroll
				for (int step = 0; step < after; step++) {
					const step_search &forced =
						memory.after[step];
					const int fixed =
						__popc(forced.fixed_mask);
					at_window = at_window << SYMBOL_BITS |
						    (rest &
						     ((1u << (SYMBOL_BITS -
							      fixed)) -
						      1u)) << fixed |
						    forced.fixed_value;
					rest >>= SYMBOL_BITS - fixed;
					ring = step_cost(ring, at_window,
							 forced, WEIGHTED);
				}
				atomicMin(&memory.best,
					  key_of(ring, 0) |
						  (unsigned long long)tie
							  << CHOICE_BITS |
						  choice);
			}
		}
		team<KEEP>::sync();
		const float best = cost_of(memory.best);
		if (best <= bound)
			break; /* a candidate above the bound rings above it: exact */
		bound = best < INFINITY ?
				best :
			++tries < WIDEN_TRIES ?
				__fadd_rn(best_parent,
					  spread = __fmul_rn(spread,
							     WIDEN_FACTOR)) :
				INFINITY;
		team<KEEP>::sync();
	}
}

/* One tile's segment: both passes, or the head (pass 1, pass 2 up to the tail) or the tail (from the head's beam);
 * words [kS * 2][tiles] and the pass-2 cost. chunk_tile: the tile's place in the segment's tiles. */
template <int SYMBOL_BITS, int KEEP, bool WEIGHTED, bool FAST,
	  bool GROUP_APPEND, bool SELECT_EXCHANGE>
__device__ void encode_tile(team_memory<KEEP, FAST> &memory, long tile,
			    long chunk_tile, long tiles, const float *targets,
			    const float *weights, long column_tiles,
			    bool lookahead, const segment &part,
			    uint32_t *words, float *tile_sse,
			    uint32_t *history_window, uint16_t *history_parent)
{
	constexpr uint32_t state_mask =
		(1u << (WINDOW_BITS - SYMBOL_BITS)) - 1u;
	constexpr int last = lookahead_position<SYMBOL_BITS>();
	const int lane = team<KEEP>::lane();
	const bool tail = part.role == TAIL_SEGMENT;
	if (WEIGHTED && lane < TILE_SIDE_VALUES)
		memory.weight[lane] =
			weights[(tile % column_tiles) * TILE_SIDE_VALUES + lane];
	uint32_t end_state = 0;
	for (int pass = tail ? 1 : 0; pass < PASSES; pass++) {
		const int first = pass == 0 ? PASS_ONE_FIRST_STEP : 0;
		const bool forced = pass == 1,
			   completing = forced && lookahead &&
					last < TILE_STEPS - 1,
			   head_end = forced && part.role == HEAD_SEGMENT;
		int count = 1, buffer = 0, position = 0;
		float reach = INFINITY;
		if (tail) {
			const size_t beam = (size_t)chunk_tile * part.head_keep;
			count = (int)part.beam_count[chunk_tile];
			end_state = part.beam_end_state[chunk_tile];
			reach = part.beam_reach[chunk_tile];
			position = part.tail_position;
			for (int entry = lane; entry < count;
			     entry += team<KEEP>::threads) {
				memory.window[0][entry] =
					part.beam_window[beam + entry];
				memory.cost[0][entry] =
					part.beam_cost[beam + entry];
			}
		} else if (lane == 0) {
			memory.window[0][0] = end_state;
			memory.cost[0][0] = 0.0f;
		}
		team<KEEP>::sync();
		const int stop = head_end ? part.tail_position : TILE_STEPS;
		for (; position < stop; position++) {
			const int step = (first + position) % TILE_STEPS;
			const step_search at =
				search_of<SYMBOL_BITS, WEIGHTED, FAST>(
					targets, tiles, tile, memory.weight,
					step, position, forced, end_state);
			if (completing && position == last) {
				if (lane < TILE_STEPS - 1 - last)
					memory.after[lane] =
						search_of<SYMBOL_BITS, WEIGHTED,
							  FAST>(targets, tiles,
								tile,
								memory.weight,
								last + 1 + lane,
								last + 1 + lane,
								true,
								end_state);
				team<KEEP>::sync();
				complete<SYMBOL_BITS, KEEP, WEIGHTED, FAST>(
					memory, buffer, count, at, reach);
				break;
			}
			count = beam_step<SYMBOL_BITS, KEEP, WEIGHTED, FAST,
					  GROUP_APPEND, SELECT_EXCHANGE>(
				memory, buffer, count, at, &reach,
				history_window + (size_t)(position + 1) * KEEP,
				history_parent + (size_t)(position + 1) * KEEP);
			buffer ^= 1;
		}
		if (head_end) { /* the beam at the tail's first position, for the tail's teams */
			const size_t beam = (size_t)chunk_tile * KEEP;
			for (int entry = lane; entry < count;
			     entry += team<KEEP>::threads) {
				part.beam_window[beam + entry] =
					memory.window[buffer][entry];
				part.beam_cost[beam + entry] =
					memory.cost[buffer][entry];
			}
			if (lane == 0) {
				part.beam_count[chunk_tile] = (uint32_t)count;
				part.beam_end_state[chunk_tile] = end_state;
				part.beam_reach[chunk_tile] = reach;
			}
			team<KEEP>::sync();
			return;
		}
		/* the least path back through the history (one lane); the tail's continues through the head's */
		if (lane == 0) {
			int index = 0, from = TILE_STEPS;
			float cost = memory.cost[buffer][0];
			if (completing) {
				const unsigned long long best = memory.best;
				const uint32_t tie =
					(uint32_t)(best >> CHOICE_BITS) &
					TIE_MASK;
				const step_search at =
					search_of<SYMBOL_BITS, WEIGHTED, FAST>(
						targets, tiles, tile,
						memory.weight, last, last, true,
						end_state);
				uint32_t window = memory.windows[last] =
					window_of<SYMBOL_BITS, FAST>(
						tie, memory.window[buffer], at);
				uint32_t rest = (uint32_t)best &
						((1u << CHOICE_BITS) - 1u);
				for (int step = 0; step < TILE_STEPS - 1 - last;
				     step++) {
					const int fixed = __popc(
						memory.after[step].fixed_mask);
					window = window << SYMBOL_BITS |
						 (rest &
						  ((1u
						    << (SYMBOL_BITS - fixed)) -
						   1u)) << fixed |
						 memory.after[step].fixed_value;
					rest >>= SYMBOL_BITS - fixed;
					memory.windows[last + 1 + step] =
						window;
				}
				index = (int)(tie >> RANK_SHIFT);
				from = last;
				cost = cost_of(best);
			}
			for (int at = from; at >= 1; at--) {
				const bool in_head = tail &&
						     at <= part.tail_position;
				const size_t entry =
					in_head ? ((size_t)chunk_tile *
							   (TILE_STEPS + 1) +
						   at) * part.head_keep +
							  index :
						  (size_t)at * KEEP + index;
				memory.windows[at - 1] =
					in_head ? part.head_window[entry] :
						  history_window[entry];
				index = in_head ? part.head_parent[entry] :
						  history_parent[entry];
			}
			if (pass ==
			    0) /* pass order from step 32: the window after step 63 is position 31 */
				memory.end_state =
					memory.windows[TILE_STEPS - 1 -
						       PASS_ONE_FIRST_STEP] &
					state_mask;
			else if (tile_sse)
				tile_sse[tile] = __fmul_rn(cost, SCORE_UNSCALE);
		}
		team<KEEP>::sync();
		end_state = memory.end_state;
	}
	/* stream bit x of the tile's words is bit 31 - (x mod 32) of word x / 32: step t's kS bits from bit t kS */
	constexpr int word_count = TILE_STEPS * SYMBOL_BITS / WORD_BITS;
	if (lane < word_count) {
		uint32_t word = 0;
		for (int bit = 0; bit < WORD_BITS; bit++) {
			const int at = lane * WORD_BITS + bit,
				  step = at / SYMBOL_BITS;
			const uint32_t symbol = memory.windows[step] &
						((1u << SYMBOL_BITS) - 1u);
			word |= ((symbol >>
				  (SYMBOL_BITS - 1 - at % SYMBOL_BITS)) &
				 1u)
				<< (WORD_BITS - 1 - bit);
		}
		words[(long)lane * tiles + tile] = word;
	}
	team<KEEP>::sync();
}

/* A team a slot over the segment's tiles; the history per slot (the head's: one tile a slot, so per tile). GROUP_APPEND
 * (FAST): gather_items's. sm_80's kernels: SELECT_EXCHANGE, and MIN_BLOCKS (registers bounded for that many blocks a
 * multiprocessor; 0: no bound). */
template <int SYMBOL_BITS, int KEEP, bool WEIGHTED, bool FAST,
	  bool GROUP_APPEND, bool SELECT_EXCHANGE, int MIN_BLOCKS>
__global__ void __launch_bounds__(shape<KEEP>::threads *shape<KEEP>::teams,
				  MIN_BLOCKS)
	beam_kernel(long tiles, const float *targets, const float *weights,
		    long column_tiles, bool lookahead, segment part,
		    uint32_t *words, float *tile_sse, uint32_t *history_window,
		    uint16_t *history_parent)
{
	extern __shared__ __align__(VECTOR_ALIGNMENT) unsigned char shared[];
	if constexpr (FAST) {
		for (int rank = threadIdx.x; rank < BYTE_VALUES;
		     rank += blockDim.x)
			block_rank_bytes[rank] = ranks.bytes[rank];
		__syncthreads();
	}
	const int team_index = threadIdx.x / shape<KEEP>::threads;
	team_memory<KEEP, FAST> &memory =
		reinterpret_cast<team_memory<KEEP, FAST> *>(shared)[team_index];
	const long slot = (long)blockIdx.x * shape<KEEP>::teams + team_index;
	const size_t history = (size_t)(TILE_STEPS + 1) * KEEP;
	for (long chunk_tile = slot; chunk_tile < part.count;
	     chunk_tile += (long)gridDim.x * shape<KEEP>::teams)
		encode_tile<SYMBOL_BITS, KEEP, WEIGHTED, FAST, GROUP_APPEND,
			    SELECT_EXCHANGE>(memory, part.first + chunk_tile,
					     chunk_tile, tiles, targets,
					     weights, column_tiles, lookahead,
					     part, words, tile_sse,
					     history_window + slot * history,
					     history_parent + slot * history);
}

/* Device scratch kept across calls, per card (grown, never shrunk): a card's calls run in one stream order */
struct scratch {
	void *data;
	size_t bytes;
};
enum scratch_use {
	SLOT_WINDOWS,
	SLOT_PARENTS,
	HEAD_WINDOWS,
	HEAD_PARENTS,
	BEAM_WINDOWS,
	BEAM_COSTS,
	BEAM_COUNTS,
	BEAM_END_STATES,
	BEAM_REACHES,
	SCRATCH_USES
};
static scratch scratches[MOST_DEVICES][SCRATCH_USES];

template <typename type>
static cudaError_t scratch_of(int use, size_t entries, type **pointer)
{
	int device;
	cudaError_t status = cudaGetDevice(&device);
	if (status != cudaSuccess)
		return status;
	if (device >= MOST_DEVICES)
		return cudaErrorInvalidDevice;
	scratch &held = scratches[device][use];
	const size_t bytes = entries * sizeof(type);
	if (bytes > held.bytes) {
		cudaFree(held.data);
		held.data = nullptr;
		held.bytes = 0;
		status = cudaMalloc(&held.data, bytes);
		if (status != cudaSuccess)
			return status;
		held.bytes = bytes;
	}
	*pointer = (type *)held.data;
	return cudaSuccess;
}

static bool group_append = true; /* fitq_beam_group_append's */
static bool sm80_kernels = true; /* fitq_beam_sm80_kernels's */

/* One segment's launch: the head a team a tile (its history is per tile, part.head_*); otherwise a grid the card
 * holds at once, the history per slot. The fast kernel with fitq_beam_group_append on: group appends; sm_80 with
 * fitq_beam_sm80_kernels on: its own kernels where it has them. */
template <int SYMBOL_BITS, int KEEP, bool WEIGHTED, bool FAST>
static cudaError_t
launch_keep(long tiles, const float *targets, const float *weights,
	    long column_tiles, bool lookahead, const segment &part,
	    uint32_t *words, float *tile_sse, cudaStream_t stream)
{
	auto kernel =
		beam_kernel<SYMBOL_BITS, KEEP, WEIGHTED, FAST, false, false, 0>;
	if constexpr (FAST) {
		if (group_append)
			kernel = beam_kernel<SYMBOL_BITS, KEEP, WEIGHTED, FAST,
					     true, false, 0>;
	}
	constexpr int threads = shape<KEEP>::threads * shape<KEEP>::teams;
	const size_t shared =
		sizeof(team_memory<KEEP, FAST>) * shape<KEEP>::teams;
	int device, sms, resident;
	cudaError_t status = cudaGetDevice(&device);
	if constexpr (FAST && !WEIGHTED && KEEP >= SM80_LEAST_KEEP &&
		      KEEP <= SM80_MOST_KEEP) {
		constexpr int min_blocks =
			KEEP == SM80_BOUNDED_KEEP ? SM80_BOUNDED_BLOCKS : 0;
		int major, minor;
		if (status == cudaSuccess)
			status = cudaDeviceGetAttribute(
				&major, cudaDevAttrComputeCapabilityMajor,
				device);
		if (status == cudaSuccess)
			status = cudaDeviceGetAttribute(
				&minor, cudaDevAttrComputeCapabilityMinor,
				device);
		if (status == cudaSuccess && sm80_kernels &&
		    major == SM80_MAJOR && minor == SM80_MINOR) {
			if (group_append)
				kernel = beam_kernel<SYMBOL_BITS, KEEP,
						     WEIGHTED, FAST, true, true,
						     min_blocks>;
			else
				kernel = beam_kernel<SYMBOL_BITS, KEEP,
						     WEIGHTED, FAST, false,
						     true, min_blocks>;
		}
	}
	if (status == cudaSuccess)
		status = cudaFuncSetAttribute(
			kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
			(int)shared);
	if (status == cudaSuccess)
		status = cudaDeviceGetAttribute(
			&sms, cudaDevAttrMultiProcessorCount, device);
	if (status == cudaSuccess)
		status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
			&resident, kernel, threads, shared);
	if (status != cudaSuccess)
		return status;
	const long blocks_needed =
		(part.count + shape<KEEP>::teams - 1) / shape<KEEP>::teams;
	const long blocks = part.role == HEAD_SEGMENT ||
					    blocks_needed <
						    (long)resident * sms ?
				    blocks_needed :
				    (long)resident * sms;
	uint32_t *history_window = part.head_window;
	uint16_t *history_parent = part.head_parent;
	if (part.role != HEAD_SEGMENT) {
		const size_t entries = (size_t)blocks * shape<KEEP>::teams *
				       (TILE_STEPS + 1) * KEEP;
		if ((status = scratch_of(SLOT_WINDOWS, entries,
					 &history_window)) != cudaSuccess ||
		    (status = scratch_of(SLOT_PARENTS, entries,
					 &history_parent)) != cudaSuccess)
			return status;
	}
	/* the formatter's C++03 splits the launches' >>> */
	/* clang-format off */
	kernel<<<(unsigned)blocks, threads, shared, stream>>>(
		tiles, targets, weights, column_tiles, lookahead, part, words,
		tile_sse, history_window, history_parent);
	/* clang-format on */
	return cudaGetLastError();
}

template <int SYMBOL_BITS, bool WEIGHTED, bool FAST>
static cudaError_t
launch_symbols(int keep, long tiles, const float *targets, const float *weights,
	       long column_tiles, bool lookahead, const segment &part,
	       uint32_t *words, float *tile_sse, cudaStream_t stream)
{
#define KEEP_CASE(keep_value)                                                \
	case keep_value:                                                     \
		return launch_keep<SYMBOL_BITS, keep_value, WEIGHTED, FAST>( \
			tiles, targets, weights, column_tiles, lookahead,    \
			part, words, tile_sse, stream);
	switch (keep) {
		KEEP_CASE(WIDTH_8)
		KEEP_CASE(WIDTH_16)
		KEEP_CASE(WIDTH_32)
		KEEP_CASE(WIDTH_64)
		KEEP_CASE(WIDTH_128)
		KEEP_CASE(WIDTH_256)
		KEEP_CASE(WIDTH_512)
	default:
		return cudaErrorInvalidValue;
	}
#undef KEEP_CASE
}

template <bool WEIGHTED, bool FAST>
static cudaError_t launch_segment(int symbol_bits, int keep, long tiles,
				  const float *targets, const float *weights,
				  long column_tiles, bool lookahead,
				  const segment &part, uint32_t *words,
				  float *tile_sse, cudaStream_t stream)
{
	switch (symbol_bits) {
	case T2_SYMBOL_BITS:
		return launch_symbols<T2_SYMBOL_BITS, WEIGHTED, FAST>(
			keep, tiles, targets, weights, column_tiles, lookahead,
			part, words, tile_sse, stream);
	case T2P5_SYMBOL_BITS:
		return launch_symbols<T2P5_SYMBOL_BITS, WEIGHTED, FAST>(
			keep, tiles, targets, weights, column_tiles, lookahead,
			part, words, tile_sse, stream);
	case T3_SYMBOL_BITS:
		return launch_symbols<T3_SYMBOL_BITS, WEIGHTED, FAST>(
			keep, tiles, targets, weights, column_tiles, lookahead,
			part, words, tile_sse, stream);
	default:
		return cudaErrorInvalidValue;
	}
}

static int beam_kernel_kind = FITQ_BEAM_FAST; /* fitq_beam_kernel's */

static int lookahead_position_of(int symbol_bits)
{
	return symbol_bits == T2_SYMBOL_BITS ?
		       lookahead_position<T2_SYMBOL_BITS>() :
	       symbol_bits == T2P5_SYMBOL_BITS ?
		       lookahead_position<T2P5_SYMBOL_BITS>() :
		       lookahead_position<T3_SYMBOL_BITS>();
}

} /* namespace */

extern "C" int fitq_beam_encode(int symbol_bits, int keep, int lookahead,
				int tail_keep, int tail_steps, long tiles,
				const float *targets, const float *weights,
				long column_tiles, uint32_t *words,
				float *tile_sse, cudaStream_t stream)
{
	if (tiles < 1)
		return cudaSuccess;
	const bool weighted = weights != nullptr;
	if ((symbol_bits != T2_SYMBOL_BITS && symbol_bits != T2P5_SYMBOL_BITS &&
	     symbol_bits != T3_SYMBOL_BITS) ||
	    (weighted && column_tiles < 1) || tail_steps < 0 ||
	    (tail_steps && !lookahead) ||
	    tail_steps > lookahead_position_of(symbol_bits))
		return cudaErrorInvalidValue;
	cudaError_t status = cudaSuccess;
	/* launch_segment<WEIGHTED, FAST> by [weighted][fast] */
	using segment_launch = decltype(&launch_segment<false, false>);
	static constexpr segment_launch launches[BOOL_VALUES][BOOL_VALUES] = {
		{ launch_segment<false, false>, launch_segment<false, true> },
		{ launch_segment<true, false>, launch_segment<true, true> }
	};
	const auto launch =
		launches[weighted][beam_kernel_kind == FITQ_BEAM_FAST];
	auto run = [&](int segment_keep, const segment &part) {
		return launch(symbol_bits, segment_keep, tiles, targets,
			      weights, column_tiles, lookahead, part, words,
			      tile_sse, stream);
	};
	segment part = {};
	part.count = tiles;
	if (!tail_steps || tail_keep == keep)
		return run(keep, part); /* WHOLE_TILE */
	if (tail_keep < keep) /* the tail's teams hold the head's beam */
		return cudaErrorInvalidValue;
	/* the head's beam and history per tile, a chunk of tiles at a time */
	const size_t tile_bytes =
		(size_t)(TILE_STEPS + 1) * keep *
			(sizeof(uint32_t) + sizeof(uint16_t)) +
		(size_t)keep * (sizeof(uint32_t) + sizeof(float)) +
		sizeof(uint32_t) + sizeof(uint32_t) +
		sizeof(float); /* its count, end state and reach */
	const long chunk = (long)(HEAD_SCRATCH_BYTES / tile_bytes) < tiles ?
				   (long)(HEAD_SCRATCH_BYTES / tile_bytes) :
				   tiles;
	if ((status = scratch_of(HEAD_WINDOWS,
				 (size_t)chunk * (TILE_STEPS + 1) * keep,
				 &part.head_window)) != cudaSuccess ||
	    (status = scratch_of(HEAD_PARENTS,
				 (size_t)chunk * (TILE_STEPS + 1) * keep,
				 &part.head_parent)) != cudaSuccess ||
	    (status = scratch_of(BEAM_WINDOWS, (size_t)chunk * keep,
				 &part.beam_window)) != cudaSuccess ||
	    (status = scratch_of(BEAM_COSTS, (size_t)chunk * keep,
				 &part.beam_cost)) != cudaSuccess ||
	    (status = scratch_of(BEAM_COUNTS, (size_t)chunk,
				 &part.beam_count)) != cudaSuccess ||
	    (status = scratch_of(BEAM_END_STATES, (size_t)chunk,
				 &part.beam_end_state)) != cudaSuccess ||
	    (status = scratch_of(BEAM_REACHES, (size_t)chunk,
				 &part.beam_reach)) != cudaSuccess)
		return status;
	part.tail_position = lookahead_position_of(symbol_bits) - tail_steps;
	part.head_keep = keep;
	for (long first = 0; first < tiles && status == cudaSuccess;
	     first += chunk) {
		part.first = first;
		part.count = tiles - first < chunk ? tiles - first : chunk;
		part.role = HEAD_SEGMENT;
		status = run(keep, part);
		part.role = TAIL_SEGMENT;
		if (status == cudaSuccess)
			status = run(tail_keep, part);
	}
	return status;
}

/* fitq_beam_kernel(kind): the next calls' kernel (FITQ_BEAM_FAST or FITQ_BEAM_COMMITTED) */
extern "C" int fitq_beam_kernel(int kind)
{
	if (kind != FITQ_BEAM_FAST && kind != FITQ_BEAM_COMMITTED)
		return cudaErrorInvalidValue;
	beam_kernel_kind = kind;
	return cudaSuccess;
}

/* fitq_beam_group_append(on): the fast kernel's group appends for the next calls (on, the default; 0: a unit at a
 * time and the overflow polled every round, 9260fde7's) */
extern "C" void fitq_beam_group_append(int on)
{
	group_append = on != 0;
}

/* fitq_beam_sm80_kernels(on): sm_80's own fast kernels for the next calls (on, the default; 0: other cards' kernels) */
extern "C" void fitq_beam_sm80_kernels(int on)
{
	sm80_kernels = on != 0;
}
