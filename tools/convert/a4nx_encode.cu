/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * a4nx_encode.cu: the A4NX tile search on the cards (a4nx_encode.h): exact (a4nx_encode_reference.c's windows and
 * costs), or the wide beam (a4nx_encode_reference_beam's; the default at K2.5 and K2). Integer only (the targets'
 * X, the states' E by dp4a), so every card and the CPU agree by construction. One block a tile at a time over a
 * resident grid; per state, every memory m takes the least (cost, f) over its 2^n windows w = f 2^M + m (each from
 * memory w >> n), then the least (cost, memory) and the back trace. Two exact searches, the same result:
 * - full: a thread scans a memory's windows in ascending f (K3's 256 memories split over four threads, joined in f
 *   order), the previous costs in shared memory where they fit (K3, K2.5), in the block's scratch otherwise (K2);
 * - bound (a4nx_encode_exact's): the memories sharing their predecessors form a group (K2 256 of 256, K2.5 4 of
 *   1024, K3 one of 256 with 16 windows a predecessor); per group the predecessors sorted by cost (a segmented
 *   bitonic sort of (cost - the state's least, index) keys), and each memory walks them in that order, stopping once
 *   a cost plus the memory's floor (the least E of any window into it: the product's bytes below M are the memory's)
 *   passes its best: walk_lanes lanes a memory taking consecutive windows a round (K3's), or one thread a memory
 *   (BOUND_ALONE, K2.5's and K2's). Ties go to the least f explicitly, so the cut never changes the result. A key
 *   whose cost difference does not fit is saturated: those come last and are scanned without a cut at their true
 *   costs.
 */
#include "a4nx_encode.h"

#include <climits>
#include <cstdint>
#include <type_traits>

#define STEPS 64
#define VALUES 4
#define WARP_LANES 32
#define FULL_THREADS 1024
#define BOUND_THREADS 256
#define HASH_MULTIPLIER 0x83DCD12Du
#define NIBBLES 0x0F0F0F0Fu
#define NIBBLE_BITS 4
#define NIBBLE_VALUES 16
#define TARGET_STEPS 32.0f /* a target's 1/32 code units */
#define TARGET_CLAMP 31.75f
#define TARGET_CENTRE 480 /* 15 code units in 1/32s */
#define TARGET_LOW_BITS \
	6 /* X = 64 high + low: low 0..63 and high -9..23, two signed bytes for dp4a */
#define TARGET_LOW_MASK 63
#define SQUARE_WEIGHT 32
#define CROSS_WEIGHT 2
#define BYTE_BITS 8
#define BYTE_MASK 0xFFu
#define MOST_U 30 /* a value's nibble sum */
#define NO_COST \
	0x20000000 /* above every reachable cost (|sum E| < 2^25); NO_COST + E stays in int32 */
#define NO_BEST 0x40000000 /* a memory's best before its first window */
#define SHARED_COST_BYTES (48 << 10)
#define WARP_KEYS 256 /* a group sorted by one warp, LANE_KEYS a lane */
#define LANE_KEYS (WARP_KEYS / WARP_LANES)
#define CHUNK_KEYS \
	4096 /* the bound's keys sorted at once (a chunk of groups) */
#define SCRATCH_SHARE \
	4 /* the scratch takes at most a quarter of the card's free memory */
#define MOST_DEVICES 16
#define TILE_SIDE 16
#define WORD_BITS 32
#define HELPER_THREADS 256
#define BEAM_THREADS 1024
#define BEAM_DIGIT_BITS 8 /* the beam's radix select: a key byte a pass */
#define BEAM_DIGITS (1 << BEAM_DIGIT_BITS)
#define BEAM_LANE_DIGITS (BEAM_DIGITS / WARP_LANES)
#define BEAM_ROUND_SLOTS 16 /* a thread's slots held in registers at once */
#define BEAM_PLACE_BITS 10 /* a kept list's place (BEAM_THREADS at most) */
/* a beam's history in shared memory up to this many bytes, in the block's scratch above */
#define BEAM_SHARED_HISTORY_BYTES (32 << 10)
#define BITS_X2_K2 4
#define BITS_X2_K2_5 5
#define BITS_X2_K3 6
#define K2_NEW_BITS 8 /* n = 2 bits_x2 */
#define K2_5_NEW_BITS 10
#define K3_NEW_BITS 12
#define NEW_BITS_PER_BITS_X2 2
#define WORDS_PER_BITS_X2 \
	4 /* a tile's stored words: 64 states of 2 bits_x2 bits */
#define TILE_WORDS_PER_NEW_BIT 2 /* the same: 2 n words */
#define COST_BUFFERS 2 /* a state's costs and the next one's */
#define BEAM_BUFFERS 2 /* a step's kept list and the next one's */
#define RESERVED_COUNTS \
	2 /* a count's two top values: saturated and unreachable */
#define SHORT_WALK_LANES 8 /* K2's walks are short */
#define KEY_COST_SCALE 4294967296LL /* 2^32: the cost above the index */
#define FULL_MASK 0xFFFFFFFFu
#define LOW_WORD_MASK 0xFFFFFFFFLL
#define FIRST_SHUFFLE_OFFSET (WARP_LANES / 2)
#define PAIRING_STEP 2 /* each distance half the one before */
#define FIRST_SPAN 2 /* the bitonic sort's first merges: pairs */
#define KEYS_A_PAIR 2
#define SCAN_GROWTH 2 /* each scan offset twice the one before */
#define RANGE_VALUES 2 /* block_range's least and most a warp */
#define LANE_GROUP_BITS 2 /* the fragment's lane 4 g + t */
#define LANE_IN_GROUP 3
#define FRAGMENT_PAIR 2 /* a lane's two values a row */
#define FRAGMENT_HALF 8 /* the fragment's second half: 8 inputs or outputs on */
enum a4nx_width {
	WIDTH_32 = 32,
	WIDTH_64 = 64,
	WIDTH_128 = 128,
	WIDTH_160 = 160,
	WIDTH_192 = 192,
	WIDTH_224 = 224,
	WIDTH_256 = 256,
	WIDTH_512 = 512,
	WIDTH_768 = 768,
	WIDTH_1024 = 1024
}; /* the beam's widths */

/* Everything but the entries is internal to this file */
namespace
{

template <int NEW_BITS> struct geometry {
	static constexpr int memory_bits = WORD_BITS - NEW_BITS - NEW_BITS;
	static constexpr uint32_t memories = 1u << memory_bits;
	static constexpr uint32_t choices = 1u << NEW_BITS;
	typedef typename std::conditional<NEW_BITS <= BYTE_BITS, uint8_t,
					  uint16_t>::type choice_type;
	/* full: threads a memory, memories a thread, choices a thread; the costs in shared memory where they fit */
	static constexpr int split =
		memories < FULL_THREADS ? FULL_THREADS / memories : 1;
	static constexpr uint32_t thread_memories =
		memories < FULL_THREADS ? 1 : memories / FULL_THREADS;
	static constexpr uint32_t thread_choices = choices / split;
	static constexpr bool shared_costs =
		COST_BUFFERS * memories * sizeof(int32_t) <= SHARED_COST_BYTES;
	/* bound: group g's memories g << index_bits | x and predecessors h << link_bits | g, 2^repeat_bits windows
	 * (f = h << repeat_bits | j) a pair; chunk_groups groups sorted at once */
	static constexpr int link_bits =
		memory_bits > NEW_BITS ? memory_bits - NEW_BITS : 0;
	static constexpr int repeat_bits =
		NEW_BITS > memory_bits ? NEW_BITS - memory_bits : 0;
	static constexpr int index_bits = memory_bits - link_bits;
	static constexpr uint32_t groups = 1u << link_bits,
				  group_size = 1u << index_bits;
	static constexpr uint32_t chunk_groups =
		CHUNK_KEYS / group_size < groups ? CHUNK_KEYS / group_size :
						   groups;
	static constexpr uint32_t chunk_keys = chunk_groups * group_size;
	static constexpr uint32_t saturated = (1u << (WORD_BITS - index_bits)) -
					      RESERVED_COUNTS,
				  unreachable = saturated + 1;
	/* the product bytes a memory fixes: whole ones, and K2.5's low nibble of byte 1 */
	static constexpr int known_bytes = memory_bits / BYTE_BITS;
	static constexpr bool half_byte = memory_bits % BYTE_BITS != 0;
	/* the together walk's lanes a memory: K2's walks are short (8), K2.5's and K3's longer (a warp) */
	static constexpr uint32_t walk_lanes =
		NEW_BITS == BYTE_BITS ? SHORT_WALK_LANES : WARP_LANES;
	static constexpr uint32_t known_mask =
		(1u << BYTE_BITS * known_bytes) - 1;
};

/* X of a target (x clamped to +-31.75, rounded to 1/32: 32 x is exact; NaN as 0) */
__device__ __forceinline__ int32_t target_units(float x)
{
	const float clamped =
		x != x ? 0.0f : fminf(fmaxf(x, -TARGET_CLAMP), TARGET_CLAMP);
	return __float2int_rn(TARGET_STEPS * clamped) + TARGET_CENTRE;
}

/* E of a window by its product: 32 sum u^2 - 2 sum u X, sum u X = 64 sum u high + sum u low */
__device__ __forceinline__ int32_t window_error(uint32_t product,
						int32_t low_units,
						int32_t high_units)
{
	const int32_t sums = (int32_t)((product & NIBBLES) +
				       (product >> NIBBLE_BITS & NIBBLES));
	const int32_t squares = __dp4a(sums, sums, 0);
	const int32_t cross =
		__dp4a(sums, low_units,
		       __dp4a(sums, high_units, 0) << TARGET_LOW_BITS);
	return SQUARE_WEIGHT * squares - CROSS_WEIGHT * cross;
}

/* the least E of a value of target X over nibble sums first..last */
__device__ int32_t least_value_error(int32_t units, int first, int last)
{
	int32_t least = INT32_MAX;
	for (int u = first; u <= last; u++)
		least = min(least,
			    SQUARE_WEIGHT * u * u - CROSS_WEIGHT * u * units);
	return least;
}

/* (cost, index) as one ordered key */
__device__ __forceinline__ long long order_key(int32_t cost, uint32_t index)
{
	return (long long)cost * KEY_COST_SCALE + index;
}

/* the tile's X as dp4a operands, a step a thread (threads 0..63); and, for the bound, each step's floor terms */
template <int NEW_BITS>
__device__ void load_targets(const float *tile_targets, int32_t *step_low,
			     int32_t *step_high, int32_t *free_floor,
			     int32_t *half_floor)
{
	using shape = geometry<NEW_BITS>;
	if (threadIdx.x >= STEPS)
		return;
	uint32_t low = 0, high = 0;
	int32_t free_least = 0;
	for (int value = 0; value < VALUES; value++) {
		const int32_t units = target_units(
			tile_targets[threadIdx.x * VALUES + value]);
		low |= (uint32_t)(units & TARGET_LOW_MASK) << BYTE_BITS * value;
		high |= ((uint32_t)(units >> TARGET_LOW_BITS) & BYTE_MASK)
			<< BYTE_BITS * value;
		if (free_floor &&
		    value >= shape::known_bytes + shape::half_byte)
			free_least += least_value_error(units, 0, MOST_U);
		if (free_floor && shape::half_byte &&
		    value == shape::known_bytes)
			for (int nibble = 0; nibble < NIBBLE_VALUES; nibble++)
				half_floor[threadIdx.x * NIBBLE_VALUES + nibble] =
					least_value_error(
						units, nibble,
						nibble + NIBBLE_VALUES - 1);
	}
	step_low[threadIdx.x] = (int32_t)low;
	step_high[threadIdx.x] = (int32_t)high;
	if (free_floor)
		free_floor[threadIdx.x] = free_least;
}

/* the least (cost, memory) of the last costs, then the windows back from it (the block's threads, then thread 0) */
template <int NEW_BITS, int THREADS>
__device__ void
trace_back(const int32_t *last,
	   const typename geometry<NEW_BITS>::choice_type *history,
	   long long *warp_least, long tile, uint32_t *windows,
	   int64_t *tile_cost)
{
	using shape = geometry<NEW_BITS>;
	long long least = LLONG_MAX;
	for (uint32_t memory = threadIdx.x; memory < shape::memories;
	     memory += THREADS)
		least = min(least, order_key(last[memory], memory));
	for (int lanes = FIRST_SHUFFLE_OFFSET; lanes > 0; lanes /= PAIRING_STEP)
		least = min(least, __shfl_xor_sync(FULL_MASK, least, lanes));
	if (threadIdx.x % WARP_LANES == 0)
		warp_least[threadIdx.x / WARP_LANES] = least;
	__syncthreads();
	if (threadIdx.x == 0) {
		for (int warp = 1; warp < THREADS / WARP_LANES; warp++)
			least = min(least, warp_least[warp]);
		uint32_t memory = (uint32_t)(least & LOW_WORD_MASK);
		if (tile_cost)
			tile_cost[tile] = last[memory];
		for (int step = STEPS - 1; step >= 0; step--) {
			const uint32_t window =
				(uint32_t)history[(size_t)step * shape::memories +
						  memory]
					<< shape::memory_bits |
				memory;
			windows[(size_t)tile * STEPS + step] = window;
			memory = window >> NEW_BITS;
		}
	}
	__syncthreads();
}

template <int NEW_BITS>
__global__ void __launch_bounds__(FULL_THREADS)
	full_kernel(long tiles, const float *targets, uint32_t *windows,
		    int64_t *tile_cost, void *history_scratch,
		    int32_t *cost_scratch)
{
	using shape = geometry<NEW_BITS>;
	using choice_type = typename shape::choice_type;
	constexpr uint32_t memories = shape::memories;
	__shared__ int32_t step_low[STEPS], step_high[STEPS];
	__shared__ int32_t
		shared_cost[shape::shared_costs ? COST_BUFFERS * memories : 1];
	__shared__ int32_t part_cost[shape::split > 1 ? FULL_THREADS : 1];
	__shared__ uint16_t part_choice[shape::split > 1 ? FULL_THREADS : 1];
	__shared__ long long warp_least[FULL_THREADS / WARP_LANES];
	choice_type *const history = (choice_type *)history_scratch +
				     (size_t)blockIdx.x * STEPS * memories;
	int32_t *const costs = shape::shared_costs ?
				       shared_cost :
				       cost_scratch + (size_t)blockIdx.x *
							      COST_BUFFERS *
							      memories;
	const uint32_t stride = HASH_MULTIPLIER << shape::memory_bits;
	for (long tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
		load_targets<NEW_BITS>(targets + (size_t)tile * STEPS * VALUES,
				       step_low, step_high, nullptr, nullptr);
		for (uint32_t memory = threadIdx.x; memory < memories;
		     memory += FULL_THREADS)
			costs[memory] = memory ? NO_COST : 0;
		__syncthreads();
		for (int step = 0; step < STEPS; step++) {
			const int32_t *now = costs + (step & 1) * memories;
			int32_t *next = costs + ((step + 1) & 1) * memories;
			const int32_t low = step_low[step],
				      high = step_high[step];
			const uint32_t first =
				shape::split > 1 ?
					threadIdx.x / memories *
						shape::thread_choices :
					0;
			for (uint32_t index = 0; index < shape::thread_memories;
			     index++) {
				const uint32_t memory =
					shape::split > 1 ?
						threadIdx.x % memories :
						threadIdx.x +
							index * FULL_THREADS;
				uint32_t product = memory * HASH_MULTIPLIER +
						   first * stride;
				int32_t best = INT32_MAX;
				uint32_t best_choice = first;
				for (uint32_t choice = first;
				     choice < first + shape::thread_choices;
				     choice++, product += stride) {
					const uint32_t window =
						choice << shape::memory_bits |
						memory;
					const int32_t total =
						now[window >> NEW_BITS] +
						window_error(product, low,
							     high);
					if (total < best) {
						best = total;
						best_choice = choice;
					}
				}
				if (shape::split > 1) {
					part_cost[threadIdx.x] = best;
					part_choice[threadIdx.x] =
						(uint16_t)best_choice;
				} else {
					next[memory] = best;
					history[(size_t)step * memories +
						memory] =
						(choice_type)best_choice;
				}
			}
			__syncthreads();
			if (shape::split > 1 &&
			    threadIdx.x <
				    memories) { /* the parts in f order: the least f on ties */
				int32_t best = part_cost[threadIdx.x];
				uint32_t best_choice = part_choice[threadIdx.x];
				for (int other = 1; other < shape::split;
				     other++)
					if (part_cost[other * memories +
						      threadIdx.x] < best) {
						best = part_cost[other * memories +
								 threadIdx.x];
						best_choice = part_choice
							[other * memories +
							 threadIdx.x];
					}
				next[threadIdx.x] = best;
				history[(size_t)step * memories + threadIdx.x] =
					(choice_type)best_choice;
			}
			if (shape::split > 1)
				__syncthreads();
		}
		trace_back<NEW_BITS, FULL_THREADS>(
			costs + (STEPS & 1) * memories, history, warp_least,
			tile, windows, tile_cost);
	}
}

/* a key's place in the chunk's segments (one padding word a segment against bank conflicts) */
template <int NEW_BITS>
__device__ __forceinline__ uint32_t key_place(uint32_t index)
{
	return index + (index >> geometry<NEW_BITS>::index_bits);
}

/* a group of WARP_KEYS keys ascending in one warp: WARP_KEYS / 32 a lane in registers, a bitonic network, the pairs
 * past a lane's keys by shuffles */
__device__ void sort_group_in_warp(uint32_t *segment)
{
	const uint32_t lane = threadIdx.x % WARP_LANES;
	uint32_t keys[LANE_KEYS];
#pragma unroll
	for (int index = 0; index < LANE_KEYS; index++)
		keys[index] = segment[lane * LANE_KEYS + index];
#pragma unroll
	for (uint32_t size = FIRST_SPAN; size <= WARP_KEYS; size <<= 1)
#pragma unroll
		for (uint32_t distance = size >> 1; distance > 0;
		     distance >>= 1)
#pragma unroll
			for (int index = 0; index < LANE_KEYS; index++) {
				const uint32_t place = lane * LANE_KEYS + index;
				const bool ascending = size == WARP_KEYS ||
						       !(place & size);
				if (distance >= LANE_KEYS) {
					const uint32_t other = __shfl_xor_sync(
						FULL_MASK, keys[index],
						distance / LANE_KEYS);
					const bool lower = !(place & distance);
					keys[index] =
						ascending == lower ?
							min(keys[index],
							    other) :
							max(keys[index], other);
				} else if (!(index & distance)) {
					const uint32_t
						a = keys[index],
						b = keys[index | distance];
					if ((a > b) == ascending) {
						keys[index] = b;
						keys[index | distance] = a;
					}
				}
			}
#pragma unroll
	for (int index = 0; index < LANE_KEYS; index++)
		segment[lane * LANE_KEYS + index] = keys[index];
}

/* each group's keys ascending: groups of WARP_KEYS a warp each; larger ones (K2.5) by a bitonic network over the
 * chunk, every segment's last merge ascending */
template <int NEW_BITS> __device__ void sort_groups(uint32_t *keys)
{
	using shape = geometry<NEW_BITS>;
	if constexpr (shape::group_size == WARP_KEYS) {
		for (uint32_t group = threadIdx.x / WARP_LANES;
		     group < shape::chunk_groups;
		     group += BOUND_THREADS / WARP_LANES)
			sort_group_in_warp(keys +
					   group * (shape::group_size + 1));
		__syncthreads();
	} else
		for (uint32_t size = FIRST_SPAN; size <= shape::group_size;
		     size <<= 1)
			for (uint32_t distance = size >> 1; distance > 0;
			     distance >>= 1) {
				for (uint32_t pair = threadIdx.x;
				     pair < shape::chunk_keys / KEYS_A_PAIR;
				     pair += BOUND_THREADS) {
					const uint32_t first =
						(pair & ~(distance - 1)) << 1 |
						(pair & (distance - 1));
					const uint32_t second =
						first + distance;
					const bool ascending =
						size == shape::group_size ||
						!(first & size);
					const uint32_t
						a = keys[key_place<NEW_BITS>(
							first)],
						b = keys[key_place<NEW_BITS>(
							second)];
					if ((a > b) == ascending) {
						keys[key_place<NEW_BITS>(first)] =
							b;
						keys[key_place<NEW_BITS>(
							second)] = a;
					}
				}
				__syncthreads();
			}
}

/* the floor of a memory's windows: E's bytes below M exactly (K2.5's half byte at its least), the others at theirs */
template <int NEW_BITS>
__device__ __forceinline__ int32_t memory_floor(uint32_t base, int32_t low,
						int32_t high,
						int32_t free_floor,
						const int32_t *step_half_floor)
{
	using shape = geometry<NEW_BITS>;
	const int32_t floor =
		window_error(base & shape::known_mask, low, high) + free_floor;
	return shape::half_byte ?
		       floor + step_half_floor
				       [base >> BYTE_BITS * shape::known_bytes &
					(NIBBLE_VALUES - 1)] :
		       floor;
}

/* the chunk's keys, a segment a group: (cost - least, saturated; unreachable) << index_bits | h */
template <int NEW_BITS>
__device__ void build_keys(uint32_t *keys, const int32_t *now, int32_t least,
			   uint32_t first_group)
{
	using shape = geometry<NEW_BITS>;
	for (uint32_t index = threadIdx.x; index < shape::chunk_keys;
	     index += BOUND_THREADS) {
		const uint32_t group = index % shape::chunk_groups,
			       h = index / shape::chunk_groups;
		const int32_t cost =
			now[h << shape::link_bits | (first_group + group)];
		const uint32_t difference = (uint32_t)(cost - least);
		const uint32_t relative = cost >= NO_COST ? shape::unreachable :
					  difference >= shape::saturated ?
							    shape::saturated :
							    difference;
		keys[key_place<NEW_BITS>(group * shape::group_size + h)] =
			relative << shape::index_bits | h;
	}
}

struct walk_state {
	int32_t best;
	uint32_t choice;
};

/* window j of a key's predecessor h, from group g: 1 when cut (it and every later key are past limit = best - floor -
 * least), else scored into state (ties to the least choice) */
template <int NEW_BITS>
__device__ __forceinline__ bool visit(uint32_t key, uint32_t j, int32_t limit,
				      const int32_t *now, uint32_t group,
				      uint32_t base, int32_t least, int32_t low,
				      int32_t high, walk_state &state)
{
	using shape = geometry<NEW_BITS>;
	const uint32_t relative = key >> shape::index_bits,
		       h = key & (shape::group_size - 1);
	if (relative == shape::unreachable ||
	    (relative != shape::saturated && (int32_t)relative > limit))
		return true;
	const int32_t before = relative == shape::saturated ?
				       now[h << shape::link_bits | group] :
				       least + (int32_t)relative;
	const uint32_t choice = h << shape::repeat_bits | j;
	const int32_t total =
		before + window_error(base + choice * (HASH_MULTIPLIER
						       << shape::memory_bits),
				      low, high);
	if (total < state.best ||
	    (total == state.best && choice < state.choice))
		state = { total, choice };
	return false;
}

/* one thread walks a memory's sorted predecessors */
template <int NEW_BITS>
__device__ walk_state walk_alone(const uint32_t *walk, const int32_t *now,
				 uint32_t group, uint32_t base, int32_t floor,
				 int32_t least, int32_t low, int32_t high)
{
	using shape = geometry<NEW_BITS>;
	walk_state state = { NO_BEST, 0 };
	bool cut = false;
	for (uint32_t item = 0;
	     item < shape::group_size << shape::repeat_bits && !cut; item++)
		cut = visit<NEW_BITS>(walk[item >> shape::repeat_bits],
				      item & ((1u << shape::repeat_bits) - 1),
				      state.best - floor - least, now, group,
				      base, least, low, high, state);
	return state;
}

/* walk_lanes lanes (mask) walk a memory's sorted predecessors together, consecutive windows a round, the round's
 * cut against the lanes' best so far; stop after a round with a cut; then the lanes' least (cost, choice) */
template <int NEW_BITS>
__device__ walk_state walk_together(const uint32_t *walk, const int32_t *now,
				    uint32_t group, uint32_t base,
				    int32_t floor, int32_t least, int32_t low,
				    int32_t high, uint32_t lane, unsigned mask)
{
	using shape = geometry<NEW_BITS>;
	walk_state state = { NO_BEST, 0 };
	int32_t lanes_best = NO_BEST;
	for (uint32_t item = lane;; item += shape::walk_lanes) {
		const uint32_t place = item >> shape::repeat_bits;
		const bool cut =
			place >= shape::group_size ||
			visit<NEW_BITS>(walk[place],
					item & ((1u << shape::repeat_bits) - 1),
					lanes_best - floor - least, now, group,
					base, least, low, high, state);
		lanes_best = state.best;
		for (uint32_t offset = shape::walk_lanes / PAIRING_STEP;
		     offset > 0; offset /= PAIRING_STEP)
			lanes_best =
				min(lanes_best,
				    __shfl_xor_sync(mask, lanes_best, offset));
		if (__ballot_sync(mask, cut) & mask)
			break;
	}
	long long key = order_key(state.best, state.choice);
	for (uint32_t offset = shape::walk_lanes / PAIRING_STEP; offset > 0;
	     offset /= PAIRING_STEP)
		key = min(key, __shfl_xor_sync(mask, key, offset));
	return { (int32_t)(key >> WORD_BITS), (uint32_t)(key & LOW_WORD_MASK) };
}

/* the block's least value (every thread gets it) */
__device__ int32_t block_least(int32_t value, int32_t *warp_values)
{
	for (int lanes = FIRST_SHUFFLE_OFFSET; lanes > 0; lanes /= PAIRING_STEP)
		value = min(value, __shfl_xor_sync(FULL_MASK, value, lanes));
	if (threadIdx.x % WARP_LANES == 0)
		warp_values[threadIdx.x / WARP_LANES] = value;
	__syncthreads();
	value = warp_values[0];
	for (int warp = 1; warp < BOUND_THREADS / WARP_LANES; warp++)
		value = min(value, warp_values[warp]);
	__syncthreads();
	return value;
}

template <int NEW_BITS, bool TOGETHER>
__global__ void __launch_bounds__(BOUND_THREADS)
	bound_kernel(long tiles, const float *targets, uint32_t *windows,
		     int64_t *tile_cost, void *history_scratch,
		     int32_t *cost_scratch)
{
	using shape = geometry<NEW_BITS>;
	using choice_type = typename shape::choice_type;
	constexpr uint32_t memories = shape::memories,
			   lanes = TOGETHER ? shape::walk_lanes : 1;
	__shared__ int32_t step_low[STEPS], step_high[STEPS], free_floor[STEPS];
	__shared__ int32_t
		half_floor[shape::half_byte ? STEPS * NIBBLE_VALUES : 1];
	__shared__ uint32_t keys[shape::chunk_keys + shape::chunk_groups];
	__shared__ long long warp_least[BOUND_THREADS / WARP_LANES];
	__shared__ int32_t warp_values[BOUND_THREADS / WARP_LANES];
	choice_type *const history = (choice_type *)history_scratch +
				     (size_t)blockIdx.x * STEPS * memories;
	int32_t *const costs =
		cost_scratch + (size_t)blockIdx.x * COST_BUFFERS * memories;
	const uint32_t lane = threadIdx.x % lanes;
	const unsigned mask =
		lanes == WARP_LANES ?
			FULL_MASK :
			((1u << lanes) - 1)
				<< (threadIdx.x % WARP_LANES / lanes * lanes);
	for (long tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
		load_targets<NEW_BITS>(targets + (size_t)tile * STEPS * VALUES,
				       step_low, step_high, free_floor,
				       half_floor);
		for (uint32_t memory = threadIdx.x; memory < memories;
		     memory += BOUND_THREADS)
			costs[memory] = memory ? NO_COST : 0;
		__syncthreads();
		int32_t least = 0;
		for (int step = 0; step < STEPS; step++) {
			const int32_t *now = costs + (step & 1) * memories;
			int32_t *next = costs + ((step + 1) & 1) * memories;
			const int32_t low = step_low[step],
				      high = step_high[step];
			int32_t thread_least = NO_BEST;
			for (uint32_t first_group = 0;
			     first_group < shape::groups;
			     first_group += shape::chunk_groups) {
				build_keys<NEW_BITS>(keys, now, least,
						     first_group);
				__syncthreads();
				sort_groups<NEW_BITS>(keys);
				for (uint32_t index = threadIdx.x / lanes;
				     index < shape::chunk_keys;
				     index += BOUND_THREADS / lanes) {
					const uint32_t group =
						index / shape::group_size;
					const uint32_t memory =
						(first_group + group)
							<< shape::index_bits |
						index % shape::group_size;
					const uint32_t *walk =
						keys +
						group * (shape::group_size + 1);
					const uint32_t base =
						memory * HASH_MULTIPLIER;
					const int32_t floor = memory_floor<
						NEW_BITS>(
						base, low, high,
						free_floor[step],
						half_floor +
							step * NIBBLE_VALUES);
					walk_state state;
					if (TOGETHER)
						state = walk_together<NEW_BITS>(
							walk, now,
							first_group + group,
							base, floor, least, low,
							high, lane, mask);
					else
						state = walk_alone<NEW_BITS>(
							walk, now,
							first_group + group,
							base, floor, least, low,
							high);
					if (lane == 0) {
						next[memory] = state.best;
						history[(size_t)step * memories +
							memory] =
							(choice_type)
								state.choice;
					}
					thread_least =
						min(thread_least, state.best);
				}
				__syncthreads();
			}
			least = block_least(thread_least, warp_values);
		}
		trace_back<NEW_BITS, BOUND_THREADS>(
			costs + (STEPS & 1) * memories, history, warp_least,
			tile, windows, tile_cost);
	}
}

/* the beam: a state's kept memories sharing their low link bits form a segment; segment k's slot k 2^n + f is its
 * next memory (group << n | f), taken from the segment's members only (no other kept memory reaches it). A thread's
 * slots are scored round_slots at a time (registers); each round's survivors join the next round's selection. */
template <int NEW_BITS, int WIDTH> struct beam_geometry {
	using shape = geometry<NEW_BITS>;
	static constexpr uint32_t segments =
		WIDTH < shape::groups ? WIDTH : shape::groups;
	static constexpr uint32_t slots = segments << NEW_BITS;
	static constexpr uint32_t thread_slots = slots / BEAM_THREADS;
	static constexpr uint32_t round_slots =
		thread_slots < BEAM_ROUND_SLOTS ? thread_slots :
						  BEAM_ROUND_SLOTS;
	/* whole rounds: the last one's slots past the segments score none */
	static constexpr uint32_t rounds =
		(thread_slots + round_slots - 1) / round_slots;
	static constexpr uint32_t round_width = rounds > 1 ? WIDTH : 1;
	/* a history entry: the window, and its predecessor's place in the previous kept list above it (64 bits where
	 * the two do not fit in 32: K2 wider than 256); the history in shared memory where it fits, in the block's
	 * scratch otherwise */
	static constexpr int window_bits = WORD_BITS - NEW_BITS;
	static constexpr uint32_t window_mask = (1u << window_bits) - 1;
	typedef typename std::conditional<(uint64_t)WIDTH << window_bits <=
						  1ull << WORD_BITS,
					  uint32_t, uint64_t>::type entry_type;
	static constexpr bool shared_history =
		STEPS * WIDTH * sizeof(entry_type) <= BEAM_SHARED_HISTORY_BYTES;
	typedef typename std::conditional<WIDTH <= 1 << BYTE_BITS, uint8_t,
					  uint16_t>::type member_type;
	static_assert(
		shape::repeat_bits == 0 && slots % BEAM_THREADS == 0 &&
			WIDTH <= BEAM_THREADS &&
			BEAM_THREADS <= 1 << BEAM_PLACE_BITS &&
			shape::memory_bits + BEAM_PLACE_BITS <= WORD_BITS,
		"a beam needs one window a slot, whole thread slots and a thread a kept place");
};

/* a beam block's shared memory */
template <int NEW_BITS, int WIDTH> struct beam_shared {
	using shape = geometry<NEW_BITS>;
	using beam = beam_geometry<NEW_BITS, WIDTH>;
	int32_t step_low[STEPS], step_high[STEPS];
	uint32_t kept_memory[BEAM_BUFFERS][WIDTH], kept_count[BEAM_BUFFERS];
	int32_t kept_cost[BEAM_BUFFERS][WIDTH];
	uint32_t round_memory[BEAM_BUFFERS][beam::round_width],
		round_count[BEAM_BUFFERS];
	typename beam::entry_type round_entry[BEAM_BUFFERS][beam::round_width];
	int32_t round_cost[BEAM_BUFFERS][beam::round_width];
	typename beam::member_type member[WIDTH];
	uint32_t group_first[shape::groups], segment_group[beam::segments],
		segment_first[beam::segments + 1], segment_count;
	typename beam::entry_type history[beam::shared_history ? STEPS : 1]
					 [beam::shared_history ? WIDTH : 1];
	uint32_t digits[BEAM_DIGITS], remaining;
	unsigned long long prefix;
	int32_t warp_values[RANGE_VALUES * BEAM_THREADS / WARP_LANES];
	long long warp_least[BEAM_THREADS / WARP_LANES];
};

/* the step's segments: the kept places by group (a counting sort), numbered in group order by one warp's scans */
template <int NEW_BITS, int WIDTH>
__device__ void build_segments(beam_shared<NEW_BITS, WIDTH> &s,
			       const uint32_t *now_memory, uint32_t count)
{
	using shape = geometry<NEW_BITS>;
	using member_type =
		typename beam_geometry<NEW_BITS, WIDTH>::member_type;
	constexpr uint32_t lane_groups =
		(shape::groups + WARP_LANES - 1) / WARP_LANES;
	const uint32_t lane = threadIdx.x % WARP_LANES;
	for (uint32_t group = threadIdx.x; group < shape::groups;
	     group += BEAM_THREADS)
		s.group_first[group] = 0;
	__syncthreads();
	uint32_t rank = 0, own_group = 0;
	if (threadIdx.x < count) {
		own_group = now_memory[threadIdx.x] & (shape::groups - 1);
		rank = atomicAdd(&s.group_first[own_group], 1u);
	}
	__syncthreads();
	if (threadIdx.x < WARP_LANES) {
		uint32_t members = 0, used = 0;
		for (uint32_t k = 0; k < lane_groups; k++) {
			const uint32_t group = lane * lane_groups + k;
			if (group < shape::groups) {
				members += s.group_first[group];
				used += s.group_first[group] != 0;
			}
		}
		uint32_t members_before = members, used_before = used;
		for (uint32_t offset = 1; offset < WARP_LANES;
		     offset *= SCAN_GROWTH) {
			const uint32_t lower_members = __shfl_up_sync(
				FULL_MASK, members_before, offset);
			const uint32_t lower_used =
				__shfl_up_sync(FULL_MASK, used_before, offset);
			if (lane >= offset) {
				members_before += lower_members;
				used_before += lower_used;
			}
		}
		members_before -= members;
		used_before -= used;
		for (uint32_t k = 0; k < lane_groups; k++) {
			const uint32_t group = lane * lane_groups + k;
			if (group >= shape::groups)
				break;
			const uint32_t size = s.group_first[group];
			if (size) {
				s.segment_group[used_before] = group;
				s.segment_first[used_before] = members_before;
			}
			s.group_first[group] = members_before;
			members_before += size;
			used_before += size != 0;
		}
		if (lane == WARP_LANES - 1) {
			s.segment_count = used_before;
			s.segment_first[used_before] = members_before;
		}
	}
	__syncthreads();
	if (threadIdx.x < count)
		s.member[s.group_first[own_group] + rank] =
			(member_type)threadIdx.x;
	__syncthreads();
}

/* a slot's best: the least (cost, predecessor) over its segment's members (the kept places in member[first, last)) */
template <int NEW_BITS, class MEMBER>
__device__ __forceinline__ int32_t
slot_best(uint32_t first, uint32_t last, uint32_t choice, const MEMBER *member,
	  const uint32_t *now_memory, const int32_t *now_cost, int32_t low,
	  int32_t high, uint32_t &place)
{
	int32_t best = NO_BEST;
	uint32_t best_from = 0;
	for (uint32_t at = first; at < last; at++) {
		const uint32_t index = member[at], from = now_memory[index];
		const int32_t total = now_cost[index] +
				      window_error((from << NEW_BITS | choice) *
							   HASH_MULTIPLIER,
						   low, high);
		if (total < best || (total == best && from < best_from)) {
			best = total;
			best_from = from;
			place = index;
		}
	}
	return best;
}

/* the block's least and most of two values (every thread gets them) */
__device__ void block_range(int32_t &least, int32_t &most, int32_t *warp_values)
{
	for (int lanes = FIRST_SHUFFLE_OFFSET; lanes > 0;
	     lanes /= PAIRING_STEP) {
		least = min(least, __shfl_xor_sync(FULL_MASK, least, lanes));
		most = max(most, __shfl_xor_sync(FULL_MASK, most, lanes));
	}
	constexpr int warps = BEAM_THREADS / WARP_LANES;
	if (threadIdx.x % WARP_LANES == 0) {
		warp_values[threadIdx.x / WARP_LANES] = least;
		warp_values[warps + threadIdx.x / WARP_LANES] = most;
	}
	__syncthreads();
	for (int warp = 0; warp < warps; warp++) {
		least = min(least, warp_values[warp]);
		most = max(most, warp_values[warps + warp]);
	}
	__syncthreads();
}

/* the rank-th least of the block's keys (each_key(visit) visits a thread's keys; keys are unique and below 2^key_bits),
 * a byte a pass from the top: one warp finds the byte whose count reaches the rank */
template <int NEW_BITS, int WIDTH, class EachKey>
__device__ unsigned long long select_key(beam_shared<NEW_BITS, WIDTH> &s,
					 uint32_t rank, int key_bits,
					 EachKey each_key)
{
	const uint32_t lane = threadIdx.x % WARP_LANES;
	unsigned long long prefix = 0;
	uint32_t remaining = rank;
	for (int shift = (key_bits - 1) / BEAM_DIGIT_BITS * BEAM_DIGIT_BITS;
	     shift >= 0; shift -= BEAM_DIGIT_BITS) {
		for (uint32_t digit = threadIdx.x; digit < BEAM_DIGITS;
		     digit += BEAM_THREADS)
			s.digits[digit] = 0;
		__syncthreads();
		each_key([&](unsigned long long key) {
			if (key >> shift >> BEAM_DIGIT_BITS == prefix)
				atomicAdd(&s.digits[key >> shift &
						    (BEAM_DIGITS - 1)],
					  1u);
		});
		__syncthreads();
		if (threadIdx.x < WARP_LANES) {
			uint32_t lane_total = 0;
			for (int k = 0; k < BEAM_LANE_DIGITS; k++)
				lane_total +=
					s.digits[lane * BEAM_LANE_DIGITS + k];
			uint32_t before = lane_total;
			for (uint32_t offset = 1; offset < WARP_LANES;
			     offset *= SCAN_GROWTH) {
				const uint32_t lower = __shfl_up_sync(
					FULL_MASK, before, offset);
				if (lane >= offset)
					before += lower;
			}
			before -= lane_total;
			if (before < remaining &&
			    remaining <= before + lane_total)
				for (int k = 0; k < BEAM_LANE_DIGITS; k++) {
					const uint32_t size =
						s.digits[lane * BEAM_LANE_DIGITS +
							 k];
					if (before + size >= remaining) {
						s.prefix =
							prefix << BEAM_DIGIT_BITS |
							(lane * BEAM_LANE_DIGITS +
							 k);
						s.remaining =
							remaining - before;
						break;
					}
					before += size;
				}
		}
		__syncthreads();
		prefix = s.prefix;
		remaining = s.remaining;
	}
	return prefix;
}

/* one round of a step: the thread's round_slots slots scored, the WIDTH least keys (cost - least, memory) of them and
 * of the previous round's survivors kept (into the next kept list and the history on the last round) */
template <int NEW_BITS, int WIDTH>
__device__ void
beam_round(beam_shared<NEW_BITS, WIDTH> &s, int step, uint32_t round,
	   typename beam_geometry<NEW_BITS, WIDTH>::entry_type *step_history)
{
	using shape = geometry<NEW_BITS>;
	using beam = beam_geometry<NEW_BITS, WIDTH>;
	constexpr uint32_t choices = shape::choices;
	constexpr int memory_bits = shape::memory_bits;
	const bool last = round + 1 == beam::rounds;
	const uint32_t in = round & 1, out = in ^ 1;
	const uint32_t *now_memory = s.kept_memory[step & 1];
	const int32_t *now_cost = s.kept_cost[step & 1];
	const int32_t low = s.step_low[step], high = s.step_high[step];
	const uint32_t segments = s.segment_count,
		       carried = round ? s.round_count[in] : 0;
	const uint32_t first_slot = round * beam::round_slots * BEAM_THREADS;
	if (threadIdx.x == 0 && !last)
		s.round_count[out] = 0; /* block_range's barriers come first */
	int32_t slot_cost[beam::round_slots];
	int32_t least = NO_BEST, most = INT32_MIN;
#pragma unroll
	for (uint32_t j = 0; j < beam::round_slots; j++) {
		const uint32_t slot = first_slot + threadIdx.x +
				      j * BEAM_THREADS,
			       segment = slot >> NEW_BITS;
		uint32_t place;
		slot_cost[j] = segment < segments ?
				       slot_best<NEW_BITS>(
					       s.segment_first[segment],
					       s.segment_first[segment + 1],
					       slot & (choices - 1), s.member,
					       now_memory, now_cost, low, high,
					       place) :
				       NO_BEST;
		least = min(least, slot_cost[j]);
		if (segment < segments)
			most = max(most, slot_cost[j]);
	}
	const bool listed = threadIdx.x < carried;
	const uint32_t listed_memory =
		listed ? s.round_memory[in][threadIdx.x] : 0;
	const int32_t listed_cost = listed ? s.round_cost[in][threadIdx.x] :
					     NO_BEST;
	least = min(least, listed_cost);
	most = listed ? max(most, listed_cost) : most;
	block_range(least, most, s.warp_values);
	const auto key_of = [&](int32_t cost, uint32_t memory) {
		return (unsigned long long)(uint32_t)(cost - least)
			       << memory_bits |
		       memory;
	};
	const auto each_key = [&](auto visit) {
#pragma unroll
		for (uint32_t j = 0; j < beam::round_slots; j++) {
			const uint32_t slot = first_slot + threadIdx.x +
					      j * BEAM_THREADS,
				       segment = slot >> NEW_BITS;
			if (segment < segments)
				visit(key_of(slot_cost[j],
					     s.segment_group[segment]
							     << NEW_BITS |
						     (slot & (choices - 1))));
		}
		if (listed)
			visit(key_of(listed_cost, listed_memory));
	};
	const uint32_t reachable = segments << NEW_BITS,
		       round_reachable =
			       reachable <= first_slot ?
				       0 :
				       min(reachable - first_slot,
					   beam::round_slots * BEAM_THREADS);
	const unsigned long long threshold =
		carried + round_reachable > WIDTH ?
			select_key(s, WIDTH,
				   WORD_BITS - __clz((uint32_t)(most - least)) +
					   memory_bits,
				   each_key) :
			~0ull;
	/* the survivors */
	uint32_t *out_memory = last ? s.kept_memory[(step + 1) & 1] :
				      s.round_memory[out];
	int32_t *out_cost = last ? s.kept_cost[(step + 1) & 1] :
				   s.round_cost[out];
	typename beam::entry_type *out_entry = last ? step_history :
						      s.round_entry[out];
	uint32_t *out_count = last ? &s.kept_count[(step + 1) & 1] :
				     &s.round_count[out];
	if (listed && key_of(listed_cost, listed_memory) <= threshold) {
		const uint32_t at = atomicAdd(out_count, 1u);
		out_memory[at] = listed_memory;
		out_cost[at] = listed_cost;
		out_entry[at] = s.round_entry[in][threadIdx.x];
	}
#pragma unroll
	for (uint32_t j = 0; j < beam::round_slots; j++) {
		const uint32_t slot = first_slot + threadIdx.x +
				      j * BEAM_THREADS,
			       segment = slot >> NEW_BITS,
			       choice = slot & (choices - 1);
		if (segment >= segments)
			continue;
		const uint32_t memory = s.segment_group[segment] << NEW_BITS |
					choice;
		if (key_of(slot_cost[j], memory) > threshold)
			continue;
		uint32_t place = 0;
		slot_best<NEW_BITS>(s.segment_first[segment],
				    s.segment_first[segment + 1], choice,
				    s.member, now_memory, now_cost, low, high,
				    place);
		const uint32_t at = atomicAdd(out_count, 1u);
		out_memory[at] = memory;
		out_cost[at] = slot_cost[j];
		out_entry[at] = (typename beam::entry_type)place
					<< beam::window_bits |
				(now_memory[place] << NEW_BITS | choice);
	}
	__syncthreads();
}

/* The wide beam (a4nx_encode_reference_beam's): a state keeps the WIDTH least memories by (cost, memory); each takes
 * the least (cost, window) from the kept ones. The WIDTH-th least key by a radix select a byte a pass; the history
 * (window, predecessor's place) in shared memory up to BEAM_SHARED_HISTORY_BYTES, in the block's scratch_history
 * above. The kept lists' order follows the atomics, but nothing depends on it: the result is the same on every card. */
template <int NEW_BITS, int WIDTH>
__global__ void __launch_bounds__(BEAM_THREADS) beam_kernel(
	long tiles, const float *targets, uint32_t *windows, int64_t *tile_cost,
	typename beam_geometry<NEW_BITS, WIDTH>::entry_type *scratch_history)
{
	using beam = beam_geometry<NEW_BITS, WIDTH>;
	extern __shared__ uint4 beam_words[];
	beam_shared<NEW_BITS, WIDTH> &s =
		*reinterpret_cast<beam_shared<NEW_BITS, WIDTH> *>(beam_words);
	typename beam::entry_type *history =
		beam::shared_history ?
			&s.history[0][0] :
			scratch_history + (size_t)blockIdx.x * STEPS * WIDTH;
	for (long tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
		load_targets<NEW_BITS>(targets + (size_t)tile * STEPS * VALUES,
				       s.step_low, s.step_high, nullptr,
				       nullptr);
		if (threadIdx.x == 0) {
			s.kept_memory[0][0] = 0;
			s.kept_cost[0][0] = 0;
			s.kept_count[0] = 1;
		}
		__syncthreads();
		for (int step = 0; step < STEPS; step++) {
			const uint32_t count = s.kept_count[step & 1];
			if (threadIdx.x == 0)
				s.kept_count[(step + 1) & 1] = 0;
			build_segments(s, s.kept_memory[step & 1], count);
			for (uint32_t round = 0; round < beam::rounds; round++)
				beam_round(s, step, round,
					   history + (size_t)step * WIDTH);
		}
		/* the least (cost, memory) of the last kept, then the windows back from it */
		const uint32_t count = s.kept_count[STEPS & 1];
		long long least = LLONG_MAX;
		if (threadIdx.x < count)
			least = order_key(s.kept_cost[STEPS & 1][threadIdx.x],
					  s.kept_memory[STEPS & 1][threadIdx.x]
							  << BEAM_PLACE_BITS |
						  threadIdx.x);
		for (int lanes = FIRST_SHUFFLE_OFFSET; lanes > 0;
		     lanes /= PAIRING_STEP)
			least = min(least,
				    __shfl_xor_sync(FULL_MASK, least, lanes));
		if (threadIdx.x % WARP_LANES == 0)
			s.warp_least[threadIdx.x / WARP_LANES] = least;
		__syncthreads();
		if (threadIdx.x == 0) {
			for (int warp = 1; warp < BEAM_THREADS / WARP_LANES;
			     warp++)
				least = min(least, s.warp_least[warp]);
			uint32_t place = (uint32_t)least &
					 ((1u << BEAM_PLACE_BITS) - 1);
			if (tile_cost)
				tile_cost[tile] = s.kept_cost[STEPS & 1][place];
			for (int step = STEPS - 1; step >= 0; step--) {
				const typename beam::entry_type entry =
					history[(size_t)step * WIDTH + place];
				windows[(size_t)tile * STEPS + step] =
					(uint32_t)entry & beam::window_mask;
				place = (uint32_t)(entry >> beam::window_bits);
			}
		}
		__syncthreads();
	}
}

struct device_scratch {
	void *pointer;
	size_t bytes;
};
device_scratch scratches[MOST_DEVICES];

cudaError_t scratch_of(size_t bytes, void **pointer)
{
	int device;
	cudaError_t status = cudaGetDevice(&device);
	if (status != cudaSuccess || device >= MOST_DEVICES)
		return status != cudaSuccess ? status : cudaErrorInvalidDevice;
	device_scratch &scratch = scratches[device];
	if (scratch.bytes < bytes) {
		cudaFree(scratch.pointer);
		scratch = { nullptr, 0 };
		status = cudaMalloc(&scratch.pointer, bytes);
		if (status != cudaSuccess)
			return status;
		scratch.bytes = bytes;
	}
	*pointer = scratch.pointer;
	return cudaSuccess;
}

/* a resident grid (at most tiles blocks, its scratch at most a quarter of the free memory), each block's choices
 * [64][memories] and costs [2][memories] (full: where they do not fit in shared memory) */
template <int NEW_BITS, int SEARCH>
cudaError_t launch(long tiles, const float *targets, uint32_t *windows,
		   int64_t *tile_cost, cudaStream_t stream)
{
	using shape = geometry<NEW_BITS>;
	const auto kernel =
		SEARCH == A4NX_SEARCH_FULL  ? full_kernel<NEW_BITS> :
		SEARCH == A4NX_SEARCH_BOUND ? bound_kernel<NEW_BITS, true> :
					      bound_kernel<NEW_BITS, false>;
	const int threads = SEARCH == A4NX_SEARCH_FULL ? FULL_THREADS :
							 BOUND_THREADS;
	int device, processors, resident;
	size_t free_bytes, total_bytes;
	cudaError_t status = cudaGetDevice(&device);
	if (status == cudaSuccess)
		status = cudaDeviceGetAttribute(
			&processors, cudaDevAttrMultiProcessorCount, device);
	if (status == cudaSuccess)
		status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
			&resident, kernel, threads, 0);
	if (status == cudaSuccess)
		status = cudaMemGetInfo(&free_bytes, &total_bytes);
	if (status != cudaSuccess)
		return status;
	const size_t history_bytes = (size_t)STEPS * shape::memories *
				     sizeof(typename shape::choice_type);
	const size_t cost_bytes =
		SEARCH != A4NX_SEARCH_FULL || !shape::shared_costs ?
			COST_BUFFERS * (size_t)shape::memories *
				sizeof(int32_t) :
			0;
	const long affordable = (long)(free_bytes / SCRATCH_SHARE /
				       (history_bytes + cost_bytes));
	long blocks = (long)resident * processors;
	blocks = blocks < tiles ? blocks : tiles;
	blocks = blocks < affordable ? blocks : affordable;
	if (blocks < 1)
		return cudaErrorMemoryAllocation;
	void *scratch;
	status = scratch_of(blocks * (history_bytes + cost_bytes), &scratch);
	if (status != cudaSuccess)
		return status;
	int32_t *costs = (int32_t *)((char *)scratch + blocks * history_bytes);
	/* clang-format off */
	kernel<<<(unsigned)blocks, threads, 0, stream>>>(tiles, targets, windows, tile_cost, scratch, costs);
	/* clang-format on */
	return cudaGetLastError();
}

template <int SEARCH>
int encode(int bits_x2, long tiles, const float *targets, uint32_t *windows,
	   int64_t *tile_cost, cudaStream_t stream)
{
	if (tiles <= 0)
		return tiles < 0 ? cudaErrorInvalidValue : cudaSuccess;
	switch (bits_x2) {
	case BITS_X2_K2:
		return launch<K2_NEW_BITS, SEARCH>(tiles, targets, windows,
						   tile_cost, stream);
	case BITS_X2_K2_5:
		return launch<K2_5_NEW_BITS, SEARCH>(tiles, targets, windows,
						     tile_cost, stream);
	case BITS_X2_K3:
		return launch<K3_NEW_BITS, SEARCH>(tiles, targets, windows,
						   tile_cost, stream);
	default:
		return cudaErrorInvalidValue;
	}
}

/* the beam's resident grid (its block memory in dynamic shared memory; the history in the scratch where it does not
 * fit there) */
template <int NEW_BITS, int WIDTH>
cudaError_t launch_beam(long tiles, const float *targets, uint32_t *windows,
			int64_t *tile_cost, cudaStream_t stream)
{
	using beam = beam_geometry<NEW_BITS, WIDTH>;
	const auto kernel = beam_kernel<NEW_BITS, WIDTH>;
	constexpr size_t shared_bytes = sizeof(beam_shared<NEW_BITS, WIDTH>);
	int device, processors, resident;
	cudaError_t status = cudaGetDevice(&device);
	if (status == cudaSuccess)
		status = cudaDeviceGetAttribute(
			&processors, cudaDevAttrMultiProcessorCount, device);
	if (status == cudaSuccess)
		status = cudaFuncSetAttribute(
			kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
			(int)shared_bytes);
	if (status == cudaSuccess)
		status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
			&resident, kernel, BEAM_THREADS, shared_bytes);
	if (status != cudaSuccess)
		return status;
	long blocks = (long)resident * processors;
	blocks = blocks < tiles ? blocks : tiles;
	if (blocks < 1)
		return cudaErrorInvalidConfiguration;
	void *scratch = nullptr;
	if (!beam::shared_history)
		status = scratch_of(blocks * STEPS * WIDTH *
					    sizeof(typename beam::entry_type),
				    &scratch);
	if (status != cudaSuccess)
		return status;
	/* clang-format off */
	kernel<<<(unsigned)blocks, BEAM_THREADS, shared_bytes, stream>>>(tiles, targets, windows, tile_cost,
									  (typename beam::entry_type *)scratch);
	/* clang-format on */
	return cudaGetLastError();
}

template <int NEW_BITS>
int encode_beam(int width, long tiles, const float *targets, uint32_t *windows,
		int64_t *tile_cost, cudaStream_t stream)
{
	switch (width) {
	case WIDTH_32:
		return launch_beam<NEW_BITS, WIDTH_32>(tiles, targets, windows,
						       tile_cost, stream);
	case WIDTH_64:
		return launch_beam<NEW_BITS, WIDTH_64>(tiles, targets, windows,
						       tile_cost, stream);
	case WIDTH_128:
		return launch_beam<NEW_BITS, WIDTH_128>(tiles, targets, windows,
							tile_cost, stream);
	case WIDTH_160:
		return launch_beam<NEW_BITS, WIDTH_160>(tiles, targets, windows,
							tile_cost, stream);
	case WIDTH_192:
		return launch_beam<NEW_BITS, WIDTH_192>(tiles, targets, windows,
							tile_cost, stream);
	case WIDTH_224:
		return launch_beam<NEW_BITS, WIDTH_224>(tiles, targets, windows,
							tile_cost, stream);
	case WIDTH_256:
		return launch_beam<NEW_BITS, WIDTH_256>(tiles, targets, windows,
							tile_cost, stream);
	case WIDTH_512:
		return launch_beam<NEW_BITS, WIDTH_512>(tiles, targets, windows,
							tile_cost, stream);
	case WIDTH_768:
		return launch_beam<NEW_BITS, WIDTH_768>(tiles, targets, windows,
							tile_cost, stream);
	case WIDTH_1024:
		return launch_beam<NEW_BITS, WIDTH_1024>(
			tiles, targets, windows, tile_cost, stream);
	default:
		return cudaErrorInvalidValue;
	}
}

/* a4nx_fragment_targets: a thread a target (a4nx_tile_targets' order) */
__global__ void fragment_kernel(long tiles, const float *weights, float scale,
				float *targets)
{
	const long index = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (index >= tiles * STEPS * VALUES)
		return;
	const int place = (int)(index % (STEPS * VALUES)),
		  state = place / VALUES, value = place % VALUES;
	const int lane = state >> 1, j = state & 1, g = lane >> LANE_GROUP_BITS,
		  t = lane & LANE_IN_GROUP;
	const int input = FRAGMENT_PAIR * t + (value & 1) +
			  FRAGMENT_HALF * (value >> 1),
		  output = g + FRAGMENT_HALF * j;
	targets[index] =
		weights[index / (STEPS * VALUES) * TILE_SIDE * TILE_SIDE +
			input * TILE_SIDE + output] *
		scale;
}

/* a4nx_pack: a thread a stored word (a4nx_pack_tile's bits) */
__global__ void pack_kernel(int new_bits, long tiles, const uint32_t *windows,
			    uint32_t *words)
{
	const long index = (long)blockIdx.x * blockDim.x + threadIdx.x,
		   tile_words = TILE_WORDS_PER_NEW_BIT * new_bits;
	if (index >= tiles * tile_words)
		return;
	const uint32_t *tile_windows = windows + index / tile_words * STEPS;
	const int first = (int)(index % tile_words) * WORD_BITS;
	uint32_t word = 0;
	for (int bit = 0; bit < WORD_BITS; bit++) {
		const int at = first + bit;
		word = word << 1 | (tile_windows[at / new_bits] >>
					    (new_bits - 1 - at % new_bits) &
				    1u);
	}
	words[index] = word;
}

} /* namespace */

extern "C" int a4nx_encode_search(int search, int bits_x2, long tiles,
				  const float *targets, uint32_t *windows,
				  int64_t *tile_cost, cudaStream_t stream)
{
	switch (search) {
	case A4NX_SEARCH_BOUND:
		return encode<A4NX_SEARCH_BOUND>(bits_x2, tiles, targets,
						 windows, tile_cost, stream);
	case A4NX_SEARCH_FULL:
		return encode<A4NX_SEARCH_FULL>(bits_x2, tiles, targets,
						windows, tile_cost, stream);
	case A4NX_SEARCH_BOUND_ALONE:
		return encode<A4NX_SEARCH_BOUND_ALONE>(
			bits_x2, tiles, targets, windows, tile_cost, stream);
	default:
		return cudaErrorInvalidValue;
	}
}

extern "C" int a4nx_encode_exact(int bits_x2, long tiles, const float *targets,
				 uint32_t *windows, int64_t *tile_cost,
				 cudaStream_t stream)
{
	return a4nx_encode_search(bits_x2 == BITS_X2_K3 ?
					  A4NX_SEARCH_BOUND :
					  A4NX_SEARCH_BOUND_ALONE,
				  bits_x2, tiles, targets, windows, tile_cost,
				  stream);
}

extern "C" int a4nx_beam_width(int bits_x2)
{
	return bits_x2 == BITS_X2_K2_5 ? A4NX_BEAM_WIDTH_K2_5 :
	       bits_x2 == BITS_X2_K2   ? A4NX_BEAM_WIDTH_K2 :
					 0;
}

extern "C" int a4nx_encode(int bits_x2, long tiles, const float *targets,
			   uint32_t *windows, int64_t *tile_cost,
			   cudaStream_t stream)
{
	const int width = a4nx_beam_width(bits_x2);
	return width ? a4nx_encode_beam(bits_x2, width, tiles, targets, windows,
					tile_cost, stream) :
		       a4nx_encode_exact(bits_x2, tiles, targets, windows,
					 tile_cost, stream);
}

extern "C" int a4nx_encode_beam(int bits_x2, int width, long tiles,
				const float *targets, uint32_t *windows,
				int64_t *tile_cost, cudaStream_t stream)
{
	if (tiles <= 0)
		return tiles < 0 ? cudaErrorInvalidValue : cudaSuccess;
	switch (bits_x2) {
	case BITS_X2_K2:
		return encode_beam<K2_NEW_BITS>(width, tiles, targets, windows,
						tile_cost, stream);
	case BITS_X2_K2_5:
		return encode_beam<K2_5_NEW_BITS>(width, tiles, targets,
						  windows, tile_cost, stream);
	default:
		return cudaErrorInvalidValue;
	}
}

extern "C" int a4nx_fragment_targets(long tiles, const float *weights,
				     float scale, float *targets,
				     cudaStream_t stream)
{
	const long count = tiles * STEPS * VALUES;
	if (count <= 0)
		return count < 0 ? cudaErrorInvalidValue : cudaSuccess;
	/* clang-format off */
	fragment_kernel<<<(unsigned)((count + HELPER_THREADS - 1) / HELPER_THREADS), HELPER_THREADS, 0, stream>>>(
		tiles, weights, scale, targets);
	/* clang-format on */
	return cudaGetLastError();
}

extern "C" int a4nx_pack(int bits_x2, long tiles, const uint32_t *windows,
			 uint32_t *words, cudaStream_t stream)
{
	const long count = tiles * WORDS_PER_BITS_X2 * bits_x2;
	if (bits_x2 < BITS_X2_K2 || bits_x2 > BITS_X2_K3 || count <= 0)
		return count < 0 || bits_x2 < BITS_X2_K2 ||
				       bits_x2 > BITS_X2_K3 ?
			       cudaErrorInvalidValue :
			       cudaSuccess;
	/* clang-format off */
	pack_kernel<<<(unsigned)((count + HELPER_THREADS - 1) / HELPER_THREADS), HELPER_THREADS, 0, stream>>>(
		NEW_BITS_PER_BITS_X2 * bits_x2, tiles, windows, words);
	/* clang-format on */
	return cudaGetLastError();
}
