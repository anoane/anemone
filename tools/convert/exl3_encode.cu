/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_encode.cu: exl3_encode_reference.c's tile encoder on the cards, its states bit for bit on every card, in both
 * numerics (EXL3_ENCODE_EXACT: d = v - w and fma(d, d, prev), each one fp32 rounding; EXL3_ENCODE_FP16: exllamav3's
 * hsub2/hmul2/hfma2). A block a tile at a time over the call's tiles (persistent).
 * The resident kernel (EXACT; K = 1 where a block holds 128 KB): each of a block's 256 threads owns 256 states for the
 * whole call, their fp16 values in 128 registers; a state s = c << (16 - K) | g << K | j (choice c, group g, j the out
 * edge's low K bits) reads its predecessor's cost c << (16 - 2K) | g, so a thread loads a group's 2^K predecessor costs
 * once for all of its out edges in that group, and scans an out edge's choices in order (the least cost, the lowest
 * choice on a tie). Costs in shared memory, double-buffered where a block holds both (K = 2's two take 129 KB: the
 * CMPs' 163 KB do, the PRO's 99 KB do not, so there one buffer, the new costs held until every thread has read).
 * K = 1: one buffer, rotated a bit a step so that a group's out edges land in its predecessors' slots (rotated_slot).
 * A step's choices go to global memory, K bits an out edge (a thread's word or two a step); one lane traces the path
 * back.
 * The necklace kernel (EXACT K = 1 where 128 KB do not fit a block, the PRO's 99 KB): a group's two predecessors are
 * one even-weight and one odd in the rotated frame; a thread holds whole even necklaces, their costs in registers, and
 * only the odd costs (64 KB) sit in shared memory, each rewritten in place by its own group.
 * The streamed kernel (FP16, and EXACT K = 1 by exl3_encode_k1_kernel's knob or where no resident K = 1 kernel fits a
 * block): a step's 2^(16 - K) out edges are
 * pairs of a thread (or of a group of lanes past K = 6, each lane a share of the 2^K choices, the least (cost, choice)
 * kept across them), each choice's value from the codebook's 65,536-entry fp16 table. Costs double-buffered in shared
 * memory when they fit (EXACT K >= 3, FP16 K >= 2), otherwise in the block's global scratch. A step's choices are
 * ballots, K bits an out edge; one lane traces the path back.
 * exl3_encode(bits K 1..8, codebook, numerics, tiles, targets [tiles][256], states [tiles][256], values [tiles][256] or
 * NULL, tile_cost [tiles] or NULL, stream): device pointers; 0 or the CUDA error. A card's calls run in one stream
 * order (they share its scratch).
 */
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "exl3_encode.h"
#include "exl3_encode_reference.h"

/* Everything but the entry is internal to this file (it links beside the other encoders) */
namespace
{

#define TILE_LENGTH 256
#define STATE_BITS 16
#define STATES (1 << STATE_BITS)
#define THREADS 512
#define WARP_THREADS 32
#define WARPS (THREADS / WARP_THREADS)
#define FULL_MASK 0xFFFFFFFFu
#define LEAST_BITS 1
#define MOST_BITS 8
#define COSTS_SHARED_BYTES \
	(64 << 10) /* both cost buffers in shared memory up to this */
#define MOST_DEVICES 16
#define MCG_MULTIPLIER 0xCBAC1FEDu
#define MUL1_MULTIPLIER 0x83DCD12Du
#define INST3_MULTIPLIER 89226354u
#define INST3_ADDEND 64248484u
#define CODEBOOK_KEPT 0x8FFF8FFFu
#define CODEBOOK_FLIPPED 0x3B603B60u
#define MUL1_FIRST_BITS 0x6400u
#define MUL1_STEP_BITS 0x1EEEu
#define MUL1_OFFSET_BITS 0xC931u
#define BYTE_SUM_ONES 0x01010101u
#define HALF_WORD_BITS 16
#define HALF_INFINITY_BITS 0x7C00u
#define RANK_STRIPE_BITS 10
#define RANK_LANE_BITS 5
#define RANK_LANE_MASK 31
#define RANK_STRIPE_MASK 1023
#define WORD_BITS 32
#define NO_EDGE_KEY UINT64_MAX
#define HELD_BITS \
	2 /* K = 2: one buffer, the new costs held in registers, where two do not fit */
#define ROTATED_BITS \
	1 /* K = 1: one rotated buffer, where its 128 KB fit (the CMPs), else the streamed kernel */
#define ROTATED_PERIOD \
	(STATE_BITS -  \
	 ROTATED_BITS) /* the rotated slots repeat after 15 steps */
#define ROTATION_WORDS \
	8 /* a rotation's row: the high predecessor's offset, then a group bit's each */
#define BANK_BITS 5
#define RESIDENT_THREADS 256 /* 255 registers a thread: 128 for its values */
#define RESIDENT_WARPS (RESIDENT_THREADS / WARP_THREADS)
#define RESIDENT_STATES \
	(STATES / RESIDENT_THREADS) /* a resident thread's states */
#define LOAD_CHUNK 16 /* predecessor costs a resident thread holds at once */
#define AHEAD_MOST_BITS \
	3 /* K = 2, 3: a group's costs load during the previous group's compute, on the cards below */
#define AHEAD_MAJOR 8 /* sm_80 (the CMP 170HX); the PRO measured no faster */
#define AHEAD_MINOR 0
#define QUAD 4 /* floats a 16-byte shared load or store */
#define CONTIGUOUS_LEAST_BITS \
	5 /* from K = 5 a group's predecessor costs stored together */
#define PAD_FLOATS 4 /* and the next group's this far on, off the same banks */
#define MIXED_ADD_ARCH \
	1000 /* add.rn.f32.f16 (an fp16 plus an fp32, one rounding) from sm_100 on */
#define PAIR_EDGES 2 /* a pair's out edges 2 pair and 2 pair + 1 */
#define HALVES_A_WORD 2 /* a word's two fp16 values */
#define COST_BUFFERS 2 /* a position's costs and the next one's */
#define RUN_BUFFERS 2 /* a run's loaded costs and the next run's */
#define PASSES 2 /* the tail-biting passes */
#define PASS_ONE_FIRST (TILE_LENGTH / 2) /* pass 1 runs the ring from L / 2 */
#define FIRST_SHUFFLE_OFFSET (WARP_THREADS / 2)
#define TWICE_BANK_BITS (2 * BANK_BITS)
#define SHARED_ALIGNMENT 16 /* float4 accesses */
#define CHOICE_UNROLL 4
/* #pragma unroll takes a name, never a macro */
constexpr int choice_unroll = CHOICE_UNROLL;
enum { QUAD_X, QUAD_Y, QUAD_Z, QUAD_W }; /* a float4's components */
enum exl3_bits {
	K1_BITS = 1,
	K2_BITS,
	K3_BITS,
	K4_BITS,
	K5_BITS,
	K6_BITS,
	K7_BITS,
	K8_BITS
};

template <int K> struct geometry {
	static constexpr int edges = STATES >> K, choices = 1 << K,
			     high_shift = STATE_BITS - K;
	/* lanes a pair of out edges, pairs a thread, choices a lane */
	static constexpr int group =
		PAIR_EDGES * THREADS > edges ? PAIR_EDGES * THREADS / edges : 1;
	static constexpr int pairs = edges / PAIR_EDGES * group / THREADS;
	static constexpr int lane_choices = choices / group;
	static constexpr int pair_stride = THREADS / group;
	/* ballot words a step: per pair slot, bit and warp, one word for each edge of the pair */
	static constexpr int step_words = pairs * K * WARPS * PAIR_EDGES;
};

template <int NUMERICS> struct numerics;
template <> struct numerics<EXL3_ENCODE_EXACT> {
	typedef float cost;
	__device__ static cost infinity()
	{
		return INFINITY;
	}
	__device__ static float as_float(cost value)
	{
		return value;
	}
};
template <> struct numerics<EXL3_ENCODE_FP16> {
	typedef __half cost;
	__device__ static cost infinity()
	{
		return __ushort_as_half((unsigned short)HALF_INFINITY_BITS);
	}
	__device__ static float as_float(cost value)
	{
		return __half2float(value);
	}
};

/* The two costs of a pair of out edges by one choice: (v - w)^2 + prev in the numerics' rounding */
__device__ __forceinline__ void pair_costs(float prev, __half2 values, float w,
					   bool first, float *cost0,
					   float *cost1)
{
	const float d0 = __fsub_rn(__low2float(values), w),
		    d1 = __fsub_rn(__high2float(values), w);
	*cost0 = first ? __fmul_rn(d0, d0) : __fmaf_rn(d0, d0, prev);
	*cost1 = first ? __fmul_rn(d1, d1) : __fmaf_rn(d1, d1, prev);
}
__device__ __forceinline__ void pair_costs(__half prev, __half2 values,
					   __half w, bool first, __half *cost0,
					   __half *cost1)
{
	const __half2 d = __hsub2(values, __half2half2(w));
	const __half2 e = first ? __hmul2(d, d) :
				  __hfma2(d, d, __half2half2(prev));
	*cost0 = __low2half(e);
	*cost1 = __high2half(e);
}
__device__ __forceinline__ bool less(float a, float b)
{
	return a < b;
}
__device__ __forceinline__ bool less(__half a, __half b)
{
	return __hlt(a, b);
}

/* The least (cost, choice) of a pair's group of lanes, in every lane of it */
template <int GROUP, typename cost>
__device__ __forceinline__ void group_least(cost *best, int *choice)
{
#pragma unroll
	for (int offset = 1; offset < GROUP; offset <<= 1) {
		const cost other = __shfl_xor_sync(FULL_MASK, *best, offset);
		const int other_choice =
			__shfl_xor_sync(FULL_MASK, *choice, offset);
		if (less(other, *best) ||
		    (!less(*best, other) && other_choice < *choice)) {
			*best = other;
			*choice = other_choice;
		}
	}
}

__device__ __forceinline__ uint32_t argmin_rank(uint32_t edge)
{
	const uint32_t stripe_place = edge & RANK_STRIPE_MASK;
	return (__brev(stripe_place >> RANK_LANE_BITS) >>
		(WORD_BITS - RANK_LANE_BITS))
		       << RANK_STRIPE_BITS |
	       (__brev(stripe_place & RANK_LANE_MASK) >>
		(WORD_BITS - RANK_LANE_BITS))
		       << RANK_LANE_BITS |
	       edge >> RANK_STRIPE_BITS;
}

/* A step's least-cost edge key: EXACT (cost bits, edge); FP16 (cost bits, exllamav3's rank) */
__device__ __forceinline__ unsigned long long edge_key(float cost,
						       uint32_t edge)
{
	return (unsigned long long)__float_as_uint(cost) << WORD_BITS | edge;
}
__device__ __forceinline__ unsigned long long edge_key(__half cost,
						       uint32_t edge)
{
	return (unsigned long long)__half_as_ushort(cost)
		       << (WORD_BITS + HALF_WORD_BITS) |
	       (unsigned long long)argmin_rank(edge) << WORD_BITS | edge;
}

struct block_shared {
	float target[TILE_LENGTH];
	unsigned long long least[WARPS];
	int edge;
};

/* a resident block's costs start past its block_shared, 16-byte aligned */
constexpr size_t RESIDENT_COSTS_OFFSET =
	(sizeof(block_shared) + sizeof(float4) - 1) / sizeof(float4) *
	sizeof(float4);

/* How a resident block keeps a step's costs: two buffers; one, the new costs held in registers until every thread has
 * read the old (K = 2 on the PRO); one, rotated (K = 1 on the CMPs) */
enum cost_layout { DOUBLE_BUFFERED, HELD_IN_PLACE, ROTATED_IN_PLACE };

/* ROTATED_IN_PLACE: edge x's cost after `rotation` (mod 15) steps of a pass sits at slot swizzle(rotr15(x, rotation)).
 * A group g reads its predecessors c << 14 | g and writes its out edges g << 1 | j, and rotr15(g << 1 | j, 1) =
 * j << 14 | g: out edge j lands in predecessor j's slot, so every thread updates its own slots and no step overwrites a
 * cost another thread has yet to read. The swizzle XORs the slot's bits 5-9 and 10-14 into its bank bits 0-4: edge bit
 * i reaches bank bit (i - rotation) mod 5 (15 is a multiple of 5), so a warp's 32 consecutive groups hit 32 banks at
 * every rotation. Rotation and swizzle are XOR-linear: a slot is the XOR of its bits' slots */
__host__ __device__ constexpr uint32_t rotated_slot(uint32_t edge, int rotation)
{
	const uint32_t rotated =
		(edge >> rotation | edge << (ROTATED_PERIOD - rotation)) &
		((1u << ROTATED_PERIOD) - 1);
	return rotated ^ ((rotated >> BANK_BITS ^ rotated >> TWICE_BANK_BITS) &
			  ((1u << BANK_BITS) - 1));
}

/* a set bit's position, folded at compile time inside unrolled loops */
__host__ __device__ constexpr int trailing_zeros(int value)
{
	return value & 1 ? 0 : 1 + trailing_zeros(value >> 1);
}

template <int K, int NUMERICS>
__global__ void __launch_bounds__(THREADS)
	encode_kernel(long tiles, const float *targets, const __half2 *table,
		      uint16_t *states, float *values, float *tile_cost,
		      void *cost_scratch, uint32_t *history_scratch)
{
	typedef geometry<K> shape;
	typedef typename numerics<NUMERICS>::cost cost;
	typedef typename std::conditional<NUMERICS == EXL3_ENCODE_EXACT, float,
					  __half>::type target_type;
	constexpr bool shared_costs =
		COST_BUFFERS * shape::edges * sizeof(cost) <=
		COSTS_SHARED_BYTES;
	extern __shared__ __align__(
		SHARED_ALIGNMENT) unsigned char shared_bytes[];
	block_shared &block = *reinterpret_cast<block_shared *>(shared_bytes);
	cost *costs = shared_costs ?
			      reinterpret_cast<cost *>(shared_bytes +
						       sizeof(block_shared)) :
			      reinterpret_cast<cost *>(cost_scratch) +
				      (size_t)blockIdx.x * COST_BUFFERS *
					      shape::edges;
	uint32_t *history = history_scratch + (size_t)blockIdx.x * TILE_LENGTH *
						      shape::step_words;
	const int thread = threadIdx.x, lane = thread % WARP_THREADS,
		  warp = thread / WARP_THREADS,
		  group_lane = thread % shape::group;

	/* one pass over the ring from `roll`; in_edge >= 0: the only edge into its first position. Returns the buffer
	 * holding its last costs. */
	auto pass = [&](int roll, int in_edge, bool record_all) {
		int to = 0;
		for (int step = 0; step < TILE_LENGTH; step++, to ^= 1) {
			const int position = (step + roll) % TILE_LENGTH;
			const bool first = step == 0,
				   record = record_all ||
					    position < PASS_ONE_FIRST;
			const cost *from_costs =
				costs + (to ^ 1) * shape::edges;
			cost *to_costs = costs + to * shape::edges;
			const float target = block.target[position];
			const target_type w = (target_type)target;
#pragma unroll 1
			for (int slot = 0; slot < shape::pairs; slot++) {
				const int pair = thread / shape::group +
						 slot * shape::pair_stride;
				const uint32_t out =
					PAIR_EDGES * (uint32_t)pair;
				cost best0 = numerics<NUMERICS>::infinity(),
				     best1 = best0;
				int choice0 = 0, choice1 = 0;
#pragma unroll choice_unroll
				for (int index = 0; index < shape::lane_choices;
				     index++) {
					const int choice =
						index * shape::group +
						group_lane;
					const uint32_t state =
						(uint32_t)choice
							<< shape::high_shift |
						out;
					const uint32_t pred = state >> K;
					const cost prev =
						first ? best0 :
							from_costs[pred];
					cost cost0, cost1;
					pair_costs(prev, table[state >> 1], w,
						   first, &cost0, &cost1);
					if (first && in_edge >= 0 &&
					    pred != (uint32_t)in_edge)
						cost0 = cost1 = numerics<
							NUMERICS>::infinity();
					if (index == 0 || less(cost0, best0)) {
						best0 = cost0;
						choice0 = choice;
					}
					if (index == 0 || less(cost1, best1)) {
						best1 = cost1;
						choice1 = choice;
					}
				}
				group_least<shape::group>(&best0, &choice0);
				group_least<shape::group>(&best1, &choice1);
				if (group_lane == 0) {
					to_costs[out] = best0;
					to_costs[out + 1] = best1;
				}
				if (record) {
					uint32_t *words =
						history +
						((size_t)position *
							 shape::pairs +
						 slot) * K *
							WARPS * PAIR_EDGES;
#pragma unroll
					for (int bit = 0; bit < K; bit++) {
						const uint32_t low = __ballot_sync(
							FULL_MASK,
							group_lane == 0 &&
								((choice0 >>
								  bit) &
								 1));
						const uint32_t high = __ballot_sync(
							FULL_MASK,
							group_lane == 0 &&
								((choice1 >>
								  bit) &
								 1));
						if (lane == 0) {
							words[(bit * WARPS +
							       warp) *
							      PAIR_EDGES] = low;
							words[(bit * WARPS +
							       warp) * PAIR_EDGES +
							      1] = high;
						}
					}
				}
			}
			__syncthreads();
		}
		return to ^ 1;
	};
	/* the path back from `edge` out of the pass's last position (one lane): its in edge at position 0, and with
	 * `out_states` the states */
	auto trace_back = [&](int roll, uint32_t edge, uint16_t *out_states,
			      float *out_values) {
		for (int step = TILE_LENGTH - 1; step >= 0; step--) {
			const int position = (step + roll) % TILE_LENGTH;
			const uint32_t pair = edge >> 1, half = edge & 1;
			const uint32_t slot = pair / shape::pair_stride,
				       owner = pair % shape::pair_stride *
					       shape::group;
			const uint32_t *words =
				history +
				((size_t)position * shape::pairs + slot) * K *
					WARPS * PAIR_EDGES;
			uint32_t choice = 0;
#pragma unroll
			for (int bit = 0; bit < K; bit++)
				choice |= (words[(bit * WARPS +
						  owner / WARP_THREADS) *
							 PAIR_EDGES +
						 half] >>
						   (owner % WARP_THREADS) &
					   1u)
					  << bit;
			const uint32_t state = choice << shape::high_shift |
					       edge;
			edge = state >> K;
			if (out_states) {
				out_states[position] = (uint16_t)state;
				if (out_values)
					out_values[position] = __half2float(
						reinterpret_cast<const __half *>(
							table)[state]);
			} else if (position == 0)
				break;
		}
		return edge;
	};
	for (long tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
		for (int position = thread; position < TILE_LENGTH;
		     position += THREADS)
			block.target[position] =
				targets[tile * TILE_LENGTH + position];
		__syncthreads();
		int buffer = pass(PASS_ONE_FIRST, -1, false);
		/* pass 1's end: the least key over the last costs */
		unsigned long long least = NO_EDGE_KEY;
		for (uint32_t edge = thread; edge < (uint32_t)shape::edges;
		     edge += THREADS) {
			const unsigned long long key = edge_key(
				costs[buffer * shape::edges + edge], edge);
			least = key < least ? key : least;
		}
#pragma unroll
		for (int offset = FIRST_SHUFFLE_OFFSET; offset > 0;
		     offset >>= 1) {
			const unsigned long long other =
				__shfl_xor_sync(FULL_MASK, least, offset);
			least = other < least ? other : least;
		}
		if (lane == 0)
			block.least[warp] = least;
		__syncthreads();
		if (thread == 0) {
			for (int other = 1; other < WARPS; other++)
				least = block.least[other] < least ?
						block.least[other] :
						least;
			const bool all_infinite =
				NUMERICS == EXL3_ENCODE_FP16 &&
				least >> (WORD_BITS + HALF_WORD_BITS) >=
					HALF_INFINITY_BITS;
			block.edge = (int)trace_back(
				PASS_ONE_FIRST,
				all_infinite ? 0u : (uint32_t)least, nullptr,
				nullptr);
		}
		__syncthreads();
		const int end = block.edge;
		buffer = pass(0, end, true);
		if (thread == 0) {
			trace_back(
				0, (uint32_t)end, states + tile * TILE_LENGTH,
				values ? values + tile * TILE_LENGTH : nullptr);
			if (tile_cost)
				tile_cost[tile] = numerics<NUMERICS>::as_float(
					costs[buffer * shape::edges + end]);
		}
		__syncthreads();
	}
}

/* The resident kernel's shape at K: a thread owns thread_groups groups, in each thread_edges out edges and
 * thread_choices choices (all 2^K; past RESIDENT_STATES a share, edge_threads lanes an out edge) */
template <int K> struct resident {
	static constexpr int edge_bits = STATE_BITS - K,
			     group_bits = edge_bits - K;
	static constexpr int edges = 1 << edge_bits, choices = 1 << K,
			     groups = 1 << group_bits;
	static constexpr int group_states = choices * choices;
	static constexpr int thread_groups =
		group_states >= RESIDENT_STATES ?
			1 :
			RESIDENT_STATES / group_states;
	static constexpr int group_threads =
		group_states >= RESIDENT_STATES ?
			group_states / RESIDENT_STATES :
			1;
	static constexpr int thread_choices =
		choices < RESIDENT_STATES ? choices : RESIDENT_STATES;
	static constexpr int edge_threads = choices / thread_choices;
	static constexpr int thread_edges =
		RESIDENT_STATES / thread_groups / thread_choices;
	static constexpr int group_stride = RESIDENT_THREADS / group_threads;
	static constexpr bool contiguous = K >= CONTIGUOUS_LEAST_BITS;
	static constexpr int group_floats = choices + PAD_FLOATS;
	static constexpr int buffer_floats =
		contiguous ? groups * group_floats : edges;
	static constexpr int chunk =
		thread_choices < LOAD_CHUNK ? thread_choices : LOAD_CHUNK;
	static_assert(thread_choices % chunk == 0,
		      "a group's predecessor costs load in whole chunks");
	static constexpr int owned_edges = thread_groups * thread_edges;
	static constexpr int word_edges = WORD_BITS / K;
	static constexpr int words =
		(owned_edges + word_edges - 1) / word_edges;

	/* a thread's state `index` = (its group m, out edge e, choice c): (m thread_edges + e) thread_choices + c */
	__host__ __device__ static constexpr uint32_t state(int thread,
							    int index)
	{
		return (uint32_t)(thread % group_threads % edge_threads *
					  thread_choices +
				  index % thread_choices)
			       << edge_bits |
		       (uint32_t)(thread / group_threads +
				  index / (thread_choices * thread_edges) *
					  group_stride)
			       << K |
		       (uint32_t)(thread % group_threads / edge_threads *
					  thread_edges +
				  index / thread_choices % thread_edges);
	}

	/* where a step's cost of edge e lives (contiguous: e's group, then its choice bits) */
	__host__ __device__ static constexpr uint32_t address(uint32_t edge)
	{
		return contiguous ? (edge & (groups - 1)) * group_floats +
					    (edge >> group_bits) :
				    edge;
	}
};

/* d = v - w in fp32, one rounding: the fp16 value (a half of a packed pair) plus the negated target (sm_100 on: one
 * mixed-precision add). The pair goes into the statement whole: the values stay 128 packed registers */
__device__ __forceinline__ float state_difference(uint32_t packed, bool high,
						  float negative_target)
{
	float difference;
#if __CUDA_ARCH__ >= MIXED_ADD_ARCH
	if (high)
		asm("{\n\t.reg .b16 low, high;\n\tmov.b32 {low, high}, %1;\n\t"
		    "add.rn.f32.f16 %0, high, %2;\n\t}"
		    : "=f"(difference)
		    : "r"(packed), "f"(negative_target));
	else
		asm("{\n\t.reg .b16 low, high;\n\tmov.b32 {low, high}, %1;\n\t"
		    "add.rn.f32.f16 %0, low, %2;\n\t}"
		    : "=f"(difference)
		    : "r"(packed), "f"(negative_target));
#else
	if (high)
		asm("{\n\t.reg .b16 low, high;\n\t.reg .f32 value;\n\t"
		    "mov.b32 {low, high}, %1;\n\tcvt.f32.f16 value, high;\n\t"
		    "add.rn.f32 %0, value, %2;\n\t}"
		    : "=f"(difference)
		    : "r"(packed), "f"(negative_target));
	else
		asm("{\n\t.reg .b16 low, high;\n\t.reg .f32 value;\n\t"
		    "mov.b32 {low, high}, %1;\n\tcvt.f32.f16 value, low;\n\t"
		    "add.rn.f32 %0, value, %2;\n\t}"
		    : "=f"(difference)
		    : "r"(packed), "f"(negative_target));
#endif
	return difference;
}

/* a group's predecessor costs for choices first.. first + chunk - 1 */
template <int K>
__device__ __forceinline__ void load_costs(const float *costs, int first,
					   int group, float *prev)
{
	typedef resident<K> shape;
	if (shape::contiguous) {
		const float4 *quads = reinterpret_cast<const float4 *>(
			costs +
			shape::address((uint32_t)first << shape::group_bits |
				       group));
#pragma unroll
		for (int quad = 0; quad < shape::chunk / QUAD; quad++) {
			const float4 four = quads[quad];
			prev[QUAD * quad + QUAD_X] = four.x;
			prev[QUAD * quad + QUAD_Y] = four.y;
			prev[QUAD * quad + QUAD_Z] = four.z;
			prev[QUAD * quad + QUAD_W] = four.w;
		}
	} else {
#pragma unroll
		for (int choice = 0; choice < shape::chunk; choice++)
			prev[choice] =
				costs[(first + choice) << shape::group_bits |
				      group];
	}
}

/* a thread's new costs of its out edges in a group (K = 8: the lower half's lane) */
template <int K>
__device__ __forceinline__ void store_costs(float *costs, int group,
					    int first_edge, int first_choice,
					    const float *best)
{
	typedef resident<K> shape;
	if (shape::edge_threads > 1 && first_choice)
		return;
	if (!shape::contiguous && shape::thread_edges % QUAD == 0) {
		float4 *quads = reinterpret_cast<float4 *>(
			costs + (group << K | first_edge));
#pragma unroll
		for (int quad = 0; quad < shape::thread_edges / QUAD; quad++)
			quads[quad] = make_float4(best[QUAD * quad + QUAD_X],
						  best[QUAD * quad + QUAD_Y],
						  best[QUAD * quad + QUAD_Z],
						  best[QUAD * quad + QUAD_W]);
	} else {
#pragma unroll
		for (int edge = 0; edge < shape::thread_edges; edge++)
			costs[shape::address(
				(uint32_t)(group << K | (first_edge + edge)))] =
				best[edge];
	}
}

#define ROTATION_GROUP_LOADS \
	4 /* the rotated layout's groups a run: the next run's costs loaded ahead */

template <int K, int LAYOUT, bool AHEAD>
__global__ void __launch_bounds__(RESIDENT_THREADS, 1)
	resident_kernel(long tiles, const float *targets, const __half *table,
			const uint32_t *arranged, uint16_t *states,
			float *values, float *tile_cost,
			uint32_t *history_scratch)
{
	typedef resident<K> shape;
	constexpr bool held = LAYOUT == HELD_IN_PLACE,
		       rotated = LAYOUT == ROTATED_IN_PLACE;
	constexpr int buffers = LAYOUT == DOUBLE_BUFFERED ? COST_BUFFERS : 1;
	static_assert(!rotated || (K == ROTATED_BITS &&
				   shape::thread_edges == PAIR_EDGES &&
				   shape::thread_choices == shape::choices &&
				   shape::group_stride == RESIDENT_THREADS),
		      "the rotated layout is K = 1's");
	extern __shared__ __align__(
		SHARED_ALIGNMENT) unsigned char shared_bytes[];
	block_shared &block = *reinterpret_cast<block_shared *>(shared_bytes);
	float *costs =
		reinterpret_cast<float *>(shared_bytes + RESIDENT_COSTS_OFFSET);
	/* rotated: per rotation the byte offset to the high predecessor's slot, then each group bit's */
	uint32_t *rotations =
		reinterpret_cast<uint32_t *>(costs + shape::buffer_floats);
	if constexpr (rotated)
		for (int entry = threadIdx.x;
		     entry < ROTATED_PERIOD * ROTATION_WORDS;
		     entry += RESIDENT_THREADS) {
			const int word = entry % ROTATION_WORDS;
			const uint32_t bit =
				word == 0 ? 1u << shape::group_bits :
				word <= trailing_zeros(shape::thread_groups) ?
					    (uint32_t)RESIDENT_THREADS
						    << (word - 1) :
					    0;
			rotations[entry] =
				rotated_slot(bit, entry / ROTATION_WORDS) *
				sizeof(float);
		}
	/* where an edge's cost sits at a pass's start, and after its last step (in `buffer`) */
	auto first_slot = [](uint32_t edge) {
		return rotated ? rotated_slot(edge, 0) : shape::address(edge);
	};
	auto last_slot = [](uint32_t edge, int buffer) {
		return rotated ? rotated_slot(edge,
					      TILE_LENGTH % ROTATED_PERIOD) :
				 buffer * shape::buffer_floats +
					 shape::address(edge);
	};
	uint32_t *history = history_scratch + (size_t)blockIdx.x * TILE_LENGTH *
						      shape::words *
						      RESIDENT_THREADS;
	const int thread = threadIdx.x, lane = thread % WARP_THREADS,
		  warp = thread / WARP_THREADS;
	const int within = thread % shape::group_threads,
		  first_group = thread / shape::group_threads,
		  first_edge =
			  within / shape::edge_threads * shape::thread_edges,
		  first_choice =
			  within % shape::edge_threads * shape::thread_choices;
	/* state index (group m, out edge e, choice c) = (m thread_edges + e) thread_choices + c */
	uint32_t value[RESIDENT_STATES / HALVES_A_WORD];
#pragma unroll
	for (int pair = 0; pair < RESIDENT_STATES / HALVES_A_WORD; pair++)
		value[pair] = arranged[pair * RESIDENT_THREADS + thread];

	/* rotated: a step's groups in Gray order m = order ^ order >> 1, so a group's low predecessor slot is the last
	 * group's XOR one group bit's offset; its out edge j's cost goes to predecessor j's slot. The next
	 * ROTATION_GROUP_LOADS groups' costs are loaded before this run's stores (the slots differ) */
	auto rotated_groups = [&](int rotation, float negative_target,
				  uint32_t *word) {
		constexpr int runs = shape::thread_groups /
				     ROTATION_GROUP_LOADS,
			      group_bits = trailing_zeros(shape::thread_groups);
		uint32_t offset[1 + group_bits];
#pragma unroll
		for (int index = 0; index <= group_bits; index++)
			offset[index] =
				rotations[rotation * ROTATION_WORDS + index];
		unsigned char *slots = reinterpret_cast<unsigned char *>(costs);
		uint32_t low =
			rotated_slot(threadIdx.x, rotation) * sizeof(float);
		uint32_t slot[RUN_BUFFERS][ROTATION_GROUP_LOADS][PAIR_EDGES];
		float prev[RUN_BUFFERS][ROTATION_GROUP_LOADS][PAIR_EDGES];
		auto load_run = [&](int run) {
#pragma unroll
			for (int load = 0; load < ROTATION_GROUP_LOADS;
			     load++) {
				const int order =
					run * ROTATION_GROUP_LOADS + load;
				if (order)
					low ^= offset[1 + trailing_zeros(order)];
				slot[run % RUN_BUFFERS][load][0] = low;
				slot[run % RUN_BUFFERS][load][1] = low ^
								   offset[0];
#pragma unroll
				for (int edge = 0; edge < PAIR_EDGES; edge++)
					prev[run % RUN_BUFFERS][load][edge] =
						*reinterpret_cast<float *>(
							slots +
							slot[run % RUN_BUFFERS]
							    [load][edge]);
			}
		};
		load_run(0);
#pragma unroll
		for (int run = 0; run < runs; run++) {
			if (run + 1 < runs)
				load_run(run + 1);
#pragma unroll
			for (int load = 0; load < ROTATION_GROUP_LOADS;
			     load++) {
				const int order = run * ROTATION_GROUP_LOADS +
						  load,
					  m = order ^ order >> 1;
#pragma unroll
				for (int edge = 0; edge < PAIR_EDGES; edge++) {
					const int owned = PAIR_EDGES * m + edge;
					const float low_difference =
						state_difference(
							value[owned], false,
							negative_target);
					const float high_difference =
						state_difference(
							value[owned], true,
							negative_target);
					const float low_cost = __fmaf_rn(
						low_difference, low_difference,
						prev[run % RUN_BUFFERS][load]
						    [0]);
					const float high_cost = __fmaf_rn(
						high_difference,
						high_difference,
						prev[run % RUN_BUFFERS][load]
						    [1]);
					const bool high_wins = high_cost <
							       low_cost;
					word[owned / shape::word_edges] |=
						(uint32_t)high_wins
						<< owned % shape::word_edges;
					*reinterpret_cast<float *>(
						slots + slot[run % RUN_BUFFERS]
							    [load][edge]) =
						high_wins ? high_cost :
							    low_cost;
				}
			}
		}
	};

	/* one step at `position` (`rotation` steps into the pass): every out edge's least predecessor, its cost into
	 * `to` (held: after a barrier; rotated: in place) and with `record` its choice into the history */
	auto step = [&](int position, int rotation, const float *from,
			float *to, bool record) {
		const float negative_target = -block.target[position];
		uint32_t word[shape::words];
		float pending[held ? shape::owned_edges : 1];
#pragma unroll
		for (int index = 0; index < shape::words; index++)
			word[index] = 0;
		if constexpr (rotated)
			rotated_groups(rotation, negative_target, word);
		else {
			/* ahead: the next group's costs load while this one computes (a group's costs one chunk; loads
			 * read `from`, double-buffered stores write `to`, held ones wait for the barrier) */
			constexpr bool ahead = AHEAD && shape::thread_choices ==
								shape::chunk;
			float next_prev[ahead ? shape::chunk : 1];
			if constexpr (ahead)
				load_costs<K>(from, first_choice, first_group,
					      next_prev);
#pragma unroll
			for (int m = 0; m < shape::thread_groups; m++) {
				const int group =
					first_group + m * shape::group_stride;
				float best[shape::thread_edges];
				uint32_t chosen[shape::thread_edges];
#pragma unroll
				for (int edge = 0; edge < shape::thread_edges;
				     edge++) {
					best[edge] = INFINITY;
					chosen[edge] = 0;
				}
#pragma unroll
				for (int base = 0; base < shape::thread_choices;
				     base += shape::chunk) {
					float prev[shape::chunk];
					if constexpr (ahead) {
#pragma unroll
						for (int choice = 0;
						     choice < shape::chunk;
						     choice++)
							prev[choice] =
								next_prev[choice];
						if (m + 1 <
						    shape::thread_groups)
							load_costs<K>(
								from,
								first_choice,
								group + shape::group_stride,
								next_prev);
					} else
						load_costs<K>(from,
							      first_choice +
								      base,
							      group, prev);
#pragma unroll
					for (int edge = 0;
					     edge < shape::thread_edges; edge++)
#pragma unroll
						for (int choice = 0;
						     choice < shape::chunk;
						     choice++) {
							const int index =
								(m * shape::thread_edges +
								 edge) *
									shape::thread_choices +
								base + choice;
							const float difference = state_difference(
								value[index /
								      HALVES_A_WORD],
								index % HALVES_A_WORD,
								negative_target);
							const float cost = __fmaf_rn(
								difference,
								difference,
								prev[choice]);
							if (cost < best[edge]) {
								best[edge] =
									cost;
								chosen[edge] =
									base +
									choice;
							}
						}
				}
#pragma unroll
				for (int edge = 0; edge < shape::thread_edges;
				     edge++) {
					chosen[edge] += first_choice;
					if (shape::edge_threads > 1) {
						const float other =
							__shfl_xor_sync(
								FULL_MASK,
								best[edge], 1);
						const uint32_t other_choice =
							__shfl_xor_sync(
								FULL_MASK,
								chosen[edge],
								1);
						if (other < best[edge] ||
						    (other == best[edge] &&
						     other_choice <
							     chosen[edge])) {
							best[edge] = other;
							chosen[edge] =
								other_choice;
						}
					}
					const int owned =
						m * shape::thread_edges + edge;
					word[owned / shape::word_edges] |=
						chosen[edge]
						<< (owned % shape::word_edges *
						    K);
					if (held)
						pending[owned] = best[edge];
				}
				if (!held)
					store_costs<K>(to, group, first_edge,
						       first_choice, best);
			}
		}
		if (record)
#pragma unroll
			for (int index = 0; index < shape::words; index++)
				history[((size_t)position * shape::words +
					 index) *
						RESIDENT_THREADS +
					thread] = word[index];
		if (held) {
			__syncthreads();
#pragma unroll
			for (int m = 0; m < shape::thread_groups; m++)
				store_costs<K>(
					to,
					first_group + m * shape::group_stride,
					first_edge, first_choice,
					pending + m * shape::thread_edges);
		}
		__syncthreads();
	};
	/* one pass over the ring from `roll` (its first costs in buffer 0); returns the buffer of its last costs */
	auto pass = [&](int roll, bool record_all) {
		int from = 0, rotation = 0;
		for (int step_index = 0; step_index < TILE_LENGTH;
		     step_index++) {
			const int position = (step_index + roll) % TILE_LENGTH,
				  to = from ^ (buffers - 1);
			step(position, rotation,
			     costs + from * shape::buffer_floats,
			     costs + to * shape::buffer_floats,
			     record_all || position < PASS_ONE_FIRST);
			from = to;
			rotation = rotation + 1 == ROTATED_PERIOD ?
					   0 :
					   rotation + 1;
		}
		return from;
	};
	/* the path back from `edge` out of the pass's last position (one lane): its in edge at position 0, and with
	 * `out_states` the states */
	auto trace_back = [&](int roll, uint32_t edge, uint16_t *out_states,
			      float *out_values) {
		for (int step_index = TILE_LENGTH - 1; step_index >= 0;
		     step_index--) {
			const int position = (step_index + roll) % TILE_LENGTH;
			const uint32_t group = edge >> K,
				       low = edge & (shape::choices - 1);
			const uint32_t owner =
				group % shape::group_stride *
					shape::group_threads +
				low / shape::thread_edges * shape::edge_threads;
			const uint32_t owned = group / shape::group_stride *
						       shape::thread_edges +
					       low % shape::thread_edges;
			const uint32_t word =
				history[((size_t)position * shape::words +
					 owned / shape::word_edges) *
						RESIDENT_THREADS +
					owner];
			const uint32_t choice =
				word >> (owned % shape::word_edges * K) &
				(shape::choices - 1);
			const uint32_t state = choice << shape::edge_bits |
					       edge;
			edge = state >> K;
			if (out_states) {
				out_states[position] = (uint16_t)state;
				if (out_values)
					out_values[position] =
						__half2float(table[state]);
			} else if (position == 0)
				break;
		}
		return edge;
	};
	for (long tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
		for (int position = thread; position < TILE_LENGTH;
		     position += RESIDENT_THREADS)
			block.target[position] =
				targets[tile * TILE_LENGTH + position];
		for (uint32_t edge = thread; edge < (uint32_t)shape::edges;
		     edge += RESIDENT_THREADS)
			costs[first_slot(edge)] = 0.0f;
		__syncthreads();
		int last = pass(PASS_ONE_FIRST, false);
		/* pass 1's end: the least (cost, edge) over the last costs */
		unsigned long long least = NO_EDGE_KEY;
		for (uint32_t edge = thread; edge < (uint32_t)shape::edges;
		     edge += RESIDENT_THREADS) {
			const unsigned long long key =
				edge_key(costs[last_slot(edge, last)], edge);
			least = key < least ? key : least;
		}
#pragma unroll
		for (int offset = FIRST_SHUFFLE_OFFSET; offset > 0;
		     offset >>= 1) {
			const unsigned long long other =
				__shfl_xor_sync(FULL_MASK, least, offset);
			least = other < least ? other : least;
		}
		if (lane == 0)
			block.least[warp] = least;
		__syncthreads();
		if (thread == 0) {
			for (int other = 1; other < RESIDENT_WARPS; other++)
				least = block.least[other] < least ?
						block.least[other] :
						least;
			block.edge = (int)trace_back(PASS_ONE_FIRST,
						     (uint32_t)least, nullptr,
						     nullptr);
		}
		__syncthreads();
		const uint32_t end = (uint32_t)block.edge;
		for (uint32_t edge = thread; edge < (uint32_t)shape::edges;
		     edge += RESIDENT_THREADS)
			costs[first_slot(edge)] = edge == end ? 0.0f : INFINITY;
		__syncthreads();
		last = pass(0, true);
		if (thread == 0) {
			trace_back(0, end, states + tile * TILE_LENGTH,
				   values ? values + tile * TILE_LENGTH :
					    nullptr);
			if (tile_cost)
				tile_cost[tile] = costs[last_slot(end, last)];
		}
		__syncthreads();
	}
}

/* A resident thread's values as it holds them: word [pair][thread] = its states 2 pair (low half) and 2 pair + 1 (from
 * global memory the pairs reach the registers packed) */
template <int K>
__global__ void arrange_kernel(const __half *table, uint32_t *arranged)
{
	typedef resident<K> shape;
	const int thread = threadIdx.x, pair = blockIdx.x;
	arranged[pair * RESIDENT_THREADS + thread] =
		(uint32_t)__half_as_ushort(
			table[shape::state(thread, HALVES_A_WORD * pair)]) |
		(uint32_t)__half_as_ushort(
			table[shape::state(thread, HALVES_A_WORD * pair + 1)])
			<< HALF_WORD_BITS;
}

#define NECKLACE_BITS 15
#define NECKLACE_MASK ((1u << NECKLACE_BITS) - 1)
#define NECKLACE_GROUPS (1 << (NECKLACE_BITS - 1))
#define NECKLACE_GROUP_MASK (NECKLACE_GROUPS - 1)
#define NECKLACE_SLOTS \
	3 /* necklaces a thread: 12 warps, 3 a scheduler, 168 registers (135 values and costs) */
#define NECKLACE_LANES 32
#define NECKLACE_ACTIVE                          \
	((NECKLACE_COUNT + NECKLACE_SLOTS - 1) / \
	 NECKLACE_SLOTS) /* threads holding necklaces */
#define NECKLACE_WARPS ((NECKLACE_ACTIVE + NECKLACE_LANES - 1) / NECKLACE_LANES)
#define NECKLACE_THREADS (NECKLACE_WARPS * NECKLACE_LANES)
#define NECKLACE_COUNT 1096 /* even 15-bit necklaces */
#define NECKLACE_THREAD_BITS \
	9 /* threadIdx.x >> 9 is 0 in a block (NECKLACE_THREADS <= 512), but not to the compiler */
#define FOLD_BITS 5
#define FOLD_VALUES (1 << FOLD_BITS)
#define TWICE_FOLD_BITS (2 * FOLD_BITS)
#define PERIOD_SHIFT 16
#define INVERSE_THREAD_SHIFT 6
#define INVERSE_SLOT_SHIFT 4
#define INVERSE_SLOT_MASK 3
#define INVERSE_COPY_MASK 15

static inline uint32_t necklace_rotl(uint32_t x, int s)
{
	s %= NECKLACE_BITS;
	return (x << s | x >> (NECKLACE_BITS - s)) & NECKLACE_MASK;
}

static inline uint32_t necklace_fold(uint32_t x)
{
	return (x ^ x >> FOLD_BITS ^ x >> TWICE_FOLD_BITS) & (FOLD_VALUES - 1);
}

static inline int necklace_weight(uint32_t x)
{
	int weight = 0;
	for (; x; x &= x - 1)
		weight++;
	return weight;
}

/* The necklace layout (necklace_kernel's): the even-weight 15-bit positions' 1,096 rotation necklaces (1,091 of 15, 3
 * of 5, 1 of 3, 1 of 1), NECKLACE_SLOTS a thread. necklace_layout(slots, inverse): slots [thread][slot] =
 * representative P | period << 16, the representatives rotated so that each warp slot holds every even fold5 value
 * twice (its odd slots' banks: at most two lanes a bank); an empty slot (period 0) repeats its thread's first
 * representative (it reads only odd costs its own thread has rewritten, and stores nothing); inverse [group] = thread
 * << 6 | slot << 4 | k, the copy that stores. 0, or -1 if the layout does not close */
static int necklace_layout(uint32_t slots[NECKLACE_THREADS][NECKLACE_SLOTS],
			   uint16_t inverse[NECKLACE_GROUPS])
{
	static uint32_t representative[NECKLACE_COUNT];
	static int period[NECKLACE_COUNT], used[NECKLACE_COUNT];
	int count = 0;
	for (uint32_t p = 0; p <= NECKLACE_MASK; p++) {
		if (necklace_weight(p) & 1)
			continue;
		int least = 1, size = NECKLACE_BITS;
		for (int s = 1; s < NECKLACE_BITS; s++) {
			const uint32_t rotated = necklace_rotl(p, s);
			least &= rotated >= p;
			if (rotated == p && s < size)
				size = s;
		}
		if (!least)
			continue;
		if (count == NECKLACE_COUNT)
			return -1;
		representative[count] = p;
		period[count++] = size;
	}
	if (count != NECKLACE_COUNT)
		return -1;
	memset(used, 0, sizeof used);
	memset(slots, 0, sizeof(uint32_t) * NECKLACE_THREADS * NECKLACE_SLOTS);
	/* each warp slot: per fold value, the lanes holding it; a necklace's rotation picks its fold within its class
	 * */
	for (int warp = 0; warp < NECKLACE_WARPS; warp++)
		for (int slot = 0; slot < NECKLACE_SLOTS; slot++) {
			int holders[FOLD_VALUES] = { 0 };
			const int lanes =
				warp * NECKLACE_LANES + NECKLACE_LANES <=
						NECKLACE_ACTIVE ?
					NECKLACE_LANES :
					NECKLACE_ACTIVE - warp * NECKLACE_LANES;
			for (int lane = 0; lane < lanes; lane++) {
				/* the necklace and rotation whose fold value has the fewest holders, the first such */
				int best = -1, best_rotation = 0,
				    best_holders = NECKLACE_LANES + 1;
				for (int index = 0;
				     index < NECKLACE_COUNT && best_holders;
				     index++) {
					if (used[index])
						continue;
					for (int rotation = 0;
					     rotation < period[index] &&
					     rotation < FOLD_BITS;
					     rotation++) {
						const uint32_t f = necklace_fold(
							necklace_rotl(
								representative
									[index],
								rotation));
						if (holders[f] < best_holders) {
							best = index;
							best_rotation =
								rotation;
							best_holders =
								holders[f];
						}
					}
				}
				if (best < 0)
					break; /* the last thread's last slots stay empty */
				used[best] = 1;
				const uint32_t p = necklace_rotl(
					representative[best], best_rotation);
				holders[necklace_fold(p)]++;
				slots[warp * NECKLACE_LANES + lane][slot] =
					p | (uint32_t)period[best]
						    << PERIOD_SHIFT;
			}
		}
	for (int index = 0; index < NECKLACE_COUNT; index++)
		if (!used[index])
			return -1;
	/* an empty slot reads its thread's first necklace's odd costs after that slot rewrote them, and stores nothing
	 * */
	for (int thread = 0; thread < NECKLACE_THREADS; thread++)
		for (int slot = 1; slot < NECKLACE_SLOTS; slot++)
			if (!(slots[thread][slot] >> PERIOD_SHIFT))
				slots[thread][slot] = slots[thread][0] &
						      NECKLACE_MASK;
	static int seen[NECKLACE_GROUPS];
	memset(seen, 0, sizeof seen);
	for (int thread = 0; thread < NECKLACE_THREADS; thread++)
		for (int slot = 0; slot < NECKLACE_SLOTS; slot++) {
			const uint32_t p = slots[thread][slot] & NECKLACE_MASK;
			const int size =
				(int)(slots[thread][slot] >> PERIOD_SHIFT);
			for (int k = 0; k < size; k++) {
				const uint32_t group = necklace_rotl(p, k) &
						       NECKLACE_GROUP_MASK;
				if (seen[group]++)
					return -1;
				inverse[group] =
					(uint16_t)(thread << INVERSE_THREAD_SHIFT |
						   slot << INVERSE_SLOT_SHIFT |
						   k);
			}
		}
	for (int group = 0; group < NECKLACE_GROUPS; group++)
		if (seen[group] != 1)
			return -1;
	return 0;
}

/* The necklace kernel (EXACT K = 1 where the rotated 128 KB do not fit a block: the PRO's 99 KB), necklace_layout's
 * layout: in the rotated frame (ROTATED_IN_PLACE) a group's predecessors differ in bit 14, one even-weight and one odd;
 * the even positions' necklaces partition the groups, so a thread holding NECKLACE_SLOTS whole necklaces keeps their
 * even costs in registers (copy k's new even cost is copy k + 1's next input) and only the odd costs sit in shared
 * memory, 64 KB, each read and rewritten in place by its own group. Copies run from k = 14 down, so copy k + 1's held
 * cost is read before copy k overwrites it, and a short necklace's repeated copies (k >= period) read their odd cost
 * before the storing copy rewrites it. The tie rule as the reference's: costs are >= +0, so their bits order as
 * integers, and the odd predecessor wins when its bits are below the held one's plus c (the held predecessor's choice
 * bit: on a tie the lower choice). A step's word a necklace: copy k's two bits (chosen odd for out edge j = c, then
 * j = 1 - c); the trace back finds a group's copy in the inverse table (32 KB of shared memory) */
#define NECKLACE_COPIES \
	ROTATED_PERIOD /* a necklace's copies a thread, k = 0..14 */
#define ODD_SLOTS (1 << (STATE_BITS - 2)) /* the odd-weight 15-bit positions */
#define ODD_SLOT_HIGH_MASK \
	0x3FF0u /* an odd position's slot: bits 4-13 kept, bits 0-3 its fold5's */
#define HIGH_PREDECESSOR (1u << (STATE_BITS - 2))
#define DOUBLED_15 0x8001u /* x | x << 15 */
#define DOUBLED_5 0x21u /* f | f << 5 */

struct necklace_shared {
	float odd[ODD_SLOTS];
	uint16_t inverse[NECKLACE_GROUPS];
	float end_cost;
};
constexpr size_t NECKLACE_SHARED =
	RESIDENT_COSTS_OFFSET + sizeof(necklace_shared);
static_assert(NECKLACE_THREADS <= 1 << NECKLACE_THREAD_BITS,
	      "a necklace thread's target offset is 0");
static_assert(NECKLACE_THREADS >= TILE_LENGTH,
	      "a necklace block loads a tile's targets a thread each");

__device__ __forceinline__ uint32_t fold5(uint32_t x)
{
	return (x ^ x >> BANK_BITS ^ x >> TWICE_BANK_BITS) &
	       ((1u << BANK_BITS) - 1);
}

/* an odd position's slot (bank: fold5's bits 0-3 and bit 4, at most two lanes of a warp's necklace slot a bank) */
__device__ __forceinline__ uint32_t odd_slot(uint32_t position)
{
	return (position & ODD_SLOT_HIGH_MASK) |
	       (fold5(position) & ~ODD_SLOT_HIGH_MASK);
}

__device__ __forceinline__ uint32_t rotate_left_15(uint32_t x, int s)
{
	return (x * DOUBLED_15) >> (ROTATED_PERIOD - s) & NECKLACE_MASK;
}

__global__ void __launch_bounds__(NECKLACE_THREADS, 1)
	necklace_kernel(long tiles, const float *targets, const __half *table,
			const uint32_t *arranged, const uint32_t *layout,
			const uint16_t *inverse, uint16_t *states,
			float *values, float *tile_cost,
			uint32_t *history_scratch)
{
	extern __shared__ __align__(
		SHARED_ALIGNMENT) unsigned char shared_bytes[];
	block_shared &block = *reinterpret_cast<block_shared *>(shared_bytes);
	necklace_shared &held_shared = *reinterpret_cast<necklace_shared *>(
		shared_bytes + RESIDENT_COSTS_OFFSET);
	float *odd = held_shared.odd;
	uint32_t *history = history_scratch + (size_t)blockIdx.x * TILE_LENGTH *
						      NECKLACE_SLOTS *
						      NECKLACE_THREADS;
	const int thread = threadIdx.x, lane = thread % WARP_THREADS,
		  warp = thread / WARP_THREADS;
	const bool active = thread < NECKLACE_ACTIVE;
	/* strided loops by rounds (no trip-count division by the 384 threads) */
#pragma unroll 1
	for (int round = 0; round < NECKLACE_GROUPS / NECKLACE_THREADS + 1;
	     round++) {
		const int group = round * NECKLACE_THREADS + thread;
		if (group < NECKLACE_GROUPS)
			held_shared.inverse[group] = inverse[group];
	}
	uint32_t necklace[NECKLACE_SLOTS];
	uint32_t value[NECKLACE_SLOTS][NECKLACE_COPIES][PAIR_EDGES];
	float held[NECKLACE_SLOTS][NECKLACE_COPIES];
#pragma unroll
	for (int slot = 0; slot < NECKLACE_SLOTS; slot++) {
		necklace[slot] = layout[slot * NECKLACE_THREADS + thread];
#pragma unroll
		for (int k = 0; k < NECKLACE_COPIES; k++)
#pragma unroll
			for (int out = 0; out < PAIR_EDGES; out++)
				value[slot][k][out] =
					arranged[((slot * NECKLACE_COPIES + k) *
							  PAIR_EDGES +
						  out) * NECKLACE_THREADS +
						 thread];
	}
	/* a pass's start: every even cost 0 (pass 1), or 0 at `end` and infinity elsewhere (pass 2), the odd ones too
	 * */
	auto start = [&](int end) {
#pragma unroll
		for (int slot = 0; slot < NECKLACE_SLOTS; slot++)
#pragma unroll
			for (int k = 0; k < NECKLACE_COPIES; k++)
				held[slot][k] =
					end < 0 || rotate_left_15(
							   necklace[slot] &
								   NECKLACE_MASK,
							   k) == (uint32_t)end ?
						0.0f :
						INFINITY;
#pragma unroll 1
		for (int round = 0;
		     round < (1 << ROTATED_PERIOD) / NECKLACE_THREADS + 1;
		     round++) {
			const uint32_t edge = round * NECKLACE_THREADS + thread;
			if (edge < (1u << ROTATED_PERIOD) && __popc(edge) & 1)
				odd[odd_slot(edge)] =
					end < 0 || edge == (uint32_t)end ?
						0.0f :
						INFINITY;
		}
		__syncthreads();
	};
	auto step = [&](int position, int rotation) {
		/* read at a thread's own address (+ 0): a target the compiler sees as uniform sits in a uniform
		 * register, which FHADD cannot read, and costs a MOV before each of the step's 180 */
		const float negative_target =
			-block.target[position +
				      (threadIdx.x >> NECKLACE_THREAD_BITS)];
		const uint32_t step_slot =
			odd_slot(HIGH_PREDECESSOR >> rotation);
		if (active) {
#pragma unroll
			for (int slot = 0; slot < NECKLACE_SLOTS; slot++) {
				const uint32_t representative = necklace[slot] &
								NECKLACE_MASK,
					       period = necklace[slot] >>
							PERIOD_SHIFT;
				const uint32_t doubled =
					representative * DOUBLED_15;
				const uint32_t rotated = doubled >> rotation &
							 NECKLACE_MASK;
				const uint32_t rotated_doubled =
					rotated * DOUBLED_15;
				/* opaque to range analysis, so a slot is one bit select of the two shifted words */
				uint32_t fold_doubled =
					fold5(rotated) * DOUBLED_5;
				asm("mov.b32 %0, %0;" : "+r"(fold_doubled));
				const float first_held = held[slot][0];
				uint32_t word = 0;
#pragma unroll
				for (int k = NECKLACE_COPIES - 1; k >= 0; k--) {
					const uint32_t odd_index =
						(((rotated_doubled >>
						   (ROTATED_PERIOD - k)) &
						  ODD_SLOT_HIGH_MASK) |
						 ((fold_doubled >>
						   (BANK_BITS - k % BANK_BITS)) &
						  ~ODD_SLOT_HIGH_MASK)) ^
						step_slot;
					const uint32_t c =
						doubled >> (ROTATED_PERIOD - 1 -
							    k) &
						1;
					const float from_odd = odd[odd_index];
					const float from_held =
						k ? held[slot][k] : first_held;
					float best[PAIR_EDGES];
#pragma unroll
					for (int out = 0; out < PAIR_EDGES;
					     out++) {
						const float held_difference =
							state_difference(
								value[slot][k]
								     [out],
								false,
								negative_target);
						const float odd_difference =
							state_difference(
								value[slot][k]
								     [out],
								true,
								negative_target);
						const float held_cost =
							__fmaf_rn(
								held_difference,
								held_difference,
								from_held);
						const float odd_cost =
							__fmaf_rn(
								odd_difference,
								odd_difference,
								from_odd);
						/* negative where the odd predecessor wins: its sign shifts in */
						const int odd_margin =
							(int)__float_as_uint(
								odd_cost) -
							(int)__float_as_uint(
								held_cost) -
							(int)c;
						best[out] = fminf(held_cost,
								  odd_cost);
						word = __funnelshift_l(
							(uint32_t)odd_margin,
							word, 1);
					}
					held[slot][(k + 1) % NECKLACE_COPIES] =
						best[0];
					if ((uint32_t)k < period)
						odd[odd_index] = best[1];
				}
				history[((size_t)position * NECKLACE_SLOTS +
					 slot) * NECKLACE_THREADS +
					thread] = word;
			}
		}
		__syncthreads();
	};
	/* the path back from `edge` out of the pass's last position (one lane): its in edge at position 0, and with
	 * `out_states` the states */
	auto trace_back = [&](int roll, uint32_t edge, uint16_t *out_states,
			      float *out_values) {
		for (int step_index = TILE_LENGTH - 1; step_index >= 0;
		     step_index--) {
			const int position = (step_index + roll) % TILE_LENGTH;
			const uint32_t group = edge >> 1, j = edge & 1,
				       c = __popc(group) & 1;
			const uint32_t place = held_shared.inverse[group];
			const uint32_t word =
				history[((size_t)position * NECKLACE_SLOTS +
					 (place >> INVERSE_SLOT_SHIFT &
					  INVERSE_SLOT_MASK)) *
						NECKLACE_THREADS +
					(place >> INVERSE_THREAD_SHIFT)];
			const uint32_t odd_wins =
				word >> (PAIR_EDGES *
						 (place & INVERSE_COPY_MASK) +
					 (j == c)) &
				1;
			const uint32_t state =
				(odd_wins ? 1 - c : c) << ROTATED_PERIOD | edge;
			edge = state >> 1;
			if (out_states) {
				out_states[position] = (uint16_t)state;
				if (out_values)
					out_values[position] =
						__half2float(table[state]);
			} else if (position == 0)
				break;
		}
		return edge;
	};
	/* a pass's last costs (TILE_LENGTH % 15 rotations on): the least (cost, edge) key, held copies and odd slots */
	auto least_key = [&]() {
		unsigned long long least = NO_EDGE_KEY;
		if (active)
#pragma unroll
			for (int slot = 0; slot < NECKLACE_SLOTS; slot++)
#pragma unroll
				for (int k = 0; k < NECKLACE_COPIES; k++)
					if ((uint32_t)k < necklace[slot] >>
					    PERIOD_SHIFT) {
						const unsigned long long key = edge_key(
							held[slot][k],
							rotate_left_15(
								necklace[slot] &
									NECKLACE_MASK,
								k));
						least = key < least ? key :
								      least;
					}
#pragma unroll 1
		for (int round = 0;
		     round < (1 << ROTATED_PERIOD) / NECKLACE_THREADS + 1;
		     round++) {
			const uint32_t edge = round * NECKLACE_THREADS + thread;
			if (edge < (1u << ROTATED_PERIOD) && __popc(edge) & 1) {
				const unsigned long long key = edge_key(
					odd[odd_slot(rotate_left_15(
						edge,
						ROTATED_PERIOD -
							TILE_LENGTH %
								ROTATED_PERIOD))],
					edge);
				least = key < least ? key : least;
			}
		}
#pragma unroll
		for (int offset = FIRST_SHUFFLE_OFFSET; offset > 0;
		     offset >>= 1) {
			const unsigned long long other =
				__shfl_xor_sync(FULL_MASK, least, offset);
			least = other < least ? other : least;
		}
		if (lane == 0)
			block.least[warp] = least;
		__syncthreads();
		for (int other = 0; other < NECKLACE_WARPS; other++)
			least = block.least[other] < least ?
					block.least[other] :
					least;
		return least;
	};
	/* both passes in one loop of steps (one copy of the step's code), every step recorded (pass 2 rewrites them) */
	for (long tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
		if (thread < TILE_LENGTH)
			block.target[thread] =
				targets[tile * TILE_LENGTH + thread];
		start(-1);
		uint32_t end = 0;
		int rotation = 0;
		for (int step_index = 0; step_index < PASSES * TILE_LENGTH;
		     step_index++) {
			if (step_index == TILE_LENGTH) {
				const unsigned long long least = least_key();
				if (thread == 0)
					block.edge = (int)trace_back(
						PASS_ONE_FIRST, (uint32_t)least,
						nullptr, nullptr);
				__syncthreads();
				end = (uint32_t)block.edge;
				start((int)end);
				rotation = 0;
			}
			const int position =
				(step_index + (step_index < TILE_LENGTH ?
						       PASS_ONE_FIRST :
						       0)) %
				TILE_LENGTH;
			step(position, rotation);
			rotation = rotation + 1 == ROTATED_PERIOD ?
					   0 :
					   rotation + 1;
		}
		/* the tile's cost: the end edge's last cost, held by its copy or in its odd slot */
		if (__popc(end) & 1) {
			if (thread == 0)
				held_shared
					.end_cost = odd[odd_slot(rotate_left_15(
					end,
					ROTATED_PERIOD -
						TILE_LENGTH % ROTATED_PERIOD))];
		} else if (active)
#pragma unroll
			for (int slot = 0; slot < NECKLACE_SLOTS; slot++)
#pragma unroll
				for (int k = 0; k < NECKLACE_COPIES; k++)
					if ((uint32_t)k < necklace[slot] >>
						    PERIOD_SHIFT &&
					    rotate_left_15(necklace[slot] &
								   NECKLACE_MASK,
							   k) == end)
						held_shared.end_cost =
							held[slot][k];
		__syncthreads();
		if (thread == 0) {
			trace_back(0, end, states + tile * TILE_LENGTH,
				   values ? values + tile * TILE_LENGTH :
					    nullptr);
			if (tile_cost)
				tile_cost[tile] = held_shared.end_cost;
		}
		__syncthreads();
	}
}

/* A necklace thread's values as it holds them: word [(slot 15 + k) 2 + out][thread], out 0 the out edge j = c (its
 * held predecessor's choice bit), 1 the other; the low half the held predecessor's state, the high half the odd one's
 * */
__global__ void necklace_arrange_kernel(const __half *table,
					const uint32_t *layout,
					uint32_t *arranged)
{
	const int thread = threadIdx.x, entry = blockIdx.x;
	const int out = entry % PAIR_EDGES,
		  k = entry / PAIR_EDGES % NECKLACE_COPIES,
		  slot = entry / PAIR_EDGES / NECKLACE_COPIES;
	const uint32_t even_edge = rotate_left_15(
		layout[slot * NECKLACE_THREADS + thread] & NECKLACE_MASK, k);
	const uint32_t group = even_edge & NECKLACE_GROUP_MASK,
		       c = even_edge >> (ROTATED_PERIOD - 1);
	const uint32_t j = out ? 1 - c : c;
	arranged[entry * NECKLACE_THREADS + thread] =
		(uint32_t)__half_as_ushort(
			table[c << ROTATED_PERIOD | group << 1 | j]) |
		(uint32_t)__half_as_ushort(
			table[(1 - c) << ROTATED_PERIOD | group << 1 | j])
			<< HALF_WORD_BITS;
}

/* The codebook's fp16 values, as exl3_encode_reference.c defines them */
__global__ void table_kernel(int codebook, __half *table)
{
	const uint32_t state = blockIdx.x * blockDim.x + threadIdx.x;
	__half value;
	if (codebook == EXL3_ENCODE_MUL1) {
		const uint32_t sum = __dp4a(state * MUL1_MULTIPLIER,
					    BYTE_SUM_ONES, MUL1_FIRST_BITS);
		value = __hfma(__ushort_as_half((unsigned short)sum),
			       __ushort_as_half(MUL1_STEP_BITS),
			       __ushort_as_half(MUL1_OFFSET_BITS));
	} else {
		uint32_t mixed =
			codebook == EXL3_ENCODE_MCG ?
				state * MCG_MULTIPLIER :
				state * INST3_MULTIPLIER + INST3_ADDEND;
		mixed = (mixed & CODEBOOK_KEPT) ^ CODEBOOK_FLIPPED;
		value = __hadd(
			__ushort_as_half((unsigned short)mixed),
			__ushort_as_half(
				(unsigned short)(mixed >> HALF_WORD_BITS)));
	}
	table[state] = value;
}

struct scratch {
	void *data;
	size_t bytes;
};
enum scratch_use { COST_SCRATCH, HISTORY_SCRATCH, SCRATCH_USES };
static scratch scratches[MOST_DEVICES][SCRATCH_USES];
static __half *tables[MOST_DEVICES][EXL3_ENCODE_MUL1 + 1];
static uint32_t *arrangements[MOST_DEVICES][EXL3_ENCODE_MUL1 + 1][MOST_BITS + 1];

static cudaError_t scratch_of(int device, int use, size_t bytes, void **data)
{
	scratch &held = scratches[device][use];
	if (bytes > held.bytes) {
		cudaFree(held.data);
		held.data = nullptr;
		held.bytes = 0;
		const cudaError_t status = cudaMalloc(&held.data, bytes);
		if (status != cudaSuccess)
			return status;
		held.bytes = bytes;
	}
	*data = held.data;
	return cudaSuccess;
}

template <int K, int NUMERICS>
static cudaError_t launch(int device, long tiles, const float *targets,
			  const __half *table, uint16_t *states, float *values,
			  float *tile_cost, cudaStream_t stream)
{
	typedef geometry<K> shape;
	typedef typename numerics<NUMERICS>::cost cost;
	auto kernel = encode_kernel<K, NUMERICS>;
	const size_t cost_bytes = COST_BUFFERS * shape::edges * sizeof(cost);
	const bool shared_costs = cost_bytes <= COSTS_SHARED_BYTES;
	const size_t shared =
		sizeof(block_shared) + (shared_costs ? cost_bytes : 0);
	cudaError_t status = cudaFuncSetAttribute(
		kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
		(int)shared);
	int sms, resident;
	if (status == cudaSuccess)
		status = cudaDeviceGetAttribute(
			&sms, cudaDevAttrMultiProcessorCount, device);
	if (status == cudaSuccess)
		status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
			&resident, kernel, THREADS, shared);
	if (status != cudaSuccess)
		return status;
	const long blocks = tiles < (long)resident * sms ? tiles :
							   (long)resident * sms;
	void *cost_scratch = nullptr, *history_scratch;
	if (!shared_costs &&
	    (status = scratch_of(device, COST_SCRATCH, blocks * cost_bytes,
				 &cost_scratch)) != cudaSuccess)
		return status;
	if ((status = scratch_of(device, HISTORY_SCRATCH,
				 (size_t)blocks * TILE_LENGTH *
					 shape::step_words * sizeof(uint32_t),
				 &history_scratch)) != cudaSuccess)
		return status;
	/* clang-format off */
	kernel<<<(unsigned)blocks, THREADS, shared, stream>>>(
		tiles, targets, reinterpret_cast<const __half2 *>(table),
		states, values, tile_cost, cost_scratch,
		(uint32_t *)history_scratch);
	/* clang-format on */
	return cudaGetLastError();
}

/* a resident block's shared bytes at K in `layout` */
template <int K> static constexpr size_t resident_shared(int layout)
{
	return RESIDENT_COSTS_OFFSET +
	       (layout == DOUBLE_BUFFERED ? COST_BUFFERS : 1) *
		       resident<K>::buffer_floats * sizeof(float) +
	       (layout == ROTATED_IN_PLACE ?
			ROTATED_PERIOD * ROTATION_WORDS * sizeof(uint32_t) :
			0);
}

/* the resident kernel's launch: one block an SM over the call's tiles */
static bool loads_ahead = true; /* exl3_encode_loads_ahead's knob */

template <int K, int LAYOUT, bool AHEAD = false>
static cudaError_t launch_resident(int device, int codebook, long tiles,
				   const float *targets, const __half *table,
				   uint16_t *states, float *values,
				   float *tile_cost, cudaStream_t stream)
{
	typedef resident<K> shape;
	auto kernel = resident_kernel<K, LAYOUT, AHEAD>;
	uint32_t *&arranged = arrangements[device][codebook][K];
	if (!arranged) {
		cudaError_t status =
			cudaMalloc(&arranged, STATES * sizeof(uint16_t));
		if (status != cudaSuccess)
			return status;
		/* clang-format off */
		arrange_kernel<K><<<RESIDENT_STATES / HALVES_A_WORD, RESIDENT_THREADS, 0, stream>>>(table, arranged);
		/* clang-format on */
		if ((status = cudaGetLastError()) != cudaSuccess)
			return status;
	}
	const size_t shared = resident_shared<K>(LAYOUT);
	cudaError_t status = cudaFuncSetAttribute(
		kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
		(int)shared);
	int sms, resident_blocks;
	if (status == cudaSuccess)
		status = cudaDeviceGetAttribute(
			&sms, cudaDevAttrMultiProcessorCount, device);
	if (status == cudaSuccess)
		status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
			&resident_blocks, kernel, RESIDENT_THREADS, shared);
	if (status != cudaSuccess)
		return status;
	if (resident_blocks < 1)
		return cudaErrorInvalidConfiguration;
	const long blocks = tiles < (long)resident_blocks * sms ?
				    tiles :
				    (long)resident_blocks * sms;
	void *history_scratch;
	if ((status = scratch_of(device, HISTORY_SCRATCH,
				 (size_t)blocks * TILE_LENGTH * shape::words *
					 RESIDENT_THREADS * sizeof(uint32_t),
				 &history_scratch)) != cudaSuccess)
		return status;
	/* clang-format off */
	kernel<<<(unsigned)blocks, RESIDENT_THREADS, shared, stream>>>(
		tiles, targets, table, arranged, states, values, tile_cost, (uint32_t *)history_scratch);
	/* clang-format on */
	return cudaGetLastError();
}

/* The resident kernel in a layout; K = 2, 3 on sm_80 with exl3_encode_loads_ahead on: the costs loaded ahead (the
 * same states, faster on the CMP 170HX) */
template <int K, int LAYOUT>
static cudaError_t launch_layout(int device, int codebook, long tiles,
				 const float *targets, const __half *table,
				 uint16_t *states, float *values,
				 float *tile_cost, cudaStream_t stream)
{
	if constexpr (K > ROTATED_BITS && K <= AHEAD_MOST_BITS) {
		int major, minor;
		cudaError_t status = cudaDeviceGetAttribute(
			&major, cudaDevAttrComputeCapabilityMajor, device);
		if (status == cudaSuccess)
			status = cudaDeviceGetAttribute(
				&minor, cudaDevAttrComputeCapabilityMinor,
				device);
		if (status != cudaSuccess)
			return status;
		if (loads_ahead && major == AHEAD_MAJOR && minor == AHEAD_MINOR)
			return launch_resident<K, LAYOUT, true>(
				device, codebook, tiles, targets, table, states,
				values, tile_cost, stream);
	}
	return launch_resident<K, LAYOUT>(device, codebook, tiles, targets,
					  table, states, values, tile_cost,
					  stream);
}

/* K = 1's kernel (exl3_encode_k1_kernel's knob): AUTO the rotated where its 128 KB fit a block, else the necklace */
enum k1_kind { K1_AUTO, K1_STREAMED, K1_NECKLACE, K1_ROTATED };
static int k1_kernel = K1_AUTO;
static uint32_t *necklace_layouts[MOST_DEVICES];
static uint16_t *necklace_inverses[MOST_DEVICES];
static uint32_t *necklace_arrangements[MOST_DEVICES][EXL3_ENCODE_MUL1 + 1];

static cudaError_t launch_necklace(int device, int codebook, long tiles,
				   const float *targets, const __half *table,
				   uint16_t *states, float *values,
				   float *tile_cost, cudaStream_t stream)
{
	static uint32_t layout[NECKLACE_SLOTS][NECKLACE_THREADS];
	static uint16_t inverse[NECKLACE_GROUPS];
	static int built = 0;
	if (!built) {
		static uint32_t slots[NECKLACE_THREADS][NECKLACE_SLOTS];
		if (necklace_layout(slots, inverse))
			return cudaErrorInvalidValue;
		for (int thread = 0; thread < NECKLACE_THREADS; thread++)
			for (int slot = 0; slot < NECKLACE_SLOTS; slot++)
				layout[slot][thread] = slots[thread][slot];
		built = 1;
	}
	cudaError_t status = cudaSuccess;
	if (!necklace_layouts[device]) {
		if ((status = cudaMalloc(&necklace_layouts[device],
					 sizeof layout)) != cudaSuccess ||
		    (status = cudaMalloc(&necklace_inverses[device],
					 sizeof inverse)) != cudaSuccess ||
		    (status = cudaMemcpy(
			     necklace_layouts[device], layout, sizeof layout,
			     cudaMemcpyHostToDevice)) != cudaSuccess ||
		    (status = cudaMemcpy(
			     necklace_inverses[device], inverse, sizeof inverse,
			     cudaMemcpyHostToDevice)) != cudaSuccess)
			return status;
	}
	uint32_t *&arranged = necklace_arrangements[device][codebook];
	if (!arranged) {
		if ((status = cudaMalloc(
			     &arranged,
			     (size_t)NECKLACE_SLOTS * NECKLACE_COPIES *
				     PAIR_EDGES * NECKLACE_THREADS *
				     sizeof(uint32_t))) != cudaSuccess)
			return status;
		/* clang-format off */
		necklace_arrange_kernel<<<NECKLACE_SLOTS * NECKLACE_COPIES * PAIR_EDGES, NECKLACE_THREADS, 0, stream>>>(
			table, necklace_layouts[device], arranged);
		/* clang-format on */
		if ((status = cudaGetLastError()) != cudaSuccess)
			return status;
	}
	status = cudaFuncSetAttribute(
		necklace_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
		(int)NECKLACE_SHARED);
	int sms, resident_blocks;
	if (status == cudaSuccess)
		status = cudaDeviceGetAttribute(
			&sms, cudaDevAttrMultiProcessorCount, device);
	if (status == cudaSuccess)
		status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
			&resident_blocks, necklace_kernel, NECKLACE_THREADS,
			NECKLACE_SHARED);
	if (status != cudaSuccess)
		return status;
	if (resident_blocks < 1)
		return cudaErrorInvalidConfiguration;
	const long blocks = tiles < (long)resident_blocks * sms ?
				    tiles :
				    (long)resident_blocks * sms;
	void *history_scratch;
	if ((status = scratch_of(device, HISTORY_SCRATCH,
				 (size_t)blocks * TILE_LENGTH * NECKLACE_SLOTS *
					 NECKLACE_THREADS * sizeof(uint32_t),
				 &history_scratch)) != cudaSuccess)
		return status;
	/* clang-format off */
	necklace_kernel<<<(unsigned)blocks, NECKLACE_THREADS, NECKLACE_SHARED, stream>>>(
		tiles, targets, table, arranged, necklace_layouts[device], necklace_inverses[device], states, values,
		tile_cost, (uint32_t *)history_scratch);
	/* clang-format on */
	return cudaGetLastError();
}

/* EXACT: the resident kernel (K = 1 where its rotated 128 KB fit a block, else the streamed one; K = 2 held in place
 * where its two buffers do not fit); FP16: the streamed one */
template <int K, int NUMERICS>
static cudaError_t launch_kind(int device, int codebook, long tiles,
			       const float *targets, const __half *table,
			       uint16_t *states, float *values,
			       float *tile_cost, cudaStream_t stream)
{
	if constexpr (NUMERICS == EXL3_ENCODE_EXACT) {
		if constexpr (K <= HELD_BITS) {
			int most_shared;
			const cudaError_t status = cudaDeviceGetAttribute(
				&most_shared,
				cudaDevAttrMaxSharedMemoryPerBlockOptin,
				device);
			if (status != cudaSuccess)
				return status;
			if constexpr (K == ROTATED_BITS) {
				if (k1_kernel != K1_STREAMED &&
				    k1_kernel != K1_NECKLACE &&
				    resident_shared<K>(ROTATED_IN_PLACE) <=
					    (size_t)most_shared)
					return launch_resident<
						K, ROTATED_IN_PLACE>(
						device, codebook, tiles,
						targets, table, states, values,
						tile_cost, stream);
				if (k1_kernel != K1_STREAMED &&
				    k1_kernel != K1_ROTATED &&
				    NECKLACE_SHARED <= (size_t)most_shared)
					return launch_necklace(
						device, codebook, tiles,
						targets, table, states, values,
						tile_cost, stream);
				return launch<K, NUMERICS>(device, tiles,
							   targets, table,
							   states, values,
							   tile_cost, stream);
			} else if (resident_shared<K>(DOUBLE_BUFFERED) >
				   (size_t)most_shared)
				return launch_layout<K, HELD_IN_PLACE>(
					device, codebook, tiles, targets, table,
					states, values, tile_cost, stream);
		}
		if constexpr (K > ROTATED_BITS)
			return launch_layout<K, DOUBLE_BUFFERED>(
				device, codebook, tiles, targets, table, states,
				values, tile_cost, stream);
	} else
		return launch<K, NUMERICS>(device, tiles, targets, table,
					   states, values, tile_cost, stream);
}

template <int NUMERICS>
static cudaError_t launch_bits(int bits, int device, int codebook, long tiles,
			       const float *targets, const __half *table,
			       uint16_t *states, float *values,
			       float *tile_cost, cudaStream_t stream)
{
#define BITS_CASE(k)                                                     \
	case k:                                                          \
		return launch_kind<k, NUMERICS>(device, codebook, tiles, \
						targets, table, states,  \
						values, tile_cost, stream);
	switch (bits) {
		BITS_CASE(K1_BITS)
		BITS_CASE(K2_BITS)
		BITS_CASE(K3_BITS)
		BITS_CASE(K4_BITS)
		BITS_CASE(K5_BITS)
		BITS_CASE(K6_BITS)
		BITS_CASE(K7_BITS)
		BITS_CASE(K8_BITS)
	default:
		return cudaErrorInvalidValue;
	}
#undef BITS_CASE
}

} /* namespace */

extern "C" void exl3_encode_k1_kernel(int kind)
{
	k1_kernel = kind >= K1_AUTO && kind <= K1_ROTATED ? kind : K1_AUTO;
}

extern "C" void exl3_encode_loads_ahead(int on)
{
	loads_ahead = on != 0;
}

extern "C" int exl3_encode(int bits, int codebook, int numerics_kind,
			   long tiles, const float *targets, uint16_t *states,
			   float *values, float *tile_cost, cudaStream_t stream)
{
	if (bits < LEAST_BITS || bits > MOST_BITS ||
	    codebook < EXL3_ENCODE_3INST || codebook > EXL3_ENCODE_MUL1 ||
	    (numerics_kind != EXL3_ENCODE_EXACT &&
	     numerics_kind != EXL3_ENCODE_FP16) ||
	    tiles < 0)
		return cudaErrorInvalidValue;
	if (tiles == 0)
		return cudaSuccess;
	int device;
	cudaError_t status = cudaGetDevice(&device);
	if (status != cudaSuccess)
		return status;
	if (device >= MOST_DEVICES)
		return cudaErrorInvalidDevice;
	__half *&table = tables[device][codebook];
	if (!table) {
		if ((status = cudaMalloc(&table, STATES * sizeof(__half))) !=
		    cudaSuccess)
			return status;
		/* clang-format off */
		table_kernel<<<STATES / THREADS, THREADS, 0, stream>>>(codebook, table);
		/* clang-format on */
		if ((status = cudaGetLastError()) != cudaSuccess ||
		    (status = cudaStreamSynchronize(stream)) != cudaSuccess)
			return status;
	}
	return numerics_kind == EXL3_ENCODE_EXACT ?
		       launch_bits<EXL3_ENCODE_EXACT>(bits, device, codebook,
						      tiles, targets, table,
						      states, values, tile_cost,
						      stream) :
		       launch_bits<EXL3_ENCODE_FP16>(bits, device, codebook,
						     tiles, targets, table,
						     states, values, tile_cost,
						     stream);
}
