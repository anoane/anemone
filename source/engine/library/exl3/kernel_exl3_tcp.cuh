/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_exl3_tcp.cuh: the device arithmetic of the routed experts of one EXL3 layer (the first model's) on the tensor
 * cores for prefill-sized calls (65 to 2,048 rows on GNmac's server), one TP rank's intermediate slice: a native
 * rewrite of Morrowmake's `moe_out_prefill_try` (a0c57b5, served by GNmac's variant dsv41_moe_try; bitwise its
 * production `moe_out_prefill`, Curtis's tc-moe 88eb6e1). Routing groups the pairs by local expert into tiles of up to
 * 64 rows, the experts in decreasing row count. Arithmetic (fixed order; a row never depends on another row):
 *   1. gate/up operand: x * suh and H128 in FP32 (the shipped FP32 operations), one 2^e per (row, projection) puts the
 *      row's peak in [2^14, 2^15); hi = f16(v 2^e), lo = f16(v 2^e - hi).
 *   2. products: per k16 step the low products (MMA, C = 0) seed the high MMA; that k16 partial is summed in FP32 in
 *      increasing k; the result times 2^-e.
 *   3. down operand (FP32): H128 of gate and up, * svh, the SwiGLU limit, SiLU(gate) * up, * down suh, H128; split as
 * 1.   4. down products as 2; combine: per route H128 (FP32), * svh, the routes' weighted products summed in FP64 in
 * route      order, rounded once to FP32 (then BF16 for a BF16 output).
 * Codec and helpers: kernel_exl3_tc.cuh.
 */
#ifndef KERNEL_EXL3_TCP_CUH
#define KERNEL_EXL3_TCP_CUH

#include "kernel_exl3_tc.cuh"

#define TCP_TILE_ROWS 64          /* rows of one route tile (GEMM block) */
#define TCP_ROUTE_THREADS 1024
#define TCP_OPERAND_WARPS 8
#define TCP_DOWN_WARPS 2          /* down_operand holds a whole intermediate row a lane group */
#define TCP_GEMM_WARPS 8
#define TCP_GEMM_THREADS (32 * TCP_GEMM_WARPS)
#define TCP_K_CHUNK 64            /* K a pipeline stage */
#define TCP_K_STEPS (TCP_K_CHUNK / TC_MOE_TILE)
#define TCP_STAGES 3
#define TCP_JOINT_ROWS 1024       /* up to here gate and up share an operand launch and a GEMM launch */
#define TCP_CHUNK_ROWS 2048       /* rows of one launch sequence */
#define TCP_MOST_EXPERTS 4096
#define TCP_HALVES 2              /* split_overlap mode 7: a call's halves of rows */
#define TCP_JOINT_DOWN_ROWS 32    /* mode 7: an expert of so many pairs keeps one down tile (one pass of 4 groups) */
#define TCP_H128_SCALE 0.08838834764831845f
#define TCP_SPAN_VALUES 512       /* a warp's span: its four lane groups' H128 blocks */
#define TCP_SPANS_PER_WARP 2      /* an operand row's spans a warp */
#define TCP_GROUP_LANES 8         /* a lane group: l = lane % 8 */
#define TCP_GROUP_SHIFT 3
#define TCP_GROUP_LANE_MASK (TCP_GROUP_LANES - 1)
#define TCP_GROUP_VALUES 16       /* a lane's values of its group's H128 block: v[8 h + j] */
#define TCP_BLOCK_HALVES 2        /* h: an H128 block's halves of 64 */
#define TCP_HALF_BLOCK 64
#define TCP_VECTOR_VALUES 8       /* a lane's consecutive values of a half: one 16-byte vector */
#define TCP_VECTOR_BYTES 16
#define TCP_VECTOR_MASK (TCP_VECTOR_BYTES - 1)
#define TCP_VECTOR_WORDS 4
#define TCP_WORD_VALUES 2         /* 16-bit values a 32-bit word */
#define TCP_HIGH_HALF_MASK 0xffff0000u
#define TCP_MUL1_STEP_INPUTS 32
#define TCP_MUL1_STEP_QUADS 4
#define TCP_MUL1_HALF_QUADS 2 /* the 4 x 4 transpose's first distance */
#define TCP_MUL1_PLANES 2 /* q, then q2 */
#define TCP_MUL1_PLANE_BYTES 8 /* a quad's bytes of a plane a k32 step */
#define TCP_MUL1_HIGH_HALVES 0x7632 /* __byte_perm: two words' high halves */
/* an FP16 weight is (1024 + h) x 0x1EEE - 0xC931's magnitude: four times that scale a step of u, and the u whose
 * weight is 0, the mean over the 65,536 states */
#define TCP_MUL1_CODE_SCALE 0.0270690917969f
#define TCP_MUL1_CENTRE 127.692067f
#define TCP_BYTE_BITS 8
#define TCP_BYTE_MASK 0xffu
/* the route table's int32 words: its counts, sorted[pairs] (16-byte aligned), int4 tiles, positions */
#define TCP_ALIGNED_WORDS 4
#define TCP_TILE_WORDS 4
enum tcp_table_count {
	TCP_TABLE_ROUTED,
	TCP_TABLE_TILES,
	TCP_TABLE_FIRST_TILES,
	TCP_TABLE_FIRST_ROUTED,
	TCP_TABLE_COUNTS
};
/* the index bit of v[8 h + j] a register stage flips: j's three, then h */
enum tcp_register_flip { TCP_FLIP_J0 = 1, TCP_FLIP_J1 = 2, TCP_FLIP_J2 = 4, TCP_FLIP_H = 8 };
/* a 16-byte vector's components */
enum tcp_component { TCP_X, TCP_Y, TCP_Z, TCP_W };
/* the GEMM: an EXL3 tile's trellis bytes, its shapes, the operand stage's rows and copies, the B fragments */
#define TCP_TILE_BYTES_A_BITS_X2 16 /* 256 weights of bits_x2 / 2 bits */
#define TCP_DOWN_PROJECTION 2     /* the projections: gate 0, up 1, down 2 */
#define TCP_WIDE_TILES 2          /* n16 tiles a warp of a wide block */
#define TCP_WIDE_BLOCK_COLUMNS 256
#define TCP_ROW_GROUP 8           /* an 8-row group: an MMA's n8 operand rows */
#define TCP_ROW_GROUP_SHIFT 3
#define TCP_ROW_GROUP_MASK (TCP_ROW_GROUP - 1)
#define TCP_PASS_GROUPS 4         /* two tiles a warp: a pass's most 8-row groups */
#define TCP_ROW_VECTORS 8         /* an operand row's 16-byte vectors of a K chunk */
#define TCP_ROW_VECTOR_SHIFT 3
#define TCP_ROW_VECTOR_MASK (TCP_ROW_VECTORS - 1)
#define TCP_COPY_ROWS 32          /* a stage copy's rows a pass: r0, then r0 + 32 */
#define TCP_COPY_PASSES 2
#define TCP_STEP_VECTORS 2        /* an operand row's 16-byte vectors of a k16 step */
#define TCP_LO_MATRIX_SHIFT 4     /* lane / 16: the lo rows' matrices */
#define TCP_B_BUFFERS 2           /* the B fragments of group g and of g + 1 */
/* a stage's operand rows: [hi, lo][TCP_TILE_ROWS][TCP_K_CHUNK] FP16 */
#define TCP_STAGE_SECOND_ROWS (TCP_COPY_ROWS * TCP_K_CHUNK * TC_MOE_HALFWORD_BYTES)
#define TCP_STAGE_LO_ROWS (TCP_TILE_ROWS * TCP_K_CHUNK * TC_MOE_HALFWORD_BYTES)
#define TCP_STAGE_LO_SECOND_ROWS (TCP_STAGE_LO_ROWS + TCP_STAGE_SECOND_ROWS)
/* an x4 ldmatrix's matrices: a k16 step's B fragments of the hi and lo rows */
enum tcp_b_matrix { TCP_B_HI_K0, TCP_B_HI_K8, TCP_B_LO_K0, TCP_B_LO_K8, TCP_B_MATRICES };
/* FITQ's operand row residuals (the _rs forms, --fitq_prefill_row_sums=1): a k16 step's two 8-value vectors lie in
 * lanes 2 m (k 0-7) and 2 m + 1 (k 8-15) of a lane group; in a warp-layout tail block a step's k 0-7 lie in lanes j
 * and its k 8-15 in lanes j + 8 of a half warp (k = 16 s + lane % 16) */
#define TCP_STEP_PARTNER 1
#define TCP_TAIL_STEP_PARTNER 8
#define TCP_TAIL_STEP_MASK 15
#define TCP_PAIR_SUMS (TC_MOE_HI_LO_ROWS * TC_MOE_QUAD_LANES) /* a vector's: its high words', then its low words' */
#define TCP_RESIDUAL_AHEAD 16 /* the residual's step loads in flight */
/* a route tile's 8-row groups */
enum tcp_group_count {
	TCP_ONE_GROUP = 1,
	TCP_TWO_GROUPS,
	TCP_THREE_GROUPS,
	TCP_FOUR_GROUPS,
	TCP_FIVE_GROUPS,
	TCP_SIX_GROUPS,
	TCP_SEVEN_GROUPS,
	TCP_EIGHT_GROUPS
};

template <int hidden, int intermediate, int bits_x2> struct tcp_config {
	static constexpr int input_spans = hidden / TCP_SPAN_VALUES;
	static constexpr int middle_spans = intermediate / TCP_SPAN_VALUES;
	static constexpr int middle_tail = (intermediate % TCP_SPAN_VALUES) / TC_MOE_TRANSFORM;
	static_assert(hidden % TCP_SPAN_VALUES == 0 && intermediate % TC_MOE_TRANSFORM == 0,
		      "whole spans and H128 blocks");
};

/* Route tiles a sequence of `pairs` over `experts` local experts can need. */
__host__ __device__ static inline int64_t tcp_tile_capacity(int64_t pairs, int64_t experts)
{
	const int64_t bound = pairs / TCP_TILE_ROWS + (experts < pairs ? experts : pairs) + 1;
	return bound < pairs ? bound : pairs;
}
/* The route table: [0] routed count, [1] tile count, [2] the first half's tiles and [3] its routed count (halves; else
 * [1] and [0]); sorted[pairs]; tiles[tile capacity] int4 {route expert (an expert, the second half's plus the experts),
 * first sorted position, rows, 0} (16-byte aligned); position[pairs] (the pair's sorted position, -1: not local). Int32
 * words; the layout's experts are EXL3_TC_MOE_ROUTE_EXPERTS whatever a route's. */
__host__ __device__ static inline int64_t tcp_tiles_offset(int64_t pairs)
{
	return TCP_TABLE_COUNTS + (pairs + TCP_ALIGNED_WORDS - 1) / TCP_ALIGNED_WORDS * TCP_ALIGNED_WORDS;
}
__host__ __device__ static inline int64_t tcp_position_offset(int64_t pairs, int64_t experts)
{
	return tcp_tiles_offset(pairs) + TCP_TILE_WORDS * tcp_tile_capacity(pairs, experts);
}
__host__ __device__ static inline int64_t tcp_table_words(int64_t pairs, int64_t experts)
{
	return tcp_position_offset(pairs, experts) + pairs;
}

/* ---- the route: one block; experts by decreasing row count (ties by index), an expert's tiles adjacent ----
 * expert_of(pair): the pair's route expert (below experts) or -1. With halves 2 the experts are the first half's
 * (experts / 2 of them) then the second's: each half's ranked apart, the first half's tiles first. Shared memory:
 * 5 experts + 1 ints. */
template <typename expert_of_type>
__device__ __forceinline__ void tcp_route(int64_t pairs, int experts, int halves, expert_of_type expert_of,
					  int32_t *table)
{
	const int half_experts = experts / halves;
	extern __shared__ int tcp_route_shared[];
	int *cursor = tcp_route_shared, *row_begin = cursor + experts, *tile_begin = row_begin + experts;
	int *slot_begin = tile_begin + experts + 1, *by_rank = slot_begin + experts;
	for (int expert = threadIdx.x; expert < experts; expert += blockDim.x)
		cursor[expert] = 0;
	__syncthreads();
	for (int64_t pair = threadIdx.x; pair < pairs; pair += blockDim.x) {
		const int expert = expert_of(pair);
		if (expert >= 0)
			atomicAdd(&cursor[expert], 1);
	}
	__syncthreads();
	const int per_thread = (experts + blockDim.x - 1) / blockDim.x;
	const int first_expert = min(experts, (int)threadIdx.x * per_thread);
	const int end_expert = min(experts, first_expert + per_thread);
	int rows = 0, tiles = 0;
	for (int expert = first_expert; expert < end_expert; expert++) {
		rows += cursor[expert];
		tiles += (cursor[expert] + TCP_TILE_ROWS - 1) / TCP_TILE_ROWS;
	}
	int row_at, tile_at, row_total, tile_total;
	tc_moe_scan_pair(rows, tiles, row_at, tile_at, row_total, tile_total);
	for (int expert = first_expert; expert < end_expert; expert++) {
		const int count = cursor[expert];
		row_begin[expert] = row_at;
		tile_begin[expert] = tile_at;
		cursor[expert] = row_at;
		row_at += count;
		tile_at += (count + TCP_TILE_ROWS - 1) / TCP_TILE_ROWS;
	}
	if (threadIdx.x == 0) {
		tile_begin[experts] = tile_total;
		table[TCP_TABLE_ROUTED] = row_total;
		table[TCP_TABLE_TILES] = tile_total;
	}
	__syncthreads();
	if (threadIdx.x == 0) { /* the first half's tiles and rows: its experts come first in index order */
		table[TCP_TABLE_FIRST_TILES] = halves > 1 ? tile_begin[half_experts] : tile_total;
		table[TCP_TABLE_FIRST_ROUTED] = halves > 1 ? row_begin[half_experts] : row_total;
	}
	for (int expert = threadIdx.x; expert < experts; expert += blockDim.x) {
		const int rows_here = (expert + 1 < experts ? row_begin[expert + 1] : row_total) - row_begin[expert];
		const int half = expert / half_experts;
		int rank = half * half_experts;
		for (int other = half * half_experts; other < (half + 1) * half_experts; other++) {
			const int rows_other = (other + 1 < experts ?
							row_begin[other + 1] :
							row_total) -
					       row_begin[other];
			rank += rows_other > rows_here || (rows_other == rows_here && other < expert);
		}
		by_rank[rank] = expert;
	}
	__syncthreads();
	int tiles_here = 0;
	for (int rank = first_expert; rank < end_expert; rank++)
		tiles_here += tile_begin[by_rank[rank] + 1] - tile_begin[by_rank[rank]];
	int slot_at, unused_at, slot_total, unused_total;
	tc_moe_scan_pair(tiles_here, 0, slot_at, unused_at, slot_total, unused_total);
	for (int rank = first_expert; rank < end_expert; rank++) {
		const int expert = by_rank[rank];
		slot_begin[expert] = slot_at;
		slot_at += tile_begin[expert + 1] - tile_begin[expert];
	}
	__syncthreads();
	int4 *tile_table = (int4 *)(table + tcp_tiles_offset(pairs));
	for (int tile = threadIdx.x; tile < tile_total; tile += blockDim.x) {
		int low = 0, high = experts;
		while (high - low > 1) {
			const int middle = (low + high) >> 1;
			if (tile_begin[middle] <= tile)
				low = middle;
			else
				high = middle;
		}
		const int first = row_begin[low] + (tile - tile_begin[low]) * TCP_TILE_ROWS;
		const int end = low + 1 < experts ? row_begin[low + 1] : row_total;
		tile_table[slot_begin[low] + tile - tile_begin[low]] =
			make_int4(low, first, min(TCP_TILE_ROWS, end - first),
				  0);
	}
	int32_t *sorted = table + TCP_TABLE_COUNTS,
		*position = table + tcp_position_offset(
					    pairs, EXL3_TC_MOE_ROUTE_EXPERTS);
	for (int64_t pair = threadIdx.x; pair < pairs; pair += blockDim.x) {
		const int expert = expert_of(pair);
		int at = -1;
		if (expert >= 0) {
			at = atomicAdd(&cursor[expert], 1);
			sorted[at] = (int32_t)pair;
		}
		position[pair] = at;
	}
}

/* ---- split_overlap mode 7's route (half_rows): route expert x = 2 e + h, so expert e's first-half pairs, then its
 * second-half pairs, take adjacent sorted positions (x in index order) ----
 * retile false: the gate/up tiles, 64 rows of an expert's positions over both halves (its weights decoded once a
 * tile, as the joint call's), experts by decreasing rows; sorted and position written; table[2] and [3] the totals.
 * retile true (behind the gate/up GEMMs, the same picks): the same counts and positions, the down tiles: an expert of
 * at most TCP_JOINT_DOWN_ROWS pairs one tile over both halves in the first part (the two-tile down form runs it in
 * one pass), any other each half's tiles (route expert e + experts h: tcp_route_expert's), the first half's in the
 * first part (no more passes than its joint tiles took); each part's by decreasing rows; table[1] and [2]
 * rewritten. Shared memory: 5 routes + 2 ints. */
template <bool retile, typename expert_of_type>
__device__ __forceinline__ void tcp_route_paired(int64_t pairs, expert_of_type expert_of, int32_t *table)
{
	constexpr int routes = EXL3_TC_MOE_ROUTE_EXPERTS,
		      experts = EXL3_TC_MOE_EXPERTS;
	constexpr int routes_a_unit = retile ? 1 : TCP_HALVES, units = routes / routes_a_unit;
	extern __shared__ int tcp_route_shared[];
	int *cursor = tcp_route_shared, *route_begin = cursor + routes, *tile_begin = route_begin + routes + 1;
	int *slot_begin = tile_begin + units + 1, *by_rank = slot_begin + units;
	for (int route = threadIdx.x; route < routes; route += blockDim.x)
		cursor[route] = 0;
	__syncthreads();
	for (int64_t pair = threadIdx.x; pair < pairs; pair += blockDim.x) {
		const int route = expert_of(pair);
		if (route >= 0)
			atomicAdd(&cursor[route], 1);
	}
	__syncthreads();
	/* the positions: route experts in index order */
	const int per_thread = (routes + blockDim.x - 1) / blockDim.x;
	const int first_route = min(routes, (int)threadIdx.x * per_thread);
	const int end_route = min(routes, first_route + per_thread);
	int rows = 0;
	for (int route = first_route; route < end_route; route++)
		rows += cursor[route];
	int row_at, unused_at, row_total, unused_total;
	tc_moe_scan_pair(rows, 0, row_at, unused_at, row_total, unused_total);
	for (int route = first_route; route < end_route; route++) {
		const int count = cursor[route];
		route_begin[route] = row_at;
		cursor[route] = row_at;
		row_at += count;
	}
	if (threadIdx.x == 0)
		route_begin[routes] = row_total;
	__syncthreads();
	/* a unit's positions: an expert's (route), or (retile) a half's or a joint tile's */
	auto unit_range = [&](int unit, int &first, int &end) {
		if (!retile) {
			first = route_begin[TCP_HALVES * unit];
			end = route_begin[TCP_HALVES * (unit + 1)];
			return;
		}
		const int expert_first = route_begin[unit - unit % TCP_HALVES];
		const int expert_end = route_begin[unit - unit % TCP_HALVES + TCP_HALVES];
		const bool joint = expert_end - expert_first <= TCP_JOINT_DOWN_ROWS;
		first = joint ? (unit % TCP_HALVES == 0 ? expert_first : expert_end) : route_begin[unit];
		end = joint ? expert_end : route_begin[unit + 1];
	};
	const int unit_per_thread = (units + blockDim.x - 1) / blockDim.x;
	const int first_unit = min(units, (int)threadIdx.x * unit_per_thread);
	const int end_unit = min(units, first_unit + unit_per_thread);
	int tiles = 0;
	for (int unit = first_unit; unit < end_unit; unit++) {
		int first, end;
		unit_range(unit, first, end);
		tiles += (end - first + TCP_TILE_ROWS - 1) / TCP_TILE_ROWS;
	}
	int tile_at, tile_total;
	tc_moe_scan_pair(tiles, 0, tile_at, unused_at, tile_total, unused_total);
	for (int unit = first_unit; unit < end_unit; unit++) {
		int first, end;
		unit_range(unit, first, end);
		tile_begin[unit] = tile_at;
		tile_at += (end - first + TCP_TILE_ROWS - 1) / TCP_TILE_ROWS;
	}
	if (threadIdx.x == 0) {
		tile_begin[units] = tile_total;
		table[TCP_TABLE_TILES] = tile_total;
		if (!retile) {
			table[TCP_TABLE_ROUTED] = row_total;
			table[TCP_TABLE_FIRST_TILES] = tile_total;
			table[TCP_TABLE_FIRST_ROUTED] = row_total;
		}
	}
	__syncthreads();
	/* ranks: retile ranks each part's units apart (even units first), the first part's ranks first */
	for (int unit = threadIdx.x; unit < units; unit += blockDim.x) {
		const int part = retile ? unit % TCP_HALVES : 0, step = retile ? TCP_HALVES : 1;
		int first, end;
		unit_range(unit, first, end);
		const int rows_here = end - first;
		int rank = part * (units / TCP_HALVES);
		for (int other = part; other < units; other += step) {
			int other_first, other_end;
			unit_range(other, other_first, other_end);
			const int rows_other = other_end - other_first;
			rank += rows_other > rows_here || (rows_other == rows_here && other < unit);
		}
		by_rank[rank] = unit;
	}
	__syncthreads();
	int tiles_here = 0;
	for (int rank = first_unit; rank < end_unit; rank++)
		tiles_here += tile_begin[by_rank[rank] + 1] - tile_begin[by_rank[rank]];
	int slot_at, slot_total;
	tc_moe_scan_pair(tiles_here, 0, slot_at, unused_at, slot_total, unused_total);
	for (int rank = first_unit; rank < end_unit; rank++) {
		const int unit = by_rank[rank];
		slot_begin[unit] = slot_at;
		slot_at += tile_begin[unit + 1] - tile_begin[unit];
	}
	__syncthreads();
	if (retile && threadIdx.x == 0)
		table[TCP_TABLE_FIRST_TILES] = slot_begin[by_rank[units / TCP_HALVES]]; /* the first part's tiles */
	int4 *tile_table = (int4 *)(table + tcp_tiles_offset(pairs));
	for (int tile = threadIdx.x; tile < tile_total; tile += blockDim.x) {
		int low = 0, high = units;
		while (high - low > 1) {
			const int middle = (low + high) >> 1;
			if (tile_begin[middle] <= tile)
				low = middle;
			else
				high = middle;
		}
		int unit_first, unit_end;
		unit_range(low, unit_first, unit_end);
		const int first = unit_first + (tile - tile_begin[low]) * TCP_TILE_ROWS;
		const int expert = retile ? low / TCP_HALVES + low % TCP_HALVES * experts : low;
		tile_table[slot_begin[low] + tile - tile_begin[low]] =
			make_int4(expert, first, min(TCP_TILE_ROWS, unit_end - first), 0);
	}
	if (retile)
		return;
	int32_t *sorted = table + TCP_TABLE_COUNTS, *position = table + tcp_position_offset(pairs, routes);
	for (int64_t pair = threadIdx.x; pair < pairs; pair += blockDim.x) {
		const int route = expert_of(pair);
		int at = -1;
		if (route >= 0) {
			at = atomicAdd(&cursor[route], 1);
			sorted[at] = (int32_t)pair;
		}
		position[pair] = at;
	}
}

/* ---- FP32 helpers ---- */

__device__ __forceinline__ float tcp_power_of_two(int exponent)
{
	return __uint_as_float((uint32_t)(TC_MOE_FLOAT_BIAS + exponent) << TC_MOE_MANTISSA_BITS);
}
/* H128 of a lane group's 128 values (l = lane % 8: v[8 h + j] is element 64 h + 8 l + j): the per-element operations
 * and stage order of the warp form (distances 1..64 increasing, lower v + other, upper other - v, then the scale);
 * distances 1, 2, 4 and 64 in registers, 8, 16, 32 by shuffles inside the group. Every lane of the warp calls it. */
__device__ __forceinline__ void tcp_register_stage(float (&value)[TCP_GROUP_VALUES], int distance)
{
	float next[TCP_GROUP_VALUES];
#pragma unroll
	for (int index = 0; index < TCP_GROUP_VALUES; index++) {
		const float other = value[index ^ distance];
		next[index] = (index & distance) ? __fsub_rn(other, value[index]) : __fadd_rn(value[index], other);
	}
#pragma unroll
	for (int index = 0; index < TCP_GROUP_VALUES; index++)
		value[index] = next[index];
}
__device__ __forceinline__ void
tcp_hadamard_group(float (&value)[TCP_GROUP_VALUES], int lane,
		   float scale = TCP_H128_SCALE)
{
	tcp_register_stage(value, TCP_FLIP_J0);
	tcp_register_stage(value, TCP_FLIP_J1);
	tcp_register_stage(value, TCP_FLIP_J2);
#pragma unroll
	for (int distance = 1; distance < TCP_GROUP_LANES; distance <<= 1) {
		const bool upper = (lane & distance) != 0;
#pragma unroll
		for (int index = 0; index < TCP_GROUP_VALUES; index++) {
			const float other = __shfl_xor_sync(TC_MOE_FULL_MASK, value[index], distance);
			value[index] = upper ? __fsub_rn(other, value[index]) : __fadd_rn(value[index], other);
		}
	}
	tcp_register_stage(value, TCP_FLIP_H);
#pragma unroll
	for (int index = 0; index < TCP_GROUP_VALUES; index++)
		value[index] = __fmul_rn(value[index], scale);
}
/* H128 of a warp's 128 values (lane holds lane + 32 i) in FP32. */
__device__ __forceinline__ void tcp_hadamard_warp(float (&value)[TC_MOE_LANE_VALUES], int lane)
{
#pragma unroll
	for (int distance = 1; distance < TC_MOE_WARP; distance <<= 1) {
		const bool upper = (lane & distance) != 0;
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			const float other = __shfl_xor_sync(TC_MOE_FULL_MASK, value[index], distance);
			value[index] = upper ? __fsub_rn(other, value[index]) : __fadd_rn(value[index], other);
		}
	}
#pragma unroll
	for (int distance = 1; distance < TC_MOE_LANE_VALUES; distance <<= 1) {
		float next[TC_MOE_LANE_VALUES];
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			const float other = value[index ^ distance];
			next[index] = (index & distance) ?
					      __fsub_rn(other, value[index]) :
					      __fadd_rn(value[index], other);
		}
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
			value[index] = next[index];
	}
#pragma unroll
	for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
		value[index] = __fmul_rn(value[index], TCP_H128_SCALE);
}
__device__ __forceinline__ bool tcp_aligned(const void *pointer)
{
	return ((uintptr_t)pointer & TCP_VECTOR_MASK) == 0;
}
__device__ __forceinline__ void tcp_load8(const __nv_bfloat16 *source, bool vector, float *values)
{
	if (vector) {
		const uint4 loaded = *(const uint4 *)source;
		const uint32_t words[TCP_VECTOR_WORDS] = { loaded.x, loaded.y, loaded.z, loaded.w };
#pragma unroll
		for (int word = 0; word < TCP_VECTOR_WORDS; word++) {
			values[TCP_WORD_VALUES * word] = __uint_as_float(words[word] << TC_MOE_HALFWORD_BITS);
			values[TCP_WORD_VALUES * word + 1] = __uint_as_float(words[word] & TCP_HIGH_HALF_MASK);
		}
	} else {
#pragma unroll
		for (int index = 0; index < TCP_VECTOR_VALUES; index++)
			values[index] = __bfloat162float(source[index]);
	}
}
__device__ __forceinline__ void tcp_load8(const __half *source, bool vector, float *values)
{
	if (vector) {
		const uint4 loaded = *(const uint4 *)source;
		const uint32_t words[TCP_VECTOR_WORDS] = { loaded.x, loaded.y, loaded.z, loaded.w };
#pragma unroll
		for (int word = 0; word < TCP_VECTOR_WORDS; word++) {
			const float2 pair = __half22float2(*(const __half2 *)&words[word]);
			values[TCP_WORD_VALUES * word] = pair.x;
			values[TCP_WORD_VALUES * word + 1] = pair.y;
		}
	} else {
#pragma unroll
		for (int index = 0; index < TCP_VECTOR_VALUES; index++)
			values[index] = __half2float(source[index]);
	}
}
__device__ __forceinline__ void tcp_load8(const float *source, float *values)
{
	const float4 first = *(const float4 *)source, second = *(const float4 *)(source + TCP_VECTOR_WORDS);
	values[TCP_X] = first.x;
	values[TCP_Y] = first.y;
	values[TCP_Z] = first.z;
	values[TCP_W] = first.w;
	values[TCP_VECTOR_WORDS + TCP_X] = second.x;
	values[TCP_VECTOR_WORDS + TCP_Y] = second.y;
	values[TCP_VECTOR_WORDS + TCP_Z] = second.z;
	values[TCP_VECTOR_WORDS + TCP_W] = second.w;
}
template <int count> __device__ __forceinline__ float tcp_lane_peak(const float (&value)[count])
{
	float peak = 0.0f;
#pragma unroll
	for (int index = 0; index < count; index++)
		peak = fmaxf(peak, fabsf(value[index]));
	return peak;
}
__device__ __forceinline__ uint32_t tcp_pack(__half first, __half second)
{
	return (uint32_t)__half_as_ushort(first) | ((uint32_t)__half_as_ushort(second) << TC_MOE_HALFWORD_BITS);
}
/* Eight consecutive values y = v 2^e: the FP16 high halves at high, the FP16-rounded residuals at low. pair_sums
 * (FITQ's row residuals): word t's two values (an MMA lane t's k 2t and 2t + 1) added in FP32 as tc_moe_half_sum
 * adds them, the high word's at sums[t], the low word's at sums[TC_MOE_QUAD_LANES + t]. */
static_assert(TCP_VECTOR_WORDS == TC_MOE_QUAD_LANES, "a vector's word t: the k 2t and 2t + 1 of tcp_run_tile's lane t");
template <bool pair_sums = false>
__device__ __forceinline__ void tcp_store8_split(const float *value, float scale, __half *high, __half *low,
						 float *sums = nullptr)
{
	uint32_t high_words[TCP_VECTOR_WORDS], low_words[TCP_VECTOR_WORDS];
#pragma unroll
	for (int word = 0; word < TCP_VECTOR_WORDS; word++) {
		const float first = __fmul_rn(value[TCP_WORD_VALUES * word], scale),
			    second = __fmul_rn(value[TCP_WORD_VALUES * word + 1], scale);
		const __half first_high = __float2half_rn(first), second_high = __float2half_rn(second);
		const __half first_low = __float2half_rn(__fsub_rn(first, __half2float(first_high))),
			     second_low = __float2half_rn(__fsub_rn(second, __half2float(second_high)));
		high_words[word] = tcp_pack(first_high, second_high);
		low_words[word] = tcp_pack(first_low, second_low);
		if constexpr (pair_sums) {
			sums[word] = __fadd_rn(__half2float(first_high), __half2float(second_high));
			sums[TC_MOE_QUAD_LANES + word] = __fadd_rn(__half2float(first_low), __half2float(second_low));
		}
	}
	*(uint4 *)high = make_uint4(high_words[TCP_X], high_words[TCP_Y], high_words[TCP_Z], high_words[TCP_W]);
	*(uint4 *)low = make_uint4(low_words[TCP_X], low_words[TCP_Y], low_words[TCP_Z], low_words[TCP_W]);
}

/* The I8X2 form's (exl3_tc_records.h enum exl3_tc_form) in their place: v's eight bytes q at high, q2 at low, inverse
 * 127 over the row's peak; returns their part of the row's sum 254 S(q) + S(q2). */
__device__ __forceinline__ int
tcp_store8_bytes(const float *value, float inverse, int8_t *high, int8_t *low)
{
	uint32_t high_words[TCP_VECTOR_VALUES /
			    TC_MOE_WORD_BYTES] = {},
			    low_words[TCP_VECTOR_VALUES /
				      TC_MOE_WORD_BYTES] = {};
	int total = 0;
#pragma unroll
	for (int index = 0; index < TCP_VECTOR_VALUES; index++) {
		const float scaled = __fmul_rn(value[index], inverse);
		const int first = tc_moe_int8(scaled);
		const int second =
			tc_moe_int8(__fmul_rn(__fsub_rn(scaled, (float)first),
					      TC_MOE_I8X2_SECOND_FLOAT));
		const int word = index / TC_MOE_WORD_BYTES,
			  shift = index % TC_MOE_WORD_BYTES * TCP_BYTE_BITS;
		high_words[word] |= ((uint32_t)first & TCP_BYTE_MASK) << shift;
		low_words[word] |= ((uint32_t)second & TCP_BYTE_MASK) << shift;
		total += TC_MOE_I8X2_SECOND * first + second;
	}
	*(uint2 *)high = make_uint2(high_words[TCP_X], high_words[TCP_Y]);
	*(uint2 *)low = make_uint2(low_words[TCP_X], low_words[TCP_Y]);
	return total;
}
/* An I8X2 row's step (its 2^-e slot) and residual, the centre's part of its outputs: less the centre times its sum;
 * mul1's step a unit of 254 S + S2 in weight units too, FITQ's outputs times their row scales. */
template <int codebook>
__device__ __forceinline__ void
tcp_store_int8_scales(float peak, int total, float *step, float *residual)
{
	const float unit = tc_moe_int8_step<EXL3_TC_FORM_I8X2>(peak);
	constexpr bool mul1 = codebook == EXL3_CODEBOOK_MUL1;
	*step = mul1 ? __fmul_rn(unit, TCP_MUL1_CODE_SCALE) : unit;
	*residual = __fmul_rn(mul1 ? -TCP_MUL1_CENTRE :
				     -(float)EXL3_FITQ_CENTRE_NUMERATOR /
					      EXL3_FITQ_CENTRE_DENOMINATOR,
			      (float)total);
}

/* ---- a mul1 map's INT8 rows (kernel_exl3_tcp_mul1.cuh's products): the same two planes, 128 bytes a K chunk of 64 in
 * its lane quads' 16 bytes: at (4 s + t) x 16 quad t of k32 step s, its eight bytes q (inputs 32 s + 2 t + 0, 1, 8 and
 * 9, then the same 16 on), then its eight bytes q2 ---- */
/* v's two planes: q in the low half's byte, q2 in the high half's, both at byte `place` of their halves; returns
 * 254 q + q2 */
__device__ __forceinline__ int tcp_mul1_planes(float value, float inverse,
					       int place, uint32_t *planes)
{
	const float scaled = __fmul_rn(value, inverse);
	const int first = tc_moe_int8(scaled);
	const int second = tc_moe_int8(__fmul_rn(
		__fsub_rn(scaled, (float)first), TC_MOE_I8X2_SECOND_FLOAT));
	*planes |= (((uint32_t)first & TCP_BYTE_MASK) |
		    ((uint32_t)second & TCP_BYTE_MASK) << TC_MOE_HALFWORD_BITS)
		   << (place * TCP_BYTE_BITS);
	return TC_MOE_I8X2_SECOND * first + second;
}
/* A lane group's eight consecutive values (lane p of 8: inputs 8 p on of a K chunk) in the quads' order at `row`, the
 * row's first byte, the values' first column `column`: the four lanes of a k32 step each hold two inputs of every quad
 * and transpose them, a lane its own quad's 16 bytes in one store. Every lane calls it; returns the values' part of the
 * row's sum. */
__device__ __forceinline__ int tcp_store8_quads(const float *value,
						float inverse, int lane,
						int column, int8_t *row)
{
	uint32_t piece[TCP_MUL1_STEP_QUADS] = {};
	int total = 0;
#pragma unroll
	for (int index = 0; index < TCP_VECTOR_VALUES; index++)
		total += tcp_mul1_planes(value[index], inverse,
					 index % TC_MOE_LANE_COLUMNS,
					 &piece[index / TC_MOE_LANE_COLUMNS]);
	/* the 4 x 4 transpose, (lane, quad) for (quad, lane): the halves two lanes apart, then the neighbours */
#pragma unroll
	for (int distance = TCP_MUL1_HALF_QUADS; distance > 0; distance >>= 1) {
		const bool upper = (lane & distance) != 0;
#pragma unroll
		for (int low = 0; low < TCP_MUL1_STEP_QUADS; low++) {
			if ((low & distance) != 0)
				continue;
			const uint32_t got = __shfl_xor_sync(
				TC_MOE_FULL_MASK,
				upper ? piece[low] : piece[low + distance],
				distance);
			if (upper)
				piece[low] = got;
			else
				piece[low + distance] = got;
		}
	}
	/* piece[p]: lanes p's two inputs of this lane's quad, q's in the low half, q2's in the high one */
	*(uint4 *)(row + TCP_MUL1_PLANES * column) = make_uint4(
		__byte_perm(piece[TCP_X], piece[TCP_Y], TC_MOE_LOW_HALVES),
		__byte_perm(piece[TCP_Z], piece[TCP_W], TC_MOE_LOW_HALVES),
		__byte_perm(piece[TCP_X], piece[TCP_Y], TCP_MUL1_HIGH_HALVES),
		__byte_perm(piece[TCP_Z], piece[TCP_W], TCP_MUL1_HIGH_HALVES));
	return total;
}
/* One value at input `column` of `row` in the quads' order (the down rows' tail blocks) */
__device__ __forceinline__ int tcp_store_quad_value(float value, float inverse,
						    int column, int8_t *row)
{
	uint32_t planes = 0;
	const int total = tcp_mul1_planes(value, inverse, 0, &planes);
	const int input = column % TC_MOE_TILE;
	/* the quad's 16 bytes, then its input's place in a plane: the k16 tile, the tile's half, the odd one */
	int8_t *const to = row +
			   TCP_MUL1_PLANES * (column / TCP_MUL1_STEP_INPUTS *
					      TCP_MUL1_STEP_INPUTS) +
			   input % TCP_VECTOR_VALUES / TC_MOE_LANE_COLUMNS *
				   TCP_VECTOR_BYTES +
			   column % TCP_MUL1_STEP_INPUTS / TC_MOE_TILE *
				   TC_MOE_WORD_BYTES +
			   input / TCP_VECTOR_VALUES * TC_MOE_LANE_COLUMNS +
			   input % TC_MOE_LANE_COLUMNS;
	to[0] = (int8_t)(planes & TCP_BYTE_MASK);
	to[TCP_MUL1_PLANE_BYTES] =
		(int8_t)(planes >> TC_MOE_HALFWORD_BITS & TCP_BYTE_MASK);
	return total;
}

/* ---- FITQ's operand row residuals (the _rs forms): each row's centre residual, TC_MOE_FITQ_CENTRE_RESIDUAL times
 * its operand sum, in tcp_run_tile's FP32 order: its lane 4 r + t adds, per k16 step in increasing k,
 * tc_moe_half_sum of the step's four high values k 2t, 2t + 1, 2t + 8 and 2t + 9 plus that of the four low ones; the
 * quad then adds as (t0 + t1) + (t2 + t3). The operand launches write it once a (position, projection), the GEMMs'
 * epilogues read it: the same bits as the GEMMs' own sums. ---- */
/* A k16 step's four values (steps[s][t]) from its two vectors' pair sums (tcp_store8_split): written by the k 0-7
 * vector's lane, the k 8-15 one partner lanes on; every lane calls it. */
template <int partner>
__device__ __forceinline__ void tcp_step_sums(const float (&sums)[TCP_PAIR_SUMS], bool writes, float *step)
{
#pragma unroll
	for (int t = 0; t < TC_MOE_QUAD_LANES; t++) {
		const float high = __shfl_down_sync(TC_MOE_FULL_MASK, sums[t], partner),
			    low = __shfl_down_sync(TC_MOE_FULL_MASK, sums[TC_MOE_QUAD_LANES + t], partner);
		if (writes)
			step[t] = __fadd_rn(__fadd_rn(sums[t], high), __fadd_rn(sums[TC_MOE_QUAD_LANES + t], low));
	}
}
/* The row's residual from its steps' values: lane t < 4 sums column t in increasing k, lanes 0-3 add as the GEMM's
 * butterfly, lane 0 stores; every lane of the warp calls it. */
template <int steps>
__device__ __forceinline__ void tcp_row_residual(const float (*step_sums)[TC_MOE_QUAD_LANES], int lane, float *residual)
{
	constexpr int steps_ahead = TCP_RESIDUAL_AHEAD;
	float sum = 0.0f;
	if (lane < TC_MOE_QUAD_LANES) {
#pragma unroll steps_ahead
		for (int step = 0; step < steps; step++)
			sum = __fadd_rn(sum, step_sums[step][lane]);
	}
#pragma unroll
	for (int distance = 1; distance < TC_MOE_QUAD_LANES; distance <<= 1)
		sum = __fadd_rn(sum, __shfl_xor_sync(TC_MOE_FULL_MASK, sum, distance));
	if (lane == 0)
		*residual = __fmul_rn(TC_MOE_FITQ_CENTRE_RESIDUAL, sum);
}

/* ---- 1. gate/up operand: one block a task (sorted position, projection), warp w spans 2 w and 2 w + 1 ---- */
/* Eight consecutive columns' x * suh (FP32, exact) */
__device__ __forceinline__ void tcp_signed_input(const __nv_bfloat16 *row,
						 const __half *suh, bool vector,
						 int column, float *value)
{
	float inputs[TCP_VECTOR_VALUES], scales[TCP_VECTOR_VALUES];
	tcp_load8(row + column, vector, inputs);
	tcp_load8(suh + column, vector, scales);
#pragma unroll
	for (int index = 0; index < TCP_VECTOR_VALUES; index++)
		value[index] = __fmul_rn(inputs[index], scales[index]);
}
/* Those columns' inputs of the operand's H128: x * suh, or under a wide input rotation (TC_MOE_INPUT_ROTATION) the H8
 * over the rotation block's H128 blocks, in FP32 in tc_moe_input's pairs */
__device__ __forceinline__ void tcp_input_values(const __nv_bfloat16 *row,
						 const __half *suh, bool vector,
						 int column, float *value)
{
	if constexpr (TC_MOE_INPUT_BLOCKS == 1) {
		tcp_signed_input(row, suh, vector, column, value);
	} else {
		const int own = column / TC_MOE_TRANSFORM % TC_MOE_INPUT_BLOCKS;
		float term[TC_MOE_INPUT_BLOCKS][TCP_VECTOR_VALUES];
#pragma unroll
		for (int block = 0; block < TC_MOE_INPUT_BLOCKS; block++)
			tcp_signed_input(row, suh, vector,
					 column + (block - own) *
							  TC_MOE_TRANSFORM,
					 term[block]);
#pragma unroll
		for (int distance = 1; distance < TC_MOE_INPUT_BLOCKS;
		     distance <<= 1) {
			const float sign = (own & distance) != 0 ? -1.0f : 1.0f;
#pragma unroll
			for (int block = 0; block < TC_MOE_INPUT_BLOCKS;
			     block += distance + distance)
#pragma unroll
				for (int index = 0; index < TCP_VECTOR_VALUES;
				     index++)
					term[block][index] = __fmaf_rn(
						sign,
						term[block + distance][index],
						term[block][index]);
		}
#pragma unroll
		for (int index = 0; index < TCP_VECTOR_VALUES; index++)
			value[index] = term[0][index];
	}
}
template <int hidden>
__device__ __forceinline__ void
tcp_input_span(const __nv_bfloat16 *row, const __half *suh, bool vector,
	       int span, int lane_column, int lane,
	       float (&value)[TCP_GROUP_VALUES])
{
	static_assert(hidden % TC_MOE_INPUT_ROTATION == 0,
		      "the rotation's blocks tile the hidden row");
#pragma unroll
	for (int half = 0; half < TCP_BLOCK_HALVES; half++)
		tcp_input_values(row, suh, vector,
				 TCP_SPAN_VALUES * span +
					 TCP_HALF_BLOCK * half + lane_column,
				 &value[TCP_VECTOR_VALUES * half]);
	tcp_hadamard_group(value, lane, TC_MOE_INPUT_SCALE_FLOAT);
}

/* The row's split operand (K halves high, then K halves low) at operand and its 2^-e; fitq_residual: its centre
 * residual too (tcp_row_residual). form I8X2: K bytes q, then K bytes q2 (codebook mul1: the 2 K bytes in
 * tcp_store8_quads' order), its step and residual. Every thread of the block calls it. */
template <int hidden, bool fitq_residual = false, int form = EXL3_TC_FORM_F16,
	  int codebook = EXL3_CODEBOOK_FITQ>
__device__ __forceinline__ void
tcp_operand_row(const __nv_bfloat16 *row, const __half *suh, __half *operand,
		float *unscale, float *residual = nullptr)
{
	constexpr int spans_per_warp = TCP_SPANS_PER_WARP, warps = hidden / TCP_SPAN_VALUES / spans_per_warp;
	__shared__ float warp_peak[warps];
	constexpr bool int8 = form == EXL3_TC_FORM_I8X2;
	__shared__ float step_sums[fitq_residual ? hidden / TC_MOE_TILE : 1][TC_MOE_QUAD_LANES];
	(void)step_sums;
	const int lane = threadIdx.x & TC_MOE_LANE_MASK, warp = threadIdx.x >> TC_MOE_WARP_SHIFT;
	const int lane_column =
		TC_MOE_TRANSFORM * (lane >> TCP_GROUP_SHIFT) + TCP_VECTOR_VALUES * (lane & TCP_GROUP_LANE_MASK);
	const bool vector = tcp_aligned(row) && tcp_aligned(suh);
	float value[spans_per_warp][TCP_GROUP_VALUES];
	float peak = 0.0f;
#pragma unroll
	for (int span = 0; span < spans_per_warp; span++) {
		tcp_input_span<hidden>(row, suh, vector, spans_per_warp * warp + span, lane_column, lane, value[span]);
		peak = fmaxf(peak, tcp_lane_peak(value[span]));
	}
#pragma unroll
	for (int distance = TC_MOE_HALF_WARP; distance >= 1; distance >>= 1)
		peak = fmaxf(peak, __shfl_xor_sync(TC_MOE_FULL_MASK, peak, distance));
	if (lane == 0)
		warp_peak[warp] = peak;
	__syncthreads();
#pragma unroll
	for (int other = 0; other < warps; other++)
		peak = fmaxf(peak, warp_peak[other]);
	__syncthreads(); /* warp_peak is rewritten by the next task */
	if constexpr (int8) {
		const float inverse = tc_moe_int8_inverse(peak);
		int8_t *const bytes = (int8_t *)operand;
		int total = 0;
#pragma unroll
		for (int span = 0; span < spans_per_warp; span++)
#pragma unroll
			for (int half = 0; half < TCP_BLOCK_HALVES; half++) {
				const int column =
					TCP_SPAN_VALUES *
						(spans_per_warp * warp + span) +
					TCP_HALF_BLOCK * half + lane_column;
				const float *const values =
					&value[span][TCP_VECTOR_VALUES * half];
				if constexpr (codebook == EXL3_CODEBOOK_MUL1)
					total += tcp_store8_quads(values,
								  inverse, lane,
								  column,
								  bytes);
				else
					total += tcp_store8_bytes(
						values, inverse, bytes + column,
						bytes + hidden + column);
			}
		total = __reduce_add_sync(TC_MOE_FULL_MASK, total);
		if (lane == 0)
			warp_peak[warp] = __int_as_float(total);
		__syncthreads();
		if (threadIdx.x == 0) {
			total = 0;
#pragma unroll
			for (int other = 0; other < warps; other++)
				total += __float_as_int(warp_peak[other]);
			tcp_store_int8_scales<codebook>(peak, total, unscale,
							residual);
		}
		__syncthreads(); /* warp_peak is rewritten by the next task */
		return;
	}
	const int exponent = tc_moe_exponent(peak);
	const float scale = tcp_power_of_two(exponent);
#pragma unroll
	for (int span = 0; span < spans_per_warp; span++) {
#pragma unroll
		for (int half = 0; half < TCP_BLOCK_HALVES; half++) {
			const int column =
				TCP_SPAN_VALUES * (spans_per_warp * warp + span) + TCP_HALF_BLOCK * half + lane_column;
			float sums[TCP_PAIR_SUMS];
			tcp_store8_split<fitq_residual>(&value[span][TCP_VECTOR_VALUES * half], scale,
							operand + column, operand + hidden + column, sums);
			if constexpr (fitq_residual)
				tcp_step_sums<TCP_STEP_PARTNER>(sums, (lane & TCP_STEP_PARTNER) == 0,
								step_sums[column / TC_MOE_TILE]);
		}
	}
	if (threadIdx.x == 0)
		*unscale = tcp_power_of_two(-exponent);
	if constexpr (fitq_residual) {
		__syncthreads();
		if (warp == 0)
			tcp_row_residual<hidden / TC_MOE_TILE>(step_sums, lane, residual);
		__syncthreads(); /* step_sums is rewritten by the next task */
	}
}

/* ---- 3. down operand: one warp a sorted position ---- */
__device__ __forceinline__ float tcp_down_input(float gate, float up, float gate_svh, float up_svh, float down_suh,
						float limit)
{
	float gated = __fmul_rn(gate, gate_svh), upped = __fmul_rn(up, up_svh);
	if (limit > 0.0f) {
		gated = fminf(gated, limit);
		upped = fminf(fmaxf(upped, -limit), limit);
	}
	const float silu = gated / __fadd_rn(1.0f, expf(-gated));
	return __fmul_rn(__fmul_rn(silu, upped), down_suh);
}

/* The position's gate and up output rows (FP32) become its split down operand row (2 I halves, in place of its gate
 * row) and its 2^-e. Spans of 512 in the lane-group layout, the tail blocks in the warp layout. mixed
 * (--exl3_expert_rotation): a narrow expert (128 narrower) lacks the last tail block, neither loaded (its scales end
 * before it) nor stored, zeros in the peak (a zero never raises a peak of magnitudes): a call's at its width.
 * fitq_residual: the row's centre residual too (tcp_row_residual), in the warp's part of the block's step sums.
 * form I8X2: the split row's place holds I bytes q, then I bytes q2 (codebook mul1: the 2 I bytes in
 * tcp_store8_quads' order); its step and residual. */
template <int intermediate, bool mixed = false, bool fitq_residual = false,
	  int form = EXL3_TC_FORM_F16, int codebook = EXL3_CODEBOOK_FITQ>
__device__ __forceinline__ void
tcp_down_row(float *gate_row, const float *up_row, const __half *gate_svh,
	     const __half *up_svh, const __half *down_suh, float limit,
	     float *unscale, bool narrow = false, float *residual = nullptr)
{
	constexpr int full = intermediate / TCP_SPAN_VALUES, tail = (intermediate % TCP_SPAN_VALUES) / TC_MOE_TRANSFORM,
		      tail_base = TCP_SPAN_VALUES * full;
	static_assert(!mixed || tail > 0, "a narrow expert drops the last tail block");
	static_assert(!fitq_residual || !mixed, "FITQ: no expert rotation");
	const bool short_tail = mixed && narrow; /* uniform a warp */
	constexpr int residual_warps = fitq_residual ? TCP_DOWN_WARPS : 1,
		      residual_steps = fitq_residual ? intermediate / TC_MOE_TILE : 1;
	__shared__ float step_sums[residual_warps][residual_steps][TC_MOE_QUAD_LANES];
	float(*const steps)[TC_MOE_QUAD_LANES] = step_sums[fitq_residual ? threadIdx.x >> TC_MOE_WARP_SHIFT : 0];
	(void)steps;
	const int lane = threadIdx.x & TC_MOE_LANE_MASK;
	const int lane_column =
		TC_MOE_TRANSFORM * (lane >> TCP_GROUP_SHIFT) + TCP_VECTOR_VALUES * (lane & TCP_GROUP_LANE_MASK);
	const bool vector = tcp_aligned(gate_svh) && tcp_aligned(up_svh) && tcp_aligned(down_suh);
	float value[full > 0 ? full : 1][TCP_GROUP_VALUES];
#pragma unroll
	for (int span = 0; span < full; span++) {
		float gate[TCP_GROUP_VALUES], up[TCP_GROUP_VALUES];
#pragma unroll
		for (int half = 0; half < TCP_BLOCK_HALVES; half++) {
			tcp_load8(gate_row + TCP_SPAN_VALUES * span + lane_column + TCP_HALF_BLOCK * half,
				  &gate[TCP_VECTOR_VALUES * half]);
			tcp_load8(up_row + TCP_SPAN_VALUES * span + lane_column + TCP_HALF_BLOCK * half,
				  &up[TCP_VECTOR_VALUES * half]);
		}
		tcp_hadamard_group(gate, lane);
		tcp_hadamard_group(up, lane);
#pragma unroll
		for (int half = 0; half < TCP_BLOCK_HALVES; half++) {
			const int column = TCP_SPAN_VALUES * span + lane_column + TCP_HALF_BLOCK * half;
			float gate_scales[TCP_VECTOR_VALUES], up_scales[TCP_VECTOR_VALUES],
				down_scales[TCP_VECTOR_VALUES];
			tcp_load8(gate_svh + column, vector, gate_scales);
			tcp_load8(up_svh + column, vector, up_scales);
			tcp_load8(down_suh + column, vector, down_scales);
#pragma unroll
			for (int index = 0; index < TCP_VECTOR_VALUES; index++)
				value[span][TCP_VECTOR_VALUES * half + index] =
					tcp_down_input(gate[TCP_VECTOR_VALUES * half + index],
						       up[TCP_VECTOR_VALUES * half + index], gate_scales[index],
						       up_scales[index], down_scales[index], limit);
		}
		tcp_hadamard_group(value[span], lane);
	}
	float tail_value[tail > 0 ? tail : 1][TC_MOE_LANE_VALUES];
#pragma unroll
	for (int block = 0; block < tail; block++) {
		if (short_tail && block == tail - 1) {
#pragma unroll
			for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
				tail_value[block][index] = 0.0f;
			continue;
		}
		const int base = tail_base + TC_MOE_TRANSFORM * block;
		float gate[TC_MOE_LANE_VALUES], up[TC_MOE_LANE_VALUES];
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			gate[index] = gate_row[base + lane + TC_MOE_WARP * index];
			up[index] = up_row[base + lane + TC_MOE_WARP * index];
		}
		tcp_hadamard_warp(gate, lane);
		tcp_hadamard_warp(up, lane);
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			const int column = base + lane + TC_MOE_WARP * index;
			tail_value[block][index] = tcp_down_input(
				gate[index], up[index],
				__half2float(gate_svh[column]),
				__half2float(up_svh[column]),
				__half2float(down_suh[column]), limit);
		}
		tcp_hadamard_warp(tail_value[block], lane);
	}
	float peak = 0.0f;
#pragma unroll
	for (int span = 0; span < full; span++)
		peak = fmaxf(peak, tcp_lane_peak(value[span]));
#pragma unroll
	for (int block = 0; block < tail; block++)
		peak = fmaxf(peak, tcp_lane_peak(tail_value[block]));
#pragma unroll
	for (int distance = TC_MOE_HALF_WARP; distance >= 1; distance >>= 1)
		peak = fmaxf(peak, __shfl_xor_sync(TC_MOE_FULL_MASK, peak, distance));
	if constexpr (form == EXL3_TC_FORM_I8X2) {
		static_assert(!mixed && !fitq_residual,
			      "FITQ's I8X2 rows: their own residual");
		const float inverse = tc_moe_int8_inverse(peak);
		int8_t *const bytes = (int8_t *)gate_row;
		int total = 0;
#pragma unroll
		for (int span = 0; span < full; span++)
#pragma unroll
			for (int half = 0; half < TCP_BLOCK_HALVES; half++) {
				const int column = TCP_SPAN_VALUES * span +
						   lane_column +
						   TCP_HALF_BLOCK * half;
				const float *const values =
					&value[span][TCP_VECTOR_VALUES * half];
				if constexpr (codebook == EXL3_CODEBOOK_MUL1)
					total += tcp_store8_quads(values,
								  inverse, lane,
								  column,
								  bytes);
				else
					total += tcp_store8_bytes(
						values, inverse, bytes + column,
						bytes + intermediate + column);
			}
#pragma unroll
		for (int block = 0; block < tail; block++) {
			const int base = tail_base + TC_MOE_TRANSFORM * block;
			int parts[TC_MOE_LANE_VALUES];
			if constexpr (codebook == EXL3_CODEBOOK_MUL1) {
#pragma unroll
				for (int index = 0; index < TC_MOE_LANE_VALUES;
				     index++)
					parts[index] = tcp_store_quad_value(
						tail_value[block][index],
						inverse,
						base + lane +
							TC_MOE_WARP * index,
						bytes);
			} else {
				tc_moe_store_bytes<form, EXL3_TC_LANE_TILES>(
					tail_value[block], lane, base, inverse,
					(__half *)bytes,
					(__half *)(bytes + intermediate),
					parts);
			}
#pragma unroll
			for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
				total += parts[index];
		}
		total = __reduce_add_sync(TC_MOE_FULL_MASK, total);
		if (lane == 0)
			tcp_store_int8_scales<codebook>(peak, total, unscale,
							residual);
		return;
	}
	const int exponent = tc_moe_exponent(peak);
	const float scale = tcp_power_of_two(exponent);
	__half *out = (__half *)gate_row;
#pragma unroll
	for (int span = 0; span < full; span++) {
#pragma unroll
		for (int half = 0; half < TCP_BLOCK_HALVES; half++) {
			const int column = TCP_SPAN_VALUES * span + lane_column + TCP_HALF_BLOCK * half;
			float sums[TCP_PAIR_SUMS];
			tcp_store8_split<fitq_residual>(&value[span][TCP_VECTOR_VALUES * half], scale, out + column,
							out + intermediate + column, sums);
			if constexpr (fitq_residual)
				tcp_step_sums<TCP_STEP_PARTNER>(sums, (lane & TCP_STEP_PARTNER) == 0,
								steps[column / TC_MOE_TILE]);
		}
	}
#pragma unroll
	for (int block = 0; block < tail; block++) {
		if (short_tail && block == tail - 1)
			continue;
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			const int k = tail_base + TC_MOE_TRANSFORM * block + lane + TC_MOE_WARP * index;
			const float scaled = __fmul_rn(tail_value[block][index], scale);
			const __half high = __float2half_rn(scaled);
			const __half low = __float2half_rn(__fsub_rn(scaled, __half2float(high)));
			out[k] = high;
			out[intermediate + k] = low;
			/* a step's lanes j and j + 1 hold its k 2t and 2t + 1 (j = 2t: their pair sums), lanes j + 8
			 * and j + 9 its k 2t + 8 and 2t + 9 */
			if constexpr (fitq_residual) {
				const float high_value = __half2float(high), low_value = __half2float(low);
				const float high_pair = __fadd_rn(
					high_value, __shfl_xor_sync(TC_MOE_FULL_MASK, high_value, TCP_STEP_PARTNER));
				const float low_pair = __fadd_rn(
					low_value, __shfl_xor_sync(TC_MOE_FULL_MASK, low_value, TCP_STEP_PARTNER));
				const float high_k8 =
					__shfl_down_sync(TC_MOE_FULL_MASK, high_pair, TCP_TAIL_STEP_PARTNER);
				const float low_k8 =
					__shfl_down_sync(TC_MOE_FULL_MASK, low_pair, TCP_TAIL_STEP_PARTNER);
				const int j = lane & TCP_TAIL_STEP_MASK;
				if (j < TCP_TAIL_STEP_PARTNER && (j & TCP_STEP_PARTNER) == 0)
					steps[k / TC_MOE_TILE][j / TCP_WORD_VALUES] =
						__fadd_rn(__fadd_rn(high_pair, high_k8), __fadd_rn(low_pair, low_k8));
			}
		}
	}
	if (lane == 0)
		*unscale = tcp_power_of_two(-exponent);
	if constexpr (fitq_residual) {
		__syncwarp();
		tcp_row_residual<intermediate / TC_MOE_TILE>(steps, lane, residual);
		__syncwarp(); /* steps is rewritten by the warp's next position */
	}
}

/* ---- 2 and 4: the expert GEMM of one block item (route tile, projection, column block) ----
 * A stage: the tile's hi/lo operand rows (a row 64 halves in eight 16-byte chunks, chunk c at c ^ (row & 7)) at 0, then
 * the block's adjacent trellis tiles of each k16 step at stage_weights. mixed (--exl3_expert_rotation): a tile's expert
 * is N (gate/up) or K (down) wide or 128 narrower; a narrow gate/up expert's trellis rows hold its own column tiles and
 * its column blocks past its width exit, a narrow down expert runs its own K chunks (the operand rows keep K's layout).
 */
template <int K, int N, int projections, int first_projection,
	  int tiles_per_warp, int bits_x2, bool mixed_widths = false,
	  bool partial_columns = false, bool two_blocks = false,
	  int codebook_of_weights = EXL3_CODEBOOK_MUL1, bool operand_residuals = false>
struct tcp_shape {
	static constexpr int k = K, n = N, projection_count = projections, first = first_projection;
	static constexpr int tpw = tiles_per_warp, bits = bits_x2;
	/* A4NX: the A fragment of the integer values, each output times EXL3_A4NX_SCALE after its 2^-e; FITQ: q - 128,
	 * each row's operand sum times 1.64453125 added before its 2^-e, then times the output's row scale */
	static constexpr int codebook = codebook_of_weights;
	/* FITQ's _rs forms: that residual as the operand launches wrote it (tcp_row_residual), not summed here */
	static constexpr bool residuals = operand_residuals;
	static_assert(!operand_residuals || codebook_of_weights == EXL3_CODEBOOK_FITQ, "FITQ's residuals");
	static constexpr bool mixed = mixed_widths;
	/* two_blocks (--exl3_tcp_two_blocks): the kernel at two blocks a multiprocessor (128 registers), its k16 steps
	 * of a K chunk in a loop rather than unrolled (no spill): each output's MMA and add order unchanged */
	static constexpr bool compact_steps = two_blocks;
	static constexpr int tile_bytes = TCP_TILE_BYTES_A_BITS_X2 * bits_x2;
	static constexpr int block_tiles = TCP_GEMM_WARPS * tiles_per_warp;
	static constexpr int chunks = K / TCP_K_CHUNK;
	static constexpr int column_blocks = N / (TC_MOE_TILE * block_tiles); /* partial_columns: the whole blocks */
	static constexpr int tiles_n = N / TC_MOE_TILE;
	static constexpr int64_t row_halves = (int64_t)projections * TC_MOE_HI_LO_ROWS * K;
	static constexpr int64_t weight_chunk = (int64_t)TCP_K_STEPS * tiles_n * tile_bytes;
	static constexpr uint32_t stage_weights =
		TC_MOE_HI_LO_ROWS * TCP_TILE_ROWS * TCP_K_CHUNK * TC_MOE_HALFWORD_BYTES;
	static constexpr uint32_t stage_bytes = stage_weights + TCP_K_STEPS * block_tiles * tile_bytes;
	static constexpr int shared_bytes = TCP_STAGES * stage_bytes;
	static_assert(K % TCP_K_CHUNK == 0 && (partial_columns || N % (TC_MOE_TILE * block_tiles) == 0) &&
			      chunks >= TCP_STAGES - 1,
		      "GEMM shape");
	static_assert(stage_bytes % TCP_VECTOR_BYTES == 0 && tile_bytes % TCP_VECTOR_BYTES == 0,
		      "16-byte aligned stages and tiles");
	static_assert(!mixed_widths ||
			      (first_projection < TCP_DOWN_PROJECTION ?
				       (N - TC_MOE_TRANSFORM) % (TC_MOE_TILE * block_tiles) == 0 :
						      (K - TC_MOE_TRANSFORM) % TCP_K_CHUNK == 0 &&
							      (K - TC_MOE_TRANSFORM) / TCP_K_CHUNK >= TCP_STAGES - 1),
		      "mixed-width GEMM shape");
};
/* two n16 tiles a warp where the intermediate allows (256-column blocks), one at 640 */
template <int hidden, int intermediate, int bits_x2, int projections, int first,
	  bool mixed = false, bool two_blocks = false,
	  int codebook = EXL3_CODEBOOK_MUL1, bool residuals = false>
using tcp_gate_up_shape =
	tcp_shape<hidden, intermediate, projections, first,
		  (intermediate % TCP_WIDE_BLOCK_COLUMNS == 0 ? TCP_WIDE_TILES :
								1),
		  bits_x2, mixed, false, two_blocks, codebook, residuals>;
template <int hidden, int intermediate, int bits_x2, bool mixed = false,
	  bool two_blocks = false, int codebook = EXL3_CODEBOOK_MUL1,
	  bool residuals = false>
using tcp_down_shape =
	tcp_shape<intermediate, hidden, 1, TCP_DOWN_PROJECTION, TCP_WIDE_TILES,
		  bits_x2, mixed, false, two_blocks, codebook, residuals>;

struct tcp_gemm {
	const int32_t *table;
	int64_t pairs;            /* the route table's capacity */
	int64_t experts;
	int64_t first_tile, end_tile; /* the route tiles the launch takes (a part's: the route table's) */
	const __half *operand;    /* [position][projection][hi, lo][k] */
	const float *unscale;     /* [position][projection] */
	const float *residual;    /* FITQ's _rs forms: [position][projection], the rows' centre residuals */
	float *out;               /* [projection][position][n] */
	int64_t out_projection;   /* FP32 elements between the projections' outputs */
	int lane_stream; /* FITQ: the trellis as exl3_tc_lane_stream_word places it (exl3_tcp_record.lane_stream) */
	/* FITQ: the gate/up operands one a row of the call, not one a (position, projection): operand [row][hi, lo][k]
	 * (exl3_tcp_record.shared_gate_up_rows); unscale and residual as ever */
	bool shared_rows;
};
/* A sorted position's row of the call. */
__device__ __forceinline__ int tcp_row_of(const struct tcp_gemm &p,
					  int64_t position)
{
	return p.table[TCP_TABLE_COUNTS + position] /
	       EXL3_TC_MOE_ROUTES_PER_ROW;
}

template <typename shape>
__device__ __forceinline__ uint32_t tcp_next_stage(uint32_t offset)
{
	return offset + shape::stage_bytes == TCP_STAGES * shape::stage_bytes ? 0u : offset + shape::stage_bytes;
}
__device__ __forceinline__ void tcp_ldmatrix4(uint32_t address, uint32_t (&registers)[TCP_B_MATRICES])
{
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
		     : "=r"(registers[TCP_B_HI_K0]), "=r"(registers[TCP_B_HI_K8]), "=r"(registers[TCP_B_LO_K0]),
		       "=r"(registers[TCP_B_LO_K8])
		     : "r"(address));
}
__device__ __forceinline__ uint32_t tcp_lds32(uint32_t address)
{
	uint32_t value;
	asm volatile("ld.shared.u32 %0, [%1];" : "=r"(value) : "r"(address));
	return value;
}
__device__ __forceinline__ void tcp_copy16(uint32_t destination, const void *source, int source_bytes)
{
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(
			     destination),
		     "l"(source), "r"(source_bytes));
}
__device__ __forceinline__ void tcp_commit()
{
	asm volatile("cp.async.commit_group;");
}
template <int pending> __device__ __forceinline__ void tcp_wait()
{
	asm volatile("cp.async.wait_group %0;" ::"n"(pending));
}
__device__ __forceinline__ void tcp_mma(const uint32_t (&a)[TC_MOE_FRAGMENT_WORDS], uint32_t b0, uint32_t b1,
					const float (&c)[TC_MOE_MMA_RESULTS], float (&d)[TC_MOE_MMA_RESULTS])
{
	asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
	    "{%10, %11, %12, %13};"
	    : "=f"(d[0]), "=f"(d[1]), "=f"(d[TC_MOE_LANE_COLUMNS]), "=f"(d[TC_MOE_LANE_COLUMNS + 1])
	    : "r"(a[TC_MOE_A0]), "r"(a[TC_MOE_A1]), "r"(a[TC_MOE_A2]), "r"(a[TC_MOE_A3]), "r"(b0), "r"(b1), "f"(c[0]),
	      "f"(c[1]), "f"(c[TC_MOE_LANE_COLUMNS]), "f"(c[TC_MOE_LANE_COLUMNS + 1]));
}

/* FITQ at two blocks a multiprocessor: the epilogue's block-uniform state, kept in shared memory across the K loop
 * (tcp_run_tile), not in registers */
struct tcp_epilogue_state {
	const float *row_scales, *unscale, *residual;
	float *out; /* the projection's outputs */
	int column_block, first, rows, projection_index;
};
/* its slot, one a kernel: a function of its own, so that the forms that keep nothing there allocate nothing */
__device__ __forceinline__ struct tcp_epilogue_state *tcp_epilogue_slot()
{
	__shared__ struct tcp_epilogue_state slot;
	return &slot;
}

/* The K loop and epilogue for `groups` 8-row groups of a tile from group first_group: the ldmatrix of group g + 1
 * before the MMAs of group g; each B fragment serves the warp's tiles_per_warp n16 tiles. `load` issues the next
 * chunk's copies. Groups are independent rows, each summed in increasing k: two passes over a tile's groups give the
 * bits of one. FITQ: row_scales, the matrix's [n]. */
template <int groups, int first_group, typename shape, typename load_type>
__device__ __forceinline__ void tcp_run_tile(const struct tcp_gemm &p, uint32_t shared, load_type &load, int rows,
					     int first, int projection_index, int column_block, int tile_chunks,
					     const float *row_scales)
{
	constexpr bool fitq = shape::codebook == EXL3_CODEBOOK_FITQ;
	static_assert(!fitq || !shape::mixed, "FITQ: the base forms");
	constexpr bool sums_rows = fitq && !shape::residuals; /* FITQ without the operand launches' residuals */
	/* FITQ at two blocks: every thread reads the epilogue's tile state back from shared memory after the loop's
	 * barriers (tcp_gemm_body's thread 0 left it there), so that no register holds it across the loop (128
	 * registers, no spill) */
	constexpr bool keeps_state = fitq && shape::compact_steps;
	float row_sums[groups]; /* sums_rows: a lane's part of its operand row's sum (hi + lo) */
	(void)row_sums;
#pragma unroll
	for (int group = 0; group < groups; group++)
		row_sums[group] = 0.0f;
	const int chunks = shape::mixed ? tile_chunks : shape::chunks; /* a mixed down tile's own K chunks */
	constexpr int tpw = shape::tpw;
	typedef tc_moe_ring<shape::bits, shape::codebook> ring;
	const int lane = threadIdx.x & TC_MOE_LANE_MASK, warp = threadIdx.x >> TC_MOE_WARP_SHIFT;
	float sum[tpw][groups][TC_MOE_MMA_RESULTS];
#pragma unroll
	for (int j = 0; j < tpw; j++)
#pragma unroll
		for (int group = 0; group < groups; group++)
#pragma unroll
			for (int index = 0; index < TC_MOE_MMA_RESULTS; index++)
				sum[j][group][index] = 0.0f;
	const float zero[TC_MOE_MMA_RESULTS] = { 0.0f, 0.0f, 0.0f, 0.0f };
	/* ldmatrix source: matrix lane / 8 = (hi k0..7, hi k8..15, lo k0..7, lo k8..15) of rows 8 g + lane % 8; for k16
	 * step s the 16-byte vector 2 s ^ x */
	const int swizzle = ((lane >> TCP_GROUP_SHIFT) & 1) ^ (lane & TCP_ROW_GROUP_MASK);
	const uint32_t b_lane = shared +
				(lane >> TCP_LO_MATRIX_SHIFT) * (TCP_TILE_ROWS * TCP_K_CHUNK * TC_MOE_HALFWORD_BYTES) +
				(lane & TCP_ROW_GROUP_MASK) * (TCP_K_CHUNK * TC_MOE_HALFWORD_BYTES);
	uint32_t word_lane[ring::load_words];
	int shift;
	{
		const tc_moe_window<shape::bits, shape::codebook> window(lane);
		shift = window.shift;
		/* the lane stream: a tile's word w at its place (w + 1) % tile_words in shared memory, as in the
		 * stream */
		static_assert(!fitq || ring::words * TC_MOE_WORD_BYTES == shape::tile_bytes, "a FITQ ring: its tile");
#pragma unroll
		for (int index = 0; index < ring::load_words; index++)
			word_lane[index] = shared + shape::stage_weights + tpw * warp * shape::tile_bytes +
					   TC_MOE_WORD_BYTES * (fitq && p.lane_stream != 0 ?
									(window.word[index] + 1) % ring::words :
									window.word[index]);
	}
#pragma unroll
	for (int stage = 0; stage < TCP_STAGES - 1; stage++) {
		load();
		tcp_commit();
	}
	uint32_t read = 0;
	for (int chunk = 0; chunk < chunks; chunk++) {
		tcp_wait<TCP_STAGES - TC_MOE_RING_OPEN_STAGES>();
		__syncthreads();
		if (chunk + TCP_STAGES - 1 < chunks)
			load();
		tcp_commit();
		auto k16_step = [&](int step) {
			uint32_t a[tpw][TC_MOE_FRAGMENT_WORDS];
#pragma unroll
			for (int j = 0; j < tpw; j++) {
				uint32_t words[ring::load_words];
#pragma unroll
				for (int index = 0; index < ring::load_words; index++)
					words[index] = tcp_lds32(word_lane[index] + read +
								 step * (shape::block_tiles * shape::tile_bytes) +
								 j * shape::tile_bytes);
				if constexpr (shape::codebook ==
					      EXL3_CODEBOOK_A4NX) {
					tc_moe_a4nx_fragment<shape::bits>(
						words, shift,
						tc_moe_a4nx_mask<shape::bits>(
							lane),
						a[j]);
				} else if constexpr (fitq) {
					tc_moe_fitq_fragment<shape::bits>(
						words, shift, lane, a[j]);
				} else {
					tc_moe_fragment<shape::bits>(
						words, shift, a[j]);
				}
			}
			const uint32_t b_source =
				b_lane + read + ((swizzle ^ (TCP_STEP_VECTORS * step)) * TCP_VECTOR_BYTES) +
				first_group * TCP_ROW_GROUP * TCP_K_CHUNK * TC_MOE_HALFWORD_BYTES;
			uint32_t b[TCP_B_BUFFERS][TCP_B_MATRICES];
			tcp_ldmatrix4(b_source, b[0]);
#pragma unroll
			for (int group = 0; group < groups; group++) {
				if (group + 1 < groups)
					tcp_ldmatrix4(b_source + (group + 1) * TCP_ROW_GROUP * TCP_K_CHUNK *
									 TC_MOE_HALFWORD_BYTES,
						      b[(group + 1) & 1]);
				const uint32_t(&fragment)[TCP_B_MATRICES] = b[group & 1];
				if constexpr (sums_rows)
					row_sums[group] = __fadd_rn(
						row_sums[group],
						__fadd_rn(
							tc_moe_half_sum(make_uint2(
								fragment[TCP_B_HI_K0],
								fragment[TCP_B_HI_K8])),
							tc_moe_half_sum(make_uint2(
								fragment[TCP_B_LO_K0],
								fragment[TCP_B_LO_K8]))));
#pragma unroll
				for (int j = 0; j < tpw; j++) {
					float d[TC_MOE_MMA_RESULTS];
					/* the low products seed the high MMA */
					tcp_mma(a[j], fragment[TCP_B_LO_K0], fragment[TCP_B_LO_K8], zero, d);
					tcp_mma(a[j], fragment[TCP_B_HI_K0], fragment[TCP_B_HI_K8], d, d);
#pragma unroll
					for (int index = 0; index < TC_MOE_MMA_RESULTS; index++)
						sum[j][group][index] = __fadd_rn(sum[j][group][index], d[index]);
				}
			}
		};
		if constexpr (shape::compact_steps) {
#pragma unroll 1
			for (int step = 0; step < TCP_K_STEPS; step++)
				k16_step(step);
		} else {
#pragma unroll
			for (int step = 0; step < TCP_K_STEPS; step++)
				k16_step(step);
		}
		read = tcp_next_stage<shape>(read);
	}
	const float *unscale = p.unscale, *residuals = p.residual;
	float *outputs = p.out + projection_index * p.out_projection; /* the projection's */
	if constexpr (keeps_state) {
		const struct tcp_epilogue_state state = *tcp_epilogue_slot();
		row_scales = state.row_scales;
		unscale = state.unscale;
		residuals = state.residual;
		outputs = state.out;
		column_block = state.column_block;
		first = state.first;
		rows = state.rows;
		projection_index = state.projection_index;
	}
	/* lane holds output columns 16 tile + lane / 4 (+ 8) of rows 8 g + 2 (lane % 4) (+ 1) */
	const int quad = lane & TC_MOE_QUAD_MASK;
	/* sums_rows: each operand row's sum from its four lanes (lane 4 r + t: row r of the group) */
	if constexpr (sums_rows) {
#pragma unroll
		for (int group = 0; group < groups; group++)
#pragma unroll
			for (int distance = 1; distance < TC_MOE_QUAD_LANES; distance <<= 1)
				row_sums[group] = __fadd_rn(row_sums[group],
							    __shfl_xor_sync(TC_MOE_FULL_MASK, row_sums[group],
									    distance));
	}
#pragma unroll
	for (int j = 0; j < tpw; j++) {
		const int column = (column_block * shape::block_tiles + tpw * warp + j) * TC_MOE_TILE +
				   (lane >> TC_MOE_COLUMN_SHIFT);
#pragma unroll
		for (int group = 0; group < groups; group++) {
#pragma unroll
			for (int pair = 0; pair < TC_MOE_LANE_COLUMNS; pair++) {
				const int row =
					TCP_ROW_GROUP * (first_group + group) + TC_MOE_LANE_COLUMNS * quad + pair;
				float residual = 0.0f; /* FITQ: the centre's residual times the row's sum */
				(void)residual;
				if constexpr (sums_rows)
					residual = __fmul_rn(TC_MOE_FITQ_CENTRE_RESIDUAL,
							     __shfl_sync(TC_MOE_FULL_MASK, row_sums[group],
									 (TC_MOE_LANE_COLUMNS * quad + pair)
										 << TC_MOE_COLUMN_SHIFT));
				if (row < rows) {
					const int64_t position = first + row;
					const float scale =
						unscale[position * shape::projection_count + projection_index];
					float *out = outputs + position * shape::n + column;
					/* each store as mul1's code has it (4823caa8's instructions), A4NX's times its
					 * scale */
					if constexpr (fitq) {
						if constexpr (shape::residuals)
							residual = residuals[position * shape::projection_count +
									     projection_index];
						out[0] = __fmul_rn(
							__fmul_rn(__fadd_rn(sum[j][group][pair], residual), scale),
							__ldg(row_scales + column));
						out[TC_MOE_HALF_OUTPUTS] = __fmul_rn(
							__fmul_rn(__fadd_rn(sum[j][group][TC_MOE_LANE_COLUMNS + pair],
									    residual),
								  scale),
							__ldg(row_scales + column + TC_MOE_HALF_OUTPUTS));
					} else if constexpr (shape::codebook ==
						      EXL3_CODEBOOK_A4NX) {
						out[0] = __fmul_rn(
							__fmul_rn(sum[j][group]
								     [pair],
								  scale),
							EXL3_A4NX_SCALE);
						out[TC_MOE_HALF_OUTPUTS] = __fmul_rn(
							__fmul_rn(
								sum[j][group]
								   [TC_MOE_LANE_COLUMNS +
								    pair],
								scale),
							EXL3_A4NX_SCALE);
					} else {
						out[0] = __fmul_rn(
							sum[j][group][pair],
							scale);
						out[TC_MOE_HALF_OUTPUTS] = __fmul_rn(
							sum[j][group]
							   [TC_MOE_LANE_COLUMNS +
							    pair],
							scale);
					}
				}
			}
		}
	}
}

/* One block item: (route tile, projection, column block); trellis(expert, projection) gives the matrix's trellis,
 * width_of(expert) a mixed shape's expert width. */
template <typename shape, typename trellis_type, typename width_type>
__device__ __forceinline__ void tcp_gemm_body(const struct tcp_gemm &p, int64_t tile_index, int projection_index,
					      int column_block, trellis_type trellis_of, width_type width_of);
template <typename shape, typename trellis_type, typename width_type>
__device__ __forceinline__ void tcp_gemm_item(const struct tcp_gemm &p, trellis_type trellis_of, width_type width_of)
{
	const int64_t items = (p.end_tile - p.first_tile) * shape::projection_count * shape::column_blocks;
	const int64_t item = blockIdx.x;
	if (item >= items)
		return;
	const int64_t tile_index = p.first_tile + item / (shape::projection_count * shape::column_blocks);
	const int rest = (int)(item % (shape::projection_count * shape::column_blocks));
	tcp_gemm_body<shape>(p, tile_index, rest / shape::column_blocks, rest % shape::column_blocks, trellis_of,
			     width_of);
}
/* The hybrid form of a width that is no multiple of the two-tile blocks (640): its whole blocks of wide (two tiles a
 * warp, 256 columns) and the rest as one block of narrow (a tile a warp, 128 columns), items (tile, projection, block
 * of the wide_shape's then the narrow one). Each output's K loop is the base form's: the same bits; a tile's operand
 * rows are read three times, not five. */
template <typename wide, typename narrow, typename trellis_type, typename width_type>
__device__ __forceinline__ void tcp_gemm_hybrid_item(const struct tcp_gemm &p, trellis_type trellis_of,
						     width_type width_of)
{
	constexpr int blocks = wide::column_blocks + 1;
	static_assert(wide::n == narrow::n && wide::n - wide::column_blocks * TC_MOE_TILE * wide::block_tiles ==
							   TC_MOE_TILE * narrow::block_tiles,
		      "the narrow block takes the columns behind the wide blocks");
	const int64_t items = (p.end_tile - p.first_tile) * wide::projection_count * blocks;
	const int64_t item = blockIdx.x;
	if (item >= items)
		return;
	const int64_t tile_index = p.first_tile + item / (wide::projection_count * blocks);
	const int rest = (int)(item % (wide::projection_count * blocks));
	const int projection_index = rest / blocks, block = rest % blocks;
	if (block < wide::column_blocks) /* block-uniform: every thread reaches the same barriers */
		tcp_gemm_body<wide>(p, tile_index, projection_index, block, trellis_of, width_of);
	else
		tcp_gemm_body<narrow>(p, tile_index, projection_index,
				      wide::column_blocks * wide::block_tiles / narrow::block_tiles, trellis_of,
				      width_of);
}
template <typename shape, typename trellis_type, typename width_type>
__device__ __forceinline__ void tcp_gemm_body(const struct tcp_gemm &p, int64_t tile_index, int projection_index,
					      int column_block, trellis_type trellis_of, width_type width_of)
{
	extern __shared__ __align__(TCP_VECTOR_BYTES) unsigned char tcp_gemm_shared[];
	const uint32_t shared = (uint32_t)__cvta_generic_to_shared(tcp_gemm_shared);
	const int4 tile = ((const int4 *)(p.table + tcp_tiles_offset(p.pairs)))[tile_index];
	const int rows = tile.z;
	/* mixed: block-uniform exits before any copy or barrier */
	int tiles_n = shape::tiles_n, tile_chunks = shape::chunks;
	if constexpr (shape::mixed) {
		const int width = width_of(tile.x);
		if constexpr (shape::first < TCP_DOWN_PROJECTION) {
			if (column_block * TC_MOE_TILE * shape::block_tiles >= width)
				return;
			tiles_n = width / TC_MOE_TILE;
		} else {
			tile_chunks = width / TCP_K_CHUNK;
		}
	}
	const int64_t weight_chunk = shape::mixed ? (int64_t)TCP_K_STEPS * tiles_n * shape::tile_bytes :
						    shape::weight_chunk;
	const unsigned char *trellis = trellis_of(tile.x, shape::first + projection_index);
	const float *const row_scales = shape::codebook == EXL3_CODEBOOK_FITQ ?
						tc_moe_fitq_row_scales(trellis, shape::k, shape::n, shape::bits) :
						nullptr;
	/* FITQ at two blocks: the tile's epilogue state in shared memory, for tcp_run_tile after its K loop */
	if constexpr (shape::codebook == EXL3_CODEBOOK_FITQ && shape::compact_steps)
		if (threadIdx.x == 0)
			*tcp_epilogue_slot() = tcp_epilogue_state{ row_scales,
								   p.unscale,
								   p.residual,
								   p.out + projection_index * p.out_projection,
								   column_block,
								   tile.y,
								   rows,
								   projection_index };
	const __half *operand = p.operand + (int64_t)tile.y * shape::row_halves +
				(int64_t)projection_index * TC_MOE_HI_LO_ROWS * shape::k;
	/* a stage's cp.async work: operand vectors tid + 256 i (rows r0 and r0 + 32 of both parts), trellis vectors
	 * tid + 256 j of the block's tiles; rows past the tile inside its 8-row groups are zero-filled from row 0 */
	const int tid = threadIdx.x;
	static_assert(TCP_GEMM_THREADS == TCP_COPY_ROWS * TCP_ROW_VECTORS &&
			      TCP_TILE_ROWS == TCP_COPY_PASSES * TCP_COPY_ROWS &&
			      TCP_K_CHUNK == TCP_ROW_VECTORS * TCP_VECTOR_VALUES,
		      "operand copy layout");
	constexpr int step_vectors = shape::block_tiles * shape::tile_bytes / TCP_VECTOR_BYTES;
	constexpr int weight_vectors = TCP_K_STEPS * step_vectors;
	constexpr int weight_copies = (weight_vectors + TCP_GEMM_THREADS - 1) / TCP_GEMM_THREADS;
	const int r0 = tid >> TCP_ROW_VECTOR_SHIFT, chunk_index = tid & TCP_ROW_VECTOR_MASK;
	const int padded_rows = (rows + TCP_ROW_GROUP_MASK) & ~TCP_ROW_GROUP_MASK;
	const bool live0 = r0 < padded_rows, live1 = r0 + TCP_COPY_ROWS < padded_rows;
	const int size0 = r0 < rows ? TCP_VECTOR_BYTES : 0, size1 = r0 + TCP_COPY_ROWS < rows ? TCP_VECTOR_BYTES : 0;
	/* the operand of the tile's row, its projection's or (shared_rows) its call row's */
	const auto operand_of = [&](int row) {
		if constexpr (shape::codebook == EXL3_CODEBOOK_FITQ &&
			      shape::first < TCP_DOWN_PROJECTION)
			if (p.shared_rows)
				return p.operand +
				       (int64_t)tcp_row_of(p, tile.y + row) *
					       TC_MOE_HI_LO_ROWS * shape::k;
		return operand + (int64_t)row * shape::row_halves;
	};
	const __half *source0 = operand_of(r0 < rows ? r0 : 0) +
				chunk_index * TCP_VECTOR_VALUES;
	const __half *source1 =
		operand_of(r0 + TCP_COPY_ROWS < rows ? r0 + TCP_COPY_ROWS : 0) +
		chunk_index * TCP_VECTOR_VALUES;
	const uint32_t b_destination = shared + r0 * (TCP_K_CHUNK * TC_MOE_HALFWORD_BYTES) +
				       (chunk_index ^ (r0 & TCP_ROW_GROUP_MASK)) * TCP_VECTOR_BYTES;
	const bool weight_last_live = tid + (weight_copies - 1) * TCP_GEMM_THREADS < weight_vectors;
	const unsigned char *weight_source[weight_copies];
	/* FITQ's lane stream (p.lane_stream): the column block's stage words one contiguous run of its 8-tile blocks,
	 * each vector to its tile's slot of the natural stage (k16 step, tile) at its chunk's places */
	constexpr bool fitq = shape::codebook == EXL3_CODEBOOK_FITQ;
	constexpr int stream_block_vectors = EXL3_TC_LANE_LANES * shape::tile_bytes / TCP_VECTOR_BYTES;
	static_assert(!fitq || (shape::block_tiles % EXL3_TC_LANE_BLOCK_N_TILES == 0 &&
				TCP_K_STEPS == EXL3_TC_LANE_BAND_K_TILES),
		      "a stage's lane stream: whole blocks of a band");
	const bool stream = fitq && p.lane_stream != 0;
	uint32_t stream_destination[weight_copies];
	(void)stream_destination;
#pragma unroll
	for (int copy = 0; copy < weight_copies; copy++) {
		const int vector = copy + 1 < weight_copies || weight_last_live ? tid + copy * TCP_GEMM_THREADS : tid;
		weight_source[copy] =
			trellis +
			((int64_t)(vector / step_vectors) * tiles_n + (int64_t)column_block * shape::block_tiles) *
				shape::tile_bytes +
			(vector % step_vectors) * TCP_VECTOR_BYTES;
		if constexpr (fitq) {
			const int block = vector / stream_block_vectors, rest = vector % stream_block_vectors;
			const int lane = rest % EXL3_TC_LANE_LANES;
			stream_destination[copy] =
				shared + shape::stage_weights +
				((lane % EXL3_TC_LANE_BAND_K_TILES) * shape::block_tiles +
				 block * EXL3_TC_LANE_BLOCK_N_TILES + lane / EXL3_TC_LANE_BAND_K_TILES) *
					shape::tile_bytes +
				rest / EXL3_TC_LANE_LANES * TCP_VECTOR_BYTES;
			if (stream)
				weight_source[copy] = trellis +
						      (int64_t)column_block * shape::block_tiles * TCP_K_STEPS *
							      shape::tile_bytes +
						      vector * TCP_VECTOR_BYTES;
		}
	}
	const uint32_t weight_destination = shared + shape::stage_weights + tid * TCP_VECTOR_BYTES;
	uint32_t stage = 0;
	auto load = [&]() {
		if (live0) {
			tcp_copy16(b_destination + stage, source0, size0);
			tcp_copy16(b_destination + stage + TCP_STAGE_LO_ROWS, source0 + shape::k, size0);
		}
		if (live1) {
			tcp_copy16(b_destination + stage + TCP_STAGE_SECOND_ROWS, source1, size1);
			tcp_copy16(b_destination + stage + TCP_STAGE_LO_SECOND_ROWS, source1 + shape::k, size1);
		}
#pragma unroll
		for (int copy = 0; copy < weight_copies; copy++) {
			if (copy + 1 < weight_copies || weight_last_live)
				tcp_copy16((stream ? stream_destination[copy] :
						     weight_destination + copy * TCP_GEMM_THREADS * TCP_VECTOR_BYTES) +
						   stage,
					   weight_source[copy], TCP_VECTOR_BYTES);
			weight_source[copy] += weight_chunk;
		}
		source0 += TCP_K_CHUNK;
		source1 += TCP_K_CHUNK;
		stage = tcp_next_stage<shape>(stage);
	};
	const int groups = (rows + TCP_ROW_GROUP_MASK) >> TCP_ROW_GROUP_SHIFT;
	if constexpr (shape::tpw == TCP_WIDE_TILES) {
		/* two tiles a warp keep sum[2][8][4]: a tile of more than 4 groups runs as two passes of at most 4, so
		 * no register spills; the rewind restarts the K pipeline from the tile's first chunk (FITQ at two
		 * blocks: each source stepped back over the pass's chunks, each loaded once; no first source kept) */
		constexpr bool steps_back = fitq && shape::compact_steps;
		const __half *const source0_first = source0, *const source1_first = source1;
		const unsigned char *weight_first[weight_copies];
#pragma unroll
		for (int copy = 0; copy < weight_copies; copy++)
			weight_first[copy] = weight_source[copy];
		auto rewind = [&]() {
			tcp_wait<0>();
			__syncthreads();
			source0 = steps_back ? source0 - shape::chunks * TCP_K_CHUNK : source0_first;
			source1 = steps_back ? source1 - shape::chunks * TCP_K_CHUNK : source1_first;
#pragma unroll
			for (int copy = 0; copy < weight_copies; copy++)
				weight_source[copy] = steps_back ? weight_source[copy] - shape::chunks * weight_chunk :
								   weight_first[copy];
			stage = 0;
		};
		switch (groups) {
#define TCP_GROUPS(count)                                                                                    \
	case count:                                                                                          \
		tcp_run_tile<count, 0, shape>(p, shared, load, rows, tile.y, projection_index, column_block, \
					      tile_chunks, row_scales);                                      \
		break;
			TCP_GROUPS(TCP_ONE_GROUP) TCP_GROUPS(TCP_TWO_GROUPS) TCP_GROUPS(TCP_THREE_GROUPS)
			TCP_GROUPS(TCP_FOUR_GROUPS)
#undef TCP_GROUPS
#define TCP_GROUPS(count)                                                                                              \
	case count:                                                                                                    \
		tcp_run_tile<TCP_PASS_GROUPS, 0, shape>(p, shared, load, rows, tile.y, projection_index, column_block, \
							tile_chunks, row_scales);                                      \
		rewind();                                                                                              \
		tcp_run_tile<count - TCP_PASS_GROUPS, TCP_PASS_GROUPS, shape>(p, shared, load, rows, tile.y,           \
							projection_index, column_block, tile_chunks, row_scales);      \
		break;
			TCP_GROUPS(TCP_FIVE_GROUPS) TCP_GROUPS(TCP_SIX_GROUPS) TCP_GROUPS(TCP_SEVEN_GROUPS)
			TCP_GROUPS(TCP_EIGHT_GROUPS)
#undef TCP_GROUPS
		default:
			break;
		}
	} else {
		switch (groups) {
#define TCP_GROUPS(count)                                                                                    \
	case count:                                                                                          \
		tcp_run_tile<count, 0, shape>(p, shared, load, rows, tile.y, projection_index, column_block, \
					      tile_chunks, row_scales);                                      \
		break;
			TCP_GROUPS(TCP_ONE_GROUP) TCP_GROUPS(TCP_TWO_GROUPS) TCP_GROUPS(TCP_THREE_GROUPS)
			TCP_GROUPS(TCP_FOUR_GROUPS) TCP_GROUPS(TCP_FIVE_GROUPS) TCP_GROUPS(TCP_SIX_GROUPS)
			TCP_GROUPS(TCP_SEVEN_GROUPS) TCP_GROUPS(TCP_EIGHT_GROUPS)
#undef TCP_GROUPS
		default:
			break;
		}
	}
}

/* ---- combine: one warp a (row, 512-column span); the routes' weighted products in FP64, route order ---- */
__device__ __forceinline__ void tcp_store8(__nv_bfloat16 *out, bool vector, const float *sum)
{
	if (vector) {
		uint32_t words[TCP_VECTOR_WORDS];
#pragma unroll
		for (int word = 0; word < TCP_VECTOR_WORDS; word++)
			words[word] =
				(uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(sum[TCP_WORD_VALUES * word])) |
				((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(sum[TCP_WORD_VALUES * word + 1]))
				 << TC_MOE_HALFWORD_BITS);
		*(uint4 *)out = make_uint4(words[TCP_X], words[TCP_Y], words[TCP_Z], words[TCP_W]);
	} else {
#pragma unroll
		for (int index = 0; index < TCP_VECTOR_VALUES; index++)
			out[index] = __float2bfloat16_rn(sum[index]);
	}
}
__device__ __forceinline__ void tcp_store8(float *out, bool vector, const float *sum)
{
	if (vector) {
		*(float4 *)out = make_float4(sum[TCP_X], sum[TCP_Y], sum[TCP_Z], sum[TCP_W]);
		*(float4 *)(out + TCP_VECTOR_WORDS) =
			make_float4(sum[TCP_VECTOR_WORDS + TCP_X], sum[TCP_VECTOR_WORDS + TCP_Y],
				    sum[TCP_VECTOR_WORDS + TCP_Z], sum[TCP_VECTOR_WORDS + TCP_W]);
	} else {
#pragma unroll
		for (int index = 0; index < TCP_VECTOR_VALUES; index++)
			out[index] = sum[index];
	}
}
/* route_of(row, route, &position, &svh, &weight): the route's sorted position (-1: none), down svh and weight. */
template <int hidden, typename out_type, typename route_type>
__device__ __forceinline__ void tcp_combine_task(const float *down, int64_t rows, int routes, route_type route_of,
						 out_type *out)
{
	constexpr int spans = hidden / TCP_SPAN_VALUES;
	const int lane = threadIdx.x & TC_MOE_LANE_MASK;
	const int lane_column =
		TC_MOE_TRANSFORM * (lane >> TCP_GROUP_SHIFT) + TCP_VECTOR_VALUES * (lane & TCP_GROUP_LANE_MASK);
	const bool out_vector = tcp_aligned(out);
	const int64_t task = (int64_t)blockIdx.x * TCP_OPERAND_WARPS + (threadIdx.x >> TC_MOE_WARP_SHIFT);
	if (task >= rows * spans)
		return;
	const int64_t row = task / spans;
	const int base = (int)(task % spans) * TCP_SPAN_VALUES + lane_column;
	double sum[TCP_GROUP_VALUES];
#pragma unroll
	for (int index = 0; index < TCP_GROUP_VALUES; index++)
		sum[index] = 0.0;
	for (int route = 0; route < routes; route++) {
		int position;
		const __half *svh;
		double weight;
		if (!route_of(row, route, &position, &svh, &weight))
			continue;
		const bool vector = tcp_aligned(svh);
		const float *source = down + (int64_t)position * hidden + base;
		float value[TCP_GROUP_VALUES];
		tcp_load8(source, value);
		tcp_load8(source + TCP_HALF_BLOCK, value + TCP_VECTOR_VALUES);
		tcp_hadamard_group(value, lane);
#pragma unroll
		for (int half = 0; half < TCP_BLOCK_HALVES; half++) {
			float scale[TCP_VECTOR_VALUES];
			tcp_load8(svh + base + TCP_HALF_BLOCK * half, vector, scale);
#pragma unroll
			for (int index = 0; index < TCP_VECTOR_VALUES; index++) {
				const double product = __fmul_rn(value[TCP_VECTOR_VALUES * half + index], scale[index]);
				sum[TCP_VECTOR_VALUES * half + index] =
					fma(product, weight, sum[TCP_VECTOR_VALUES * half + index]);
			}
		}
	}
	float rounded[TCP_GROUP_VALUES];
#pragma unroll
	for (int index = 0; index < TCP_GROUP_VALUES; index++)
		rounded[index] = __double2float_rn(sum[index]);
	out_type *destination = out + row * hidden + base;
	tcp_store8(destination, out_vector, rounded);
	tcp_store8(destination + TCP_HALF_BLOCK, out_vector, rounded + TCP_VECTOR_VALUES);
}

#endif
