/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_fitq2_dense_local.cuh: gate and up in one launch for a step of up to eight rows, every code from fq2 on, every
 * bit of their two products (kernel_fitq2_dense_fast.cuh).
 *
 * Contract:
 *   - Grid [outputs / 128][parts][2 matrices]. The rows' unit is the norm's own, so that a part makes the codes of its
 *     blocks in the shared memory and centres its sums without the rest of the row: no launch of operands before it.
 *   - The counters are zero before the launch and behind it: the last part of a tile wraps its counter.
 */
#ifndef KERNEL_FITQ2_DENSE_LOCAL_CUH
#define KERNEL_FITQ2_DENSE_LOCAL_CUH

#include "engine/library/fitq2/kernel_fitq2_dense_fast.cuh"

#define DENSE_LOCAL_WARPS (FITQ2_DENSE_THREADS / FITQ2_WARP)
/* the blocks a multiprocessor's registers are shared among: fq6's words take more of them */
#define DENSE_LOCAL_RESIDENT 4
#define DENSE_LOCAL_RESIDENT_FQ6 3
#define DENSE_LOCAL_RESIDENT_OF(code) \
	((code) == FITQ2_FQ6 ? DENSE_LOCAL_RESIDENT_FQ6 : DENSE_LOCAL_RESIDENT)

/* The part's codes, where the products look for staged ones, its quanta, and bias, each block's sum x quantum: a warp a
 * block and row, the rows beyond the call's zero */
__device__ __forceinline__ void
dense_local_operands(const struct dense_part &part, int32_t *bias)
{
	const struct fitq2_dense_record &record = part.record;
	const uint32_t lane = threadIdx.x % FITQ2_WARP;
	constexpr uint32_t half_lanes = FITQ2_WARP / FITQ2_TILES_A_LANE;
#pragma unroll 1
	for (uint32_t item = threadIdx.x / FITQ2_WARP;
	     item < part.block_count * FITQ2_GROUP_ROWS;
	     item += DENSE_LOCAL_WARPS) {
		const uint32_t block = item % part.block_count,
			       row = item / part.block_count;
		uint32_t codes = 0;
		int32_t sum = 0, quantum = 0;
		if (row < part.count) {
			const uint32_t first =
				(part.first_block + block) * FITQ2_BLOCK +
				lane * FITQ2_LANE_VALUES;
			const ushort4 stored =
				((const ushort4 *)(part.arena +
						   record.values_offset))
					[(row * record.inputs + first) /
					 FITQ2_LANE_VALUES];
			float values[FITQ2_LANE_VALUES] = {
				linear_bfloat16_value(stored.x),
				linear_bfloat16_value(stored.y),
				linear_bfloat16_value(stored.z),
				linear_bfloat16_value(stored.w)
			};
			uint32_t signs[FITQ2_LANE_VALUES];
			fitq2_lane_signs(part.arena + record.input_signs_offset,
					 first, signs);
#pragma unroll
			for (uint32_t own = 0; own < FITQ2_LANE_VALUES; own++)
				values[own] =
					fitq2_signed(values[own], signs[own]);
			fitq2_warp_transform(values);
			const float step = fitq2_warp_codes(
				values, record.step_floor, &codes, &sum);
			quantum = fitq2_quantum(step, record.step_floor);
		}
		((uint32_t *)part.staged)[((block * FITQ2_TILES_A_LANE +
					    lane / half_lanes) *
						   FITQ2_GROUP_ROWS +
					   row) * half_lanes +
					  lane % half_lanes] = codes;
		if (lane == 0) {
			part.quanta[block * FITQ2_GROUP_ROWS + row] = quantum;
			bias[block * FITQ2_GROUP_ROWS + row] = sum * quantum;
		}
	}
	__syncthreads();
}

template <uint32_t code>
__device__ __forceinline__ void
dense_pair_block(const struct fitq2_dense_pair_record &pair,
		 unsigned char *arena, char *shared)
{
	const struct fitq2_dense_record record =
		fitq2_dense_pair_matrix(&pair, blockIdx.z);
	const uint32_t first = blockIdx.y * record.part_blocks,
		       count = min(record.inputs / FITQ2_BLOCK - first,
				   record.part_blocks),
		       entries = record.part_blocks * FITQ2_GROUP_ROWS;
	int32_t *const bias =
		(int32_t *)(shared +
			    fitq2_dense_local_bytes(record.part_blocks)) -
		entries;
	const struct dense_workspace w = {
		.counters = (uint32_t *)(arena + pair.counters_offset) +
			    blockIdx.z * gridDim.x,
		.sums = arena + record.workspace_offset
	};
	const struct dense_part part = {
		record,		w, arena, (uint4 *)shared,  (float4 *)shared,
		bias - entries, 0, 0,	  record.row_count, first,
		count
	};
	dense_local_operands(part, bias);
	struct dense_sums<code, FITQ2_DENSE_ROWS_8, int64_t, true> own;
	own.add(part);
	int64_t correction[FITQ2_COLUMNS] = {};
	const uint32_t column = threadIdx.x % FITQ2_LANE_TILES * FITQ2_COLUMNS;
#pragma unroll 1
	for (uint32_t block = 0; block < count; block++)
#pragma unroll
		for (uint32_t low = 0; low < FITQ2_COLUMNS; low++)
			correction[low] +=
				bias[block * FITQ2_GROUP_ROWS + column + low];
#pragma unroll
	for (uint32_t outputs = 0; outputs < fitq2_chunk_code<code>::pairs;
	     outputs++)
#pragma unroll
		for (uint32_t at = 0; at < FITQ2_SUMS; at++) {
			int64_t &sum = own.sums[0][outputs][at];
			sum = FITQ2_TWICE * sum -
			      (int64_t)record.centre_x2 *
				      correction[at % FITQ2_COLUMNS];
		}
	if (!own.meet(part))
		return;
	own.put(part);
	dense_rows_put(part);
}

#define DENSE_PAIR_KERNEL(name, code)                               \
	extern "C" __global__ void __launch_bounds__(               \
		FITQ2_DENSE_THREADS, DENSE_LOCAL_RESIDENT_OF(code)) \
		fitq2_dense_##name##_pair(                          \
			struct fitq2_dense_pair_record record,      \
			unsigned char *arena)                       \
	{                                                           \
		extern __shared__ __align__(                        \
			FITQ2_DENSE_VALUE_BYTES) char shared[];     \
		dense_pair_block<code>(record, arena, shared);      \
	}

#endif
