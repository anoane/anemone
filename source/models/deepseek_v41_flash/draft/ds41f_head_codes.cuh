/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_head_codes.cuh: what the kernels on the head's codes share (ds41f_draft_head.cu, ds41f_head_screen.cu): the
 * loads, the instruction m16n8k16 on bfloat16 (kernel_mma_common.cuh's lanes), the vectors' sums by it, which a code's
 * offset needs, and the sums over a warp's lanes. Device code only.
 */
#ifndef DS41F_HEAD_CODES_CUH
#define DS41F_HEAD_CODES_CUH

#include "engine/library/sampling/kernel_sampler.cuh"

#include "ds41f_draft_head_records.h"

#define DS41F_HEAD_WARPS (DS41F_DRAFT_HEAD_THREADS / THREADS_PER_WARP)
#define DS41F_UPPER_WORDS 2 /* the third and the fourth word of a load */
#define DS41F_HEAD_LANES 0xFFFFFFFFu
#define DS41F_PAIR_DISTANCE \
	2 /* from a lane to its like in the group's other pair */
#define DS41F_LANE_PLACE_MASK (LANES_PER_LANE_GROUP - 1u)
#define DS41F_LANE_GROUP_SHIFT 2u
#define DS41F_VALUES_PER_UINT4 8u /* bfloat16 */
#define DS41F_VALUES_PER_WORD 2u
#define DS41F_LOW_HALF_MASK 0xFFFFu
#define DS41F_WORDS_PER_UINT4 4u
#define DS41F_VECTOR_LOADS_PER_LANE \
	2u /* 16-byte loads of a vector for one load of codes */
#define DS41F_VECTOR_LOADS_PER_CODE_LOAD \
	(DS41F_DRAFT_CODE_LOAD_INPUTS / DS41F_VALUES_PER_UINT4)
#define DS41F_CODE_ONES \
	0x3F803F80u /* the value 1 in both bfloat16 of a register */

__device__ static __forceinline__ uint4 codes_load(const uint4 *source)
{
	uint4 value;
	asm volatile(
		"ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
		: "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
		: "l"(source));
	return value;
}

__device__ static __forceinline__ void head_mma(float (&d)[ELEMENTS_PER_LANE],
						uint32_t a0, uint32_t a1,
						uint32_t a2, uint32_t a3,
						uint32_t b0, uint32_t b1)
{
	asm volatile(
		"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
		"{%0,%1,%2,%3};"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[COLUMNS_PER_LANE]),
		  "+f"(d[COLUMNS_PER_LANE + 1u])
		: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/* The vectors' sums by the same steps: element c of every output is column 2 t + c's. */
__device__ static __forceinline__ void
vector_sums(float (&sums)[ELEMENTS_PER_LANE], uint4 first, uint4 second)
{
	const uint32_t ones = DS41F_CODE_ONES;
	head_mma(sums, ones, ones, ones, ones, first.x, first.y);
	head_mma(sums, ones, ones, ones, ones, first.z, first.w);
	head_mma(sums, ones, ones, ones, ones, second.x, second.y);
	head_mma(sums, ones, ones, ones, ones, second.z, second.w);
}

__device__ static __forceinline__ void
values_unpack(uint4 load, float (&values)[DS41F_VALUES_PER_UINT4])
{
	const uint32_t words[DS41F_WORDS_PER_UINT4] = { load.x, load.y, load.z,
							load.w };
#pragma unroll
	for (uint32_t value = 0; value < DS41F_VALUES_PER_UINT4; value++) {
		const uint32_t word = words[value / DS41F_VALUES_PER_WORD];
		values[value] = linear_bfloat16_value(
			value % DS41F_VALUES_PER_WORD == 0 ?
				word & DS41F_LOW_HALF_MASK :
				word >> BITS_PER_HALF);
	}
}

/* The sum of a value over the four lanes of a lane group. */
__device__ static __forceinline__ float group_sum(float value)
{
	value = value + __shfl_xor_sync(DS41F_HEAD_LANES, value, 1);
	return value +
	       __shfl_xor_sync(DS41F_HEAD_LANES, value, DS41F_PAIR_DISTANCE);
}

__device__ static __forceinline__ float warp_sum(float value)
{
#pragma unroll
	for (uint32_t distance = THREADS_PER_WARP >> 1u; distance != 0;
	     distance >>= 1u)
		value = value +
			__shfl_xor_sync(DS41F_HEAD_LANES, value, (int)distance);
	return value;
}

#endif
