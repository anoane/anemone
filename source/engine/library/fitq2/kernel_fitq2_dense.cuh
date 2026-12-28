/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_fitq2_dense.cuh: what the plain and the fast launches of a dense FITQ 2.0 matrix share
 * (fitq2_dense_records.h): where the workspace's parts are, and the end of a row's 128 outputs. Made of the parts of
 * the experts' kernels.
 */
#ifndef KERNEL_FITQ2_DENSE_CUH
#define KERNEL_FITQ2_DENSE_CUH

#define FITQ2_MOE_PARTS_ALONE
/* what the parts of the experts' tables ask for; no launch here has a hidden width or routes of its own */
#define FITQ2_MOE_HIDDEN 1024u
#define FITQ2_MOE_ROUTES 1u
#include "engine/library/fitq2/fitq2_dense_records.h"
#include "engine/library/fitq2/kernel_fitq2_moe.cuh"

static_assert(FITQ2_DENSE_BLOCK == FITQ2_BLOCK &&
		      FITQ2_DENSE_MOST_INPUTS == FITQ2_MOST_INPUTS,
	      "the records' numbers are the arithmetic's");

struct dense_workspace {
	int8_t *codes;
	int32_t *quanta;
	int64_t *corrections;
	float *units;
	uint32_t *is_short;
	uint32_t *counters; /* where parts meet: fitq2_dense_counter_bytes */
	unsigned char *sums;
};
__device__ __forceinline__ struct dense_workspace
workspace_of(const struct fitq2_dense_record &record, unsigned char *arena)
{
	const auto part = [&](uint32_t which) {
		return arena + record.workspace_offset +
		       fitq2_dense_part_offset(which,
					       (uint64_t)record.segment_count *
						       record.row_count,
					       record.inputs);
	};
	return { (int8_t *)part(FITQ2_DENSE_CODES),
		 (int32_t *)part(FITQ2_DENSE_QUANTA),
		 (int64_t *)part(FITQ2_DENSE_CORRECTIONS),
		 (float *)part(FITQ2_DENSE_UNITS),
		 (uint32_t *)part(FITQ2_DENSE_SHORT),
		 (uint32_t *)part(FITQ2_DENSE_PARTS),
		 part(FITQ2_DENSE_PARTS) +
			 fitq2_dense_counter_bytes(record.counter_count) };
}

/* A row's outputs `first` to first + 127, a warp's: values, the scaled sums, four a lane; turned back and signed unless
 * the matrix is not rotated, and rounded to its type */
__device__ __forceinline__ void
dense_row_put(const struct fitq2_dense_record &record, unsigned char *arena,
	      uint32_t row, uint32_t first_output,
	      float (&values)[FITQ2_LANE_VALUES])
{
	const uint32_t first =
		first_output + threadIdx.x % FITQ2_WARP * FITQ2_LANE_VALUES;
	if ((record.flags & FITQ2_DENSE_UNROTATED) == 0) {
		uint32_t signs[FITQ2_LANE_VALUES];
		fitq2_lane_signs(arena + record.output_signs_offset, first,
				 signs);
		fitq2_warp_transform(values);
#pragma unroll
		for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
			values[at] = fitq2_signed(values[at], signs[at]);
	}
	const uint64_t at =
		((uint64_t)row * record.outputs + first) / FITQ2_LANE_VALUES;
	if ((record.flags & FITQ2_DENSE_FLOAT32) != 0)
		((float4 *)(arena + record.output_offset))[at] = {
			values[FITQ2_X], values[FITQ2_Y], values[FITQ2_Z],
			values[FITQ2_W]
		};
	else
		((ushort4 *)(arena + record.output_offset))[at] = {
			(uint16_t)linear_bfloat16_bits(values[FITQ2_X]),
			(uint16_t)linear_bfloat16_bits(values[FITQ2_Y]),
			(uint16_t)linear_bfloat16_bits(values[FITQ2_Z]),
			(uint16_t)linear_bfloat16_bits(values[FITQ2_W])
		};
}

#endif
