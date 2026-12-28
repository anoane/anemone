/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The Engram gate arithmetic, shared by ordinary and image-masked entry points. Device code only. */
#ifndef DS41F_ENGRAM_GATE_CUH
#define DS41F_ENGRAM_GATE_CUH
#include "ds41f_engram_rows_records.h"
#include "engine/library/kernel_mma_common.cuh"

#define DS41F_GATE_WARPS (DS41F_ENGRAM_ROWS_GATE_THREADS / THREADS_PER_WARP)
#define DS41F_VALUES_PER_THREAD (DS41F_HIDDEN / DS41F_ENGRAM_ROWS_GATE_THREADS)
#define DS41F_EVERY_LANE 0xFFFFFFFFu
#define DS41F_INVERSE_HIDDEN \
	(1.0f / (float)DS41F_HIDDEN) /* the reference's mean multiplies by it */
#define DS41F_DOT_SCALE \
	((float)(1.0 /  \
		 sqrt((double)DS41F_HIDDEN))) /* model.py:360: dim**-0.5, the same double */
#define DS41F_SMALLEST_MAGNITUDE \
	((float)1.0e-6) /* model.py:341 clamp_value, as the reference's float32 */

enum ds41f_gate_sum {
	DS41F_STREAM_SQUARES,
	DS41F_KEY_SQUARES,
	DS41F_DOT,
	DS41F_SUM_COUNT
};

/* The gate of a stream of one row, and its values as they were read (values t + i threads of thread t). Every thread
 * returns the same gate. */
__device__ static __forceinline__ float
engram_stream_gate(const uint16_t *key, const uint16_t *query_weight,
		   const uint16_t *key_weight, const uint16_t *stream,
		   float (&values)[DS41F_VALUES_PER_THREAD])
{
	__shared__ float warp_sums[DS41F_SUM_COUNT][DS41F_GATE_WARPS];
	float sums[DS41F_SUM_COUNT] = { 0.0f, 0.0f, 0.0f };
#pragma unroll
	for (uint32_t step = 0; step < DS41F_VALUES_PER_THREAD; step++) {
		const uint32_t index =
			step * DS41F_ENGRAM_ROWS_GATE_THREADS + threadIdx.x;
		const float key_value = linear_bfloat16_value(key[index]);
		const float weight =
			linear_bfloat16_value(query_weight[index]) *
			linear_bfloat16_value(key_weight[index]);
		values[step] = linear_bfloat16_value(stream[index]);
		sums[DS41F_STREAM_SQUARES] += values[step] * values[step];
		sums[DS41F_KEY_SQUARES] += key_value * key_value;
		sums[DS41F_DOT] += values[step] * weight * key_value;
	}
#pragma unroll
	for (uint32_t sum = 0; sum < DS41F_SUM_COUNT; sum++) {
		for (uint32_t distance = THREADS_PER_WARP >> 1u; distance != 0;
		     distance >>= 1u) {
			sums[sum] += __shfl_xor_sync(DS41F_EVERY_LANE,
						     sums[sum], (int)distance);
		}
		if (threadIdx.x % THREADS_PER_WARP == 0) {
			warp_sums[sum][threadIdx.x / THREADS_PER_WARP] =
				sums[sum];
		}
	}
	__syncthreads();
#pragma unroll
	for (uint32_t sum = 0; sum < DS41F_SUM_COUNT; sum++) {
		sums[sum] = 0.0f;
		for (uint32_t warp = 0; warp < DS41F_GATE_WARPS; warp++) {
			sums[sum] += warp_sums[sum][warp];
		}
	}
	const float rstd =
		rsqrtf(sums[DS41F_STREAM_SQUARES] * DS41F_INVERSE_HIDDEN +
		       DS41F_NORM_EPSILON) *
		rsqrtf(sums[DS41F_KEY_SQUARES] * DS41F_INVERSE_HIDDEN +
		       DS41F_NORM_EPSILON);
	const float dot = sums[DS41F_DOT] * rstd * DS41F_DOT_SCALE;
	const float magnitude = fabsf(dot);
	const float root = sqrtf(magnitude < DS41F_SMALLEST_MAGNITUDE ?
					 DS41F_SMALLEST_MAGNITUDE :
					 magnitude); /* keeps a NaN */
	return 1.0f / (1.0f + expf(-copysignf(root, dot)));
}

/* gate times the row's value added into a stream whose values the thread holds */
__device__ static __forceinline__ void
engram_stream_add(const float (&values)[DS41F_VALUES_PER_THREAD], float gate,
		  const uint16_t *value, uint16_t *stream)
{
#pragma unroll
	for (uint32_t step = 0; step < DS41F_VALUES_PER_THREAD; step++) {
		const uint32_t index =
			step * DS41F_ENGRAM_ROWS_GATE_THREADS + threadIdx.x;
		stream[index] = (uint16_t)linear_bfloat16_bits(
			values[step] +
			gate * linear_bfloat16_value(value[index]));
	}
}

__device__ static __forceinline__ void
engram_gate(struct ds41f_engram_gate_arguments arguments, unsigned char *arena)
{
	LINEAR_DEVICE_CHECK(blockDim.x == DS41F_ENGRAM_ROWS_GATE_THREADS &&
			    gridDim.x == DS41F_STREAMS);
	const size_t row = blockIdx.y;
	const size_t stream_offset = (size_t)blockIdx.x * DS41F_HIDDEN;
	const uint16_t *const projection =
		(const uint16_t *)(arena + arguments.projection_offset) +
		row * DS41F_ENGRAM_ROWS_PROJECTION;
	uint16_t *const stream =
		(uint16_t *)(arena + arguments.streams_offset) +
		row * DS41F_STREAMS * DS41F_HIDDEN + stream_offset;
	float values[DS41F_VALUES_PER_THREAD];
	const float gate = engram_stream_gate(
		projection + stream_offset,
		(const uint16_t *)(arena + arguments.query_weight_offset) +
			stream_offset,
		(const uint16_t *)(arena + arguments.key_weight_offset) +
			stream_offset,
		stream, values);
	engram_stream_add(values, gate,
			  projection + (size_t)DS41F_STREAMS * DS41F_HIDDEN,
			  stream);
}

/* A rank's gates (ds41f_engram_rows_records.h's engram_own_gate_entry); is_kept: an image row, which takes no value */
__device__ static __forceinline__ void
engram_own_gate(struct ds41f_engram_own_gate_arguments arguments, bool is_kept,
		unsigned char *arena)
{
	LINEAR_DEVICE_CHECK(blockDim.x == DS41F_ENGRAM_ROWS_GATE_THREADS &&
			    gridDim.x == 1u &&
			    arguments.stream < DS41F_STREAMS &&
			    gridDim.y <= arguments.gate_rows);
	const size_t row = blockIdx.y;
	const size_t stream_offset = (size_t)arguments.stream * DS41F_HIDDEN;
	float *const own = (float *)(arena + arguments.gates_offset) +
			   (size_t)arguments.stream * arguments.gate_rows + row;
	if (is_kept) {
		if (threadIdx.x == 0)
			*own = DS41F_ENGRAM_NO_GATE;
		return;
	}
	float values[DS41F_VALUES_PER_THREAD];
	const float gate = engram_stream_gate(
		(const uint16_t *)(arena + arguments.key_offset) +
			row * DS41F_HIDDEN,
		(const uint16_t *)(arena + arguments.query_weight_offset) +
			stream_offset,
		(const uint16_t *)(arena + arguments.key_weight_offset) +
			stream_offset,
		(const uint16_t *)(arena + arguments.streams_offset) +
			row * DS41F_STREAMS * DS41F_HIDDEN + stream_offset,
		values);
	if (threadIdx.x == 0)
		*own = gate;
}

#endif
