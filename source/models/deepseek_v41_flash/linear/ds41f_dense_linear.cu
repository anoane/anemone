/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The model's dense products, module ds41f_dense_linear: kernel_dense_linear.cuh with the model's cone. */
#include "ds41f_linear_records.h"
#define DENSE_LINEAR_CONE_FIRST_LAYER DS41F_CONE_FIRST_LAYER
#include "engine/library/bf16_linear/kernel_dense_linear.cuh"

/* The products of the hidden rows in a decode step of 16 or 24 rows, and of 12 (--step_shell_kernels), on class 80
 * alone. */
#define DS41F_DENSE_HIDDEN_ARCHITECTURE 800
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == DS41F_DENSE_HIDDEN_ARCHITECTURE
#define DS41F_DENSE_HIDDEN_LAST_ROWS 4u /* of 12 */
DENSE_FIXED_FORM(dense_linear_bfloat16_hidden, DS41F_HIDDEN)
DENSE_FIXED_FORM_LAST(dense_linear_bfloat16_hidden_12, DS41F_HIDDEN,
		      DS41F_DENSE_HIDDEN_LAST_ROWS)
#define ROUTER_OUTPUTS DS41F_DENSE_ROUTER_OUTPUTS
#else
#define ROUTER_OUTPUTS DS41F_SUM_ROUTER_OUTPUTS
#endif
/* the router of a chunk's rows, or of a rank's share of them (DS41F_KERNEL_DENSE_ROUTER) */
extern "C" __global__
__launch_bounds__(DENSE_STAGED_THREADS_VALUE, 1) void dense_linear_staged_router(
	struct dense_linear_arguments arguments, unsigned char *arena)
{
	dense_linear_staged<ROUTER_OUTPUTS, DS41F_HIDDEN, DS41F_EXPERTS>(
		arguments, arena);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == DS41F_DENSE_HIDDEN_ARCHITECTURE
/* The site's float32 matrix has just 24 outputs. A block holds six of them across two row groups, so each
 * input is read by four blocks instead of six. The chains and both levels of their reduction are dense_linear's.
 * Each warp folds a warp's worth of chains at once, leaving a different sum in each lane. */
extern "C" __global__
__launch_bounds__(DENSE_THREADS_VALUE,
		  1) void dense_linear_mix(struct dense_linear_arguments a,
					   unsigned char *arena)
{
	constexpr uint32_t rows = DS41F_MIX_BLOCK_ROWS,
			   outputs = DS41F_MIX_BLOCK_OUTPUTS;
	constexpr uint32_t inputs = DS41F_STREAMS * DS41F_HIDDEN,
			   chunks = inputs / DENSE_CHUNK_INPUTS;
	constexpr uint32_t parts = sizeof(float) / sizeof(uint16_t);
	static_assert(outputs * rows % THREADS_PER_WARP == 0 &&
			      chunks % DENSE_THREADS_VALUE == 0,
		      "whole folds and whole passes");
	LINEAR_DEVICE_CHECK(a.input_size == inputs &&
			    a.output_size == DS41F_MIXES &&
			    a.row_count == gridDim.y * rows &&
			    a.output_type == DENSE_FLOAT32 &&
			    (a.flags & DENSE_ROW_SCALE) != 0 &&
			    blockDim.x == DENSE_THREADS_VALUE);
	const uint32_t first = blockIdx.y * rows;
	const bool left = dense_group_is_read(&a, arena, first);
	const bool right =
		dense_group_is_read(&a, arena, first + LINEAR_MAXIMUM_ROWS);
	if (!left && !right)
		return;
	/* A skipped group reads the other group's rows and writes nothing. */
	const uint4 *const input =
		(const uint4 *)(arena + a.rows_offset) + first * chunks;
	const uint4 *const second = input + LINEAR_MAXIMUM_ROWS * chunks;
	const uint4 *const group[] = { left ? input : second,
				       right ? second : input };
	const uint4 *const weights = (const uint4 *)(arena + a.weights_offset) +
				     blockIdx.x * outputs * chunks * parts;
	const uint32_t t = threadIdx.x, lane = t % THREADS_PER_WARP,
		       warp = t / THREADS_PER_WARP;
	float sums[outputs * rows] = {}, squares[rows] = {};
	__shared__ float partial[DENSE_WARPS][outputs * rows + rows];
#pragma unroll 1
	for (uint32_t chunk = t; chunk < chunks; chunk += DENSE_THREADS_VALUE) {
		uint4 x[rows], w[outputs][parts];
#pragma unroll
		for (uint32_t r = 0; r < rows; r++)
			x[r] = group[r / LINEAR_MAXIMUM_ROWS]
				    [r % LINEAR_MAXIMUM_ROWS * chunks + chunk];
#pragma unroll
		for (uint32_t j = 0; j < outputs; j++)
			for (uint32_t p = 0; p < parts; p++)
				w[j][p] = weights[(j * chunks + chunk) * parts +
						  p];
#pragma unroll
		for (uint32_t i = 0; i < DENSE_CHUNK_INPUTS; i++) {
			for (uint32_t r = 0; r < rows; r++) {
				const float v =
					dense_value<DENSE_BFLOAT16>(x[r], i);
				squares[r] = fmaf(v, v, squares[r]);
				for (uint32_t j = 0; j < outputs; j++) {
					const float weight = dense_value<
						DENSE_FLOAT32>(
						w[j][i / DENSE_WORDS_PER_PART],
						i % DENSE_WORDS_PER_PART);
					const uint32_t index = j * rows + r;
					sums[index] =
						fmaf(weight, v, sums[index]);
				}
			}
		}
	}
#pragma unroll
	for (uint32_t base = 0; base < outputs * rows;
	     base += THREADS_PER_WARP) {
		dense_fold<DENSE_FIRST_DISTANCE>(sums + base, lane);
		partial[warp][base + lane] = sums[base];
	}
#pragma unroll
	for (uint32_t r = 0; r < rows; r++) {
		float value = squares[r];
		for (uint32_t step = DENSE_FIRST_DISTANCE; step != 0;
		     step >>= 1u)
			value += __shfl_xor_sync(DENSE_FULL_WARP, value, step);
		if (lane == 0)
			partial[warp][outputs * rows + r] = value;
	}
	__syncthreads();
	const uint32_t row = t % rows;
	if (t >= outputs * rows || !(row < LINEAR_MAXIMUM_ROWS ? left : right))
		return;
	float sum = 0.0f, square_sum = 0.0f;
	for (uint32_t w = 0; w < DENSE_WARPS; w++) {
		sum += partial[w][t];
		square_sum += partial[w][outputs * rows + row];
	}
	const uint32_t index =
		(first + row) * DS41F_MIXES + blockIdx.x * outputs + t / rows;
	((float *)(arena + a.output_offset))[index] =
		sum * rsqrtf(square_sum * (1.0f / inputs) + a.epsilon) *
		a.output_scale;
}
#endif
