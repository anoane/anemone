/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_ldlq.cu: block LDLQ over the EXL3 tile encoder on the cards (exl3_ldlq.h): exl3_ldlq_reference.c's loop, a
 * block's targets, exl3_encode's search, its errors and their feedback in one stream; the feedback's sums are the
 * reference's fused multiply-adds in its order.
 */
#include <cstdint>
#include <cuda_runtime.h>

#include "exl3_encode.h"
#include "exl3_encode_reference.h"
#include "exl3_ldlq.h"
#include "exl3_ldlq_reference.h"

/* Everything but the entry is internal to this file (it links beside the other encoders) */
namespace
{

#define LDLQ_THREADS 256

unsigned blocks_of(long count)
{
	return (unsigned)((count + LDLQ_THREADS - 1) / LDLQ_THREADS);
}

/* block's targets in ring order from the moved values: tile = row / 16 over every matrix's rows */
__global__ void ring_targets(const float *moved, long tiles, int columns,
			     int block, float *targets)
{
	const long index = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (index >= tiles * EXL3_TILE_VALUES)
		return;
	const long tile = index / EXL3_TILE_VALUES;
	const int position = (int)(index % EXL3_TILE_VALUES);
	targets[index] =
		moved[(tile * EXL3_TILE_SIDE + exl3_ring_output(position)) *
			      columns +
		      (long)EXL3_TILE_SIDE * block + exl3_ring_input(position)];
}

/* the found values less V into errors [rows of every matrix][16], the states into the file's tile order */
__global__ void settle(const float *found, const uint16_t *block_states,
		       const float *values, long tiles, int row_tiles,
		       int columns, int block, float *errors, uint16_t *states)
{
	const long index = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (index >= tiles * EXL3_TILE_VALUES)
		return;
	const long tile = index / EXL3_TILE_VALUES;
	const int position = (int)(index % EXL3_TILE_VALUES);
	const long row = tile * EXL3_TILE_SIDE + exl3_ring_output(position);
	const int input = exl3_ring_input(position);
	errors[row * EXL3_TILE_SIDE + input] =
		found[index] -
		values[row * columns + (long)EXL3_TILE_SIDE * block + input];
	const long matrix = tile / row_tiles, row_tile = tile % row_tiles;
	states[((matrix * (columns / EXL3_TILE_SIDE) + block) * row_tiles +
		row_tile) *
		       EXL3_TILE_VALUES +
	       position] = block_states[index];
}

/* the later blocks' moved values less the errors times M's 16 rows of this block */
__global__ void feedback(float *moved, const float *errors,
			 const float *factors, int rows, int columns, int block,
			 long count)
{
	const long index = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (index >= count)
		return;
	const int first = EXL3_TILE_SIDE * (block + 1);
	const int column = first + (int)(index % (columns - first));
	const long row = index / (columns - first);
	const float *const row_errors = errors + row * EXL3_TILE_SIDE;
	const float *const factor =
		factors + row / rows * columns * (long)columns +
		(long)EXL3_TILE_SIDE * block * columns + column;
	float sum = 0.0f;
#pragma unroll
	for (int input = 0; input < EXL3_TILE_SIDE; input++)
		sum = fmaf(row_errors[input], factor[(long)input * columns],
			   sum);
	moved[row * columns + column] -= sum;
}

} // namespace

extern "C" int exl3_cuda_ldlq(int device, int bits, int matrices, int rows,
			      int columns, const float *values_host,
			      const float *factors_host, uint16_t *states_host)
{
	if (matrices < 1 || rows < 1 || columns < 1 ||
	    rows % EXL3_TILE_SIDE != 0 || columns % EXL3_TILE_SIDE != 0)
		return cudaErrorInvalidValue;
	const int row_tiles = rows / EXL3_TILE_SIDE,
		  blocks = columns / EXL3_TILE_SIDE;
	const long tiles = (long)matrices * row_tiles,
		   all_rows = (long)matrices * rows,
		   tile_values = tiles * EXL3_TILE_VALUES;
	const size_t matrix_bytes = (size_t)all_rows * columns * sizeof(float),
		     factor_bytes = (size_t)matrices * columns * columns *
				    sizeof(float),
		     state_bytes =
			     (size_t)all_rows * columns * sizeof(uint16_t);
	float *values = nullptr, *moved = nullptr, *factors = nullptr,
	      *targets = nullptr, *found = nullptr, *errors = nullptr;
	uint16_t *block_states = nullptr, *states = nullptr;
	cudaError_t status = cudaSetDevice(device);
	if (status != cudaSuccess)
		return (int)status;
	if ((status = cudaMalloc(&values, matrix_bytes)) != cudaSuccess ||
	    (status = cudaMalloc(&moved, matrix_bytes)) != cudaSuccess ||
	    (status = cudaMalloc(&factors, factor_bytes)) != cudaSuccess ||
	    (status = cudaMalloc(&targets, tile_values * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&found, tile_values * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&errors, tile_values * sizeof(float))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&block_states,
				 tile_values * sizeof(uint16_t))) !=
		    cudaSuccess ||
	    (status = cudaMalloc(&states, state_bytes)) != cudaSuccess ||
	    (status = cudaMemcpy(values, values_host, matrix_bytes,
				 cudaMemcpyHostToDevice)) != cudaSuccess ||
	    (status = cudaMemcpy(moved, values, matrix_bytes,
				 cudaMemcpyDeviceToDevice)) != cudaSuccess ||
	    (status = cudaMemcpy(factors, factors_host, factor_bytes,
				 cudaMemcpyHostToDevice)) != cudaSuccess)
		goto done;
	for (int block = 0; block < blocks && status == cudaSuccess; block++) {
		/* clang-format off */
		ring_targets<<<blocks_of(tile_values), LDLQ_THREADS>>>(moved, tiles, columns, block, targets);
		status = (cudaError_t)exl3_encode(bits, EXL3_ENCODE_MUL1, EXL3_ENCODE_EXACT, tiles, targets,
						  block_states, found, nullptr, nullptr);
		if (status != cudaSuccess)
			break;
		settle<<<blocks_of(tile_values), LDLQ_THREADS>>>(found, block_states, values, tiles, row_tiles,
								 columns, block, errors, states);
		const long count = all_rows * (columns - EXL3_TILE_SIDE * (block + 1));
		if (count > 0)
			feedback<<<blocks_of(count), LDLQ_THREADS>>>(moved, errors, factors, rows, columns, block,
								     count);
		/* clang-format on */
		status = cudaGetLastError();
	}
	if (status == cudaSuccess)
		status = cudaDeviceSynchronize();
	if (status == cudaSuccess)
		status = cudaMemcpy(states_host, states, state_bytes,
				    cudaMemcpyDeviceToHost);
done:
	cudaFree(values);
	cudaFree(moved);
	cudaFree(factors);
	cudaFree(targets);
	cudaFree(found);
	cudaFree(errors);
	cudaFree(block_states);
	cudaFree(states);
	return (int)status;
}
