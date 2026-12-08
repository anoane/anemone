/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_refit.cu: the row-scale refit's sums on the cards (fitq_refit.h), fitq_refit_reference.c's bits on sm_80 and
 * sm_120. U from M and the blocks an entry a thread (fitq_refit_u_entry); then q U and v U as a float32 product a
 * 128 x 128 tile a block, 8 x 8 outputs a thread, each output's fmaf chain down U's column from row 0 in order (U's
 * rows to the tile's last column: its zeros below the diagonal add nothing to a chain); then the three sums in
 * float64 a warp a row, lane l's columns l + 32 t in order, then the xor butterfly.
 */
#include "fitq_refit.h"
#include "fitq_refit_reference.h"

#include <cuda_runtime.h>
#include <initializer_list>
#include <stdint.h>
#include <utility>

#define WARP 32
#define FULL_MASK 0xffffffffu
#define LINEAR_THREADS 256
#define TILE 128 /* a block's output rows and columns */
#define HALF (TILE / 2)
#define DEPTH 8 /* U's rows a step */
#define THREADS 256
#define SIDE 16 /* the threads along a tile's side */
#define STRIP \
	4 /* a thread's outputs in a row or column strip: two strips HALF apart a side */
#define VECTOR 4 /* a thread's loads a step: four inputs, four entries of U */
#define SIDE_STRIPS 2 /* a thread's strips a side, HALF apart */
#define STAGES 2 /* the shared steps: one read while the next is stored */
#define SHARED_ALIGNMENT 16 /* float4 accesses */
#define FIRST_PAIRING (WARP / 2) /* the butterfly's first xor distance */
#define PAIRING_STEP 2 /* each distance half the one before */
#define WEIGHTED_ARRAYS 2L /* the scratch's q U and v U after U */
enum { VECTOR_X, VECTOR_Y, VECTOR_Z, VECTOR_W }; /* a float4's components */
enum { ACROSS, OWN, ENERGY, SUMS }; /* a row's three sums */

/* U, an entry a thread */
__global__ void __launch_bounds__(LINEAR_THREADS)
	u_kernel(int columns, const float *factor, const float *blocks,
		 float *u)
{
	const long place = (long)blockIdx.x * LINEAR_THREADS + threadIdx.x;
	if (place < (long)columns * columns)
		u[place] = fitq_refit_u_entry(columns, factor, blocks,
					      place / columns, place % columns);
}

/* a tile of the rows' products by U (CODES: of code - centre, else of the values): thread (ty, tx) holds rows
 * 4 ty + r and HALF + 4 ty + r, columns 4 tx + c and HALF + 4 tx + c; DEPTH of U's rows a step through shared
 * memory, the next step's inputs loaded into registers meanwhile */
template <bool CODES>
__global__ void __launch_bounds__(THREADS)
	weighted_kernel(int rows, int columns, const float *values,
			const uint8_t *codes, float centre, const float *u,
			float *weighted)
{
	__shared__ __align__(
		SHARED_ALIGNMENT) float inputs[STAGES][DEPTH][TILE];
	__shared__ __align__(
		SHARED_ALIGNMENT) float factors[STAGES][DEPTH][TILE];
	const int thread = threadIdx.x, tx = thread % SIDE, ty = thread / SIDE;
	const long first_row = (long)blockIdx.y * TILE;
	const int first_column = blockIdx.x * TILE;
	const int depth = min(columns, first_column + TILE);
	const int input_row = thread / (DEPTH / VECTOR),
		  input_depth = thread % (DEPTH / VECTOR) * VECTOR;
	const int u_row = thread / (TILE / VECTOR),
		  u_column = thread % (TILE / VECTOR) * VECTOR;
	const long row = first_row + input_row;
	const bool row_inside = row < rows,
		   column_inside = first_column + u_column < columns;
	float4 input, entries;
	auto load = [&](int step) {
		input = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
		if constexpr (CODES) {
			if (row_inside) {
				const uchar4 code = *(
					const uchar4 *)(codes + row * columns +
							step + input_depth);
				input = make_float4((float)code.x - centre,
						    (float)code.y - centre,
						    (float)code.z - centre,
						    (float)code.w - centre);
			}
		} else if (row_inside) {
			input = *(const float4 *)(values + row * columns +
						  step + input_depth);
		}
		entries = column_inside ?
				  *(const float4 *)(u +
						    (long)(step + u_row) *
							    columns +
						    first_column + u_column) :
				  make_float4(0.0f, 0.0f, 0.0f, 0.0f);
	};
	auto store = [&](int stage) {
		inputs[stage][input_depth][input_row] = input.x;
		inputs[stage][input_depth + VECTOR_Y][input_row] = input.y;
		inputs[stage][input_depth + VECTOR_Z][input_row] = input.z;
		inputs[stage][input_depth + VECTOR_W][input_row] = input.w;
		*(float4 *)&factors[stage][u_row][u_column] = entries;
	};
	float sums[SIDE_STRIPS * STRIP][SIDE_STRIPS * STRIP] = {};
	load(0);
	store(0);
	__syncthreads();
	for (int step = 0; step < depth; step += DEPTH) {
		const int stage = step / DEPTH & 1;
		const bool more = step + DEPTH < depth;
		if (more)
			load(step + DEPTH);
#pragma unroll
		for (int d = 0; d < DEPTH; d++) {
			const float *const step_inputs = inputs[stage][d],
					   *const step_factors =
						   factors[stage][d];
			const float4 low_rows = *(const float4 *)(step_inputs +
								  STRIP * ty),
				     high_rows = *(const float4 *)(step_inputs +
								   HALF +
								   STRIP * ty),
				     low_columns =
					     *(const float4 *)(step_factors +
							       STRIP * tx),
				     high_columns = *(
					     const float4 *)(step_factors +
							     HALF + STRIP * tx);
			const float a[SIDE_STRIPS *
				      STRIP] = { low_rows.x,  low_rows.y,
						 low_rows.z,  low_rows.w,
						 high_rows.x, high_rows.y,
						 high_rows.z, high_rows.w },
				      b[SIDE_STRIPS * STRIP] = {
					      low_columns.x,  low_columns.y,
					      low_columns.z,  low_columns.w,
					      high_columns.x, high_columns.y,
					      high_columns.z, high_columns.w
				      };
#pragma unroll
			for (int r = 0; r < SIDE_STRIPS * STRIP; r++)
#pragma unroll
				for (int c = 0; c < SIDE_STRIPS * STRIP; c++)
					sums[r][c] =
						fmaf(a[r], b[c], sums[r][c]);
		}
		if (more)
			store(stage ^ 1);
		__syncthreads();
	}
#pragma unroll
	for (int r = 0; r < SIDE_STRIPS * STRIP; r++) {
		const long out_row =
			first_row + r / STRIP * HALF + STRIP * ty + r % STRIP;
#pragma unroll
		for (int half = 0; half < SIDE_STRIPS; half++) {
			const int column =
				first_column + half * HALF + STRIP * tx;
			if (out_row < rows && column < columns)
				*(float4 *)(weighted + out_row * columns +
					    column) =
					make_float4(
						sums[r][STRIP * half + VECTOR_X],
						sums[r][STRIP * half + VECTOR_Y],
						sums[r][STRIP * half + VECTOR_Z],
						sums[r]
						    [STRIP * half + VECTOR_W]);
		}
	}
}

/* a row's three sums a warp */
__global__ void __launch_bounds__(LINEAR_THREADS)
	sums_kernel(int rows, int columns, const float *of_codes,
		    const float *of_values, double *across, double *own,
		    double *energy)
{
	const long row =
		((long)blockIdx.x * LINEAR_THREADS + threadIdx.x) / WARP;
	const int lane = threadIdx.x % WARP;
	if (row >= rows)
		return;
	double sums[SUMS] = {};
	for (int column = lane; column < columns; column += WARP) {
		const double q = of_codes[row * columns + column],
			     v = of_values[row * columns + column];
		sums[ACROSS] = __dadd_rn(sums[ACROSS], __dmul_rn(q, v));
		sums[OWN] = __dadd_rn(sums[OWN], __dmul_rn(q, q));
		sums[ENERGY] = __dadd_rn(sums[ENERGY], __dmul_rn(v, v));
	}
	for (int distance = FIRST_PAIRING; distance; distance /= PAIRING_STEP)
		for (int sum = 0; sum < SUMS; sum++)
			sums[sum] = __dadd_rn(
				sums[sum], __shfl_xor_sync(FULL_MASK, sums[sum],
							   distance));
	if (!lane) {
		across[row] = sums[ACROSS];
		own[row] = sums[OWN];
		energy[row] = sums[ENERGY];
	}
}

extern "C" long fitq_refit_scratch(int rows, int columns)
{
	return (long)columns * columns + WEIGHTED_ARRAYS * rows * columns;
}

extern "C" int fitq_refit_card(int rows, int columns, const float *values,
			       const uint8_t *codes, float centre,
			       const float *factor, const float *blocks,
			       float *scratch, double *across, double *own,
			       double *energy)
{
	if (rows < 1 || columns < FITQ_REFIT_BLOCK ||
	    columns % FITQ_REFIT_BLOCK)
		return (int)cudaErrorInvalidValue;
	float *u = scratch, *of_codes = scratch + (long)columns * columns,
	      *of_values = of_codes + (long)rows * columns;
	const dim3 tiles((columns + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
	/* clang-format off */
	u_kernel<<<(unsigned)(((long)columns * columns + LINEAR_THREADS - 1) / LINEAR_THREADS), LINEAR_THREADS>>>(
		columns, factor, blocks, u);
	weighted_kernel<true><<<tiles, THREADS>>>(rows, columns, values, codes, centre, u, of_codes);
	weighted_kernel<false><<<tiles, THREADS>>>(rows, columns, values, codes, centre, u, of_values);
	sums_kernel<<<(unsigned)(((long)rows * WARP + LINEAR_THREADS - 1) / LINEAR_THREADS), LINEAR_THREADS>>>(
		rows, columns, of_codes, of_values, across, own, energy);
	/* clang-format on */
	return (int)cudaGetLastError();
}

extern "C" int fitq_cuda_refit(int device, int rows, int columns,
			       const float *values, const uint8_t *codes,
			       float centre, const float *factor,
			       const float *blocks, double *across, double *own,
			       double *energy)
{
	if (rows < 1 || columns < FITQ_REFIT_BLOCK ||
	    columns % FITQ_REFIT_BLOCK)
		return (int)cudaErrorInvalidValue;
	cudaError_t status = cudaSetDevice(device);
	const long matrix = (long)rows * columns;
	float *card_values = nullptr, *card_factor = nullptr,
	      *card_blocks = nullptr, *scratch = nullptr;
	uint8_t *card_codes = nullptr;
	double *sums = nullptr;
	for (const auto &[pointer, bytes] :
	     { std::pair<void **, long>{ (void **)&card_values,
					 matrix * (long)sizeof(float) },
	       { (void **)&card_codes, matrix },
	       { (void **)&card_factor,
		 (long)columns * columns * (long)sizeof(float) },
	       { (void **)&card_blocks,
		 (long)columns * FITQ_REFIT_BLOCK * (long)sizeof(float) },
	       { (void **)&scratch,
		 fitq_refit_scratch(rows, columns) * (long)sizeof(float) },
	       { (void **)&sums, SUMS * (long)rows * (long)sizeof(double) } })
		if (!status)
			status = cudaMalloc(pointer, bytes);
	if (!status)
		status = cudaMemcpy(card_values, values, matrix * sizeof(float),
				    cudaMemcpyHostToDevice);
	if (!status)
		status = cudaMemcpy(card_codes, codes, matrix,
				    cudaMemcpyHostToDevice);
	if (!status)
		status = cudaMemcpy(card_factor, factor,
				    (long)columns * columns * sizeof(float),
				    cudaMemcpyHostToDevice);
	if (!status)
		status = cudaMemcpy(card_blocks, blocks,
				    (long)columns * FITQ_REFIT_BLOCK *
					    sizeof(float),
				    cudaMemcpyHostToDevice);
	if (!status)
		status = (cudaError_t)fitq_refit_card(
			rows, columns, card_values, card_codes, centre,
			card_factor, card_blocks, scratch,
			sums + ACROSS * (long)rows, sums + OWN * (long)rows,
			sums + ENERGY * (long)rows);
	for (const auto &[out, offset] :
	     { std::pair<double *, long>{ across, ACROSS * (long)rows },
	       { own, OWN * (long)rows },
	       { energy, ENERGY * (long)rows } })
		if (!status)
			status = cudaMemcpy(out, sums + offset,
					    rows * sizeof(double),
					    cudaMemcpyDeviceToHost);
	for (void *pointer :
	     { (void *)card_values, (void *)card_codes, (void *)card_factor,
	       (void *)card_blocks, (void *)scratch, (void *)sums })
		cudaFree(pointer);
	return (int)status;
}
