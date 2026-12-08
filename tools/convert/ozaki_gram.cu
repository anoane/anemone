/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ozaki_gram.cu: INT8 Ozaki-II Grams on the cards (ozaki_gram.h), ozaki_gram_reference.c's path step for step and
 * integer to the last rounding, so sm_80 and sm_120 give its bits. A source's values are exact integers times powers
 * of two (a bfloat16 times a float: 8 x 24 significand bits; a double: 53), so the truncation against an operand's
 * power is an integer shift; each value's residues come from its two 32-bit halves. The residues are stored [operand]
 * [depth] (the depth contiguous: the Gram's rows, the product's hidden), padded with zeros to whole tiles, as many
 * moduli at a time as the budget holds. A block sums a 128 x 128 tile of one modulus over the whole depth (8 warps of
 * 64 x 32, mma.sync m16n8k32 s8, the operands 64 deep through a 4-stage cp.async pipeline, ldmatrix from swizzled
 * shared memory), reducing its int32 sums modulo m every 2^16 of depth, and stores the remainders as uint8 (a Gram:
 * its upper tiles only). Garner's recombination, the rounding and the scaling then run an entry a thread. A call's
 * rows are its own upload or the card's kept ones (ozaki_cuda_rows, ozaki_cuda_w13): the same kernels either way.
 */
#include "ozaki_gram.h"
#include "ozaki_gram_reference.h"

#include <cuda_runtime.h>
#include <initializer_list>
#include <stdint.h>

#define WARP 32
#define TILE 128 /* a block's output tile side */
#define TILE_ENTRIES (TILE * TILE)
#define DEPTH 64 /* the depth (bytes) staged at a time */
#ifndef OZAKI_STAGES /* the cp.async pipeline's depth (research builds measure 3 and 4) */
#define OZAKI_STAGES 4
#endif
#define STAGES OZAKI_STAGES
#define WARPS_M 2
#define WARPS_N 4
#define THREADS (WARPS_M * WARPS_N * WARP)
#define FRAGMENTS_M (TILE / WARPS_M / 16) /* a warp's m16 fragments */
#define FRAGMENTS_N (TILE / WARPS_N / 8) /* a warp's n8 fragments */
#define VECTOR 16 /* cp.async and ldmatrix bytes a row */
#define ROW_VECTORS (DEPTH / VECTOR)
#define OPERAND_BYTES (TILE * DEPTH)
#define SHARED_BYTES (STAGES * 2 * OPERAND_BYTES)
#define CHUNK_STAGES (OZAKI_CHUNK_ROWS / DEPTH)
#define PANEL 64 /* the residue kernels' tile side */
#define PANEL_THREADS 256
#define PANEL_VALUES (PANEL * PANEL / PANEL_THREADS)
#define PANEL_WORDS (PANEL * PANEL / 4 / PANEL_THREADS)
#define ROTATED_ROWS 32 /* the rotated residue kernel's rows a block */
#define ROTATED_VALUES (OZAKI_ROTATION * ROTATED_ROWS / PANEL_THREADS)
#define ROTATED_WORDS (OZAKI_ROTATION * ROTATED_ROWS / 4 / PANEL_THREADS)
#define LINEAR_THREADS 256
#define EXPONENT_OFFSET 2048 /* stored exponents E + this > 0; 0: none */
#define BFLOAT16_BIAS 134 /* 127 + 7 fraction bits */
#define FLOAT_BIAS 150 /* 127 + 23 */
#define DOUBLE_BIAS 1075 /* 1023 + 52 */
#define FACTOR_PANEL OZAKI_FACTOR_PANEL
#define FACTOR_BLOCK OZAKI_FACTOR_BLOCK
#define FACTOR_ROWS 64 /* the rows above a panel a block */
#define FACTOR_STRIDE (FACTOR_PANEL + 1)
#define FACTOR_ROW_STRIDE (FACTOR_ROWS + 1)
#define FACTOR_SHARED_BYTES                                                  \
	((FACTOR_PANEL * FACTOR_STRIDE + FACTOR_PANEL * FACTOR_ROW_STRIDE) * \
	 (int)sizeof(double))
#define DEVICES 16 /* the cards a prior is kept for */
#define ALLOCATION_SLOTS 16 /* a call's device buffers live at once */
#define FLOAT_FRACTION_BITS 23
#define FLOAT_EXPONENT_MASK 0xFF
#define FLOAT_FRACTION_MASK 0x7FFFFF
#define FLOAT_IMPLICIT_ONE 0x800000u
#define FLOAT_SIGN_SHIFT 31
#define DOUBLE_FRACTION_BITS 52
#define DOUBLE_EXPONENT_MASK 0x7FF
#define DOUBLE_FRACTION_MASK 0xFFFFFFFFFFFFFull
#define DOUBLE_SIGN_SHIFT 63
#define DOUBLE_SIGNIFICAND_BITS 53
#define WORD_BITS 32
#define WORD_BYTES 4
#define BYTE_BITS 8
#define WIDE_BITS 64 /* a 64-bit word's */
#define INT128_BITS 128
#define HALVES 2
#define SPAN_GROWTH 2 /* the butterflies' span doubles */
#define OPERANDS 2 /* a stage's two operand tiles */
#define STAGES_IN_FLIGHT \
	(STAGES - 2) /* the copies a stage's wait leaves pending */
#define SWIZZLE_MASK 3 /* a row pair's vector rotation, 4 bank groups */
#define STAGE_ALIGNMENT 128
#define MMA_DEPTH 32 /* m16n8k32's k bytes */
#define M_FRAGMENT 16 /* an m16 fragment's rows */
#define N_FRAGMENT 8 /* an n8 fragment's columns */
#define MATRIX_ROWS 8 /* an ldmatrix matrix's rows */
#define ROW_HALVES 2 /* an m16 fragment's two 8-row halves */
#define VECTORS_A_STEP 2 /* a k32 step's 16-byte vectors */
#define B_FRAGMENTS_A_LOAD 2 /* an ldmatrix x4 of b: two n8 fragments */
#define B_REGISTERS 2 /* an n8 fragment's registers */
#define LANES_A_ROW 4 /* the lanes of an accumulator row */
#define C_PAIR 2 /* a lane's adjacent accumulator columns */
#define TRIANGLE_ROOT_SCALE \
	8.0f /* n (n + 1) / 2 = i: n = (sqrt(8 i + 1) - 1) / 2 */
#define TRIANGLE_ROOT_HALF 0.5f
#define GATE_UP_HALVES 2 /* a down row's gate and up products */
#define W13_PROJECTIONS 2L /* w1's and w3's rows */
/* a fragment's four registers */
enum {
	FIRST_REGISTER,
	SECOND_REGISTER,
	THIRD_REGISTER,
	FOURTH_REGISTER,
	FRAGMENT_REGISTERS
};

__constant__ uint32_t modulus_of[OZAKI_MOST_MODULI];
__constant__ uint32_t wrap_of[OZAKI_MOST_MODULI]; /* 2^32 mod m */
/* [index][lower]: moduli[lower]^-1 mod moduli[index] */
__constant__ uint32_t inverse_of[OZAKI_MOST_MODULI][OZAKI_MOST_MODULI];

static long residue_budget = OZAKI_RESIDUE_BUDGET;
static long last_footprint;
static int upper_only;

/* |v| = magnitude 2^power */
struct exact_value {
	uint64_t magnitude;
	int power;
	bool negative;
};

__device__ exact_value of_bfloat16(uint32_t bits)
{
	const int biased = bits >> OZAKI_BF16_FRACTION_BITS &
			   OZAKI_BF16_EXPONENT_MASK;
	return { biased ? OZAKI_BF16_IMPLICIT_ONE |
				  (bits & OZAKI_BF16_FRACTION_MASK) :
			  bits & OZAKI_BF16_FRACTION_MASK,
		 (biased ? biased : 1) - BFLOAT16_BIAS,
		 (bool)(bits >> OZAKI_BF16_SIGN_SHIFT & 1) };
}

__device__ exact_value of_float(uint32_t bits)
{
	const int biased = bits >> FLOAT_FRACTION_BITS & FLOAT_EXPONENT_MASK;
	return { biased ? FLOAT_IMPLICIT_ONE | (bits & FLOAT_FRACTION_MASK) :
			  bits & FLOAT_FRACTION_MASK,
		 (biased ? biased : 1) - FLOAT_BIAS,
		 (bool)(bits >> FLOAT_SIGN_SHIFT) };
}

__device__ exact_value of_double(uint64_t bits)
{
	const int biased = bits >> DOUBLE_FRACTION_BITS & DOUBLE_EXPONENT_MASK;
	const uint64_t fraction = bits & DOUBLE_FRACTION_MASK;
	return { biased ? 1ull << DOUBLE_FRACTION_BITS | fraction : fraction,
		 (biased ? biased : 1) - DOUBLE_BIAS,
		 (bool)(bits >> DOUBLE_SIGN_SHIFT) };
}

/* the Gram's rows w_k x_k: operand m = column, depth k = row */
struct weighted_rows {
	const uint16_t *x;
	const float *weights;
	long rows, columns;
	static constexpr bool operand_contiguous = true;
	__device__ bool inside(long m, long k) const
	{
		return m < columns && k < rows;
	}
	__device__ exact_value at(long m, long k) const
	{
		const exact_value x_value = of_bfloat16(x[k * columns + m]),
				  w = of_float(__float_as_uint(weights[k]));
		return { x_value.magnitude * w.magnitude,
			 x_value.power + w.power,
			 x_value.negative != w.negative };
	}
};

/* the Gram's rows of doubles */
struct double_rows {
	const double *a;
	long rows, columns;
	static constexpr bool operand_contiguous = true;
	__device__ bool inside(long m, long k) const
	{
		return m < columns && k < rows;
	}
	__device__ exact_value at(long m, long k) const
	{
		return of_double(__double_as_longlong(a[k * columns + m]));
	}
};

/* a product's operand rows of bfloat16: operand m = row, depth k */
struct bfloat16_rows {
	const uint16_t *x;
	long count, depth;
	static constexpr bool operand_contiguous = false;
	__device__ bool inside(long m, long k) const
	{
		return m < count && k < depth;
	}
	__device__ exact_value at(long m, long k) const
	{
		return of_bfloat16(x[m * depth + k]);
	}
};

/* the factor's rows above a panel: operand m = row, depth k = the panel's column, rows stride apart */
struct double_panel {
	const double *a;
	long count, depth, stride;
	static constexpr bool operand_contiguous = false;
	__device__ bool inside(long m, long k) const
	{
		return m < count && k < depth;
	}
	__device__ exact_value at(long m, long k) const
	{
		return of_double(__double_as_longlong(a[m * stride + k]));
	}
};

/* thread's value q of a panel: (operand, depth) offsets, the contiguous one fastest */
template <typename Source> __device__ int2 panel_place(int q)
{
	const int place = threadIdx.x + q * PANEL_THREADS;
	return Source::operand_contiguous ?
		       make_int2(place % PANEL, place / PANEL) :
		       make_int2(place / PANEL, place % PANEL);
}

/* each operand's largest exponent E (|v| < 2^E) plus EXPONENT_OFFSET, by integer atomics (any order) */
template <typename Source>
__global__ void __launch_bounds__(PANEL_THREADS)
	exponents_kernel(Source source, int *largest)
{
	__shared__ int panel_largest[PANEL];
	const long first_m = (long)blockIdx.x * PANEL,
		   first_k = (long)blockIdx.y * PANEL;
	if (threadIdx.x < PANEL)
		panel_largest[threadIdx.x] = 0;
	__syncthreads();
	for (int q = 0; q < PANEL_VALUES; q++) {
		const int2 place = panel_place<Source>(q);
		if (!source.inside(first_m + place.x, first_k + place.y))
			continue;
		const exact_value v =
			source.at(first_m + place.x, first_k + place.y);
		if (v.magnitude)
			atomicMax(&panel_largest[place.x],
				  WIDE_BITS - __clzll(v.magnitude) + v.power +
					  EXPONENT_OFFSET);
	}
	__syncthreads();
	if (threadIdx.x < PANEL && panel_largest[threadIdx.x])
		atomicMax(&largest[first_m + threadIdx.x],
			  panel_largest[threadIdx.x]);
}

__device__ int power_of(int largest, int operand_bits)
{
	return largest ? operand_bits - (largest - EXPONENT_OFFSET) : 0;
}

/* trunc(v 2^power) */
__device__ int64_t truncated(exact_value v, int power)
{
	const int shift = v.power + power;
	const uint64_t magnitude = !v.magnitude	      ? 0 :
				   shift >= 0	      ? v.magnitude << shift :
				   shift > -WIDE_BITS ? v.magnitude >> -shift :
							0;
	return v.negative ? -(int64_t)magnitude : (int64_t)magnitude;
}

/* value modulo moduli[index], 0..m-1 */
__device__ uint32_t remainder_of(int64_t value, int index)
{
	const uint32_t modulus = modulus_of[index];
	const uint64_t magnitude = value < 0 ? -(uint64_t)value :
					       (uint64_t)value;
	const uint32_t remainder =
		((uint32_t)(magnitude >> WORD_BITS) % modulus * wrap_of[index] +
		 (uint32_t)magnitude % modulus) %
		modulus;
	return value < 0 && remainder ? modulus - remainder : remainder;
}

/* a remainder as the balanced residue (ozaki_residues') */
__device__ int balanced(uint32_t remainder, int index)
{
	const int modulus = (int)modulus_of[index];
	return (int)remainder -
	       ((int)remainder >= (modulus + 1) / HALVES ? modulus : 0);
}

__device__ int residue_of(int64_t value, int index)
{
	return balanced(remainder_of(value, index), index);
}

/* moduli first..first + count's residues [count][operand_padded][depth_padded], zeros outside the source */
template <typename Source>
__global__ void __launch_bounds__(PANEL_THREADS)
	residues_kernel(Source source, const int *largest, int operand_bits,
			int first, int count, long operand_padded,
			long depth_padded, int8_t *residues)
{
	__shared__ __align__(WORD_BYTES)
		int8_t panel[PANEL][PANEL + WORD_BYTES];
	const long first_m = (long)blockIdx.x * PANEL,
		   first_k = (long)blockIdx.y * PANEL;
	int64_t values[PANEL_VALUES];
	for (int q = 0; q < PANEL_VALUES; q++) {
		const int2 place = panel_place<Source>(q);
		const long m = first_m + place.x, k = first_k + place.y;
		values[q] =
			source.inside(m, k) ?
				truncated(source.at(m, k),
					  power_of(largest[m], operand_bits)) :
				0;
	}
	for (int index = 0; index < count; index++) {
		for (int q = 0; q < PANEL_VALUES; q++) {
			const int2 place = panel_place<Source>(q);
			panel[place.x][place.y] =
				(int8_t)residue_of(values[q], first + index);
		}
		__syncthreads();
		for (int q = 0; q < PANEL_WORDS; q++) {
			const int word = threadIdx.x + q * PANEL_THREADS,
				  m = word / (PANEL / WORD_BYTES),
				  k = word % (PANEL / WORD_BYTES) * WORD_BYTES;
			*(uint32_t *)(residues +
				      (index * operand_padded + first_m + m) *
					      depth_padded +
				      first_k + k) = *(uint32_t *)&panel[m][k];
		}
		__syncthreads();
	}
}

/* the rotated rows' residues (ozaki_rotated_gram_reference): a block of OZAKI_ROTATION columns (one power of two,
 * block_largest's) times their signs, then Sylvester's butterflies modulo m in shared memory, ROTATED_ROWS rows a
 * block */
template <typename Source>
__global__ void __launch_bounds__(PANEL_THREADS)
	rotated_residues_kernel(Source source, const int *block_largest,
				const uint32_t *signs, int operand_bits,
				int first, int count, long operand_padded,
				long depth_padded, int8_t *residues)
{
	__shared__ uint32_t panel[ROTATED_ROWS][OZAKI_ROTATION + 1];
	const long first_m = (long)blockIdx.x * OZAKI_ROTATION,
		   first_k = (long)blockIdx.y * ROTATED_ROWS;
	int64_t values[ROTATED_VALUES];
	for (int q = 0; q < ROTATED_VALUES; q++) {
		const int place = threadIdx.x + q * PANEL_THREADS;
		const long m = first_m + place % OZAKI_ROTATION,
			   k = first_k + place / OZAKI_ROTATION;
		const int64_t value =
			source.inside(m, k) ?
				truncated(source.at(m, k),
					  power_of(block_largest[m],
						   operand_bits)) :
				0;
		values[q] = signs[m / WORD_BITS] >> m % WORD_BITS & 1 ? -value :
									value;
	}
	for (int index = 0; index < count; index++) {
		const uint32_t modulus = modulus_of[first + index];
		for (int q = 0; q < ROTATED_VALUES; q++) {
			const int place = threadIdx.x + q * PANEL_THREADS;
			panel[place / OZAKI_ROTATION][place % OZAKI_ROTATION] =
				remainder_of(values[q], first + index);
		}
		__syncthreads();
		for (int span = 1; span < OZAKI_ROTATION; span *= SPAN_GROWTH) {
			for (int pair = threadIdx.x;
			     pair < ROTATED_ROWS * OZAKI_ROTATION / HALVES;
			     pair += PANEL_THREADS) {
				const int row = pair /
						(OZAKI_ROTATION / HALVES),
					  half = pair %
						 (OZAKI_ROTATION / HALVES),
					  low = half / span * HALVES * span +
						half % span;
				const uint32_t a = panel[row][low],
					       b = panel[row][low + span];
				panel[row][low] = (a + b) % modulus;
				panel[row][low + span] =
					(a + modulus - b) % modulus;
			}
			__syncthreads();
		}
		for (int q = 0; q < ROTATED_WORDS; q++) {
			const int word = threadIdx.x + q * PANEL_THREADS,
				  m = word / (ROTATED_ROWS / WORD_BYTES),
				  k = word % (ROTATED_ROWS / WORD_BYTES) *
				      WORD_BYTES;
			uint32_t packed = 0;
			for (int byte = 0; byte < WORD_BYTES; byte++)
				packed |= (uint32_t)(uint8_t)balanced(
						  panel[k + byte][m],
						  first + index)
					  << BYTE_BITS * byte;
			*(uint32_t *)(residues +
				      (index * operand_padded + first_m + m) *
					      depth_padded +
				      first_k + k) = packed;
		}
		__syncthreads();
	}
}

/* each column's block's largest exponent (a rotation block shares one power of two) */
__global__ void __launch_bounds__(LINEAR_THREADS)
	block_largest_kernel(const int *largest, long columns,
			     int *block_largest)
{
	const long column = (long)blockIdx.x * LINEAR_THREADS + threadIdx.x;
	if (column >= columns)
		return;
	const long first = column / OZAKI_ROTATION * OZAKI_ROTATION;
	int most = 0;
	for (long at = first; at < first + OZAKI_ROTATION; at++)
		most = max(most, largest[at]);
	block_largest[column] = most;
}

__device__ void copy_async(void *shared, const void *global)
{
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(
			     (uint32_t)__cvta_generic_to_shared(shared)),
		     "l"(global));
}

/* a row's 16-byte vector in a stage: swizzled so ldmatrix's 8 rows hit 8 bank groups */
__device__ int swizzled(int row, int vector)
{
	return row * DEPTH + ((vector ^ (row >> 1 & SWIZZLE_MASK)) * VECTOR);
}

__device__ void load_matrices(uint32_t *registers, const int8_t *shared)
{
	asm volatile(
		"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
		: "=r"(registers[FIRST_REGISTER]),
		  "=r"(registers[SECOND_REGISTER]),
		  "=r"(registers[THIRD_REGISTER]),
		  "=r"(registers[FOURTH_REGISTER])
		: "r"((uint32_t)__cvta_generic_to_shared(shared)));
}

__device__ void multiply(int32_t *sums, const uint32_t *a, uint32_t b0,
			 uint32_t b1)
{
	asm volatile(
		"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, "
		"{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
		: "+r"(sums[FIRST_REGISTER]), "+r"(sums[SECOND_REGISTER]),
		  "+r"(sums[THIRD_REGISTER]), "+r"(sums[FOURTH_REGISTER])
		: "r"(a[FIRST_REGISTER]), "r"(a[SECOND_REGISTER]),
		  "r"(a[THIRD_REGISTER]), "r"(a[FOURTH_REGISTER]), "r"(b0),
		  "r"(b1));
}

/* a stage's two operand tiles, 16 bytes a copy */
__device__ void load_stage(int8_t *stage, const int8_t *a, const int8_t *b,
			   long depth, long first_k)
{
	for (int copy = threadIdx.x; copy < OPERANDS * TILE * ROW_VECTORS;
	     copy += THREADS) {
		const int operand = copy / (TILE * ROW_VECTORS),
			  row = copy / ROW_VECTORS % TILE,
			  vector = copy % ROW_VECTORS;
		copy_async(stage + operand * OPERAND_BYTES +
				   swizzled(row, vector),
			   (operand ? b : a) + row * depth + first_k +
				   vector * VECTOR);
	}
}

/* (row tile, column tile) of a block: a Gram's upper tiles (row <= column), or every tile, columns fastest */
template <bool TRIANGLE> __device__ int2 tile_of(int index, int tiles_n)
{
	if (!TRIANGLE)
		return make_int2(index / tiles_n, index % tiles_n);
	int column = (int)((sqrtf(TRIANGLE_ROOT_SCALE * index + 1.0f) - 1.0f) *
			   TRIANGLE_ROOT_HALF);
	while ((column + 1) * (column + 1 + 1) / HALVES <= index)
		column++;
	while (column * (column + 1) / HALVES > index)
		column--;
	return make_int2(index - column * (column + 1) / HALVES, column);
}

/* the remainders modulo moduli[first + blockIdx.z] of a's and b's [operand][depth] residues' products, a tile a
 * block: [modulus][tile][TILE][TILE] uint8 */
template <bool TRIANGLE>
__global__ void __launch_bounds__(THREADS)
	remainders_kernel(const int8_t *a, const int8_t *b, long depth,
			  long a_stride, long b_stride, int tiles_n,
			  int tile_count, int first, uint8_t *remainders)
{
	extern __shared__ __align__(STAGE_ALIGNMENT) int8_t stages[];
	const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP;
	const int warp_m = warp / WARPS_N * (TILE / WARPS_M),
		  warp_n = warp % WARPS_N * (TILE / WARPS_N);
	const int2 tile = tile_of<TRIANGLE>(blockIdx.x, tiles_n);
	const int8_t *a_tile = a + blockIdx.z * a_stride +
			       (long)tile.x * TILE * depth,
		     *b_tile = b + blockIdx.z * b_stride +
			       (long)tile.y * TILE * depth;
	const int32_t modulus = modulus_of[first + blockIdx.z];
	const long stage_count = depth / DEPTH;
	int32_t sums[FRAGMENTS_M][FRAGMENTS_N][FRAGMENT_REGISTERS] = {};
	for (int stage = 0; stage < STAGES - 1; stage++) {
		if (stage < stage_count)
			load_stage(stages + stage * OPERANDS * OPERAND_BYTES,
				   a_tile, b_tile, depth, stage * DEPTH);
		asm volatile("cp.async.commit_group;\n");
	}
	const int quarter = lane / MATRIX_ROWS, eighth = lane % MATRIX_ROWS;
	for (long stage = 0; stage < stage_count; stage++) {
		asm volatile(
			"cp.async.wait_group %0;\n" ::"n"(STAGES_IN_FLIGHT));
		__syncthreads();
		const long next = stage + STAGES - 1;
		if (next < stage_count)
			load_stage(stages + next % STAGES * OPERANDS *
						    OPERAND_BYTES,
				   a_tile, b_tile, depth, next * DEPTH);
		asm volatile("cp.async.commit_group;\n");
		const int8_t *a_stage = stages + stage % STAGES * OPERANDS *
							 OPERAND_BYTES,
			     *b_stage = a_stage + OPERAND_BYTES;
		for (int step = 0; step < DEPTH / MMA_DEPTH; step++) {
			uint32_t a_fragments[FRAGMENTS_M][FRAGMENT_REGISTERS],
				b_fragments[FRAGMENTS_N / B_FRAGMENTS_A_LOAD]
					   [FRAGMENT_REGISTERS];
			for (int m = 0; m < FRAGMENTS_M; m++) {
				const int row = warp_m + m * M_FRAGMENT +
						(quarter & 1) * MATRIX_ROWS +
						eighth;
				load_matrices(
					a_fragments[m],
					a_stage +
						swizzled(
							row,
							VECTORS_A_STEP * step +
								quarter /
									ROW_HALVES));
			}
			for (int n = 0; n < FRAGMENTS_N / B_FRAGMENTS_A_LOAD;
			     n++) {
				const int row =
					warp_n +
					n * B_FRAGMENTS_A_LOAD * N_FRAGMENT +
					quarter / ROW_HALVES * MATRIX_ROWS +
					eighth;
				load_matrices(
					b_fragments[n],
					b_stage +
						swizzled(row,
							 VECTORS_A_STEP * step +
								 (quarter & 1)));
			}
			for (int m = 0; m < FRAGMENTS_M; m++)
				for (int n = 0; n < FRAGMENTS_N; n++)
					multiply(
						sums[m][n], a_fragments[m],
						b_fragments[n /
							    B_FRAGMENTS_A_LOAD]
							   [n %
							    B_FRAGMENTS_A_LOAD *
							    B_REGISTERS],
						b_fragments
							[n / B_FRAGMENTS_A_LOAD]
							[n % B_FRAGMENTS_A_LOAD *
								 B_REGISTERS +
							 1]);
		}
		if ((stage + 1) % CHUNK_STAGES == 0) /* |sum| < m again */
			for (int m = 0; m < FRAGMENTS_M; m++)
				for (int n = 0; n < FRAGMENTS_N; n++)
					for (int value = 0;
					     value < FRAGMENT_REGISTERS;
					     value++)
						sums[m][n][value] %= modulus;
	}
	uint8_t *out =
		remainders +
		((long)blockIdx.z * tile_count + blockIdx.x) * TILE_ENTRIES;
	for (int m = 0; m < FRAGMENTS_M; m++)
		for (int n = 0; n < FRAGMENTS_N; n++)
			for (int half = 0; half < ROW_HALVES; half++) {
				const int row = warp_m + m * M_FRAGMENT +
						lane / LANES_A_ROW +
						half * MATRIX_ROWS,
					  column = warp_n + n * N_FRAGMENT +
						   lane % LANES_A_ROW * C_PAIR;
				const int32_t *pair =
					sums[m][n] + half * C_PAIR;
				const uint32_t low = (pair[0] % modulus +
						      modulus) %
						     modulus,
					       high = (pair[1] % modulus +
						       modulus) %
						      modulus;
				*(uint16_t *)(out + row * TILE + column) =
					(uint16_t)(low | high << BYTE_BITS);
			}
}

/* Garner's mixed radix of count remainders (stride apart) as the signed integer, ozaki_garner's arithmetic */
__device__ __int128 recombined(const uint8_t *remainders, long stride,
			       int count, unsigned __int128 product)
{
	uint32_t digits[OZAKI_MOST_MODULI];
#pragma unroll
	for (int index = 0; index < OZAKI_MOST_MODULI; index++) {
		if (index >= count)
			break;
		const uint32_t modulus = modulus_of[index];
		uint32_t digit = remainders[index * stride];
#pragma unroll
		for (int lower = 0; lower < index; lower++)
			digit = (digit + modulus - digits[lower] % modulus) %
				modulus * inverse_of[index][lower] % modulus;
		digits[index] = digit;
	}
	unsigned __int128 value = 0;
#pragma unroll
	for (int index = OZAKI_MOST_MODULI - 1; index >= 0; index--)
		if (index < count)
			value = value * modulus_of[index] + digits[index];
	return value >= product / HALVES ? (__int128)(value - product) :
					   (__int128)value;
}

/* round to nearest double, ties to even: ozaki_round */
__device__ double rounded(__int128 value)
{
	const unsigned __int128 magnitude = value < 0 ?
						    -(unsigned __int128)value :
						    (unsigned __int128)value;
	const uint64_t high = (uint64_t)(magnitude >> WIDE_BITS),
		       low = (uint64_t)magnitude;
	const int bits = high ? INT128_BITS - __clzll((long long)high) :
			 low  ? WIDE_BITS - __clzll((long long)low) :
				0;
	const int shift = bits > DOUBLE_SIGNIFICAND_BITS ?
				  bits - DOUBLE_SIGNIFICAND_BITS :
				  0;
	uint64_t significand = (uint64_t)(magnitude >> shift);
	if (shift) {
		const unsigned __int128 rest =
			magnitude & (((unsigned __int128)1 << shift) - 1);
		const unsigned __int128 half = (unsigned __int128)1
					       << (shift - 1);
		significand += rest > half || (rest == half && significand & 1);
	}
	const double result = ldexp((double)significand, shift);
	return value < 0 ? -result : result;
}

/* a Gram entry a thread (upper tiles' i <= j), scaled by 2^-shift more: both triangles, or (packed) the upper
 * triangle's rows one after another */
__global__ void __launch_bounds__(LINEAR_THREADS)
	gram_kernel(const uint8_t *remainders, int tile_count, int count,
		    uint64_t product_low, uint64_t product_high,
		    const int *largest, int operand_bits, int shift,
		    bool packed, long columns, double *gram)
{
	const long place = (long)blockIdx.x * LINEAR_THREADS + threadIdx.x;
	if (place >= (long)tile_count * TILE_ENTRIES)
		return;
	const int2 tile = tile_of<true>((int)(place / TILE_ENTRIES), 0);
	const long i = (long)tile.x * TILE + place % TILE_ENTRIES / TILE,
		   j = (long)tile.y * TILE + place % TILE;
	if (i > j || j >= columns)
		return;
	const unsigned __int128 product =
		(unsigned __int128)product_high << WIDE_BITS | product_low;
	const double value =
		ldexp(rounded(recombined(remainders + place,
					 (long)tile_count * TILE_ENTRIES, count,
					 product)),
		      -(power_of(largest[i], operand_bits) +
			power_of(largest[j], operand_bits) + shift));
	if (packed) {
		gram[i * columns - i * (i - 1) / HALVES + j - i] = value;
		return;
	}
	gram[i * columns + j] = value;
	gram[j * columns + i] = value;
}

/* a down row's activation a thread: a_rj = RN(w_r ozaki_swiglu(g_rj, u_rj)), g and u from the product's remainders
 * (rows first_row.., every tile, tiles_n across) */
__global__ void __launch_bounds__(LINEAR_THREADS)
	activation_kernel(const uint8_t *remainders, int tiles_n,
			  int tile_count, int count, uint64_t product_low,
			  uint64_t product_high, const int *largest_x,
			  const int *largest_w, int operand_bits,
			  long chunk_rows, long first_row, int intermediate,
			  const float *weights, double limit, double *a)
{
	const long place = (long)blockIdx.x * LINEAR_THREADS + threadIdx.x;
	if (place >= chunk_rows * intermediate)
		return;
	const long row = place / intermediate;
	const int j = (int)(place % intermediate);
	const unsigned __int128 product =
		(unsigned __int128)product_high << WIDE_BITS | product_low;
	double values[GATE_UP_HALVES];
	for (int half = 0; half < GATE_UP_HALVES; half++) {
		const int n = j + half * intermediate;
		const long entry =
			((row / TILE) * tiles_n + n / TILE) * TILE_ENTRIES +
			row % TILE * TILE + n % TILE;
		values[half] = ldexp(
			rounded(recombined(remainders + entry,
					   (long)tile_count * TILE_ENTRIES,
					   count, product)),
			-(power_of(largest_x[first_row + row], operand_bits) +
			  power_of(largest_w[n], operand_bits)));
	}
	a[(first_row + row) * intermediate + j] =
		(double)weights[first_row + row] *
		ozaki_swiglu(values[0], values[1], limit);
}

/* H's upper triangle from the Gram in place, an entry a thread: G / total, then (a prior) ozaki_blend */
__global__ void __launch_bounds__(LINEAR_THREADS)
	blend_kernel(long size, double total, double share, const float *prior,
		     double *work)
{
	const long place = (long)blockIdx.x * LINEAR_THREADS + threadIdx.x;
	if (place >= size * size || place / size > place % size)
		return;
	work[place] =
		prior ? ozaki_blend(work[place], total, share, prior[place]) :
			work[place] / total;
}

/* the ridge: the diagonal summed in order by one thread, then ridge max(mean, 1e-30) added to it */
__global__ void __launch_bounds__(LINEAR_THREADS)
	ridge_kernel(long size, double ridge, double *work)
{
	__shared__ double shift;
	if (!threadIdx.x) {
		double diagonal = 0.0;
		for (long i = 0; i < size; i++)
			diagonal = __dadd_rn(diagonal, work[i * size + i]);
		shift = __dmul_rn(ridge, fmax(diagonal / (double)size,
					      OZAKI_LEAST_MEAN_DIAGONAL));
	}
	__syncthreads();
	for (long i = threadIdx.x; i < size; i += LINEAR_THREADS)
		work[i * size + i] = __dadd_rn(work[i * size + i], shift);
}

/* the panel's own rows, from its last column: a thread a row (ozaki_factor_reference's sums in its order) */
__global__ void __launch_bounds__(FACTOR_PANEL)
	diagonal_panel_kernel(long size, long end, double *work, int *failed)
{
	__shared__ double panel[FACTOR_PANEL][FACTOR_STRIDE];
	const int t = threadIdx.x;
	const long start = end - FACTOR_PANEL;
	for (int c = t; c < FACTOR_PANEL; c++)
		panel[t][c] = work[(start + t) * size + start + c];
	__syncthreads();
	for (int j = FACTOR_PANEL - 1; j >= 0; j--) {
		if (t == j) {
			double pivot = panel[j][j];
			for (int k = j + 1; k < FACTOR_PANEL; k++)
				pivot = fma(-panel[j][k], panel[j][k], pivot);
			if (!(pivot > 0.0))
				*failed = 1;
			panel[j][j] = sqrt(pivot);
		}
		__syncthreads();
		if (t < j) {
			double sum = panel[t][j];
			for (int k = j + 1; k < FACTOR_PANEL; k++)
				sum = fma(-panel[t][k], panel[j][k], sum);
			panel[t][j] = sum / panel[j][j];
		}
		__syncthreads();
	}
	for (int c = t; c < FACTOR_PANEL; c++)
		work[(start + t) * size + start + c] = panel[t][c];
}

/* the rows above the panel, a thread a row: the panel's upper triangle and the rows' values in shared memory */
__global__ void __launch_bounds__(FACTOR_ROWS)
	rows_panel_kernel(long size, long end, double *work)
{
	extern __shared__ double factor_shared[];
	double *diagonal = factor_shared,
	       *values = factor_shared + FACTOR_PANEL * FACTOR_STRIDE;
	const long start = end - FACTOR_PANEL,
		   first = (long)blockIdx.x * FACTOR_ROWS;
	for (int q = threadIdx.x; q < FACTOR_PANEL * FACTOR_PANEL;
	     q += FACTOR_ROWS)
		diagonal[q / FACTOR_PANEL * FACTOR_STRIDE + q % FACTOR_PANEL] =
			work[(start + q / FACTOR_PANEL) * size + start +
			     q % FACTOR_PANEL];
	for (int q = threadIdx.x; q < FACTOR_ROWS * FACTOR_PANEL;
	     q += FACTOR_ROWS) {
		const long row = first + q / FACTOR_PANEL;
		values[q % FACTOR_PANEL * FACTOR_ROW_STRIDE + q / FACTOR_PANEL] =
			row < start ?
				work[row * size + start + q % FACTOR_PANEL] :
				0.0;
	}
	__syncthreads();
	double *row = values + threadIdx.x;
	for (int j = FACTOR_PANEL - 1; j >= 0; j--) {
		double sum = row[j * FACTOR_ROW_STRIDE];
		for (int k = j + 1; k < FACTOR_PANEL; k++)
			sum = fma(-row[k * FACTOR_ROW_STRIDE],
				  diagonal[j * FACTOR_STRIDE + k], sum);
		row[j * FACTOR_ROW_STRIDE] =
			sum / diagonal[j * FACTOR_STRIDE + j];
	}
	__syncthreads();
	for (int q = threadIdx.x; q < FACTOR_ROWS * FACTOR_PANEL;
	     q += FACTOR_ROWS) {
		const long row = first + q / FACTOR_PANEL;
		if (row < start)
			work[row * size + start + q % FACTOR_PANEL] =
				values[q % FACTOR_PANEL * FACTOR_ROW_STRIDE +
				       q / FACTOR_PANEL];
	}
}

/* the rows above the panel less RN(U_p U_p^T), an upper entry a thread (the products' remainders, gram_kernel's) */
__global__ void __launch_bounds__(LINEAR_THREADS)
	trailing_kernel(const uint8_t *remainders, int tile_count, int count,
			uint64_t product_low, uint64_t product_high,
			const int *largest, int operand_bits, long start,
			long size, double *work)
{
	const long place = (long)blockIdx.x * LINEAR_THREADS + threadIdx.x;
	if (place >= (long)tile_count * TILE_ENTRIES)
		return;
	const int2 tile = tile_of<true>((int)(place / TILE_ENTRIES), 0);
	const long i = (long)tile.x * TILE + place % TILE_ENTRIES / TILE,
		   j = (long)tile.y * TILE + place % TILE;
	if (i > j || j >= start)
		return;
	const unsigned __int128 product =
		(unsigned __int128)product_high << WIDE_BITS | product_low;
	const double value =
		ldexp(rounded(recombined(remainders + place,
					 (long)tile_count * TILE_ENTRIES, count,
					 product)),
		      -(power_of(largest[i], operand_bits) +
			power_of(largest[j], operand_bits)));
	work[i * size + j] = __dsub_rn(work[i * size + j], value); /* no fma */
}

/* row i's place in the factor's packed upper part (its columns from FACTOR_BLOCK (i / FACTOR_BLOCK) on) */
__host__ __device__ long packed_row(long i, long size)
{
	const long band = i / FACTOR_BLOCK;
	return FACTOR_BLOCK * size * band -
	       FACTOR_BLOCK * FACTOR_BLOCK / HALVES * band * (band - 1) +
	       i % FACTOR_BLOCK * (size - FACTOR_BLOCK * band);
}

/* a 16-column block of M = U blockdiag(U_bb)^-1 (packed) and U_bb, a block a 16-column block: the inverse a thread a
 * column, then an entry a thread (ozaki_factor_reference's factor_blocks) */
__global__ void __launch_bounds__(FACTOR_BLOCK *FACTOR_BLOCK)
	factor_kernel(long size, const double *work, float *packed,
		      float *blocks)
{
	__shared__ double inverse[FACTOR_BLOCK][FACTOR_BLOCK + 1];
	const long first = (long)blockIdx.x * FACTOR_BLOCK;
	const int r0 = threadIdx.x / FACTOR_BLOCK,
		  c = threadIdx.x % FACTOR_BLOCK;
	if (threadIdx.x < FACTOR_BLOCK) {
		const int column = threadIdx.x;
		for (int r = column + 1; r < FACTOR_BLOCK; r++)
			inverse[r][column] = 0.0;
		inverse[column][column] =
			1.0 / work[(first + column) * size + first + column];
		for (int r = column - 1; r >= 0; r--) {
			double sum = 0.0;
			for (int k = r + 1; k <= column; k++)
				sum = fma(work[(first + r) * size + first + k],
					  inverse[k][column], sum);
			inverse[r][column] =
				-sum / work[(first + r) * size + first + r];
		}
	}
	blocks[(first + r0) * FACTOR_BLOCK + c] =
		r0 <= c ? (float)work[(first + r0) * size + first + c] : 0.0f;
	__syncthreads();
	for (long i = r0; i < first + FACTOR_BLOCK; i += FACTOR_BLOCK) {
		double sum = 0.0;
		for (long k = i > first ? i - first : 0; k <= c; k++)
			sum = fma(work[i * size + first + k], inverse[k][c],
				  sum);
		packed[packed_row(i, size) + first + c -
		       i / FACTOR_BLOCK * FACTOR_BLOCK] = (float)sum;
	}
}

/* w13's bfloat16 bits from the pack's two E2M1 matrices, an entry a thread (ozaki_w13_entry) */
__global__ void __launch_bounds__(LINEAR_THREADS)
	w13_kernel(const uint8_t *w1, const uint8_t *w3, int hidden,
		   int intermediate, const int *code_places,
		   const int *scale_places, uint16_t *w13)
{
	const long place = (long)blockIdx.x * LINEAR_THREADS + threadIdx.x;
	if (place >= W13_PROJECTIONS * intermediate * hidden)
		return;
	w13[place] = ozaki_w13_entry(w1, w3, hidden, intermediate, code_places,
				     scale_places, place / hidden,
				     place % hidden);
}

static long padded(long count, long unit)
{
	return (count + unit - 1) / unit * unit;
}

/* the moduli's constants on the current card; their product for count */
static cudaError_t load_moduli(int count, uint64_t *product_low,
			       uint64_t *product_high)
{
	const uint16_t *moduli = ozaki_all_moduli;
	uint32_t table[OZAKI_MOST_MODULI], wraps[OZAKI_MOST_MODULI],
		inverses[OZAKI_MOST_MODULI][OZAKI_MOST_MODULI] = {};
	unsigned __int128 product = 1;
	for (int index = 0; index < OZAKI_MOST_MODULI; index++) {
		table[index] = moduli[index];
		wraps[index] = (uint32_t)((1ull << WORD_BITS) % moduli[index]);
		for (int lower = 0; lower < index; lower++)
			inverses[index][lower] =
				ozaki_inverse(moduli[lower], moduli[index]);
		if (index < count)
			product *= moduli[index];
	}
	*product_low = (uint64_t)product;
	*product_high = (uint64_t)(product >> WIDE_BITS);
	cudaError_t status =
		cudaMemcpyToSymbol(modulus_of, table, sizeof table);
	if (!status)
		status = cudaMemcpyToSymbol(wrap_of, wraps, sizeof wraps);
	if (!status)
		status = cudaMemcpyToSymbol(inverse_of, inverses,
					    sizeof inverses);
	return status;
}

/* a call's device buffers: bytes held now, peak the most at once (the footprint); a released buffer's slot is taken
 * again, and a buffer past ALLOCATION_SLOTS live ones is refused (the fused down factor takes 19 in all, 9 at once) */
struct allocations {
	void *pointers[ALLOCATION_SLOTS];
	long sizes[ALLOCATION_SLOTS];
	int count;
	long bytes, peak;
	cudaError_t status;
	template <typename T> T *get(long items)
	{
		int slot = 0;
		while (slot < count && pointers[slot])
			slot++;
		if (!status && slot == ALLOCATION_SLOTS)
			status = cudaErrorMemoryAllocation;
		void *pointer = nullptr;
		if (!status)
			status = cudaMalloc(&pointer, items * sizeof(T));
		if (!status) {
			pointers[slot] = pointer;
			sizes[slot] = items * sizeof(T);
			count = slot == count ? count + 1 : count;
			bytes += items * sizeof(T);
			peak = bytes > peak ? bytes : peak;
		}
		return (T *)pointer;
	}
	void release(const void *pointer)
	{
		for (int index = 0; index < count; index++)
			if (pointer && pointers[index] == pointer) {
				cudaFree(pointers[index]);
				bytes -= sizes[index];
				pointers[index] = nullptr;
			}
	}
	~allocations()
	{
		for (int index = 0; index < count; index++)
			cudaFree(pointers[index]);
	}
};

/* the moduli a launch takes: as many residue sets of bytes each as the budget holds */
static int group_of(long bytes, int count)
{
	const long group = residue_budget / bytes;
	return group < 1 ? 1 : group > count ? count : (int)group;
}

/* every remainder of a source's operands against themselves (TRIANGLE: a Gram's upper tiles; signs: its rotated
 * rows, largest_a the blocks') or of two sources' products, moduli 0..count-1, group a launch (residues: group sets
 * of a's then b's) */
template <bool TRIANGLE, typename SourceA, typename SourceB>
static cudaError_t
remainders_of(const SourceA &a, long a_padded, const int *largest_a,
	      const SourceB &b, long b_padded, const int *largest_b,
	      long depth_padded, int operand_bits, int count, int group,
	      int8_t *residues, uint8_t *remainders, int tile_count,
	      const uint32_t *signs)
{
	const long a_bytes = a_padded * depth_padded,
		   b_bytes = TRIANGLE ? 0 : b_padded * depth_padded;
	int8_t *b_residues = TRIANGLE ? residues : residues + group * a_bytes;
	cudaFuncSetAttribute(remainders_kernel<TRIANGLE>,
			     cudaFuncAttributeMaxDynamicSharedMemorySize,
			     SHARED_BYTES);
	for (int first = 0; first < count; first += group) {
		const int now = count - first < group ? count - first : group;
		/* clang-format off */
		if (TRIANGLE && signs)
			rotated_residues_kernel<<<dim3(a_padded / OZAKI_ROTATION, depth_padded / ROTATED_ROWS),
						  PANEL_THREADS>>>(
				a, largest_a, signs, operand_bits, first, now, a_padded, depth_padded, residues);
		else
			residues_kernel<<<dim3(a_padded / PANEL, depth_padded / PANEL), PANEL_THREADS>>>(
				a, largest_a, operand_bits, first, now, a_padded, depth_padded, residues);
		if (!TRIANGLE)
			residues_kernel<<<dim3(b_padded / PANEL, depth_padded / PANEL), PANEL_THREADS>>>(
				b, largest_b, operand_bits, first, now, b_padded, depth_padded, b_residues);
		remainders_kernel<TRIANGLE><<<dim3(tile_count, 1, now), THREADS, SHARED_BYTES>>>(
			residues, b_residues, depth_padded, a_bytes, TRIANGLE ? a_bytes : b_bytes,
			(int)(b_padded / TILE), tile_count, first,
			remainders + (long)first * tile_count * TILE_ENTRIES);
		/* clang-format on */
	}
	return cudaGetLastError();
}

/* the Gram of a source's rows (operands its columns; signs on the card: rotated) on the card, its scratch released:
 * both triangles, or (packed) the upper triangle's rows one after another; nullptr on an error (memory.status) */
template <typename Source>
static double *gram_on_card(allocations &memory, const Source &source,
			    long rows, long columns, int operand_bits,
			    const uint32_t *signs, bool packed)
{
	uint16_t moduli[OZAKI_MOST_MODULI];
	const int count = ozaki_moduli(
		operand_bits + (signs ? OZAKI_ROTATION_BITS : 0), rows, moduli);
	uint64_t product_low, product_high;
	cudaError_t status = load_moduli(count, &product_low, &product_high);
	const long columns_padded = padded(columns, TILE),
		   depth_padded = padded(rows, DEPTH);
	const int tiles = (int)(columns_padded / TILE),
		  tile_count = tiles * (tiles + 1) / HALVES;
	const int group = group_of(columns_padded * depth_padded, count);
	int *largest = memory.get<int>(columns_padded);
	int *scale = signs ? memory.get<int>(columns_padded) : largest;
	int8_t *residues =
		memory.get<int8_t>(group * columns_padded * depth_padded);
	uint8_t *remainders =
		memory.get<uint8_t>((long)count * tile_count * TILE_ENTRIES);
	double *gram = memory.get<double>(
		packed ? columns * (columns + 1) / HALVES : columns * columns);
	if (!memory.status)
		memory.status = status;
	if (memory.status)
		return nullptr;
	cudaMemset(largest, 0, columns_padded * sizeof *largest);
	/* clang-format off */
	exponents_kernel<<<dim3(columns_padded / PANEL, depth_padded / PANEL), PANEL_THREADS>>>(source, largest);
	if (signs)
		block_largest_kernel<<<(columns_padded + LINEAR_THREADS - 1) / LINEAR_THREADS, LINEAR_THREADS>>>(
			largest, columns_padded, scale);
	/* clang-format on */
	memory.status = remainders_of<true>(source, columns_padded, scale,
					    source, columns_padded, scale,
					    depth_padded, operand_bits, count,
					    group, residues, remainders,
					    tile_count, signs);
	if (memory.status)
		return nullptr;
	const long entries = (long)tile_count * TILE_ENTRIES;
	/* clang-format off */
	gram_kernel<<<(entries + LINEAR_THREADS - 1) / LINEAR_THREADS, LINEAR_THREADS>>>(
		remainders, tile_count, count, product_low, product_high, scale, operand_bits,
		signs ? OZAKI_ROTATION_BITS : 0, packed, columns, gram);
	/* clang-format on */
	for (const void *done :
	     { (const void *)largest, (const void *)scale,
	       (const void *)residues, (const void *)remainders })
		memory.release(done);
	memory.status = cudaGetLastError();
	return memory.status ? nullptr : gram;
}

/* the Gram to the host (packed: the upper triangle's rows into their places, the lower triangle untouched) */
static cudaError_t gram_to_host(const double *gram, long columns, bool packed,
				double *gram_host)
{
	if (!packed)
		return cudaMemcpy(gram_host, gram,
				  columns * columns * sizeof *gram,
				  cudaMemcpyDeviceToHost);
	const long upper = columns * (columns + 1) / HALVES;
	double *staging = (double *)malloc(upper * sizeof *staging);
	cudaError_t status = staging ? cudaMemcpy(staging, gram,
						  upper * sizeof *staging,
						  cudaMemcpyDeviceToHost) :
				       cudaErrorMemoryAllocation;
	for (long i = 0; !status && i < columns; i++)
		memcpy(gram_host + i * columns + i,
		       staging + i * columns - i * (i - 1) / HALVES,
		       (columns - i) * sizeof *staging);
	free(staging);
	return status;
}

/* a factor's request: H = G / total, blended with the card's prior when share < 1 (ozaki_blend); its ridge and
 * trailing products' bits; M and the blocks on the host */
struct factor_request {
	int device;
	double total, share, ridge;
	int operand_bits;
	float *factor_host, *blocks_host;
};

static float *prior_of[DEVICES];
static long prior_size_of[DEVICES];

/* H from the Gram on the card in place (work: [size][size], its upper triangle), then factor_of's M and blocks:
 * the panels from the last (ozaki_factor_reference's order), M = U blockdiag(U_bb)^-1 packed; M's upper part and
 * the blocks cross to the host. 0, the CUDA error, or OZAKI_NOT_POSITIVE_DEFINITE */
static int factor_on_card(allocations &memory, long size, double *work,
			  const factor_request &request)
{
	uint16_t moduli[OZAKI_MOST_MODULI];
	const int count =
		ozaki_moduli(request.operand_bits, FACTOR_PANEL, moduli);
	const float *prior = request.share < 1.0 ? prior_of[request.device] :
						   nullptr;
	if (!count || size % FACTOR_PANEL ||
	    (request.share < 1.0 &&
	     (!prior || prior_size_of[request.device] != size)))
		return (int)cudaErrorInvalidValue;
	uint64_t product_low, product_high;
	cudaError_t status = load_moduli(count, &product_low, &product_high);
	const long size_padded = padded(size, TILE),
		   packed_count = packed_row(size, size);
	const int tiles = (int)(size_padded / TILE);
	int *largest = memory.get<int>(size_padded);
	int *failed = memory.get<int>(1);
	int8_t *residues = memory.get<int8_t>(count * size_padded * DEPTH);
	uint8_t *remainders = memory.get<uint8_t>(
		(long)count * tiles * (tiles + 1) / HALVES * TILE_ENTRIES);
	float *packed = memory.get<float>(packed_count + size * FACTOR_BLOCK);
	if (!status)
		status = memory.status;
	if (status)
		return (int)status;
	cudaMemset(failed, 0, sizeof *failed);
	cudaFuncSetAttribute(rows_panel_kernel,
			     cudaFuncAttributeMaxDynamicSharedMemorySize,
			     FACTOR_SHARED_BYTES);
	/* clang-format off */
	blend_kernel<<<(size * size + LINEAR_THREADS - 1) / LINEAR_THREADS, LINEAR_THREADS>>>(
		size, request.total, request.share, prior, work);
	ridge_kernel<<<1, LINEAR_THREADS>>>(size, request.ridge, work);
	/* clang-format on */
	for (long end = size; !status && end > 0; end -= FACTOR_PANEL) {
		const long start = end - FACTOR_PANEL,
			   start_padded = padded(start, TILE);
		const int tiles_now = (int)(start_padded / TILE),
			  tile_count = tiles_now * (tiles_now + 1) / HALVES;
		const double_panel panel = { work + start, start, FACTOR_PANEL,
					     size };
		/* clang-format off */
		diagonal_panel_kernel<<<1, FACTOR_PANEL>>>(size, end, work, failed);
		if (!start)
			break;
		rows_panel_kernel<<<(start + FACTOR_ROWS - 1) / FACTOR_ROWS, FACTOR_ROWS, FACTOR_SHARED_BYTES>>>(
			size, end, work);
		cudaMemset(largest, 0, start_padded * sizeof *largest);
		exponents_kernel<<<dim3(start_padded / PANEL, DEPTH / PANEL), PANEL_THREADS>>>(panel, largest);
		status = remainders_of<true>(panel, start_padded, largest, panel, start_padded, largest, DEPTH,
					     request.operand_bits, count, count, residues, remainders, tile_count,
					     nullptr);
		trailing_kernel<<<((long)tile_count * TILE_ENTRIES + LINEAR_THREADS - 1) / LINEAR_THREADS,
				  LINEAR_THREADS>>>(
			remainders, tile_count, count, product_low, product_high, largest, request.operand_bits, start,
			size, work);
		/* clang-format on */
	}
	/* clang-format off */
	factor_kernel<<<size / FACTOR_BLOCK, FACTOR_BLOCK * FACTOR_BLOCK>>>(size, work, packed, packed + packed_count);
	/* clang-format on */
	int failed_host = 0;
	if (!status)
		status = cudaMemcpy(&failed_host, failed, sizeof failed_host,
				    cudaMemcpyDeviceToHost);
	if (status || failed_host)
		return status ? (int)status : OZAKI_NOT_POSITIVE_DEFINITE;
	float *staging = (float *)malloc((packed_count + size * FACTOR_BLOCK) *
					 sizeof *staging);
	status = staging ? cudaMemcpy(staging, packed,
				      (packed_count + size * FACTOR_BLOCK) *
					      sizeof *staging,
				      cudaMemcpyDeviceToHost) :
			   cudaErrorMemoryAllocation;
	for (long i = 0; !status && i < size; i++) {
		const long band = i / FACTOR_BLOCK * FACTOR_BLOCK;
		memset(request.factor_host + i * size, 0,
		       band * sizeof *staging);
		memcpy(request.factor_host + i * size + band,
		       staging + packed_row(i, size),
		       (size - band) * sizeof *staging);
	}
	if (!status)
		memcpy(request.blocks_host, staging + packed_count,
		       size * FACTOR_BLOCK * sizeof *staging);
	free(staging);
	return (int)(status ? status : cudaGetLastError());
}

extern "C" void ozaki_cuda_upper(int on)
{
	upper_only = on;
}

extern "C" void ozaki_cuda_budget(long bytes)
{
	residue_budget = bytes > 0 ? bytes : OZAKI_RESIDUE_BUDGET;
}

extern "C" long ozaki_cuda_footprint(void)
{
	return last_footprint;
}

/* the signs' words on the card (none: nullptr) */
static uint32_t *signs_on_card(allocations &memory, const uint32_t *signs_host,
			       long count)
{
	if (!signs_host)
		return nullptr;
	const long words = (count + WORD_BITS - 1) / WORD_BITS;
	uint32_t *signs = memory.get<uint32_t>(words);
	if (!memory.status)
		memory.status = cudaMemcpy(signs, signs_host,
					   words * sizeof *signs,
					   cudaMemcpyHostToDevice);
	return signs;
}

/* a host buffer of count items on the card in memory's slots (nullptr on an error: memory.status) */
template <typename T>
static T *uploaded(allocations &memory, const T *host, long count)
{
	T *card = memory.get<T>(count);
	if (!memory.status)
		memory.status = cudaMemcpy(card, host, count * sizeof *card,
					   cudaMemcpyHostToDevice);
	return memory.status ? nullptr : card;
}

/* whether b and a count of rows (rotated: the columns in whole blocks) are within the moduli's reach */
static bool fits(int operand_bits, long rows, long columns, bool rotated)
{
	uint16_t moduli[OZAKI_MOST_MODULI];
	return rows > 0 && columns > 0 &&
	       ozaki_moduli(operand_bits + (rotated ? OZAKI_ROTATION_BITS : 0),
			    rows, moduli) &&
	       (!rotated || columns % OZAKI_ROTATION == 0);
}

/* the down Gram's arguments within reach: the product's moduli from the hidden depth, the Gram's from the rows */
static bool down_fits(int operand_bits, long rows, int hidden, int intermediate,
		      bool rotated)
{
	uint16_t moduli[OZAKI_MOST_MODULI];
	return hidden > 0 && ozaki_moduli(operand_bits, hidden, moduli) &&
	       fits(operand_bits, rows, intermediate, rotated);
}

/* an expert's rows on the card: a call's own uploads or ozaki_cuda_rows' kept ones */
struct card_rows {
	const uint16_t *x;
	const float *weights;
	long rows;
	int hidden;
};

/* the input Gram of rows on the card (signs: rotated), then its factor (request) or the host's copy; a call's own
 * rows released after the Gram */
static int input_gram_of(allocations &memory, const card_rows &rows,
			 const uint32_t *signs_host, int operand_bits,
			 double *gram_host, const factor_request *request)
{
	const uint32_t *signs = signs_on_card(memory, signs_host, rows.hidden);
	const bool packed = upper_only && !request;
	double *gram =
		memory.status ?
			nullptr :
			gram_on_card(memory,
				     weighted_rows{ rows.x, rows.weights,
						    rows.rows, rows.hidden },
				     rows.rows, rows.hidden, operand_bits,
				     signs, packed);
	memory.release(rows.x);
	memory.release(rows.weights);
	if (!gram)
		return (int)memory.status;
	return request ?
		       factor_on_card(memory, rows.hidden, gram, *request) :
		       (int)gram_to_host(gram, rows.hidden, packed, gram_host);
}

static int input_gram(int device, long rows, int columns,
		      const uint16_t *x_host, const float *weights_host,
		      const uint32_t *signs_host, int operand_bits,
		      double *gram_host, const factor_request *request)
{
	if (!fits(operand_bits, rows, columns, signs_host))
		return (int)cudaErrorInvalidValue;
	cudaError_t status = cudaSetDevice(device);
	if (status)
		return (int)status;
	allocations memory = {};
	const uint16_t *x = uploaded(memory, x_host, rows * columns);
	const float *weights = uploaded(memory, weights_host, rows);
	const int result = memory.status ?
				   (int)memory.status :
				   input_gram_of(memory,
						 { x, weights, rows, columns },
						 signs_host, operand_bits,
						 gram_host, request);
	last_footprint = memory.peak;
	return result;
}

extern "C" int ozaki_cuda_input_gram(int device, long rows, int columns,
				     const uint16_t *x_host,
				     const float *weights_host,
				     int operand_bits, double *gram_host)
{
	return input_gram(device, rows, columns, x_host, weights_host, nullptr,
			  operand_bits, gram_host, nullptr);
}

extern "C" int ozaki_cuda_rotated_input_gram(int device, long rows, int columns,
					     const uint16_t *x_host,
					     const float *weights_host,
					     const uint32_t *signs_host,
					     int operand_bits,
					     double *gram_host)
{
	return input_gram(device, rows, columns, x_host, weights_host,
			  signs_host, operand_bits, gram_host, nullptr);
}

/* the down Gram of rows on the card: w13 on the card (w13_card) or uploaded from w13_host, the product's
 * activations a in row chunks, then their Gram (signs: rotated) and its factor (request) or the host's copy; a
 * call's own buffers released as soon as done with */
static int down_gram_of(allocations &memory, const card_rows &rows,
			int intermediate, const uint16_t *w13_card,
			const uint16_t *w13_host, float limit,
			const uint32_t *signs_host, int operand_bits,
			double *gram_host, const factor_request *request)
{
	uint16_t moduli[OZAKI_MOST_MODULI];
	const int count = ozaki_moduli(operand_bits, rows.hidden, moduli);
	uint64_t product_low, product_high;
	if (!memory.status)
		memory.status = load_moduli(count, &product_low, &product_high);
	const long outputs = W13_PROJECTIONS * intermediate,
		   outputs_padded = padded(outputs, TILE),
		   rows_padded = padded(rows.rows, TILE),
		   depth_padded = padded(rows.hidden, DEPTH);
	/* rows a pass: the remainders of count moduli within the budget, whole tiles */
	long chunk_rows =
		residue_budget / (count * outputs_padded) / TILE * TILE;
	chunk_rows = chunk_rows < TILE	      ? TILE :
		     chunk_rows > rows_padded ? rows_padded :
						chunk_rows;
	const int tiles_n = (int)(outputs_padded / TILE),
		  tile_count = (int)(chunk_rows / TILE) * tiles_n;
	const uint16_t *w13 =
		w13_card ? w13_card :
			   uploaded(memory, w13_host, outputs * rows.hidden);
	int *largest_x = memory.get<int>(rows_padded);
	int *largest_w = memory.get<int>(outputs_padded);
	double *a = memory.get<double>(rows.rows * intermediate);
	uint8_t *remainders =
		memory.get<uint8_t>((long)count * tile_count * TILE_ENTRIES);
	const int group =
		group_of((chunk_rows + outputs_padded) * depth_padded, count);
	int8_t *residues = memory.get<int8_t>(
		group * (chunk_rows + outputs_padded) * depth_padded);
	const uint32_t *signs = signs_on_card(memory, signs_host, intermediate);
	if (memory.status)
		return (int)memory.status;
	cudaMemset(largest_x, 0, rows_padded * sizeof *largest_x);
	cudaMemset(largest_w, 0, outputs_padded * sizeof *largest_w);
	const bfloat16_rows matrix = { w13, outputs, rows.hidden };
	/* clang-format off */
	exponents_kernel<<<dim3(rows_padded / PANEL, depth_padded / PANEL), PANEL_THREADS>>>(
		bfloat16_rows{ rows.x, rows.rows, rows.hidden }, largest_x);
	exponents_kernel<<<dim3(outputs_padded / PANEL, depth_padded / PANEL), PANEL_THREADS>>>(matrix, largest_w);
	/* clang-format on */
	for (long first_row = 0; !memory.status && first_row < rows.rows;
	     first_row += chunk_rows) {
		const long now = rows.rows - first_row < chunk_rows ?
					 rows.rows - first_row :
					 chunk_rows;
		const bfloat16_rows inputs = { rows.x + first_row * rows.hidden,
					       now, rows.hidden };
		memory.status = remainders_of<false>(
			inputs, chunk_rows, largest_x + first_row, matrix,
			outputs_padded, largest_w, depth_padded, operand_bits,
			count, group, residues, remainders, tile_count,
			nullptr);
		/* clang-format off */
		activation_kernel<<<(now * intermediate + LINEAR_THREADS - 1) / LINEAR_THREADS, LINEAR_THREADS>>>(
			remainders, tiles_n, tile_count, count, product_low, product_high, largest_x, largest_w,
			operand_bits, now, first_row, intermediate, rows.weights, (double)limit, a);
		/* clang-format on */
		if (!memory.status)
			memory.status = cudaDeviceSynchronize();
	}
	/* the product's buffers: the Gram needs a alone */
	for (const void *done :
	     { (const void *)rows.x, (const void *)w13,
	       (const void *)remainders, (const void *)residues,
	       (const void *)largest_x, (const void *)largest_w })
		memory.release(done);
	const bool packed = upper_only && !request;
	double *gram =
		memory.status ?
			nullptr :
			gram_on_card(memory,
				     double_rows{ a, rows.rows, intermediate },
				     rows.rows, intermediate, operand_bits,
				     signs, packed);
	memory.release(a);
	memory.release(rows.weights);
	if (!gram)
		return (int)memory.status;
	return request ?
		       factor_on_card(memory, intermediate, gram, *request) :
		       (int)gram_to_host(gram, intermediate, packed, gram_host);
}

static int down_gram(int device, long rows, int hidden, int intermediate,
		     const uint16_t *x_host, const float *weights_host,
		     const uint16_t *w13_host, float limit,
		     const uint32_t *signs_host, int operand_bits,
		     double *gram_host, const factor_request *request)
{
	if (!down_fits(operand_bits, rows, hidden, intermediate, signs_host))
		return (int)cudaErrorInvalidValue;
	cudaError_t status = cudaSetDevice(device);
	if (status)
		return (int)status;
	allocations memory = {};
	const uint16_t *x = uploaded(memory, x_host, rows * hidden);
	const float *weights = uploaded(memory, weights_host, rows);
	const int result = memory.status ?
				   (int)memory.status :
				   down_gram_of(memory,
						{ x, weights, rows, hidden },
						intermediate, nullptr, w13_host,
						limit, signs_host, operand_bits,
						gram_host, request);
	last_footprint = memory.peak;
	return result;
}

extern "C" int ozaki_cuda_down_gram(int device, long rows, int hidden,
				    int intermediate, const uint16_t *x_host,
				    const float *weights_host,
				    const uint16_t *w13_host, float limit,
				    int operand_bits, double *gram_host)
{
	return down_gram(device, rows, hidden, intermediate, x_host,
			 weights_host, w13_host, limit, nullptr, operand_bits,
			 gram_host, nullptr);
}

extern "C" int ozaki_cuda_rotated_down_gram(
	int device, long rows, int hidden, int intermediate,
	const uint16_t *x_host, const float *weights_host,
	const uint16_t *w13_host, float limit, const uint32_t *signs_host,
	int operand_bits, double *gram_host)
{
	return down_gram(device, rows, hidden, intermediate, x_host,
			 weights_host, w13_host, limit, signs_host,
			 operand_bits, gram_host, nullptr);
}

extern "C" int ozaki_cuda_prior(int device, int size, const float *prior_host)
{
	if (device < 0 || device >= DEVICES || size < 0)
		return (int)cudaErrorInvalidDevice;
	cudaError_t status = cudaSetDevice(device);
	if (status)
		return (int)status;
	cudaFree(prior_of[device]);
	prior_of[device] = nullptr;
	prior_size_of[device] = 0;
	if (!prior_host || !size)
		return 0;
	const long bytes = (long)size * size * sizeof *prior_host;
	status = cudaMalloc(&prior_of[device], bytes);
	if (!status)
		status = cudaMemcpy(prior_of[device], prior_host, bytes,
				    cudaMemcpyHostToDevice);
	if (!status)
		prior_size_of[device] = size;
	return (int)status;
}

extern "C" int ozaki_cuda_factor(int device, int size,
				 const double *hessian_host, double ridge,
				 int operand_bits, float *factor_host,
				 float *blocks_host)
{
	if (size < FACTOR_PANEL || size % FACTOR_PANEL)
		return (int)cudaErrorInvalidValue;
	cudaError_t status = cudaSetDevice(device);
	if (status)
		return (int)status;
	allocations memory = {};
	double *work = memory.get<double>((long)size * size);
	if (!memory.status)
		memory.status = cudaMemcpy(work, hessian_host,
					   (long)size * size * sizeof *work,
					   cudaMemcpyHostToDevice);
	const factor_request request = { device,     1.0,	   1.0,
					 ridge,	     operand_bits, factor_host,
					 blocks_host };
	const int factored =
		memory.status ? (int)memory.status :
				factor_on_card(memory, size, work, request);
	last_footprint = memory.peak;
	return factored;
}

extern "C" int ozaki_cuda_rotated_input_factor(
	int device, long rows, int columns, const uint16_t *x_host,
	const float *weights_host, const uint32_t *signs_host, int operand_bits,
	double total, double share, double ridge, int factor_bits,
	float *factor_host, float *blocks_host)
{
	const factor_request request = { device,     total,	  share,
					 ridge,	     factor_bits, factor_host,
					 blocks_host };
	return input_gram(device, rows, columns, x_host, weights_host,
			  signs_host, operand_bits, nullptr, &request);
}

extern "C" int ozaki_cuda_rotated_down_factor(
	int device, long rows, int hidden, int intermediate,
	const uint16_t *x_host, const float *weights_host,
	const uint16_t *w13_host, float limit, const uint32_t *signs_host,
	int operand_bits, double total, double ridge, int factor_bits,
	float *factor_host, float *blocks_host)
{
	const factor_request request = { device,     total,	  1.0,
					 ridge,	     factor_bits, factor_host,
					 blocks_host };
	return down_gram(device, rows, hidden, intermediate, x_host,
			 weights_host, w13_host, limit, signs_host,
			 operand_bits, nullptr, &request);
}

/* each card's kept rows (ozaki_cuda_rows) and w13 (ozaki_cuda_w13) */
static struct {
	uint16_t *x;
	float *weights;
	long rows;
	int hidden;
	uint16_t *w13;
	int w13_hidden, intermediate;
} kept_of[DEVICES];

static long kept_bytes(int device)
{
	return kept_of[device].rows *
		       (kept_of[device].hidden * (long)sizeof(uint16_t) +
			(long)sizeof(float)) +
	       W13_PROJECTIONS * (long)sizeof(uint16_t) *
		       kept_of[device].intermediate *
		       kept_of[device].w13_hidden;
}

extern "C" int ozaki_cuda_rows(int device, long rows, int hidden,
			       const uint16_t *x_host,
			       const float *weights_host)
{
	if (device < 0 || device >= DEVICES)
		return (int)cudaErrorInvalidDevice;
	cudaError_t status = cudaSetDevice(device);
	if (status)
		return (int)status;
	auto &kept = kept_of[device];
	cudaFree(kept.x);
	cudaFree(kept.weights);
	kept.x = nullptr;
	kept.weights = nullptr;
	kept.rows = kept.hidden = 0;
	if (!x_host || rows < 1)
		return 0;
	if (hidden < 1 || !weights_host)
		return (int)cudaErrorInvalidValue;
	uint16_t *x = nullptr;
	float *weights = nullptr;
	status = cudaMalloc(&x, rows * hidden * sizeof *x);
	if (!status)
		status = cudaMalloc(&weights, rows * sizeof *weights);
	if (!status)
		status = cudaMemcpy(x, x_host, rows * hidden * sizeof *x,
				    cudaMemcpyHostToDevice);
	if (!status)
		status = cudaMemcpy(weights, weights_host,
				    rows * sizeof *weights,
				    cudaMemcpyHostToDevice);
	if (status) {
		cudaFree(x);
		cudaFree(weights);
		return (int)status;
	}
	kept.x = x;
	kept.weights = weights;
	kept.rows = rows;
	kept.hidden = hidden;
	return 0;
}

extern "C" int ozaki_cuda_w13(int device, int hidden, int intermediate,
			      const uint8_t *w1_host, const uint8_t *w3_host,
			      const int *code_places_host,
			      const int *scale_places_host, uint16_t *w13_host)
{
	if (device < 0 || device >= DEVICES)
		return (int)cudaErrorInvalidDevice;
	cudaError_t status = cudaSetDevice(device);
	if (status)
		return (int)status;
	auto &kept = kept_of[device];
	cudaFree(kept.w13);
	kept.w13 = nullptr;
	kept.w13_hidden = kept.intermediate = 0;
	if (!w1_host)
		return 0;
	if (!w3_host || hidden < 1 || intermediate < 1 ||
	    hidden % OZAKI_E2M1_GROUP || intermediate % OZAKI_E2M1_TILE_ROWS)
		return (int)cudaErrorInvalidValue;
	const long values = (long)intermediate * hidden,
		   stored = values / OZAKI_E2M1_CODES_A_BYTE +
			    values / OZAKI_E2M1_GROUP;
	allocations memory = {};
	const uint8_t *w1 = uploaded(memory, w1_host, stored);
	const uint8_t *w3 = uploaded(memory, w3_host, stored);
	const int *code_places = uploaded(memory, code_places_host,
					  (long)OZAKI_E2M1_TILE_ROWS * hidden);
	const int *scale_places = uploaded(memory, scale_places_host,
					   (long)OZAKI_E2M1_TILE_ROWS * hidden /
						   OZAKI_E2M1_GROUP);
	uint16_t *w13 = nullptr;
	status = memory.status ? memory.status :
				 cudaMalloc(&w13, W13_PROJECTIONS * values *
							  sizeof *w13);
	/* clang-format off */
	if (!status)
		w13_kernel<<<(W13_PROJECTIONS * values + LINEAR_THREADS - 1) / LINEAR_THREADS, LINEAR_THREADS>>>(
			w1, w3, hidden, intermediate, code_places, scale_places, w13);
	/* clang-format on */
	if (!status)
		status = cudaGetLastError();
	if (!status && w13_host)
		status = cudaMemcpy(w13_host, w13,
				    W13_PROJECTIONS * values * sizeof *w13,
				    cudaMemcpyDeviceToHost);
	if (status) {
		cudaFree(w13);
		return (int)status;
	}
	kept.w13 = w13;
	kept.w13_hidden = hidden;
	kept.intermediate = intermediate;
	return 0;
}

extern "C" int
ozaki_cuda_resident_input_factor(int device, const uint32_t *signs_host,
				 int operand_bits, double total, double share,
				 double ridge, int factor_bits,
				 float *factor_host, float *blocks_host)
{
	if (device < 0 || device >= DEVICES)
		return (int)cudaErrorInvalidDevice;
	const auto &kept = kept_of[device];
	if (!kept.x || !fits(operand_bits, kept.rows, kept.hidden, signs_host))
		return (int)cudaErrorInvalidValue;
	cudaError_t status = cudaSetDevice(device);
	if (status)
		return (int)status;
	const factor_request request = { device,     total,	  share,
					 ridge,	     factor_bits, factor_host,
					 blocks_host };
	allocations memory = {};
	const int result = input_gram_of(
		memory, { kept.x, kept.weights, kept.rows, kept.hidden },
		signs_host, operand_bits, nullptr, &request);
	last_footprint = memory.peak + kept_bytes(device);
	return result;
}

extern "C" int ozaki_cuda_resident_down_factor(
	int device, int intermediate, const uint16_t *w13_host, float limit,
	const uint32_t *signs_host, int operand_bits, double total,
	double ridge, int factor_bits, float *factor_host, float *blocks_host)
{
	if (device < 0 || device >= DEVICES)
		return (int)cudaErrorInvalidDevice;
	const auto &kept = kept_of[device];
	if (!kept.x ||
	    (!w13_host && (!kept.w13 || kept.w13_hidden != kept.hidden ||
			   kept.intermediate != intermediate)) ||
	    !down_fits(operand_bits, kept.rows, kept.hidden, intermediate,
		       signs_host))
		return (int)cudaErrorInvalidValue;
	cudaError_t status = cudaSetDevice(device);
	if (status)
		return (int)status;
	const factor_request request = { device,     total,	  1.0,
					 ridge,	     factor_bits, factor_host,
					 blocks_host };
	allocations memory = {};
	const int result = down_gram_of(
		memory, { kept.x, kept.weights, kept.rows, kept.hidden },
		intermediate, w13_host ? nullptr : kept.w13, w13_host, limit,
		signs_host, operand_bits, nullptr, &request);
	last_footprint = memory.peak + kept_bytes(device);
	return result;
}
