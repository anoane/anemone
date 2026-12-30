/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_prefill_math.cu: prompt products with a continuous FP32 accumulator on class 80.
 * The order is fixed by the shape, independent of block order, placement and the rows beside it.
 */
#include "ds41f_prefill_math_records.h"
#include "engine/library/kernel_mma_common.cuh"

namespace
{
#define MIX_PENDING_EXCEPT \
	2u /* wait for the oldest stage and leave a free stage */
#define MIX_SWIZZLE_ROWS 2u
using value = uint16_t;
using index_t = uint32_t;
using product = struct ds41f_math_arguments;
constexpr index_t inputs = DS41F_MATH_INPUTS;
constexpr index_t warp_size = THREADS_PER_WARP;
constexpr index_t chunk = sizeof(uint4) / sizeof(value),
		  pieces = inputs / chunk;
constexpr index_t tile = OUTPUTS_PER_TILE, half_tile = OUTPUTS_PER_HALF_TILE;
constexpr index_t columns = COLUMNS_PER_LANE, values = ELEMENTS_PER_LANE;
constexpr index_t lanes = LANES_PER_LANE_GROUP;
static_assert(inputs == VALUES_PER_BLOCK && pieces == lanes &&
		      DS41F_HIDDEN % inputs == 0 &&
		      DS41F_EXPERTS % DS41F_ROUTE_OUTPUTS == 0 &&
		      DS41F_MATH_ROWS * DS41F_EXPERTS % DS41F_ROUTE_THREADS ==
			      0,
	      "whole tiles");

__device__ static __forceinline__ index_t place(index_t row, index_t part)
{
	return pieces * row + (part ^ ((row / MIX_SWIZZLE_ROWS) % pieces));
}
__device__ static __forceinline__ void fetch(uint4 *dst, const value *src)
{
	const index_t addr = __cvta_generic_to_shared(dst);
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(addr),
		     "l"(src)
		     : "memory");
}
__device__ static __forceinline__ void commit()
{
	asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int count> __device__ __forceinline__ void wait_stage()
{
	asm volatile("cp.async.wait_group %0;" ::"n"(count - MIX_PENDING_EXCEPT)
		     : "memory");
	__syncthreads();
}
__device__ static __forceinline__ uint4 fragment(const uint4 *sm, index_t row,
						 index_t j)
{
	const index_t addr = __cvta_generic_to_shared(sm + place(row, j));
	uint4 v;
	asm volatile(
		"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
		: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
		: "r"(addr));
	return v;
}
__device__ static __forceinline__ void step(float *s, uint4 w, index_t x,
					    index_t y)
{
	index_t a[WORDS_PER_PART] = { w.x, w.y, w.z, w.w };
	linear_tensor_core<LINEAR_FORM_CARRIED>(s, a, x, y);
}

#define ROUTER_TALL_RESIDENT 2u
#define ROUTER_SMALL_RESIDENT 3u
#define ROUTER_STAGES 3u
constexpr index_t router_k = DS41F_HIDDEN, router_n = DS41F_EXPERTS;
constexpr index_t router_tiles = router_k / inputs;
template <index_t m>
__device__ static __forceinline__ void router_load(uint4 *sm, const value *x,
						   const value *w, index_t k)
{
	const index_t r = threadIdx.x / pieces, j = threadIdx.x % pieces;
	const index_t col = k * inputs + j * chunk;
#pragma unroll
	for (index_t i = 0; i < m; i += DS41F_MATH_THREADS / pieces)
		fetch(sm + place(r + i, j), x + (r + i) * router_k + col);
#pragma unroll
	for (index_t i = 0; i < DS41F_ROUTE_OUTPUTS;
	     i += DS41F_MATH_THREADS / pieces)
		fetch(sm + m * pieces + place(r + i, j),
		      w + (r + i) * router_k + col);
}
template <index_t m>
__device__ __forceinline__ void route(product a, unsigned char *arena)
{
	constexpr index_t per_warp = DS41F_ROUTE_OUTPUTS * m /
				     DS41F_MATH_THREADS * warp_size /
				     DS41F_MATH_ROWS;
	constexpr index_t warp_columns = DS41F_ROUTE_OUTPUTS / per_warp;
	constexpr index_t row_tiles = DS41F_MATH_ROWS / tile,
			  col_tiles = per_warp / half_tile;
	constexpr index_t stride = (m + DS41F_ROUTE_OUTPUTS) * pieces;
	__shared__ uint4 buf[stride * ROUTER_STAGES];
	const index_t lane = threadIdx.x % warp_size,
		      warp = threadIdx.x / warp_size;
	const index_t r = blockIdx.x * m,
		      n = (blockIdx.y % (router_n / DS41F_ROUTE_OUTPUTS)) *
			  DS41F_ROUTE_OUTPUTS;
	const index_t part = blockIdx.y / (router_n / DS41F_ROUTE_OUTPUTS),
		      splits = a.splits;
	const index_t start = part * router_tiles / splits,
		      end = (part + 1) * router_tiles / splits;
	const index_t wr = warp / warp_columns * DS41F_MATH_ROWS,
		      wo = warp % warp_columns * per_warp;
	const auto x = (const value *)(arena + a.input) + r * router_k;
	const auto w = (const value *)(arena + a.weights) + n * router_k;
	float sums[row_tiles][col_tiles][values] = {};
#pragma unroll
	for (index_t i = 0; i < ROUTER_STAGES - 1; i++) {
		router_load<m>(buf + i * stride, x, w, start + i);
		commit();
	}
#pragma unroll 1
	for (index_t i = 0; i < end - start; i++) {
		wait_stage<ROUTER_STAGES>();
		if (start + i + ROUTER_STAGES - 1 < end)
			router_load<m>(buf + ((i + ROUTER_STAGES - 1) %
					      ROUTER_STAGES) *
						       stride,
				       x, w, start + i + ROUTER_STAGES - 1);
		commit();
		const auto sm = buf + (i % ROUTER_STAGES) * stride;
		uint4 b[col_tiles];
#pragma unroll
		for (index_t j = 0; j < col_tiles; j++)
			b[j] = fragment(sm + m * pieces,
					wo + j * half_tile + lane % half_tile,
					lane / half_tile);
#pragma unroll
		for (index_t t = 0; t < row_tiles; t++) {
			const uint4 lo = fragment(
				sm, wr + t * tile + lane % tile, lane / tile);
			const uint4 hi = fragment(sm,
						  wr + t * tile + lane % tile,
						  tile / chunk + lane / tile);
#pragma unroll
			for (index_t j = 0; j < col_tiles; j++) {
				step(sums[t][j], lo, b[j].x, b[j].y);
				step(sums[t][j], hi, b[j].z, b[j].w);
			}
		}
	}
	auto y = (float *)(arena + a.scratch) +
		 ((part * a.rows + r + wr) * router_n + n + wo);
#pragma unroll
	for (index_t t = 0; t < row_tiles; t++)
#pragma unroll
		for (index_t j = 0; j < col_tiles; j++)
#pragma unroll
			for (index_t l = 0; l < values; l += columns) {
				const index_t c =
					j * half_tile + lane % lanes * columns;
				const index_t rr = t * tile + lane / lanes +
						   (l / columns) * half_tile;
				*(float2 *)(y + rr * router_n + c) =
					make_float2(sums[t][j][l],
						    sums[t][j][l + 1]);
			}
}
}
extern "C" __global__ __launch_bounds__(
	DS41F_MATH_THREADS,
	ROUTER_TALL_RESIDENT) void prefill_route_tall(product a,
						      unsigned char *arena)
{
	route<DS41F_ROUTE_TALL>(a, arena);
}
extern "C" __global__ __launch_bounds__(
	DS41F_MATH_THREADS,
	ROUTER_SMALL_RESIDENT) void prefill_route_small(product a,
							unsigned char *arena)
{
	route<DS41F_MATH_ROWS>(a, arena);
}
extern "C" __global__ void prefill_route_reduce(product a, unsigned char *arena)
{
	const index_t i = blockIdx.x * DS41F_ROUTE_THREADS + threadIdx.x;
	const auto p = (const float *)(arena + a.scratch) + i;
	float sum = 0;
	for (index_t part = 0; part < a.splits; part++)
		sum += p[part * a.rows * router_n];
	((float *)(arena + a.output))[i] = sum;
}

namespace
{
#define FOLD_BIAS 70u
#define LAST_EXPONENT 254u
#define NEGATIVE_ZERO_PAIR 0x80008000u
#define REPEAT_HALF 0x10001u
#define HIGH_HALF_MASK 0xffff0000u
#define BF16_LOW_BITS 16u
#define PROJECT_RESIDENT 2u
#define PROJECT_UNSCALE 0x1p50f
using projection = struct ds41f_projection_arguments;
constexpr index_t weight_tile = OUTPUTS_PER_TILE * inputs;
constexpr index_t expand_warps = DS41F_EXPAND_THREADS / warp_size;
constexpr index_t m = DS41F_PROJECT_ROWS, n_tile = DS41F_PROJECT_OUTPUTS;
constexpr index_t steps = DS41F_PROJECT_STAGES, span = (m + n_tile) * pieces;
constexpr index_t side = DS41F_MATH_ROWS, stripes = side / half_tile,
		  bands = side / tile;
static_assert(DS41F_EXPAND_WEIGHTS == expand_warps * weight_tile &&
		      DS41F_EXPAND_VALUES == DS41F_EXPAND_THREADS * chunk &&
		      m * n_tile ==
			      side * side * DS41F_MATH_THREADS / warp_size &&
		      m * n_tile * sizeof(value) <= DS41F_PROJECT_SHARED,
	      "whole projections");
/* As in the carried relaxed product, a placed byte times 2^(code + 120 - 177) is the
 * weight times 2^-50. Keep the two BF16 operands in a common layout. */
__device__ static __forceinline__ index_t fold(index_t placed, index_t power)
{
	index_t result;
	asm("fma.rn.bf16x2 %0, %1, %2, %3;"
	    : "=r"(result)
	    : "r"(placed), "r"(power), "r"(NEGATIVE_ZERO_PAIR));
	return result;
}

__device__ static __forceinline__ value rounded(float f)
{
	value bits;
	asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(bits) : "f"(f));
	return isnan(f) ? (value)BFLOAT16_NOT_A_NUMBER : bits;
}

/* Undo the lane packing. A warp takes a full block of 16 outputs and 32 inputs.
 * Write a row at a time in 16-byte chunks, reading one scale per warp. */
__device__ static __forceinline__ void expand_weights(projection a,
						      unsigned char *arena)
{
	__shared__ uint4 buffer[expand_warps][weight_tile / chunk];
	const index_t t = threadIdx.x, lane = t % warp_size,
		      warp = t / warp_size;
	const index_t block_tile = blockIdx.x * expand_warps + warp;
	const index_t blocks = a.inputs / inputs,
		      n = block_tile / blocks * OUTPUTS_PER_TILE;
	const unsigned char *matrix = arena + a.weights;
	const index_t code = matrix[a.outputs * a.inputs + n / inputs * blocks +
				    block_tile % blocks];
	const index_t exponent = min(code + FOLD_BIAS, LAST_EXPONENT);
	const index_t power =
		(exponent << CLASS_80_BFLOAT16_FIELD_SHIFT) * REPEAT_HALF;
	const uint4 v = ((const uint4 *)matrix)[block_tile * warp_size + lane];
	const index_t words[] = { v.x, v.y, v.z, v.w };
	auto pairs = (index_t *)buffer[warp];
#pragma unroll
	for (index_t j = 0; j < pieces; j++) {
		index_t low, high;
		linear_place_e4m3(words[j], E4M3_BFLOAT16_BIT, &low, &high);
		const index_t pos = (lane / lanes) * (inputs / columns) +
				    j * lanes + lane % lanes;
		pairs[pos] = fold(low, power);
		pairs[pos + weight_tile / values] = fold(high, power);
	}
	__syncwarp();
	auto dest = (uint4 *)(arena + a.expanded);
#pragma unroll
	for (index_t part = 0; part < weight_tile / chunk; part += warp_size) {
		const index_t j = part + lane;
		dest[(n + j / pieces) * (a.inputs / chunk) +
		     (block_tile % blocks) * pieces + j % pieces] =
			buffer[warp][j];
	}
}

/* Preserve the FP16 rounding of unquantized BF16 rows, including half subnormals. */
__device__ static __forceinline__ void
expand_rows(projection a, unsigned char *arena, index_t block)
{
	const index_t at = block * DS41F_EXPAND_THREADS + threadIdx.x;
	const uint4 v = ((const uint4 *)(arena + a.input))[at];
	const index_t pairs[] = { v.x, v.y, v.z, v.w };
	index_t converted[pieces];
#pragma unroll
	for (index_t j = 0; j < pieces; j++) {
		const index_t pair = linear_place_bfloat16(pairs[j]);
		const float lo = __half2float(__ushort_as_half((value)pair));
		const float hi = __half2float(
			__ushort_as_half((value)(pair >> BF16_LOW_BITS)));
		converted[j] = (__float_as_uint(lo) >> BF16_LOW_BITS) |
			       (__float_as_uint(hi) & HIGH_HALF_MASK);
	}
	auto dest = (value *)(arena + a.converted);
	((uint4 *)dest)[at] = make_uint4(converted[0], converted[1],
					 converted[columns],
					 converted[columns + 1]);
}

/* The final tile may have one warp pair of rows. The other pair reads the same
 * rows so every lane participates in the pipeline barriers. */
__device__ static __forceinline__ void project_load(uint4 *sm, const value *x,
						    const value *w,
						    index_t stride, index_t k,
						    index_t at, index_t valid)
{
	const index_t r = threadIdx.x / pieces, j = threadIdx.x % pieces,
		      col = at * inputs + j * chunk;
#pragma unroll
	for (index_t i = 0; i < m; i += DS41F_MATH_THREADS / pieces)
		fetch(sm + place(r + i, j),
		      x + ((r + i) & (valid - 1)) * stride + col);
#pragma unroll
	for (index_t i = 0; i < n_tile; i += DS41F_MATH_THREADS / pieces)
		fetch(sm + m * pieces + place(r + i, j), w + (r + i) * k + col);
}
} // namespace
extern "C" __global__ void prefill_weights(projection a, unsigned char *arena)
{
	expand_weights(a, arena);
}
extern "C" __global__ void prefill_values(projection a, unsigned char *arena)
{
	expand_rows(a, arena, blockIdx.x);
}

/* Weight fragments are A. A warp transposes its 64 by 64 output tile in the
 * retired stages and writes complete 16-byte segments to the row array. */
extern "C" __global__
__launch_bounds__(DS41F_MATH_THREADS,
		  PROJECT_RESIDENT) void prefill_project(projection a,
							 unsigned char *arena)
{
	extern __shared__ uint4 buf[];
	const index_t lane = threadIdx.x % warp_size,
		      warp = threadIdx.x / warp_size;
	const index_t wr = warp / (n_tile / side) * side,
		      wo = warp % (n_tile / side) * side;
	const index_t r = blockIdx.x * m, n = blockIdx.y * n_tile,
		      valid = min(m, a.rows - r);
	const index_t group = n / (a.outputs / a.groups);
	const auto x = (const value *)(arena + a.converted) +
		       (r * a.groups + group) * a.inputs;
	const auto w = (const value *)(arena + a.expanded) + n * a.inputs;
	const index_t count = a.inputs / inputs;
#pragma unroll
	for (index_t i = 0; i < steps - 1; i++) {
		project_load(buf + i * span, x, w, a.groups * a.inputs,
			     a.inputs, i, valid);
		commit();
	}
	float sum[bands][stripes][values] = {};
#pragma unroll 1
	for (index_t i = 0; i < count; i++) {
		wait_stage<steps>();
		if (i + steps - 1 < count)
			project_load(buf + ((i + steps - 1) % steps) * span, x,
				     w, a.groups * a.inputs, a.inputs,
				     i + steps - 1, valid);
		commit();
		const auto sm = buf + (i % steps) * span;
		uint4 b[stripes];
#pragma unroll
		for (index_t j = 0; j < stripes; j++)
			b[j] = fragment(sm,
					wr + half_tile * j + lane % half_tile,
					lane / half_tile);
#pragma unroll
		for (index_t t = 0; t < bands; t++) {
			const uint4 lo = fragment(sm + m * pieces,
						  wo + t * tile + lane % tile,
						  lane / tile);
			const uint4 hi = fragment(sm + m * pieces,
						  wo + t * tile + lane % tile,
						  tile / chunk + lane / tile);
#pragma unroll
			for (index_t j = 0; j < stripes; j++) {
				step(sum[t][j], lo, b[j].x, b[j].y);
				step(sum[t][j], hi, b[j].z, b[j].w);
			}
		}
	}
	__syncthreads();
	if (wr >= valid)
		return;
	auto held = (value *)buf + warp * side * side;
#pragma unroll
	for (index_t t = 0; t < bands; t++)
#pragma unroll
		for (index_t j = 0; j < stripes; j++)
#pragma unroll
			for (index_t l = 0; l < values; l++) {
				const index_t rr = j * half_tile +
						   lane % lanes * columns +
						   l % columns,
					      c = t * tile + lane / lanes +
						  l / columns * half_tile;
				held[rr * side + (c ^ ((lane % lanes) * chunk))] =
					rounded(sum[t][j][l] * PROJECT_UNSCALE);
			}
	__syncwarp();
	auto y = (value *)(arena + a.output) + (r + wr) * a.outputs + n + wo;
#pragma unroll
	for (index_t j = 0; j < side * side / (warp_size * chunk); j++) {
		const index_t rr = (j * warp_size + lane) / (side / chunk),
			      c = lane % (side / chunk) * chunk;
		*(uint4 *)(y + rr * a.outputs + c) =
			*(uint4 *)(held + rr * side +
				   (c ^ ((rr / columns) % lanes * chunk)));
	}
}

/* A high part and two rounded residuals preserve the low bits of the FP32 weights in the
 * normal range. The product adds their contributions in a fixed order in each K tile. */
extern "C" __global__ void prefill_expand(product a, unsigned char *arena)
{
	const index_t at = blockIdx.x * DS41F_EXPAND_THREADS + threadIdx.x;
	float f = ((const float *)(arena + a.weights))[at];
	auto dest = (value *)(arena + a.scratch);
#pragma unroll
	for (index_t p = 0; p < DS41F_MIX_PLANES; p++) {
		const value h = rounded(f);
		dest[p * DS41F_MIX_WEIGHTS + at] = h;
		f -= __uint_as_float((index_t)h << BF16_LOW_BITS);
	}
}

namespace
{
#define MIX_PIPELINE_STAGES 3u
#define MIX_RESIDENT_BLOCKS 3u
constexpr index_t rows = DS41F_MATH_ROWS;
constexpr index_t pitch = DS41F_MIX_PITCH, slices = DS41F_MIX_SLICES;
constexpr index_t groups = DS41F_MIXES / half_tile;
static_assert(groups *half_tile == DS41F_MIXES &&
		      tile * DS41F_MATH_THREADS / warp_size == rows,
	      "whole mix tiles");
static_assert(DS41F_MIXES < pitch &&
		      DS41F_MIX_WEIGHTS % DS41F_EXPAND_THREADS == 0,
	      "whole planes");
constexpr index_t mix_stages = MIX_PIPELINE_STAGES,
		  plane = DS41F_MIXES * pieces,
		  mix_stage_words = rows * pieces + DS41F_MIX_PLANES * plane,
		  mix_steps = DS41F_MIX_INPUTS / inputs / slices;
static_assert(mix_steps * inputs * slices == DS41F_MIX_INPUTS, "whole slices");

__device__ static __forceinline__ void mix_load(uint4 *sm, const value *x,
						const value *w, index_t tile)
{
	const index_t r = threadIdx.x / pieces, j = threadIdx.x % pieces;
	const index_t col = tile * inputs + j * chunk;
#pragma unroll
	for (index_t i = 0; i < rows; i += DS41F_MATH_THREADS / pieces)
		fetch(sm + place(r + i, j),
		      x + (r + i) * DS41F_MIX_INPUTS + col);
	if (r < DS41F_MIXES) {
#pragma unroll
		for (index_t p = 0; p < DS41F_MIX_PLANES; p++)
			fetch(sm + rows * pieces + p * plane + place(r, j),
			      w + p * DS41F_MIX_WEIGHTS + r * DS41F_MIX_INPUTS +
				      col);
	}
}
} // namespace

/* A warp owns 16 rows and all 24 outputs in a slice. Two additional instructions give the
 * diagonal of X X^T, the sum of squares. No partials are combined until every slice has finished. */
extern "C" __global__
__launch_bounds__(DS41F_MATH_THREADS,
		  MIX_RESIDENT_BLOCKS) void prefill_mix(product a,
							unsigned char *arena)
{
	__shared__ uint4 buf[mix_stages * mix_stage_words];
	const index_t warp = threadIdx.x / warp_size,
		      lane = threadIdx.x % warp_size;
	const index_t slice = blockIdx.y, start = slice * mix_steps;
	const value *x = (const value *)(arena + a.input) +
			 blockIdx.x * rows * DS41F_MIX_INPUTS;
	const value *w = (const value *)(arena + a.scratch);
	float sums[groups][values] = {}, lo[values] = {}, hi[values] = {};
#pragma unroll
	for (index_t i = 0; i < mix_stages - 1; i++) {
		mix_load(buf + i * mix_stage_words, x, w, start + i);
		commit();
	}
#pragma unroll 1
	for (index_t i = 0; i < mix_steps; i++) {
		wait_stage<mix_stages>();
		if (i + mix_stages - 1 < mix_steps)
			mix_load(buf + ((i + mix_stages - 1) % mix_stages) *
						 mix_stage_words,
				 x, w, start + i + mix_stages - 1);
		commit();
		const auto sm = buf + i % mix_stages * mix_stage_words;
		const uint4 left =
			fragment(sm, warp * tile + lane % tile, lane / tile);
		const uint4 right = fragment(sm, warp * tile + lane % tile,
					     tile / chunk + lane / tile);
#pragma unroll
		for (index_t p = 0; p < DS41F_MIX_PLANES; p++)
#pragma unroll
			for (index_t j = 0; j < groups; j++) {
				const auto b = fragment(
					sm + rows * pieces + p * plane,
					j * half_tile + lane % half_tile,
					lane / half_tile);
				step(sums[j], left, b.x, b.y);
				step(sums[j], right, b.z, b.w);
			}
		step(lo, left, left.x, left.z);
		step(lo, right, right.x, right.z);
		step(hi, left, left.y, left.w);
		step(hi, right, right.y, right.w);
	}
	const index_t first =
		slice * a.rows + blockIdx.x * rows + warp * tile + lane / lanes;
	float *dst = (float *)(arena + a.scratch + DS41F_MIX_WEIGHT_BYTES) +
		     first * pitch;
#pragma unroll
	for (index_t j = 0; j < groups; j++)
#pragma unroll
		for (index_t l = 0; l < values; l++)
			dst[(l / columns) * half_tile * pitch + j * half_tile +
			    lane % lanes * columns + l % columns] = sums[j][l];
	if (lane / half_tile == lane % lanes) {
		dst[DS41F_MIXES] = lane / lanes % columns ? lo[1] : lo[0];
		dst[half_tile * pitch + DS41F_MIXES] =
			lane / lanes % columns ? hi[values - 1] : hi[columns];
	}
}

extern "C" __global__ void prefill_mix_finish(product a, unsigned char *arena)
{
	const index_t r = blockIdx.x * DS41F_MIX_FINISH_ROWS +
			  threadIdx.x / warp_size,
		      c = threadIdx.x % warp_size;
	const float *partials =
		(const float *)(arena + a.scratch + DS41F_MIX_WEIGHT_BYTES);
	float s = 0;
#pragma unroll
	for (index_t j = 0; j < slices; j++)
		s += partials[(j * a.rows + r) * pitch + min(c, DS41F_MIXES)];
	const float q = __shfl_sync(UINT32_MAX, s, DS41F_MIXES);
	if (c < DS41F_MIXES)
		((float *)(arena + a.output))[r * DS41F_MIXES + c] =
			s * rsqrtf(q * (1.f / DS41F_MIX_INPUTS) +
				   DS41F_NORM_EPSILON);
}
