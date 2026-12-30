/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "ds41f_sum_fast_records.h"
#include "engine/library/tensor_parallel/tp_join_records.h"
#define FITQ2_MOE_HIDDEN DS41F_HIDDEN
#define FITQ2_MOE_ROUTES DS41F_EXPERTS_PER_ROW
#define FITQ2_MOE_PARTS_ALONE
#include "engine/library/fitq2/kernel_fitq2_moe.cuh"

#define SUM_ONES 0x01010101 /* four signed bytes for dp4a */

static __device__ __forceinline__ void
sum_store(unsigned char *out, unsigned rows, unsigned at, const float *v)
{
	float peak = FITQ2_LEAST_PEAK;
#pragma unroll
	for (unsigned k = 0; k < FITQ2_LANE_VALUES; k++)
		peak = fmaxf(peak, fabsf(v[k]));
#pragma unroll
	for (unsigned j = 1; j < FITQ2_WARP; j <<= 1)
		peak = fmaxf(peak, __shfl_xor_sync(FITQ2_WARP_LANES, peak, j));
	const float step = peak / FITQ2_MOST_CODE;
	uint32_t codes = 0;
#pragma unroll
	for (unsigned k = 0; k < FITQ2_LANE_VALUES; k++)
		codes |= ((uint32_t)fitq2_code_of_value(v[k], 1.f / step) &
			  UINT8_MAX)
			 << (k * CHAR_BIT);
	((uint32_t *)out)[at] = codes;
	if (at % FITQ2_WARP == 0)
		((float *)(out + rows * DS41F_HIDDEN))[at / FITQ2_WARP] = step;
}

/* One signed INT8 block per warp. Keep the full floating scale. Each
 * slab occupies a separate contiguous copy range. */
extern "C" __global__ void sum_pack(ds41f_sum_pack_arguments a,
				    unsigned char *arena)
{
	const unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
	const unsigned span = a.rows * DS41F_HIDDEN / FITQ2_LANE_VALUES;
	const unsigned at = i % span;
	unsigned char *const out =
		arena + a.output + (i / span) * a.rows * DS41F_SUM_CODE_BYTES;
	float v[FITQ2_LANE_VALUES];
	if (a.fp32) {
		const float4 x = ((const float4 *)(arena + a.input))[i];
		v[FITQ2_X] = x.x;
		v[FITQ2_Y] = x.y;
		v[FITQ2_Z] = x.z;
		v[FITQ2_W] = x.w;
	} else {
		const ushort4 x = ((const ushort4 *)(arena + a.input))[i];
		v[FITQ2_X] = linear_bfloat16_value(x.x);
		v[FITQ2_Y] = linear_bfloat16_value(x.y);
		v[FITQ2_Z] = linear_bfloat16_value(x.z);
		v[FITQ2_W] = linear_bfloat16_value(x.w);
	}
	sum_store(out, a.rows, at, v);
}

/* Each row carries its own scales. A rank receives only its live quarter.
 * READY orders the inbound copies. Use the same order and BF16 round
 * points as the owner sum or slab ring on the decoded inputs. */
#define UPPER_VECTORS (DS41F_HIDDEN / FITQ2_LANE_VALUES)
#define UPPER_OWNER_ROWS (TP2_JOIN_RING_SLAB_ROWS / DS41F_SUM_RANKS)
static __device__ __forceinline__ void upper_read(const unsigned char *src,
						  unsigned at, float *v)
{
	const char4 x = __ldcg(((const char4 *)src) + at);
	const float step =
		__ldcg((const float *)(src + DS41F_HIDDEN) + at / FITQ2_WARP);
	v[FITQ2_X] = x.x * step;
	v[FITQ2_Y] = x.y * step;
	v[FITQ2_Z] = x.z * step;
	v[FITQ2_W] = x.w * step;
}

extern "C" __global__ void sum_upper_fold(ds41f_upper_arguments a,
					  unsigned char *arena)
{
	const unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
	if (i >= a.rows * UPPER_VECTORS)
		return;
	const unsigned row = a.first + i / UPPER_VECTORS;
	const unsigned at = i % UPPER_VECTORS;
	const uint64_t offset = row * DS41F_SUM_CODE_BYTES;
	float v[FITQ2_LANE_VALUES] = {};
#pragma unroll
	for (unsigned j = 0; j < DS41F_SUM_RANKS; j++) {
		const unsigned rank =
			a.ring ? (a.rank + 1u + j) % DS41F_SUM_RANKS : j;
		float part[FITQ2_LANE_VALUES];
		upper_read(arena + a.input + rank * a.stride + offset, at,
			   part);
#pragma unroll
		for (unsigned k = 0; k < FITQ2_LANE_VALUES; k++) {
			const float x = linear_bfloat16_value(
				linear_bfloat16_bits(part[k]));
			const float y = __fadd_rn(v[k], x);
			v[k] = (a.ring || j + 1u == DS41F_SUM_RANKS) ?
				       linear_bfloat16_value(
					       linear_bfloat16_bits(y)) :
				       y;
		}
	}
	sum_store(arena + a.output + offset, 1u, at, v);
}

/* DONE makes every live owner segment available. Invert RING_PACK on
 * whole slabs while expanding into the ordinary BF16 result. */
extern "C" __global__ void sum_upper_expand(ds41f_upper_arguments a,
					    unsigned char *arena)
{
	const unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
	const unsigned row = a.first + i / UPPER_VECTORS;
	const unsigned source =
		a.ring ? (row % TP2_JOIN_RING_SLAB_ROWS / UPPER_OWNER_ROWS) *
					 (a.rows / DS41F_SUM_RANKS) +
				 (row / TP2_JOIN_RING_SLAB_ROWS) *
					 UPPER_OWNER_ROWS +
				 row % UPPER_OWNER_ROWS :
			 row;
	float v[FITQ2_LANE_VALUES];
	upper_read(arena + a.input + source * DS41F_SUM_CODE_BYTES,
		   i % UPPER_VECTORS, v);
	((ushort4 *)(arena + a.output))[a.first * UPPER_VECTORS + i] =
		make_ushort4(linear_bfloat16_bits(v[FITQ2_X]),
			     linear_bfloat16_bits(v[FITQ2_Y]),
			     linear_bfloat16_bits(v[FITQ2_Z]),
			     linear_bfloat16_bits(v[FITQ2_W]));
}

/* Gate and up see the same signs, transform and per-layer floor as the
 * four ranks. Send just the native operands and their forty steps. */
extern "C" __global__ void sum_encode(ds41f_sum_return_arguments a,
				      unsigned char *arena)
{
	fitq2_moe_record record = {};
	record.hidden_offset = a.hidden;
	record.input_signs_offset = a.signs;
	record.step_floor = a.floor;
	fitq2_workspace w = {};
	w.row_codes = (int8_t *)(arena + a.codes);
	w.row_steps = (float *)(arena + a.codes + a.rows * DS41F_HIDDEN);
	w.row_sums = (int32_t *)(arena + a.sums);
	const unsigned warp = threadIdx.x / FITQ2_WARP;
#pragma unroll 1
	for (unsigned b = 0; b < FITQ2_ROW_WARP_BLOCKS; b++)
		fitq2_row_block(record, w, arena, blockIdx.x,
				warp * FITQ2_ROW_WARP_BLOCKS + b);
}

/* In place of the first FITQ2 operands launch. Preserve the plain
 * launch's extra block for tables and the chunk's empty routes. */
extern "C" __global__ void __launch_bounds__(FITQ2_TABLE_THREADS)
	sum_unpack(fitq2_moe_record a, unsigned char *arena)
{
	const fitq2_workspace w = fitq2_workspace_of(a, arena);
	const bool plain = gridDim.x > a.row_count;
	if (plain && blockIdx.x == 0) {
		fitq2_tables(a, w);
		return;
	}
	const unsigned row = blockIdx.x - (plain ? 1u : 0u);
	if (!plain && threadIdx.x < FITQ2_MOE_ROUTES)
		w.routes[row * FITQ2_MOE_ROUTES + threadIdx.x] = {
			a.input_signs_offset, 0.f, FITQ2_MOE_NO_PLACE
		};
	const unsigned slab = a.row_count / DS41F_SUM_HALF_SLABS;
	const unsigned char *const src =
		arena + a.hidden_offset +
		(row / slab) * slab * DS41F_SUM_CODE_BYTES;
	for (unsigned i = threadIdx.x; i < DS41F_HIDDEN / FITQ2_LANE_VALUES;
	     i += blockDim.x) {
		const unsigned in =
			(row % slab) * (DS41F_HIDDEN / FITQ2_LANE_VALUES) + i;
		const unsigned out =
			row * (DS41F_HIDDEN / FITQ2_LANE_VALUES) + i;
		const uint32_t word = ((const uint32_t *)src)[in];
		((uint32_t *)w.row_codes)[out] = word;
		int32_t total = __dp4a((int)word, SUM_ONES, 0);
#pragma unroll
		for (unsigned j = 1; j < FITQ2_WARP; j <<= 1)
			total += __shfl_xor_sync(FITQ2_WARP_LANES, total, j);
		if (i % FITQ2_WARP == 0) {
			w.row_steps[out / FITQ2_WARP] = ((
				const float *)(src +
					       slab * DS41F_HIDDEN))[in /
								     FITQ2_WARP];
			w.row_sums[out / FITQ2_WARP] = total;
		}
	}
}

extern "C" __global__ void sum_fold(ds41f_sum_fold_arguments a,
				    unsigned char *arena)
{
	const unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
	const unsigned row = i / (DS41F_HIDDEN / FITQ2_LANE_VALUES);
	const unsigned owner = (row % TP2_JOIN_RING_SLAB_ROWS) /
			       (TP2_JOIN_RING_SLAB_ROWS / DS41F_SUM_RANKS);
	float v[FITQ2_LANE_VALUES] = {};
#pragma unroll
	for (unsigned j = 0; j < DS41F_SUM_RANKS; j++) {
		const unsigned rank =
			a.ring ? (owner + 1u + j) % DS41F_SUM_RANKS : j;
		const unsigned char *const src =
			arena + a.input + rank * a.plane;
		float part[FITQ2_LANE_VALUES];
		if (a.packed) {
			const char4 x = ((const char4 *)src)[i];
			const float scale =
				((const float *)(src + a.rows * DS41F_HIDDEN))
					[i / FITQ2_WARP];
			part[FITQ2_X] = x.x * scale;
			part[FITQ2_Y] = x.y * scale;
			part[FITQ2_Z] = x.z * scale;
			part[FITQ2_W] = x.w * scale;
		} else {
			const float4 x = ((const float4 *)src)[i];
			part[FITQ2_X] = x.x;
			part[FITQ2_Y] = x.y;
			part[FITQ2_Z] = x.z;
			part[FITQ2_W] = x.w;
		}
		if (a.partial) {
			const ushort4 shared =
				((const ushort4
					  *)(arena + a.partial +
					     rank * a.rows * DS41F_SUM_SLOTS *
						     DS41F_SUM_ROW_BYTES))[i];
			part[FITQ2_X] += linear_bfloat16_value(shared.x);
			part[FITQ2_Y] += linear_bfloat16_value(shared.y);
			part[FITQ2_Z] += linear_bfloat16_value(shared.z);
			part[FITQ2_W] += linear_bfloat16_value(shared.w);
		}
#pragma unroll
		for (unsigned k = 0; k < FITQ2_LANE_VALUES; k++) {
			const float x =
				a.ring ?
					linear_bfloat16_value(
						linear_bfloat16_bits(part[k])) :
					part[k];
			const float y = __fadd_rn(v[k], x);
			v[k] = a.ring ? linear_bfloat16_value(
						linear_bfloat16_bits(y)) :
					y;
		}
	}
	((ushort4 *)(arena + a.output))[i] =
		make_ushort4(linear_bfloat16_bits(v[FITQ2_X]),
			     linear_bfloat16_bits(v[FITQ2_Y]),
			     linear_bfloat16_bits(v[FITQ2_Z]),
			     linear_bfloat16_bits(v[FITQ2_W]));
}
