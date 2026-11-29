/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The reference VL routing bias follows each typed image row, including delimiters. */
#include "ds41f_image_routing_records.h"
#include "models/deepseek_v41_flash/moe/ds41f_router.cuh"
/* the warp top-k (kernel_moe_top_k.cuh) on the model's weights and its picks' reference order (ds41f_router.cuh):
 * its instance names, for this include alone */
#define MOE_TOP_K_WEIGHT_EPSILON DS41F_ROUTER_WEIGHT_EPSILON
#define MOE_TOP_K_ROUTE_SCALE DS41F_ROUTE_SCALE
#define MOE_TOP_K_REFERENCE_PICKS DS41F_ROUTER_PICKS
#define MOE_TOP_K_REFERENCE_SUM(picked) DS41F_ROUTER_REFERENCE_SUM(picked)
#include "engine/library/moe/kernel_moe_top_k.cuh"
#undef MOE_TOP_K_WEIGHT_EPSILON
#undef MOE_TOP_K_ROUTE_SCALE
#undef MOE_TOP_K_REFERENCE_PICKS
#undef MOE_TOP_K_REFERENCE_SUM

extern "C" __global__ void
image_router_select(struct ds41f_image_router_arguments record,
		    unsigned char *arena)
{
	const struct ds41f_router_select_arguments arguments = record.base;
	__shared__ float affinities[LINEAR_MAXIMUM_ROWS * DS41F_ROUTER_EXPERTS],
		pair_weights[DS41F_ROUTER_MOST_PAIRS];
	__shared__ uint32_t pair_experts[DS41F_ROUTER_MOST_PAIRS],
		pair_is_first[DS41F_ROUTER_MOST_PAIRS];
	const struct step_block *const step =
		(const struct step_block *)(arena + arguments.step_offset);
	const uint32_t step_rows = step->row_count;
	const uint32_t live_rows = step_rows < arguments.row_count ?
					   step_rows :
					   arguments.row_count;
	const uint32_t warp = threadIdx.x / THREADS_PER_WARP,
		       pair = threadIdx.x,
		       pair_count = live_rows * DS41F_ROUTER_PICKS;
	LINEAR_DEVICE_CHECK(blockDim.x == ROUTER_THREADS &&
			    arguments.row_count <= LINEAR_MAXIMUM_ROWS &&
			    step_rows >= 1u &&
			    step_rows <= arguments.row_count &&
			    arguments.reference_order <= 1u);
	for (uint32_t index = threadIdx.x;
	     index < live_rows * DS41F_ROUTER_EXPERTS; index += blockDim.x) {
		const float score = ((
			const float *)(arena + arguments.scores_offset))[index];
		affinities[index] =
			sqrtf(score > DS41F_ROUTER_SOFTPLUS_THRESHOLD ?
				      score :
				      log1pf(expf(score)));
		((float *)(arena + arguments.affinities_offset))[index] =
			affinities[index];
	}
	__syncthreads();
	const struct step_row_record *const rows =
		(const struct step_row_record *)(step + 1);
	const uint64_t bias_offset =
		warp < live_rows && (rows[warp].flags & STEP_ROW_IMAGE) != 0 ?
			record.vision_bias_offset :
			arguments.bias_offset;
	DS41F_ROUTER_SELECT_JOBS(arguments,
				 (const float *)(arena + bias_offset),
				 DS41F_ROUTER_EXPERTS, DS41F_ROUTER_PICKS);
}

extern "C" __global__ void
image_router_wide_select(struct ds41f_image_router_wide_arguments record,
			 unsigned char *arena)
{
	const struct router_wide_arguments arguments = record.base;
	__shared__ float affinities[LINEAR_MAXIMUM_ROWS * DS41F_ROUTER_EXPERTS],
		weights[DS41F_ROUTER_MOST_PAIRS];
	__shared__ uint32_t experts[DS41F_ROUTER_MOST_PAIRS];
	const struct step_block *const step =
		(const struct step_block *)(arena + arguments.step_offset);
	const uint32_t step_rows = step->row_count;
	const uint32_t live_rows = step_rows < arguments.row_count ?
					   step_rows :
					   arguments.row_count;
	const uint32_t lane = threadIdx.x % THREADS_PER_WARP;
	const uint32_t first_row = blockIdx.y * LINEAR_MAXIMUM_ROWS,
		       warp = threadIdx.x / THREADS_PER_WARP;
	LINEAR_DEVICE_CHECK(blockDim.x == ROUTER_THREADS &&
			    step_rows <= arguments.row_count &&
			    arguments.row_count <= STEP_WIDE_MOST_ROWS &&
			    arguments.reference_order <= 1u);
	if (first_row >= live_rows) {
		return;
	}
	const uint32_t row_count = live_rows - first_row < LINEAR_MAXIMUM_ROWS ?
					   live_rows - first_row :
					   LINEAR_MAXIMUM_ROWS;
	for (uint32_t index = threadIdx.x;
	     index < row_count * DS41F_ROUTER_EXPERTS; index += blockDim.x) {
		const float score =
			((const float *)(arena + arguments.scores_offset))
				[first_row * DS41F_ROUTER_EXPERTS + index];
		affinities[index] =
			sqrtf(score > DS41F_ROUTER_SOFTPLUS_THRESHOLD ?
				      score :
				      log1pf(expf(score)));
		((float *)(arena + arguments.affinities_offset))
			[first_row * DS41F_ROUTER_EXPERTS + index] =
				affinities[index];
	}
	__syncthreads();
	if (warp < row_count) {
		const struct step_row_record *const rows =
			(const struct step_row_record *)(step + 1);
		const uint64_t bias_offset =
			(rows[first_row + warp].flags & STEP_ROW_IMAGE) != 0 ?
				record.vision_bias_offset :
				arguments.bias_offset;
		router_row<DS41F_ROUTER_EXPERTS, DS41F_ROUTER_PICKS>(
			affinities + warp * DS41F_ROUTER_EXPERTS,
			(const float *)(arena + bias_offset), lane,
			arguments.reference_order,
			experts + warp * DS41F_ROUTER_PICKS,
			weights + warp * DS41F_ROUTER_PICKS);
		if (lane < DS41F_ROUTER_PICKS) {
			const struct router_pick pick = {
				experts[warp * DS41F_ROUTER_PICKS + lane],
				weights[warp * DS41F_ROUTER_PICKS + lane]
			};
			((struct router_pick *)(arena + arguments.picks_offset))
				[(first_row + warp) * DS41F_ROUTER_PICKS + lane] =
					pick;
		}
	}
}
