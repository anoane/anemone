/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The model's relaxed trunk products (sm_80), module ds41f_trunk_relaxed: kernel_trunk_relaxed.cuh with the model's
 * cone. */
#include "ds41f_linear_records.h"
#define TRUNK_RELAXED_CONE_FIRST_LAYER DS41F_CONE_FIRST_LAYER
#include "engine/library/block_scaled_linear/kernel_trunk_relaxed.cuh"
#include "engine/library/block_scaled_linear/kernel_ordered_tile.cuh"

/* Last reader of the attention rows. Convert once in place for all blocks of outputs. The grid covers the
 * entire input, each group of blocks taking its product's cone of 64 rows. */
extern "C" __global__ void
trunk_groups_half(struct trunk_relaxed_bfloat16_arguments a,
		  unsigned char *arena)
{
	const uint32_t per_tile =
		gridDim.x / (DS41F_PROMPT_ROWS / RELAXED_WIDE_ROWS_SMALL);
	if (relaxed_cone_skips<WARPS_ALONG_ROWS_SMALL>(
		    a.step_offset, a.cone_layer, arena, blockIdx.x / per_tile,
		    a.row_count))
		return;
	uint4 *const at = (uint4 *)(arena + a.values_offset) +
			  blockIdx.x * DS41F_HALF_THREADS + threadIdx.x;
	const uint4 v = *at;
	*at = make_uint4(relaxed_place_pair(v.x), relaxed_place_pair(v.y),
			 relaxed_place_pair(v.z), relaxed_place_pair(v.w));
}

template <uint32_t inputs, uint32_t outputs>
__device__ static __forceinline__ void
half_product(struct trunk_relaxed_bfloat16_arguments a, unsigned char *arena)
{
	if (relaxed_cone_skips<WARPS_ALONG_ROWS_SMALL>(a.step_offset,
						       a.cone_layer, arena,
						       blockIdx.x, a.row_count))
		return;
	constexpr bool grouped = inputs == DS41F_GROUP_INPUTS;
	if constexpr (!grouped) {
		a.input_size = inputs;
		a.output_size = outputs;
		a.segment_count = 1;
	}
	struct relaxed_wide_plan plan =
		relaxed_bfloat16_plan(&a, arena, blockIdx.y * WIDE_TILES);
	plan.input_size = inputs;
	plan.k_split_count = 1;
	plan.row_count = DS41F_PROMPT_ROWS;
	relaxed_wide_block<WARPS_ALONG_ROWS_SMALL, WARP_ROW_GROUPS,
			   REFERENCE_ORDER, BFLOAT16_ROWS, true, false, true,
			   false, !grouped>(&plan, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(WIDE_THREADS_SMALL,
					     WIDE_BLOCKS_ORDERED_SMALL)
	trunk_groups_product(struct trunk_relaxed_bfloat16_arguments a,
			     unsigned char *arena)
{
	half_product<DS41F_GROUP_INPUTS, DS41F_WIDEST_ROW>(a, arena);
}

extern "C" __global__ void __launch_bounds__(WIDE_THREADS_SMALL,
					     WIDE_BLOCKS_ORDERED_SMALL)
	trunk_rank_query(struct trunk_relaxed_bfloat16_arguments a,
			 unsigned char *arena)
{
	half_product<DS41F_QUERY_RANK, DS41F_RANK_HEAD_VALUES>(a, arena);
}

extern "C" __global__ void __launch_bounds__(WIDE_THREADS_SMALL,
					     WIDE_BLOCKS_ORDERED_SMALL)
	trunk_rank_output(struct trunk_relaxed_bfloat16_arguments a,
			  unsigned char *arena)
{
	half_product<DS41F_RANK_GROUP_VALUES, DS41F_HIDDEN>(a, arena);
}

/* The full query projection takes the carried operands, each warp reading its own two tiles of weights. */
extern "C" __global__ void __launch_bounds__(WIDE_THREADS_SMALL,
					     WIDE_BLOCKS_ORDERED_SMALL)
	trunk_query_product(struct trunk_relaxed_quantized_arguments a,
			    unsigned char *arena)
{
	if (relaxed_cone_skips<WARPS_ALONG_ROWS_SMALL>(a.step_offset,
						       a.cone_layer, arena,
						       blockIdx.x, a.row_count))
		return;
	struct relaxed_wide_plan plan =
		relaxed_quantized_plan(&a, arena, blockIdx.y * WIDE_TILES);
	plan.k_split_count = 1;
	plan.row_count = DS41F_PROMPT_ROWS;
	relaxed_wide_block<WARPS_ALONG_ROWS_SMALL, WARP_ROW_GROUPS,
			   REFERENCE_ORDER, QUANTIZED_ROWS, true, false, false,
			   true>(&plan, blockIdx.x);
}

/* DS41F_KERNEL_ORDERED_PAIR: grid y the blocks of 128 outputs of the first product, then those of the second, each
 * block that of its own launch; the results in whole words */
template <bool whole>
__device__ static __forceinline__ void
ordered_pair(struct trunk_ordered_pair_arguments pair, unsigned char *arena)
{
	struct trunk_relaxed_bfloat16_arguments own = pair.first;
	const uint32_t first_blocks = own.output_size / RELAXED_WIDE_OUTPUTS;
	struct relaxed_block_place place = relaxed_block_place_of();
	if constexpr (whole) {
		place.row_tile = blockIdx.x;
		place.output_block = blockIdx.y;
		own.row_count = DS41F_PROMPT_ROWS;
		own.k_split_count = 1;
	}
	if (place.output_block >= first_blocks) {
		place.output_block -= first_blocks;
		own.weights_offset = pair.second_weights_offset;
		own.output_offset = pair.second_output_offset;
		own.output_size =
			(gridDim.y - first_blocks) * RELAXED_WIDE_OUTPUTS;
	}
	if (relaxed_cone_skips<WARPS_ALONG_ROWS_SMALL>(
		    own.step_offset, own.cone_layer, arena, place.row_tile,
		    own.row_count))
		return;
	const struct relaxed_wide_plan plan = relaxed_bfloat16_plan(
		&own, arena, place.output_block * WIDE_TILES);
	relaxed_wide_block<WARPS_ALONG_ROWS_SMALL, WARP_ROW_GROUPS,
			   REFERENCE_ORDER, BFLOAT16_ROWS, true, true, false,
			   false, whole>(&plan, place.row_tile);
}

extern "C" __global__ void __launch_bounds__(WIDE_THREADS_SMALL,
					     WIDE_BLOCKS_ORDERED_SMALL)
	trunk_ordered_wide_bfloat16_64_pair(
		struct trunk_ordered_pair_arguments pair, unsigned char *arena)
{
	ordered_pair<false>(pair, arena);
}

extern "C" __global__ void __launch_bounds__(WIDE_THREADS_SMALL,
					     WIDE_BLOCKS_ORDERED_SMALL)
	trunk_pair_product(struct trunk_ordered_pair_arguments pair,
			   unsigned char *arena)
{
	ordered_pair<true>(pair, arena);
}

/* The ordered instance's products of a draft step's few rows (--step_shell_kernels), on class 80 alone: grid (tiles
 * of both matrices, groups of 8 rows), linear_ordered_tile in place of a stage of 64 rows. A column past the rows
 * takes its group's first one again and stores nothing. */
#define DRAFT_TILE_ARCHITECTURE 800
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == DRAFT_TILE_ARCHITECTURE
enum draft_tile_form {
	DRAFT_TILE_SLICES = 4,
	QKV_ROUNDS = 20,
	WO_B_ROUNDS = 8,
	DRAFT_TILE_TURNS = 1
};
struct draft_tile_results {
	uint16_t *output; /* of the tile in row 0 */
	uint32_t output_size, first_row, row_count;
	__device__ __forceinline__ void
	operator()(uint32_t row, uint32_t tile_output, float sum) const
	{
		if (first_row + row < row_count)
			output[(size_t)(first_row + row) * output_size +
			       tile_output] =
				(uint16_t)linear_bfloat16_bits(sum);
	}
};

template <uint32_t rounds>
__device__ static __forceinline__ void
draft_tile(const struct trunk_relaxed_quantized_arguments &arguments,
	   unsigned char *arena)
{
	constexpr uint32_t input_size =
		DRAFT_TILE_SLICES * rounds * VALUES_PER_LOAD;
	const uint32_t lane_index = threadIdx.x % THREADS_PER_WARP,
		       first_tiles =
			       arguments.output_size[0] / OUTPUTS_PER_TILE;
	const uint32_t matrix = blockIdx.x >= first_tiles ? 1u : 0u;
	const uint32_t tile = blockIdx.x - matrix * first_tiles,
		       output_size = matrix != 0 ? arguments.output_size[1] :
						   arguments.output_size[0],
		       first_row = blockIdx.y * LINEAR_MAXIMUM_ROWS,
		       row = first_row + lane_index / LANES_PER_LANE_GROUP;
	LINEAR_DEVICE_CHECK(
		blockDim.x == DRAFT_TILE_SLICES * THREADS_PER_WARP &&
		arguments.input_size == input_size &&
		arguments.k_split_count == 1u && arguments.cone_layer == 0 &&
		first_row < arguments.row_count);
	struct linear_lane lane;
	lane.column_count = LINEAR_MAXIMUM_ROWS;
	linear_lane_weights<LINEAR_WEIGHTS_E4M3>(
		&lane,
		arena + (matrix != 0 ? arguments.weights_offset[1] :
				       arguments.weights_offset[0]),
		output_size, input_size, tile, lane_index);
	/* the carried form reads the operands alone */
	linear_lane_quantized<LINEAR_FORM_CARRIED>(
		&lane, arena, arena, arena + arguments.operands_offset,
		input_size, lane_index % LANES_PER_LANE_GROUP,
		row < arguments.row_count ? row : first_row, 0, 0);
	const struct draft_tile_results results = {
		(uint16_t *)(arena + (matrix != 0 ?
					      arguments.output_offset[1] :
					      arguments.output_offset[0])) +
			tile * OUTPUTS_PER_TILE,
		output_size, first_row, arguments.row_count
	};
	linear_ordered_tile<DRAFT_TILE_SLICES, rounds, LINEAR_FORM_CARRIED,
			    DRAFT_TILE_TURNS>(lane, results);
}
#define DRAFT_TILE_FORM(name, rounds)                               \
	extern "C" __global__ void name(                            \
		struct trunk_relaxed_quantized_arguments arguments, \
		unsigned char *arena)                               \
	{                                                           \
		draft_tile<rounds>(arguments, arena);               \
	}
DRAFT_TILE_FORM(trunk_ordered_tile_quantized_4_n20, QKV_ROUNDS)
DRAFT_TILE_FORM(trunk_ordered_tile_quantized_4_n8, WO_B_ROUNDS)
#endif
