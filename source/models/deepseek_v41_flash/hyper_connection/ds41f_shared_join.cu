/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_shared_join.cu: the module "ds41f_shared_join" (its _native form as the trunk's): the shared expert's down
 * fused with the FFN site's join (DESIGN_v2 6.1 K3). The shared join (ds41f_expert_join_records.h) is the product of
 * the shared expert's down, its block's tile computed and stored as a block of the product does it
 * (kernel_trunk_linear.cuh); then the block's threads join the tile (expert_join_values, ds41f_expert_join.cuh), its
 * values rounded from the chains as the product rounds what it stores: a block writes the streams (and the row
 * sums, where it is given their array) at its tile's coordinates alone. */
#include "models/deepseek_v41_flash/hyper_connection/ds41f_expert_join.cuh"
#include "engine/library/block_scaled_linear/kernel_trunk_linear.cuh"

/* The shared join: grid (DS41F_HIDDEN / 16), block of 32 S threads, 64 bytes of shared memory per thread.
 * Thread 2 r + h of the block joins values 8 h .. 8 h + 7 of the block's tile for row r. It takes them as
 * trunk_store_results rounds them, from the chains the product left in the block's shared memory behind its barrier
 * (output o of column r: lane 4 (o % 8) + r / 2, element 2 (o / 8) + r % 2): the bits it stores. */
template <uint32_t slice_count>
__device__ __forceinline__ void
expert_shared_join(struct ds41f_expert_shared_join_arguments arguments,
		   unsigned char *arena)
{
    extern __shared__ float slice_chains[];
    const uint32_t row_loads = DS41F_HYPER_ROW_THREADS,
		   tile_loads = OUTPUTS_PER_TILE / DS41F_JOIN_VALUES;
    const struct trunk_linear_quantized_arguments product = {
	    { arguments.weights_offset, 0 },
	    { arguments.output_offset, 0 },
	    arguments.codes_offset,
	    arguments.exponents_offset,
	    arguments.operands_offset,
	    { DS41F_HIDDEN, 0 },
	    arguments.input_size,
	    arguments.row_count
    };
    trunk_linear_quantized<slice_count>(product, arena, false, 0u, 0u);
    const uint32_t row = threadIdx.x / tile_loads, half = threadIdx.x % tile_loads;
    if (row < arguments.row_count) {
        const size_t load = (size_t)blockIdx.x * tile_loads + half;
        float shared_output[DS41F_JOIN_VALUES];
        for (uint32_t value = 0; value < DS41F_JOIN_VALUES; value++) {
            shared_output[value] = linear_bfloat16_value(linear_bfloat16_bits(linear_sum_of_slices<slice_count>(
                slice_chains, 0, value * LANES_PER_LANE_GROUP + row / COLUMNS_PER_LANE,
                half * COLUMNS_PER_LANE + row % COLUMNS_PER_LANE)));
        }
	expert_join_values(
		(const uint4 *)(arena + arguments.pair_output_offset) +
			(size_t)row * arguments.pairs_per_row * row_loads +
			load,
		arguments.pairs_per_row, shared_output,
		(const float *)(arena + arguments.post_offset) +
			(size_t)row * DS41F_JOIN_STREAMS,
		(const float *)(arena + arguments.comb_offset) +
			(size_t)row * DS41F_JOIN_STREAMS * DS41F_JOIN_STREAMS,
		(uint4 *)(arena + arguments.streams_offset) +
			(size_t)row * DS41F_JOIN_STREAMS * row_loads + load,
		arguments.row_sums_offset == DS41F_EXPERT_JOIN_NO_ROW_SUMS ?
			NULL :
			(float4 *)(arena + arguments.row_sums_offset) +
				((size_t)row * row_loads + load) *
					DS41F_JOIN_SUM_STORES);
    }
}

#define LINEAR_SLICE_STAMP(slices)                                             \
	extern "C" __global__ void expert_shared_join_##slices(                \
		struct ds41f_expert_shared_join_arguments arguments,                 \
		unsigned char *arena)                                          \
	{                                                                      \
		LINEAR_SLICED_BODY(slices, LINEAR_CLASS_120_EXACT_MOST_SLICES, \
				   expert_shared_join<slices>(arguments,       \
							      arena))          \
	}
LINEAR_EVERY_SLICE_COUNT
#undef LINEAR_SLICE_STAMP
