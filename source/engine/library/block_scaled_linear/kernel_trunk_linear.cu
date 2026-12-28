/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* kernel_trunk_linear.cu: the module "kernel_trunk_linear", the trunk forms of kernel_trunk_linear.cuh: the thin and
 * wide products of each slice count, the interleaved instance and the hidden step. Device code only, built once per
 * architecture. */
#include "kernel_trunk_linear.cuh"

#include "kernel_ordered_tile.cuh"

/* No thin instance states a launch bound (see kernel_expert_linear.cu); the build checks that the registers of each
 * instance fit its block. A wide instance keeps its thin one's share of the register file, so that a multiprocessor
 * holds as many of its blocks: the release modules give it no more units of 8 but class 120 native's of quantized
 * rows (54 to 56 registers against the thin ones' 46: a block fewer of 2 to 8 slices), which
 * TRUNK_WIDE_QUANTIZED_BOUND holds to the thin ones' 48, with no spill and the same instructions or fewer (assembler
 * reports, 25 October 2026), and class 80's of 2 slices (80 against 72), which no class 80 default takes. */
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && defined(LINEAR_CLASS_FORMS)
#define TRUNK_NATIVE_THIN_REGISTERS 48
#define TRUNK_WIDE_QUANTIZED_BOUND __maxnreg__(TRUNK_NATIVE_THIN_REGISTERS)
#else
#define TRUNK_WIDE_QUANTIZED_BOUND
#endif
#define LINEAR_SLICE_STAMP(slices)                                             \
	extern "C" __global__ void trunk_linear_quantized_##slices(            \
		struct trunk_linear_quantized_arguments arguments,             \
		unsigned char *arena)                                          \
	{                                                                      \
		LINEAR_SLICED_BODY(slices, LINEAR_CLASS_120_EXACT_MOST_SLICES, \
				   trunk_linear_quantized<slices>(             \
					   arguments, arena, false, 0u, 0u))   \
	}                                                                      \
	extern "C" __global__ void trunk_linear_bfloat16_##slices(             \
		struct trunk_linear_bfloat16_arguments arguments,              \
		unsigned char *arena)                                          \
	{                                                                      \
		LINEAR_SLICED_BODY(slices, LINEAR_CLASS_120_EXACT_MOST_SLICES, \
				   trunk_linear_bfloat16<slices>(              \
					   arguments, arena, false, 0u, 0u))   \
	}                                                                      \
	extern "C" __global__ void TRUNK_WIDE_QUANTIZED_BOUND                  \
	trunk_linear_quantized_wide_##slices(                                  \
		struct trunk_linear_quantized_arguments arguments,             \
		unsigned char *arena)                                          \
	{                                                                      \
		LINEAR_SLICED_BODY(                                            \
			slices, LINEAR_CLASS_120_EXACT_MOST_SLICES,            \
			trunk_linear_quantized_wide<slices>(arguments, arena)) \
	}                                                                      \
	extern "C" __global__ void trunk_linear_bfloat16_wide_##slices(        \
		struct trunk_linear_bfloat16_arguments arguments,              \
		unsigned char *arena)                                          \
	{                                                                      \
		LINEAR_SLICED_BODY(                                            \
			slices, LINEAR_CLASS_120_EXACT_MOST_SLICES,            \
			trunk_linear_bfloat16_wide<slices>(arguments, arena))  \
	}
LINEAR_EVERY_SLICE_COUNT
#undef LINEAR_SLICE_STAMP

/* The interleaved instance: one slice alone (linear_records.h). */
extern "C" __global__ void trunk_linear_quantized_interleaved_1(
	struct trunk_linear_quantized_arguments arguments, unsigned char *arena)
{
    trunk_linear_quantized_interleaved<1u>(arguments, arena);
}

/* The fixed forms (linear_records.h): trunk_linear_*_<S>_n<N>, on class 80 alone. */
#define TRUNK_FIXED_ARCHITECTURE 800
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == TRUNK_FIXED_ARCHITECTURE
/* The rounds of S loads a width has, and how many a turn of the loop holds */
enum trunk_fixed_rounds {
	FIVE_ROUNDS = 5,
	NINE_ROUNDS = 9,
	TEN_ROUNDS = 10,
	SIXTEEN_ROUNDS = 16
};
enum trunk_fixed_turns { ONE_ROUND = 1, TWO_ROUNDS };
enum trunk_fixed_slices {
	FOUR_SLICES = 4,
	EIGHT_SLICES = 8,
	SIXTEEN_SLICES = 16
};
/* the segments of a row of trunk_linear_bfloat16_4_n16, and the tiles of each */
#define TRUNK_FIXED_SEGMENTS 8u
#define TRUNK_FIXED_SEGMENT_TILES 64u

/* The results of a tile, rounded and stored */
struct trunk_fixed_results {
	uint16_t *output; /* of the tile in row 0 */
	uint32_t output_size;
	__device__ __forceinline__ void
	operator()(uint32_t row, uint32_t tile_output, float sum) const
	{
		output[(size_t)row * output_size + tile_output] =
			(uint16_t)linear_bfloat16_bits(sum);
	}
};

template <uint32_t slices, uint32_t rounds, uint32_t turns>
__device__ static __forceinline__ void
trunk_fixed_quantized(const struct trunk_linear_quantized_arguments &arguments,
		      unsigned char *arena)
{
	constexpr uint32_t input_size = slices * rounds * VALUES_PER_LOAD;
	const uint32_t lane_index = threadIdx.x % THREADS_PER_WARP,
		       lane_place = lane_index % LANES_PER_LANE_GROUP,
		       first_tiles =
			       arguments.output_size[0] / OUTPUTS_PER_TILE;
	const uint32_t matrix = blockIdx.x >= first_tiles ? 1u : 0u;
	const uint32_t tile = blockIdx.x - matrix * first_tiles,
		       output_size = matrix != 0 ? arguments.output_size[1] :
						   arguments.output_size[0];
	LINEAR_DEVICE_CHECK(blockDim.x == slices * THREADS_PER_WARP &&
			    arguments.input_size == input_size &&
			    arguments.row_count == LINEAR_MAXIMUM_ROWS);
	struct linear_lane lane;
	lane.column_count = LINEAR_MAXIMUM_ROWS;
	linear_lane_weights<LINEAR_WEIGHTS_E4M3>(
		&lane,
		arena + (matrix != 0 ? arguments.weights_offset[1] :
				       arguments.weights_offset[0]),
		output_size, input_size, tile, lane_index);
	linear_lane_quantized<LINEAR_TRUNK_FORM>(
		&lane, arena + arguments.codes_offset,
		arena + arguments.exponents_offset,
		arena + arguments.operands_offset, input_size, lane_place,
		lane_index / LANES_PER_LANE_GROUP,
		lane_place * COLUMNS_PER_LANE,
		lane_place * COLUMNS_PER_LANE + 1u);
	const struct trunk_fixed_results results = {
		(uint16_t *)(arena + (matrix != 0 ?
					      arguments.output_offset[1] :
					      arguments.output_offset[0])) +
			tile * OUTPUTS_PER_TILE,
		output_size
	};
	linear_ordered_tile<slices, rounds, LINEAR_TRUNK_FORM, turns>(lane,
								      results);
}

template <uint32_t slices, uint32_t rounds, uint32_t turns, uint32_t segments,
	  uint32_t segment_tiles>
__device__ static __forceinline__ void
trunk_fixed_bfloat16(const struct trunk_linear_bfloat16_arguments &arguments,
		     unsigned char *arena)
{
	constexpr uint32_t input_size = slices * rounds * VALUES_PER_LOAD,
			   output_size =
				   segments * segment_tiles * OUTPUTS_PER_TILE;
	const uint32_t lane_index = threadIdx.x % THREADS_PER_WARP,
		       tile = blockIdx.x;
	LINEAR_DEVICE_CHECK(blockDim.x == slices * THREADS_PER_WARP &&
			    arguments.input_size == input_size &&
			    arguments.output_size == output_size &&
			    arguments.segment_count == segments &&
			    arguments.row_count == LINEAR_MAXIMUM_ROWS);
	struct linear_lane lane;
	lane.column_count = LINEAR_MAXIMUM_ROWS;
	linear_lane_weights<LINEAR_WEIGHTS_E4M3>(
		&lane, arena + arguments.weights_offset, output_size,
		input_size, tile, lane_index);
	lane.fed = arena + arguments.values_offset +
		   (size_t)(lane_index / LANES_PER_LANE_GROUP * segments +
			    tile / segment_tiles) *
			   input_size * LINEAR_BFLOAT16_BYTES;
	lane.exponents[0] = lane.fed; /* not read */
	lane.exponents[1] = lane.fed;
	const struct trunk_fixed_results results = {
		(uint16_t *)(arena + arguments.output_offset) +
			tile * OUTPUTS_PER_TILE,
		output_size
	};
	linear_ordered_tile<slices, rounds, LINEAR_FORM_BFLOAT16_ROWS, turns>(
		lane, results);
}

#define TRUNK_FIXED_QUANTIZED(name, slices, rounds, turns)              \
	extern "C" __global__ void name(                                \
		struct trunk_linear_quantized_arguments arguments,      \
		unsigned char *arena)                                   \
	{                                                               \
		trunk_fixed_quantized<slices, rounds, turns>(arguments, \
							     arena);    \
	}
TRUNK_FIXED_QUANTIZED(trunk_linear_quantized_16_n5, SIXTEEN_SLICES, FIVE_ROUNDS,
		      ONE_ROUND)
TRUNK_FIXED_QUANTIZED(trunk_linear_quantized_8_n10, EIGHT_SLICES, TEN_ROUNDS,
		      ONE_ROUND)
TRUNK_FIXED_QUANTIZED(trunk_linear_quantized_4_n9, FOUR_SLICES, NINE_ROUNDS,
		      TWO_ROUNDS)
extern "C" __global__ void
trunk_linear_bfloat16_4_n16(struct trunk_linear_bfloat16_arguments arguments,
			    unsigned char *arena)
{
	trunk_fixed_bfloat16<FOUR_SLICES, SIXTEEN_ROUNDS, TWO_ROUNDS,
			     TRUNK_FIXED_SEGMENTS, TRUNK_FIXED_SEGMENT_TILES>(
		arguments, arena);
}
#endif

/* grid (ceil(width / blockDim.x), vectors): a thread takes one value of one vector. */
extern "C" __global__ void
trunk_hidden_entry(struct trunk_hidden_arguments arguments,
		   unsigned char *arena)
{
    const size_t column = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= arguments.width) {
        return;
    }
    const size_t value_index = (size_t)blockIdx.y * arguments.width + column;
    const float gate = linear_bfloat16_value(((const uint16_t *)(arena + arguments.gate_offset))[value_index]);
    const float up = linear_bfloat16_value(((const uint16_t *)(arena + arguments.up_offset))[value_index]);
    ((uint16_t *)(arena + arguments.hidden_offset))[value_index] =
        (uint16_t)linear_hidden_bits(gate, up, arguments.activation_limit, 1.0f);
}
