/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* kernel_trunk_linear.cu: the module "kernel_trunk_linear", the trunk forms of kernel_trunk_linear.cuh: the thin and
 * wide products of each slice count, the interleaved instance and the hidden step. Device code only, built once per
 * architecture. */
#include "kernel_trunk_linear.cuh"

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
