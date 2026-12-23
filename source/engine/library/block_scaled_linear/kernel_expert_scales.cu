/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_expert_scales.cu: routed experts' E2M1 matrices with their scale codes in a packed form, on the card that
 * holds them. Device code only. Contract: expert_scales_records.h; the forms: expert_scale_form.h.
 */
#include <stdint.h>

#include "engine/library/block_scaled_linear/expert_scales_records.h"

#define BITS_PER_BYTE 8u
#define BYTE_MASK 0xFFu
#define CODES_PER_WORD 4u

/* A block's matrix: the three places of it. */
struct scales_matrix {
	const uint4 *full_weights;
	const uint32_t *full_words;
	uint4 *packed_weights;
	uint32_t *packed_words;
	struct expert_scales_result *result;
	uint64_t pieces; /* of weights */
	uint32_t packed_word_count;
	uint32_t groups; /* full words a packed one holds */
	uint32_t code_bits;
	uint32_t code_mask; /* a code's bits in every byte */
};

__device__ static __forceinline__ struct scales_matrix
scales_matrix_of(const struct expert_scales_record *record,
		 unsigned char *arena, uint32_t index)
{
	const uint64_t full_bytes =
		record->weight_bytes +
		(uint64_t)record->scale_words * sizeof(uint32_t);
	struct scales_matrix matrix;
	matrix.groups = 1u << record->form;
	matrix.packed_word_count = record->scale_words >> record->form;
	matrix.code_bits = BITS_PER_BYTE >> record->form;
	matrix.code_mask =
		((1u << matrix.code_bits) - 1u) * EXPERT_SCALE_EVERY_BYTE;
	const unsigned char *const full =
		arena + record->full_offset + index * full_bytes;
	unsigned char *const packed =
		arena + record->packed_offset +
		index * (record->weight_bytes +
			 (uint64_t)matrix.packed_word_count * sizeof(uint32_t));
	matrix.full_weights = (const uint4 *)full;
	matrix.full_words = (const uint32_t *)(full + record->weight_bytes);
	matrix.packed_weights = (uint4 *)packed;
	matrix.packed_words = (uint32_t *)(packed + record->weight_bytes);
	matrix.result =
		(struct expert_scales_result *)(arena + record->result_offset) +
		index;
	matrix.pieces = record->weight_bytes / EXPERT_SCALES_PIECE_BYTES;
	return matrix;
}

extern "C" __global__ void
expert_scales_measure_entry(struct expert_scales_record record,
			    unsigned char *arena)
{
	__shared__ uint32_t least_of[EXPERT_SCALES_THREADS];
	__shared__ uint32_t largest_of[EXPERT_SCALES_THREADS];
	const struct scales_matrix matrix =
		scales_matrix_of(&record, arena, blockIdx.x);
	uint32_t least = BYTE_MASK, largest = 0;
	for (uint32_t word = threadIdx.x; word < record.scale_words;
	     word += EXPERT_SCALES_THREADS) {
		const uint32_t codes = matrix.full_words[word];
#pragma unroll
		for (uint32_t code = 0; code < CODES_PER_WORD; code++) {
			const uint32_t value =
				(codes >> (code * BITS_PER_BYTE)) & BYTE_MASK;
			least = min(least, value);
			largest = max(largest, value);
		}
	}
	least_of[threadIdx.x] = least;
	largest_of[threadIdx.x] = largest;
	__syncthreads();
	if (threadIdx.x != 0) {
		return;
	}
	for (uint32_t thread = 1; thread < EXPERT_SCALES_THREADS; thread++) {
		least = min(least, least_of[thread]);
		largest = max(largest, largest_of[thread]);
	}
	const uint32_t base = min(max(least, EXPERT_SCALE_BASE_SMALLEST),
				  EXPERT_SCALE_BASE_LARGEST);
	*matrix.result =
		(struct expert_scales_result){ least, largest, base, 0 };
}

extern "C" __global__ void
expert_scales_pack_entry(struct expert_scales_record record,
			 unsigned char *arena)
{
	const struct scales_matrix matrix =
		scales_matrix_of(&record, arena, blockIdx.y);
	const uint32_t threads = gridDim.x * EXPERT_SCALES_THREADS,
		       thread =
			       blockIdx.x * EXPERT_SCALES_THREADS + threadIdx.x;
	const uint32_t base_word =
		matrix.result->base * EXPERT_SCALE_EVERY_BYTE;
	for (uint64_t piece = thread; piece < matrix.pieces; piece += threads) {
		matrix.packed_weights[piece] = matrix.full_weights[piece];
	}
	for (uint32_t word = thread; word < matrix.packed_word_count;
	     word += threads) {
		uint32_t packed = 0;
		for (uint32_t group = 0; group < matrix.groups; group++) {
			packed |= ((matrix.full_words[word * matrix.groups +
						      group] -
				    base_word) &
				   matrix.code_mask)
				  << (group * matrix.code_bits);
		}
		matrix.packed_words[word] = packed;
	}
}

extern "C" __global__ void
expert_scales_check_entry(struct expert_scales_record record,
			  unsigned char *arena)
{
	const struct scales_matrix matrix =
		scales_matrix_of(&record, arena, blockIdx.y);
	const uint32_t threads = gridDim.x * EXPERT_SCALES_THREADS,
		       thread =
			       blockIdx.x * EXPERT_SCALES_THREADS + threadIdx.x;
	const uint32_t base_word =
		matrix.result->base * EXPERT_SCALE_EVERY_BYTE;
	uint32_t wrong = 0;
	for (uint64_t piece = thread; piece < matrix.pieces; piece += threads) {
		const uint4 full = matrix.full_weights[piece],
			    packed = matrix.packed_weights[piece];
		wrong += ((full.x ^ packed.x) | (full.y ^ packed.y) |
			  (full.z ^ packed.z) | (full.w ^ packed.w)) != 0 ?
				 1u :
				 0u;
	}
	for (uint32_t word = thread; word < matrix.packed_word_count;
	     word += threads) {
		const uint32_t packed = matrix.packed_words[word];
		for (uint32_t group = 0; group < matrix.groups; group++) {
			const uint32_t codes =
				((packed >> (group * matrix.code_bits)) &
				 matrix.code_mask) +
				base_word;
			wrong +=
				codes != matrix.full_words[word * matrix.groups +
							   group] ?
					1u :
					0u;
		}
	}
	if (wrong != 0) {
		atomicAdd(&matrix.result->wrong, wrong);
	}
}
