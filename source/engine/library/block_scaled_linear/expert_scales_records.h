/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * expert_scales_records.h: the record of kernel_expert_scales.cu, which writes routed experts' E2M1 matrices with their
 * scale codes in a packed form (expert_scale_form.h). C11 and CUDA.
 *
 * Contract:
 *   - A record names matrix_count matrices of one shape: at full_offset as a pack holds them, each its weight bytes and
 *     then scale_words words of scale codes, one after another; at packed_offset the same matrices in form, each its
 *     weight bytes and then scale_words / 2^form words; and a struct expert_scales_result for each at result_offset.
 *     No two of the three overlap. weight_bytes is a multiple of 16 and scale_words of 8.
 *   - Three functions take it, in this order. expert_scales_measure_entry writes the results: the least and the largest
 *     code, base (the least code, or the nearest base a form can name) and wrong 0. expert_scales_pack_entry writes
 *     the packed matrices from the full ones and the results' bases. expert_scales_check_entry reads both and adds to
 *     wrong the 16-byte pieces of weights and the words of codes that the packed matrix does not give back: with a
 *     code outside base to base + 2^(8 / 2^form) - 1 there are some, and never otherwise.
 *   - A launch has blocks of EXPERT_SCALES_THREADS threads: the measure's grid (matrix_count, 1), the others'
 *     (EXPERT_SCALES_BLOCKS, matrix_count). No arithmetic but on integers: every card gives the same bytes.
 */
#ifndef EXPERT_SCALES_RECORDS_H
#define EXPERT_SCALES_RECORDS_H

#include <stdint.h>

#include "common/record_layout.h"
#include "engine/formats/weights/expert_scale_form.h"

#define KERNEL_FILE_EXPERT_SCALES "kernel_expert_scales"
#define KERNEL_EXPERT_SCALES_MEASURE "expert_scales_measure_entry"
#define KERNEL_EXPERT_SCALES_PACK "expert_scales_pack_entry"
#define KERNEL_EXPERT_SCALES_CHECK "expert_scales_check_entry"

#define EXPERT_SCALES_THREADS 256u
#define EXPERT_SCALES_BLOCKS 64u /* of a matrix */
#define EXPERT_SCALES_PIECE_BYTES \
	16u /* of weights, a thread's load and store */
#define EXPERT_SCALES_RECORD_BYTES 48u
#define EXPERT_SCALES_RESULT_BYTES 16u

struct expert_scales_record {
	uint64_t full_offset;
	uint64_t packed_offset;
	uint64_t result_offset;
	uint64_t weight_bytes; /* of a matrix */
	uint32_t scale_words; /* of a full matrix */
	uint32_t matrix_count;
	uint32_t form; /* enum expert_scale_form, a packed one */
	uint32_t reserved_zero;
};
RECORD_HAS(expert_scales_record, EXPERT_SCALES_RECORD_BYTES);

struct expert_scales_result {
	uint32_t least, largest; /* the matrix's codes */
	uint32_t base; /* what its packed codes count from */
	uint32_t wrong; /* what the packed matrix does not give back: 0 for a good one */
};
RECORD_HAS(expert_scales_result, EXPERT_SCALES_RESULT_BYTES);

#endif
