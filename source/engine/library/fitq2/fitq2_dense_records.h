/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_dense_records.h: one dense FITQ 2.0 matrix times 1 to FITQ2_DENSE_MOST_ROWS rows on a card. C11 and CUDA. Its
 * arithmetic is fitq2_math.h's.
 *
 * Contract:
 *   - The matrix [outputs][inputs], any of the format's fifteen codes or plain8, as formats/weights/exl3_storage.h has
 *     it (fitq2_order.h): tiles, FP32 row scales [outputs], FP16 output signs [outputs]; its FP16 input signs
 *     [inputs] lie where the record says, since matrices may share them.
 *   - Segments (a block-diagonal matrix): the outputs in segment_count equal runs of whole blocks of 128, run s of
 *     inputs s x inputs to (s + 1) x inputs of a row, every run with the same input signs. 1: a whole matrix.
 *   - Two launches. The operands, a block of threads an operand row (segment x row_count + row): its INT8 codes, a
 *     quantum a block of 128 inputs, its unit and its correction, centre_x2 x sum_b(quantum_b T_b). The products: an
 *     output is fitq2_output of 2 sum_b(quantum_b S_b) - correction; then the transform of each 128 outputs times
 *     their output signs, but for a matrix without an output rotation (FITQ2_DENSE_UNROTATED), which has no output
 *     signs and whose outputs the scaled sums are.
 *   - The output [rows][outputs] is bfloat16, rounded to nearest even once, or float32 (FITQ2_DENSE_FLOAT32).
 *   - A row's quanta, unit and correction are told in the largest power of two that divides its quanta: its sums are
 *     the smaller, its outputs the same bits. A row is SHORT where centre_x2 x sum_b(quantum_b x the sum of its
 *     |codes|), and so every part of sum_b(quantum_b S_b), is under 2^31: no stored value is above centre_x2.
 *   - The fast products (kernel_fitq2_dense_fast.cuh) take a block of threads a run of rows, 128 outputs and
 *     part_blocks activation blocks. With more than one part a run the parts' sums meet behind the workspace, and the
 *     one that comes last, by the tile's counter, ends the outputs; the operand launch sets the counters to 0.
 *   - Whole runs of a chunk have kernels of their own. On a CMP, where the workspace has a byte a weight more, the
 *     operand launch of a code from fq5 to fq6 also lays the matrix there as plain8's tiles, and plain8's products read
 *     them with the same record: a chunk's runs then decode nothing.
 *   - The unit is step_floor where that is not 0 (rows behind a norm), else the row's own (fitq2_unit).
 *   - A row's bits are its own: no row count, order or split of the outputs changes one.
 */
#ifndef FITQ2_DENSE_RECORDS_H
#define FITQ2_DENSE_RECORDS_H

#include <stdint.h>

#include "common/record_layout.h"

#ifdef __CUDACC__
#define FITQ2_DENSE_LAYOUT __host__ __device__ static inline
#else
#define FITQ2_DENSE_LAYOUT static inline
#endif

#define FITQ2_DENSE_BLOCK 128u /* an activation block and every rotation */
#define FITQ2_DENSE_MOST_ROWS 4096u
#define FITQ2_DENSE_MOST_INPUTS 32768u /* of a matrix: fitq2_math.h's sums */
#define FITQ2_DENSE_PART_ALIGNMENT 256u
#define FITQ2_DENSE_RECORD_BYTES 96u

enum fitq2_dense_flag {
	FITQ2_DENSE_FLOAT32 = 1, /* the output's type; else bfloat16 */
	FITQ2_DENSE_UNROTATED = 2 /* no output rotation, no output signs */
};
#define FITQ2_DENSE_EVERY_FLAG 3u

struct fitq2_dense_record {
	uint64_t values_offset; /* read: bfloat16 [rows][segments x inputs] */
	uint64_t tiles_offset; /* read, as the three behind it */
	uint64_t row_scales_offset;
	uint64_t output_signs_offset; /* FITQ2_DENSE_UNROTATED: 0 */
	uint64_t input_signs_offset;
	uint64_t workspace_offset; /* fitq2_dense_workspace_bytes */
	uint64_t output_offset; /* written */
	uint32_t inputs;
	uint32_t outputs;
	uint32_t segment_count;
	uint32_t row_count;
	uint32_t code; /* enum fitq2_code; FITQ2_CODES for plain8 */
	uint32_t centre_x2; /* the code's */
	uint32_t flags; /* enum fitq2_dense_flag */
	float step_floor; /* a power of two (fitq2_step_floor), or 0 */
	uint32_t part_blocks; /* the fast products': of a part's inputs */
	uint32_t counter_count; /* theirs too: tiles whose parts meet, or 0 */
};
RECORD_HAS(fitq2_dense_record, FITQ2_DENSE_RECORD_BYTES);

/* The workspace of the operand rows (segments x rows), each part 256-aligned */
enum fitq2_dense_part {
	FITQ2_DENSE_CODES, /* int8 [operand rows][inputs] */
	FITQ2_DENSE_QUANTA, /* int32 [operand rows][inputs / 128] */
	FITQ2_DENSE_CORRECTIONS, /* int64 [operand rows] */
	FITQ2_DENSE_UNITS, /* float32 [operand rows] */
	FITQ2_DENSE_SHORT, /* uint32 [operand rows]: 1 for a short row */
	FITQ2_DENSE_PARTS
};
FITQ2_DENSE_LAYOUT uint64_t fitq2_dense_part_bytes(uint32_t part,
						   uint64_t operand_rows,
						   uint64_t inputs)
{
	switch (part) {
	case FITQ2_DENSE_CODES:
		return operand_rows * inputs;
	case FITQ2_DENSE_QUANTA:
		return operand_rows * (inputs / FITQ2_DENSE_BLOCK) *
		       sizeof(int32_t);
	case FITQ2_DENSE_CORRECTIONS:
		return operand_rows * sizeof(int64_t);
	case FITQ2_DENSE_UNITS:
		return operand_rows * sizeof(float);
	case FITQ2_DENSE_SHORT:
		return operand_rows * sizeof(uint32_t);
	default:
		return 0;
	}
}
FITQ2_DENSE_LAYOUT uint64_t fitq2_dense_part_offset(uint32_t part,
						    uint64_t operand_rows,
						    uint64_t inputs)
{
	uint64_t offset = 0;
	for (uint32_t before = 0; before < part; before++)
		offset +=
			(fitq2_dense_part_bytes(before, operand_rows, inputs) +
			 FITQ2_DENSE_PART_ALIGNMENT - 1u) /
			FITQ2_DENSE_PART_ALIGNMENT * FITQ2_DENSE_PART_ALIGNMENT;
	return offset;
}
FITQ2_DENSE_LAYOUT uint64_t fitq2_dense_workspace_bytes(uint64_t operand_rows,
							uint64_t inputs)
{
	return fitq2_dense_part_offset(FITQ2_DENSE_PARTS, operand_rows, inputs);
}
/* Behind it, where parts meet: their counters, uint32 [tiles], then their sums, int64 [tiles][parts][rows of a
 * run][128]. The bytes of the first */
FITQ2_DENSE_LAYOUT uint64_t fitq2_dense_counter_bytes(uint64_t counter_count)
{
	return (counter_count * sizeof(uint32_t) + FITQ2_DENSE_PART_ALIGNMENT -
		1u) /
	       FITQ2_DENSE_PART_ALIGNMENT * FITQ2_DENSE_PART_ALIGNMENT;
}

#endif
