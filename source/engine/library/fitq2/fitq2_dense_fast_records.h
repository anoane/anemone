/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_dense_fast_records.h: the numbers and the names that the fast products of a dense FITQ 2.0 matrix
 * (kernel_fitq2_dense_fast.cuh) and their host side (fitq2_dense.c) share. C11 and CUDA.
 */
#ifndef FITQ2_DENSE_FAST_RECORDS_H
#define FITQ2_DENSE_FAST_RECORDS_H

#include <stdint.h>

#include "engine/library/fitq2/fitq2_dense_records.h"

/* the threads of a step's operand launches: a warp an input block of a row of up to so many inputs, or of any */
#define FITQ2_DENSE_SHORT_THREADS 512u
#define FITQ2_DENSE_LONG_THREADS 1024u
#define FITQ2_DENSE_SHORT_INPUTS 2048u
#define FITQ2_DENSE_THREADS 128u
#define FITQ2_DENSE_GROUP_ROWS 8u /* a multiply's columns */
/* the groups of the runs a kernel may take, by a run's rows */
#define FITQ2_DENSE_ROWS_8 1u
#define FITQ2_DENSE_ROWS_16 2u
#define FITQ2_DENSE_ROWS_32 4u
#define FITQ2_DENSE_ROWS_64 8u
#define FITQ2_DENSE_STAGES 3u /* activation blocks in shared memory */
#define FITQ2_DENSE_VALUE_BYTES 16u /* four FP32 */
#define FITQ2_DENSE_QUANTUM_BYTES 4u
#define FITQ2_DENSE_ROW_VALUES \
	33u /* fours a row of outputs takes: its 32 and one, so that a lane's rows lie in different banks */
#define FITQ2_DENSE_FAST_INPUTS 8192u /* the most of a fast product */

/* CODE(name, code): every one the format has; a kernel is fitq2_dense_<name>_rows_<a run's>. The low ones, whose warps
 * have eight outputs of a tile and share the rows out by two, have runs of 16 and 32 rows, the high ones of 8 to 64 */
#define FITQ2_DENSE_LOW_CODES(CODE) \
	CODE(fq0p5, FITQ2_FQ0P5)    \
	CODE(fq0p75, FITQ2_FQ0P75)  \
	CODE(fq1, FITQ2_FQ1)        \
	CODE(fq1p25, FITQ2_FQ1P25)  \
	CODE(fq1p5, FITQ2_FQ1P5)    \
	CODE(fq1p75, FITQ2_FQ1P75)
#define FITQ2_DENSE_HIGH_CODES(CODE) \
	CODE(fq2, FITQ2_FQ2)         \
	CODE(fq2p5, FITQ2_FQ2P5)     \
	CODE(fq3, FITQ2_FQ3)         \
	CODE(fq3p5, FITQ2_FQ3P5)     \
	CODE(fq4, FITQ2_FQ4)         \
	CODE(fq4p5, FITQ2_FQ4P5)     \
	FITQ2_DENSE_WIDE_CODES(CODE)
#define FITQ2_DENSE_LEAST_HIGH FITQ2_FQ2
/* Of those the ones with rows that are not short: a chunk's sorted runs (kernel_fitq2_dense_whole.cuh); and of these
 * the ones whose tiles the operand launch can lay out as plain8's */
#define FITQ2_DENSE_WIDE_CODES(CODE) \
	FITQ2_DENSE_CELL_CODES(CODE) \
	CODE(plain8, FITQ2_CODES)
#define FITQ2_DENSE_CELL_CODES(CODE) \
	CODE(fq5, FITQ2_FQ5)         \
	CODE(fq5p5, FITQ2_FQ5P5)     \
	CODE(fq6, FITQ2_FQ6)
/* A CMP's whole runs come in windows of rows; their order and a count a warp and pass lie behind a block's other shared
 * bytes */
#define FITQ2_DENSE_WINDOW (2u * FITQ2_DENSE_THREADS)
#define FITQ2_DENSE_ORDER_BYTES \
	((FITQ2_DENSE_WINDOW + FITQ2_DENSE_WINDOW / 32u) * sizeof(uint32_t))

/* Gate and up in one launch (kernel_fitq2_dense_local.cuh): gate's record, whose workspace_offset is where its parts
 * lay their sums, and what up has of its own; its row scales and output signs lie behind its tiles as gate's do */
#define FITQ2_DENSE_PAIR 2u
#define FITQ2_DENSE_PAIR_RECORD_BYTES 136u
struct fitq2_dense_pair_record {
	struct fitq2_dense_record gate;
	uint64_t up_tiles_offset;
	uint64_t up_input_signs_offset;
	uint64_t up_sums_offset;
	uint64_t up_output_offset;
	uint64_t counters_offset; /* uint32 [2][outputs / 128] */
};
RECORD_HAS(fitq2_dense_pair_record, FITQ2_DENSE_PAIR_RECORD_BYTES);

/* The record of matrix 0, gate, or 1, up, alone */
FITQ2_DENSE_LAYOUT struct fitq2_dense_record
fitq2_dense_pair_matrix(const struct fitq2_dense_pair_record *pair,
			uint32_t matrix)
{
	struct fitq2_dense_record record = pair->gate;
	if (matrix != 0) {
		const uint64_t tiles = record.tiles_offset;
		record.tiles_offset = pair->up_tiles_offset;
		record.row_scales_offset += pair->up_tiles_offset - tiles;
		record.output_signs_offset += pair->up_tiles_offset - tiles;
		record.input_signs_offset = pair->up_input_signs_offset;
		record.workspace_offset = pair->up_sums_offset;
		record.output_offset = pair->up_output_offset;
	}
	return record;
}

/* A part's shared bytes: its codes, where the output's values lie at the end, then its quanta and its blocks' sums */
FITQ2_DENSE_LAYOUT uint32_t fitq2_dense_local_bytes(uint32_t part_blocks)
{
	const uint32_t codes = FITQ2_DENSE_BLOCK * FITQ2_DENSE_GROUP_ROWS *
			       part_blocks,
		       values = FITQ2_DENSE_ROW_VALUES *
				FITQ2_DENSE_GROUP_ROWS *
				FITQ2_DENSE_VALUE_BYTES;
	return (codes > values ? codes : values) +
	       FITQ2_DENSE_PAIR * FITQ2_DENSE_GROUP_ROWS * part_blocks *
		       FITQ2_DENSE_QUANTUM_BYTES;
}

struct fitq2_dense_shared {
	uint32_t quanta, byte_count;
};
/* A block's shared memory: the staged codes and, behind the products, the outputs at 0; then the quanta */
FITQ2_DENSE_LAYOUT struct fitq2_dense_shared
fitq2_dense_shared_of(uint32_t groups, uint32_t part_blocks)
{
	const uint32_t rows = groups * FITQ2_DENSE_GROUP_ROWS,
		       staged = FITQ2_DENSE_STAGES * rows * FITQ2_DENSE_BLOCK,
		       values = rows * FITQ2_DENSE_ROW_VALUES *
				FITQ2_DENSE_VALUE_BYTES,
		       quanta = staged > values ? staged : values;
	const struct fitq2_dense_shared shared = {
		quanta, quanta + rows * part_blocks * FITQ2_DENSE_QUANTUM_BYTES
	};
	return shared;
}

#endif
