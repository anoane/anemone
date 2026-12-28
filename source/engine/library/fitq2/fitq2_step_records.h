/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_step_records.h: the fast launches of a step on class 80 (kernel_fitq2_rows.cuh) in place of the plain ones
 * (fitq2_moe_records.h): their record and the shape of their blocks. C11 and CUDA.
 */
#ifndef FITQ2_STEP_RECORDS_H
#define FITQ2_STEP_RECORDS_H

#include <stdint.h>

#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/library/fitq2/fitq2_moe_records.h"

#define FITQ2_RING_LANES 32u
#define FITQ2_RING_LANE_BYTES 16u /* of a chunk */
#define FITQ2_RING_CHUNK_BYTES (FITQ2_RING_LANES * FITQ2_RING_LANE_BYTES)
#define FITQ2_RING_CHUNK_WORDS 4u /* a lane's */
/* the chunks a half of tile_words words a lane lies in: some codes' halves share one */
#define FITQ2_HALF_CHUNKS(tile_words) \
	(((tile_words) + FITQ2_RING_CHUNK_WORDS - 1u) / FITQ2_RING_CHUNK_WORDS)
#define FITQ2_STEP_MOST_INNER_BLOCKS 18u /* 2,304 / 128 */

/* The two passes. DEPTH: the halves of the widest cell a warp's buffer has */
#define FITQ2_ROWS_MOST 8u
#define FITQ2_ROWS_SPLITS 5u /* of a row's hidden width, for gate and up */
#define FITQ2_ROWS_GATE_WARPS 4u
#define FITQ2_ROWS_DOWN_WARPS 6u
#define FITQ2_ROWS_SHORT_WARPS 5u /* the most of a slice: a cell each */
#define FITQ2_ROWS_DEPTH 2u
#define FITQ2_ROWS_WIDE_DEPTH 1u
/* the codes a launch of a pass takes, bit c for code c (fitq2_moe.h): tiles of whole vectors, of broken ones, and
 * five bits or more */
#define FITQ2_ROWS_QUARTER_CODES \
	(1u << FITQ2_FQ0P75 | 1u << FITQ2_FQ1P25 | 1u << FITQ2_FQ1P75)
#define FITQ2_ROWS_NARROW_CODES \
	(((1u << FITQ2_FQ5) - 1u) & ~FITQ2_ROWS_QUARTER_CODES)
#define FITQ2_ROWS_WIDE_CODES \
	(((1u << (FITQ2_CODES + 1u)) - 1u) & ~((1u << FITQ2_FQ5) - 1u))
/* those with a second form that keeps a digit a lane: fq1p5 to fq3p5 */
#define FITQ2_ROWS_DIGIT_CODES ((1u << FITQ2_FQ4) - (1u << FITQ2_FQ1P5))
/* The sets of three neighbours with kernels of their own for calls of FITQ2_ROWS_MOST rows, a digit a lane, where two
 * rows of a job share a read (`by_twos`): a launch a pass takes the whole set, quarter codes too. SET(name, the first
 * code, the warps of a whole matrix's down): three of six cells, a multiprocessor's blocks twice as many, where no
 * count of live rows was measured slower than with six of three */
#define FITQ2_ROWS_OWN_THREE 7u /* the bits of three neighbours */
#define FITQ2_ROWS_OWN_CODES(first) (FITQ2_ROWS_OWN_THREE << (first))
#define FITQ2_ROWS_FEW_DOWN_WARPS 3u
#define FITQ2_ROWS_OWN_SETS(SET)                                    \
	SET(fq0p75_fq1p25, FITQ2_FQ0P75, FITQ2_ROWS_FEW_DOWN_WARPS) \
	SET(fq1_fq1p5, FITQ2_FQ1, FITQ2_ROWS_FEW_DOWN_WARPS)        \
	SET(fq1p25_fq1p75, FITQ2_FQ1P25, FITQ2_ROWS_FEW_DOWN_WARPS) \
	SET(fq1p5_fq2, FITQ2_FQ1P5, FITQ2_ROWS_FEW_DOWN_WARPS)      \
	SET(fq1p75_fq2p5, FITQ2_FQ1P75, FITQ2_ROWS_DOWN_WARPS)      \
	SET(fq2_fq3, FITQ2_FQ2, FITQ2_ROWS_DOWN_WARPS)              \
	SET(fq2p5_fq3p5, FITQ2_FQ2P5, FITQ2_ROWS_DOWN_WARPS)        \
	SET(fq3_fq4, FITQ2_FQ3, FITQ2_ROWS_DOWN_WARPS)              \
	SET(fq3p5_fq4p5, FITQ2_FQ3P5, FITQ2_ROWS_DOWN_WARPS)
#define FITQ2_ROWS_A_READ 2u /* rows of a job that share a read there */
#define FITQ2_ROWS_OPERAND_BYTES (FITQ2_BLOCK + FITQ2_RING_LANE_BYTES)

/* What the blocks of a tile's gate and up, 128 inner outputs of a place, leave for the last of them in the scratch
 * (fitq2_moe_records.h): four sums a lane, projection and split, of 32 bits or, of the wide codes, of 64. A tile has
 * the room of the widest whatever its code, and a launch's sums lie close from its first byte on: launches of other
 * codes share no byte, one behind the other or side by side. */
#define FITQ2_ROWS_LANE_SUM_WORDS 8u
struct fitq2_rows_parts {
	uint32_t words[FITQ2_ROWS_SPLITS * FITQ2_MOE_PROJECTIONS *
		       FITQ2_RING_LANES * FITQ2_ROWS_LANE_SUM_WORDS];
};

#define FITQ2_STEP_RECORD_BYTES 112u
struct fitq2_step_record {
	struct fitq2_moe_record call; /* its pass is 0 */
	uint32_t stage_bytes; /* a warp's buffer of words */
	uint32_t reserved_zero;
};
RECORD_HAS(fitq2_step_record, FITQ2_STEP_RECORD_BYTES);

#endif
