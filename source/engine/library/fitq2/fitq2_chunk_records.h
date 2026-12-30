/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_chunk_records.h: the fast launches of a chunk of a FITQ 2.0 layer's routed experts (fitq2_chunk.h): what the
 * host and their kernels (kernel_fitq2_chunk.cuh) share. C11 and CUDA. Their record is fitq2_moe_records.h's.
 *
 * Contract:
 *   - A product kernel is built for the codes of a set and no more: its loops share the registers of a thread and the
 *     card's memory of instructions. A launch takes the tiles whose matrices have one of its record's `codes`, a part
 *     of its kernel's set; a layer of codes from several sets takes several launches. Beside the codes the record says
 *     which tiles: the short ones, of no more pairs than a short run holds, the long ones, or both (fitq2_chunk_takes).
 *   - A block takes one tile's pairs, in runs of `groups` x FITQ2_GROUP_ROWS rows. In shared memory, in order, the
 *     rows' codes on their way, three activation blocks of a run, and over them, once they are used up, up's outputs;
 *     gate's outputs; twice the quanta; the sums over the blocks of quantum x the codes' sum; the rows' units.
 */
#ifndef FITQ2_CHUNK_RECORDS_H
#define FITQ2_CHUNK_RECORDS_H

#include <stdbool.h>
#include <stdint.h>

#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/library/fitq2/fitq2_moe_records.h"

#ifdef __CUDACC__
#define FITQ2_CHUNK_FUNCTION __host__ __device__ static constexpr inline
#else
#define FITQ2_CHUNK_FUNCTION static inline
#endif

#define FITQ2_CHUNK_THREADS 128u
/* PRO, whole matrices. A step divides the inputs among groups of warps. A chunk runs gate and up side by side. */
#define FITQ2_PRO_WARPS 8u
#define FITQ2_PRO_ROWS 8u /* a step's most: a pipeline prepares eight */
#define FITQ2_PRO_SPLITS(blocks) \
	(((blocks) + FITQ2_PRO_WARPS - 1u) / FITQ2_PRO_WARPS)
/* A step's decoders by their codes: the two ranges a map mostly has, small enough for three blocks a multiprocessor,
 * all whose sums fit 32 bits, those whose sums do not, and every code */
#define FITQ2_PRO_LOW ((1u << FITQ2_FQ2) - 1u)
#define FITQ2_PRO_MIDDLE \
	(FITQ2_THREE_CODES(FITQ2_FQ2) | FITQ2_THREE_CODES(FITQ2_FQ2P5))
#define FITQ2_PRO_NARROW ((1u << FITQ2_FQ5) - 1u)
#define FITQ2_PRO_WIDE (~FITQ2_PRO_NARROW)
#define FITQ2_PRO_EVERY (~0u)
#define FITQ2_PRO_GATE_THREADS (FITQ2_MOE_PROJECTIONS * FITQ2_CHUNK_THREADS)
#define FITQ2_PRO_GROUPS 8u
#define FITQ2_GROUP_ROWS 8u /* a multiply's columns */
#define FITQ2_STAGED_BLOCKS 3u
#define FITQ2_VALUES_BYTES 16u /* four FP32 */
#define FITQ2_NUMBER_BYTES 4u /* an int32's, an FP32's */
#define FITQ2_ROW_VALUES \
	33u /* fours a row of outputs takes: its 32 and one, so that a lane's rows lie in different banks */
#define FITQ2_CHUNK_GROUPS 4u /* of a run */
/* A record's codes: bit c for code c, and above them the tiles a launch takes */
#define FITQ2_SHORT_TILE_PAIRS (FITQ2_CHUNK_GROUPS * FITQ2_GROUP_ROWS)
#define FITQ2_SHORT_TILES (1u << 16)
#define FITQ2_LONG_TILES (1u << 17)
#define FITQ2_ALL_TILES (FITQ2_SHORT_TILES | FITQ2_LONG_TILES)
FITQ2_CHUNK_FUNCTION bool fitq2_chunk_takes(uint32_t codes, uint32_t code,
					    uint32_t pair_count)
{
	const uint32_t tiles = pair_count > FITQ2_SHORT_TILE_PAIRS ?
				       FITQ2_LONG_TILES :
				       FITQ2_SHORT_TILES;
	return pair_count != 0 && (codes >> code & 1u) != 0 &&
	       (codes & tiles) != 0;
}

/* Down's rows stay in shared memory, for FITQ2_CHUNK_HELD_CELLS rows of cells of a block, in slices of so few blocks,
 * and in every slice for codes whose warps share the rows in pairs (narrow): those of a long run, or in chunks of few
 * rows, where a tile seldom has more, of a short one */
#define FITQ2_CHUNK_FEW_ROWS 256u
#define FITQ2_CHUNK_NARROW_FEW_ROWS 512u
#define FITQ2_CHUNK_HELD_BLOCKS 8u
#define FITQ2_CHUNK_HELD_CELLS 8u

/* What a product kernel makes, and how: gate and then up, or both at once in twice the threads (the PRO's); down's rows
 * a block ahead in a ring, one row of cells a block, or held for several */
enum fitq2_chunk_form {
	FITQ2_CHUNK_GATE_UP,
	FITQ2_CHUNK_GATE_BESIDE_UP,
	FITQ2_CHUNK_DOWN,
	FITQ2_CHUNK_DOWN_HELD
};

/* The sets: SET(the first code's to the last's name, bit c for code c and FITQ2_CODES for plain8, the groups of gate's
 * and up's runs in tall chunks and of both passes' in short ones, where the narrow codes' warps share the rows in
 * pairs, the blocks of the others a multiprocessor's registers are shared among, the most rows of a chunk whose gates
 * and ups take the short runs). All but the last three of the first list have every code but plain8 once, so no layer
 * takes more than six launches; those three are for layers they would cut. plain8's gates and ups gain nothing from
 * short runs: it has no kernel for them, and no rows take them */
#define FITQ2_THREE_BITS 7u
#define FITQ2_THREE_CODES(first) (FITQ2_THREE_BITS << (first))
#define FITQ2_TALL_RUN 8u
#define FITQ2_SHORT_RUN 1u
#define FITQ2_SHORT_RUN_OF_PAIRS 2u
#define FITQ2_TWO_BLOCKS 2
#define FITQ2_THREE_BLOCKS 3
/* measured on class 80 over 512, 640 and 2,304 outputs: beyond these rows the codes that every warp reads for itself
 * cost as much as those staged once a block, or more (the narrow codes': the most rows measured, still less there) */
#define FITQ2_SHORT_GATES_NONE 0u
#define FITQ2_SHORT_GATES_FIVE_BITS 32u
#define FITQ2_SHORT_GATES_THREE_BITS 64u
#define FITQ2_SHORT_GATES 128u
#define FITQ2_SHORT_GATES_UNDER_TWO_BITS 256u
#define FITQ2_SHORT_GATES_TO_TWO_BITS 512u
#define FITQ2_CHUNK_SHORT_GATE_SETS(SET)                                       \
	SET(fq2_fq3, FITQ2_THREE_CODES(FITQ2_FQ2), FITQ2_TALL_RUN,             \
	    FITQ2_SHORT_RUN, FITQ2_THREE_BLOCKS, FITQ2_SHORT_GATES)            \
	SET(fq3p5_fq4p5, FITQ2_THREE_CODES(FITQ2_FQ3P5), FITQ2_TALL_RUN,       \
	    FITQ2_SHORT_RUN, FITQ2_TWO_BLOCKS, FITQ2_SHORT_GATES)              \
	SET(fq1p25_fq1p75, FITQ2_THREE_CODES(FITQ2_FQ1P25), FITQ2_TALL_RUN,    \
	    FITQ2_SHORT_RUN_OF_PAIRS, FITQ2_TWO_BLOCKS,                        \
	    FITQ2_SHORT_GATES_UNDER_TWO_BITS)                                  \
	SET(fq0p5_fq1, FITQ2_THREE_CODES(FITQ2_FQ0P5), FITQ2_TALL_RUN,         \
	    FITQ2_SHORT_RUN_OF_PAIRS, FITQ2_TWO_BLOCKS,                        \
	    FITQ2_SHORT_GATES_UNDER_TWO_BITS)                                  \
	SET(fq5_fq6, FITQ2_THREE_CODES(FITQ2_FQ5), FITQ2_CHUNK_GROUPS,         \
	    FITQ2_SHORT_RUN, FITQ2_TWO_BLOCKS, FITQ2_SHORT_GATES_FIVE_BITS)    \
	SET(fq2p5_fq3p5, FITQ2_THREE_CODES(FITQ2_FQ2P5), FITQ2_TALL_RUN,       \
	    FITQ2_SHORT_RUN, FITQ2_THREE_BLOCKS, FITQ2_SHORT_GATES_THREE_BITS) \
	SET(fq1p5_fq2, FITQ2_THREE_CODES(FITQ2_FQ1P5), FITQ2_TALL_RUN,         \
	    FITQ2_SHORT_RUN_OF_PAIRS, FITQ2_TWO_BLOCKS,                        \
	    FITQ2_SHORT_GATES_TO_TWO_BITS)                                     \
	SET(fq3_fq4, FITQ2_THREE_CODES(FITQ2_FQ3), FITQ2_TALL_RUN,             \
	    FITQ2_SHORT_RUN, FITQ2_THREE_BLOCKS, FITQ2_SHORT_GATES_THREE_BITS)
#define FITQ2_CHUNK_SETS(SET)                                               \
	FITQ2_CHUNK_SHORT_GATE_SETS(SET)                                    \
	SET(plain8, 1u << FITQ2_CODES, FITQ2_CHUNK_GROUPS, FITQ2_SHORT_RUN, \
	    FITQ2_TWO_BLOCKS, FITQ2_SHORT_GATES_NONE)

/* Class 80's runs of up to 64 rows, all that a tile can have, which share one read and decode of the matrix. LONG(name,
 * the first of three codes): beside the set's tall gates and ups a down that streams its rows and one that holds them.
 * ONCE(name, code): kernels for one code of five bits and more, whose registers hold no set of them */
#define FITQ2_LONG_SETS(LONG)          \
	LONG(fq2_fq3, FITQ2_FQ2)       \
	LONG(fq2p5_fq3p5, FITQ2_FQ2P5) \
	LONG(fq3_fq4, FITQ2_FQ3)       \
	LONG(fq3p5_fq4p5, FITQ2_FQ3P5)
#define FITQ2_ONCE_CODES(ONCE)   \
	ONCE(fq5, FITQ2_FQ5)     \
	ONCE(fq5p5, FITQ2_FQ5P5) \
	ONCE(fq6, FITQ2_FQ6)     \
	ONCE(plain8, FITQ2_CODES)

/* A tensor split's slices in a chunk's half of 512 rows, on class 80: most tiles have few rows there, so one of up to
 * eight runs through its matrices with one group of registers and down's of up to sixteen with two, in place of four,
 * and a narrow code's that leaves half of the warps no rows gives them up's product, or half of down's cells.
 * Kernels of their own: a whole matrix's stay as they are. SLICE(name, set, the groups of gate's and up's runs, of
 * down's, and the blocks a multiprocessor's registers are shared among), as the chunk's own at these rows */
#define FITQ2_SLICE_ROWS 512u
#define FITQ2_SLICE_SETS(SLICE)                                                \
	SLICE(fq2_fq3, FITQ2_THREE_CODES(FITQ2_FQ2), FITQ2_CHUNK_GROUPS,       \
	      FITQ2_CHUNK_GROUPS, FITQ2_THREE_BLOCKS)                          \
	SLICE(fq2p5_fq3p5, FITQ2_THREE_CODES(FITQ2_FQ2P5), FITQ2_CHUNK_GROUPS, \
	      FITQ2_CHUNK_GROUPS, FITQ2_THREE_BLOCKS)                          \
	SLICE(fq3_fq4, FITQ2_THREE_CODES(FITQ2_FQ3), FITQ2_CHUNK_GROUPS,       \
	      FITQ2_CHUNK_GROUPS, FITQ2_THREE_BLOCKS)                          \
	SLICE(fq3p5_fq4p5, FITQ2_THREE_CODES(FITQ2_FQ3P5), FITQ2_CHUNK_GROUPS, \
	      FITQ2_CHUNK_GROUPS, FITQ2_TWO_BLOCKS)                            \
	SLICE(fq1p5_fq2, FITQ2_THREE_CODES(FITQ2_FQ1P5),                       \
	      FITQ2_SHORT_RUN_OF_PAIRS, FITQ2_SHORT_RUN_OF_PAIRS,              \
	      FITQ2_TWO_BLOCKS)                                                \
	SLICE(fq1p25_fq1p75, FITQ2_THREE_CODES(FITQ2_FQ1P25),                  \
	      FITQ2_CHUNK_GROUPS, FITQ2_SHORT_RUN_OF_PAIRS, FITQ2_TWO_BLOCKS)  \
	SLICE(fq0p5_fq1, FITQ2_THREE_CODES(FITQ2_FQ0P5), FITQ2_CHUNK_GROUPS,   \
	      FITQ2_SHORT_RUN_OF_PAIRS, FITQ2_TWO_BLOCKS)
/* The narrow codes' tall gates and the downs in a half of 1,024 rows: SLICE(name, set, blocks a multiprocessor) */
#define FITQ2_TALL_SLICE_ROWS (2u * FITQ2_SLICE_ROWS)
#define FITQ2_TALL_SLICE_SETS(SLICE)                                       \
	SLICE(fq1p5_fq2, FITQ2_THREE_CODES(FITQ2_FQ1P5), FITQ2_TWO_BLOCKS) \
	SLICE(fq1p25_fq1p75, FITQ2_THREE_CODES(FITQ2_FQ1P25),              \
	      FITQ2_TWO_BLOCKS)                                            \
	SLICE(fq0p5_fq1, FITQ2_THREE_CODES(FITQ2_FQ0P5), FITQ2_TWO_BLOCKS)

/* At 1,024 rows these codes take the slice's short tiles. A whole matrix streams down's cells. */
#define FITQ2_PROMPT_SETS(SET)                     \
	SET(fq2_fq3, FITQ2_THREE_CODES(FITQ2_FQ2)) \
	SET(fq2p5_fq3p5, FITQ2_THREE_CODES(FITQ2_FQ2P5))

/* A wide step: a decode step of more rows than FITQ2_MOE_FEW_ROWS over a tensor split's slices, on class 80
 * (kernel_fitq2_wide_step.cuh). A chunk's tiles, record and combine; most of so few rows' tiles have one pair. The
 * parts of gate's and up's inputs are a block each, whose sums meet in the step's scratch: a launch needs it.
 * SET(the first code's to the last's name, the first of three codes) */
#define FITQ2_WIDE_STEP_THREADS 128u
#define FITQ2_WIDE_STEP_PARTS 2u
#define FITQ2_WIDE_STEP_DOWN_CELLS 2u /* rows of cells a block of down has */
#define FITQ2_WIDE_STEP_MOST_ROWS 64u
#define FITQ2_WIDE_STEP_MOST_BLOCKS 5u /* of a slice */
#define FITQ2_WIDE_STEP_SHARED_BYTES 2048u
#define FITQ2_WIDE_STEP_SETS(SET)        \
	SET(fq1p25_fq1p75, FITQ2_FQ1P25) \
	SET(fq1p5_fq2, FITQ2_FQ1P5)      \
	SET(fq1p75_fq2p5, FITQ2_FQ1P75)  \
	SET(fq2_fq3, FITQ2_FQ2)          \
	SET(fq2p5_fq3p5, FITQ2_FQ2P5)    \
	SET(fq3_fq4, FITQ2_FQ3)

/* A product reads its last group of factors in full pairs. Reserve the whole group even for one row. */
FITQ2_CHUNK_FUNCTION uint32_t fitq2_chunk_quantum_rows(uint32_t count)
{
	return (count + FITQ2_GROUP_ROWS - 1u) / FITQ2_GROUP_ROWS *
	       FITQ2_GROUP_ROWS;
}

FITQ2_CHUNK_FUNCTION uint32_t fitq2_chunk_quantum_index(uint32_t row,
							uint32_t block,
							uint32_t blocks)
{
	return (row / FITQ2_GROUP_ROWS * blocks + block) * FITQ2_GROUP_ROWS +
	       row % FITQ2_GROUP_ROWS;
}

struct fitq2_chunk_shared {
	uint32_t gate_values, quanta, sums, units, byte_count;
};
/* A block's shared memory: the offsets of its parts (the staged codes and up's outputs at 0) */
FITQ2_CHUNK_FUNCTION struct fitq2_chunk_shared
fitq2_chunk_shared_of(uint32_t groups, uint32_t blocks, bool is_gate_up)
{
	const uint32_t rows = groups * FITQ2_GROUP_ROWS,
		       staged = FITQ2_STAGED_BLOCKS * rows * FITQ2_BLOCK,
		       values = is_gate_up ? rows * FITQ2_ROW_VALUES *
						     FITQ2_VALUES_BYTES :
					     0u,
		       gate_values = staged > values ? staged : values,
		       quanta = gate_values + values,
		       sums = quanta + rows * blocks * FITQ2_NUMBER_BYTES,
		       units = sums + rows * FITQ2_NUMBER_BYTES;
	const struct fitq2_chunk_shared shared = {
		gate_values, quanta, sums, units,
		units + rows * FITQ2_NUMBER_BYTES
	};
	return shared;
}

/* The same of a block that holds down's rows: all of a run's blocks staged */
FITQ2_CHUNK_FUNCTION struct fitq2_chunk_shared
fitq2_chunk_held_shared_of(uint32_t groups, uint32_t blocks)
{
	const struct fitq2_chunk_shared ring =
		fitq2_chunk_shared_of(groups, blocks, false);
	const uint32_t more = (blocks - FITQ2_STAGED_BLOCKS) * groups *
			      FITQ2_GROUP_ROWS * FITQ2_BLOCK;
	const struct fitq2_chunk_shared shared = {
		ring.gate_values + more, ring.quanta + more, ring.sums + more,
		ring.units + more, ring.byte_count + more
	};
	return shared;
}

#endif
