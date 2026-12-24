/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_ldlq_reference.h: block LDLQ over the EXL3 tile encoder (exl3_ldlq_reference.c), the normative form of
 * exl3_ldlq.cu. A matrix V [rows][columns] (rows its outputs, columns its inputs, in the codebook's units) with the
 * input Hessian H = M D M^T (M [columns][columns] unit upper triangular in 16-column blocks): the 16-column blocks are
 * searched in turn, block j's targets V less the earlier blocks' errors (value found - V) times M's rows of those
 * blocks, so that tr(dV H dV^T) is the blocks' own errors in D's metric (QTIP's BlockLDLQ). One tile is 16 inputs by 16
 * outputs; ring position p holds input exl3_ring_input(p) and output exl3_ring_output(p) (EXL3's storage order).
 * exl3_ldlq_reference(bits K 1..8, matrices, rows, columns, values [matrices][rows][columns], factors
 * [matrices][columns][columns], states [matrices][columns / 16][rows / 16][256]): the MUL1 codebook, EXACT numerics;
 * a tile's trellis states in ring order, the tiles in the file's order. 0, or -1 on bad arguments or no memory.
 */
#ifndef EXL3_LDLQ_REFERENCE_H
#define EXL3_LDLQ_REFERENCE_H

#include <stdint.h>

#ifdef __CUDACC__
#define EXL3_LDLQ_EVERYWHERE __host__ __device__
#else
#define EXL3_LDLQ_EVERYWHERE
#endif

#define EXL3_TILE_SIDE 16
#define EXL3_TILE_VALUES 256
#define EXL3_RING_LANE_PLACES 8 /* a ring lane's consecutive positions */
#define EXL3_RING_LANES_ACROSS \
	4 /* lanes side by side over a half tile's inputs */
#define EXL3_RING_PAIR 2 /* neighbouring inputs of a place's low bit */
#define EXL3_RING_INPUT_HALF 2 /* a place's bit: the inputs' upper half */
#define EXL3_RING_OUTPUT_HALF 4 /* a place's bit: the outputs' upper half */
#define EXL3_HALF_SIDE (EXL3_TILE_SIDE / 2)

/* the input (column of the tile) of ring position p */
static inline EXL3_LDLQ_EVERYWHERE int exl3_ring_input(int position)
{
	const int lane = position / EXL3_RING_LANE_PLACES,
		  place = position % EXL3_RING_LANE_PLACES;
	return lane % EXL3_RING_LANES_ACROSS * EXL3_RING_PAIR +
	       place % EXL3_RING_PAIR +
	       ((place & EXL3_RING_INPUT_HALF) != 0 ? EXL3_HALF_SIDE : 0);
}

/* its output (row of the tile) */
static inline EXL3_LDLQ_EVERYWHERE int exl3_ring_output(int position)
{
	const int lane = position / EXL3_RING_LANE_PLACES,
		  place = position % EXL3_RING_LANE_PLACES;
	return lane / EXL3_RING_LANES_ACROSS +
	       ((place & EXL3_RING_OUTPUT_HALF) != 0 ? EXL3_HALF_SIDE : 0);
}

#ifdef __cplusplus
extern "C" {
#endif

int exl3_ldlq_reference(int bits, int matrices, int rows, int columns,
			const float *values, const float *factors,
			uint16_t *states);

#ifdef __cplusplus
}
#endif

#endif
