/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_moe_records.h: the routed experts of a FITQ 2.0 layer on a card, whole or one card's slice of their inner
 * width, for a step of one row and for a prompt's chunk alike. C11 and CUDA. Its arithmetic is fitq2_math.h's.
 *
 * Contract:
 *   - Matrices: gate and up [inner outputs][hidden inputs], down [hidden outputs][inner inputs], each as the format's
 *     row in formats/weights/exl3_storage.h: tiles [inputs / 16][outputs / 16][tile words] uint32, FP32 row
 *     scales[outputs] (unit x s_row / 128: both rotations' factors are in it), FP16 output signs[outputs], FP16 input
 *     signs[inputs]; gate and up without their input signs, which a layer's experts share. An expert's matrices have a
 *     code of their own, gate and up one: the expert table's entry names it (formats/weights/expert_scale_form.h
 *     EXPERT_SCALE_CODED), so jobs and tiles carry it, and one launch runs a layer of any codes.
 *   - The plain launches (fitq2_moe.h), every one with this record: the operands (a step's tables, the rows' INT8
 *     operands); gate and up with the activation, which writes the places' operands; down; the combine. A launch of
 *     its own may do the work of several: what counts is the last output.
 *   - Routes: a tile is an expert's next up to WIDE_TILE_PAIRS pairs of the sorted pairs (expert_tile_records.h),
 *     ascending experts, empty ones last. A chunk's come from the router's wide select; a step's are made from its
 *     job table by the operand launch. A pair's place is its index in the sorted pairs: what a product writes and
 *     what down reads lies by place, an expert's rows beside each other.
 *   - An operand is INT8 codes [rows][inputs] with, of each block of 128 inputs, its FP32 step and the sum of its
 *     codes. Gate and up share a row's one operand, whose steps are no less than the layer's floor; down's is a
 *     pair's. A product makes the quanta from the steps, and holds its sums in 32 or 64 bits as fitq2_math.h says of
 *     the code.
 *   - No order, split or row count changes a bit: a product's sum over the inputs is a whole number.
 *   - The workspace holds nothing between the launches of two layers. A row no pair names gets zeros, so
 *     one that the prefill cone took the picks from (router_wide_cone).
 *   - A step's fast launch adds its blocks' parts of an output in a scratch of its own, int64
 *     [FITQ2_MOE_SCRATCH_PLACES][hidden]: one or more partial sums per output, by place. It is
 *     zero before and after every call; the loader makes it so once. A chunk's call and the plain launches have none.
 */
#ifndef FITQ2_MOE_RECORDS_H
#define FITQ2_MOE_RECORDS_H

#include <stdint.h>

#include "engine/library/block_scaled_linear/expert_tile_records.h"

#ifdef __CUDACC__
#define FITQ2_MOE_LAYOUT __host__ __device__ static inline
#else
#define FITQ2_MOE_LAYOUT static inline
#endif

#define FITQ2_BLOCK 128u /* an activation block and every rotation */
#define FITQ2_MOE_PROJECTIONS 2u /* gate and up */
#define FITQ2_MOE_PART_ALIGNMENT 256u
#define FITQ2_MOE_RECORD_BYTES 104u
#define FITQ2_MOE_SCRATCH_PLACES 384u /* a step's most: 64 rows x 6 routes */
#define FITQ2_MOE_NOWHERE UINT64_MAX /* no range: 0 is an offset */
#define FITQ2_PLACE_BYTES 32u
#define FITQ2_ROUTE_BYTES 16u

struct fitq2_moe_record {
	uint64_t jobs_offset; /* read, a step's: struct expert_job_record [tile_count]; FITQ2_MOE_NOWHERE for a chunk */
	uint64_t tiles_offset; /* struct wide_expert_tile [tile_count]: a chunk's, read; a step's, in the workspace */
	uint64_t pairs_offset; /* struct wide_pair [rows x routes], sorted: as the tiles */
	uint64_t hidden_offset; /* read: bfloat16 [row_count][hidden] */
	uint64_t input_signs_offset; /* read: float16 [hidden], every gate's and up's of the layer */
	uint64_t workspace_offset; /* fitq2_moe_workspace_bytes */
	uint64_t output_offset; /* written: float32 [row_count][hidden] */
	uint64_t shared_offset; /* with shared_sum: bfloat16 [row_count][hidden], read and written */
	uint64_t scratch_offset; /* zero before and after: int64 [FITQ2_MOE_SCRATCH_PLACES][hidden], or NOWHERE */
	uint32_t row_count;
	uint32_t tile_count; /* a step's job capacity; a chunk's tiles */
	uint32_t intermediate; /* the card's slice of the experts' inner width, a multiple of 128 */
	uint32_t shared_sum; /* 1: the sums are added to shared_offset's rows and rounded to bfloat16 */
	float activation_limit; /* the SwiGLU limit; 0: none */
	/* the least step of the rows' operands and the unit of gate's and up's sums, 2^e (fitq2_step_floor) */
	float step_floor;
	uint32_t pass; /* the plain products' (enum fitq2_moe_pass); others 0 */
	uint32_t codes; /* a chunk's fast product: the tiles it takes (fitq2_chunk_takes); others 0 */
};
enum fitq2_moe_pass { FITQ2_MOE_GATE_UP = 0, FITQ2_MOE_DOWN = 1 };

/* What the activation and the combine need of a place's and a pair's expert, written with the tiles: arena offsets of
 * FP16 signs. A place of no pair has is_routed 0, a pair of no route the place FITQ2_MOE_NO_PLACE. */
struct fitq2_place {
	uint64_t gate_signs_offset; /* output signs [inner] */
	uint64_t up_signs_offset;
	uint64_t down_signs_offset; /* down's input signs [inner] */
	uint32_t is_routed;
	uint32_t row;
};
struct fitq2_route {
	uint64_t signs_offset; /* down's output signs [hidden] */
	float route_weight;
	uint32_t place;
};
#define FITQ2_MOE_NO_PLACE UINT32_MAX
RECORD_HAS(fitq2_moe_record, FITQ2_MOE_RECORD_BYTES);
RECORD_HAS(fitq2_place, FITQ2_PLACE_BYTES);
RECORD_HAS(fitq2_route, FITQ2_ROUTE_BYTES);

/* The workspace of rows x routes places, each part 256-aligned */
enum fitq2_moe_part {
	FITQ2_PART_TILES, /* a step's */
	FITQ2_PART_PAIRS, /* a step's */
	FITQ2_PART_PLACES, /* struct fitq2_place [places] */
	FITQ2_PART_ROUTES, /* struct fitq2_route [places], by pair_index */
	FITQ2_PART_ROW_CODES, /* int8 [rows][hidden] */
	FITQ2_PART_ROW_STEPS, /* float32 [rows][hidden / 128] */
	FITQ2_PART_ROW_SUMS, /* int32 [rows][hidden / 128] */
	FITQ2_PART_PLACE_CODES, /* int8 [places][intermediate] */
	FITQ2_PART_PLACE_STEPS, /* float32 [places][intermediate / 128] */
	FITQ2_PART_PLACE_SUMS, /* int32 [places][intermediate / 128] */
	FITQ2_PART_DOWN_OUTPUTS, /* float32 [places][hidden] */
	FITQ2_PARTS
};
struct fitq2_moe_sizes {
	uint64_t rows, routes_per_row, hidden, intermediate;
};
FITQ2_MOE_LAYOUT uint64_t fitq2_moe_part_bytes(uint32_t part,
					       const struct fitq2_moe_sizes *of)
{
	const uint64_t places = of->rows * of->routes_per_row;
	switch (part) {
	case FITQ2_PART_TILES:
		return places * sizeof(struct wide_expert_tile);
	case FITQ2_PART_PAIRS:
		return places * sizeof(struct wide_pair);
	case FITQ2_PART_PLACES:
		return places * sizeof(struct fitq2_place);
	case FITQ2_PART_ROUTES:
		return places * sizeof(struct fitq2_route);
	case FITQ2_PART_ROW_CODES:
		return of->rows * of->hidden;
	case FITQ2_PART_ROW_STEPS:
	case FITQ2_PART_ROW_SUMS:
		return of->rows * (of->hidden / FITQ2_BLOCK) * sizeof(float);
	case FITQ2_PART_PLACE_CODES:
		return places * of->intermediate;
	case FITQ2_PART_PLACE_STEPS:
	case FITQ2_PART_PLACE_SUMS:
		return places * (of->intermediate / FITQ2_BLOCK) *
		       sizeof(float);
	case FITQ2_PART_DOWN_OUTPUTS:
		return places * of->hidden * sizeof(float);
	default:
		return 0;
	}
}
FITQ2_MOE_LAYOUT uint64_t
fitq2_moe_part_offset(uint32_t part, const struct fitq2_moe_sizes *of)
{
	uint64_t offset = 0;
	for (uint32_t before = 0; before < part; before++)
		offset += (fitq2_moe_part_bytes(before, of) +
			   FITQ2_MOE_PART_ALIGNMENT - 1u) /
			  FITQ2_MOE_PART_ALIGNMENT * FITQ2_MOE_PART_ALIGNMENT;
	return offset;
}
FITQ2_MOE_LAYOUT uint64_t
fitq2_moe_workspace_bytes(const struct fitq2_moe_sizes *of)
{
	return fitq2_moe_part_offset(FITQ2_PARTS, of);
}

#endif
