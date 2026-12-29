/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_fitq2_moe_card_test.c: the launches of a FITQ 2.0 layer's routed experts (engine/library/fitq2/) on one
 * card against the host's reference (fitq2_moe_reference.h), bit for bit, every part of the workspace in the order the
 * launches write it, then the rows.
 *   - Cases: a step of 1 to 64 rows from the router's job table and a chunk of up to 200 from its pairs and tiles
 *     (experts of more than 64 pairs: two tiles), the slices 512, 640 and 2,304. Expert e's gate and up have code e of
 *     the format's fifteen and plain8, its down another: every code on both sides, all in one call. A row's six
 *     experts lie in its slots in no order; rows no pair names give zeros.
 *   - Rows of plain values, of blocks of zeros, of zeros alone, of blocks far under the layer's floor and of blocks
 *     from 2^0 down to 2^-30 (down's blocks that count 0), in turn.
 *   - The sums as FP32 rows, and added to the shared expert's bfloat16 rows.
 *   - The bytes between two matrices are random; no launch writes a matrix or beyond its ranges. The workspace holds
 *     STALE_BYTE before every call: what a launch reads of it, one before it has written.
 *   - On the host, a layer cut among the four cards of a tensor split (512, 640, 512, 640) against the whole one:
 *     the cards' activations as down's operands, their steps and sums are the whole one's bits. Down's outputs are
 *     not: each card rounds a part of its own and the parts are added, so they differ by those roundings alone where
 *     every block that counts in a part counts in the whole.
 *   - A chunk by its fast launches (fitq2_chunk.h) in runs of 32 rows, then in the long ones, then by the plain ones:
 *     the same bits in every part but the tables.
 *   - Chunks of 300 to 4,096 rows, which the reference would take minutes for: every form of the fast launches
 *     against the plain ones on the same card, in every part and in the rows, and the plain ones' rows against the
 *     reference at six of them from the first to the last; there a changed gate and a changed down show too.
 *   - A step with the scratch and codes up to fq4p5 is the fast launches' (fitq2_step.h): the rows are the
 *     reference's, the workspace's parts are not compared, the scratch is zero again. In one launch where the card
 *     holds it, in two for more rows; the codes of one stage length and of all.
 *   - A chunk's tables of 9 to 64 rows over a tensor split's slices, with the scratch, are a wide step's
 *     (fitq2_chunk_records.h): every set of its codes, tiles of one pair and of up to 64, fewer live rows than the
 *     call has; the reference's bits in every part and the rows, the scratch zero again, and the chunk's own launches
 *     beside it.
 *   - Behind the tables (case_at): every code alone in steps of one to eight rows over a whole slice, and every set of
 *     codes a chunk has kernels for in one chunk of the first kind and in eight of the second.
 *   - Last, eight-row steps where two rows of a job share a read (own_step_shapes): layers of one code from fq3p5 on,
 *     then of the sets of three neighbours that no case above has (own_step_sets). Behind them chunks of every code
 *     below fq2 whose experts have 1 to 64 rows (run_rows), and those of the whole matrices as the live rows of a
 *     chunk of 1,024. Behind them the slices' chunks of 512 rows, and of narrow codes' of 1,024, by the kernels
 *     of their own (half_run_rows).
 *   - Sums as large as they come (aligned_shapes), every code in steps and chunks: a row whose every code is 127 or
 *     -127, gates, ups and downs with outputs that follow the codes and outputs against them. A down's sums reach the
 *     format's bound, so one that is held in 64 bits passes 32 wherever the slice's inputs allow it. A gate's or an
 *     up's come near theirs, and pass 32 bits where they are held in 64.
 *   - Planted: bits of a gate's and of a down's last tiles changed on the card and in the reference, as many tiles as
 *     it takes for LEAST_CHANGED values of the rows the reference leaves: the reference's rows again in every value.
 * It runs on every class of card and needs one free (gpu_run), and prints how many cases there are and each one's
 * seconds. FIRST END: those cases alone. list: every case's number and what it is, without a card (parts of a run and
 * the cases of a planted build are chosen from it).
 */
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "engine/backend/backend_seam.h"
#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/formats/fitq/fitq2_order.h"
#include "engine/formats/weights/expert_scale_form.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "engine/library/fitq2/fitq2_chunk_records.h"
#include "engine/library/fitq2/fitq2_math.h"
#include "engine/library/fitq2/fitq2_moe.h"
#include "engine/library/fitq2/fitq2_moe_reference.h"
#include "engine/library/fitq2/fitq2_step_records.h"
#include "engine/library/moe/moe_dispatch_records.h"
#include "models/deepseek_v41_flash/moe/ds41f_fitq2_moe_geometry.h"

static const struct fitq2_moe_geometry geometry = DS41F_FITQ2_MOE_GEOMETRY;

#define HIDDEN DS41F_HIDDEN
#define ROUTES DS41F_EXPERTS_PER_ROW
#define EXPERTS 16u /* one a code */
#define STEP_CODES 3u /* of a layer in the maps */
#define MATRICES TEST_FITQ2_MATRICES
#define DOWN_MATRIX TEST_FITQ2_DOWN
#define CODES (FITQ2_CODES + 1u) /* plain8 behind them */
#define DOWN_CODE_STEP 5u /* expert e's down has code (5 e + 3) % 16 */
#define DOWN_CODE_FIRST 3u
#define HOST_ROWS 200u /* the most whose every row the host computes */
#define TIED_ROWS 6u /* of a chunk of more: those it computes */
#define LEAST_CHANGED 16u /* row values that a plant has to change */
#define PLANTED_TILES 256u /* the most a plant takes for that */
#define HELD_ROWS \
	520u /* over FITQ2_CHUNK_NARROW_FEW_ROWS: a whole slice's long runs held */
#define MOST_ROWS 4096u /* a pipeline's largest chunk */
#define MOST_PLACES (MOST_ROWS * ROUTES)
#define WORK_CAPACITY (896ull << 20)
#define WEIGHTS_CAPACITY (640ull << 20)
#define TAIL_BYTES 64u /* random, behind each matrix */
#define STALE_BYTE 0xA5 /* as an offset no address, as a place none */
#define PART_ARGUMENTS 2 /* the first case and the end of a part */
#define LIST_ARGUMENT "list"
#define LIST_ARGUMENTS 1 /* that word alone */
#define DECIMAL 10
#define SECONDS_A_NANOSECOND 1e-9
#define ACTIVATION_LIMIT 10.0f
#define ROW_KINDS 5u
#define LEAST_BLOCK_SHIFT 30u
#define FLOOR_ROW_DIVISOR 1048576.0f /* 2^20: far under the floor */
#define NORM_WEIGHT \
	2.0f /* the layer's norm: every weight, above the rows' rms */
#define WEIGHT_STEPS 1000u
#define WEIGHT_LEAST 0.05f
#define WEIGHT_DIVISOR 2500.0f
#define BFLOAT16_SHIFT 16u
#define DRAWS_A_ROW 1000u
#define SIGN_STREAM 71u
#define FIRST_STREAM 900u
#define HIDDEN_SALT 0x101u
#define WEIGHT_SALT 0x202u
#define TAIL_SALT 0x404u
#define HALF_ONE 0x3C00u
#define CUT_STREAM 7000u
#define CUT_ROWS 6u
#define CUT_FIRST_EXPERT 4u
#define CUT_EXPERTS 8u
/* over the parts' sizes: a sum's conversion to FP32 and its product with the row scale, half a unit in the last place
 * each, and the same two of the whole */
#define PART_ROUNDING 0x1p-22
#define STEP_ROWS 8u
#define SET_ROWS 70u /* a set's chunk: a short last tile, a silent row */
#define LONG_ROWS 1024u /* the PRO's own chunk kernels begin */
#define HALF_ROWS 2048u /* of a tensor split's chunk */
#define WIDE_STEP_ROWS 24u /* four users' step of a tensor split */
/* The aligned row, a call's first, has one value a block, 127 x 2^2, so every code is 127 or -127, 2^6 of the floor.
 * A level gate and up leave one value a block, their limit's square: just under 127, so down's codes are 127 too. A
 * normed row can have half of it in every block: the narrow codes' sums stay under their bound all the same, plain8's
 * pass it. */
#define ALIGNED_LAYER UINT32_MAX /* in place of a first expert */
#define ALIGNED_VALUE 508.0f
#define ALIGNED_PLACE_STEP 37u
#define ALIGNED_LIMIT 11.26f
#define ALIGNED_CODE 127
/* of experts, in turn: a gate and up along the row; a down along a level gate's and up's */
#define ALIGNED_KINDS 2u
#define ALIGNED_BOUND_PART 4u /* of a gate's or an up's; a down's is reached */
#define PLAIN8_CENTRE_X2 256u

struct moe_case {
	uint32_t rows, live, inner;
	/* the ones its rows choose from; the first ALIGNED_LAYER: aligned_shapes */
	uint32_t first_expert, experts;
	bool is_chunk, is_shared, is_planted;
	/* with the scratch, which a fast step takes, and the codes of its experts from the first on; 0: every one */
	uint32_t first_code, codes;
};
static const struct moe_case cases[] = {
	{ 1, 1, DS41F_FITQ2_NARROW_SLICE, 0, EXPERTS, false, false, true, 0,
	  0 },
	{ 3, 3, DS41F_FITQ2_WIDE_SLICE, 0, EXPERTS, false, true, false, 0, 0 },
	{ 9, 8, DS41F_FITQ2_NARROW_SLICE, 0, EXPERTS, false, false, false, 0,
	  0 },
	{ 20, 20, DS41F_FITQ2_WIDE_SLICE, 9, 7, false, false, false, 0, 0 },
	{ 64, 64, DS41F_FITQ2_WIDE_SLICE, 0, EXPERTS, false, true, false, 0,
	  0 },
	{ 1, 1, DS41F_FITQ2_FULL_SLICE, 5, 6, false, false, false, 0, 0 },
	{ 5, 4, DS41F_FITQ2_FULL_SLICE, 6, 8, false, true, false, 0, 0 },
	{ 1, 1, DS41F_FITQ2_WIDE_SLICE, 0, EXPERTS, true, false, false, 0, 0 },
	{ 70, 69, DS41F_FITQ2_NARROW_SLICE, 0, EXPERTS, true, true, false, 0,
	  0 },
	{ 80, 80, DS41F_FITQ2_FULL_SLICE, 7, 6, true, false, false, 0, 0 },
	{ HOST_ROWS, HOST_ROWS, DS41F_FITQ2_WIDE_SLICE, 0, EXPERTS, true, true,
	  true, 0, 0 },
	{ 130, 129, DS41F_FITQ2_NARROW_SLICE, 0, 9, true, true, false,
	  FITQ2_FQ2P5, 3 },
	/* narrow codes in a whole slice: down's short runs held */
	{ 140, 139, DS41F_FITQ2_FULL_SLICE, 0, 6, true, true, true, FITQ2_FQ1P5,
	  3 },
	/* gate's and up's short runs of the wider codes, a last group of rows not full */
	{ 60, 59, DS41F_FITQ2_WIDE_SLICE, 0, 9, true, true, true, FITQ2_FQ2P5,
	  3 },
	{ 30, 30, DS41F_FITQ2_FULL_SLICE, 0, 9, true, false, true, FITQ2_FQ2P5,
	  3 },
	{ 100, 97, DS41F_FITQ2_NARROW_SLICE, 0, 9, true, false, true, FITQ2_FQ2,
	  3 },
	{ 1, 1, DS41F_FITQ2_NARROW_SLICE, 0, 12, false, false, true, 0,
	  FITQ2_FQ5 },
	{ 1, 1, DS41F_FITQ2_WIDE_SLICE, 0, 8, false, true, false, FITQ2_FQ2,
	  2 },
	{ 1, 1, DS41F_FITQ2_WIDE_SLICE, 0, 12, false, false, false, FITQ2_FQ2,
	  4 },
	{ 1, 1, DS41F_FITQ2_FULL_SLICE, 0, 7, false, true, true, FITQ2_FQ2P5,
	  3 },
	{ 2, 2, DS41F_FITQ2_FULL_SLICE, 0, 8, false, false, false, FITQ2_FQ1P75,
	  3 },
	{ 3, 3, DS41F_FITQ2_WIDE_SLICE, 0, 12, false, true, true, 0,
	  FITQ2_FQ5 },
	{ 5, 4, DS41F_FITQ2_NARROW_SLICE, 0, 12, false, true, false, FITQ2_FQ2,
	  4 },
	{ 7, 7, DS41F_FITQ2_WIDE_SLICE, 0, 12, false, false, false, 0,
	  FITQ2_FQ5 },
	{ 8, 8, DS41F_FITQ2_FULL_SLICE, 0, 9, false, true, true, FITQ2_FQ2, 4 },
	{ 40, 37, DS41F_FITQ2_NARROW_SLICE, 0, 12, false, true, false,
	  FITQ2_FQ1, 6 },
	{ 7, 6, DS41F_FITQ2_FULL_SLICE, 0, 7, false, true, false, FITQ2_FQ2,
	  4 },
	/* Whole matrices in the two overlapping sets of the pipeline. Include a short last tile and a silent row. */
	{ 70, 69, DS41F_FITQ2_FULL_SLICE, 0, 7, true, true, true, FITQ2_FQ2P5,
	  3 },
	{ 35, 35, DS41F_FITQ2_FULL_SLICE, 0, 8, true, false, false, FITQ2_FQ2,
	  3 },
	{ 2, 2, DS41F_FITQ2_FULL_SLICE, 0, 8, false, false, true, FITQ2_FQ2,
	  3 },
	/* A step's passes: a launch for the codes below five bits, one for the wider, or both. Rows without a job, one
	 * and two live of eight, jobs of several rows. */
	{ 2, 2, DS41F_FITQ2_NARROW_SLICE, 0, 6, false, false, true, FITQ2_FQ2P5,
	  1 },
	{ 6, 6, DS41F_FITQ2_WIDE_SLICE, 0, 8, false, false, true, FITQ2_FQ2P5,
	  3 },
	{ 3, 3, DS41F_FITQ2_NARROW_SLICE, 0, 6, false, false, true, FITQ2_FQ0P5,
	  1 },
	{ 4, 4, DS41F_FITQ2_WIDE_SLICE, 0, 6, false, true, false, FITQ2_FQ1,
	  1 },
	{ 6, 6, DS41F_FITQ2_FULL_SLICE, 0, 6, false, false, false, FITQ2_FQ1P5,
	  1 },
	{ 6, 5, DS41F_FITQ2_WIDE_SLICE, 0, 12, false, true, true, FITQ2_FQ2,
	  10 },
	{ 8, 8, DS41F_FITQ2_FULL_SLICE, 0, 6, false, false, true, FITQ2_FQ4,
	  6 },
	{ 8, 1, DS41F_FITQ2_FULL_SLICE, 0, 6, false, false, true, FITQ2_FQ2,
	  3 },
	{ 8, 2, DS41F_FITQ2_WIDE_SLICE, 0, 9, false, true, true, FITQ2_FQ1P5,
	  4 },
	{ 8, 1, DS41F_FITQ2_WIDE_SLICE, 0, 6, false, false, true, FITQ2_FQ5P5,
	  1 },
	{ 8, 4, DS41F_FITQ2_WIDE_SLICE, 0, 12, false, true, true, FITQ2_FQ6,
	  2 },
	{ 8, 6, DS41F_FITQ2_FULL_SLICE, 0, 6, false, false, true, FITQ2_FQ5,
	  4 },
	{ 8, 8, DS41F_FITQ2_FULL_SLICE, 0, 6, false, false, true, FITQ2_CODES,
	  1 },
	/* the quarter codes, whose tiles are no whole vectors: a whole matrix's down and a slice's */
	{ 3, 3, DS41F_FITQ2_FULL_SLICE, 0, 6, false, false, true, FITQ2_FQ0P75,
	  1 },
	{ 2, 2, DS41F_FITQ2_FULL_SLICE, 0, 6, false, false, true, FITQ2_FQ1P25,
	  1 },
	{ 3, 3, DS41F_FITQ2_FULL_SLICE, 0, 6, false, false, true, FITQ2_FQ1P75,
	  1 },
	{ 8, 7, DS41F_FITQ2_WIDE_SLICE, 0, 6, false, false, true, FITQ2_FQ0P75,
	  1 },
	{ 6, 6, DS41F_FITQ2_NARROW_SLICE, 0, 6, false, false, true,
	  FITQ2_FQ1P25, 1 },
	{ 1, 1, DS41F_FITQ2_WIDE_SLICE, 0, 6, false, false, true, FITQ2_FQ1P75,
	  1 },
	/* the codes with fine planes, one row and eight */
	{ 1, 1, DS41F_FITQ2_NARROW_SLICE, 0, 6, false, false, true, FITQ2_FQ5,
	  1 },
	{ 1, 1, DS41F_FITQ2_FULL_SLICE, 0, 6, false, false, true, FITQ2_FQ5P5,
	  1 },
	{ 1, 1, DS41F_FITQ2_WIDE_SLICE, 0, 6, false, false, true, FITQ2_FQ6,
	  1 },
	{ 8, 8, DS41F_FITQ2_WIDE_SLICE, 0, 6, false, false, true, FITQ2_FQ5,
	  1 },
	{ 8, 8, DS41F_FITQ2_NARROW_SLICE, 0, 6, false, false, true, FITQ2_FQ5P5,
	  1 },
	{ 8, 8, DS41F_FITQ2_FULL_SLICE, 0, 6, false, false, true, FITQ2_FQ6,
	  1 },
	/* every code in one call; the first one's few shared rows hide
	 * any plant, the two behind it show theirs */
	{ 6, 6, DS41F_FITQ2_FULL_SLICE, 0, EXPERTS, false, true, false,
	  FITQ2_FQ0P5, CODES },
	{ 8, 8, DS41F_FITQ2_FULL_SLICE, 0, EXPERTS, false, false, true,
	  FITQ2_FQ0P5, CODES },
	{ 6, 6, DS41F_FITQ2_WIDE_SLICE, 0, EXPERTS, false, true, true,
	  FITQ2_FQ0P5, CODES },
	{ 8, 7, DS41F_FITQ2_NARROW_SLICE, 0, EXPERTS, false, true, false,
	  FITQ2_FQ0P5, CODES },
	/* a digit a lane where the cases above and each code's alone (case_at) do not have it: three codes a pass, in
	 * every slice */
	{ 1, 1, DS41F_FITQ2_NARROW_SLICE, 0, 9, false, false, true, FITQ2_FQ2,
	  3 },
	{ 8, 8, DS41F_FITQ2_NARROW_SLICE, 0, 9, false, true, false, FITQ2_FQ1P5,
	  3 },
	{ 8, 7, DS41F_FITQ2_WIDE_SLICE, 0, 9, false, false, true, FITQ2_FQ2,
	  3 },
	{ 4, 4, DS41F_FITQ2_WIDE_SLICE, 0, 6, false, false, true, FITQ2_FQ3P5,
	  1 },
	{ 5, 5, DS41F_FITQ2_FULL_SLICE, 0, 9, false, false, true, FITQ2_FQ1P5,
	  3 },
	/* a pipeline's step as it is prepared, eight rows, with one token and its five drafts: whole matrices, the
	 * codes of the 2.60 and of the 3.25 bpw map's last layers */
	{ 8, 6, DS41F_FITQ2_FULL_SLICE, 0, 9, false, true, true, FITQ2_FQ2, 3 },
	{ 8, 6, DS41F_FITQ2_FULL_SLICE, 0, 9, false, false, true, FITQ2_FQ2P5,
	  3 },
	{ 8, 6, DS41F_FITQ2_FULL_SLICE, 0, 9, false, true, true, FITQ2_FQ3, 3 },
	/* the same rows over a tensor split's slices: the kernels for exactly these codes */
	{ 8, 6, DS41F_FITQ2_WIDE_SLICE, 0, 9, false, true, true, FITQ2_FQ3, 3 },
	{ 8, 7, DS41F_FITQ2_NARROW_SLICE, 0, 12, false, false, true, FITQ2_FQ3,
	  3 },
	{ 8, 1, DS41F_FITQ2_WIDE_SLICE, 0, 9, false, false, true, FITQ2_FQ3,
	  3 },
	{ 8, 8, DS41F_FITQ2_WIDE_SLICE, 0, 12, false, true, true, FITQ2_FQ2P5,
	  3 },
	{ 8, 6, DS41F_FITQ2_NARROW_SLICE, 0, 9, false, false, true, FITQ2_FQ2P5,
	  3 },
	{ 8, 6, DS41F_FITQ2_WIDE_SLICE, 0, 9, false, true, true, FITQ2_FQ2, 3 },
	/* and over a whole matrix, two rows of a job a read: jobs of eight, of one alone, of both kinds */
	{ 8, 8, DS41F_FITQ2_FULL_SLICE, 0, 6, false, false, true, FITQ2_FQ3,
	  3 },
	{ 8, 7, DS41F_FITQ2_FULL_SLICE, 0, 6, false, true, true, FITQ2_FQ2P5,
	  3 },
	{ 8, 1, DS41F_FITQ2_FULL_SLICE, 0, 9, false, false, true, FITQ2_FQ2,
	  3 },
	{ 8, 3, DS41F_FITQ2_FULL_SLICE, 0, 12, false, false, false, FITQ2_FQ3,
	  3 },
	/* a matrix read once for a job's rows on the PRO: one live row, two and seven over shared ones, 48 jobs */
	{ 8, 1, DS41F_FITQ2_FULL_SLICE, 0, 9, false, false, true, FITQ2_FQ3,
	  3 },
	{ 8, 2, DS41F_FITQ2_FULL_SLICE, 0, 9, false, true, true, FITQ2_FQ3, 3 },
	{ 8, 7, DS41F_FITQ2_FULL_SLICE, 0, ROUTES, false, true, true, FITQ2_FQ3,
	  STEP_CODES },
	{ 8, 8, DS41F_FITQ2_FULL_SLICE, 0, EXPERTS, false, true, false,
	  FITQ2_FQ3, 3 },
};

/* Down's runs beyond the reference's rows: long ones a block ahead in a whole slice, narrow codes' held. Then the rows
 * of a tensor split's chunks and of a pipeline's longest: the sets of codes of the 2.60 bpw map's layers, and every
 * code */
static const struct moe_case large_cases[] = {
	{ 300, 300, DS41F_FITQ2_WIDE_SLICE, 0, EXPERTS, true, false, true, 0,
	  0 },
	{ 300, 299, DS41F_FITQ2_FULL_SLICE, 5, 7, true, false, true, 0, 0 },
	{ HELD_ROWS, HELD_ROWS, DS41F_FITQ2_FULL_SLICE, 0, 6, true, false, true,
	  FITQ2_FQ1P5, 3 },
	{ 512, 511, DS41F_FITQ2_NARROW_SLICE, 0, 12, true, false, false,
	  FITQ2_FQ2P5, 3 },
	{ 512, 512, DS41F_FITQ2_WIDE_SLICE, 0, 12, true, false, false,
	  FITQ2_FQ1P5, 3 },
	{ 512, 512, DS41F_FITQ2_WIDE_SLICE, 0, EXPERTS, true, false, false, 0,
	  0 },
	{ 1024, 1024, DS41F_FITQ2_NARROW_SLICE, 0, 12, true, false, false,
	  FITQ2_FQ1P5, 3 },
	{ 1024, 1023, DS41F_FITQ2_WIDE_SLICE, 0, 12, true, false, false,
	  FITQ2_FQ2P5, 3 },
	{ 1024, 1024, DS41F_FITQ2_NARROW_SLICE, 0, EXPERTS, true, false, false,
	  0, 0 },
	{ 2048, 2048, DS41F_FITQ2_NARROW_SLICE, 0, 12, true, false, true,
	  FITQ2_FQ2P5, 3 },
	{ 2048, 2047, DS41F_FITQ2_WIDE_SLICE, 0, 12, true, false, false,
	  FITQ2_FQ2, 3 },
	{ 2048, 2048, DS41F_FITQ2_WIDE_SLICE, 0, EXPERTS, true, false, false, 0,
	  0 },
	{ 2048, 2048, DS41F_FITQ2_FULL_SLICE, 0, 7, true, false, false,
	  FITQ2_FQ1P75, 3 },
	/* a whole slice's long tiles apart from its short ones */
	{ 2048, 2048, DS41F_FITQ2_FULL_SLICE, 0, EXPERTS, true, false, true,
	  FITQ2_FQ2, 3 },
	{ 2048, 2047, DS41F_FITQ2_FULL_SLICE, 0, 9, true, false, true,
	  FITQ2_FQ2P5, 3 },
	{ MOST_ROWS, MOST_ROWS, DS41F_FITQ2_FULL_SLICE, 0, 9, true, false, true,
	  FITQ2_FQ2, 3 },
	{ MOST_ROWS, MOST_ROWS, DS41F_FITQ2_WIDE_SLICE, 0, 12, true, false,
	  true, FITQ2_FQ2P5, 3 },
	{ MOST_ROWS, MOST_ROWS - 1u, DS41F_FITQ2_NARROW_SLICE, 0, EXPERTS, true,
	  false, false, 0, 0 },
};

/* Every code alone in steps, then the chunks of every set of codes */
#define SET_CODES(name, codes, tall_groups, few_groups, resident, \
		  few_gate_rows)                                  \
	codes,
static const uint32_t chunk_sets[] = { FITQ2_CHUNK_SETS(SET_CODES) };
static const struct set_chunk {
	uint32_t rows, live, inner;
	bool is_planted;
} set_chunks[] = {
	{ SET_ROWS, SET_ROWS - 1u, DS41F_FITQ2_FULL_SLICE, false },
	{ LONG_ROWS, LONG_ROWS, DS41F_FITQ2_FULL_SLICE, false },
	{ LONG_ROWS, LONG_ROWS, DS41F_FITQ2_WIDE_SLICE, false },
	{ LONG_ROWS, LONG_ROWS - 1u, DS41F_FITQ2_NARROW_SLICE, true },
	{ HALF_ROWS, HALF_ROWS, DS41F_FITQ2_WIDE_SLICE, true },
	{ HALF_ROWS, HALF_ROWS - 1u, DS41F_FITQ2_NARROW_SLICE, false },
	{ MOST_ROWS, MOST_ROWS, DS41F_FITQ2_FULL_SLICE, true },
	/* with the ones above every call that takes one run a tile */
	{ HALF_ROWS, HALF_ROWS - 1u, DS41F_FITQ2_FULL_SLICE, true },
	{ MOST_ROWS, MOST_ROWS - 1u, DS41F_FITQ2_NARROW_SLICE, true }
};
#define HOST_CASES ((uint32_t)(sizeof(cases) / sizeof(cases[0])))
#define LARGE_CASES ((uint32_t)(sizeof(large_cases) / sizeof(large_cases[0])))
#define CODE_CASES (CODES * STEP_ROWS)
#define SET_CHUNKS ((uint32_t)(sizeof(set_chunks) / sizeof(set_chunks[0])))
#define SET_COUNT ((uint32_t)(sizeof(chunk_sets) / sizeof(chunk_sets[0])))
/* Behind them: each code in calls with aligned sums, one for every form of the launches */
struct aligned_shape {
	uint32_t rows, live, inner;
	bool is_chunk;
};
static const struct aligned_shape aligned_shapes[] = {
	{ 1, 1, DS41F_FITQ2_FULL_SLICE, false },
	{ STEP_ROWS, STEP_ROWS, DS41F_FITQ2_WIDE_SLICE, false },
	{ 3, 3, DS41F_FITQ2_NARROW_SLICE, false },
	{ 40, 40, DS41F_FITQ2_FULL_SLICE, true },
	{ 140, 140, DS41F_FITQ2_WIDE_SLICE, true },
	{ HELD_ROWS, HELD_ROWS, DS41F_FITQ2_NARROW_SLICE, true },
	{ LONG_ROWS, LONG_ROWS, DS41F_FITQ2_FULL_SLICE, true },
	{ HALF_ROWS, HALF_ROWS, DS41F_FITQ2_FULL_SLICE, true },
	{ HALF_ROWS, HALF_ROWS, DS41F_FITQ2_WIDE_SLICE, true },
	/* a wide step's tiles of many pairs and of one */
	{ WIDE_STEP_ROWS, WIDE_STEP_ROWS, DS41F_FITQ2_WIDE_SLICE, true },
	{ FITQ2_MOE_FEW_ROWS + 1u, 1, DS41F_FITQ2_NARROW_SLICE, true },
	/* a whole down's where two rows of a job share a read */
	{ STEP_ROWS, STEP_ROWS, DS41F_FITQ2_FULL_SLICE, false },
};
#define ALIGNED_SHAPES \
	((uint32_t)(sizeof(aligned_shapes) / sizeof(aligned_shapes[0])))
#define ALIGNED_FIRST \
	(HOST_CASES + LARGE_CASES + CODE_CASES + SET_CHUNKS * SET_COUNT)
/* Last, the wide steps of every set of their codes */
#define FIRST_CODE(name, first) first,
static const uint32_t wide_step_codes[] = { FITQ2_WIDE_STEP_SETS(FIRST_CODE) };
struct wide_step_shape {
	uint32_t rows, live, inner, experts;
	bool is_shared, is_planted;
};
static const struct wide_step_shape wide_step_shapes[] = {
	{ FITQ2_MOE_FEW_ROWS + 1u, 3, DS41F_FITQ2_WIDE_SLICE, EXPERTS, false,
	  true },
	{ FITQ2_MOE_FEW_ROWS + 1u, FITQ2_MOE_FEW_ROWS + 1u,
	  DS41F_FITQ2_NARROW_SLICE, EXPERTS, true, false },
	{ 16, 12, DS41F_FITQ2_WIDE_SLICE, EXPERTS, false, false },
	{ WIDE_STEP_ROWS, 18, DS41F_FITQ2_NARROW_SLICE, EXPERTS, true, true },
	{ WIDE_STEP_ROWS, WIDE_STEP_ROWS, DS41F_FITQ2_WIDE_SLICE, EXPERTS,
	  false, false },
	{ 48, 48, DS41F_FITQ2_WIDE_SLICE, EXPERTS, true, false },
	{ FITQ2_WIDE_STEP_MOST_ROWS, FITQ2_WIDE_STEP_MOST_ROWS,
	  DS41F_FITQ2_NARROW_SLICE, ROUTES, false, true }
};
#define WIDE_STEP_CODES 3u /* of a set, neighbours */
#define WIDE_STEP_SHAPES \
	((uint32_t)(sizeof(wide_step_shapes) / sizeof(wide_step_shapes[0])))
#define WIDE_STEP_SETS \
	((uint32_t)(sizeof(wide_step_codes) / sizeof(wide_step_codes[0])))
#define WIDE_STEP_FIRST (ALIGNED_FIRST + ALIGNED_SHAPES * CODES)
/* Behind them steps of eight rows, two rows of a job a read, over slices and whole matrices, jobs of one row, of an odd
 * count and of all: in a layer of one code, from fq3p5 on, and in one of three neighbours, by their first */
struct own_step_shape {
	uint32_t live, inner, experts;
	bool is_shared;
};
static const struct own_step_shape own_step_shapes[] = {
	{ 7, DS41F_FITQ2_NARROW_SLICE, 9, true },
	{ 6, DS41F_FITQ2_WIDE_SLICE, 12, false },
	{ 3, DS41F_FITQ2_WIDE_SLICE, ROUTES, false },
	{ 8, DS41F_FITQ2_NARROW_SLICE, ROUTES, false },
	{ 5, DS41F_FITQ2_FULL_SLICE, ROUTES, true },
	{ 1, DS41F_FITQ2_WIDE_SLICE, 9, false },
	{ 8, DS41F_FITQ2_FULL_SLICE, 9, false }
};
#define OWN_STEP_SHAPES \
	((uint32_t)(sizeof(own_step_shapes) / sizeof(own_step_shapes[0])))
#define ONE_CODES (CODES - FITQ2_FQ3P5)
#define ONE_CODE_FIRST (WIDE_STEP_FIRST + WIDE_STEP_SHAPES * WIDE_STEP_SETS)
static const uint32_t own_step_sets[] = { FITQ2_FQ0P75, FITQ2_FQ1,
					  FITQ2_FQ1P25, FITQ2_FQ1P5,
					  FITQ2_FQ1P75, FITQ2_FQ3P5 };
#define OWN_STEP_SETS \
	((uint32_t)(sizeof(own_step_sets) / sizeof(own_step_sets[0])))
#define OWN_SET_FIRST (ONE_CODE_FIRST + OWN_STEP_SHAPES * ONE_CODES)
/* Behind them chunks of 64 rows in every slice, a layer of one code below fq2, whose experts have run_rows' rows: a
 * CMP's long run gives half of its warps up's product beside gate's up to 32 of them, and rows of their own above
 * (kernel_fitq2_chunk.cuh). Down holds 16 rows a run in such a chunk, 32 in one of more than 512 rows: up to half of
 * them its warps halve the cells of a whole matrix, and above it the rows. Behind them are those chunks, 64 of their
 * rows live. The rows go round the experts, so each row has six.
 * The last cases are a tensor split's slices in chunks of 512 rows, 64 of them live, of every code up to fq4, whose
 * experts have half_run_rows' rows: the slices' own kernels take a tile of up to 8 rows by one group, and down's of up
 * to 16 by two; of codes below fq2 one of up to 16, or 8, by both halves of the warps. Then those of 1,024 rows, of
 * codes below fq2, whose downs have such kernels too. */
#define RUNS_LAYER (UINT32_MAX - 1u) /* in place of a first expert */
#define RUNS_CHUNK_ROWS 64u
#define RUNS_LONG_ROWS (2u * FITQ2_CHUNK_NARROW_FEW_ROWS)
static const uint32_t run_rows[] = { 64, 33, 32, 1, 64, 31, 8, 9, 64, 64, 14 };
static const uint32_t half_run_rows[] = { 64, 16, 17, 8,  9, 1,
					  64, 64, 64, 64, 13 };
static const uint32_t run_slices[] = { DS41F_FITQ2_NARROW_SLICE,
				       DS41F_FITQ2_WIDE_SLICE,
				       DS41F_FITQ2_FULL_SLICE };
#define RUN_EXPERTS ((uint32_t)(sizeof(run_rows) / sizeof(run_rows[0])))
#define RUN_SLICES ((uint32_t)(sizeof(run_slices) / sizeof(run_slices[0])))
#define RUNS_FIRST (OWN_SET_FIRST + OWN_STEP_SHAPES * OWN_STEP_SETS)
#define LONG_RUNS_FIRST (RUNS_FIRST + RUN_SLICES * FITQ2_FQ2)
#define HALF_RUNS_FIRST (LONG_RUNS_FIRST + FITQ2_FQ2)
#define HALF_SLICES (RUN_SLICES - 1u) /* run_slices' first */
#define HALF_CODES (FITQ2_FQ4 + 1u)
#define TALL_HALF_RUNS_FIRST (HALF_RUNS_FIRST + HALF_SLICES * HALF_CODES)
#define ALL_CASES (TALL_HALF_RUNS_FIRST + HALF_SLICES * FITQ2_FQ2)
_Static_assert(sizeof(half_run_rows) == sizeof(run_rows),
	       "the same experts in every chunk of runs");

static struct moe_case case_at(uint32_t index)
{
	if (index >= HALF_RUNS_FIRST) {
		const bool is_tall = index >= TALL_HALF_RUNS_FIRST;
		index -= is_tall ? TALL_HALF_RUNS_FIRST : HALF_RUNS_FIRST;
		return (struct moe_case){
			.rows = is_tall ? FITQ2_TALL_SLICE_ROWS :
					  FITQ2_SLICE_ROWS,
			.live = RUNS_CHUNK_ROWS,
			.inner = run_slices[index % HALF_SLICES],
			.first_expert = RUNS_LAYER,
			.experts = RUN_EXPERTS,
			.is_chunk = true,
			.first_code = index / HALF_SLICES,
			.codes = 1u
		};
	}
	if (index >= RUNS_FIRST) {
		const bool is_long = index >= LONG_RUNS_FIRST;
		index = is_long ? (index - LONG_RUNS_FIRST) * RUN_SLICES :
				  index - RUNS_FIRST;
		return (struct moe_case){
			.rows = is_long ? RUNS_LONG_ROWS : RUNS_CHUNK_ROWS,
			.live = RUNS_CHUNK_ROWS,
			.inner = is_long ? DS41F_FITQ2_FULL_SLICE :
					   run_slices[index % RUN_SLICES],
			.first_expert = RUNS_LAYER,
			.experts = RUN_EXPERTS,
			.is_chunk = true,
			.first_code = index / RUN_SLICES,
			.codes = 1u
		};
	}
	if (index >= ONE_CODE_FIRST) {
		const bool is_set = index >= OWN_SET_FIRST;
		index -= is_set ? OWN_SET_FIRST : ONE_CODE_FIRST;
		const struct own_step_shape *const shape =
			&own_step_shapes[index % OWN_STEP_SHAPES];
		return (struct moe_case){
			.rows = STEP_ROWS,
			.live = shape->live,
			.inner = shape->inner,
			.experts = shape->experts,
			.is_shared = shape->is_shared,
			.is_planted = true,
			.first_code =
				is_set ?
					own_step_sets[index / OWN_STEP_SHAPES] :
					FITQ2_FQ3P5 + index / OWN_STEP_SHAPES,
			.codes = is_set ? STEP_CODES : 1u
		};
	}
	if (index >= WIDE_STEP_FIRST) {
		index -= WIDE_STEP_FIRST;
		const struct wide_step_shape *const shape =
			&wide_step_shapes[index % WIDE_STEP_SHAPES];
		return (struct moe_case){
			.rows = shape->rows,
			.live = shape->live,
			.inner = shape->inner,
			.experts = shape->experts,
			.is_chunk = true,
			.is_shared = shape->is_shared,
			.is_planted = shape->is_planted,
			.first_code = wide_step_codes[index / WIDE_STEP_SHAPES],
			.codes = WIDE_STEP_CODES
		};
	}
	if (index < HOST_CASES)
		return cases[index];
	index -= HOST_CASES;
	if (index < LARGE_CASES)
		return large_cases[index];
	index -= LARGE_CASES;
	if (index < CODE_CASES) {
		const uint32_t rows = 1u + index % STEP_ROWS;
		return (struct moe_case){ .rows = rows,
					  .live = rows,
					  .inner = DS41F_FITQ2_FULL_SLICE,
					  .experts = ROUTES,
					  .is_shared = (rows & 1u) == 0,
					  .is_planted = rows == STEP_ROWS - 1u,
					  .first_code = index / STEP_ROWS,
					  .codes = 1u };
	}
	index -= CODE_CASES;
	if (index >= SET_CHUNKS * SET_COUNT) {
		index -= SET_CHUNKS * SET_COUNT;
		const struct aligned_shape *const shape =
			&aligned_shapes[index % ALIGNED_SHAPES];
		return (struct moe_case){ .rows = shape->rows,
					  .live = shape->live,
					  .inner = shape->inner,
					  .first_expert = ALIGNED_LAYER,
					  .experts = ROUTES,
					  .is_chunk = shape->is_chunk,
					  .first_code = index / ALIGNED_SHAPES,
					  .codes = 1u };
	}
	const uint32_t codes = chunk_sets[index / SET_CHUNKS];
	const struct set_chunk *const size = &set_chunks[index % SET_CHUNKS];
	return (struct moe_case){ .rows = size->rows,
				  .live = size->live,
				  .inner = size->inner,
				  .experts = ROUTES,
				  .is_chunk = true,
				  .is_planted = size->is_planted,
				  .first_code = (uint32_t)__builtin_ctz(codes),
				  .codes =
					  (uint32_t)__builtin_popcount(codes) };
}

static bool has_scratch(const struct moe_case *test)
{
	return test->codes != 0;
}
static bool is_aligned(const struct moe_case *test)
{
	return test->first_expert == ALIGNED_LAYER;
}
static bool has_runs(const struct moe_case *test)
{
	return test->first_expert == RUNS_LAYER;
}
/* An aligned layer's expert whose gate and up are plain8's, all outputs along the row, for the sake of its down */
static bool is_level(const struct moe_case *test, uint32_t expert)
{
	return is_aligned(test) && expert % ALIGNED_KINDS != 0;
}
static uint32_t code_of(const struct moe_case *test, uint32_t expert,
			bool is_down)
{
	if (is_aligned(test))
		return is_level(test, expert) && !is_down ? FITQ2_CODES :
							    test->first_code;
	const uint32_t which = test->first_expert + expert,
		       codes = has_scratch(test) ? test->codes : CODES;
	return test->first_code +
	       (is_down ? which * DOWN_CODE_STEP + DOWN_CODE_FIRST : which) %
		       codes;
}
static float limit_of(const struct moe_case *test)
{
	return is_aligned(test) ? ALIGNED_LIMIT : ACTIVATION_LIMIT;
}
/* The codes of the case's gates and ups, or of its downs, as fitq2_moe.h's bits */
static uint32_t codes_of(const struct moe_case *test, bool is_down)
{
	uint32_t codes = 0;
	for (uint32_t expert = 0; expert < test->experts; expert++)
		codes |= 1u << code_of(test, expert, is_down);
	return codes;
}

/* A case's experts on the host and on the card: their matrices and their entries of the expert table */
struct layer {
	struct test_fitq2_matrix matrices[EXPERTS][MATRICES];
	struct linear_range stored[EXPERTS][MATRICES];
	uint64_t entries[EXPERTS][MATRICES];
	uint16_t input_signs[HIDDEN];
};
struct call_ranges {
	struct linear_range jobs, tiles, pairs, hidden, signs, workspace,
		output, scratch;
};

static void layer_free(struct layer *layer)
{
	for (uint32_t expert = 0; expert < EXPERTS; expert++)
		for (uint32_t matrix = 0; matrix < MATRICES; matrix++)
			test_fitq2_matrix_free(
				&layer->matrices[expert][matrix]);
}

/* An aligned layer's matrix after its codes: of the row, or a level gate's and up's. The first gate's weights and the
 * first aligned down's are the others' too. */
static void matrix_align(const struct moe_case *test, struct layer *layer,
			 uint32_t expert, uint32_t matrix, uint32_t output,
			 const int8_t *row_codes)
{
	static int8_t level[DS41F_FITQ2_FULL_SLICE];
	struct test_fitq2_matrix *const made = &layer->matrices[expert][matrix];
	const bool is_down = matrix == DOWN_MATRIX;
	const struct test_fitq2_matrix *const first =
		is_down ? &layer->matrices[1][DOWN_MATRIX] :
			  &layer->matrices[0][0];
	if (is_level(test, expert) && !is_down) {
		test_fitq2_matrix_level(made, row_codes);
		return;
	}
	if (is_down) {
		if (!is_level(test, expert))
			return;
		memset(level, ALIGNED_CODE, sizeof(level));
		for (uint32_t input = 0; input < made->inputs; input++)
			made->input_signs[input] = HALF_ONE;
	}
	if (made == first)
		test_fitq2_matrix_align(made, output,
					is_down ? level : row_codes);
	else
		test_fitq2_matrix_weights(made, first);
}

/* row: the call's first, whose codes an aligned layer follows */
static bool layer_make(struct test_linear_card *card,
		       const struct moe_case *test, uint64_t stream,
		       const uint16_t *row, float step_floor,
		       struct layer *layer)
{
	for (uint32_t input = 0; input < HIDDEN; input++)
		layer->input_signs[input] =
			(uint16_t)(HALF_ONE | (test_linear_hash(
						       stream ^ SIGN_STREAM,
						       input) & 1u ?
						       FITQ2_HALF_SIGN :
						       0u));
	static int8_t row_codes[HIDDEN];
	test_fitq2_row_codes(row, layer->input_signs, HIDDEN, step_floor,
			     row_codes);
	for (uint32_t expert = 0; expert < test->experts; expert++)
		for (uint32_t matrix = 0; matrix < MATRICES; matrix++) {
			const bool is_down = matrix == DOWN_MATRIX;
			const uint32_t code = code_of(test, expert, is_down);
			struct test_fitq2_matrix *const made =
				&layer->matrices[expert][matrix];
			if (!test_fitq2_matrix_make(
				    made, is_down ? test->inner : HIDDEN,
				    is_down ? HIDDEN : test->inner, code,
				    stream + (uint64_t)expert * MATRICES +
					    matrix,
				    is_down ? NULL : layer->input_signs))
				return test_linear_expect(false,
							  "the host has room");
			if (is_aligned(test))
				matrix_align(test, layer, expert, matrix,
					     (uint32_t)stream % FITQ2_TILE,
					     row_codes);
			const uint64_t bytes = test_fitq2_card_bytes(made);
			const struct linear_range range =
				test_linear_card_weights(card,
							 bytes + TAIL_BYTES);
			unsigned char *const image =
				test_linear_card_writable(card, range);
			if (image == NULL)
				return false;
			test_fitq2_matrix_to_card(made, image);
			for (uint64_t at = bytes; at < bytes + TAIL_BYTES; at++)
				image[at] = (unsigned char)test_linear_hash(
					stream ^ TAIL_SALT, at);
			layer->stored[expert][matrix] = range;
			layer->entries[expert][matrix] =
				EXPERT_SCALE_CODED_ENTRY(range.byte_offset,
							 code);
		}
	return true;
}

enum row_kind {
	ROW_PLAIN,
	ROW_OF_ZERO_BLOCKS,
	ROW_OF_ZEROS,
	ROW_UNDER_FLOOR,
	ROW_OF_FALLING_BLOCKS
};
/* The rows: plain values; blocks of zeros; zeros; blocks under the floor; blocks of falling size */
static void rows_fill(uint16_t *hidden, uint32_t rows, uint64_t stream)
{
	for (uint32_t row = 0; row < rows; row++) {
		uint16_t *const values = hidden + (size_t)row * HIDDEN;
		test_linear_values(values, HIDDEN, stream * DRAWS_A_ROW + row,
				   TEST_LINEAR_VALUES_PLAIN);
		const uint32_t kind = row % ROW_KINDS;
		for (uint32_t at = 0; at < HIDDEN; at++) {
			const uint32_t block = at / FITQ2_BLOCK;
			const float value = fitq2_float_of((uint32_t)values[at]
							   << BFLOAT16_SHIFT);
			const float scaled =
				kind == ROW_OF_ZERO_BLOCKS ?
					(block % ROW_KINDS == 0 ? 0.0f :
								  value) :
				kind == ROW_OF_ZEROS ?
					0.0f :
				kind == ROW_UNDER_FLOOR ?
					((block & 1u) == 0 ?
						 value / FLOOR_ROW_DIVISOR :
						 value) :
				kind == ROW_OF_FALLING_BLOCKS ?
					value / (float)(1u
							<< block % LEAST_BLOCK_SHIFT) :
					value;
			values[at] = (uint16_t)(fitq2_bits_of(scaled) >>
						BFLOAT16_SHIFT);
		}
	}
}

static void aligned_row_fill(uint16_t *values)
{
	memset(values, 0, HIDDEN * sizeof(*values));
	for (uint32_t block = 0; block < HIDDEN / FITQ2_BLOCK; block++)
		values[block * FITQ2_BLOCK +
		       block * ALIGNED_PLACE_STEP % FITQ2_BLOCK] =
			(uint16_t)(fitq2_bits_of(ALIGNED_VALUE) >>
				   BFLOAT16_SHIFT);
}

/* The experts of a RUNS_LAYER's rows */
static void run_picks_fill(const struct moe_case *test,
			   uint32_t picks[][ROUTES])
{
	const uint32_t *const rows =
		test->rows >= FITQ2_SLICE_ROWS &&
				test->inner != DS41F_FITQ2_FULL_SLICE ?
			half_run_rows :
			run_rows;
	uint32_t place = 0;
	for (uint32_t expert = 0; expert < RUN_EXPERTS; expert++)
		for (uint32_t at = 0; at < rows[expert]; at++, place++) {
			const uint32_t row = place % RUNS_CHUNK_ROWS;
			picks[row][(place / RUNS_CHUNK_ROWS + row) % ROUTES] =
				expert;
		}
}

/* The pairs of the live rows by expert, then row: six distinct experts a row, in no order of its slots */
static uint32_t pairs_fill(struct test_fitq2_pair *pairs,
			   const struct moe_case *test, uint64_t stream)
{
	static uint32_t picks[MOST_ROWS][ROUTES];
	if (has_runs(test))
		run_picks_fill(test, picks);
	for (uint32_t row = 0; row < test->live && !has_runs(test); row++) {
		uint32_t count = 0;
		for (uint64_t draw = 0; count < ROUTES; draw++) {
			const uint32_t expert =
				(uint32_t)(test_linear_hash(
						   stream,
						   (uint64_t)row * DRAWS_A_ROW +
							   draw) %
					   test->experts);
			bool is_taken = false;
			for (uint32_t slot = 0; slot < count; slot++)
				is_taken = is_taken ||
					   picks[row][slot] == expert;
			if (!is_taken)
				picks[row][count++] = expert;
		}
	}
	uint32_t count = 0;
	for (uint32_t expert = 0; expert < test->experts; expert++)
		for (uint32_t row = 0; row < test->live; row++)
			for (uint32_t slot = 0; slot < ROUTES; slot++)
				if (picks[row][slot] == expert)
					pairs[count++] = (struct test_fitq2_pair){
						.expert = expert,
						.row = row,
						.slot = slot,
						.route_weight =
							WEIGHT_LEAST +
							(float)(test_linear_hash(
									stream ^
										WEIGHT_SALT,
									row * ROUTES +
										slot) %
								WEIGHT_STEPS) /
								WEIGHT_DIVISOR
					};
	return count;
}

/* The most pairs of a step's job. One in a step of eight rows with three codes over every expert: a job a pair, 48
 * jobs, as many as eight rows of the engine can have; the layer here has fewer experts than that */
static uint32_t job_pairs_of(const struct moe_case *test)
{
	return test->rows == FITQ2_MOE_FEW_ROWS && test->experts == EXPERTS &&
			       test->codes == STEP_CODES ?
		       1u :
		       LINEAR_MAXIMUM_ROWS;
}

/* The router's tables of the pairs: a step's jobs, at most 8 pairs each; a chunk's sorted pairs and tiles */
static bool tables_put(struct test_linear_card *card,
		       const struct moe_case *test, const struct layer *layer,
		       const struct test_fitq2_pair *pairs, uint32_t count,
		       const struct call_ranges *ranges)
{
	static struct expert_job_record jobs[MOST_PLACES];
	static struct wide_expert_tile tiles[ROUTER_WIDE_TILES(MOST_ROWS)];
	static struct wide_pair sorted[MOST_PLACES];
	memset(jobs, 0, sizeof(jobs));
	memset(tiles, 0, sizeof(tiles));
	memset(sorted, 0, sizeof(sorted));
	uint32_t job = UINT32_MAX, tile = UINT32_MAX;
	for (uint32_t place = 0; place < count; place++) {
		const struct test_fitq2_pair *const pair = &pairs[place];
		const uint64_t *const entries = layer->entries[pair->expert];
		const uint32_t pair_index = pair->row * ROUTES + pair->slot;
		const bool is_next = place == 0 ||
				     pair->expert != pairs[place - 1u].expert;
		if (is_next || jobs[job].row_count == job_pairs_of(test)) {
			job++;
			jobs[job].gate_offset = entries[0];
			jobs[job].up_offset = entries[1];
			jobs[job].down_offset = entries[DOWN_MATRIX];
			jobs[job].expert = pair->expert;
		}
		jobs[job].pair_index[jobs[job].row_count] = pair_index;
		jobs[job].route_weight[jobs[job].row_count++] =
			pair->route_weight;
		if (is_next || tiles[tile].pair_count == WIDE_TILE_PAIRS)
			tiles[++tile] = (struct wide_expert_tile){
				entries[0], entries[1], entries[DOWN_MATRIX],
				place, 0
			};
		tiles[tile].pair_count++;
		sorted[place] =
			(struct wide_pair){ pair_index, pair->route_weight };
	}
	return test->is_chunk ?
		       test_linear_card_put(card, ranges->tiles, 0, tiles,
					    ranges->tiles.byte_count) &&
			       test_linear_card_put(card, ranges->pairs, 0,
						    sorted,
						    ranges->pairs.byte_count) :
		       test_linear_card_put(card, ranges->jobs, 0, jobs,
					    ranges->jobs.byte_count);
}

/* What the launches wrote against the reference, part by part */
static bool parts_agree(struct test_linear_card *card,
			const struct moe_case *test, uint32_t places,
			const struct test_fitq2_result *expected,
			struct linear_range workspace)
{
	const struct fitq2_moe_sizes sizes = { test->rows, ROUTES, HIDDEN,
					       test->inner };
	const uint64_t row_blocks = (uint64_t)test->rows * HIDDEN / FITQ2_BLOCK,
		       place_blocks =
			       (uint64_t)places * test->inner / FITQ2_BLOCK;
	const struct {
		uint32_t part;
		const void *bytes;
		uint64_t byte_count;
		const char *what;
	} parts[] = {
		{ FITQ2_PART_ROW_STEPS, expected->row_steps,
		  row_blocks * sizeof(float), "the rows' steps" },
		{ FITQ2_PART_ROW_CODES, expected->row_codes,
		  (uint64_t)test->rows * HIDDEN, "the rows' codes" },
		{ FITQ2_PART_ROW_SUMS, expected->row_code_sums,
		  row_blocks * sizeof(int32_t), "the rows' sums of codes" },
		{ FITQ2_PART_PLACE_STEPS, expected->place_steps,
		  place_blocks * sizeof(float),
		  "gate, up and the activation: the places' steps" },
		{ FITQ2_PART_PLACE_CODES, expected->place_codes,
		  (uint64_t)places * test->inner, "the places' codes" },
		{ FITQ2_PART_PLACE_SUMS, expected->place_code_sums,
		  place_blocks * sizeof(int32_t), "the places' sums of codes" },
		{ FITQ2_PART_DOWN_OUTPUTS, expected->down_outputs,
		  (uint64_t)places * HIDDEN * sizeof(float), "down's products" }
	};
	for (uint32_t part = 0; part < sizeof(parts) / sizeof(parts[0]); part++)
		if (!test_linear_card_expect_bytes(
			    card, workspace,
			    fitq2_moe_part_offset(parts[part].part, &sizes),
			    parts[part].bytes, parts[part].byte_count,
			    parts[part].what))
			return false;
	return true;
}

/* The rows a call must leave: FP32 sums, or the shared rows with them added */
static void *rows_expected(const struct moe_case *test,
			   const struct test_fitq2_result *result,
			   const uint16_t *shared)
{
	const size_t values = (size_t)test->rows * HIDDEN;
	if (values == 0)
		return NULL;
	if (!test->is_shared) {
		float *const rows = malloc(values * sizeof(float));
		if (rows != NULL)
			memcpy(rows, result->row_sums, values * sizeof(float));
		return rows;
	}
	uint16_t *const rows = malloc(values * sizeof(uint16_t));
	for (size_t at = 0; at < values && rows != NULL; at++) {
		const float sum =
			result->row_sums[at] +
			fitq2_float_of((uint32_t)shared[at] << BFLOAT16_SHIFT);
		rows[at] = test_linear_bfloat16_nearest((double)sum);
	}
	return rows;
}

/* The rows' values, of size bytes each, that differ */
static size_t values_changed(const void *one, const void *other, size_t values,
			     size_t size)
{
	size_t changed = 0;
	for (size_t at = 0; at < values; at++)
		changed += memcmp((const unsigned char *)one + at * size,
				  (const unsigned char *)other + at * size,
				  size) != 0;
	return changed;
}

/* The plant of a matrix by its effect: its last tile, its last two, four and so on, until the rows the reference
 * leaves over the case's own shared rows have LEAST_CHANGED other values than expected. The matrix stays planted, in
 * *tiles_out tiles; the rows are the caller's to free. NULL: none does, or no room */
static unsigned char *plant_find(const struct moe_case *test,
				 const struct test_fitq2_call *call,
				 struct test_fitq2_matrix *made,
				 const uint16_t *shared, const void *expected,
				 uint32_t *tiles_out, size_t *changed_out)
{
	const size_t values = (size_t)test->rows * HIDDEN,
		     size = test->is_shared ? sizeof(uint16_t) : sizeof(float);
	*changed_out = 0;
	for (uint32_t tiles = 1; tiles <= PLANTED_TILES; tiles += tiles) {
		struct test_fitq2_result result = { 0 };
		test_fitq2_matrix_plant(made, tiles);
		unsigned char *const rows =
			test_fitq2_moe_run(call, &result) ?
				rows_expected(test, &result, shared) :
				NULL;
		test_fitq2_result_free(&result);
		*changed_out = rows == NULL ? 0u :
					      values_changed(rows, expected,
							     values, size);
		*tiles_out = tiles;
		if (*changed_out >= LEAST_CHANGED)
			return rows;
		free(rows);
		test_fitq2_matrix_plant(made, tiles);
	}
	return NULL;
}

/* Bits of a matrix changed on the card and in the reference (plant_find): the same rows in every value, others than
 * without them */
static bool
planted_change_shows(struct test_linear_card *card, const struct moe_case *test,
		     struct layer *layer, const struct test_fitq2_call *call,
		     const struct test_fitq2_pair *pair, uint32_t matrix,
		     const struct kernel_launch *launches,
		     uint32_t launch_count, struct linear_range output,
		     const uint16_t *shared, const void *expected)
{
	struct test_fitq2_matrix *const made =
		&layer->matrices[pair->expert][matrix];
	const struct linear_range stored = layer->stored[pair->expert][matrix];
	const uint64_t bytes = test_fitq2_card_bytes(made);
	unsigned char *const image = test_linear_card_writable(card, stored);
	if (image == NULL)
		return false;
	uint32_t tiles = 0;
	size_t changed = 0;
	unsigned char *const rows = plant_find(test, call, made, shared,
					       expected, &tiles, &changed);
	if (rows == NULL)
		return test_linear_expect(
			false,
			"no plant changes enough of the reference's row values");
	test_fitq2_matrix_to_card(made, image);
	/* the rows' range as it was before the call: it has the shared rows */
	const bool passed =
		test_linear_card_upload(card, stored, 0, bytes) &&
		test_linear_card_upload(card, output, 0, output.byte_count) &&
		test_linear_card_run(card, launches, launch_count) &&
		test_linear_card_fetch(card) &&
		test_linear_card_expect_bytes(card, output, 0, rows,
					      output.byte_count,
					      "the rows of the planted bits");
	if (passed)
		(void)printf(
			"planted in %u tiles of a %s, code %u: %zu row values change, "
			"the card has the reference's in all %zu\n",
			tiles, matrix == DOWN_MATRIX ? "down" : "gate",
			made->code, changed, (size_t)test->rows * HIDDEN);
	free(rows);
	test_fitq2_matrix_plant(made, tiles);
	test_fitq2_matrix_to_card(made, image);
	return test_linear_card_upload(card, stored, 0, bytes) && passed;
}

static bool workspace_stale(struct test_linear_card *card,
			    struct linear_range workspace)
{
	unsigned char *const bytes =
		workspace.byte_count == 0 ? NULL : malloc(workspace.byte_count);
	if (bytes != NULL)
		memset(bytes, STALE_BYTE, workspace.byte_count);
	const bool passed = bytes != NULL &&
			    test_linear_card_put(card, workspace, 0, bytes,
						 workspace.byte_count);
	free(bytes);
	return passed;
}

static bool case_ranges(struct test_linear_card *card,
			const struct moe_case *test, struct call_ranges *ranges)
{
	const uint64_t places = (uint64_t)test->rows * ROUTES,
		       values = (uint64_t)test->rows * HIDDEN;
	*ranges = (struct call_ranges){ 0 };
	if (test->is_chunk) {
		ranges->tiles = test_linear_card_work(
			card, ROUTER_WIDE_TILES(test->rows) *
				      sizeof(struct wide_expert_tile));
		ranges->pairs = test_linear_card_work(
			card, places * sizeof(struct wide_pair));
	} else {
		ranges->jobs = test_linear_card_work(
			card, places * sizeof(struct expert_job_record));
	}
	ranges->hidden = test_linear_card_work(card, values * sizeof(uint16_t));
	ranges->signs = test_linear_card_work(card, HIDDEN * sizeof(uint16_t));
	ranges->workspace = test_linear_card_work(
		card, fitq2_moe_workspace_byte_count(&geometry, test->rows,
						     test->inner));
	ranges->output = test_linear_card_work(
		card,
		values * (test->is_shared ? sizeof(uint16_t) : sizeof(float)));
	if (has_scratch(test))
		ranges->scratch = test_linear_card_work(
			card, (uint64_t)FITQ2_MOE_SCRATCH_PLACES * HIDDEN *
				      sizeof(int64_t));
	return test_linear_card_has_room(card) &&
	       workspace_stale(card, ranges->workspace);
}

/* An aligned call's largest sum of a code against its bound (fitq2_math.h): at least `least`, and past 32 bits where
 * the engine holds it in 64 and the bound is past them */
static bool sum_is_large(const char *what, uint32_t code, int64_t largest,
			 uint64_t bound, uint64_t least, bool is_wide)
{
	const bool must_pass = is_wide && bound > INT32_MAX;
	(void)printf("aligned %s of code %u: a sum of %" PRId64
		     ", %.2f of its bound, held in %s, %s 2^31%s\n",
		     what, code, largest, (double)largest / (double)bound,
		     is_wide ? "int64" : "32 bits",
		     largest > INT32_MAX ? "past" : "below",
		     is_wide && !must_pass ? " (few inputs)" : "");
	return test_linear_expect(largest >= (int64_t)least,
				  "an aligned sum comes near its bound") &&
	       test_linear_expect(must_pass ? largest > INT32_MAX :
					      is_wide || largest <= INT32_MAX,
				  "an aligned sum needs the bits it has");
}
static bool sums_are_large(const struct moe_case *test,
			   const struct test_fitq2_result *result)
{
	const uint32_t code = test->first_code,
		       centre_x2 = code == FITQ2_CODES ?
					   PLAIN8_CENTRE_X2 :
					   (uint32_t)fitq2_code_shape(code)
						   ->centre_x2;
	const uint64_t normed_most = FITQ2_NORMED_SUM_MOST(centre_x2),
		       down_most = FITQ2_ROW_SUM_MOST(centre_x2, test->inner);
	return sum_is_large("gate or up", code,
			    result->largest_gate_up_sums[code], normed_most,
			    normed_most / ALIGNED_BOUND_PART,
			    fitq2_normed_sum_is_wide(centre_x2)) &&
	       sum_is_large("down", code, result->largest_down_sums[code],
			    down_most, down_most,
			    fitq2_row_sum_is_wide(centre_x2,
						  FITQ2_DOWN_INPUTS));
}

/* A call by its other launches, everything on the card as before: a chunk's fast ones in long runs, the plain ones, and
 * where a wide step's took it a chunk's own; an eight-row step's with its groups' kernels alone */
static bool other_forms_agree(struct test_linear_card *card,
			      const struct moe_case *test,
			      const struct fitq2_moe_description *description,
			      uint32_t places,
			      const struct test_fitq2_result *result,
			      struct linear_range output, const void *expected)
{
	struct fitq2_moe_geometry tall = geometry;
	struct fitq2_moe_description plain = *description, chunk = *description,
				     groups = *description;
	tall.tall_rows = 1u;
	plain.is_plain = true;
	chunk.has_wide_step = false;
	groups.has_own_steps = false;
	groups.has_job_tiles = false;
	const bool is_chunk = test->is_chunk;
	const struct {
		const struct fitq2_moe_description *description;
		const struct fitq2_moe_geometry *geometry;
		const char *what;
		bool runs;
	} forms[] = { { &chunk, &tall, "the rows by the long runs", is_chunk },
		      { &plain, &geometry, "the rows by the plain launches",
			is_chunk },
		      { &chunk, &geometry,
			"the rows by the chunk's own launches",
			is_chunk && description->has_wide_step &&
				test->rows <= FITQ2_WIDE_STEP_MOST_ROWS },
		      { &groups, &geometry, "the rows by the groups' launches",
			!is_chunk && test->rows == FITQ2_ROWS_MOST } };
	bool passed = true;
	for (size_t form = 0; form < sizeof(forms) / sizeof(forms[0]); form++) {
		struct kernel_launch launches[FITQ2_MOE_LAUNCHES];
		uint32_t count = 0;
		if (!forms[form].runs)
			continue;
		passed =
			passed && test_linear_card_load(card) &&
			test_linear_expect_status(
				fitq2_moe_prepare(forms[form].description,
						  forms[form].geometry,
						  card->arena_byte_count,
						  &backend_cuda_value,
						  card->card, launches, &count),
				STATUS_OK, forms[form].what) &&
			test_linear_card_run(card, launches, count) &&
			test_linear_card_fetch(card) &&
			((has_scratch(test) && !is_chunk) ||
			 parts_agree(card, test, places, result,
				     description->workspace)) &&
			test_linear_card_expect_bytes(card, output, 0, expected,
						      output.byte_count,
						      forms[form].what);
	}
	return passed;
}

static bool scratch_is_zero(struct test_linear_card *card,
			    struct linear_range scratch)
{
	void *const zeros = calloc(1, scratch.byte_count);
	const bool passed = zeros != NULL && test_linear_card_fetch(card) &&
			    test_linear_card_expect_bytes(
				    card, scratch, 0, zeros, scratch.byte_count,
				    "the scratch, zero again");
	free(zeros);
	return passed;
}

/* What a case's call reads, on the host */
struct inputs {
	struct layer layer;
	struct test_fitq2_pair pairs[MOST_PLACES];
	uint16_t hidden[MOST_ROWS * HIDDEN];
	uint32_t count; /* of the pairs */
	float step_floor;
};
static struct inputs inputs;

/* The case's inputs made, its ranges set aside, and all that a call reads but the shared rows put into them */
static bool inputs_make(struct test_linear_card *card,
			const struct moe_case *test, uint64_t stream,
			struct call_ranges *ranges)
{
	static float weights[HIDDEN];
	for (uint32_t at = 0; at < HIDDEN; at++)
		weights[at] = NORM_WEIGHT;
	inputs.layer = (struct layer){ 0 };
	inputs.step_floor = fitq2_moe_step_floor(weights, HIDDEN);
	rows_fill(inputs.hidden, test->rows, stream ^ HIDDEN_SALT);
	if (is_aligned(test))
		aligned_row_fill(inputs.hidden);
	inputs.count = pairs_fill(inputs.pairs, test, stream);
	test_linear_card_clear(card);
	return layer_make(card, test, stream, inputs.hidden, inputs.step_floor,
			  &inputs.layer) &&
	       case_ranges(card, test, ranges) &&
	       tables_put(card, test, &inputs.layer, inputs.pairs, inputs.count,
			  ranges) &&
	       test_linear_card_put(card, ranges->hidden, 0, inputs.hidden,
				    (uint64_t)test->rows * HIDDEN *
					    sizeof(uint16_t)) &&
	       test_linear_card_put(card, ranges->signs, 0,
				    inputs.layer.input_signs,
				    sizeof(inputs.layer.input_signs));
}

static struct fitq2_moe_description
description_of(const struct test_linear_card *card, const struct moe_case *test,
	       const struct call_ranges *ranges)
{
	const struct linear_range none = { 0, 0 };
	return (struct fitq2_moe_description){
		.jobs = test->is_chunk ? none : ranges->jobs,
		.tiles = test->is_chunk ? ranges->tiles : none,
		.pairs = test->is_chunk ? ranges->pairs : none,
		.hidden = ranges->hidden,
		.input_signs = ranges->signs,
		.workspace = ranges->workspace,
		.output = test->is_shared ? none : ranges->output,
		.shared = test->is_shared ? ranges->output : none,
		.row_count = test->rows,
		.intermediate = test->inner,
		.scratch = ranges->scratch,
		.has_wide_step = test->is_chunk && has_scratch(test),
		.has_own_steps = !test->is_chunk,
		.slice_kernels = true,
		.has_job_tiles = !test->is_chunk,
		.arithmetic_class = card->arithmetic_class,
		.gate_up_codes = codes_of(test, false),
		.down_codes = codes_of(test, true),
		.activation_limit = limit_of(test),
		.step_floor = inputs.step_floor
	};
}

/* The first pair, or the last one, of a row that is not of zeros: a matrix that such rows alone feed shows no plant */
static const struct test_fitq2_pair *fed_pair(bool is_last)
{
	for (uint32_t at = 0; at < inputs.count; at++) {
		const struct test_fitq2_pair *const pair =
			&inputs.pairs[is_last ? inputs.count - 1u - at : at];
		if (pair->row % ROW_KINDS != ROW_OF_ZEROS)
			return pair;
	}
	return &inputs.pairs[0];
}

static void case_run(struct test_linear_card *card, const struct moe_case *test,
		     uint64_t stream)
{
	test_linear_context("%s%s of %u rows (%u live), slice %u%s",
			    has_scratch(test) ? "with the scratch, " : "",
			    test->is_chunk ? "a chunk" : "a step", test->rows,
			    test->live, test->inner,
			    test->is_shared ? ", shared rows" : "");
	static uint16_t shared[HOST_ROWS * HIDDEN];
	struct call_ranges ranges;
	struct test_fitq2_result result = { 0 };
	void *expected = NULL;
	const size_t values = (size_t)test->rows * HIDDEN;
	bool passed = inputs_make(card, test, stream, &ranges);
	const struct test_fitq2_call call = {
		.experts = (const struct test_fitq2_matrix(*)[MATRICES])
				   inputs.layer.matrices,
		.pairs = inputs.pairs,
		.hidden = inputs.hidden,
		.pair_count = inputs.count,
		.rows = test->rows,
		.hidden_size = HIDDEN,
		.inner = test->inner,
		.activation_limit = limit_of(test),
		.step_floor = inputs.step_floor
	};
	passed = passed &&
		 test_linear_expect(test_fitq2_moe_run(&call, &result),
				    "the reference has room") &&
		 (!is_aligned(test) || sums_are_large(test, &result));
	/* shared rows as large as the sums, so that a sum's change is not lost in their rounding: the sums backwards */
	for (size_t at = 0; passed && at < values; at++)
		shared[at] = test_linear_bfloat16_nearest(
			(double)result.row_sums[values - 1u - at]);
	if (passed)
		expected = rows_expected(test, &result, shared);
	passed = passed && expected != NULL &&
		 (!test->is_shared ||
		  test_linear_card_put(card, ranges.output, 0, shared,
				       values * sizeof(uint16_t)));
	const struct fitq2_moe_description description =
		description_of(card, test, &ranges);
	struct kernel_launch launches[FITQ2_MOE_LAUNCHES];
	uint32_t launch_count = 0;
	passed = passed && test_linear_card_load(card) &&
		 test_linear_expect_status(
			 fitq2_moe_prepare(&description, &geometry,
					   card->arena_byte_count,
					   &backend_cuda_value, card->card,
					   launches, &launch_count),
			 STATUS_OK, "the call prepares") &&
		 test_linear_card_run(card, launches, launch_count) &&
		 test_linear_card_fetch(card) &&
		 ((has_scratch(test) && !test->is_chunk) ||
		  parts_agree(card, test, inputs.count, &result,
			      ranges.workspace)) &&
		 test_linear_card_expect_bytes(card, ranges.output, 0, expected,
					       ranges.output.byte_count,
					       "the rows") &&
		 test_linear_card_expect_untouched(card, ranges.hidden,
						   "the hidden rows") &&
		 test_linear_card_expect_weights_untouched(card) &&
		 (!has_scratch(test) || scratch_is_zero(card, ranges.scratch));
	if (passed)
		passed = other_forms_agree(card, test, &description,
					   inputs.count, &result, ranges.output,
					   expected);
	if (passed && test->is_planted)
		passed = planted_change_shows(card, test, &inputs.layer, &call,
					      fed_pair(false), 0, launches,
					      launch_count, ranges.output,
					      shared, expected) &&
			 planted_change_shows(card, test, &inputs.layer, &call,
					      fed_pair(true), DOWN_MATRIX,
					      launches, launch_count,
					      ranges.output, shared, expected);
	/* and after the planted ones; the other forms' runs start from a fresh arena, so they say nothing of it */
	passed = passed &&
		 (!has_scratch(test) || scratch_is_zero(card, ranges.scratch));
	if (passed && test->is_planted)
		(void)printf("planted gate and down faults detected\n");
	if (passed)
		(void)printf(
			"%s of %u rows, slice %u: %u pairs, %u launches, the same bits\n",
			test->is_chunk ? "chunk" : "step", test->rows,
			test->inner, inputs.count, launch_count);
	free(expected);
	test_fitq2_result_free(&result);
	layer_free(&inputs.layer);
}

/* A call from its ranges as the image has them, back in received */
static bool form_run(struct test_linear_card *card,
		     const struct fitq2_moe_description *description,
		     const struct fitq2_moe_geometry *form, const char *what)
{
	struct kernel_launch launches[FITQ2_MOE_LAUNCHES];
	uint32_t count = 0;
	return test_linear_card_load(card) &&
	       test_linear_expect_status(
		       fitq2_moe_prepare(description, form,
					 card->arena_byte_count,
					 &backend_cuda_value, card->card,
					 launches, &count),
		       STATUS_OK, what) &&
	       test_linear_card_run(card, launches, count) &&
	       test_linear_card_fetch(card);
}

/* The parts of a workspace that a call left, as the reference's result */
static struct test_fitq2_result parts_of(const struct moe_case *test,
					 unsigned char *workspace)
{
	const struct fitq2_moe_sizes sizes = { test->rows, ROUTES, HIDDEN,
					       test->inner };
	void *parts[FITQ2_PARTS];
	for (uint32_t part = 0; part < FITQ2_PARTS; part++)
		parts[part] = workspace + fitq2_moe_part_offset(part, &sizes);
	return (struct test_fitq2_result){
		.row_codes = parts[FITQ2_PART_ROW_CODES],
		.place_codes = parts[FITQ2_PART_PLACE_CODES],
		.row_steps = parts[FITQ2_PART_ROW_STEPS],
		.place_steps = parts[FITQ2_PART_PLACE_STEPS],
		.row_code_sums = parts[FITQ2_PART_ROW_SUMS],
		.place_code_sums = parts[FITQ2_PART_PLACE_SUMS],
		.down_outputs = parts[FITQ2_PART_DOWN_OUTPUTS]
	};
}

/* A large case's row that the reference computes too: the first, the last live one or one between */
static uint32_t tied_row(const struct moe_case *test, uint32_t tied)
{
	return tied * (test->live - 1u) / (TIED_ROWS - 1u);
}
/* The plain launches' rows there against the reference's: a row's sum is of its own pairs alone */
static bool tied_rows_agree(const struct moe_case *test, const float *rows)
{
	static struct test_fitq2_pair pairs[TIED_ROWS * ROUTES];
	static uint16_t hidden[TIED_ROWS * HIDDEN];
	uint32_t count = 0;
	for (uint32_t pair = 0; pair < inputs.count; pair++)
		for (uint32_t tied = 0; tied < TIED_ROWS; tied++)
			if (inputs.pairs[pair].row == tied_row(test, tied)) {
				pairs[count] = inputs.pairs[pair];
				pairs[count++].row = tied;
			}
	for (uint32_t tied = 0; tied < TIED_ROWS; tied++)
		memcpy(hidden + (size_t)tied * HIDDEN,
		       inputs.hidden + (size_t)tied_row(test, tied) * HIDDEN,
		       HIDDEN * sizeof(uint16_t));
	const struct test_fitq2_call call = {
		.experts = (const struct test_fitq2_matrix(*)[MATRICES])
				   inputs.layer.matrices,
		.pairs = pairs,
		.hidden = hidden,
		.pair_count = count,
		.rows = TIED_ROWS,
		.hidden_size = HIDDEN,
		.inner = test->inner,
		.activation_limit = limit_of(test),
		.step_floor = inputs.step_floor
	};
	struct test_fitq2_result result = { 0 };
	bool passed =
		test_linear_expect(count == TIED_ROWS * ROUTES &&
					   test_fitq2_moe_run(&call, &result),
				   "the reference has room");
	for (uint32_t tied = 0; tied < TIED_ROWS && passed; tied++)
		passed = test_linear_expect(
			values_changed(result.row_sums + (size_t)tied * HIDDEN,
				       rows + (size_t)tied_row(test, tied) *
						       HIDDEN,
				       HIDDEN, sizeof(float)) == 0,
			"the plain launches' row is the reference's");
	passed = passed && (!is_aligned(test) || sums_are_large(test, &result));
	test_fitq2_result_free(&result);
	return passed;
}

/* Tiles of a pair's matrix changed on the card alone, as many as it takes: the rows are others than without them */
static bool large_plant_shows(struct test_linear_card *card,
			      const struct fitq2_moe_description *description,
			      uint32_t pair, uint32_t matrix, const float *rows)
{
	const uint32_t expert = inputs.pairs[pair].expert;
	struct test_fitq2_matrix *const made =
		&inputs.layer.matrices[expert][matrix];
	unsigned char *const image = test_linear_card_writable(
		card, inputs.layer.stored[expert][matrix]);
	const size_t values = description->output.byte_count / sizeof(float);
	float *const changed_rows = malloc(description->output.byte_count);
	if (image == NULL || changed_rows == NULL) {
		free(changed_rows);
		return test_linear_expect(false, "the host has room");
	}
	bool passed = true;
	size_t changed = 0;
	for (uint32_t tiles = 1;
	     passed && changed < LEAST_CHANGED && tiles <= PLANTED_TILES;
	     tiles += tiles) {
		test_fitq2_matrix_plant(made, tiles);
		test_fitq2_matrix_to_card(made, image);
		passed = form_run(card, description, &geometry,
				  "the call with a changed matrix prepares") &&
			 test_linear_card_get(card, description->output, 0,
					      changed_rows,
					      description->output.byte_count);
		changed = passed ? values_changed(changed_rows, rows, values,
						  sizeof(float)) :
				   0u;
		if (passed && changed >= LEAST_CHANGED)
			(void)printf(
				"bits planted in %u tiles of a %s of code %u: %zu of %zu row values change\n",
				tiles, matrix == DOWN_MATRIX ? "down" : "gate",
				made->code, changed, values);
		test_fitq2_matrix_plant(made, tiles);
	}
	passed = passed && test_linear_expect(changed >= LEAST_CHANGED,
					      "a changed matrix shows");
	test_fitq2_matrix_to_card(made, image);
	free(changed_rows);
	return passed;
}

/* The fast launches in every form of their runs against the plain ones */
static void large_case_run(struct test_linear_card *card,
			   const struct moe_case *test, uint64_t stream)
{
	test_linear_context("a chunk of %u rows (%u live), slice %u, against "
			    "the plain launches",
			    test->rows, test->live, test->inner);
	struct call_ranges ranges;
	bool passed = inputs_make(card, test, stream, &ranges);
	const struct fitq2_moe_description fast =
		description_of(card, test, &ranges);
	struct fitq2_moe_description plain = fast;
	plain.is_plain = true;
	struct fitq2_moe_geometry tall = geometry, stock = geometry;
	tall.tall_rows = 1u;
	stock.tall_rows = UINT32_MAX;
	const struct {
		const struct fitq2_moe_geometry *geometry;
		const char *what;
	} forms[] = { { &geometry, "the rows by the engine's runs" },
		      { &tall, "the rows by the long runs" },
		      { &stock, "the rows without the long runs" } };
	unsigned char *const workspace = malloc(ranges.workspace.byte_count);
	float *const rows = malloc(ranges.output.byte_count);
	passed = passed &&
		 test_linear_expect(workspace != NULL && rows != NULL,
				    "the host has room") &&
		 form_run(card, &plain, &geometry, "the plain call prepares") &&
		 test_linear_card_get(card, ranges.workspace, 0, workspace,
				      ranges.workspace.byte_count) &&
		 test_linear_card_get(card, ranges.output, 0, rows,
				      ranges.output.byte_count) &&
		 tied_rows_agree(test, rows);
	if (passed) {
		const struct test_fitq2_result result =
			parts_of(test, workspace);
		for (uint32_t form = 0; form < sizeof(forms) / sizeof(forms[0]);
		     form++)
			passed = passed &&
				 form_run(card, &fast, forms[form].geometry,
					  forms[form].what) &&
				 parts_agree(card, test, inputs.count, &result,
					     ranges.workspace) &&
				 test_linear_card_expect_bytes(
					 card, ranges.output, 0, rows,
					 ranges.output.byte_count,
					 forms[form].what);
		passed = passed &&
			 test_linear_card_expect_weights_untouched(card);
	}
	if (passed && test->is_planted)
		passed = large_plant_shows(card, &fast, 0, 0, rows) &&
			 large_plant_shows(card, &fast, inputs.count - 1u,
					   DOWN_MATRIX, rows);
	if (passed)
		(void)printf(
			"chunk of %u rows, slice %u: %u pairs, fast in three forms, the plain launches' bits\n",
			test->rows, test->inner, inputs.count);
	free(rows);
	free(workspace);
	layer_free(&inputs.layer);
}

/* A card's part of a whole matrix: its rows of a gate or up, its inputs of a down */
static bool part_make(struct test_fitq2_matrix *part,
		      const struct test_fitq2_matrix *whole, bool is_down,
		      uint32_t first, uint32_t size)
{
	*part = *whole;
	if (!is_down) {
		part->outputs = size;
		part->values += (size_t)first * whole->inputs;
		part->row_scales += first;
		part->output_signs += first;
		return true;
	}
	part->inputs = size;
	part->input_signs += first;
	part->values = malloc((size_t)size * whole->outputs);
	for (uint32_t output = 0;
	     output < whole->outputs && part->values != NULL; output++)
		memcpy(part->values + (size_t)output * size,
		       whole->values + (size_t)output * whole->inputs + first,
		       size);
	return part->values != NULL;
}

/* Whether every block of a place that counts in its part counts in the whole: a unit follows the largest step */
static bool blocks_count_alike(const float *steps, uint32_t blocks,
			       float whole_unit)
{
	float largest = 0.0f;
	for (uint32_t block = 0; block < blocks; block++)
		largest = fmaxf(largest, steps[block]);
	bool is_alike = true;
	for (uint32_t block = 0; block < blocks; block++)
		is_alike = is_alike &&
			   (fitq2_quantum(steps[block], fitq2_unit(largest)) ==
				    0 ||
			    fitq2_quantum(steps[block], whole_unit) != 0);
	return is_alike;
}

/* A layer cut among four cards against the whole one, both by the host's reference */
static void cut_case(void)
{
	static const uint32_t cuts[] = { DS41F_FITQ2_NARROW_SLICE,
					 DS41F_FITQ2_WIDE_SLICE,
					 DS41F_FITQ2_NARROW_SLICE,
					 DS41F_FITQ2_WIDE_SLICE };
	static const struct moe_case test = {
		CUT_ROWS, CUT_ROWS,    DS41F_FITQ2_FULL_SLICE,
		0,	  CUT_EXPERTS, false,
		false,	  false,       0,
		0
	};
	static struct test_fitq2_matrix whole[CUT_EXPERTS][MATRICES],
		part[CUT_EXPERTS][MATRICES];
	static struct test_fitq2_pair pairs[CUT_ROWS * ROUTES];
	static uint16_t hidden[CUT_ROWS * HIDDEN], signs[HIDDEN];
	static double sums[CUT_ROWS * ROUTES][HIDDEN],
		sizes[CUT_ROWS * ROUTES][HIDDEN];
	static float weights[HIDDEN];
	struct test_fitq2_result expected = { 0 };
	bool has_room = true, is_same = true;
	bool is_alike[CUT_ROWS * ROUTES];
	for (uint32_t at = 0; at < HIDDEN; at++) {
		weights[at] = NORM_WEIGHT;
		signs[at] = HALF_ONE;
	}
	for (uint32_t expert = 0; expert < CUT_EXPERTS; expert++)
		for (uint32_t matrix = 0; matrix < MATRICES; matrix++) {
			const bool is_down = matrix == DOWN_MATRIX;
			has_room = has_room &&
				   test_fitq2_matrix_make(
					   &whole[expert][matrix],
					   is_down ? test.inner : HIDDEN,
					   is_down ? HIDDEN : test.inner,
					   CUT_FIRST_EXPERT + expert,
					   CUT_STREAM +
						   (uint64_t)expert * MATRICES +
						   matrix,
					   is_down ? NULL : signs);
		}
	rows_fill(hidden, CUT_ROWS, CUT_STREAM ^ HIDDEN_SALT);
	const uint32_t places = pairs_fill(pairs, &test, CUT_STREAM);
	struct test_fitq2_call call = {
		.experts = (const struct test_fitq2_matrix(*)[MATRICES])whole,
		.pairs = pairs,
		.hidden = hidden,
		.pair_count = places,
		.rows = CUT_ROWS,
		.hidden_size = HIDDEN,
		.inner = test.inner,
		.activation_limit = ACTIVATION_LIMIT,
		.step_floor = fitq2_moe_step_floor(weights, HIDDEN)
	};
	has_room = has_room && test_fitq2_moe_run(&call, &expected);
	const uint32_t whole_blocks = test.inner / FITQ2_BLOCK;
	for (uint32_t place = 0; place < places; place++)
		is_alike[place] = true;
	uint32_t first = 0;
	for (uint32_t card = 0; card < sizeof(cuts) / sizeof(cuts[0]); card++) {
		const uint32_t inner = cuts[card], blocks = inner / FITQ2_BLOCK;
		struct test_fitq2_result result = { 0 };
		for (uint32_t expert = 0; expert < CUT_EXPERTS && has_room;
		     expert++)
			for (uint32_t matrix = 0; matrix < MATRICES; matrix++)
				has_room = part_make(&part[expert][matrix],
						     &whole[expert][matrix],
						     matrix == DOWN_MATRIX,
						     first, inner) &&
					   has_room;
		call.experts =
			(const struct test_fitq2_matrix(*)[MATRICES])part;
		call.inner = inner;
		has_room = has_room && test_fitq2_moe_run(&call, &result);
		for (uint32_t place = 0; place < places && has_room; place++) {
			const size_t own = (size_t)place * blocks,
				     all = (size_t)place * whole_blocks +
					   first / FITQ2_BLOCK;
			const float *const steps = expected.place_steps +
						   (size_t)place * whole_blocks;
			float largest = 0.0f;
			for (uint32_t block = 0; block < whole_blocks; block++)
				largest = fmaxf(largest, steps[block]);
			is_same =
				is_same &&
				memcmp(result.place_codes + own * FITQ2_BLOCK,
				       expected.place_codes + all * FITQ2_BLOCK,
				       inner) == 0 &&
				memcmp(result.place_steps + own,
				       expected.place_steps + all,
				       blocks * sizeof(float)) == 0 &&
				memcmp(result.place_code_sums + own,
				       expected.place_code_sums + all,
				       blocks * sizeof(int32_t)) == 0;
			is_alike[place] =
				is_alike[place] &&
				blocks_count_alike(result.place_steps + own,
						   blocks, fitq2_unit(largest));
			for (uint32_t at = 0; at < HIDDEN; at++) {
				const double value =
					(double)result.down_outputs
						[(size_t)place * HIDDEN + at];
				sums[place][at] += value;
				sizes[place][at] += fabs(value);
			}
		}
		test_fitq2_result_free(&result);
		for (uint32_t expert = 0; expert < CUT_EXPERTS; expert++)
			if (part[expert][DOWN_MATRIX].inputs == inner)
				free(part[expert][DOWN_MATRIX].values);
		first += inner;
	}
	uint32_t alike = 0, different = 0;
	bool is_near = true;
	for (uint32_t place = 0; place < places && has_room; place++) {
		alike += is_alike[place] ? 1u : 0u;
		for (uint32_t at = 0; at < HIDDEN && is_alike[place]; at++) {
			const double value =
				(double)expected
					.down_outputs[(size_t)place * HIDDEN +
						      at];
			different += (float)sums[place][at] != (float)value ?
					     1u :
					     0u;
			is_near = is_near &&
				  fabs(sums[place][at] - value) <=
					  PART_ROUNDING * sizes[place][at];
		}
	}
	(void)test_linear_expect(has_room, "the cut layer has room");
	(void)test_linear_expect(is_same,
				 "a cut layer's activations are the whole's");
	(void)test_linear_expect(is_near && alike != 0,
				 "a cut down differs by its parts' roundings");
	(void)printf(
		"cut in four: %u places' activations the same bits; down's parts added: %u of %u outputs differ, by "
		"roundings alone (%u places where the whole leaves out a block a part counts are not compared)\n",
		places, different, alike * HIDDEN, places - alike);
	test_fitq2_result_free(&expected);
	for (uint32_t expert = 0; expert < CUT_EXPERTS; expert++)
		for (uint32_t matrix = 0; matrix < MATRICES; matrix++)
			test_fitq2_matrix_free(&whole[expert][matrix]);
}

static void cases_list(void)
{
	for (uint32_t index = 0; index < ALL_CASES; index++) {
		const struct moe_case test = case_at(index);
		const bool is_plain8 = test.first_code == FITQ2_CODES;
		const uint32_t centre_x2 =
			is_plain8 ? PLAIN8_CENTRE_X2 :
				    (uint32_t)fitq2_code_shape(test.first_code)
					    ->centre_x2;
		(void)printf(
			"case %" PRIu32 ": a %s of %" PRIu32
			" rows, slice %" PRIu32 ", codes %" PRIu32
			" from %s%s%s\n",
			index, test.is_chunk ? "chunk" : "step", test.rows,
			test.inner, has_scratch(&test) ? test.codes : CODES,
			is_plain8 ? "plain8" :
				    fitq2_code_shape(test.first_code)->name,
			is_aligned(&test) ? ", aligned" :
			has_runs(&test)	  ? ", runs of 1 to 64 rows" :
					    "",
			!is_aligned(&test) ? "" :
			FITQ2_ROW_SUM_MOST(centre_x2, test.inner) > INT32_MAX ?
					     ", down past 2^31" :
					     ", down below 2^31");
	}
	(void)printf("%" PRIu32 " cases\n", ALL_CASES);
}

static double seconds_now(void)
{
	struct timespec now = { 0 };
	(void)timespec_get(&now, TIME_UTC);
	return (double)now.tv_sec + (double)now.tv_nsec * SECONDS_A_NANOSECOND;
}

/* A case's own numbers, by its fields: a case put in or taken out changes no other's */
static uint64_t stream_of(const struct moe_case *test)
{
	const uint32_t fields[] = { test->rows,	      test->live,
				    test->inner,      test->first_expert,
				    test->experts,    test->is_chunk,
				    test->is_shared,  test->is_planted,
				    test->first_code, test->codes };
	uint64_t stream = FIRST_STREAM;
	for (size_t at = 0; at < sizeof(fields) / sizeof(fields[0]); at++)
		stream = test_linear_hash(stream, fields[at]);
	return stream;
}

/* Every case, or with two arguments those from the first up to the second */
int main(int argument_count, char **arguments)
{
	static struct test_linear_card card;
	const uint32_t count = ALL_CASES;
	const bool is_part = argument_count == 1 + PART_ARGUMENTS;
	const uint32_t first =
		is_part ? (uint32_t)strtoul(arguments[1], NULL, DECIMAL) : 0;
	const uint32_t given =
		is_part ? (uint32_t)strtoul(arguments[PART_ARGUMENTS], NULL,
					    DECIMAL) :
			  count;
	const uint32_t end = given < count ? given : count;
	if (argument_count == 1 + LIST_ARGUMENTS &&
	    strcmp(arguments[1], LIST_ARGUMENT) == 0) {
		cases_list();
		return EXIT_SUCCESS;
	}
	if ((argument_count != 1 && !is_part) || first >= end) {
		(void)printf(
			"ds41f_fitq2_moe_card_test [FIRST END | " LIST_ARGUMENT
			"], of %u cases\n",
			count);
		return EXIT_FAILURE;
	}
	(void)setvbuf(stdout, NULL, _IOLBF, BUFSIZ);
	(void)printf("cases %u to %u of %u\n", first, end, count);
	cut_case();
	if (!test_linear_card_open(&card, 0, WORK_CAPACITY, WEIGHTS_CAPACITY))
		return EXIT_FAILURE;
	for (uint32_t index = first; index < end; index++) {
		const double begun = seconds_now();
		const struct moe_case test = case_at(index);
		(test.rows > HOST_ROWS ? large_case_run : case_run)(
			&card, &test, stream_of(&test));
		(void)printf("case %u: %.1f s\n", index, seconds_now() - begun);
	}
	test_linear_card_close(&card);
	(void)printf("ds41f_fitq2_moe_card_test: %d failures\n",
		     test_linear_failures());
	return test_linear_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
