/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_head_screen_records.h: the target's token from a 5-bit copy of the head (--head_screen; ds41f_head_screen.cu):
 * the copy, the records of its four kernels and what they compute. C11 and CUDA. The sampler behind them answers with
 * the token and the logit the whole bfloat16 product gives it, bit for bit.
 *
 * Contract: ds41f_dspark_records.h's for a kernel, and:
 *   - The copy of the head W [V][K]: row v's value at input i stands for s_v (c - 15.5), c its code of 0 to 31, s_v
 *     DS41F_SCREEN_STEP times the row's root mean square, then the least squares fit to the codes it gave. The codes'
 *     upper 4 bits lie as ds41f_draft_head_records.h lays the draft's codes, with the steps 32 s_v where the draft
 *     reads its own: a draft by codes reads them alone, as 16 levels of twice the step. Their lowest bits lie apart,
 *     the plane: a 16-byte load a lane for 4 loads of codes, word l for load l, its bit 4 w + h + 16 i the code at bits
 *     4 h + 16 i of the load's word w.
 *   - The bounds: the inputs fall into DS41F_SCREEN_PARTS equal parts in order. b_vp, a bfloat16 rounded up, is at
 *     least the norm of what row v's codes leave of W over part p, and the most the rounding of both products can add
 *     over it. The tensor cores' part of that is derived for class 80 and for class 120, each from its own measured
 *     arithmetic (ds41f_head_screen.cu); ds41f_head_screen_class_check refuses every other class.
 *     So the product by codes and the bfloat16 product of row v and a vector x differ by at most the sum over p of
 *     b_vp |x_p|.
 *     Tile t holds rows 16 t .. 16 t + 15, a 16-byte load a lane, as the product's instruction takes its weights.
 *   - A row that draws is screened if its session draws greedily or bounds its race neither by top_p nor by top_k,
 *     and nobody asked for its whole logits (STEP_ROW_WHOLE). A step with another row that draws is not screened: its
 *     rows are all whole, for one row's dense product costs what eight do. The product leaves, for each screened row
 *     and token, the largest value the logit can have (logits) and, at a temperature T above 0, the largest value
 *     log(e^(l / T) / -log(u)) can have, u the sampler's keyed uniform (keys), and a block's largest least values of
 *     both (maxima).
 *   - A token is a candidate if its largest logit reaches the row's largest least logit, or its largest key the row's
 *     largest least key: the token of the largest logit, the race's winner and all their equals are among them. The
 *     selection lists a screened row's candidates and sets the row's logits to minus infinity; the exact launch works
 *     out the candidates' logits from the bfloat16 rows by the operations of the dense product, in their order
 *     (kernel_dense_linear.cuh). The sampler finds the same largest logit, the same keys of those that can win, and
 *     keys of 0 elsewhere.
 *   - A row of more than DS41F_SCREEN_LIST candidates (a hidden row that is no number has them all) becomes whole. The
 *     exact launch writes the gate, a step area that asks for the logits of the whole rows alone: the dense product
 *     behind it, gated by that area, works those out.
 */
#ifndef DS41F_HEAD_SCREEN_RECORDS_H
#define DS41F_HEAD_SCREEN_RECORDS_H

#include "models/deepseek_v41_flash/draft/ds41f_draft_head_records.h"

#define DS41F_MODULE_HEAD_SCREEN "ds41f_head_screen"
#define DS41F_KERNEL_HEAD_SCREEN_PACK "head_screen_pack"
#define DS41F_KERNEL_HEAD_SCREEN_PRODUCT "head_screen_product"
#define DS41F_KERNEL_HEAD_SCREEN_SELECT "head_screen_select"
#define DS41F_KERNEL_HEAD_SCREEN_EXACT "head_screen_exact"
#define DS41F_HEAD_SCREEN_PACK_ARGUMENT_BYTES 48u
#define DS41F_HEAD_SCREEN_PRODUCT_ARGUMENT_BYTES 96u
#define DS41F_HEAD_SCREEN_SELECT_ARGUMENT_BYTES 56u
#define DS41F_HEAD_SCREEN_EXACT_ARGUMENT_BYTES 64u

#define DS41F_SCREEN_STEP 0.192f
#define DS41F_SCREEN_OFFSET 1.484375f /* 1 + 15.5 / 32 */
#define DS41F_SCREEN_PARTS \
	16u /* of the inputs: the instruction's, a bound each */
#define DS41F_SCREEN_PLANE_LOADS 4u /* loads of codes to one of the plane */
#define DS41F_SCREEN_ROWS 8u
#define DS41F_SCREEN_LIST 16384u /* candidates a row */
#define DS41F_SCREEN_EXACT_BLOCKS 1024u
#define DS41F_SCREEN_KINDS 2u /* of maxima: of the logits, of the keys */
#define DS41F_SCREEN_BLOCKS (DS41F_VOCABULARY_VALUE / DS41F_DRAFT_BLOCK_ROWS)

/* HEAD_SCREEN (ds41f_tensors.h): the plane, then the bounds. */
#define DS41F_SCREEN_PLANE_OFFSET 0ull
#define DS41F_SCREEN_PLANE_BYTES \
	((uint64_t)DS41F_VOCABULARY_VALUE * DS41F_HIDDEN / 8u)
#define DS41F_SCREEN_BOUNDS_OFFSET \
	(DS41F_SCREEN_PLANE_OFFSET + DS41F_SCREEN_PLANE_BYTES)
#define DS41F_SCREEN_BYTES            \
	(DS41F_SCREEN_BOUNDS_OFFSET + \
	 (uint64_t)DS41F_VOCABULARY_VALUE * DS41F_SCREEN_PARTS * 2u)

/* SCREEN_STATE, of a step: the gate, the rows' counts of candidates, the maxima [kind][row][block], the lists [row] */
#define DS41F_SCREEN_GATE_OFFSET 0ull
#define DS41F_SCREEN_GATE_BYTES   \
	(STEP_BLOCK_BYTES_VALUE + \
	 DS41F_SCREEN_ROWS * (uint64_t)STEP_ROW_BYTES_VALUE)
#define DS41F_SCREEN_COUNTS_OFFSET \
	(DS41F_SCREEN_GATE_OFFSET + DS41F_SCREEN_GATE_BYTES)
#define DS41F_SCREEN_MAXIMA_OFFSET    \
	(DS41F_SCREEN_COUNTS_OFFSET + \
	 DS41F_SCREEN_ROWS * (uint64_t)sizeof(uint32_t))
#define DS41F_SCREEN_LISTS_OFFSET                           \
	(DS41F_SCREEN_MAXIMA_OFFSET +                       \
	 DS41F_SCREEN_KINDS * (uint64_t)DS41F_SCREEN_ROWS * \
		 DS41F_SCREEN_BLOCKS * (uint64_t)sizeof(float))
#define DS41F_SCREEN_STATE_BYTES                                           \
	(DS41F_SCREEN_LISTS_OFFSET + DS41F_SCREEN_ROWS *                   \
					     (uint64_t)DS41F_SCREEN_LIST * \
					     (uint64_t)sizeof(uint32_t))

struct ds41f_head_screen_pack_arguments {
	uint64_t weights_offset; /* read: the head, bfloat16 [rows][inputs] */
	uint64_t codes_offset; /* written: the codes' upper 4 bits */
	uint64_t steps_offset; /* written: float32 [rows], 32 s_v */
	uint64_t plane_offset; /* written: the codes' lowest bits */
	uint64_t bounds_offset; /* written: the bounds */
	uint32_t rows;
	uint32_t inputs;
};
struct ds41f_head_screen_product_arguments {
	uint64_t codes_offset; /* read */
	uint64_t steps_offset; /* read */
	uint64_t plane_offset; /* read */
	uint64_t bounds_offset; /* read */
	uint64_t hidden_offset; /* read: bfloat16 [row_count][inputs] */
	uint64_t step_offset; /* read: the step area */
	uint64_t session_offset; /* read: the settings [session_capacity] */
	uint64_t logits_offset; /* written: float32 [row_count][vocabulary_size], the screened rows */
	uint64_t keys_offset; /* written: likewise, at a temperature above 0 */
	uint64_t state_offset; /* written: the counts, zero, and the maxima */
	uint32_t vocabulary_size;
	uint32_t inputs;
	uint32_t row_count; /* the most rows: 1 to DS41F_SCREEN_ROWS */
	uint32_t session_capacity;
};
struct ds41f_head_screen_select_arguments {
	uint64_t step_offset; /* read */
	uint64_t session_offset; /* read */
	uint64_t logits_offset; /* read and written */
	uint64_t keys_offset; /* read */
	uint64_t state_offset; /* read: the maxima; written: the counts and the lists */
	uint32_t vocabulary_size;
	uint32_t row_count;
	uint32_t session_capacity;
	uint32_t reserved_zero;
};
struct ds41f_head_screen_exact_arguments {
	uint64_t step_offset; /* read */
	uint64_t session_offset; /* read */
	uint64_t head_offset; /* read: bfloat16 [vocabulary_size][inputs] */
	uint64_t hidden_offset; /* read */
	uint64_t logits_offset; /* written: the candidates' logits */
	uint64_t state_offset; /* read: the counts and the lists; written: the gate */
	uint32_t vocabulary_size;
	uint32_t inputs;
	uint32_t row_count;
	uint32_t session_capacity;
};

RECORD_HOLDS(sizeof(struct ds41f_head_screen_pack_arguments) ==
		     DS41F_HEAD_SCREEN_PACK_ARGUMENT_BYTES &&
	     sizeof(struct ds41f_head_screen_product_arguments) ==
		     DS41F_HEAD_SCREEN_PRODUCT_ARGUMENT_BYTES &&
	     sizeof(struct ds41f_head_screen_select_arguments) ==
		     DS41F_HEAD_SCREEN_SELECT_ARGUMENT_BYTES &&
	     sizeof(struct ds41f_head_screen_exact_arguments) ==
		     DS41F_HEAD_SCREEN_EXACT_ARGUMENT_BYTES);
RECORD_HOLDS(DS41F_HIDDEN % (DS41F_SCREEN_PARTS *
			     DS41F_DRAFT_CODE_LOAD_INPUTS) ==
		     0 &&
	     DS41F_HIDDEN % (DS41F_SCREEN_PLANE_LOADS *
			     DS41F_DRAFT_CODE_LOAD_INPUTS) ==
		     0 &&
	     DS41F_SCREEN_ROWS == LINEAR_MAXIMUM_ROWS);

#endif
