/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_draft_head_records.h: the draft's own 4-bit head (--draft_quantized_head; ds41f_draft_head.cu): its codes, the
 * records of its four kernels and what they compute. C11 and CUDA. A draft's arithmetic is its own: it changes what is
 * proposed and how much of it is accepted, never a token.
 *
 * Contract: ds41f_dspark_records.h's for a kernel, but draft_position, which counts its blocks' arrivals by atomic
 * additions (the last one answers).
 *   - The codes of a bfloat16 matrix W [V][K], K a multiple of DS41F_DRAFT_CODE_LOAD_INPUTS and V of
 *     DS41F_DRAFT_CODE_TILE: code c of 0 to 15 stands for (c - 7.5) s_v, s_v the row's step. As the operand of
 *     a product it is the bfloat16 1 + c / 16, so that with r_v = 16 s_v the product of a row and a vector x is
 *     r_v (sum (1 + c / 16) x - DS41F_DRAFT_CODE_OFFSET sum x). draft_codes_pack takes s_v of
 *     DS41F_DRAFT_CODE_STEP times the row's root mean square (the uniform step of least error for 16 levels of a normal
 *     variable), then of the least squares fit to the codes it gave.
 *   - Their layout: tile b holds rows 16 b .. 16 b + 15; for each DS41F_DRAFT_CODE_LOAD_INPUTS inputs a 16-byte load a
 *     lane. Lane 4 g + t holds, of load l, rows g and g + 8 at inputs 64 l + 16 t .. + 15: word w the inputs
 *     4 w .. 4 w + 3 of these, the bits 4 h + 16 i .. + 3 holding row g + 8 (h % 2) at input 4 w + 2 (h / 2) + i. The
 *     steps r_v, float32 [V], lie apart.
 *   - draft_codes_product: logits [row][v] of the rows of the draft's step (its row_count, at most the record's) from
 *     the head's codes; block 0 zeroes the arrivals of every position.
 *   - draft_codes_pair: that of two to four drafts, each over its own rows into its own logits and arrivals, over one
 *     read of the codes: every logit has the bits of draft_codes_product's. A draft whose step has no row writes its
 *     arrivals alone.
 *   - draft_position, launch j for position j of the block, behind the product: the previous token t is the draft
 *     step's row 0's for j = 0, else result area j - 1's; E = W1[t], which block 0 copies to the Markov row j (C6).
 *     For each token v: l_v = logits[v] + (the Markov head's codes' row v) E, and its key: l_v at temperature 0, else
 *     w l_v / T - log(-log(u_v)) with the sampler's keyed u_v (sampler_records.h): at w = 1 the order of the sampler's
 *     race e_v / -log(u_v) in logarithms; above 1 (--draft_race_percent) a token's logit counts for more against its
 *     u_v. Each block leaves its largest key; the block that arrives last takes the
 *     DS41F_DRAFT_CANDIDATES largest of them, works out their l_v anew from the bfloat16 rows of both heads, and
 *     answers with the largest key of those as the sampler answers its one row (the result area j, its logit l_v). A
 *     session's top_p and top_k do not bound a draft's race: the target's own sampler applies them. A view without a
 *     row that draws gets the sampler's empty answer.
 */
#ifndef DS41F_DRAFT_HEAD_RECORDS_H
#define DS41F_DRAFT_HEAD_RECORDS_H

#include "ds41f_dspark_records.h"
#include "engine/library/sampling/sampler_records.h"

#define DS41F_MODULE_DRAFT_HEAD "ds41f_draft_head"
#define DS41F_KERNEL_DRAFT_CODES_PACK "draft_codes_pack"
#define DS41F_KERNEL_DRAFT_CODES_PRODUCT "draft_codes_product"
#define DS41F_KERNEL_DRAFT_CODES_PAIR "draft_codes_pair"
#define DS41F_KERNEL_DRAFT_POSITION "draft_position"
#define DS41F_DRAFT_CODES_PACK_ARGUMENT_BYTES 32u
#define DS41F_DRAFT_CODES_PRODUCT_ARGUMENT_BYTES 64u
#define DS41F_DRAFT_POSITION_ARGUMENT_BYTES 128u

#define DS41F_DRAFT_CODE_TILE 16u /* rows of a tile */
#define DS41F_DRAFT_CODE_LOAD_INPUTS \
	64u /* inputs of a tile's 512 bytes: a 16-byte load a lane */
#define DS41F_DRAFT_CODE_STEP 0.3352f
#define DS41F_DRAFT_CODE_OFFSET 1.46875f /* 1 + 7.5 / 16 */
#define DS41F_DRAFT_HEAD_THREADS 256u /* every kernel's block: 8 warps */
#define DS41F_DRAFT_PACK_BLOCK_ROWS 128u /* a tile a warp */
#define DS41F_DRAFT_WARP_TILES \
	2u /* of a warp of the product and of a position */
#define DS41F_DRAFT_BLOCK_ROWS 256u
#define DS41F_DRAFT_CANDIDATES 8u /* a warp each in the last block */
#define DS41F_DRAFT_POSITION_BLOCKS \
	(DS41F_VOCABULARY_VALUE / DS41F_DRAFT_BLOCK_ROWS)
/* the positions' scratch: an arrivals counter a position, then the blocks' keys of the position at work */
#define DS41F_DRAFT_ARRIVALS_BYTES 64u
#define DS41F_DRAFT_SCRATCH_BYTES     \
	(DS41F_DRAFT_ARRIVALS_BYTES + \
	 (uint64_t)DS41F_DRAFT_POSITION_BLOCKS * sizeof(uint64_t))

/* Codes of a matrix [rows][inputs], and its steps. */
#define DS41F_DRAFT_CODES_A_BYTE 2u
#define DS41F_DRAFT_CODES_OF(rows, inputs) \
	((uint64_t)(rows) * (inputs) / DS41F_DRAFT_CODES_A_BYTE)
#define DS41F_DRAFT_STEPS_OF(rows) ((uint64_t)(rows) * sizeof(float))
/* DRAFT_CODES (ds41f_tensors.h): the head's codes, the Markov head's, then the steps of both. */
#define DS41F_DRAFT_HEAD_CODES_OFFSET 0ull
#define DS41F_DRAFT_MARKOV_CODES_OFFSET \
	DS41F_DRAFT_CODES_OF(DS41F_VOCABULARY_VALUE, DS41F_HIDDEN)
#define DS41F_DRAFT_HEAD_STEPS_OFFSET      \
	(DS41F_DRAFT_MARKOV_CODES_OFFSET + \
	 DS41F_DRAFT_CODES_OF(DS41F_VOCABULARY_VALUE, DS41F_MARKOV_RANK))
#define DS41F_DRAFT_MARKOV_STEPS_OFFSET  \
	(DS41F_DRAFT_HEAD_STEPS_OFFSET + \
	 DS41F_DRAFT_STEPS_OF(DS41F_VOCABULARY_VALUE))
#define DS41F_DRAFT_CODES_BYTES            \
	(DS41F_DRAFT_MARKOV_STEPS_OFFSET + \
	 DS41F_DRAFT_STEPS_OF(DS41F_VOCABULARY_VALUE))

struct ds41f_draft_codes_pack_arguments {
	uint64_t weights_offset; /* read: bfloat16 [rows][inputs] */
	uint64_t codes_offset; /* written: the codes */
	uint64_t steps_offset; /* written: float32 [rows], r_v */
	uint32_t rows;
	uint32_t inputs;
};
struct ds41f_draft_codes_product_arguments {
	uint64_t codes_offset; /* read: the head's codes */
	uint64_t steps_offset; /* read: float32 [vocabulary_size] */
	uint64_t hidden_offset; /* read: bfloat16 [row_count][inputs] */
	uint64_t draft_step_offset; /* read: the draft's step area, its row count */
	uint64_t logits_offset; /* written: float32 [rows][vocabulary_size] */
	uint64_t scratch_offset; /* written: the arrivals, zero */
	uint32_t vocabulary_size;
	uint32_t inputs;
	uint32_t row_count; /* the most rows: 1 to 8 */
	uint32_t reserved_zero;
};
/* The products of a step's drafts: the head and the sizes once for all, so that a launch's record holds four */
#define DS41F_DRAFT_PAIR 2u
#define DS41F_DRAFT_GROUP 4u
struct ds41f_draft_codes_pair_arguments {
	uint64_t codes_offset, steps_offset;
	uint32_t vocabulary_size, inputs, count, reserved_zero;
	struct {
		uint64_t hidden_offset, draft_step_offset, logits_offset,
			scratch_offset;
		uint32_t row_count, reserved_zero;
	} drafts[DS41F_DRAFT_GROUP];
};
struct ds41f_draft_position_arguments {
	uint64_t draft_step_offset; /* read: the draft's step area, its row 0 */
	uint64_t view_offset; /* read: view j, a block and one row */
	uint64_t session_offset; /* read: the settings [session_capacity] */
	uint64_t results_offset; /* read and written: the draft's result areas, STEP_DRAFT_RESULT_BYTES apart */
	uint64_t logits_offset; /* read: float32 [vocabulary_size], row j */
	uint64_t hidden_offset; /* read: bfloat16 [DS41F_HIDDEN], row j */
	uint64_t head_offset; /* read: the head, bfloat16 [vocabulary_size][DS41F_HIDDEN] */
	uint64_t embedding_offset; /* read: W1, bfloat16 [vocabulary_size][256] */
	uint64_t markov_head_offset; /* read: W2, bfloat16 [vocabulary_size][256] */
	uint64_t markov_codes_offset; /* read: W2's codes */
	uint64_t markov_steps_offset; /* read: their steps */
	uint64_t markov_offset; /* written: bfloat16 [256], the Markov row j */
	uint64_t scratch_offset; /* the arrivals and the keys */
	uint32_t position; /* j */
	uint32_t vocabulary_size;
	uint32_t session_capacity;
	float race_weight; /* w */
	uint64_t reserved_zero_too;
};

RECORD_HOLDS(sizeof(struct ds41f_draft_codes_pack_arguments) ==
		     DS41F_DRAFT_CODES_PACK_ARGUMENT_BYTES &&
	     sizeof(struct ds41f_draft_codes_product_arguments) ==
		     DS41F_DRAFT_CODES_PRODUCT_ARGUMENT_BYTES &&
	     sizeof(struct ds41f_draft_position_arguments) ==
		     DS41F_DRAFT_POSITION_ARGUMENT_BYTES);
RECORD_HOLDS(DS41F_VOCABULARY_VALUE % DS41F_DRAFT_BLOCK_ROWS == 0 &&
	     DS41F_HIDDEN % DS41F_DRAFT_CODE_LOAD_INPUTS == 0 &&
	     DS41F_MARKOV_RANK % DS41F_DRAFT_CODE_LOAD_INPUTS == 0 &&
	     DS41F_DRAFT_SCRATCH_BYTES <= DS41F_LOGITS_ROW_BYTES &&
	     STEP_DRAFT_MOST * sizeof(uint32_t) <= DS41F_DRAFT_ARRIVALS_BYTES);

#endif
