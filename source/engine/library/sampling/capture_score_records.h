/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * capture_score_records.h: the record of the capture scorer, which reduces each landed row of one vocabulary part (a
 * sampler's or a sampler shard's logits, sampler.h's sampler_logits_part) to what anemone capture's scores and its
 * compact reference need (tools/golden_score.py's topk64 layout), so that no logit leaves the card. C11 and CUDA: for
 * kernel_capture_score.cu, capture_score.c, tests.
 *
 * Contract (linear_records.h: a kernel checks nothing):
 *   - Launch: grid (1, R, 1) of blocks of (CAPTURE_SCORE_THREADS, 1, 1), dynamic shared memory
 *     capture_score_shared_bytes(token_count). Block r reads logits [r][token_count] and, in CAPTURE_SCORE_SCORES,
 *     input [r]; once it has read them it writes its answer, a struct capture_score_row, over the first
 *     CAPTURE_SCORE_ROW_BYTES of its own logits row (whose logits are then gone). Nothing else is written.
 *   - The part holds the global tokens first_token .. first_token + token_count - 1, token g at local index
 *     t = g - first_token. A key is the sampler's (kernel_sampler.cuh's sampler_key of l_t and t): the largest key
 *     is the first largest logit, a not-a-number below every number.
 *   - argmax is the t of the largest key and maximum its l; non_finite counts the logits that are not finite.
 *   - sum is the sum over t of exp((double)l_t - (double)maximum), each exponential in double; tail_sum the same over
 *     the t that are not excluded. Both are added in an order that t's thread and the block's tree fix.
 *   - CAPTURE_SCORE_SCORES: excluded are the local tokens of input words 0 .. CAPTURE_SCORE_TOP_K - 1 (the
 *     reference's top tokens, global) that fall in the part; logits[j], j below CAPTURE_SCORE_TOP_K, is l at input
 *     word j where its token falls in the part, else +0; chosen is 0 and ids are zero.
 *   - CAPTURE_SCORE_REFERENCE: excluded are the part's chosen = min(CAPTURE_SCORE_TOP_K, token_count) largest keys;
 *     ids[i] are their t, largest key first, and logits[i] their l; ids and logits from chosen to
 *     CAPTURE_SCORE_TOP_K - 1 are zero.
 *   - Both: logits[CAPTURE_SCORE_SCORED] is l at scored[r] where that token falls in the part, else +0; reserved
 *     words are zero. Nothing of a row's answer depends on another row, on R or on timing: the counts and the chosen
 *     keys are gathered by integer atomics in shared memory, whose result no order changes, and the chosen are
 *     ranked by their keys before they are written.
 */
#ifndef CAPTURE_SCORE_RECORDS_H
#define CAPTURE_SCORE_RECORDS_H

#include <stdint.h>

#include "engine/library/block_scaled_linear/linear_records.h"
#include "engine/program/arena_range.h"

#define KERNEL_FILE_CAPTURE_SCORE "kernel_capture_score"
#define KERNEL_CAPTURE_SCORE "capture_score"
#define CAPTURE_SCORE_THREADS 1024u
#define CAPTURE_SCORE_TOP_K 64u /* tools/golden_score.py's COMPACT_TOP_K */
#define CAPTURE_SCORE_SCORED \
	CAPTURE_SCORE_TOP_K /* the logits entry of the scored token */
#define CAPTURE_SCORE_GATHERED (CAPTURE_SCORE_TOP_K + 1u)
#define CAPTURE_SCORE_INPUT_BYTES (CAPTURE_SCORE_TOP_K * sizeof(uint32_t))
#define CAPTURE_SCORE_ROW_PAD_WORDS 3u
#define CAPTURE_SCORE_ROW_BYTES 560u
#define CAPTURE_SCORE_ARGUMENT_BYTES 64u
#define CAPTURE_SCORE_BITS_PER_WORD 32u
#define CAPTURE_SCORE_LEAST_TOKENS \
	(CAPTURE_SCORE_ROW_BYTES / \
	 (uint32_t)sizeof(float)) /* a row holds its answer */
#define CAPTURE_SCORE_MOST_TOKENS \
	262144u /* a part's tokens at most: its bits 32 KiB of shared memory */
#define CAPTURE_SCORE_SCORES 1u
#define CAPTURE_SCORE_REFERENCE 2u

/* kernel_capture_score, capture_score. With R = grid[1] rows:
 *   reads   logits_offset: float32 [R][token_count];
 *           input_offset (CAPTURE_SCORE_SCORES): uint32 [R][CAPTURE_SCORE_TOP_K];
 *   writes  logits_offset: row r's first CAPTURE_SCORE_ROW_BYTES, a struct capture_score_row. */
struct capture_score_arguments {
	uint64_t logits_offset;
	uint64_t input_offset;
	uint32_t first_token;
	uint32_t token_count; /* CAPTURE_SCORE_LEAST_TOKENS to CAPTURE_SCORE_MOST_TOKENS */
	uint32_t mode; /* CAPTURE_SCORE_SCORES or CAPTURE_SCORE_REFERENCE */
	uint32_t reserved_zero;
	uint32_t scored[LINEAR_MAXIMUM_ROWS]; /* row r's scored token, global */
};
RECORD_HAS(capture_score_arguments, CAPTURE_SCORE_ARGUMENT_BYTES);

/* One landed row of one part, as the contract above says. */
struct capture_score_row {
	double sum;
	double tail_sum;
	float maximum;
	uint32_t argmax;
	uint32_t non_finite;
	uint32_t chosen;
	uint32_t ids[CAPTURE_SCORE_TOP_K];
	float logits[CAPTURE_SCORE_GATHERED];
	uint32_t reserved[CAPTURE_SCORE_ROW_PAD_WORDS];
};
RECORD_HAS(capture_score_row, CAPTURE_SCORE_ROW_BYTES);
RECORD_HOLDS(CAPTURE_SCORE_LEAST_TOKENS * sizeof(float) ==
		     CAPTURE_SCORE_ROW_BYTES &&
	     CAPTURE_SCORE_INPUT_BYTES % LINEAR_OFFSET_ALIGNMENT_BYTES == 0);

/* The bits of the excluded tokens: one bit a token, in 32-bit words. */
static inline uint32_t capture_score_shared_bytes(uint32_t token_count)
{
	return (token_count + CAPTURE_SCORE_BITS_PER_WORD - 1u) /
	       CAPTURE_SCORE_BITS_PER_WORD * (uint32_t)sizeof(uint32_t);
}

#endif
