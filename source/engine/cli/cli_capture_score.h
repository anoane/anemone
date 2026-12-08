/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * cli_capture_score.h: anemone capture's on-card stores (--capture_store=scores and topk64, cli_golden_capture.h): a
 * compact reference read and checked, the parts' reductions of a landed row (capture_score_records.h) combined in
 * double, and a case's file. SOURCE ONLY.
 *
 * Contract:
 *   - The compact reference is tools/golden_score.py's topk64.bin (COMPACT_HEADER, version 1): the header
 *     "ANEMTOPK", version, top_k, positions, vocabulary_size, header bytes (64), a reserved 0 and 32 zero bytes; then
 *     int32 top_ids [P][top_k], double top_logprobs [P][top_k], double logsumexp [P], double golden_logprob [P] (the
 *     scored token's), double top1_margin [P] (raw logits, top 1 less top 2) and double tail_logprob [P] (the log of
 *     the mass outside top_ids, -inf for none), little-endian. top_k is min(CAPTURE_SCORE_TOP_K, vocabulary_size).
 *     It is read as read_compact checks it: the header, the size, each top ID in the vocabulary and once in its
 *     row, the top log probabilities finite, at most 0, highest first with ties by the lowest ID, logsumexp,
 *     golden_logprob and top1_margin finite, the margin at least 0, golden_logprob at most 0, the tail at most 0 or
 *     -inf, and each row's mass (its top probabilities and its tail) within CAPTURE_COMPACT_MASS_TOLERANCE of 1.
 *   - A row's numbers are golden_score.py's, in double from the parts' float32 logits: M the largest logit (the
 *     lowest token among equals: top1), S the parts' sums scaled to M, a token's log probability (l - M) - log S,
 *     logsumexp M + log S, a tail log T - log S of T the parts' mass outside the top tokens scaled to M (-inf for
 *     none). The compact row: the parts' chosen tokens merged, largest logit first with ties by the lowest token,
 *     the first top_k kept; its tail adds the chosen tokens not kept to the parts' tails. The scores against a
 *     reference row: divergence the sum over its top tokens of p (log p - log q) plus, where its tail is finite,
 *     p_tail (log p_tail - log q_tail) (score_compact's KL before its clamp at 0), nll -log q of the scored token.
 *   - A combine fails (its reason) for a logit that is not finite, a token in no part, too few chosen tokens, and,
 *     for scores, a candidate with no mass outside the reference's top tokens under a reference tail of mass.
 *   - A scores file: the header as topk64.bin's with "ANEMSCOR", then double divergence [P], double nll [P], double
 *     logsumexp [P], int32 the candidate's top 1 [P] and int32 the reference's [P].
 */
#ifndef CLI_CAPTURE_SCORE_H
#define CLI_CAPTURE_SCORE_H

#include <stddef.h>
#include <stdint.h>

#include "engine/library/sampling/capture_score_records.h"

#define CAPTURE_FILE_HEADER_BYTES 64u
#define CAPTURE_COMPACT_MASS_TOLERANCE \
	1e-9 /* golden_score.py's COMPACT_MASS_TOLERANCE */

struct capture_compact_position {
	int32_t top_ids[CAPTURE_SCORE_TOP_K];
	double top_logprobs[CAPTURE_SCORE_TOP_K];
	double logsumexp, scored_logprob, top1_margin, tail_logprob;
};

struct capture_score_position {
	double divergence, nll, logsumexp;
	uint32_t top1, reference_top1;
};

/* One part's reduction of a landed row. */
struct capture_score_part {
	uint32_t first_token, token_count;
	const struct capture_score_row *row;
};

/* What a combined row says beside its file's numbers: the largest logit's token and bits, the logits not finite. */
struct capture_score_landed {
	uint32_t top1, top1_bits, non_finite;
};

/* top_k of a vocabulary. */
uint32_t capture_compact_top_k(uint32_t vocabulary_size);
/* The bytes a file holds for positions: a compact reference's, or a scores file's. */
uint64_t capture_compact_bytes(uint32_t positions, uint32_t vocabulary_size);
uint64_t capture_scores_bytes(uint32_t positions);

/* A topk64.bin of rows positions checked (above); its first kept positions in positions_out (kept at most rows).
 * NULL, or why it is refused. */
const char *
capture_compact_read(const unsigned char *bytes, size_t count, uint32_t rows,
		     uint32_t vocabulary_size, uint32_t kept,
		     struct capture_compact_position *positions_out);

/* A landed row's compact reference, from parts in token order tiling the vocabulary: NULL, or why it fails. */
const char *capture_compact_combined(const struct capture_score_part *parts,
				     uint32_t part_count,
				     uint32_t vocabulary_size,
				     uint32_t scored_token,
				     struct capture_compact_position *out,
				     struct capture_score_landed *landed_out);

/* A landed row's scores against its reference row: NULL, or why it fails. */
const char *
capture_scores_combined(const struct capture_score_part *parts,
			uint32_t part_count, uint32_t vocabulary_size,
			uint32_t scored_token,
			const struct capture_compact_position *reference,
			struct capture_score_position *out,
			struct capture_score_landed *landed_out);

/* A case's file in a new buffer of *count_out bytes (NULL without memory): the compact reference of its positions, or
 * their scores. */
unsigned char *
capture_compact_file(const struct capture_compact_position *positions,
		     uint32_t count, uint32_t vocabulary_size,
		     size_t *count_out);
unsigned char *
capture_scores_file(const struct capture_score_position *positions,
		    uint32_t count, uint32_t vocabulary_size,
		    size_t *count_out);

#endif
