/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * capture_score_reference.h: the capture scorer of capture_score_records.h on the host, written from its contract and
 * sharing nothing with kernel_capture_score.cu: the order of a logit by its value (a not-a-number below every number,
 * -0 as +0), then the lowest token; the top tokens by a sort; the sums in double in token order. What the tests hold
 * the cards to: every field bit for bit but the two sums, which a card adds in another order (within
 * TEST_CAPTURE_SUM_RELATIVE). And golden_score.py's numbers of a whole row (cli_capture_score.h's formulas, no
 * parts): the compact row by a scan for each rank, a candidate row's scores against a compact row. Test support: no
 * part of the engine.
 */
#ifndef TEST_CAPTURE_SCORE_REFERENCE_H
#define TEST_CAPTURE_SCORE_REFERENCE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "engine/cli/cli_capture_score.h"
#include "engine/library/sampling/capture_score_records.h"

#define TEST_CAPTURE_SUM_RELATIVE \
	1e-11 /* above two orders of up to 2^18 terms (2 n 2^-53), far below a changed term */

/* One row of one part: logits [token_count] of the tokens from first_token; input the reference's top tokens
 * (CAPTURE_SCORE_SCORES; unread in CAPTURE_SCORE_REFERENCE), scored the row's scored token. */
void test_capture_score_row(const float *logits, uint32_t token_count,
			    uint32_t first_token, uint32_t mode,
			    const uint32_t *input, uint32_t scored,
			    struct capture_score_row *out);
/* Whether a card's answer is the reference's: the sums within TEST_CAPTURE_SUM_RELATIVE (both not numbers, or
 * equal), every other byte equal. */
bool test_capture_score_same(const struct capture_score_row *card,
			     const struct capture_score_row *reference);
/* Whether two stretches hold the same bytes: the bits of floats, not their values. */
bool test_capture_same_bytes(const void *first, const void *second,
			     size_t byte_count);
/* A whole row of vocabulary_size finite logits: its compact row with scored the scored token, and its scores as a
 * candidate against a compact reference row. */
void test_capture_compact_whole(const float *logits, uint32_t vocabulary_size,
				uint32_t scored,
				struct capture_compact_position *out);
void test_capture_scores_whole(const float *logits, uint32_t vocabulary_size,
			       uint32_t scored,
			       const struct capture_compact_position *reference,
			       struct capture_score_position *out);

#endif
