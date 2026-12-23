/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * sampler_logit_kinds.h: rows of logits made to break a sampler's top_k bound and, from PEAKED on, its nucleus, the
 * same on every machine (test support: no part of the engine). test_sampler_logit: the logit of a token of a row of
 * one kind:
 *   - RANDOM: uniform in [-10, 10). TIED: 16 values, tied by the thousands. EQUAL: one value.
 *   - HOLES: RANDOM with a not-a-number every 97 tokens and minus infinity every 89. ZEROS: -0, +0 and tiny positives.
 *   - BANDS: in the first quarter (the first shard of four), one value per sampler thread of a turn (SAMPLER_TURN),
 *     falling with the thread, so the k largest thread maxima hold about 32 (k - 1) keys of a quarter: the one pass
 *     falls back from k 33 on; the rest below every band.
 *   - RAMP: falling with the token. OUTLIERS: 50 every 1000 tokens, else uniform in [0, 1).
 *   - Ranks spread over the vocabulary: PEAKED falls by about 1 a rank; TAIL and LONG_TAIL as the 1.5th and the 1.2th
 *     power of the rank (weights at temperature 1); STEPS: the 40 best on five levels of eight equals, the rest far
 *     below. HALVES: 11 of the best, 32 of half their weight at temperature 1, the rest without mass: at top_p 0.5 and
 *     top_k 33 the best alone hold the target to the unit, at 34 they miss it by a quarter of a weight. BELL: a sum of
 *     four uniforms, a standard deviation of about 3.5.
 *   - LIST_FULL and LIST_OVER: 256 and 257 equal logits in the first shard of four, all others far below: as many as a
 *     card's nucleus list holds (SAMPLER_SHARD_NUCLEUS_MOST), and one more.
 */
#ifndef TEST_SAMPLER_LOGIT_KINDS_H
#define TEST_SAMPLER_LOGIT_KINDS_H

#include <stdint.h>

enum test_sampler_logit_kind {
	TEST_LOGITS_RANDOM,
	TEST_LOGITS_TIED,
	TEST_LOGITS_EQUAL,
	TEST_LOGITS_HOLES,
	TEST_LOGITS_ZEROS,
	TEST_LOGITS_BANDS,
	TEST_LOGITS_RAMP,
	TEST_LOGITS_OUTLIERS,
	TEST_LOGITS_PEAKED,
	TEST_LOGITS_TAIL,
	TEST_LOGITS_LONG_TAIL,
	TEST_LOGITS_STEPS,
	TEST_LOGITS_HALVES,
	TEST_LOGITS_BELL,
	TEST_LOGITS_LIST_FULL,
	TEST_LOGITS_LIST_OVER,
	TEST_LOGIT_KINDS
};

float test_sampler_logit(enum test_sampler_logit_kind kind, uint32_t token,
			 uint32_t vocabulary);

#endif
