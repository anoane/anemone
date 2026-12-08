/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * cli_capture_score_test: cli_capture_score.h against golden_score.py's arithmetic written straight from whole rows in
 * double (capture_score_reference.h: no parts, no reductions). Rows of 1,200 tokens (steps of 2^-10 with ties, a
 * maximum held twice) are cut into one, two, three and four parts (one of 7 tokens), each reduced by
 * capture_score_reference.h as a card reduces it; the compact rows the parts combine into are the whole rows' (IDs
 * equal, numbers within TOLERANCE), and so are a candidate's scores against them (the KL over the top 64 and the tail
 * bucket, the NLL of the scored token, logsumexp, top 1). A compact file reads back as written, and each of
 * read_compact's refusals is one: magic, top_k, positions, vocabulary, size, an ID outside the vocabulary or
 * repeated, an order broken, a probability or a tail out of range, a mass not 1; kept positions are the first. The
 * combines refuse a logit that is not finite, parts that do not tile the vocabulary and, for scores, a candidate with
 * no mass outside the reference's top tokens. A scores file holds its arrays where its contract says.
 */
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/cli/cli_capture_score.h"
#include "engine/library/sampling/capture_score_reference.h"

#define VOCABULARY 1200u
#define ROWS 4u
#define MOST_PARTS 4u
#define STEP_SCALE (1.0f / 1024.0f)
#define STEP_RANGE 12288u /* logits from -6 to 6 */
#define STEP_HALF (STEP_RANGE >> 1u)
#define CANDIDATE_RANGE \
	257u /* the candidate: the row moved by up to 128 steps */
#define CANDIDATE_HALF (CANDIDATE_RANGE / 2u)
#define HELD_TWICE_GAP 11u
#define VANISHING (-1.0e30f)
#define TOLERANCE 1e-12
#define HASH_FIRST 0x9E3779B97F4A7C15ull
#define HASH_SECOND 0xBF58476D1CE4E5B9ull
#define HASH_SHIFT 31u
#define TOO_LARGE 1.0
#define TAIL_FACTOR 2.0
#define SCORES_LOGSUMEXP_FIELD 2u /* divergence, nll, logsumexp */
#define FILE_TOP_K_OFFSET 12u /* the header's top_k word */
#define FILE_POSITIONS_OFFSET 16u
#define FILE_VOCABULARY_OFFSET 20u
#define MAGIC_BYTES 8u

/* The spoilt compact files, one change each from a good one. */
enum spoil {
	SPOIL_MAGIC,
	SPOIL_TOP_K,
	SPOIL_POSITIONS,
	SPOIL_VOCABULARY,
	SPOIL_ID_OUTSIDE,
	SPOIL_ID_REPEATED,
	SPOIL_ORDER,
	SPOIL_PROBABILITY,
	SPOIL_TAIL,
	SPOIL_MASS,
	SPOIL_COUNT
};

static int failures;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

static uint64_t hash(uint64_t stream, uint64_t position)
{
	uint64_t value = (stream + position) * HASH_FIRST;
	value = (value ^ (value >> HASH_SHIFT)) * HASH_SECOND;
	return value ^ (value >> HASH_SHIFT);
}

static void row_made(float *logits, uint32_t row)
{
	for (uint32_t token = 0; token < VOCABULARY; token++)
		logits[token] =
			(float)((int32_t)(hash(row, token) % STEP_RANGE) -
				(int32_t)STEP_HALF) *
			STEP_SCALE;
	logits[row] = (float)STEP_HALF * STEP_SCALE;
	logits[row + HELD_TWICE_GAP] = logits[row];
}

static bool near(double first, double second)
{
	return fabs(first - second) <= TOLERANCE * (1.0 + fabs(second));
}

/* The parts of a cut of the vocabulary, each row reduced as a card reduces it. */
static uint32_t parts_made(const float *row, uint32_t cut, uint32_t mode,
			   const uint32_t *input, uint32_t scored,
			   struct capture_score_row *rows,
			   struct capture_score_part *parts)
{
	static const uint32_t bounds[MOST_PARTS][MOST_PARTS + 1u] = {
		{ 0, VOCABULARY },
		{ 0, 500, VOCABULARY },
		{ 0, 7, 600, VOCABULARY },
		{ 0, 300, 600, 900, VOCABULARY }
	};
	for (uint32_t part = 0; part <= cut; part++) {
		const uint32_t first = bounds[cut][part],
			       count = bounds[cut][part + 1u] - first;
		test_capture_score_row(row + first, count, first, mode, input,
				       scored, &rows[part]);
		parts[part] = (struct capture_score_part){ first, count,
							   &rows[part] };
	}
	return cut + 1u;
}

static void test_combines(void)
{
	static float rows[ROWS][VOCABULARY], candidates[ROWS][VOCABULARY];
	for (uint32_t row = 0; row < ROWS; row++) {
		row_made(rows[row], row);
		for (uint32_t token = 0; token < VOCABULARY; token++)
			candidates[row][token] =
				rows[row][token] +
				(float)((int32_t)(hash(ROWS + row, token) %
						  CANDIDATE_RANGE) -
					(int32_t)CANDIDATE_HALF) *
					STEP_SCALE;
	}
	for (uint32_t row = 0; row < ROWS; row++) {
		const uint32_t scored =
			(row * HELD_TWICE_GAP + 1u) % VOCABULARY;
		struct capture_compact_position whole, combined;
		struct capture_score_position whole_score, score;
		test_capture_compact_whole(rows[row], VOCABULARY, scored,
					   &whole);
		uint32_t input[CAPTURE_SCORE_TOP_K];
		for (uint32_t rank = 0; rank < CAPTURE_SCORE_TOP_K; rank++)
			input[rank] = (uint32_t)whole.top_ids[rank];
		test_capture_scores_whole(candidates[row], VOCABULARY, scored,
					  &whole, &whole_score);
		for (uint32_t cut = 0; cut < MOST_PARTS; cut++) {
			struct capture_score_row reduced[MOST_PARTS];
			struct capture_score_part parts[MOST_PARTS];
			struct capture_score_landed landed;
			uint32_t count = parts_made(rows[row], cut,
						    CAPTURE_SCORE_REFERENCE,
						    input, scored, reduced,
						    parts);
			expect(capture_compact_combined(
				       parts, count, VOCABULARY, scored,
				       &combined, &landed) == NULL,
			       "a compact row combines");
			bool same =
				memcmp(combined.top_ids, whole.top_ids,
				       sizeof(whole.top_ids)) == 0 &&
				near(combined.logsumexp, whole.logsumexp) &&
				near(combined.scored_logprob,
				     whole.scored_logprob) &&
				combined.top1_margin == whole.top1_margin &&
				near(combined.tail_logprob, whole.tail_logprob);
			for (uint32_t rank = 0; rank < CAPTURE_SCORE_TOP_K;
			     rank++)
				same = same && near(combined.top_logprobs[rank],
						    whole.top_logprobs[rank]);
			expect(same,
			       "the parts' compact row is the whole row's");
			expect(landed.top1 == (uint32_t)whole.top_ids[0] &&
				       landed.non_finite == 0,
			       "its top 1 is the first largest logit");
			count = parts_made(candidates[row], cut,
					   CAPTURE_SCORE_SCORES, input, scored,
					   reduced, parts);
			expect(capture_scores_combined(parts, count, VOCABULARY,
						       scored, &whole, &score,
						       &landed) == NULL,
			       "scores combine");
			expect(near(score.divergence, whole_score.divergence) &&
				       near(score.nll, whole_score.nll) &&
				       near(score.logsumexp,
					    whole_score.logsumexp) &&
				       score.top1 == whole_score.top1 &&
				       score.reference_top1 ==
					       whole_score.reference_top1,
			       "the parts' scores are the whole row's");
		}
	}
}

static void test_combine_refusals(void)
{
	static float row[VOCABULARY];
	struct capture_compact_position whole, combined;
	struct capture_score_position score;
	struct capture_score_row reduced[MOST_PARTS];
	struct capture_score_part parts[MOST_PARTS];
	struct capture_score_landed landed;
	uint32_t input[CAPTURE_SCORE_TOP_K];
	row_made(row, 0);
	test_capture_compact_whole(row, VOCABULARY, 0, &whole);
	for (uint32_t rank = 0; rank < CAPTURE_SCORE_TOP_K; rank++)
		input[rank] = (uint32_t)whole.top_ids[rank];
	row[1] = NAN;
	uint32_t count = parts_made(row, 1, CAPTURE_SCORE_REFERENCE, input, 0,
				    reduced, parts);
	expect(capture_compact_combined(parts, count, VOCABULARY, 0, &combined,
					&landed) != NULL &&
		       landed.non_finite == 1,
	       "a logit that is not finite is refused, and counted");
	row_made(row, 0);
	count = parts_made(row, MOST_PARTS - 1u, CAPTURE_SCORE_REFERENCE, input,
			   0, reduced, parts);
	parts[1].first_token++;
	expect(capture_compact_combined(parts, count, VOCABULARY, 0, &combined,
					&landed) != NULL,
	       "parts that do not tile the vocabulary are refused");
	parts[1].first_token--;
	expect(capture_compact_combined(parts, count - 1u, VOCABULARY, 0,
					&combined, &landed) != NULL,
	       "parts that miss the vocabulary's end are refused");
	for (uint32_t token = 0; token < VOCABULARY; token++) {
		bool inside = false;
		for (uint32_t rank = 0; rank < CAPTURE_SCORE_TOP_K; rank++)
			inside = inside || input[rank] == token;
		row[token] = inside ? row[token] : VANISHING;
	}
	count = parts_made(row, 1, CAPTURE_SCORE_SCORES, input, 0, reduced,
			   parts);
	expect(capture_scores_combined(parts, count, VOCABULARY, 0, &whole,
				       &score, &landed) != NULL,
	       "a candidate with no mass outside the reference's top tokens is refused");
}

/* A compact file of the rows, read back; each refusal of the reader. */
static void test_files(void)
{
	static float row[VOCABULARY];
	struct capture_compact_position positions[ROWS], back[ROWS];
	for (uint32_t index = 0; index < ROWS; index++) {
		row_made(row, index);
		test_capture_compact_whole(row, VOCABULARY, index,
					   &positions[index]);
	}
	size_t count = 0;
	unsigned char *const bytes =
		capture_compact_file(positions, ROWS, VOCABULARY, &count);
	expect(bytes != NULL &&
		       count == capture_compact_bytes(ROWS, VOCABULARY),
	       "a compact file of its size");
	if (bytes == NULL)
		return;
	expect(capture_compact_read(bytes, count, ROWS, VOCABULARY, ROWS,
				    back) == NULL &&
		       test_capture_same_bytes(back, positions, sizeof(back)),
	       "a compact file reads back as written");
	memset(back, 0, sizeof(back));
	expect(capture_compact_read(bytes, count, ROWS, VOCABULARY, 1, back) ==
			       NULL &&
		       test_capture_same_bytes(&back[0], &positions[0],
					       sizeof(back[0])) &&
		       back[1].top_ids[0] == 0,
	       "the kept positions are the first");
	unsigned char *const spoilt = malloc(count);
	const size_t ids_at = CAPTURE_FILE_HEADER_BYTES,
		     logprobs_at = ids_at + (size_t)ROWS * CAPTURE_SCORE_TOP_K *
						    sizeof(int32_t),
		     tails_at = count - ROWS * sizeof(double);
	const int32_t outside = (int32_t)VOCABULARY,
		      repeated = positions[0].top_ids[0];
	const double positive = TOO_LARGE, not_a_number = (double)NAN,
		     certain = 0.0,
		     doubled = positions[0].tail_logprob + log(TAIL_FACTOR);
	const uint32_t wrong = ROWS + 1u;
	static const char *const reasons[SPOIL_COUNT] = {
		"magic",	 "top_k",	  "positions", "vocabulary",
		"an ID outside", "a repeated ID", "an order",  "a probability",
		"a tail",	 "a mass"
	};
	/* where each spoil writes, what and how many bytes */
	const struct {
		size_t at;
		const void *value;
		size_t count;
	} spoils[SPOIL_COUNT] = {
		[SPOIL_MAGIC] = { 0, &wrong, sizeof(wrong) },
		[SPOIL_TOP_K] = { FILE_TOP_K_OFFSET, &wrong, sizeof(wrong) },
		[SPOIL_POSITIONS] = { FILE_POSITIONS_OFFSET, &wrong,
				      sizeof(wrong) },
		[SPOIL_VOCABULARY] = { FILE_VOCABULARY_OFFSET, &wrong,
				       sizeof(wrong) },
		[SPOIL_ID_OUTSIDE] = { ids_at, &outside, sizeof(outside) },
		[SPOIL_ID_REPEATED] = { ids_at + sizeof(int32_t), &repeated,
					sizeof(repeated) },
		/* the last top token's probability 1: above the one before it */
		[SPOIL_ORDER] = { logprobs_at + (CAPTURE_SCORE_TOP_K - 1u) *
							sizeof(double),
				  &certain, sizeof(certain) },
		[SPOIL_PROBABILITY] = { logprobs_at, &positive,
					sizeof(positive) },
		[SPOIL_TAIL] = { tails_at, &not_a_number,
				 sizeof(not_a_number) },
		[SPOIL_MASS] = { tails_at, &doubled, sizeof(doubled) }
	};
	for (uint32_t spoil = 0; spoilt != NULL && spoil < SPOIL_COUNT;
	     spoil++) {
		memcpy(spoilt, bytes, count);
		memcpy(spoilt + spoils[spoil].at, spoils[spoil].value,
		       spoils[spoil].count);
		if (capture_compact_read(spoilt, count, ROWS, VOCABULARY, ROWS,
					 back) == NULL) {
			(void)fprintf(stderr, "FAILED: %s is not refused\n",
				      reasons[spoil]);
			failures++;
		}
	}
	expect(capture_compact_read(bytes, count - 1u, ROWS, VOCABULARY, ROWS,
				    back) != NULL,
	       "a size that is not the header's is refused");
	expect(capture_compact_read(bytes, MAGIC_BYTES, ROWS, VOCABULARY, ROWS,
				    back) != NULL,
	       "a file shorter than its header is refused");
	free(spoilt);
	free(bytes);
	struct capture_score_position scores[ROWS];
	for (uint32_t index = 0; index < ROWS; index++)
		scores[index] = (struct capture_score_position){
			.divergence = (double)index,
			.nll = (double)(ROWS + index),
			.logsumexp = (double)(MOST_PARTS * ROWS + index),
			.top1 = index,
			.reference_top1 = ROWS + index
		};
	unsigned char *const scores_bytes =
		capture_scores_file(scores, ROWS, VOCABULARY, &count);
	double third = 0.0;
	int32_t last = 0;
	if (scores_bytes != NULL) {
		memcpy(&third,
		       scores_bytes + CAPTURE_FILE_HEADER_BYTES +
			       (SCORES_LOGSUMEXP_FIELD * ROWS + 1u) *
				       sizeof(double),
		       sizeof(third));
		memcpy(&last, scores_bytes + count - sizeof(int32_t),
		       sizeof(last));
	}
	expect(scores_bytes != NULL && count == capture_scores_bytes(ROWS) &&
		       memcmp(scores_bytes, "ANEMSCOR", MAGIC_BYTES) == 0 &&
		       third == scores[1].logsumexp &&
		       last == (int32_t)scores[ROWS - 1u].reference_top1,
	       "a scores file holds its arrays in their order");
	free(scores_bytes);
}

int main(void)
{
	test_combines();
	test_combine_refusals();
	test_files();
	(void)printf("cli_capture_score: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
