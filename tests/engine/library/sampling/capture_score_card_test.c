/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * capture_score_card_test: kernel_capture_score on every card against capture_score_reference.h, in both modes, for
 * parts of the least tokens, a small one, a TP4 shard of the head and the whole head, at the vocabulary's start and
 * at a shard's offset, of 1, 3 and 8 rows. Each row's logits are steps of 2^-10 (ties at every rank), with a
 * maximum held twice, a run of equal logits across the 64th rank, signed zeros and logits whose exponentials
 * vanish; one case's rows hold a not-a-number and infinities. The input holds tokens inside and outside the part, the
 * scored tokens too. Every answer is the reference's (the sums within their tolerance, every other byte equal), every
 * row's logits behind its answer and the input are as put, and one logit changed in the top tokens makes the answer
 * another. Each refusal of the prepare function leaves the launch untouched.
 */
#include "engine/library/sampling/capture_score.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "capture_score_reference.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define WORK_BYTES (16u << 20u)
#define DEADLINE_SECONDS 600u
#define SHARD_TOKENS 32320u /* a TP4 shard of the 129,280-token head */
#define HEAD_TOKENS 129280u
#define SMALL_TOKENS 1024u
#define SHARD_OFFSET 96960u /* the fourth shard's first token */
#define STEP_SCALE (1.0f / 1024.0f) /* logits are whole multiples of 2^-10 */
#define STEP_RANGE 49152u /* logits from -24 to 24 */
#define STEP_HALF (STEP_RANGE >> 1u)
#define VANISHING (-1.0e30f)
#define TIED_RUN 9u /* equal logits across the 64th rank */
#define TIED_FIRST 58u
#define HELD_TWICE_GAP 7u
#define PLANT_STRIDE 97u
#define PLANT_PERIOD \
	5u /* one token in five of the input lies outside the part */
#define STREAM_LOGITS 0xC0FFEEull
#define STREAM_INPUT 0xBEEFull
#define CHANGE_LOGIT 1.0f
#define PARITY 2u /* even rows and odd rows plant differently */
#define NOT_FINITE_ROWS 3u

/* The planted logits after a row's first maximum, by their distance from it. */
enum plant {
	PLANT_ZERO = 1,
	PLANT_NEGATIVE_ZERO,
	PLANT_VANISHING,
	PLANT_NOT_A_NUMBER,
	PLANT_MINUS_INFINITY
};

/* The descriptions prepare refuses, each one change from a good one. */
enum refused {
	REFUSED_NO_ROWS,
	REFUSED_TOO_MANY_ROWS,
	REFUSED_TOO_FEW_TOKENS,
	REFUSED_TOKENS_NOT_ALIGNED,
	REFUSED_TOKENS_PAST_RANGE,
	REFUSED_MODE,
	REFUSED_RESERVED,
	REFUSED_INPUT_INSIDE_LOGITS,
	REFUSED_COUNT
};

static const uint32_t token_counts[] = { CAPTURE_SCORE_LEAST_TOKENS,
					 SMALL_TOKENS, SHARD_TOKENS,
					 HEAD_TOKENS };
static const uint32_t row_counts[] = { 1, 3, LINEAR_MAXIMUM_ROWS };
static const uint32_t modes[] = { CAPTURE_SCORE_SCORES,
				  CAPTURE_SCORE_REFERENCE };

/* Row r of a case: steps of 2^-10 from the hash, the planted ties, zeros and vanishing logits. */
static void row_made(float *logits, uint32_t tokens, uint32_t row,
		     bool is_finite)
{
	for (uint32_t token = 0; token < tokens; token++)
		logits[token] =
			(float)((int32_t)(test_linear_hash(STREAM_LOGITS + row,
							   token) %
					  STEP_RANGE) -
				(int32_t)STEP_HALF) *
			STEP_SCALE;
	const float top = (float)STEP_HALF * STEP_SCALE;
	const uint32_t first = (row * PLANT_STRIDE) % tokens;
	logits[first] = top;
	logits[(first + HELD_TWICE_GAP) % tokens] = top; /* the maximum twice */
	for (uint32_t place = 0; place < TIED_RUN && tokens > TIED_FIRST;
	     place++) /* equal logits around rank 64 */
		logits[(first + TIED_FIRST + place * HELD_TWICE_GAP) % tokens] =
			top - (float)TIED_FIRST * STEP_SCALE;
	logits[(first + PLANT_ZERO) % tokens] = 0.0f;
	logits[(first + PLANT_NEGATIVE_ZERO) % tokens] = -0.0f;
	logits[(first + PLANT_VANISHING) % tokens] = VANISHING;
	if (!is_finite) {
		logits[(first + PLANT_NOT_A_NUMBER) % tokens] = NAN;
		logits[(first + PLANT_MINUS_INFINITY) % tokens] = -INFINITY;
		logits[(first + HELD_TWICE_GAP + 1u) % tokens] =
			row % PARITY == 0 ? INFINITY : NAN;
	}
}

/* The input of a row: tokens of the part and, one in PLANT_PERIOD, of none; the scored token likewise. */
static void input_made(uint32_t *input, uint32_t *scored, uint32_t tokens,
		       uint32_t first_token, uint32_t row)
{
	for (uint32_t rank = 0; rank < CAPTURE_SCORE_TOP_K; rank++) {
		const uint64_t hash =
			test_linear_hash(STREAM_INPUT + row, rank);
		input[rank] = hash % PLANT_PERIOD == 0 ?
				      first_token + tokens +
					      (uint32_t)(hash % tokens) :
				      first_token + (uint32_t)(hash % tokens);
	}
	for (uint32_t rank = 1; rank < CAPTURE_SCORE_TOP_K; rank++)
		for (uint32_t other = 0; other < rank; other++)
			input[rank] =
				input[rank] == input[other] ?
					UINT32_MAX - rank :
					input[rank]; /* distinct, as a reference's */
	*scored = row % PARITY == 0 ?
			  input[row % CAPTURE_SCORE_TOP_K] :
			  first_token + (row * PLANT_STRIDE) % tokens;
}

/* One case: the rows and input put, the launch run, every answer held to the reference's. */
static void case_run(struct test_linear_card *card, uint32_t kernel,
		     uint32_t tokens, uint32_t first_token, uint32_t rows,
		     uint32_t mode, bool is_finite, bool changes_word)
{
	test_linear_context("card %" PRIu32 ": %" PRIu32 " tokens from %" PRIu32
			    ", %" PRIu32 " rows, mode %" PRIu32 "%s%s",
			    card->card_index, tokens, first_token, rows, mode,
			    is_finite ? "" : ", not finite",
			    changes_word ? ", one logit changed" : "");
	float *const logits = malloc((size_t)rows * tokens * sizeof(float));
	uint32_t input[LINEAR_MAXIMUM_ROWS][CAPTURE_SCORE_TOP_K];
	struct capture_score_description description = { .first_token =
								 first_token,
							 .token_count = tokens,
							 .row_count = rows,
							 .mode = mode };
	if (logits == NULL) {
		test_linear_expect(false, "memory for the rows");
		return;
	}
	test_linear_card_clear(card);
	description.logits = test_linear_card_work(
		card, (uint64_t)rows * tokens * sizeof(float));
	description.input = test_linear_card_work(card, sizeof(input));
	for (uint32_t row = 0; row < rows; row++) {
		row_made(logits + (size_t)row * tokens, tokens, row, is_finite);
		input_made(input[row], &description.scored[row], tokens,
			   first_token, row);
	}
	struct capture_score_row expected[LINEAR_MAXIMUM_ROWS];
	for (uint32_t row = 0; row < rows; row++)
		test_capture_score_row(logits + (size_t)row * tokens, tokens,
				       first_token, mode, input[row],
				       description.scored[row], &expected[row]);
	if (changes_word) {
		/* row 0's first chosen (or first input) token in the part, raised on the card only */
		const uint32_t token = mode == CAPTURE_SCORE_REFERENCE ?
					       expected[0].ids[0] :
				       input[0][1] - first_token < tokens ?
					       input[0][1] - first_token :
					       expected[0].argmax;
		logits[token] += CHANGE_LOGIT;
	}
	struct kernel_launch launch = { 0 };
	const bool ran =
		test_linear_card_has_room(card) &&
		test_linear_card_put(card, description.logits, 0, logits,
				     (uint64_t)rows * tokens * sizeof(float)) &&
		test_linear_card_put(card, description.input, 0, input,
				     sizeof(input)) &&
		test_linear_expect_status(
			capture_score_prepare_entry(&description,
						    card->arena_byte_count,
						    kernel, &launch),
			STATUS_OK, "prepare the capture scorer") &&
		test_linear_card_load(card) &&
		test_linear_card_run(card, &launch, 1) &&
		test_linear_card_fetch(card);
	for (uint32_t row = 0; ran && row < rows; row++) {
		struct capture_score_row answer;
		const uint64_t row_bytes = (uint64_t)tokens * sizeof(float);
		(void)test_linear_card_get(card, description.logits,
					   row * row_bytes, &answer,
					   sizeof(answer));
		const bool same =
			test_capture_score_same(&answer, &expected[row]);
		if (changes_word && row == 0)
			test_linear_expect(
				!same, "a changed logit changes the answer");
		else if (!same)
			test_linear_fail("row %" PRIu32
					 ": the answer is not the reference's "
					 "(argmax %" PRIu32 "/%" PRIu32
					 ", chosen %" PRIu32 "/%" PRIu32
					 ", sum %.17g/%.17g, tail %.17g/%.17g)",
					 row, answer.argmax,
					 expected[row].argmax, answer.chosen,
					 expected[row].chosen, answer.sum,
					 expected[row].sum, answer.tail_sum,
					 expected[row].tail_sum);
		(void)test_linear_card_expect_bytes(
			card, description.logits,
			row * row_bytes + CAPTURE_SCORE_ROW_BYTES,
			(const unsigned char *)(logits + (size_t)row * tokens) +
				CAPTURE_SCORE_ROW_BYTES,
			row_bytes - CAPTURE_SCORE_ROW_BYTES,
			"the row's logits behind its answer as put");
	}
	if (ran)
		(void)test_linear_card_expect_untouched(card, description.input,
							"the input as put");
	free(logits);
}

/* Each refusal of the prepare function, the launch untouched. */
static void refusals(struct test_linear_card *card, uint32_t kernel)
{
	test_linear_context("card %" PRIu32 ": refusals", card->card_index);
	test_linear_card_clear(card);
	const struct capture_score_description good = {
		.logits = test_linear_card_work(card, (uint64_t)SMALL_TOKENS *
							      sizeof(float)),
		.input = test_linear_card_work(card, CAPTURE_SCORE_INPUT_BYTES),
		.token_count = SMALL_TOKENS,
		.row_count = 1,
		.mode = CAPTURE_SCORE_SCORES
	};
	struct capture_score_description bad[REFUSED_COUNT];
	for (uint32_t index = 0; index < REFUSED_COUNT; index++)
		bad[index] = good;
	bad[REFUSED_NO_ROWS].row_count = 0;
	bad[REFUSED_TOO_MANY_ROWS].row_count = LINEAR_MAXIMUM_ROWS + 1u;
	bad[REFUSED_TOO_FEW_TOKENS].token_count =
		CAPTURE_SCORE_LEAST_TOKENS - 1u;
	bad[REFUSED_TOKENS_NOT_ALIGNED].token_count = SMALL_TOKENS - 1u;
	bad[REFUSED_TOKENS_PAST_RANGE].first_token = UINT32_MAX - 1u;
	bad[REFUSED_MODE].mode = CAPTURE_SCORE_REFERENCE + 1u;
	bad[REFUSED_RESERVED].reserved_zero = 1;
	bad[REFUSED_INPUT_INSIDE_LOGITS].input = good.logits;
	struct kernel_launch launch = { 0 }, untouched = { 0 };
	for (uint32_t index = 0; index < REFUSED_COUNT; index++) {
		test_linear_expect_status(
			capture_score_prepare_entry(&bad[index],
						    card->arena_byte_count,
						    kernel, &launch),
			STATUS_INVALID_ARGUMENT, "a description refused");
		test_linear_expect(memcmp(&launch, &untouched,
					  sizeof(launch)) == 0,
				   "the launch untouched");
	}
	test_linear_expect_status(
		capture_score_prepare_entry(&good, card->arena_byte_count,
					    BACKEND_NO_KERNEL, &launch),
		STATUS_INVALID_ARGUMENT, "a kernel not prepared");
	test_linear_expect_status(
		capture_score_prepare_entry(NULL, card->arena_byte_count,
					    kernel, &launch),
		STATUS_INVALID_ARGUMENT, "no description");
	struct capture_score_description reference = good;
	reference.mode = CAPTURE_SCORE_REFERENCE;
	reference.input = good.logits; /* unread in the reference */
	test_linear_expect_status(
		capture_score_prepare_entry(&reference, card->arena_byte_count,
					    kernel, &launch),
		STATUS_OK, "the reference reads no input");
}

int main(void)
{
	(void)alarm(DEADLINE_SECONDS);
	uint32_t cards = 0;
	if (!test_linear_expect_status(backend_cuda_value.card_count(&cards),
				       STATUS_OK, "GPU count"))
		return EXIT_FAILURE;
	for (uint32_t index = 0; index < cards; index++) {
		struct test_linear_card card = { 0 };
		uint32_t kernel = BACKEND_NO_KERNEL;
		if (test_linear_card_open(&card, index, WORK_BYTES, 0) &&
		    test_linear_expect_status(
			    backend_cuda_value.kernel_prepare(
				    card.card, KERNEL_FILE_CAPTURE_SCORE,
				    KERNEL_CAPTURE_SCORE,
				    CAPTURE_SCORE_ARGUMENT_BYTES, &kernel),
			    STATUS_OK, "the capture scorer")) {
			for (size_t size = 0;
			     size <
			     sizeof(token_counts) / sizeof(token_counts[0]);
			     size++)
				for (size_t rows = 0;
				     rows <
				     sizeof(row_counts) / sizeof(row_counts[0]);
				     rows++)
					for (size_t mode = 0;
					     mode <
					     sizeof(modes) / sizeof(modes[0]);
					     mode++) {
						const uint32_t tokens =
							token_counts[size];
						case_run(
							&card, kernel, tokens,
							tokens == SHARD_TOKENS ?
								SHARD_OFFSET :
								0,
							row_counts[rows],
							modes[mode], true,
							false);
					}
			for (size_t mode = 0;
			     mode < sizeof(modes) / sizeof(modes[0]); mode++) {
				case_run(&card, kernel, SMALL_TOKENS, 0,
					 NOT_FINITE_ROWS, modes[mode], false,
					 false);
				case_run(&card, kernel, SHARD_TOKENS,
					 SHARD_OFFSET, 1, modes[mode], true,
					 true);
			}
			refusals(&card, kernel);
		}
		test_linear_card_close(&card);
	}
	(void)printf("capture scorer CUDA gate: %d failures\n",
		     test_linear_failures());
	return test_linear_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
