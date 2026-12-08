/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * capture_score_reference.c: the capture scorer on the host. Contract: capture_score_reference.h.
 */
#include "capture_score_reference.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Whether logit a at token a_token comes before logit b at b_token: the larger number, then the lower token. */
static bool before(float a, uint32_t a_token, float b, uint32_t b_token)
{
	if (isnan(a) || isnan(b))
		return !isnan(a) || (isnan(b) && a_token < b_token);
	return a > b || (a == b && a_token < b_token);
}

bool test_capture_same_bytes(const void *first, const void *second,
			     size_t byte_count)
{
	return memcmp(first, second, byte_count) == 0;
}

static bool within(double card, double reference)
{
	return (isnan(card) && isnan(reference)) || card == reference ||
	       fabs(card - reference) <=
		       TEST_CAPTURE_SUM_RELATIVE * fabs(reference);
}

void test_capture_score_row(const float *logits, uint32_t token_count,
			    uint32_t first_token, uint32_t mode,
			    const uint32_t *input, uint32_t scored,
			    struct capture_score_row *out)
{
	const bool is_reference = mode == CAPTURE_SCORE_REFERENCE;
	bool *const excluded = calloc(token_count, sizeof(bool));
	*out = (struct capture_score_row){ 0 };
	for (uint32_t token = 0; token < token_count; token++) {
		out->non_finite += isfinite(logits[token]) ? 0u : 1u;
		if (token == 0 || before(logits[token], token,
					 logits[out->argmax], out->argmax))
			out->argmax = token;
	}
	out->maximum = logits[out->argmax];
	/* the chosen: insertion into the ranked list, top CAPTURE_SCORE_TOP_K kept */
	out->chosen = is_reference ? (token_count < CAPTURE_SCORE_TOP_K ?
					      token_count :
					      CAPTURE_SCORE_TOP_K) :
				     0;
	uint32_t held = 0;
	for (uint32_t token = 0; is_reference && token < token_count; token++) {
		uint32_t place = held < out->chosen ? held : out->chosen;
		while (place > 0 && before(logits[token], token,
					   logits[out->ids[place - 1u]],
					   out->ids[place - 1u]))
			place--;
		if (place >= out->chosen)
			continue;
		const uint32_t moved =
			(held < out->chosen ? held : out->chosen - 1u) - place;
		memmove(&out->ids[place + 1u], &out->ids[place],
			moved * sizeof(uint32_t));
		out->ids[place] = token;
		held += held < out->chosen ? 1u : 0u;
	}
	for (uint32_t rank = 0; rank < out->chosen; rank++) {
		out->logits[rank] = logits[out->ids[rank]];
		if (excluded != NULL)
			excluded[out->ids[rank]] = true;
	}
	for (uint32_t rank = 0; !is_reference && rank < CAPTURE_SCORE_TOP_K;
	     rank++) {
		const uint32_t token = input[rank];
		if (token < first_token || token - first_token >= token_count)
			continue;
		out->logits[rank] = logits[token - first_token];
		if (excluded != NULL)
			excluded[token - first_token] = true;
	}
	if (scored >= first_token && scored - first_token < token_count)
		out->logits[CAPTURE_SCORE_SCORED] =
			logits[scored - first_token];
	for (uint32_t token = 0; token < token_count; token++) {
		const double term =
			exp((double)logits[token] - (double)out->maximum);
		out->sum += term;
		out->tail_sum += excluded != NULL && excluded[token] ? 0.0 :
								       term;
	}
	free(excluded);
}

bool test_capture_score_same(const struct capture_score_row *card,
			     const struct capture_score_row *reference)
{
	struct capture_score_row card_rest = *card, reference_rest = *reference;
	card_rest.sum = reference_rest.sum = 0.0;
	card_rest.tail_sum = reference_rest.tail_sum = 0.0;
	return within(card->sum, reference->sum) &&
	       within(card->tail_sum, reference->tail_sum) &&
	       test_capture_same_bytes(&card_rest, &reference_rest,
				       sizeof(card_rest));
}

/* M and log S of a whole row. */
static void whole_normalized(const float *logits, uint32_t count,
			     double *largest_out, double *log_sum_out)
{
	double largest = (double)logits[0], sum = 0.0;
	for (uint32_t token = 0; token < count; token++)
		largest = (double)logits[token] > largest ?
				  (double)logits[token] :
				  largest;
	for (uint32_t token = 0; token < count; token++)
		sum += exp((double)logits[token] - largest);
	*largest_out = largest;
	*log_sum_out = sum > 0.0 ? log(sum) : -HUGE_VAL;
}

static uint32_t whole_top_k(uint32_t vocabulary_size)
{
	return vocabulary_size < CAPTURE_SCORE_TOP_K ? vocabulary_size :
						       CAPTURE_SCORE_TOP_K;
}

void test_capture_compact_whole(const float *logits, uint32_t vocabulary_size,
				uint32_t scored,
				struct capture_compact_position *out)
{
	const uint32_t top_k = whole_top_k(vocabulary_size);
	double largest = 0.0, log_sum = 0.0, tail = 0.0;
	whole_normalized(logits, vocabulary_size, &largest, &log_sum);
	*out = (struct capture_compact_position){ 0 };
	/* rank r: the first token in the order among those after rank r - 1's */
	for (uint32_t rank = 0; rank < top_k; rank++) {
		const uint32_t previous =
			rank == 0 ? 0 : (uint32_t)out->top_ids[rank - 1u];
		uint32_t best = vocabulary_size;
		for (uint32_t token = 0; token < vocabulary_size; token++)
			if ((rank == 0 || before(logits[previous], previous,
						 logits[token], token)) &&
			    (best == vocabulary_size ||
			     before(logits[token], token, logits[best], best)))
				best = token;
		out->top_ids[rank] = (int32_t)best;
		out->top_logprobs[rank] =
			((double)logits[best] - largest) - log_sum;
	}
	const uint32_t last = (uint32_t)out->top_ids[top_k - 1u];
	for (uint32_t token = 0; token < vocabulary_size; token++)
		tail += before(logits[last], last, logits[token], token) ?
				exp((double)logits[token] - largest) :
				0.0;
	out->logsumexp = largest + log_sum;
	out->scored_logprob = ((double)logits[scored] - largest) - log_sum;
	out->top1_margin = top_k > 1u ?
				   (double)logits[out->top_ids[0]] -
					   (double)logits[out->top_ids[1]] :
				   HUGE_VAL;
	out->tail_logprob = tail > 0.0 ? log(tail) - log_sum : -HUGE_VAL;
}

void test_capture_scores_whole(const float *logits, uint32_t vocabulary_size,
			       uint32_t scored,
			       const struct capture_compact_position *reference,
			       struct capture_score_position *out)
{
	const uint32_t top_k = whole_top_k(vocabulary_size);
	double largest = 0.0, log_sum = 0.0, divergence = 0.0, outside = 0.0;
	uint32_t top1 = 0;
	whole_normalized(logits, vocabulary_size, &largest, &log_sum);
	for (uint32_t rank = 0; rank < top_k; rank++) {
		const double golden = reference->top_logprobs[rank];
		divergence +=
			exp(golden) *
			(golden -
			 (((double)logits[reference->top_ids[rank]] - largest) -
			  log_sum));
	}
	for (uint32_t token = 0; token < vocabulary_size; token++) {
		bool inside = false;
		for (uint32_t rank = 0; rank < top_k; rank++)
			inside = inside ||
				 (uint32_t)reference->top_ids[rank] == token;
		outside += inside ? 0.0 : exp((double)logits[token] - largest);
		top1 = before(logits[token], token, logits[top1], top1) ?
			       token :
			       top1;
	}
	const double golden_tail = reference->tail_logprob,
		     candidate_tail = outside > 0.0 ? log(outside) - log_sum :
						      -HUGE_VAL;
	divergence +=
		isfinite(golden_tail) ?
			exp(golden_tail) * (golden_tail - candidate_tail) :
			0.0;
	*out = (struct capture_score_position){
		.divergence = divergence,
		.nll = -(((double)logits[scored] - largest) - log_sum),
		.logsumexp = largest + log_sum,
		.top1 = top1,
		.reference_top1 = (uint32_t)reference->top_ids[0]
	};
}
