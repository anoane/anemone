/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* sampler_logit_kinds.c: sampler_logit_kinds.h's rows. */
#include "sampler_logit_kinds.h"
#include "engine/library/sampling/sampler_shard_records.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include <math.h>

#define TIED_VALUES 16u
#define EQUAL_LOGIT 3.0f
#define NOT_A_NUMBER_EVERY 97u
#define MINUS_INFINITY_EVERY 89u
#define ZERO_KINDS 3u
#define TINY_LOGIT 1e-30f
#define BAND_SHARDS 4u
#define BAND_TOP 2000.0f
#define BAND_FLOOR (-1000.0f)
#define RAMP_STEP 1e-3f
#define OUTLIER_EVERY 1000u
#define OUTLIER_LOGIT 50.0f
#define UNIFORM_SPAN 20.0f
#define UNIFORM_LOW 10.0f
#define UNIFORM_BITS 24u
#define HASH_BITS 64u
#define RANK_STRIDE 48271u /* a prime: token to rank, one to one */
#define PEAK_STEP 1.1f
#define PEAK_NOISE 0.3f
#define PEAK_FLOOR (-32.0f)
#define TAIL_SLOPE 1.04f /* 1.5 ln 2, a doubling of the rank */
#define LONG_TAIL_SLOPE 0.83f /* 1.2 ln 2 */
#define STEP_TOKENS 40u
#define STEP_WIDTH 8u
#define FAR_BELOW (-14.0f)
#define HALVES_BEST 11u
#define HALVES_END 43u
#define HALF_LOGIT (-0.693147181f) /* ln 0.5 */
#define BELL_UNIFORMS 4u
#define BELL_SPAN 6.0f
#define BELL_STREAMS 100u /* past every kind's own stream */
#define LIST_SPREAD 4u /* a listed token every so many */
#define LIST_REST (-40.0f) /* a mass of 0 */

static float uniform(uint64_t stream, uint32_t token)
{
	return (float)(test_linear_hash(stream, token) >>
		       (HASH_BITS - UNIFORM_BITS)) /
	       (float)(1u << UNIFORM_BITS);
}

/* The base 2 logarithm of number, at least 1, a straight line between powers of two. */
static float doublings(uint32_t number)
{
	uint32_t whole = 0;
	while (number >> (whole + 1u) != 0)
		whole++;
	return (float)whole +
	       (float)(number - (1u << whole)) / (float)(1u << whole);
}

static float bell(uint32_t token)
{
	float sum = 0.0f;
	for (uint32_t draw = 0; draw < BELL_UNIFORMS; draw++)
		sum += uniform(BELL_STREAMS + draw, token);
	return BELL_SPAN * sum;
}

/* PEAKED: falling with the rank to a floor. */
static float peaked(uint32_t rank, float noise)
{
	const float falling = PEAK_NOISE * noise - PEAK_STEP * (float)rank;
	return falling > PEAK_FLOOR ? falling : PEAK_FLOOR;
}

/* count equal logits in the first shard, the rest without mass. */
static float listed(uint32_t token, uint32_t count)
{
	return token % LIST_SPREAD == 0 && token / LIST_SPREAD < count ?
		       0.0f :
		       LIST_REST;
}

float test_sampler_logit(enum test_sampler_logit_kind kind, uint32_t token,
			 uint32_t vocabulary)
{
	const uint32_t rank =
		(uint32_t)((uint64_t)token * RANK_STRIDE % vocabulary);
	const uint32_t step = rank / STEP_WIDTH;
	const float u = uniform(kind, token);
	const uint32_t turn = SAMPLER_THREADS * SAMPLER_TOKENS_PER_LOAD_VALUE;
	const uint32_t load_in_turn =
		token % turn / SAMPLER_TOKENS_PER_LOAD_VALUE;
	switch (kind) {
	case TEST_LOGITS_TIED:
		return (float)(test_linear_hash(kind, token) % TIED_VALUES);
	case TEST_LOGITS_EQUAL:
		return EQUAL_LOGIT;
	case TEST_LOGITS_HOLES:
		return token % NOT_A_NUMBER_EVERY == 0 ?
			       NAN :
		       token % MINUS_INFINITY_EVERY == 0 ?
			       -INFINITY :
			       UNIFORM_SPAN * u - UNIFORM_LOW;
	case TEST_LOGITS_ZEROS:
		return test_linear_hash(kind, token) % ZERO_KINDS == 0 ?
			       -0.0f :
		       test_linear_hash(kind, token) % ZERO_KINDS == 1 ?
			       0.0f :
			       TINY_LOGIT * u;
	case TEST_LOGITS_BANDS:
		return token < vocabulary / BAND_SHARDS ?
			       BAND_TOP - (float)load_in_turn :
			       BAND_FLOOR + u;
	case TEST_LOGITS_RAMP:
		return -RAMP_STEP * (float)token;
	case TEST_LOGITS_OUTLIERS:
		return token % OUTLIER_EVERY == 0 ? OUTLIER_LOGIT : u;
	case TEST_LOGITS_PEAKED:
		return peaked(rank, u);
	case TEST_LOGITS_TAIL:
		return -TAIL_SLOPE * doublings(rank + 1u);
	case TEST_LOGITS_LONG_TAIL:
		return -LONG_TAIL_SLOPE * doublings(rank + 1u);
	case TEST_LOGITS_STEPS:
		return rank < STEP_TOKENS ? -(float)step : FAR_BELOW;
	case TEST_LOGITS_HALVES:
		return rank < HALVES_BEST ? 0.0f :
		       rank < HALVES_END  ? HALF_LOGIT :
					    LIST_REST;
	case TEST_LOGITS_BELL:
		return bell(token);
	case TEST_LOGITS_LIST_FULL:
		return listed(token, SAMPLER_SHARD_NUCLEUS_MOST);
	case TEST_LOGITS_LIST_OVER:
		return listed(token, SAMPLER_SHARD_NUCLEUS_MOST + 1u);
	case TEST_LOGITS_RANDOM:
	case TEST_LOGIT_KINDS:
	default:
		return UNIFORM_SPAN * u - UNIFORM_LOW;
	}
}
