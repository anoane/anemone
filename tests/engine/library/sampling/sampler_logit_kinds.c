/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* sampler_logit_kinds.c: sampler_logit_kinds.h's rows. */
#include "sampler_logit_kinds.h"
#include "engine/library/sampling/sampler_records.h"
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

static float uniform(uint64_t stream, uint32_t token)
{
	return (float)(test_linear_hash(stream, token) >>
		       (HASH_BITS - UNIFORM_BITS)) /
	       (float)(1u << UNIFORM_BITS);
}

float test_sampler_logit(enum test_sampler_logit_kind kind, uint32_t token,
			 uint32_t vocabulary)
{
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
	case TEST_LOGITS_RANDOM:
	case TEST_LOGIT_KINDS:
	default:
		return UNIFORM_SPAN * u - UNIFORM_LOW;
	}
}
