/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * constrained_draw.h: the token a row draws among those its answer's constraint allows, on the host from the row's
 * logits: what takes the place of a drawn token that does not fit (json_constraint.h).
 *
 * Contract:
 *   - The token is the sampler's (sampler_records.h) over the allowed tokens alone, as if every other's logit were
 *     below all: at temperature 0 the first largest logit; else the keyed race, after top_k and top_p of the allowed
 *     tokens. With neither cut, a token drawn over all that is allowed is the one drawn here too. The race is taken in
 *     logarithms (x_t - log -log u_t), which has the card's order and no underflow where every allowed token lies far
 *     below the largest; two scores within float32's error of each other may come in either order.
 *   - Tokens are asked for in the order of their scores, so the walk sees few: those before the first that fits. Only
 *     top_p and top_k look at more, down to MASS_RANGE below the largest allowed logit, whose mass is 0. A token whose
 *     first two bytes may not come where the walk stands is left out before any order.
 *   - The caller waits, so the work is bounded: past CONSTRAINED_DRAW_MOST_WORK (json_walk_work) no more tokens are
 *     looked at. top_p and top_k are then taken of the allowed tokens found until there, the most likely ones, and a
 *     draw that has found none gives none. Only a schema with dozens of alternatives open at once comes there.
 *   - A vocabulary's token_bytes gives an ordinary token's bytes; false for a control token or an id without text,
 *     which no constraint allows. The end token is allowed where the walk is complete.
 */
#ifndef CONSTRAINED_DRAW_H
#define CONSTRAINED_DRAW_H

#include <stdbool.h>
#include <stdint.h>

#include "common/status.h"
#include "engine/runtime/constraint/json_constraint.h"

#define CONSTRAINED_DRAW_MOST_WORK \
	33554432u /* 2^25: about a tenth of a second */

struct constrained_vocabulary {
	bool (*token_bytes)(const void *context, uint32_t token_id,
			    const char **bytes_out, uint32_t *byte_count_out);
	const void *context;
	uint32_t end_token_id;
};

struct constrained_draw {
	const float *logits; /* [vocabulary_size] */
	uint32_t vocabulary_size;
	float temperature, top_p;
	uint32_t top_k;
	int32_t position;
	uint64_t seed;
};

/* Whether the token may come where the walk stands; next: another walk of the constraint, with the token taken then
 * (as walk stands for the end token), and anything else when it may not. */
MUST_CHECK bool
constrained_token_fits(const struct constrained_vocabulary *vocabulary,
		       const struct json_walk *walk, struct json_walk *next,
		       uint32_t token_id);
/* next: as constrained_token_fits leaves it for the token drawn. STATUS_UNSUPPORTED: no token fits, as in a vocabulary
 * without some byte's token, or none is found before the work is at its end; STATUS_OUT_OF_MEMORY. */
MUST_CHECK result_status
constrained_token_drawn(const struct constrained_draw *draw,
			const struct constrained_vocabulary *vocabulary,
			const struct json_walk *walk, struct json_walk *next,
			uint32_t *token_out);

#endif
