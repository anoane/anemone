/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* constrained_draw.c: the sampler's draw over the tokens a constraint allows (constrained_draw.h), by a heap of the
 * vocabulary's scores. */
#include "engine/runtime/constraint/constrained_draw.h"

#include <math.h>
#include <stdlib.h>

#include "common/hooks.h"
#include "engine/formats/digest/pack_digest.h"
#include "engine/library/sampling/sampler_records.h"

#define MASS_RANGE 23.0 /* exp(-23) 2^32 rounds to 0 */
#define HALF 0.5
#define HEAP_CHILDREN 2u
#define BYTE_VALUES 256u
#define SET_BITS 64u
/* first bytes that may come, up to which the second ones are walked too: behind a value or at one's beginning few may,
 * inside a string nearly every one */
#define BEGINNINGS_MOST 32u
/* first bytes that may come, past which every token is taken: inside a string 147 of the 256 may, and nearly every
 * token begins with one */
#define BEGINNINGS_NEARLY_ALL 128u
#define BEGINNINGS_MOST_WORK          \
	(CONSTRAINED_DRAW_MOST_WORK / \
	 16u) /* past it every byte passes for one that may come */

struct score_heap {
	double *scores; /* [vocabulary]: by token */
	uint32_t *tokens; /* [count]: the next one first */
	uint32_t count;
	uint64_t work_end; /* json_walk_work of next past which no more tokens are tried */
};

/* Higher first, the lowest token among equals. */
static bool comes_before(const double *scores, uint32_t first, uint32_t second)
{
	return scores[first] > scores[second] ||
	       (first < second && scores[first] == scores[second]);
}

static void sifted_down(struct score_heap *heap, uint32_t at)
{
	const uint32_t token = heap->tokens[at];
	for (uint32_t child = HEAP_CHILDREN * at + 1u; child < heap->count;
	     child = HEAP_CHILDREN * at + 1u) {
		child += child + 1u < heap->count &&
					 comes_before(heap->scores,
						      heap->tokens[child + 1u],
						      heap->tokens[child]) ?
				 1u :
				 0u;
		if (!comes_before(heap->scores, heap->tokens[child], token))
			break;
		heap->tokens[at] = heap->tokens[child];
		at = child;
	}
	heap->tokens[at] = token;
}

static void heap_made(struct score_heap *heap)
{
	for (uint32_t at = heap->count / HEAP_CHILDREN; at-- > 0;)
		sifted_down(heap, at);
}

static uint32_t heap_next(struct score_heap *heap)
{
	const uint32_t token = heap->tokens[0];
	heap->tokens[0] = heap->tokens[--heap->count];
	if (heap->count != 0)
		sifted_down(heap, 0);
	return token;
}

/* -log -log u_t, u_t of sampler_records.h. */
static double race_term(const struct constrained_draw *draw, uint32_t token)
{
	const uint64_t key = (uint64_t)(uint32_t)draw->position
				     << SAMPLER_POSITION_SHIFT |
			     token;
	const uint64_t hash =
		pack_digest_term(pack_digest_mix(draw->seed), key);
	return -log(-log(((double)(hash >> SAMPLER_UNIFORM_SHIFT) + HALF) *
			 (double)SAMPLER_UNIFORM_SCALE));
}

bool constrained_token_fits(const struct constrained_vocabulary *vocabulary,
			    const struct json_walk *walk,
			    struct json_walk *next, uint32_t token_id)
{
	const char *bytes = NULL;
	uint32_t byte_count = 0;
	json_walk_copy(next, walk);
	return token_id == vocabulary->end_token_id ?
		       json_walk_is_complete(walk) :
		       vocabulary->token_bytes(vocabulary->context, token_id,
					       &bytes, &byte_count) &&
			       json_walk_bytes(next, bytes, byte_count);
}

/* The next token of the heap that fits; false: none does, or the work is at its end. */
static bool fitting_token(struct score_heap *heap,
			  const struct constrained_vocabulary *vocabulary,
			  const struct json_walk *walk, struct json_walk *next,
			  uint32_t *token_out)
{
	while (heap->count != 0 && json_walk_work(next) < heap->work_end) {
		const uint32_t token = heap_next(heap);
		if (constrained_token_fits(vocabulary, walk, next, token)) {
			*token_out = token;
			return true;
		}
	}
	return false;
}

/* The race after top_k and top_p of the allowed tokens: those kept, in the order of their logits, behind the heap's.
 * Where the work ends first, the least likely ones are missing. */
static bool cut_and_drawn(const struct constrained_draw *draw, double inverse,
			  struct score_heap *heap,
			  const struct constrained_vocabulary *vocabulary,
			  const struct json_walk *walk, struct json_walk *next,
			  uint32_t *kept, uint32_t *token_out)
{
	uint32_t count = 0, token = 0;
	double total = 0.0;
	while ((draw->top_k == 0 || count < draw->top_k) &&
	       fitting_token(heap, vocabulary, walk, next, &token) &&
	       (count == 0 ||
		(heap->scores[kept[0]] - heap->scores[token]) * inverse <
			MASS_RANGE)) {
		kept[count++] = token;
		total += exp((heap->scores[token] - heap->scores[kept[0]]) *
			     inverse);
	}
	if (count == 0)
		return false;
	double mass = 0.0, best = 0.0;
	for (uint32_t index = 0; index < count; index++) {
		const double below =
			(heap->scores[kept[index]] - heap->scores[kept[0]]) *
			inverse;
		const double score = below + race_term(draw, kept[index]);
		/* top_p's last token, and those of its very weight */
		if (index != 0 && mass >= (double)draw->top_p * total &&
		    heap->scores[kept[index]] < heap->scores[kept[index - 1u]])
			break;
		if (index == 0 || score > best ||
		    (score == best && kept[index] < *token_out)) {
			best = score;
			*token_out = kept[index];
		}
		mass += exp(below);
	}
	return constrained_token_fits(vocabulary, walk, next, *token_out);
}

struct byte_set {
	uint64_t bits[BYTE_VALUES / SET_BITS];
};

static bool set_holds(const struct byte_set *set, unsigned char byte)
{
	return (set->bits[byte / SET_BITS] >> byte % SET_BITS & 1u) != 0;
}

/* The bytes that may come where the walk stands, behind the byte first where it is not NULL; their count. */
static uint32_t bytes_found(const struct json_walk *walk,
			    struct json_walk *next, const unsigned char *first,
			    uint64_t work_end, struct byte_set *set)
{
	uint32_t count = 0;
	for (uint32_t value = 0; value < BYTE_VALUES; value++) {
		const unsigned char byte = (unsigned char)value;
		bool may_come = json_walk_work(next) >= work_end;
		if (!may_come) {
			json_walk_copy(next, walk);
			may_come = (first == NULL ||
				    json_walk_bytes(next, first, 1u)) &&
				   json_walk_bytes(next, &byte, 1u);
		}
		set->bits[value / SET_BITS] |= (uint64_t)may_come
					       << value % SET_BITS;
		count += may_come ? 1u : 0u;
	}
	return count;
}

/* The heap's tokens: the end token and those whose first two bytes may come, for no other fits. A walk of each would
 * cost many times as much: where a value begins or has ended, nearly none of the vocabulary does. */
static void candidates_found(struct score_heap *heap, uint32_t vocabulary_size,
			     const struct constrained_vocabulary *vocabulary,
			     const struct json_walk *walk,
			     struct json_walk *next)
{
	const uint64_t work_end = json_walk_work(next) + BEGINNINGS_MOST_WORK;
	struct byte_set first = { { 0 } }, second[BYTE_VALUES] = { { { 0 } } };
	const uint32_t beginnings =
		bytes_found(walk, next, NULL, work_end, &first);
	const bool has_second = beginnings <= BEGINNINGS_MOST;
	for (uint32_t value = 0; has_second && value < BYTE_VALUES; value++) {
		const unsigned char byte = (unsigned char)value;
		if (set_holds(&first, byte))
			(void)bytes_found(walk, next, &byte, work_end,
					  &second[value]);
	}
	heap->count = 0;
	for (uint32_t token = 0; token < vocabulary_size; token++) {
		const char *bytes = NULL;
		uint32_t byte_count = 0;
		if (beginnings > BEGINNINGS_NEARLY_ALL ||
		    token == vocabulary->end_token_id ||
		    (vocabulary->token_bytes(vocabulary->context, token, &bytes,
					     &byte_count) &&
		     set_holds(&first, (unsigned char)bytes[0]) &&
		     (!has_second || byte_count == 1u ||
		      set_holds(&second[(unsigned char)bytes[0]],
				(unsigned char)bytes[1]))))
			heap->tokens[heap->count++] = token;
	}
}

result_status
constrained_token_drawn(const struct constrained_draw *draw,
			const struct constrained_vocabulary *vocabulary,
			const struct json_walk *walk, struct json_walk *next,
			uint32_t *token_out)
{
	const uint32_t count = draw->vocabulary_size;
	const bool is_greedy = !(draw->temperature > 0.0f),
		   is_cut = !is_greedy &&
			    (draw->top_k != 0 || draw->top_p < 1.0f);
	const double inverse = 1.0 / (double)fmaxf(draw->temperature,
						   SAMPLER_TEMPERATURE_FLOOR);
	struct score_heap heap = { .scores = calloc(count, sizeof(double)),
				   .tokens = calloc(count, sizeof(uint32_t)),
				   .work_end = json_walk_work(next) +
					       CONSTRAINED_DRAW_MOST_WORK };
	uint32_t *const kept = is_cut ? calloc(count, sizeof(*kept)) :
					heap.tokens;
	result_status status = STATUS_OUT_OF_MEMORY;
	if (!FAULT_POINT(constrained_draw_memory) && heap.scores != NULL &&
	    heap.tokens != NULL && kept != NULL) {
		candidates_found(&heap, count, vocabulary, walk, next);
		for (uint32_t index = 0; index < heap.count; index++) {
			const uint32_t token = heap.tokens[index];
			const double logit = isnan(draw->logits[token]) ?
						     -INFINITY :
						     draw->logits[token];
			heap.scores[token] =
				is_greedy || is_cut ?
					logit :
					logit * inverse +
						race_term(draw, token);
		}
		heap_made(&heap);
		const bool is_drawn =
			is_cut ? cut_and_drawn(draw, inverse, &heap, vocabulary,
					       walk, next, kept, token_out) :
				 fitting_token(&heap, vocabulary, walk, next,
					       token_out);
		status = is_drawn ? STATUS_OK : STATUS_UNSUPPORTED;
	}
	if (is_cut)
		free(kept);
	free(heap.scores);
	free(heap.tokens);
	return status;
}
