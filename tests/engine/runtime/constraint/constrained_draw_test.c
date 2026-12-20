/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * constrained_draw_test: the redo's draw (constrained_draw.h) on a small vocabulary of JSON's pieces, held to the
 * samplers' host reference (sampler_reference.h) over the tokens that fit, which the test finds one by one: greedy, the
 * race, and the race after top_k and top_p, at random logits, seeds and places of an answer. Where the token drawn over
 * the whole vocabulary fits, it is the token drawn here. Answers made of such draws alone are JSON of their schema. On
 * a vocabulary of the model's size, the draw that looks at most of it ends within its work (constrained_draw.h): with
 * a token under schemas as they come, without one under those made to cost the most.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "common/json.h"
#include "engine/library/sampling/sampler_reference.h"
#include "engine/runtime/constraint/constrained_draw.h"

#define CONTROL_TOKENS 2u /* the last: one that spells a digit, the end token */
#define ROUNDS 4000u
#define ANSWERS 200u
#define ANSWER_TOKENS 400u
#define END_FAVOURED_FROM \
	40u /* tokens of an answer; its closing tokens then score higher */
#define FAVOUR 12.0f
#define LOGIT_RANGE 16.0f
#define FAR_EVERY 4u /* rounds: the tokens that fit then lie FAR_BELOW */
#define FAR_BELOW 400.0f /* exp of it is 0 in float32 and in the card's race */
#define WIDE_TOKENS 129280u /* the model's vocabulary */
#define WIDE_TOKEN_BYTES 8u
#define WIDE_SCHEMA_BYTES 16384u
#define WIDE_TEMPERATURE \
	2.0f /* the most a request may ask: every token within reach */
#define WIDE_TOP_P 0.95f
#define WORK_PAST \
	2u /* times the most work: the token at hand is walked to its end */
#define MILLISECONDS 1000.0
#define RANDOM_MULTIPLIER 6364136223846793005ull /* Knuth's MMIX */
#define RANDOM_INCREMENT 1442695040888963407ull
#define RANDOM_SHIFT 33u
#define RANDOM_VALUES 2147483648.0f /* 2^31: those the shift leaves */

static const char *const pieces[] = {
	"{",	  "}",	  "[",	     "]",	"\"",	   ",",	      ":",
	" ",	  "\n",	  "1",	     "23",	"-",	   ".5",      "e",
	"true",	  "null", "\"a\"",   "\"a\":",	"\"b\": ", "\"red\"", "red",
	"a",	  "b",	  "\"}",     "}]",	"\"],",	   "\xC3",    "\xA9",
	"\\n",	  "\\\"", "```json", "Here is", "{\"a\":", "},{",     "0",
	"blue\"", "lue",  "7",	     "</s>"
};
#define TOKENS ((uint32_t)(sizeof(pieces) / sizeof(pieces[0])))

static const char *const schemas[] = {
	NULL, "true",
	"{\"properties\":{\"a\":{\"type\":\"integer\"},\"b\":{\"enum\":[\"red\",\"blue\"]}},\"required\":[\"a\",\"b\"],"
	"\"additionalProperties\":false}",
	"{\"type\":\"array\",\"items\":{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"string\"}]},\"maxItems\":9}"
};

static int failures;
static uint64_t random_state = 1u;

static void expect(bool condition, const char *name)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: constrained draw: %s\n", name);
		failures++;
	}
}

static float random_number(float below)
{
	random_state = random_state * RANDOM_MULTIPLIER + RANDOM_INCREMENT;
	return (float)(random_state >> RANDOM_SHIFT) / RANDOM_VALUES * below;
}

static uint32_t random_index(uint32_t count)
{
	return (uint32_t)random_number((float)count) % count;
}

static bool piece_bytes(const void *context, uint32_t token_id,
			const char **bytes_out, uint32_t *byte_count_out)
{
	(void)context;
	if (token_id >= TOKENS - CONTROL_TOKENS)
		return false;
	*bytes_out = pieces[token_id];
	*byte_count_out = (uint32_t)strlen(pieces[token_id]);
	return true;
}

static const struct constrained_vocabulary vocabulary = {
	.token_bytes = piece_bytes,
	.end_token_id = TOKENS - 1u
};

/* The reference's token of the logits among the tokens that fit (all of them: fits NULL), by the sampler's own order:
 * top_k, then top_p of those kept, then the race. */
static bool reference_allows(const struct constrained_draw *draw,
			     const bool *fits, uint32_t token)
{
	float logits[TOKENS], weights[TOKENS];
	uint32_t kept[TOKENS], threshold = 0;
	for (uint32_t index = 0; index < TOKENS; index++)
		logits[index] = fits == NULL || fits[index] ?
					draw->logits[index] :
					-INFINITY;
	const uint32_t largest = test_sampler_greedy(logits, TOKENS);
	if (!(draw->temperature > 0.0f))
		return token == largest;
	for (uint32_t index = 0; index < TOKENS; index++) {
		uint32_t before = 0;
		for (uint32_t other = 0; other < TOKENS; other++)
			before += logits[other] > logits[index] ||
						  (other < index &&
						   logits[other] ==
							   logits[index]) ?
					  1u :
					  0u;
		weights[index] = isinf(logits[index]) ||
						 (draw->top_k != 0 &&
						  before >= draw->top_k) ?
					 0.0f :
					 test_sampler_weight(logits[index],
							     logits[largest],
							     draw->temperature);
	}
	struct test_sampler_race race;
	uint32_t kept_count = 0;
	if (!test_sampler_threshold(weights, TOKENS, draw->top_p, &threshold))
		return false;
	kept_count = test_sampler_kept(weights, TOKENS,
				       threshold == 0 ? 1u : threshold, kept);
	test_sampler_race(weights, kept, kept_count, draw->seed, draw->position,
			  &race);
	return test_sampler_race_allows(&race, token);
}

/* A walk behind some tokens that fit, drawn at random. */
static void walk_somewhere(struct json_walk *walk, struct json_walk *next)
{
	json_walk_restart(walk);
	for (uint32_t tries = random_index(TOKENS); tries != 0; tries--) {
		const uint32_t token = random_index(TOKENS - CONTROL_TOKENS);
		if (constrained_token_fits(&vocabulary, walk, next, token))
			json_walk_copy(walk, next);
	}
}

static void test_draws(struct json_walk *walk, struct json_walk *next)
{
	static const float temperatures[] = { 0.0f, 1.0f, 0.2f, 1.7f };
	static const float shares[] = { 1.0f, 1.0f, 0.9f, 0.3f };
	static const uint32_t counts[] = { 0, 0, 0, 1u, 3u, 20u };
	uint32_t same_as_unmasked = 0;
	for (uint32_t round = 0; round < ROUNDS; round++) {
		float logits[TOKENS];
		bool fits[TOKENS];
		uint32_t fitting = 0, token = TOKENS, whole = TOKENS;
		walk_somewhere(walk, next);
		for (uint32_t index = 0; index < TOKENS; index++) {
			fits[index] = constrained_token_fits(&vocabulary, walk,
							     next, index);
			fitting += fits[index] ? 1u : 0u;
			logits[index] =
				random_number(LOGIT_RANGE) -
				(round % FAR_EVERY == 1u && fits[index] ?
					 FAR_BELOW :
					 0.0f);
		}
		const struct constrained_draw draw = {
			.logits = logits,
			.vocabulary_size = TOKENS,
			.temperature = temperatures[random_index(
				sizeof(temperatures) / sizeof(temperatures[0]))],
			.top_p = shares[random_index(sizeof(shares) /
						     sizeof(shares[0]))],
			.top_k = counts[random_index(sizeof(counts) /
						     sizeof(counts[0]))],
			.position = (int32_t)round,
			.seed = random_state
		};
		const result_status status = constrained_token_drawn(
			&draw, &vocabulary, walk, next, &token);
		expect(status ==
			       (fitting != 0 ? STATUS_OK : STATUS_UNSUPPORTED),
		       "a draw where a token fits");
		if (status != STATUS_OK) {
			expect(token == TOKENS, "a failed draw names no token");
			continue;
		}
		expect(token < TOKENS && fits[token],
		       "the token drawn is one that fits");
		expect(reference_allows(&draw, fits, token),
		       "the token drawn is the reference's over those that fit");
		for (uint32_t index = 0; index < TOKENS; index++)
			if (reference_allows(&draw, NULL, index))
				whole = index;
		if (draw.top_p == 1.0f && draw.top_k == 0 && whole < TOKENS &&
		    fits[whole]) {
			same_as_unmasked++;
			expect(token == whole ||
				       reference_allows(&draw, NULL, token),
			       "a token drawn over all that fits is drawn here");
		}
	}
	expect(same_as_unmasked != 0, "some unmasked draws fit");
}

static void test_answers(struct json_walk *walk, struct json_walk *next)
{
	uint32_t ended = 0;
	for (uint32_t answer = 0; answer < ANSWERS; answer++) {
		static char text[ANSWER_TOKENS * sizeof("Here is") + 1u];
		size_t length = 0;
		uint32_t token = 0;
		json_walk_restart(walk);
		for (uint32_t at = 0;
		     at < ANSWER_TOKENS && token != vocabulary.end_token_id;
		     at++) {
			float logits[TOKENS];
			for (uint32_t index = 0; index < TOKENS; index++)
				logits[index] = random_number(LOGIT_RANGE);
			for (const char *closing = "}]\"";
			     at >= END_FAVOURED_FROM && *closing != '\0';
			     closing++)
				for (uint32_t index = 0; index < TOKENS;
				     index++)
					logits[index] +=
						pieces[index][0] == *closing ||
								index ==
									vocabulary
										.end_token_id ?
							FAVOUR :
							0.0f;
			const struct constrained_draw draw = {
				.logits = logits,
				.vocabulary_size = TOKENS,
				.temperature = 1.0f,
				.top_p = 1.0f,
				.position = (int32_t)at,
				.seed = answer
			};
			if (constrained_token_drawn(&draw, &vocabulary, walk,
						    next,
						    &token) != STATUS_OK) {
				expect(false, "every place has a token");
				break;
			}
			json_walk_copy(walk, next);
			if (token != vocabulary.end_token_id) {
				const size_t count = strlen(pieces[token]);
				memcpy(text + length, pieces[token], count);
				length += count;
			}
		}
		if (token == vocabulary.end_token_id) {
			struct json_value value;
			ended++;
			expect(json_read_document(text, length, &value) ==
				       JSON_DOCUMENT_VALID,
			       "an answer of such draws is JSON");
		}
	}
	expect(ended != 0, "some answers end");
}

/* Words of WIDE_TOKEN_BYTES letters: all of them go on with a string. */
static bool wide_bytes(const void *context, uint32_t token_id,
		       const char **bytes_out, uint32_t *byte_count_out)
{
	static char word[WIDE_TOKEN_BYTES];
	(void)context;
	if (token_id + 1u >= WIDE_TOKENS)
		return false;
	for (uint32_t at = 0; at < WIDE_TOKEN_BYTES; at++) {
		word[at] = (char)('a' + token_id % ('z' - 'a' + 1u));
		token_id /= 'z' - 'a' + 1u;
	}
	*bytes_out = word;
	*byte_count_out = WIDE_TOKEN_BYTES;
	return true;
}

/* One draw behind levels times opening and then last. The schema: head, choices times piece with its index in place of
 * each %, tail. */
struct wide_case {
	const char *name, *head, *piece, *tail, *opening, *last;
	uint32_t choices, levels;
	result_status expected;
};

#define FOUR_DEEP "{\"anyOf\":[{\"anyOf\":[{\"anyOf\":[{\"anyOf\":["
#define FOUR_ENDS "]}]}]}]}"

static const struct wide_case wide_cases[] = {
	{ .name = "any JSON",
	  .head = "{",
	  .piece = "",
	  .tail = "}",
	  .opening = "[",
	  .last = "\"",
	  .levels = 1u },
	{ .name = "a thousand values of enum",
	  .head = "{\"enum\":[",
	  .piece = "\"aaaaaaaa%\"",
	  .tail = "]}",
	  .opening = "\"",
	  .last = "",
	  .choices = 1000u,
	  .levels = 1u },
	{ .name = "as many properties as an object may have",
	  .head = "{\"additionalProperties\":false,\"properties\":{",
	  .piece = "\"aaaaaaaa%\":{\"type\":\"string\"}",
	  .tail = "}}",
	  .opening = "{\"",
	  .last = "",
	  .choices = JSON_CONSTRAINT_MOST_PROPERTIES,
	  .levels = 1u },
	{ .name = "objects told apart by their last value",
	  .head = "{\"type\":\"array\",\"items\":{\"anyOf\":[",
	  .piece =
		  "{\"properties\":{\"reason\":{\"type\":\"string\"},\"action\":{\"const\":\"act%\"}},"
		  "\"required\":[\"reason\",\"action\"],\"additionalProperties\":false}",
	  .tail = "]}}",
	  .opening = "[{\"reason\":",
	  .last = "\"",
	  .choices = JSON_CONSTRAINT_MOST_PLACES,
	  .levels = 1u },
	{ .name = "every alternative again at each depth",
	  .head = "{\"anyOf\":[",
	  .piece =
		  "{\"type\":[\"array\",\"string\"],\"title\":\"%\",\"items\":{\"$ref\":\"#\"}}",
	  .tail = "]}",
	  .opening = "[",
	  .last = "\"",
	  .choices = JSON_CONSTRAINT_MOST_PLACES,
	  .levels = JSON_CONSTRAINT_MOST_DEPTH - 1u },
	{ .name = "every alternative, different at the first depth alone",
	  .head = "{\"anyOf\":[",
	  .piece =
		  "{\"type\":\"array\",\"title\":\"%\",\"items\":{\"$ref\":\"#/$defs/a\"}}",
	  .tail = "],\"$defs\":{\"a\":{\"type\":[\"array\",\"string\"],\"items\":{\"$ref\":\"#/$defs/a\"}}}}",
	  .opening = "[",
	  .last = "\"",
	  .choices = JSON_CONSTRAINT_MOST_PLACES,
	  .levels = JSON_CONSTRAINT_MOST_DEPTH - 1u },
	{ .name = "alternatives inside alternatives, where no token fits",
	  .head = "{\"anyOf\":[",
	  .piece = FOUR_DEEP FOUR_DEEP FOUR_DEEP
	  "{\"type\":\"array\",\"title\":\"%\",\"items\":{\"$ref\":\"#\"}}" FOUR_ENDS
		  FOUR_ENDS FOUR_ENDS,
	  .tail = "]}",
	  .opening = "[",
	  .last = "",
	  .choices = JSON_CONSTRAINT_MOST_PLACES,
	  .levels = 2u,
	  .expected = STATUS_UNSUPPORTED }
};

static void wide_draw(const struct wide_case *work)
{
	static const struct constrained_vocabulary wide = {
		.token_bytes = wide_bytes, .end_token_id = WIDE_TOKENS - 1u
	};
	char *const schema = malloc(WIDE_SCHEMA_BYTES);
	float *const logits = malloc(WIDE_TOKENS * sizeof(*logits));
	struct json_constraint *constraint = NULL;
	struct json_constraint_refusal refusal;
	struct json_walk *walk = NULL, *next = NULL;
	if (schema != NULL && logits != NULL) {
		size_t length = (size_t)snprintf(schema, WIDE_SCHEMA_BYTES,
						 "%s", work->head);
		for (uint32_t choice = 0; choice < work->choices; choice++) {
			if (choice != 0)
				schema[length++] = ',';
			for (const char *at = work->piece; *at != '\0'; at++)
				if (*at == '%')
					length += (size_t)snprintf(
						schema + length,
						WIDE_SCHEMA_BYTES - length,
						"%u", choice);
				else
					schema[length++] = *at;
		}
		length += (size_t)snprintf(schema + length,
					   WIDE_SCHEMA_BYTES - length, "%s",
					   work->tail);
		if (json_constraint_create(schema, length, &constraint,
					   &refusal) == STATUS_OK) {
			walk = json_walk_create(constraint);
			next = json_walk_create(constraint);
		}
		for (uint32_t token = 0; token < WIDE_TOKENS; token++)
			logits[token] = random_number(LOGIT_RANGE);
	}
	bool is_taken = walk != NULL && next != NULL;
	for (uint32_t level = 0; is_taken && level < work->levels; level++)
		is_taken = json_walk_bytes(walk, work->opening,
					   strlen(work->opening));
	is_taken = is_taken &&
		   json_walk_bytes(walk, work->last, strlen(work->last));
	expect(is_taken, work->name);
	if (is_taken) {
		const struct constrained_draw draw = {
			.logits = logits,
			.vocabulary_size = WIDE_TOKENS,
			.temperature = WIDE_TEMPERATURE,
			.top_p = WIDE_TOP_P,
			.seed = 1u
		};
		uint32_t token = WIDE_TOKENS;
		const uint64_t before = json_walk_work(next);
		const clock_t begun = clock();
		const result_status status = constrained_token_drawn(
			&draw, &wide, walk, next, &token);
		const uint64_t steps = json_walk_work(next) - before;
		printf("constrained draw: %s: work %llu, %.1f ms\n", work->name,
		       (unsigned long long)steps,
		       (double)(clock() - begun) * MILLISECONDS /
			       CLOCKS_PER_SEC);
		expect(status == work->expected &&
			       (token < WIDE_TOKENS) == (status == STATUS_OK),
		       work->name);
		expect(steps < (uint64_t)WORK_PAST * CONSTRAINED_DRAW_MOST_WORK,
		       "a draw's work is bounded");
	}
	json_walk_destroy(walk);
	json_walk_destroy(next);
	json_constraint_destroy(constraint);
	free(schema);
	free(logits);
}

static void test_work(void)
{
	for (size_t index = 0;
	     index < sizeof(wide_cases) / sizeof(wide_cases[0]); index++)
		wide_draw(&wide_cases[index]);
}

int main(void)
{
	for (size_t index = 0; index < sizeof(schemas) / sizeof(schemas[0]);
	     index++) {
		struct json_constraint *constraint = NULL;
		struct json_constraint_refusal refusal;
		const result_status status = json_constraint_create(
			schemas[index],
			schemas[index] == NULL ? 0 : strlen(schemas[index]),
			&constraint, &refusal);
		struct json_walk *const walk = status == STATUS_OK ?
						       json_walk_create(
							       constraint) :
						       NULL,
					*const next =
						status == STATUS_OK ?
							json_walk_create(
								constraint) :
							NULL;
		expect(walk != NULL && next != NULL, "a schema's walks");
		if (walk != NULL && next != NULL) {
			test_draws(walk, next);
			test_answers(walk, next);
		}
		json_walk_destroy(walk);
		json_walk_destroy(next);
		json_constraint_destroy(constraint);
	}
	test_work();
	if (failures != 0)
		return EXIT_FAILURE;
	printf("constrained draw: passed\n");
	return EXIT_SUCCESS;
}
