/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* engine_constraint_test: answers held to a constraint (struct answer_constraint), over the serving fixture.
 *   - The model copies its prompt, an object with faults in it, so most of what it draws (and the n-gram draft
 *     proposes) fits and some does not: at the answer's first token, inside a draft round, behind the whole value. The
 *     answer expected is worked out here token by token (the drawn one where it fits, else the greatest logit among
 *     those that do, the lowest token on this model), so it holds for every path: one slot and several, with and
 *     without a pipeline, drafts, rounds in several steps, a decode lane, a pool that pauses, behind a reasoning part.
 *   - Each path gives that answer and as many tokens drawn again as the expected one; the state on the card is the
 *     prompt's bytes and then the answer's, whichever rows ran first; beside other sessions some rows run again, and
 *     those sessions' tokens are the ones they draw alone.
 *   - On an engine that keeps a row's logits only on request (row_logits_on_flag) likewise: the first row whose token
 *     does not fit runs again, but not the prompt's last, nor one on the path without a pipeline or drafts.
 *   - A model that hardly draws a fitting token: the engine ends the answer with STATUS_UNSUPPORTED after the tokens
 *     drawn again it allows.
 *   - A row whose drawn token has a logit, and the tokens that fit none (their part of the vocabulary from a card at
 *     fault): no token of it goes out, and the engine fails.
 *   - An answer a limit cuts, a cancel, and the commands refused: forced, past its end token, an end token not the
 *     model's, no logits. */
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "engine/runtime/constraint/constrained_draw.h"
#include "engine/runtime/constraint/json_constraint.h"
#include "engine/runtime/scheduler/front_end_seam.h"
#include "engine/runtime/speculation/draft_policy.h"
#include "support/serving_fixture.h"
#include "support/stats_tables.h"
#include "support/test_geometry.h"

#define CONTEXT_TOKENS 512u
#define SLOTS 3u
#define PIPELINE_DEPTH 4u
#define DRAFTS 3u
#define LANE_BESIDE 2u /* the lane's steps while a prompt's is in flight */
#define MOST_ANSWER 256u
#define ANSWER_LIMIT 200u
#define CUT_LIMIT 9u
#define CANCEL_AFTER 5u
#define POLL_MILLISECONDS 10000
#define TURN_MILLISECONDS 10
#define GRANULE_BYTES (2ull << 20u)
#define AHEAD_TOKENS 32u
#define POOL_GRANULES 24u /* three prompts with their growth, not three whole answers */
#define GROWTH_TOKENS 64u
#define STEP_NS 1000000ull
#define CONTEXT_TEXT_BYTES 96u
#define BYTE_BITS_MASK 0xffu
/* longer than an answer can get with every token drawn again: 64 redraws and one in 8 of its tokens */
#define TEN_LETTERS "aaaaaaaaaa"
#define THIRTY_LETTERS TEN_LETTERS TEN_LETTERS TEN_LETTERS
#define ONE_TEXT THIRTY_LETTERS THIRTY_LETTERS THIRTY_LETTERS THIRTY_LETTERS
#define EVEN_CHANCE 2u
#define FLAG_TURN 2u /* a path's first turn with row_logits_on_flag */
#define PATH_TURNS \
	4u /* a path's: with and without a reasoning part, with and without row_logits_on_flag */
/* others_from: from there both draw ANSWER_LIMIT random bytes without an end token */
#define LONG_FROM 21u
#define WALKS 2u /* an answer_constraint's: where it stands, and the next */

/* 'x' is no beginning of an object; "2x", "trie" and ",," stand where they cannot. What follows the object is the
 * prompt's own beginning again. */
static const char faulty[] =
	"x{\"a\": 1, \"b\": [1, 2x, 3], \"c\": trie, \"d\": \"two\",, \"e\": {\"f\": null}}";
static const char ordinary[] =
	"the other sessions copy this line of words and say it again and again. ";
#define PROMPT ((uint32_t)sizeof(faulty) - 1u)

enum path {
	ALONE,
	ALONE_DRAFTS,
	BESIDE,
	BESIDE_PIPELINE,
	BESIDE_DRAFTS,
	BESIDE_PIPELINE_DRAFTS,
	BESIDE_POOL,
	BESIDE_LANE,
	BESIDE_LANE_DRAFTS,
	ALONE_ROUND_STEPS,
	BESIDE_LANE_ROUND_STEPS,
	PATHS
};
static const struct path_shape {
	const char *name;
	uint32_t slots, depth, drafts;
	bool has_pool;
	uint32_t lane;
	uint32_t round_steps; /* 0: the drafts are looked up; else the device's, a round in so many steps */
} shapes[PATHS] = {
	[ALONE] = { "one slot", 1, 1, 0, false },
	[ALONE_DRAFTS] = { "one slot, drafts", 1, 1, DRAFTS, false },
	[BESIDE] = { "three slots", SLOTS, 1, 0, false },
	[BESIDE_PIPELINE] = { "three slots, a pipeline", SLOTS, PIPELINE_DEPTH,
			      0, false },
	[BESIDE_DRAFTS] = { "three slots, drafts", SLOTS, 1, DRAFTS, false },
	[BESIDE_PIPELINE_DRAFTS] = { "three slots, a pipeline, drafts", SLOTS,
				     PIPELINE_DEPTH, DRAFTS, false },
	[BESIDE_POOL] = { "three slots, a pipeline, a growing pool", SLOTS,
			  PIPELINE_DEPTH, 0, true },
	[BESIDE_LANE] = { "three slots, a lane", SLOTS, PIPELINE_DEPTH, 0,
			  false, LANE_BESIDE },
	[BESIDE_LANE_DRAFTS] = { "three slots, a lane, drafts", SLOTS,
				 PIPELINE_DEPTH, DRAFTS, false, LANE_BESIDE },
	[ALONE_ROUND_STEPS] = { "one slot, rounds in steps", 1, PIPELINE_DEPTH,
				TEST_MODEL_DRAFT_BLOCK, false, 0,
				DRAFT_ROUND_STEPS },
	[BESIDE_LANE_ROUND_STEPS] = { "three slots, a lane, rounds in steps",
				      SLOTS, PIPELINE_DEPTH,
				      TEST_MODEL_DRAFT_BLOCK, false,
				      LANE_BESIDE, DRAFT_ROUND_STEPS },
};

struct answer {
	uint32_t tokens[MOST_ANSWER], count, kind;
	/* of its final event: the status, the session's tokens, and the granules its slot holds then */
	uint32_t status, held;
	uint64_t granules;
	uint32_t others_drawn; /* the tokens of the other sessions until then */
};

static int failures = 0;
static char context_text[CONTEXT_TEXT_BYTES];
static const uint32_t no_script[] = { TEST_SERVING_END_TOKEN };
static const uint32_t *const scripts[] = { no_script };
static struct json_constraint *object;
static struct json_walk *walks[WALKS];
/* where in the ordinary line the others' prompts begin, a slot further each */
static uint32_t others_from;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: %s: %s\n", context_text, what);
		failures++;
	}
}

static bool byte_of_token(const void *context, uint32_t token_id,
			  const char **bytes_out, uint32_t *byte_count_out)
{
	static char bytes[TEST_SERVING_REASONING_END_TOKEN];
	(void)context;
	if (token_id >= TEST_SERVING_REASONING_END_TOKEN)
		return false;
	bytes[token_id] = (char)token_id;
	*bytes_out = &bytes[token_id];
	*byte_count_out = 1;
	return true;
}

static const struct constrained_vocabulary vocabulary = {
	.token_bytes = byte_of_token,
	.end_token_id = TEST_SERVING_END_TOKEN
};

/* The answer's bytes are the prompt's copy, a token that does not fit replaced by the lowest that does. The state a
 * token is copied from is the prompt and then the answer itself. */
static uint32_t answer_expected(bool is_reasoning, struct answer *answer)
{
	uint32_t text[PROMPT + MOST_ANSWER], redraws = 0;
	struct json_walk *walk = walks[0], *next = walks[1];
	json_walk_restart(walk);
	for (uint32_t index = 0; index < PROMPT; index++)
		text[index] = (unsigned char)faulty[index];
	*answer = (struct answer){ .kind = GENERATION_EVENT_FINISHED_AT_LIMIT };
	while (answer->count < ANSWER_LIMIT &&
	       answer->kind == GENERATION_EVENT_FINISHED_AT_LIMIT) {
		uint32_t token = text[answer->count];
		if (is_reasoning) {
			is_reasoning = token != (unsigned char)faulty[0];
		} else if (constrained_token_fits(&vocabulary, walk, next,
						  token)) {
			struct json_walk *const taken = next;
			next = walk;
			walk = taken;
		} else {
			redraws++;
			for (token = 0; token < TEST_SERVING_VOCABULARY &&
					!constrained_token_fits(
						&vocabulary, walk, next, token);
			     token++)
				continue;
			struct json_walk *const taken = next;
			next = walk;
			walk = taken;
		}
		if (token == TEST_SERVING_END_TOKEN)
			answer->kind = GENERATION_EVENT_FINISHED_AT_END_TOKEN;
		text[PROMPT + answer->count] = token & BYTE_BITS_MASK;
		answer->tokens[answer->count++] = token;
	}
	return redraws;
}

static struct engine_stats counters(struct inference_engine *engine)
{
	static struct test_stats_tables tables;
	struct engine_stats stats = { TEST_STATS_TABLES(tables) };
	expect(engine_stats_counters(engine, &stats) == STATUS_OK,
	       "the statistics");
	return stats;
}

/* The front end's part of a growing pool: an idle slot's room for a paused command. */
static void wanted_room_made(struct inference_engine *engine, uint32_t slots)
{
	uint32_t wanted = 0, tokens = 0;
	if (!engine_pool_wanted(engine, &wanted, &tokens))
		return;
	for (uint32_t slot = 0;
	     slot < slots &&
	     engine_session_room(engine, wanted, tokens) == ENGINE_ROOM_RECLAIM;
	     slot++)
		if (slot != wanted &&
		    engine_session_drop(engine, slot) == STATUS_OK)
			continue;
}

/* Slot 0's command, constrained, and the other slots' of the ordinary line, run to their ends. */
static void commands_run(struct inference_engine *engine,
			 struct answer_constraint *constraint, uint32_t slots,
			 uint32_t limit, uint32_t cancel_after,
			 struct answer *answers)
{
	static uint32_t prompts[SLOTS][PROMPT];
	int descriptor = -1;
	expect(engine_event_descriptor(engine, &descriptor) == STATUS_OK,
	       "an event descriptor");
	for (uint32_t turn = slots; turn > 0; turn--) {
		const uint32_t slot = turn - 1u;
		for (uint32_t index = 0; index < PROMPT; index++)
			prompts[slot][index] =
				(unsigned char)(slot == 0 ?
							faulty[index] :
							ordinary[(index + slot +
								  others_from) %
								 (sizeof(ordinary) -
								  1u)]);
		const struct generation_command_record command = {
			.new_token_ids = prompts[slot],
			.session_slot = slot,
			.new_token_count = PROMPT,
			.generated_token_limit = slot == 0 ? limit :
							     ANSWER_LIMIT,
			.sampler_top_p = 1.0f,
			.request_tag = slot + 1u,
			.constraint = slot == 0 ? constraint : NULL
		};
		answers[slot] = (struct answer){ 0 };
		expect(engine_submit(engine, &command) == STATUS_OK,
		       "a command is admitted");
	}
	uint32_t quiet = 0;
	for (uint32_t left = slots; left != 0; quiet++) {
		struct pollfd poll_entry = { descriptor, POLLIN, 0 };
		struct generation_event event = { 0 };
		bool is_available = false;
		wanted_room_made(engine, slots);
		const int ready = poll(&poll_entry, 1, TURN_MILLISECONDS);
		if (quiet == POLL_MILLISECONDS / TURN_MILLISECONDS ||
		    (ready == 1 &&
		     engine_next_event(engine, &event, &is_available) !=
			     STATUS_OK)) {
			expect(false, "the commands go on");
			return;
		}
		if (!is_available || event.request_tag == 0 ||
		    event.request_tag > slots)
			continue;
		quiet = 0;
		struct answer *const own = &answers[event.request_tag - 1u];
		if (event.event_kind == GENERATION_EVENT_TOKEN) {
			if (own->count < MOST_ANSWER)
				own->tokens[own->count++] = event.token_id;
			if (event.request_tag == 1u &&
			    own->count == cancel_after)
				expect(engine_cancel(engine, 0) == STATUS_OK,
				       "the cancel");
		} else {
			own->kind = event.event_kind;
			own->status = event.status;
			own->held = event.session_token_count;
			own->granules =
				test_serving_pool_holds(event.request_tag - 1u);
			for (uint32_t slot = 0; slot < slots; slot++)
				own->others_drawn +=
					&answers[slot] == own ?
						0u :
						answers[slot].count;
			left--;
		}
	}
}

static bool answers_equal(const struct answer *one, const struct answer *other,
			  uint32_t count)
{
	return one->count >= count && other->count >= count &&
	       memcmp(one->tokens, other->tokens,
		      count * sizeof(one->tokens[0])) == 0;
}

static struct answer_constraint constraint_made(bool is_reasoning)
{
	json_walk_restart(walks[0]);
	return (struct answer_constraint){ .vocabulary = &vocabulary,
					   .walk = walks[0],
					   .next = walks[1],
					   .reasoning_end_token =
						   (unsigned char)faulty[0],
					   .is_reasoning = is_reasoning };
}

/* A draft as likely right as wrong at every depth and confidence: the rounds are cut into steps. */
static struct draft_policy_record even_policy(void)
{
	struct draft_policy_record rate;
	draft_policy_default(&rate);
	rate.depth_policy = DRAFT_DEPTH_RATE;
	for (uint32_t mode = 0; mode < DRAFT_SAMPLING_MODES; mode++)
		for (uint32_t position = 0;
		     position < DRAFT_CALIBRATION_POSITIONS; position++)
			for (uint32_t bin = 0; bin < DRAFT_CONFIDENCE_BINS;
			     bin++)
				rate.acceptance[mode][position][bin] =
					DRAFT_PROBABILITY_SCALE / EVEN_CHANCE;
	return rate;
}

/* Every setting of the fixture a shape changes is set again: the ones of the open before it last. */
static struct inference_engine *engine_opened(const struct path_shape *shape,
					      uint32_t prompt)
{
	struct inference_engine *engine = NULL;
	static struct draft_policy_record rate; /* the next opens read it */
	rate = even_policy();
	test_serving_set_engine(shape->slots, shape->depth,
				TEST_SERVING_MOST_ROWS, shape->drafts);
	test_serving_set_function_model(true, prompt);
	test_serving_set_pool(shape->has_pool ? GRANULE_BYTES : 0,
			      POOL_GRANULES * GRANULE_BYTES, AHEAD_TOKENS);
	test_serving_set_pool_growth(shape->has_pool ? GROWTH_TOKENS : 0);
	test_serving_set_lane(shape->lane);
	test_serving_set_device_draft(shape->round_steps != 0,
				      TEST_MODEL_DRAFT_BLOCK);
	test_serving_set_round_steps(shape->round_steps);
	test_serving_set_draft_policy(shape->round_steps != 0 ? &rate : NULL,
				      0);
	expect(test_serving_open(CONTEXT_TOKENS, scripts, 1, &engine) ==
		       STATUS_OK,
	       "an engine");
	if (engine != NULL)
		test_serving_set_step_delay(shape->slots > 1u ? STEP_NS : 0);
	return engine;
}

static void path_run(const struct path_shape *shape, bool is_reasoning,
		     bool on_flag, const struct answer *others)
{
	static struct answer expected, answers[SLOTS];
	const uint32_t redraws = answer_expected(is_reasoning, &expected);
	(void)snprintf(context_text, sizeof(context_text), "%s%s%s",
		       shape->name, is_reasoning ? ", reasoning" : "",
		       on_flag ? ", logits on request" : "");
	test_serving_set_row_logits_on_flag(on_flag);
	struct inference_engine *const engine = engine_opened(shape, PROMPT);
	if (engine == NULL)
		return;
	struct answer_constraint constraint = constraint_made(is_reasoning);
	commands_run(engine, &constraint, shape->slots, ANSWER_LIMIT, 0,
		     answers);
	const struct engine_stats stats = counters(engine);
	(void)printf(
		"engine_constraint_test: %s: %u tokens, %u drawn again, %u of them after a row ran again; "
		"%llu pauses\n",
		context_text, answers[0].count, constraint.redraws,
		constraint.reruns, (unsigned long long)stats.pool_pauses);
	expect(answers[0].kind == expected.kind &&
		       answers[0].count == expected.count &&
		       answers_equal(&answers[0], &expected, expected.count),
	       "the answer is the expected one");
	expect(constraint.redraws == redraws &&
		       stats.constraint_redraws == redraws &&
		       stats.constraint_reruns == constraint.reruns,
	       "every token that did not fit was drawn again once");
	/* the prompt's own first byte fits no answer, but ends a reasoning */
	const bool runs_once = shape == &shapes[ALONE];
	const uint32_t first = on_flag && is_reasoning && !runs_once ? 1u : 0u;
	expect(shape->slots == 1u && shape->round_steps == 0 ?
		       constraint.reruns == first :
	       shape->depth > 1u ? constraint.reruns != 0 :
				   constraint.reruns >= first,
	       "a row runs again only where a later step had begun, or it kept no logits");
	const unsigned char *const state = test_serving_state();
	bool state_holds = true;
	for (uint32_t index = 0; index < PROMPT + expected.count - 1u; index++)
		state_holds = state_holds &&
			      state[index] ==
				      (index < PROMPT ?
					       (uint32_t)(unsigned char)
						       faulty[index] :
					       expected.tokens[index - PROMPT] &
						       BYTE_BITS_MASK);
	expect(state_holds, "the card keeps the answer's own tokens");
	for (uint32_t slot = 1; slot < shape->slots; slot++)
		expect(answers[slot].count == ANSWER_LIMIT &&
			       answers_equal(&answers[slot], &others[slot],
					     ANSWER_LIMIT),
		       "the other sessions' tokens are theirs alone");
	test_serving_close();
}

/* The other sessions' tokens with no constrained one beside them: a copy of their line. */
static void others_expected(struct answer *others)
{
	for (uint32_t slot = 1; slot < SLOTS; slot++)
		for (uint32_t index = 0; index < ANSWER_LIMIT; index++) {
			others[slot].tokens[index] = (unsigned char)
				ordinary[(index % PROMPT + slot) %
					 (sizeof(ordinary) - 1u)];
			others[slot].count = index + 1u;
		}
}

static void ends_run(const struct path_shape *shape)
{
	static struct answer expected, answers[SLOTS];
	(void)answer_expected(false, &expected);
	(void)snprintf(context_text, sizeof(context_text), "ends, %s",
		       shape->name);
	struct inference_engine *const engine = engine_opened(shape, PROMPT);
	if (engine == NULL)
		return;
	/* one slot runs without a step delay, and with drafts its whole answer could end before the cancel lands */
	test_serving_set_step_delay(STEP_NS);
	struct answer_constraint constraint = constraint_made(false);
	commands_run(engine, &constraint, shape->slots, CUT_LIMIT, 0, answers);
	expect(answers[0].kind == GENERATION_EVENT_FINISHED_AT_LIMIT &&
		       answers[0].count == CUT_LIMIT &&
		       answers_equal(&answers[0], &expected, CUT_LIMIT),
	       "a limit cuts the answer");
	constraint = constraint_made(false);
	commands_run(engine, &constraint, shape->slots, ANSWER_LIMIT,
		     CANCEL_AFTER, answers);
	expect(answers[0].kind == GENERATION_EVENT_CANCELLED &&
		       answers[0].count >= CANCEL_AFTER &&
		       answers_equal(&answers[0], &expected, answers[0].count),
	       "a cancel ends it");
	constraint = constraint_made(false);
	commands_run(engine, &constraint, shape->slots, ANSWER_LIMIT, 0,
		     answers);
	expect(answers[0].count == expected.count &&
		       answers_equal(&answers[0], &expected, expected.count),
	       "the next answer is whole");
	test_serving_close();
}

/* A model that draws bytes at random under a schema that takes one text alone (an object's strings would take nearly
 * every byte): token after token is drawn again until the engine ends the answer, beside the other slots' ordinary
 * ones, which go on; the next commands are served, and the others' tokens are the same beside an ordinary answer. */
static void unmet_run(const struct path_shape *shape)
{
	static const char schema[] = "{\"const\": \"" ONE_TEXT "\"}";
	static struct answer answers[SLOTS], again[SLOTS], expected;
	struct json_constraint_refusal refusal;
	struct json_constraint *one_text = NULL;
	expect(json_constraint_create(schema, sizeof(schema) - 1u, &one_text,
				      &refusal) == STATUS_OK,
	       "a schema of one text");
	struct json_walk *const walk = json_walk_create(one_text),
				*const next = json_walk_create(one_text);
	expect(walk != NULL && next != NULL, "its walks");
	struct answer_constraint constraint = constraint_made(false);
	constraint.walk = walk;
	constraint.next = next;
	(void)snprintf(context_text, sizeof(context_text), "never JSON, %s",
		       shape->name);
	(void)answer_expected(false, &expected);
	struct inference_engine *engine = engine_opened(shape, 0);
	others_from = LONG_FROM;
	if (engine != NULL)
		commands_run(engine, &constraint, shape->slots, ANSWER_LIMIT, 0,
			     answers);
	const struct answer *const unmet = &answers[0];
	(void)printf(
		"engine_constraint_test: %s: event %u, status %u, %u tokens, %u drawn again, session of %u, %u tokens "
		"beside it\n",
		context_text, unmet->kind, unmet->status, constraint.tokens,
		constraint.redraws, unmet->held, unmet->others_drawn);
	expect(unmet->kind == GENERATION_EVENT_FAILED &&
		       unmet->status == STATUS_UNSUPPORTED,
	       "an answer that never fits ends, with a status of its own");
	expect(constraint.redraws ==
			       ANSWER_CONSTRAINT_FREE_REDRAWS +
				       constraint.tokens /
					       ANSWER_CONSTRAINT_TOKENS_A_REDRAW &&
		       constraint.tokens >= constraint.redraws,
	       "after the redraws allowed");
	expect(unmet->held == PROMPT + constraint.tokens &&
		       (!shape->has_pool || unmet->granules != 0),
	       "the session keeps the rows of the answer so far");
	uint32_t others_count = 0;
	/* the front end's room for the next commands: what the idle slots hold */
	for (uint32_t slot = 0;
	     engine != NULL && shape->has_pool && slot < shape->slots; slot++)
		expect(engine_session_drop(engine, slot) == STATUS_OK,
		       "a slot taken back");
	if (engine != NULL)
		commands_run(engine, NULL, shape->slots, ANSWER_LIMIT, 0,
			     again);
	for (uint32_t slot = 1; slot < shape->slots; slot++) {
		others_count += answers[slot].count;
		expect(answers[slot].kind == again[slot].kind &&
			       answers[slot].count == again[slot].count &&
			       answers_equal(&answers[slot], &again[slot],
					     again[slot].count),
		       "the others' tokens are their own");
	}
	/* a growing pool pauses the youngest, the constrained one, until the others have ended */
	expect(shape->slots == 1u || (unmet->others_drawn != 0 &&
				      (shape->has_pool ||
				       unmet->others_drawn < others_count)),
	       "the others answer beside it and behind its end");
	test_serving_close();
	json_walk_destroy(walk);
	json_walk_destroy(next);
	json_constraint_destroy(one_text);
	others_from = 0;
	constraint = constraint_made(false);
	engine = engine_opened(shape, PROMPT);
	if (engine != NULL)
		commands_run(engine, &constraint, shape->slots, ANSWER_LIMIT, 0,
			     answers);
	expect(answers_equal(&answers[0], &expected, expected.count),
	       "a later answer is whole");
	test_serving_close();
}

/* The prompt's last row draws a token that does not fit, a number; no column that fits is one. */
static void numberless_run(void)
{
	static struct answer answers[SLOTS];
	const struct path_shape *const shape = &shapes[ALONE];
	(void)snprintf(context_text, sizeof(context_text),
		       "fitting tokens without a number");
	struct inference_engine *const engine = engine_opened(shape, PROMPT);
	if (engine == NULL)
		return;
	struct answer_constraint constraint = constraint_made(false);
	test_serving_set_numberless_rest(PROMPT - 1u);
	commands_run(engine, &constraint, shape->slots, ANSWER_LIMIT, 0,
		     answers);
	expect(answers[0].count == 0 &&
		       answers[0].kind == GENERATION_EVENT_FAILED &&
		       constraint.redraws == 0,
	       "no token without a number goes out");
	expect(engine_failure(engine) == STATUS_DEVICE_ERROR,
	       "the engine fails with the card");
	test_serving_close();
}

static void refusals_run(void)
{
	static const uint32_t tokens[] = { '{', '}' };
	const struct path_shape *const shape = &shapes[ALONE];
	struct answer_constraint constraint = constraint_made(false);
	const struct constrained_vocabulary other_end = {
		.token_bytes = byte_of_token,
		.end_token_id = TEST_SERVING_REASONING_END_TOKEN
	};
	struct generation_command_record command = { .new_token_ids = tokens,
						     .new_token_count = 1,
						     .generated_token_limit = 1,
						     .sampler_top_p = 1.0f,
						     .constraint =
							     &constraint };
	(void)snprintf(context_text, sizeof(context_text), "refusals");
	struct inference_engine *engine = engine_opened(shape, PROMPT);
	if (engine == NULL)
		return;
	constraint.vocabulary = &other_end;
	expect(engine_submit(engine, &command) == STATUS_INVALID_ARGUMENT,
	       "a vocabulary with another end token is refused");
	constraint = constraint_made(true);
	constraint.reasoning_end_token = TEST_SERVING_END_TOKEN;
	expect(engine_submit(engine, &command) == STATUS_INVALID_ARGUMENT,
	       "a reasoning part that ends with the end token is refused");
	test_serving_close();
	constraint = constraint_made(false);
	test_serving_set_ignore_eos(1);
	engine = engine_opened(shape, PROMPT);
	expect(engine != NULL && engine_submit(engine, &command) ==
					 STATUS_INVALID_ARGUMENT,
	       "an answer past its end token is refused");
	test_serving_close();
	test_serving_set_ignore_eos(0);
	test_serving_set_row_logits(false);
	engine = engine_opened(shape, PROMPT);
	expect(engine != NULL &&
		       engine_submit(engine, &command) == STATUS_UNSUPPORTED,
	       "an engine without a row's logits refuses it");
	test_serving_close();
	test_serving_set_row_logits(true);
}

int main(void)
{
	static struct answer others[SLOTS];
	struct json_constraint_refusal refusal;
	if (json_constraint_create(NULL, 0, &object, &refusal) != STATUS_OK)
		return 1;
	walks[0] = json_walk_create(object);
	walks[1] = json_walk_create(object);
	if (walks[0] == NULL || walks[1] == NULL)
		return 1;
	others_expected(others);
	for (uint32_t path = 0; path < PATHS; path++)
		for (uint32_t turn = 0; turn < PATH_TURNS; turn++)
			path_run(&shapes[path], (turn & 1u) != 0,
				 turn >= FLAG_TURN, others);
	test_serving_set_row_logits_on_flag(false);
	ends_run(&shapes[ALONE_DRAFTS]);
	ends_run(&shapes[BESIDE_PIPELINE_DRAFTS]);
	ends_run(&shapes[BESIDE_LANE_ROUND_STEPS]);
	unmet_run(&shapes[ALONE]);
	unmet_run(&shapes[ALONE_DRAFTS]);
	unmet_run(&shapes[BESIDE_PIPELINE_DRAFTS]);
	unmet_run(&shapes[BESIDE_LANE_DRAFTS]);
	unmet_run(&shapes[BESIDE_POOL]);
	numberless_run();
	refusals_run();
	json_walk_destroy(walks[0]);
	json_walk_destroy(walks[1]);
	json_constraint_destroy(object);
	(void)printf("engine_constraint_test: %s\n",
		     failures == 0 ? "ok" : "FAILED");
	return failures == 0 ? 0 : 1;
}
