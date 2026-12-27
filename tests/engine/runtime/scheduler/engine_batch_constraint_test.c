/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* engine_batch_constraint_test: answers held to a constraint (struct answer_constraint) in BATCH steps, over the BATCH
 * fixture, whose head keeps every row's logits until the next step.
 *   - The model copies its prompt, an object with faults in it, and drafts as well as it draws but for one place a
 *     round, so tokens that do not fit come first of an answer, inside accepted drafts and behind the whole value. The
 *     answer expected is worked out here token by token: the drawn one where it fits, else the greatest logit among
 *     those that do, the lowest token on this model.
 *   - Three sessions are held, two of them to one prompt, so that tokens of both are drawn again behind one step, the
 *     third behind a reasoning part; the others are not. Each held one gives its answer with as many tokens drawn
 *     again as expected and no row run again, each other the tokens it draws alone, and the card keeps the answers'
 *     own tokens.
 *   - A limit, a cancel and the answer behind them. A model that hardly draws a fitting token: the engine ends that
 *     answer with STATUS_UNSUPPORTED, and the others go on. A head that keeps no rows: the command is refused. */
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "engine/runtime/constraint/constrained_draw.h"
#include "engine/runtime/constraint/json_constraint.h"
#include "engine/runtime/scheduler/front_end_seam.h"
#include "support/batch_fixture.h"
#include "support/stats_tables.h"

#define SLOTS 6u
#define HELD 3u /* the first slots */
#define REASONING_SLOT 2u
#define DRAFTS 5u
#define ROWS 48u
#define CONTEXT_TOKENS 512u
#define ANSWER_LIMIT 200u
#define CUT_LIMIT 9u
#define CANCEL_AFTER 5u
#define WAIT_MILLISECONDS 10000
#define STEP_DELAY_NS 1000000u
#define BYTE_BITS_MASK 0xffu
#define WALKS 2u /* an answer_constraint's: where it stands, and the next */
#define MOST_REDRAWS 256u

static const char faulty[] =
	"x{\"a\": 1, \"b\": [1, 2x, 3], \"c\": trie, \"d\": \"two\",, \"e\": {\"f\": null}}";
static const char ordinary[] =
	"the other sessions copy this line of words and say it again and again. ";
#define PROMPT ((uint32_t)sizeof(faulty) - 1u)

struct answer {
	uint32_t tokens[ANSWER_LIMIT], count, kind, status;
};
struct held_session {
	struct json_walk *walks[WALKS];
	struct constrained_vocabulary vocabulary;
	struct answer_constraint constraint;
	/* the steps behind which its tokens were drawn again */
	uint64_t redrawn_at[MOST_REDRAWS];
	uint32_t redrawn;
};

static int failures;
static const char *context_text = "";
static const uint32_t no_script[] = { TEST_BATCH_END_TOKEN };
static const uint32_t *const scripts[] = { no_script };
static struct held_session held[HELD];

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: %s: %s\n", context_text, what);
		failures++;
	}
}

/* A draw again asks for token 0, which the model never draws. */
static bool byte_of_token(const void *context, uint32_t token_id,
			  const char **bytes_out, uint32_t *byte_count_out)
{
	static char bytes[TEST_BATCH_REASONING_END_TOKEN];
	struct held_session *own = NULL;
	for (uint32_t slot = 0; slot < HELD; slot++)
		own = context == &held[slot] ? &held[slot] : own;
	if (own != NULL && token_id == 0 && own->redrawn < MOST_REDRAWS)
		own->redrawn_at[own->redrawn++] = test_batch_step_count();
	if (token_id >= TEST_BATCH_REASONING_END_TOKEN)
		return false;
	bytes[token_id] = (char)token_id;
	*bytes_out = &bytes[token_id];
	*byte_count_out = 1;
	return true;
}

static struct answer_constraint *constraint_made(uint32_t slot,
						 bool is_reasoning)
{
	struct held_session *const own = &held[slot];
	json_walk_restart(own->walks[0]);
	own->redrawn = 0;
	own->vocabulary =
		(struct constrained_vocabulary){ .token_bytes = byte_of_token,
						 .context = own,
						 .end_token_id =
							 TEST_BATCH_END_TOKEN };
	own->constraint =
		(struct answer_constraint){ .vocabulary = &own->vocabulary,
					    .walk = own->walks[0],
					    .next = own->walks[1],
					    .reasoning_end_token =
						    (unsigned char)faulty[0],
					    .is_reasoning = is_reasoning };
	return &own->constraint;
}

/* The prompt's copy, a token that does not fit replaced by the lowest that does; how many were. */
static uint32_t answer_expected(struct json_walk *walk, struct json_walk *next,
				bool is_reasoning, struct answer *answer)
{
	static const struct constrained_vocabulary plain = {
		.token_bytes = byte_of_token,
		.end_token_id = TEST_BATCH_END_TOKEN
	};
	uint32_t text[PROMPT + ANSWER_LIMIT], redraws = 0;
	json_walk_restart(walk);
	for (uint32_t index = 0; index < PROMPT; index++)
		text[index] = (unsigned char)faulty[index];
	*answer = (struct answer){ .kind = GENERATION_EVENT_FINISHED_AT_LIMIT };
	while (answer->count < ANSWER_LIMIT &&
	       answer->kind == GENERATION_EVENT_FINISHED_AT_LIMIT) {
		uint32_t token = text[answer->count];
		if (is_reasoning) {
			is_reasoning = token != (unsigned char)faulty[0];
		} else {
			if (!constrained_token_fits(&plain, walk, next,
						    token)) {
				redraws++;
				for (token = 0;
				     token < TEST_BATCH_VOCABULARY &&
				     !constrained_token_fits(&plain, walk, next,
							     token);
				     token++)
					continue;
			}
			json_walk_copy(walk, next);
		}
		if (token == TEST_BATCH_END_TOKEN)
			answer->kind = GENERATION_EVENT_FINISHED_AT_END_TOKEN;
		text[PROMPT + answer->count] = token & BYTE_BITS_MASK;
		answer->tokens[answer->count++] = token;
	}
	return redraws;
}

static struct inference_engine *
engine_opened(uint32_t drafts, uint32_t copy_period, bool keeps_rows)
{
	struct inference_engine *engine = NULL;
	test_batch_set_batch(true);
	test_batch_set_ring(TEST_BATCH_STATE_POSITIONS, TEST_BATCH_WINDOW);
	test_batch_set_function_model(true, copy_period);
	test_batch_set_engine(SLOTS, 1, ROWS, drafts);
	test_batch_set_device_block(DRAFTS);
	test_batch_set_device_draft(drafts != 0, DRAFTS);
	test_batch_set_row_logits(keeps_rows);
	expect(test_batch_open(CONTEXT_TOKENS, scripts, 1, &engine) ==
		       STATUS_OK,
	       "an engine");
	if (engine != NULL)
		test_batch_set_step_delay(STEP_DELAY_NS);
	return engine;
}

/* A command a slot, admitted before the first step, those of the slots below held_count held; run to their ends.
 * cancel_after: slot 0's tokens, 0: none. */
static void commands_run(struct inference_engine *engine, uint32_t held_count,
			 uint32_t held_limit, uint32_t cancel_after,
			 float temperature, struct answer *answers)
{
	static uint32_t prompts[SLOTS][PROMPT];
	int descriptor = -1;
	expect(engine_event_descriptor(engine, &descriptor) == STATUS_OK,
	       "an event descriptor");
	for (uint32_t slot = 0; slot < SLOTS; slot++) {
		for (uint32_t index = 0; index < PROMPT; index++)
			prompts[slot][index] =
				(unsigned char)(slot < HELD ?
							faulty[index] :
							ordinary[(index + slot) %
								 (sizeof(ordinary) -
								  1u)]);
		const struct generation_command_record command = {
			.new_token_ids = prompts[slot],
			.session_slot = slot,
			.new_token_count = PROMPT,
			.generated_token_limit = slot < HELD ? held_limit :
							       ANSWER_LIMIT,
			.sampler_temperature = temperature,
			.sampler_top_p = 1.0f,
			.sampler_seed = slot,
			.request_tag = slot + 1u,
			.constraint =
				slot < held_count ?
					constraint_made(
						slot, slot == REASONING_SLOT) :
					NULL
		};
		answers[slot] = (struct answer){ 0 };
		expect(engine_submit(engine, &command) == STATUS_OK,
		       "a command is admitted");
	}
	for (uint32_t left = SLOTS; left != 0;) {
		struct pollfd entry = { descriptor, POLLIN, 0 };
		struct generation_event event = { 0 };
		bool is_available = false;
		if (poll(&entry, 1, WAIT_MILLISECONDS) != 1 ||
		    engine_next_event(engine, &event, &is_available) !=
			    STATUS_OK) {
			expect(false, "the commands go on");
			return;
		}
		if (!is_available || event.request_tag == 0 ||
		    event.request_tag > SLOTS)
			continue;
		struct answer *const own = &answers[event.request_tag - 1u];
		if (event.event_kind == GENERATION_EVENT_TOKEN) {
			if (own->count < ANSWER_LIMIT)
				own->tokens[own->count++] = event.token_id;
			if (own == answers && own->count == cancel_after)
				expect(engine_cancel(engine, 0) == STATUS_OK,
				       "the cancel");
		} else {
			own->kind = event.event_kind;
			own->status = event.status;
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

/* The copy of its line that a session without a constraint draws. */
static bool is_ordinary(const struct answer *answer, uint32_t slot)
{
	bool is_right = answer->count == ANSWER_LIMIT;
	for (uint32_t index = 0; is_right && index < ANSWER_LIMIT; index++)
		is_right = answer->tokens[index] ==
			   (unsigned char)ordinary[(index % PROMPT + slot) %
						   (sizeof(ordinary) - 1u)];
	return is_right;
}

/* The steps behind which tokens of slots 0 and 1 both were drawn again */
static uint32_t redrawn_together(void)
{
	uint32_t together = 0;
	for (uint32_t one = 0; one < held[0].redrawn; one++)
		for (uint32_t other = 0; other < held[1].redrawn; other++)
			together += held[0].redrawn_at[one] ==
						    held[1].redrawn_at[other] ?
					    1u :
					    0u;
	return together;
}

static void answers_run(uint32_t drafts)
{
	static struct answer expected[HELD], answers[SLOTS];
	static struct test_stats_tables tables;
	struct engine_stats stats = { TEST_STATS_TABLES(tables) };
	uint32_t redraws[HELD], all = 0;
	context_text = drafts != 0 ? "answers, drafts" : "answers";
	for (uint32_t slot = 0; slot < HELD; slot++) {
		redraws[slot] = answer_expected(held[slot].walks[0],
						held[slot].walks[1],
						slot == REASONING_SLOT,
						&expected[slot]);
		all += redraws[slot];
	}
	struct inference_engine *const engine =
		engine_opened(drafts, PROMPT, true);
	if (engine == NULL)
		return;
	commands_run(engine, HELD, ANSWER_LIMIT, 0, 0.0f, answers);
	expect(engine_stats_counters(engine, &stats) == STATUS_OK,
	       "the statistics");
	(void)printf(
		"engine_batch_constraint_test: %s: %u, %u and %u tokens drawn again, %u of slots 0 and 1 behind one "
		"step, %llu rows run again\n",
		context_text, held[0].constraint.redraws,
		held[1].constraint.redraws,
		held[REASONING_SLOT].constraint.redraws, redrawn_together(),
		(unsigned long long)stats.constraint_reruns);
	for (uint32_t slot = 0; slot < HELD; slot++) {
		expect(answers[slot].kind == expected[slot].kind &&
			       answers[slot].count == expected[slot].count &&
			       answers_equal(&answers[slot], &expected[slot],
					     expected[slot].count),
		       "a held answer is the expected one");
		expect(held[slot].constraint.redraws == redraws[slot],
		       "every token that did not fit was drawn again once");
		const unsigned char *const state = test_batch_slot_state(slot);
		bool state_holds = true;
		for (uint32_t index = 0;
		     index < PROMPT + expected[slot].count - 1u; index++)
			state_holds =
				state_holds &&
				state[index] ==
					(index < PROMPT ?
						 (uint32_t)(unsigned char)
							 faulty[index] :
						 expected[slot].tokens[index -
								       PROMPT] &
							 BYTE_BITS_MASK);
		expect(state_holds, "the card keeps the answer's own tokens");
	}
	expect(all != 0 && stats.constraint_redraws == all &&
		       stats.constraint_reruns == 0 &&
		       stats.constraint_redraw_ns != 0,
	       "no row runs again");
	expect(redrawn_together() != 0,
	       "tokens of two sessions are drawn again behind one step");
	for (uint32_t slot = HELD; slot < SLOTS; slot++)
		expect(is_ordinary(&answers[slot], slot),
		       "the other sessions' tokens are theirs alone");
	context_text = drafts != 0 ? "ends, drafts" : "ends";
	commands_run(engine, HELD, CUT_LIMIT, 0, 0.0f, answers);
	for (uint32_t slot = 0; slot < HELD; slot++)
		expect(answers[slot].kind ==
				       GENERATION_EVENT_FINISHED_AT_LIMIT &&
			       answers[slot].count == CUT_LIMIT &&
			       answers_equal(&answers[slot], &expected[slot],
					     CUT_LIMIT),
		       "a limit cuts the answer");
	commands_run(engine, HELD, ANSWER_LIMIT, CANCEL_AFTER, 0.0f, answers);
	expect(answers[0].kind == GENERATION_EVENT_CANCELLED &&
		       answers[0].count >= CANCEL_AFTER &&
		       answers_equal(&answers[0], &expected[0],
				     answers[0].count),
	       "a cancel ends it");
	expect(answers_equal(&answers[1], &expected[1], expected[1].count),
	       "and not its neighbour");
	commands_run(engine, HELD, ANSWER_LIMIT, 0, 0.0f, answers);
	expect(answers_equal(&answers[0], &expected[0], expected[0].count),
	       "the next answer is whole");
	test_batch_close();
}

/* The keyed race of the BATCH model draws a byte in four at random: hardly one fits a constant's text. */
static void unmet_run(uint32_t drafts)
{
	static const char schema[] =
		"{\"const\": \"one text that no model of random bytes will ever come to write by itself, however "
		"long it draws, for each of its letters is one of two hundred and fifty-six, and the engine gives "
		"up long before its end, as it says in front_end_seam.h\"}";
	static struct answer answers[SLOTS], alone[SLOTS];
	struct json_constraint_refusal refusal;
	struct json_constraint *constant = NULL;
	context_text = drafts != 0 ? "never JSON, drafts" : "never JSON";
	expect(json_constraint_create(schema, sizeof(schema) - 1u, &constant,
				      &refusal) == STATUS_OK,
	       "a schema of one text");
	struct json_walk *const own[WALKS] = { held[0].walks[0],
					       held[0].walks[1] };
	held[0].walks[0] = json_walk_create(constant);
	held[0].walks[1] = json_walk_create(constant);
	struct inference_engine *const engine = engine_opened(drafts, 0, true);
	if (engine != NULL && held[0].walks[0] != NULL &&
	    held[0].walks[1] != NULL) {
		commands_run(engine, 0, ANSWER_LIMIT, 0, 1.0f, alone);
		commands_run(engine, 1u, ANSWER_LIMIT, 0, 1.0f, answers);
		const struct answer_constraint *const constraint =
			&held[0].constraint;
		expect(answers[0].kind == GENERATION_EVENT_FAILED &&
			       answers[0].status == STATUS_UNSUPPORTED &&
			       constraint->redraws ==
				       ANSWER_CONSTRAINT_FREE_REDRAWS +
					       constraint->tokens /
						       ANSWER_CONSTRAINT_TOKENS_A_REDRAW,
		       "an answer that never fits ends after the redraws allowed");
		for (uint32_t slot = 1; slot < SLOTS; slot++)
			expect(answers[slot].kind == alone[slot].kind &&
				       answers[slot].count ==
					       alone[slot].count &&
				       answers_equal(&answers[slot],
						     &alone[slot],
						     alone[slot].count),
			       "the others' tokens are their own");
		expect(engine_failure(engine) == STATUS_OK,
		       "the engine goes on");
	}
	test_batch_close();
	json_walk_destroy(held[0].walks[0]);
	json_walk_destroy(held[0].walks[1]);
	held[0].walks[0] = own[0];
	held[0].walks[1] = own[1];
	json_constraint_destroy(constant);
}

static void refusal_run(void)
{
	static const uint32_t tokens[] = { '{' };
	context_text = "a head that keeps no rows";
	struct inference_engine *const engine = engine_opened(0, PROMPT, false);
	const struct generation_command_record command = {
		.new_token_ids = tokens,
		.new_token_count = 1,
		.generated_token_limit = 1,
		.sampler_top_p = 1.0f,
		.constraint = constraint_made(0, false)
	};
	expect(engine != NULL &&
		       engine_submit(engine, &command) == STATUS_UNSUPPORTED,
	       "a constrained command is refused");
	test_batch_close();
}

int main(void)
{
	struct json_constraint_refusal refusal;
	struct json_constraint *object = NULL;
	if (json_constraint_create(NULL, 0, &object, &refusal) != STATUS_OK)
		return 1;
	bool has_walks = true;
	for (uint32_t slot = 0; slot < HELD; slot++)
		for (uint32_t walk = 0; walk < WALKS; walk++) {
			held[slot].walks[walk] = json_walk_create(object);
			has_walks = has_walks && held[slot].walks[walk] != NULL;
		}
	expect(has_walks, "the walks");
	for (uint32_t drafts = 0; has_walks && drafts <= DRAFTS;
	     drafts += DRAFTS) {
		answers_run(drafts);
		unmet_run(drafts);
	}
	if (has_walks)
		refusal_run();
	for (uint32_t slot = 0; slot < HELD; slot++)
		for (uint32_t walk = 0; walk < WALKS; walk++)
			json_walk_destroy(held[slot].walks[walk]);
	json_constraint_destroy(object);
	(void)printf("engine_batch_constraint_test: %s\n",
		     failures == 0 ? "ok" : "FAILED");
	return failures == 0 ? 0 : 1;
}
