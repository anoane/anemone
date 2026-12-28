/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Which free slot a request takes (server_chosen_session_slot) while several chats come in turns: what each next turn
 * keeps of its own chat. The choice is the server's; the test writes a slot's history behind each request as
 * history_taken does. Every scene runs with 6, 64 and 300 tokens that all chats begin with, and with
 * --prefix_reuse_tokens at 0 and at a wide step's least rows, the two defaults. No model, no card. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/program/step_records.h"
#include "engine/server/server_internal.h"
#include "support/engine_model_numbers.h"

#if CHECKING_HOOKS_ENABLED

#define TEST_SLOTS 18u
#define FEW_SLOTS 4u
#define TEST_CONTEXT 65536u
#define TEST_CHATS 6u
#define TEST_TURNS 4u
#define FIRST_TOKENS 2000u /* a chat's first prompt */
#define ANSWER_TOKENS 150u
#define QUESTION_TOKENS 50u
#define NEW_CHAT 2u /* the third, where two are in their slots */
#define LONG_CHAT_TOKENS 40000u
#define THOUGHT_PROMPT_TOKENS 5000u
#define THOUGHT_TOKENS \
	10000u /* reasoning the client leaves out of its next prompt */
#define SHORT_PROMPT_TOKENS 500u
#define SHORT_THOUGHT_TOKENS 2000u
#define SHARED_FEW 6u /* the template alone */
#define SHARED_WIDE STEP_WIDE_LEAST_ROWS
#define SHARED_SYSTEM 300u /* a common system prompt */
#define TEST_GRACE 30u
#define TEST_NOW 100.0

enum mark_tokens {
	MARK_THINK = 1,
	MARK_ANSWER = 2,
	FIRST_SHARED = 3,
	FIRST_OWN = 1 << 20
};

/* A chat as its client holds it: its next prompt is these tokens and one that opens the answer's reasoning. */
struct chat {
	uint32_t *tokens;
	uint32_t count, last_question; /* where its newest question begins */
	uint32_t identity; /* 0: it sends none */
	uint32_t slot, kept,
		lost; /* its newest request's; lost: tokens its slot held and that request read again */
	uint32_t held; /* its newest prompt and answer, as the slot ran them */
};

struct scene {
	struct http_server *server;
	struct connection *connection;
	uint32_t shared, next_token;
	struct chat chats[TEST_CHATS];
};

static int failures;
static enum engine_room empty_room = ENGINE_ROOM_FITS;
static uint32_t rooms_asked;

static void expect(const struct scene *scene, bool condition,
		   const char *message)
{
	if (!condition) {
		(void)printf(
			"FAILED: slot choice, %u tokens shared, --prefix_reuse_tokens=%u: %s\n",
			scene->shared, scene->server->prefix_reuse_tokens,
			message);
		failures++;
	}
}

static enum engine_room room_answered(struct inference_engine *engine,
				      uint32_t session_slot,
				      uint32_t token_count)
{
	(void)engine;
	(void)session_slot;
	(void)token_count;
	rooms_asked++;
	return empty_room;
}

static void own_tokens(struct scene *scene, struct chat *chat, uint32_t count)
{
	for (uint32_t index = 0; index < count; index++)
		chat->tokens[chat->count++] = scene->next_token++;
}

static void question_asked(struct scene *scene, struct chat *chat,
			   uint32_t count)
{
	chat->last_question = chat->count;
	own_tokens(scene, chat, count);
}

/* An empty server of slot_count slots, and chats of FIRST_TOKENS that share their beginning. */
static void scene_begun(struct scene *scene, uint32_t slot_count)
{
	struct http_server *const server = scene->server;
	memset(server->slot_histories, 0,
	       TEST_SLOTS * sizeof(*server->slot_histories));
	server->description.session_slot_count = slot_count;
	server->pool_held = NO_CONNECTION;
	empty_room = ENGINE_ROOM_FITS;
	for (uint32_t index = 0; index < TEST_CHATS; index++) {
		struct chat *const chat = &scene->chats[index];
		*chat = (struct chat){ .tokens = chat->tokens };
		for (; chat->count < scene->shared; chat->count++)
			chat->tokens[chat->count] = FIRST_SHARED + chat->count;
		question_asked(scene, chat, FIRST_TOKENS - scene->shared);
	}
}

/* The chat's next request and its end: thought tokens the client drops, then an answer it keeps. */
static void answered(struct scene *scene, struct chat *chat, uint32_t thought)
{
	struct http_server *const server = scene->server;
	struct connection *const connection = scene->connection;
	const uint32_t prompt = chat->count + 1u;
	memcpy(connection->token_ids, chat->tokens,
	       chat->count * sizeof(*chat->tokens));
	connection->token_ids[chat->count] = MARK_THINK;
	connection->token_count = prompt;
	memset(&connection->cache_namespace, 0,
	       sizeof(connection->cache_namespace));
	connection->cache_namespace.byte_count = 1;
	connection->cache_namespace.bytes[0] = (uint8_t)chat->identity;
	connection->cache_namespace.has_session = chat->identity != 0 ? 1u : 0u;
	const uint32_t had = chat->held;
	chat->slot = server_chosen_session_slot(server, connection, TEST_NOW,
						&chat->kept);
	expect(scene,
	       chat->slot < server->description.session_slot_count &&
		       chat->kept < prompt,
	       "a free slot answers, and one token at least is read");
	if (chat->slot >= server->description.session_slot_count)
		return;
	/* the last token was drawn, not run; the one that opened the reasoning is another in the next prompt */
	const uint32_t common = had < prompt ? had : prompt;
	chat->lost = common > chat->kept ? common - chat->kept : 0u;
	uint32_t *const history =
		server->histories + (size_t)chat->slot * TEST_CONTEXT;
	memcpy(history, connection->token_ids, prompt * sizeof(*history));
	for (uint32_t index = 0; index < thought; index++)
		history[prompt + index] = scene->next_token++;
	chat->tokens[chat->count++] = thought != 0 ? MARK_ANSWER : MARK_THINK;
	own_tokens(scene, chat, ANSWER_TOKENS);
	memcpy(history + prompt + thought,
	       chat->tokens + chat->count - ANSWER_TOKENS,
	       ANSWER_TOKENS * sizeof(*history));
	const uint32_t held = prompt + thought + ANSWER_TOKENS;
	/* of these the next prompt repeats the prompt alone where the reasoning is left out */
	chat->held = thought != 0 ? prompt : held;
	server->slot_histories[chat->slot] = (struct slot_history){
		.token_count = held,
		.processed_count = held - 1u,
		.reach_count = held - 1u,
		.checkpoint_count = (prompt - 1u) &
				    ~(server->model.kept_granule - 1u),
		.prompt_token_count = prompt,
		.last_used = ++server->commands_started,
		.last_active_seconds = TEST_NOW,
		.cache_namespace = connection->cache_namespace
	};
}

/* All the chat had run but what the granule and the drawn token cost. */
static bool chat_kept(const struct scene *scene, const struct chat *chat)
{
	return chat->kept != 0 &&
	       chat->lost <= scene->server->model.kept_granule;
}

/* Whether two chats have a beginning long enough in common for a slot to keep it. */
static bool shares(const struct scene *scene)
{
	return scene->shared >= scene->server->prefix_reuse_tokens;
}

static void test_turns(struct scene *scene)
{
	scene_begun(scene, TEST_SLOTS);
	bool kept = true;
	for (uint32_t turn = 0; turn < TEST_TURNS; turn++) {
		for (uint32_t index = 0; index < TEST_CHATS; index++) {
			struct chat *const chat = &scene->chats[index];
			if (turn != 0)
				question_asked(scene, chat, QUESTION_TOKENS);
			answered(scene, chat, 0);
			kept = kept && (turn == 0 || chat_kept(scene, chat));
		}
	}
	expect(scene, kept,
	       "chats in turns each keep their own slot while others are empty");
}

static void test_same_chat(struct scene *scene)
{
	struct chat *const chat = &scene->chats[0], *const other =
							    &scene->chats[1];
	scene_begun(scene, TEST_SLOTS);
	answered(scene, chat, 0);
	answered(scene, other, 0);
	question_asked(scene, chat, QUESTION_TOKENS);
	answered(scene, chat, 0);
	const uint32_t slot = chat->slot, question = chat->last_question;
	chat->count = question;
	chat->held = question;
	question_asked(scene, chat, QUESTION_TOKENS);
	answered(scene, chat, 0);
	expect(scene, chat->slot == slot && chat_kept(scene, chat),
	       "an edited last question finds its own slot");
	chat->count = question + QUESTION_TOKENS;
	chat->held = question + QUESTION_TOKENS;
	answered(scene, chat, 0);
	expect(scene, chat->slot == slot && chat_kept(scene, chat),
	       "a repeated prompt finds its own slot");
	question_asked(scene, other, QUESTION_TOKENS);
	answered(scene, other, 0);
	expect(scene, other->slot != slot && chat_kept(scene, other),
	       "the chat beside it has kept its slot");
}

/* The prompt is less than half of what the slot holds, and far behind its reach in the second: its checkpoint. */
static void test_reasoning_left_out(struct scene *scene)
{
	static const struct {
		uint32_t prompt, thought;
	} thoughts[] = { { SHORT_PROMPT_TOKENS, SHORT_THOUGHT_TOKENS },
			 { THOUGHT_PROMPT_TOKENS, THOUGHT_TOKENS } };
	struct chat *const chat = &scene->chats[0], *const other =
							    &scene->chats[1];
	for (size_t index = 0; index < sizeof(thoughts) / sizeof(*thoughts);
	     index++) {
		scene_begun(scene, TEST_SLOTS);
		chat->count = scene->shared;
		question_asked(scene, chat,
			       thoughts[index].prompt - scene->shared);
		answered(scene, chat, thoughts[index].thought);
		answered(scene, other, 0);
		const uint32_t slot = chat->slot;
		question_asked(scene, chat, QUESTION_TOKENS);
		answered(scene, chat, thoughts[index].thought);
		expect(scene,
		       chat->slot == slot && other->slot != slot &&
			       chat_kept(scene, chat),
		       "a chat whose reasoning was left out keeps its prompt");
	}
}

/* No slot is empty: the oldest of the chats that begin alike gives way, whatever each shares; no longer one does. */
static void test_slots_taken(struct scene *scene)
{
	struct chat *const chats = scene->chats;
	scene_begun(scene, FEW_SLOTS);
	/* the oldest shares fewer tokens than the others with the newcomer, enough for either default */
	const uint32_t fewer = scene->server->prefix_reuse_tokens != 0 ?
				       scene->server->prefix_reuse_tokens :
				       scene->server->model.kept_granule;
	for (uint32_t place = fewer; place < scene->shared; place++)
		chats[0].tokens[place] = scene->next_token++;
	for (uint32_t index = 0; index < FEW_SLOTS; index++)
		answered(scene, &chats[index], 0);
	answered(scene, &chats[FEW_SLOTS], 0);
	expect(scene, chats[FEW_SLOTS].slot == chats[0].slot,
	       "with no empty slot the oldest chat gives way");
	bool kept = true;
	for (uint32_t index = 1; index < FEW_SLOTS; index++) {
		question_asked(scene, &chats[index], QUESTION_TOKENS);
		answered(scene, &chats[index], 0);
		kept = kept && chat_kept(scene, &chats[index]);
	}
	expect(scene, kept, "the others keep theirs");

	scene_begun(scene, FEW_SLOTS);
	own_tokens(scene, &chats[0], LONG_CHAT_TOKENS - FIRST_TOKENS);
	for (uint32_t index = 0; index < TEST_CHATS; index++)
		answered(scene, &chats[index], 0);
	question_asked(scene, &chats[0], QUESTION_TOKENS);
	answered(scene, &chats[0], 0);
	expect(scene, !shares(scene) || chat_kept(scene, &chats[0]),
	       "short requests that begin alike take no long chat's slot");
}

/* An empty slot takes room in the elastic pool: where it has none beside the sessions there, none is dropped for it. */
static void test_pool_full(struct scene *scene)
{
	struct chat *const chats = scene->chats;
	static const enum engine_room rooms[] = { ENGINE_ROOM_RECLAIM,
						  ENGINE_ROOM_WAIT,
						  ENGINE_ROOM_NEVER,
						  ENGINE_ROOM_FITS };
	for (size_t index = 0; index < sizeof(rooms) / sizeof(*rooms);
	     index++) {
		if (!shares(scene))
			break; /* the oldest slot is an empty one, as it was */
		scene_begun(scene, TEST_SLOTS);
		answered(scene, &chats[0], 0);
		answered(scene, &chats[1], 0);
		expect(scene, chats[0].slot != chats[1].slot,
		       "two chats in two slots before the pool is full");
		empty_room = rooms[index];
		/* a held head of the queue has the pool's next room */
		const bool is_held = rooms[index] == ENGINE_ROOM_FITS;
		scene->server->pool_held = is_held ? 0u : NO_CONNECTION;
		rooms_asked = 0;
		answered(scene, &chats[NEW_CHAT], 0);
		expect(scene,
		       chats[NEW_CHAT].slot == chats[0].slot &&
			       rooms_asked == (is_held ? 0u : 1u),
		       "without room in the pool the oldest chat that begins alike gives way");
		question_asked(scene, &chats[1], QUESTION_TOKENS);
		answered(scene, &chats[1], 0);
		expect(scene, chat_kept(scene, &chats[1]),
		       "the other chat keeps its slot");
	}
}

/* Identities as before: a chat of its own identity keeps its slot, one that is protected is not taken while another
 * slot is free, and chats that send one identity share that identity's slot. */
static void test_identities(struct scene *scene)
{
	struct chat *const chats = scene->chats;
	scene_begun(scene, FEW_SLOTS);
	chats[0].identity = 1u;
	for (uint32_t index = 0; index < TEST_CHATS; index++)
		answered(scene, &chats[index], 0);
	question_asked(scene, &chats[0], QUESTION_TOKENS);
	answered(scene, &chats[0], 0);
	expect(scene, chat_kept(scene, &chats[0]),
	       "a chat under grace is not taken by those without an identity");

	scene_begun(scene, TEST_SLOTS);
	bool same_slot = true;
	for (uint32_t index = 0; index < TEST_CHATS; index++) {
		chats[index].identity = 1u;
		answered(scene, &chats[index], 0);
		same_slot = same_slot && chats[index].slot == chats[0].slot;
	}
	expect(scene, same_slot, "one identity keeps to its slot");
}

int main(void)
{
	/* static: the server and the connection point at them until the end */
	static uint32_t tokens[TEST_CONTEXT],
		histories[TEST_SLOTS * TEST_CONTEXT],
		chat_tokens[TEST_CHATS][TEST_CONTEXT];
	static const uint32_t shared[] = { SHARED_FEW, SHARED_WIDE,
					   SHARED_SYSTEM };
	static const uint32_t reuse[] = { 0, STEP_WIDE_LEAST_ROWS };
	struct http_server *const server = calloc(1, sizeof(*server));
	struct connection *const connection = calloc(1, sizeof(*connection));
	if (server != NULL) {
		server->description.session_slot_count = TEST_SLOTS;
		server->description.context_token_limit = TEST_CONTEXT;
		server->model = test_engine_model_numbers;
	}
	if (server == NULL || connection == NULL ||
	    server_tables(server) != STATUS_OK) {
		free(server);
		free(connection);
		return EXIT_FAILURE;
	}
	server->histories = histories;
	server->session_grace_seconds = TEST_GRACE;
	connection->token_ids = tokens;
	connection->waiting_snapshot_slot = NO_WAITING_SNAPSHOT;
	struct scene scene = { .server = server,
			       .connection = connection,
			       .next_token = FIRST_OWN };
	for (uint32_t index = 0; index < TEST_CHATS; index++)
		scene.chats[index].tokens = chat_tokens[index];
	const struct server_pool_calls engine_calls = server_pool_calls;
	server_pool_calls.room = room_answered;
	for (size_t place = 0; place < sizeof(shared) / sizeof(*shared);
	     place++) {
		for (size_t least = 0; least < sizeof(reuse) / sizeof(*reuse);
		     least++) {
			scene.shared = shared[place];
			server->prefix_reuse_tokens = reuse[least];
			test_turns(&scene);
			test_same_chat(&scene);
			test_reasoning_left_out(&scene);
			test_slots_taken(&scene);
			test_pool_full(&scene);
			test_identities(&scene);
		}
	}
	server_pool_calls = engine_calls;
	connection->token_ids = NULL;
	server->histories = NULL;
	server_tables_free(server);
	free(server);
	free(connection);
	if (failures != 0)
		return EXIT_FAILURE;
	(void)puts("server slot choice: chats in turns keep their slots");
	return EXIT_SUCCESS;
}
#else
int main(void)
{
	(void)puts(
		"server slot choice: skipped, the pool's room is asked through the checking hooks");
	return EXIT_SUCCESS;
}
#endif
