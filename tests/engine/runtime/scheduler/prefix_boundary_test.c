/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Golden cold traces, cone gaps and server provenance against the actual prepared-size planner. No CUDA. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/runtime/scheduler/scheduler_internal.h"
#include "engine/server/server_internal.h"
#include "engine/runtime/step/step_driver.h"
#include "support/engine_model_numbers.h"

#define CONTEXT 65536u
#define MARGIN 127u
#define TAIL 128u
#define KINDS 2u
#define LONG_PROMPT 6004u
#define MEDIUM_PROMPT 1905u
#define SHORT_PROMPT 304u
#define LONG_DECODER 5876u
#define MEDIUM_DECODER 1777u
#define SHORT_DECODER 176u
#define LONG_THIN_FROM 5952u
#define MEDIUM_THIN_FROM 1856u
#define SHORT_THIN_FROM 256u
#define BAD_BOUNDARY 0xDEADBEEFu
#define MISMATCH_TOKEN 1u
#define OFF_CHUNK_CHECKPOINT 5886u
#define UNQUALIFIED_FLIGHTS 2u
#define FRONT_BEHIND                      \
	(TEST_CONE_ROWS + TEST_KEPT_LAG - \
	 1u) /* a prompt's last rows, no shared front */
#define FRONT_SHORTEST (FRONT_BEHIND - 2u)
#define FRONT_LONGEST (FRONT_BEHIND + 6000u)
#define FRONT_PROMPT_STRIDE 173u
#define FRONT_MAXIMUM_STRIDE 61u
#define FRONT_GRANULE 256u
#define FRONT_SMALLEST 64u
#define THIN_TAILS 6u /* thin-tail programs of 16 to 56 rows, 8 apart */
#define THIN_TAIL_LEAST 16u
#define THIN_LONGEST 200u
#define THIN_PROMPT 40u /* server_thin_policy: a prompt that thin steps read, */
#define THIN_KEPT 38u /* what it keeps of itself, */
#define THIN_SOME 17u /* and a slot's thin tokens that end sooner */

static const uint32_t sizes[] = { 64, 128, 256, 512, 1024 };
static struct execution_program
	programs[KINDS * (sizeof(sizes) / sizeof(sizes[0]))];
static const struct execution_program
	*pointers[sizeof(programs) / sizeof(programs[0])];
static struct step_driver driver;
static struct inference_engine engine;
static uint32_t tokens[CONTEXT], history_tokens[CONTEXT];
static int failures;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: prefix boundary: %s\n", what);
		failures++;
	}
}

static uint32_t boundary(uint32_t prompt, uint32_t maximum, uint32_t decoder)
{
	uint32_t answer = BAD_BOUNDARY;
	expect(engine_prefix_boundary(&engine, prompt, maximum, decoder,
				      &answer) == STATUS_OK,
	       "a valid fixed-plan query succeeds");
	return answer;
}

static void fixture(void)
{
	const uint32_t count = sizeof(sizes) / sizeof(sizes[0]);
	for (uint32_t kind = 0; kind < KINDS; kind++)
		for (uint32_t index = 0; index < count; index++) {
			const uint32_t at = kind * count + index;
			programs[at] = (struct execution_program){
				.row_count = sizes[index],
				.kind = kind == 0 ? PROGRAM_WIDE : PROGRAM_FULL
			};
			pointers[at] = &programs[at];
		}
	driver = (struct step_driver){ .programs = pointers,
				       .program_count = KINDS * count };
	engine.driver = &driver;
	engine.description = (struct engine_description_record){
		.context_token_limit = CONTEXT,
		.front_steps = 1,
		.chunks_in_flight = 1,
		.prefill_margin = MARGIN,
		.prefill_tail_rows = TAIL
	};
	engine.model = test_engine_model_numbers;
	engine.cone_rows = TEST_CONE_ROWS;
	engine.wide_rows = sizes[count - 1u];
	engine.full_rows = engine.wide_rows;
}

/* These traces explicitly keep the cold front seam and omit the interval that would trigger a cone replay.
 * Exhaust every possible common-prefix length, including positions inside chunks and odd pool boundaries. */
static void golden_trace(uint32_t prompt, uint32_t decoder,
			 const uint32_t *chunks, uint32_t count,
			 uint32_t thin_from)
{
	uint32_t expected = 0;
	for (uint32_t maximum = 0; maximum < prompt; maximum++) {
		for (uint32_t index = 0; index < count; index++)
			if (chunks[index] == maximum)
				expected = maximum;
		if (maximum >= thin_from && maximum % TEST_KEPT_GRANULE == 0)
			expected = maximum;
		const uint32_t actual = boundary(prompt, maximum, decoder);
		if (actual != expected) {
			(void)fprintf(
				stderr,
				"prompt=%u maximum=%u actual=%u expected=%u\n",
				prompt, maximum, actual, expected);
			expect(false,
			       "the retained boundary follows the golden cold trace");
			return;
		}
	}
}

/* The rows of the chunk at the head of a front of rows rows, by the plan's rule as written in this test: the largest
 * program of whole granules, behind them a tail of 128-row chunks and one of 64. */
static uint32_t front_chunk(uint32_t rows)
{
	const uint32_t tail = rows < TEST_EXACT_TAIL_FROM ?
				      rows :
				      FRONT_GRANULE + rows % FRONT_GRANULE;
	const uint32_t whole = rows - tail;
	if (whole == 0)
		return rows >= TAIL	      ? TAIL :
		       rows >= FRONT_SMALLEST ? FRONT_SMALLEST :
						0;
	uint32_t chunk = FRONT_GRANULE;
	while (chunk + chunk <= whole && chunk + chunk <= engine.wide_rows)
		chunk += chunk;
	return chunk;
}

/* engine_shared_front for pairs of prompts and places: the chunks both cold runs begin with, never past maximum and
 * never in the rows before either's end that its cone needs. */
static void shared_fronts(void)
{
	uint32_t pairs = 0, cut = 0;
	for (uint32_t one = FRONT_SHORTEST; one <= FRONT_LONGEST;
	     one += FRONT_PROMPT_STRIDE)
		for (uint32_t other = FRONT_SHORTEST; other <= FRONT_LONGEST;
		     other += FRONT_PROMPT_STRIDE) {
			const uint32_t shorter = one < other ? one : other;
			const uint32_t front = shorter > FRONT_BEHIND ?
						       shorter - FRONT_BEHIND :
						       0;
			uint32_t expected = 0;
			for (uint32_t maximum = 0; maximum <= shorter;
			     maximum += FRONT_MAXIMUM_STRIDE) {
				while (expected < front) {
					const uint32_t rows = front_chunk(
						one - FRONT_BEHIND - expected);
					if (rows == 0 ||
					    rows != front_chunk(other -
								FRONT_BEHIND -
								expected) ||
					    expected + rows > maximum ||
					    expected + rows > front)
						break;
					expected += rows;
				}
				if (engine_shared_front(&engine, one, other,
							maximum) != expected) {
					(void)fprintf(
						stderr,
						"prompts %u and %u, maximum %u, expected %u\n",
						one, other, maximum, expected);
					expect(false,
					       "both cold runs begin with the same chunks");
					return;
				}
			}
			pairs++;
			cut += expected != 0 && expected != front ? 1u : 0u;
		}
	expect(pairs != 0 && cut != 0,
	       "some fronts are shared and end before the shorter one's");
	engine.description.chunks_in_flight = UNQUALIFIED_FLIGHTS;
	expect(engine_shared_front(&engine, FRONT_LONGEST, FRONT_LONGEST,
				   FRONT_LONGEST) != 0,
	       "a plan of several chunks in flight shares a front too");
	engine.description.chunks_in_flight = 1;
	engine.description.prefill_prefix_stable = 1;
	expect(engine_shared_front(&engine, FRONT_LONGEST, FRONT_LONGEST,
				   FRONT_LONGEST) == 0,
	       "the prefix-stable plan has its own reuse");
	engine.description.prefill_prefix_stable = 0;
	engine.cone_rows = 0;
	expect(engine_shared_front(&engine, FRONT_LONGEST, FRONT_LONGEST,
				   FRONT_LONGEST) == 0,
	       "without front steps there is no shared front");
	engine.cone_rows = TEST_CONE_ROWS;
}

/* engine_thin_prefix for every short prompt and place, with chunks of FRONT_SMALLEST rows and more and with thin-tail
 * programs of fewer: a prompt whose rows before its last are fewer than a chunk's keeps whole pairs up to the place,
 * the most behind which its last row runs alone where the cold read's does and beside others where it does not; a
 * longer one keeps none. */
static void thin_prefixes(void)
{
	static struct execution_program tails[THIN_TAILS];
	static const struct execution_program
		*inventory[sizeof(programs) / sizeof(programs[0]) + THIN_TAILS];
	const struct step_driver before = driver;
	memcpy((void *)inventory, (const void *)pointers, sizeof(pointers));
	for (uint32_t index = 0; index < THIN_TAILS; index++) {
		tails[index] = (struct execution_program){
			.row_count =
				THIN_TAIL_LEAST + index * LINEAR_MAXIMUM_ROWS,
			.kind = PROGRAM_FULL
		};
		inventory[before.program_count + index] = &tails[index];
	}
	engine.most_rows = LINEAR_MAXIMUM_ROWS;
	expect(engine_thin_prefix(&engine, FRONT_SMALLEST, TEST_KEPT_GRANULE) ==
		       0,
	       "a recipe whose thin rows are not known to keep their bits keeps none");
	engine.description.prefix_thin_qualified = 1;
	for (uint32_t tailed = 0; tailed <= 1u; tailed++) {
		if (tailed != 0)
			driver = (struct step_driver){
				.programs = inventory,
				.program_count =
					before.program_count + THIN_TAILS
			};
		for (uint32_t length = 1; length <= THIN_LONGEST; length++)
			for (uint32_t place = 0; place < length; place++) {
				uint32_t expected =
					length <= FRONT_SMALLEST ?
						place - place % TEST_KEPT_GRANULE :
						0;
				while (expected != 0 &&
				       ((length - expected) %
						LINEAR_MAXIMUM_ROWS ==
					1u) != (length % LINEAR_MAXIMUM_ROWS ==
						1u))
					expected -= TEST_KEPT_GRANULE;
				if (engine_thin_prefix(&engine, length,
						       place) != expected) {
					(void)fprintf(
						stderr,
						"prompt=%u place=%u expected=%u\n",
						length, place, expected);
					expect(false,
					       "a short prompt keeps the rows both reads run in thin forms");
					driver = before;
					return;
				}
			}
	}
	driver = before;
	expect(engine_thin_prefix(&engine, FRONT_SMALLEST, FRONT_SMALLEST) == 0,
	       "a whole prompt cannot be kept");
	engine.description.prefill_prefix_stable = 1;
	expect(engine_thin_prefix(&engine, FRONT_SMALLEST, TEST_KEPT_GRANULE) ==
		       0,
	       "the prefix-stable plan runs short rows in chunk programs");
	engine.description.prefill_prefix_stable = 0;
	engine.wide_rows = 0;
	engine.full_rows = 0;
	engine.cone_rows = 0;
	expect(engine_thin_prefix(&engine, LONG_PROMPT, MEDIUM_PROMPT) ==
		       MEDIUM_PROMPT - 1u,
	       "without chunks every prompt's rows run in thin steps");
	engine.cone_rows = TEST_CONE_ROWS;
	engine.wide_rows = sizes[sizeof(sizes) / sizeof(sizes[0]) - 1u];
	engine.full_rows = engine.wide_rows;
	engine.description.prefix_thin_qualified = 0;
}

static void server_policy(void)
{
	static const uint8_t no_image[SERVER_IMAGE_IDENTITY_BYTES] = { 0 };
	struct http_server server = {
		.engine = &engine,
		.histories = history_tokens,
		.description = { .context_token_limit = CONTEXT,
				 .session_slot_count = 1 },
		.exact_prefix_reuse = SERVER_PREFIX_COLD_PLAN,
		.model = test_engine_model_numbers
	};
	/* the run's per-slot tables, as a run starts them (server_tables) */
	if (server_tables(&server) != STATUS_OK) {
		expect(false, "the server takes its tables for one slot");
		return;
	}
	struct slot_history *const history = &server.slot_histories[0];
	*history = (struct slot_history){ .token_count = LONG_PROMPT,
					  .processed_count = LONG_PROMPT - 1u,
					  .reach_count = LONG_PROMPT,
					  .cold_prompt_count = LONG_PROMPT,
					  .decoder_from = LONG_DECODER };
	const uint32_t thin_boundary = LONG_PROMPT - TEST_KEPT_GRANULE;
	expect(server_prefix_kept(&server, 0, tokens, LONG_PROMPT, no_image) ==
		       thin_boundary,
	       "mode 2 actually retains an even prompt's cold THIN tail");
	history->reach_count = thin_boundary + TEST_KEPT_LAG + 1u;
	history->checkpoint_count = thin_boundary - TEST_KEPT_GRANULE + 1u;
	expect(server_prefix_kept(&server, 0, tokens, LONG_PROMPT, no_image) ==
		       0,
	       "an odd checkpoint cannot bypass the observed cold boundary");
	history->checkpoint_count = OFF_CHUNK_CHECKPOINT;
	expect(server_prefix_kept(&server, 0, tokens, LONG_PROMPT, no_image) ==
		       0,
	       "an even checkpoint inside a cold tail chunk also declines reuse");
	history->checkpoint_count = thin_boundary;
	expect(server_prefix_kept(&server, 0, tokens, LONG_PROMPT, no_image) ==
		       thin_boundary,
	       "a matching cold checkpoint remains eligible beyond ring reach");
	history->reach_count = LONG_PROMPT;
	history->checkpoint_count = 0;
	history_tokens[TEST_KEPT_GRANULE] = MISMATCH_TOKEN;
	expect(server_prefix_kept(&server, 0, tokens, LONG_PROMPT, no_image) ==
		       0,
	       "two shared template tokens do not replace a cold chunk boundary");
	history_tokens[TEST_KEPT_GRANULE] = 0;
	history->cold_prompt_count--;
	expect(server_prefix_kept(&server, 0, tokens, LONG_PROMPT, no_image) ==
		       0,
	       "a matching token history of another prompt length has no cold-plan provenance");
	server_tables_free(&server);
}

/* The run's tables (DESIGN_UNBOUNDED_SESSIONS.md §9): none before server_tables, all of them from it to
 * server_tables_free, none after; and a run whose start failed before its statistics' tables still opens, samples and
 * closes its statistics, each refusing quietly without them. */
#define STATS_OPENED_SECONDS 1.0
#define STATS_SAMPLED_SECONDS 1.0e9 /* past any sample period */
static void server_tables_lifecycle(void)
{
	struct http_server server = {
		.engine = &engine,
		.description = { .context_token_limit = CONTEXT,
				 .session_slot_count = 1 },
		.model = test_engine_model_numbers
	};
	expect(!server_tables_present(&server),
	       "a server has no run tables before its run starts");
	expect(server_tables(&server) == STATUS_OK &&
		       server_tables_present(&server),
	       "the run's tables exist from server_tables on");
	server_stats_open(&server, STATS_OPENED_SECONDS);
	server_stats_sample(&server, STATS_SAMPLED_SECONDS);
	server_stats_close(&server);
	expect(server.live_output == NULL &&
		       server.live.engine.slots_total == 0,
	       "statistics without their tables open, sample and close, and write no slot");
	server_tables_free(&server);
	expect(!server_tables_present(&server) && server.connection_limit == 0,
	       "no run table is left after server_tables_free");
}

/* The server's side of --prefix_reuse_tokens: a kept prefix below it stays only as far as the slot read it in thin
 * steps, where the engine keeps it, for a text prompt on a qualified recipe. */
static void server_thin_policy(void)
{
	static const uint8_t no_image[SERVER_IMAGE_IDENTITY_BYTES] = { 0 };
	static const uint8_t image[SERVER_IMAGE_IDENTITY_BYTES] = { 1 };
	struct http_server server = {
		.engine = &engine,
		.histories = history_tokens,
		.description = { .context_token_limit = CONTEXT,
				 .session_slot_count = 1 },
		.prefix_reuse_tokens = FRONT_SMALLEST,
		.model = test_engine_model_numbers
	};
	if (server_tables(&server) != STATUS_OK) {
		expect(false, "the server takes its tables for one slot");
		return;
	}
	struct slot_history *const history = &server.slot_histories[0];
	*history = (struct slot_history){ .token_count = THIN_PROMPT + 1u,
					  .processed_count = THIN_PROMPT,
					  .reach_count = THIN_PROMPT,
					  .thin_count = THIN_PROMPT };
	engine.description.prefix_thin_qualified = 1;
	expect(server_prefix_kept(&server, 0, tokens, THIN_PROMPT, no_image) ==
		       THIN_KEPT,
	       "a short prompt sent again keeps its thin tokens");
	history->thin_count = THIN_SOME;
	expect(server_prefix_kept(&server, 0, tokens, THIN_PROMPT, no_image) ==
		       THIN_SOME - 1u,
	       "a short prompt keeps no token behind the slot's thin ones");
	history->thin_count = 0;
	expect(server_prefix_kept(&server, 0, tokens, THIN_PROMPT, no_image) ==
		       0,
	       "tokens a chunk read are read again");
	server.prefix_reuse_tokens = 0;
	expect(server_prefix_kept(&server, 0, tokens, THIN_PROMPT, no_image) ==
		       THIN_KEPT,
	       "--prefix_reuse_tokens=0 keeps them whatever read them");
	server.prefix_reuse_tokens = FRONT_SMALLEST;
	history->thin_count = THIN_PROMPT;
	history->reach_count = THIN_KEPT + TEST_KEPT_LAG + 1u;
	history->checkpoint_count = THIN_KEPT;
	expect(server_prefix_kept(&server, 0, tokens, THIN_PROMPT, no_image) ==
		       THIN_KEPT,
	       "a checkpoint keeps thin tokens beyond the ring's reach");
	history->thin_count = THIN_KEPT - TEST_KEPT_GRANULE;
	expect(server_prefix_kept(&server, 0, tokens, THIN_PROMPT, no_image) ==
		       0,
	       "thin tokens that end before the checkpoint are out of the ring's reach");
	history->thin_count = THIN_PROMPT;
	history->reach_count = THIN_PROMPT;
	history->checkpoint_count = 0;
	memcpy(history->image_identity, image, sizeof(image));
	expect(server_prefix_kept(&server, 0, tokens, THIN_PROMPT, image) == 0,
	       "an image prompt's short prefix is read again");
	memcpy(history->image_identity, no_image, sizeof(no_image));
	engine.description.prefix_thin_qualified = 0;
	expect(server_prefix_kept(&server, 0, tokens, THIN_PROMPT, no_image) ==
		       0,
	       "a recipe not known to keep thin rows' bits reads them again");
	server_tables_free(&server);
}

int main(void)
{
	fixture();
	server_tables_lifecycle();
	static const uint32_t long_chunks[] = {
		0, 1024, 2048, 3072, 3328, 5888
	};
	static const uint32_t medium_chunks[] = { 0, 1792 };
	static const uint32_t short_chunks[] = { 0 };
	golden_trace(LONG_PROMPT, LONG_DECODER, long_chunks,
		     sizeof(long_chunks) / sizeof(long_chunks[0]),
		     LONG_THIN_FROM);
	golden_trace(MEDIUM_PROMPT, MEDIUM_DECODER, medium_chunks,
		     sizeof(medium_chunks) / sizeof(medium_chunks[0]),
		     MEDIUM_THIN_FROM);
	golden_trace(SHORT_PROMPT, SHORT_DECODER, short_chunks,
		     sizeof(short_chunks) / sizeof(short_chunks[0]),
		     SHORT_THIN_FROM);
	shared_fronts();
	thin_prefixes();
	server_policy();
	server_thin_policy();
	uint32_t answer = BAD_BOUNDARY;
	expect(engine_prefix_boundary(NULL, LONG_PROMPT, 0, 0, &answer) ==
			       STATUS_INVALID_ARGUMENT &&
		       answer == BAD_BOUNDARY,
	       "a bad engine leaves the output untouched");
	expect(engine_prefix_boundary(&engine, LONG_PROMPT, LONG_PROMPT, 0,
				      &answer) == STATUS_INVALID_ARGUMENT &&
		       answer == BAD_BOUNDARY,
	       "a complete prompt cannot be kept");
	expect(engine_prefix_boundary(&engine, LONG_PROMPT, 0, CONTEXT + 1u,
				      &answer) == STATUS_INVALID_ARGUMENT &&
		       answer == BAD_BOUNDARY,
	       "an invalid decoder boundary leaves output untouched");
	engine.description.session_slot_count = UNQUALIFIED_FLIGHTS;
	expect(boundary(LONG_PROMPT, LONG_PROMPT - 1u, 0) == 0,
	       "unreserved multi-slot prompt rows do not establish cold provenance");
	engine.description.prefill_first = 1;
	expect(boundary(LONG_PROMPT, LONG_PROMPT - 1u, 0) != 0,
	       "prefill_first reserves the prompt's chunks");
	engine.description.prefill_first = 0;
	engine.description.prefill_order = 1;
	expect(boundary(LONG_PROMPT, LONG_PROMPT - 1u, 0) != 0,
	       "an ordered head also reserves the prompt's chunks");
	engine.description.prefill_order = 0;
	engine.description.session_slot_count = 1;
	engine.description.prefill_fast_plan = 1;
	expect(boundary(LONG_PROMPT, LONG_PROMPT - 1u, 0) == 0,
	       "an unqualified fast plan declines reuse");
	engine.description.prefill_fast_plan = 0;
	engine.description.prefill_chunk_rows = STEP_FULL_GRANULE_ROWS;
	expect(boundary(LONG_PROMPT, LONG_PROMPT - 1u, 0) == 0,
	       "a static cap is outside the qualified cold-plan domain");
	engine.description.prefill_chunk_rows = 0;
	engine.description.prefill_decode_rows = STEP_FULL_GRANULE_ROWS;
	expect(boundary(LONG_PROMPT, LONG_PROMPT - 1u, 0) == 0,
	       "a decoder-dependent cap cannot establish fixed cold provenance");
	engine.description.prefill_decode_rows = 0;
	expect(boundary(LONG_PROMPT, LONG_PROMPT - 1u, 0) != 0,
	       "explicit zero caps restore fixed-plan boundary admission");
	engine.description.chunks_in_flight = UNQUALIFIED_FLIGHTS;
	expect(boundary(LONG_PROMPT, LONG_PROMPT - 1u, 0) == 0,
	       "an unqualified multi-flight plan declines reuse");
	(void)printf(
		"prefix_boundary_test: %d failures; every kept length for three golden cold traces\n",
		failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
