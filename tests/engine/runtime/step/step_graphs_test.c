/* SPDX-License-Identifier: AGPL-3.0-or-later */
#define TEST_STEP_FIXTURE_IMPLEMENTATION
#include "engine/runtime/step/step_images.h"
#include "support/step_graph_backend.h"
#include "support/step_model_numbers.h"
#include "step_draft_cases.h"
#include "engine/runtime/step/step_driver.h"
#include "engine/runtime/step/step_validation.h"

/* Prepared graph replay uses the same target-result and draft-tail boundary as eager runs. The target draw stays
 * intact after the tail, and an ordinary step neither replays that graph nor downloads a stale round. */
static void test_graph_device_round(void)
{
	context_text = "device round graph";
	test_graph_reset(BACKEND_MAXIMUM_GRAPHS);
	struct fixture fixture;
	struct segment_record segments[PROGRAMS][SEGMENTS + 1u];
	device_fixture_build(&fixture, segments, cards_open());
	device_draft_break = DEVICE_DRAFT_SOUND;
	expect_status(test_host_memory_backend_set_stand_in(
			      KERNEL_FILE_FILL, KERNEL_FILL_WORDS,
			      device_draft_stand_in, NULL),
		      STATUS_OK, "the graph's draft tail stand-in");
	struct step_driver *const driver = driver_of(&fixture, PROGRAMS);
	expect_status(step_graphs_prepare(driver), STATUS_OK,
		      "target and draft graphs prepared independently");
	const struct step_row_record rows[ROW_CAPACITY] = {
		{ 0, 1, 0, STEP_ROW_LOGITS | STEP_ROW_DRAFTS },
		{ 1, 1, 0, STEP_ROW_LOGITS | STEP_ROW_PROPOSED },
		{ DEVICE_DRAFT_EMITTED, 1, 0,
		  STEP_ROW_LOGITS | STEP_ROW_PROPOSED },
		{ 0, 1, 1, 0 }
	};
	struct step_row_result results[ROW_CAPACITY];
	expect_status(step_run_entry(driver, rows, ROW_CAPACITY, results),
		      STATUS_OK, "the prepared draft graph runs");
	struct step_round round = { 0 };
	expect_status(step_round_take(driver, &round), STATUS_OK,
		      "the prepared draft graph's round returned");
	expect(round.session_slot == 0 &&
		       round.emitted_count == DEVICE_DRAFT_EMITTED &&
		       round.anchor_token == results[1].token_id &&
		       round.proposal_count == TEST_MODEL_DRAFT_BLOCK,
	       "target results and the draft round survive replay together");
	const uint32_t replays = test_graph_replays;
	expect(replays == LAUNCH_RUNS + 1u,
	       "the target's runs and one distinct draft graph replay");
	expect_status(
		step_history_truncate(driver, 0, DEVICE_DRAFT_EMITTED, false),
		STATUS_OK, "the graph round's rejected suffix is truncated");
	const struct step_row_record ordinary = { DEVICE_DRAFT_EMITTED, 1, 0,
						  STEP_ROW_LOGITS };
	expect_status(step_run_entry(driver, &ordinary, 1, results), STATUS_OK,
		      "an ordinary step replays its target graphs alone");
	expect(test_graph_replays == replays + LAUNCH_RUNS,
	       "the ordinary step skips its draft graph");
	expect_status(step_round_take(driver, &round), STATUS_OK,
		      "the ordinary replay's empty round returned");
	expect(round.session_slot == STEP_NO_SESSION &&
		       round.proposal_count == 0,
	       "the ordinary graph replay exposes no stale draft record");
	step_driver_destroy(driver);
	test_graph_close();
}

/* The larger program of the fixture with a tail that drafts for both sessions, each round at its slot's place. */
struct draft_pair_program {
	struct kernel_launch launches[LAUNCHES_PER_CARD];
	struct program_card_record program_cards[CARDS];
	struct execution_program program;
};
static void device_pair_build(const struct fixture *fixture, uint32_t kernel,
			      struct draft_pair_program *pair)
{
	const uint32_t larger = PROGRAMS - 1u;
	const struct fill_record record = {
		.value = DEVICE_DRAFT_PAIR_OPERATION
	};
	pair->program = fixture->programs[larger];
	memcpy(pair->program_cards, fixture->program_cards[larger],
	       sizeof(pair->program_cards));
	memcpy(pair->launches, fixture->launches[larger][LAST_CARD],
	       sizeof(pair->launches));
	prepare_launch_fill(
		&pair->launches[pair->program_cards[LAST_CARD].launch_count -
				1u],
		kernel, pair->program.row_count, 1, 1, 0, &record,
		sizeof(record));
	pair->program_cards[LAST_CARD].launches = pair->launches;
	pair->program.cards = pair->program_cards;
	pair->program.draft_sessions = SESSIONS;
}

enum pair_mode { PAIR_EAGER, PAIR_PIPELINE, PAIR_GRAPHS, PAIR_MODES };
#define PAIR_PROGRAMS (PROGRAMS + 1u)

/* A driver of the fixture's programs and one that drafts for both sessions, in one of the three modes. */
static struct step_driver *pair_driver(const struct fixture *fixture,
				       const struct draft_pair_program *pair,
				       enum pair_mode mode)
{
	const struct execution_program *const programs[PAIR_PROGRAMS] = {
		fixture->pointers[0], fixture->pointers[1], &pair->program
	};
	/* the checked backend holds its copies back for one thread, a pipeline has several */
	const struct backend_operations *const backend =
		mode == PAIR_PIPELINE ? &test_host_memory_backend :
					&checked_backend;
	struct step_driver *driver = NULL;
	expect_status(step_driver_create(
			      backend, cards, programs, PAIR_PROGRAMS, engram,
			      &test_step_model_numbers, WAIT_LIMIT, &driver),
		      STATUS_OK, "a driver with a program of two rounds");
	if (mode == PAIR_GRAPHS)
		expect_status(step_graphs_prepare(driver), STATUS_OK,
			      "and its graphs");
	if (mode == PAIR_PIPELINE)
		expect_status(step_pipeline_start(driver, FRONT_DEPTH),
			      STATUS_OK, "and its pipeline");
	return driver;
}

/* The round of a session after a step: its own, of this step, with the draws of its rows and the block it asked for,
 * the second session's a shorter one. */
static void pair_round_expected(const struct step_driver *driver,
				uint32_t session, uint64_t sequence,
				int32_t last_token)
{
	struct step_round round = { 0 };
	expect_status(step_round_take_for_session(driver, session, &round),
		      STATUS_OK, "a session's round of a step of two");
	expect(round.session_slot == session && round.sequence == sequence &&
		       round.emitted_count == DEVICE_DRAFT_EMITTED &&
		       round.anchor_position == (int32_t)DEVICE_DRAFT_EMITTED &&
		       round.anchor_token == last_token &&
		       round.proposal_count == (session == 0 ?
							TEST_MODEL_DRAFT_BLOCK :
							DEVICE_DRAFT_SHORTER),
	       "it is the session's own");
}

/* Two sessions draft in one thin step: eagerly, through the pipeline and by graphs. Each gets the draws and the round
 * that two single steps give; a round broken in one field, or both in each other's places, ends the driver. */
static void test_pair_rounds(void)
{
	static struct fixture fixture; /* launches are aligned to 64 bytes */
	static struct draft_pair_program pair;
	static const struct step_row_record rows[ROW_CAPACITY] = {
		{ 0, 1, 0, STEP_ROW_LOGITS | STEP_ROW_DRAFTS },
		{ 0, POSITION_THREE, 1,
		  STEP_ROW_LOGITS | STEP_ROW_DRAFTS |
			  DEVICE_DRAFT_SHORTER << STEP_ROW_DRAFT_SHIFT },
		{ 1, 1, 0, STEP_ROW_LOGITS | STEP_ROW_PROPOSED },
		{ 1, POSITION_TWO, 1, STEP_ROW_LOGITS | STEP_ROW_PROPOSED }
	};
	context_text = "two rounds of one step";
	for (uint32_t mode = 0; mode < PAIR_MODES; mode++) {
		int32_t tokens[ROW_CAPACITY] = { 0 };
		for (uint32_t broken = 0; broken <= DEVICE_DRAFT_CORRUPTIONS;
		     broken++) {
			test_graph_reset(BACKEND_MAXIMUM_GRAPHS);
			static struct segment_record segments[PROGRAMS]
							     [SEGMENTS + 1u];
			const uint32_t kernel = cards_open();
			device_fixture_build(&fixture, segments, kernel);
			device_pair_build(&fixture, kernel, &pair);
			device_draft_swapped = broken ==
					       DEVICE_DRAFT_CORRUPTIONS;
			device_draft_break =
				(enum device_draft_corruption)broken;
			expect_status(test_host_memory_backend_set_stand_in(
					      KERNEL_FILE_FILL,
					      KERNEL_FILL_WORDS,
					      device_draft_stand_in, NULL),
				      STATUS_OK, "the pair's tail stand-in");
			struct step_driver *const driver = pair_driver(
				&fixture, &pair, (enum pair_mode)mode);
			struct step_row_result results[ROW_CAPACITY];
			if (broken != DEVICE_DRAFT_SOUND) {
				capture_begin();
				expect_status(
					step_run_entry(driver, rows,
						       ROW_CAPACITY, results),
					STATUS_DEVICE_ERROR,
					"a broken or a swapped round is refused");
				(void)capture_end();
				step_driver_destroy(driver);
				test_graph_close();
				continue;
			}
			const uint32_t *graphs = NULL, *single_graphs = NULL;
			expect(step_program_for_rows(driver, rows, ROW_CAPACITY,
						     &graphs) ==
					       &pair.program &&
				       step_program_for_rows(driver, rows + 1,
							     1,
							     &single_graphs) ==
					       fixture.pointers[0] &&
				       (graphs != NULL) ==
					       (mode == PAIR_GRAPHS) &&
				       (graphs == NULL ||
					graphs != single_graphs),
			       "only a step of two rounds takes the pair's program");
			struct step_row_record wrong[ROW_CAPACITY];
			memcpy(wrong, rows, sizeof(wrong));
			wrong[0].flags |= (TEST_MODEL_DRAFT_BLOCK + 1u)
					  << STEP_ROW_DRAFT_SHIFT;
			capture_begin();
			expect_status(step_run_entry(driver, wrong,
						     ROW_CAPACITY, results),
				      STATUS_INVALID_ARGUMENT,
				      "a longer block than the program's");
			memcpy(wrong, rows, sizeof(wrong));
			wrong[POSITION_TWO].flags |= STEP_ROW_DRAFTS;
			expect_status(step_run_entry(driver, wrong,
						     ROW_CAPACITY, results),
				      STATUS_INVALID_ARGUMENT,
				      "two rounds of one session");
			(void)capture_end();
			expect_status(step_run_entry(driver, rows, ROW_CAPACITY,
						     results),
				      STATUS_OK, "a step of two rounds");
			pair_round_expected(driver, 0, 1u,
					    results[POSITION_TWO].token_id);
			pair_round_expected(driver, 1u, 1u,
					    results[POSITION_THREE].token_id);
			for (uint32_t row = 0; row < ROW_CAPACITY; row++)
				tokens[row] = results[row].token_id;
			for (uint32_t session = 0; session < SESSIONS;
			     session++)
				expect_status(
					step_history_truncate(
						driver, session,
						DEVICE_DRAFT_EMITTED, false),
					STATUS_OK, "each rolls back alone");
			const struct step_row_record ordinary = {
				DEVICE_DRAFT_EMITTED, 1, 1, STEP_ROW_LOGITS
			};
			expect_status(step_run_entry(driver, &ordinary, 1,
						     results),
				      STATUS_OK, "an ordinary step behind it");
			struct step_round round;
			expect_status(
				step_round_take_for_session(driver, 1, &round),
				STATUS_INVALID_ARGUMENT,
				"which leaves no round of the pair behind");
			step_driver_destroy(driver);
			test_graph_close();
		}
		/* the same rows, a session a step */
		test_graph_reset(BACKEND_MAXIMUM_GRAPHS);
		static struct segment_record segments[PROGRAMS][SEGMENTS + 1u];
		const uint32_t kernel = cards_open();
		device_fixture_build(&fixture, segments, kernel);
		device_pair_build(&fixture, kernel, &pair);
		device_draft_swapped = false;
		device_draft_break = DEVICE_DRAFT_SOUND;
		expect_status(test_host_memory_backend_set_stand_in(
				      KERNEL_FILE_FILL, KERNEL_FILL_WORDS,
				      device_draft_stand_in, NULL),
			      STATUS_OK, "the single steps' stand-in");
		struct step_driver *const driver =
			pair_driver(&fixture, &pair, (enum pair_mode)mode);
		for (uint32_t session = 0; session < SESSIONS; session++) {
			const struct step_row_record own[] = {
				rows[session], rows[session + SESSIONS]
			};
			struct step_row_result results[SESSIONS];
			expect_status(step_run_entry(driver, own, SESSIONS,
						     results),
				      STATUS_OK, "a session's own step");
			pair_round_expected(driver, session, session + 1u,
					    results[1].token_id);
			expect(results[0].token_id == tokens[session] &&
				       results[1].token_id ==
					       tokens[session + SESSIONS],
			       "the draws of the step of two");
		}
		step_driver_destroy(driver);
		test_graph_close();
	}
}

/* The programs of two, three and four rounds of one row count share the target's graphs, and a step takes the one for
 * as many rounds as it has, whatever their order in the driver. */
#define SHARED_PROGRAMS (SHARED_STEP_MOST_USERS - SHARED_STEP_LEAST_USERS + 1u)
static void test_more_rounds(void)
{
	static struct fixture fixture;
	static struct segment_record segments[PROGRAMS][SEGMENTS + 1u];
	static struct draft_pair_program wide[SHARED_PROGRAMS];
	const struct execution_program *list[PROGRAMS + SHARED_PROGRAMS];
	context_text = "two, three and four drafts on the same driver";
	test_graph_reset(BACKEND_MAXIMUM_GRAPHS);
	const uint32_t kernel = cards_open();
	device_fixture_build(&fixture, segments, kernel);
	for (uint32_t i = 0; i < PROGRAMS; i++) {
		fixture.programs[i].limits.session_capacity =
			SHARED_STEP_MOST_USERS;
		list[i] = fixture.pointers[i];
	}
	for (uint32_t i = 0; i < SHARED_PROGRAMS; i++) {
		device_pair_build(&fixture, kernel, &wide[i]);
		wide[i].program.draft_sessions = SHARED_STEP_LEAST_USERS + i;
		list[PROGRAMS + SHARED_PROGRAMS - 1u - i] = &wide[i].program;
	}
	struct step_driver *driver = NULL;
	expect_status(step_driver_create(&checked_backend, cards, list,
					 PROGRAMS + SHARED_PROGRAMS, engram,
					 &test_step_model_numbers, WAIT_LIMIT,
					 &driver),
		      STATUS_OK, "a driver with three verifier counts");
	if (driver != NULL) {
		expect_status(step_graphs_prepare(driver), STATUS_OK,
			      "shared prefix and separate tails");
		expect(step_drafting_users(driver, ROW_CAPACITY) ==
			       SHARED_STEP_MOST_USERS,
		       "all widths prepared");
		struct step_row_record rows[SHARED_STEP_MOST_USERS] = { 0 };
		const uint32_t *base = NULL;
		for (uint32_t i = 0; i < SHARED_STEP_MOST_USERS; i++) {
			rows[i] = (struct step_row_record){
				0, 1, i, STEP_ROW_LOGITS | STEP_ROW_DRAFTS
			};
			if (i == 0)
				continue;
			const uint32_t *graphs = NULL;
			expect(step_program_for_rows(driver, rows, i + 1,
						     &graphs) ==
					       &wide[i - 1].program &&
				       graphs != NULL && graphs != base,
			       "each width selects its own tail");
			base = graphs;
		}
		step_driver_destroy(driver);
	}
	test_graph_close();
}

/* What a program of two rounds may not be. */
static void test_pair_program_refusals(void)
{
	static struct fixture fixture; /* launches are aligned to 64 bytes */
	static struct draft_pair_program pair;
	enum { PAIR_TWICE, PAIR_TOO_MANY, PAIR_NO_DRAFT, PAIR_REFUSALS };
	context_text = "programs of two rounds";
	for (uint32_t wrong = 0; wrong < PAIR_REFUSALS; wrong++) {
		test_graph_reset(BACKEND_MAXIMUM_GRAPHS);
		static struct segment_record segments[PROGRAMS][SEGMENTS + 1u];
		const uint32_t kernel = cards_open();
		device_fixture_build(&fixture, segments, kernel);
		device_pair_build(&fixture, kernel, &pair);
		pair.program.draft_sessions =
			wrong == PAIR_TOO_MANY ? SESSIONS + 1u : SESSIONS;
		pair.program.draft_segment_first =
			wrong == PAIR_NO_DRAFT ?
				pair.program.segment_count :
				pair.program.draft_segment_first;
		const struct execution_program *const programs[] = {
			fixture.pointers[0], fixture.pointers[1], &pair.program,
			&pair.program
		};
		struct step_driver *driver = NULL;
		capture_begin();
		expect_status(
			step_driver_create(
				&checked_backend, cards, programs,
				PAIR_PROGRAMS + (wrong == PAIR_TWICE ? 1u : 0u),
				engram, &test_step_model_numbers, WAIT_LIMIT,
				&driver),
			STATUS_INVALID_ARGUMENT,
			"two of them, more rounds than sessions, or no draft");
		(void)capture_end();
		expect(driver == NULL, "and no driver");
		step_driver_destroy(driver);
		test_graph_close();
	}
	/* Thin rounds need one mask bit a drafting turn even above the BATCH slot limit. */
	static const uint32_t capacities[] = {
		STEP_BATCH_MOST_SLOTS, STEP_BATCH_MOST_SLOTS + 1u,
		STEP_BATCH_RESULT_SPAN_MOST / STEP_ROUND_BYTES + 1u
	};
	for (uint32_t index = 0;
	     index < sizeof(capacities) / sizeof(capacities[0]); index++) {
		static struct segment_record segments[PROGRAMS][SEGMENTS + 1u];
		const uint32_t kernel = cards_open();
		device_fixture_build(&fixture, segments, kernel);
		device_pair_build(&fixture, kernel, &pair);
		pair.program.limits.session_capacity = capacities[index];
		/* Leave the streams in place even when the rounds alone exceed the former download limit. */
		pair.program_cards[LAST_CARD].result_offset = FAR_OFFSET;
		pair.program_cards[LAST_CARD].round_offset =
			FAR_OFFSET +
			(DEVICE_DRAFT_ROUND_OFFSET - RESULT_OFFSET);
		bool is_unsupported = false;
		const char *const problem =
			step_program_problem(&pair.program, &pair.program,
					     cards, engram, &is_unsupported);
		expect(problem == NULL,
		       "shared steps admit high session slots");
		test_graph_close();
	}
}

/* step_graph_full_cards names each card whose graphs filled: a capture of it answered BUSY (its table full; the
 * CUDA backend answers so for a graph that finds no card memory too), so its later segments run eager. */
static void test_graph_full_cards(void)
{
	static const uint32_t room[] = { 0, 1, BACKEND_MAXIMUM_GRAPHS };
	for (uint32_t pass = 0; pass < sizeof(room) / sizeof(room[0]); pass++) {
		context_text = "full graph cards";
		test_graph_reset(room[pass]);
		struct fixture fixture;
		struct segment_record segments[PROGRAMS][SEGMENTS + 1u];
		device_fixture_build(&fixture, segments, cards_open());
		struct step_driver *const driver =
			driver_of(&fixture, PROGRAMS);
		expect(step_graph_full_cards(driver) == 0u &&
			       step_graph_full_cards(NULL) == 0u,
		       "no card is full before the graphs, nor for no driver");
		expect_status(step_graphs_prepare(driver), STATUS_OK,
			      "the graphs prepared with the room given");
		const uint32_t full_cards = step_graph_full_cards(driver);
		for (uint32_t card = 0; card < CARDS; card++) {
			const bool refused = test_graph_capture_calls[card] >
					     test_graph_counts[card];
			expect(((full_cards >> card & 1u) != 0) == refused,
			       "a card is named full exactly when a capture of it answered BUSY");
		}
		expect((full_cards != 0) ==
			       (room[pass] != BACKEND_MAXIMUM_GRAPHS),
		       "no room fills the cards, the whole table none");
		step_driver_destroy(driver);
		test_graph_close();
	}
}

static void test_graph_equivalence(void)
{
	static const uint32_t room[] = { 0, BACKEND_MAXIMUM_GRAPHS, 1, 0 };
	static const uint32_t expected[] = { 0,
					     TEST_GRAPH_REPLAYED_STEPS *
						     LAUNCH_RUNS,
					     TEST_GRAPH_PARTIAL_RUNS, 0 };
	for (uint32_t pass = 0; pass < sizeof(room) / sizeof(room[0]); pass++) {
		test_graph_reset(room[pass]);
		test_graph_save_eager = pass == 0;
		test_step_use_graphs = pass != 0;
		test_step_observe = test_graph_observe;
		test_graph_expected_replays = expected[pass];
		test_steps();
		for (uint32_t card = 0; card < CARDS; card++) {
			expect(test_graph_capture_calls[card] <=
				       room[pass] + 1u,
			       "first BUSY prevents further attempts on that card, including subsequent programs");
		}
	}
	test_step_use_graphs = false;
	test_step_observe = NULL;
}

#define INTERLEAVED_REPLAYS \
	24u /* the plan's runs: a front step's two (cards 0 and 1), another's six */

/* The interleaved model (step_interleaved.h), a card visited twice a step, eager and then with every run a graph: the
 * same complete work records and arena bytes. */
static void test_graph_interleaved(void)
{
	for (uint32_t pass = 0; pass <= 1u; pass++) {
		test_graph_reset(BACKEND_MAXIMUM_GRAPHS);
		test_graph_save_eager = pass == 0;
		test_step_use_graphs = pass != 0;
		test_step_observe = test_graph_observe;
		test_graph_expected_replays = pass == 0 ? 0 :
							  INTERLEAVED_REPLAYS;
		interleaved_eager_steps();
	}
	test_step_use_graphs = false;
	test_step_observe = NULL;
}

static struct step_driver *test_graph_driver(struct fixture *fixture)
{
	fixture_build(fixture, cards_open());
	return driver_of(fixture, PROGRAMS);
}

static void test_graph_simple_step(struct step_driver *driver,
				   uint32_t position)
{
	const struct step_row_record row = { (int32_t)position, 1, 0,
					     STEP_ROW_LOGITS };
	step_expecting(driver, &row, 1, 1);
}

/* step_spare_rows: with room for one program's graphs a card the spare program is left out, and every graph of the
 * other is there; with room for both it runs with its own. Not named: the driver's order, as ever. */
static void test_graph_spare(void)
{
	enum { SPARE_FITS, SPARE_LEFT_OUT, SPARE_ALL_FULL, SPARE_NOT_NAMED };
	uint32_t runs = 0; /* a program's most graphs a card */
	for (uint32_t pass = SPARE_FITS; pass <= SPARE_NOT_NAMED; pass++) {
		context_text = "a spare program";
		test_graph_reset(pass == SPARE_FITS ? BACKEND_MAXIMUM_GRAPHS :
				 pass == SPARE_ALL_FULL ? runs - 1u :
							  runs);
		struct fixture fixture;
		struct step_driver *const driver = test_graph_driver(&fixture);
		step_spare_rows(NULL, 1u);
		step_spare_rows(driver, ROW_CAPACITY); /* the largest */
		if (pass != SPARE_NOT_NAMED)
			step_spare_rows(driver, 1u);
		expect_status(step_graphs_prepare(driver), STATUS_OK,
			      "the graphs prepared with a spare program");
		step_spare_rows(driver, 1u); /* too late */
		for (uint32_t card = 0; pass == SPARE_FITS && card < CARDS;
		     card++)
			runs = test_graph_counts[card] / PROGRAMS > runs ?
				       test_graph_counts[card] / PROGRAMS :
				       runs;
		const bool left_out = pass == SPARE_LEFT_OUT ||
				      pass == SPARE_ALL_FULL;
		const uint32_t *graphs = NULL;
		expect(step_spare_left_out(driver) == left_out &&
			       step_program_of(driver, 1u, false, &graphs) ==
				       fixture.pointers[left_out ? 1 : 0],
		       "a spare program is left out exactly where a card is full");
		expect((step_graph_full_cards(driver) != 0) ==
			       (pass == SPARE_ALL_FULL ||
				pass == SPARE_NOT_NAMED),
		       "a card is full of the other programs' graphs, not of a spare one's");
		const struct step_row_record row = { 0, 1, 0, STEP_ROW_LOGITS };
		step_expecting(driver, &row, 1, left_out ? ROW_CAPACITY : 1u);
		expect((test_graph_replays == LAUNCH_RUNS) ==
			       (pass != SPARE_ALL_FULL),
		       "every run of the step's program is a graph where the others' fit");
		step_driver_destroy(driver);
		test_graph_close();
	}
	expect(!step_spare_left_out(NULL), "no driver leaves nothing out");
}

static void test_graph_refusals(void)
{
	struct fixture fixture;
	expect_status(step_graphs_prepare(NULL), STATUS_INVALID_ARGUMENT,
		      "NULL preparation");
	for (uint32_t missing = 0; missing < PROGRAMS; missing++) {
		test_graph_reset(BACKEND_MAXIMUM_GRAPHS);
		struct step_driver *driver = NULL;
		fixture_build(&fixture, cards_open());
		struct backend_operations backend = checked_backend;
		backend.graph_capture = missing == 0 ? NULL :
						       backend.graph_capture;
		backend.graph_run = missing != 0 ? NULL : backend.graph_run;
		expect_status(step_driver_create(&backend, cards,
						 fixture.pointers, PROGRAMS,
						 engram,
						 &test_step_model_numbers,
						 WAIT_LIMIT, &driver),
			      STATUS_OK, "eager backend still admitted");
		expect_status(step_graphs_prepare(driver), STATUS_UNSUPPORTED,
			      "missing graph entry");
		expect_status(step_graphs_prepare(driver),
			      STATUS_INVALID_ARGUMENT, "attempt consumed");
		test_graph_simple_step(driver, 0);
		step_driver_destroy(driver);
		test_graph_close();
	}
	test_graph_reset(BACKEND_MAXIMUM_GRAPHS);
	struct step_driver *driver = test_graph_driver(&fixture);
	test_graph_simple_step(driver, 0);
	expect_status(step_graphs_prepare(driver), STATUS_INVALID_ARGUMENT,
		      "startup boundary enforced");
	step_driver_destroy(driver);
	test_graph_close();
	test_graph_reset(BACKEND_MAXIMUM_GRAPHS);
	driver = test_graph_driver(&fixture);
	uint32_t untouched = UINT32_MAX;
	const uint64_t before = test_host_memory_backend_work_count();
	struct kernel_launch invalid = fixture.launches[0][0][0];
	invalid.grid[0] = 0;
	expect_status(
		test_graph_capture(cards[0], &invalid, 1, &untouched),
		STATUS_INVALID_ARGUMENT,
		"invalid capture table does not execute an earlier entry");
	expect_status(test_graph_run(cards[0], 0), STATUS_INVALID_ARGUMENT,
		      "uncaptured graph refused");
	expect(untouched == UINT32_MAX &&
		       test_host_memory_backend_work_count() == before,
	       "invalid graph arguments leave scalar output and work untouched");
	step_driver_destroy(driver);
	fixture.launches[0][0][0].grid[0] = 0;
	driver = driver_of(&fixture, PROGRAMS);
	expect_status(step_graphs_prepare(driver), STATUS_INVALID_ARGUMENT,
		      "invalid launch table is refused by capture");
	expect(test_host_memory_backend_work_count() == before,
	       "invalid preparation runs no model work");
	step_driver_destroy(driver);
	test_graph_close();
#if CHECKING_HOOKS_ENABLED
	test_graph_reset(BACKEND_MAXIMUM_GRAPHS);
	driver = test_graph_driver(&fixture);
	expect(fault_arm("step_graph_memory", 1),
	       "graph allocation fault armed");
	expect_status(step_graphs_prepare(driver), STATUS_OUT_OF_MEMORY,
		      "startup allocation fails");
	expect(fault_disarm() == 1, "allocation fault consumed");
	test_graph_simple_step(driver, 0);
	step_driver_destroy(driver);
	test_graph_close();
#endif
}

/* A one-row step in its second form, with or without graphs of it. */
static void test_graph_beside_step(struct step_driver *driver,
				   uint32_t position, bool has_graphs)
{
	const struct step_row_record row = { (int32_t)position, 1, 0,
					     STEP_ROW_LOGITS };
	const uint32_t *graphs = NULL;
	const uint32_t replays = test_graph_replays;
	step_beside_programs_take(driver, true);
	const struct execution_program *const taken =
		step_program_for_rows(driver, &row, 1, &graphs);
	expect(driver->beside_programs != NULL &&
		       taken == driver->beside_programs[0] && graphs != NULL &&
		       graphs == driver->beside_graphs,
	       "a step beside decoders takes its second form and that form's own graphs");
	test_graph_simple_step(driver, position);
	expect(test_graph_replays == replays + (has_graphs ? LAUNCH_RUNS : 0u),
	       "a second form replays every run it has a graph of, and runs the others eager");
	step_beside_programs_take(driver, false);
	expect(step_program_for_rows(driver, &row, 1, &graphs) ==
			       driver->programs[0] &&
		       graphs == driver->run_graphs,
	       "a step on its own keeps the base program's graphs");
	const uint32_t base_replays = test_graph_replays;
	test_graph_simple_step(driver, position + 1u);
	expect(test_graph_replays == base_replays + LAUNCH_RUNS,
	       "and replays them");
}

/* step_beside_graphs_prepare: the one-row program has a second form, the other none. With room for its graphs, with
 * none left behind the base programs', and its allocation refused. */
static void test_graph_beside_forms(void)
{
	struct fixture fixture;
	expect_status(step_beside_graphs_prepare(NULL), STATUS_INVALID_ARGUMENT,
		      "no driver");
	for (uint32_t has_room = 0; has_room <= 1u; has_room++) {
		context_text = "graphs of the second forms";
		test_graph_reset(BACKEND_MAXIMUM_GRAPHS);
		struct step_driver *const driver = test_graph_driver(&fixture);
		struct execution_program beside = fixture.programs[0];
		const struct execution_program *const forms[PROGRAMS] = {
			&beside
		};
		expect_status(step_beside_graphs_prepare(driver),
			      STATUS_INVALID_ARGUMENT,
			      "not before the base programs' graphs");
		expect_status(step_beside_programs_attach(driver, forms, NULL,
							  PROGRAMS),
			      STATUS_OK, "a second form attached");
		expect_status(step_graphs_prepare(driver), STATUS_OK,
			      "the base programs' graphs");
		uint32_t base_counts[CARDS], captured = 0;
		memcpy(base_counts, test_graph_counts, sizeof(base_counts));
#if CHECKING_HOOKS_ENABLED
		expect(fault_arm("step_graph_memory", 1),
		       "the second forms' graph table is refused");
		expect_status(step_beside_graphs_prepare(driver),
			      STATUS_OUT_OF_MEMORY, "its status");
		expect(fault_disarm() == 1u && driver->beside_graphs == NULL &&
			       driver->failure == STATUS_OK,
		       "and the driver is as it was");
#endif
		test_graph_room = has_room != 0 ? BACKEND_MAXIMUM_GRAPHS : 0u;
		expect_status(step_beside_graphs_prepare(driver), STATUS_OK,
			      "the second form's graphs");
		for (uint32_t card = 0; card < CARDS; card++) {
			captured += test_graph_counts[card] - base_counts[card];
			expect(!test_graph_pending[card],
			       "every capture's upload retired");
		}
		expect(captured == (has_room != 0 ? LAUNCH_RUNS : 0u) &&
			       (step_graph_full_cards(driver) == 0) ==
				       (has_room != 0),
		       "a graph for each of its runs, or its cards named full");
		expect_status(step_beside_graphs_prepare(driver),
			      STATUS_INVALID_ARGUMENT, "once");
		test_graph_beside_step(driver, 0, has_room != 0);
		step_driver_destroy(driver);
		test_graph_close();
	}
	test_graph_reset(BACKEND_MAXIMUM_GRAPHS);
	struct step_driver *const plain = test_graph_driver(&fixture);
	expect_status(step_graphs_prepare(plain), STATUS_OK,
		      "graphs without second forms");
	expect_status(step_beside_graphs_prepare(plain), STATUS_OK,
		      "no second form: nothing to capture");
	expect(plain->beside_graphs == NULL, "and no table");
	step_driver_destroy(plain);
	test_graph_close();
}

static void test_graph_partial_refusals(void)
{
	static const result_status refusals[] = { STATUS_INVALID_ARGUMENT,
						  STATUS_UNSUPPORTED,
						  STATUS_OUT_OF_MEMORY };
	struct fixture fixture;
	for (uint32_t refusal = 0;
	     refusal < sizeof(refusals) / sizeof(refusals[0]); refusal++) {
		test_graph_reset(BACKEND_MAXIMUM_GRAPHS);
		struct step_driver *const driver = test_graph_driver(&fixture);
		test_graph_failure_card = 1;
		test_graph_capture_answer = refusals[refusal];
		expect_status(step_graphs_prepare(driver), refusals[refusal],
			      "partial preparation not published");
		expect(!test_graph_pending[0] && !test_graph_pending[1],
		       "earlier graph uploads drained after refusal");
		const uint32_t owned =
			test_graph_owned[0] + test_graph_owned[1];
		test_graph_simple_step(driver, 0);
		expect(test_graph_replays == 0,
		       "refused preparation leaves every run eager");
		expect_status(step_graphs_prepare(driver),
			      STATUS_INVALID_ARGUMENT,
			      "no retry consumes slots");
		step_driver_destroy(driver);
		expect(owned != 0 && owned == test_graph_owned[0] +
						      test_graph_owned[1],
		       "abandoned graphs remain card-owned after driver destruction");
		test_graph_close();
	}
}

static void test_graph_repeated_drivers(void)
{
	struct fixture fixture;
	test_graph_reset(BACKEND_MAXIMUM_GRAPHS);
	fixture_build(&fixture, cards_open());
	for (uint32_t creation = 0; creation <= BACKEND_MAXIMUM_GRAPHS;
	     creation++) {
		struct step_driver *const driver =
			driver_of(&fixture, PROGRAMS);
		expect_status(step_graphs_prepare(driver), STATUS_OK,
			      "same-card repeated creation is bounded");
		step_driver_destroy(driver);
	}
	for (uint32_t card = 0; card < CARDS; card++) {
		expect(test_graph_counts[card] == BACKEND_MAXIMUM_GRAPHS &&
			       test_graph_owned[card] == BACKEND_MAXIMUM_GRAPHS,
		       "driver destruction never releases a graph slot or exceeds card capacity");
	}
	struct step_driver *const eager = driver_of(&fixture, PROGRAMS);
	expect_status(step_graphs_prepare(eager), STATUS_OK,
		      "exhausted cards retain eager service");
	const uint32_t replays_before = test_graph_replays;
	test_graph_simple_step(eager, 0);
	expect(test_graph_replays == replays_before,
	       "fully exhausted new driver submits no graph");
	step_driver_destroy(eager);
	test_graph_close();
}

/* Tiny, semantically unused copies still split coalesced runs. There are more runs on card 1 than graph slots;
 * the first fixed-capacity prefix is prepared, the remainder is eager, without rewriting or dropping a hand-off. */
static void test_graph_many_splits(void)
{
	struct fixture fixture;
	struct kernel_launch launches[TEST_GRAPH_SPLIT_RUNS];
	struct segment_record segments[TEST_GRAPH_SPLIT_SEGMENTS];
	struct hand_off_record hand_offs[TEST_GRAPH_SPLIT_SEGMENTS];
	for (uint32_t pass = 0; pass < PROGRAMS; pass++) {
		test_graph_reset(BACKEND_MAXIMUM_GRAPHS);
		fixture_build(&fixture, cards_open());
		segments[0] = fixture.segments[0][SEGMENT_EMBED];
		hand_offs[0] = fixture.hand_offs[0][HAND_OFF_TO_SECOND];
		for (uint32_t run = 0; run < TEST_GRAPH_SPLIT_RUNS; run++) {
			launches[run] = fixture.launches[0][1][0];
			segments[run + 1u] = (struct segment_record){
				.card = 1,
				.layer = SEGMENT_NO_LAYER,
				.first_launch = run,
				.launch_count = 1
			};
			hand_offs[run + 1u] = (struct hand_off_record){
				.source_offset = STREAMS_OFFSET,
				.destination_offset = FAR_OFFSET,
				.byte_count = sizeof(uint64_t),
				.from_card = 1,
				.to_card = 0,
				.after_segment = run + 1u
			};
		}
		segments[TEST_GRAPH_SPLIT_SEGMENTS - 1u] =
			fixture.segments[0][SEGMENT_SAMPLE];
		segments[TEST_GRAPH_SPLIT_SEGMENTS - 1u].first_launch = 0;
		segments[TEST_GRAPH_SPLIT_SEGMENTS - 1u].launch_count =
			TEST_GRAPH_TERMINAL_SEGMENTS;
		hand_offs[TEST_GRAPH_SPLIT_SEGMENTS - 1u] =
			fixture.hand_offs[0][HAND_OFF_TO_LAST];
		hand_offs[TEST_GRAPH_SPLIT_SEGMENTS - 1u].after_segment =
			TEST_GRAPH_SPLIT_RUNS;
		fixture.program_cards[0][1].launches = launches;
		fixture.program_cards[0][1].launch_count =
			TEST_GRAPH_SPLIT_RUNS;
		fixture.programs[0].segments = segments;
		fixture.programs[0].segment_count = TEST_GRAPH_SPLIT_SEGMENTS;
		fixture.programs[0].draft_segment_first =
			TEST_GRAPH_SPLIT_SEGMENTS;
		fixture.programs[0].hand_offs = hand_offs;
		fixture.programs[0].hand_off_count = TEST_GRAPH_SPLIT_SEGMENTS;
		struct step_driver *const driver = driver_of(&fixture, 1);
		if (pass != 0) {
			expect_status(step_graphs_prepare(driver), STATUS_OK,
				      "many split runs prepare bounded prefix");
		}
		const struct step_row_record row = { 0, 1, 0, STEP_ROW_LOGITS };
		struct step_row_result result = { 0 };
		expect_status(step_run_entry(driver, &row, 1, &result),
			      STATUS_OK, "many split runs complete");
		uint64_t stream = stream_after_layer(EMBED_MULTIPLIER + 1u, 0);
		for (uint32_t run = 0; run < TEST_GRAPH_SPLIT_RUNS; run++) {
			stream = stream_after_layer(stream, 1);
		}
		stream = stream_after_layer(stream, LAST_CARD);
		expect(result.token_id == (int32_t)(stream % VOCABULARY) &&
			       result.logit == (float)(stream % LOGIT_MODULUS),
		       "capacity fallback does not skip a launch or small splitting copy");
		if (pass != 0) {
			expect(test_graph_counts[1] == BACKEND_MAXIMUM_GRAPHS &&
				       test_graph_capture_calls[1] ==
					       BACKEND_MAXIMUM_GRAPHS + 1u,
			       "metadata splits exhaust precisely the fixed card capacity, then stop capture attempts");
		}
		test_graph_save_eager = pass == 0;
		test_graph_expected_replays =
			pass == 0 ? 0 :
				    BACKEND_MAXIMUM_GRAPHS +
					    TEST_GRAPH_TERMINAL_SEGMENTS;
		test_graph_observe();
		step_driver_destroy(driver);
		test_graph_close();
	}
}

static void test_graph_sticky(struct step_driver *driver, result_status failure)
{
	const struct step_row_record row = { TEST_GRAPH_NEXT_POSITION, 1, 0,
					     STEP_ROW_LOGITS };
	struct step_row_result result = { 0 };
	const struct step_session settings =
		step_session_make(0, 0.0f, 1.0f, 0);
	const uint64_t before = test_host_memory_backend_work_count();
	expect_status(step_run_entry(driver, &row, 1, &result), failure,
		      "failed driver refuses further work");
	expect_status(step_session_set(driver, 0, &settings), failure,
		      "failed driver refuses settings");
	expect_status(step_graphs_prepare(driver), failure,
		      "failed driver refuses capture retries");
	expect(test_host_memory_backend_work_count() == before,
	       "failure latch prevents further submissions");
}

static void test_graph_failures(void)
{
	struct fixture fixture;
	for (uint32_t scenario = 0; scenario < CARDS; scenario++) {
		test_graph_reset(BACKEND_MAXIMUM_GRAPHS);
		struct step_driver *const driver = test_graph_driver(&fixture);
		test_graph_failure_card = scenario == 0 ? 1u : CARDS;
		test_graph_capture_answer = STATUS_DEVICE_ERROR;
		test_graph_wait_answers[0] = scenario == 1 ? STATUS_TIMED_OUT :
							     STATUS_OK;
		test_graph_invalid_handle_card = scenario == LAST_CARD ? 1u :
									 CARDS;
		const result_status expected =
			scenario == 1 ? STATUS_TIMED_OUT : STATUS_DEVICE_ERROR;
		expect_status(
			step_graphs_prepare(driver), expected,
			"capture/upload, bounded upload completion, and invalid returned handle failclosed");
		expect(test_graph_wait_calls[0] != 0,
		       "an earlier card is drained after a later capture failure");
		test_graph_sticky(driver, expected);
		step_driver_destroy(driver);
		expect((scenario == LAST_CARD) ==
			       (test_graph_retired_count == 0),
		       "unknown completion retires staging; invalid handle with proved completion can free it");
		test_graph_close();
	}
	test_graph_reset(BACKEND_MAXIMUM_GRAPHS);
	struct step_driver *const driver = test_graph_driver(&fixture);
	expect_status(step_graphs_prepare(driver), STATUS_OK,
		      "replay failure fixture prepared");
	test_graph_simple_step(driver, 0);
#if CHECKING_HOOKS_ENABLED
	uint32_t history_before[CONTEXT] = { 0 },
		 history_after[CONTEXT] = { 0 }, count_before = 0,
		 count_after = 0;
	expect_status(step_committed_history_read(driver, 0, history_before,
						  CONTEXT, &count_before),
		      STATUS_OK, "committed history witnessed after success");
#endif
	test_graph_replay_failure = true;
	const struct step_row_record row = { TEST_GRAPH_NEXT_POSITION,
					     POSITION_TWO, 0, STEP_ROW_LOGITS };
	struct step_row_result result = { 0 };
	capture_begin();
	expect_status(step_run_entry(driver, &row, 1, &result),
		      STATUS_DEVICE_ERROR, "replay submission fails");
	const uint32_t logged = capture_end();
	expect(logged == TEST_LOG_EXPECTED_LINES(1u),
	       "required failure status remains and optional release logs vanish");
#if CHECKING_HOOKS_ENABLED
	expect_status(
		step_committed_history_read(driver, 0, history_after, CONTEXT,
					    &count_after),
		STATUS_OK,
		"poisoned driver's committed state remains observable only in checking builds");
	expect(count_before == 1 && count_before == count_after &&
		       memcmp(history_before, history_after,
			      sizeof(history_before)) == 0,
	       "failed graph step commits neither input token nor token count");
#endif
	test_graph_sticky(driver, STATUS_DEVICE_ERROR);
	step_driver_destroy(driver);
	expect(test_graph_retired_count != 0 && test_graph_pending[1],
	       "failed replay cannot free staging or claim completion");
	test_graph_close();
}

#define TEST_FLIGHT_BANKS 3u

/* The factory shares non-THIN pointers. Distinct THIN pointers still capture separately, while a shared
 * pointer borrows bank0's handles, including eager zeros after the first BUSY on a card. */
static void test_shared_flight_graphs(void)
{
	static const uint32_t room[] = { BACKEND_MAXIMUM_GRAPHS, 1 };
	for (size_t pass = 0; pass < sizeof(room) / sizeof(room[0]); pass++) {
		test_graph_reset(room[pass]);
		struct fixture fixture;
		struct step_driver *const driver = test_graph_driver(&fixture);
		if (driver == NULL)
			return;
		struct execution_program distinct[TEST_FLIGHT_BANKS];
		driver->flight_programs =
			(const struct execution_program **)calloc(
				(size_t)(TEST_FLIGHT_BANKS * PROGRAMS),
				sizeof(*driver->flight_programs));
		expect(driver->flight_programs != NULL,
		       "flight graph pointer fixture allocated");
		if (driver->flight_programs == NULL) {
			step_driver_destroy(driver);
			test_graph_close();
			return;
		}
		driver->flight_bank_count = TEST_FLIGHT_BANKS;
		for (uint32_t bank = 0; bank < TEST_FLIGHT_BANKS; bank++) {
			distinct[bank] = *driver->programs[0];
			driver->flight_programs[(size_t)bank * PROGRAMS] =
				bank == 0 ? driver->programs[0] :
					    &distinct[bank];
			driver->flight_programs[(size_t)bank * PROGRAMS + 1u] =
				driver->programs[1];
		}
		expect_status(step_graphs_prepare(driver), STATUS_OK,
			      "shared flight graphs prepare");
		if (pass == 0) {
			uint32_t total = 0;
			for (uint32_t card = 0; card < CARDS; card++)
				total += test_graph_counts[card];
			expect(total == (TEST_FLIGHT_BANKS + 1u) * LAUNCH_RUNS,
			       "only distinct programs consume new graph handles");
		}
		for (uint32_t bank = 1; bank < TEST_FLIGHT_BANKS; bank++) {
			const size_t offset =
				fixture.pointers[0]->segment_count;
			expect(driver->run_graphs != NULL &&
				       memcmp(driver->run_graphs + offset,
					      driver->run_graphs +
						      (size_t)bank *
							      driver->flight_graph_stride +
						      offset,
					      (size_t)fixture.pointers[1]
							      ->segment_count *
						      sizeof(*driver->run_graphs)) ==
					       0,
			       "shared graph handles and eager fallbacks equal bank0");
		}
		step_driver_destroy(driver);
		test_graph_close();
	}
}

#include "support/step_graph_failure_cases.h"

int main(void)
{
	(void)setvbuf(stdout, NULL, _IOLBF, 0);
	checked_backend = test_host_memory_backend;
	checked_backend.download_begin = test_graph_download;
	checked_backend.upload_begin = test_graph_upload;
	checked_backend.upload_wait = test_graph_upload_wait;
	checked_backend.launch_run = checked_launch_run;
	checked_backend.launch_wait = test_graph_launch_wait;
	checked_backend.graph_capture = test_graph_capture;
	checked_backend.graph_run = test_graph_run;
	checked_backend.staging_retire = test_graph_retire;
	capture_descriptor = mkstemp(capture_path);
	error_stream_descriptor = dup(STDERR_FILENO);
	if (capture_descriptor < 0 || error_stream_descriptor < 0 ||
	    unlink(capture_path) != 0) {
		return EXIT_FAILURE;
	}
	expect_status(test_engram_pack_open(&engram_pack, &engram), STATUS_OK,
		      "n-gram tables open");
	test_graph_full_cards();
	test_graph_spare();
	test_graph_equivalence();
	test_graph_interleaved();
	test_graph_refusals();
	test_graph_beside_forms();
	test_graph_partial_refusals();
	test_graph_repeated_drivers();
	test_graph_many_splits();
	test_graph_failures();
	test_graph_api_failure_cases();
	test_graph_device_round();
	test_pair_rounds();
	test_more_rounds();
	test_pair_program_refusals();
	test_shared_flight_graphs();
	expect(test_host_memory_backend_open_card_count() == 0 &&
		       test_host_memory_backend_staging_block_count() == 0,
	       "all real fake-backend allocations retire after their owning cards close");
	engram_close(engram);
	free(engram_pack);
	(void)close(capture_descriptor);
	(void)close(error_stream_descriptor);
	(void)printf("step_graphs_test: %s\n",
		     failures == 0 ? "passed" : "FAILED");
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
