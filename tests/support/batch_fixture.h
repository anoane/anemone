/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * batch_fixture.h: an engine (front_end_seam.h) over a step driver on the backend in host memory, and tables of a
 * tokenizer of bytes, for the tests of the engine and the server. Test support: no part of the engine.
 *
 * Contract:
 *   - test_batch_open resets the backend, opens one card of class 80, programs of 1 and the engine's rows, a driver
 *     (with its pipeline) and an engine named TEST_BATCH_MODEL as test_batch_set_engine last said (by default one
 *     slot, no pipeline, TEST_BATCH_ROWS rows, no speculation); test_batch_close destroys them all (NULL-safe).
 *   - The card's one launch is a stand-in model, which keeps a byte a position of each session (its state): the low
 *     byte of the token a row read there, written before the row draws, at TEST_BATCH_STATE_POSITIONS positions a
 *     slot, or as test_batch_set_ring last said (a position beyond takes the slot of its remainder: a ring). Each
 *     step first sleeps the step delay, and is counted. A row that asks for logits draws, with the row's position as
 *     its logit:
 *       the scripts (the default; one slot): a step that begins at position 0 begins its script again; each row draws
 *       the next token of the script the session's seed names (scripts[seed % count], read up to
 *       TEST_BATCH_END_TOKEN), the end token past its end. The scripts (one at least, whatever the model) must
 *       outlive the engine.
 *       the function model (test_batch_set_function_model): a function of the session's state and settings alone,
 *       so that any steps that read the same tokens draw the same: with a copy period, the byte the state holds that
 *       many positions before the next position (0 before position 0); else a hash of the seed (where the temperature
 *       is above 0), the position and the state's bytes at the row's position and the TEST_BATCH_WINDOW - 1 (or
 *       test_batch_set_ring's window - 1) before it (0 before position 0), which is the end token one time in
 *       TEST_BATCH_END_ODDS, else a byte.
 *   - test_batch_set_cone, before an open: its programs carry a front (model_program.h) of one launch before the
 *     model's, which follows the rows' positions for the scripts and computes nothing, and a cone of cone_rows rows,
 *     which the engine's description names (0, the default: no front). test_batch_rows_seen counts the rows the
 *     model's launch read since the open.
 *   - A snapshot holds a session's state, a byte a token.
 *   - test_batch_tables: the 256 byte tokens, then TEST_BATCH_REASONING_END_TOKEN "</think>",
 *     TEST_BATCH_END_TOKEN "<END>" and TEST_BATCH_REASONING_BEGIN_TOKEN "<think>": no merge, one block of no
 *     class. The caller frees them.
 *   - test_batch_set_interleaved, before an open: with a depth (2 to STEP_PIPELINE_MOST) the programs run
 *     on two cards, card 0 visited twice a step (model_program.h's visits) in a pipeline of that depth: card 0 puts
 *     each
 *     row's token plus position down, card 1 holds them to its own rows and adds one, card 0's model holds what comes
 *     back to its rows of the step (a visit that read another step's rows faults); no front. 0, the default: the one
 *     card. test_batch_set_fault_position: the model faults on a row at that position (UINT32_MAX: none; an open
 *     resets it), so the card fails and the step with it.
 */
#ifndef TEST_BATCH_FIXTURE_H
#define TEST_BATCH_FIXTURE_H

#include <stdbool.h>
#include <stdint.h>

#include "engine/runtime/scheduler/front_end_seam.h"
#include "common/status.h"

#define TEST_BATCH_ROWS 4u
#define TEST_BATCH_MOST_ROWS 64u /* a thin step's: LINEAR_MAXIMUM_ROWS */
#define TEST_BATCH_MOST_SLOTS 32u /* STEP_BATCH_MOST_SLOTS */
#define TEST_BATCH_LOGGED_STEPS 8192u /* test_batch_step_slots */
#define TEST_BATCH_STATE_POSITIONS 32768u
#define TEST_BATCH_WINDOW \
	4u /* state bytes a draw of the function model reads */
#define TEST_BATCH_END_ODDS 64u
#define TEST_BATCH_MODEL "test-model"
#define TEST_BATCH_REASONING_END_TOKEN 256u
#define TEST_BATCH_END_TOKEN 257u
#define TEST_BATCH_REASONING_BEGIN_TOKEN 258u
#define TEST_BATCH_VOCABULARY 259u

MUST_CHECK result_status test_batch_open(uint32_t context_tokens,
					 const uint32_t *const *scripts,
					 uint32_t script_count,
					 struct inference_engine **engine_out);
void test_batch_close(void);
/* The model's state on the card: the bytes of slot 0's positions (a snapshot's range, open's context). */
const unsigned char *test_batch_state(void);
void test_batch_set_cone(uint32_t cone_rows);
/* Before an open, kept until set again: slot_count slots (1 to TEST_BATCH_MOST_SLOTS), a pipeline of depth steps
 * (1: none), programs of 1 and rows rows (2 to TEST_BATCH_MOST_ROWS), draft_positions proposals a round at most
 * (front_end_seam.h; 0: no speculation) of n-grams of 4 down to 2 tokens. */
void test_batch_set_engine(uint32_t slot_count, uint32_t depth, uint32_t rows,
			   uint32_t draft_positions);
/* Before open: a device draft on the result card. On the function model it returns exact next proposals, except
 * rejected_position (0..4; 5: all right). Its separate persistent ring changes the snapshot identity. */
void test_batch_set_device_block(uint32_t positions);
void test_batch_set_device_draft(bool enabled, uint32_t rejected_position);
/* Before open: one confidence score is negative (5: none); or report a structurally valid wrong emitted count on a
 * round with proposals, testing the engine's authoritative keyed-match check before publishing any flight token. */
void test_batch_set_device_confidence(uint32_t low_position);
/* Load-time policy override; NULL restores defaults, lookup_min 0 disables hybrid. */
void test_batch_set_draft_policy(const struct draft_policy_record *policy,
				 uint32_t lookup_min);
/* Before open: request-local mode and all prepared BATCH cost seeds; 0,NULL restores the fixture defaults. */
void test_batch_set_draft_costs(uint32_t session_acceptance,
				const uint32_t step_costs[SERVING_BATCH_COSTS]);
/* Before an open, kept until set again: a BATCH engine's programs, in place of the two of 1 and the engine's rows,
 * those of rows[i] rows whose steps hold verifiers[i] drafting sessions (--batch_rows, --batch_verifiers): count of
 * them, at most SERVING_BATCH_COSTS, the largest of the engine's rows. count 0: the two programs again. */
void test_batch_set_menu(uint32_t count, const uint32_t *rows,
			 const uint32_t *verifiers);
void test_batch_set_device_round_fault(bool wrong_emitted);
uint64_t test_batch_device_rounds(void);
uint32_t test_batch_device_rejections(void);
/* Before an open, kept until set again: the head keeps every row's logits [rows][TEST_BATCH_VOCABULARY] (float32: the
 * draw's its row's position, every other token t's -(t + 1)) and the description has row_logits (off by default). */
void test_batch_set_row_logits(bool given);
/* Before an open, kept until set again: the function model (with copy_period 0 its hash, or in BATCH mode the keyed
 * race; else the copy) or the scripts. */
void test_batch_set_function_model(bool is_function_model,
				   uint32_t copy_period);
/* Before open: force the function model's end token at this input position (UINT32_MAX: no forced end). */
void test_batch_set_function_end(uint32_t position);
/* Before an open, kept until set again: the state a ring of positions slots (at most TEST_BATCH_STATE_POSITIONS),
 * the function model's draw reading window bytes of it (the model's are 4,096 and 128). */
void test_batch_set_ring(uint32_t positions, uint32_t window);
void test_batch_set_interleaved(uint32_t depth);
void test_batch_set_fault_position(uint32_t position);
/* Likewise a row that draws at that position leaves token 0 with a logit that is no number, as the sampler does for a
 * row of no number, and its card goes on. */
void test_batch_set_numberless_position(uint32_t position);
uint64_t test_batch_rows_seen(void);
uint64_t test_batch_front_rows_seen(void);
void test_batch_set_step_delay(uint64_t nanoseconds);
uint64_t test_batch_step_count(void);
/* The sessions with a row in the model's step number step since the open (below test_batch_step_count and
 * TEST_BATCH_LOGGED_STEPS), a bit a slot. */
uint32_t test_batch_step_slots(uint64_t step);
/* A digest of every row of the model's steps since the open, in order: equal for two runs that read the same rows in
 * the same steps. */
uint64_t test_batch_rows_digest(void);
/* Arm after open, before submission. The first launch waits at most five seconds; false releases it. Waiting
 * for entry is also bounded, and close always releases the latch before joining the worker. */
void test_batch_hold_first_step(bool hold);
bool test_batch_wait_first_step(void);
void *test_batch_tables(uint64_t *byte_count_out);

/* Explicit host-only BATCH fixture mode. Legacy fixture defaults remain unchanged. */
void test_batch_set_batch(bool enabled);
void test_batch_set_batch_fault(uint32_t session_slot);
uint32_t test_batch_maximum_rows(void);
uint32_t test_batch_fault_anchor(uint32_t session_slot);
uint32_t test_batch_fault_reach(uint32_t session_slot);
struct step_driver *test_batch_driver(void);
const unsigned char *test_batch_slot_state(uint32_t session_slot);
#endif
