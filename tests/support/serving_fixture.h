/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * serving_fixture.h: an engine (front_end_seam.h) over a step driver on the backend in host memory, and tables of a
 * tokenizer of bytes, for the tests of the engine and the server. Test support: no part of the engine.
 *
 * Contract:
 *   - test_serving_open resets the backend, opens one card of class 80, programs of 1 and the engine's rows, a driver
 *     (with its pipeline) and an engine named TEST_SERVING_MODEL as test_serving_set_engine last said (by default one
 *     slot, no pipeline, TEST_SERVING_ROWS rows, no speculation); test_serving_close destroys them all (NULL-safe).
 *   - The card's one launch is a stand-in model, which keeps a byte a position of each session (its state): the low
 *     byte of the token a row read there, written before the row draws, at TEST_SERVING_STATE_POSITIONS positions a
 *     slot, or as test_serving_set_ring last said (a position beyond takes the slot of its remainder: a ring). Each
 *     step first sleeps the step delay, and is counted. A row that asks for logits draws, with the row's position as
 *     its logit, and writes its row of the head's logits [rows][TEST_SERVING_VOCABULARY] (float32, card 0's
 *     logits_offset): the draw's the position, every other token t's -(t + 1):
 *       the scripts (the default; one slot): a step that begins at position 0 begins its script again; each row draws
 *       the next token of the script the session's seed names (scripts[seed % count], read up to
 *       TEST_SERVING_END_TOKEN), the end token past its end. The scripts (one at least, whatever the model) must
 *       outlive the engine.
 *       the function model (test_serving_set_function_model): a function of the session's state and settings alone,
 *       so that any steps that read the same tokens draw the same: with a copy period, the byte the state holds that
 *       many positions before the next position (0 before position 0); else a hash of the seed (where the temperature
 *       is above 0), the position and the state's bytes at the row's position and the TEST_SERVING_WINDOW - 1 (or
 *       test_serving_set_ring's window - 1) before it (0 before position 0), which is the end token one time in
 *       TEST_SERVING_END_ODDS, else a byte.
 *   - test_serving_set_cone, before an open: its programs carry a front (model_program.h) of one launch before the
 *     model's, which follows the rows' positions for the scripts and computes nothing, and a cone of cone_rows rows,
 *     which the engine's description names (0, the default: no front). test_serving_rows_seen counts the rows the
 *     model's launch read since the open.
 *   - A snapshot holds a session's state, a byte a token.
 *   - test_serving_tables: the 256 byte tokens, then TEST_SERVING_REASONING_END_TOKEN "</think>",
 *     TEST_SERVING_END_TOKEN "<END>" and TEST_SERVING_REASONING_BEGIN_TOKEN "<think>": no merge, one block of no
 *     class. The caller frees them.
 *   - test_serving_set_interleaved, before an open: with a depth (2 to STEP_PIPELINE_MOST) the programs run
 *     on two cards, card 0 visited twice a step (model_program.h's visits) in a pipeline of that depth: card 0 puts
 *     each
 *     row's token plus position down, card 1 holds them to its own rows and adds one, card 0's model holds what comes
 *     back to its rows of the step (a visit that read another step's rows faults); no front. 0, the default: the one
 *     card. test_serving_set_fault_position: the model faults on a row at that position (UINT32_MAX: none; an open
 *     resets it), so the card fails and the step with it.
 *   - test_serving_set_lane, before an open of the function model with a pipeline: a decode lane (step.h's
 *     step_lane_attach, most_beside its steps beside a prompt's) on a second queue a card, its step, sessions, results
 *     and echoes in areas of their own, the sessions' states the card's. 0, the default: none. No trace with it.
 */
#ifndef TEST_SERVING_FIXTURE_H
#define TEST_SERVING_FIXTURE_H

#include <stdbool.h>
#include <stdint.h>

#include "engine/runtime/scheduler/front_end_seam.h"
#include "common/status.h"

#define TEST_SERVING_ROWS 4u
#define TEST_SERVING_MOST_ROWS 8u /* a thin step's: LINEAR_MAXIMUM_ROWS */
#define TEST_SERVING_MOST_SLOTS \
	4u /* the slots the engine and server tests serve at most */
#define TEST_SERVING_SLOT_ROOM \
	72u /* the slots an open takes at most: the arena's room (unbounded sessions), past a 64-slot table */
#define TEST_SERVING_STATE_POSITIONS 32768u
#define TEST_SERVING_WINDOW \
	4u /* state bytes a draw of the function model reads */
#define TEST_SERVING_END_ODDS 64u
#define TEST_SERVING_MODEL "test-model"
#define TEST_SERVING_WEIGHTS \
	0x77656967687473ull /* the model's weights_digest */
#define TEST_SERVING_IMAGE_TOKEN 255u /* with test_serving_set_images */
#define TEST_SERVING_REASONING_END_TOKEN 256u
#define TEST_SERVING_END_TOKEN 257u
#define TEST_SERVING_REASONING_BEGIN_TOKEN 258u
#define TEST_SERVING_JOINED_TOKEN 259u
#define TEST_SERVING_VOCABULARY 260u
#define TEST_SERVING_LOGITS_OFFSET \
	16384u /* card 0's head logits: [rows][TEST_SERVING_VOCABULARY] float32 */

MUST_CHECK result_status
test_serving_open(uint32_t context_tokens, const uint32_t *const *scripts,
		  uint32_t script_count, struct inference_engine **engine_out);
void test_serving_close(void);
/* Optional CPU-only reconciliation of completed engine steps, enabled before open. */
void test_serving_set_metrics(bool enabled);
bool test_serving_metrics_valid(void);
/* The model's state on the card: the bytes of slot 0's positions (a snapshot's range, open's context). */
const unsigned char *test_serving_state(void);
/* The whole id of the token that slot 0's row last read at the position, of which the state keeps a byte. */
uint32_t test_serving_token_read(uint32_t position);
void test_serving_set_cone(uint32_t cone_rows);
/* Before an open with a cone, kept until set again: one chunk in flight and margin full rows beyond a prompt's cone
 * (the engine's prefill_margin), so that a prompt's decoder state begins late; 0, the default: the engine's own. */
void test_serving_set_cone_margin(uint32_t margin);
/* Model that reasons until the actual closing control token is consumed, then answers A and EOS. */
void test_serving_set_reasoning_model(bool enabled);
/* Exposes sampler settings received by the stand-in card: K with top_k, U without. */
void test_serving_set_sampling_model(bool enabled);
/* Before an open, kept until set again: slot_count slots (1 to TEST_SERVING_SLOT_ROOM), a pipeline of depth steps
 * (1: none), programs of 1 and rows rows (2 to TEST_SERVING_MOST_ROWS), draft_positions proposals a round at most
 * (front_end_seam.h; 0: no speculation) of n-grams of 4 down to 2 tokens. */
void test_serving_set_engine(uint32_t slot_count, uint32_t depth, uint32_t rows, uint32_t draft_positions);
/* Before an open: with granule_bytes (not 0), the programs carry one more session range, a growing one (past the other
 * areas, 64 KiB a token, a slot PROGRAM_POOL_LEAST_GROWING_BYTES or more; the function model writes a byte of each
 * row's and fails where an earlier row's is not there any more; the scripts' never reads or writes it), the backend
 * counts the elastic pool's holds a granule of card 0 (the host memory backs every byte) and refuses those past
 * budget_bytes (OUT_OF_MEMORY), and the open attaches the pool (step_pool_attach: that granule, budget_bytes,
 * ahead_tokens) before the engine; 0, the default: no pool.
 * Refused (INVALID_ARGUMENT) interleaved or with a context past the state's positions. */
void test_serving_set_pool(uint64_t granule_bytes, uint64_t budget_bytes,
			   uint32_t ahead_tokens);
/* Before an open over the pool, kept until set again: its host copy (step_pool_host_attach), a download every
 * flush_tokens tokens of a slot; 0, the default: none. */
void test_serving_set_pool_host_copy(uint32_t flush_tokens);
/* Before an open, kept until set again: the description's pool_growth_tokens (0, the default: no growing reserve). */
void test_serving_set_pool_growth(uint32_t tokens);
/* Before an open, kept until set again: the description's session_file_limit_ms (0: the engine's own). */
void test_serving_set_file_limit(uint32_t limit_ms);
/* The holds on the granules slot's pool range touches now (a granule it shares with a neighbour counted); 0 without a
 * pool. */
uint64_t test_serving_pool_holds(uint32_t slot);
/* The most holds card 0's pool counted at once since the open (every slot's) */
uint64_t test_serving_pool_peak(void);
/* After an open over the pool: another process holds so many granules of card 0's memory, which its budget still counts
 * on; a hold past what they leave is refused (OUT_OF_MEMORY). Each open begins with 0. */
void test_serving_set_pool_foreign(uint64_t granules);
/* The granules of the pool that are backed though no slot holds them: a run goes back only whole (arena_runs.h) */
uint32_t test_serving_pool_unheld(void);
/* The holds taken since the open, a granule given back and taken again counted each time */
uint64_t test_serving_pool_taken(void);
/* The calls for a hold since the open that came once the engine had failed */
uint32_t test_serving_holds_behind_failure(void);
/* Before an open: the model writes each step's drawing rows' session slots into slots, then STEP_NO_SESSION at the
 * step's end, up to capacity entries (NULL: no trace); test_serving_trace_count gives the entries written. */
void test_serving_set_trace(uint32_t *slots, uint32_t capacity);
uint32_t test_serving_trace_count(void);
/* Before an open, kept until set again: the description's weights_digest, TEST_SERVING_WEIGHTS by default. */
void test_serving_set_weights(uint64_t digest);
/* Before an open, kept until set again: the description's snapshot_identity, its knobs' salt, 0 by default. */
void test_serving_set_arithmetic(uint64_t salt);
/* Before an open, kept until set again: the description's image_math_identity, 0 (no encoder) by default. */
void test_serving_set_encoder(uint64_t identity);
/* Before an open, kept until set again: whether the description has row_logits (the default). */
void test_serving_set_row_logits(bool given);
/* Likewise the description's row_logits_on_flag, off by default: the model then leaves no row's logits but in a step
 * with a row of STEP_ROW_WHOLE. */
void test_serving_set_row_logits_on_flag(bool flagged);
/* Before open: description.ignore_eos, including invalid values for admission controls. */
void test_serving_set_ignore_eos(uint32_t ignore_eos);
/* Before open: a device draft on the result card. On the function model it returns exact next proposals, except
 * rejected_position (0..4; 5: all right). Its separate persistent ring changes the snapshot identity. */
void test_serving_set_device_block(uint32_t positions);
void test_serving_set_device_draft(bool enabled, uint32_t rejected_position);
/* Before an open with a device draft and a pipeline, kept until set again: the description's pair_users_from (0, the
 * default: none), with a third program of the engine's rows whose draft keeps a round a slot for two sessions, which
 * swaps them in the table, or without that program. At most 14 slots. */
enum test_serving_pairs {
	TEST_SERVING_PAIRS_SOUND,
	TEST_SERVING_PAIRS_SWAPPED,
	TEST_SERVING_PAIRS_MISSING
};
/* Before open, kept until set again: programs of two slabs for three and four sessions, whose drafts are all but
 * certain; the second slab's result area another step's */
void test_serving_set_two_slabs(bool enabled, bool bad_header);
void test_serving_set_pair_width(uint32_t width);
void test_serving_set_pairs(uint32_t users_from, enum test_serving_pairs kind);
/* Likewise the description's lane_pair_users_from, lane_pair_steps and lane_more_steps_from (0, the default: none), for
 * the lane's steps, with the same program. */
void test_serving_set_lane_pairs(uint32_t users_from, uint32_t most_steps,
				 uint32_t more_from);
/* Before open: one confidence score is negative (5: none); or report a structurally valid wrong emitted count on a
 * round with proposals, testing the engine's authoritative keyed-match check before publishing any flight token. */
void test_serving_set_device_confidence(uint32_t low_position);
/* Before an open, kept until set again: the description's prefill_first, prefill_order and prefill_order_wait
 * (front_end_seam.h; 0, 0, 0 by default). */
void test_serving_set_prefill(uint32_t prefill_first, uint32_t prefill_order, uint32_t prefill_order_wait);
/* Load-time policy override; NULL restores defaults, lookup_min 0 disables hybrid. */
void test_serving_set_draft_policy(const struct draft_policy_record *policy,
				   uint32_t lookup_min);
/* Before open, kept until set again: the engine's draft_learned_acceptance. */
void test_serving_set_learned_acceptance(bool learned);
/* Before open, kept until set again: the engine's draft_session_acceptance (its level). */
void test_serving_set_session_acceptance(uint32_t level);
/* Before open, kept until set again: the engine's draft_start_economic. */
void test_serving_set_start_economic(bool economic);
/* Before open, kept until set again: the engine's draft_lone_fixed. */
void test_serving_set_lone_fixed(bool lone_fixed);
/* Before open, kept until set again: the engine's draft_round_steps. */
void test_serving_set_lone_rounds(bool enabled);
void test_serving_set_round_steps(uint32_t steps);
/* Before open, kept until set again: the engine's draft_sampled_block. */
void test_serving_set_sampled_block(uint32_t positions);
void test_serving_set_device_round_fault(bool wrong_emitted);
uint64_t test_serving_device_rounds(void);
/* Of those, the ones whose row asked for a block of its own size (STEP_ROW_DRAFT_POSITIONS). */
uint64_t test_serving_device_short_rounds(void);
/* And the session slots with such a round (asked), a bit each, or with one of the device's own block (not asked). */
uint32_t test_serving_drafting_slots(bool asked);
uint64_t test_serving_lane_pair_steps(
	void); /* the lane's steps of two sessions (test_serving_set_pairs) */
uint32_t test_serving_device_rejections(void);
/* Before an open, kept until set again: the function model (with copy_period 0 its hash, else the copy) or the
 * scripts. */
void test_serving_set_function_model(bool is_function_model, uint32_t copy_period);
/* Before open: force the function model's end token at this input position (UINT32_MAX: no forced end). */
void test_serving_set_function_end(uint32_t position);
/* Before an open, kept until set again: the state a ring of positions slots (at most TEST_SERVING_STATE_POSITIONS),
 * the function model's draw reading window bytes of it (the model's are 4,096 and 128). */
void test_serving_set_ring(uint32_t positions, uint32_t window);
void test_serving_set_interleaved(uint32_t depth);
void test_serving_set_lane(uint32_t most_beside);
void test_serving_set_fault_position(uint32_t position);
/* Likewise a row that draws at that position leaves token 0 with a logit that is no number, as the sampler does for a
 * row of no number, and its card goes on. */
void test_serving_set_numberless_position(uint32_t position);
/* Likewise a row that draws at that position keeps its drawn token's logit, and no other column is a number: a part of
 * the vocabulary that another card holds. */
void test_serving_set_numberless_rest(uint32_t position);
/* After an open over the pool, for a fault's position where a row takes new room of the pool: from the end of the step
 * before that row's on, no step begins or ends on a card until test_serving_steps_released, while the engine goes on.
 * test_serving_failing_step_awaited waits for the engine to queue that row's step; false when it does not.
 * test_serving_steps_awaited waits until the cards have stopped there, wherever that row's memory is from. */
void test_serving_hold_failing_step(void);
bool test_serving_failing_step_awaited(void);
bool test_serving_steps_awaited(void);
void test_serving_steps_released(void);
/* The same stop with no fault, once: behind the first step with a row at that position, also one of a draft's. */
void test_serving_hold_behind(uint32_t position);
/* After an open of the function model with a lane: session 0's first step on that queue that begins a round at position
 * (above 0) or behind it waits until test_serving_round_released; test_serving_round_awaited: it does. The session's
 * next step there, the same round's where that is cut, waits until the other queue has run a row of the session at its
 * first position, at most 0.3 s. test_serving_round_order: what became of it. test_serving_fault_round, behind
 * test_serving_hold_round: the model faults on that next step then, so its card fails. */
enum test_serving_order {
	TEST_SERVING_ORDER_OPEN, /* it has not run yet */
	TEST_SERVING_ORDER_ALONE, /* it ran, and no row there on the other queue */
	TEST_SERVING_ORDER_KEPT, /* the other queue's row there came behind it */
	TEST_SERVING_ORDER_PASSED /* and before it, whose state it wrote over */
};
void test_serving_hold_round(bool on_lane, uint32_t position);
bool test_serving_round_awaited(void);
void test_serving_fault_round(void);
void test_serving_round_released(void);
enum test_serving_order test_serving_round_order(void);
/* With the fault's, over the pool: the row at the fault's position fails nothing, but no wait for its step's queue, nor
 * a drop of the pool once the step is queued, ends before its limit. The count is of those drops. */
void test_serving_hang_at_fault(void);
uint32_t test_serving_drops_beside_hang(void);
/* Before an open of one card's programs, kept until set again: an image encoder, each image of at most 64 tokens as
 * many turns between the steps (at most 64; 0, the default: no encoder), its rows' tokens TEST_SERVING_IMAGE_TOKEN. The
 * first turn after an open, once test_serving_image_awaited saw it begin, lasts until test_serving_steps_released. */
void test_serving_set_images(uint32_t turns);
bool test_serving_image_awaited(void);
uint64_t test_serving_rows_seen(void);
uint64_t test_serving_front_rows_seen(void);
void test_serving_set_step_delay(uint64_t nanoseconds);
/* After an open: once a command's script has drawn draws tokens, each later step first also sleeps nanoseconds
 * (UINT32_MAX draws, the default an open restores: never). A slow tail after a chosen token. */
void test_serving_set_tail_delay(uint32_t draws, uint64_t nanoseconds);
uint64_t test_serving_step_count(void);
void *test_serving_tables(uint64_t *byte_count_out);

/* Optional reasoning script before the actual closing control, configured before open. */
void test_serving_set_reasoning_script(const uint32_t *tokens, uint32_t count);

#endif
