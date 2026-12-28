/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * step_pipeline.c: step.h's pipeline: a worker thread a card, each taking the next work of its card that is ready, a
 * step's visit of the card at a time.
 *
 * Visits and tasks. A visit is a card's segments between other cards' (model_program.h), taken from the first program,
 * whose segments and hand-offs every program of the driver shares as far as it reaches (step_validation.c); the
 * hand-offs a card takes in between two of its visits go up before the second, and a closing visit of no segment
 * behind a card's last takes those behind it. A step's tasks on a card are the visits it reaches (a front step and a
 * full one stop short) and, behind them, the next visit when the step hands it something it does not defer: then only
 * that. A card runs a task whole: on the card the deferred hand-offs leave, the step's mirror syncs before the visit
 * they follow (below); the settings where it samples (the card's last task of a step with a head); the step area, the
 * n-gram rows and the views again unless its last task was of the same step (another step's visit may have run in
 * between: model_program.h); the hand-offs in (each behind the mark of the run that sent it, or the bytes in the block
 * where the sender waited for its card past a slot's marks); its runs as step.c runs them, each behind it its
 * hand-offs down (a front step leaves the deferred ones), then its mark or its card's wait, and the hand-offs marked
 * sent; the result where it samples; and behind the card's last task of the step a wait for the card, so that the
 * step's slot may be taken again once every card's last task ended. With retirement by mark (the schedule's
 * STEP_PIPELINE_RETIRE_MARK, step.h) that wait is a mark: the card's last task of a step records the slot's retire mark
 * (its last) and the worker goes on to its next ready task; the step is done on the card once the mark passed (polled,
 * as arrivals are), or after a wait for the card when the worker has nothing else of it in flight, so the card's stream
 * does not run dry behind its own copies of a step that ended.
 *
 * Readiness. A card's next task of a step is ready once every older step in flight has run its task of the same visit
 * or has none, every older step has run the last visit of each lease from this one if it reached it, and every
 * hand-off it takes in is sent. A worker runs its card's ready task of the oldest step, or waits. In the diagonal order
 * (the schedule's STEP_PIPELINE_ORDER_DIAGONAL) it runs the ready task of the least diagonal instead: a step's sequence
 * plus the index of its next visit of the card, the later step (the lower visit) first on a tie, so a card visited
 * twice a step queues a later step's first visit ahead of an earlier step's second, whose input another card still
 * works on, and its stream works meanwhile (a card's stream runs in order: the oldest ready task, queued first, holds
 * the card idle behind the other card's work). With the arrival gate (STEP_PIPELINE_ARRIVAL_FRONT; _ALL for every
 * step) a front step's hand-off counts as sent only once its copies arrived (the sender's mark passed: mark_passed,
 * polled every ARRIVAL_POLL_NANOSECONDS while a worker has work), so a card queues a visit of a front step only behind
 * work that can run at once and never holds its stream behind another card's. _RETURNS also gates a
 * thin step's return, a later visit of a card, from a submit beside a step in flight to the next into an empty
 * pipeline: queued ahead, a return holds the card's stream, and its worker in the wait behind the step's last task,
 * from other steps' first visits for as long as the step is on the other cards. A step alone holds nobody up: its
 * return is queued ahead, behind the sender's mark. A card with one visit
 * in the programs, which no deferred hand-off goes to, takes its first task of a step once the older steps ran theirs,
 * puts the step's areas up and waits for its hand-offs in turn: so its uploads go up before its inputs arrive, and a
 * contiguous layout runs as when a worker ran its card's part of each step in order.
 *
 * Progress. Order tasks by (step, place of their visit in the program, a closing visit last). A task depends only on
 * smaller ones: its hand-offs come from earlier visits of its step; the older steps' tasks of its visit and of its
 * leases' last visits are older. A task that started never waits for a task to start, but the early first task of a
 * card of one visit, which waits only for hand-offs of its step, sent by other cards' tasks whose dependencies on its
 * own card are older steps' tasks of its one visit: done before it started. So the smallest task not yet run can
 * always run, and every task does: no deadlock (step_test.c holds a schedule a card's in-order parts deadlock
 * or serialise on). Device work only waits for marks set before the wait was queued: it always drains.
 *
 * Mirror syncs (step.h). Before its task of the visit the deferred hand-offs follow, the card they leave borrows the
 * cards they go to: their workers stand still at the top of their loop, which they reach within a task (they take no
 * task early); it moves the entries of the step's sync ranges (step_sessions.c) and gives them back. The tasks of the
 * step that read the mirrors follow that visit in the program, so they run behind.
 *
 * One mutex and one condition guard the slots and the tasks. Every wait is timed on the monotonic clock: a worker with
 * a task outstanding, a finish and a borrower fail the driver with STATUS_TIMED_OUT once nothing in the
 * pipeline moved for the driver's wait limit (a worker's device waits are bounded by it too). A slot of the ring holds
 * a step from its submit to its finish: its program, rows, n-gram row ids, staging block (the driver's layout), sync
 * ranges and tasks; it is taken again only after its step was finished, so every copy of its block was waited for.
 */
#include <inttypes.h>
#include <pthread.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <time.h>

#include "common/counted_wait.h"
#include "common/hooks.h"
#include "step_driver.h"
#include "engine/engram/engram_step.h"
#include "common/checked_size.h"
#include "step_runs.h"

#define OK STATUS_OK
#define LEAST_DEPTH 2u /* steps a pipeline holds at least */
#define WORKER_TIMER_SLACK_NANOSECONDS 1000ul
#define NANOSECONDS_PER_SECOND 1000000000ull
#define NO_SEGMENT UINT32_MAX /* the segments of a card's closing visit */
#define NO_MARK UINT32_MAX
#define PREFIX_CARDS \
	4u /* the experimental four-CMP prefix and one native tail */
#define PREFIX_MASK ((1u << PREFIX_CARDS) - 1u)
#define OVERLAP_CARDS (PREFIX_CARDS + 1u)
#define OVERLAP_WORKERS 2u
#define OWNER_WORD_BITS 64u
#define ARRIVAL_POLL_NANOSECONDS \
	50000ull /* a worker's look again while a front step's hand-off is on its way */
#define HAND_OFF_TABLES \
	2u /* of the pipeline's: the hand-offs in, their marks */
#define THEN(call)        \
	(status != OK ?   \
		 status : \
		 (call)) /* the next call while every one before passed */

/* The only signals a worker takes, raised by its own faults (scheduler.c's rule for its thread). */
static const int fault_signals[] = { SIGSEGV, SIGBUS,  SIGFPE,
				     SIGILL,  SIGTRAP, SIGSYS };

/* A card's visit (see the top) of the first program; NO_SEGMENT for its closing visit. */
struct pipeline_visit {
	uint32_t first_segment, last_segment;
	uint32_t first_incoming,
		incoming_count; /* its hand-offs in, in the pipeline's incoming */
	uint32_t lease_end; /* the card's latest visit a lease from this one reaches; 0: none */
};

struct pipeline_slot {
	const struct execution_program *program;
	struct engram_step
		*engram_step; /* step I/O: this slot's blocks; NULL: gathers */
	const uint32_t *run_graphs; /* NULL: eager */
	unsigned char *block; /* staging of the driver's layout */
	uint64_t *row_ids;
	uint8_t *sent; /* [hand-off]: 1 once its copies down are queued (marked) or have arrived in block */
	uint32_t *syncs; /* [sync][STEP_SYNC_FIELDS] (step_driver.h) */
	uint64_t sequence;
	uint32_t row_count, segment_count, hand_off_count, sync_count;
	uint32_t done_cards; /* a bit a card whose tasks of the step ended */
	uint32_t retiring; /* a bit a card whose last task recorded the retire mark, not yet passed */
	/* the card's last ticket at its retire mark */
	uint64_t retire_tickets[BACKEND_MAXIMUM_CARDS];
	uint32_t visit_count[BACKEND_MAXIMUM_CARDS]; /* the visits it reaches */
	uint32_t task_count[BACKEND_MAXIMUM_CARDS];
	uint32_t tasks_done[BACKEND_MAXIMUM_CARDS];
	bool sessions_changed, is_front;
	uint32_t saved_count; /* checkpoints behind each card's last task */
	struct step_checkpoint saved[STEP_CHECKPOINTS_RIDING];
	struct step_row_record *rows; /* the largest program's row count */
};

struct worker_start {
	struct step_driver *driver;
	uint32_t card;
};

struct step_pipeline {
	pthread_mutex_t
		lock; /* guards everything below but the workers and the tables of the visits */
	pthread_cond_t changed;
	pthread_t workers[BACKEND_MAXIMUM_CARDS];
	struct worker_start starts[BACKEND_MAXIMUM_CARDS];
	uint32_t depth, worker_count, every_card;
	uint32_t prefix_segments; /* nonzero only for disjoint prefix/tail workers */
	uint64_t submitted, finished; /* the last sequences */
	uint64_t passed_over; /* the step that had ended when the lane's landed instead: lands next */
	uint64_t moves; /* counts every change a waiter may wait for */
	result_status failure;
	bool is_ending, has_lock, has_condition;
	bool is_oldest_first; /* the oldest step's ready task, not the least diagonal (see the top) */
	bool polls_arrival; /* a front step's hand-off is sent once arrived (mark_passed; see the top) */
	bool polls_every_step; /* every step's, not only a front step's */
	bool polls_returns; /* a thin step's later visits' too, while gates_returns */
	bool gates_returns; /* set by each submit: a step was in flight beside it */
	bool retires_by_mark; /* a card's last task of a step records the retire mark (see the top) */
	uint32_t slot_marks; /* marks a slot's runs may take on their card: 0 where the backend has none */
	uint32_t borrowed,
		parked; /* the cards a mirror sync borrows; those whose workers stand still */
	uint32_t early_cards; /* those that take their first task of a step before its hand-offs are sent */
	uint32_t mirror_visit; /* of the mirror source: the visit the syncs come before */
	uint32_t first_visit[BACKEND_MAXIMUM_CARDS],
		visit_count[BACKEND_MAXIMUM_CARDS]; /* a card's visits, its closing one behind them */
	uint64_t step_on_card
		[BACKEND_MAXIMUM_CARDS]; /* the step whose areas a card holds: its worker's alone */
	struct pipeline_visit *visits;
	uint32_t *incoming; /* hand-off indices, a visit's in their order */
	uint32_t *hand_off_marks; /* [hand-off]: of the run that sends it, its mark within a slot's */
	uint32_t *run_hand_offs; /* [segment]: the hand-offs behind earlier segments */
	unsigned char *staging; /* depth blocks */
	uint64_t *row_ids; /* depth slots' */
	uint64_t *owner_bits; /* [slot][owner_words], only for attached flight banks */
	uint32_t owner_words, owner_card, owner_first_visit, owner_last_visit;
	uint8_t *sent;
	uint32_t *syncs;
	struct step_row_record *rows; /* depth slots' */
	struct pipeline_slot slots[STEP_PIPELINE_MOST];
	uint64_t live_busy_ns[BACKEND_MAXIMUM_CARDS];
	uint64_t live_steps[BACKEND_MAXIMUM_CARDS],
		live_visits[BACKEND_MAXIMUM_CARDS];
};

static uint64_t monotonic_nanoseconds(void)
{
	struct timespec now;
	return clock_gettime(CLOCK_MONOTONIC, &now) == 0 && now.tv_sec >= 0 ?
		       (uint64_t)now.tv_sec * NANOSECONDS_PER_SECOND +
			       (uint64_t)now.tv_nsec :
		       0;
}

/* A waiter's view of the pipeline: its moves so far, and how long it has not moved. */
struct progress {
	uint64_t moves;
	struct counted_wait still;
};

static struct progress progress_begun(const struct step_pipeline *pipeline)
{
	return (struct progress){ .moves = pipeline->moves,
				  .still = counted_wait_begun(
					  monotonic_nanoseconds()) };
}

/* With the lock held: waits for the pipeline to move; fails it with STATUS_TIMED_OUT once it has not moved for
 * the driver's wait limit while the waiter had work outstanding. */
static void progress_wait(struct step_driver *driver, struct progress *seen,
			  bool has_work)
{
	struct step_pipeline *const pipeline = driver->pipeline;
	const uint64_t now = monotonic_nanoseconds(),
		       limit = driver->wait_limit_nanoseconds;
	if (pipeline->moves != seen->moves)
		*seen = (struct progress){ .moves = pipeline->moves,
					   .still = counted_wait_begun(now) };
	const uint64_t still = counted_wait_look(&seen->still, now);
	if (has_work && still >= limit) {
		pipeline->failure = pipeline->failure == OK ? STATUS_TIMED_OUT :
							      pipeline->failure;
		(void)pthread_cond_broadcast(&pipeline->changed);
		return;
	}
	const bool polls = has_work && (pipeline->polls_arrival ||
					pipeline->retires_by_mark);
	uint64_t pause = polls ? ARRIVAL_POLL_NANOSECONDS :
				 COUNTED_LOOK_NANOSECONDS;
	pause = has_work && limit - still < pause ? limit - still : pause;
	const uint64_t until = now + pause;
	const struct timespec deadline = {
		.tv_sec = (time_t)(until / NANOSECONDS_PER_SECOND),
		.tv_nsec = (long)(until % NANOSECONDS_PER_SECOND)
	};
	(void)pthread_cond_timedwait(&pipeline->changed, &pipeline->lock,
				     &deadline);
}

/* With the lock held: the pipeline moved; its waiters look again. */
static void moved(struct step_pipeline *pipeline)
{
	pipeline->moves++;
	(void)pthread_cond_broadcast(&pipeline->changed);
}

static const struct pipeline_visit *
visit_of(const struct step_pipeline *pipeline, uint32_t card, uint32_t task)
{
	return &pipeline->visits[pipeline->first_visit[card] + task];
}

/* Whether the step of the slot hands in hand-off index of the first program: one of its program's (a full program has
 * none of the rows only the head reads: step_validation.c), behind a segment it runs, not deferred. */
static bool is_handed(const struct step_driver *driver,
		      const struct pipeline_slot *slot, uint32_t index)
{
	return index < slot->hand_off_count &&
	       driver->programs[0]->hand_offs[index].after_segment <
		       slot->segment_count &&
	       (!slot->is_front || driver->deferred[index] == 0);
}

/* With the lock held: whether the card's task (task) of the slot's step waits for its hand-offs' arrival (see the top):
 * a front step's, every step's, or a thin step's return beside another step. */
static bool is_gated(const struct step_pipeline *pipeline,
		     const struct pipeline_slot *slot, uint32_t card,
		     uint32_t task)
{
	const bool is_return = task != 0 && task < slot->visit_count[card] &&
			       slot->program->kind == PROGRAM_THIN;
	return pipeline->polls_arrival &&
	       (slot->is_front || pipeline->polls_every_step ||
		(is_return && pipeline->gates_returns));
}

/* Whether hand-off index of the slot's step, sent, has arrived: the card passed the mark of the run that sent it, or
 * the run took none (a query failure counts as arrived: the task's own copies then fail as they did). */
static bool has_arrived(const struct step_driver *driver,
			const struct pipeline_slot *slot, uint32_t index)
{
	const struct step_pipeline *const pipeline = driver->pipeline;
	const uint32_t mark = pipeline->hand_off_marks[index];
	if (mark >= pipeline->slot_marks)
		return true;
	bool passed = true;
	const result_status status = driver->backend->mark_passed(
		driver->cards[driver->programs[0]->hand_offs[index].from_card],
		(uint32_t)(slot - pipeline->slots) * pipeline->slot_marks +
			mark,
		&passed);
	return status != OK || passed;
}

/* With the lock held: whether the card's next task (task) of the slot's step is ready (see the top). */
static bool task_is_ready(const struct step_driver *driver,
			  const struct pipeline_slot *slot, uint32_t card,
			  uint32_t task)
{
	const struct step_pipeline *const pipeline = driver->pipeline;
	const struct pipeline_visit *const visit =
		visit_of(pipeline, card, task);
	const uint32_t lease_end = visit->lease_end;
	bool is_ready = true;
	for (uint64_t sequence = pipeline->finished + 1u;
	     sequence < slot->sequence && is_ready; sequence++) {
		const struct pipeline_slot *const older =
			&pipeline->slots[sequence % pipeline->depth];
		is_ready = (older->tasks_done[card] > task ||
			    older->task_count[card] <= task) &&
			   (lease_end <= task ||
			    older->tasks_done[card] > lease_end ||
			    older->visit_count[card] <= lease_end);
		if (is_ready && pipeline->owner_words != 0 &&
		    card == pipeline->owner_card &&
		    task == pipeline->owner_first_visit &&
		    older->visit_count[card] > pipeline->owner_last_visit &&
		    older->tasks_done[card] <= pipeline->owner_last_visit) {
			const uint64_t *const own =
				pipeline->owner_bits +
				(size_t)(slot - pipeline->slots) *
					pipeline->owner_words;
			const uint64_t *const previous =
				pipeline->owner_bits +
				(size_t)(older - pipeline->slots) *
					pipeline->owner_words;
			for (uint32_t word = 0;
			     word < pipeline->owner_words && is_ready; word++)
				is_ready = (own[word] & previous[word]) == 0;
		}
	}
	const bool is_early = task == 0 &&
			      (pipeline->early_cards >> card & 1u) != 0;
	const bool waits_arrival = is_gated(pipeline, slot, card, task);
	for (uint32_t index = 0;
	     index < visit->incoming_count && is_ready && !is_early; index++) {
		const uint32_t hand_off =
			pipeline->incoming[visit->first_incoming + index];
		is_ready = !is_handed(driver, slot, hand_off) ||
			   (slot->sent[hand_off] != 0 &&
			    (!waits_arrival ||
			     has_arrived(driver, slot, hand_off)));
	}
	return is_ready;
}

/* With the lock held: the slot whose next task on the card is ready and of the least diagonal, its sequence plus the
 * task's index, the later step on a tie (see the top), or with is_oldest_first the oldest such step; NULL for none.
 * *has_work: a step in flight has a task of the card left. */
static struct pipeline_slot *ready_slot(const struct step_driver *driver,
					uint32_t card, bool *has_work)
{
	struct step_pipeline *const pipeline = driver->pipeline;
	struct pipeline_slot *chosen = NULL;
	uint64_t least = UINT64_MAX;
	*has_work = false;
	for (uint64_t sequence = pipeline->finished + 1u;
	     sequence <= pipeline->submitted; sequence++) {
		struct pipeline_slot *const slot =
			&pipeline->slots[sequence % pipeline->depth];
		const uint32_t task = slot->tasks_done[card];
		*has_work = *has_work || task < slot->task_count[card];
		if (task >= slot->task_count[card] ||
		    !task_is_ready(driver, slot, card, task)) {
			continue;
		}
		if (pipeline->is_oldest_first) {
			return slot;
		}
		if (sequence + task <=
		    least) { /* sequences rise: a tie is a later step's lower visit */
			least = sequence + task;
			chosen = slot;
		}
	}
	return chosen;
}

/* With the lock held: the card's steps whose retire mark passed are done on it (see the top); with is_waited, after a
 * wait for the card (lock released meanwhile: the worker has nothing else of it in flight), all of them. The tickets
 * up to a retire mark are confirmed as card_wait confirms them. */
MUST_CHECK static result_status retired(struct step_driver *driver,
					uint32_t card, bool is_waited)
{
	struct step_pipeline *const pipeline = driver->pipeline;
	const uint32_t bit = 1u << card;
	result_status status = OK;
	if (is_waited) {
		(void)pthread_mutex_unlock(&pipeline->lock);
		status = card_wait(driver, card);
		(void)pthread_mutex_lock(&pipeline->lock);
	}
	for (uint64_t sequence = pipeline->finished + 1u;
	     sequence <= pipeline->submitted && status == OK; sequence++) {
		struct pipeline_slot *const slot =
			&pipeline->slots[sequence % pipeline->depth];
		if ((slot->retiring & bit) == 0)
			continue;
		bool passed = is_waited;
		status = is_waited ?
				 OK :
				 driver->backend->mark_passed(
					 driver->cards[card],
					 (uint32_t)(slot - pipeline->slots) *
							 pipeline->slot_marks +
						 pipeline->slot_marks - 1u,
					 &passed);
		const uint64_t ticket = slot->retire_tickets[card];
		status = status == OK && passed && !is_waited && ticket != 0 ?
				 driver->backend->upload_wait(
					 driver->cards[card], ticket,
					 driver->wait_limit_nanoseconds) :
				 status;
		if (status != OK || !passed)
			continue;
		const uint64_t since = driver->last_ticket[card] - ticket;
		driver->unconfirmed[card] =
			is_waited || driver->unconfirmed[card] < since ?
				driver->unconfirmed[card] :
				(uint32_t)since;
		slot->retiring &= ~bit;
		slot->done_cards |= bit;
		moved(pipeline);
	}
	return status;
}

/* With the lock held: whether a step in flight waits for the card's retire mark. */
static bool is_retiring(const struct step_pipeline *pipeline, uint32_t card)
{
	bool retiring = false;
	for (uint64_t sequence = pipeline->finished + 1u;
	     sequence <= pipeline->submitted && !retiring; sequence++)
		retiring =
			(pipeline->slots[sequence % pipeline->depth].retiring >>
				 card &
			 1u) != 0;
	return retiring;
}

/* Waits for hand-off index of the slot's step to be sent, the card's steps retiring meanwhile (a card of one visit
 * waits so inside its task); false once the pipeline failed or ends. */
static bool sent_wait(struct step_driver *driver,
		      const struct pipeline_slot *slot, uint32_t index,
		      uint32_t card)
{
	struct step_pipeline *const pipeline = driver->pipeline;
	(void)pthread_mutex_lock(&pipeline->lock);
	struct progress seen = progress_begun(pipeline);
	while (slot->sent[index] == 0 && pipeline->failure == OK &&
	       !pipeline->is_ending) {
		const result_status status =
			is_retiring(pipeline, card) ?
				retired(driver, card, false) :
				OK;
		pipeline->failure = pipeline->failure == OK ? status :
							      pipeline->failure;
		if (slot->sent[index] == 0)
			progress_wait(driver, &seen, true);
	}
	const bool is_sent = slot->sent[index] != 0;
	(void)pthread_mutex_unlock(&pipeline->lock);
	return is_sent;
}

/* The slot's mirror syncs (step.h), on the card the deferred hand-offs leave, with the cards they go to borrowed. */
MUST_CHECK static result_status mirrors_synced(struct step_driver *driver,
					       const struct pipeline_slot *slot)
{
	struct step_pipeline *const pipeline = driver->pipeline;
	const uint32_t cards = driver->mirror_cards;
	(void)pthread_mutex_lock(&pipeline->lock);
	pipeline->borrowed = cards;
	moved(pipeline);
	struct progress seen = progress_begun(pipeline);
	while ((pipeline->parked & cards) != cards && pipeline->failure == OK &&
	       !pipeline->is_ending) {
		progress_wait(driver, &seen, true);
	}
	result_status status = pipeline->failure != OK ? pipeline->failure :
			       pipeline->is_ending     ? STATUS_DEVICE_ERROR :
							 OK;
	(void)pthread_mutex_unlock(&pipeline->lock);
	for (uint32_t sync = 0; sync < slot->sync_count; sync++) {
		const uint32_t *const own =
			&slot->syncs[(uint64_t)sync * STEP_SYNC_FIELDS];
		status = THEN(step_mirror_sync(driver, own[0], own[1],
					       own[STEP_SYNC_FIELDS - 1u]));
	}
	(void)pthread_mutex_lock(&pipeline->lock);
	pipeline->borrowed = 0;
	moved(pipeline);
	(void)pthread_mutex_unlock(&pipeline->lock);
	return status;
}

/* The card's task (task) of the slot's step: see the top. */
MUST_CHECK static result_status task_run(struct step_driver *driver,
					 struct pipeline_slot *slot,
					 uint32_t card, uint32_t task,
					 bool *retires_out)
{
	struct step_pipeline *const pipeline = driver->pipeline;
	const struct execution_program *const program = slot->program;
	const struct hand_off_record *const hand_offs =
		driver->programs[0]->hand_offs;
	const struct pipeline_visit *const visit =
		visit_of(pipeline, card, task);
	const bool runs = task < slot->visit_count[card],
		   is_last = task + 1u == slot->task_count[card];
	const bool samples =
		runs && is_last && card == program->result_card &&
		!step_is_headless(program, slot->rows, slot->row_count);
	const bool is_current = pipeline->step_on_card[card] == slot->sequence;
	result_status status = runs && slot->sync_count != 0 &&
					       card == driver->mirror_source &&
					       task == pipeline->mirror_visit ?
				       mirrors_synced(driver, slot) :
				       OK;
	status = samples && slot->sessions_changed ?
			 THEN(step_copy_begin(
				 driver, card,
				 program->cards[card].session_offset,
				 slot->block + driver->session_staging,
				 (uint64_t)program->limits.session_capacity *
					 STEP_SESSION_BYTES,
				 false)) :
			 status;
	if (runs && !is_current) {
		status = THEN(step_card_begin(
			driver, slot->engram_step, slot->block, slot->row_ids,
			slot->row_count, card, task == 0));
		status = THEN(
			step_views_begin(driver, program, slot->block, card));
		pipeline->step_on_card[card] = slot->sequence;
	}
	uint32_t followed = NO_MARK;
	for (uint32_t index = 0; index < visit->incoming_count && status == OK;
	     index++) {
		const uint32_t hand_off =
			pipeline->incoming[visit->first_incoming + index];
		const uint32_t mark = pipeline->hand_off_marks[hand_off];
		if (!is_handed(driver, slot, hand_off)) {
			continue;
		}
		status = sent_wait(driver, slot, hand_off, card) ?
				 OK :
				 STATUS_DEVICE_ERROR;
		status = mark >= pipeline->slot_marks || mark == followed ?
				 status :
				 THEN(driver->backend->mark_follow(
					 driver->cards[card],
					 driver->cards[hand_offs[hand_off]
							       .from_card],
					 (uint32_t)(slot - pipeline->slots) *
							 pipeline->slot_marks +
						 mark));
		followed = mark;
		status = THEN(step_hand_off_copies(driver, slot->block,
						   hand_off, slot->rows,
						   slot->row_count, false));
	}
	for (uint32_t segment = visit->first_segment, last = 0;
	     runs && segment <= visit->last_segment &&
	     segment < slot->segment_count && status == OK;
	     segment = ++last) {
		uint32_t hand_off = pipeline->run_hand_offs[segment];
		last = step_run_last(program, segment, hand_off);
		const uint32_t graph = slot->run_graphs != NULL ?
					       slot->run_graphs[segment] :
					       0;
		const uint32_t first_hand_off = hand_off;
		bool is_sent = false;
		driver->uncovered_work[card] = true;
		status = graph != 0 ?
				 driver->backend->graph_run(driver->cards[card],
							    graph - 1u) :
				 driver->backend->launch_run(
					 driver->cards[card],
					 &program->cards[card].launches
						  [program->segments[segment]
							   .first_launch],
					 step_run_launch_count(program, segment,
							       last));
		for (; hand_off < program->hand_off_count &&
		       hand_offs[hand_off].after_segment == last;
		     hand_off++) {
			const bool is_kept = is_handed(driver, slot, hand_off);
			status = is_kept ? THEN(step_hand_off_copies(
						   driver, slot->block,
						   hand_off, slot->rows,
						   slot->row_count, true)) :
					   status;
			is_sent = is_sent || is_kept;
		}
		const uint32_t mark =
			is_sent ? pipeline->hand_off_marks[first_hand_off] :
				  NO_MARK;
		status = !is_sent ?
				 status :
			 mark < pipeline->slot_marks ?
				 THEN(driver->backend->mark_record(
					 driver->cards[card],
					 (uint32_t)(slot - pipeline->slots) *
							 pipeline->slot_marks +
						 mark)) :
				 THEN(card_wait(driver, card));
		(void)pthread_mutex_lock(&pipeline->lock);
		for (uint32_t index = first_hand_off;
		     index < hand_off && status == OK; index++) {
			slot->sent[index] =
				is_handed(driver, slot, index) ? 1u : 0u;
		}
		moved(pipeline);
		(void)pthread_mutex_unlock(&pipeline->lock);
	}
	status = samples ? THEN(step_copy_begin(
				   driver, card,
				   program->cards[card].result_offset,
				   slot->block + driver->result_staging,
				   step_result_span(program, slot->rows,
						    slot->row_count),
				   true)) :
			   status;
	/* every older step has run its last visit here; no row of these sessions follows before the step finished */
	for (uint32_t index = 0; is_last && index < slot->saved_count; index++)
		status = THEN(step_checkpoint_launch(
			driver, card, slot->saved[index], false));
	/* every copy of the block and every launch of the step done before its slot may be taken again: the retire
	 * mark, or a wait for the card */
	*retires_out = is_last && pipeline->retires_by_mark && status == OK;
	slot->retire_tickets[card] = *retires_out ? driver->last_ticket[card] :
						    0;
	return !is_last	    ? status :
	       *retires_out ? THEN(driver->backend->mark_record(
				      driver->cards[card],
				      (uint32_t)(slot - pipeline->slots) *
						      pipeline->slot_marks +
					      pipeline->slot_marks - 1u)) :
			      THEN(card_wait(driver, card));
}

static void *card_worker(void *argument)
{
	const struct worker_start *const start = argument;
	struct step_driver *const driver = start->driver;
	struct step_pipeline *const pipeline = driver->pipeline;
	const uint32_t card = start->card, bit = 1u << start->card;
	(void)prctl(
		PR_SET_TIMERSLACK, WORKER_TIMER_SLACK_NANOSECONDS, 0, 0,
		0); /* its waits' sleeps end when asked, not up to 50 us late */
	(void)pthread_mutex_lock(&pipeline->lock);
	struct progress seen = progress_begun(pipeline);
	while (pipeline->failure == OK && !pipeline->is_ending) {
		bool has_work = false;
		const bool is_borrowed = (pipeline->borrowed & bit) != 0;
		struct pipeline_slot *const slot =
			is_borrowed ? NULL :
				      ready_slot(driver, card, &has_work);
		if (is_borrowed != ((pipeline->parked & bit) != 0)) {
			pipeline->parked ^= bit; /* stands still, or goes on */
			moved(pipeline);
		}
		const bool retires = !is_borrowed &&
				     is_retiring(pipeline, card);
		/* with nothing else to run and none in flight, it waits for the card */
		const bool waits = retires && slot == NULL && !has_work;
		if (retires) {
			const result_status status =
				retired(driver, card, waits);
			pipeline->failure = pipeline->failure == OK ?
						    status :
						    pipeline->failure;
		}
		if (waits)
			continue; /* the lock was away: a step that came meanwhile is seen before it sleeps */
		if (slot == NULL) {
			/* a borrowed worker has no deadline: its borrower's wait has */
			progress_wait(driver, &seen,
				      has_work ||
					      (retires &&
					       is_retiring(pipeline, card)));
			continue;
		}
		const uint32_t task = slot->tasks_done[card];
		bool retires_by_mark = false;
		(void)pthread_mutex_unlock(&pipeline->lock);
		const result_status status =
			task_run(driver, slot, card, task, &retires_by_mark);
		(void)pthread_mutex_lock(&pipeline->lock);
		pipeline->live_busy_ns[card] = driver->live_busy_ns[card];
		pipeline->live_visits[card] += status == OK ? 1u : 0u;
		pipeline->live_steps[card] +=
			status == OK && task + 1u == slot->task_count[card] ?
				1u :
				0u;
		pipeline->failure = pipeline->failure == OK ? status :
							      pipeline->failure;
		slot->tasks_done[card] += status == OK ? 1u : 0u;
		const bool ended = status == OK &&
				   slot->tasks_done[card] ==
					   slot->task_count[card];
		slot->done_cards |= ended && !retires_by_mark ? bit : 0u;
		slot->retiring |= ended && retires_by_mark ? bit : 0u;
		moved(pipeline);
	}
	/* its steps' work ends before the staging may go */
	if (is_retiring(pipeline, card)) {
		(void)pthread_mutex_unlock(&pipeline->lock);
		const result_status waited = card_wait(driver, card);
		(void)pthread_mutex_lock(&pipeline->lock);
		pipeline->failure = pipeline->failure == OK ? waited :
							      pipeline->failure;
	}
	pipeline->parked |= bit; /* it touches its card no more */
	moved(pipeline);
	(void)pthread_mutex_unlock(&pipeline->lock);
	return NULL;
}

/* TP flights keep the public queue/finish contract but one coordinator owns every card. Whole-flight retirement
 * prevents shared STEP, scratch, mailbox or state aliases between flights. This mode promises no GPU overlap. */
MUST_CHECK static result_status group_slot_run(struct step_driver *driver,
					       struct pipeline_slot *slot)
{
	const struct execution_program *const program = slot->program;
	result_status status = OK;
	for (uint32_t sync = 0; sync < slot->sync_count && status == OK;
	     sync++) {
		const uint32_t *const own =
			&slot->syncs[(uint64_t)sync * STEP_SYNC_FIELDS];
		status = step_mirror_sync(driver, own[0], own[1],
					  own[STEP_SYNC_FIELDS - 1u]);
	}
	if (slot->sessions_changed)
		status = THEN(step_copy_begin(
			driver, program->result_card,
			program->cards[program->result_card].session_offset,
			slot->block + driver->session_staging,
			(uint64_t)program->limits.session_capacity *
				STEP_SESSION_BYTES,
			false));
	for (uint32_t card = 0; card < program->card_count && status == OK;
	     card++) {
		status = step_card_begin(driver, slot->engram_step, slot->block,
					 slot->row_ids, slot->row_count, card,
					 false); /* gathered at submit */
		status = THEN(
			step_views_begin(driver, program, slot->block, card));
	}
	status = THEN(step_companions_enqueue(driver, program, slot->run_graphs,
					      slot->rows, slot->row_count,
					      slot->block));
	status = THEN(step_pool_host_queue(
		driver, slot->rows, slot->row_count,
		STEP_POOL_EVERY_CARD)); /* behind the flight, in its card waits */
	/* Even a failed submit may have left peer readers queued. Attempt every card's completion proof. */
	for (uint32_t card = 0; card < program->card_count; card++) {
		const result_status waited = card_wait(driver, card);
		status = status == OK ? waited : status;
	}
	return status;
}

static void *group_worker(void *argument)
{
	const struct worker_start *const start = argument;
	struct step_driver *const driver = start->driver;
	struct step_pipeline *const pipeline = driver->pipeline;
	uint64_t next = 1u;
	struct progress seen = { .still = counted_wait_begun(
					 monotonic_nanoseconds()) };
	if (driver->schedule.group_slack == STEP_GROUP_SLACK_FINE)
		(void)prctl(
			PR_SET_TIMERSLACK, WORKER_TIMER_SLACK_NANOSECONDS, 0, 0,
			0); /* its card waits' polls see a step's end on time */
	(void)pthread_mutex_lock(&pipeline->lock);
	while (!pipeline->is_ending && pipeline->failure == OK) {
		if (next > pipeline->submitted) {
			progress_wait(driver, &seen, false);
			continue;
		}
		struct pipeline_slot *const slot =
			&pipeline->slots[next % pipeline->depth];
		(void)pthread_mutex_unlock(&pipeline->lock);
		const result_status status = group_slot_run(driver, slot);
		(void)pthread_mutex_lock(&pipeline->lock);
		pipeline->failure = pipeline->failure == OK ? status :
							      pipeline->failure;
		if (status == OK) {
			slot->done_cards = pipeline->every_card;
			uint32_t visited = 0;
			for (uint32_t segment = 0;
			     segment < slot->segment_count; segment++) {
				const uint32_t card =
					slot->program->segments[segment].card;
				pipeline->live_visits[card] +=
					segment == 0 || slot->program->segments[segment -
										1u]
									.card !=
								card ?
						1u :
						0u;
				pipeline->live_steps[card] +=
					(visited & (1u << card)) == 0 ? 1u : 0u;
				visited |= 1u << card;
			}
			next++;
		}
		moved(pipeline);
	}
	pipeline->parked = pipeline->every_card;
	moved(pipeline);
	(void)pthread_mutex_unlock(&pipeline->lock);
	return NULL;
}

/* Each side has one owner, including its backend completion bookkeeping. Downloads live in the flight's block;
 * no native tail kernel reads a CMP arena. The complete prefix wait also retires peer readers before scratch reuse. */
MUST_CHECK static result_status overlap_slot_run(struct step_driver *driver,
						 struct pipeline_slot *slot,
						 bool tail)
{
	const struct execution_program *const program = slot->program;
	const uint32_t first_card = tail ? PREFIX_CARDS : 0u;
	const uint32_t card_end = tail ? OVERLAP_CARDS : PREFIX_CARDS;
	result_status status = OK;
	if (tail && slot->sessions_changed)
		status = step_copy_begin(
			driver, program->result_card,
			program->cards[program->result_card].session_offset,
			slot->block + driver->session_staging,
			(uint64_t)program->limits.session_capacity *
				STEP_SESSION_BYTES,
			false);
	for (uint32_t card = first_card; card < card_end && status == OK;
	     card++) {
		status = step_card_begin(driver, slot->engram_step, slot->block,
					 slot->row_ids, slot->row_count, card,
					 false);
		status = THEN(
			step_views_begin(driver, program, slot->block, card));
	}
	status = tail ? THEN(step_companions_tail_enqueue(
				driver, program, slot->run_graphs, slot->rows,
				slot->row_count, slot->block,
				driver->pipeline->prefix_segments)) :
			THEN(step_companions_prefix_enqueue(
				driver, program, slot->run_graphs, slot->rows,
				slot->row_count, slot->block,
				driver->pipeline->prefix_segments));
	/* the host copy of this side's cards behind its half (a rewind's too); the other side's are that side's own */
	status = THEN(
		step_pool_host_queue(driver, slot->rows, slot->row_count,
				     (1u << card_end) - (1u << first_card)));
	/* A refused enqueue may already have submitted peer-waiting work. Drain every card owned by this worker. */
	for (uint32_t card = first_card; card < card_end; card++) {
		const result_status waited = card_wait(driver, card);
		status = status == OK ? waited : status;
	}
	return status;
}

static void *overlap_worker(void *argument)
{
	const struct worker_start *const start = argument;
	struct step_driver *const driver = start->driver;
	struct step_pipeline *const pipeline = driver->pipeline;
	const bool tail = start->card != 0;
	const uint32_t cards = tail ? 1u << PREFIX_CARDS : PREFIX_MASK;
	uint64_t next = 1u;
	struct progress seen = { .still = counted_wait_begun(
					 monotonic_nanoseconds()) };
	if (driver->schedule.group_slack == STEP_GROUP_SLACK_FINE)
		(void)prctl(PR_SET_TIMERSLACK, WORKER_TIMER_SLACK_NANOSECONDS,
			    0, 0, 0); /* as group_worker's */
	(void)pthread_mutex_lock(&pipeline->lock);
	while (!pipeline->is_ending && pipeline->failure == OK) {
		if (next > pipeline->submitted) {
			progress_wait(driver, &seen, false);
			continue;
		}
		struct pipeline_slot *const slot =
			&pipeline->slots[next % pipeline->depth];
		if (tail && (slot->done_cards & PREFIX_MASK) != PREFIX_MASK) {
			progress_wait(driver, &seen, true);
			continue;
		}
		(void)pthread_mutex_unlock(&pipeline->lock);
		const result_status status =
			overlap_slot_run(driver, slot, tail);
		(void)pthread_mutex_lock(&pipeline->lock);
		pipeline->failure = pipeline->failure == OK ? status :
							      pipeline->failure;
		if (status == OK) {
			slot->done_cards |= cards;
			uint32_t visited = 0;
			for (uint32_t segment = 0;
			     segment < slot->segment_count; segment++) {
				const uint32_t card =
					slot->program->segments[segment].card;
				if ((cards >> card & 1u) == 0)
					continue;
				pipeline->live_visits[card] +=
					segment == 0 || slot->program->segments[segment -
										1u]
									.card !=
								card ?
						1u :
						0u;
				pipeline->live_steps[card] +=
					(visited & (1u << card)) == 0 ? 1u : 0u;
				visited |= 1u << card;
			}
			next++;
		}
		moved(pipeline);
	}
	pipeline->parked |= cards;
	moved(pipeline);
	(void)pthread_mutex_unlock(&pipeline->lock);
	return NULL;
}

/* Fail closed before allocating or starting workers. A short/front program can stop in the common prefix;
 * otherwise its first tail segment must be the common split. The driver already validates shared prefix records. */
static uint32_t overlap_split(const struct step_driver *driver)
{
	if (driver->companion_segments == NULL ||
	    driver->image_programs != NULL || driver->mirror_cards != 0)
		return 0;
	const struct execution_program *const first = driver->programs[0];
	uint32_t split = 0;
	while (split < first->segment_count &&
	       first->segments[split].card < PREFIX_CARDS)
		split++;
	if (split == 0 || split == first->segment_count)
		return 0;
	bool has_quad = false;
	for (uint32_t segment = 0; segment < split; segment++) {
		const uint32_t companion = driver->companion_segments[segment];
		if (companion == STEP_NO_COMPANION || companion < segment)
			continue;
		if (companion - segment != PREFIX_CARDS - 1u ||
		    companion >= split)
			return 0;
		uint32_t mask = 0;
		for (uint32_t member = segment; member <= companion; member++)
			mask |= 1u << first->segments[member].card;
		if (mask != PREFIX_MASK)
			return 0;
		has_quad = true;
	}
	if (!has_quad)
		return 0;
	for (uint32_t index = 0; index < driver->program_count; index++) {
		const struct execution_program *const program =
			driver->programs[index];
		if (program->card_count != OVERLAP_CARDS ||
		    program->result_card != PREFIX_CARDS ||
		    program->kind == PROGRAM_BATCH ||
		    program->expert_pause_count != 0 ||
		    program->front_segment_count > split)
			return 0;
		for (uint32_t segment = 0; segment < program->segment_count;
		     segment++) {
			const uint32_t card = program->segments[segment].card;
			if ((segment < split && card >= PREFIX_CARDS) ||
			    (segment >= split && card != PREFIX_CARDS))
				return 0;
		}
		for (uint32_t hand_off = 0; hand_off < program->hand_off_count;
		     hand_off++) {
			const struct hand_off_record *const transfer =
				&program->hand_offs[hand_off];
			if (transfer->from_card >= PREFIX_CARDS ||
			    transfer->after_segment >= split)
				return 0;
		}
	}
	return split;
}

void step_live_cards(struct step_driver *driver,
		     struct engine_card_stats *cards, uint32_t card_count)
{
	struct step_pipeline *const pipeline = driver->pipeline;
	if (pipeline != NULL) {
		(void)pthread_mutex_lock(&pipeline->lock);
		for (uint32_t card = 0; card < card_count; card++) {
			cards[card].busy_ns = pipeline->live_busy_ns[card];
			cards[card].steps = pipeline->live_steps[card];
			cards[card].visits = pipeline->live_visits[card];
		}
		(void)pthread_mutex_unlock(&pipeline->lock);
	}
	for (uint32_t card = 0; card < card_count; card++) {
		cards[card].busy_available = false;
		cards[card].busy_observed_ns = 0;
		for (uint32_t attempt = 0;
		     attempt < STEP_BUSY_SNAPSHOT_ATTEMPTS; attempt++) {
			const unsigned long long before = atomic_load_explicit(
				&driver->live_wait_sequence[card],
				memory_order_seq_cst);
			if (before % STEP_WAIT_SEQUENCE_STRIDE != 0) {
				continue;
			}
			const uint64_t completed = atomic_load_explicit(
				&driver->live_wait_completed_ns[card],
				memory_order_seq_cst);
			const uint64_t began = atomic_load_explicit(
				&driver->live_wait_started_ns[card],
				memory_order_seq_cst);
			const uint64_t observed = step_clock_ns();
			const unsigned long long after = atomic_load_explicit(
				&driver->live_wait_sequence[card],
				memory_order_seq_cst);
			if (before == after && observed != 0 &&
			    (began == 0 || observed >= began)) {
				cards[card].busy_ns =
					completed +
					(began != 0 ? observed - began : 0);
				cards[card].busy_observed_ns = observed;
				cards[card].busy_available = true;
				break;
			}
		}
	}
}

/* The visit of card that holds segment of the first program: its place among the card's visits. */
static uint32_t visit_holding(const struct step_pipeline *pipeline,
			      uint32_t card, uint32_t segment)
{
	uint32_t local = 0;
	while (local + 1u < pipeline->visit_count[card] &&
	       visit_of(pipeline, card, local)->last_segment < segment) {
		local++;
	}
	return local;
}

/* The tables of the visits (see the top) from the first program, which the driver checked: each card's visits and its
 * closing one, the hand-offs each takes in, the leases; each hand-off's mark, each segment's hand-offs before it. */
static void visits_prepare(const struct step_driver *driver,
			   struct step_pipeline *pipeline)
{
	const struct execution_program *const first = driver->programs[0];
	const struct segment_record *const segments = first->segments;
	uint32_t total = 0;
	for (uint32_t segment = 0; segment < first->segment_count; segment++) {
		pipeline->visit_count[segments[segment].card] +=
			segment == 0 || segments[segment - 1u].card !=
						segments[segment].card ?
				1u :
				0u;
	}
	for (uint32_t card = 0; card < first->card_count; card++) {
		pipeline->first_visit[card] = total;
		total += pipeline->visit_count[card] + 1u;
		pipeline->visits[total - 1u] =
			(struct pipeline_visit){ NO_SEGMENT, NO_SEGMENT, 0, 0,
						 0 };
		pipeline->early_cards |=
			pipeline->visit_count[card] == 1u &&
					(driver->mirror_cards >> card & 1u) ==
						0 ?
				1u << card :
				0u;
	}
	uint32_t seen[BACKEND_MAXIMUM_CARDS] = { 0 };
	for (uint32_t segment = 0; segment < first->segment_count; segment++) {
		const uint32_t card = segments[segment].card;
		if (segment == 0 || segments[segment - 1u].card != card) {
			pipeline->visits[pipeline->first_visit[card] +
					 seen[card]++] =
				(struct pipeline_visit){ segment, segment, 0, 0,
							 0 };
		}
		pipeline->visits[pipeline->first_visit[card] + seen[card] - 1u]
			.last_segment = segment;
	}
	/* a hand-off goes up before the first visit of its card behind its segment: count, place, fill */
	for (uint32_t pass = 0; pass <= 1u; pass++) {
		for (uint32_t index = 0; index < first->hand_off_count;
		     index++) {
			const struct hand_off_record *const hand_off =
				&first->hand_offs[index];
			uint32_t local = 0;
			while (local < pipeline->visit_count[hand_off->to_card] &&
			       visit_of(pipeline, hand_off->to_card, local)
					       ->first_segment <
				       hand_off->after_segment) {
				local++;
			}
			struct pipeline_visit *const visit =
				&pipeline->visits[pipeline->first_visit
							  [hand_off->to_card] +
						  local];
			if (pass != 0) {
				pipeline->incoming[visit->first_incoming +
						   visit->incoming_count] =
					index;
			}
			visit->incoming_count++;
		}
		for (uint32_t visit = 0, placed = 0; visit < total && pass == 0;
		     visit++) {
			pipeline->visits[visit].first_incoming = placed;
			placed += pipeline->visits[visit].incoming_count;
			pipeline->visits[visit].incoming_count = 0;
		}
	}
	for (uint32_t index = 0; index < first->lease_count; index++) {
		const struct visit_lease *const lease = &first->leases[index];
		const uint32_t end = visit_holding(pipeline, lease->card,
						   lease->last_segment);
		struct pipeline_visit *const visit =
			&pipeline->visits[pipeline->first_visit[lease->card] +
					  visit_holding(pipeline, lease->card,
							lease->first_segment)];
		visit->lease_end = end > visit->lease_end ? end :
							    visit->lease_end;
	}
	/* every worker numbers the sending runs alike: a run's mark on its card is what its receivers follow */
	for (uint32_t segment = 0, last = 0, hand_off = 0, sending = 0;
	     segment < first->segment_count; segment = ++last) {
		last = step_run_last(first, segment, hand_off);
		const uint32_t first_hand_off = hand_off;
		while (hand_off < first->hand_off_count &&
		       first->hand_offs[hand_off].after_segment == last) {
			pipeline->hand_off_marks[hand_off++] = sending;
		}
		sending += hand_off != first_hand_off ? 1u : 0u;
	}
	for (uint32_t segment = 0, hand_off = 0; segment < first->segment_count;
	     segment++) {
		while (hand_off < first->hand_off_count &&
		       first->hand_offs[hand_off].after_segment < segment) {
			hand_off++;
		}
		pipeline->run_hand_offs[segment] = hand_off;
	}
	pipeline->mirror_visit = driver->mirror_source < first->card_count ?
					 visit_holding(pipeline,
						       driver->mirror_source,
						       driver->mirror_segment) :
					 NO_SEGMENT;
}

/* A submitted step's tasks on each card (see the top); a card with none is done with it. */
static void tasks_count(const struct step_driver *driver,
			struct pipeline_slot *slot)
{
	const struct step_pipeline *const pipeline = driver->pipeline;
	slot->done_cards = 0;
	slot->retiring = 0;
	for (uint32_t card = 0; card < driver->programs[0]->card_count;
	     card++) {
		uint32_t count = 0;
		while (count < pipeline->visit_count[card] &&
		       visit_of(pipeline, card, count)->first_segment <
			       slot->segment_count) {
			count++;
		}
		const struct pipeline_visit *const next =
			visit_of(pipeline, card, count);
		bool is_handed_one = false;
		for (uint32_t index = 0;
		     index < next->incoming_count && !is_handed_one; index++) {
			is_handed_one = is_handed(
				driver, slot,
				pipeline->incoming[next->first_incoming +
						   index]);
		}
		slot->visit_count[card] = count;
		slot->task_count[card] = count + (is_handed_one ? 1u : 0u);
		slot->tasks_done[card] = 0;
		slot->done_cards |= slot->task_count[card] == 0 ? 1u << card :
								  0u;
	}
}

MUST_CHECK static result_status pipeline_start(struct step_driver *driver,
					       uint32_t depth, bool overlap)
{
	if (driver != NULL && driver->failure != OK) {
		return driver->failure;
	}
	if (driver != NULL && step_rounds_is_batch(driver)) {
		if (overlap || depth != 1u || driver->pipeline != NULL ||
		    driver->sequence != 0 || driver->batch_eager_started)
			return STATUS_INVALID_ARGUMENT;
		/* BATCH is one eager, all-owner transaction. Queued history and rollback are not admitted. */
		driver->batch_eager_started = true;
		return OK;
	}
	/* a driver's largest program has rows: program_prepare refuses 0 */
	if (driver == NULL || driver->largest_row_count == 0 ||
	    driver->pipeline != NULL || driver->sequence != 0 ||
	    depth < LEAST_DEPTH || depth > STEP_PIPELINE_MOST ||
	    (driver->flight_bank_count != 0 &&
	     depth > driver->flight_bank_count)) {
		LOG_ERROR(
			"step pipeline: refused: no driver, a second or late start, or a depth outside %u to %u",
			LEAST_DEPTH, STEP_PIPELINE_MOST);
		return STATUS_INVALID_ARGUMENT;
	}
	const struct execution_program *const first = driver->programs[0];
	const uint32_t split = overlap ? overlap_split(driver) : 0u;
	if (overlap && split == 0)
		return STATUS_UNSUPPORTED;
	if (first->expert_pause_count != 0) {
		LOG_ERROR(
			"step pipeline: programs with expert pauses take a step at a time");
		return STATUS_UNSUPPORTED;
	}
	const size_t slot_bytes = size_round_up(
		driver->staging_bytes, BACKEND_STAGING_ALIGNMENT_BYTES);
	const size_t slot_row_ids = size_multiply(
		driver->largest_row_count,
		size_multiply(driver->table_count, driver->rows_per_token));
	const size_t slot_syncs =
		size_multiply(first->limits.session_capacity, STEP_SYNC_FIELDS);
	const size_t row_id_count =
		size_add(size_multiply(depth, slot_row_ids), 1u);
	const size_t sent_count =
		size_add(size_multiply(depth, first->hand_off_count), 1u);
	const size_t row_count =
		size_multiply(depth, driver->largest_row_count);
	const size_t visit_count =
		size_add(first->segment_count, first->card_count);
	size_t sync_count =
		size_add(size_multiply(depth, slot_syncs),
			 size_multiply(HAND_OFF_TABLES, first->hand_off_count));
	sync_count = size_add(sync_count, size_add(first->segment_count, 1u));
	const size_t staging_bytes = size_multiply(depth, slot_bytes);
	if (row_id_count > SIZE_MAX / sizeof(uint64_t) ||
	    sent_count == SIZE_MAX ||
	    row_count > SIZE_MAX / sizeof(struct step_row_record) ||
	    visit_count > SIZE_MAX / sizeof(struct pipeline_visit) ||
	    sync_count > SIZE_MAX / sizeof(uint32_t) ||
	    staging_bytes == SIZE_MAX) {
		return STATUS_INVALID_ARGUMENT;
	}

	struct step_pipeline *const pipeline = calloc(1, sizeof(*pipeline));
	if (pipeline == NULL) {
		return STATUS_OUT_OF_MEMORY;
	}
	pipeline->depth = depth;
	const struct step_pipeline_schedule *const schedule = &driver->schedule;
	pipeline->is_oldest_first = schedule->order ==
				    STEP_PIPELINE_ORDER_OLDEST;
	pipeline->prefix_segments = split;
	if (driver->flight_bank_count != 0) {
		const uint64_t owner_words =
			((uint64_t)first->limits.session_capacity +
			 OWNER_WORD_BITS - 1u) /
			OWNER_WORD_BITS;
		if (owner_words > SIZE_MAX / sizeof(uint64_t) / depth) {
			free(pipeline);
			return STATUS_OUT_OF_MEMORY;
		}
		pipeline->owner_words = (uint32_t)owner_words;
		pipeline->owner_bits =
			calloc((size_t)depth * pipeline->owner_words,
			       sizeof(uint64_t));
	}
	pipeline->slot_marks = driver->backend->mark_record != NULL &&
					       driver->backend->mark_follow !=
						       NULL ?
				       BACKEND_MAXIMUM_MARKS / depth :
				       0;
	/* The schedule's gate and retirement are the per-card workers' (a TP group's coordinator and the overlap's two
	 * workers keep the queued hand-off and the wait for the card), on a backend that polls marks. */
	const bool polls_marks = !overlap &&
				 driver->companion_segments == NULL &&
				 pipeline->slot_marks != 0 &&
				 driver->backend->mark_passed != NULL;
	pipeline->polls_arrival = polls_marks &&
				  schedule->arrival !=
					  STEP_PIPELINE_ARRIVAL_QUEUED;
	pipeline->polls_every_step = pipeline->polls_arrival &&
				     schedule->arrival ==
					     STEP_PIPELINE_ARRIVAL_ALL;
	pipeline->polls_returns = pipeline->polls_arrival &&
				  schedule->arrival ==
					  STEP_PIPELINE_ARRIVAL_RETURNS;
	pipeline->retires_by_mark = polls_marks && pipeline->slot_marks > 1u &&
				    schedule->retire ==
					    STEP_PIPELINE_RETIRE_MARK;
	pipeline->row_ids = calloc(row_id_count, sizeof(uint64_t));
	pipeline->sent = calloc(sent_count, sizeof(uint8_t));
	pipeline->rows = calloc(row_count, sizeof(*pipeline->rows));
	pipeline->visits = calloc(visit_count, sizeof(*pipeline->visits));
	/* the syncs, then the hand-offs in, their marks, the segments' hand-offs before them */
	pipeline->syncs = calloc(sync_count, sizeof(uint32_t));
	result_status status =
		pipeline->row_ids == NULL || pipeline->sent == NULL ||
				pipeline->rows == NULL ||
				pipeline->visits == NULL ||
				pipeline->syncs == NULL ||
				(pipeline->owner_words != 0 &&
				 pipeline->owner_bits == NULL) ?
			STATUS_OUT_OF_MEMORY :
			driver->backend->staging_allocate(
				staging_bytes, (void **)&pipeline->staging);
	pthread_condattr_t monotonic;
	pipeline->has_lock = status == OK &&
			     pthread_mutex_init(&pipeline->lock, NULL) == 0;
	const bool has_attributes = pipeline->has_lock &&
				    pthread_condattr_init(&monotonic) == 0;
	pipeline->has_condition =
		has_attributes &&
		pthread_condattr_setclock(&monotonic, CLOCK_MONOTONIC) == 0 &&
		pthread_cond_init(&pipeline->changed, &monotonic) == 0;
	if (has_attributes) {
		(void)pthread_condattr_destroy(&monotonic);
	}
	status = status == OK && !pipeline->has_condition ?
			 STATUS_OUT_OF_MEMORY :
			 status;
	if (status == OK) {
		pipeline->incoming = pipeline->syncs + depth * slot_syncs;
		pipeline->hand_off_marks =
			pipeline->incoming + first->hand_off_count;
		pipeline->run_hand_offs =
			pipeline->hand_off_marks + first->hand_off_count;
		visits_prepare(driver, pipeline);
		/* a slot's last mark is its retire mark: a run past the rest waits for its card */
		for (uint32_t index = 0;
		     pipeline->retires_by_mark && index < first->hand_off_count;
		     index++)
			pipeline->hand_off_marks[index] =
				pipeline->hand_off_marks[index] + 1u <
						pipeline->slot_marks ?
					pipeline->hand_off_marks[index] :
					pipeline->slot_marks;
		if (driver->flight_bank_count != 0) {
			const struct visit_lease *const guard =
				&driver->flight_owner_guard;
			pipeline->owner_card = guard->card;
			pipeline->owner_first_visit = visit_holding(
				pipeline, guard->card, guard->first_segment);
			pipeline->owner_last_visit = visit_holding(
				pipeline, guard->card, guard->last_segment);
		}
	}
	for (uint32_t index = 0; index < depth && status == OK; index++) {
		pipeline->slots[index] = (struct pipeline_slot){
			.block = pipeline->staging + index * slot_bytes,
			.row_ids = pipeline->row_ids + index * slot_row_ids,
			.sent = pipeline->sent +
				(uint64_t)index * first->hand_off_count,
			.syncs = pipeline->syncs + index * slot_syncs,
			.rows = pipeline->rows +
				(uint64_t)index * driver->largest_row_count
		};
		status = engram_steps_of(driver->engram) != NULL ?
				 engram_step_create(
					 engram_steps_of(driver->engram),
					 &pipeline->slots[index].engram_step) :
				 status;
	}
	driver->pipeline = pipeline;
	sigset_t sent_signals, before;
	bool is_masked = status == OK && sigfillset(&sent_signals) == 0;
	for (uint32_t index = 0;
	     index < sizeof(fault_signals) / sizeof(fault_signals[0]);
	     index++) {
		is_masked = is_masked &&
			    sigdelset(&sent_signals, fault_signals[index]) == 0;
	}
	is_masked = is_masked &&
		    pthread_sigmask(SIG_SETMASK, &sent_signals, &before) == 0;
	status = status == OK && !is_masked ? STATUS_OUT_OF_MEMORY : status;
	const bool serial_groups = driver->companion_segments != NULL;
	const uint32_t workers = overlap       ? OVERLAP_WORKERS :
				 serial_groups ? 1u :
						 first->card_count;
	if (serial_groups)
		pipeline->every_card = (1u << first->card_count) - 1u;
	for (uint32_t card = 0; card < workers && status == OK; card++) {
		pipeline->starts[card] = (struct worker_start){ driver, card };
		status = pthread_create(&pipeline->workers[card], NULL,
					overlap	      ? overlap_worker :
					serial_groups ? group_worker :
							card_worker,
					&pipeline->starts[card]) == 0 ?
				 OK :
				 STATUS_OUT_OF_MEMORY;
		pipeline->worker_count += status == OK ? 1u : 0u;
		pipeline->every_card |= 1u << card;
	}
	if (is_masked) {
		(void)pthread_sigmask(SIG_SETMASK, &before, NULL);
	}
	if (status != OK) {
		step_pipeline_stop(driver);
		step_pipeline_free(driver, false);
	}
	/* before any step: the workers take none until a submit, behind the pipeline's lock */
	if (status == OK && !overlap && !serial_groups &&
	    driver->schedule.side_copies != STEP_SIDE_COPIES_OFF)
		step_side_copies_open(driver, STEP_SIDE_LEAST_BYTES,
				      driver->schedule.side_copies ==
						      STEP_SIDE_COPIES_ALL ?
					      0 :
					      STEP_SIDE_LEAST_BYTES);
	return status;
}

result_status
step_pipeline_schedule_choose(struct step_driver *driver,
			      const struct step_pipeline_schedule *schedule)
{
	if (driver == NULL || schedule == NULL ||
	    (uint32_t)schedule->order > STEP_PIPELINE_ORDER_DIAGONAL ||
	    (uint32_t)schedule->arrival > STEP_PIPELINE_ARRIVAL_ALL ||
	    (uint32_t)schedule->retire > STEP_PIPELINE_RETIRE_MARK ||
	    (uint32_t)schedule->side_copies > STEP_SIDE_COPIES_ALL ||
	    (uint32_t)schedule->group_slack > STEP_GROUP_SLACK_PROCESS ||
	    driver->pipeline != NULL)
		return STATUS_INVALID_ARGUMENT;
	driver->schedule = *schedule;
	return OK;
}

result_status step_pipeline_start(struct step_driver *driver, uint32_t depth)
{
	return pipeline_start(driver, depth, false);
}

result_status step_pipeline_overlap_start(struct step_driver *driver,
					  uint32_t depth)
{
	return pipeline_start(driver, depth, true);
}

bool step_pipeline_has_card_workers(const struct step_driver *driver)
{
	return driver->pipeline != NULL &&
	       driver->pipeline->prefix_segments == 0 &&
	       driver->companion_segments == NULL;
}

bool step_pipeline_is_idle(const struct step_driver *driver)
{
	return driver->pipeline == NULL ||
	       driver->pipeline->submitted == driver->pipeline->finished;
}

bool step_pipeline_has_session(const struct step_driver *driver, uint32_t slot)
{
	struct step_pipeline *const pipeline = driver->pipeline;
	if (pipeline == NULL)
		return false;
	bool is_held = false;
	/* the submitter's own: no other thread queues or finishes a step */
	for (uint64_t sequence = pipeline->finished + 1u;
	     sequence <= pipeline->submitted && !is_held; sequence++) {
		const struct pipeline_slot *const step =
			&pipeline->slots[sequence % pipeline->depth];
		for (uint32_t row = 0; row < step->row_count && !is_held; row++)
			is_held = step->rows[row].session_slot == slot;
	}
	return is_held;
}

bool step_pipeline_holds(const struct step_driver *driver, uint64_t sequence)
{
	return driver->pipeline != NULL &&
	       sequence > driver->pipeline->finished;
}

uint32_t step_pipeline_depth(const struct step_driver *driver)
{
	return driver != NULL && driver->pipeline != NULL ?
		       driver->pipeline->depth :
		       1u;
}

/* Whether a step of these rows, on every layer, holds the session's row at the boundary or a later one. */
static bool checkpoint_is_reached(struct step_checkpoint saved,
				  const struct step_row_record *rows,
				  uint32_t row_count)
{
	for (uint32_t row = row_count; row-- != 0;)
		if (rows[row].session_slot == saved.session_slot)
			return (uint32_t)rows[row].position >= saved.boundary &&
			       (rows[row].flags & STEP_ROW_FRONT) == 0;
	return false;
}

result_status step_submit(struct step_driver *driver,
			  const struct step_row_record *rows,
			  uint32_t row_count)
{
	if (driver != NULL && driver->failure != OK) {
		return driver->failure;
	}
	struct step_pipeline *const pipeline =
		driver != NULL ? driver->pipeline : NULL;
	result_status status =
		pipeline == NULL ?
			STATUS_INVALID_ARGUMENT :
			step_rows_check(driver, rows, row_count, true);
	const uint32_t saved_count = driver != NULL ? driver->riding_count : 0;
	for (uint32_t index = 0; index < saved_count; index++)
		status = status == OK && !checkpoint_is_reached(
						 driver->riding[index], rows,
						 row_count) ?
				 STATUS_INVALID_ARGUMENT :
				 status;
	if (driver != NULL)
		driver->riding_count = 0;
	if (status != OK) {
		return status;
	}
	if (pipeline->submitted - pipeline->finished >= pipeline->depth) {
		return STATUS_BUSY_VALUE;
	}
	status = step_pool_rows(driver, rows, row_count);
	if (status != OK) {
		return status;
	}
	const uint64_t sequence = ++driver->sequence;
	struct pipeline_slot *const slot =
		&pipeline->slots[sequence % pipeline->depth];
	slot->program = step_program_for_rows(driver, rows, row_count,
					      &slot->run_graphs);
	slot->program = step_flight_program(
		driver, slot->program, (uint32_t)(sequence % pipeline->depth),
		&slot->run_graphs);
	slot->sequence = sequence;
	slot->row_count = row_count;
	slot->is_front = step_is_front(rows, row_count);
	slot->saved_count = saved_count;
	memcpy(slot->saved, driver->riding, sizeof(slot->saved));
	slot->segment_count =
		slot->program != NULL ?
			step_segment_count(slot->program, rows, row_count) :
			0;
	slot->hand_off_count =
		slot->program != NULL ? slot->program->hand_off_count : 0;
	/* the settings go up with the next step that samples (step.h): a step without a head leaves them */
	slot->sessions_changed =
		driver->sessions_changed && slot->program != NULL &&
		!step_is_headless(slot->program, rows, row_count);
	memcpy(slot->rows, rows, row_count * sizeof(*rows));
	if (pipeline->owner_words != 0) {
		uint64_t *const owners = pipeline->owner_bits +
					 (size_t)(slot - pipeline->slots) *
						 pipeline->owner_words;
		memset(owners, 0,
		       (size_t)pipeline->owner_words * sizeof(*owners));
		for (uint32_t row = 0; row < row_count; row++)
			owners[rows[row].session_slot / OWNER_WORD_BITS] |=
				UINT64_C(1)
				<< (rows[row].session_slot % OWNER_WORD_BITS);
	}
	memset(slot->sent, 0, driver->programs[0]->hand_off_count);
	step_block_write(slot->block, sequence, rows, row_count);
	if (slot->program != NULL) {
		step_views_write(driver, slot->program, slot->block, sequence,
				 rows, row_count);
	}
	if (slot->sessions_changed) {
		memcpy(slot->block + driver->session_staging,
		       driver->staging + driver->session_staging,
		       (size_t)driver->programs[0]->limits.session_capacity *
			       STEP_SESSION_BYTES);
		driver->sessions_changed = false;
	}
	status = slot->program == NULL ? STATUS_INVALID_ARGUMENT :
					 step_row_ids(driver, rows, 0,
						      row_count, slot->row_ids);
	/* step I/O: every table's blocks issued now, so a card's visit only waits (the rows' tables behind its first
	 * layers are read while earlier cards run) */
	status = THEN(step_engram_issue(driver, slot->engram_step, slot->block,
					slot->row_ids, row_count));
	/* the coordinator of TP flights (group_slot_run) puts the n-gram rows up as gathered here, behind the step in
	 * flight: a chunk's gathers (about 17 ms at 2,048 rows) leave the cards' path between steps */
	for (uint32_t card = 0;
	     status == OK && driver->companion_segments != NULL &&
	     card < slot->program->card_count;
	     card++)
		status = THEN(step_card_gather(driver, slot->engram_step,
					       slot->block, slot->row_ids,
					       row_count, card));
	slot->sync_count = status == OK ?
				   step_mirror_ranges(driver, rows, row_count,
						      slot->syncs) :
				   0;
	tasks_count(driver, slot);
	/* Even a front step with no tail kernels owns uploads to the native card until its tail worker retires them. */
	if (pipeline->prefix_segments != 0)
		slot->done_cards = 0;
	(void)pthread_mutex_lock(&pipeline->lock);
	status = THEN(pipeline->failure);
	if (status == OK) {
		step_history_commit(driver, rows, row_count);
		pipeline->gates_returns = pipeline->polls_returns &&
					  pipeline->submitted !=
						  pipeline->finished;
		pipeline->submitted = sequence;
		moved(pipeline);
	}
	(void)pthread_mutex_unlock(&pipeline->lock);
	driver->failure = status;
	return status;
}

result_status step_finish(struct step_driver *driver,
			  struct step_row_result *results_out)
{
	if (driver != NULL && driver->failure != OK) {
		return driver->failure;
	}
	struct step_pipeline *const pipeline =
		driver != NULL ? driver->pipeline : NULL;
	if (pipeline == NULL || results_out == NULL ||
	    pipeline->finished == pipeline->submitted) {
		LOG_ERROR(
			"step pipeline: finish refused: no pipeline, results or step in flight");
		return STATUS_INVALID_ARGUMENT;
	}
	const uint64_t sequence = pipeline->finished + 1u;
	const struct pipeline_slot *const slot =
		&pipeline->slots[sequence % pipeline->depth];
	(void)pthread_mutex_lock(&pipeline->lock);
	struct progress seen = progress_begun(pipeline);
	while (slot->done_cards != pipeline->every_card &&
	       pipeline->failure == OK) {
		progress_wait(driver, &seen, true);
	}
	result_status status = pipeline->failure;
	(void)pthread_mutex_unlock(&pipeline->lock);
	if (slot->program == NULL ||
	    step_is_headless(slot->program, slot->rows, slot->row_count)) {
		step_front_results(slot->row_count, results_out);
	} else {
		status = THEN(step_result_take(driver, slot->block, sequence,
					       slot->rows, slot->row_count,
					       results_out));
	}
	if (status == OK) {
		if (!step_drafts(slot->rows, slot->row_count)) {
			driver->last_rounds = (struct step_round_table){ 0 };
			driver->last_round =
				(struct step_round){ .session_slot =
							     STEP_NO_SESSION };
		}
		driver->has_finished = true;
	}
	if (status != OK) {
		LOG_ERROR("step %" PRIu64
			  " failed (%s): the driver answers so from now on",
			  sequence, status_text(status));
	}
	(void)pthread_mutex_lock(&pipeline->lock);
	pipeline->failure = pipeline->failure == OK ? status :
						      pipeline->failure;
	pipeline->finished = sequence;
	moved(pipeline);
	(void)pthread_mutex_unlock(&pipeline->lock);
	driver->failure = status;
	return status;
}

/* Whether the oldest step in flight has ended on every card, or the pipeline failed. */
static bool oldest_ended(const struct step_driver *driver)
{
	struct step_pipeline *const pipeline = driver->pipeline;
	(void)pthread_mutex_lock(&pipeline->lock);
	const bool ended =
		pipeline->failure != OK ||
		pipeline->slots[(pipeline->finished + 1u) % pipeline->depth]
				.done_cards == pipeline->every_card;
	(void)pthread_mutex_unlock(&pipeline->lock);
	return ended;
}

struct step_driver *step_landing_wait(struct step_driver *driver)
{
	const struct timespec interval = { .tv_nsec =
						   ARRIVAL_POLL_NANOSECONDS };
	struct step_pipeline *const pipeline = driver->pipeline;
	const uint64_t oldest = pipeline->finished + 1u;
	/* a step that ends nowhere fails its pipeline: its workers' waits are bounded */
	for (;;) {
		const bool has_ended = oldest_ended(driver);
		if (oldest_ended(driver->lane) &&
		    !(has_ended && pipeline->passed_over == oldest)) {
			pipeline->passed_over = has_ended ? oldest : 0;
			return driver->lane;
		}
		if (has_ended)
			return driver;
		(void)clock_nanosleep(CLOCK_MONOTONIC, 0, &interval, NULL);
	}
}

void step_pipeline_stop(struct step_driver *driver)
{
	struct step_pipeline *const pipeline =
		driver != NULL ? driver->pipeline : NULL;
	if (pipeline == NULL || pipeline->worker_count == 0) {
		return;
	}
	(void)pthread_mutex_lock(&pipeline->lock);
	pipeline->is_ending = true;
	moved(pipeline);
	(void)pthread_mutex_unlock(&pipeline->lock);
	for (uint32_t card = 0; card < pipeline->worker_count; card++) {
		(void)pthread_join(pipeline->workers[card], NULL);
	}
	pipeline->worker_count = 0;
}

void step_pipeline_free(struct step_driver *driver, bool staging_is_read)
{
	struct step_pipeline *const pipeline =
		driver != NULL ? driver->pipeline : NULL;
	if (pipeline == NULL) {
		return;
	}
	/* Step I/O's threads write rows into the staging: every slot's record is drained first, and a read that did not
	 * return keeps the staging allocated (a retire would reclaim it from a CPU writer too). */
	bool engram_drained = true;
	for (uint32_t index = 0; index < STEP_PIPELINE_MOST; index++) {
		engram_drained = engram_step_destroy(
					 pipeline->slots[index].engram_step) &&
				 engram_drained;
		pipeline->slots[index].engram_step = NULL;
	}
	if (!engram_drained) {
		LOG_ERROR(
			"step pipeline: its staging memory stays allocated: an n-gram read may still write into it");
	} else if (staging_is_read && driver->backend->staging_retire != NULL) {
		driver->backend->staging_retire(pipeline->staging);
	} else if (!staging_is_read) {
		driver->backend->staging_free(pipeline->staging);
	}
	if (pipeline->has_condition) {
		(void)pthread_cond_destroy(&pipeline->changed);
	}
	if (pipeline->has_lock) {
		(void)pthread_mutex_destroy(&pipeline->lock);
	}
	free(pipeline->row_ids);
	free(pipeline->owner_bits);
	free(pipeline->sent);
	free(pipeline->rows);
	free(pipeline->visits);
	free(pipeline->syncs);
	free(pipeline);
	driver->pipeline = NULL;
}

/* Test observation only: the release and profile translation units hold neither this function nor a way to a slot. */
#if CHECKING_HOOKS_ENABLED
result_status step_pipeline_slot_record(const struct step_driver *driver,
					uint32_t slot_index,
					struct engram_step **engram_step_out,
					unsigned char **block_out)
{
	const struct step_pipeline *const pipeline =
		driver != NULL ? driver->pipeline : NULL;
	if (pipeline == NULL || slot_index >= pipeline->depth ||
	    engram_step_out == NULL || block_out == NULL) {
		return STATUS_INVALID_ARGUMENT;
	}
	*engram_step_out = pipeline->slots[slot_index].engram_step;
	*block_out = pipeline->slots[slot_index].block;
	return OK;
}
#endif
