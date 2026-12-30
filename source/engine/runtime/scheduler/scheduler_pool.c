/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * scheduler_pool.c: the elastic pool's growing reserve (front_end_seam.h's pool_growth_tokens). A command is admitted
 * on its prompt and one growth step, and the stepping thread moves its reserve on, a step at a time, while it decodes:
 * oldest command first, from half a step before its rows reach the reserve's end. Where the pool has no room, idle
 * slots' reserves go first: the front end takes them back (engine_pool_wanted), since it alone can save them. A
 * command whose next step would pass its reserve waits (POOL_HELD), and if not even every idle slot's reserve would
 * do, the youngest command past its first step gives its pages to an older one that waits (POOL_PAUSED: they go to
 * memory the host holds, step_session_page) and takes them back, the oldest first, once the room is there. The rest
 * of a paused session stays in its slot, so it goes on with the same bits.
 *
 * Progress: the pool backs one whole context beside the other slots' first steps, every older command comes before a
 * younger one here and before a new one (engine_session_room), and only a younger one is ever paused: so the oldest
 * always reaches its end, and then the next is the oldest.
 *
 * The stepping thread alone runs this, at the head of its loop. Fault points: pool_page, pool_page_room.
 */
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>

#include "common/hooks.h"
#include "scheduler_internal.h"

/* Rows a command may write past those it has landed and those in flight: an anchor, its proposals and the last draw */
#define ROUND_TOKENS (SERVING_DRAFT_MOST + 2u)
_Static_assert(POOL_GROWTH_LEAST >= ROUND_TOKENS + ROUND_TOKENS,
	       "half a growth step holds a round");

static uint32_t least_of(uint32_t one, uint32_t other)
{
	return one < other ? one : other;
}

uint32_t engine_pool_reserve(const struct inference_engine *engine,
			     uint32_t prompt_tokens, uint32_t limit)
{
	const uint32_t context = engine->description.context_token_limit,
		       growth = engine->description.pool_growth_tokens;
	const uint64_t reach = (uint64_t)prompt_tokens + limit;
	const uint32_t whole = reach < context ? (uint32_t)reach : context;
	/* what no room holds alone is asked for whole, so that it is refused before it starts */
	return growth == 0 || whole - prompt_tokens <= growth ||
			       !engine_pool_room(engine, 0, whole,
						 ENGINE_ROOM_WAIT) ?
		       whole :
		       prompt_tokens + growth;
}

uint32_t engine_command_room(struct inference_engine *engine,
			     uint32_t prompt_tokens, uint32_t limit)
{
	if (engine == NULL ||
	    prompt_tokens > engine->description.context_token_limit)
		return UINT32_MAX;
	(void)pthread_mutex_lock(&engine->lock);
	const uint32_t tokens =
		engine_pool_reserve(engine, prompt_tokens, limit);
	(void)pthread_mutex_unlock(&engine->lock);
	return tokens;
}

bool engine_pool_wanted(struct inference_engine *engine,
			uint32_t *session_slot_out, uint32_t *token_count_out)
{
	if (engine == NULL || session_slot_out == NULL ||
	    token_count_out == NULL)
		return false;
	(void)pthread_mutex_lock(&engine->lock);
	/* asked here, not where the command began to wait: a slot is idle once its last event is taken */
	const bool is_wanted =
		engine->pool_is_short &&
		!engine_pool_room(engine, engine->pool_wanted_slot,
				  engine->pool_wanted_tokens,
				  ENGINE_ROOM_FITS) &&
		engine_pool_room(engine, engine->pool_wanted_slot,
				 engine->pool_wanted_tokens,
				 ENGINE_ROOM_RECLAIM);
	if (is_wanted) {
		*session_slot_out = engine->pool_wanted_slot;
		*token_count_out = engine->pool_wanted_tokens;
	}
	(void)pthread_mutex_unlock(&engine->lock);
	return is_wanted;
}

/* A generation command that has not ended. */
static bool is_running(const struct command_cursor *cursor)
{
	return cursor->session.operation == 0 &&
	       (cursor->is_ready || cursor->pool_state != POOL_RUNS);
}

/* The oldest running command admitted at least or later; NULL: none. */
static struct command_cursor *
running_from(const struct inference_engine *engine, uint64_t least)
{
	struct command_cursor *oldest = NULL;
	for (uint32_t slot = 0; slot < engine->description.session_slot_count;
	     slot++) {
		struct command_cursor *const cursor = engine->cursors + slot;
		if (is_running(cursor) && cursor->admitted >= least &&
		    (oldest == NULL || cursor->admitted < oldest->admitted))
			oldest = cursor;
	}
	return oldest;
}

/* Whether a running command is on its way out (cancelled or failed): its room goes back at its next turn, so no other
 * is paused for it, nor it itself. */
static bool one_ends(const struct inference_engine *engine)
{
	for (uint32_t slot = 0; slot < engine->description.session_slot_count;
	     slot++)
		if (is_running(engine->cursors + slot) &&
		    (engine->cursors[slot].status != OK ||
		     engine->slots[slot].is_cancelled))
			return true;
	return false;
}

/* The youngest command admitted after the one that waits which can give its pages: past its first step, its images
 * read; NULL: none yet. */
static struct command_cursor *
youngest_after(const struct inference_engine *engine,
	       const struct command_cursor *waits)
{
	struct command_cursor *youngest = NULL;
	for (uint32_t slot = 0; slot < engine->description.session_slot_count;
	     slot++) {
		struct command_cursor *const cursor = engine->cursors + slot;
		if (is_running(cursor) && cursor->pool_state != POOL_PAUSED &&
		    cursor->sampler_was_set && !cursor->images_pending &&
		    (cursor->command.images == NULL ||
		     cursor->position >= command_end(&cursor->command)) &&
		    cursor->admitted > waits->admitted &&
		    (youngest == NULL || cursor->admitted > youngest->admitted))
			youngest = cursor;
	}
	return youngest;
}

/* The tokens the command's next step may reach, and whether its reserve is to move on before it. */
static uint32_t next_reach(const struct command_cursor *cursor)
{
	return cursor->position + cursor->in_flight + ROUND_TOKENS;
}

/* What a reserve that moves on is to cover: the next step's reach, and while the prompt is read its end, as at
 * admission (a chunk takes more rows than a round's). */
static uint32_t reserve_reach(const struct command_cursor *cursor)
{
	const uint32_t reach = next_reach(cursor),
		       prompt = command_end(&cursor->command);
	return cursor->position < prompt && prompt > reach ? prompt : reach;
}

static uint32_t command_whole(const struct inference_engine *engine,
			      const struct command_cursor *cursor)
{
	const uint64_t reach = (uint64_t)command_end(&cursor->command) +
			       cursor->command.generated_token_limit;
	return reach < engine->description.context_token_limit ?
		       (uint32_t)reach :
		       engine->description.context_token_limit;
}

static bool runs_short(const struct inference_engine *engine,
		       const struct command_cursor *cursor)
{
	const uint32_t reserve =
		engine->pool_reserves[cursor->command.session_slot];
	return reserve < command_whole(engine, cursor) &&
	       next_reach(cursor) +
			       (engine->description.pool_growth_tokens >> 1u) >
		       reserve;
}

/* The command's pages out to the host's memory or back, with no step in flight and the lock not held. Back in, the slot
 * holds for its prompt's checkpoint first: a later command may cut the session there, and what the runs of granules
 * behind it hold then goes back (step_pool_grow). */
MUST_CHECK static result_status pages_moved(struct inference_engine *engine,
					    struct command_cursor *cursor,
					    uint32_t checkpoint, bool is_out)
{
	const result_status held =
		is_out ? OK :
			 step_pool_grow(engine->driver,
					cursor->command.session_slot,
					checkpoint);
	const bool by_host = step_pool_host_holds(engine->driver);
	struct session_transfer *const transfer =
		held != OK || by_host ?
			NULL :
			engine_transfer_made(cursor->pool_descriptor, is_out,
					     false);
	const struct step_move_request request = {
		.move = engine_transfer_piece,
		.context = transfer,
		.context_free = engine_transfer_freed,
		.limit_ns = engine_file_limit_ns(engine),
		.session_slot = cursor->command.session_slot,
		.token_count = cursor->position,
		.is_load = !is_out
	};
	const uint64_t began = engine_now_ns(),
		       host_before = step_pool_host_bytes(engine->driver);
	uint64_t moved_bytes = 0;
	const result_status status =
		held != OK ? held :
		!by_host && transfer == NULL ?
			     STATUS_OUT_OF_MEMORY :
			     step_session_page(engine->driver, &request,
					       &cursor->pool_paged_tokens,
					       &moved_bytes);
	const uint64_t ended = engine_now_ns();
	(void)pthread_mutex_lock(&engine->lock);
	/* --session_host_copy: the page's bytes go through the host copy */
	engine->live.pool_page_bytes +=
		moved_bytes +
		(step_pool_host_bytes(engine->driver) - host_before);
	engine->live.pool_page_ns += ended >= began ? ended - began : 0;
	(void)pthread_mutex_unlock(&engine->lock);
	if (status == STATUS_DEVICE_ERROR || status == STATUS_TIMED_OUT)
		engine_driver_failed(engine, status);
	return status;
}

void engine_pool_pages_freed(struct command_cursor *cursor)
{
	if (cursor->pool_state == POOL_PAUSED && cursor->pool_descriptor >= 0)
		(void)close(cursor->pool_descriptor);
	cursor->pool_descriptor = -1;
}

/* A session that ends on its way out of the pool or back loses its answer so far: a line in every build, written
 * without the lock, which is held on entry and on return. */
static void end_told(struct inference_engine *engine,
		     const struct command_cursor *cursor, const char *what,
		     result_status reason)
{
	const uint32_t slot = cursor->command.session_slot,
		       position = cursor->position;
	(void)pthread_mutex_unlock(&engine->lock);
	(void)fprintf(stderr,
		      "engine: slot %" PRIu32 "'s %s at %" PRIu32
		      " tokens (%s): it ends\n",
		      slot, what, position, status_text(reason));
	(void)pthread_mutex_lock(&engine->lock);
}

/* A command that waits for the pool and is to end (cancelled, failed, or the engine's end): on its ordinary way out,
 * where a paused one holds nothing any more. The lock is held on entry and on return, and given back in between where
 * a line is told: a cancel or a submit may come in there. */
static void let_go(struct inference_engine *engine,
		   struct command_cursor *cursor)
{
	const result_status reason = cursor->status != OK ? cursor->status :
							    engine->failure;
	if (cursor->pool_state == POOL_PAUSED) {
		if (reason != OK)
			end_told(engine, cursor, "paused session cannot go on",
				 reason);
		engine_pool_pages_freed(cursor);
		engine->pool_dropped[cursor->command.session_slot] = true;
		cursor->position = 0;
		cursor->generated = 0;
	}
	cursor->is_ready = cursor->is_ready || cursor->pool_state != POOL_RUNS;
	cursor->pool_state = POOL_RUNS;
}

/* Oldest first, no step in flight: the youngest command's pages out. Without host memory for them it ends as failed:
 * its room goes back all the same. The lock is held on entry and on return. */
static void taken_out(struct inference_engine *engine,
		      struct command_cursor *cursor)
{
	const uint32_t session_slot = cursor->command.session_slot;
	(void)pthread_mutex_unlock(&engine->lock);
	cursor->pool_descriptor =
		step_pool_host_holds(engine->driver) || FAULT_POINT(pool_page) ?
			-1 :
		FAULT_POINT(pool_page_room) ?
			open("/dev/full", O_RDWR | O_CLOEXEC) :
			memfd_create("anemone_session", MFD_CLOEXEC);
	const result_status status = pages_moved(engine, cursor, 0, true);
	(void)pthread_mutex_lock(&engine->lock);
	if (status != OK) {
		end_told(engine, cursor, "session could not be paused", status);
		if (cursor->pool_descriptor >= 0)
			(void)close(cursor->pool_descriptor);
		/* a page the host does not take is a write that fails: memory all the same, unless a card failed */
		cursor->status = engine->failure != OK ? status :
							 STATUS_OUT_OF_MEMORY;
		let_go(engine, cursor);
		return;
	}
	cursor->pool_state = POOL_PAUSED;
	cursor->is_ready = false;
	engine->pool_reserves[session_slot] = 0;
	engine->live.pool_pauses++;
	LOG_INFORMATION("engine: slot %" PRIu32 "'s session paused at %" PRIu32
			" tokens: an older one needs its room",
			session_slot, cursor->position);
}

/* The command's reserve moved on to token_count, which fits; a paused one's pages back first. The lock is held on
 * entry and on return. */
static void moved_on(struct inference_engine *engine,
		     struct command_cursor *cursor, uint32_t token_count)
{
	const bool was_paused = cursor->pool_state == POOL_PAUSED;
	const uint32_t checkpoint =
		engine->slots[cursor->command.session_slot].checkpoint_count;
	engine->pool_reserves[cursor->command.session_slot] = token_count;
	engine->live.pool_extensions++;
	(void)pthread_mutex_unlock(&engine->lock);
	/* what the slots taken back held goes to the pool before this one grows into it */
	result_status status =
		engine_pool_drops_given_back(engine, STEP_NO_SESSION);
	if (status != OK)
		engine_driver_failed(engine, status);
	if (status == OK && was_paused)
		status = pages_moved(engine, cursor, checkpoint, false);
	(void)pthread_mutex_lock(&engine->lock);
	cursor->status = cursor->status != OK ? cursor->status : status;
	if (status != OK) {
		let_go(engine, cursor);
		return;
	}
	if (was_paused) {
		engine_pool_pages_freed(cursor);
		engine->live.pool_resumes++;
		LOG_INFORMATION("engine: slot %" PRIu32
				"'s session goes on at %" PRIu32 " tokens",
				cursor->command.session_slot, cursor->position);
	}
	cursor->pool_state = POOL_RUNS;
	cursor->is_ready = true;
}

/* A flight of the steps' or of the decode lane's lands, the lock held on entry and on return. */
static void one_landed(struct inference_engine *engine)
{
	(void)pthread_mutex_unlock(&engine->lock);
	engine_next_landed(engine);
	(void)pthread_mutex_lock(&engine->lock);
}

bool engine_pool_advanced(struct inference_engine *engine)
{
	const uint32_t slot_count = engine->description.session_slot_count;
	bool is_due = engine->pool_is_short;
	for (uint32_t slot = 0; slot < slot_count && !is_due; slot++)
		is_due = is_running(engine->cursors + slot) &&
			 engine->cursors[slot].final_kind ==
				 GENERATION_EVENT_TOKEN &&
			 runs_short(engine, engine->cursors + slot);
	if (!is_due)
		return false;
	bool is_short = false;
	uint32_t wanted_slot = 0, wanted_tokens = 0;
	for (struct command_cursor *cursor = running_from(engine, 0);
	     cursor != NULL;
	     cursor = running_from(engine, cursor->admitted + 1u)) {
		const uint32_t slot = cursor->command.session_slot;
		const bool is_paused = cursor->pool_state == POOL_PAUSED;
		if (engine->failure != OK || cursor->status != OK ||
		    engine->slots[slot].is_cancelled || engine->is_ending) {
			let_go(engine, cursor);
			continue;
		}
		/* drew its final token, waits for void steps alone: no more room */
		if (cursor->final_kind != GENERATION_EVENT_TOKEN ||
		    (!is_paused && !runs_short(engine, cursor)))
			continue;
		const uint32_t tokens =
			least_of(reserve_reach(cursor) +
					 engine->description.pool_growth_tokens,
				 command_whole(engine, cursor));
		if (!is_short &&
		    engine_pool_room(engine, slot, tokens, ENGINE_ROOM_FITS)) {
			if (is_paused && engine_has_flights(engine))
				one_landed(engine);
			else
				moved_on(engine, cursor, tokens);
			return true;
		}
		const bool is_first = !is_short;
		const bool reclaims = is_first &&
				      engine_pool_room(engine, slot, tokens,
						       ENGINE_ROOM_RECLAIM);
		is_short = true;
		wanted_slot = is_first ? slot : wanted_slot;
		wanted_tokens = is_first ? tokens : wanted_tokens;
		if (is_paused ||
		    next_reach(cursor) <= engine->pool_reserves[slot])
			continue;
		/* its next step would pass its reserve; a held command lands none, not its void ones either, and a
		 * session file's turn beside it would wait for them (engine_session_moved) */
		if (cursor->in_flight != 0 || cursor->void_steps != 0) {
			one_landed(engine);
			return true;
		}
		cursor->pool_state = POOL_HELD;
		cursor->is_ready = false;
		struct command_cursor *const youngest =
			is_first && !reclaims && !one_ends(engine) ?
				youngest_after(engine, cursor) :
				NULL;
		if (youngest != NULL) {
			if (engine_has_flights(engine))
				one_landed(engine);
			else
				taken_out(engine, youngest);
			return true;
		}
	}
	engine->pool_is_short = is_short;
	engine->pool_wanted_slot = wanted_slot;
	engine->pool_wanted_tokens = wanted_tokens;
	return false;
}
