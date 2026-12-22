/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * scheduler_requests.c: the front end's calls on the server thread: submit, cancel, events, draft statistics.
 *
 */
#include "front_end_seam.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include "engine/input/image/request_images.h"
#include "engine/runtime/step/step_images.h"
#include "common/hooks.h"
#include "engine/runtime/step/step.h"

#include "scheduler_internal.h"
#include "engine/runtime/speculation/draft_session.h"
#include "serving_cursor.h"
#include "engine/runtime/step/step_rounds.h"

result_status engine_draft_statistics(struct inference_engine *engine,
				      uint32_t session_slot,
				      struct draft_statistics *command_out,
				      struct draft_statistics *total_out)
{
	if (engine == NULL ||
	    session_slot >= engine->description.session_slot_count ||
	    (command_out == NULL && total_out == NULL) ||
	    (command_out != NULL && command_out == total_out)) {
		return STATUS_INVALID_ARGUMENT;
	}
	(void)pthread_mutex_lock(&engine->lock);
	const result_status status = engine->slots[session_slot].phase ==
						     SLOT_COMMANDED ?
					     STATUS_BUSY_VALUE :
					     OK;
	if (status == OK) {
		if (command_out != NULL) {
			*command_out = engine->slots[session_slot].statistics;
		}
		if (total_out != NULL) {
			*total_out = engine->statistics;
		}
	}
	(void)pthread_mutex_unlock(&engine->lock);
	return status;
}

/* A slot whose reserve the pool may take back (engine_session_drop): idle, no read lease, the lock held. */
static bool pool_idle(const struct inference_engine *engine, uint32_t slot)
{
	return engine->slots[slot].phase == SLOT_IDLE &&
	       !engine->slot_read_leased[slot];
}

bool engine_pool_room(const struct inference_engine *engine,
		      uint32_t session_slot, uint32_t token_count,
		      enum engine_room beside)
{
	uint64_t need[BACKEND_MAXIMUM_CARDS] = { 0 },
		 budget[BACKEND_MAXIMUM_CARDS] = { 0 },
		 used[BACKEND_MAXIMUM_CARDS] = { 0 };
	if (!step_pool_need(engine->driver, token_count, need, budget))
		return true;
	for (uint32_t other = 0; beside != ENGINE_ROOM_WAIT &&
				 other < engine->description.session_slot_count;
	     other++) {
		uint64_t theirs[BACKEND_MAXIMUM_CARDS] = { 0 },
			 unused[BACKEND_MAXIMUM_CARDS] = { 0 };
		if (other == session_slot ||
		    engine->pool_reserves[other] == 0 ||
		    (beside == ENGINE_ROOM_RECLAIM &&
		     pool_idle(engine, other)) ||
		    !step_pool_need(engine->driver,
				    engine->pool_reserves[other], theirs,
				    unused))
			continue;
		for (uint32_t card = 0; card < BACKEND_MAXIMUM_CARDS; card++)
			used[card] += theirs[card];
	}
	bool fits = true;
	for (uint32_t card = 0; card < BACKEND_MAXIMUM_CARDS; card++)
		fits = fits && used[card] + need[card] <= budget[card];
	return fits;
}

enum engine_room engine_session_room(struct inference_engine *engine,
				     uint32_t session_slot,
				     uint32_t token_count)
{
	if (engine == NULL ||
	    session_slot >= engine->description.session_slot_count)
		return ENGINE_ROOM_NEVER;
	(void)pthread_mutex_lock(&engine->lock);
	enum engine_room room = ENGINE_ROOM_FITS;
	while (room != ENGINE_ROOM_NEVER &&
	       !engine_pool_room(engine, session_slot, token_count, room))
		room = (enum engine_room)(room + 1);
	if (engine->description.pool_growth_tokens != 0 &&
	    pool_idle(engine, session_slot)) {
		uint32_t *const reserve = &engine->pool_reserves[session_slot];
		/* the running commands that wait for room go before a new one */
		if (engine->pool_is_short && token_count > *reserve &&
		    room < ENGINE_ROOM_WAIT)
			room = ENGINE_ROOM_WAIT;
		/* taken at once: a running command's reserve may move on before the front end submits this one */
		if (room == ENGINE_ROOM_FITS && token_count > *reserve)
			*reserve = token_count;
	}
	(void)pthread_mutex_unlock(&engine->lock);
	return room;
}

bool engine_session_covered(struct inference_engine *engine,
			    uint32_t session_slot, uint32_t token_count)
{
	if (engine == NULL ||
	    session_slot >= engine->description.session_slot_count)
		return false;
	uint64_t need[BACKEND_MAXIMUM_CARDS] = { 0 },
		 held[BACKEND_MAXIMUM_CARDS] = { 0 },
		 budget[BACKEND_MAXIMUM_CARDS] = { 0 };
	(void)pthread_mutex_lock(&engine->lock);
	const uint32_t reserve = engine->pool_reserves[session_slot];
	bool covered =
		!step_pool_need(engine->driver, token_count, need, budget);
	if (!covered && reserve != 0 &&
	    step_pool_need(engine->driver, reserve, held, budget)) {
		covered = true;
		for (uint32_t card = 0; card < BACKEND_MAXIMUM_CARDS; card++)
			covered = covered && need[card] <= held[card];
	}
	(void)pthread_mutex_unlock(&engine->lock);
	return covered;
}

result_status engine_session_drop(struct inference_engine *engine,
				  uint32_t session_slot)
{
	if (engine == NULL ||
	    session_slot >= engine->description.session_slot_count)
		return STATUS_INVALID_ARGUMENT;
	(void)pthread_mutex_lock(&engine->lock);
	const result_status status =
		pool_idle(engine, session_slot) ? OK : STATUS_BUSY_VALUE;
	if (status == OK) {
		struct slot *const slot = &engine->slots[session_slot];
		slot->token_count = 0;
		slot->processed_count = 0;
		slot->decoder_from = 0;
		slot->reach_count = 0;
		slot->checkpoint_count = 0;
		slot->thin_count = 0;
		engine->pool_reserves[session_slot] = 0;
		engine->pool_dropped[session_slot] = true;
		if (engine->pool_is_short)
			(void)pthread_cond_signal(&engine->wake);
	}
	(void)pthread_mutex_unlock(&engine->lock);
	return status;
}

/* An answer's end is the constraint's to allow: neither a forced answer nor one past its end token takes one. */
static bool constraint_is_valid(const struct inference_engine *engine,
				const struct answer_constraint *constraint,
				bool is_forced)
{
	const uint32_t end = engine->description.end_token_id;
	return !is_forced && engine->description.ignore_eos == 0 &&
	       constraint->vocabulary != NULL && constraint->walk != NULL &&
	       constraint->next != NULL &&
	       constraint->vocabulary->end_token_id == end &&
	       (!constraint->is_reasoning ||
		(constraint->reasoning_end_token <
			 engine->description.vocabulary_size &&
		 constraint->reasoning_end_token != end));
}

/* engine_submit's, and engine_submit_forced's with forced (its own refusals checked). */
MUST_CHECK static result_status
command_submitted(struct inference_engine *engine,
		  const struct generation_command_record *command,
		  const struct engine_forced_continuation *forced)
{
	if (engine == NULL || command == NULL ||
	    command->session_slot >= engine->description.session_slot_count ||
	    command->new_token_ids == NULL || command->new_token_count == 0 ||
	    command->reserved_must_be_zero != 0 ||
	    (engine->description.prefill_prefix_stable != 0 &&
	     (command->kept_token_count % SERVING_STABLE_GRANULE != 0 ||
	      command->images != NULL)) ||
	    (command->images != NULL &&
	     !step_images_supported(engine->driver)) ||
	    (command->constraint != NULL &&
	     !constraint_is_valid(engine, command->constraint,
				  forced != NULL)) ||
	    (command->whole_prompt_count != 0 &&
	     (command->kept_token_count != 0 || command->images != NULL ||
	      command->generated_token_limit != 0 ||
	      command->whole_prompt_count >
		      engine->description.context_token_limit ||
	      engine_shared_front(engine, command->whole_prompt_count,
				  command->whole_prompt_count,
				  command->new_token_count) !=
		      command->new_token_count)) ||
	    (command->reasoning_budget != 0 &&
	     command->reasoning_tokenizer == NULL) ||
	    command->sampler_top_k > PROGRAM_MOST_VOCABULARY ||
	    (command->reasoning_budget != 0 &&
	     (command->reasoning_end_token >=
		      engine->description.vocabulary_size ||
	      command->reasoning_end_token == engine->description.end_token_id ||
	      command->reasoning_budget >= command->generated_token_limit)) ||
	    !isfinite(command->sampler_temperature) ||
	    command->sampler_temperature < 0.0f ||
	    !(command->sampler_top_p > 0.0f &&
	      command->sampler_top_p <= 1.0f)) {
		return STATUS_INVALID_ARGUMENT;
	}
	if (command->constraint != NULL && engine->constraint_logits == NULL)
		return STATUS_UNSUPPORTED;
	const uint32_t context = engine->description.context_token_limit;
	(void)pthread_mutex_lock(&engine->lock);
	struct slot *const slot = &engine->slots[command->session_slot];
	const bool restores_checkpoint =
		command->kept_token_count != 0 &&
		slot->checkpoint_count == command->kept_token_count &&
		slot->reach_count >= command->kept_token_count &&
		slot->reach_count - command->kept_token_count >
			engine->model.kept_lag;
	bool duplicate_tag = false;
	for (uint32_t other = 0; other < engine->description.session_slot_count;
	     other++) {
		duplicate_tag = duplicate_tag ||
				(engine->slots[other].phase != SLOT_IDLE &&
				 engine->slots[other].request_tag ==
					 command->request_tag);
	}
	const result_status status =
		engine->failure != OK ? engine->failure :
		engine->is_ending     ? STATUS_BUSY_VALUE :
		slot->phase != SLOT_IDLE ||
				engine->slot_read_leased[command->session_slot] ||
				engine->command_count ==
					engine->description.session_slot_count ?
				    STATUS_BUSY_VALUE :
		duplicate_tag ? STATUS_INVALID_ARGUMENT :
		command->kept_token_count > slot->token_count ||
				command->kept_token_count > context ||
				command->new_token_count >
					context - command->kept_token_count ?
				STATUS_INVALID_ARGUMENT :
		command->kept_token_count > slot->processed_count ||
				(command->kept_token_count &
				 engine_kept_mask(engine)) != 0 ||
				(command->kept_token_count != 0 &&
				 !restores_checkpoint &&
				 slot->reach_count - command->kept_token_count >
					 engine->model.kept_lag) ?
				STATUS_INVALID_ARGUMENT :
		engine->description.session_slot_count > 1 &&
				command->generated_token_limit != 0 &&
				command_end(command) == context ?
				STATUS_INVALID_ARGUMENT :
		!engine_pool_room(
			engine, command->session_slot,
			engine_pool_reserve(engine, command_end(command),
					    command->generated_token_limit),
			ENGINE_ROOM_FITS) ?
				STATUS_BUSY_VALUE :
				OK;
	if (status == OK &&
	    engine->slot_generations[command->session_slot] == UINT64_MAX) {
		(void)pthread_mutex_unlock(&engine->lock);
		return STATUS_UNSUPPORTED;
	}
	if (status == OK) {
		engine->slot_generations[command->session_slot]++;
		const uint32_t before =
			engine->description.pool_growth_tokens != 0 ?
				engine->pool_reserves[command->session_slot] :
				0;
		const uint32_t reserve =
			engine_pool_reserve(engine, command_end(command),
					    command->generated_token_limit);
		/* with a growing reserve no less than what the slot still holds, until that first step */
		engine->pool_reserves[command->session_slot] =
			before > reserve ? before : reserve;
		/* what it keeps and does not read again: a checkpoint's state is whole there */
		const uint32_t begins =
			restores_checkpoint ?
				command->kept_token_count :
				engine_cone_start(engine, slot, command);
		/* its own first step trims it to what it keeps (pool_given_back) */
		engine->pool_dropped[command->session_slot] = false;
		engine->clone_metrics[command->session_slot] =
			(struct session_clone_metrics){ 0 };
		engine->live.slots[command->session_slot] =
			(struct engine_slot_stats){
				.slot = command->session_slot,
				.request_tag = command->request_tag,
				.phase = STATS_QUEUED,
				.prompt_tokens = command_end(command),
				.reused_tokens = begins,
				.prompt_processed = begins,
				.position = begins,
				.context_capacity = context,
				.speculation_mode =
					engine->live.speculation_mode,
				.reused_checkpoint = restores_checkpoint,
				.submitted_ns = engine_now_ns()
			};
		engine->live.slots[command->session_slot].phase_since_ns =
			engine->live.slots[command->session_slot].submitted_ns;
		engine->live.sessions[command->session_slot].operation = 0;
		engine->live.sessions[command->session_slot].idle_since_ns = 0;
		engine->live.prompt_tokens += command_end(command);
		engine->live.cached_tokens += begins;
		engine->commands[(engine->command_first + engine->command_count) %
				 engine->description.session_slot_count] =
			(struct queued_command){ .generation = *command,
						 .restores_checkpoint =
							 restores_checkpoint };
		engine->command_count++;
		*slot = (struct slot){ SLOT_COMMANDED,
				       slot->token_count,
				       false,
				       command->request_tag,
				       slot->processed_count,
				       slot->decoder_from,
				       command->kept_token_count != 0 ?
					       slot->reach_count :
					       0,
				       0,
				       slot->thin_count,
				       slot->statistics };
		if (forced != NULL)
			engine->forced = forced;
		(void)pthread_cond_signal(&engine->wake);
	}
	(void)pthread_mutex_unlock(&engine->lock);
	return status;
}

result_status engine_submit(struct inference_engine *engine,
			    const struct generation_command_record *command)
{
	return command_submitted(engine, command, NULL);
}

result_status
engine_submit_forced(struct inference_engine *engine,
		     const struct generation_command_record *command,
		     const struct engine_forced_continuation *forced)
{
	bool refused =
		engine == NULL || command == NULL || forced == NULL ||
		forced->token_ids == NULL || forced->rows_landed == NULL ||
		engine->description.session_slot_count != 1 ||
		engine->is_batch || command->kept_token_count != 0 ||
		command->sampler_temperature != 0.0f ||
		command->sampler_top_p != 1.0f || command->sampler_top_k != 0 ||
		command->reasoning_budget != 0 || command->images != NULL ||
		forced->token_count == 0 ||
		command->generated_token_limit != forced->token_count ||
		forced->rows == 0 ||
		forced->rows > engine->description.speculative_depth + 1u ||
		forced->token_count > engine->description.context_token_limit ||
		command->new_token_count >
			engine->description.context_token_limit + 1u -
				forced->token_count;
	for (uint32_t index = 0; !refused && index < forced->token_count;
	     index++)
		refused = forced->token_ids[index] >=
			  engine->description.vocabulary_size;
	return refused ? STATUS_INVALID_ARGUMENT :
			 command_submitted(engine, command, forced);
}

result_status engine_cancel(struct inference_engine *engine,
			    uint32_t session_slot)
{
	if (engine == NULL ||
	    session_slot >= engine->description.session_slot_count) {
		return STATUS_INVALID_ARGUMENT;
	}
	(void)pthread_mutex_lock(&engine->lock);
	struct slot *const slot = &engine->slots[session_slot];
	slot->is_cancelled = slot->is_cancelled ||
			     slot->phase == SLOT_COMMANDED;
	if (engine->pool_is_short)
		(void)pthread_cond_signal(&engine->wake);
	(void)pthread_mutex_unlock(&engine->lock);
	return OK;
}

/* Takes the oldest event, if there is one. */
static bool event_taken(struct inference_engine *engine,
			struct generation_event *event_out)
{
	(void)pthread_mutex_lock(&engine->lock);
	const bool is_taken = engine->event_count != 0;
	if (is_taken) {
		const struct queued_event taken =
			engine->events[engine->event_first];
		engine->event_first =
			(engine->event_first + 1) % EVENT_CAPACITY;
		engine->event_count--;
		if (taken.event.event_kind != GENERATION_EVENT_TOKEN) {
			engine->live.sessions[taken.session_slot].idle_since_ns =
				engine_now_ns();
			engine->live.sessions[taken.session_slot].operation = 0;
			struct slot *const slot =
				&engine->slots[taken.session_slot];
			*slot = (struct slot){
				SLOT_IDLE,
				taken.event.session_token_count,
				false,
				0,
				taken.processed_count,
				slot->decoder_from,
				slot->reach_count > taken.processed_count ?
					slot->reach_count :
					taken.processed_count,
				slot->checkpoint_count,
				slot->thin_count,
				slot->statistics
			};
		}
		if (engine->event_count == EVENT_CAPACITY - 1) {
			(void)pthread_cond_signal(
				&engine->wake); /* room again for an event */
		}
		*event_out = taken.event;
	}
	(void)pthread_mutex_unlock(&engine->lock);
	return is_taken;
}

/* A taken event's count off the descriptor (the semaphore eventfd's read takes one): the count never falls below
 * the queue's, so no burst of events between two takes can leave one queued with the descriptor clear. */
result_status engine_next_event(struct inference_engine *engine,
				struct generation_event *event_out,
				bool *event_available_out)
{
	uint64_t one = 0;
	if (engine == NULL || event_out == NULL ||
	    event_available_out == NULL) {
		return STATUS_INVALID_ARGUMENT;
	}
	*event_available_out = event_taken(engine, event_out);
	if (*event_available_out &&
	    read(engine->event_descriptor, &one, sizeof(one)) < 0) {
		LOG_ERROR("engine: the event descriptor could not be read");
		return STATUS_INPUT_OUTPUT_ERROR;
	}
	return OK;
}

result_status engine_event_descriptor(struct inference_engine *engine,
				      int *descriptor_out)
{
	if (engine == NULL || descriptor_out == NULL) {
		return STATUS_INVALID_ARGUMENT;
	}
	*descriptor_out = engine->event_descriptor;
	return OK;
}
