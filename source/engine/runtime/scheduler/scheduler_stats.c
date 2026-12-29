/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Product counters, independent of the optional diagnostic/timing switches. */
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "scheduler_internal.h"
#include "engine/runtime/step/step_driver.h"
#include "engine/runtime/step/step_runs.h"

#define OK STATUS_OK
#define NANOSECONDS_PER_SECOND 1000000000ull

#if CHECKING_HOOKS_ENABLED
uint64_t (*engine_clock_seam)(void);
#endif

uint64_t engine_now_ns(void)
{
	struct timespec now;
#if CHECKING_HOOKS_ENABLED
	if (engine_clock_seam != NULL)
		return engine_clock_seam();
#endif
	return clock_gettime(CLOCK_MONOTONIC, &now) == 0 && now.tv_sec >= 0 ?
		       (uint64_t)now.tv_sec * NANOSECONDS_PER_SECOND +
			       (uint64_t)now.tv_nsec :
		       0;
}

result_status engine_stats_metrics_enable(struct inference_engine *engine,
					  bool enabled)
{
	if (engine == NULL)
		return STATUS_INVALID_ARGUMENT;
	(void)pthread_mutex_lock(&engine->lock);
	const result_status status = enabled && (engine->admissions != 0 ||
						 engine->command_count != 0) ?
					     STATUS_BUSY_VALUE :
					     STATUS_OK;
	if (status == STATUS_OK) {
		engine->metrics_enabled = enabled;
		engine->metrics_steps = engine->live.steps_landed;
		engine->metrics_prefill = engine->live.prefill_tokens;
		engine->metrics_generated = engine->live.generated_tokens;
	}
	(void)pthread_mutex_unlock(&engine->lock);
	return status;
}

/* Under the publication lock after each landed step, including drain/restore/session paths. */
void engine_live_iteration(struct inference_engine *engine)
{
	if (!engine->metrics_enabled ||
	    engine->metrics_steps == engine->worker_live.steps_landed)
		return;
	const uint64_t tokens =
		engine->worker_live.prefill_tokens - engine->metrics_prefill +
		engine->live.generated_tokens - engine->metrics_generated;
	uint32_t bucket = 0;
	static const uint32_t bounds[STATS_ITERATION_BUCKETS] = {
		1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384
	};
	while (bucket < STATS_ITERATION_BUCKETS && tokens > bounds[bucket])
		bucket++;
	engine->live.iteration_tokens[bucket]++;
	engine->live.iteration_token_sum += tokens;
	engine->metrics_steps = engine->worker_live.steps_landed;
	engine->metrics_prefill = engine->worker_live.prefill_tokens;
	engine->metrics_generated = engine->live.generated_tokens;
}

void engine_live_step(struct inference_engine *engine,
		      const struct step_row_record *rows, uint32_t row_count,
		      uint64_t submitted_ns)
{
	struct engine_stats *const worker = &engine->worker_live;
	const uint64_t now = engine_now_ns();
	const uint32_t *run_graphs = NULL;
	const struct execution_program *const program = step_program_for_rows(
		engine->driver, rows, row_count, &run_graphs);
	/* a shared step of two slabs, on the lane too, whose programs the driver may not have */
	const bool slabs = !engine->is_batch &&
			   row_count > LINEAR_MAXIMUM_ROWS &&
			   step_draft_count(rows, row_count) > 1u;
	const uint32_t kind = slabs ? STATS_THIN_KINDS - 1u :
			      program != NULL && program->kind == PROGRAM_FULL ?
				      STATS_FULL_KIND :
			      program != NULL && program->kind == PROGRAM_WIDE ?
				      STATS_WIDE_KIND :
			      row_count != 0 && row_count <= STATS_THIN_KINDS ?
				      row_count - 1u :
				      STATS_WIDE_KIND;
	worker->steps_landed++;
	engine->file_move.is_behind = false;
	worker->steps[kind]++;
	worker->steps[STATS_DRAFT_KIND] += step_drafts(rows, row_count) ? 1u :
									  0u;
	if (!engine->is_batch) {
		const uint32_t drafts = step_draft_count(rows, row_count);
		worker->slab_steps += slabs ? 1u : 0u;
		if (drafts <= SHARED_STEP_MOST_USERS)
			worker->drafting_steps[drafts]++;
	}
	worker->step_samples[worker->step_ring_next] =
		(struct stats_step_sample){
			now, submitted_ns != 0 && now >= submitted_ns ?
				     now - submitted_ns :
				     0
		};
	worker->step_ring_next =
		(worker->step_ring_next + 1u) % STATS_STEP_RING;
	worker->step_ring_count +=
		worker->step_ring_count < STATS_STEP_RING ? 1u : 0u;
	for (uint32_t index = 0; index < row_count; index++) {
		const uint32_t owner = rows[index].session_slot;
		struct command_cursor *const cursor = &engine->cursors[owner];
		const uint32_t prompt_end = cursor->command.kept_token_count +
					    cursor->command.new_token_count;
		worker->prefill_tokens +=
			(uint32_t)rows[index].position < prompt_end ? 1u : 0u;
		if ((uint32_t)rows[index].position < prompt_end) {
			const uint32_t completed =
				(uint32_t)rows[index].position + 1u;
			cursor->live_prompt_processed =
				completed > cursor->live_prompt_processed ?
					completed :
					cursor->live_prompt_processed;
		}
		if ((uint32_t)rows[index].position < prompt_end &&
		    cursor->live_chunk_step != worker->steps_landed) {
			cursor->live_chunks[kind]++;
			cursor->live_chunk_step = worker->steps_landed;
		}
		if ((rows[index].flags & STEP_ROW_DRAFTS) != 0) {
			cursor->live_chunks[STATS_DRAFT_KIND] +=
				(uint32_t)rows[index].position < prompt_end ?
					1u :
					0u;
			cursor->live_device_draft_tails++;
		}
	}
}

void engine_live_publish(struct inference_engine *engine)
{
	struct engine_stats *const live = &engine->live;
	const struct engine_stats *const worker = &engine->worker_live;
	live->flights = engine->steps.count + engine->lane.count;
	if (live->steps_landed != worker->steps_landed) {
		live->steps_landed = worker->steps_landed;
		memcpy(live->drafting_steps, worker->drafting_steps,
		       sizeof(live->drafting_steps));
		live->slab_steps = worker->slab_steps;
		live->pair_left_out = worker->pair_left_out;
		live->cut_rounds = worker->cut_rounds;
		live->void_steps = worker->void_steps;
		live->prefill_tokens = worker->prefill_tokens;
		live->step_ring_count = worker->step_ring_count;
		live->step_ring_next = worker->step_ring_next;
		memcpy(live->steps, worker->steps, sizeof(live->steps));
		memcpy(live->step_samples, worker->step_samples,
		       sizeof(live->step_samples));
		live->batch_program_count = worker->batch_program_count;
		memcpy(live->batch_programs, worker->batch_programs,
		       sizeof(live->batch_programs));
	}
	for (uint32_t owner = 0; owner < engine->description.session_slot_count;
	     owner++) {
		const struct command_cursor *const cursor =
			&engine->cursors[owner];
		struct engine_slot_stats *const slot = &live->slots[owner];
		const struct slot *const state = &engine->slots[owner];
		if (slot->request_tag != cursor->command.request_tag ||
		    cursor->session.operation != 0 || slot->submitted_ns == 0 ||
		    slot->finish_kind != 0) {
			continue;
		}
		slot->position = cursor->position;
		slot->reach = state->reach_count;
		slot->decoder_from = state->decoder_from;
		slot->checkpoint = state->checkpoint_count;
		slot->kept_lag = engine->model.kept_lag;
		slot->reach_lag =
			state->reach_count > cursor->position ?
				state->reach_count - cursor->position :
				0;
		slot->prompt_processed = cursor->live_prompt_processed;
		slot->chosen_depth = cursor->live_chosen_depth;
		slot->draft_source = cursor->draft_source;
		slot->has_confidence = cursor->has_draft_confidence;
		if (slot->speculation.drawing_rounds !=
		    cursor->statistics.drawing_rounds) {
			for (uint32_t position = 0;
			     position < DRAFT_CALIBRATION_POSITIONS;
			     position++) {
				slot->confidence_bins
					[position] = draft_confidence_bin(
					cursor->draft_confidence[position]);
			}
			slot->speculation = cursor->statistics;
		}
		memcpy(slot->chunks, cursor->live_chunks, sizeof(slot->chunks));
		slot->probes = cursor->live_probes;
		slot->device_draft_tails = cursor->live_device_draft_tails;
	}
	if (engine->driver->pipeline == NULL) {
		for (uint32_t card = 0; card < live->card_count; card++) {
			live->cards[card].busy_ns =
				engine->driver->live_busy_ns[card];
			live->cards[card].steps =
				engine->driver->live_steps[card];
			live->cards[card].visits =
				engine->driver->live_visits[card];
		}
	}
}

result_status engine_stats_slot(struct inference_engine *engine,
				uint32_t session_slot,
				struct engine_slot_stats *stats_out)
{
	if (engine == NULL || stats_out == NULL ||
	    session_slot >= engine->description.session_slot_count) {
		return STATUS_INVALID_ARGUMENT;
	}
	(void)pthread_mutex_lock(&engine->lock);
	*stats_out = engine->live.slots[session_slot];
	(void)pthread_mutex_unlock(&engine->lock);
	return OK;
}

result_status engine_stats_tables(struct engine_stats *stats,
				  uint32_t slot_count)
{
	if (stats == NULL || slot_count == 0 ||
	    slot_count > SERVING_SLOTS_MOST) {
		return STATUS_INVALID_ARGUMENT;
	}
	struct engine_slot_stats *const slots =
		calloc(slot_count, sizeof(*slots));
	struct engine_session_stats *const sessions =
		calloc(slot_count, sizeof(*sessions));
	if (slots == NULL || sessions == NULL) {
		free(slots);
		free(sessions);
		return STATUS_OUT_OF_MEMORY;
	}
	stats->slot_room = slot_count;
	stats->slots = slots;
	stats->sessions = sessions;
	return OK;
}

void engine_stats_tables_free(struct engine_stats *stats)
{
	if (stats != NULL) {
		free(stats->slots);
		free(stats->sessions);
		stats->slots = NULL;
		stats->sessions = NULL;
		stats->slot_room = 0;
	}
}

/* input's fields, and count entries of its tables into output's, which keep their place: the caller checked room */
static void stats_copied(struct engine_stats *output,
			 const struct engine_stats *input, uint32_t count)
{
	struct engine_slot_stats *const slots = output->slots;
	struct engine_session_stats *const sessions = output->sessions;
	const uint32_t room = output->slot_room;
	*output = *input;
	output->slot_room = room;
	output->slots = slots;
	output->sessions = sessions;
	if (count != 0) {
		memcpy(slots, input->slots, (size_t)count * sizeof(*slots));
		memcpy(sessions, input->sessions,
		       (size_t)count * sizeof(*sessions));
	}
}

result_status engine_stats_copy(struct engine_stats *output,
				const struct engine_stats *input)
{
	if (output == NULL || input == NULL ||
	    (input->slots_total != 0 &&
	     (output->slots == NULL || output->sessions == NULL ||
	      output->slot_room < input->slots_total || input->slots == NULL ||
	      input->sessions == NULL))) {
		return STATUS_INVALID_ARGUMENT;
	}
	stats_copied(output, input, input->slots_total);
	return OK;
}

result_status engine_stats_counters(struct inference_engine *engine,
				    struct engine_stats *stats_out)
{
	if (engine == NULL || stats_out == NULL || stats_out->slots == NULL ||
	    stats_out->sessions == NULL ||
	    stats_out->slot_room < engine->description.session_slot_count) {
		return STATUS_INVALID_ARGUMENT;
	}
	(void)pthread_mutex_lock(&engine->lock);
	stats_copied(stats_out, &engine->live,
		     engine->description.session_slot_count);
	stats_out->now_ns = engine_now_ns();
	stats_out->slots_total = engine->description.session_slot_count;
	stats_out->queued_commands = engine->command_count;
	stats_out->event_queue_depth = engine->event_count;
	stats_out->speculation = engine->statistics;
	for (uint32_t owner = 0; owner < stats_out->slots_total; owner++) {
		stats_out->slots_busy +=
			engine->slots[owner].phase != SLOT_IDLE ? 1u : 0u;
		if (engine->slots[owner].phase == SLOT_COMMANDED &&
		    stats_out->slots[owner].finish_kind == 0) {
			draft_statistics_add(
				&stats_out->speculation,
				&stats_out->slots[owner].speculation);
			stats_out->probes += stats_out->slots[owner].probes;
			stats_out->device_draft_tails +=
				stats_out->slots[owner].device_draft_tails;
		}
		struct engine_slot_stats *const slot = &stats_out->slots[owner];
		struct engine_session_stats *const session =
			&stats_out->sessions[owner];
		const struct slot *const state = &engine->slots[owner];
		session->active = state->phase != SLOT_IDLE;
		session->context_capacity =
			engine->description.context_token_limit;
		session->position = state->processed_count;
		session->reach = state->reach_count;
		session->phase = session->active ? slot->phase : STATS_IDLE;
		if (session->active && session->operation == 0 &&
		    slot->request_tag == state->request_tag) {
			session->position = slot->position;
		}
		if (!session->active && session->idle_since_ns == 0) {
			session->idle_since_ns = stats_out->started_ns;
		}
		const uint64_t end = slot->finished_ns != 0 ?
					     slot->finished_ns :
					     stats_out->now_ns;
		if (slot->first_token_ns == 0 && slot->started_ns != 0) {
			slot->prefill_ns = end >= slot->started_ns ?
						   end - slot->started_ns :
						   0;
		}
		slot->decode_ns = slot->first_token_ns != 0 &&
						  end >= slot->first_token_ns ?
					  end - slot->first_token_ns :
					  0;
	}
	(void)pthread_mutex_unlock(&engine->lock);
	step_live_cards(engine->driver, stats_out->cards,
			stats_out->card_count);
	for (uint32_t card = 0; card < stats_out->card_count; card++)
		stats_out->cards[card].pool_held_bytes = step_pool_card_bytes(
			engine->driver, card,
			&stats_out->cards[card].pool_budget_bytes);
	return OK;
}

result_status engine_stats_snapshot(struct inference_engine *engine,
				    struct engine_stats *stats_out)
{
	const result_status copied = engine_stats_counters(engine, stats_out);
	if (copied != OK) {
		return copied;
	}
	for (uint32_t card = 0; card < stats_out->card_count; card++) {
		struct engine_card_stats *const output =
			&stats_out->cards[card];
		struct card_description_record description;
		const result_status status =
			engine->driver->backend->card_describe(
				output->backend_index, &description);
		output->free_memory_available = status == OK;
		output->description.memory_free_bytes =
			status == OK ? description.memory_free_bytes : 0;
	}
	return OK;
}

result_status engine_stats_cards(struct inference_engine *engine,
				 const struct engine_card_stats *cards,
				 uint32_t card_count)
{
	if (engine == NULL || card_count > BACKEND_MAXIMUM_CARDS ||
	    (card_count != 0 && cards == NULL)) {
		return STATUS_INVALID_ARGUMENT;
	}
	(void)pthread_mutex_lock(&engine->lock);
	const result_status status =
		engine->command_count != 0 || engine->live.prompt_tokens != 0 ?
			STATUS_BUSY_VALUE :
			OK;
	if (status == OK) {
		engine->live.card_count = card_count;
		if (card_count != 0) {
			memcpy(engine->live.cards, cards,
			       card_count * sizeof(*cards));
		}
	}
	(void)pthread_mutex_unlock(&engine->lock);
	return status;
}
