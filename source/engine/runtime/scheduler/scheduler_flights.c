/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * scheduler_flights.c: the stepping thread and every function a step reaches: commands, drafts and acceptance, the
 * cone and the exact plan, chunks, wide, full and BATCH flights, prompt order, rounds and landing; and engine_create,
 * which starts the stepping thread.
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
#include <time.h>
#include <unistd.h>

#include "engine/input/image/request_images.h"
#include "engine/runtime/step/step_images.h"
#include "common/hooks.h"
#include "engine/runtime/step/step.h"

#include "scheduler_internal.h"
#include "engine/runtime/speculation/draft_session.h"
#include "serving_cursor.h"
#include "engine/runtime/step/step_rounds.h"

/* A forced continuation (engine_submit_forced) ends at its limit alone. */
static bool token_ends_generation(const struct inference_engine *engine,
				  uint32_t token_id)
{
	return engine->description.ignore_eos == 0 && engine->forced == NULL &&
	       token_id == engine->description.end_token_id;
}

#define PROMPT_CHUNK_SNAPSHOT_SALT \
	0x4e3750524f4d5032ull /* prompt program selection and retained turns identify state */
#define NANOSECONDS_PER_MICROSECOND 1000u
#define BINARY_SEARCH_RADIX 2u
#define PERCENT 100u
#define ROUND_MEAN_STEPS \
	4u /* engine->round_ns: a landed round's weight is one in so many */
#define BATCH_COST_WEIGHT \
	8u /* a BATCH program's cost moves an eighth of the way to each step it took */
#define ACCEPTANCE_PRIOR_REACHED \
	16u /* draft_learned_acceptance: the given table weighs as many reached outcomes */
#define ACCEPTANCE_HALVED_REACHED \
	512u /* a cell's outcomes are halved once it holds as many reached drafts */
/* what a full cell's reached and matched counts are divided by */
#define ACCEPTANCE_HALVING 2u
#define IMAGE_LOOK_NANOSECONDS \
	100000l /* between two looks at a queued image while nothing else runs */
/* added before a truncation, it rounds to the nearest */
#define ROUNDING_HALF 0.5
/* a shared step of two slabs: more users for each step in flight than so many, the tokens it is expected to bring at
 * least and at least so many times the usual step's tokens a second (slabs_may_fly, shared_rate) */
#define SLABS_USERS_A_STEP 3u
#define SLABS_LEAST_TOKENS 14.0
#define SLABS_LEAST_GAIN 1.05
/* (n + d / ROUNDING_HALVES) / d: n / d rounded to the nearest */
#define ROUNDING_HALVES 2u
#define SESSION_ACCEPTANCE_PRIOR \
	4.0 /* draft_session_acceptance: expected matches of weight at the ratio 1 */
#define SESSION_ACCEPTANCE_DECAY \
	0.98 /* a session's counts decay by it a reached draft (about 50 remembered) */
#define SESSION_SHIFT_MODE \
	2u /* draft_session_acceptance: the table's log-odds shifted per command */
#define SESSION_SHIFT_PRIOR \
	4.0 /* the shift's prior precision: as many drafts at shift 0 */
#define SESSION_SHIFT_STEPS 4u /* Newton steps a round, from the last shift */
#define SESSION_PROBABILITY_FLOOR \
	0.001 /* a table acceptance's log-odds from this to 1 less it */
#define SESSION_PLATT_MODE \
	3u /* draft_session_acceptance: the table's log-odds scaled and shifted per command */
#define SESSION_PLATT_PRIOR \
	1.0 /* the scale's (less 1) and the shift's prior precisions, at 0 */
#define SESSION_SLOPE_LEAST \
	0.0 /* the least scale: a draft's acceptance never falls as its table's rises */
#define SESSION_HINDSIGHT_MODE \
	4u /* 2, with each round's first unverified draft checked against the target's draw */
#define SESSION_FULL_MODE \
	5u /* every draft verified while the command's drafts (4's checks too) match at the rate */
#define SESSION_FULL_RATE \
	0.82 /* gsl08a a request: code's reached drafts match at 0.84-0.92, prose's at 0.72-0.80 */
#define SESSION_FULL_LEAST \
	16.0 /* the decayed reached drafts a command needs before it may verify every draft */
#define SESSION_POSITION_MODE \
	6u /* conditional acceptance learned separately at each draft position */
#define SESSION_POSITION_PRIOR \
	4.0 /* the current confidence estimate's weight in reached drafts */
#define SESSION_SCOUT_MODE 7u
#define SESSION_SCOUT_WARM_ROUNDS \
	4u /* full blocks before command-local decisions */
#define SESSION_SCOUT_LEAST_REACHED \
	2.0 /* effective conditional observations at each middle position */
#define SESSION_SCOUT_ENTER_RATE \
	0.90 /* fixed5: code middle positions average 0.96, prose about 0.72 */
#define SESSION_SCOUT_LEAVE_RATE \
	0.82 /* hysteresis keeps a single rejection from changing the command's regime */
#define SESSION_SECOND_MODE 8u
#define SESSION_NATURAL_MODE 9u
#define SESSION_RESIDUAL_MODE 10u
#define SESSION_COST_MODE 11u
#define SESSION_NATURAL_LEAST_REACHED \
	3.5 /* four observations after decay, with no full-depth warmup */
#define SESSION_SECOND_POSITION 1u
#define SESSION_SECOND_LEAST_REACHED 1.5 /* two observations after decay */
#define SESSION_SECOND_ENTER_RATE 0.90
#define SESSION_SECOND_LEAVE_RATE 0.80
#define SESSION_MIDDLE_LEAST_REACHED 3.5 /* four observations after decay */
#define SESSION_MIDDLE_VETO_RATE \
	0.25 /* repeated middle failures override the second-position selector */
/* The only signals the stepping thread takes, raised by its own faults: blocked, the kernel would end the process
 * before any handler (a sanitizer's) could report. The program's threads take every signal sent to the process. */
static const int fault_signals[] = { SIGSEGV, SIGBUS,  SIGFPE,
				     SIGILL,  SIGTRAP, SIGSYS };

/* Queues an event, waiting for room; false, and nothing queued, once the engine ends. */
bool engine_event_queued(struct inference_engine *engine, uint32_t session_slot,
			 struct generation_event event,
			 uint32_t processed_count)
{
	(void)pthread_mutex_lock(&engine->lock);
	if (engine->event_count == EVENT_CAPACITY && !engine->is_ending) {
		engine->live.backpressure_stalls++;
	}
	while (engine->event_count == EVENT_CAPACITY && !engine->is_ending) {
		(void)pthread_cond_wait(&engine->wake, &engine->lock);
	}
	const bool is_queued = !engine->is_ending;
	if (is_queued) {
		struct engine_slot_stats *const live =
			&engine->live.slots[session_slot];
		const uint64_t now = engine_now_ns();
		engine_live_publish(engine);
		if (engine->cursors[session_slot].session.operation == 0 &&
		    live->request_tag == event.request_tag) {
			if (event.event_kind == GENERATION_EVENT_TOKEN) {
				if (live->generated_tokens == 0) {
					live->first_token_ns = now;
					live->prefill_ns =
						now >= live->started_ns ?
							now - live->started_ns :
							0;
					live->phase = STATS_DECODE;
					live->phase_since_ns = now;
				}
				live->last_token_ns = now;
				live->generated_tokens++;
				live->token_times[live->token_ring_next] = now;
				live->token_ring_next =
					(live->token_ring_next + 1u) %
					STATS_TOKEN_RING;
				live->token_ring_count +=
					live->token_ring_count <
							STATS_TOKEN_RING ?
						1u :
						0u;
				engine->live.generated_tokens++;
			} else {
				live->finished_ns = now;
				live->phase = STATS_FINISHING;
				live->phase_since_ns = now;
				live->finish_kind = event.event_kind;
				live->last_error = event.status;
				live->prefill_ns =
					live->first_token_ns != 0 ?
						live->prefill_ns :
					now >= live->started_ns ?
						now - live->started_ns :
						0;
				engine->live.failed +=
					event.event_kind ==
							GENERATION_EVENT_FAILED ?
						1u :
						0u;
				engine->live.cancelled +=
					event.event_kind ==
							GENERATION_EVENT_CANCELLED ?
						1u :
						0u;
				engine->live.served +=
					event.event_kind == GENERATION_EVENT_FINISHED_AT_END_TOKEN ||
							event.event_kind ==
								GENERATION_EVENT_FINISHED_AT_LIMIT ?
						1u :
						0u;
				engine->live.probes += live->probes;
				engine->live.device_draft_tails +=
					live->device_draft_tails;
			}
			live->decode_ns =
				live->first_token_ns != 0 &&
						now >= live->first_token_ns ?
					now - live->first_token_ns :
					0;
		}
		const uint64_t one = 1;
		engine->events[(engine->event_first + engine->event_count) %
			       EVENT_CAPACITY] =
			(struct queued_event){ event, session_slot,
					       processed_count };
		engine->event_count++;
		engine->slots[session_slot].phase =
			event.event_kind == GENERATION_EVENT_TOKEN ?
				SLOT_COMMANDED :
				SLOT_FINAL_QUEUED;
		if (write(engine->event_descriptor, &one, sizeof(one)) !=
		    (ssize_t)sizeof(one)) {
			LOG_ERROR(
				"engine: the event descriptor could not be written");
		}
	}
	(void)pthread_mutex_unlock(&engine->lock);
	return is_queued;
}

bool is_cancelled(struct inference_engine *engine, uint32_t session_slot)
{
	(void)pthread_mutex_lock(&engine->lock);
	const bool cancelled = engine->slots[session_slot].is_cancelled ||
			       engine->is_ending;
	(void)pthread_mutex_unlock(&engine->lock);
	return cancelled;
}

/* The last whole granule before the draw, outside images. A padded FULL keeps the
 * cone of this row so a later command can start here even after the ring wraps. */
static uint32_t prompt_boundary(const struct inference_engine *engine,
				const struct command_cursor *cursor)
{
	const uint32_t mask = engine->description.prefill_prefix_stable != 0 ?
				      SERVING_STABLE_GRANULE - 1u :
				      engine_kept_mask(engine);
	return chat_images_cut(cursor->command.images,
			       (command_end(&cursor->command) - 1u) & ~mask,
			       mask + 1u);
}

/* Rows actually run, including proposals a later result rejects, bound what remains in the window rings. */
static void rows_reached(struct inference_engine *engine,
			 const struct step_row_record *rows, uint32_t row_count)
{
	(void)pthread_mutex_lock(&engine->lock);
	for (uint32_t index = 0; index < row_count; index++) {
		struct slot *const slot =
			&engine->slots[rows[index].session_slot];
		const uint32_t reach = (uint32_t)rows[index].position + 1u;
		/* A priced front can extend beyond the ordinary plan with a large
		 * reuse margin. Keep the rewind bound valid even if a writer arrives
		 * before the merge. */
		if (index + 1u == row_count &&
		    engine->description.prefill_join_tail >=
			    PREFILL_JOIN_PADDED) {
			if ((rows[index].flags & STEP_ROW_FRONT) != 0) {
				const uint32_t from =
					reach + engine->cone_rows - 1u;
				if (engine->cursors[rows[index].session_slot]
					    .upper_tail &&
				    from > slot->decoder_from)
					slot->decoder_from = from;
			} else if ((rows[index].flags & STEP_ROW_PADDED) != 0) {
				slot->decoder_from = prompt_boundary(
					engine,
					engine->cursors +
						rows[index].session_slot);
			}
		}
		slot->reach_count =
			reach > slot->reach_count ? reach : slot->reach_count;
	}
	(void)pthread_mutex_unlock(&engine->lock);
}

/* A step's rows, run: rows_reached's, and each slot's thin_count. A step of fewer rows than the least chunk ran them in
 * a thin step's forms (no other program is that small) unless they are front, padded or image rows; any other row ends
 * the slot's thin tokens before it. */
static void rows_run(struct inference_engine *engine,
		     const struct step_row_record *rows, uint32_t row_count)
{
	const bool is_thin = row_count < STEP_WIDE_LEAST_ROWS;
	rows_reached(engine, rows, row_count);
	(void)pthread_mutex_lock(&engine->lock);
	for (uint32_t index = 0; index < row_count; index++) {
		uint32_t *const thin =
			&engine->slots[rows[index].session_slot].thin_count;
		const uint32_t position = (uint32_t)rows[index].position;
		if (is_thin &&
		    (rows[index].flags &
		     (STEP_ROW_FRONT | STEP_ROW_PADDED | STEP_ROW_IMAGE)) == 0)
			*thin += position == *thin ? 1u : 0u;
		else if (position < *thin)
			*thin = position;
	}
	(void)pthread_mutex_unlock(&engine->lock);
}

/* The position behind a command's new tokens: the kept tokens and the new ones. */
uint32_t command_end(const struct generation_command_record *command)
{
	return command->kept_token_count + command->new_token_count;
}

/* The end of the prompt a command's steps are planned for: its own, or that of the prompt whose beginning it is. */
static uint32_t planned_end(const struct generation_command_record *command)
{
	return command->whole_prompt_count != 0 ? command->whole_prompt_count :
						  command_end(command);
}

/* And the end of that prompt's rows without logits. */
static uint32_t
planned_plain_end(const struct generation_command_record *command)
{
	const uint32_t end = planned_end(command);
	return (command->generated_token_limit != 0 ||
		command->whole_prompt_count != 0) &&
			       end != 0 ?
		       end - 1u :
		       end;
}

/* The first completion of a generating prompt, before any token event can release its slot. */
static bool checkpoint_due(const struct inference_engine *engine,
			   const struct command_cursor *cursor,
			   uint32_t processed)
{
	return cursor->generated == 0 &&
	       cursor->command.generated_token_limit != 0 &&
	       command_end(&cursor->command) > engine->model.kept_granule &&
	       processed >= command_end(&cursor->command) &&
	       step_checkpoint_supported(engine->driver);
}

/* The whole window before G must still be in the ring and in the decoder's live region.
 * Apply the same test to a copy riding on the step and to a separate save. */
static bool checkpoint_boundary(const struct inference_engine *engine,
				const struct command_cursor *cursor,
				uint32_t *boundary_out)
{
	const uint32_t boundary = prompt_boundary(engine, cursor);
	*boundary_out = boundary;
	return boundary != 0 &&
	       command_end(&cursor->command) - boundary <=
		       engine->model.kept_lag &&
	       boundary >=
		       engine->slots[cursor->command.session_slot].decoder_from;
}

/* The prompt's checkpoint: copied now, no step in flight, or (has_ridden) already by the step that ended it. */
MUST_CHECK static result_status
prompt_checkpoint(struct inference_engine *engine,
		  const struct command_cursor *cursor, bool has_ridden)
{
	uint32_t boundary;
	if (!checkpoint_boundary(engine, cursor, &boundary))
		return OK;
	const result_status status =
		has_ridden ? OK :
			     step_checkpoint_save(engine->driver,
						  cursor->command.session_slot,
						  boundary);
	(void)pthread_mutex_lock(&engine->lock);
	engine->slots[cursor->command.session_slot].checkpoint_count =
		status == OK ? boundary : 0;
	engine->live.checkpoints_saved += status == OK ? 1u : 0u;
	(void)pthread_mutex_unlock(&engine->lock);
	return status;
}

/* The token at position of a cursor's session: below its kept tokens the session's committed history (a cone run
 * again, cone_planned), then a new one, else the last it drew. */
static uint32_t command_token(const struct inference_engine *engine,
			      const struct command_cursor *cursor,
			      uint32_t position)
{
	const struct generation_command_record *const command =
		&cursor->command;
	return position < command->kept_token_count ?
		       step_history_token(engine->driver, command->session_slot,
					  position) :
	       position < command_end(command) ?
		       command->new_token_ids[position -
					      command->kept_token_count] :
		       cursor->token_id;
}

/* The flags of a cursor's row at position: logits for the last of its prompt, front below its front end. */
static uint32_t command_flags(const struct command_cursor *cursor,
			      uint32_t position)
{
	uint32_t flags =
		position < cursor->front_end ? STEP_ROW_FRONT :
		position + 1 >= command_end(&cursor->command) &&
				cursor->command.generated_token_limit != 0 ?
					       STEP_ROW_LOGITS :
					       0;
	/* the last image that begins at or before position, if any: its rows are image rows */
	const struct chat_images *const images = cursor->command.images;
	uint32_t low = 0, high = images != NULL ? images->count : 0;
	while (low < high) {
		const uint32_t middle =
			low + (high - low) / BINARY_SEARCH_RADIX;
		if (images->images[middle].token_begin <= position)
			low = middle + 1u;
		else
			high = middle;
	}
	const struct chat_image_input *const image =
		low != 0 ? &images->images[low - 1u] : NULL;
	return image != NULL && position - image->token_begin <
					image->plan.token_count ?
		       flags | STEP_ROW_IMAGE :
		       flags;
}

/* The count of tokens read at which a command ends at the context's end: the token drawn at the last position is the
 * last (front_end_seam.h), several sessions stop one read earlier. */
static uint32_t held_limit(const struct inference_engine *engine)
{
	return engine->description.context_token_limit -
	       (engine->description.session_slot_count > 1 ? 1u : 0u);
}

/* scheduler.c's drafter: the owner's lookup drafter (draft_lookup.h) takes its tokens up to the anchor's, those it drew
 * from the driver's history (the rows that committed them), and proposes at most the cursor's depth: 1 at a command's
 * first round, twice the last behind a round all accepted (to the draft positions at most), else the last round's
 * accepted proposals and one (engine_flight_landed). A wrong proposal costs a row, which at a long context
 * scans every key (MAP B 5.3); the depth never changes a token (keyed match). */
static uint32_t lookup_drafted(struct inference_engine *engine,
			       const struct command_cursor *cursor,
			       uint32_t anchor_position, uint32_t most,
			       uint32_t *proposals_out)
{
	const uint32_t session_slot = cursor->command.session_slot;
	const uint32_t end = command_end(&cursor->command);
	struct draft_lookup *const lookup = &engine->lookups[session_slot];
	for (uint32_t position = lookup->count; position <= anchor_position;
	     position++) {
		draft_lookup_append(
			lookup,
			position >= end && position < anchor_position ?
				step_history_token(engine->driver, session_slot,
						   position) :
				command_token(engine, cursor, position));
	}
	struct draft_lookup query = *lookup;
	if (engine->description.hybrid_lookup_min > query.ngram_least) {
		query.ngram_least = engine->description.hybrid_lookup_min;
	}
	const uint32_t depth = engine->draft_positions == 0 ? cursor->depth :
							      most;
	return draft_lookup_propose(&query, depth < most ? depth : most,
				    proposals_out);
}

/* draft_trace: the round's proposals it prints, by place */
#define TRACE_THIRD_PROPOSAL 2
#define TRACE_FOURTH_PROPOSAL 3
#define TRACE_FIFTH_PROPOSAL 4

/* The positions of the block drafted behind the command's rounds: the programs', or for a command that samples
 * draft_sampled_block where that is shorter. */
static uint32_t draft_block_of(const struct inference_engine *engine,
			       const struct command_cursor *cursor)
{
	const uint32_t sampled = engine->description.draft_sampled_block;
	return sampled != 0 && sampled < engine->draft_positions &&
			       cursor->command.sampler_temperature > 0.0f ?
		       sampled :
		       engine->draft_positions;
}

/* The flags of the row a command's draft runs behind: DRAFTS, with the block's positions where they are fewer than the
 * programs'. */
static uint32_t drafts_flags(const struct inference_engine *engine,
			     const struct command_cursor *cursor)
{
	const uint32_t block = draft_block_of(engine, cursor);
	return STEP_ROW_DRAFTS | (block < engine->draft_positions ?
					  block << STEP_ROW_DRAFT_SHIFT :
					  0u);
}

/* A command's block stays fixed; only its verified prefix changes. */
static uint32_t device_drafted(struct inference_engine *engine,
			       const struct command_cursor *cursor,
			       uint32_t anchor_position, uint32_t most,
			       uint32_t *proposals_out)
{
	(void)engine; /* The callback only uses the engine for diagnostic output. */
	const struct step_round *const round = &cursor->draft_round;
#if TIMING_HOOKS_ENABLED
	if (engine->description.draft_trace !=
	    0) /* diagnostics: the round as the host sees it */
		(void)fprintf(stderr,
			      "draft round session %" PRIu32 " anchor %" PRId32
			      " token %" PRId32 " (host %" PRIu32 " %" PRIu32
			      ") proposals %" PRId32 " %" PRId32 " %" PRId32
			      " %" PRId32 " %" PRId32 " count %" PRIu32 "\n",
			      round->session_slot, round->anchor_position,
			      round->anchor_token, anchor_position,
			      cursor->token_id, round->proposals[0],
			      round->proposals[1],
			      round->proposals[TRACE_THIRD_PROPOSAL],
			      round->proposals[TRACE_FOURTH_PROPOSAL],
			      round->proposals[TRACE_FIFTH_PROPOSAL],
			      round->proposal_count);
#endif
	if (round->proposal_count == 0 ||
	    round->anchor_position != (int32_t)anchor_position ||
	    round->anchor_token != (int32_t)cursor->token_id ||
	    round->session_slot != cursor->command.session_slot) {
		return 0;
	}
	uint32_t depth = cursor->device_draft_depth < most ?
				 cursor->device_draft_depth :
				 most;
	depth = depth < round->proposal_count ? depth : round->proposal_count;
	uint32_t count = 0;
	while (count < depth) {
		proposals_out[count] = (uint32_t)round->proposals[count];
		count++;
	}
	return count;
}

/* draft_session_acceptance: the factor of a session's table acceptances, (its matches + SESSION_ACCEPTANCE_PRIOR) /
 * (its expected matches + SESSION_ACCEPTANCE_PRIOR) of its decayed reached drafts; else 1. */
static double session_factor(const struct inference_engine *engine,
			     const struct command_cursor *cursor)
{
	return engine->description.draft_session_acceptance == 0 ?
		       1.0 :
		       (cursor->session_hits + SESSION_ACCEPTANCE_PRIOR) /
			       (cursor->session_expected +
				SESSION_ACCEPTANCE_PRIOR);
}

/* A table acceptance (per thousand) times factor, at most the scale. */
static uint32_t acceptance_scaled(uint32_t acceptance, double factor)
{
	const double scaled = (double)acceptance * factor;
	return scaled >= (double)DRAFT_PROBABILITY_SCALE ?
		       DRAFT_PROBABILITY_SCALE :
		       (uint32_t)(scaled + ROUNDING_HALF);
}

/* The log-odds of a table acceptance (per thousand), its probability held from the floor to 1 less it. */
static double acceptance_log_odds(uint32_t acceptance)
{
	double probability = (double)acceptance / DRAFT_PROBABILITY_SCALE;
	probability = probability < SESSION_PROBABILITY_FLOOR ?
			      SESSION_PROBABILITY_FLOOR :
		      probability > 1.0 - SESSION_PROBABILITY_FLOOR ?
			      1.0 - SESSION_PROBABILITY_FLOOR :
			      probability;
	return log(probability / (1.0 - probability));
}

/* draft_session_acceptance: a table acceptance (per thousand) for this command: 1, times its factor; 2, its log-odds
 * plus the command's shift (the confidence head's bins are not calibrated across content: code drafts of a middle
 * bin match far more often than prose's); 3, its log-odds times the command's scale plus its shift; 5, 1 while the
 * command's reached drafts match at SESSION_FULL_RATE (code's and structured text's: every draft verified, as the fixed
 * policy), else as it is; 6, position-local conditional counts lift underestimated bins; 0, as it is. */
static uint32_t acceptance_session(const struct inference_engine *engine,
				   const struct command_cursor *cursor,
				   uint32_t position, uint32_t acceptance)
{
	const uint32_t mode = engine->description.draft_session_acceptance;
	if (mode == SESSION_RESIDUAL_MODE || mode == SESSION_COST_MODE)
		return draft_session_probability(
			acceptance, cursor->session_position_hits[position],
			cursor->session_position_expected[position],
			cursor->session_position_reached[position]);
	if (mode == SESSION_SCOUT_MODE || mode == SESSION_SECOND_MODE ||
	    mode == SESSION_NATURAL_MODE) {
		const uint64_t rounds =
			cursor->statistics.source[DRAFT_DEVICE].rounds;
		const bool second_mode = mode == SESSION_SECOND_MODE ||
					 mode == SESSION_NATURAL_MODE;
		const double least_reached =
			mode == SESSION_NATURAL_MODE ?
				SESSION_NATURAL_LEAST_REACHED :
				SESSION_SECOND_LEAST_REACHED;
		const bool second_high =
			second_mode &&
			cursor->session_position_reached[SESSION_SECOND_POSITION] >=
				least_reached &&
			cursor->session_position_hits[SESSION_SECOND_POSITION] >=
				SESSION_SECOND_ENTER_RATE *
					cursor->session_position_reached
						[SESSION_SECOND_POSITION];
		const bool probe =
			(mode != SESSION_NATURAL_MODE &&
			 rounds < SESSION_SCOUT_WARM_ROUNDS) ||
			((mode == SESSION_SCOUT_MODE || second_high) &&
			 rounds % engine->draft_policy.probe_rounds == 0);
		return probe || cursor->session_full_depth ?
			       DRAFT_PROBABILITY_SCALE :
			       acceptance;
	}
	if (mode == SESSION_POSITION_MODE) {
		/* Keep a confident draft's estimate, and let command-local evidence lift underestimated bins. The
		 * shared table can otherwise hide a position's high acceptance behind other positions' top bins. */
		const double probability =
			(cursor->session_position_hits[position] *
				 DRAFT_PROBABILITY_SCALE +
			 SESSION_POSITION_PRIOR * (double)acceptance) /
			(cursor->session_position_reached[position] +
			 SESSION_POSITION_PRIOR);
		const uint32_t learned = (uint32_t)lround(probability);
		return learned > acceptance ? learned : acceptance;
	}
	if (mode == SESSION_FULL_MODE)
		return cursor->session_reached >= SESSION_FULL_LEAST &&
				       cursor->session_hits >=
					       SESSION_FULL_RATE *
						       cursor->session_reached ?
			       DRAFT_PROBABILITY_SCALE :
			       acceptance;
	if (mode != SESSION_SHIFT_MODE && mode != SESSION_PLATT_MODE &&
	    mode != SESSION_HINDSIGHT_MODE)
		return acceptance_scaled(acceptance,
					 session_factor(engine, cursor));
	const double slope = mode == SESSION_PLATT_MODE ?
				     1.0 + cursor->session_slope_offset :
				     1.0;
	const double shifted =
		1.0 / (1.0 + exp(-(slope * acceptance_log_odds(acceptance) +
				   cursor->session_shift)));
	return (uint32_t)lround(shifted * DRAFT_PROBABILITY_SCALE);
}

/* draft_session_acceptance 2: the shift d of the command's last reached drafts, the maximum of their likelihood under
 * acceptances sigmoid(log-odds + d) with a Gaussian prior of precision SESSION_SHIFT_PRIOR at 0, by Newton steps
 * from the last shift. */
static void session_shift_update(struct command_cursor *cursor)
{
	const uint32_t count = cursor->session_seen <
					       SERVING_SESSION_SHIFT_DRAFTS ?
				       cursor->session_seen :
				       SERVING_SESSION_SHIFT_DRAFTS;
	double shift = cursor->session_shift;
	for (uint32_t step = 0; step < SESSION_SHIFT_STEPS; step++) {
		double gradient = SESSION_SHIFT_PRIOR * shift,
		       curvature = SESSION_SHIFT_PRIOR;
		for (uint32_t draft = 0; draft < count; draft++) {
			const double log_odds =
				(double)cursor->session_log_odds[draft] + shift;
			const double probability = 1.0 / (1.0 + exp(-log_odds));
			gradient += probability -
				    (double)cursor->session_matched[draft];
			curvature += probability * (1.0 - probability);
		}
		shift -= gradient / curvature;
	}
	cursor->session_shift = shift;
}

/* draft_session_acceptance: one reached draft of the command (position, confidence bin), matched or not, into its
 * decayed counts and its ring of the last ones' table log-odds and outcomes. */
static void session_draft_seen(const struct inference_engine *engine,
			       struct command_cursor *cursor, uint32_t mode,
			       uint32_t position, uint32_t bin, bool matched)
{
	const uint32_t acceptance =
		engine->draft_policy.acceptance[mode][position][bin];
	cursor->session_expected =
		cursor->session_expected * SESSION_ACCEPTANCE_DECAY +
		(double)acceptance / DRAFT_PROBABILITY_SCALE;
	cursor->session_hits = cursor->session_hits * SESSION_ACCEPTANCE_DECAY +
			       (matched ? 1.0 : 0.0);
	cursor->session_reached =
		cursor->session_reached * SESSION_ACCEPTANCE_DECAY + 1.0;
	if (engine->description.draft_session_acceptance ==
		    SESSION_POSITION_MODE ||
	    engine->description.draft_session_acceptance ==
		    SESSION_SCOUT_MODE ||
	    engine->description.draft_session_acceptance ==
		    SESSION_SECOND_MODE ||
	    engine->description.draft_session_acceptance ==
		    SESSION_NATURAL_MODE ||
	    (engine->description.draft_session_acceptance ==
		     SESSION_RESIDUAL_MODE ||
	     engine->description.draft_session_acceptance ==
		     SESSION_COST_MODE)) {
		cursor->session_position_hits[position] =
			cursor->session_position_hits[position] *
				SESSION_ACCEPTANCE_DECAY +
			(matched ? 1.0 : 0.0);
		cursor->session_position_reached[position] =
			cursor->session_position_reached[position] *
				SESSION_ACCEPTANCE_DECAY +
			1.0;
		if ((engine->description.draft_session_acceptance ==
			     SESSION_RESIDUAL_MODE ||
		     engine->description.draft_session_acceptance ==
			     SESSION_COST_MODE))
			cursor->session_position_expected[position] =
				cursor->session_position_expected[position] *
					SESSION_ACCEPTANCE_DECAY +
				(double)acceptance / DRAFT_PROBABILITY_SCALE;
	}
	const uint32_t place =
		cursor->session_seen++ % SERVING_SESSION_SHIFT_DRAFTS;
	cursor->session_log_odds[place] =
		(float)acceptance_log_odds(acceptance);
	cursor->session_matched[place] = matched ? 1u : 0u;
}

/* Selection bias makes a pooled reached-draft rate mostly describe the first two positions. Give each middle
 * position equal weight instead. The first draft is always needed; the final draft has few reached observations.
 * Full probes at the existing probe interval let a request whose content changes supply new middle observations. */
static void session_full_update(const struct inference_engine *engine,
				struct command_cursor *cursor)
{
	const uint32_t block = draft_block_of(engine, cursor),
		       positions = block < DRAFT_CALIBRATION_POSITIONS ?
					   block :
					   DRAFT_CALIBRATION_POSITIONS;
	if (engine->description.draft_session_acceptance ==
		    SESSION_SECOND_MODE ||
	    engine->description.draft_session_acceptance ==
		    SESSION_NATURAL_MODE ||
	    (engine->description.draft_session_acceptance ==
		     SESSION_RESIDUAL_MODE ||
	     engine->description.draft_session_acceptance ==
		     SESSION_COST_MODE)) {
		/* The second proposal discriminates the fixed donor's code/prose (1.00/0.63) without waiting for
		 * three observations at every deeper position. It remains observable in a depth-one round's valid
		 * hindsight, so a low-acceptance request needs no periodic full-depth override to detect a change.
		 * Strong second-position evidence with a deeper veto can still probe, so the veto cannot trap it. */
		const double least_reached =
			engine->description.draft_session_acceptance ==
					SESSION_NATURAL_MODE ?
				SESSION_NATURAL_LEAST_REACHED :
				SESSION_SECOND_LEAST_REACHED;
		const double reached =
			cursor->session_position_reached[SESSION_SECOND_POSITION];
		const double threshold = cursor->session_full_depth ?
						 SESSION_SECOND_LEAVE_RATE :
						 SESSION_SECOND_ENTER_RATE;
		cursor->session_full_depth =
			positions > SESSION_SECOND_POSITION &&
			reached >= least_reached &&
			cursor->session_position_hits[SESSION_SECOND_POSITION] >=
				threshold * reached;
		for (uint32_t position = SESSION_SECOND_POSITION + 1u;
		     position + 1u < positions; position++)
			if (cursor->session_position_reached[position] >=
				    SESSION_MIDDLE_LEAST_REACHED &&
			    cursor->session_position_hits[position] <
				    SESSION_MIDDLE_VETO_RATE *
					    cursor->session_position_reached
						    [position])
				cursor->session_full_depth = false;
		return;
	}
	double rate = 0.0;
	uint32_t observed_positions = 0;
	for (uint32_t position = 1; position + 1u < positions; position++) {
		if (cursor->session_position_reached[position] <
		    SESSION_SCOUT_LEAST_REACHED) {
			cursor->session_full_depth = false;
			return;
		}
		rate += cursor->session_position_hits[position] /
			cursor->session_position_reached[position];
		observed_positions++;
	}
	if (observed_positions != 0) {
		rate /= (double)observed_positions;
		cursor->session_full_depth = rate >=
					     (cursor->session_full_depth ?
						      SESSION_SCOUT_LEAVE_RATE :
						      SESSION_SCOUT_ENTER_RATE);
	}
}

/* draft_session_acceptance 3: the scale a (kept as a - 1) and shift d of the command's last reached drafts, the
 * maximum of their likelihood under acceptances sigmoid(a log-odds + d) with Gaussian priors of precision
 * SESSION_PLATT_PRIOR at a = 1 and d = 0 (Platt's scaling a command at a time), by Newton steps from the last ones;
 * a at least SESSION_SLOPE_LEAST. */
static void session_platt_update(struct command_cursor *cursor)
{
	const uint32_t count = cursor->session_seen <
					       SERVING_SESSION_SHIFT_DRAFTS ?
				       cursor->session_seen :
				       SERVING_SESSION_SHIFT_DRAFTS;
	double offset = cursor->session_slope_offset,
	       shift = cursor->session_shift;
	for (uint32_t step = 0; step < SESSION_SHIFT_STEPS; step++) {
		double gradient_offset = SESSION_PLATT_PRIOR * offset,
		       gradient_shift = SESSION_PLATT_PRIOR * shift;
		double curvature_offset = SESSION_PLATT_PRIOR,
		       curvature_shift = SESSION_PLATT_PRIOR;
		double curvature_both = 0.0;
		for (uint32_t draft = 0; draft < count; draft++) {
			const double log_odds =
				(double)cursor->session_log_odds[draft];
			const double probability =
				1.0 / (1.0 + exp(-((1.0 + offset) * log_odds +
						   shift)));
			const double residual =
				probability -
				(double)cursor->session_matched[draft];
			const double weight = probability * (1.0 - probability);
			gradient_offset += residual * log_odds;
			gradient_shift += residual;
			curvature_offset += weight * log_odds * log_odds;
			curvature_both += weight * log_odds;
			curvature_shift += weight;
		}
		const double determinant = curvature_offset * curvature_shift -
					   curvature_both * curvature_both;
		offset -= (curvature_shift * gradient_offset -
			   curvature_both * gradient_shift) /
			  determinant;
		shift -= (curvature_offset * gradient_shift -
			  curvature_both * gradient_offset) /
			 determinant;
		offset = offset < SESSION_SLOPE_LEAST - 1.0 ?
				 SESSION_SLOPE_LEAST - 1.0 :
				 offset;
	}
	cursor->session_slope_offset = offset;
	cursor->session_shift = shift;
}

/* Exploration/full-depth selection is a C1 choice, not a claim that every conditional probability is one. */
static bool session_full_requested(const struct inference_engine *engine,
				   const struct command_cursor *cursor)
{
	const uint64_t rounds = cursor->statistics.source[DRAFT_DEVICE].rounds;
	const double reached =
		cursor->session_position_reached[SESSION_SECOND_POSITION];
	const bool second_high =
		reached >= SESSION_SECOND_LEAST_REACHED &&
		cursor->session_position_hits[SESSION_SECOND_POSITION] >=
			SESSION_SECOND_ENTER_RATE * reached;
	return rounds < SESSION_SCOUT_WARM_ROUNDS ||
	       cursor->session_full_depth ||
	       (second_high && rounds % engine->draft_policy.probe_rounds == 0);
}

/* Positive configured prices seed unseen single-owner depths. Each cell is a whole successful round;
 * shared flights never supply a request's duration. The tail dimension distinguishes ordinary decode. */
static uint32_t draft_affine_cost(const struct inference_engine *engine,
				  uint32_t depth, uint32_t tails)
{
	const uint64_t cost = (uint64_t)engine->draft_policy.base_us +
			      (uint64_t)tails * engine->draft_policy.tail_us +
			      (uint64_t)depth * engine->draft_policy.row_us;
	return cost > DRAFT_MOST_COST_US ? DRAFT_MOST_COST_US : (uint32_t)cost;
}

static uint32_t session_cost_depth(const struct inference_engine *engine,
				   const struct command_cursor *cursor,
				   const struct draft_policy_record *policy,
				   uint32_t anchor, uint32_t most, bool sampled)
{
	uint32_t prices[DRAFT_DEPTH_COUNTS];
	for (uint32_t depth = 0; depth <= most; depth++) {
		const bool wants_tail =
			depth != 0 || engine->draft_policy.probe_rounds == 1u ||
			draft_probe_due(&engine->draft_policy,
					cursor->rounds_since_device_draft + 1u);
		const uint32_t tails =
			wants_tail &&
					cursor->command.generated_token_limit -
							cursor->generated >
						1u &&
					(uint64_t)anchor + depth + 1u +
							engine->draft_positions <=
						engine->description
							.context_token_limit ?
				1u :
				0u;
		prices[depth] = draft_cost_estimate(
			&cursor->session_costs[tails][depth],
			draft_affine_cost(engine, depth, tails));
	}
	return draft_rate_depth(policy, cursor->draft_confidence, most, sampled,
				prices, NULL);
}

/* A forced continuation's proposals (engine_submit_forced): its next tokens behind an anchor that is a generated
 * token's row, at most its rows less the anchor, the rows left in the step and its tokens left less the anchor's;
 * none behind the prompt's last row. Their count. */
static uint32_t forced_proposals(const struct inference_engine *engine,
				 const struct command_cursor *cursor,
				 uint32_t anchor_position, uint32_t rows_left,
				 uint32_t *proposals_out)
{
	const uint32_t left =
		cursor->command.generated_token_limit - cursor->generated - 1u;
	uint32_t most = engine->forced->rows - 1u;
	most = rows_left < most ? rows_left : most;
	most = left < most ? left : most;
	if (anchor_position < command_end(&cursor->command))
		return 0;
	memcpy(proposals_out, engine->forced->token_ids + cursor->generated,
	       most * sizeof(*proposals_out));
	return most;
}

#if CHECKING_HOOKS_ENABLED
/* scheduler_internal.h's */
bool engine_lone_seam;
#endif

/* Whether one session's command is live (admitted and not finished): the others' slots idle */
#define LONE_SESSION_COUNT_STOP \
	2u /* a second live command: not lone, the count stops */
static bool lone_session(const struct inference_engine *engine)
{
#if CHECKING_HOOKS_ENABLED
	if (engine_lone_seam)
		return true;
#endif
	uint32_t live = 0;
	for (uint32_t slot = 0; slot < engine->description.session_slot_count &&
				live < LONE_SESSION_COUNT_STOP;
	     slot++)
		live += engine->cursors[slot].is_ready ? 1u : 0u;
	return live == 1u;
}

/* The objective a round's depth follows: with draft_round_steps a lone session's rounds are cut by the rate objective
 * also where several sessions draft by the cost objective. */
static const struct draft_policy_record *
round_objective(const struct inference_engine *engine)
{
	return engine->description.draft_lone_rounds == DRAFT_LONE_ROUNDS &&
			       engine->description.draft_round_steps > 1u &&
			       engine->draft_policy.depth_policy ==
				       DRAFT_DEPTH_COST &&
			       engine->depth > 1 && !engine->is_batch &&
			       engine->draft_positions != 0 &&
			       engine->description.draft_session_acceptance <
				       SESSION_RESIDUAL_MODE &&
			       lone_session(engine) ?
		       &engine->lone_policy :
		       &engine->draft_policy;
}

/* The proposals of an owner whose rows in the step so far end with anchor_position: none unless that row draws; else
 * the drafter's, at most the description's draft positions, the rows left in the step and as many as leave the
 * anchor's draw and theirs within the command's limit and the context (a round never runs past its last token), and
 * no further than the first that is no token of the vocabulary. Their count. */
static uint32_t proposals_taken(struct inference_engine *engine,
				struct command_cursor *cursor,
				uint32_t anchor_position, uint32_t rows_left,
				bool step_planned, bool one_owner,
				uint32_t *proposals_out)
{
	if (cursor->command.reasoning_budget != 0 && !cursor->reasoning.closed)
		return 0; /* forced closing must be consumed before any speculative successor */
	if (engine->forced != NULL)
		return forced_proposals(engine, cursor, anchor_position,
					rows_left, proposals_out);
	cursor->device_draft_opportunity = false;
	cursor->live_probe_planned = false;
	cursor->needs_device_draft_tail = false;
	cursor->device_draft_depth = 0;
	memset(cursor->round_rows, 0, sizeof(cursor->round_rows));
	if (cursor->runs_again)
		return 0; /* what follows waits for another token than its first run drew */
	const uint32_t left =
		cursor->command.generated_token_limit -
		cursor->generated; /* a live command's: 1 or more */
	const uint32_t held = held_limit(engine);
	if ((command_flags(cursor, anchor_position) & STEP_ROW_LOGITS) == 0 ||
	    anchor_position + 1u >= held) {
		return 0;
	}
	uint32_t most = engine->description.speculative_depth < rows_left ?
				engine->description.speculative_depth :
				rows_left;
	most = left - 1u < most ? left - 1u : most;
	most = held - anchor_position - 1u < most ?
		       held - anchor_position - 1u :
		       most;
	if (engine->draft_positions != 0 &&
	    draft_block_of(engine, cursor) < most)
		most = draft_block_of(engine, cursor);
	const bool adaptive = engine->draft_policy.depth_policy ==
			      DRAFT_DEPTH_ADAPTIVE;
	if ((engine->draft_positions == 0 || adaptive) && most != 0 &&
	    cursor->cooldown != 0) {
		cursor->cooldown--;
		return 0;
	}
	cursor->draft_source = engine->draft_positions != 0 ? DRAFT_DEVICE :
							      DRAFT_LOOKUP;
	uint32_t proposed = 0;
	if (most != 0) {
		const bool sampled = cursor->command.sampler_temperature > 0.0f;
		const bool probe =
			!cursor->has_draft_confidence ||
			draft_probe_due(&engine->draft_policy,
					cursor->rounds_since_device_draft);
		/* a BATCH step plan of several owners (rows_left its cap) stands for the policy's per-owner depth;
		 * draft_session_acceptance: the policy's table scaled by the session's factor, but for a lone session's
		 * cut rounds under the cost objective, whose table is another */
		struct draft_policy_record session_policy;
		const struct draft_policy_record *const objective =
			round_objective(engine);
		const struct draft_policy_record *policy = objective;
		if (engine->description.draft_session_acceptance != 0 &&
		    !step_planned && objective == &engine->draft_policy) {
			session_policy = engine->draft_policy;
			const uint32_t mode = sampled ? 1u : 0u;
			for (uint32_t position = 0;
			     position < DRAFT_CALIBRATION_POSITIONS; position++)
				for (uint32_t bin = 0;
				     bin < DRAFT_CONFIDENCE_BINS; bin++)
					session_policy.acceptance
						[mode][position]
						[bin] = acceptance_session(
						engine, cursor, position,
						engine->draft_policy.acceptance
							[mode][position][bin]);
			policy = &session_policy;
		}
		/* draft_lone_fixed: one live session drafts at the fixed depth, as a one-session serve does */
		const bool lone_fixed =
			engine->description.draft_lone_fixed != 0 &&
			policy->depth_policy == DRAFT_DEPTH_RATE &&
			lone_session(engine);
		/* levels 10 and 11 choose a one-owner round's depth themselves; a round is cut only while one
		 * session is live (cut rounds of two decoding sessions lost 3 % on PP5, 20 Dec 2026) */
		const uint32_t most_steps =
			engine->depth > 1 && !engine->is_batch &&
					engine->draft_positions != 0 &&
					policy->depth_policy ==
						DRAFT_DEPTH_RATE &&
					engine->description
							.draft_session_acceptance <
						SESSION_RESIDUAL_MODE ?
				(lone_session(engine) ?
					 engine->description.draft_round_steps :
					 1u) :
				1u;
		uint32_t economic_depth =
			engine->draft_positions == 0 ?
				0 :
			step_planned || lone_fixed ?
				most :
				draft_depth(policy, cursor->draft_confidence,
					    most, sampled);
		if (engine->description.draft_session_acceptance ==
			    SESSION_COST_MODE &&
		    one_owner && !step_planned && !lone_fixed &&
		    policy->depth_policy == DRAFT_DEPTH_RATE &&
		    engine->draft_positions != 0 && most != 0)
			economic_depth = session_cost_depth(engine, cursor,
							    policy,
							    anchor_position,
							    most, sampled);
		if (most_steps > 1u && !probe && !lone_fixed)
			economic_depth = draft_round_cut(
				policy, cursor->draft_confidence, most, sampled,
				most_steps, cursor->round_rows);
		if ((engine->description.draft_session_acceptance ==
			     SESSION_RESIDUAL_MODE ||
		     engine->description.draft_session_acceptance ==
			     SESSION_COST_MODE) &&
		    one_owner &&
		    (policy->depth_policy == DRAFT_DEPTH_COST ||
		     policy->depth_policy == DRAFT_DEPTH_RATE) &&
		    (engine->description.draft_session_acceptance ==
				     SESSION_RESIDUAL_MODE ?
			     session_full_requested(engine, cursor) :
			     (cursor->statistics.source[DRAFT_DEVICE].rounds <
				      SESSION_SCOUT_WARM_ROUNDS ||
			      !cursor->session_had_full_round ||
			      cursor->statistics.source[DRAFT_DEVICE].rounds -
					      cursor->session_last_full_round >=
				      engine->draft_policy.probe_rounds - 1u)))
			economic_depth = most;
		if (engine->draft_positions != 0) {
			cursor->device_draft_opportunity = true;
			cursor->device_draft_depth = probe ? 1u :
							     economic_depth;
			if (adaptive &&
			    cursor->depth < cursor->device_draft_depth) {
				cursor->device_draft_depth = cursor->depth;
			}
			cursor->live_probe_planned = probe;
		}
		proposed = engine->draft(engine, cursor, anchor_position, most,
					 proposals_out);
		/* A forced verification need not produce another tail when the retained estimate still says no. The
		 * rate policy's depth of 0 judges this round's proposals alone: the next round's need the tail. */
		cursor->needs_device_draft_tail =
			engine->draft_positions != 0 &&
			(economic_depth != 0 ||
			 objective->depth_policy == DRAFT_DEPTH_RATE ||
			 engine->draft_policy.probe_rounds == 1u ||
			 (proposed == 0 &&
			  (probe ||
			   draft_probe_due(&engine->draft_policy,
					   cursor->rounds_since_device_draft +
						   1u))));
		if (engine->description.hybrid_lookup_min != 0 && !probe) {
			uint32_t lookup_tokens[DRAFT_STAT_POSITIONS];
			const uint32_t available =
				lookup_drafted(engine, cursor, anchor_position,
					       most, lookup_tokens);
			const uint32_t depth = draft_hybrid_depth(
				objective, cursor->draft_confidence, available,
				sampled,
				cursor->device_draft_depth < available ?
					cursor->device_draft_depth :
					available,
				false,
				&cursor->statistics.source[DRAFT_LOOKUP]);
			if (depth != 0) {
				memcpy(proposals_out, lookup_tokens,
				       depth * sizeof(*proposals_out));
				proposed = depth;
				cursor->draft_source = DRAFT_LOOKUP;
				memset(cursor->round_rows, 0,
				       sizeof(cursor->round_rows));
			}
		}
	}
	uint32_t count = 0;
	while (count < proposed && count < most &&
	       proposals_out[count] < engine->description.vocabulary_size) {
		count++;
	}
	return count;
}

/* Pipelines may move a row between forms. BATCH keeps both tails and the original front boundary. */
static bool pipeline_shared_chunks(const struct inference_engine *engine)
{
	return !engine->is_batch &&
	       engine->description.prefill_shared_chunks != 0;
}

/* prefill_margin (the exact plan, chunks_in_flight 1): the rows a prompt's full region gives up to its front, the
 * first whole multiples of EXACT_PLAN_GRANULE of the reference plan's full rows before that region's tail
 * (scheduler.c's exact plan below), as far as cone + prefill_margin rows stay full rows. Each row keeps its form (a
 * chunk of more than 64 rows): the same bits in the cone where engine_exact_chunk_rows' comment says they hold (not
 * on TP4_FITQ), whose rows read no row a front step leaves short of the decoder's layers; the decoder's state then
 * begins later (decoder_from), so a later command that keeps a prefix ending among those rows runs a cone again. The
 * reference front region's own tail stays at its end (front_tail_end). The fast plan (prefill_fast_plan) keeps no
 * tail: its full region is cone + prefill_margin rows. */
static uint32_t exact_front_moved(const struct inference_engine *engine,
				  const struct command_cursor *cursor,
				  uint32_t end)
{
	const uint32_t margin = engine->description.prefill_margin,
		       cone = engine->cone_rows;
	const uint32_t front = cursor->front_end;
	const uint32_t plain_end = planned_plain_end(&cursor->command);
	if (engine->description.chunks_in_flight != 1u || margin == 0 ||
	    margin >= engine_cone_margin(engine) || plain_end <= front ||
	    end <= cone + margin || end - cone - margin <= front)
		return 0;
	if (engine->description.prefill_fast_plan != 0 ||
	    pipeline_shared_chunks(engine))
		return end - cone - margin -
		       front; /* the fast plan and shared chunks: no tail to keep */
	const uint32_t full = plain_end - front;
	const uint32_t tail =
		full < engine->model.exact_tail_from ?
			full :
			EXACT_PLAN_GRANULE + full % EXACT_PLAN_GRANULE;
	const uint32_t most = end - cone - margin - front;
	const uint32_t moved = full - tail < most ? full - tail : most;
	return moved / EXACT_PLAN_GRANULE * EXACT_PLAN_GRANULE;
}

/* prefill_cone_skip: the end whose cone a full step's rows of a prompt of end tokens keep (cone_flags_of), so that a
 * later command keeping at least end - margin - 1 of its tokens runs no cone again (decoder_from): 1 and 3 the plan's
 * margin (prefill_margin's with the exact plan's front rows, else the serving margin's), 2 none (the prompt's last
 * row's cone alone: a later command keeping fewer than end - 1 tokens runs a cone). 0: no rows skip. */
static uint32_t cone_end_of(const struct inference_engine *engine, uint32_t end)
{
	const uint32_t margin = engine->description.prefill_margin;
	const uint32_t kept =
		engine->description.prefill_cone_skip ==
				PROGRAM_CONE_SKIP_TIGHT ?
			0u :
		engine->description.chunks_in_flight == 1u && margin != 0 &&
				margin < engine_cone_margin(engine) ?
			margin :
			engine_cone_margin(engine);
	return engine->description.prefill_cone_skip == 0 ||
			       engine->cone_rows == 0 ||
			       engine->full_rows == 0 || end <= kept ?
		       0u :
		       end - kept;
}

/* Stable chunks start in the same owner phase. FULL and WIDE share the frontend
 * at a fixed physical capacity; moving the boundary changes only decoder work
 * outside the later prompt's required cone. */
static uint32_t stable_front_end(const struct inference_engine *engine,
				 uint32_t start, uint32_t end)
{
	const uint32_t whole =
		engine->cone_rows + engine->description.prefill_margin;
	const uint32_t rows = engine->wide_rows;
	const uint32_t front =
		rows != 0 && end > whole ? (end - whole) / rows * rows : 0;
	return front > start ? front : start;
}

uint32_t engine_cone_start(const struct inference_engine *engine,
			   const struct slot *slot,
			   const struct generation_command_record *command)
{
	const uint32_t cone = engine->cone_rows;
	const uint32_t kept = command->kept_token_count,
		       end = planned_end(command);
	if (kept >= slot->decoder_from || end - kept >= cone)
		return kept;
	const uint32_t fits =
		end > cone ? (end - cone) & ~engine_kept_mask(engine) : 0;
	const uint32_t lag = engine->model.kept_lag;
	const uint32_t oldest =
		slot->reach_count > lag ?
			slot->reach_count - lag :
			0; /* the ring still holds the window of a row there */
	uint32_t start = fits >= oldest ? fits : 0;
	if (engine->description.prefill_prefix_stable != 0) {
		start -= start % SERVING_STABLE_GRANULE;
		if (start < oldest)
			start = 0;
	}
	return start;
}

/* A generation command's first position (engine_cone_start) and front end (model_program.h's front steps), with the
 * lock held: its prompt rows before the last cone rows and the cone margin more are front rows. */
static void cone_planned(struct inference_engine *engine,
			 struct command_cursor *cursor)
{
	const uint32_t cone = engine->cone_rows;
	const uint32_t end = planned_end(&cursor->command);
	struct slot *const slot = &engine->slots[cursor->command.session_slot];
	const uint32_t kept = cursor->command.kept_token_count;
	cursor->upper_tail = false;
	cursor->front_end = kept;
	cursor->front_tail_end = kept;
	if (cursor->session.operation != 0)
		return;
	/* the rows from the command's first position on are its own steps' */
	if (kept < slot->thin_count)
		slot->thin_count = kept;
	if (cone == 0)
		return;
	const bool rewinds = kept < slot->decoder_from;
	const uint32_t start =
		engine_cone_start(engine, slot, &cursor->command);
	const uint32_t whole = cone + engine_cone_margin(engine);
	cursor->position = start;
	if (start < slot->thin_count)
		slot->thin_count = start;
	cursor->live_prompt_processed = start;
	cursor->front_end = end > whole && end - whole > start ? end - whole :
								 start;
	cursor->front_tail_end = cursor->front_end;
	cursor->front_end += exact_front_moved(engine, cursor, end);
	if (engine->description.prefill_fast_plan != 0)
		cursor->front_tail_end =
			cursor->front_end; /* no reference tail inside the front */
	if (pipeline_shared_chunks(engine)) {
		/* whole least chunks: the rows short of one are full rows, no thin step ends the front */
		cursor->front_end -=
			(cursor->front_end - start) % STEP_WIDE_LEAST_ROWS;
		cursor->front_tail_end = cursor->front_end;
	}
	if (engine->description.prefill_prefix_stable != 0) {
		cursor->front_end = stable_front_end(engine, start, end);
		cursor->front_tail_end = cursor->front_end;
	}
	/* A rewind replaces the rows its old boundary spoke for: the slot's state is whole again a cone after the first
	 * full row, and from 0 where that is row 0. An old boundary kept here would have the next turn of a prompt
	 * shorter than the slot's last one run its whole history again. */
	if (cursor->front_end > start || rewinds) {
		slot->decoder_from = cursor->front_end == start && start == 0 ?
					     0 :
					     cursor->front_end + cone - 1u;
	}
	/* prefill_cone_skip: the full steps leave the decoder's state whole from the cone end's last row on */
	const uint32_t cone_end = cone_end_of(engine, end);
	if (engine->description.prefill_cone_skip != 0 &&
	    end > cursor->front_end + 1u && cone_end > slot->decoder_from)
		slot->decoder_from = cone_end - 1u;
}

/* Worker-private reasoning policy. Control insertion changes only opt-in commands; the
 * next ordinary row consumes the real delimiter, so token events and KV history agree. A forced continuation's token
 * replaces the draw (engine_submit_forced). */
static uint32_t controlled_token(struct inference_engine *engine,
				 struct command_cursor *cursor, uint32_t token)
{
	if (engine->forced != NULL)
		token = engine->forced->token_ids[cursor->generated];
	uint32_t controlled = token;
	cursor->status = reasoning_token(&cursor->command,
					 engine->description.end_token_id,
					 token, &cursor->reasoning,
					 &controlled);
	return controlled;
}

/* Whether the elastic pool is attached (step_pool_need answers only then). */
static bool pool_attached(const struct inference_engine *engine)
{
	uint64_t need[BACKEND_MAXIMUM_CARDS] = { 0 },
		 budget[BACKEND_MAXIMUM_CARDS] = { 0 };
	return step_pool_need(engine->driver, 0, need, budget);
}

result_status engine_pool_drops_given_back(struct inference_engine *engine,
					   uint32_t filled_slot)
{
	if (!pool_attached(engine))
		return OK;
	const uint32_t slot_count = engine->description.session_slot_count;
	(void)pthread_mutex_lock(&engine->lock);
	/* also the decode lane's, which engine->driver does not know: a card that hangs would hold this thread */
	result_status status = engine->failure;
	memcpy(engine->pool_trimmed, engine->pool_dropped,
	       slot_count * sizeof(*engine->pool_dropped));
	memset(engine->pool_dropped, 0,
	       slot_count * sizeof(*engine->pool_dropped));
	(void)pthread_mutex_unlock(&engine->lock);
	for (uint32_t dropped_slot = 0;
	     dropped_slot < slot_count && status == OK; dropped_slot++)
		if (engine->pool_trimmed[dropped_slot] &&
		    dropped_slot != filled_slot)
			status =
				step_pool_trim(engine->driver, dropped_slot, 0);
	/* and what the slots of the commands installed but not started hold past the prefixes they keep: one admitted
	 * on a slot that held a longer session gives it back before a later one grows into its room, also while its
	 * images are encoded: their rows lie outside the pool, and its first step comes behind them. A load or a fork
	 * that waits keeps nothing of its slot's, however it ends, and may wait for another file for long. */
	for (uint32_t waiting_slot = 0;
	     waiting_slot < slot_count && status == OK; waiting_slot++) {
		const struct command_cursor *const cursor =
			engine->cursors + waiting_slot;
		const bool is_filled = cursor->session_waits &&
				       cursor->session.operation !=
					       SESSION_SAVE;
		if ((is_filled && waiting_slot != filled_slot) ||
		    (cursor->is_ready && cursor->session.operation == 0 &&
		     !cursor->sampler_was_set && !cursor->restores_checkpoint))
			status = step_pool_trim(
				engine->driver, waiting_slot,
				is_filled ? 0 :
					    cursor->command.kept_token_count);
	}
	return status;
}

/* Before a command's first step (command_advanced, and sampler_ready on the flights path): the elastic pool gives back
 * what the slots engine_session_drop took back held, and what session_slot held past the kept_token_count tokens its
 * command keeps. No step of those slots is in flight then. Without a pool, nothing (OK). */
MUST_CHECK static result_status pool_given_back(struct inference_engine *engine,
						uint32_t session_slot,
						uint32_t kept_token_count)
{
	if (!pool_attached(engine))
		return OK;
	result_status status =
		engine_pool_drops_given_back(engine, STEP_NO_SESSION);
	status = status != OK ? status :
				step_pool_trim(engine->driver, session_slot,
					       kept_token_count);
	if (engine->description.pool_growth_tokens != 0 && status == OK) {
		/* the reserve was the slot's earlier session's until here (command_submitted) */
		const struct generation_command_record *const command =
			&engine->cursors[session_slot].command;
		(void)pthread_mutex_lock(&engine->lock);
		engine->pool_reserves[session_slot] =
			engine_pool_reserve(engine, command_end(command),
					    command->generated_token_limit);
		(void)pthread_mutex_unlock(&engine->lock);
	}
	return status;
}

/* Only one continuation owns the extra workspace. It can yield to ordinary steps of
 * any other slot, but no ordinary step may see this slot's partially written windows. */
static bool front_pending(const struct inference_engine *engine, uint32_t slot)
{
	return engine->front != NULL && engine->front->stage != 0 &&
	       engine->front->rows[0].session_slot == slot;
}

/* The worker stops reading the borrowed prompt BEFORE publishing final. Taking
 * final permits a new command, but never revives a failed shared driver. */
static void command_finished(struct inference_engine *engine,
			     struct command_cursor *cursor, uint32_t kind)
{
	const uint32_t session_slot = cursor->command.session_slot;
	cursor->is_ready = false;
	const bool interrupted = front_pending(engine, session_slot);
	if (interrupted) {
		engine->front->stage = 0;
		cursor->position = 0;
		const result_status cut = step_history_truncate(
			engine->driver, session_slot, 0, false);
		if (cut != OK) {
			engine_driver_failed(engine, cut);
			cursor->status = cut;
			kind = GENERATION_EVENT_FAILED;
		}
	}
	/* A command that ends before its first step (cancelled or failed; its sampler never set, so nothing of its slot
	 * took off) gives back here what its slot holds past the prefix it keeps, the one reserve published below. One
	 * that was refused memory leaves no tokens and gives back all of it: the others may need just that. */
	const bool is_refused = kind == GENERATION_EVENT_FAILED &&
				cursor->status == STATUS_OUT_OF_MEMORY;
	if (pool_attached(engine) && engine_failure(engine) == OK &&
	    (is_refused || !cursor->sampler_was_set)) {
		const uint32_t kept =
			is_refused ? 0u : cursor->command.kept_token_count;
		const result_status given_back =
			cursor->sampler_was_set ?
				step_pool_trim(engine->driver, session_slot,
					       kept) :
				pool_given_back(engine, session_slot, kept);
		if (given_back != OK)
			engine_driver_failed(engine, given_back);
	}
	/* The session holds what the cards ran and the last drawn token, also after a command that failed alone, whose
	 * last row may have drawn a token it could not take; none where it was refused memory or the engine failed. */
	const bool is_lost = is_refused || (kind == GENERATION_EVENT_FAILED &&
					    engine_failure(engine) != OK);
	const uint32_t taken = command_end(&cursor->command) +
			       cursor->generated,
		       drawn = cursor->position +
			       (cursor->generated != 0 ? 1u : 0u);
	const struct generation_event final = { cursor->command.request_tag,
						kind,
						0,
						is_lost	      ? 0u :
						drawn < taken ? drawn :
								taken,
						(uint32_t)cursor->status,
						0.0f };
	(void)pthread_mutex_lock(&engine->lock);
	cursor->pool_state = POOL_RUNS; /* ended: no room held back for it */
	/* written only when set: no store on its line otherwise */
	if (engine->forced != NULL)
		engine->forced = NULL;
	engine_live_publish(engine);
	engine->live.slots[session_slot].finish_kind = kind;
	engine->live.slots[session_slot].finished_ns = engine_now_ns();
	/* the elastic pool keeps what the slot holds for its next command's prefix, and its rejected proposals' rows;
	 * nothing for a slot that holds nothing (one that ended while it was paused). Never more than the command had:
	 * no round runs past its last token, and a front end that was told of room beside that reserve submits next */
	const uint32_t held =
		cursor->position + 1u + engine->description.speculative_depth;
	uint32_t *const reserve = &engine->pool_reserves[session_slot];
	*reserve = is_lost || cursor->position == 0 ? 0u :
		   held < *reserve		    ? held :
						      *reserve;
	engine->slots[session_slot].statistics = cursor->statistics;
	if (interrupted) {
		struct slot *const slot = engine->slots + session_slot;
		slot->reach_count = 0;
		slot->decoder_from = 0;
		slot->thin_count = 0;
		slot->checkpoint_count = 0;
	}
	draft_statistics_add(&engine->statistics, &cursor->statistics);
	if (cursor->command.constraint != NULL) {
		engine->live.constraint_redraws +=
			cursor->command.constraint->redraws;
		engine->live.constraint_reruns +=
			cursor->command.constraint->reruns;
		engine->live.constraint_redraw_ns +=
			cursor->command.constraint->redraw_ns;
	}
	(void)pthread_mutex_unlock(&engine->lock);
	if (cursor->rounds != 0) {
		LOG_INFORMATION("engine: slot %" PRIu32 ": %" PRIu32
				" tokens, %" PRIu32
				" speculative rounds verified %" PRIu32
				" proposals and accepted %" PRIu32,
				session_slot, cursor->generated, cursor->rounds,
				cursor->proposals, cursor->accepted);
	}
	(void)engine_event_queued(engine, session_slot, final,
				  is_lost ? 0 : cursor->position);
}

/* The command's end, once its void steps have landed: until then a row of its slot's next command, perhaps on the
 * cards' other queue, could write where they still do. One that fails ends the engine and what its cards held, so the
 * command has failed too, also where its answer was complete or it was cancelled before. */
static void command_ended(struct inference_engine *engine,
			  struct command_cursor *cursor, uint32_t kind)
{
	if (cursor->void_steps != 0)
		cursor->final_kind = kind;
	else
		command_finished(
			engine, cursor,
			cursor->status == OK ? kind : GENERATION_EVENT_FAILED);
}

/* What a row that draws may leave: a token of the vocabulary and its logit, a number. The sampler gives a row of no
 * number (a fault of a card's memory, a kernel or a weight format) token 0, which would go on as text, be kept in the
 * session and be saved with it. */
static bool drawn_is_sound(const struct inference_engine *engine,
			   const struct step_row_record *row,
			   const struct step_row_result *drawn)
{
	if (drawn->token_id < 0 ||
	    (uint32_t)drawn->token_id >= engine->description.vocabulary_size)
		return false;
	if (isfinite(drawn->logit))
		return true;
	(void)fprintf(stderr,
		      "engine: session %" PRIu32 ", position %" PRId32
		      ": the drawn token's logit is no number (%f)\n",
		      row->session_slot, row->position, (double)drawn->logit);
	return false;
}

/* The elastic pool's card memory for a session up to token_count tokens, before a step takes any row of them: the
 * budget is a count, not memory held, so another process may have taken it and a card refuse it. What the slots taken
 * back still hold is room then (no step of theirs flies); without it the refusal ends that session's command alone.
 * Once the engine failed no card is asked: engine->driver does not know of the decode lane's failure. False when the
 * command ends, refused or with the engine. */
static bool rows_held(struct inference_engine *engine,
		      struct command_cursor *cursor, uint32_t token_count)
{
	const uint32_t session_slot = cursor->command.session_slot;
	result_status status = engine_failure(engine);
	status = status == OK ? step_pool_grow(engine->driver, session_slot,
					       token_count) :
				status;
	if (status == STATUS_OUT_OF_MEMORY) {
		status = engine_pool_drops_given_back(engine, STEP_NO_SESSION);
		status = status == OK ?
				 step_pool_grow(engine->driver, session_slot,
						token_count) :
				 status;
	}
	if (status == OK)
		return true;
	cursor->status = cursor->status != OK ? cursor->status : status;
	if (status != STATUS_OUT_OF_MEMORY)
		engine_driver_failed(engine, status);
	return false;
}

/* An image's refusal is its prompt's; a card that failed or hangs is every session's. */
static void image_refused(struct inference_engine *engine,
			  struct command_cursor *cursor, result_status status)
{
	cursor->status = status;
	if (status == STATUS_DEVICE_ERROR || status == STATUS_TIMED_OUT)
		engine_driver_failed(engine, status);
}

/* A ready command gets one step, then the next ready slot gets its turn. The
 * serialized configuration retains its admitted prompt chunk size. */
static void command_advanced(struct inference_engine *engine,
			     struct command_cursor *cursor)
{
	const struct generation_command_record command = cursor->command;
	const uint32_t session_slot = command.session_slot;
	const uint32_t new_count = command_end(&command);
	const uint32_t limit = command.generated_token_limit;
	uint32_t kind = GENERATION_EVENT_TOKEN;
	bool shared_failure = false;
	if (cursor->status != OK) {
		command_finished(engine, cursor, GENERATION_EVENT_FAILED);
		return;
	}
	if (is_cancelled(engine, session_slot)) {
		command_finished(engine, cursor, GENERATION_EVENT_CANCELLED);
		return;
	}
	if (!cursor->sampler_was_set) {
		const struct step_session settings = step_session_make(
			command.sampler_seed, command.sampler_temperature,
			command.sampler_top_p, command.sampler_top_k);
		cursor->status = pool_given_back(engine, session_slot,
						 command.kept_token_count);
		cursor->status = cursor->status != OK ?
					 cursor->status :
					 step_session_set(engine->driver,
							  session_slot,
							  &settings);
		cursor->sampler_was_set = true;
		shared_failure = cursor->status != OK;
	}
	if (cursor->status == OK) {
		const uint32_t most_rows =
			engine->description.session_slot_count > 1 ?
				1 :
				engine->most_rows;
		const uint32_t left = cursor->position < new_count ?
					      new_count - cursor->position :
					      1;
		const uint32_t fronts =
			cursor->position < cursor->front_tail_end ?
				cursor->front_tail_end - cursor->position :
			cursor->position < cursor->front_end ?
				cursor->front_end - cursor->position :
				0;
		const uint32_t kind_rows = fronts != 0 ? fronts : left;
		const uint32_t taken_rows = left < kind_rows ? left : kind_rows;
		const uint32_t row_count = taken_rows < most_rows ? taken_rows :
								    most_rows;
		if (row_count == 0 || row_count > LINEAR_MAXIMUM_ROWS) {
			cursor->status = STATUS_DEVICE_ERROR;
			(void)pthread_mutex_lock(&engine->lock);
			engine_failure_note(engine, cursor->status);
			(void)pthread_mutex_unlock(&engine->lock);
			command_finished(engine, cursor,
					 GENERATION_EVENT_FAILED);
			return;
		}
		struct step_row_record rows[LINEAR_MAXIMUM_ROWS];
		struct step_row_result results[LINEAR_MAXIMUM_ROWS] = { { 0 } };
		for (uint32_t row = 0; row < row_count; row++) {
			const uint32_t position = cursor->position + row;
			const uint32_t token =
				command_token(engine, cursor, position);
			rows[row] = (struct step_row_record){
				(int32_t)position, (int32_t)token, session_slot,
				command_flags(cursor, position) |
					engine_constraint_flag(engine, cursor,
							       position, true)
			};
			cursor->status =
				token >= engine->description.vocabulary_size ?
					STATUS_INVALID_ARGUMENT :
					cursor->status;
		}
		if (cursor->status == OK &&
		    rows_held(engine, cursor, cursor->position + row_count)) {
			const uint64_t submitted_ns = engine_now_ns();
			cursor->status = step_run_entry(engine->driver, rows,
							row_count, results);
			shared_failure = cursor->status != OK;
			if (cursor->status == OK) {
				engine_live_step(engine, rows, row_count,
						 submitted_ns);
				rows_run(engine, rows, row_count);
				cursor->position += row_count;
			}
		}
		if (cursor->status == OK &&
		    checkpoint_due(engine, cursor, cursor->position)) {
			cursor->status =
				prompt_checkpoint(engine, cursor, false);
			shared_failure = cursor->status != OK;
		}
		struct step_row_result drawn = results[row_count - 1];
		if (cursor->status == OK && cursor->position >= new_count &&
		    limit != 0 &&
		    !drawn_is_sound(engine, &rows[row_count - 1u], &drawn)) {
			cursor->status = STATUS_DEVICE_ERROR;
			shared_failure = true;
		}
		if (cursor->status == OK && cursor->position >= new_count &&
		    limit == 0) {
			kind = GENERATION_EVENT_FINISHED_AT_LIMIT;
		} else if (cursor->status == OK &&
			   cursor->position >= new_count) {
			cursor->token_id = controlled_token(
				engine, cursor, (uint32_t)drawn.token_id);
			if (cursor->status == OK &&
			    !engine_constraint_takes(
				    cursor, engine->description.end_token_id,
				    &cursor->token_id)) {
				cursor->status = engine_constraint_redrawn(
					engine, cursor, false, row_count - 1u,
					rows[row_count - 1u].position, &drawn);
				cursor->token_id = (uint32_t)drawn.token_id;
			}
			if (cursor->status != OK) {
				command_finished(engine, cursor,
						 GENERATION_EVENT_FAILED);
				return;
			}
			cursor->generated++;
			if (!engine_event_queued(
				    engine, session_slot,
				    (struct generation_event){
					    command.request_tag,
					    GENERATION_EVENT_TOKEN,
					    cursor->token_id,
					    cursor->position + 1, OK,
					    cursor->token_id ==
							    (uint32_t)drawn
								    .token_id ?
						    drawn.logit :
						    0.0f },
				    0)) {
				cursor->is_ready = false;
				return;
			}
			kind = token_ends_generation(engine, cursor->token_id) ?
				       GENERATION_EVENT_FINISHED_AT_END_TOKEN :
			       cursor->generated == limit ||
					       cursor->position ==
						       held_limit(engine) ?
				       GENERATION_EVENT_FINISHED_AT_LIMIT :
				       GENERATION_EVENT_TOKEN;
			if (engine->forced != NULL)
				cursor->status = engine->forced->rows_landed(
					engine->forced->context, rows, results,
					row_count, row_count - 1u, 1u);
		}
	}
	if (cursor->status != OK) {
		/* Shared poison includes malformed sampler/results. Even
		 * after every FAILED is taken, unknown card work forbids driver reuse. */
		if (shared_failure) {
			(void)pthread_mutex_lock(&engine->lock);
			engine_failure_note(engine, cursor->status);
			(void)pthread_mutex_unlock(&engine->lock);
		}
		kind = GENERATION_EVENT_FAILED;
	}
	if (kind != GENERATION_EVENT_TOKEN) {
		command_finished(engine, cursor, kind);
	}
}

/* scheduler_internal.h: the engine's first failure, under its lock, written in every build */
void engine_failure_note(struct inference_engine *engine, result_status status)
{
	if (engine->failure != OK || status == OK)
		return;
	engine->failure = status;
	(void)fprintf(
		stderr,
		"engine: failed: %s; the server answers no more requests\n",
		status_text(status));
}

void engine_driver_failed(struct inference_engine *engine, result_status status)
{
	(void)pthread_mutex_lock(&engine->lock);
	engine_failure_note(engine, status);
	(void)pthread_mutex_unlock(&engine->lock);
}

/* Whether the owner's row at position may run: inside the context, with a token of the vocabulary. */
static bool row_is_valid(const struct inference_engine *engine,
			 const struct command_cursor *cursor, uint32_t position)
{
	const uint32_t token = command_token(engine, cursor, position);
	return position < engine->description.context_token_limit &&
	       token < engine->description.vocabulary_size;
}

/* The owner's sampler settings set on its driver slot, once, after the elastic pool gives back what the command's
 * first step frees (pool_given_back); false when either fails (the driver then fails). */
static bool sampler_ready(struct inference_engine *engine,
			  uint32_t session_slot)
{
	struct command_cursor *const cursor = engine->cursors + session_slot;
	if (!cursor->sampler_was_set) {
		const struct step_session settings =
			step_session_make(cursor->command.sampler_seed,
					  cursor->command.sampler_temperature,
					  cursor->command.sampler_top_p,
					  cursor->command.sampler_top_k);
		cursor->status = pool_given_back(
			engine, session_slot, cursor->command.kept_token_count);
		cursor->status = cursor->status != OK ?
					 cursor->status :
					 step_session_set(engine->driver,
							  session_slot,
							  &settings);
		cursor->sampler_was_set = cursor->status == OK;
		if (cursor->status != OK) {
			engine_driver_failed(engine, cursor->status);
		}
	}
	return cursor->sampler_was_set;
}

static uint32_t exact_tail_chunk(const struct inference_engine *engine,
				 enum program_kind kind, uint32_t rows)
{
	/* prefill_tail_rows: a tail program of the kind (full; wide: --prefill_front_tail) takes 64-row chunks of the
	 * tail a step, each in its forms: the largest of tail_rows', the model's long tail's (below tail_rows) and
	 * its tail's whose program the driver has and whose rows are left, else one 64-row chunk */
	const uint32_t tail_rows = engine->description.prefill_tail_rows;
	const uint32_t tail_programs[] = { tail_rows,
					   engine->model.exact_tail_long_rows,
					   engine->model.exact_tail_rows };
	uint32_t tail_chunk = STEP_WIDE_LEAST_ROWS;
	for (uint32_t index = 0;
	     index < sizeof(tail_programs) / sizeof(tail_programs[0]);
	     index++) {
		const uint32_t program = tail_programs[index];
		if (tail_rows != 0 && program <= tail_rows && rows >= program &&
		    step_chunk_rows(engine->driver, kind, program) == program) {
			tail_chunk = program;
			break;
		}
	}
	return step_chunk_rows(engine->driver, kind, tail_chunk);
}

/* chunks_in_flight 1, the exact plan: the reference plan (1,024-row ladder, two chunks in flight: chunk_rows_of below)
 * runs a region's last 256 + rows % 256 rows (all of them below 512) as 64-row chunks and thin steps, whose forms
 * differ from a larger chunk's (--tp_trunk_mma, --exl3_tc_moe take launches of 64 rows and fewer); on TP4_EXL3, where
 * it was measured (rc02ab, 2 Nov 2026), a chunk of more than 64 rows gives each row the same bits at any row count.
 * Not on TP4_FITQ: there a chunk's row count and its split halves move a row's bits (probe50k T=0, 12-13 Dec 2026:
 * 1,024 rows aecdb0ff, 1,024 unsplit f1b864a4, 512 rows 88f98fb5, 512 unsplit e2e3efe9). So the rows before that tail
 * go in the largest programs of whole EXACT_PLAN_GRANULE multiples (the tail stays the same from chunk to chunk), then
 * the tail as the reference runs it: the reference's bits in fewer, larger chunks where that holds. A ladder without
 * such programs falls back to its largest. */
static uint32_t exact_chunk_rows(const struct inference_engine *engine,
				 enum program_kind kind, uint32_t rows,
				 bool has_tail, uint32_t limit)
{
	const uint32_t tail =
		!has_tail ? 0 :
		rows < engine->model.exact_tail_from ?
			    rows :
			    EXACT_PLAN_GRANULE + rows % EXACT_PLAN_GRANULE;
	const uint32_t whole = rows - tail;
	uint32_t chunk = whole == 0 ? exact_tail_chunk(engine, kind, rows) : 0;
	for (uint32_t most = limit != 0 && whole > limit ? limit : whole;
	     most >= EXACT_PLAN_GRANULE && chunk == 0;) {
		const uint32_t program =
			step_chunk_rows(engine->driver, kind, most);
		chunk = program % EXACT_PLAN_GRANULE == 0 ? program : 0;
		most = program != 0 ?
			       program - 1u :
			       0; /* below a program of no whole granules */
	}
	if (chunk == 0 && whole != 0)
		chunk = step_chunk_rows(engine->driver, kind, whole);
	/* prefill_thin_tail: a full (wide) step of fewer rows than the least chunk (the tail's rows short of a 64-row
	 * chunk, a prompt's row of logits not among them) takes the largest such program of them (cli_engine_start.c's
	 * thin-tail programs, their rows in a thin step's forms: no other has fewer than 64 rows); else they go in thin
	 * steps */
	if (chunk > rows && rows < STEP_WIDE_LEAST_ROWS) {
		const uint32_t program =
			step_chunk_rows(engine->driver, kind, rows);
		chunk = program > LINEAR_MAXIMUM_ROWS ? program : 0;
	}
	return chunk <= rows ? chunk : 0;
}

uint32_t engine_exact_chunk_rows(const struct inference_engine *engine,
				 enum program_kind kind, uint32_t rows,
				 bool has_tail)
{
	return exact_chunk_rows(engine, kind, rows, has_tail,
				engine->description.prefill_decode_rows == 0 ?
					engine->description.prefill_chunk_rows :
					engine->prefill_chunk_limit);
}

/* Taper sizes are reserved for one cold prompt. The 256-row rung separates them. */
static uint32_t ordinary_chunk_rows(const struct inference_engine *engine,
				    enum program_kind kind, uint32_t most)
{
	const uint32_t rows = step_chunk_rows(engine->driver, kind, most);
	if (engine->description.prefill_taper != 0 && kind == PROGRAM_FULL &&
	    (rows == PREFILL_TAPER_ROWS || rows == PREFILL_TAPER_LAST))
		return step_chunk_rows(engine->driver, kind, rows - 1u);
	return rows;
}

/* The rows of the chunk an owner's next `rows` rows go in with programs of kind (wide or full): its largest program of
 * at most a chunks_in_flight-th of them (the description's), or its smallest, when that fits them; 0: none. A chunk
 * takes its program's cards in turn, so a prompt in fewer chunks leaves the pipeline's cards idle (agent L). The exact
 * plan's rows: those of a region (has_tail) or of the front rows prefill_margin gave up (none of them in a tail). */
static uint32_t chunk_rows_of(const struct inference_engine *engine,
			      enum program_kind kind, uint32_t rows,
			      bool has_tail)
{
	if (engine->description.prefill_prefix_stable != 0) {
		const uint32_t capacity = kind == PROGRAM_WIDE ?
						  engine->wide_rows :
						  engine->full_rows;
		return rows < capacity ? rows : capacity;
	}
	if (engine->description.chunks_in_flight == 1u &&
	    engine->description.prefill_fast_plan == 0)
		return engine_exact_chunk_rows(engine, kind, rows, has_tail);
	const uint32_t share =
		rows / (engine->description.chunks_in_flight != 0 ?
				engine->description.chunks_in_flight :
				1u);
	const uint32_t smallest =
		step_chunk_rows(engine->driver, kind, STEP_WIDE_LEAST_ROWS);
	const uint32_t chunk = ordinary_chunk_rows(
		engine, kind, share > smallest ? share : smallest);
	return chunk <= rows ? chunk : 0;
}

/* end, or where the prompt's steps end until its images' window moves on (serving_cursor.h images_end) before that. */
static uint32_t images_bound(const struct command_cursor *cursor, uint32_t end)
{
	return cursor->images_end != 0 && cursor->images_end < end ?
		       cursor->images_end :
		       end;
}

/* A chunk of kind that the plan gives chunk rows where only rows may go: the largest program they fill; 0: none. */
static uint32_t chunk_within(const struct inference_engine *engine,
			     enum program_kind kind, uint32_t chunk,
			     uint32_t rows)
{
	return chunk <= rows ? chunk : ordinary_chunk_rows(engine, kind, rows);
}

/* Mode 3. Milliseconds to the first token at 1M (29 Dec 2026).
 * The two endings that can follow WIDE include the draw. A partial
 * first WIDE costs its rounded capacity. The 512 price is interpolated. */
#define UPPER_SHORT_MS 812u
#define UPPER_LONG_MS 991u
#define UPPER_WIDE_MS 555u
#define UPPER_AUX_WIDE_MS 362u
#define UPPER_AUX_SAVING_MS 103u /* without packed upper exchanges */
#define UPPER_AUX_SHORT_MS 600u
#define UPPER_AUX_LONG_MS 680u
#define UPPER_UNITS (PREFILL_UPPER_LONG_ROWS / STEP_FULL_GRANULE_ROWS)
#define UPPER_TABLE (UPPER_UNITS + UPPER_UNITS)
struct front_size {
	uint32_t units, ms;
};
struct front_price {
	uint32_t ms, first;
};

/* Least cost for every remainder. Beyond two large steps a cheapest cut
 * always contains a large step for these prices. Leave those steps last. */
static struct front_price upper_front(const struct step_driver *driver,
				      uint32_t rows)
{
	const uint32_t wide_ms =
		step_padded_full_fits(driver, PROGRAM_THREE_QUARTER_ROWS) ?
			UPPER_AUX_WIDE_MS :
			UPPER_WIDE_MS;
	static const struct front_size prices[] = {
		{ 1u, 100u }, { 2u, 126u }, { 4u, 177u },
		{ 6u, 255u }, { 8u, 284u }, { UPPER_UNITS, UPPER_WIDE_MS }
	};
	struct front_price best[UPPER_TABLE] = { 0 };
	const uint32_t units =
		(rows + STEP_FULL_GRANULE_ROWS - 1u) / STEP_FULL_GRANULE_ROWS;
	const uint32_t whole = units > UPPER_UNITS ? units / UPPER_UNITS - 1u :
						     0u;
	const uint32_t rest = units - whole * UPPER_UNITS;
	if (units == 0)
		return best[0];
	for (size_t i = 0; i < sizeof(prices) / sizeof(prices[0]); i++) {
		const uint32_t size = prices[i].units;
		const uint32_t count = size * STEP_FULL_GRANULE_ROWS;
		if (size > rest ||
		    step_chunk_rows(driver, PROGRAM_WIDE, count) != count)
			continue;
		for (uint32_t j = size; j <= rest; j++) {
			const struct front_price prev = best[j - size];
			if (j != size && prev.first == 0)
				continue;
			const uint32_t ms =
				prev.ms +
				(size == UPPER_UNITS ? wide_ms : prices[i].ms);
			if (best[j].first == 0 || ms < best[j].ms)
				best[j] = (struct front_price){
					ms, prev.first == 0 ? count : prev.first
				};
		}
	}
	struct front_price choice = best[rest];
	if (choice.first != 0) {
		choice.first -= units * STEP_FULL_GRANULE_ROWS - rows;
		choice.ms += whole * wide_ms;
	}
	return choice;
}

/* Against 247 ms for a padded 512, two 128s plus a draw group cost
 * less through 280 tokens. The single 320 wins again at 321..326.
 * Larger direct fits cost 295/457/600/680 ms on the auxiliary split.
 * Above 512 rows the ordinary plan's whole steps and reserved tail
 * together cost more than a fit, including a front in the gap. */
#define UPPER_FIRST_TOKENS 281u
#define UPPER_TAIL_TOKENS 321u
#define UPPER_RESUME_TOKENS 327u
static void upper_planned(const struct inference_engine *engine,
			  struct command_cursor *cursor)
{
	const uint32_t tokens = cursor->command.new_token_count;
	if (tokens < UPPER_FIRST_TOKENS ||
	    (tokens >= UPPER_TAIL_TOKENS && tokens < UPPER_RESUME_TOKENS))
		return;
	const struct step_driver *const driver = engine->driver;
	const uint32_t rows = tokens - 1u;
	uint32_t front = 0;
	if (!step_padded_full_fits(driver, rows)) {
		/* Only the packed ladder has a 512-row ending. Other ladders
		 * retain their original cuts and prices. */
		const bool packed =
			step_padded_full_fits(driver, PROGRAM_EIGHTH_ROWS);
		if (!packed && rows <= PREFILL_UPPER_LONG_ROWS)
			return;
		const bool extra = step_padded_full_fits(
			driver, PROGRAM_THREE_QUARTER_ROWS);
		const uint32_t shorter = extra ? PROGRAM_THREE_QUARTER_ROWS :
						 PREFILL_UPPER_SHORT_ROWS;
		/* A WIDE leaves no decoder outputs. Never put one before a
		 * smaller form inside the checkpoint's cone. */
		if (rows <= shorter ||
		    prompt_boundary(engine, cursor) + 1u <
			    rows - shorter + engine->cone_rows)
			return;
		const struct front_price short_end =
			upper_front(driver, rows - shorter);
		const uint32_t long_rows =
			rows > PREFILL_UPPER_LONG_ROWS ?
				rows - PREFILL_UPPER_LONG_ROWS :
				0u;
		const struct front_price long_end =
			upper_front(driver, long_rows);
		if (short_end.first == 0 && long_end.first == 0)
			return;
		const uint32_t saving =
			!extra ? UPPER_LONG_MS - UPPER_SHORT_MS :
			packed ? UPPER_AUX_LONG_MS - UPPER_AUX_SHORT_MS :
				 UPPER_AUX_SAVING_MS;
		front = long_end.first == 0 ||
					(short_end.first != 0 &&
					 short_end.ms < long_end.ms + saving) ?
				rows - shorter :
				long_rows;
	}
	cursor->upper_tail = true;
	cursor->front_end = front;
	cursor->front_tail_end = front;
}

/* The rows of the owner's next wide chunk: as many of its front rows as chunk_rows_of gives; 0: none. A beginning's end
 * lies inside the front it is planned with: engine_shared_front puts it at a chunk's end, and a cap that moved the
 * chunks meanwhile (prefill_decode_rows) leaves the largest program that ends before it, as its images' window does. */
static uint32_t wide_chunk_of(const struct inference_engine *engine,
			      const struct command_cursor *cursor)
{
	const uint32_t position = cursor->position + cursor->in_flight,
		       end = images_bound(cursor,
					  command_end(&cursor->command));
	if (engine->wide_rows == 0 || position >= cursor->front_end ||
	    position >= end)
		return 0;
	if (cursor->upper_tail)
		return upper_front(engine->driver, cursor->front_end - position)
			.first;
	const bool is_tail_region =
		position <
		cursor->front_tail_end; /* else the rows prefill_margin moved */
	const uint32_t chunk = chunk_rows_of(
		engine, PROGRAM_WIDE,
		(is_tail_region ? cursor->front_tail_end : cursor->front_end) -
			position,
		is_tail_region);
	return chunk_within(engine, PROGRAM_WIDE, chunk, end - position);
}

static bool cold_text(const struct inference_engine *engine,
		      const struct command_cursor *cursor)
{
	return cursor->is_ready && cursor->command.kept_token_count == 0 &&
	       cursor->command.images == NULL &&
	       cursor->command.generated_token_limit != 0 &&
	       cursor->front_end == 0 && lone_session(engine);
}

/* The wide plan has already taken its chunks. Fuse only the last short
 * run, before the first draw. Other owners, later turns and kept prefixes
 * keep the decode limit. */
uint32_t engine_prompt_batch_limit(const struct inference_engine *engine,
				   const struct command_cursor *cursor)
{
	const uint32_t capacity = engine->description.cold_batch_rows;
	if (capacity <= engine->most_rows || !cold_text(engine, cursor))
		return engine->most_rows;
	const uint32_t position = cursor->position + cursor->in_flight;
	const uint32_t end = command_end(&cursor->command);
	return position < end && end - position <= STEP_WIDE_LEAST_ROWS ?
		       capacity :
		       engine->most_rows;
}

/* Only the planned FULL step immediately before the drawing row may use the
 * tighter exchange bounds. As in full_chunk_of, count the rows of a front
 * already submitted to the driver, even before that front lands. */
static bool padded_prompt(const struct inference_engine *engine,
			  const struct command_cursor *cursor, uint32_t rows)
{
	if (engine->description.prefill_join_tail == PREFILL_JOIN_UPPER)
		return cursor->upper_tail &&
		       cursor->position + cursor->in_flight ==
			       cursor->front_end &&
		       cursor->command.new_token_count ==
			       cursor->front_end + rows + 1u;
	return engine->description.prefill_join_tail == PREFILL_JOIN_PADDED &&
	       rows > STEP_WIDE_LEAST_ROWS && rows < engine->wide_rows &&
	       cursor->command.new_token_count == rows + 1u &&
	       engine->prefill_chunk_limit == 0 && cold_text(engine, cursor);
}

/* Neither joined size is a whole granule. Only a padded step can end at the draw on a
 * whole granule. The pipeline drains in shorter steps. */
#define JOIN_REMAINDER (STEP_WIDE_LEAST_ROWS + STEP_WIDE_LEAST_ROWS)
uint32_t engine_cold_chunk_rows(const struct inference_engine *engine,
				const struct command_cursor *cursor,
				uint32_t rows)
{
	const struct generation_command_record *const command =
		&cursor->command;
	if (padded_prompt(engine, cursor, rows))
		return rows;
	if (engine->description.prefill_join_tail == PREFILL_JOIN_UPPER ||
	    rows < PREFILL_TAPER_LAST || !cold_text(engine, cursor))
		return 0;
	uint32_t chunk = 0;
	if (engine->description.prefill_join_tail != 0 &&
	    engine->prefill_chunk_limit == 0 &&
	    command->new_token_count <=
		    engine->wide_rows + PREFILL_JOIN_LAST + JOIN_REMAINDER) {
		/* Below wide_rows plus a granule the ordinary plan cannot yet take a whole wide step. */
		if (rows >= PREFILL_JOIN_ROWS &&
		    rows < engine->wide_rows + EXACT_PLAN_GRANULE)
			chunk = PREFILL_JOIN_ROWS;
		else if (rows >= PREFILL_JOIN_LAST &&
			 rows < PREFILL_JOIN_LAST + JOIN_REMAINDER)
			chunk = PREFILL_JOIN_LAST;
	} else if (engine->description.prefill_taper != 0 &&
		   command->new_token_count >= engine->wide_rows &&
		   command->new_token_count <=
			   engine->wide_rows + engine->wide_rows) {
		chunk = rows >= engine->wide_rows  ? PREFILL_TAPER_ROWS :
			rows >= EXACT_PLAN_GRANULE ? EXACT_PLAN_GRANULE :
						     PREFILL_TAPER_LAST;
	}
	return chunk != 0 && step_chunk_rows(engine->driver, PROGRAM_FULL,
					     chunk) == chunk ?
		       chunk :
		       0;
}

/* The rows of the owner's next full chunk: as many as chunk_rows_of gives of its prompt's rows that are neither front
 * rows nor rows of logits, up to its images' end; 0: none. */
static uint32_t full_chunk_of(const struct inference_engine *engine,
			      const struct command_cursor *cursor)
{
	const uint32_t position = cursor->position + cursor->in_flight,
		       end = command_end(&cursor->command);
	const uint32_t plain_end =
		cursor->command.generated_token_limit != 0 && end != 0 ?
			end - 1u :
			end; /* below the first row of logits */
	const uint32_t ready_end = images_bound(cursor, plain_end);
	if (engine->description.prefill_join_tail != 0 &&
	    position < ready_end) {
		const uint32_t joined = engine_cold_chunk_rows(
			engine, cursor, ready_end - position);
		if (joined != 0)
			return joined;
	}
	return engine->full_rows == 0 || position < cursor->front_end ||
			       position >= ready_end ?
		       0u :
		       chunk_within(engine, PROGRAM_FULL,
				    chunk_rows_of(engine, PROGRAM_FULL,
						  plain_end - position, true),
				    ready_end - position);
}

static uint32_t chunk_turn_after(struct inference_engine *engine,
				 uint32_t owner, uint32_t taken);

void engine_cone_layers_fill(const struct engine_model_numbers *model,
			     uint8_t *layers_out)
{
	for (uint32_t behind = 0; behind < model->cone_rows; behind++)
		layers_out[behind] =
			(uint8_t)(model->cone_layer_count -
				  (behind + model->cone_window_behind - 1u) /
					  model->cone_window_behind);
}

/* prefill_cone_skip: the flags of a full step's prompt row at position for the cone of a prompt ending at end
 * (cone_end_of; its last row, end - 1, draws): the cone's count of decoder layers whose output of the row is read
 * (cone_layers_of_behind: a cone layer reads the window of its cone_window_behind rows before, so the last row needs
 * every cone layer, a row 1 to cone_window_behind before it one fewer, and so on); a row at end - 1 or later all of
 * them. trunks: CONE_TRUNKS too. */
static uint32_t cone_flags_of(const struct inference_engine *engine,
			      uint32_t position, uint32_t end, bool trunks)
{
	const uint32_t behind = position + 1u < end ? end - 1u - position : 0u;
	const uint32_t layers = behind < engine->model.cone_rows ?
					engine->cone_layers_of_behind[behind] :
					0u;
	const uint32_t trunk_flag = trunks ? STEP_ROW_CONE_TRUNKS : 0u;
	return STEP_ROW_CONE | trunk_flag | layers << STEP_ROW_CONE_SHIFT;
}

/* The next count rows of the prompt at session_slot from position on, into rows as those of a chunk of kind: its
 * front's or its full region's (command_flags), in a full chunk with their cone (cone_flags_of): a front row's holds no
 * decoder layer. */
static void chunk_rows_fill(const struct inference_engine *engine,
			    enum program_kind kind, uint32_t session_slot,
			    uint32_t position, uint32_t count,
			    struct step_row_record *rows)
{
	const struct command_cursor *const cursor =
		engine->cursors + session_slot;
	const bool fitted = kind == PROGRAM_FULL &&
			    padded_prompt(engine, cursor, count);
	const uint32_t prompt_cone_end =
		fitted ? prompt_boundary(engine, cursor) + 1u :
		kind == PROGRAM_WIDE ?
			 0u :
			 cone_end_of(engine, command_end(&cursor->command));
	const uint32_t cone_end = prompt_cone_end != 0 &&
						  position < cursor->front_end ?
					  UINT32_MAX :
					  prompt_cone_end;
	const bool trunks = engine->description.prefill_cone_skip !=
			    PREFILL_CONE_UNTRIMMED;
	const uint32_t padded =
		engine->description.prefill_prefix_stable != 0 || fitted ||
				(kind == PROGRAM_WIDE && cursor->upper_tail &&
				 count % STEP_FULL_GRANULE_ROWS != 0) ?
			STEP_ROW_PADDED :
			0u;
	for (uint32_t row = 0; row < count; row++) {
		const uint32_t own = position + row;
		rows[row] = (struct step_row_record){
			(int32_t)own,
			(int32_t)command_token(engine, cursor, own),
			session_slot,
			command_flags(cursor, own) | padded |
				(cone_end != 0 ?
					 cone_flags_of(engine, own, cone_end,
						       trunks) :
					 0u)
		};
	}
}

/* A wide step (model_program.h) for the owner at first_slot, the one whose turn it is: its next rows, as many as
 * wide_chunk_of gives, when it is ready and they are all front rows of its prompt, into flight. false, and nothing
 * changed but the owner's sampler settings, when it has no such rows. */
static bool wide_flight_taken(struct inference_engine *engine,
			      uint32_t first_slot, struct flight *flight)
{
	struct command_cursor *const cursor = engine->cursors + first_slot;
	const uint32_t position = cursor->position + cursor->in_flight;
	const uint32_t wide = wide_chunk_of(engine, cursor);
	bool is_wide = wide != 0 && cursor->is_ready &&
		       !cursor->images_pending && !cursor->awaits_token &&
		       cursor->status == OK &&
		       !is_cancelled(engine, first_slot);
	for (uint32_t row = 0; row < wide && is_wide; row++) {
		is_wide = row_is_valid(engine, cursor, position + row);
	}
	if (!is_wide || !sampler_ready(engine, first_slot)) {
		return false;
	}
	flight->owner_count = 1;
	flight->owners[0] = first_slot;
	flight->taken[0] = wide;
	chunk_rows_fill(engine, PROGRAM_WIDE, first_slot, position, wide,
			flight->rows);
	engine->next_slot = chunk_turn_after(engine, first_slot, wide);
	return true;
}

/* Ask the ordinary planner for both cuts. Prefix planning still sees each
 * boundary. Never hold a writer through a second step or include a draw. */
uint32_t engine_pair_second(const struct inference_engine *engine,
			    const struct command_cursor *cursor, uint32_t first)
{
	if (!engine->is_batch || first == 0 ||
	    first > engine->model.exact_tail_long_rows ||
	    engine->prefill_chunk_limit != 0 ||
	    cursor->command.whole_prompt_count != 0 ||
	    !cold_text(engine, cursor))
		return 0;
	const uint32_t position = cursor->position + cursor->in_flight;
	const uint32_t end = command_end(&cursor->command);
	if (end <= position || first >= end - position)
		return 0;
	const uint32_t second = chunk_rows_of(
		engine, PROGRAM_FULL, end - position - first - 1u, true);
	return step_full_pair_ready(engine->driver, first, second) ? second :
								     0u;
}

/* A full step (model_program.h) for the owner at first_slot, the one whose turn it is: its next rows, as many as
 * full_chunk_of gives, when it is ready and they are all rows of its prompt that are neither front rows nor rows
 * of logits (a full program has no head: the prompt's last row, which draws the first token, goes in a thin step).
 * false, and nothing changed but the owner's sampler settings, when it has no such rows. */
static bool full_flight_taken(struct inference_engine *engine,
			      uint32_t first_slot, struct flight *flight)
{
	struct command_cursor *const cursor = engine->cursors + first_slot;
	const uint32_t position = cursor->position + cursor->in_flight;
	const uint32_t first = full_chunk_of(engine, cursor);
	const uint32_t second = engine_pair_second(engine, cursor, first);
	const uint32_t full = first + second;
	bool is_full = full != 0 && cursor->is_ready &&
		       !cursor->images_pending && !cursor->awaits_token &&
		       cursor->status == OK &&
		       !is_cancelled(engine, first_slot);
	for (uint32_t row = 0; row < full && is_full; row++) {
		is_full = row_is_valid(engine, cursor, position + row) &&
			  (command_flags(cursor, position + row) &
			   ~STEP_ROW_IMAGE) == 0;
	}
	if (!is_full || !sampler_ready(engine, first_slot)) {
		return false;
	}
	flight->owner_count = 1;
	flight->owners[0] = first_slot;
	flight->pair_first = second != 0 ? first : 0u;
	flight->taken[0] = full;
#if CHECKING_HOOKS_ENABLED
	const uint32_t cone_end =
		cone_end_of(engine, command_end(&cursor->command));
	/* the bound a program of prefill_dead_halves was built for (engine_full_cone_behind): asserted only */
	const uint32_t least_behind =
		engine->description.prefill_prefix_stable != 0 ||
				padded_prompt(engine, cursor, full) ?
			0u :
			program_full_cone_behind(
				engine_cone_margin(engine),
				engine->description.front_steps,
				engine->description.chunks_in_flight,
				engine->description.prefill_fast_plan,
				engine->description.prefill_margin,
				engine->description.prefill_cone_skip);
	ASSERT_TEXT(
		least_behind == 0 || first % STEP_FULL_GRANULE_ROWS != 0 ||
			cone_end == 0 ||
			cone_end - 1u >= position + first - 1u + least_behind,
		"least_behind == 0 || full % ANEMONE_MODEL_FULL_CONE_LEAST_ROWS != 0 || cone_end == 0 || "
		"cone_end - 1u >= position + full - 1u + least_behind"); /* whole granules: no tail chunk */
#endif
	chunk_rows_fill(engine, PROGRAM_FULL, first_slot, position, full,
			flight->rows);
	engine->next_slot = chunk_turn_after(engine, first_slot, full);
	return true;
}

/* The region's end a prompt's chunks of kind run to now: its front's (wide), or its last row that draws no token's; or
 * its images' end before that. */
static uint32_t chunk_region_end(const struct command_cursor *cursor,
				 enum program_kind kind)
{
	const uint32_t end = command_end(&cursor->command);
	return images_bound(
		cursor,
		kind == PROGRAM_WIDE ?
			cursor->front_end < end ? cursor->front_end : end :
		cursor->command.generated_token_limit != 0 && end != 0 ?
			end - 1u :
			end);
}

/* A complete window of the prompt's images that holds fewer rows than a step takes (many small images: a session's
 * record holds so many spans, step_images.h): where the prompt's steps end until it moves on. Whole least chunks from
 * the position on where the first absent image leaves one, so no thin steps close a window; else up to that image.
 * 0: the window holds a step's rows. Another prompt's rows beside it are not bound. */
static uint32_t window_rows_end(const struct inference_engine *engine,
				const struct command_cursor *cursor)
{
	const uint32_t slot = cursor->command.session_slot,
		       position = cursor->position;
	if (!step_images_short(engine->driver, slot, position,
			       engine->row_capacity))
		return 0;
	const uint32_t end = step_images_end(engine->driver, slot);
	ASSERT_TEXT(end > position, "a window takes the image at the position");
	return end - position < STEP_WIDE_LEAST_ROWS ?
		       end :
		       end - (end - position) % STEP_WIDE_LEAST_ROWS;
}

/* The kind of the next chunk of a prompt: wide in its front, full behind it. */
static enum program_kind next_chunk_kind(const struct command_cursor *cursor)
{
	return cursor->position + cursor->in_flight < cursor->front_end ?
		       PROGRAM_WIDE :
		       PROGRAM_FULL;
}

/* prefill_mixed_chunks: whether the rows the prompt at session_slot still reads, one at least, go in thin steps alone:
 * at most two steps' of them, for a chunk with their whole granules and a thin step behind it would be no fewer. */
#define ENDING_THIN_STEPS 2u
static bool ends_in_thin_steps(const struct inference_engine *engine,
			       uint32_t session_slot)
{
	const struct command_cursor *const cursor =
		engine->cursors + session_slot;
	const uint32_t position = cursor->position + cursor->in_flight,
		       end = command_end(&cursor->command);
	return engine->description.prefill_mixed_chunks != 0 &&
	       position < end &&
	       end - position <= ENDING_THIN_STEPS * engine->most_rows;
}

/* prefill_shared_chunks: the rows of region (wide: its front) that the prompt at session_slot gives a chunk at most:
 * those left of it, whole kept granules from a granule's start on (a run then ends where a kept prefix may: it leaves
 * no state for a later row of its own chunk); 0: none, thin steps take them all, or it reads no prompt now. */
static uint32_t shared_run_rows(const struct inference_engine *engine,
				uint32_t session_slot, enum program_kind region)
{
	const struct command_cursor *const cursor =
		engine->cursors + session_slot;
	const uint32_t position = cursor->position + cursor->in_flight,
		       mask = engine_kept_mask(engine);
	const uint32_t end = chunk_region_end(cursor, region);
	return front_pending(engine, session_slot) || !cursor->is_ready ||
			       cursor->images_pending || cursor->awaits_token ||
			       cursor->status != OK ||
			       cursor->session.operation != 0 ||
			       next_chunk_kind(cursor) != region ||
			       position >= end || (position & mask) != 0 ||
			       ends_in_thin_steps(engine, session_slot) ?
		       0u :
		       (end - position) & ~mask;
}

/* The turns of a shared chunk of kind: every prompt's once with its rows of that region; with prefill_mixed_chunks a
 * full chunk's then go round again with the rows of the fronts, so that a short prompt's chunk is no smaller than the
 * long one's beside it, and the long one goes on in it. */
static uint32_t shared_turn_count(const struct inference_engine *engine,
				  enum program_kind kind)
{
	const uint32_t slot_count = engine->description.session_slot_count;
	return kind == PROGRAM_FULL &&
			       engine->description.prefill_mixed_chunks != 0 ?
		       slot_count + slot_count :
		       slot_count;
}

/* The rows of the turn's prompt, session_slot, in a shared chunk of kind at most (shared_turn_count). */
static uint32_t shared_turn_rows(const struct inference_engine *engine,
				 uint32_t turn, uint32_t session_slot,
				 enum program_kind kind)
{
	return shared_run_rows(engine, session_slot,
			       turn < engine->description.session_slot_count ?
				       kind :
				       PROGRAM_WIDE);
}

#define CHAT_HALVES \
	2u /* prefill_chat_turns (chat_owner): the chunks of half the rows */
/* prefill_shared_chunks: the rows of the chunk of kind the prompts take together now, in turn from first_slot on, the
 * largest program that their runs (a flight's owners at most) fill and that holds at most a pipeline depth's part of
 * all prompts' rows left (share_out), at least the least chunk; the bound does not fall while a prompt with rows in the
 * last chunk is read (a small chunk behind a large one waits as long), and a later prompt has its own. 0: none. */
static uint32_t shared_chunk_rows(const struct inference_engine *engine,
				  uint32_t first_slot, enum program_kind kind,
				  uint32_t *share_out)
{
	const uint32_t slot_count = engine->description.session_slot_count,
		       turns = shared_turn_count(engine, kind);
	uint32_t runs = 0, left = 0, owners = 0, share = STEP_WIDE_LEAST_ROWS;
	for (uint32_t turn = 0; turn < turns; turn++) {
		const uint32_t slot = (first_slot + turn) % slot_count;
		const struct command_cursor *const cursor =
			engine->cursors + slot;
		const uint32_t position = cursor->position + cursor->in_flight,
			       end = command_end(&cursor->command);
		const uint32_t run =
			owners < FLIGHT_MOST_OWNERS ?
				shared_turn_rows(engine, turn, slot, kind) :
				0u;
		owners += run != 0 ? 1u : 0u;
		runs += run;
		left += turn < slot_count && cursor->is_ready &&
					position < end ?
				end - position :
				0u;
		share = cursor->is_ready && cursor->position < end &&
					cursor->chunk_share > share ?
				cursor->chunk_share :
				share;
	}
	share = left / engine->depth > share ? left / engine->depth : share;
	*share_out = share;
	/* this chunk alone: the share kept with its prompts stays the whole one */
	if (engine->chat_half && kind == PROGRAM_FULL &&
	    share > engine->wide_rows / CHAT_HALVES)
		share = engine->wide_rows / CHAT_HALVES;
	if (engine->description.prefill_taper != 0 && kind == PROGRAM_FULL &&
	    owners == 1u) {
		const uint32_t tapered = engine_cold_chunk_rows(
			engine, engine->cursors + first_slot, runs);
		if (tapered != 0)
			return tapered;
	}
	return ordinary_chunk_rows(engine, kind, runs < share ? runs : share);
}

/* prefill_mixed_chunks: a full chunk took rows of the front of the prompt at session_slot, up to position: what its
 * front holds beyond whole least chunks is full rows from here on, as cone_planned leaves it (no thin step ends a
 * front). */
static void front_cut(struct inference_engine *engine, uint32_t session_slot,
		      uint32_t position)
{
	struct command_cursor *const cursor = engine->cursors + session_slot;
	cursor->front_end -=
		(cursor->front_end - position) % STEP_WIDE_LEAST_ROWS;
	cursor->front_tail_end = cursor->front_end;
}

/* Whether a prompt other than session_slot's has rows for a shared chunk now, of either region. */
static bool others_give_rows(const struct inference_engine *engine,
			     uint32_t session_slot)
{
	const uint32_t slot_count = engine->description.session_slot_count;
	uint32_t slot = 0;
	while (slot < slot_count &&
	       (slot == session_slot ||
		(shared_run_rows(engine, slot, PROGRAM_WIDE) == 0 &&
		 shared_run_rows(engine, slot, PROGRAM_FULL) == 0)))
		slot++;
	return slot < slot_count;
}

/* prefill_mixed_chunks: the kind of the shared chunk of the prompt at first_slot, whose turn it is. Beside another
 * prompt the end of a front that the fronts together do not fill a largest chunk with becomes full rows where a full
 * chunk then holds more rows: the prompt's last rows go in fewer steps, wherever earlier full chunks took rows of its
 * front. A prompt that is read alone keeps its own plan. */
static enum program_kind shared_chunk_kind(struct inference_engine *engine,
					   uint32_t first_slot)
{
	struct command_cursor *const cursor = engine->cursors + first_slot;
	const uint32_t position = cursor->position + cursor->in_flight,
		       front_end = cursor->front_end,
		       front_tail_end = cursor->front_tail_end;
	const enum program_kind kind = next_chunk_kind(cursor);
	if (kind == PROGRAM_FULL ||
	    engine->description.prefill_mixed_chunks == 0 ||
	    front_end - position >= engine->wide_rows ||
	    !others_give_rows(engine, first_slot))
		return kind;
	uint32_t share = 0;
	const uint32_t wide =
		shared_chunk_rows(engine, first_slot, kind, &share);
	cursor->front_end = position;
	cursor->front_tail_end = position;
	if (shared_chunk_rows(engine, first_slot, PROGRAM_FULL, &share) > wide)
		return PROGRAM_FULL;
	cursor->front_end = front_end;
	cursor->front_tail_end = front_tail_end;
	return kind;
}

/* prefill_shared_chunks: a chunk for the owner at first_slot, the one whose turn it is, and behind its rows the
 * other prompts' in turn (shared_turn_count), into flight. false, and nothing changed but the owners' sampler
 * settings and where the first one's front ends (shared_chunk_kind), when the owner has no run, the runs fill no
 * program or a row is not valid (the owner's own chunk or thin step then says so). */
static bool shared_flight_taken(struct inference_engine *engine,
				uint32_t first_slot, struct flight *flight)
{
	const uint32_t slot_count = engine->description.session_slot_count;
	const enum program_kind kind = shared_chunk_kind(engine, first_slot);
	const uint32_t turns = shared_turn_count(engine, kind);
	uint32_t share = 0, count = 0, owners = 0;
	const uint32_t rows =
		engine->description.prefill_shared_chunks != 0 &&
				shared_run_rows(engine, first_slot, kind) !=
					0 &&
				!is_cancelled(engine, first_slot) ?
			shared_chunk_rows(engine, first_slot, kind, &share) :
			0u;
	bool is_taken = rows != 0;
	for (uint32_t turn = 0; turn < turns && count < rows &&
				owners < FLIGHT_MOST_OWNERS && is_taken;
	     turn++) {
		const uint32_t slot = (first_slot + turn) % slot_count;
		const struct command_cursor *const cursor =
			engine->cursors + slot;
		const uint32_t run = shared_turn_rows(engine, turn, slot, kind),
			       position = cursor->position + cursor->in_flight;
		const uint32_t own = run < rows - count ? run : rows - count;
		if (own == 0 || is_cancelled(engine, slot))
			continue;
		for (uint32_t row = 0; row < own && is_taken; row++)
			is_taken = row_is_valid(engine, cursor, position + row);
		is_taken = is_taken && sampler_ready(engine, slot);
		if (is_taken)
			chunk_rows_fill(engine, kind, slot, position, own,
					flight->rows + count);
		flight->owners[owners] = slot;
		flight->taken[owners++] = own;
		count += own;
	}
	if (!is_taken || count != rows)
		return false;
	flight->owner_count = owners;
	for (uint32_t owner = 0; owner < owners && kind == PROGRAM_FULL;
	     owner++) {
		const struct command_cursor *const cursor =
			engine->cursors + flight->owners[owner];
		if (next_chunk_kind(cursor) == PROGRAM_WIDE)
			front_cut(engine, flight->owners[owner],
				  cursor->position + cursor->in_flight +
					  flight->taken[owner]);
	}
	for (uint32_t owner = 0; owner < owners; owner++)
		engine->cursors[flight->owners[owner]].chunk_share = share;
	engine->next_slot =
		chunk_turn_after(engine, first_slot, flight->taken[0]);
	return true;
}

/* The BATCH program a step of rows rows and drafting sessions takes (step_image_programs.c): the first, fewest rows and
 * then fewest verifiers first, that holds both; batch_cost_count: none. */
static uint32_t batch_step_program(const struct inference_engine *engine,
				   uint32_t rows, uint32_t drafting)
{
	uint32_t index = 0;
	while (index < engine->batch_cost_count &&
	       (engine->batch_cost_rows[index] < rows ||
		engine->batch_cost_verifiers[index] < drafting))
		index++;
	return index;
}

/* A BATCH step's microseconds for rows rows and drafting sessions: its program's; 0: no program holds them. */
static uint32_t batch_step_cost(const struct inference_engine *engine,
				uint32_t rows, uint32_t drafting)
{
	const uint32_t index = batch_step_program(engine, rows, drafting);
	if (index >= engine->batch_cost_count)
		return 0;
	if (engine->description.draft_session_acceptance != SESSION_COST_MODE)
		return engine->batch_cost_us[index];
	const uint64_t unused =
		(uint64_t)(engine->batch_cost_rows[index] - rows) *
			engine->draft_policy.row_us +
		(uint64_t)(engine->batch_cost_verifiers[index] - drafting) *
			engine->draft_policy.tail_us;
	const uint32_t prior = engine->batch_cost_prior_us[index];
	const uint32_t floor = prior < engine->draft_policy.base_us ?
				       prior :
				       engine->draft_policy.base_us;
	const uint32_t seed = unused < prior && prior - unused > floor ?
				      (uint32_t)(prior - unused) :
				      floor;
	return rows <= SERVING_BATCH_COST_ROWS &&
			       drafting <= STEP_BATCH_MAXIMUM_SESSIONS ?
		       draft_cost_estimate(
			       &engine->batch_shape_costs[rows][drafting],
			       seed) :
		       seed;
}

/* A program with fewer steps than BATCH_COST_WEIGHT has no price of its own yet: it keeps its given price's proportion
 * to the program that just ran. The given prices so need to be right against one another only, on whatever map, cards
 * and kernels a server runs; left alone, they would stay above every program that ran, and the plan would never try
 * them. */
void engine_batch_cost_learned(struct inference_engine *engine, uint32_t index,
			       uint64_t elapsed_ns)
{
	const uint64_t elapsed_us = elapsed_ns / NANOSECONDS_PER_MICROSECOND;
	if (index >= engine->batch_cost_count || elapsed_us == 0 ||
	    elapsed_us >= DRAFT_MOST_COST_US)
		return;
	uint32_t *const costs = engine->batch_cost_us;
	const uint32_t *const given = engine->batch_cost_prior_us;
	struct stats_batch_program *const live =
		engine->worker_live.batch_programs;
	costs[index] =
		(uint32_t)(((uint64_t)costs[index] * (BATCH_COST_WEIGHT - 1u) +
			    elapsed_us + BATCH_COST_WEIGHT / ROUNDING_HALVES) /
			   BATCH_COST_WEIGHT);
	live[index].steps++;
	live[index].step_ns += elapsed_ns;
	for (uint32_t other = 0; other < engine->batch_cost_count; other++) {
		if (other != index && live[other].steps < BATCH_COST_WEIGHT) {
			const uint64_t kept = (uint64_t)given[other] *
					      costs[index] / given[index];
			costs[other] = kept == 0 ? 1u :
				       kept < DRAFT_MOST_COST_US ?
						   (uint32_t)kept :
						   DRAFT_MOST_COST_US;
		}
		live[other].cost_us = costs[other];
	}
}

/* A landed BATCH step of rows rows that took elapsed_ns: its program's cost moves an eighth of the way to it (the
 * description's costs are the start; a step's cost then follows what this server's steps take). */
static void batch_step_measured(struct inference_engine *engine,
				const struct flight *flight,
				uint64_t elapsed_ns)
{
	const uint64_t elapsed_us = elapsed_ns / NANOSECONDS_PER_MICROSECOND;
	uint32_t drafting = 0;
	for (uint32_t row = 0; row < flight->row_count; row++)
		drafting += (flight->rows[row].flags & STEP_ROW_DRAFTS) != 0 ?
				    1u :
				    0u;
	const uint32_t index =
		batch_step_program(engine, flight->row_count, drafting);
#if TIMING_HOOKS_ENABLED
	const uint32_t shape_us =
		batch_step_cost(engine, flight->row_count, drafting);
	const uint32_t shape_samples =
		flight->row_count <= SERVING_BATCH_COST_ROWS &&
				drafting <= STEP_BATCH_MAXIMUM_SESSIONS ?
			engine->batch_shape_costs[flight->row_count][drafting]
				.observations :
			0u;
#endif
	if (engine->description.draft_session_acceptance == SESSION_COST_MODE &&
	    flight->owner_count != 0 &&
	    flight->row_count <= SERVING_BATCH_COST_ROWS &&
	    drafting <= STEP_BATCH_MAXIMUM_SESSIONS &&
	    index < engine->batch_cost_count) {
		bool decode_only = true;
		uint32_t expected_rows = flight->owner_count;
		for (uint32_t turn = 0; turn < flight->owner_count; turn++) {
			decode_only = decode_only &&
				      engine->cursors[flight->owners[turn]]
						      .generated != 0;
			expected_rows += flight->proposed[turn];
		}
		if (decode_only && expected_rows == flight->row_count) {
			struct draft_cost_cell *const cell =
				&engine->batch_shape_costs[flight->row_count]
							  [drafting];
			const uint32_t seed = batch_step_cost(
				engine, flight->row_count, drafting);
			(void)draft_cost_observe(cell, seed, elapsed_us);
			if (flight->owner_count == 1u && drafting <= 1u &&
			    flight->proposed[0] < DRAFT_DEPTH_COUNTS) {
				struct command_cursor *const cursor =
					&engine->cursors[flight->owners[0]];
				(void)draft_cost_observe(
					&cursor->session_costs
						 [drafting][flight->proposed[0]],
					draft_affine_cost(engine,
							  flight->proposed[0],
							  drafting),
					elapsed_us);
			}
		}
	}

#if TIMING_HOOKS_ENABLED
	if (engine->description.draft_trace != 0) {
		bool decode_only = true, known = true;
		double expected_tokens = (double)flight->owner_count;
		uint32_t matched_proposals = 0, anchor = 0;
		for (uint32_t turn = 0; turn < flight->owner_count; turn++) {
			const struct command_cursor *const cursor =
				&engine->cursors[flight->owners[turn]];
			const struct step_round *const round =
				&cursor->draft_round;
			decode_only = decode_only && cursor->generated != 0;
			known = known && (flight->proposed[turn] == 0 ||
					  cursor->draft_source == DRAFT_DEVICE);
			double reach = 1.0;
			bool matched = true;
			for (uint32_t position = 0;
			     position < flight->proposed[turn]; position++) {
				if (cursor->draft_source == DRAFT_DEVICE) {
					const uint32_t mode =
						cursor->command.sampler_temperature >
								0.0f ?
							1u :
							0u;
					const uint32_t bin =
						draft_confidence_bin(
							round->confidence_logits
								[position]);
					reach *=
						(double)acceptance_session(
							engine, cursor,
							position,
							engine->draft_policy.acceptance
								[mode][position]
								[bin]) /
						DRAFT_PROBABILITY_SCALE;
					expected_tokens += reach;
				}
				const int32_t drawn =
					engine->results[anchor + position]
						.token_id;
				matched = matched &&
					  !token_ends_generation(
						  engine, (uint32_t)drawn) &&
					  drawn == flight->rows[anchor +
								position + 1u]
							   .token_id;
				matched_proposals += matched ? 1u : 0u;
			}
			anchor += flight->taken[turn];
		}
		if (decode_only) {
			const uint64_t affine_us =
				(uint64_t)engine->draft_policy.base_us +
				(uint64_t)drafting *
					engine->draft_policy.tail_us +
				(uint64_t)(flight->row_count -
					   flight->owner_count) *
					engine->draft_policy.row_us;
			(void)fprintf(
				stderr,
				"draft cost rows=%u owners=%u tails=%u menu_us=%u affine_us=%" PRIu64
				" elapsed_us=%" PRIu64
				" expected_tokens=%.6f known=%u matched=%u shape_us=%u shape_samples=%u\n",
				flight->row_count, flight->owner_count,
				drafting,
				index < engine->batch_cost_count ?
					engine->batch_cost_us[index] :
					0u,
				affine_us, elapsed_us, expected_tokens,
				(unsigned int)known, matched_proposals,
				shape_us, shape_samples);
		}
	}
#endif
	engine_batch_cost_learned(engine, index, elapsed_ns);
}

/* Mode11 prices the candidate's live tail count, including generation and context boundaries. */
static uint32_t batch_draft_tails(const struct inference_engine *engine,
				  const struct flight *flight,
				  const uint32_t *depths)
{
	if (engine->description.draft_session_acceptance != SESSION_COST_MODE)
		return flight->owner_count;
	uint32_t tails = 0;
	for (uint32_t turn = 0; turn < flight->owner_count; turn++) {
		const struct command_cursor *const cursor =
			&engine->cursors[flight->owners[turn]];
		const uint32_t depth =
			depths[turn] == UINT32_MAX ? 0u : depths[turn];
		tails +=
			cursor->command.generated_token_limit -
							cursor->generated >
						1u &&
					(uint64_t)cursor->position +
							cursor->in_flight +
							depth + 1u +
							engine->draft_positions <=
						engine->description
							.context_token_limit ?
				1u :
				0u;
	}
	return tails;
}

/* The step plan of a BATCH step whose owners all decode (description batch_step_us): every owner with device drafts
 * for its anchor verifies its first, and of the others the most probable ones (a draft's reach probability: the
 * policy's acceptance of each draft before it and its own, by position and confidence) as long as the step's expected
 * tokens a microsecond grow, a step's cost its program's (batch_plan_ties: the list cut only between drafts of unequal
 * reach). caps[turn]: the owner's most proposals (UINT32_MAX: no plan). Drafts only: the verified tokens are the
 * target's whatever the plan. */
void engine_draft_depths(struct inference_engine *engine,
			 const struct flight *flight, const uint32_t *taken,
			 uint32_t row_count, uint32_t *caps)
{
	struct candidate {
		double reach;
		uint32_t turn;
	} candidates[FLIGHT_MOST_OWNERS * SERVING_DRAFT_MOST], held;
	uint32_t count = 0, rows = row_count;
	/* every turn sets its own or returns: zeroed for the copy below */
	uint32_t planned[FLIGHT_MOST_OWNERS] = { 0 };
	uint32_t available[FLIGHT_MOST_OWNERS];
	double tokens = 0.0;
	/* the flight is const: every loop below sees the same owners */
	const uint32_t owner_count = flight->owner_count;
	for (uint32_t turn = 0; turn < owner_count; turn++)
		caps[turn] = UINT32_MAX;
	if (engine->batch_cost_count == 0)
		return;
	if (engine->description.draft_session_acceptance == SESSION_COST_MODE &&
	    owner_count == 1u)
		return;
	for (uint32_t turn = 0; turn < owner_count; turn++) {
		const struct command_cursor *const cursor =
			engine->cursors + flight->owners[turn];
		const uint32_t anchor = cursor->position + cursor->in_flight;
		const struct step_round *const round = &cursor->draft_round;
		if (taken[flight->owners[turn]] != 1u ||
		    (command_flags(cursor, anchor) & STEP_ROW_LOGITS) == 0)
			return; /* a prompt row: the policy's depths */
		tokens += 1.0;
		const bool drafted =
			cursor->has_draft_confidence &&
			round->proposal_count != 0 &&
			round->anchor_position == (int32_t)anchor &&
			round->anchor_token == (int32_t)cursor->token_id &&
			round->session_slot == cursor->command.session_slot;
		/* An unavailable round chooses its refresh independently; do not price that unknown tail as active. */
		if (engine->description.draft_session_acceptance ==
			    SESSION_COST_MODE &&
		    !drafted)
			return;
		uint32_t most = drafted ? round->proposal_count : 0;
		most = most < engine->description.speculative_depth ?
			       most :
			       engine->description.speculative_depth;
		most = most < DRAFT_CALIBRATION_POSITIONS ?
			       most :
			       DRAFT_CALIBRATION_POSITIONS;
		if ((engine->description.draft_session_acceptance ==
			     SESSION_RESIDUAL_MODE ||
		     engine->description.draft_session_acceptance ==
			     SESSION_COST_MODE)) {
			const uint32_t left =
				cursor->command.generated_token_limit -
				cursor->generated;
			const uint32_t context_held = held_limit(engine);
			const uint32_t context_left =
				anchor < context_held ?
					context_held - anchor - 1u :
					0u;
			most = most < left - 1u ? most : left - 1u;
			most = most < context_left ? most : context_left;
		}
		available[turn] = most;
		const uint32_t mode =
			cursor->command.sampler_temperature > 0.0f ? 1u : 0u;
		double reach = 1.0;
		planned[turn] =
			most == 0 ?
				UINT32_MAX :
				1u; /* no drafts: unplanned, it drafts for its next round */
		for (uint32_t position = 0; position < most; position++) {
			const uint32_t bin = draft_confidence_bin(
				round->confidence_logits[position]);
			const uint32_t acceptance =
				engine->draft_policy
					.acceptance[mode][position][bin];
			reach *= (double)acceptance_session(
					 engine, cursor, position, acceptance) /
				 DRAFT_PROBABILITY_SCALE;
			if (position == 0) { /* its first: always verified */
				tokens += reach;
				rows++;
			} else {
				candidates[count++] =
					(struct candidate){ reach, turn };
			}
		}
	}
	for (uint32_t index = 1; index < count;
	     index++) { /* most probable first; an owner's in position order */
		held = candidates[index];
		uint32_t at = index;
		for (; at > 0 && candidates[at - 1u].reach < held.reach; at--)
			candidates[at] = candidates[at - 1u];
		candidates[at] = held;
	}
	uint32_t candidate_depths[FLIGHT_MOST_OWNERS];
	memcpy(candidate_depths, planned,
	       (size_t)owner_count * sizeof(*planned));
	uint32_t drafting = batch_draft_tails(engine, flight, candidate_depths);
	uint32_t best = 0, best_cost = batch_step_cost(engine, rows, drafting);
	double best_tokens = tokens;
	for (uint32_t index = 0;
	     index < count && rows + index + 1u <= engine->most_rows; index++) {
		tokens += candidates[index].reach;
		candidate_depths[candidates[index].turn]++;
		drafting = batch_draft_tails(engine, flight, candidate_depths);
		/* batch_plan_ties: no cut inside a run of drafts of equal reach */
		if (engine->description.batch_plan_ties != 0 &&
		    index + 1u < count &&
		    candidates[index + 1u].reach == candidates[index].reach)
			continue;
		const uint32_t cost =
			batch_step_cost(engine, rows + index + 1u, drafting);
		if (cost != 0 && (best_cost == 0 ||
				  tokens * best_cost > best_tokens * cost)) {
			best = index + 1u;
			best_cost = cost;
			best_tokens = tokens;
		}
	}
	for (uint32_t index = 0; index < best; index++)
		planned[candidates[index].turn]++;
	if ((engine->description.draft_session_acceptance ==
		     SESSION_RESIDUAL_MODE ||
	     engine->description.draft_session_acceptance ==
		     SESSION_COST_MODE) &&
	    owner_count > 1u) {
		uint32_t selected_rows = row_count;
		for (uint32_t turn = 0; turn < owner_count; turn++)
			selected_rows += planned[turn] == UINT32_MAX ?
						 0u :
						 planned[turn];
		for (uint32_t turn = 0; turn < owner_count; turn++) {
			const struct command_cursor *const cursor =
				&engine->cursors[flight->owners[turn]];
			const uint64_t rounds =
				cursor->statistics.source[DRAFT_DEVICE].rounds;
			const bool due =
				!cursor->session_had_full_round ||
				rounds - cursor->session_last_full_round >=
					engine->draft_policy.probe_rounds - 1u;
			if (planned[turn] != UINT32_MAX &&
			    available[turn] > planned[turn] && due &&
			    selected_rows <= engine->most_rows &&
			    available[turn] - planned[turn] <=
				    engine->most_rows - selected_rows) {
				planned[turn] = available[turn];
#if TIMING_HOOKS_ENABLED
				if (engine->description.draft_trace != 0)
					(void)fprintf(
						stderr,
						"draft exploration slot=%u round=%" PRIu64
						" depth=%u\n",
						cursor->command.session_slot,
						rounds, planned[turn]);
#endif
				/* One real probe per flight; probability estimates stay unchanged. */
				break;
			}
		}
	}
	for (uint32_t turn = 0; turn < owner_count; turn++)
		caps[turn] = planned[turn];
}

/* Whether candidate own is in the band of leader, the prompt with the fewest granules left: at most the leader's left
 * plus the smaller of its whole length over PREFILL_TIE_BAND_DIVISOR and its left, at least band_least (a wide chunk);
 * serial_ties: an equal number left. On what is left: every band prompt has fewer left than every prompt outside and at
 * most twice the leader's (or a wide chunk more), so none goes ahead of one with fewer left, a nearly finished long one
 * too (no head-of-line blocking); prompts sent together keep equal progress round-robin and share to their ends. */
static bool prompt_in_band(const struct prompt_candidate *own,
			   const struct prompt_candidate *leader,
			   uint32_t band_least, bool serial_ties)
{
	if (serial_ties)
		return own->left == leader->left;
	const uint32_t share = leader->total / PREFILL_TIE_BAND_DIVISOR,
		       near = share < leader->left ? share : leader->left;
	return own->left <=
	       leader->left + (near > band_least ? near : band_least);
}

/* Whether candidate own goes before best, both in the band: round-robin (its last head chunk older, none yet first),
 * then the older command; serial_ties: the older command. */
static bool prompt_before(const struct prompt_candidate *own,
			  const struct prompt_candidate *best, bool serial_ties)
{
	const bool older = own->admitted < best->admitted;
	return serial_ties ?
		       older :
		       own->head_chunk_turn < best->head_chunk_turn ||
			       (own->head_chunk_turn == best->head_chunk_turn &&
				older);
}

/* A shortest-first order's next prompt of candidates: the leader is the prompt with the fewest granules left (the
 * older on a tie); the prompts in its band (prompt_in_band: up to about twice its left) share chunks round-robin
 * (prompt_before), so that concurrent prefills at about one progress are never finished one after another (owner, 4 Nov
 * 2026), while a prompt with more left than the band waits: none takes a chunk ahead of one with fewer left outside its
 * band. serial_ties (PREFILL_ORDER_SERIAL_TIES): ties by the oldest command (v0.0.9's order: equal prompts one after
 * another, a better median first token and a worse worst). count: none. prompt_head makes the same choice over the
 * cursors. */
uint32_t prompt_order_pick(const struct prompt_candidate *candidates,
			   uint32_t count, uint32_t band_least,
			   bool serial_ties)
{
	uint32_t leader = count, pick = count;
	for (uint32_t index = 0; index < count; index++)
		if (leader == count ||
		    candidates[index].left < candidates[leader].left ||
		    (candidates[index].left == candidates[leader].left &&
		     candidates[index].admitted < candidates[leader].admitted))
			leader = index;
	for (uint32_t index = 0; leader < count && index < count; index++)
		if (prompt_in_band(&candidates[index], &candidates[leader],
				   band_least, serial_ties) &&
		    (pick == count ||
		     prompt_before(&candidates[index], &candidates[pick],
				   serial_ties)))
			pick = index;
	return pick;
}

/* A cursor's prompt in prompt_order_pick's terms; false when it reads no prompt (ready for text, its rows other than
 * those in flight left). */
static bool prompt_candidate_of(const struct command_cursor *cursor,
				struct prompt_candidate *out)
{
	const uint32_t next = cursor->position + cursor->in_flight,
		       end = command_end(&cursor->command);
	const uint32_t start = cursor->command.kept_token_count;
	*out = (struct prompt_candidate){
		next < end ? (end - next + EXACT_PLAN_GRANULE - 1u) /
				     EXACT_PLAN_GRANULE :
			     0u,
		end > start ? (end - start + EXACT_PLAN_GRANULE - 1u) /
				      EXACT_PLAN_GRANULE :
			      0u,
		cursor->admitted, cursor->head_chunk_turn
	};
	return cursor->is_ready && !cursor->images_pending &&
	       cursor->session.operation == 0 && next < end;
}

/* prefill_order: the slot of the oldest command (admitted) still reading its prompt; the slot count when none. Only it
 * takes chunks or prompt rows: the other prompts wait, each whole behind it (their chunks unchanged), and its first
 * token comes after its own prompt. With shortest (PREFILL_ORDER_SHORTEST and above), prompt_order_pick's choice over
 * the prompts in whole EXACT_PLAN_GRANULE granules, its band (on granules left) at least one wide chunk: a prompt's
 * chunks depend on its own rows alone, so each is the same whichever goes first and in whatever turns. */
static uint32_t prompt_head(const struct inference_engine *engine,
			    bool shortest, uint32_t *count_out)
{
	const uint32_t slot_count = engine->description.session_slot_count;
	const bool serial_ties = engine->description.prefill_order ==
				 PREFILL_ORDER_SERIAL_TIES;
	const uint32_t band_least =
		engine->description.wide_rows / EXACT_PLAN_GRANULE;
	uint32_t head = slot_count, count = 0;
	struct prompt_candidate own, leader = { 0 }, best = { 0 };
	bool led = false;
	for (uint32_t session_slot = 0; session_slot < slot_count;
	     session_slot++)
		if (prompt_candidate_of(engine->cursors + session_slot, &own)) {
			count++;
			if (!led || own.left < leader.left ||
			    (own.left == leader.left &&
			     own.admitted < leader.admitted))
				leader = own;
			led = true;
		}
	for (uint32_t session_slot = 0; session_slot < slot_count;
	     session_slot++) {
		if (!prompt_candidate_of(engine->cursors + session_slot,
					 &own) ||
		    (shortest &&
		     !prompt_in_band(&own, &leader, band_least, serial_ties)))
			continue;
		if (head == slot_count ||
		    (shortest ? prompt_before(&own, &best, serial_ties) :
				own.admitted < best.admitted)) {
			head = session_slot;
			best = own;
		}
	}
	if (count_out != NULL)
		*count_out = count;
	return head;
}

/* Whether the session at session_slot decodes: past its prompt and not failed or cancelled. include_in_flight retains
 * the cap while its rows land; otherwise it must be able to take a drawing row now. */
static bool decodes(struct inference_engine *engine, uint32_t session_slot,
		    bool include_in_flight)
{
	const struct command_cursor *const cursor =
		engine->cursors + session_slot;
	return cursor->is_ready && !cursor->images_pending &&
	       (include_in_flight ||
		(!cursor->awaits_token && cursor->in_flight == 0)) &&
	       cursor->status == OK && cursor->session.operation == 0 &&
	       cursor->position >= command_end(&cursor->command) &&
	       !is_cancelled(engine, session_slot);
}

/* A decoding owner other than head's. */
static bool decoding_owner(struct inference_engine *engine, uint32_t head,
			   bool include_in_flight)
{
	for (uint32_t session_slot = 0;
	     session_slot < engine->description.session_slot_count;
	     session_slot++)
		if (session_slot != head &&
		    decodes(engine, session_slot, include_in_flight))
			return true;
	return false;
}

/* Whether a prompt's chunk submitted now yields to the decoders (step_beside_programs_attach): at least one session
 * decodes, and as many as still read a prompt (a row of it not landed) or more. With fewer the prompts come first. */
static bool chunk_yields(struct inference_engine *engine)
{
	uint32_t decoders = 0, readers = 0;
	for (uint32_t session_slot = 0;
	     session_slot < engine->description.session_slot_count;
	     session_slot++) {
		const struct command_cursor *const cursor =
			engine->cursors + session_slot;
		/* one with its last token drawn waits for void steps only */
		if (!cursor->is_ready || cursor->status != OK ||
		    cursor->final_kind != GENERATION_EVENT_TOKEN ||
		    is_cancelled(engine, session_slot))
			continue;
		if (cursor->position < command_end(&cursor->command))
			readers++;
		else if (cursor->session.operation == 0)
			decoders++;
	}
	return decoders != 0 && decoders >= readers;
}

/* The sessions of a full BATCH step of the driver's programs, of at most most_rows rows, with drafts where drafting
 * (struct inference_engine's batch_step_sessions); 0: no program holds a session that drafts. */
static uint32_t batch_sessions_held(const struct step_driver *driver,
				    uint32_t most_rows, bool drafting)
{
	const uint32_t verifiers = step_batch_sessions(driver);
	const uint32_t seats = verifiers > STEP_BATCH_MAXIMUM_SESSIONS ?
				       verifiers :
				       STEP_BATCH_MAXIMUM_SESSIONS;
	const uint32_t rows = most_rows < seats ? most_rows : seats;
	const uint32_t walks = drafting ? verifiers : rows;
	return walks < rows ? walks : rows;
}

/* BATCH with more slots than a step takes sessions: its sessions take turns (batch_seats). */
static bool batch_takes_turns(const struct inference_engine *engine)
{
	return engine->is_batch && engine->description.session_slot_count >
					   engine->batch_step_sessions;
}

/* The steps of a decode round between two chunks of a prompt: as many as give each decoding session one. */
static uint32_t decode_round_steps(struct inference_engine *engine)
{
	const uint32_t step_sessions = engine->batch_step_sessions;
	uint32_t decoding = 0, steps = 1;
	for (uint32_t session_slot = 0;
	     batch_takes_turns(engine) &&
	     session_slot < engine->description.session_slot_count;
	     session_slot++) {
		decoding += decodes(engine, session_slot, true) ? 1u : 0u;
		steps += decoding > steps * step_sessions ? 1u : 0u;
	}
	return steps;
}

/* Whether the owner at session_slot still reads its prompt (a row of it not yet in flight). */
static bool reads_prompt(const struct inference_engine *engine,
			 uint32_t session_slot)
{
	const struct command_cursor *const cursor =
		engine->cursors + session_slot;
	return cursor->is_ready && cursor->position + cursor->in_flight <
					   command_end(&cursor->command);
}

/* Whether the decoders' next steps go to the decode lane: while a session has a prompt row that did not land yet, in
 * flight or waiting. Without one there is no chunk to pass, and a step on a card's second queue takes longer, so they
 * take the cards' own. A session goes from one queue to the other between two steps of its own (lane_flight_taken_off,
 * owner_waits: nothing in flight, void steps neither), and not between a prompt's chunks, whose rows wait all along. */
static bool lane_takes_decoders(const struct inference_engine *engine)
{
	for (uint32_t session_slot = 0;
	     engine->lane.driver != NULL &&
	     session_slot < engine->description.session_slot_count;
	     session_slot++) {
		const struct command_cursor *const cursor =
			engine->cursors + session_slot;
		if (cursor->is_ready &&
		    cursor->position < command_end(&cursor->command))
			return true;
	}
	return false;
}

/* The rows of the owner's next wide or full chunk, as wide_flight_taken and full_flight_taken plan it; 0: none (its
 * prompt's tail of thin rows, or no prompt rows). */
static uint32_t next_chunk_rows(const struct inference_engine *engine,
				const struct command_cursor *cursor)
{
	return cursor->position + cursor->in_flight < cursor->front_end ?
		       wide_chunk_of(engine, cursor) :
		       full_chunk_of(engine, cursor);
}

/* The head goes first. Only prompts tied on granules left join it, in prompt_before order.
 * Before the tail take whole granules. In the tail take whole groups of 64, including those
 * beside the head's next program (two tails of 384 fit 448 and 320). Forecast fills the same
 * rows for the n-gram reader without setting samplers or advancing turns. Zero keeps the solo plan. */
uint32_t engine_batch_shared_chunk(struct inference_engine *engine,
				   uint32_t head, struct flight *flight,
				   bool forecast)
{
	const struct engine_description_record *const given =
		&engine->description;
	const struct command_cursor *const first = engine->cursors + head;
	const enum program_kind kind = next_chunk_kind(first);
	const uint32_t own = next_chunk_rows(engine, first);
	const bool whole = own % EXACT_PLAN_GRANULE == 0;
	const uint32_t unit = whole ? EXACT_PLAN_GRANULE : STEP_WIDE_LEAST_ROWS;
	uint32_t limit = whole ? given->wide_rows : given->prefill_tail_rows;
	if (engine->prefill_chunk_limit != 0 &&
	    engine->prefill_chunk_limit < limit)
		limit = engine->prefill_chunk_limit;
	if (own == 0 || own >= limit || own % unit != 0 ||
	    shared_run_rows(engine, head, kind) < own ||
	    is_cancelled(engine, head))
		return 0;

	struct prompt_candidate leader;
	(void)prompt_candidate_of(first, &leader);
	const uint32_t start = first->position + first->in_flight;
	/* A split full program may omit sums at a distance counted from its physical end
	 * (program_full_cone_behind). Leave a granule beyond that end in the head's prompt.
	 * A tied prompt can have less than one granule fewer left and starts at least one later. */
	if (whole && kind == PROGRAM_FULL && given->prefill_cone_skip != 0) {
		const uint32_t left = command_end(&first->command) - start;
		if (left < limit + unit)
			limit = left - unit;
	}
	/* Even a list of one-unit runs cannot use more owners. Keep the earliest of
	 * the ties when a later candidate would displace the last one. */
	const uint32_t capacity = limit / unit < FLIGHT_MOST_OWNERS ?
					  limit / unit :
					  FLIGHT_MOST_OWNERS;
	if (limit <= own || capacity <= 1u)
		return 0;
	uint32_t available = own;
	if (!whole) {
		uint32_t end = chunk_region_end(first, kind);
		if (kind == PROGRAM_WIDE && start < first->front_tail_end &&
		    first->front_tail_end < end)
			end = first->front_tail_end;
		available = (end - start) / unit * unit;
	}
	flight->owners[0] = head;
	flight->taken[0] = available;
	uint32_t owners = 1;
	const bool serial = given->prefill_order == PREFILL_ORDER_SERIAL_TIES;
	for (uint32_t slot = 0; slot < given->session_slot_count; slot++) {
		const struct command_cursor *const cursor =
			engine->cursors + slot;
		struct prompt_candidate candidate;
		if (slot == head || !prompt_candidate_of(cursor, &candidate) ||
		    candidate.left != leader.left ||
		    shared_run_rows(engine, slot, kind) == 0)
			continue;
		const uint32_t run = next_chunk_rows(engine, cursor);
		if (run == 0 || run % unit != 0 ||
		    (run % EXACT_PLAN_GRANULE == 0) != whole ||
		    is_cancelled(engine, slot))
			continue;
		uint32_t at = owners;
		while (at > 1u) {
			struct prompt_candidate before;
			(void)prompt_candidate_of(
				engine->cursors + flight->owners[at - 1u],
				&before);
			if (!prompt_before(&candidate, &before, serial))
				break;
			if (at < capacity) {
				flight->owners[at] = flight->owners[at - 1u];
				flight->taken[at] = flight->taken[at - 1u];
			}
			at--;
		}
		if (at == capacity)
			continue;
		if (owners < capacity)
			owners++;
		flight->owners[at] = slot;
		flight->taken[at] = run;
	}
	for (uint32_t at = 1; at < owners; at++)
		available += flight->taken[at];
	if (available > limit)
		available = limit;
	const uint32_t rows = whole ? exact_chunk_rows(engine, kind,
						       available / unit * unit,
						       false, limit) :
				      exact_tail_chunk(engine, kind, available);
	if (rows <= flight->taken[0] || rows % unit != 0 ||
	    (rows % EXACT_PLAN_GRANULE == 0) != whole)
		return 0;
	uint32_t count = 0;
	flight->owner_count = 0;
	while (count < rows) {
		const uint32_t turn = flight->owner_count++,
			       slot = flight->owners[turn];
		const struct command_cursor *const cursor =
			engine->cursors + slot;
		const uint32_t position = cursor->position + cursor->in_flight;
		if (flight->taken[turn] > rows - count)
			flight->taken[turn] = rows - count;
		for (uint32_t row = 0; row < flight->taken[turn]; row++)
			if (!row_is_valid(engine, cursor, position + row))
				return 0;
		if (!forecast && !sampler_ready(engine, slot))
			return 0;
		chunk_rows_fill(engine, kind, slot, position,
				flight->taken[turn], flight->rows + count);
		count += flight->taken[turn];
	}
	return rows;
}

/* Use only complete WIDE steps in the ordinary plan. In particular, a
 * reference tail can sit inside the front region, before the granules
 * moved there by prefill_margin. Never step across that tail. */
static uint32_t front_rows_at(struct inference_engine *engine, uint32_t slot,
			      uint32_t first)
{
	const struct step_front *const front = engine->front;
	const struct command_cursor *const cursor = engine->cursors + slot;
	const uint32_t width = front->program.wide->row_count;
	const uint32_t kept = cursor->command.kept_token_count;
	const uint32_t least = front->program.short_front ?
				       front->capacity / ROUNDING_HALVES :
				       front->capacity;
	if (!least || !width || cursor->command.images || cursor->upper_tail ||
	    cursor->session.operation || first < kept ||
	    first >= cursor->front_end || kept % least ||
	    decoding_owner(engine, slot, true))
		return 0;
	struct command_cursor plan = *cursor;
	plan.position = first;
	uint32_t rows = 0;
	/* The moved region begins after the reference tail, even when
	 * that ends with thin steps. Preserve those steps and start the
	 * slab phase again at their exact successor. The last granule
	 * is private scratch with real inputs from the following FULL. */
	if (front->program.moved_front && kept == 0 && first &&
	    first == cursor->front_tail_end &&
	    !engine->description.prefill_fast_plan &&
	    !engine->description.prefill_prefix_stable &&
	    cursor->front_end - first == STEP_FRONT_MOVED_ROWS &&
	    first < command_end(&cursor->command) &&
	    command_end(&cursor->command) - first > least) {
		/* Keep the actual WIDE cuts. The ordinary ladder uses 1536
		 * between 2048 and 256, or 1024 then 512 without that rung. */
		plan.in_flight = 0;
		if (wide_chunk_of(engine, &plan) != width)
			return 0;
		plan.in_flight = width;
		const uint32_t middle =
			STEP_FRONT_MOVED_ROWS - width - EXACT_PLAN_GRANULE;
		const uint32_t next = wide_chunk_of(engine, &plan);
		if (next != middle) {
			if (next != width / ROUNDING_HALVES)
				return 0;
			plan.in_flight += next;
			if (wide_chunk_of(engine, &plan) != middle - next)
				return 0;
		}
		plan.in_flight = width + middle;
		return wide_chunk_of(engine, &plan) == EXACT_PLAN_GRANULE ?
			       STEP_FRONT_MOVED_ROWS :
			       0;
	}
	if (cursor->front_end - first < least || first % least)
		return 0;
	while (rows < front->capacity) {
		plan.in_flight = rows;
		if (wide_chunk_of(engine, &plan) != width)
			break;
		rows += width;
	}
	if (rows && rows == front->capacity && !(first % rows) &&
	    !(kept % rows))
		return rows;
	return rows >= least ? least : 0;
}

/* The chunk of the owner at first_slot, the one whose turn it is: shared, wide or full; false: none. */
static bool chunk_flight_taken(struct inference_engine *engine,
			       uint32_t first_slot, struct flight *flight)
{
	flight->pair_first = 0;
	/* One continuation fits. If another complete front wins a chunk,
	 * finish the active one a stage at a time instead of consuming
	 * the contender's first WIDE and losing its alignment. Draws,
	 * capped chunks and ordinary arrivals keep their turns. */
	if (engine->front && engine->front->stage &&
	    !front_pending(engine, first_slot) &&
	    reads_prompt(engine, first_slot) &&
	    front_rows_at(engine, first_slot,
			  engine->cursors[first_slot].position)) {
		const uint32_t active = engine->front->rows[0].session_slot;
		if (wide_flight_taken(engine, active, flight))
			return true;
	}
	if (engine->is_batch &&
	    engine->description.prefill_shared_chunks != 0) {
		if (engine_batch_shared_chunk(engine, first_slot, flight,
					      false) != 0) {
			engine->next_slot = chunk_turn_after(engine, first_slot,
							     flight->taken[0]);
			return true;
		}
	} else if (shared_flight_taken(engine, first_slot, flight))
		return true;
	return wide_flight_taken(engine, first_slot, flight) ||
	       full_flight_taken(engine, first_slot, flight);
}

/* PREFILL_MIXED_TURNS: a prompt of SHORT_PROMPT_LEAST_CHUNKS wide chunks of new rows or more, whose first ones are
 * read, keeps its turn for up to SHORT_PROMPT_TURN chunks while it has the fewest rows left and another prompt has more
 * than SHORT_PROMPT_FACTOR times all its new rows still to read. By all its rows, not by those left, so that no prompt
 * overtakes its equals at its end; and not a shorter one, whose few chunks already hold other prompts' rows. */
#define SHORT_PROMPT_FACTOR 4u
#define SHORT_PROMPT_LEAST_CHUNKS 3u
#define SHORT_PROMPT_TURN 8u

/* --prefill_lead_chunks (front_end_seam.h): the turn after the owner's wide or full chunk of taken rows. Of two or more
 * prompts with chunks the one with the fewest rows left (the owner on a tie) keeps the turn for prefill_lead_chunks
 * chunks in a row; any other prompt's chunk, or the lead's last of its turn, passes the turn on. Every prompt still
 * takes a chunk each turn: never one prompt after another (owner, 4 Nov 2026). */
static uint32_t chunk_turn_after(struct inference_engine *engine,
				 uint32_t owner, uint32_t taken)
{
	const uint32_t slot_count = engine->description.session_slot_count;
	const struct command_cursor *const own = engine->cursors + owner;
	uint32_t lead_chunks = engine->description.prefill_lead_chunks;
	const bool may_keep = engine->description.prefill_mixed_chunks ==
				      PREFILL_MIXED_TURNS &&
			      lead_chunks <= 1u &&
			      own->command.new_token_count >=
				      (uint64_t)SHORT_PROMPT_LEAST_CHUNKS *
					      engine->wide_rows &&
			      own->position + own->in_flight >
				      own->command.kept_token_count;
	uint32_t lead = slot_count, lead_left = UINT32_MAX, prompts = 0;
	for (uint32_t distance = 0;
	     (may_keep || lead_chunks > 1u) && distance < slot_count;
	     distance++) {
		const uint32_t slot = (owner + distance) % slot_count;
		const struct command_cursor *const cursor =
			engine->cursors + slot;
		const uint32_t reached = cursor->position + cursor->in_flight +
					 (slot == owner ? taken : 0u);
		const uint32_t end = command_end(&cursor->command);
		const bool has_chunks =
			slot == owner ?
				reached + 1u < end :
				cursor->is_ready && cursor->status == OK &&
					!is_cancelled(engine, slot) &&
					next_chunk_rows(engine, cursor) != 0;
		if (!has_chunks)
			continue;
		prompts++;
		if (may_keep && slot != owner &&
		    end - reached > (uint64_t)SHORT_PROMPT_FACTOR *
					    own->command.new_token_count)
			lead_chunks = SHORT_PROMPT_TURN;
		if (end - reached < lead_left) {
			lead = slot;
			lead_left = end - reached;
		}
	}
	engine->lead_chunks_in_turn = prompts > 1u && lead == owner ?
					      engine->lead_chunks_in_turn + 1u :
					      0u;
	if (engine->lead_chunks_in_turn != 0 &&
	    engine->lead_chunks_in_turn < lead_chunks)
		return owner;
	engine->lead_chunks_in_turn = 0;
	return owner + 1u < slot_count ? owner + 1u : 0u;
}

/* prefill_mixed_chunks: the first prompt in turn from first_slot on whose last rows a thin step takes now
 * (ends_in_thin_steps), or the session count. Those rows go right behind the prompt's chunk, before another prompt's:
 * at most ENDING_THIN_STEPS steps a prompt, so no prompt with chunks waits long for its turn. */
static uint32_t ending_prompt(struct inference_engine *engine,
			      uint32_t first_slot)
{
	const uint32_t slot_count = engine->description.session_slot_count;
	for (uint32_t distance = 0; distance < slot_count; distance++) {
		const uint32_t slot = (first_slot + distance) % slot_count;
		const struct command_cursor *const cursor =
			engine->cursors + slot;
		if (cursor->is_ready && !cursor->images_pending &&
		    !cursor->awaits_token && cursor->status == OK &&
		    cursor->session.operation == 0 &&
		    ends_in_thin_steps(engine, slot) &&
		    !is_cancelled(engine, slot))
			return slot;
	}
	return slot_count;
}

/* prefill_chat_turns: the prompt that goes first in the next chunk where every prompt being read goes on with a kept
 * prefix, by at most CHAT_MOST_CHUNKS wide chunks of new rows, and not all by as many: the one with the fewest rows
 * left; every CHAT_TURN_PERIOD-th such chunk begins with the prompt whose turn it is by a cursor of its own, so none
 * waits for all shorter ones that come. slot_count: the ordinary turn, beside a prompt without a prefix or a longer
 * one, and between equals. chat_half: while CHAT_DRAIN_HALVES half chunks and more wait, the chunk holds half a wide
 * chunk's rows, so the shortest prompts draw sooner; the rest goes in whole ones. */
#define CHAT_MOST_CHUNKS 2u
#define CHAT_TURN_PERIOD 8u
#define CHAT_DRAIN_HALVES 7u
static uint32_t chat_owner(struct inference_engine *engine)
{
	const uint32_t slot_count = engine->description.session_slot_count;
	const uint64_t most_rows =
		(uint64_t)CHAT_MOST_CHUNKS * engine->wide_rows;
	uint32_t in_turn = slot_count, shortest = slot_count,
		 least_left = UINT32_MAX, least_new = UINT32_MAX, most_new = 0;
	uint64_t left = 0;
	for (uint32_t distance = 0; distance < slot_count; distance++) {
		const uint32_t slot =
			(engine->chat_next_slot + distance) % slot_count;
		const struct command_cursor *const cursor =
			engine->cursors + slot;
		if (!reads_prompt(engine, slot))
			continue;
		const uint32_t new_rows = cursor->command.new_token_count;
		if (cursor->command.kept_token_count == 0 ||
		    new_rows > most_rows ||
		    next_chunk_kind(cursor) != PROGRAM_FULL)
			return slot_count;
		if (shared_run_rows(engine, slot, PROGRAM_FULL) == 0 ||
		    is_cancelled(engine, slot))
			continue;
		const uint32_t rows = command_end(&cursor->command) -
				      cursor->position - cursor->in_flight;
		in_turn = in_turn == slot_count ? slot : in_turn;
		shortest = rows < least_left ? slot : shortest;
		least_left = rows < least_left ? rows : least_left;
		least_new = new_rows < least_new ? new_rows : least_new;
		most_new = new_rows > most_new ? new_rows : most_new;
		left += rows;
	}
	if (most_new <= least_new)
		return slot_count;
	engine->chat_half = left * CHAT_HALVES >=
			    (uint64_t)CHAT_DRAIN_HALVES * engine->wide_rows;
	return engine->chat_chunks + 1u < CHAT_TURN_PERIOD ? shortest : in_turn;
}

/* A ready prompt whose next rows belong in one FULL/WIDE chunk. Keep invalid rows on the ordinary failure
 * path: a refused chunk must not strand the command behind a reservation that can never run. */
static bool prompt_chunk_ready(const struct inference_engine *engine,
			       uint32_t session_slot)
{
	const struct command_cursor *const cursor =
		engine->cursors + session_slot;
	const enum program_kind kind = next_chunk_kind(cursor);
	const uint32_t run =
		pipeline_shared_chunks(engine) ?
			shared_run_rows(engine, session_slot, kind) :
			0u;
	uint32_t share = 0;
	const uint32_t shared =
		run != 0 ?
			shared_chunk_rows(engine, session_slot, kind, &share) :
			0u;
	const uint32_t rows = shared != 0 ? (run < shared ? run : shared) :
					    next_chunk_rows(engine, cursor);
	if (rows == 0 || !cursor->is_ready || cursor->images_pending ||
	    cursor->awaits_token || cursor->status != OK)
		return false;
	const uint32_t position = cursor->position + cursor->in_flight;
	for (uint32_t row = 0; row < rows; row++) {
		if (!row_is_valid(engine, cursor, position + row) ||
		    (position >= cursor->front_end &&
		     (command_flags(cursor, position + row) &
		      ~STEP_ROW_IMAGE) != 0))
			return false;
	}
	return true;
}

/* Read-only cold-plan fronts. Kept boundaries must preserve both the original front tail and moved granules. */
static void prefix_fronts_planned(const struct inference_engine *engine,
				  struct command_cursor *cursor)
{
	const uint32_t start = cursor->command.kept_token_count,
		       end = command_end(&cursor->command);
	cursor->front_end = start;
	cursor->front_tail_end = start;
	if (engine->cone_rows == 0)
		return;
	if (engine->description.prefill_prefix_stable != 0) {
		cursor->front_end = stable_front_end(engine, start, end);
		cursor->front_tail_end = cursor->front_end;
		return;
	}
	const uint32_t whole = engine->cone_rows + engine_cone_margin(engine);
	cursor->front_end = end > whole && end - whole > start ? end - whole :
								 start;
	cursor->front_tail_end = cursor->front_end;
	cursor->front_end += exact_front_moved(engine, cursor, end);
}

/* An arrival between steps restores the ordinary boundaries for the remaining
 * rows, including the writer cap. An in-flight merged step cannot be interrupted. */
void engine_upper_plan(const struct inference_engine *engine,
		       struct command_cursor *cursor)
{
	if (engine->prefill_chunk_limit != 0 || !lone_session(engine)) {
		for (uint32_t i = 0; i < engine->description.session_slot_count;
		     i++) {
			struct command_cursor *const active =
				engine->cursors + i;
			if (active->is_ready && active->upper_tail &&
			    active->position + active->in_flight <=
				    active->front_end) {
				active->upper_tail = false;
				prefix_fronts_planned(engine, active);
			}
		}
		return;
	}
	const struct generation_command_record *const cmd = &cursor->command;
	if (cursor->is_ready && cursor->position == 0 &&
	    cursor->in_flight == 0 && cmd->kept_token_count == 0 &&
	    cmd->whole_prompt_count == 0 && cmd->images == NULL &&
	    cmd->generated_token_limit != 0 && cmd->new_token_count > 1u)
		upper_planned(engine, cursor);
}

result_status engine_prefix_boundary(const struct inference_engine *engine,
				     uint32_t prompt_tokens, uint32_t maximum,
				     uint32_t decoder_from,
				     uint32_t *boundary_out)
{
	if (engine == NULL || boundary_out == NULL || prompt_tokens == 0 ||
	    prompt_tokens > engine->description.context_token_limit ||
	    maximum >= prompt_tokens ||
	    decoder_from > engine->description.context_token_limit)
		return STATUS_INVALID_ARGUMENT;
	uint32_t best = 0;
	const bool reserved = engine->description.session_slot_count <= 1u ||
			      engine->description.prefill_first != 0 ||
			      engine->description.prefill_order != 0;
	if (maximum != 0 && engine->description.chunks_in_flight == 1u &&
	    engine->description.prefill_fast_plan == 0 && reserved &&
	    engine->description.prefill_chunk_rows == 0 &&
	    engine->description.prefill_decode_rows == 0) {
		if (engine->description.prefill_prefix_stable != 0) {
			best = maximum / SERVING_STABLE_GRANULE *
			       SERVING_STABLE_GRANULE;
			/* Below the complete decoder tail, leave a whole cone to
			 * recompute. Choose its closed phase before cone_planned
			 * can rewind; the retained frontend remains canonical. */
			if (best < decoder_from &&
			    prompt_tokens - best < engine->cone_rows)
				best = prompt_tokens > engine->cone_rows ?
					       (prompt_tokens -
						engine->cone_rows) /
						       SERVING_STABLE_GRANULE *
						       SERVING_STABLE_GRANULE :
					       0u;
			*boundary_out = best;
			return OK;
		}
		struct command_cursor cold = {
			.command = { .new_token_count = prompt_tokens,
				     .generated_token_limit = 1 }
		};
		prefix_fronts_planned(engine, &cold);
		while (cold.position <= maximum) {
			const uint32_t position = cold.position;
			if ((position & engine_kept_mask(engine)) == 0 &&
			    !(position < decoder_from &&
			      prompt_tokens - position < engine->cone_rows)) {
				struct command_cursor warm = {
					.command = { .kept_token_count =
							     position,
						     .new_token_count =
							     prompt_tokens -
							     position,
						     .generated_token_limit =
							     1 }
				};
				prefix_fronts_planned(engine, &warm);
				if (warm.front_end ==
					    (position > cold.front_end ?
						     position :
						     cold.front_end) &&
				    warm.front_tail_end ==
					    (position > cold.front_tail_end ?
						     position :
						     cold.front_tail_end))
					best = position;
			}
			const uint32_t chunk = next_chunk_rows(engine, &cold);
			const uint32_t advance = chunk != 0 ? chunk : 1u;
			if (advance > maximum - position)
				break;
			cold.position += advance;
		}
	}
	*boundary_out = best;
	return STATUS_OK;
}

/* The rows of the last step of a generating text prompt read alone from its kept tokens on, where all its steps have a
 * thin step's forms; 0 where one is a chunk of STEP_WIDE_LEAST_ROWS or more, or front rows. */
static uint32_t thin_last_rows(const struct inference_engine *engine,
			       uint32_t prompt_tokens, uint32_t kept)
{
	struct command_cursor cursor = {
		.command = { .kept_token_count = kept,
			     .new_token_count = prompt_tokens - kept,
			     .generated_token_limit = 1 },
		.position = kept
	};
	uint32_t step_rows = 0;
	prefix_fronts_planned(engine, &cursor);
	while (cursor.position < prompt_tokens) {
		const uint32_t left = prompt_tokens - cursor.position,
			       chunk = next_chunk_rows(engine, &cursor);
		if (chunk >= STEP_WIDE_LEAST_ROWS ||
		    cursor.position < cursor.front_end)
			return 0;
		step_rows = chunk != 0		     ? chunk :
			    left < engine->most_rows ? left :
						       engine->most_rows;
		cursor.position += step_rows;
	}
	return step_rows;
}

uint32_t engine_thin_prefix(const struct inference_engine *engine,
			    uint32_t prompt_tokens, uint32_t maximum)
{
	if (engine == NULL || maximum >= prompt_tokens ||
	    engine->description.prefix_thin_qualified == 0 ||
	    engine->description.prefill_prefix_stable != 0)
		return 0;
	const uint32_t cold_rows = thin_last_rows(engine, prompt_tokens, 0),
		       granule = engine_kept_mask(engine) + 1u;
	if (cold_rows == 0)
		return 0;
	/* the last row runs alone in both reads or in neither: the target head's form follows it */
	uint32_t kept = maximum & ~engine_kept_mask(engine);
	while (kept != 0 && (thin_last_rows(engine, prompt_tokens, kept) ==
			     1u) != (cold_rows == 1u))
		kept -= granule;
	return kept;
}

/* The later steps of the round (cursor->round_rows) whose first step just took off alone: each begins with the draft
 * behind the step before it, whose row draws and drafts as an anchor does, so to the cards it is a step like any
 * other. The depth of the round becomes the drafts that took off. */
static void round_continued(struct inference_engine *engine,
			    struct flight_queue *queue, struct flight *first)
{
	const uint32_t session_slot = first->owners[0];
	struct command_cursor *const cursor = engine->cursors + session_slot;
	const uint32_t planned = first->round_depth;
	struct flight *before = first;
	uint32_t drafted = first->proposed[0];
	for (uint32_t step = 1; step < DRAFT_ROUND_STEPS && drafted < planned &&
				queue->count < queue->depth;
	     step++) {
		const uint32_t left = planned - drafted,
			       row_count = cursor->round_rows[step] < left ?
						   cursor->round_rows[step] :
						   left,
			       anchor = cursor->position + cursor->in_flight;
		if (row_count == 0 ||
		    anchor + row_count + engine->draft_positions >
			    engine->description.context_token_limit)
			break;
		struct flight *const flight =
			&queue->flights[(queue->first + queue->count) %
					queue->depth];
		for (uint32_t row = 0; row < row_count; row++)
			flight->rows[row] = (struct step_row_record){
				(int32_t)(anchor + row),
				cursor->draft_round.proposals[drafted + row],
				session_slot,
				STEP_ROW_LOGITS |
					(row == 0 ?
						 drafts_flags(engine, cursor) :
						 STEP_ROW_PROPOSED)
			};
		flight->owners[0] = session_slot;
		flight->owner_count = 1;
		flight->taken[0] = flight->row_count = row_count;
		flight->proposed[0] = row_count - 1u;
		flight->drafted = drafted + 1u;
		flight->goes_on = false;
		flight->is_void = false;
		flight->is_pair = false;
		if (!rows_held(engine, cursor, anchor + row_count))
			break;
		flight->submitted_ns = engine_now_ns();
		cursor->status =
			step_submit(queue->driver, flight->rows, row_count);
		if (cursor->status != OK) {
			engine_driver_failed(engine, cursor->status);
			break;
		}
		rows_run(engine, flight->rows, row_count);
		queue->count++;
		cursor->in_flight += row_count;
		drafted += row_count;
		before->goes_on = true;
		before = flight;
	}
	first->round_depth = cursor->live_chosen_depth = drafted;
	engine->worker_live.cut_rounds += first->goes_on ? 1u : 0u;
}

/* Whether void steps of the session still fly on the other queue than the one asked for. Nothing orders a card's two
 * queues: a step that passed them there would find its rows' state written over by theirs, with the refused tokens, and
 * the answer would go on from it. On their own queue every card runs them first. */
static bool voids_elsewhere(const struct command_cursor *cursor, bool on_lane)
{
	return cursor->void_steps != 0 && cursor->voids_on_lane != on_lane;
}

/* A step of the round refused a draft or ended the command: the session's steps behind it in the queue are void. They
 * land in their order and the cards write over what they wrote, as behind any refused draft: with the session's next
 * step on the same queue, or once they have landed (voids_elsewhere). */
static void round_voided(struct inference_engine *engine,
			 struct flight_queue *queue, uint32_t session_slot)
{
	struct command_cursor *const cursor = engine->cursors + session_slot;
	for (uint32_t index = 0; index < queue->count; index++) {
		struct flight *const flight =
			&queue->flights[(queue->first + index) % queue->depth];
		if (flight->owners[0] != session_slot || flight->is_void)
			continue;
		flight->is_void = true;
		cursor->in_flight -= flight->taken[0];
		cursor->void_steps++;
		engine->worker_live.void_steps++;
		cursor->voids_on_lane = queue == &engine->lane;
	}
}

/* Whether a draft of the cards follows the round of cursor whose anchor row lies at anchor, with proposed proposals:
 * another round comes, and its proposals fit the context. */
static bool round_drafts(const struct inference_engine *engine,
			 const struct command_cursor *cursor, uint32_t anchor,
			 uint32_t proposed)
{
	return engine->draft_positions != 0 && engine->forced == NULL &&
	       (cursor->needs_device_draft_tail ||
		(proposed != 0 && cursor->draft_source == DRAFT_LOOKUP)) &&
	       (command_flags(cursor, anchor) & STEP_ROW_LOGITS) != 0 &&
	       cursor->command.generated_token_limit - cursor->generated > 1u &&
	       anchor + proposed + 1u + engine->draft_positions <=
		       engine->description.context_token_limit;
}

/* The sessions with a command: those that read a prompt, until its last row has landed, those past it, which draw, and
 * of these the ones with nothing in flight that may take a row of that queue. */
struct sessions_at_work {
	uint32_t reading, drawing, ready;
};

static struct sessions_at_work
sessions_counted(const struct inference_engine *engine, bool on_lane)
{
	struct sessions_at_work at_work = { 0 };
	for (uint32_t slot = 0; slot < engine->description.session_slot_count;
	     slot++) {
		const struct command_cursor *const cursor =
			engine->cursors + slot;
		if (!cursor->is_ready ||
		    cursor->final_kind != GENERATION_EVENT_TOKEN)
			continue;
		const bool reads = cursor->position <
				   command_end(&cursor->command);
		at_work.reading += reads ? 1u : 0u;
		at_work.drawing += reads ? 0u : 1u;
		at_work.ready +=
			!reads && cursor->in_flight == 0 &&
					!cursor->awaits_token &&
					!voids_elsewhere(cursor, on_lane) ?
				1u :
				0u;
	}
	return at_work;
}

_Static_assert(FLIGHT_MOST_OWNERS >= SHARED_STEP_MOST_USERS,
	       "a flight has an owner for each user of a shared step");

/* pair_users_from, and the decode lane's own lane_pair_users_from: how many sessions that draw the next step of a
 * queue, at most most_steps of them in flight, may take. More than one where so many are past their prompts and more
 * have nothing in flight than steps may still take off: one is left for each of the others, so a partner is one that
 * would wait and nobody's step comes later for it. A third and a fourth only where steps of one fewer would leave some
 * of those that draw without a place. The prompts' queue has no such step while a prompt is read. */
static uint32_t users_due(const struct inference_engine *engine,
			  const struct flight_queue *queue, uint32_t most_steps)
{
	const bool is_lane = queue == &engine->lane;
	const uint32_t from = is_lane ?
				      engine->description.lane_pair_users_from :
				      engine->description.pair_users_from;
	if (from == 0 || engine->forced != NULL || queue->count >= most_steps)
		return DRAWING_ROWS;
	const struct sessions_at_work at_work =
		sessions_counted(engine, is_lane);
	const uint32_t open = most_steps - queue->count;
	if ((!is_lane && at_work.reading != 0) || at_work.drawing < from ||
	    at_work.ready <= open)
		return DRAWING_ROWS;
	uint32_t users = step_drafting_users(queue->driver, engine->most_rows);
	while (users > SHARED_STEP_LEAST_USERS &&
	       at_work.drawing <= (users - 1u) * most_steps)
		users--;
	const uint32_t most = engine->most_rows / SHARED_ROUND_LEAST_ROWS,
		       waiting = at_work.ready - open + 1u;
	users = users < most ? users : most;
	return users < waiting ? users : waiting;
}

/* The round of session_slot planned as the owner of that turn of a pair: its proposals and its draft in flight. Whether
 * it can share a step: not a constraint's row, a round without a draft behind it (the pair's program drafts for both),
 * or one without proposals, whose one row a step of its own runs in the one-row program (the target head's form
 * follows it, thin_last_rows). */
static bool pair_round_planned(struct inference_engine *engine,
			       struct flight *flight, uint32_t turn,
			       uint32_t session_slot)
{
	struct command_cursor *const cursor = engine->cursors + session_slot;
	const uint32_t anchor = cursor->position,
		       proposed = proposals_taken(
			       engine, cursor, anchor, engine->most_rows - 1u,
			       false, false, flight->proposal_tokens[turn]);
	flight->proposed[turn] = proposed;
	flight->drafts[turn] = round_drafts(engine, cursor, anchor, proposed);
	return proposed != 0 && flight->drafts[turn] &&
	       !engine_constraint_waits(cursor, anchor);
}

/* The chance that the first depth proposals behind the cursor's anchor all stand, by the drafter's own log-odds for
 * each; even for one it gave none for, as a lookup's. */
static double round_reach(const struct command_cursor *cursor, uint32_t depth)
{
	const bool is_told = cursor->draft_source == DRAFT_DEVICE &&
			     cursor->has_draft_confidence;
	double reach = 1.0;
	for (uint32_t position = 0; position < depth; position++) {
		const double told =
			is_told && position < DRAFT_CALIBRATION_POSITIONS ?
				(double)cursor->draft_confidence[position] :
				0.0;
		reach /= 1.0 + exp(isfinite(told) ? -told : 0.0);
	}
	return reach;
}

/* The proposals the first count owners of a shared step keep, so that their rounds fit in its rows: the last one of a
 * round goes, each time, of two rounds the longer one's, so that neither user pays for the other, of more the one least
 * likely to stand; on a tie the later owner's. Every round keeps one. The rows of the step. */
static uint32_t rounds_cut(const struct inference_engine *engine,
			   const struct flight *flight, uint32_t count,
			   uint32_t limit, uint32_t *kept)
{
	uint32_t rows = count;
	for (uint32_t turn = 0; turn < count; turn++) {
		kept[turn] = flight->proposed[turn];
		rows += kept[turn];
	}
	for (; rows > limit; rows--) {
		uint32_t shortened = 0;
		double least = 1.0; /* a proposal's worth at most */
		for (uint32_t turn = 0; turn < count; turn++) {
			if (kept[turn] <= 1u)
				continue;
			const double worth =
				count > SHARED_STEP_LEAST_USERS ?
					round_reach(
						engine->cursors +
							flight->owners[turn],
						kept[turn]) :
					1.0 / kept[turn];
			if (worth <= least) {
				shortened = turn;
				least = worth;
			}
		}
		kept[shortened]--;
	}
	return rows;
}

/* The tokens a step of the flight's first count owners is expected to bring with the proposals each keeps */
static double shared_tokens(const struct inference_engine *engine,
			    const struct flight *flight, uint32_t count,
			    const uint32_t *kept)
{
	double tokens = count;
	for (uint32_t turn = 0; turn < count; turn++)
		for (uint32_t depth = 1; depth <= kept[turn]; depth++)
			tokens += round_reach(
				engine->cursors + flight->owners[turn], depth);
	return tokens;
}

static uint32_t lane_most_steps(const struct inference_engine *engine);

/* Whether the queue's next step of count users may take two slabs: its programs have them, it is the last one that may
 * take off, and more than SLABS_USERS_A_STEP users write for each that may be in flight. */
static bool slabs_may_fly(const struct inference_engine *engine,
			  const struct flight_queue *queue, uint32_t count)
{
	if (engine->description.pair_prices.slabs_us[count] <= 0 ||
	    !step_takes_slabs(queue->driver, count))
		return false;
	const uint32_t most_steps =
		queue == &engine->lane ? lane_most_steps(engine) : queue->depth;
	return queue->count + 1u >= most_steps &&
	       sessions_counted(engine, queue == &engine->lane).drawing >
		       SLABS_USERS_A_STEP * most_steps;
}

/* The tokens a step of the flight's first count owners is expected to bring, over its time on the drafting card and the
 * wait beside it (pair_prices); kept: the proposals each keeps. In two slabs, with more proposals than the usual step's
 * rows hold, where that brings SLABS_LEAST_TOKENS and SLABS_LEAST_GAIN times the usual step's rate: they cost their
 * whole time however few of the proposals stand. */
static double shared_rate(const struct inference_engine *engine,
			  const struct flight *flight, uint32_t count,
			  const struct flight_queue *queue, uint32_t *kept)
{
	const struct shared_step_prices *const prices =
		&engine->description.pair_prices;
	const bool is_lane = queue == &engine->lane;
	const uint32_t rows =
		rounds_cut(engine, flight, count, engine->most_rows, kept);
	const double time_us =
		prices->visit_us[count] -
		prices->row_us * (engine->most_rows - rows) +
		(is_lane ? prices->lane_wait_us : prices->wait_us);
	const double tokens = shared_tokens(engine, flight, count, kept);
	const double rate = time_us > 0 ? tokens / time_us : tokens;
	uint32_t longer[SHARED_STEP_MOST_USERS];
	if (!slabs_may_fly(engine, queue, count) ||
	    rounds_cut(engine, flight, count, SHARED_SLABS_ROWS, longer) <=
		    engine->most_rows)
		return rate;
	const double slab_tokens = shared_tokens(engine, flight, count, longer),
		     slab_rate = slab_tokens /
				 (prices->slabs_us[count] +
				  (is_lane ? prices->slabs_lane_wait_us :
					     prices->wait_us));
	if (slab_tokens < SLABS_LEAST_TOKENS ||
	    slab_rate <= SLABS_LEAST_GAIN * rate)
		return rate;
	memcpy(kept, longer, count * sizeof(*kept));
	return slab_rate;
}

/* Whether the rounds of a queue's next step may be cut to its rows: only of the last one that may take off, and only
 * where a step may take more than two users. A step of two has whole rounds. */
static bool rounds_may_be_cut(const struct inference_engine *engine,
			      const struct flight_queue *queue,
			      uint32_t most_steps)
{
	return queue->count + 1u >= most_steps &&
	       step_drafting_users(queue->driver, engine->most_rows) >
		       SHARED_STEP_LEAST_USERS;
}

/* Whether session_slot's round shares the step of the flight's owners so far: with a proposal and a draft behind it,
 * whole unless the step is the last that may take off (may_cut), and as a third or fourth where the step then brings
 * more tokens a second. */
static bool pair_joins(struct inference_engine *engine, struct flight *flight,
		       uint32_t session_slot, bool may_cut,
		       const struct flight_queue *queue)
{
	const uint32_t count = flight->owner_count;
	uint32_t kept[SHARED_STEP_MOST_USERS];
	if (!pair_round_planned(engine, flight, count, session_slot))
		return false;
	flight->owners[count] = session_slot;
	uint32_t rows = count + 1u;
	for (uint32_t turn = 0; turn <= count; turn++)
		rows += flight->proposed[turn];
	return (may_cut || rows <= engine->most_rows) &&
	       (count < SHARED_STEP_LEAST_USERS ||
		shared_rate(engine, flight, count + 1u, queue, kept) >
			shared_rate(engine, flight, count, queue, kept));
}

/* The planned step takes off: flight's owners with the rows each takes (engine->slot_taken), row_count in all, or the
 * chunk flight holds when is_wide. With speculation the first owner in turn whose rows end with its row that draws
 * takes its proposals from the rows left (proposals_taken), behind that row: at most one owner of a step verifies, but
 * for a BATCH step's and a pair's, whose rounds are planned (pair_round_planned). */
static void flight_submitted(struct inference_engine *engine,
			     struct flight_queue *queue, struct flight *flight,
			     uint32_t row_count, bool is_wide)
{
	uint32_t *const taken = engine->slot_taken; /* by session slot */
	uint32_t proposals[SERVING_DRAFT_MOST];
	uint32_t verifier = FLIGHT_MOST_OWNERS,
		 proposed =
			 0; /* the turn of the owner with proposals (none), their count */
	uint32_t round_depth =
		0; /* theirs and those of the round's later steps */
	bool drafts = false;
	/* then the first verifier's proposals: they never take a row a prompt could (a BATCH step plan: at most
	 * caps) */
	uint32_t caps[FLIGHT_MOST_OWNERS] = { 0 };
	const bool by_owner = engine->is_batch || flight->is_pair;
	if (flight->is_pair) {
		uint32_t kept[SHARED_STEP_MOST_USERS] = { 0 };
		(void)shared_rate(engine, flight, flight->owner_count, queue,
				  kept);
		for (uint32_t turn = 0; turn < flight->owner_count; turn++) {
			engine->worker_live.pair_left_out +=
				flight->proposed[turn] - kept[turn];
			flight->proposed[turn] = kept[turn];
		}
	}
	for (uint32_t turn = 0; turn < flight->owner_count && flight->is_pair;
	     turn++) {
		taken[flight->owners[turn]] += flight->proposed[turn];
		row_count += flight->proposed[turn];
	}
	if (engine->is_batch && !is_wide)
		engine_draft_depths(engine, flight, taken, row_count, caps);
	for (uint32_t turn = 0;
	     turn < flight->owner_count &&
	     (engine->is_batch || verifier == FLIGHT_MOST_OWNERS) &&
	     engine->description.speculative_depth != 0 && !is_wide &&
	     !flight->is_pair;
	     turn++) {
		struct command_cursor *const cursor =
			engine->cursors + flight->owners[turn];
		uint32_t *const own = &taken[flight->owners[turn]];
		const uint32_t anchor =
			cursor->position + cursor->in_flight + *own - 1u;
		const uint32_t rows_left =
			row_count < engine->most_rows ?
				engine->most_rows - row_count :
				0u;
		const bool step_planned = engine->is_batch &&
					  caps[turn] != UINT32_MAX &&
					  flight->owner_count > 1u;
		proposed = proposals_taken(
			engine, cursor, anchor,
			engine->is_batch && caps[turn] < rows_left ?
				caps[turn] :
				rows_left,
			step_planned, flight->owner_count == 1u, proposals);
		round_depth = proposed;
		if (cursor->round_rows[0] != 0 &&
		    cursor->round_rows[0] - 1u < proposed)
			proposed = cursor->round_rows[0] - 1u;
		drafts = round_drafts(engine, cursor, anchor, proposed);
		if (engine->is_batch) {
			flight->proposed[turn] = proposed;
			flight->drafts[turn] = drafts;
			memcpy(flight->proposal_tokens[turn], proposals,
			       (size_t)proposed * sizeof(*proposals));
		}
		verifier = proposed != 0 || drafts ? turn : verifier;
		*own += proposed;
		row_count += proposed;
	}
	for (uint32_t turn = 0, row = 0; turn < flight->owner_count && !is_wide;
	     turn++) {
		struct command_cursor *const cursor =
			engine->cursors + flight->owners[turn];
		flight->taken[turn] = taken[flight->owners[turn]];
		taken[flight->owners[turn]] =
			0; /* all zero again for the next flight */
		flight->proposed[turn] = by_owner ? flight->proposed[turn] :
					 turn == verifier ? proposed :
							    0;
		const uint32_t *const own_proposals =
			by_owner ? flight->proposal_tokens[turn] : proposals;
		const bool own_drafts = by_owner ? flight->drafts[turn] :
						   drafts && turn == verifier;
		/* the owner's rows, its proposals last: each drawn */
		const uint32_t first_proposal =
			flight->taken[turn] - flight->proposed[turn];
		for (uint32_t own = 0; own < flight->taken[turn]; own++) {
			const uint32_t position =
				cursor->position + cursor->in_flight + own;
			flight->rows[row++] = (struct step_row_record){
				(int32_t)position,
				(int32_t)(own < first_proposal ?
						  command_token(engine, cursor,
								position) :
						  own_proposals[own -
								first_proposal]),
				flight->owners[turn],
				own < first_proposal ?
					command_flags(cursor, position) |
						engine_constraint_flag(
							engine, cursor,
							position, false) |
						(own_drafts && own + 1u ==
									 first_proposal ?
							 drafts_flags(engine,
								      cursor) :
							 0u) :
					STEP_ROW_LOGITS | STEP_ROW_PROPOSED
			};
		}
	}
	/* an owner whose rows a card has no memory for ends; the others' go with the next step */
	bool are_held = true;
	for (uint32_t turn = 0, row = 0; turn < flight->owner_count; turn++) {
		row += flight->taken[turn];
		are_held = rows_held(engine,
				     engine->cursors + flight->owners[turn],
				     (uint32_t)flight->rows[row - 1u].position +
					     1u) &&
			   are_held;
	}
	if (!are_held)
		return;
	flight->submitted_ns = engine_now_ns();
	flight->saves_checkpoints =
		!is_wide && engine->depth > 1 && !engine->is_batch &&
		step_checkpoint_rides(queue->driver) &&
		flight->owner_count <= STEP_CHECKPOINTS_RIDING;
	result_status status = OK;
	for (uint32_t turn = 0, row = 0;
	     flight->saves_checkpoints && turn < flight->owner_count &&
	     status == OK;
	     turn++) {
		const struct command_cursor *const cursor =
			engine->cursors + flight->owners[turn];
		uint32_t boundary;
		row += flight->taken[turn];
		if (checkpoint_due(engine, cursor,
				   (uint32_t)flight->rows[row - 1u].position +
					   1u) &&
		    checkpoint_boundary(engine, cursor, &boundary))
			status = step_checkpoint_ride(
				queue->driver, flight->owners[turn], boundary);
	}
	step_cold_full_take(
		queue->driver,
		is_wide && flight->owner_count == 1u &&
			flight->rows[0].position == 0 &&
			cold_text(engine, engine->cursors + flight->owners[0]));
	step_full_pair_take(queue->driver, is_wide ? flight->pair_first : 0u);
	/* a chunk's form: it keeps the one it is submitted in */
	if (is_wide)
		step_beside_programs_take(queue->driver, chunk_yields(engine));
	if (status == OK && engine->depth > 1)
		status = step_submit(queue->driver, flight->rows, row_count);
	flight->row_count = row_count;
	flight->drafted = 0;
	flight->round_depth = round_depth;
	flight->goes_on = false;
	flight->is_void = false;
	if (status == OK && engine->depth > 1) {
		rows_run(engine, flight->rows, row_count);
	}
	queue->count += status == OK ? 1u : 0u;
	for (uint32_t row = 0; row < row_count && status == OK; row++) {
		const struct step_row_record *const flown = &flight->rows[row];
		queue->is_barred =
			queue->is_barred ||
			engine_constraint_waits(
				&engine->cursors[flown->session_slot],
				(uint32_t)flown->position);
		engine->checkpoint_barrier =
			engine->checkpoint_barrier ||
			(!flight->saves_checkpoints &&
			 checkpoint_due(engine,
					&engine->cursors[flown->session_slot],
					(uint32_t)flown->position + 1u));
	}
	for (uint32_t turn = 0, row = 0; turn < flight->owner_count; turn++) {
		struct command_cursor *const cursor =
			engine->cursors + flight->owners[turn];
		row += flight->taken[turn];
		cursor->status = status == OK ? cursor->status : status;
		cursor->live_chosen_depth = flight->proposed[turn];
		cursor->in_flight += status == OK ? flight->taken[turn] : 0u;
		cursor->awaits_token =
			status == OK && row - 1u < engine->row_capacity &&
			(flight->rows[row - 1u].flags & STEP_ROW_LOGITS) != 0;
	}
	if (status != OK) {
		engine_driver_failed(engine, status);
	} else if (round_depth > proposed) {
		round_continued(engine, queue, flight);
	}
}

/* The decode lane's steps in flight at most: fewer while a prompt's step is, and with lane_pair_steps while so many
 * sessions draw that its steps take several, one more of those from lane_more_steps_from sessions on */
static uint32_t lane_most_steps(const struct inference_engine *engine)
{
	const uint32_t most = engine->steps.count != 0 &&
					      engine->lane_beside <
						      engine->lane.depth ?
				      engine->lane_beside :
				      engine->lane.depth,
		       from = engine->description.lane_pair_users_from,
		       pairs = engine->description.lane_pair_steps;
	if (from == 0 || pairs == 0 || pairs >= most)
		return most;
	const uint32_t drawing = sessions_counted(engine, true).drawing,
		       more_from = engine->description.lane_more_steps_from;
	return drawing < from			      ? most :
	       more_from != 0 && drawing >= more_from ? pairs + 1u :
							pairs;
}

/* The decode lane's next step: the next owner in turn past its prompt with nothing in flight, its draw and the
 * proposals behind it; beside it, where a step may take several (users_due), the next ones, and one that goes alone
 * keeps its turn. An owner that failed or was cancelled ends here. false when no owner takes a row. */
static bool lane_flight_taken_off(struct inference_engine *engine)
{
	const uint32_t slot_count = engine->description.session_slot_count;
	struct flight_queue *const queue = &engine->lane;
	struct flight *const flight =
		&queue->flights[(queue->first + queue->count) % queue->depth];
	const uint32_t turn = engine->decode_next_slot;
	const uint32_t most = lane_most_steps(engine);
	const uint32_t users = users_due(engine, queue, most);
	bool pairs = users > 1u;
	uint32_t passed = slot_count; /* the first one that goes alone */
	memset(flight->proposed, 0, sizeof(flight->proposed));
	flight->owner_count = 0;
	for (uint32_t distance = 0;
	     distance < slot_count &&
	     flight->owner_count < (pairs ? users : DRAWING_ROWS);
	     distance++) {
		const uint32_t session_slot = (turn + distance) % slot_count;
		struct command_cursor *const cursor =
			engine->cursors + session_slot;
		if (!cursor->is_ready || cursor->images_pending ||
		    cursor->session.operation != 0 || cursor->in_flight != 0 ||
		    voids_elsewhere(cursor, true) ||
		    cursor->final_kind != GENERATION_EVENT_TOKEN ||
		    cursor->position < command_end(&cursor->command))
			continue;
		cursor->status =
			cursor->status == OK &&
					!row_is_valid(engine, cursor,
						      cursor->position) ?
				STATUS_INVALID_ARGUMENT :
				cursor->status;
		if (cursor->status != OK ||
		    is_cancelled(engine, session_slot)) {
			command_ended(engine, cursor,
				      cursor->status != OK ?
					      GENERATION_EVENT_FAILED :
					      GENERATION_EVENT_CANCELLED);
			continue;
		}
		if (flight->owner_count != 0 &&
		    !pair_joins(engine, flight, session_slot,
				rounds_may_be_cut(engine, queue, most),
				queue)) {
			passed = passed < slot_count ? passed : session_slot;
			continue;
		}
		if (!sampler_ready(engine, session_slot))
			continue;
		pairs = pairs &&
			(flight->owner_count != 0 ||
			 pair_round_planned(engine, flight, 0, session_slot));
		flight->owners[flight->owner_count++] = session_slot;
		engine->slot_taken[session_slot] = 1;
		engine->decode_next_slot =
			passed < slot_count ? passed :
					      (session_slot + 1u) % slot_count;
	}
	flight->is_pair = flight->owner_count > DRAWING_ROWS;
	if (flight->owner_count != 0)
		flight_submitted(engine, queue, flight, flight->owner_count,
				 false);
	return flight->owner_count != 0;
}

/* The chunk a prompt's front begins with, its plan's whatever else runs (no prefill_decode_rows); 0: a thin step. */
static uint32_t front_chunk_rows(const struct inference_engine *engine,
				 uint32_t rows)
{
	return engine->wide_rows == 0 ?
		       1u :
	       engine->description.chunks_in_flight == 1u &&
			       engine->description.prefill_fast_plan == 0 ?
		       exact_chunk_rows(
			       engine, PROGRAM_WIDE, rows, true,
			       engine->description.prefill_chunk_rows) :
		       chunk_rows_of(engine, PROGRAM_WIDE, rows, true);
}

uint64_t engine_prompt_chunks_identity(uint32_t prefill_prompt_chunks)
{
	return prefill_prompt_chunks != 0 ? PROMPT_CHUNK_SNAPSHOT_SALT : 0;
}

uint32_t engine_shared_front(const struct inference_engine *engine,
			     uint32_t prompt_tokens, uint32_t other_tokens,
			     uint32_t maximum)
{
	if (engine == NULL || engine->cone_rows == 0 ||
	    engine->description.prefill_prefix_stable != 0)
		return 0;
	const uint32_t behind = engine->cone_rows + engine_cone_margin(engine);
	const uint32_t shorter = prompt_tokens < other_tokens ? prompt_tokens :
								other_tokens;
	if (shorter <= behind)
		return 0;
	const uint32_t most = maximum < shorter - behind ? maximum :
							   shorter - behind;
	uint32_t shared = 0;
	while (shared < most) {
		const uint32_t chunk = front_chunk_rows(
			engine, prompt_tokens - behind - shared);
		if (chunk == 0 || chunk > most - shared ||
		    chunk != front_chunk_rows(engine,
					      other_tokens - behind - shared))
			break;
		shared += chunk;
	}
	return shared & ~engine_kept_mask(engine);
}

/* Ends each owner, in its prompt or past it, that failed or was cancelled and has nothing in flight: a turn that takes
 * a prompt's chunk asks no other owner, and with prefill_first every turn is one while chunks are left. A session
 * command is never ready; void steps in flight hold the end back (command_ended). */
static void void_owners_ended(struct inference_engine *engine)
{
	for (uint32_t session_slot = 0;
	     session_slot < engine->description.session_slot_count;
	     session_slot++) {
		struct command_cursor *const cursor =
			engine->cursors + session_slot;
		if (!cursor->is_ready || cursor->images_pending ||
		    cursor->in_flight != 0 ||
		    cursor->final_kind != GENERATION_EVENT_TOKEN ||
		    (cursor->status == OK &&
		     !is_cancelled(engine, session_slot)))
			continue;
		command_ended(engine, cursor,
			      cursor->status != OK ?
				      GENERATION_EVENT_FAILED :
				      GENERATION_EVENT_CANCELLED);
	}
}

/* What a turn's step leaves to the prompts and the decoders (flight_taken_off). */
struct step_turn {
	uint32_t head; /* the prompt head's slot, or the slot count */
	bool head_turn, head_chunks; /* its turn; it has chunks left */
	bool decode_due,
		decode_wait; /* a decode round's step; it waits for a decoder's rows in flight */
	bool prompts_alone; /* lane_takes_decoders: the step takes no decoder's row */
};

/* Whether the session at session_slot takes no row of this turn's thin or BATCH step: it has none to give now, or its
 * prompt waits for a chunk's turn (chunk_ready_out: its own chunk, which goes in a step of its own). */
static bool owner_waits(struct inference_engine *engine, uint32_t session_slot,
			const struct step_turn *turn, bool *chunk_ready_out)
{
	const struct command_cursor *const cursor =
		engine->cursors + session_slot;
	const uint32_t position = cursor->position + cursor->in_flight,
		       end = command_end(&cursor->command);
	const bool is_prompt = position < end,
		   has_head = turn->head <
			      engine->description.session_slot_count,
		   is_decode_step = turn->decode_due || turn->decode_wait;
	/* A short tail shares only an ordinary thin flight, never a chunk or a decoder's reserved turn.
	 * At four sessions the BATCH menu ends at 24 rows. A 40-row prompt can fill spare
	 * rows in the head's step and finish in a later step. */
	const bool share = engine->is_batch &&
			   engine->description.prefill_shared_chunks != 0;
	const bool short_prompt =
		(share || engine->description.prefill_order >=
				  PREFILL_ORDER_SHORT_ROWS) &&
		turn->head_turn && !turn->head_chunks && is_prompt &&
		end - position <=
			(share ? STEP_WIDE_LEAST_ROWS : engine->most_rows) &&
		next_chunk_rows(engine, cursor) == 0;
	/* prefill_prompt_chunks: a prompt whose chunk goes in a step of its own */
	*chunk_ready_out = is_prompt && !is_decode_step &&
			   (engine->description.prefill_prompt_chunks != 0 ||
			    front_pending(engine, session_slot)) &&
			   prompt_chunk_ready(engine, session_slot);
	return !cursor->is_ready || cursor->images_pending ||
	       cursor->awaits_token || (!is_prompt && turn->prompts_alone) ||
	       cursor->final_kind != GENERATION_EVENT_TOKEN ||
	       (!is_prompt && cursor->in_flight != 0) ||
	       voids_elsewhere(cursor, false) ||
	       (is_prompt &&
		(is_decode_step || *chunk_ready_out ||
		 (has_head &&
		  (turn->head_chunks ||
		   (session_slot != turn->head && !short_prompt)))) &&
		cursor->status == OK && !is_cancelled(engine, session_slot));
}

/* The sessions of the next step of a BATCH engine with more slots than a step takes (batch_takes_turns): of those that
 * have a row to give the ones that wait longest for a step, of equal ones the first in turn from first_slot. The wait
 * is the slot's, whatever command holds it, so each full step a session is left out of is taken by
 * batch_step_sessions others that waited as long or longer: at most (slots - 1) / batch_step_sessions of them in a
 * row, however many short prompts arrive meanwhile. A step of a prompt's last front rows serves that prompt alone (rows
 * of another kind take no seat in it) and comes on top. */
static void batch_seats(struct inference_engine *engine,
			const struct step_turn *turn, uint32_t first_slot,
			bool seated[STEP_BATCH_MOST_SLOTS])
{
	const uint32_t slot_count = engine->description.session_slot_count;
	bool ready[STEP_BATCH_MOST_SLOTS] = { false };
	for (uint32_t slot = 0; slot < slot_count; slot++) {
		bool chunk_ready = false;
		ready[slot] = !owner_waits(engine, slot, turn, &chunk_ready) &&
			      engine->cursors[slot].status == OK &&
			      !is_cancelled(engine, slot);
		seated[slot] = false;
	}
	const uint32_t seats = engine->batch_step_sessions;
	uint32_t next = 0;
	for (uint32_t seat = 0; seat < seats && next < slot_count; seat++) {
		next = slot_count;
		for (uint32_t distance = 0; distance < slot_count; distance++) {
			const uint32_t slot =
				(first_slot + distance) % slot_count;
			if (ready[slot] &&
			    (next == slot_count ||
			     engine->batch_seated_at[slot] <
				     engine->batch_seated_at[next]))
				next = slot;
		}
		if (next < slot_count) {
			ready[next] = false;
			seated[next] = true;
		}
	}
	engine->batch_steps++;
}

/* A step took the turns' cursor from turn_slot past last_slot, its last owner in turn, or to the owner that keeps it
 * (passed). Without image queues the engine's thread runs a prompt's images when the cursor finds its slot: a prompt
 * between them that waits for it gets the next turn, however many decoders each step serves. */
static void images_turn_kept(struct inference_engine *engine,
			     uint32_t turn_slot, uint32_t last_slot,
			     uint32_t passed)
{
	const uint32_t slot_count = engine->description.session_slot_count;
	if (step_images_queued(engine->driver))
		return;
	for (uint32_t slot = turn_slot; slot != last_slot && slot != passed;
	     slot = (slot + 1u) % slot_count)
		if (engine->cursors[slot].is_ready &&
		    engine->cursors[slot].images_pending) {
			engine->next_slot = slot;
			return;
		}
}

static bool has_prompt_rows(const struct inference_engine *engine,
			    const struct flight *flight)
{
	for (uint32_t turn = 0, row = 0; turn < flight->owner_count;
	     row += flight->taken[turn++])
		if ((uint32_t)flight->rows[row].position <
		    command_end(&engine->cursors[flight->owners[turn]].command))
			return true;
	return false;
}

/* Behind a flight with prompt rows: the rows the next chunk has as things stand, to the driver, which may read ahead
 * for them (step_chunk_expected): the prompt head's or, without a prefill_order, the first prompt's in turn, its own
 * wide or full chunk. Only a forecast: the flight behind makes its own choice, and none of what that reads is written
 * here. Only BATCH forecasts shared chunks. */
static void next_chunk_named(struct inference_engine *engine,
			     struct step_driver *driver)
{
	const struct engine_description_record *const given =
		&engine->description;
	if (pipeline_shared_chunks(engine))
		return;
	const uint32_t slot_count = given->session_slot_count;
	const uint32_t head =
		given->prefill_order == 0 ?
			slot_count :
			prompt_head(engine,
				    given->prefill_order >=
					    PREFILL_ORDER_SHORTEST,
				    NULL);
	const uint32_t first = head < slot_count ? head :
			       given->prefill_decode_rows != 0 ?
						   engine->chunk_next_slot :
						   engine->next_slot;
	const uint32_t turns = head < slot_count ? 1u : slot_count;
	for (uint32_t turn = 0; turn < turns; turn++) {
		const uint32_t slot = (first + turn) % slot_count;
		const struct command_cursor *const cursor =
			engine->cursors + slot;
		const uint32_t rows = reads_prompt(engine, slot) &&
						      !cursor->images_pending &&
						      cursor->status == OK ?
					      next_chunk_rows(engine, cursor) :
					      0u;
		if (rows == 0)
			continue;
		if (given->prefill_shared_chunks != 0) {
			struct flight expected = {
				.rows = engine->expected_rows
			};
			const uint32_t shared = engine_batch_shared_chunk(
				engine, slot, &expected, true);
			if (shared != 0) {
				step_chunk_expected(
					driver, engine->expected_rows, shared);
				return;
			}
		}
		const enum program_kind kind = next_chunk_kind(cursor);
		const uint32_t count =
			rows +
			(kind == PROGRAM_FULL ?
				 engine_pair_second(engine, cursor, rows) :
				 0u);
		chunk_rows_fill(engine, kind, slot,
				cursor->position + cursor->in_flight, count,
				engine->expected_rows);
		step_chunk_expected(driver, engine->expected_rows, count);
		return;
	}
}

/* The next step of several sessions or of a pipeline (the flights; the serial command_advanced is the single-session
 * path): a wide step where the owner whose turn it is has one (wide_flight_taken), else a full one
 * (full_flight_taken); else each ready owner that may take
 * a row gets one, round robin from first_slot (with more than a BATCH step's sessions open those that wait longest for
 * a step alone, batch_seats; an owner whose next row needs the
 * token of a row in flight takes none, and with a pipeline at most DRAWING_ROWS owners that draw take one); the rows
 * left go to owners still in their prompt, as many consecutive prompt rows as each has. A step's rows are all front
 * rows or none (model_program.h): the first owner's row decides. An owner's rows lie together
 * in ascending positions, as the hand-offs of new pool entries read them. With speculation, the first owner in turn
 * whose rows end with its row that draws once every owner's prompt rows are counted takes its proposals from the rows
 * left (proposals_taken), behind that row: at most one owner of a step verifies. An owner that failed or was cancelled
 * takes none and ends once nothing of it is in flight. pair_users_from: several owners that draw share a step of the
 * pipeline when more are ready than steps may take off (users_due), the next ones in turn that can share it; one
 * passed over keeps the cursor, as ever. Without a pipeline the step flies when it lands. false when no
 * owner takes a row. The round's cursor (next_slot) moves past the owners that take a row and stops at the first
 * owner the step's make-up passed over (a drawing owner past the pipeline's DRAWING_ROWS, an owner whose row is not
 * the step's front or image kind, a prefill_prompt_chunks prompt whose chunk waits only for its turn, or the prompt
 * head without prefill_first, or a prompt whose images wait for it: images_turn_kept), and stays put for a prompt's
 * last rows out of turn (ending_prompt), so the next flight starts at it: a later owner's row never takes its turn, and
 * a prompt beside decoding owners gets its wide or full step on that turn. */
static bool flight_taken_off(struct inference_engine *engine,
			     uint32_t first_slot)
{
	const uint32_t slot_count = engine->description.session_slot_count;
	struct flight_queue *const queue = &engine->steps;
	struct flight *const flight =
		&queue->flights[(queue->first + queue->count) % queue->depth];
	uint32_t *const taken = engine->slot_taken; /* by session slot */
	void_owners_ended(engine);
	/* while the decoders are on the lane the turns are the prompts' alone */
	const bool has_lane = lane_takes_decoders(engine);
	for (uint32_t distance = 0; has_lane && distance < slot_count;
	     distance++) {
		const uint32_t session_slot =
			(first_slot + distance) % slot_count;
		if (reads_prompt(engine, session_slot)) {
			first_slot = session_slot;
			break;
		}
	}
	/* a prompt's last rows out of turn: the turn stays where it was */
	const uint32_t turn_slot = engine->next_slot;
	const uint32_t ending = ending_prompt(engine, first_slot);
	/* prefill_chat_turns: on turns that are the prompts' alone */
	const uint32_t chat =
		engine->description.prefill_chat_turns != 0 &&
				ending == slot_count &&
				(has_lane ||
				 sessions_counted(engine, false).drawing == 0) ?
			chat_owner(engine) :
			slot_count;
	if (chat < slot_count)
		first_slot = chat;
	const bool ends_out_of_turn = ending < slot_count &&
				      ending != first_slot;
	if (ends_out_of_turn)
		first_slot = ending;
	memset(flight->proposed, 0, sizeof(flight->proposed));
	flight->is_pair = false;
	if (engine->is_batch) {
		memset(flight->drafts, 0, sizeof(flight->drafts));
	}
	const uint32_t decode_rows =
		has_lane ? 0 : engine->description.prefill_decode_rows;
	uint32_t prompt_count = 0;
	const uint32_t pending_prompt =
		engine->description.prefill_order != 0 || decode_rows != 0 ||
				engine->description.prefill_join_tail ==
					PREFILL_JOIN_UPPER ?
			prompt_head(engine, false, &prompt_count) :
			slot_count;
	const bool has_decoder =
		(decode_rows != 0 ||
		 engine->description.prefill_decode_every != 0) &&
		!has_lane && pending_prompt < slot_count &&
		decoding_owner(engine, slot_count, false);
	const bool slices =
		decode_rows != 0 && pending_prompt < slot_count &&
		(has_decoder || decoding_owner(engine, slot_count, true));
	const bool shares_prefill =
		slices && engine->description.prefill_decode_waiters != 0 &&
		prompt_count > 1u;
	const uint32_t round_steps = slices ? decode_round_steps(engine) : 1u;
	if (shares_prefill && engine->decode_rounds_left > round_steps)
		engine->decode_rounds_left = round_steps;
	engine->prefill_chunk_limit = engine->description.prefill_chunk_rows;
	if (slices && !shares_prefill &&
	    (engine->prefill_chunk_limit == 0 ||
	     decode_rows < engine->prefill_chunk_limit))
		engine->prefill_chunk_limit = decode_rows;
	if (engine->description.prefill_join_tail == PREFILL_JOIN_UPPER &&
	    pending_prompt < slot_count)
		engine_upper_plan(engine, engine->cursors + pending_prompt);
	/* prefill_order: the head prompt's chunk alone (prompt_head): in any turn with prefill_first, else in its own
	 * turn or a waiting prompt's (a decoding owner's turn takes a thin or BATCH step) */
	const uint32_t oldest = engine->description.prefill_order != 0 ?
					pending_prompt :
					slot_count;
	/* prefill_order_wait: after so many steps in a row of a shorter prompt, the oldest's */
	const uint32_t wait = engine->description.prefill_order_wait;
	const bool shortest = engine->description.prefill_order >=
				      PREFILL_ORDER_SHORTEST &&
			      (wait == 0 || engine->head_bypass_steps < wait);
	const uint32_t head = shortest ? prompt_head(engine, true, NULL) :
					 oldest;
	const bool head_chunks =
		head < slot_count && engine->cursors[head].status == OK &&
		!is_cancelled(engine, head) &&
		next_chunk_rows(engine, engine->cursors + head) != 0;
	/* prefill_decode_every: after so many of the head's chunk steps in a row, a step of the decoding owners
	 * first */
	const uint32_t every = engine->description.prefill_decode_every;
	const uint32_t interval = every != 0 ? every : 1u;
	const bool starts_burst = slices &&
				  engine->head_chunks_in_row >= interval;
	const bool decode_due =
		has_decoder &&
		(slices ? starts_burst || engine->decode_rounds_left != 0 :
			  every != 0 && head_chunks &&
				  engine->head_chunks_in_row >= every);
	/* Retire the pending decoder before another chunk consumes its remaining burst. */
	const bool decode_wait =
		slices && !has_decoder &&
		(starts_burst || engine->decode_rounds_left != 0);
	/* Sliced prefill without a prompt head (prefill_order 0), with or without prefill_prompt_chunks: the chunk turn
	 * goes to the next ready prompt from the chunks' own round, never to whichever prompt follows the decoder that
	 * a decode round's cursor reaches, so concurrent prompts take chunks in turn, not one whole prompt after
	 * another (owner, 4 Nov 2026: concurrent prefills are never serialised; prefill_interleave_test: the other
	 * prompt 60 of 6,000 rows behind, 4,000 to 4,392 before). Each prompt's chunks are its own rows at the same
	 * cap. */
	const bool chunk_round = slices && head == slot_count;
	if (chunk_round && !decode_due && !decode_wait)
		for (uint32_t distance = 0; distance < slot_count; distance++) {
			const uint32_t session_slot =
				(engine->chunk_next_slot + distance) %
				slot_count;
			if (prompt_chunk_ready(engine, session_slot) &&
			    !is_cancelled(engine, session_slot)) {
				first_slot = session_slot;
				break;
			}
		}
	/* A pipeline may land a flight on the head's turn. Slices supply its next prompt turn independently of that
	 * cursor; decode_due still gives the decoder its turn between chunks. */
	const bool head_turn =
		head < slot_count && !decode_due && !decode_wait &&
		(engine->description.prefill_first != 0 || slices ||
		 first_slot == head || reads_prompt(engine, first_slot));
	bool is_wide =
		!decode_due && !decode_wait &&
		(head < slot_count ?
			 head_turn && chunk_flight_taken(engine, head, flight) :
			 chunk_flight_taken(engine, first_slot, flight));
	/* prefill_first: any owner's chunk, in turn order from first_slot. A prompt's last rows (ending_prompt) go
	 * first, in its own turn too: from its slot on, every turn's chunk would be the same long prompt's */
	for (uint32_t distance = 1;
	     engine->description.prefill_first != 0 && head == slot_count &&
	     ending == slot_count && !is_wide && !decode_due && !decode_wait &&
	     distance < slot_count;
	     distance++) {
		const uint32_t session_slot =
			(first_slot + distance) % slot_count;
		is_wide = chunk_flight_taken(engine, session_slot, flight);
	}
	if (chat < slot_count) {
		engine->chat_half = false;
		if (is_wide && flight->rows[0].session_slot == chat &&
		    ++engine->chat_chunks == CHAT_TURN_PERIOD) {
			engine->chat_next_slot = (chat + 1u) % slot_count;
			engine->chat_chunks = 0;
		}
	}
	/* the chunks' round: past the chunk's owner */
	if (is_wide && chunk_round)
		engine->chunk_next_slot =
			(flight->rows[0].session_slot + 1u) % slot_count;
	engine->head_chunks_in_row = is_wide && (head < slot_count || slices) ?
					     engine->head_chunks_in_row + 1u :
					     0u;
	/* the band's round-robin (prompt_before): the turn of the head's chunk under a shortest order */
	if (is_wide && head < slot_count && shortest)
		for (uint32_t turn = 0; turn < flight->owner_count; turn++)
			engine->cursors[flight->owners[turn]].head_chunk_turn =
				++engine->head_chunk_turns;
	if (!slices)
		engine->decode_rounds_left = 0;
	else {
		if (starts_burst)
			engine->decode_rounds_left =
				shares_prefill ?
					round_steps :
					engine_burst_rounds(
						engine->description
								.prefill_decode_rounds *
							round_steps,
						engine->description
							.prefill_decode_share,
						engine->chunk_ns,
						engine->round_ns,
						&engine->share_left_ns);
		if (decode_due)
			engine->decode_rounds_left--;
	}
	if (!is_wide &&
	    (slices ||
	     (engine->is_batch &&
	      engine->description.prefill_shared_chunks != 0 && head_turn)))
		first_slot = decode_due ? engine->decode_next_slot :
			     head_turn && !head_chunks ? head :
							 first_slot;
	uint32_t row_count = 0, drawing = 0, front = 0, image_rows = 0;
	for (uint32_t turn = 0; is_wide && turn < flight->owner_count; turn++)
		row_count += flight->taken[turn];
	/* the first owner the step's make-up passed over, which keeps the cursor */
	uint32_t passed = slot_count;
	flight->owner_count = is_wide ? flight->owner_count : 0;
	const struct step_turn step = { head,	    head_turn,	 head_chunks,
					decode_due, decode_wait, has_lane };
	const bool takes_turns = !is_wide && batch_takes_turns(engine);
	bool seated[STEP_BATCH_MOST_SLOTS];
	if (takes_turns)
		batch_seats(engine, &step, first_slot, seated);
	const uint32_t users = is_wide ? 1u :
					 users_due(engine, &engine->steps,
						   engine->steps.depth);
	bool pairs = users > 1u;
	for (uint32_t distance = 0;
	     distance < slot_count && row_count < engine->most_rows && !is_wide;
	     distance++) {
		const uint32_t session_slot =
			(first_slot + distance) % slot_count;
		struct command_cursor *const cursor =
			engine->cursors + session_slot;
		const uint32_t position = cursor->position + cursor->in_flight;
		const bool is_prompt = position < command_end(&cursor->command);
		const bool waits_for_turn = session_slot == head &&
					    !head_turn && !decode_due &&
					    !decode_wait;
		bool chunk_ready = false;
		if (owner_waits(engine, session_slot, &step, &chunk_ready)) {
			/* Reserved chunks never donate a foreign row to BATCH. Other prompt rows wait unless order 3
			 * admits a short tail; cancelled/failed commands end here. Decoding owners may still share. A
			 * prompt that waits only for its turn (no decode round reserves the step), its chunk's or the
			 * prompt head's, keeps the cursor, so the next flight is that prompt's. */
			if (head == slot_count ? chunk_ready : waits_for_turn)
				passed = passed < slot_count ? passed :
							       session_slot;
			continue;
		}
		cursor->status = cursor->status == OK &&
						 !row_is_valid(engine, cursor,
							       position) ?
					 STATUS_INVALID_ARGUMENT :
					 cursor->status;
		if (cursor->status != OK ||
		    is_cancelled(engine, session_slot)) {
			if (cursor->in_flight == 0) {
				command_ended(
					engine, cursor,
					cursor->status != OK ?
						GENERATION_EVENT_FAILED :
						GENERATION_EVENT_CANCELLED);
			}
			continue;
		}
		if (takes_turns && !seated[session_slot])
			continue;
		const uint32_t flags = command_flags(cursor, position);
		const bool joins =
			pairs && drawing >= DRAWING_ROWS && drawing < users &&
			pair_joins(engine, flight, session_slot,
				   rounds_may_be_cut(engine, &engine->steps,
						     engine->steps.depth),
				   &engine->steps);
		/* passed over by the step's make-up: a pipeline's drawing row taken, or a row of another front or
		 * image kind */
		if ((!engine->is_batch && !is_prompt && engine->depth > 1 &&
		     drawing >= DRAWING_ROWS && !joins) ||
		    (row_count != 0 &&
		     (flags & (STEP_ROW_FRONT | STEP_ROW_IMAGE)) !=
			     (front | image_rows))) {
			passed = passed < slot_count ? passed : session_slot;
			continue;
		}
		front = flags & STEP_ROW_FRONT;
		image_rows = flags & STEP_ROW_IMAGE;
		if (!sampler_ready(engine, session_slot)) {
			continue;
		}
		drawing += is_prompt ? 0u : 1u;
		pairs = pairs && (joins || pair_round_planned(engine, flight, 0,
							      session_slot));
		flight->is_pair = joins;
		if (takes_turns)
			engine->batch_seated_at[session_slot] =
				engine->batch_steps;
		flight->owners[flight->owner_count++] = session_slot;
		taken[session_slot] = 1;
		row_count++;
		engine->next_slot = passed < slot_count ?
					    passed :
					    (session_slot + 1) % slot_count;
		/* Only the scheduled round advances its own cursor. */
		if (slices && decode_due && !is_prompt)
			engine->decode_next_slot = engine->next_slot;
	}
	/* the rows left: more prompt rows of the owners still reading their prompt */
	for (uint32_t turn = 0; turn < flight->owner_count &&
				row_count < engine->most_rows && !is_wide;
	     turn++) {
		const struct command_cursor *const cursor =
			engine->cursors + flight->owners[turn];
		uint32_t *const own = &taken[flight->owners[turn]];
		const uint32_t next = cursor->position + cursor->in_flight;
		const uint32_t limit =
			engine_prompt_batch_limit(engine, cursor);
		while (row_count < limit &&
		       next + *own <
			       images_bound(cursor,
					    command_end(&cursor->command)) &&
		       (next >= cursor->front_tail_end ||
			next + *own < cursor->front_tail_end) &&
		       (command_flags(cursor, next + *own) & STEP_ROW_FRONT) ==
			       front &&
		       (command_flags(cursor, next + *own) & STEP_ROW_IMAGE) ==
			       image_rows &&
		       row_is_valid(engine, cursor, next + *own)) {
			(*own)++;
			row_count++;
		}
	}
	if (ends_out_of_turn)
		engine->next_slot = turn_slot;
	if (row_count == 0) {
		return false;
	}
	if (!ends_out_of_turn)
		images_turn_kept(
			engine, turn_slot,
			flight->owners[is_wide ? 0u : flight->owner_count - 1u],
			passed);
	if (head < slot_count &&
	    (is_wide ||
	     taken[head] !=
		     0)) /* the head's step: prefill_order_wait's count */
		engine->head_bypass_steps =
			head == oldest ? 0 : engine->head_bypass_steps + 1u;
	flight_submitted(engine, queue, flight, row_count, is_wide);
	if (has_prompt_rows(engine, flight))
		next_chunk_named(engine, queue->driver);
	return true;
}

/* Whether round is what the target's draws make of the DRAFTS row anchor of a landed flight: its session, the accepted
 * prefix, the token behind it and as many proposals as the row asked for. */
static bool round_is_right(const struct inference_engine *engine,
			   const struct flight *flight, uint32_t anchor,
			   const struct step_round *round)
{
	const struct step_row_record *const row = &flight->rows[anchor];
	const uint32_t asked = STEP_ROW_DRAFT_POSITIONS(row->flags);
	uint32_t emitted = 1;
	while (anchor + emitted < flight->row_count &&
	       flight->rows[anchor + emitted].session_slot ==
		       row->session_slot &&
	       (flight->rows[anchor + emitted].flags & STEP_ROW_PROPOSED) !=
		       0 &&
	       !token_ends_generation(
		       engine, (uint32_t)engine->results[anchor + emitted - 1u]
				       .token_id) &&
	       engine->results[anchor + emitted - 1u].token_id ==
		       flight->rows[anchor + emitted].token_id)
		emitted++;
	return round->session_slot == row->session_slot &&
	       round->emitted_count == emitted &&
	       round->anchor_position == row->position + (int32_t)emitted &&
	       round->anchor_token ==
		       engine->results[anchor + emitted - 1u].token_id &&
	       round->proposal_count ==
		       (asked != 0 ? asked : engine->draft_positions);
}

/* The draft behind a round ran to its last position. */
static void round_reached(struct inference_engine *engine,
			  const struct step_round *round)
{
	const struct step_row_record last = {
		round->anchor_position + (int32_t)round->proposal_count - 1, 0,
		round->session_slot, 0
	};
	rows_reached(engine, &last, 1);
}

/* The target's draws decide the accepted prefix before any owner publishes a token. The device merely reports that
 * same decision and uses it to build the next draft; malformed metadata fails the whole flight. */
MUST_CHECK static result_status round_checked(struct inference_engine *engine,
					      const struct step_driver *driver,
					      const struct flight *flight,
					      struct step_round *round_out)
{
	for (uint32_t anchor = 0; anchor < flight->row_count; anchor++) {
		if ((flight->rows[anchor].flags & STEP_ROW_DRAFTS) == 0)
			continue;
		const result_status status = step_round_take(driver, round_out);
		if (status != OK)
			return status;
		if (!round_is_right(engine, flight, anchor, round_out))
			return STATUS_DEVICE_ERROR;
		round_reached(engine, round_out);
		return OK;
	}
	return OK;
}

/* A BATCH step's rounds and a pair's: the driver has validated every device result before host history commits.
 * Copy every active round before any owner publishes reached rows, statistics, checkpoints or events. */
MUST_CHECK static result_status rounds_checked(struct inference_engine *engine,
					       const struct step_driver *driver,
					       struct flight *flight)
{
	struct step_round pending[STEP_BATCH_MOST_SLOTS] = { 0 };
	if (flight->owner_count > STEP_BATCH_MOST_SLOTS)
		return STATUS_DEVICE_ERROR;
	for (uint32_t turn = 0, row = 0; turn < flight->owner_count; turn++) {
		const uint32_t slot = flight->owners[turn];
		row += flight->taken[turn];
		const uint32_t anchor = row - 1u - flight->proposed[turn];
		pending[turn].session_slot = STEP_NO_SESSION;
		if ((flight->rows[anchor].flags & STEP_ROW_DRAFTS) == 0)
			continue;
		const result_status status = step_round_take_for_session(
			driver, slot, &pending[turn]);
		if (status != OK)
			return status;
		if (!round_is_right(engine, flight, anchor, &pending[turn]))
			return STATUS_DEVICE_ERROR;
	}
	memcpy(flight->rounds, pending, sizeof(pending));
	return OK;
}

static void drafted_rows_reached(struct inference_engine *engine,
				 const struct flight *flight)
{
	for (uint32_t turn = 0; turn < flight->owner_count; turn++)
		if (flight->rounds[turn].session_slot != STEP_NO_SESSION)
			round_reached(engine, &flight->rounds[turn]);
}

/* draft_learned_acceptance: a reached device draft's outcome joins its cell (sampling mode, position, confidence bin),
 * whose acceptance becomes (matched + the prior's of ACCEPTANCE_PRIOR_REACHED outcomes) / (reached + those), per
 * thousand, rounded; a cell holding ACCEPTANCE_HALVED_REACHED reached drafts halves its counts (it follows the
 * text). */
static void acceptance_learned(struct inference_engine *engine, uint32_t mode,
			       uint32_t position, uint32_t bin, bool matched)
{
	if (position >= DRAFT_CALIBRATION_POSITIONS ||
	    bin >= DRAFT_CONFIDENCE_BINS)
		return;
	uint32_t *const reached = &engine->learned_reached[mode][position][bin];
	uint32_t *const hits = &engine->learned_matched[mode][position][bin];
	*reached += 1u;
	*hits += matched ? 1u : 0u;
	if (*reached >= ACCEPTANCE_HALVED_REACHED) {
		*reached /= ACCEPTANCE_HALVING;
		*hits /= ACCEPTANCE_HALVING;
	}
	const uint64_t weight = (uint64_t)*reached + ACCEPTANCE_PRIOR_REACHED;
	engine->draft_policy.acceptance[mode][position][bin] =
		(uint32_t)(((uint64_t)*hits * DRAFT_PROBABILITY_SCALE +
			    (uint64_t)engine->acceptance_prior[mode][position]
							      [bin] *
				    ACCEPTANCE_PRIOR_REACHED +
			    weight / ROUNDING_HALVES) /
			   weight);
}

/* Only the reached prefix supplies conditional acceptance observations. Target draws after a rejection were
 * conditioned on rejected history and cannot label the remaining draft proposals. A round in several steps counts
 * with its first one, and each step judges its own drafts and the one the next step (next_step, NULL: none) begins
 * with. */
static void round_statistics(struct inference_engine *engine,
			     struct command_cursor *cursor,
			     const struct flight *flight,
			     const struct flight *next_step, uint32_t anchor,
			     uint32_t proposed, const struct step_round *next)
{
	const uint32_t drafted = flight->drafted,
		       judged = proposed + (next_step != NULL ? 1u : 0u),
		       depth = drafted != 0	 ? 0u :
			       next_step != NULL ? flight->round_depth :
						   proposed;
	bool reached = true;
	const uint32_t mode = cursor->command.sampler_temperature > 0.0f ? 1u :
									   0u;
	struct draft_statistics *const statistics = &cursor->statistics;
	statistics->drawing_rounds += drafted == 0 ? 1u : 0u;
	statistics->depth_rounds[depth] += drafted == 0 ? 1u : 0u;
	if (cursor->device_draft_opportunity) {
		if (depth != 0 && cursor->draft_source == DRAFT_DEVICE) {
			cursor->rounds_since_device_draft = 0;
		} else if (cursor->rounds_since_device_draft <
			   engine->draft_policy.probe_rounds) {
			cursor->rounds_since_device_draft++;
		}
		cursor->device_draft_opportunity = false;
	}
	if (judged != 0) {
		cursor->live_probes +=
			cursor->live_probe_planned && depth != 0 &&
					cursor->draft_source == DRAFT_DEVICE ?
				1u :
				0u;
		struct draft_source_statistics *const source =
			&statistics->source[cursor->draft_source];
		source->rounds += depth != 0 ? 1u : 0u;
		if ((engine->description.draft_session_acceptance ==
			     SESSION_RESIDUAL_MODE ||
		     engine->description.draft_session_acceptance ==
			     SESSION_COST_MODE) &&
		    cursor->draft_source == DRAFT_DEVICE &&
		    depth == draft_block_of(engine, cursor)) {
			cursor->session_had_full_round = true;
			cursor->session_last_full_round = source->rounds;
		}
		for (uint32_t position = 0; position < depth; position++) {
			source->proposed[position]++;
			if (cursor->draft_source == DRAFT_DEVICE)
				statistics
					->confidence[mode][position]
						    [draft_confidence_bin(
							    cursor->draft_round.confidence_logits
								    [position])]
					.verified++;
		}
		for (uint32_t index = 0; index < judged; index++) {
			const uint32_t position = drafted + index;
			const int32_t drawn =
				engine->results[anchor + index].token_id;
			const bool matched =
				reached &&
				!token_ends_generation(engine,
						       (uint32_t)drawn) &&
				drawn == (index < proposed ?
						  flight->rows[anchor + index +
							       1u]
							  .token_id :
						  next_step->rows[0].token_id);
			source->reached[position] += reached ? 1u : 0u;
			source->accepted[position] += matched ? 1u : 0u;
			if (cursor->draft_source == DRAFT_DEVICE) {
				const uint32_t bin = draft_confidence_bin(
					cursor->draft_round
						.confidence_logits[position]);
				struct draft_outcomes *const outcome =
					&statistics->confidence[mode][position]
							       [bin];
				outcome->reached += reached ? 1u : 0u;
				outcome->matched += matched ? 1u : 0u;
				if (reached &&
				    engine->description
						    .draft_session_acceptance !=
					    0)
					session_draft_seen(engine, cursor, mode,
							   position, bin,
							   matched);
				if (reached &&
				    engine->description
						    .draft_learned_acceptance !=
					    0)
					acceptance_learned(engine, mode,
							   position, bin,
							   matched);
			}
			reached = matched;
		}
		/* draft_session_acceptance 4 to 11: a round whose verified drafts all matched also checks its first
		 * unverified draft against the target's draw after them (the bonus token): the drafts the policy cuts
		 * are seen too, not only the ones it verifies (4: the shift's samples would else lack every cut draft;
		 * 5: the rate would else count the confident drafts alone; gsl10c: prose reached the full depth too) */
		const struct step_round *const round = &cursor->draft_round;
		const uint32_t behind = drafted + judged;
		if (reached && next_step == NULL &&
		    cursor->draft_source == DRAFT_DEVICE &&
		    (engine->description.draft_session_acceptance ==
			     SESSION_HINDSIGHT_MODE ||
		     engine->description.draft_session_acceptance ==
			     SESSION_FULL_MODE ||
		     engine->description.draft_session_acceptance ==
			     SESSION_POSITION_MODE ||
		     engine->description.draft_session_acceptance ==
			     SESSION_SCOUT_MODE ||
		     engine->description.draft_session_acceptance ==
			     SESSION_SECOND_MODE ||
		     engine->description.draft_session_acceptance ==
			     SESSION_NATURAL_MODE ||
		     (engine->description.draft_session_acceptance ==
			      SESSION_RESIDUAL_MODE ||
		      engine->description.draft_session_acceptance ==
			      SESSION_COST_MODE)) &&
		    behind < round->proposal_count &&
		    behind < DRAFT_CALIBRATION_POSITIONS) {
			const int32_t drawn =
				engine->results[anchor + judged].token_id;
			session_draft_seen(
				engine, cursor, mode, behind,
				draft_confidence_bin(
					round->confidence_logits[behind]),
				!token_ends_generation(engine,
						       (uint32_t)drawn) &&
					drawn == round->proposals[behind]);
		}
		if (cursor->draft_source == DRAFT_DEVICE &&
		    (engine->description.draft_session_acceptance ==
			     SESSION_SHIFT_MODE ||
		     engine->description.draft_session_acceptance ==
			     SESSION_HINDSIGHT_MODE))
			session_shift_update(cursor);
		if (cursor->draft_source == DRAFT_DEVICE &&
		    engine->description.draft_session_acceptance ==
			    SESSION_PLATT_MODE)
			session_platt_update(cursor);
		if (cursor->draft_source == DRAFT_DEVICE &&
		    (engine->description.draft_session_acceptance ==
			     SESSION_SCOUT_MODE ||
		     engine->description.draft_session_acceptance ==
			     SESSION_SECOND_MODE ||
		     engine->description.draft_session_acceptance ==
			     SESSION_NATURAL_MODE ||
		     (engine->description.draft_session_acceptance ==
			      SESSION_RESIDUAL_MODE ||
		      engine->description.draft_session_acceptance ==
			      SESSION_COST_MODE)))
			session_full_update(engine, cursor);
#if TIMING_HOOKS_ENABLED
		if (engine->description.draft_trace != 0 &&
		    cursor->draft_source == DRAFT_DEVICE) {
			(void)fprintf(stderr,
				      "draft selector slot=%u round=%" PRIu64
				      " depth=%u full=%u positions",
				      cursor->command.session_slot,
				      source->rounds, depth,
				      (unsigned int)cursor->session_full_depth);
			for (uint32_t position = 0;
			     position < engine->draft_positions; position++)
				(void)fprintf(
					stderr, " %.3f/%.3f@%.9g",
					cursor->session_position_hits[position],
					cursor->session_position_reached
						[position],
					(double)(position < round->proposal_count ?
							 round->confidence_logits
								 [position] :
							 0.0f));
			(void)fputc('\n', stderr);
		}
#endif
	}
	/* a round that goes on takes its next step's drafts, not this one's */
	if (next->session_slot == cursor->command.session_slot &&
	    (next_step == NULL || !reached)) {
		for (uint32_t position = 0; position < next->proposal_count;
		     position++) {
			const uint32_t bin = draft_confidence_bin(
				next->confidence_logits[position]);
			statistics->confidence[mode][position][bin].produced++;
			cursor->draft_confidence[position] =
				next->confidence_logits[position];
		}
		cursor->has_draft_confidence = next->proposal_count != 0 ||
					       cursor->has_draft_confidence;
	}
}

uint32_t engine_burst_rounds(uint32_t rounds, uint32_t share, uint64_t chunk_ns,
			     uint64_t round_ns, uint64_t *left_ns)
{
	const uint64_t least = rounds == 0 ? 1u :
			       rounds < PREFILL_DECODE_MOST_ROUNDS ?
					     rounds :
					     PREFILL_DECODE_MOST_ROUNDS;
	/* share = rounds / (chunk + rounds), so the rounds' time is share / (PERCENT - share) of the chunk's */
	const uint64_t time =
		share < PERCENT ?
			chunk_ns * share / (PERCENT - share) + *left_ns :
			0u;
	const uint64_t fitting = share >= PERCENT ? PREFILL_DECODE_MOST_ROUNDS :
				 round_ns != 0	  ? time / round_ns :
						    0u;
	const bool is_shared = fitting >= least &&
			       fitting < PREFILL_DECODE_MOST_ROUNDS;
	*left_ns = is_shared ? time - fitting * round_ns : 0u;
	return (uint32_t)(is_shared	  ? fitting :
			  fitting < least ? least :
					    PREFILL_DECODE_MOST_ROUNDS);
}

/* prefill_decode_share: the time a landed step took for itself, a chunk's or a decode round's. Beside a decode lane a
 * chunk's time is the prompts' queue's own, and while a decoder is on the lane the prompts' queue holds its next step
 * for share percent of the chunk and the pause together, with one step of its own in flight (flights_advanced), so that
 * the pause leaves the cards to the lane. */
static void step_time_kept(struct inference_engine *engine,
			   const struct flight_queue *queue,
			   const struct flight *flight)
{
	const uint64_t now = engine_now_ns();
	if (engine->lane.driver != NULL) {
		const uint32_t share = engine->description.prefill_decode_share;
		const uint64_t from = flight->submitted_ns >
						      engine->steps_landed_ns ?
					      flight->submitted_ns :
					      engine->steps_landed_ns;
		if (queue == &engine->steps &&
		    flight->row_count >= STEP_WIDE_LEAST_ROWS &&
		    engine->lane.count != 0 && share < PERCENT && now > from)
			engine->lane_pause_until_ns =
				now + (now - from) * share / (PERCENT - share);
		engine->steps_landed_ns =
			queue == &engine->steps ? now : engine->steps_landed_ns;
		return;
	}
	const uint64_t from = flight->submitted_ns > engine->landed_ns ?
				      flight->submitted_ns :
				      engine->landed_ns;
	const uint64_t time = now > from ? now - from : 0u;
	if (flight->row_count >= STEP_WIDE_LEAST_ROWS)
		engine->chunk_ns = time;
	else if ((flight->rows[0].flags & STEP_ROW_LOGITS) != 0)
		engine->round_ns =
			engine->round_ns == 0 ?
				time :
				engine->round_ns -
					engine->round_ns / ROUND_MEAN_STEPS +
					time / ROUND_MEAN_STEPS;
	engine->landed_ns = now;
}

/* The first chunk has won its ordinary turn. Test the rest against that same plan,
 * including its tail and the decoder's current cap. Never splice pieces across a cut.
 * A later change of cap governs turns, not the shape of an already started front. */
static bool front_turn(struct inference_engine *engine,
		       const struct flight *flight, bool *refresh)
{
	struct step_front *const front = engine->front;
	const uint32_t slot = flight->owners[0];
	if (front->stage)
		return front_pending(engine, slot);
	const struct command_cursor *const cursor = engine->cursors + slot;
	const uint32_t width = front->program.wide->row_count;
	const uint32_t first = cursor->position;
	if (flight->owner_count != 1u || flight->row_count != width ||
	    flight->rows[0].flags != STEP_ROW_FRONT)
		return false;
	const uint32_t count = front_rows_at(engine, slot, first);
	if (!count)
		return false;
	const bool moved = count == STEP_FRONT_MOVED_ROWS &&
			   front->program.moved_front;
	const uint32_t input = count + (moved ? EXACT_PLAN_GRANULE : 0u);
	for (uint32_t row = width; row < input; row++)
		if (!row_is_valid(engine, cursor, first + row))
			return false;
	*refresh = moved || front->admission != cursor->admitted ||
		   first == 0 || front->rows[0].session_slot != slot ||
		   (uint32_t)front->rows[0].position + front->count != first ||
		   first == cursor->command.kept_token_count;
	front->admission = cursor->admitted;
	front->count = count;
	chunk_rows_fill(engine, PROGRAM_WIDE, slot, first, input, front->rows);
	for (uint32_t row = count; row < input; row++)
		front->rows[row].flags = STEP_ROW_FRONT;
	/* A forecast is immutable prompt data only. It never advances the
     * cursor or grants a future turn. Admission is checked again then. */
	front->lookahead = 0;
	if (front->transfers && !moved) {
		const uint32_t next = first + count;
		const uint32_t length = front_rows_at(engine, slot, next);
		/* A shifted front refreshes the boundary tiles and stages a
		 * padded granule. Its 3840 live rows alone are not a forecast. */
		if (front->program.moved_front &&
		    length == STEP_FRONT_MOVED_ROWS)
			return true;
		for (uint32_t row = 0; row < length; row++)
			if (!row_is_valid(engine, cursor, next + row))
				return true;
		if (length) {
			chunk_rows_fill(engine, PROGRAM_WIDE, slot, next,
					length, front->rows + count);
			front->lookahead = length;
		}
	}
	return true;
}

/* A stage is one non-drawing chunk turn. Its actual elapsed time prices the next
 * burst. The whole front retires together after its final state handback. */
static void front_landed(struct inference_engine *engine,
			 struct flight_queue *queue,
			 const struct flight *flight, bool refresh)
{
	struct step_front *const front = engine->front;
	struct command_cursor *const cursor =
		engine->cursors + flight->owners[0];
	const result_status status = step_front_run(queue->driver, refresh);
	queue->first = (queue->first + 1u) % queue->depth;
	queue->count--;
	queue->is_barred = false;
	cursor->in_flight -= flight->taken[0];
	if (status != OK) {
		cursor->status = status;
		engine_driver_failed(engine, status);
		return;
	}
	if (engine->description.prefill_decode_share)
		step_time_kept(engine, queue, flight);
	if (!front->stage) {
		rows_run(engine, front->rows, front->count);
		engine_live_step(engine, front->rows, front->count,
				 flight->submitted_ns);
		cursor->position += front->count;
	} else {
		/* Count the completed WIDE turn and its duration, with no new tokens yet. */
		engine_live_step(engine, front->rows, 0, flight->submitted_ns);
	}
}

/* The oldest flight back: the whole batch is checked before any token is published (no successful row retires
 * shared failed work), then each owner's rows join its position and the owner of a row with logits takes its token:
 * a verifier, its anchor's draw and, while each draw is the proposal of the row behind it and no end token, that
 * row's draw too (keyed match), each a token as a step of one row gives it, its row joining the position; then the
 * driver's history of it is cut back to its position. Owners of a failed step fail, and those of any step once the
 * engine has failed; they end once nothing of theirs is in flight. */
void engine_flight_landed(struct inference_engine *engine,
			  struct flight_queue *queue)
{
	/* read before any final event: once that is queued a forced submit may write it */
	const struct engine_forced_continuation *const forced = engine->forced;
	struct step_round round = { .session_slot = STEP_NO_SESSION };
	struct step_row_result *const results = engine->results;
	memset(results, 0, engine->row_capacity * sizeof(*results));
	struct flight *const flight = &queue->flights[queue->first];
	bool refresh = false;
	if (engine->front && queue == &engine->steps && engine->depth == 1u &&
	    front_turn(engine, flight, &refresh)) {
		front_landed(engine, queue, flight, refresh);
		return;
	}
	result_status status =
		engine->depth > 1 ? step_finish(queue->driver, results) :
				    step_run_entry(queue->driver, flight->rows,
						   flight->row_count, results);
#if TIMING_HOOKS_ENABLED && !CHECKING_HOOKS_ENABLED
	LOG_WARNING_ENTRY("records_round rows=%" PRIu32 " elapsed_ns=%" PRIu64,
			  flight->row_count,
			  engine_now_ns() - flight->submitted_ns);
#endif
	if (status == OK && !engine->is_batch) {
		engine_live_step(engine, flight->rows, flight->row_count,
				 flight->submitted_ns);
	}
	queue->first = (queue->first + 1u) % queue->depth;
	queue->count--;
	queue->is_barred = queue->count != 0 && queue->is_barred;
	/* behind a failure on the other queue its owners fail as well (front_end_seam.h) */
	(void)pthread_mutex_lock(&engine->lock);
	status = status == OK ? engine->failure : status;
	(void)pthread_mutex_unlock(&engine->lock);
	if (status == OK && engine->depth == 1 && !engine->is_batch) {
		rows_run(engine, flight->rows, flight->row_count);
	}
	for (uint32_t row = 0; row < flight->row_count && status == OK; row++) {
		const bool draws =
			(flight->rows[row].flags & STEP_ROW_LOGITS) != 0;
		if (draws ? !drawn_is_sound(engine, &flight->rows[row],
					    &results[row]) :
			    results[row].token_id != STEP_NO_TOKEN) {
			status = STATUS_DEVICE_ERROR;
		}
	}
	const bool by_owner = engine->is_batch || flight->is_pair;
	status = status == OK ?
			 (by_owner ? rounds_checked(engine, queue->driver,
						    flight) :
				     round_checked(engine, queue->driver,
						   flight, &round)) :
			 status;
	if (status == OK && engine->is_batch)
		rows_run(engine, flight->rows, flight->row_count);
	if (status == OK && by_owner)
		drafted_rows_reached(engine, flight);
	if (status == OK && engine->is_batch) {
		engine_live_step(engine, flight->rows, flight->row_count,
				 flight->submitted_ns);
		const uint64_t now = engine_now_ns();
		if (flight->submitted_ns != 0 && now > flight->submitted_ns)
			batch_step_measured(engine, flight,
					    now - flight->submitted_ns);
	}
	if (status != OK) {
		engine_driver_failed(engine, status);
	}
	if (status == OK && engine->description.prefill_decode_share != 0)
		step_time_kept(engine, queue, flight);
	if (flight->is_void) {
		struct command_cursor *const cursor =
			engine->cursors + flight->owners[0];
		cursor->void_steps--;
		cursor->status = cursor->status == OK ? status : cursor->status;
		if (cursor->final_kind != GENERATION_EVENT_TOKEN)
			command_ended(engine, cursor, cursor->final_kind);
		return;
	}
	/* A checkpoint that did not ride on its step: the barrier made this flight the last in flight. */
	for (uint32_t turn = 0, row = 0;
	     turn < flight->owner_count && status == OK; turn++) {
		const struct command_cursor *const cursor =
			engine->cursors + flight->owners[turn];
		row += flight->taken[turn];
		if (checkpoint_due(engine, cursor,
				   (uint32_t)flight->rows[row - 1u].position +
					   1u)) {
			status = prompt_checkpoint(engine, cursor,
						   flight->saves_checkpoints);
		}
	}
	engine->checkpoint_barrier = engine->steps.count != 0 &&
				     engine->checkpoint_barrier;
	if (status != OK) {
		engine_driver_failed(engine, status);
	}
	for (uint32_t turn = 0, row = 0; turn < flight->owner_count; turn++) {
		struct command_cursor *const cursor =
			engine->cursors + flight->owners[turn];
		const uint32_t limit = cursor->command.generated_token_limit;
		const uint32_t proposed = flight->proposed[turn];
		cursor->runs_again = false;
		const struct step_round *const owner_round =
			by_owner ? &flight->rounds[turn] : &round;
		row += flight->taken[turn];
		cursor->in_flight -= flight->taken[turn];
		/* an owner's row with logits is its last in flight but for a round's later steps */
		cursor->awaits_token = flight->goes_on;
		cursor->status = cursor->status == OK ? status : cursor->status;
		if (cursor->status != OK || !cursor->is_ready ||
		    row - 1u >= engine->row_capacity) {
			continue;
		}
		const uint32_t anchor_row = row - 1u - proposed;
		const bool draws =
			(flight->rows[anchor_row].flags & STEP_ROW_LOGITS) != 0;
		if (draws && forced == NULL) {
			round_statistics(engine, cursor, flight,
					 flight->goes_on ?
						 &queue->flights[queue->first] :
						 NULL,
					 anchor_row, proposed, owner_round);
		}
		cursor->position += flight->taken[turn] - proposed;
		uint32_t kind =
			cursor->position >= command_end(&cursor->command) &&
					limit == 0 ?
				GENERATION_EVENT_FINISHED_AT_LIMIT :
				GENERATION_EVENT_TOKEN;
		bool goes_on =
			kind == GENERATION_EVENT_TOKEN &&
			(flight->rows[anchor_row].flags & STEP_ROW_LOGITS) != 0;
		uint32_t accepted = 0;
		/* the cards' next draft stands on the tokens they drew */
		bool is_replaced = false;
		for (uint32_t index = 0; goes_on; index++) {
			struct step_row_result *const drawn =
				&results[anchor_row + index];
			cursor->position += index != 0 ? 1u : 0u;
			cursor->token_id = controlled_token(
				engine, cursor, (uint32_t)drawn->token_id);
			if (cursor->status == OK &&
			    !engine_constraint_takes(
				    cursor, engine->description.end_token_id,
				    &cursor->token_id)) {
				is_replaced = true;
				/* two slabs leave the second one's logits alone */
				if (queue->count != 0 ||
				    (flight->is_pair &&
				     flight->row_count > LINEAR_MAXIMUM_ROWS) ||
				    (engine->description.row_logits_on_flag &&
				     (flight->rows[anchor_row].flags &
				      STEP_ROW_WHOLE) == 0)) {
					engine_constraint_set_back(
						cursor,
						&flight->rows[anchor_row +
							      index]);
					break;
				}
				cursor->status = engine_constraint_redrawn(
					engine, cursor, queue == &engine->lane,
					anchor_row + index,
					flight->rows[anchor_row + index]
						.position,
					drawn);
				cursor->token_id = (uint32_t)drawn->token_id;
			}
			if (cursor->status != OK) {
				kind = GENERATION_EVENT_FAILED;
				break;
			}
			is_replaced = is_replaced ||
				      cursor->token_id !=
					      (uint32_t)drawn->token_id;
			cursor->generated++;
			if (!engine_event_queued(
				    engine, flight->owners[turn],
				    (struct generation_event){
					    cursor->command.request_tag,
					    GENERATION_EVENT_TOKEN,
					    cursor->token_id,
					    cursor->position + 1, OK,
					    cursor->token_id ==
							    (uint32_t)drawn
								    ->token_id ?
						    drawn->logit :
						    0.0f },
				    0)) {
				cursor->is_ready = false; /* the engine ends */
				break;
			}
			kind = token_ends_generation(engine, cursor->token_id) ?
				       GENERATION_EVENT_FINISHED_AT_END_TOKEN :
			       cursor->generated == limit ||
					       cursor->position ==
						       held_limit(engine) ?
				       GENERATION_EVENT_FINISHED_AT_LIMIT :
				       GENERATION_EVENT_TOKEN;
			goes_on = kind == GENERATION_EVENT_TOKEN &&
				  index < proposed &&
				  (forced != NULL ||
				   (int32_t)cursor->token_id ==
					   flight->rows[anchor_row + index + 1u]
						   .token_id);
			accepted += goes_on ? 1u : 0u;
		}
		if (!cursor->is_ready) {
			continue;
		}
		/* the round goes on with its next step, or that step and those behind it are void */
		const bool holds =
			flight->goes_on && kind == GENERATION_EVENT_TOKEN &&
			accepted == proposed && !is_replaced &&
			(int32_t)cursor->token_id ==
				queue->flights[queue->first].rows[0].token_id;
		if (flight->goes_on && !holds) {
			round_voided(engine, queue, flight->owners[turn]);
			cursor->awaits_token = false;
		}
		accepted += holds ? 1u : 0u;
		if (!holds)
			cursor->draft_round =
				owner_round->session_slot ==
							flight->owners[turn] &&
						!is_replaced ?
					*owner_round :
					(struct step_round){ 0 };
		if ((proposed != 0 || flight->drafted != 0 ||
		     flight->goes_on) &&
		    forced == NULL) {
			const uint32_t doubled = cursor->depth + cursor->depth;
			const uint32_t depth =
				flight->drafted != 0 ? 0u :
				flight->goes_on	     ? flight->round_depth :
						       proposed;
			cursor->rounds += flight->drafted == 0 ? 1u : 0u;
			cursor->proposals += depth;
			cursor->accepted += accepted;
			if (engine->draft_positions == 0 ||
			    engine->draft_policy.depth_policy ==
				    DRAFT_DEPTH_ADAPTIVE) {
				cursor->depth =
					accepted + accepted < proposed ?
						1u :
					accepted < proposed ?
						accepted + 1u :
					doubled < engine->description
								.speculative_depth ?
						doubled :
						engine->description
							.speculative_depth;
				cursor->cooldown =
					accepted + accepted < proposed ?
						SERVING_DRAFT_COOLDOWN :
						0;
			}
			COUNTER_ADD(speculative_rounds,
				    flight->drafted == 0 ? 1u : 0u);
			COUNTER_ADD(speculative_proposals, depth);
			COUNTER_ADD(speculative_accepted, accepted);
		}
		const result_status cut =
			holds || (proposed == 0 && !flight->goes_on &&
				  !cursor->runs_again) ?
				OK :
				step_history_truncate(queue->driver,
						      flight->owners[turn],
						      cursor->position,
						      flight->goes_on);
		if (cut != OK) {
			cursor->status = cut;
			engine_driver_failed(engine, cut);
			kind = GENERATION_EVENT_FAILED;
		}
		if (forced != NULL && draws &&
		    kind != GENERATION_EVENT_FAILED) {
			cursor->status = forced->rows_landed(
				forced->context, flight->rows, results,
				flight->row_count, anchor_row, accepted + 1u);
			kind = cursor->status == OK ? kind :
						      GENERATION_EVENT_FAILED;
		}
		if (kind != GENERATION_EVENT_TOKEN) {
			command_ended(engine, cursor, kind);
		}
	}
}

/* A step takes off while one may and an owner takes a row, the decode lane's first (lane_takes_decoders), else the
 * oldest in flight lands: of the two queues the one that ends first. A prompt end's barrier, where its checkpoint does
 * not ride on the step (step_checkpoint_rides), holds the prompts' queue alone: the copy reads the session of the step
 * that landed, on cards whose lane touches no row of it. A constrained row's holds its own queue (is_barred): each has
 * its own logits. is_draining: no step of the prompts' queue takes off. */
static void flights_advanced(struct inference_engine *engine,
			     uint32_t first_slot, bool is_draining)
{
	struct flight_queue *const steps = &engine->steps, *const lane =
								   &engine->lane;
	/* beside a decoder on the lane, a share's pause needs the prompts' queue's one step landed */
	const uint32_t steps_depth =
		lane->count != 0 &&
				engine->description.prefill_decode_share != 0u ?
			1u :
			steps->depth;
	if ((!lane->is_barred && lane->count < lane_most_steps(engine) &&
	     lane_takes_decoders(engine) && lane_flight_taken_off(engine)) ||
	    (!is_draining && !engine->checkpoint_barrier && !steps->is_barred &&
	     steps->count < steps_depth &&
	     (lane->count == 0 ||
	      engine_now_ns() >= engine->lane_pause_until_ns) &&
	     flight_taken_off(engine, first_slot))) {
		return;
	}
	if (engine_has_flights(engine))
		engine_next_landed(engine);
}

void engine_next_landed(struct inference_engine *engine)
{
	struct flight_queue *const steps = &engine->steps, *const lane =
								   &engine->lane;
	engine_flight_landed(engine,
			     lane->count == 0  ? steps :
			     steps->count == 0 ? lane :
			     step_landing_wait(steps->driver) == lane->driver ?
						 lane :
						 steps);
}

void engine_steps_draining(struct inference_engine *engine)
{
	flights_advanced(engine, 0, true);
}

/* engine_idle_call's condition, on the monotonic clock its deadlines read */
static bool idle_wake_made(struct inference_engine *engine)
{
	pthread_condattr_t monotonic;
	if (pthread_condattr_init(&monotonic) != 0)
		return false;
	const bool is_made =
		pthread_condattr_setclock(&monotonic, CLOCK_MONOTONIC) == 0 &&
		pthread_cond_init(&engine->idle_wake, &monotonic) == 0;
	(void)pthread_condattr_destroy(&monotonic);
	return is_made;
}

/* A prompt's images ready, as far as its window holds them: its steps go on. */
static void images_ready(struct inference_engine *engine,
			 struct command_cursor *cursor)
{
	cursor->images_end = window_rows_end(engine, cursor);
	cursor->images_pending = false;
}

/* A command that ends while its images are pending, none of its steps in flight */
static void images_ended(struct inference_engine *engine,
			 struct command_cursor *cursor)
{
	step_images_cancel(engine->driver, cursor->command.session_slot);
	command_finished(engine, cursor,
			 cursor->status != OK ? GENERATION_EVENT_FAILED :
						GENERATION_EVENT_CANCELLED);
}

/* On image queues (step_images_attach_queued) images take no turn of the steps and wait for none but their own
 * prompt's: every prompt that waits for images has them looked after here, one image queued at a time, the prompts in
 * turn. True: one still waits. */
static bool queued_images_advanced(struct inference_engine *engine)
{
	const uint32_t slot_count = engine->description.session_slot_count,
		       first = engine->next_image_slot;
	bool waits = false;
	for (uint32_t distance = 0; distance < slot_count; distance++) {
		const uint32_t slot = (first + distance) % slot_count;
		struct command_cursor *const cursor = engine->cursors + slot;
		if (!cursor->is_ready || !cursor->images_pending)
			continue;
		waits = true;
		if (cursor->in_flight != 0 || cursor->void_steps != 0)
			continue; /* they read the window */
		(void)pthread_mutex_lock(&engine->lock);
		cursor->status = engine->failure != OK ? engine->failure :
							 cursor->status;
		(void)pthread_mutex_unlock(&engine->lock);
		if (cursor->status != OK || is_cancelled(engine, slot)) {
			images_ended(engine, cursor);
			continue;
		}
		bool finished = false;
		result_status status =
			cursor->images_started ?
				OK :
				step_images_begin(engine->driver, slot,
						  cursor->command.images);
		cursor->images_started = cursor->images_started || status == OK;
		if (status == OK)
			status = step_images_advance(engine->driver, slot,
						     cursor->position,
						     &finished);
		if (status == OK && finished)
			images_ready(engine, cursor);
		else if (status == OK)
			engine->next_image_slot = (slot + 1u) % slot_count;
		else if (status != STATUS_BUSY_VALUE)
			image_refused(engine, cursor, status);
	}
	return waits;
}

#if CHECKING_HOOKS_ENABLED
void (*engine_sleep_seam)(struct inference_engine *engine);
#endif

static void *stepping_thread(void *argument)
{
	struct inference_engine *const engine = argument;
	const uint32_t slot_count = engine->description.session_slot_count;
	if (slot_count == 0 || slot_count > SERVING_SLOTS_MOST) {
		return NULL;
	}
	const bool has_image_queues = step_images_queued(engine->driver);
	const struct timespec image_look = { .tv_nsec =
						     IMAGE_LOOK_NANOSECONDS };
	(void)pthread_mutex_lock(&engine->lock);
	while (!engine->is_ending) {
		const uint64_t wakes = engine->wakes;
		while (engine->command_count != 0 &&
		       engine->idle_function == NULL) {
			const struct queued_command queued =
				engine->commands[engine->command_first];
			const struct session_command *const session =
				&queued.session;
			const uint32_t held =
				session->operation == SESSION_SAVE ?
					engine->slots[session->session_slot]
						.token_count :
					0;
			const struct generation_command_record command =
				session->operation == 0 ?
					queued.generation :
					(struct generation_command_record){
						.session_slot =
							session->session_slot,
						.kept_token_count = held,
						.request_tag =
							session->request_tag
					};
			engine->command_first =
				(engine->command_first + 1) % slot_count;
			engine->command_count--;
			engine->cursors
				[command.session_slot] = (struct command_cursor){
				.command = command,
				.session = *session,
				.clone = queued.clone,
				.clone_submitted_ns = queued.clone_submitted_ns,
				.position = command.kept_token_count,
				.admitted = engine->admissions++,
				.live_prompt_processed =
					command.kept_token_count,
				.depth = 1,
				.rounds_since_device_draft =
					engine->description.draft_start_economic !=
							0 ?
						0u :
						engine->draft_policy
							.probe_rounds,
				.restores_checkpoint =
					queued.restores_checkpoint,
				.status = engine->failure,
				/* a turn of its own lands every flight first: for images,
				 * or to clear the last ones' record */
				.images_pending =
					session->operation == 0 &&
					(command.images != NULL ||
					 !step_images_none(
						 engine->driver,
						 command.session_slot)),
				.is_ready = session->operation == 0,
				.session_waits = session->operation != 0
			};
			if (session->operation == 0) {
				struct engine_slot_stats *const live =
					&engine->live
						 .slots[command.session_slot];
				live->started_ns = engine_now_ns();
				live->phase = STATS_PROMPT;
				live->phase_since_ns = live->started_ns;
			}
			if (!queued.restores_checkpoint) {
				cone_planned(
					engine,
					&engine->cursors[command.session_slot]);
			}
			if (engine->lookups !=
			    NULL) { /* what the drafter holds past the kept tokens is forgotten */
				draft_lookup_keep(
					&engine->lookups[command.session_slot],
					command.kept_token_count);
			}
		}
		if (engine->description.pool_growth_tokens != 0 &&
		    engine_pool_advanced(engine)) {
			if (engine->metrics_enabled) {
				engine_live_iteration(engine);
				engine_live_publish(engine);
			}
			continue;
		}
		uint32_t restoring = slot_count;
		for (uint32_t session_slot = 0; session_slot < slot_count;
		     session_slot++) {
			if (engine->cursors[session_slot].is_ready &&
			    engine->cursors[session_slot].restores_checkpoint) {
				restoring = session_slot;
				break;
			}
		}
		if (restoring < slot_count) {
			struct command_cursor *const cursor =
				&engine->cursors[restoring];
			(void)pthread_mutex_unlock(&engine->lock);
			if (engine->steps.count != 0) {
				engine_steps_draining(engine);
			} else {
				cursor->status =
					cursor->status != OK ?
						cursor->status :
						step_checkpoint_restore(
							engine->driver,
							restoring,
							cursor->command
								.kept_token_count);
				if (cursor->status != OK) {
					engine_driver_failed(engine,
							     cursor->status);
				}
				(void)pthread_mutex_lock(&engine->lock);
				/* Only G's window was repaired. The old reach still bounds earlier prefixes. */
				engine->slots[restoring].decoder_from =
					cursor->command.kept_token_count;
				engine->live.checkpoints_restored +=
					cursor->status == OK ? 1u : 0u;
				cursor->restores_checkpoint = false;
				cone_planned(engine, cursor);
				(void)pthread_mutex_unlock(&engine->lock);
			}
			(void)pthread_mutex_lock(&engine->lock);
			if (engine->metrics_enabled) {
				engine_live_iteration(engine);
				engine_live_publish(engine);
			}
			continue;
		}
		/* a session command waits for no other, but for the one file on its way; the oldest goes first */
		const bool file_moves = engine->file_move.cursor != NULL;
		uint32_t pending = slot_count;
		bool is_beside = engine_has_flights(engine);
		for (uint32_t session_slot = 0; session_slot < slot_count;
		     session_slot++) {
			const struct command_cursor *const cursor =
				engine->cursors + session_slot;
			pending =
				cursor->session_waits &&
						(!file_moves ||
						 cursor->session.operation ==
							 SESSION_CLONE) &&
						(pending == slot_count ||
						 cursor->admitted <
							 engine->cursors[pending]
								 .admitted) ?
					session_slot :
					pending;
			is_beside = is_beside || cursor->is_ready;
		}
		if (pending < slot_count) {
			(void)pthread_mutex_unlock(&engine->lock);
			engine_session_advanced(engine,
						engine->cursors + pending);
			(void)pthread_mutex_lock(&engine->lock);
			if (engine->metrics_enabled) {
				engine_live_iteration(engine);
				engine_live_publish(engine);
			}
			continue;
		}
		if (file_moves) {
			(void)pthread_mutex_unlock(&engine->lock);
			const bool went =
				engine_session_moved(engine, is_beside);
			(void)pthread_mutex_lock(&engine->lock);
			if (went) {
				if (engine->metrics_enabled) {
					engine_live_iteration(engine);
					engine_live_publish(engine);
				}
				continue;
			}
		}
		/* A prompt whose next step's rows could reach an image its window does not hold yet refills it first
		 * (step_images.h), so no flight takes such a row; behind a window that holds fewer rows than a step,
		 * once its steps are at that window's end */
		bool images_wait = false;
		for (uint32_t session_slot = 0; session_slot < slot_count;
		     session_slot++) {
			struct command_cursor *const cursor =
				engine->cursors + session_slot;
			const uint32_t next =
				cursor->position + cursor->in_flight;
			cursor->images_pending =
				cursor->images_pending ||
				(cursor->is_ready && cursor->images_started &&
				 next >= cursor->images_end &&
				 step_images_short(engine->driver, session_slot,
						   next, engine->row_capacity));
			images_wait = images_wait ||
				      (has_image_queues && cursor->is_ready &&
				       cursor->images_pending);
		}
		if (images_wait) {
			(void)pthread_mutex_unlock(&engine->lock);
			images_wait = queued_images_advanced(engine);
			(void)pthread_mutex_lock(&engine->lock);
		}
		/* The owner whose turn it is: the first ready one from next_slot; with a decode lane the first of them
		 * with images or prompt rows left, if any. There the turns move with the prompts' steps alone, so a
		 * decoder found first would keep the turn, and a new prompt waits, until that decoder ends. */
		uint32_t selected = slot_count;
		for (uint32_t distance = 0; distance < slot_count; distance++) {
			const uint32_t session_slot =
				(engine->next_slot + distance) % slot_count;
			const struct command_cursor *const cursor =
				engine->cursors + session_slot;
			if (has_image_queues && cursor->images_pending)
				continue;
			const bool is_first =
				engine->lane.driver == NULL ||
				cursor->images_pending ||
				reads_prompt(engine, session_slot);
			if (cursor->is_ready &&
			    (is_first || selected == slot_count))
				selected = session_slot;
			if (cursor->is_ready && is_first)
				break;
		}
		/* no owner takes a step, yet a prompt waits for its images, or whoever asked for the idle cards for one
		 * that nobody waits for: what is in flight lands, else another look at the queued image soon */
		if (selected == slot_count &&
		    (images_wait ||
		     (engine->idle_function != NULL && !engine->idle_began &&
		      !step_images_idle(engine->driver)))) {
			(void)pthread_mutex_unlock(&engine->lock);
			if (engine_has_flights(engine))
				engine_steps_draining(engine);
			else
				(void)clock_nanosleep(CLOCK_MONOTONIC, 0,
						      &image_look, NULL);
			engine->file_move.is_behind = false;
			(void)pthread_mutex_lock(&engine->lock);
			continue;
		}
		if (selected == slot_count && engine->idle_function != NULL &&
		    !engine->idle_began && !engine_has_flights(engine) &&
		    !engine->pool_is_short) {
			const engine_idle_function function =
				engine->idle_function;
			void *const context = engine->idle_context;
			/* engine_idle_call's: an idle point, the cards its function's */
			engine->idle_began = true;
			(void)pthread_mutex_unlock(&engine->lock);
			const result_status status = function(context);
			(void)pthread_mutex_lock(&engine->lock);
			engine->idle_status = status;
			engine->idle_ended = true;
			(void)pthread_cond_broadcast(&engine->idle_wake);
			continue;
		}
		if (selected == slot_count) {
#if CHECKING_HOOKS_ENABLED
			if (engine_sleep_seam != NULL) {
				(void)pthread_mutex_unlock(&engine->lock);
				engine_sleep_seam(engine);
				(void)pthread_mutex_lock(&engine->lock);
			}
#endif
			/* whatever came while this turn had given up the lock gets a turn first */
			while (engine->wakes == wakes)
				(void)pthread_cond_wait(&engine->wake,
							&engine->lock);
			continue;
		}
		/* Landing a flight consumes no owner's turn, nor does a take-off that finds no row: on the flights
		 * path flight_taken_off (its thin rows, wide and full steps) moves the cursor past the owners it takes.
		 * Here only an images quantum and the single-session path give selected its turn. */
		const bool landing_only =
			engine->steps.count != 0 &&
			(engine->steps.count >= engine->depth ||
			 engine->checkpoint_barrier || engine->steps.is_barred);
		const bool flies =
			!engine->cursors[selected].images_pending &&
			(engine->is_batch || engine->depth > 1 ||
			 engine->wide_rows != 0 || engine->full_rows != 0 ||
			 engine->description.speculative_depth != 0 ||
			 (slot_count > 1 && engine->most_rows > 1));
		if (!flies &&
		    (engine->description.prefill_prompt_chunks == 0 ||
		     (!landing_only && !prompt_chunk_ready(engine, selected))))
			engine->next_slot = (selected + 1) % slot_count;
		if (engine->failure != OK) {
			engine->cursors[selected].status = engine->failure;
		}
		/* Enable is startup-only. Recheck a concurrent disable at the publication lock. */
		const bool observe_metrics = engine->metrics_enabled;
		(void)pthread_mutex_unlock(&engine->lock);
		struct command_cursor *const selected_cursor =
			engine->cursors + selected;
		if (selected_cursor->images_pending) {
			/* Drain the finite existing pipeline before borrowing card 0. A decoder cannot
			 * refill it between these waits and starve an image's next quantum. */
			while (engine->steps.count != 0) {
				engine_steps_draining(engine);
				if (observe_metrics) {
					(void)pthread_mutex_lock(&engine->lock);
					if (engine->metrics_enabled) {
						engine_live_iteration(engine);
						engine_live_publish(engine);
					}
					(void)pthread_mutex_unlock(
						&engine->lock);
				}
			}
			(void)pthread_mutex_lock(&engine->lock);
			selected_cursor->status =
				engine->failure != OK ? engine->failure :
							selected_cursor->status;
			(void)pthread_mutex_unlock(&engine->lock);
			if (selected_cursor->status != OK ||
			    is_cancelled(engine, selected)) {
				images_ended(engine, selected_cursor);
			} else {
				bool finished = false;
				result_status image_status = OK;
				if (!selected_cursor->images_started) {
					image_status = step_images_begin(
						engine->driver, selected,
						selected_cursor->command.images);
					selected_cursor->images_started =
						image_status == OK;
				}
				if (image_status == OK) {
					image_status = step_images_advance(
						engine->driver, selected,
						selected_cursor->position,
						&finished);
				}
				if (image_status != OK &&
				    image_status != STATUS_BUSY_VALUE)
					image_refused(engine, selected_cursor,
						      image_status);
				if (finished && selected_cursor->status == OK)
					images_ready(engine, selected_cursor);
				engine->file_move.is_behind = false;
			}
			/* a decode lane's turn behind an image's quantum: the turns are the prompts' (selected).
			 * A prompt without images took no time here: a landing awaited behind each would keep
			 * prompts that came together waiting, about a decode step for every two. */
			if (engine->lane.driver != NULL &&
			    selected_cursor->command.images != NULL)
				engine_steps_draining(engine);
		} else if (flies) {
			flights_advanced(engine, selected, false);
		} else {
			command_advanced(engine, engine->cursors + selected);
		}
		(void)pthread_mutex_lock(&engine->lock);
		engine_live_iteration(engine);
		engine_live_publish(engine);
	}
	(void)pthread_mutex_unlock(&engine->lock);
	engine_session_move_stopped(engine);
	return NULL;
}

/* A cap needs a prepared whole-granule program in every admitted chunk kind. Refuse sparse custom ladders instead
 * of silently falling back to a larger chunk or to the tail's different forms. */
static bool chunk_limit_supported(const struct step_driver *driver,
				  uint32_t limit)
{
	if (limit == 0)
		return true;
	const enum program_kind kinds[] = { PROGRAM_WIDE, PROGRAM_FULL };
	for (uint32_t index = 0; index < sizeof(kinds) / sizeof(kinds[0]);
	     index++) {
		if (step_chunk_rows(driver, kinds[index], UINT32_MAX) == 0)
			continue;
		uint32_t program = step_chunk_rows(driver, kinds[index], limit);
		while (program >= EXACT_PLAN_GRANULE &&
		       program % EXACT_PLAN_GRANULE != 0)
			program = step_chunk_rows(driver, kinds[index],
						  program - 1u);
		if (program < EXACT_PLAN_GRANULE)
			return false;
	}
	return true;
}

result_status engine_create(struct step_driver *driver,
			    const struct engine_description_record *description,
			    const struct engine_model_numbers *model,
			    uint32_t most_rows,
			    struct inference_engine **engine_out)
{
	const bool is_batch = step_rounds_is_batch(driver);
	/* batch_step_us: a cost for each of the driver's BATCH programs, fewest rows (then verifiers) first */
	uint32_t batch_rows[SERVING_BATCH_COSTS],
		batch_verifiers[SERVING_BATCH_COSTS], cost_count = 0;
	const uint32_t batch_count =
		driver != NULL && is_batch ?
			step_batch_layout(driver, batch_rows, batch_verifiers,
					  SERVING_BATCH_COSTS) :
			0;
	while (description != NULL && cost_count < SERVING_BATCH_COSTS &&
	       description->batch_step_us[cost_count] != 0)
		cost_count++;
	const uint32_t decode_capacity =
		driver != NULL && is_batch ?
			step_chunk_rows(driver, PROGRAM_BATCH, UINT32_MAX) :
			LINEAR_MAXIMUM_ROWS;
	if (driver == NULL || description == NULL || model == NULL ||
	    engine_out == NULL || model->kept_granule == 0 ||
	    (model->kept_granule & (model->kept_granule - 1u)) != 0 ||
	    model->kept_lag == 0 ||
	    model->kept_lag > UINT32_MAX - STEP_WIDE_MOST_ROWS ||
	    model->cone_layer_count > STEP_ROW_CONE_MASK ||
	    model->cone_rows > STEP_WIDE_MOST_ROWS ||
	    (model->cone_layer_count == 0 ?
		     model->cone_rows != 0 :
		     model->cone_window_behind == 0 ||
			     model->cone_rows !=
				     1u + (uint64_t)(model->cone_layer_count -
						     1u) *
						     model->cone_window_behind) ||
	    most_rows == 0 || most_rows > decode_capacity ||
	    (description->cold_batch_rows != 0 &&
	     (!is_batch || description->cold_batch_rows > decode_capacity ||
	      description->cold_batch_rows > STEP_BATCH_MAXIMUM_ROWS ||
	      description->cold_batch_rows > description->wide_rows)) ||
	    (is_batch &&
	     (most_rows > STEP_BATCH_MAXIMUM_ROWS ||
	      step_pipeline_depth(driver) != 1u ||
	      description->session_slot_count > STEP_BATCH_MOST_SLOTS)) ||
	    description->session_slot_count == 0 ||
	    description->session_slot_count > SERVING_SLOTS_MOST ||
	    description->context_token_limit == 0 ||
	    description->end_token_id >= description->vocabulary_size ||
	    description->ignore_eos > 1u ||
	    (description->pool_growth_tokens != 0 &&
	     description->pool_growth_tokens < POOL_GROWTH_LEAST) ||
	    (description->ignore_eos != 0 &&
	     (description->speculative_depth != 0 || is_batch)) ||
	    description->front_steps > 1 || description->prefill_first > 1 ||
	    description->prefill_prompt_chunks > 1u ||
	    description->prefix_cold_plan_qualified > 1u ||
	    description->prefix_thin_qualified > 1u ||
	    description->draft_round_steps > DRAFT_ROUND_STEPS ||
	    description->draft_sampled_block >
		    (is_batch ? 0u : STEP_DRAFT_MOST) ||
	    ((description->pair_users_from != 0 ||
	      description->lane_pair_users_from != 0) &&
	     (is_batch || step_pipeline_depth(driver) == 1u ||
	      description->speculative_depth == 0 ||
	      most_rows < SERVING_PAIR_LEAST_ROWS ||
	      (description->draft_policy != NULL &&
	       description->draft_policy->depth_policy ==
		       DRAFT_DEPTH_ADAPTIVE))) ||
	    (description->pair_users_from != 0 &&
	     step_drafting_users(driver, most_rows) <
		     SHARED_STEP_LEAST_USERS) ||
	    (description->lane_pair_users_from != 0 &&
	     step_drafting_users(step_lane_of(driver), most_rows) <
		     SHARED_STEP_LEAST_USERS) ||
	    description->prefill_join_tail > PREFILL_JOIN_UPPER ||
	    (description->prefill_join_tail >= PREFILL_JOIN_PADDED &&
	     (description->prefill_prefix_stable != 0 ||
	      description->prefill_shared_chunks != 0 ||
	      description->chunks_in_flight != 1u ||
	      description->wide_rows == 0 ||
	      description->wide_rows % STEP_FULL_GRANULE_ROWS != 0 ||
	      description->prefill_cone_skip == 0 ||
	      description->front_steps == 0 ||
	      (description->prefill_join_tail == PREFILL_JOIN_UPPER ?
		       description->wide_rows != PREFILL_UPPER_LONG_ROWS ||
			       !step_padded_full_fits(
				       driver, PREFILL_UPPER_SHORT_ROWS) ||
			       !step_padded_full_fits(driver,
						      PREFILL_UPPER_LONG_ROWS) :
		       !step_padded_full_ready(driver,
					       description->wide_rows)))) ||
	    description->prefill_prefix_stable > 1u ||
	    (description->prefill_prefix_stable != 0 &&
	     (description->chunks_in_flight != 1u ||
	      description->prefill_fast_plan != 0 ||
	      description->prefill_chunk_rows != 0 ||
	      description->prefill_decode_rows != 0 ||
	      description->prefill_cone_skip != 1u ||
	      description->wide_rows == 0 ||
	      description->wide_rows % SERVING_STABLE_GRANULE != 0 ||
	      step_chunk_rows(driver, PROGRAM_WIDE, UINT32_MAX) !=
		      description->wide_rows ||
	      step_chunk_rows(driver, PROGRAM_FULL, UINT32_MAX) !=
		      description->wide_rows ||
	      (description->prefill_margin != 0 &&
	       description->prefill_margin < SERVING_STABLE_GRANULE - 1u) ||
	      (description->session_slot_count > 1u &&
	       description->prefill_first == 0 &&
	       description->prefill_order == 0))) ||
	    description->prefill_order > PREFILL_ORDER_SERIAL_TIES ||
	    description->prefill_decode_waiters > 1u ||
	    description->prefill_decode_rounds > PREFILL_DECODE_MOST_ROUNDS ||
	    description->prefill_decode_share > PREFILL_DECODE_MOST_SHARE ||
	    (description->prefill_decode_every != 0 &&
	     description->prefill_order == 0 &&
	     description->prefill_decode_rows == 0) ||
	    ((description->prefill_chunk_rows != 0 ||
	      description->prefill_decode_rows != 0) &&
	     (description->chunks_in_flight != 1u ||
	      description->prefill_fast_plan != 0 ||
	      description->prefill_chunk_rows % EXACT_PLAN_GRANULE != 0 ||
	      description->prefill_decode_rows % EXACT_PLAN_GRANULE != 0 ||
	      description->prefill_chunk_rows > description->wide_rows ||
	      description->prefill_decode_rows > description->wide_rows ||
	      !chunk_limit_supported(driver, description->prefill_chunk_rows) ||
	      !chunk_limit_supported(driver,
				     description->prefill_decode_rows))) ||
	    (description->prefill_order_wait != 0 &&
	     description->prefill_order < PREFILL_ORDER_SHORTEST) ||
	    description->prefill_lead_chunks > PREFILL_LEAD_MOST_CHUNKS ||
	    description->prefill_chat_turns > 1u ||
	    (description->prefill_chat_turns != 0 &&
	     (description->prefill_mixed_chunks == 0 ||
	      description->prefill_lead_chunks > 1u ||
	      step_chunk_rows(driver, PROGRAM_FULL,
			      description->wide_rows / CHAT_HALVES) !=
		      description->wide_rows / CHAT_HALVES)) ||
	    description->prefill_shared_chunks > 1u ||
	    (description->prefill_shared_chunks != 0 &&
	     (step_cmp_order(driver) != CMP_ORDER_REFERENCE ||
	      description->chunks_in_flight != 1u ||
	      description->prefill_fast_plan != 0 ||
	      description->prefill_prefix_stable != 0 ||
	      (is_batch ? description->prefill_order < PREFILL_ORDER_SHORTEST ||
				  description->prefill_mixed_chunks != 0 :
			  description->prefill_order != 0 ||
				  description->prefill_chunk_rows != 0 ||
				  description->prefill_decode_rows != 0 ||
				  (description->session_slot_count > 1u &&
				   description->prefill_prompt_chunks == 0)))) ||
	    description->prefill_mixed_chunks > PREFILL_MIXED_TURNS ||
	    (description->prefill_mixed_chunks != 0 &&
	     description->prefill_shared_chunks == 0) ||
	    description->prefill_cone_skip > PREFILL_CONE_UNTRIMMED ||
	    (description->prefill_tail_rows != 0 &&
	     (description->prefill_tail_rows % STEP_WIDE_LEAST_ROWS != 0 ||
	      description->prefill_tail_rows % EXACT_PLAN_GRANULE == 0 ||
	      description->prefill_tail_rows < model->exact_tail_rows ||
	      description->prefill_tail_rows > model->exact_tail_most_rows ||
	      description->chunks_in_flight != 1u ||
	      description->prefill_fast_plan != 0)) ||
	    (cost_count != 0 && cost_count != batch_count) ||
	    (description->draft_policy != NULL &&
	     !draft_policy_valid(description->draft_policy)) ||
	    (description->hybrid_lookup_min != 0 &&
	     (step_draft_positions(driver) == 0 ||
	      description->speculative_depth == 0 ||
	      description->hybrid_lookup_min > description->lookup_ngram_most ||
	      description->lookup_ngram_least == 0 ||
	      description->lookup_ngram_least > description->lookup_ngram_most ||
	      description->lookup_ngram_most > DRAFT_LOOKUP_MOST_NGRAM)) ||
	    (description->front_steps != 0 && step_cone_rows(driver) == 0) ||
	    (description->wide_rows != 0 &&
	     (description->wide_rows != step_wide_rows(driver) ||
	      description->front_steps == 0)) ||
	    (description->speculative_depth != 0 &&
	     (description->speculative_depth >= most_rows ||
	      step_draft_positions(driver) > DRAFT_CALIBRATION_POSITIONS ||
	      description->speculative_depth > SERVING_DRAFT_MOST ||
	      (step_draft_positions(driver) != 0 ?
		       description->speculative_depth >
				       step_draft_positions(driver) ||
			       (!is_batch &&
				description->session_slot_count > 1u &&
				step_pipeline_depth(driver) == 1u) :
		       description->lookup_ngram_least == 0 ||
			       description->lookup_ngram_least >
				       description->lookup_ngram_most ||
			       description->lookup_ngram_most >
				       DRAFT_LOOKUP_MOST_NGRAM)))) {
		LOG_ERROR(
			"engine: refused: no driver, description or output, model numbers out of bounds, rows "
			"out of range, or a description without slots, context or an end token inside its "
			"vocabulary, or with a cone or wide rows not its programs', or draft positions or n-gram "
			"lengths out of range, or BATCH step costs not one a BATCH program, or shared chunks with "
			"programs whose sums follow a step's rows (the relaxed CMP order)");
		return STATUS_INVALID_ARGUMENT;
	}
	if (is_batch) {
		const result_status attached = step_rounds_domain_attach(
			driver, description->vocabulary_size,
			description->end_token_id);
		if (attached != OK)
			return attached;
	}
	/* A single 16/16 program is the anchor-only trial. Keep the same device plan, but no step
	 * requests the draft tail, even while the sessions are arriving or finishing. */
	struct engine_description_record anchors;
	if (batch_count == 1u &&
	    batch_rows[0] == STEP_BATCH_EXTENDED_SESSIONS &&
	    step_batch_sessions(driver) == STEP_BATCH_EXTENDED_SESSIONS) {
		anchors = *description;
		anchors.speculative_depth = 0;
		anchors.hybrid_lookup_min = 0;
		description = &anchors;
	}
	const size_t slot_count = description->session_slot_count;
	const uint32_t device_positions = step_draft_positions(driver);
	const uint32_t draft_positions =
		description->speculative_depth != 0 ? device_positions : 0;
	const uint32_t step_sessions =
		is_batch ? batch_sessions_held(driver, most_rows,
					       draft_positions != 0) :
			   1u;
	if (step_sessions == 0) {
		LOG_ERROR(
			"engine: refused: the largest BATCH program has fewer rows than one session's draft takes "
			"(--batch_rows, --draft_positions)");
		return STATUS_INVALID_ARGUMENT;
	}
	const bool needs_lookup = device_positions == 0 ||
				  description->hybrid_lookup_min != 0;
	const uint32_t bucket_bits =
		!needs_lookup ? 0 :
				draft_lookup_bucket_bits(
					description->context_token_limit,
					description->lookup_ngram_least,
					description->lookup_ngram_most);
	const size_t draft_words =
		description->speculative_depth == 0 || !needs_lookup ?
			0 :
			slot_count * ((size_t)description->context_token_limit +
				      ((size_t)1u << bucket_bits));
	const uint32_t full_rows =
		step_chunk_rows(driver, PROGRAM_FULL, UINT32_MAX);
	const uint32_t chunk_rows = description->wide_rows > full_rows ?
					    description->wide_rows :
					    full_rows;
	const bool has_slabs =
		step_takes_slabs(driver, SHARED_SLABS_LEAST_USERS) ||
		step_takes_slabs(step_lane_of(driver),
				 SHARED_SLABS_LEAST_USERS);
	const uint32_t step_rows = has_slabs && most_rows < SHARED_SLABS_ROWS ?
					   SHARED_SLABS_ROWS :
					   most_rows;
	const uint32_t row_capacity = chunk_rows > step_rows ? chunk_rows :
							       step_rows;
	struct inference_engine *const engine =
		FAULT_POINT(engine_resources) ?
			NULL :
			calloc(1,
			       sizeof(*engine) +
				       slot_count *
					       (sizeof(struct queued_command) +
						sizeof(struct command_cursor) +
						sizeof(struct draft_lookup) +
						sizeof(struct slot) +
						sizeof(uint64_t) +
						sizeof(struct session_clone_metrics) +
						sizeof(struct engine_slot_stats) +
						sizeof(struct engine_session_stats) +
						/* taken, pool reserves; read leased, pool dropped and trimmed */
						sizeof(uint32_t) +
						sizeof(uint32_t) +
						sizeof(bool) + sizeof(bool) +
						sizeof(bool)) +
				       (size_t)row_capacity *
					       (((size_t)FLIGHT_QUEUES *
							 STEP_PIPELINE_MOST +
						 1u) * sizeof(struct step_row_record) +
						sizeof(struct step_row_result)) +
				       draft_words * sizeof(uint32_t));
	if (engine == NULL) {
		return STATUS_OUT_OF_MEMORY;
	}
	engine->driver = driver;
	engine->is_batch = is_batch;
	engine->front = step_front_of(driver);
	engine->batch_step_sessions = step_sessions;
	engine->batch_cost_count = cost_count;
	engine->worker_live.batch_program_count = cost_count;
	for (uint32_t index = 0; index < cost_count; index++) {
		engine->batch_cost_rows[index] = batch_rows[index];
		engine->batch_cost_us[index] =
			description->batch_step_us[index];
		engine->batch_cost_prior_us[index] =
			description->batch_step_us[index];
		engine->batch_cost_verifiers[index] = batch_verifiers[index];
		engine->worker_live.batch_programs[index] =
			(struct stats_batch_program){
				batch_rows[index], batch_verifiers[index],
				description->batch_step_us[index], 0, 0
			};
	}
	engine->draft_positions = draft_positions;
	engine->description = *description;
	engine->model = *model;
	engine_cone_layers_fill(model, engine->cone_layers_of_behind);
	engine->live.started_ns = engine_now_ns();
	engine->live.report_slabs = has_slabs;
	engine->live.report_lone_rounds = description->draft_lone_rounds ==
					  DRAFT_LONE_ROUNDS;
	engine->live.speculation_mode =
		description->speculative_depth == 0 ? STATS_SPECULATION_OFF :
		description->hybrid_lookup_min != 0 ? STATS_SPECULATION_HYBRID :
		device_positions != 0		    ? STATS_SPECULATION_DEVICE :
						      STATS_SPECULATION_LOOKUP;
	draft_policy_default(&engine->draft_policy);
	if (description->draft_policy != NULL) {
		engine->draft_policy = *description->draft_policy;
	}
	engine->description.draft_policy = &engine->draft_policy;
	engine->lone_policy = engine->draft_policy;
	draft_policy_lone(&engine->lone_policy);
	memcpy(engine->acceptance_prior, engine->draft_policy.acceptance,
	       sizeof(engine->acceptance_prior));
	engine->cone_rows =
		description->front_steps != 0 ? step_cone_rows(driver) : 0;
	engine->description.snapshot_identity =
		step_session_identity(driver) ^ description->snapshot_identity ^
		engine_prompt_chunks_identity(
			description->prefill_prompt_chunks);
	engine->depth = step_pipeline_depth(driver);
	engine->steps.driver = driver;
	engine->steps.depth = engine->depth;
	engine->lane.driver = step_lane_of(driver);
	engine->lane_beside = step_lane_beside(driver);
	engine->lane.depth = engine->lane.driver != NULL ?
				     step_pipeline_depth(engine->lane.driver) :
				     1u;
	engine->most_rows = is_batch				 ? most_rows :
			    most_rows - 1u < LINEAR_MAXIMUM_ROWS ? most_rows :
								   1u;
	engine->wide_rows = description->wide_rows;
	engine->full_rows = full_rows;
	engine->row_capacity = row_capacity;
	engine->commands = (struct queued_command *)(engine + 1);
	engine->cursors =
		(struct command_cursor *)(engine->commands + slot_count);
	struct draft_lookup *const lookups =
		(struct draft_lookup *)(engine->cursors + slot_count);
	engine->slots = (struct slot *)(lookups + slot_count);
	/* each table no more aligned than the one before it, as -Wcast-align=strict checks */
	engine->slot_generations = (uint64_t *)(engine->slots + slot_count);
	engine->clone_metrics =
		(struct session_clone_metrics *)(engine->slot_generations +
						 slot_count);
	engine->live.slot_room = (uint32_t)slot_count;
	engine->live.slots =
		(struct engine_slot_stats *)(engine->clone_metrics +
					     slot_count);
	engine->live.sessions =
		(struct engine_session_stats *)(engine->live.slots +
						slot_count);
	struct step_row_record *const flight_rows =
		(struct step_row_record *)(engine->live.sessions + slot_count);
	for (uint32_t index = 0; index < STEP_PIPELINE_MOST; index++) {
		engine->steps.flights[index].rows =
			flight_rows + (size_t)index * row_capacity;
		engine->lane.flights[index].rows =
			flight_rows +
			(size_t)(STEP_PIPELINE_MOST + index) * row_capacity;
	}
	engine->expected_rows = flight_rows + (size_t)FLIGHT_QUEUES *
						      STEP_PIPELINE_MOST *
						      row_capacity;
	engine->results = (struct step_row_result *)(engine->expected_rows +
						     row_capacity);
	engine->draft = engine->draft_positions != 0 ? device_drafted :
						       lookup_drafted;
	engine->lookups = draft_words != 0 ? lookups : NULL;
	engine->slot_taken =
		(uint32_t *)(engine->results + row_capacity) + draft_words;
	engine->pool_reserves = engine->slot_taken + slot_count;
	engine->slot_read_leased = (bool *)(engine->pool_reserves + slot_count);
	engine->pool_dropped = engine->slot_read_leased + slot_count;
	engine->pool_trimmed = engine->pool_dropped + slot_count;
	if (draft_words != 0) {
		uint32_t *draft_memory =
			(uint32_t *)(engine->results + row_capacity);
		for (uint32_t session_slot = 0; session_slot < slot_count;
		     session_slot++) {
			draft_lookup_begin(
				&engine->lookups[session_slot], draft_memory,
				description->context_token_limit,
				draft_memory + description->context_token_limit,
				bucket_bits, description->lookup_ngram_least,
				description->lookup_ngram_most);
			draft_memory += draft_words / slot_count;
		}
	}
	if (description->row_logits != NULL) {
		engine->constraint_logits =
			FAULT_POINT(engine_resources) ?
				NULL :
				calloc(description->vocabulary_size,
				       sizeof(*engine->constraint_logits));
		if (engine->constraint_logits == NULL) {
			free(engine);
			return STATUS_OUT_OF_MEMORY;
		}
	}
	engine->event_descriptor =
		FAULT_POINT(engine_resources) ?
			-1 :
			eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC | EFD_SEMAPHORE);
	bool is_running = false;
	if (engine->event_descriptor >= 0 &&
	    pthread_mutex_init(&engine->lock, NULL) == 0) {
		if (pthread_cond_init(&engine->wake, NULL) == 0) {
			const bool has_idle_wake = idle_wake_made(engine);
			sigset_t sent_signals, before;
			bool is_masked = sigfillset(&sent_signals) == 0;
			for (uint32_t index = 0;
			     index <
			     sizeof(fault_signals) / sizeof(fault_signals[0]);
			     index++) {
				is_masked = is_masked &&
					    sigdelset(&sent_signals,
						      fault_signals[index]) ==
						    0;
			}
			is_masked = is_masked &&
				    pthread_sigmask(SIG_SETMASK, &sent_signals,
						    &before) == 0;
			is_running = has_idle_wake && is_masked &&
				     !FAULT_POINT(engine_resources) &&
				     pthread_create(&engine->thread, NULL,
						    stepping_thread,
						    engine) == 0;
			if (is_masked) {
				(void)pthread_sigmask(SIG_SETMASK, &before,
						      NULL);
			}
			if (!is_running && has_idle_wake) {
				(void)pthread_cond_destroy(&engine->idle_wake);
			}
			if (!is_running) {
				(void)pthread_cond_destroy(&engine->wake);
			}
		}
		if (!is_running) {
			(void)pthread_mutex_destroy(&engine->lock);
		}
	}
	if (!is_running) {
		LOG_ERROR(
			"engine: no event descriptor, lock or stepping thread could be had");
		if (engine->event_descriptor >= 0) {
			(void)close(engine->event_descriptor);
		}
		free(engine->constraint_logits);
		free(engine);
		return STATUS_OUT_OF_MEMORY;
	}
	*engine_out = engine;
	return OK;
}
