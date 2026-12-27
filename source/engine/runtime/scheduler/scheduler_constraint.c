/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * scheduler_constraint.c: a command's tokens held to its constraint (front_end_seam.h's struct answer_constraint), on
 * the stepping thread: whether a drawn token may come, and the token that takes the place of one that may not.
 */
#include <inttypes.h>
#include <math.h>

#include "common/hooks.h"
#include "scheduler_internal.h"

#define OK STATUS_OK

static void walk_taken(struct answer_constraint *constraint)
{
	struct json_walk *const walk = constraint->walk;
	constraint->walk = constraint->next;
	constraint->next = walk;
	constraint->tokens++;
}

bool engine_constraint_takes(struct command_cursor *cursor, uint32_t end_token,
			     uint32_t *token)
{
	struct answer_constraint *const constraint = cursor->command.constraint;
	if (constraint == NULL)
		return true;
	if (constraint->is_reasoning) {
		/* an end inside the reasoning would be an answer without a value */
		*token = *token == end_token ? constraint->reasoning_end_token :
					       *token;
		constraint->is_reasoning = *token !=
					   constraint->reasoning_end_token;
		return true;
	}
	const bool fits = constrained_token_fits(constraint->vocabulary,
						 constraint->walk,
						 constraint->next, *token);
	if (fits)
		walk_taken(constraint);
	return fits;
}

result_status engine_constraint_redrawn(struct inference_engine *engine,
					struct command_cursor *cursor,
					bool on_lane, uint32_t row,
					int32_t position,
					struct step_row_result *result)
{
	const struct generation_command_record *const command =
		&cursor->command;
	struct answer_constraint *const constraint = command->constraint;
	const struct constrained_draw draw = {
		.logits = engine->constraint_logits,
		.vocabulary_size = engine->description.vocabulary_size,
		.temperature = command->sampler_temperature,
		.top_p = command->sampler_top_p,
		.top_k = command->sampler_top_k,
		.position = position,
		.seed = command->sampler_seed
	};
	if (constraint->redraws >=
	    ANSWER_CONSTRAINT_FREE_REDRAWS +
		    constraint->tokens / ANSWER_CONSTRAINT_TOKENS_A_REDRAW) {
		LOG_INFORMATION(
			"engine: slot %" PRIu32
			": the answer does not keep to its constraint: %" PRIu32
			" of %" PRIu32 " tokens drawn again",
			command->session_slot, constraint->redraws,
			constraint->tokens);
		return STATUS_UNSUPPORTED;
	}
	uint32_t token = 0;
	const uint64_t began = engine_now_ns();
	result_status status = engine->description.row_logits(
		engine->description.row_logits_context, on_lane, row,
		engine->constraint_logits);
	if (status != OK)
		engine_driver_failed(engine, status);
	status = status != OK ?
			 status :
			 constrained_token_drawn(&draw, constraint->vocabulary,
						 constraint->walk,
						 constraint->next, &token);
	const uint64_t ended = engine_now_ns();
	constraint->redraw_ns += ended >= began ? ended - began : 0;
	if (status != OK) {
		LOG_ERROR("engine: no token drawn for slot %" PRIu32
			  " within its constraint at position %" PRId32 ": %s",
			  command->session_slot, position, status_text(status));
		return status;
	}
	/* no number in the part of the vocabulary that fits: a card's fault, as a drawn row's (drawn_is_sound) */
	if (!isfinite(engine->constraint_logits[token])) {
		LOG_ERROR("engine: slot %" PRIu32 ", position %" PRId32
			  ": the fitting token's logit is no number",
			  command->session_slot, position);
		engine_driver_failed(engine, STATUS_DEVICE_ERROR);
		return STATUS_DEVICE_ERROR;
	}
	walk_taken(constraint);
	constraint->redraws++;
	result->token_id = (int32_t)token;
	result->logit = engine->constraint_logits[token];
	return OK;
}

void engine_constraint_set_back(struct command_cursor *cursor,
				const struct step_row_record *row)
{
	cursor->position = (uint32_t)row->position;
	cursor->token_id = (uint32_t)row->token_id;
	cursor->runs_again = true;
	cursor->command.constraint->reruns++;
}

bool engine_constraint_waits(const struct command_cursor *cursor,
			     uint32_t position)
{
	const struct answer_constraint *const constraint =
		cursor->command.constraint;
	return cursor->runs_again ||
	       (constraint != NULL && !constraint->is_reasoning &&
		position + 1u == command_end(&cursor->command));
}

uint32_t engine_constraint_flag(const struct inference_engine *engine,
				const struct command_cursor *cursor,
				uint32_t position, bool runs_once)
{
	const struct answer_constraint *const constraint =
		cursor->command.constraint;
	const bool is_kept = engine_constraint_waits(cursor, position) ||
			     (constraint != NULL && !constraint->is_reasoning &&
			      (runs_once || constraint->redraws != 0));
	return engine->description.row_logits_on_flag && is_kept ?
		       STEP_ROW_WHOLE :
		       0u;
}
