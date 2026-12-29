/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * cli_row_logits.c: the head's logits of a row of the step that landed last, brought to the host from the cards that
 * hold them (front_end_seam.h's engine_row_logits): what a constrained answer's token is drawn from again.
 */
#include <stddef.h>

#include "cli_row_logits.h"
#include "common/hooks.h"
#include "engine/library/sampling/sampler.h"
#include "engine/program/step_records.h"

static bool parts_are_same(const struct row_logits_parts *one,
			   const struct row_logits_parts *other)
{
	bool same = one->part_count == other->part_count;
	for (uint32_t part = 0; same && part < one->part_count; part++)
		same = one->parts[part].offset == other->parts[part].offset &&
		       one->parts[part].card == other->parts[part].card &&
		       one->parts[part].first_token ==
			       other->parts[part].first_token &&
		       one->parts[part].token_count ==
			       other->parts[part].token_count;
	return same;
}

result_status
row_logits_parts_choose(const struct execution_program *const *steps,
			uint32_t step_count, uint32_t vocabulary_size,
			struct row_logits_parts *parts_out)
{
	/* a driver of BATCH programs draws in no other; a thin one of two slabs is passed over: its second slab's
	 * logits take the first's place, and the engine runs a row of it again before it reads one */
	enum program_kind kind = PROGRAM_THIN;
	for (uint32_t index = 0; steps != NULL && index < step_count; index++)
		kind = steps[index]->kind == PROGRAM_BATCH ? PROGRAM_BATCH :
							     kind;
	struct row_logits_parts chosen = { .part_count = 0 };
	result_status status = STATUS_OK;
	for (uint32_t index = 0; steps != NULL && parts_out != NULL &&
				 index < step_count && status == STATUS_OK;
	     index++) {
		const struct execution_program *const program = steps[index];
		if (program->kind != kind ||
		    (kind == PROGRAM_THIN &&
		     (program->row_count <= chosen.row_count ||
		      program->row_count > LINEAR_MAXIMUM_ROWS)))
			continue;
		if (program->cards[program->result_card].logits_offset ==
		    PROGRAM_NOWHERE)
			return STATUS_UNSUPPORTED;
		struct row_logits_parts own = { .row_count =
							program->row_count };
		status = sampler_logits_parts(program, vocabulary_size,
					      own.parts, BACKEND_MAXIMUM_CARDS,
					      &own.part_count);
		if (status == STATUS_OK && kind == PROGRAM_BATCH &&
		    chosen.row_count != 0 && !parts_are_same(&own, &chosen)) {
			LOG_ERROR(
				"row logits: refused: two BATCH programs keep a row's logits in two places");
			status = STATUS_INVALID_ARGUMENT;
		}
		own.row_count = own.row_count > chosen.row_count ?
					own.row_count :
					chosen.row_count;
		chosen = own;
	}
	if (status == STATUS_OK && chosen.row_count == 0)
		return STATUS_UNSUPPORTED;
	if (status == STATUS_OK)
		*parts_out = chosen;
	return status;
}

result_status row_logits_read(void *context, bool on_lane, uint32_t row,
			      float *logits_out)
{
	const struct row_logits_places *const places = context;
	const struct row_logits_parts *const own =
		places == NULL ? NULL :
		on_lane	       ? &places->lane :
				 &places->steps;
	struct step_driver *const driver =
		places == NULL ? NULL :
		on_lane	       ? step_lane_of(*places->driver) :
				 *places->driver;
	result_status status = own == NULL || logits_out == NULL ||
					       row >= own->row_count ?
				       STATUS_INVALID_ARGUMENT :
				       STATUS_OK;
	for (uint32_t index = 0; status == STATUS_OK && index < own->part_count;
	     index++) {
		const struct sampler_logits_part *const part =
			&own->parts[index];
		const uint64_t row_bytes =
			(uint64_t)part->token_count * sizeof(*logits_out);
		status = step_arena_read(driver, part->card,
					 part->offset + row * row_bytes,
					 row_bytes,
					 logits_out + part->first_token);
	}
	return status;
}
