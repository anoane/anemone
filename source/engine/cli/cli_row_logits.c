/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * cli_row_logits.c: the head's logits of a row of the step that landed last, brought to the host from the cards that
 * hold them (front_end_seam.h's engine_row_logits): what a constrained answer's token is drawn from again.
 */
#include <stddef.h>

#include "cli_row_logits.h"
#include "engine/library/sampling/sampler.h"

result_status
row_logits_parts_choose(const struct execution_program *const *steps,
			uint32_t step_count, uint32_t vocabulary_size,
			struct row_logits_parts *parts_out)
{
	const struct execution_program *thin = NULL;
	for (uint32_t index = 0; steps != NULL && index < step_count; index++)
		if (steps[index]->kind == PROGRAM_THIN &&
		    (thin == NULL || steps[index]->row_count > thin->row_count))
			thin = steps[index];
	if (thin == NULL || parts_out == NULL)
		return STATUS_UNSUPPORTED;
	parts_out->row_count = thin->row_count;
	return sampler_logits_parts(thin, vocabulary_size, parts_out->parts,
				    BACKEND_MAXIMUM_CARDS,
				    &parts_out->part_count);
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
