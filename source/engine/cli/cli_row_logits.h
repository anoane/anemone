/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef ANEMONE_CLI_ROW_LOGITS_H
#define ANEMONE_CLI_ROW_LOGITS_H

#include <stdbool.h>
#include <stdint.h>

#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/library/sampling/sampler.h"
#include "engine/program/program_records.h"
#include "engine/runtime/step/step.h"

/* Where the steps of one queue leave the head's logits: row r of a part lies r times its tokens' float32 behind its
 * offset, whichever thin or BATCH program ran (they share one arena plan; only they have a head). */
struct row_logits_parts {
	struct sampler_logits_part parts[BACKEND_MAXIMUM_CARDS];
	uint32_t part_count;
	uint32_t row_count;
};

/* engine_row_logits's context: the run's driver, made after this, its steps' parts and its decode lane's. */
struct row_logits_places {
	struct step_driver *const *driver;
	struct row_logits_parts steps, lane;
};

/* The parts of the programs that draw: with BATCH programs (--batch_rows) theirs, which must be one and the same (else
 * STATUS_INVALID_ARGUMENT, logged), otherwise the thin one's of the most rows, a slab's at most (one of two slabs keeps
 * the second's alone). STATUS_UNSUPPORTED without either, or where one keeps no whole rows (program_records.h's
 * logits_offset is PROGRAM_NOWHERE); else sampler_logits_parts's status. */
MUST_CHECK result_status row_logits_parts_choose(
	const struct execution_program *const *steps, uint32_t step_count,
	uint32_t vocabulary_size, struct row_logits_parts *parts_out);

/* engine_row_logits over a struct row_logits_places: step_arena_read's conditions and statuses, on the lane's driver
 * where on_lane. */
MUST_CHECK result_status row_logits_read(void *context, bool on_lane,
					 uint32_t row, float *logits_out);

#endif
