/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * program_attach.h: the records a model builds for the step driver's attach calls (step.h): the banks of flight
 * programs, and the TP companion pairs of a program.
 */
#ifndef PROGRAM_ATTACH_H
#define PROGRAM_ATTACH_H

#include <stdint.h>

#include "program_records.h"

/* The model supplies one private arena range per card. The driver supplies
 * one owner's rows of each table. Only CONSUME orders the compute queue
 * after the transfer. NEXT can be declined without changing admission. */
enum step_table_use { STEP_TABLE_CURRENT, STEP_TABLE_NEXT, STEP_TABLE_CONSUME };
struct step_front_supply {
	uint64_t offset[BACKEND_MAXIMUM_CARDS], table_bytes;
	void *context;
	MUST_CHECK result_status (*request)(void *context, uint32_t table,
					    enum step_table_use use);
};

/* A moved front's live rows. It may begin at any position but 0 and writes one granule of scratch behind them. */
#define STEP_FRONT_MOVED_ROWS (15u * STEP_FULL_GRANULE_ROWS)

/* A private front spans one WIDE chunk per card. Each stage completes on every card before
 * returning. Only private storage survives between stages, even if a different slot runs.
 * prepare owns context until successful attach. destroy follows driver retirement. */
struct step_front_program {
	const struct execution_program *wide;
	void *context;
	uint32_t stages;
	struct step_front_supply *supply;
	uint32_t table_stages; /* bit per stage that needs its cards' n-gram rows */
	bool short_front; /* accepts just the chronological first half */
	bool moved_front; /* the first half with a trailing scratch granule */
	bool interleaved_halves; /* each card takes its part of the first half, then its part of the second */
	MUST_CHECK result_status (*run)(void *context, uint32_t first_position,
					uint32_t session_slot, uint32_t stage,
					bool refresh, uint32_t count);
	void (*destroy)(void *context);
};

struct step_flight_programs {
	const struct execution_program *const *programs;
	const struct execution_program *const *image_programs;
};
#define STEP_NO_COMPANION UINT32_MAX
struct step_companion_pair {
	uint32_t first_segment;
	uint32_t second_segment;
};
struct step_companion_program {
	const struct execution_program *program;
	const struct step_companion_pair *pairs;
	uint32_t pair_count;
	uint32_t reserved_zero;
	uint64_t arithmetic_identity;
};

#endif
