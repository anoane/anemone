/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * program_attach.h: the records a model builds for the step driver's attach calls (step.h): the banks of flight
 * programs, and the TP companion pairs of a program.
 */
#ifndef PROGRAM_ATTACH_H
#define PROGRAM_ATTACH_H

#include <stdint.h>

#include "program_records.h"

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
