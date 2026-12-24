/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * session_ranges.h: whether what a plan's arenas take for a session is what the model says that a session keeps.
 * Test support: no part of the engine, and nothing of a model: one card's ranges as program_records.h has them.
 *
 * Contract:
 *   - The ranges are all of one card: those that a snapshot takes (the model's list for execution_program), then those
 *     that its caller names as kept for a session and left out of a snapshot, each with its bytes a session as the
 *     stride. A per-session array in neither list is a session's state that a save, a park or a reused prefix leaves
 *     behind: whoever takes the slot next reads it.
 *   - The plans are of the same limits but for the sessions.
 */
#ifndef SESSION_RANGES_H
#define SESSION_RANGES_H

#include <stdbool.h>
#include <stdint.h>

#include "engine/program/program_records.h"

/* One card's arena at two session counts, the first the smaller */
#define TEST_SESSION_COUNTS 2u
struct test_session_arenas {
	uint32_t sessions[TEST_SESSION_COUNTS];
	uint64_t bytes[TEST_SESSION_COUNTS];
	uint32_t alignment; /* of the plan's areas */
};

/* Whether the arena grows by the strides of its ranges, session for session (a range whose stride is no multiple of the
 * alignment within one alignment); a difference is printed to stderr under title, with NULL nowhere. */
bool test_session_growth_is_listed(const char *title,
				   const struct session_range *ranges,
				   uint32_t range_count,
				   const struct test_session_arenas *arenas);

/* Whether the ranges, each with a slot for every session of the greater count, share no byte and end inside the arena,
 * and each one's units fit its stride: so no slot holds a byte of another. The first that does not is printed. */
bool test_session_ranges_are_apart(const char *title,
				   const struct session_range *ranges,
				   uint32_t range_count,
				   const struct test_session_arenas *arenas);

#endif
