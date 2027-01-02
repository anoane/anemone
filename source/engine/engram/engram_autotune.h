/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * engram_autotune.h: the Engram stage of anemone autotune (engram_autotune.c): its command, its profile section's
 * check, its levels, verdict, traces, walks, arms, points, state and selection.
 */
#ifndef ENGRAM_AUTOTUNE_H
#define ENGRAM_AUTOTUNE_H

#include <stdbool.h>
#include <stdint.h>

#include "engine/storage/profile/storage_profile.h"
#include "engine/storage/autotune/storage_autotune.h"
#include "engine/storage/io/storage_flight.h"
#include "common/status.h"
#include "engram.h"
#include "engine/storage/storage_seam.h"
#include "engram_disk.h"

bool storage_autotune_engram_current(
	const char *source, const char *profile, bool external,
	const struct storage_autotune_context *autotune,
	char reason[STORAGE_PROFILE_REASON_BYTES]);
/* anemone autotune PACK --stage=engram (engram_autotune.c): the Engram stage, and what its test reaches. Its flights
 * read within the context's card wait, serving's. */
int storage_autotune_engram_cli(int count, char **arguments,
				const struct storage_autotune_context *autotune);
#define AUTOTUNE_ENGRAM_TRACES_MOST \
	16u /* --tokens files: the stage's own most */
#define AUTOTUNE_ENGRAM_LEVELS 8u /* D1, D2, D4, D8, P1, P2, M, F */
#define AUTOTUNE_ENGRAM_FRONT_ROWS 8192u
#define AUTOTUNE_ENGRAM_ABBA_POINTS 4u
/* one lease bound for the Engram stage: its default is its most */
#define AUTOTUNE_ENGRAM_SECONDS_MOST AUTOTUNE_SECONDS_DEFAULT
#define AUTOTUNE_ENGRAM_GRID_POINTS \
	32u /* threads 1-4 x spin 0, 50, 200, 1000 us x pin 0, 1 */
#define AUTOTUNE_ENGRAM_GRID_MOST \
	(STORAGE_FLIGHT_METHODS * AUTOTUNE_ENGRAM_GRID_POINTS)
#define AUTOTUNE_ENGRAM_POINTS_MOST \
	(2u * AUTOTUNE_ENGRAM_GRID_MOST + 2u * AUTOTUNE_ENGRAM_ABBA_POINTS)
#define AUTOTUNE_ENGRAM_WARMUP_SIDES \
	2u /* before grid and re-measured points, before the A D D A */
#define AUTOTUNE_ENGRAM_SPREAD_BOUND \
	0.10 /* an arm's range of its two costs over their mean */
#define AUTOTUNE_ENGRAM_COST_SCALE \
	0.01 /* the reported precision: 0.1 us, in ns */
#define AUTOTUNE_ENGRAM_CORES_SCALE 100.0 /* cores to two decimals */
/* The Engram stage's A D D A verdict over the first table's p50 (ns) of each level at its four points (point-major:
 * [point * AUTOTUNE_ENGRAM_LEVELS + level]), in order: the
 * challenger (the fastest grid arm other than serving's default), the default, the default, the challenger; and each
 * point's cores (CPU over wall). An arm's cost is the geometric mean over the levels of its two points' mean, so each
 * level counts by its relative change (levels range from microseconds to tens of milliseconds). (b) A level whose mean
 * is slower than the default's by more than that level's own spread (the larger of the two arms' ranges over their
 * means) blocks the challenger: blocked_by names the first, AUTOTUNE_ENGRAM_LEVELS for none (per-split-axes: balanced
 * holds no measured loss). (a) Otherwise the lower cost wins even inside the noise (the owner's rule, 29 Oct 2026). (c)
 * Costs equal at the reported precision go to fewer cores, then to the default. The margin (the default's cost over
 * the challenger's, less one) and the spread (the larger arm's range of its two points' costs over their mean) are
 * recorded beside the choice; a spread over AUTOTUNE_ENGRAM_SPREAD_BOUND is flagged, never refused. */
struct autotune_engram_verdict {
	double challenger_cost, default_cost, margin, spread;
	double level_loss[AUTOTUNE_ENGRAM_LEVELS],
		level_spread[AUTOTUNE_ENGRAM_LEVELS];
	uint32_t blocked_by;
	bool exact_tie, default_holds, spread_over_bound;
};
void autotune_engram_verdict(const double first_ns[AUTOTUNE_ENGRAM_ABBA_POINTS *
						   AUTOTUNE_ENGRAM_LEVELS],
			     const double cores[AUTOTUNE_ENGRAM_ABBA_POINTS],
			     struct autotune_engram_verdict *verdict);
/* With no paths use the sample. The trace holds token ids (little-endian uint32, one case per file), rows from the
 * pack's hashing constants ([token][table][rows a token], engram_row_ids_entry's order, every case from its own start),
 * the distinct (table, block) pairs they read, and the identity of the files (the SHA-256 of their SHA-256s in
 * order). No token is recorded anywhere else. A refusal names the file at fault: *failed is its index (count when
 * none is, memory). */
struct autotune_engram_trace {
	uint64_t *row_ids;
	uint32_t case_first[AUTOTUNE_ENGRAM_TRACES_MOST + 1u];
	uint32_t cases, tokens, references_per_token;
	uint64_t unique_blocks;
	char identity[SHA256_HEX_BYTES];
};
MUST_CHECK result_status autotune_engram_trace_open(
	const char *const *paths, uint32_t count,
	const struct engram_record *engram, struct autotune_engram_trace *trace,
	uint32_t *failed);
void autotune_engram_trace_close(struct autotune_engram_trace *trace);
/* A stream's walk: steps of rows_per_step consecutive tokens of a case (a short case, or a case's end, gives fewer),
 * the cases from first_case on and around, each once. */
struct autotune_engram_walk {
	uint32_t first_case, rows_per_step, walked, offset;
};
bool autotune_engram_walk_next(const struct autotune_engram_trace *trace,
			       struct autotune_engram_walk *walk,
			       uint32_t *first_token, uint32_t *rows);
/* The row a point reads for row_id of a table of row_count rows: its block moved by shift_blocks whole blocks around
 * the table, the row's place in its block kept; a row that would land behind the table's last row stays. */
uint64_t autotune_engram_rotated(uint64_t row_id, uint64_t shift_blocks,
				 uint64_t row_count);
/* One arm of the grid, by its index: threads a copy, the completion spin window, pinning. */
struct autotune_engram_arm {
	uint32_t threads_per_copy, spin_us, pin, method;
};
void autotune_engram_arm_of(uint32_t arm_index,
			    struct autotune_engram_arm *arm);
enum autotune_engram_phase {
	AUTOTUNE_ENGRAM_WARMUP,
	AUTOTUNE_ENGRAM_GRID,
	AUTOTUNE_ENGRAM_REMEASURE,
	AUTOTUNE_ENGRAM_ADDA,
	AUTOTUNE_ENGRAM_PHASES
};
/* Why a point is disturbed: a ring retired, a read failed (another copy, or the waiter's fallback, gave its block), a
 * copy left failed, a drive over the stage's temperature bound. */
enum autotune_engram_disturbance {
	AUTOTUNE_ENGRAM_QUIET,
	AUTOTUNE_ENGRAM_RETIREMENT,
	AUTOTUNE_ENGRAM_FAILED_READ,
	AUTOTUNE_ENGRAM_FAILED_COPY,
	AUTOTUNE_ENGRAM_HOT_DRIVE,
	AUTOTUNE_ENGRAM_DISTURBANCES
};
struct autotune_engram_level {
	uint64_t steps, rows, wall_ns, first_p50_ns, first_p99_ns,
		first_p999_ns, all_p50_ns, all_p99_ns;
};
struct autotune_engram_point {
	struct autotune_engram_arm arm;
	uint32_t phase, arm_index, rotation, disturbance, retirements,
		plain_rings;
	uint64_t cpu_ns, wall_ns, answered, failed_reads;
	uint64_t copy_reads[STORAGE_MAXIMUM_COPIES];
	struct autotune_engram_level levels[AUTOTUNE_ENGRAM_LEVELS];
	struct autotune_drives before, after;
};
/* One point (point->arm set): a flight of serving's shape (the autotune context's) over
 * the store's copies with the arm's parameters, its I/O threads pinned where storage_flight_queue_cpu says when the arm
 * pins, the trace at rotation, every level, and with check the identity check, which refuses a difference
 * (STATUS_CORRUPT_PACK, one line naming the point, level, table and step). Every copy starts the point unfailed. */
MUST_CHECK result_status autotune_engram_point_measure(
	struct engram_disk *disk, const struct autotune_engram_trace *trace,
	const struct storage_autotune_context *autotune, uint32_t rotation,
	bool check, struct autotune_engram_point *point);
/* The stage's resumable progress: its identity (the pack, the copies' keys in order, the trace, the flight shape, the
 * order's seed), the last warm-up on each side (before grid and re-measured points, before the A D D A), every
 * point. */
struct autotune_engram_state {
	uint32_t schema, copy_count, steps, slots, point_count, warmup_count;
	uint32_t methods; /* one bit per available flight method */
	char pack_identity[SHA256_HEX_BYTES], trace_identity[SHA256_HEX_BYTES];
	char keys[STORAGE_MAXIMUM_COPIES][SHA256_HEX_BYTES];
	uint64_t file_byte_count, seed;
	struct autotune_engram_point warmups[AUTOTUNE_ENGRAM_WARMUP_SIDES];
	struct autotune_engram_point points[AUTOTUNE_ENGRAM_POINTS_MOST];
};
/* The next point from the points done: the grid's arms in the seeded order, then each disturbed grid point's arm once
 * more, then the A D D A of the fastest arm with an undisturbed point other than the default against the default, a
 * slot at a time: a disturbed A D D A point is measured again in its slot, the order kept, and a slot disturbed twice
 * ends the A D D A (the default holds: autotune_engram_select). False when none is left, or with *refusal when the
 * default or every other arm has no undisturbed point. */
bool autotune_engram_next(const struct autotune_engram_state *state,
			  uint32_t *arm_index, uint32_t *phase,
			  const char **refusal);
/* The selection once the schedule is done: the challenger, the grid's and its re-measured points (measured), the point
 * holding each A D D A slot in order (slots, held of them) and the verdict over them (autotune_engram_verdict). When a
 * slot was disturbed twice (held below AUTOTUNE_ENGRAM_ABBA_POINTS, adda_disturbed_twice) the default holds, its reason
 * named, and the verdict's costs are not computed (zero). False with *refusal when no arm ranks, false alone while
 * points remain. */
struct autotune_engram_selection {
	struct autotune_engram_verdict verdict;
	uint32_t challenger, measured, held;
	uint32_t slots[AUTOTUNE_ENGRAM_ABBA_POINTS];
	bool adda_disturbed_twice;
};
bool autotune_engram_select(const struct autotune_engram_state *state,
			    struct autotune_engram_selection *selection,
			    const char **refusal);
/* The prior progress at path into state when it is this user's, whole, of the same identity and in the schedule's
 * order; else state is left as it was. */
void autotune_engram_state_resume(const char *path,
				  struct autotune_engram_state *state);

#endif
