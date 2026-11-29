/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * storage_autotune_load.h: the load stage of anemone autotune (storage_autotune_load.c): its command, its profile
 * section's check, its grid, verdict, cooling and process counters.
 */
#ifndef STORAGE_AUTOTUNE_LOAD_H
#define STORAGE_AUTOTUNE_LOAD_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "engine/storage/profile/storage_profile.h"
#include "storage_autotune.h"

/* anemone autotune PACK --stage=load (storage_autotune_load.c): the load stage (it reads nothing of the context). */
int storage_autotune_load_cli(int count, char **arguments,
			      const struct storage_autotune_context *autotune);
bool storage_autotune_load_current(
	const char *source, const char *profile, bool external,
	const struct storage_autotune_context *autotune,
	char reason[STORAGE_PROFILE_REASON_BYTES]);
/* The load stage's grid (17 Nov 2026): its AUTOTUNE_LOAD_GRID_CELLS arms (readers a copy x piece) run in a fixed
 * balanced order, then once more in the reverse order, AUTOTUNE_LOAD_GRID_POINTS points; autotune_load_arm_of gives
 * grid point index's arm. autotune_load_grid_rank ranks every arm by the mean of its two points' rates (GB/s, in grid
 * point order) and returns the challenger: the fastest arm other than serving's default (*fallback), a mean equal to
 * another's going to the simpler arm; each arm by the index of its point in the first pass. */
#define AUTOTUNE_LOAD_GRID_CELLS \
	35u /* readers 0, 1, 2, 3, 4, 6, 8 x pieces 4 to 64 MiB */
#define AUTOTUNE_LOAD_GRID_PASSES 2u
#define AUTOTUNE_LOAD_GRID_POINTS \
	(AUTOTUNE_LOAD_GRID_CELLS * AUTOTUNE_LOAD_GRID_PASSES)
void autotune_load_arm_of(uint32_t index, uint32_t *readers,
			  uint32_t *piece_mib);
uint32_t autotune_load_grid_rank(const double rates[AUTOTUNE_LOAD_GRID_POINTS],
				 uint32_t *fallback);
/* The load stage's confirmation verdict over the rates of its eight points in order, A D D A D A A D: the challenger
 * (A), the default (D). The higher mean wins even inside the noise (the owner's rule, 29 Oct 2026); means equal at the
 * reported precision (AUTOTUNE_LOAD_RATE_SCALE: GB/s to three decimals) go to the simpler arm (default_simpler: the
 * default has fewer readers a copy, no cap counting as the most, or as many and a smaller piece). The spread (the
 * larger of the two arms' ranges over their means) and the margin (the challenger's mean over the default's, less one)
 * are recorded beside the choice; a spread over AUTOTUNE_LOAD_SPREAD_BOUND is flagged, never refused: the verdict
 * stands and the points want a look before --qualify (the load stage's first real run, 15 Nov 2026: one cold point gave
 * a spread of 137 %). Both arms sit at the same mean position, so a linear drift cancels (a grid run of 15 Nov 2026: a
 * 4-point spread of 5.70 %). */
#define AUTOTUNE_LOAD_ABBA_POINTS 8u
#define AUTOTUNE_LOAD_RATE_SCALE 1000.0
#define AUTOTUNE_LOAD_SPREAD_BOUND 0.25 /* an arm's range over its mean */
struct autotune_load_verdict {
	double spread, margin;
	bool exact_tie, default_wins, spread_over_bound;
};
void autotune_load_verdict(const double rates[AUTOTUNE_LOAD_ABBA_POINTS],
			   bool default_simpler,
			   struct autotune_load_verdict *verdict);
/* Before each point the load stage waits until every NVMe drive's composite is below AUTOTUNE_LOAD_COOL_MILLICELSIUS
 * (the 9100 PRO warns at 83.85 C), at most AUTOTUNE_LOAD_COOL_SECONDS_MOST and never past the lease; a stop signal or
 * the lease's end during the wait leaves the point unmeasured. autotune_load_drives_cool says whether drives are cool;
 * autotune_load_cool_end gives the latest end of a wait begun at begin (nanoseconds, autotune_now_nanoseconds): the
 * bound later, or the lease's deadline when it comes first. */
#define AUTOTUNE_LOAD_COOL_MILLICELSIUS 60000
#define AUTOTUNE_LOAD_COOL_SECONDS_MOST 180u
bool autotune_load_drives_cool(const struct autotune_drives *drives);
uint64_t autotune_load_cool_end(uint64_t begin, uint64_t deadline);
/* A load point's process counters (the load stage's, and tools/measure/load_arena_probe's): user and system CPU apart
 * (getrusage), and the /proc/vmstat counters of the arena's first touch, autotune_load_vmstat_names, each with its bit
 * in vmstat_read (a counter the kernel lacks is recorded as missing: null). autotune_load_counters_since gives the
 * counters since before; autotune_load_counters_json writes them as ,"user_nanoseconds":...,"vmstat":{...}. */
#define AUTOTUNE_LOAD_VMSTAT_COUNTERS 5u
extern const char *const
	autotune_load_vmstat_names[AUTOTUNE_LOAD_VMSTAT_COUNTERS];
struct autotune_load_counters {
	uint64_t user_nanoseconds, system_nanoseconds;
	uint64_t vmstat[AUTOTUNE_LOAD_VMSTAT_COUNTERS];
	uint32_t vmstat_read;
};
void autotune_load_counters_read(struct autotune_load_counters *counters);
void autotune_load_counters_since(const struct autotune_load_counters *before,
				  struct autotune_load_counters *since);
void autotune_load_counters_json(FILE *output,
				 const struct autotune_load_counters *counters);

#endif
