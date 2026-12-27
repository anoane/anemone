/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The runs of an elastic arena (backend_seam.h's arena_hold and arena_drop) for a backend that counts holds: each
 * stretch of unbacked granules of one hold is one run, which stays backed until no granule of it is held. */
#ifndef ARENA_RUNS_H
#define ARENA_RUNS_H

#include <stdbool.h>
#include <stdint.h>

#define ARENA_RUNS_GRANULES 1024u

struct arena_runs {
	uint32_t run_of[ARENA_RUNS_GRANULES]; /* 0: unbacked */
	uint32_t last_run;
};

/* Behind a hold of granules [first, first + count) */
static inline void arena_runs_held(struct arena_runs *runs, uint64_t first,
				   uint64_t count)
{
	bool goes_on = false;
	for (uint64_t granule = first; granule < first + count; granule++) {
		const bool is_backed = runs->run_of[granule] != 0;
		runs->last_run += is_backed || goes_on ? 0u : 1u;
		runs->run_of[granule] = is_backed ? runs->run_of[granule] :
						    runs->last_run;
		goes_on = !is_backed;
	}
}

/* Behind a drop of granules [first, first + count), holds the counts it left */
static inline void arena_runs_dropped(struct arena_runs *runs,
				      const uint32_t *holds, uint64_t first,
				      uint64_t count)
{
	for (uint64_t granule = first; granule < first + count; granule++) {
		const uint32_t run = runs->run_of[granule];
		bool is_kept = run == 0;
		for (uint32_t other = 0; other < ARENA_RUNS_GRANULES; other++)
			is_kept = is_kept || (runs->run_of[other] == run &&
					      holds[other] != 0);
		for (uint32_t other = 0;
		     !is_kept && other < ARENA_RUNS_GRANULES; other++)
			runs->run_of[other] = runs->run_of[other] == run ?
						      0 :
						      runs->run_of[other];
	}
}

/* The granules that are backed and that no slot holds */
static inline uint32_t arena_runs_unheld(const struct arena_runs *runs,
					 const uint32_t *holds)
{
	uint32_t unheld = 0;
	for (uint32_t granule = 0; granule < ARENA_RUNS_GRANULES; granule++)
		unheld += runs->run_of[granule] != 0 && holds[granule] == 0 ?
				  1u :
				  0u;
	return unheld;
}

#endif
