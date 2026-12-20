/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * step_stats.h: what the step driver writes per card for the stats.
 */
#ifndef STEP_STATS_H
#define STEP_STATS_H

#include <stdbool.h>
#include <stdint.h>

#include "engine/backend/backend_seam.h"

struct engine_card_stats {
	uint32_t engine_index, backend_index;
	struct card_description_record description;
	uint64_t layer_mask, head_mask, arena_bytes;
	bool holds_draft, free_memory_available, busy_available;
	uint64_t pool_held_bytes,
		pool_budget_bytes; /* the elastic pool's (step_pool_card_bytes) */
	uint64_t steps, visits, busy_ns;
	uint64_t busy_observed_ns; /* coherent busy counter's own refresh time; zero while publication contends */
};

#endif
