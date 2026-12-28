/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_arena_names.h: the areas of a card's state that no record of a serve's programs names. Such an area costs
 * memory of every start and holds nothing: a session may be refused for it. Test support: no part of the engine.
 *
 * Contract:
 *   - The programs are all that one serve prepares, text and image, over the card's plan. Named is an arena offset that
 *     stands in a launch's record on that card; in a copy's, the source and destination in the card's own arena and the
 *     two address words (an offset in a peer's arena is the peer's); and a program's kept windows
 *     (struct window_checkpoint), which the step driver copies itself.
 *   - An area begins at an offset of the plan's card or its stage's (ds41f_arena_names.c's tables: the arrays, each
 *     layer's session areas, the workspaces, the exchanges) and ends where the next one begins. It counts as named
 *     where an offset inside it is, or where it lies inside a workspace whose first byte is: areas share bytes. A
 *     channel's ring banks are one area, and its largest bank another.
 *   - The areas from state_end on are not looked at: the decode lane's and an image encoder's are their own programs'.
 *   - Not seen: how far a kernel goes from the offset it is given, so an area too long for its launches passes.
 *   - One name's areas (every channel's inboxes, every layer's ring) that together hold no more than
 *     DS41F_ARENA_NAMES_UNNAMED_MOST_BYTES on a card are passed over: a few rows' slots that another serve of the same
 *     plan takes. So are those of the table of what a start may leave without a name, each with its reason.
 */
#ifndef DS41F_ARENA_NAMES_H
#define DS41F_ARENA_NAMES_H

#include <stdint.h>

#include "engine/program/program_records.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_stage.h"

#define DS41F_ARENA_NAMES_UNNAMED_MOST_BYTES (8ull << 20u)

/* The areas of the state of plan's card, launches at `card` of the programs (NULL: none), that none of their records
 * names, each printed to stderr under title; state_end: where the areas of these programs end; stage: the card's, or
 * NULL where it has none. */
uint32_t
ds41f_arena_names_missing(const struct ds41f_card *plan, uint64_t state_end,
			  const struct ds41f_tp2_stage_plan *stage,
			  uint32_t card,
			  const struct execution_program *const *programs,
			  uint32_t program_count, const char *title);

#endif
