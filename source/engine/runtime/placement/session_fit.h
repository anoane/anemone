/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef SESSION_FIT_H
#define SESSION_FIT_H
/*
 * session_fit.h: serve's --session_slots=max (owner, 8 Nov 2026), the most sessions of a context the cards hold,
 * found by the placement a serve makes (cli_run.c) before anything is loaded. A count fits when:
 *   - the placement passes place every unit: the layout text, or the fill in card order, each pass in the budgets
 *     less the state the pass before gives each card;
 *   - no state needs page-locked host memory;
 *   - the layout and the plan are made, grown as the open grows it (plan_grown), and every card's arena is within
 *     its budget.
 * Host only: the plan is made and destroyed, and no card is opened. The model's placement test calls these.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "models/model_program.h"
#include "engine/program/program_records.h"
#include "engine/formats/pack/pack.h"
#include "common/status.h"

struct session_fit_cards {
	const struct model_program_operations *model;
	const struct pack_record *pack;
	const char *layout_text; /* NULL: the fill in card order */
	/* each card's budget: its free memory less the backend's reserve and what is kept free */
	const uint64_t *budget_bytes_of_card;
	uint32_t card_count, unit_count;
	uint32_t *card_of_unit; /* scratch of unit_count entries; holds the last count's placement */
	/* NULL, or where each fit that makes a plan leaves every card's budget less its arena (below 0: over it) */
	int64_t *room_bytes_of_card;
	/* NULL, or what the open adds to a plan's arenas after plan_create (cli_fit.c: the original head offload's
	 * shards and flight banks), so the fit sees the arenas that are opened; its refusal is the plan's own */
	MUST_CHECK result_status (*plan_grown)(struct model_plan *plan);
};

/* STATUS_OK when limits' session_capacity sessions fit (the header comment), STATUS_OUT_OF_MEMORY when they do not: a
 * placement pass misses a budget, a state needs host memory, or an arena passes its card's budget. Any other status
 * is a refusal of the placement, the limits or the plan (a layout text, a device-draft card rule), which no count
 * changes. */
MUST_CHECK result_status session_fit(const struct session_fit_cards *cards,
				     const struct program_limits *limits);

/* The most sessions, 1 to most, that fit with limits' other values, by steps that double and then by halves (the fit
 * re-cuts per count, so a count past a refused one is not searched; a trial count's refusal is taken as not fitting);
 * the count returned fits. 0 when not even one does: then *refusal_out is one session's refusal other than
 * STATUS_OUT_OF_MEMORY, else STATUS_OK. */
uint32_t session_fit_most(const struct session_fit_cards *cards,
			  const struct program_limits *limits, uint32_t most,
			  result_status *refusal_out);

/* What a layer split's images may give up for sessions (serve): the encoder's card and rows of the sessions' windows */
struct image_choices {
	uint32_t card_mask; /* the cards the encoder may go to; 0: it stays where the layout has it */
	uint32_t rows_least, rows_most,
		rows_granule; /* of a session's window (model_encoder.h); one size: fixed */
};
struct image_fit {
	uint32_t stated_card, stated_sessions; /* rows_most rows */
	uint32_t card, rows, sessions; /* the choice */
};
/* The choice with which the most sessions of limits fit, of most at most (limits' own session count and image_rows are
 * not read): the encoder leaves the layout's card where another holds more (the one with the most of them, of equal
 * ones the one with the most room left), and the windows are below rows_most only where that wins a session more, then
 * as large as those sessions leave them. text_out, of capacity bytes, gets the layout text with "vision" on the
 * choice's card; its content is unspecified where that is the stated one. Without a layout text, or with one that names
 * no "vision", both cards are 0 and the windows alone are chosen. */
struct image_fit session_fit_images(const struct session_fit_cards *cards,
				    const struct program_limits *limits,
				    uint32_t most,
				    const struct image_choices *choices,
				    char *text_out, size_t capacity);
#endif
