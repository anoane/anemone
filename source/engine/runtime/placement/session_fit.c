/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "session_fit.h"

#include <string.h>

#include "engine/backend/backend_seam.h"
#include "engine/storage/load/loader.h"
#include "placement.h"

#define FIT_BISECTION_PARTS 2u /* each trial halves the counts left */

result_status session_fit(const struct session_fit_cards *cards,
			  const struct program_limits *limits)
{
	if (cards == NULL || limits == NULL || cards->model == NULL ||
	    cards->pack == NULL || cards->card_of_unit == NULL ||
	    cards->budget_bytes_of_card == NULL || cards->card_count == 0 ||
	    cards->card_count > BACKEND_MAXIMUM_CARDS)
		return STATUS_INVALID_ARGUMENT;
	const struct model_program_operations *const model = cards->model;
	uint64_t weight_budget[BACKEND_MAXIMUM_CARDS] = { 0 };
	memcpy(weight_budget, cards->budget_bytes_of_card,
	       cards->card_count * sizeof(weight_budget[0]));
	const struct placement_record placement = { cards->card_of_unit,
						    cards->unit_count,
						    cards->card_count };
	uint32_t on_demand = 0;
	result_status status = STATUS_OK;
	for (uint32_t pass = 0;
	     pass < PLACEMENT_STATE_PASSES && status == STATUS_OK; pass++) {
		status = cards->layout_text != NULL ?
				 placement_from_layout_text(
					 cards->pack, cards->layout_text,
					 weight_budget, cards->card_count,
					 cards->unit_count,
					 cards->card_of_unit) :
				 placement_fill_in_order(
					 cards->pack, weight_budget,
					 cards->card_count, cards->unit_count,
					 cards->card_of_unit, &on_demand);
		for (uint32_t card = 0;
		     card < cards->card_count && status == STATUS_OK; card++) {
			uint64_t state_bytes = 0;
			status = model->state_byte_count(cards->pack,
							 &placement, limits,
							 card, &state_bytes);
			weight_budget[card] =
				cards->budget_bytes_of_card[card] >
						state_bytes ?
					cards->budget_bytes_of_card[card] -
						state_bytes :
					0;
		}
	}
	uint64_t pinned_bytes = 0;
	if (status == STATUS_OK)
		status = model->state_byte_count(cards->pack, &placement,
						 limits,
						 PLACEMENT_IN_HOST_MEMORY,
						 &pinned_bytes);
	if (status == STATUS_OK && pinned_bytes != 0)
		status =
			STATUS_OUT_OF_MEMORY; /* a routed expert in host memory */
	struct load_layout *probe_layout = NULL;
	struct model_plan *probe_plan = NULL;
	if (status == STATUS_OK)
		status = load_layout_create(cards->pack, cards->card_of_unit,
					    cards->unit_count,
					    cards->card_count, &probe_layout);
	if (status == STATUS_OK)
		status = model->plan_create(cards->pack, probe_layout, limits,
					    &probe_plan);
	if (status == STATUS_OK && cards->plan_grown != NULL)
		status = cards->plan_grown(probe_plan);
	bool is_over = false;
	for (uint32_t card = 0; status == STATUS_OK && card < cards->card_count;
	     card++) {
		uint64_t arena_bytes = 0;
		status =
			model->arena_byte_count(probe_plan, card, &arena_bytes);
		if (status == STATUS_OK && cards->room_bytes_of_card != NULL)
			cards->room_bytes_of_card[card] =
				(int64_t)cards->budget_bytes_of_card[card] -
				(int64_t)arena_bytes;
		is_over = is_over ||
			  (status == STATUS_OK &&
			   arena_bytes > cards->budget_bytes_of_card[card]);
	}
	status = status == STATUS_OK && is_over ? STATUS_OUT_OF_MEMORY : status;
	model->plan_destroy(probe_plan);
	load_layout_destroy(probe_layout);
	return status;
}

/* The most sessions that fit, of most at most, where fits of them do: by steps that double while they fit, then by
 * halves of what is left, for a machine holds few of the counts a server may have */
static uint32_t most_from(const struct session_fit_cards *cards,
			  const struct program_limits *limits, uint32_t fits,
			  uint32_t most)
{
	struct program_limits trial = *limits;
	uint32_t refused = most + 1u,
		 step = 1u; /* refused: a count that does not fit */
	while (refused - fits > 1u) {
		const uint32_t half = (refused - fits) / FIT_BISECTION_PARTS;
		const bool is_step = step < half;
		trial.session_capacity = fits + (is_step ? step : half);
		if (session_fit(cards, &trial) != STATUS_OK) {
			refused = trial.session_capacity;
			continue;
		}
		fits = trial.session_capacity;
		step = is_step ? step + step : step;
	}
	return fits;
}

uint32_t session_fit_most(const struct session_fit_cards *cards,
			  const struct program_limits *limits, uint32_t most,
			  result_status *refusal_out)
{
	if (limits == NULL || most == UINT32_MAX || refusal_out == NULL)
		return 0;
	/* one session first: a refusal other than memory there is the placement's own, which no count changes */
	struct program_limits trial = *limits;
	trial.session_capacity = 1u;
	const result_status status = most != 0u ? session_fit(cards, &trial) :
						  STATUS_OUT_OF_MEMORY;
	*refusal_out = status != STATUS_OUT_OF_MEMORY ? status : STATUS_OK;
	return status == STATUS_OK ? most_from(cards, limits, 1u, most) : 0u;
}

/* One round of session_fit_images, with the windows of limits: the layout's card, then each other one of card_mask,
 * takes best's place where it holds more sessions than best does; of the others equal in sessions the one with more
 * room. */
static void encoder_round(const struct session_fit_cards *cards,
			  const struct program_limits *limits, uint32_t most,
			  uint32_t card_mask, char *text, size_t capacity,
			  struct image_fit *best)
{
	int64_t room[BACKEND_MAXIMUM_CARDS] = { 0 }, best_room = 0;
	const uint32_t stated = best->stated_card;
	bool is_moved = false; /* by this round, off the layout's card */
	struct session_fit_cards own = *cards;
	own.room_bytes_of_card = room;
	for (uint32_t turn = 0; turn <= cards->card_count; turn++) {
		const uint32_t card = turn == 0 ? stated : turn - 1u;
		struct program_limits trial = *limits;
		trial.session_capacity = best->sessions + (is_moved ? 0u : 1u);
		if (trial.session_capacity > most ||
		    (turn != 0 &&
		     (card == stated || (card_mask >> card & 1u) == 0 ||
		      !placement_vision_moved(cards->layout_text, card, text,
					      capacity))))
			continue;
		own.layout_text = turn == 0 ? cards->layout_text : text;
		if (session_fit(&own, &trial) != STATUS_OK)
			continue;
		trial.session_capacity =
			most_from(&own, limits, trial.session_capacity, most);
		if (session_fit(&own, &trial) != STATUS_OK ||
		    (trial.session_capacity == best->sessions &&
		     room[card] <= best_room))
			continue;
		best->card = card;
		best->rows = limits->image_rows;
		best->sessions = trial.session_capacity;
		best_room = room[card];
		is_moved = turn != 0;
	}
}

struct image_fit session_fit_images(const struct session_fit_cards *cards,
				    const struct program_limits *limits,
				    uint32_t most,
				    const struct image_choices *choices,
				    char *text_out, size_t capacity)
{
	struct image_fit best = { .rows = choices->rows_most };
	const bool is_named =
		cards->layout_text != NULL &&
		placement_vision_card(cards->layout_text, &best.stated_card);
	const uint32_t card_mask = is_named ? choices->card_mask : 0u;
	struct program_limits own = *limits;
	best.card = best.stated_card;
	own.image_rows = choices->rows_most;
	encoder_round(cards, &own, most, 0u, text_out, capacity, &best);
	best.stated_sessions = best.sessions;
	if (card_mask != 0)
		encoder_round(cards, &own, most, card_mask, text_out, capacity,
			      &best);
	const uint32_t whole_sessions = best.sessions;
	own.image_rows = choices->rows_least;
	if (choices->rows_least < choices->rows_most)
		encoder_round(cards, &own, most, card_mask, text_out, capacity,
			      &best);
	struct session_fit_cards placed = *cards;
	if (best.card != best.stated_card &&
	    placement_vision_moved(cards->layout_text, best.card, text_out,
				   capacity))
		placed.layout_text = text_out;
	if (best.sessions == whole_sessions)
		return best;
	/* the least windows won: larger ones as long as they hold as many */
	own.session_capacity = best.sessions;
	own.image_rows = best.rows + choices->rows_granule;
	while (own.image_rows < choices->rows_most &&
	       session_fit(&placed, &own) == STATUS_OK) {
		best.rows = own.image_rows;
		own.image_rows += choices->rows_granule;
	}
	return best;
}
