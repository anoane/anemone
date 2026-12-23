/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* image_encoder_place_test: where a layer split's image encoder goes and how many image rows its sessions hold
 * (session_fit_images, and a serve's own choice, images_placed: --image_encoder_by_fit, --image_session_rows). A small
 * pack laid out as a model's, and a model whose arenas are whole blocks: a card's weights, a block a session, on card 0
 * a block more a session for every ROWS_A_BLOCK rows of its window, and the encoder's where the plan's layout put the
 * vision unit; so each count below is worked out by hand. A context, where one is given, makes a session's block one
 * for each CONTEXT_A_BLOCK of its tokens. No card is opened. */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/status.h"
#include "engine/cli/cli.h"
#include "engine/cli/cli_state.h"
#include "engine/formats/pack/pack.h"
#include "engine/runtime/placement/placement.h"
#include "engine/runtime/placement/session_fit.h"
#include "engine/storage/load/loader.h"
#include "engine/storage/storage_seam.h"
#include "models/model_options.h"
#include "models/model_program.h"
#include "support/memory_storage.h"
#include "support/pack_builder.h"
#include "support/test_no_model.h"

#define PLACE_CARDS 4u
#define MOST_ASKED 32u
#define ENCODER_BLOCKS 4u
#define ROWS_A_BLOCK 100u
#define FEWEST_ROWS 100u /* 2 blocks a session on card 0 */
#define MOST_ROWS 300u /* 4 */
#define MOST_FILLED 4u
#define FILL_BUDGET_BLOCKS \
	41u /* 28 for the units and the encoder, 13 for the sessions */
#define STEP_ROWS 1024u
#define SERVE_BUDGET_BLOCKS 116u /* 12, and two sessions of 52 */
#define SERVE_WINDOW_ROWS 5120u
#define SERVE_WINDOW_SESSIONS 2u
#define ORDER_COUNT 2u /* the CMP orders a folder's salt is taken with */
#define CARDS_ALIKE 7u /* the cards of card 0's arithmetic class: 0 to 2 */
#define EVERY_CARD 15u
#define SPARE_BLOCKS \
	1u /* the last card's, for the setting that a fit may drop */
#define SEED 1u
#define BASE 10 /* of a setting's number */
#define BLOCKS(block_count) ((uint64_t)(block_count) * PACK_BLOCK_BYTES)
#define CONTEXT_A_BLOCK \
	4096u /* tokens of a session a block holds, begun ones too */
#define BLOCKS_AT_LIMIT 8u /* a session's at the context the reports ask from */
#define COUNT_OF(table) (sizeof(table) / sizeof((table)[0]))
#define TEXT_BEHIND                                                 \
	"; embedding: card 0; layers 0: card 0; layers 1: card 1; " \
	"layers 2: card 2; head: card 3"

/* The vision unit, the embedding, three layers and the head: with the text below card 0 holds 8 blocks of weights, one
 * of them the vision unit's, cards 1 and 2 5 each and card 3 6. */
#define STAGE(layer, block_count) \
	{ PLACEMENT_UNIT_STAGE, (layer), 1, (block_count) }
static const struct test_pack_unit_plan units[] = { STAGE(PACK_NO_LAYER, 1),
						    STAGE(PACK_NO_LAYER, 2),
						    STAGE(0, 5),
						    STAGE(1, 5),
						    STAGE(2, 5),
						    STAGE(PACK_NO_LAYER, 6) };
static const char stated_text[] = "vision: card 0" TEXT_BEHIND;

struct model_plan {
	uint64_t arena_bytes[PLACE_CARDS];
};

/* The split's setting that a fit may drop for a session (fit_spare_word), its variable and the value that drops it;
 * with it the last card's arena holds SPARE_BLOCKS more. NULL: none in this build. */
static uint32_t *spare_setting;
static uint32_t spare_dropped;

static void spare_setting_find(void)
{
	const struct model_options_operations *const options = model_options();
	const char *const word =
		options->splits[execution_placement].fit_spare_word;
	const char *const equals = word != NULL ? strchr(word, '=') : NULL;
	for (size_t row = 0; equals != NULL && row < options->option_count;
	     row++)
		if (strncmp(options->options[row].name, word,
			    (size_t)(equals - word) + 1u) == 0) {
			spare_setting = options->options[row].numbers;
			spare_dropped =
				(uint32_t)strtoul(equals + 1, NULL, BASE);
		}
}

static uint32_t failures;

static void expect(bool condition, const char *name, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: %s: %s\n", name, what);
		failures++;
	}
}

MUST_CHECK static result_status
state_bytes(const struct pack_record *of_pack,
	    const struct placement_record *placement,
	    const struct program_limits *limits, uint32_t card_index,
	    uint64_t *byte_count_out)
{
	(void)of_pack;
	(void)placement;
	*byte_count_out = card_index == PLACEMENT_IN_HOST_MEMORY ?
				  0u :
				  BLOCKS(limits->session_capacity);
	return STATUS_OK;
}

MUST_CHECK static result_status fake_plan_create(
	const struct pack_record *of_pack, const struct load_layout *placed,
	const struct program_limits *limits, struct model_plan **plan_out)
{
	(void)of_pack;
	struct model_plan *const made = calloc(1, sizeof(*made));
	if (made == NULL)
		return STATUS_OUT_OF_MEMORY;
	const uint32_t tokens = limits->context_token_limit;
	const uint32_t blocks =
		tokens == 0 ? 1u : (tokens - 1u) / CONTEXT_A_BLOCK + 1u;
	for (uint32_t card = 0; card < PLACE_CARDS; card++)
		made->arena_bytes[card] =
			placed->card_byte_count[card] +
			BLOCKS(limits->session_capacity) *
				(card == 0 ? blocks + limits->image_rows /
							      ROWS_A_BLOCK :
					     blocks) +
			(placed->card_of_extent[0] == card ?
				 BLOCKS(ENCODER_BLOCKS) :
				 0u) +
			(card + 1u == PLACE_CARDS && spare_setting != NULL &&
					 *spare_setting != spare_dropped ?
				 BLOCKS(SPARE_BLOCKS) :
				 0u);
	*plan_out = made;
	return STATUS_OK;
}

static void fake_plan_destroy(struct model_plan *made)
{
	free(made);
}

MUST_CHECK static result_status arena_bytes(const struct model_plan *made,
					    uint32_t card_index,
					    uint64_t *byte_count_out)
{
	*byte_count_out = made->arena_bytes[card_index];
	return STATUS_OK;
}

/* On card 0 a session takes 1 block with a window of 0 rows, 2 with 100, 3 with 200 and 4 with 300. */
#define NO_ROWS { CARDS_ALIKE, 0, 0, ROWS_A_BLOCK }
#define ROWS_100_TO_300 { CARDS_ALIKE, FEWEST_ROWS, MOST_ROWS, ROWS_A_BLOCK }
struct place_case {
	const char *name;
	uint32_t budget_blocks[PLACE_CARDS];
	uint32_t most;
	struct image_choices choices;
	struct image_fit fit; /* stated card and sessions; card, rows, sessions */
};
static const struct place_case place_cases[] = {
	{ "the card that holds the most sessions",
	  { 16, 16, 17, 40 },
	  MOST_ASKED,
	  NO_ROWS,
	  { 0, 4, 2, 0, 7 } },
	{ "a card outside the mask holds more",
	  { 16, 16, 17, 40 },
	  MOST_ASKED,
	  { EVERY_CARD, 0, 0, ROWS_A_BLOCK },
	  { 0, 4, 3, 0, 9 } },
	{ "the encoder may not move",
	  { 16, 16, 17, 40 },
	  MOST_ASKED,
	  { 0, 0, 0, ROWS_A_BLOCK },
	  { 0, 4, 0, 0, 4 } },
	{ "as many on two cards: the one with more room, the later",
	  { 16, 20, 21, 40 },
	  MOST_ASKED,
	  NO_ROWS,
	  { 0, 4, 2, 0, 9 } },
	{ "as many on two cards: the one with more room, the first",
	  { 16, 21, 20, 40 },
	  MOST_ASKED,
	  NO_ROWS,
	  { 0, 4, 1, 0, 9 } },
	{ "the sessions asked for fit already",
	  { 16, 21, 20, 40 },
	  4,
	  NO_ROWS,
	  { 0, 4, 0, 0, 4 } },
	{ "one more is asked for",
	  { 16, 16, 17, 40 },
	  5,
	  NO_ROWS,
	  { 0, 4, 2, 0, 5 } },
	{ "another card bounds the sessions",
	  { 30, 8, 30, 40 },
	  MOST_ASKED,
	  NO_ROWS,
	  { 0, 3, 0, 0, 3 } },
	{ "no session with it on its card",
	  { 12, 16, 17, 40 },
	  MOST_ASKED,
	  NO_ROWS,
	  { 0, 0, 2, 0, 5 } },
	{ "no session on any",
	  { 7, 16, 17, 40 },
	  MOST_ASKED,
	  NO_ROWS,
	  { 0, 0, 0, 0, 0 } },
	/* card 0: 12 blocks and 4 a session, 5; without the encoder 7 and 4, 6, or 7 and 2, 12 */
	{ "the least windows win sessions, larger ones hold fewer",
	  { 32, 30, 31, 40 },
	  MOST_ASKED,
	  ROWS_100_TO_300,
	  { 0, 5, 2, 100, 12 } },
	/* cards 1 and 2 hold 7 sessions, 2 with the encoder; card 0 would need 12 + 7 * 3 for 200 rows */
	{ "a block short of windows of 200 rows",
	  { 32, 12, 12, 40 },
	  MOST_ASKED,
	  ROWS_100_TO_300,
	  { 0, 5, 0, 100, 7 } },
	{ "windows as large as the sessions won leave them",
	  { 33, 12, 12, 40 },
	  MOST_ASKED,
	  ROWS_100_TO_300,
	  { 0, 5, 0, 200, 7 } },
	{ "the whole windows hold what is asked for",
	  { 32, 30, 31, 40 },
	  5,
	  ROWS_100_TO_300,
	  { 0, 5, 0, 300, 5 } },
	{ "the move alone is enough for what is asked for",
	  { 32, 30, 31, 40 },
	  6,
	  ROWS_100_TO_300,
	  { 0, 5, 2, 300, 6 } },
	{ "a window that is fixed",
	  { 32, 30, 31, 40 },
	  MOST_ASKED,
	  { CARDS_ALIKE, 200, 200, ROWS_A_BLOCK },
	  { 0, 6, 2, 200, 8 } },
};

static void budgets_take(size_t index, uint64_t *budgets)
{
	for (uint32_t card = 0; card < PLACE_CARDS; card++)
		budgets[card] = BLOCKS(place_cases[index].budget_blocks[card]);
}

static void place_cases_run(const struct session_fit_cards *given)
{
	static const struct image_choices filled_choices = ROWS_100_TO_300;
	static const struct image_fit filled = { 0, 3, 0, 200, 4 };
	const struct program_limits limits = { .session_capacity = 1u };
	uint64_t budgets[PLACE_CARDS];
	char text[sizeof(stated_text)], expected[sizeof(stated_text)];
	struct session_fit_cards own = *given;
	own.budget_bytes_of_card = budgets;
	for (size_t index = 0; index < COUNT_OF(place_cases); index++) {
		const struct place_case *const one = &place_cases[index];
		budgets_take(index, budgets);
		own.layout_text = stated_text;
		text[0] = 0;
		const struct image_fit fit =
			session_fit_images(&own, &limits, one->most,
					   &one->choices, text, sizeof(text));
		(void)snprintf(expected, sizeof(expected),
			       "vision: card %" PRIu32 TEXT_BEHIND,
			       one->fit.card);
		expect(memcmp(&fit, &one->fit, sizeof(fit)) == 0 &&
			       (fit.card == fit.stated_card ||
				strcmp(text, expected) == 0),
		       one->name,
		       "the encoder's card, the windows, the sessions with them and without, and the text");
	}
	/* without a text the units fill card 0 first, all 24 blocks: no card is named, the windows alone are chosen */
	budgets[0] = BLOCKS(FILL_BUDGET_BLOCKS);
	own.layout_text = NULL;
	const struct image_fit fit =
		session_fit_images(&own, &limits, MOST_FILLED, &filled_choices,
				   text, sizeof(text));
	expect(memcmp(&fit, &filled, sizeof(fit)) == 0, "no layout text",
	       "the encoder stays, the windows are chosen");
}

/* A serve's choice on the first case's budgets, cards 0 to 2 of one arithmetic class, windows of less than a block:
 * moved for max and for a count card 0 does not hold; the layout's card for a count it holds, with the knob at 0, for
 * another command and with a --layout of the user's */
struct serve_case {
	const char *name;
	uint32_t slots; /* 0: --session_slots=max */
	uint32_t by_fit;
	bool serves, has_layout, is_moved;
};
static const struct serve_case serve_cases[] = {
	{ "max", 0, 1, true, false, true },
	{ "a count card 0 does not hold", 5, 1, true, false, true },
	{ "a count card 0 holds", 4, 1, true, false, false },
	{ "--image_encoder_by_fit=0", 0, 0, true, false, false },
	{ "another command", 0, 1, false, false, false },
	{ "a layout of the user's", 0, 1, true, true, false },
};

/* A saved session's folder after a serve's choice: the salt of the layers' cards, by both CMP orders */
struct layers_salts {
	uint64_t of_order[ORDER_COUNT];
};
static struct layers_salts salts_of(const struct session_fit_cards *fit_cards,
				    const struct program_limits *limits)
{
	struct layers_salts salts = { { 0 } };
	expect(session_fit(fit_cards, limits) == STATUS_OK,
	       fit_cards->layout_text, "the layout places every unit");
	cmp_order = CMP_ORDER_REFERENCE;
	salts.of_order[0] = placed_layers_salt(fit_cards->pack,
					       fit_cards->card_of_unit, SEED);
	cmp_order = CMP_ORDER_RELAXED;
	salts.of_order[1] = placed_layers_salt(fit_cards->pack,
					       fit_cards->card_of_unit, SEED);
	cmp_order = CMP_ORDER_REFERENCE;
	return salts;
}

static void serve_cases_run(const struct session_fit_cards *given)
{
	char program[] = "anemone", layout_word[] = "--layout=vision: card 0";
	char *const words[] = { program, layout_word };
	uint64_t budgets[PLACE_CARDS];
	struct session_fit_cards own = *given;
	budgets_take(0, budgets);
	own.budget_bytes_of_card = budgets;
	own.layout_text = stated_text;
	for (uint32_t card = 0; card < PLACE_CARDS; card++)
		descriptions[card].arithmetic_class =
			(CARDS_ALIKE >> card & 1u) != 0 ?
				ARITHMETIC_CLASS_SM_80 :
				ARITHMETIC_CLASS_SM_120_NATIVE;
	image_session_rows = 1;
	for (size_t index = 0; index < COUNT_OF(serve_cases); index++) {
		const uint32_t slots = serve_cases[index].slots;
		struct program_limits limits = {
			.row_capacity = STEP_ROWS,
			.session_capacity = slots == 0 ? 1u : slots,
			.image_rows = image_session_rows
		};
		uint32_t card = PLACE_CARDS;
		session_slots_max = slots == 0;
		image_encoder_by_fit = serve_cases[index].by_fit;
		is_serving = serve_cases[index].serves;
		parse_given_words(
			serve_cases[index].has_layout ? COUNT_OF(words) : 1,
			words);
		layout_text = stated_text;
		images_placed(&own, &limits);
		expect(placement_vision_card(layout_text, &card) &&
			       card == (serve_cases[index].is_moved ?
						place_cases[0].fit.card :
						0u) &&
			       limits.image_rows == image_session_rows,
		       serve_cases[index].name,
		       "the card a serve's layout gives the encoder, and the window as given");
	}
	/* the encoder's card is not in a saved session's folder, a layer's is: layer 1 on the native card 3 in place of
	 * card 1 names another by both orders */
	static const char native_text[] =
		"vision: card 0; embedding: card 0; layers 0: card 0; "
		"layers 1: card 3; layers 2: card 2; head: card 3";
	const struct program_limits one = { .session_capacity = 1u };
	const struct layers_salts stated = salts_of(&own, &one);
	for (uint32_t card = 1; card < PLACE_CARDS; card++) {
		char moved_text[sizeof(stated_text)];
		own.layout_text = placement_vision_moved(stated_text, card,
							 moved_text,
							 sizeof(moved_text)) ?
					  moved_text :
					  NULL;
		const struct layers_salts moved = salts_of(&own, &one);
		expect(own.layout_text != NULL &&
			       given->card_of_unit[0] == card &&
			       memcmp(&moved, &stated, sizeof(moved)) == 0,
		       moved_text,
		       "a saved session's folder does not follow the encoder's card");
	}
	own.layout_text = native_text;
	const struct layers_salts native = salts_of(&own, &one);
	expect(native.of_order[0] != stated.of_order[0] &&
		       native.of_order[1] != stated.of_order[1] &&
		       stated.of_order[0] != stated.of_order[1],
	       "a layer on the native card",
	       "it follows the layers' cards and the CMP order");
	own.layout_text = stated_text;
	/* the model's own windows, 82 blocks a session at 8,192 rows and 41 at 4,096: one session, or two at 5,120 */
	struct program_limits limits = { .row_capacity = STEP_ROWS,
					 .session_capacity = 1u };
	budgets[0] = BLOCKS(SERVE_BUDGET_BLOCKS);
	image_session_rows = 0;
	image_encoder_by_fit = 0;
	session_slots_max = true;
	is_serving = true;
	layout_text = stated_text;
	images_placed(&own, &limits);
	expect(limits.image_rows == SERVE_WINDOW_ROWS &&
		       layout_text == stated_text,
	       "the model's windows", "smaller ones where they win a session");
	layout_text = NULL;
}

/* What a serve with a count of its own is told: the most sessions of the context and the longest context of its
 * count are those of --session_slots=max's choice, and nothing of that choice is taken. The first case's budgets:
 * beside the encoder card 0 has 4 blocks for sessions, card 1 6 and card 2 7. */
struct report_case {
	const char *name;
	uint32_t slots, by_fit;
	bool has_layout;
	uint32_t most, context_blocks; /* 0: at no context */
};
static const struct report_case report_cases[] = {
	{ "a count card 0 holds", 2, 1, false, 7, 3 },
	{ "a count card 0 does not hold", 5, 1, false, 7, 1 },
	{ "a count no card holds", 8, 1, false, 7, 0 },
	{ "--image_encoder_by_fit=0", 2, 0, false, 4, 2 },
	{ "a layout of the user's", 2, 1, true, 4, 2 },
};

static void report_cases_run(const struct session_fit_cards *given)
{
	char program[] = "anemone", layout_word[] = "--layout=vision: card 0";
	char *const words[] = { program, layout_word };
	uint64_t budgets[PLACE_CARDS];
	struct session_fit_cards own = *given;
	budgets_take(0, budgets);
	own.budget_bytes_of_card = budgets;
	own.layout_text = stated_text;
	const struct slot_fit fit = { .cards = &own };
	image_session_rows = 1;
	session_slots_max = false;
	is_serving = true;
	layout_text = stated_text;
	for (size_t index = 0; index < COUNT_OF(report_cases); index++) {
		const struct report_case *const one = &report_cases[index];
		const struct program_limits limits = {
			.row_capacity = STEP_ROWS,
			.session_capacity = one->slots,
			.image_rows = image_session_rows
		};
		struct program_limits longest = limits;
		longest.context_token_limit = BLOCKS_AT_LIMIT * CONTEXT_A_BLOCK;
		result_status refusals[] = { STATUS_DEVICE_ERROR,
					     STATUS_DEVICE_ERROR };
		image_encoder_by_fit = one->by_fit;
		parse_given_words(one->has_layout ? COUNT_OF(words) : 1, words);
		expect(slots_most(&fit, &limits, &refusals[0]) == one->most &&
			       refusals[0] == STATUS_OK,
		       one->name, "the most sessions that fit");
		expect(slots_context_most(&fit, &longest, &refusals[1]) ==
				       one->context_blocks * CONTEXT_A_BLOCK &&
			       refusals[1] == STATUS_OK,
		       one->name, "the longest context of its sessions");
		expect(layout_text == stated_text &&
			       own.layout_text == stated_text,
		       one->name, "the layout stays as it was");
	}
	/* the model's own windows, as in serve_cases_run: whole ones hold one session */
	const struct program_limits limits = { .row_capacity = STEP_ROWS,
					       .session_capacity = 1u };
	result_status refusal = STATUS_DEVICE_ERROR;
	budgets[0] = BLOCKS(SERVE_BUDGET_BLOCKS);
	image_session_rows = 0;
	image_encoder_by_fit = 0;
	parse_given_words(1, words);
	expect(slots_most(&fit, &limits, &refusal) == SERVE_WINDOW_SESSIONS &&
		       limits.image_rows == 0u,
	       "the model's windows", "smaller ones count in the report");
	layout_text = NULL;
}

/* A count that the cards hold only without the split's spare setting, and then only with the encoder on another card or
 * with smaller windows: the start's own order (cli_run.c) places the images for what fits with the setting, and the
 * trial without it finds the count all the same. A refused count's report counts without the setting too. */
struct spare_case {
	const char *name;
	uint32_t slots, by_fit;
	uint32_t image_rows; /* --image_session_rows; 0: the model's own windows */
	uint32_t budget_blocks[PLACE_CARDS];
	bool is_held;
	uint32_t most; /* without the setting */
};
static const struct spare_case spare_cases[] = {
	/* the last card: 6 blocks, 5 for the sessions and none for the setting; card 0 holds 4 beside the encoder */
	{ "only with the encoder moved", 5, 1, 1, { 16, 16, 17, 11 }, true, 5 },
	{ "one more than that", 6, 1, 1, { 16, 16, 17, 11 }, false, 5 },
	{ "the encoder may not move", 5, 0, 1, { 16, 16, 17, 11 }, false, 4 },
	/* 2 for the sessions; card 0 holds one with whole windows, two with smaller ones */
	{ "only with smaller windows",
	  SERVE_WINDOW_SESSIONS,
	  0,
	  0,
	  { SERVE_BUDGET_BLOCKS, 16, 17, 8 },
	  true,
	  SERVE_WINDOW_SESSIONS },
	{ "one more than those hold",
	  SERVE_WINDOW_SESSIONS + 1u,
	  0,
	  0,
	  { SERVE_BUDGET_BLOCKS, 16, 17, 8 },
	  false,
	  SERVE_WINDOW_SESSIONS },
};

static void spare_cases_run(const struct session_fit_cards *given)
{
	char program[] = "anemone";
	char *const words[] = { program };
	const struct axis_arguments_record arguments = {
		.explicit_count = 1, .explicit_values = words
	};
	uint64_t budgets[PLACE_CARDS];
	spare_setting_find();
	expect(spare_setting != NULL, "the default split",
	       "it has a setting that a fit may drop");
	if (spare_setting == NULL)
		return;
	const uint32_t held_value = spare_dropped + 1u;
	is_serving = true;
	session_slots_max = false;
	parse_given_words(1, words);
	for (size_t index = 0; index < COUNT_OF(spare_cases); index++) {
		const struct spare_case *const one = &spare_cases[index];
		struct session_fit_cards own = *given;
		struct program_limits limits = { .row_capacity = STEP_ROWS,
						 .session_capacity = one->slots,
						 .image_rows =
							 one->image_rows };
		for (uint32_t card = 0; card < PLACE_CARDS; card++)
			budgets[card] = BLOCKS(one->budget_blocks[card]);
		own.budget_bytes_of_card = budgets;
		own.layout_text = layout_text = stated_text;
		image_session_rows = one->image_rows;
		image_encoder_by_fit = one->by_fit;
		*spare_setting = held_value;
		images_placed(&own, &limits);
		own.layout_text = layout_text;
		const struct slot_fit fit = { .cards = &own };
		uint32_t sessions = 0;
		result_status refusal = STATUS_DEVICE_ERROR;
		expect(session_fit(&own, &limits) == STATUS_OUT_OF_MEMORY,
		       one->name, "the count does not fit with the setting");
		expect((fit_spare_for(&fit, 0, &limits, &arguments,
				      &sessions) != NULL) == one->is_held &&
			       sessions == (one->is_held ? one->slots : 0u) &&
			       *spare_setting == held_value,
		       one->name, "whether it fits without");
		fit_spare_dropped(&arguments);
		expect(*spare_setting == spare_dropped &&
			       slots_most(&fit, &limits, &refusal) ==
				       one->most &&
			       refusal == STATUS_OK,
		       one->name, "the report's most is without the setting");
	}
	spare_setting = NULL;
	layout_text = NULL;
}

int main(void)
{
	if (test_no_model()) /* make no_models: its one refusal */
		return test_no_model_refused() ? EXIT_SUCCESS : EXIT_FAILURE;
	static const char *const paths[] = { "image_encoder_place_test" };
	const struct test_pack_plan described = {
		.model_name = "image_encoder_place_test",
		.units = units,
		.unit_count = COUNT_OF(units),
		.content_seed = SEED
	};
	const struct model_program_operations operations = {
		.state_byte_count = state_bytes,
		.plan_create = fake_plan_create,
		.plan_destroy = fake_plan_destroy,
		.arena_byte_count = arena_bytes
	};
	void *bytes = NULL;
	uint64_t byte_count = 0;
	struct storage_reader *source = NULL;
	struct pack_record *opened = NULL;
	uint32_t homes[COUNT_OF(units)];
	test_memory_storage_reset();
	bool ready = test_pack_build(&described, &bytes, &byte_count) ==
		     STATUS_OK;
	if (ready)
		test_memory_storage_set_pack(bytes, byte_count);
	ready = ready &&
		test_memory_storage.reader_open(paths, 1, &source) ==
			STATUS_OK &&
		pack_open_entry(&test_memory_storage, source, &opened) ==
			STATUS_OK;
	expect(ready, "the pack", "it is built and opens");
	if (ready) {
		const struct session_fit_cards given = {
			.model = &operations,
			.pack = opened,
			.card_count = PLACE_CARDS,
			.unit_count = COUNT_OF(units),
			.card_of_unit = homes
		};
		place_cases_run(&given);
		serve_cases_run(&given);
		report_cases_run(&given);
		spare_cases_run(&given);
	}
	pack_close(opened);
	test_memory_storage.reader_close(source);
	test_memory_storage_reset();
	free(bytes);
	(void)printf("image_encoder_place_test: %" PRIu32 " failures\n",
		     failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
