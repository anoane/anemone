/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_fitq2_program_test.c: a step's program of a FITQ 2.0 map (the test pack's DS41F_TEST_MODEL_V41_CHANGE_FITQ2) on
 * a layer split's five cards, on the host memory backend. With --fitq2_fast's bit DS41F_FITQ2_FAST_BESIDE every layer's
 * shared expert is a side branch beside the routed experts and the site's post joins both:
 *   - the launches are those without the bit, in another order;
 *   - what runs at the same time lies apart: no launch of the branch has a word that points into the routed experts'
 *     workspace or scratch, and none of theirs one that points into the shared expert's rows or its counters.
 * So too where the shared expert is the map's (--fitq2_dense=1), its gate and up one launch.
 * With --routed_first=1 the routed experts are the side branch, in front of the shared expert: the same launches, each
 * with the same words, in another order.
 * Without the bit, and where the plan's rows leave the hidden vectors no place, no launch is on a branch.
 * A chunk's program, too, holds launches its cards take and that cover their work, with downs of a narrow code as well.
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/library/exl3/exl3_tc_records.h"
#include "engine/storage/load/loader.h"
#include "models/deepseek_v41_flash/builder/ds41f_program_internal.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"
#include "models/deepseek_v41_flash/support/ds41f_program_fit.h"
#include "models/deepseek_v41_flash/support/ds41f_test_pack.h"
#include "models/model_registry.h"
#include "support/host_memory_backend.h"

#define CARDS 5u
#define PRO_CARD 4u
#define CARD_BYTES 4096u
#define CONTEXT 4096u
#define SESSIONS 1u
#define CHUNK_ROWS \
	1024u /* the plan's rows: SHARED_GATE has room behind a step's product */
#define STEP_ROWS 8u /* a plan of a step's rows alone: it has none */
#define STEP_FLOOR 0x1p-7f

static int failures;

static void expect(bool condition, uint32_t rows, uint32_t card,
		   const char *what)
{
	if (!condition) {
		(void)printf("FAILED: PP5 FITQ2, call of %" PRIu32
			     " rows, card %" PRIu32 ": %s\n",
			     rows, card, what);
		failures++;
	}
}

/* Whether a launch's argument has a word that is an offset in the range: ranges lie far above every count */
static bool points_into(const struct kernel_launch *launch, uint64_t first,
			uint64_t bytes)
{
	bool points = false;
	for (uint32_t at = 0;
	     at + sizeof(uint64_t) <= launch->argument_byte_count;
	     at += (uint32_t)sizeof(uint64_t)) {
		uint64_t word = 0;
		memcpy(&word, launch->argument + at, sizeof(word));
		points = points || (word >= first && word - first < bytes);
	}
	return points;
}

static uint32_t branch_count(const struct program_card_record *made,
			     uint32_t branch)
{
	uint32_t count = 0;
	for (uint32_t launch = 0; launch < made->launch_count; launch++)
		count += made->launches[launch].branch == branch ? 1u : 0u;
	return count;
}

/* How often a card's program runs a launch's kernel */
static uint32_t runs_of(const struct program_card_record *made, uint32_t kernel)
{
	uint32_t count = 0;
	for (uint32_t launch = 0; launch < made->launch_count; launch++)
		count += made->launches[launch].kernel == kernel ? 1u : 0u;
	return count;
}

static void check_same_launches(const struct program_card_record *beside,
				const struct program_card_record *behind,
				uint32_t rows, uint32_t card)
{
	bool same = beside->launch_count == behind->launch_count;
	for (uint32_t launch = 0; same && launch < beside->launch_count;
	     launch++) {
		const uint32_t kernel = beside->launches[launch].kernel;
		same = runs_of(beside, kernel) == runs_of(behind, kernel);
	}
	expect(same, rows, card, "the branch changes the order alone");
}

/* How often a card's program holds a launch, whatever its branch */
static uint32_t copies_of(const struct program_card_record *made,
			  const struct kernel_launch *launch)
{
	uint32_t count = 0;
	for (uint32_t index = 0; index < made->launch_count; index++) {
		struct kernel_launch other = made->launches[index];
		other.branch = launch->branch;
		count += memcmp(&other, launch, sizeof(other)) == 0 ? 1u : 0u;
	}
	return count;
}

static void check_turned(const struct program_card_record *turned,
			 const struct program_card_record *beside,
			 bool has_branches, uint32_t rows, uint32_t card)
{
	bool same = turned->launch_count == beside->launch_count;
	uint32_t moved = 0;
	for (uint32_t index = 0; same && index < turned->launch_count;
	     index++) {
		const struct kernel_launch *const launch =
			&turned->launches[index];
		same = copies_of(turned, launch) == copies_of(beside, launch);
		moved += launch->kernel != beside->launches[index].kernel ? 1u :
									    0u;
	}
	expect(same, rows, card,
	       "routed first: the same launches with the same words");
	expect((moved != 0) == has_branches, rows, card,
	       "routed first: the order moves where there is a branch");
}

/* What runs at the same time: the branch's launches, and those from RESUME up to the one that joins. The routed
 * experts' are the second, or the first with routed_first. */
static void check_apart(const struct ds41f_plan *plan,
			const struct program_card_record *made,
			bool routed_first, uint32_t rows, uint32_t card)
{
	static const uint32_t shared_arrays[] = { DS41F_ARRAY_SHARED_GATE,
						  DS41F_ARRAY_SHARED_UP,
						  DS41F_ARRAY_SHARED_OUTPUT,
						  DS41F_ARRAY_ROW_OPERANDS };
	const struct ds41f_card *const own = &plan->cards[card];
	const struct linear_range routed[] = { own->fitq2_workspace,
					       own->fitq2_scratch };
	bool is_behind = false, apart = true, has_routed = false;
	for (uint32_t index = 0; index < made->launch_count; index++) {
		const struct kernel_launch *const launch =
			&made->launches[index];
		is_behind = (is_behind && launch->branch != LAUNCH_JOIN) ||
			    launch->branch == LAUNCH_RESUME;
		const bool is_side = launch->branch == LAUNCH_SIDE,
			   is_routed = routed_first ? is_side : is_behind,
			   is_shared = routed_first ? is_behind : is_side;
		apart = apart &&
			!(is_routed &&
			  points_into(launch, own->fitq2_counters.byte_offset,
				      own->fitq2_counters.byte_count));
		for (uint32_t range = 0;
		     range < sizeof(routed) / sizeof(routed[0]); range++) {
			const bool points =
				points_into(launch, routed[range].byte_offset,
					    routed[range].byte_count);
			has_routed = has_routed || (is_routed && points);
			apart = apart && !(is_shared && points);
		}
		for (uint32_t array = 0;
		     array < sizeof(shared_arrays) / sizeof(shared_arrays[0]);
		     array++)
			apart = apart &&
				!(is_routed &&
				  points_into(
					  launch,
					  own->array_offset[shared_arrays[array]],
					  (uint64_t)CHUNK_ROWS *
						  ds41f_array_bytes
							  [shared_arrays[array]]
								  .row_bytes));
	}
	expect(has_routed, rows, card,
	       "the routed experts' launches name their workspace");
	expect(apart, rows, card,
	       "the branch and the routed experts lie apart");
}

static void cards_open(struct device_card **cards,
		       struct card_description_record *descriptions)
{
	test_host_memory_backend_reset(CARDS, CARD_BYTES);
	for (uint32_t card = 0; card < CARDS; card++) {
		test_host_memory_backend_set_arithmetic_class(
			card, card == PRO_CARD ? ARITHMETIC_CLASS_SM_120 :
						 ARITHMETIC_CLASS_SM_80);
		expect(test_host_memory_backend.card_describe(
			       card, &descriptions[card]) == STATUS_OK &&
			       test_host_memory_backend.card_open(
				       card, CARD_BYTES, &cards[card]) ==
				       STATUS_OK,
		       0, card, "the card opens");
	}
}

/* The plan of the map on the five cards, for calls of up to `capacity` rows */
static struct ds41f_plan *plan_of(const struct pack_record *pack,
				  uint32_t capacity, uint32_t fast,
				  uint32_t routed_first)
{
	static uint32_t card_of_unit[DS41F_TEST_MODEL_V41_UNIT_COUNT];
	struct program_limits limits = { .context_token_limit = CONTEXT,
					 .row_capacity = capacity,
					 .session_capacity = SESSIONS,
					 .state_width = STATE_WIDTH_16,
					 .linear_profile =
						 LINEAR_PROFILE_PRECISION,
					 .linear_order = LINEAR_ORDER_FIXED,
					 .cmp_order = CMP_ORDER_REFERENCE };
	DS41F_PP_EXL3_TC(limits) = 1u + EXL3_TC_FORM_F16;
	struct load_layout *layout = NULL;
	struct ds41f_plan *plan = NULL;
	ds41f_test_model_v41_five_cards(card_of_unit, 0, 0);
	const uint32_t kept = ds41f_fitq2_fast, order = ds41f_routed_first;
	ds41f_fitq2_fast = fast;
	ds41f_routed_first = routed_first;
	const bool made = load_layout_create(pack, card_of_unit,
					     DS41F_TEST_MODEL_V41_UNIT_COUNT,
					     CARDS, &layout) == STATUS_OK &&
			  ds41f_plan_create(pack, layout, &limits, &plan) ==
				  STATUS_OK;
	ds41f_fitq2_fast = kept;
	ds41f_routed_first = order;
	expect(made, capacity, 0, "the plan is made");
	load_layout_destroy(layout);
	/* a load finds the layers' floors: none here */
	for (uint32_t layer = 0; plan != NULL && layer < DS41F_LAYERS; layer++)
		plan->fitq2_step_floor[layer] = STEP_FLOOR;
	return plan;
}

/* A step's program with the bit, without it, and with the bit and the routed experts first, on the same cards */
static void check_step(const struct model_program_operations *model,
		       const struct pack_record *pack, uint32_t capacity,
		       uint32_t rows)
{
	static const struct {
		uint32_t fast, routed_first;
	} forms[] = { { DS41F_FITQ2_FAST_ALL, 0 },
		      { DS41F_FITQ2_FAST_ALL &
				~(uint32_t)DS41F_FITQ2_FAST_BESIDE,
			0 },
		      { DS41F_FITQ2_FAST_ALL, 1u } };
	enum { BESIDE, BEHIND, TURNED, FORMS };
	_Static_assert(sizeof(forms) / sizeof(forms[0]) == FORMS,
		       "a name for each form");
	struct device_card *cards[CARDS] = { NULL };
	struct card_description_record descriptions[CARDS];
	struct ds41f_plan *plans[FORMS] = { NULL };
	struct execution_program *programs[FORMS] = { NULL };
	cards_open(cards, descriptions);
	bool made = true;
	for (uint32_t form = 0; form < FORMS; form++) {
		plans[form] = plan_of(pack, capacity, forms[form].fast,
				      forms[form].routed_first);
		made = made && plans[form] != NULL &&
		       model->program_prepare((const void *)plans[form],
					      &test_host_memory_backend, cards,
					      descriptions, PROGRAM_THIN, rows,
					      &programs[form]) == STATUS_OK;
	}
	expect(made, rows, 0, "every program is made");
	for (uint32_t form = 0; made && form < FORMS; form++)
		expect(ds41f_test_program_fits("a step", programs[form]), rows,
		       0, "every launch fits its card and covers its work");
	for (uint32_t card = 0; made && card < CARDS; card++) {
		const struct program_card_record *const beside =
			&programs[BESIDE]->cards[card];
		const struct program_card_record *const behind =
			&programs[BEHIND]->cards[card];
		const struct program_card_record *const turned =
			&programs[TURNED]->cards[card];
		const uint32_t layers =
			capacity < CHUNK_ROWS ?
				0 :
				(uint32_t)__builtin_popcountll(
					ds41f_walk_layers(
						&plans[BESIDE]->cards[card]));
		check_same_launches(beside, behind, rows, card);
		expect(branch_count(beside, LAUNCH_RESUME) == layers &&
			       branch_count(beside, LAUNCH_JOIN) == layers &&
			       branch_count(beside, LAUNCH_SIDE) >= layers,
		       rows, card, "a branch in every layer that has room");
		expect(branch_count(behind, LAUNCH_CHAIN) ==
			       behind->launch_count,
		       rows, card, "no branch without the bit");
		check_turned(turned, beside, layers != 0, rows, card);
		expect(branch_count(turned, LAUNCH_RESUME) == layers &&
			       branch_count(turned, LAUNCH_JOIN) == layers,
		       rows, card, "routed first: a branch in every layer");
		if (layers != 0) {
			check_apart(plans[BESIDE], beside, false, rows, card);
			check_apart(plans[TURNED], turned, true, rows, card);
		}
	}
	for (uint32_t form = 0; form < FORMS; form++) {
		model->program_destroy(programs[form]);
		model->plan_destroy((void *)plans[form]);
	}
	for (uint32_t card = 0; card < CARDS; card++)
		test_host_memory_backend.card_close(cards[card], 0);
}

/* A chunk's full program: the experts' launches of all of its rows */
static void check_chunk(const struct model_program_operations *model,
			const struct pack_record *pack)
{
	struct device_card *cards[CARDS] = { NULL };
	struct card_description_record descriptions[CARDS];
	struct execution_program *program = NULL;
	cards_open(cards, descriptions);
	struct ds41f_plan *const plan =
		plan_of(pack, CHUNK_ROWS, DS41F_FITQ2_FAST_ALL, 0);
	expect(plan != NULL &&
		       model->program_prepare(
			       (const void *)plan, &test_host_memory_backend,
			       cards, descriptions, PROGRAM_FULL, CHUNK_ROWS,
			       &program) == STATUS_OK &&
		       ds41f_test_program_fits("a chunk", program),
	       CHUNK_ROWS, 0, "every launch fits its card and covers its work");
	model->program_destroy(program);
	model->plan_destroy((void *)plan);
	for (uint32_t card = 0; card < CARDS; card++)
		test_host_memory_backend.card_close(cards[card], 0);
}

int main(void)
{
	(void)setvbuf(stdout, NULL, _IOLBF,
		      0); /* a failure's line survives a sanitizer's stop */
	const struct model_program_operations *const model =
		model_registry_program(DS41F_MODEL_NAME);
	static const uint32_t maps[] = { 0u, DS41F_TEST_FITQ2_DENSE,
					 DS41F_TEST_FITQ2_NARROW_DOWN };
	for (uint32_t map = 0; map < sizeof(maps) / sizeof(maps[0]); map++) {
		const struct ds41f_test_model_v41_change change = {
			.kind = DS41F_TEST_MODEL_V41_CHANGE_FITQ2,
			.value = maps[map]
		};
		struct pack_record *pack = NULL;
		const bool is_open = model != NULL &&
				     ds41f_test_model_v41_pack_open(
					     change, &pack) == STATUS_OK;
		expect(is_open, 0, 0, "the model and the map's fixture open");
		if (is_open) {
			check_step(model, pack, CHUNK_ROWS, 1u);
			check_step(model, pack, CHUNK_ROWS, STEP_ROWS);
			check_step(model, pack, STEP_ROWS, STEP_ROWS);
			check_chunk(model, pack);
		}
		pack_close(pack);
	}
	(void)printf("ds41f_fitq2_program_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
