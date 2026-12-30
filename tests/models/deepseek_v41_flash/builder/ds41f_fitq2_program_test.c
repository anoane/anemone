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
 * In a layer of three neighbouring codes, a quarter code among them, a step of 8 rows on a class-80 card has one down.
 * With the map's own n-gram tables the launches of their rows alone are others, in a step and in a chunk.
 * With --decode_lane_hold a chunk has one hold in front of each of the experts' products and none in front of their
 * operands and sums; its other launches are those without it.
 * A chunk's program, too, holds launches its cards take and that cover their work, with downs of a narrow code as well,
 * and with every pair of codes in a layer.
 * --step_shell_kernels' bit DS41F_STEP_SHELL_PIPELINE, over this map and over the model's own weights (plain PP5): in a
 * step of 8 rows each decoder layer on a class-80 card has the products that shell_kernels names by those kernels, in
 * launches that are the general ones in all else; on the PRO, in a step of 1 row and with every other bit none has.
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/backend/hold_records.h"
#include "engine/library/block_scaled_linear/linear_records.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "engine/storage/load/loader.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_output_records.h"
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
#define HOLD_PERCENT 100u /* --decode_lane_hold */
/* the down of a layer of DS41F_TEST_FITQ2_THREE_CODES in a step of STEP_ROWS */
#define THREE_CODES_DOWN "fitq2_rows_twos_down_fq1p5_fq2"
#define LAYER_PRODUCTS 2u /* of a layer's experts at least: gate and up, down */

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

/* How often a card's program runs the kernel of a name */
static uint32_t named_count(uint32_t card,
			    const struct program_card_record *made,
			    const char *name)
{
	uint32_t count = 0;
	for (uint32_t launch = 0; launch < made->launch_count; launch++) {
		struct test_host_memory_backend_kernel kernel;
		count +=
			test_host_memory_backend_kernel_of(
				card, made->launches[launch].kernel, &kernel) &&
					strcmp(kernel.function_name, name) ==
						0 ?
				1u :
				0u;
	}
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

/* A step's program with the bit, without it, and with the bit and the routed experts first, on the same cards.
 * has_set: a layer's codes have a kernel of their own, THREE_CODES_DOWN its down, at STEP_ROWS */
static void check_step(const struct model_program_operations *model,
		       const struct pack_record *pack, uint32_t capacity,
		       uint32_t rows, bool has_set)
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
		expect(named_count(card, beside, THREE_CODES_DOWN) ==
			       (has_set && rows == STEP_ROWS &&
						card != PRO_CARD ?
					(uint32_t)__builtin_popcountll(
						plans[BESIDE]
							->cards[card]
							.layers) :
					0u),
		       rows, card, "a down of a layer's own codes, one alone");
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

/* A card's chunk with the holds beside the one without them (see the top) */
static void check_holds(const struct program_card_record *held,
			const struct program_card_record *plain,
			uint32_t layers, uint32_t card)
{
	static const struct {
		const char *stem;
		bool is_product;
	} experts[] = { { "fitq2_chunk_gate_up", true },
			{ "fitq2_slice_gate_up", true },
			{ "fitq2_chunk_down", true },
			{ "fitq2_pro_gate_up", true },
			{ "fitq2_pro_down", true },
			{ "fitq2_moe_products", true },
			{ "fitq2_chunk_operands", false },
			{ "fitq2_moe_operands", false },
			{ "fitq2_chunk_combine", false },
			{ "fitq2_moe_combine", false } };
	uint32_t taken = 0, products = 0;
	bool is_held = false, same = true, placed = true;
	for (uint32_t launch = 0; launch < held->launch_count; launch++) {
		struct test_host_memory_backend_kernel kernel = { 0 };
		(void)test_host_memory_backend_kernel_of(
			card, held->launches[launch].kernel, &kernel);
		if (strcmp(kernel.function_name, KERNEL_HOLD) == 0) {
			placed = placed && !is_held;
			is_held = true;
			continue;
		}
		for (uint32_t of = 0; of < sizeof(experts) / sizeof(experts[0]);
		     of++) {
			if (strncmp(kernel.function_name, experts[of].stem,
				    strlen(experts[of].stem)) != 0)
				continue;
			placed = placed && is_held == experts[of].is_product;
			products += experts[of].is_product ? 1u : 0u;
		}
		same = same && taken < plain->launch_count &&
		       memcmp(&held->launches[launch], &plain->launches[taken],
			      sizeof(plain->launches[taken])) == 0;
		is_held = false;
		taken++;
	}
	expect(same && taken == plain->launch_count, CHUNK_ROWS, card,
	       "the holds leave every other launch as it was");
	expect(placed && products >= layers * LAYER_PRODUCTS, CHUNK_ROWS, card,
	       "a hold in front of every product of the experts alone");
}

/* A chunk's full program: the experts' launches of all of its rows; then with the holds */
static void check_chunk(const struct model_program_operations *model,
			const struct pack_record *pack)
{
	enum { PLAIN, HELD, FORMS };
	struct device_card *cards[CARDS] = { NULL };
	struct card_description_record descriptions[CARDS];
	struct execution_program *programs[FORMS] = { NULL };
	cards_open(cards, descriptions);
	struct ds41f_plan *const plan =
		plan_of(pack, CHUNK_ROWS, DS41F_FITQ2_FAST_ALL, 0);
	bool made = plan != NULL;
	for (uint32_t form = 0; made && form < FORMS; form++) {
		plan->lane_hold = form == HELD ? HOLD_PERCENT : 0u;
		made = model->program_prepare((const void *)plan,
					      &test_host_memory_backend, cards,
					      descriptions, PROGRAM_FULL,
					      CHUNK_ROWS,
					      &programs[form]) == STATUS_OK;
	}
	expect(made && ds41f_test_program_fits("a chunk", programs[PLAIN]),
	       CHUNK_ROWS, 0, "every launch fits its card and covers its work");
	for (uint32_t card = 0; made && card < CARDS; card++)
		check_holds(&programs[HELD]->cards[card],
			    &programs[PLAIN]->cards[card],
			    (uint32_t)__builtin_popcountll(
				    ds41f_walk_layers(&plan->cards[card])),
			    card);
	for (uint32_t form = 0; form < FORMS; form++)
		model->program_destroy(programs[form]);
	model->plan_destroy((void *)plan);
	for (uint32_t card = 0; card < CARDS; card++)
		test_host_memory_backend.card_close(cards[card], 0);
}

/* The programs of the original's tables and of the map's, on the same cards */
static void check_tables(const struct model_program_operations *model,
			 const struct pack_record *original,
			 const struct pack_record *coded, uint32_t kind,
			 uint32_t rows)
{
	const struct pack_record *const packs[] = { original, coded };
	enum { FORMS = sizeof(packs) / sizeof(packs[0]) };
	struct device_card *cards[CARDS] = { NULL };
	struct card_description_record descriptions[CARDS];
	struct ds41f_plan *plans[FORMS] = { NULL };
	struct execution_program *programs[FORMS] = { NULL };
	cards_open(cards, descriptions);
	bool made = true;
	for (uint32_t form = 0; form < FORMS; form++) {
		plans[form] = plan_of(packs[form], CHUNK_ROWS,
				      DS41F_FITQ2_FAST_ALL, 0);
		made = made && plans[form] != NULL &&
		       model->program_prepare((const void *)plans[form],
					      &test_host_memory_backend, cards,
					      descriptions,
					      (enum program_kind)kind, rows,
					      &programs[form]) == STATUS_OK;
	}
	expect(made, rows, 0, "the programs of both tables are made");
	expect(made &&
		       ds41f_test_program_fits("the map's tables",
					       programs[1]) &&
		       ds41f_test_tables_alone_differ("the map's tables",
						      programs[0], programs[1]),
	       rows, 0, "the rows' launches alone are the table's");
	for (uint32_t form = 0; form < FORMS; form++) {
		model->program_destroy(programs[form]);
		model->plan_destroy((void *)plans[form]);
	}
	for (uint32_t card = 0; card < CARDS; card++)
		test_host_memory_backend.card_close(cards[card], 0);
}

static void check_tables_of(const struct model_program_operations *model)
{
	static const uint32_t maps[] = { DS41F_TEST_FITQ2_ORIGINAL_TABLES,
					 DS41F_TEST_FITQ2_TABLES };
	enum { FORMS = sizeof(maps) / sizeof(maps[0]) };
	struct pack_record *packs[FORMS] = { NULL };
	bool is_open = model != NULL;
	for (uint32_t map = 0; map < FORMS; map++) {
		const struct ds41f_test_model_v41_change change = {
			.kind = DS41F_TEST_MODEL_V41_CHANGE_FITQ2,
			.value = maps[map]
		};
		is_open = is_open &&
			  ds41f_test_model_v41_pack_open(change, &packs[map]) ==
				  STATUS_OK;
	}
	expect(is_open, 0, 0, "the fixtures of both tables open");
	if (is_open) {
		check_tables(model, packs[0], packs[1], PROGRAM_THIN, 1u);
		check_tables(model, packs[0], packs[1], PROGRAM_FULL,
			     CHUNK_ROWS);
	}
	for (uint32_t map = 0; map < FORMS; map++)
		pack_close(packs[map]);
}

/* --step_shell_kernels: a kernel of fixed shapes, the general one whose place it takes, and the maps that have that
 * launch in each decoder layer: with the original experts the shared one's last product is part of the launch that
 * ends the site, and a map of the dense matrices has products of its own for all of these */
enum shell_map { MAP_NONE, MAP_EXPERTS, MAP_DENSE, SHELL_MAPS };
struct shell_kernel {
	const char *fixed, *general;
	bool is_due[SHELL_MAPS];
};
static const struct shell_kernel shell_kernels[] = {
	{ KERNEL_TRUNK_LINEAR_QUANTIZED_STEM "16_n5",
	  KERNEL_TRUNK_LINEAR_QUANTIZED_STEM "16",
	  { true, true, false } },
	{ KERNEL_TRUNK_LINEAR_BFLOAT16_STEM "4_n16",
	  KERNEL_TRUNK_LINEAR_BFLOAT16_STEM "4",
	  { true, true, false } },
	{ DS41F_KERNEL_ATTENTION_PROJECTION_STEM "4_n32",
	  DS41F_KERNEL_ATTENTION_PROJECTION_STEM "4",
	  { true, true, false } },
	{ KERNEL_TRUNK_LINEAR_QUANTIZED_STEM "8_n10",
	  KERNEL_TRUNK_LINEAR_QUANTIZED_STEM "8",
	  { true, true, false } },
	{ KERNEL_TRUNK_LINEAR_QUANTIZED_STEM "4_n9",
	  KERNEL_TRUNK_LINEAR_QUANTIZED_STEM "4",
	  { false, true, false } }
};
#define SHELL_KERNELS (sizeof(shell_kernels) / sizeof(shell_kernels[0]))

/* Whether a launch is the general one, or that by the kernel of its fixed shapes; counts it */
static bool is_swapped(uint32_t card, const struct kernel_launch *general,
		       const struct kernel_launch *fixed,
		       uint32_t counts[SHELL_KERNELS])
{
	struct test_host_memory_backend_kernel own, other;
	struct kernel_launch expected = *general;
	if (memcmp(general, fixed, sizeof(*fixed)) == 0)
		return true;
	expected.kernel = fixed->kernel;
	if (memcmp(&expected, fixed, sizeof(expected)) != 0 ||
	    !test_host_memory_backend_kernel_of(card, general->kernel, &own) ||
	    !test_host_memory_backend_kernel_of(card, fixed->kernel, &other))
		return false;
	for (uint32_t index = 0; index < SHELL_KERNELS; index++)
		if (strcmp(shell_kernels[index].fixed, other.function_name) ==
		    0) {
			counts[index]++;
			return strcmp(shell_kernels[index].general,
				      own.function_name) == 0 &&
			       strcmp(own.kernel_file_name,
				      other.kernel_file_name) == 0;
		}
	return false;
}

/* A step's program with the bits of knob against the one without */
static void check_shell(const struct model_program_operations *model,
			const struct pack_record *pack, uint32_t rows,
			uint32_t knob, enum shell_map map)
{
	const uint32_t knobs[] = { 0, knob };
	enum { GENERAL, FIXED, FORMS };
	struct device_card *cards[CARDS] = { NULL };
	struct card_description_record descriptions[CARDS];
	struct ds41f_plan *plans[FORMS] = { NULL };
	struct execution_program *programs[FORMS] = { NULL };
	const uint32_t kept = ds41f_step_shell_kernels;
	cards_open(cards, descriptions);
	bool made = true;
	for (uint32_t form = 0; form < FORMS; form++) {
		ds41f_step_shell_kernels = knobs[form];
		plans[form] =
			plan_of(pack, CHUNK_ROWS, DS41F_FITQ2_FAST_ALL, 0);
		made = made && plans[form] != NULL &&
		       model->program_prepare((const void *)plans[form],
					      &test_host_memory_backend, cards,
					      descriptions, PROGRAM_THIN, rows,
					      &programs[form]) == STATUS_OK;
	}
	ds41f_step_shell_kernels = kept;
	expect(made && ds41f_test_program_fits("a step of fixed shapes",
					       programs[FIXED]),
	       rows, 0, "every launch fits its card and covers its work");
	for (uint32_t card = 0; made && card < CARDS; card++) {
		const struct program_card_record
			*const general = &programs[GENERAL]->cards[card],
			       *const fixed = &programs[FIXED]->cards[card];
		uint32_t counts[SHELL_KERNELS] = { 0 };
		const bool has_fixed = (knob & DS41F_STEP_SHELL_PIPELINE) !=
					       0 &&
				       card != PRO_CARD && rows == STEP_ROWS;
		const uint32_t layers = (uint32_t)__builtin_popcountll(
			plans[FIXED]->cards[card].layers);
		bool same = general->launch_count == fixed->launch_count;
		for (uint32_t at = 0; same && at < fixed->launch_count; at++)
			same = is_swapped(card, &general->launches[at],
					  &fixed->launches[at], counts);
		expect(same, rows, card,
		       "a launch is the general one but for its kernel");
		for (uint32_t index = 0; index < SHELL_KERNELS; index++) {
			const uint32_t due =
				has_fixed && shell_kernels[index].is_due[map] ?
					layers :
					0;
			if (counts[index] != due)
				(void)printf("map %u, knob %" PRIu32
					     ", %s: %" PRIu32
					     " launches of %" PRIu32 "\n",
					     (unsigned)map, knob,
					     shell_kernels[index].fixed,
					     counts[index], due);
			expect(counts[index] == due, rows, card,
			       "a layer's launches by kernels of fixed shapes");
		}
		struct kernel_launch other = fixed->launches[0];
		other.grid[0]++;
		expect(!is_swapped(card, &general->launches[0], &other, counts),
		       rows, card, "PLANTED: a launch of another grid");
	}
	for (uint32_t form = 0; form < FORMS; form++) {
		model->program_destroy(programs[form]);
		model->plan_destroy((void *)plans[form]);
	}
	for (uint32_t card = 0; card < CARDS; card++)
		test_host_memory_backend.card_close(cards[card], 0);
}

static void check_shells(const struct model_program_operations *model)
{
	static const struct ds41f_test_model_v41_change changes[SHELL_MAPS] = {
		{ .kind = DS41F_TEST_MODEL_V41_CHANGE_NONE },
		{ .kind = DS41F_TEST_MODEL_V41_CHANGE_FITQ2 },
		{ .kind = DS41F_TEST_MODEL_V41_CHANGE_FITQ2,
		  .value = DS41F_TEST_FITQ2_DENSE }
	};
	for (uint32_t map = 0; map < SHELL_MAPS; map++) {
		struct pack_record *pack = NULL;
		const bool is_open = model != NULL &&
				     ds41f_test_model_v41_pack_open(
					     changes[map], &pack) == STATUS_OK;
		expect(is_open, 0, 0, "the model and the fixture open");
		if (is_open) {
			const enum shell_map held = (enum shell_map)map;
			check_shell(model, pack, STEP_ROWS,
				    DS41F_STEP_SHELL_PIPELINE, held);
			check_shell(
				model, pack, STEP_ROWS,
				DS41F_STEP_SHELL_ALL &
					~(uint32_t)DS41F_STEP_SHELL_PIPELINE,
				held);
			check_shell(model, pack, 1u, DS41F_STEP_SHELL_ALL,
				    held);
		}
		pack_close(pack);
	}
}

int main(void)
{
	(void)setvbuf(stdout, NULL, _IOLBF,
		      0); /* a failure's line survives a sanitizer's stop */
	const struct model_program_operations *const model =
		model_registry_program(DS41F_MODEL_NAME);
	static const uint32_t maps[] = { 0u,
					 DS41F_TEST_FITQ2_DENSE,
					 DS41F_TEST_FITQ2_DENSE |
						 DS41F_TEST_FITQ2_NARROWER,
					 DS41F_TEST_FITQ2_NARROW_DOWN,
					 DS41F_TEST_FITQ2_EVERY_PAIR,
					 DS41F_TEST_FITQ2_THREE_CODES };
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
			const bool has_set = maps[map] ==
					     DS41F_TEST_FITQ2_THREE_CODES;
			check_step(model, pack, CHUNK_ROWS, 1u, has_set);
			check_step(model, pack, CHUNK_ROWS, STEP_ROWS, has_set);
			check_step(model, pack, STEP_ROWS, STEP_ROWS, has_set);
			check_chunk(model, pack);
		}
		pack_close(pack);
	}
	check_tables_of(model);
	check_shells(model);
	(void)printf("ds41f_fitq2_program_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
