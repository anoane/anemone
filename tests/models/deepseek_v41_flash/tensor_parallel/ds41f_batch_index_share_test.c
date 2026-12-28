/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Exercise --tp_index_share on the host memory backend with one EXL3 TP4 plan at 256K, both with the core
 * run a slab at a time and once over the step. At 2 each slab gathers selections for layers 2, 8, 14 and 20
 * and candidates for layer 20 in order on all ranks. Ranks past the slab's rows skip the scan.
 * At 1 all BATCH programs match 0. At 3 only the 8-row program with four verifiers matches 2. At 4 the
 * programs of 8, 12, 16 and 24 rows with four verifiers and those of 32 and 48 rows with eight match 2, and with
 * three verifiers every width matches 0.
 * For all capacities on the fit ladder and --wide_rows=0, check that the gathers stay inside their arrays
 * in thin steps of 2 to 8 rows and BATCH steps of 8 to 64. Below 8 rows of capacity no gather runs. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/library/rings/exact_ring_records.h"
#include "engine/program/program_attach.h"
#include "engine/runtime/step/step.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_scan_records.h"
#include "models/deepseek_v41_flash/support/ds41f_test_pack.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_model.h"
#include "support/host_memory_backend.h"

#define CARDS DS41F_TP4_RANKS
#define CARD_BYTES 4096u
#define REPORTED_BYTES (1ull << 40u)
#define SESSIONS 8u
#define WAIT_NS 1000000000ull
#define CONTEXT 262144u
#define ROW_COUNTS 6u
#define SHORT_LAST_SLAB_ROWS \
	12u /* a slab of 8, a slab of 4: ranks 2 and 3 have none of its rows */
#define THREE_SLABS_ROWS 24u
#define EIGHT_USERS_ROWS \
	32u /* from here on the shipped menu has eight verifiers */
#define MOST_ROWS 48u
#define MOST_SLABS (MOST_ROWS / LINEAR_MAXIMUM_ROWS)
#define SHARED_LAYERS 4u /* 2, 8, 14 and 20 */
#define CORE_LEVELS 2u
#define CORE_ONCE \
	3u /* --batch_core_once: the core, the windows and the pools over the step */
#define SHARE_FORMS (DS41F_INDEX_SHARE_VERIFIERS + 1u)
#define CAPACITIES 8u
#define THIN_LEAST_ROWS 2u
#define BATCH_ROWS_APART 4u

static int failures;

static void expect(bool condition, const char *what, uint32_t rows,
		   uint32_t card)
{
	if (!condition) {
		printf("batch_index_share_test: %s (BATCH %u rows, card %u)\n",
		       what, rows, card);
		failures++;
	}
}

static uint32_t named_launches(const struct execution_program *program,
			       uint32_t card, const char *name)
{
	uint32_t count = 0;
	for (uint32_t index = 0; index < program->cards[card].launch_count;
	     index++) {
		struct test_host_memory_backend_kernel kernel;
		count += test_host_memory_backend_kernel_of(
				 card,
				 program->cards[card].launches[index].kernel,
				 &kernel) &&
			 strcmp(kernel.function_name, name) == 0;
	}
	return count;
}

/* The card's launches of two programs: as many, each the same kernel and grid (the arenas differ by the banks) */
static bool same_launches(const struct execution_program *a,
			  const struct execution_program *b, uint32_t card)
{
	const struct program_card_record *const one = &a->cards[card],
						*const two = &b->cards[card];
	bool same = one->launch_count == two->launch_count;
	for (uint32_t index = 0; same && index < one->launch_count; index++)
		same = one->launches[index].kernel ==
			       two->launches[index].kernel &&
		       memcmp(one->launches[index].grid,
			      two->launches[index].grid,
			      sizeof(one->launches[index].grid)) == 0;
	return same;
}

/* The card's gathers of an array of row_bytes: how many, and that the slab-th of a layer lies at the slab's rows */
static uint32_t share_gathers(const struct execution_program *program,
			      uint32_t card, uint32_t slabs, uint64_t row_bytes,
			      bool *at_their_rows)
{
	uint32_t count = 0;
	uint64_t first_offset = 0;
	for (uint32_t index = 0; index < program->cards[card].launch_count;
	     index++) {
		const struct kernel_launch *const launch =
			&program->cards[card].launches[index];
		struct test_host_memory_backend_kernel kernel;
		struct exact_ring_arguments ring;
		if (!test_host_memory_backend_kernel_of(card, launch->kernel,
							&kernel) ||
		    strcmp(kernel.function_name, KERNEL_EXACT_RING) != 0 ||
		    launch->argument_byte_count < sizeof(ring))
			continue;
		memcpy(&ring, launch->argument, sizeof(ring));
		if (ring.mode != EXACT_RING_GATHER ||
		    ring.packs_per_owner != DS41F_INDEX_SHARE_ROWS * row_bytes /
						    EXACT_RING_PACK_BYTES)
			continue;
		const uint32_t slab = count % slabs;
		first_offset = slab == 0 ? ring.output_offset : first_offset;
		*at_their_rows =
			*at_their_rows &&
			ring.input_offset == ring.output_offset &&
			ring.output_offset ==
				first_offset + (uint64_t)slab *
						       LINEAR_MAXIMUM_ROWS *
						       row_bytes;
		count++;
	}
	return count;
}

/* The order of the card's share gathers is card 0's */
static bool gathers_in_order(const struct execution_program *program,
			     uint32_t card)
{
	uint32_t packs[CARDS][(SHARED_LAYERS + 1u) * MOST_SLABS] = { 0 };
	const uint32_t both[] = { 0, card };
	for (uint32_t side = 0; side < sizeof(both) / sizeof(both[0]); side++) {
		uint32_t count = 0;
		const struct program_card_record *const record =
			&program->cards[both[side]];
		for (uint32_t index = 0; index < record->launch_count;
		     index++) {
			struct test_host_memory_backend_kernel kernel;
			struct exact_ring_arguments ring;
			if (!test_host_memory_backend_kernel_of(
				    both[side], record->launches[index].kernel,
				    &kernel) ||
			    strcmp(kernel.function_name, KERNEL_EXACT_RING) !=
				    0 ||
			    count == sizeof(packs[0]) / sizeof(packs[0][0]))
				continue;
			memcpy(&ring, record->launches[index].argument,
			       sizeof(ring));
			packs[side][count++] = ring.packs_per_owner;
		}
	}
	return memcmp(packs[0], packs[1], sizeof(packs[0])) == 0;
}

/* The card's gathers of an array of row_bytes, each of whose 8 rows must lie in one of the arrays' starts (a start of
 * PROGRAM_NOWHERE is none) and its capacity of rows */
static uint32_t gathers_inside(const struct execution_program *program,
			       uint32_t card, const uint64_t *starts,
			       uint32_t start_count, uint64_t capacity,
			       uint64_t row_bytes, bool *are_inside)
{
	uint32_t count = 0;
	for (uint32_t index = 0; index < program->cards[card].launch_count;
	     index++) {
		const struct kernel_launch *const launch =
			&program->cards[card].launches[index];
		struct test_host_memory_backend_kernel kernel;
		struct exact_ring_arguments ring;
		if (!test_host_memory_backend_kernel_of(card, launch->kernel,
							&kernel) ||
		    strcmp(kernel.function_name, KERNEL_EXACT_RING) != 0 ||
		    launch->argument_byte_count < sizeof(ring))
			continue;
		memcpy(&ring, launch->argument, sizeof(ring));
		if (ring.mode != EXACT_RING_GATHER ||
		    ring.packs_per_owner != DS41F_INDEX_SHARE_ROWS * row_bytes /
						    EXACT_RING_PACK_BYTES)
			continue;
		const uint64_t end =
			ring.output_offset + LINEAR_MAXIMUM_ROWS * row_bytes;
		bool is_inside = false;
		for (uint32_t at = 0; at < start_count; at++)
			is_inside = is_inside ||
				    (starts[at] != PROGRAM_NOWHERE &&
				     ring.output_offset >= starts[at] &&
				     end <= starts[at] + capacity * row_bytes);
		*are_inside = *are_inside && is_inside;
		count++;
	}
	return count;
}

/* A program of a plan with the row capacity: its gathers' number and places on every card. */
static void gathers_check(const struct execution_program *program,
			  const struct ds41f_tp2_program_description *build,
			  uint32_t rows, uint32_t capacity)
{
	const uint32_t slabs =
		(rows + LINEAR_MAXIMUM_ROWS - 1u) / LINEAR_MAXIMUM_ROWS;
	const uint32_t expected = capacity < LINEAR_MAXIMUM_ROWS ? 0 : slabs;
	for (uint32_t card = 0; card < CARDS; card++) {
		const struct ds41f_card *const arrays =
			&build->views[card]->cards[card];
		bool are_inside = true;
		const uint32_t selections = gathers_inside(
			program, card, arrays->selection_offset,
			sizeof(arrays->selection_offset) /
				sizeof(arrays->selection_offset[0]),
			capacity, DS41F_SELECTION_ROW_BYTES, &are_inside);
		const uint32_t candidates = gathers_inside(
			program, card,
			&arrays->array_offset[DS41F_ARRAY_CANDIDATES], 1u,
			capacity, DS41F_CANDIDATES_ROW_BYTES, &are_inside);
		if (selections != SHARED_LAYERS * expected ||
		    candidates != expected || !are_inside)
			printf("capacity %u: %u and %u gathers, %s\n", capacity,
			       selections, candidates,
			       are_inside ? "inside" : "OUTSIDE the arrays");
		expect(selections == SHARED_LAYERS * expected &&
			       candidates == expected && are_inside,
		       "every gather of 8 rows lies in its array, none below 8 rows of capacity",
		       rows, card);
	}
}

/* Every row capacity: --rows alone (5, the draft block, to 8), then --wide_rows' least and the ladders' widths. */
static bool capacities_check(const struct pack_record *pack,
			     struct ds41f_tp2_model_description description,
			     struct device_card *const *cards,
			     const struct card_description_record *reported)
{
	static const uint32_t capacities[CAPACITIES] = {
		DS41F_DRAFT_BLOCK,    6u,   7u,	   LINEAR_MAXIMUM_ROWS,
		STEP_WIDE_LEAST_ROWS, 512u, 1024u, 2048u
	};
	bool prepared = true;
	for (uint32_t at = 0; at < CAPACITIES && prepared; at++) {
		const uint32_t capacity = capacities[at];
		for (uint32_t batch = 0;
		     batch <= (capacity > LINEAR_MAXIMUM_ROWS ? 1u : 0u) &&
		     prepared;
		     batch++) {
			struct ds41f_tp2_program_description build = { 0 };
			struct ds41f_tp2_model *model = NULL;
			description.limits.row_capacity = capacity;
			description.index_share = DS41F_INDEX_SHARE_BATCH;
			description.batch = description.batch_wide_head =
				description.batch_draft_rows = batch != 0;
			description.split_overlap = capacity >
						    LINEAR_WIDE_MOST_ROWS;
			description.exl3_wide_entry = capacity >
						      LINEAR_MAXIMUM_ROWS;
			prepared = ds41f_tp2_model_create(pack, &description,
							  &model) ==
					   STATUS_OK &&
				   ds41f_tp2_model_program_description(
					   model, &build) == STATUS_OK;
			if (!prepared)
				printf("capacity %u, %s: no plan\n", capacity,
				       batch != 0 ? "BATCH" : "thin");
			const uint32_t most = batch != 0 ?
						      STEP_BATCH_MAXIMUM_ROWS :
					      capacity < LINEAR_MAXIMUM_ROWS ?
						      capacity :
						      LINEAR_MAXIMUM_ROWS;
			for (uint32_t rows = batch != 0 ? LINEAR_MAXIMUM_ROWS :
							  THIN_LEAST_ROWS;
			     rows <= most && prepared;
			     rows += batch != 0 ? BATCH_ROWS_APART : 1u) {
				struct step_companion_program companions = { 0 };
				struct execution_program *program = NULL;
				prepared = ds41f_tp_program_prepare(
						   &build,
						   &test_host_memory_backend,
						   cards, reported,
						   batch != 0 ? PROGRAM_BATCH :
								PROGRAM_THIN,
						   rows, &program,
						   &companions) == STATUS_OK &&
					   program != NULL;
				if (prepared)
					gathers_check(program, &build, rows,
						      capacity);
				else
					printf("capacity %u, %s step of %u rows: not prepared\n",
					       capacity,
					       batch != 0 ? "BATCH" : "thin",
					       rows);
				free(program);
			}
			ds41f_tp2_model_destroy(model);
		}
	}
	return prepared;
}

/* The shared form's programs of one row count against the plain form's. */
static void compare(struct execution_program *const programs[SHARE_FORMS],
		    uint32_t rows, uint32_t verifiers)
{
	const struct execution_program
		*const none = programs[0],
		       *const batch = programs[DS41F_INDEX_SHARE_BATCH];
	const uint32_t slabs =
		(rows + LINEAR_MAXIMUM_ROWS - 1u) / LINEAR_MAXIMUM_ROWS;
	const bool many_share = rows == LINEAR_MAXIMUM_ROWS &&
				verifiers == DS41F_INDEX_SHARE_SESSIONS;
	const uint32_t last_rows = rows - (slabs - 1u) * LINEAR_MAXIMUM_ROWS;
	for (uint32_t card = 0; card < CARDS; card++) {
		expect(same_launches(none, programs[DS41F_INDEX_SHARE_THIN],
				     card),
		       "--tp_index_share=1 leaves a BATCH step as it was", rows,
		       card);
		expect(same_launches(many_share ? batch : none,
				     programs[DS41F_INDEX_SHARE_MANY], card),
		       "--tp_index_share=3 shares in 8 rows for four sessions alone",
		       rows, card);
		const bool four = verifiers >= DS41F_INDEX_SHARE_SESSIONS;
		expect(same_launches(four ? batch : none,
				     programs[DS41F_INDEX_SHARE_VERIFIERS],
				     card),
		       "--tp_index_share=4 follows the verifier count at every width",
		       rows, card);
		bool at_their_rows = true;
		expect(share_gathers(batch, card, slabs,
				     DS41F_SELECTION_ROW_BYTES,
				     &at_their_rows) == SHARED_LAYERS * slabs &&
			       share_gathers(batch, card, slabs,
					     DS41F_CANDIDATES_ROW_BYTES,
					     &at_their_rows) == slabs &&
			       at_their_rows,
		       "a slab gathers four selections and the candidates at its rows",
		       rows, card);
		expect(named_launches(batch, card, KERNEL_EXACT_RING) ==
			       named_launches(none, card, KERNEL_EXACT_RING) +
				       (SHARED_LAYERS + 1u) * slabs,
		       "no other gather", rows, card);
		expect(gathers_in_order(batch, card),
		       "every card's gathers in card 0's order", rows, card);
		const uint32_t idle_slabs =
			card * DS41F_INDEX_SHARE_ROWS >= last_rows ? 1u : 0u;
		expect(named_launches(batch, card, DS41F_KERNEL_INDEX_SCAN) +
				       idle_slabs * SHARED_LAYERS ==
			       named_launches(none, card,
					      DS41F_KERNEL_INDEX_SCAN),
		       "a rank past the last slab's rows does not scan it",
		       rows, card);
	}
}

/* One session short of what --tp_index_share=3 and 4 ask for, then as many, and eight in the widest programs. */
static uint32_t verifiers_of(uint32_t level, uint32_t rows)
{
	return level == 0	       ? DS41F_INDEX_SHARE_SESSIONS - 1u :
	       rows < EIGHT_USERS_ROWS ? DS41F_INDEX_SHARE_SESSIONS :
					 SESSIONS;
}

int main(void)
{
	static const uint32_t rows[ROW_COUNTS] = {
		LINEAR_MAXIMUM_ROWS,	  SHORT_LAST_SLAB_ROWS,
		2u * LINEAR_MAXIMUM_ROWS, THREE_SLABS_ROWS,
		EIGHT_USERS_ROWS,	  MOST_ROWS
	};
	struct pack_record *pack = NULL;
	const struct ds41f_test_model_v41_change change = {
		.kind = DS41F_TEST_MODEL_V41_CHANGE_EXL3
	};
	if (ds41f_test_model_v41_draft_pack_open(change, &pack) != STATUS_OK) {
		printf("batch_index_share_test: the fixture did not open\n");
		return EXIT_FAILURE;
	}
	struct ds41f_tp2_model_description description = {
		.limits = { CONTEXT,
			    STEP_WIDE_LEAST_ROWS,
			    SESSIONS,
			    STATE_WIDTH_16,
			    LINEAR_PROFILE_PRECISION,
			    LINEAR_ORDER_FIXED,
			    CMP_ORDER_REFERENCE,
			    DS41F_DRAFT_BLOCK,
			    { { 0, 0 } } },
		.tensor_layout = DS41F_TP_LAYOUT_QUAD_ALL,
		.wire_format = ORDERED_PUSH_BF16,
		.head_shards = true,
		.draft_shards = true,
		.draft_layers = true,
		.exl3_fast_products = true,
		.exl3_wide_entry = true,
		.replicated_embedding = true,
		.batch = true,
		.batch_wide_head = true,
		.batch_draft_rows = true,
		.exl3_tc_moe = true,
		.trunk_mma = true,
		.head_mma = true,
		.wide_exchange = 1u
	};
	struct device_card *cards[CARDS] = { 0 };
	struct card_description_record reported[CARDS] = { 0 };
	test_host_memory_backend_reset(CARDS, CARD_BYTES);
	bool prepared = true;
	for (uint32_t card = 0; card < CARDS; card++) {
		reported[card].arithmetic_class = ARITHMETIC_CLASS_SM_80;
		reported[card].memory_total_bytes =
			reported[card].memory_free_bytes = REPORTED_BYTES;
		description.cards[card] = reported[card];
		test_host_memory_backend_set_arithmetic_class(
			card, ARITHMETIC_CLASS_SM_80);
		prepared = prepared &&
			   test_host_memory_backend.card_open(
				   card, CARD_BYTES, &cards[card]) == STATUS_OK;
	}
	for (uint32_t level = 0; level < CORE_LEVELS && prepared; level++) {
		struct execution_program *programs[ROW_COUNTS][SHARE_FORMS] = {
			0
		};
		struct ds41f_tp2_model *models[SHARE_FORMS] = { 0 };
		description.batch_core_once = level * CORE_ONCE;
		for (uint32_t form = 0; form < SHARE_FORMS && prepared;
		     form++) {
			struct ds41f_tp2_program_description build = { 0 };
			description.index_share = form;
			prepared = ds41f_tp2_model_create(pack, &description,
							  &models[form]) ==
					   STATUS_OK &&
				   ds41f_tp2_model_program_description(
					   models[form], &build) == STATUS_OK;
			for (uint32_t at = 0; at < ROW_COUNTS && prepared;
			     at++) {
				struct step_companion_program companions = { 0 };
				build.batch_verifiers =
					verifiers_of(level, rows[at]);
				prepared = ds41f_tp_program_prepare(
						   &build,
						   &test_host_memory_backend,
						   cards, reported,
						   PROGRAM_BATCH, rows[at],
						   &programs[at][form],
						   &companions) == STATUS_OK &&
					   programs[at][form] != NULL;
			}
		}
		for (uint32_t at = 0; at < ROW_COUNTS; at++) {
			if (prepared)
				compare(programs[at], rows[at],
					verifiers_of(level, rows[at]));
			for (uint32_t form = 0; form < SHARE_FORMS; form++)
				free(programs[at][form]);
		}
		for (uint32_t form = 0; form < SHARE_FORMS; form++)
			ds41f_tp2_model_destroy(models[form]);
	}
	description.batch_core_once = 0;
	prepared = prepared &&
		   capacities_check(pack, description, cards, reported);
	expect(prepared, "the programs prepare", 0, 0);
	pack_close(pack);
	for (uint32_t card = 0; card < CARDS; card++)
		if (cards[card] != NULL)
			test_host_memory_backend.card_close(cards[card],
							    WAIT_NS);
	printf("batch_index_share_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
