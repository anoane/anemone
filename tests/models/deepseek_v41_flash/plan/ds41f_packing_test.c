/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_packing_test: a pipeline plan's routed experts with packed scale codes (ds41f_packing.h), without a card.
 *
 *   - The placed layout of the model's pack (ds41f_test_pack.h, its tables alone) on five cards: each card's extents
 *     where a walk written here puts them, none behind its place in the pack. Every expert of a layer in another format
 *     stays as it is; one expert in host memory keeps every expert as it is.
 *   - Plans at --expert_scale_bits=8 and 4: the same tensors but for their places, every expert table's entry with its
 *     form, the same state behind fewer weights, and an arena and a state size that a load has room in. The
 *     references plan no packing.
 *   - ds41f_packing_run and ds41f_arena_initialise on a small pack with real matrices, on cards in host memory whose
 *     kernels are written here from expert_scale_form.h: every extent moved whole, every expert's codes read back as
 *     the pack has them, the tables and the image with each matrix's base, the relaxed order's check of the scales on
 *     packed codes. Codes that do not fit, a packed matrix that differs, a launch that faults and an arena that is
 *     too short each fail with their status, and a packing that failed half way does not begin again.
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/hooks.h"
#include "engine/backend/fill_records.h"
#include "engine/formats/pack/pack.h"
#include "engine/library/block_scaled_linear/expert_scales.h"
#include "engine/storage/load/loader.h"
#include "models/deepseek_v41_flash/official/ds41f_official_reference.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "models/deepseek_v41_flash/plan/ds41f_packing.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"
#include "models/deepseek_v41_flash/support/ds41f_test_pack.h"
#include "support/host_memory_backend.h"
#include "support/memory_storage.h"
#include "support/pack_builder.h"

#define BLOCK ((uint64_t)PACK_BLOCK_BYTES)
#define VALUES ((uint64_t)DS41F_HIDDEN * DS41F_EXPERT_INNER)
#define WEIGHT_BYTES (VALUES / 2u)
#define SCALE_BYTES (VALUES / 32u)
#define SCALE_WORDS ((uint32_t)(SCALE_BYTES / sizeof(uint32_t)))
#define MATRIX_BYTES (WEIGHT_BYTES + SCALE_BYTES)
#define MATRICES 3u
#define MATRIX_DIMENSIONS 2u
#define E2M1_BITS 4u
#define CODE_BITS 8u /* of form 0; a word holds four codes, one of each place */
#define WORD_CODES 4u
#define EXPERT_BYTES (MATRICES * MATRIX_BYTES)
#define CARDS DS41F_TEST_MODEL_V41_CARDS
#define CONTEXT 65536u
#define CONTEXT_OF_REFERENCE 4096u
#define ROWS 8u
#define SESSIONS 2u
#define MOVED_LAYER 9u /* of card 1 */
#define MOVED_EXPERT 5u
#define ORIGINAL_FROM \
	30u /* the hybrid map's layers from here on keep the original format */

/* The small pack: a stage unit, its experts, a second one, its expert, a third one */
#define SMALL_UNITS 13u
#define FIRST_LAYER_EXPERTS 9u /* more matrices than the scratch holds */
#define SECOND_STAGE_UNIT (1u + FIRST_LAYER_EXPERTS)
#define SECOND_LAYER 3u
#define LAST_UNIT (SMALL_UNITS - 1u)
#define STAGE_BLOCKS 5u
#define LAST_BLOCKS 37000u /* more than a scratch: 144 MiB */
#define SMALL_STATE_BYTES ((uint64_t)4u * DS41F_EXPERT_OFFSETS_BYTES)
#define SMALL_IMAGE_BYTES ((uint64_t)2u * DS41F_EXPERT_OFFSETS_BYTES)
#define CONTENT_SEED 0x5EEDu
#define CODE_SPREAD 14u /* no matrix of the official 1214 weights spans more */
#define LEAST_CODES 4u
#define PACK_LAUNCHES 3u /* two scratches of the nine experts, the tenth */
#define FAILED_LAUNCH 3u
#define WAIT_LIMIT_NANOSECONDS 1000000000u
#define BROKEN_EXPERT 7u
#define BROKEN_CODE 211u
#define LARGE_CODE 200u

/* a matrix's least code: the least and the largest of the official 1214 weights', and two between */
static const uint32_t least_codes[LEAST_CODES] = { 111u, 117u, 119u, 121u };

static int failures;
static const char *context_text = "";

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: %s: %s\n", context_text, what);
		failures++;
	}
}

static void give_up(const char *what)
{
	(void)printf("ds41f_packing_test: %s: %s\n", context_text, what);
	exit(EXIT_FAILURE);
}

static uint64_t saved_bytes(uint32_t form)
{
	return SCALE_BYTES - (SCALE_BYTES >> form);
}

static uint64_t blocks_up(uint64_t bytes)
{
	return (bytes + BLOCK - 1u) / BLOCK * BLOCK;
}

/* ---- the placed layout and the plan, from the model's tables ---- */

static struct load_layout *layout_of(const struct pack_record *pack,
				     uint32_t moved_unit)
{
	const uint32_t unit_count = pack_header_of(pack)->unit_count;
	uint32_t *const card_of_unit = calloc(unit_count, sizeof(uint32_t));
	struct load_layout *layout = NULL;
	if (card_of_unit == NULL) {
		give_up("no memory");
	}
	ds41f_test_model_v41_five_cards(card_of_unit, moved_unit,
					PLACEMENT_IN_HOST_MEMORY);
	if (load_layout_create(pack, card_of_unit, unit_count, CARDS,
			       &layout) != STATUS_OK) {
		give_up("the pack's layout could not be made");
	}
	free(card_of_unit);
	return layout;
}

/* An extent's experts by its unit, not by its tensors: only the expert units are on-demand. */
static bool unit_is_expert(const struct pack_record *pack, uint32_t extent)
{
	const uint32_t unit = pack_extents_of(pack)[extent].unit_index;
	return pack_units_of(pack)[unit].unit_kind == PLACEMENT_UNIT_ON_DEMAND;
}

static void placed_check(const struct pack_record *pack,
			 const struct load_layout *layout, uint32_t form,
			 uint32_t first_original_layer)
{
	struct ds41f_placed_layout placed;
	struct ds41f_packing *packing = NULL;
	uint64_t next[CARDS] = { 0 };
	uint32_t matrices[CARDS] = { 0 };
	bool is_placed = true, is_lower = true, is_marked = true;
	expect(ds41f_packing_create(pack, layout, form, &placed, &packing) ==
			       STATUS_OK &&
		       packing != NULL && placed.form == form,
	       "a packing is made");
	if (packing == NULL) {
		return;
	}
	for (uint32_t extent = 0; extent < layout->extent_count; extent++) {
		const uint32_t card = layout->card_of_extent[extent];
		const struct pack_extent *const stored =
			&pack_extents_of(pack)[extent];
		const uint64_t from = layout->byte_offset_of_extent[extent],
			       to = placed.layout.byte_offset_of_extent[extent];
		const uint32_t layer =
			pack_units_of(pack)[stored->unit_index].layer_index;
		const bool is_packed = card < CARDS &&
				       unit_is_expert(pack, extent) &&
				       layer >= first_original_layer;
		is_marked = is_marked &&
			    (placed.is_expert[extent] != 0) == is_packed;
		if (card >= CARDS) {
			is_placed = is_placed && to == from;
			continue;
		}
		next[card] = is_packed ? next[card] : blocks_up(next[card]);
		is_placed = is_placed && to == next[card];
		is_lower = is_lower && to <= from;
		next[card] += is_packed ? MATRICES * (MATRIX_BYTES -
						      saved_bytes(form)) :
					  stored->byte_count;
		matrices[card] += is_packed ? MATRICES : 0u;
	}
	expect(is_marked, "the experts on a card in their pack's format alone "
			  "are packed");
	expect(is_placed, "every extent lies where the walk puts it");
	expect(is_lower, "no extent moves up");
	for (uint32_t card = 0; card < CARDS; card++) {
		const uint64_t least = ds41f_packing_arena_bytes(packing, card);
		expect(placed.layout.card_byte_count[card] ==
				       blocks_up(next[card]) &&
			       packing->matrix_count[card] == matrices[card] &&
			       packing->pack_byte_count[card] ==
				       layout->card_byte_count[card] &&
			       (matrices[card] == 0 ?
					least == layout->card_byte_count[card] :
					least > layout->card_byte_count[card]),
		       "a card's weights, matrices and least arena");
	}
	ds41f_placed_layout_release(&placed);
	free(packing);
}

static struct ds41f_plan *plan_at(const struct pack_record *pack,
				  const struct load_layout *layout,
				  uint32_t bits,
				  const struct program_limits *limits)
{
	struct ds41f_plan *plan = NULL;
	ds41f_expert_scale_bits = bits;
	expect(ds41f_plan_create(pack, layout, limits, &plan) == STATUS_OK,
	       "a plan is made");
	ds41f_expert_scale_bits = DS41F_EXPERT_SCALE_BYTE_BITS;
	if (plan == NULL) {
		give_up("no plan");
	}
	return plan;
}

/* A layer's tables: an entry of the packed plan is the placed offset and the form where the whole one is the pack's. */
static bool entries_are_right(const struct ds41f_plan *whole,
			      const struct ds41f_plan *packed, uint32_t layer)
{
	const struct ds41f_card *const packed_card =
		&packed->cards[packed->layer_card[layer]];
	const bool is_packed = !ds41f_exl3_layer(whole, layer);
	bool is_right = true;
	uint64_t before = 0;
	for (uint32_t index = 0; index < DS41F_EXPERTS * MATRICES; index++) {
		const uint64_t from =
			(&whole->expert_tables[layer][0][0])[index];
		const uint64_t to =
			(&packed->expert_tables[layer][0][0])[index];
		is_right = is_right && EXPERT_SCALE_ENTRY_IS_NAMED(to) &&
			   EXPERT_SCALE_FORM_OF(to) ==
				   (is_packed ? EXPERT_SCALE_NIBBLES :
						EXPERT_SCALE_BYTES) &&
			   EXPERT_SCALE_MATRIX_OFFSET(to) <= from &&
			   EXPERT_SCALE_MATRIX_OFFSET(to) >= before;
		before = index % MATRICES == 0 ?
				 EXPERT_SCALE_MATRIX_OFFSET(to) :
				 before;
	}
	return is_right &&
	       memcmp(packed_card->image +
			      (packed_card->expert_table_offset[layer] -
			       packed_card->state_offset -
			       packed_card->slots_byte_count),
		      packed->expert_tables[layer],
		      sizeof(packed->expert_tables[layer])) == 0;
}

static void plans_check(const struct pack_record *pack,
			const struct load_layout *layout)
{
	struct program_limits limits = { .context_token_limit = CONTEXT,
					 .row_capacity = ROWS,
					 .session_capacity = SESSIONS,
					 .state_width = STATE_WIDTH_16 };
	struct ds41f_plan *const whole =
		plan_at(pack, layout, DS41F_EXPERT_SCALE_BYTE_BITS, &limits);
	struct ds41f_plan *const packed =
		plan_at(pack, layout, DS41F_EXPERT_SCALE_NIBBLE_BITS, &limits);
	expect(whole->packing == NULL && packed->packing != NULL,
	       "the knob decides");
	if (packed->packing == NULL) {
		give_up("the plan at 4 bits packs nothing");
	}
	bool is_same = true, is_named = true;
	for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++) {
		for (uint32_t tensor = 0; tensor < DS41F_TENSOR_LAYER_COUNT;
		     tensor++) {
			const struct ds41f_tensor *const from =
				&whole->layer_tensors[layer][tensor];
			const struct ds41f_tensor *const to =
				&packed->layer_tensors[layer][tensor];
			is_same = is_same && from->card == to->card &&
				  from->stored.byte_count ==
					  to->stored.byte_count &&
				  to->stored.byte_offset <=
					  from->stored.byte_offset &&
				  (from->stored.byte_offset -
				   to->stored.byte_offset) %
						  BLOCK ==
					  0;
		}
		is_named = is_named && entries_are_right(whole, packed, layer);
	}
	expect(is_same, "a layer's tensors move by whole blocks");
	expect(is_named, "every entry of the tables names its matrix's form");
	for (uint32_t card = 0; card < CARDS; card++) {
		const struct ds41f_card *const from = &whole->cards[card],
					       *const to = &packed->cards[card];
		const uint64_t state = from->arena_byte_count -
				       from->state_offset,
			       least = ds41f_packing_arena_bytes(
				       packed->packing, card);
		uint64_t arena = 0;
		expect(to->state_offset < from->state_offset &&
			       to->arena_byte_count ==
				       (to->state_offset + state > least ?
						to->state_offset + state :
						least) &&
			       ds41f_arena_byte_count(packed, card, &arena) ==
				       STATUS_OK &&
			       arena == to->arena_byte_count,
		       "the state behind fewer weights, in the arena a load "
		       "needs");
		bool is_shifted = true;
		for (uint32_t array = 0; array < DS41F_ARRAY_COUNT; array++) {
			const uint64_t at = from->array_offset[array];
			is_shifted = is_shifted &&
				     to->array_offset[array] ==
					     (at == PROGRAM_NOWHERE ?
						      PROGRAM_NOWHERE :
						      at - from->state_offset +
							      to->state_offset);
		}
		expect(is_shifted, "every array keeps its place in the state");
	}
	ds41f_plan_destroy(whole);
	ds41f_plan_destroy(packed);
	/* the references run the pack's own bytes */
	limits.model_words[DS41F_LIMIT_WORD_HC_ROWS] = 1;
	limits.linear_order = LINEAR_ORDER_REFERENCE;
	struct ds41f_plan *const official =
		plan_at(pack, layout, DS41F_EXPERT_SCALE_NIBBLE_BITS, &limits);
	expect(official->packing == NULL, "a reference plans no packing");
	ds41f_plan_destroy(official);
}

/* A layout with an expert in host memory: the experts' kernels read one form, so the plan at 4 bits is the one at 8. */
static void whole_check(const struct pack_record *pack,
			const struct load_layout *layout)
{
	const struct program_limits limits = { .context_token_limit = CONTEXT,
					       .row_capacity = ROWS,
					       .session_capacity = SESSIONS,
					       .state_width = STATE_WIDTH_16 };
	struct ds41f_placed_layout placed;
	struct ds41f_packing *packing = NULL;
	expect(ds41f_packing_create(pack, layout, EXPERT_SCALE_NIBBLES, &placed,
				    &packing) == STATUS_OK &&
		       packing == NULL && placed.is_expert == NULL &&
		       placed.layout.byte_offset_of_extent ==
			       layout->byte_offset_of_extent,
	       "the layout stays the pack's");
	ds41f_placed_layout_release(&placed);
	free(packing);
	struct ds41f_plan *const whole =
		plan_at(pack, layout, DS41F_EXPERT_SCALE_BYTE_BITS, &limits);
	struct ds41f_plan *const asked =
		plan_at(pack, layout, DS41F_EXPERT_SCALE_NIBBLE_BITS, &limits);
	expect(asked->packing == NULL &&
		       memcmp(asked->expert_tables, whole->expert_tables,
			      sizeof(whole->expert_tables)) == 0,
	       "no expert is packed");
	for (uint32_t card = 0; card < CARDS; card++) {
		expect(asked->cards[card].state_offset ==
				       whole->cards[card].state_offset &&
			       asked->cards[card].arena_byte_count ==
				       whole->cards[card].arena_byte_count,
		       "a card's weights and arena are the pack's");
	}
	ds41f_plan_destroy(whole);
	ds41f_plan_destroy(asked);
}

static void sizes_check(const struct pack_record *pack)
{
	uint32_t *const card_of_unit =
		calloc(pack_header_of(pack)->unit_count, sizeof(uint32_t));
	struct load_layout *const layout =
		layout_of(pack, DS41F_TEST_MODEL_V41_UNIT_COUNT);
	const struct program_limits limits = { .context_token_limit = CONTEXT,
					       .row_capacity = ROWS,
					       .session_capacity = SESSIONS,
					       .state_width = STATE_WIDTH_16 };
	if (card_of_unit == NULL) {
		give_up("no memory");
	}
	ds41f_test_model_v41_five_cards(card_of_unit,
					DS41F_TEST_MODEL_V41_UNIT_COUNT, 0);
	const struct placement_record placement = {
		.card_of_unit = card_of_unit,
		.unit_count = pack_header_of(pack)->unit_count,
		.card_count = CARDS
	};
	struct ds41f_plan *const plan =
		plan_at(pack, layout, DS41F_EXPERT_SCALE_NIBBLE_BITS, &limits);
	ds41f_expert_scale_bits = DS41F_EXPERT_SCALE_NIBBLE_BITS;
	for (uint32_t card = 0; card < CARDS; card++) {
		uint64_t state = 0;
		expect(ds41f_state_byte_count(pack, &placement, &limits, card,
					      &state) == STATUS_OK &&
			       layout->card_byte_count[card] + state ==
				       plan->cards[card].arena_byte_count,
		       "the pack's weights and the state's bytes are the "
		       "arena's");
	}
	ds41f_expert_scale_bits = DS41F_EXPERT_SCALE_BYTE_BITS;
	ds41f_plan_destroy(plan);
	load_layout_destroy(layout);
	free(card_of_unit);
}

static void tables_run(void)
{
	static const struct {
		const char *what;
		struct ds41f_test_model_v41_change change;
		uint32_t moved_unit, first_original_layer;
	} cases[] = {
		{ "the model's pack",
		  { DS41F_TEST_MODEL_V41_CHANGE_NONE, NULL, 0 },
		  DS41F_TEST_MODEL_V41_UNIT_COUNT,
		  0 },
		{ "an expert in host memory",
		  { DS41F_TEST_MODEL_V41_CHANGE_NONE, NULL, 0 },
		  DS41F_TEST_MODEL_V41_EXPERT_UNIT(MOVED_LAYER, MOVED_EXPERT),
		  0 },
		{ "a hybrid map",
		  { DS41F_TEST_MODEL_V41_CHANGE_HYBRID, NULL, ORIGINAL_FROM },
		  DS41F_TEST_MODEL_V41_UNIT_COUNT,
		  ORIGINAL_FROM }
	};
	for (uint32_t index = 0; index < sizeof(cases) / sizeof(*cases);
	     index++) {
		struct pack_record *pack = NULL;
		context_text = cases[index].what;
		if (ds41f_test_model_v41_pack_open(cases[index].change,
						   &pack) != STATUS_OK) {
			give_up("the model's pack could not be written");
		}
		struct load_layout *const layout =
			layout_of(pack, cases[index].moved_unit);
		const bool is_packed = cases[index].moved_unit ==
				       DS41F_TEST_MODEL_V41_UNIT_COUNT;
		if (!is_packed) {
			whole_check(pack, layout);
		}
		if (is_packed) {
			placed_check(pack, layout, EXPERT_SCALE_NIBBLES,
				     cases[index].first_original_layer);
		}
		if (is_packed && cases[index].first_original_layer == 0) {
			plans_check(pack, layout);
		}
		if (index == 0) {
			sizes_check(pack);
		}
		load_layout_destroy(layout);
		pack_close(pack);
	}
}

/* ---- the kernels in host memory, from expert_scale_form.h and expert_scales_records.h ---- */

struct packed_calls {
	uint32_t counts[EXPERT_SCALES_LAUNCHES];
	uint64_t broken_offset; /* a byte of the arena to change behind the pack kernel; 0: none */
};

static uint32_t code_of(const unsigned char *packed, uint32_t form,
			uint32_t base, uint32_t byte)
{
	if (form == EXPERT_SCALE_BYTES) {
		return packed[byte];
	}
	const uint32_t bits = CODE_BITS >> form, group = byte / WORD_CODES,
		       place = byte % WORD_CODES, groups = 1u << form;
	uint32_t word;
	memcpy(&word, packed + group / groups * sizeof(word), sizeof(word));
	return base + (word >> (CODE_BITS * place + group % groups * bits) &
		       ((1u << bits) - 1u));
}

static bool scales_stand_in(const struct kernel_launch *launch,
			    unsigned char *arena, uint64_t arena_byte_count,
			    struct packed_calls *calls,
			    enum expert_scales_launch which)
{
	struct expert_scales_record record;
	memcpy(&record, launch->argument, sizeof(record));
	calls->counts[which]++;
	const uint64_t packed_bytes =
		WEIGHT_BYTES + (SCALE_BYTES >> record.form);
	if (record.weight_bytes != WEIGHT_BYTES ||
	    record.scale_words != SCALE_WORDS ||
	    record.full_offset + record.matrix_count * MATRIX_BYTES >
		    arena_byte_count) {
		return false;
	}
	for (uint32_t matrix = 0; matrix < record.matrix_count; matrix++) {
		const unsigned char *const full =
			arena + record.full_offset + matrix * MATRIX_BYTES;
		unsigned char *const packed =
			arena + record.packed_offset + matrix * packed_bytes;
		void *const results = arena + record.result_offset;
		struct expert_scales_result *const result =
			(struct expert_scales_result *)results + matrix;
		if (which == EXPERT_SCALES_MEASURE) {
			*result = (struct expert_scales_result){ UINT8_MAX, 0,
								 0, 0 };
			for (uint32_t byte = 0; byte < SCALE_BYTES; byte++) {
				const uint32_t code = full[WEIGHT_BYTES + byte];
				result->least = code < result->least ?
							code :
							result->least;
				result->largest = code > result->largest ?
							  code :
							  result->largest;
			}
			result->base =
				result->least < EXPERT_SCALE_BASE_SMALLEST ?
					EXPERT_SCALE_BASE_SMALLEST :
				result->least > EXPERT_SCALE_BASE_LARGEST ?
					EXPERT_SCALE_BASE_LARGEST :
					result->least;
			continue;
		}
		if (which == EXPERT_SCALES_PACK) {
			const uint32_t bits = CODE_BITS >> record.form,
				       groups = 1u << record.form;
			memcpy(packed, full, WEIGHT_BYTES);
			memset(packed + WEIGHT_BYTES, 0,
			       SCALE_BYTES >> record.form);
			for (uint32_t byte = 0; byte < SCALE_BYTES; byte++) {
				const uint32_t group = byte / WORD_CODES,
					       code = (full[WEIGHT_BYTES + byte] -
						       result->base) &
						      ((1u << bits) - 1u);
				packed[WEIGHT_BYTES +
				       (uint64_t)(group / groups) * WORD_CODES +
				       byte % WORD_CODES] |=
					(unsigned char)(code << group % groups *
									bits);
			}
			continue;
		}
		for (uint32_t byte = 0; byte < SCALE_BYTES; byte++) {
			result->wrong += code_of(packed + WEIGHT_BYTES,
						 record.form, result->base,
						 byte) !=
					 full[WEIGHT_BYTES + byte];
		}
		result->wrong += memcmp(packed, full, WEIGHT_BYTES) != 0;
	}
	if (which == EXPERT_SCALES_PACK && calls->broken_offset != 0) {
		arena[calls->broken_offset] ^= 1u;
	}
	return true;
}

#define STAND_IN(name, which)                                           \
	static bool name(const struct kernel_launch *launch,            \
			 uint32_t card_index, unsigned char *arena,     \
			 uint64_t arena_byte_count, void *context)      \
	{                                                               \
		(void)card_index;                                       \
		return scales_stand_in(launch, arena, arena_byte_count, \
				       context, which);                 \
	}
STAND_IN(measure_stand_in, EXPERT_SCALES_MEASURE)
STAND_IN(pack_stand_in, EXPERT_SCALES_PACK)
STAND_IN(check_stand_in, EXPERT_SCALES_CHECK)

static bool fill_stand_in(const struct kernel_launch *launch,
			  uint32_t card_index, unsigned char *arena,
			  uint64_t arena_byte_count, void *context)
{
	struct fill_record record;
	(void)card_index;
	(void)context;
	memcpy(&record, launch->argument, sizeof(record));
	const uint64_t bytes = record.word_count * FILL_WORD_BYTES;
	if (record.arena_byte_offset > arena_byte_count ||
	    bytes > arena_byte_count - record.arena_byte_offset) {
		return false;
	}
	memset(arena + record.arena_byte_offset, 0, bytes);
	return true;
}

/* ---- a small pack with real matrices, on a card in host memory ---- */

struct small_case {
	void *pack_bytes;
	struct storage_reader *reader;
	struct pack_record *pack;
	struct load_layout *layout;
	struct ds41f_placed_layout placed;
	struct ds41f_plan *plan;
	struct device_card *card;
	struct packed_calls calls;
	uint64_t arena_byte_count;
};

static unsigned char *extent_bytes(const struct small_case *small,
				   uint32_t extent)
{
	return (unsigned char *)small->pack_bytes +
	       pack_extents_of(small->pack)[extent].byte_offset;
}

static void small_pack_write(struct small_case *small)
{
	static const char *const copy_paths[] = { "small" };
	struct test_pack_unit_plan units[SMALL_UNITS];
	uint64_t byte_count = 0;
	for (uint32_t unit = 0; unit < SMALL_UNITS; unit++) {
		const bool is_stage = unit == 0 || unit == SECOND_STAGE_UNIT ||
				      unit == LAST_UNIT;
		units[unit] = (struct test_pack_unit_plan){
			.unit_kind = is_stage ? PLACEMENT_UNIT_STAGE :
						PLACEMENT_UNIT_ON_DEMAND,
			.layer_index = unit < SECOND_STAGE_UNIT ? 0 :
								  SECOND_LAYER,
			.extent_count = 1,
			.blocks_per_extent =
				unit == LAST_UNIT ? LAST_BLOCKS :
				is_stage	  ? STAGE_BLOCKS :
					   (uint32_t)(EXPERT_BYTES / BLOCK)
		};
	}
	const struct test_pack_plan plan = { "packing", units, SMALL_UNITS,
					     MATRICES, CONTENT_SEED };
	if (test_pack_build(&plan, &small->pack_bytes, &byte_count) !=
	    STATUS_OK) {
		give_up("the small pack could not be built");
	}
	/* the experts' tensors become E2M1 matrices, their scale codes a matrix's own few */
	const struct pack_header *const header = small->pack_bytes;
	const struct pack_extent *const extents =
		(void *)((unsigned char *)small->pack_bytes + BLOCK);
	struct pack_tensor *const tensors =
		(void *)((unsigned char *)small->pack_bytes + BLOCK +
			 header->extent_count * sizeof(struct pack_extent) +
			 header->unit_count * sizeof(struct pack_unit_record));
	for (uint32_t index = 0; index < header->tensor_count; index++) {
		struct pack_tensor *const tensor = &tensors[index];
		if (units[extents[tensor->extent_index].unit_index].unit_kind !=
		    PLACEMENT_UNIT_ON_DEMAND) {
			continue;
		}
		tensor->element_type = PACK_ELEMENT_UINT8;
		tensor->dimension_count = MATRIX_DIMENSIONS;
		tensor->dimensions[0] = DS41F_EXPERT_INNER;
		tensor->dimensions[1] = DS41F_HIDDEN;
		tensor->weight_format = WEIGHT_FORMAT_E2M1_SCALED;
		tensor->bits_per_weight = E2M1_BITS;
		unsigned char *const codes =
			(unsigned char *)small->pack_bytes +
			extents[tensor->extent_index].byte_offset +
			tensor->byte_offset_in_extent + WEIGHT_BYTES;
		for (uint32_t byte = 0; byte < SCALE_BYTES; byte++) {
			codes[byte] =
				(unsigned char)(least_codes[0] +
						index % LEAST_CODES +
						codes[byte] % CODE_SPREAD);
		}
	}
	test_pack_reseal(small->pack_bytes);
	test_memory_storage_reset();
	test_memory_storage_set_pack(small->pack_bytes, byte_count);
	if (test_memory_storage.reader_open(copy_paths, 1, &small->reader) !=
		    STATUS_OK ||
	    pack_open_entry(&test_memory_storage, small->reader,
			    &small->pack) != STATUS_OK) {
		give_up("the small pack could not be opened");
	}
}

/* The plan of the small pack: two layers whose 384 experts are its few again and again, one table each. */
static void small_plan_make(struct small_case *small, uint32_t form)
{
	static const uint32_t layers[] = { 0, SECOND_LAYER };
	uint32_t card_of_unit[SMALL_UNITS] = { 0 };
	small->plan = calloc(1, sizeof(*small->plan));
	if (small->plan == NULL ||
	    load_layout_create(small->pack, card_of_unit, SMALL_UNITS, 1,
			       &small->layout) != STATUS_OK ||
	    ds41f_packing_create(small->pack, small->layout, form,
				 &small->placed,
				 &small->plan->packing) != STATUS_OK ||
	    small->plan->packing == NULL) {
		give_up("the small pack's packing could not be made");
	}
	struct ds41f_plan *const plan = small->plan;
	struct ds41f_card *const card = &plan->cards[0];
	const uint64_t least = ds41f_packing_arena_bytes(plan->packing, 0);
	plan->card_count = 1;
	card->state_offset = small->placed.layout.card_byte_count[0];
	card->arena_byte_count =
		card->state_offset + SMALL_STATE_BYTES > least ?
			card->state_offset + SMALL_STATE_BYTES :
			least;
	card->image_byte_count = SMALL_IMAGE_BYTES;
	card->image = calloc(1, SMALL_IMAGE_BYTES);
	if (card->image == NULL) {
		give_up("no memory");
	}
	for (uint32_t index = 0; index < sizeof(layers) / sizeof(*layers);
	     index++) {
		const uint32_t layer = layers[index];
		card->layers |= DS41F_BIT(layer);
		card->expert_table_offset[layer] =
			card->state_offset +
			(uint64_t)index * DS41F_EXPERT_OFFSETS_BYTES;
		plan->experts[layer] =
			(struct linear_range){ 0, card->state_offset };
		for (uint32_t entry = 0; entry < DS41F_EXPERTS * MATRICES;
		     entry++) {
			const uint32_t unit =
				index == 0 ?
					1u + entry / MATRICES %
							FIRST_LAYER_EXPERTS :
					SECOND_STAGE_UNIT + 1u;
			struct linear_range stored;
			const uint32_t matrix = entry % MATRICES;
			const uint32_t entry_form = ds41f_placed_range(
				&small->placed,
				&pack_tensors_of(
					small->pack)[unit * MATRICES + matrix],
				&stored);
			(&plan->expert_tables[layer][0][0])[entry] =
				EXPERT_SCALE_ENTRY(stored.byte_offset,
						   entry_form, 0);
		}
	}
	small->arena_byte_count = card->arena_byte_count;
}

/* The card, with the kernels above, holds the pack's bytes where the loader puts them. */
static void small_card_open(struct small_case *small)
{
	static const char *const names[EXPERT_SCALES_LAUNCHES] = {
		KERNEL_EXPERT_SCALES_MEASURE, KERNEL_EXPERT_SCALES_PACK,
		KERNEL_EXPERT_SCALES_CHECK
	};
	static const test_host_memory_backend_stand_in
		stand_ins[EXPERT_SCALES_LAUNCHES] = { measure_stand_in,
						      pack_stand_in,
						      check_stand_in };
	test_host_memory_backend_reset(1, small->arena_byte_count);
	test_host_memory_backend_set_arithmetic_class(0,
						      ARITHMETIC_CLASS_SM_80);
	bool is_open = test_host_memory_backend_set_stand_in(KERNEL_FILE_FILL,
							     KERNEL_FILL_WORDS,
							     fill_stand_in,
							     NULL) == STATUS_OK;
	for (uint32_t which = 0; which < EXPERT_SCALES_LAUNCHES; which++) {
		is_open = is_open &&
			  test_host_memory_backend_set_stand_in(
				  KERNEL_FILE_EXPERT_SCALES, names[which],
				  stand_ins[which], &small->calls) == STATUS_OK;
	}
	is_open = is_open &&
		  test_host_memory_backend.card_open(0, small->arena_byte_count,
						     &small->card) == STATUS_OK;
	void *staging = NULL;
	is_open = is_open &&
		  test_host_memory_backend.staging_allocate(
			  (uint64_t)LAST_BLOCKS * BLOCK, &staging) == STATUS_OK;
	for (uint32_t extent = 0; is_open && extent < SMALL_UNITS; extent++) {
		const uint64_t byte_count =
			pack_extents_of(small->pack)[extent].byte_count;
		uint64_t ticket = 0;
		memcpy(staging, extent_bytes(small, extent), byte_count);
		is_open = test_host_memory_backend.upload_begin(
				  small->card,
				  small->layout->byte_offset_of_extent[extent],
				  staging, byte_count, &ticket) == STATUS_OK &&
			  test_host_memory_backend.upload_wait(
				  small->card, ticket,
				  WAIT_LIMIT_NANOSECONDS) == STATUS_OK;
	}
	if (staging != NULL) {
		test_host_memory_backend.staging_free(staging);
	}
	if (!is_open) {
		give_up("the card could not be opened");
	}
}

static void small_open(struct small_case *small, uint32_t form)
{
	memset(small, 0, sizeof(*small));
	small_pack_write(small);
	small_plan_make(small, form);
}

static void small_card_close(struct small_case *small)
{
	test_host_memory_backend.card_close(small->card, 0);
	small->card = NULL;
}

static void small_close(struct small_case *small)
{
	if (small->card != NULL) {
		small_card_close(small);
	}
	ds41f_plan_destroy(small->plan);
	ds41f_placed_layout_release(&small->placed);
	load_layout_destroy(small->layout);
	pack_close(small->pack);
	test_memory_storage.reader_close(small->reader);
	free(small->pack_bytes);
	test_memory_storage_reset();
	test_host_memory_backend_reset(0, 0);
}

/* Every extent where the placed layout says, whole but for its codes' form; the entries give the codes back. */
static void small_weights_check(const struct small_case *small)
{
	const unsigned char *const arena =
		test_host_memory_backend_arena_of(small->card);
	const struct ds41f_plan *const plan = small->plan;
	const struct ds41f_card *const card = &plan->cards[0];
	const uint64_t image_offset = card->state_offset;
	static unsigned char codes[SCALE_BYTES];
	bool is_whole = true, is_given_back = true;
	for (uint32_t unit = 0; unit < SMALL_UNITS; unit++) {
		is_whole =
			is_whole &&
			(small->placed.is_expert[unit] != 0 ||
			 memcmp(arena + small->placed.layout
						.byte_offset_of_extent[unit],
				extent_bytes(small, unit),
				pack_extents_of(small->pack)[unit].byte_count) ==
				 0);
	}
	expect(is_whole, "the other extents moved whole");
	for (uint32_t index = 0; index < FIRST_LAYER_EXPERTS * MATRICES;
	     index++) {
		const uint64_t entry = (&plan->expert_tables[0][0][0])[index];
		const unsigned char *const packed =
			arena + EXPERT_SCALE_MATRIX_OFFSET(entry);
		const unsigned char *const full =
			extent_bytes(small, 1u + index / MATRICES) +
			(index % MATRICES) * MATRIX_BYTES;
		expert_scales_unpack(packed + WEIGHT_BYTES, SCALE_WORDS, entry,
				     codes);
		is_given_back =
			is_given_back &&
			memcmp(packed, full, WEIGHT_BYTES) == 0 &&
			memcmp(codes, full + WEIGHT_BYTES, SCALE_BYTES) == 0;
		for (uint32_t byte = 0; byte < SCALE_BYTES; byte++) {
			is_given_back = is_given_back &&
					code_of(packed + WEIGHT_BYTES,
						EXPERT_SCALE_FORM_OF(entry),
						EXPERT_SCALE_ENTRY_BASE(entry),
						byte) == codes[byte];
		}
	}
	expect(is_given_back, "each matrix is the pack's, its codes read back");
	expect(memcmp(card->image, plan->expert_tables[0],
		      DS41F_EXPERT_OFFSETS_BYTES) == 0 &&
		       memcmp(card->image + DS41F_EXPERT_OFFSETS_BYTES,
			      plan->expert_tables[SECOND_LAYER],
			      DS41F_EXPERT_OFFSETS_BYTES) == 0,
	       "the image holds the tables with their bases");
	expect(image_offset + SMALL_IMAGE_BYTES <= card->arena_byte_count,
	       "the image lies in the arena");
}

MUST_CHECK static result_status small_run(struct small_case *small)
{
	void *staging = NULL;
	bool staging_is_read = false;
	if (test_host_memory_backend.staging_allocate(
		    ds41f_packing_staging_bytes(small->plan->packing),
		    &staging) != STATUS_OK) {
		give_up("no staging memory");
	}
	const result_status status = ds41f_packing_run(
		small->plan, &test_host_memory_backend, &small->card, staging,
		WAIT_LIMIT_NANOSECONDS, &staging_is_read);
	expect(!staging_is_read, "nothing reads the staging memory");
	test_host_memory_backend.staging_free(staging);
	return status;
}

static void small_card_run(void)
{
	struct small_case small;
	context_text = "a card packs";
	small_open(&small, EXPERT_SCALE_NIBBLES);
	small_card_open(&small);
	expect(small_run(&small) == STATUS_OK, "the card packs");
	small_weights_check(&small);
	expect(small.calls.counts[EXPERT_SCALES_MEASURE] ==
			       small.calls.counts[EXPERT_SCALES_CHECK] &&
		       small.calls.counts[EXPERT_SCALES_PACK] == PACK_LAUNCHES,
	       "a run of nine experts goes through the scratch twice, the tenth alone");
	const uint32_t packs = small.calls.counts[EXPERT_SCALES_PACK];
	expect(small_run(&small) == STATUS_OK &&
		       small.calls.counts[EXPERT_SCALES_PACK] == packs,
	       "once done it is done");
	small_close(&small);
}

/* The arena's initialisation around it: the zeros and the image over the scratch, then the relaxed order's check. */
static void small_arena_run(void)
{
	struct small_case small;
	context_text = "arena_initialise";
	small_open(&small, EXPERT_SCALE_NIBBLES);
	small.plan->limits.cmp_order = CMP_ORDER_RELAXED;
	small_card_open(&small);
	expect(ds41f_arena_initialise(small.plan, &test_host_memory_backend,
				      &small.card,
				      WAIT_LIMIT_NANOSECONDS) == STATUS_OK,
	       "the arena is initialised");
	small_weights_check(&small);
	const unsigned char *const arena =
		test_host_memory_backend_arena_of(small.card);
	const struct ds41f_card *const card = &small.plan->cards[0];
	bool is_zero = memcmp(arena + card->state_offset, card->image,
			      SMALL_IMAGE_BYTES) == 0;
	for (uint64_t at = card->state_offset + SMALL_IMAGE_BYTES;
	     at < card->arena_byte_count; at++) {
		is_zero = is_zero && arena[at] == 0;
	}
	expect(is_zero, "the state is the image, then zeros");
	expect(small.plan->expert_folds_admitted[0] &&
		       small.plan->expert_folds_admitted[SECOND_LAYER],
	       "the relaxed order reads the packed scales");
	expect(test_host_memory_backend_staging_block_count() == 0,
	       "no staging memory is left");
	small_close(&small);
}

enum small_fault {
	FAULT_CODE_LARGE, /* a code 15 above its matrix's least and more */
	FAULT_CODE_SMALL, /* a code below every base */
	FAULT_BROKEN, /* a packed byte changes */
	FAULT_LAUNCH,
	FAULT_ARENA_SHORT,
	SMALL_FAULTS
};

static void small_faults_run(void)
{
	static const struct {
		const char *what;
		result_status status;
		bool may_run_again; /* on a card loaded again */
	} faults[SMALL_FAULTS] = {
		[FAULT_CODE_LARGE] = { "a code too large", STATUS_UNSUPPORTED,
				       false },
		[FAULT_CODE_SMALL] = { "a code too small", STATUS_UNSUPPORTED,
				       false },
		[FAULT_BROKEN] = { "a packed code that differs",
				   STATUS_DEVICE_ERROR, false },
		[FAULT_LAUNCH] = { "a launch that faults", STATUS_DEVICE_ERROR,
				   false },
		[FAULT_ARENA_SHORT] = { "an arena too short",
					STATUS_INVALID_ARGUMENT, true }
	};
	for (uint32_t fault = 0; fault < SMALL_FAULTS; fault++) {
		struct small_case small;
		context_text = faults[fault].what;
		small_open(&small, EXPERT_SCALE_NIBBLES);
		unsigned char *const codes =
			extent_bytes(&small, BROKEN_EXPERT) + WEIGHT_BYTES;
		if (fault == FAULT_CODE_LARGE || fault == FAULT_CODE_SMALL) {
			codes[BROKEN_CODE] =
				fault == FAULT_CODE_LARGE ? LARGE_CODE : 1u;
		}
		small.arena_byte_count -= fault == FAULT_ARENA_SHORT ? BLOCK :
								       0u;
		small_card_open(&small);
		small.calls.broken_offset =
			fault == FAULT_BROKEN ?
				small.placed.layout.byte_offset_of_extent
						[LAST_UNIT - 1u] +
					WEIGHT_BYTES + BROKEN_CODE :
				0u;
		if (fault == FAULT_LAUNCH) {
			test_host_memory_backend_fail_launch(0, FAILED_LAUNCH);
		}
		expect(small_run(&small) == faults[fault].status,
		       "the packing fails with its status");
		expect(!small.plan->packing->is_done &&
			       small.plan->packing->is_begun ==
				       !faults[fault].may_run_again,
		       "it says whether the weights are still the pack's");
		if (!faults[fault].may_run_again) {
			const uint64_t work =
				test_host_memory_backend_work_count();
			expect(small_run(&small) == STATUS_INVALID_ARGUMENT &&
				       test_host_memory_backend_work_count() ==
					       work,
			       "it does not begin again");
		}
		small_close(&small);
	}
}

int main(void)
{
	tables_run();
	small_card_run();
	small_arena_run();
	small_faults_run();
	(void)printf("ds41f_packing_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
