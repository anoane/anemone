/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Complete image-program preparation over synthetic pack tables and 4 KiB host-memory cards. No weights or kernels
 * execute. Base programs are prepared before vision registration, then compared byte for byte after it. Then the
 * plans of a pack with the image encoder's tower, on card 0 beside the sessions' rows and on the last card apart from
 * them. */
#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "models/deepseek_v41_flash/vision/ds41f_vision_step.h"
#include "models/deepseek_v41_flash/vision/ds41f_image_routing.h"
#include "engine/storage/load/loader.h"
#include "engine/runtime/step/step.h"
#include "engine/runtime/step/step_driver.h"
#include "support/step_model_numbers.h"
#include "engine/runtime/step/step_images.h"
#include "support/engram_pack.h"
#include "support/host_memory_backend.h"
#include "support/memory_storage.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/tensors/ds41f_tensors.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"
#include "models/deepseek_v41_flash/support/ds41f_test_pack.h"
#include "engine/runtime/step/step_validation.h"
#include "models/model_registry.h"

#define TEST_CARDS DS41F_TEST_MODEL_V41_CARDS
#define TEST_CONTEXT 16384u
#define TEST_CAPACITY 2048u
#define TEST_SESSIONS 3u
#define TEST_FEWER_ROWS 5120u /* a session's window of image rows */
#define TEST_HOST_BYTES 4096u
#define TEST_WAIT_NS 1000000000ull
#define TEST_WIDE_ROWS 64u
#define TEST_FULL_ROWS 1100u
#define TEST_DRIVER_PROGRAMS 4u
#define TEST_RESULT_CARD (TEST_CARDS - 1u)
#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))
#define VISION_STEP_MERGE_NAME "vision_step_merge"

static const struct {
	enum program_kind kind;
	uint32_t rows;
} program_forms[] = { { PROGRAM_THIN, 1u },
		      { PROGRAM_THIN, LINEAR_MAXIMUM_ROWS },
		      { PROGRAM_WIDE, TEST_WIDE_ROWS },
		      { PROGRAM_FULL, TEST_WIDE_ROWS },
		      { PROGRAM_FULL, TEST_FULL_ROWS } };
static uint32_t failures, maximum_kernels;
static uint32_t selected_class, selected_draft, selected_order;

static bool require(bool valid, const char *description)
{
	if (!valid) {
		(void)fprintf(stderr,
			      "FAILED: image program class=%" PRIu32
			      " draft=%" PRIu32 " order=%" PRIu32 ": %s\n",
			      selected_class, selected_draft, selected_order,
			      description);
		failures++;
	}
	return valid;
}

static bool same_bytes(const void *first, const void *second, size_t bytes)
{
	return bytes == 0 || (first != NULL && second != NULL &&
			      memcmp(first, second, bytes) == 0);
}

/* Compare every published scalar and every array's bytes; allocation addresses are intentionally excluded. */
static bool same_program(const struct execution_program *first,
			 const struct execution_program *second)
{
	if (first == NULL || second == NULL ||
	    !same_bytes(&first->limits, &second->limits,
			sizeof(first->limits)) ||
	    first->card_count != second->card_count ||
	    first->segment_count != second->segment_count ||
	    first->hand_off_count != second->hand_off_count ||
	    first->row_count != second->row_count ||
	    first->result_card != second->result_card ||
	    first->expert_pause_count != second->expert_pause_count ||
	    first->host_expert_count != second->host_expert_count ||
	    first->kind != second->kind ||
	    first->lease_count != second->lease_count ||
	    first->session_range_count != second->session_range_count ||
	    first->front_segment_count != second->front_segment_count ||
	    first->cone_rows != second->cone_rows ||
	    first->checkpoint_count != second->checkpoint_count ||
	    first->draft_segment_first != second->draft_segment_first) {
		return false;
	}
	for (uint32_t card = 0; card < first->card_count; card++) {
		const struct program_card_record
			*const left = &first->cards[card],
			       *const right = &second->cards[card];
		const uint64_t left_fields[] = {
			left->arena_byte_count,	  left->step_offset,
			left->session_offset,	  left->result_offset,
			left->logits_offset,	  left->streams_offset,
			left->carried_pre_offset, left->engram_rows_offset,
			left->engram_tables,	  left->launch_count,
			left->view_count,	  left->round_offset
		};
		const uint64_t right_fields[] = {
			right->arena_byte_count,   right->step_offset,
			right->session_offset,	   right->result_offset,
			right->logits_offset,	   right->streams_offset,
			right->carried_pre_offset, right->engram_rows_offset,
			right->engram_tables,	   right->launch_count,
			right->view_count,	   right->round_offset
		};
		if (!same_bytes(left_fields, right_fields,
				sizeof(left_fields)) ||
		    !same_bytes(left->launches, right->launches,
				(size_t)left->launch_count *
					sizeof(*left->launches)) ||
		    !same_bytes(left->views, right->views,
				(size_t)left->view_count *
					sizeof(*left->views))) {
			return false;
		}
	}
	return same_bytes(first->segments, second->segments,
			  (size_t)first->segment_count *
				  sizeof(*first->segments)) &&
	       same_bytes(first->hand_offs, second->hand_offs,
			  (size_t)first->hand_off_count *
				  sizeof(*first->hand_offs)) &&
	       same_bytes(first->expert_pauses, second->expert_pauses,
			  (size_t)first->expert_pause_count *
				  sizeof(*first->expert_pauses)) &&
	       same_bytes(first->host_expert_offsets,
			  second->host_expert_offsets,
			  (size_t)first->host_expert_count *
				  sizeof(*first->host_expert_offsets)) &&
	       same_bytes(first->session_ranges, second->session_ranges,
			  (size_t)first->session_range_count *
				  sizeof(*first->session_ranges)) &&
	       same_bytes(first->checkpoints, second->checkpoints,
			  (size_t)first->checkpoint_count *
				  sizeof(*first->checkpoints)) &&
	       same_bytes(first->leases, second->leases,
			  (size_t)first->lease_count * sizeof(*first->leases));
}

static uint32_t kernel_count(uint32_t card)
{
	uint32_t count = 0;
	struct test_host_memory_backend_kernel kernel;
	while (count < BACKEND_MAXIMUM_KERNELS &&
	       test_host_memory_backend_kernel_of(card, count, &kernel)) {
		count++;
	}
	return count;
}

static bool image_launches_present(const struct execution_program *program)
{
	uint32_t merges = 0, routes = 0, gates = 0;
	for (uint32_t card = 0; card < program->card_count; card++) {
		for (uint32_t index = 0;
		     index < program->cards[card].launch_count; index++) {
			const struct kernel_launch *const launch =
				&program->cards[card].launches[index];
			struct test_host_memory_backend_kernel kernel;
			if (!require(
				    test_host_memory_backend_kernel_of(
					    card, launch->kernel, &kernel),
				    "every image launch names a registered kernel")) {
				return false;
			}
			merges += strcmp(kernel.function_name,
					 VISION_STEP_MERGE_NAME) == 0 ?
					  1u :
					  0u;
			routes += strcmp(kernel.kernel_file_name,
					 DS41F_MODULE_IMAGE_ROUTING) == 0 ?
					  1u :
					  0u;
			gates += strcmp(kernel.kernel_file_name,
					DS41F_MODULE_IMAGE_ENGRAM) == 0 ?
					 1u :
					 0u;
		}
	}
	return require(
		merges != 0 && routes != 0 && gates != 0,
		"image programs include embedding replacement, VL routing and masked Engram gates");
}

static struct ds41f_plan *
make_plan(const struct model_program_operations *model,
	  const struct pack_record *pack, bool draft,
	  enum linear_order_code order, uint32_t result_card,
	  uint32_t image_rows)
{
	uint32_t placement[DS41F_TEST_MODEL_V41_DRAFT_UNIT_COUNT] = { 0 };
	const uint32_t units = draft ? DS41F_TEST_MODEL_V41_DRAFT_UNIT_COUNT :
				       DS41F_TEST_MODEL_V41_UNIT_COUNT;
	ds41f_test_model_v41_five_cards(placement, 0, 0);
	for (uint32_t unit = 0; unit < DS41F_TEST_MODEL_V41_UNIT_COUNT; unit++)
		placement[unit] = placement[unit] == TEST_RESULT_CARD ?
					  result_card :
					  placement[unit];
	if (draft) {
		ds41f_test_model_v41_draft_place(placement, result_card);
	}
	const struct program_limits limits = { TEST_CONTEXT,
					       TEST_CAPACITY,
					       TEST_SESSIONS,
					       STATE_WIDTH_16,
					       LINEAR_PROFILE_PRECISION,
					       order,
					       CMP_ORDER_REFERENCE,
					       draft ? DS41F_DRAFT_BLOCK : 0,
					       { { 0, 0, image_rows } } };
	struct load_layout *layout = NULL;
	struct model_plan *plan = NULL;
	result_status status =
		load_layout_create(pack, placement, units, TEST_CARDS, &layout);
	if (status == STATUS_OK) {
		status = model->plan_create(pack, layout, &limits, &plan);
	}
	(void)require(status == STATUS_OK && plan != NULL,
		      "make table-only base model plan");
	load_layout_destroy(layout);
	return (void *)plan;
}

static void run_case(const struct model_program_operations *model,
		     const struct pack_record *pack,
		     const struct engram_record *engram,
		     uint32_t arithmetic_class, bool draft,
		     enum linear_order_code order)
{
	selected_class = arithmetic_class;
	selected_draft = draft ? 1u : 0u;
	selected_order = (uint32_t)order;
	struct ds41f_plan *const plan =
		make_plan(model, pack, draft, order, TEST_RESULT_CARD, 0);
	if (plan == NULL) {
		return;
	}
	struct device_card *cards[TEST_CARDS] = { NULL };
	struct card_description_record descriptions[TEST_CARDS] = { 0 };
	struct execution_program *base[COUNT_OF(program_forms)] = { NULL };
	struct execution_program *images[COUNT_OF(program_forms)] = { NULL };
	const struct execution_program *base_driver[TEST_DRIVER_PROGRAMS] = {
		NULL
	};
	const struct execution_program *image_driver[TEST_DRIVER_PROGRAMS] = {
		NULL
	};
	test_host_memory_backend_reset(TEST_CARDS, TEST_HOST_BYTES);
	bool ready = true;
	for (uint32_t card = 0; card < TEST_CARDS; card++) {
		test_host_memory_backend_set_arithmetic_class(
			card, arithmetic_class == ARITHMETIC_CLASS_SM_80 ?
				      ARITHMETIC_CLASS_SM_80 :
				      ARITHMETIC_CLASS_SM_120);
		const result_status described =
			test_host_memory_backend.card_describe(
				card, &descriptions[card]);
		const result_status opened = test_host_memory_backend.card_open(
			card, TEST_HOST_BYTES, &cards[card]);
		ready = require(described == STATUS_OK && opened == STATUS_OK,
				"open 4 KiB host-memory cards") &&
			ready;
		descriptions[card].arithmetic_class = arithmetic_class;
	}
	/* Preparing every base shape first pins all legacy handles before image-only functions are registered. */
	for (uint32_t index = 0; ready && index < COUNT_OF(program_forms);
	     index++) {
		const result_status status = model->program_prepare(
			(const void *)plan, &test_host_memory_backend, cards,
			descriptions, program_forms[index].kind,
			program_forms[index].rows, &base[index]);
		ready = require(status == STATUS_OK && base[index] != NULL,
				"prepare every legacy program first");
	}
	const uint64_t old_arena = plan->cards[0].arena_byte_count;
	plan->vision.enabled = true;
	uint64_t arena_end = 0;
	const result_status reserved = ds41f_model_vision_arena(
		&plan->vision, 0, &plan->limits, old_arena, &arena_end);
	ready = require(reserved == STATUS_OK && arena_end > old_arena &&
				plan->vision.text_arena_bytes == old_arena,
			"append virtual vision ranges while preserving the text arena") &&
		ready;
	plan->cards[0].arena_byte_count = arena_end;
	for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++) {
		/* Immutable dummy bytes from a different F32 tensor; no range aliases scores, text bias or experts. */
		const uint64_t offset =
			plan->layer_tensors[layer][DS41F_TENSOR_ATTENTION_MIX]
				.stored.byte_offset;
		const uint64_t aligned =
			(offset + DS41F_VISION_ALIGNMENT - 1u) /
			DS41F_VISION_ALIGNMENT * DS41F_VISION_ALIGNMENT;
		plan->vision.router_bias[layer] =
			(struct linear_range){ aligned,
					       DS41F_ROUTER_ROW_BYTES };
	}
	for (uint32_t index = 0; ready && index < COUNT_OF(program_forms);
	     index++) {
		result_status status = ds41f_image_program_prepare(
			plan, &test_host_memory_backend, cards, descriptions,
			program_forms[index].kind, program_forms[index].rows,
			&images[index]);
		ready = require(
			status == STATUS_OK && images[index] != NULL,
			"prepare the complete image-capable model program");
		if (!ready) {
			break;
		}
		(void)image_launches_present(images[index]);
		bool unsupported = false;
		const char *const problem = step_program_problem(
			images[index], base[0], cards, engram, &unsupported);
		if (!require(
			    problem == NULL && !unsupported,
			    "image program retains base topology and state metadata") &&
		    problem != NULL) {
			(void)fprintf(stderr, "image program metadata: %s\n",
				      problem);
		}
		struct execution_program *again = NULL;
		status = model->program_prepare(
			(const void *)plan, &test_host_memory_backend, cards,
			descriptions, program_forms[index].kind,
			program_forms[index].rows, &again);
		(void)require(
			status == STATUS_OK && same_program(base[index], again),
			"vision-enabled plan preserves every text program scalar and published byte");
		model->program_destroy(again);
		if (index < TEST_DRIVER_PROGRAMS) {
			base_driver[index] = base[index];
			image_driver[index] = images[index];
		}
	}
	struct step_driver *driver = NULL;
	if (ready) {
		const result_status created = step_driver_create(
			&test_host_memory_backend, cards, base_driver,
			TEST_DRIVER_PROGRAMS, engram, &test_step_model_numbers,
			TEST_WAIT_NS, &driver);
		(void)require(
			created == STATUS_OK && driver != NULL,
			"base programs create a driver without vision snapshot arrays");
		if (driver != NULL) {
			(void)require(
				step_images_attach(
					driver, &ds41f_encoder_operations,
					(const void *)plan,
					descriptions[0].arithmetic_class) ==
					STATUS_OK,
				"complete vision encoder registers within the card kernel bound");
			(void)require(
				step_image_programs_attach(
					driver, image_driver,
					TEST_DRIVER_PROGRAMS) == STATUS_OK,
				"complete image alternatives attach to the base driver");
		}
	}
	step_driver_destroy(driver);
	uint32_t case_maximum = 0;
	for (uint32_t card = 0; card < TEST_CARDS; card++) {
		const uint32_t count = kernel_count(card);
		case_maximum = count > case_maximum ? count : case_maximum;
		maximum_kernels = count > maximum_kernels ? count :
							    maximum_kernels;
		(void)require(count <= BACKEND_MAXIMUM_KERNELS,
			      "prepared kernel count remains within the bound");
		for (uint32_t index = 0; index < COUNT_OF(program_forms);
		     index++) {
			if (card == 0) {
				model->program_destroy(base[index]);
				model->program_destroy(images[index]);
			}
		}
		test_host_memory_backend.card_close(cards[card], TEST_WAIT_NS);
	}
	(void)require(
		test_host_memory_backend_work_count() == 0,
		"preparation and metadata validation submit no kernels or transfers");
	(void)printf("image programs: class=%" PRIu32 " draft=%" PRIu32
		     " order=%" PRIu32 " maximum kernels=%" PRIu32 "/%u\n",
		     arithmetic_class, selected_draft, selected_order,
		     case_maximum, (uint32_t)BACKEND_MAXIMUM_KERNELS);
	model->plan_destroy((void *)plan);
}

/* The bytes of a card's arena from its state on, the encoder's and the sessions' image areas apart */
static uint64_t text_state_bytes(const struct ds41f_plan *plan, uint32_t card,
				 uint64_t text_end)
{
	return text_end - plan->cards[card].state_offset;
}

static uint64_t arena_state_bytes(const struct ds41f_plan *plan, uint32_t card)
{
	return text_state_bytes(plan, card, plan->cards[card].arena_byte_count);
}

/* What step_session_identity makes of a plan's first program: a part of the name of a saved session's folder */
static uint64_t session_identity(const struct model_program_operations *model,
				 const struct ds41f_plan *plan)
{
	struct device_card *cards[TEST_CARDS] = { NULL };
	struct card_description_record descriptions[TEST_CARDS] = { 0 };
	struct execution_program *program = NULL;
	bool ready = true;
	uint64_t identity = 0;
	test_host_memory_backend_reset(TEST_CARDS, TEST_HOST_BYTES);
	for (uint32_t card = 0; card < TEST_CARDS; card++) {
		test_host_memory_backend_set_arithmetic_class(
			card, ARITHMETIC_CLASS_SM_80);
		ready = test_host_memory_backend.card_describe(
				card, &descriptions[card]) == STATUS_OK &&
			ready;
		ready = test_host_memory_backend.card_open(
				card, TEST_HOST_BYTES, &cards[card]) ==
				STATUS_OK &&
			ready;
	}
	if (require(ready && model->program_prepare((const void *)plan,
						    &test_host_memory_backend,
						    cards, descriptions,
						    program_forms[0].kind,
						    program_forms[0].rows,
						    &program) == STATUS_OK,
		    "prepare a program for its session identity")) {
		const struct execution_program *programs[] = { program };
		const struct step_driver driver = {
			.programs = programs, .model = test_step_model_numbers
		};
		(void)require(program->session_range_count != 0,
			      "the program has a session's arrays");
		identity = step_session_identity(&driver);
	}
	model->program_destroy(program);
	for (uint32_t card = 0; card < TEST_CARDS; card++)
		test_host_memory_backend.card_close(cards[card], TEST_WAIT_NS);
	return identity;
}

/* A pack with the tower (in the draft's unit, so on the head's card) against the same pack without it. The head on card
 * 0: the encoder's areas, then the sessions' behind card 0's text arena, and the launches write the sessions' rows. The
 * head on the last card: the encoder's areas and an image's rows there, the sessions' alone on card 0, which is the one
 * card the driver carries rows to; every text array where it is without images; no other card holds anything more. */
static void tower_plans(const struct model_program_operations *model,
			const struct pack_record *plain_pack,
			const struct pack_record *tower_pack)
{
	for (uint32_t result_card = 0; result_card < TEST_CARDS;
	     result_card += TEST_RESULT_CARD) {
		struct ds41f_plan *const plain =
			make_plan(model, plain_pack, true,
				  LINEAR_ORDER_REFERENCE, result_card, 0);
		struct ds41f_plan *const plan =
			make_plan(model, tower_pack, true,
				  LINEAR_ORDER_REFERENCE, result_card, 0);
		struct ds41f_plan *const fewer = make_plan(
			model, tower_pack, true, LINEAR_ORDER_REFERENCE,
			result_card, TEST_FEWER_ROWS);
		if (plain == NULL || plan == NULL || fewer == NULL) {
			model->plan_destroy((void *)plain);
			model->plan_destroy((void *)plan);
			model->plan_destroy((void *)fewer);
			continue;
		}
		const struct ds41f_model_vision *const vision = &plan->vision;
		const struct model_encoder_description encoder =
			ds41f_encoder_operations.describe((const void *)plan);
		const bool is_apart = result_card != 0;
		(void)require(!plain->vision.enabled && vision->enabled &&
				      encoder.enabled &&
				      encoder.encoder_card == result_card,
			      "the encoder on the card of the tower's unit");
		(void)require(
			encoder.rank_count == (is_apart ? 1u : 0u) &&
				(!is_apart ||
				 (encoder.rank_rows[0] ==
					  vision->session_embeddings
						  .byte_offset &&
				  encoder.rank_sessions[0] ==
					  encoder.session_offset &&
				  encoder.image_rows_offset ==
					  vision->encoded.byte_offset +
						  vision->encoded.byte_count &&
				  vision->merged.byte_count ==
					  vision->encoded.byte_count)) &&
				(is_apart || vision->merged.byte_count == 0),
			"an image's rows are carried to card 0 where the encoder is on another");
		(void)require(
			vision->session_rows == DS41F_VISION_SESSION_ROWS &&
				text_state_bytes(plan, 0,
						 vision->text_arena_bytes) ==
					arena_state_bytes(plain, 0) &&
				(is_apart ? vision->session_embeddings
							    .byte_offset ==
						    vision->text_arena_bytes :
					    vision->scratch.byte_offset ==
						    vision->text_arena_bytes) &&
				plan->cards[0].arena_byte_count ==
					vision->session_metadata.byte_offset +
						(uint64_t)TEST_SESSIONS *
							DS41F_VISION_SESSION_METADATA_BYTES,
			"card 0: its text arrays, then the sessions' image rows and records");
		if (is_apart)
			(void)require(
				text_state_bytes(plan, result_card,
						 vision->scratch.byte_offset) ==
						arena_state_bytes(
							plain, result_card) &&
					plan->cards[result_card]
							.arena_byte_count ==
						vision->merged.byte_offset +
							vision->merged
								.byte_count,
				"the encoder's card: its text arrays, then the encoder's areas and an image's rows");
		for (uint32_t card = 0; card < TEST_CARDS; card++)
			(void)require(
				plan->cards[card].arena_byte_count -
						fewer->cards[card]
							.arena_byte_count ==
					(card == 0 ?
						 (uint64_t)TEST_SESSIONS *
							 (DS41F_VISION_SESSION_ROWS -
							  TEST_FEWER_ROWS) *
							 DS41F_HIDDEN_ROW_BYTES :
						 0u),
				"smaller windows take their rows off card 0 alone");
		(void)require(
			fewer->vision.session_rows == TEST_FEWER_ROWS &&
				fewer->vision.session_metadata.byte_count ==
					vision->session_metadata.byte_count,
			"windows of the limits' image rows");
		const uint64_t plain_identity = session_identity(model, plain);
		(void)require(
			plain_identity != 0 &&
				session_identity(model, plan) ==
					plain_identity &&
				session_identity(model, fewer) ==
					plain_identity,
			"a saved session's identity holds nothing of the encoder, its card or the windows");
		for (uint32_t card = 1; card < TEST_CARDS; card++)
			(void)require(
				card == result_card ||
					arena_state_bytes(plan, card) ==
						arena_state_bytes(plain, card),
				"no other card holds anything of the images");
		model->plan_destroy((void *)fewer);
		model->plan_destroy((void *)plan);
		model->plan_destroy((void *)plain);
	}
}

static void tower_cases(const struct model_program_operations *model)
{
	const struct ds41f_test_model_v41_change change = {
		DS41F_TEST_MODEL_V41_CHANGE_NONE, NULL, 0
	};
	struct pack_record *plain = NULL, *tower = NULL;
	test_memory_storage_reset();
	if (require(ds41f_test_model_v41_draft_pack_open(change, &plain) ==
				    STATUS_OK &&
			    ds41f_test_model_v41_tower_pack_open(
				    change, &tower) == STATUS_OK,
		    "open the pack with the tower and the one without"))
		tower_plans(model, plain, tower);
	pack_close(tower);
	pack_close(plain);
	test_memory_storage_reset();
}

int main(void)
{
	const struct model_program_operations *const model =
		model_registry_program(DS41F_MODEL_NAME);
	if (!require(model != NULL, "model operations available")) {
		return EXIT_FAILURE;
	}
	const uint32_t classes[] = { ARITHMETIC_CLASS_SM_80,
				     ARITHMETIC_CLASS_SM_120_NATIVE,
				     ARITHMETIC_CLASS_SM_120 };
	for (uint32_t draft = 0; draft <= 1u; draft++) {
		struct pack_record *pack = NULL;
		struct engram_record *engram = NULL;
		unsigned char *engram_bytes = NULL;
		test_memory_storage_reset();
		const struct ds41f_test_model_v41_change change = {
			DS41F_TEST_MODEL_V41_CHANGE_NONE, NULL, 0
		};
		const result_status opened =
			draft != 0 ?
				ds41f_test_model_v41_draft_pack_open(change,
								     &pack) :
				ds41f_test_model_v41_pack_open(change, &pack);
		const result_status tables =
			test_engram_pack_open(&engram_bytes, &engram);
		if (require(opened == STATUS_OK && tables == STATUS_OK,
			    "open synthetic checkpoint and Engram table metadata")) {
			for (uint32_t class_index = 0;
			     class_index < COUNT_OF(classes); class_index++) {
				for (uint32_t order = LINEAR_ORDER_FIXED;
				     order <= LINEAR_ORDER_REFERENCE; order++) {
					run_case(model, pack, engram,
						 classes[class_index],
						 draft != 0,
						 (enum linear_order_code)order);
				}
			}
		}
		engram_close(engram);
		free(engram_bytes);
		pack_close(pack);
		test_memory_storage_reset();
	}
	tower_cases(model);
	(void)printf("model_vision_program_test: maximum kernels=%" PRIu32
		     ", failures=%" PRIu32 "\n",
		     maximum_kernels, failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
