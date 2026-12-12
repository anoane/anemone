/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * test_function_model_test: the tests' function model (test_function_model.h) as the engine reads a model, with no
 * model of the build needed.
 *
 *   - It registers: the build's lists with its entry, the synthetic format and the test pre-tokenizer behind them pass
 *     the registry's checks; the entry listed twice is refused.
 *   - Its descriptor holds the tests' numbers, its checkpoint names the synthetic format, its step numbers are the
 *     tests', its options admit PP5 alone, its EXL3 map model is its pack's experts.
 *   - The synthetic format renders a conversation with tools and thinking to its bytes and its marker spans, and
 *     refuses a document that is not an array, a role of none of its four, and a prompt beyond the capacity.
 *   - Its pack opens, bfloat16 and with EXL3 experts, its header naming it; one naming another model is not its own
 *     (describe STATUS_UNSUPPORTED); its mixed pack holds the one routed matrix of the other width, and a matrix it
 *     does not hold is refused, for a pack and for a name.
 *   - Its encoder of no tower: enabled on its image plan alone, its areas in that plan's arena, no kernel, no image
 *     admitted or prepared, no processor, a session's record its spans; an image plan of refused limits refused.
 *   - Its program table on one card of the host-memory backend: describe, the state of a placement, a plan of its
 *     layout, the arena, its initialisation, a THIN program of one launch with the plan's areas, which a step driver
 *     takes; a WIDE one STATUS_UNSUPPORTED, more rows than the plan's or a second card's placement refused.
 * A failure is one line on the standard output: the case, and what was expected of it.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/runtime/step/step.h"
#include "engine/storage/load/loader.h"
#include "models/model_encoder.h"
#include "models/model_options.h"
#include "models/model_program.h"
#include "models/model_registry.h"
#include "support/engine_model_numbers.h"
#include "support/host_memory_backend.h"
#include "support/step_model_numbers.h"
#include "support/test_function_model.h"
#include "support/test_geometry.h"
#include "support/test_pretokenizer.h"
#include "support/test_prompt_format.h"

#define COUNT_OF(table) (sizeof(table) / sizeof((table)[0]))
#define PROMPT_BYTES 512u
#define SHORT_PROMPT_BYTES 8u
#define CONTEXT 256u
#define ROWS 4u
#define SESSIONS 2u
#define EXL3_WIDTH 3u
/* the mixed pack's one matrix: layer 0's expert 0 of the second kind, of OTHER_WIDTH */
#define OTHER_WIDTH 2u
#define OTHER_KIND 1u
#define SHORT_NAME_BYTES 8u /* too short for a routed matrix's name */
#define WAIT_LIMIT 1000000000ull
#define CARD_ROOM (1ull << 24u) /* the host card's memory: room for the arena */
#define MESSAGES                                                                                 \
	"[{\"role\": \"system\", \"content\": \"be brief\"}, {\"role\": \"user\", \"content\": " \
	"\"hi\\n\"}]"
#define TOOLS "[{\"name\": \"t\"}]"
#define RENDERED \
	"<|system|>be brief<|user|>hi\n<|tools|>" TOOLS "<|assistant|><think>"
#define MARKERS 5u
#define TWO_CARDS 2u
#define SPAN_BEGIN 2u /* a session's one image span */
#define SPAN_TOKENS 3u

static int failures;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: %s\n", what);
		failures++;
	}
}

static void registration_cases(void)
{
	const struct model_entry *const twice[] = {
		&test_function_model_entry, &test_function_model_entry
	};
	expect(test_function_model_register() == STATUS_OK,
	       "the entry, format and pre-tokenizer register");
	expect(model_registry_check_list(twice, COUNT_OF(twice)) ==
		       STATUS_INVALID_ARGUMENT,
	       "the entry listed twice is refused");
	const struct model_entry *const entry = &test_function_model_entry;
	const struct model_descriptor *const numbers = entry->descriptor;
	expect(numbers->kept_granule == TEST_KEPT_GRANULE &&
		       numbers->kept_lag == TEST_KEPT_LAG &&
		       numbers->cone.layer_count == TEST_CONE_LAYER_COUNT &&
		       numbers->cone.rows == TEST_CONE_ROWS &&
		       numbers->exact.tail_from == TEST_EXACT_TAIL_FROM &&
		       numbers->draft.block == TEST_MODEL_DRAFT_BLOCK &&
		       numbers->image_token_id == MODEL_NO_TOKEN &&
		       strcmp(numbers->pack_model_name,
			      TEST_FUNCTION_MODEL_NAME) == 0,
	       "the descriptor holds the tests' numbers");
	/* the step numbers by value: step_model_numbers.h's record is each unit's own copy */
	const struct step_model_numbers *const step = model_step_numbers(entry);
	struct program_limits worded = { .context_token_limit = CONTEXT };
	worded.model_words[TEST_STEP_WORD_HC_ROWS] = 1u;
	worded.model_words[TEST_STEP_WORD_REFERENCE] = 1u;
	expect(entry->checkpoint_count == 1u &&
		       strcmp(entry->checkpoints[0].prompt_format,
			      TEST_SYNTHETIC_FORMAT_NAME) == 0 &&
		       step != NULL &&
		       step->kept_granule ==
			       test_step_model_numbers.kept_granule &&
		       step->image_token_id ==
			       test_step_model_numbers.image_token_id &&
		       step->limits_identity(&worded, 0) ==
			       test_step_limits_identity(&worded, 0),
	       "one checkpoint of the synthetic format, the tests' step numbers");
	bool one_split = true;
	for (uint32_t split = 0; split < GPU_SPLITS; split++)
		one_split =
			one_split &&
			entry->options->splits[split].admitted ==
				(split == GPU_SPLIT_PP5) &&
			!entry->options->splits[split].admitted_at_reference;
	expect(one_split && entry->options->option_count == 0,
	       "PP5 its one admitted split, no knob");
	expect(entry->exl3 != NULL &&
		       entry->exl3->layers == TEST_FUNCTION_MODEL_LAYERS &&
		       entry->exl3->experts_per_layer ==
			       TEST_FUNCTION_MODEL_EXPERTS &&
		       entry->exl3->hidden == TEST_FUNCTION_MODEL_HIDDEN &&
		       entry->exl3->intermediate ==
			       TEST_FUNCTION_MODEL_EXPERT_INNER &&
		       entry->tensor == NULL && entry->encoder != NULL,
	       "its EXL3 map model is its pack's experts; no tensor part, an encoder part");
	expect(test_pretokenizer.tables_kind == TEST_PRETOKENIZER_TABLES_KIND &&
		       test_pretokenizer.kind_classes == 0 &&
		       test_pretokenizer.tables_check(NULL, 0) == NULL,
	       "the pre-tokenizer's kind, no class of its own, every table passes");
}

static void format_cases(void)
{
	char prompt[PROMPT_BYTES];
	size_t prompt_bytes = 0;
	struct model_prompt_spans spans = { 0 };
	const struct model_prompt_options thinking = {
		.reasoning_effort = TEST_SYNTHETIC_DEFAULT_EFFORT,
		.is_thinking = true
	};
	const struct model_prompt_format *const format =
		&test_synthetic_prompt_format;
	const bool rendered =
		format->render_spans(MESSAGES, strlen(MESSAGES), TOOLS,
				     strlen(TOOLS), &thinking, prompt,
				     sizeof(prompt), &prompt_bytes,
				     &spans) == STATUS_OK;
	bool markers = rendered && spans.count == MARKERS &&
		       spans.image_count == 0;
	for (uint32_t index = 0; markers && index < spans.count; index++)
		markers = prompt[spans.spans[index].begin] == '<' &&
			  prompt[spans.spans[index].end - 1u] == '>';
	expect(rendered && prompt_bytes == strlen(RENDERED) &&
		       memcmp(prompt, RENDERED, prompt_bytes) == 0,
	       "the synthetic format renders the conversation's bytes");
	expect(markers, "each marker is one trusted span");
	free(spans.spans);
	expect(format->render_spans("{}", strlen("{}"), NULL, 0, &thinking,
				    prompt, sizeof(prompt), &prompt_bytes,
				    &spans) == STATUS_INVALID_ARGUMENT &&
		       format->render_spans(
			       "[{\"role\": \"x\", \"content\": \"a\"}]",
			       strlen("[{\"role\": \"x\", \"content\": \"a\"}]"),
			       NULL, 0, &thinking, prompt, sizeof(prompt),
			       &prompt_bytes,
			       &spans) == STATUS_INVALID_ARGUMENT &&
		       format->render_spans(MESSAGES, strlen(MESSAGES), NULL, 0,
					    &thinking, prompt,
					    SHORT_PROMPT_BYTES, &prompt_bytes,
					    &spans) == STATUS_INVALID_ARGUMENT,
	       "not an array, an unknown role and a prompt beyond the capacity are refused");
}

/* The program table on one host card, from the pack's layout */
/* Its encoder of no tower: enabled on an image plan alone (program_plan, the table's, not), its areas in the image
 * plan's arena; its kernels none, no image admitted or prepared, no processor; a session's record its spans */
static void encoder_cases(const struct model_plan *program_plan)
{
	const struct model_encoder_operations *const encoder =
		test_function_model_entry.encoder;
	const struct model_program_operations *const table =
		test_function_model_entry.program;
	const struct program_limits limits = { .context_token_limit = CONTEXT,
					       .row_capacity = ROWS,
					       .session_capacity = SESSIONS,
					       .state_width = STATE_WIDTH_16 };
	struct program_limits no_context = limits;
	no_context.context_token_limit = 0;
	struct model_plan *plan = NULL, *refused = NULL;
	uint64_t arena = 0;
	expect(encoder != NULL &&
		       test_function_model_image_plan_create(&limits, &plan) ==
			       STATUS_OK &&
		       table->arena_byte_count(plan, 0, &arena) == STATUS_OK,
	       "its image plan and its arena");
	expect(test_function_model_image_plan_create(&no_context, &refused) ==
			       STATUS_INVALID_ARGUMENT &&
		       refused == NULL &&
		       test_function_model_image_plan_create(NULL, &refused) ==
			       STATUS_INVALID_ARGUMENT,
	       "an image plan of limits plan_create refuses is refused");
	if (encoder == NULL || plan == NULL) {
		table->plan_destroy(plan);
		return;
	}
	const struct model_encoder_description images = encoder->describe(plan),
					       none = encoder->describe(
						       program_plan);
	expect(images.enabled && !none.enabled &&
		       images.context_token_limit == CONTEXT &&
		       images.session_capacity == SESSIONS &&
		       images.session_bytes ==
			       sizeof(struct model_image_session) &&
		       images.patches_offset >=
			       images.session_offset +
				       (uint64_t)SESSIONS *
					       images.session_bytes &&
		       images.patch_bytes_most ==
			       TEST_FUNCTION_MODEL_IMAGE_PATCH_BYTES &&
		       images.patches_offset + images.patch_bytes_most <= arena,
	       "its encoder is enabled on an image plan alone, its areas in the plan's arena");
	struct model_encoder *created = NULL;
	const struct image_plan image = { 0 };
	uint32_t launches = 1u;
	const struct model_image_session session = {
		.image_count = 1u,
		.spans = { { .token_begin = SPAN_BEGIN,
			     .token_count = SPAN_TOKENS } }
	};
	unsigned char record[MODEL_IMAGE_SESSION_MOST_BYTES] = { 0 };
	expect(encoder->create(NULL, NULL, ARITHMETIC_CLASS_SM_80, &created) ==
			       STATUS_OK &&
		       created != NULL && encoder->launches(created) != NULL &&
		       !encoder->image_admitted(&image) &&
		       encoder->image_prepare(created, plan, &image, 0, 0,
					      &launches) ==
			       STATUS_UNSUPPORTED &&
		       launches == 0 && encoder->processor == NULL,
	       "no tower: no kernel, no image admitted or prepared, no processor");
	encoder->session_write(&session, record);
	expect(memcmp(record, &session, sizeof(session)) == 0,
	       "a session's record is its spans");
	encoder->destroy(created);
	encoder->destroy(NULL);
	table->plan_destroy(plan);
}

static void program_cases(struct pack_record *pack)
{
	const struct model_program_operations *const table =
		test_function_model_entry.program;
	struct model_description_record description;
	uint32_t card_of_unit[TEST_FUNCTION_MODEL_UNIT_COUNT] = { 0 };
	const struct placement_record
		placement = { card_of_unit, TEST_FUNCTION_MODEL_UNIT_COUNT,
			      1u },
		two_cards = { card_of_unit, TEST_FUNCTION_MODEL_UNIT_COUNT,
			      TWO_CARDS };
	const struct program_limits limits = { .context_token_limit = CONTEXT,
					       .row_capacity = ROWS,
					       .session_capacity = SESSIONS,
					       .state_width = STATE_WIDTH_16 };
	uint64_t state = 0, arena = 0;
	struct load_layout *layout = NULL;
	struct model_plan *plan = NULL;
	expect(table->describe(pack, &description) == STATUS_OK &&
		       description.layer_count == TEST_FUNCTION_MODEL_LAYERS &&
		       description.vocabulary_size ==
			       TEST_FUNCTION_MODEL_VOCABULARY,
	       "describe gives its numbers");
	expect(table->state_byte_count(pack, &placement, &limits, 0, &state) ==
			       STATUS_OK &&
		       state != 0 &&
		       table->state_byte_count(pack, &two_cards, &limits, 0,
					       &state) ==
			       STATUS_INVALID_ARGUMENT,
	       "the state of a one-card placement; two cards refused");
	if (load_layout_create(pack, card_of_unit,
			       TEST_FUNCTION_MODEL_UNIT_COUNT, 1u,
			       &layout) != STATUS_OK ||
	    table->plan_create(pack, layout, &limits, &plan) != STATUS_OK ||
	    table->arena_byte_count(plan, 0, &arena) != STATUS_OK) {
		expect(false, "the plan of the layout and its arena");
		load_layout_destroy(layout);
		return;
	}
	expect(arena == layout->card_byte_count[0] + state &&
		       table->card_count(plan) == 1u &&
		       table->card_layers(plan, 0) != 0 &&
		       table->limits_of(plan)->row_capacity == ROWS,
	       "the arena is the weights and the state; one card, its layers and limits");
	encoder_cases(plan);
	struct device_card *card = NULL;
	struct execution_program *program = NULL, *wide = NULL;
	struct step_driver *driver = NULL;
	struct card_description_record descriptions[1] = { 0 };
	test_host_memory_backend_reset(1u, CARD_ROOM);
	test_host_memory_backend_set_arithmetic_class(0,
						      ARITHMETIC_CLASS_SM_80);
	const bool opened = test_host_memory_backend.card_open(
				    0, arena, &card) == STATUS_OK;
	expect(opened &&
		       table->arena_initialise(plan, &test_host_memory_backend,
					       &card, WAIT_LIMIT) == STATUS_OK,
	       "the arena initialises on a host card");
	expect(opened &&
		       table->program_prepare(plan, &test_host_memory_backend,
					      &card, descriptions, PROGRAM_THIN,
					      1u, &program) == STATUS_OK &&
		       program->card_count == 1u &&
		       program->segment_count == 1u &&
		       program->row_count == 1u &&
		       program->cards[0].launch_count == 1u &&
		       program->cards[0].arena_byte_count == arena,
	       "a THIN program of one launch on the plan's arena");
	const struct execution_program *const programs[] = { program };
	expect(program != NULL &&
		       step_driver_create(&test_host_memory_backend, &card,
					  programs, 1u, NULL,
					  &test_step_model_numbers, WAIT_LIMIT,
					  &driver) == STATUS_OK,
	       "a step driver takes the program");
	expect(opened &&
		       table->program_prepare(plan, &test_host_memory_backend,
					      &card, descriptions, PROGRAM_WIDE,
					      1u,
					      &wide) == STATUS_UNSUPPORTED &&
		       table->program_prepare(plan, &test_host_memory_backend,
					      &card, descriptions, PROGRAM_THIN,
					      ROWS + 1u, &wide) ==
			       STATUS_INVALID_ARGUMENT &&
		       wide == NULL,
	       "a WIDE program is unsupported, more rows than the plan's refused");
	step_driver_destroy(driver);
	table->program_destroy(program);
	if (opened)
		test_host_memory_backend.card_close(card, WAIT_LIMIT);
	table->plan_destroy(plan);
	load_layout_destroy(layout);
}

/* The pack of one routed matrix of another width: that matrix of it, its neighbour of the pack's; a matrix the pack
 * does not hold refused, for the pack and for a name */
static void mixed_cases(void)
{
	static const struct test_function_model_matrix
		other = { 0, 0, OTHER_KIND },
		neighbour = { 0, 1, OTHER_KIND },
		beyond = { TEST_FUNCTION_MODEL_LAYERS, 0, OTHER_KIND };
	char other_name[TEST_FUNCTION_MODEL_MATRIX_NAME_BYTES] = { 0 },
	     neighbour_name[TEST_FUNCTION_MODEL_MATRIX_NAME_BYTES] = { 0 };
	struct pack_record *mixed = NULL, *none = NULL;
	expect(test_function_model_mixed_pack_open(
		       EXL3_WIDTH, other, OTHER_WIDTH, &mixed) == STATUS_OK &&
		       test_function_model_matrix_name(other, other_name,
						       sizeof(other_name)) &&
		       test_function_model_matrix_name(neighbour,
						       neighbour_name,
						       sizeof(neighbour_name)),
	       "its mixed pack opens");
	const uint32_t other_index = pack_find_tensor(
		mixed, other_name, (uint32_t)strlen(other_name));
	const uint32_t neighbour_index = pack_find_tensor(
		mixed, neighbour_name, (uint32_t)strlen(neighbour_name));
	expect(other_index != PACK_NOT_FOUND &&
		       neighbour_index != PACK_NOT_FOUND &&
		       pack_tensors_of(mixed)[other_index].bits_per_weight ==
			       OTHER_WIDTH &&
		       pack_tensors_of(mixed)[neighbour_index].bits_per_weight ==
			       EXL3_WIDTH,
	       "its mixed pack holds the one matrix of the other width");
	expect(test_function_model_mixed_pack_open(EXL3_WIDTH, beyond,
						   OTHER_WIDTH, &none) ==
			       STATUS_INVALID_ARGUMENT &&
		       none == NULL &&
		       !test_function_model_matrix_name(beyond, other_name,
							sizeof(other_name)) &&
		       !test_function_model_matrix_name(other, other_name,
							SHORT_NAME_BYTES),
	       "a matrix the pack does not hold is refused");
	pack_close(mixed);
}

int main(void)
{
	registration_cases();
	format_cases();
	struct pack_record *pack = NULL, *exl3 = NULL, *other = NULL;
	struct model_description_record description;
	expect(test_function_model_pack_open(0, false, &pack) == STATUS_OK &&
		       strcmp(pack_header_of(pack)->model_name,
			      TEST_FUNCTION_MODEL_NAME) == 0 &&
		       pack_header_of(pack)->unit_count ==
			       TEST_FUNCTION_MODEL_UNIT_COUNT,
	       "its pack opens, naming it");
	expect(test_function_model_pack_open(EXL3_WIDTH, false, &exl3) ==
		       STATUS_OK,
	       "its pack opens with EXL3 experts");
	mixed_cases();
	expect(test_function_model_pack_open(0, true, &other) == STATUS_OK &&
		       test_function_model_entry.program->describe(
			       other, &description) == STATUS_UNSUPPORTED,
	       "a pack of another model is not its own");
	pack_close(exl3);
	pack_close(other);
	if (pack != NULL)
		program_cases(pack);
	pack_close(pack);
	if (failures != 0) {
		(void)printf("test_function_model_test FAILED: %d failures\n",
			     failures);
		return EXIT_FAILURE;
	}
	(void)printf("test_function_model_test passed\n");
	return EXIT_SUCCESS;
}
