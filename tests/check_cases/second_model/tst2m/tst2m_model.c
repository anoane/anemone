/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * tst2m_model.c: the stub second model. Contract: tst2m_model.h.
 */
#include "tst2m_model.h"

#include <stdint.h>
#include <stdio.h>

#include "engine/program/program_records.h"
#include "models/model_options.h"
#include "models/model_program.h"

#define FOLDER "tst2m"
#define CONTEXT_GRANULE 16u
#define CONTEXT_MOST 4096u
#define VOCABULARY 256u
#define STOP_TOKEN \
	2u /* its one stop token, the end token of its packs' description */
#define FORMAT_NAME "tst2m_format"
#define REASONING_END "</think>"
#define EFFORT_LOWEST 1u
#define EFFORT_HIGHEST 2u
#define TABLES_KIND 1u /* the tables header's kind its pre-tokenizer reads */
#define DEPTH_LEAST 1u
#define DEPTH_MOST 4u
#define DEPTH_DEFAULT 2u
#define WIRE_MOST 1u
#define ONE_NUMBER 1u
#define PLAIN_DECODE_ROUNDS 1u /* ordinary decode rounds an interval */

static const struct model_descriptor descriptor = {
	.folder_name = FOLDER,
	.pack_model_name = "Tst2m-Stub",
	.config_model_type = "tst2m_stub",
	.context_granule = CONTEXT_GRANULE,
	.context_most = CONTEXT_MOST,
	.kept_granule = CONTEXT_GRANULE,
	.kept_lag = UINT32_MAX,
	.image_token_id = MODEL_NO_TOKEN,
};

static const struct model_checkpoint checkpoints[] = {
	{ .release = "stub",
	  .display_name = "Tst2m stub",
	  .prompt_format = FORMAT_NAME }
};

/* ---- the program table: a description, and no plan ---- */

MUST_CHECK static result_status
describe(const struct pack_record *pack,
	 struct model_description_record *description_out)
{
	if (pack == NULL || description_out == NULL)
		return STATUS_INVALID_ARGUMENT;
	*description_out = (struct model_description_record){
		.vocabulary_size = VOCABULARY,
		.context_token_limit = CONTEXT_MOST,
		.end_token_id = STOP_TOKEN
	};
	return STATUS_OK;
}

static result_status no_plan(void)
{
	(void)fprintf(stderr,
		      FOLDER ": a stub second model, which plans no program\n");
	return STATUS_UNSUPPORTED;
}

MUST_CHECK static result_status
state_byte_count(const struct pack_record *pack,
		 const struct placement_record *placement,
		 const struct program_limits *limits, uint32_t card_index,
		 uint64_t *byte_count_out)
{
	(void)pack;
	(void)placement;
	(void)limits;
	(void)card_index;
	(void)byte_count_out;
	return no_plan();
}

MUST_CHECK static result_status plan_create(const struct pack_record *pack,
					    const struct load_layout *layout,
					    const struct program_limits *limits,
					    struct model_plan **plan_out)
{
	(void)pack;
	(void)layout;
	(void)limits;
	(void)plan_out;
	return no_plan();
}

static void plan_destroy(struct model_plan *plan)
{
	(void)plan;
}

MUST_CHECK static result_status arena_byte_count(const struct model_plan *plan,
						 uint32_t card_index,
						 uint64_t *byte_count_out)
{
	(void)plan;
	(void)card_index;
	(void)byte_count_out;
	return no_plan();
}

MUST_CHECK static result_status arena_initialise(
	struct model_plan *plan, const struct backend_operations *backend,
	struct device_card *const *cards, uint64_t wait_limit_nanoseconds)
{
	(void)plan;
	(void)backend;
	(void)cards;
	(void)wait_limit_nanoseconds;
	return no_plan();
}

MUST_CHECK static result_status
program_prepare(const struct model_plan *plan,
		const struct backend_operations *backend,
		struct device_card *const *cards,
		const struct card_description_record *descriptions,
		enum program_kind kind, uint32_t row_count,
		struct execution_program **program_out)
{
	(void)plan;
	(void)backend;
	(void)cards;
	(void)descriptions;
	(void)kind;
	(void)row_count;
	(void)program_out;
	return no_plan();
}

static void program_destroy(struct execution_program *program)
{
	(void)program;
}

static uint32_t no_card(const struct model_plan *plan)
{
	(void)plan;
	return 0;
}

static uint64_t no_layers(const struct model_plan *plan, uint32_t card)
{
	(void)plan;
	(void)card;
	return 0;
}

static const struct program_limits *no_limits(const struct model_plan *plan)
{
	(void)plan;
	return NULL;
}

static const struct model_program_operations program_operations = {
	.describe = describe,
	.state_byte_count = state_byte_count,
	.plan_create = plan_create,
	.plan_destroy = plan_destroy,
	.arena_byte_count = arena_byte_count,
	.arena_initialise = arena_initialise,
	.program_prepare = program_prepare,
	.program_destroy = program_destroy,
	.card_count = no_card,
	.result_card = no_card,
	.card_layers = no_layers,
	.limits_of = no_limits,
};

static const struct step_model_numbers step_numbers = {
	.kept_granule = CONTEXT_GRANULE,
	.image_token_id = MODEL_NO_TOKEN
};

/* ---- the options: two knobs, one of them a name the build's first model's table holds too, and PP5 ---- */

static uint32_t depth = DEPTH_DEFAULT, code_wire;

static const struct number_option number_options[] = {
	{ "--tst2m_depth=", &depth, DEPTH_LEAST, DEPTH_MOST, ONE_NUMBER,
	  TAKEN_BY_ALL },
	{ "--tp_code_wire=", &code_wire, 0, WIRE_MOST, ONE_NUMBER,
	  TAKEN_BY_ALL },
};

static const struct knob_help knob_help[] = {
	{ "--tst2m_depth", "  values: 1..4\n"
			   "  default: 2\n"
			   "  meaning: The stub second model's own knob.\n"
			   "  commands: load, generate, serve\n" },
	{ "--tp_code_wire",
	  "  values: 0..1\n"
	  "  default: 0\n"
	  "  meaning: The stub's knob of a name the build's first model's table holds too.\n"
	  "  commands: load, generate, serve\n" },
};

static bool never(const struct engine_option_values *values)
{
	(void)values;
	return false;
}

static const char *no_knob(const struct engine_option_values *values)
{
	(void)values;
	return NULL;
}

static bool startup_status(const struct engine_option_values *values, FILE *out,
			   FILE *errors)
{
	(void)values;
	(void)out;
	(void)errors;
	return true;
}

/* no tail program and no bounded BATCH scheduling: each value the run left unset takes the engine's plain one */
static void scheduling_defaults(const struct engine_option_values *values,
				struct engine_scheduling *scheduling)
{
	(void)values;
	scheduling->tail_applies = false;
	scheduling->bounded_batch = false;
	if (scheduling->prefill_tail_rows == MODEL_DEFAULT_AUTO)
		scheduling->prefill_tail_rows = 0;
	if (scheduling->prefill_decode_rows == MODEL_DEFAULT_AUTO)
		scheduling->prefill_decode_rows = 0;
	if (scheduling->prefill_decode_rounds == MODEL_DEFAULT_AUTO)
		scheduling->prefill_decode_rounds = PLAIN_DECODE_ROUNDS;
	if (scheduling->prefill_decode_waiters == MODEL_DEFAULT_AUTO)
		scheduling->prefill_decode_waiters = 0;
	if (scheduling->prefill_decode_share == MODEL_DEFAULT_AUTO)
		scheduling->prefill_decode_share = 0;
}

/* each knob not given takes its default, in its table's order */
static void knob_defaults(const struct engine_option_values *values,
			  const uint32_t *given_counts)
{
	(void)values;
	if (given_counts[0] == 0)
		depth = DEPTH_DEFAULT;
	if (given_counts[1] == 0)
		code_wire = 0;
}

static void batch_cost_defaults(const struct engine_option_values *values,
				uint32_t batch_step_us[PROGRAM_BATCH_COSTS])
{
	(void)values;
	(void)batch_step_us;
}

static void unmeasured_split_defaults(const uint32_t *given_counts)
{
	knob_defaults(NULL, given_counts);
}

static const char *no_tail(void)
{
	return "";
}

static void limits_words(struct program_limits *limits)
{
	(void)limits;
}

static uint32_t expert_rotation(void)
{
	return 0;
}

static const struct model_split_support splits[GPU_SPLITS] = {
	[GPU_SPLIT_PP5] = { .admitted = true,
			    .admits_exact = true,
			    .cmp_order_default = CMP_ORDER_REFERENCE },
};

static const char *const usage_pieces[MODEL_USAGE_PLACES] = { NULL };

static const struct model_axis_profiles axis_profiles = {
	.default_split = "pp5",
	.split_names = "pp5"
};

static const struct model_prefill_schedule prefill_schedule = { 0 };

static const struct model_options_operations options_operations = {
	.options = number_options,
	.option_count = sizeof(number_options) / sizeof(number_options[0]),
	.splits = splits,
	.tensor_core_moe_selected = never,
	.cold_prefix_qualified = never,
	.thin_prefix_qualified = never,
	.batch_selected = never,
	.tensor_images_selected = never,
	.one_session_knob = no_knob,
	.startup_status = startup_status,
	.tail_program_applies = never,
	.bounded_batch_recipe = never,
	.wide_experts_recipe = never,
	.measured_batch_recipe = never,
	.scheduling_defaults = scheduling_defaults,
	.knob_defaults = knob_defaults,
	.batch_cost_defaults = batch_cost_defaults,
	.usage_pieces = usage_pieces,
	.knob_help_preface = "",
	.knob_help = knob_help,
	.knob_help_count = sizeof(knob_help) / sizeof(knob_help[0]),
	.axis_profiles = &axis_profiles,
	.device_draft_place_step = "",
	.device_draft_plan_step = "",
	.prefill_schedule = &prefill_schedule,
	.unmeasured_split_defaults = unmeasured_split_defaults,
	.one_session_unreserved = no_tail,
	.limits_words = limits_words,
	.expert_rotation = expert_rotation,
};

/* ---- the entry ---- */

const struct model_entry tst2m_model_entry = {
	.descriptor = &descriptor,
	.checkpoints = checkpoints,
	.checkpoint_count = sizeof(checkpoints) / sizeof(checkpoints[0]),
	.program = &program_operations,
	.options = &options_operations,
	.step_numbers = &step_numbers,
};

/* ---- the prompt format: no template (a request it would render is refused), and the end of reasoning ---- */

MUST_CHECK static result_status
render_spans(const char *messages_json, size_t messages_byte_count,
	     const char *tools_json, size_t tools_byte_count,
	     const struct model_prompt_options *options, char *prompt_out,
	     size_t prompt_capacity, size_t *prompt_byte_count_out,
	     struct model_prompt_spans *spans_out)
{
	(void)messages_json;
	(void)messages_byte_count;
	(void)tools_json;
	(void)tools_byte_count;
	(void)options;
	(void)prompt_out;
	(void)prompt_capacity;
	(void)prompt_byte_count_out;
	(void)spans_out;
	return STATUS_UNSUPPORTED;
}

const struct model_prompt_format tst2m_prompt_format = {
	.name = FORMAT_NAME,
	.effort_lowest = EFFORT_LOWEST,
	.effort_highest = EFFORT_HIGHEST,
	.effort_default = EFFORT_HIGHEST,
	.reasoning_end = REASONING_END,
	.reasoning_end_bytes = sizeof(REASONING_END) - 1u,
	.render_spans = render_spans,
};

/* ---- the pre-tokenizer of tables kind 1: a segment is one piece ---- */

static const char *tables_check(const uint8_t *class_blocks, size_t class_count)
{
	(void)class_blocks;
	(void)class_count;
	return NULL;
}

MUST_CHECK static result_status
segment_encode(struct tokenizer_encoder *encoder,
	       const struct tokenizer_segment *segment)
{
	return tokenizer_piece_encode(encoder, segment->position, segment->end);
}

const struct pretokenizer tst2m_pretokenizer_kind_1 = {
	.tables_kind = TABLES_KIND,
	.tables_check = tables_check,
	.segment_encode = segment_encode,
};
