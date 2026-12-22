/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* test_function_model.c: the tests' function model. Contract: test_function_model.h. */
#include "test_function_model.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/backend/fill_records.h"
#include "engine/formats/digest/pack_digest.h"
#include "engine/formats/weights/weight_format_seam.h"
#include "engine/library/block_scaled_linear/linear_records.h"
#include "engine/library/prepare_checks.h"
#include "engine/program/step_records.h"
#include "engine/storage/load/loader.h"
#include "models/model_encoder.h"
#include "models/model_options.h"
#include "models/model_program.h"
#include "models/model_registry.h"
#include "engine_model_numbers.h"
#include "memory_storage.h"
#include "step_model_numbers.h"
#include "test_geometry.h"
#include "test_pretokenizer.h"
#include "test_prompt_format.h"

#define BLOCK PACK_BLOCK_BYTES
#define NAME_CAPACITY \
	TEST_FUNCTION_MODEL_MATRIX_NAME_BYTES /* every tensor name of its pack */
#define MATRIX_DIMENSIONS 2u
#define TENSORS_PER_LAYER \
	(1u + TEST_FUNCTION_MODEL_EXPERTS * EXL3_DESCRIPTOR_MATRIX_KINDS)
#define GLOBAL_TENSORS 2u /* the embedding, the head */
#define TENSOR_COUNT \
	(TEST_FUNCTION_MODEL_LAYERS * TENSORS_PER_LAYER + GLOBAL_TENSORS)
#define HEAD_UNIT (TEST_FUNCTION_MODEL_UNIT_COUNT - 1u)
#define BFLOAT16_BYTES 2u
#define ONLY_CARD 0u
#define CARD_COUNT 1u
#define LAYER_BIT 1ull
#define HEAD_NAME "head.weight"
#define REGISTERED_MOST \
	16u /* the build's models, formats or pre-tokenizers, and the test's */
#define IMAGE_SESSION_BYTES \
	((uint32_t)sizeof(  \
		struct model_image_session)) /* a session's image record: its spans */
#define ENCODER_LAUNCHES 1u
#define ENCODER_QUANTUM 1u

_Static_assert(sizeof(struct model_image_session) <=
		       MODEL_IMAGE_SESSION_MOST_BYTES,
	       "a session's image record fits the engine's buffer");

static const struct model_descriptor descriptor = {
	.folder_name = TEST_FUNCTION_MODEL_FOLDER,
	.pack_model_name = TEST_FUNCTION_MODEL_NAME,
	.config_model_type = TEST_FUNCTION_MODEL_FOLDER,
	.context_granule = TEST_FUNCTION_MODEL_CONTEXT_GRANULE,
	.context_most = TEST_FUNCTION_MODEL_CONTEXT_MOST,
	.candidate_context = 0,
	.kept_granule = TEST_KEPT_GRANULE,
	.kept_lag = TEST_KEPT_LAG,
	.image_token_id = MODEL_NO_TOKEN,
	.cone = { .layer_count = TEST_CONE_LAYER_COUNT,
		  .first_layer = 0,
		  .window_behind = TEST_CONE_WINDOW_BEHIND,
		  .rows = TEST_CONE_ROWS },
	.draft = { .least_positions = TEST_MODEL_DRAFT_BLOCK,
		   .most_positions = TEST_MODEL_DRAFT_BLOCK,
		   .block = TEST_MODEL_DRAFT_BLOCK },
	.exact = { .tail_from = TEST_EXACT_TAIL_FROM,
		   .tail_rows = TEST_EXACT_TAIL_ROWS,
		   .tail_long_rows = TEST_EXACT_TAIL_LONG_ROWS,
		   .tail_most_rows = TEST_EXACT_TAIL_MOST_ROWS },
};

static const struct model_checkpoint checkpoints[] = {
	{ .release = TEST_FUNCTION_MODEL_RELEASE,
	  .display_name = TEST_FUNCTION_MODEL_NAME,
	  .prompt_format = TEST_SYNTHETIC_FORMAT_NAME }
};

/* a routed matrix's name in the test model's packs (its descriptor part's expert_tensor_name) */
static int expert_matrix_name(char *name, size_t bytes, uint32_t layer,
			      uint32_t expert, const char *kind)
{
	return snprintf(name, bytes,
			"layers.%" PRIu32 ".ffn.experts.%" PRIu32 ".%s.weight",
			layer, expert, kind);
}
static const struct exl3_descriptor_model exl3_model = {
	.model_type = TEST_FUNCTION_MODEL_FOLDER,
	.layers = TEST_FUNCTION_MODEL_LAYERS,
	.experts_per_layer = TEST_FUNCTION_MODEL_EXPERTS,
	.hidden = TEST_FUNCTION_MODEL_HIDDEN,
	.intermediate = TEST_FUNCTION_MODEL_EXPERT_INNER,
	.matrices = { { "w1", TEST_FUNCTION_MODEL_EXPERT_INNER,
			TEST_FUNCTION_MODEL_HIDDEN },
		      { "w2", TEST_FUNCTION_MODEL_HIDDEN,
			TEST_FUNCTION_MODEL_EXPERT_INNER },
		      { "w3", TEST_FUNCTION_MODEL_EXPERT_INNER,
			TEST_FUNCTION_MODEL_HIDDEN } },
	.expert_tensor_name = expert_matrix_name
};

/* ---- the pack ---- */

struct built_tensor {
	char name[NAME_CAPACITY];
	uint32_t unit, element_type, dimensions[MATRIX_DIMENSIONS],
		weight_format, bits_per_weight;
	uint64_t byte_count, byte_offset_in_extent;
};

static unsigned char
	*tables_bytes; /* block 0 and the tables, while they are held */
static uint64_t tables_byte_count, whole_pack_byte_count;

static uint64_t round_up(uint64_t value, uint64_t unit)
{
	return (value + unit - 1u) / unit * unit;
}

static int name_order(const void *first, const void *second)
{
	return strcmp(((const struct built_tensor *)first)->name,
		      ((const struct built_tensor *)second)->name);
}

/* The routed matrices' format: mul1 EXL3, or A4NX for the A4NX pack (test_function_model_a4nx_pack_open) */
static enum weight_format_code routed_format = WEIGHT_FORMAT_EXL3;
/* The layer whose routed matrices stay bfloat16 (the hybrid pack's, test_function_model_hybrid_pack_open); none at
 * TEST_FUNCTION_MODEL_LAYERS */
static uint32_t original_layer = TEST_FUNCTION_MODEL_LAYERS;

/* A tensor of outputs by inputs (0 inputs: a vector), bfloat16 or of an EXL3 width; false when its format has no size
 * for the shape */
static bool tensor_put(struct built_tensor *tensor, const char *name,
		       uint32_t unit, uint32_t outputs, uint32_t inputs,
		       uint32_t exl3_width)
{
	*tensor = (struct built_tensor){
		.unit = unit,
		.element_type = exl3_width != 0 ? PACK_ELEMENT_UINT8 :
						  PACK_ELEMENT_BFLOAT16,
		.dimensions = { outputs, inputs },
		.weight_format = exl3_width != 0 ? routed_format :
						   WEIGHT_FORMAT_NONE,
		.bits_per_weight = exl3_width,
		.byte_count = (uint64_t)BFLOAT16_BYTES * outputs *
			      (inputs == 0 ? 1u : inputs)
	};
	(void)snprintf(tensor->name, sizeof(tensor->name), "%s", name);
	if (exl3_width == 0)
		return true;
	const struct matrix_shape_record shape = { outputs, inputs, exl3_width,
						   0 };
	const struct weight_format_operations *const format =
		weight_format_operations_of(routed_format);
	return format != NULL &&
	       format->stored_byte_count(&shape, &tensor->byte_count) ==
		       STATUS_OK;
}

static bool is_matrix(const struct test_function_model_matrix *matrix)
{
	return matrix->layer < TEST_FUNCTION_MODEL_LAYERS &&
	       matrix->expert < TEST_FUNCTION_MODEL_EXPERTS &&
	       matrix->kind < EXL3_DESCRIPTOR_MATRIX_KINDS;
}

bool test_function_model_matrix_name(struct test_function_model_matrix matrix,
				     char *name, size_t capacity)
{
	if (name == NULL || !is_matrix(&matrix))
		return false;
	const int written =
		expert_matrix_name(name, capacity, matrix.layer, matrix.expert,
				   exl3_model.matrices[matrix.kind].kind);
	return written > 0 && (size_t)written < capacity;
}

/* Every tensor, sorted by name, the routed matrix other (NULL: none) of other_bits; false when a width has no size */
static bool tensors_list(uint32_t expert_bits,
			 const struct test_function_model_matrix *other,
			 uint32_t other_bits, struct built_tensor *tensors)
{
	char name[NAME_CAPACITY];
	uint32_t count = 0;
	bool sized = tensor_put(&tensors[count++], "embed.weight", 0,
				TEST_FUNCTION_MODEL_VOCABULARY,
				TEST_FUNCTION_MODEL_HIDDEN, 0);
	sized = sized && tensor_put(&tensors[count++], HEAD_NAME, HEAD_UNIT,
				    TEST_FUNCTION_MODEL_VOCABULARY,
				    TEST_FUNCTION_MODEL_HIDDEN, 0);
	for (uint32_t layer = 0; layer < TEST_FUNCTION_MODEL_LAYERS; layer++) {
		const uint32_t stage =
			1u + layer * TEST_FUNCTION_MODEL_UNITS_PER_LAYER;
		(void)snprintf(name, sizeof(name),
			       "layers.%" PRIu32 ".attn_norm.weight", layer);
		sized = sized && tensor_put(&tensors[count++], name, stage,
					    TEST_FUNCTION_MODEL_HIDDEN, 0, 0);
		for (uint32_t expert = 0; expert < TEST_FUNCTION_MODEL_EXPERTS;
		     expert++)
			for (uint32_t kind = 0;
			     kind < EXL3_DESCRIPTOR_MATRIX_KINDS; kind++) {
				const struct exl3_descriptor_matrix *const
					matrix = &exl3_model.matrices[kind];
				const struct test_function_model_matrix
					routed = { layer, expert, kind };
				const bool is_other = other != NULL &&
						      other->layer == layer &&
						      other->expert == expert &&
						      other->kind == kind;
				sized = sized &&
					test_function_model_matrix_name(
						routed, name, sizeof(name)) &&
					tensor_put(&tensors[count++], name,
						   stage + 1u + expert,
						   matrix->outputs,
						   matrix->inputs,
						   layer == original_layer ?
							   0u :
						   is_other ? other_bits :
							      expert_bits);
			}
	}
	qsort(tensors, count, sizeof(*tensors), name_order);
	return sized && count == TENSOR_COUNT;
}

/* Block 0 and the tables of the tensors, into tables_bytes: false for no memory or no digest */
static bool tables_write(struct built_tensor *tensors, bool names_another_model)
{
	uint64_t extent_bytes[TEST_FUNCTION_MODEL_UNIT_COUNT] = { 0 },
		 name_bytes = 0;
	for (uint32_t index = 0; index < TENSOR_COUNT; index++) {
		tensors[index].byte_offset_in_extent =
			round_up(extent_bytes[tensors[index].unit],
				 WEIGHT_FORMAT_MATRIX_ALIGNMENT_BYTES);
		extent_bytes[tensors[index].unit] =
			tensors[index].byte_offset_in_extent +
			tensors[index].byte_count;
		name_bytes += strlen(tensors[index].name);
	}
	const uint64_t records =
		TEST_FUNCTION_MODEL_UNIT_COUNT *
			(uint64_t)(PACK_EXTENT_RECORD_BYTES +
				   PACK_UNIT_RECORD_BYTES) +
		TENSOR_COUNT * (uint64_t)PACK_TENSOR_RECORD_BYTES;
	tables_byte_count = BLOCK + round_up(records + name_bytes, BLOCK);
	tables_bytes = aligned_alloc(BLOCK, (size_t)tables_byte_count);
	if (tables_bytes == NULL)
		return false;
	memset(tables_bytes, 0, (size_t)tables_byte_count);
	unsigned char *cursor = tables_bytes + BLOCK;
	uint64_t file_offset = tables_byte_count;
	for (uint32_t unit = 0; unit < TEST_FUNCTION_MODEL_UNIT_COUNT; unit++) {
		const struct pack_extent extent = {
			file_offset, round_up(extent_bytes[unit] + 1u, BLOCK),
			0, unit, 0
		};
		memcpy(cursor, &extent, sizeof(extent));
		cursor += sizeof(extent);
		file_offset += extent.byte_count;
	}
	for (uint32_t unit = 0; unit < TEST_FUNCTION_MODEL_UNIT_COUNT; unit++) {
		const bool outside = unit == 0 || unit == HEAD_UNIT;
		const uint32_t in_layer =
			outside ? 0 :
				  (unit - 1u) %
					  TEST_FUNCTION_MODEL_UNITS_PER_LAYER;
		const struct pack_unit_record record = {
			outside || in_layer == 0 ? PLACEMENT_UNIT_STAGE :
						   PLACEMENT_UNIT_ON_DEMAND,
			outside ? PACK_NO_LAYER :
				  (unit - 1u) /
					  TEST_FUNCTION_MODEL_UNITS_PER_LAYER
		};
		memcpy(cursor, &record, sizeof(record));
		cursor += sizeof(record);
	}
	unsigned char *const names =
		cursor + TENSOR_COUNT * (uint64_t)PACK_TENSOR_RECORD_BYTES;
	for (uint32_t index = 0, name_offset = 0; index < TENSOR_COUNT;
	     index++) {
		const struct built_tensor *const tensor = &tensors[index];
		const uint32_t length = (uint32_t)strlen(tensor->name);
		const struct pack_tensor record = {
			tensor->byte_offset_in_extent,
			tensor->byte_count,
			tensor->unit,
			name_offset,
			length,
			tensor->element_type,
			tensor->dimensions[1] == 0 ? 1u : MATRIX_DIMENSIONS,
			{ tensor->dimensions[0], tensor->dimensions[1], 0, 0 },
			tensor->weight_format,
			tensor->bits_per_weight,
			{ 0 }
		};
		memcpy(cursor, &record, sizeof(record));
		cursor += sizeof(record);
		memcpy(names + name_offset, tensor->name, length);
		name_offset += length;
	}
	struct pack_header header = {
		.format_version = PACK_FORMAT_VERSION,
		.block_byte_count = BLOCK,
		.file_byte_count = file_offset,
		.tables_byte_count = tables_byte_count - BLOCK,
		.extent_count = TEST_FUNCTION_MODEL_UNIT_COUNT,
		.unit_count = TEST_FUNCTION_MODEL_UNIT_COUNT,
		.tensor_count = TENSOR_COUNT,
		.name_byte_count = (uint32_t)name_bytes
	};
	memcpy(header.magic, PACK_MAGIC, sizeof(header.magic));
	(void)snprintf(header.model_name, sizeof(header.model_name), "%s",
		       names_another_model ? TEST_FUNCTION_MODEL_OTHER_NAME :
					     TEST_FUNCTION_MODEL_NAME);
	const bool digested =
		pack_digest_of_host_bytes(tables_bytes + BLOCK,
					  header.tables_byte_count,
					  &header.tables_digest) == STATUS_OK;
	memcpy(tables_bytes, &header, sizeof(header));
	const bool sealed = pack_digest_of_host_bytes(tables_bytes, BLOCK,
						      &header.header_digest) ==
			    STATUS_OK;
	memcpy(tables_bytes, &header, sizeof(header));
	whole_pack_byte_count = file_offset;
	return digested && sealed;
}

MUST_CHECK static result_status
source_describe(const struct storage_reader *reader,
		struct storage_description *description_out)
{
	(void)reader;
	*description_out =
		(struct storage_description){ .byte_count =
						      whole_pack_byte_count,
					      .copy_count = 1,
					      .block_alignment_bytes = BLOCK };
	return STATUS_OK;
}

MUST_CHECK static result_status
source_read(const struct storage_reader *reader, uint32_t copy_index,
	    uint64_t byte_offset, void *destination, uint64_t byte_count)
{
	(void)reader;
	if (copy_index != 0 || byte_offset > tables_byte_count ||
	    byte_count > tables_byte_count - byte_offset)
		return STATUS_INVALID_ARGUMENT;
	memcpy(destination, tables_bytes + byte_offset, (size_t)byte_count);
	return STATUS_OK;
}

static const struct storage_operations_record source_storage = {
	.name = "test function model tables",
	.reader_describe = source_describe,
	.reader_read = source_read
};

/* The pack of expert_bits, its routed matrix other (NULL: none) of other_bits */
MUST_CHECK static result_status
widths_pack_open(uint32_t expert_bits, bool names_another_model,
		 const struct test_function_model_matrix *other,
		 uint32_t other_bits, struct pack_record **pack_out)
{
	static const char *const one_path[] = { "model" };
	static struct built_tensor tensors[TENSOR_COUNT];
	struct storage_reader *reader = NULL;
	if (pack_out == NULL)
		return STATUS_INVALID_ARGUMENT;
	result_status status =
		!tensors_list(expert_bits, other, other_bits, tensors) ?
			STATUS_INVALID_ARGUMENT :
		!tables_write(tensors, names_another_model) ?
			STATUS_OUT_OF_MEMORY :
			STATUS_OK;
	test_memory_storage_reset();
	status = status == STATUS_OK ?
			 test_memory_storage_hold_tables_of(
				 &source_storage, (const void *)one_path) :
			 status;
	status = status == STATUS_OK ?
			 test_memory_storage.reader_open(one_path, 1, &reader) :
			 status;
	status = status == STATUS_OK ? pack_open_entry(&test_memory_storage,
						       reader, pack_out) :
				       status;
	test_memory_storage.reader_close(reader);
	free(tables_bytes);
	tables_bytes = NULL;
	return status;
}

result_status test_function_model_pack_open(uint32_t expert_bits,
					    bool names_another_model,
					    struct pack_record **pack_out)
{
	return widths_pack_open(expert_bits, names_another_model, NULL, 0,
				pack_out);
}

result_status test_function_model_mixed_pack_open(
	uint32_t expert_bits, struct test_function_model_matrix other,
	uint32_t other_bits, struct pack_record **pack_out)
{
	return !is_matrix(&other) ? STATUS_INVALID_ARGUMENT :
				    widths_pack_open(expert_bits, false, &other,
						     other_bits, pack_out);
}

result_status test_function_model_a4nx_pack_open(uint32_t expert_bits,
						 struct pack_record **pack_out)
{
	routed_format = WEIGHT_FORMAT_EXL3_A4NX;
	const result_status status =
		widths_pack_open(expert_bits, false, NULL, 0, pack_out);
	routed_format = WEIGHT_FORMAT_EXL3;
	return status;
}

result_status
test_function_model_hybrid_pack_open(uint32_t expert_bits, uint32_t layer,
				     struct pack_record **pack_out)
{
	if (layer >= TEST_FUNCTION_MODEL_LAYERS)
		return STATUS_INVALID_ARGUMENT;
	original_layer = layer;
	const result_status status =
		test_function_model_a4nx_pack_open(expert_bits, pack_out);
	original_layer = TEST_FUNCTION_MODEL_LAYERS;
	return status;
}

/* ---- the program table ---- */

/* The plan of one card: its state's areas behind the weights. Generic code holds it as struct model_plan. */
struct test_function_plan {
	struct program_limits limits;
	uint64_t step_offset, session_offset, result_offset, logits_offset,
		state_offset, arena_byte_count;
	/* an image plan's (test_function_model_image_plan_create): its encoder enabled, the sessions' image records and
	 * the patches behind the state */
	bool images;
	uint64_t image_session_offset, patches_offset;
};

static bool is_ours(const struct pack_record *pack)
{
	return strcmp(pack_header_of(pack)->model_name,
		      TEST_FUNCTION_MODEL_NAME) == 0;
}

static bool limits_valid(const struct program_limits *limits)
{
	return limits->context_token_limit >= descriptor.context_granule &&
	       limits->context_token_limit <= descriptor.context_most &&
	       limits->context_token_limit % descriptor.context_granule == 0 &&
	       limits->row_capacity != 0 &&
	       limits->row_capacity <= LINEAR_MAXIMUM_ROWS &&
	       limits->session_capacity != 0;
}

/* The areas behind weight_bytes of weights: the plan's offsets and its arena; with images the image records and the
 * patches behind the state */
static struct test_function_plan plan_of(const struct program_limits *limits,
					 uint64_t weight_bytes, bool images)
{
	struct test_function_plan plan = { .limits = *limits };
	const uint64_t rows = limits->row_capacity,
		       sessions = limits->session_capacity;
	plan.step_offset =
		round_up(weight_bytes, TEST_FUNCTION_MODEL_AREA_ALIGNMENT);
	plan.session_offset =
		round_up(plan.step_offset + STEP_BLOCK_BYTES_VALUE +
				 rows * STEP_ROW_BYTES_VALUE,
			 TEST_FUNCTION_MODEL_AREA_ALIGNMENT);
	plan.result_offset =
		round_up(plan.session_offset + sessions * STEP_SESSION_BYTES,
			 TEST_FUNCTION_MODEL_AREA_ALIGNMENT);
	plan.logits_offset = round_up(plan.result_offset + STEP_RESULT_BYTES +
					      rows * STEP_ROW_RESULT_BYTES,
				      TEST_FUNCTION_MODEL_AREA_ALIGNMENT);
	plan.state_offset = round_up(
		plan.logits_offset +
			rows * TEST_FUNCTION_MODEL_VOCABULARY * sizeof(float),
		TEST_FUNCTION_MODEL_AREA_ALIGNMENT);
	plan.arena_byte_count = round_up(
		plan.state_offset + sessions * limits->context_token_limit,
		TEST_FUNCTION_MODEL_AREA_ALIGNMENT);
	if (images) {
		plan.images = true;
		plan.image_session_offset = plan.arena_byte_count;
		plan.patches_offset =
			round_up(plan.image_session_offset +
					 sessions * IMAGE_SESSION_BYTES,
				 TEST_FUNCTION_MODEL_AREA_ALIGNMENT);
		plan.arena_byte_count =
			round_up(plan.patches_offset +
					 TEST_FUNCTION_MODEL_IMAGE_PATCH_BYTES,
				 TEST_FUNCTION_MODEL_AREA_ALIGNMENT);
	}
	return plan;
}

MUST_CHECK static result_status
describe(const struct pack_record *pack,
	 struct model_description_record *description_out)
{
	if (pack == NULL || description_out == NULL)
		return STATUS_INVALID_ARGUMENT;
	if (!is_ours(pack))
		return STATUS_UNSUPPORTED;
	*description_out = (struct model_description_record){
		.layer_count = TEST_FUNCTION_MODEL_LAYERS,
		.hidden_size = TEST_FUNCTION_MODEL_HIDDEN,
		.vocabulary_size = TEST_FUNCTION_MODEL_VOCABULARY,
		.context_token_limit = descriptor.context_most,
		.end_token_id = TEST_FUNCTION_MODEL_END_TOKEN
	};
	return STATUS_OK;
}

MUST_CHECK static result_status
state_byte_count(const struct pack_record *pack,
		 const struct placement_record *placement,
		 const struct program_limits *limits, uint32_t card_index,
		 uint64_t *byte_count_out)
{
	if (pack == NULL || placement == NULL || limits == NULL ||
	    byte_count_out == NULL)
		return STATUS_INVALID_ARGUMENT;
	if (!is_ours(pack))
		return STATUS_UNSUPPORTED;
	if (placement->card_count != CARD_COUNT || !limits_valid(limits) ||
	    (card_index != ONLY_CARD &&
	     card_index != PLACEMENT_IN_HOST_MEMORY) ||
	    !pack_placement_is_valid(pack, placement->card_of_unit,
				     placement->unit_count,
				     placement->card_count))
		return STATUS_INVALID_ARGUMENT;
	*byte_count_out = card_index == PLACEMENT_IN_HOST_MEMORY ?
				  0 :
				  plan_of(limits, 0, false).arena_byte_count;
	return STATUS_OK;
}

MUST_CHECK static result_status plan_create(const struct pack_record *pack,
					    const struct load_layout *layout,
					    const struct program_limits *limits,
					    struct model_plan **plan_out)
{
	if (pack == NULL || layout == NULL || limits == NULL ||
	    plan_out == NULL)
		return STATUS_INVALID_ARGUMENT;
	if (!is_ours(pack))
		return STATUS_UNSUPPORTED;
	if (layout->card_count != CARD_COUNT || !limits_valid(limits))
		return STATUS_INVALID_ARGUMENT;
	struct test_function_plan *const plan = malloc(sizeof(*plan));
	if (plan == NULL)
		return STATUS_OUT_OF_MEMORY;
	*plan = plan_of(limits, layout->card_byte_count[ONLY_CARD], false);
	*plan_out = (void *)plan;
	return STATUS_OK;
}

result_status
test_function_model_image_plan_create(const struct program_limits *limits,
				      struct model_plan **plan_out)
{
	if (limits == NULL || plan_out == NULL || !limits_valid(limits))
		return STATUS_INVALID_ARGUMENT;
	struct test_function_plan *const plan = malloc(sizeof(*plan));
	if (plan == NULL)
		return STATUS_OUT_OF_MEMORY;
	*plan = plan_of(limits, 0, true);
	*plan_out = (void *)plan;
	return STATUS_OK;
}

static const struct test_function_plan *plan_view(const struct model_plan *plan)
{
	return (const void *)plan;
}

static void plan_destroy(struct model_plan *plan)
{
	free(plan);
}

MUST_CHECK static result_status arena_byte_count(const struct model_plan *plan,
						 uint32_t card_index,
						 uint64_t *byte_count_out)
{
	if (plan == NULL || card_index != ONLY_CARD || byte_count_out == NULL)
		return STATUS_INVALID_ARGUMENT;
	*byte_count_out = plan_view(plan)->arena_byte_count;
	return STATUS_OK;
}

/* A fill of word_count words of value from offset, of the kernel kernel: its grid a block a block's words */
static void fill_prepare(struct kernel_launch *launch, uint32_t kernel,
			 uint64_t offset, uint64_t word_count)
{
	const struct fill_record record = { .arena_byte_offset = offset,
					    .word_count = word_count,
					    .value = 0 };
	const uint64_t blocks =
		(word_count + FILL_THREADS_PER_BLOCK_VALUE - 1u) /
		FILL_THREADS_PER_BLOCK_VALUE;
	prepare_launch_fill(launch, kernel,
			    blocks == 0		      ? 1u :
			    blocks > FILL_MOST_BLOCKS ? FILL_MOST_BLOCKS :
							(uint32_t)blocks,
			    1, FILL_THREADS_PER_BLOCK_VALUE, 0, &record,
			    sizeof(record));
}

MUST_CHECK static result_status arena_initialise(
	struct model_plan *plan, const struct backend_operations *backend,
	struct device_card *const *cards, uint64_t wait_limit_nanoseconds)
{
	if (plan == NULL || backend == NULL || cards == NULL ||
	    cards[ONLY_CARD] == NULL)
		return STATUS_INVALID_ARGUMENT;
	const struct test_function_plan *const view = plan_view(plan);
	uint32_t kernel = 0;
	struct kernel_launch launch;
	result_status status = backend->kernel_prepare(
		cards[ONLY_CARD], KERNEL_FILE_FILL, KERNEL_FILL_WORDS,
		FILL_RECORD_BYTES, &kernel);
	if (status != STATUS_OK)
		return status;
	fill_prepare(&launch, kernel, view->step_offset,
		     (view->arena_byte_count - view->step_offset) /
			     FILL_WORD_BYTES);
	status = backend->launch_run(cards[ONLY_CARD], &launch, 1);
	return status != STATUS_OK ?
		       status :
		       backend->launch_wait(cards[ONLY_CARD],
					    wait_limit_nanoseconds);
}

/* A program and what it points at, in one allocation */
struct test_function_program {
	struct execution_program program;
	struct program_card_record card;
	struct segment_record segment;
	struct kernel_launch launch;
};

MUST_CHECK static result_status
program_prepare(const struct model_plan *plan,
		const struct backend_operations *backend,
		struct device_card *const *cards,
		const struct card_description_record *descriptions,
		enum program_kind kind, uint32_t row_count,
		struct execution_program **program_out)
{
	if (plan == NULL || backend == NULL || cards == NULL ||
	    cards[ONLY_CARD] == NULL || descriptions == NULL ||
	    program_out == NULL || kind > PROGRAM_BATCH || row_count == 0 ||
	    row_count > plan_view(plan)->limits.row_capacity)
		return STATUS_INVALID_ARGUMENT;
	if (kind != PROGRAM_THIN)
		return STATUS_UNSUPPORTED;
	const struct test_function_plan *const view = plan_view(plan);
	uint32_t kernel = 0;
	const result_status status = backend->kernel_prepare(
		cards[ONLY_CARD], KERNEL_FILE_FILL, KERNEL_FILL_WORDS,
		FILL_RECORD_BYTES, &kernel);
	if (status != STATUS_OK)
		return status;
	struct test_function_program *const made = calloc(1, sizeof(*made));
	if (made == NULL)
		return STATUS_OUT_OF_MEMORY;
	fill_prepare(&made->launch, kernel, view->state_offset, 0);
	made->card = (struct program_card_record){
		.launches = &made->launch,
		.arena_byte_count = view->arena_byte_count,
		.step_offset = view->step_offset,
		.session_offset = view->session_offset,
		.result_offset = view->result_offset,
		.logits_offset = view->logits_offset,
		.streams_offset = PROGRAM_NOWHERE,
		.carried_pre_offset = PROGRAM_NOWHERE,
		.engram_rows_offset = PROGRAM_NOWHERE,
		.round_offset = PROGRAM_NOWHERE,
		.launch_count = 1
	};
	made->segment = (struct segment_record){ .card = ONLY_CARD,
						 .layer = SEGMENT_NO_LAYER,
						 .launch_count = 1 };
	made->program = (struct execution_program){ .cards = &made->card,
						    .segments = &made->segment,
						    .limits = view->limits,
						    .card_count = CARD_COUNT,
						    .segment_count = 1,
						    .row_count = row_count,
						    .result_card = ONLY_CARD,
						    .kind = PROGRAM_THIN,
						    .draft_segment_first = 1 };
	*program_out = &made->program;
	return STATUS_OK;
}

static void program_destroy(struct execution_program *program)
{
	free(program); /* the first member of its struct test_function_program */
}

static uint32_t card_count(const struct model_plan *plan)
{
	return plan != NULL ? CARD_COUNT : 0;
}

static uint32_t result_card(const struct model_plan *plan)
{
	(void)plan;
	return ONLY_CARD;
}

static uint64_t card_layers(const struct model_plan *plan, uint32_t card)
{
	return plan != NULL && card == ONLY_CARD ?
		       (LAYER_BIT << TEST_FUNCTION_MODEL_LAYERS) - 1u :
		       0;
}

static const struct program_limits *limits_of(const struct model_plan *plan)
{
	return plan != NULL ? &plan_view(plan)->limits : NULL;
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
	.card_count = card_count,
	.result_card = result_card,
	.card_layers = card_layers,
	.limits_of = limits_of,
	.stats_head_names = { HEAD_NAME, NULL, NULL },
	.stats_draft_first_layer = TEST_FUNCTION_MODEL_LAYERS,
};

/* ---- the options ---- */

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

static void scheduling_defaults(const struct engine_option_values *values,
				struct engine_scheduling *scheduling)
{
	(void)values;
	scheduling->tail_applies = false;
	scheduling->bounded_batch = false;
}

static void knob_defaults(const struct engine_option_values *values,
			  const uint32_t *given_counts)
{
	(void)values;
	(void)given_counts;
}

static void batch_cost_defaults(const struct engine_option_values *values,
				uint32_t batch_step_us[PROGRAM_BATCH_COSTS])
{
	(void)values;
	(void)batch_step_us;
}

static void unmeasured_split_defaults(const uint32_t *given_counts)
{
	(void)given_counts;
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
			    .cmp_order_default = CMP_ORDER_REFERENCE },
};

static const char *const usage_pieces[MODEL_USAGE_PLACES] = { NULL };

static const struct model_axis_profiles axis_profiles = {
	.default_split = "pp5",
	.split_names = "pp5"
};

static const struct model_prefill_schedule prefill_schedule = { 0 };

static const struct model_options_operations options_operations = {
	.options = NULL,
	.option_count = 0,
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
	.knob_help = NULL,
	.knob_help_count = 0,
	.axis_profiles = &axis_profiles,
	.device_draft_place_step = "",
	.device_draft_plan_step = "",
	.prefill_schedule = &prefill_schedule,
	.tensor_core_moe_ranks = 0,
	.unmeasured_split_defaults = unmeasured_split_defaults,
	.one_session_unreserved = no_tail,
	.limits_words = limits_words,
	.expert_rotation = expert_rotation,
};

/* ---- the encoder: no tower ---- */

/* Its kernels are none and an image's launches none: the table step_images_attach takes */
struct model_encoder {
	struct kernel_launch launches[ENCODER_LAUNCHES];
};

static struct model_encoder_description
encoder_describe(const struct model_plan *model_plan)
{
	const struct test_function_plan *const plan = plan_view(model_plan);
	return (struct model_encoder_description){
		.enabled = plan->images,
		.session_offset = plan->image_session_offset,
		.session_bytes = IMAGE_SESSION_BYTES,
		.patches_offset = plan->patches_offset,
		.patch_bytes_most = TEST_FUNCTION_MODEL_IMAGE_PATCH_BYTES,
		.quantum = ENCODER_QUANTUM,
		.context_token_limit = plan->limits.context_token_limit,
		.session_capacity = plan->limits.session_capacity,
		.embedding_rows = TEST_FUNCTION_MODEL_IMAGE_ROWS,
		.resident_most = MODEL_IMAGE_RESIDENT_MOST
	};
}

MUST_CHECK static result_status
encoder_create(const struct backend_operations *backend,
	       struct device_card *card, uint32_t arithmetic_class,
	       struct model_encoder **encoder_out)
{
	(void)backend;
	(void)card;
	(void)arithmetic_class;
	if (encoder_out == NULL)
		return STATUS_INVALID_ARGUMENT;
	*encoder_out = calloc(1, sizeof(**encoder_out));
	return *encoder_out != NULL ? STATUS_OK : STATUS_OUT_OF_MEMORY;
}

static void encoder_destroy(struct model_encoder *encoder)
{
	free(encoder);
}

static const struct kernel_launch *
encoder_launches(const struct model_encoder *encoder)
{
	return encoder->launches;
}

/* No tower: no image is admitted, and none is prepared */
static bool encoder_image_admitted(const struct image_plan *image)
{
	(void)image;
	return false;
}

MUST_CHECK static result_status
encoder_image_prepare(struct model_encoder *encoder,
		      const struct model_plan *plan,
		      const struct image_plan *image, uint32_t slot,
		      uint32_t embedding_row, uint32_t *launch_count_out)
{
	(void)encoder;
	(void)plan;
	(void)image;
	(void)slot;
	(void)embedding_row;
	*launch_count_out = 0;
	return STATUS_UNSUPPORTED;
}

/* A session's record: its spans as the engine keeps them */
static void encoder_session_write(const struct model_image_session *session,
				  unsigned char *bytes)
{
	memcpy(bytes, session, sizeof(*session));
}

static const struct model_encoder_operations encoder_operations = {
	.describe = encoder_describe,
	.create = encoder_create,
	.destroy = encoder_destroy,
	.launches = encoder_launches,
	.image_admitted = encoder_image_admitted,
	.image_prepare = encoder_image_prepare,
	.session_write = encoder_session_write,
	.processor = NULL,
};

/* ---- the entry ---- */

const struct model_entry test_function_model_entry = {
	.descriptor = &descriptor,
	.checkpoints = checkpoints,
	.checkpoint_count = sizeof(checkpoints) / sizeof(checkpoints[0]),
	.program = &program_operations,
	.tensor = NULL,
	.encoder = &encoder_operations,
	.options = &options_operations,
	.exl3 = &exl3_model,
	.step_numbers = &test_step_model_numbers,
};

result_status test_function_model_register(void)
{
	const struct model_entry *entries[REGISTERED_MOST] = { NULL };
	const struct model_prompt_format *formats[REGISTERED_MOST] = { NULL };
	const struct pretokenizer *pretokenizers[REGISTERED_MOST] = { NULL };
	if (model_list_count >= REGISTERED_MOST ||
	    model_prompt_format_count >= REGISTERED_MOST ||
	    pretokenizer_count >= REGISTERED_MOST)
		return STATUS_INVALID_ARGUMENT;
	for (uint32_t index = 0; index < model_list_count; index++)
		entries[index] = model_list[index];
	for (uint32_t index = 0; index < model_prompt_format_count; index++)
		formats[index] = model_prompt_format_list[index];
	for (uint32_t index = 0; index < pretokenizer_count; index++)
		pretokenizers[index] = pretokenizer_list[index];
	entries[model_list_count] = &test_function_model_entry;
	formats[model_prompt_format_count] = &test_synthetic_prompt_format;
	pretokenizers[pretokenizer_count] = &test_pretokenizer;
	result_status status =
		model_registry_check_list(entries, model_list_count + 1u);
	status = status != STATUS_OK ?
			 status :
			 model_registry_check_formats(
				 entries, model_list_count + 1u, formats,
				 model_prompt_format_count + 1u);
	return status != STATUS_OK ?
		       status :
		       model_registry_check_pretokenizers(
			       pretokenizers, pretokenizer_count + 1u);
}
