/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Image scheduling and ownership against a host-memory backend with no kernel
 * stand-ins: real official-shape launch records, no tensor arithmetic or GPU.
 * Read-only dummy weight ranges overlap deliberately. Only metadata/patch bytes
 * are accessed in the arena; the image encoder executes bounded no-op launches. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "engine/input/image/request_images.h"
#include "models/deepseek_v41_flash/vision/ds41f_vision_processor.h"
#include "engine/runtime/step/step_images.h"
#include "models/deepseek_v41_flash/vision/ds41f_vision_step.h"
#include "models/deepseek_v41_flash/vision/ds41f_vision_tower.h"
#include "models/deepseek_v41_flash/vision/ds41f_vision.h"
#include "support/host_memory_backend.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"
#include "engine/runtime/scheduler/serving_cursor.h"
#include "engine/runtime/step/step_driver.h"
#include "support/step_model_numbers.h"

#define TEST_SESSIONS 2u
#define TEST_WIDE_SESSIONS \
	64u /* a plan of more slots than a word's bits: the slot table is sized at attach */
#define TEST_CONTEXT 256u
#define TEST_ARENA_BYTES (300ull * 1024ull * 1024ull)
#define TEST_WEIGHT_BYTES (96ull * 1024ull * 1024ull)
#define TEST_WAIT_NS 1000000000ull
#define TEST_IMAGE_COUNT 2u
#define TEST_FIRST_BEGIN 2u
#define TEST_SECOND_BEGIN 10u
#define TEST_SPAN_TOKENS 4u
#define TEST_BFLOAT_VALUE UINT16_C(0x3f00)
#define TEST_PATCH_BYTES (DS41F_IMAGE_PATCH_ELEMENTS * sizeof(uint16_t))
#define TEST_LAUNCHES_PER_IMAGE (DS41F_VISION_MAXIMUM_LAUNCHES + 1u)
#define TEST_ADVANCE_LIMIT (TEST_LAUNCHES_PER_IMAGE * TEST_IMAGE_COUNT)
#define TEST_TWO 2u
#define TEST_STAGING_PROBE_BYTES 256u
#define TEST_WINDOW_IMAGES 40u /* more than the record's resident spans */
#define TEST_WINDOW_STRIDE 5u /* an image's 4 tokens and a text token */
#define TEST_WINDOW_GAP 1u /* the text token after an image */
#define TEST_WINDOW_REFILL \
	20u /* the image the session's position reaches at a refill */
#define TEST_WINDOW_READ \
	35u /* the image a new request's kept history reaches */
#define TEST_WINDOW_ROWS 10u /* the small ring: two images of 4 rows */
#define TEST_WINDOW_ADVANCES (TEST_LAUNCHES_PER_IMAGE * TEST_WINDOW_IMAGES + 1u)
#define TEST_LONG_IMAGES \
	20u /* a prompt of images of 1,000 tokens, a text token after each, in steps of 1,024 rows */
#define TEST_LONG_TOKENS 1000u
#define TEST_LONG_STEP_ROWS 1024u
#define TEST_LONG_CONTEXT 32768u
#define TEST_REFILL_CASES 3u

static unsigned failures;
static void image_runtime_require(bool condition, const char *name)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: step_images %s\n", name);
		++failures;
	}
}
static uint64_t image_runtime_align(uint64_t bytes)
{
	return (bytes + DS41F_VISION_ALIGNMENT - 1u) / DS41F_VISION_ALIGNMENT *
	       DS41F_VISION_ALIGNMENT;
}
static struct linear_range image_runtime_weight(uint64_t elements,
						uint32_t bytes)
{
	return (struct linear_range){ .byte_offset = 0,
				      .byte_count = elements * bytes };
}
static void image_runtime_weights(struct ds41f_vision_weights *weights)
{
	const uint64_t width = DS41F_VISION_MAXIMUM_WIDTH;
	const uint64_t language = DS41F_VISION_MAXIMUM_LANGUAGE_WIDTH;
	const uint64_t intermediate = DS41F_VISION_MAXIMUM_INTERMEDIATE;
	const uint32_t bf16 = DS41F_VISION_BFLOAT16_BYTES;
	const uint32_t f32 = DS41F_VISION_FLOAT_BYTES;
	weights->patch =
		image_runtime_weight(width * DS41F_IMAGE_PATCH_ELEMENTS, bf16);
	weights->patch_bias = image_runtime_weight(width, bf16);
	weights->final_norm = image_runtime_weight(width, f32);
	weights->projector1 =
		image_runtime_weight(language * width * DS41F_IMAGE_DOWNSAMPLE *
					     DS41F_IMAGE_DOWNSAMPLE,
				     bf16);
	weights->projector1_bias = image_runtime_weight(language, bf16);
	weights->projector2 = image_runtime_weight(language * language, bf16);
	weights->projector2_bias = image_runtime_weight(language, bf16);
	weights->image_start = image_runtime_weight(language, bf16);
	weights->image_newline = image_runtime_weight(language, bf16);
	weights->image_end = image_runtime_weight(language, bf16);
	for (uint32_t layer = 0; layer < DS41F_VISION_MAXIMUM_LAYERS; ++layer) {
		struct ds41f_vision_layer_weights *const current =
			&weights->layers[layer];
		current->norm1 = image_runtime_weight(width, f32);
		current->qkv = image_runtime_weight(
			DS41F_VISION_QKV_COMPONENTS * width * width, bf16);
		current->qkv_bias = image_runtime_weight(
			DS41F_VISION_QKV_COMPONENTS * width, bf16);
		current->attention_output =
			image_runtime_weight(width * width, bf16);
		current->attention_output_bias =
			image_runtime_weight(width, bf16);
		current->norm2 = image_runtime_weight(width, f32);
		current->gate_up = image_runtime_weight(
			DS41F_VISION_GATE_COMPONENTS * intermediate * width,
			bf16);
		current->down =
			image_runtime_weight(width * intermediate, bf16);
	}
}
static bool image_runtime_plan(struct ds41f_plan *plan)
{
	plan->limits.session_capacity = TEST_SESSIONS;
	plan->limits.context_token_limit = TEST_CONTEXT;
	plan->limits.row_capacity = 1;
	plan->cards[0].arena_byte_count = TEST_ARENA_BYTES;
	plan->vision.enabled = true;
	image_runtime_weights(&plan->vision.weights);
	const struct ds41f_vision_config config =
		ds41f_vision_official_config();
	struct ds41f_vision_scratch scratch;
	const result_status status = ds41f_vision_scratch_plan(
		&config, 1, 1, TEST_WEIGHT_BYTES, &scratch);
	if (status != STATUS_OK)
		return false;
	plan->vision.scratch =
		(struct linear_range){ .byte_offset = TEST_WEIGHT_BYTES,
				       .byte_count = scratch.byte_count };
	uint64_t next =
		image_runtime_align(TEST_WEIGHT_BYTES + scratch.byte_count);
	plan->vision.patches =
		(struct linear_range){ .byte_offset = next,
				       .byte_count = TEST_PATCH_BYTES };
	next = image_runtime_align(next + TEST_PATCH_BYTES);
	const uint64_t output_bytes =
		(uint64_t)DS41F_VISION_MAXIMUM_LANGUAGE_WIDTH *
		DS41F_VISION_BFLOAT16_BYTES;
	plan->vision.encoded =
		(struct linear_range){ .byte_offset = next,
				       .byte_count = output_bytes };
	next = image_runtime_align(next + output_bytes);
	plan->vision.session_rows = DS41F_VISION_SESSION_ROWS;
	plan->vision.session_embedding_stride =
		output_bytes * DS41F_VISION_SESSION_ROWS;
	plan->vision.session_embeddings = (struct linear_range){
		.byte_offset = next,
		.byte_count =
			plan->vision.session_embedding_stride * TEST_SESSIONS
	};
	next += plan->vision.session_embeddings.byte_count;
	plan->vision.session_metadata = (struct linear_range){
		.byte_offset = next,
		.byte_count = (uint64_t)TEST_SESSIONS *
			      DS41F_VISION_SESSION_METADATA_BYTES
	};
	return next + plan->vision.session_metadata.byte_count <=
	       TEST_ARENA_BYTES;
}
static struct chat_images image_runtime_inputs(uint8_t *bytes,
					       uint16_t *patches)
{
	struct chat_images images = { .count = TEST_IMAGE_COUNT };
	for (uint32_t index = 0; index < TEST_IMAGE_COUNT; ++index) {
		images.images[index] = (struct chat_image_input){
			.bytes = bytes,
			.patches = patches,
			.byte_count = 1,
			.plan = { .width = DS41F_IMAGE_PATCH_SIZE,
				  .height = DS41F_IMAGE_PATCH_SIZE,
				  .vit_height = 1,
				  .vit_width = 1,
				  .llm_height = 1,
				  .llm_width = 1,
				  .token_count = TEST_SPAN_TOKENS,
				  .patch_elements =
					  DS41F_IMAGE_PATCH_ELEMENTS },
			.token_begin = index == 0 ? TEST_FIRST_BEGIN :
						    TEST_SECOND_BEGIN
		};
	}
	return images;
}
static void image_runtime_refused(struct step_driver *driver,
				  struct chat_images *images, const char *name)
{
	const uint64_t before = test_host_memory_backend_work_count();
	const uint32_t staging = test_host_memory_backend_staging_block_count();
	const result_status status = step_images_begin(driver, 0, images);
	image_runtime_require(status == STATUS_INVALID_ARGUMENT, name);
	image_runtime_require(
		test_host_memory_backend_work_count() == before &&
			test_host_memory_backend_staging_block_count() ==
				staging,
		"refusal changes no backend work");
	image_runtime_require(
		step_image_position(driver, 0, TEST_FIRST_BEGIN) &&
			step_image_position(driver, 0, TEST_SECOND_BEGIN),
		"failed begin preserves typed spans");
}
static void image_runtime_preflight(struct step_driver *driver,
				    const struct chat_images *valid)
{
	struct chat_images bad = *valid;
	bad.count = IMAGE_MAX_IMAGES + 1u;
	image_runtime_refused(driver, &bad, "request image count");
	bad = *valid;
	bad.images[1].patches = NULL;
	image_runtime_refused(driver, &bad,
			      "invalid second image before any upload");
	bad = *valid;
	bad.images[1].bytes = NULL;
	image_runtime_refused(driver, &bad, "missing original bytes");
	bad = *valid;
	bad.images[1].byte_count = 0;
	image_runtime_refused(driver, &bad, "empty original bytes");
	bad = *valid;
	bad.images[1].byte_count = IMAGE_MAX_BYTES + 1u;
	image_runtime_refused(driver, &bad, "original byte bound");
	bad = *valid;
	bad.images[1].token_begin = TEST_FIRST_BEGIN + TEST_SPAN_TOKENS - 1u;
	image_runtime_refused(driver, &bad, "overlapping spans");
	bad = *valid;
	bad.images[1].token_begin = TEST_CONTEXT - 1u;
	image_runtime_refused(driver, &bad, "span crosses context end");
	bad = *valid;
	bad.images[1].token_begin = TEST_CONTEXT;
	image_runtime_refused(driver, &bad, "span starts at context end");
	bad = *valid;
	bad.images[1].plan.vit_width = 0;
	image_runtime_refused(driver, &bad, "empty patch width");
	bad = *valid;
	bad.images[1].plan.vit_height = DS41F_IMAGE_MAX_PATCHES + 1u;
	image_runtime_refused(driver, &bad, "patch count bound");
	bad = *valid;
	bad.images[1].plan.patch_elements++;
	image_runtime_refused(driver, &bad, "patch storage count");
	bad = *valid;
	bad.images[1].plan.llm_width++;
	image_runtime_refused(driver, &bad, "projector grid");
	bad = *valid;
	bad.images[1].plan.token_count = DS41F_IMAGE_MAX_TOKENS + 1u;
	image_runtime_refused(driver, &bad, "token count bound");
	bad = *valid;
	bad.images[1].plan.width = 0;
	image_runtime_refused(driver, &bad, "empty pixel width");
}
/* This fixture owns a synthetic driver directly; both immutable program tables name its no-op program. Slot's
 * images resident (encoded and in its window) or not yet. */
static void image_runtime_typed_rows(struct step_driver *driver, uint32_t slot,
				     bool resident)
{
	static uint32_t next[TEST_SESSIONS] = { 0 };
	static uint32_t counts[TEST_SESSIONS] = { TEST_CONTEXT, TEST_CONTEXT };
	driver->next_positions = next;
	driver->token_counts = counts;
	driver->program_count = 1;
	driver->largest_row_count = 1;
	driver->image_programs = driver->programs;
	const uint64_t work = test_host_memory_backend_work_count();
	struct step_row_record row = { .position = TEST_FIRST_BEGIN,
				       .token_id = DS41F_IMAGE_TOKEN,
				       .session_slot = slot,
				       .flags = STEP_ROW_IMAGE };
	image_runtime_require(
		step_rows_check(driver, &row, 1, true) ==
			(resident ? STATUS_OK : STATUS_INVALID_ARGUMENT),
		resident ?
			"typed image row with reference token is admitted" :
			"a row of an image not yet in the window is refused");
	if (!resident) {
		driver->next_positions = NULL;
		driver->token_counts = NULL;
		driver->image_programs = NULL;
		return;
	}
	row.flags = 0;
	image_runtime_require(
		step_rows_check(driver, &row, 1, true) ==
			STATUS_INVALID_ARGUMENT,
		"typed image position without IMAGE flag is refused");
	row.flags = STEP_ROW_IMAGE;
	row.token_id = 1;
	image_runtime_require(
		step_rows_check(driver, &row, 1, true) ==
			STATUS_INVALID_ARGUMENT,
		"typed image position with wrong token ID is refused");
	row.position = 0;
	row.token_id = DS41F_IMAGE_TOKEN;
	image_runtime_require(
		step_rows_check(driver, &row, 1, true) ==
			STATUS_INVALID_ARGUMENT,
		"IMAGE flag outside a typed image position is refused");
	row.flags = 0;
	row.token_id = 1;
	image_runtime_require(
		step_rows_check(driver, &row, 1, true) == STATUS_OK,
		"ordinary text position retains base row admission");
	image_runtime_require(test_host_memory_backend_work_count() == work,
			      "typed row validation submits no backend work");
	driver->next_positions = NULL;
	driver->token_counts = NULL;
	driver->image_programs = NULL;
}
static uint32_t image_runtime_quantum(uint64_t first_work)
{
	uint32_t launches = 0;
	const uint64_t end = test_host_memory_backend_work_count();
	for (uint64_t index = first_work; index < end; ++index) {
		struct test_host_memory_backend_work work;
		const bool present =
			test_host_memory_backend_work_at(index, &work);
		image_runtime_require(present, "work receipt exists");
		if (present && work.kind == TEST_HOST_MEMORY_BACKEND_LAUNCH) {
			image_runtime_require(work.card_index == 0,
					      "encoder card zero");
			++launches;
		}
	}
	image_runtime_require(launches != 0 &&
				      launches <= DS41F_VISION_PASSES_PER_LAYER,
			      "bounded layer quantum");
	return launches;
}
static void image_runtime_run(struct step_driver *driver,
			      const struct ds41f_plan *plan,
			      const struct chat_images *inputs)
{
	bool finished = true;
	const uint64_t before = test_host_memory_backend_work_count();
	result_status status = step_images_advance(driver, 0, 0, &finished);
	image_runtime_require(status == STATUS_OK && !finished,
			      "first encoder quantum stays pending");
	(void)image_runtime_quantum(before);
	const unsigned char *const arena =
		test_host_memory_backend_arena_of(driver->cards[0]);
	image_runtime_require(
		arena != NULL &&
			memcmp(arena + plan->vision.patches.byte_offset,
			       inputs->images[0].patches,
			       TEST_PATCH_BYTES) == 0,
		"original patch upload bytes");
	const uint64_t owner_work = test_host_memory_backend_work_count();
	status = step_images_begin(driver, 0, inputs);
	image_runtime_require(status == STATUS_BUSY_VALUE,
			      "owning slot cannot restart partial image");
	status = step_images_advance(driver, 1, 0, &finished);
	image_runtime_require(status == STATUS_BUSY_VALUE && !finished,
			      "other session waits for scratch owner");
	image_runtime_require(test_host_memory_backend_work_count() ==
				      owner_work,
			      "busy changes no work");
	step_images_cancel(driver, 0);
	status = step_images_advance(driver, 0, 0, &finished);
	image_runtime_require(status == STATUS_OK && finished,
			      "cancel then advance is finished");
	image_runtime_require(
		test_host_memory_backend_work_count() == owner_work &&
			step_image_position(driver, 0, TEST_FIRST_BEGIN),
		"cancel keeps masks and starts no work");
	const uint32_t staging = test_host_memory_backend_staging_block_count();
	test_host_memory_backend_fail_staging_allocation(1);
	uint32_t total_launches = 0, advances = 0;
	finished = false;
	while (!finished && advances < TEST_ADVANCE_LIMIT) {
		const uint64_t first_work =
			test_host_memory_backend_work_count();
		status = step_images_advance(driver, 1, 0, &finished);
		image_runtime_require(status == STATUS_OK,
				      "next owner advances");
		if (status != STATUS_OK)
			break;
		total_launches += image_runtime_quantum(first_work);
		++advances;
	}
	image_runtime_require(finished && total_launches ==
						  TEST_LAUNCHES_PER_IMAGE *
							  inputs->count,
			      "every image and merge executes exactly once");
	image_runtime_require(test_host_memory_backend_staging_block_count() ==
				      staging,
			      "advancement keeps fixed staging");
	void *probe = NULL;
	status = test_host_memory_backend.staging_allocate(
		TEST_STAGING_PROBE_BYTES, &probe);
	image_runtime_require(
		status == STATUS_OUT_OF_MEMORY && probe == NULL,
		"no hidden staging allocation consumed the armed failure");
	if (status == STATUS_OK)
		test_host_memory_backend.staging_free(probe);
	const uint64_t ended_work = test_host_memory_backend_work_count();
	status = step_images_advance(driver, 1, 0, &finished);
	image_runtime_require(status == STATUS_OK && finished &&
				      test_host_memory_backend_work_count() ==
					      ended_work,
			      "finished advancement has no work");
}
/* A session's images through its window: the images a refill encodes, the rows it may then take */
/* The images a refill encodes, counted from a restarted work log: a window's launches outgrow the log's entries */
static uint32_t window_encoded(struct step_driver *driver, uint32_t position)
{
	uint32_t launches = 0;
	bool finished = false;
	test_host_memory_backend_log_restart();
	for (uint32_t advances = 0;
	     !finished && advances < TEST_WINDOW_ADVANCES; ++advances) {
		const uint64_t first = test_host_memory_backend_work_count();
		const result_status status =
			step_images_advance(driver, 0, position, &finished);
		image_runtime_require(status == STATUS_OK, "window advance");
		if (status != STATUS_OK)
			break;
		const uint64_t end = test_host_memory_backend_work_count();
		for (uint64_t index = first; index < end; ++index) {
			struct test_host_memory_backend_work work;
			launches +=
				test_host_memory_backend_work_at(index,
								 &work) &&
						work.kind ==
							TEST_HOST_MEMORY_BACKEND_LAUNCH ?
					1u :
					0u;
		}
	}
	image_runtime_require(finished, "the window completes");
	return launches / TEST_LAUNCHES_PER_IMAGE;
}
static uint32_t window_begin(uint32_t image)
{
	return TEST_FIRST_BEGIN + image * TEST_WINDOW_STRIDE;
}
/* The slot's device record: its resident spans, each its position, count and embedding row */
static bool window_record(const struct step_driver *driver,
			  const struct ds41f_plan *plan, uint32_t count,
			  const uint32_t *images, const uint16_t *rows)
{
	struct ds41f_vision_session record;
	const unsigned char *const arena =
		test_host_memory_backend_arena_of(driver->cards[0]);
	if (arena == NULL)
		return false;
	memcpy(&record, arena + plan->vision.session_metadata.byte_offset,
	       sizeof(record));
	bool equal = record.image_count == count;
	for (uint32_t index = 0; index < count && equal; ++index)
		equal = record.spans[index].token_begin ==
				window_begin(images[index]) &&
			record.spans[index].token_count == TEST_SPAN_TOKENS &&
			record.spans[index].embedding_row == rows[index];
	return equal;
}
static uint32_t window_rows =
	TEST_WINDOW_ROWS; /* of the small ring, then of a refill case's */
static struct model_encoder_description
window_small_describe(const struct model_plan *plan)
{
	struct model_encoder_description description =
		ds41f_encoder_operations.describe(plan);
	description.embedding_rows = window_rows;
	return description;
}
/* The refill cases' images: a patch's launches each, for spans of as many tokens as the case says */
static bool refill_admitted(const struct image_plan *image)
{
	return image->token_count == TEST_LONG_TOKENS;
}
MUST_CHECK static result_status
refill_prepare(struct model_encoder *encoder, const struct model_plan *plan,
	       const struct image_plan *image, uint32_t slot,
	       uint32_t embedding_row, uint32_t *launch_count_out)
{
	struct image_plan patch = *image;
	patch.token_count = TEST_SPAN_TOKENS;
	return ds41f_encoder_operations.image_prepare(
		encoder, plan, &patch, slot, embedding_row, launch_count_out);
}
/* What a smaller window costs: the refills of one long prompt, each with every flight landed, its first one too. The
 * least window a plan may have (--image_session_rows) refills more often, yet no step of its waits for an image that
 * no window could hold: right after a refill every row of the next step is there. */
struct refill_case {
	const char *name;
	uint32_t rows, refills;
};
static const struct refill_case refill_cases[TEST_REFILL_CASES] = {
	{ "8,192 rows hold 8 images", DS41F_VISION_SESSION_ROWS, 3 },
	{ "5,120 rows hold 5", 5120, 5 },
	{ "4,096 rows hold 4", 4096, 7 },
};
static void image_refill_cases(struct step_driver *driver,
			       struct ds41f_plan *plan,
			       struct chat_images *inputs)
{
	static struct model_encoder_operations long_images;
	long_images = ds41f_encoder_operations;
	long_images.describe = window_small_describe;
	long_images.image_admitted = refill_admitted;
	long_images.image_prepare = refill_prepare;
	const uint32_t context = plan->limits.context_token_limit;
	plan->limits.context_token_limit = TEST_LONG_CONTEXT;
	image_runtime_require(
		ds41f_vision_session_rows_least(TEST_LONG_STEP_ROWS) ==
			refill_cases[TEST_REFILL_CASES - 1u].rows,
		"the least window of the steps");
	inputs->count = TEST_LONG_IMAGES;
	for (uint32_t index = 0; index < TEST_LONG_IMAGES; ++index) {
		inputs->images[index].token_begin =
			TEST_FIRST_BEGIN +
			index * (TEST_LONG_TOKENS + TEST_WINDOW_GAP);
		inputs->images[index].plan.token_count = TEST_LONG_TOKENS;
	}
	const uint32_t prompt_end =
		TEST_FIRST_BEGIN +
		TEST_LONG_IMAGES * (TEST_LONG_TOKENS + TEST_WINDOW_GAP);
	for (uint32_t index = 0; index < TEST_REFILL_CASES; ++index) {
		uint32_t refills = 0, encoded = 0;
		window_rows = refill_cases[index].rows;
		step_images_free(driver, false);
		bool covered = step_images_attach(driver, &long_images,
						  (const void *)plan,
						  ARITHMETIC_CLASS_SM_80) ==
				       STATUS_OK &&
			       step_images_begin(driver, 0, inputs) ==
				       STATUS_OK;
		for (uint32_t position = 0; position < prompt_end && covered;
		     position += TEST_LONG_STEP_ROWS) {
			if (step_images_short(driver, 0, position,
					      TEST_LONG_STEP_ROWS)) {
				encoded += window_encoded(driver, position);
				refills++;
			}
			covered = !step_images_short(driver, 0, position,
						     TEST_LONG_STEP_ROWS);
		}
		image_runtime_require(
			covered && encoded == TEST_LONG_IMAGES &&
				refills == refill_cases[index].refills,
			refill_cases[index].name);
	}
	plan->limits.context_token_limit = context;
}
static void image_runtime_window(struct step_driver *driver,
				 struct ds41f_plan *plan, uint8_t *bytes,
				 uint16_t *patches)
{
	static struct chat_images inputs;
	inputs = image_runtime_inputs(bytes, patches);
	inputs.count = TEST_WINDOW_IMAGES;
	for (uint32_t index = 0; index < TEST_WINDOW_IMAGES; ++index) {
		inputs.images[index] = inputs.images[0];
		inputs.images[index].token_begin = window_begin(index);
	}
	/* the record's 30 spans bound a window of small images; a refill lets go of the read ones */
	image_runtime_require(
		step_images_begin(driver, 0, &inputs) == STATUS_OK &&
			window_encoded(driver, 0) == DS41F_VISION_MAXIMUM_SPANS,
		"a window of the record's spans");
	const uint32_t first_absent = window_begin(DS41F_VISION_MAXIMUM_SPANS);
	image_runtime_require(
		!step_images_short(driver, 0, 0, first_absent) &&
			step_images_short(driver, 0, 0, first_absent + 1u) &&
			step_images_short(driver, 0, first_absent, 1u) &&
			step_images_end(driver, 0) == first_absent &&
			step_image_row(driver, 0,
				       first_absent - 1u - TEST_WINDOW_GAP) ==
				STEP_IMAGE_RESIDENT &&
			step_image_row(driver, 0, first_absent) ==
				STEP_IMAGE_ABSENT &&
			step_image_row(driver, 0, first_absent - 1u) ==
				STEP_IMAGE_TEXT,
		"rows past the window wait for a refill");
	image_runtime_require(
		window_encoded(driver, window_begin(TEST_WINDOW_REFILL)) ==
				TEST_WINDOW_IMAGES -
					DS41F_VISION_MAXIMUM_SPANS &&
			!step_images_short(driver, 0,
					   window_begin(TEST_WINDOW_REFILL),
					   TEST_CONTEXT) &&
			step_images_end(driver, 0) == UINT32_MAX &&
			step_image_row(driver, 0, window_begin(0)) ==
				STEP_IMAGE_ABSENT &&
			step_image_row(driver, 0,
				       window_begin(TEST_WINDOW_IMAGES - 1u)) ==
				STEP_IMAGE_RESIDENT,
		"a refill lets go of the read images and takes the rest");
	image_runtime_require(
		step_images_begin(driver, 0, &inputs) == STATUS_OK &&
			window_encoded(driver,
				       window_begin(TEST_WINDOW_READ)) ==
				TEST_WINDOW_IMAGES - TEST_WINDOW_READ &&
			step_image_row(driver, 0, window_begin(0)) ==
				STEP_IMAGE_ABSENT,
		"images wholly before the session's position are never encoded");
	/* a ring of 10 rows: two images of 4, the third wraps to row 0 once the first is read */
	static struct model_encoder_operations small;
	small = ds41f_encoder_operations;
	small.describe = window_small_describe;
	step_images_free(driver, false);
	static const uint32_t first_images[] = { 0, 1 },
			      wrapped_images[] = { 1, TEST_TWO },
			      later_images[] = { TEST_TWO, TEST_TWO + 1u };
	static const uint16_t first_rows[] = { 0, TEST_SPAN_TOKENS },
			      wrapped_rows[] = { TEST_SPAN_TOKENS, 0 },
			      later_rows[] = { 0, TEST_SPAN_TOKENS };
	image_runtime_require(
		step_images_attach(driver, &small, (const void *)plan,
				   ARITHMETIC_CLASS_SM_80) == STATUS_OK &&
			step_images_begin(driver, 0, &inputs) == STATUS_OK &&
			window_encoded(driver, 0) == TEST_TWO &&
			window_record(driver, plan, TEST_TWO, first_images,
				      first_rows) &&
			window_encoded(driver, window_begin(1)) == 1u &&
			window_record(driver, plan, TEST_TWO, wrapped_images,
				      wrapped_rows) &&
			window_encoded(driver, window_begin(TEST_TWO)) == 1u &&
			window_record(driver, plan, TEST_TWO, later_images,
				      later_rows),
		"the ring wraps and keeps prompt order");
	image_refill_cases(driver, plan, &inputs);
	step_images_free(driver, false);
	image_runtime_require(
		step_images_attach(driver, &ds41f_encoder_operations,
				   (const void *)plan,
				   ARITHMETIC_CLASS_SM_80) == STATUS_OK,
		"attach the official window again");
}
/* VALUE EQUIVALENCE: the encoder's device record of a session's resident spans, byte for byte (struct
 * ds41f_vision_session: the count, zeroed words, each span with its 16-bit count and embedding row, the rest zero),
 * for every resident count and assorted spans */
#define TEST_SPAN_SPACING \
	3u /* an image's span this many images' tokens after the last's */
#define TEST_SPAN_GROWTH 33u /* tokens each later image adds */
#define TEST_SPAN_ROWS 256u /* rows each later image starts after the last */
static void session_record_cases(void)
{
	for (uint32_t count = 0; count <= DS41F_VISION_MAXIMUM_SPANS; count++) {
		struct model_image_session session = { .image_count = count };
		struct ds41f_vision_session before = { .image_count = count };
		for (uint32_t index = 0; index < count; index++) {
			const uint32_t begin = index * TEST_SPAN_SPACING *
						       DS41F_IMAGE_MAX_TOKENS +
					       count,
				       tokens = 1u + index * TEST_SPAN_GROWTH +
						count,
				       row = index * TEST_SPAN_ROWS;
			session.spans[index] = (struct model_image_span){
				.token_begin = begin,
				.token_count = tokens,
				.embedding_row = row
			};
			before.spans[index] = (struct ds41f_vision_span){
				.token_begin = begin,
				.token_count = (uint16_t)tokens,
				.embedding_row = (uint16_t)row
			};
		}
		unsigned char
			expected[DS41F_VISION_SESSION_METADATA_BYTES] = { 0 },
			written[MODEL_IMAGE_SESSION_MOST_BYTES] = { 0 };
		memcpy(expected, &before, sizeof(before));
		ds41f_encoder_operations.session_write(&session, written);
		image_runtime_require(
			memcmp(expected, written, sizeof(expected)) == 0,
			"the session record equals the vision session record");
	}
}

/* The encoder on the second card of two, an image's rows carried from there to the window of each of the first ranks
 * cards at its own offsets, the record to each as well, and nothing of the image launched elsewhere: a split whose
 * ranks each embed their rows, and a layer split (one rank), whose first card alone holds windows */
#define TEST_RANKS 2u
#define TEST_RANK_APART    \
	((uint64_t)1024u * \
	 1024u) /* the second rank's areas lie so much further */
/* Two cards. ranks 0: the encoder on the first, which holds the windows; else on the second, and the first `ranks`
 * cards each hold a copy of the windows. The images go on the cards' own queues or on queues of their own. */
struct image_cards {
	struct ds41f_plan *plan;
	struct execution_program program;
	const struct execution_program *programs[1];
	struct step_driver driver;
	bool are_open;
};
static void image_cards_open(struct image_cards *cards,
			     const struct backend_operations *backend,
			     uint32_t ranks, bool is_queued)
{
	*cards = (struct image_cards){
		.plan = calloc(1, sizeof(*cards->plan)),
		.program = { .limits = { .session_capacity = TEST_SESSIONS,
					 .context_token_limit = TEST_CONTEXT,
					 .row_capacity = 1 },
			     .card_count = TEST_RANKS,
			     .row_count = 1 },
		.programs = { &cards->program },
		.driver = { .backend = backend,
			    .model = test_step_model_numbers,
			    .programs = cards->programs,
			    .wait_limit_nanoseconds = TEST_WAIT_NS }
	};
	struct ds41f_plan *const plan = cards->plan;
	const uint64_t row_bytes =
		(uint64_t)DS41F_VISION_MAXIMUM_LANGUAGE_WIDTH *
		DS41F_VISION_BFLOAT16_BYTES;
	bool ready = plan != NULL && image_runtime_plan(plan);
	test_host_memory_backend_reset(TEST_RANKS, TEST_ARENA_BYTES);
	for (uint32_t card = 0; ready && card < TEST_RANKS; card++) {
		test_host_memory_backend_set_arithmetic_class(
			card, ARITHMETIC_CLASS_SM_80);
		plan->cards[card].arena_byte_count = TEST_ARENA_BYTES;
		plan->vision.rank_embeddings[card] =
			plan->vision.session_embeddings.byte_offset +
			card * TEST_RANK_APART;
		plan->vision.rank_metadata[card] =
			plan->vision.session_embeddings.byte_offset +
			(card + TEST_RANKS) * TEST_RANK_APART;
		ready = backend->card_open(card, TEST_ARENA_BYTES,
					   &cards->driver.cards[card]) ==
			STATUS_OK;
	}
	if (ready && ranks != 0) {
		plan->vision.session_rows = TEST_WINDOW_ROWS;
		plan->vision.session_embedding_stride =
			TEST_WINDOW_ROWS * row_bytes;
		plan->vision.encoder_card = 1u;
		plan->vision.rank_count = ranks;
		plan->vision.merged = (struct linear_range){
			.byte_offset =
				plan->vision.session_embeddings.byte_offset +
				(uint64_t)(TEST_RANKS + TEST_RANKS) *
					TEST_RANK_APART,
			.byte_count = TEST_SPAN_TOKENS * row_bytes
		};
	}
	const struct model_plan *const model_plan = (const void *)plan;
	cards->are_open =
		ready &&
		(is_queued ? step_images_attach_queued(
				     &cards->driver, &ds41f_encoder_operations,
				     model_plan, ARITHMETIC_CLASS_SM_80) :
			     step_images_attach(
				     &cards->driver, &ds41f_encoder_operations,
				     model_plan, ARITHMETIC_CLASS_SM_80)) ==
			STATUS_OK;
	image_runtime_require(cards->are_open, "two cards open");
}
static void image_cards_close(struct image_cards *cards)
{
	step_images_free(&cards->driver, false);
	for (uint32_t card = 0; card < TEST_RANKS; card++)
		if (cards->driver.cards[card] != NULL)
			cards->driver.backend->card_close(
				cards->driver.cards[card], TEST_WAIT_NS);
	image_runtime_require(test_host_memory_backend_open_card_count() == 0,
			      "every card and queue closed");
	free(cards->plan);
}
static void image_runtime_ranks(const struct chat_images *inputs,
				uint32_t ranks)
{
	struct image_cards cards;
	image_cards_open(&cards, &test_host_memory_backend, ranks, false);
	const struct ds41f_plan *const plan = cards.plan;
	const uint64_t row_bytes =
		(uint64_t)DS41F_VISION_MAXIMUM_LANGUAGE_WIDTH *
		DS41F_VISION_BFLOAT16_BYTES;
	bool ready = cards.are_open &&
		     step_images_begin(&cards.driver, 1, inputs) == STATUS_OK;
	image_runtime_require(ready, "two ranks begin an image");
	/* the launches write nothing here: the encoder's rows are the test's, another pattern an image */
	void *pattern = NULL;
	bool finished = false;
	uint32_t images = 0;
	ready = ready &&
		test_host_memory_backend.staging_allocate(
			plan->vision.merged.byte_count, &pattern) == STATUS_OK;
	test_host_memory_backend_log_restart();
	for (uint32_t advances = 0;
	     ready && !finished && advances < TEST_ADVANCE_LIMIT; advances++) {
		memset(pattern, (int)(images + 1u),
		       (size_t)plan->vision.merged.byte_count);
		ready = step_copy_begin(&cards.driver, 1u,
					plan->vision.merged.byte_offset,
					pattern, plan->vision.merged.byte_count,
					false) == STATUS_OK &&
			card_wait(&cards.driver, 1u) == STATUS_OK &&
			step_images_advance(&cards.driver, 1, 0, &finished) ==
				STATUS_OK;
		image_runtime_require(ready, "two ranks advance");
		images = step_images_short(&cards.driver, 1, TEST_FIRST_BEGIN,
					   1u) ?
				 0u :
				 1u;
	}
	image_runtime_require(finished, "two ranks finish the request");
	for (uint32_t card = 0; finished && card < ranks; card++) {
		const unsigned char *const arena =
			test_host_memory_backend_arena_of(
				cards.driver.cards[card]);
		const unsigned char *const rows =
			arena + plan->vision.rank_embeddings[card] +
			plan->vision.session_embedding_stride;
		bool equal = true;
		for (uint64_t byte = 0;
		     byte < (uint64_t)TEST_TWO * TEST_SPAN_TOKENS * row_bytes;
		     byte++)
			equal = equal &&
				rows[byte] == 1u + byte / (TEST_SPAN_TOKENS *
							   row_bytes);
		image_runtime_require(
			equal, "each rank's window holds both images' rows");
		struct ds41f_vision_session record;
		memcpy(&record,
		       arena + plan->vision.rank_metadata[card] +
			       DS41F_VISION_SESSION_METADATA_BYTES,
		       sizeof(record));
		image_runtime_require(record.image_count == TEST_IMAGE_COUNT &&
					      record.spans[1].token_begin ==
						      TEST_SECOND_BEGIN &&
					      record.spans[1].embedding_row ==
						      TEST_SPAN_TOKENS,
				      "each rank holds the session's record");
	}
	uint32_t elsewhere = 0;
	for (uint64_t index = 0; index < test_host_memory_backend_work_count();
	     index++) {
		struct test_host_memory_backend_work work;
		if (!test_host_memory_backend_work_at(index, &work))
			continue;
		/* a launch beside the encoder's card, or a copy into the windows of its card where that is no rank */
		const bool is_apart =
			work.kind == TEST_HOST_MEMORY_BACKEND_LAUNCH ?
				work.card_index != 1u :
				work.card_index >= ranks &&
					work.arena_byte_offset >=
						plan->vision
							.rank_embeddings[1] &&
					work.arena_byte_offset <
						plan->vision.merged.byte_offset;
		elsewhere += is_apart ? 1u : 0u;
	}
	image_runtime_require(
		elsewhere == 0,
		"the encoder launches on its card alone, and only a rank gets rows");
	test_host_memory_backend.staging_free(pattern);
	image_cards_close(&cards);
}

/* The queue of images on a card, as the work log and the setters count it */
#define TEST_IMAGE_QUEUE(card) \
	TEST_HOST_MEMORY_BACKEND_QUEUE(BACKEND_QUEUE_IMAGES, card)
#define TEST_LOOKS 5u /* a mark's answers "not yet" */
#define TEST_QUEUED_IMAGES \
	(TEST_SESSIONS * TEST_IMAGE_COUNT + 1u) /* and a cancelled one's */
#define TEST_LATE_NS 1000000l /* image_queue_failures: past its wait limit */
#define TEST_FAULT_LAUNCH 7u /* one amid an image's layers */
static uint32_t retired_blocks;
static void staging_retired(void *block)
{
	retired_blocks++;
	test_host_memory_backend.staging_free(block);
}
/* The launches since work first, each on the images' queue of that card; UINT32_MAX when one was not */
static uint32_t queue_launches(uint64_t first, uint32_t card)
{
	uint32_t launches = 0;
	for (uint64_t index = first;
	     index < test_host_memory_backend_work_count(); index++) {
		struct test_host_memory_backend_work work;
		if (!test_host_memory_backend_work_at(index, &work))
			return UINT32_MAX;
		if (work.kind == TEST_HOST_MEMORY_BACKEND_LAUNCH &&
		    work.card_index != TEST_IMAGE_QUEUE(card))
			return UINT32_MAX;
		launches += work.kind == TEST_HOST_MEMORY_BACKEND_LAUNCH ? 1u :
									   0u;
	}
	return launches;
}
/* What the encoder leaves on its card for others: the test's, since the launches write nothing here */
static void rows_marked(const struct image_cards *cards, uint32_t value)
{
	const struct linear_range *const merged = &cards->plan->vision.merged;
	struct device_card *const card = cards->driver.cards[1];
	void *pattern = NULL;
	uint64_t ticket = 0;
	bool ready = cards->driver.backend->staging_allocate(
			     merged->byte_count, &pattern) == STATUS_OK;
	if (ready) {
		memset(pattern, (int)value, (size_t)merged->byte_count);
		ready = cards->driver.backend->upload_begin(
				card, merged->byte_offset, pattern,
				merged->byte_count, &ticket) == STATUS_OK &&
			cards->driver.backend->upload_wait(
				card, ticket, TEST_WAIT_NS) == STATUS_OK;
	}
	image_runtime_require(ready, "the encoder's rows are marked");
	cards->driver.backend->staging_free(pattern);
}
/* The value of the rows of an image of a slot */
static uint32_t rows_value(uint32_t slot, uint32_t image)
{
	return 1u + slot * TEST_IMAGE_COUNT + image;
}
/* The slot's window and its record on the first card */
static bool window_holds(const struct image_cards *cards, uint32_t ranks,
			 uint32_t slot)
{
	const struct ds41f_model_vision *const vision = &cards->plan->vision;
	const unsigned char *const arena =
		test_host_memory_backend_arena_of(cards->driver.cards[0]);
	struct ds41f_vision_session record;
	memcpy(&record,
	       arena +
		       (ranks == 0 ? vision->session_metadata.byte_offset :
				     vision->rank_metadata[0]) +
		       (size_t)slot * DS41F_VISION_SESSION_METADATA_BYTES,
	       sizeof(record));
	bool holds = record.image_count == TEST_IMAGE_COUNT &&
		     record.spans[0].token_begin == TEST_FIRST_BEGIN &&
		     record.spans[1].token_begin == TEST_SECOND_BEGIN &&
		     record.spans[0].embedding_row == 0 &&
		     record.spans[1].embedding_row == TEST_SPAN_TOKENS;
	const unsigned char *const rows =
		arena + vision->rank_embeddings[0] +
		slot * vision->session_embedding_stride;
	for (uint64_t byte = 0;
	     byte < TEST_IMAGE_COUNT * vision->merged.byte_count && ranks != 0;
	     byte++)
		holds = holds &&
			rows[byte] ==
				rows_value(
					slot,
					(uint32_t)(byte /
						   vision->merged.byte_count));
	return holds;
}
/* Images on queues of their own, the encoder on the card of the windows (ranks 0) or beside it (1): an image is queued
 * whole with one call and never waited for; until its mark has passed nothing takes its scratch, its staging or its
 * slot, also behind a cancel; then two slots' images go in turn, each window and record whole. */
static void image_queue_turns(const struct chat_images *inputs, uint32_t ranks)
{
	struct image_cards cards;
	image_cards_open(&cards, &test_host_memory_backend, ranks, true);
	struct step_driver *const driver = &cards.driver;
	const uint32_t encoder = ranks == 0 ? 0u : 1u;
	bool finished[TEST_SESSIONS] = { false };
	image_runtime_require(cards.are_open && step_images_queued(driver) &&
				      step_images_idle(driver) &&
				      step_images_none(driver, 0) &&
				      step_images_none(driver, 1),
			      "queues: every slot's record of none written");
	if (!cards.are_open) {
		image_cards_close(&cards);
		return;
	}
	test_host_memory_backend_log_restart();
	image_runtime_require(
		step_images_begin(driver, 0, inputs) == STATUS_OK &&
			test_host_memory_backend_work_count() == 0,
		"queues: a begin queues nothing");
	test_host_memory_backend_set_polls_before_a_mark_passes(
		TEST_IMAGE_QUEUE(encoder), TEST_LOOKS);
	test_host_memory_backend_set_polls_before_a_mark_passes(
		TEST_IMAGE_QUEUE(0), TEST_LOOKS);
	image_runtime_require(
		step_images_advance(driver, 0, 0, &finished[0]) == STATUS_OK &&
			!finished[0] &&
			queue_launches(0, encoder) == TEST_LAUNCHES_PER_IMAGE,
		"queues: one call queues the whole image on the encoder's");
	const uint64_t queued = test_host_memory_backend_work_count();
	image_runtime_require(
		step_images_advance(driver, 0, 0, &finished[0]) ==
				STATUS_BUSY_VALUE &&
			step_images_begin(driver, 1, inputs) == STATUS_OK &&
			step_images_advance(driver, 1, 0, &finished[1]) ==
				STATUS_BUSY_VALUE &&
			!step_images_idle(driver),
		"queues: an image in the air is waited for by nobody");
	step_images_cancel(driver, 0);
	image_runtime_require(
		step_images_begin(driver, 0, inputs) == STATUS_BUSY_VALUE &&
			!step_images_none(driver, 0) &&
			test_host_memory_backend_mark_polls(
				TEST_IMAGE_QUEUE(encoder)) == TEST_LOOKS &&
			test_host_memory_backend_work_count() == queued,
		"queues: a cancelled slot, its record and the scratch wait for the mark");
	image_runtime_require(
		step_images_begin(driver, 0, inputs) == STATUS_OK &&
			step_images_idle(driver) &&
			step_images_end(driver, 0) == TEST_FIRST_BEGIN &&
			test_host_memory_backend_work_count() == queued,
		"queues: behind it the slot begins again, the image dropped");
	uint32_t images = 1u, looks = 0;
	while ((!finished[0] || !finished[1]) && looks < TEST_ADVANCE_LIMIT) {
		const uint32_t slot = looks++ % TEST_SESSIONS;
		if (finished[slot])
			continue;
		if (ranks != 0 && !step_images_idle(driver))
			continue; /* its rows are not marked yet */
		if (ranks != 0)
			rows_marked(
				&cards,
				rows_value(slot,
					   step_images_end(driver, slot) ==
							   TEST_FIRST_BEGIN ?
						   0u :
						   1u));
		const uint64_t before = test_host_memory_backend_work_count();
		const result_status status =
			step_images_advance(driver, slot, 0, &finished[slot]);
		image_runtime_require(status == STATUS_OK ||
					      status == STATUS_BUSY_VALUE,
				      "queues: the slots' images in turn");
		images += queue_launches(before, encoder) != 0 ? 1u : 0u;
		image_runtime_require(
			!finished[slot] || window_holds(&cards, ranks, slot),
			"queues: a finished slot's window and record");
	}
	image_runtime_require(
		finished[0] && finished[1] && images == TEST_QUEUED_IMAGES &&
			queue_launches(0, encoder) ==
				TEST_QUEUED_IMAGES * TEST_LAUNCHES_PER_IMAGE &&
			window_holds(&cards, ranks, 0),
		"queues: every image once, none on a card's own queue");
	test_host_memory_backend_log_restart();
	step_images_cancel(driver, 0);
	image_runtime_require(
		step_images_begin(driver, 0, NULL) == STATUS_OK &&
			step_images_advance(driver, 0, 0, &finished[0]) ==
				STATUS_OK &&
			finished[0] && step_images_none(driver, 0) &&
			test_host_memory_backend_work_count() == 1u,
		"queues: a text request behind images writes its record alone");
	image_cards_close(&cards);
	image_runtime_require(test_host_memory_backend_staging_block_count() ==
				      0,
			      "queues: free releases the staging");
}
/* An image that fails amid its layers, or that passes no mark in time: the driver fails, nothing is queued behind it,
 * and its staging goes back to the backend as one a copy may still read. */
static void image_queue_failures(const struct chat_images *inputs,
				 uint32_t ranks, bool is_late)
{
	struct image_cards cards;
	struct backend_operations backend = test_host_memory_backend;
	backend.staging_retire = staging_retired;
	retired_blocks = 0;
	image_cards_open(&cards, &backend, ranks, true);
	struct step_driver *const driver = &cards.driver;
	const uint32_t encoder = TEST_IMAGE_QUEUE(ranks == 0 ? 0u : 1u);
	const result_status expected = is_late ? STATUS_TIMED_OUT :
						 STATUS_DEVICE_ERROR;
	bool finished = false;
	if (!cards.are_open) {
		image_cards_close(&cards);
		return;
	}
	test_host_memory_backend_set_polls_before_a_mark_passes(
		encoder, is_late ? UINT32_MAX : 0u);
	if (is_late)
		driver->wait_limit_nanoseconds = 1u;
	else
		test_host_memory_backend_fail_launch(encoder,
						     TEST_FAULT_LAUNCH);
	image_runtime_require(
		step_images_begin(driver, 0, inputs) == STATUS_OK &&
			step_images_begin(driver, 1, inputs) == STATUS_OK,
		"queues: two slots before a failure");
	const result_status queued =
		step_images_advance(driver, 0, 0, &finished);
	const uint64_t work = test_host_memory_backend_work_count();
	const struct timespec pause = { .tv_nsec = TEST_LATE_NS };
	image_runtime_require(nanosleep(&pause, NULL) == 0,
			      "queues: time passes behind the image");
	result_status looked = queued;
	for (uint32_t look = 0; look < TEST_LOOKS && looked == STATUS_OK;
	     look++)
		looked = step_images_begin(driver, 1, inputs);
	image_runtime_require(looked == expected && driver->failure == expected,
			      "queues: a look finds the failure");
	step_images_cancel(driver, 0);
	image_runtime_require(
		step_images_begin(driver, 0, inputs) == expected &&
			step_images_advance(driver, 1, 0, &finished) ==
				expected &&
			!finished && !step_images_none(driver, 0) &&
			step_images_idle(driver) &&
			test_host_memory_backend_work_count() == work,
		"queues: nothing is queued behind a failure");
	image_cards_close(&cards);
	image_runtime_require(
		retired_blocks == (is_late ? 0u : 1u) &&
			test_host_memory_backend_staging_block_count() == 0,
		"queues: a failed queue's staging is retired");
}
/* What attach refuses or gives back whole, and a free with an image queued */
static void image_queue_ends(const struct chat_images *inputs)
{
	struct image_cards cards;
	struct backend_operations backend = test_host_memory_backend;
	backend.queue_open = NULL;
	image_cards_open(&cards, &test_host_memory_backend, 1u, false);
	step_images_free(&cards.driver, false);
	cards.driver.backend = &backend;
	image_runtime_require(step_images_attach_queued(
				      &cards.driver, &ds41f_encoder_operations,
				      (const void *)cards.plan,
				      ARITHMETIC_CLASS_SM_80) ==
					      STATUS_UNSUPPORTED &&
				      !step_images_queued(&cards.driver),
			      "queues: a backend without them is refused");
	cards.driver.backend = &test_host_memory_backend;
	test_host_memory_backend_fail_staging_allocation(1);
	image_runtime_require(
		step_images_attach_queued(
			&cards.driver, &ds41f_encoder_operations,
			(const void *)cards.plan,
			ARITHMETIC_CLASS_SM_80) == STATUS_OUT_OF_MEMORY &&
			!step_images_supported(&cards.driver) &&
			test_host_memory_backend_open_card_count() ==
				TEST_RANKS,
		"queues: a failed attach closes them");
	bool finished = false;
	image_runtime_require(
		step_images_attach_queued(
			&cards.driver, &ds41f_encoder_operations,
			(const void *)cards.plan,
			ARITHMETIC_CLASS_SM_80) == STATUS_OK &&
			step_images_begin(&cards.driver, 0, inputs) ==
				STATUS_OK &&
			step_images_advance(&cards.driver, 0, 0, &finished) ==
				STATUS_OK &&
			!finished,
		"queues: an image queued before a free");
	image_cards_close(&cards);
	image_runtime_require(test_host_memory_backend_staging_block_count() ==
				      0,
			      "queues: a free waits for it");
}

int main(void)
{
	struct ds41f_plan *const plan = calloc(1, sizeof(*plan));
	if (plan == NULL)
		return EXIT_FAILURE;
	session_record_cases();
	struct execution_program program = {
		.limits = { .session_capacity = TEST_SESSIONS,
			    .context_token_limit = TEST_CONTEXT,
			    .row_capacity = 1 },
		.card_count = 1,
		.row_count = 1
	};
	const struct execution_program *programs[] = { &program };
	struct step_driver driver = { .backend = &test_host_memory_backend,
				      .model = test_step_model_numbers,
				      .programs = programs,
				      .wait_limit_nanoseconds = TEST_WAIT_NS };
	bool finished = false;
	result_status status =
		step_images_attach(&driver, &ds41f_encoder_operations,
				   (const void *)plan, ARITHMETIC_CLASS_SM_80);
	image_runtime_require(status == STATUS_OK &&
				      !step_images_supported(&driver),
			      "absent tower attach no-op");
	status = step_images_advance(&driver, 0, 0, &finished);
	image_runtime_require(status == STATUS_OK && finished,
			      "absent tower advance no-op");
	status = step_images_begin(&driver, 0, NULL);
	image_runtime_require(status == STATUS_OK &&
				      step_images_none(&driver, 0),
			      "absent tower text begin");
	uint8_t original = 0;
	uint16_t patches[DS41F_IMAGE_PATCH_ELEMENTS];
	for (uint32_t index = 0; index < DS41F_IMAGE_PATCH_ELEMENTS; ++index)
		patches[index] = (uint16_t)(TEST_BFLOAT_VALUE + index);
	const struct chat_images inputs =
		image_runtime_inputs(&original, patches);
	status = step_images_begin(&driver, 0, &inputs);
	image_runtime_require(status == STATUS_INVALID_ARGUMENT,
			      "absent tower refuses images");
	image_runtime_require(!step_image_position(NULL, 0, 0),
			      "null driver is not an image");
	if (!image_runtime_plan(plan)) {
		free(plan);
		return EXIT_FAILURE;
	}
	test_host_memory_backend_reset(1, TEST_ARENA_BYTES);
	test_host_memory_backend_set_arithmetic_class(0,
						      ARITHMETIC_CLASS_SM_80);
	status = test_host_memory_backend.card_open(0, TEST_ARENA_BYTES,
						    &driver.cards[0]);
	image_runtime_require(status == STATUS_OK, "open host-memory arena");
	if (status != STATUS_OK) {
		free(plan);
		return EXIT_FAILURE;
	}
	test_host_memory_backend_fail_staging_allocation(1);
	status = step_images_attach(&driver, &ds41f_encoder_operations,
				    (const void *)plan, ARITHMETIC_CLASS_SM_80);
	image_runtime_require(
		status == STATUS_OUT_OF_MEMORY &&
			!step_images_supported(&driver) &&
			test_host_memory_backend_staging_block_count() == 0,
		"failed attach owns no staging");
	status = step_images_attach(&driver, &ds41f_encoder_operations,
				    (const void *)plan, ARITHMETIC_CLASS_SM_80);
	image_runtime_require(status == STATUS_OK &&
				      step_images_supported(&driver),
			      "attach official tower");
	if (status != STATUS_OK)
		goto cleanup;
	status = step_images_attach(&driver, &ds41f_encoder_operations,
				    (const void *)plan, ARITHMETIC_CLASS_SM_80);
	image_runtime_require(status == STATUS_INVALID_ARGUMENT,
			      "duplicate attach refused");
	step_images_free(&driver, false);
	plan->limits.session_capacity = TEST_WIDE_SESSIONS;
	status = step_images_attach(&driver, &ds41f_encoder_operations,
				    (const void *)plan, ARITHMETIC_CLASS_SM_80);
	step_images_cancel(&driver, TEST_WIDE_SESSIONS - 1u);
	step_images_cancel(&driver, TEST_WIDE_SESSIONS);
	image_runtime_require(
		status == STATUS_OK &&
			!step_image_position(&driver, TEST_WIDE_SESSIONS - 1u,
					     TEST_FIRST_BEGIN) &&
			!step_image_position(&driver, TEST_WIDE_SESSIONS,
					     TEST_FIRST_BEGIN),
		"a plan of 64 slots attaches with its own slot table");
	step_images_free(&driver, false);
	plan->limits.session_capacity = SERVING_SLOTS_MOST + 1u;
	image_runtime_require(step_images_attach(&driver,
						 &ds41f_encoder_operations,
						 (const void *)plan,
						 ARITHMETIC_CLASS_SM_80) ==
				      STATUS_INVALID_ARGUMENT,
			      "more slots than SERVING_SLOTS_MOST refused");
	plan->limits.session_capacity = TEST_SESSIONS;
	status = step_images_attach(&driver, &ds41f_encoder_operations,
				    (const void *)plan, ARITHMETIC_CLASS_SM_80);
	image_runtime_require(status == STATUS_OK, "attach again at 2 slots");
	status = step_images_begin(&driver, 0, &inputs);
	image_runtime_require(status == STATUS_OK, "begin first image request");
	image_runtime_preflight(&driver, &inputs);
	status = step_images_begin(&driver, 1, &inputs);
	image_runtime_require(status == STATUS_OK,
			      "begin second image request");
	for (uint32_t position = 0; position < TEST_CONTEXT; ++position) {
		const bool expected =
			(position >= TEST_FIRST_BEGIN &&
			 position < TEST_FIRST_BEGIN + TEST_SPAN_TOKENS) ||
			(position >= TEST_SECOND_BEGIN &&
			 position < TEST_SECOND_BEGIN + TEST_SPAN_TOKENS);
		image_runtime_require(step_image_position(&driver, 0,
							  position) == expected,
				      "exact typed span masks");
	}
	image_runtime_typed_rows(&driver, 0, false);
	image_runtime_run(&driver, plan, &inputs);
	image_runtime_typed_rows(&driver, 1, true);
	image_runtime_require(
		!step_images_none(&driver, 0) &&
			step_image_position(&driver, 0, TEST_FIRST_BEGIN),
		"a text request behind images clears their record");
	status = step_images_begin(&driver, 0, NULL);
	image_runtime_require(status == STATUS_OK &&
				      !step_image_position(&driver, 0,
							   TEST_FIRST_BEGIN),
			      "new text request clears old image mask");
	finished = false;
	status = step_images_advance(&driver, 0, 0, &finished);
	image_runtime_require(status == STATUS_OK && finished,
			      "text request finishes without encoder");
	const uint64_t text_work = test_host_memory_backend_work_count();
	image_runtime_require(
		step_images_none(&driver, 0) &&
			!step_image_position(&driver, 0, TEST_FIRST_BEGIN) &&
			!step_images_none(&driver, TEST_SESSIONS) &&
			test_host_memory_backend_work_count() == text_work,
		"a text request behind a text request writes nothing");
	image_runtime_window(&driver, plan, &original, patches);
	finished = false;
	status = step_images_advance(&driver, TEST_SESSIONS, 0, &finished);
	image_runtime_require(status == STATUS_INVALID_ARGUMENT && !finished,
			      "invalid slot leaves scalar untouched");
	test_host_memory_backend_fail_upload(0, driver.last_ticket[0] + 1u);
	status = step_images_begin(&driver, 0, &inputs);
	image_runtime_require(status == STATUS_DEVICE_ERROR &&
				      driver.failure == STATUS_DEVICE_ERROR,
			      "failed metadata upload poisons image admission");
	const uint64_t failed_work = test_host_memory_backend_work_count();
	finished = false;
	image_runtime_require(
		!step_images_none(&driver, 0) &&
			step_images_begin(&driver, 0, &inputs) ==
				STATUS_DEVICE_ERROR &&
			step_images_advance(&driver, 0, 0, &finished) ==
				STATUS_DEVICE_ERROR &&
			!finished &&
			test_host_memory_backend_work_count() == failed_work,
		"poisoned image work never reuses staging or changes the output");
	/* Closing this host-memory card retires its failed copy before staging is released. */
	test_host_memory_backend.card_close(driver.cards[0], TEST_WAIT_NS);
	driver.cards[0] = NULL;
cleanup:
	step_images_free(&driver, false);
	image_runtime_require(
		!step_images_supported(&driver) &&
			test_host_memory_backend_staging_block_count() == 0,
		"free releases fixed staging");
	if (driver.cards[0] != NULL) {
		test_host_memory_backend.card_close(driver.cards[0],
						    TEST_WAIT_NS);
	}
	image_runtime_require(test_host_memory_backend_open_card_count() == 0,
			      "host arena closed");
	free(plan);
	image_runtime_ranks(&inputs, TEST_RANKS);
	image_runtime_ranks(&inputs, 1u);
	for (uint32_t ranks = 0; ranks <= 1u; ranks++) {
		image_queue_turns(&inputs, ranks);
		image_queue_failures(&inputs, ranks, false);
		image_queue_failures(&inputs, ranks, true);
	}
	image_queue_ends(&inputs);
	(void)printf("step_images_test: %u failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
