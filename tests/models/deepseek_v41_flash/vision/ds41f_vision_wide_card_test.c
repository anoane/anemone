/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_vision_wide_card_test.c: the wide vision kernels against the narrow ones on the one card it sees, under
 * gpu_run.sh: one layer and the projector at the official widths, every value invented, at grids on both sides of the
 * blocks' edges and of the products' partitions. Both plans start from the same bytes; the output and every
 * intermediate array of the scratch, with what lies between them, must be the same. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "engine/backend/backend_seam.h"
#include "engine/backend/fill_records.h"
#include "engine/program/step_records.h"
#include "models/deepseek_v41_flash/vision/ds41f_vision.h"

#define WIDE_DEADLINE_SECONDS 120u
#define WIDE_WAIT_NANOSECONDS 30000000000ull
#define WIDE_STAGING_BYTES 16777216ull
#define WIDE_GRID_COUNT (sizeof(grids) / sizeof(grids[0]))
#define WIDE_FILL_WORD 0x5A5A5A5Au
#define WIDE_RANDOM_MULTIPLIER 0x5DEECE66Dull /* a 48-bit linear congruence */
#define WIDE_RANDOM_INCREMENT 11u
#define WIDE_RANDOM_SHIFT 33u
#define WIDE_SIGN_BIT 0x8000u
#define WIDE_MANTISSA_BITS 0x7Fu
#define WIDE_EXPONENT_SHIFT 7u
#define WIDE_EXPONENTS 4u /* magnitudes from 2^-6 to 2^-2 */
#define WIDE_LEAST_EXPONENT 121u
#define WIDE_SIGN_SHIFT 16u
#define WIDE_EXPONENT_RANDOM_SHIFT 8u
#define WIDE_PLANS 2u /* narrow, then wide */
#define WIDE_SIDES 2u /* a grid's height and width */

static const struct backend_operations *const backend = &backend_cuda_value;
static const uint32_t grids[][WIDE_SIDES] = {
	{ 1, 1 },   { 8, 16 },	{ 3, 43 },  { 33, 31 }, { 39, 39 },
	{ 51, 53 }, { 80, 80 }, { 93, 93 }, { 42, 216 }
};

struct wide_arena {
	struct ds41f_vision_weights weights;
	struct linear_range patches, output, scratch;
	uint64_t byte_count;
};

static struct linear_range range_added(uint64_t *end, uint64_t values)
{
	const struct linear_range range = {
		.byte_offset = *end,
		.byte_count = values * DS41F_VISION_BFLOAT16_BYTES
	};
	*end += (range.byte_count + DS41F_VISION_ALIGNMENT - 1u) /
		DS41F_VISION_ALIGNMENT * DS41F_VISION_ALIGNMENT;
	return range;
}

static struct ds41f_vision_config wide_config(void)
{
	struct ds41f_vision_config config = ds41f_vision_official_config();
	config.layer_count = 1;
	return config;
}

/* Weights, patches, the output and the scratch of the largest grid */
static bool arena_planned(struct wide_arena *arena)
{
	const struct ds41f_vision_config config = wide_config();
	const uint64_t width = config.width, language = config.language_width;
	const uint64_t patch = (uint64_t)DS41F_VISION_CHANNELS *
			       config.patch_size * config.patch_size;
	const uint64_t gates = (uint64_t)DS41F_VISION_GATE_COMPONENTS *
			       config.intermediate_width;
	const uint64_t unfolded =
		width * config.downsample_ratio * config.downsample_ratio;
	struct ds41f_vision_weights *const weights = &arena->weights;
	struct ds41f_vision_layer_weights *const layer = &weights->layers[0];
	uint64_t end = 0;
	weights->patch = range_added(&end, width * patch);
	weights->patch_bias = range_added(&end, width);
	layer->norm1 = range_added(&end, width);
	layer->qkv =
		range_added(&end, DS41F_VISION_QKV_COMPONENTS * width * width);
	layer->qkv_bias =
		range_added(&end, DS41F_VISION_QKV_COMPONENTS * width);
	layer->attention_output = range_added(&end, width * width);
	layer->attention_output_bias = range_added(&end, width);
	layer->norm2 = range_added(&end, width);
	layer->gate_up = range_added(&end, gates * width);
	layer->down = range_added(&end, width * config.intermediate_width);
	weights->final_norm = range_added(&end, width);
	weights->projector1 = range_added(&end, language * unfolded);
	weights->projector1_bias = range_added(&end, language);
	weights->projector2 = range_added(&end, language * language);
	weights->projector2_bias = range_added(&end, language);
	weights->image_start = range_added(&end, language);
	weights->image_newline = range_added(&end, language);
	weights->image_end = range_added(&end, language);
	arena->patches =
		range_added(&end, DS41F_VISION_MAXIMUM_PATCHES * patch);
	arena->output =
		range_added(&end, DS41F_VISION_MAXIMUM_TOKENS * language);
	uint64_t scratch_bytes = 0;
	for (uint32_t grid = 0; grid < WIDE_GRID_COUNT; grid++) {
		struct ds41f_vision_scratch scratch;
		if (ds41f_vision_scratch_plan(&config, grids[grid][0],
					      grids[grid][1], end,
					      &scratch) != STATUS_OK)
			return false;
		scratch_bytes = scratch.byte_count > scratch_bytes ?
					scratch.byte_count :
					scratch_bytes;
	}
	arena->scratch = (struct linear_range){ .byte_offset = end,
						.byte_count = scratch_bytes };
	arena->byte_count = end + scratch_bytes;
	return true;
}

/* Values of either sign, their exponents and mantissas drawn alike, up to end */
static bool values_uploaded(struct device_card *card, uint16_t *staging,
			    uint64_t end)
{
	uint64_t state = 1;
	for (uint64_t offset = 0; offset < end; offset += WIDE_STAGING_BYTES) {
		const uint64_t bytes = end - offset < WIDE_STAGING_BYTES ?
					       end - offset :
					       WIDE_STAGING_BYTES;
		for (uint64_t index = 0; index < bytes / sizeof(*staging);
		     index++) {
			state = state * WIDE_RANDOM_MULTIPLIER +
				WIDE_RANDOM_INCREMENT;
			const uint32_t drawn =
				(uint32_t)(state >> WIDE_RANDOM_SHIFT);
			staging[index] =
				(uint16_t)((drawn >> WIDE_SIGN_SHIFT &
					    WIDE_SIGN_BIT) |
					   (WIDE_LEAST_EXPONENT +
					    (drawn >>
					     WIDE_EXPONENT_RANDOM_SHIFT) %
						    WIDE_EXPONENTS)
						   << WIDE_EXPONENT_SHIFT |
					   (drawn & WIDE_MANTISSA_BITS));
		}
		uint64_t ticket = 0;
		if (backend->upload_begin(card, offset, staging, bytes,
					  &ticket) != STATUS_OK ||
		    backend->upload_wait(card, ticket, WIDE_WAIT_NANOSECONDS) !=
			    STATUS_OK)
			return false;
	}
	return true;
}

static bool launches_run(struct device_card *card,
			 const struct kernel_launch *launches, uint32_t count)
{
	return backend->launch_run(card, launches, count) == STATUS_OK &&
	       backend->launch_wait(card, WIDE_WAIT_NANOSECONDS) == STATUS_OK;
}

/* One grid by both plans: the digests of what each wrote, over an output and a scratch filled alike before it */
static bool grid_same(struct device_card *card, const struct wide_arena *arena,
		      struct ds41f_vision_kernels kernels, uint32_t fill_kernel,
		      const uint32_t grid[WIDE_SIDES])
{
	const struct ds41f_vision_config config = wide_config();
	const struct ds41f_vision_description description = {
		.config = config,
		.weights = &arena->weights,
		.patches = arena->patches,
		.output = arena->output,
		.scratch = arena->scratch,
		.grid_height = grid[0],
		.grid_width = grid[1]
	};
	const uint64_t written = arena->byte_count - arena->output.byte_offset;
	const struct fill_record record = { arena->output.byte_offset,
					    written / FILL_WORD_BYTES,
					    WIDE_FILL_WORD, 0 };
	struct kernel_launch fill = {
		.kernel = fill_kernel,
		.grid = { FILL_MOST_BLOCKS, 1, 1 },
		.block = { FILL_THREADS_PER_BLOCK_VALUE, 1, 1 },
		.argument_byte_count = FILL_RECORD_BYTES
	};
	memcpy(fill.argument, &record, sizeof(record));
	uint64_t digests[WIDE_PLANS] = { 0 };
	uint32_t wide_passes = 0;
	for (uint32_t plan = 0; plan < WIDE_PLANS; plan++) {
		struct kernel_launch launches[DS41F_VISION_MAXIMUM_LAUNCHES];
		uint32_t count = 0;
		kernels.is_narrow = plan == 0;
		if (ds41f_vision_prepare(&description, arena->byte_count,
					 &kernels, launches,
					 DS41F_VISION_MAXIMUM_LAUNCHES,
					 &count) != STATUS_OK ||
		    !launches_run(card, &fill, 1) ||
		    !launches_run(card, launches, count) ||
		    backend->digest(card, arena->output.byte_offset, written,
				    WIDE_WAIT_NANOSECONDS,
				    &digests[plan]) != STATUS_OK)
			return false;
		for (uint32_t pass = 0; plan != 0 && pass < count; pass++)
			wide_passes +=
				launches[pass].dynamic_shared_byte_count != 0 ?
					1u :
					0u;
	}
	const bool is_same = digests[0] == digests[1] && wide_passes != 0;
	(void)printf("vision wide grid=%ux%u wide_passes=%u %s\n", grid[0],
		     grid[1], wide_passes, is_same ? "same" : "DIFFERENT");
	return is_same;
}

int main(void)
{
	const char *const guarded = getenv("UNDER_GPU_RUN");
	if (guarded == NULL || strcmp(guarded, "1") != 0) {
		(void)puts("vision wide card test requires gpu_run.sh");
		return EXIT_FAILURE;
	}
	(void)alarm(WIDE_DEADLINE_SECONDS);
	struct wide_arena arena;
	memset(&arena, 0, sizeof(arena));
	uint32_t count = 0, fill_kernel = 0;
	struct card_description_record card_description;
	struct device_card *card = NULL;
	void *staging = NULL;
	struct ds41f_vision_kernels kernels = { 0 };
	bool passed =
		arena_planned(&arena) &&
		backend->card_count(&count) == STATUS_OK && count == 1 &&
		backend->card_describe(0, &card_description) == STATUS_OK &&
		backend->card_open(0, arena.byte_count, &card) == STATUS_OK &&
		backend->staging_allocate(WIDE_STAGING_BYTES, &staging) ==
			STATUS_OK &&
		ds41f_vision_kernels_prepare(
			backend, card,
			card_description.arithmetic_class ==
					ARITHMETIC_CLASS_SM_120 ?
				ARITHMETIC_CLASS_SM_120_NATIVE :
				card_description.arithmetic_class,
			&kernels) == STATUS_OK &&
		backend->kernel_prepare(card, KERNEL_FILE_FILL,
					KERNEL_FILL_WORDS, FILL_RECORD_BYTES,
					&fill_kernel) == STATUS_OK &&
		values_uploaded(card, staging, arena.output.byte_offset);
	uint64_t before = 0, after = 0;
	passed = passed &&
		 backend->digest(card, 0, arena.output.byte_offset,
				 WIDE_WAIT_NANOSECONDS, &before) == STATUS_OK;
	for (uint32_t grid = 0; grid < WIDE_GRID_COUNT && passed; grid++)
		passed = grid_same(card, &arena, kernels, fill_kernel,
				   grids[grid]);
	passed = passed &&
		 backend->digest(card, 0, arena.output.byte_offset,
				 WIDE_WAIT_NANOSECONDS, &after) == STATUS_OK &&
		 before == after;
	if (card != NULL)
		backend->card_close(card, WIDE_WAIT_NANOSECONDS);
	if (staging != NULL)
		backend->staging_free(staging);
	(void)printf("vision wide kernels against the narrow ones: %s\n",
		     passed ? "passed" : "failed");
	return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
