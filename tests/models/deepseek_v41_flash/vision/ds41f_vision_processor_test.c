/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* DeepSeek-V4.1-Flash's image processor: its grid's cases always run. An optional official fixture stream
 * compares decoder RGB, resize planning and every BF16 patch word independently. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "engine/input/image/image.h"
#include "models/deepseek_v41_flash/vision/ds41f_vision_processor.h"

#define TEST_PAIR 2u
#define TEST_TRIPLE 3u
#define TEST_QUAD 4u
#define TEST_BYTE_BITS 8u
#define TEST_WORD_BITS 16u
#define TEST_TOP_SHIFT 24u
#define TEST_GOLDEN_NAME_BYTES 64u
#define TEST_GOLDEN_FIELDS 8u
#define TEST_GOLDEN_SIGNATURE_BYTES 8u
#define TEST_GOLDEN_MAX_BYTES (512u * 1024u * 1024u)
#define TEST_GOLDEN_MAX_CASES 256u
#define TEST_GOLDEN_ENCODED_FIELD 0u
#define TEST_GOLDEN_WIDTH_FIELD 1u
#define TEST_GOLDEN_HEIGHT_FIELD 2u
#define TEST_GOLDEN_VIT_HEIGHT_FIELD 3u
#define TEST_GOLDEN_VIT_WIDTH_FIELD 4u
#define TEST_GOLDEN_LLM_HEIGHT_FIELD 5u
#define TEST_GOLDEN_LLM_WIDTH_FIELD 6u
#define TEST_GOLDEN_ELEMENTS_FIELD 7u
#define TEST_BAD_WIDTH 32769u
#define TEST_MIN_GRID 39u
#define TEST_MIN_TOKENS 184u
#define TEST_LOW_HEIGHT 300u
#define TEST_WIDE 2048u
#define TEST_HALF_SAMPLES 127.5f

static unsigned failures;
static void image_test_require(bool condition, const char *case_name)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: image %s\n", case_name);
		++failures;
	}
}
static bool image_test_prepared(uint32_t width, uint32_t height,
				const struct image_plan *plan)
{
	const size_t bytes = (size_t)width * height * DS41F_IMAGE_CHANNELS;
	struct image_rgb image = { malloc(bytes), width, height };
	uint16_t *const patches =
		malloc(plan->patch_elements * sizeof(*patches));
	bool prepared = false;
	if (image.pixels != NULL && patches != NULL) {
		memset(image.pixels, IMAGE_BACKGROUND, bytes);
		prepared = ds41f_image_preprocess(&image, plan, patches,
						  plan->patch_elements) ==
			   STATUS_OK;
		const uint16_t shown = resize_bfloat16(
			(float)IMAGE_BACKGROUND / TEST_HALF_SAMPLES - 1.0f);
		bool found = false;
		for (size_t index = 0; index < plan->patch_elements; ++index)
			found = found || patches[index] == shown;
		prepared = prepared && found;
	}
	free(image.pixels);
	free(patches);
	return prepared;
}
struct limit_case {
	uint32_t width, height;
	struct image_limits limits;
	uint32_t vit_width, vit_height, llm_width, llm_height, tokens;
};
/* Grids of the official plan_image_grid with vision_max_n_token at most_tokens; under a side limit, of the size the
 * serving recipe's limit_image_mat gives it first */
static void image_test_limits(void)
{
	static const struct limit_case cases[] = {
		{ 1920, 1080, { 0, 0 }, 122, 69, 41, 23, 968 },
		{ 4096, 4096, { 0, 1024 }, 93, 93, 31, 31, 994 },
		{ 16384, 2, { 0, 1024 }, 3063, 3, 1021, 1, 1024 },
		{ 1920, 1080, { 512, 1024 }, 52, 30, 18, 10, 192 },
		{ 4096, 4096, { 512, 1024 }, 39, 39, 13, 13, 184 },
		{ 1080, 2400, { 512, 1024 }, 26, 58, 9, 20, 202 },
		{ 16384, 2, { 512, 1024 }, 880, 2, 294, 1, 297 },
		{ 3, 16384, { 512, 1024 }, 2, 880, 1, 294, 590 },
		{ 1920, 1080, { 0, 256 }, 58, 33, 20, 11, 233 },
		{ 4096, 4096, { 0, 64 }, 21, 21, 7, 7, 58 },
		{ 16384, 2, { 0, 64 }, 183, 3, 61, 1, 64 },
		{ 2, 16384, { 0, 64 }, 3, 93, 1, 31, 64 },
		{ 1920, 1080, { 512, 100 }, 36, 20, 12, 7, 93 }
	};
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     ++index) {
		struct image_plan plan = { 0 };
		const result_status status = ds41f_image_grid(
			cases[index].width, cases[index].height,
			cases[index].limits, &plan);
		image_test_require(
			status == STATUS_OK &&
				plan.vit_width == cases[index].vit_width &&
				plan.vit_height == cases[index].vit_height &&
				plan.llm_width == cases[index].llm_width &&
				plan.llm_height == cases[index].llm_height &&
				plan.token_count == cases[index].tokens,
			"grid under its limits");
		if (status == STATUS_OK)
			image_test_require(
				image_test_prepared(cases[index].width,
						    cases[index].height, &plan),
				"patches under its limits");
	}
	/* a side at the limit is not reduced: the same grid with and without it */
	struct image_plan plain = { 0 }, low = { 0 };
	image_test_require(
		ds41f_image_grid(IMAGE_LOW_DETAIL_SIDE, TEST_LOW_HEIGHT,
				 (struct image_limits){ 0 },
				 &plain) == STATUS_OK &&
			ds41f_image_grid(IMAGE_LOW_DETAIL_SIDE, TEST_LOW_HEIGHT,
					 (struct image_limits){
						 IMAGE_LOW_DETAIL_SIDE, 0 },
					 &low) == STATUS_OK &&
			plain.width == low.width && plain.height == low.height,
		"a small image is the same at low detail");
	/* a plan is prepared under the limits it was made with */
	image_test_require(ds41f_image_grid(TEST_WIDE, TEST_LOW_HEIGHT,
					    (struct image_limits){ 0 },
					    &plain) == STATUS_OK,
			   "a wide image's plan");
	plain.limits.most_side = IMAGE_LOW_DETAIL_SIDE;
	image_test_require(!image_test_prepared(TEST_WIDE, TEST_LOW_HEIGHT,
						&plain),
			   "a plan of other limits is refused");
	image_test_require(
		ds41f_image_grid(
			1, 1,
			(struct image_limits){ 0, IMAGE_LEAST_TOKENS - 1u },
			&plain) == STATUS_INVALID_ARGUMENT,
		"a cap under IMAGE_LEAST_TOKENS");
}
static void image_test_grid(void)
{
	result_status status;
	struct image_plan plan;
	status = ds41f_image_grid(1, 1, (struct image_limits){ 0 }, &plan);
	image_test_require(status == STATUS_OK &&
				   plan.vit_height == TEST_MIN_GRID &&
				   plan.vit_width == TEST_MIN_GRID &&
				   plan.token_count == TEST_MIN_TOKENS,
			   "minimum grid");
	status = ds41f_image_grid(TEST_BAD_WIDTH, 1, (struct image_limits){ 0 },
				  &plan);
	image_test_require(status == STATUS_INVALID_ARGUMENT,
			   "plan dimension bound");
}
static bool image_test_read(FILE *file, void *data, size_t bytes)
{
	if (bytes == 0)
		return true;
	if (ferror(file) || feof(file))
		return false;
	return fread(data, 1, bytes, file) == bytes;
}
static uint32_t image_test_le32(const uint8_t *bytes)
{
	return bytes[0] | ((uint32_t)bytes[1] << TEST_BYTE_BITS) |
	       ((uint32_t)bytes[TEST_PAIR] << TEST_WORD_BITS) |
	       ((uint32_t)bytes[TEST_TRIPLE] << TEST_TOP_SHIFT);
}
static bool image_test_golden_case(FILE *file)
{
	char name[TEST_GOLDEN_NAME_BYTES + 1u] = { 0 };
	uint8_t fields[TEST_GOLDEN_FIELDS * TEST_QUAD];
	if (!image_test_read(file, name, TEST_GOLDEN_NAME_BYTES) ||
	    !image_test_read(file, fields, sizeof(fields)))
		return false;
	uint32_t values[TEST_GOLDEN_FIELDS];
	for (unsigned index = 0; index < TEST_GOLDEN_FIELDS; ++index)
		values[index] =
			image_test_le32(fields + (size_t)index * TEST_QUAD);
	size_t encoded_bytes = values[TEST_GOLDEN_ENCODED_FIELD];
	uint32_t width = values[TEST_GOLDEN_WIDTH_FIELD],
		 height = values[TEST_GOLDEN_HEIGHT_FIELD];
	size_t patch_elements = values[TEST_GOLDEN_ELEMENTS_FIELD];
	if (encoded_bytes > IMAGE_MAX_BYTES || width == 0 || height == 0 ||
	    width > IMAGE_MAX_DIMENSION || height > IMAGE_MAX_DIMENSION ||
	    (uint64_t)width * height > IMAGE_MAX_PIXELS ||
	    patch_elements > (size_t)DS41F_IMAGE_MAX_PATCHES *
				     DS41F_IMAGE_PATCH_ELEMENTS)
		return false;
	size_t rgb_bytes = (size_t)width * height * DS41F_IMAGE_CHANNELS;
	uint8_t *encoded = malloc(encoded_bytes), *rgb = malloc(rgb_bytes);
	uint16_t *golden = malloc(patch_elements * sizeof(*golden));
	uint16_t *patches = malloc(patch_elements * sizeof(*patches));
	struct image_rgb decoded = { 0 };
	bool success = false;
	if (encoded == NULL || rgb == NULL || golden == NULL || patches == NULL)
		goto cleanup;
	if (!image_test_read(file, encoded, encoded_bytes) ||
	    !image_test_read(file, rgb, rgb_bytes) ||
	    !image_test_read(file, golden, patch_elements * sizeof(*golden)))
		goto cleanup;
	struct image_plan plan;
	result_status status = ds41f_image_grid(
		width, height, (struct image_limits){ 0 }, &plan);
	if (status != STATUS_OK ||
	    plan.vit_height != values[TEST_GOLDEN_VIT_HEIGHT_FIELD] ||
	    plan.vit_width != values[TEST_GOLDEN_VIT_WIDTH_FIELD] ||
	    plan.llm_height != values[TEST_GOLDEN_LLM_HEIGHT_FIELD] ||
	    plan.llm_width != values[TEST_GOLDEN_LLM_WIDTH_FIELD] ||
	    plan.patch_elements != patch_elements)
		goto cleanup;
	status = image_decode(encoded, encoded_bytes, &decoded);
	if (status != STATUS_OK || decoded.width != width ||
	    decoded.height != height)
		goto cleanup;
	size_t rgb_differences = 0, maximum_difference = 0;
	for (size_t offset = 0; offset < rgb_bytes; ++offset) {
		int difference = abs((int)decoded.pixels[offset] - rgb[offset]);
		if (difference != 0)
			++rgb_differences;
		if ((size_t)difference > maximum_difference)
			maximum_difference = (size_t)difference;
	}
	struct image_rgb reference_rgb = { .pixels = rgb,
					   .width = width,
					   .height = height };
	status = ds41f_image_preprocess(&reference_rgb, &plan, patches,
					patch_elements);
	if (status != STATUS_OK)
		goto cleanup;
	size_t preprocess_differences = 0;
	for (size_t offset = 0; offset < patch_elements; ++offset)
		if (patches[offset] != golden[offset])
			++preprocess_differences;
	status = ds41f_image_preprocess(&decoded, &plan, patches,
					patch_elements);
	if (status != STATUS_OK)
		goto cleanup;
	size_t end_to_end_differences = 0;
	for (size_t offset = 0; offset < patch_elements; ++offset)
		if (patches[offset] != golden[offset])
			++end_to_end_differences;
	(void)printf(
		"image fixture %s RGB %zu max %zu preprocess %zu end_to_end %zu\n",
		name, rgb_differences, maximum_difference,
		preprocess_differences, end_to_end_differences);
	success = rgb_differences == 0 && preprocess_differences == 0 &&
		  end_to_end_differences == 0;
cleanup:
	if (!success)
		(void)fprintf(stderr, "FAILED: image fixture %s\n", name);
	image_rgb_destroy(&decoded);
	free(encoded);
	free(rgb);
	free(golden);
	free(patches);
	return success;
}
static void image_test_golden(const char *path)
{
	FILE *file = fopen(path, "rb");
	if (file == NULL) {
		image_test_require(false, "open golden");
		return;
	}
	uint8_t header[TEST_GOLDEN_SIGNATURE_BYTES + TEST_QUAD];
	bool valid = image_test_read(file, header, sizeof(header)) &&
		     memcmp(header, "ANIMG001", TEST_GOLDEN_SIGNATURE_BYTES) ==
			     0;
	uint32_t cases =
		valid ? image_test_le32(header + TEST_GOLDEN_SIGNATURE_BYTES) :
			0;
	if (!valid || cases == 0 || cases > TEST_GOLDEN_MAX_CASES)
		image_test_require(false, "golden header");
	else {
		bool compared = true;
		for (uint32_t index = 0; index < cases; ++index) {
			if (!image_test_golden_case(file)) {
				image_test_require(false, "golden case");
				compared = false;
				break;
			}
		}
		if (compared)
			image_test_require(fgetc(file) == EOF && !ferror(file),
					   "golden consumed exactly");
	}
	image_test_require(fclose(file) == 0, "close golden");
}
int main(int argument_count, char **arguments)
{
	image_test_grid();
	image_test_limits();
	if (argument_count == (int)TEST_PAIR)
		image_test_golden(arguments[1]);
	else
		image_test_require(
			argument_count == 1,
			"usage: ds41f_vision_processor_test [golden stream]");
	(void)printf("ds41f_vision_processor_test: %u failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
