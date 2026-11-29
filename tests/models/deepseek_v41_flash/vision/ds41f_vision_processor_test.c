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

static unsigned failures;
static void image_test_require(bool condition, const char *case_name)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: image %s\n", case_name);
		++failures;
	}
}
static void image_test_grid(void)
{
	result_status status;
	struct image_plan plan;
	status = ds41f_image_grid(1, 1, &plan);
	image_test_require(status == STATUS_OK &&
				   plan.vit_height == TEST_MIN_GRID &&
				   plan.vit_width == TEST_MIN_GRID &&
				   plan.token_count == TEST_MIN_TOKENS,
			   "minimum grid");
	status = ds41f_image_grid(TEST_BAD_WIDTH, 1, &plan);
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
	result_status status = ds41f_image_grid(width, height, &plan);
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
	if (argument_count == (int)TEST_PAIR)
		image_test_golden(arguments[1]);
	else
		image_test_require(
			argument_count == 1,
			"usage: ds41f_vision_processor_test [golden stream]");
	(void)printf("ds41f_vision_processor_test: %u failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
