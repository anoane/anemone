/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_request_images_test: DeepSeek-V4.1-Flash's chat template (prompt/ds41f_chat_template.h) as the image path reads
 * it: its tool results' images keep their sources in the sorted results' order, each offset at its trusted
 * placeholder; and the rendered images' sources, prepared by chat_images_prepare (request_images.h), are refused at
 * their decode with a named 400, and each allocation failure with an internal one, releasing what was prepared. The
 * cases moved whole from tests/engine/input/image/request_images_test.c (P7c), which keeps the format-free ones.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/hooks.h"
#include "engine/input/image/request_images.h"
#include "models/deepseek_v41_flash/prompt/ds41f_chat_template.h"

#define PNG_URL "data:image/png;base64,AA=="
#define JPEG_URL "data:image/jpeg;base64,AQ=="
#define IMAGE_PART \
	"{\"type\":\"image_url\",\"image_url\":{\"url\":\"" PNG_URL "\"}}"
#define PLACEHOLDER "<｜deepseek_image｜>"
#define TEXT_CAPACITY 8192u
#define SECOND_IMAGE_INDEX 1u
#define TEST_EFFORT 75u
#define TWO_IMAGES 2u

/* The rendered prompt's image sources, as the server passes them */
static uint32_t
image_sources(const struct model_prompt_spans *trusted,
	      struct chat_image_source sources[IMAGE_MAX_IMAGES])
{
	for (uint32_t index = 0;
	     index < trusted->image_count && index < IMAGE_MAX_IMAGES; index++)
		sources[index] = (struct chat_image_source){
			trusted->images[index].url_begin,
			trusted->images[index].url_end
		};
	return trusted->image_count;
}

static int failures;

static void expect(bool condition, const char *description)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", description);
		failures++;
	}
}

static void test_template_order(void)
{
	static const char messages[] =
		"[{\"role\":\"assistant\",\"content\":null,\"tool_calls\":["
		"{\"id\":\"b\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}},"
		"{\"id\":\"a\",\"type\":\"function\",\"function\":{\"name\":\"g\",\"arguments\":\"{}\"}}]},"
		"{\"role\":\"tool\",\"tool_call_id\":\"a\",\"content\":[" IMAGE_PART
		"]},"
		"{\"role\":\"tool\",\"tool_call_id\":\"b\",\"content\":["
		"{\"type\":\"image_url\",\"image_url\":\"" JPEG_URL "\"}]}]";
	const struct model_prompt_options options = { .reasoning_effort =
							      TEST_EFFORT };
	char prompt[TEXT_CAPACITY] = { 0 };
	size_t prompt_bytes = 0;
	struct model_prompt_spans trusted = { 0 };
	const result_status status = ds41f_chat_template_render_spans(
		messages, strlen(messages), NULL, 0, &options, prompt,
		sizeof(prompt), &prompt_bytes, &trusted);
	expect(status == STATUS_OK && trusted.image_count == TWO_IMAGES,
	       "tool result images have a template origin record");
	if (status == STATUS_OK && trusted.image_count == TWO_IMAGES) {
		expect(memcmp(messages + trusted.images[0].url_begin + 1u,
			      JPEG_URL, strlen(JPEG_URL)) == 0 &&
			       memcmp(messages +
					      trusted.images[SECOND_IMAGE_INDEX]
						      .url_begin +
					      1u,
				      PNG_URL, strlen(PNG_URL)) == 0,
		       "image sources follow the sorted tool results rather than their wire order");
		for (uint32_t index = 0; index < trusted.image_count; index++) {
			const uint32_t offset =
				trusted.images[index].prompt_byte_offset;
			expect(offset + strlen(PLACEHOLDER) <= prompt_bytes &&
				       memcmp(prompt + offset, PLACEHOLDER,
					      strlen(PLACEHOLDER)) == 0,
			       "image source offset points to its trusted placeholder");
		}
	}
	free(trusted.spans);
}

static void test_prepare_failures(void)
{
	static const char messages[] =
		"[{\"role\":\"user\",\"content\":[" IMAGE_PART "]}]";
	const struct model_prompt_options options = { .reasoning_effort =
							      TEST_EFFORT };
	char prompt[TEXT_CAPACITY] = { 0 };
	size_t prompt_bytes = 0;
	struct model_prompt_spans trusted = { 0 };
	const result_status status = ds41f_chat_template_render_spans(
		messages, strlen(messages), NULL, 0, &options, prompt,
		sizeof(prompt), &prompt_bytes, &trusted);
	expect(status == STATUS_OK, "prepare failure fixture renders");
	if (status != STATUS_OK) {
		return;
	}
	struct chat_images images = { 0 };
	struct image_refusal refusal = { 0 };
	struct chat_image_source sources[IMAGE_MAX_IMAGES] = { { 0 } };
	const uint32_t source_count = image_sources(&trusted, sources);
	/* no case reaches a processor: each image is refused at its decode */
	expect(chat_images_prepare(messages, strlen(messages), sources,
				   source_count, NULL, &images,
				   &refusal) != 0 &&
		       !refusal.internal && refusal.code != NULL &&
		       images.count == 0,
	       "corrupt decoded bytes give a named 400 and no prepared images");
#if CHECKING_HOOKS_ENABLED
	for (uint32_t occurrence = 1; occurrence <= TWO_IMAGES; occurrence++) {
		refusal = (struct image_refusal){ 0 };
		expect(fault_arm("chat_memory", occurrence),
		       "arm image prepare allocation failure");
		const uint32_t failed = chat_images_prepare(
			messages, strlen(messages), sources, source_count, NULL,
			&images, &refusal);
		expect(failed != 0 && refusal.internal && images.count == 0,
		       "every image prepare allocation failure sets HTTP500 and releases partial inputs");
		expect(fault_disarm() == occurrence,
		       "allocation failure point was reached");
	}
#endif
	chat_images_destroy(&images);
	free(trusted.spans);
}

int main(void)
{
	test_template_order();
	test_prepare_failures();
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
