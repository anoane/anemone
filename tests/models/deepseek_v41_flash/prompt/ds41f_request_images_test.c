/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_request_images_test: DeepSeek-V4.1-Flash's chat template (prompt/ds41f_chat_template.h) as the image path reads
 * it: its tool results' images keep their sources in the sorted results' order, each offset at its trusted
 * placeholder; and the rendered images' sources, prepared by chat_images_prepare (request_images.h), are refused at
 * their decode with a named 400, and each allocation failure with an internal one, releasing what was prepared. The
 * cases moved whole from tests/engine/input/image/request_images_test.c, which keeps the format-free ones.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/hooks.h"
#include "engine/server/api/server_messages.h"
#include "engine/server/api/server_responses.h"
#include "engine/input/image/request_images.h"
#include "models/deepseek_v41_flash/prompt/ds41f_chat_template.h"

#define SERVED_MODEL "served-model"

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
			.url_begin = trusted->images[index].url_begin,
			.url_end = trusted->images[index].url_end,
			.raw_base64 = trusted->images[index].raw_base64,
			.low_detail = trusted->images[index].low_detail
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
				   source_count, false, NULL, 0, &images,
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
			messages, strlen(messages), sources, source_count,
			false, NULL, 0, &images, &refusal);
		expect(failed != 0 && refusal.internal && images.count == 0,
		       "every image prepare allocation failure sets HTTP500 and releases partial inputs");
		expect(fault_disarm() == occurrence,
		       "allocation failure point was reached");
	}
#endif
	chat_images_destroy(&images);
	free(trusted.spans);
}

#define SMALL_PNG \
	"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGMQbP4JAAI2AY4gGeTjAAAAAElFTkSuQmCC"
#define SMALL_WEBP "UklGRh4AAABXRUJQVlA4TBEAAAAvAAAAAAfQwUY0v/+BiOh/AAA="
#define WEBP_BLOCK                                                                                                 \
	"{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/webp\",\"data\":\"" SMALL_WEBP \
	"\"}}"
#define WEBP_URI "data:image/webp;base64," SMALL_WEBP
#define CLIENT_TOKENS 8u

static MUST_CHECK result_status pixel_plan(uint32_t width, uint32_t height,
					   struct image_limits limits,
					   struct image_plan *out)
{
	if (width != 1 || height != 1)
		return STATUS_INVALID_ARGUMENT;
	*out = (struct image_plan){ .limits = limits,
				    .width = width,
				    .height = height,
				    .patch_elements = 1,
				    .token_count = 1 };
	return STATUS_OK;
}

static MUST_CHECK result_status pixel_check(const struct image_rgb *image,
					    const struct image_plan *plan,
					    uint16_t *patches, size_t capacity)
{
	static const uint8_t expected[] = { 17, 131, 249 };
	if (plan->patch_elements != capacity || capacity != 1 ||
	    memcmp(image->pixels, expected, sizeof(expected)) != 0)
		return STATUS_INVALID_ARGUMENT;
	patches[0] = 1;
	return STATUS_OK;
}

static void test_client_requests(void)
{
	/* A pair of tool results in the client that produced the 400, with synthetic pixels. */
	static const struct {
		const char *body;
		uint32_t route, count;
		bool low_last; /* its last image asks for detail low */
	} cases[] = {
		{ "{\"messages\":[{\"role\":\"assistant\",\"content\":null,\"tool_calls\":["
		  "{\"id\":\"first\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{}\"}},"
		  "{\"id\":\"next\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{}\"}}]},"
		  "{\"role\":\"tool\",\"tool_call_id\":\"first\",\"content\":[{\"type\":\"image_url\","
		  "\"image_url\":{\"url\":\"data:image/png;base64," SMALL_PNG
		  "\",\"detail\":\"auto\"}}]},"
		  "{\"role\":\"tool\",\"tool_call_id\":\"next\",\"content\":[{\"type\":\"image_url\","
		  "\"image_url\":{\"url\":\"" WEBP_URI "\"}}]}]}",
		  0, TWO_IMAGES, false },
		{ "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\","
		  "\"image_url\":\"DATA:IMAGE/JPG;charset=latin1;BASE64,"
		  "UklGRh4AAABXRUJQ\\nVlA4TBEAAAAvAAAAAAfQwUY0v_-BiOh_AAA\"}," WEBP_BLOCK
		  "]}]}",
		  0, TWO_IMAGES, false },
		{ "{\"input\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"see\"},"
		  "{\"type\":\"input_image\",\"image_url\":\"" WEBP_URI
		  "\",\"detail\":\"high\"}]}]}",
		  CHAT_ROUTE_RESPONSES, 1, false },
		{ "{\"input\":[{\"role\":\"user\",\"content\":["
		  "{\"type\":\"input_image\",\"image_url\":\"" WEBP_URI
		  "\"},{\"type\":\"input_image\",\"image_url\":\"" WEBP_URI
		  "\",\"detail\":\"low\"}]}]}",
		  CHAT_ROUTE_RESPONSES, TWO_IMAGES, true },
		{ "{\"messages\":[{\"role\":\"user\",\"content\":[" WEBP_BLOCK
		  ",{\"type\":\"image_url\",\"image_url\":{\"url\":\"" WEBP_URI
		  "\",\"detail\":\"low\"}}]}]}",
		  0, TWO_IMAGES, true },
		{ "{\"model\":\"anemone\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":["
		  "{\"type\":\"text\",\"text\":\"one\"}," WEBP_BLOCK
		  ",{\"type\":\"text\",\"text\":\"two\"}]}]}",
		  CHAT_ROUTE_MESSAGES, 1, false },
		{ "{\"model\":\"anemone\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"ask\"},"
		  "{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\","
		  "\"id\":\"i\",\"name\":\"read\",\"input\":{}}]},"
		  "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\","
		  "\"tool_use_id\":\"i\",\"content\":[" WEBP_BLOCK "]}]}]}",
		  CHAT_ROUTE_MESSAGES, 1, false }
	};
	const struct chat_request defaults = {
		.format = &ds41f_prompt_format_v41_1017,
		.max_tokens = CLIENT_TOKENS,
		.is_seeded = true
	};
	const struct image_processor processor = { pixel_plan, pixel_check };
	const struct model_prompt_options options = { .reasoning_effort =
							      TEST_EFFORT };
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		struct chat_request request = { 0 };
		struct chat_refusal refusal = { 0 };
		struct byte_buffer converted = { 0 };
		_Alignas(struct json_bytes) char scratch[TEXT_CAPACITY] = { 0 };
		struct json_scratch workspace = { scratch, sizeof(scratch), 0,
						  false };
		const char *body = cases[index].body;
		const size_t length = strlen(body);
		uint32_t status = 0;
		if (cases[index].route == CHAT_ROUTE_MESSAGES)
			status = server_messages_read(body, length,
						      SERVED_MODEL, NULL, true,
						      &defaults, &request,
						      &converted, &workspace,
						      &refusal);
		else if (cases[index].route == CHAT_ROUTE_RESPONSES)
			status = server_responses_read(body, length, "anemone",
						       NULL, &defaults,
						       &request, &converted,
						       &refusal);
		else
			status = chat_request_read(body, length, "anemone",
						   NULL, &defaults, &request,
						   &refusal);
		expect(status == 0 &&
			       request.image_count == cases[index].count &&
			       !request.remote_images,
		       "client image admission");
		if (status == 0) {
			const char *messages =
				(converted.bytes ? converted.bytes : body) +
				request.messages_begin;
			const size_t size =
				request.messages_end - request.messages_begin;
			struct model_prompt_spans spans = { 0 };
			size_t written = 0;
			struct image_refusal problem = { 0 };
			struct chat_images images = { 0 };
			struct chat_image_source sources[IMAGE_MAX_IMAGES] = {
				{ 0 }
			};
			result_status result = ds41f_chat_template_render_spans(
				messages, size, NULL, 0, &options, scratch,
				sizeof(scratch), &written, &spans);
			expect(result == STATUS_OK &&
				       spans.image_count == cases[index].count,
			       "client images survive rendering");
			if (result == STATUS_OK) {
				const uint32_t count =
					image_sources(&spans, sources);
				expect(chat_images_prepare(
					       messages, size, sources, count,
					       false, &processor, 0, &images,
					       &problem) == 0 &&
					       images.count ==
						       cases[index].count,
				       "client image pixels reach preprocessing");
				for (uint32_t image = 0; image < images.count;
				     image++)
					expect((images.images[image]
							.plan.limits.most_side ==
						IMAGE_LOW_DETAIL_SIDE) ==
						       (cases[index].low_last &&
							image + 1u ==
								images.count),
					       "each image keeps its own detail");
			}
			chat_images_destroy(&images);
			free(spans.spans);
		}
		byte_buffer_free(&converted);
	}
}

int main(void)
{
	test_client_requests();
	test_template_order();
	test_prepare_failures();
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
