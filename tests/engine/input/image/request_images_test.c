/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Image URL admission (a request's images read through the tests' synthetic format), typed-span expansion and
 * content-bound prefix identity. A template's image order and the prepare failures on its rendered sources are each
 * model's tests'. */
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/backend/backend_seam.h"
#include "engine/server/api/chat_completions.h"
#include "engine/input/image/request_images.h"
#include "engine/input/image/image_fetch.h"
#include "common/hooks.h"
#include "support/test_images.h"
#include "support/test_prompt_format.h"
#include "support/step_model_numbers.h"

#define PNG_URL "data:image/png;base64,AA=="
#define JPEG_URL "data:image/jpeg;base64,AQ=="
#define IMAGE_PART \
	"{\"type\":\"image_url\",\"image_url\":{\"url\":\"" PNG_URL "\"}}"
#define TEXT_CAPACITY 8192u
#define COUNT_BODY_CAPACITY \
	((IMAGE_MAX_IMAGES + 2u) * sizeof(IMAGE_PART) + TEXT_CAPACITY)
#define URL_GROUP_BYTES 4u
#define URL_OUTPUT_BYTES 3u
#define TEST_TOKENS 3u
#define TOKEN_CAPACITY 16u
#define TEST_SPAN_FIRST 4u
#define TEST_SPAN_SECOND 5u
#define SOURCE_TOKENS 5u
#define EXPANDED_TOKENS 12u
#define FIRST_IMAGE_START 1u
#define SECOND_IMAGE_START 6u
#define SECOND_IMAGE_INDEX 1u
#define LAST_TOKEN_INDEX 11u
#define FIRST_TEXT_TOKEN 17u
#define MIDDLE_TEXT_TOKEN 18u
#define LAST_TEXT_TOKEN 19u
#define HASH_OFFSET 7u
#define HASH_WIDTH 546u
#define HASH_HEIGHT 532u
#define IMAGE_CAP 256u
#define HASH_WORDS 32u
#define PNG_HEAD_BYTES 24u /* to the end of its width and height */
#define PNG_DECLARED_SIDE 4096u
#define PNG_WRAPPING_SIDE 2147483648u /* four of its squares are 2^64 */
#define PNG_WRAPPING_IMAGES 4u
#define WEBP_HEAD_BYTES 38u /* to the end of the image's dimensions, padded */
#define WEBP_DECLARED_SIDE \
	5792u /* the largest square within IMAGE_MAX_PIXELS */
#define WEBP_DECLARED_MOST \
	(IMAGE_MAX_REQUEST_PIXELS / (WEBP_DECLARED_SIDE * WEBP_DECLARED_SIDE))
#define WEBP_SIDE_BITS 14u
#define LINEAGE_FIRST_BYTES 3u
#define LINEAGE_FIRST_TOKENS 700u
#define LINEAGE_SECOND_BYTES 2u
#define LINEAGE_SECOND_PLACE 800u
#define LINEAGE_SECOND_WIDTH 28u
#define LINEAGE_SECOND_HEIGHT 56u
#define LINEAGE_SECOND_TOKENS 4u
#define LINEAGE_PROMPT_TOKENS 1000u
#define CUT_GRANULE 2u /* the model's kept granule */
#define CUT_FIRST_IMAGE 6u /* the granule at or before HASH_OFFSET */
#define ONE_IMAGE 1u
#define TWO_IMAGES 2u
#define INVALID_COUNT 99u
#define API_DEFAULT_LIMIT 8u
#define JPEG_SIDE 8u
#define JPEG_COEFFICIENT_COUNT 64u
#define JPEG_CAPACITY 4096u
#define JPEG_SUCCESSIVE_LOW 13u
#define JPEG_LAST_BAND 63u
#define JPEG_HIGH_SHIFT 4u
#define JPEG_HUFFMAN_LENGTHS 16u
#define BMP_HEADER_BYTES 54u
#define BMP_INFO_BYTES 40u
#define BMP_BITS 24u
#define BMP_CAPACITY 64u
#define BMP_SMALL_ELEMENTS 4u
#define BYTE_SHIFT 8u
#define WORD_SHIFT 16u
#define TRIPLE_SHIFT 24u
#define RGB_BYTES 3u
#define ROW_ALIGN 4u
#define WIDE_WIDTH 2u

static int failures;

static void expect(bool condition, const char *description)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", description);
		failures++;
	}
}

static void test_urls(void)
{
	static const struct {
		const char *url, *code;
	} refused[] = {
		{ "/tmp/image.png", CHAT_IMAGE_URL_INVALID },
		{ "file:///tmp/image.png", CHAT_IMAGE_URL_INVALID },
		{ "data:image/png;base64,", CHAT_IMAGE_URL_INVALID },
		{ "data:image/png;base64,A", CHAT_IMAGE_URL_INVALID },
		{ "data:image/png;base64,AB==", CHAT_IMAGE_URL_INVALID },
		{ "data:image/png;base64,AAF=", CHAT_IMAGE_URL_INVALID },
		{ "data:image/png;base64,AA=A", CHAT_IMAGE_URL_INVALID },
		{ "data:image/png;base64,AA==AA==", CHAT_IMAGE_URL_INVALID },
		{ "data:image/png;base64,AA\n=", CHAT_IMAGE_URL_INVALID },
		{ "data:image/png;base64,!!!!", CHAT_IMAGE_URL_INVALID }
	};
	for (size_t index = 0; index < sizeof(refused) / sizeof(refused[0]);
	     index++) {
		struct image_refusal refusal = { 0 };
		size_t count = INVALID_COUNT;
		expect(chat_image_source_decode(
			       refused[index].url, strlen(refused[index].url),
			       false, NULL, 0, &count, &refusal) != 0 &&
			       !refusal.internal && refusal.code != NULL &&
			       strcmp(refusal.code, refused[index].code) == 0 &&
			       count == INVALID_COUNT,
		       "malformed image URL names its refusal without changing count");
	}
	uint8_t bytes[URL_OUTPUT_BYTES] = { 1 };
	struct image_refusal refusal = { 0 };
	size_t count = 0;
	expect(chat_image_source_decode(PNG_URL, strlen(PNG_URL), false, bytes,
					sizeof(bytes), &count, &refusal) == 0 &&
		       count == 1u && bytes[0] == 0,
	       "PNG data URL validates and decodes base64");
	expect(chat_image_source_decode(JPEG_URL, strlen(JPEG_URL), false,
					bytes, sizeof(bytes), &count,
					&refusal) == 0 &&
		       count == 1u && bytes[0] == 1u,
	       "JPEG data URL validates and decodes base64");
	static const char *const variants[] = {
		"DATA:IMAGE/JPG;BASE64,-_8=",
		"data:Image/WebP;charset=UTF-8;base64, +\n/8= ",
		"data:image/GIF;base64, +/8",
		"data:application/octet-stream;base64,\t+/8=",
		"data:;base64,+/8="
	};
	static const uint8_t expected[] = { 251, 255 };
	for (size_t index = 0; index < sizeof(variants) / sizeof(variants[0]);
	     index++)
		expect(chat_image_source_decode(
			       variants[index], strlen(variants[index]), false,
			       bytes, sizeof(bytes), &count, &refusal) == 0 &&
			       count == sizeof(expected) &&
			       memcmp(bytes, expected, count) == 0,
		       "data URI variants recover identical bytes");
	/* The fewest whole groups past the bound, and the bytes their padding takes back to it exactly */
	const size_t groups =
		((size_t)IMAGE_MAX_BYTES + URL_OUTPUT_BYTES) / URL_OUTPUT_BYTES;
	const size_t encoded = groups * URL_GROUP_BYTES;
	const size_t excess = groups * URL_OUTPUT_BYTES - IMAGE_MAX_BYTES;
	const size_t prefix = strlen("data:image/png;base64,");
	char *const url = malloc(prefix + encoded + 1u);
	expect(url != NULL, "allocate bounded oversized data URL fixture");
	if (url != NULL) {
		memcpy(url, "data:image/png;base64,", prefix);
		memset(url + prefix, 'A', encoded);
		url[prefix + encoded] = '\0';
		expect(chat_image_source_decode(url, prefix + encoded, false,
						NULL, 0, &count,
						&refusal) != 0 &&
			       !refusal.internal &&
			       strcmp(refusal.code, CHAT_IMAGE_BYTES_LIMIT) ==
				       0,
		       "decoded bytes bound is checked before any base64 decoding");
		memset(url + prefix + encoded - excess, '=', excess);
		expect(chat_image_source_decode(url, prefix + encoded, false,
						NULL, 0, &count,
						&refusal) == 0 &&
			       count == (size_t)IMAGE_MAX_BYTES,
		       "image bytes exactly at the named bound are admitted");
		free(url);
	}
}

static void test_remote_images(void)
{
	static const char *const invalid[] = {
		"file:///tmp/one",     "http://",
		"https://@host/",      "https://host:/",
		"https://host:65536/", "https://[::1",
		"http://host/a\nb",    "http://host/\\",
		"http://host/\""
	};
	for (size_t index = 0; index < sizeof(invalid) / sizeof(invalid[0]);
	     index++)
		expect(!image_remote_url(invalid[index],
					 strlen(invalid[index])),
		       "invalid remote URL fails before name lookup");
	static const char *const local[] = {
		"http://127.0.0.1:8080/a", "HTTPS://[::1]/a",
		"http://10.1.2.3",	   "http://[::ffff:192.168.1.2]/",
		"https://172.31.0.1",	   "http://169.254.1.1",
		"http://[fd00::1]/",	   "http://[2001:db8::1]/",
		"http://[3fff::1]/",	   "http://[3fff:fff:ffff::1]/"
	};
	for (size_t index = 0; index < sizeof(local) / sizeof(local[0]);
	     index++) {
		struct timespec deadline = { 0 };
		uint8_t *bytes = NULL;
		size_t count = INVALID_COUNT;
		expect(image_fetch(local[index], strlen(local[index]), false,
				   &deadline, &bytes,
				   &count) == STATUS_UNSUPPORTED &&
			       bytes == NULL && count == INVALID_COUNT,
		       "local destinations require explicit permission");
		free(bytes);
	}
	const char body[] =
		"{\"messages\":[{\"role\":\"user\",\"content\":["
		"{\"type\":\"image_url\",\"image_url\":\"https://image.example/a?b=c\"}]}]}";
	const struct chat_request defaults = {
		.format = &test_synthetic_prompt_format,
		.max_tokens = API_DEFAULT_LIMIT,
		.is_seeded = true
	};
	struct chat_request request = { 0 };
	struct chat_refusal refusal = { 0 };
	expect(chat_request_read(body, strlen(body), "test", NULL, &defaults,
				 &request, &refusal) == 0 &&
		       request.image_count == ONE_IMAGE &&
		       request.remote_images,
	       "admission records remote work without fetching on the polling thread");
}

static void test_format_errors(void)
{
	static const struct {
		const char *header, *name;
	} cases[] = { { "II*\0", "TIFF" },
		      { "sizeftypavif", "AVIF" },
		      { "sizeftypheic", "HEIC" },
		      { "<svg>", "SVG" },
		      { "%PDF-1", "PDF" },
		      { "GIF89a", "GIF" },
		      { "RIFFsizeWEBP", "WebP" },
		      { "BM", "BMP" },
		      { "<?xml version", "SVG" },
		      { "\xff\x0a", "JPEG XL" },
		      { "\xff\x4f\xff\x51", "JPEG 2000" },
		      { "\xff\xd8\xff\xc3\x01\x0b\x08\x01\x01\x01\x01\x01\x01",
			"lossless" },
		      { "\xff\xd8\xff\xc9\x01\x0b\x08\x01\x01\x01\x01\x01\x01",
			"arithmetic" },
		      { "junk", "unknown" } };
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		const uint8_t *header = (const uint8_t *)cases[index].header;
		const size_t length = strlen(cases[index].header) + 1u;
		struct image_rgb image = { 0 };
		result_status status = image_decode(header, length, &image);
		expect(status != STATUS_OK &&
			       strstr(image_decode_error(header, length,
							 status),
				      cases[index].name) != NULL,
		       "unsupported or truncated input names the detected format");
		image_rgb_destroy(&image);
	}
}

static void test_request_images(void)
{
	static const char *const roles[] = { "user", "tool", "system",
					     "developer", "assistant" };
	const struct chat_request defaults = {
		.format = &test_synthetic_prompt_format,
		.max_tokens = API_DEFAULT_LIMIT,
		.is_seeded = true
	};
	for (size_t index = 0; index < sizeof(roles) / sizeof(roles[0]);
	     index++) {
		char body[TEXT_CAPACITY] = { 0 };
		const int length =
			snprintf(body, sizeof(body),
				 "{\"messages\":[{\"content\":[" IMAGE_PART
				 "],\"role\":\"%s\"}]}",
				 roles[index]);
		struct chat_request request = { 0 };
		struct chat_refusal refusal = { 0 };
		const bool allowed = strcmp(roles[index], "user") == 0 ||
				     strcmp(roles[index], "tool") == 0;
		const uint32_t status =
			length <= 0 ? HTTP_SERVER_ERROR :
				      chat_request_read(body, (size_t)length,
							"test", NULL, &defaults,
							&request, &refusal);
		expect(allowed ?
			       status == 0 && request.image_count == ONE_IMAGE :
			       status == HTTP_BAD_REQUEST &&
				       refusal.code != NULL &&
				       strcmp(refusal.code,
					      CHAT_IMAGE_ROLE_INVALID) == 0,
		       "images are admitted only in user and tool messages, independent of member order");
	}
	/* the most images a request carries, then one more */
	static char body[COUNT_BODY_CAPACITY];
	for (uint32_t count = IMAGE_MAX_IMAGES; count <= IMAGE_MAX_IMAGES + 1u;
	     count++) {
		static const char opening[] =
			"{\"messages\":[{\"role\":\"user\",\"content\":[";
		memcpy(body, opening, sizeof(opening));
		size_t used = strlen(opening);
		for (uint32_t index = 0; index < count; index++) {
			const char *const separator = index == 0 ? "" : ",";
			memcpy(body + used, separator, strlen(separator) + 1u);
			used += strlen(separator);
			memcpy(body + used, IMAGE_PART,
			       strlen(IMAGE_PART) + 1u);
			used += strlen(IMAGE_PART);
		}
		memcpy(body + used, "]}]}", strlen("]}]}") + 1u);
		used += strlen("]}]}");
		struct chat_request request = { 0 };
		struct chat_refusal refusal = { 0 };
		const uint32_t status = chat_request_read(body, used, "test",
							  NULL, &defaults,
							  &request, &refusal);
		expect(count == IMAGE_MAX_IMAGES ?
			       status == 0 &&
				       request.image_count == IMAGE_MAX_IMAGES :
			       status == HTTP_BAD_REQUEST &&
				       refusal.code != NULL &&
				       strcmp(refusal.code,
					      CHAT_IMAGE_COUNT_LIMIT) == 0,
		       "request image count is bounded before a decoder is called");
	}
}

static void test_span_expansion(void)
{
	struct chat_images images = { .count = TWO_IMAGES };
	images.images[0].plan.token_count = TEST_SPAN_FIRST;
	images.images[SECOND_IMAGE_INDEX].plan.token_count = TEST_SPAN_SECOND;
	uint32_t tokens[TOKEN_CAPACITY] = {
		FIRST_TEXT_TOKEN, TEST_STEP_IMAGE_TOKEN, MIDDLE_TEXT_TOKEN,
		TEST_STEP_IMAGE_TOKEN, LAST_TEXT_TOKEN
	};
	uint32_t count = SOURCE_TOKENS;
	expect(chat_images_expand(&images, TEST_STEP_IMAGE_TOKEN, tokens,
				  TOKEN_CAPACITY, &count) == STATUS_OK &&
		       count == EXPANDED_TOKENS &&
		       images.images[0].token_begin == FIRST_IMAGE_START &&
		       images.images[SECOND_IMAGE_INDEX].token_begin ==
			       SECOND_IMAGE_START &&
		       tokens[0] == FIRST_TEXT_TOKEN &&
		       tokens[SECOND_IMAGE_START - 1u] == MIDDLE_TEXT_TOKEN &&
		       tokens[LAST_TOKEN_INDEX] == LAST_TEXT_TOKEN,
	       "image token spans expand in reference row order");
	for (uint32_t index = FIRST_IMAGE_START;
	     index < SECOND_IMAGE_START - 1u; index++) {
		expect(tokens[index] == TEST_STEP_IMAGE_TOKEN,
		       "every typed image position retains reference ID");
	}
	uint32_t too_short[TEST_TOKENS] = { FIRST_TEXT_TOKEN,
					    TEST_STEP_IMAGE_TOKEN,
					    LAST_TEXT_TOKEN };
	images.count = ONE_IMAGE;
	count = TEST_TOKENS;
	expect(chat_images_expand(&images, TEST_STEP_IMAGE_TOKEN, too_short,
				  TEST_TOKENS, &count) == STATUS_UNSUPPORTED &&
		       count == TEST_TOKENS &&
		       too_short[1] == TEST_STEP_IMAGE_TOKEN,
	       "token capacity fails before changing tokens or their count");
}

static void test_identity(void)
{
	/* hashlib.sha256: revision-4 domain, then little-endian uint64 math, position=7, planned width=546 and
	 * height=532, a longer side of 512 and 256 tokens at most, and hashlib.sha256 of "abc" */
	static const uint64_t math_identities[] = {
		0, ARITHMETIC_CLASS_SM_80, ARITHMETIC_CLASS_SM_120_NATIVE
	};
	static const uint8_t expected[][HASH_WORDS] = {
		{ 0xf8, 0xee, 0x97, 0x17, 0x72, 0x0b, 0xd9, 0xf2,
		  0xda, 0x0b, 0xe7, 0x98, 0x5a, 0xf7, 0x08, 0x59,
		  0x52, 0xd6, 0x03, 0x1e, 0x56, 0xd3, 0xd9, 0x6b,
		  0x53, 0xb7, 0x1c, 0xfb, 0xf7, 0x55, 0x14, 0x37 },
		{ 0xae, 0xf3, 0x24, 0x9f, 0x6f, 0xf7, 0x04, 0x33,
		  0xec, 0x26, 0xa7, 0x95, 0x93, 0x3e, 0x40, 0x6d,
		  0xe8, 0x0d, 0x95, 0xdc, 0x15, 0xa8, 0x8e, 0x81,
		  0x7b, 0x65, 0xdd, 0xb3, 0x80, 0xd0, 0x87, 0xd9 },
		{ 0xde, 0xd9, 0x18, 0x86, 0xae, 0x49, 0xec, 0x3a,
		  0x65, 0xa0, 0xd3, 0x48, 0xe7, 0xab, 0xf5, 0xe0,
		  0xaa, 0x93, 0x35, 0x0c, 0x1c, 0xee, 0x6d, 0x5d,
		  0xd1, 0x73, 0xdf, 0x3d, 0xc2, 0xdc, 0x25, 0x72 }
	};
	uint8_t bytes[] = { 'a', 'b', 'c' };
	struct chat_images images = { .count = ONE_IMAGE };
	images.images[0].bytes = bytes;
	images.images[0].byte_count = sizeof(bytes);
	images.images[0].token_begin = HASH_OFFSET;
	images.images[0].plan.width = HASH_WIDTH;
	images.images[0].plan.height = HASH_HEIGHT;
	images.images[0].plan.limits =
		(struct image_limits){ .most_side = IMAGE_LOW_DETAIL_SIDE,
				       .most_tokens = IMAGE_CAP };
	uint8_t first[CHAT_IMAGE_IDENTITY_BYTES] = { 0 },
		second[CHAT_IMAGE_IDENTITY_BYTES] = { 0 };
	expect(test_images_identity(&images, 0, first) == STATUS_OK &&
		       memcmp(first, expected[0], sizeof(first)) == 0,
	       "SHA256 matches the independent hashlib fixture");
	for (size_t index = 1;
	     index < sizeof(math_identities) / sizeof(math_identities[0]);
	     index++) {
		expect(test_images_identity(&images, math_identities[index],
					    second) == STATUS_OK &&
			       memcmp(second, expected[index],
				      sizeof(second)) == 0 &&
			       memcmp(first, second, sizeof(first)) != 0,
		       "encoder arithmetic changes image identity and matches the independent known answer");
	}
	memset(images.images[0].digest, 0, sizeof(images.images[0].digest));
	expect(chat_images_identity(&images, 0, second) ==
		       STATUS_INVALID_ARGUMENT,
	       "an image that was not prepared has no identity");
	bytes[0] = 'd';
	expect(test_images_identity(&images, 0, second) == STATUS_OK &&
		       memcmp(first, second, sizeof(first)) != 0,
	       "different image bytes change the prefix identity");
	bytes[0] = 'a';
	images.images[0].token_begin++;
	expect(test_images_identity(&images, 0, second) == STATUS_OK &&
		       memcmp(first, second, sizeof(first)) != 0,
	       "moving an image changes the prefix identity");
	images.images[0].token_begin = HASH_OFFSET;
	images.images[0].plan.height = HASH_WIDTH;
	expect(test_images_identity(&images, 0, second) == STATUS_OK &&
		       memcmp(first, second, sizeof(first)) != 0,
	       "another size of the same image changes the prefix identity");
	images.images[0].plan.height = HASH_HEIGHT;
	images.images[0].plan.limits.most_side = 0;
	expect(test_images_identity(&images, 0, second) == STATUS_OK &&
		       memcmp(first, second, sizeof(first)) != 0,
	       "another detail of the same image changes the prefix identity");
	images.count = 0;
	memset(second, 0, sizeof(second));
	for (size_t index = 0;
	     index < sizeof(math_identities) / sizeof(math_identities[0]);
	     index++) {
		memset(first, 1, sizeof(first));
		expect(test_images_identity(&images, math_identities[index],
					    first) == STATUS_OK &&
			       memcmp(first, second, sizeof(first)) == 0,
		       "text-only identity preserves the zero key across encoder arithmetic");
	}
}

/* The prompt's two images of the chain and cut tests */
static void two_images(struct chat_images *images, uint8_t *first_bytes,
		       uint8_t *second_bytes)
{
	*images = (struct chat_images){ .count = TWO_IMAGES };
	images->images[0] = (struct chat_image_input){
		.bytes = first_bytes,
		.byte_count = LINEAGE_FIRST_BYTES,
		.token_begin = HASH_OFFSET,
		.plan = { .width = HASH_WIDTH,
			  .height = HASH_HEIGHT,
			  .token_count = LINEAGE_FIRST_TOKENS,
			  .limits = { .most_side = IMAGE_LOW_DETAIL_SIDE,
				      .most_tokens = IMAGE_CAP } }
	};
	images->images[1] = (struct chat_image_input){
		.bytes = second_bytes,
		.byte_count = LINEAGE_SECOND_BYTES,
		.token_begin = LINEAGE_SECOND_PLACE,
		.plan = { .width = LINEAGE_SECOND_WIDTH,
			  .height = LINEAGE_SECOND_HEIGHT,
			  .token_count = LINEAGE_SECOND_TOKENS }
	};
}

/* Each image's digest holds everything before it; a prompt is compared with held tokens by the digest of its first
 * images where the held ones have no more, and then keeps no token behind the next image's place. */
static void test_lineage(void)
{
	/* hashlib.sha256 of test_identity's fixture at math 0 with, behind it, position=800, planned width=28 and
	 * height=56, no limits, and hashlib.sha256 of "de" */
	static const uint8_t expected[HASH_WORDS] = {
		0xf8, 0x9c, 0x9c, 0xba, 0xcf, 0x26, 0xe9, 0xd9,
		0x83, 0xa2, 0x63, 0xf4, 0x7e, 0x0b, 0x5d, 0x9d,
		0x97, 0x5f, 0x9a, 0x74, 0x35, 0xbf, 0xd4, 0x11,
		0x62, 0x95, 0x0c, 0xd7, 0xf5, 0x2c, 0xd2, 0xe8
	};
	static const uint8_t none[CHAT_IMAGE_IDENTITY_BYTES] = { 0 };
	uint8_t bytes[] = { 'a', 'b', 'c' }, others[] = { 'd', 'e' };
	struct chat_images images, one;
	two_images(&images, bytes, others);
	two_images(&one, bytes, others);
	one.count = ONE_IMAGE;
	uint8_t whole[CHAT_IMAGE_IDENTITY_BYTES] = { 0 },
		alone[CHAT_IMAGE_IDENTITY_BYTES] = { 0 };
	expect(test_images_identity(&images, 0, whole) == STATUS_OK &&
		       memcmp(whole, expected, sizeof(whole)) == 0 &&
		       memcmp(images.images[1].identity, whole,
			      sizeof(whole)) == 0,
	       "two images' digest matches the independent hashlib fixture");
	expect(test_images_identity(&one, 0, alone) == STATUS_OK &&
		       memcmp(images.images[0].identity, alone,
			      sizeof(alone)) == 0,
	       "the digest up to an image is that of a prompt which ends with it");
	uint32_t count = LINEAGE_PROMPT_TOKENS;
	expect(chat_images_lineage(&images, whole, whole, &count) == whole &&
		       count == LINEAGE_PROMPT_TOKENS,
	       "the same images again compare whole");
	expect(memcmp(chat_images_lineage(&images, whole, alone, &count), alone,
		      sizeof(alone)) == 0 &&
		       count == LINEAGE_SECOND_PLACE + 1u,
	       "a held first image is compared as such, up to the second's place");
	count = LINEAGE_PROMPT_TOKENS;
	expect(memcmp(chat_images_lineage(&images, whole, none, &count), none,
		      sizeof(none)) == 0 &&
		       count == HASH_OFFSET + 1u,
	       "held text is compared up to the first image's place");
	count = LINEAGE_PROMPT_TOKENS;
	expect(chat_images_lineage(NULL, none, none, &count) == none &&
		       chat_images_lineage(NULL, none, alone, &count) == none &&
		       chat_images_lineage(&one, alone, whole, &count) ==
			       alone &&
		       count == LINEAGE_PROMPT_TOKENS,
	       "text alone, and a prompt of fewer images than those held, compare whole");
	images.is_whole = true;
	expect(chat_images_lineage(&images, whole, alone, &count) == whole &&
		       chat_images_lineage(&images, whole, none, &count) ==
			       whole &&
		       count == LINEAGE_PROMPT_TOKENS &&
		       chat_images_first(&images) == 0,
	       "with --image_prefix=0 no part of a prompt with images is compared");
	images.is_whole = false;
	bytes[1] ^= 1u;
	expect(test_images_identity(&images, 0, whole) == STATUS_OK &&
		       memcmp(whole, expected, sizeof(whole)) != 0 &&
		       memcmp(images.images[0].identity, alone,
			      sizeof(alone)) != 0,
	       "a changed earlier image changes its own digest and the later one's");
	expect(chat_images_lineage(&images, whole, alone, &count) == whole &&
		       chat_images_lineage(&images, whole, expected, &count) ==
			       whole &&
		       count == LINEAGE_PROMPT_TOKENS,
	       "and matches neither the held first image nor both held");
}

struct cut_case {
	const char *name;
	uint32_t kept, expected;
};

/* A kept prefix that would end inside an image ends at its place instead, down to the granule */
static void test_cut(void)
{
	static const struct cut_case cases[] = {
		{ "before the first image", 4, 4 },
		{ "at the first image's place", 7, 7 },
		{ "behind the first image's first row", 8, CUT_FIRST_IMAGE },
		{ "in the first image's middle", 400, CUT_FIRST_IMAGE },
		{ "before the first image's last row", 706, CUT_FIRST_IMAGE },
		{ "behind the first image", 707, 707 },
		{ "between the images", 760, 760 },
		{ "at the second image's place", 800, 800 },
		{ "behind the second image's first row", 801, 800 },
		{ "before the second image's last row", 803, 800 },
		{ "behind the second image", 804, 804 },
	};
	uint8_t bytes[] = { 'a', 'b', 'c' }, others[] = { 'd', 'e' };
	struct chat_images images;
	two_images(&images, bytes, others);
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++)
		expect(chat_images_cut(&images, cases[index].kept,
				       CUT_GRANULE) == cases[index].expected,
		       cases[index].name);
	images.images[1].token_begin = HASH_OFFSET + LINEAGE_FIRST_TOKENS;
	expect(chat_images_cut(&images,
			       images.images[1].token_begin + CUT_GRANULE - 1u,
			       CUT_GRANULE) == CUT_FIRST_IMAGE,
	       "a cut that lies inside the image before goes on to that one's place");
	expect(chat_images_cut(NULL, LINEAGE_PROMPT_TOKENS, CUT_GRANULE) ==
			       LINEAGE_PROMPT_TOKENS &&
		       chat_images_first(NULL) == UINT32_MAX &&
		       chat_images_first(&images) == HASH_OFFSET,
	       "text is not cut and has no first image");
}

/* Every client form of an image part is admitted, hints beside the source ignored; file sources are refused named */
static void test_part_forms(void)
{
	static const struct {
		const char *part;
		bool admitted;
	} cases[] = {
		{ "{\"type\":\"image_url\",\"image_url\":{\"url\":\"" PNG_URL
		  "\",\"detail\":\"high\",\"format\":\"image/webp\"}}",
		  true },
		{ "{\"type\":\"image_url\",\"image_url\":\"" PNG_URL "\"}",
		  true },
		{ "{\"type\":\"input_image\",\"image_url\":\"" PNG_URL
		  "\",\"detail\":\"auto\"}",
		  true },
		{ "{\"type\":\"image\",\"source\":{\"type\":\"base64\","
		  "\"media_type\":\"image/jpeg\",\"data\":\"AA==\"}}",
		  true },
		{ "{\"type\":\"image\",\"source\":{\"data\":\"" PNG_URL "\"}}",
		  true },
		{ "{\"type\":\"image\",\"source\":{\"type\":\"url\","
		  "\"url\":\"https://example.com/a.png\"}}",
		  true },
		{ "{\"type\":\"image\",\"source\":{\"type\":\"file\","
		  "\"file_id\":\"file_1\"}}",
		  false },
		{ "{\"type\":\"input_image\",\"file_id\":\"file_1\"}", false },
		{ "{\"type\":\"image_url\",\"image_url\":{\"detail\":\"low\"}}",
		  false }
	};
	const struct chat_request defaults = {
		.format = &test_synthetic_prompt_format,
		.max_tokens = API_DEFAULT_LIMIT,
		.is_seeded = true
	};
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		char body[TEXT_CAPACITY] = { 0 };
		const int length = snprintf(
			body, sizeof(body),
			"{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"a\"},%s,%s]}]}",
			cases[index].part, IMAGE_PART);
		struct chat_request request = { 0 };
		struct chat_refusal refusal = { 0 };
		const uint32_t status =
			length <= 0 ? HTTP_SERVER_ERROR :
				      chat_request_read(body, (size_t)length,
							"test", NULL, &defaults,
							&request, &refusal);
		expect(cases[index].admitted ?
			       status == 0 &&
				       request.image_count == TWO_IMAGES :
			       status == HTTP_BAD_REQUEST &&
				       refusal.code != NULL &&
				       strcmp(refusal.code,
					      CHAT_IMAGE_URL_INVALID) == 0 &&
				       (strstr(cases[index].part, "file") ==
						NULL ||
					strstr(refusal.message, "file") !=
						NULL),
		       cases[index].part);
	}
	/* detail low, beside the URL or on the part; every other value is the default */
	static const struct {
		const char *part, *type;
		bool low;
	} details[] = {
		{ "{\"type\":\"image_url\",\"image_url\":{\"url\":\"" PNG_URL
		  "\",\"detail\":\"low\"}}",
		  "\"image_url\"", true },
		{ "{\"type\":\"input_image\",\"detail\":\"low\",\"image_url\":\"" PNG_URL
		  "\"}",
		  "\"input_image\"", true },
		{ "{\"type\":\"image_url\",\"image_url\":{\"url\":\"" PNG_URL
		  "\",\"detail\":\"high\"}}",
		  "\"image_url\"", false },
		{ "{\"type\":\"image_url\",\"image_url\":{\"url\":\"" PNG_URL
		  "\",\"detail\":null}}",
		  "\"image_url\"", false },
		{ "{\"type\":\"image_url\",\"image_url\":\"" PNG_URL "\"}",
		  "\"image_url\"", false }
	};
	for (size_t index = 0; index < sizeof(details) / sizeof(details[0]);
	     index++) {
		char text[TEXT_CAPACITY] = { 0 };
		struct json_scratch scratch = { text, sizeof(text), 0, false };
		struct chat_image_source source = { 0 };
		expect(chat_image_part_read(
			       &scratch,
			       (struct json_value){
				       details[index].part, 0,
				       strlen(details[index].part) },
			       (struct json_value){
				       details[index].type, 0,
				       strlen(details[index].type) },
			       &source) &&
			       source.url_end != 0 &&
			       source.low_detail == details[index].low,
		       details[index].part);
	}
	uint8_t bytes[URL_OUTPUT_BYTES] = { 0 };
	struct image_refusal refusal = { 0 };
	size_t count = 0;
	expect(chat_image_source_decode(JPEG_URL, strlen(JPEG_URL), true, bytes,
					sizeof(bytes), &count, &refusal) == 0 &&
		       count == 1u && bytes[0] == 1u,
	       "a typed base64 source may hold a whole data URL");
	expect(chat_image_source_decode("AQ", strlen("AQ"), true, bytes,
					sizeof(bytes), &count, &refusal) == 0 &&
		       count == 1u && bytes[0] == 1u,
	       "a typed base64 source without padding");
}

/* The public check every hop's addresses pass: 2001::/23 is the IETF's, the rest of 2001::/16 global unicast */
static void test_public_destinations(void)
{
	static const char *const public[] = { "2001:470::1",   "2001:4860::1",
					      "2001:200::1",   "2001:1900::1",
					      "2600::1",       "8.8.8.8",
					      "::ffff:8.8.8.8" };
	static const char *const blocked[] = {
		"2001::1",     "2001:10::1",	"2001:1ff::1",
		"2001:db8::1", "2002::1",	"3fff::1",
		"fd00::1",     "::1",		"fe80::1",
		"10.0.0.1",    "127.0.0.1",	"::ffff:10.0.0.1",
		"192.168.1.1", "not-an-address"
	};
	for (size_t index = 0; index < sizeof(public) / sizeof(public[0]);
	     index++)
		expect(image_fetch_public(public[index]),
		       "global unicast destinations are public");
	for (size_t index = 0; index < sizeof(blocked) / sizeof(blocked[0]);
	     index++)
		expect(!image_fetch_public(blocked[index]),
		       "special, documentation, private and loopback destinations are not");
}

static size_t jpeg_put(uint8_t *bytes, size_t used, const uint8_t *part,
		       size_t count)
{
	if (used + count <= JPEG_CAPACITY)
		memcpy(bytes + used, part, count);
	return used + count;
}

/* An 8x8 gray progressive JPEG of scans scans: the DC scan, then each AC band's first scan at the deepest bit and
 * its refinements, every symbol the one-bit code 0 (no entropy bytes: the next marker supplies zero bits) */
static size_t progressive_jpeg(uint8_t *bytes, uint32_t scans)
{
	static const uint8_t head[] = {
		0xff, 0xd8, 0xff, 0xdb, 0x00, 0x43, 0x00
	};
	static const uint8_t frame[] = { 0xff, 0xc2,	  0x00, 0x0b,	   0x08,
					 0x00, JPEG_SIDE, 0x00, JPEG_SIDE, 0x01,
					 0x01, 0x11,	  0x00 };
	static const uint8_t dc_table[] = { 0xff, 0xc4, 0x00, 0x14, 0x00 };
	static const uint8_t ac_table[] = { 0xff, 0xc4, 0x00, 0x14, 0x10 };
	static const uint8_t end[] = { 0xff, 0xd9 };
	static const uint8_t scan_head[] = { 0xff, 0xda, 0x00, 0x08,
					     0x01, 0x01, 0x00 };
	uint8_t ones[JPEG_COEFFICIENT_COUNT],
		lengths[JPEG_HUFFMAN_LENGTHS + 1u] = { 1u };
	memset(ones, 1, sizeof(ones));
	size_t used = jpeg_put(bytes, 0, head, sizeof(head));
	used = jpeg_put(bytes, used, ones, sizeof(ones));
	used = jpeg_put(bytes, used, frame, sizeof(frame));
	used = jpeg_put(bytes, used, dc_table, sizeof(dc_table));
	used = jpeg_put(bytes, used, lengths, sizeof(lengths));
	used = jpeg_put(bytes, used, ac_table, sizeof(ac_table));
	used = jpeg_put(bytes, used, lengths, sizeof(lengths));
	uint32_t written = 0;
	for (uint32_t band = 0; band <= JPEG_LAST_BAND && written < scans;
	     band++) {
		for (uint32_t low = JPEG_SUCCESSIVE_LOW + 1u;
		     low > 0 && written < scans; low--) {
			const uint32_t bit = band == 0 ? 0 : low - 1u;
			const uint32_t high =
				band == 0 || low == JPEG_SUCCESSIVE_LOW + 1u ?
					0 :
					low;
			const uint8_t fields[] = {
				(uint8_t)band, (uint8_t)band,
				(uint8_t)(high << JPEG_HIGH_SHIFT | bit)
			};
			used = jpeg_put(bytes, used, scan_head,
					sizeof(scan_head));
			used = jpeg_put(bytes, used, fields, sizeof(fields));
			written++;
			if (band == 0)
				break;
		}
	}
	return jpeg_put(bytes, used, end, sizeof(end));
}

/* IMAGE_MAX_JPEG_SCANS scans decode; one more is refused before any, by name */
static void test_jpeg_scans(void)
{
	static uint8_t bytes[JPEG_CAPACITY];
	size_t count = progressive_jpeg(bytes, IMAGE_MAX_JPEG_SCANS);
	struct image_rgb image = { 0 };
	expect(count <= JPEG_CAPACITY &&
		       image_decode(bytes, count, &image) == STATUS_OK &&
		       image.width == JPEG_SIDE && image.height == JPEG_SIDE &&
		       !image_over_scans(bytes, count),
	       "a progressive JPEG of IMAGE_MAX_JPEG_SCANS scans decodes");
	image_rgb_destroy(&image);
	count = progressive_jpeg(bytes, IMAGE_MAX_JPEG_SCANS + 1u);
	const result_status status =
		count <= JPEG_CAPACITY ? image_decode(bytes, count, &image) :
					 STATUS_INVALID_ARGUMENT;
	expect(status == STATUS_UNSUPPORTED && image.pixels == NULL &&
		       image_over_scans(bytes, count) &&
		       strstr(image_decode_error(bytes, count, status),
			      "256 scans") != NULL,
	       "one scan more is refused by name before decoding");
	struct chat_images images = { .count = ONE_IMAGE };
	images.images[0].bytes = malloc(count);
	struct image_refusal refusal = { 0 };
	if (images.images[0].bytes != NULL)
		memcpy(images.images[0].bytes, bytes, count);
	images.images[0].byte_count = count;
	expect(images.images[0].bytes != NULL &&
		       chat_images_process(&images, NULL, 0, NULL, &refusal) !=
			       0 &&
		       refusal.code != NULL &&
		       strcmp(refusal.code, CHAT_IMAGE_SCANS_LIMIT) == 0,
	       "the request names the scan limit");
	chat_images_destroy(&images);
}

static size_t gray_bmp(uint8_t *bytes, uint32_t width)
{
	const uint32_t row =
		(width * RGB_BYTES + ROW_ALIGN - 1u) / ROW_ALIGN * ROW_ALIGN;
	const uint32_t size = BMP_HEADER_BYTES + row;
	const uint32_t fields[] = { size,	    0,	   BMP_HEADER_BYTES,
				    BMP_INFO_BYTES, width, 1u };
	memset(bytes, 0, BMP_CAPACITY);
	bytes[0] = 'B';
	bytes[1] = 'M';
	for (size_t field = 0; field < sizeof(fields) / sizeof(fields[0]);
	     field++)
		for (uint32_t shift = 0; shift <= TRIPLE_SHIFT;
		     shift += BYTE_SHIFT)
			bytes[sizeof("BM") - 1u + field * sizeof(uint32_t) +
			      shift / BYTE_SHIFT] =
				(uint8_t)(fields[field] >> shift);
	const size_t planes = sizeof("BM") - 1u + sizeof(fields);
	bytes[planes] = 1u;
	bytes[planes + sizeof(uint16_t)] = BMP_BITS;
	return size;
}

static size_t second_elements;
static MUST_CHECK result_status sized_plan(uint32_t width, uint32_t height,
					   struct image_limits limits,
					   struct image_plan *plan_out)
{
	*plan_out = (struct image_plan){ .limits = limits,
					 .width = width,
					 .height = height,
					 .token_count = 1u,
					 .patch_elements =
						 width == 1u ?
							 BMP_SMALL_ELEMENTS :
							 second_elements };
	return STATUS_OK;
}
static MUST_CHECK result_status unwritten(const struct image_rgb *image,
					  const struct image_plan *plan,
					  uint16_t *patches, size_t capacity)
{
	(void)image;
	(void)plan;
	(void)patches;
	(void)capacity;
	return STATUS_OK;
}

/* A request's originals and patches together stay within IMAGE_MAX_REQUEST_BYTES: the image whose patches would pass
 * it is refused by name before they are allocated */
static void test_memory_limit(void)
{
	static const struct image_processor processor = { sized_plan,
							  unwritten };
	uint8_t small[BMP_CAPACITY], wide[BMP_CAPACITY];
	const size_t small_bytes = gray_bmp(small, 1u),
		     wide_bytes = gray_bmp(wide, WIDE_WIDTH);
	const size_t held = small_bytes + wide_bytes +
			    BMP_SMALL_ELEMENTS * sizeof(uint16_t);
	for (uint32_t over = 0; over <= 1u; over++) {
		second_elements = over ? (IMAGE_MAX_REQUEST_BYTES - held) /
							  sizeof(uint16_t) +
						  1u :
					 BMP_SMALL_ELEMENTS;
		struct chat_images images = { .count = TWO_IMAGES };
		images.images[0].bytes = malloc(small_bytes);
		images.images[1].bytes = malloc(wide_bytes);
		if (images.images[0].bytes && images.images[1].bytes) {
			memcpy(images.images[0].bytes, small, small_bytes);
			memcpy(images.images[1].bytes, wide, wide_bytes);
		}
		images.images[0].byte_count = small_bytes;
		images.images[1].byte_count = wide_bytes;
		images.images[1].low_detail = true;
		struct image_refusal refusal = { 0 };
		const uint32_t result =
			images.images[0].bytes && images.images[1].bytes ?
				chat_images_process(&images, &processor,
						    IMAGE_CAP, NULL, &refusal) :
				UINT32_MAX;
		expect(over ? result != 0 && refusal.code != NULL &&
				       strcmp(refusal.code,
					      CHAT_IMAGE_MEMORY_LIMIT) == 0 &&
				       images.images[1].patches == NULL :
			      result == 0 && images.images[1].patches != NULL,
		       over ? "patches past the request's host memory are refused before allocation" :
			      "a request within its host memory prepares every image");
		uint8_t digest[CHAT_IMAGE_IDENTITY_BYTES] = { 0 };
		expect(over || (sha256_of(wide, wide_bytes, digest) ==
					STATUS_OK &&
				memcmp(images.images[1].digest, digest,
				       sizeof(digest)) == 0),
		       "preparing an image takes its original's digest");
		expect(images.images[0].plan.limits.most_side == 0 &&
			       images.images[1].plan.limits.most_side ==
				       IMAGE_LOW_DETAIL_SIDE &&
			       images.images[0].plan.limits.most_tokens ==
				       IMAGE_CAP &&
			       images.images[1].plan.limits.most_tokens ==
				       IMAGE_CAP,
		       "a plan's limits are the image's detail and the server's cap");
		chat_images_destroy(&images);
	}
}

static uint32_t whole_fetches, whole_limit;

/* A download of the most bytes one image may have, none of them touched; past whole_limit of them it fails */
MUST_CHECK static result_status
whole_fetch(const char *url, size_t count, bool allow_private,
	    struct timespec *deadline, uint8_t **bytes_out, size_t *count_out)
{
	(void)url;
	(void)count;
	(void)allow_private;
	(void)deadline;
	if (whole_fetches++ == whole_limit)
		return STATUS_INPUT_OUTPUT_ERROR;
	*bytes_out = malloc(IMAGE_MAX_BYTES);
	*count_out = *bytes_out != NULL ? IMAGE_MAX_BYTES : 0;
	return *bytes_out != NULL ? STATUS_OK : STATUS_OUT_OF_MEMORY;
}

/* A request's downloads stop with the first that brings its originals past IMAGE_MAX_REQUEST_BYTES */
static void test_download_limit(void)
{
	static const char url[TEXT_CAPACITY] = "\"http://image.example/\"";
	static const uint32_t most = IMAGE_MAX_REQUEST_BYTES / IMAGE_MAX_BYTES;
	struct chat_image_source sources[IMAGE_MAX_IMAGES] = { { 0 } };
	for (uint32_t index = 0; index < IMAGE_MAX_IMAGES; index++)
		sources[index].url_end = strlen(url);
	whole_limit = most + 1u;
	for (uint32_t over = 0; over <= 1u; over++) {
		struct chat_images images = { 0 };
		struct image_refusal refusal = { 0 };
		whole_fetches = 0;
		const uint32_t result = chat_images_load_through(
			whole_fetch, url, sizeof(url), sources,
			over ? IMAGE_MAX_IMAGES : most, false, NULL, &images,
			&refusal);
		expect(over ? result != 0 && refusal.code != NULL &&
				       strcmp(refusal.code,
					      CHAT_IMAGE_MEMORY_LIMIT) == 0 &&
				       whole_fetches == most + 1u &&
				       images.count == 0 :
			      result == 0 && images.count == most,
		       over ? "a request's downloads end with the one past its host memory" :
			      "originals within it are loaded");
		chat_images_destroy(&images);
	}
}

/* A PNG's first bytes, which declare side by side pixels and hold none */
static void declared_png(uint8_t bytes[PNG_HEAD_BYTES], uint32_t side)
{
	static const uint8_t head[] = { 137, 80, 78, 71, 13, 10, 26, 10,
					0,   0,	 0,  13, 73, 72, 68, 82 };
	memcpy(bytes, head, sizeof(head));
	for (uint32_t index = 0; index < PNG_HEAD_BYTES - sizeof(head); index++)
		bytes[sizeof(head) + index] =
			(uint8_t)(side >> (TRIPLE_SHIFT -
					   index % sizeof(side) * BYTE_SHIFT));
}

/* A WebP whose lossless image, of side by side pixels, stands behind a chunk of no known kind, which decode skips; it
 * holds none of them */
static void declared_webp(uint8_t bytes[WEBP_HEAD_BYTES], uint32_t side)
{
	static const uint8_t head[] = { 'R', 'I', 'F', 'F', 30,	 0,   0,
					0, /* bytes behind it */
					'W', 'E', 'B', 'P', 'V', 'P', '8',
					'?', 3,	  0,   0,   0, /* and a pad byte */
					0,   0,	  0,   0,   'V', 'P', '8',
					'L', 5,	  0,   0,   0,	 0x2f };
	const uint32_t fields = (side - 1u) | (side - 1u) << WEBP_SIDE_BITS;
	memset(bytes, 0, WEBP_HEAD_BYTES);
	memcpy(bytes, head, sizeof(head));
	for (uint32_t index = 0; index < sizeof(fields); index++)
		bytes[sizeof(head) + index] =
			(uint8_t)(fields >> (index * BYTE_SHIFT));
}

/* Gives image a copy of count bytes */
static bool image_filled(struct chat_image_input *image, const uint8_t *bytes,
			 size_t count)
{
	image->bytes = malloc(count);
	image->byte_count = count;
	if (image->bytes != NULL)
		memcpy(image->bytes, bytes, count);
	return image->bytes != NULL;
}

static uint32_t counted_plans;
static MUST_CHECK result_status counted_plan(uint32_t width, uint32_t height,
					     struct image_limits limits,
					     struct image_plan *plan_out)
{
	counted_plans++;
	return sized_plan(width, height, limits, plan_out);
}

/* What a header hides from the sum is refused all the same, before an image is decoded: a WebP's dimensions behind
 * another chunk, and sides whose products wrap the sum's type back to nothing. The first image is a small whole one,
 * whose plan would tell of a decode. */
static void test_pixel_limit_hidden(void)
{
	static const struct image_processor processor = { counted_plan,
							  unwritten };
	uint8_t small[BMP_CAPACITY], webp[WEBP_HEAD_BYTES], png[PNG_HEAD_BYTES];
	const size_t small_bytes = gray_bmp(small, 1u);
	declared_webp(webp, WEBP_DECLARED_SIDE);
	declared_png(png, PNG_WRAPPING_SIDE);
	const struct {
		const uint8_t *bytes;
		size_t count;
		uint32_t images;
		const char *code, *name;
	} cases[] = {
		{ webp, sizeof(webp), WEBP_DECLARED_MOST + 1u,
		  CHAT_IMAGE_PIXELS_LIMIT,
		  "a WebP's dimensions count behind another chunk" },
		{ webp, sizeof(webp), WEBP_DECLARED_MOST,
		  CHAT_IMAGE_DATA_INVALID,
		  "as many of them as fit are decoded" },
		{ png, sizeof(png), PNG_WRAPPING_IMAGES,
		  CHAT_IMAGE_PIXELS_LIMIT,
		  "products that wrap the sum are refused" },
	};
	for (size_t number = 0; number < sizeof(cases) / sizeof(cases[0]);
	     number++) {
		struct chat_images images = { .count = 1u +
						       cases[number].images };
		bool is_made =
			image_filled(&images.images[0], small, small_bytes);
		for (uint32_t index = 1; index < images.count; index++)
			is_made = image_filled(&images.images[index],
					       cases[number].bytes,
					       cases[number].count) &&
				  is_made;
		struct image_refusal refusal = { 0 };
		counted_plans = 0;
		const bool over = strcmp(cases[number].code,
					 CHAT_IMAGE_PIXELS_LIMIT) == 0;
		expect(is_made &&
			       chat_images_process(&images, &processor, 0, NULL,
						   &refusal) != 0 &&
			       refusal.code != NULL &&
			       strcmp(refusal.code, cases[number].code) == 0 &&
			       counted_plans == (over ? 0u : 1u),
		       cases[number].name);
		chat_images_destroy(&images);
	}
}

/* A request whose headers declare more than IMAGE_MAX_REQUEST_PIXELS together is refused by name before any image is
 * decoded; one of just as many goes on to its first image, which has none of them */
static void test_pixel_limit(void)
{
	static const uint32_t most = IMAGE_MAX_REQUEST_PIXELS /
				     (PNG_DECLARED_SIDE * PNG_DECLARED_SIDE);
	for (uint32_t over = 0; over <= 1u; over++) {
		struct chat_images images = { .count = most + over };
		bool is_made = true;
		for (uint32_t index = 0; index < images.count; index++) {
			struct chat_image_input *const image =
				&images.images[index];
			image->bytes = malloc(PNG_HEAD_BYTES);
			image->byte_count = PNG_HEAD_BYTES;
			is_made = is_made && image->bytes != NULL;
			if (image->bytes != NULL)
				declared_png(image->bytes, PNG_DECLARED_SIDE);
		}
		struct image_refusal refusal = { 0 };
		expect(is_made &&
			       chat_images_process(&images, NULL, 0, NULL,
						   &refusal) != 0 &&
			       refusal.code != NULL &&
			       strcmp(refusal.code,
				      over ? CHAT_IMAGE_PIXELS_LIMIT :
					     CHAT_IMAGE_DATA_INVALID) == 0,
		       over ? "a request's pixels together have a limit" :
			      "and a request at the limit is decoded");
		chat_images_destroy(&images);
	}
}

static atomic_bool is_left;
static uint32_t left_plans, left_fetches;

/* The request's client leaves while its first image is prepared, or downloaded */
static MUST_CHECK result_status left_plan(uint32_t width, uint32_t height,
					  struct image_limits limits,
					  struct image_plan *plan_out)
{
	left_plans++;
	atomic_store(&is_left, true);
	second_elements = BMP_SMALL_ELEMENTS;
	return sized_plan(width, height, limits, plan_out);
}
MUST_CHECK static result_status
left_fetch(const char *url, size_t count, bool allow_private,
	   struct timespec *deadline, uint8_t **bytes_out, size_t *count_out)
{
	(void)url;
	(void)count;
	(void)allow_private;
	(void)deadline;
	left_fetches++;
	atomic_store(&is_left, true);
	*bytes_out = malloc(1u);
	*count_out = 1u;
	return *bytes_out != NULL ? STATUS_OK : STATUS_OUT_OF_MEMORY;
}

/* A worker ends behind the image it is at once nobody waits for the request's images */
static void test_cancel(void)
{
	static const struct image_processor processor = { left_plan,
							  unwritten };
	static const char url[TEXT_CAPACITY] = "\"http://image.example/\"";
	const struct chat_image_source source = { .url_end = strlen(url) };
	const struct chat_image_source sources[TWO_IMAGES] = { source, source };
	struct chat_images images = { .count = TWO_IMAGES };
	struct image_refusal refusal = { 0 };
	uint8_t small[BMP_CAPACITY];
	const size_t small_bytes = gray_bmp(small, 1u);
	bool is_made = true;
	for (uint32_t index = 0; index < TWO_IMAGES; index++) {
		images.images[index].bytes = malloc(small_bytes);
		images.images[index].byte_count = small_bytes;
		is_made = is_made && images.images[index].bytes != NULL;
		if (images.images[index].bytes != NULL)
			memcpy(images.images[index].bytes, small, small_bytes);
	}
	atomic_store(&is_left, false);
	expect(is_made &&
		       chat_images_process(&images, &processor, 0, &is_left,
					   &refusal) != 0 &&
		       refusal.internal && left_plans == 1u,
	       "a request whose client left prepares no further image");
	chat_images_destroy(&images);
	atomic_store(&is_left, false);
	expect(chat_images_load_through(left_fetch, url, sizeof(url), sources,
					TWO_IMAGES, false, &is_left, &images,
					&refusal) != 0 &&
		       refusal.internal && left_fetches == 1u &&
		       images.count == 0,
	       "nor does it download one");
}

int main(void)
{
	test_urls();
	test_remote_images();
	test_format_errors();
	test_part_forms();
	test_request_images();
	test_span_expansion();
	test_identity();
	test_lineage();
	test_cut();
	test_public_destinations();
	test_jpeg_scans();
	test_memory_limit();
	test_download_limit();
	test_pixel_limit();
	test_pixel_limit_hidden();
	test_cancel();
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
