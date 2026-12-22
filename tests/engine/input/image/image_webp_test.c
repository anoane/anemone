/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "common/hooks.h"
#include "engine/input/image/image_vp8.h"
#include "engine/input/image/image_vp8l.h"
#include "engine/input/image/image_webp.h"

#define CHECKER_SIDE 3u
#define RAMP_WIDTH 17u
#define RAMP_HEIGHT 19u
#define RED_STEP 9u
#define GREEN_STEP 11u
#define BLUE_STEP 7u
#define RGB_BYTES 3u
#define BLUE_INDEX 2u
#define BYTE_BITS 8u
#define RIFF_BYTES 12u
#define RIFF_SIZE 4u
#define CHUNK_SIZE 16u
#define PAYLOAD 20u
#define VERSION_BYTE 24u
#define VERSION_MASK 0x20u
#define BODY 25u
#define ANIM_WIDTH 5u
#define ANIM_LEFT 2u
#define ANIM_POSITION 52u
#define INVALID_CACHE 0x3eu
#define DUPLICATE_GREEN 0x2du
#define ALPHA_BIT 0x10u /* of VERSION_BYTE */
#define PLANE_BYTES 9u
#define FILTER_SHIFT 2u
#define CHUNK_HEADER_BYTES 8u

/* Two independent lossless encodings of known RGB patterns. The checker
 * exercises the packed palette with an odd width. The ramp has 323 colors,
 * spatial and color transforms and overlapping backward references. */
static const uint8_t checker[] = {
	0x52, 0x49, 0x46, 0x46, 0x28, 0,    0,	  0,	0x57, 0x45, 0x42, 0x50,
	0x56, 0x50, 0x38, 0x4c, 0x1b, 0,    0,	  0,	0x2f, 0x02, 0x80, 0,
	0,    0x0f, 0x30, 0x83, 0x97, 0xf8, 0x7f, 0x02, 0xfc, 0xfc, 0x87, 0x16,
	0x14, 0xa4, 0x6d, 0xc0, 0xc2, 0x76, 0x27, 0xa2, 0xff, 0xf1, 0x1c, 0
};
static const uint8_t ramp[] = { 0x52, 0x49, 0x46, 0x46, 0x2a, 0,    0,	  0,
				0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x4c,
				0x1e, 0,    0,	  0,	0x2f, 0x10, 0x80, 0x04,
				0,    0xb9, 0x8c, 0xe8, 0x7f, 0xec, 0x22, 0xa2,
				0xff, 0x01, 0x21, 0x01, 0xa1, 0xfb, 0xbf, 0x59,
				0x15, 0x27, 0x61, 0x0e, 0x62, 0x02, 0x80, 0xb3,
				0x0e, 0x03 };
static const uint8_t frame_prefix[] = {
	'R', 'I', 'F', 'F', 96,	 0,   0,  0, 'W', 'E', 'B', 'P', 'V', 'P',
	'8', 'X', 10,  0,   0,	 0,   2,  0, 0,	  0,   4,   0,	 0,   2,
	0,   0,	  'A', 'N', 'I', 'M', 6,  0, 0,	  0,   0,   0,	 0,   0,
	0,   0,	  'A', 'N', 'M', 'F', 52, 0, 0,	  0,   1,   0,	 0,   0,
	0,   0,	  2,   0,   0,	 2,   0,  0, 1,	  0,   0,   0
};
static unsigned failures;

static void require(bool valid, const char *name)
{
	if (!valid) {
		(void)fprintf(stderr, "FAILED: WebP %s\n", name);
		++failures;
	}
}

static void check_checker(const uint8_t *bytes, size_t count, unsigned width,
			  unsigned left)
{
	/* around the frame of an animation the canvas is transparent */
	static const uint8_t colors[][RGB_BYTES] = {
		{ 17, 131, 249 },
		{ 255, 0, 9 },
		{ IMAGE_BACKGROUND, IMAGE_BACKGROUND, IMAGE_BACKGROUND }
	};
	enum { BACKGROUND = 2 };
	struct image_rgb image = { 0 };
	result_status status = image_decode(bytes, count, &image);
	require(status == STATUS_OK && image.width == width &&
			image.height == CHECKER_SIDE,
		"checker dimensions");
	if (status != STATUS_OK)
		return;
	for (unsigned row = 0; row < image.height; ++row) {
		for (unsigned column = 0; column < image.width; ++column) {
			unsigned index = column < left ?
						 BACKGROUND :
						 ((row + column - left) & 1u);
			require(memcmp(image.pixels +
					       ((size_t)row * image.width +
						column) *
						       RGB_BYTES,
				       colors[index], RGB_BYTES) == 0,
				"checker colors");
		}
	}
	image_rgb_destroy(&image);
}

static void check_ramp(void)
{
	struct image_rgb image = { 0 };
	result_status status = image_decode(ramp, sizeof(ramp), &image);
	require(status == STATUS_OK && image.width == RAMP_WIDTH &&
			image.height == RAMP_HEIGHT,
		"ramp dimensions");
	if (status == STATUS_OK) {
		for (unsigned row = 0; row < image.height; ++row) {
			for (unsigned column = 0; column < image.width;
			     ++column) {
				const uint8_t *pixel =
					image.pixels +
					((size_t)row * image.width + column) *
						RGB_BYTES;
				require(pixel[0] == column * RED_STEP &&
						pixel[1] == row * GREEN_STEP &&
						pixel[BLUE_INDEX] ==
							(column + row) *
								BLUE_STEP,
					"ramp colors");
			}
		}
		image_rgb_destroy(&image);
	}
	uint8_t *alpha = NULL;
	status = image_vp8l_alpha(ramp + BODY, sizeof(ramp) - BODY, RAMP_WIDTH,
				  RAMP_HEIGHT, &alpha);
	require(status == STATUS_OK && alpha != NULL,
		"headerless lossless opacity stream");
	for (unsigned index = 0;
	     alpha != NULL && index < RAMP_WIDTH * RAMP_HEIGHT; ++index)
		require(alpha[index] == index / RAMP_WIDTH * GREEN_STEP,
			"opacity is the green channel");
	free(alpha);
	alpha = NULL;
	status = image_vp8l_alpha(ramp + BODY, 1, RAMP_WIDTH, RAMP_HEIGHT,
				  &alpha);
	require(status == STATUS_INVALID_ARGUMENT && alpha == NULL,
		"truncated opacity");
}

/* The ramp's header says opaque: its alpha values are nothing. With the header's alpha bit they are opacity, and the
 * stream's own (255) leave every color as it is. */
static void check_header_alpha(void)
{
	uint8_t changed[sizeof(ramp)];
	memcpy(changed, ramp, sizeof(ramp));
	changed[VERSION_BYTE] |= ALPHA_BIT;
	struct image_rgb plain = { 0 }, marked = { 0 };
	require(image_decode(ramp, sizeof(ramp), &plain) == STATUS_OK &&
			image_decode(changed, sizeof(changed), &marked) ==
				STATUS_OK &&
			memcmp(plain.pixels, marked.pixels,
			       (size_t)RAMP_WIDTH * RAMP_HEIGHT * RGB_BYTES) ==
				0,
		"opaque lossless pixels are unchanged by the alpha bit");
	image_rgb_destroy(&plain);
	image_rgb_destroy(&marked);
}

/* A lossy 3x3 gray frame behind an opacity plane under each filter: every filter's bytes stand for the same plane */
static void check_opacity_plane(void)
{
	/* VP8X, an ALPH chunk of a header byte and nine opacities, and libwebp's VP8 of gray 40 */
	static const uint8_t planes[][PLANE_BYTES] = {
		{ 0, 128, 255, 10, 20, 250, 255, 255, 0 },
		{ 0, 128, 127, 10, 10, 230, 245, 0, 1 },
		{ 0, 128, 127, 10, 148, 251, 245, 235, 6 },
		{ 0, 128, 127, 10, 138, 103, 245, 0, 1 }
	};
	static const uint8_t head[] = { 'R', 'I', 'F', 'F', 0,	 0,   0,   0,
					'W', 'E', 'B', 'P', 'V', 'P', '8', 'X',
					10,  0,	  0,   0,   16,	 0,   0,   0,
					2,   0,	  0,   2,   0,	 0,   'A', 'L',
					'P', 'H', 10,  0,   0,	 0 };
	static const uint8_t body[] = { 0x56, 0x50, 0x38, 0x20, 0x18, 0x00,
					0x00, 0x00, 0x30, 0x01, 0x00, 0x9d,
					0x01, 0x2a, 0x03, 0x00, 0x03, 0x00,
					0x02, 0x80, 0x42, 0x25, 0xa4, 0x00,
					0x03, 0x70, 0x00, 0xfe, 0xf5, 0x21,
					0x00, 0x00 };
	uint8_t bytes[sizeof(head) + 1u + PLANE_BYTES + sizeof(body)];
	struct image_rgb opaque = { 0 };
	require(image_vp8_decode(body + CHUNK_HEADER_BYTES,
				 sizeof(body) - CHUNK_HEADER_BYTES,
				 &opaque) == STATUS_OK,
		"gray frame");
	for (unsigned filter = 0; opaque.pixels != NULL &&
				  filter < sizeof(planes) / sizeof(planes[0]);
	     ++filter) {
		struct image_rgb image = { 0 };
		memcpy(bytes, head, sizeof(head));
		bytes[RIFF_SIZE] =
			(uint8_t)(sizeof(bytes) - CHUNK_HEADER_BYTES);
		bytes[sizeof(head)] = (uint8_t)(filter << FILTER_SHIFT);
		memcpy(bytes + sizeof(head) + 1u, planes[filter], PLANE_BYTES);
		memcpy(bytes + sizeof(head) + 1u + PLANE_BYTES, body,
		       sizeof(body));
		const result_status status =
			image_decode(bytes, sizeof(bytes), &image);
		require(status == STATUS_OK, "lossy frame with opacity");
		for (unsigned index = 0;
		     status == STATUS_OK && index < PLANE_BYTES * RGB_BYTES;
		     ++index) {
			const unsigned alpha = planes[0][index / RGB_BYTES];
			const unsigned shown =
				(opaque.pixels[index] * alpha +
				 IMAGE_BACKGROUND * (UINT8_MAX - alpha) +
				 IMAGE_BLEND_ROUND) /
				UINT8_MAX;
			require(image.pixels[index] == shown,
				"opacity over the background");
		}
		image_rgb_destroy(&image);
	}
#if CHECKING_HOOKS_ENABLED
	struct image_rgb image = { 0 };
	require(fault_arm("webp_alpha", 1), "arm opacity plane fault");
	require(image_decode(bytes, sizeof(bytes), &image) ==
				STATUS_OUT_OF_MEMORY &&
			image.pixels == NULL,
		"opacity plane allocation");
	(void)fault_disarm();
	image_rgb_destroy(&image);
	uint8_t *alpha = NULL;
	require(fault_arm("vp8l_alpha", 1), "arm compressed opacity fault");
	require(image_vp8l_alpha(ramp + BODY, sizeof(ramp) - BODY, RAMP_WIDTH,
				 RAMP_HEIGHT, &alpha) == STATUS_OUT_OF_MEMORY &&
			alpha == NULL,
		"compressed opacity allocation");
	(void)fault_disarm();
#endif
	image_rgb_destroy(&opaque);
}

/* Check output ownership for every prefix, and for every single bit flip
 * in both entropy streams. Keep dimensions fixed during mutations. */
static void probe(const uint8_t *bytes, size_t count, bool must_fail)
{
	struct image_rgb image = { .width = 1 };
	result_status status = image_webp_decode(bytes, count, &image);
	if (status == STATUS_OK) {
		require(!must_fail && image.pixels && image.width &&
				image.height,
			"unexpected decode");
		image_rgb_destroy(&image);
	} else {
		require(!image.pixels && image.width == 1 && image.height == 0,
			"failure changed output");
	}
}

static void mutations(const uint8_t *bytes, size_t count)
{
	uint8_t changed[sizeof(ramp)];
	for (size_t size = 0; size < count; ++size)
		probe(bytes, size, true);
	for (size_t index = BODY; index < count; ++index) {
		for (unsigned bit = 0; bit < BYTE_BITS; ++bit) {
			memcpy(changed, bytes, count);
			changed[index] ^= (uint8_t)(1u << bit);
			probe(changed, count, false);
		}
	}
}

int main(void)
{
	uint8_t animation[sizeof(frame_prefix) + sizeof(checker) - RIFF_BYTES];
	memcpy(animation, frame_prefix, sizeof(frame_prefix));
	memcpy(animation + sizeof(frame_prefix), checker + RIFF_BYTES,
	       sizeof(checker) - RIFF_BYTES);
	check_checker(animation, sizeof(animation), ANIM_WIDTH, ANIM_LEFT);
	check_checker(checker, sizeof(checker), CHECKER_SIDE, 0);
	check_ramp();
	check_header_alpha();
	check_opacity_plane();
	mutations(ramp, sizeof(ramp));
	mutations(checker, sizeof(checker));
#if CHECKING_HOOKS_ENABLED
	static const char *const faults[] = { "vp8l_groups", "vp8l_pixels",
					      "vp8l_map", "vp8l_rgb",
					      "webp_canvas" };
	for (size_t index = 0; index < sizeof(faults) / sizeof(faults[0]);
	     ++index) {
		struct image_rgb image = { 0 };
		require(fault_arm(faults[index], 1), "arm allocation fault");
		result_status status =
			image_webp_decode(animation, sizeof(animation), &image);
		require(status == STATUS_OUT_OF_MEMORY && !image.pixels,
			faults[index]);
		(void)fault_disarm();
		image_rgb_destroy(&image);
	}
#endif
	animation[ANIM_POSITION] = UINT8_MAX;
	probe(animation, sizeof(animation), true);
	uint8_t changed[sizeof(ramp)];
	memcpy(changed, ramp, sizeof(ramp));
	changed[BODY] = INVALID_CACHE;
	probe(changed, sizeof(changed), true);
	changed[BODY] = DUPLICATE_GREEN;
	probe(changed, sizeof(changed), true);
	changed[BODY] = ramp[BODY];
	changed[VERSION_BYTE] |= VERSION_MASK;
	probe(changed, sizeof(changed), true);
	changed[VERSION_BYTE] = ramp[VERSION_BYTE];
	changed[CHUNK_SIZE] = UINT8_MAX;
	probe(changed, sizeof(changed), true);
	/* libwebp reads the pad byte's value as nothing, lets the last chunk omit it and ignores bytes after RIFF */
	uint8_t padded[sizeof(checker) + RIFF_BYTES];
	memcpy(padded, checker, sizeof(checker));
	padded[sizeof(checker) - 1u] = 1;
	check_checker(padded, sizeof(checker), CHECKER_SIDE, 0);
	memset(padded + sizeof(checker), UINT8_MAX, RIFF_BYTES);
	check_checker(padded, sizeof(padded), CHECKER_SIDE, 0);
	--padded[RIFF_SIZE];
	check_checker(padded, sizeof(checker) - 1u, CHECKER_SIDE, 0);
	for (size_t count = 0; count <= BODY - PAYLOAD; ++count) {
		struct image_rgb image = { 0 };
		result_status status =
			image_vp8l_decode(ramp + PAYLOAD, count, &image);
		require(status == STATUS_INVALID_ARGUMENT,
			"missing lossless payload");
		image_rgb_destroy(&image);
	}
	(void)printf("image_webp_test: %u failures\n", failures);
	return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
