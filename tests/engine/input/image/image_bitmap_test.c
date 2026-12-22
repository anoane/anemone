/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "common/hooks.h"
#include "engine/input/image/image_bitmap.h"

#define CORRUPTION_FIELDS 2u
#define GIF_WIDTH 2u
#define GIF_HEIGHT 8u
#define RGB_BYTES 3u
#define BYTE_BITS 8u
#define GIF_FRAME_HEIGHT 34u
#define GIF_CONTROL_FLAGS 22u
#define GIF_CONTROL_INDEX 25u
#define GIF_MINIMUM 43u
#define GIF_FIRST_DATA 45u
#define GIF_SECOND_DATA 47u
#define GIF_LAST_DATA 48u
#define GIF_BAD_PHRASE \
	0xfcu /* four-bit code 15 exceeds the next dictionary index */
#define GIF_BAD_COLOR 0x5cu
#define GIF_BAD_DEPTH 9u
#define BMP_HEIGHT 2u
#define BMP_HEIGHT_OFFSET 22u
#define BMP_DEPTH_OFFSET 28u
#define BMP_BGRX 32u
#define BMP_START_OFFSET 10u
#define BMP_SIZE_OFFSET 2u

/* A 1x8 interlaced frame on a 2x8 blue screen. LZW (4 0 1 6, 8 1 5)
 * switches from three to four bits, crosses a sub-block boundary and
 * references the dictionary entry currently being formed. A second frame
 * would paint over the background if the reader did not stop at one. */
static const uint8_t gif[] = {
	'G', 'I', 'F', '8',  '9', 'a',	2,    0,    8,	  0,   0x80, 1, 0, 0,
	0,   0,	  0,   0,    255, 0x21, 0xf9, 4,    0,	  0,   0,    0, 0, 0x2c,
	1,   0,	  0,   0,    1,	  0,	8,    0,    0xc0, 255, 0,    0, 0, 255,
	0,   2,	  1,   0x44, 2,	  0x8c, 0x51, 0,    0x2c, 0,   0,    0, 0, 1,
	0,   1,	  0,   0,    2,	  2,	0x44, 0x01, 0,	  0x3b
};

/* A bottom-up 24-bit bitmap with one byte of row padding. */
static const uint8_t bmp[] = { 'B', 'M', 62,  0,  0, 0,	  0,  0, 0, 0, 54,
			       0,   0,	 0,   40, 0, 0,	  0,  1, 0, 0, 0,
			       2,   0,	 0,   0,  1, 0,	  24, 0, 0, 0, 0,
			       0,   8,	 0,   0,  0, 0,	  0,  0, 0, 0, 0,
			       0,   0,	 0,   0,  0, 0,	  0,  0, 0, 0, 255,
			       0,   0,	 249, 0,  0, 255, 131 };

static unsigned failures;
static void require(bool valid, const char *name)
{
	if (!valid) {
		(void)fprintf(stderr, "FAILED: bitmap %s\n", name);
		++failures;
	}
}

static void probe(const uint8_t *bytes, size_t count, bool must_fail)
{
	struct image_rgb image = { .width = 1 };
	result_status status = image_decode(bytes, count, &image);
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
	uint8_t changed[sizeof(gif) + sizeof(bmp)];
	for (size_t size = 0; size < count; ++size)
		probe(bytes, size, true);
	for (size_t index = 0; index < count; ++index) {
		for (unsigned bit = 0; bit < BYTE_BITS; ++bit) {
			memcpy(changed, bytes, count);
			changed[index] ^= (uint8_t)(1u << bit);
			probe(changed, count, false);
		}
	}
}

static void check_gif(void)
{
	static const uint8_t green[GIF_HEIGHT] = { 0,	0, 0,	255,
						   255, 0, 255, 255 };
	static const uint8_t blue[RGB_BYTES] = { 0, 0, 255 };
	struct image_rgb image = { 0 };
	result_status status = image_decode(gif, sizeof(gif), &image);
	require(status == STATUS_OK && image.width == GIF_WIDTH &&
			image.height == GIF_HEIGHT,
		"GIF screen");
	if (image.width == GIF_WIDTH && image.height == GIF_HEIGHT &&
	    image.pixels) {
		for (size_t row = 0; row < GIF_HEIGHT; ++row) {
			const uint8_t *pixel =
				image.pixels + row * GIF_WIDTH * RGB_BYTES;
			require(memcmp(pixel, blue, RGB_BYTES) == 0,
				"GIF global background");
			pixel += RGB_BYTES;
			require(pixel[0] == UINT8_MAX - green[row] &&
					pixel[1] == green[row] &&
					pixel[RGB_BYTES - 1u] == 0,
				"GIF local colors");
		}
	}
	image_rgb_destroy(&image);
	/* With green the frame's transparent index, green pixels and the screen around the frame are transparent */
	uint8_t clear[sizeof(gif)];
	memcpy(clear, gif, sizeof(gif));
	clear[GIF_CONTROL_FLAGS] = 1;
	clear[GIF_CONTROL_INDEX] = 1;
	status = image_decode(clear, sizeof(clear), &image);
	require(status == STATUS_OK, "GIF transparent index");
	for (size_t index = 0;
	     status == STATUS_OK && index < (size_t)GIF_WIDTH * GIF_HEIGHT;
	     ++index) {
		const bool red = index % GIF_WIDTH != 0 &&
				 green[index / GIF_WIDTH] == 0;
		const uint8_t shown[RGB_BYTES] = { red ? UINT8_MAX :
							 IMAGE_BACKGROUND,
						   red ? 0 : IMAGE_BACKGROUND,
						   red ? 0 : IMAGE_BACKGROUND };
		require(memcmp(image.pixels + index * RGB_BYTES, shown,
			       RGB_BYTES) == 0,
			"GIF transparent pixels show the background");
	}
	image_rgb_destroy(&image);
	static const uint8_t corruptions[][CORRUPTION_FIELDS] = {
		{ GIF_MINIMUM, GIF_BAD_DEPTH },
		{ GIF_FIRST_DATA, GIF_BAD_COLOR },
		{ GIF_SECOND_DATA, GIF_BAD_PHRASE },
		{ GIF_LAST_DATA, 1 },
		{ GIF_FRAME_HEIGHT, GIF_HEIGHT - 1u }
	};
	for (size_t index = 0;
	     index < sizeof(corruptions) / sizeof(corruptions[0]); ++index) {
		uint8_t bad[sizeof(gif)];
		memcpy(bad, gif, sizeof(gif));
		bad[corruptions[index][0]] = corruptions[index][1];
		probe(bad, sizeof(bad), true);
	}
	mutations(gif, sizeof(gif));
}

static void check_bmp(void)
{
	static const uint8_t bottom_up[] = { 255, 0, 0, 0, 0, 255 };
	static const uint8_t top_down[] = { 0, 0, 255, 255, 0, 0 };
	static const uint8_t negative_height[] = { 0xfe, 0xff, 0xff, 0xff };
	struct image_rgb image = { 0 };
	result_status status = image_decode(bmp, sizeof(bmp), &image);
	require(status == STATUS_OK && image.width == 1 &&
			image.height == BMP_HEIGHT && image.pixels &&
			memcmp(image.pixels, bottom_up, sizeof(bottom_up)) == 0,
		"BMP bottom-up BGR");
	image_rgb_destroy(&image);
	uint8_t changed[sizeof(bmp)];
	memcpy(changed, bmp, sizeof(bmp));
	memcpy(changed + BMP_HEIGHT_OFFSET, negative_height,
	       sizeof(negative_height));
	changed[BMP_DEPTH_OFFSET] = BMP_BGRX;
	status = image_decode(changed, sizeof(changed), &image);
	require(status == STATUS_OK && image.width == 1 &&
			image.height == BMP_HEIGHT && image.pixels &&
			memcmp(image.pixels, top_down, sizeof(top_down)) == 0,
		"BMP top-down BGRX");
	image_rgb_destroy(&image);
	changed[BMP_START_OFFSET] = 1;
	probe(changed, sizeof(changed), true);
	changed[BMP_START_OFFSET] = bmp[BMP_START_OFFSET];
	changed[BMP_SIZE_OFFSET] = (uint8_t)(sizeof(changed) - 1u);
	probe(changed, sizeof(changed) - 1u, true);
	mutations(bmp, sizeof(bmp));
}

int main(void)
{
	check_gif();
	check_bmp();
#if CHECKING_HOOKS_ENABLED
	struct image_rgb image = { 0 };
	require(fault_arm("gif_pixels", 1), "arm GIF allocation fault");
	result_status status = image_gif_decode(gif, sizeof(gif), &image);
	require(status == STATUS_OUT_OF_MEMORY && !image.pixels,
		"GIF allocation fault");
	(void)fault_disarm();
	image_rgb_destroy(&image);
	require(fault_arm("bmp_pixels", 1), "arm BMP allocation fault");
	status = image_bmp_decode(bmp, sizeof(bmp), &image);
	require(status == STATUS_OUT_OF_MEMORY && !image.pixels,
		"BMP allocation fault");
	(void)fault_disarm();
	image_rgb_destroy(&image);
#endif
	(void)printf("image_bitmap_test: %u failures\n", failures);
	return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
