/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "common/hooks.h"
#include "engine/input/image/image_vp8.h"

enum {
	TEST_WIDTH = 19,
	TEST_HEIGHT = 17,
	TEST_CHANNELS = 3,
	TEST_HEADER = 10,
	TEST_RIFF_HEADER = 20,
	TEST_BYTE_BITS = 8,
	TEST_SIGNATURE = 3,
	TEST_DIMENSIONS = 6,
	TEST_TRUNCATED = 8
};
#define TEST_FNV_BASIS UINT32_C(2166136261)
#define TEST_FNV_PRIME UINT32_C(16777619)
#define TEST_RGB_DIGEST UINT32_C(0x5afcd417)

/* RGB ramp (13*x, 15*y, 9*x + 7*y) modulo 256, encoded at quality 72.
 * Reference RGB digest covers all four macroblocks and the two partial edges. */
static const uint8_t sample[] = {
	'R',  'I',  'F',  'F',	144,  0,    0,	  0,	'W',  'E',  'B',  'P',
	'V',  'P',  '8',  ' ',	132,  0,    0,	  0,	0x10, 0x05, 0x00, 0x9d,
	0x01, 0x2a, 0x13, 0x00, 0x11, 0x00, 0x3e, 0x89, 0x38, 0x95, 0x48, 0x25,
	0x23, 0xa2, 0x21, 0x37, 0xfa, 0xa8, 0x00, 0xa0, 0x11, 0x09, 0x6c, 0x00,
	0xb1, 0x1e, 0xe3, 0x79, 0x9f, 0xb3, 0x70, 0x86, 0x6c, 0x80, 0x15, 0x25,
	0x07, 0xa9, 0x4d, 0xfb, 0xf6, 0x98, 0x97, 0x3f, 0x00, 0x00, 0xfe, 0xfb,
	0x19, 0x05, 0xe7, 0xdb, 0x37, 0x1c, 0x3c, 0xd2, 0xe5, 0x6b, 0x3b, 0xf1,
	0x4d, 0x95, 0x8d, 0x4a, 0x77, 0xd0, 0x93, 0x66, 0xb4, 0xfe, 0xe7, 0x1e,
	0x22, 0x81, 0xf5, 0xb7, 0xc5, 0xe9, 0xf7, 0x10, 0xbf, 0x1f, 0xcc, 0xef,
	0xf7, 0xef, 0xa1, 0xf3, 0x7c, 0x9a, 0x8e, 0xfd, 0x43, 0xfe, 0x30, 0x2d,
	0xff, 0x04, 0x3a, 0x47, 0x32, 0x51, 0x5b, 0xf6, 0xe7, 0x0b, 0xb1, 0x9d,
	0x61, 0xb5, 0x30, 0xf0, 0x25, 0x70, 0x00, 0x5d, 0xf1, 0x78, 0xd1, 0xe6,
	0x0f, 0xa1, 0xe5, 0x15, 0x07, 0x60, 0x00, 0x00
};
static unsigned failures;
static void check_vp8(bool condition, const char *name)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: VP8 %s\n", name);
		++failures;
	}
}
static void check_pixels(void)
{
	struct image_rgb image = { 0 };
	result_status status = image_decode(sample, sizeof(sample), &image);
	check_vp8(status == STATUS_OK, "decode WebP");
	if (status != STATUS_OK)
		return;
	bool shape = image.pixels && image.width == TEST_WIDTH &&
		     image.height == TEST_HEIGHT;
	check_vp8(shape, "odd dimensions");
	if (shape) {
		uint32_t digest = TEST_FNV_BASIS;
		for (unsigned index = 0;
		     index < TEST_WIDTH * TEST_HEIGHT * TEST_CHANNELS; ++index)
			digest =
				(digest ^ image.pixels[index]) * TEST_FNV_PRIME;
		check_vp8(digest == TEST_RGB_DIGEST, "RGB digest");
	}
	image_rgb_destroy(&image);
}
static void check_payload(const uint8_t *bytes, size_t count, bool must_refuse)
{
	struct image_rgb image = { .width = 1, .height = 1 };
	result_status status = image_vp8_decode(bytes, count, &image);
	if (status == STATUS_OK) {
		check_vp8(!must_refuse, "invalid payload accepted");
		check_vp8(image.pixels && image.width == TEST_WIDTH &&
				  image.height == TEST_HEIGHT,
			  "mutated dimensions");
		image_rgb_destroy(&image);
	} else {
		check_vp8(status == STATUS_INVALID_ARGUMENT && !image.pixels &&
				  image.width == 1 && image.height == 1,
			  "failure changed output");
	}
}
int main(void)
{
	uint8_t bytes[sizeof(sample) - TEST_RIFF_HEADER];
	memcpy(bytes, sample + TEST_RIFF_HEADER, sizeof(bytes));
	check_pixels();
#if CHECKING_HOOKS_ENABLED
	static const char *const faults[] = { "vp8_planes", "vp8_contexts",
					      "vp8_rgb" };
	for (size_t index = 0; index < sizeof(faults) / sizeof(faults[0]);
	     ++index) {
		struct image_rgb image = { .width = 1, .height = 1 };
		check_vp8(fault_arm(faults[index], 1), "arm allocation fault");
		result_status status =
			image_vp8_decode(bytes, sizeof(bytes), &image);
		check_vp8(fault_disarm() == 1, "allocation fault reached");
		check_vp8(status == STATUS_OUT_OF_MEMORY && !image.pixels &&
				  image.width == 1 && image.height == 1,
			  "allocation failure");
		if (status == STATUS_OK)
			image_rgb_destroy(&image);
	}
#endif
	check_payload(NULL, sizeof(bytes), true);
	check_payload(bytes, IMAGE_MAX_BYTES + 1u, true);
	for (size_t count = 0; count < sizeof(bytes); ++count)
		check_payload(bytes, count,
			      count <= sizeof(bytes) - TEST_TRUNCATED);
	for (size_t offset = TEST_HEADER; offset < sizeof(bytes); ++offset) {
		for (unsigned bit = 0; bit < TEST_BYTE_BITS; ++bit) {
			uint8_t mask = (uint8_t)(1u << bit);
			bytes[offset] ^= mask;
			check_payload(bytes, sizeof(bytes), false);
			bytes[offset] ^= mask;
		}
	}
	bytes[0] ^= 1u;
	check_payload(bytes, sizeof(bytes), true);
	bytes[0] ^= 1u;
	bytes[TEST_SIGNATURE] ^= 1u;
	check_payload(bytes, sizeof(bytes), true);
	bytes[TEST_SIGNATURE] ^= 1u;
	memset(bytes + TEST_DIMENSIONS, UINT8_MAX,
	       TEST_HEADER - TEST_DIMENSIONS);
	check_payload(bytes, sizeof(bytes), true);
	(void)printf("image_vp8_test: %u failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
