/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Bounded image decoding and the generic resize; a model's processor (struct image_processor) plans and
 * prepares its patches. Host C11 only.
 * Decode accepts PNG (all standard depths/types, Adam7) and 8-bit baseline JPEG.
 * No I/O, external libraries, metadata execution or implicit orientation is performed.
 * Decode owns a fresh RGB8 allocation; destroy releases it. Failed calls leave scalar
 * outputs untouched. Buffers being filled are unspecified after failure. PNG CRC,
 * zlib checksums and all entropy/dimension bounds are checked before success.
 */
#ifndef IMAGE_H
#define IMAGE_H
#include <stddef.h>
#include <stdint.h>
#include "common/status.h"

#define IMAGE_MAX_BYTES 8388608u /* 8 MiB */
#define IMAGE_MAX_IMAGES 8u
#define IMAGE_MAX_DIMENSION 32768u
#define IMAGE_MAX_PIXELS 16777216u /* 16 Mi pixels */
#define IMAGE_MAX_DECOMPRESSED_BYTES 134217728u /* 128 MiB */

struct image_rgb {
	uint8_t *pixels;
	uint32_t width;
	uint32_t height;
};
struct image_plan {
	uint32_t width;
	uint32_t height;
	uint32_t vit_height;
	uint32_t vit_width;
	uint32_t llm_height;
	uint32_t llm_width;
	uint32_t token_count;
	size_t patch_elements;
};
MUST_CHECK result_status image_decode(const void *bytes, size_t byte_count,
				      struct image_rgb *image_out);
void image_rgb_destroy(struct image_rgb *image);
/* A model's image processor, which a request's preparation calls on the server thread: a decoded image's plan (its
 * grids, patch elements and tokens; STATUS_INVALID_ARGUMENT past the model's bounds) and its patches */
struct image_processor {
	MUST_CHECK result_status (*plan)(uint32_t width, uint32_t height,
					 struct image_plan *plan_out);
	MUST_CHECK result_status (*preprocess)(const struct image_rgb *image,
					       const struct image_plan *plan,
					       uint16_t *patches_out,
					       size_t patch_capacity);
};

#define RESIZE_PAIR 2u
#define RESIZE_HALF 0.5
#define RESIZE_COEFFICIENT_BITS 22u
#define RESIZE_COEFFICIENT_SCALE (1u << RESIZE_COEFFICIENT_BITS)

struct resize_axis {
	int32_t *coefficients;
	uint32_t *starts;
	uint32_t *counts;
	uint32_t kernel;
};
void resize_axis_destroy(struct resize_axis *axis);
MUST_CHECK result_status resize_axis_prepare(uint32_t source_size,
					     uint32_t target_size,
					     struct resize_axis *axis_out);
uint8_t resize_finish(int64_t sum);
uint32_t resize_round_even(double value);
uint16_t resize_bfloat16(float value);

#endif
