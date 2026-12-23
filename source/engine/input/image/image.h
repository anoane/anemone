/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Bounded image decoding and the generic resize; a model's processor (struct image_processor) plans and
 * prepares its patches. Host C11 only.
 * Decode recognizes the bytes, never a declared type: PNG (every color type and depth, Adam7; an APNG's default
 * image), Huffman JPEG of 8-bit samples (baseline, extended and progressive), lossy and lossless WebP (an
 * animation's first frame), GIF (its first frame) and uncompressed 24/32-bit BMP. What is transparent shows
 * IMAGE_BACKGROUND, as the model's serving recipe blends it; an opaque image is Pillow's convert("RGB"), which drops
 * transparency (so does the model's reference processor: black text on a transparent ground turns black on black).
 * A BMP's fourth byte is no opacity. No EXIF orientation is applied (nor by the reference processor).
 * No I/O, external libraries or metadata execution. Decode owns a fresh RGB8 allocation; destroy releases it.
 * Failed calls leave scalar outputs untouched. Buffers being filled are unspecified after failure. Critical PNG
 * CRCs, zlib checksums and all entropy/dimension bounds are checked before success. A decode holds at most
 * IMAGE_MAX_DECOMPRESSED_BYTES of planes besides its RGB result (3 bytes a pixel).
 */
#ifndef IMAGE_H
#define IMAGE_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "common/status.h"

#define IMAGE_MAX_BYTES 16777216u /* 16 MiB of encoded image */
#define IMAGE_MAX_IMAGES \
	256u /* a request's: the encoder windows them (step_images.h), host memory bounds them */
#define IMAGE_MAX_DIMENSION 32768u
#define IMAGE_MAX_PIXELS 33554432u /* 32 Mi pixels: an 8K UHD or 6K screen */
#define IMAGE_MAX_DECOMPRESSED_BYTES \
	402653184u /* 384 MiB: 16-bit RGBA PNG rows at IMAGE_MAX_PIXELS */
#define IMAGE_MAX_JPEG_SCANS \
	256u /* a JPEG's scans, each walking its components' blocks; libjpeg's progressive scripts use 10 */
#define IMAGE_MAX_REQUEST_PIXELS \
	1073741824u /* 1 Gi pixels: a request's images together, which one worker decodes: 256 of 4 Mi each */
#define IMAGE_MAX_REQUEST_BYTES \
	2147483648u /* 2 GiB: a request's original bytes and prepared patches in host memory */

#define IMAGE_LOW_DETAIL_SIDE \
	512u /* detail low: the longer side its plan starts from (the model's serving recipe) */
#define IMAGE_LEAST_TOKENS 64u /* --image_tokens' least */
#define IMAGE_MOST_TOKENS \
	1024u /* its most and default; a model's processor keeps its own most under it */
#define IMAGE_BACKGROUND 253u /* each channel behind a transparent pixel */
#define IMAGE_OPAQUE 255u
#define IMAGE_BLEND_ROUND 127u /* half of IMAGE_OPAQUE: to the nearest */

struct image_rgb {
	uint8_t *pixels;
	uint32_t width;
	uint32_t height;
};
/* What a request and its server ask of an image's plan; 0 asks nothing */
struct image_limits {
	uint32_t most_side; /* a longer side is planned as if the image had been reduced to it, aspect kept */
	uint32_t most_tokens; /* the image's tokens in the prompt, under the model's own most */
};
struct image_plan {
	struct image_limits limits; /* those it was planned under */
	uint32_t width;
	uint32_t height;
	uint32_t vit_height;
	uint32_t vit_width;
	uint32_t llm_height;
	uint32_t llm_width;
	uint32_t token_count;
	size_t patch_elements;
};
/* The refusal for bytes decode failed on: the format, its coding or its oversized dimensions, by name */
const char *image_decode_error(const uint8_t *bytes, size_t count,
			       result_status status);
/* The pixels a recognized header declares (a WebP's: its first chunk that gives dimensions), 0 where it declares
 * none, and whether its dimensions are past IMAGE_MAX_DIMENSION or IMAGE_MAX_PIXELS */
uint64_t image_declared_pixels(const uint8_t *bytes, size_t count);
bool image_oversized(const uint8_t *bytes, size_t count);
/* Whether bytes are a JPEG of more than IMAGE_MAX_JPEG_SCANS scans, refused before any decode work */
bool image_over_scans(const uint8_t *bytes, size_t count);
MUST_CHECK result_status image_decode(const void *bytes, size_t byte_count,
				      struct image_rgb *image_out);
void image_rgb_destroy(struct image_rgb *image);
/* A color of opacity alpha over IMAGE_BACKGROUND; an opaque one is itself */
static inline uint8_t image_blend(unsigned color, unsigned alpha)
{
	return (uint8_t)((color * alpha +
			  IMAGE_BACKGROUND * (IMAGE_OPAQUE - alpha) +
			  IMAGE_BLEND_ROUND) /
			 IMAGE_OPAQUE);
}
/* A model's image processor, which a request's preparation calls on an image worker: a decoded image's plan under
 * the limits (its grids, patch elements and tokens; STATUS_INVALID_ARGUMENT past the model's bounds) and its patches */
struct image_processor {
	MUST_CHECK result_status (*plan)(uint32_t width, uint32_t height,
					 struct image_limits limits,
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
