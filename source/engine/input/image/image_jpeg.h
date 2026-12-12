/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef IMAGE_JPEG_H
#define IMAGE_JPEG_H
#include <stdbool.h>
#include "image.h"
MUST_CHECK result_status image_jpeg_decode(const uint8_t *bytes,
					   size_t byte_count,
					   struct image_rgb *image_out);
/* The coding a JPEG that decode refused as unsupported uses, as a refusal message */
const char *image_jpeg_unsupported(const uint8_t *bytes, size_t byte_count);
/* Whether a JPEG holds more than IMAGE_MAX_JPEG_SCANS scans, which decode refuses before decoding any */
bool image_jpeg_over_scans(const uint8_t *bytes, size_t byte_count);
/* The first frame's declared dimensions; false without a frame header */
bool image_jpeg_dimensions(const uint8_t *bytes, size_t byte_count,
			   uint32_t *width_out, uint32_t *height_out);
#endif
