/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef IMAGE_BITMAP_H
#define IMAGE_BITMAP_H
#include "image.h"

/* First GIF frame on its logical screen, or uncompressed BGR/BGRX BMP. */
MUST_CHECK result_status image_gif_decode(const uint8_t *bytes,
					  size_t byte_count,
					  struct image_rgb *image_out);
MUST_CHECK result_status image_bmp_decode(const uint8_t *bytes,
					  size_t byte_count,
					  struct image_rgb *image_out);
#endif
