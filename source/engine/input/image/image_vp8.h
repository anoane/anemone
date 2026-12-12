/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef IMAGE_VP8_H
#define IMAGE_VP8_H
#include "image.h"

/* A VP8 key frame without its RIFF chunk header or padding. */
MUST_CHECK result_status image_vp8_decode(const uint8_t *bytes,
					  size_t byte_count,
					  struct image_rgb *image_out);
#endif
