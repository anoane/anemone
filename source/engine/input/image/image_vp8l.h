/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef IMAGE_VP8L_H
#define IMAGE_VP8L_H
#include "image.h"

/* VP8L starts with a signature and dimensions. Compressed ALPH uses the same
 * stream without a header, its opacities (width * height, owned by the caller after success) in the green channel.
 * The RGB reader blends alpha over IMAGE_BACKGROUND where the header says the image has some. */
MUST_CHECK result_status image_vp8l_decode(const uint8_t *bytes,
					   size_t byte_count,
					   struct image_rgb *image_out);
MUST_CHECK result_status image_vp8l_alpha(const uint8_t *bytes,
					  size_t byte_count, uint32_t width,
					  uint32_t height, uint8_t **alpha_out);
#endif
