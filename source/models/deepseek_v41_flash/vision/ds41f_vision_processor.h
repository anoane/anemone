/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_vision_processor.h: the model's image processor: its patch geometry, the reference grid plan (min_pixels and
 * max_n_token, max_wh_ratio=None) and the BF16 patch preprocessing (centered RGB(127) padding, Pillow-compatible
 * bicubic filtering, uint8 rounding after each resize axis, float32 normalization, BF16 ties-to-even). A side limit
 * (detail low) shapes the grid as the serving recipe does, whose picture is first reduced to it; here the original is
 * resized to that grid at once.
 */
#ifndef DS41F_VISION_PROCESSOR_H
#define DS41F_VISION_PROCESSOR_H

#include <stddef.h>
#include <stdint.h>

#include "common/status.h"
#include "engine/input/image/image.h"

#define DS41F_IMAGE_PATCH_SIZE 14u
#define DS41F_IMAGE_CHANNELS 3u
#define DS41F_IMAGE_DOWNSAMPLE 3u
#define DS41F_IMAGE_MIN_PIXELS 295936u
#define DS41F_IMAGE_MAX_TOKENS 1024u
#define DS41F_IMAGE_PATCH_ELEMENTS 588u /* 3 channels of 14 by 14 pixels */
#define DS41F_IMAGE_MAX_PATCHES 9216u /* 1024 cells of 3 by 3 patches */
#define DS41F_IMAGE_TOKEN 129264u /* an image position's token in the prompt */
MUST_CHECK result_status ds41f_image_grid(uint32_t width, uint32_t height,
					  struct image_limits limits,
					  struct image_plan *plan_out);
MUST_CHECK result_status ds41f_image_preprocess(const struct image_rgb *image,
						const struct image_plan *plan,
						uint16_t *patches_out,
						size_t patch_capacity);

/* the encoder's processor: ds41f_image_grid and ds41f_image_preprocess */
extern const struct image_processor ds41f_image_processor;

#endif
