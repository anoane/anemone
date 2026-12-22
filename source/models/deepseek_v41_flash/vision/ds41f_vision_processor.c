/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_vision_processor.c: the model's image processor: the grid plan and the patch preprocessing over the generic
 * resize.
 */
#include "ds41f_vision_processor.h"

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

#include "engine/input/image/image.h"
#include "common/status.h"

#define RESIZE_QUARTER 0.25
#define RESIZE_PAD_VALUE 127u
#define RESIZE_SAMPLE_DIVISOR 255.0f
#define RESIZE_NORMALIZE_OFFSET 0.5f
#define RESIZE_NORMALIZE_DIVISOR 0.5f
static bool image_plan_equal(const struct image_plan *left,
			     const struct image_plan *right)
{
	return left->width == right->width && left->height == right->height &&
	       left->vit_width == right->vit_width &&
	       left->vit_height == right->vit_height &&
	       left->llm_width == right->llm_width &&
	       left->llm_height == right->llm_height &&
	       left->token_count == right->token_count &&
	       left->patch_elements == right->patch_elements;
}

static uint32_t reduced(uint32_t side, double ratio)
{
	const uint32_t rounded = (uint32_t)round(side * ratio);
	return rounded != 0 ? rounded : 1u;
}

static void limit_side(uint32_t *width, uint32_t *height, uint32_t most_side)
{
	const uint32_t side = *width > *height ? *width : *height;
	if (most_side == 0 || side <= most_side)
		return;
	const double ratio = (double)most_side / side;
	*width = reduced(*width, ratio);
	*height = reduced(*height, ratio);
}

MUST_CHECK result_status ds41f_image_grid(uint32_t width, uint32_t height,
					  struct image_limits limits,
					  struct image_plan *plan_out)
{
	if (plan_out == NULL || width == 0 || height == 0 ||
	    width > IMAGE_MAX_DIMENSION || height > IMAGE_MAX_DIMENSION ||
	    (uint64_t)width * height > IMAGE_MAX_PIXELS)
		return STATUS_INVALID_ARGUMENT;
	const uint32_t most_tokens =
		limits.most_tokens != 0 &&
				limits.most_tokens < DS41F_IMAGE_MAX_TOKENS ?
			limits.most_tokens :
			DS41F_IMAGE_MAX_TOKENS;
	if (most_tokens < IMAGE_LEAST_TOKENS)
		return STATUS_INVALID_ARGUMENT;
	limit_side(&width, &height, limits.most_side);
	if ((uint64_t)width * height < DS41F_IMAGE_MIN_PIXELS) {
		double ratio = sqrt((double)DS41F_IMAGE_MIN_PIXELS /
				    ((double)width * height));
		width = (uint32_t)((double)width * ratio);
		height = (uint32_t)((double)height * ratio);
	}
	uint32_t best_width = ((width + DS41F_IMAGE_PATCH_SIZE - 1u) /
			       DS41F_IMAGE_PATCH_SIZE) *
			      DS41F_IMAGE_PATCH_SIZE;
	uint32_t best_height = ((height + DS41F_IMAGE_PATCH_SIZE - 1u) /
				DS41F_IMAGE_PATCH_SIZE) *
			       DS41F_IMAGE_PATCH_SIZE;
	uint32_t cell = DS41F_IMAGE_PATCH_SIZE * DS41F_IMAGE_DOWNSAMPLE;
	uint32_t llm_width = (best_width + cell - 1u) / cell;
	uint32_t llm_height = (best_height + cell - 1u) / cell;
	if ((uint64_t)llm_height * (llm_width + 1u) + RESIZE_PAIR >
	    most_tokens) {
		double aspect = (double)height / width;
		double maximum_width =
			sqrt((most_tokens - RESIZE_PAIR) / aspect +
			     RESIZE_QUARTER) -
			RESIZE_HALF;
		double maximum_height = maximum_width * aspect;
		if (maximum_width < 1.0) {
			best_height =
				((most_tokens - RESIZE_PAIR) / RESIZE_PAIR) *
				cell;
			best_width = cell;
		} else if (maximum_height < 1.0) {
			best_height = cell;
			best_width = (most_tokens - RESIZE_PAIR - 1u) * cell;
		} else {
			double horizontal = floor(maximum_width) * cell / width;
			double vertical = floor(maximum_height) * cell / height;
			double ratio = horizontal < vertical ? horizontal :
							       vertical;
			best_height = (uint32_t)floor(height * ratio /
						      DS41F_IMAGE_PATCH_SIZE) *
				      DS41F_IMAGE_PATCH_SIZE;
			best_width = (uint32_t)floor(width * ratio /
						     DS41F_IMAGE_PATCH_SIZE) *
				     DS41F_IMAGE_PATCH_SIZE;
		}
		llm_width = (best_width + cell - 1u) / cell;
		llm_height = (best_height + cell - 1u) / cell;
	}
	struct image_plan result = {
		.limits = limits,
		.width = best_width,
		.height = best_height,
		.vit_width = best_width / DS41F_IMAGE_PATCH_SIZE,
		.vit_height = best_height / DS41F_IMAGE_PATCH_SIZE,
		.llm_width = llm_width,
		.llm_height = llm_height,
		.token_count = llm_height * (llm_width + 1u) + RESIZE_PAIR,
		.patch_elements =
			(size_t)best_width * best_height * DS41F_IMAGE_CHANNELS
	};
	if (best_width == 0 || best_height == 0 ||
	    result.token_count > most_tokens ||
	    (uint64_t)result.vit_width * result.vit_height >
		    DS41F_IMAGE_MAX_PATCHES)
		return STATUS_INVALID_ARGUMENT;
	*plan_out = result;
	return STATUS_OK;
}
MUST_CHECK result_status ds41f_image_preprocess(const struct image_rgb *image,
						const struct image_plan *plan,
						uint16_t *patches_out,
						size_t patch_capacity)
{
	if (image == NULL || image->pixels == NULL || plan == NULL ||
	    patches_out == NULL)
		return STATUS_INVALID_ARGUMENT;
	struct image_plan expected;
	result_status status = ds41f_image_grid(image->width, image->height,
						plan->limits, &expected);
	if (status != STATUS_OK)
		return status;
	if (!image_plan_equal(plan, &expected) ||
	    patch_capacity < plan->patch_elements)
		return STATUS_INVALID_ARGUMENT;
	uint32_t resized_width = plan->width, resized_height = plan->height;
	uint32_t source_width = image->width, source_height = image->height;
	limit_side(&source_width, &source_height, plan->limits.most_side);
	double source_aspect = (double)source_width / source_height;
	double target_aspect = (double)plan->width / plan->height;
	if (source_aspect > target_aspect)
		resized_height = resize_round_even((double)source_height /
						   source_width * plan->width);
	else if (source_aspect < target_aspect)
		resized_width = resize_round_even((double)source_width /
						  source_height * plan->height);
	/* A token cap can shrink a line of pixels below one */
	resized_width += resized_width == 0;
	resized_height += resized_height == 0;
	uint32_t pad_left = resize_round_even(
		(double)(plan->width - resized_width) * RESIZE_HALF);
	uint32_t pad_top = resize_round_even(
		(double)(plan->height - resized_height) * RESIZE_HALF);
	size_t intermediate_bytes =
		(size_t)resized_width * image->height * DS41F_IMAGE_CHANNELS;
	if (intermediate_bytes > IMAGE_MAX_DECOMPRESSED_BYTES)
		return STATUS_INVALID_ARGUMENT;
	uint8_t *intermediate = malloc(intermediate_bytes);
	uint8_t *resized = malloc((size_t)resized_width * resized_height *
				  DS41F_IMAGE_CHANNELS);
	struct resize_axis horizontal = { 0 }, vertical = { 0 };
	if (intermediate == NULL || resized == NULL) {
		status = STATUS_OUT_OF_MEMORY;
		goto cleanup;
	}
	status = resize_axis_prepare(image->width, resized_width, &horizontal);
	if (status != STATUS_OK)
		goto cleanup;
	status = resize_axis_prepare(image->height, resized_height, &vertical);
	if (status != STATUS_OK)
		goto cleanup;
	for (uint32_t row = 0; row < image->height; ++row)
		for (uint32_t column = 0; column < resized_width; ++column)
			for (unsigned channel = 0;
			     channel < DS41F_IMAGE_CHANNELS; ++channel) {
				int64_t sum =
					RESIZE_COEFFICIENT_SCALE / RESIZE_PAIR;
				for (uint32_t offset = 0;
				     offset < horizontal.counts[column];
				     ++offset)
					sum += (int64_t)image->pixels
						       [((size_t)row *
								 image->width +
							 horizontal
								 .starts[column] +
							 offset) *
								DS41F_IMAGE_CHANNELS +
							channel] *
					       horizontal.coefficients
						       [(size_t)column *
								horizontal.kernel +
							offset];
				intermediate[((size_t)row * resized_width +
					      column) *
						     DS41F_IMAGE_CHANNELS +
					     channel] = resize_finish(sum);
			}
	for (uint32_t row = 0; row < resized_height; ++row)
		for (uint32_t column = 0; column < resized_width; ++column)
			for (unsigned channel = 0;
			     channel < DS41F_IMAGE_CHANNELS; ++channel) {
				int64_t sum =
					RESIZE_COEFFICIENT_SCALE / RESIZE_PAIR;
				for (uint32_t offset = 0;
				     offset < vertical.counts[row]; ++offset)
					sum += (int64_t)intermediate
						       [((size_t)(vertical.starts
									  [row] +
								  offset) *
								 resized_width +
							 column) *
								DS41F_IMAGE_CHANNELS +
							channel] *
					       vertical.coefficients
						       [(size_t)row *
								vertical.kernel +
							offset];
				resized[((size_t)row * resized_width + column) *
						DS41F_IMAGE_CHANNELS +
					channel] = resize_finish(sum);
			}
	for (uint32_t patch_row = 0; patch_row < plan->vit_height; ++patch_row)
		for (uint32_t patch_column = 0; patch_column < plan->vit_width;
		     ++patch_column)
			for (unsigned channel = 0;
			     channel < DS41F_IMAGE_CHANNELS; ++channel)
				for (uint32_t row = 0;
				     row < DS41F_IMAGE_PATCH_SIZE; ++row)
					for (uint32_t column = 0;
					     column < DS41F_IMAGE_PATCH_SIZE;
					     ++column) {
						uint32_t pixel_row =
							patch_row *
								DS41F_IMAGE_PATCH_SIZE +
							row;
						uint32_t pixel_column =
							patch_column *
								DS41F_IMAGE_PATCH_SIZE +
							column;
						unsigned sample =
							RESIZE_PAD_VALUE;
						if (pixel_row >= pad_top &&
						    pixel_row - pad_top <
							    resized_height &&
						    pixel_column >= pad_left &&
						    pixel_column - pad_left <
							    resized_width)
							sample = resized
								[((size_t)(pixel_row -
									   pad_top) *
									  resized_width +
								  pixel_column -
								  pad_left) *
									 DS41F_IMAGE_CHANNELS +
								 channel];
						float value =
							(float)sample /
							RESIZE_SAMPLE_DIVISOR;
						value = (value -
							 RESIZE_NORMALIZE_OFFSET) /
							RESIZE_NORMALIZE_DIVISOR;
						size_t output =
							(((((size_t)patch_row *
								    plan->vit_width +
							    patch_column) *
								   DS41F_IMAGE_CHANNELS +
							   channel) *
								  DS41F_IMAGE_PATCH_SIZE +
							  row) *
							 DS41F_IMAGE_PATCH_SIZE) +
							column;
						patches_out[output] =
							resize_bfloat16(value);
					}
	status = STATUS_OK;
cleanup:
	resize_axis_destroy(&horizontal);
	resize_axis_destroy(&vertical);
	free(intermediate);
	free(resized);
	return status;
}

const struct image_processor ds41f_image_processor = {
	.plan = ds41f_image_grid,
	.preprocess = ds41f_image_preprocess
};
