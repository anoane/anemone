/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "image.h"
#define RESIZE_CUBIC_SUPPORT 2.0
#define RESIZE_CUBIC_A (-0.5)
#define RESIZE_CUBIC_OUTER_SHIFT 5.0
#define RESIZE_CUBIC_OUTER_LINEAR 8.0
#define RESIZE_CUBIC_OUTER_CONSTANT 4.0
#define RESIZE_CUBIC_INNER_QUADRATIC (-2.5)
#define RESIZE_CUBIC_INNER_CUBIC 1.5
#define RESIZE_SAMPLE_MAXIMUM 255
#define BF16_SHIFT 16u
#define BF16_ROUND_BIAS 32767u
#define FLOAT_EXPONENT_MASK UINT32_C(0x7f800000)
#define FLOAT_MANTISSA_MASK UINT32_C(0x007fffff)
#define BF16_QUIET_NAN UINT32_C(0x0040)
static double resize_cubic(double position)
{
	position = fabs(position);
	if (position < 1.0)
		return ((RESIZE_CUBIC_INNER_CUBIC * position +
			 RESIZE_CUBIC_INNER_QUADRATIC) *
			position) *
			       position +
		       1.0;
	if (position < RESIZE_CUBIC_SUPPORT)
		return (((position - RESIZE_CUBIC_OUTER_SHIFT) * position +
			 RESIZE_CUBIC_OUTER_LINEAR) *
				position -
			RESIZE_CUBIC_OUTER_CONSTANT) *
		       RESIZE_CUBIC_A;
	return 0;
}
void resize_axis_destroy(struct resize_axis *axis)
{
	free(axis->coefficients);
	free(axis->starts);
	free(axis->counts);
	*axis = (struct resize_axis){ 0 };
}
MUST_CHECK result_status resize_axis_prepare(uint32_t source_size,
					     uint32_t target_size,
					     struct resize_axis *axis_out)
{
	double scale = (double)source_size / target_size;
	double filter_scale = scale < 1.0 ? 1.0 : scale;
	double support = RESIZE_CUBIC_SUPPORT * filter_scale;
	double inverse_filter_scale = 1.0 / filter_scale;
	uint32_t kernel = (uint32_t)ceil(support) * RESIZE_PAIR + 1u;
	struct resize_axis axis = { .kernel = kernel };
	axis.coefficients = malloc((size_t)target_size * kernel *
				   sizeof(*axis.coefficients));
	axis.starts = malloc((size_t)target_size * sizeof(*axis.starts));
	axis.counts = malloc((size_t)target_size * sizeof(*axis.counts));
	double *weights = malloc((size_t)kernel * sizeof(*weights));
	if (axis.coefficients == NULL || axis.starts == NULL ||
	    axis.counts == NULL || weights == NULL) {
		free(weights);
		resize_axis_destroy(&axis);
		return STATUS_OUT_OF_MEMORY;
	}
	for (uint32_t target = 0; target < target_size; ++target) {
		double center = ((double)target + RESIZE_HALF) * scale;
		int64_t first = (int64_t)(center - support + RESIZE_HALF);
		int64_t last = (int64_t)(center + support + RESIZE_HALF);
		if (first < 0)
			first = 0;
		if (last > source_size)
			last = source_size;
		uint32_t count = (uint32_t)(last - first);
		double total = 0;
		for (uint32_t offset = 0; offset < count; ++offset) {
			weights[offset] =
				resize_cubic(((double)offset + (double)first -
					      center + RESIZE_HALF) *
					     inverse_filter_scale);
			total += weights[offset];
		}
		axis.starts[target] = (uint32_t)first;
		axis.counts[target] = count;
		for (uint32_t offset = 0; offset < count; ++offset) {
			double weight = weights[offset] / total;
			axis.coefficients[(size_t)target * kernel + offset] =
				(int32_t)(weight * RESIZE_COEFFICIENT_SCALE +
					  (weight < 0 ? -RESIZE_HALF :
							RESIZE_HALF));
		}
	}
	free(weights);
	*axis_out = axis;
	return STATUS_OK;
}
uint8_t resize_finish(int64_t sum)
{
	/* Division emulates arithmetic right shift even for a negative cubic lobe. */
	if (sum <= 0)
		return 0;
	int64_t value = sum / RESIZE_COEFFICIENT_SCALE;
	return (uint8_t)(value > RESIZE_SAMPLE_MAXIMUM ? RESIZE_SAMPLE_MAXIMUM :
							 value);
}
uint32_t resize_round_even(double value)
{
	double integral = floor(value);
	double fraction = value - integral;
	uint32_t result = (uint32_t)integral;
	if (fraction > RESIZE_HALF ||
	    (fraction == RESIZE_HALF && (result & 1u) != 0))
		++result;
	return result;
}
uint16_t resize_bfloat16(float value)
{
	uint32_t bits;
	memcpy(&bits, &value, sizeof(bits));
	if ((bits & FLOAT_EXPONENT_MASK) == FLOAT_EXPONENT_MASK &&
	    (bits & FLOAT_MANTISSA_MASK) != 0)
		return (uint16_t)((bits >> BF16_SHIFT) | BF16_QUIET_NAN);
	bits += BF16_ROUND_BIAS + ((bits >> BF16_SHIFT) & 1u);
	return (uint16_t)(bits >> BF16_SHIFT);
}
