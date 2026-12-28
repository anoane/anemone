/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_math.h: the arithmetic of a FITQ 2.0 product but for its integer sums, and of the experts' activation and row
 * sums: one source for the cards' kernels and the host's reference, the same bits on both. C11 and CUDA, FP32 with
 * correctly rounded operations and explicit fused ones (no contraction: --fmad=false, ISO C).
 *
 * Contract:
 *   - The transform of 128 values: butterflies of strides 1, 2, 4 ... 64, a + b at the lower place, a - b at the
 *     upper, no factor (the matrices' row scales hold both rotations': fitq2_moe_records.h). An operand is the
 *     transform of a block's values times their input signs; an output's values are the transform of the product's 128
 *     outputs, times their output signs.
 *   - A8: a block's step is the smallest power of two that is no less than max(its largest magnitude, 1e-8) / 127, and
 *     no less than the floor (0: none); its codes the values times 1 / step, rounded to the nearest whole number, ties
 *     to even: within -127 .. 127. (The format's own step is the quotient itself, engine/formats/fitq/fitq2_codes.h.)
 *   - A block's quantum is step / unit, 2^k, and 0 where the step is under the unit (fitq2_quantum):
 *       a normed row (the input of gate and up): the unit is the floor, 2^-8 of the largest step a row of the layer's
 *       norm can have (fitq2_step_floor), so k is 0 to 8 and no block waits for another;
 *       any other row (down's, a dense matrix's): no floor, the unit 2^-7 of the row's largest step (fitq2_unit), so k
 *       is 7 down to 0, and a block further below counts 0: its values are all under half of the largest step.
 *   - An output is row scale x ((unit / 2) x FP32(sum_b quantum_b (2 S_b - centre_x2 T_b))), S_b the sum of value x
 *     code over block b, T_b that of the codes. THE ROUNDINGS, here and nowhere else (fitq2_output): the sum is a whole
 *     number, exact; its conversion to FP32 rounds once, to nearest, ties to even; unit / 2 is a power of two, exact;
 *     the row scale's product rounds once.
 *   - Where the sum is held: in 32 bits where fitq2_normed_sum_is_wide or fitq2_row_sum_is_wide say false of the code
 *     and the inputs, else in 64 (or in parts that make the same number). A 32-bit sum may leave its range on the way
 *     and comes back: in C it is added in unsigned arithmetic (fitq2_sum_add); the cards' integers wrap.
 *   - The activation: gate and up within the limit (gate from above), gate / (1 + exp(-gate)) x up. The exponential is
 *     ours: n = rint(x / ln 2), x - n ln 2 in two fused steps, a polynomial of degree 6 (relative error 4e-9 before
 *     its rounding), times 2^n; x is held within +-87 first.
 *   - A row's sum: from 0, slot by slot, sum + (value x sign) x route weight, fused.
 */
#ifndef FITQ2_MATH_H
#define FITQ2_MATH_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "common/record_layout.h"

#ifdef __CUDACC__
#define FITQ2_FUNCTION __host__ __device__ static __forceinline__
#else
#define FITQ2_FUNCTION static inline
#endif

#define FITQ2_LEAST_PEAK 1e-8f
#define FITQ2_MOST_CODE 127.0f
#define FITQ2_MOST_CODE_VALUE 127ull
#define FITQ2_TRANSFORM 128u
#define FITQ2_TWICE 2
#define FITQ2_EXPONENT_FIELD 0x7F800000u
#define FITQ2_FRACTION_FIELD 0x007FFFFFu
#define FITQ2_FIELD_SHIFT 23u
#define FITQ2_FIELD_BIAS 127
#define FITQ2_NORMED_SHIFT 8u /* k at most, of a normed row */
#define FITQ2_ROW_SHIFT 7u /* of any other */
#define FITQ2_QUANTUM_SHIFTS 31u /* an int32's powers of two */
#define FITQ2_HALF 0.5f
#define FITQ2_HALF_SIGN \
	0x8000u /* an FP16's sign bit, and its way to an FP32's */
#define FITQ2_HALF_SHIFT 16u
/* A sum's largest magnitude. |2 value - centre_x2| is at most centre_x2 for every code, a code at most 127.
 * A row with its own unit: every input at both, every k at its largest.
 * A normed row, x_i / rms(x) w_i: its transform's norm is at most sqrt(128 inputs) max|w|, that of a matrix's row
 * sqrt(inputs) centre_x2 (Cauchy and Schwarz); the unit is at least 2^-8 / 127 of sqrt(inputs) max|w|, since a block's
 * weights have a norm of at least their largest: so centre_x2 127 2^8 sqrt(128 inputs), and half a step of rounding a
 * code. FITQ2_NORMED_ROOT: sqrt(128 inputs) rounded up, for FITQ2_NORMED_INPUTS. */
#define FITQ2_ROW_SUM_MOST(centre_x2, inputs)            \
	((uint64_t)(centre_x2) * FITQ2_MOST_CODE_VALUE * \
	 (1ull << FITQ2_ROW_SHIFT) * (inputs))
#define FITQ2_NORMED_INPUTS 5120ull
#define FITQ2_NORMED_ROOT 810ull
#define FITQ2_NORMED_SUM_MOST(centre_x2)                         \
	((uint64_t)(centre_x2) *                                 \
	 (FITQ2_MOST_CODE_VALUE * (1ull << FITQ2_NORMED_SHIFT) * \
		  FITQ2_NORMED_ROOT +                            \
	  (1ull << (FITQ2_NORMED_SHIFT - 1u)) * FITQ2_NORMED_INPUTS))
RECORD_HOLDS(FITQ2_NORMED_ROOT *FITQ2_NORMED_ROOT >=
	     (uint64_t)FITQ2_TRANSFORM * FITQ2_NORMED_INPUTS);
/* fq0p5 to fq4p5, whose largest centre_x2 is 57, fit in 32 bits for the experts' matrices: gate's and up's normed rows
 * and down's 2,304 inputs (and no more than these) */
#define FITQ2_NARROW_CENTRE_X2 57ull
#define FITQ2_DOWN_INPUTS 2304ull
RECORD_HOLDS(FITQ2_NORMED_SUM_MOST(FITQ2_NARROW_CENTRE_X2) <= INT32_MAX);
RECORD_HOLDS(FITQ2_ROW_SUM_MOST(FITQ2_NARROW_CENTRE_X2, FITQ2_DOWN_INPUTS) <=
	     INT32_MAX);
/* plain8's, the largest there is, over more inputs than any matrix has */
#define FITQ2_WIDEST_CENTRE_X2 256ull
#define FITQ2_MOST_INPUTS 32768ull
RECORD_HOLDS(FITQ2_ROW_SUM_MOST(FITQ2_WIDEST_CENTRE_X2, FITQ2_MOST_INPUTS) <=
	     INT64_MAX);

#define FITQ2_EXP_MOST 87.0f
#define FITQ2_EXP_PER_LN2 0x1.715476p+0f
#define FITQ2_LN2_HIGH 0x1.62e400p-1f
#define FITQ2_LN2_LOW 0x1.7f7d1cp-20f
#define FITQ2_EXP_2 0x1.fffffcp-2f
#define FITQ2_EXP_3 0x1.555492p-3f
#define FITQ2_EXP_4 0x1.5558f2p-5f
#define FITQ2_EXP_5 0x1.123a20p-7f
#define FITQ2_EXP_6 0x1.6a23cep-10f

FITQ2_FUNCTION uint32_t fitq2_bits_of(float value)
{
	uint32_t bits;
	memcpy(&bits, &value, sizeof(bits));
	return bits;
}
FITQ2_FUNCTION float fitq2_float_of(uint32_t bits)
{
	float value;
	memcpy(&value, &bits, sizeof(value));
	return value;
}

/* The value times a stored sign, FP16 +-1 */
FITQ2_FUNCTION float fitq2_signed(float value, uint32_t half_sign)
{
	return fitq2_float_of(fitq2_bits_of(value) ^
			      (half_sign & FITQ2_HALF_SIGN)
				      << FITQ2_HALF_SHIFT);
}

/* 2^shift times a power of two */
FITQ2_FUNCTION float fitq2_power_shifted(float power, int32_t shift)
{
	return fitq2_float_of(fitq2_bits_of(power) +
			      ((uint32_t)shift << FITQ2_FIELD_SHIFT));
}
/* A block's step, from its values' largest magnitude; floor: a layer's (fitq2_step_floor), or 0 */
FITQ2_FUNCTION float fitq2_step(float peak, float floor)
{
	const float quotient =
		(peak > FITQ2_LEAST_PEAK ? peak : FITQ2_LEAST_PEAK) /
		FITQ2_MOST_CODE;
	/* up to the next power of two, unless it is one */
	const float step = fitq2_float_of(
		(fitq2_bits_of(quotient) + FITQ2_FRACTION_FIELD) &
		FITQ2_EXPONENT_FIELD);
	return step > floor ? step : floor;
}
/* The floor of a layer whose rows' peaks are at most bound: the unit of its gates' and ups' sums */
FITQ2_FUNCTION float fitq2_step_floor(float bound)
{
	return fitq2_power_shifted(fitq2_step(bound, 0.0f),
				   -(int32_t)FITQ2_NORMED_SHIFT);
}
/* The unit of any other row, from its largest step */
FITQ2_FUNCTION float fitq2_unit(float largest_step)
{
	return fitq2_power_shifted(largest_step, -(int32_t)FITQ2_ROW_SHIFT);
}
/* A value's code, inverse 1 / step */
FITQ2_FUNCTION int32_t fitq2_code_of_value(float value, float inverse)
{
	return (int32_t)rintf(value * inverse);
}
/* A step's quantum: 2^k, k the binades from the unit up to it, FITQ2_NORMED_SHIFT at most; 0 below the unit, and where
 * a block that is not finite has its step past an int32's binades */
FITQ2_FUNCTION int32_t fitq2_quantum(float step, float unit)
{
	const uint32_t shift = (fitq2_bits_of(step) >> FITQ2_FIELD_SHIFT) -
			       (fitq2_bits_of(unit) >> FITQ2_FIELD_SHIFT);
	return shift < FITQ2_QUANTUM_SHIFTS ? 1 << shift : 0;
}
/* Whether a sum needs more than 32 bits: over a normed row, and over a row with a unit of its own */
FITQ2_FUNCTION bool fitq2_normed_sum_is_wide(uint32_t centre_x2)
{
	return FITQ2_NORMED_SUM_MOST(centre_x2) > INT32_MAX;
}
FITQ2_FUNCTION bool fitq2_row_sum_is_wide(uint32_t centre_x2, uint32_t inputs)
{
	return FITQ2_ROW_SUM_MOST(centre_x2, inputs) > INT32_MAX;
}
/* A 32-bit sum and one more block's quantum x (2 S - centre_x2 T): modulo 2^32, right at the end */
FITQ2_FUNCTION uint32_t fitq2_sum_add(uint32_t sum, int32_t quantum,
				      int32_t twice_block)
{
	return sum + (uint32_t)quantum * (uint32_t)twice_block;
}
/* An output from the whole sum of its row: the roundings (contract); of 32 bits and of 64, the same for a number both
 * hold */
FITQ2_FUNCTION float fitq2_output(int32_t sum, float unit, float row_scale)
{
	return row_scale * (FITQ2_HALF * unit * (float)sum);
}
FITQ2_FUNCTION float fitq2_wide_output(int64_t sum, float unit, float row_scale)
{
	return row_scale * (FITQ2_HALF * unit * (float)sum);
}

FITQ2_FUNCTION float fitq2_exp(float x)
{
	const float held = x > FITQ2_EXP_MOST  ? FITQ2_EXP_MOST :
			   x < -FITQ2_EXP_MOST ? -FITQ2_EXP_MOST :
						 x;
	const float twos = rintf(held * FITQ2_EXP_PER_LN2);
	const float r =
		fmaf(twos, -FITQ2_LN2_LOW, fmaf(twos, -FITQ2_LN2_HIGH, held));
	float sum = fmaf(FITQ2_EXP_6, r, FITQ2_EXP_5);
	sum = fmaf(sum, r, FITQ2_EXP_4);
	sum = fmaf(sum, r, FITQ2_EXP_3);
	sum = fmaf(sum, r, FITQ2_EXP_2);
	sum = fmaf(sum, r, 1.0f);
	sum = fmaf(sum, r, 1.0f);
	return sum * fitq2_float_of((uint32_t)((int32_t)twos + FITQ2_FIELD_BIAS)
				    << FITQ2_FIELD_SHIFT);
}
/* The hidden value of an expert from its gate's and up's; limit 0: none */
FITQ2_FUNCTION float fitq2_hidden(float gate, float up, float limit)
{
	const bool is_limited = limit > 0.0f;
	const float gated = is_limited && gate > limit ? limit : gate,
		    upped = is_limited && up > limit  ? limit :
			    is_limited && up < -limit ? -limit :
							up;
	return gated / (1.0f + fitq2_exp(-gated)) * upped;
}
/* A row's sum with one more route's value, its sign applied */
FITQ2_FUNCTION float fitq2_row_sum(float sum, float value, float route_weight)
{
	return fmaf(value, route_weight, sum);
}

#ifndef __CUDACC__
/* The host's transform of 128 values in place */
static inline void fitq2_transform(float *values)
{
	for (uint32_t stride = 1; stride < FITQ2_TRANSFORM;
	     stride *= FITQ2_TWICE)
		for (uint32_t at = 0; at < FITQ2_TRANSFORM; at++)
			if ((at & stride) == 0) {
				const float low = values[at],
					    high = values[at + stride];
				values[at] = low + high;
				values[at + stride] = low - high;
			}
}
/* The host's operand of a block, transformed already: its codes, step and codes' sum */
static inline float fitq2_block_codes(const float *values, float floor,
				      int8_t *codes, int32_t *sum)
{
	float peak = 0.0f;
	for (uint32_t at = 0; at < FITQ2_TRANSFORM; at++)
		peak = fmaxf(peak, fabsf(values[at]));
	const float step = fitq2_step(peak, floor), inverse = 1.0f / step;
	*sum = 0;
	for (uint32_t at = 0; at < FITQ2_TRANSFORM; at++) {
		codes[at] = (int8_t)fitq2_code_of_value(values[at], inverse);
		*sum += codes[at];
	}
	return step;
}
#endif

#endif
