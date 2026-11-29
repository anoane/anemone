/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * test_numerics.h: the double precision and the FP16 of the tests' host references: a square root, an exponential, a
 * cosine and sine, the value of an FP16 and its nearest, ordinals and a last place. Test support: no part of the
 * engine.
 *
 * Contract:
 *   - No function of the mathematics library is called (the tests are linked without it): the square root is
 *     Newton's, the exponential and the cosine and sine are their series after an exact reduction of the argument,
 *     each within a few places of a double, far below the last place of a float32.
 *   - FP16 is IEEE binary16. test_half_nearest rounds a double once: to nearest, a tie to even, to infinity from
 *     65520, a not-a-number to TEST_HALF_NOT_A_NUMBER, the sign of a zero kept. An ordinal is a whole number one
 *     apart for neighbouring values and 0 for both zeros, of an FP16 or a float32: a difference in last places.
 */
#ifndef TEST_NUMERICS_H
#define TEST_NUMERICS_H

#include <stdint.h>

#define TEST_HALF_NOT_A_NUMBER 0x7E00u

double test_square_root(double value); /* of a value above zero */
double test_exponential(double value); /* 0 below -700 */
void test_cosine_sine(double angle, double *cosine_out, double *sine_out);

double test_half_value(uint16_t bits);
uint16_t test_half_nearest(double value);
int32_t test_half_ordinal(uint16_t bits);
int32_t test_float_ordinal(float value);
/* The distance from a value to the next of a format of fraction_bits bits whose normal numbers begin at
 * 2^smallest_exponent: bfloat16 (7, -126), FP16 (10, -14), float32 (23, -126). */
double test_last_place(double value, int32_t fraction_bits,
		       int32_t smallest_exponent);

#endif
