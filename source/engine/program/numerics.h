/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * numerics.h: the numerics a program is planned and run under: the profile and the order of the products, the order of
 * class 80's sums, and the numerics a start names (exact, relaxed or fast).
 */
#ifndef NUMERICS_H
#define NUMERICS_H

/* The two precision profiles (most precise; fastest without losing quality) and the order of the additions of a
 * product (the profile's fixed order, or the reference's). */
enum linear_profile_code {
	LINEAR_PROFILE_PRECISION = 0,
	LINEAR_PROFILE_SPEED = 1
};
enum linear_order_code { LINEAR_ORDER_FIXED = 0, LINEAR_ORDER_REFERENCE = 1 };

/* The CMP trunk order is pinned at startup. Reference keeps thin launches through 8 rows and takes the ordered
 * wide instance above them; relaxed takes the measured decode/wide forms where the load proved the scale fold. */
enum cmp_order_code { CMP_ORDER_REFERENCE = 0, CMP_ORDER_RELAXED = 1 };

enum numerics_code { NUMERICS_EXACT, NUMERICS_RELAXED, NUMERICS_FAST };

#endif
