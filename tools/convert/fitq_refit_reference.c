/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_refit_reference.c: the row-scale refit's sums on the CPU (fitq_refit_reference.h).
 */
#include "fitq_refit_reference.h"

#include <stdlib.h>

#define WEIGHTED_ROWS 2 /* a row's q U and v U */
#define FIRST_PAIRING \
	(FITQ_REFIT_LANES / 2) /* the butterfly's first xor distance */
#define PAIRING_STEP 2 /* each distance half the one before */
enum { ACROSS, OWN, ENERGY, SUMS }; /* a row's three sums */

void fitq_refit_reference_u(long columns, const float *factor,
			    const float *blocks, float *u)
{
	for (long i = 0; i < columns; i++)
		for (long j = 0; j < columns; j++)
			u[i * columns + j] = fitq_refit_u_entry(columns, factor,
								blocks, i, j);
}

int fitq_refit_reference_rows(long columns, const float *values,
			      const uint8_t *codes, float centre,
			      const float *u, long first, long count,
			      double *across, double *own, double *energy)
{
	float *weighted =
		calloc((size_t)(WEIGHTED_ROWS * columns), sizeof *weighted);
	if (!weighted)
		return -1;
	for (long row = first; row < first + count; row++) {
		float *of_codes = weighted, *of_values = weighted + columns;
		for (long j = 0; j < WEIGHTED_ROWS * columns; j++)
			weighted[j] = 0.0f;
		for (long i = 0; i < columns; i++) {
			const float q = (float)codes[row * columns + i] -
					centre,
				    v = values[row * columns + i];
			const float *u_row = u + i * columns;
			for (long j = i; j < columns; j++) {
				of_codes[j] = fmaf(q, u_row[j], of_codes[j]);
				of_values[j] = fmaf(v, u_row[j], of_values[j]);
			}
		}
		double sums[SUMS][FITQ_REFIT_LANES] = { { 0.0 } };
		for (long j = 0; j < columns; j++) {
			const double q = (double)of_codes[j],
				     v = (double)of_values[j];
			sums[ACROSS][j % FITQ_REFIT_LANES] += q * v;
			sums[OWN][j % FITQ_REFIT_LANES] += q * q;
			sums[ENERGY][j % FITQ_REFIT_LANES] += v * v;
		}
		for (int distance = FIRST_PAIRING; distance;
		     distance /= PAIRING_STEP)
			for (int sum = 0; sum < SUMS; sum++) {
				double paired[FITQ_REFIT_LANES];
				for (int lane = 0; lane < FITQ_REFIT_LANES;
				     lane++)
					paired[lane] =
						sums[sum][lane] +
						sums[sum][lane ^ distance];
				for (int lane = 0; lane < FITQ_REFIT_LANES;
				     lane++)
					sums[sum][lane] = paired[lane];
			}
		across[row] = sums[ACROSS][0];
		own[row] = sums[OWN][0];
		energy[row] = sums[ENERGY][0];
	}
	free(weighted);
	return 0;
}
