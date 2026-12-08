/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_refit.h: the row-scale refit's sums on the cards (fitq_refit.cu), fitq_refit_reference.c's bits on every card
 * (fitq_refit_reference.h gives the arithmetic): each row's across = <q U, v U>, own = |q U|^2 and energy = |v U|^2 of
 * a record's codes q (decoded) and values v against the factor's U, for fitq_ldlq.refit's ratio across / own.
 * fitq_cuda_refit(device, rows N, columns K, values float [N][K], codes uint8 [N][K], centre, factor float [K][K]
 * (M, row-major), blocks float [K/16][16][16] (U_bb), across, own, energy double [N]): host buffers in and out; 0 or
 * the CUDA error (cudaErrorInvalidValue: N < 1 or K not a positive multiple of 16).
 * fitq_refit_card(rows, columns, values, codes, centre, factor, blocks, scratch, across, own, energy): the same on
 * buffers on the current card (stream 0, returning before the sums are done), for a caller holding the record there
 * (fitq_cuda_ldlq); scratch float [fitq_refit_scratch(rows, columns)]: U, then q U and v U.
 */
#ifndef FITQ_REFIT_H
#define FITQ_REFIT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int fitq_cuda_refit(int device, int rows, int columns, const float *values,
		    const uint8_t *codes, float centre, const float *factor,
		    const float *blocks, double *across, double *own,
		    double *energy);
long fitq_refit_scratch(int rows, int columns);
int fitq_refit_card(int rows, int columns, const float *values,
		    const uint8_t *codes, float centre, const float *factor,
		    const float *blocks, float *scratch, double *across,
		    double *own, double *energy);

#ifdef __cplusplus
}
#endif

#endif
