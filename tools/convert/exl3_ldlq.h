/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_ldlq.h: block LDLQ over the EXL3 tile encoder on the cards (exl3_ldlq.cu), exl3_ldlq_reference.c's states bit
 * for bit on every card. exl3_cuda_ldlq(device, ...exl3_ldlq_reference's arguments, host pointers): 0 or the CUDA
 * error. The matrices are searched together: a block's launch holds matrices x rows / 16 tiles (a CMP 170HX and a PRO
 * 6000 are full from some 4,000); the call holds 2 rows columns + columns^2 floats a matrix on the card.
 */
#ifndef EXL3_LDLQ_H
#define EXL3_LDLQ_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int exl3_cuda_ldlq(int device, int bits, int matrices, int rows, int columns,
		   const float *values, const float *factors, uint16_t *states);

#ifdef __cplusplus
}
#endif

#endif
