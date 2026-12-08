/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_refit_reference.h: the row-scale refit's sums on the CPU (fitq_refit_reference.c), the normative form of the
 * cards' arithmetic (fitq_refit.cu gives these bits on every card). A record's values v and codes q, both [N][K] in
 * units (q decoded as code - centre in float), and H + ridge = U U^T with U upper triangular; fitq_ldlq.refit takes
 * each row's across = <q U, v U>, own = |q U|^2 and energy = |v U|^2 for the ratio across / own.
 * fitq_refit_u_entry(columns K, factor, blocks, i, j): U_ij from the factor's M [K][K] and blocks U_bb [K/16][16][16]
 * (U = M blockdiag(U_bb)): 0 below the diagonal; in the diagonal blocks the blocks' entries; above them, row i of M's
 * block columns times U_bb, one fmaf chain over the block's 16 rows in order.
 * fitq_refit_reference_u(columns K, factor, blocks, u [K][K]): every entry.
 * fitq_refit_reference_rows(columns K, values, codes, centre, u, first, count, across, own, energy): 0, or -1 with no
 * memory for its scratch; rows first ..
 * first + count - 1 (all arrays indexed by the record's row). (q U)_j and (v U)_j in float: one fmaf chain over
 * i = 0 .. j in order from 0. The sums in double over exact products (two floats' product fits a double): lane
 * l = j % 32 sums its columns in order from 0, then the lanes pair by xor 16, 8, 4, 2 and 1 (each lane's sum
 * plus its partner's), lane 0's the result.
 * No fused multiply-add is left to the compiler: every one is an explicit fmaf (a multiply never feeds an add).
 */
#ifndef FITQ_REFIT_REFERENCE_H
#define FITQ_REFIT_REFERENCE_H

#include <math.h>
#include <stdint.h>

#ifdef __CUDACC__
#define FITQ_REFIT_EVERYWHERE __host__ __device__
#else
#define FITQ_REFIT_EVERYWHERE
#endif

#define FITQ_REFIT_BLOCK 16 /* LDLQ's block (fitq_ldlq: BLOCK) */
#define FITQ_REFIT_LANES 32 /* the sums' lanes */

#ifdef __cplusplus
extern "C" {
#endif

void fitq_refit_reference_u(long columns, const float *factor,
			    const float *blocks, float *u);
int fitq_refit_reference_rows(long columns, const float *values,
			      const uint8_t *codes, float centre,
			      const float *u, long first, long count,
			      double *across, double *own, double *energy);

static inline FITQ_REFIT_EVERYWHERE float
fitq_refit_u_entry(long columns, const float *factor, const float *blocks,
		   long i, long j)
{
	const long block = j / FITQ_REFIT_BLOCK, column = j % FITQ_REFIT_BLOCK;
	if (i > j)
		return 0.0f;
	if (i / FITQ_REFIT_BLOCK == block)
		return blocks[(block * FITQ_REFIT_BLOCK + i % FITQ_REFIT_BLOCK) *
				      FITQ_REFIT_BLOCK +
			      column];
	float sum = 0.0f;
	for (int t = 0; t < FITQ_REFIT_BLOCK; t++)
		sum = fmaf(factor[i * columns + block * FITQ_REFIT_BLOCK + t],
			   blocks[(block * FITQ_REFIT_BLOCK + t) *
					  FITQ_REFIT_BLOCK +
				  column],
			   sum);
	return sum;
}

#ifdef __cplusplus
}
#endif

#endif
