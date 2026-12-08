/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ozaki_gram.h: ozaki_gram_reference.c's exact Gram on the cards (ozaki_gram.cu): the same bits on every card and on
 * the CPU (sha256-equal to ozaki_gram_reference). The rows' columns against their own powers of two (operand_bits b:
 * 40 the default, 53 the most), the truncated integers' residues modulo up to 16 moduli as int8, one INT8 GEMM a
 * modulus on the integer tensor cores (mma.sync m16n8k32, exact int32 sums reduced modulo m every 2^16 rows), the
 * remainders as uint8, then Garner's recombination and one rounding to double an entry.
 * ozaki_cuda_input_gram(device, rows, columns, x bfloat16 bits [rows][columns], weights float [rows], b, gram double
 * [columns][columns]): the Gram of the rows w_k x_k (each product exact: 32 significant bits), both triangles.
 * ozaki_cuda_down_gram(device, rows, hidden, intermediate, x, weights, w13 bfloat16 bits [2 intermediate][hidden],
 * limit, b, gram double [intermediate][intermediate]): the Gram of the rows w_k SwiGLU(w1 x_k, w3 x_k): w13 x by the
 * same scheme (each row of x and of w13 against its own power of two, the dot product exact up to the truncation,
 * one rounding), the activation in double from IEEE operations alone (ozaki_swiglu: the same bits on every card and
 * the CPU), w h rounded once, then their Gram.
 * ozaki_cuda_rotated_input_gram / ozaki_cuda_rotated_down_gram(..., signs, b, gram): the Hessian in the encoder's
 * rotated basis, P^T S G S P (ozaki_rotated_gram_reference: the rows rotated in exact integers inside the residues,
 * a power of two a 128-column block, one rounding; b + 7 sets the moduli: b 40 takes 15 at 68,811 rows, b 47 at
 * most); signs: bit j of word j / 32, 1 = times -1; the columns (intermediate) in whole blocks.
 * All return 0 or the CUDA error. ozaki_cuda_upper(on): only the upper triangle crosses to the host (its lower
 * triangle untouched: the caller mirrors, as fitq's card_rotated does); ozaki_cuda_budget(bytes): the residue
 * buffer's most bytes (the moduli a launch takes; default OZAKI_RESIDUE_BUDGET); ozaki_cuda_footprint(): the most
 * device bytes the last call held at once.
 * ozaki_cuda_factor(device, size, hessian double [size][size] (its upper triangle), ridge, b, factor float
 * [size][size], blocks float [size/16][16][16]): ozaki_factor_reference on the card, its bits (b: the trailing
 * products' operand bits, OZAKI_FACTOR_BITS by default); only M's upper part (each row from its 16-column block on)
 * and the blocks cross to the host. OZAKI_NOT_POSITIVE_DEFINITE when a pivot is not positive.
 * ozaki_cuda_rotated_input_factor(device, rows, columns, x, weights, signs, b, total, share, ridge, factor_b, factor,
 * blocks) and ozaki_cuda_rotated_down_factor(device, rows, hidden, intermediate, x, weights, w13, limit, signs, b,
 * total, ridge, factor_b, factor, blocks): the rotated Gram kept on the card, H = G / total (gate_up with share < 1:
 * ozaki_blend with the card's prior), then the factor as above: H never crosses. ozaki_cuda_prior(device, size,
 * prior float [size][size]): the layer's prior kept on that card for the next gate_up factors (null: freed).
 * An expert's two factors from one copy of its rows: ozaki_cuda_rows(device, rows, hidden, x, weights) keeps the rows
 * on that card (replacing the last; null x or 0 rows: freed); ozaki_cuda_w13(device, hidden, intermediate, w1, w3,
 * code_places, scale_places, w13 or null) keeps w13 decoded on the card from the pack's two E2M1 matrices
 * (ozaki_w13_entry; w13: a host copy of the bits too; null w1: freed); then ozaki_cuda_resident_input_factor(device,
 * signs, b, total, share, ridge, factor_b, factor, blocks) and ozaki_cuda_resident_down_factor(device, intermediate,
 * w13 (null: ozaki_cuda_w13's), limit, signs, b, total, ridge, factor_b, factor, blocks): the fused factors' bits on
 * the kept rows, in any order, as often as wanted. ozaki_cuda_footprint() counts the kept buffers too.
 */
#ifndef OZAKI_GRAM_H
#define OZAKI_GRAM_H

#include <stdint.h>

#include "ozaki_gram_reference.h" /* OZAKI_NOT_POSITIVE_DEFINITE */

#define OZAKI_DEFAULT_BITS 40
#define OZAKI_RESIDUE_BUDGET (1L << 30)

#ifdef __cplusplus
extern "C" {
#endif

int ozaki_cuda_input_gram(int device, long rows, int columns, const uint16_t *x,
			  const float *weights, int operand_bits, double *gram);
int ozaki_cuda_down_gram(int device, long rows, int hidden, int intermediate,
			 const uint16_t *x, const float *weights,
			 const uint16_t *w13, float limit, int operand_bits,
			 double *gram);
int ozaki_cuda_rotated_input_gram(int device, long rows, int columns,
				  const uint16_t *x, const float *weights,
				  const uint32_t *signs, int operand_bits,
				  double *gram);
int ozaki_cuda_rotated_down_gram(int device, long rows, int hidden,
				 int intermediate, const uint16_t *x,
				 const float *weights, const uint16_t *w13,
				 float limit, const uint32_t *signs,
				 int operand_bits, double *gram);
int ozaki_cuda_factor(int device, int size, const double *hessian, double ridge,
		      int operand_bits, float *factor, float *blocks);
int ozaki_cuda_prior(int device, int size, const float *prior);
int ozaki_cuda_rotated_input_factor(int device, long rows, int columns,
				    const uint16_t *x, const float *weights,
				    const uint32_t *signs, int operand_bits,
				    double total, double share, double ridge,
				    int factor_bits, float *factor,
				    float *blocks);
int ozaki_cuda_rotated_down_factor(int device, long rows, int hidden,
				   int intermediate, const uint16_t *x,
				   const float *weights, const uint16_t *w13,
				   float limit, const uint32_t *signs,
				   int operand_bits, double total, double ridge,
				   int factor_bits, float *factor,
				   float *blocks);
int ozaki_cuda_rows(int device, long rows, int hidden, const uint16_t *x,
		    const float *weights);
int ozaki_cuda_w13(int device, int hidden, int intermediate, const uint8_t *w1,
		   const uint8_t *w3, const int *code_places,
		   const int *scale_places, uint16_t *w13);
int ozaki_cuda_resident_input_factor(int device, const uint32_t *signs,
				     int operand_bits, double total,
				     double share, double ridge,
				     int factor_bits, float *factor,
				     float *blocks);
int ozaki_cuda_resident_down_factor(int device, int intermediate,
				    const uint16_t *w13, float limit,
				    const uint32_t *signs, int operand_bits,
				    double total, double ridge, int factor_bits,
				    float *factor, float *blocks);
void ozaki_cuda_upper(int on);
void ozaki_cuda_budget(long bytes);
long ozaki_cuda_footprint(void);

#ifdef __cplusplus
}
#endif

#endif
