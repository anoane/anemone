/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ozaki_gram_reference.h: the exact Gram of weighted rows by INT8 Ozaki-II on the CPU (ozaki_gram_reference.c), the
 * normative form of the cards' arithmetic. A [rows][columns] double, finite (the rows already weighted, w x, exact: a
 * bf16 times a float has 32 significant bits); b operand bits: column j's exponent e_j makes |A_kj 2^e_j| < 2^b (from
 * the column's largest magnitude), A'_kj = trunc(A_kj 2^e_j) (int64), the Gram G'_ij = sum_k A'_ki A'_kj is an exact
 * integer and G_ij = RN(G'_ij) 2^-(e_i + e_j) (one rounding).
 * The cards take G' from its residues modulo pairwise coprime moduli m <= 256 (one INT8 GEMM each on balanced int8
 * residues, int32 sums exact for chunks of 2^16 rows), recombined by Garner's mixed radix; the product of the
 * moduli exceeds 2 rows 2^2b, so the signed G' is unique.
 * ozaki_moduli(b, rows, moduli): the count needed (ozaki_all_moduli's first: the largest), 0 if 16 do not suffice.
 * ozaki_column_exponents / ozaki_truncate: e_j and A'. ozaki_residues: the balanced residues [count][rows][columns].
 * ozaki_garner(count, moduli, remainders 0..m-1): the signed G'. ozaki_round: RN to double, ties to even.
 * ozaki_gram_entry: G'_ij by int128 sums (the reference of every card entry). ozaki_gram_reference: G whole (the
 * residues, int32 chunk sums, Garner and the rounding: the cards' path step for step); 0, or -1 on bad arguments.
 * ozaki_rotated_gram_reference(rows, columns, a, signs, b, gram): H = P^T S G S P, P the 128-column blocks of
 * Sylvester's Hadamard over sqrt(128), S the signs (bit j of word j / 32, 1: times -1), from the rotated integer rows:
 * each block's columns against the block's power of two (its largest magnitude), A' as above, times the signs, then
 * the butterflies (a + b, a - b; spans 1, 2, ..., 64) in exact integers (|Z'| < 2^(b+7)), their Gram G'' exact and
 * H_pq = RN(G''_pq) 2^-(e_p + e_q + 7): one rounding. Moduli from b + 7 (b 40: 15 at 68,811 rows; b 47 at most).
 * ozaki_inverse(m, modulus): m^-1 mod modulus. ozaki_product_reference(count_a, count_b, depth, a [count_a][depth],
 * b [count_b][depth], b bits, out [count_a][count_b]): out_rc = RN(sum_k A'_rk B'_ck) 2^-(e_r + f_c), each row of a
 * and of b against its own power of two (as a column's above), the moduli from the depth.
 * ozaki_bf16(bits): a bfloat16's value. ozaki_exp(x): e^x from IEEE operations alone (Cody and Waite's two parts of
 * ln 2, Horner's Taylor series by fused multiply-adds, times 2^k): the same bits on the CPU and every card.
 * ozaki_swiglu(gate, up, limit): min(gate, limit) / (1 + e^-min(gate, limit)) clamp(up, -limit, limit), in double.
 * ozaki_down_rows_reference(rows, hidden, intermediate, x bfloat16 bits [rows][hidden], weights [rows], w13 bfloat16
 * bits [2 intermediate][hidden], limit, b bits, a [rows][intermediate]): a_rj = RN(w_r ozaki_swiglu(g_rj, u_rj))
 * with g, u = w13 x by ozaki_product_reference (w1's rows, then w3's); 0, or -1.
 * ozaki_factor_reference(size, hessian, ridge, b bits, factor [size][size], blocks [size/16][16][16]): fitq_ldlq's
 * factor_of on H's upper triangle (row-major doubles): W = H + ridge max(mean diag H, 1e-30) I (the diagonal summed in
 * order), W = U U^T with U upper triangular, OZAKI_FACTOR_PANEL columns at a time from the last: the panel's columns
 * from its last by fused multiply-adds in a fixed order (one square root and one division an entry), then the rows
 * above it less RN(U_p U_p^T) (Ozaki's product of the panel's rows, each against its own power of two at b bits,
 * then one more rounding for the difference); M = U blockdiag(U_bb)^-1 in 16-column blocks (the blocks' inverses
 * by back substitution) and U_bb, both rounded to float. 0; -1 on bad arguments; -2 when W is not positive definite.
 * ozaki_blend(G, total, share, prior): a gate_up Hessian's entry from its Gram and the layer's prior.
 * ozaki_w13_entry(w1, w3, hidden, intermediate, code_places, scale_places, row, k): w13's bfloat16 bits at (row, k)
 * from the pack's two E2M1 matrices [intermediate][hidden] (kernel_layouts.py's bytes: a 16-row tile's code nibbles
 * at code_places [16][hidden], then every tile's UE8M0 scales at scale_places [16][hidden / 32]): the code's value
 * times 2^(scale - 127), exact in bfloat16 (its float's high half, fitq's `float32 view >> 16`); w1's rows, then w3's.
 * ozaki_w13_reference(...same, w13 [2 intermediate][hidden]): every entry.
 * No fused multiply-add is left to the compiler: every one is an explicit fma (a multiply never feeds an add).
 */
#ifndef OZAKI_GRAM_REFERENCE_H
#define OZAKI_GRAM_REFERENCE_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define OZAKI_EVERYWHERE __host__ __device__
#else
#define OZAKI_EVERYWHERE
#endif

#define OZAKI_MOST_MODULI 16
#define OZAKI_ROTATION 128 /* the encoder's rotation blocks (fitq: ROTATION) */
#define OZAKI_ROTATION_BITS 7
#define OZAKI_FACTOR_PANEL 64 /* the factor's columns a panel */
#define OZAKI_FACTOR_BLOCK 16 /* LDLQ's block (fitq_ldlq: BLOCK) */
#define OZAKI_FACTOR_BITS 53 /* the trailing products' operand bits */
/* int32 sums of int8 x int8 products (at most 2^14) stay exact over a chunk */
#define OZAKI_CHUNK_ROWS (1L << 16)
#define OZAKI_E2M1_TILE_ROWS 16 /* a stored tile's rows */
#define OZAKI_E2M1_GROUP 32 /* the inputs a scale */
#define OZAKI_E2M1_SCALE_BIAS 127
#define OZAKI_E2M1_SIGN \
	8u /* a code's sign bit, then two exponent bits and one mantissa bit */
#define OZAKI_E2M1_EXPONENT_MASK 3u
#define OZAKI_E2M1_NORMAL_LEADING 2u /* exponent e > 0: (2 + m) 2^(e - 2) */
#define OZAKI_E2M1_EXPONENT_OFFSET 2
#define OZAKI_E2M1_CODES_A_BYTE 2
#define OZAKI_NIBBLE_BITS 4
#define OZAKI_NIBBLE_MASK 0xFu
#define OZAKI_BF16_FRACTION_BITS 7
#define OZAKI_BF16_EXPONENT_MASK 0xFF
#define OZAKI_BF16_FRACTION_MASK 0x7F
#define OZAKI_BF16_IMPLICIT_ONE 0x80
#define OZAKI_BF16_NORMAL_BIAS 134 /* 127 + 7 fraction bits */
#define OZAKI_BF16_SUBNORMAL_BIAS 133 /* 126 + 7 */
#define OZAKI_BF16_SIGN_SHIFT 15
#define OZAKI_BF16_SHIFT 16 /* bfloat16: a float's high half */
#define OZAKI_EXP_OVERFLOW 709.0 /* e^x overflows near */
#define OZAKI_EXP_UNDERFLOW 745.0 /* e^x is zero below minus this */
#define OZAKI_LOG2_E 0x1.71547652b82fep+0
#define OZAKI_LN2_HIGH 0x1.62e42fee00000p-1 /* ln 2's two parts */
#define OZAKI_LN2_LOW 0x1.a39ef35793c76p-33
/* 1 / n! for n = 0 .. 13 */
#define OZAKI_INVERSE_FACTORIAL_0 0x1.0000000000000p+0
#define OZAKI_INVERSE_FACTORIAL_1 0x1.0000000000000p+0
#define OZAKI_INVERSE_FACTORIAL_2 0x1.0000000000000p-1
#define OZAKI_INVERSE_FACTORIAL_3 0x1.5555555555555p-3
#define OZAKI_INVERSE_FACTORIAL_4 0x1.5555555555555p-5
#define OZAKI_INVERSE_FACTORIAL_5 0x1.1111111111111p-7
#define OZAKI_INVERSE_FACTORIAL_6 0x1.6c16c16c16c17p-10
#define OZAKI_INVERSE_FACTORIAL_7 0x1.a01a01a01a01ap-13
#define OZAKI_INVERSE_FACTORIAL_8 0x1.a01a01a01a01ap-16
#define OZAKI_INVERSE_FACTORIAL_9 0x1.71de3a556c734p-19
#define OZAKI_INVERSE_FACTORIAL_10 0x1.27e4fb7789f5cp-22
#define OZAKI_INVERSE_FACTORIAL_11 0x1.ae64567f544e4p-26
#define OZAKI_INVERSE_FACTORIAL_12 0x1.1eed8eff8d898p-29
#define OZAKI_INVERSE_FACTORIAL_13 0x1.6124613a86d09p-33
#define OZAKI_NOT_POSITIVE_DEFINITE (-2) /* a factor's pivot not positive */
#define OZAKI_LEAST_MEAN_DIAGONAL \
	1e-30 /* the ridge's scale on a zero diagonal */

/* the exact sums' 128-bit integers (a GCC extension, which __extension__ admits under -Wpedantic) */
__extension__ typedef __int128 ozaki_int128;
__extension__ typedef unsigned __int128 ozaki_uint128;

#ifdef __cplusplus
extern "C" {
#endif

extern const uint16_t ozaki_all_moduli[OZAKI_MOST_MODULI];
int ozaki_moduli(int operand_bits, long rows, uint16_t *moduli);
void ozaki_column_exponents(long rows, long columns, const double *a,
			    int operand_bits, int *exponents);
void ozaki_truncate(long rows, long columns, const double *a,
		    const int *exponents, int64_t *truncated);
void ozaki_residues(long rows, long columns, const int64_t *truncated,
		    int count, const uint16_t *moduli, int8_t *residues);
ozaki_int128 ozaki_garner(int count, const uint16_t *moduli,
			  const uint8_t *remainders);
double ozaki_round(ozaki_int128 value);
ozaki_int128 ozaki_gram_entry(long rows, long columns, const int64_t *truncated,
			      long i, long j);
int ozaki_gram_reference(long rows, long columns, const double *a,
			 int operand_bits, double *gram);
int ozaki_rotated_gram_reference(long rows, long columns, const double *a,
				 const uint32_t *signs, int operand_bits,
				 double *gram);
uint32_t ozaki_inverse(uint32_t m, uint32_t modulus);
int ozaki_product_reference(long count_a, long count_b, long depth,
			    const double *a, const double *b, int operand_bits,
			    double *out);
int ozaki_down_rows_reference(long rows, int hidden, int intermediate,
			      const uint16_t *x, const float *weights,
			      const uint16_t *w13, float limit,
			      int operand_bits, double *a);
int ozaki_factor_reference(long size, const double *hessian, double ridge,
			   int operand_bits, float *factor, float *blocks);
void ozaki_w13_reference(long hidden, long intermediate, const uint8_t *w1,
			 const uint8_t *w3, const int *code_places,
			 const int *scale_places, uint16_t *w13);

static inline OZAKI_EVERYWHERE double ozaki_bf16(uint16_t bits)
{
	const int biased = bits >> OZAKI_BF16_FRACTION_BITS &
			   OZAKI_BF16_EXPONENT_MASK;
	const double magnitude =
		biased ? ldexp((double)(OZAKI_BF16_IMPLICIT_ONE |
					(bits & OZAKI_BF16_FRACTION_MASK)),
			       biased - OZAKI_BF16_NORMAL_BIAS) :
			 ldexp((double)(bits & OZAKI_BF16_FRACTION_MASK),
			       -OZAKI_BF16_SUBNORMAL_BIAS);
	return bits >> OZAKI_BF16_SIGN_SHIFT ? -magnitude : magnitude;
}

/* e^x: |r| <= ln 2 / 2 after the reduction, the series' rest below 2^-57 after 1/13! */
static inline OZAKI_EVERYWHERE double ozaki_exp(double x)
{
	const double inverse_factorials[] = {
		OZAKI_INVERSE_FACTORIAL_0,  OZAKI_INVERSE_FACTORIAL_1,
		OZAKI_INVERSE_FACTORIAL_2,  OZAKI_INVERSE_FACTORIAL_3,
		OZAKI_INVERSE_FACTORIAL_4,  OZAKI_INVERSE_FACTORIAL_5,
		OZAKI_INVERSE_FACTORIAL_6,  OZAKI_INVERSE_FACTORIAL_7,
		OZAKI_INVERSE_FACTORIAL_8,  OZAKI_INVERSE_FACTORIAL_9,
		OZAKI_INVERSE_FACTORIAL_10, OZAKI_INVERSE_FACTORIAL_11,
		OZAKI_INVERSE_FACTORIAL_12, OZAKI_INVERSE_FACTORIAL_13
	};
	const int terms =
		sizeof inverse_factorials / sizeof *inverse_factorials;
	if (x > OZAKI_EXP_OVERFLOW)
		return HUGE_VAL;
	if (x < -OZAKI_EXP_UNDERFLOW)
		return 0.0;
	const double k = rint(x * OZAKI_LOG2_E);
	const double r = fma(-k, OZAKI_LN2_LOW, fma(-k, OZAKI_LN2_HIGH, x));
	double sum = inverse_factorials[terms - 1];
	for (int term = terms - 1; term > 0; term--)
		sum = fma(sum, r, inverse_factorials[term - 1]);
	return ldexp(sum, (int)k);
}

/* H_ij from a Gram entry with a prior: fma(share, G / total, (1 - share) prior) (fitq_ldlq's gate_up blend) */
static inline OZAKI_EVERYWHERE double ozaki_blend(double gram, double total,
						  double share, float prior)
{
	return fma(share, gram / total, (1.0 - share) * (double)prior);
}

static inline OZAKI_EVERYWHERE double ozaki_swiglu(double gate, double up,
						   double limit)
{
	const double clamped = fmin(gate, limit);
	return clamped / (1.0 + ozaki_exp(-clamped)) *
	       fmin(fmax(up, -limit), limit);
}

/* E2M1 magnitudes: exponent 0 m / 2, else (2 + m) 2^(exponent - 2) */
static inline OZAKI_EVERYWHERE uint16_t ozaki_w13_entry(
	const uint8_t *w1, const uint8_t *w3, long hidden, long intermediate,
	const int *code_places, const int *scale_places, long row, long k)
{
	const uint8_t *stored = row < intermediate ? w1 : w3;
	const long tile = row % intermediate / OZAKI_E2M1_TILE_ROWS,
		   within = row % intermediate % OZAKI_E2M1_TILE_ROWS,
		   groups = hidden / OZAKI_E2M1_GROUP;
	const int place = code_places[within * hidden + k];
	const uint8_t byte = stored[tile * OZAKI_E2M1_TILE_ROWS * hidden /
					    OZAKI_E2M1_CODES_A_BYTE +
				    place / OZAKI_E2M1_CODES_A_BYTE];
	const unsigned code = place & 1 ? byte >> OZAKI_NIBBLE_BITS :
					  byte & OZAKI_NIBBLE_MASK;
	const int scale =
		stored[intermediate * hidden / OZAKI_E2M1_CODES_A_BYTE +
		       tile * OZAKI_E2M1_TILE_ROWS * groups +
		       scale_places[within * groups + k / OZAKI_E2M1_GROUP]];
	const unsigned exponent = code >> 1 & OZAKI_E2M1_EXPONENT_MASK,
		       mantissa = code & 1u;
	const float magnitude = ldexpf(
		(float)(exponent ? OZAKI_E2M1_NORMAL_LEADING + mantissa :
				   mantissa),
		(exponent ? (int)exponent - OZAKI_E2M1_EXPONENT_OFFSET : -1) +
			scale - OZAKI_E2M1_SCALE_BIAS);
	const float value = code & OZAKI_E2M1_SIGN ? -magnitude : magnitude;
	uint32_t bits;
	memcpy(&bits, &value, sizeof bits);
	return (uint16_t)(bits >> OZAKI_BF16_SHIFT);
}

#ifdef __cplusplus
}
#endif

#endif
