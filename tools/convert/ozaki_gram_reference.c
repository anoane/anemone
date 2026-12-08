/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ozaki_gram_reference.c: INT8 Ozaki-II for Gram matrices on the CPU (ozaki_gram_reference.h): the moduli, the
 * column exponents, the truncated operands, their balanced residues, Garner's recombination and the one rounding.
 */
#include "ozaki_gram_reference.h"

#include <math.h>
#include <stdlib.h>

#define MANTISSA_BITS 53 /* a double's significand */
#define OPERAND_FACTORS \
	2 /* G' sums products of two b-bit operands: |G'| < rows 2^2b */
#define PRODUCT_MARGIN 2 /* the moduli's product exceeds twice that */
#define HALVES 2
#define INT128_BITS 128
#define SIGN_WORD_BITS 32 /* signs: bit j of word j / 32 */
#define SPAN_GROWTH 2 /* each butterfly span twice the one before */
#define W13_PROJECTIONS 2L /* w13: w1's rows, then w3's */

/* pairwise coprime, the largest first: 2^8, 3 5 17, 11 23, 251, 13 19, 241, 239, 233, 229, 227, 223, 7 31, 211, 199,
 * 197, 193 */
const uint16_t ozaki_all_moduli[OZAKI_MOST_MODULI] = { 256, 255, 253, 251,
						       247, 241, 239, 233,
						       229, 227, 223, 217,
						       211, 199, 197, 193 };

int ozaki_moduli(int operand_bits, long rows, uint16_t *moduli)
{
	if (operand_bits < 1 || operand_bits > MANTISSA_BITS || rows < 1)
		return 0;
	/* |G'| < rows 2^2b; the product must exceed twice that, which past 2^128 (b 53 from 2^21 rows) no 16 moduli
	 * do: refused before the shift could wrap it */
	const ozaki_uint128 margin_rows = (ozaki_uint128)rows * PRODUCT_MARGIN;
	if (margin_rows >> (INT128_BITS - OPERAND_FACTORS * operand_bits) != 0)
		return 0;
	const ozaki_uint128 needed = margin_rows
				     << (OPERAND_FACTORS * operand_bits);
	ozaki_uint128 product = 1;
	for (int count = 0; count < OZAKI_MOST_MODULI; count++) {
		product *= ozaki_all_moduli[count];
		moduli[count] = ozaki_all_moduli[count];
		if (product > needed)
			return count + 1;
	}
	return 0;
}

void ozaki_column_exponents(long rows, long columns, const double *a,
			    int operand_bits, int *exponents)
{
	for (long column = 0; column < columns; column++) {
		double largest = 0.0;
		for (long row = 0; row < rows; row++)
			largest =
				fmax(largest, fabs(a[row * columns + column]));
		int exponent = 0;
		if (largest > 0.0)
			frexp(largest, &exponent); /* largest < 2^exponent */
		exponents[column] = largest > 0.0 ? operand_bits - exponent : 0;
	}
}

void ozaki_truncate(long rows, long columns, const double *a,
		    const int *exponents, int64_t *truncated)
{
	for (long row = 0; row < rows; row++)
		for (long column = 0; column < columns; column++)
			truncated[row * columns + column] =
				(int64_t)trunc(ldexp(a[row * columns + column],
						     exponents[column]));
}

void ozaki_residues(long rows, long columns, const int64_t *truncated,
		    int count, const uint16_t *moduli, int8_t *residues)
{
	for (int index = 0; index < count; index++) {
		const int64_t modulus = moduli[index];
		for (long place = 0; place < rows * columns; place++) {
			int64_t residue = truncated[place] % modulus;
			residue += residue < 0 ? modulus : 0;
			residue -= residue >= (modulus + 1) / HALVES ? modulus :
								       0;
			residues[index * rows * columns + place] =
				(int8_t)residue;
		}
	}
}

/* m^-1 mod modulus (they are coprime), by the extended Euclid */
uint32_t ozaki_inverse(uint32_t m, uint32_t modulus)
{
	int32_t old_rest = (int32_t)(m % modulus), rest = (int32_t)modulus;
	int32_t old_factor = 1, factor = 0;
	while (rest) {
		const int32_t quotient = old_rest / rest,
			      next_rest = old_rest - quotient * rest,
			      next_factor = old_factor - quotient * factor;
		old_rest = rest, rest = next_rest;
		old_factor = factor, factor = next_factor;
	}
	return (uint32_t)((old_factor % (int32_t)modulus + (int32_t)modulus) %
			  (int32_t)modulus);
}

ozaki_int128 ozaki_garner(int count, const uint16_t *moduli,
			  const uint8_t *remainders)
{
	uint32_t digits[OZAKI_MOST_MODULI] = { 0 };
	ozaki_uint128 product = 1;
	for (int index = 0; index < count; index++) {
		const uint32_t modulus = moduli[index];
		uint32_t digit = remainders[index];
		for (int lower = 0; lower < index; lower++)
			digit = (digit + modulus - digits[lower] % modulus) %
				modulus *
				ozaki_inverse(moduli[lower], modulus) % modulus;
		digits[index] = digit;
		product *= modulus;
	}
	ozaki_uint128 value = digits[count - 1];
	for (int index = count - 1; index > 0; index--)
		value = value * moduli[index - 1] + digits[index - 1];
	return value >= product / HALVES ? (ozaki_int128)(value - product) :
					   (ozaki_int128)value;
}

double ozaki_round(ozaki_int128 value)
{
	const ozaki_uint128 magnitude = value < 0 ? -(ozaki_uint128)value :
						    (ozaki_uint128)value;
	int bits = 0;
	while (bits < INT128_BITS && magnitude >> bits)
		bits++;
	const int shift = bits > MANTISSA_BITS ? bits - MANTISSA_BITS : 0;
	uint64_t significand = (uint64_t)(magnitude >> shift);
	if (shift) {
		const ozaki_uint128 rest = magnitude &
					   (((ozaki_uint128)1 << shift) - 1);
		const ozaki_uint128 half = (ozaki_uint128)1 << (shift - 1);
		significand += rest > half || (rest == half && significand & 1);
	}
	const double rounded = ldexp((double)significand, shift);
	return value < 0 ? -rounded : rounded;
}

ozaki_int128 ozaki_gram_entry(long rows, long columns, const int64_t *truncated,
			      long i, long j)
{
	ozaki_int128 sum = 0;
	for (long row = 0; row < rows; row++)
		sum += (ozaki_int128)truncated[row * columns + i] *
		       truncated[row * columns + j];
	return sum;
}

/* the Gram of integer operands [rows][columns] at their columns' exponents, scaled by 2^-shift more: residues, int32
 * chunk sums, Garner, the rounding and the scaling */
static int integer_gram(long rows, long columns, const int64_t *truncated,
			const int *exponents, int shift, int count,
			const uint16_t *moduli, double *gram)
{
	int8_t *residues =
		malloc((size_t)(count * rows * columns) * sizeof *residues);
	if (!residues)
		return -1;
	ozaki_residues(rows, columns, truncated, count, moduli, residues);
	for (long i = 0; i < columns; i++)
		for (long j = i; j < columns; j++) {
			uint8_t remainders[OZAKI_MOST_MODULI] = { 0 };
			for (int index = 0; index < count; index++) {
				const int8_t *r =
					residues + index * rows * columns;
				const int32_t modulus = moduli[index];
				int32_t remainder = 0;
				for (long first = 0; first < rows;
				     first += OZAKI_CHUNK_ROWS) {
					int32_t chunk = 0;
					for (long row = first;
					     row < rows &&
					     row < first + OZAKI_CHUNK_ROWS;
					     row++)
						chunk += r[row * columns + i] *
							 r[row * columns + j];
					remainder =
						((remainder + chunk) % modulus +
						 modulus) %
						modulus;
				}
				remainders[index] = (uint8_t)remainder;
			}
			gram[i * columns + j] = gram[j * columns + i] =
				ldexp(ozaki_round(ozaki_garner(count, moduli,
							       remainders)),
				      -(exponents[i] + exponents[j] + shift));
		}
	free(residues);
	return 0;
}

int ozaki_gram_reference(long rows, long columns, const double *a,
			 int operand_bits, double *gram)
{
	uint16_t moduli[OZAKI_MOST_MODULI];
	const int count = ozaki_moduli(operand_bits, rows, moduli);
	if (!count || columns < 1)
		return -1;
	int *exponents = malloc((size_t)columns * sizeof *exponents);
	int64_t *truncated =
		malloc((size_t)(rows * columns) * sizeof *truncated);
	int status = exponents && truncated ? 0 : -1;
	if (!status) {
		ozaki_column_exponents(rows, columns, a, operand_bits,
				       exponents);
		ozaki_truncate(rows, columns, a, exponents, truncated);
		status = integer_gram(rows, columns, truncated, exponents, 0,
				      count, moduli, gram);
	}
	free(exponents);
	free(truncated);
	return status;
}

int ozaki_rotated_gram_reference(long rows, long columns, const double *a,
				 const uint32_t *signs, int operand_bits,
				 double *gram)
{
	uint16_t moduli[OZAKI_MOST_MODULI];
	const int count =
		ozaki_moduli(operand_bits + OZAKI_ROTATION_BITS, rows, moduli);
	if (!count || columns < 1 || columns % OZAKI_ROTATION)
		return -1;
	int *exponents = malloc((size_t)columns * sizeof *exponents);
	int64_t *truncated =
		malloc((size_t)(rows * columns) * sizeof *truncated);
	int status = exponents && truncated ? 0 : -1;
	for (long first = 0; !status && first < columns;
	     first +=
	     OZAKI_ROTATION) { /* a block's exponent from its largest */
		double largest = 0.0;
		for (long row = 0; row < rows; row++)
			for (long column = first;
			     column < first + OZAKI_ROTATION; column++)
				largest = fmax(largest,
					       fabs(a[row * columns + column]));
		int exponent = 0;
		if (largest > 0.0)
			frexp(largest, &exponent);
		for (long column = first; column < first + OZAKI_ROTATION;
		     column++)
			exponents[column] =
				largest > 0.0 ? operand_bits - exponent : 0;
	}
	if (!status) {
		ozaki_truncate(rows, columns, a, exponents, truncated);
		for (long place = 0; place < rows * columns; place++) {
			const long column = place % columns;
			if (signs[column / SIGN_WORD_BITS] >>
				    column % SIGN_WORD_BITS &
			    1)
				truncated[place] = -truncated[place];
		}
		for (long row = 0; row < rows;
		     row++) /* Sylvester's butterflies */
			for (long first = 0; first < columns;
			     first += OZAKI_ROTATION)
				for (int span = 1; span < OZAKI_ROTATION;
				     span *= SPAN_GROWTH)
					for (int at = 0; at < OZAKI_ROTATION;
					     at++) {
						if (at & span)
							continue;
						int64_t *low = truncated +
							       row * columns +
							       first + at,
							*high = low + span;
						const int64_t sum =
							*low + *high;
						*high = *low - *high;
						*low = sum;
					}
		status = integer_gram(rows, columns, truncated, exponents,
				      OZAKI_ROTATION_BITS, count, moduli, gram);
	}
	free(exponents);
	free(truncated);
	return status;
}

/* each row's exponent and truncated integers, as a column's above */
static void truncate_rows(long count, long depth, const double *a,
			  int operand_bits, int *exponents, int64_t *truncated)
{
	for (long row = 0; row < count; row++) {
		ozaki_column_exponents(depth, 1, a + row * depth, operand_bits,
				       exponents + row);
		for (long k = 0; k < depth; k++)
			truncated[row * depth + k] = (int64_t)trunc(
				ldexp(a[row * depth + k], exponents[row]));
	}
}

int ozaki_product_reference(long count_a, long count_b, long depth,
			    const double *a, const double *b, int operand_bits,
			    double *out)
{
	uint16_t moduli[OZAKI_MOST_MODULI];
	const int count = ozaki_moduli(operand_bits, depth, moduli);
	if (!count || count_a < 1 || count_b < 1)
		return -1;
	const long items = (count_a + count_b) * depth;
	int *exponents =
		malloc((size_t)(count_a + count_b) * sizeof *exponents);
	int64_t *truncated = calloc((size_t)items, sizeof *truncated);
	int8_t *residues = calloc((size_t)(count * items), sizeof *residues);
	if (exponents && truncated && residues) {
		truncate_rows(count_a, depth, a, operand_bits, exponents,
			      truncated);
		truncate_rows(count_b, depth, b, operand_bits,
			      exponents + count_a, truncated + count_a * depth);
		ozaki_residues(count_a + count_b, depth, truncated, count,
			       moduli, residues);
		for (long r = 0; r < count_a; r++)
			for (long c = 0; c < count_b; c++) {
				uint8_t remainders[OZAKI_MOST_MODULI] = { 0 };
				for (int index = 0; index < count; index++) {
					const int8_t *row_a = residues +
							      index * items +
							      r * depth,
						     *row_b = residues +
							      index * items +
							      (count_a + c) *
								      depth;
					const int32_t modulus = moduli[index];
					int32_t remainder = 0;
					for (long first = 0; first < depth;
					     first += OZAKI_CHUNK_ROWS) {
						int32_t chunk = 0;
						for (long k = first;
						     k < depth &&
						     k < first + OZAKI_CHUNK_ROWS;
						     k++)
							chunk += row_a[k] *
								 row_b[k];
						remainder =
							((remainder + chunk) %
								 modulus +
							 modulus) %
							modulus;
					}
					remainders[index] = (uint8_t)remainder;
				}
				out[r * count_b + c] = ldexp(
					ozaki_round(ozaki_garner(count, moduli,
								 remainders)),
					-(exponents[r] +
					  exponents[count_a + c]));
			}
	}
	const int status = exponents && truncated && residues ? 0 : -1;
	free(exponents);
	free(truncated);
	free(residues);
	return status;
}

int ozaki_down_rows_reference(long rows, int hidden, int intermediate,
			      const uint16_t *x, const float *weights,
			      const uint16_t *w13, float limit,
			      int operand_bits, double *a)
{
	const long outputs = W13_PROJECTIONS * intermediate;
	double *inputs = calloc((size_t)(rows * hidden), sizeof *inputs);
	double *matrix = calloc((size_t)(outputs * hidden), sizeof *matrix);
	double *products = calloc((size_t)(rows * outputs), sizeof *products);
	int status = inputs && matrix && products ? 0 : -1;
	if (!status) {
		for (long place = 0; place < rows * hidden; place++)
			inputs[place] = ozaki_bf16(x[place]);
		for (long place = 0; place < outputs * hidden; place++)
			matrix[place] = ozaki_bf16(w13[place]);
		status = ozaki_product_reference(rows, outputs, hidden, inputs,
						 matrix, operand_bits,
						 products);
	}
	for (long row = 0; !status && row < rows; row++)
		for (long j = 0; j < intermediate; j++)
			a[row * intermediate + j] =
				(double)weights[row] *
				ozaki_swiglu(products[row * outputs + j],
					     products[row * outputs +
						      intermediate + j],
					     (double)limit);
	free(inputs);
	free(matrix);
	free(products);
	return status;
}

/* M = U blockdiag(U_bb)^-1 and the blocks U_bb, rounded to float: each block's inverse by back substitution, then
 * every row's 16 sums, each in a fixed order */
static void factor_blocks(long size, const double *upper, float *factor,
			  float *blocks)
{
	const int side = OZAKI_FACTOR_BLOCK;
	for (long first = 0; first < size; first += side) {
		double inverse[OZAKI_FACTOR_BLOCK][OZAKI_FACTOR_BLOCK] = {
			{ 0 }
		};
		for (int c = 0; c < side; c++) {
			inverse[c][c] =
				1.0 / upper[(first + c) * size + first + c];
			for (int r = c - 1; r >= 0; r--) {
				double sum = 0.0;
				for (int k = r + 1; k <= c; k++)
					sum = fma(upper[(first + r) * size +
							first + k],
						  inverse[k][c], sum);
				inverse[r][c] =
					-sum /
					upper[(first + r) * size + first + r];
			}
		}
		for (int r = 0; r < side; r++)
			for (int c = 0; c < side; c++)
				blocks[(first + r) * side + c] =
					r <= c ?
						(float)upper[(first + r) * size +
							     first + c] :
						0.0f;
		for (long i = 0; i < size; i++)
			for (int c = 0; c < side; c++) {
				double sum = 0.0;
				for (long k = i > first ? i - first : 0;
				     k <= c && i < first + side; k++)
					sum = fma(upper[i * size + first + k],
						  inverse[k][c], sum);
				factor[i * size + first + c] = (float)sum;
			}
	}
}

int ozaki_factor_reference(long size, const double *hessian, double ridge,
			   int operand_bits, float *factor, float *blocks)
{
	const long panel = OZAKI_FACTOR_PANEL;
	uint16_t moduli[OZAKI_MOST_MODULI];
	if (size < panel || size % panel ||
	    !ozaki_moduli(operand_bits, panel, moduli))
		return -1;
	double *work = malloc((size_t)(size * size) * sizeof *work);
	int *exponents = malloc((size_t)size * sizeof *exponents);
	int64_t *truncated = malloc((size_t)(size * panel) * sizeof *truncated);
	int status = work && exponents && truncated ? 0 : -1;
	double diagonal = 0.0;
	for (long i = 0; !status && i < size; i++) {
		for (long j = i; j < size; j++)
			work[i * size + j] = hessian[i * size + j];
		diagonal += hessian[i * size + i];
	}
	const double shift = ridge * fmax(diagonal / (double)size,
					  OZAKI_LEAST_MEAN_DIAGONAL);
	for (long i = 0; !status && i < size; i++)
		work[i * size + i] += shift;
	for (long end = size; !status && end > 0; end -= panel) {
		const long start = end - panel;
		for (long j = end - 1; !status && j >= start; j--) {
			double *row_j = work + j * size, pivot = row_j[j];
			for (long k = j + 1; k < end; k++)
				pivot = fma(-row_j[k], row_j[k], pivot);
			if (!(pivot > 0.0)) {
				status = OZAKI_NOT_POSITIVE_DEFINITE;
				break;
			}
			row_j[j] = sqrt(pivot);
			for (long i = 0; i < j; i++) {
				double *row_i = work + i * size, sum = row_i[j];
				for (long k = j + 1; k < end; k++)
					sum = fma(-row_i[k], row_j[k], sum);
				row_i[j] = sum / row_j[j];
			}
		}
		if (status || !start)
			continue;
		for (long i = 0; i < start; i++) {
			ozaki_column_exponents(panel, 1,
					       work + i * size + start,
					       operand_bits, exponents + i);
			for (long k = 0; k < panel; k++)
				truncated[i * panel + k] = (int64_t)trunc(
					ldexp(work[i * size + start + k],
					      exponents[i]));
		}
		for (long i = 0; i < start; i++)
			for (long j = i; j < start; j++) {
				ozaki_int128 sum = 0;
				for (long k = 0; k < panel; k++)
					sum += (ozaki_int128)
						       truncated[i * panel + k] *
					       truncated[j * panel + k];
				work[i * size + j] -=
					ldexp(ozaki_round(sum),
					      -(exponents[i] + exponents[j]));
			}
	}
	if (!status)
		factor_blocks(size, work, factor, blocks);
	free(work);
	free(exponents);
	free(truncated);
	return status;
}

void ozaki_w13_reference(long hidden, long intermediate, const uint8_t *w1,
			 const uint8_t *w3, const int *code_places,
			 const int *scale_places, uint16_t *w13)
{
	for (long row = 0; row < W13_PROJECTIONS * intermediate; row++)
		for (long k = 0; k < hidden; k++)
			w13[row * hidden + k] = ozaki_w13_entry(
				w1, w3, hidden, intermediate, code_places,
				scale_places, row, k);
}
