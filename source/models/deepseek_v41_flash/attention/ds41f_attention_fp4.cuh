/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_attention_fp4.cuh: the reference's FP4 rounding of the attention state (official/ds41f_official_state.cu,
 * official_fp4_row), for the pairs of the state kernels: the pool's FP4 records (--attention_pool_fp4,
 * ds41f_attention_state_records.h) and fp4_rounding_check.cu (tools/models/deepseek_v41_flash/measure/), which
 * compares it with official_fp4_row bit for bit.
 * A value, rounded to bfloat16 as the reference's are, becomes an E2M1 magnitude (0, 0.5, 1, 1.5, 2, 3, 4, 6: to
 * nearest, a tie to even, above 6 kept at 6) times its group's scale, from the group's largest magnitude m:
 *   - a group of 16 (pool entries): the E4M3 value nearest max(m, 6 * 2^-9) / 6, saturated to E4M3's largest;
 *   - a group of 32 (the reference's index keys and queries): E8M0's power of two at or above max(m, 6 * 2^-126) *
 *     (1 / 6).
 * The product, rounded to bfloat16 as the reference rounds it, is held by an FP16 value as it is for the pool (5
 * significant bits from 2^-10 to 2688); for an E8M0 group from 2^-23 to 6 * 2^13, beyond which FP16's own
 * rounding applies. A thread holds pairs 2 p, 2 p + 1 of a row, p on consecutive lanes: a group lies on group / 2
 * lanes of one warp, every lane of which calls.
 * A pool record keeps an entry's E2M1 codes and E4M3 scales (fp4_pair_codes); fp4_halves turns 8 codes back into
 * FP16: a magnitude's FP16 times the scale's, a product of at most 6 significant bits, exact (2^-10 to 2688), so the
 * values are fp4_pair's bits. A key record (--index_keys_fp4) keeps a key's codes and, for the power of two of each 32
 * dims, the high byte of its FP16 value (fp4_key_codes; its low byte is 0), at least 2^-14, FP16's least normal value:
 * fp4_key_halves gives fp4_pair's bits, but for a group with no magnitude above 6 * 2^-15, which takes that scale.
 */
#ifndef DS41F_ATTENTION_FP4_CUH
#define DS41F_ATTENTION_FP4_CUH

#include <cuda_fp8.h>

#include "engine/library/kernel_mma_common.cuh"

#define DS41F_FP4_LARGEST 6.0f /* E2M1's largest magnitude */
#define DS41F_FP4_LEAST_STEP \
	0.5f /* E2M1's step below 2: half its binade's power, at least 0.5 */
#define DS41F_FP4_E4M3_FLOOR \
	(DS41F_FP4_LARGEST * 0x1p-9f) /* E4M3's least step, times 6 */
#define DS41F_FP4_E8M0_FLOOR \
	(DS41F_FP4_LARGEST * 0x1p-126f) /* float32's least normal, times 6 */
#define DS41F_FP4_E4M3_LANES 8u /* a group of 16 values */
#define DS41F_FP4_E8M0_LANES 16u /* a group of 32 */
#define DS41F_FP4_EVERY_LANE 0xFFFFFFFFu
#define DS41F_FP4_FRACTION_MASK ((1u << FLOAT32_EXPONENT_SHIFT) - 1u)
#define DS41F_FP4_EXPONENT_ONE (1u << FLOAT32_EXPONENT_SHIFT)
#define DS41F_FP4_SIGN 0x8u /* of a code */
/* E2M1's magnitudes by steps: 0.5 below 2 (indices 0 to 3), 1 below 4 (4, 5), 2 to 6 (6, 7) */
#define DS41F_FP4_STEP_ONE_FROM 2.0f
#define DS41F_FP4_STEP_TWO_FROM 4.0f
#define DS41F_FP4_STEP_TWO 2.0f
#define DS41F_FP4_INDEX_OF_TWO 4u
#define DS41F_FP4_INDEX_OF_FOUR 6u
#define DS41F_FP4_WORDS_A_SELECT 2u /* pairs of halves of a select's 4 bytes */
#define DS41F_FP4_CODE_BITS 4u
#define DS41F_FP4_MAGNITUDES 0x77777777u /* of 8 codes */
/* the FP16 magnitudes' high bytes (their low bytes are 0): of 0, 0.5, 1, 1.5, then of 2, 3, 4, 6 */
#define DS41F_FP4_HIGH_BYTES_LOW 0x3E3C3800u
#define DS41F_FP4_HIGH_BYTES_HIGH 0x46444240u
#define DS41F_FP4_PAIR_SELECTS \
	0x34241404u /* prmt: bytes 0, 1 (2, 3) to a pair of halves' high bytes */
#define DS41F_FP4_SELECT_BITS 16u
#define DS41F_FP4_HALF_SIGNS 0x80008000u
/* prmt's signs of dims 2 k, 2 k + 1 into a pair of halves: k's byte of codes << 4 and of codes, sign-replicated */
#define DS41F_FP4_SIGN_SELECT 0xC080u
#define DS41F_FP4_SIGN_SELECT_STEP 0x1111u
#define DS41F_FP4_HALVES_WORDS 4u
#define DS41F_FP4_KEY_LEAST_SCALE 0x1p-14f
#define DS41F_FP4_KEY_SCALE_HALVES \
	0x01000100u /* times a key record's scale byte: the scale, twice */

/* The E4M3 code of the scale of a group of 16 whose largest magnitude is largest. */
__device__ static __forceinline__ __nv_fp8_storage_t fp4_e4m3_code(float largest)
{
	return __nv_cvt_float_to_fp8(
		__fdiv_rn(fmaxf(largest, DS41F_FP4_E4M3_FLOOR),
			  DS41F_FP4_LARGEST),
		__NV_SATFINITE, __NV_E4M3);
}

/* The scale of a group whose largest magnitude is largest. */
__device__ static __forceinline__ float fp4_scale(float largest, bool is_e4m3)
{
	if (is_e4m3) {
		return __half2float(__half(__nv_cvt_fp8_to_halfraw(
			fp4_e4m3_code(largest), __NV_E4M3)));
	}
	const uint32_t bits =
		__float_as_uint(__fmul_rn(fmaxf(largest, DS41F_FP4_E8M0_FLOOR),
					  1.0f / DS41F_FP4_LARGEST));
	return __uint_as_float((bits & FLOAT32_INFINITY_BITS) +
			       ((bits & DS41F_FP4_FRACTION_MASK) != 0 ?
					DS41F_FP4_EXPONENT_ONE :
					0u));
}

/* The E2M1 magnitude of value (a bfloat16) at scale. */
__device__ static __forceinline__ float fp4_magnitude(float value, float scale)
{
	const float scaled = fabsf(__fdiv_rn(value, scale));
	const float step =
		fmaxf(DS41F_FP4_LEAST_STEP,
		      __fmul_rn(__uint_as_float(__float_as_uint(scaled) &
						FLOAT32_INFINITY_BITS),
				DS41F_FP4_LEAST_STEP));
	return fminf(__fmul_rn(rintf(__fdiv_rn(scaled, step)), step),
		     DS41F_FP4_LARGEST);
}

/* value (a bfloat16) rounded to E2M1 at scale, the product to bfloat16. */
__device__ static __forceinline__ float fp4_rounded(float value, float scale)
{
	return linear_bfloat16_value(linear_bfloat16_bits(__fmul_rn(
		copysignf(fp4_magnitude(value, scale), value), scale)));
}

/* The E2M1 code of value at scale: its magnitude's index among 0, 0.5, 1, 1.5, 2, 3, 4, 6, DS41F_FP4_SIGN for a
 * sign. */
__device__ static __forceinline__ uint32_t fp4_code(float value, float scale)
{
	const float magnitude = fp4_magnitude(value, scale);
	const uint32_t index =
		magnitude < DS41F_FP4_STEP_ONE_FROM ?
			(uint32_t)(magnitude / DS41F_FP4_LEAST_STEP) :
		magnitude < DS41F_FP4_STEP_TWO_FROM ?
			DS41F_FP4_INDEX_OF_TWO +
				(uint32_t)(magnitude -
					   DS41F_FP4_STEP_ONE_FROM) :
			DS41F_FP4_INDEX_OF_FOUR +
				(uint32_t)((magnitude -
					    DS41F_FP4_STEP_TWO_FROM) /
					   DS41F_FP4_STEP_TWO);
	return index | (signbit(value) ? DS41F_FP4_SIGN : 0u);
}

/* A thread's pair rounded to bfloat16 in place; the largest magnitude of its group on group_lanes lanes. */
__device__ static __forceinline__ float fp4_group_largest(float2 *value,
							  uint32_t group_lanes)
{
	value->x = linear_bfloat16_value(linear_bfloat16_bits(value->x));
	value->y = linear_bfloat16_value(linear_bfloat16_bits(value->y));
	float largest = fmaxf(fabsf(value->x), fabsf(value->y));
	for (uint32_t distance = group_lanes >> 1u; distance != 0;
	     distance >>= 1u)
		largest =
			fmaxf(largest, __shfl_xor_sync(DS41F_FP4_EVERY_LANE,
						       largest, (int)distance));
	return largest;
}

/* A thread's pair of a row, its group on group_lanes lanes. */
__device__ static __forceinline__ float2 fp4_pair(float2 value,
						  uint32_t group_lanes,
						  bool is_e4m3)
{
	const float scale =
		fp4_scale(fp4_group_largest(&value, group_lanes), is_e4m3);
	return make_float2(fp4_rounded(value.x, scale),
			   fp4_rounded(value.y, scale));
}

/* fp4_pair of a pool entry's pair as its record keeps it: the byte of its two codes (the first the low nibble), and
 * the E4M3 code of its group's scale into scale_out. */
__device__ static __forceinline__ uint32_t fp4_pair_codes(float2 value,
							  uint32_t *scale_out)
{
	const __nv_fp8_storage_t code =
		fp4_e4m3_code(fp4_group_largest(&value, DS41F_FP4_E4M3_LANES));
	const float scale =
		__half2float(__half(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3)));
	*scale_out = code;
	return fp4_code(value.x, scale) | fp4_code(value.y, scale)
						  << DS41F_FP4_CODE_BITS;
}

/* fp4_pair of an index key's pair as its record keeps it: the byte of its two codes (the first the low nibble), and
 * the high byte of its group's scale in FP16 into scale_out. */
__device__ static __forceinline__ uint32_t fp4_key_codes(float2 value,
							 uint32_t *scale_out)
{
	const float scale =
		fmaxf(fp4_scale(fp4_group_largest(&value, DS41F_FP4_E8M0_LANES),
				false),
		      DS41F_FP4_KEY_LEAST_SCALE);
	*scale_out = (uint32_t)__half_as_ushort(__float2half_rn(scale)) >>
		     BITS_PER_BYTE;
	return fp4_code(value.x, scale) | fp4_code(value.y, scale)
						  << DS41F_FP4_CODE_BITS;
}

__device__ static __forceinline__ uint32_t fp4_select(uint32_t first,
						      uint32_t second,
						      uint32_t selector)
{
	uint32_t result;
	asm("prmt.b32 %0, %1, %2, %3;"
	    : "=r"(result)
	    : "r"(first), "r"(second), "r"(selector));
	return result;
}

/* 8 dims of a record as FP16, two a word (the first the low half): codes their E2M1 codes (the first dim the low
 * nibble), scale their group's, twice. */
__device__ static __forceinline__ uint4 fp4_scaled_halves(uint32_t codes,
							  __half2 scale)
{
	const uint32_t magnitudes = codes & DS41F_FP4_MAGNITUDES;
	const uint32_t high_bytes[DS41F_FP4_WORDS_A_SELECT] = {
		fp4_select(DS41F_FP4_HIGH_BYTES_LOW, DS41F_FP4_HIGH_BYTES_HIGH,
			   magnitudes),
		fp4_select(DS41F_FP4_HIGH_BYTES_LOW, DS41F_FP4_HIGH_BYTES_HIGH,
			   magnitudes >> DS41F_FP4_SELECT_BITS)
	};
	const uint32_t even_signs = codes << DS41F_FP4_CODE_BITS;
	__align__(sizeof(uint4)) uint32_t words[DS41F_FP4_HALVES_WORDS];
#pragma unroll
	for (uint32_t word = 0; word < DS41F_FP4_HALVES_WORDS; word++) {
		const uint32_t magnitude = fp4_select(
			high_bytes[word / DS41F_FP4_WORDS_A_SELECT], 0u,
			DS41F_FP4_PAIR_SELECTS >>
				(word % DS41F_FP4_WORDS_A_SELECT *
				 DS41F_FP4_SELECT_BITS));
		const __half2 product =
			__hmul2(*(const __half2 *)&magnitude, scale);
		words[word] =
			(*(const uint32_t *)&product) |
			(fp4_select(even_signs, codes,
				    DS41F_FP4_SIGN_SELECT +
					    word * DS41F_FP4_SIGN_SELECT_STEP) &
			 DS41F_FP4_HALF_SIGNS);
	}
	return *(const uint4 *)words;
}

/* 8 dims of a pool record: scale_code their group's E4M3 scale. */
__device__ static __forceinline__ uint4 fp4_halves(uint32_t codes,
						   uint32_t scale_code)
{
	return fp4_scaled_halves(
		codes, __half2half2(__half(__nv_cvt_fp8_to_halfraw(
			       (__nv_fp8_storage_t)scale_code, __NV_E4M3))));
}

/* 8 dims of a key record: scale_byte their group's (fp4_key_codes). */
__device__ static __forceinline__ uint4 fp4_key_halves(uint32_t codes,
						       uint32_t scale_byte)
{
	const uint32_t scale = scale_byte * DS41F_FP4_KEY_SCALE_HALVES;
	return fp4_scaled_halves(codes, *(const __half2 *)&scale);
}

#endif
