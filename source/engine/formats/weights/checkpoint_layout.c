/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * checkpoint_layout.c: contract in checkpoint_layout.h.
 *
 * Both formats give a warp's lanes 4 g .. 4 g + 3 (g = 0..7) the outputs g and g + 8 of a tile, 64 stored bytes for
 * 32 source bytes of each of the two rows. With the pair's bytes side by side those 64 bytes are one permutation of
 * them, the same for every g, load and tile: one byte shuffle a 64 bytes.
 */
#include "checkpoint_layout.h"

#include <string.h>

#if defined(__AVX512VBMI__)
#include <immintrin.h>
#endif

#define PAIRED_OUTPUTS 8u /* outputs g and g + 8 share a lane */
#define ROW_BYTES 32u /* of one row in the stored bytes of one lane group */
#define GROUP_BYTES 64u /* stored by the four lanes of a lane group */
#define LOAD_BYTES 512u /* stored by a warp: eight lane groups */
#define E2M1_LOAD_INPUTS 64u
#define E4M3_LOAD_INPUTS 32u
#define INPUTS_PER_SCALE 32u
#define LOW_HALVES 0x0Fu
#define HIGH_HALVES 0xF0u
#define HALF_BITS 4u
#define BYTE_BITS 8u
#define BYTE_MASK 0xFFu
#define E4M3_MAGNITUDE 0x7Fu /* all set: no number */
#define E8M0_NOT_A_NUMBER 0xFF
#define SCALE_WORD_BYTES 4u

/* Where stored byte n of a lane group comes from in its pair's 64 bytes.
 * 4 bits: n = 16 t + 4 step + 2 h + r / 2 is byte 8 step + 4 (r / 2) + t of half h of the pair, half 0 holding the two
 * rows' low codes and half 1 their high ones. 8 bits: n = 16 t + 4 q + 2 i + o is byte 8 q + 2 t + i of row o. */
static const unsigned char e2m1_from[GROUP_BYTES] = {
	0, 4, 32, 36, 8,  12, 40, 44, 16, 20, 48, 52, 24, 28, 56, 60,
	1, 5, 33, 37, 9,  13, 41, 45, 17, 21, 49, 53, 25, 29, 57, 61,
	2, 6, 34, 38, 10, 14, 42, 46, 18, 22, 50, 54, 26, 30, 58, 62,
	3, 7, 35, 39, 11, 15, 43, 47, 19, 23, 51, 55, 27, 31, 59, 63
};
static const unsigned char e4m3_from[GROUP_BYTES] = {
	0, 32, 1, 33, 8,  40, 9,  41, 16, 48, 17, 49, 24, 56, 25, 57,
	2, 34, 3, 35, 10, 42, 11, 43, 18, 50, 19, 51, 26, 58, 27, 59,
	4, 36, 5, 37, 12, 44, 13, 45, 20, 52, 21, 53, 28, 60, 29, 61,
	6, 38, 7, 39, 14, 46, 15, 47, 22, 54, 23, 55, 30, 62, 31, 63
};

void checkpoint_e2m1_codes_tile(unsigned char *stored,
				const unsigned char *codes, uint32_t input_size)
{
	const size_t row_bytes = input_size >> 1u;
	const uint32_t loads = input_size / E2M1_LOAD_INPUTS;
#if defined(__AVX512VBMI__)
	const __m512i from = _mm512_loadu_si512(e2m1_from);
	const __m256i low = _mm256_set1_epi8((char)LOW_HALVES);
#endif
	for (uint32_t group = 0; group < PAIRED_OUTPUTS; group++) {
		const unsigned char *const first = codes + group * row_bytes;
		const unsigned char *const second =
			first + PAIRED_OUTPUTS * row_bytes;
		for (uint32_t load = 0; load < loads; load++) {
			unsigned char *const to = stored +
						  (size_t)load * LOAD_BYTES +
						  (size_t)group * GROUP_BYTES;
			const size_t at = (size_t)load * ROW_BYTES;
#if defined(__AVX512VBMI__)
			const __m256i a = _mm256_loadu_si256(
				(const __m256i_u *)(const void *)(first + at));
			const __m256i b = _mm256_loadu_si256(
				(const __m256i_u *)(const void *)(second + at));
			const __m256i lows = _mm256_or_si256(
				_mm256_and_si256(a, low),
				_mm256_slli_epi16(_mm256_and_si256(b, low),
						  (int)HALF_BITS));
			const __m256i highs = _mm256_or_si256(
				_mm256_and_si256(
					_mm256_srli_epi16(a, (int)HALF_BITS),
					low),
				_mm256_andnot_si256(low, b));
			const __m512i pair = _mm512_inserti64x4(
				_mm512_castsi256_si512(lows), highs, 1);
			_mm512_storeu_si512(to, _mm512_permutexvar_epi8(from,
									pair));
#else
			unsigned char pair[GROUP_BYTES];
			for (uint32_t byte = 0; byte < ROW_BYTES; byte++) {
				const unsigned a = first[at + byte];
				const unsigned b = second[at + byte];
				pair[byte] =
					(unsigned char)((a & LOW_HALVES) |
							(b & LOW_HALVES)
								<< HALF_BITS);
				pair[ROW_BYTES + byte] =
					(unsigned char)(a >> HALF_BITS |
							(b & HIGH_HALVES));
			}
			for (uint32_t byte = 0; byte < GROUP_BYTES; byte++)
				to[byte] = pair[e2m1_from[byte]];
#endif
		}
	}
}

bool checkpoint_e2m1_scales_tile(unsigned char *stored,
				 const unsigned char *scales,
				 uint32_t input_size)
{
	const size_t row_bytes = input_size / INPUTS_PER_SCALE;
	const uint32_t loads = input_size / E2M1_LOAD_INPUTS;
	unsigned char *to = stored;
	/* a word of the stored scales: byte 2 q + r is scale 2 load + q of output g + 8 r */
	for (uint32_t load = 0; load < loads; load++) {
		const unsigned char *row = scales + (size_t)load * (1u + 1u);
		for (uint32_t group = 0; group < PAIRED_OUTPUTS; group++) {
			const unsigned char *const other =
				row + PAIRED_OUTPUTS * row_bytes;
			const uint32_t word =
				(uint32_t)row[0] |
				(uint32_t)other[0] << BYTE_BITS |
				(uint32_t)row[1] << (BYTE_BITS + BYTE_BITS) |
				(uint32_t)other[1]
					<< (BYTE_BITS + BYTE_BITS + BYTE_BITS);
			memcpy(to, &word, sizeof(word));
			to += SCALE_WORD_BYTES;
			row += row_bytes;
		}
	}
	return memchr(scales, E8M0_NOT_A_NUMBER,
		      CHECKPOINT_TILE_OUTPUTS * row_bytes) == NULL;
}

bool checkpoint_e4m3_codes_tile(unsigned char *stored,
				const unsigned char *codes, uint32_t input_size)
{
	const size_t row_bytes = input_size;
	const uint32_t loads = input_size / E4M3_LOAD_INPUTS;
#if defined(__AVX512VBMI__)
	const __m512i from = _mm512_loadu_si512(e4m3_from);
	const __m512i magnitude = _mm512_set1_epi8((char)E4M3_MAGNITUDE);
	__mmask64 no_numbers = 0;
#else
	bool is_whole = true;
#endif
	for (uint32_t group = 0; group < PAIRED_OUTPUTS; group++) {
		const unsigned char *const first = codes + group * row_bytes;
		const unsigned char *const second =
			first + PAIRED_OUTPUTS * row_bytes;
		for (uint32_t load = 0; load < loads; load++) {
			unsigned char *const to = stored +
						  (size_t)load * LOAD_BYTES +
						  (size_t)group * GROUP_BYTES;
			const size_t at = (size_t)load * ROW_BYTES;
#if defined(__AVX512VBMI__)
			const __m512i pair = _mm512_inserti64x4(
				_mm512_castsi256_si512(_mm256_loadu_si256((
					const __m256i_u *)(const void *)(first +
									 at))),
				_mm256_loadu_si256((
					const __m256i_u *)(const void *)(second +
									 at)),
				1);
			no_numbers |= _mm512_cmpeq_epi8_mask(
				_mm512_and_si512(pair, magnitude), magnitude);
			_mm512_storeu_si512(to, _mm512_permutexvar_epi8(from,
									pair));
#else
			for (uint32_t byte = 0; byte < GROUP_BYTES; byte++) {
				const uint32_t source = e4m3_from[byte];
				to[byte] =
					source < ROW_BYTES ?
						first[at + source] :
						second[at + source - ROW_BYTES];
				is_whole = is_whole &&
					   (to[byte] & E4M3_MAGNITUDE) !=
						   E4M3_MAGNITUDE;
			}
#endif
		}
	}
#if defined(__AVX512VBMI__)
	return no_numbers == 0;
#else
	return is_whole;
#endif
}
