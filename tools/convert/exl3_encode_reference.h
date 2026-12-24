/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_encode_reference.h: the normative EXL3 tile encoder (exl3_encode_reference.c). Codebooks by exllamav3's
 * numbers; EXL3_ENCODE_EXACT (fp32, the default) or EXL3_ENCODE_FP16 (exllamav3's numerics and states).
 * exl3_encode_reference(bits K 1..8, codebook, numerics, tiles, targets [tiles][256], states [tiles][256], values
 * [tiles][256] or NULL, tile_cost [tiles] or NULL): 0, or -1 on bad arguments or no memory.
 * exl3_encode_codebook(codebook, values [EXL3_ENCODE_STATES]): the value of every 16-bit state.
 */
#ifndef EXL3_ENCODE_REFERENCE_H
#define EXL3_ENCODE_REFERENCE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum exl3_encode_codebook {
	EXL3_ENCODE_3INST = 0,
	EXL3_ENCODE_MCG = 1,
	EXL3_ENCODE_MUL1 = 2
};
enum exl3_encode_numerics { EXL3_ENCODE_EXACT = 0, EXL3_ENCODE_FP16 = 1 };

#define EXL3_ENCODE_STATES 65536

int exl3_encode_reference(int bits, int codebook, int numerics, long tiles,
			  const float *targets, uint16_t *states, float *values,
			  float *tile_cost);
void exl3_encode_codebook(int codebook, float *values);

#ifdef __cplusplus
}
#endif

#endif
