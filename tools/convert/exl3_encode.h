/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_encode.h: the cards' EXL3 tile encoder (exl3_encode.cu), exl3_encode_reference.c's states bit for bit.
 * exl3_encode(bits K 1..8, codebook and numerics as exl3_encode_reference.h's, tiles, targets [tiles][256], states
 * [tiles][256], values [tiles][256] or NULL, tile_cost [tiles] or NULL, stream): device pointers; 0 or the CUDA error.
 * exl3_encode_loads_ahead(on): EXACT K 2 and 3 on sm_80 load a group's predecessor costs during the previous group's
 * compute, the same states (on, the default: faster on the CMP 170HX; 0 turns it off). A process-wide knob.
 * exl3_encode_k1_kernel(kind): EXACT K = 1's kernel, the same states from each: 0 the default (the rotated resident
 * kernel where its 128 KB fit a block, else the necklace kernel), 1 the streamed kernel, 2 the necklace kernel, 3 the
 * rotated kernel (each where it fits a block, else the streamed). A process-wide knob; other values mean 0.
 */
#ifndef EXL3_ENCODE_H
#define EXL3_ENCODE_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int exl3_encode(int bits, int codebook, int numerics, long tiles,
		const float *targets, uint16_t *states, float *values,
		float *tile_cost, cudaStream_t stream);
void exl3_encode_loads_ahead(int on);
void exl3_encode_k1_kernel(int kind);

#ifdef __cplusplus
}
#endif

#endif
