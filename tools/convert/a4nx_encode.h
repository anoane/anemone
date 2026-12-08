/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * a4nx_encode.h: the cards' A4NX tile search (a4nx_encode.cu; the storage is exl3_storage.h's A4NX).
 * a4nx_encode_exact(bits_x2 4/5/6, tiles, targets [tiles][64][4] (state s's value c, in code units: weight / scale),
 * windows [tiles][64] (state s's 32 - 2 bits_x2 bit window), tile_cost [tiles] or NULL, stream): device pointers; 0
 * or the CUDA error. The objective is integer: a target x clamped to +-31.75 and rounded to 1/32 (X = rint(32 x) +
 * 480), a state's E = sum_c 32 u_c^2 - 2 u_c X_c (u_c - 15 its value c), tile_cost = sum E (the tile's squared error
 * in (1/32 code unit)^2 is 32 tile_cost + sum X^2). The least tile_cost, ties to the least last memory, then at each
 * state the least window; the same on every card and in a4nx_encode_reference. a4nx_encode_search: the same by a
 * given search (A4NX_SEARCH_BOUND; A4NX_SEARCH_FULL, every window; A4NX_SEARCH_BOUND_ALONE, the bound walked one
 * thread a memory), the same result; a4nx_encode_exact takes the fastest (K3 BOUND, K2.5 and K2 BOUND_ALONE).
 * a4nx_encode_beam(bits_x2 4 or 5, width 32, 64, 128, 160, 192, 224, 256, 512, 768 or 1024, ...): the wide beam, not
 * exact (a4nx_encode_reference_beam's windows and costs: a state keeps the width least memories by (cost, memory));
 * K3 has none (its exact search scores fewer windows).
 * a4nx_encode: the default a K. K3 exact; K2.5 and K2 the beam at A4NX_BEAM_WIDTH_K2_5 and A4NX_BEAM_WIDTH_K2
 * (a4nx_beam_width; 0 at K3), the widest width whose time a call beats the contender's final encode (AlexBrandes
 * exllamav3 a4nx 6cfd44b2, EXL3_Q4N_BEAM 128) on every card it runs on, at an MSE no worse than its. The words depend
 * on the width: a conversion records it. a4nx_encode_exact is the knob for quality runs.
 * a4nx_fragment_targets(tiles, weights [tiles][16][16] (input k, output n), scale, targets [tiles][64][4], stream):
 * the search's targets in the engine's fragment order (state s = 2 (4 g + t) + j's value c: input 2 t + (c & 1) +
 * 8 (c >> 1), output g + 8 j) times scale. a4nx_pack(bits_x2, tiles, windows, words [tiles][4 bits_x2], stream): the
 * stored words (exl3_storage.h's A4NX ring, most significant bit first). Both are a4nx_encode_reference.c's
 * a4nx_tile_targets and a4nx_pack_tile.
 */
#ifndef A4NX_ENCODE_H
#define A4NX_ENCODE_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum a4nx_search {
	A4NX_SEARCH_BOUND = 0,
	A4NX_SEARCH_FULL = 1,
	A4NX_SEARCH_BOUND_ALONE = 2
};

#define A4NX_BEAM_WIDTH_K2_5 160
#define A4NX_BEAM_WIDTH_K2 192

int a4nx_encode(int bits_x2, long tiles, const float *targets,
		uint32_t *windows, int64_t *tile_cost, cudaStream_t stream);
int a4nx_encode_exact(int bits_x2, long tiles, const float *targets,
		      uint32_t *windows, int64_t *tile_cost,
		      cudaStream_t stream);
int a4nx_beam_width(int bits_x2);
int a4nx_fragment_targets(long tiles, const float *weights, float scale,
			  float *targets, cudaStream_t stream);
int a4nx_pack(int bits_x2, long tiles, const uint32_t *windows, uint32_t *words,
	      cudaStream_t stream);
int a4nx_encode_search(int search, int bits_x2, long tiles,
		       const float *targets, uint32_t *windows,
		       int64_t *tile_cost, cudaStream_t stream);
int a4nx_encode_beam(int bits_x2, int width, long tiles, const float *targets,
		     uint32_t *windows, int64_t *tile_cost,
		     cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif
