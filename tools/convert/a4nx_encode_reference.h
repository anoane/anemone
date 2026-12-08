/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * a4nx_encode_reference.h: the exact A4NX tile search on the CPU (a4nx_encode_reference.c), the normative form of
 * a4nx_encode.cu's: the same arguments as a4nx_encode (a4nx_encode.h) on host memory; 0, or -1 for a bits_x2 other
 * than 4, 5 or 6 or no memory. a4nx_target_units: a target's X; a4nx_state_error: a window's E on four X.
 * a4nx_pack_tile / a4nx_unpack_tile: a tile's 64 windows to and from its 2 n stored words (exl3_storage.h's A4NX;
 * another bits_x2 writes nothing);
 * a4nx_tile_targets: a tile's targets in state order from its 16 x 16 weights times scale (the fragment order).
 * a4nx_encode_reference_beam: the wide beam on the same objective (width memories a state, the least by (cost,
 * memory); each memory's least (cost, window) from them), not exact.
 */
#ifndef A4NX_ENCODE_REFERENCE_H
#define A4NX_ENCODE_REFERENCE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int a4nx_encode_reference(int bits_x2, long tiles, const float *targets,
			  uint32_t *windows, int64_t *tile_cost);
int a4nx_encode_reference_beam(int bits_x2, int width, long tiles,
			       const float *targets, uint32_t *windows,
			       int64_t *tile_cost);
int32_t a4nx_target_units(float x);
int32_t a4nx_state_error(uint32_t window, const int32_t *units);
void a4nx_pack_tile(int bits_x2, const uint32_t *windows, uint32_t *words);
void a4nx_unpack_tile(int bits_x2, const uint32_t *words, uint32_t *windows);
void a4nx_tile_targets(const float *weights, long row_stride, float scale,
		       float *targets);

#ifdef __cplusplus
}
#endif

#endif
