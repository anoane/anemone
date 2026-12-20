/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * checkpoint_layout.h: a quantized matrix from the bytes a checkpoint stores to the bytes the kernels read.
 *
 * Contract:
 *   - weight_format_seam.h's two LANE ORDER paragraphs define the stored bytes; tools/convert/kernel_layouts.py is the
 *     converter's writing of the same rearrangement, and checkpoint_layout_test.c holds this one against those
 *     paragraphs code by code. A checkpoint stores a matrix as "<name>.weight" (4 bits: two codes to a byte, the
 *     lower input in the low half; 8 bits: a byte a code) and "<name>.scale", both row by row.
 *   - Everything goes by TILES of CHECKPOINT_TILE_OUTPUTS outputs. A tile of codes has the same bytes, at the same
 *     offset, in the checkpoint's tensor and in the stored matrix, and so has a tile of 4-bit scales: whoever reads a
 *     range of a stored matrix reads the range's whole tiles of the source. The scales of an 8-bit matrix are stored
 *     as the checkpoint has them.
 *   - Neither pointer needs an alignment; the two ranges are disjoint. input_size is one the format stores.
 */
#ifndef CHECKPOINT_LAYOUT_H
#define CHECKPOINT_LAYOUT_H

#include <stdbool.h>
#include <stdint.h>

#define CHECKPOINT_TILE_OUTPUTS 16u

/* The bytes of a tile: 4-bit codes, their scales, 8-bit codes. */
static inline uint64_t checkpoint_e2m1_codes_tile_bytes(uint32_t input_size)
{
	return (uint64_t)input_size * (CHECKPOINT_TILE_OUTPUTS >> 1u);
}
static inline uint64_t checkpoint_e2m1_scales_tile_bytes(uint32_t input_size)
{
	return (uint64_t)input_size >> 1u;
}
static inline uint64_t checkpoint_e4m3_codes_tile_bytes(uint32_t input_size)
{
	return (uint64_t)input_size * CHECKPOINT_TILE_OUTPUTS;
}

/* One tile each. False when the tile holds a code that is no number (a scale 0xFF; an E4M3 code 0x7F or 0xFF), which
 * no pack stores; every 4-bit code is a number. */
void checkpoint_e2m1_codes_tile(unsigned char *stored,
				const unsigned char *codes,
				uint32_t input_size);
bool checkpoint_e2m1_scales_tile(unsigned char *stored,
				 const unsigned char *scales,
				 uint32_t input_size);
bool checkpoint_e4m3_codes_tile(unsigned char *stored,
				const unsigned char *codes,
				uint32_t input_size);

#endif
