/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_order.h: the order in which a pack, and so a card, holds the tiles of a FITQ 2.0 matrix: the one its kernels
 * read in their loops, made of the file's while a shard is read. The same bits as the file's, no byte more.
 *
 * A matrix is [outputs / 128][inputs / 128] cells, a cell the 8 x 8 tiles of 128 outputs and one activation block:
 * [chunk of 16 bytes][lane 0 .. 31] of uint32 [4]. Lane 4 g + t holds the cell's output tile g, of it the input tiles
 * t and then t + 4, tile_words words each. A slice of whole cells is so a slice of rows and of columns of them.
 * Inside a tile the ring's words stay as they are. Of the fine bits, value 4 (4 row + 2 half + quad) + v of a tile
 * (output `row` = 2 i + r, input 8 half + 4 quad + v) lies in byte v, in the low nibble for quad 0 and the high one
 * for quad 1, so that a masked word is an operand of eight 4-bit factors:
 *   1 bit    word i, the nibble's bit 3 - (2 r + half)
 *   2 bits   word row, the nibble's bits from 2 - 2 half on
 *   3 bits   the upper two as 2 bits in 16 words, then the lowest as 1 bit in 8
 *   4 bits   word 4 i + 2 half + r, the whole nibble
 * plain8's bytes: word 8 i + 4 half + 2 quad + r is the row's four inputs 8 half + 4 quad on.
 */
#ifndef FITQ2_ORDER_H
#define FITQ2_ORDER_H

#include <stddef.h>
#include <stdint.h>

#include "engine/formats/weights/exl3_storage.h"

#define FITQ2_CELL_TILES 8u /* a side's */
#define FITQ2_CELL_LANES 32u
#define FITQ2_LANE_WORDS 4u /* of a chunk */
#define FITQ2_LANE_TILES 4u /* the input tiles between a lane's two */
#define FITQ2_TILES_A_LANE 2u

/* Where in its cell a word of the tile (input tile, output tile, both of the matrix or of the cell) lies, in words */
EXL3_WIDTH_FUNCTION uint32_t fitq2_cell_word(uint32_t tile_words,
					     uint32_t input_tile,
					     uint32_t output_tile,
					     uint32_t word)
{
	const uint32_t lane =
		output_tile % FITQ2_CELL_TILES * FITQ2_LANE_TILES +
		input_tile % FITQ2_LANE_TILES;
	const uint32_t at = input_tile / FITQ2_LANE_TILES % FITQ2_TILES_A_LANE *
				    tile_words +
			    word;
	return (at / FITQ2_LANE_WORDS * FITQ2_CELL_LANES + lane) *
		       FITQ2_LANE_WORDS +
	       at % FITQ2_LANE_WORDS;
}

#ifndef __CUDACC__
/* A matrix in its file: tiles [inputs / 16][outputs / 16] of tile_words, plain8 bytes [outputs][inputs] */
struct fitq2_file_matrix {
	uint32_t stored_width; /* enum exl3_fitq2_width */
	/* from a row of tiles, or of bytes, to the next: a fused record's rows hold other outputs too */
	uint32_t row_bytes;
};

/* The bytes from the matrix's first to its last in the file */
uint64_t fitq2_file_span(const struct fitq2_file_matrix *matrix,
			 uint32_t outputs, uint32_t inputs);
/* Row `output_cell` of a matrix's cells, `input_cells` of them, from the matrix's first byte in the file */
void fitq2_cells_from_file(const struct fitq2_file_matrix *matrix,
			   const unsigned char *file, uint32_t output_cell,
			   uint32_t input_cells, unsigned char *cells);
/* The way back, for who reads the format itself: file's other bytes stay as they are */
void fitq2_cells_to_file(const struct fitq2_file_matrix *matrix,
			 const unsigned char *cells, uint32_t output_cell,
			 uint32_t input_cells, unsigned char *file);
/* A tile's words alone, tile_words of them */
void fitq2_tile_from_file(uint32_t stored_width, const uint32_t *file,
			  uint32_t *words);
void fitq2_tile_to_file(uint32_t stored_width, const uint32_t *words,
			uint32_t *file);
#endif

#endif
