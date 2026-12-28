/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_order_test: a FITQ 2.0 matrix's tiles in the cards' order (fitq2_order.h), every stored width, on the host.
 *   - Each fine bit alone: the decoder of the file's words (fitq2_codes.h) names the one value it changes, and the
 *     header's text the place its bit then has. A ring's word stays where it is, a plain byte goes where the text says.
 *   - The half of a fused record, two cells of outputs by three of inputs: every word of every tile at the place worked
 *     out here, back into a file that holds the same bytes, with the other half's as they were; the span's two ends.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/formats/fitq/fitq2_order.h"
#include "engine/formats/weights/exl3_storage.h"

#define TILE 16u
#define TILES_A_SIDE 8u /* of a cell */
#define OUTPUT_CELLS 2u
#define INPUT_CELLS 3u
#define OUTPUTS (OUTPUT_CELLS * EXL3_TRANSFORM)
#define INPUTS (INPUT_CELLS * EXL3_TRANSFORM)
#define FUSED_OUTPUTS (OUTPUTS + OUTPUTS)
#define MOST_WORDS 64u
#define WORD_BITS 32u
#define BYTE_BITS 8u
#define NIBBLE_BITS 4u
#define LANES 32u
#define QUAD 4u
#define PAIR 2u
#define NIBBLE_TOP 3u
#define UNTOUCHED 0x5Au
#define SEED 20261227u
#define MULTIPLIER 1664525u
#define INCREMENT 1013904223u
#define TOP_BYTE 24u

static uint32_t failures;
static uint32_t state = SEED;

static void expect(bool holds, const char *what, uint32_t width)
{
	if (!holds) {
		failures++;
		(void)fprintf(stderr, "FAILED: %s, stored width %u\n", what,
			      width);
	}
}

/* The text's place of bit `bit` of value p's fine bits, counted from the first bit behind the ring */
static uint32_t fine_place(uint32_t bits, uint32_t p, uint32_t bit)
{
	const uint32_t row = p / TILE, i = row / PAIR, r = row % PAIR,
		       input = p % TILE, half = input / BYTE_BITS,
		       quad = input / QUAD % PAIR,
		       nibble = input % QUAD * BYTE_BITS + NIBBLE_BITS * quad,
		       low = nibble + NIBBLE_TOP - (PAIR * r + half),
		       two = nibble + PAIR - PAIR * half;
	switch (bits) {
	case 1u:
		return i * WORD_BITS + low;
	case PAIR:
		return row * WORD_BITS + two + bit;
	case NIBBLE_TOP:
		return bit == 0 ? (TILE + i) * WORD_BITS + low :
				  row * WORD_BITS + two + bit - 1u;
	default:
		return (QUAD * i + PAIR * half + r) * WORD_BITS + nibble + bit;
	}
}

static bool one_bit(const uint32_t *words, uint32_t count, uint32_t place)
{
	bool holds = true;
	for (uint32_t word = 0; word < count; word++)
		holds = holds &&
			words[word] == (word == place / WORD_BITS ?
						1u << place % WORD_BITS :
						0u);
	return holds;
}

static void tile_bits_checked(uint32_t width)
{
	const uint32_t words = exl3_tile_words(EXL3_CODEBOOK_FITQ2, width);
	const struct fitq2_code_shape *const shape =
		width == EXL3_FITQ2_PLAIN8 ? NULL :
					     fitq2_code_shape(width - 1u);
	const uint32_t ring =
		shape == NULL ? 0u : words - shape->fine_bits * BYTE_BITS;
	uint8_t none[FITQ2_TILE_VALUES], values[FITQ2_TILE_VALUES];
	uint32_t file[MOST_WORDS] = { 0 }, card[MOST_WORDS], back[MOST_WORDS];
	bool is_placed = true, is_back = true;
	if (shape != NULL)
		fitq2_decode_tile(width - 1u, file, none);
	for (uint32_t bit = 0; bit < words * WORD_BITS; bit++) {
		uint32_t place = bit;
		file[bit / WORD_BITS] = 1u << bit % WORD_BITS;
		if (shape == NULL) {
			const uint32_t row = bit / WORD_BITS / QUAD,
				       quad = bit / WORD_BITS % QUAD;
			place = (BYTE_BITS * (row / PAIR) +
				 QUAD * (quad / PAIR) + PAIR * (quad % PAIR) +
				 row % PAIR) *
					WORD_BITS +
				bit % WORD_BITS;
		} else if (bit >= ring * WORD_BITS) {
			uint32_t p = 0, changed = 0, step = 0;
			fitq2_decode_tile(width - 1u, file, values);
			for (uint32_t at = 0; at < FITQ2_TILE_VALUES; at++)
				if (values[at] != none[at]) {
					changed++;
					p = at;
				}
			while (shape->fine_scale << step !=
				       (uint32_t)(values[p] - none[p]) &&
			       step < shape->fine_bits)
				step++;
			is_placed = is_placed && changed == 1u &&
				    step < shape->fine_bits;
			place = ring * WORD_BITS +
				fine_place(shape->fine_bits, p, step);
		}
		fitq2_tile_from_file(width, file, card);
		is_placed = one_bit(card, words, place) && is_placed;
		fitq2_tile_to_file(width, card, back);
		is_back = memcmp(back, file, words * sizeof(*file)) == 0 &&
			  is_back;
		file[bit / WORD_BITS] = 0;
	}
	expect(is_placed, "a bit is not where the text says", width);
	expect(is_back, "a bit does not come back", width);
}

/* Byte `byte` of the tile (input, output) in the file of the fused record */
static size_t file_at(uint32_t width, uint32_t tile_bytes, uint32_t input,
		      uint32_t output, uint32_t byte)
{
	return width == EXL3_FITQ2_PLAIN8 ?
		       ((size_t)output * TILE + byte / TILE) * (size_t)INPUTS +
			       (size_t)input * TILE + byte % TILE :
		       ((size_t)input * (size_t)(FUSED_OUTPUTS / TILE) +
			output) * tile_bytes +
			       byte;
}

static void matrix_checked(uint32_t width)
{
	static unsigned char file[FUSED_OUTPUTS * INPUTS], back[sizeof(file)],
		cells[OUTPUTS * INPUTS];
	const uint32_t words = exl3_tile_words(EXL3_CODEBOOK_FITQ2, width),
		       tile_bytes = words * (uint32_t)sizeof(uint32_t);
	const struct fitq2_file_matrix matrix = {
		.stored_width = width,
		.row_bytes = width == EXL3_FITQ2_PLAIN8 ?
				     (size_t)INPUTS :
				     (size_t)(FUSED_OUTPUTS / TILE) * tile_bytes
	};
	/* the record's second half */
	const size_t first = file_at(width, tile_bytes, 0, OUTPUTS / TILE, 0);
	const size_t cell_bytes =
		(size_t)TILES_A_SIDE * TILES_A_SIDE * tile_bytes;
	for (size_t at = 0; at < sizeof(file); at++) {
		state = state * MULTIPLIER + INCREMENT;
		file[at] = (unsigned char)(state >> TOP_BYTE);
	}
	for (uint32_t row = 0; row < OUTPUT_CELLS; row++)
		fitq2_cells_from_file(&matrix, file + first, row, INPUT_CELLS,
				      cells + (size_t)row * INPUT_CELLS *
						      cell_bytes);
	bool is_same = true;
	for (uint32_t output = 0; output < OUTPUTS / TILE; output++)
		for (uint32_t input = 0; input < INPUTS / TILE; input++) {
			uint32_t tile[MOST_WORDS] = { 0 }, moved[MOST_WORDS];
			for (uint32_t byte = 0; byte < tile_bytes; byte++)
				((unsigned char *)tile)[byte] = file[file_at(
					width, tile_bytes, input,
					OUTPUTS / TILE + output, byte)];
			fitq2_tile_from_file(width, tile, moved);
			const unsigned char *const cell =
				cells + (output / TILES_A_SIDE * INPUT_CELLS +
					 input / TILES_A_SIDE) *
						cell_bytes;
			const uint32_t lane =
				output % TILES_A_SIDE * QUAD + input % QUAD;
			for (uint32_t word = 0; word < words; word++) {
				const uint32_t at =
					word +
					(input / QUAD % PAIR != 0 ? words : 0u);
				const size_t place =
					((size_t)(at / QUAD) * LANES + lane) *
						QUAD +
					at % QUAD;
				is_same = memcmp(cell + place * sizeof(*moved),
						 &moved[word],
						 sizeof(*moved)) == 0 &&
					  is_same;
			}
		}
	expect(is_same, "a word is not at its lane's place", width);
	memset(back, UNTOUCHED, sizeof(back));
	for (uint32_t row = 0; row < OUTPUT_CELLS; row++)
		fitq2_cells_to_file(
			&matrix, cells + (size_t)row * INPUT_CELLS * cell_bytes,
			row, INPUT_CELLS, back + first);
	uint32_t held = 0;
	size_t last = 0;
	is_same = true;
	for (uint32_t output = 0; output < FUSED_OUTPUTS / TILE; output++)
		for (uint32_t input = 0; input < INPUTS / TILE; input++)
			for (uint32_t byte = 0; byte < tile_bytes; byte++) {
				const size_t at = file_at(width, tile_bytes,
							  input, output, byte);
				const bool is_ours = output >= OUTPUTS / TILE;
				is_same = back[at] == (is_ours ? file[at] :
								 UNTOUCHED) &&
					  is_same;
				held += is_ours;
				last = is_ours && at > last ? at : last;
			}
	expect(is_same && held == OUTPUTS / TILE * (INPUTS / TILE) * tile_bytes,
	       "the file's bytes do not come back", width);
	expect(first + fitq2_file_span(&matrix, OUTPUTS, INPUTS) == last + 1u,
	       "the span does not end at the last byte", width);
}

int main(void)
{
	for (uint32_t width = EXL3_FITQ2_FQ0P5; width <= EXL3_FITQ2_PLAIN8;
	     width++) {
		tile_bits_checked(width);
		matrix_checked(width);
	}
	if (failures == 0)
		(void)printf("fitq2_order_test: PASS\n");
	return failures == 0 ? 0 : 1;
}
