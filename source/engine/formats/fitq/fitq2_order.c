/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* fitq2_order.c: contract in fitq2_order.h. */
#include "fitq2_order.h"

#include <stdbool.h>
#include <string.h>

#include "fitq2_codes.h"

#define WORD_BITS 32u
#define ROW_STEPS 4u /* a row's quads */
#define PAIR 2u /* of rows, of a row's halves, of a half's quads */
#define NIBBLE_BITS 4u
#define NIBBLE_TOP 3u
#define FINE_BITS_2 2u
#define FINE_BITS_3 3u
#define FINE_BITS_4 4u
#define UPPER_WORDS FITQ2_TILE /* three fine bits: of the upper two */
#define EVERY_BYTE 0x01010101u
#define RUN_WORDS 4u /* of a tile together in its file, a row's of plain8 */
#define MOST_FINE_WORDS 32u
#define MOST_FINE_MOVES \
	(FINE_BITS_4 * FITQ2_TILE * ROW_STEPS) /* each bit alone */

/* Where a step's four values lie: output PAIR pair + row, inputs 8 half + 4 quad on */
struct step_place {
	uint32_t pair, row, half, quad;
};

static struct step_place place_of(uint32_t step)
{
	return (struct step_place){ .pair = step / ROW_STEPS / PAIR,
				    .row = step / ROW_STEPS % PAIR,
				    .half = step / PAIR % PAIR,
				    .quad = step % PAIR };
}

/* fitq2_fine_place of the order here */
static struct fitq2_bit_place card_place(uint32_t bits, uint32_t step,
					 uint32_t bit)
{
	const struct step_place at = place_of(step);
	const uint32_t nibble = NIBBLE_BITS * at.quad;
	if (bits == FINE_BITS_4)
		return (struct fitq2_bit_place){
			PAIR * (PAIR * at.pair + at.half) + at.row, nibble + bit
		};
	if (bits == FINE_BITS_2 || (bits == FINE_BITS_3 && bit > 0))
		return (struct fitq2_bit_place){ PAIR * at.pair + at.row,
						 nibble + FINE_BITS_2 -
							 FINE_BITS_2 * at.half +
							 bit -
							 (bits - FINE_BITS_2) };
	return (struct fitq2_bit_place){
		(bits == FINE_BITS_3 ? UPPER_WORDS : 0u) + at.pair,
		nibble + NIBBLE_TOP - (PAIR * at.row + at.half)
	};
}

/* The word of plain8's tile that holds a row's inputs 4 quad on: in the file 4 row + quad */
static uint32_t plain_word(uint32_t file_word)
{
	const struct step_place at = place_of(file_word);
	return PAIR * (PAIR * (PAIR * at.pair + at.half) + at.quad) + at.row;
}

/* Fine bits that go together: those of mask in word `to` are word `from` turned left */
struct fine_move {
	uint32_t from, to, left, mask;
};
/* A tile's way between the file and a cell: words that stay as they are, then the fine bits' */
struct tile_moves {
	uint32_t whole_words, fine_words, fine_count;
	uint32_t run_words; /* of the whole ones: 1, 2 or 4 that follow each other on both sides */
	struct fine_move fine[MOST_FINE_MOVES];
};

static uint32_t turned_left(uint32_t word, uint32_t left)
{
	return word << left | word >> (WORD_BITS - left) % WORD_BITS;
}

/* A step's bit joins the moves of its word that go the same way */
static void fine_bit_add(struct tile_moves *moves, uint32_t first,
			 struct fitq2_bit_place from, struct fitq2_bit_place to)
{
	const uint32_t left = (to.bit + WORD_BITS - from.bit) % WORD_BITS;
	uint32_t index = first;
	while (index < moves->fine_count &&
	       (moves->fine[index].from != from.word ||
		moves->fine[index].to != to.word ||
		moves->fine[index].left != left))
		index++;
	if (index == moves->fine_count)
		moves->fine[moves->fine_count++] = (struct fine_move){
			.from = from.word, .to = to.word, .left = left
		};
	moves->fine[index].mask |= EVERY_BYTE << to.bit;
}

static void tile_moves_of(uint32_t stored_width, uint32_t tile_words,
			  bool is_from_file, struct tile_moves *moves)
{
	moves->whole_words = tile_words;
	moves->fine_words = moves->fine_count = 0;
	moves->run_words = 1u;
	if (stored_width == EXL3_FITQ2_PLAIN8)
		return;
	const struct fitq2_code_shape *const shape =
		fitq2_code_shape(stored_width - EXL3_FITQ2_FQ0P5);
	moves->whole_words = FITQ2_TILE_VALUES / shape->step_values *
			     shape->step_bits / WORD_BITS;
	moves->fine_words = tile_words - moves->whole_words;
	/* a lane's second tile begins inside a chunk where the first is no whole number of them */
	moves->run_words = (tile_words | moves->whole_words) % RUN_WORDS == 0 ?
				   RUN_WORDS :
				   PAIR;
	const uint32_t steps = FITQ2_TILE * ROW_STEPS;
	uint32_t first =
		0; /* of the pair of rows' moves: no word is two pairs' */
	for (uint32_t step = 0; shape->fine_bits != 0 && step < steps; step++) {
		if (step % (PAIR * ROW_STEPS) == 0)
			first = moves->fine_count;
		for (uint32_t bit = 0; bit < shape->fine_bits; bit++) {
			const struct fitq2_bit_place file = fitq2_fine_place(
							     shape->fine_bits,
							     step, bit),
						     card = card_place(
							     shape->fine_bits,
							     step, bit);
			fine_bit_add(moves, first, is_from_file ? file : card,
				     is_from_file ? card : file);
		}
	}
}

/* Eight tiles, a cell's output tiles at one input tile, on one side of a move: the first's place, the bytes from one to
 * the next, and where each word lies in its tile */
struct tiles_from {
	const unsigned char *first;
	size_t step;
	const uint32_t *word_at;
};
struct tiles_to {
	unsigned char *first;
	size_t step;
	const uint32_t *word_at;
};

/* The words that stay as they are, `bytes` together (a constant, so that each copy is a move or two) */
static inline void whole_moved(const struct tile_moves *moves,
			       struct tiles_from from, struct tiles_to to,
			       size_t bytes)
{
	const uint32_t words = (uint32_t)(bytes / sizeof(uint32_t));
	for (uint32_t word = 0; word < moves->whole_words; word += words)
		for (size_t tile = 0; tile < FITQ2_CELL_TILES; tile++)
			memcpy(to.first + tile * to.step + to.word_at[word],
			       from.first + tile * from.step +
				       from.word_at[word],
			       bytes);
}

static void tiles_moved(const struct tile_moves *moves, struct tiles_from from,
			struct tiles_to to)
{
	if (moves->run_words == RUN_WORDS)
		whole_moved(moves, from, to, RUN_WORDS * sizeof(uint32_t));
	else if (moves->run_words == PAIR)
		whole_moved(moves, from, to, PAIR * sizeof(uint32_t));
	else
		whole_moved(moves, from, to, sizeof(uint32_t));
	/* the fine bits, a word of all eight tiles at a time */
	uint32_t file[MOST_FINE_WORDS][FITQ2_CELL_TILES],
		fine[MOST_FINE_WORDS][FITQ2_CELL_TILES];
	const uint32_t *const from_at = from.word_at + moves->whole_words,
			      *const to_at = to.word_at + moves->whole_words;
	for (uint32_t word = 0; word < moves->fine_words; word++)
		for (size_t tile = 0; tile < FITQ2_CELL_TILES; tile++) {
			memcpy(&file[word][tile],
			       from.first + tile * from.step + from_at[word],
			       sizeof(uint32_t));
			fine[word][tile] = 0;
		}
	for (uint32_t index = 0; index < moves->fine_count; index++) {
		const struct fine_move move = moves->fine[index];
		for (size_t tile = 0; tile < FITQ2_CELL_TILES; tile++)
			fine[move.to][tile] |=
				turned_left(file[move.from][tile], move.left) &
				move.mask;
	}
	for (uint32_t word = 0; word < moves->fine_words; word++)
		for (size_t tile = 0; tile < FITQ2_CELL_TILES; tile++)
			memcpy(to.first + tile * to.step + to_at[word],
			       &fine[word][tile], sizeof(uint32_t));
}

static void tile_alone_moved(uint32_t stored_width, const uint32_t *from,
			     uint32_t *to, bool is_from_file)
{
	uint32_t file_at[EXL3_FITQ2_WORDS_PLAIN8],
		card_at[EXL3_FITQ2_WORDS_PLAIN8];
	for (uint32_t word = 0; word < EXL3_FITQ2_WORDS_PLAIN8; word++) {
		file_at[word] = word * (uint32_t)sizeof(uint32_t);
		card_at[word] = (stored_width == EXL3_FITQ2_PLAIN8 ?
					 plain_word(word) :
					 word) *
				(uint32_t)sizeof(uint32_t);
	}
	struct tile_moves moves;
	tile_moves_of(stored_width,
		      exl3_tile_words(EXL3_CODEBOOK_FITQ2, stored_width),
		      is_from_file, &moves);
	/* eight times the same tile */
	tiles_moved(&moves,
		    (struct tiles_from){ (const unsigned char *)from, 0,
					 is_from_file ? file_at : card_at },
		    (struct tiles_to){ (unsigned char *)to, 0,
				       is_from_file ? card_at : file_at });
}

void fitq2_tile_from_file(uint32_t stored_width, const uint32_t *file,
			  uint32_t *words)
{
	tile_alone_moved(stored_width, file, words, true);
}

void fitq2_tile_to_file(uint32_t stored_width, const uint32_t *words,
			uint32_t *file)
{
	tile_alone_moved(stored_width, words, file, false);
}

/* The steps between a tile's neighbours in the file, and between its runs of 16 bytes */
struct file_steps {
	size_t input_tile, output_tile, run;
};

static struct file_steps steps_of(const struct fitq2_file_matrix *matrix,
				  uint32_t tile_words)
{
	const size_t row = matrix->row_bytes;
	return matrix->stored_width == EXL3_FITQ2_PLAIN8 ?
		       (struct file_steps){ FITQ2_TILE, FITQ2_TILE * row,
					    row } :
		       (struct file_steps){ row, tile_words * sizeof(uint32_t),
					    FITQ2_TILE };
}

uint64_t fitq2_file_span(const struct fitq2_file_matrix *matrix,
			 uint32_t outputs, uint32_t inputs)
{
	const uint32_t tile_words =
		exl3_tile_words(EXL3_CODEBOOK_FITQ2, matrix->stored_width);
	const struct file_steps steps = steps_of(matrix, tile_words);
	const uint64_t last = tile_words * sizeof(uint32_t) - 1u;
	return (uint64_t)(inputs / FITQ2_TILE - 1u) * steps.input_tile +
	       (uint64_t)(outputs / FITQ2_TILE - 1u) * steps.output_tile +
	       last / FITQ2_TILE * steps.run + last % FITQ2_TILE + 1u;
}

/* The file's rows of tiles lie kilobytes apart, too far for the processor to see them coming: those AHEAD input tiles
 * on, asked for now. plain8's lie beside each other. */
#define ROWS_AHEAD 4u
#define LINE_BYTES 64u
static void rows_ahead_fetched(const unsigned char *tiles,
			       const struct file_steps *steps,
			       uint32_t tile_words)
{
	const size_t bytes = steps->run != FITQ2_TILE ?
				     0u :
				     (size_t)FITQ2_CELL_TILES * tile_words *
					     sizeof(uint32_t);
	for (size_t byte = 0; byte < bytes; byte += LINE_BYTES)
		__builtin_prefetch(tiles + ROWS_AHEAD * steps->input_tile +
				   byte);
}

/* Every tile of a row of cells between its place in the file and the cells */
static void cells_moved(const struct fitq2_file_matrix *matrix,
			const unsigned char *from, unsigned char *to,
			uint32_t output_cell, uint32_t input_cells,
			bool is_from_file)
{
	const uint32_t width = matrix->stored_width,
		       tile_words = exl3_tile_words(EXL3_CODEBOOK_FITQ2, width),
		       word_bytes = (uint32_t)sizeof(uint32_t);
	const struct file_steps steps = steps_of(matrix, tile_words);
	const size_t cell_bytes = (size_t)FITQ2_CELL_TILES * FITQ2_CELL_TILES *
				  tile_words * word_bytes;
	struct tile_moves moves;
	tile_moves_of(width, tile_words, is_from_file, &moves);
	/* a tile's words from its first in the file, and in a cell for the two input tiles of the cell's first lane */
	uint32_t file_at[EXL3_FITQ2_WORDS_PLAIN8] = { 0 },
		 cell_at[FITQ2_TILES_A_LANE][EXL3_FITQ2_WORDS_PLAIN8] = {
			 { 0 }
		 };
	for (uint32_t word = 0; word < tile_words; word++) {
		const uint32_t card_word =
			width == EXL3_FITQ2_PLAIN8 ? plain_word(word) : word;
		file_at[word] = (uint32_t)(word / RUN_WORDS * steps.run) +
				word % RUN_WORDS * word_bytes;
		for (uint32_t tile = 0; tile < FITQ2_TILES_A_LANE; tile++)
			cell_at[tile][word] =
				word_bytes *
				fitq2_cell_word(tile_words,
						tile * FITQ2_LANE_TILES, 0,
						card_word);
	}
	const size_t lane_step =
		(size_t)FITQ2_LANE_TILES * RUN_WORDS * word_bytes;
	for (uint32_t input = 0; input < input_cells * FITQ2_CELL_TILES;
	     input++) {
		const size_t file_tiles =
			input * steps.input_tile + (size_t)output_cell *
							   FITQ2_CELL_TILES *
							   steps.output_tile;
		const size_t cell_lane = input / FITQ2_CELL_TILES * cell_bytes +
					 (size_t)(input % FITQ2_LANE_TILES) *
						 RUN_WORDS * word_bytes;
		const uint32_t *const in_cell =
			cell_at[input / FITQ2_LANE_TILES % FITQ2_TILES_A_LANE];
		if (is_from_file) {
			rows_ahead_fetched(from + file_tiles, &steps,
					   tile_words);
			tiles_moved(&moves,
				    (struct tiles_from){ from + file_tiles,
							 steps.output_tile,
							 file_at },
				    (struct tiles_to){ to + cell_lane,
						       lane_step, in_cell });
		} else {
			tiles_moved(&moves,
				    (struct tiles_from){ from + cell_lane,
							 lane_step, in_cell },
				    (struct tiles_to){ to + file_tiles,
						       steps.output_tile,
						       file_at });
		}
	}
}

void fitq2_cells_from_file(const struct fitq2_file_matrix *matrix,
			   const unsigned char *file, uint32_t output_cell,
			   uint32_t input_cells, unsigned char *cells)
{
	cells_moved(matrix, file, cells, output_cell, input_cells, true);
}

void fitq2_cells_to_file(const struct fitq2_file_matrix *matrix,
			 const unsigned char *cells, uint32_t output_cell,
			 uint32_t input_cells, unsigned char *file)
{
	cells_moved(matrix, cells, file, output_cell, input_cells, false);
}
