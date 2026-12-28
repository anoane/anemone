/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * storage_fitq2_shapes_test.c: the reader of a snapshot's pack (storage_snapshot.h) over FITQ 2.0 matrices of the
 * shapes and codes a real map has beside its experts, the largest 157 MB: a file of drawn bytes, a pack of one matrix
 * of it at a time.
 *   - The whole matrix by the loader's pieces of 16 MiB and by uneven ones, and single ranges inside a row of cells:
 *     the bytes fitq2_order.h makes of the whole file, and none beyond the destination.
 *   - The embedding's and the head's rows, made of a byte a value, by the same pieces.
 * A matrix in a trellis code is read whole for any part of it, so one larger than a window of SNAPSHOT_WINDOW_BYTES is
 * what the working memory must be made for.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "engine/formats/fitq/fitq2_order.h"
#include "engine/formats/fitq/fitq2_rows.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/storage/io/storage_snapshot.h"

#define FILE_BYTES (6144ull * 25600u + BEFORE + PACK_BLOCK_BYTES)
#define BEFORE 8204u /* a shard's header: no whole block */
#define LOADER_PIECE 16777216u
#define UNEVEN_PIECE (5u * 1048576u + 3u * PACK_BLOCK_BYTES)
#define SMALL_PIECE 40000u
#define SMALL_READS 24u
#define GUARD_BYTES 4096u
#define GUARD 0xA7
#define SEED 0x9E3779B97F4A7C15ull
#define MULTIPLIER 6364136223846793005ull
#define INCREMENT 1442695040888963407ull
#define HIGH_WORD 33u
#define HEAD_INPUTS 5120u
#define HEAD_ROWS 3500u /* more than a part's */
#define HEAD_SCALE 0x1p-7f
#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))

struct matrix_shape {
	const char *name;
	uint32_t stored_width, inputs, outputs;
};
static const struct matrix_shape shapes[] = {
	{ "wq_a", EXL3_FITQ2_PLAIN8, 5120, 1280 },
	{ "wkv", EXL3_FITQ2_PLAIN8, 5120, 512 },
	{ "wq_b, fq6", EXL3_FITQ2_FQ6, 1280, 32768 },
	{ "wq_b, fq5p5", EXL3_FITQ2_FQ5P5, 1280, 32768 },
	{ "wq_b, fq5", EXL3_FITQ2_FQ5, 1280, 32768 },
	{ "indexer wq_b", EXL3_FITQ2_PLAIN8, 1280, 4096 },
	{ "wo_a, plain8", EXL3_FITQ2_PLAIN8, 4096, 8192 },
	{ "wo_a, fq6", EXL3_FITQ2_FQ6, 4096, 8192 },
	{ "wo_b, fq6", EXL3_FITQ2_FQ6, 8192, 5120 },
	{ "wo_b, fq5p5", EXL3_FITQ2_FQ5P5, 8192, 5120 },
	{ "wo_b, fq5", EXL3_FITQ2_FQ5, 8192, 5120 },
	{ "shared w1 and w3", EXL3_FITQ2_FQ4, 5120, 2304 },
	{ "shared w2", EXL3_FITQ2_FQ4, 2304, 5120 },
	{ "n-gram wkv", EXL3_FITQ2_PLAIN8, 6144, 25600 }
};

static int failures;
static uint64_t state = SEED;
static char folder[] = "/tmp/anemone_fitq2_shapes_XXXXXX";

static bool expect(bool condition, const char *name, const char *what)
{
	if (!condition) {
		failures++;
		(void)fprintf(stderr, "FAILED: %s: %s\n", name, what);
	}
	return condition;
}
static uint32_t drawn(void)
{
	state = state * MULTIPLIER + INCREMENT;
	return (uint32_t)(state >> HIGH_WORD);
}

/* Bytes [offset, offset + byte_count) of the pack are expected's, and no other byte of the destination is written */
static bool range_is(const struct storage_reader *reader,
		     const unsigned char *expected, unsigned char *destination,
		     uint64_t offset, uint64_t byte_count)
{
	memset(destination + byte_count, GUARD, GUARD_BYTES);
	bool is_same =
		storage_snapshot.reader_read(reader, 0, offset, destination,
					     byte_count) == STATUS_OK &&
		memcmp(destination, expected + offset, (size_t)byte_count) == 0;
	for (uint32_t at = 0; at < GUARD_BYTES; at++)
		is_same = is_same && destination[byte_count + at] == GUARD;
	return is_same;
}

static void segment_checked(const char *name, const char *path,
			    struct snapshot_segment segment, void *memory,
			    const unsigned char *expected)
{
	const uint32_t pieces[] = { LOADER_PIECE, UNEVEN_PIECE };
	const char *const paths[] = { folder };
	char own_path[sizeof(folder) + sizeof("/shard")];
	(void)snprintf(own_path, sizeof(own_path), "%s", path);
	struct stat status;
	if (!expect(stat(own_path, &status) == 0, name, "its file is there"))
		return;
	struct safetensors_file file = { .path = own_path,
					 .byte_count = FILE_BYTES,
					 .device = status.st_dev,
					 .inode = status.st_ino };
	const struct snapshot_pack pack = { .folder = { .files = &file,
							.file_count = 1 },
					    .memory = memory,
					    .byte_count = segment.byte_count,
					    .segments = &segment,
					    .segment_count = 1 };
	struct storage_reader *reader = NULL;
	unsigned char *const destination = malloc(LOADER_PIECE + GUARD_BYTES);
	storage_snapshot_use(&pack, folder);
	if (expect(destination != NULL &&
			   storage_snapshot.reader_open(paths, 1, &reader) ==
				   STATUS_OK,
		   name, "a reader opens")) {
		bool is_same = true;
		for (uint32_t index = 0; index < COUNT_OF(pieces); index++)
			for (uint64_t at = 0; at < pack.byte_count;
			     at += pieces[index]) {
				const uint64_t left = pack.byte_count - at;
				is_same = range_is(reader, expected,
						   destination, at,
						   left < pieces[index] ?
							   left :
							   pieces[index]) &&
					  is_same;
			}
		(void)expect(is_same, name, "the matrix by its pieces");
		for (uint32_t read = 0; read < SMALL_READS; read++)
			is_same = range_is(reader, expected, destination,
					   drawn() % (pack.byte_count -
						      SMALL_PIECE),
					   1u + drawn() % SMALL_PIECE) &&
				  is_same;
		(void)expect(is_same, name, "ranges inside its rows of cells");
	}
	if (reader != NULL)
		storage_snapshot.reader_close(reader);
	storage_snapshot_use(NULL, NULL);
	free(destination);
}

static void matrix_checked(const struct matrix_shape *shape, const char *path,
			   const unsigned char *file)
{
	const uint32_t tile_words = exl3_tile_words(EXL3_CODEBOOK_FITQ2,
						    shape->stored_width),
		       cells = shape->outputs / EXL3_TRANSFORM;
	const struct fitq2_file_matrix matrix = {
		.stored_width = shape->stored_width,
		.row_bytes = shape->stored_width == EXL3_FITQ2_PLAIN8 ?
				     shape->inputs :
				     shape->outputs / EXL3_TILE * tile_words *
					     (uint32_t)sizeof(uint32_t)
	};
	const uint64_t row_bytes =
		exl3_tiles_bytes(shape->inputs, EXL3_TRANSFORM, tile_words);
	const size_t bytes = (size_t)(row_bytes * cells);
	unsigned char *const expected = bytes != 0 ? malloc(bytes) : NULL;
	if (expect(expected != NULL, shape->name, "the host has room")) {
		for (uint32_t cell = 0; cell < cells; cell++)
			fitq2_cells_from_file(&matrix, file + BEFORE, cell,
					      shape->inputs / EXL3_TRANSFORM,
					      expected + cell * row_bytes);
		segment_checked(shape->name, path,
				(struct snapshot_segment){
					.byte_count = row_bytes * cells,
					.file_offset = BEFORE,
					.kind = SNAPSHOT_FITQ2_TILES,
					.input_size = shape->inputs,
					.stored_width = shape->stored_width,
					.row_bytes = matrix.row_bytes },
				NULL, expected);
	}
	free(expected);
}

/* A head's rows: a scale a row, and the inputs' signs behind them for a rotated one */
static void byte_rows_checked(const char *path, const unsigned char *file,
			      bool is_turned)
{
	const char *const name = is_turned ? "the head" : "the embedding";
	const size_t row_bytes = HEAD_INPUTS * sizeof(uint16_t);
	float *const memory =
		malloc((HEAD_ROWS + HEAD_INPUTS) * sizeof(*memory));
	unsigned char *const expected = malloc(HEAD_ROWS * row_bytes);
	if (expect(memory != NULL && expected != NULL, name,
		   "the host has room")) {
		for (uint32_t row = 0; row < HEAD_ROWS; row++)
			memory[row] = HEAD_SCALE * (float)(1u + row);
		for (uint32_t input = 0; input < HEAD_INPUTS; input++)
			memory[HEAD_ROWS + input] =
				(drawn() & 1u) != 0 ? -1.0f : 1.0f;
		for (uint32_t row = 0; row < HEAD_ROWS; row++) {
			void *const halves = expected + row * row_bytes;
			fitq2_row_from_bytes(
				file + BEFORE + (size_t)row * HEAD_INPUTS,
				HEAD_INPUTS, memory[row],
				is_turned ? memory + HEAD_ROWS : NULL, halves);
		}
		segment_checked(name, path,
				(struct snapshot_segment){
					.byte_count = HEAD_ROWS * row_bytes,
					.file_offset = BEFORE,
					.kind = SNAPSHOT_BYTE_ROWS,
					.input_size = HEAD_INPUTS,
					.is_turned = is_turned },
				memory, expected);
	}
	free(memory);
	free(expected);
}

int main(void)
{
	char path[sizeof(folder) + sizeof("/shard")];
	unsigned char *const file = malloc(FILE_BYTES);
	if (!expect(file != NULL && mkdtemp(folder) != NULL, "the test",
		    "memory and a folder")) {
		free(file);
		return EXIT_FAILURE;
	}
	(void)snprintf(path, sizeof(path), "%s/shard", folder);
	for (size_t at = 0; at + sizeof(uint32_t) <= FILE_BYTES;
	     at += sizeof(uint32_t)) {
		const uint32_t word = drawn();
		memcpy(file + at, &word, sizeof(word));
	}
	FILE *const written = fopen(path, "wb");
	if (expect(written != NULL &&
			   fwrite(file, FILE_BYTES, 1, written) == 1u &&
			   fclose(written) == 0,
		   "the test", "a file is written")) {
		for (uint32_t index = 0; index < COUNT_OF(shapes); index++)
			matrix_checked(&shapes[index], path, file);
		byte_rows_checked(path, file, false);
		byte_rows_checked(path, file, true);
	}
	(void)expect(unlink(path) == 0 && rmdir(folder) == 0, "the test",
		     "its folder removed");
	free(file);
	(void)printf("storage_fitq2_shapes_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
