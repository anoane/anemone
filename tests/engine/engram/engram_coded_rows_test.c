/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * engram_coded_rows_test: n-gram tables whose rows are in a code of FITQ 2.0 (engram.h), over the small pack of
 * support/engram_pack.h.
 *
 * Held for every code and for the original rows: the description's row bytes, rows a block and units; every row of
 * both tables as gathered, against the byte pattern of its place, which the test reckons itself. Refused: tables of
 * two codes, one table alone in a code, a number that is no code's, plain8's, a unit that is zero, negative, infinite
 * or no number; and such tables for the disk store, which holds the original rows.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/status.h"
#include "engine/engram/engram.h"
#include "engine/engram/engram_disk.h"
#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/formats/weights/exl3_storage.h"
#include "support/engram_pack.h"
#include "support/memory_storage.h"

#define HEADS 5u /* rows a token: several blocks a table */
#define GUARD 0xA5u
#define SCALE_BYTES 2u
#define PAIR 2u /* rows of a gather */
#define QUARTER 0.25f
#define COUNT_OF(table) (sizeof(table) / sizeof((table)[0]))

static const uint64_t row_counts[TEST_ENGRAM_PACK_TABLES] = { 65, 85 };
static int failures;

static void expect(bool condition, const char *what, uint32_t code)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s (code %u)\n", what, code);
		failures++;
	}
}

static uint32_t bits_of(float value)
{
	uint32_t bits = 0;
	memcpy(&bits, &value, sizeof(bits));
	return bits;
}

/* Every row of every table, one by one and all of a table together, backwards. */
static void test_rows(const struct engram_record *engram, uint32_t code,
		      uint32_t row_bytes)
{
	const uint32_t per_block = PACK_BLOCK_BYTES / row_bytes;
	for (uint32_t table = 0; table < TEST_ENGRAM_PACK_TABLES; table++) {
		bool holds = true, keeps = true;
		for (uint64_t row = 0; row < row_counts[table]; row++) {
			unsigned char rows[PAIR * ENGRAM_ROW_BYTES + 1u];
			const uint64_t ids[PAIR] = {
				row_counts[table] - 1u - row, row
			};
			memset(rows, GUARD, sizeof(rows));
			engram_prefetch_entry(engram, table, ids, PAIR);
			holds = holds &&
				engram_gather_entry(engram, table, ids, PAIR,
						    rows) == STATUS_OK;
			for (uint32_t byte = 0; byte < PAIR * row_bytes;
			     byte++) {
				const uint64_t id = ids[byte / row_bytes],
					       place = id / per_block *
							       PACK_BLOCK_BYTES +
						       id % per_block *
							       row_bytes +
						       byte % row_bytes;
				holds = holds &&
					rows[byte] ==
						(unsigned char)(place * TEST_ENGRAM_PACK_PATTERN_MULTIPLIER +
								table);
			}
			keeps = keeps &&
				rows[(size_t)PAIR * row_bytes] == GUARD;
		}
		expect(holds, "a row is the bytes of its place", code);
		expect(keeps, "a gather writes its rows and no byte more",
		       code);
		const uint64_t behind = row_counts[table];
		unsigned char row[ENGRAM_ROW_BYTES];
		expect(engram_gather_entry(engram, table, &behind, 1, row) ==
			       STATUS_INVALID_ARGUMENT,
		       "a row behind the last is refused", code);
	}
}

static void test_code(uint32_t code)
{
	const struct test_engram_rows rows[TEST_ENGRAM_PACK_TABLES] = {
		{ code, code != 0 ? bits_of(QUARTER) : 0u },
		{ code, code != 0 ? bits_of(1.0f) : 0u }
	};
	const uint32_t row_bytes =
		code == 0 ?
			ENGRAM_ROW_BYTES :
			fitq2_code_shape(code - EXL3_FITQ2_FQ0P5)->tile_words *
					(uint32_t)sizeof(uint32_t) +
				SCALE_BYTES;
	unsigned char *pack = NULL;
	struct engram_record *engram = NULL;
	const result_status status =
		test_engram_pack_open_coded(HEADS, rows, &pack, &engram);
	const struct engram_description *const tables =
		engram_description_of(engram);
	expect(status == STATUS_OK && tables != NULL, "tables of one code open",
	       code);
	if (status != STATUS_OK || tables == NULL)
		return;
	expect(tables->row_code == code && tables->row_bytes == row_bytes &&
		       tables->rows_per_block == PACK_BLOCK_BYTES / row_bytes &&
		       engram_row_bytes_of(code) == row_bytes &&
		       row_bytes <= ENGRAM_ROW_BYTES,
	       "the description says what a row is", code);
	expect(tables->row_unit_bits[0] == rows[0].row_unit_bits &&
		       tables->row_unit_bits[1] == rows[1].row_unit_bits,
	       "each table has its own unit", code);
	test_rows(engram, code, row_bytes);
	engram_close(engram);
	free(pack);
}

static void test_refusals(void)
{
	const uint32_t fq6 = EXL3_FITQ2_FQ6, unit = bits_of(1.0f);
	const struct {
		const char *what;
		struct test_engram_rows rows[TEST_ENGRAM_PACK_TABLES];
	} refusals[] = {
		{ "tables of two codes",
		  { { fq6, unit }, { EXL3_FITQ2_FQ5, unit } } },
		{ "the first table alone", { { fq6, unit }, { 0, 0 } } },
		{ "the second table alone", { { 0, 0 }, { fq6, unit } } },
		{ "plain8", { { fq6 + 1u, unit }, { fq6 + 1u, unit } } },
		{ "no code's number",
		  { { UINT32_MAX, unit }, { UINT32_MAX, unit } } },
		{ "a unit of zero", { { fq6, 0 }, { fq6, unit } } },
		{ "a negative unit",
		  { { fq6, unit }, { fq6, bits_of(-1.0f) } } },
		{ "an infinite unit",
		  { { fq6, bits_of(INFINITY) }, { fq6, unit } } },
		{ "a unit that is no number",
		  { { fq6, unit }, { fq6, bits_of(NAN) } } },
	};
	for (size_t index = 0; index < COUNT_OF(refusals); index++) {
		unsigned char *pack = NULL;
		struct engram_record *engram = NULL;
		expect(test_engram_pack_open_coded(HEADS, refusals[index].rows,
						   &pack, &engram) ==
				       STATUS_CORRUPT_PACK &&
			       engram == NULL && pack == NULL,
		       refusals[index].what, refusals[index].rows[0].row_code);
	}
	expect(engram_row_bytes_of(fq6 + 1u) == 0 &&
		       engram_row_bytes_of(UINT32_MAX) == 0,
	       "a number that is no code's has no row", fq6 + 1u);
}

/* The disk store's blocks are the original's: a description in a code is refused before anything is read. */
static void test_disk_refusal(void)
{
	const uint32_t code = EXL3_FITQ2_FQ6;
	const struct test_engram_rows rows[TEST_ENGRAM_PACK_TABLES] = {
		{ code, bits_of(1.0f) }, { code, bits_of(1.0f) }
	};
	const char *const copy_path = "copy";
	unsigned char *bytes = NULL;
	struct engram_record *engram = NULL;
	struct storage_reader *reader = NULL;
	struct pack_record *pack = NULL;
	struct engram_disk *disk = NULL;
	expect(test_engram_pack_open_coded(HEADS, rows, &bytes, &engram) ==
			       STATUS_OK &&
		       test_memory_storage.reader_open(&copy_path, 1,
						       &reader) == STATUS_OK &&
		       pack_open_entry(&test_memory_storage, reader, &pack) ==
			       STATUS_OK,
	       "the pack of the disk case opens", code);
	expect(engram_disk_open(engram_description_of(engram), pack,
				&test_memory_storage, reader, 0, 0, 0, 0,
				&disk) == STATUS_UNSUPPORTED &&
		       disk == NULL,
	       "the disk store refuses rows in a code", code);
	pack_close(pack);
	test_memory_storage.reader_close(reader);
	engram_close(engram);
	test_memory_storage_reset();
	free(bytes);
}

int main(void)
{
	for (uint32_t code = 0; code <= EXL3_FITQ2_FQ6; code++)
		test_code(code);
	test_refusals();
	test_disk_refusal();
	if (failures != 0)
		return EXIT_FAILURE;
	(void)printf("engram_coded_rows_test passed\n");
	return EXIT_SUCCESS;
}
