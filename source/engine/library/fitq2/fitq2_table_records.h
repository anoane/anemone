/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_table_records.h: the rows of a table in a code of FITQ 2.0, a packedrow record's, into values on a card. C11
 * and CUDA.
 *
 * Contract:
 *   - A table row is one tile's ring and fine bits in the words' order of the file (fitq2_codes.h, not a card's order),
 *     FITQ2_TABLE_ROW_BYTES of its code's words, its scale FP16 behind them. Rows follow each other with no gap: a row
 *     may begin at any even byte.
 *   - fitq2_table_values, grid [columns, rows], a block of FITQ2_TABLE_THREADS threads a table row: value v of row
 *     (r, c) at (r x columns + c) x 256 + v, bfloat16: ((q - centre) unit) scale, each product rounded to float32
 *     (fitq2_rotated_weight), then once to bfloat16. No row's bits depend on another row.
 */
#ifndef FITQ2_TABLE_RECORDS_H
#define FITQ2_TABLE_RECORDS_H

#include <stdint.h>

#include "common/record_layout.h"

#define FITQ2_TABLE_VALUES 256u /* of a row: a tile's */
#define FITQ2_TABLE_QUAD 4u /* values a thread */
#define FITQ2_TABLE_THREADS 64u
#define FITQ2_TABLE_SCALE_BYTES 2u
#define FITQ2_TABLE_RECORD_BYTES 24u

struct fitq2_table_record {
	uint64_t rows_offset; /* read */
	uint64_t values_offset; /* written */
	float unit;
	uint32_t code; /* enum fitq2_code */
};

RECORD_HOLDS(sizeof(struct fitq2_table_record) == FITQ2_TABLE_RECORD_BYTES &&
	     FITQ2_TABLE_QUAD * FITQ2_TABLE_THREADS == FITQ2_TABLE_VALUES);

#endif
