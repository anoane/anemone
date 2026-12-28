/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_engram_rows.h: the launches of an n-gram layer's own (model.py:312-325, 350-365): the table rows of each
 * row's token to the values engram.wkv reads, and, once the linear has made their projection (linear_quantize_prepare
 * and linear_trunk_quantized_prepare: values to projection), the gate that adds it into the streams.
 *
 * Contract: linear.h's for the kernels and the prepare functions (once at load, arithmetic on a description, one
 * error line for a refusal, the launches untouched). Refused with STATUS_INVALID_ARGUMENT: a NULL argument; a
 * kernel not prepared; rows_per_token of 0 or above ENGRAM_MAXIMUM_ROWS_PER_TOKEN (engram.h); a row_count of 0
 * or above STEP_WIDE_MOST_ROWS; a range that breaks a rule of prepare_checks.h. Both launches take their rows
 * on grid[1] and a row's bits are its own (ds41f_engram_rows_records.h): a launch of a chunk's rows, a wide step's,
 * writes the bytes the launches of its slabs of 8 rows write.
 */
#ifndef DS41F_ENGRAM_ROWS_H
#define DS41F_ENGRAM_ROWS_H

#include <stdint.h>

#include "engine/backend/backend_seam.h"
#include "ds41f_engram_rows_records.h"
#include "engine/library/block_scaled_linear/linear.h"
#include "engine/program/arena_range.h"
#include "common/status.h"

struct ds41f_engram_rows_kernels {
	uint32_t values; /* the original rows', or fitq2_table.h's */
	uint32_t gate;
	uint32_t own_gate, add; /* ds41f_engram_split_prepare's */
};
/* Prepares values and gate on one card, as linear_kernels_prepare does. row_code: what the rows are (engram.h) */
MUST_CHECK result_status ds41f_engram_rows_kernels_prepare(
	const struct backend_operations *backend, struct device_card *card,
	uint32_t row_code, struct ds41f_engram_rows_kernels *kernels_out);
/* own_gate and add likewise (a plan with engram_split). */
MUST_CHECK result_status ds41f_engram_split_kernels_prepare(
	const struct backend_operations *backend, struct device_card *card,
	struct ds41f_engram_rows_kernels *kernels);

enum ds41f_engram_rows_launch {
	DS41F_ENGRAM_ROWS_VALUES_LAUNCH =
		0, /* engram_values_entry, or fitq2_table_values: rows to values, before the linear */
	DS41F_ENGRAM_ROWS_GATE_LAUNCH =
		1, /* engram_gate_entry: projection into streams, after it */
	DS41F_ENGRAM_ROWS_LAUNCH_COUNT = 2
};
struct ds41f_engram_rows_description {
	struct linear_range rows; /* read: rows [row_count][rows_per_token] */
	struct linear_range
		values; /* written: values [row_count][rows_per_token * 256] */
	struct linear_range projection; /* read: projection [row_count] */
	struct linear_range query_weight; /* read: engram.q_weight */
	struct linear_range key_weight; /* read: engram.k_weight */
	struct linear_range streams; /* read and written: streams [row_count] */
	uint32_t rows_per_token; /* of one table: engram_description's */
	uint32_t row_count;
	uint32_t row_code; /* what the rows are: engram_description's, */
	uint32_t row_unit_bits; /* and the table's with a code */
};
/* launches_out: DS41F_ENGRAM_ROWS_LAUNCH_COUNT launches. */
MUST_CHECK result_status ds41f_engram_rows_prepare(
	const struct ds41f_engram_rows_description *description,
	uint64_t arena_byte_count,
	const struct ds41f_engram_rows_kernels *kernels,
	struct kernel_launch *launches_out);

/* The same for one rank of four: its projection is the key of its stream alone, its gates go into a quarter of gates,
 * and once the other ranks' quarters lie there too, the add takes all four. Both launches' rows as above; gate_rows, a
 * multiple of 4 and at least row_count: the rows of a stream in gates. */
enum ds41f_engram_split_launch {
	DS41F_ENGRAM_SPLIT_VALUES_LAUNCH, /* engram_values_entry */
	DS41F_ENGRAM_SPLIT_OWN_LAUNCH, /* engram_own_gate_entry, after the two products */
	DS41F_ENGRAM_SPLIT_ADD_LAUNCH, /* engram_add_entry, after the exchange */
	DS41F_ENGRAM_SPLIT_LAUNCH_COUNT
};
struct ds41f_engram_split_description {
	struct ds41f_engram_rows_description rows;
	struct linear_range addend; /* read: the value [row_count][hidden] */
	struct linear_range
		gates; /* written, then read: float32 [streams][gate_rows] */
	uint32_t stream; /* the rank's */
	uint32_t gate_rows;
};
/* launches_out: DS41F_ENGRAM_SPLIT_LAUNCH_COUNT launches. */
MUST_CHECK result_status ds41f_engram_split_prepare(
	const struct ds41f_engram_split_description *description,
	uint64_t arena_byte_count,
	const struct ds41f_engram_rows_kernels *kernels,
	struct kernel_launch *launches_out);

#endif
