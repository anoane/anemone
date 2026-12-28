/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_engram_rows_records.h: the records of the two kernels of an n-gram layer (ds41f_engram_rows.cu) and the
 * arrays they name. C11 and CUDA, including of the engine ds41f_geometry.h alone.
 *
 * Contract: linear_records.h's rules for a kernel, its record and its ranges, and, for the rows of grid[1]:
 *   - rows        uint8 [row][grid[0]][DS41F_ENGRAM_ROWS_ROW_BYTES]: the table rows of the row's token as
 *                 engram_gather_entry gives them (engram.h), 256 E4M3 bytes and an E8M0 code for each 32 of them;
 *     values      bfloat16 [row][grid[0] 256]: value v of table row j at 256 j + v;
 *     projection  bfloat16 [row][DS41F_ENGRAM_ROWS_PROJECTION]: engram.wkv's output, the key of stream k at k
 *                 hidden, then the value (model.py:353-354); q_weight, k_weight bfloat16 [stream][hidden] each;
 *     streams     ds41f_geometry.h's, read and written in place.
 *   - engram_values_entry, a block of 256 threads for a table row (model.py:317-320): an E4M3 byte's number times
 *     2^(c - 127) in float32 (2^-127 for c = 0; a byte or a code that is no number gives a not-a-number), rounded
 *     once to bfloat16 as linear_records.h rounds.
 *   - engram_gate_entry, a block of DS41F_ENGRAM_ROWS_GATE_THREADS threads for stream k of a row (model.py:
 *     355-365), in float32: of each value h of the stream, its key and w = q_weight k_weight, the sums A of h h, B
 *     of key key and D of (h w) key, each from +0: thread t adds values t + i DS41F_ENGRAM_ROWS_GATE_THREADS in
 *     ascending i; each lane of a warp adds to its sum that of the lane at xor distance 16, then 8, 4, 2 and 1 (every
 *     lane ends with the same sum); then the warps' sums in ascending order. f = float32(1 / hidden) and eps
 *     (ds41f_geometry.h) are the reference's mean and epsilon: rstd = rsqrtf(A f + eps) rsqrtf(B f + eps),
 *     dot = (D rstd) float32(hidden^-0.5), s = copysign(sqrt(max(|dot|, 1e-6)), dot), a not-a-number kept, gate =
 *     1 / (1 + expf(-s)) (rsqrtf and expf: the card's, as the reference's library); h becomes bfloat16(h + gate
 *     value). No row's bits depend on another row.
 *   - The gate in two launches, for four ranks that hold the streams alike and a stream's key each
 *     (--tp_engram_split): own key bfloat16 [row][hidden], the key of stream k; addend bfloat16 [row][hidden], the
 *     value; gates float32 [stream][gate_rows], one form for every row count, so that a rank's quarter is one range.
 *     engram_own_gate_entry, a block for a row: engram_gate_entry's gate of stream k into gates[k][row], or
 *     DS41F_ENGRAM_NO_GATE where the row takes no value (an image row: ds41f_image_routing_records.h).
 *     engram_add_entry, a block for a stream of a row, once every rank's quarter lies in gates: h becomes bfloat16(h
 *     + gate value), as above; a row of DS41F_ENGRAM_NO_GATE keeps its bytes.
 */
#ifndef DS41F_ENGRAM_ROWS_RECORDS_H
#define DS41F_ENGRAM_ROWS_RECORDS_H

#include <stdint.h>

#include "models/deepseek_v41_flash/ds41f_geometry.h"

/* A layer's table in a pack, behind the layer's prefix: its rows in blocks (engram.h) */
#define DS41F_ENGRAM_ROWS_NAME "engram.embed.rows"
#define DS41F_MODULE_ENGRAM_ROWS "ds41f_engram_rows"
#define DS41F_KERNEL_ENGRAM_VALUES "engram_values_entry"
#define DS41F_KERNEL_ENGRAM_GATE "engram_gate_entry"
#define DS41F_ENGRAM_ROWS_VALUES \
	256u /* of a table row: engram.h's ENGRAM_VALUE_BYTES_VALUE */
#define DS41F_ENGRAM_ROWS_VALUES_PER_SCALE 32u /* model.py:307 */
#define DS41F_ENGRAM_ROWS_ROW_BYTES 264u /* engram.h's ENGRAM_ROW_BYTES */
#define DS41F_ENGRAM_ROWS_PROJECTION \
	25600u /* a key for each stream and the value: (4 + 1) hidden */
#define DS41F_ENGRAM_ROWS_GATE_THREADS 512u
#define DS41F_KERNEL_ENGRAM_OWN_GATE "engram_own_gate_entry"
#define DS41F_KERNEL_ENGRAM_ADD "engram_add_entry"
#define DS41F_ENGRAM_NO_GATE (-1.0f) /* no gate: they lie from 0 to 1 */
#define DS41F_ENGRAM_VALUES_ARGUMENT_BYTES 16u
#define DS41F_ENGRAM_GATE_ARGUMENT_BYTES 32u
#define DS41F_ENGRAM_OWN_GATE_ARGUMENT_BYTES 48u
#define DS41F_ENGRAM_ADD_ARGUMENT_BYTES 32u

struct ds41f_engram_values_arguments {
	uint64_t rows_offset;
	uint64_t values_offset;
};

/* grid[0] is DS41F_STREAMS. */
struct ds41f_engram_gate_arguments {
	uint64_t projection_offset;
	uint64_t query_weight_offset;
	uint64_t key_weight_offset;
	uint64_t streams_offset;
};

/* grid[0] is 1. */
struct ds41f_engram_own_gate_arguments {
	uint64_t key_offset;
	uint64_t query_weight_offset;
	uint64_t key_weight_offset;
	uint64_t streams_offset;
	uint64_t gates_offset;
	uint32_t stream;
	uint32_t gate_rows;
};

/* grid[0] is DS41F_STREAMS. */
struct ds41f_engram_add_arguments {
	uint64_t gates_offset;
	uint64_t addend_offset;
	uint64_t streams_offset;
	uint32_t gate_rows;
	uint32_t reserved_zero;
};

RECORD_HOLDS(sizeof(struct ds41f_engram_values_arguments) ==
		     DS41F_ENGRAM_VALUES_ARGUMENT_BYTES &&
	     sizeof(struct ds41f_engram_gate_arguments) ==
		     DS41F_ENGRAM_GATE_ARGUMENT_BYTES &&
	     sizeof(struct ds41f_engram_own_gate_arguments) ==
		     DS41F_ENGRAM_OWN_GATE_ARGUMENT_BYTES &&
	     sizeof(struct ds41f_engram_add_arguments) ==
		     DS41F_ENGRAM_ADD_ARGUMENT_BYTES);
RECORD_HOLDS(DS41F_ENGRAM_ROWS_ROW_BYTES ==
		     DS41F_ENGRAM_ROWS_VALUES +
			     DS41F_ENGRAM_ROWS_VALUES /
				     DS41F_ENGRAM_ROWS_VALUES_PER_SCALE &&
	     DS41F_HIDDEN % DS41F_ENGRAM_ROWS_GATE_THREADS == 0 &&
	     DS41F_ENGRAM_ROWS_PROJECTION ==
		     (DS41F_STREAMS + 1u) * DS41F_HIDDEN);

#endif
