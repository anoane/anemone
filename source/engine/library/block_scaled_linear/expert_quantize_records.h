/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * expert_quantize_records.h: the launch record of the expert producer's gate and up quantiser, and its capacities:
 * tiles, the routes a row may take and the pairs of a step.
 */
#ifndef EXPERT_QUANTIZE_RECORDS_H
#define EXPERT_QUANTIZE_RECORDS_H

#include <stdint.h>

#include "engine/program/step_records.h"
#include "common/record_layout.h"

#define EXPERT_MOST_ROUTES_PER_ROW \
	6u /* experts a row of the expert producer may route to */

#define EXPERT_PRODUCER_TILES \
	2u /* tiles of 16 outputs: one block of 32 values of the quantization */
/* a step's pairs */
#define EXPERT_PRODUCER_MOST_PAIRS \
	((uint32_t)(LINEAR_MAXIMUM_ROWS * EXPERT_MOST_ROUTES_PER_ROW))
#define EXPERT_GATE_UP_QUANTIZE_ARGUMENT_BYTES 96u

/* The separate expert_gate_up_wire_1 entry uses this 96-byte layout with reserved_zero naming
 * a prepared wire byte pitch. That entry keeps the original code lane order and writes [pair][pitch]:
 * output_size code bytes, output_size/32 exponent bytes, then caller-initialized zero padding. Its
 * hidden_exponents_offset is unused. The original entries still require reserved_zero=0.
 * Host preparation must prove the complete wire extent, full input/output extents and zeroed arrivals. */
struct expert_gate_up_quantize_arguments {
	uint64_t jobs_offset;
	uint64_t codes_offset; /* the rows' quantized input: as expert_gate_up_arguments */
	uint64_t exponents_offset;
	uint64_t operands_offset;
	uint64_t hidden_offset; /* written, and read by the second block of a pair */
	uint64_t hidden_codes_offset; /* written */
	uint64_t hidden_exponents_offset; /* written */
	uint64_t hidden_operands_offset; /* written */
	uint64_t arrivals_offset; /* read and written */
	uint32_t output_size;
	uint32_t input_size;
	uint32_t pair_count;
	uint32_t pairs_per_row;
	float activation_limit;
	uint32_t reserved_zero;
};

RECORD_HAS(expert_gate_up_quantize_arguments,
	   EXPERT_GATE_UP_QUANTIZE_ARGUMENT_BYTES);

#endif
