/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_dense_reference.h: the host's dense FITQ 2.0 product, bit for bit what every launch of fitq2_dense.h must
 * write: a matrix of fitq2_moe_reference.h, its weights by the format's scalar decoder, the sums in 64-bit integers one
 * weight at a time, the rest by fitq2_math.h. Test support: no part of the engine.
 *
 * Contract: test_fitq2_dense_run computes a call: every part of the workspace the operand launch writes
 * (fitq2_dense_records.h) and the outputs as FP32, before a rounding to bfloat16. Memory is the caller's to free with
 * test_fitq2_dense_free; a false answer means there was none. test_fitq2_dense_rows draws the rows of bfloat16 values a
 * call of either test takes: plain ones, some blocks of zeros, zeros alone, every other block far under the floor,
 * blocks from 2^0 down to 2^-30 (the last count 0), and blocks of the largest codes with every eighth 2^-7 of the
 * others, whose sums are the longest and the only ones that need more than 32 bits.
 */
#ifndef TEST_FITQ2_DENSE_REFERENCE_H
#define TEST_FITQ2_DENSE_REFERENCE_H

#include <stdbool.h>
#include <stdint.h>

#include "engine/library/fitq2/fitq2_moe_reference.h"

/* The kinds of row, in turn */
#define TEST_FITQ2_DENSE_ROW_KINDS 6u
struct test_fitq2_dense_call {
	const struct test_fitq2_matrix *matrix;
	const uint16_t *values; /* bfloat16 [rows][segments x inputs] */
	uint32_t rows, segment_count;
	float step_floor; /* 0: a unit a row */
	bool is_rotated; /* the outputs */
};
/* The operands of segment x rows + row, then the outputs [rows][outputs] */
struct test_fitq2_dense_result {
	int8_t *codes;
	int32_t *quanta;
	int64_t *corrections;
	float *units;
	uint32_t *is_short;
	float *outputs;
};
void test_fitq2_dense_rows(uint16_t *rows, uint32_t row_count, uint32_t width,
			   uint64_t stream);
bool test_fitq2_dense_run(const struct test_fitq2_dense_call *call,
			  struct test_fitq2_dense_result *result);
void test_fitq2_dense_free(struct test_fitq2_dense_result *result);

#endif
