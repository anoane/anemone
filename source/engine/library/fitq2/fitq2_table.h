/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_table.h: the launch that makes a table's rows in a code of FITQ 2.0 into bfloat16 values
 * (fitq2_table_records.h), for any model whose table is a packedrow record of 256 values a row.
 *
 * Contract: linear.h's for the kernel and the prepare function (once at load, arithmetic on a description, one error
 * line for a refusal, STATUS_INVALID_ARGUMENT, the launch untouched).
 */
#ifndef FITQ2_TABLE_H
#define FITQ2_TABLE_H

#include <stdint.h>

#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/library/fitq2/fitq2_table_records.h"
#include "engine/program/arena_range.h"

struct fitq2_table_description {
	struct linear_range rows; /* [row_count][columns] table rows */
	struct linear_range values; /* bfloat16 [row_count][columns][256] */
	uint32_t columns, row_count;
	uint32_t code; /* enum fitq2_code */
	float unit; /* the record's */
};

/* The bytes of a table row; 0 for a number that is no code's */
uint32_t fitq2_table_row_bytes(uint32_t code);
MUST_CHECK result_status
fitq2_table_kernel_prepare(const struct backend_operations *backend,
			   struct device_card *card, uint32_t *kernel_out);
MUST_CHECK result_status
fitq2_table_prepare(const struct fitq2_table_description *description,
		    uint64_t arena_byte_count, uint32_t kernel,
		    struct kernel_launch *launch_out);

#endif
