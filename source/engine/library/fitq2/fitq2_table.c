/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* fitq2_table.c: a coded table's rows into values (fitq2_table.h). */
#include "fitq2_table.h"

#include <math.h>
#include <stddef.h>

#include "common/hooks.h"
#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/library/prepare_checks.h"

#define MODULE "kernel_fitq2_table"
#define KERNEL "fitq2_table_values"

static const char what[] = "the rows of a FITQ 2.0 table";

uint32_t fitq2_table_row_bytes(uint32_t code)
{
	return code < FITQ2_CODES ? fitq2_code_shape(code)->tile_words *
						    (uint32_t)sizeof(uint32_t) +
					    FITQ2_TABLE_SCALE_BYTES :
				    0u;
}

result_status
fitq2_table_kernel_prepare(const struct backend_operations *backend,
			   struct device_card *card, uint32_t *kernel_out)
{
	if (backend == NULL || backend->kernel_prepare == NULL ||
	    card == NULL || kernel_out == NULL) {
		LOG_ERROR("%s: a missing argument", what);
		return STATUS_INVALID_ARGUMENT;
	}
	uint32_t kernel = BACKEND_NO_KERNEL;
	const result_status status = backend->kernel_prepare(
		card, MODULE, KERNEL, FITQ2_TABLE_RECORD_BYTES, &kernel);
	if (status != STATUS_OK) {
		LOG_ERROR("%s: " KERNEL " is not prepared: %s", what,
			  status_text(status));
		return status;
	}
	*kernel_out = kernel;
	return STATUS_OK;
}

result_status
fitq2_table_prepare(const struct fitq2_table_description *description,
		    uint64_t arena_byte_count, uint32_t kernel,
		    struct kernel_launch *launch_out)
{
	if (!prepare_arguments_are_given(what, description, description,
					 launch_out) ||
	    !prepare_kernel_is_prepared(what, kernel, KERNEL))
		return STATUS_INVALID_ARGUMENT;
	const uint32_t row_bytes = fitq2_table_row_bytes(description->code);
	if (row_bytes == 0 || description->columns == 0 ||
	    description->row_count == 0 || !(description->unit > 0.0f) ||
	    isinf(description->unit)) {
		LOG_ERROR("%s: %u x %u rows of code %u, unit %g", what,
			  description->row_count, description->columns,
			  description->code, (double)description->unit);
		return STATUS_INVALID_ARGUMENT;
	}
	const uint64_t table_rows =
		(uint64_t)description->row_count * description->columns;
	const struct checked_range ranges[] = {
		{ "the rows", &description->rows, table_rows * row_bytes,
		  false },
		{ "the values", &description->values,
		  table_rows * FITQ2_TABLE_VALUES * sizeof(uint16_t), false },
	};
	if (!prepare_ranges_are_valid(what, ranges,
				      sizeof(ranges) / sizeof(ranges[0]),
				      arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	const struct fitq2_table_record record = {
		.rows_offset = description->rows.byte_offset,
		.values_offset = description->values.byte_offset,
		.unit = description->unit,
		.code = description->code
	};
	prepare_launch_fill(launch_out, kernel, description->columns,
			    description->row_count, FITQ2_TABLE_THREADS, 0,
			    &record, FITQ2_TABLE_RECORD_BYTES);
	return STATUS_OK;
}
