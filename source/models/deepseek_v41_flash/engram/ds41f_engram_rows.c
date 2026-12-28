/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_engram_rows.c: the launches of an n-gram layer's own. Contract: ds41f_engram_rows.h; the kernels:
 * ds41f_engram_rows_records.h.
 */
#include "ds41f_engram_rows.h"

#include <inttypes.h>
#include <string.h>

#include "engine/engram/engram.h"
#include "common/hooks.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/fitq2/fitq2_table.h"
#include "engine/library/prepare_checks.h"

#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))
#define GATE_ROWS_MULTIPLE 4u /* a ring's packs of 16 bytes */
#define WEIGHT_BYTES               \
	((uint64_t)DS41F_STREAMS * \
	 DS41F_HIDDEN_ROW_BYTES) /* q_weight; k_weight */

_Static_assert(DS41F_ENGRAM_ROWS_ROW_BYTES == ENGRAM_ROW_BYTES &&
		       DS41F_ENGRAM_ROWS_VALUES == ENGRAM_VALUE_BYTES_VALUE,
	       "the kernel reads the rows anemone_engram_gather gives");

struct wanted_kernel {
	const char *name;
	uint32_t argument_bytes;
	uint32_t *handle;
};
MUST_CHECK static result_status
kernels_prepare(const struct backend_operations *backend,
		struct device_card *card, const struct wanted_kernel *wanted,
		uint32_t count)
{
	for (uint32_t index = 0; index < count; index++) {
		const result_status status = backend->kernel_prepare(
			card, DS41F_MODULE_ENGRAM_ROWS, wanted[index].name,
			wanted[index].argument_bytes, wanted[index].handle);
		if (status != STATUS_OK) {
			LOG_ERROR(
				"the kernels of the n-gram rows: %s is not prepared: %s",
				wanted[index].name, status_text(status));
			return status;
		}
	}
	return STATUS_OK;
}

static bool kernel_arguments_are_given(const struct backend_operations *backend,
				       const struct device_card *card,
				       const void *kernels)
{
	const bool given = backend != NULL && backend->kernel_prepare != NULL &&
			   card != NULL && kernels != NULL;
	if (!given)
		LOG_ERROR("the kernels of the n-gram rows: a missing argument");
	return given;
}

result_status
ds41f_engram_rows_kernels_prepare(const struct backend_operations *backend,
				  struct device_card *card, uint32_t row_code,
				  struct ds41f_engram_rows_kernels *kernels_out)
{
	/* a backend that answers OK and gives no handle leaves these, which the prepares below refuse */
	struct ds41f_engram_rows_kernels kernels = { BACKEND_NO_KERNEL,
						     BACKEND_NO_KERNEL,
						     BACKEND_NO_KERNEL,
						     BACKEND_NO_KERNEL };
	const struct wanted_kernel gate = { DS41F_KERNEL_ENGRAM_GATE,
					    DS41F_ENGRAM_GATE_ARGUMENT_BYTES,
					    &kernels.gate },
				   values = { DS41F_KERNEL_ENGRAM_VALUES,
					      DS41F_ENGRAM_VALUES_ARGUMENT_BYTES,
					      &kernels.values };
	if (!kernel_arguments_are_given(backend, card, kernels_out))
		return STATUS_INVALID_ARGUMENT;
	result_status status =
		row_code != 0 ? fitq2_table_kernel_prepare(backend, card,
							   &kernels.values) :
				kernels_prepare(backend, card, &values, 1u);
	if (status == STATUS_OK)
		status = kernels_prepare(backend, card, &gate, 1u);
	if (status == STATUS_OK)
		*kernels_out = kernels;
	return status;
}

result_status
ds41f_engram_split_kernels_prepare(const struct backend_operations *backend,
				   struct device_card *card,
				   struct ds41f_engram_rows_kernels *kernels)
{
	uint32_t own_gate = BACKEND_NO_KERNEL, add = BACKEND_NO_KERNEL;
	const struct wanted_kernel wanted[] = {
		{ DS41F_KERNEL_ENGRAM_OWN_GATE,
		  DS41F_ENGRAM_OWN_GATE_ARGUMENT_BYTES, &own_gate },
		{ DS41F_KERNEL_ENGRAM_ADD, DS41F_ENGRAM_ADD_ARGUMENT_BYTES,
		  &add }
	};
	if (!kernel_arguments_are_given(backend, card, kernels))
		return STATUS_INVALID_ARGUMENT;
	const result_status status =
		kernels_prepare(backend, card, wanted, COUNT_OF(wanted));
	if (status == STATUS_OK) {
		kernels->own_gate = own_gate;
		kernels->add = add;
	}
	return status;
}

static bool row_counts_are_valid(const char *what, uint32_t row_count,
				 uint32_t rows_per_token)
{
	if (rows_per_token != 0 &&
	    rows_per_token <= ENGRAM_MAXIMUM_ROWS_PER_TOKEN && row_count != 0 &&
	    row_count <= STEP_WIDE_MOST_ROWS)
		return true;
	LOG_ERROR("%s: %" PRIu32 " rows of %" PRIu32
		  " table rows: a launch takes 1 to %u of 1 to %d",
		  what, row_count, rows_per_token, STEP_WIDE_MOST_ROWS,
		  ENGRAM_MAXIMUM_ROWS_PER_TOKEN);
	return false;
}

/* The bytes of all table rows of a launch, 0 with a line in the log where the code is none */
static uint64_t table_bytes_of(const char *what,
			       const struct ds41f_engram_rows_description *rows)
{
	const uint32_t row_bytes = engram_row_bytes_of(rows->row_code);
	if (row_bytes == 0)
		LOG_ERROR("%s: rows of code %" PRIu32 ", which is none", what,
			  rows->row_code);
	return (uint64_t)rows->row_count * rows->rows_per_token * row_bytes;
}

/* The rows' values by the kernel of their code, which ds41f_engram_rows_kernels_prepare took */
MUST_CHECK static result_status
values_launch_prepare(const struct ds41f_engram_rows_description *rows,
		      uint64_t arena_byte_count, uint32_t kernel,
		      struct kernel_launch *launch)
{
	const struct ds41f_engram_values_arguments record = {
		rows->rows.byte_offset, rows->values.byte_offset
	};
	if (rows->row_code == 0) {
		prepare_launch_fill(launch, kernel, rows->rows_per_token,
				    rows->row_count, DS41F_ENGRAM_ROWS_VALUES,
				    0, &record,
				    DS41F_ENGRAM_VALUES_ARGUMENT_BYTES);
		return STATUS_OK;
	}
	struct fitq2_table_description table = {
		.rows = { rows->rows.byte_offset,
			  (uint64_t)rows->row_count * rows->rows_per_token *
				  engram_row_bytes_of(rows->row_code) },
		.values = rows->values,
		.columns = rows->rows_per_token,
		.row_count = rows->row_count,
		.code = rows->row_code - EXL3_FITQ2_FQ0P5
	};
	memcpy(&table.unit, &rows->row_unit_bits, sizeof(table.unit));
	return fitq2_table_prepare(&table, arena_byte_count, kernel, launch);
}

result_status
ds41f_engram_rows_prepare(const struct ds41f_engram_rows_description *description,
		    uint64_t arena_byte_count,
		    const struct ds41f_engram_rows_kernels *kernels,
		    struct kernel_launch *launches_out)
{
    static const char what[] = "the n-gram rows";
    if (!prepare_arguments_are_given(what, description, kernels,
				     launches_out) ||
	!prepare_kernel_is_prepared(what, kernels->values,
				    DS41F_KERNEL_ENGRAM_VALUES) ||
	!prepare_kernel_is_prepared(what, kernels->gate, DS41F_KERNEL_ENGRAM_GATE)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    const uint32_t rows_per_token = description->rows_per_token;
    const uint32_t row_count = description->row_count;
    if (!row_counts_are_valid(what, row_count, rows_per_token))
	    return STATUS_INVALID_ARGUMENT;
    const uint64_t table_rows = (uint64_t)row_count * rows_per_token;
    const uint64_t table_bytes = table_bytes_of(what, description);
    if (table_bytes == 0)
	    return STATUS_INVALID_ARGUMENT;
    const struct checked_range ranges[] = {
	    { "the rows", &description->rows, table_bytes, false },
	    { "the values", &description->values,
	      linear_values_byte_count(table_rows, DS41F_ENGRAM_ROWS_VALUES),
	      false },
	    { "the projection", &description->projection,
	      linear_values_byte_count(row_count, DS41F_ENGRAM_ROWS_PROJECTION),
	      false },
	    { "q_weight", &description->query_weight, WEIGHT_BYTES, false },
	    { "k_weight", &description->key_weight, WEIGHT_BYTES, false },
	    { "the streams", &description->streams,
	      (uint64_t)row_count * DS41F_STREAMS_ROW_BYTES, false },
    };
    if (!prepare_ranges_are_valid(what, ranges, COUNT_OF(ranges),
				  arena_byte_count)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    const struct ds41f_engram_gate_arguments gate_record = {
	    description->projection.byte_offset,
	    description->query_weight.byte_offset,
	    description->key_weight.byte_offset,
	    description->streams.byte_offset
    };
    const result_status status = values_launch_prepare(
	    description, arena_byte_count, kernels->values,
	    &launches_out[DS41F_ENGRAM_ROWS_VALUES_LAUNCH]);
    if (status != STATUS_OK)
	    return status;
    prepare_launch_fill(&launches_out[DS41F_ENGRAM_ROWS_GATE_LAUNCH], kernels->gate,
			DS41F_STREAMS, row_count, DS41F_ENGRAM_ROWS_GATE_THREADS, 0,
			&gate_record, DS41F_ENGRAM_GATE_ARGUMENT_BYTES);
    return STATUS_OK;
}

result_status ds41f_engram_split_prepare(
	const struct ds41f_engram_split_description *description,
	uint64_t arena_byte_count,
	const struct ds41f_engram_rows_kernels *kernels,
	struct kernel_launch *launches_out)
{
	static const char what[] = "a rank's n-gram rows";
	if (!prepare_arguments_are_given(what, description, kernels,
					 launches_out) ||
	    !prepare_kernel_is_prepared(what, kernels->values,
					DS41F_KERNEL_ENGRAM_VALUES) ||
	    !prepare_kernel_is_prepared(what, kernels->own_gate,
					DS41F_KERNEL_ENGRAM_OWN_GATE) ||
	    !prepare_kernel_is_prepared(what, kernels->add,
					DS41F_KERNEL_ENGRAM_ADD))
		return STATUS_INVALID_ARGUMENT;
	const struct ds41f_engram_rows_description *const own =
		&description->rows;
	const uint32_t row_count = own->row_count,
		       gate_rows = description->gate_rows;
	if (!row_counts_are_valid(what, row_count, own->rows_per_token))
		return STATUS_INVALID_ARGUMENT;
	if (description->stream >= DS41F_STREAMS || gate_rows < row_count ||
	    gate_rows > STEP_WIDE_MOST_ROWS ||
	    gate_rows % GATE_ROWS_MULTIPLE != 0) {
		LOG_ERROR("%s: stream %" PRIu32 ", gates of %" PRIu32
			  " rows for %" PRIu32,
			  what, description->stream, gate_rows, row_count);
		return STATUS_INVALID_ARGUMENT;
	}
	const uint64_t table_rows = (uint64_t)row_count * own->rows_per_token,
		       table_bytes = table_bytes_of(what, own),
		       hidden_bytes = linear_values_byte_count(row_count,
							       DS41F_HIDDEN);
	if (table_bytes == 0)
		return STATUS_INVALID_ARGUMENT;
	const struct checked_range ranges[] = {
		{ "the rows", &own->rows, table_bytes, false },
		{ "the values", &own->values,
		  linear_values_byte_count(table_rows,
					   DS41F_ENGRAM_ROWS_VALUES),
		  false },
		{ "the stream's key", &own->projection, hidden_bytes, false },
		{ "the value", &description->addend, hidden_bytes, false },
		{ "q_weight", &own->query_weight, WEIGHT_BYTES, false },
		{ "k_weight", &own->key_weight, WEIGHT_BYTES, false },
		{ "the gates", &description->gates,
		  (uint64_t)DS41F_STREAMS * gate_rows * sizeof(float), false },
		{ "the streams", &own->streams,
		  (uint64_t)row_count * DS41F_STREAMS_ROW_BYTES, false },
	};
	if (!prepare_ranges_are_valid(what, ranges, COUNT_OF(ranges),
				      arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	const struct ds41f_engram_own_gate_arguments own_record = {
		.key_offset = own->projection.byte_offset,
		.query_weight_offset = own->query_weight.byte_offset,
		.key_weight_offset = own->key_weight.byte_offset,
		.streams_offset = own->streams.byte_offset,
		.gates_offset = description->gates.byte_offset,
		.stream = description->stream,
		.gate_rows = gate_rows
	};
	const struct ds41f_engram_add_arguments add_record = {
		.gates_offset = description->gates.byte_offset,
		.addend_offset = description->addend.byte_offset,
		.streams_offset = own->streams.byte_offset,
		.gate_rows = gate_rows
	};
	const result_status status = values_launch_prepare(
		own, arena_byte_count, kernels->values,
		&launches_out[DS41F_ENGRAM_SPLIT_VALUES_LAUNCH]);
	if (status != STATUS_OK)
		return status;
	prepare_launch_fill(&launches_out[DS41F_ENGRAM_SPLIT_OWN_LAUNCH],
			    kernels->own_gate, 1u, row_count,
			    DS41F_ENGRAM_ROWS_GATE_THREADS, 0, &own_record,
			    DS41F_ENGRAM_OWN_GATE_ARGUMENT_BYTES);
	prepare_launch_fill(&launches_out[DS41F_ENGRAM_SPLIT_ADD_LAUNCH],
			    kernels->add, DS41F_STREAMS, row_count,
			    DS41F_ENGRAM_ROWS_GATE_THREADS, 0, &add_record,
			    DS41F_ENGRAM_ADD_ARGUMENT_BYTES);
	return STATUS_OK;
}
