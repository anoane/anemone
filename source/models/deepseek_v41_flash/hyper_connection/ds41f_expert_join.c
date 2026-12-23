/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_expert_join.c: the expert joins' launches and the expert kernels' prepare.
 */
#include "ds41f_expert_join.h"

#include <stdbool.h>
#include <stdint.h>
#include <inttypes.h>
#include <string.h>

#include "engine/library/product_records.h"
#include "engine/program/step_records.h"
#include "common/hooks.h"
#include "engine/library/prepare_checks.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "engine/library/block_scaled_linear/linear.h"
#include "ds41f_expert_join_records.h"
#include "common/status.h"
#include "engine/library/moe/expert_producer.h"
#include "engine/backend/backend_seam.h"
#include "ds41f_hyper_connection_records.h"
#include "engine/formats/weights/weight_format_seam.h"

#define OK STATUS_OK
#define INSTANCES LINEAR_SLICE_INSTANCES

/* Each count the shared join is stamped for, with its function. */
static const struct fused_instance {
	uint32_t slice_count;
	const char *shared_join_name;
} fused_instances[] = {
#define LINEAR_SLICE_STAMP(slices) \
	{ (slices), DS41F_KERNEL_EXPERT_SHARED_JOIN_STEM #slices },
	LINEAR_EVERY_SLICE_COUNT
#undef LINEAR_SLICE_STAMP
};
_Static_assert(
	sizeof(fused_instances) / sizeof(fused_instances[0]) == INSTANCES &&
		sizeof(struct ds41f_expert_join_kernels) ==
			(INSTANCES + INSTANCES + 1u) * sizeof(uint32_t),
	"the producer's handles first, then the shared join's and the join's: the record's offsets");

result_status ds41f_expert_join_kernels_prepare(
	const struct backend_operations *backend, struct device_card *card,
	uint32_t arithmetic_class, bool has_packed_scales,
	struct ds41f_expert_join_kernels *kernels_out)
{
	const bool is_native = arithmetic_class ==
			       ARITHMETIC_CLASS_SM_120_NATIVE;
	struct ds41f_expert_join_kernels kernels = { 0 };
	if (kernels_out == NULL) {
		LOG_ERROR(
			"the kernels of the fused experts: a missing argument");
		return STATUS_INVALID_ARGUMENT;
	}
	result_status status = expert_fused_kernels_prepare(backend, card,
							    arithmetic_class,
							    has_packed_scales,
							    &kernels.producer);
	for (uint32_t kernel = 0; kernel <= INSTANCES && status == OK;
	     kernel++) {
		const bool is_join = kernel == INSTANCES;
		const char *const file_name =
			is_join	  ? DS41F_MODULE_HYPER_CONNECTION :
			is_native ? DS41F_MODULE_SHARED_JOIN_NATIVE :
				    DS41F_MODULE_SHARED_JOIN;
		const char *const function_name =
			is_join ? DS41F_KERNEL_EXPERT_JOIN :
				  fused_instances[kernel].shared_join_name;
		uint32_t *const handle = is_join ? &kernels.join :
						   &kernels.shared_join[kernel];
		/* an OK without a handle leaves this one, which every prepare function refuses */
		*handle = BACKEND_NO_KERNEL;
		status = backend->kernel_prepare(
			card, file_name, function_name,
			is_join ? DS41F_EXPERT_JOIN_ARGUMENT_BYTES :
				  DS41F_EXPERT_SHARED_JOIN_ARGUMENT_BYTES,
			handle);
		if (status != OK) {
			LOG_ERROR(
				"the kernels of the fused experts: %s of %s is not prepared: %s",
				function_name, file_name, status_text(status));
		}
	}
	if (status == OK) {
		*kernels_out = kernels;
	}
	return status;
}

/* The place of a slice count among the stamped counts; linear.c's prepare has checked that the count is stamped. */
static uint32_t instance_of(uint32_t slice_count)
{
	uint32_t instance = 0;
	while (instance + 1u < INSTANCES &&
	       fused_instances[instance].slice_count != slice_count) {
		instance++;
	}
	return instance;
}

static bool arguments_are_given(const char *what, const void *description,
				const void *linear_kernels, const void *kernels,
				const void *launch_out)
{
	return prepare_arguments_are_given(what, description, kernels,
					   launch_out) &&
	       prepare_arguments_are_given(what, linear_kernels, kernels,
					   launch_out);
}

#define SHARED_JOIN_THREADS_PER_SLICE LINEAR_THREADS_PER_WARP

/* The counts of a join: the post's rows, a pair or more a row. */
static bool
join_counts_are_valid(const char *what,
		      const struct ds41f_expert_join_description *join)
{
	if (join->row_count == 0 || join->row_count > LINEAR_MAXIMUM_ROWS ||
	    join->pairs_per_row == 0) {
		LOG_ERROR("%s: %" PRIu32 " rows and %" PRIu32
			  " pairs per row: it takes 1 to %u rows and a pair or"
			  " more",
			  what, join->row_count, join->pairs_per_row,
			  LINEAR_MAXIMUM_ROWS);
		return false;
	}
	return true;
}

/* The ranges of a join into ranges_out, from its first entry: JOIN_RANGES of them, the row sums last; a join that
 * writes no row sums checks one fewer. */
enum {
	JOIN_RANGES = 6,
	DOWN_RANGES = 4
}; /* the shared join's down, its codes, exponents and operands */
static uint32_t join_ranges_of(const struct ds41f_expert_join_description *join,
			       struct checked_range *ranges_out)
{
	const uint64_t rows = join->row_count;
	const struct checked_range ranges[JOIN_RANGES] = {
		{ "the pair outputs", &join->pair_output,
		  rows * join->pairs_per_row * DS41F_HIDDEN_ROW_BYTES, false },
		{ "the shared expert's output", &join->shared_output,
		  rows * DS41F_HIDDEN_ROW_BYTES, false },
		{ "the streams", &join->streams, rows * DS41F_STREAMS_ROW_BYTES,
		  false },
		{ "the post", &join->post, rows * DS41F_SITE_ROW_BYTES, false },
		{ "the comb", &join->comb, rows * DS41F_COMB_ROW_BYTES, false },
		{ "the row sums", &join->row_sums,
		  linear_sums_byte_count(rows, DS41F_HIDDEN), false },
	};
	memcpy(ranges_out, ranges, sizeof(ranges));
	return join->row_sums.byte_count != 0 ? JOIN_RANGES : JOIN_RANGES - 1u;
}

/* The record's offset of a join's row sums: theirs, or none where it writes none. */
static uint64_t
row_sums_offset_of(const struct ds41f_expert_join_description *join)
{
	return join->row_sums.byte_count != 0 ? join->row_sums.byte_offset :
						DS41F_EXPERT_JOIN_NO_ROW_SUMS;
}

result_status ds41f_expert_join_prepare(
	const struct ds41f_expert_join_description *description,
	uint64_t arena_byte_count,
	const struct ds41f_expert_join_kernels *kernels,
	struct kernel_launch *launch_out)
{
	static const char what[] = "the join of the FFN site";
	struct checked_range ranges[JOIN_RANGES];
	if (!prepare_arguments_are_given(what, description, kernels,
					 launch_out) ||
	    !prepare_kernel_is_prepared(what, kernels->join,
					DS41F_KERNEL_EXPERT_JOIN) ||
	    !join_counts_are_valid(what, description)) {
		return STATUS_INVALID_ARGUMENT;
	}
	const uint32_t range_count = join_ranges_of(description, ranges);
	if (!prepare_ranges_are_valid(what, ranges, range_count,
				      arena_byte_count)) {
		return STATUS_INVALID_ARGUMENT;
	}
	const struct ds41f_expert_join_arguments record = {
		.pair_output_offset = description->pair_output.byte_offset,
		.shared_output_offset = description->shared_output.byte_offset,
		.streams_offset = description->streams.byte_offset,
		.post_offset = description->post.byte_offset,
		.comb_offset = description->comb.byte_offset,
		.row_sums_offset = row_sums_offset_of(description),
		.pairs_per_row = description->pairs_per_row,
		.reserved_zero = 0,
	};
	prepare_launch_fill(launch_out, kernels->join, DS41F_HYPER_PIECES,
			    description->row_count, DS41F_HYPER_PIECE_THREADS,
			    0, &record, DS41F_EXPERT_JOIN_ARGUMENT_BYTES);
	return OK;
}

result_status ds41f_expert_shared_join_prepare(
	const struct ds41f_expert_shared_join_description *description,
	uint64_t arena_byte_count,
	const struct linear_kernels_record *linear_kernels,
	const struct ds41f_expert_join_kernels *kernels,
	struct kernel_launch *launch_out)
{
	static const char what[] = "the shared join of the FFN site";
	struct checked_range ranges[DOWN_RANGES + JOIN_RANGES];
	struct kernel_launch separate;
	if (!arguments_are_given(what, description, linear_kernels, kernels,
				 launch_out)) {
		return STATUS_INVALID_ARGUMENT;
	}
	const struct ds41f_expert_join_description *const join =
		&description->join;
	const struct linear_trunk_quantized_description down = {
		.matrices = { description->down },
		.codes = description->codes,
		.exponents = description->exponents,
		.operands = description->operands,
		.outputs = { join->shared_output },
		.matrix_count = 1,
		.row_count = join->row_count,
	};
	const result_status status = linear_trunk_quantized_prepare(
		&down, arena_byte_count, linear_kernels, &separate);
	if (status != OK) {
		return status;
	}
	const struct matrix_shape_record *const shape =
		&description->down.shape;
	const uint32_t instance = instance_of(description->down.slice_count);
	if (!join_counts_are_valid(what, join) ||
	    !prepare_kernel_is_prepared(
		    what, kernels->shared_join[instance],
		    fused_instances[instance].shared_join_name)) {
		return STATUS_INVALID_ARGUMENT;
	}
	if (shape->output_size != DS41F_HIDDEN) {
		LOG_ERROR("%s: down has %" PRIu32
			  " outputs: the streams are %u wide",
			  what, shape->output_size, DS41F_HIDDEN);
		return STATUS_INVALID_ARGUMENT;
	}
	const uint64_t rows = join->row_count;
	const struct checked_range down_ranges[DOWN_RANGES] = {
		{ "down", &description->down.stored,
		  description->down.stored.byte_count, true },
		{ "the hidden codes", &description->codes,
		  linear_codes_byte_count(rows, shape->input_size), false },
		{ "the hidden exponents", &description->exponents,
		  linear_exponents_byte_count(rows, shape->input_size), false },
		{ "the hidden operands", &description->operands,
		  linear_values_byte_count(rows, shape->input_size), false },
	};
	memcpy(ranges, down_ranges, sizeof(down_ranges));
	const uint32_t range_count =
		DOWN_RANGES + join_ranges_of(join, ranges + DOWN_RANGES);
	if (!prepare_ranges_are_valid(what, ranges, range_count,
				      arena_byte_count)) {
		return STATUS_INVALID_ARGUMENT;
	}
	const struct ds41f_expert_shared_join_arguments record = {
		.weights_offset = description->down.stored.byte_offset,
		.codes_offset = description->codes.byte_offset,
		.exponents_offset = description->exponents.byte_offset,
		.operands_offset = description->operands.byte_offset,
		.output_offset = join->shared_output.byte_offset,
		.pair_output_offset = join->pair_output.byte_offset,
		.streams_offset = join->streams.byte_offset,
		.post_offset = join->post.byte_offset,
		.comb_offset = join->comb.byte_offset,
		.row_sums_offset = row_sums_offset_of(join),
		.input_size = shape->input_size,
		.row_count = join->row_count,
		.pairs_per_row = join->pairs_per_row,
		.reserved_zero = 0,
	};
	const uint32_t block_threads =
		description->down.slice_count * SHARED_JOIN_THREADS_PER_SLICE;
	prepare_launch_fill(launch_out, kernels->shared_join[instance],
			    DS41F_HIDDEN / LINEAR_OUTPUTS_PER_TILE, 1,
			    block_threads,
			    block_threads * LINEAR_SHARED_BYTES_PER_THREAD,
			    &record, DS41F_EXPERT_SHARED_JOIN_ARGUMENT_BYTES);
	return OK;
}
