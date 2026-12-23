/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * expert_producer.c: the launches of the routed experts' phase in fewer launches. Contract: expert_producer.h; the
 * kernels: expert_producer_records.h. A prepare function first hands what it stands for to linear.c's prepare functions
 * and discards their launches; then it checks what the fusion adds and every range against every other
 * (prepare_checks.h), and only then fills the launch: nothing is written before every check has passed.
 */
#include "expert_producer.h"
#include "engine/library/block_scaled_linear/expert_quantize_records.h"

#include <inttypes.h>
#include <stdbool.h>
#include <string.h>

#include "common/hooks.h"
#include "engine/library/prepare_checks.h"

#define OK STATUS_OK
#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))
#define INSTANCES LINEAR_SLICE_INSTANCES
/* a block of the quantization: a pair of tiles */
#define PRODUCER_VALUES (EXPERT_PRODUCER_TILES * LINEAR_OUTPUTS_PER_TILE)
#define ARRIVAL_BYTES ((uint64_t)sizeof(uint32_t))
#define ORPHAN_ROWS 1u                          /* the producer's grid row of the pairs of no job */

/* Each count the producer is stamped for, with its function. */
static const struct fused_instance {
    uint32_t slice_count;
    const char *producer_name;
} fused_instances[] = {
#define LINEAR_SLICE_STAMP(slices) \
	{ (slices), KERNEL_EXPERT_GATE_UP_QUANTIZE_STEM #slices },
	LINEAR_EVERY_SLICE_COUNT
#undef LINEAR_SLICE_STAMP
};
_Static_assert(COUNT_OF(fused_instances) == INSTANCES &&
		       sizeof(struct expert_fused_kernels) ==
			       INSTANCES * sizeof(uint32_t),
	       "a handle for each instance of the producer");

result_status
expert_fused_kernels_prepare(const struct backend_operations *backend,
			     struct device_card *card,
			     uint32_t arithmetic_class, bool has_packed_scales,
			     struct expert_fused_kernels *kernels_out)
{
	const bool is_native = arithmetic_class ==
			       ARITHMETIC_CLASS_SM_120_NATIVE;
	uint32_t handles[INSTANCES];
	if (backend == NULL || backend->kernel_prepare == NULL ||
	    card == NULL || kernels_out == NULL) {
		LOG_ERROR(
			"the kernels of the fused experts: a missing argument");
		return STATUS_INVALID_ARGUMENT;
	}
	for (uint32_t kernel = 0; kernel < INSTANCES; kernel++) {
		const char *const file_name =
			has_packed_scales ?
				(is_native ?
					 KERNEL_FILE_EXPERT_LINEAR_PACKED_NATIVE :
					 KERNEL_FILE_EXPERT_LINEAR_PACKED) :
				(is_native ? KERNEL_FILE_EXPERT_LINEAR_NATIVE :
					     KERNEL_FILE_EXPERT_LINEAR);
		const char *const function_name =
			fused_instances[kernel].producer_name;
		const uint32_t argument_byte_count =
			EXPERT_GATE_UP_QUANTIZE_ARGUMENT_BYTES;
		/* an OK without a handle leaves this one, which every prepare function refuses */
		handles[kernel] = BACKEND_NO_KERNEL;
		const result_status status = backend->kernel_prepare(
			card, file_name, function_name, argument_byte_count,
			&handles[kernel]);
		if (status != OK) {
			LOG_ERROR(
				"the kernels of the fused experts: %s of %s is not prepared: %s",
				function_name, file_name, status_text(status));
			return status;
		}
	}
    memcpy(kernels_out, handles, sizeof(*kernels_out));
    return OK;
}

/* The place of a slice count among the stamped counts; linear.c's prepare has checked that the count is stamped. */
static uint32_t instance_of(uint32_t slice_count)
{
    uint32_t instance = 0;
    while (instance + 1u < INSTANCES && fused_instances[instance].slice_count != slice_count) {
        instance++;
    }
    return instance;
}

static bool arguments_are_given(const char *what, const void *description, const void *linear_kernels,
                                const void *kernels, const void *launch_out)
{
	return prepare_arguments_are_given(what, description, kernels,
					   launch_out) &&
	       prepare_arguments_are_given(what, linear_kernels, kernels,
					   launch_out);
}

result_status expert_producer_prepare(
	const struct linear_routed_experts_description *description,
	struct linear_range arrivals, uint64_t arena_byte_count,
	const struct linear_kernels_record *linear_kernels,
	const struct expert_fused_kernels *kernels,
	struct kernel_launch *launch_out)
{
    static const char what[] = "the producer of the routed experts";
    struct kernel_launch separate[LINEAR_ROUTED_EXPERTS_LAUNCH_COUNT];
    if (!arguments_are_given(what, description, linear_kernels, kernels, launch_out)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    const result_status status = linear_routed_experts_prepare(
	    description, arena_byte_count, linear_kernels, separate);
    if (status != OK) {
        return status;
    }
    const struct matrix_shape_record *const shape = &description->gate_up_shape;
    const uint64_t rows = description->row_count, pairs = rows * description->pairs_per_row;
    if (rows > LINEAR_MAXIMUM_ROWS || pairs > EXPERT_PRODUCER_MOST_PAIRS ||
	shape->output_size % PRODUCER_VALUES != 0 ||
	description->job_count > UINT32_MAX - ORPHAN_ROWS) {
	    LOG_ERROR(
		    "%s: %" PRIu64 " rows, %" PRIu64 " pairs, %" PRIu32
		    " jobs, %" PRIu32 " outputs: it takes "
		    "1 to %u rows, at most %u pairs, a grid row behind the jobs and whole blocks of %u outputs",
		    what, rows, pairs, description->job_count,
		    shape->output_size, LINEAR_MAXIMUM_ROWS,
		    EXPERT_PRODUCER_MOST_PAIRS, PRODUCER_VALUES);
	    return STATUS_INVALID_ARGUMENT;
    }
    const uint32_t instance = instance_of(description->gate_up_slice_count);
    const uint32_t block_count = shape->output_size / LINEAR_VALUES_PER_BLOCK;
    const struct checked_range ranges[] = {
	    { "the job table", &description->jobs,
	      linear_jobs_byte_count(description->job_count), false },
	    { "the experts' matrices", &description->expert_weights,
	      description->expert_weights.byte_count, false },
	    { "the rows' codes", &description->codes,
	      linear_codes_byte_count(rows, shape->input_size), false },
	    { "the rows' exponents", &description->exponents,
	      linear_exponents_byte_count(rows, shape->input_size), false },
	    { "the rows' operands", &description->operands,
	      linear_values_byte_count(rows, shape->input_size), false },
	    { "the hidden values", &description->hidden,
	      linear_values_byte_count(pairs, shape->output_size), false },
	    { "the hidden codes", &description->hidden_codes,
	      linear_codes_byte_count(pairs, shape->output_size), false },
	    { "the hidden exponents", &description->hidden_exponents,
	      linear_exponents_byte_count(pairs, shape->output_size), false },
	    { "the hidden operands", &description->hidden_operands,
	      linear_values_byte_count(pairs, shape->output_size), false },
	    { "the arrival counters", &arrivals,
	      (uint64_t)description->job_count * block_count * ARRIVAL_BYTES,
	      false },
    };
    if (!prepare_kernel_is_prepared(what, kernels->gate_up_quantize[instance],
				    fused_instances[instance].producer_name) ||
	!prepare_ranges_are_valid(what, ranges, COUNT_OF(ranges),
				  arena_byte_count)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    const struct expert_gate_up_quantize_arguments record = {
	    .jobs_offset = description->jobs.byte_offset,
	    .codes_offset = description->codes.byte_offset,
	    .exponents_offset = description->exponents.byte_offset,
	    .operands_offset = description->operands.byte_offset,
	    .hidden_offset = description->hidden.byte_offset,
	    .hidden_codes_offset = description->hidden_codes.byte_offset,
	    .hidden_exponents_offset =
		    description->hidden_exponents.byte_offset,
	    .hidden_operands_offset = description->hidden_operands.byte_offset,
	    .arrivals_offset = arrivals.byte_offset,
	    .output_size = shape->output_size,
	    .input_size = shape->input_size,
	    .pair_count = (uint32_t)pairs,
	    .pairs_per_row = description->pairs_per_row,
	    .activation_limit = description->activation_limit,
	    .reserved_zero = 0,
    };
    /* gate with up's launch, a block of 2 S warps for each tile of each job, and the row of the pairs of no job */
    const uint32_t block_threads = description->gate_up_slice_count *
				   EXPERT_GATE_UP_MATRICES *
				   LINEAR_THREADS_PER_WARP;
    prepare_launch_fill(launch_out, kernels->gate_up_quantize[instance],
			shape->output_size / LINEAR_OUTPUTS_PER_TILE,
			description->job_count + ORPHAN_ROWS, block_threads,
			block_threads * LINEAR_SHARED_BYTES_PER_THREAD, &record,
			EXPERT_GATE_UP_QUANTIZE_ARGUMENT_BYTES);
    return OK;
}

