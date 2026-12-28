/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_router.c: the launches of the router. Contract: ds41f_router.h; the kernels and their records:
 * ds41f_router_records.h. As linear.c: the counts first, then the ranges against the arena, then the table inside the
 * experts' range (once the ranges passed, that range holds the larger matrix: the last offsets do not wrap), then the
 * launches; nothing is written before every check has passed.
 */
#include "ds41f_router.h"
#include "engine/library/moe/moe_dispatch_records.h"

#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include "common/hooks.h"
#include "engine/formats/weights/weight_format_seam.h"
#include "engine/library/prepare_checks.h"
#include "engine/library/moe/moe_dispatch.h"

#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))
#define PICKS DS41F_EXPERTS_PER_ROW
/* the dispatch's host prepare and records are sized by the library's numbers: DeepSeek's are the same */
RECORD_HOLDS(DS41F_EXPERTS == MOE_DISPATCH_MOST_EXPERTS &&
	     PICKS == MOE_DISPATCH_MOST_PICKS &&
	     DS41F_EXPERT_MATRICES == MOE_DISPATCH_EXPERT_MATRICES &&
	     DS41F_ROUTER_ROW_BYTES == MOE_DISPATCH_ROW_BYTES &&
	     DS41F_EXPERT_OFFSETS_BYTES == MOE_DISPATCH_OFFSETS_BYTES);
#define DRAFT_KERNELS 1u                        /* select_draft, behind the table's: ds41f_dspark.h prepares it */

struct kernel_name {
    const char *function_name;
    uint32_t argument_byte_count;
};
static const struct kernel_name kernel_names[] = {
	/* the order of struct ds41f_router_kernels_record */
	{ DS41F_KERNEL_ROUTER_SELECT, DS41F_ROUTER_SELECT_ARGUMENT_BYTES },
	{ KERNEL_ROUTER_WIDE_SELECT, ROUTER_WIDE_ARGUMENT_BYTES },
	{ KERNEL_ROUTER_WIDE_COUNT, ROUTER_WIDE_ARGUMENT_BYTES },
	{ KERNEL_ROUTER_WIDE_PLACE, ROUTER_WIDE_ARGUMENT_BYTES },
	{ KERNEL_ROUTER_WIDE_JOBS, ROUTER_WIDE_ARGUMENT_BYTES },
	{ KERNEL_ROUTER_WIDE_SMALL, ROUTER_WIDE_ARGUMENT_BYTES },
	{ KERNEL_ROUTER_WIDE_CONE, ROUTER_WIDE_CONE_ARGUMENT_BYTES },
};
_Static_assert(
	sizeof(struct ds41f_router_kernels_record) ==
		(COUNT_OF(kernel_names) + DRAFT_KERNELS) * sizeof(uint32_t),
	"one handle per kernel, in the order of the table, then the draft's");

result_status
ds41f_router_kernels_prepare(const struct backend_operations *backend,
			     struct device_card *card,
			     struct ds41f_router_kernels_record *kernels_out)
{
    uint32_t handles[COUNT_OF(kernel_names) + DRAFT_KERNELS];
    if (backend == NULL || backend->kernel_prepare == NULL || card == NULL || kernels_out == NULL) {
	    LOG_ERROR("the kernels of the router: a missing argument");
	    return STATUS_INVALID_ARGUMENT;
    }
    handles[COUNT_OF(kernel_names)] = BACKEND_NO_KERNEL;
    for (uint32_t index = 0; index < COUNT_OF(kernel_names); index++) {
	    handles[index] =
		    BACKEND_NO_KERNEL; /* a backend that answers OK with no handle leaves this one */
	    const result_status status = backend->kernel_prepare(
		    card, DS41F_MODULE_ROUTER, kernel_names[index].function_name,
		    kernel_names[index].argument_byte_count, &handles[index]);
	    if (status != STATUS_OK) {
		    LOG_ERROR(
			    "the kernels of the router: %s is not prepared: %s",
			    kernel_names[index].function_name,
			    status_text(status));
		    return status;
	    }
    }
    memcpy(kernels_out, handles, sizeof(*kernels_out));
    return STATUS_OK;
}

MUST_CHECK static result_status
select_prepare(const struct ds41f_router_description *description,
	       uint64_t arena_byte_count,
	       const struct ds41f_router_kernels_record *kernels,
	       struct kernel_launch *launch_out, bool one)
{
    static const char what[] = "the router";
    uint64_t gate_up_byte_count = 0;
    uint64_t down_byte_count = 0;
    if (!prepare_arguments_are_given(what, description, kernels, launch_out) ||
	!prepare_arguments_are_given(what, description->experts,
				     description->expert_offsets, launch_out) ||
	!prepare_reserved_is_zero(what, description->experts->reserved_zero)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    const uint32_t expert_count = description->expert_count, pick_count = description->pick_count;
    const bool is_draft = expert_count == DS41F_DRAFT_EXPERTS &&
			  pick_count ==
				  (one ? 1u : DS41F_DRAFT_EXPERTS_PER_ROW);
    if (!is_draft &&
	(one || expert_count != DS41F_EXPERTS || pick_count != PICKS)) {
	    LOG_ERROR("%s: %" PRIu32 " experts of %" PRIu32
		      " picks a row: the model's %u of %u or the draft's %u "
		      "of %u",
		      what, expert_count, pick_count, DS41F_EXPERTS, PICKS,
		      DS41F_DRAFT_EXPERTS,
		      one ? 1u : DS41F_DRAFT_EXPERTS_PER_ROW);
	    return STATUS_INVALID_ARGUMENT;
    }
    const uint32_t kernel = is_draft ? kernels->select_draft : kernels->select;
    const struct linear_routed_experts_description *const experts =
	    description->experts;
    if (!prepare_kernel_is_prepared(what, kernel,
				    one ? DS41F_KERNEL_ROUTER_SELECT_DRAFT_ONE :
				    is_draft ?
					  DS41F_KERNEL_ROUTER_SELECT_DRAFT :
					  DS41F_KERNEL_ROUTER_SELECT) ||
	!router_counts_are_valid(
		what,
		experts->row_count != 0 &&
			experts->row_count <= LINEAR_MAXIMUM_ROWS &&
			experts->pairs_per_row == pick_count &&
			experts->job_count == experts->row_count * pick_count,
		LINEAR_MAXIMUM_ROWS, pick_count, experts->weight_format,
		&experts->gate_up_shape, &experts->down_shape,
		description->order,
		is_draft ? LINEAR_ORDER_FIXED : LINEAR_ORDER_REFERENCE,
		description->gate_up_bytes_elsewhere, &gate_up_byte_count,
		&down_byte_count)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    const uint64_t expert_bytes = (uint64_t)expert_count * sizeof(float);
    const uint64_t rows_byte_count = (uint64_t)experts->row_count * expert_bytes;
    const struct checked_range ranges[] = {
	    { "the step block", &description->step, STEP_BLOCK_BYTES_VALUE,
	      false },
	    { "the router scores", &description->scores, rows_byte_count,
	      false },
	    { "the bias", &description->bias, expert_bytes, false },
	    { "the expert offsets", &description->offsets,
	      (uint64_t)expert_count * DS41F_EXPERT_MATRICES * sizeof(uint64_t),
	      false },
	    { "the affinities", &description->affinities, rows_byte_count,
	      false },
	    { "the job table", &experts->jobs,
	      linear_jobs_byte_count(experts->job_count), false },
	    { "the experts' matrices", &experts->expert_weights,
	      gate_up_byte_count > down_byte_count ? gate_up_byte_count :
						     down_byte_count,
	      false },
	    { "the rows' codes", &experts->codes, 0,
	      false }, /* the other nine: no byte shared */
	    { "the rows' exponents", &experts->exponents, 0, false },
	    { "the rows' operands", &experts->operands, 0, false },
	    { "the hidden values", &experts->hidden, 0, false },
	    { "the hidden codes", &experts->hidden_codes, 0, false },
	    { "the hidden exponents", &experts->hidden_exponents, 0, false },
	    { "the hidden operands", &experts->hidden_operands, 0, false },
	    { "the pair outputs", &experts->pair_output, 0, false },
	    { "the row outputs", &experts->row_output, 0, false },
    };
    if (!prepare_ranges_are_valid(what, ranges, COUNT_OF(ranges),
				  arena_byte_count)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    const uint64_t weights_end = experts->expert_weights.byte_offset + experts->expert_weights.byte_count;
    const struct ds41f_router_select_arguments record = {
	    .step_offset = description->step.byte_offset,
	    .scores_offset = description->scores.byte_offset,
	    .bias_offset = description->bias.byte_offset,
	    .expert_offsets_offset = description->offsets.byte_offset,
	    .affinities_offset = description->affinities.byte_offset,
	    .jobs_offset = experts->jobs.byte_offset,
	    .weights_offset = experts->expert_weights.byte_offset,
	    .gate_up_last_offset = router_last_offset(
		    description->expert_offsets, expert_count, false,
		    weights_end, &experts->gate_up_shape, gate_up_byte_count),
	    .down_last_offset = router_last_offset(
		    description->expert_offsets, expert_count, true,
		    weights_end, &experts->down_shape, down_byte_count),
	    .row_count = experts->row_count,
	    .reference_order =
		    description->order == LINEAR_ORDER_REFERENCE ? 1u : 0u,
    };
    if (!router_offsets_are_valid(what, description->expert_offsets,
				  expert_count, record.weights_offset,
				  record.gate_up_last_offset,
				  record.down_last_offset)) {
	    return STATUS_INVALID_ARGUMENT;
    }
    prepare_launch_fill(launch_out, kernel, 1, 1, ROUTER_THREADS, 0, &record,
			DS41F_ROUTER_SELECT_ARGUMENT_BYTES);
    return STATUS_OK;
}

result_status
ds41f_router_select_prepare(const struct ds41f_router_description *description,
			    uint64_t arena_byte_count,
			    const struct ds41f_router_kernels_record *kernels,
			    struct kernel_launch *launch_out)
{
	return select_prepare(description, arena_byte_count, kernels,
			      launch_out, false);
}

result_status ds41f_router_draft_one_prepare(
	const struct ds41f_router_description *description,
	uint64_t arena_byte_count, uint32_t kernel,
	struct kernel_launch *launch_out)
{
	const struct ds41f_router_kernels_record kernels = { .select_draft =
								     kernel };
	return select_prepare(description, arena_byte_count, &kernels,
			      launch_out, true);
}
