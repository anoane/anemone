/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_head_screen.c: the launches of the screened target head. Contract: ds41f_head_screen.h. */
#include "ds41f_head_screen.h"

#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>

#include "common/hooks.h"
#include "engine/library/prepare_checks.h"

#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))
#define HEAD_BYTES ((uint64_t)DS41F_VOCABULARY_VALUE * DS41F_HIDDEN_ROW_BYTES)

result_status ds41f_head_screen_class_check(uint32_t arithmetic_class)
{
	if (arithmetic_class == ARITHMETIC_CLASS_SM_80 ||
	    arithmetic_class == ARITHMETIC_CLASS_SM_120 ||
	    arithmetic_class == ARITHMETIC_CLASS_SM_120_NATIVE)
		return STATUS_OK;
	LOG_ERROR("the screened head (--head_screen=1): the rounding of class "
		  "%" PRIu32
		  "'s tensor cores is not bounded; classes 80 and 120 have a "
		  "bound",
		  arithmetic_class);
	return STATUS_UNSUPPORTED;
}

result_status
ds41f_head_screen_kernels_prepare(const struct backend_operations *backend,
				  struct device_card *card,
				  struct ds41f_head_screen_kernels *kernels_out)
{
	if (backend == NULL || backend->kernel_prepare == NULL ||
	    card == NULL || kernels_out == NULL) {
		LOG_ERROR(
			"the kernels of the screened head: a missing argument");
		return STATUS_INVALID_ARGUMENT;
	}
	struct ds41f_head_screen_kernels kernels = { BACKEND_NO_KERNEL,
						     BACKEND_NO_KERNEL,
						     BACKEND_NO_KERNEL,
						     BACKEND_NO_KERNEL };
	const struct {
		const char *function_name;
		uint32_t argument_byte_count;
		uint32_t *handle;
	} rows[] = {
		{ DS41F_KERNEL_HEAD_SCREEN_PACK,
		  DS41F_HEAD_SCREEN_PACK_ARGUMENT_BYTES, &kernels.pack },
		{ DS41F_KERNEL_HEAD_SCREEN_PRODUCT,
		  DS41F_HEAD_SCREEN_PRODUCT_ARGUMENT_BYTES, &kernels.product },
		{ DS41F_KERNEL_HEAD_SCREEN_SELECT,
		  DS41F_HEAD_SCREEN_SELECT_ARGUMENT_BYTES, &kernels.select },
		{ DS41F_KERNEL_HEAD_SCREEN_EXACT,
		  DS41F_HEAD_SCREEN_EXACT_ARGUMENT_BYTES, &kernels.exact },
	};
	for (uint32_t row = 0; row < COUNT_OF(rows); row++) {
		const result_status status = backend->kernel_prepare(
			card, DS41F_MODULE_HEAD_SCREEN, rows[row].function_name,
			rows[row].argument_byte_count, rows[row].handle);
		if (status != STATUS_OK) {
			LOG_ERROR(
				"the kernels of the screened head: %s is not prepared: %s",
				rows[row].function_name, status_text(status));
			return status;
		}
	}
	*kernels_out = kernels;
	return STATUS_OK;
}

result_status ds41f_head_screen_pack_prepare(
	struct linear_range head, struct linear_range codes,
	struct linear_range screen, uint64_t arena_byte_count,
	const struct ds41f_head_screen_kernels *kernels,
	struct kernel_launch *launch_out)
{
	static const char what[] = "the screened head's pack";
	const struct checked_range ranges[] = {
		{ "head.weight", &head, HEAD_BYTES, true },
		{ "the codes", &codes, DS41F_DRAFT_CODES_BYTES, false },
		{ "the plane and the bounds", &screen, DS41F_SCREEN_BYTES,
		  false },
	};
	if (!prepare_arguments_are_given(what, &head, kernels, launch_out) ||
	    !prepare_kernel_is_prepared(what, kernels->pack,
					DS41F_KERNEL_HEAD_SCREEN_PACK) ||
	    !prepare_ranges_are_valid(what, ranges, COUNT_OF(ranges),
				      arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	const struct ds41f_head_screen_pack_arguments record = {
		.weights_offset = head.byte_offset,
		.codes_offset =
			codes.byte_offset + DS41F_DRAFT_HEAD_CODES_OFFSET,
		.steps_offset =
			codes.byte_offset + DS41F_DRAFT_HEAD_STEPS_OFFSET,
		.plane_offset = screen.byte_offset + DS41F_SCREEN_PLANE_OFFSET,
		.bounds_offset =
			screen.byte_offset + DS41F_SCREEN_BOUNDS_OFFSET,
		.rows = DS41F_VOCABULARY_VALUE,
		.inputs = DS41F_HIDDEN
	};
	prepare_launch_fill(
		launch_out, kernels->pack,
		DS41F_VOCABULARY_VALUE / DS41F_DRAFT_PACK_BLOCK_ROWS, 1,
		DS41F_DRAFT_HEAD_THREADS, 0, &record, sizeof(record));
	return STATUS_OK;
}

result_status ds41f_head_screen_prepare(
	const struct ds41f_head_screen_description *description,
	uint64_t arena_byte_count,
	const struct ds41f_head_screen_kernels *kernels,
	struct kernel_launch launches_out[DS41F_SCREEN_LAUNCHES])
{
	static const char what[] = "the screened head";
	if (!prepare_arguments_are_given(what, description, kernels,
					 launches_out) ||
	    !prepare_kernel_is_prepared(what, kernels->product,
					DS41F_KERNEL_HEAD_SCREEN_PRODUCT) ||
	    !prepare_kernel_is_prepared(what, kernels->select,
					DS41F_KERNEL_HEAD_SCREEN_SELECT) ||
	    !prepare_kernel_is_prepared(what, kernels->exact,
					DS41F_KERNEL_HEAD_SCREEN_EXACT))
		return STATUS_INVALID_ARGUMENT;
	const struct ds41f_head_screen_description *const own = description;
	if (own->rows == 0 || own->rows > DS41F_SCREEN_ROWS ||
	    own->session_capacity == 0) {
		LOG_ERROR("%s: %" PRIu32 " rows, %" PRIu32
			  " sessions: 1 to %u rows, a session or more",
			  what, own->rows, own->session_capacity,
			  DS41F_SCREEN_ROWS);
		return STATUS_INVALID_ARGUMENT;
	}
	const uint64_t rows = own->rows;
	const struct checked_range ranges[] = {
		{ "the codes", &own->codes, DS41F_DRAFT_CODES_BYTES, false },
		{ "the plane and the bounds", &own->screen, DS41F_SCREEN_BYTES,
		  false },
		{ "head.weight", &own->head, HEAD_BYTES, true },
		{ "the rows", &own->hidden, rows * DS41F_HIDDEN_ROW_BYTES,
		  false },
		{ "the step area", &own->step,
		  STEP_BLOCK_BYTES_VALUE + rows * STEP_ROW_BYTES_VALUE, false },
		{ "the session settings", &own->sessions,
		  (uint64_t)own->session_capacity * STEP_SESSION_BYTES, false },
		{ "the logits", &own->logits, rows * DS41F_LOGITS_ROW_BYTES,
		  false },
		{ "the keys", &own->keys, rows * DS41F_LOGITS_ROW_BYTES,
		  false },
		{ "the screen's state", &own->state, DS41F_SCREEN_STATE_BYTES,
		  false },
	};
	if (!prepare_ranges_are_valid(what, ranges, COUNT_OF(ranges),
				      arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	const struct ds41f_head_screen_product_arguments product = {
		.codes_offset =
			own->codes.byte_offset + DS41F_DRAFT_HEAD_CODES_OFFSET,
		.steps_offset =
			own->codes.byte_offset + DS41F_DRAFT_HEAD_STEPS_OFFSET,
		.plane_offset =
			own->screen.byte_offset + DS41F_SCREEN_PLANE_OFFSET,
		.bounds_offset =
			own->screen.byte_offset + DS41F_SCREEN_BOUNDS_OFFSET,
		.hidden_offset = own->hidden.byte_offset,
		.step_offset = own->step.byte_offset,
		.session_offset = own->sessions.byte_offset,
		.logits_offset = own->logits.byte_offset,
		.keys_offset = own->keys.byte_offset,
		.state_offset = own->state.byte_offset,
		.vocabulary_size = DS41F_VOCABULARY_VALUE,
		.inputs = DS41F_HIDDEN,
		.row_count = own->rows,
		.session_capacity = own->session_capacity
	};
	const struct ds41f_head_screen_select_arguments selection = {
		.step_offset = own->step.byte_offset,
		.session_offset = own->sessions.byte_offset,
		.logits_offset = own->logits.byte_offset,
		.keys_offset = own->keys.byte_offset,
		.state_offset = own->state.byte_offset,
		.vocabulary_size = DS41F_VOCABULARY_VALUE,
		.row_count = own->rows,
		.session_capacity = own->session_capacity
	};
	const struct ds41f_head_screen_exact_arguments exact = {
		.step_offset = own->step.byte_offset,
		.session_offset = own->sessions.byte_offset,
		.head_offset = own->head.byte_offset,
		.hidden_offset = own->hidden.byte_offset,
		.logits_offset = own->logits.byte_offset,
		.state_offset = own->state.byte_offset,
		.vocabulary_size = DS41F_VOCABULARY_VALUE,
		.inputs = DS41F_HIDDEN,
		.row_count = own->rows,
		.session_capacity = own->session_capacity
	};
	struct kernel_launch *launch = launches_out;
	prepare_launch_fill(launch++, kernels->product, DS41F_SCREEN_BLOCKS, 1,
			    DS41F_DRAFT_HEAD_THREADS, 0, &product,
			    sizeof(product));
	prepare_launch_fill(launch++, kernels->select, DS41F_SCREEN_BLOCKS, 1,
			    DS41F_DRAFT_HEAD_THREADS, 0, &selection,
			    sizeof(selection));
	prepare_launch_fill(launch, kernels->exact, DS41F_SCREEN_EXACT_BLOCKS,
			    1, DS41F_DRAFT_HEAD_THREADS, 0, &exact,
			    sizeof(exact));
	return STATUS_OK;
}
