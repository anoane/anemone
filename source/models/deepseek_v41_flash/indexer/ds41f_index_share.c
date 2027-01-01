/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_index_share.c: the launches of a selection from four cards' key tiles, prepared from a description. Contract:
 * ds41f_index_share.h; the kernels' rules: ds41f_index_share_records.h.
 */
#include "ds41f_index_share.h"

#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>

#include "common/hooks.h"
#include "engine/library/prepare_checks.h"
#include "engine/program/step_records.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/tensors/ds41f_tensors.h"

static const char what[] = "the index picks of the cards";
/* Each place has a low word and a single high bit. */
#define DS41F_INDEX_MOST_ENTRIES (DS41F_INDEX_LOW_ENTRIES << 1u)
_Static_assert(DS41F_CONTEXT_MOST / DS41F_POOLED_RATIO <=
		       DS41F_INDEX_MOST_ENTRIES,
	       "every pooled key has a representable place");
#define DS41F_INDEX_SHARE_MOST_STRIDE \
	((uint64_t)STEP_WIDE_MOST_ROWS * DS41F_INDEX_PICKS_ROW_BYTES)

result_status ds41f_index_share_kernels_prepare(
	const struct backend_operations *backend, struct device_card *card,
	uint32_t arithmetic_class, struct ds41f_index_scan_kernels *kernels)
{
	if (backend == NULL || backend->kernel_prepare == NULL ||
	    card == NULL || kernels == NULL) {
		LOG_ERROR("%s: a missing argument", what);
		return STATUS_INVALID_ARGUMENT;
	}
	const char *const file_name =
		arithmetic_class == ARITHMETIC_CLASS_SM_120_NATIVE ?
			DS41F_MODULE_INDEX_SCAN_NATIVE :
			DS41F_MODULE_INDEX_SCAN;
	result_status status = backend->kernel_prepare(
		card, file_name, DS41F_KERNEL_INDEX_PICKS,
		DS41F_INDEX_PICKS_ARGUMENT_BYTES, &kernels->picks);
	if (status == STATUS_OK)
		status = backend->kernel_prepare(
			card, file_name, DS41F_KERNEL_INDEX_MERGE,
			DS41F_INDEX_MERGE_ARGUMENT_BYTES, &kernels->merge);
	if (status == STATUS_OK)
		status = backend->kernel_prepare(
			card, file_name, DS41F_KERNEL_INDEX_RING,
			DS41F_INDEX_RING_ARGUMENT_BYTES, &kernels->ring);
	if (status != STATUS_OK)
		LOG_ERROR("%s: a kernel is not prepared: %s", what,
			  status_text(status));
	return status;
}

/* The counts of a description, refused together by one line, then the ranges its launch touches: with scores, PICKS' */
static bool share_is_valid(const struct ds41f_index_share_description *own,
			   uint64_t arena_byte_count, bool has_scores)
{
	const uint64_t rows = own->row_count, stride = own->share_stride;
	if (rows == 0 || rows > STEP_WIDE_MOST_ROWS ||
	    own->step_row_first > STEP_WIDE_MOST_ROWS - rows ||
	    own->key_share == 0 || own->key_share > DS41F_KEY_SHARES ||
	    (own->ratio != DS41F_DIRECT_RATIO &&
	     own->ratio != DS41F_POOLED_RATIO) ||
	    own->context_token_limit == 0 ||
	    own->context_token_limit % DS41F_CONTEXT_GRANULE != 0 ||
	    own->context_token_limit > DS41F_CONTEXT_MOST ||
	    own->context_token_limit / own->ratio > DS41F_INDEX_MOST_ENTRIES ||
	    stride % DS41F_ARRAY_ALIGNMENT_BYTES != 0 ||
	    stride < rows * DS41F_INDEX_PICKS_ROW_BYTES ||
	    stride > DS41F_INDEX_SHARE_MOST_STRIDE) {
		LOG_ERROR(
			"%s: %" PRIu64 " rows from row %" PRIu32
			", ratio %" PRIu32 ", %" PRIu32
			" tokens, key share %" PRIu32 ", %" PRIu64
			" bytes a share: 1 to %u rows; ratio %u or %u; whole granules of %u tokens, at most "
			"%u, at most %u entries; a share of 1 to %u; a multiple of %u bytes that holds the rows of %u",
			what, rows, own->step_row_first, own->ratio,
			own->context_token_limit, own->key_share, stride,
			STEP_WIDE_MOST_ROWS, DS41F_DIRECT_RATIO,
			DS41F_POOLED_RATIO, DS41F_CONTEXT_GRANULE,
			DS41F_CONTEXT_MOST, DS41F_INDEX_MOST_ENTRIES,
			DS41F_KEY_SHARES, (uint32_t)DS41F_ARRAY_ALIGNMENT_BYTES,
			DS41F_INDEX_PICKS_ROW_BYTES);
		return false;
	}
	const uint64_t held = ds41f_key_entries_held(
		own->context_token_limit / own->ratio, own->key_share);
	const struct checked_range ranges[] = {
		{ "the step area", &own->step,
		  STEP_BLOCK_BYTES_VALUE +
			  (own->step_row_first + rows) * STEP_ROW_BYTES_VALUE,
		  false },
		{ "the selection", &own->selection,
		  rows * DS41F_SELECTION_ROW_BYTES, false },
		{ "the picks", &own->picks,
		  (DS41F_KEY_SHARES - 1u) * stride +
			  rows * DS41F_INDEX_PICKS_ROW_BYTES,
		  false },
		{ "the scores", &own->scores,
		  rows * held * DS41F_INDEX_SCORE_BYTES, false }
	};
	const uint32_t count = sizeof(ranges) / sizeof(ranges[0]);
	return prepare_ranges_are_valid(what, ranges,
					has_scores ? count : count - 1u,
					arena_byte_count);
}

result_status ds41f_index_picks_prepare(
	const struct ds41f_index_share_description *description,
	uint64_t arena_byte_count,
	const struct ds41f_index_scan_kernels *kernels,
	struct kernel_launch *launch_out)
{
	if (!prepare_arguments_are_given(what, description, kernels,
					 launch_out) ||
	    !prepare_kernel_is_prepared(what, kernels->picks,
					DS41F_KERNEL_INDEX_PICKS) ||
	    !share_is_valid(description, arena_byte_count, true))
		return STATUS_INVALID_ARGUMENT;
	const struct ds41f_index_picks_arguments record = {
		.step_offset = description->step.byte_offset,
		.scores_offset = description->scores.byte_offset,
		.selection_offset = description->selection.byte_offset,
		.picks_offset = description->picks.byte_offset +
				(description->key_share - 1u) *
					description->share_stride,
		.context_token_limit = description->context_token_limit,
		.ratio = description->ratio,
		.key_share = description->key_share,
		.row_first = description->step_row_first
	};
	prepare_launch_fill(launch_out, kernels->picks, description->row_count,
			    1, DS41F_INDEX_SHARE_THREADS, 0, &record,
			    sizeof(record));
	return STATUS_OK;
}

result_status ds41f_index_merge_prepare(
	const struct ds41f_index_share_description *description,
	uint64_t arena_byte_count,
	const struct ds41f_index_scan_kernels *kernels,
	struct kernel_launch *launch_out)
{
	if (!prepare_arguments_are_given(what, description, kernels,
					 launch_out) ||
	    !prepare_kernel_is_prepared(what, kernels->merge,
					DS41F_KERNEL_INDEX_MERGE) ||
	    !share_is_valid(description, arena_byte_count, false))
		return STATUS_INVALID_ARGUMENT;
	const struct ds41f_index_merge_arguments record = {
		.step_offset = description->step.byte_offset,
		.picks_offset = description->picks.byte_offset,
		.share_stride = description->share_stride,
		.selection_offset = description->selection.byte_offset,
		.context_token_limit = description->context_token_limit,
		.ratio = description->ratio,
		.row_first = description->step_row_first
	};
	prepare_launch_fill(launch_out, kernels->merge, description->row_count,
			    1, DS41F_INDEX_SHARE_THREADS, 0, &record,
			    sizeof(record));
	return STATUS_OK;
}
