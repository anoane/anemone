/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * moe_dispatch.c: the wide router's launches: the wide select, the count, the place and the jobs, and the small
 * form's.
 */
#include "moe_dispatch.h"

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>
#include <inttypes.h>

#include "engine/formats/weights/exl3_storage.h"
#include "engine/formats/weights/expert_scale_form.h"
#include "engine/formats/weights/weight_format_seam.h"
#include "engine/program/numerics.h"
#include "common/status.h"
#include "common/hooks.h"
#include "moe_dispatch_records.h"
#include "engine/program/arena_range.h"
#include "engine/backend/backend_seam.h"
#include "engine/library/prepare_checks.h"
#include "engine/program/step_records.h"
#include "engine/library/block_scaled_linear/expert_tile_records.h"
#include "engine/library/block_scaled_linear/linear_records.h"

#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))
#define PICKS MOE_DISPATCH_MOST_PICKS

/* The rows (of most_rows at most, of pick_count pairs), format, shapes and order; and the bytes of a gate (or up),
 * less those it keeps elsewhere, and of a down matrix. most_order: the last order taken (the draft's router takes the
 * fixed one alone). */
bool router_counts_are_valid(const char *what, bool rows_are_valid,
			     uint32_t most_rows, uint32_t pick_count,
			     enum weight_format_code weight_format,
			     const struct matrix_shape_record *gate_up_shape,
			     const struct matrix_shape_record *down_shape,
			     enum linear_order_code order,
			     enum linear_order_code most_order,
			     uint64_t gate_up_bytes_elsewhere,
			     uint64_t *gate_up_byte_count,
			     uint64_t *down_byte_count)
{
	const struct weight_format_operations *const format =
		weight_format_operations_of(weight_format);
	if (!rows_are_valid ||
	    (weight_format != WEIGHT_FORMAT_E2M1_SCALED &&
	     !exl3_format_is_trellis(weight_format)) ||
	    format == NULL ||
	    format->stored_byte_count(gate_up_shape, gate_up_byte_count) !=
		    STATUS_OK ||
	    format->stored_byte_count(down_shape, down_byte_count) !=
		    STATUS_OK ||
	    gate_up_bytes_elsewhere >= *gate_up_byte_count ||
	    (uint32_t)order > most_order) {
		LOG_ERROR(
			"%s: the router writes 1 to %u rows of %u pairs (the select a job a pair), for matrices of "
			"e2m1_scaled or an EXL3 map's format in shapes it stores (here format %u), in order 0 to %u",
			what, most_rows, pick_count, (uint32_t)weight_format,
			(uint32_t)most_order);
		return false;
	}
	*gate_up_byte_count -= gate_up_bytes_elsewhere;
	return true;
}

/* The last byte a matrix of the kind may begin at: weights_end less the bytes of its smallest form in the table
 * (byte_count for coded matrices, which are stored whole). */
uint64_t router_last_offset(const uint64_t *expert_offsets,
			    uint32_t expert_count, bool is_down,
			    uint64_t weights_end,
			    const struct matrix_shape_record *shape,
			    uint64_t byte_count)
{
	uint32_t form = EXPERT_SCALE_BYTES;
	for (uint32_t index = 0;
	     index < expert_count * MOE_DISPATCH_EXPERT_MATRICES; index++) {
		const uint32_t entry_form =
			EXPERT_SCALE_FORM_OF(expert_offsets[index]);
		form = is_down == (index % MOE_DISPATCH_EXPERT_MATRICES ==
				   ROUTER_DOWN) &&
				       entry_form == EXPERT_SCALE_NIBBLES ?
			       entry_form :
			       form;
	}
	return weights_end -
	       (byte_count -
		EXPERT_SCALE_SAVED_BYTES((uint64_t)shape->output_size *
						 shape->input_size,
					 form));
}

/* Every matrix of the table's first expert_count experts on a multiple of the alignment (with the form of its scales,
 * expert_scale_form.h), from the experts' first byte to the last it may begin at (the kernels' checked modules hold the
 * arena's copy to the same). */
bool router_offsets_are_valid(const char *what, const uint64_t *expert_offsets,
			      uint32_t expert_count, uint64_t weights_offset,
			      uint64_t gate_up_last_offset,
			      uint64_t down_last_offset)
{
	for (uint32_t index = 0;
	     index < expert_count * MOE_DISPATCH_EXPERT_MATRICES; index++) {
		const uint64_t entry = expert_offsets[index],
			       offset = EXPERT_SCALE_MATRIX_OFFSET(entry);
		const bool is_down = index % MOE_DISPATCH_EXPERT_MATRICES ==
				     ROUTER_DOWN;
		const uint64_t last = is_down ? down_last_offset :
						gate_up_last_offset;
		if (!EXPERT_SCALE_ENTRY_IS_NAMED(entry) ||
		    offset < weights_offset || offset > last) {
			LOG_ERROR(
				"%s: entry %" PRIu32
				" of the table, byte %" PRIu64
				", is no multiple of %d whose "
				"matrix lies wholly inside the range of the experts' matrices",
				what, index, entry,
				WEIGHT_FORMAT_MATRIX_ALIGNMENT_BYTES);
			return false;
		}
	}
	return true;
}

/* The wide select's checks and record (both preparations'); false after an error line. */
static bool wide_record_of(const struct router_wide_description *description,
			   uint64_t arena_byte_count,
			   const struct moe_dispatch_kernels *kernels,
			   struct kernel_launch *launches_out,
			   struct router_wide_arguments *record_out)
{
	static const char what[] = "the router's wide select";
	uint64_t gate_up_byte_count = 0;
	uint64_t down_byte_count = 0;
	if (!prepare_arguments_are_given(what, description, kernels,
					 launches_out) ||
	    !prepare_arguments_are_given(what, description->expert_offsets,
					 kernels, launches_out) ||
	    !prepare_kernel_is_prepared(what, kernels->wide_select,
					KERNEL_ROUTER_WIDE_SELECT) ||
	    !prepare_kernel_is_prepared(what, kernels->wide_count,
					KERNEL_ROUTER_WIDE_COUNT) ||
	    !prepare_kernel_is_prepared(what, kernels->wide_place,
					KERNEL_ROUTER_WIDE_PLACE) ||
	    !prepare_kernel_is_prepared(what, kernels->wide_jobs,
					KERNEL_ROUTER_WIDE_JOBS) ||
	    !prepare_reserved_is_zero(what, description->reserved_zero) ||
	    !router_counts_are_valid(
		    what,
		    description->row_count != 0 &&
			    description->row_count <= STEP_WIDE_MOST_ROWS,
		    STEP_WIDE_MOST_ROWS, PICKS, description->weight_format,
		    &description->gate_up_shape, &description->down_shape,
		    description->order, LINEAR_ORDER_REFERENCE,
		    description->gate_up_bytes_elsewhere, &gate_up_byte_count,
		    &down_byte_count)) {
		return false;
	}
	const uint32_t row_count = description->row_count;
	const uint32_t sort_blocks =
		(row_count + ROUTER_SORT_ROWS - 1u) / ROUTER_SORT_ROWS;
	const uint64_t rows_byte_count =
		(uint64_t)row_count * MOE_DISPATCH_ROW_BYTES;
	const uint64_t pair_count = (uint64_t)row_count * PICKS;
	const struct checked_range ranges[] = {
		{ "the step block", &description->step, STEP_BLOCK_BYTES_VALUE,
		  false },
		{ "the router scores", &description->scores, rows_byte_count,
		  false },
		{ "the bias", &description->bias, MOE_DISPATCH_ROW_BYTES,
		  false },
		{ "the expert offsets", &description->offsets,
		  MOE_DISPATCH_OFFSETS_BYTES, false },
		{ "the experts' matrices", &description->expert_weights,
		  gate_up_byte_count > down_byte_count ? gate_up_byte_count :
							 down_byte_count,
		  false },
		{ "the affinities", &description->affinities, rows_byte_count,
		  false },
		{ "the picks", &description->picks,
		  pair_count * ROUTER_PICK_BYTES, false },
		{ "the counts", &description->counts,
		  (uint64_t)sort_blocks * MOE_DISPATCH_MOST_EXPERTS *
			  sizeof(uint32_t),
		  false },
		{ "the sorted pairs", &description->pairs,
		  pair_count * WIDE_PAIR_BYTES, false },
		{ "the runs", &description->runs,
		  (uint64_t)MOE_DISPATCH_MOST_EXPERTS * WIDE_RUN_BYTES, false },
		{ "the expert tiles", &description->tiles,
		  (uint64_t)ROUTER_WIDE_TILES(row_count) *
			  WIDE_EXPERT_TILE_BYTES,
		  false },
		{ "the jobs", &description->jobs,
		  (uint64_t)ROUTER_WIDE_JOBS(row_count) * EXPERT_JOB_BYTES,
		  false },
	};
	if (!prepare_ranges_are_valid(what, ranges, COUNT_OF(ranges),
				      arena_byte_count)) {
		return false;
	}
	const uint64_t weights_end = description->expert_weights.byte_offset +
				     description->expert_weights.byte_count;
	const struct router_wide_arguments record = {
		.step_offset = description->step.byte_offset,
		.scores_offset = description->scores.byte_offset,
		.bias_offset = description->bias.byte_offset,
		.expert_offsets_offset = description->offsets.byte_offset,
		.affinities_offset = description->affinities.byte_offset,
		.picks_offset = description->picks.byte_offset,
		.counts_offset = description->counts.byte_offset,
		.pairs_offset = description->pairs.byte_offset,
		.runs_offset = description->runs.byte_offset,
		.tiles_offset = description->tiles.byte_offset,
		.jobs_offset = description->jobs.byte_offset,
		.weights_offset = description->expert_weights.byte_offset,
		.gate_up_last_offset = router_last_offset(
			description->expert_offsets, MOE_DISPATCH_MOST_EXPERTS,
			false, weights_end, &description->gate_up_shape,
			gate_up_byte_count),
		.down_last_offset = router_last_offset(
			description->expert_offsets, MOE_DISPATCH_MOST_EXPERTS,
			true, weights_end, &description->down_shape,
			down_byte_count),
		.row_count = row_count,
		.reference_order =
			description->order == LINEAR_ORDER_REFERENCE ? 1u : 0u,
	};
	*record_out = record;
	return router_offsets_are_valid(what, description->expert_offsets,
					MOE_DISPATCH_MOST_EXPERTS,
					record.weights_offset,
					record.gate_up_last_offset,
					record.down_last_offset);
}

result_status
router_wide_prepare(const struct router_wide_description *description,
		    uint64_t arena_byte_count,
		    const struct moe_dispatch_kernels *kernels,
		    struct kernel_launch *launches_out)
{
	struct router_wide_arguments record;
	if (!wide_record_of(description, arena_byte_count, kernels,
			    launches_out, &record))
		return STATUS_INVALID_ARGUMENT;
	const uint32_t row_count = description->row_count;
	const uint32_t sort_blocks =
		(row_count + ROUTER_SORT_ROWS - 1u) / ROUTER_SORT_ROWS;
	prepare_launch_fill(
		&launches_out[ROUTER_WIDE_SELECT_LAUNCH], kernels->wide_select,
		1, (row_count + LINEAR_MAXIMUM_ROWS - 1u) / LINEAR_MAXIMUM_ROWS,
		ROUTER_THREADS, 0, &record, ROUTER_WIDE_ARGUMENT_BYTES);
	prepare_launch_fill(&launches_out[ROUTER_WIDE_COUNT_LAUNCH],
			    kernels->wide_count, 1, sort_blocks,
			    ROUTER_SORT_ROWS, 0, &record,
			    ROUTER_WIDE_ARGUMENT_BYTES);
	prepare_launch_fill(&launches_out[ROUTER_WIDE_PLACE_LAUNCH],
			    kernels->wide_place, 1, sort_blocks,
			    ROUTER_SORT_ROWS, 0, &record,
			    ROUTER_WIDE_ARGUMENT_BYTES);
	prepare_launch_fill(&launches_out[ROUTER_WIDE_JOBS_LAUNCH],
			    kernels->wide_jobs, 1, 1, ROUTER_SORT_ROWS, 0,
			    &record, ROUTER_WIDE_ARGUMENT_BYTES);
	return STATUS_OK;
}

result_status
router_wide_small_prepare(const struct router_wide_description *description,
			  uint64_t arena_byte_count,
			  const struct moe_dispatch_kernels *kernels,
			  struct kernel_launch *launches_out)
{
	struct router_wide_arguments record;
	if (description == NULL || description->row_count > ROUTER_SORT_ROWS ||
	    kernels == NULL ||
	    !prepare_kernel_is_prepared("the router's small wide select",
					kernels->wide_small,
					KERNEL_ROUTER_WIDE_SMALL) ||
	    !wide_record_of(description, arena_byte_count, kernels,
			    launches_out, &record))
		return STATUS_INVALID_ARGUMENT;
	prepare_launch_fill(&launches_out[0], kernels->wide_select, 1,
			    (description->row_count + LINEAR_MAXIMUM_ROWS -
			     1u) / LINEAR_MAXIMUM_ROWS,
			    ROUTER_THREADS, 0, &record,
			    ROUTER_WIDE_ARGUMENT_BYTES);
	prepare_launch_fill(&launches_out[1], kernels->wide_small, 1, 1,
			    ROUTER_SORT_ROWS, 0, &record,
			    ROUTER_WIDE_ARGUMENT_BYTES);
	return STATUS_OK;
}

result_status
router_wide_cone_prepare(const struct linear_cone *cone,
			 struct linear_range picks, uint32_t row_count,
			 uint64_t arena_byte_count,
			 const struct moe_dispatch_kernels *kernels,
			 struct kernel_launch *launch_out)
{
	static const char what[] = "the router's prefill cone";
	if (!prepare_arguments_are_given(what, cone, kernels, launch_out) ||
	    !prepare_kernel_is_prepared(what, kernels->wide_cone,
					KERNEL_ROUTER_WIDE_CONE))
		return STATUS_INVALID_ARGUMENT;
	if (row_count == 0 || row_count > STEP_WIDE_MOST_ROWS ||
	    cone->decoder_layer > STEP_ROW_CONE_MASK) {
		LOG_ERROR("%s: %" PRIu32 " rows of at most %u, decoder layer "
			  "%" PRIu32 " of at most %u",
			  what, row_count, STEP_WIDE_MOST_ROWS,
			  cone->decoder_layer, STEP_ROW_CONE_MASK);
		return STATUS_INVALID_ARGUMENT;
	}
	const struct checked_range ranges[] = {
		{ "the picks", &picks,
		  (uint64_t)row_count * PICKS * ROUTER_PICK_BYTES, false },
		{ "the step's rows", &cone->step,
		  STEP_BLOCK_BYTES_VALUE +
			  (uint64_t)row_count * STEP_ROW_BYTES_VALUE,
		  false }
	};
	if (!prepare_ranges_are_valid(what, ranges, COUNT_OF(ranges),
				      arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	const struct router_wide_cone_arguments record = {
		.picks_offset = picks.byte_offset,
		.step_offset = cone->step.byte_offset,
		.row_count = row_count,
		.decoder_layer = cone->decoder_layer
	};
	prepare_launch_fill(launch_out, kernels->wide_cone,
			    (row_count + ROUTER_CONE_THREADS - 1u) /
				    ROUTER_CONE_THREADS,
			    1u, ROUTER_CONE_THREADS, 0, &record,
			    ROUTER_WIDE_CONE_ARGUMENT_BYTES);
	return STATUS_OK;
}
