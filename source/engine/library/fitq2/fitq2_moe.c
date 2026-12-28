/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* fitq2_moe.c: the launches of a FITQ 2.0 layer's routed experts (fitq2_moe.h). */
#include "fitq2_moe.h"

#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>

#include "common/refusal.h"
#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/library/block_scaled_linear/linear.h"
#include "engine/library/fitq2/fitq2_chunk.h"
#include "engine/library/fitq2/fitq2_math.h"
#include "engine/library/fitq2/fitq2_step.h"
#include "engine/library/moe/moe_dispatch_records.h"
#include "engine/library/prepare_checks.h"

#define MOST_RANGES 7u
#define HALF_BYTES 2u
#define PLAIN_LAUNCHES 4u
#define DOWN_LAUNCH 2u /* of them */
#define WARP 32u
/* the kernels' own numbers (kernel_fitq2_moe.cuh) */
#define ROW_WARP_BLOCKS 4u
#define PLAIN_ROWS 4u
#define PLAIN_THREADS 256u
#define COMBINE_THREADS 128u
#define MOST_GRID_ROWS 65535u
/* over what a norm's rows can be: their rounding to bfloat16 and the transform's sums */
#define BOUND_MARGIN (1.0 + 1.0 / 128.0)

static struct fitq2_moe_sizes
sizes_of(const struct fitq2_moe_geometry *geometry, uint32_t rows,
	 uint32_t intermediate)
{
	return (struct fitq2_moe_sizes){ rows, geometry->routes_per_row,
					 geometry->hidden, intermediate };
}

uint64_t
fitq2_moe_workspace_byte_count(const struct fitq2_moe_geometry *geometry,
			       uint32_t rows, uint32_t intermediate)
{
	const struct fitq2_moe_sizes sizes =
		sizes_of(geometry, rows, intermediate);
	return fitq2_moe_workspace_bytes(&sizes);
}

float fitq2_moe_step_floor(const float *weights, uint32_t hidden)
{
	double largest = 0.0;
	for (uint32_t first = 0; first < hidden; first += FITQ2_BLOCK) {
		double squares = 0.0;
		for (uint32_t at = first;
		     at < hidden && at < first + FITQ2_BLOCK; at++)
			squares += (double)weights[at] * (double)weights[at];
		if (!isfinite(squares))
			return 0.0f;
		largest = fmax(largest, squares);
	}
	return largest > 0.0 ? fitq2_step_floor((float)(sqrt(largest * hidden) *
							BOUND_MARGIN)) :
			       0.0f;
}

static bool floor_is_valid(float floor)
{
	return isnormal(floor) && floor > 0.0f &&
	       (fitq2_bits_of(floor) & FITQ2_FRACTION_FIELD) == 0;
}

static bool slice_is_known(const struct fitq2_moe_geometry *geometry,
			   uint32_t intermediate)
{
	bool is_known = false;
	for (uint32_t slice = 0; slice < FITQ2_MOE_MOST_SLICES; slice++)
		is_known = is_known ||
			   (intermediate != 0 &&
			    geometry->slices[slice] == intermediate);
	return is_known;
}

static bool codes_are_known(uint32_t codes)
{
	return codes != 0 && codes >> FITQ2_CODES <= 1u;
}

/* The description's counts and ranges, or false behind an error line */
static bool description_is_valid(const char *what,
				 const struct fitq2_moe_description *given,
				 const struct fitq2_moe_geometry *geometry,
				 uint64_t arena_byte_count)
{
	const bool is_step = given->jobs.byte_count != 0,
		   is_shared = given->shared.byte_count != 0;
	const uint32_t most = is_step ? geometry->most_step_rows :
					geometry->most_rows;
	if (given->row_count == 0 || given->row_count > most ||
	    !slice_is_known(geometry, given->intermediate) ||
	    !codes_are_known(given->gate_up_codes) ||
	    !codes_are_known(given->down_codes) ||
	    !(given->activation_limit >= 0.0f) ||
	    !floor_is_valid(given->step_floor)) {
		REFUSED("%s: %" PRIu32 " rows of at most %" PRIu32
			", experts' inner slice %" PRIu32 ", codes %" PRIx32
			" and %" PRIx32 ", limit %g, least step %g",
			what, given->row_count, most, given->intermediate,
			given->gate_up_codes, given->down_codes,
			(double)given->activation_limit,
			(double)given->step_floor);
		return false;
	}
	const uint64_t rows = given->row_count,
		       places = rows * geometry->routes_per_row,
		       values = rows * geometry->hidden;
	const struct checked_range common[] = {
		{ "the hidden rows", &given->hidden, values * HALF_BYTES,
		  false },
		{ "the layer's input signs", &given->input_signs,
		  (uint64_t)geometry->hidden * HALF_BYTES, false },
		{ "the workspace", &given->workspace,
		  fitq2_moe_workspace_byte_count(geometry, given->row_count,
						 given->intermediate),
		  false },
		{ is_shared ? "the shared expert's rows" : "the row sums",
		  is_shared ? &given->shared : &given->output,
		  values * (is_shared ? HALF_BYTES : sizeof(float)), false }
	};
	struct checked_range ranges[MOST_RANGES];
	uint32_t count = 0;
	for (; count < sizeof(common) / sizeof(common[0]); count++)
		ranges[count] = common[count];
	if (is_step) {
		ranges[count++] = (struct checked_range){
			"the jobs", &given->jobs,
			linear_jobs_byte_count((uint32_t)places), false
		};
	} else {
		ranges[count++] = (struct checked_range){
			"the sorted pairs", &given->pairs,
			places * sizeof(struct wide_pair), false
		};
		ranges[count++] = (struct checked_range){
			"the expert tiles", &given->tiles,
			(uint64_t)ROUTER_WIDE_TILES(given->row_count) *
				sizeof(struct wide_expert_tile),
			false
		};
	}
	if (given->scratch.byte_count != 0)
		ranges[count++] = (struct checked_range){
			"the step's scratch", &given->scratch,
			(uint64_t)FITQ2_MOE_SCRATCH_PLACES * geometry->hidden *
				sizeof(int64_t),
			false
		};
	return prepare_ranges_are_valid(what, ranges, count, arena_byte_count);
}

result_status fitq2_moe_prepare(
	const struct fitq2_moe_description *description,
	const struct fitq2_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[FITQ2_MOE_LAUNCHES],
	uint32_t *launch_count_out)
{
	static const char what[] = "FITQ 2.0's routed experts";
	if (!prepare_arguments_are_given(what, description, backend,
					 launches_out) ||
	    geometry == NULL || card == NULL || launch_count_out == NULL ||
	    backend->kernel_prepare == NULL ||
	    !description_is_valid(what, description, geometry,
				  arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	const struct fitq2_moe_sizes sizes = sizes_of(
		geometry, description->row_count, description->intermediate);
	const uint64_t workspace = description->workspace.byte_offset;
	const bool is_step = description->jobs.byte_count != 0,
		   is_shared = description->shared.byte_count != 0;
	const uint32_t tiles =
		is_step ? description->row_count * geometry->routes_per_row :
			  ROUTER_WIDE_TILES(description->row_count);
	struct fitq2_moe_record record = {
		.jobs_offset = is_step ? description->jobs.byte_offset :
					 FITQ2_MOE_NOWHERE,
		.tiles_offset = is_step ? workspace + fitq2_moe_part_offset(
							      FITQ2_PART_TILES,
							      &sizes) :
					  description->tiles.byte_offset,
		.pairs_offset = is_step ? workspace + fitq2_moe_part_offset(
							      FITQ2_PART_PAIRS,
							      &sizes) :
					  description->pairs.byte_offset,
		.hidden_offset = description->hidden.byte_offset,
		.input_signs_offset = description->input_signs.byte_offset,
		.workspace_offset = workspace,
		.output_offset = is_shared ? 0u :
					     description->output.byte_offset,
		.shared_offset = is_shared ? description->shared.byte_offset :
					     0u,
		.scratch_offset = description->scratch.byte_count != 0 ?
					  description->scratch.byte_offset :
					  FITQ2_MOE_NOWHERE,
		.row_count = description->row_count,
		.tile_count = tiles,
		.intermediate = description->intermediate,
		.shared_sum = is_shared ? 1u : 0u,
		.activation_limit = description->activation_limit,
		.step_floor = description->step_floor
	};
	*launch_count_out = 0;
	if (!description->is_plain &&
	    (!is_step || description->row_count > FITQ2_MOE_FEW_ROWS))
		return fitq2_chunk_prepare(description, geometry, &record,
					   backend, card, launches_out,
					   launch_count_out);
	if (!description->is_plain &&
	    fitq2_step_takes(description, geometry->routes_per_row)) {
		const result_status status = fitq2_step_prepare(
			description, geometry, &record, backend, card,
			launches_out, launch_count_out);
		if (status != STATUS_OK || *launch_count_out != 0)
			return status;
	}
	/* a step's tile holds a row once: no more rows than the call's */
	const uint32_t tile_rows = is_step && description->row_count <
							   WIDE_TILE_PAIRS ?
					   description->row_count :
					   WIDE_TILE_PAIRS;
	const uint32_t blocks = geometry->hidden / FITQ2_BLOCK,
		       row_groups = (tile_rows + PLAIN_ROWS - 1u) / PLAIN_ROWS;
	const struct {
		const char *name;
		uint32_t columns, rows, threads;
	} launches[PLAIN_LAUNCHES] = {
		{ "fitq2_moe_operands", 1u + description->row_count, 1u,
		  blocks / ROW_WARP_BLOCKS * WARP },
		{ "fitq2_moe_products", description->intermediate / FITQ2_BLOCK,
		  tiles * row_groups, PLAIN_THREADS },
		{ "fitq2_moe_products", blocks, tiles * row_groups,
		  PLAIN_THREADS },
		{ "fitq2_moe_combine",
		  (description->row_count * blocks + COMBINE_THREADS / WARP -
		   1u) / (COMBINE_THREADS / WARP),
		  1u, COMBINE_THREADS }
	};
	uint32_t kernels[PLAIN_LAUNCHES];
	for (uint32_t launch = 0; launch < PLAIN_LAUNCHES; launch++) {
		kernels[launch] = BACKEND_NO_KERNEL;
		const result_status status = backend->kernel_prepare(
			card, geometry->module, launches[launch].name,
			sizeof(record), &kernels[launch]);
		if (status != STATUS_OK)
			return status;
		if (!prepare_kernel_is_prepared(what, kernels[launch],
						launches[launch].name) ||
		    launches[launch].rows > MOST_GRID_ROWS)
			return STATUS_INVALID_ARGUMENT;
	}
	for (uint32_t launch = 0; launch < PLAIN_LAUNCHES; launch++) {
		record.pass = launch == DOWN_LAUNCH ? FITQ2_MOE_DOWN :
						      FITQ2_MOE_GATE_UP;
		prepare_launch_fill(&launches_out[launch], kernels[launch],
				    launches[launch].columns,
				    launches[launch].rows,
				    launches[launch].threads, 0, &record,
				    sizeof(record));
	}
	*launch_count_out = PLAIN_LAUNCHES;
	return STATUS_OK;
}
