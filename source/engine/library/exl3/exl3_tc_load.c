/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include <string.h>

#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/exl3/exl3_tc_load.h"

#define MASK_WORD_BITS 64u
#define DOWN_PROJECTION 2u
#define REPACK_LAUNCHES 2u /* gate and up; down */

/* A group's experts' rows of the table, one behind the other, on the card at the workspace */
MUST_CHECK static result_status
group_table_upload(const struct exl3_tc_repack_layer *layer, uint32_t group,
		   const struct exl3_moe_geometry *geometry,
		   const struct exl3_tc_load_site *site, uint32_t *experts_out)
{
	uint64_t mask[MOE_GROUP_MASK_WORDS];
	uint64_t(*const rows)[EXL3_TC_EXPERT_MATRICES] = site->staging;
	const uint64_t most_bytes = geometry->experts * sizeof(rows[0]);
	if (most_bytes > site->staging_byte_count ||
	    most_bytes > layer->workspace.byte_count)
		return STATUS_INVALID_ARGUMENT;
	exl3_tc_second_group(&layer->groups, mask);
	uint32_t experts = 0;
	for (uint32_t expert = 0; expert < geometry->experts; expert++)
		if ((mask[expert / MASK_WORD_BITS] >>
			     (expert % MASK_WORD_BITS) &
		     1u) == group)
			memcpy(rows[experts++], layer->matrices[expert],
			       sizeof(rows[0]));
	if (experts == 0)
		return STATUS_INVALID_ARGUMENT;
	uint64_t ticket = 0;
	const result_status status = site->backend->upload_begin(
		site->card, layer->workspace.byte_offset, site->staging,
		experts * sizeof(rows[0]), &ticket);
	*experts_out = experts;
	return status != STATUS_OK ?
		       status :
		       site->backend->upload_wait(site->card, ticket,
						  site->wait_limit_nanoseconds);
}

/* The matrices of a table of `experts` rows, all of one pair and slice */
MUST_CHECK static result_status
table_repack(uint64_t table_offset, uint32_t experts, uint32_t slice,
	     struct exl3_width_pair pair,
	     const struct exl3_moe_geometry *geometry,
	     const struct exl3_tc_load_site *site)
{
	const struct exl3_tc_stream_record records[REPACK_LAUNCHES] = {
		{ .expert_offsets_offset = table_offset,
		  .first_projection = 0u,
		  .projections = EXL3_TC_PROJECTIONS,
		  .intermediate = slice,
		  .bits_x2 = exl3_bits_x2(pair.gate_up),
		  .expert_count = experts },
		{ .expert_offsets_offset = table_offset,
		  .first_projection = DOWN_PROJECTION,
		  .projections = 1u,
		  .intermediate = slice,
		  .bits_x2 = exl3_bits_x2(pair.down),
		  .expert_count = experts }
	};
	struct kernel_launch launches[REPACK_LAUNCHES];
	result_status status = STATUS_OK;
	for (uint32_t launch = 0;
	     launch < REPACK_LAUNCHES && status == STATUS_OK; launch++)
		status = exl3_tc_lane_stream_prepare(&records[launch], geometry,
						     site->arena_byte_count,
						     site->backend, site->card,
						     &launches[launch]);
	return status != STATUS_OK ?
		       status :
		       site->backend->launch_run(site->card, launches,
						 REPACK_LAUNCHES);
}

result_status exl3_tc_layer_repack(const struct exl3_tc_repack_layer *layer,
				   const struct exl3_moe_geometry *geometry,
				   const struct exl3_tc_load_site *site)
{
	if (layer == NULL || geometry == NULL || site == NULL ||
	    !exl3_tc_groups_valid(&layer->groups, geometry->experts) ||
	    (layer->groups.grouping != EXL3_TC_ONE_GROUP &&
	     (layer->matrices == NULL || site->staging == NULL)))
		return STATUS_INVALID_ARGUMENT;
	const struct exl3_tc_groups *const groups = &layer->groups;
	if (groups->grouping == EXL3_TC_ONE_GROUP)
		return table_repack(layer->table_offset, geometry->experts,
				    layer->slice,
				    exl3_tc_group_widths(groups, 0u), geometry,
				    site);
	uint32_t repacked = 0;
	for (uint32_t group = 0; group < MOE_GROUPS; group++) {
		uint32_t experts = 0;
		result_status status = group_table_upload(
			layer, group, geometry, site, &experts);
		if (status == STATUS_OK)
			status = table_repack(
				layer->workspace.byte_offset, experts,
				exl3_tc_group_slice(groups, group,
						    layer->slice),
				exl3_tc_group_widths(groups, group), geometry,
				site);
		/* the next group's table lies where this one's does */
		if (status == STATUS_OK)
			status = site->backend->launch_wait(
				site->card, site->wait_limit_nanoseconds);
		if (status != STATUS_OK)
			return status;
		repacked += experts;
	}
	/* the groups part the layer's experts: each repacked once */
	return repacked == geometry->experts ? STATUS_OK :
					       STATUS_INVALID_ARGUMENT;
}

result_status exl3_tc_suh_compare(const uint64_t *offsets, uint32_t count,
				  uint32_t inputs,
				  const struct exl3_tc_load_site *site,
				  bool *shared_out)
{
	const uint64_t row_bytes = (uint64_t)inputs * EXL3_HALF_BYTES;
	if (count * row_bytes > site->staging_byte_count)
		return STATUS_INVALID_ARGUMENT;
	uint64_t ticket = 0;
	for (uint32_t row = 0; row < count; row++) {
		result_status status = site->backend->download_begin(
			site->card, offsets[row],
			(unsigned char *)site->staging + row * row_bytes,
			row_bytes, &ticket);
		if (status == STATUS_OK &&
		    ((row + 1u) % BACKEND_MAXIMUM_UPLOADS_IN_FLIGHT == 0 ||
		     row + 1u == count))
			status = site->backend->upload_wait(
				site->card, ticket,
				site->wait_limit_nanoseconds);
		if (status != STATUS_OK)
			return status;
	}
	*shared_out = exl3_tc_suh_rows_shared(site->staging, count, inputs);
	return STATUS_OK;
}
