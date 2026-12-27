/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_tc_load: what a load does to a layer's expert matrices on a card, behind the arena's fill and before the first
 * program: the trellis words repacked to the lane stream, and the gate and up suh compared. One layer on one card; the
 * caller walks its layers and cards and knows where they lie. Nothing of a model.
 */
#ifndef ENGINE_LIBRARY_EXL3_TC_LOAD_H
#define ENGINE_LIBRARY_EXL3_TC_LOAD_H

#include <stdbool.h>
#include <stdint.h>

#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/library/exl3/exl3_tc.h"
#include "engine/library/exl3/exl3_tc_groups.h"
#include "engine/program/arena_range.h"

#define EXL3_TC_EXPERT_MATRICES 3u /* gate, up, down */

/* The card a step runs on, and the staging block its copies pass through */
struct exl3_tc_load_site {
	const struct backend_operations *backend;
	struct device_card *card;
	uint64_t arena_byte_count, wait_limit_nanoseconds;
	void *staging;
	uint64_t staging_byte_count;
};
struct exl3_tc_repack_layer {
	/* each expert's gate, up and down matrix on the card, and the same table there */
	const uint64_t (*matrices)[EXL3_TC_EXPERT_MATRICES];
	uint64_t table_offset;
	struct exl3_tc_groups groups;
	uint32_t slice; /* the matrices' columns where no slice groups part the layer */
	struct linear_range
		workspace; /* of the card, free at a load: a group's part of the table */
};
/* Every expert's matrices repacked in place to the lane stream (exl3_tc_lane_stream_prepare), gate and up, then down;
 * a grouped layer's a group at a time, at the group's widths and slice. Once a load: a second pass scrambles them. The
 * last launches may still run: the caller waits for the card. The layer has the geometry's experts. Groups that
 * exl3_tc_groups_valid refuses are refused before anything is copied or run. */
MUST_CHECK result_status
exl3_tc_layer_repack(const struct exl3_tc_repack_layer *layer,
		     const struct exl3_moe_geometry *geometry,
		     const struct exl3_tc_load_site *site);
/* Whether the FP16 suh[inputs] at each of count offsets of the card hold the same bytes (exl3_tc_suh_rows_shared),
 * read back over the staging block, which has room for all of them */
MUST_CHECK result_status
exl3_tc_suh_compare(const uint64_t *offsets, uint32_t count, uint32_t inputs,
		    const struct exl3_tc_load_site *site, bool *shared_out);

#endif
