/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_index_share.h: the selection of an index layer whose key tiles four cards hold in turn
 * (--tp_index_key_shares, ds41f_index_share_records.h): behind a card's own scan (ds41f_index_scan.h, key_share) the
 * launch that packs its rows' picks, and, once every card's lie in this one's arena, the launch that merges them into
 * the selection of the whole pool, bit for bit. The exchange between the two is the caller's.
 *
 * Contract: as ds41f_index_scan.h's: every range is checked against what a launch touches and the arena before anything
 * is written; a refusal names itself in one line.
 */
#ifndef DS41F_INDEX_SHARE_H
#define DS41F_INDEX_SHARE_H

#include <stdint.h>

#include "common/status.h"
#include "ds41f_index_scan.h"
#include "ds41f_index_share_records.h"
#include "engine/backend/backend_seam.h"
#include "engine/program/arena_range.h"

/* picks, merge and ring into kernels, which ds41f_index_scan_kernels_prepare leaves BACKEND_NO_KERNEL. */
MUST_CHECK result_status ds41f_index_share_kernels_prepare(
	const struct backend_operations *backend, struct device_card *card,
	uint32_t arithmetic_class, struct ds41f_index_scan_kernels *kernels);

/* The rows of one scan (ds41f_index_scan_description with the card's key_share) and every card's picks of them. */
struct ds41f_index_share_description {
	struct linear_range
		step; /* read: the step block and its rows up to row_count behind step_row_first */
	struct linear_range
		scores; /* read by PICKS alone: the scan's, FP16 [row_count][held entries] */
	struct linear_range
		selection; /* int32 [row_count][512]: the scan's, places of the card's entries, which PICKS
					* reads and MERGE writes the whole pool's over */
	struct linear_range
		picks; /* the cards' picks: share s's rows from s share_stride on */
	uint64_t share_stride; /* row_count DS41F_INDEX_PICKS_ROW_BYTES or more */
	uint32_t context_token_limit;
	uint32_t ratio;
	uint32_t key_share; /* the card's, + 1 */
	uint32_t row_count;
	uint32_t step_row_first; /* the step row of row 0 */
};
/* The card's picks into its own share's rows; the selection from every share's. */
MUST_CHECK result_status ds41f_index_picks_prepare(
	const struct ds41f_index_share_description *description,
	uint64_t arena_byte_count,
	const struct ds41f_index_scan_kernels *kernels,
	struct kernel_launch *launch_out);
MUST_CHECK result_status ds41f_index_merge_prepare(
	const struct ds41f_index_share_description *description,
	uint64_t arena_byte_count,
	const struct ds41f_index_scan_kernels *kernels,
	struct kernel_launch *launch_out);

#endif
