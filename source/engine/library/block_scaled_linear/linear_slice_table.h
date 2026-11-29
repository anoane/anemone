/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * linear_slice_table.h: the measured slice table: the default slice counts by kernel family, shape and card class, and
 * the relaxed decode counts fixed by shape.
 */
#ifndef LINEAR_SLICE_TABLE_H
#define LINEAR_SLICE_TABLE_H

#include <stdint.h>

#include "engine/program/numerics.h"
#include "linear.h"

/* The default slice counts: a row per kernel family, shape and class of card, a count per profile. From batches i01
 * and i04; the experts from the sweep of 25 October 2026: on class 80 one slice, a warp's own chain (gate/up 136 ->
 * 84 us at a row, 1,019 -> 693 at 8; down 67 -> 48 and 488 -> 295); on class 120, with its whole-number groups,
 * gate/up 2 (131 us at a row, 1,020 at 8). Every other row confirmed by it.
 * A trunk row then gives a wide launch (linear_default_wide_form) its count (0: the profile's) and form: the
 * fastest of the trunk wide card test at 1,024 rows after a flush of the L2 (26 October 2026, wide_wiring_v1's
 * CARD_TIMES.txt; counts other than the default measured for attn.wq_a with attn.wkv and attn.wo_a alone). Thin
 * launches of 8 rows -> the form, us: class 80 (cards 1 to 4) wq_a+wkv 2,167-2,239 -> 486-525 (16 slices a block a
 * group: 1,330-1,347), wq_b 4,157-4,237 -> 2,463-2,838, the indexer 1,144-1,223 -> 675-713, wo_b 5,791-6,058 ->
 * 4,687-4,836, engram.wkv 18,458-20,087 -> 10,461-10,908, shared gate/up 2,863-3,092 -> 2,389-2,514, down
 * 1,820-2,010 -> 1,123-1,198, wo_a 5,641-5,863 -> 3,682-3,762 (4 slices: 5,061-5,238); class 120 wq_a+wkv 14,908 ->
 * 5,067 (8 slices: 5,221), wo_a 27,778 -> 19,009 (8: 21,207), wq_b 25,234 -> 28,376 (its thin launches are faster at
 * 1,024 rows, the wide at 100), the others 8 to 54 % below thin; class 120 native wo_a 1,533 -> 1,269 a block a tile
 * (a group: 1,419), the others 8 to 65 % below thin, a block a group. The draft's mtp.0.main_proj (26 October 2026,
 * dspark_parts_v1 K8, under the shared timing lock, production serving beside it): engine_linear_timing_probe on cold
 * weights, us at 1 / 8 rows, class 120 native 1 slice 119.9 / 120.8, 2: 68.8 / 70.1, 4: 56.1 / 56.5, 8: 54.4 / 54.7,
 * 16: 54.3 / 54.6; class 80 4 slices 78.8 / 93.2, 8: 85.0 / 103.4, 16: 78.8 / 101.4 (a second run the same order);
 * the trunk wide card test on class 80 at 1,024 rows: thin 11,756 -> 4,510 interleaved in one slice (4 slices a
 * group: 13,213). Its class 120 native wide form is not measured yet (the test's arena did not fit beside production
 * on the PRO): a block a group, the form every native shape of quantized rows measured fastest. */
enum { LINEAR_PROFILE_COUNT = LINEAR_PROFILE_SPEED + 1 };
struct linear_slice_default {
	enum linear_family_code family;
	uint32_t output_size;
	uint32_t input_size;
	uint32_t arithmetic_class;
	uint32_t slice_counts[LINEAR_PROFILE_COUNT];
	uint32_t wide_slice_count; /* of a wide trunk launch; 0: the profile's count */
	enum linear_wide_form wide_form;
};

/* The relaxed decode count is fixed by shape (26 October trunk card report), so rows 1 through 8 have one order.
 * Most match the class-80 thin count. The indexer and engram take four slices instead of eight and one. */
#define LINEAR_RELAXED_INDEXER_OUTPUTS 4096u
#define LINEAR_RELAXED_ENGRAM_OUTPUTS 25600u
#define LINEAR_RELAXED_FOUR_SLICES 4u
#define LINEAR_SLICE_DEFAULT_COUNT 35u /* the table's rows */
extern const struct linear_slice_default
	linear_slice_defaults[LINEAR_SLICE_DEFAULT_COUNT];

#endif
