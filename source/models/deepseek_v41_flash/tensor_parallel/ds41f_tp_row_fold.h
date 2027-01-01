/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* One owner reads a contiguous row range in each worker's BF16 return plane. */
#ifndef DS41F_TP_ROW_FOLD_H
#define DS41F_TP_ROW_FOLD_H

#include <stdint.h>
#include "ds41f_tp_row_front.h"

#define DS41F_ROW_TILES_ENTRY "ds41f_row_tiles"
#define DS41F_ROW_TILE_THREADS 128u
/* Offsets are already relative to the selected slot. On refresh the
 * source is the corresponding peer's share, on save both ends local. */
struct ds41f_row_tiles_arguments {
	uint64_t dense, peers, share[DS41F_ROW_OWNERS];
	uint32_t first_tile, rank, refresh, reserved;
};

#define DS41F_ROW_FOLD_MODULE "ds41f_tp_row_fold"
#define DS41F_ROW_FOLD_ENTRY "ds41f_row_fold"
#define DS41F_ROW_FOLD_THREADS 256u
#define DS41F_ROW_PAIR 2u

struct ds41f_row_fold_arguments {
	uint64_t parts, stride, output;
};
#endif
