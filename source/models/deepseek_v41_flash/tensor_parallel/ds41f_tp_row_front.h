/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* A front: consecutive rows of one prompt through the lower layers at once, each half in four pieces of 1,024 rows, a
 * piece to every card, its owner. Rank r owns the rows from 1,024 * r on and, in a whole front, those from
 * 4,096 + 1,024 * r on. */
#ifndef DS41F_TP_ROW_FRONT_H
#define DS41F_TP_ROW_FRONT_H

#include "engine/program/step_records.h"

#define DS41F_ROW_OWNERS 4u
#define DS41F_ROW_SLAB \
	8u /* rows after which the ring's order of addition repeats */
#define DS41F_ROW_SHORT_ROWS     \
	(LINEAR_WIDE_MOST_ROWS * \
	 DS41F_ROW_OWNERS) /* one half, from a multiple of itself on */
#define DS41F_ROW_FRONT_ROWS \
	(2u * DS41F_ROW_SHORT_ROWS) /* both halves, likewise */
/* One half from any position but 0. Its last granule is scratch: the step behind it computes those rows. */
#define DS41F_ROW_MOVED_ROWS (DS41F_ROW_SHORT_ROWS - STEP_FULL_GRANULE_ROWS)

#endif
