/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_launch_cover.h: whether a launch of FITQ 2.0's kernels covers exactly the work its record names. A grid of too
 * few blocks leaves outputs unwritten and one of too many writes beside them, and no card says so. Test support: no
 * part of the engine.
 *
 * Contract:
 *   - Each kernel's share of the work, that of a block of its grid, is written down here once more, from the kernels'
 *     own contracts and not from the code that prepares the launches: so many outputs by so many blocks of inputs, or
 *     so many rows; one tile, or a run of rows; the threads of its block.
 *   - test_fitq2_launch_covers: true for a function that is none of FITQ 2.0's, and for one whose grid has as many
 *     blocks each way as the record's outputs, inputs, rows and tiles take, no fewer and no more, of the kernel's
 *     threads. hidden: the width of the routed experts' rows. A step's down by rows may have one grid row more, for the
 *     rows without a job; a table's record counts no rows, so its threads alone are looked at. Else false behind a
 *     line; a FITQ 2.0 function that is not known here is refused.
 */
#ifndef TEST_FITQ2_LAUNCH_COVER_H
#define TEST_FITQ2_LAUNCH_COVER_H

#include <stdbool.h>
#include <stdint.h>

#include "engine/backend/backend_seam.h"

bool test_fitq2_launch_covers(const char *function_name,
			      const struct kernel_launch *launch,
			      uint32_t hidden);

#endif
