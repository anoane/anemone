/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_program_fit.h: whether every launch of a program prepared on the host memory backend is one its card would take
 * (support/kernel_limits.h) and, of FITQ 2.0's kernels, covers exactly the work its record names
 * (engine/library/fitq2/fitq2_launch_cover.h). Test support: no part of the engine.
 */
#ifndef DS41F_PROGRAM_FIT_H
#define DS41F_PROGRAM_FIT_H

#include <stdbool.h>

#include "engine/program/program_records.h"

/* False behind a line of the first launch that is not, which begins with what */
bool ds41f_test_program_fits(const char *what,
			     const struct execution_program *program);

#endif
