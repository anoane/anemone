/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_program_fit.h: whether every launch of a program prepared on the host memory backend is one its card would take
 * (support/kernel_limits.h) and, of FITQ 2.0's kernels, covers exactly the work its record names
 * (engine/library/fitq2/fitq2_launch_cover.h); and what a map's own n-gram tables change of one. Test support: no part
 * of the engine.
 */
#ifndef DS41F_PROGRAM_FIT_H
#define DS41F_PROGRAM_FIT_H

#include <stdbool.h>

#include "engine/program/program_records.h"

/* False behind a line of the first launch that is not, which begins with what */
bool ds41f_test_program_fits(const char *what,
			     const struct execution_program *program);
/* Whether coded, the program of a plan whose n-gram tables are DS41F_TEST_FITQ2_TABLES' (ds41f_test_pack.h), is
 * original, that of DS41F_TEST_FITQ2_ORIGINAL_TABLES' plan on the same cards, but for the launches that make a
 * table's rows into values: those are fitq2_table.h's, from and to the same places, by the code and each layer's unit,
 * two or more in all. False behind a line that begins with what */
bool ds41f_test_tables_alone_differ(const char *what,
				    const struct execution_program *original,
				    const struct execution_program *coded);

#endif
