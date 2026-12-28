/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_span_names.h: the kernel whose place a span form of the index scan takes (--index_span_kernels,
 * ds41f_index_scan_records.h), by name: the span form has its record, its grid and its bytes, so a test that follows
 * a program's launches by their kernels takes either for the other; and which launches of a program without them a
 * span form takes. Test support: no part of the engine.
 */
#ifndef DS41F_SPAN_NAMES_H
#define DS41F_SPAN_NAMES_H

#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include "engine/backend/backend_seam.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_scan.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_scan_records.h"

struct ds41f_test_span_name {
	const char *span, *usual;
};

/* The usual kernel's name for a span form's; any other name as it is. */
static inline const char *ds41f_test_usual_name(const char *name)
{
	static const struct ds41f_test_span_name names[] = {
		{ DS41F_KERNEL_INDEX_SPAN_SCAN, DS41F_KERNEL_INDEX_SCAN },
		{ DS41F_KERNEL_INDEX_SPAN_HISTOGRAM_HIGH,
		  DS41F_KERNEL_INDEX_SPLIT_HISTOGRAM_HIGH },
		{ DS41F_KERNEL_INDEX_SPAN_HISTOGRAM_LOW,
		  DS41F_KERNEL_INDEX_SPLIT_HISTOGRAM_LOW },
		{ DS41F_KERNEL_INDEX_SPAN_OUTPUT,
		  DS41F_KERNEL_INDEX_SPLIT_OUTPUT }
	};
	for (size_t at = 0; at < sizeof(names) / sizeof(names[0]); at++)
		if (strcmp(name, names[at].span) == 0)
			return names[at].usual;
	return name;
}

/* Whether a span form takes the place of launch, of the kernel name: a scan over 32 rows and more at ratio 2 (its
 * shared memory then the form's), or a histogram or the output over them. */
static inline bool ds41f_test_takes_span_form(const char *name,
					      struct kernel_launch *launch)
{
	struct ds41f_index_scan_arguments_record scan;
	struct ds41f_index_split_arguments split;
	memcpy(&scan, launch->argument, sizeof(scan));
	memcpy(&split, launch->argument, sizeof(split));
	if (strcmp(name, DS41F_KERNEL_INDEX_SCAN) == 0 &&
	    scan.row_count >= DS41F_INDEX_SPAN_LEAST_ROWS &&
	    scan.ratio == DS41F_POOLED_RATIO) {
		launch->dynamic_shared_byte_count =
			DS41F_INDEX_SPAN_SHARED_BYTES;
		return true;
	}
	return (strcmp(name, DS41F_KERNEL_INDEX_SPLIT_HISTOGRAM_HIGH) == 0 ||
		strcmp(name, DS41F_KERNEL_INDEX_SPLIT_HISTOGRAM_LOW) == 0 ||
		strcmp(name, DS41F_KERNEL_INDEX_SPLIT_OUTPUT) == 0) &&
	       launch->grid[0] >= DS41F_INDEX_SPAN_LEAST_ROWS &&
	       split.ratio == DS41F_POOLED_RATIO;
}

#endif
