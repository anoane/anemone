/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* session_ranges: a session's ranges against the arenas of a plan (session_ranges.h) */
#include "support/session_ranges.h"

#include <inttypes.h>
#include <stdio.h>

bool test_session_growth_is_listed(const char *title,
				   const struct session_range *ranges,
				   uint32_t range_count,
				   const struct test_session_arenas *arenas)
{
	const uint64_t added = arenas->sessions[1] - arenas->sessions[0];
	const uint64_t growth = arenas->bytes[1] - arenas->bytes[0];
	uint64_t listed = 0, slack = 0;
	for (uint32_t index = 0; index < range_count; index++) {
		listed += added * ranges[index].session_stride;
		slack += ranges[index].session_stride % arenas->alignment != 0 ?
				 arenas->alignment :
				 0u;
	}
	const uint64_t apart = growth > listed ? growth - listed :
						 listed - growth;
	if (arenas->bytes[1] >= arenas->bytes[0] && apart <= slack)
		return true;
	if (title == NULL)
		return false;
	(void)fprintf(stderr,
		      "%s: %" PRIu64 " sessions more take %" PRIu64
		      " bytes, their %" PRIu32 " ranges %" PRIu64
		      " (at most %" PRIu64 " apart by alignment)\n",
		      title, added, growth, range_count, listed, slack);
	return false;
}

bool test_session_ranges_are_apart(const char *title,
				   const struct session_range *ranges,
				   uint32_t range_count,
				   const struct test_session_arenas *arenas)
{
	const uint64_t sessions = arenas->sessions[1];
	for (uint32_t index = 0; index < range_count; index++) {
		const struct session_range *const range = &ranges[index];
		const uint64_t end =
			range->offset + sessions * range->session_stride;
		bool holds = range->unit_count * range->unit_bytes <=
				     range->session_stride &&
			     range->offset < end && end <= arenas->bytes[1];
		for (uint32_t other = 0; holds && other < index; other++)
			holds = end <= ranges[other].offset ||
				ranges[other].offset +
						sessions *
							ranges[other]
								.session_stride <=
					range->offset;
		if (!holds) {
			(void)fprintf(
				stderr,
				"%s: range %" PRIu32 " (identity %" PRIu32
				") of %" PRIu64
				" bytes a session shares bytes with one before it, or leaves its stride or the arena\n",
				title, index, range->identity,
				range->session_stride);
			return false;
		}
	}
	return true;
}
