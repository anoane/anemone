/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The caller's copies of an exchange (tp_exchange.h): their order, places and branches, and what is refused. No
 * backend. */
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "engine/backend/copy_records.h"
#include "engine/library/tensor_parallel/tp_exchange.h"

#define TEST_RANKS 4u
#define TEST_RANGES 2u
#define TEST_CAPACITY (TEST_RANKS * TEST_RANGES)
#define TEST_PEER_TABLE 8192u
#define TEST_SOURCE 65536u
#define TEST_DESTINATION 1048576u
#define TEST_RANGE_STEP 16384u /* between two ranges' places */
#define TEST_RANK_STEP 1024u /* between two ranks' */
#define TEST_BYTES \
	256u /* the first range's to rank 0, one more a rank and range */
#define TEST_SENTINEL_BYTE 0x5A
#define TEST_WIDE_RANKS 8u /* more than a graph's side runs and its main one */

static unsigned failures, copies_read, refused;

static void expect(bool value, const char *message)
{
	if (!value) {
		(void)fprintf(stderr, "FAILED: %s\n", message);
		failures++;
	}
}

static struct ordered_push_arguments arguments_of(uint32_t rank)
{
	return (struct ordered_push_arguments){ .peer_table_offset =
							TEST_PEER_TABLE,
						.rank_count = TEST_RANKS,
						.rank = rank };
}

/* Both ranges to every rank, the masks' bits left out (bit rank + TEST_RANKS x range). */
static void ranges_make(struct tp_exchange_range ranges[TEST_RANGES],
			uint32_t left_out)
{
	memset(ranges, 0, TEST_RANGES * sizeof(ranges[0]));
	for (uint32_t range = 0; range < TEST_RANGES; range++)
		for (uint32_t rank = 0; rank < TEST_RANKS; rank++) {
			const uint32_t place =
				range * TEST_RANGE_STEP + rank * TEST_RANK_STEP;
			const uint32_t bit = range * TEST_RANKS + rank;
			ranges[range].source[rank] = TEST_SOURCE + place;
			ranges[range].destination[rank] =
				TEST_DESTINATION + place;
			ranges[range].byte_count[rank] =
				(left_out >> bit & 1u) != 0 ? 0u :
							      TEST_BYTES + bit;
		}
}

static uint32_t branch_expected(uint32_t index, uint32_t count, bool is_forked)
{
	if (!is_forked || count == 1u)
		return LAUNCH_CHAIN;
	if (index + 1u == count)
		return LAUNCH_RESUME;
	return index == 0 ? LAUNCH_SIDE : LAUNCH_SIDE_MORE;
}

/* The copies of one rank and one set of left out entries against the order the header names. */
static void copies_checked(uint32_t rank, uint32_t left_out, bool is_forked)
{
	const struct ordered_push_arguments arguments = arguments_of(rank);
	struct tp_exchange_range ranges[TEST_RANGES];
	struct kernel_launch launches[TEST_CAPACITY];
	uint32_t count = 0, expected = 0, at = 0;
	ranges_make(ranges, left_out);
	for (uint32_t bit = 0; bit < TEST_CAPACITY; bit++)
		expected += (left_out >> bit & 1u) == 0 ? 1u : 0u;
	const result_status status = tp_exchange_copies_prepare(
		&arguments, ranges, TEST_RANGES, is_forked, TEST_CAPACITY,
		launches, &count);
	if (is_forked && expected > LAUNCH_MOST_SIDE_RUNS + 1u) {
		expect(status == STATUS_INVALID_ARGUMENT && count == 0,
		       "more forked copies than a graph's runs are refused");
		refused++;
		return;
	}
	expect(status == STATUS_OK && count == expected,
	       "a launch for every entry of 1 byte or more");
	for (uint32_t step = 1; step <= TEST_RANKS && status == STATUS_OK;
	     step++) {
		const uint32_t to = (rank + step) % TEST_RANKS;
		for (uint32_t range = 0; range < TEST_RANGES; range++) {
			if (ranges[range].byte_count[to] == 0)
				continue;
			struct exchange_copy_arguments copy;
			const struct kernel_launch *const launch =
				&launches[at];
			memcpy(&copy, launch->argument, sizeof(copy));
			const uint64_t word =
				to == rank ?
					EXCHANGE_OWN_ARENA :
					TEST_PEER_TABLE +
						to * sizeof(struct ordered_collective_peer) +
						offsetof(
							struct ordered_collective_peer,
							arena_address);
			expect(launch->kernel == BACKEND_COPY &&
				       launch->argument_byte_count ==
					       sizeof(copy) &&
				       launch->branch ==
					       branch_expected(at, count,
							       is_forked),
			       "a copy's launch and its branch");
			expect(copy.source.address_word_offset ==
					       EXCHANGE_OWN_ARENA &&
				       copy.source.offset ==
					       ranges[range].source[to] &&
				       copy.destination.address_word_offset ==
					       word &&
				       copy.destination.offset ==
					       ranges[range].destination[to] &&
				       copy.byte_count ==
					       ranges[range].byte_count[to],
			       "a copy's places and bytes");
			at++;
			copies_read++;
		}
	}
}

static void refuses(const struct ordered_push_arguments *arguments,
		    uint32_t capacity, bool is_forked)
{
	struct tp_exchange_range ranges[TEST_RANGES];
	struct kernel_launch launches[TEST_CAPACITY], before[TEST_CAPACITY];
	uint32_t count = TEST_SENTINEL_BYTE;
	ranges_make(ranges, 0);
	for (uint32_t rank = TEST_RANKS; rank < TEST_WIDE_RANKS; rank++)
		ranges[0].byte_count[rank] = TEST_BYTES;
	memset(launches, TEST_SENTINEL_BYTE, sizeof(launches));
	memcpy(before, launches, sizeof(before));
	expect(tp_exchange_copies_prepare(arguments, ranges, 1u, is_forked,
					  capacity, launches,
					  &count) == STATUS_INVALID_ARGUMENT &&
		       count == TEST_SENTINEL_BYTE &&
		       memcmp(launches, before, sizeof(before)) == 0,
	       "a refused exchange leaves every launch and the count as they were");
	refused++;
}

int main(void)
{
	for (uint32_t rank = 0; rank < TEST_RANKS; rank++)
		for (uint32_t left_out = 0; left_out < 1u << TEST_CAPACITY;
		     left_out++) {
			copies_checked(rank, left_out, false);
			copies_checked(rank, left_out, true);
		}
	struct ordered_push_arguments arguments = arguments_of(1u);
	refuses(&arguments, TEST_RANKS - 1u, false); /* no room for the last */
	arguments.rank = TEST_RANKS;
	refuses(&arguments, TEST_CAPACITY, false);
	arguments = arguments_of(0);
	arguments.rank_count = 0;
	refuses(&arguments, TEST_CAPACITY, false);
	arguments.rank_count = ORDERED_COLLECTIVE_MAXIMUM_RANKS + 1u;
	refuses(&arguments, TEST_CAPACITY, false);
	arguments.rank_count = TEST_WIDE_RANKS;
	refuses(&arguments, TEST_CAPACITY, true);
	refuses(NULL, TEST_CAPACITY, false);
	(void)printf("tp_exchange_copies_test: %u copies read, %u refusals, "
		     "%u failures\n",
		     copies_read, refused, failures);
	return failures == 0 ? 0 : 1;
}
