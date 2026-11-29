/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* exl3_allocation: deny either host allocation of a tensor-core EXL3 MoE case (ds41f_exl3_tc_cases.h) before it can
 * submit work to a card: its fault point exl3_tc_case_host armed at the first allocation, or with the argument "2" at
 * the second; the case refused, both allocations reached, no condition failed. */
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

#include "common/hooks.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_cases.h"

#if !CHECKING_HOOKS_ENABLED
#error "ds41f_exl3_allocation.c: a quality case of the checking hooks' fault points (CHECKING_HOOKS_ENABLED)"
#endif

#define TEST_ARENA_BYTES (16u << 20u)
#define TEST_WORK_BYTES (8u << 20u)
#define TEST_ALLOCATION_COUNT 2u
#define SECOND_ALLOCATION_WORD \
	'2' /* the argument that refuses the second allocation */
#define ARGUMENT_INDEX 1

int main(int count, char **arguments)
{
	const uint64_t refused_allocation =
		count > ARGUMENT_INDEX && arguments[ARGUMENT_INDEX][0] ==
						  SECOND_ALLOCATION_WORD ?
			TEST_ALLOCATION_COUNT :
			1u;
	struct test_linear_card card = { .arena_byte_count = TEST_ARENA_BYTES,
					 .work_capacity = TEST_WORK_BYTES,
					 .image = calloc(1, TEST_ARENA_BYTES) };
	if (card.image == NULL ||
	    !fault_arm("exl3_tc_case_host", refused_allocation)) {
		free(card.image);
		return 1;
	}
	const struct ds41f_test_exl3_tc_case one = { .rows = 1,
						     .live = 1,
						     .inner = 1 };
	const bool ran = ds41f_test_exl3_tc_case_run(&card, &one, 0);
	const uint64_t reached = fault_disarm();
	free(card.image);
	return !ran && reached == TEST_ALLOCATION_COUNT &&
			       test_linear_failures() == 0 ?
		       0 :
		       1;
}
