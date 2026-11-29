/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* router_failure: refused preparations must never have their unwritten launch output read. The small wide select's
 * check (ds41f_router_cases.h) with a prepare that refuses and a comparison that counts. */
#include <stdbool.h>
#include <stdio.h>

#include "models/deepseek_v41_flash/moe/ds41f_router_cases.h"

static unsigned test_comparisons;
static int test_unwritten_compare(const void *first, const void *second,
				  size_t size)
{
	(void)first;
	(void)second;
	(void)size;
	test_comparisons++;
	return 1;
}

MUST_CHECK static result_status
test_prepare_failure(const struct router_wide_description *description,
		     uint64_t arena_bytes,
		     const struct moe_dispatch_kernels *kernels,
		     struct kernel_launch *launches)
{
	(void)description;
	(void)arena_bytes;
	(void)kernels;
	(void)launches;
	return STATUS_INVALID_ARGUMENT;
}

/* The check's conditions, as ds41f_moe_dispatch_test prints them: an accepted pair cannot be, the exit is the count */
static void test_expect(bool condition, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: the small wide select: %s\n", what);
	}
}

int main(void)
{
	ds41f_test_router_small_launches_check(
		test_prepare_failure, test_unwritten_compare, test_expect);
	return test_comparisons == 0 ? 0 : 1;
}
