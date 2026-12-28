/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_program_fit.c: a program's launches against their cards and their records (ds41f_program_fit.h). */
#include "models/deepseek_v41_flash/support/ds41f_program_fit.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#include "engine/library/fitq2/fitq2_launch_cover.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "support/host_memory_backend.h"
#include "support/kernel_limits.h"

bool ds41f_test_program_fits(const char *what,
			     const struct execution_program *program)
{
	for (uint32_t card = 0; card < program->card_count; card++) {
		const struct program_card_record *const own =
			&program->cards[card];
		if (!test_launches_fit(what, card, own->launches,
				       own->launch_count))
			return false;
		for (uint32_t at = 0; at < own->launch_count; at++) {
			struct test_host_memory_backend_kernel kernel;
			if (!test_host_memory_backend_kernel_of(
				    card, own->launches[at].kernel, &kernel) ||
			    test_fitq2_launch_covers(kernel.function_name,
						     &own->launches[at],
						     DS41F_HIDDEN))
				continue;
			(void)printf("%s: card %" PRIu32 ", launch %" PRIu32
				     "\n",
				     what, card, at);
			return false;
		}
	}
	return true;
}
