/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_limits.h: whether the launches of cards of the host memory backend are ones their cards would take. That
 * backend takes a function's name and record as given; here they are held to the kernel modules the program carries
 * (backend_cuda_kernel_images.h), without a driver. Test support: no part of the engine.
 *
 * Contract:
 *   - test_launches_fit: true if every launch is a copy, or a kernel of its card whose module, for the card's class,
 *     holds the function; which takes a record of the launch's bytes and the arena's address and no more; whose block
 *     has no more threads than the function was built for; whose static and the launch's dynamic shared memory
 *     together are no more than a block of the card may have; and whose grid is inside CUDA's limits. Else false
 *     behind a line of the first launch that is not, which begins with what.
 *   - A module's numbers are read from its ELF sections: .nv.info.<function>'s attributes for the parameters' bytes
 *     and the most threads (the launch bounds, which not every function has), .nv.shared.<function>'s size.
 */
#ifndef TEST_KERNEL_LIMITS_H
#define TEST_KERNEL_LIMITS_H

#include <stdbool.h>
#include <stdint.h>

#include "engine/backend/backend_seam.h"

bool test_launches_fit(const char *what, uint32_t card,
		       const struct kernel_launch *launches, uint32_t count);

#endif
