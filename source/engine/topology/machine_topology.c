/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * machine_topology.c: the cold drain and the close of a split's cards (machine_topology.h).
 */
#include "machine_topology.h"

#include <stddef.h>

result_status card_group_drain(const struct backend_operations *backend,
			       struct device_card *const *cards,
			       uint32_t card_count, uint32_t group_ranks,
			       uint32_t isolated_card,
			       uint64_t wait_limit_nanoseconds,
			       uint32_t *retained_out)
{
	if (backend == NULL || cards == NULL || retained_out == NULL ||
	    wait_limit_nanoseconds == 0 || card_count == 0 ||
	    card_count > BACKEND_MAXIMUM_CARDS || group_ranks > card_count)
		return STATUS_INVALID_ARGUMENT;
	uint32_t opened = 0, retained = 0;
	result_status first_failure = STATUS_OK;
	for (uint32_t card = 0; card < card_count; card++) {
		if (cards[card] == NULL)
			continue;
		opened |= 1u << card;
		const result_status status =
			backend->launch_wait == NULL ?
				STATUS_UNSUPPORTED :
				backend->launch_wait(cards[card],
						     wait_limit_nanoseconds);
		if (status == STATUS_OK)
			continue;
		if (first_failure == STATUS_OK)
			first_failure = status;
		if (group_ranks != 0)
			retained |= card == isolated_card ?
					    1u << card :
					    ((1u << group_ranks) - 1u)
						    << (card / group_ranks *
							group_ranks);
	}
	*retained_out = group_ranks == 0 && first_failure != STATUS_OK ?
				opened :
				retained;
	return first_failure;
}

uint32_t card_group_close(const struct backend_operations *backend,
			  struct device_card *const *cards, uint32_t card_count,
			  uint32_t kept, uint64_t wait_limit_nanoseconds)
{
	uint32_t open = kept;
	for (uint32_t card = 0; card < card_count; card++)
		if (cards[card] != NULL && (kept >> card & 1u) == 0 &&
		    !backend->card_close(cards[card], wait_limit_nanoseconds))
			open |= 1u << card;
	return open;
}
