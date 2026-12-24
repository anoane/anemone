/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * machine_topology.h: the machine's cards: the most a GPU split spans, the class 80 (CMP) cards among them and the
 * PRO's logical card; the cold drain of a split's cards before any closes.
 */
#ifndef MACHINE_TOPOLOGY_H
#define MACHINE_TOPOLOGY_H

#include <stdint.h>

#include "common/status.h"
#include "engine/backend/backend_seam.h"

#define MACHINE_MOST_CARDS 5u /* the cards a GPU split spans */
#define MACHINE_CMP_CARDS 4u /* the class 80 (CMP) cards among them */
#define MACHINE_PRO_CARD \
	4u /* the logical card of a split's tail stage and head */
#define MACHINE_NO_CARD \
	UINT32_MAX /* no card: card_group_drain with no isolated card */

/* The cold barrier before any card closes: a wait for every open card (cards[c] != NULL, c below card_count), in
 * card order, the first failure returned. A card whose wait fails (or the backend has none) keeps cards open in
 * *retained_out (bit c: card c): with group_ranks 0 every open card; else isolated_card alone when it is the one,
 * otherwise its rank group (group_ranks cards from card / group_ranks * group_ranks). A peer reader may still read
 * any card of its group, so a failed wait is no proof that its partners may close. Refused (STATUS_INVALID_ARGUMENT,
 * *retained_out untouched): no backend, cards or output, a zero wait, card_count 0 or past BACKEND_MAXIMUM_CARDS,
 * or a group larger than the cards. */
MUST_CHECK result_status
card_group_drain(const struct backend_operations *backend,
		 struct device_card *const *cards, uint32_t card_count,
		 uint32_t group_ranks, uint32_t isolated_card,
		 uint64_t wait_limit_nanoseconds, uint32_t *retained_out);

/* Closes the open cards of cards[0..card_count), in card order, each with a wait of its own; kept (bit c: card c) stay
 * open, as card_group_drain's *retained_out says. The cards that are open after it: kept, and those whose close found
 * their work not ended. Queues of cards (backend_seam.h's queue_open) close the same way, before their cards: one that
 * stays open fails its card, so that card_group_drain keeps the card's group and the card does not close either. */
MUST_CHECK uint32_t card_group_close(const struct backend_operations *backend,
				     struct device_card *const *cards,
				     uint32_t card_count, uint32_t kept,
				     uint64_t wait_limit_nanoseconds);

#endif
