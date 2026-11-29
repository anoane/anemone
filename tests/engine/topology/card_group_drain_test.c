/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* card_group_drain against the two drains it replaced (their bodies at P5b.1b's base, kept here as the reference):
 * DeepSeek's TP group drain (TP2 and TP4 groups, the PRO alone) and its original head's (every open card), on every
 * pattern of open and failing cards of five, with and without a wait; then the refusals. No card is opened. */
#include <stdio.h>
#include <string.h>

#include "engine/topology/machine_topology.h"

#define CARDS 5u
#define PATTERNS (1u << CARDS)
#define TP2_RANKS 2u
#define TP4_RANKS 4u
#define WAIT 1000u
#define UNTOUCHED 0xA5A5A5A5u
#define WAIT_FORMS 2u /* the backend without a wait, then with one */

static int failures;
static unsigned char slots[CARDS];
static uint32_t failing, waited;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

MUST_CHECK static result_status fake_wait(struct device_card *card,
					  uint64_t wait_limit_nanoseconds)
{
	(void)wait_limit_nanoseconds;
	for (uint32_t index = 0; index < CARDS; index++) {
		const void *const slot = &slots[index];
		if (slot == (const void *)card) {
			waited |= 1u << index;
			return (failing >> index & 1u) != 0 ? STATUS_TIMED_OUT :
							      STATUS_OK;
		}
	}
	return STATUS_INVALID_ARGUMENT;
}

/* ds41f_tp_group_drain (ds41f_tp_peer.c), its card count and PRO card those of DeepSeek's TP program */
MUST_CHECK static result_status
reference_group_drain(const struct backend_operations *backend,
		      struct device_card *const *cards, uint32_t members,
		      uint32_t *retained_out)
{
	uint32_t retained = 0;
	result_status first_failure = STATUS_OK;
	for (uint32_t card = 0; card < CARDS; card++) {
		if (cards[card] == NULL)
			continue;
		const result_status status =
			backend->launch_wait == NULL ?
				STATUS_UNSUPPORTED :
				backend->launch_wait(cards[card], WAIT);
		if (status == STATUS_OK)
			continue;
		if (first_failure == STATUS_OK)
			first_failure = status;
		retained |= card == MACHINE_PRO_CARD ?
				    1u << card :
				    ((1u << members) - 1u)
					    << (card / members * members);
	}
	*retained_out = retained;
	return first_failure;
}

/* ds41f_original_head_drain (ds41f_head.c) */
MUST_CHECK static result_status
reference_head_drain(const struct backend_operations *backend,
		     struct device_card *const *cards, uint32_t *retained_out)
{
	uint32_t opened = 0;
	result_status status = STATUS_OK;
	for (uint32_t card = 0; card < CARDS; card++) {
		if (cards[card] == NULL)
			continue;
		opened |= 1u << card;
		const result_status waited_status =
			backend->launch_wait == NULL ?
				STATUS_UNSUPPORTED :
				backend->launch_wait(cards[card], WAIT);
		status = status == STATUS_OK ? waited_status : status;
	}
	*retained_out = status == STATUS_OK ? 0 : opened;
	return status;
}

int main(void)
{
	static const uint32_t groups[] = { 0u, TP2_RANKS, TP4_RANKS };
	struct backend_operations backend = { 0 };
	uint32_t compared = 0;
	for (uint32_t with_wait = 0; with_wait < WAIT_FORMS; with_wait++) {
		backend.launch_wait = with_wait != 0 ? fake_wait : NULL;
		for (uint32_t open = 0; open < PATTERNS; open++) {
			struct device_card *cards[CARDS] = { NULL };
			for (uint32_t card = 0; card < CARDS; card++)
				cards[card] = (open >> card & 1u) != 0 ?
						      (void *)&slots[card] :
						      NULL;
			for (failing = 0; failing < PATTERNS; failing++) {
				for (uint32_t form = 0;
				     form < sizeof(groups) / sizeof(groups[0]);
				     form++) {
					uint32_t expected = UNTOUCHED,
						 got = UNTOUCHED;
					waited = 0;
					const result_status reference =
						groups[form] == 0 ?
							reference_head_drain(
								&backend, cards,
								&expected) :
							reference_group_drain(
								&backend, cards,
								groups[form],
								&expected);
					const uint32_t reference_waited =
						waited;
					waited = 0;
					const result_status status =
						card_group_drain(
							&backend, cards, CARDS,
							groups[form],
							groups[form] == 0 ?
								MACHINE_NO_CARD :
								MACHINE_PRO_CARD,
							WAIT, &got);
					expect(status == reference &&
						       got == expected &&
						       waited ==
							       reference_waited,
					       "the drain answers, retains and waits as the drain it replaced");
					compared++;
				}
			}
		}
	}
	struct device_card *cards[CARDS] = { (void *)&slots[0], NULL, NULL,
					     NULL, NULL };
	uint32_t retained = UNTOUCHED;
	backend.launch_wait = fake_wait;
	expect(card_group_drain(NULL, cards, CARDS, 0, MACHINE_NO_CARD, WAIT,
				&retained) == STATUS_INVALID_ARGUMENT &&
		       card_group_drain(&backend, NULL, CARDS, 0,
					MACHINE_NO_CARD, WAIT,
					&retained) == STATUS_INVALID_ARGUMENT &&
		       card_group_drain(&backend, cards, CARDS, 0,
					MACHINE_NO_CARD, WAIT,
					NULL) == STATUS_INVALID_ARGUMENT &&
		       card_group_drain(&backend, cards, CARDS, 0,
					MACHINE_NO_CARD, 0,
					&retained) == STATUS_INVALID_ARGUMENT &&
		       card_group_drain(&backend, cards, 0, 0, MACHINE_NO_CARD,
					WAIT,
					&retained) == STATUS_INVALID_ARGUMENT &&
		       card_group_drain(&backend, cards,
					BACKEND_MAXIMUM_CARDS + 1u, 0,
					MACHINE_NO_CARD, WAIT,
					&retained) == STATUS_INVALID_ARGUMENT &&
		       card_group_drain(&backend, cards, CARDS, CARDS + 1u,
					MACHINE_NO_CARD, WAIT,
					&retained) == STATUS_INVALID_ARGUMENT &&
		       retained == UNTOUCHED,
	       "no backend, cards, output or wait, no cards or too many, or a group past them: refused, untouched");
	(void)printf("card_group_drain_test: %u comparisons, %s\n", compared,
		     failures == 0 ? "PASS" : "FAIL");
	return failures == 0 ? 0 : 1;
}
