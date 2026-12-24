/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exchange_sequence.h: whether the cards of a tensor-parallel group run the same exchanges in the same order.
 * Test support: no part of the engine, and nothing of a model: a program, the cards of a group and the exchange
 * libraries' own records (rings, collectives, tensor_parallel).
 *
 * Contract:
 *   - An exchange launch waits for its peers: a ring's generation counters live in a bank, a push's in a phase. Cards
 *     whose exchanges differ in number, order or form fall out of step, and a peer then waits until its deadline.
 *   - What is compared of each launch: its kernel's function, its grid and what its record says beyond the card's own
 *     places (its offsets, its rank): a ring's bank in its channel, packs, vectors and mode (an unequal ring's part a
 *     rank), a push's phase, phases, elements, ranks and payload format. An exchange kernel of another record is
 *     compared by function and grid.
 *   - The program is made on test_host_memory_backend, which knows a handle's function.
 */
#ifndef EXCHANGE_SEQUENCE_H
#define EXCHANGE_SEQUENCE_H

#include <stdint.h>

#include "engine/program/program_records.h"

/* The ranges in which cards first differ, each printed to stderr under title: its front segments, those before its
 * draft and all of them, as a step runs them; cards[0..rank_count) are the group's in rank order. A group whose cards
 * agree is then altered, one field of one launch at a time, and an alteration that is not seen counts too.
 * *launches_out (or NULL) takes the exchange launches of the first card. */
uint32_t exchange_sequence_failures(const struct execution_program *program,
				    const uint32_t *cards, uint32_t rank_count,
				    const char *title, uint32_t *launches_out);

#endif
