/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The BF16 ring sum that carries a step's live rows alone (exact_ring.h's live_step) against the sum of all rows, on
 * the four CMP cards. Every round draws new inputs and another count of live rows, 0 (a drain: all rows) included, on
 * one bank a geometry: the live rows of every rank are the whole sum's, bit for bit, and the rows behind the rank's own
 * input as it was. The counts go up and down between rounds, so a slot that a round leaves out is one that the next may
 * use: a stale pack or a generation out of step would show as another value or as the ring's trap. */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "engine/library/rings/exact_ring.h"
#include "engine/program/step_records.h"

#define RANKS TP_GROUP_MOST_RANKS
#define FORMS 2u
#define WHOLE_FORM 0u
#define LIVE_FORM 1u
#define ROW_VALUES \
	5120u /* the hidden size of the model whose sums these are: their packs and blocks */
#define ROW_BYTES 10240u /* of BF16 values */
#define MOST_ROWS 48u
#define MOST_BYTES ((uint64_t)MOST_ROWS * ROW_BYTES)
#define OWNER_PACKS(rows) ((rows) * ROW_BYTES / (RANKS * EXACT_RING_PACK_BYTES))
#define WORK_BYTES (16ull << 20u)
#define WEIGHT_BYTES (1ull << 20u)
#define DEADLINE_CYCLES 2000000000ull
#define ROUNDS 96u
#define SEQUENCES \
	2u /* rounds a wait: two sums of a bank queued behind each other */
#define TEST_SECONDS 600u
#define LAUNCH_SKEW_US 500u
#define SKEWED_ROUNDS 16u
#define PLAIN_EXPONENT 120u
#define EXPONENT_SPREAD 8u
#define SIGN_AND_MANTISSA 0x807fu
#define EXPONENT_SHIFT 7u
#define EXPONENT_DRAW_SHIFT 16u
#define COUNT_STREAM 977u

_Static_assert(ROW_BYTES == ROW_VALUES * sizeof(uint16_t), "a row of values");
static struct test_linear_card cards[RANKS];
static struct linear_range tables[RANKS], sums[RANKS][FORMS][SEQUENCES],
	banks[RANKS][FORMS], steps[RANKS][SEQUENCES];
static uint32_t kernels[RANKS];
static uint16_t values[RANKS][SEQUENCES][MOST_BYTES / sizeof(uint16_t)];
static const unsigned char empty_bank[EXACT_RING_METADATA_BYTES +
				      (size_t)OWNER_PACKS(MOST_ROWS) *
					      EXACT_RING_SUM_EPOCH_HOPS *
					      EXACT_RING_PACK_BYTES];
static const struct backend_operations *const backend = &backend_cuda_value;
static uint64_t live_rows_compared, rows_behind_compared;

static bool okay(result_status status, const char *what)
{
	return test_linear_expect_status(status, STATUS_OK, what);
}

static bool opened(void)
{
	uint32_t count = 0, selected[RANKS] = { 0 }, found = 0;
	if (!okay(backend->card_count(&count), "the cards are counted"))
		return false;
	for (uint32_t index = 0; index < count; index++) {
		struct card_description_record description;
		if (!okay(backend->card_describe(index, &description),
			  "a card is described"))
			return false;
		if (description.arithmetic_class != ARITHMETIC_CLASS_SM_80)
			continue;
		if (found < RANKS)
			selected[found] = index;
		found++;
	}
	if (!test_linear_expect(found == RANKS, "four cards of class 80"))
		return false;
	for (uint32_t rank = 0; rank < RANKS; rank++) {
		struct test_linear_card *const card = &cards[rank];
		if (!test_linear_card_open(card, selected[rank], WORK_BYTES,
					   WEIGHT_BYTES))
			return false;
		tables[rank] = test_linear_card_work(
			card, RANKS * sizeof(struct ordered_collective_peer));
		for (uint32_t form = 0; form < FORMS; form++)
			banks[rank][form] =
				test_linear_card_work(card, sizeof(empty_bank));
		for (uint32_t turn = 0; turn < SEQUENCES; turn++) {
			steps[rank][turn] = test_linear_card_work(
				card, STEP_BLOCK_BYTES_VALUE);
			for (uint32_t form = 0; form < FORMS; form++)
				sums[rank][form][turn] =
					test_linear_card_work(card, MOST_BYTES);
		}
		if (!test_linear_card_has_room(card) ||
		    !okay(backend->kernel_prepare(
				  card->card, KERNEL_FILE_EXACT_RING,
				  KERNEL_EXACT_RING, EXACT_RING_ARGUMENT_BYTES,
				  &kernels[rank]),
			  "the ring is prepared"))
			return false;
	}
	return true;
}

/* Cleared banks and the peers' addresses, for a geometry's own generations from 1 on */
static bool connected(void)
{
	for (uint32_t rank = 0; rank < RANKS; rank++) {
		for (uint32_t form = 0; form < FORMS; form++)
			if (!test_linear_card_put(
				    &cards[rank], banks[rank][form], 0,
				    empty_bank, sizeof(empty_bank)))
				return false;
		if (!test_linear_card_load(&cards[rank]))
			return false;
	}
	for (uint32_t rank = 0; rank < RANKS; rank++)
		for (uint32_t peer = 0; peer < RANKS; peer++)
			if (!okay(backend->peer_connect(
					  cards[rank].card, cards[peer].card, 0,
					  tables[rank].byte_offset +
						  peer * sizeof(struct ordered_collective_peer)),
				  "a peer is connected"))
				return false;
	return true;
}

static bool launch_made(uint32_t rank, uint32_t rows, uint32_t form,
			uint32_t turn, struct kernel_launch *launch)
{
	const struct exact_ring_description description = {
		.input = sums[rank][form][turn],
		.output = sums[rank][form][turn],
		.bank = banks[rank][form],
		.peer_table_offset = tables[rank].byte_offset,
		.deadline_cycles = DEADLINE_CYCLES,
		.byte_count = rows * ROW_BYTES,
		.vectors = rows,
		.rank = rank,
		.mode = EXACT_RING_BF16_SUM_COLUMNS,
		.live_step = form == LIVE_FORM ? steps[rank][turn] :
						 (struct linear_range){ 0 }
	};
	return okay(exact_ring_prepare(&description, WORK_BYTES, kernels[rank],
				       launch),
		    "a sum is prepared");
}

/* The inputs of a rank for both forms and the step's count */
static bool drawn(uint32_t rank, uint32_t rows, uint32_t round, uint32_t turn,
		  uint32_t live)
{
	const struct step_block step = { .row_count = live };
	uint16_t *const drawing = values[rank][turn];
	for (uint32_t index = 0; index < rows * ROW_VALUES; index++) {
		const uint64_t mixed = test_linear_hash(
			((uint64_t)round * SEQUENCES + turn) * RANKS + rank,
			index);
		drawing[index] = (uint16_t)((mixed & SIGN_AND_MANTISSA) |
					    ((PLAIN_EXPONENT -
					      (mixed >> EXPONENT_DRAW_SHIFT) %
						      EXPONENT_SPREAD)
					     << EXPONENT_SHIFT));
	}
	for (uint32_t form = 0; form < FORMS; form++)
		if (!test_linear_card_put(&cards[rank], sums[rank][form][turn],
					  0, drawing,
					  (uint64_t)rows * ROW_BYTES) ||
		    !test_linear_card_upload(&cards[rank],
					     sums[rank][form][turn], 0,
					     (uint64_t)rows * ROW_BYTES))
			return false;
	return test_linear_card_put(&cards[rank], steps[rank][turn], 0, &step,
				    sizeof(step)) &&
	       test_linear_card_upload(&cards[rank], steps[rank][turn], 0,
				       sizeof(step));
}

static bool summed(uint32_t round,
		   struct kernel_launch launches[RANKS][FORMS][SEQUENCES])
{
	for (uint32_t form = 0; form < FORMS; form++) {
		for (uint32_t place = 0; place < RANKS; place++) {
			const uint32_t rank = (place + round) % RANKS;
			if (place + 1u == RANKS && round % SKEWED_ROUNDS == 0)
				(void)usleep(LAUNCH_SKEW_US);
			if (!okay(backend->launch_run(cards[rank].card,
						      launches[rank][form],
						      SEQUENCES),
				  "a rank's sums are queued"))
				return false;
		}
		for (uint32_t rank = 0; rank < RANKS; rank++)
			if (!okay(backend->launch_wait(
					  cards[rank].card,
					  TEST_LINEAR_WAIT_LIMIT_NANOSECONDS),
				  "a rank's sums end"))
				return false;
	}
	return true;
}

static bool rounds_agree(uint32_t rows)
{
	struct kernel_launch launches[RANKS][FORMS][SEQUENCES];
	test_linear_context("%" PRIu32 " rows", rows);
	if (!connected())
		return false;
	for (uint32_t rank = 0; rank < RANKS; rank++)
		for (uint32_t form = 0; form < FORMS; form++)
			for (uint32_t turn = 0; turn < SEQUENCES; turn++)
				if (!launch_made(rank, rows, form, turn,
						 &launches[rank][form][turn]))
					return false;
	for (uint32_t round = 0; round < ROUNDS; round++) {
		uint32_t live[SEQUENCES];
		for (uint32_t turn = 0; turn < SEQUENCES; turn++) {
			live[turn] =
				(uint32_t)(test_linear_hash(COUNT_STREAM + rows,
							    round * SEQUENCES +
								    turn) %
					   (rows + 1u));
			for (uint32_t rank = 0; rank < RANKS; rank++)
				if (!drawn(rank, rows, round, turn, live[turn]))
					return false;
		}
		if (!summed(round, launches))
			return false;
		for (uint32_t rank = 0; rank < RANKS; rank++) {
			if (!test_linear_card_fetch(&cards[rank]))
				return false;
			for (uint32_t turn = 0; turn < SEQUENCES; turn++) {
				const uint32_t carried =
					live[turn] == 0 ? rows : live[turn];
				const uint64_t bytes =
					(uint64_t)carried * ROW_BYTES;
				test_linear_context(
					"%" PRIu32 " rows, round %" PRIu32
					", %" PRIu32 " live, rank %" PRIu32,
					rows, round, live[turn], rank);
				if (!test_linear_card_expect_same(
					    &cards[rank],
					    sums[rank][WHOLE_FORM][turn], 0,
					    sums[rank][LIVE_FORM][turn], 0,
					    bytes,
					    "the live rows are the whole sum's"))
					return false;
				live_rows_compared += carried;
				if (carried == rows)
					continue;
				if (!test_linear_card_expect_bytes(
					    &cards[rank],
					    sums[rank][LIVE_FORM][turn], bytes,
					    (const unsigned char *)
							    values[rank][turn] +
						    bytes,
					    (uint64_t)rows * ROW_BYTES - bytes,
					    "the rows behind are the rank's own"))
					return false;
				rows_behind_compared += rows - carried;
			}
		}
	}
	return true;
}

int main(void)
{
	static const uint32_t row_counts[] = {
		6u, 8u, 12u, 16u, 24u, MOST_ROWS
	};
	(void)alarm(TEST_SECONDS);
	bool passed = opened();
	for (uint32_t index = 0;
	     passed && index < sizeof(row_counts) / sizeof(row_counts[0]);
	     index++)
		passed = rounds_agree(row_counts[index]);
	/* every rank's stream ends before a peer's arena goes, behind a failed case too */
	for (uint32_t rank = 0; rank < RANKS; rank++)
		if (cards[rank].card != NULL)
			passed =
				okay(backend->launch_wait(
					     cards[rank].card,
					     TEST_LINEAR_WAIT_LIMIT_NANOSECONDS),
				     "a rank's stream ends") &&
				passed;
	for (uint32_t rank = 0; rank < RANKS; rank++)
		test_linear_card_close(&cards[rank]);
	(void)printf("live rows ring: %" PRIu64 " live rows and %" PRIu64
		     " rows behind compared, %d failures\n",
		     live_rows_compared, rows_behind_compared,
		     test_linear_failures());
	return passed && test_linear_failures() == 0 ? EXIT_SUCCESS :
						       EXIT_FAILURE;
}
