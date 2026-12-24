/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/library/collectives/ordered_push_records.h"
#include "engine/library/rings/bf16_compressed_ring_records.h"
#include "engine/library/rings/bf16_round_once_ring_records.h"
#include "engine/library/rings/exact_ring_records.h"
#include "engine/library/tensor_parallel/tp_exchange_records.h"
#include "support/exchange_sequence.h"
#include "support/host_memory_backend.h"

#define CALL_VALUES \
	12u /* an unequal ring's: bank, two a rank, maximum packs, vectors */
#define CALLS_AGREE UINT32_MAX
#define PROGRAM_RANGES 3u
#define SHOWN_BEFORE 2u /* the launches shown around a first disagreement */
#define SHOWN_AFTER 3u

struct exchange_call {
	char function[TEST_HOST_MEMORY_BACKEND_FUNCTION_NAME_CAPACITY];
	uint64_t values[CALL_VALUES];
	uint32_t grid, segment, launch;
};

struct exchange_calls {
	struct exchange_call *of_rank[TP_GROUP_MOST_RANKS];
	uint32_t counts[TP_GROUP_MOST_RANKS];
	uint32_t rank_count;
};

/* The first letters of the exchange kernels' functions: every one waits for its peers */
static const char *const exchange_functions[] = {
	KERNEL_EXACT_RING,	 KERNEL_COMPRESSED_RING,
	KERNEL_ROUND_ONCE_RING,	 KERNEL_TP_EXCHANGE,
	KERNEL_ORDERED_PUSH,	 KERNEL_ORDERED_ALL_REDUCE,
	KERNEL_ORDERED_TWO_SHOT, KERNEL_ORDERED_REDUCE_SCATTER,
	KERNEL_ORDERED_GATHER
};

static bool starts_with(const char *function, const char *prefix)
{
	return strncmp(function, prefix, strlen(prefix)) == 0;
}

/* The record's fields that every card of a group gives alike */
static void values_read(const struct kernel_launch *launch,
			struct exchange_call *call)
{
	uint64_t *const values = call->values;
	uint32_t count = 0;
	if (strcmp(call->function, KERNEL_EXACT_RING) == 0) {
		struct exact_ring_arguments ring;
		memcpy(&ring, launch->argument, sizeof(ring));
		values[count++] = ring.peer_bank_delta;
		values[count++] = ring.packs_per_owner;
		values[count++] = ring.vectors;
		values[count++] = ring.mode;
	} else if (strcmp(call->function, KERNEL_EXACT_RING_UNEQUAL) == 0) {
		struct exact_ring_unequal_arguments ring;
		memcpy(&ring, launch->argument, sizeof(ring));
		values[count++] = ring.peer_bank_delta;
		for (uint32_t rank = 0; rank < TP_GROUP_MOST_RANKS; rank++) {
			values[count++] = ring.first_pack[rank];
			values[count++] = ring.pack_count[rank];
		}
		values[count++] = ring.maximum_packs;
		values[count++] = ring.vectors;
	} else if (starts_with(call->function, KERNEL_TP_EXCHANGE) ||
		   strcmp(call->function, KERNEL_ORDERED_PUSH) == 0) {
		struct tp_exchange_arguments push;
		memcpy(&push, launch->argument, sizeof(push));
		values[count++] = push.collective.element_count;
		values[count++] = push.collective.rank_count;
		values[count++] = push.collective.payload_format;
		if (starts_with(call->function, KERNEL_TP_EXCHANGE)) {
			values[count++] = push.layer;
			values[count++] = push.layer_count;
		}
	}
}

/* A card's exchange launches in the order it runs them: its segments' order is the program's */
static bool calls_read(const struct execution_program *program, uint32_t card,
		       struct exchange_call **calls_out, uint32_t *count_out)
{
	struct exchange_call *const calls = calloc(
		(size_t)program->cards[card].launch_count + 1u, sizeof(*calls));
	uint32_t count = 0;
	*calls_out = calls;
	for (uint32_t segment = 0;
	     calls != NULL && segment < program->segment_count; segment++) {
		const struct segment_record *const own =
			&program->segments[segment];
		for (uint32_t index = own->first_launch;
		     own->card == card &&
		     index < own->first_launch + own->launch_count;
		     index++) {
			const struct kernel_launch *const launch =
				&program->cards[card].launches[index];
			struct test_host_memory_backend_kernel kernel;
			bool is_exchange = false;
			if (launch->kernel == BACKEND_COPY ||
			    !test_host_memory_backend_kernel_of(
				    card, launch->kernel, &kernel))
				continue;
			for (uint32_t name = 0;
			     name < sizeof(exchange_functions) /
					    sizeof(exchange_functions[0]);
			     name++)
				is_exchange =
					is_exchange ||
					starts_with(kernel.function_name,
						    exchange_functions[name]);
			if (!is_exchange)
				continue;
			struct exchange_call *const call = &calls[count++];
			(void)snprintf(call->function, sizeof(call->function),
				       "%s", kernel.function_name);
			call->grid = launch->grid[0];
			call->segment = segment;
			call->launch = index;
			values_read(launch, call);
		}
	}
	*count_out = count;
	return calls != NULL;
}

static uint32_t calls_below(const struct exchange_calls *own, uint32_t rank,
			    uint32_t end_segment)
{
	uint32_t count = 0;
	while (count < own->counts[rank] &&
	       own->of_rank[rank][count].segment < end_segment)
		count++;
	return count;
}

/* The first exchange below end_segment at which a card's differs from the first card's, or CALLS_AGREE */
static uint32_t calls_apart(const struct exchange_calls *own,
			    uint32_t end_segment)
{
	const uint32_t first_count = calls_below(own, 0, end_segment);
	uint32_t apart = CALLS_AGREE;
	for (uint32_t rank = 1; rank < own->rank_count; rank++) {
		const uint32_t count = calls_below(own, rank, end_segment);
		const uint32_t both = count < first_count ? count : first_count;
		uint32_t index = 0;
		for (bool same = true; index < both; index += same ? 1u : 0u) {
			const struct exchange_call *const first =
				&own->of_rank[0][index];
			const struct exchange_call *const other =
				&own->of_rank[rank][index];
			same = strcmp(first->function, other->function) == 0 &&
			       first->grid == other->grid &&
			       memcmp(first->values, other->values,
				      sizeof(first->values)) == 0;
			if (!same)
				break;
		}
		if ((index < both || count != first_count) && index < apart)
			apart = index;
	}
	return apart;
}

static void calls_print(const struct exchange_calls *own, uint32_t end_segment,
			uint32_t apart)
{
	for (uint32_t rank = 0; rank < own->rank_count; rank++) {
		const uint32_t count = calls_below(own, rank, end_segment);
		for (uint32_t index =
			     apart > SHOWN_BEFORE ? apart - SHOWN_BEFORE : 0;
		     index < apart + SHOWN_AFTER && index < count; index++) {
			const struct exchange_call *const call =
				&own->of_rank[rank][index];
			(void)fprintf(stderr,
				      "    rank %" PRIu32 " exchange %" PRIu32
				      " segment %" PRIu32 " launch %" PRIu32
				      " %s grid %" PRIu32 ":",
				      rank, index, call->segment, call->launch,
				      call->function, call->grid);
			for (uint32_t value = 0; value < CALL_VALUES; value++)
				(void)fprintf(stderr, " %" PRIu64,
					      call->values[value]);
			(void)fprintf(stderr, "\n");
		}
		if (count <= apart)
			(void)fprintf(stderr,
				      "    rank %" PRIu32 ": %" PRIu32
				      " exchanges\n",
				      rank, count);
	}
}

/* The check itself: the last exchange of the last card altered in each part that is compared, and that exchange left
 * out; each must be the first disagreement. The alterations that are not. */
static uint32_t alterations_unseen(struct exchange_calls *own,
				   uint32_t end_segment)
{
	const uint32_t rank = own->rank_count - 1u;
	if (own->counts[rank] == 0)
		return 0;
	const uint32_t last = own->counts[rank] - 1u;
	struct exchange_call *const call = &own->of_rank[rank][last];
	const struct exchange_call kept = *call;
	uint32_t unseen = 0;
	call->function[0]++;
	unseen += calls_apart(own, end_segment) == last ? 0u : 1u;
	*call = kept;
	call->grid++;
	unseen += calls_apart(own, end_segment) == last ? 0u : 1u;
	*call = kept;
	for (uint32_t value = 0; value < CALL_VALUES; value++) {
		call->values[value]++;
		unseen += calls_apart(own, end_segment) == last ? 0u : 1u;
		*call = kept;
	}
	own->counts[rank] = last;
	unseen += calls_apart(own, end_segment) == last ? 0u : 1u;
	own->counts[rank] = last + 1u;
	return unseen;
}

uint32_t exchange_sequence_failures(const struct execution_program *program,
				    const uint32_t *cards, uint32_t rank_count,
				    const char *title, uint32_t *launches_out)
{
	const uint32_t ends[PROGRAM_RANGES] = { program->front_segment_count,
						program->draft_segment_first,
						program->segment_count };
	static const char *const range_names[PROGRAM_RANGES] = { "front",
								 "no draft",
								 "drafting" };
	struct exchange_calls own = { .rank_count = rank_count };
	bool is_read = rank_count > 1u && rank_count <= TP_GROUP_MOST_RANKS;
	for (uint32_t rank = 0; is_read && rank < rank_count; rank++)
		is_read = cards[rank] < program->card_count &&
			  calls_read(program, cards[rank], &own.of_rank[rank],
				     &own.counts[rank]);
	uint32_t failures = is_read ? 0u : 1u;
	if (!is_read)
		(void)fprintf(stderr,
			      "  %s: FAILED: its exchanges were not read\n",
			      title);
	for (uint32_t range = 0; is_read && range < PROGRAM_RANGES; range++) {
		const uint32_t apart = calls_apart(&own, ends[range]);
		if (apart == CALLS_AGREE)
			continue;
		(void)fprintf(
			stderr,
			"  %s, %s: FAILED: the cards differ from exchange %" PRIu32
			" on:\n",
			title, range_names[range], apart);
		calls_print(&own, ends[range], apart);
		failures++;
	}
	if (is_read && failures == 0) {
		const uint32_t unseen =
			alterations_unseen(&own, program->segment_count);
		if (unseen != 0)
			(void)fprintf(stderr,
				      "  %s: FAILED: %" PRIu32
				      " altered exchanges passed\n",
				      title, unseen);
		failures += unseen;
	}
	if (launches_out != NULL)
		*launches_out = own.counts[0];
	for (uint32_t rank = 0; rank < TP_GROUP_MOST_RANKS; rank++)
		free(own.of_rank[rank]);
	return failures;
}
