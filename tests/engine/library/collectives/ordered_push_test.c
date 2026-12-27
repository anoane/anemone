/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Push-launch admission, overflow/disjointness fuzzing and qualified writer-route fallback. */
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "engine/library/collectives/ordered_push.h"
#include "engine/library/collectives/ordered_push_validation.h"

#define PUSH_TEST_RANKS 5u
#define PUSH_TEST_ELEMENTS 5120u
#define PUSH_TEST_TABLE_OFFSET 128u
#define PUSH_TEST_REGION_OFFSET 512u
#define PUSH_TEST_INPUT_OFFSET 1280u
#define PUSH_TEST_ARRAY_BYTES (PUSH_TEST_ELEMENTS * sizeof(float))
#define PUSH_TEST_BF16_ARRAY_BYTES (PUSH_TEST_ELEMENTS * sizeof(uint16_t))
#define PUSH_TEST_OUTPUT_OFFSET (PUSH_TEST_INPUT_OFFSET + PUSH_TEST_ARRAY_BYTES)
#define PUSH_TEST_INBOX_OFFSET (PUSH_TEST_OUTPUT_OFFSET + PUSH_TEST_ARRAY_BYTES)
#define PUSH_TEST_STRIDE \
	(PUSH_TEST_INBOX_OFFSET + PUSH_TEST_RANKS * PUSH_TEST_ARRAY_BYTES)
#define PUSH_TEST_ARENA_BYTES \
	(PUSH_TEST_REGION_OFFSET + ORDERED_COLLECTIVE_SLOTS * PUSH_TEST_STRIDE)
#define PUSH_TEST_DEADLINE 1000000ull
#define PUSH_TEST_HANDLE 17u
#define PUSH_TEST_POISON 0xA5
enum push_test_fault {
	PUSH_ZERO_RANKS,
	PUSH_EXCESS_RANKS,
	PUSH_EXCESS_RANK,
	PUSH_ZERO_ELEMENTS,
	PUSH_EXCESS_ELEMENTS,
	PUSH_BAD_FORMAT,
	PUSH_RESERVED,
	PUSH_ZERO_DEADLINE,
	PUSH_HOST_SELF,
	PUSH_HOST_EXCESS,
	PUSH_REGION_ALIGNMENT,
	PUSH_STRIDE_OVERFLOW,
	PUSH_TABLE_ALIGNMENT,
	PUSH_STEP_ALIGNMENT,
	PUSH_INBOX_OVERFLOW,
	PUSH_ZERO_INBOX,
	PUSH_SIGNAL_OVERLAP,
	PUSH_ARRAY_OVERLAP,
	PUSH_INBOX_RANGE,
	PUSH_CAPACITY,
	PUSH_ONE_SLOT,
	PUSH_TEST_FAULTS
};
#define PUSH_TEST_WRONG_ALIGNMENT 2u

static int failures;

static void expect(bool condition, const char *message)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", message);
		failures++;
	}
}

static struct ordered_push_description push_description(void)
{
	return (struct ordered_push_description){
		.arguments = { .peer_table_offset = PUSH_TEST_TABLE_OFFSET,
			       .region_offset = PUSH_TEST_REGION_OFFSET,
			       .input_offset = PUSH_TEST_INPUT_OFFSET,
			       .output_offset = PUSH_TEST_OUTPUT_OFFSET,
			       .inbox_offset = PUSH_TEST_INBOX_OFFSET,
			       .step_offset = 0,
			       .parity_stride = PUSH_TEST_STRIDE,
			       .deadline_cycles = PUSH_TEST_DEADLINE,
			       .inbox_rank_stride = PUSH_TEST_ARRAY_BYTES,
			       .element_count = PUSH_TEST_ELEMENTS,
			       .rank_count = PUSH_TEST_RANKS },
		.arena_byte_count = PUSH_TEST_ARENA_BYTES
	};
}

static void launch_admission(void)
{
	struct ordered_push_description description = push_description();
	struct kernel_launch launch;
	expect(ordered_push_prepare(&description, PUSH_TEST_HANDLE, &launch) ==
		       STATUS_OK,
	       "valid FP32 push");
	expect(launch.kernel == PUSH_TEST_HANDLE && launch.grid[0] == 1 &&
		       launch.block[0] == ORDERED_COLLECTIVE_THREADS &&
		       launch.argument_byte_count ==
			       ORDERED_PUSH_ARGUMENT_BYTES &&
		       memcmp(launch.argument, &description.arguments,
			      sizeof(description.arguments)) == 0,
	       "launch preserves immutable record");
	description.arguments.payload_format = ORDERED_PUSH_BF16;
	expect(ordered_push_prepare(&description, PUSH_TEST_HANDLE, &launch) ==
		       STATUS_OK,
	       "valid BF16 push");
	memset(&launch, PUSH_TEST_POISON, sizeof(launch));
	const struct kernel_launch absent_before = launch;
	expect(ordered_push_prepare(&description, BACKEND_NO_KERNEL, &launch) ==
			       STATUS_INVALID_ARGUMENT &&
		       memcmp(&launch, &absent_before, sizeof(launch)) == 0,
	       "absent kernel is refused without changing output");
	for (uint32_t fault = 0; fault < PUSH_TEST_FAULTS; fault++) {
		description = push_description();
		struct ordered_push_arguments *const arguments =
			&description.arguments;
		/* Explicit malformed records span every bound, storage region and graph-mask check. */
		switch (fault) {
		case PUSH_ZERO_RANKS:
			arguments->rank_count = 0;
			break;
		case PUSH_EXCESS_RANKS:
			arguments->rank_count =
				ORDERED_COLLECTIVE_MAXIMUM_RANKS + 1u;
			break;
		case PUSH_EXCESS_RANK:
			arguments->rank = PUSH_TEST_RANKS;
			break;
		case PUSH_ZERO_ELEMENTS:
			arguments->element_count = 0;
			break;
		case PUSH_EXCESS_ELEMENTS:
			arguments->element_count =
				ORDERED_COLLECTIVE_MAXIMUM_ELEMENTS + 1u;
			break;
		case PUSH_BAD_FORMAT:
			arguments->payload_format = ORDERED_PUSH_BF16 + 1u;
			break;
		case PUSH_RESERVED:
			arguments->reserved_zero = 1;
			break;
		case PUSH_ZERO_DEADLINE:
			arguments->deadline_cycles = 0;
			break;
		case PUSH_HOST_SELF:
			arguments->incoming_host_mask = 1;
			break;
		case PUSH_HOST_EXCESS:
			arguments->incoming_host_mask = 1u << PUSH_TEST_RANKS;
			break;
		case PUSH_REGION_ALIGNMENT:
			arguments->region_offset++;
			break;
		case PUSH_STRIDE_OVERFLOW:
			arguments->parity_stride = UINT64_MAX;
			break;
		case PUSH_TABLE_ALIGNMENT:
			arguments->peer_table_offset++;
			break;
		case PUSH_STEP_ALIGNMENT:
			arguments->step_offset++;
			break;
		case PUSH_INBOX_OVERFLOW:
			arguments->inbox_rank_stride = UINT64_MAX;
			break;
		case PUSH_ZERO_INBOX:
			arguments->inbox_rank_stride = 0;
			break;
		case PUSH_SIGNAL_OVERLAP:
			arguments->input_offset = 0;
			break;
		case PUSH_ARRAY_OVERLAP:
			arguments->output_offset = arguments->input_offset;
			break;
		case PUSH_INBOX_RANGE:
			arguments->inbox_offset =
				UINT64_MAX - PUSH_TEST_WRONG_ALIGNMENT;
			break;
		case PUSH_CAPACITY:
			description.arena_byte_count--;
			break;
		case PUSH_ONE_SLOT: /* tp_exchange.h's alone */
			arguments->parity_stride = 0;
			break;
		default:
			break;
		}
		memset(&launch, PUSH_TEST_POISON, sizeof(launch));
		const struct kernel_launch before = launch;
		expect(ordered_push_prepare(&description, PUSH_TEST_HANDLE,
					    &launch) ==
				       STATUS_INVALID_ARGUMENT &&
			       memcmp(&launch, &before, sizeof(launch)) == 0,
		       "malformed push refuses without changing output");
	}
	for (uint64_t overlap = 0; overlap < STEP_BLOCK_BYTES_VALUE;
	     overlap++) {
		description = push_description();
		description.arguments.peer_table_offset = overlap;
		expect(ordered_push_prepare(&description, PUSH_TEST_HANDLE,
					    &launch) == STATUS_INVALID_ARGUMENT,
		       "step/table overlap fuzz refuses");
	}
}

/* tp_exchange.h's shared channels: one slot for both parities with BF16 inboxes, in an arena that ends with it. */
static void one_slot_admission(void)
{
	struct ordered_push_description description = push_description();
	struct ordered_push_arguments *const arguments = &description.arguments;
	struct kernel_launch launch;
	expect(ordered_push_region_bytes(arguments) ==
		       (uint64_t)ORDERED_COLLECTIVE_SLOTS * PUSH_TEST_STRIDE,
	       "a region of two slots");
	arguments->parity_stride = 0;
	arguments->payload_format = ORDERED_PUSH_BF16;
	arguments->inbox_rank_stride = PUSH_TEST_BF16_ARRAY_BYTES;
	const uint64_t bytes = PUSH_TEST_INBOX_OFFSET +
			       PUSH_TEST_RANKS * PUSH_TEST_BF16_ARRAY_BYTES;
	expect(ordered_push_region_bytes(arguments) == bytes,
	       "a region of one slot ends with its inboxes");
	description.arena_byte_count = PUSH_TEST_REGION_OFFSET + bytes;
	expect(ordered_push_prepare_capacity(&description, PUSH_TEST_HANDLE,
					     PUSH_TEST_ELEMENTS,
					     &launch) == STATUS_OK,
	       "one slot of BF16 inboxes");
	description.arena_byte_count--;
	expect(ordered_push_prepare_capacity(&description, PUSH_TEST_HANDLE,
					     PUSH_TEST_ELEMENTS, &launch) ==
		       STATUS_INVALID_ARGUMENT,
	       "one slot past the arena's end refuses");
	description.arena_byte_count++;
	arguments->payload_format = ORDERED_PUSH_FP32;
	expect(ordered_push_prepare_capacity(&description, PUSH_TEST_HANDLE,
					     PUSH_TEST_ELEMENTS, &launch) ==
		       STATUS_INVALID_ARGUMENT,
	       "BF16 inboxes refuse the FP32 wire");
	arguments->payload_format = ORDERED_PUSH_BF16;
	arguments->peer_table_offset =
		PUSH_TEST_REGION_OFFSET + PUSH_TEST_INPUT_OFFSET;
	expect(ordered_push_prepare_capacity(&description, PUSH_TEST_HANDLE,
					     PUSH_TEST_ELEMENTS, &launch) ==
		       STATUS_INVALID_ARGUMENT,
	       "a peer table inside the one slot refuses");
}

static void routes_admission(void)
{
	struct card_description_record cards[PUSH_TEST_RANKS] = { 0 };
	uint32_t qualified[PUSH_TEST_RANKS], host[PUSH_TEST_RANKS];
	for (uint32_t rank = 0; rank < PUSH_TEST_RANKS; rank++)
		qualified[rank] = 1u << rank;
	struct ordered_collective_route_description description = {
		.cards = cards,
		.direct_reader_masks = qualified,
		.rank_count = PUSH_TEST_RANKS,
		.element_count = PUSH_TEST_ELEMENTS,
		.operation = ORDERED_ALL_REDUCE
	};
	expect(ordered_push_routes_prepare(&description, host) == STATUS_OK,
	       "denied writers use host");
	const uint32_t all = (1u << PUSH_TEST_RANKS) - 1u;
	for (uint32_t rank = 0; rank < PUSH_TEST_RANKS; rank++) {
		expect(host[rank] == (all & ~(1u << rank)),
		       "every denied incoming writer uses host");
		qualified[rank] = all;
	}
	expect(ordered_push_routes_prepare(&description, host) == STATUS_OK,
	       "qualified direct writers");
	for (uint32_t rank = 0; rank < PUSH_TEST_RANKS; rank++)
		expect(host[rank] == 0,
		       "no historical read-policy preference applied");
}

/* A backend that notes the calls of ordered_push_peers_attach and fails the one of fail_at (0: none). It tells its
 * cards apart by their addresses alone. */
struct device_card {
	uint32_t rank;
};
#define PUSH_TEST_OWN_RANK 2u
#define PUSH_TEST_TABLE_CALLS 2u /* the table's upload and its wait */
#define PUSH_TEST_ATTACH_CALLS                     \
	(PUSH_TEST_TABLE_CALLS + PUSH_TEST_RANKS + \
	 1u) /* a connect a rank, the last wait */
static struct device_card card_places[PUSH_TEST_RANKS];
static unsigned char
	table_sent[PUSH_TEST_RANKS * sizeof(struct ordered_collective_peer)];
static uint32_t calls, fail_at;
static bool calls_hold;

static struct device_card *card_of(uint32_t rank)
{
	return &card_places[rank];
}

MUST_CHECK static result_status called(bool holds)
{
	calls_hold = calls_hold && holds;
	calls++;
	return calls == fail_at ? STATUS_DEVICE_ERROR : STATUS_OK;
}

MUST_CHECK static result_status table_upload(struct device_card *card,
					     uint64_t offset,
					     const void *source, uint64_t bytes,
					     uint64_t *ticket_out)
{
	const bool holds = calls == 0 && card == card_of(PUSH_TEST_OWN_RANK) &&
			   offset == PUSH_TEST_TABLE_OFFSET &&
			   bytes == sizeof(table_sent);
	if (holds)
		memcpy(table_sent, source, sizeof(table_sent));
	*ticket_out = PUSH_TEST_HANDLE;
	return called(holds);
}

MUST_CHECK static result_status table_wait(struct device_card *card,
					   uint64_t ticket, uint64_t limit)
{
	return called(calls == 1u && card == card_of(PUSH_TEST_OWN_RANK) &&
		      ticket == PUSH_TEST_HANDLE &&
		      limit == PUSH_TEST_DEADLINE);
}

MUST_CHECK static result_status table_connect(struct device_card *card,
					      struct device_card *owner,
					      uint64_t owner_offset,
					      uint64_t word)
{
	const uint32_t rank = calls < PUSH_TEST_TABLE_CALLS ?
				      0u :
				      calls - PUSH_TEST_TABLE_CALLS;
	return called(
		rank < PUSH_TEST_RANKS && card == card_of(PUSH_TEST_OWN_RANK) &&
		owner == card_of(rank) && owner_offset == 0 &&
		word == PUSH_TEST_TABLE_OFFSET +
				rank * sizeof(struct ordered_collective_peer) +
				offsetof(struct ordered_collective_peer,
					 arena_address));
}

MUST_CHECK static result_status table_launch_wait(struct device_card *card,
						  uint64_t limit)
{
	return called(calls + 1u == PUSH_TEST_ATTACH_CALLS &&
		      card == card_of(PUSH_TEST_OWN_RANK) &&
		      limit == PUSH_TEST_DEADLINE);
}

static void peers_attach(void)
{
	const struct backend_operations backend = {
		.upload_begin = table_upload,
		.upload_wait = table_wait,
		.peer_connect = table_connect,
		.launch_wait = table_launch_wait
	};
	struct ordered_push_arguments arguments = {
		.peer_table_offset = PUSH_TEST_TABLE_OFFSET,
		.rank_count = PUSH_TEST_RANKS,
		.rank = PUSH_TEST_OWN_RANK
	};
	struct device_card *cards[PUSH_TEST_RANKS];
	uint64_t regions[PUSH_TEST_RANKS];
	struct ordered_collective_peer staging[PUSH_TEST_RANKS], sent;
	for (uint32_t rank = 0; rank < PUSH_TEST_RANKS; rank++) {
		cards[rank] = card_of(rank);
		regions[rank] = PUSH_TEST_REGION_OFFSET * (rank + 1ull);
	}
	for (fail_at = 0; fail_at <= PUSH_TEST_ATTACH_CALLS; fail_at++) {
		calls = 0;
		calls_hold = true;
		memset(staging, PUSH_TEST_POISON, sizeof(staging));
		const result_status status = ordered_push_peers_attach(
			&backend, cards, &arguments, regions, staging,
			PUSH_TEST_DEADLINE);
		expect(calls_hold &&
			       status == (fail_at == 0 ? STATUS_OK :
							 STATUS_DEVICE_ERROR) &&
			       calls == (fail_at == 0 ? PUSH_TEST_ATTACH_CALLS :
							fail_at),
		       "a peer table's calls, in their order up to the one that fails");
	}
	for (uint32_t rank = 0; rank < PUSH_TEST_RANKS; rank++) {
		memcpy(&sent, table_sent + rank * sizeof(sent), sizeof(sent));
		expect(sent.region_offset == regions[rank] &&
			       sent.route == ORDERED_COLLECTIVE_DIRECT_ROUTE &&
			       sent.arena_address == 0 &&
			       sent.host_address == 0 &&
			       sent.reserved_zero == 0,
		       "a rank's record: its region, a direct route, no address yet");
	}
	calls = 0;
	arguments.rank = PUSH_TEST_RANKS;
	expect(ordered_push_peers_attach(&backend, cards, &arguments, regions,
					 staging, PUSH_TEST_DEADLINE) ==
			       STATUS_INVALID_ARGUMENT &&
		       calls == 0,
	       "a rank past the group's attaches nothing");
}

int main(void)
{
	launch_admission();
	one_slot_admission();
	routes_admission();
	peers_attach();
	(void)printf("ordered_push_test: %s\n",
		     failures == 0 ? "passed" : "FAILED");
	return failures == 0 ? 0 : 1;
}
