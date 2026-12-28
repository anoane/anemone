/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The host's side of the exact rings (exact_ring.h): a bank's bytes, both records, the blocks and what is refused. No
 * backend. */
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "engine/library/rings/exact_ring.h"
#include "engine/program/step_records.h"

#define TEST_ARENA_BYTES (16ull << 20u)
#define TEST_REGION 4096u
#define TEST_TABLE 1024u
#define TEST_BANK 65536u
#define TEST_BANK_BYTES (4ull << 20u)
#define TEST_INPUT (6ull << 20u)
#define TEST_OUTPUT (10ull << 20u)
#define TEST_RANGE_BYTES (4ull << 20u)
#define TEST_DEADLINE 1000000u
#define TEST_KERNEL 5u
#define TEST_RANK 2u
#define TEST_VECTORS 8u
#define TEST_PACKS 1024u /* an owner's, of equal ones */
#define TEST_UNEVEN_PACKS 12u /* no whole packs a vector of TEST_VECTORS */
#define TEST_FEW_PACKS 4u /* fewer than TEST_VECTORS */
#define TEST_WIDE_PACKS 1536u
#define TEST_NARROW_PACKS 512u
#define TEST_SENTINEL_BYTE 0x5A
#define TEST_ODD_BYTES 8u
#define TEST_BLOCK_THREADS 256u

static unsigned failures, prepared, refused;

static void expect(bool value, const char *message)
{
	if (!value) {
		(void)fprintf(stderr, "FAILED: %s\n", message);
		failures++;
	}
}

static struct exact_ring_description equal_owners(uint32_t packs, uint32_t mode)
{
	return (struct exact_ring_description){
		.input = { TEST_INPUT, TEST_RANGE_BYTES },
		.output = { TEST_OUTPUT, TEST_RANGE_BYTES },
		.bank = { TEST_BANK, exact_ring_bank_bytes(packs, mode) },
		.region_offset = TEST_REGION,
		.peer_table_offset = TEST_TABLE,
		.deadline_cycles = TEST_DEADLINE,
		.byte_count =
			packs * TP_GROUP_MOST_RANKS * EXACT_RING_PACK_BYTES,
		.vectors = TEST_VECTORS,
		.rank = TEST_RANK,
		.mode = mode
	};
}

static struct exact_ring_description unequal_owners(void)
{
	struct exact_ring_description own =
		equal_owners(TEST_PACKS, EXACT_RING_GATHER);
	own.bank.byte_count =
		exact_ring_bank_bytes(TEST_WIDE_PACKS, EXACT_RING_GATHER);
	for (uint32_t owner = 0; owner < TP_GROUP_MOST_RANKS; owner++)
		own.owner_packs[owner] =
			owner % EXACT_RING_REQUIRED_MAXIMUM_OWNERS == 0 ?
				TEST_WIDE_PACKS :
				TEST_NARROW_PACKS;
	return own;
}

static bool launch_is(const struct kernel_launch *launch, uint32_t packs,
		      const void *record, uint32_t record_bytes)
{
	uint32_t blocks = 1;
	while (blocks < EXACT_RING_BLOCKS &&
	       blocks * TEST_BLOCK_THREADS < packs)
		blocks += blocks;
	return launch->kernel == TEST_KERNEL && launch->grid[0] == blocks &&
	       launch->block[0] == TEST_BLOCK_THREADS &&
	       launch->argument_byte_count == record_bytes &&
	       memcmp(launch->argument, record, record_bytes) == 0;
}

static void takes_equal(uint32_t packs, uint32_t mode, bool in_place)
{
	struct exact_ring_description own = equal_owners(packs, mode);
	struct kernel_launch launch;
	if (in_place)
		own.output = own.input;
	const struct exact_ring_arguments record = {
		.input_offset = TEST_INPUT,
		.output_offset = in_place ? TEST_INPUT : TEST_OUTPUT,
		.bank_offset = TEST_BANK,
		.peer_table_offset = TEST_TABLE,
		.peer_bank_delta = TEST_BANK - TEST_REGION,
		.deadline_cycles = TEST_DEADLINE,
		.packs_per_owner = packs,
		.vectors = TEST_VECTORS,
		.rank = TEST_RANK,
		.mode = mode
	};
	expect(exact_ring_prepare(&own, TEST_ARENA_BYTES, TEST_KERNEL,
				  &launch) == STATUS_OK &&
		       launch_is(&launch, packs, &record, sizeof(record)),
	       "equal owners: the record and its blocks");
	prepared++;
}

static void takes_unequal(void)
{
	const struct exact_ring_description own = unequal_owners();
	struct exact_ring_unequal_arguments record = {
		.input_offset = TEST_INPUT,
		.output_offset = TEST_OUTPUT,
		.bank_offset = TEST_BANK,
		.peer_table_offset = TEST_TABLE,
		.peer_bank_delta = TEST_BANK - TEST_REGION,
		.deadline_cycles = TEST_DEADLINE,
		.maximum_packs = TEST_WIDE_PACKS,
		.vectors = TEST_VECTORS,
		.rank = TEST_RANK
	};
	struct kernel_launch launch;
	uint32_t first = 0;
	for (uint32_t owner = 0; owner < TP_GROUP_MOST_RANKS; owner++) {
		record.first_pack[owner] = first;
		record.pack_count[owner] = own.owner_packs[owner];
		first += own.owner_packs[owner];
	}
	expect(exact_ring_prepare(&own, TEST_ARENA_BYTES, TEST_KERNEL,
				  &launch) == STATUS_OK &&
		       launch_is(&launch, TEST_WIDE_PACKS, &record,
				 sizeof(record)),
	       "unequal owners: the record and its blocks");
	prepared++;
}

static void refuses(const struct exact_ring_description *own,
		    const char *message)
{
	struct kernel_launch launch, before;
	memset(&launch, TEST_SENTINEL_BYTE, sizeof(launch));
	before = launch;
	expect(exact_ring_prepare(own, TEST_ARENA_BYTES, TEST_KERNEL,
				  &launch) == STATUS_INVALID_ARGUMENT &&
		       memcmp(&launch, &before, sizeof(launch)) == 0,
	       message);
	refused++;
}

/* What an equal owner's packs owe the vectors: the gather and the sum of row quarters divide by them. */
static void vector_refusals(uint32_t mode)
{
	struct exact_ring_description own = equal_owners(TEST_PACKS, mode);
	own.vectors = 0;
	refuses(&own, "equal owners laid out by no vector");
	own = equal_owners(TEST_UNEVEN_PACKS, mode);
	refuses(&own, "equal owners' packs in no whole vectors");
	own = equal_owners(TEST_FEW_PACKS, mode);
	refuses(&own, "more vectors than an owner has packs");
}

static void equal_refusals(void)
{
	vector_refusals(EXACT_RING_GATHER);
	vector_refusals(EXACT_RING_BF16_SUM_COLUMNS);
	struct exact_ring_description own =
		equal_owners(TEST_PACKS, EXACT_RING_BF16_SUM);
	own.bank.byte_count--;
	refuses(&own, "a bank a byte short");
	own = equal_owners(TEST_PACKS, EXACT_RING_BF16_SUM);
	own.bank.byte_count =
		exact_ring_bank_bytes(TEST_PACKS, EXACT_RING_GATHER);
	refuses(&own, "a gather's bank for a sum, whose slots take more");
	own = equal_owners(TEST_PACKS, EXACT_RING_GATHER);
	own.output = own.input;
	refuses(&own, "a gather of several vectors in place");
	own.vectors = 1u;
	struct kernel_launch launch;
	expect(exact_ring_prepare(&own, TEST_ARENA_BYTES, TEST_KERNEL,
				  &launch) == STATUS_OK,
	       "a gather of one vector in place");
	own = equal_owners(TEST_UNEVEN_PACKS, EXACT_RING_BF16_SUM);
	own.vectors = 0;
	expect(exact_ring_prepare(&own, TEST_ARENA_BYTES, TEST_KERNEL,
				  &launch) == STATUS_OK,
	       "a sum of owner quarters reads no vectors");
	own = equal_owners(TEST_PACKS, EXACT_RING_GATHER);
	own.region_offset = TEST_BANK + 1u;
	refuses(&own, "a bank before its region");
	own = equal_owners(TEST_PACKS, EXACT_RING_GATHER);
	own.byte_count += EXACT_RING_PACK_BYTES;
	refuses(&own, "packs no four owners share alike");
	own.byte_count = TEST_ODD_BYTES;
	refuses(&own, "bytes of no whole pack");
	own.byte_count = 0;
	refuses(&own, "no bytes");
	own = equal_owners(TEST_PACKS, EXACT_RING_GATHER);
	own.rank = TP_GROUP_MOST_RANKS;
	refuses(&own, "a rank past the four");
	own = equal_owners(TEST_PACKS, EXACT_RING_GATHER);
	own.mode = EXACT_RING_BF16_SUM_COLUMNS + 1u;
	refuses(&own, "a mode the kernel does not know");
	own = equal_owners(TEST_PACKS, EXACT_RING_GATHER);
	own.deadline_cycles = 0;
	refuses(&own, "no deadline");
	own.deadline_cycles = EXACT_RING_MAXIMUM_DEADLINE + 1u;
	refuses(&own, "a deadline past the kernel's");
	own = equal_owners(TEST_PACKS, EXACT_RING_GATHER);
	own.output.byte_offset = TEST_BANK;
	refuses(&own, "an output in the bank");
	own = equal_owners(TEST_PACKS, EXACT_RING_GATHER);
	own.input.byte_count = own.byte_count - 1u;
	refuses(&own, "an input shorter than the bytes");
	refuses(NULL, "no description");
}

static void unequal_refusals(void)
{
	struct exact_ring_description own = unequal_owners();
	own.owner_packs[0] += TEST_VECTORS;
	own.owner_packs[1] -= TEST_VECTORS;
	own.bank.byte_count = TEST_BANK_BYTES;
	refuses(&own, "one widest owner alone");
	own = unequal_owners();
	own.owner_packs[1] += TEST_VECTORS;
	refuses(&own, "packs beyond the bytes");
	own = unequal_owners();
	own.owner_packs[1]--;
	own.owner_packs[TP_GROUP_MOST_RANKS - 1u]++;
	refuses(&own, "an owner's packs in no whole vectors");
	own = unequal_owners();
	own.owner_packs[TP_GROUP_MOST_RANKS - 1u] += own.owner_packs[1];
	own.owner_packs[1] = 0;
	refuses(&own, "an owner of none");
	own = unequal_owners();
	own.mode = EXACT_RING_BF16_SUM;
	own.bank.byte_count = TEST_BANK_BYTES;
	refuses(&own, "a sum over unequal owners");
	own = unequal_owners();
	own.bank.byte_count--;
	refuses(&own, "a bank short of the widest owner's packs");
}

/* live_step: the record of a sum with column owners names the step's block, at offset 0 too, out of place and in
 * place; no other mode takes one, and the block lies apart from what the ring writes. */
static void live_rows(void)
{
	static const uint64_t steps[] = { 0, TEST_REGION };
	for (uint32_t at = 0; at < sizeof(steps) / sizeof(steps[0]); at++)
		for (uint32_t in_place = 0; in_place <= 1u; in_place++) {
			struct exact_ring_description own = equal_owners(
				TEST_PACKS, EXACT_RING_BF16_SUM_COLUMNS);
			struct kernel_launch launch;
			struct exact_ring_arguments record = { 0 };
			own.live_step =
				(struct linear_range){ steps[at],
						       STEP_BLOCK_BYTES_VALUE };
			if (in_place != 0)
				own.output = own.input;
			const bool is_prepared =
				exact_ring_prepare(&own, TEST_ARENA_BYTES,
						   TEST_KERNEL,
						   &launch) == STATUS_OK;
			if (is_prepared)
				memcpy(&record, launch.argument,
				       sizeof(record));
			expect(is_prepared &&
				       record.live_step == steps[at] + 1u &&
				       record.reserved_zero == 0,
			       "a sum of the live rows names the step's block");
			record.live_step = 0;
			own.live_step = (struct linear_range){ 0 };
			expect(is_prepared &&
				       exact_ring_prepare(
					       &own, TEST_ARENA_BYTES,
					       TEST_KERNEL,
					       &launch) == STATUS_OK &&
				       launch_is(&launch, TEST_PACKS, &record,
						 sizeof(record)),
			       "and is the whole sum's launch but for it");
			prepared++;
		}
	struct exact_ring_description own =
		equal_owners(TEST_PACKS, EXACT_RING_BF16_SUM_COLUMNS);
	own.live_step = (struct linear_range){ TEST_REGION,
					       STEP_BLOCK_BYTES_VALUE - 1u };
	refuses(&own, "a step's block cut short");
	own.live_step = (struct linear_range){ TEST_REGION + 1u,
					       STEP_BLOCK_BYTES_VALUE };
	refuses(&own, "a step's block at an odd byte");
	own.live_step.byte_offset = TEST_OUTPUT;
	refuses(&own, "a step's block in the output");
	own.live_step.byte_offset = TEST_BANK;
	refuses(&own, "a step's block in the bank");
	static const uint32_t others[] = { EXACT_RING_GATHER,
					   EXACT_RING_BF16_SUM };
	for (uint32_t at = 0; at < sizeof(others) / sizeof(others[0]); at++) {
		own = equal_owners(TEST_PACKS, others[at]);
		own.live_step = (struct linear_range){ TEST_REGION,
						       STEP_BLOCK_BYTES_VALUE };
		refuses(&own, "live rows without column owners");
	}
}

int main(void)
{
	static const uint32_t modes[] = { EXACT_RING_GATHER,
					  EXACT_RING_BF16_SUM,
					  EXACT_RING_BF16_SUM_COLUMNS };
	for (uint32_t index = 0; index < sizeof(modes) / sizeof(modes[0]);
	     index++)
		for (uint32_t packs = modes[index] == EXACT_RING_BF16_SUM ?
					      1u :
					      TEST_VECTORS;
		     packs <= TEST_PACKS * TEST_VECTORS; packs += packs) {
			takes_equal(packs, modes[index], false);
			if (modes[index] != EXACT_RING_GATHER)
				takes_equal(packs, modes[index], true);
		}
	takes_unequal();
	live_rows();
	equal_refusals();
	unequal_refusals();
	(void)printf("exact_ring_test: %u prepared, %u refused, %u failures\n",
		     prepared, refused, failures);
	return failures == 0 ? 0 : 1;
}
