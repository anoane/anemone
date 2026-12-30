/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The elastic session pool's holds (step_pool.c): which granules a slot holds as it grows and trims, a granule two
 * slots share held by each, admission's need, and a refused or failed hold; its host copy's downloads (which units,
 * from where to where, a rewind and a reset, an overlapped pipeline's two sides, a slot's next session) and a page
 * through it, out and in. A counting backend; no card. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "engine/runtime/step/step_driver.h"
#include "support/arena_runs.h"

#define CARDS 2u
#define SLOTS 3u
#define GRANULE (2ull << 20u)
#define GRANULES_MOST ARENA_RUNS_GRANULES
#define CONTEXT_TOKENS 640u
#define AHEAD_TOKENS 64u
/* a session that comes in one call, a load's, then a command that keeps a block less; a prompt's first chunk of a
 * block, then one that keeps a few of its tokens; one call for a checkpoint, one for all, then a cut to the first */
#define CUT_SLOT 1u
#define CUT_WHOLE 500u
#define CUT_BLOCK_LESS 440u
#define CUT_CHUNK 64u
#define CUT_CHUNK_KEPT 10u
#define CUT_CHECKPOINT 100u
/* a session that comes back: a checkpoint of 100 tokens reaches 192, the session of 150 held 256 as it went out */
#define BACK_TOKENS 150u
#define BACK_REACH 256u
/* card 0: a token's 64 KiB from 4 KiB into a granule, a slot 40 MiB (its end shares a granule with the next slot) */
#define TOKEN_OFFSET 4096u /* 4 KiB */
#define TOKEN_UNIT_BYTES 65536u /* 64 KiB */
#define TOKEN_STRIDE (40ull << 20u)
/* card 1: 128 tokens a 4 MiB unit, a slot 32 MiB */
#define TILE_TOKENS 128u
#define TILE_BYTES (4u << 20u)
#define TILE_STRIDE (32ull << 20u)
#define TILE_UNITS (CONTEXT_TOKENS / TILE_TOKENS)
/* never growing: a whole range (no tokens a unit), and a slot below PROGRAM_POOL_LEAST_GROWING_BYTES */
#define WHOLE_OFFSET (1ull << 30u)
#define SMALL_OFFSET (2ull << 30u)
#define SMALL_STRIDE (1ull << 20u)
#define BUDGET_BYTES (100ull * GRANULE)
#define TOKEN_IDENTITY 1u
#define TILE_IDENTITY 2u
#define SMALL_IDENTITY 3u
#define WHOLE_IDENTITY 4u
#define LAST_SLOT (SLOTS - 1u)
#define ROW_COUNT 2u
#define SHARED_HOLDS 2u /* a granule two slots share */
/* --session_pool_tokens' two-slot case: a cap of one session of 192 tokens (reach 320: card 0 11 granules, card 1 7)
 * holds two first steps (5 and 3 each) and a 150-token filler (reach 256: 9 and 5), not the filler beside an idle
 * session of 10 tokens (its first step): engine_session_room's sum, so the filler takes the idle session back */
#define CAP_TOKENS 192u
#define CAP_SESSIONS 2u
#define FILLER_TOKENS 150u
#define IDLE_TOKENS 10u
#define BUDGET_SESSIONS_CARD_0 20u /* 100 granules of 5 */
#define WHOLE_SESSIONS_CARD_0 16u /* 21 for the one, 79 of 5 */
/* the host copy: a download every 256 tokens of a slot; slot 1's first rows at these positions */
#define FLUSH_TOKENS 256u
#define MIRRORED 2u /* identities, each on both cards */
#define MIRROR_RANGES (512ull << 20u) /* an identity's ranges on each card */
#define COPIED_SLOT 1u
#define BELOW_FLUSH 200u /* less than a flush past nothing: no download */
#define FIRST_FLUSH \
	300u /* 300 tokens of 64 KiB on card 0, 2 whole tiles on card 1 */
#define WITHIN_FLUSH 400u /* 100 past 300: none */
#define SECOND_FLUSH 600u /* tokens 300 to 600, tiles 2 and 3 */
#define REWIND_POSITION 130u /* back to tile 1's start, 128: nothing yet */
#define REWOUND_FLUSH 400u /* tokens 128 to 400, tiles 1 and 2 */
#define DOWNLOADS_MOST 8u
#define WAIT_LIMIT 1000000000ull
/* a page through the host copy: out at 350 tokens (tile 2 not whole, copied as it is), in, then out at 200 (an edit
 * below the copy's 350: from tile 1's start) */
#define PAGE_TOKENS 350u
#define PAGE_TILES 3u
#define EDITED_TOKENS 200u
#define EDITED_TILES 2u
/* an overlapped pipeline's sides (review of v0.0.16, runtime 0): card 0's ranges the first's, card 1's the second's */
#define SIDE_SLOT 0u
#define FIRST_SIDE (1u << 0)
#define SECOND_SIDE (1u << 1)
#define MIRROR_CARDS (1u << 1)

static int failures;
static uint32_t holds[CARDS][GRANULES_MOST];
static struct arena_runs runs[CARDS];
/* the host copy's downloads and uploads, as the counting backend saw them; its blocks, never written */
struct download_record {
	uint64_t arena, into, bytes;
	uint32_t card;
	bool is_upload;
};
static struct download_record downloads[DOWNLOADS_MOST];
static uint32_t download_count, blocks_made, blocks_freed;
static uint64_t block_bytes;
static unsigned char *block; /* the last made */
static result_status hold_answer = STATUS_OK;
static uint32_t holds_answered; /* that go well before hold_answer */
static result_status drop_answer = STATUS_OK;
static uint64_t drop_limit; /* the last drop's */
static uint32_t drops_asked;
/* the counting backend's cards, each holding its index */
struct device_card {
	uint32_t index;
};
static struct device_card counted_cards[CARDS] = { { 0 }, { 1 } };

static void expect(bool condition, const char *message)
{
	if (!condition) {
		(void)fprintf(stderr, "step_pool_test: %s\n", message);
		failures++;
	}
}

static uint32_t card_of(const struct device_card *card)
{
	return card->index;
}

MUST_CHECK static result_status counted_hold(struct device_card *card,
					     uint64_t first, uint64_t count)
{
	if (holds_answered != 0)
		holds_answered--;
	else if (hold_answer != STATUS_OK)
		return hold_answer;
	if (first + count > GRANULES_MOST)
		return STATUS_INVALID_ARGUMENT;
	for (uint64_t granule = first; granule < first + count; granule++)
		holds[card_of(card)][granule]++;
	arena_runs_held(&runs[card_of(card)], first, count);
	return STATUS_OK;
}

MUST_CHECK static result_status counted_drop(struct device_card *card,
					     uint64_t first, uint64_t count,
					     uint64_t wait_limit_nanoseconds)
{
	drops_asked++;
	drop_limit = wait_limit_nanoseconds;
	if (drop_answer != STATUS_OK)
		return drop_answer;
	if (first + count > GRANULES_MOST)
		return STATUS_INVALID_ARGUMENT;
	for (uint64_t granule = first; granule < first + count; granule++)
		if (holds[card_of(card)][granule] == 0)
			return STATUS_INVALID_ARGUMENT;
	for (uint64_t granule = first; granule < first + count; granule++)
		holds[card_of(card)][granule]--;
	arena_runs_dropped(&runs[card_of(card)], holds[card_of(card)], first,
			   count);
	return STATUS_OK;
}

MUST_CHECK static result_status counted_allocate(uint64_t byte_count,
						 void **memory_out)
{
	*memory_out = malloc((size_t)byte_count);
	if (*memory_out != NULL) {
		block = *memory_out;
		block_bytes = byte_count;
		blocks_made++;
	}
	return *memory_out == NULL ? STATUS_OUT_OF_MEMORY : STATUS_OK;
}

static void counted_free(void *memory)
{
	blocks_freed += memory != NULL ? 1u : 0u;
	free(memory);
}

MUST_CHECK static result_status
counted_copy(struct device_card *card, uint64_t arena, const void *host,
	     uint64_t byte_count, uint64_t *ticket_out, bool is_upload)
{
	if (download_count == DOWNLOADS_MOST)
		return STATUS_INVALID_ARGUMENT;
	const uint32_t index = card_of(card);
	downloads[download_count++] = (struct download_record){
		arena, (uint64_t)((const unsigned char *)host - block),
		byte_count, index, is_upload
	};
	*ticket_out = download_count;
	return STATUS_OK;
}

MUST_CHECK static result_status
counted_download(struct device_card *card, uint64_t arena, void *destination,
		 uint64_t byte_count, uint64_t *ticket_out)
{
	return counted_copy(card, arena, destination, byte_count, ticket_out,
			    false);
}

MUST_CHECK static result_status
counted_upload(struct device_card *card, uint64_t arena, const void *source,
	       uint64_t byte_count, uint64_t *ticket_out)
{
	return counted_copy(card, arena, source, byte_count, ticket_out, true);
}

MUST_CHECK static result_status counted_wait(struct device_card *card,
					     uint64_t ticket,
					     uint64_t wait_limit_nanoseconds)
{
	(void)card;
	(void)ticket;
	(void)wait_limit_nanoseconds;
	return STATUS_OK;
}

/* the copies since the last look, each a download or each an upload: card 0's tokens [token_from, token_to) of slot,
 * card 1's tiles [tile_from, tile_to) (none where equal), each between the arena and the slot's part of the block:
 * its tokens, then its tiles */
static bool copied_were(bool is_upload, uint32_t slot, uint32_t token_from,
			uint32_t token_to, uint32_t tile_from, uint32_t tile_to)
{
	const uint64_t token_slot = (uint64_t)CONTEXT_TOKENS * TOKEN_UNIT_BYTES,
		       slot_part = slot * (token_slot +
					   (uint64_t)TILE_UNITS * TILE_BYTES);
	uint32_t index = 0;
	bool equal = true;
	if (token_to > token_from) {
		equal = download_count > index && downloads[index].card == 0 &&
			downloads[index].arena ==
				TOKEN_OFFSET + slot * TOKEN_STRIDE +
					(uint64_t)token_from *
						TOKEN_UNIT_BYTES &&
			downloads[index].into ==
				slot_part + (uint64_t)token_from *
						    TOKEN_UNIT_BYTES &&
			downloads[index].bytes ==
				(uint64_t)(token_to - token_from) *
					TOKEN_UNIT_BYTES;
		index++;
	}
	if (tile_to > tile_from) {
		equal = equal && download_count > index &&
			downloads[index].card == 1u &&
			downloads[index].arena ==
				slot * TILE_STRIDE +
					(uint64_t)tile_from * TILE_BYTES &&
			downloads[index].into ==
				slot_part + token_slot +
					(uint64_t)tile_from * TILE_BYTES &&
			downloads[index].bytes ==
				(uint64_t)(tile_to - tile_from) * TILE_BYTES;
		index++;
	}
	equal = equal && download_count == index;
	for (uint32_t copy = 0; copy < download_count; copy++)
		equal = equal && downloads[copy].is_upload == is_upload;
	download_count = 0;
	return equal;
}

static bool downloaded(uint32_t slot, uint32_t token_from, uint32_t token_to,
		       uint32_t tile_from, uint32_t tile_to)
{
	return copied_were(false, slot, token_from, token_to, tile_from,
			   tile_to);
}

/* slot's rows a step: a first row at position and a draft's behind it, then a row of no session; queued on the
 * cards of card_mask */
MUST_CHECK static result_status side_step(struct step_driver *driver,
					  uint32_t slot, uint32_t position,
					  uint32_t card_mask)
{
	const struct step_row_record rows[] = {
		{ .session_slot = slot, .position = (int32_t)position },
		{ .session_slot = slot, .position = (int32_t)position + 1 },
		{ .session_slot = STEP_NO_SESSION, .position = 0 }
	};
	return step_pool_host_queue(driver, rows,
				    sizeof(rows) / sizeof(rows[0]), card_mask);
}

MUST_CHECK static result_status host_step(struct step_driver *driver,
					  uint32_t slot, uint32_t position)
{
	return side_step(driver, slot, position, STEP_POOL_EVERY_CARD);
}

/* card's holds equal count on [first, end) and 0 elsewhere */
static bool holds_are(uint32_t card, uint64_t first, uint64_t end,
		      uint32_t count)
{
	bool equal = true;
	for (uint64_t granule = 0; granule < GRANULES_MOST; granule++)
		equal = equal &&
			holds[card][granule] ==
				(granule >= first && granule < end ? count :
								     0u);
	return equal;
}

/* the pool's own count of every card's bytes equals the backend's holds */
static bool bytes_are_holds(const struct step_driver *driver)
{
	bool equal = true;
	for (uint32_t card = 0; card < CARDS; card++) {
		uint64_t held = 0, budget = 0;
		for (uint64_t granule = 0; granule < GRANULES_MOST; granule++)
			held += holds[card][granule];
		equal = equal &&
			step_pool_card_bytes(driver, card, &budget) ==
				held * GRANULE &&
			budget == BUDGET_BYTES;
	}
	return equal;
}

/* granules [first, end) of a token range slot holding reach tokens */
static uint64_t token_first(uint32_t slot)
{
	return (TOKEN_OFFSET + slot * TOKEN_STRIDE) / GRANULE;
}

static uint64_t token_end(uint32_t slot, uint32_t reach)
{
	return (TOKEN_OFFSET + slot * TOKEN_STRIDE +
		(uint64_t)reach * TOKEN_UNIT_BYTES + GRANULE - 1u) /
	       GRANULE;
}

/* a copy of PAGE_TOKENS tokens of a mirrored identity, on card, at the block's place of slot's identity */
static bool mirror_copy_is(const struct download_record *copy, uint32_t card,
			   uint32_t slot, uint32_t identity, bool is_upload)
{
	const uint64_t whole = (uint64_t)CONTEXT_TOKENS * TOKEN_UNIT_BYTES;
	return copy->card == card && copy->is_upload == is_upload &&
	       copy->arena == identity * MIRROR_RANGES + slot * TOKEN_STRIDE &&
	       copy->into == (slot * MIRRORED + identity) * whole &&
	       copy->bytes == (uint64_t)PAGE_TOKENS * TOKEN_UNIT_BYTES;
}

/* Two identities, each on both cards (a TP split's): the block holds each once, each card gives one, both take both */
static void test_mirrors(struct step_driver *driver,
			 struct execution_program *program)
{
	static struct session_range ranges[MIRRORED * CARDS];
	for (uint32_t index = 0; index < MIRRORED * CARDS; index++)
		ranges[index] =
			(struct session_range){ .offset = index / CARDS *
							  MIRROR_RANGES,
						.session_stride = TOKEN_STRIDE,
						.unit_count = CONTEXT_TOKENS,
						.unit_bytes = TOKEN_UNIT_BYTES,
						.unit_tokens = 1,
						.card = index % CARDS,
						.identity = index / CARDS };
	program->session_ranges = ranges;
	program->session_range_count = MIRRORED * CARDS;
	const uint64_t granules[CARDS] = { GRANULE, GRANULE },
		       budgets[CARDS] = { BUDGET_BYTES, BUDGET_BYTES };
	const uint32_t made = blocks_made;
	download_count = 0;
	expect(step_pool_attach(driver, granules, budgets, 0) == STATUS_OK &&
		       step_pool_host_attach(driver, FLUSH_TOKENS) ==
			       STATUS_OK &&
		       blocks_made == made + 1u &&
		       block_bytes == (uint64_t)SLOTS * MIRRORED *
					      CONTEXT_TOKENS * TOKEN_UNIT_BYTES,
	       "a mirrored identity takes its bytes once");
	expect(side_step(driver, LAST_SLOT, PAGE_TOKENS, FIRST_SIDE) ==
			       STATUS_OK &&
		       download_count == 1u &&
		       mirror_copy_is(&downloads[0], 0, LAST_SLOT, 0, false) &&
		       side_step(driver, LAST_SLOT, PAGE_TOKENS, SECOND_SIDE) ==
			       STATUS_OK &&
		       download_count == MIRRORED &&
		       mirror_copy_is(&downloads[1], 1u, LAST_SLOT, 1u, false),
	       "each card downloads the identity it owns alone");
	download_count = 0;
	expect(step_pool_host_page(driver, COPIED_SLOT, PAGE_TOKENS, true) ==
			       STATUS_OK &&
		       download_count == MIRRORED &&
		       mirror_copy_is(&downloads[0], 0, COPIED_SLOT, 0,
				      false) &&
		       mirror_copy_is(&downloads[1], 1u, COPIED_SLOT, 1u,
				      false),
	       "a page out too");
	download_count = 0;
	bool is_whole = step_pool_host_page(driver, COPIED_SLOT, PAGE_TOKENS,
					    false) == STATUS_OK &&
			download_count == MIRRORED * CARDS;
	for (uint32_t copy = 0; copy < MIRRORED * CARDS; copy++)
		is_whole = is_whole &&
			   mirror_copy_is(&downloads[copy], copy % CARDS,
					  COPIED_SLOT, copy / CARDS, true);
	expect(is_whole, "a page in goes to every range of each identity");
	step_pool_host_free(driver, false);
	step_pool_destroy(driver);
}

/* Whether a slot that grew to tokens, by a first call for checkpoint of them if that is not 0, and is cut back to kept
 * leaves no granule backed that nobody holds, on either card */
static bool cut_leaves_nothing(struct step_driver *driver, uint32_t checkpoint,
			       uint32_t tokens, uint32_t kept)
{
	bool is_right =
		(checkpoint == 0 ||
		 step_pool_grow(driver, CUT_SLOT, checkpoint) == STATUS_OK) &&
		step_pool_grow(driver, CUT_SLOT, tokens) == STATUS_OK;
	const uint32_t whole = step_pool_held(driver, CUT_SLOT);
	is_right = is_right &&
		   step_pool_trim(driver, CUT_SLOT, kept) == STATUS_OK &&
		   step_pool_held(driver, CUT_SLOT) < whole;
	for (uint32_t card = 0; card < CARDS; card++) {
		const uint32_t unheld =
			arena_runs_unheld(&runs[card], holds[card]);
		(void)printf(
			"step_pool_test: %u tokens cut to %u: card %u backs %u granules that nobody holds\n",
			tokens, kept, card, unheld);
		is_right = is_right && unheld == 0;
	}
	return step_pool_trim(driver, CUT_SLOT, 0) == STATUS_OK && is_right;
}

/* A slot that holds for its checkpoint holds as far as it held before, though its tokens lie within the checkpoint's
 * reach; a cut to the checkpoint then gives back all behind that. */
static void test_hold_again(struct step_driver *driver)
{
	expect(step_pool_grow(driver, CUT_SLOT, CUT_CHECKPOINT) == STATUS_OK &&
		       step_pool_grow(driver, CUT_SLOT, BACK_TOKENS) ==
			       STATUS_OK &&
		       step_pool_held(driver, CUT_SLOT) < BACK_REACH,
	       "the checkpoint's reach covers the session's tokens");
	const uint32_t before = step_pool_held(driver, CUT_SLOT);
	hold_answer = STATUS_OUT_OF_MEMORY;
	expect(step_pool_hold(driver, CUT_SLOT, BACK_REACH) ==
			       STATUS_OUT_OF_MEMORY &&
		       step_pool_held(driver, CUT_SLOT) == before,
	       "a reach that is refused changes nothing");
	hold_answer = STATUS_OK;
	expect(step_pool_hold(driver, CUT_SLOT, BACK_REACH) == STATUS_OK &&
		       step_pool_held(driver, CUT_SLOT) == BACK_REACH &&
		       holds_are(0, token_first(CUT_SLOT),
				 token_end(CUT_SLOT, BACK_REACH), 1),
	       "the slot holds that reach and nothing ahead of it");
	expect(step_pool_hold(driver, CUT_SLOT, before) == STATUS_OK &&
		       step_pool_held(driver, CUT_SLOT) == BACK_REACH,
	       "a reach it has holds nothing more");
	expect(step_pool_hold(driver, CUT_SLOT, CONTEXT_TOKENS + 1u) ==
			       STATUS_INVALID_ARGUMENT &&
		       step_pool_hold(driver, SLOTS, 1u) ==
			       STATUS_INVALID_ARGUMENT &&
		       step_pool_held(driver, CUT_SLOT) == BACK_REACH,
	       "a reach past the context is refused, and a slot past the capacity");
	expect(step_pool_trim(driver, CUT_SLOT, CUT_CHECKPOINT) == STATUS_OK &&
		       step_pool_held(driver, CUT_SLOT) == before &&
		       arena_runs_unheld(&runs[0], holds[0]) == 0 &&
		       arena_runs_unheld(&runs[1], holds[1]) == 0 &&
		       step_pool_trim(driver, CUT_SLOT, 0) == STATUS_OK,
	       "a cut to the checkpoint gives back all behind its reach");
}

static void test_primed(struct step_driver *driver)
{
	const uint64_t granules[CARDS] = { GRANULE, GRANULE },
		       budgets[CARDS] = { BUDGET_BYTES, BUDGET_BYTES };
	uint64_t base[CARDS] = { 0 }, whole[CARDS] = { 0 }, need[CARDS] = { 0 },
		 budget[CARDS] = { 0 };
	expect(step_pool_attach(driver, granules, budgets, AHEAD_TOKENS) ==
			       STATUS_OK &&
		       step_pool_need(driver, 1, base, budget) &&
		       step_pool_need(driver, CONTEXT_TOKENS, whole, budget),
	       "the original costs of the first reach and a full session");
	hold_answer = STATUS_OUT_OF_MEMORY;
	holds_answered = 0;
	expect(step_pool_prime(driver, SLOTS) == STATUS_OUT_OF_MEMORY &&
		       step_pool_held(driver, 0) == 0,
	       "a refused hold fails the open");
	hold_answer = STATUS_OK;
	expect(step_pool_prime(driver, SLOTS) == STATUS_OK &&
		       step_pool_prime(driver, SLOTS) ==
			       STATUS_INVALID_ARGUMENT &&
		       step_pool_cap(driver, 1) == STATUS_INVALID_ARGUMENT &&
		       step_pool_need(driver, 1, need, budget),
	       "prime each slot exactly once");
	for (uint32_t card = 0; card < CARDS; card++)
		expect(need[card] == 0 && budget[card] + SLOTS * base[card] ==
						  BUDGET_BYTES / GRANULE,
		       "an idle slot's first reach stays charged");
	hold_answer = STATUS_OUT_OF_MEMORY;
	const uint32_t before = drops_asked;
	for (uint32_t slot = 0; slot < SLOTS; slot++)
		expect(step_pool_trim(driver, slot, 0) == STATUS_OK &&
			       step_pool_grow(driver, slot, 1) == STATUS_OK &&
			       step_pool_held(driver, slot) ==
				       STEP_POOL_REACH_BLOCKS * AHEAD_TOKENS,
		       "reset and start need neither an unmap nor an allocation");
	hold_answer = STATUS_OK;
	expect(drops_asked == before && bytes_are_holds(driver) &&
		       step_pool_need(driver, CONTEXT_TOKENS, need, budget),
	       "every initial hold survives a reset");
	for (uint32_t card = 0; card < CARDS; card++)
		expect(need[card] + base[card] == whole[card] &&
			       need[card] <= budget[card],
		       "a whole session charges the remainder once");
	expect(step_pool_grow(driver, 0, CONTEXT_TOKENS) == STATUS_OK &&
		       step_pool_trim(driver, 0, 0) == STATUS_OK &&
		       step_pool_held(driver, 0) ==
			       STEP_POOL_REACH_BLOCKS * AHEAD_TOKENS &&
		       bytes_are_holds(driver),
	       "pressure releases only the growth");
	step_pool_destroy(driver);
}

int main(void)
{
	const struct session_range ranges[] = {
		{ .offset = TOKEN_OFFSET,
		  .session_stride = TOKEN_STRIDE,
		  .unit_count = CONTEXT_TOKENS,
		  .unit_bytes = TOKEN_UNIT_BYTES,
		  .unit_tokens = 1,
		  .card = 0,
		  .identity = TOKEN_IDENTITY },
		{ .offset = 0,
		  .session_stride = TILE_STRIDE,
		  .unit_count = TILE_UNITS,
		  .unit_bytes = TILE_BYTES,
		  .unit_tokens = TILE_TOKENS,
		  .card = 1,
		  .identity = TILE_IDENTITY },
		{ .offset = SMALL_OFFSET,
		  .session_stride = SMALL_STRIDE,
		  .unit_count = CONTEXT_TOKENS,
		  .unit_bytes = 1,
		  .unit_tokens = 1,
		  .card = 1,
		  .identity = SMALL_IDENTITY },
		{ .offset = WHOLE_OFFSET,
		  .session_stride = TOKEN_STRIDE,
		  .unit_count = 1,
		  .unit_bytes = 1,
		  .unit_tokens = 0,
		  .card = 0,
		  .identity = WHOLE_IDENTITY },
	};
	struct execution_program program = {
		.session_ranges = ranges,
		.session_range_count = sizeof(ranges) / sizeof(ranges[0]),
		.card_count = CARDS
	};
	program.limits.context_token_limit = CONTEXT_TOKENS;
	program.limits.session_capacity = SLOTS;
	const struct execution_program *programs[] = { &program };
	struct backend_operations backend = {
		.arena_hold = counted_hold,
		.arena_drop = counted_drop,
		.staging_allocate = counted_allocate,
		.staging_free = counted_free,
		.download_begin = counted_download,
		.upload_begin = counted_upload,
		.upload_wait = counted_wait
	};
	struct step_driver driver = { .backend = &backend,
				      .programs = programs,
				      .wait_limit_nanoseconds = WAIT_LIMIT };
	for (uint32_t card = 0; card < CARDS; card++)
		driver.cards[card] = &counted_cards[card];
	const uint64_t granules[CARDS] = { GRANULE, GRANULE };
	const uint64_t budgets[CARDS] = { BUDGET_BYTES, BUDGET_BYTES };
	expect(step_pool_attach(&driver, granules, budgets, AHEAD_TOKENS) ==
		       STATUS_OK,
	       "the pool attaches");
	expect(step_pool_attach(&driver, granules, budgets, AHEAD_TOKENS) ==
		       STATUS_INVALID_ARGUMENT,
	       "a second attach is refused");

	expect(cut_leaves_nothing(&driver, 0, CUT_WHOLE, CUT_BLOCK_LESS),
	       "a load's session cut by less than a block gives back what it lets go");
	expect(cut_leaves_nothing(&driver, 0, CUT_CHUNK, CUT_CHUNK_KEPT),
	       "so does a prompt whose first chunk was a block");
	expect(cut_leaves_nothing(&driver, CUT_CHECKPOINT, CUT_WHOLE,
				  CUT_CHECKPOINT),
	       "and one that came back for its checkpoint first");
	test_hold_again(&driver);

	/* one token reaches (1 / 64 + 2) x 64 = 128: card 0 8 MiB from 4 KiB, card 1 one 4 MiB tile */
	const uint32_t first_reach = STEP_POOL_REACH_BLOCKS * AHEAD_TOKENS;
	expect(step_pool_first_reach(AHEAD_TOKENS, CONTEXT_TOKENS) ==
			       first_reach &&
		       step_pool_first_reach(0, CONTEXT_TOKENS) == 1u &&
		       step_pool_first_reach(CONTEXT_TOKENS, CONTEXT_TOKENS) ==
			       CONTEXT_TOKENS,
	       "the first reach: two blocks ahead, one token without, the context at most");
	expect(step_pool_grow(&driver, 0, 1) == STATUS_OK, "slot 0 grows");
	expect(holds_are(0, token_first(0), token_end(0, first_reach), 1),
	       "card 0 holds slot 0's reach, the ranges that do not grow none");
	expect(holds_are(1, 0, TILE_BYTES / GRANULE, 1),
	       "card 1 holds slot 0's first tile");
	expect(step_pool_grow(&driver, 0, first_reach) == STATUS_OK &&
		       holds_are(0, token_first(0), token_end(0, first_reach),
				 1),
	       "a step within the reach holds nothing more");

	uint64_t need[CARDS] = { 0 }, budget[CARDS] = { 0 };
	expect(step_pool_need(&driver, 1, need, budget) &&
		       need[0] == (uint64_t)first_reach * TOKEN_UNIT_BYTES /
						  GRANULE +
					  1u &&
		       need[1] == TILE_BYTES / GRANULE + 1u &&
		       budget[0] == BUDGET_BYTES / GRANULE,
	       "need counts a slot's granules and a shared one more");

	/* A reader still uses the first reach. Plant a double hold and an early release together.
	 * The byte counter cannot see this pair, the per-granule check must. */
	const uint64_t first = token_first(0),
		       last = token_end(0, first_reach) - 1u;
	holds[0][first]++;
	holds[0][last]--;
	expect(bytes_are_holds(&driver) && !holds_are(0, first, last + 1u, 1),
	       "a repeated page cannot hide a released page of the same size");
	holds[0][first]--;
	holds[0][last]++;
	const uint32_t before_growth = drops_asked;
	/* slot 0 to the context's end shares its last granule with slot 1's first */
	expect(step_pool_grow(&driver, 0, CONTEXT_TOKENS) == STATUS_OK &&
		       step_pool_grow(&driver, 1, 1) == STATUS_OK,
	       "slot 0 grows to the context, slot 1 begins");
	expect(drops_asked == before_growth && holds[0][first] == 1u &&
		       holds[0][last] == 1u,
	       "growth never releases or remaps the reader's first or last page");
	const uint64_t shared = token_first(1);
	expect(token_end(0, CONTEXT_TOKENS) == shared + 1u &&
		       holds[0][shared] == SHARED_HOLDS &&
		       bytes_are_holds(&driver),
	       "the granule two slots share is held by each, and counted for each");
	expect(holds[1][(uint64_t)TILE_UNITS * TILE_BYTES / GRANULE - 1u] ==
			       1u &&
		       holds[1][(uint64_t)TILE_UNITS * TILE_BYTES / GRANULE] ==
			       0u &&
		       holds[1][TILE_STRIDE / GRANULE] == 1u,
	       "card 1's slot 0 holds its tiles, slot 1 from its stride");

	/* a refused hold changes nothing; a device error fails the driver */
	hold_answer = STATUS_OUT_OF_MEMORY;
	expect(step_pool_grow(&driver, LAST_SLOT, 1) == STATUS_OUT_OF_MEMORY &&
		       holds[0][token_first(LAST_SLOT)] == 0u &&
		       driver.failure == STATUS_OK,
	       "a refused hold holds nothing");
	/* the second range is refused: what the first took goes back, for an empty slot and one that grows on */
	holds_answered = 1u;
	expect(step_pool_grow(&driver, LAST_SLOT, 1) == STATUS_OUT_OF_MEMORY &&
		       holds_answered == 0 &&
		       holds[0][token_first(LAST_SLOT)] == 0u &&
		       bytes_are_holds(&driver) &&
		       step_pool_held(&driver, LAST_SLOT) == 0,
	       "a hold refused part way leaves nothing of the grow");
	const uint64_t second_end = token_end(1, first_reach);
	holds_answered = 1u;
	expect(step_pool_grow(&driver, 1, CONTEXT_TOKENS) ==
			       STATUS_OUT_OF_MEMORY &&
		       holds_answered == 0 && holds[0][second_end] == 0u &&
		       holds[0][second_end - 1u] == 1u &&
		       bytes_are_holds(&driver) &&
		       step_pool_held(&driver, 1) == first_reach,
	       "a slot keeps what it held before it");
	hold_answer = STATUS_DEVICE_ERROR;
	expect(step_pool_grow(&driver, LAST_SLOT, 1) == STATUS_DEVICE_ERROR &&
		       driver.failure == STATUS_DEVICE_ERROR &&
		       bytes_are_holds(&driver),
	       "a device error fails the driver and counts nothing");
	/* from then on no card is asked, for a slot that needs a hold or for one that needs none */
	hold_answer = STATUS_OK;
	expect(step_pool_grow(&driver, LAST_SLOT, 1) == STATUS_DEVICE_ERROR &&
		       holds[0][token_first(LAST_SLOT)] == 0u &&
		       step_pool_grow(&driver, 1, 1) == STATUS_DEVICE_ERROR &&
		       bytes_are_holds(&driver),
	       "a failed driver's cards are asked for no hold");
	driver.failure = STATUS_OK;

	/* rows grow their slots; a row of no session grows none */
	const struct step_row_record rows[] = {
		{ .session_slot = LAST_SLOT, .position = TILE_TOKENS },
		{ .session_slot = STEP_NO_SESSION, .position = CONTEXT_TOKENS }
	};
	expect(step_pool_rows(&driver, rows, ROW_COUNT) == STATUS_OK &&
		       holds[1][(LAST_SLOT * TILE_STRIDE) / GRANULE] == 1u,
	       "a row grows its slot");

	/* a card that hangs: the driver fails with the first drop, what the slot holds stays and nothing asks again */
	const uint32_t whole = step_pool_held(&driver, 0);
	drop_answer = STATUS_TIMED_OUT;
	drops_asked = 0;
	expect(step_pool_trim(&driver, 0, 0) == STATUS_TIMED_OUT &&
		       driver.failure == STATUS_TIMED_OUT &&
		       drop_limit == WAIT_LIMIT &&
		       step_pool_trim(&driver, 1, 0) == STATUS_TIMED_OUT &&
		       drops_asked == 1u,
	       "one drop waits, within the driver's limit");
	expect(whole != 0 && step_pool_held(&driver, 0) == whole &&
		       step_pool_held(&driver, 1) != 0 &&
		       bytes_are_holds(&driver),
	       "and every slot keeps what it held");
	drop_answer = STATUS_OK;
	driver.failure = STATUS_OK;

	/* trims: slot 0 to its first reach, then everything */
	expect(step_pool_trim(&driver, 0, 1) == STATUS_OK &&
		       holds[0][shared] == 1u &&
		       holds[0][token_end(0, first_reach)] == 0u &&
		       holds[0][token_end(0, first_reach) - 1u] == 1u &&
		       bytes_are_holds(&driver),
	       "a trim keeps the reach of its tokens and the shared granule's other hold");
	for (uint32_t slot = 0; slot < SLOTS; slot++)
		expect(step_pool_trim(&driver, slot, 0) == STATUS_OK,
		       "a slot discards");
	expect(holds_are(0, 0, 0, 0) && holds_are(1, 0, 0, 0) &&
		       step_pool_card_bytes(&driver, 0, NULL) == 0 &&
		       step_pool_card_bytes(&driver, 1, NULL) == 0,
	       "every hold given back");
	expect(step_pool_grow(&driver, 0, 1) == STATUS_OK &&
		       holds_are(0, token_first(0), token_end(0, first_reach),
				 1),
	       "a discarded slot grows again from its first granule");
	expect(step_pool_grow(&driver, SLOTS, 1) == STATUS_INVALID_ARGUMENT,
	       "a slot past the capacity is refused");

	/* a session's first step is one token's need, the fit's floor of step_pool_first_reach tokens a slot
	 * (cli_fit.c's elastic_floor_tokens) by the same count: never the first reach's own reach */
	uint64_t fit_floor[CARDS] = { 0 }, twice[CARDS] = { 0 };
	for (size_t index = 0; index < sizeof(ranges) / sizeof(ranges[0]);
	     index++)
		fit_floor[ranges[index].card] +=
			session_range_grows(&ranges[index]) ?
				session_range_granules(
					&ranges[index],
					step_pool_first_reach(AHEAD_TOKENS,
							      CONTEXT_TOKENS),
					GRANULE) :
				0;
	expect(step_pool_need(&driver, 1, need, budget) &&
		       need[0] == fit_floor[0] && need[1] == fit_floor[1] &&
		       step_pool_need(&driver, first_reach, twice, budget) &&
		       twice[0] > need[0],
	       "a first step's need is the fit's floor, below the first reach's reach");
	expect(step_pool_sessions_backed(&driver, 1) == BUDGET_SESSIONS_CARD_0,
	       "the budgets back 20 first steps: card 0's 100 granules of 5");
	expect(step_pool_sessions_backed(&driver, CONTEXT_TOKENS) ==
		       WHOLE_SESSIONS_CARD_0,
	       "beside one whole context of 21 granules, 15 first steps");
	uint64_t idle[CARDS] = { 0 }, filler[CARDS] = { 0 };
	expect(step_pool_cap(&driver, CAP_TOKENS) == STATUS_OK &&
		       step_pool_need(&driver, CAP_TOKENS, need, budget) &&
		       budget[0] == need[0] && budget[1] == need[1] &&
		       step_pool_sessions_backed(&driver, 1) == CAP_SESSIONS &&
		       step_pool_sessions_backed(&driver, CAP_TOKENS) == 1u &&
		       step_pool_sessions_backed(&driver, CONTEXT_TOKENS) == 0,
	       "a cap of one session's tokens backs two first steps, that session alone, and no whole context");
	expect(step_pool_need(&driver, IDLE_TOKENS, idle, budget) &&
		       step_pool_need(&driver, FILLER_TOKENS, filler, budget),
	       "the idle session's and the filler's need");
	for (uint32_t card = 0; card < CARDS; card++)
		expect(filler[card] <= budget[card] &&
			       idle[card] + filler[card] > budget[card],
		       "the filler fits alone, not beside the idle session");
	expect(step_pool_cap(&driver, 0) == STATUS_INVALID_ARGUMENT &&
		       step_pool_cap(&driver, first_reach) == STATUS_OK &&
		       step_pool_need(&driver, first_reach, need, budget) &&
		       budget[0] == need[0] && budget[1] == need[1] &&
		       budget[0] < BUDGET_BYTES / GRANULE,
	       "a cap bounds each card's budget to one session of its tokens");

	/* the host copy: a block with each slot's 640 tokens of 64 KiB and its 5 tiles; not beside a deferred mirror,
	 * whose ranges are stale until their sync (review of v0.0.16, runtime 1) */
	driver.mirror_cards = MIRROR_CARDS;
	expect(step_pool_host_attach(&driver, FLUSH_TOKENS) ==
		       STATUS_UNSUPPORTED,
	       "a deferred mirror refuses the host copy");
	driver.mirror_cards = 0;
	expect(step_pool_host_attach(&driver, 0) == STATUS_INVALID_ARGUMENT &&
		       step_pool_host_attach(&driver, FLUSH_TOKENS) ==
			       STATUS_OK &&
		       step_pool_host_attach(&driver, FLUSH_TOKENS) ==
			       STATUS_INVALID_ARGUMENT,
	       "the host copy attaches once, with a flush");
	expect(host_step(&driver, COPIED_SLOT, BELOW_FLUSH) == STATUS_OK &&
		       downloaded(COPIED_SLOT, 0, 0, 0, 0),
	       "less than a flush past the copy downloads nothing");
	expect(host_step(&driver, COPIED_SLOT, FIRST_FLUSH) == STATUS_OK &&
		       downloaded(COPIED_SLOT, 0, FIRST_FLUSH, 0,
				  FIRST_FLUSH / TILE_TOKENS),
	       "a flush downloads every unit wholly below the first row, a tile not yet whole stays");
	expect(host_step(&driver, COPIED_SLOT, WITHIN_FLUSH) == STATUS_OK &&
		       downloaded(COPIED_SLOT, 0, 0, 0, 0) &&
		       host_step(&driver, COPIED_SLOT, SECOND_FLUSH) ==
			       STATUS_OK &&
		       downloaded(COPIED_SLOT, FIRST_FLUSH, SECOND_FLUSH,
				  FIRST_FLUSH / TILE_TOKENS,
				  SECOND_FLUSH / TILE_TOKENS),
	       "the next flush goes on from the copy's end, the tile it left again");
	expect(host_step(&driver, COPIED_SLOT, REWIND_POSITION) == STATUS_OK &&
		       downloaded(COPIED_SLOT, 0, 0, 0, 0) &&
		       host_step(&driver, COPIED_SLOT, REWOUND_FLUSH) ==
			       STATUS_OK &&
		       downloaded(COPIED_SLOT, TILE_TOKENS, REWOUND_FLUSH, 1u,
				  REWOUND_FLUSH / TILE_TOKENS),
	       "a rewind copies again from the largest unit's start below it");
	step_pool_host_reset(&driver, COPIED_SLOT);
	expect(host_step(&driver, COPIED_SLOT, FIRST_FLUSH) == STATUS_OK &&
		       downloaded(COPIED_SLOT, 0, FIRST_FLUSH, 0,
				  FIRST_FLUSH / TILE_TOKENS),
	       "a reset slot (a load, a clone, a page-in) copies again from its start");
	const uint64_t copied =
		((uint64_t)FIRST_FLUSH + (SECOND_FLUSH - FIRST_FLUSH) +
		 (REWOUND_FLUSH - TILE_TOKENS) + FIRST_FLUSH) *
			TOKEN_UNIT_BYTES +
		(uint64_t)(FIRST_FLUSH / TILE_TOKENS +
			   (SECOND_FLUSH / TILE_TOKENS -
			    FIRST_FLUSH / TILE_TOKENS) +
			   (REWOUND_FLUSH / TILE_TOKENS - 1u) +
			   FIRST_FLUSH / TILE_TOKENS) *
			TILE_BYTES;
	expect(step_pool_host_bytes(&driver) == copied,
	       "the copy counts every byte it downloaded");
	expect(step_pool_host_page(&driver, COPIED_SLOT, PAGE_TOKENS, true) ==
			       STATUS_OK &&
		       downloaded(COPIED_SLOT, FIRST_FLUSH, PAGE_TOKENS,
				  FIRST_FLUSH / TILE_TOKENS, PAGE_TILES),
	       "a page out downloads what the copy lacks, the last unit too");
	expect(step_pool_host_page(&driver, COPIED_SLOT, PAGE_TOKENS, false) ==
			       STATUS_OK &&
		       copied_were(true, COPIED_SLOT, 0, PAGE_TOKENS, 0,
				   PAGE_TILES),
	       "a page in uploads every unit of the tokens from the copy");
	expect(step_pool_host_page(&driver, COPIED_SLOT, EDITED_TOKENS, true) ==
			       STATUS_OK &&
		       downloaded(COPIED_SLOT, TILE_TOKENS, EDITED_TOKENS, 1u,
				  EDITED_TILES),
	       "a page out below the copy's end downloads from the largest unit's start below it");
	expect(step_pool_host_page(&driver, SLOTS, 1u, true) ==
		       STATUS_INVALID_ARGUMENT,
	       "a slot past the capacity is refused");
	/* an overlapped pipeline's sides (review of v0.0.16, runtime 0): each queues its own card's ranges behind its
	 * half, each range holding its own copy; an edit's rewind on each side, then a page out, downloads from the
	 * largest unit's start below the edit in both */
	expect(side_step(&driver, SIDE_SLOT, FIRST_FLUSH, FIRST_SIDE) ==
			       STATUS_OK &&
		       downloaded(SIDE_SLOT, 0, FIRST_FLUSH, 0, 0) &&
		       side_step(&driver, SIDE_SLOT, FIRST_FLUSH,
				 SECOND_SIDE) == STATUS_OK &&
		       downloaded(SIDE_SLOT, 0, 0, 0,
				  FIRST_FLUSH / TILE_TOKENS),
	       "each side downloads its own card's ranges");
	expect(side_step(&driver, SIDE_SLOT, REWIND_POSITION, FIRST_SIDE) ==
			       STATUS_OK &&
		       side_step(&driver, SIDE_SLOT, REWIND_POSITION,
				 SECOND_SIDE) == STATUS_OK &&
		       downloaded(SIDE_SLOT, 0, 0, 0, 0) &&
		       step_pool_host_page(&driver, SIDE_SLOT, PAGE_TOKENS,
					   true) == STATUS_OK &&
		       downloaded(SIDE_SLOT, TILE_TOKENS, PAGE_TOKENS, 1u,
				  PAGE_TILES),
	       "an edit's rewind on each side: the page out downloads from the largest unit's start below it");
	/* a session paused, then another in its slot (runtime 0): the discard leaves the copy none of the first, so the
	 * second's page out past the first's downloads every unit of its own, as a fresh slot's */
	static uint32_t slot_tokens[SLOTS], slot_positions[SLOTS],
		slot_mirrors_from[SLOTS], slot_mirrors_to[SLOTS];
	static uint64_t slot_sequences[SLOTS];
	driver.token_counts = slot_tokens;
	driver.next_positions = slot_positions;
	driver.mirror_from = slot_mirrors_from;
	driver.mirror_to = slot_mirrors_to;
	driver.session_sequences = slot_sequences;
	expect(host_step(&driver, LAST_SLOT, FIRST_FLUSH) == STATUS_OK &&
		       downloaded(LAST_SLOT, 0, FIRST_FLUSH, 0,
				  FIRST_FLUSH / TILE_TOKENS) &&
		       step_pool_host_page(&driver, LAST_SLOT, PAGE_TOKENS,
					   true) == STATUS_OK &&
		       downloaded(LAST_SLOT, FIRST_FLUSH, PAGE_TOKENS,
				  FIRST_FLUSH / TILE_TOKENS, PAGE_TILES) &&
		       step_pool_host_page(&driver, LAST_SLOT, PAGE_TOKENS,
					   false) == STATUS_OK &&
		       copied_were(true, LAST_SLOT, 0, PAGE_TOKENS, 0,
				   PAGE_TILES),
	       "the first session pauses at 350 tokens and comes back");
	expect(step_session_discard(&driver, LAST_SLOT) == STATUS_OK &&
		       step_pool_host_page(&driver, LAST_SLOT, SECOND_FLUSH,
					   true) == STATUS_OK &&
		       downloaded(LAST_SLOT, 0, SECOND_FLUSH, 0, TILE_UNITS),
	       "the next session in the slot pauses past it: every unit of its own goes out");
	step_pool_host_free(&driver, false);
	step_pool_host_free(&driver, false);
	expect(blocks_made == 1u && blocks_freed == 1u,
	       "one block, gone with the driver's staging once");
	for (uint32_t slot = 0; slot < SLOTS; slot++)
		expect(step_pool_trim(&driver, slot, 0) == STATUS_OK,
		       "clear the test arena");
	step_pool_destroy(&driver);
	expect(driver.pool == NULL &&
		       step_pool_grow(&driver, 0, 1) == STATUS_OK &&
		       step_pool_cap(&driver, 1) == STATUS_INVALID_ARGUMENT &&
		       step_pool_card_bytes(&driver, 0, NULL) == 0,
	       "without a pool nothing is held, nor capped");
	test_primed(&driver);
	test_mirrors(&driver, &program);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
