/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Private table uploads for interleaved WIDE fronts. The scheduler may
 * forecast one more contiguous front, but never commits it. A different
 * admission, discontinuity or prefix restore discards the forecast.
 * Ordinary steps and writers do not use these arena ranges or queues.
 * Rows from RAM are gathered and uploaded at the request. Rows from a
 * drive are only asked for there, for all cards at once, each card with a
 * step record of its own, and uploaded when the front reads the table: the
 * drives work while the cards do. */
#include <stdlib.h>
#include "step_driver.h"
#include "engine/engram/engram_step.h"
#include "common/checked_size.h"

#define TABLES 2u
#define BANKS 2u
#define HALVES 2u
#define TRY(expr)                                     \
	do {                                          \
		const result_status status_ = (expr); \
		if (status_ != STATUS_OK)             \
			return status_;               \
	} while (0)

struct table_copy {
	uint64_t admission;
	uint32_t slot, first, count, bank;
	uint64_t ticket[BANKS][BACKEND_MAXIMUM_CARDS];
	struct engram_step *step[BACKEND_MAXIMUM_CARDS]; /* tables on a drive */
	bool reading; /* asked of the drives, not uploaded yet */
};

struct step_front_transfers {
	void *pinned;
	struct device_card *queue[BACKEND_MAXIMUM_CARDS];
	struct table_copy copy[TABLES];
};

void step_front_transfers_reset(struct step_front *front)
{
	if (front->transfers)
		for (uint32_t t = 0; t < TABLES; t++)
			front->transfers->copy[t].count = 0;
}

void step_front_transfers_close(struct step_driver *driver,
				struct step_front *front)
{
	struct step_front_transfers *const feeds = front->transfers;
	if (!feeds)
		return;
	const struct backend_operations *ops = driver->backend;
	bool drained = true;
	struct counted_wait wait = { 0 };
	for (uint32_t t = 0; t < TABLES; t++)
		for (uint32_t r = 0; r < front->program.wide->card_count; r++)
			if (!engram_step_destroy_within(feeds->copy[t].step[r],
							&wait))
				drained = false;
	for (uint32_t r = 0; r < front->program.wide->card_count; r++)
		if (feeds->queue[r] &&
		    !ops->card_close(feeds->queue[r],
				     driver->wait_limit_nanoseconds))
			drained = false;
	/* A failed close can leave a reader, a failed I/O drain a writer. */
	if (drained)
		ops->staging_free(feeds->pinned);
	free(feeds);
	front->transfers = NULL;
}

/* Index into the chronological rows, including the previous front for
 * lookahead. Just this table is gathered, or read into out by step. */
static MUST_CHECK result_status gather(struct step_driver *driver,
				       uint32_t table, uint32_t start,
				       uint32_t card, uint32_t count,
				       struct engram_step *step,
				       unsigned char *out)
{
	const struct step_front *front = driver->front;
	const uint32_t span = front->program.wide->row_count / HALVES;
	const uint32_t stride = driver->table_count * driver->rows_per_token;
	for (uint32_t i = 0; i < count; i += span)
		TRY(step_row_ids(driver, front->rows,
				 start + card * span +
					 i * front->program.wide->card_count,
				 span, driver->row_ids + (uint64_t)i * stride));
	if (step) {
		unsigned char *dest[ENGRAM_MAXIMUM_TABLES] = { NULL };
		dest[table] = out;
		return engram_step_issue(step, driver->row_ids, count, dest);
	}
	const uint32_t n = driver->rows_per_token;
	const uint64_t *ids = driver->row_ids + (uint64_t)table * n;
	for (uint32_t i = 0; i < count; i++)
		engram_prefetch_entry(driver->engram, table,
				      ids + (uint64_t)i * stride, n);
	for (uint32_t i = 0; i < count; i++)
		TRY(engram_gather_entry(
			driver->engram, table, ids + (uint64_t)i * stride, n,
			out + (uint64_t)i * n * driver->engram_row_bytes));
	return STATUS_OK;
}

/* One card's share of a table, from the bank that is being filled */
static MUST_CHECK result_status upload(struct step_driver *driver,
				       uint32_t table, uint32_t card)
{
	const struct step_front *const front = driver->front;
	struct step_front_transfers *const feeds = front->transfers;
	struct table_copy *const copy = feeds->copy + table;
	const struct step_front_supply *const supply = front->program.supply;
	const uint32_t cards = front->program.wide->card_count;
	const uint64_t size = supply->table_bytes;
	struct device_card *const queue = feeds->queue[card];
	TRY(driver->backend->upload_begin(
		queue, supply->offset[card] + table * size,
		(unsigned char *)feeds->pinned +
			((copy->bank * TABLES + table) * cards + card) * size,
		(uint64_t)(copy->count / cards) * driver->rows_per_token *
			driver->engram_row_bytes,
		&copy->ticket[copy->bank][card]));
	return driver->backend->mark_record(queue, table);
}

/* The drives' rows of a table, once they are all in place. An error leaves
 * nothing a later front could take; its next issue drains what is out. */
static MUST_CHECK result_status land(struct step_driver *driver, uint32_t table)
{
	struct table_copy *const copy = driver->front->transfers->copy + table;
	if (!copy->reading)
		return STATUS_OK;
	copy->reading = false;
	struct counted_wait wait = { 0 };
	result_status status = STATUS_OK;
	for (uint32_t r = 0;
	     r < driver->front->program.wide->card_count && status == STATUS_OK;
	     r++) {
		status = engram_step_wait_within(copy->step[r], table, &wait);
		if (status == STATUS_OK)
			status = upload(driver, table, r);
	}
	if (status != STATUS_OK)
		copy->count = 0;
	return status;
}

static MUST_CHECK result_status issue(struct step_driver *driver,
				      uint32_t table, uint32_t start,
				      uint32_t count)
{
	const struct step_front *front = driver->front;
	struct step_front_transfers *const feeds = front->transfers;
	struct table_copy *const copy = feeds->copy + table;
	const struct step_front_supply *const supply = front->program.supply;
	const struct step_row_record *const row = front->rows + start;
	const uint32_t first = (uint32_t)row->position;
	if (copy->count == count && copy->admission == front->admission &&
	    copy->first == first && copy->slot == row->session_slot)
		return STATUS_OK;
	copy->count = 0;
	copy->reading = false;
	const uint32_t cards = front->program.wide->card_count;
	const uint32_t local = count / cards;
	const uint64_t size = supply->table_bytes;
	const uint64_t bytes = (uint64_t)local * driver->rows_per_token *
			       driver->engram_row_bytes;
	if (!local || bytes > size ||
	    local % (front->program.wide->row_count / HALVES) ||
	    local * cards != count)
		return STATUS_INVALID_ARGUMENT;
	copy->bank = (copy->bank + 1u) % BANKS;
	copy->admission = front->admission;
	copy->slot = row->session_slot;
	copy->first = first;
	copy->count = count;
	result_status status = STATUS_OK;
	for (uint32_t r = 0; r < cards && status == STATUS_OK; r++) {
		const uint64_t ticket = copy->ticket[copy->bank][r];
		/* Retire only the previous reader of this pinned range. */
		if (ticket)
			status = driver->backend->upload_wait(
				feeds->queue[r], ticket,
				driver->wait_limit_nanoseconds);
		if (status == STATUS_OK)
			status = gather(
				driver, table, start, r, local, copy->step[r],
				(unsigned char *)feeds->pinned +
					((copy->bank * TABLES + table) * cards +
					 r) * size);
		if (status == STATUS_OK && !copy->step[r])
			status = upload(driver, table, r);
	}
	if (status != STATUS_OK)
		copy->count = 0;
	else
		copy->reading = copy->step[0] != NULL;
	return status;
}

static MUST_CHECK result_status request(void *context, uint32_t table,
					enum step_table_use use)
{
	struct step_driver *driver = context;
	const struct step_front *front = driver->front;
	if (table >= TABLES)
		return STATUS_INVALID_ARGUMENT;
	if (use == STEP_TABLE_NEXT) {
		if (!front->lookahead)
			return STATUS_OK;
		if (front->lookahead > front->capacity)
			return STATUS_INVALID_ARGUMENT;
		return issue(driver, table, front->count, front->lookahead);
	}
	TRY(issue(driver, table, 0,
		  front->count == STEP_FRONT_MOVED_ROWS ?
			  front->count + STEP_FULL_GRANULE_ROWS :
			  front->count));
	if (use != STEP_TABLE_CONSUME)
		return STATUS_OK;
	TRY(land(driver, table));
	for (uint32_t r = 0; r < front->program.wide->card_count; r++)
		TRY(driver->backend->mark_follow(
			driver->cards[r], front->transfers->queue[r], table));
	return STATUS_OK;
}

result_status step_front_transfers_open(struct step_driver *driver,
					struct step_front *front)
{
	const struct backend_operations *ops = driver->backend;
	const struct execution_program *wide = front->program.wide;
	struct step_front_supply *supply = front->program.supply;
	const uint64_t size = (uint64_t)wide->row_count *
			      driver->rows_per_token * driver->engram_row_bytes;
	if (!driver->engram || driver->table_count != TABLES ||
	    !front->program.interleaved_halves || !ops->queue_open ||
	    !ops->mark_record || !ops->mark_follow || !size ||
	    supply->table_bytes != size)
		return STATUS_UNSUPPORTED;
	front->transfers = calloc(1, sizeof(*front->transfers));
	if (!front->transfers)
		return STATUS_OUT_OF_MEMORY;
	const uint64_t total =
		size_multiply(size, (size_t)BANKS * TABLES * wide->card_count);
	TRY(ops->staging_allocate(total, &front->transfers->pinned));
	for (uint32_t r = 0; r < wide->card_count; r++) {
		if (size_add(supply->offset[r], TABLES * size) >
		    wide->cards[r].arena_byte_count)
			return STATUS_UNSUPPORTED;
		TRY(ops->queue_open(driver->cards[r], BACKEND_QUEUE_IMAGES,
				    &front->transfers->queue[r]));
		for (uint32_t t = 0; driver->engram_step && t < TABLES; t++)
			TRY(engram_step_create_front(
				engram_steps_of(driver->engram),
				&front->transfers->copy[t].step[r]));
	}
	supply->context = driver;
	supply->request = request;
	return STATUS_OK;
}
