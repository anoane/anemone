/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * step_pool.c: the elastic session pool (step.h). Slot s's growing range r (program_records.h's session_range_grows)
 * holds the granules [base / g, held_end)
 * of its card, base = r's offset + s * session_stride and g the card's granule: a granule two slots (or a slot and
 * what belongs to no session) share is held once by each (backend_seam.h's holds), so no stride changes. A slot's
 * holds reach ahead_tokens past its furthest step, rounded up to ahead_tokens: a session holds again once in
 * ahead_tokens tokens, never inside a step's own work.
 */
#include "step_driver.h"

#include <stdlib.h>
#include <string.h>

#define OK STATUS_OK

struct step_pool {
	uint64_t granule_bytes[BACKEND_MAXIMUM_CARDS];
	uint64_t budget_granules[BACKEND_MAXIMUM_CARDS];
	uint32_t ahead_tokens, grow_count;
	uint32_t *grows; /* the growing ranges' indexes in programs[0]'s session ranges */
	uint64_t *held_end; /* [slot][growing range]: the granule past its last held; 0: none */
	uint32_t *held_tokens; /* [slot]: the tokens its holds reach */
	atomic_ullong held_granules
		[BACKEND_MAXIMUM_CARDS]; /* every slot's holds, read by the stats' thread */
	/* the host copy (step_pool_host_attach): a card's page-locked block holds every slot's growing ranges whole,
	 * slot by slot (slot_bytes a slot), each range at host_offsets[growing range] of its slot's part */
	unsigned char *host[BACKEND_MAXIMUM_CARDS];
	uint64_t slot_bytes[BACKEND_MAXIMUM_CARDS];
	uint64_t *host_offsets;
	uint32_t *host_tokens; /* [slot][growing range]: the tokens whose whole units the host copy holds */
	uint32_t flush_tokens, unit_tokens_most;
	atomic_ullong
		host_bytes; /* downloaded so far, read by the stats' thread */
};

result_status step_pool_attach(struct step_driver *driver,
			       const uint64_t *granule_bytes_of_card,
			       const uint64_t *budget_bytes_of_card,
			       uint32_t ahead_tokens)
{
	if (driver == NULL || granule_bytes_of_card == NULL ||
	    budget_bytes_of_card == NULL || driver->pool != NULL ||
	    driver->backend->arena_hold == NULL ||
	    driver->backend->arena_drop == NULL || driver->sequence != 0)
		return STATUS_INVALID_ARGUMENT;
	const struct execution_program *const program = driver->programs[0];
	const uint32_t slots = (uint32_t)program->limits.session_capacity;
	struct step_pool *const pool = calloc(1, sizeof(*pool));
	result_status status = pool == NULL ? STATUS_OUT_OF_MEMORY : OK;
	for (uint32_t card = 0; status == OK && card < program->card_count;
	     card++) {
		status = granule_bytes_of_card[card] == 0 ?
				 STATUS_INVALID_ARGUMENT :
				 OK;
		pool->granule_bytes[card] = granule_bytes_of_card[card];
		pool->budget_granules[card] =
			status == OK ? budget_bytes_of_card[card] /
					       granule_bytes_of_card[card] :
				       0;
	}
	if (status == OK) {
		pool->ahead_tokens = ahead_tokens;
		pool->grows = calloc((size_t)program->session_range_count + 1u,
				     sizeof(*pool->grows));
		status = pool->grows == NULL ? STATUS_OUT_OF_MEMORY : OK;
	}
	for (uint32_t index = 0;
	     status == OK && index < program->session_range_count; index++) {
		const struct session_range *const range =
			&program->session_ranges[index];
		if (session_range_grows(range))
			pool->grows[pool->grow_count++] = index;
	}
	if (status == OK) {
		pool->held_end = calloc((size_t)slots * pool->grow_count + 1u,
					sizeof(*pool->held_end));
		pool->held_tokens =
			calloc((size_t)slots + 1u, sizeof(*pool->held_tokens));
		status = pool->held_end == NULL || pool->held_tokens == NULL ?
				 STATUS_OUT_OF_MEMORY :
				 OK;
	}
	if (status == OK) {
		driver->pool = pool;
	} else if (pool != NULL) {
		free(pool->grows);
		free(pool->held_end);
		free(pool->held_tokens);
		free(pool);
	}
	return status;
}

void step_pool_destroy(struct step_driver *driver)
{
	if (driver == NULL || driver->pool == NULL)
		return;
	free(driver->pool->grows);
	free(driver->pool->held_end);
	free(driver->pool->held_tokens);
	free(driver->pool->host_offsets);
	free(driver->pool->host_tokens);
	free(driver->pool);
	driver->pool = NULL;
}

result_status step_pool_host_attach(struct step_driver *driver,
				    uint32_t flush_tokens)
{
	struct step_pool *const pool = driver != NULL ? driver->pool : NULL;
	if (pool == NULL || flush_tokens == 0 || pool->host_tokens != NULL ||
	    driver->sequence != 0)
		return STATUS_INVALID_ARGUMENT;
	/* a deferred mirror's ranges are stale on their cards until its sync: the queue would download them stale */
	if (driver->mirror_cards != 0)
		return STATUS_UNSUPPORTED;
	const struct execution_program *const program = driver->programs[0];
	const uint32_t slots = (uint32_t)program->limits.session_capacity;
	pool->host_offsets = calloc((size_t)pool->grow_count + 1u,
				    sizeof(*pool->host_offsets));
	pool->host_tokens = calloc((size_t)slots * pool->grow_count + 1u,
				   sizeof(*pool->host_tokens));
	result_status status = pool->host_offsets == NULL ||
					       pool->host_tokens == NULL ?
				       STATUS_OUT_OF_MEMORY :
				       OK;
	for (uint32_t index = 0; status == OK && index < pool->grow_count;
	     index++) {
		const struct session_range *const range =
			&program->session_ranges[pool->grows[index]];
		pool->host_offsets[index] = pool->slot_bytes[range->card];
		pool->slot_bytes[range->card] +=
			range->unit_count * range->unit_bytes;
		pool->unit_tokens_most =
			range->unit_tokens > pool->unit_tokens_most ?
				range->unit_tokens :
				pool->unit_tokens_most;
	}
	for (uint32_t card = 0; status == OK && card < program->card_count;
	     card++)
		status = pool->slot_bytes[card] == 0 ?
				 OK :
				 driver->backend->staging_allocate(
					 pool->slot_bytes[card] * slots,
					 (void **)&pool->host[card]);
	pool->flush_tokens = flush_tokens;
	if (status != OK) {
		step_pool_host_free(driver, false);
		free(pool->host_offsets);
		free(pool->host_tokens);
		pool->host_offsets = NULL;
		pool->host_tokens = NULL;
	}
	return status;
}

void step_pool_host_free(struct step_driver *driver, bool is_read)
{
	struct step_pool *const pool = driver != NULL ? driver->pool : NULL;
	for (uint32_t card = 0; pool != NULL && card < BACKEND_MAXIMUM_CARDS;
	     card++) {
		if (pool->host[card] != NULL && is_read &&
		    driver->backend->staging_retire != NULL)
			driver->backend->staging_retire(pool->host[card]);
		else if (pool->host[card] != NULL && !is_read)
			driver->backend->staging_free(pool->host[card]);
		pool->host[card] = NULL;
	}
}

void step_pool_host_reset(struct step_driver *driver, uint32_t session_slot)
{
	struct step_driver *const owner =
		driver != NULL && driver->lane_of != NULL ? driver->lane_of :
							    driver;
	struct step_pool *const pool = owner != NULL ? owner->pool : NULL;
	if (pool != NULL && pool->host_tokens != NULL &&
	    session_slot < owner->programs[0]->limits.session_capacity)
		memset(pool->host_tokens +
			       (size_t)session_slot * pool->grow_count,
		       0, pool->grow_count * sizeof(*pool->host_tokens));
}

/* A slot's first row position in a step: its units wholly below are final (earlier steps wrote them, queued before
 * this one), its own rows' may be written again (drafts). */
static uint32_t slot_first_position(const struct step_row_record *rows,
				    uint32_t row_count, uint32_t session_slot)
{
	uint32_t first = UINT32_MAX;
	for (uint32_t row = 0; row < row_count; row++)
		first = rows[row].session_slot == session_slot &&
					(uint32_t)rows[row].position < first ?
				(uint32_t)rows[row].position :
				first;
	return first;
}

result_status step_pool_host_queue(struct step_driver *driver,
				   const struct step_row_record *rows,
				   uint32_t row_count, uint32_t card_mask)
{
	/* a decode lane's sessions and pool are its driver's; its copies go on its own queues, behind its step */
	struct step_driver *const owner =
		driver->lane_of != NULL ? driver->lane_of : driver;
	struct step_pool *const pool = owner->pool;
	if (pool == NULL || pool->host_tokens == NULL)
		return OK;
	const struct execution_program *const program = owner->programs[0];
	result_status status = OK;
	for (uint32_t row = 0; row < row_count && status == OK; row++) {
		const uint32_t slot = rows[row].session_slot;
		if (slot == STEP_NO_SESSION ||
		    (row != 0 && rows[row - 1u].session_slot == slot))
			continue; /* a slot once a run of its rows (a second run finds nothing left to copy) */
		const uint32_t first =
			slot_first_position(rows, row_count, slot);
		for (uint32_t index = 0;
		     index < pool->grow_count && status == OK; index++) {
			const struct session_range *const range =
				&program->session_ranges[pool->grows[index]];
			uint32_t *const held =
				&pool->host_tokens[(size_t)slot *
							   pool->grow_count +
						   index];
			if ((card_mask >> range->card & 1u) == 0)
				continue; /* the other side's card */
			/* a rewind: what the slot holds from there on is written again */
			*held = first < *held ? first / pool->unit_tokens_most *
							pool->unit_tokens_most :
						*held;
			if (first - *held < pool->flush_tokens)
				continue;
			const uint64_t whole = first / range->unit_tokens,
				       from = *held / range->unit_tokens,
				       to = whole < range->unit_count ?
						    whole :
						    range->unit_count;
			const uint64_t bytes =
				to > from ? (to - from) * range->unit_bytes : 0;
			status =
				bytes == 0 ?
					OK :
					step_copy_begin(
						driver, range->card,
						range->offset +
							slot * range->session_stride +
							from * range->unit_bytes,
						pool->host[range->card] +
							slot * pool->slot_bytes
									[range->card] +
							pool->host_offsets[index] +
							from * range->unit_bytes,
						bytes, true);
			(void)atomic_fetch_add_explicit(
				&pool->host_bytes, status == OK ? bytes : 0,
				memory_order_relaxed);
			*held = status == OK ? first : *held;
		}
	}
	return status;
}

bool step_pool_host_holds(const struct step_driver *driver)
{
	return driver != NULL && driver->pool != NULL &&
	       driver->pool->host_tokens != NULL;
}

result_status step_pool_host_page(struct step_driver *driver,
				  uint32_t session_slot, uint32_t token_count,
				  bool is_out)
{
	if (!step_pool_host_holds(driver) ||
	    session_slot >= driver->programs[0]->limits.session_capacity)
		return STATUS_INVALID_ARGUMENT;
	struct step_pool *const pool = driver->pool;
	const struct execution_program *const program = driver->programs[0];
	uint32_t *const holds =
		pool->host_tokens + (size_t)session_slot * pool->grow_count;
	result_status status = OK;
	for (uint32_t index = 0; index < pool->grow_count && status == OK;
	     index++) {
		const struct session_range *const range =
			&program->session_ranges[pool->grows[index]];
		/* out: from what the copy holds on, the last unit too (no step is in flight: what it holds is
		 * written); a copy past the session's tokens (an edit) holds from the largest unit's start below
		 * them */
		const uint32_t copied = holds[index] <= token_count ?
						holds[index] :
						token_count /
							pool->unit_tokens_most *
							pool->unit_tokens_most;
		const uint64_t units = step_range_units(range, token_count),
			       from = is_out ? copied / range->unit_tokens : 0;
		const uint64_t bytes =
			units > from ? (units - from) * range->unit_bytes : 0;
		status = bytes == 0 ?
				 OK :
				 step_copy_begin(
					 driver, range->card,
					 range->offset +
						 session_slot *
							 range->session_stride +
						 from * range->unit_bytes,
					 pool->host[range->card] +
						 session_slot *
							 pool->slot_bytes
								 [range->card] +
						 pool->host_offsets[index] +
						 from * range->unit_bytes,
					 bytes, is_out);
		(void)atomic_fetch_add_explicit(&pool->host_bytes,
						status == OK ? bytes : 0,
						memory_order_relaxed);
	}
	for (uint32_t card = 0; card < program->card_count; card++) {
		const result_status waited = card_wait(driver, card);
		status = status == OK ? waited : status;
	}
	for (uint32_t index = 0; index < pool->grow_count; index++)
		holds[index] = status == OK && is_out ? token_count :
							holds[index];
	return status;
}

uint64_t step_pool_host_bytes(const struct step_driver *driver)
{
	return driver == NULL || driver->pool == NULL ?
		       0 :
		       atomic_load_explicit(&driver->pool->host_bytes,
					    memory_order_relaxed);
}

/* The tokens a slot's holds reach for token_count of them: ahead_tokens on, rounded up to it, within the context. */
static uint32_t pool_reach(const struct step_driver *driver,
			   uint32_t token_count)
{
	const uint64_t ahead = driver->pool->ahead_tokens,
		       limit = driver->programs[0]->limits.context_token_limit;
	const uint64_t reach = ahead == 0 ? token_count :
					    ((uint64_t)token_count / ahead +
					     STEP_POOL_REACH_BLOCKS) *
						    ahead;
	return (uint32_t)(reach < limit ? reach : limit);
}

/* Growing range index's bytes of a slot holding reach tokens, and where they begin. */
static uint64_t pool_bytes(const struct step_driver *driver, uint32_t index,
			   uint32_t slot, uint32_t reach, uint64_t *base_out)
{
	const struct session_range *const range =
		&driver->programs[0]->session_ranges[driver->pool->grows[index]];
	*base_out = range->offset + (uint64_t)slot * range->session_stride;
	return reach == 0 ? 0 :
			    step_range_units(range, reach) * range->unit_bytes;
}

bool step_pool_need(const struct step_driver *driver, uint32_t token_count,
		    uint64_t *granules_out, uint64_t *budgets_out)
{
	if (driver == NULL || driver->pool == NULL || granules_out == NULL ||
	    budgets_out == NULL)
		return false;
	const struct step_pool *const pool = driver->pool;
	const struct execution_program *const program = driver->programs[0];
	for (uint32_t card = 0; card < program->card_count; card++) {
		granules_out[card] = 0;
		budgets_out[card] = pool->budget_granules[card];
	}
	const uint32_t reach =
		token_count == 0 ? 0 : pool_reach(driver, token_count);
	for (uint32_t index = 0; index < pool->grow_count; index++) {
		const struct session_range *const range =
			&program->session_ranges[pool->grows[index]];
		granules_out[range->card] += session_range_granules(
			range, reach, pool->granule_bytes[range->card]);
	}
	return true;
}

uint32_t step_pool_sessions_backed(const struct step_driver *driver,
				   uint32_t whole_tokens)
{
	uint64_t whole[BACKEND_MAXIMUM_CARDS] = { 0 },
		 first[BACKEND_MAXIMUM_CARDS] = { 0 },
		 budgets[BACKEND_MAXIMUM_CARDS] = { 0 };
	if (!step_pool_need(driver, whole_tokens, whole, budgets) ||
	    !step_pool_need(driver, 1, first, budgets))
		return 0;
	uint64_t backed = UINT32_MAX;
	for (uint32_t card = 0; card < driver->programs[0]->card_count;
	     card++) {
		const uint64_t sessions =
			whole[card] > budgets[card] ? 0 :
			first[card] == 0	    ? UINT32_MAX :
					   1u + (budgets[card] - whole[card]) /
							   first[card];
		backed = sessions < backed ? sessions : backed;
	}
	return (uint32_t)backed;
}

result_status step_pool_cap(struct step_driver *driver, uint32_t token_count)
{
	uint64_t need[BACKEND_MAXIMUM_CARDS] = { 0 },
		 budgets[BACKEND_MAXIMUM_CARDS] = { 0 };
	if (token_count == 0 || driver == NULL || driver->sequence != 0 ||
	    !step_pool_need(driver, token_count, need, budgets))
		return STATUS_INVALID_ARGUMENT;
	for (uint32_t card = 0; card < driver->programs[0]->card_count; card++)
		driver->pool->budget_granules[card] =
			need[card] < budgets[card] ? need[card] : budgets[card];
	return OK;
}

result_status step_pool_grow(struct step_driver *driver, uint32_t session_slot,
			     uint32_t token_count)
{
	if (driver == NULL || driver->pool == NULL)
		return OK;
	struct step_pool *const pool = driver->pool;
	const struct execution_program *const program = driver->programs[0];
	if (session_slot >= program->limits.session_capacity)
		return STATUS_INVALID_ARGUMENT;
	if (token_count <= pool->held_tokens[session_slot])
		return OK;
	const uint32_t reach = pool_reach(driver, token_count);
	result_status status = OK;
	for (uint32_t index = 0; index < pool->grow_count && status == OK;
	     index++) {
		const uint32_t card =
			program->session_ranges[pool->grows[index]].card;
		const uint64_t granule = pool->granule_bytes[card];
		uint64_t base = 0;
		const uint64_t bytes =
			pool_bytes(driver, index, session_slot, reach, &base);
		uint64_t *const held =
			&pool->held_end[(uint64_t)session_slot *
						pool->grow_count +
					index];
		const uint64_t first = base / granule,
			       end = (base + bytes + granule - 1u) / granule,
			       from = *held != 0 ? *held : first;
		if (bytes != 0 && end > from) {
			status = driver->backend->arena_hold(
				driver->cards[card], from, end - from);
			*held = status == OK ? end : *held;
			(void)atomic_fetch_add_explicit(
				&pool->held_granules[card],
				status == OK ? end - from : 0,
				memory_order_relaxed);
		}
	}
	pool->held_tokens[session_slot] =
		status == OK ? reach : pool->held_tokens[session_slot];
	driver->failure = status == STATUS_DEVICE_ERROR ? status :
							  driver->failure;
	return status;
}

result_status step_pool_trim(struct step_driver *driver, uint32_t session_slot,
			     uint32_t token_count)
{
	if (driver == NULL || driver->pool == NULL)
		return OK;
	struct step_pool *const pool = driver->pool;
	const struct execution_program *const program = driver->programs[0];
	if (session_slot >= program->limits.session_capacity)
		return STATUS_INVALID_ARGUMENT;
	const uint32_t reach =
		token_count == 0 ? 0 : pool_reach(driver, token_count);
	if (reach >= pool->held_tokens[session_slot])
		return OK;
	result_status status = OK;
	for (uint32_t index = 0; index < pool->grow_count && status == OK;
	     index++) {
		const uint32_t card =
			program->session_ranges[pool->grows[index]].card;
		const uint64_t granule = pool->granule_bytes[card];
		uint64_t base = 0;
		const uint64_t bytes =
			pool_bytes(driver, index, session_slot, reach, &base);
		uint64_t *const held =
			&pool->held_end[(uint64_t)session_slot *
						pool->grow_count +
					index];
		const uint64_t first = base / granule,
			       kept = bytes == 0 ? first :
						   (base + bytes + granule -
						    1u) / granule;
		if (*held > kept) {
			status = driver->backend->arena_drop(
				driver->cards[card], kept, *held - kept);
			(void)atomic_fetch_sub_explicit(
				&pool->held_granules[card],
				status == OK ? *held - kept : 0,
				memory_order_relaxed);
			*held = status != OK ? *held : kept == first ? 0 : kept;
		}
	}
	pool->held_tokens[session_slot] =
		status == OK ? reach : pool->held_tokens[session_slot];
	driver->failure = status == STATUS_DEVICE_ERROR ? status :
							  driver->failure;
	return status;
}

uint32_t step_pool_held(const struct step_driver *driver, uint32_t session_slot)
{
	return driver == NULL || driver->pool == NULL ||
			       session_slot >=
				       driver->programs[0]
					       ->limits.session_capacity ?
		       0 :
		       driver->pool->held_tokens[session_slot];
}

uint64_t step_pool_card_bytes(const struct step_driver *driver, uint32_t card,
			      uint64_t *budget_out)
{
	struct step_pool *const pool =
		driver == NULL || card >= BACKEND_MAXIMUM_CARDS ? NULL :
								  driver->pool;
	if (budget_out != NULL)
		*budget_out = pool == NULL ? 0 :
					     pool->budget_granules[card] *
						     pool->granule_bytes[card];
	return pool == NULL ? 0 :
			      atomic_load_explicit(&pool->held_granules[card],
						   memory_order_relaxed) *
				      pool->granule_bytes[card];
}

result_status step_pool_rows(struct step_driver *driver,
			     const struct step_row_record *rows,
			     uint32_t row_count)
{
	/* a decode lane's sessions are its driver's: one thread submits to both */
	struct step_driver *const owner =
		driver->lane_of != NULL ? driver->lane_of : driver;
	result_status status = OK;
	for (uint32_t row = 0;
	     owner->pool != NULL && row < row_count && status == OK; row++)
		status = rows[row].session_slot == STEP_NO_SESSION ?
				 OK :
				 step_pool_grow(owner, rows[row].session_slot,
						(uint32_t)rows[row].position +
							1u);
	return status;
}
