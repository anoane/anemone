/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * step_snapshot.c: the bytes of a session between the cards and the caller's file (step.h's snapshots and the elastic
 * pool's pages). Their order is the program's session ranges', each identity once; they move in pieces, half the
 * session block at a time: while one half is copied from or to its cards, all of them at once, a few threads have the
 * other half with the caller's function. The pieces are taken card by card in turn, so that no card waits for
 * another's. Nothing of it outlives the call; with no thread to be had the calling one does their work too.
 */
#include <pthread.h>
#include <stdlib.h>

#include "common/hooks.h"
#include "step_driver.h"

#define OK STATUS_OK
#define THEN(call) (status != OK ? status : (call))
#define HALVES 2u
#define HALF_PIECES (STEP_SESSION_PIECES / HALVES)
#define MOVER_THREADS \
	7u /* with the calling one, as many as a half has pieces */

/* Bytes of one identity, which its ranges first to last - 1 hold */
struct piece {
	uint64_t byte_offset; /* from the first byte moved */
	uint64_t into; /* from the start of the slot's range */
	uint32_t byte_count, first, last;
	uint32_t turn; /* how many pieces of its card come before it */
};

struct movers {
	step_bytes_function move;
	void *context;
	unsigned char *block;
	const struct piece *pieces;
	pthread_mutex_t lock;
	pthread_cond_t changed;
	uint32_t offered, taken; /* the pieces below them */
	uint32_t left[HALVES]; /* of those offered of each half, how many are not through */
	bool has_failed, is_ending;
};

static unsigned char *piece_bytes(const struct movers *movers, uint32_t piece)
{
	return movers->block + (uint64_t)(piece % STEP_SESSION_PIECES) *
				       STEP_SESSION_PIECE_BYTES;
}

/* The next offered piece through the caller's function, the lock held on entry and on return; false if none waits. */
static bool one_moved(struct movers *movers)
{
	if (movers->taken == movers->offered)
		return false;
	const uint32_t index = movers->taken++;
	const struct piece *const piece = &movers->pieces[index];
	const bool skips = movers->has_failed;
	(void)pthread_mutex_unlock(&movers->lock);
	const bool is_moved = skips ||
			      movers->move(movers->context, piece->byte_offset,
					   piece_bytes(movers, index),
					   piece->byte_count);
	(void)pthread_mutex_lock(&movers->lock);
	movers->has_failed = movers->has_failed || !is_moved;
	movers->left[index / HALF_PIECES % HALVES]--;
	(void)pthread_cond_broadcast(&movers->changed);
	return true;
}

static void *mover_main(void *argument)
{
	struct movers *const movers = argument;
	(void)pthread_mutex_lock(&movers->lock);
	while (!movers->is_ending)
		if (!one_moved(movers))
			(void)pthread_cond_wait(&movers->changed,
						&movers->lock);
	(void)pthread_mutex_unlock(&movers->lock);
	return NULL;
}

/* The pieces [begin, end), one half of the block, are the movers'. */
static void half_offered(struct movers *movers, uint32_t begin, uint32_t end)
{
	if (begin >= end)
		return;
	(void)pthread_mutex_lock(&movers->lock);
	movers->left[begin / HALF_PIECES % HALVES] = end - begin;
	movers->offered = end;
	(void)pthread_cond_broadcast(&movers->changed);
	(void)pthread_mutex_unlock(&movers->lock);
}

/* Waits until a half's pieces are through, taking pieces meanwhile. */
MUST_CHECK static result_status half_done(struct movers *movers, uint32_t half)
{
	(void)pthread_mutex_lock(&movers->lock);
	while (movers->left[half] != 0)
		if (!one_moved(movers))
			(void)pthread_cond_wait(&movers->changed,
						&movers->lock);
	const bool has_failed = movers->has_failed;
	(void)pthread_mutex_unlock(&movers->lock);
	return has_failed ? STATUS_INPUT_OUTPUT_ERROR : OK;
}

/* The pieces [begin, end) between the block and their cards, waited for: a load's into every range of the identity,
 * a save's from its first. */
MUST_CHECK static result_status half_copied(struct step_driver *driver,
					    const struct movers *movers,
					    uint32_t slot, uint32_t begin,
					    uint32_t end, bool is_load)
{
	const struct session_range *const ranges =
		driver->programs[0]->session_ranges;
	result_status status = OK;
	uint32_t cards = 0;
	for (uint32_t index = begin; index < end; index++) {
		const struct piece *const piece = &movers->pieces[index];
		const uint32_t last = is_load ? piece->last : piece->first + 1u;
		for (uint32_t at = piece->first; at < last; at++) {
			const struct session_range *const range = &ranges[at];
			const uint32_t card = range->card;
			const uint64_t arena = range->offset +
					       slot * range->session_stride +
					       piece->into;
			status = THEN(step_copy_begin(
				driver, card, arena, piece_bytes(movers, index),
				piece->byte_count, !is_load));
			cards |= 1u << card;
		}
	}
	for (uint32_t card = 0; card < BACKEND_MAXIMUM_CARDS; card++)
		if ((cards >> card & 1u) != 0)
			status = THEN(card_wait(driver, card));
	return status;
}

MUST_CHECK static result_status pieces_moved(struct step_driver *driver,
					     struct movers *movers,
					     uint32_t slot, uint32_t count,
					     bool is_load)
{
	result_status status = OK;
	if (is_load)
		half_offered(movers, 0,
			     count < HALF_PIECES ? count : HALF_PIECES);
	for (uint32_t begin = 0; begin < count && status == OK;
	     begin += HALF_PIECES) {
		const uint32_t half = begin / HALF_PIECES % HALVES;
		const uint32_t left = count - begin;
		const uint32_t end =
			begin + (left < HALF_PIECES ? left : HALF_PIECES);
		const uint32_t next_left = count - end;
		/* the next half is read while this one goes up, or this one written while the next comes down */
		if (is_load)
			half_offered(movers, end,
				     end + (next_left < HALF_PIECES ?
						    next_left :
						    HALF_PIECES));
		status = half_done(movers, half);
		status = THEN(
			half_copied(driver, movers, slot, begin, end, is_load));
		if (!is_load && status == OK)
			half_offered(movers, begin, end);
	}
	for (uint32_t half = 0; half < HALVES; half++)
		status = THEN(half_done(movers, half));
	return status;
}

static int piece_order(const void *first, const void *second)
{
	const struct piece *const a = first, *const b = second;
	return a->turn != b->turn ? (a->turn < b->turn ? -1 : 1) :
				    (a->byte_offset > b->byte_offset) -
					    (a->byte_offset < b->byte_offset);
}

/* The pieces of token_count tokens into pieces, or only counted when that is NULL. */
static uint32_t pieces_made(const struct step_driver *driver,
			    uint32_t token_count, bool is_growing_only,
			    struct piece *pieces)
{
	const struct execution_program *const program = driver->programs[0];
	const struct session_range *const ranges = program->session_ranges;
	uint32_t turns[BACKEND_MAXIMUM_CARDS] = { 0 }, count = 0;
	uint64_t byte_offset = 0;
	for (uint32_t first = 0, last = 0; first < program->session_range_count;
	     first = last) {
		for (last = first + 1u;
		     last < program->session_range_count &&
		     ranges[last].identity == ranges[first].identity;
		     last++) {
		}
		if (is_growing_only && !session_range_grows(&ranges[first]))
			continue;
		const uint64_t total =
			step_range_units(&ranges[first], token_count) *
			ranges[first].unit_bytes;
		for (uint64_t into = 0; into < total;
		     into += STEP_SESSION_PIECE_BYTES, count++) {
			const uint64_t left = total - into;
			const uint64_t bytes = left < STEP_SESSION_PIECE_BYTES ?
						       left :
						       STEP_SESSION_PIECE_BYTES;
			if (pieces != NULL)
				pieces[count] = (struct piece){
					.byte_offset = byte_offset,
					.into = into,
					.byte_count = (uint32_t)bytes,
					.first = first,
					.last = last,
					.turn = turns[ranges[first].card]++
				};
			byte_offset += bytes;
		}
	}
	return count;
}

result_status step_snapshot_move(struct step_driver *driver, uint32_t slot,
				 uint32_t token_count, step_bytes_function move,
				 void *context, bool is_load,
				 bool is_growing_only)
{
	const uint32_t count =
		pieces_made(driver, token_count, is_growing_only, NULL);
	if (count == 0)
		return OK;
	struct piece *const pieces = calloc(count, sizeof(*pieces));
	if (pieces == NULL)
		return STATUS_OUT_OF_MEMORY;
	result_status status = driver->session_block != NULL ?
				       OK :
				       driver->backend->staging_allocate(
					       STEP_SESSION_STAGING_BYTES,
					       (void **)&driver->session_block);
	if (status != OK) {
		free(pieces);
		return status;
	}
	(void)pieces_made(driver, token_count, is_growing_only, pieces);
	qsort(pieces, count, sizeof(*pieces), piece_order);
	struct movers movers = { .move = move,
				 .context = context,
				 .block = driver->session_block,
				 .pieces = pieces };
	pthread_t threads[MOVER_THREADS];
	uint32_t thread_count = 0;
	(void)pthread_mutex_init(&movers.lock, NULL);
	(void)pthread_cond_init(&movers.changed, NULL);
	while (thread_count < MOVER_THREADS && thread_count + 1u < count &&
	       !FAULT_POINT(snapshot_thread) &&
	       pthread_create(&threads[thread_count], NULL, mover_main,
			      &movers) == 0)
		thread_count++;
	status = pieces_moved(driver, &movers, slot, count, is_load);
	(void)pthread_mutex_lock(&movers.lock);
	movers.is_ending = true;
	(void)pthread_cond_broadcast(&movers.changed);
	(void)pthread_mutex_unlock(&movers.lock);
	while (thread_count > 0)
		(void)pthread_join(threads[--thread_count], NULL);
	(void)pthread_cond_destroy(&movers.changed);
	(void)pthread_mutex_destroy(&movers.lock);
	free(pieces);
	return status;
}
