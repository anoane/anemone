/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * step_snapshot.c: the bytes of a session between the cards and the caller's file (step.h's moves and the elastic
 * pool's pages). Their order is the program's session ranges', each identity once; they move in pieces, a part of the
 * move's block at a time: while one part is copied from or to its cards, all of them at once, a few threads have the
 * others with the caller's function. The parts go round the block, so a load is read ahead by all of it, and a save's
 * bytes wait there for their disk, while steps run. The pieces are taken card by card in turn, so that no card waits
 * for another's.
 *
 * The driver's thread copies and never calls the caller's function (unless no thread is to be had), so a disk that
 * does not answer keeps the move's own threads alone: step_snapshot_advance copies one part once its pieces are
 * through, and answers STATUS_BUSY_VALUE for the rest. A move without a byte moved in its time limit fails. What its
 * threads may still write to, the move with its block of STEP_MOVE_BLOCK_BYTES, its descriptor and its at most
 * MOVER_THREADS threads, then stays with them (hung) until they are back; the next move begun takes it down. No file's
 * move begins beside STEP_MOVES_HUNG_MOST of them, so no more than those are ever kept, however many requests come.
 * The last thread to leave gives the caller's context back, which may close a file and wait for its disk as a write.
 */
#include <errno.h>
#include <pthread.h>
#include <stdlib.h>

#include "common/hooks.h"
#include "step_driver.h"

#define OK STATUS_OK
#define THEN(call) (status != OK ? status : (call))
#define PARTS 8u
#define PART_PIECES (STEP_MOVE_PIECES / PARTS)
#define MOVER_THREADS PART_PIECES
/* The caller's function gets a load's piece in calls of so many bytes, a save's piece whole: a file's writers take
 * turns, and four times the turns make a save longer. A move without progress is judged by its calls. */
#define LOAD_CALL_BYTES (1ull << 20u)
_Static_assert(STEP_SESSION_PIECE_BYTES % LOAD_CALL_BYTES == 0,
	       "a piece is whole calls");
/* How long after a move's end a thread may still be on its way out before the move counts as hung, and how long the
 * driver's end waits for them all. No end of a move waits: every step waits for the driver's thread. */
#define END_NANOSECONDS 200000000ull

/* Bytes of one identity, which its ranges first to last - 1 hold; the last piece has none (the move's end) */
struct piece {
	uint64_t byte_offset; /* from the first byte moved */
	uint64_t into; /* from the start of the slot's range */
	uint32_t byte_count, first, last;
	uint32_t turn; /* how many pieces of its card come before it */
};

struct step_move {
	struct step_move_request request;
	struct step_move *next; /* of the driver's ended moves */
	unsigned char *block; /* NULL: the driver has it back */
	struct piece *pieces;
	uint32_t count; /* pieces with bytes */
	uint32_t copied; /* those between the block and the cards so far, whole parts */
	uint32_t thread_count;
	pthread_t threads[MOVER_THREADS];
	pthread_mutex_t lock;
	pthread_cond_t changed; /* on the monotonic clock */
	uint32_t offered, taken; /* the pieces below them */
	uint32_t left[PARTS]; /* of those offered of each part of the block, how many are not through */
	uint32_t running; /* threads that have not ended */
	uint64_t moved_ns; /* the last progress: a call through, or pieces offered; then the move's end */
	bool has_failed, is_ending;
};

const struct step_move_request *
step_snapshot_request(const struct step_move *move)
{
	return &move->request;
}

static unsigned char *piece_bytes(const struct step_move *move, uint32_t piece)
{
	return move->block +
	       (uint64_t)(piece % STEP_MOVE_PIECES) * STEP_SESSION_PIECE_BYTES;
}

static uint32_t part_of(uint32_t piece)
{
	return piece / PART_PIECES % PARTS;
}

/* The next offered piece through the caller's function, the lock held on entry and on return; false if none waits. */
static bool one_moved(struct step_move *move)
{
	if (move->taken == move->offered)
		return false;
	const uint32_t index = move->taken++;
	const struct piece *const piece = &move->pieces[index];
	const uint64_t call_bytes = move->request.is_load ?
					    LOAD_CALL_BYTES :
					    STEP_SESSION_PIECE_BYTES;
	uint64_t done = 0;
	do {
		const uint64_t left = piece->byte_count - done;
		const uint64_t bytes = left < call_bytes ? left : call_bytes;
		if (move->has_failed)
			break;
		(void)pthread_mutex_unlock(&move->lock);
		const bool is_moved = move->request.move(
			move->request.context, piece->byte_offset + done,
			piece_bytes(move, index) + done, bytes);
		(void)pthread_mutex_lock(&move->lock);
		move->has_failed = move->has_failed || !is_moved;
		move->moved_ns = step_clock_ns();
		done += bytes;
	} while (done < piece->byte_count);
	move->left[part_of(index)]--;
	(void)pthread_cond_broadcast(&move->changed);
	return true;
}

static void context_given_back(struct step_move *move)
{
	if (move->request.context_free != NULL)
		move->request.context_free(move->request.context);
	move->request.context_free = NULL;
}

static void *mover_main(void *argument)
{
	struct step_move *const move = argument;
	(void)pthread_mutex_lock(&move->lock);
	while (!move->is_ending)
		if (!one_moved(move))
			(void)pthread_cond_wait(&move->changed, &move->lock);
	if (move->running == 1u) { /* no other is left to use it */
		(void)pthread_mutex_unlock(&move->lock);
		context_given_back(move);
		(void)pthread_mutex_lock(&move->lock);
	}
	move->running--;
	(void)pthread_cond_broadcast(&move->changed);
	(void)pthread_mutex_unlock(&move->lock);
	return NULL;
}

/* The pieces up to end, whose parts of the block are free, are the threads'. */
static void pieces_offered(struct step_move *move, uint32_t end)
{
	(void)pthread_mutex_lock(&move->lock);
	if (move->offered < end) {
		for (; move->offered < end; move->offered++)
			move->left[part_of(move->offered)]++;
		move->moved_ns = step_clock_ns();
		(void)pthread_cond_broadcast(&move->changed);
	}
	(void)pthread_mutex_unlock(&move->lock);
}

/* The place count pieces behind begin, or the move's end before that */
static uint32_t pieces_behind(const struct step_move *move, uint32_t begin,
			      uint32_t count)
{
	return move->count - begin < count ? move->count : begin + count;
}

/* Whether the pieces the move waits for are through: the part next copied (a save's bytes of that place in the block
 * before it), behind the last the whole block. */
static bool is_through(const struct step_move *move)
{
	uint32_t left = 0;
	for (uint32_t part = 0; part < PARTS; part++)
		left += move->copied == move->count ||
					part == part_of(move->copied) ?
				move->left[part] :
				0;
	return left == 0;
}

static uint64_t time_after(uint64_t from_ns, uint64_t wait_ns)
{
	return from_ns > UINT64_MAX - wait_ns ? UINT64_MAX : from_ns + wait_ns;
}

static struct timespec timespec_of(uint64_t time_ns)
{
	return (struct timespec){
		.tv_sec = (time_t)(time_ns / STEP_NANOSECONDS_PER_SECOND),
		.tv_nsec = (long)(time_ns % STEP_NANOSECONDS_PER_SECOND)
	};
}

static uint64_t limit_of(const struct step_move *move)
{
	return time_after(move->moved_ns, move->request.limit_ns);
}

bool step_session_move_is_ready(struct step_move *move)
{
	(void)pthread_mutex_lock(&move->lock);
	/* a move without threads takes its pieces in the advance itself */
	const bool is_ready = move->thread_count == 0 || move->has_failed ||
			      is_through(move) ||
			      step_clock_ns() >= limit_of(move);
	(void)pthread_mutex_unlock(&move->lock);
	return is_ready;
}

/* Waits for them at most stay_ns: STATUS_BUSY_VALUE then, and a failure once a call failed or none came through in the
 * time limit. A move without threads takes the pieces here. */
MUST_CHECK static result_status pieces_awaited(struct step_move *move,
					       uint64_t stay_ns)
{
	const uint64_t until_ns = time_after(step_clock_ns(), stay_ns);
	result_status status = STATUS_BUSY_VALUE;
	(void)pthread_mutex_lock(&move->lock);
	while (status == STATUS_BUSY_VALUE) {
		const uint64_t now = step_clock_ns(), limit = limit_of(move);
		if (move->has_failed) {
			status = STATUS_INPUT_OUTPUT_ERROR;
		} else if (is_through(move)) {
			status = OK;
		} else if (move->thread_count == 0) {
			(void)one_moved(move);
		} else if (now >= limit) {
			LOG_WARNING_ENTRY(
				"a session's file: no byte moved in %.1f s, its disk does not answer: given up",
				(double)move->request.limit_ns /
					(double)STEP_NANOSECONDS_PER_SECOND);
			move->has_failed = true;
		} else if (now >= until_ns) {
			break;
		} else {
			const struct timespec deadline = timespec_of(
				until_ns < limit ? until_ns : limit);
			(void)pthread_cond_timedwait(&move->changed,
						     &move->lock, &deadline);
		}
	}
	(void)pthread_mutex_unlock(&move->lock);
	return status;
}

/* The pieces [begin, end) between the block and their cards, waited for: a load's into every range of the identity,
 * a save's from its first. */
MUST_CHECK static result_status part_copied(struct step_driver *driver,
					    const struct step_move *move,
					    uint32_t begin, uint32_t end)
{
	const struct session_range *const ranges =
		driver->programs[0]->session_ranges;
	const bool is_load = move->request.is_load;
	result_status status = OK;
	uint32_t cards = 0;
	for (uint32_t index = begin; index < end; index++) {
		const struct piece *const piece = &move->pieces[index];
		const uint32_t last = is_load ? piece->last : piece->first + 1u;
		for (uint32_t at = piece->first; at < last; at++) {
			const struct session_range *const range = &ranges[at];
			const uint32_t card = range->card;
			const uint64_t arena = range->offset +
					       move->request.session_slot *
						       range->session_stride +
					       piece->into;
			status = THEN(step_copy_begin(driver, card, arena,
						      piece_bytes(move, index),
						      piece->byte_count,
						      !is_load));
			cards |= 1u << card;
		}
	}
	for (uint32_t card = 0; card < BACKEND_MAXIMUM_CARDS; card++)
		if ((cards >> card & 1u) != 0)
			status = THEN(card_wait(driver, card));
	return status;
}

result_status step_snapshot_advance(struct step_driver *driver,
				    struct step_move *move, uint64_t stay_ns)
{
	result_status status = OK;
	if (move->copied < move->count) {
		const uint32_t begin = move->copied,
			       end = pieces_behind(move, begin, PART_PIECES);
		status = pieces_awaited(move, stay_ns);
		status = THEN(part_copied(driver, move, begin, end));
		if (status != OK)
			return status;
		move->copied = end;
		/* a save's part is written; a load's place in the block takes the part the block's length behind it */
		pieces_offered(move, move->request.is_load ?
					     pieces_behind(move, end,
							   STEP_MOVE_PIECES) :
					     end);
		return STATUS_BUSY_VALUE;
	}
	/* the end, once every other piece is through */
	status = pieces_awaited(move, stay_ns);
	if (status == OK && move->offered == move->count) {
		pieces_offered(move, move->count + 1u);
		status = pieces_awaited(move, stay_ns);
	}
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

/* The block no thread uses any more is the next move's, or freed if there is one. */
static void block_given_back(struct step_driver *driver, struct step_move *move)
{
	if (driver->move_block == NULL)
		driver->move_block = move->block;
	else if (driver->failure == OK) /* else a card may still use it */
		driver->backend->staging_free(move->block);
	move->block = NULL;
}

/* An ended move whose threads are back. */
static void move_freed(struct step_driver *driver, struct step_move *move)
{
	while (move->thread_count > 0)
		(void)pthread_join(move->threads[--move->thread_count], NULL);
	(void)pthread_cond_destroy(&move->changed);
	(void)pthread_mutex_destroy(&move->lock);
	if (move->block != NULL)
		block_given_back(driver, move);
	context_given_back(move); /* a move that had no threads */
	free(move->pieces);
	free(move);
}

/* The ended moves whose threads are back are freed. How many of the others hang: a thread is still in a call with the
 * block, or has had its time to leave. */
static uint32_t hung_moves(struct step_driver *driver)
{
	uint32_t count = 0;
	struct step_move **place = &driver->ended_moves;
	while (*place != NULL) {
		struct step_move *const move = *place;
		(void)pthread_mutex_lock(&move->lock);
		const bool is_back = move->running == 0;
		const bool is_hung =
			move->block != NULL ||
			step_clock_ns() >=
				time_after(move->moved_ns, END_NANOSECONDS);
		(void)pthread_mutex_unlock(&move->lock);
		if (is_back) {
			*place = move->next;
			move_freed(driver, move);
		} else {
			place = &move->next;
			count += is_hung ? 1u : 0u;
		}
	}
	return count;
}

void step_snapshot_end(struct step_driver *driver, struct step_move *move)
{
	uint32_t left = 0;
	(void)pthread_mutex_lock(&move->lock);
	move->has_failed = true; /* no call more */
	move->is_ending = true; /* and no piece taken */
	for (uint32_t part = 0; part < PARTS; part++)
		left += move->left[part];
	const bool is_in_call = left != move->offered - move->taken;
	move->moved_ns = step_clock_ns();
	(void)pthread_cond_broadcast(&move->changed);
	(void)pthread_mutex_unlock(&move->lock);
	if (!is_in_call)
		block_given_back(driver, move);
	move->next = driver->ended_moves;
	driver->ended_moves = move;
	(void)hung_moves(driver);
}

void step_snapshots_stop(struct step_driver *driver)
{
	const struct timespec deadline =
		timespec_of(time_after(step_clock_ns(), END_NANOSECONDS));
	for (struct step_move *move = driver->ended_moves; move != NULL;
	     move = move->next) {
		(void)pthread_mutex_lock(&move->lock);
		while (move->running != 0 &&
		       pthread_cond_timedwait(&move->changed, &move->lock,
					      &deadline) != ETIMEDOUT) {
		}
		(void)pthread_mutex_unlock(&move->lock);
	}
	(void)hung_moves(driver);
	if (driver->ended_moves != NULL)
		LOG_WARNING_ENTRY(
			"step: a session's file still does not answer: its threads and their memory stay");
	for (struct step_move *move = driver->ended_moves; move != NULL;
	     move = move->next)
		for (uint32_t thread = 0; thread < move->thread_count; thread++)
			(void)pthread_detach(move->threads[thread]);
	driver->ended_moves = NULL;
}

/* The move's lock and condition; false: neither is made. */
static bool move_lock_made(struct step_move *move)
{
	pthread_condattr_t monotonic;
	if (pthread_condattr_init(&monotonic) != 0)
		return false;
	const bool is_made =
		pthread_condattr_setclock(&monotonic, CLOCK_MONOTONIC) == 0 &&
		pthread_cond_init(&move->changed, &monotonic) == 0;
	(void)pthread_condattr_destroy(&monotonic);
	if (is_made && pthread_mutex_init(&move->lock, NULL) != 0) {
		(void)pthread_cond_destroy(&move->changed);
		return false;
	}
	return is_made;
}

result_status step_snapshot_block(struct step_driver *driver)
{
	return driver->move_block != NULL ?
		       OK :
		       driver->backend->staging_allocate(
			       STEP_MOVE_BLOCK_BYTES,
			       (void **)&driver->move_block);
}

result_status step_snapshot_begin(struct step_driver *driver,
				  const struct step_move_request *request,
				  bool is_growing_only,
				  struct step_move **move_out)
{
	const uint32_t count = pieces_made(driver, request->token_count,
					   is_growing_only, NULL);
	/* the pool's pages lie in the host's memory: they wait for no disk */
	if (hung_moves(driver) >= STEP_MOVES_HUNG_MOST && !is_growing_only)
		return STATUS_BUSY_VALUE;
	struct step_move *const move = calloc(1, sizeof(*move));
	struct piece *const pieces =
		calloc((size_t)count + 1u, sizeof(*pieces));
	if (move == NULL || pieces == NULL) {
		free(pieces);
		free(move);
		return STATUS_OUT_OF_MEMORY;
	}
	result_status status = step_snapshot_block(driver);
	status = status == OK && !move_lock_made(move) ? STATUS_OUT_OF_MEMORY :
							 status;
	if (status != OK) {
		free(pieces);
		free(move);
		return status;
	}
	(void)pieces_made(driver, request->token_count, is_growing_only,
			  pieces);
	qsort(pieces, count, sizeof(*pieces), piece_order);
	for (uint32_t index = 0; index < count; index++)
		pieces[count].byte_offset += pieces[index].byte_count;
	move->request = *request;
	move->block = driver->move_block;
	driver->move_block = NULL;
	move->pieces = pieces;
	move->count = count;
	const uint32_t wanted = count == 0		? 1u :
				count < MOVER_THREADS ? count :
							MOVER_THREADS;
	while (move->thread_count < wanted && !FAULT_POINT(snapshot_thread)) {
		(void)pthread_mutex_lock(&move->lock);
		const bool is_made =
			pthread_create(&move->threads[move->thread_count], NULL,
				       mover_main, move) == 0;
		move->running += is_made ? 1u : 0u;
		(void)pthread_mutex_unlock(&move->lock);
		if (!is_made)
			break;
		move->thread_count++;
	}
	if (request->is_load)
		pieces_offered(move, pieces_behind(move, 0, STEP_MOVE_PIECES));
	*move_out = move;
	return OK;
}

result_status step_snapshot_move(struct step_driver *driver,
				 const struct step_move_request *request,
				 bool is_growing_only,
				 uint64_t *moved_bytes_out)
{
	struct step_move *move = NULL;
	result_status status =
		step_snapshot_begin(driver, request, is_growing_only, &move);
	if (status != OK) {
		if (request->context_free != NULL)
			request->context_free(request->context);
		return status;
	}
	do
		status = step_snapshot_advance(driver, move, request->limit_ns);
	while (status == STATUS_BUSY_VALUE);
	*moved_bytes_out = status == OK ? move->pieces[move->count].byte_offset :
					  *moved_bytes_out;
	step_snapshot_end(driver, move);
	return status;
}
