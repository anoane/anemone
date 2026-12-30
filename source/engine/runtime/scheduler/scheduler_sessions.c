/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * scheduler_sessions.c: the engine's session commands (front_end_seam.h): a slot's snapshot (step.h) to or from the
 * front end's file, queued as a slot's command. The stepping thread copies between the cards and the move's block with
 * no step in flight; the disk's part is the move's threads'. Beside other sessions' work the file and the steps take
 * turns (engine_session_moved), so that no token waits for a whole file; alone, the thread waits for the disk
 * STAY_NANOSECONDS at a time and then looks for new commands. The payload's last eight bytes are the digest of those
 * before them: a load whose bytes have another ends as one that failed.
 */
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>

#include "engine/formats/digest/stream_digest.h"
#include "engine/storage/io/local_device.h"
#include "scheduler_internal.h"

#define OK STATUS_OK
#define STAY_NANOSECONDS 50000000ull
#define TURN_MOST_NANOSECONDS 40000000ull /* of a file beside other work */
#define NANOSECONDS_PER_MILLISECOND 1000000ull

/* A transfer without a file yet (transfer_opened) */
static struct session_transfer *transfer_of(bool is_write, bool has_digest)
{
	struct session_transfer *const transfer = calloc(1, sizeof(*transfer));
	if (transfer != NULL) {
		transfer->descriptor = -1;
		transfer->is_write = is_write;
		transfer->has_digest = has_digest;
	}
	return transfer;
}

/* Its own descriptor of the caller's file, from where that one stands */
static bool transfer_opened(struct session_transfer *transfer, int descriptor)
{
	transfer->descriptor =
		descriptor < 0 ? -1 : fcntl(descriptor, F_DUPFD_CLOEXEC, 0);
	transfer->from = transfer->descriptor < 0 ?
				 -1 :
				 lseek(transfer->descriptor, 0, SEEK_CUR);
	return transfer->descriptor >= 0;
}

struct session_transfer *engine_transfer_made(int descriptor, bool is_write,
					      bool has_digest)
{
	struct session_transfer *const transfer =
		transfer_of(is_write, has_digest);
	if (transfer != NULL && transfer_opened(transfer, descriptor))
		return transfer;
	free(transfer);
	return NULL;
}

/* Each close of a file that was written sends a network folder all it still holds of it, and says there alone that it
 * had no room: the move's threads close it, the last call of a move that went well under its time limit. */
static bool transfer_closed(struct session_transfer *transfer)
{
	const int own = transfer->descriptor;
	transfer->descriptor = -1;
	if (own < 0 || close(own) == 0 || !transfer->is_write)
		return true;
	atomic_store(&transfer->has_failed, true);
	return false;
}

void engine_transfer_freed(void *transfer)
{
	if (transfer != NULL)
		(void)transfer_closed(transfer);
	free(transfer);
}

uint64_t engine_file_limit_ns(const struct inference_engine *engine)
{
	const uint32_t limit_ms = engine->description.session_file_limit_ms;
	return (limit_ms != 0 ? limit_ms : SESSION_FILE_LIMIT_MS) *
	       NANOSECONDS_PER_MILLISECOND;
}

/* A network folder takes the bytes only at a sync or the close. Synced piece by piece, each a call that gets through,
 * its file is as long on its way as its network needs, and the close, one call, has nothing left to send. */
static bool piece_sent(int descriptor)
{
	int answer = 0;
	if (!local_device_sends_at_close(descriptor))
		return true;
	do
		answer = fdatasync(descriptor);
	while (answer != 0 && errno == EINTR);
	return answer == 0;
}

/* The payload's digest behind it in the file, where the file's offset then ends: a save's written, a load's compared
 * with the bytes it read. */
static bool payload_sealed(struct session_transfer *transfer)
{
	const uint64_t own = atomic_load(&transfer->digest),
		       byte_count = atomic_load(&transfer->bytes);
	uint64_t stated = own;
	const off_t end = transfer->from + (off_t)(byte_count + sizeof(stated));
	if (!engine_transfer_piece(transfer, byte_count,
				   (unsigned char *)&stated, sizeof(stated)) ||
	    lseek(transfer->descriptor, end, SEEK_SET) != end) {
		atomic_store(&transfer->has_failed, true);
		return false;
	}
	atomic_store(&transfer->is_damaged, stated != own);
	return stated == own;
}

bool engine_transfer_piece(void *context, uint64_t byte_offset,
			   unsigned char *bytes, uint64_t byte_count)
{
	struct session_transfer *const transfer = context;
	if (byte_count == 0) /* the move's end */
		return (!transfer->has_digest || payload_sealed(transfer)) &&
		       transfer_closed(transfer);
	uint64_t digest =
		transfer->is_write ?
			stream_digest_of_piece(bytes, byte_count, byte_offset) :
			0;
	uint64_t done = 0;
	while (done < byte_count && transfer->from >= 0) {
		const off_t place =
			transfer->from + (off_t)(byte_offset + done);
		const size_t left = (size_t)(byte_count - done);
		const ssize_t moved =
			transfer->is_write ? pwrite(transfer->descriptor,
						    bytes + done, left, place) :
					     pread(transfer->descriptor,
						   bytes + done, left, place);
		if (moved <= 0 && !(moved < 0 && errno == EINTR))
			break;
		done += moved > 0 ? (uint64_t)moved : 0;
	}
	if (!transfer->is_write && done == byte_count)
		digest = stream_digest_of_piece(bytes, byte_count, byte_offset);
	atomic_fetch_add_explicit(&transfer->digest, digest,
				  memory_order_relaxed);
	atomic_fetch_add_explicit(&transfer->bytes, done, memory_order_relaxed);
	const bool is_through =
		done == byte_count &&
		(!transfer->is_write || piece_sent(transfer->descriptor));
	if (!is_through)
		atomic_store(&transfer->has_failed, true);
	return is_through;
}

/* The slot of a load or a fork that did not go well holds nothing. Once the engine failed its cards are left alone, one
 * that hangs would hold this thread: the driver knows its own failure, not the decode lane's. */
MUST_CHECK static result_status slot_discarded(struct inference_engine *engine,
					       uint32_t session_slot)
{
	(void)pthread_mutex_lock(&engine->lock);
	const result_status failure = engine->failure;
	(void)pthread_mutex_unlock(&engine->lock);
	return failure != OK ?
		       failure :
		       step_session_discard(engine->driver, session_slot);
}

/* Both generations are reserved by admission. The worker alone touches driver state; all flights have landed. */
static void clone_advanced(struct inference_engine *engine,
			   struct command_cursor *cursor)
{
	const struct session_clone_command *const command = &cursor->clone;
	const uint32_t source = command->source_slot,
		       destination = command->destination_slot;
	const uint64_t began = engine_now_ns();
	(void)pthread_mutex_lock(&engine->lock);
	const struct slot donor = engine->slots[source];
	bool cancelled = engine->slots[destination].is_cancelled ||
			 engine->is_ending;
	result_status status = engine->failure != OK ? engine->failure :
						       cursor->status;
	if (status == OK &&
	    (!engine->slot_read_leased[source] ||
	     engine->slot_generations[source] != command->source_generation ||
	     engine->slot_generations[destination] !=
		     command->destination_generation + 1u)) {
		status = STATUS_INVALID_ARGUMENT;
	}
	(void)pthread_mutex_unlock(&engine->lock);
	uint64_t bytes = 0;
	if (status == OK && !cancelled) {
		status = step_session_clone(engine->driver, source, destination,
					    command->token_count,
					    command->source_kind ==
						    SESSION_CLONE_CHECKPOINT,
					    &bytes);
	}
	const uint64_t ended = engine_now_ns();
	(void)pthread_mutex_lock(&engine->lock);
	cancelled = cancelled || engine->slots[destination].is_cancelled ||
		    engine->is_ending;
	if (status != OK || cancelled) {
		(void)pthread_mutex_unlock(&engine->lock);
		const result_status discarded =
			slot_discarded(engine, destination);
		if (status == OK || discarded == STATUS_DEVICE_ERROR ||
		    discarded == STATUS_TIMED_OUT) {
			status = discarded;
		}
		(void)pthread_mutex_lock(&engine->lock);
	}
	const bool committed = status == OK && !cancelled;
	struct slot *const target = &engine->slots[destination];
	target->decoder_from = committed ? donor.decoder_from : 0;
	target->reach_count = committed ? donor.reach_count : 0;
	target->checkpoint_count =
		committed && command->source_kind == SESSION_CLONE_CHECKPOINT ?
			command->token_count :
			0u;
	target->thin_count = 0; /* no thin rows are counted on a copy */
	target->statistics = (struct draft_statistics){ 0 };
	/* This is the cancellation linearization point. A later cancel observes a completed command. */
	target->phase = SLOT_FINAL_QUEUED;
	engine->clone_metrics[destination] = (struct session_clone_metrics){
		.byte_count = committed ? bytes : 0,
		.copy_ns = ended >= began ? ended - began : 0,
		.wait_ns = began >= cursor->clone_submitted_ns ?
				   began - cursor->clone_submitted_ns :
				   0
	};
	if (status == STATUS_DEVICE_ERROR || status == STATUS_TIMED_OUT) {
		engine_failure_note(engine, status);
	}
	engine->slot_read_leased[source] = false;
	(void)pthread_mutex_unlock(&engine->lock);
	cursor->session_waits = false;
	const uint32_t held = committed ? command->token_count : 0u;
	(void)engine_event_queued(
		engine, destination,
		(struct generation_event){
			.request_tag = command->request_tag,
			.event_kind =
				status != OK ? GENERATION_EVENT_FAILED :
				cancelled    ? GENERATION_EVENT_CANCELLED :
					       GENERATION_EVENT_FINISHED_AT_LIMIT,
			.session_token_count = held,
			.status = (uint32_t)status },
		held);
}

/* A save or a load is over: its counts, what the slot holds, and its final event, a failure's failed_as. */
static void file_ended(struct inference_engine *engine,
		       struct command_cursor *cursor, result_status status,
		       enum generation_event_kind failed_as,
		       uint64_t moved_bytes, uint64_t began)
{
	const struct session_command *const command = &cursor->session;
	const bool is_save = command->operation == SESSION_SAVE;
	if (status != OK && !is_save) {
		/* other bytes than the save wrote are on the cards: the slot holds nothing */
		const result_status discarded =
			slot_discarded(engine, command->session_slot);
		status = discarded != OK ? discarded : status;
	}
	const uint64_t ended = engine_now_ns();
	if (status == STATUS_DEVICE_ERROR || status == STATUS_TIMED_OUT) {
		engine_driver_failed(engine, status);
	}
	(void)pthread_mutex_lock(&engine->lock);
	struct engine_session_stats *const metrics =
		&engine->live.sessions[command->session_slot];
	const uint64_t elapsed = began != 0 && ended >= began ? ended - began :
								0;
	if (is_save) {
		metrics->snapshots_saved += status == OK ? 1u : 0u;
		metrics->snapshot_save_bytes += moved_bytes;
		metrics->snapshot_save_ns += elapsed;
		engine->live.snapshots_saved += status == OK ? 1u : 0u;
		engine->live.snapshot_save_bytes += moved_bytes;
		engine->live.snapshot_save_ns +=
			began != 0 && ended >= began ? ended - began : 0;
	} else {
		metrics->snapshots_loaded += status == OK ? 1u : 0u;
		metrics->snapshot_load_bytes += moved_bytes;
		metrics->snapshot_load_ns += elapsed;
		engine->live.snapshots_loaded += status == OK ? 1u : 0u;
		engine->live.snapshot_load_bytes += moved_bytes;
		engine->live.snapshot_load_ns +=
			began != 0 && ended >= began ? ended - began : 0;
	}
	const struct slot kept = engine->slots[command->session_slot];
	if (!is_save) {
		engine->slots[command->session_slot].decoder_from =
			status == OK ? command->decoder_from : 0;
		engine->slots[command->session_slot].reach_count =
			status == OK ? command->reach_count : 0;
		engine->slots[command->session_slot].checkpoint_count = 0;
		engine->slots[command->session_slot].thin_count = 0;
	}
	(void)pthread_mutex_unlock(&engine->lock);
	const uint32_t held = is_save	   ? kept.token_count :
			      status == OK ? command->token_count :
					     0;
	cursor->session_waits = false;
	(void)engine_event_queued(
		engine, command->session_slot,
		(struct generation_event){
			command->request_tag,
			status == OK ? GENERATION_EVENT_FINISHED_AT_LIMIT :
				       failed_as,
			0, held,
			failed_as == GENERATION_EVENT_CANCELLED ?
				OK :
				(uint32_t)status,
			0.0f },
		is_save ? kept.processed_count : held);
}

/* The save's or load's move begun: its threads, its file's own descriptor and a load's first pieces. A save's file is
 * opened once the move is begun, so that this thread never closes one that was written: the threads do. */
static void file_begun(struct inference_engine *engine,
		       struct command_cursor *cursor)
{
	const struct session_command *const command = &cursor->session;
	const bool is_save = command->operation == SESSION_SAVE;
	const uint64_t began = engine_now_ns();
	if (cursor->status == OK &&
	    is_cancelled(engine, command->session_slot)) {
		file_ended(engine, cursor, STATUS_BUSY_VALUE,
			   GENERATION_EVENT_CANCELLED, 0, began);
		return;
	}
	struct session_transfer *const transfer =
		cursor->status != OK ?
			NULL :
		is_save ?
			transfer_of(true, true) :
			engine_transfer_made(command->descriptor, false, true);
	const struct step_move_request request = {
		.move = engine_transfer_piece,
		.context = transfer,
		.context_free = engine_transfer_freed,
		.token_ids = command->token_ids,
		.limit_ns = engine_file_limit_ns(engine),
		.session_slot = command->session_slot,
		.token_count = command->token_count,
		.is_load = !is_save
	};
	struct step_move *move = NULL;
	result_status status =
		cursor->status != OK ? cursor->status :
		transfer == NULL     ? STATUS_OUT_OF_MEMORY :
				       step_session_move_begin(engine->driver,
							       &request, &move);
	if (status != OK) {
		engine_transfer_freed(transfer);
	} else if (is_save && !transfer_opened(transfer, command->descriptor)) {
		step_session_move_end(engine->driver, move);
		status = STATUS_OUT_OF_MEMORY;
	}
	if (status != OK) {
		file_ended(engine, cursor, status, GENERATION_EVENT_FAILED, 0,
			   began);
		return;
	}
	cursor->session_waits = false;
	engine->file_move = (struct file_move){ .cursor = cursor,
						.move = move,
						.transfer = transfer,
						.began_ns = began };
}

static bool is_file(const struct session_command *command)
{
	return command->operation == SESSION_SAVE ||
	       command->operation == SESSION_LOAD;
}

/* A file's disk did not answer: the files behind it, of the same folder, end unbegun. Each would wait as long again
 * before the front end, which sees the first one's end, could cancel it. */
static void files_behind_cancelled(struct inference_engine *engine)
{
	const uint32_t slot_count = engine->description.session_slot_count;
	(void)pthread_mutex_lock(&engine->lock);
	for (uint32_t index = 0; index < engine->command_count; index++) {
		const struct session_command *const queued =
			&engine->commands[(engine->command_first + index) %
					  slot_count]
				 .session;
		if (is_file(queued))
			engine->slots[queued->session_slot].is_cancelled = true;
	}
	for (uint32_t slot = 0; slot < slot_count; slot++)
		if (engine->cursors[slot].session_waits &&
		    is_file(&engine->cursors[slot].session))
			engine->slots[slot].is_cancelled = true;
	(void)pthread_mutex_unlock(&engine->lock);
}

/* Beside other work: the steps' turn ends with the first of theirs that lands (a pipeline is full by then, so each
 * session had its part) and those in flight behind it; the file's lasts to where its disk is, at most
 * TURN_MOST_NANOSECONDS. The disk goes on in the steps' turns, a whole block ahead of the cards, so the file's are
 * the copies alone: it takes little longer than alone, and a token waits for a few milliseconds of it (gap18). */
bool engine_session_moved(struct inference_engine *engine, bool is_beside)
{
	struct file_move *const file = &engine->file_move;
	if (is_beside && engine->failure == OK &&
	    (file->is_behind || !step_session_move_is_ready(file->move)))
		return false;
	if (engine->steps.count != 0) {
		engine_steps_draining(engine);
		return true;
	}
	if (engine->lane.count != 0) {
		engine_flight_landed(engine, &engine->lane);
		return true;
	}
	const uint64_t began = engine_now_ns();
	result_status status = STATUS_BUSY_VALUE;
	do
		status = step_session_move_advance(
			engine->driver, file->move,
			is_beside ? 0 : STAY_NANOSECONDS);
	while (status == STATUS_BUSY_VALUE && is_beside &&
	       engine_now_ns() - began < TURN_MOST_NANOSECONDS &&
	       step_session_move_is_ready(file->move));
	file->is_behind = is_beside;
	if (status == STATUS_BUSY_VALUE)
		return true;
	if (status == STATUS_INPUT_OUTPUT_ERROR)
		status = atomic_load(&file->transfer->is_damaged) ?
				 STATUS_CORRUPT_PACK :
			 atomic_load(&file->transfer->has_failed) ?
				 STATUS_INPUT_OUTPUT_ERROR :
				 STATUS_BUSY_VALUE;
	const struct file_move over = *file;
	const uint64_t bytes = atomic_load(&over.transfer->bytes);
	*file = (struct file_move){ .cursor = NULL };
	if (status == STATUS_BUSY_VALUE)
		files_behind_cancelled(engine);
	step_session_move_end(engine->driver, over.move);
	file_ended(engine, over.cursor, status, GENERATION_EVENT_FAILED, bytes,
		   over.began_ns);
	return true;
}

void engine_session_move_stopped(struct inference_engine *engine)
{
	if (engine->file_move.cursor != NULL)
		step_session_move_end(engine->driver, engine->file_move.move);
	engine->file_move = (struct file_move){ .cursor = NULL };
}

/* A session command (front_end_seam.h) once no step is in flight, the oldest landing first; its final event holds
 * what the session holds after it. */
void engine_session_advanced(struct inference_engine *engine,
			     struct command_cursor *cursor)
{
	if (engine->steps.count != 0) {
		engine_steps_draining(engine);
		return;
	}
	if (engine->lane.count != 0) {
		engine_flight_landed(engine, &engine->lane);
		return;
	}
	(void)pthread_mutex_lock(&engine->lock);
	const result_status failure = engine->failure;
	(void)pthread_mutex_unlock(&engine->lock);
	/* the holds a reclaim took back go back to the pool before a load or a clone grows its slot into that room; not
	 * once the driver failed: a card that hangs would hold this thread there, and nothing runs any more */
	cursor->status =
		cursor->status != OK ?
			cursor->status :
		failure != OK ?
			failure :
			engine_pool_drops_given_back(
				engine, (uint32_t)(cursor - engine->cursors));
	if (cursor->session.operation == SESSION_CLONE)
		clone_advanced(engine, cursor);
	else
		file_begun(engine, cursor);
}

/* The elastic pool's account of a slot a load or a clone fills with token_count tokens, the lock held: its reserve an
 * idle session's of that size (engine_session_room). What the slot still holds goes back before this command or any
 * other grows (engine_pool_drops_given_back), also by a drop still pending, which therefore stays. With a growing
 * reserve, no less than the slot held before. */
static void pool_filled(struct inference_engine *engine, uint32_t session_slot,
			uint32_t token_count)
{
	const uint32_t before = engine->pool_reserves[session_slot];
	engine->pool_reserves[session_slot] =
		engine->description.pool_growth_tokens != 0 &&
				before > token_count ?
			before :
			token_count + 1u;
}

uint32_t engine_session_reserved(struct inference_engine *engine,
				 uint32_t session_slot, uint32_t token_count)
{
	if (engine == NULL ||
	    session_slot >= engine->description.session_slot_count)
		return 0;
	(void)pthread_mutex_lock(&engine->lock);
	uint32_t *const reserve = &engine->pool_reserves[session_slot];
	const uint32_t before = *reserve;
	*reserve = before > token_count ? before : token_count + 1u;
	(void)pthread_mutex_unlock(&engine->lock);
	return before;
}

void engine_session_unreserved(struct inference_engine *engine,
			       uint32_t session_slot, uint32_t reserve)
{
	if (engine == NULL ||
	    session_slot >= engine->description.session_slot_count)
		return;
	(void)pthread_mutex_lock(&engine->lock);
	engine->pool_reserves[session_slot] = reserve;
	/* a running command that waits for room may go on, or its room be reclaimed from this slot */
	if (engine->pool_is_short)
		engine_woken(engine);
	(void)pthread_mutex_unlock(&engine->lock);
}

result_status engine_session_files_ready(struct inference_engine *engine)
{
	if (engine == NULL)
		return STATUS_INVALID_ARGUMENT;
	(void)pthread_mutex_lock(&engine->lock);
	/* the stepping thread leaves the driver alone until a command or a page reaches it under the lock */
	const bool is_used = engine->command_count != 0 ||
			     engine->live.steps_landed != 0;
	const result_status status =
		engine->failure != OK ? engine->failure :
		is_used		      ? STATUS_BUSY_VALUE :
					step_session_moves_ready(engine->driver);
	(void)pthread_mutex_unlock(&engine->lock);
	return status;
}

result_status engine_session(struct inference_engine *engine,
			     const struct session_command *command)
{
	const uint32_t slot_count =
		engine != NULL ? engine->description.session_slot_count : 0;
	const bool is_save = command != NULL &&
			     command->operation == SESSION_SAVE;
	if (engine == NULL || command == NULL ||
	    command->session_slot >= slot_count ||
	    (!is_save && command->operation != SESSION_LOAD) ||
	    command->descriptor < 0 || command->reserved_must_be_zero != 0 ||
	    (is_save ?
		     command->token_count == 0 || command->reach_count != 0 ||
			     command->decoder_from != 0 :
		     command->token_ids == NULL ||
			     command->token_count >
				     engine->description.context_token_limit ||
			     (command->token_count &
			      engine_kept_mask(engine)) != 0 ||
			     command->reach_count < command->token_count ||
			     command->reach_count >
				     engine->description.context_token_limit ||
			     command->decoder_from >
				     engine->description.context_token_limit)) {
		return STATUS_INVALID_ARGUMENT;
	}
	(void)pthread_mutex_lock(&engine->lock);
	struct slot *const slot = &engine->slots[command->session_slot];
	bool duplicate_tag = false;
	for (uint32_t other = 0; other < engine->description.session_slot_count;
	     other++) {
		duplicate_tag = duplicate_tag ||
				(engine->slots[other].phase != SLOT_IDLE &&
				 engine->slots[other].request_tag ==
					 command->request_tag);
	}
	const result_status status =
		engine->failure != OK ? engine->failure :
		engine->is_ending     ? STATUS_BUSY_VALUE :
		slot->phase != SLOT_IDLE ||
				engine->slot_read_leased[command->session_slot] ||
				engine->command_count ==
					engine->description.session_slot_count ?
				    STATUS_BUSY_VALUE :
		duplicate_tag || (is_save && command->token_count >
						     slot->processed_count) ?
				    STATUS_INVALID_ARGUMENT :
				    OK;
	if (status == OK &&
	    engine->slot_generations[command->session_slot] == UINT64_MAX) {
		(void)pthread_mutex_unlock(&engine->lock);
		return STATUS_UNSUPPORTED;
	}
	if (status == OK) {
		engine->slot_generations[command->session_slot]++;
		if (!is_save)
			pool_filled(engine, command->session_slot,
				    command->token_count);
		engine->clone_metrics[command->session_slot] =
			(struct session_clone_metrics){ 0 };
		engine->live.sessions[command->session_slot].operation =
			command->operation;
		engine->live.sessions[command->session_slot].idle_since_ns = 0;
		struct queued_command *const queued =
			&engine->commands[(engine->command_first +
					   engine->command_count) %
					  slot_count];
		*queued = (struct queued_command){ .session = *command };
		engine->command_count++;
		*slot = (struct slot){ .phase = SLOT_COMMANDED,
				       .token_count = slot->token_count,
				       .request_tag = command->request_tag,
				       .processed_count = slot->processed_count,
				       .decoder_from = slot->decoder_from,
				       .reach_count = slot->reach_count,
				       .checkpoint_count =
					       slot->checkpoint_count,
				       .statistics = slot->statistics };
		engine_woken(engine);
	}
	(void)pthread_mutex_unlock(&engine->lock);
	return status;
}

result_status engine_session_clone(struct inference_engine *engine,
				   const struct session_clone_command *command)
{
	if (engine == NULL || command == NULL ||
	    command->source_slot >= engine->description.session_slot_count ||
	    command->destination_slot >=
		    engine->description.session_slot_count ||
	    command->source_slot == command->destination_slot ||
	    command->token_count == 0 ||
	    command->token_count > engine->description.context_token_limit ||
	    (command->token_count & engine_kept_mask(engine)) != 0 ||
	    command->source_kind > SESSION_CLONE_CHECKPOINT ||
	    command->reserved_must_be_zero != 0) {
		return STATUS_INVALID_ARGUMENT;
	}
	(void)pthread_mutex_lock(&engine->lock);
	const uint32_t source = command->source_slot,
		       destination = command->destination_slot;
	const struct slot *const donor = &engine->slots[source];
	struct slot *const target = &engine->slots[destination];
	bool duplicate = false;
	for (uint32_t index = 0; index < engine->description.session_slot_count;
	     index++) {
		duplicate = duplicate ||
			    (engine->slots[index].phase != SLOT_IDLE &&
			     engine->slots[index].request_tag ==
				     command->request_tag);
	}
	const bool ordinary = command->source_kind == SESSION_CLONE_ORDINARY;
	const result_status status =
		engine->failure != OK ? engine->failure :
		engine->is_ending || donor->phase != SLOT_IDLE ||
				target->phase != SLOT_IDLE ||
				engine->slot_read_leased[source] ||
				engine->slot_read_leased[destination] ||
				engine->command_count ==
					engine->description.session_slot_count ?
					STATUS_BUSY_VALUE :
		command->source_generation !=
					engine->slot_generations[source] ||
				command->destination_generation !=
					engine->slot_generations[destination] ||
				duplicate ||
				command->token_count > donor->processed_count ||
				command->token_count > donor->token_count ||
				donor->reach_count < command->token_count ||
				(ordinary ?
					 donor->reach_count -
							 command->token_count >
						 engine->model.kept_lag :
					 donor->checkpoint_count !=
							 command->token_count ||
						 command->token_count <
							 donor->decoder_from) ?
					STATUS_INVALID_ARGUMENT :
		engine->slot_generations[destination] == UINT64_MAX ?
					STATUS_UNSUPPORTED :
					OK;
	if (status == OK) {
		struct queued_command *const queued =
			&engine->commands[(engine->command_first +
					   engine->command_count) %
					  engine->description.session_slot_count];
		*queued = (struct queued_command){
			.session = { .session_slot = destination,
				     .operation = SESSION_CLONE,
				     .request_tag = command->request_tag,
				     .descriptor = -1 },
			.clone = *command,
			.clone_submitted_ns = engine_now_ns()
		};
		engine->command_count++;
		engine->slot_generations[destination]++;
		pool_filled(engine, destination, command->token_count);
		engine->slot_read_leased[source] = true;
		engine->clone_metrics[destination] =
			(struct session_clone_metrics){ 0 };
		target->phase = SLOT_COMMANDED;
		target->request_tag = command->request_tag;
		target->is_cancelled = false;
		engine->live.sessions[destination].operation = SESSION_CLONE;
		engine->live.sessions[destination].idle_since_ns = 0;
		engine_woken(engine);
	}
	(void)pthread_mutex_unlock(&engine->lock);
	return status;
}

result_status engine_session_state(struct inference_engine *engine,
				   uint32_t session_slot,
				   struct session_state *state_out)
{
	if (engine == NULL || state_out == NULL ||
	    session_slot >= engine->description.session_slot_count) {
		return STATUS_INVALID_ARGUMENT;
	}
	(void)pthread_mutex_lock(&engine->lock);
	const struct slot *const slot = &engine->slots[session_slot];
	const result_status status =
		slot->phase == SLOT_IDLE &&
				!engine->slot_read_leased[session_slot] ?
			OK :
			STATUS_BUSY_VALUE;
	if (status == OK) {
		*state_out = (struct session_state){
			.reach_count = slot->reach_count,
			.decoder_from = slot->decoder_from,
			.checkpoint_count = slot->checkpoint_count,
			.thin_count = slot->thin_count,
			.generation = engine->slot_generations[session_slot],
			.clone = engine->clone_metrics[session_slot]
		};
	}
	(void)pthread_mutex_unlock(&engine->lock);
	return status;
}
