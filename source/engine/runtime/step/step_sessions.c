/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * step_sessions.c: step.h's snapshots of a session, and its mirror syncs. A snapshot is the program's session ranges
 * (model_program.h) for a session's first tokens, each identity once from its first range, in identity order
 * (step_snapshot.c moves them, a move through its own block). A save first syncs the session's mirrors (its first range
 * may be a mirror), and a load leaves them synced. A mirror sync moves the entries of the deferred hand-offs (step.h)
 * of a range of positions through the session block (the driver's, taken at the first need, or at create where front
 * steps defer hand-offs), a piece at a time: down from the card they leave, once for every hand-off of that source,
 * then up to each card, waited for.
 * An arena read (step_arena_read) takes pieces of a card's arena down through the same block.
 */
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#include "engine/backend/copy_records.h"
#include "common/hooks.h"
#include "step_driver.h"

#define OK STATUS_OK
#define THEN(call)        \
	(status != OK ?   \
		 status : \
		 (call)) /* the next call while every one before passed */
#define IDENTITY_OFFSET 0xCBF29CE484222325ull /* FNV-1a, 64 bits */
#define IDENTITY_PRIME PROGRAM_IDENTITY_PRIME
#define IDENTITY_RELAXED_EXPERTS \
	0x4558505F52454C31ull /* EXP_REL1: routed experts now relax with the trunk */

uint64_t step_session_bytes(const struct step_driver *driver,
			    uint32_t token_count)
{
	const struct execution_program *const program = driver->programs[0];
	uint64_t byte_count = 0;
	for (uint32_t index = 0; index < program->session_range_count;
	     index++) {
		const struct session_range *const range =
			&program->session_ranges[index];
		byte_count += index == 0 || range[-1].identity !=
						      range->identity ?
				      step_range_units(range, token_count) *
					      range->unit_bytes :
				      0;
	}
	return byte_count;
}

/* Whether two hand-offs carry the same entries of the same card. */
static bool is_same_source(const struct hand_off_record *hand_off,
			   const struct hand_off_record *other)
{
	return hand_off->from_card == other->from_card &&
	       hand_off->source_offset == other->source_offset &&
	       hand_off->session_stride == other->session_stride &&
	       hand_off->byte_count == other->byte_count &&
	       hand_off->entry_ratio == other->entry_ratio;
}

/* A piece of the entries of the deferred hand-offs of index's source, in the session block: up to each card they go to,
 * byte_count bytes at into of the session's range there, then their waits. */
MUST_CHECK static result_status piece_up(struct step_driver *driver,
					 uint32_t index, uint32_t session_slot,
					 uint64_t into, uint64_t byte_count)
{
	const struct execution_program *const program = driver->programs[0];
	const struct hand_off_record *const own = &program->hand_offs[index];
	result_status status = OK;
	for (uint32_t pass = 0; pass <= 1u; pass++) {
		for (uint32_t other = index;
		     other < program->hand_off_count && status == OK; other++) {
			const struct hand_off_record *const copy =
				&program->hand_offs[other];
			if (driver->deferred[other] == 0 ||
			    !is_same_source(copy, own)) {
				continue;
			}
			status =
				pass == 0 ?
					step_copy_begin(
						driver, copy->to_card,
						copy->destination_offset +
							session_slot *
								copy->session_stride +
							into,
						driver->session_block,
						byte_count, false) :
					card_wait(driver, copy->to_card);
		}
	}
	return status;
}

result_status step_mirror_sync(struct step_driver *driver,
			       uint32_t session_slot, uint32_t from,
			       uint32_t to)
{
	const struct execution_program *const program = driver->programs[0];
	result_status status = OK;
	for (uint32_t index = 0; index < program->hand_off_count; index++) {
		const struct hand_off_record *const own =
			&program->hand_offs[index];
		bool is_first = driver->deferred[index] != 0;
		for (uint32_t other = 0; other < index && is_first; other++) {
			is_first = driver->deferred[other] == 0 ||
				   !is_same_source(&program->hand_offs[other],
						   own);
		}
		if (!is_first) {
			continue;
		}
		/* positions p .. q emit the entries from p / ratio up to (q + 1) / ratio (model_program.h) */
		const uint64_t piece =
			STEP_SESSION_STAGING_BYTES / own->byte_count;
		const uint64_t end = to / own->entry_ratio;
		for (uint64_t entry = from / own->entry_ratio;
		     entry < end && status == OK; entry += piece) {
			const uint64_t into = entry * own->byte_count,
				       byte_count = (end - entry < piece ?
							     end - entry :
							     piece) *
						    own->byte_count;
			status = step_copy_begin(
				driver, own->from_card,
				own->source_offset +
					session_slot * own->session_stride +
					into,
				driver->session_block, byte_count, true);
			status = THEN(card_wait(driver, own->from_card));
			status = THEN(piece_up(driver, index, session_slot,
					       into, byte_count));
		}
	}
	return status;
}

/* step.h's refusals of a snapshot; logged. */
MUST_CHECK static result_status snapshot_check(const struct step_driver *driver,
					       uint32_t slot,
					       uint32_t token_count,
					       step_bytes_function move)
{
	if (driver != NULL && driver->failure != OK) {
		return driver->failure;
	}
	if (driver == NULL || move == NULL ||
	    slot >= driver->programs[0]->limits.session_capacity ||
	    token_count > driver->programs[0]->limits.context_token_limit ||
	    !step_pipeline_is_idle(driver)) {
		LOG_ERROR(
			"step: a snapshot refused: no driver or function, no such slot, a count beyond the context, "
			"or steps in flight");
		return STATUS_INVALID_ARGUMENT;
	}
	return OK;
}

/* A card's error in a move fails the driver, as a step's does. */
MUST_CHECK static result_status failure_noted(struct step_driver *driver,
					      result_status status)
{
	driver->failure = status == STATUS_DEVICE_ERROR ||
					  status == STATUS_TIMED_OUT ?
				  status :
				  driver->failure;
	return status;
}

static void context_freed(const struct step_move_request *request)
{
	if (request->context_free != NULL)
		request->context_free(request->context);
}

/* A saved slot's mirrors synced: the first range of an identity may be one. */
MUST_CHECK static result_status save_begun(struct step_driver *driver,
					   uint32_t session_slot,
					   uint32_t token_count)
{
	if (token_count > driver->token_counts[session_slot]) {
		LOG_ERROR("step: a snapshot of %" PRIu32
			  " tokens refused: the slot holds fewer",
			  token_count);
		return STATUS_INVALID_ARGUMENT;
	}
	const uint32_t from = driver->mirror_from[session_slot],
		       to = driver->mirror_to[session_slot];
	const result_status status =
		from < to ? step_mirror_sync(driver, session_slot, from, to) :
			    OK;
	if (status == OK) {
		driver->mirror_from[session_slot] = 0;
		driver->mirror_to[session_slot] = 0;
	}
	return status;
}

MUST_CHECK static result_status load_begun(struct step_driver *driver,
					   uint32_t session_slot,
					   uint32_t token_count)
{
	driver->token_counts[session_slot] =
		0; /* until the whole snapshot is in: a failed load keeps nothing */
	driver->mirror_from[session_slot] =
		0; /* a load puts every range of an identity: the mirrors lack nothing */
	driver->mirror_to[session_slot] = 0;
	/* the host copy holds the session it replaces */
	step_pool_host_reset(driver, session_slot);
	const result_status status =
		step_pool_trim(driver, session_slot, token_count);
	return THEN(step_pool_grow(driver, session_slot, token_count));
}

result_status step_session_move_begin(struct step_driver *driver,
				      const struct step_move_request *request,
				      struct step_move **move_out)
{
	const bool lacks_tokens = request != NULL && request->is_load &&
				  request->token_ids == NULL &&
				  request->token_count != 0;
	if (request == NULL || move_out == NULL || lacks_tokens) {
		LOG_ERROR("step: a snapshot refused: no request or tokens");
		return STATUS_INVALID_ARGUMENT;
	}
	result_status status = snapshot_check(driver, request->session_slot,
					      request->token_count,
					      request->move);
	if (status != OK)
		return status;
	status = request->is_load ?
			 load_begun(driver, request->session_slot,
				    request->token_count) :
			 save_begun(driver, request->session_slot,
				    request->token_count);
	return failure_noted(driver, THEN(step_snapshot_begin(driver, request,
							      false,
							      move_out)));
}

result_status step_session_move_advance(struct step_driver *driver,
					struct step_move *move,
					uint64_t stay_ns)
{
	if (driver == NULL || move == NULL || !step_pipeline_is_idle(driver))
		return STATUS_INVALID_ARGUMENT;
	const result_status status =
		driver->failure != OK ?
			driver->failure :
			failure_noted(driver, step_snapshot_advance(
						      driver, move, stay_ns));
	const struct step_move_request *const request =
		step_snapshot_request(move);
	if (status == OK && request->is_load && request->token_count != 0) {
		memcpy(driver->histories +
			       (size_t)request->session_slot *
				       driver->programs[0]
					       ->limits.context_token_limit,
		       request->token_ids,
		       request->token_count * sizeof(*request->token_ids));
		driver->token_counts[request->session_slot] =
			request->token_count;
	}
	return status;
}

result_status step_session_moves_ready(struct step_driver *driver)
{
	return driver == NULL	     ? STATUS_INVALID_ARGUMENT :
	       driver->failure != OK ? driver->failure :
				       step_snapshot_block(driver);
}

void step_session_move_end(struct step_driver *driver, struct step_move *move)
{
	if (driver != NULL && move != NULL)
		step_snapshot_end(driver, move);
}

result_status step_session_page(struct step_driver *driver,
				const struct step_move_request *request,
				uint32_t *held_tokens,
				uint64_t *moved_bytes_out)
{
	*moved_bytes_out = 0;
	const uint32_t session_slot = request->session_slot,
		       token_count = request->token_count;
	const bool is_out = !request->is_load;
	result_status status = snapshot_check(driver, session_slot, token_count,
					      request->move);
	if (status != OK) {
		context_freed(request);
		return status;
	}
	const uint32_t from = driver->mirror_from[session_slot],
		       to = driver->mirror_to[session_slot];
	/* out: the first range of an identity may be a mirror, so the session's syncs first, as for a save */
	status = is_out && from < to ?
			 step_mirror_sync(driver, session_slot, from, to) :
			 OK;
	if (status == OK && is_out) {
		driver->mirror_from[session_slot] = 0;
		driver->mirror_to[session_slot] = 0;
	}
	/* with a host copy the growing ranges go to it and come back from it, not through move; without one, a slot
	 * paged in is copied again from its next steps on */
	const bool by_host = step_pool_host_holds(driver);
	if (!is_out && !by_host)
		step_pool_host_reset(driver, session_slot);
	status = THEN(
		is_out ? step_pool_trim(driver, session_slot, token_count) :
			 step_pool_grow(driver, session_slot, token_count));
	/* the slot may hold for its checkpoint already, whose reach covers token_count and not what went out */
	status = THEN(
		is_out ? OK :
			 step_pool_hold(driver, session_slot, *held_tokens));
	const uint32_t held = step_pool_held(driver, session_slot);
	*held_tokens = is_out ? held : *held_tokens;
	status = THEN(*held_tokens > held ? STATUS_INVALID_ARGUMENT : OK);
	struct step_move_request pages = *request;
	pages.token_count = *held_tokens;
	if (status == OK && !by_host) {
		status = step_snapshot_move(driver, &pages, true,
					    moved_bytes_out);
	} else {
		context_freed(request);
		status = THEN(step_pool_host_page(driver, session_slot,
						  token_count, is_out));
	}
	status = THEN(is_out ? step_pool_trim(driver, session_slot, 0) : OK);
	return failure_noted(driver, status);
}

result_status step_session_discard(struct step_driver *driver,
				   uint32_t session_slot)
{
	if (driver == NULL ||
	    session_slot >= driver->programs[0]->limits.session_capacity ||
	    !step_pipeline_is_idle(driver)) {
		return STATUS_INVALID_ARGUMENT;
	}
	if (driver->failure != OK) {
		return driver->failure;
	}
	/* A new cold row starts at zero; never advertise an earlier prefix of partially overwritten state. */
	driver->token_counts[session_slot] = 0;
	driver->next_positions[session_slot] = 0;
	driver->mirror_from[session_slot] = 0;
	driver->mirror_to[session_slot] = 0;
	driver->session_sequences[session_slot] = 0;
	/* the host copy holds the session it replaces: none of it goes on in the next one (a pause reads it back) */
	step_pool_host_reset(driver, session_slot);
	const uint32_t index =
		step_round_index(&driver->last_rounds, session_slot);
	if (index < STEP_BATCH_MOST_SLOTS) {
		driver->last_rounds.valid_mask &= ~(1u << index);
		driver->last_rounds.rounds[index] =
			(struct step_round){ .session_slot = STEP_NO_SESSION };
	}
	if (driver->last_round.session_slot == session_slot) {
		driver->last_round =
			(struct step_round){ .session_slot = STEP_NO_SESSION };
	}
	return step_pool_trim(driver, session_slot, 0);
}

MUST_CHECK static result_status clone_range(struct step_driver *driver,
					    uint32_t card, uint64_t source,
					    uint64_t destination,
					    uint64_t bytes)
{
	if (bytes == 0) {
		return OK;
	}
	const struct exchange_copy_arguments copy = {
		{ EXCHANGE_OWN_ARENA, source },
		{ EXCHANGE_OWN_ARENA, destination },
		bytes
	};
	struct kernel_launch launch = { .kernel = BACKEND_COPY,
					.argument_byte_count = sizeof(copy) };
	memcpy(launch.argument, &copy, sizeof(copy));
	driver->uncovered_work[card] = true;
	return driver->backend->launch_run(driver->cards[card], &launch, 1u);
}

result_status step_session_clone(struct step_driver *driver,
				 uint32_t source_slot,
				 uint32_t destination_slot,
				 uint32_t token_count, bool checkpoint,
				 uint64_t *byte_count_out)
{
	if (driver != NULL && driver->failure != OK) {
		return driver->failure;
	}
	if (driver == NULL || byte_count_out == NULL ||
	    source_slot == destination_slot || token_count == 0 ||
	    source_slot >= driver->programs[0]->limits.session_capacity ||
	    destination_slot >= driver->programs[0]->limits.session_capacity ||
	    token_count > driver->programs[0]->limits.context_token_limit ||
	    token_count > driver->token_counts[source_slot] ||
	    (token_count & (driver->model.kept_granule - 1u)) != 0 ||
	    !step_pipeline_is_idle(driver) ||
	    (checkpoint && !step_checkpoint_supported(driver))) {
		return STATUS_INVALID_ARGUMENT;
	}
	/* Synchronizing the donor would alter its bytes/markers. A completed ordinary generation normally has no
	 * deferred mirror work; until a destination-only mirror repair is qualified, pending mirrors cold-miss. */
	if (driver->mirror_from[source_slot] < driver->mirror_to[source_slot]) {
		return STATUS_BUSY_VALUE;
	}
	/* its host copy is the donor's no more */
	step_pool_host_reset(driver, destination_slot);
	const struct execution_program *const program = driver->programs[0];
	uint64_t bytes = 0;
	for (uint32_t index = 0; index < program->session_range_count;
	     index++) {
		const struct session_range *const range =
			&program->session_ranges[index];
		const uint64_t count = step_range_units(range, token_count) *
				       range->unit_bytes;
		if (count > UINT64_MAX - bytes) {
			return STATUS_UNSUPPORTED;
		}
		bytes += count;
	}
	for (uint32_t index = 0;
	     checkpoint && index < program->checkpoint_count; index++) {
		const struct window_checkpoint *const range =
			&program->checkpoints[index];
		const uint64_t rows = token_count < range->window_rows ?
					      token_count :
					      range->window_rows;
		const uint64_t count = rows * range->row_bytes;
		if (count > UINT64_MAX - bytes) {
			return STATUS_UNSUPPORTED;
		}
		bytes += count;
	}
	result_status status = step_session_discard(driver, destination_slot);
	status = THEN(step_pool_grow(driver, destination_slot, token_count));
	for (uint32_t index = 0;
	     index < program->session_range_count && status == OK; index++) {
		const struct session_range *const range =
			&program->session_ranges[index];
		status = clone_range(
			driver, range->card,
			range->offset +
				(uint64_t)source_slot * range->session_stride,
			range->offset + (uint64_t)destination_slot *
						range->session_stride,
			step_range_units(range, token_count) *
				range->unit_bytes);
	}
	for (uint32_t index = 0;
	     checkpoint && index < program->checkpoint_count && status == OK;
	     index++) {
		const struct window_checkpoint *const range =
			&program->checkpoints[index];
		const uint64_t rows = token_count < range->window_rows ?
					      token_count :
					      range->window_rows;
		status = clone_range(
			driver, range->card,
			range->checkpoint_offset + (uint64_t)source_slot *
							   range->window_rows *
							   range->row_bytes,
			range->checkpoint_offset + (uint64_t)destination_slot *
							   range->window_rows *
							   range->row_bytes,
			rows * range->row_bytes);
	}
	/* Completion is global even if a later launch fails after earlier cards queued their copies. */
	for (uint32_t card = 0; card < program->card_count; card++) {
		const result_status waited = card_wait(driver, card);
		/* A failed drain outranks an earlier logical refusal: the device cannot safely run a cold fallback. */
		if (status == OK || waited == STATUS_DEVICE_ERROR ||
		    waited == STATUS_TIMED_OUT) {
			status = waited;
		}
	}
	if (status == OK) {
		const size_t context =
			(size_t)program->limits.context_token_limit;
		memcpy(driver->histories + (size_t)destination_slot * context,
		       driver->histories + (size_t)source_slot * context,
		       (size_t)token_count * sizeof(*driver->histories));
		driver->token_counts[destination_slot] = token_count;
		driver->next_positions[destination_slot] = token_count;
		*byte_count_out = bytes;
	}
	driver->failure = status == STATUS_DEVICE_ERROR ||
					  status == STATUS_TIMED_OUT ?
				  status :
				  driver->failure;
	return status;
}

uint64_t step_session_identity(const struct step_driver *driver)
{
	const struct execution_program *const program = driver->programs[0];
	const uint32_t limits[] = { (uint32_t)program->limits.state_width,
				    (uint32_t)program->limits.linear_profile,
				    (uint32_t)program->limits.linear_order };
	uint64_t hash = IDENTITY_OFFSET;
	for (uint32_t index = 0; index < sizeof(limits) / sizeof(limits[0]);
	     index++) {
		hash = (hash ^ limits[index]) * IDENTITY_PRIME;
	}
	/* Keep existing reference snapshots usable; relaxed CMP bits have a distinct identity. */
	if (program->limits.cmp_order != CMP_ORDER_REFERENCE) {
		hash = (hash ^ (uint32_t)program->limits.cmp_order) *
		       IDENTITY_PRIME;
		hash = (hash ^ program->limits.row_capacity) * IDENTITY_PRIME;
	}
	/* the model's limit words (their fold keeps every identity a snapshot saved before) */
	if (driver->model.limits_identity != NULL)
		hash = driver->model.limits_identity(&program->limits, hash);
	for (uint32_t index = 0; index < program->session_range_count;
	     index++) {
		const struct session_range *const range =
			&program->session_ranges[index];
		if (index == 0 || range[-1].identity != range->identity) {
			hash = (hash ^ range->identity) * IDENTITY_PRIME;
			hash = (hash ^ range->unit_bytes) * IDENTITY_PRIME;
			hash = (hash ^ range->unit_tokens) * IDENTITY_PRIME;
		}
	}
	/* Reject relaxed snapshots from the earlier trunk-only arithmetic. */
	hash = program->limits.cmp_order == CMP_ORDER_REFERENCE ?
		       hash :
		       (hash ^ IDENTITY_RELAXED_EXPERTS) * IDENTITY_PRIME;
	return driver->companion_segments == NULL ?
		       hash :
		       (hash ^ driver->companion_identity) * IDENTITY_PRIME;
}

result_status step_arena_read(struct step_driver *driver, uint32_t card,
			      uint64_t offset, uint64_t byte_count,
			      void *bytes_out)
{
	if (driver != NULL && driver->failure != OK)
		return driver->failure;
	const uint64_t arena =
		driver != NULL && card < driver->programs[0]->card_count ?
			driver->programs[0]->cards[card].arena_byte_count :
			0;
	if (driver == NULL || bytes_out == NULL || arena == 0 ||
	    driver->cards[card] == NULL || offset > arena ||
	    byte_count > arena - offset || !step_pipeline_is_idle(driver)) {
		LOG_ERROR(
			"step: an arena read refused: no driver or bytes, no such card, a range beyond its arena, "
			"or steps in flight");
		return STATUS_INVALID_ARGUMENT;
	}
	result_status status = driver->session_block != NULL ?
				       OK :
				       driver->backend->staging_allocate(
					       STEP_SESSION_STAGING_BYTES,
					       (void **)&driver->session_block);
	for (uint64_t done = 0, piece = 0; done < byte_count && status == OK;
	     done += piece) {
		piece = byte_count - done < STEP_SESSION_STAGING_BYTES ?
				byte_count - done :
				STEP_SESSION_STAGING_BYTES;
		status = step_copy_begin(driver, card, offset + done,
					 driver->session_block, piece, true);
		status = THEN(card_wait(driver, card));
		if (status == OK)
			memcpy((unsigned char *)bytes_out + done,
			       driver->session_block, piece);
	}
	driver->failure = status == STATUS_DEVICE_ERROR ||
					  status == STATUS_TIMED_OUT ?
				  status :
				  driver->failure;
	return status;
}

/* The driver's card for front-end work, or NULL (a missing argument, no such card, a card not open). */
static struct device_card *front_card(const struct step_driver *driver,
				      uint32_t card)
{
	return driver != NULL && card < driver->programs[0]->card_count ?
		       driver->cards[card] :
		       NULL;
}

result_status step_kernel_prepare(struct step_driver *driver, uint32_t card,
				  const char *kernel_file_name,
				  const char *function_name,
				  uint32_t argument_byte_count,
				  uint32_t *kernel_out)
{
	if (front_card(driver, card) == NULL || kernel_file_name == NULL ||
	    function_name == NULL || kernel_out == NULL ||
	    driver->backend->kernel_prepare == NULL) {
		LOG_ERROR(
			"step: a kernel not prepared: no driver, name or handle, or no such card");
		return STATUS_INVALID_ARGUMENT;
	}
	return driver->failure != OK ?
		       driver->failure :
		       driver->backend->kernel_prepare(
			       driver->cards[card], kernel_file_name,
			       function_name, argument_byte_count, kernel_out);
}

result_status step_arena_run(struct step_driver *driver, uint32_t card,
			     const struct step_arena_work *work)
{
	if (driver != NULL && driver->failure != OK)
		return driver->failure;
	const uint64_t arena =
		front_card(driver, card) != NULL ?
			driver->programs[0]->cards[card].arena_byte_count :
			0;
	const uint64_t staging = STEP_SESSION_STAGING_BYTES;
	const uint64_t upload_room =
		work != NULL && work->upload_count <= staging ?
			(work->upload_count + BACKEND_STAGING_ALIGNMENT_BYTES -
			 1u) / BACKEND_STAGING_ALIGNMENT_BYTES *
				BACKEND_STAGING_ALIGNMENT_BYTES :
			UINT64_MAX;
	const uint64_t pieces = work != NULL ? work->download_pieces : 0,
		       count = work != NULL ? work->download_count : 0;
	/* the last piece's offset, checked against the arena in 64 bits */
	uint64_t last = work != NULL ? work->download_offset : 0;
	if (pieces > 1u)
		last = work->download_stride < count ||
				       work->download_offset > arena ||
				       work->download_stride >
					       (arena - work->download_offset) /
						       (pieces - 1u) ?
			       UINT64_MAX :
			       work->download_offset +
				       (pieces - 1u) * work->download_stride;
	if (arena == 0 || work == NULL ||
	    (work->upload_count != 0 && work->upload == NULL) ||
	    (work->launch_count != 0 && work->launches == NULL) ||
	    (pieces != 0 && count != 0 && work->download_out == NULL) ||
	    work->upload_offset > arena ||
	    work->upload_count > arena - work->upload_offset ||
	    work->download_offset > arena || last > arena ||
	    count > arena - last || upload_room > staging ||
	    (count != 0 && pieces > (staging - upload_room) / count) ||
	    !step_pipeline_is_idle(driver)) {
		LOG_ERROR(
			"step: arena work refused: no driver or work, no such card, a range beyond its arena or the "
			"staging, or steps in flight");
		return STATUS_INVALID_ARGUMENT;
	}
	result_status status = driver->session_block != NULL ?
				       OK :
				       driver->backend->staging_allocate(
					       STEP_SESSION_STAGING_BYTES,
					       (void **)&driver->session_block);
	unsigned char *const upload = driver->session_block;
	unsigned char *const download = upload != NULL ? upload + upload_room :
							 NULL;
	status = status == OK && upload == NULL ? STATUS_OUT_OF_MEMORY : status;
	if (status == OK && work->upload_count != 0) {
		memcpy(upload, work->upload, work->upload_count);
		status = step_copy_begin(driver, card, work->upload_offset,
					 upload, work->upload_count, false);
	}
	if (status == OK && work->launch_count != 0) {
		driver->uncovered_work[card] = true;
		status = driver->backend->launch_run(driver->cards[card],
						     work->launches,
						     work->launch_count);
	}
	for (uint64_t piece = 0; status == OK && count != 0 && piece < pieces;
	     piece++)
		status = step_copy_begin(driver, card,
					 work->download_offset +
						 piece * work->download_stride,
					 download + piece * count, count, true);
	/* what was queued is waited for, whatever failed after it */
	const result_status waited = upload != NULL ? card_wait(driver, card) :
						      OK;
	status = status != OK ? status : waited;
	if (status == OK && count != 0 && pieces != 0)
		memcpy(work->download_out, download, pieces * count);
	driver->failure = status == STATUS_DEVICE_ERROR ||
					  status == STATUS_TIMED_OUT ?
				  status :
				  driver->failure;
	return status;
}
