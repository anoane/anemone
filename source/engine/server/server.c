/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * server.c: `anemone serve`, the HTTP front end. Contract: server.h; the head of a request is server_head.c's.
 *
 * One thread polls the stop descriptor, the engine's event descriptor, each connection and the listening socket, with
 * a timeout to the nearest deadline. A connection reads its head (looked at again only when a line end arrives),
 * answers what the head decides alone (a refusal, a missing key, a GET, a full queue) before any body is read, reads
 * a chat request's body, renders and encodes it and waits in its user's FIFO; round-robin users enter free session
 * slots, one active command per slot. Received data is erased when a connection closes, its credential once compared.
 * Events go by live request tag to their active command's connection. Every socket is non-blocking: output is sent as
 * far as the socket takes it, the rest when it polls writable; once a response is sent the connection shuts its side
 * and reads until the client closes (or SERVER_LINGER_SECONDS), so that the client sees the response and not
 * a reset. A new connection is taken only behind the others' events, so that a place freed in this round never
 * meets a poll result of the connection that had it.
 */
#include "server.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "models/model_prompt.h"
#include "common/hooks.h"
#include "engine/input/image/request_images.h"

_Static_assert(MODEL_PROMPT_MOST_IMAGES == IMAGE_MAX_IMAGES,
	       "a prompt's images are the request's");
#include "engine/formats/pack/pack.h"
#include "server_internal.h"
#include "engine/server/api/server_responses.h"
#include "engine/server/api/server_messages.h"
#include "engine/server/api/model_names.h"
#include "engine/runtime/scheduler/serving_cursor.h"

_Static_assert(MODEL_NAME_CAPACITY == PACK_MODEL_NAME_CAPACITY,
	       "an alias is as long as a pack's own name may be");

#define OK STATUS_OK
#define LINE_END_BYTES 2u
#define KEY_CHARACTERS "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~+/="
#define READ_PIECE_BYTES 65536u                     /* the most one recv asks for */
#define DRAIN_BYTES 4096u
#define CHUNK_SPARE_BYTES 64u /* a chunked body's framing read past a full buffer, a piece at a time */
#define LISTEN_BACKLOG 64
#define ACCEPT_PAUSE_SECONDS \
	0.1 /* until another connection is tried where none could be taken */
#define MILLISECONDS_PER_SECOND 1000.0
#define NANOSECONDS_PER_SECOND 1e9
#define IDENTIFIER_CAPACITY 48u
#define CONNECTION_MOST_BYTES \
	27320u /* v0.0.5-alpha's 27232, two requests' formats and schemas, a chunked body's framing, a
		  constraint, its place among the waiting and a shared beginning's state: every place of the
		  connection table is one */
#define CACHE_LEAST_SHARED_BYTES 256u              /* common template markers alone do not identify a conversation */
#define CACHE_SHARED_FRACTION 2u                  /* a shared system prompt must cover at least half the request */
#define QUEUE_OVERTAKE_TIMES \
	2u /* a request passes one with so many times its tokens to read, or more */
#define STOP_POLL 0u                                /* the places of the poll array before the connections */
#define EVENT_POLL 1u
#define LISTEN_POLL 2u
#define FOLDER_POLL 3u
#define CONTINUE_RESPONSE "HTTP/1.1 100 Continue\r\n\r\n"

_Static_assert(SERVER_MOST_HEAD_BYTES <= READ_PIECE_BYTES,
	       "a head must be read into one allocation, so that "
	       "no growth of the buffer leaves a copy of its credential behind");

/* The tokens of the first most of a prompt that a slot's history begins with. */
static uint32_t tokens_common(const struct http_server *server,
			      uint32_t session_slot, const uint32_t *token_ids,
			      uint32_t most)
{
	const uint32_t *const tokens =
		server->histories +
		(size_t)session_slot * server->description.context_token_limit;
	const uint32_t held = server->slot_histories[session_slot].token_count;
	const uint32_t end = held < most ? held : most;
	uint32_t common = 0;
	while (common < end && tokens[common] == token_ids[common]) {
		common++;
	}
	return common;
}

/* The tokens a command for a prompt may keep of a slot's history: their common prefix, at most what the cards ran
 * and one short of the whole prompt, ending where the engine keeps tokens, outside the prompt's images
 * (chat_images_cut) and no further back than it keeps them behind the slot's reach (serving_cursor.h); 0 for none. */
static uint32_t
prefix_kept_any(const struct http_server *server, uint32_t session_slot,
		const uint32_t *token_ids, uint32_t token_count,
		const uint8_t image_identity[SERVER_IMAGE_IDENTITY_BYTES],
		const struct chat_images *images, uint32_t mode)
{
	if (server->disable_prefix_reuse)
		return 0;
	ASSERT(server_tables_present(server));
	const struct slot_history *const history =
		&server->slot_histories[session_slot];
	if (memcmp(history->image_identity, image_identity,
		   sizeof(history->image_identity)) != 0) {
		return 0;
	}
	const uint32_t common =
		tokens_common(server, session_slot, token_ids, token_count);
	uint32_t kept = common < history->processed_count ?
				common :
				history->processed_count;
	kept = kept < token_count ? kept : token_count - 1u;
	kept &= ~(server->model.kept_granule - 1u); /* a power of two */
	kept = chat_images_cut(images, kept, server->model.kept_granule);
	const bool stable = server->description.prefill_prefix_stable != 0;
	/* Induction: earlier admitted histories ran cold or retained the same cold prefix. Same length pins all
	 * cold seams/forms. Mode 1 leaves the final THIN row; mode 2 observes resumable cold boundaries. Closed pairs
	 * need no slot replay. The stable form also admits nonshrinking prompts: its headless forms are fixed,
	 * and eight-row closure below the source sampling row preserves their owner phase. Images and imported
	 * snapshots have no such provenance. */
	static const uint8_t no_image[SERVER_IMAGE_IDENTITY_BYTES] = { 0 };
	if (mode != SERVER_PREFIX_LEGACY || stable) {
		if ((stable ? history->cold_prompt_count == 0 ||
				      token_count < history->cold_prompt_count :
			      history->cold_prompt_count != token_count) ||
		    history->from_snapshot ||
		    memcmp(image_identity, no_image, sizeof(no_image)) != 0)
			return 0;
		/* Generated THIN rows and the source's final sampling row are outside
		 * canonical prefill provenance. Eight-row closure preserves the
		 * slab-owner phase and leaves no compressor pair open. */
		if (stable) {
			if (kept >= history->cold_prompt_count)
				kept = history->cold_prompt_count - 1u;
			kept -= kept % SERVING_STABLE_GRANULE;
		}
		if (mode == SERVER_PREFIX_REPEAT) {
			if (kept + 1u != token_count ||
			    kept < history->decoder_from)
				return 0;
		} else if (engine_prefix_boundary(server->engine, token_count,
						  kept, history->decoder_from,
						  &kept) != OK) {
			return 0;
		}
	}
	if (history->reach_count - kept <= server->model.kept_lag) {
		return kept;
	}
	const uint32_t checkpoint = history->checkpoint_count;
	if (checkpoint == 0 || checkpoint > kept ||
	    chat_images_cut(images, checkpoint, server->model.kept_granule) !=
		    checkpoint)
		return 0;
	if (mode == SERVER_PREFIX_COLD_PLAN || stable) {
		uint32_t boundary = 0;
		return engine_prefix_boundary(server->engine, token_count,
					      checkpoint, history->decoder_from,
					      &boundary) == OK &&
				       boundary == checkpoint &&
				       (mode != SERVER_PREFIX_REPEAT ||
					checkpoint == kept) ?
			       checkpoint :
			       0u;
	}
	return mode == SERVER_PREFIX_LEGACY || checkpoint == kept ? checkpoint :
								    0u;
}

/* Of kept tokens, fewer than --prefix_reuse_tokens, those whose rows hold the bits of the prompt's own cold read: the
 * slot read them in a thin step's forms, and so would the prompt (engine_thin_prefix, whose recipe gives a row the
 * same bits beside any others in those forms). By induction over the places: a row's layers and cache entries follow
 * its token, its place, its form and the rows before it, all equal in both reads; so do the prompt's rows behind the
 * kept ones, and the first token's logit. A later token may be drawn in a step of one row in one run and beside drafts
 * in the other: the head's two forms are about 2 millionths apart, as with drafts in general. Tokens no such count
 * covers (a snapshot's, a copy's, an image prompt's) are read again. */
static uint32_t
thin_prefix_kept(const struct http_server *server, uint32_t session_slot,
		 uint32_t token_count,
		 const uint8_t image_identity[SERVER_IMAGE_IDENTITY_BYTES],
		 uint32_t kept)
{
	static const uint8_t no_image[SERVER_IMAGE_IDENTITY_BYTES] = { 0 };
	const struct slot_history *const history =
		&server->slot_histories[session_slot];
	if (memcmp(image_identity, no_image, sizeof(no_image)) != 0)
		return 0;
	const uint32_t thin = engine_thin_prefix(
		server->engine, token_count,
		kept < history->thin_count ? kept : history->thin_count);
	return thin >= history->decoder_from &&
			       (history->reach_count - thin <=
					server->model.kept_lag ||
				thin == history->checkpoint_count) ?
		       thin :
		       0u;
}

/* prefix_kept_any's tokens where they are --prefix_reuse_tokens or more, else thin_prefix_kept's: a shorter prefix (BOS
 * and role tokens, a short prompt sent again) whose rows an earlier request read in other steps than the prompt's own
 * plan is read again with the prompt, fewer rows than the least wide step (queue3, 21 Dec 2026: a 58,715-token prompt
 * behind 2 kept tokens took one T=0 text on TP4_FITQ behind a 19-token request and another behind a 1,207-token
 * one). */
uint32_t server_prefix_kept_mode(
	const struct http_server *server, uint32_t session_slot,
	const uint32_t *token_ids, uint32_t token_count,
	const uint8_t image_identity[SERVER_IMAGE_IDENTITY_BYTES],
	uint32_t mode)
{
	const uint32_t kept = prefix_kept_any(server, session_slot, token_ids,
					      token_count, image_identity, NULL,
					      mode);
	return kept >= server->prefix_reuse_tokens ?
		       kept :
		       thin_prefix_kept(server, session_slot, token_count,
					image_identity, kept);
}

uint32_t
server_prefix_kept(const struct http_server *server, uint32_t session_slot,
		   const uint32_t *token_ids, uint32_t token_count,
		   const uint8_t image_identity[SERVER_IMAGE_IDENTITY_BYTES])
{
	return server_prefix_kept_mode(server, session_slot, token_ids,
				       token_count, image_identity,
				       server->exact_prefix_reuse);
}

uint32_t server_prompt_kept(const struct http_server *server,
			    uint32_t session_slot,
			    const struct connection *connection, uint32_t mode)
{
	ASSERT(server_tables_present(server));
	uint32_t token_count = connection->token_count;
	/* The exact policies keep whole prompts' text alone: their provenance knows no beginning of an image prompt */
	const uint8_t *const identity =
		mode == SERVER_PREFIX_LEGACY &&
				server->description.prefill_prefix_stable == 0 ?
			chat_images_lineage(connection->images,
					    connection->image_identity,
					    server->slot_histories[session_slot]
						    .image_identity,
					    &token_count) :
			connection->image_identity;
	const uint32_t kept = prefix_kept_any(server, session_slot,
					      connection->token_ids,
					      token_count, identity,
					      connection->images, mode);
	return kept >= server->prefix_reuse_tokens ?
		       kept :
		       thin_prefix_kept(server, session_slot,
					connection->token_count,
					connection->image_identity, kept);
}

/* Counts a prompt that begins cold although an idle slot of its namespace ran more of its first tokens than a kept
 * prefix may lie behind the slot's reach: the slot went on too far behind them, and no checkpoint stands there. None
 * under the policies that read a prompt cold for its bits' sake. */
static void prefix_loss_counted(struct http_server *server,
				const struct connection *connection)
{
	uint32_t longest = 0;
	const bool is_policy_cold =
		server->disable_prefix_reuse ||
		server->exact_prefix_reuse != SERVER_PREFIX_LEGACY ||
		server->description.prefill_prefix_stable != 0;
	for (uint32_t slot = 0;
	     !is_policy_cold &&
	     connection->token_count > server->model.kept_lag &&
	     slot < server->description.session_slot_count;
	     slot++) {
		const struct slot_history *const history =
			&server->slot_histories[slot];
		uint32_t most = connection->token_count;
		if (server->active[slot].token_ids != NULL ||
		    server->slot_read_leased[slot] ||
		    !server_cache_namespace_equal(
			    &history->cache_namespace,
			    &connection->cache_namespace) ||
		    memcmp(chat_images_lineage(connection->images,
					       connection->image_identity,
					       history->image_identity, &most),
			   history->image_identity,
			   sizeof(history->image_identity)) != 0)
			continue;
		const uint32_t common =
			tokens_common(server, slot, connection->token_ids,
				      most < history->processed_count ?
					      most :
					      history->processed_count);
		longest = common > longest ? common : longest;
	}
	if (longest > server->model.kept_lag) {
		server->live.prefix_lost_requests++;
		server->live.prefix_lost_tokens += longest;
	}
}

/* The tokens a head's command reserves: its prompt and its limit, within the context, or under a growing reserve its
 * prompt and a growth step (engine_submit's own reserve). */
static uint32_t room_tokens_of(const struct http_server *server,
			       const struct connection *connection)
{
	const uint32_t remaining = server->description.context_token_limit -
				   connection->token_count;
	return engine_command_room(server->engine, connection->token_count,
				   connection->request.max_tokens > remaining ?
					   remaining :
					   connection->request.max_tokens);
}

/* Of the tokens a request may keep in a slot, those that speak for the slot: all where it goes on with the slot's
 * chat (it shares the last prompt, whose last token may open the reasoning a client leaves out of the next) or where
 * the slot keeps at least what it loses; else none: it only begins like that chat, whose next turn would read the rest
 * again. */
static uint32_t kept_counted(const struct http_server *server,
			     const struct slot_history *history, uint32_t kept)
{
	const uint32_t lost = history->processed_count > kept ?
				      history->processed_count - kept :
				      0u;
	const bool goes_on = history->prompt_token_count != 0 &&
			     kept + server->model.kept_granule >=
				     history->prompt_token_count;
	return goes_on || kept >= lost ? kept : 0u;
}

/* The free slot that holds nothing and was used least recently, where the elastic pool has room there for the request
 * beside every session it holds (a growing reserve takes that room at once: its command comes next) and no head waits
 * for room; else chosen. */
static uint32_t empty_slot_or(const struct http_server *server,
			      const struct connection *connection,
			      uint32_t chosen)
{
	const uint32_t count = server->description.session_slot_count;
	uint32_t empty = count;
	for (uint32_t slot = 0; slot < count; slot++) {
		if (server->active[slot].token_ids == NULL &&
		    !server->slot_read_leased[slot] &&
		    server->slot_histories[slot].token_count == 0 &&
		    (empty == count ||
		     server->slot_histories[slot].last_used <
			     server->slot_histories[empty].last_used))
			empty = slot;
	}
	const bool fits =
		empty != count && server->pool_held == NO_CONNECTION &&
		POOL_CALL(room, engine_session_room)(
			server->engine, empty,
			room_tokens_of(server, connection)) == ENGINE_ROOM_FITS;
	return fits ? empty : chosen;
}

/* Protection is a preference over free slots, never a reservation that stalls dispatch. Namespace identity gates
 * content matching before numeric eligibility; affinity cannot make a nonmatching prefix reusable. A request that goes
 * on with no slot's chat (kept_counted) takes an empty slot (empty_slot_or), else the oldest of those it shares a
 * beginning with, short chats all (kept_lag), else the oldest. */
uint32_t server_chosen_session_slot(const struct http_server *server,
				    const struct connection *connection,
				    double now, uint32_t *kept_out)
{
	ASSERT(server_tables_present(server));
	if (connection->waiting_snapshot_slot >= WAITING_SNAPSHOT_READY &&
	    connection->waiting_snapshot_slot < NO_WAITING_SNAPSHOT) {
		const uint32_t reserved = connection->waiting_snapshot_slot -
					  WAITING_SNAPSHOT_READY;
		if (reserved < server->description.session_slot_count &&
		    server->active[reserved].token_ids == NULL &&
		    !server->slot_read_leased[reserved] &&
		    server_cache_namespace_equal(
			    &server->slot_histories[reserved].cache_namespace,
			    &connection->cache_namespace)) {
			*kept_out = server_prompt_kept(
				server, reserved, connection,
				connection->fork_prepared ?
					SERVER_PREFIX_COLD_PLAN :
					server->exact_prefix_reuse);
			return reserved;
		}
	}
	uint32_t chosen = server->description.session_slot_count, best = 0,
		 best_kept = 0;
	bool chosen_protected = true, chosen_affinity = false;
	for (uint32_t session_slot = 0;
	     session_slot < server->description.session_slot_count;
	     session_slot++) {
		if (server->active[session_slot].token_ids != NULL ||
		    server->slot_read_leased[session_slot]) {
			continue;
		}
		const struct slot_history *const history =
			&server->slot_histories[session_slot];
		const bool same = server_cache_namespace_equal(
			&history->cache_namespace,
			&connection->cache_namespace);
		const uint32_t kept =
			same ? server_prompt_kept(server, session_slot,
						  connection,
						  server->exact_prefix_reuse) :
			       0;
		const uint32_t counted = kept_counted(server, history, kept);
		const bool shares = kept != 0, best_shares = best_kept != 0;
		const bool protected =
			!same && history->token_count != 0 &&
			server->session_grace_seconds != 0 &&
			now < history->last_active_seconds +
					server->session_grace_seconds;
		const bool affinity =
			same && connection->cache_namespace.has_session != 0;
		const bool is_older =
			chosen != server->description.session_slot_count &&
			server->slot_histories[session_slot].last_used <
				server->slot_histories[chosen].last_used;
		if (chosen == server->description.session_slot_count ||
		    (chosen_protected && !protected) ||
		    (chosen_protected == protected &&
		     (counted > best ||
		      (counted == best && affinity && !chosen_affinity) ||
		      (counted == best && affinity == chosen_affinity &&
		       ((shares && !best_shares) ||
			(shares == best_shares && is_older)))))) {
			chosen = session_slot;
			best = counted;
			best_kept = kept;
			chosen_protected = protected;
			chosen_affinity = affinity;
		}
	}
	if (best == 0 && best_kept != 0 && !chosen_affinity) {
		const uint32_t empty =
			empty_slot_or(server, connection, chosen);
		best_kept = empty == chosen ? best_kept : 0u;
		chosen = empty;
	}
	if (best_kept == 0 && server->session_fork != 0) {
		chosen = server_fork_destination(server, connection, chosen,
						 now);
	}
	*kept_out = best_kept;
	return chosen;
}

bool server_commands_are_active(const struct http_server *server)
{
	ASSERT(server_tables_present(server));
	for (uint32_t session_slot = 0;
	     session_slot < server->description.session_slot_count;
	     session_slot++) {
		if (server->active[session_slot].token_ids != NULL) {
			return true;
		}
	}
	return false;
}

/* Wrap is permitted only past tags whose final event was already taken. */
uint32_t server_next_tag(struct http_server *server)
{
	/* At most one live tag a slot: one of slots + 1 successive candidates is free. */
	for (uint32_t attempt = 0;
	     attempt <= server->description.session_slot_count; attempt++) {
		server->next_tag++;
		bool is_live = false;
		for (uint32_t session_slot = 0;
		     session_slot < server->description.session_slot_count;
		     session_slot++) {
			is_live = is_live ||
				  (server->active[session_slot].token_ids !=
					   NULL &&
				   server->active[session_slot].request_tag ==
					   server->next_tag);
		}
		if (!is_live) {
			return server->next_tag;
		}
	}
	/* Unreachable: callers never mutate active in
	 * this single-threaded function. Retain a defined return for C11. */
	return server->next_tag;
}

static double monotonic_seconds(void)
{
    struct timespec now = {0};
    const bool clock_was_read = clock_gettime(CLOCK_MONOTONIC, &now) == 0;
    return clock_was_read ? (double)now.tv_sec + (double)now.tv_nsec / NANOSECONDS_PER_SECOND : 0.0;
}

/* ---- connections ------------------------------------------------------------------------------------------- */

_Static_assert(sizeof(struct connection) <= CONNECTION_MOST_BYTES,
	       "a connection field grows every place of the connection table");

/* The converted Chat spans, or after encoding the declared tool names, erased and given back. */
static void converted_erased(struct connection *connection)
{
	if (connection->responses_input.bytes != NULL) {
		explicit_bzero(connection->responses_input.bytes,
			       connection->responses_input.count);
	}
	byte_buffer_free(&connection->responses_input);
}

_Static_assert(SERVER_MOST_HEAD_BYTES <=
		       BYTE_BUFFER_MOST_BYTES - CHAT_MOST_BODY_BYTES,
	       "a request's head and body share one byte buffer");

/* A worker owns a copy of the message spans: it downloads, decodes and preprocesses a request's images (the model's
 * processor is pure); no image is decoded on the polling thread. Only the polling thread touches connection_index,
 * started and tokens. IMAGE_WORKERS jobs run at once and the rest of IMAGE_JOBS wait, started in admission order as
 * workers free. A disconnect drops a waiting job at once and a running one's index, so reuse of a connection never
 * reuses a result; the running one ends behind the image it is at, as at shutdown. The tokenizer and queue remain
 * on the poller. A job holds its messages copy, at most IMAGE_MAX_REQUEST_BYTES of originals and patches, and while
 * it decodes one image, at most IMAGE_MAX_DECOMPRESSED_BYTES of planes and its RGB result. */
#define IMAGE_POLL_SECONDS 0.005
#define IMAGE_DOWNLOADS_OFF \
	"image downloads are off on this server (--image_download=0); send the image as a data URL"
#define IMAGES_UNSUPPORTED \
	"this server takes text only: its model, its GPU split (--placement; a TP4 split of a map needs " \
	"--tp_images=1) or its exact profile has no image encoder"
#define IMAGES_UNRENDERED \
	"a request with images is not rendered: its token ids are known only once its images are prepared"
struct image_job {
	pthread_t thread;
	uint64_t order;
	uint32_t connection_index, token_count, source_count;
	uint32_t *tokens;
	bool started;
	bool allow_private;
	atomic_bool
		is_cancelled; /* the polling thread's word: nobody waits for the images any more */
	uint32_t most_tokens;
	const struct image_processor *processor;
	struct chat_image_source sources[IMAGE_MAX_IMAGES];
	struct chat_images *images;
	struct image_refusal refusal;
	uint32_t status;
	size_t message_bytes;
	char messages[];
};

static void image_job_destroy(struct image_job *job)
{
	explicit_bzero(job->messages, job->message_bytes);
	free(job->tokens);
	chat_images_destroy(job->images);
	free(job->images);
	free(job);
}

static void *load_images(void *opaque)
{
	struct image_job *job = opaque;
	job->status = chat_images_load(job->messages, job->message_bytes,
				       job->sources, job->source_count,
				       job->allow_private, &job->is_cancelled,
				       job->images, &job->refusal);
	if (job->status == 0)
		job->status = chat_images_process(job->images, job->processor,
						  job->most_tokens,
						  &job->is_cancelled,
						  &job->refusal);
	return NULL;
}

static uint32_t image_jobs_running(const struct http_server *server)
{
	uint32_t running = 0;
	for (uint32_t slot = 0; slot < IMAGE_JOBS; slot++)
		running += server->image_jobs[slot] &&
					   server->image_jobs[slot]->started ?
				   1u :
				   0u;
	return running;
}

static bool image_job_run(struct image_job *job)
{
	job->started = pthread_create(&job->thread, NULL, load_images, job) ==
		       0;
	return job->started;
}

static uint32_t image_job_start(struct http_server *server, uint32_t index,
				const char *messages, size_t size,
				uint32_t count,
				const struct chat_image_source *sources,
				uint32_t tokens)
{
	uint32_t slot = 0;
	while (slot < IMAGE_JOBS && server->image_jobs[slot])
		slot++;
	if (slot == IMAGE_JOBS)
		return HTTP_UNAVAILABLE;
	if (size > CHAT_MOST_BODY_BYTES || count > IMAGE_MAX_IMAGES ||
	    tokens == 0)
		return HTTP_SERVER_ERROR;
	struct image_job *job = FAULT_POINT(server_memory) ?
					NULL :
					calloc(1, sizeof(*job) + size);
	if (!job)
		return HTTP_SERVER_ERROR;
	job->images = calloc(1, sizeof(*job->images));
	job->tokens = malloc((size_t)tokens * sizeof(*job->tokens));
	if (!job->images || !job->tokens) {
		image_job_destroy(job);
		return HTTP_SERVER_ERROR;
	}
	job->connection_index = index;
	job->message_bytes = size;
	job->token_count = tokens;
	job->source_count = count;
	job->allow_private = server->image_allow_private;
	job->most_tokens = server->image_tokens;
	job->processor = server->image_processor;
	memcpy(job->messages, messages, size);
	memcpy(job->sources, sources, count * sizeof(*sources));
	memcpy(job->tokens, server->encoded, tokens * sizeof(*job->tokens));
	job->order = server->image_jobs_admitted++;
	if (image_jobs_running(server) < IMAGE_WORKERS && !image_job_run(job)) {
		image_job_destroy(job);
		return HTTP_SERVER_ERROR;
	}
	server->image_jobs[slot] = job;
	server->connections[index].phase = PHASE_IMAGES;
	return 0;
}

/* The image job of a connection that no longer waits for it: a worker leaves it behind the image it is at. */
static void image_job_left(struct http_server *server, uint32_t index)
{
	for (uint32_t slot = 0; slot < IMAGE_JOBS; slot++) {
		struct image_job *const job = server->image_jobs[slot];
		if (job && job->connection_index == index && job->started) {
			job->connection_index = NO_CONNECTION;
			atomic_store_explicit(&job->is_cancelled, true,
					      memory_order_relaxed);
		} else if (job && job->connection_index == index) {
			server->image_jobs[slot] = NULL;
			image_job_destroy(job);
		}
	}
}

static void connection_close(struct http_server *server, uint32_t index)
{
    struct connection *const connection = &server->connections[index];
    if (server->pool_held == index) { /* the head the pool held goes */
	    server->pool_held = NO_CONNECTION;
    }
    if (connection->phase == PHASE_IMAGES)
	    image_job_left(server, index);
    if (server->metrics.enabled)
	    server_metrics_http_done(server, connection, monotonic_seconds());
    server_stats_disconnected(server, connection, monotonic_seconds());
    uint32_t kept = 0;
    for (uint32_t session_slot = 0;
	 session_slot < server->description.session_slot_count;
	 session_slot++) {
	    struct active_command *const active = server->active + session_slot;
	    if (active->token_ids != NULL && active->connection == index) {
		    active->disconnected_live = connection->live;
		    active->connection = NO_CONNECTION;
		    if (engine_cancel(server->engine, session_slot) != OK) {
			    LOG_ERROR(
				    "server: the engine refused to cancel the command of a connection that closed");
		    }
	    }
    }
    for (uint32_t place = 0; place < server->waiting_count; place++) {
        server->waiting[kept] = server->waiting[place];
        kept += server->waiting[place] != index ? 1u : 0u;
    }
    server->waiting_count = kept;
    if (connection->descriptor >= 0 && close(connection->descriptor) != 0) {
	    LOG_DEBUG_ENTRY(
		    "server: a connection's socket did not close cleanly");
    }
    free(connection->token_ids);
    chat_images_destroy(connection->images);
    free(connection->images);
    server_constraint_destroy(connection->constraint);
    if (connection->input.bytes != NULL) {
        explicit_bzero(connection->input.bytes, connection->input.count);     /* the request: a key, a prompt */
    }
    converted_erased(connection);
    if (connection->responses_fields.bytes != NULL) {
	    explicit_bzero(connection->responses_fields.bytes,
			   connection->responses_fields.count);
    }
    byte_buffer_free(&connection->responses_fields);
    byte_buffer_free(&connection->input);
    chat_answer_free(&connection->answer);
    memset(connection, 0, sizeof(*connection));
    connection->descriptor = -1;
}

/* Sends what the output holds as far as the socket takes it; a response sent whole ends the sending. False when the
 * connection is to be closed. */
static bool output_sent(struct http_server *server,
			struct connection *connection, double now)
{
	struct byte_buffer *const output = &connection->answer.output;
	if (server->metrics.enabled)
		server_metrics_http_output(connection);
	if (output->is_short) {
		LOG_WARNING_ENTRY(
			"server: a response was above %u bytes, or its memory was refused: its connection closes",
			CHAT_MOST_OUTPUT_BYTES);
		return false;
	}
	bool has_progress = !connection->is_writing;
	while (output->sent < output->count) {
		const ssize_t sent = send(connection->descriptor,
					  output->bytes + output->sent,
					  output->count - output->sent,
					  MSG_NOSIGNAL);
		if (sent <= 0 && !(sent < 0 && errno == EINTR)) {
			/* by the clock: a response may have taken long to make since now was read */
			if (has_progress)
				connection->write_deadline =
					monotonic_seconds() +
					SERVER_WRITE_SECONDS;
			connection->is_writing = true;
			return sent < 0 &&
			       (errno == EAGAIN || errno == EWOULDBLOCK);
		}
		if (sent > 0 && connection->live_is_request &&
		    connection->request.is_streamed &&
		    connection->answer.request != NULL) {
			static const char header_end[] = "\r\n\r\n";
			for (size_t index = 0; index < (size_t)sent; index++) {
				const char byte =
					output->bytes[output->sent + index];
				if (!connection->live_body_started) {
					connection->live_header_match =
						byte == header_end[connection
									   ->live_header_match] ?
							connection->live_header_match +
								1u :
						byte == header_end[0] ? 1u :
									0;
					connection->live_body_started =
						connection->live_header_match ==
						sizeof(header_end) - 1u;
				} else if (byte == '\n' &&
					   connection->live_last_newline) {
					connection->live.events_sent++;
					connection->live_last_newline = false;
				} else {
					connection->live_last_newline = byte ==
									'\n';
				}
			}
		}
		output->sent += sent > 0 ? (size_t)sent : 0;
		connection->live.bytes_sent += sent > 0 ? (uint64_t)sent : 0;
		server_stats_output(server, connection);
		has_progress = has_progress || sent > 0;
	}
    output->count = output->sent = 0;
    connection->is_writing = false;
    if (connection->phase == PHASE_SENDING) {
        connection->live.events_sent = connection->live_is_request &&
            (!connection->request.is_streamed || connection->answer.request == NULL)
            ? 1u : connection->live.events_sent;
	server_stats_output(server, connection);
	if (server->metrics.enabled)
		server_metrics_http_done(server, connection,
					 monotonic_seconds());
	connection->phase = PHASE_DRAINING;
	connection->read_deadline = now + SERVER_LINGER_SECONDS;
	return shutdown(connection->descriptor, SHUT_WR) == 0;
    }
    return true;
}

/* The response written into the output goes. False when the connection is to be closed. */
static bool response_sent(struct http_server *server,
			  struct connection *connection, double now)
{
    connection->phase = PHASE_SENDING;
    return output_sent(server, connection, now);
}

static bool refusal_sent(struct http_server *server,
			 struct connection *connection,
			 const struct chat_refusal *refusal, const char *body,
			 double now)
{
	if (connection->head.route == CHAT_ROUTE_RENDER) {
		/* Not in refused_400 or the user's refused: no request to be served was refused. */
		server->live.refused_auth +=
			refusal->status == HTTP_UNAUTHORIZED ? 1u : 0u;
		server->live.failed_requests +=
			refusal->status == HTTP_SERVER_ERROR ? 1u : 0u;
	} else {
		server_stats_refused(server, connection, refusal->status, now);
	}
	chat_refusal_write(&connection->answer.output, refusal, body,
			   connection->head.route);
	/* no route takes HEAD; its refusal has no body, however little of the head has arrived */
	static const char head_method[] = "HEAD ";
	if (connection->input.count >= sizeof(head_method) - 1u &&
	    memcmp(connection->input.bytes, head_method,
		   sizeof(head_method) - 1u) == 0)
		chat_body_drop(&connection->answer.output);
	return response_sent(server, connection, now);
}

/* Count from the admitted indices, so disconnect, dispatch and snapshot waits cannot leave quota debt. images: the
 * request's own (none before its body is read), which with the waiting ones' may not pass WAITING_IMAGE_BYTES. */
static bool waiting_is_full(const struct http_server *server, const char *user,
			    const struct chat_images *images)
{
    uint32_t count = 0;
    uint64_t image_bytes = chat_images_bytes(images);
    for (uint32_t place = 0; place < server->waiting_count; place++) {
        const struct connection *const waiting = &server->connections[server->waiting[place]];
        count += strcmp(waiting->live.user, user) == 0 ? 1u : 0u;
        image_bytes += images != NULL ? chat_images_bytes(waiting->images) : 0u;
    }
    return server->waiting_count >= server->queue_depth || count >= server->user_queue_depth ||
	   (server->waiting_count != 0 && image_bytes > WAITING_IMAGE_BYTES);
}

/* The waiting requests (connection indices) next_started passes in a round: the head the elastic pool holds and those
 * behind it that need new granules. */
struct passed_requests {
	uint32_t count, indices[SERVER_MOST_WAITING];
};

static bool is_passed(const struct passed_requests *passed, uint32_t index)
{
	for (uint32_t entry = 0; passed != NULL && entry < passed->count;
	     entry++) {
		if (passed->indices[entry] == index)
			return true;
	}
	return false;
}

/* The poll thread owns both lists. A turn of an explicit session follows every earlier turn, including
 * one whose client went away before the engine's final event. */
static bool session_ahead(const struct http_server *server, uint32_t place)
{
	const struct cache_namespace *const session =
		&server->connections[server->waiting[place]].cache_namespace;
	if (!server->queue_pass_loads || !session->has_session)
		return false;
	for (uint32_t i = 0; i < place; i++)
		if (server_cache_namespace_equal(
			    session, &server->connections[server->waiting[i]]
					      .cache_namespace))
			return true;
	for (uint32_t i = 0; i < server->description.session_slot_count; i++)
		if (server->active[i].token_ids != NULL &&
		    server_cache_namespace_equal(
			    session, &server->active[i].cache_namespace))
			return true;
	return false;
}

/* Lifetime username ordinals survive key reloads. The first matching index is that user's FIFO head; a request of
 * passed (next_started's pool waits) is not, and the user's next one is, unless the passed one is a granted turn. */
static uint32_t waiting_head(const struct http_server *server,
			     uint32_t *user_out,
			     const struct passed_requests *passed)
{
    const uint32_t count = server->live.user_count;
    const uint32_t first = server->last_waiting_user < count ? (server->last_waiting_user + 1u) % count : 0;
    uint32_t chosen = server->waiting_count, chosen_user = 0;
    /* a request whose shared beginning has come takes its slot before an earlier one that waited for a slot */
    for (uint32_t place = 0; place < server->waiting_count; place++) {
	    const struct connection *const connection =
		    &server->connections[server->waiting[place]];
	    const uint32_t slot =
		    connection->waiting_snapshot_slot - WAITING_SNAPSHOT_READY;
	    if (connection->prefix_computed_tokens != 0 &&
		slot < server->description.session_slot_count &&
		server->active[slot].token_ids == NULL &&
		!is_passed(passed, server->waiting[place]) &&
		!session_ahead(server, place)) {
		    for (uint32_t user = 0; user < count; user++) {
			    if (strcmp(connection->live.user,
				       server->live.users[user].user) == 0) {
				    *user_out = user;
			    }
		    }
		    return place;
	    }
    }
    for (uint32_t round = 0; round < count; round++) {
        bool passed_load = false;
        const uint32_t user = (first + round) % count;
        for (uint32_t place = 0; place < server->waiting_count; place++) {
            const struct connection *const connection = &server->connections[server->waiting[place]];
            if (strcmp(connection->live.user, server->live.users[user].user) == 0) {
                if (passed_load && !connection->cache_namespace.has_session)
                    break;
                const uint32_t slot = connection->waiting_snapshot_slot;
		/* a granted slot that another request took while this one waited for room is no grant */
		const bool is_granted =
			slot >= WAITING_SNAPSHOT_READY &&
			slot < NO_WAITING_SNAPSHOT &&
			server->active[slot - WAITING_SNAPSHOT_READY]
					.token_ids == NULL;
		if (is_passed(passed, server->waiting[place])) {
			if (is_granted)
				break; /* none of the user's later requests overtakes its granted turn */
			continue; /* it waits for the pool's room this round */
		}
		if (slot >= WAITING_SNAPSHOT_READY && session_ahead(server, place))
			continue;
		if (is_granted) {
			if (!server->slot_read_leased[slot -
						      WAITING_SNAPSHOT_READY]) {
				*user_out = user;
				/* Finish the granted turn before another head consumes its prefix. */
				return place;
			}
			break;
		}
		if (slot < WAITING_SNAPSHOT_READY && slot < server->description.session_slot_count &&
                    server->active[slot].token_ids != NULL &&
                    server->active[slot].request_tag == connection->waiting_snapshot_tag) {
			if (server->active[slot].is_shared_prefix)
				continue; /* its beginning is computed: the user's others need not wait for that */
			if (server->queue_pass_loads && server->active[slot].operation == SESSION_LOAD &&
			    connection->cache_namespace.has_session) {
				passed_load = true;
				continue;
			}
			break; /* the user's later requests cannot overtake its waiting FIFO head */
		}
		if (chosen == server->waiting_count) {
			chosen = place;
			chosen_user = user;
		}
		break;
	    }
	}
    }
    if (chosen != server->waiting_count) {
        *user_out = chosen_user;
    }
    return chosen;
}

void server_waiting_joined(struct http_server *server, uint32_t index)
{
	struct connection *const connection = &server->connections[index];
	uint32_t held = 0;
	for (uint32_t slot = 0; server->queue_overtakes != 0 &&
				slot < server->description.session_slot_count;
	     slot++) {
		const uint32_t kept =
			server_cache_namespace_equal(
				&server->slot_histories[slot].cache_namespace,
				&connection->cache_namespace) ?
				server_prompt_kept(server, slot, connection,
						   server->exact_prefix_reuse) :
				0;
		held = kept > held ? kept : held;
	}
	connection->tokens_to_read = connection->token_count - held;
	connection->overtaken = 0;
	uint32_t place = server->waiting_count;
	for (uint32_t ahead = place; ahead != 0; ahead--) {
		struct connection *const other =
			&server->connections[server->waiting[ahead - 1u]];
		if (strcmp(other->live.user, connection->live.user) != 0)
			continue; /* the users take turns wherever theirs lie */
		if (server->queue_pass_loads &&
		    connection->cache_namespace.has_session &&
		    server_cache_namespace_equal(&other->cache_namespace,
						 &connection->cache_namespace))
			break;
		if (other->overtaken >= server->queue_overtakes ||
		    other->waiting_snapshot_slot != NO_WAITING_SNAPSHOT ||
		    other->tokens_to_read / QUEUE_OVERTAKE_TIMES <
			    connection->tokens_to_read)
			break;
		other->overtaken++;
		place = ahead - 1u;
	}
	memmove(server->waiting + place + 1u, server->waiting + place,
		(server->waiting_count++ - place) * sizeof(server->waiting[0]));
	server->waiting[place] = index;
}

uint32_t server_next_waiting(const struct http_server *server,
			     uint32_t passed_index, uint32_t *user_out)
{
	const struct passed_requests passed = {
		.count = passed_index != NO_CONNECTION ? 1u : 0u,
		.indices = { passed_index }
	};
	return server == NULL || user_out == NULL ?
		       SERVER_MOST_WAITING :
		       waiting_head(server, user_out, &passed);
}

#if CHECKING_HOOKS_ENABLED
struct server_pool_calls server_pool_calls = { engine_session_room,
					       engine_session_covered };
#endif

/* Round-robin between per-user FIFO heads; only final TAKEN frees an active slot. */
/* The elastic pool (front_end_seam.h's engine_session_room) before a head takes session_slot: the room its prompt and
 * limit need (room_tokens). RECLAIM takes back the least recently used idle slots' reserves until they fit: where the
 * session store keeps snapshots, a session worth a save (server_session_saving_before_drop) is saved first, the head
 * waiting for it, and its next turn loads it (the same bits); otherwise it is dropped and its next turn prefills again.
 * RECLAIM left or WAIT: the head waits in turn for a save's or a busy slot's end (next_started); NEVER goes on to
 * engine_submit's refusal (503). The live statistics count each slot taken back (pool_sessions_reclaimed) and each the
 * store keeps (spilled). */
static enum engine_room room_made(struct http_server *server,
				  uint32_t session_slot, uint32_t room_tokens)
{
	enum engine_room room = POOL_CALL(room, engine_session_room)(
		server->engine, session_slot, room_tokens);
	const uint32_t count = server->description.session_slot_count;
	memset(server->pool_tried, 0, count * sizeof(*server->pool_tried));
	while (room == ENGINE_ROOM_RECLAIM) {
		uint32_t oldest = count;
		for (uint32_t other = 0; other < count; other++) {
			const struct active_command *const active =
				&server->active[other];
			const bool idle = other != session_slot &&
					  !server->pool_tried[other] &&
					  active->token_ids == NULL &&
					  active->operation == 0;
			oldest = idle && (oldest == count ||
					  server->slot_histories[other]
							  .last_used <
						  server->slot_histories[oldest]
							  .last_used) ?
					 other :
					 oldest;
		}
		if (oldest == count ||
		    server_session_saving_before_drop(server, oldest))
			break;
		server->pool_tried[oldest] = true;
		if (engine_session_drop(server->engine, oldest) != OK)
			continue;
		const bool spilled = server_session_spilled(server, oldest);
		server->live.pool_sessions_reclaimed++;
		server->live.pool_sessions_spilled += spilled ? 1u : 0u;
		LOG_INFORMATION("server: slot %" PRIu32
				"'s idle session taken back for slot %" PRIu32
				"'s %" PRIu32 " tokens (%s)",
				oldest, session_slot, room_tokens,
				spilled ? "spilled: its next turn loads it" :
					  "its next turn prefills again");
		server->slot_histories[oldest] = (struct slot_history){ 0 };
		room = POOL_CALL(room, engine_session_room)(
			server->engine, session_slot, room_tokens);
	}
	return room;
}

/* Under a growing reserve, room for a running command that waits for idle slots', before another is admitted. */
static void running_room_made(struct http_server *server)
{
	uint32_t session_slot = 0, token_count = 0;
	if (!server->engine_failed && !server->is_stopping &&
	    engine_pool_wanted(server->engine, &session_slot, &token_count))
		(void)room_made(server, session_slot, token_count);
}

static void next_started(struct http_server *server, double now)
{
	struct passed_requests passed = { 0 };
	while (!server->is_stopping && server->waiting_count != 0) {
		uint32_t user = 0;
		const uint32_t place = waiting_head(server, &user, &passed);
		if (place == server->waiting_count) {
			break; /* each user's FIFO head is waiting on its tagged snapshot prerequisite */
		}
		const uint32_t index = server->waiting[place];
		struct connection *const connection =
			&server->connections[index];
		const bool continues_snapshot = connection->waiting_snapshot_slot >= WAITING_SNAPSHOT_READY &&
						connection->waiting_snapshot_slot < NO_WAITING_SNAPSHOT;
		uint32_t kept = 0;
		const uint32_t session_slot = server_chosen_session_slot(
			server, connection, now, &kept);
		if ((server->exact_prefix_reuse != SERVER_PREFIX_LEGACY ||
		     server->description.prefill_prefix_stable != 0) &&
		    connection->request.max_tokens == 0)
			kept = 0; /* prefill-only commands have no final THIN/logit row */
		if (!server->engine_failed &&
		    session_slot == server->description.session_slot_count) {
			break;
		}
		/* room first: a snapshot load or a fork grows the slot as the command does. While the pool holds a
		 * head, a request that needs new granules waits behind it (FIFO among them, no reclaim for it); one its
		 * slot's reserve covers (a resident session's next turn) goes on, its user's or another's, as do the
		 * requests after it. Decode of the admitted sessions never waits here: their reserves hold their
		 * limits. */
		uint32_t snapshot = 0;
		const uint32_t command_tokens =
			room_tokens_of(server, connection);
		const uint32_t room_tokens = server_session_load_room(
			server, connection, kept, command_tokens, &snapshot);
		const bool is_behind =
			!server->engine_failed &&
			server->pool_held != NO_CONNECTION &&
			server->pool_held != index &&
			!POOL_CALL(covered, engine_session_covered)(
				server->engine, session_slot, room_tokens);
		const enum engine_room room =
			server->engine_failed ?
				ENGINE_ROOM_FITS :
			is_behind ?
				ENGINE_ROOM_WAIT :
				room_made(server, session_slot, room_tokens);
		if (room == ENGINE_ROOM_NEVER && room_tokens > command_tokens) {
			/* saved from a larger pool: the head again, without it */
			server_session_set_aside(server, snapshot);
			continue;
		}
		if (room == ENGINE_ROOM_RECLAIM || room == ENGINE_ROOM_WAIT) {
			if (!is_behind) {
				server->pool_held_since =
					server->pool_held == index ?
						server->pool_held_since :
						now;
				server->pool_held = index;
			}
			passed.indices[passed.count++] = index;
			continue;
		}
		/* admitted after waiting for room: the live statistics count the wait, and those behind it try again */
		if (server->pool_held == index) {
			server->live.pool_held_requests++;
			server->live.pool_held_seconds +=
				now - server->pool_held_since;
			server->pool_held = NO_CONNECTION;
			passed.count = 0;
		}
		/* a beginning of its prompt on its way: passed before its slot saves or loads anything, so the store is
		 * free for the beginning's save (share2p, 21 Dec 2026: four prompts whose slots saved first, each turn
		 * granted, each ran a beginning of its own); a granted slot stays a preference, so the user's later
		 * requests do not wait behind it. So is one whose slot holds a session to save while another's save
		 * runs: it tries again at that one's end */
		if (!server->engine_failed && room != ENGINE_ROOM_NEVER &&
		    session_slot < server->description.session_slot_count &&
		    (server_prefix_waits(server, connection, kept) ||
		     server_session_save_waits(server, session_slot, connection,
					       kept))) {
			connection->waiting_snapshot_slot = NO_WAITING_SNAPSHOT;
			passed.indices[passed.count++] = index;
			continue;
		}
		if (!server->engine_failed && room != ENGINE_ROOM_NEVER &&
		    session_slot < server->description.session_slot_count &&
		    server_session_before_namespace(server, session_slot,
						    connection, kept)) {
			if (server->active[session_slot].operation ==
			    SESSION_LOAD) {
				memcpy(server->live.sessions[session_slot].user, connection->live.user,
				       sizeof(server->live.sessions[session_slot].user));
			}
			if (!continues_snapshot) {
				server->last_waiting_user = user;
			}
			connection->waiting_snapshot_slot = session_slot;
			connection->waiting_snapshot_tag = server->active[session_slot].request_tag;
			continue; /* this head remains queued; another user's request may use a different free slot */
		}
		const bool beginning =
			!server->engine_failed && room != ENGINE_ROOM_NEVER &&
			server_prefix_started(server, session_slot, connection,
					      kept);
		if (beginning ||
		    (!server->engine_failed && room != ENGINE_ROOM_NEVER &&
		     kept == 0 && connection->request.max_tokens != 0 &&
		     server_fork_before(server, session_slot, connection))) {
			if (!continues_snapshot) {
				server->last_waiting_user = user;
			}
			connection->waiting_snapshot_slot = session_slot;
			connection->waiting_snapshot_tag =
				server->active[session_slot].request_tag;
			continue;
		}
		const struct chat_request *const request = &connection->request;
		char identifier[IDENTIFIER_CAPACITY] = { 0 };
		if (!continues_snapshot) {
			server->last_waiting_user = user;
		}
		connection->waiting_snapshot_slot = NO_WAITING_SNAPSHOT;
		memmove(server->waiting + place, server->waiting + place + 1u,
			(--server->waiting_count - place) * sizeof(server->waiting[0]));
		const uint32_t request_tag = server_next_tag(server);
		const uint32_t remaining =
			server->description.context_token_limit -
			connection->token_count;
		const uint32_t limit =
			server->description.session_slot_count > 1 &&
					request->max_tokens > remaining ?
				remaining :
				request->max_tokens;
		const struct generation_command_record command = {
			.new_token_ids = connection->token_ids + kept,
			.sampler_seed = request->seed,
			.session_slot = session_slot,
			.kept_token_count = kept,
			.new_token_count = connection->token_count - kept,
			.generated_token_limit = limit,
			.sampler_temperature = request->temperature,
			.sampler_top_p = request->top_p,
			.sampler_top_k = request->top_k,
			.reasoning_budget = request->thinking_budget,
			.reasoning_tokenizer = request->thinking_budget != 0 ?
						       server->tokenizer :
						       NULL,
			.reasoning_end_token =
				request->thinking_budget != 0 ?
					server->reasoning_end_token :
					0,
			.request_tag = request_tag,
			.images = connection->images,
			.constraint = connection->constraint != NULL ?
					      &connection->constraint->answer :
					      NULL
		};
		const result_status status =
			server->engine_failed ?
				STATUS_DEVICE_ERROR :
				engine_submit(server->engine, &command);
		/* the engine's word, not the command's: it may have failed since it was last asked */
		server->engine_failed =
			server->engine_failed ||
			(status != OK && engine_failure(server->engine) != OK);
		/* the elastic pool's refusal of a head that does not fit even alone (503, with what to change) */
		const bool pool_full = status == STATUS_BUSY_VALUE &&
				       room == ENGINE_ROOM_NEVER;
		const struct chat_refusal refusal = {
			pool_full ? HTTP_UNAVAILABLE : HTTP_SERVER_ERROR,
			server->engine_failed ? CHAT_ENGINE_FAILED :
			!pool_full	      ? NULL :
			POOL_CALL(room, engine_session_room)(
				server->engine, session_slot,
				connection->token_count) == ENGINE_ROOM_NEVER ?
				     CHAT_POOL_PROMPT_FULL :
				     CHAT_POOL_FULL,
			NULL, 0, 0
		};
		if (status != OK) {
			LOG_ERROR("server: the engine refused a command: %s",
				  status_text(status));
			free(connection->token_ids);
			connection->token_ids = NULL;
			if (!refusal_sent(server, connection, &refusal, NULL, now)) {
				connection_close(server, index);
			}
			continue;
		}
		if (kept == 0)
			prefix_loss_counted(server, connection);
		server->active[session_slot] = (struct active_command){
			.connection = index,
			.token_ids = connection->token_ids,
			.request_tag = request_tag,
			.prompt_token_count = connection->token_count,
			.images = connection->images,
			.constraint = connection->constraint,
			.cache_namespace = connection->cache_namespace
		};
		connection->images = NULL;
		connection->constraint = NULL;
		memcpy(server->active[session_slot].image_identity,
		       connection->image_identity,
		       sizeof(connection->image_identity));
		server_stats_started(server, connection, session_slot, kept,
				     now);
		memcpy(server->histories +
			       (size_t)session_slot *
				       server->description.context_token_limit,
		       connection->token_ids,
		       (size_t)connection->token_count * sizeof(uint32_t));
		server->slot_histories[session_slot] = (struct slot_history){
			.last_used = ++server->commands_started,
			.prompt_token_count = connection->token_count,
			.cold_prompt_count =
				(server->exact_prefix_reuse !=
					 SERVER_PREFIX_LEGACY ||
				 server->description.prefill_prefix_stable !=
					 0 ||
				 (server->session_fork != 0 &&
				  (kept == 0 || connection->fork_prepared))) &&
						limit != 0 ?
					connection->token_count :
					0u,
			.reach_count =
				kept != 0 ? server->slot_histories[session_slot]
						    .reach_count :
					    0,
			.saved_count =
				kept < server->slot_histories[session_slot]
							.saved_count ?
					kept :
					server->slot_histories[session_slot]
						.saved_count,
			.cache_namespace = connection->cache_namespace
		};
		memcpy(server->slot_histories[session_slot].image_identity,
		       connection->image_identity,
		       sizeof(connection->image_identity));
		connection->token_ids = NULL;
		(void)snprintf(identifier, sizeof(identifier),
			       "%s-%" PRId64 "-%" PRIu32,
			       request->is_messages  ? "msg" :
			       request->is_responses ? "resp" :
						       "chatcmpl",
			       server->started_seconds, request_tag);
		connection->answer.pending_responses_fields =
			request->is_responses ? &connection->responses_fields :
						NULL;
		/* a message answers with the name it was asked by; the others with the model's own */
		char answer_name[MODEL_NAME_CAPACITY];
		model_name_write(answer_name, server->description.model_name,
				 server->model_aliases,
				 request->is_messages ?
					 request->model_name_number :
					 MODEL_NAME_OWN);
		chat_answer_begin(&connection->answer, request, answer_name,
				  identifier, (int64_t)time(NULL),
				  connection->token_count);
		connection->answer.tool_names = &connection->responses_input;
		/* server_stats_started's, above, with metrics or without: the engine's own count */
		connection->answer.cached_token_count =
			connection->live.reused_tokens;
		if (request->is_messages) {
			connection->answer.messages.scratch = server->prompt;
			connection->answer.messages.scratch_capacity =
				(size_t)server->description.context_token_limit *
				TOKENIZER_MAXIMUM_TOKEN_BYTES;
		}
		connection->answer.defers_stop_finish = server->description.speculative_depth != 0;
		connection->phase = PHASE_GENERATING;
		connection->keep_alive_deadline =
			now + SERVER_KEEP_ALIVE_SECONDS;
		if (!output_sent(server, connection, now)) {
			connection_close(server, index);
		}
	}
}

/* One bounded text cache per session slot of capacity, owned only by the poller. Encoding precedes scheduling,
 * so these entries follow matching requests rather than GPU slot ownership. A cache hit never grants KV reuse:
 * chosen_session_slot still compares the resulting token ids and applies every reach/checkpoint restriction. */
static struct tokenizer_cache *
request_cache(struct http_server *server, size_t prompt_bytes,
	      const struct cache_namespace *identity)
{
    uint32_t chosen = server->description.session_slot_count, best = CACHE_LEAST_SHARED_BYTES - 1u;
    for (uint32_t index = 0; index < server->description.session_slot_count; index++) {
	    if (!server_cache_namespace_equal(
			&server->request_cache_namespaces[index], identity)) {
		    continue;
	    }
	    const uint32_t common =
		    tokenizer_cache_common_prefix(server->request_caches[index],
						  server->prompt, prompt_bytes);
	    if (common > best &&
		common >= prompt_bytes / CACHE_SHARED_FRACTION) {
		    best = common;
		    chosen = index;
	    }
    }
    if (chosen == server->description.session_slot_count) {
        chosen = server->next_request_cache;
        server->next_request_cache = chosen + 1u < server->description.session_slot_count ? chosen + 1u : 0;
    }
    if (chosen < server->description.session_slot_count &&
	!server_cache_namespace_equal(&server->request_cache_namespaces[chosen],
				      identity)) {
	    tokenizer_cache_close(server->request_caches[chosen]);
	    server->request_caches[chosen] = NULL;
	    const result_status opened = tokenizer_cache_open(
		    server->tokenizer, CHAT_MOST_OUTPUT_BYTES,
		    server->description.context_token_limit,
		    &server->request_caches[chosen]);
	    if (opened != OK) {
		    return NULL; /* ordinary full encoding remains available when the optional cache cannot allocate */
	    }
	    server->request_cache_namespaces[chosen] = *identity;
    }
    return chosen < server->description.session_slot_count ?
		   server->request_caches[chosen] :
		   NULL;
}

/* Why a prompt so rendered and encoded cannot be served, whatever the queue holds; status 0 when it can. */
static struct chat_refusal prompt_refusal(result_status rendered,
					  result_status encoded,
					  uint32_t token_count,
					  uint32_t context)
{
	struct chat_refusal refusal = { 0 };
	if (rendered == STATUS_INVALID_ARGUMENT) {
		refusal.status = HTTP_BAD_REQUEST;
		refusal.message =
			"the messages are no conversation the model's chat template takes";
	} else if (rendered == STATUS_UNSUPPORTED ||
		   encoded == STATUS_UNSUPPORTED ||
		   encoded == STATUS_INVALID_ARGUMENT ||
		   (encoded == OK && token_count >= context)) {
		refusal = (struct chat_refusal){
			HTTP_BAD_REQUEST,
			"context length exceeded: the prompt "
			"leaves no token of the context free",
			"context_length_exceeded", 0, 0
		};
	} else if (encoded != OK || token_count == 0) {
		refusal.status = HTTP_SERVER_ERROR;
	}
	return refusal;
}

static bool finish_chat(struct http_server *server,
			struct connection *connection, uint32_t index,
			double now, struct chat_refusal refusal,
			result_status rendered, result_status encoded,
			uint32_t token_count)
{
	const char *const original_body =
		connection->input.bytes + connection->head.head_byte_count;
	const struct chat_request *request = &connection->request;
	const char *body = (request->is_responses || request->is_messages) ?
				   connection->responses_input.bytes :
				   original_body;
	const uint32_t context = server->description.context_token_limit;
	if (!refusal.status && server->engine_failed)
		refusal = (struct chat_refusal){ HTTP_SERVER_ERROR,
						 CHAT_ENGINE_FAILED, NULL, 0,
						 0 };
	if (!refusal.status && connection->images) {
		connection->images->is_whole = server->image_whole;
		encoded = chat_images_expand(connection->images,
					     server->image_token_id,
					     server->encoded, context,
					     &token_count);
		if (encoded == OK)
			encoded = chat_images_identity(
				connection->images,
				server->description.image_math_identity,
				connection->image_identity);
	}
	if (refusal.status == 0) {
		if (encoded == OK && request->thinking_adaptive_share != 0 &&
		    token_count < context) {
			const uint32_t room = context - token_count;
			const uint32_t usable = request->max_tokens < room ?
							request->max_tokens :
							room;
			if (usable > 1u) {
				const uint32_t budget =
					(uint32_t)((uint64_t)(usable - 1u) *
						   request->thinking_adaptive_share /
						   MESSAGES_ADAPTIVE_DIVISOR);
				connection->request.thinking_budget =
					budget != 0 ? budget : 1u;
			} else {
				refusal.status = HTTP_BAD_REQUEST;
				refusal.message =
					"adaptive thinking requires room for the closing token and an answer";
			}
		}
		if (request->thinking_budget != 0 &&
		    (server->reasoning_end_token >=
			     server->description.vocabulary_size ||
		     token_count >= context ||
		     request->thinking_budget >= context - token_count)) {
			refusal.status = HTTP_BAD_REQUEST;
			refusal.message =
				"thinking budget requires a native closing token and room for an answer";
		}
		const struct chat_refusal unserved =
			prompt_refusal(rendered, encoded, token_count, context);
		if (refusal.status == 0 ||
		    unserved.status == HTTP_BAD_REQUEST) {
			refusal = unserved;
		}
		if (refusal.status ==
		    0) { /* the queue may have filled while the body came */
			refusal.status =
				waiting_is_full(server, connection->live.user,
						connection->images) ?
					HTTP_UNAVAILABLE :
					0;
		}
	}
	if (server->metrics.enabled && refusal.status == HTTP_UNAVAILABLE)
		server->metrics.admission_rejections++;
	if (refusal.status == 0 &&
	    (request->answers_json || request->holds_calls))
		connection->constraint = server_constraint_create(
			server, request, body, &refusal);
	connection->token_ids =
		refusal.status == 0 && token_count != 0 &&
				!FAULT_POINT(server_memory) ?
			malloc((size_t)token_count * sizeof(uint32_t)) :
			NULL;
	refusal.status = refusal.status == 0 && connection->token_ids == NULL ?
				 HTTP_SERVER_ERROR :
				 refusal.status;
	if (refusal.status != 0) {
		return refusal_sent(server, connection, &refusal, original_body,
				    now);
	}
	memcpy(connection->token_ids, server->encoded,
	       (size_t)token_count * sizeof(uint32_t));
	connection->token_count = token_count;
	/* Generation settings own their strings; Responses echoes have separate connection-owned storage. */
	/* The body goes; the answer resolves its calls' names against the declared ones. */
	struct byte_buffer names = { 0 };
	if (!request->is_calls_reference &&
	    request->tools_end > request->tools_begin) {
		chat_tool_names_kept(body + request->tools_begin,
				     request->tools_end - request->tools_begin,
				     &names);
	}
	explicit_bzero(connection->input.bytes, connection->input.count);
	converted_erased(connection);
	connection->responses_input = names;
	byte_buffer_free(&connection->input);
	byte_buffer_free(&connection->answer.output);
	connection->phase = PHASE_WAITING;
	connection->waiting_snapshot_slot = NO_WAITING_SNAPSHOT;
	connection->fork_attempted = false;
	connection->fork_prepared = false;
	server_stats_queued(server, connection, now);
	server_waiting_joined(server, index);
	next_started(
		server,
		now); /* closes the connection itself if it cannot answer */
	return true;
}

static struct chat_refusal image_error(struct image_refusal reason)
{
	return (struct chat_refusal){ reason.internal ? HTTP_SERVER_ERROR :
							HTTP_BAD_REQUEST,
				      reason.message, reason.code, 0, 0 };
}

/* A finished job's images and tokens to its connection, which finish_chat answers or queues (with the job's refusal,
 * or else the one given) */
static void image_job_answer(struct http_server *server, struct image_job *job,
			     struct chat_refusal refusal)
{
	const uint32_t index = job->connection_index;
	if (index == NO_CONNECTION)
		return;
	struct connection *connection = &server->connections[index];
	connection->images = job->images;
	job->images = NULL;
	memcpy(server->encoded, job->tokens,
	       job->token_count * sizeof(*job->tokens));
	if (job->status)
		refusal = image_error(job->refusal);
	if (!finish_chat(server, connection, index, monotonic_seconds(),
			 refusal, OK, OK, job->token_count))
		connection_close(server, index);
}

/* Never wait for a remote host or decode on the poller. The waiting jobs take the freed workers, oldest first.
 * Shutdown (no nearest) drops the waiting jobs, cancels the running ones and joins them before freeing the tables. */
static void image_jobs_finish(struct http_server *server, double now,
			      double *nearest)
{
	for (uint32_t slot = 0; slot < IMAGE_JOBS && !nearest; slot++)
		if (server->image_jobs[slot])
			atomic_store_explicit(
				&server->image_jobs[slot]->is_cancelled, true,
				memory_order_relaxed);
	for (uint32_t slot = 0; slot < IMAGE_JOBS; slot++) {
		struct image_job *job = server->image_jobs[slot];
		if (!job || (!job->started && nearest))
			continue;
		const int joined =
			!job->started ? 0 :
			nearest	      ? pthread_tryjoin_np(job->thread, NULL) :
					pthread_join(job->thread, NULL);
		if (joined != 0) {
			if (nearest && *nearest > now + IMAGE_POLL_SECONDS)
				*nearest = now + IMAGE_POLL_SECONDS;
			continue;
		}
		server->image_jobs[slot] = NULL;
		if (nearest)
			image_job_answer(server, job,
					 (struct chat_refusal){ 0 });
		image_job_destroy(job);
	}
	for (uint32_t running = image_jobs_running(server);
	     nearest && running < IMAGE_WORKERS;) {
		uint32_t oldest = IMAGE_JOBS;
		for (uint32_t slot = 0; slot < IMAGE_JOBS; slot++) {
			const struct image_job *job = server->image_jobs[slot];
			if (job && !job->started &&
			    (oldest == IMAGE_JOBS ||
			     job->order < server->image_jobs[oldest]->order))
				oldest = slot;
		}
		if (oldest == IMAGE_JOBS)
			break;
		struct image_job *job = server->image_jobs[oldest];
		if (image_job_run(job)) {
			running++;
			if (*nearest > now + IMAGE_POLL_SECONDS)
				*nearest = now + IMAGE_POLL_SECONDS;
			continue;
		}
		server->image_jobs[oldest] = NULL;
		image_job_answer(server, job,
				 (struct chat_refusal){ HTTP_SERVER_ERROR, NULL,
							NULL, 0, 0 });
		image_job_destroy(job);
	}
}

/* A request's prompt as chat_encoded leaves it: its ids are server->encoded's first token_count, unless refusal, or
 * prompt_refusal of the rest, refuses it. The caller frees trusted.spans. */
struct encoded_prompt {
	struct chat_refusal refusal;
	result_status rendered, encoded;
	uint32_t token_count;
	struct model_prompt_spans trusted;
};

/* Reads, renders and encodes a chat request whose body is whole, for the chat routes and /render alike, so that the
 * ids /render answers are those the request is served with. is_render: images are refused, as only their preparation
 * knows the final ids, and the request caches are not used: a render's text would replace the session's. */
static void chat_encoded(struct http_server *server,
			 struct connection *connection, bool is_render,
			 struct encoded_prompt *prompt)
{
	const char *const original_body =
		connection->input.bytes + connection->head.head_byte_count;
	const char *body = original_body;
	const bool responses = connection->head.route == CHAT_ROUTE_RESPONSES;
	const bool messages = connection->head.route == CHAT_ROUTE_MESSAGES;
	const struct chat_request *const request = &connection->request;
	const uint32_t context = server->description.context_token_limit;
	struct json_scratch messages_scratch = {
		.bytes = server->prompt,
		.capacity = (size_t)context * TOKENIZER_MAXIMUM_TOKEN_BYTES
	};
	size_t prompt_bytes = 0;
	memset(prompt, 0, sizeof(*prompt));
	prompt->rendered = OK;
	prompt->encoded = OK;
	struct chat_refusal *const refusal = &prompt->refusal;
	struct model_prompt_spans *const trusted = &prompt->trusted;
	/* A request refused while it waited may leave its tool names. */
	converted_erased(connection);
	if (server->engine_failed) {
		*refusal = (struct chat_refusal){ HTTP_SERVER_ERROR,
						  CHAT_ENGINE_FAILED, NULL, 0,
						  0 };
	} else if ((messages ?
			    server_messages_read(
				    original_body,
				    connection->head.body_byte_count,
				    server->description.model_name,
				    server->model_aliases,
				    connection->head.messages_legacy_sampling,
				    &server->defaults, &connection->request,
				    &connection->responses_input,
				    &messages_scratch, refusal) :
		    responses ?
			    server_responses_read_fields(
				    original_body,
				    connection->head.body_byte_count,
				    server->description.model_name,
				    server->model_aliases, &server->defaults,
				    &connection->request,
				    &connection->responses_input,
				    &connection->responses_fields, refusal) :
			    chat_request_read(
				    body, connection->head.body_byte_count,
				    server->description.model_name,
				    server->model_aliases, &server->defaults,
				    &connection->request, refusal)) == 0) {
		body = (responses || messages) ?
			       connection->responses_input.bytes :
			       original_body;
		if (server_cache_namespace_read(server, connection, refusal) !=
		    0) {
			return;
		}
		if (request->image_count != 0 &&
		    (server->image_processor == NULL || is_render)) {
			*refusal = (struct chat_refusal){
				HTTP_BAD_REQUEST,
				server->image_processor == NULL ?
					IMAGES_UNSUPPORTED :
					IMAGES_UNRENDERED,
				CHAT_IMAGES_UNSUPPORTED, 0, 0
			};
			return;
		}
		const struct model_prompt_options options = {
			.reasoning_effort =
				request->reasoning_effort != 0 ?
					request->reasoning_effort :
					request->format->effort_highest,
			.is_thinking = request->reasoning_effort != 0,
			.drops_thinking = !request->is_messages,
			.stable_turns = request->is_messages,
			.response_format = request->answers_json &&
							   request->fit_count !=
								   0 ?
						   body + request->fit_begin :
						   NULL,
			.response_format_byte_count =
				request->answers_json ? request->fit_count : 0
		};
		prompt->rendered = request->format->render_spans(
			body + request->messages_begin,
			request->messages_end - request->messages_begin,
			request->tools_end > request->tools_begin ?
				body + request->tools_begin :
				NULL,
			request->tools_end - request->tools_begin, &options,
			server->prompt,
			(size_t)context * TOKENIZER_MAXIMUM_TOKEN_BYTES,
			&prompt_bytes, trusted);
		struct tokenizer_cache *const cache =
			prompt->rendered == OK && !is_render ?
				request_cache(server, prompt_bytes,
					      &connection->cache_namespace) :
				NULL;
		prompt->encoded =
			prompt->rendered != OK ?
				prompt->rendered :
			cache != NULL ?
				tokenizer_encode_cached_spans(
					cache, server->prompt, prompt_bytes,
					trusted->spans, trusted->count,
					server->encoded, context,
					&prompt->token_count) :
				tokenizer_encode_spans(
					server->tokenizer, server->prompt,
					prompt_bytes, trusted->spans,
					trusted->count, server->encoded,
					context, &prompt->token_count);
		if (prompt->encoded == OK &&
		    trusted->image_count != request->image_count) {
			refusal->status = HTTP_BAD_REQUEST;
			refusal->message =
				"the prompt cannot preserve all image sources";
		}
	}
}

/* A chat request whose body is whole: refused, or encoded into the queue, and the queue's first submitted if no
 * command runs. False when the connection is to be closed. */
static bool chat_answered(struct http_server *server,
			  struct connection *connection, uint32_t index,
			  double now)
{
	const struct chat_request *const request = &connection->request;
	struct encoded_prompt prompt;
	chat_encoded(server, connection, false, &prompt);
	const struct model_prompt_spans *const trusted = &prompt.trusted;
	struct chat_refusal refusal = prompt.refusal;
	if (refusal.status == 0 && prompt.encoded == OK &&
	    trusted->image_count != 0) {
		const char *const body =
			request->is_responses || request->is_messages ?
				connection->responses_input.bytes :
				connection->input.bytes +
					connection->head.head_byte_count;
		struct chat_image_source sources[IMAGE_MAX_IMAGES] = { { 0 } };
		for (uint32_t image = 0; image < trusted->image_count &&
					 image < IMAGE_MAX_IMAGES;
		     image++)
			sources[image] = (struct chat_image_source){
				.url_begin = trusted->images[image].url_begin,
				.url_end = trusted->images[image].url_end,
				.raw_base64 = trusted->images[image].raw_base64,
				.low_detail = trusted->images[image].low_detail
			};
		const char *messages_json = body + request->messages_begin;
		const size_t size =
			request->messages_end - request->messages_begin;
		/* Downloading and decoding take a worker, never the poller: a job waits for one in order, and
		 * past IMAGE_JOBS the request is refused (503, Retry-After) */
		if (request->remote_images && server->image_download_off)
			refusal = (struct chat_refusal){ HTTP_BAD_REQUEST,
							 IMAGE_DOWNLOADS_OFF,
							 CHAT_IMAGE_URL_REMOTE,
							 0, 0 };
		else
			refusal.status = image_job_start(
				server, index, messages_json, size,
				trusted->image_count, sources,
				prompt.token_count);
		if (!refusal.status) {
			free(prompt.trusted.spans);
			return true;
		}
	}
	free(prompt.trusted.spans);
	return finish_chat(server, connection, index, now, refusal,
			   prompt.rendered, prompt.encoded, prompt.token_count);
}

/* A /render request whose body is whole: refused, or answered with its prompt's ids. It goes no further: no queue, no
 * slot, no command. False when the connection is to be closed. */
static bool render_answered(struct http_server *server,
			    struct connection *connection, double now)
{
	struct encoded_prompt prompt;
	chat_encoded(server, connection, true, &prompt);
	free(prompt.trusted.spans);
	struct chat_refusal refusal =
		prompt.refusal.status != 0 ?
			prompt.refusal :
			prompt_refusal(prompt.rendered, prompt.encoded,
				       prompt.token_count,
				       server->description.context_token_limit);
	if (refusal.status == 0)
		(void)server_constraint_refused(server, &connection->request,
						&refusal);
	if (refusal.status != 0) {
		return refusal_sent(server, connection, &refusal,
				    connection->input.bytes +
					    connection->head.head_byte_count,
				    now);
	}
	chat_render_write(&connection->answer.output, server->encoded,
			  prompt.token_count);
	return response_sent(server, connection, now);
}

/* What the head decides alone: a refusal, a missing key, a GET, a full queue (not for /render, which never waits in
 * it); a chat request or a /render goes on to read its body. The credential is erased once compared, before the
 * buffer can grow. False when the connection is to be closed. */
static bool head_answered(struct http_server *server,
			  struct connection *connection, double now)
{
	const struct server_head *const head = &connection->head;
	struct byte_buffer *const output = &connection->answer.output;
	struct chat_refusal refusal = { head->refusal, NULL, NULL, 0, 0 };
	if (server->metrics.enabled)
		server_metrics_http_head(connection,
					 server->anthropic_messages);
	if (server->keys.count == 0) {
		memcpy(connection->live.user, "-", sizeof("-"));
	} else if (refusal.status == 0 && head->route != CHAT_ROUTE_HEALTH) {
		const uint32_t matched = server_keys_match(
			&server->keys,
			connection->input.bytes + head->key_begin,
			head->key_end - head->key_begin);
		if (matched < server->keys.count) {
			memcpy(connection->live.user,
			       server->keys.entries[matched].user,
			       sizeof(connection->live.user));
			connection->authenticated_user = true;
		} else {
			refusal.status = HTTP_UNAUTHORIZED;
		}
	}
	if (refusal.status == 0 &&
	    (head->route == CHAT_ROUTE_STATS ||
	     head->route == CHAT_ROUTE_METRICS) &&
	    server->stats_user_count != 0) {
		bool allowed = false;
		for (uint32_t index = 0; index < server->stats_user_count;
		     index++) {
			allowed = allowed ||
				  strcmp(connection->live.user,
					 server->stats_users[index]) == 0;
		}
		refusal.status = allowed ? 0 : HTTP_FORBIDDEN;
	}
    explicit_bzero(connection->input.bytes + head->key_begin, head->key_end - head->key_begin);
    const bool is_chat = head->route == CHAT_ROUTE_COMPLETIONS ||
			 head->route == CHAT_ROUTE_RESPONSES ||
			 head->route == CHAT_ROUTE_MESSAGES;
    const bool has_body = is_chat || head->route == CHAT_ROUTE_RENDER;
    if (refusal.status == 0 && server->engine_failed &&
	(has_body || head->route == CHAT_ROUTE_HEALTH)) {
	    refusal = (struct chat_refusal){ has_body ? HTTP_SERVER_ERROR :
							HTTP_UNAVAILABLE,
					     CHAT_ENGINE_FAILED, NULL, 0, 0 };
    } else if (refusal.status == 0 && is_chat &&
	       waiting_is_full(server, connection->live.user, NULL)) {
	    server->metrics.admission_rejections +=
		    server->metrics.enabled ? 1u : 0u;
	    refusal.status =
		    HTTP_UNAVAILABLE; /* chat_answered asks again, once the body is read */
    }
    if (refusal.status != 0) {
        return refusal_sent(server, connection, &refusal, NULL, now);
    }
    if (has_body) {
	    const bool is_early = !server_body_whole(
		    head, connection->input.count - head->head_byte_count);
	    byte_buffer_write(output, CONTINUE_RESPONSE,
			      head->expects_continue && is_early ?
				      strlen(CONTINUE_RESPONSE) :
				      0);
	    return output_sent(server, connection, now) &&
		   !connection->is_writing; /* the 100 goes at once, or never */
    }
    if (head->route == CHAT_ROUTE_STATS || head->route == CHAT_ROUTE_METRICS) {
	    struct byte_buffer json = { 0 };
	    const bool metrics = head->route == CHAT_ROUTE_METRICS;
	    if (metrics)
		    json = (struct byte_buffer){ .bytes = server->metrics.text,
						 .capacity =
							 METRICS_TEXT_BYTES };
	    const result_status counted =
		    metrics ? server_metrics_text(server, &json) :
			      server_stats_json(server, now, &json);
	    if (counted == OK) {
		    char header[CHAT_PREFIX_CAPACITY];
		    const int length = snprintf(
			    header, sizeof(header),
			    "HTTP/1.1 200 OK\r\nContent-Type: %s\r\nContent-Length: %zu\r\n"
			    "Connection: close\r\n\r\n",
			    metrics ?
				    "text/plain; version=0.0.4; charset=utf-8" :
				    "application/json",
			    json.count);
		    if (length > 0 && (size_t)length < sizeof(header)) {
			    byte_buffer_write(output, header, (size_t)length);
			    byte_buffer_write(output, json.bytes, json.count);
		    } else {
			    output->is_short = true;
		    }
	    }
	    if (!metrics)
		    byte_buffer_free(&json);
	    if (counted != OK) {
		    const struct chat_refusal failed = { HTTP_SERVER_ERROR,
							 NULL, NULL, 0, 0 };
		    return refusal_sent(server, connection, &failed, NULL, now);
	    }
	    return response_sent(server, connection, now);
    }
    if (head->route == CHAT_ROUTE_LOAD) {
	    chat_load_write(output, server_requests_in_flight(server));
	    return response_sent(server, connection, now);
    }
    chat_listing_write(output, head->route, server->description.model_name,
		       server->model_aliases, server->started_seconds,
		       server->description.context_token_limit);
    return response_sent(server, connection, now);
}

/* Reads what the socket holds of a request, and answers it once its head or its body is whole. False when the
 * connection is to be closed. */
static bool request_bytes_read(struct http_server *server,
			       struct connection *connection, uint32_t index,
			       double now)
{
	struct byte_buffer *const input = &connection->input;
	struct server_head *const head = &connection->head;
	const bool chunked = connection->is_head_read && head->is_chunked;
	/* a chunked body reads as much as the buffer holds, decoded in place as it comes */
	const size_t wanted =
		!connection->is_head_read ? SERVER_MOST_HEAD_BYTES :
		chunked			  ? BYTE_BUFFER_MOST_BYTES :
					    head->head_byte_count +
					    (size_t)head->body_byte_count;
	const size_t piece = input->count >= wanted ? 0 :
			     wanted - input->count < READ_PIECE_BYTES ?
						      wanted - input->count :
						      READ_PIECE_BYTES;
	/* a body of the most bytes behind a head of the most fills the buffer: its framing's end is read here */
	char spare[CHUNK_SPARE_BYTES];
	char *const room = piece != 0 ? byte_buffer_room(input, piece) :
			   chunked    ? spare :
					NULL;
	const ssize_t received =
		room != NULL ? recv(connection->descriptor, room,
				    room == spare ? sizeof(spare) : piece, 0) :
			       0;
	if (room == NULL || received == 0) {
		return false; /* memory refused, or the client went away */
	}
    if (received < 0) {
        return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR;
    }
    input->count += room == spare ? 0 : (size_t)received;
    bool is_open = true;
    uint32_t framing = 0;
    if (!connection->is_head_read &&
	(memchr(room, '\n', (size_t)received) != NULL ||
	 input->count >= SERVER_MOST_HEAD_BYTES)) {
	    connection->is_head_read = server_head_read_options(
		    input->bytes, input->count, server->metrics.enabled,
		    server->anthropic_messages, server->chat_render, head);
	    connection->read_deadline = connection->is_head_read ?
						now + SERVER_READ_SECONDS :
						connection->read_deadline;
	    is_open = !connection->is_head_read ||
		      head_answered(server, connection, now);
	    /* the body bytes that came with the head */
	    if (is_open && connection->is_head_read && head->is_chunked &&
		connection->phase == PHASE_READING) {
		    char *const body = input->bytes + head->head_byte_count;
		    framing = server_chunked_read(
			    head, body, body,
			    input->count - head->head_byte_count,
			    CHAT_MOST_BODY_BYTES);
		    input->count = head->head_byte_count +
				   (size_t)head->body_byte_count;
	    }
    } else if (chunked && connection->phase == PHASE_READING) {
	    framing = server_chunked_read(
		    head, input->bytes + head->head_byte_count, room,
		    (size_t)received, CHAT_MOST_BODY_BYTES);
	    input->count =
		    head->head_byte_count + (size_t)head->body_byte_count;
    }
    if (is_open && framing != 0) {
	    const struct chat_refusal refused = { framing, NULL, NULL, 0, 0 };
	    return refusal_sent(server, connection, &refused, NULL, now);
    }
    if (is_open && connection->phase == PHASE_READING && connection->is_head_read &&
	server_body_whole(head, input->count - head->head_byte_count)) {
	    const double began = monotonic_seconds();
	    const bool is_render = head->route == CHAT_ROUTE_RENDER;
	    is_open = is_render ?
			      render_answered(server, connection, now) :
			      chat_answered(server, connection, index, now);
	    const double elapsed = monotonic_seconds() - began;
	    if (is_render) {
		    server->live.render_requests++;
		    server->live.render_seconds += elapsed;
	    } else {
		    server->live.request_prepare_seconds += elapsed;
	    }
	    if (elapsed > server->live.request_prepare_longest_seconds)
		    server->live.request_prepare_longest_seconds = elapsed;
    }
    return is_open;
}

/* What a poll found on a connection. */
static void connection_polled(struct http_server *server, uint32_t index,
			      const struct pollfd *poll_entry, double now)
{
    struct connection *const connection = &server->connections[index];
    char discarded[DRAIN_BYTES];
    bool is_open = true;
    if (connection->descriptor != poll_entry->fd || poll_entry->revents == 0) {
        return;                                      /* closed since it was polled */
    }
    if ((poll_entry->revents & POLLOUT) != 0) {
        is_open = output_sent(server, connection, now);
    }
    if (is_open && connection->phase == PHASE_READING && (poll_entry->revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
        is_open = request_bytes_read(server, connection, index, now);
    } else if (is_open && connection->phase != PHASE_READING &&
               (poll_entry->revents & (POLLIN | POLLRDHUP | POLLHUP | POLLERR)) != 0) {
        const ssize_t received = recv(connection->descriptor, discarded, sizeof(discarded), 0);
        is_open = (poll_entry->revents & (POLLRDHUP | POLLHUP | POLLERR)) == 0 &&
                  (received > 0 || (received < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)));
    }
    if (!is_open) {
        connection_close(server, index);
    }
}

/* What a slot holds once its command has ended, for the next to keep. */
MUST_CHECK static result_status
history_taken(struct http_server *server, uint32_t session_slot,
	      const struct generation_event *event, double now)
{
	const struct active_command *const active =
		&server->active[session_slot];
	struct slot_history *const history =
		&server->slot_histories[session_slot];
	const uint32_t holds =
		event->session_token_count >
				active->prompt_token_count +
					active->generated_token_count ?
			0u :
			event->session_token_count;
	history->token_count = holds;
	history->processed_count =
		holds != 0 && active->generated_token_count != 0 ? holds - 1u :
								   holds;
	struct session_state state;
	const result_status described =
		engine_session_state(server->engine, session_slot, &state);
	if (described != OK)
		return described;
	history->reach_count = state.reach_count;
	history->decoder_from = state.decoder_from;
	history->checkpoint_count = state.checkpoint_count;
	history->thin_count = state.thin_count;
	history->last_active_seconds = now;
	history->saved_count = history->saved_count < history->processed_count ?
				       history->saved_count :
				       history->processed_count;
	return OK;
}

void server_command_ended(struct http_server *server, uint32_t session_slot,
			  bool is_prepared, double now)
{
	struct active_command *const active = &server->active[session_slot];
	for (uint32_t place = 0; place < server->waiting_count; place++) {
		struct connection *const waiting =
			&server->connections[server->waiting[place]];
		if (waiting->waiting_snapshot_slot == session_slot &&
		    waiting->waiting_snapshot_tag == active->request_tag)
			waiting->waiting_snapshot_slot =
				is_prepared ?
					WAITING_SNAPSHOT_READY + session_slot :
					NO_WAITING_SNAPSHOT;
	}
	free(active->token_ids);
	*active = (struct active_command){ .connection = NO_CONNECTION };
	server->idle_since = now;
	next_started(server, now);
}

/* Route every event to its live command tag, independently of connection reuse. */
MUST_CHECK static result_status events_taken(struct http_server *server,
					     double now)
{
	struct generation_event event = { 0 };
	bool is_available = true;
	while (is_available) {
		const result_status status = engine_next_event(
			server->engine, &event, &is_available);
		if (status != OK) {
			return status;
		}
		if (!is_available) {
			continue;
		}
		uint32_t session_slot = 0;
		while (session_slot < server->description.session_slot_count &&
		       (server->active[session_slot].token_ids == NULL ||
			server->active[session_slot].request_tag !=
				event.request_tag)) {
			session_slot++;
		}
		if (session_slot == server->description.session_slot_count ||
		    event.event_kind >= GENERATION_EVENT_KIND_COUNT) {
			server->engine_failed = true;
			return STATUS_DEVICE_ERROR;
		}
		struct active_command *const active =
			server->active + session_slot;
		const bool is_final = event.event_kind !=
				      GENERATION_EVENT_TOKEN;
		if (is_final && active->operation == SERVER_SHARED_PREFIX) {
			const result_status described = history_taken(
				server, session_slot, &event, now);
			if (described != OK)
				return described;
			server_prefix_final(server, session_slot, &event);
			server->idle_since = now;
			next_started(server, now);
			continue;
		}
		if (is_final && active->operation != 0) { /* a session command's: server_sessions.c */
			if (active->operation == SESSION_CLONE)
				server_command_ended(
					server, session_slot,
					server_fork_final(server, session_slot,
							  &event, now),
					now);
			else if (server_session_final(server, session_slot,
						      &event))
				server_command_ended(
					server, session_slot,
					event.event_kind ==
							GENERATION_EVENT_FINISHED_AT_LIMIT &&
						event.status == OK,
					now);
			continue;
		}
		const double event_seconds =
			server->metrics.enabled ? monotonic_seconds() : now;
		const uint32_t held = active->prompt_token_count +
				      active->generated_token_count;
		if (!is_final && held < server->description.context_token_limit) {
			server->histories[(size_t)session_slot *
						  server->description
							  .context_token_limit +
					  held] = event.token_id;
		}
		if (!is_final && server->metrics.enabled) {
			server_metrics_token(server, active, event_seconds);
		}
		active->generated_token_count += is_final ? 0u : 1u;
		if (is_final) {
			const result_status described = history_taken(
				server, session_slot, &event, now);
			if (described != OK)
				return described;
		}
		const bool is_end = !is_final &&
				    event.token_id ==
					    server->description.end_token_id;
		const uint32_t connection_index = active->connection;
		struct connection *const connection =
			connection_index != NO_CONNECTION ?
				&server->connections[connection_index] :
				NULL;
		const char *bytes = NULL;
		uint32_t byte_count = 0;
		if (connection != NULL && !is_final && !connection->answer.is_finished &&
		    !connection->answer.stop_matched) {
			connection->live.reasoning_tokens +=
				connection->answer.is_reasoning && !connection->answer.is_calling ? 1u : 0u;
			connection->live.tool_call_tokens += connection->answer.is_calling ? 1u : 0u;
			connection->live.content_tokens +=
				!connection->answer.is_reasoning && !connection->answer.is_calling ? 1u : 0u;
		}
		if (connection != NULL) {
			/* Publish token-phase accounting before token() can finish inline on a stop or closed call. */
			connection->answer.reasoning_token_count = connection->live.reasoning_tokens;
		}
		if (connection != NULL && is_final &&
		    server->description.speculative_depth != 0 &&
		    connection->request.draft_usage != CHAT_DRAFT_USAGE_NONE) {
			const result_status counted = engine_draft_statistics(
				server->engine, session_slot,
				&connection->answer.draft_command,
				connection->request.draft_usage ==
						CHAT_DRAFT_USAGE_FULL ?
					&connection->answer.draft_total :
					NULL);
			if (counted != OK) {
				return counted;
			}
			connection->answer.has_draft_statistics = true;
		}
		const bool is_format_unmet =
			event.event_kind == GENERATION_EVENT_FAILED &&
			event.status == STATUS_UNSUPPORTED &&
			active->constraint != NULL;
		/* a command can fail alone (no token that fits its format, no host memory for a paused session's
		 * pages, no card memory for its next rows, an image refused): the server goes on */
		server->engine_failed =
			server->engine_failed ||
			(event.event_kind == GENERATION_EVENT_FAILED &&
			 (event.status == STATUS_DEVICE_ERROR ||
			  event.status == STATUS_TIMED_OUT)) ||
			(is_final && engine_failure(server->engine) != OK);
		if (connection != NULL) {
			connection->answer.is_format_unmet = is_format_unmet;
			connection->answer.is_engine_failed =
				server->engine_failed;
		}
		if (connection != NULL && !is_final &&
		    (!is_end &&
		     tokenizer_token_bytes(server->tokenizer, event.token_id,
					   &bytes, &byte_count) != OK)) {
			(void)fprintf(
				stderr,
				"server: session %u: a request failed: its token %u has no bytes\n",
				session_slot, event.token_id);
			chat_answer_fail(&connection->answer);
		} else if (connection != NULL && !is_final &&
			   chat_answer_token_control(
				   &connection->answer, bytes, byte_count,
				   connection->request.thinking_budget != 0 &&
					   event.token_id ==
						   server->reasoning_end_token) &&
			   engine_cancel(server->engine, session_slot) != OK) {
			LOG_ERROR(
				"server: the engine refused to cancel a command that a stop string ended");
		} else if (connection != NULL &&
			   event.event_kind == GENERATION_EVENT_FAILED) {
			/* in every build, as engine_failure_note: the answer names the log (CHAT_REQUEST_FAILED) */
			(void)fprintf(
				stderr,
				"server: session %u: a request failed: %s\n",
				session_slot,
				status_text((result_status)event.status));
			chat_answer_fail(&connection->answer);
		} else if (connection != NULL && is_final) {
			chat_answer_finish(
				&connection->answer,
				event.event_kind ==
						GENERATION_EVENT_FINISHED_AT_LIMIT ?
					"length" :
					"stop");
		}
		if (connection != NULL) {
			/* The client usually reads the adapter's api_error and closes before the engine's final
			 * event. */
			if (connection->answer.request != NULL &&
			    connection->answer.request->is_messages &&
			    connection->answer.messages.failed)
				(void)snprintf(
					connection->live.last_error,
					sizeof(connection->live.last_error),
					"%s", SERVER_MESSAGES_OUTPUT_ERROR);
			if (connection->answer.is_finished && connection->answer.stop_matched) {
				(void)snprintf(connection->live.finish_reason,
					sizeof(connection->live.finish_reason), "%s",
					connection->answer.call_count != 0 ? "tool_calls" : "stop");
			}
			connection->keep_alive_deadline =
				now + SERVER_KEEP_ALIVE_SECONDS;
			if (connection->phase == PHASE_GENERATING &&
			    connection->answer.is_finished) {
				server_metrics_calls(
					server, &connection->answer,
					event.event_kind ==
						GENERATION_EVENT_FINISHED_AT_LIMIT);
				connection->answer.tool_names = NULL;
				converted_erased(connection);
			}
			connection->phase =
				connection->phase == PHASE_GENERATING &&
						connection->answer.is_finished ?
					PHASE_SENDING :
					connection->phase;
			if (!output_sent(server, connection, now)) {
				connection_close(server, connection_index);
			}
		}
		if (is_final) {
			server_stats_final(server, session_slot, &event,
					   event_seconds);
			chat_images_destroy(active->images);
			free(active->images);
			server_constraint_destroy(active->constraint);
			free(active->token_ids);
			*active = (struct active_command){
				.connection = NO_CONNECTION
			};
			server->idle_since = now;
			next_started(server, now);
		}
	}
	return OK;
}

MUST_CHECK static result_status connections_accepted(struct http_server *server,
						     double now)
{
    for (uint32_t index = 0; index < server->connection_limit; index++) {
        const int one = 1;
        if (server->connections[index].descriptor >= 0) {
            continue;
        }
        struct sockaddr_storage address = {0};
        socklen_t address_bytes = sizeof(address);
        const int descriptor = accept4(server->listener, (struct sockaddr *)&address, &address_bytes,
                                       SOCK_NONBLOCK | SOCK_CLOEXEC);
        if (descriptor < 0) {
            const bool is_passing = errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR ||
                                    errno == ECONNABORTED || errno == EPROTO || errno == EMFILE || errno == ENFILE ||
                                    errno == ENOBUFS || errno == ENOMEM || errno == EPERM;
	    /* no descriptor or memory for it: it stays in the queue, and the poll would find it there at once */
	    if (errno == EMFILE || errno == ENFILE || errno == ENOBUFS ||
		errno == ENOMEM)
		    server->accept_seconds = now + ACCEPT_PAUSE_SECONDS;
	    if (!is_passing) {
		    LOG_ERROR("server: the listening socket failed: errno %d",
			      errno);
	    }
	    return is_passing ? OK : STATUS_INPUT_OUTPUT_ERROR;
	}
        if (setsockopt(descriptor, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) != 0) {
            (void)close(descriptor);                 /* a piece of a stream may not wait for more */
            continue;
        }
	server->connections[index] = (struct connection){
		.descriptor = descriptor,
		.phase = PHASE_READING,
		.read_deadline = now + SERVER_HEAD_SECONDS,
		.finished_index = LIVE_STATS_FINISHED_CAPACITY,
		.live = { .slot = UINT32_MAX, .arrival_seconds = now }
	};
	struct live_request_record *const live =
		&server->connections[index].live;
	char numeric[INET6_ADDRSTRLEN] = {0};
        const bool is_ipv4 = address.ss_family == AF_INET;
        const struct sockaddr_in *const ipv4 = (const struct sockaddr_in *)&address;
        const struct sockaddr_in6 *const ipv6 = (const struct sockaddr_in6 *)&address;
        const void *const source = is_ipv4 ? (const void *)&ipv4->sin_addr : (const void *)&ipv6->sin6_addr;
        if (inet_ntop(address.ss_family, source, numeric, sizeof(numeric)) != NULL) {
            (void)snprintf(live->client, sizeof(live->client), is_ipv4 ? "%s:%u" : "[%s]:%u", numeric,
                           (unsigned)ntohs(is_ipv4 ? ipv4->sin_port : ipv6->sin6_port));
        }
        (void)snprintf(live->identifier, sizeof(live->identifier), "request-%" PRIu64, ++server->connections_seen);
    }
    return OK;
}

/* The deadlines that passed: a request not whole is 408, a linger or output that made no progress ends. */
static void deadlines_kept(struct http_server *server, double now)
{
	const struct chat_refusal timed_out = { HTTP_REQUEST_TIMEOUT, NULL,
						NULL, 0, 0 };
	for (uint32_t index = 0; index < server->connection_limit; index++) {
		struct connection *const connection =
			&server->connections[index];
		const bool is_late = connection->descriptor >= 0 &&
				     (connection->phase == PHASE_READING ||
				      connection->phase == PHASE_DRAINING) &&
				     now >= connection->read_deadline;
		if (is_late && connection->phase == PHASE_READING) {
			connection->is_writing = false;
			if (!refusal_sent(server, connection, &timed_out, NULL,
					  now)) {
				connection_close(server, index);
			}
		} else if (is_late || (connection->descriptor >= 0 &&
				       connection->is_writing &&
				       now >= connection->write_deadline)) {
			connection_close(server, index);
		} else if (connection->descriptor >= 0 &&
			   connection->phase == PHASE_GENERATING &&
			   connection->request.is_streamed &&
			   now >= connection->keep_alive_deadline) {
			byte_buffer_write(
				&connection->answer.output, SERVER_KEEP_ALIVE,
				strlen(SERVER_KEEP_ALIVE)); /* a long prefill: no proxy times out */
			connection->keep_alive_deadline =
				now + SERVER_KEEP_ALIVE_SECONDS;
			if (!output_sent(server, connection, now)) {
				connection_close(server, index);
			}
		}
    }
}

/* ---- the server -------------------------------------------------------------------------------------------- */

/* The key of a key file the contract takes, into key. */
result_status server_key_read(const char *path, char *key,
			      size_t *key_byte_count_out)
{
    if (path == NULL || key == NULL || key_byte_count_out == NULL) {
	    return STATUS_INVALID_ARGUMENT;
    }
    char bytes[SERVER_KEY_MOST_BYTES + LINE_END_BYTES +
	       1]; /* a byte more than a key and its line end */
    struct stat file = {0};
    size_t count = 0;
    ssize_t received = 1;
    const int descriptor = open(path, O_RDONLY | O_CLOEXEC | O_NOCTTY);
    bool is_valid = descriptor >= 0 && fstat(descriptor, &file) == 0 && S_ISREG(file.st_mode) &&
                    (file.st_mode & (S_IRWXG | S_IRWXO)) == 0;
    while (is_valid && received != 0 && count < sizeof(bytes)) {
        received = read(descriptor, bytes + count, sizeof(bytes) - count);
        is_valid = received >= 0 || errno == EINTR;
        count += received > 0 ? (size_t)received : 0;
    }
    if (descriptor >= 0) {
        (void)close(descriptor);                     /* read only: nothing is lost */
    }
    count -= count > 0 && bytes[count - 1] == '\n' ? 1u : 0u;
    count -= count > 0 && bytes[count - 1] == '\r' ? 1u : 0u;
    is_valid = is_valid && count >= SERVER_KEY_LEAST_BYTES &&
	       count <= SERVER_KEY_MOST_BYTES;
    for (size_t index = 0; is_valid && index < count; index++) {
        is_valid = bytes[index] != '\0' && strchr(KEY_CHARACTERS, bytes[index]) != NULL;
    }
    if (is_valid) {
        memcpy(key, bytes, count);
        *key_byte_count_out = count;
    } else {
	    LOG_ERROR(
		    "server: the key file %s cannot be read, is no regular file that only its owner may read, "
		    "or holds no key of 16 to 4,096 letters, digits and -._~+/=",
		    path);
    }
    explicit_bzero(bytes, sizeof(bytes));
    return is_valid ? OK : STATUS_INVALID_ARGUMENT;
}

result_status server_open(const struct server_options *options,
			  struct http_server **server_out)
{
    struct sockaddr_in address_4 = {.sin_family = AF_INET};
    struct sockaddr_in6 address_6 = {.sin6_family = AF_INET6};
    const int one = 1;
    if (options == NULL || server_out == NULL ||
	options->storage_replica_info_bytes >
		SERVER_STORAGE_REPLICA_INFO_BYTES ||
	(options->storage_replica_info_bytes != 0 &&
	 options->storage_replica_info == NULL) ||
	options->bind_address == NULL || options->port == 0 ||
	options->port > SERVER_MOST_PORT ||
	options->queue_depth > SERVER_MOST_WAITING ||
	options->queue_pass_loads > SERVER_PASS_LOADS ||
	(options->queue_pass_loads != 0 &&
	 options->cache_scope != SERVER_CACHE_SESSION) ||
	options->queue_overtakes > SERVER_MOST_WAITING ||
	options->exact_prefix_reuse > SERVER_PREFIX_COLD_PLAN ||
	((options->disable_prefix_reuse || options->exact_prefix_reuse) &&
	 options->session_directory != NULL) ||
	options->cache_scope >= SERVER_CACHE_SCOPES ||
	options->session_fork > 1u ||
	(options->session_fork != 0 &&
	 options->cache_scope != SERVER_CACHE_SESSION) ||
	options->session_grace_seconds > SERVER_MOST_GRACE_SECONDS ||
	options->session_idle_save_seconds > SERVER_MOST_IDLE_SAVE_SECONDS ||
	options->user_queue_depth > (options->queue_depth != 0 ?
					     options->queue_depth :
					     SERVER_DEFAULT_QUEUE_DEPTH) ||
	(options->live_stats_interval_ms != 0 &&
	 (options->live_stats_interval_ms < LIVE_STATS_LEAST_INTERVAL_MS ||
	  options->live_stats_interval_ms > LIVE_STATS_MOST_INTERVAL_MS)) ||
	(options->model_alias != NULL &&
	 model_aliases_fault(options->model_alias) != NULL)) {
	    LOG_ERROR(
		    "server: refused: no options, address or output, an invalid port or queue depth, or model "
		    "aliases with a fault (model_names.h), or snapshots incompatible with the prefix policy");
	    return STATUS_INVALID_ARGUMENT;
    }
    const bool is_4 = inet_pton(AF_INET, options->bind_address, &address_4.sin_addr) == 1;
    if (!is_4 && inet_pton(AF_INET6, options->bind_address, &address_6.sin6_addr) != 1) {
	    LOG_ERROR("server: %s is no numeric IPv4 or IPv6 address",
		      options->bind_address);
	    return STATUS_INVALID_ARGUMENT;
    }
    if (options->defaults.format == NULL) {
	    LOG_ERROR("server: refused: no prompt format");
	    return STATUS_INVALID_ARGUMENT;
    }
    /* The format's tool calls: a held head and the spaces before it leave a stop string's room, and the given tail
     * leaves held room to give text out */
    const struct model_tool_calls *const calls =
	    options->defaults.format->calls;
    if (calls == NULL || calls->head_most_bytes > calls->held_tail_bytes ||
	calls->held_tail_bytes > CHAT_MOST_STOP_BYTES ||
	calls->held_tail_bytes + CHAT_UTF8_MOST_BYTES >= CHAT_HELD_CAPACITY ||
	calls->repair_count > MODEL_PROMPT_MOST_REPAIR_KINDS) {
	    LOG_ERROR(
		    "server: refused: the prompt format reads no tool calls, or holds more than its held room");
	    return STATUS_INVALID_ARGUMENT;
    }
    address_4.sin_port = address_6.sin6_port = htons((uint16_t)options->port);
    struct http_server *const server =
	    FAULT_POINT(server_memory) ? NULL : calloc(1, sizeof(*server));
    if (server == NULL) {
	    return STATUS_OUT_OF_MEMORY;
    }
    server->listener = -1;
    server->storage_replica_info = options->storage_replica_info;
    server->storage_replica_info_bytes = options->storage_replica_info_bytes;
    server->queue_depth = options->queue_depth != 0 ?
				  options->queue_depth :
				  SERVER_DEFAULT_QUEUE_DEPTH;
    const uint32_t default_user_depth =
	    options->key_file == NULL ?
		    server->queue_depth :
		    server->queue_depth / SERVER_USER_QUEUE_FRACTION;
    server->queue_pass_loads = options->queue_pass_loads;
    server->queue_overtakes = options->queue_overtakes;
    server->user_queue_depth = options->user_queue_depth != 0 ?
				       options->user_queue_depth :
			       default_user_depth != 0 ? default_user_depth :
							 1u;
    server->last_waiting_user = UINT32_MAX;
    server->pool_held = NO_CONNECTION;
    server->defaults = options->defaults;
    server->image_allow_private = options->image_allow_private;
    server->image_download_off = options->image_download_off;
    server->image_tokens = options->image_tokens;
    server->image_whole = options->image_whole;
    server->anthropic_messages = options->anthropic_messages;
    server->chat_render = options->chat_render;
    server->model_aliases = options->model_alias;
    if (options->model_alias != NULL) {
	    model_name_write(server->model_alias_first, "",
			     options->model_alias, 1u);
	    server->model_alias = server->model_alias_first;
    }
    server->disable_prefix_reuse = options->disable_prefix_reuse;
    server->prefix_reuse_tokens = options->prefix_reuse_tokens;
    server->exact_prefix_reuse = options->exact_prefix_reuse;
    server->session_fork = options->session_fork;
    server->image_processor = options->image_processor;
    server->image_token_id = options->image_token_id;
    server->cache_scope = options->cache_scope;
    server->session_grace_seconds = options->session_grace_seconds;
    server->session_save_tokens = options->session_save_tokens != 0 ?
					  options->session_save_tokens :
					  SERVER_DEFAULT_SAVE_TOKENS;
    server->shared_prefix_tokens = options->shared_prefix_tokens;
    server->session_load_tokens = options->session_load_tokens != 0 ?
					  options->session_load_tokens :
					  SERVER_DEFAULT_LOAD_TOKENS;
    server->session_idle_save_seconds =
	    options->session_idle_save_seconds != 0 ?
		    options->session_idle_save_seconds :
		    SERVER_DEFAULT_IDLE_SAVE_SECONDS;
    server->session_directory = options->session_directory;
    server->session_directory_bytes = options->session_directory_bytes;
    server->metrics.enabled = options->metrics;
    server->failed_linger_seconds = options->failed_linger_seconds > 0.0 ?
					    options->failed_linger_seconds :
					    SERVER_LINGER_SECONDS;
    server->live_stats_interval_ms = options->live_stats_interval_ms;
    server->live_stats_json = options->live_stats_json;
    server->live_stats_table = options->live_stats_table;
    server->stats_card_order = options->card_order;
    server->stats_placement = options->placement;
    server->metrics.text = options->metrics ?
				   (FAULT_POINT(server_memory) ?
					    NULL :
					    malloc(METRICS_TEXT_BYTES)) :
				   NULL;
    result_status status =
	    options->metrics && server->metrics.text == NULL ?
		    STATUS_OUT_OF_MEMORY :
	    options->key_file == NULL ?
		    OK :
		    server_keys_read(options->key_file, &server->keys);
    if (status == OK && options->key_file != NULL) {
        server->key_path = strdup(options->key_file);
	status = server->key_path != NULL ? OK : STATUS_OUT_OF_MEMORY;
    }
    if (status == OK && options->stats_users != NULL) {
        const char *cursor = options->stats_users;
        bool valid = options->key_file != NULL;
        do {
            const size_t length = strcspn(cursor, ",");
	    if (!server_user_valid(cursor, length) ||
		server->stats_user_count == SERVER_MOST_USERS) {
		    valid = false;
		    break;
	    }
	    memcpy(server->stats_users[server->stats_user_count++], cursor, length);
            cursor += length;
            if (*cursor == '\0') {
                break;
            }
            cursor++;
        } while (valid);
	status = valid ? OK : STATUS_INVALID_ARGUMENT;
    }
    if (status == OK && !server_stats_users_bind(server, &server->keys)) {
	    status = STATUS_INVALID_ARGUMENT;
    }
    if (status == OK && options->session_directory != NULL &&
	!server_session_directory_ready(options->session_directory)) {
	    status = STATUS_INPUT_OUTPUT_ERROR;
    }
    if (status == OK) {
        server->listener = socket(is_4 ? AF_INET : AF_INET6, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        const bool is_listening =
            server->listener >= 0 && setsockopt(server->listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) == 0 &&
            (is_4 || setsockopt(server->listener, IPPROTO_IPV6, IPV6_V6ONLY, &one, sizeof(one)) == 0) &&
            bind(server->listener, is_4 ? (const struct sockaddr *)&address_4 : (const struct sockaddr *)&address_6,
                 is_4 ? sizeof(address_4) : sizeof(address_6)) == 0 &&
            listen(server->listener, LISTEN_BACKLOG) == 0;
        if (!is_listening) {
		LOG_ERROR("server: cannot listen on %s port %" PRIu32
			  ": errno %d",
			  options->bind_address, options->port, errno);
		status = STATUS_INPUT_OUTPUT_ERROR;
	}
    }
    if (status != OK) {
	    server_close(server);
	    return status;
    }
    *server_out = server;
    return OK;
}

result_status server_storage_info(struct http_server *server, const char *text,
				  size_t bytes)
{
	if (server == NULL || server->engine != NULL ||
	    bytes > SERVER_STORAGE_REPLICA_INFO_BYTES ||
	    (bytes != 0 && text == NULL))
		return STATUS_INVALID_ARGUMENT;
	server->storage_replica_info = text;
	server->storage_replica_info_bytes = bytes;
	return STATUS_OK;
}

static void listener_close(struct http_server *server)
{
	if (server->listener >= 0 && close(server->listener) != 0) {
		LOG_DEBUG_ENTRY(
			"server: the listening socket did not close cleanly");
	}
	server->listener = -1;
}

void server_close(struct http_server *server)
{
    if (server == NULL) {
        return;
    }
    listener_close(server);
    explicit_bzero(&server->keys, sizeof(server->keys));
    free(server->metrics.text);
    free(server->key_path);
    free(server);
}

/* A command that ends before the server's sessions are kept, or is given up. One whose file moves is not: it goes on
 * for as long as its folder answers (server_sessions_kept_at_end). */
static bool ends_first(const struct http_server *server, uint32_t session_slot)
{
	const struct active_command *const active =
		&server->active[session_slot];
	return active->token_ids != NULL &&
	       (active->file == NULL || server->engine_failed ||
		!server_sessions_answer(server));
}

static bool any_ends_first(const struct http_server *server)
{
	uint32_t slot = 0;
	while (slot < server->description.session_slot_count &&
	       !ends_first(server, slot))
		slot++;
	return slot < server->description.session_slot_count;
}

/* Each open connection's poll behind the server's own; nearest_io moves to its earliest deadline. Returns their end. */
static uint32_t connections_watched(struct http_server *server,
				    double *nearest_io)
{
	uint32_t poll_count = POLLS_BEFORE_CONNECTIONS;
	double nearest = *nearest_io;
	for (uint32_t index = 0; index < server->connection_limit; index++) {
		const struct connection *const connection =
			&server->connections[index];
		const bool is_reading = connection->phase == PHASE_READING ||
					connection->phase == PHASE_DRAINING;
		if (connection->descriptor < 0) {
			continue;
		}
		nearest = is_reading && connection->read_deadline < nearest ?
				  connection->read_deadline :
				  nearest;
		nearest = connection->is_writing &&
					  connection->write_deadline < nearest ?
				  connection->write_deadline :
				  nearest;
		nearest = connection->phase == PHASE_GENERATING &&
					  connection->request.is_streamed &&
					  connection->keep_alive_deadline <
						  nearest ?
				  connection->keep_alive_deadline :
				  nearest;
		server->polled[poll_count - POLLS_BEFORE_CONNECTIONS] = index;
		server->polls[poll_count++] = (struct pollfd){
			connection->descriptor,
			(short)((connection->phase == PHASE_SENDING ?
					 0 :
					 POLLIN | POLLRDHUP) |
				(connection->is_writing ? POLLOUT : 0)),
			0
		};
	}
	*nearest_io = nearest;
	return poll_count;
}

/* Whether a connection's request has begun to come, read or still in its socket. */
static bool is_begun(const struct connection *connection)
{
	char first = 0;
	return connection->descriptor >= 0 &&
	       (connection->input.count != 0 ||
		recv(connection->descriptor, &first, sizeof(first),
		     MSG_PEEK | MSG_DONTWAIT) > 0);
}

/* What each open connection is told as the server stops: a stream that is not whole ends in an error's event (its head
 * says no length, so a bare close would look like the whole answer), who has no answer yet gets a 503. What the sockets
 * take of it, and of the answers on their way, goes out within SERVER_LINGER_SECONDS. */
static void stop_told(struct http_server *server)
{
	static const struct chat_refusal stopping = { HTTP_UNAVAILABLE,
						      CHAT_SERVER_STOPPING,
						      NULL, 0, 0 };
	double now = monotonic_seconds();
	const double deadline = now + SERVER_LINGER_SECONDS;
	for (uint32_t index = 0; index < server->connection_limit; index++) {
		struct connection *const connection =
			&server->connections[index];
		const bool is_stream = connection->phase == PHASE_GENERATING &&
				       connection->request.is_streamed;
		const bool is_asked = connection->phase == PHASE_GENERATING ||
				      connection->phase == PHASE_WAITING ||
				      connection->phase == PHASE_IMAGES ||
				      (connection->phase == PHASE_READING &&
				       is_begun(connection));
		bool is_open = is_asked || connection->phase == PHASE_SENDING ||
			       connection->phase == PHASE_DRAINING;
		if (connection->phase == PHASE_IMAGES)
			image_job_left(server, index);
		if (is_stream) {
			connection->answer.is_server_stopping = true;
			chat_answer_fail(&connection->answer);
			is_open = response_sent(server, connection, now);
		} else if (is_asked) {
			is_open = refusal_sent(server, connection, &stopping,
					       NULL, now);
		}
		if (connection->descriptor >= 0 && !is_open)
			connection_close(server, index);
	}
	for (uint32_t own = 0; own < POLLS_BEFORE_CONNECTIONS; own++)
		server->polls[own] = (struct pollfd){ .fd = -1 };
	while (now < deadline) {
		double nearest = deadline;
		const uint32_t poll_count =
			connections_watched(server, &nearest);
		if (poll_count == POLLS_BEFORE_CONNECTIONS ||
		    (poll(server->polls, poll_count,
			  (int)ceil((deadline - now) *
				    MILLISECONDS_PER_SECOND)) < 0 &&
		     errno != EINTR))
			break;
		now = monotonic_seconds();
		for (uint32_t place = POLLS_BEFORE_CONNECTIONS;
		     place < poll_count; place++)
			connection_polled(
				server,
				server->polled[place - POLLS_BEFORE_CONNECTIONS],
				&server->polls[place], now);
	}
}

/* Each disconnected command retains its prompt until final TAKEN. A timeout
 * quarantines host prompts; it never claims card or driver retirement. */
static void server_stopped(struct http_server *server, int event_descriptor)
{
	ASSERT(server_tables_present(server));
	server->is_stopping = true;
	/* the end may take minutes (sessions saved, a card that hangs): who comes now is refused, not left to wait; who
	 * came before is told with the others */
	if (connections_accepted(server, monotonic_seconds()) != OK)
		LOG_ERROR(
			"server: requests that came before the stop get no answer");
	listener_close(server);
	stop_told(server);
	const double deadline = monotonic_seconds() + SERVER_WRITE_SECONDS;
	for (uint32_t index = 0; index < server->connection_limit; index++) {
		if (server->connections[index].descriptor >= 0) {
			connection_close(server, index);
		}
	}
	for (uint32_t session_slot = 0;
	     session_slot < server->description.session_slot_count;
	     session_slot++) {
		if (server->active[session_slot].token_ids != NULL &&
		    engine_cancel(server->engine, session_slot) != OK) {
			LOG_ERROR(
				"server: the engine refused to cancel an active command");
		}
	}
	double now = monotonic_seconds();
	while (any_ends_first(server) && now < deadline) {
		struct pollfd entries[] = {
			{ event_descriptor, POLLIN, 0 },
			{ server_sessions_descriptor(server), POLLIN, 0 }
		};
		double nearest = deadline;
		server_sessions_watched(server, now, &nearest);
		const int timeout =
			nearest > now ? (int)ceil((nearest - now) *
						  MILLISECONDS_PER_SECOND) :
					0;
		if ((poll(entries, sizeof(entries) / sizeof(entries[0]),
			  timeout) < 0 &&
		     errno != EINTR) ||
		    events_taken(server, now) != OK) {
			break;
		}
		server_sessions_polled(server, now);
		now = monotonic_seconds();
	}
	for (uint32_t session_slot = 0;
	     session_slot < server->description.session_slot_count;
	     session_slot++) {
		if (ends_first(server, session_slot)) {
			LOG_ERROR(
				"server: an active command did not end: its prompt stays allocated");
			server->active[session_slot].token_ids = NULL;
			server->active[session_slot].file = NULL;
			/* its slot may hold another state by now: none of it is saved */
			server->slot_histories[session_slot] =
				(struct slot_history){ 0 };
		}
	}
}

/* An engine failure is final (front_end_seam.h), and what restarts the process waits for its end: true once the run is
 * over. Its open answers end first, for SERVER_WRITE_SECONDS at most; then /health says 503 and chats are refused for
 * failed_linger_seconds more. A chat still being read, or whose images are prepared, is refused at the first call.
 * deadline: INFINITY before it. */
static bool failure_is_over(struct http_server *server, double now,
			    double *deadline)
{
	static const struct chat_refusal failed = { HTTP_SERVER_ERROR,
						    CHAT_ENGINE_FAILED, NULL, 0,
						    0 };
	const bool is_new = isinf(*deadline);
	bool is_open = server->waiting_count != 0 ||
		       server_commands_are_active(server);
	if (is_new) {
		*deadline = now + SERVER_WRITE_SECONDS;
		(void)fprintf(
			stderr,
			"server: the engine failed: the open answers end, then the server, with a failure\n");
	}
	for (uint32_t index = 0; index < server->connection_limit; index++) {
		struct connection *const connection =
			&server->connections[index];
		const bool is_prepared = connection->phase == PHASE_IMAGES;
		if (is_new && is_prepared)
			image_job_left(server, index);
		if (is_new &&
		    (is_prepared || (connection->phase == PHASE_READING &&
				     connection->is_head_read)) &&
		    !refusal_sent(server, connection, &failed, NULL, now))
			connection_close(server, index);
		is_open = is_open || (connection->phase != PHASE_FREE &&
				      connection->phase != PHASE_READING &&
				      connection->phase != PHASE_DRAINING);
	}
	if (!is_open && *deadline > now + server->failed_linger_seconds)
		*deadline = now + server->failed_linger_seconds;
	return now >= *deadline;
}

result_status server_tables(struct http_server *server)
{
	const uint32_t slots = server->description.session_slot_count;
	if (slots == 0 || slots > SERVING_SLOTS_MOST ||
	    server->queue_depth > SERVER_MOST_WAITING)
		return STATUS_INVALID_ARGUMENT;
	const uint32_t limit =
		SERVER_CONNECTION_FACTOR * (slots + server->queue_depth) +
		SERVER_CONNECTION_HEADROOM;
	server->request_caches = (struct tokenizer_cache **)calloc(
		slots, sizeof(*server->request_caches));
	server->request_cache_namespaces =
		calloc(slots, sizeof(*server->request_cache_namespaces));
	server->slot_histories = calloc(slots, sizeof(*server->slot_histories));
	server->slot_read_leased =
		calloc(slots, sizeof(*server->slot_read_leased));
	server->pool_tried = calloc(slots, sizeof(*server->pool_tried));
	server->active = calloc(slots, sizeof(*server->active));
	server->connections = calloc(limit, sizeof(*server->connections));
	server->polls = calloc(POLLS_BEFORE_CONNECTIONS + limit,
			       sizeof(*server->polls));
	server->polled = calloc(limit, sizeof(*server->polled));
	if (FAULT_POINT(server_memory) || server->request_caches == NULL ||
	    server->request_cache_namespaces == NULL ||
	    server->slot_histories == NULL ||
	    server->slot_read_leased == NULL || server->pool_tried == NULL ||
	    server->active == NULL || server->connections == NULL ||
	    server->polls == NULL || server->polled == NULL) {
		server_tables_free(server);
		return STATUS_OUT_OF_MEMORY;
	}
	for (uint32_t session_slot = 0; session_slot < slots; session_slot++)
		server->active[session_slot].connection = NO_CONNECTION;
	for (uint32_t index = 0; index < limit; index++)
		server->connections[index].descriptor = -1;
	server->connection_limit = limit;
	return OK;
}

bool server_tables_present(const struct http_server *server)
{
	return server != NULL && server->request_caches != NULL &&
	       server->request_cache_namespaces != NULL &&
	       server->slot_histories != NULL &&
	       server->slot_read_leased != NULL && server->pool_tried != NULL &&
	       server->active != NULL && server->connections != NULL &&
	       server->polls != NULL && server->polled != NULL &&
	       server->connection_limit != 0;
}

void server_tables_free(struct http_server *server)
{
	free((void *)server->request_caches);
	free(server->request_cache_namespaces);
	free(server->slot_histories);
	free(server->slot_read_leased);
	free(server->pool_tried);
	free(server->active);
	free(server->connections);
	free(server->polls);
	free(server->polled);
	server->request_caches = NULL;
	server->request_cache_namespaces = NULL;
	server->slot_histories = NULL;
	server->slot_read_leased = NULL;
	server->pool_tried = NULL;
	server->active = NULL;
	server->connections = NULL;
	server->polls = NULL;
	server->polled = NULL;
	server->connection_limit = 0;
}

result_status server_run(struct http_server *server,
			 struct inference_engine *engine,
			 const struct text_tokenizer *tokenizer,
			 int stop_descriptor)
{
	int event_descriptor = -1;
	result_status status =
		server == NULL || tokenizer == NULL || stop_descriptor < 0 ?
			STATUS_INVALID_ARGUMENT :
			engine_describe(engine, &server->description);
	const struct engine_model_numbers *const model =
		status == OK ? engine_model_numbers_of(engine) : NULL;
	if (model != NULL) /* the kept granule and lag, once */
		server->model = *model;
	if (server != NULL && server->description.image_math_identity == 0)
		server->image_processor =
			NULL; /* the engine's plan has no encoder: images are refused, not decoded */
	status = status != OK ?
			 status :
			 engine_event_descriptor(engine, &event_descriptor);
	const char *const model_name =
		status == OK ? server->description.model_name : NULL;
	if (status == OK &&
	    (model_name == NULL ||
	     server->description.context_token_limit == 0 ||
	     server->description.session_slot_count == 0 ||
	     server->description.session_slot_count > SERVING_SLOTS_MOST ||
	     (server->session_fork != 0 &&
	      server->description.prefix_cold_plan_qualified != 1u) ||
	     (server->description.prefill_prefix_stable != 0 &&
	      server->session_directory != NULL) ||
	     ((server->exact_prefix_reuse != SERVER_PREFIX_LEGACY ||
	       server->session_fork != 0 ||
	       server->description.prefill_prefix_stable != 0) &&
	      ((server->description.session_slot_count > 1u &&
		server->description.prefill_first == 0 &&
		server->description.prefill_order == 0) ||
	       server->description.prefill_order == PREFILL_ORDER_SHORT_ROWS ||
	       server->description.prefill_chunk_rows != 0 ||
	       server->description.prefill_decode_rows != 0)) ||
	     strnlen(model_name, PACK_MODEL_NAME_CAPACITY) == PACK_MODEL_NAME_CAPACITY ||
	     tokenizer_vocabulary_size(tokenizer) !=
		     server->description.vocabulary_size)) {
		status = STATUS_INVALID_ARGUMENT;
	}
    if (status != OK) {
	    LOG_ERROR(
		    "server: refused: no server, engine, tokenizer or stop descriptor, or an engine whose model "
		    "name, context, vocabulary or requested prefix policy does not fit");
	    return status;
    }
    if (server->metrics.enabled &&
	!server_metrics_model_valid(server->model_alias != NULL ?
					    server->model_alias :
					    model_name)) {
	    (void)fputs(
		    "server: --metrics=1 requires a UTF-8 model identity without carriage returns\n",
		    stderr);
	    return STATUS_INVALID_ARGUMENT;
    }
    const uint32_t context = server->description.context_token_limit;
    status = server_tables(server);
    status = status == OK ?
		     engine_stats_metrics_enable(engine,
						 server->metrics.enabled) :
		     status;
    if (status != OK) {
	    server_tables_free(server);
	    return status;
    }
    server->engine = engine;
    if (server->metrics.enabled) {
        server_metrics_prepare(server);
        server_metrics_process_init();
    }
    server->tokenizer = tokenizer;
    server->reasoning_end_token = server->description.vocabulary_size;
    const struct model_prompt_format *const format = server->defaults.format;
    const struct tokenizer_span trusted = { 0, format->reasoning_end_bytes };
    uint32_t token = 0, token_count = 0;
    if (tokenizer_encode_spans(tokenizer, format->reasoning_end,
			       format->reasoning_end_bytes, &trusted, 1, &token,
			       1, &token_count) == OK &&
	token_count == 1)
	    server->reasoning_end_token = token;
    server->started_seconds = (int64_t)time(NULL);
    server->prompt =
	    FAULT_POINT(server_memory) ?
		    NULL :
		    malloc((size_t)context * TOKENIZER_MAXIMUM_TOKEN_BYTES);
    server->encoded = FAULT_POINT(server_memory) ?
			      NULL :
			      malloc((size_t)context * sizeof(uint32_t));
    server->histories =
	    FAULT_POINT(server_memory) ?
		    NULL :
		    calloc((size_t)server->description.session_slot_count *
				   context,
			   sizeof(uint32_t));
    status = server->prompt == NULL || server->encoded == NULL ||
			     server->histories == NULL ?
		     STATUS_OUT_OF_MEMORY :
		     OK;
    for (uint32_t index = 0; status == OK && index < server->description.session_slot_count; index++) {
	    status = tokenizer_cache_open(tokenizer, CHAT_MOST_OUTPUT_BYTES,
					  context,
					  &server->request_caches[index]);
    }
    status = status == OK ? server_stats_tables(server) : status;
    status = status == OK ? server_sessions_open(server) : status;
    server->idle_since = monotonic_seconds();
    server_stats_open(server, server->idle_since);
    double failure_deadline = INFINITY;
    while (status == OK) {
        double now = monotonic_seconds(), nearest = INFINITY;
	if (server->engine_failed &&
	    failure_is_over(server, now, &failure_deadline))
		break;
	server_stats_sample(server, now);
	nearest = server->live_sample_seconds < failure_deadline ?
			  server->live_sample_seconds :
			  failure_deadline;
	image_jobs_finish(server, now, &nearest);
	const uint32_t poll_count = connections_watched(server, &nearest);
	server->polls[STOP_POLL] =
		(struct pollfd){ stop_descriptor, POLLIN, 0 };
	server->polls[EVENT_POLL] =
		(struct pollfd){ event_descriptor, POLLIN, 0 };
	server->polls[LISTEN_POLL] = (struct pollfd){
		poll_count - POLLS_BEFORE_CONNECTIONS <
					server->connection_limit &&
				now >= server->accept_seconds ?
			server->listener :
			-1,
		POLLIN, 0
	};
	server->polls[FOLDER_POLL] = (struct pollfd){
		server_sessions_descriptor(server), POLLIN, 0
	};
	server_sessions_idle(server, now, &nearest);
	nearest = now < server->accept_seconds &&
				  server->accept_seconds < nearest ?
			  server->accept_seconds :
			  nearest;
	nearest = server->live_stats_interval_ms != 0 && server->live_next_seconds < nearest
                  ? server->live_next_seconds : nearest;
        const int timeout = isinf(nearest) ? -1 : nearest <= now ? 0
                          : (int)ceil((nearest - now) * MILLISECONDS_PER_SECOND);
	const int ready = poll(server->polls, poll_count, timeout);
	if (ready < 0 && errno != EINTR) {
		LOG_ERROR("server: poll failed: errno %d", errno);
		status = STATUS_INPUT_OUTPUT_ERROR;
		break;
        }
        now = monotonic_seconds();
	if (ready > 0 && (server->polls[STOP_POLL].revents &
			  (POLLIN | POLLHUP | POLLERR)) != 0) {
		unsigned char signals[SERVER_MOST_HEAD_FIELDS];
		const ssize_t count =
			read(stop_descriptor, signals, sizeof(signals));
		bool stopping = count <= 0;
		bool reload = false;
		for (ssize_t index = 0; index < count; index++) {
			reload = reload || signals[index] == SIGHUP;
			stopping = stopping || signals[index] != SIGHUP;
		}
            if (stopping) {
                break;
            }
            if (reload && server->key_path != NULL) {
		    struct server_keys_record *const candidate =
			    calloc(1, sizeof(*candidate));
		    const bool loaded =
			    candidate != NULL &&
			    server_keys_read(server->key_path, candidate) ==
				    OK &&
			    server_stats_users_bind(server, candidate);
		    if (loaded) {
			    explicit_bzero(&server->keys, sizeof(server->keys));
			    server->keys = *candidate;
		    }
                if (candidate != NULL) {
                    explicit_bzero(candidate, sizeof(*candidate));
                    free(candidate);
                }
                (void)fprintf(stderr, "server: key reload %s\n", loaded ? "succeeded" : "failed; keeping old keys");
            }
	}
	status = ready > 0 && (server->polls[EVENT_POLL].revents & POLLIN) !=
					 0 ?
			 events_taken(server, now) :
			 OK;
	if (ready > 0 && server->polls[FOLDER_POLL].revents != 0)
		server_sessions_polled(server, now);
	for (uint32_t place = POLLS_BEFORE_CONNECTIONS; ready > 0 && place < poll_count; place++) {
		connection_polled(
			server,
			server->polled[place - POLLS_BEFORE_CONNECTIONS],
			&server->polls[place], now);
	}
	running_room_made(server);
	next_started(server, now);
	deadlines_kept(server, now);
	server_stats_refresh(server, now);
	status = status == OK && ready > 0 &&
				 (server->polls[LISTEN_POLL].revents &
				  POLLIN) != 0 ?
			 connections_accepted(server, now) :
			 status;
    }
    server_stopped(server, event_descriptor);
    if (server->live.prefix_lost_requests != 0)
	    (void)fprintf(
		    stderr,
		    "server: %" PRIu64
		    " prompts began cold though an idle slot had run their "
		    "first tokens (%" PRIu64
		    " in all), too far behind its end to keep\n",
		    server->live.prefix_lost_requests,
		    server->live.prefix_lost_tokens);
    image_jobs_finish(server, monotonic_seconds(), NULL);
    server_stats_close(server);
    server_sessions_kept_at_end(server, event_descriptor);
    /* also a failure that a stop met, or one of the end's own commands: what restarts the process must see it */
    const result_status failed = engine_failure(engine);
    status = failed != OK	   ? failed :
	     server->engine_failed ? STATUS_DEVICE_ERROR :
				     status;
    server_sessions_close(server);
    free(server->prompt);
    free(server->encoded);
    free(server->histories);
    for (uint32_t index = 0; index < server->description.session_slot_count; index++) {
	    tokenizer_cache_close(server->request_caches[index]);
	    server->request_caches[index] = NULL;
    }
    server->next_request_cache = 0;
    server->prompt = NULL;
    server->encoded = NULL;
    server->histories = NULL;
    server_stats_tables_free(server);
    server_tables_free(server);
    return status;
}
