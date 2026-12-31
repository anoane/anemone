/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* SOURCE ONLY: the server's records (server.c), which server_sessions.c shares; the polling thread's alone. */
#ifndef SERVER_INTERNAL_H
#define SERVER_INTERNAL_H

#include <poll.h>
#include <stdbool.h>
#include <stdint.h>

#include "common/hooks.h"
#include "server.h"
#include "live_stats.h"
#include "engine/runtime/scheduler/serving_cursor.h"
#include "server_metrics.h"

#define IMAGE_WORKERS 4u /* requests whose images download or decode at once */
#define IMAGE_JOBS \
	16u /* requests whose images a worker prepares or that wait for one, in order; past them, 503 */
/* all waiting requests' images together: four of the largest; one that would pass it waits no more (503) */
#define WAITING_IMAGE_BYTES (4ull * IMAGE_MAX_REQUEST_BYTES)
#define NO_CONNECTION UINT32_MAX /* no connection's index */
/* a waiting connection's snapshot prerequisite: its slot, READY + its slot once done, or none (any slot count) */
#define WAITING_SNAPSHOT_READY SERVING_SLOTS_MOST
#define NO_WAITING_SNAPSHOT (WAITING_SNAPSHOT_READY + SERVING_SLOTS_MOST)
/* active_command.operation beside the engine's session commands: a shared beginning's generation command */
#define SERVER_SHARED_PREFIX 0x100u
#define POLLS_BEFORE_CONNECTIONS 4u /* stop, events, listener, session folder */
#define SERVER_IMAGE_IDENTITY_BYTES 32u
#define SERVER_CACHE_NAMESPACE_BYTES 8192u
#define SERVER_CACHE_FIELD_BYTES 512u
#define SERVER_MESSAGES_OUTPUT_ERROR \
	"unsupported tool output" /* last_error of a Messages adapter failure */

/* Exact, tagged, length-delimited identity, never a credential or a filename hash. Fixed storage is zeroed;
 * only byte_count bytes participate in equality. Integer flags have defined validation when read from disk. */
struct cache_namespace {
	uint32_t byte_count, has_session;
	uint8_t bytes[SERVER_CACHE_NAMESPACE_BYTES];
};

enum cache_fork_hint_kind {
	CACHE_FORK_NONE,
	CACHE_FORK_SESSION,
	CACHE_FORK_THREAD
};

/* Request-local donor preference, never an authority or part of the persisted namespace. */
struct cache_fork_hint {
	uint32_t byte_count, kind;
	char bytes[SERVER_CACHE_FIELD_BYTES + 1u];
};

enum phase {
	PHASE_FREE,
	PHASE_READING,
	PHASE_IMAGES,
	PHASE_WAITING,
	PHASE_GENERATING,
	PHASE_SENDING,
	PHASE_DRAINING
};

struct connection {
	int descriptor; /* -1: the place is free */
	uint32_t phase; /* enum phase */
	double read_deadline; /* reading: of the head, then of the body; draining: of the linger */
	double write_deadline; /* of the output's next progress, while is_writing */
	double keep_alive_deadline; /* a stream's next event comment, if no piece goes before */
	bool is_writing; /* output waits to be sent */
	bool is_head_read;
	uint32_t metrics_method, metrics_status, metrics_handler;
	uint64_t metrics_response_bytes;
	bool metrics_http_done, metrics_http_excluded;
	bool authenticated_user; /* bound with live.user when the head is authorized; survives key reloads */
	struct byte_buffer input;
	struct byte_buffer
		responses_fields; /* request echoes, owned until this connection closes */
	struct byte_buffer
		responses_input; /* converted Chat spans, erased after encoding or disconnect; then the declared tool
				    names (chat_tool_names_kept), erased when the answer finishes */
	struct server_head head;
	struct chat_request request;
	struct chat_answer
		answer; /* its output carries every response of the connection */
	uint32_t *token_ids; /* the encoded prompt, while it waits */
	uint32_t token_count;
	struct chat_images
		*images; /* owned until transfer to active, then final TAKEN */
	struct server_constraint *constraint; /* the same; NULL: none */
	uint8_t image_identity[SERVER_IMAGE_IDENTITY_BYTES];
	struct cache_namespace cache_namespace;
	struct cache_fork_hint fork_parent;
	bool fork_attempted; /* one bounded donor-copy attempt per request, including a failed prerequisite */
	bool fork_prepared; /* only a published independent exact clone may preserve proof under legacy policy */
	/* Pending slot, READY + slot after a successful snapshot prerequisite, or NO_WAITING_SNAPSHOT. Its
	 * user's round-robin turn was already granted; continuation has priority through SAVE/LOAD to generation. */
	uint32_t waiting_snapshot_slot, waiting_snapshot_tag;
	uint32_t tokens_to_read,
		overtaken; /* queue_overtakes: what it runs of its prompt, and who passed it */
	bool prefix_attempted,
		prefix_waited; /* server_prefix_waits', once a request each */
	uint32_t prefix_computed_tokens; /* of the kept ones, those computed for this request, not found */
	struct live_request_record live;
	bool live_is_request;
	uint32_t live_header_match;
	bool live_body_started, live_last_newline;
	uint32_t finished_index; /* FINISHED_CAPACITY until its engine final event */
};

/* What one request's answer stays within (struct answer_constraint) and what that borrows. */
struct server_constraint {
	struct answer_constraint answer;
	struct constrained_vocabulary vocabulary;
	struct json_constraint *schema;
	const struct text_tokenizer *tokenizer;
	const char *
		marker; /* the one added token's text it may hold; NULL: none */
};

struct active_command {
	uint32_t *token_ids; /* borrowed by worker until final TAKEN; NULL means free */
	double metrics_first_seconds, metrics_last_seconds;
	struct chat_images *images;
	struct server_constraint *constraint;
	struct folder_work *
		file; /* a session command's (server_folder.h), its tokens token_ids */
	uint64_t fork_source_generation, fork_destination_generation;
	struct live_request_record
		disconnected_live; /* preserved until final TAKEN after its connection closes */
	uint32_t connection; /* NO_CONNECTION after disconnect; never rebind to a recycled descriptor */
	uint32_t request_tag;
	uint32_t prompt_token_count; /* the prompt's tokens, the kept ones among them */
	uint32_t generated_token_count; /* its token events so far */
	uint32_t operation; /* 0, or its session command's (front_end_seam.h) */
	uint32_t reach_count; /* a load's: its snapshot's reach */
	uint32_t reserve_before; /* a load's, while is_reserved: its slot's own reserve (engine_session_reserved) */
	uint32_t whole_prompt_count; /* a shared beginning's: the tokens of the prompt it begins */
	struct cache_namespace cache_namespace;
	uint32_t fork_source_slot;
	uint8_t image_identity[SERVER_IMAGE_IDENTITY_BYTES];
	bool is_reserved; /* a load the engine does not have yet: its room is reserved */
	bool from_spill; /* a load's: its snapshot holds a session the elastic pool took back */
	bool is_shared_prefix; /* a shared beginning's command, or the save that follows it */
};

/* What a session slot holds between commands, for the next to keep (prefix reuse): its tokens in order, those of
 * its last final event, of which the cards ran processed_count (not the last drawn), when it was last used, and its
 * reach (front_end_seam.h), as the engine counts it. */
struct slot_history {
	uint32_t token_count;
	uint32_t processed_count;
	uint64_t last_used;
	uint32_t saved_count; /* of processed_count, those its newest snapshot holds */
	uint32_t unanswered_saves; /* in a row: its folder did not answer */
	uint32_t reach_count; /* a kept prefix counts back from it (serving_cursor.h) */
	uint32_t checkpoint_count; /* a matching prompt may keep this boundary beyond the ordinary lag */
	uint32_t decoder_from; /* final engine metadata: reuse must not cause a cone rewind */
	uint32_t thin_count; /* its first tokens read in a thin step's forms (engine_thin_prefix); 0: none known */
	uint32_t prompt_token_count; /* its last prompt's length; 0: not known (a snapshot's, a copy's) */
	uint32_t cold_prompt_count; /* exact policy: original prompt length; zero when provenance is unknown */
	bool from_snapshot;
	uint8_t image_identity[SERVER_IMAGE_IDENTITY_BYTES];
	struct cache_namespace cache_namespace;
	double last_active_seconds; /* monotonic time of the last generation final event, for affinity grace */
};

struct http_server {
	struct image_job *image_jobs[IMAGE_JOBS];
	uint64_t image_jobs_admitted; /* the next job's place in the order the waiting ones start */
	bool image_allow_private;
	bool image_download_off;
	uint32_t image_tokens;
	bool image_whole;
	bool anthropic_messages;
	bool chat_render;
	uint32_t reasoning_end_token;
	const char *storage_replica_info;
	size_t storage_replica_info_bytes;
	int listener; /* -1 once the run's end began */
	double accept_seconds; /* no connection is taken before it (ACCEPT_PAUSE_SECONDS) */
	double failed_linger_seconds;
	uint32_t stats_user_count;
	struct server_keys_record keys; /* owned only by the HTTP poller */
	char *key_path;
	char stats_users[SERVER_MOST_USERS][SERVER_USER_BYTES];
	struct chat_request defaults;
	const char *
		model_aliases; /* NULL: none; else the options' comma-separated list */
	const char *model_alias; /* NULL: none; else model_alias_first */
	char model_alias_first[LIVE_STATS_MODEL_BYTES]; /* statistics' name */
	struct inference_engine *engine; /* the run's */
	const struct text_tokenizer *tokenizer;
	struct engine_description_record description;
	char *prompt; /* the template's output: the context's tokens at their longest */
	uint32_t *encoded; /* the context's tokens */
	uint32_t *histories; /* [session slot][context]: each slot's tokens */
	/* [session slot], the engine's slots each (server_tables) */
	struct tokenizer_cache **request_caches;
	struct cache_namespace *request_cache_namespaces;
	uint32_t next_request_cache; /* rotating replacement on a miss, independent of GPU slot ownership */
	/* The head the elastic pool holds for room (server.c's next_started): its connection, NO_CONNECTION if none,
	 * and since when (pool_held_since, monotonic seconds). Dispatch stops at it and picks it again: one head waits
	 * at a time. */
	uint32_t pool_held;
	struct slot_history *slot_histories;
	bool *slot_read_leased; /* poll-thread donor reservation until the clone final */
	bool *pool_tried; /* the elastic pool's reclaim (server.c's room_made): the slots it tried for one head */
	uint64_t commands_started;
	/* Shared index storage interleaves bounded per-user FIFOs in arrival order; dispatch selects a user's first.
	 * User ordinals come from lifetime statistics, so removing/reordering keys cannot rebind queued identities. */
	uint32_t waiting[SERVER_MOST_WAITING], waiting_count, last_waiting_user;
	uint32_t queue_depth, user_queue_depth, connection_limit;
	uint32_t queue_pass_loads;
	uint32_t queue_overtakes;
	struct active_command *active;
	uint32_t next_tag;
	bool is_stopping, engine_failed;
	int64_t started_seconds; /* of the server, for the answers' identifiers */
	struct connection
		*connections; /* connection_limit of them (server_tables) */
	struct pollfd *
		polls; /* POLLS_BEFORE_CONNECTIONS + connection_limit: the run's */
	uint32_t *polled; /* connection_limit: the connection of each poll behind the first */
	struct session_store *store; /* the snapshots: NULL without a directory */
	const char *session_directory; /* the options' */
	uint64_t session_directory_bytes;
	double idle_since; /* when the last command ended */
	double pool_held_since; /* when the elastic pool began to hold pool_held's head */
	struct live_snapshot live;
	struct engine_stats
		sampled; /* the poller's copy for the sampler and the metrics, with the run's tables */
	struct server_metrics metrics;
	uint32_t finished_next;
	uint64_t connections_seen;
	uint32_t live_stats_interval_ms;
	bool live_stats_json;
	bool live_stats_table;
	double live_next_seconds, live_sample_seconds;
	struct live_sampler_record live_sampler;
	struct live_output *live_output;
	const char *stats_card_order,
		*stats_placement; /* immutable while run executes */
	bool disable_prefix_reuse; /* options: no GPU prefix/session snapshot reuse */
	uint32_t prefix_reuse_tokens; /* options: the fewest kept tokens reused whatever read them; 0 any */
	uint32_t exact_prefix_reuse;
	uint32_t session_fork;
	uint32_t cache_scope, session_grace_seconds, session_save_tokens,
		session_load_tokens;
	uint32_t session_idle_save_seconds;
	uint32_t shared_prefix_tokens; /* 0: off */
	struct engine_model_numbers
		model; /* the engine's, taken at start (engine_model_numbers_of) */
	uint32_t image_token_id; /* options: the model's image token and image processor */
	const struct image_processor *image_processor;
};

/* server_constraint.c's: whether the request asks for an answer in JSON or for held calls that this server cannot hold
 * (the refusal is then filled): a chat and its render say the same. */
bool server_constraint_refused(const struct http_server *server,
			       const struct chat_request *request,
			       struct chat_refusal *refusal);
/* server_constraint.c's: the constraint of a request that answers in JSON or holds its calls, read from body; NULL
 * with the refusal filled where this server holds none or memory is refused. Destroy accepts NULL. */
MUST_CHECK struct server_constraint *
server_constraint_create(const struct http_server *server,
			 const struct chat_request *request, const char *body,
			 struct chat_refusal *refusal);
void server_constraint_destroy(struct server_constraint *constraint);
/* Called only after chat_request_read validated the whole JSON. Reads identity values, never logs them.
 * Failure leaves the connection namespace unchanged and fills a value-free HTTP refusal. */
uint32_t server_cache_namespace_read(const struct http_server *server,
				     struct connection *connection,
				     struct chat_refusal *refusal);
bool server_cache_namespace_equal(const struct cache_namespace *first,
				  const struct cache_namespace *second);
/* Cross-session eligibility requires authenticated ownership and equal hard isolation fields. Unknown or
 * malformed namespace records refuse. Neither helper waives the numerical or device-state copy contract. */
bool server_cache_owner_equal(const struct cache_namespace *first,
			      const struct cache_namespace *second);
bool server_cache_fork_hint_matches(const struct cache_fork_hint *hint,
				    const struct cache_namespace *identity);
/* Poll-thread records; exposed for deterministic selection tests. No active slot is returned. */
uint32_t server_chosen_session_slot(const struct http_server *server,
				    const struct connection *connection,
				    double now, uint32_t *kept_out);

/* The poller owns request metadata and the finished ring. Only the detached output worker may write stderr;
 * it owns its heap mailbox after close, so a blocked terminal can never hold server shutdown or a refresh. */
void server_stats_open(struct http_server *server, double now);
/* The run's tables, sized from its engine's slots (description) and the queue depth: the per-slot tables, the
 * connections (connection_limit = SERVER_CONNECTION_FACTOR * (slots + queue depth) + SERVER_CONNECTION_HEADROOM, each
 * free) and the polls. OUT_OF_MEMORY or INVALID_ARGUMENT (no slots, or above SERVING_SLOTS_MOST) leaves them NULL.
 * server_tables_free releases them (NULL-safe). */
MUST_CHECK result_status server_tables(struct http_server *server);
void server_tables_free(struct http_server *server);
/* Whether the run's per-slot and connection tables exist: from server_tables to server_tables_free, which server_run
 * brackets; nothing before it (server_open, config) or after it (server_close, the stop signal's pipe) reads them.
 * Every access site that indexes them asserts it in builds with checking hooks (DESIGN_UNBOUNDED_SESSIONS.md §9). */
bool server_tables_present(const struct http_server *server);
/* The run's statistics tables (its engine's slots), before server_stats_open; freed by server_stats_tables_free. */
MUST_CHECK result_status server_stats_tables(struct http_server *server);
void server_stats_tables_free(struct http_server *server);
/* Preflight the lifetime username bound before appending any names; false leaves aggregates unchanged. */
bool server_stats_users_bind(struct http_server *server,
			     const struct server_keys_record *keys);
void server_stats_close(struct http_server *server);
void server_stats_refresh(struct http_server *server, double now);
/* Always scheduled at 1 Hz, independently of observers or the optional printer. */
void server_stats_sample(struct http_server *server, double now);
void server_stats_queued(struct http_server *server,
			 struct connection *connection, double now);
void server_stats_started(struct http_server *server,
			  struct connection *connection, uint32_t session_slot,
			  uint32_t kept, double now);
void server_stats_disconnected(struct http_server *server,
			       struct connection *connection, double now);
void server_stats_final(struct http_server *server, uint32_t session_slot,
			const struct generation_event *event, double now);
void server_stats_output(struct http_server *server,
			 struct connection *connection);
/* Records one HTTP refusal; exporter 500s do not enter generation/user request statistics. */
void server_stats_refused(struct http_server *server,
			  struct connection *connection, uint32_t status,
			  double now);
MUST_CHECK result_status server_stats_json(struct http_server *server,
					   double now,
					   struct byte_buffer *output);

/* Poll-thread validated records: tokens and image digest must both match before any prefix can be kept. */
uint32_t
server_prefix_kept(const struct http_server *server, uint32_t session_slot,
		   const uint32_t *token_ids, uint32_t token_count,
		   const uint8_t image_identity[SERVER_IMAGE_IDENTITY_BYTES]);
uint32_t server_prefix_kept_mode(
	const struct http_server *server, uint32_t session_slot,
	const uint32_t *token_ids, uint32_t token_count,
	const uint8_t image_identity[SERVER_IMAGE_IDENTITY_BYTES],
	uint32_t mode);
/* The same for a request that waits, with its images: a slot that holds its first images, or none of them, keeps the
 * tokens before the next one (chat_images_lineage), and no kept prefix ends inside an image. */
uint32_t server_prompt_kept(const struct http_server *server,
			    uint32_t session_slot,
			    const struct connection *connection, uint32_t mode);
uint32_t server_fork_destination(const struct http_server *server,
				 const struct connection *connection,
				 uint32_t proposed, double now);
bool server_fork_before(struct http_server *server, uint32_t destination,
			struct connection *connection);
bool server_fork_final(struct http_server *server, uint32_t destination,
		       const struct generation_event *event, double now);
/* server.c's: the next request tag no live command holds; whether a command is live. */
uint32_t server_next_tag(struct http_server *server);
bool server_commands_are_active(const struct http_server *server);
/* A request with its tokens joins the waiting ones, behind its user's others; with queue_overtakes ahead of those that
 * have QUEUE_OVERTAKE_TIMES its tokens to read or more (beyond the longest beginning a slot of the namespace holds),
 * each of which that many requests may pass, and none once its snapshot moves. */
void server_waiting_joined(struct http_server *server, uint32_t index);
/* The next FIFO head in round-robin order. With queue_pass_loads other named sessions may pass a load.
 * A completed successful snapshot prerequisite resumes its already-started turn before ordinary heads.
 * Poll-thread records must have valid bounds and bound identities. Returns waiting_count if none is eligible,
 * leaving user_out untouched; NULL arguments return MOST_WAITING. passed_index: the request that this round passes
 * over, as it waits for the elastic pool's room; NO_CONNECTION for none. First users: dispatch and deterministic
 * tests. */
uint32_t server_next_waiting(const struct http_server *server,
			     uint32_t passed_index, uint32_t *user_out);
/* server_sessions.c's (its top): the store opened at run and closed at its end; before a request takes a slot, a
 * save or a load it starts first (true: the request waits for it); a session command's final event taken (true:
 * it was one); the saves of an idle spell, and the deadline that ends it; every session saved at the end. Before the
 * elastic pool drops an idle slot's session (server.c's room_made): true while a save holds the store, this slot's
 * (started here when at least session_save_tokens of it are in no snapshot) or another's, so the request waits;
 * false when the slot may go (no store, too little unsaved, or its save ended; a failed one counts as saved). Once
 * the pool dropped it: whether the store keeps a snapshot of the slot's session for its next turn to load (spilled),
 * each such snapshot (every prefix of the session) marked so the next load of one counts once in the live
 * statistics' pool_spill_loads. */
MUST_CHECK result_status server_sessions_open(struct http_server *server);
/* What server_open checks of a session directory before the weights are read: it and the version's folder in it,
 * made where they are missing, are this user's alone to write; a line says so where they are not */
bool server_session_directory_ready(const char *session_directory);
void server_sessions_close(struct http_server *server);
bool server_session_before(struct http_server *server, uint32_t session_slot,
			   const uint32_t *token_ids, uint32_t token_count,
			   uint32_t kept);
bool server_session_before_images(
	struct http_server *server, uint32_t session_slot,
	const uint32_t *token_ids, uint32_t token_count, uint32_t kept,
	const uint8_t image_identity[SERVER_IMAGE_IDENTITY_BYTES]);
bool server_session_before_namespace(struct http_server *server,
				     uint32_t session_slot,
				     const struct connection *connection,
				     uint32_t kept);
/* Whether the request has to wait for another session's save, one at a time, before its slot's own can begin */
bool server_session_save_waits(const struct http_server *server,
			       uint32_t session_slot,
			       const struct connection *connection,
			       uint32_t kept);
/* The tokens the elastic pool needs room for before the request takes its slot: room_tokens, its prompt and its limit,
 * or those of the snapshot it loads first (snapshot_out; no snapshot: a number past every one), where they are more:
 * its session went on up to the kept lag past what the prompt shares with it. */
uint32_t server_session_load_room(const struct http_server *server,
				  const struct connection *connection,
				  uint32_t kept, uint32_t room_tokens,
				  uint32_t *snapshot_out);
/* A snapshot the pool has no room for, even alone: no prompt loads it before the next start. */
void server_session_set_aside(struct http_server *server, uint32_t snapshot);
bool server_session_saving_before_drop(struct http_server *server,
				       uint32_t session_slot);
bool server_session_spilled(struct http_server *server, uint32_t session_slot);
/* The save of a slot's shared beginning begins (the store free). */
bool server_session_prefix_saving(struct http_server *server,
				  uint32_t session_slot,
				  uint32_t whole_prompt_count);
/* server_prefix.c's, before a request with kept tokens in session_slot starts there. server_prefix_waits: a beginning
 * of its prompt (at least shared_prefix_tokens beyond the kept ones) is on its way for another request: it is to be
 * passed until that has been saved, before its slot saves or loads anything, a turn a save or a load granted too.
 * server_prefix_started: its first tokens, which prompts of its cache namespace begin with too, run first, in the steps
 * of its cold run, and are saved; it waits for that as for a snapshot (waiting_snapshot_slot). A request starts at most
 * one, and none where its slot keeps shared_prefix_tokens or more. */
bool server_prefix_waits(struct http_server *server,
			 struct connection *connection, uint32_t kept);
bool server_prefix_started(struct http_server *server, uint32_t session_slot,
			   struct connection *connection, uint32_t kept);
/* The beginning's final event, its slot's history taken: the command gives way to its save. */
void server_prefix_final(struct http_server *server, uint32_t session_slot,
			 const struct generation_event *event);
/* The elastic pool's questions server.c's dispatch asks (front_end_seam.h): with the checking hooks through
 * server_pool_calls, which holds the engine's two until a test sets its own (FAULT_POINT's pattern); without them
 * the engine's directly. */
#if CHECKING_HOOKS_ENABLED
struct server_pool_calls {
	enum engine_room (*room)(struct inference_engine *engine,
				 uint32_t session_slot, uint32_t token_count);
	bool (*covered)(struct inference_engine *engine, uint32_t session_slot,
			uint32_t token_count);
};
extern struct server_pool_calls server_pool_calls;
#define POOL_CALL(member, function) (server_pool_calls.member)
#else
#define POOL_CALL(member, function) (function)
#endif
/* A session command's final event from the engine: true, it has ended; false, its file's end is the folder's. */
bool server_session_final(struct http_server *server, uint32_t session_slot,
			  const struct generation_event *event);
/* Whether there is a store and its folder answers: else nothing is saved or loaded. */
bool server_sessions_answer(const struct http_server *server);
/* The descriptor to poll for the folder's answers (-1: none), what its thread is done with, and the time it has: past
 * description session_file_limit_ms without progress its commands end without it, and it is asked now and then. */
int server_sessions_descriptor(const struct http_server *server);
void server_sessions_polled(struct http_server *server, double now);
void server_sessions_watched(struct http_server *server, double now,
			     double *nearest);
/* server.c's: a session command is over, its slot free; the request that waits for it goes on, with is_prepared from
 * what it made. */
void server_command_ended(struct http_server *server, uint32_t session_slot,
			  bool is_prepared, double now);
void server_sessions_idle(struct http_server *server, double now,
			  double *nearest);
void server_sessions_kept_at_end(struct http_server *server,
				 int event_descriptor);

#endif
