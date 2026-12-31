/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * server.h: `anemone serve`, the HTTP front end over the engine (front_end_seam.h); what it answers is
 * chat_completions.h's.
 *
 * Contract:
 *   - HTTP/1.1 (1.0 taken too) on one listening socket of a numeric IPv4 or IPv6 address, one request a connection.
 *     GET /health (503 once the engine failed), GET /v1/models, GET /v1/anemone/stats, optional GET /metrics
 * (docs/METRICS.md),     GET /load, POST /v1/chat/completions and its /render; another path is 404,
 *     another method 405.
 *   - A head is CRLF lines of printable ASCII (a tab inside a value), at most SERVER_MOST_HEAD_BYTES (431) and
 *     SERVER_MOST_HEAD_FIELDS fields; HTTP/1.1 names its Host once; a POST has one Content-Length, at most
 *     CHAT_MOST_BODY_BYTES (413; 411 without one), or an HTTP/1.1 "Transfer-Encoding: chunked" alone, decoded as it
 *     arrives to the same cap (RFC 9112 7.1: CRLF lines, size lines of at most SERVER_MOST_HEAD_BYTES, extensions and
 *     trailer fields ignored; bad framing 400, above the cap 413); a GET none; another coding is 501, chunked with a
 *     Content-Length, twice or from HTTP/1.0 400; Expect is only
 *     100-continue (417), answered when the head is read, and ignored from HTTP/1.0 (RFC 9110 10.1.1), which gets no
 *     100. The head must be whole SERVER_HEAD_SECONDS after the connection, the body SERVER_READ_SECONDS after the
 *     head (408): a connection that sends nothing gives its place back soon. Output that makes no
 *     progress for SERVER_WRITE_SECONDS ends the connection, and so does output above
 *     CHAT_MOST_OUTPUT_BYTES. The connection limit is SERVER_CONNECTION_FACTOR times
 *     (engine slots + queue_depth), plus SERVER_CONNECTION_HEADROOM; further connections wait in the
 *     listening queue, as they do while the process has no descriptor or memory for one. The connection storage is
 *     sized from those counts when a run starts.
 *   - With a key file, every route but /health takes "Authorization: Bearer <key>", compared in constant time, else
 *     401 before any body is read. server_keys.h defines named keys and the single-line legacy fallback;
 *     a file that group or others may access is refused. Keys are never logged and are erased at close/reload;
 *     the credential a request carries is erased once compared, and all a connection received when it closes.
 *   - As many requests as the engine has session slots generate independently from position 0, one a slot;
 *     up to queue_depth more wait (1..SERVER_MOST_WAITING, default SERVER_DEFAULT_QUEUE_DEPTH),
 *     encoded, FIFO within each authenticated username and round-robin between usernames. A user may hold every
 *     active slot, but at most user_queue_depth waiting requests; 0 selects max(1, queue_depth / 2), and without a
 *     key file queue_depth: that mode has one username, "-", and no other to keep places for. Explicit
 *     user_queue_depth may be 1..queue_depth; choosing queue_depth waives the default reservation for another
 *     user, and queue_depth=1 cannot reserve a second place.
 *     One more, or one whose images would bring the waiting requests' past four times IMAGE_MAX_REQUEST_BYTES, is
 *     503 with Retry-After: decided from its head, before any body
 *     is read, and again once its body is encoded, should the queue have filled meanwhile. A prompt that leaves no
 *     token of the context free is 400. A client that closes or resets its connection ends its generation (a cancel
 *     at the next step) or leaves the queue; a client must not shut its side before the answer ends.
 *     After encoding, the received JSON and interim response buffers are freed. Each waiter retains only its
 *     connection/request record, one FIFO index and token_count uint32_t ids; token_count is less than context.
 *   - Request tokenization keeps one private cache entry per engine session slot of capacity, shared across
 *     connections by matching namespace and rendered text. Each holds at most CHAT_MOST_OUTPUT_BYTES of
 *     text, one
 *     context of token ids and tokenizer.h's bounded segment records. These caches retain no credentials, are
 *     freed at run's end, and give exactly full encoding's ids. KV reuse and usage.cached_tokens still depend
 *     on namespace equality and the engine session's history/reach/checkpoint checks. Namespace rebinding discards
 *     the old tokenizer entry. Cache allocation uses tokenizer_cache_memory.
 *   - cache_scope SESSION (zero/default) combines the authenticated username with every supplied recognized
 *     identity: body user, user_id, safety_identifier, prompt_cache_key, cache_salt, session_id and conversation_id;
 *     metadata session_id/sessionId, conversation_id/conversationId, prompt_cache_key, cache_key and user_id; stable
 *     session/project headers listed in server_cache.c. Missing, null and empty values add no identity.
 *     Decoded identity strings are exact UTF-8, at most 512 bytes each and 8192 bytes together with tags/user;
 *     invalid types/limits or repeated identity headers return 400. Unrelated metadata and request IDs are ignored.
 *     USER scopes only by username; GLOBAL explicitly permits cross-user/session content reuse. Identities grant
 *     no stored-response semantics or authorization and never appear in logs/stats. Anonymous access shares "-".
 *   - session_grace_seconds protects a recently finished namespace from eviction while another unprotected free
 *     slot exists. All protected slots still allow immediate dispatch; zero disables grace. Only idle slots are
 *     eligible. Explicit-session affinity breaks equal-prefix ties; content/reach/image validity remains required.
 *   - session_save_tokens (zero/default 1024), session_load_tokens (zero/default 256), and
 *     session_idle_save_seconds (zero/default 120) control the snapshot policy. A continuing prefix preserves its
 *     already-saved count. Snapshot files (v5) keep the complete namespace; files of older versions stay untouched.
 *   - GET /load is {"server_load": N}, the requests in flight (server_requests_in_flight), whatever --metrics says.
 *   - POST /v1/chat/completions/render (chat_render, default false: an unknown path) takes a chat request's body and
 *     answers {"token_ids":[...]}, the ids that request's prompt has when served: one function reads, renders and
 *     encodes for both. It never waits, starts no engine work and takes no slot, so a full queue does not refuse it;
 *     every other connection waits while it encodes. It does not use the tokenizer entries. A request with images is
 *     400: its ids are known only once the images are prepared.
 *   - POST /v1/responses is stateless: full plaintext input, instructions and function tools map to the same
 *     Chat renderer and native decoder; store:false is the only storage mode. previous_response_id and
 *     conversation restoration are refused. SSE uses Responses item/text/function events and a terminal
 *     completed, incomplete or failed event. Request identity uses the original body and session headers.
 *   - anthropic_messages (default false) admits the bounded /v1/messages text/client-tool adapter.
 *     docs/ANTHROPIC_MESSAGES.md defines versions, thinking refusals, authentication and local token usage.
 *     It shares Chat rendering/decoding and the same waiting/active ownership; it creates no second engine.
 *   - disable_prefix_reuse forces every request to prefill from zero, including shared BOS/role tokens.
 *     prefix_reuse_tokens: a slot's kept prefix shorter than this is read again with the prompt, so a few shared
 *     tokens (BOS and role) take the prompt's own plan and not the steps an earlier request read them in.
 *     A shorter one is still kept where the slot read it in a thin step's forms and the prompt's cold read would too
 *     (engine_thin_prefix: the kept tokens hold the cold read's bits; a short prompt sent again).
 *     Its zero default retains the existing policy. Combining it with a session directory is refused.
 *   - exact_prefix_reuse: 1 admits only same-length cold-provenance text histories, keeping prompt_count-1 tokens
 *     at a closed compressor group. 2 also admits resumable boundaries of that prompt's cold plan. Other prefixes
 *     run cold. THIN/BATCH rows must have invariant arithmetic across row counts (TP4 EXL3 column owners and short
 *     forms). Multiple slots require prefill_first or prefill_order so chunk rows cannot enter THIN steps.
 *     Images, prefill-only commands and session directories have no reuse under these policies.
 *   - session_fork additionally requires the engine producer's immutable prefix_cold_plan_qualified capability.
 *     Unknown, zero or unrecognized capability values refuse startup. This is not a user knob or a replacement
 *     for exact recipe qualification; it never changes the selected same-session prefix policy.
 *   - With a session directory, sessions outlive a restart and the slot another request takes: server_sessions.c
 *     saves a session before a request takes its slot, after an idle spell and at the end, and loads a snapshot into
 *     a slot first when it keeps more of a request than the slot does (front_end_seam.h's session commands).
 *     A directory whose disk makes no progress for session_file_limit_ms is left out, its requests computed, until
 *     a small file is written there again; a slow disk that moves is waited for.
 *   - An engine that failed ends the run: every open answer ends with its error, requests that wait, are being read
 *     or have their images prepared are 500, and server_run returns the engine's failure failed_linger_seconds after
 *     the last of them, at most SERVER_WRITE_SECONDS after the failure; meanwhile /health is 503 and a new chat 500,
 *     before its body.
 *   - server_run returns when the stop descriptor polls readable, or with the status of a failure of the
 *     engine (also one that a stop met), its queue or the listening socket. Before return, the listening socket closes,
 *     a stream that is not whole ends in an error's event, requests without an answer are 503, and what the sockets
 *     take of it goes out within SERVER_LINGER_SECONDS; every connection closes and all active commands are
 *     cancelled, with every final event waited for up to SERVER_WRITE_SECONDS; past that an error line says so and
 *     its prompt's ids stay allocated, as the engine may still read them. Fault point: server_memory.
 */
#ifndef SERVER_H
#define SERVER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "engine/server/api/chat_completions.h"
#include "engine/runtime/scheduler/front_end_seam.h"
#include "engine/runtime/scheduler/scheduler_stats.h"
#include "common/status.h"
#include "server_keys.h"
#include "engine/input/tokenizer/tokenizer.h"

#define SERVER_STORAGE_REPLICA_INFO_BYTES (2u << 20u)
#define SERVER_DEFAULT_ADDRESS "127.0.0.1"
#define SERVER_DEFAULT_PORT 8321u
#define SERVER_MOST_PORT 65535u
#define SERVER_USER_QUEUE_FRACTION 2u
#define SERVER_PASS_LOADS \
	1u /* let independent named sessions pass a pending load */
#define SERVER_MOST_WAITING 64u
#define SERVER_DEFAULT_QUEUE_DEPTH \
	SERVER_MOST_WAITING /* a waiting request holds host memory alone */
#define SERVER_CONNECTION_FACTOR 2u
#define SERVER_CONNECTION_HEADROOM 8u
#define SERVER_MOST_HEAD_BYTES 16384u
#define SERVER_MOST_HEAD_FIELDS 64u
#define SERVER_HEAD_SECONDS \
	30.0 /* a connection's head, before its key is known */
#define SERVER_READ_SECONDS \
	600.0 /* a request's body: a million-token history through a slow uplink */
#define SERVER_WRITE_SECONDS 30.0
#define SERVER_KEEP_ALIVE_SECONDS \
	15.0 /* a stream without a piece this long gets an event comment */
#define SERVER_KEEP_ALIVE ": keep-alive\n\n"
#define SERVER_LINGER_SECONDS \
	2.0 /* reading after a response, so that it is not reset */
#define SERVER_SESSION_DIRECTORY_MIB \
	262144u /* the most a session directory's snapshots take by default (256 GiB; --session_directory_mib) */
#define SERVER_DEFAULT_SAVE_TOKENS 1024u
#define SERVER_DEFAULT_LOAD_TOKENS 256u
#define SERVER_DEFAULT_IDLE_SAVE_SECONDS 120u
#define SERVER_MOST_GRACE_SECONDS 3600u
#define SERVER_MOST_IDLE_SAVE_SECONDS 86400u

enum server_cache_scope {
	SERVER_CACHE_SESSION,
	SERVER_CACHE_USER,
	SERVER_CACHE_GLOBAL,
	SERVER_CACHE_SCOPES
};

/* A request head, as server_head_read finds it. */
struct server_head {
	uint64_t body_byte_count; /* Content-Length's, or a chunked body's bytes decoded so far */
	size_t head_byte_count; /* through the empty line */
	size_t key_begin,
		key_end; /* the bearer credential among the head's bytes; equal: none */
	uint32_t route; /* enum chat_route, once nothing refuses it */
	uint32_t refusal; /* 0, or the status that answers the request */
	uint32_t chunk_left; /* a chunked body's: its size line's value, then the chunk's bytes still to come */
	uint16_t chunk_line_bytes; /* the current size line's, or the trailer section's */
	uint8_t chunk_phase; /* server_head.c's enum chunk_phase */
	bool is_chunked;
	bool expects_continue;
	bool metrics_protocol_error; /* metrics-only field framing failure; false when disabled */
	bool messages_legacy_sampling;
};

#define SERVER_PREFIX_LEGACY 0u
#define SERVER_PREFIX_REPEAT 1u
#define SERVER_PREFIX_COLD_PLAN 2u

struct server_options {
	bool image_allow_private;
	bool image_download_off; /* --image_download=0: HTTP(S) image URLs refused, as v0.0.11-beta did */
	uint32_t image_tokens; /* one image's most prompt tokens; 0: the model's */
	bool image_whole; /* --image_prefix=0: a prompt keeps a prefix with all its images or none */
	bool anthropic_messages; /* default-off bounded POST /v1/messages adapter */
	bool chat_render; /* default-off POST /v1/chat/completions/render: every stream waits while one encodes */
	const char *
		storage_replica_info; /* immutable startup snapshot; NULL/0: none */
	size_t storage_replica_info_bytes;
	const char *bind_address;
	const char *key_file; /* NULL: no key is asked for */
	const char *
		stats_users; /* NULL: every valid user; else comma-separated valid usernames, requires key_file */
	const char *
		model_alias; /* NULL: none; else other names requests may give the model, separated by commas */
	const char *
		session_directory; /* NULL: no snapshots; else where sessions are kept (server_sessions.c) */
	uint64_t session_directory_bytes; /* the most its snapshots take */
	struct chat_request
		defaults; /* max_tokens, seed and is_seeded, temperature, top_p, effort */
	uint32_t port;
	uint32_t queue_depth; /* 0 selects the default; otherwise 1..SERVER_MOST_WAITING */
	uint32_t user_queue_depth; /* 0 selects max(1, queue_depth / USER_QUEUE_FRACTION), queue_depth without a
				    * key_file; otherwise 1..queue_depth */
	uint32_t queue_pass_loads; /* 1: independent named sessions may pass a snapshot load */
	uint32_t queue_overtakes; /* how many shorter requests of its user may pass a waiting one; 0: none */
	uint32_t live_stats_interval_ms; /* 0: printing off; else 100..60000; counters and endpoint always available */
	bool metrics; /* default off; GET /metrics follows stats auth/ACL, anonymous without key_file */
	bool live_stats_json;
	bool live_stats_table;
	const char
		*card_order; /* NULL: unspecified; immutable startup metadata */
	const char *placement; /* NULL: unspecified; immutable startup metadata */
	bool disable_prefix_reuse; /* zero retains reuse; true forces cold GPU prompts and refuses snapshots */
	uint32_t prefix_reuse_tokens; /* zero: any kept prefix; else a shorter one is read again with the prompt */
	uint32_t exact_prefix_reuse; /* 0 legacy, 1 final-row repeat, 2 compatible cold boundary; no snapshots */
	uint32_t session_fork; /* 0 retains strict namespaces; 1 permits exact independent same-owner slot copies */
	uint32_t cache_scope; /* zero: authenticated user plus supplied session/cache identities */
	uint32_t session_grace_seconds; /* zero disables free-slot affinity protection; at most MOST_GRACE_SECONDS */
	uint32_t session_save_tokens; /* zero selects DEFAULT_SAVE_TOKENS; otherwise the minimum unsaved tokens */
	uint32_t session_load_tokens; /* zero selects DEFAULT_LOAD_TOKENS; otherwise minimum reusable-token gain */
	uint32_t shared_prefix_tokens; /* the least tokens prompts share that run once and are saved; 0: never */
	uint32_t session_idle_save_seconds; /* zero selects DEFAULT_IDLE_SAVE_SECONDS */
	double failed_linger_seconds; /* how long a server whose engine failed answers on behind its last open answer;
				       * zero selects SERVER_LINGER_SECONDS */
	/* the token an image's positions take in the prompt, and the model's image processor (its encoder's; NULL:
	 * none, and so on an engine whose image_math_identity is 0: a request's images are refused) */
	uint32_t image_token_id;
	const struct image_processor *image_processor;
};

struct http_server;

/* Binds, listens and reads the key file. A NULL argument, an address that is not numeric, a port of 0 or above
 * SERVER_MOST_PORT, a queue_depth above SERVER_MOST_WAITING, user_queue_depth above the effective
 * queue_depth, a cold/exact prefix policy combined with a session directory, and a key file the rules above refuse
 * are STATUS_INVALID_ARGUMENT, a socket the
 * system refuses STATUS_INPUT_OUTPUT_ERROR (one error line each, never the key). */
MUST_CHECK result_status server_open(const struct server_options *options,
				     struct http_server **server_out);
/* Set only before server_run, from an immutable bounded startup snapshot; no copy or scrape-time allocation. */
MUST_CHECK result_status server_storage_info(struct http_server *server,
					     const char *text, size_t bytes);
void server_close(struct http_server *server); /* accepts NULL */
/* The engine's description gives the model's name and context. The nonblocking stop descriptor carries signal bytes:
 * SIGHUP reloads keys transactionally; any other byte/EOF stops. The caller (serve, cli_serve.c) installs the
 * signal handlers: SIGINT, SIGTERM and SIGHUP write their number into it. At most 64 distinct usernames are retained
 * over this server's lifetime, including removed users' totals; a reload exceeding that bound fails with the old set
 * intact. Requests retain their authenticated username. Exact prefix modes refuse multiple slots without prefill_first
 * or prefill_order, and refuse PREFILL_ORDER_SHORT_ROWS until its cold-plan reuse is qualified (INVALID_ARGUMENT). */
MUST_CHECK result_status server_run(struct http_server *server,
				    struct inference_engine *engine,
				    const struct text_tokenizer *tokenizer,
				    int stop_descriptor);

/* For the tests. head_read: false while the bytes may be the beginning of a head; true once it is whole or can never
 * be, head_out then saying what it is. */
bool server_head_read(const char *bytes, size_t byte_count,
		      struct server_head *head_out);
/* A chunked body as it arrives: count bytes at raw (at or after body + body_byte_count in the same buffer, or
 * elsewhere), their data moved down to body + body_byte_count. 0 while the body is not whole or once it is (bytes
 * after its end are ignored), else the refusal: 400 for bad framing, 413 above most_bytes. */
uint32_t server_chunked_read(struct server_head *head, char *body,
			     const char *raw, size_t count,
			     uint64_t most_bytes);
/* Whether the body is whole: received bytes after the head of a Content-Length, a chunked body's last chunk read */
bool server_body_whole(const struct server_head *head, size_t received);
/* The same parser with optional paths: /metrics, /v1/messages and /v1/chat/completions/render; false leaves one an
 * ordinary unknown path. The two shorter forms know no /v1/messages and always know the render. */
bool server_head_read_options(const char *bytes, size_t byte_count,
			      bool metrics_enabled, bool messages_enabled,
			      bool render_enabled,
			      struct server_head *head_out);
bool server_head_read_metrics(const char *bytes, size_t byte_count,
			      bool metrics_enabled,
			      struct server_head *head_out);

/* Stats client: reads one selected bearer key, with the legacy private regular-file checks and grammar.
 * NULL inputs: INVALID_ARGUMENT; no output changes on failure. For server multi-user files use keys_read. */
MUST_CHECK result_status server_key_read(const char *path, char *key,
					 size_t *key_byte_count_out);

#endif
