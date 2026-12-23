/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* SOURCE ONLY: the session store's records (server_sessions.c), which its folder's thread (server_folder.c) and the
 * quality case snapshot_paths read too, and that case's seam, FAULT_POINT's pattern (hooks.h). With the checking
 * hooks, server_sessions.c reaches the filesystem's status calls and the engine's session commands through
 * server_sessions_calls, which holds the real four until a case sets its own, and the three functions declared there
 * have external linkage; without the hooks every call is the direct one and the three are static. */
#ifndef SERVER_SESSIONS_H
#define SERVER_SESSIONS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>

#include "common/hooks.h"
#include "engine/runtime/scheduler/front_end_seam.h"
#include "server_internal.h"

#define MOST_SNAPSHOTS 64u
#define NAME_CAPACITY 64u
#define PATH_CAPACITY 4096u
#define SNAPSHOT_MAGIC "anemone snapshot"
#define SNAPSHOT_MAGIC_BYTES 16u
#define SNAPSHOT_VERSION 5u
#define SNAPSHOT_SUBDIRECTORY "v5"
#define SNAPSHOT_SUFFIX ".snapshot"
#define PARTIAL_SUFFIX ".partial"
#define DIRECTORY_MODE 0700
#define FILE_MODE 0600

struct snapshot_head {
	char magic[SNAPSHOT_MAGIC_BYTES];
	uint64_t identity;
	uint64_t payload_bytes; /* 0 until the payload is whole */
	uint64_t digest; /* with payload_bytes: of this head, the digest itself 0, and of the tokens behind it */
	uint32_t version;
	uint32_t token_count;
	uint32_t reach_count; /* the saving slot's (front_end_seam.h) */
	uint32_t decoder_from; /* may exceed token_count after a cancelled FRONT prefill */
	uint8_t image_identity[SERVER_IMAGE_IDENTITY_BYTES];
	struct cache_namespace cache_namespace;
};

struct snapshot {
	char name[NAME_CAPACITY]; /* in the directory */
	uint32_t *token_ids;
	uint32_t token_count, reach_count, decoder_from;
	uint64_t file_bytes;
	uint64_t last_used;
	struct timespec saved_at; /* its file's, if the start found it */
	uint8_t image_identity[SERVER_IMAGE_IDENTITY_BYTES];
	struct cache_namespace cache_namespace;
	bool is_set_aside; /* its load failed, its file may be good: this server loads it no more */
	bool is_needed; /* a waiting request's to load (least_needed) */
	/* the snapshot of a longer session that goes on from this one's tokens ("" for none), and whether sessions
	 * that differ behind them do (least_needed) */
	char continued_by[NAME_CAPACITY];
	bool is_branched;
	bool spilled; /* holds a prefix of a session the elastic pool took back, until a load of that session's
		       * (server_session_spilled) */
};

struct session_store {
	char directory[PATH_CAPACITY];
	struct session_folder *folder; /* the thread every call into it is made by once the server runs */
	uint64_t identity, byte_budget, uses;
	uint32_t context_limit, snapshot_count;
	uint32_t kept_granule,
		kept_lag; /* the server's (struct engine_model_numbers, the engine's) */
	struct snapshot snapshots[MOST_SNAPSHOTS];
	/* files of the folder this server could not read at its start (system_refused): counted in the byte budget,
	 * the first to go past it */
	char unread[MOST_SNAPSHOTS][NAME_CAPACITY + sizeof(SNAPSHOT_SUFFIX)];
	uint64_t unread_bytes[MOST_SNAPSHOTS];
	uint32_t unread_count;
	const struct folder_work *saving; /* the file of the save on its way; NULL: none */
	bool saving_spill; /* the save runs before the elastic pool's drop (server_session_saving_before_drop) */
	/* The folder does not answer: nothing is saved or loaded until a probe comes back (server_sessions_watched) */
	bool is_out, is_probed;
	double out_since, probe_at, probe_wait;
	uint32_t unanswered_saves; /* in a row, for the end's (server_sessions_kept_at_end) */
};

uint64_t snapshot_head_digest(const struct snapshot_head *head,
			      const uint32_t *token_ids);
bool bytes_moved(int descriptor, void *bytes, size_t byte_count, off_t offset,
		 bool is_write);
/* Whether an open file is the one of file_bytes whose head is expected, but for the digest: head_out's */
bool snapshot_matches(int descriptor, const struct snapshot_head *expected,
		      uint64_t file_bytes, struct snapshot_head *head_out);

#if CHECKING_HOOKS_ENABLED
struct server_sessions_calls {
	int (*path_status)(const char *path, struct stat *status);
	int (*descriptor_status)(int descriptor, struct stat *status);
	MUST_CHECK result_status (*session)(struct inference_engine *engine,
					    const struct session_command *command);
	MUST_CHECK result_status (*session_state)(struct inference_engine *engine,
						  uint32_t session_slot,
						  struct session_state *state_out);
};
extern struct server_sessions_calls server_sessions_calls;
#define SESSIONS_CALL(member, function) (server_sessions_calls.member)
#define SESSIONS_STATIC
bool path_of(const struct session_store *store, const char *name,
	     const char *suffix, char path[PATH_CAPACITY]);
void snapshot_read(struct session_store *store, const char *file_name);
bool session_started(struct http_server *server, uint32_t session_slot,
		     uint32_t operation, uint32_t snapshot);
#else
#define SESSIONS_CALL(member, function) function
#define SESSIONS_STATIC static
#endif

#endif
