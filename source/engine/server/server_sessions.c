/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * server_sessions.c: the server's snapshots of sessions in a directory, so that a session outlives a restart or the
 * slot another session takes (front_end_seam.h's session commands; step.h's snapshots). A snapshot file holds a head
 * (the identity it fits, its token count, reach and decoder boundary, its payload's bytes), its tokens and the engine's
 * payload; it is written as <name>.partial and renamed once whole. The head states a digest of itself and the tokens,
 * the engine puts the payload's behind it (scheduler_sessions.c): a file of other bytes than were saved is a miss, its
 * tokens computed again. So nothing waits for the disk: the kernel writes the files behind from its page cache, which
 * also serves the next load, and a file that a power cut left torn is found by its digests. The identity names the
 * weights (the pack's digest, or an EXL3 map's), the arithmetic and the tokenizer's tables;
 * <directory>/<version>/<identity> holds its snapshots alone, with their own budget. At run the store reads the head
 * and tokens of every snapshot there; what another version or identity saved, there or elsewhere, is neither read,
 * changed nor deleted.
 * After the start one thread makes every call into the folder (server_folder.h) and the engine's threads move the
 * payload, so a disk holds up neither the connections nor the other sessions. A folder that makes no progress for
 * session_file_limit_ms is out: the requests that waited for it compute their tokens, nothing is saved or loaded, and
 * a small probe file, tried again after ever longer waits up to MOST_PROBE_SECONDS, brings it back once it answers.
 * The policy, one session command at a time:
 *   - before a request takes a slot whose session it would lose (it keeps less than the model's kept lag behind
 *     what the slot ran), that session is saved if at least session_save_tokens of it are in no snapshot;
 *   - a snapshot that keeps session_load_tokens more of the request than its slot does is loaded into the slot first;
 *   - after session_idle_save_seconds with no command, unsaved sessions are saved one by one; at the end, all of them,
 *     unless the folder leaves END_UNANSWERED_MOST saves in a row, or the probe behind one, without an answer.
 * A new snapshot supersedes those whose reusable prefixes it covers entirely; beyond the byte budget, or with
 * MOST_SNAPSHOTS in the index, others go in least_needed's order. A load whose bytes
 * are not those saved removes its snapshot; after any other failure the file stays for the next server: this one loads
 * it no more, but counts it in the budget and lets a save replace it. A failed save counts the session as saved, prints
 * one line and is counted (snapshot_saves_failed). So neither is tried again and again.
 */
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <poll.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "common/hooks.h"
#include "engine/formats/digest/stream_digest.h"
#include "engine/input/image/request_images.h"
#include "server_folder.h"
#include "server_internal.h"
#include "server_sessions.h"

#define OK STATUS_OK
#define END_SAVE_SECONDS 600.0                      /* every session saved at the end, at most */
#define HASH_OFFSET 0xCBF29CE484222325ull           /* FNV-1a, 64 bits */
#define HASH_PRIME 0x100000001B3ull
#define MILLISECONDS_PER_SECOND 1000.0
#define PROBE_NAME "probe"
#define PROBE_SECONDS 1.0 /* before a folder that did not answer is asked again, twice as long each time in a row */
#define MOST_PROBE_SECONDS 64.0
#define PROBE_WAIT_GROWTH 2.0
#define END_UNANSWERED_MOST 3u /* saves in a row that end the end's */

enum spare_rank {
	SPARE_NEEDED,
	SPARE_NONE,
	SPARE_CONTINUED,
	SPARE_SET_ASIDE
}; /* least_needed */

static uint64_t hash_of(uint64_t hash, const void *bytes, size_t byte_count)
{
    for (size_t index = 0; index < byte_count; index++) {
        hash = (hash ^ ((const unsigned char *)bytes)[index]) * HASH_PRIME;
    }
    return hash;
}

uint64_t snapshot_head_digest(const struct snapshot_head *head,
			      const uint32_t *token_ids)
{
	unsigned char bytes[sizeof(*head)];
	memcpy(bytes, head, sizeof(bytes));
	memset(bytes + offsetof(struct snapshot_head, digest), 0,
	       sizeof(head->digest));
	return stream_digest_of_piece(bytes, sizeof(bytes), 0) +
	       stream_digest_of_piece(token_ids,
				      (uint64_t)head->token_count *
					      sizeof(*token_ids),
				      sizeof(bytes));
}

SESSIONS_STATIC bool path_of(const struct session_store *store, const char *name, const char *suffix,
			     char path[PATH_CAPACITY])
{
    const int length = snprintf(path, PATH_CAPACITY, "%s/%s%s", store->directory, name, suffix);
    return length > 0 && (size_t)length < PATH_CAPACITY;
}

/* Whole reads and writes at an offset of a file; false for less. */
bool bytes_moved(int descriptor, void *bytes, size_t byte_count, off_t offset, bool is_write)
{
    while (byte_count != 0) {
        const ssize_t moved = is_write ? pwrite(descriptor, bytes, byte_count, offset)
                                       : pread(descriptor, bytes, byte_count, offset);
        if (moved <= 0 && !(moved < 0 && errno == EINTR)) {
            return false;
        }
        bytes = (unsigned char *)bytes + (moved > 0 ? moved : 0);
        byte_count -= moved > 0 ? (size_t)moved : 0;
        offset += moved > 0 ? moved : 0;
    }
    return true;
}

/* The tokens a request keeps of a session of these tokens and reach, as prefix_kept_any keeps of a slot that ran them
 * (server.c): the same cuts, or a turn would load a snapshot again for tokens its slot does not count as kept. */
static uint32_t snapshot_kept(const struct session_store *store,
			      const uint32_t *held, uint32_t held_count,
			      uint32_t reach_count, const uint32_t *token_ids,
			      uint32_t token_count,
			      const struct chat_images *images)
{
    const uint32_t most = held_count < token_count ? held_count : token_count;
    uint32_t common = 0;
    while (common < most && held[common] == token_ids[common]) {
        common++;
    }
    uint32_t kept = common < token_count ? common : token_count - 1u;
    kept &= ~(store->kept_granule - 1u); /* a power of two */
    kept = chat_images_cut(images, kept, store->kept_granule);
    return reach_count - kept <= store->kept_lag ? kept : 0u;
}

/* After a call or a whole read that failed, errno 0 before it: the system refused it (no memory, no descriptor, a
 * drive's or a network folder's error), so the file's bytes are not known to be wrong. */
static bool system_refused(void)
{
	return errno != 0 && errno != EINTR;
}

static void snapshot_forgotten(struct session_store *store, uint32_t index)
{
    free(store->snapshots[index].token_ids);
    store->snapshots[index] = store->snapshots[--store->snapshot_count];
}

bool server_sessions_answer(const struct http_server *server)
{
	return server->store != NULL && !server->store->is_out;
}

/* A piece of the folder's work on one of its files; NULL: no memory, or no such path. */
static struct folder_work *work_made(const struct session_store *store,
				     enum folder_step step, const char *name,
				     const char *suffix)
{
	struct folder_work *const work = calloc(1, sizeof(*work));
	if (work == NULL || !path_of(store, name, suffix, work->path)) {
		free(work);
		return NULL;
	}
	work->step = step;
	work->descriptor = -1;
	return work;
}

/* Behind the work given before; without memory the file stays, and the next start counts it. */
static void file_removed(const struct session_store *store, const char *name,
			 const char *suffix)
{
	struct folder_work *const work =
		work_made(store, FOLDER_REMOVED, name, suffix);
	if (work != NULL)
		folder_given(store->folder, work);
}

static void snapshot_removed(struct session_store *store, uint32_t index)
{
	file_removed(store, store->snapshots[index].name, SNAPSHOT_SUFFIX);
	snapshot_forgotten(store, index);
}

/* A load of loaded, a snapshot of a session the elastic pool took back: the marks of that session's snapshots go
 * (server_session_spilled marks each of its prefixes; one load counts the spill back): every marked snapshot of
 * loaded's namespace whose tokens agree with loaded's over the shorter of the two, the earlier ones' fewer pictures
 * included. */
static void spill_lineage_cleared(struct session_store *store, uint32_t loaded)
{
	const struct snapshot *const own = &store->snapshots[loaded];
	for (uint32_t index = 0; index < store->snapshot_count; index++) {
		struct snapshot *const other = &store->snapshots[index];
		const uint32_t shared = other->token_count < own->token_count ?
						other->token_count :
						own->token_count;
		other->spilled =
			other->spilled &&
			!(server_cache_namespace_equal(&other->cache_namespace,
						       &own->cache_namespace) &&
			  memcmp(other->token_ids, own->token_ids,
				 (size_t)shared * sizeof(uint32_t)) == 0);
	}
}

/* A snapshot file's head and tokens, if it fits the store and is whole. A file read and found broken goes; one whose
 * head names another version or identity stays, as do a whole one of a longer context than this server's and one that
 * could not be read now (system_refused), which the budget counts. */
SESSIONS_STATIC void snapshot_read(struct session_store *store, const char *file_name)
{
    char path[PATH_CAPACITY];
    struct snapshot_head head = { 0 };
    struct stat status;
    const size_t name_length = strlen(file_name) - strlen(SNAPSHOT_SUFFIX);
    struct snapshot *const snapshot = &store->snapshots[store->snapshot_count];
    if (name_length >= NAME_CAPACITY ||
	store->snapshot_count == MOST_SNAPSHOTS ||
	snprintf(path, sizeof(path), "%s/%s", store->directory, file_name) >=
		(int)sizeof(path)) {
	    return;
    }
    const int descriptor =
	    open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW);
    bool is_unread = descriptor < 0 &&
		     errno != ELOOP; /* no symbolic link is a server's file */
    errno = 0;
    const bool has_head =
	    descriptor >= 0 && SESSIONS_CALL(descriptor_status, fstat)(descriptor, &status) == 0 &&
	    S_ISREG(status.st_mode) &&
	    bytes_moved(descriptor, &head, sizeof(head), 0, false);
    const bool is_foreign =
	    has_head &&
	    memcmp(head.magic, SNAPSHOT_MAGIC, SNAPSHOT_MAGIC_BYTES) == 0 &&
	    (head.version != SNAPSHOT_VERSION ||
	     head.identity != store->identity);
    /* uint32 token_count times four plus this fixed header fits uint64_t.
     * Compare the hostile payload by subtraction before allocating tokens. */
    const uint64_t front_bytes =
	    sizeof(head) + (uint64_t)head.token_count * sizeof(uint32_t);
    bool fits = has_head &&
		memcmp(head.magic, SNAPSHOT_MAGIC, SNAPSHOT_MAGIC_BYTES) == 0 &&
		head.version == SNAPSHOT_VERSION &&
		head.identity == store->identity && head.token_count != 0 &&
		head.token_count <= head.reach_count &&
		head.cache_namespace.byte_count != 0 &&
		head.cache_namespace.byte_count <=
			SERVER_CACHE_NAMESPACE_BYTES &&
		head.cache_namespace.has_session <= 1 &&
		head.cache_namespace.bytes[0] < SERVER_CACHE_SCOPES &&
		head.payload_bytes != 0 && status.st_size > 0 &&
		(uint64_t)status.st_size > front_bytes &&
		head.payload_bytes == (uint64_t)status.st_size - front_bytes;
    uint32_t *const token_ids =
	    fits ? malloc((size_t)head.token_count * sizeof(uint32_t)) : NULL;
    is_unread = is_unread || (fits && token_ids == NULL);
    fits = token_ids != NULL &&
	   bytes_moved(descriptor, token_ids,
		       (size_t)head.token_count * sizeof(uint32_t),
		       sizeof(head), false) &&
	   head.digest == snapshot_head_digest(&head, token_ids);
    is_unread = is_unread || (!fits && system_refused());
    if (descriptor >= 0) {
        (void)close(descriptor);
    }
    const bool is_longer = fits && (head.reach_count > store->context_limit ||
				    head.decoder_from > store->context_limit);
    if (!fits || is_longer) {
	    free(token_ids);
	    if (!is_foreign && !is_unread && !is_longer) {
		    (void)unlink(path);
	    }
	    struct stat unread;
	    if (is_unread && !is_foreign && !is_longer && store->unread_count < MOST_SNAPSHOTS &&
		SESSIONS_CALL(path_status, lstat)(path, &unread) == 0 && S_ISREG(unread.st_mode)) {
		    memcpy(store->unread[store->unread_count], file_name, name_length + strlen(SNAPSHOT_SUFFIX) + 1u);
		    store->unread_bytes[store->unread_count++] = (uint64_t)unread.st_size;
	    }
	    return;
    }
    *snapshot = (struct snapshot){ .token_ids = token_ids,
				   .token_count = head.token_count,
				   .reach_count = head.reach_count,
				   .file_bytes = (uint64_t)status.st_size,
				   .decoder_from = head.decoder_from,
				   .saved_at = status.st_mtim };
    memcpy(snapshot->image_identity, head.image_identity, sizeof(snapshot->image_identity));
    snapshot->cache_namespace = head.cache_namespace;
    memcpy(snapshot->name, file_name, name_length);
    store->snapshot_count++;
}

/* The older file first, of files of one time the first by name */
static int saved_order(const void *one, const void *other)
{
	const struct snapshot *const first = one, *const second = other;
	const struct timespec at = first->saved_at, then = second->saved_at;
	return at.tv_sec != then.tv_sec ? (at.tv_sec < then.tv_sec ? -1 : 1) :
	       at.tv_nsec != then.tv_nsec ?
					  (at.tv_nsec < then.tv_nsec ? -1 : 1) :
					  strcmp(first->name, second->name);
}

/* The snapshots the start found count as used when they were saved: the directory lists them in no order. */
static void uses_begun(struct session_store *store)
{
	qsort(store->snapshots, store->snapshot_count,
	      sizeof(*store->snapshots), saved_order);
	for (uint32_t index = 0; index < store->snapshot_count; index++)
		store->snapshots[index].last_used = ++store->uses;
}

/* Only the effective owner may replace entries in a session directory. */
static bool private_directory(const char *path)
{
	struct stat status;
	return (mkdir(path, DIRECTORY_MODE) == 0 || errno == EEXIST) &&
	       SESSIONS_CALL(path_status, lstat)(path, &status) == 0 && S_ISDIR(status.st_mode) &&
	       status.st_uid == geteuid() &&
	       (status.st_mode & (S_IWGRP | S_IWOTH)) == 0;
}

/* <session directory>/<version>, both made where they are missing */
static bool version_directory(char version[PATH_CAPACITY],
			      const char *session_directory)
{
	return snprintf(version, PATH_CAPACITY, "%s/%s", session_directory,
			SNAPSHOT_SUBDIRECTORY) < (int)PATH_CAPACITY &&
	       private_directory(session_directory) &&
	       private_directory(version);
}

/* The store's own directory, <session directory>/<version>/<identity>, made where it is missing */
static bool identity_directory(struct session_store *store,
			       const char *session_directory)
{
	char version[PATH_CAPACITY];
	return version_directory(version, session_directory) &&
	       snprintf(store->directory, sizeof(store->directory),
			"%s/%016" PRIx64, version,
			store->identity) < (int)sizeof(store->directory) &&
	       private_directory(store->directory);
}

static void directory_refused(const char *session_directory)
{
	(void)fprintf(
		stderr,
		"refused: --session_directory=%s: it and the server's folders in it must be directories of "
		"this user's that nobody else can write (chmod go-w)\n",
		session_directory);
}

bool server_session_directory_ready(const char *session_directory)
{
	char version[PATH_CAPACITY];
	const bool is_ready = version_directory(version, session_directory);
	if (!is_ready)
		directory_refused(session_directory);
	return is_ready;
}

result_status server_sessions_open(struct http_server *server)
{
	if (server->session_directory == NULL) {
		return OK;
	}
	if (server->description.weights_digest == 0) {
		(void)fprintf(
			stderr,
			"refused: --session_directory=%s: the weights' digest is not known, so a saved session could "
			"not name the weights that made it\n",
			server->session_directory);
		return STATUS_UNSUPPORTED;
	}
	struct session_store *const store = calloc(1, sizeof(*store));
	if (store == NULL) {
		return STATUS_OUT_OF_MEMORY;
	}
	store->identity = hash_of(
		hash_of(server->description.snapshot_identity ^ HASH_OFFSET,
			&server->description.weights_digest,
			sizeof(server->description.weights_digest)),
		server->description.front_end_tables,
		server->description.front_end_table_byte_count);
	DIR *const directory =
		identity_directory(store, server->session_directory) ?
			opendir(store->directory) :
			NULL;
	if (directory == NULL) {
		directory_refused(server->session_directory);
		free(store);
		return STATUS_INPUT_OUTPUT_ERROR;
	}
	store->byte_budget = server->session_directory_bytes;
	store->context_limit = server->description.context_token_limit;
	store->kept_granule = server->model.kept_granule;
	store->kept_lag = server->model.kept_lag;
	for (const struct dirent *entry = readdir(directory); entry != NULL;
	     entry = readdir(directory)) {
		const size_t length = strlen(entry->d_name);
		char path[PATH_CAPACITY];
		if (length > strlen(SNAPSHOT_SUFFIX) &&
		    strcmp(entry->d_name + length - strlen(SNAPSHOT_SUFFIX),
			   SNAPSHOT_SUFFIX) == 0) {
			snapshot_read(store, entry->d_name);
		} else if (length > strlen(PARTIAL_SUFFIX) &&
			   strcmp(entry->d_name + length -
					  strlen(PARTIAL_SUFFIX),
				  PARTIAL_SUFFIX) == 0 &&
			   snprintf(path, sizeof(path), "%s/%s",
				    store->directory,
				    entry->d_name) < (int)sizeof(path)) {
			(void)unlink(path); /* a save that never ended */
		}
	}
	(void)closedir(directory);
	uses_begun(store);
	server->store = store;
	store->probe_wait = PROBE_SECONDS;
	store->folder = folder_opened();
	if (store->folder == NULL) {
		server_sessions_close(server);
		return STATUS_OUT_OF_MEMORY;
	}
	(void)fprintf(stderr, "server: sessions in %s: %" PRIu32 " saved\n",
		      store->directory, store->snapshot_count);
	/* a store without it serves too: the first file then takes the time beside the first tokens */
	if (engine_session_files_ready(server->engine) != OK)
		LOG_WARNING_ENTRY(
			"server: the first session file makes its own staging memory");
	return OK;
}

/* How long the folder may go without progress before it counts as not answering: the engine's limit for a move */
static double folder_limit(const struct http_server *server)
{
	const uint32_t limit_ms = server->description.session_file_limit_ms;
	return (limit_ms != 0 ? limit_ms : SESSION_FILE_LIMIT_MS) /
	       MILLISECONDS_PER_SECOND;
}

void server_sessions_close(struct http_server *server)
{
    struct session_store *const store = server->store;
    if (store != NULL) {
	    folder_closed(store->folder, folder_limit(server));
    }
    for (uint32_t index = 0; store != NULL && index < store->snapshot_count; index++) {
        free(store->snapshots[index].token_ids);
    }
    free(store);
    server->store = NULL;
}

bool snapshot_matches(int descriptor, const struct snapshot_head *expected,
		      uint64_t file_bytes, struct snapshot_head *head_out)
{
	struct stat status;
	const struct snapshot_head *const head = head_out;
	return SESSIONS_CALL(descriptor_status, fstat)(descriptor, &status) ==
		       0 &&
	       S_ISREG(status.st_mode) &&
	       (uint64_t)status.st_size == file_bytes &&
	       expected->payload_bytes < file_bytes &&
	       bytes_moved(descriptor, head_out, sizeof(*head_out), 0, false) &&
	       memcmp(head->magic, SNAPSHOT_MAGIC, SNAPSHOT_MAGIC_BYTES) == 0 &&
	       head->version == SNAPSHOT_VERSION &&
	       head->identity == expected->identity &&
	       head->token_count == expected->token_count &&
	       head->reach_count == expected->reach_count &&
	       head->decoder_from == expected->decoder_from &&
	       head->payload_bytes == expected->payload_bytes &&
	       memcmp(head->image_identity, expected->image_identity,
		      sizeof(head->image_identity)) == 0 &&
	       head->cache_namespace.has_session ==
		       expected->cache_namespace.has_session &&
	       server_cache_namespace_equal(&head->cache_namespace,
					    &expected->cache_namespace);
}

/* The file of a session command: its head, and the tokens copied; NULL: no memory or nothing to hold. */
static struct folder_work *file_made(const struct session_store *store,
				     enum folder_step step, const char *name,
				     const struct snapshot_head *head,
				     const uint32_t *token_ids)
{
	const bool is_save = step == FOLDER_SAVE_OPENED;
	const size_t token_bytes =
		(size_t)head->token_count * sizeof(*token_ids);
	struct folder_work *const file =
		work_made(store, step, name,
			  is_save ? PARTIAL_SUFFIX : SNAPSHOT_SUFFIX);
	if (file == NULL)
		return NULL;
	file->token_ids = token_bytes != 0 ? malloc(token_bytes) : NULL;
	if (file->token_ids == NULL ||
	    !path_of(store, name, SNAPSHOT_SUFFIX, file->whole)) {
		folder_work_freed(file);
		return NULL;
	}
	memcpy(file->token_ids, token_ids, token_bytes);
	memcpy(file->name, name, strlen(name));
	file->head = *head;
	memcpy(file->head.magic, SNAPSHOT_MAGIC, SNAPSHOT_MAGIC_BYTES);
	file->head.version = SNAPSHOT_VERSION;
	file->head.identity = store->identity;
	file->is_save = is_save;
	return file;
}

/* A session that is in no file though it should be: once its slot is taken, its next turn computes the prompt
 * again. */
static void save_failed(struct http_server *server, uint32_t session_slot,
			const char *reason)
{
	server->live.snapshot_saves_failed++;
	(void)fprintf(
		stderr,
		"server: a session of %" PRIu32
		" tokens was not saved (%s): once its slot is taken, its next turn computes the prompt again\n",
		server->slot_histories[session_slot].processed_count, reason);
}

/* What the slot ran, to the kept granule */
static struct folder_work *save_made(const struct http_server *server,
				     uint32_t session_slot,
				     const struct session_state *state)
{
	const struct slot_history *const history =
		&server->slot_histories[session_slot];
	const uint32_t *const token_ids =
		server->histories +
		(size_t)session_slot * server->description.context_token_limit;
	struct snapshot_head head = {
		.token_count = history->processed_count &
			       ~(server->model.kept_granule - 1u),
		.reach_count = state->reach_count,
		.decoder_from = state->decoder_from,
		.cache_namespace = history->cache_namespace
	};
	memcpy(head.image_identity, history->image_identity,
	       sizeof(head.image_identity));
	char name[NAME_CAPACITY];
	(void)snprintf(name, sizeof(name),
		       "%016" PRIx64 "-%016" PRIx64 "-%" PRIu32,
		       hash_of(HASH_OFFSET, head.cache_namespace.bytes,
			       head.cache_namespace.byte_count),
		       hash_of(hash_of(HASH_OFFSET, head.image_identity,
				       sizeof(head.image_identity)),
			       token_ids,
			       (size_t)head.token_count * sizeof(*token_ids)),
		       head.token_count);
	return file_made(server->store, FOLDER_SAVE_OPENED, name, &head,
			 token_ids);
}

static struct folder_work *load_made(const struct session_store *store,
				     const struct snapshot *snapshot)
{
	struct snapshot_head head = {
		.payload_bytes = snapshot->file_bytes - sizeof(head) -
				 (uint64_t)snapshot->token_count *
					 sizeof(*snapshot->token_ids),
		.token_count = snapshot->token_count,
		.reach_count = snapshot->reach_count,
		.decoder_from = snapshot->decoder_from,
		.cache_namespace = snapshot->cache_namespace
	};
	memcpy(head.image_identity, snapshot->image_identity,
	       sizeof(head.image_identity));
	struct folder_work *const file =
		file_made(store, FOLDER_LOAD_OPENED, snapshot->name, &head,
			  snapshot->token_ids);
	if (file != NULL)
		file->file_bytes = snapshot->file_bytes;
	return file;
}

static void budget_kept(struct http_server *server, bool has_new);

/* A session command for the slot: a save of what it ran, or a load of snapshot `snapshot`. The slot is the command's
 * from here on: its file is opened by the folder's thread, moved by the engine (file_moves) and, a save's, made whole
 * by the thread again (server_session_final). False if none began: a save then counts as done, a snapshot is loaded no
 * more by this server. */
SESSIONS_STATIC bool session_started(struct http_server *server, uint32_t session_slot,
				     uint32_t operation, uint32_t snapshot)
{
	ASSERT(server_tables_present(server));
	struct session_store *const store = server->store;
	struct slot_history *const history =
		&server->slot_histories[session_slot];
	const bool is_save = operation == SESSION_SAVE;
	struct session_state state = { 0 };
	const bool is_held =
		!is_save ||
		SESSIONS_CALL(session_state, engine_session_state)(
			server->engine, session_slot, &state) == OK;
	struct folder_work *const file =
		!is_held ? NULL :
		is_save	 ? save_made(server, session_slot, &state) :
			   load_made(store, &store->snapshots[snapshot]);
	if (file == NULL) {
		if (is_save) {
			save_failed(server, session_slot,
				    "its file could not be prepared");
			history->saved_count = history->processed_count;
		} else {
			LOG_ERROR("server: a session could not be loaded");
			store->snapshots[snapshot].is_set_aside = true;
		}
		return false;
	}
	/* a save's prompt is what it holds, to the kept granule: the file's tokens, not the slot's drawn token too */
	struct active_command *const active = &server->active[session_slot];
	*active = (struct active_command){
		.connection = NO_CONNECTION,
		.token_ids = file->token_ids,
		.request_tag = server_next_tag(server),
		.prompt_token_count = file->head.token_count,
		.operation = operation,
		.file = file,
		.reach_count = file->head.reach_count,
		.from_spill = !is_save && store->snapshots[snapshot].spilled,
		.cache_namespace = file->head.cache_namespace
	};
	memcpy(active->image_identity, file->head.image_identity,
	       sizeof(active->image_identity));
	if (is_save) {
		store->saving = file;
		/* ahead of the file: before, the disk may have no room for it */
		budget_kept(server, false);
	} else {
		store->snapshots[snapshot].last_used = ++store->uses;
		/* the next head is admitted before the folder answers */
		active->reserve_before = engine_session_reserved(
			server->engine, session_slot, file->head.token_count);
		active->is_reserved = true;
	}
	folder_given(store->folder, file);
	return true;
}

/* The snapshot of this name; the snapshot count if it has gone. */
static uint32_t snapshot_named(const struct session_store *store,
			       const char *name)
{
	uint32_t index = 0;
	while (index < store->snapshot_count &&
	       strcmp(store->snapshots[index].name, name) != 0)
		index++;
	return index;
}

/* The engine's command on the file the folder's thread opened; false: refused. */
static bool file_moves(struct http_server *server, uint32_t session_slot,
		       const struct folder_work *file)
{
	struct session_store *const store = server->store;
	struct active_command *const active = &server->active[session_slot];
	const uint32_t index = snapshot_named(store, file->name);
	const struct session_command command = {
		.token_ids = file->is_save ? NULL : file->token_ids,
		.descriptor = file->descriptor,
		.session_slot = session_slot,
		.token_count = file->head.token_count,
		.operation = active->operation,
		.request_tag = active->request_tag,
		.reach_count = file->is_save ? 0 : file->head.reach_count,
		.decoder_from = file->is_save ? 0 : file->head.decoder_from
	};
	if (!file->is_done ||
	    (!file->is_save && index == store->snapshot_count))
		return false;
	if (SESSIONS_CALL(session, engine_session)(server->engine, &command) !=
	    OK) {
		/* an engine may fail behind its last command's end */
		server->engine_failed = server->engine_failed ||
					engine_failure(server->engine) != OK;
		return false;
	}
	active->is_reserved = false; /* the engine's now */
	if (active->from_spill) /* one load counts a spill back */
		spill_lineage_cleared(store, index);
	return true;
}

/* A save that is over, whether the folder took it or not: its session counts as saved, and the count of saves in a row
 * without an answer begins again. One session fewer is unsaved each time, so the server's end comes. */
static void save_answered(struct http_server *server, uint32_t session_slot)
{
	struct slot_history *const history =
		&server->slot_histories[session_slot];
	history->saved_count = history->processed_count;
	history->unanswered_saves = 0;
	server->store->unanswered_saves = 0;
}

/* A file whose session command never reached the engine: the slot is as it was. */
static void opening_failed(struct http_server *server, uint32_t session_slot,
			   const struct folder_work *file)
{
	struct session_store *const store = server->store;
	const uint32_t index = snapshot_named(store, file->name);
	if (!file->is_save)
		LOG_ERROR("server: a session could not be loaded");
	if (file->is_save) {
		save_failed(server, session_slot,
			    file->is_done ? "the engine refused it" :
					    "its file did not open");
		save_answered(server, session_slot);
	} else if (index < store->snapshot_count) {
		if (file->is_done || file->was_refused)
			store->snapshots[index].is_set_aside = true;
		else /* gone, or another server replaced it */
			snapshot_forgotten(store, index);
	}
}

/* The end of a file: closed, a save's that is not whole removed. */
static void file_left(const struct session_store *store,
		      struct folder_work *file)
{
	if (file->descriptor < 0) {
		folder_work_freed(file);
		return;
	}
	file->step = FOLDER_LEFT;
	folder_given(store->folder, file);
}

/* The command no longer has its file, nor the room reserved for a load the engine never had. */
static void file_parted(struct http_server *server, uint32_t session_slot)
{
	struct session_store *const store = server->store;
	struct active_command *const active = &server->active[session_slot];
	if (active->is_reserved)
		engine_session_unreserved(server->engine, session_slot,
					  active->reserve_before);
	active->is_reserved = false;
	if (store->saving == active->file) {
		store->saving = NULL;
		store->saving_spill = false;
	}
	active->file = NULL;
	active->token_ids = NULL; /* the file's */
}

/* Whether a prompt of this namespace that keeps so many of the slot's tokens leaves a session behind worth a save */
static bool save_is_due(const struct http_server *server, uint32_t session_slot,
			uint32_t kept, const struct cache_namespace *identity)
{
	const struct slot_history *const history =
		&server->slot_histories[session_slot];
	return server_sessions_answer(server) &&
	       history->processed_count - history->saved_count >=
		       server->session_save_tokens &&
	       (!server_cache_namespace_equal(&history->cache_namespace,
					      identity) ||
		(kept <= history->processed_count &&
		 history->processed_count - kept >=
			 server->session_save_tokens));
}

/* The snapshot that keeps the most of a prompt, where it is worth a load: session_load_tokens or more past the kept
 * ones; MOST_SNAPSHOTS: none */
static uint32_t snapshot_to_load(const struct http_server *server,
				 const uint32_t *token_ids,
				 uint32_t token_count, uint32_t kept,
				 const uint8_t *image_identity,
				 const struct chat_images *images,
				 const struct cache_namespace *identity)
{
	const struct session_store *const store = server->store;
	uint32_t best = MOST_SNAPSHOTS, best_kept = 0;
	for (uint32_t index = 0; index < store->snapshot_count; index++) {
		const struct snapshot *const candidate =
			&store->snapshots[index];
		uint32_t compared = token_count;
		const uint8_t *const lineage = chat_images_lineage(
			images, image_identity, candidate->image_identity,
			&compared);
		const uint32_t keeps =
			candidate->is_set_aside ||
					!server_cache_namespace_equal(
						&candidate->cache_namespace,
						identity) ||
					memcmp(candidate->image_identity,
					       lineage,
					       sizeof(candidate->image_identity)) !=
						0 ?
				0 :
				snapshot_kept(store, candidate->token_ids,
					      candidate->token_count,
					      candidate->reach_count, token_ids,
					      compared, images);
		/* fewer than --prefix_reuse_tokens are read again with the prompt (server_prefix_kept_mode): loaded,
		 * they would count as none kept, and the turn would load them again */
		const uint32_t snapshot_keeps =
			keeps < server->prefix_reuse_tokens ? 0u : keeps;
		best = snapshot_keeps > best_kept ? index : best;
		best_kept = snapshot_keeps > best_kept ? snapshot_keeps :
							 best_kept;
	}
	return best_kept > kept &&
			       best_kept - kept >= server->session_load_tokens ?
		       best :
		       MOST_SNAPSHOTS;
}

static bool session_before(struct http_server *server, uint32_t session_slot,
			   const uint32_t *token_ids, uint32_t token_count,
			   uint32_t kept, const uint8_t *image_identity,
			   const struct chat_images *images,
			   const struct cache_namespace *identity)
{
	ASSERT(server_tables_present(server));
	if (!server_sessions_answer(server)) {
		return false;
	}
	if (save_is_due(server, session_slot, kept, identity) &&
	    server->store->saving == NULL &&
	    session_started(server, session_slot, SESSION_SAVE, 0))
		return true;
	const uint32_t snapshot =
		snapshot_to_load(server, token_ids, token_count, kept,
				 image_identity, images, identity);
	return snapshot < MOST_SNAPSHOTS &&
	       session_started(server, session_slot, SESSION_LOAD, snapshot);
}

uint32_t server_session_load_room(const struct http_server *server,
				  const struct connection *connection,
				  uint32_t kept, uint32_t room_tokens,
				  uint32_t *snapshot_out)
{
	const struct session_store *const store = server->store;
	*snapshot_out = MOST_SNAPSHOTS;
	/* few prompts have a snapshot this long that they could keep: the others' tokens are not compared twice */
	bool is_longer = false;
	for (uint32_t index = 0; server_sessions_answer(server) &&
				 index < store->snapshot_count && !is_longer;
	     index++) {
		const uint32_t held = store->snapshots[index].token_count;
		is_longer = held >= room_tokens &&
			    held - connection->token_count < store->kept_lag;
	}
	const uint32_t snapshot =
		is_longer ? snapshot_to_load(server, connection->token_ids,
					     connection->token_count, kept,
					     connection->image_identity,
					     connection->images,
					     &connection->cache_namespace) :
			    MOST_SNAPSHOTS;
	if (snapshot == MOST_SNAPSHOTS ||
	    store->snapshots[snapshot].token_count < room_tokens)
		return room_tokens;
	*snapshot_out = snapshot;
	return store->snapshots[snapshot].token_count + 1u;
}

void server_session_set_aside(struct http_server *server, uint32_t snapshot)
{
	server->store->snapshots[snapshot].is_set_aside = true;
}

bool server_session_before_namespace(struct http_server *server,
				     uint32_t session_slot,
				     const struct connection *connection,
				     uint32_t kept)
{
	return session_before(server, session_slot, connection->token_ids,
			      connection->token_count, kept,
			      connection->image_identity, connection->images,
			      &connection->cache_namespace);
}

bool server_session_save_waits(const struct http_server *server,
			       uint32_t session_slot,
			       const struct connection *connection,
			       uint32_t kept)
{
	return save_is_due(server, session_slot, kept,
			   &connection->cache_namespace) &&
	       server->store->saving != NULL;
}

bool server_session_before_images(
	struct http_server *server, uint32_t session_slot,
	const uint32_t *token_ids, uint32_t token_count, uint32_t kept,
	const uint8_t image_identity[SERVER_IMAGE_IDENTITY_BYTES])
{
	return session_before(
		server, session_slot, token_ids, token_count, kept,
		image_identity, NULL,
		&server->slot_histories[session_slot].cache_namespace);
}

bool server_session_before(struct http_server *server, uint32_t session_slot,
			   const uint32_t *token_ids, uint32_t token_count,
			   uint32_t kept)
{
	static const uint8_t no_images[SERVER_IMAGE_IDENTITY_BYTES] = { 0 };
	return server_session_before_images(server, session_slot, token_ids,
					    token_count, kept, no_images);
}

bool server_session_saving_before_drop(struct http_server *server,
				       uint32_t session_slot)
{
	ASSERT(server_tables_present(server));
	struct session_store *const store = server->store;
	const struct slot_history *const history =
		&server->slot_histories[session_slot];
	if (!server_sessions_answer(server) ||
	    history->processed_count - history->saved_count <
		    server->session_save_tokens)
		return false;
	if (store->saving != NULL)
		return true;
	store->saving_spill =
		session_started(server, session_slot, SESSION_SAVE, 0);
	return store->saving_spill;
}

bool server_session_prefix_saving(struct http_server *server,
				  uint32_t session_slot,
				  uint32_t whole_prompt_count)
{
	ASSERT(server_tables_present(server));
	struct session_store *const store = server->store;
	const bool is_saving =
		server_sessions_answer(server) && store->saving == NULL &&
		session_started(server, session_slot, SESSION_SAVE, 0);
	if (is_saving) {
		server->active[session_slot].is_shared_prefix = true;
		server->active[session_slot].whole_prompt_count =
			whole_prompt_count;
	}
	return is_saving;
}

bool server_session_spilled(struct http_server *server, uint32_t session_slot)
{
	ASSERT(server_tables_present(server));
	struct session_store *const store = server->store;
	const struct slot_history *const history =
		&server->slot_histories[session_slot];
	if (store == NULL || history->saved_count == 0)
		return false;
	const uint32_t *const token_ids =
		server->histories +
		(size_t)session_slot * server->description.context_token_limit;
	/* every snapshot of a prefix of the session: its next turn loads the one that holds the longest prefix of its
	 * prompt, which need not be the session's longest (a turn's end holds its decode, the next prompt its text) nor
	 * hold the pictures that came since, unless prompts are compared with all of theirs */
	bool spilled = false;
	for (uint32_t index = 0; index < store->snapshot_count; index++) {
		struct snapshot *const candidate = &store->snapshots[index];
		const bool holds =
			!candidate->is_set_aside &&
			candidate->token_count <= history->token_count &&
			server_cache_namespace_equal(
				&candidate->cache_namespace,
				&history->cache_namespace) &&
			(!server->image_whole ||
			 memcmp(candidate->image_identity,
				history->image_identity,
				sizeof(candidate->image_identity)) == 0) &&
			memcmp(candidate->token_ids, token_ids,
			       (size_t)candidate->token_count *
				       sizeof(uint32_t)) == 0;
		candidate->spilled = candidate->spilled || holds;
		spilled = spilled || holds;
	}
	return spilled;
}

/* The first positive reusable granule. Together with token_count it bounds every prefix a snapshot serves. */
static uint32_t first_kept(const struct session_store *store,
			   uint32_t reach_count)
{
	const uint32_t first = reach_count > store->kept_lag ?
				       reach_count - store->kept_lag :
				       1u;
	return (first + store->kept_granule - 1u) &
	       ~(store->kept_granule - 1u); /* a power of two */
}

/* Whether a save of these tokens and reach serves every prefix the older snapshot does */
static bool file_covers(const struct session_store *store,
			const struct folder_work *file,
			const struct snapshot *older)
{
	const struct snapshot_head *const head = &file->head;
	return server_cache_namespace_equal(&older->cache_namespace,
					    &head->cache_namespace) &&
	       memcmp(older->image_identity, head->image_identity,
		      sizeof(older->image_identity)) == 0 &&
	       older->token_count <= head->token_count &&
	       first_kept(store, head->reach_count) <=
		       first_kept(store, older->reach_count) &&
	       memcmp(older->token_ids, file->token_ids,
		      (size_t)older->token_count * sizeof(uint32_t)) == 0;
}

/* An identical prefix keeps its lower reach. */
static bool is_worth_keeping(const struct session_store *store,
			     const struct folder_work *file)
{
	const uint32_t index = snapshot_named(store, file->name);
	const struct snapshot *const older = &store->snapshots[index];
	return index == store->snapshot_count || older->is_set_aside ||
	       (file_covers(store, file, older) &&
		file->head.reach_count < older->reach_count);
}

/* The older snapshots that the saved session goes on from, whatever pictures came since, note its file, or that
 * sessions which differ behind their tokens go on from them (a beginning these share). */
static void continuation_noted(struct session_store *store,
			       const struct folder_work *file)
{
	bool goes_on[MOST_SNAPSHOTS];
	for (uint32_t index = 0; index < store->snapshot_count; index++) {
		const struct snapshot *const older = &store->snapshots[index];
		goes_on[index] = older->token_count < file->head.token_count &&
				 server_cache_namespace_equal(
					 &older->cache_namespace,
					 &file->head.cache_namespace) &&
				 memcmp(older->token_ids, file->token_ids,
					(size_t)older->token_count *
						sizeof(uint32_t)) == 0;
	}
	for (uint32_t index = 0; index < store->snapshot_count; index++) {
		if (!goes_on[index])
			continue;
		struct snapshot *const older = &store->snapshots[index];
		const uint32_t other =
			snapshot_named(store, older->continued_by);
		if (other == store->snapshot_count)
			memcpy(older->continued_by, file->name,
			       sizeof(older->continued_by));
		else if (!goes_on[other])
			older->is_branched = true;
	}
}

/* The snapshots that waiting requests load, marked: such a request, a head the elastic pool holds too, may wait for the
 * very save that makes one go, and would read its whole prompt again. It waits until its load has ended. */
static void needed_marked(struct http_server *server)
{
	struct session_store *const store = server->store;
	for (uint32_t index = 0; index < store->snapshot_count; index++)
		store->snapshots[index].is_needed = false;
	for (uint32_t place = 0; place < server->waiting_count; place++) {
		const struct connection *const waiting =
			&server->connections[server->waiting[place]];
		const uint32_t snapshot = snapshot_to_load(
			server, waiting->token_ids, waiting->token_count, 0,
			waiting->image_identity, waiting->images,
			&waiting->cache_namespace);
		if (snapshot < MOST_SNAPSHOTS)
			store->snapshots[snapshot].is_needed = true;
	}
}

/* The snapshot to do without: one set aside; else an earlier one of a session that has a longer one, which a turn
 * begun again from there alone needs, so that a long session never pushes the others' out; of equals the least recently
 * used. One that a waiting request loads only if there is no other. */
static uint32_t least_needed(struct http_server *server)
{
	const struct session_store *const store = server->store;
	uint32_t chosen = 0, most = SPARE_NEEDED;
	needed_marked(server);
	for (uint32_t index = 0; index < store->snapshot_count; index++) {
		const struct snapshot *const one = &store->snapshots[index];
		const bool is_continued =
			!one->is_branched &&
			snapshot_named(store, one->continued_by) !=
				store->snapshot_count;
		const uint32_t spare = one->is_set_aside ? SPARE_SET_ASIDE :
				       one->is_needed	 ? SPARE_NEEDED :
				       is_continued	 ? SPARE_CONTINUED :
							   SPARE_NONE;
		if (spare > most ||
		    (spare == most &&
		     one->last_used < store->snapshots[chosen].last_used)) {
			chosen = index;
			most = spare;
		}
	}
	return chosen;
}

/* The files this server could not read go first, then the least needed, down to one, but never those that waiting
 * requests load, nor a save's new one (has_new: the last used): past the budget until the next save begins, if there
 * are only such. When a save begins, the last used may be one just loaded, and go first. */
static void budget_kept(struct http_server *server, bool has_new)
{
	struct session_store *const store = server->store;
	uint64_t total = 0;
	for (uint32_t index = 0; index < store->snapshot_count; index++)
		total += store->snapshots[index].file_bytes;
	for (uint32_t index = 0; index < store->unread_count; index++)
		total += store->unread_bytes[index];
	while (total > store->byte_budget && store->unread_count != 0) {
		store->unread_count--;
		file_removed(store, store->unread[store->unread_count], "");
		total -= store->unread_bytes[store->unread_count];
	}
	while (total > store->byte_budget && store->snapshot_count > 1) {
		const uint32_t spare = least_needed(server);
		if (store->snapshots[spare].is_needed ||
		    (has_new &&
		     store->snapshots[spare].last_used == store->uses))
			break;
		total -= store->snapshots[spare].file_bytes;
		snapshot_removed(store, spare);
	}
}

/* A save's whole file indexed, its tokens the snapshot's now; what it supersedes and what passes the budget goes. */
static void save_kept(struct http_server *server, struct folder_work *file)
{
	struct session_store *const store = server->store;
	for (uint32_t index = store->snapshot_count; index-- > 0;) {
		const struct snapshot *const older = &store->snapshots[index];
		if (strcmp(older->name, file->name) == 0)
			snapshot_forgotten(store, index); /* the new file has its name */
		else if (file_covers(store, file, older))
			snapshot_removed(store, index);
	}
	continuation_noted(store, file);
	if (store->snapshot_count == MOST_SNAPSHOTS)
		snapshot_removed(store, least_needed(server));
	struct snapshot *const snapshot =
		&store->snapshots[store->snapshot_count++];
	*snapshot = (struct snapshot){
		.token_ids = file->token_ids,
		.token_count = file->head.token_count,
		.reach_count = file->head.reach_count,
		.decoder_from = file->head.decoder_from,
		.file_bytes = file->file_bytes,
		.last_used = ++store->uses,
		.cache_namespace = file->head.cache_namespace
	};
	memcpy(snapshot->image_identity, file->head.image_identity,
	       sizeof(snapshot->image_identity));
	memcpy(snapshot->name, file->name, sizeof(snapshot->name));
	file->token_ids = NULL;
	store->probe_wait = PROBE_SECONDS;
	budget_kept(server, true);
}

/* The slot after a load that reached the engine, and the snapshot it came from */
static void load_ended(struct http_server *server, uint32_t session_slot,
		       const struct generation_event *event)
{
	struct session_store *const store = server->store;
	const struct active_command *const active =
		&server->active[session_slot];
	struct slot_history *const history =
		&server->slot_histories[session_slot];
	const bool is_loaded = event->event_kind ==
			       GENERATION_EVENT_FINISHED_AT_LIMIT,
		   is_damaged = event->status == STATUS_CORRUPT_PACK,
		   is_hung = event->status == STATUS_BUSY_VALUE ||
			     event->event_kind == GENERATION_EVENT_CANCELLED;
	if (!is_loaded)
		(void)fprintf(
			stderr,
			"server: a saved session of %" PRIu32
			" tokens did not load (%s): its file %s, the prompt is computed\n",
			active->prompt_token_count,
			is_hung ? "its disk does not answer" :
				  status_text((result_status)event->status),
			is_damaged ? "goes" :
			is_hung	   ? "stays" :
				     "stays for the next start");
	const uint32_t index = snapshot_named(store, active->file->name);
	if (!is_loaded && !is_hung && index < store->snapshot_count) {
		if (is_damaged)
			snapshot_removed(store, index);
		else
			store->snapshots[index].is_set_aside = true;
	}
	if (is_loaded)
		memcpy(server->histories +
			       (size_t)session_slot *
				       server->description.context_token_limit,
		       active->token_ids,
		       (size_t)active->prompt_token_count * sizeof(uint32_t));
	server->live.pool_spill_loads +=
		is_loaded && active->from_spill ? 1u : 0u;
	*history = (struct slot_history){
		.token_count = is_loaded ? active->prompt_token_count : 0,
		.processed_count = is_loaded ? active->prompt_token_count : 0,
		.last_used = ++server->commands_started,
		.saved_count = is_loaded ? active->prompt_token_count : 0,
		.reach_count = is_loaded ? active->reach_count : 0,
		.cache_namespace = active->cache_namespace,
		.from_snapshot = is_loaded
	};
	if (is_loaded) {
		memcpy(history->image_identity, active->image_identity,
		       sizeof(history->image_identity));
		store->probe_wait = PROBE_SECONDS;
	}
}

/* A save whose folder did not answer: the session is unsaved as before, but others go before it. */
static void save_unanswered(struct http_server *server, uint32_t session_slot)
{
	server->slot_histories[session_slot].unanswered_saves++;
	server->store->unanswered_saves++;
}

/* The folder did not answer: no more of it until a probe is back. The files the engine has not begun end at once; the
 * commands whose files the folder has end in server_sessions_watched, and the folder keeps those files. */
static void folder_out(struct http_server *server)
{
	struct session_store *const store = server->store;
	if (store->is_out)
		return;
	store->is_out = true;
	store->out_since = folder_seconds();
	store->probe_at = store->out_since + store->probe_wait;
	store->probe_wait = store->probe_wait < MOST_PROBE_SECONDS ?
				    PROBE_WAIT_GROWTH * store->probe_wait :
				    store->probe_wait;
	(void)fprintf(
		stderr,
		"server: the session folder %s did not answer for %.3g s: no session is saved or loaded till it does\n",
		store->directory, folder_limit(server));
	for (uint32_t slot = 0; slot < server->description.session_slot_count;
	     slot++) {
		const struct folder_work *const file =
			server->active[slot].file;
		if (file != NULL && !file->is_given &&
		    engine_cancel(server->engine, slot) != OK)
			LOG_ERROR("server: a session's file is not cancelled");
	}
}

bool server_session_final(struct http_server *server, uint32_t session_slot,
			  const struct generation_event *event)
{
	ASSERT(server_tables_present(server));
	struct active_command *const active = &server->active[session_slot];
	struct session_store *const store = server->store;
	struct folder_work *const file = active->file;
	if (active->operation == 0 || store == NULL || file == NULL)
		return false;
	const bool is_through = event->event_kind ==
				GENERATION_EVENT_FINISHED_AT_LIMIT,
		   is_hung = event->status == STATUS_BUSY_VALUE;
	server->engine_failed = server->engine_failed ||
				event->status == STATUS_DEVICE_ERROR ||
				event->status == STATUS_TIMED_OUT ||
				engine_failure(server->engine) != OK;
	if (file->is_save && is_through && is_worth_keeping(store, file)) {
		file->step = FOLDER_SAVE_ENDED;
		folder_given(store->folder, file);
		return false;
	}
	if (!file->is_save)
		load_ended(server, session_slot, event);
	else if (is_hung)
		save_unanswered(server, session_slot);
	else if (event->event_kind != GENERATION_EVENT_CANCELLED) {
		if (!is_through)
			save_failed(server, session_slot,
				    status_text((result_status)event->status));
		save_answered(server, session_slot);
	}
	file_parted(server, session_slot);
	file_left(store, file);
	if (is_hung)
		folder_out(server);
	return true;
}

int server_sessions_descriptor(const struct http_server *server)
{
	return server->store != NULL ?
		       folder_descriptor(server->store->folder) :
		       -1;
}

/* The command whose file came back from the folder: the engine's now, or over */
static void file_came_back(struct http_server *server, uint32_t session_slot,
			   struct folder_work *file, double now)
{
	struct session_store *const store = server->store;
	const bool is_whole = file->step == FOLDER_SAVE_ENDED;
	const bool is_kept = is_whole && file->is_done;
	if (is_whole) {
		server->live.pool_spill_bytes +=
			is_kept && store->saving_spill ? file->file_bytes : 0u;
		if (!is_kept)
			save_failed(server, session_slot,
				    "its file could not be finished");
		save_answered(server, session_slot);
	} else if (!store->is_out) {
		if (file_moves(server, session_slot, file))
			return;
		opening_failed(server, session_slot, file);
	}
	file_parted(server, session_slot);
	if (is_kept)
		save_kept(server, file);
	file_left(store, file);
	server_command_ended(server, session_slot, is_whole, now);
}

/* A whole file that came after its save was given up, kept as any other. A slot that still holds just its session has
 * it saved: written again, two such sessions could push each other's file out of the folder for ever. */
static void late_file_kept(struct http_server *server, struct folder_work *file)
{
	const struct snapshot_head *const head = &file->head;
	for (uint32_t slot = 0; slot < server->description.session_slot_count;
	     slot++) {
		const struct slot_history *const history =
			&server->slot_histories[slot];
		const uint32_t *const token_ids =
			server->histories +
			(size_t)slot * server->description.context_token_limit;
		if (server->active[slot].token_ids == NULL &&
		    (history->processed_count &
		     ~(server->model.kept_granule - 1u)) == head->token_count &&
		    server_cache_namespace_equal(&history->cache_namespace,
						 &head->cache_namespace) &&
		    memcmp(history->image_identity, head->image_identity,
			   sizeof(head->image_identity)) == 0 &&
		    memcmp(token_ids, file->token_ids,
			   (size_t)head->token_count * sizeof(*token_ids)) == 0)
			save_answered(server, slot);
	}
	save_kept(server, file);
}

void server_sessions_polled(struct http_server *server, double now)
{
	ASSERT(server_tables_present(server));
	struct session_store *const store = server->store;
	const uint32_t slot_count = server->description.session_slot_count;
	struct folder_work *file = NULL;
	while (store != NULL && (file = folder_taken(store->folder)) != NULL) {
		uint32_t slot = 0;
		while (slot < slot_count && server->active[slot].file != file)
			slot++;
		if (slot < slot_count) {
			file_came_back(server, slot, file, now);
		} else if (file->step == FOLDER_PROBED) {
			(void)fprintf(
				stderr,
				"server: the session folder answers again after %.3g s\n",
				now - store->out_since);
			store->is_out = store->is_probed = false;
			folder_work_freed(file);
		} else { /* its command ended before the folder answered */
			if (file->step == FOLDER_SAVE_ENDED && file->is_done)
				late_file_kept(server, file);
			file_left(store, file);
		}
	}
}

void server_sessions_watched(struct http_server *server, double now,
			     double *nearest)
{
	ASSERT(server_tables_present(server));
	struct session_store *const store = server->store;
	if (store == NULL)
		return;
	const double since = folder_waits_since(store->folder);
	const double late = since + folder_limit(server);
	if (!store->is_out && since != 0.0 && now < late)
		*nearest = late < *nearest ? late : *nearest;
	if (!store->is_out && since != 0.0 && now >= late)
		folder_out(server);
	for (uint32_t slot = 0;
	     store->is_out && slot < server->description.session_slot_count;
	     slot++) {
		struct active_command *const active = &server->active[slot];
		if (active->file != NULL && active->file->is_given) {
			if (active->file->is_save)
				save_unanswered(server, slot);
			file_parted(server, slot);
			server_command_ended(server, slot, false, now);
		}
	}
	if (!store->is_out || store->is_probed)
		return;
	if (now < store->probe_at) {
		*nearest = store->probe_at < *nearest ? store->probe_at :
							*nearest;
		return;
	}
	struct folder_work *const probe =
		work_made(store, FOLDER_PROBED, PROBE_NAME, PARTIAL_SUFFIX);
	if (probe != NULL) {
		store->is_probed = true;
		folder_given(store->folder, probe);
	}
}

/* The next session to save, of those with at least session_save_tokens in no snapshot; the slot count if none: the one
 * whose folder left the fewest saves unanswered, so that one file that hangs keeps no other session from its save, and
 * of these the one with the most such tokens. count_out, unless NULL: how many there are. */
static uint32_t unsaved_slot(const struct http_server *server,
			     uint32_t *count_out)
{
	const uint32_t slot_count = server->description.session_slot_count;
	uint32_t chosen = slot_count, most = 0, fewest = 0, count = 0;
	for (uint32_t session_slot = 0; session_slot < slot_count;
	     session_slot++) {
		const struct slot_history *const history =
			&server->slot_histories[session_slot];
		const uint32_t unsaved =
			history->processed_count - history->saved_count;
		if (server->active[session_slot].token_ids != NULL ||
		    server->slot_read_leased[session_slot] ||
		    unsaved < server->session_save_tokens)
			continue;
		count++;
		if (chosen == slot_count ||
		    history->unanswered_saves < fewest ||
		    (history->unanswered_saves == fewest && unsaved > most)) {
			chosen = session_slot;
			fewest = history->unanswered_saves;
			most = unsaved;
		}
	}
	if (count_out != NULL)
		*count_out = count;
	return chosen;
}

void server_sessions_idle(struct http_server *server, double now,
			  double *nearest)
{
	server_sessions_watched(server, now, nearest);
	if (!server_sessions_answer(server) || server->engine_failed ||
	    server->waiting_count != 0 || server_commands_are_active(server) ||
	    unsaved_slot(server, NULL) ==
		    server->description.session_slot_count) {
		return;
	}
    if (now >= server->idle_since + server->session_idle_save_seconds) {
	    (void)session_started(server, unsaved_slot(server, NULL),
				  SESSION_SAVE, 0);
    } else if (server->idle_since + server->session_idle_save_seconds <
	       *nearest) {
	    *nearest = server->idle_since + server->session_idle_save_seconds;
    }
}

/* Whether the end goes on with the folder: it answers, or a probe may still bring it back, after fewer than
 * END_UNANSWERED_MOST saves in a row without an answer. */
static bool end_goes_on(const struct http_server *server, double now)
{
	const struct session_store *const store = server->store;
	return store != NULL &&
	       (!store->is_out ||
		(store->unanswered_saves < END_UNANSWERED_MOST &&
		 now < store->probe_at + folder_limit(server)));
}

void server_sessions_kept_at_end(struct http_server *server,
				 int event_descriptor)
{
	const uint32_t slot_count = server->description.session_slot_count;
	struct session_store *const store = server->store;
	double last = folder_seconds(); /* an event or an answer */
	/* what the run counted is over: a folder that is out is asked again soon */
	if (store != NULL) {
		store->unanswered_saves = 0;
		store->probe_wait = PROBE_SECONDS;
		if (!store->is_probed)
			store->probe_at =
				fmin(store->probe_at, last + PROBE_SECONDS);
	}
	/* the files on their way end first (server_stopped), also those the engine still has once the folder is out */
	while (!server->engine_failed &&
	       (end_goes_on(server, folder_seconds()) ||
		server_commands_are_active(server))) {
		const uint32_t session_slot = unsaved_slot(server, NULL);
		if (!server_commands_are_active(server)) {
			if (session_slot == slot_count)
				break; /* nothing left to save */
			if (server_sessions_answer(server) &&
			    !session_started(server, session_slot, SESSION_SAVE,
					     0))
				continue; /* that one is given up: the next */
		}
		const double now = folder_seconds();
		double nearest = last + END_SAVE_SECONDS;
		server_sessions_watched(server, now, &nearest);
		const double probe_ends =
			store != NULL && store->is_out &&
					now >= store->probe_at ?
				store->probe_at + folder_limit(server) :
				nearest;
		if (now < probe_ends || !server_commands_are_active(server))
			nearest = fmin(nearest, probe_ends);
		struct pollfd entries[] = {
			{ event_descriptor, POLLIN, 0 },
			{ server_sessions_descriptor(server), POLLIN, 0 }
		};
		const double wait = nearest > now ? nearest - now : 0.0;
		const int polled =
			poll(entries, sizeof(entries) / sizeof(entries[0]),
			     (int)(wait * MILLISECONDS_PER_SECOND) + 1);
		if (polled < 0 && errno == EINTR)
			continue; /* a second signal: the saves go on */
		struct generation_event event = { 0 };
		bool is_available = false;
		if (polled < 0 ||
		    (polled == 0 &&
		     folder_seconds() >= last + END_SAVE_SECONDS) ||
		    engine_next_event(server->engine, &event, &is_available) !=
			    OK) {
			LOG_ERROR(
				"server: a session save at the end did not finish");
			break;
		}
		last = polled > 0 ? folder_seconds() : last;
		for (uint32_t slot = 0; is_available && slot < slot_count;
		     slot++) {
			const struct active_command *const active =
				&server->active[slot];
			if (active->token_ids != NULL &&
			    active->request_tag == event.request_tag &&
			    event.event_kind != GENERATION_EVENT_TOKEN &&
			    server_session_final(server, slot, &event))
				server_command_ended(server, slot, false, last);
		}
		server_sessions_polled(server, last);
	}
	uint32_t lost = 0;
	if (store != NULL && store->is_out &&
	    unsaved_slot(server, &lost) != slot_count)
		(void)fprintf(
			stderr,
			"server: the session folder does not answer: "
			"sessions not saved, their last tokens lost: %" PRIu32
			"\n",
			lost);
}

#if CHECKING_HOOKS_ENABLED
struct server_sessions_calls server_sessions_calls = {
	.path_status = lstat,
	.descriptor_status = fstat,
	.session = engine_session,
	.session_state = engine_session_state
};
#endif
