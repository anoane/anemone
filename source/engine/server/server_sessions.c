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
 * changed nor deleted. The policy, one session command at a time:
 *   - before a request takes a slot whose session it would lose (it keeps less than the model's kept lag behind
 *     what the slot ran), that session is saved if at least session_save_tokens of it are in no snapshot;
 *   - a snapshot that keeps session_load_tokens more of the request than its slot does is loaded into the slot first;
 *   - after session_idle_save_seconds with no command, unsaved sessions are saved one by one; at the end, all of them.
 * A new snapshot supersedes those whose reusable prefixes it covers entirely; beyond the byte budget, or with
 * MOST_SNAPSHOTS in the index, the least recently used go (with a full index those set aside first). A load whose bytes
 * are not those saved removes its snapshot; after any other failure the file stays for the next server: this one loads
 * it no more, but counts it in the budget and lets a save replace it. A failed save counts the session as saved. So
 * neither is tried again and again.
 */
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <poll.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "common/hooks.h"
#include "engine/formats/digest/stream_digest.h"
#include "server_internal.h"
#include "server_sessions.h"

#define OK STATUS_OK
#define END_SAVE_SECONDS 600.0                      /* every session saved at the end, at most */
#define HASH_OFFSET 0xCBF29CE484222325ull           /* FNV-1a, 64 bits */
#define HASH_PRIME 0x100000001B3ull
#define MILLISECONDS_PER_SECOND 1000.0

static uint64_t hash_of(uint64_t hash, const void *bytes, size_t byte_count)
{
    for (size_t index = 0; index < byte_count; index++) {
        hash = (hash ^ ((const unsigned char *)bytes)[index]) * HASH_PRIME;
    }
    return hash;
}

SESSIONS_STATIC uint64_t snapshot_head_digest(const struct snapshot_head *head,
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
SESSIONS_STATIC bool bytes_moved(int descriptor, void *bytes, size_t byte_count, off_t offset, bool is_write)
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

/* The tokens a request keeps of a session of these tokens and reach, as kept_tokens keeps of a slot that ran them. */
static uint32_t snapshot_kept(const struct session_store *store,
			      const uint32_t *held, uint32_t held_count,
			      uint32_t reach_count, const uint32_t *token_ids,
			      uint32_t token_count)
{
    const uint32_t most = held_count < token_count ? held_count : token_count;
    uint32_t common = 0;
    while (common < most && held[common] == token_ids[common]) {
        common++;
    }
    uint32_t kept = common < token_count ? common : token_count - 1u;
    kept &= ~(store->kept_granule - 1u); /* a power of two */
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

static void snapshot_removed(struct session_store *store, uint32_t index)
{
    char path[PATH_CAPACITY];
    if (path_of(store, store->snapshots[index].name, SNAPSHOT_SUFFIX, path)) {
        (void)unlink(path);
    }
    snapshot_forgotten(store, index);
}

/* A load of loaded, a snapshot of a session the elastic pool took back: the marks of that session's snapshots go
 * (server_session_spilled marks each of its prefixes; one load counts the spill back): every marked snapshot of
 * loaded's namespace and images whose tokens agree with loaded's over the shorter of the two. */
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
			  memcmp(other->image_identity, own->image_identity,
				 sizeof(own->image_identity)) == 0 &&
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
    *snapshot = (struct snapshot){.token_ids = token_ids, .token_count = head.token_count,
                                  .reach_count = head.reach_count, .file_bytes = (uint64_t)status.st_size,
                                  .decoder_from = head.decoder_from,
                                  .last_used = ++store->uses};
    memcpy(snapshot->image_identity, head.image_identity, sizeof(snapshot->image_identity));
    snapshot->cache_namespace = head.cache_namespace;
    memcpy(snapshot->name, file_name, name_length);
    store->snapshot_count++;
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

/* The store's own directory, <session directory>/<version>/<identity>, made where it is missing */
static bool identity_directory(struct session_store *store,
			       const char *session_directory)
{
	char version[PATH_CAPACITY];
	return snprintf(version, sizeof(version), "%s/%s", session_directory,
			SNAPSHOT_SUBDIRECTORY) < (int)sizeof(version) &&
	       snprintf(store->directory, sizeof(store->directory),
			"%s/%016" PRIx64, version,
			store->identity) < (int)sizeof(store->directory) &&
	       private_directory(session_directory) &&
	       private_directory(version) &&
	       private_directory(store->directory);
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
		(void)fprintf(
			stderr,
			"refused: --session_directory=%s: it and the server's folders in it must be directories of "
			"this user's that nobody else can write (chmod go-w)\n",
			server->session_directory);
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
	(void)fprintf(stderr, "server: sessions in %s: %" PRIu32 " saved\n",
		      store->directory, store->snapshot_count);
	server->store = store;
	return OK;
}

void server_sessions_close(struct http_server *server)
{
    struct session_store *const store = server->store;
    for (uint32_t index = 0; store != NULL && index < store->snapshot_count; index++) {
        free(store->snapshots[index].token_ids);
    }
    if (store != NULL) {
        free(store->saving_token_ids);
    }
    free(store);
    server->store = NULL;
}

/* Bind the opened inode to its indexed identity and tokens. A filename can outlive that binding after another
 * process replaces a cache file; such a file is a miss, not permission to load or delete its replacement. */
SESSIONS_STATIC bool snapshot_matches(int descriptor, const struct session_store *store,
				      const struct snapshot *snapshot,
				      uint32_t *token_ids, size_t token_bytes)
{
	struct snapshot_head head;
	struct stat status;
	const uint64_t front_bytes = sizeof(head) + (uint64_t)token_bytes;
	return SESSIONS_CALL(descriptor_status, fstat)(descriptor, &status) ==
		       0 &&
	       S_ISREG(status.st_mode) &&
	       (uint64_t)status.st_size == snapshot->file_bytes &&
	       snapshot->file_bytes > front_bytes &&
	       bytes_moved(descriptor, &head, sizeof(head), 0, false) &&
	       memcmp(head.magic, SNAPSHOT_MAGIC, SNAPSHOT_MAGIC_BYTES) == 0 &&
	       head.version == SNAPSHOT_VERSION &&
	       head.identity == store->identity &&
	       head.token_count == snapshot->token_count &&
	       head.reach_count == snapshot->reach_count &&
	       head.decoder_from == snapshot->decoder_from &&
	       head.payload_bytes == snapshot->file_bytes - front_bytes &&
	       memcmp(head.image_identity, snapshot->image_identity,
		      sizeof(head.image_identity)) == 0 &&
	       head.cache_namespace.has_session ==
		       snapshot->cache_namespace.has_session &&
	       server_cache_namespace_equal(&head.cache_namespace,
					    &snapshot->cache_namespace) &&
	       bytes_moved(descriptor, token_ids, token_bytes,
			   (off_t)sizeof(head), false) &&
	       memcmp(token_ids, snapshot->token_ids, token_bytes) == 0 &&
	       head.digest == snapshot_head_digest(&head, token_ids);
}

/* A session command for the slot: a save of what it ran (to the kept granule), or a load of snapshot `snapshot`. False
 * if none began: a save then counts as done, a snapshot is loaded no more by this server. */
SESSIONS_STATIC bool session_started(struct http_server *server, uint32_t session_slot,
				     uint32_t operation, uint32_t snapshot)
{
    ASSERT(server_tables_present(server));
    struct session_store *const store = server->store;
    struct slot_history *const history = &server->slot_histories[session_slot];
    const bool is_save = operation == SESSION_SAVE;
    const uint32_t token_count =
	    is_save ? history->processed_count &
			      ~(server->model.kept_granule - 1u) :
		      store->snapshots[snapshot].token_count;
    struct session_state state = { 0 };
    if (is_save &&
	SESSIONS_CALL(session_state, engine_session_state)(server->engine, session_slot, &state) != OK) {
	    history->saved_count = history->processed_count;
	    return false;
    }
    const uint32_t reach_count = is_save ? state.reach_count : store->snapshots[snapshot].reach_count;
    const uint32_t decoder_from = is_save ? state.decoder_from : store->snapshots[snapshot].decoder_from;
    const uint32_t *const source = is_save ? server->histories + (size_t)session_slot *
                                                                     server->description.context_token_limit
                                           : store->snapshots[snapshot].token_ids;
    const size_t token_bytes = (size_t)token_count * sizeof(uint32_t);
    const off_t payload = (off_t)(sizeof(struct snapshot_head) + token_bytes);
    char path[PATH_CAPACITY];
    uint32_t *const token_ids = token_count != 0 ? malloc(token_bytes) : NULL;
    int descriptor = -1;
    bool is_ours = token_ids == NULL; /* a load's file, as far as known */
    if (token_ids != NULL && is_save) {
	    memcpy(token_ids, source, token_bytes);
    }
    if (token_ids != NULL && is_save) {
	    struct snapshot_head head = { .identity = store->identity,
					  .version = SNAPSHOT_VERSION,
					  .token_count = token_count,
					  .reach_count = reach_count,
					  .decoder_from = decoder_from,
					  .cache_namespace =
						  history->cache_namespace };
	    memcpy(head.image_identity, history->image_identity,
		   sizeof(head.image_identity));
	    memcpy(head.magic, SNAPSHOT_MAGIC, SNAPSHOT_MAGIC_BYTES);
	    store->saving_head = head;
	    (void)snprintf(store->saving, sizeof(store->saving),
			   "%016" PRIx64 "-%016" PRIx64 "-%" PRIu32,
			   hash_of(HASH_OFFSET, head.cache_namespace.bytes,
				   head.cache_namespace.byte_count),
			   hash_of(hash_of(HASH_OFFSET, head.image_identity,
					   sizeof(head.image_identity)),
				   token_ids, token_bytes),
			   token_count);
	    descriptor = path_of(store, store->saving, PARTIAL_SUFFIX, path) ?
				 open(path,
				      O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC |
					      O_NOFOLLOW,
				      FILE_MODE) :
				 -1;
	    if (descriptor >= 0 &&
		(!bytes_moved(descriptor, &head, sizeof(head), 0, true) ||
		 !bytes_moved(descriptor, token_ids, token_bytes, sizeof(head),
			      true) ||
		 lseek(descriptor, payload, SEEK_SET) != payload)) {
		    (void)close(descriptor);
		    (void)unlink(path);
		    descriptor = -1;
	    }
    } else if (token_ids != NULL &&
	       path_of(store, store->snapshots[snapshot].name, SNAPSHOT_SUFFIX,
		       path)) {
	    errno = 0;
	    descriptor =
		    open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW);
	    is_ours = descriptor >= 0 || (errno != ENOENT && errno != ELOOP);
	    if (descriptor >= 0 &&
		(!snapshot_matches(descriptor, store,
				   &store->snapshots[snapshot], token_ids,
				   token_bytes) ||
		 lseek(descriptor, payload, SEEK_SET) != payload)) {
		    is_ours = system_refused();
		    (void)close(descriptor);
		    descriptor = -1;
	    }
	    store->snapshots[snapshot].last_used = ++store->uses;
    }
    const uint32_t request_tag = server_next_tag(server);
    const struct session_command command = {
	    .token_ids = is_save ? NULL : token_ids,
	    .descriptor = descriptor,
	    .session_slot = session_slot,
	    .token_count = token_count,
	    .operation = operation,
	    .request_tag = request_tag,
	    .reach_count = is_save ? 0 : reach_count,
	    .decoder_from = is_save ? 0 : decoder_from
    };
    if (descriptor < 0 || SESSIONS_CALL(session, engine_session)(server->engine, &command) != OK) {
	    LOG_ERROR("server: a session could not be %s",
		      is_save ? "saved" : "loaded");
	    /* an engine may fail behind its last command's end */
	    server->engine_failed = server->engine_failed || engine_failure(server->engine) != OK;
	    if (descriptor >= 0) {
		    (void)close(descriptor);
	    }
	    if (descriptor >= 0 && is_save &&
		path_of(store, store->saving, PARTIAL_SUFFIX, path)) {
		    (void)unlink(path);
	    }
	    free(token_ids);
	    history->saved_count = is_save ? history->processed_count :
					     history->saved_count;
	    if (!is_save && is_ours) {
		    store->snapshots[snapshot].is_set_aside = true;
	    } else if (!is_save) { /* gone, or another server replaced it */
		    snapshot_forgotten(store, snapshot);
	    }
	    return false;
    }
    /* a save's prompt is what it holds, to the kept granule: token_ids' count, not the slot's drawn token too */
    server->active[session_slot] = (struct active_command){
	    .connection = NO_CONNECTION,
	    .token_ids = token_ids,
	    .request_tag = request_tag,
	    .prompt_token_count = token_count,
	    .operation = operation,
	    .descriptor = descriptor,
	    .reach_count = reach_count,
	    .from_spill = !is_save && store->snapshots[snapshot].spilled
    };
    if (!is_save && store->snapshots[snapshot].spilled) { /* one load counts a spill back */
	    spill_lineage_cleared(store, snapshot);
    }
    memcpy(server->active[session_slot].image_identity,
           is_save ? history->image_identity : store->snapshots[snapshot].image_identity,
           sizeof(history->image_identity));
    server->active[session_slot].cache_namespace =
	    is_save ? history->cache_namespace :
		      store->snapshots[snapshot].cache_namespace;
    if (is_save) {
        memcpy(store->saving_image_identity, history->image_identity, sizeof(history->image_identity));
	store->saving_namespace = history->cache_namespace;
    }
    store->saving_token_ids = is_save ? token_ids : store->saving_token_ids;
    store->saving_token_count = is_save ? token_count : store->saving_token_count;
    store->saving_reach_count = is_save ? reach_count : store->saving_reach_count;
    store->saving_decoder_from = is_save ? decoder_from : store->saving_decoder_from;
    return true;
}

static bool session_before(struct http_server *server, uint32_t session_slot,
			   const uint32_t *token_ids, uint32_t token_count,
			   uint32_t kept, const uint8_t *image_identity,
			   const struct cache_namespace *identity)
{
	ASSERT(server_tables_present(server));
	struct session_store *const store = server->store;
	const struct slot_history *const history =
		&server->slot_histories[session_slot];
	if (store == NULL) {
		return false;
	}
    const bool same =
	    server_cache_namespace_equal(&history->cache_namespace, identity);
    if (history->processed_count - history->saved_count >=
		server->session_save_tokens &&
	(!same ||
	 (kept <= history->processed_count &&
	  history->processed_count - kept >= server->session_save_tokens)) &&
	store->saving_token_ids == NULL &&
	session_started(server, session_slot, SESSION_SAVE, 0)) {
	    return true;
    }
    uint32_t best = MOST_SNAPSHOTS, best_kept = 0;
    for (uint32_t index = 0; index < store->snapshot_count; index++) {
        const struct snapshot *const candidate = &store->snapshots[index];
	const uint32_t keeps =
		candidate->is_set_aside ||
				!server_cache_namespace_equal(
					&candidate->cache_namespace,
					identity) ||
				memcmp(candidate->image_identity,
				       image_identity,
				       sizeof(candidate->image_identity)) != 0 ?
			0 :
			snapshot_kept(store, candidate->token_ids,
				      candidate->token_count,
				      candidate->reach_count, token_ids,
				      token_count);
	/* fewer than --prefix_reuse_tokens are read again with the prompt (server_prefix_kept_mode): loaded, they would
	 * count as none kept, and the turn would load them again */
	const uint32_t snapshot_keeps =
		keeps < server->prefix_reuse_tokens ? 0u : keeps;
	best = snapshot_keeps > best_kept ? index : best;
	best_kept = snapshot_keeps > best_kept ? snapshot_keeps : best_kept;
    }
    return best < MOST_SNAPSHOTS && best_kept > kept &&
	   best_kept - kept >= server->session_load_tokens &&
	   session_started(server, session_slot, SESSION_LOAD, best);
}

bool server_session_before_namespace(struct http_server *server,
				     uint32_t session_slot,
				     const struct connection *connection,
				     uint32_t kept)
{
	return session_before(server, session_slot, connection->token_ids,
			      connection->token_count, kept,
			      connection->image_identity,
			      &connection->cache_namespace);
}

bool server_session_before_images(
	struct http_server *server, uint32_t session_slot,
	const uint32_t *token_ids, uint32_t token_count, uint32_t kept,
	const uint8_t image_identity[SERVER_IMAGE_IDENTITY_BYTES])
{
	return session_before(
		server, session_slot, token_ids, token_count, kept,
		image_identity,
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
	if (store == NULL || history->processed_count - history->saved_count <
				     server->session_save_tokens)
		return false;
	if (store->saving_token_ids != NULL)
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
		store != NULL && store->saving_token_ids == NULL &&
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
	 * prompt, which need not be the session's longest (a turn's end holds its decode, the next prompt its text) */
	bool spilled = false;
	for (uint32_t index = 0; index < store->snapshot_count; index++) {
		struct snapshot *const candidate = &store->snapshots[index];
		const bool holds =
			!candidate->is_set_aside &&
			candidate->token_count <= history->token_count &&
			server_cache_namespace_equal(
				&candidate->cache_namespace,
				&history->cache_namespace) &&
			memcmp(candidate->image_identity,
			       history->image_identity,
			       sizeof(candidate->image_identity)) == 0 &&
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

static bool saving_covers(const struct session_store *store, const struct snapshot *older)
{
	return server_cache_namespace_equal(&older->cache_namespace,
					    &store->saving_namespace) &&
	       memcmp(older->image_identity, store->saving_image_identity,
		      sizeof(older->image_identity)) == 0 &&
	       older->token_count <= store->saving_token_count &&
	       first_kept(store, store->saving_reach_count) <=
		       first_kept(store, older->reach_count) &&
	       memcmp(older->token_ids, store->saving_token_ids,
		      (size_t)older->token_count * sizeof(uint32_t)) == 0;
}

/* A save that ended: its file kept and indexed, what it supersedes and what passes the budget removed; or removed.
 * Returns the kept file's bytes, 0 if none. */
static uint64_t save_ended(struct session_store *store, int descriptor,
			   bool is_saved)
{
    char partial[PATH_CAPACITY], whole[PATH_CAPACITY];
    const off_t end = lseek(descriptor, 0, SEEK_CUR);
    struct snapshot_head head = store->saving_head;
    head.payload_bytes = (uint64_t)end - sizeof(head) -
			 (uint64_t)store->saving_token_count * sizeof(uint32_t);
    head.digest = snapshot_head_digest(&head, store->saving_token_ids);
    const bool has_paths = path_of(store, store->saving, PARTIAL_SUFFIX, partial) &&
                           path_of(store, store->saving, SNAPSHOT_SUFFIX, whole);
    is_saved = is_saved && end > 0 && head.payload_bytes != 0 && has_paths &&
	       bytes_moved(descriptor, &head, sizeof(head), 0, true);
    (void)close(descriptor);
    for (uint32_t index = 0; is_saved && index < store->snapshot_count; index++) {
        const struct snapshot *const older = &store->snapshots[index];
	if (strcmp(older->name, store->saving) == 0 && !older->is_set_aside &&
	    (!saving_covers(store, older) ||
	     store->saving_reach_count >= older->reach_count)) {
		is_saved =
			false; /* an identical prefix keeps its lower reach */
	}
    }
    bool replaces = false;
    for (uint32_t index = 0; is_saved && index < store->snapshot_count; index++) {
	    replaces = replaces ||
		       strcmp(store->snapshots[index].name, store->saving) ==
			       0 ||
		       saving_covers(store, &store->snapshots[index]);
    }
    /* a full index makes room: the least recently used goes, one set aside first */
    if (is_saved && !replaces && store->snapshot_count == MOST_SNAPSHOTS) {
	    uint32_t evicted = 0;
	    for (uint32_t index = 1; index < store->snapshot_count; index++) {
		    const struct snapshot *const one = &store->snapshots[index],
					      *const chosen = &store->snapshots[evicted];
		    if (one->is_set_aside != chosen->is_set_aside ?
				one->is_set_aside :
				one->last_used < chosen->last_used)
			    evicted = index;
	    }
	    snapshot_removed(store, evicted);
    }
    is_saved = is_saved && rename(partial, whole) == 0;
    for (uint32_t index = store->snapshot_count; is_saved && index-- > 0;) {
        const struct snapshot *const older = &store->snapshots[index];
	if (strcmp(older->name, store->saving) == 0) {
		snapshot_forgotten(
			store,
			index); /* rename already replaced this file atomically */
	} else if (saving_covers(store, older)) {
		snapshot_removed(store, index);
	}
    }
    if (is_saved) {
        struct snapshot *const snapshot = &store->snapshots[store->snapshot_count++];
        *snapshot = (struct snapshot){.token_ids = store->saving_token_ids, .token_count = store->saving_token_count,
                                      .reach_count = store->saving_reach_count, .file_bytes = (uint64_t)end,
                                      .decoder_from = store->saving_decoder_from,
                                      .last_used = ++store->uses};
        memcpy(snapshot->image_identity, store->saving_image_identity, sizeof(snapshot->image_identity));
	snapshot->cache_namespace = store->saving_namespace;
	memcpy(snapshot->name, store->saving, sizeof(snapshot->name));
	store->saving_token_ids = NULL; /* the snapshot's now */
    } else if (has_paths) {
        (void)unlink(partial);
    }
    const uint64_t kept_bytes = is_saved ? (uint64_t)end : 0u;
    uint64_t total = 0;
    for (uint32_t index = 0; index < store->snapshot_count; index++) {
        total += store->snapshots[index].file_bytes;
    }
    for (uint32_t index = 0; index < store->unread_count; index++) {
	    total += store->unread_bytes[index];
    }
    char unread[PATH_CAPACITY];
    while (total > store->byte_budget && store->unread_count != 0) { /* the files this server could not read go first */
	    store->unread_count--;
	    if (snprintf(unread, sizeof(unread), "%s/%s", store->directory, store->unread[store->unread_count]) <
		(int)sizeof(unread)) {
		    (void)unlink(unread);
	    }
	    total -= store->unread_bytes[store->unread_count];
    }
    while (total > store->byte_budget && store->snapshot_count > 1) {
        uint32_t oldest = 0;
        for (uint32_t index = 1; index < store->snapshot_count; index++) {
            oldest = store->snapshots[index].last_used < store->snapshots[oldest].last_used ? index : oldest;
        }
        total -= store->snapshots[oldest].file_bytes;
        snapshot_removed(store, oldest);
    }
    return kept_bytes;
}

bool server_session_final(struct http_server *server, uint32_t session_slot,
			  const struct generation_event *event)
{
	ASSERT(server_tables_present(server));
	struct active_command *const active = &server->active[session_slot];
	struct slot_history *const history =
		&server->slot_histories[session_slot];
	struct session_store *const store = server->store;
	const bool is_saved = event->event_kind ==
			      GENERATION_EVENT_FINISHED_AT_LIMIT;
	if (active->operation == 0 || store == NULL) {
		return false;
	}
    if (active->operation == SESSION_SAVE) {
	    const uint64_t kept_bytes =
		    save_ended(store, active->descriptor, is_saved);
	    server->live.pool_spill_bytes += store->saving_spill ? kept_bytes :
								   0u;
	    store->saving_spill = false;
	    history->saved_count =
		    history->processed_count; /* saved, or given up */
	    active->token_ids = store->saving_token_ids == active->token_ids ?
					active->token_ids :
					NULL;
	    store->saving_token_ids =
		    NULL; /* the caller frees them, unless the snapshot keeps them */
    } else {
	    const bool is_damaged = event->status == STATUS_CORRUPT_PACK;
	    (void)close(active->descriptor);
	    if (!is_saved)
		    (void)fprintf(
			    stderr,
			    "server: a saved session of %" PRIu32
			    " tokens did not load (%s): its file %s, the prompt is computed\n",
			    active->prompt_token_count,
			    status_text((result_status)event->status),
			    is_damaged ? "goes" : "stays for the next start");
	    if (is_saved) {
		    memcpy(server->histories +
				   (size_t)session_slot *
					   server->description
						   .context_token_limit,
			   active->token_ids,
			   (size_t)active->prompt_token_count *
				   sizeof(uint32_t));
	    }
	    for (uint32_t index = 0; !is_saved && index < store->snapshot_count;
		 index++) {
		    if (store->snapshots[index].token_count ==
				active->prompt_token_count &&
			server_cache_namespace_equal(
				&store->snapshots[index].cache_namespace,
				&active->cache_namespace) &&
			memcmp(store->snapshots[index].image_identity,
			       active->image_identity,
			       sizeof(active->image_identity)) == 0 &&
			memcmp(store->snapshots[index].token_ids,
			       active->token_ids,
			       (size_t)active->prompt_token_count *
				       sizeof(uint32_t)) == 0) {
			    if (is_damaged)
				    snapshot_removed(store, index);
			    else
				    store->snapshots[index].is_set_aside = true;
			    break;
		    }
	    }
	    server->live.pool_spill_loads +=
		    is_saved && active->from_spill ? 1u : 0u;
	    *history = (struct slot_history){
		    .token_count = is_saved ? active->prompt_token_count : 0,
		    .processed_count = is_saved ? active->prompt_token_count :
						  0,
		    .last_used = ++server->commands_started,
		    .saved_count = is_saved ? active->prompt_token_count : 0,
		    .reach_count = is_saved ? active->reach_count : 0,
		    .cache_namespace = active->cache_namespace,
		    .from_snapshot = is_saved
	    };
	    if (is_saved) {
		    memcpy(history->image_identity, active->image_identity,
			   sizeof(history->image_identity));
	    }
    }
    server->engine_failed = server->engine_failed ||
			    event->status == STATUS_DEVICE_ERROR ||
			    event->status == STATUS_TIMED_OUT ||
			    engine_failure(server->engine) != OK;
    return true;
}

/* The slot whose session holds the most tokens in no snapshot, at least session_save_tokens; the slot count if none. */
static uint32_t unsaved_slot(const struct http_server *server)
{
	uint32_t chosen = server->description.session_slot_count,
		 most = server->session_save_tokens - 1u;
	for (uint32_t session_slot = 0;
	     session_slot < server->description.session_slot_count;
	     session_slot++) {
		const struct slot_history *const history =
			&server->slot_histories[session_slot];
		if (server->active[session_slot].token_ids == NULL &&
		    !server->slot_read_leased[session_slot] &&
		    history->processed_count - history->saved_count > most) {
			chosen = session_slot;
			most = history->processed_count - history->saved_count;
		}
	}
    return chosen;
}

void server_sessions_idle(struct http_server *server, double now,
			  double *nearest)
{
	if (server->store == NULL || server->engine_failed ||
	    server->waiting_count != 0 || server_commands_are_active(server) ||
	    unsaved_slot(server) == server->description.session_slot_count) {
		return;
	}
    if (now >= server->idle_since + server->session_idle_save_seconds) {
	    (void)session_started(server, unsaved_slot(server), SESSION_SAVE,
				  0);
    } else if (server->idle_since + server->session_idle_save_seconds <
	       *nearest) {
	    *nearest = server->idle_since + server->session_idle_save_seconds;
    }
}

void server_sessions_kept_at_end(struct http_server *server,
				 int event_descriptor)
{
    while (server->store != NULL && !server->engine_failed) {
        const uint32_t session_slot = unsaved_slot(server);
	if (!server_commands_are_active(server) &&
	    (session_slot == server->description.session_slot_count ||
	     !session_started(server, session_slot, SESSION_SAVE, 0))) {
		if (session_slot == server->description.session_slot_count) {
			break; /* nothing left to save */
		}
		continue; /* that one is given up: the next */
	}
	struct generation_event event = { 0 };
	bool is_available = false;
        struct pollfd poll_entry = {event_descriptor, POLLIN, 0};
	const int polled =
		poll(&poll_entry, 1,
		     (int)(END_SAVE_SECONDS * MILLISECONDS_PER_SECOND));
	if (polled < 0 && errno == EINTR)
		continue; /* a second signal: the saves go on */
	if (polled <= 0 ||
	    engine_next_event(server->engine, &event, &is_available) != OK) {
		LOG_ERROR("server: a session save at the end did not finish");
		break;
	}
	for (uint32_t slot = 0; is_available && slot < server->description.session_slot_count; slot++) {
            struct active_command *const active = &server->active[slot];
	    if (active->token_ids != NULL &&
		active->request_tag == event.request_tag &&
		event.event_kind != GENERATION_EVENT_TOKEN &&
		server_session_final(server, slot, &event)) {
		    free(active->token_ids);
		    *active = (struct active_command){ .connection =
							       NO_CONNECTION };
	    }
	}
    }
}

#if CHECKING_HOOKS_ENABLED
struct server_sessions_calls server_sessions_calls = {
	.path_status = lstat,
	.descriptor_status = fstat,
	.session = engine_session,
	.session_state = engine_session_state
};
#endif
