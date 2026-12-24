/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Snapshot policy and metadata through the engine and server session interfaces, over the host serving model. */
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <ftw.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "engine/runtime/scheduler/front_end_seam.h"
#include "engine/input/image/request_images.h"
#include "support/test_images.h"
#include "support/test_geometry.h"
#include "engine/server/server_folder.h"
#include "engine/server/server_internal.h"
#include "engine/server/server_sessions.h"
#include "support/serving_fixture.h"
#include "support/engine_model_numbers.h"
#include "support/pack_builder.h"
#include "engine/formats/digest/pack_digest.h"
#include "engine/storage/io/storage_exl3.h"

#define CONTEXT 16384u
#define SHORTER_CONTEXT 4096u
#define FIRST_COUNT 5000u
#define FAR_REACH 8840u
#define LONGER_COUNT 5280u
#define PREFIX_COUNT (FIRST_COUNT - 256u)
#define SNAPSHOT_BUDGET (1ull << 20u)
#define PATH_BYTES 512u
#define ENTRY_PATH_BYTES \
	(PATH_CAPACITY + NAME_MAX + 2u) /* a name in the store's folder */
#define POLL_MILLISECONDS 5000
#define DRIVEN_SECONDS 60.0 /* a session command, at the very most */
#define IDLE_TIME 121.0
#define TOKEN_VALUES 251u
#define TOKEN_STRIDE 37u
#define SAVE_MINIMUM 1024u
#define CANCEL_PROMPT 8192u
#define CONE_ROWS 256u
#define STEP_DELAY 100000ull
#define WAIT_PAUSE 1000000l
#define WAIT_ATTEMPTS 5000u
#define LEGACY_VERSION 1u
#define FILE_MODE 0600
#define WALK_DESCRIPTORS 8 /* nftw's most open directories */
#define WEIGHTS_SEED 1u
#define OTHER_WEIGHTS_SEED 2u
#define OTHER_ARITHMETIC 0xA117ull /* a salt of the engine's knobs */
#define FIRST_EXPERT_CHANGE 1u
#define SECOND_EXPERT_CHANGE 2u
#define MAP_MAGIC_BYTES 8u
#define MAP_RESERVED_BYTES 40u
#define EXPERT_EXTENT 1u /* weights_plan's on-demand unit */
#define MAP_SOURCES 3u /* the map itself, the pack, the experts' file */
/* the full index's stand-in that a test sets aside */
#define SET_ASIDE_STAND_IN (MOST_SNAPSHOTS / 2u)
#define STAND_IN_NAMESPACE_BYTES \
	2u /* a namespace that no saved prompt of a test has */
#define SESSION_FILES \
	2u /* the places a long session finds in an index full of others' */
#define NEEDED_FILES 2u /* a waiting request's snapshot, and the new one */
#define PAST_FILES 2u /* found by a start whose budget holds one */
#define SESSION_TURNS 4u
#define RESTART_SESSIONS 6u
#define RESTART_ROUNDS 5u /* the last one's files all of one time */
#define RESTART_SECONDS 1000000000 /* a file's time, and one second before it */
#define TURN_TOKENS 1100u /* more than session_save_tokens */
#define BEHIND_TOKENS \
	4400u /* more than the kept lag; the file is less than two of FIRST_COUNT's */
#define MAP_SEGMENTS \
	3u /* the header and the tables, the stage extent, the experts */
#define SHARING_SLOTS 2u
#define SHARING_LEAST 512u /* --shared_prefix_tokens */
#define SHARING_TAIL 2000u /* a prompt's own tokens after a saved session's */
#define OTHER_NAMESPACE_BYTES 2u /* another user's namespace */
#define FAILED_BEGINNING_TAG 7u
#define PICTURE_TOKEN 300u /* no text token's value (TOKEN_VALUES) */
#define PICTURE_FIRST_PLACE 2001u
#define PICTURE_FIRST_TOKENS 501u
#define PICTURE_MIDDLE 250u
#define PICTURE_SECOND_PLACE 4001u
#define PICTURE_SECOND_TOKENS 900u
#define PICTURE_SECOND_LEFT \
	600u /* rows read of it: more than session_load_tokens */
#define PICTURE_BYTES 3u
#define PICTURE_PROMPT FIRST_COUNT
#define PICTURE_REREAD \
	2500u /* --prefix_reuse_tokens past the first image's place */

struct test_snapshot_head {
	char magic[SNAPSHOT_MAGIC_BYTES];
	uint64_t identity, payload_bytes, digest;
	uint32_t version, token_count, reach_count, decoder_from;
	uint8_t image_identity[SERVER_IMAGE_IDENTITY_BYTES];
	struct cache_namespace cache_namespace;
};

static uint32_t tokens[CONTEXT];
static uint32_t histories[CONTEXT];
static uint8_t saved_images
	[SERVER_IMAGE_IDENTITY_BYTES]; /* of the session that store_save_begun saves */
static const uint32_t script[] = { TEST_SERVING_END_TOKEN };
static const uint32_t *const scripts[] = { script };
static int failures;

static void expect(bool condition, const char *message)
{
	if (!condition) {
		(void)printf("FAILED: serving snapshots: %s\n", message);
		failures++;
	}
}

static struct generation_event final_taken(struct inference_engine *engine,
					   uint32_t *token_out)
{
	struct generation_event event = { 0 };
	int descriptor = -1;
	expect(engine_event_descriptor(engine, &descriptor) == STATUS_OK,
	       "event descriptor");
	for (;;) {
		struct pollfd entry = { descriptor, POLLIN, 0 };
		bool available = false;
		if (poll(&entry, 1, POLL_MILLISECONDS) <= 0 ||
		    engine_next_event(engine, &event, &available) !=
			    STATUS_OK ||
		    !available) {
			expect(false, "a command finishes before its deadline");
			return (struct generation_event){ 0 };
		}
		if (event.event_kind != GENERATION_EVENT_TOKEN) {
			return event;
		}
		if (token_out != NULL) {
			*token_out = event.token_id;
		}
	}
}

static void prefilling(struct inference_engine *engine, uint32_t kept,
		       uint32_t count)
{
	const struct generation_command_record command = {
		.new_token_ids = tokens + kept,
		.kept_token_count = kept,
		.new_token_count = count - kept,
		.sampler_top_p = 1.0f
	};
	expect(engine_submit(engine, &command) == STATUS_OK,
	       "prefill submitted");
	expect(final_taken(engine, NULL).event_kind ==
		       GENERATION_EVENT_FINISHED_AT_LIMIT,
	       "prefill completed");
}

/* The snapshots' folder of the last store opened, <directory>/v5/<identity> (server_sessions.c) */
static char store_folder[PATH_CAPACITY];

/* The bytes of the store's files, one being written among them. */
static uint64_t snapshot_bytes(void)
{
	char path[ENTRY_PATH_BYTES];
	DIR *const listing = opendir(store_folder);
	uint64_t bytes = 0;
	for (const struct dirent *entry = listing != NULL ? readdir(listing) :
							    NULL;
	     entry != NULL; entry = readdir(listing)) {
		struct stat status;
		(void)snprintf(path, sizeof(path), "%s/%s", store_folder,
			       entry->d_name);
		bytes += stat(path, &status) == 0 && S_ISREG(status.st_mode) ?
				 (uint64_t)status.st_size :
				 0u;
	}
	if (listing != NULL)
		(void)closedir(listing);
	return bytes;
}

/* The size of the store's disk; 0: it has room for all */
static uint64_t disk_bytes;

/* The program's own stands in for the C library's: a full disk writes nothing more. */
ssize_t pwrite(int descriptor, const void *bytes, size_t byte_count,
	       off_t place)
{
	struct stat status;
	const off_t end = place + (off_t)byte_count;
	if (disk_bytes != 0 && fstat(descriptor, &status) == 0 &&
	    end > status.st_size &&
	    snapshot_bytes() + (uint64_t)(end - status.st_size) > disk_bytes) {
		errno = ENOSPC;
		return -1;
	}
	return syscall(SYS_pwrite64, descriptor, bytes, byte_count, place);
}

static void store_opened(struct http_server *server,
			 struct inference_engine *engine, const char *directory)
{
	*server = (struct http_server){
		.engine = engine,
		.histories = histories,
		.session_save_tokens = SERVER_DEFAULT_SAVE_TOKENS,
		.session_load_tokens = SERVER_DEFAULT_LOAD_TOKENS,
		.session_idle_save_seconds = SERVER_DEFAULT_IDLE_SAVE_SECONDS,
		.session_directory = directory,
		.session_directory_bytes = SNAPSHOT_BUDGET
	};
	expect(engine_describe(engine, &server->description) == STATUS_OK &&
		       server_tables(server) == STATUS_OK,
	       "engine described, the run's tables");
	const struct engine_model_numbers *const model =
		engine_model_numbers_of(engine);
	if (model != NULL) /* as the server's start takes them */
		server->model = *model;
	if (server->slot_histories != NULL)
		server->slot_histories[0].cache_namespace.byte_count = 1;
	expect(server_sessions_open(server) == STATUS_OK &&
		       server->store != NULL,
	       "session store opens");
	if (server->store != NULL)
		memcpy(store_folder, server->store->directory,
		       sizeof(store_folder));
}

static void store_closed(struct http_server *server)
{
	server_sessions_close(server);
	server_tables_free(server);
}

/* The slot's session command to its end, as the server's loop drives it, and the folder's work behind it. Its final
 * event from the engine is told to the store as is_refused, a failure of this host's memory; it is a failed one when
 * the command never reached the engine, without a tag. It ends at time 0: an idle save may begin at IDLE_TIME. */
static struct generation_event store_command_driven(struct http_server *server,
						    bool is_refused)
{
	struct generation_event final = { .event_kind =
						  GENERATION_EVENT_FAILED };
	const double until = folder_seconds() + DRIVEN_SECONDS;
	int descriptor = -1;
	expect(engine_event_descriptor(server->engine, &descriptor) ==
		       STATUS_OK,
	       "event descriptor");
	while (server->active[0].file != NULL ||
	       folder_waits_since(server->store->folder) != 0.0) {
		struct pollfd entries[] = {
			{ descriptor, POLLIN, 0 },
			{ server_sessions_descriptor(server), POLLIN, 0 }
		};
		struct generation_event event = { 0 };
		bool available = false;
		(void)poll(entries, sizeof(entries) / sizeof(entries[0]), 1);
		if (engine_next_event(server->engine, &event, &available) !=
			    STATUS_OK ||
		    folder_seconds() > until) {
			expect(false, "a session command ends in its time");
			break;
		}
		if (available) {
			final = event;
			event.event_kind = is_refused ? GENERATION_EVENT_FAILED :
							event.event_kind;
			event.status = is_refused ?
					       (uint32_t)STATUS_OUT_OF_MEMORY :
					       event.status;
			if (server_session_final(server, 0, &event))
				server_command_ended(server, 0, false, 0.0);
		}
		server_sessions_polled(server, 0.0);
	}
	return final;
}

static struct generation_event store_command_ended(struct http_server *server)
{
	return store_command_driven(server, false);
}

static void store_command_finished(struct http_server *server)
{
	expect(store_command_ended(server).event_kind ==
		       GENERATION_EVENT_FINISHED_AT_LIMIT,
	       "session command succeeds");
}

static void store_save_begun(struct http_server *server, uint32_t count)
{
	struct session_state state = { 0 };
	double nearest = IDLE_TIME;
	expect(engine_session_state(server->engine, 0, &state) == STATUS_OK,
	       "idle slot state");
	memcpy(histories, tokens, (size_t)count * sizeof(uint32_t));
	server->slot_histories[0] =
		(struct slot_history){ .token_count = count,
				       .processed_count = count,
				       .cache_namespace = { .byte_count = 1 },
				       .reach_count = state.reach_count };
	memcpy(server->slot_histories[0].image_identity, saved_images,
	       sizeof(saved_images));
	server_sessions_idle(server, IDLE_TIME, &nearest);
	expect(server->active[0].token_ids != NULL, "idle save begins");
}

static void store_saved(struct http_server *server, uint32_t count)
{
	store_save_begun(server, count);
	if (server->active[0].token_ids != NULL) {
		store_command_finished(server);
	}
}

static uint32_t snapshots_counted(uint32_t *first_reach, uint32_t *decoder_from)
{
	char path[ENTRY_PATH_BYTES];
	DIR *const listing = opendir(store_folder);
	uint32_t count = 0;
	expect(listing != NULL, "the store's directory exists");
	for (const struct dirent *entry = listing != NULL ? readdir(listing) :
							    NULL;
	     entry != NULL; entry = readdir(listing)) {
		if (strstr(entry->d_name, ".snapshot") != NULL) {
			struct test_snapshot_head head = { 0 };
			(void)snprintf(path, sizeof(path), "%s/%s",
				       store_folder, entry->d_name);
			const int descriptor = open(path, O_RDONLY | O_CLOEXEC);
			expect(descriptor >= 0 &&
				       read(descriptor, &head, sizeof(head)) ==
					       (ssize_t)sizeof(head),
			       "snapshot head");
			expect(head.version == SNAPSHOT_VERSION,
			       "snapshot records the store's version");
			if (head.token_count == FIRST_COUNT &&
			    first_reach != NULL) {
				*first_reach = head.reach_count;
			}
			if (decoder_from != NULL) {
				*decoder_from = head.decoder_from;
			}
			if (descriptor >= 0) {
				(void)close(descriptor);
			}
			count++;
		}
	}
	if (listing != NULL) {
		expect(closedir(listing) == 0, "the store's directory closes");
	}
	return count;
}

/* nftw's callback: every entry goes, a directory after what it holds */
static int entry_removed(const char *path, const struct stat *status, int kind,
			 struct FTW *place)
{
	(void)status;
	(void)kind;
	(void)place;
	return remove(path);
}

static void directory_removed(const char *directory)
{
	expect(nftw(directory, entry_removed, WALK_DESCRIPTORS,
		    FTW_DEPTH | FTW_PHYS) == 0,
	       "test directory removed");
}

static void test_snapshot_replacement(void)
{
	/* Keep a valid indexed entry, then replace its namespace or token bytes on disk. */
	for (unsigned changes_tokens = 0; changes_tokens <= 1;
	     changes_tokens++) {
		char directory[] = "/tmp/anemone_snapshot_replacement_XXXXXX";
		char path[ENTRY_PATH_BYTES];
		struct inference_engine *engine = NULL;
		struct http_server server;
		expect(mkdtemp(directory) != NULL,
		       "replacement directory created");
		test_serving_set_cone(0);
		test_serving_set_function_model(false, 0);
		expect(test_serving_open(CONTEXT, scripts, 1, &engine) ==
			       STATUS_OK,
		       "replacement engine opens");
		store_opened(&server, engine, directory);
		prefilling(engine, 0, FIRST_COUNT);
		store_saved(&server, FIRST_COUNT);
		DIR *const listing = opendir(store_folder);
		bool changed = false;
		for (const struct dirent *entry =
			     listing != NULL ? readdir(listing) : NULL;
		     entry != NULL; entry = readdir(listing)) {
			if (strstr(entry->d_name, ".snapshot") == NULL) {
				continue;
			}
			(void)snprintf(path, sizeof(path), "%s/%s",
				       store_folder, entry->d_name);
			const int descriptor = open(path, O_RDWR | O_CLOEXEC);
			struct snapshot_head head = { 0 };
			changed = descriptor >= 0 &&
				  pread(descriptor, &head, sizeof(head), 0) ==
					  (ssize_t)sizeof(head);
			if (changed && changes_tokens != 0) {
				/* another session's file, whole with its digest */
				uint32_t others[FIRST_COUNT];
				memcpy(others, tokens, sizeof(others));
				others[0] ^= 1u;
				head.digest =
					snapshot_head_digest(&head, others);
				changed = head.token_count == FIRST_COUNT &&
					  pwrite(descriptor, &head,
						 sizeof(head),
						 0) == (ssize_t)sizeof(head) &&
					  pwrite(descriptor, others,
						 sizeof(others),
						 (off_t)sizeof(head)) ==
						  (ssize_t)sizeof(others);
			} else if (changed) {
				head.cache_namespace.bytes[0] =
					SERVER_CACHE_USER;
				changed = pwrite(descriptor, &head,
						 sizeof(head),
						 0) == (ssize_t)sizeof(head);
			}
			if (descriptor >= 0) {
				(void)close(descriptor);
			}
			break;
		}
		if (listing != NULL) {
			(void)closedir(listing);
		}
		expect(changed,
		       "indexed snapshot file changed after admission");
		expect(server_session_before(&server, 0, tokens,
					     PREFIX_COUNT + 1u, 0) &&
			       store_command_ended(&server).request_tag == 0,
		       "a changed namespace or token prefix is refused before engine load");
		expect(server.store->snapshot_count == 0 &&
			       snapshots_counted(NULL, NULL) == 1,
		       "a replaced file is forgotten without deleting another identity's file");
		store_closed(&server);
		test_serving_close();
		directory_removed(directory);
	}
}

static void test_snapshot_coverage(void)
{
	char directory[] = "/tmp/anemone_snapshot_coverage_XXXXXX";
	struct inference_engine *engine = NULL;
	struct http_server server;
	uint32_t first_reach = 0;
	expect(mkdtemp(directory) != NULL, "coverage directory created");
	test_serving_set_cone(0);
	test_serving_set_function_model(false, 0);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK,
	       "coverage engine opens");
	store_opened(&server, engine, directory);
	prefilling(engine, 0, FIRST_COUNT);
	store_saved(&server, FIRST_COUNT);
	prefilling(engine, 0, FAR_REACH);
	prefilling(engine, FIRST_COUNT - TEST_KEPT_GRANULE, FIRST_COUNT);
	store_saved(&server, FIRST_COUNT);
	expect(snapshots_counted(&first_reach, NULL) == 1 &&
		       first_reach == FIRST_COUNT,
	       "an identical prefix retains the snapshot with the lower reach");
	prefilling(engine, FIRST_COUNT - TEST_KEPT_GRANULE, LONGER_COUNT);
	store_saved(&server, LONGER_COUNT);
	expect(snapshots_counted(&first_reach, NULL) == SERVING_PAIR_ROWS &&
		       first_reach == FIRST_COUNT,
	       "a longer snapshot preserves an older snapshot's earlier reusable prefixes");
	store_closed(&server);
	store_opened(&server, engine, directory);
	uint8_t different_image[SERVER_IMAGE_IDENTITY_BYTES] = { 1 };
	expect(!server_session_before_images(&server, 0, tokens,
					     PREFIX_COUNT + 1u, 0,
					     different_image),
	       "a byte-identical token prefix with another image digest cannot load a snapshot");
	expect(server_session_before(&server, 0, tokens, PREFIX_COUNT + 1u, 0),
	       "the earlier prefix loads");
	expect(server.active[0].prompt_token_count == FIRST_COUNT &&
		       server.active[0].reach_count == FIRST_COUNT,
	       "the retained snapshot serves the prefix outside the replacement's interval");
	if (server.active[0].token_ids != NULL) {
		store_command_finished(&server);
	}
	static const uint8_t same_image[SERVER_IMAGE_IDENTITY_BYTES] = { 0 };
	expect(server_prefix_kept(&server, 0, tokens, PREFIX_COUNT + 1u,
				  same_image) != 0,
	       "matching tokens and image digest retain a reusable in-memory prefix");
	expect(server_prefix_kept(&server, 0, tokens, PREFIX_COUNT + 1u,
				  different_image) == 0,
	       "another image digest never retains that in-memory prefix");
	const uint32_t enabled_kept = server_prefix_kept(
		&server, 0, tokens, PREFIX_COUNT + 1u, same_image);
	server.disable_prefix_reuse = true;
	expect(server_prefix_kept(&server, 0, tokens, PREFIX_COUNT + 1u,
				  same_image) == 0 &&
		       server_prefix_kept(&server, 0, tokens, PREFIX_COUNT + 1u,
					  different_image) == 0,
	       "disabled GPU prefix reuse keeps no shared BOS, role or prompt tokens");
	server.disable_prefix_reuse = false;
	expect(enabled_kept != 0 &&
		       server_prefix_kept(&server, 0, tokens, PREFIX_COUNT + 1u,
					  same_image) == enabled_kept,
	       "the default prefix policy is unchanged after the explicit disabled control");
	uint8_t image_bytes[] = { 'a', 'b', 'c' };
	struct chat_images images = { .count = 1 };
	images.images[0].bytes = image_bytes;
	images.images[0].byte_count = sizeof(image_bytes);
	uint8_t cmp_identity[CHAT_IMAGE_IDENTITY_BYTES] = { 0 },
		pro_identity[CHAT_IMAGE_IDENTITY_BYTES] = { 0 };
	expect(test_images_identity(&images, ARITHMETIC_CLASS_SM_80,
				    cmp_identity) == STATUS_OK &&
		       test_images_identity(&images,
					    ARITHMETIC_CLASS_SM_120_NATIVE,
					    pro_identity) == STATUS_OK,
	       "same image bytes have identities for each encoder arithmetic class");
	memcpy(server.slot_histories[0].image_identity, cmp_identity,
	       sizeof(cmp_identity));
	expect(server_prefix_kept(&server, 0, tokens, PREFIX_COUNT + 1u,
				  cmp_identity) != 0 &&
		       server_prefix_kept(&server, 0, tokens, PREFIX_COUNT + 1u,
					  pro_identity) == 0,
	       "identical image bytes reuse their matching encoder arithmetic and reject another class");
	store_closed(&server);
	test_serving_close();
	directory_removed(directory);
}

static void test_version_isolation(void)
{
	char directory[] = "/tmp/anemone_snapshot_versions_XXXXXX";
	char path[PATH_BYTES];
	char unscoped_directory[PATH_BYTES], unscoped_path[PATH_BYTES];
	static const char unscoped_bytes[] =
		"unscoped version-three snapshot fixture";
	struct inference_engine *engine = NULL;
	struct http_server server;
	struct test_snapshot_head head = { .version = LEGACY_VERSION };
	memcpy(head.magic, "anemone snapshot", SNAPSHOT_MAGIC_BYTES);
	expect(mkdtemp(directory) != NULL, "version directory created");
	(void)snprintf(unscoped_directory, sizeof(unscoped_directory), "%s/v3",
		       directory);
	(void)snprintf(unscoped_path, sizeof(unscoped_path),
		       "%s/v3/unscoped.snapshot", directory);
	expect(mkdir(unscoped_directory, S_IRWXU) == 0,
	       "old unscoped snapshot directory");
	const int unscoped =
		open(unscoped_path, O_WRONLY | O_CREAT | O_CLOEXEC, FILE_MODE);
	expect(unscoped >= 0 && write(unscoped, unscoped_bytes,
				      sizeof(unscoped_bytes)) ==
					(ssize_t)sizeof(unscoped_bytes),
	       "unscoped snapshot marker");
	if (unscoped >= 0) {
		expect(close(unscoped) == 0, "unscoped marker closes");
	}
	(void)snprintf(path, sizeof(path), "%s/rollback.snapshot", directory);
	const int descriptor =
		open(path, O_WRONLY | O_CREAT | O_CLOEXEC, FILE_MODE);
	expect(descriptor >= 0 && write(descriptor, &head, sizeof(head)) ==
					  (ssize_t)sizeof(head),
	       "legacy file written");
	if (descriptor >= 0) {
		expect(close(descriptor) == 0, "legacy file closes");
	}
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK,
	       "version engine opens");
	store_opened(&server, engine, directory);
	expect(!server_session_before(&server, 0, tokens, FIRST_COUNT, 0),
	       "old unscoped snapshots cannot supply scoped state");
	store_closed(&server);
	struct stat status;
	expect(stat(path, &status) == 0 &&
		       status.st_size == (off_t)sizeof(head),
	       "production's version one file survives");
	const int restored = open(path, O_RDONLY | O_CLOEXEC);
	struct test_snapshot_head after = { 0 };
	expect(restored >= 0 &&
		       read(restored, &after, sizeof(after)) ==
			       (ssize_t)sizeof(after) &&
		       memcmp(&head, &after, sizeof(head)) == 0,
	       "legacy snapshot bytes unchanged for rollback");
	if (restored >= 0) {
		(void)close(restored);
	}
	expect(unlink(path) == 0, "legacy test file removed");
	char unscoped_after[sizeof(unscoped_bytes)] = { 0 };
	const int old_file = open(unscoped_path, O_RDONLY | O_CLOEXEC);
	expect(old_file >= 0 &&
		       read(old_file, unscoped_after, sizeof(unscoped_after)) ==
			       (ssize_t)sizeof(unscoped_after) &&
		       memcmp(unscoped_after, unscoped_bytes,
			      sizeof(unscoped_bytes)) == 0,
	       "the version-three namespace-less snapshot remains byte-for-byte untouched");
	if (old_file >= 0) {
		expect(close(old_file) == 0,
		       "unscoped preserved marker closes");
	}
	expect(unlink(unscoped_path) == 0 && rmdir(unscoped_directory) == 0,
	       "unscoped test fixture removed");
	test_serving_close();
	directory_removed(directory);
}

/* FRONT rows leave the decoder boundary beyond the cancelled prefix. Saving the prefix must preserve that fact:
 * continuing its entire prefix still needs cone replay before a draw, as a fresh prefill's bits demonstrate. */
static void test_cancelled_prefill(void)
{
	char directory[] = "/tmp/anemone_snapshot_cancelled_XXXXXX";
	struct inference_engine *engine = NULL;
	struct http_server server;
	struct session_state saved = { 0 }, loaded = { 0 };
	uint32_t saved_decoder = 0, resumed_token = UINT32_MAX,
		 fresh_token = UINT32_MAX;
	expect(mkdtemp(directory) != NULL,
	       "cancelled prefill directory created");
	test_serving_set_cone(CONE_ROWS);
	test_serving_set_ring(TEST_MODEL_RING_SLOTS, TEST_MODEL_WINDOW);
	test_serving_set_function_model(true, 0);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK,
	       "cancelled prefill engine opens");
	store_opened(&server, engine, directory);
	test_serving_set_step_delay(STEP_DELAY);
	const struct generation_command_record command = {
		.new_token_ids = tokens,
		.new_token_count = CANCEL_PROMPT,
		.generated_token_limit = 1,
		.sampler_top_p = 1.0f
	};
	expect(engine_submit(engine, &command) == STATUS_OK,
	       "long prefill begins");
	for (uint32_t attempt = 0;
	     attempt < WAIT_ATTEMPTS &&
	     test_serving_front_rows_seen() < SAVE_MINIMUM;
	     attempt++) {
		const struct timespec pause = { 0, WAIT_PAUSE };
		expect(nanosleep(&pause, NULL) == 0, "waiting for FRONT rows");
	}
	expect(test_serving_front_rows_seen() >= SAVE_MINIMUM &&
		       engine_cancel(engine, 0) == STATUS_OK,
	       "cancel after enough FRONT rows to save");
	const struct generation_event cancelled = final_taken(engine, NULL);
	const uint32_t count = cancelled.session_token_count;
	expect(cancelled.event_kind == GENERATION_EVENT_CANCELLED &&
		       test_serving_rows_seen() == 0,
	       "prefill cancelled before any decoder rows");
	expect(engine_session_state(engine, 0, &saved) == STATUS_OK &&
		       saved.decoder_from > count,
	       "the actual decoder boundary is beyond the processed prefix");
	store_saved(&server, count);
	expect(snapshots_counted(NULL, &saved_decoder) == 1 &&
		       saved_decoder == saved.decoder_from,
	       "the snapshot head persists the real decoder boundary");
	store_closed(&server);
	test_serving_close();
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK,
	       "engine restarts after cancellation");
	store_opened(&server, engine, directory);
	expect(server_session_before(&server, 0, tokens, count + 1u, 0),
	       "cancelled prefix snapshot selected");
	if (server.active[0].token_ids != NULL) {
		store_command_finished(&server);
	}
	expect(engine_session_state(engine, 0, &loaded) == STATUS_OK &&
		       loaded.decoder_from == saved.decoder_from,
	       "load restores the boundary beyond its token count");
	expect(server.slot_histories[0].from_snapshot &&
		       server.slot_histories[0].cold_prompt_count == 0,
	       "a real snapshot load retains unknown cold provenance for the exact policy");
	const struct generation_command_record continued = {
		.new_token_ids = tokens + count,
		.kept_token_count = count,
		.new_token_count = 1,
		.generated_token_limit = 1,
		.sampler_top_p = 1.0f
	};
	expect(engine_submit(engine, &continued) == STATUS_OK,
	       "entire loaded prefix kept");
	expect(final_taken(engine, &resumed_token).status == STATUS_OK &&
		       test_serving_rows_seen() > 1,
	       "a short continuation replays the decoder cone");
	store_closed(&server);
	test_serving_close();
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK,
	       "fresh reference engine opens");
	const struct generation_command_record fresh = {
		.new_token_ids = tokens,
		.new_token_count = count + 1u,
		.generated_token_limit = 1,
		.sampler_top_p = 1.0f
	};
	expect(engine_submit(engine, &fresh) == STATUS_OK,
	       "fresh prefill submitted");
	expect(final_taken(engine, &fresh_token).status == STATUS_OK &&
		       resumed_token == fresh_token,
	       "snapshot continuation draws the fresh prefill's exact token");
	test_serving_close();
	test_serving_set_cone(0);
	test_serving_set_ring(TEST_SERVING_STATE_POSITIONS,
			      TEST_SERVING_WINDOW);
	test_serving_set_function_model(false, 0);
	directory_removed(directory);
}

static void test_exact_prefix_policy(void)
{
	const uint32_t prompt = LINEAR_MAXIMUM_ROWS + 1u,
		       boundary = prompt - 1u;
	static const uint8_t no_image[SERVER_IMAGE_IDENTITY_BYTES] = { 0 };
	struct http_server server = {
		.histories = histories,
		.exact_prefix_reuse = true,
		.description = { .context_token_limit = CONTEXT,
				 .session_slot_count = 1 },
		.model = test_engine_model_numbers
	};
	/* the run's per-slot tables, as a run starts them (server_tables) */
	if (server_tables(&server) != STATUS_OK) {
		expect(false, "the server takes its tables for one slot");
		return;
	}
	memcpy(histories, tokens, (size_t)prompt * sizeof(*tokens));
	struct slot_history *const history = &server.slot_histories[0];
	*history = (struct slot_history){ .token_count = prompt,
					  .processed_count = boundary,
					  .reach_count = prompt };
	expect(server_prefix_kept(&server, 0, tokens, prompt, no_image) == 0,
	       "unknown numerical provenance declines an otherwise matching repeat");
	history->cold_prompt_count = prompt;
	expect(server_prefix_kept(&server, 0, tokens, prompt, no_image) ==
		       boundary,
	       "same cold plan retains every row before the final THIN row at a closed pair");
	history->decoder_from = boundary + 1u;
	expect(server_prefix_kept(&server, 0, tokens, prompt, no_image) == 0,
	       "a stale decoder boundary cannot cause an unplanned cone replay");
	history->decoder_from = 0;
	history->cold_prompt_count = prompt - 1u;
	expect(server_prefix_kept(&server, 0, tokens, prompt - 1u, no_image) ==
		       0,
	       "an even-length prompt has no closed pair immediately before its final row");
	history->cold_prompt_count = prompt;
	tokens[SERVING_PAIR_ROWS]++;
	expect(server_prefix_kept(&server, 0, tokens, prompt, no_image) == 0,
	       "a partial shared prefix cannot substitute for a complete cold prompt boundary");
	server.exact_prefix_reuse = false;
	expect(server_prefix_kept(&server, 0, tokens, prompt, no_image) ==
		       SERVING_PAIR_ROWS,
	       "the old shared-prefix policy remains selectable");
	server.prefix_reuse_tokens = SERVING_PAIR_ROWS + 1u;
	expect(server_prefix_kept(&server, 0, tokens, prompt, no_image) == 0,
	       "a kept prefix shorter than --prefix_reuse_tokens is read again with the prompt");
	server.prefix_reuse_tokens = SERVING_PAIR_ROWS;
	expect(server_prefix_kept(&server, 0, tokens, prompt, no_image) ==
		       SERVING_PAIR_ROWS,
	       "a kept prefix of --prefix_reuse_tokens is reused");
	server.prefix_reuse_tokens = 0;
	server.exact_prefix_reuse = true;
	tokens[SERVING_PAIR_ROWS]--;
	history->processed_count--;
	expect(server_prefix_kept(&server, 0, tokens, prompt, no_image) == 0,
	       "a cancelled prefill that did not process the boundary declines reuse");
	history->processed_count++;
	history->from_snapshot = true;
	expect(server_prefix_kept(&server, 0, tokens, prompt, no_image) == 0,
	       "imported state cannot manufacture cold-plan provenance");
	history->from_snapshot = false;
	uint8_t image[SERVER_IMAGE_IDENTITY_BYTES] = { 1 };
	memcpy(history->image_identity, image, sizeof(image));
	expect(server_prefix_kept(&server, 0, tokens, prompt, image) == 0,
	       "image reuse remains cold until its plan provenance is represented");
	memset(history->image_identity, 0, sizeof(history->image_identity));
	history->reach_count = boundary + TEST_KEPT_LAG + 1u;
	history->checkpoint_count = boundary - TEST_KEPT_GRANULE;
	expect(server_prefix_kept(&server, 0, tokens, prompt, no_image) == 0,
	       "an older checkpoint cannot bypass the exact boundary rule");
	history->checkpoint_count = boundary;
	expect(server_prefix_kept(&server, 0, tokens, prompt, no_image) ==
		       boundary,
	       "the exact prompt checkpoint remains reusable beyond ordinary ring reach");
	server.disable_prefix_reuse = true;
	expect(server_prefix_kept(&server, 0, tokens, prompt, no_image) == 0,
	       "explicit zero reuse still overrides the exact policy");
	server_tables_free(&server);
}

/* The elastic pool's reclaim (server.c's room_made) saves an idle session before it drops it: with no store, or with
 * too little unsaved, the slot goes at once; a session worth a save is saved first, the request waiting while the save
 * holds the store; then the slot goes, and the session's next turn loads its snapshot with its own boundary. */
static void test_saving_before_drop(void)
{
	char directory[] = "/tmp/anemone_snapshot_drop_XXXXXX";
	struct inference_engine *engine = NULL;
	struct http_server server;
	struct session_state saved = { 0 }, loaded = { 0 };
	expect(mkdtemp(directory) != NULL, "drop directory created");
	test_serving_set_cone(0);
	test_serving_set_function_model(false, 0);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK,
	       "drop engine opens");
	store_opened(&server, engine, directory);
	prefilling(engine, 0, FIRST_COUNT);
	expect(engine_session_state(engine, 0, &saved) == STATUS_OK,
	       "drop slot state");
	memcpy(histories, tokens, (size_t)FIRST_COUNT * sizeof(uint32_t));
	server.slot_histories[0] =
		(struct slot_history){ .token_count = FIRST_COUNT,
				       .processed_count = FIRST_COUNT,
				       .cache_namespace = { .byte_count = 1 },
				       .reach_count = saved.reach_count };
	struct session_store *const store = server.store;
	server.store = NULL;
	expect(!server_session_saving_before_drop(&server, 0),
	       "no store: the slot goes at once");
	server.store = store;
	expect(server_session_saving_before_drop(&server, 0) &&
		       server.active[0].token_ids != NULL,
	       "a session worth a save is saved before its drop");
	expect(server_session_saving_before_drop(&server, 0),
	       "the request waits while the save holds the store");
	if (server.active[0].token_ids != NULL) {
		store_command_finished(&server);
	}
	expect(!server_session_saving_before_drop(&server, 0) &&
		       snapshots_counted(NULL, NULL) == 1,
	       "saved: the slot may go, its snapshot kept");
	expect(server.live.pool_spill_bytes != 0 &&
		       server.live.pool_spill_bytes == snapshot_bytes(),
	       "the save before the drop counts its file's bytes");
	expect(engine_session_drop(engine, 0) == STATUS_OK,
	       "the idle session dropped");
	expect(server_session_spilled(&server, 0),
	       "the dropped session's snapshot is marked spilled");
	server.slot_histories[0] =
		(struct slot_history){ .cache_namespace = { .byte_count = 1 } };
	expect(!server_session_saving_before_drop(&server, 0) &&
		       !server_session_spilled(&server, 0),
	       "a dropped slot has nothing to save or spill");
	expect(server_session_before(&server, 0, tokens, FIRST_COUNT + 1u, 0) &&
		       server.active[0].operation == SESSION_LOAD &&
		       server.active[0].from_spill,
	       "the dropped session's next turn loads its snapshot");
	if (server.active[0].token_ids != NULL) {
		store_command_finished(&server);
	}
	expect(engine_session_state(engine, 0, &loaded) == STATUS_OK &&
		       loaded.decoder_from == saved.decoder_from &&
		       server.slot_histories[0].from_snapshot &&
		       server.live.pool_spill_loads == 1,
	       "the load restores the dropped session's boundary, counted");
	store_closed(&server);
	test_serving_close();
	directory_removed(directory);
}

/* The elastic pool's spill count (server_session_spilled): a dropped session's every prefix snapshot is marked, so
 * its next turn's load counts once whichever of them it takes (the shorter one here: the turn's prompt ends inside
 * it), and that load clears every mark of the session: a later load of another of them is no second spill load. */
static void test_spill_lineage(void)
{
	char directory[] = "/tmp/anemone_snapshot_lineage_XXXXXX";
	struct inference_engine *engine = NULL;
	struct http_server server;
	expect(mkdtemp(directory) != NULL, "lineage directory created");
	test_serving_set_cone(0);
	test_serving_set_function_model(false, 0);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK,
	       "lineage engine opens");
	store_opened(&server, engine, directory);
	prefilling(engine, 0, FIRST_COUNT);
	store_saved(&server, FIRST_COUNT);
	prefilling(engine, 0, FAR_REACH);
	prefilling(engine, FIRST_COUNT - TEST_KEPT_GRANULE, FIRST_COUNT);
	store_saved(&server, FIRST_COUNT);
	prefilling(engine, FIRST_COUNT - TEST_KEPT_GRANULE, LONGER_COUNT);
	store_saved(&server, LONGER_COUNT);
	expect(snapshots_counted(NULL, NULL) == SERVING_PAIR_ROWS,
	       "two snapshots of one session");
	expect(engine_session_drop(engine, 0) == STATUS_OK &&
		       server_session_spilled(&server, 0),
	       "the dropped session is spilled");
	server.slot_histories[0] =
		(struct slot_history){ .cache_namespace = { .byte_count = 1 } };
	expect(server_session_before(&server, 0, tokens, PREFIX_COUNT + 1u,
				     0) &&
		       server.active[0].prompt_token_count == FIRST_COUNT &&
		       server.active[0].from_spill,
	       "its next turn loads the shorter snapshot, a spill load");
	if (server.active[0].token_ids != NULL) {
		store_command_finished(&server);
	}
	bool marked = false;
	for (uint32_t index = 0;
	     server.store != NULL && index < server.store->snapshot_count;
	     index++)
		marked = marked || server.store->snapshots[index].spilled;
	expect(server.live.pool_spill_loads == 1 && !marked,
	       "one spill load counted, and the session's every mark gone: a later load is no second one");
	store_closed(&server);
	test_serving_close();
	directory_removed(directory);
}

static bool file_written(const char *path, const void *bytes, size_t count)
{
	const int descriptor =
		open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, FILE_MODE);
	const bool is_written = descriptor >= 0 &&
				write(descriptor, bytes, count) ==
					(ssize_t)count;
	return descriptor >= 0 && close(descriptor) == 0 && is_written;
}

/* The store's only snapshot file */
static void snapshot_path(char path[ENTRY_PATH_BYTES])
{
	DIR *const listing = opendir(store_folder);
	path[0] = '\0';
	for (const struct dirent *entry = listing != NULL ? readdir(listing) :
							    NULL;
	     entry != NULL; entry = readdir(listing))
		if (strstr(entry->d_name, SNAPSHOT_SUFFIX) != NULL)
			(void)snprintf(path, ENTRY_PATH_BYTES, "%s/%s",
				       store_folder, entry->d_name);
	if (listing != NULL)
		(void)closedir(listing);
}

/* One byte of the file at path changed, at offset from its start, or from its end for an offset below 0 */
static bool byte_changed(const char *path, off_t offset)
{
	const int descriptor = open(path, O_RDWR | O_CLOEXEC);
	unsigned char byte = 0;
	const off_t place = descriptor < 0 ?
				    -1 :
				    lseek(descriptor, offset,
					  offset < 0 ? SEEK_END : SEEK_SET);
	bool is_changed = place >= 0 && pread(descriptor, &byte, 1, place) == 1;
	byte ^= 1u;
	is_changed = is_changed && pwrite(descriptor, &byte, 1, place) == 1;
	return descriptor >= 0 && close(descriptor) == 0 && is_changed;
}

/* A saved session whose file changed while no server ran. Damage to the head or the tokens is seen when the next
 * server opens the store, damage to the payload when the session loads: the file goes and the prompt is computed, as
 * if nothing had been saved. A file of other weights is no damage: it stays. */
/* A snapshot's file in the store's folder, by name */
static bool store_path(const char *name, char path[PATH_CAPACITY])
{
	return snprintf(path, PATH_CAPACITY, "%s/%s%s", store_folder, name,
			SNAPSHOT_SUFFIX) < (int)PATH_CAPACITY;
}

/* count stand-ins of another namespace, which no save covers, a file each; the one at aside set aside */
static void stand_ins_added(struct session_store *store, uint32_t count,
			    uint32_t aside)
{
	char path[PATH_CAPACITY];
	for (uint32_t index = 0; store != NULL && index < count; index++) {
		struct snapshot *const one =
			&store->snapshots[store->snapshot_count];
		*one = (struct snapshot){
			.token_ids = calloc(1, sizeof(uint32_t)),
			.token_count = 1,
			.reach_count = 1,
			.file_bytes = 1,
			.last_used = ++store->uses,
			.cache_namespace = { .byte_count =
						     STAND_IN_NAMESPACE_BYTES },
			.is_set_aside = index == aside
		};
		(void)snprintf(one->name, sizeof(one->name), "stand_in_%02u",
			       index);
		expect(store_path(one->name, path) &&
			       file_written(path, "x", 1),
		       "a stand-in's file");
		store->snapshot_count++;
	}
}

/* The snapshots of count tokens (0: of any count) of the namespace of byte_count bytes */
static uint32_t snapshots_held(const struct session_store *store,
			       uint32_t byte_count, uint32_t count)
{
	uint32_t held = 0;
	for (uint32_t index = 0; store != NULL && index < store->snapshot_count;
	     index++) {
		const struct snapshot *const one = &store->snapshots[index];
		held += one->cache_namespace.byte_count == byte_count &&
					(count == 0 ||
					 one->token_count == count) ?
				1u :
				0u;
	}
	return held;
}

/* A full index (MOST_SNAPSHOTS files) takes a new snapshot: the least recently used goes, one set aside first. */
static void test_full_index(void)
{
	for (uint32_t set_aside = 0; set_aside <= 1u; set_aside++) {
		char directory[] = "/tmp/anemone_snapshot_full_XXXXXX";
		char path[PATH_CAPACITY];
		struct inference_engine *engine = NULL;
		struct http_server server;
		expect(mkdtemp(directory) != NULL,
		       "full-index directory created");
		test_serving_set_cone(0);
		test_serving_set_function_model(false, 0);
		expect(test_serving_open(CONTEXT, scripts, 1, &engine) ==
			       STATUS_OK,
		       "full-index engine opens");
		store_opened(&server, engine, directory);
		struct session_store *const store = server.store;
		const uint32_t aside = SET_ASIDE_STAND_IN;
		stand_ins_added(store, MOST_SNAPSHOTS,
				set_aside != 0 ? aside : MOST_SNAPSHOTS);
		prefilling(engine, 0, FIRST_COUNT);
		store_saved(&server, FIRST_COUNT);
		char gone[NAME_CAPACITY];
		(void)snprintf(gone, sizeof(gone), "stand_in_%02u",
			       set_aside != 0 ? aside : 0u);
		bool has_gone = false, has_new = false;
		for (uint32_t index = 0;
		     store != NULL && index < store->snapshot_count; index++) {
			has_gone = has_gone ||
				   strcmp(store->snapshots[index].name, gone) ==
					   0;
			has_new = has_new ||
				  store->snapshots[index]
						  .cache_namespace.byte_count ==
					  1;
		}
		expect(store != NULL &&
			       store->snapshot_count == MOST_SNAPSHOTS &&
			       has_new && !has_gone && store_path(gone, path) &&
			       access(path, F_OK) != 0,
		       "a full index keeps the new snapshot, its least recently used or set-aside one goes");
		store_closed(&server);
		test_serving_close();
		directory_removed(directory);
	}
}

/* A session that saves at each turn, a picture in every one, in an index the others fill: its own earlier files make
 * room, never the others', and it keeps its newest and the one before. A beginning that two sessions go on from is no
 * one's earlier file: the least recently used of the others goes. */
static void test_long_session(void)
{
	static uint32_t script_tokens[CONTEXT];
	memcpy(script_tokens, tokens, sizeof(tokens));
	for (uint32_t branches = 0; branches <= 1u; branches++) {
		char directory[] = "/tmp/anemone_snapshot_long_XXXXXX";
		char path[PATH_CAPACITY];
		struct inference_engine *engine = NULL;
		struct http_server server;
		expect(mkdtemp(directory) != NULL, "long directory created");
		test_serving_set_cone(0);
		test_serving_set_function_model(false, 0);
		expect(test_serving_open(CONTEXT, scripts, 1, &engine) ==
			       STATUS_OK,
		       "long engine opens");
		store_opened(&server, engine, directory);
		struct session_store *const store = server.store;
		stand_ins_added(store, MOST_SNAPSHOTS - SESSION_FILES,
				MOST_SNAPSHOTS);
		const uint32_t turns = branches != 0 ? SESSION_FILES + 1u :
						       SESSION_TURNS;
		uint32_t count = FIRST_COUNT;
		for (uint32_t turn = 0; turn < turns; turn++) {
			count = FIRST_COUNT +
				(branches != 0 && turn != 0 ? 1u : turn) *
					TURN_TOKENS;
			for (uint32_t row = FIRST_COUNT;
			     branches != 0 && row < count; row++)
				tokens[row] = turn; /* a branch each */
			saved_images[0] = (uint8_t)turn;
			prefilling(engine, 0, count);
			store_saved(&server, count);
		}
		memset(saved_images, 0, sizeof(saved_images));
		memcpy(tokens, script_tokens, sizeof(tokens));
		expect(store != NULL && store->snapshot_count == MOST_SNAPSHOTS,
		       "the index stays full");
		if (branches == 0)
			expect(snapshots_held(store, STAND_IN_NAMESPACE_BYTES,
					      0) ==
					       MOST_SNAPSHOTS - SESSION_FILES &&
				       snapshots_held(store, 1, count) == 1 &&
				       snapshots_held(store, 1,
						      count - TURN_TOKENS) == 1,
			       "a long session keeps its last two files and every other session's stays");
		else
			expect(snapshots_held(store, 1, FIRST_COUNT) == 1 &&
				       snapshots_held(store, 1, count) ==
					       SESSION_FILES &&
				       store_path("stand_in_00", path) &&
				       access(path, F_OK) != 0,
			       "a beginning that two sessions go on from stays, the least recently used file goes");
		store_closed(&server);
		test_serving_close();
		directory_removed(directory);
	}
}

/* The session that begins with this token saved; its file's name */
static void restart_session_saved(struct http_server *server, uint32_t first,
				  char name[NAME_CAPACITY])
{
	tokens[0] = first;
	prefilling(server->engine, 0, FIRST_COUNT);
	store_saved(server, FIRST_COUNT);
	const struct session_store *const store = server->store;
	uint32_t newest = 0;
	for (uint32_t index = 1; index < store->snapshot_count; index++)
		newest = store->snapshots[index].last_used >
					 store->snapshots[newest].last_used ?
				 index :
				 newest;
	(void)snprintf(name, NAME_CAPACITY, "%s",
		       store->snapshots[newest].name);
}

struct needed_case {
	const char *name;
	uint32_t others; /* snapshots besides the needed one's */
	bool is_budget; /* room for the needed and the new one alone */
	bool goes_on; /* the slot's session, longer, from the needed one's */
	uint32_t held; /* of the others, behind the save */
};

/* A request for the session of these tokens waits. */
static struct connection *request_waits(struct http_server *server)
{
	struct connection *const waiting = &server->connections[0];
	waiting->token_ids = tokens;
	waiting->token_count = FIRST_COUNT + 1u;
	waiting->cache_namespace.byte_count = 1;
	server->waiting[server->waiting_count++] = 0;
	return waiting;
}

/* The bytes of the store's files, and whether the one of a name is among them */
static uint64_t files_bytes(const struct session_store *store, const char *name,
			    bool *is_held)
{
	uint64_t total = 0;
	*is_held = false;
	for (uint32_t index = 0; index < store->snapshot_count; index++) {
		total += store->snapshots[index].file_bytes;
		*is_held = *is_held ||
			   strcmp(store->snapshots[index].name, name) == 0;
	}
	return total;
}

/* A request that comes back to a saved session waits for the save of its slot's own one, and its snapshot is the one to
 * go for it, past the most files or past the budget: another goes, and the request loads what it waited for. With no
 * other to go, only the budget can wait, and only until the next save: that one finds its room on a disk that holds
 * the budget and one file more. A request that leaves the queue while the save runs, its client gone or it refused,
 * spares nothing. */
static void needed_snapshot_kept(const struct needed_case *one, bool leaves)
{
	const uint32_t first_token = tokens[0];
	char directory[] = "/tmp/anemone_snapshot_needed_XXXXXX";
	char needed[NAME_CAPACITY], last[NAME_CAPACITY];
	struct inference_engine *engine = NULL;
	struct http_server server;
	expect(mkdtemp(directory) != NULL, one->name);
	test_serving_set_cone(0);
	test_serving_set_function_model(false, 0);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK,
	       "the needed snapshot's engine opens");
	store_opened(&server, engine, directory);
	struct session_store *const store = server.store;
	restart_session_saved(&server, first_token, needed);
	const uint64_t file_bytes = store->snapshots[0].file_bytes;
	stand_ins_added(store, one->others, MOST_SNAPSHOTS);
	if (one->is_budget)
		store->byte_budget = NEEDED_FILES * file_bytes -
				     (one->others != 0 ? 0u : 1u);
	/* the slot holds another session, or more of the needed one's, in no snapshot */
	const uint32_t slot_count =
		FIRST_COUNT + (one->goes_on ? BEHIND_TOKENS : 0u);
	tokens[0] = first_token + (one->goes_on ? 0u : 1u);
	prefilling(engine, 0, slot_count);
	memcpy(histories, tokens, slot_count * sizeof(uint32_t));
	server.slot_histories[0] =
		(struct slot_history){ .token_count = slot_count,
				       .processed_count = slot_count,
				       .cache_namespace = { .byte_count = 1 },
				       .reach_count = slot_count };
	tokens[0] = first_token;
	struct connection *const waiting = request_waits(&server);
	expect(server_session_before_namespace(&server, 0, waiting, 0) &&
		       server.active[0].operation == SESSION_SAVE,
	       "the slot's own session is saved first");
	if (leaves)
		server.waiting_count = 0;
	store_command_finished(&server);
	const uint32_t own = snapshots_held(store, 1, 0),
		       others = snapshots_held(store, STAND_IN_NAMESPACE_BYTES,
					       0);
	bool is_held = false;
	(void)files_bytes(store, needed, &is_held);
	if (leaves) {
		expect(own == 1u && others == one->others && !is_held,
		       "a request that left spares no snapshot");
	} else {
		expect(own == NEEDED_FILES && others == one->held,
		       "the needed one and the new one stay");
		const bool is_loading =
			server_session_before_namespace(&server, 0, waiting, 0);
		expect(is_loading &&
			       server.active[0].operation == SESSION_LOAD &&
			       strcmp(server.active[0].file->name, needed) == 0,
		       "the request loads the snapshot it waited for");
		if (is_loading)
			store_command_finished(&server);
		expect(server.slot_histories[0].token_count == FIRST_COUNT,
		       "and has its session");
	}
	server.waiting_count = 0;
	disk_bytes = one->is_budget ? store->byte_budget + file_bytes : 0;
	restart_session_saved(&server, first_token + NEEDED_FILES, last);
	disk_bytes = 0;
	expect(files_bytes(store, last, &is_held) <= store->byte_budget &&
		       is_held,
	       "the next save finds its room and keeps the budget");
	tokens[0] = first_token;
	waiting->token_ids = NULL;
	store_closed(&server);
	test_serving_close();
	directory_removed(directory);
}

static void test_needed_snapshot(void)
{
	static const struct needed_case cases[] = {
		{ "the most files", MOST_SNAPSHOTS - 1u, false, false,
		  MOST_SNAPSHOTS - NEEDED_FILES },
		{ "the budget", 1u, true, false, 0 },
		{ "the budget, the needed one alone", 0, true, false, 0 },
		{ "the budget, a turn begun again behind a longer one", 0, true,
		  true, 0 },
	};
	for (uint32_t at = 0; at < sizeof(cases) / sizeof(*cases); at++) {
		needed_snapshot_kept(&cases[at], false);
		needed_snapshot_kept(&cases[at], true);
	}
}

/* A server that starts with a folder past its budget, on a disk with room for the budget and one file more, saves its
 * first session: what is past the budget goes before the file is written, first a file that did not load. */
static void start_past_budget(bool is_refused)
{
	const uint32_t first_token = tokens[0];
	char directory[] = "/tmp/anemone_snapshot_past_XXXXXX";
	char name[NAME_CAPACITY];
	struct inference_engine *engine = NULL;
	struct http_server server;
	bool is_held = false;
	expect(mkdtemp(directory) != NULL, "past the budget: a directory");
	test_serving_set_cone(0);
	test_serving_set_function_model(false, 0);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK,
	       "past the budget: an engine");
	store_opened(&server, engine, directory);
	for (uint32_t index = 0; index < PAST_FILES; index++)
		restart_session_saved(&server, index, name);
	store_closed(&server);
	store_opened(&server, engine, directory);
	struct session_store *const store = server.store;
	expect(store->snapshot_count == PAST_FILES, "both sessions are found");
	store->byte_budget = store->snapshots[0].file_bytes;
	if (is_refused) {
		tokens[0] = 0; /* the first session, asked for */
		struct connection *const waiting = request_waits(&server);
		expect(server_session_before_namespace(&server, 0, waiting,
						       0) &&
			       server.active[0].operation == SESSION_LOAD,
		       "the first session is loaded");
		(void)store_command_driven(&server, true);
		server.waiting_count = 0;
		waiting->token_ids = NULL;
		expect(store->snapshot_count == PAST_FILES &&
			       server.slot_histories[0].token_count == 0,
		       "and refused: its file stays, set aside");
	}
	disk_bytes = PAST_FILES * store->byte_budget;
	restart_session_saved(&server, PAST_FILES, name);
	disk_bytes = 0;
	expect(files_bytes(store, name, &is_held) == store->byte_budget &&
		       is_held && snapshot_bytes() == store->byte_budget,
	       "the first save behind the start finds its room");
	tokens[0] = first_token;
	store_closed(&server);
	test_serving_close();
	directory_removed(directory);
}

static void test_start_past_budget(void)
{
	start_past_budget(false);
	start_past_budget(true);
}

/* A server's start knows no use of the snapshots it finds: the oldest file goes first past the budget, of files of one
 * time the first by name, whatever the order the directory lists them in. */
static void test_restart_order(void)
{
	char directory[] = "/tmp/anemone_snapshot_restart_XXXXXX";
	char names[RESTART_SESSIONS][NAME_CAPACITY], path[PATH_CAPACITY];
	const uint32_t first_token = tokens[0];
	struct inference_engine *engine = NULL;
	struct http_server server;
	expect(mkdtemp(directory) != NULL, "restart directory created");
	test_serving_set_cone(0);
	test_serving_set_function_model(false, 0);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK,
	       "restart engine opens");
	store_opened(&server, engine, directory);
	for (uint32_t index = 0; index < RESTART_SESSIONS; index++)
		restart_session_saved(&server, index, names[index]);
	for (uint32_t round = 0; round < RESTART_ROUNDS; round++) {
		const bool is_tied = round + 1u == RESTART_ROUNDS;
		uint32_t oldest = round;
		for (uint32_t index = 0; index < RESTART_SESSIONS; index++) {
			const time_t second =
				RESTART_SECONDS -
				(!is_tied && index == round ? 1 : 0);
			const struct timespec times[] = {
				{ .tv_sec = second }, { .tv_sec = second }
			};
			expect(store_path(names[index], path) &&
				       utimensat(AT_FDCWD, path, times, 0) == 0,
			       "a file's time");
			if (is_tied && strcmp(names[index], names[oldest]) < 0)
				oldest = index;
		}
		const uint64_t budget = snapshot_bytes();
		store_closed(&server);
		store_opened(&server, engine, directory);
		server.store->byte_budget = budget;
		expect(store_path(names[oldest], path), "the oldest file");
		restart_session_saved(&server, RESTART_SESSIONS + round,
				      names[oldest]);
		expect(server.store->snapshot_count == RESTART_SESSIONS &&
			       access(path, F_OK) != 0,
		       is_tied ? "of files of one time the first by name goes" :
				 "after a restart the oldest file goes first");
	}
	tokens[0] = first_token;
	store_closed(&server);
	test_serving_close();
	directory_removed(directory);
}

/* A file the server could not read at its start counts in the byte budget and goes first past it: a store whose
 * budget the new snapshot fills alone keeps the snapshot. */
static void test_unread_counted(void)
{
	char directory[] = "/tmp/anemone_snapshot_unread_XXXXXX";
	char path[PATH_CAPACITY];
	struct inference_engine *engine = NULL;
	struct http_server server;
	expect(mkdtemp(directory) != NULL, "unread directory created");
	test_serving_set_cone(0);
	test_serving_set_function_model(false, 0);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK,
	       "unread engine opens");
	store_opened(&server, engine, directory);
	struct session_store *const store = server.store;
	expect(store != NULL && store_path("unread", path) &&
		       file_written(path, "x", 1),
	       "a file of the folder");
	if (store != NULL) {
		(void)snprintf(store->unread[0], sizeof(store->unread[0]),
			       "unread%s", SNAPSHOT_SUFFIX);
		store->unread_bytes[0] = SNAPSHOT_BUDGET;
		store->unread_count = 1;
	}
	prefilling(engine, 0, FIRST_COUNT);
	store_saved(&server, FIRST_COUNT);
	expect(store != NULL && store->unread_count == 0 &&
		       access(path, F_OK) != 0 &&
		       snapshots_counted(NULL, NULL) == 1,
	       "an unread file counts in the budget and goes first");
	store_closed(&server);
	test_serving_close();
	directory_removed(directory);
}

static void test_damaged_snapshots(void)
{
	static const struct {
		const char *name;
		off_t offset; /* of the changed byte (byte_changed) */
		bool is_cut, is_indexed, is_kept;
	} cases[] = {
		{ "the head's reach",
		  offsetof(struct snapshot_head, reach_count), false, false,
		  false },
		{ "the head's digest", offsetof(struct snapshot_head, digest),
		  false, false, false },
		{ "a token", sizeof(struct snapshot_head) + sizeof(uint32_t),
		  false, false, false },
		{ "the file's length", 0, true, false, false },
		{ "the identity", offsetof(struct snapshot_head, identity),
		  false, false, true },
		{ "the payload's last byte", -(off_t)sizeof(uint64_t) - 1,
		  false, true, false },
		{ "the payload's digest", -1, false, true, false }
	};
	for (uint32_t kind = 0; kind < sizeof(cases) / sizeof(cases[0]);
	     kind++) {
		char directory[] = "/tmp/anemone_snapshot_damage_XXXXXX";
		char path[ENTRY_PATH_BYTES];
		struct inference_engine *engine = NULL;
		struct http_server server;
		struct stat status = { 0 };
		const int failures_before = failures;
		expect(mkdtemp(directory) != NULL, "damage directory created");
		test_serving_set_cone(0);
		test_serving_set_function_model(false, 0);
		expect(test_serving_open(CONTEXT, scripts, 1, &engine) ==
			       STATUS_OK,
		       "damage engine opens");
		store_opened(&server, engine, directory);
		prefilling(engine, 0, FIRST_COUNT);
		store_saved(&server, FIRST_COUNT);
		store_closed(&server);
		snapshot_path(path);
		expect(stat(path, &status) == 0 &&
			       (cases[kind].is_cut ?
					truncate(path, status.st_size - 1) ==
						0 :
					byte_changed(path, cases[kind].offset)),
		       "the saved session's file changed");
		store_opened(&server, engine, directory);
		expect(server.store != NULL &&
			       server.store->snapshot_count ==
				       (cases[kind].is_indexed ? 1u : 0u),
		       "damage to the head or the tokens is seen at the start");
		expect((stat(path, &status) == 0) ==
			       (cases[kind].is_indexed || cases[kind].is_kept),
		       "a damaged file goes, another identity's stays");
		const bool is_loading = server_session_before(
			&server, 0, tokens, FIRST_COUNT + 1u, 0);
		expect(is_loading == cases[kind].is_indexed,
		       "only an indexed snapshot begins a load");
		if (server.active[0].token_ids != NULL) {
			const struct generation_event event =
				store_command_ended(&server);
			expect(event.event_kind == GENERATION_EVENT_FAILED &&
				       event.status ==
					       (uint32_t)STATUS_CORRUPT_PACK &&
				       event.session_token_count == 0,
			       "a damaged payload ends the load, the slot empty");
			expect(stat(path, &status) != 0 &&
				       server.store->snapshot_count == 0 &&
				       server.slot_histories[0].token_count ==
					       0 &&
				       !server.engine_failed,
			       "the damaged file goes, the server serves on");
		}
		/* the prompt computed instead, saved and loaded whole */
		prefilling(engine, 0, FIRST_COUNT);
		store_saved(&server, FIRST_COUNT);
		server.slot_histories[0] = (struct slot_history){
			.cache_namespace = { .byte_count = 1 }
		};
		expect(server_session_before(&server, 0, tokens,
					     FIRST_COUNT + 1u, 0),
		       "the session saved again loads");
		if (server.active[0].token_ids != NULL)
			store_command_finished(&server);
		if (failures != failures_before)
			(void)printf("  with %s changed\n", cases[kind].name);
		store_closed(&server);
		test_serving_close();
		directory_removed(directory);
	}
}

/* A server of a shorter context finds a saved session longer than it: the file stays, unlisted, and a server of the
 * first context loads it again. */
static void test_longer_snapshots(void)
{
	char directory[] = "/tmp/anemone_snapshot_longer_XXXXXX";
	char path[ENTRY_PATH_BYTES];
	struct inference_engine *engine = NULL;
	struct http_server server;
	struct stat status = { 0 };
	static const uint32_t contexts[] = { CONTEXT, SHORTER_CONTEXT,
					     CONTEXT };
	expect(mkdtemp(directory) != NULL, "context directory created");
	test_serving_set_cone(0);
	test_serving_set_function_model(false, 0);
	for (uint32_t turn = 0; turn < sizeof(contexts) / sizeof(contexts[0]);
	     turn++) {
		expect(test_serving_open(contexts[turn], scripts, 1, &engine) ==
			       STATUS_OK,
		       "an engine of this context opens");
		store_opened(&server, engine, directory);
		if (turn == 0) {
			prefilling(engine, 0, FIRST_COUNT);
			store_saved(&server, FIRST_COUNT);
			snapshot_path(path);
		}
		expect(server.store != NULL &&
			       server.store->snapshot_count ==
				       (contexts[turn] == CONTEXT ? 1u : 0u) &&
			       stat(path, &status) == 0,
		       "a session longer than the context stays on disk");
		store_closed(&server);
		test_serving_close();
	}
	directory_removed(directory);
}

/* A load that fails for want of memory says nothing against its file: the server forgets it, the next one loads it. */
static void test_refused_load(void)
{
	char directory[] = "/tmp/anemone_snapshot_refused_XXXXXX";
	char path[ENTRY_PATH_BYTES];
	struct inference_engine *engine = NULL;
	struct http_server server;
	struct stat status = { 0 };
	expect(mkdtemp(directory) != NULL, "refused load directory created");
	test_serving_set_cone(0);
	test_serving_set_function_model(false, 0);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK,
	       "refused load engine opens");
	store_opened(&server, engine, directory);
	prefilling(engine, 0, FIRST_COUNT);
	store_saved(&server, FIRST_COUNT);
	snapshot_path(path);
	server.slot_histories[0] =
		(struct slot_history){ .cache_namespace = { .byte_count = 1 } };
	expect(server_session_before(&server, 0, tokens, FIRST_COUNT + 1u, 0),
	       "the saved session begins to load");
	if (server.active[0].token_ids != NULL) {
		(void)store_command_driven(&server, true);
	}
	expect(stat(path, &status) == 0 && server.store->snapshot_count == 1 &&
		       server.store->snapshots[0].is_set_aside &&
		       !server.engine_failed,
	       "the file stays, counted, and the server serves on");
	expect(!server_session_before(&server, 0, tokens, FIRST_COUNT + 1u, 0),
	       "this server loads it no more");
	server.slot_histories[0] =
		(struct slot_history){ .cache_namespace = { .byte_count = 1 } };
	store_closed(&server);
	store_opened(&server, engine, directory);
	expect(server.store != NULL && server.store->snapshot_count == 1 &&
		       server_session_before(&server, 0, tokens,
					     FIRST_COUNT + 1u, 0),
	       "the next server loads it");
	if (server.active[0].token_ids != NULL)
		store_command_finished(&server);
	if (server.store != NULL && server.store->snapshot_count == 1)
		server.store->snapshots[0].is_set_aside = true;
	store_saved(&server, FIRST_COUNT);
	expect(server.store != NULL && server.store->snapshot_count == 1 &&
		       !server.store->snapshots[0].is_set_aside &&
		       stat(path, &status) == 0,
	       "the same session saved again replaces the file set aside");
	store_closed(&server);
	test_serving_close();
	directory_removed(directory);
}

/* A save the disk has no room for (here: past the process's file size limit) leaves the session in its slot, no file
 * behind and the server serving; a save that never ended, its server gone, leaves a file the next server removes. */
static void test_unfinished_saves(void)
{
	char directory[] = "/tmp/anemone_snapshot_full_XXXXXX";
	char path[ENTRY_PATH_BYTES];
	struct inference_engine *engine = NULL;
	struct http_server server;
	struct rlimit limit = { 0 };
	struct stat status;
	expect(mkdtemp(directory) != NULL, "full disk directory created");
	test_serving_set_cone(0);
	test_serving_set_function_model(false, 0);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK,
	       "full disk engine opens");
	store_opened(&server, engine, directory);
	prefilling(engine, 0, FIRST_COUNT);
	expect(getrlimit(RLIMIT_FSIZE, &limit) == 0 &&
		       signal(SIGXFSZ, SIG_IGN) != SIG_ERR,
	       "the file size limit is read, its signal ignored");
	const struct rlimit full = {
		.rlim_cur = sizeof(struct snapshot_head) +
			    (uint64_t)FIRST_COUNT * sizeof(uint32_t) + 1u,
		.rlim_max = limit.rlim_max
	};
	expect(setrlimit(RLIMIT_FSIZE, &full) == 0, "a disk soon full");
	server.store->unanswered_saves = 1u;
	store_save_begun(&server, FIRST_COUNT);
	if (server.active[0].token_ids != NULL) {
		const struct generation_event event =
			store_command_ended(&server);
		expect(event.event_kind == GENERATION_EVENT_FAILED &&
			       event.session_token_count == FIRST_COUNT,
		       "the save fails, the slot keeps its session");
	}
	expect(setrlimit(RLIMIT_FSIZE, &limit) == 0, "room again");
	expect(snapshots_counted(NULL, NULL) == 0 &&
		       server.store->snapshot_count == 0 &&
		       server.store->unanswered_saves == 0 &&
		       server.live.snapshot_saves_failed == 1u &&
		       !server.engine_failed,
	       "no snapshot of the failed save, counted as failed, an answer all the same, the server serving");
	expect(rmdir(store_folder) == 0 && mkdir(store_folder, S_IRWXU) == 0,
	       "the failed save left no file");
	prefilling(engine, FIRST_COUNT - TEST_KEPT_GRANULE, LONGER_COUNT);
	store_saved(&server, LONGER_COUNT);
	expect(snapshots_counted(NULL, NULL) == 1,
	       "the session's next turn is saved");
	store_closed(&server);
	(void)snprintf(path, sizeof(path), "%s/unfinished" PARTIAL_SUFFIX,
		       store_folder);
	expect(file_written(path, tokens, sizeof(tokens)),
	       "a save whose server was gone before it ended");
	store_opened(&server, engine, directory);
	expect(stat(path, &status) != 0 && server.store->snapshot_count == 1,
	       "the next server removes it and keeps the whole one");
	store_closed(&server);
	test_serving_close();
	directory_removed(directory);
}

enum late_slot {
	LATE_SAME,
	LATE_GOES_ON, /* the slot ran more of the session since */
	LATE_OTHER_TOKENS,
	LATE_OTHER_NAMESPACE,
	LATE_OTHER_PICTURES,
	LATE_HAS_A_COMMAND,
	LATE_SLOTS
};

static void paused(void)
{
	const struct timespec pause = { 0, WAIT_PAUSE };
	(void)nanosleep(&pause, NULL);
}

/* The save's last step given to the folder, and given up as if that had not answered: it is out from here on */
static void store_save_given_up(struct http_server *server)
{
	struct session_store *const store = server->store;
	const double until = folder_seconds() + DRIVEN_SECONDS;
	double nearest = until;
	while (server->active[0].file->step != FOLDER_SAVE_ENDED) {
		struct generation_event event = { 0 };
		bool available = false;
		paused();
		if (engine_next_event(server->engine, &event, &available) !=
			    STATUS_OK ||
		    folder_seconds() > until) {
			expect(false, "a save comes to its last step");
			return;
		}
		if (available)
			expect(!server_session_final(server, 0, &event),
			       "the last step is the folder's");
		else
			server_sessions_polled(server, 0.0);
	}
	store->is_out = true;
	store->probe_at = until;
	server_sessions_watched(server, 0.0, &nearest);
	expect(server->active[0].token_ids == NULL &&
		       server->slot_histories[0].saved_count == 0 &&
		       server->slot_histories[0].unanswered_saves == 1u &&
		       store->unanswered_saves == 1u,
	       "a save given up leaves its session unsaved");
}

/* A file that is whole only after its save was given up is a snapshot like any other, and saves the session that its
 * slot still holds; one that went on, another one or a slot with a command stays as it is. */
static void test_late_save(void)
{
	char directory[] = "/tmp/anemone_snapshot_late_XXXXXX";
	const uint32_t first_token = tokens[0];
	struct inference_engine *engine = NULL;
	struct http_server server;
	expect(mkdtemp(directory) != NULL, "late directory created");
	test_serving_set_cone(0);
	test_serving_set_function_model(false, 0);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK,
	       "late engine opens");
	for (uint32_t slot = LATE_SAME; slot < LATE_SLOTS; slot++) {
		store_opened(&server, engine, directory);
		struct session_store *const store = server.store;
		struct slot_history *const history = &server.slot_histories[0];
		tokens[0] = slot; /* a session of its own */
		prefilling(engine, 0, FIRST_COUNT);
		store_save_begun(&server, FIRST_COUNT);
		store_save_given_up(&server);
		history->processed_count +=
			slot == LATE_GOES_ON ? TEST_KEPT_GRANULE : 0u;
		histories[SAVE_MINIMUM] += slot == LATE_OTHER_TOKENS ? 1u : 0u;
		history->cache_namespace.bytes[0] ^=
			slot == LATE_OTHER_NAMESPACE ? 1u : 0u;
		history->image_identity[0] ^= slot == LATE_OTHER_PICTURES ? 1u :
									    0u;
		if (slot == LATE_HAS_A_COMMAND)
			server.active[0].token_ids = tokens;
		const uint32_t before = store->snapshot_count;
		while (folder_waits_since(store->folder) != 0.0)
			paused();
		server_sessions_polled(&server, 0.0);
		server.active[0].token_ids = NULL;
		expect(store->snapshot_count == before + 1u,
		       "a late whole file is a snapshot");
		expect(history->saved_count ==
				       (slot == LATE_SAME ? FIRST_COUNT : 0u) &&
			       history->unanswered_saves ==
				       (slot == LATE_SAME ? 0u : 1u) &&
			       store->unanswered_saves ==
				       history->unanswered_saves,
		       "it saves the session its slot still holds, no other");
		store_closed(&server);
	}
	tokens[0] = first_token;
	test_serving_close();
	directory_removed(directory);
}

#if CHECKING_HOOKS_ENABLED
/* A network folder says at the close that it has no room for what was written: the save failed, no file stays. */
static void test_failed_close(void)
{
	char directory[] = "/tmp/anemone_snapshot_close_XXXXXX";
	struct inference_engine *engine = NULL;
	struct http_server server;
	expect(mkdtemp(directory) != NULL, "close directory created");
	test_serving_set_cone(0);
	test_serving_set_function_model(false, 0);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK,
	       "close engine opens");
	store_opened(&server, engine, directory);
	prefilling(engine, 0, FIRST_COUNT);
	expect(fault_arm("session_close", 1), "the next close fails");
	server.store->unanswered_saves = 1u;
	store_saved(&server, FIRST_COUNT);
	expect(fault_disarm() != 0, "a file was closed");
	expect(server.store->unanswered_saves == 0 &&
		       server.live.snapshot_saves_failed == 1u,
	       "a close that fails in time is an answer, and a failed save");
	expect(server.store->snapshot_count == 0 && !server.engine_failed &&
		       rmdir(store_folder) == 0 &&
		       mkdir(store_folder, S_IRWXU) == 0,
	       "a save whose file did not close well is no snapshot and leaves no file");
	store_closed(&server);
	test_serving_close();
	directory_removed(directory);
}
#endif

/* Small weights on disk: a stage unit and the expert extent it owns, the file's last */
static const struct test_pack_unit_plan weights_units[] = {
	{ PLACEMENT_UNIT_STAGE, 0, 1, 1 },
	{ PLACEMENT_UNIT_ON_DEMAND, 0, 1, 1 }
};

/* A pack of seed's bytes at path; with experts_path, the same pack with other experts there (their first byte changed
 * by expert_byte) and at map_path the EXL3 map that takes those experts and the tables from it and the rest from
 * path. */
static bool weights_written(const char *path, uint64_t seed,
			    const char *experts_path, const char *map_path,
			    unsigned char expert_byte)
{
	const struct test_pack_plan plan = { "snapshot-weights", weights_units,
					     sizeof(weights_units) /
						     sizeof(weights_units[0]),
					     1, seed };
	struct test_map {
		char magic[MAP_MAGIC_BYTES];
		uint64_t byte_count;
		uint32_t source_count, segment_count;
		unsigned char reserved[MAP_RESERVED_BYTES];
		char paths[MAP_SOURCES][EXL3_MAP_PATH_BYTES];
		struct {
			uint64_t byte_offset, byte_count, source_offset;
			uint32_t source_index, reserved_zero;
		} segments[MAP_SEGMENTS];
	} map = { .magic = { 'A', 'N', 'E', 'X', 'L', '3' },
		  .source_count = MAP_SOURCES,
		  .segment_count = MAP_SEGMENTS };
	void *memory = NULL;
	uint64_t byte_count = 0;
	if (test_pack_build(&plan, &memory, &byte_count) != STATUS_OK)
		return false;
	unsigned char *const bytes = memory;
	bool is_written = experts_path != NULL ||
			  file_written(path, bytes, (size_t)byte_count);
	if (experts_path != NULL) {
		struct pack_extent extents[EXPERT_EXTENT + 1u];
		struct pack_extent *const expert = &extents[EXPERT_EXTENT];
		memcpy(extents, bytes + PACK_BLOCK_BYTES, sizeof(extents));
		bytes[expert->byte_offset] ^= expert_byte;
		is_written =
			pack_digest_of_host_bytes(bytes + expert->byte_offset,
						  expert->byte_count,
						  &expert->digest) == STATUS_OK;
		memcpy(bytes + PACK_BLOCK_BYTES, extents, sizeof(extents));
		test_pack_reseal(bytes);
		map.byte_count = byte_count;
		(void)snprintf(map.paths[1], EXL3_MAP_PATH_BYTES, "%s", path);
		(void)snprintf(map.paths[MAP_SOURCES - 1u], EXL3_MAP_PATH_BYTES,
			       "%s", experts_path);
		const uint64_t bounds[] = { 0, extents[0].byte_offset,
					    expert->byte_offset, byte_count };
		for (uint32_t index = 0; index < MAP_SEGMENTS; index++) {
			map.segments[index].byte_offset = bounds[index];
			map.segments[index].byte_count =
				bounds[index + 1u] - bounds[index];
			map.segments[index].source_offset = bounds[index];
			map.segments[index].source_index =
				index == 1u ? 1u : MAP_SOURCES - 1u;
		}
		is_written =
			is_written &&
			file_written(experts_path, bytes, (size_t)byte_count) &&
			file_written(map_path, &map, sizeof(map));
	}
	free(memory);
	return is_written;
}

/* The digest of the weights at path as a load opens them (pack.h), 0 if it does not */
static uint64_t weights_digest_of(const char *path)
{
	const struct storage_operations_record *const storage =
		storage_for_path(path);
	struct storage_reader *reader = NULL;
	struct pack_record *pack = NULL;
	uint64_t digest = 0;
	if (storage->reader_open(&path, 1, &reader) == STATUS_OK &&
	    pack_open_entry(storage, reader, &pack) == STATUS_OK)
		digest = pack_header_of(pack)->header_digest;
	pack_close(pack);
	storage->reader_close(reader);
	return digest;
}

/* What a server's saved bits follow: its weights' digest and its knobs' and forms' salt (snapshot_identity) */
struct bits_maker {
	uint64_t weights, arithmetic;
};

/* A session saved on one set of weights and one arithmetic, then a server of the same model, split and tokenizer on
 * another: it takes nothing of the first's, reads the prompt again and deletes nothing, not a file an older release
 * left in the version's folder either; back on the first, the first session loads. */
static void sessions_isolated(const char *directory, struct bits_maker first,
			      struct bits_maker second)
{
	char old_file[PATH_BYTES], first_folder[PATH_CAPACITY] = "";
	struct http_server server;
	const struct bits_maker makers[] = { first, second, first };
	struct test_snapshot_head head = { .version = SNAPSHOT_VERSION,
					   .token_count = 1 };
	memcpy(head.magic, "anemone snapshot", SNAPSHOT_MAGIC_BYTES);
	expect(first.weights != 0 && second.weights != 0 &&
		       (first.weights != second.weights ||
			first.arithmetic != second.arithmetic),
	       "other weights have another digest, or the arithmetic another salt");
	(void)snprintf(old_file, sizeof(old_file), "%s/" SNAPSHOT_SUBDIRECTORY,
		       directory);
	expect(mkdir(old_file, S_IRWXU) == 0 || errno == EEXIST,
	       "an older release's version folder");
	(void)snprintf(old_file, sizeof(old_file),
		       "%s/" SNAPSHOT_SUBDIRECTORY "/old-%016llx.snapshot",
		       directory, (unsigned long long)second.weights);
	expect(file_written(old_file, &head, sizeof(head)),
	       "an older release's snapshot");
	for (uint32_t run = 0; run < sizeof(makers) / sizeof(makers[0]);
	     run++) {
		struct inference_engine *engine = NULL;
		struct stat status;
		test_serving_set_weights(makers[run].weights);
		test_serving_set_arithmetic(makers[run].arithmetic);
		expect(test_serving_open(CONTEXT, scripts, 1, &engine) ==
			       STATUS_OK,
		       "weights engine opens");
		store_opened(&server, engine, directory);
		const bool is_loaded = server_session_before(
			&server, 0, tokens, FIRST_COUNT + 1u, 0);
		if (server.active[0].token_ids != NULL)
			store_command_finished(&server);
		expect(is_loaded == (run > 1u),
		       run == 0 ?
			       "a new folder holds no session" :
		       run == 1u ?
			       "other weights or arithmetic take no session of the first's" :
			       "the first's session loads again");
		if (run <= 1u) {
			prefilling(engine, 0, FIRST_COUNT);
			store_saved(&server, FIRST_COUNT);
		}
		if (run == 0)
			memcpy(first_folder, store_folder,
			       sizeof(first_folder));
		expect((strcmp(first_folder, store_folder) == 0) == (run != 1u),
		       "each set of weights and arithmetic has its own folder");
		expect(snapshots_counted(NULL, NULL) == 1 &&
			       stat(old_file, &status) == 0 &&
			       status.st_size == (off_t)sizeof(head),
		       "one session a folder, the older release's file as it was");
		store_closed(&server);
		test_serving_close();
	}
	test_serving_set_weights(TEST_SERVING_WEIGHTS);
	test_serving_set_arithmetic(0);
}

static void test_weights_isolation(void)
{
	char directory[] = "/var/tmp/anemone_snapshot_weights_XXXXXX";
	static const char *const names[] = {
		"first.anemone",  "second.anemone", "first.exl3map",
		"second.exl3map", "first.experts",  "second.experts"
	};
	enum {
		FIRST_PACK,
		SECOND_PACK,
		FIRST_MAP,
		SECOND_MAP,
		FIRST_EXPERTS,
		SECOND_EXPERTS,
		WEIGHT_FILES
	};
	char paths[WEIGHT_FILES][PATH_BYTES];
	expect(mkdtemp(directory) != NULL, "weights directory created");
	for (uint32_t file = 0; file < WEIGHT_FILES; file++)
		(void)snprintf(paths[file], PATH_BYTES, "%s/%s", directory,
			       names[file]);
	expect(weights_written(paths[FIRST_PACK], WEIGHTS_SEED, NULL, NULL,
			       0) &&
		       weights_written(paths[SECOND_PACK], OTHER_WEIGHTS_SEED,
				       NULL, NULL, 0) &&
		       weights_written(paths[FIRST_PACK], WEIGHTS_SEED,
				       paths[FIRST_EXPERTS], paths[FIRST_MAP],
				       FIRST_EXPERT_CHANGE) &&
		       weights_written(paths[FIRST_PACK], WEIGHTS_SEED,
				       paths[SECOND_EXPERTS], paths[SECOND_MAP],
				       SECOND_EXPERT_CHANGE),
	       "two checkpoints' packs, and two maps on the first");
	test_serving_set_cone(0);
	test_serving_set_function_model(false, 0);
	sessions_isolated(
		directory,
		(struct bits_maker){ weights_digest_of(paths[FIRST_PACK]), 0 },
		(struct bits_maker){ weights_digest_of(paths[SECOND_PACK]),
				     0 });
	sessions_isolated(
		directory,
		(struct bits_maker){ weights_digest_of(paths[FIRST_MAP]), 0 },
		(struct bits_maker){ weights_digest_of(paths[SECOND_MAP]), 0 });
	/* the same weights under a knob that changes the bits: an upgrade whose default moved */
	sessions_isolated(
		directory, (struct bits_maker){ TEST_SERVING_WEIGHTS, 0 },
		(struct bits_maker){ TEST_SERVING_WEIGHTS, OTHER_ARITHMETIC });
	expect(weights_digest_of(paths[FIRST_MAP]) !=
		       weights_digest_of(paths[FIRST_PACK]),
	       "a map's digest is not its pack's");
	/* weights that state no digest: no store, nothing made */
	struct inference_engine *engine = NULL;
	struct http_server server = { .session_directory = "/unused" };
	test_serving_set_weights(0);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK &&
		       engine_describe(engine, &server.description) ==
			       STATUS_OK &&
		       server_sessions_open(&server) == STATUS_UNSUPPORTED &&
		       server.store == NULL,
	       "unknown weights open no session directory");
	test_serving_close();
	test_serving_set_weights(TEST_SERVING_WEIGHTS);
	directory_removed(directory);
}

/* --prefix_reuse_tokens (review of v0.0.16, server 0): a snapshot that keeps fewer tokens is not loaded; loaded, they
 * would count as none kept and the turn would load it again, with no end. And a save's command counts the tokens it
 * holds, to the kept granule, not the slot's last drawn token beside them (server 3: a prompt compared with it read
 * past them). */
static void test_short_snapshots(void)
{
	char directory[] = "/tmp/anemone_snapshot_short_XXXXXX";
	struct inference_engine *engine = NULL;
	struct http_server server;
	struct session_state state = { 0 };
	double nearest = IDLE_TIME;
	expect(mkdtemp(directory) != NULL, "short snapshots directory created");
	test_serving_set_cone(0);
	test_serving_set_function_model(false, 0);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK,
	       "short snapshots engine opens");
	store_opened(&server, engine, directory);
	prefilling(engine, 0, FIRST_COUNT);
	expect(engine_session_state(engine, 0, &state) == STATUS_OK,
	       "short snapshots slot state");
	memcpy(histories, tokens, (size_t)FIRST_COUNT * sizeof(uint32_t));
	server.slot_histories[0] = (struct slot_history){
		.token_count = FIRST_COUNT + 1u, /* and the drawn one */
		.processed_count = FIRST_COUNT,
		.cache_namespace = { .byte_count = 1 },
		.reach_count = state.reach_count
	};
	server_sessions_idle(&server, IDLE_TIME, &nearest);
	expect(server.active[0].operation == SESSION_SAVE &&
		       server.active[0].prompt_token_count ==
			       server.store->saving->head.token_count,
	       "a save counts the tokens it holds");
	if (server.active[0].token_ids != NULL)
		store_command_finished(&server);
	server.slot_histories[0] =
		(struct slot_history){ .cache_namespace = { .byte_count = 1 } };
	server.prefix_reuse_tokens = FIRST_COUNT + 1u;
	expect(!server_session_before(&server, 0, tokens, FIRST_COUNT + 1u,
				      0) &&
		       server.active[0].token_ids == NULL,
	       "a snapshot that keeps fewer than --prefix_reuse_tokens is not loaded");
	server.prefix_reuse_tokens = 0;
	expect(server_session_before(&server, 0, tokens, FIRST_COUNT + 1u, 0) &&
		       server.active[0].operation == SESSION_LOAD,
	       "with the knob at 0 it loads");
	if (server.active[0].token_ids != NULL)
		store_command_finished(&server);
	store_closed(&server);
	test_serving_close();
	directory_removed(directory);
}

/* A prompt of exactly the tokens a session file holds, a multiple of the kept granule: all but its last granule comes
 * from the file, that one is read again, and the first token is the fresh prompt's. */
static void test_whole_prompt_saved(void)
{
	char directory[] = "/tmp/anemone_snapshot_whole_XXXXXX";
	struct inference_engine *engine = NULL;
	struct http_server server;
	uint32_t drawn[SHARING_SLOTS] = { UINT32_MAX, 0 };
	const uint32_t kept = FIRST_COUNT - TEST_KEPT_GRANULE;
	static const uint8_t no_image[SERVER_IMAGE_IDENTITY_BYTES] = { 0 };
	_Static_assert(FIRST_COUNT % TEST_KEPT_GRANULE == 0,
		       "the prompt ends on the granule");
	expect(mkdtemp(directory) != NULL, "whole prompt directory created");
	test_serving_set_cone(0);
	test_serving_set_function_model(true, 0);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK,
	       "whole prompt engine opens");
	store_opened(&server, engine, directory);
	for (uint32_t from_file = 0; from_file < SHARING_SLOTS; from_file++) {
		if (from_file != 0) {
			store_saved(&server, FIRST_COUNT);
			prefilling(engine, 0, SHORTER_CONTEXT);
			server.slot_histories[0] = (struct slot_history){
				.cache_namespace = { .byte_count = 1 }
			};
			expect(server_session_before(&server, 0, tokens,
						     FIRST_COUNT, 0),
			       "the whole prompt's session loads");
			if (server.active[0].token_ids != NULL)
				store_command_finished(&server);
			expect(server_prefix_kept(&server, 0, tokens,
						  FIRST_COUNT,
						  no_image) == kept &&
				       !server_session_before(
					       &server, 0, tokens, FIRST_COUNT,
					       kept),
			       "all but its last granule is kept, and it loads once");
		}
		const struct generation_command_record command = {
			.new_token_ids = tokens + (from_file != 0 ? kept : 0),
			.kept_token_count = from_file != 0 ? kept : 0,
			.new_token_count =
				FIRST_COUNT - (from_file != 0 ? kept : 0),
			.generated_token_limit = 1,
			.sampler_top_p = 1.0f
		};
		expect(engine_submit(engine, &command) == STATUS_OK &&
			       final_taken(engine, &drawn[from_file]).status ==
				       STATUS_OK,
		       "the prompt read");
	}
	expect(drawn[0] == drawn[1], "the first token is the fresh prompt's");
	store_closed(&server);
	test_serving_close();
	test_serving_set_function_model(false, 0);
	directory_removed(directory);
}

/* Shared beginnings (review of v0.0.16, server 1 and 2): a slot that loads another user's snapshot holds that user's
 * tokens before its history says so, and no prompt of the slot's last user shares them; a beginning's command that
 * fails alone (no host memory for a paused session's pages) leaves the server serving, one whose engine fails not. */
static void test_beginning_owners(void)
{
	static uint32_t slot_histories[SHARING_SLOTS * CONTEXT];
	char directory[] = "/tmp/anemone_snapshot_owners_XXXXXX";
	struct inference_engine *engine = NULL;
	struct http_server server;
	struct session_state state = { 0 };
	double nearest = IDLE_TIME;
	const struct cache_namespace last_user = { .byte_count = 1 },
				     loading_user = {
					     .byte_count = OTHER_NAMESPACE_BYTES
				     };
	static struct connection loading, last;
	expect(mkdtemp(directory) != NULL, "owners directory created");
	test_serving_set_engine(SHARING_SLOTS, 1, TEST_SERVING_ROWS, 0);
	test_serving_set_cone(CONE_ROWS);
	test_serving_set_function_model(true, 0);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK,
	       "owners engine opens");
	store_opened(&server, engine, directory);
	server.histories = slot_histories;
	prefilling(engine, 0, FIRST_COUNT);
	expect(engine_session_state(engine, 0, &state) == STATUS_OK,
	       "owners slot state");
	memcpy(slot_histories, tokens, (size_t)FIRST_COUNT * sizeof(uint32_t));
	server.slot_histories[0] =
		(struct slot_history){ .token_count = FIRST_COUNT,
				       .processed_count = FIRST_COUNT,
				       .cache_namespace = loading_user,
				       .reach_count = state.reach_count };
	server_sessions_idle(&server, IDLE_TIME, &nearest);
	if (server.active[0].token_ids != NULL)
		store_command_finished(&server);
	server.slot_histories[0] =
		(struct slot_history){ .cache_namespace = last_user };
	loading = (struct connection){ .token_ids = tokens,
				       .token_count = FIRST_COUNT + 1u,
				       .cache_namespace = loading_user };
	last = (struct connection){ .token_ids = tokens,
				    .token_count = FIRST_COUNT + SHARING_TAIL,
				    .cache_namespace = last_user };
	server.shared_prefix_tokens = SHARING_LEAST;
	expect(server_session_before_namespace(&server, 0, &loading, 0) &&
		       server.active[0].operation == SESSION_LOAD,
	       "another user's snapshot loads in the slot");
	expect(engine_shared_front(engine, last.token_count, last.token_count,
				   FIRST_COUNT) >= SHARING_LEAST,
	       "the cold runs of the snapshot's prompt and of the last user's share its steps");
	expect(!server_prefix_started(&server, 1, &last, 0) &&
		       server.live.shared_prefixes == 0,
	       "the slot's last user shares nothing with the snapshot it loads");
	if (server.active[0].token_ids != NULL)
		store_command_finished(&server);
	static const result_status ends[] = { STATUS_OUT_OF_MEMORY,
					      STATUS_DEVICE_ERROR };
	for (size_t end = 0; end < sizeof(ends) / sizeof(ends[0]); end++) {
		const struct generation_event failed = {
			.request_tag = FAILED_BEGINNING_TAG,
			.event_kind = GENERATION_EVENT_FAILED,
			.status = (uint32_t)ends[end]
		};
		server.active[1] = (struct active_command){
			.connection = NO_CONNECTION,
			.token_ids = malloc(sizeof(uint32_t)),
			.request_tag = FAILED_BEGINNING_TAG,
			.prompt_token_count = 1,
			.operation = SERVER_SHARED_PREFIX,
			.is_shared_prefix = true
		};
		server_prefix_final(&server, 1, &failed);
		expect(server.engine_failed == (end != 0) &&
			       server.active[1].token_ids == NULL,
		       end != 0 ?
			       "a beginning whose engine failed stops the server" :
			       "a beginning that fails alone leaves the server serving");
	}
	server.engine_failed = false;
	server.histories = histories;
	store_closed(&server);
	test_serving_close();
	test_serving_set_cone(0);
	test_serving_set_function_model(false, 0);
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
	directory_removed(directory);
}

/* A prompt of PICTURE_PROMPT tokens with two pictures; count of them, its identity made */
static uint8_t picture_bytes[SHARING_SLOTS][PICTURE_BYTES] = {
	{ 'a', 'b', 'c' },
	{ 'd', 'e', 'f' }
};
static void pictures_made(struct connection *connection,
			  struct chat_images *images, uint32_t *prompt,
			  uint32_t count)
{
	static const struct {
		uint32_t place, token_count;
	} spans[] = { { PICTURE_FIRST_PLACE, PICTURE_FIRST_TOKENS },
		      { PICTURE_SECOND_PLACE, PICTURE_SECOND_TOKENS } };
	memcpy(prompt, tokens, (size_t)PICTURE_PROMPT * sizeof(*prompt));
	*images = (struct chat_images){ .count = count };
	for (uint32_t index = 0; index < count; index++) {
		images->images[index] = (struct chat_image_input){
			.bytes = picture_bytes[index],
			.byte_count = PICTURE_BYTES,
			.token_begin = spans[index].place,
			.plan = { .token_count = spans[index].token_count }
		};
		for (uint32_t row = 0; row < spans[index].token_count; row++)
			prompt[spans[index].place + row] = PICTURE_TOKEN;
	}
	*connection =
		(struct connection){ .token_ids = prompt,
				     .token_count = PICTURE_PROMPT,
				     .images = images,
				     .cache_namespace = { .byte_count = 1 } };
	expect(test_images_identity(images, 0, connection->image_identity) ==
		       STATUS_OK,
	       "the pictures' identity");
}

/* The slot as a session of the prompt's first count tokens leaves it, their pictures' identity held */
static void picture_slot(struct http_server *server, const uint32_t *prompt,
			 uint32_t count, const uint8_t *identity)
{
	memcpy(histories, prompt, (size_t)count * sizeof(*prompt));
	server->slot_histories[0] =
		(struct slot_history){ .token_count = count,
				       .processed_count = count,
				       .cache_namespace = { .byte_count = 1 },
				       .reach_count = count };
	memcpy(server->slot_histories[0].image_identity, identity,
	       SERVER_IMAGE_IDENTITY_BYTES);
}

/* What a slot keeps for a prompt with pictures: the tokens before the first picture the slot does not hold, never a
 * part of one; nothing behind a changed picture, of either exact policy, or under --prefix_reuse_tokens. */
static void test_picture_slots(void)
{
	static const uint8_t none[SERVER_IMAGE_IDENTITY_BYTES] = { 0 };
	static uint32_t prompt[PICTURE_PROMPT];
	const uint32_t first = PICTURE_FIRST_PLACE - 1u, /* to the granule */
		second = PICTURE_SECOND_PLACE - 1u,
		       first_end = PICTURE_FIRST_PLACE + PICTURE_FIRST_TOKENS,
		       whole = PICTURE_PROMPT - TEST_KEPT_GRANULE;
	struct chat_images images;
	struct connection asked;
	struct http_server server = {
		.histories = histories,
		.description = { .context_token_limit = CONTEXT,
				 .session_slot_count = 1 },
		.model = test_engine_model_numbers
	};
	if (server_tables(&server) != STATUS_OK) {
		expect(false, "the server takes its tables for one slot");
		return;
	}
	pictures_made(&asked, &images, prompt, SHARING_SLOTS);
	const uint8_t *const one = images.images[0].identity;
	picture_slot(&server, prompt, PICTURE_FIRST_PLACE, none);
	expect(server_prompt_kept(&server, 0, &asked, SERVER_PREFIX_LEGACY) ==
		       first,
	       "text, then a picture: the text is kept");
	picture_slot(&server, prompt, PICTURE_SECOND_PLACE, one);
	expect(server_prompt_kept(&server, 0, &asked, SERVER_PREFIX_LEGACY) ==
		       second,
	       "a picture, then a second: all before the second is kept");
	picture_slot(&server, prompt, PICTURE_PROMPT, asked.image_identity);
	expect(server_prompt_kept(&server, 0, &asked, SERVER_PREFIX_LEGACY) ==
		       whole,
	       "the same pictures again: all but the last row's granule");
	const uint32_t ends[] = { PICTURE_FIRST_PLACE, PICTURE_FIRST_PLACE + 1u,
				  PICTURE_FIRST_PLACE + PICTURE_MIDDLE,
				  first_end - 1u, first_end };
	for (uint32_t index = 0; index < sizeof(ends) / sizeof(ends[0]);
	     index++) {
		server.slot_histories[0].processed_count = ends[index];
		expect(server_prompt_kept(&server, 0, &asked,
					  SERVER_PREFIX_LEGACY) ==
			       (ends[index] == first_end ? first_end : first),
		       "a read that ended inside a picture keeps the text before it, one behind it the picture");
	}
	server.slot_histories[0].processed_count = PICTURE_PROMPT;
	server.slot_histories[0].reach_count = PICTURE_PROMPT + TEST_KEPT_LAG;
	server.slot_histories[0].checkpoint_count = first_end - 1u;
	expect(server_prompt_kept(&server, 0, &asked, SERVER_PREFIX_LEGACY) ==
		       0,
	       "no checkpoint inside a picture serves");
	server.slot_histories[0].checkpoint_count = first_end;
	expect(server_prompt_kept(&server, 0, &asked, SERVER_PREFIX_LEGACY) ==
		       first_end,
	       "one behind it does");
	picture_slot(&server, prompt, PICTURE_PROMPT, asked.image_identity);
	server.exact_prefix_reuse = SERVER_PREFIX_REPEAT;
	server.slot_histories[0].cold_prompt_count = PICTURE_PROMPT;
	expect(server_prompt_kept(&server, 0, &asked, SERVER_PREFIX_REPEAT) ==
		       0,
	       "the exact policy reads a prompt with pictures cold");
	server.exact_prefix_reuse = SERVER_PREFIX_LEGACY;
	server.disable_prefix_reuse = true;
	expect(server_prompt_kept(&server, 0, &asked, SERVER_PREFIX_LEGACY) ==
		       0,
	       "with the reuse off nothing is kept");
	server.disable_prefix_reuse = false;
	picture_slot(&server, prompt, PICTURE_FIRST_PLACE, none);
	server.prefix_reuse_tokens = PICTURE_REREAD;
	server.slot_histories[0].thin_count = PICTURE_FIRST_PLACE;
	expect(server_prompt_kept(&server, 0, &asked, SERVER_PREFIX_LEGACY) ==
		       0,
	       "fewer than --prefix_reuse_tokens before the picture are read again");
	server.prefix_reuse_tokens = 0;
	/* another first picture of the same size and place, or another detail of it: all behind it is new */
	uint8_t held[SERVER_IMAGE_IDENTITY_BYTES];
	memcpy(held, one, sizeof(held));
	for (uint32_t change = 0; change < SHARING_SLOTS; change++) {
		if (change == 0)
			picture_bytes[0][0] ^= 1u;
		else
			images.images[0].plan.limits.most_side =
				IMAGE_LOW_DETAIL_SIDE;
		expect(test_images_identity(&images, 0, asked.image_identity) ==
			       STATUS_OK,
		       "the changed picture's identity");
		picture_slot(&server, prompt, PICTURE_SECOND_PLACE, held);
		expect(server_prompt_kept(&server, 0, &asked,
					  SERVER_PREFIX_LEGACY) == 0,
		       change == 0 ?
			       "another first picture of the same size keeps nothing of the held one's session" :
			       "nor does the same picture at another detail");
		picture_slot(&server, prompt, PICTURE_FIRST_PLACE, none);
		expect(server_prompt_kept(&server, 0, &asked,
					  SERVER_PREFIX_LEGACY) == first,
		       "the text before it is kept where the slot holds text alone");
		if (change == 0)
			picture_bytes[0][0] ^= 1u;
	}
	server_tables_free(&server);
}

/* The idle slot's session of the prompt's first count tokens saved, their pictures' identity held */
static void picture_saved(struct http_server *server, const uint32_t *prompt,
			  uint32_t count, const uint8_t *identity)
{
	static uint32_t text[PICTURE_PROMPT];
	memcpy(text, tokens, sizeof(text));
	memcpy(tokens, prompt, sizeof(text));
	memcpy(saved_images, identity, sizeof(saved_images));
	store_saved(server, count);
	memset(saved_images, 0, sizeof(saved_images));
	memcpy(tokens, text, sizeof(text));
}

/* The same rule for a saved session, and one count for both: the slot that loaded it keeps what the choice counted, so
 * the turn loads it once. The session ends before the second picture, with the first one's identity, or was left
 * inside it. */
static void test_picture_snapshots(void)
{
	static uint32_t prompt[PICTURE_PROMPT];
	for (uint32_t inside = 0; inside < SHARING_SLOTS; inside++) {
		char directory[] = "/tmp/anemone_snapshot_pictures_XXXXXX";
		struct inference_engine *engine = NULL;
		struct http_server server;
		struct chat_images images;
		struct connection asked;
		const uint32_t count = PICTURE_SECOND_PLACE +
				       (inside != 0 ? PICTURE_SECOND_LEFT : 0u);
		expect(mkdtemp(directory) != NULL,
		       "pictures directory created");
		test_serving_set_cone(0);
		test_serving_set_function_model(false, 0);
		expect(test_serving_open(CONTEXT, scripts, 1, &engine) ==
			       STATUS_OK,
		       "pictures engine opens");
		store_opened(&server, engine, directory);
		prefilling(engine, 0, count);
		pictures_made(&asked, &images, prompt, SHARING_SLOTS);
		picture_saved(&server, prompt, count,
			      images.images[inside].identity);
		server.slot_histories[0] = (struct slot_history){
			.cache_namespace = { .byte_count = 1 }
		};
		expect(server_session_before_namespace(&server, 0, &asked, 0) &&
			       server.active[0].operation == SESSION_LOAD,
		       "a session of the first pictures loads");
		if (server.active[0].token_ids != NULL)
			store_command_finished(&server);
		const uint32_t kept = server_prompt_kept(&server, 0, &asked,
							 SERVER_PREFIX_LEGACY);
		expect(kept == PICTURE_SECOND_PLACE - 1u &&
			       !server_session_before_namespace(&server, 0,
								&asked, kept),
		       "all before the second is kept, and the session loads once");
		server.slot_histories[0] = (struct slot_history){
			.cache_namespace = { .byte_count = 1 }
		};
		picture_bytes[0][0] ^= 1u;
		expect(test_images_identity(&images, 0, asked.image_identity) ==
				       STATUS_OK &&
			       !server_session_before_namespace(&server, 0,
								&asked, 0),
		       "a changed first picture loads nothing");
		picture_bytes[0][0] ^= 1u;
		expect(test_images_identity(&images, 0, asked.image_identity) ==
				       STATUS_OK &&
			       server.store != NULL &&
			       server.store->snapshot_count == 1,
		       "the pictures as before");
		/* the digest another release made of the same pictures */
		if (server.store != NULL)
			server.store->snapshots[0].image_identity[0] ^= 1u;
		expect(!server_session_before_namespace(&server, 0, &asked, 0),
		       "a session under another release's digest is read again, never taken for these pictures");
		store_closed(&server);
		test_serving_close();
		directory_removed(directory);
	}
}

/* A session dropped after a picture that came since its last save: its next turn loads the older file, so it counts as
 * spilled and that load takes the mark back; where prompts are compared with all their pictures it does not. */
static void test_spill_pictures(void)
{
	static uint32_t prompt[PICTURE_PROMPT];
	for (uint32_t whole = 0; whole <= 1u; whole++) {
		char directory[] = "/tmp/anemone_snapshot_spilled_XXXXXX";
		struct inference_engine *engine = NULL;
		struct http_server server;
		struct chat_images images;
		struct connection asked;
		expect(mkdtemp(directory) != NULL, "spilled directory created");
		test_serving_set_cone(0);
		test_serving_set_function_model(false, 0);
		expect(test_serving_open(CONTEXT, scripts, 1, &engine) ==
			       STATUS_OK,
		       "spilled engine opens");
		store_opened(&server, engine, directory);
		server.image_whole = whole != 0;
		pictures_made(&asked, &images, prompt, SHARING_SLOTS);
		images.is_whole = whole != 0;
		prefilling(engine, 0, PICTURE_SECOND_PLACE);
		picture_saved(&server, prompt, PICTURE_SECOND_PLACE,
			      images.images[0].identity);
		const uint32_t saved_count =
			server.slot_histories[0].saved_count;
		picture_slot(&server, prompt,
			     PICTURE_SECOND_PLACE + PICTURE_SECOND_TOKENS,
			     asked.image_identity);
		server.slot_histories[0].saved_count = saved_count;
		expect(saved_count != 0 && server_session_spilled(&server, 0) ==
						   (whole == 0),
		       "a session dropped after a new picture is spilled where its older file will load");
		server.slot_histories[0] = (struct slot_history){
			.cache_namespace = { .byte_count = 1 }
		};
		const bool loads =
			server_session_before_namespace(&server, 0, &asked, 0);
		expect(loads == (whole == 0) &&
			       server.active[0].from_spill == loads,
		       "and there alone its next turn loads it");
		if (server.active[0].token_ids != NULL)
			store_command_finished(&server);
		expect(server.live.pool_spill_loads == (loads ? 1u : 0u) &&
			       server.store != NULL &&
			       !server.store->snapshots[0].spilled,
		       "one spill load counted, its mark gone");
		store_closed(&server);
		test_serving_close();
		directory_removed(directory);
	}
}

/* Shared beginnings are text: a prompt with pictures shares what stands before its first, whatever pictures the other
 * prompt has behind it. */
static void test_picture_beginnings(void)
{
	static uint32_t slot_histories[SHARING_SLOTS * CONTEXT],
		prompt[PICTURE_PROMPT];
	static struct live_session live[SHARING_SLOTS];
	char directory[] = "/tmp/anemone_snapshot_beginnings_XXXXXX";
	struct inference_engine *engine = NULL;
	struct http_server server;
	struct chat_images images;
	struct connection asked;
	expect(mkdtemp(directory) != NULL, "beginnings directory created");
	test_serving_set_engine(SHARING_SLOTS, 1, TEST_SERVING_ROWS, 0);
	test_serving_set_cone(CONE_ROWS);
	test_serving_set_function_model(true, 0);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK,
	       "beginnings engine opens");
	store_opened(&server, engine, directory);
	server.histories = slot_histories;
	server.shared_prefix_tokens = SHARING_LEAST;
	server.live.sessions = live;
	pictures_made(&asked, &images, prompt, 1u);
	memcpy(slot_histories, prompt, sizeof(prompt));
	server.slot_histories[0] =
		(struct slot_history){ .token_count = PICTURE_PROMPT,
				       .processed_count = PICTURE_PROMPT,
				       .cache_namespace = { .byte_count = 1 },
				       .reach_count = PICTURE_PROMPT };
	memset(server.slot_histories[0].image_identity, 1,
	       SERVER_IMAGE_IDENTITY_BYTES);
	expect(server_prefix_started(&server, 1, &asked, 0) &&
		       server.active[1].prompt_token_count >= SHARING_LEAST &&
		       server.active[1].prompt_token_count <=
			       PICTURE_FIRST_PLACE,
	       "two prompts with pictures share the text before the first");
	(void)final_taken(engine, NULL);
	free(server.active[1].token_ids);
	server.active[1] =
		(struct active_command){ .connection = NO_CONNECTION };
	images.images[0].token_begin = SHARING_LEAST - 1u;
	asked.prefix_attempted = false;
	expect(!server_prefix_started(&server, 1, &asked, 0) &&
		       server.live.shared_prefixes == 1u,
	       "a picture before the least tokens leaves nothing to share");
	server.histories = histories;
	store_closed(&server);
	test_serving_close();
	test_serving_set_cone(0);
	test_serving_set_function_model(false, 0);
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
	directory_removed(directory);
}

int main(void)
{
	for (uint32_t position = 0; position < CONTEXT; position++) {
		tokens[position] =
			(position * TOKEN_STRIDE + 1u) % TOKEN_VALUES;
	}
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
	test_snapshot_coverage();
	test_snapshot_replacement();
	test_full_index();
	test_long_session();
	test_needed_snapshot();
	test_start_past_budget();
	test_restart_order();
	test_unread_counted();
	test_version_isolation();
	test_weights_isolation();
	test_cancelled_prefill();
	test_exact_prefix_policy();
	test_saving_before_drop();
	test_spill_lineage();
	test_damaged_snapshots();
	test_longer_snapshots();
	test_refused_load();
	test_unfinished_saves();
	test_late_save();
#if CHECKING_HOOKS_ENABLED
	test_failed_close();
#endif
	test_short_snapshots();
	test_whole_prompt_saved();
	test_beginning_owners();
	test_picture_slots();
	test_picture_snapshots();
	test_spill_pictures();
	test_picture_beginnings();
	if (failures != 0) {
		return EXIT_FAILURE;
	}
	(void)puts(
		"serving snapshots: coverage, version and weights isolation, cancelled prefill, the save before "
		"a drop, the spill lineage, damaged files, unfinished saves, short snapshots, a whole prompt "
		"saved, beginnings' owners and prompts with pictures passed");
	return EXIT_SUCCESS;
}
