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
#include <time.h>
#include <unistd.h>

#include "engine/runtime/scheduler/front_end_seam.h"
#include "engine/input/image/request_images.h"
#include "support/test_geometry.h"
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
#define MAP_SEGMENTS \
	3u /* the header and the tables, the stage extent, the experts */
#define SHARING_SLOTS 2u
#define SHARING_LEAST 512u /* --shared_prefix_tokens */
#define SHARING_TAIL 2000u /* a prompt's own tokens after a saved session's */
#define OTHER_NAMESPACE_BYTES 2u /* another user's namespace */
#define FAILED_BEGINNING_TAG 7u

struct test_snapshot_head {
	char magic[SNAPSHOT_MAGIC_BYTES];
	uint64_t identity, payload_bytes, digest;
	uint32_t version, token_count, reach_count, decoder_from;
	uint8_t image_identity[SERVER_IMAGE_IDENTITY_BYTES];
	struct cache_namespace cache_namespace;
};

static uint32_t tokens[CONTEXT];
static uint32_t histories[CONTEXT];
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

/* The bytes of the store's snapshot files. */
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
		bytes += strstr(entry->d_name, ".snapshot") != NULL &&
					 stat(path, &status) == 0 ?
				 (uint64_t)status.st_size :
				 0u;
	}
	if (listing != NULL)
		(void)closedir(listing);
	return bytes;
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

static struct generation_event store_command_ended(struct http_server *server)
{
	const struct generation_event event = final_taken(server->engine, NULL);
	expect(server_session_final(server, 0, &event),
	       "session final handled");
	free(server->active[0].token_ids);
	server->active[0] =
		(struct active_command){ .connection = NO_CONNECTION };
	return event;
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
			struct test_snapshot_head head = { 0 };
			changed = descriptor >= 0 &&
				  pread(descriptor, &head, sizeof(head), 0) ==
					  (ssize_t)sizeof(head);
			if (changed && changes_tokens != 0) {
				const uint32_t different = tokens[0] ^ 1u;
				changed = pwrite(descriptor, &different,
						 sizeof(different),
						 (off_t)sizeof(head)) ==
					  (ssize_t)sizeof(different);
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
		expect(!server_session_before(&server, 0, tokens,
					      PREFIX_COUNT + 1u, 0),
		       "a changed namespace or token prefix is refused before engine load");
		if (server.active[0].token_ids != NULL) {
			store_command_finished(&server);
		}
		expect(snapshots_counted(NULL, NULL) == 1,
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
	expect(chat_images_identity(&images, ARITHMETIC_CLASS_SM_80,
				    cmp_identity) == STATUS_OK &&
		       chat_images_identity(&images,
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

/* A full index (MOST_SNAPSHOTS files) takes a new snapshot: the least recently used goes, one set aside first. The
 * index is filled with stand-ins of another namespace, which no save covers, each with a file of its own. */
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
		for (uint32_t index = 0;
		     store != NULL && index < MOST_SNAPSHOTS; index++) {
			struct snapshot *const one = &store->snapshots[index];
			*one = (struct snapshot){
				.token_ids = calloc(1, sizeof(uint32_t)),
				.token_count = 1,
				.reach_count = 1,
				.file_bytes = 1,
				.last_used = ++store->uses,
				.cache_namespace = { .byte_count =
							     STAND_IN_NAMESPACE_BYTES },
				.is_set_aside = set_aside != 0 && index == aside
			};
			(void)snprintf(one->name, sizeof(one->name),
				       "stand_in_%02u", index);
			expect(store_path(one->name, path) &&
				       file_written(path, "x", 1),
			       "a stand-in's file");
			store->snapshot_count++;
		}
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
		struct generation_event event = final_taken(engine, NULL);
		event.event_kind = GENERATION_EVENT_FAILED;
		event.status = (uint32_t)STATUS_OUT_OF_MEMORY;
		expect(server_session_final(&server, 0, &event),
		       "the failed load handled");
		free(server.active[0].token_ids);
		server.active[0] =
			(struct active_command){ .connection = NO_CONNECTION };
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
		       !server.engine_failed,
	       "no snapshot of the failed save, the server serving");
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

/* A session saved on one set of weights, then a server of the same model, split and tokenizer on another: it takes
 * nothing of the first's and deletes nothing, not a file an older release left in the version's folder either; back on
 * the first weights, the first session loads. */
static void weights_isolated(const char *directory, uint64_t first,
			     uint64_t second)
{
	char old_file[PATH_BYTES], first_folder[PATH_CAPACITY] = "";
	struct http_server server;
	const uint64_t weights[] = { first, second, first };
	struct test_snapshot_head head = { .version = SNAPSHOT_VERSION,
					   .token_count = 1 };
	memcpy(head.magic, "anemone snapshot", SNAPSHOT_MAGIC_BYTES);
	expect(first != 0 && second != 0 && first != second,
	       "other weights have another digest");
	(void)snprintf(old_file, sizeof(old_file), "%s/" SNAPSHOT_SUBDIRECTORY,
		       directory);
	expect(mkdir(old_file, S_IRWXU) == 0 || errno == EEXIST,
	       "an older release's version folder");
	(void)snprintf(old_file, sizeof(old_file),
		       "%s/" SNAPSHOT_SUBDIRECTORY "/old-%016llx.snapshot",
		       directory, (unsigned long long)second);
	expect(file_written(old_file, &head, sizeof(head)),
	       "an older release's snapshot");
	for (uint32_t run = 0; run < sizeof(weights) / sizeof(weights[0]);
	     run++) {
		struct inference_engine *engine = NULL;
		struct stat status;
		test_serving_set_weights(weights[run]);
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
			       "other weights take no session of the first's" :
			       "the first weights' session loads again");
		if (run <= 1u) {
			prefilling(engine, 0, FIRST_COUNT);
			store_saved(&server, FIRST_COUNT);
		}
		if (run == 0)
			memcpy(first_folder, store_folder,
			       sizeof(first_folder));
		expect((strcmp(first_folder, store_folder) == 0) == (run != 1u),
		       "each set of weights has its own folder");
		expect(snapshots_counted(NULL, NULL) == 1 &&
			       stat(old_file, &status) == 0 &&
			       status.st_size == (off_t)sizeof(head),
		       "one session a folder, the older release's file as it was");
		store_closed(&server);
		test_serving_close();
	}
	test_serving_set_weights(TEST_SERVING_WEIGHTS);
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
	weights_isolated(directory, weights_digest_of(paths[FIRST_PACK]),
			 weights_digest_of(paths[SECOND_PACK]));
	weights_isolated(directory, weights_digest_of(paths[FIRST_MAP]),
			 weights_digest_of(paths[SECOND_MAP]));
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
			       server.store->saving_token_count,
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
			.descriptor = -1,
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
	test_short_snapshots();
	test_beginning_owners();
	if (failures != 0) {
		return EXIT_FAILURE;
	}
	(void)puts(
		"serving snapshots: coverage, version and weights isolation, cancelled prefill, the save before "
		"a drop, the spill lineage, damaged files, unfinished saves, short snapshots and beginnings' owners "
		"passed");
	return EXIT_SUCCESS;
}
