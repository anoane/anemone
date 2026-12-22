/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Real filesystem refusal cases; the driver supplies an isolated temporary directory and deadline. The case fakes
 * server_sessions.c's status calls and session commands through its checking seam (server_sessions.h). */
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "engine/server/server_folder.h"
#include "engine/server/server_sessions.h"
#include "support/engine_model_numbers.h"

#if !CHECKING_HOOKS_ENABLED
#error "snapshot_paths needs server_sessions.c's checking seam: build it with CHECKING_HOOKS_ENABLED=1"
#endif

static const char *test_foreign_directory;
static bool test_nonregular_file;
static bool test_without_memory;
static unsigned test_session_commands;

static int test_lstat(const char *path, struct stat *status)
{
	const int result = lstat(path, status);
	if (result == 0 && test_foreign_directory != NULL &&
	    strcmp(path, test_foreign_directory) == 0) {
		status->st_uid = geteuid() ^ 1u;
	}
	return result;
}

static int test_fstat(int descriptor, struct stat *status)
{
	if (test_without_memory) {
		errno = ENOMEM;
		return -1;
	}
	const int result = fstat(descriptor, status);
	if (result == 0 && test_nonregular_file) {
		status->st_mode = S_IFIFO;
	}
	return result;
}

MUST_CHECK static result_status
test_session_state(struct inference_engine *engine, uint32_t slot,
		   struct session_state *output)
{
	(void)engine;
	(void)slot;
	*output = (struct session_state){ .reach_count = TEST_KEPT_GRANULE };
	return STATUS_OK;
}

MUST_CHECK static result_status
test_session_refusal(struct inference_engine *engine,
		     const struct session_command *command)
{
	(void)engine;
	(void)command;
	test_session_commands++;
	return STATUS_INVALID_ARGUMENT;
}

#define TEST_ARGUMENT_COUNT 3
#define TEST_DIRECTORY_ARGUMENT 2 /* after the program and the case's name */
#define TEST_PERMISSIVE_GROUP 0720
#define TEST_PERMISSIVE_OTHER 0702
#define TEST_FILE_BYTES 5u

static bool test_file(const char *path, const struct session_store *store)
{
	struct snapshot_head head = { .identity = store->identity,
				      .payload_bytes = 1,
				      .version = SNAPSHOT_VERSION,
				      .token_count = 1,
				      .reach_count = 1,
				      .cache_namespace = { .byte_count = 1 } };
	memcpy(head.magic, SNAPSHOT_MAGIC, sizeof(head.magic));
	uint32_t token = 1;
	unsigned char payload = 1;
	head.digest = snapshot_head_digest(&head, &token);
	const int descriptor =
		open(path, O_WRONLY | O_CREAT | O_EXCL, FILE_MODE);
	if (descriptor < 0) {
		return false;
	}
	const bool written =
		bytes_moved(descriptor, &head, sizeof(head), 0, true) &&
		bytes_moved(descriptor, &token, sizeof(token), sizeof(head),
			    true) &&
		bytes_moved(descriptor, &payload, sizeof(payload),
			    (off_t)(sizeof(head) + sizeof(token)), true);
	const bool closed = close(descriptor) == 0;
	return written && closed;
}

static bool test_directory(struct http_server *server, const char *name,
			   const char *base)
{
	char session[PATH_CAPACITY], version[PATH_CAPACITY],
		target[PATH_CAPACITY];
	const int session_length =
		snprintf(session, sizeof(session), "%s/sessions", base);
	const int version_length =
		snprintf(version, sizeof(version),
			 "%s/sessions/" SNAPSHOT_SUBDIRECTORY, base);
	const int target_length =
		snprintf(target, sizeof(target), "%s/target", base);
	if (session_length < 0 || (size_t)session_length >= sizeof(session) ||
	    version_length < 0 || (size_t)version_length >= sizeof(version) ||
	    target_length < 0 || (size_t)target_length >= sizeof(target) ||
	    mkdir(session, DIRECTORY_MODE) != 0 ||
	    mkdir(version, DIRECTORY_MODE) != 0) {
		return false;
	}
	const char *const changed = strstr(name, "version") != NULL ? version :
								      session;
	if (strstr(name, "group") != NULL || strstr(name, "other") != NULL) {
		if (chmod(changed, strstr(name, "group") != NULL ?
					   TEST_PERMISSIVE_GROUP :
					   TEST_PERMISSIVE_OTHER) != 0) {
			return false;
		}
	} else if (strstr(name, "owner") != NULL) {
		/* Model foreign ownership without requiring a privileged chown. */
		test_foreign_directory = changed;
	} else if (strstr(name, "symlink") != NULL) {
		if (strcmp(changed, session) == 0 && rmdir(version) != 0) {
			return false;
		}
		if (rmdir(changed) != 0 || mkdir(target, DIRECTORY_MODE) != 0 ||
		    symlink(target, changed) != 0) {
			return false;
		}
	}
	server->session_directory = session;
	const result_status status = server_sessions_open(server);
	const bool safe = strcmp(name, "directory_safe") == 0;
	const bool passed = safe ? status == STATUS_OK &&
					    server->store != NULL :
				   status == STATUS_INPUT_OUTPUT_ERROR &&
					    server->store == NULL;
	server_sessions_close(server);
	server->session_directory = NULL;
	return passed;
}

static char test_name[NAME_CAPACITY]; /* the last session command's file */

/* A session command to its end, which is the engine's refusal at the latest: whether the engine was asked. */
static bool test_asked(struct http_server *server, uint32_t operation)
{
	const unsigned asked = test_session_commands;
	bool goes_on = session_started(server, 0, operation, 0);
	if (goes_on)
		memcpy(test_name, server->active[0].file->name,
		       sizeof(test_name));
	while (goes_on) {
		struct pollfd entry = { server_sessions_descriptor(server),
					POLLIN, 0 };
		(void)poll(&entry, 1, 1);
		server_sessions_polled(server, folder_seconds());
		goes_on = server->active[0].file != NULL ||
			  folder_waits_since(server->store->folder) != 0.0;
	}
	return test_session_commands != asked;
}

static bool test_partial(struct http_server *server, const char *name)
{
	struct session_store *const store = server->store;
	/* static: the server holds it past the early returns */
	static uint32_t tokens[TEST_KEPT_GRANULE];
	server->histories = tokens;
	server->slot_histories[0].processed_count = TEST_KEPT_GRANULE;
	/* The engine refuses after the file was made, which goes: our newly created one alone. */
	struct stat status;
	char path[PATH_CAPACITY], target[PATH_CAPACITY];
	if (!test_asked(server, SESSION_SAVE) ||
	    !path_of(store, test_name, PARTIAL_SUFFIX, path) ||
	    !path_of(store, "target", "", target) ||
	    lstat(path, &status) == 0) {
		return false;
	}
	const char *const held = strstr(name, "symlink") != NULL ? target :
								   path;
	const int descriptor =
		open(held, O_WRONLY | O_CREAT | O_EXCL, FILE_MODE);
	if (descriptor < 0) {
		return false;
	}
	char expected[TEST_FILE_BYTES] = "held";
	const bool written =
		bytes_moved(descriptor, expected, sizeof(expected), 0, true);
	const bool closed = close(descriptor) == 0;
	if (!written || !closed ||
	    (held == target && symlink(target, path) != 0)) {
		return false;
	}
	const bool refused = !test_asked(server, SESSION_SAVE);
	char actual[TEST_FILE_BYTES] = { 0 };
	const int read_descriptor = open(held, O_RDONLY | O_CLOEXEC);
	const bool untouched = read_descriptor >= 0 &&
			       fstat(read_descriptor, &status) == 0 &&
			       status.st_size == (off_t)sizeof(expected) &&
			       bytes_moved(read_descriptor, actual,
					   sizeof(actual), 0, false) &&
			       memcmp(actual, expected, sizeof(actual)) == 0;
	if (read_descriptor >= 0) {
		(void)close(read_descriptor);
	}
	server->histories = NULL;
	return refused && untouched;
}

static bool test_snapshot(struct http_server *server, const char *name)
{
	struct session_store *const store = server->store;
	char path[PATH_CAPACITY], target[PATH_CAPACITY];
	if (!path_of(store, "hostile", SNAPSHOT_SUFFIX, path) ||
	    !path_of(store, "target", "", target)) {
		return false;
	}
	if (strncmp(name, "partial_", strlen("partial_")) == 0) {
		return test_partial(server, name);
	}
	if (strstr(name, "fifo") != NULL) {
		if (mkfifo(path, FILE_MODE) != 0) {
			return false;
		}
	} else if (strstr(name, "symlink") != NULL) {
		if (!test_file(target, store) || symlink(target, path) != 0) {
			return false;
		}
	} else {
		if (!test_file(path, store)) {
			return false;
		}
		test_without_memory = strstr(name, "memory") != NULL;
		test_nonregular_file = !test_without_memory;
	}
	if (strstr(name, "read") != NULL) {
		snapshot_read(store, "hostile.snapshot");
		struct stat status;
		const bool is_there = lstat(path, &status) == 0;
		/* one that could not be read now stays, counted in the budget */
		return store->snapshot_count == 0 &&
		       is_there == test_without_memory &&
		       store->unread_count == (test_without_memory ? 1u : 0u) &&
		       (!test_without_memory ||
			(strcmp(store->unread[0], "hostile.snapshot") == 0 &&
			 store->unread_bytes[0] == (uint64_t)status.st_size));
	}
	uint32_t held = 1;
	struct snapshot *const snapshot = &store->snapshots[0];
	*snapshot =
		(struct snapshot){ .token_ids = &held,
				   .token_count = 1,
				   .reach_count = 1,
				   .file_bytes = sizeof(struct snapshot_head) +
						 sizeof(held) + 1u,
				   .cache_namespace = { .byte_count = 1 } };
	if (strstr(name, "match") != NULL) {
		const struct snapshot_head expected = {
			.identity = store->identity,
			.payload_bytes = 1,
			.token_count = 1,
			.reach_count = 1,
			.cache_namespace = { .byte_count = 1 }
		};
		struct snapshot_head loaded;
		const int descriptor =
			open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
		const bool refused = descriptor >= 0 &&
				     !snapshot_matches(descriptor, &expected,
						       snapshot->file_bytes,
						       &loaded);
		if (descriptor >= 0) {
			(void)close(descriptor);
		}
		return refused;
	}
	/* The production load path frees the indexed tokens on refusal. */
	snapshot->token_ids = malloc(sizeof(held));
	if (snapshot->token_ids == NULL) {
		return false;
	}
	*snapshot->token_ids = held;
	memcpy(snapshot->name, "hostile", sizeof("hostile"));
	store->snapshot_count = 1;
	if (test_asked(server, SESSION_LOAD)) {
		return false;
	}
	/* a file that could not be read stays this store's, set aside; another's is forgotten */
	return test_without_memory ? store->snapshot_count == 1 &&
					     store->snapshots[0].is_set_aside :
				     store->snapshot_count == 0;
}

int main(int count, char **arguments)
{
	server_sessions_calls.path_status = test_lstat;
	server_sessions_calls.descriptor_status = test_fstat;
	server_sessions_calls.session = test_session_refusal;
	server_sessions_calls.session_state = test_session_state;
	if (count != TEST_ARGUMENT_COUNT) {
		return 1;
	}
	struct http_server *const server = calloc(1, sizeof(*server));
	if (server == NULL) {
		return 1;
	}
	server->description.context_token_limit = TEST_KEPT_GRANULE;
	server->model = test_engine_model_numbers;
	server->description.session_slot_count = 1;
	server->description.weights_digest = 1;
	/* the run's per-slot tables, as a run starts them (server_tables): session_started indexes them */
	bool passed = server_tables(server) == STATUS_OK;
	if (!passed) {
		(void)fputs(
			"FAILED: the server takes its tables for one slot\n",
			stderr);
	} else if (strncmp(arguments[1], "directory_", strlen("directory_")) ==
		   0) {
		passed = test_directory(server, arguments[1],
					arguments[TEST_DIRECTORY_ARGUMENT]);
	} else {
		server->store = calloc(1, sizeof(*server->store));
		passed = server->store != NULL;
		if (passed) {
			server->store->folder = folder_opened();
			passed = server->store->folder != NULL;
		}
		if (passed) {
			server->store->identity = 1;
			server->store->context_limit = TEST_KEPT_GRANULE;
			const int length =
				snprintf(server->store->directory,
					 sizeof(server->store->directory), "%s",
					 arguments[TEST_DIRECTORY_ARGUMENT]);
			passed = length >= 0 &&
				 (size_t)length <
					 sizeof(server->store->directory) &&
				 test_snapshot(server, arguments[1]);
		}
		server_sessions_close(server);
	}
	server_tables_free(server);
	free(server);
	if (!passed) {
		(void)fprintf(stderr, "FAILED: snapshot path %s\n",
			      arguments[1]);
	}
	return passed ? 0 : 1;
}
