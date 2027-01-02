/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* fitq2_check.c: contract in fitq2_check.h. */
#include "fitq2_check.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "common/hooks.h"

#define READ_BYTES 8388608u
#define READ_ALIGNMENT 4096u
#define MOST_THREADS 64u
#define DIGITS_PER_BYTE 2u
#define RECEIPT_BYTES (PATH_MAX + 256u)
#define MOST_RECEIPTS_BYTES 16777216u
#define FOLDER_MODE 0700
#define FILE_MODE 0600

/* What one check shares with its threads. */
struct check {
	const struct fitq2_check_request *request;
	char (*receipts)[RECEIPT_BYTES]; /* one a shard; empty: not to be read */
	result_status *found; /* one a shard */
	_Atomic uint32_t next;
};

static void path_of(const struct check *check, uint32_t shard,
		    char path[PATH_MAX])
{
	(void)snprintf(path, PATH_MAX, "%s/%s", check->request->folder,
		       check->request->container->shards[shard].file_name);
}

/* The shard's line; false where the file cannot be described. */
static bool receipt_write(const struct check *check, uint32_t shard,
			  char text[RECEIPT_BYTES])
{
	const struct fitq2_shard *const file =
		&check->request->container->shards[shard];
	char path[PATH_MAX], real[PATH_MAX];
	char digest[SHA256_DIGEST_BYTES * DIGITS_PER_BYTE + 1u] = "";
	struct stat state;
	path_of(check, shard, path);
	if (realpath(path, real) == NULL || stat(real, &state) != 0)
		return false;
	for (size_t byte = 0; byte < SHA256_DIGEST_BYTES; byte++)
		(void)snprintf(digest + byte * DIGITS_PER_BYTE,
			       sizeof(digest) - byte * DIGITS_PER_BYTE, "%02x",
			       file->sha256[byte]);
	const int length = snprintf(
		text, RECEIPT_BYTES, "%s %" PRIu64 " %jd.%09ld %ju %s\n",
		digest, file->byte_count, (intmax_t)state.st_mtim.tv_sec,
		state.st_mtim.tv_nsec, (uintmax_t)state.st_ino, real);
	return length > 0 && (uint32_t)length < RECEIPT_BYTES;
}

MUST_CHECK static result_status
digest_read(int descriptor, uint64_t byte_count, bool is_direct, void *buffer,
	    unsigned char digest[SHA256_DIGEST_BYTES])
{
	struct sha256_stream stream;
	uint64_t read_bytes = 0;
	sha256_begin(&stream);
	result_status status = STATUS_OK;
	while (status == STATUS_OK && read_bytes < byte_count) {
		errno = 0;
		const ssize_t got = FAULT_POINT(fitq2_check_read) ?
					    -1 :
					    pread(descriptor, buffer,
						  READ_BYTES,
						  (off_t)read_bytes);
		if (got < 0 && errno == EINTR)
			continue;
		status = got <= 0 ? STATUS_INPUT_OUTPUT_ERROR :
				    sha256_feed(&stream, buffer, (size_t)got);
		if (status == STATUS_OK && !is_direct)
			(void)posix_fadvise(descriptor, (off_t)read_bytes, got,
					    POSIX_FADV_DONTNEED);
		read_bytes += got > 0 ? (uint64_t)got : 0u;
	}

	if (status == STATUS_OK && read_bytes != byte_count)
		return STATUS_CORRUPT_PACK;
	return status == STATUS_OK ? sha256_finish(&stream, digest) : status;
}

result_status fitq2_file_digest(int descriptor, uint64_t byte_count,
				unsigned char digest[SHA256_DIGEST_BYTES])
{
	if (descriptor < 0 || byte_count == 0 || byte_count > INT64_MAX ||
	    digest == NULL)
		return STATUS_INVALID_ARGUMENT;
	void *buffer = aligned_alloc(READ_ALIGNMENT, READ_BYTES);
	if (buffer == NULL)
		return STATUS_OUT_OF_MEMORY;
	const result_status status =
		digest_read(descriptor, byte_count, true, buffer, digest);
	free(buffer);
	return status;
}

/* The file's digest against the manifest's, read from its start to its end. */
MUST_CHECK static result_status shard_check(const struct check *check,
					    uint32_t shard, void *buffer)
{
	const struct fitq2_shard *const file =
		&check->request->container->shards[shard];
	unsigned char digest[SHA256_DIGEST_BYTES];
	char path[PATH_MAX];
	path_of(check, shard, path);
	int descriptor = open(path, O_RDONLY | O_CLOEXEC | O_DIRECT);
	const bool is_direct = descriptor >= 0;
	if (!is_direct)
		descriptor = open(path, O_RDONLY | O_CLOEXEC);
	if (descriptor < 0)
		return STATUS_INPUT_OUTPUT_ERROR;
	const result_status status = digest_read(descriptor, file->byte_count,
						 is_direct, buffer, digest);
	(void)close(descriptor);
	if (status == STATUS_OK &&
	    memcmp(digest, file->sha256, sizeof(digest)) != 0)
		return STATUS_CORRUPT_PACK;
	return status;
}

static void *shards_take(void *argument)
{
	struct check *const check = argument;
	const uint32_t count = check->request->container->shard_count;
	void *const buffer = FAULT_POINT(fitq2_check_memory) ?
				     NULL :
				     aligned_alloc(READ_ALIGNMENT, READ_BYTES);
	for (uint32_t shard;
	     (shard = atomic_fetch_add_explicit(&check->next, 1u,
						memory_order_relaxed)) < count;)
		if (check->receipts[shard][0] != '\0')
			check->found[shard] =
				buffer == NULL ?
					STATUS_OUT_OF_MEMORY :
					shard_check(check, shard, buffer);
	free(buffer);
	return NULL;
}

/* The receipts file whole, as a string; NULL: there is none to read. */
static char *receipts_read(const char *path)
{
	struct stat state;
	const int descriptor = path == NULL ? -1 :
					      open(path, O_RDONLY | O_CLOEXEC);
	if (descriptor < 0)
		return NULL;
	char *text = NULL;
	if (fstat(descriptor, &state) == 0 && S_ISREG(state.st_mode) &&
	    state.st_size <= (off_t)MOST_RECEIPTS_BYTES)
		text = calloc(1u, (size_t)state.st_size + 1u);
	if (text != NULL && read(descriptor, text, (size_t)state.st_size) < 0)
		text[0] = '\0';
	(void)close(descriptor);
	return text;
}

/* A line for each shard read and found right, behind those that are there. */
static bool receipts_append(const struct check *check)
{
	const char *const path = check->request->receipts_path;
	char folder[PATH_MAX];
	if (path == NULL ||
	    snprintf(folder, sizeof(folder), "%s", path) >= PATH_MAX)
		return false;
	/* its folder with every parent: a new home has none of them */
	for (char *slash = strchr(folder, '/'); slash != NULL;
	     slash = strchr(slash + 1u, '/')) {
		*slash = '\0';
		(void)mkdir(folder, FOLDER_MODE);
		*slash = '/';
	}
	const int descriptor = open(
		path, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, FILE_MODE);
	bool is_kept = descriptor >= 0;
	for (uint32_t shard = 0;
	     is_kept && shard < check->request->container->shard_count;
	     shard++) {
		const char *const line = check->receipts[shard];
		const size_t bytes = strlen(line);
		if (bytes != 0 && check->found[shard] == STATUS_OK)
			is_kept = write(descriptor, line, bytes) ==
				  (ssize_t)bytes;
	}
	if (descriptor >= 0)
		is_kept = close(descriptor) == 0 && is_kept;
	return is_kept;
}

/* The lines of the shards to be read; the others' stay empty. */
MUST_CHECK static result_status
receipts_choose(struct check *check, struct fitq2_check_summary *summary,
		char problem[FITQ2_PROBLEM_BYTES])
{
	const struct fitq2_check_request *const request = check->request;
	char *const known = receipts_read(request->receipts_path);
	result_status status = STATUS_OK;
	for (uint32_t shard = 0;
	     status == STATUS_OK && shard < request->container->shard_count;
	     shard++) {
		const struct fitq2_shard *const file =
			&request->container->shards[shard];
		char *const line = check->receipts[shard];
		if (request->needed != NULL ? !request->needed[shard] :
					      !file->is_present)
			continue;
		if (!receipt_write(check, shard, line)) {
			(void)snprintf(problem, FITQ2_PROBLEM_BYTES,
				       "%s/%s cannot be read: %s",
				       request->folder, file->file_name,
				       strerror(errno));
			status = STATUS_INPUT_OUTPUT_ERROR;
		} else if (known != NULL && strstr(known, line) != NULL) {
			line[0] = '\0';
			summary->known_count++;
		} else {
			summary->read_count++;
			summary->read_bytes += file->byte_count;
		}
	}
	free(known);
	return status;
}

result_status fitq2_shards_check(const struct fitq2_check_request *request,
				 struct fitq2_check_summary *summary_out,
				 char problem[FITQ2_PROBLEM_BYTES])
{
	if (request == NULL || request->container == NULL ||
	    request->folder == NULL || request->thread_count == 0 ||
	    summary_out == NULL || problem == NULL)
		return STATUS_INVALID_ARGUMENT;
	const uint32_t count = request->container->shard_count;
	struct check check = { .request = request };
	struct fitq2_check_summary summary = { .receipts_kept = true };
	pthread_t threads[MOST_THREADS];
	uint32_t started = 0;
	check.receipts =
		FAULT_POINT(fitq2_check_memory) ?
			NULL :
			calloc((size_t)count + 1u, sizeof(*check.receipts));
	check.found = calloc((size_t)count + 1u, sizeof(*check.found));
	result_status status =
		check.receipts == NULL || check.found == NULL ?
			STATUS_OUT_OF_MEMORY :
			receipts_choose(&check, &summary, problem);
	/* this thread is one of them: without any other the check still ends */
	while (status == STATUS_OK && started + 1u < request->thread_count &&
	       started + 1u < summary.read_count && started < MOST_THREADS &&
	       pthread_create(&threads[started], NULL, shards_take, &check) ==
		       0)
		started++;
	if (status == STATUS_OK && summary.read_count != 0)
		(void)shards_take(&check);
	for (uint32_t thread = 0; thread < started; thread++)
		(void)pthread_join(threads[thread], NULL);
	if (status == STATUS_OK && summary.read_count != 0)
		summary.receipts_kept = receipts_append(&check);
	for (uint32_t shard = 0; status == STATUS_OK && shard < count;
	     shard++) {
		status = check.found[shard];
		if (status != STATUS_OK)
			(void)snprintf(
				problem, FITQ2_PROBLEM_BYTES,
				status == STATUS_CORRUPT_PACK ?
					"%s/%s is not the file the manifest names: another sha256" :
					"%s/%s cannot be read",
				request->folder,
				request->container->shards[shard].file_name);
	}
	free(check.receipts);
	free(check.found);
	if (status == STATUS_OK)
		*summary_out = summary;
	return status;
}
