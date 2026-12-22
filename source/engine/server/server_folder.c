/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * server_folder.c: the session folder's thread (server_folder.h). One thread takes the work given in order and hands
 * it back through an event descriptor the server polls. While it reads or writes a session's tokens it notes each
 * piece, so that a slow disk is told from one that does not answer.
 */
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "common/hooks.h"
#include "server_folder.h"

#define PIECE_BYTES (1u << 20u) /* between two notes of its progress */
#define NANOSECONDS_PER_SECOND 1e9
#define PROBE_BYTES 4096u

struct session_folder {
	pthread_mutex_t lock; /* guards everything below but the descriptor */
	pthread_cond_t changed; /* on the monotonic clock */
	pthread_t thread;
	int descriptor; /* counts the work done and not taken */
	struct folder_work *given, *done; /* in order */
	bool is_busy, is_ending, is_over, is_left;
	double moved_at; /* the busy thread's last progress */
};

double folder_seconds(void)
{
	struct timespec now = { 0 };
	(void)clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec + (double)now.tv_nsec / NANOSECONDS_PER_SECOND;
}

static void work_joined(struct folder_work **last, struct folder_work *work)
{
	while (*last != NULL)
		last = &(*last)->next;
	work->next = NULL;
	*last = work;
}

static struct folder_work *work_first(struct folder_work **first)
{
	struct folder_work *const work = *first;
	*first = work != NULL ? work->next : NULL;
	return work;
}

void folder_work_freed(struct folder_work *work)
{
	if (work != NULL)
		free(work->token_ids);
	free(work);
}

/* The bytes at offset, each piece noted */
static bool pieces_moved(struct session_folder *folder,
			 const struct folder_work *work, void *bytes,
			 size_t byte_count, off_t offset, bool is_write)
{
	bool is_moved = true;
	for (size_t done = 0; is_moved && done < byte_count;) {
		const size_t left = byte_count - done;
		const size_t piece = left < PIECE_BYTES ? left : PIECE_BYTES;
		is_moved = bytes_moved(work->descriptor,
				       (unsigned char *)bytes + done, piece,
				       offset + (off_t)done, is_write);
		(void)pthread_mutex_lock(&folder->lock);
		folder->moved_at = folder_seconds();
		(void)pthread_mutex_unlock(&folder->lock);
		done += piece;
	}
	return is_moved;
}

static size_t token_bytes_of(const struct folder_work *work)
{
	return (size_t)work->head.token_count * sizeof(*work->token_ids);
}

static bool is_placed(const struct folder_work *work)
{
	const off_t payload = (off_t)(sizeof(work->head) + token_bytes_of(work));
	return lseek(work->descriptor, payload, SEEK_SET) == payload;
}

static void file_left(struct folder_work *work)
{
	if (work->descriptor >= 0)
		(void)close(work->descriptor);
	if (work->is_save && work->descriptor >= 0)
		(void)unlink(work->path);
	work->descriptor = -1;
}

static void save_opened(struct session_folder *folder, struct folder_work *work)
{
	work->descriptor = open(work->path,
				O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC |
					O_NOFOLLOW,
				FILE_MODE);
	work->is_done = work->descriptor >= 0 &&
			pieces_moved(folder, work, &work->head,
				     sizeof(work->head), 0, true) &&
			pieces_moved(folder, work, work->token_ids,
				     token_bytes_of(work), sizeof(work->head),
				     true) &&
			is_placed(work);
	if (!work->is_done)
		file_left(work);
}

/* Binds the opened inode to its indexed identity and tokens. A filename can outlive that binding after another process
 * replaces a cache file; such a file is a miss, not permission to load or delete its replacement. */
static void load_opened(struct session_folder *folder, struct folder_work *work)
{
	const size_t token_bytes = token_bytes_of(work);
	uint32_t *const token_ids = malloc(token_bytes);
	errno = 0;
	work->descriptor = open(work->path, O_RDONLY | O_CLOEXEC | O_NONBLOCK |
						    O_NOFOLLOW);
	const bool is_absent = work->descriptor < 0 &&
			       (errno == ENOENT || errno == ELOOP);
	struct snapshot_head head;
	work->is_done =
		token_ids != NULL && work->descriptor >= 0 &&
		snapshot_matches(work->descriptor, &work->head,
				 work->file_bytes, &head) &&
		pieces_moved(folder, work, token_ids, token_bytes,
			     (off_t)sizeof(head), false) &&
		memcmp(token_ids, work->token_ids, token_bytes) == 0 &&
		head.digest == snapshot_head_digest(&head, token_ids) &&
		is_placed(work);
	work->was_refused = !work->is_done && !is_absent &&
			    (token_ids == NULL ||
			     (errno != 0 && errno != EINTR));
	free(token_ids);
	if (!work->is_done)
		file_left(work);
}

static void save_ended(struct folder_work *work)
{
	const size_t token_bytes = token_bytes_of(work);
	const off_t end = lseek(work->descriptor, 0, SEEK_CUR);
	struct snapshot_head *const head = &work->head;
	const uint64_t front_bytes = sizeof(*head) + token_bytes;
	const bool is_whole = end > 0 && (uint64_t)end > front_bytes;
	head->payload_bytes = is_whole ? (uint64_t)end - front_bytes : 0;
	head->digest = snapshot_head_digest(head, work->token_ids);
	work->file_bytes = is_whole ? (uint64_t)end : 0;
	const bool is_written = is_whole &&
				bytes_moved(work->descriptor, head,
					    sizeof(*head), 0, true);
	/* a network folder may say only here that it had no room */
	const bool is_closed = close(work->descriptor) == 0 &&
			       !FAULT_POINT(session_close);
	work->descriptor = -1;
	work->is_done = is_written && is_closed &&
			rename(work->path, work->whole) == 0;
	if (!work->is_done)
		(void)unlink(work->path);
}

/* Any return is an answer, a failure too. */
static void folder_probed(const struct folder_work *work)
{
	unsigned char bytes[PROBE_BYTES] = { 0 };
	(void)unlink(work->path);
	const int descriptor = open(work->path,
				    O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC |
					    O_NOFOLLOW,
				    FILE_MODE);
	if (descriptor < 0)
		return;
	if (bytes_moved(descriptor, bytes, sizeof(bytes), 0, true))
		(void)fsync(descriptor);
	(void)close(descriptor);
	(void)unlink(work->path);
}

/* Whether the store waits for its answer */
static bool step_answers(struct session_folder *folder,
			 struct folder_work *work)
{
	work->is_done = false;
	work->was_refused = false;
	switch (work->step) {
	case FOLDER_SAVE_OPENED:
		save_opened(folder, work);
		return true;
	case FOLDER_LOAD_OPENED:
		load_opened(folder, work);
		return true;
	case FOLDER_SAVE_ENDED:
		save_ended(work);
		return true;
	case FOLDER_PROBED:
		folder_probed(work);
		return true;
	case FOLDER_LEFT:
		file_left(work);
		return false;
	case FOLDER_REMOVED:
		(void)unlink(work->path);
		return false;
	default:
		return false;
	}
}

static void folder_freed(struct session_folder *folder)
{
	while (folder->given != NULL)
		folder_work_freed(work_first(&folder->given));
	while (folder->done != NULL) {
		struct folder_work *const work = work_first(&folder->done);
		if (work->descriptor >= 0)
			(void)close(work->descriptor);
		folder_work_freed(work);
	}
	(void)close(folder->descriptor);
	(void)pthread_cond_destroy(&folder->changed);
	(void)pthread_mutex_destroy(&folder->lock);
	free(folder);
}

static void *folder_main(void *argument)
{
	struct session_folder *const folder = argument;
	(void)pthread_mutex_lock(&folder->lock);
	for (;;) {
		while (folder->given == NULL && !folder->is_ending)
			(void)pthread_cond_wait(&folder->changed,
						&folder->lock);
		if (folder->given == NULL || folder->is_left)
			break;
		struct folder_work *const work = work_first(&folder->given);
		folder->is_busy = true;
		folder->moved_at = folder_seconds();
		(void)pthread_mutex_unlock(&folder->lock);
		const bool answers = step_answers(folder, work);
		if (!answers)
			folder_work_freed(work);
		(void)pthread_mutex_lock(&folder->lock);
		folder->is_busy = false;
		if (answers) {
			work_joined(&folder->done, work);
			(void)eventfd_write(folder->descriptor, 1);
		}
	}
	folder->is_over = true;
	const bool is_left = folder->is_left;
	(void)pthread_cond_broadcast(&folder->changed);
	(void)pthread_mutex_unlock(&folder->lock);
	if (is_left)
		folder_freed(folder);
	return NULL;
}

struct session_folder *folder_opened(void)
{
	pthread_condattr_t monotonic;
	struct session_folder *const folder =
		FAULT_POINT(server_memory) ? NULL : calloc(1, sizeof(*folder));
	if (folder == NULL)
		return NULL;
	folder->descriptor =
		eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC | EFD_SEMAPHORE);
	if (folder->descriptor < 0) {
		free(folder);
		return NULL;
	}
	(void)pthread_condattr_init(&monotonic);
	(void)pthread_condattr_setclock(&monotonic, CLOCK_MONOTONIC);
	(void)pthread_cond_init(&folder->changed, &monotonic);
	(void)pthread_condattr_destroy(&monotonic);
	(void)pthread_mutex_init(&folder->lock, NULL);
	if (pthread_create(&folder->thread, NULL, folder_main, folder) != 0) {
		folder_freed(folder);
		return NULL;
	}
	return folder;
}

void folder_closed(struct session_folder *folder, double limit_seconds)
{
	if (folder == NULL)
		return;
	(void)pthread_mutex_lock(&folder->lock);
	folder->is_ending = true;
	(void)pthread_cond_broadcast(&folder->changed);
	while (!folder->is_over && !folder->is_left) {
		const double from = folder->is_busy ? folder->moved_at :
						      folder_seconds(),
			     until = from + limit_seconds;
		const struct timespec deadline = {
			.tv_sec = (time_t)until,
			.tv_nsec = (long)((until - (double)(time_t)until) *
					  NANOSECONDS_PER_SECOND)
		};
		folder->is_left = pthread_cond_timedwait(&folder->changed,
							 &folder->lock,
							 &deadline) ==
					  ETIMEDOUT &&
				  folder->is_busy &&
				  folder_seconds() >=
					  folder->moved_at + limit_seconds;
	}
	const bool is_left = folder->is_left;
	const pthread_t thread = folder->thread;
	(void)pthread_mutex_unlock(&folder->lock);
	if (is_left) {
		(void)pthread_detach(thread);
	} else {
		(void)pthread_join(thread, NULL);
		folder_freed(folder);
	}
}

void folder_given(struct session_folder *folder, struct folder_work *work)
{
	work->is_given = true;
	(void)pthread_mutex_lock(&folder->lock);
	work_joined(&folder->given, work);
	(void)pthread_cond_broadcast(&folder->changed);
	(void)pthread_mutex_unlock(&folder->lock);
}

struct folder_work *folder_taken(struct session_folder *folder)
{
	eventfd_t count = 0;
	(void)pthread_mutex_lock(&folder->lock);
	struct folder_work *const work = work_first(&folder->done);
	if (work != NULL) {
		(void)eventfd_read(folder->descriptor, &count);
		work->is_given = false;
	}
	(void)pthread_mutex_unlock(&folder->lock);
	return work;
}

int folder_descriptor(const struct session_folder *folder)
{
	return folder->descriptor;
}

double folder_waits_since(struct session_folder *folder)
{
	(void)pthread_mutex_lock(&folder->lock);
	const double since = folder->is_busy	   ? folder->moved_at :
			     folder->given != NULL ? folder_seconds() :
						     0.0;
	(void)pthread_mutex_unlock(&folder->lock);
	return since;
}
