/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* A disk that is slow or does not answer, for one test program (included by its one source file): the program's own
 * pread, pwrite and close stand in for the C library's, and hold or delay the calls on the files it names. A held call
 * waits until its disk answers, as the kernel's does. The close of a descriptor that could write is held or refused
 * alone, as by a network folder that takes a whole file only then. */
#ifndef HELD_FILES_H
#define HELD_FILES_H

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define HELD_FILES 3u
#define HELD_ANY_PLACE (-1)
#define HELD_SLOW_NANOSECONDS 120000000l /* a call on a slow disk */

enum disk_state {
	DISK_ANSWERS,
	DISK_HANGS,
	DISK_IS_SLOW,
	DISK_HANGS_AT_CLOSE,
	DISK_IS_FULL_AT_CLOSE
};

struct held_file {
	ino_t inode; /* the engine reads and writes through descriptors of its own; 0: every regular file */
	enum disk_state disk;
	off_t place; /* a disk that hangs does so for calls at it alone (HELD_ANY_PLACE: at any) */
	uint32_t through; /* and lets so many of them through first */
	uint32_t calls; /* that waited for the disk */
};

static struct held_file held_files[HELD_FILES];
static pthread_mutex_t held_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t held_changed = PTHREAD_COND_INITIALIZER;

static inline bool held_is(const struct held_file *file, ino_t inode)
{
	return file->inode == 0 || file->inode == inode;
}

static inline void held_call(int descriptor, off_t place)
{
	struct stat status;
	struct held_file *file = NULL;
	if (fstat(descriptor, &status) != 0 || !S_ISREG(status.st_mode))
		return;
	(void)pthread_mutex_lock(&held_lock);
	for (uint32_t index = 0; index < HELD_FILES; index++) {
		struct held_file *const one = &held_files[index];
		if ((one->disk == DISK_HANGS || one->disk == DISK_IS_SLOW) &&
		    held_is(one, status.st_ino) &&
		    (one->place == HELD_ANY_PLACE || one->place == place))
			file = one;
	}
	const bool is_slow = file != NULL && file->disk == DISK_IS_SLOW;
	if (file != NULL && !is_slow && file->through != 0) {
		file->through--;
		file = NULL;
	}
	if (file != NULL)
		file->calls++;
	while (file != NULL && file->disk == DISK_HANGS)
		(void)pthread_cond_wait(&held_changed, &held_lock);
	(void)pthread_mutex_unlock(&held_lock);
	if (is_slow)
		(void)nanosleep(
			&(struct timespec){ .tv_nsec = HELD_SLOW_NANOSECONDS },
			NULL);
}

/* Whether a descriptor's close finds room for what it wrote, once its disk answers */
static inline bool held_close(int descriptor)
{
	struct stat status;
	bool has_room = true;
	const int flags = fcntl(descriptor, F_GETFL);
	if (flags < 0 || (flags & O_ACCMODE) == O_RDONLY ||
	    fstat(descriptor, &status) != 0 || !S_ISREG(status.st_mode))
		return true;
	(void)pthread_mutex_lock(&held_lock);
	for (uint32_t index = 0; index < HELD_FILES; index++) {
		struct held_file *const one = &held_files[index];
		if (one->disk < DISK_HANGS_AT_CLOSE ||
		    !held_is(one, status.st_ino))
			continue;
		one->calls++;
		has_room = one->disk != DISK_IS_FULL_AT_CLOSE;
		while (one->disk == DISK_HANGS_AT_CLOSE)
			(void)pthread_cond_wait(&held_changed, &held_lock);
	}
	(void)pthread_mutex_unlock(&held_lock);
	return has_room;
}

static inline void held_set_from(uint32_t file, enum disk_state disk,
				 off_t place, uint32_t through)
{
	(void)pthread_mutex_lock(&held_lock);
	held_files[file].disk = disk;
	held_files[file].place = place;
	held_files[file].through = through;
	held_files[file].calls = 0;
	(void)pthread_cond_broadcast(&held_changed);
	(void)pthread_mutex_unlock(&held_lock);
}

static inline void held_set(uint32_t file, enum disk_state disk)
{
	held_set_from(file, disk, HELD_ANY_PLACE, 0);
}

static inline uint32_t held_calls(uint32_t file)
{
	(void)pthread_mutex_lock(&held_lock);
	const uint32_t calls = held_files[file].calls;
	(void)pthread_mutex_unlock(&held_lock);
	return calls;
}

ssize_t pread(int descriptor, void *bytes, size_t byte_count, off_t place)
{
	held_call(descriptor, place);
	return syscall(SYS_pread64, descriptor, bytes, byte_count, place);
}

ssize_t pwrite(int descriptor, const void *bytes, size_t byte_count,
	       off_t place)
{
	held_call(descriptor, place);
	return syscall(SYS_pwrite64, descriptor, bytes, byte_count, place);
}

int close(int descriptor)
{
	const bool has_room = held_close(descriptor);
	/* the next close there is, not the system's own: the thread checker follows descriptors through its close */
	int (*next)(int) = NULL;
	*(void **)&next = dlsym(RTLD_NEXT, "close");
	const int answer = next != NULL ? next(descriptor) :
					  (int)syscall(SYS_close, descriptor);
	if (has_room || answer != 0)
		return answer;
	errno = ENOSPC;
	return -1;
}

#endif
