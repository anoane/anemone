/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* SOURCE ONLY: the session folder's thread, for the session store (server_sessions.c). Every call into the folder after
 * the server's start is its: a disk that does not answer keeps this one thread, and the server goes on. Pieces of work
 * run in the order they were given. The store tells by folder_waits_since when the folder no longer answers. */
#ifndef SERVER_FOLDER_H
#define SERVER_FOLDER_H

#include <stdbool.h>
#include <stdint.h>

#include "server_sessions.h"

enum folder_step {
	FOLDER_SAVE_OPENED, /* path made, its head and tokens written, its offset behind them */
	FOLDER_LOAD_OPENED, /* path opened and held to the head and the tokens, its offset behind them */
	FOLDER_SAVE_ENDED, /* a save's head made whole, the file closed and renamed to whole, or removed */
	FOLDER_LEFT, /* the file closed, a save's removed; no answer */
	FOLDER_REMOVED, /* path removed; no answer */
	FOLDER_PROBED /* a small file at path written to the disk and removed */
};

/* One session's file through a session command, or one of the store's own pieces of work */
struct folder_work {
	struct folder_work *next; /* the folder's */
	enum folder_step step;
	bool is_save;
	bool is_given; /* the folder has it, until folder_taken gives it back */
	bool is_done; /* the step went well */
	bool was_refused; /* it did not, by the system: the file may be good (system_refused) */
	int descriptor; /* -1: none open */
	char name[NAME_CAPACITY];
	char path[PATH_CAPACITY], whole[PATH_CAPACITY];
	struct snapshot_head head; /* a load's as its file must hold it, its digest apart */
	uint32_t *token_ids; /* its own, head.token_count of them */
	uint64_t file_bytes; /* a load's, to compare; a save's once ended */
};

struct session_folder;
/* NULL: no memory, no descriptor or no thread. */
struct session_folder *folder_opened(void);
/* After the work given is done; past limit_seconds without progress the thread is left alone with what it uses. */
void folder_closed(struct session_folder *folder, double limit_seconds);
/* The folder's from now on, freed by it after a step without an answer. */
void folder_given(struct session_folder *folder, struct folder_work *work);
/* A piece of work done, in order; NULL: none now. */
struct folder_work *folder_taken(struct session_folder *folder);
void folder_work_freed(struct folder_work *work);
/* Readable while folder_taken has one */
int folder_descriptor(const struct session_folder *folder);
/* When the work the thread is at last went on (folder_seconds); 0: it has nothing to do. */
double folder_waits_since(struct session_folder *folder);
double folder_seconds(void); /* CLOCK_MONOTONIC */

#endif
