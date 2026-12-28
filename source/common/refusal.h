/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * refusal.h: why the last check that refused something did, kept as text in every build. A release build compiles
 * LOG_ERROR out, and a status alone does not name the check: a start that ends prints this behind its step's status
 * (cli_run.c step_failed). Host C11 only.
 *
 * One text a thread, REFUSAL_CAPACITY bytes at most, the rest cut. The last refusal stands: one whose caller went on
 * by another way stays until the next one or refusal_clear, which each step of a start calls.
 */
#ifndef REFUSAL_H
#define REFUSAL_H

#include "common/hooks.h"

#define REFUSAL_FORMAT \
	1 /* the format's place among the arguments, and the first value's */
#define REFUSAL_VALUES 2
#define REFUSAL_CAPACITY \
	512 /* bytes of the text, its terminating zero included */

/* The reason, in place of what was kept */
void refusal_note(const char *format, ...)
	__attribute__((format(printf, REFUSAL_FORMAT, REFUSAL_VALUES)));
/* Where it was, in front of what is kept, ": " between them where something is */
void refusal_place(const char *format, ...)
	__attribute__((format(printf, REFUSAL_FORMAT, REFUSAL_VALUES)));
/* What is kept, "" for nothing; the thread's next call of this file changes it */
const char *refusal_text(void);
void refusal_clear(void);

/* An error line of the diagnostic builds that is a refusal's reason in every build */
#define REFUSED(...) (LOG_ERROR(__VA_ARGS__), refusal_note(__VA_ARGS__))

#endif
