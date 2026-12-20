/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * option_table.h: the command-line parser's records: a numeric option, the commands that take it, and a refusal, named
 * or written by its own writer.
 */
#ifndef OPTION_TABLE_H
#define OPTION_TABLE_H

#include <stdbool.h>
#include <stdint.h>

enum command_kind {
	TAKEN_BY_LOAD = 1,
	TAKEN_BY_GENERATE = 2,
	TAKEN_BY_SERVE = 4,
	TAKEN_BY_ALL = 7,
	CHANGES_BITS =
		8 /* beside the commands: another value gives other bits, so a saved session's identity holds it */
};

/* One refusal of a command line: whether it holds, the option it names and why. */
struct parse_refusal {
	bool refused;
	const char *option, *why;
};

/* One refusal whose message is its own (its values read from the parse's state): whether it holds, the writer of
 * its message (NULL when the condition printed it) and what the writer reads. */
struct parse_refusal_written {
	bool refused;
	void (*write)(const void *state);
	const void *state;
};

/* A numeric option: its name with the "=", where its values go, their range, how many it takes and the commands that
 * take it (TAKEN_BY_*, and CHANGES_BITS). */
struct number_option {
	const char *name;
	uint32_t *numbers;
	uint32_t least, most, most_numbers, commands;
};

#endif
