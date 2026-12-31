/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * cli.h: the program's command: program_main, run_program and their status, parse_arguments, and the parsed state that
 * source outside the cli reads (the copies, the pack and its reader, Engram's record, steps and disk, the seed).
 */
#ifndef CLI_H
#define CLI_H

#include <stdbool.h>
#include <stdint.h>

#include "engine/storage/storage_seam.h"
#include "models/model_program.h"
#include "cli_axes.h"

/* What the cli shares with main.c (program_main) and with the tests that drive its parse, its start-up and its
 * plan's fit without a model or a card: the options as parsed (each one's meaning and default stay at its definition
 * in its cli unit) and the steps that read them. An includer includes it after its other headers: some of their inline
 * functions name a parameter as one of these globals, which would shadow it (-Wshadow). */
#define CARD_WAIT_LIMIT_NANOSECONDS \
	10000000000ull /* ten seconds: for what is in flight, and for a step */

enum program_status {
	PROGRAM_SUCCEEDED = 0,
	PROGRAM_FAILED = 1,
	PROGRAM_WRONG_USAGE = 2,
	PROGRAM_CARD_HUNG =
		3 /* serve: a driver call did not return (--driver_call_limit_seconds) */
};

/* The options and the state as parsed and resolved, in cli_options.c's order. */
extern const char *const *copy_paths;
extern uint32_t copy_count;
extern struct engram_steps *engram_steps;
extern struct engram_disk *engram_disk;
extern uint32_t seed, linear_profile, linear_order;
extern struct storage_reader *reader;
extern struct pack_record *pack;
extern struct engram_record *engram;
bool parse_arguments(int argument_count, char **arguments);
/* The user's own words of the command line parse_arguments takes next (axis_arguments_record's explicit ones), which
 * tell a knob the user gave from one an axis inserted; none given (the default): every word is taken for the axes'. */
void parse_given_words(int count, char *const *values);
/* A concurrency=balanced serve that may take BATCH (thin->batch_auto): program_main forks its BATCH fit oracle, before
 * any thread, card or file of the run (cli_run.c); nothing otherwise. */
void batch_oracle_start(int argument_count, char **arguments,
			const struct axis_arguments_record *thin);
/* The whole program behind its start check (source/main.c): main's arguments and its status. */
int program_main(int argument_count, char **arguments);
int run_program(int argument_count, char **arguments,
		const struct axis_arguments_record *axis_arguments);

#endif
