/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * cli_serve.c: the serve loop's stop, request failures and scheduling usage.
 */
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <inttypes.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

#include "models/model_prompt.h"
#include "common/hooks.h"
#include "engine/storage/load/loader.h"
#include "engine/formats/digest/pack_digest.h"
#include "engine/backend/call_watch.h"
#include "engine/runtime/placement/placement.h"
#include "engine/storage/replicas/replicas.h"
#include "engine/engram/engram_disk.h"
#include "engine/engram/engram_fit.h"
#include "engine/storage/io/local_device.h"
#include "engine/storage/profile/storage_profile.h"
#include "engine/storage/autotune/storage_autotune.h"
#include "engine/server/server.h"
#include "engine/runtime/placement/session_fit.h"
#include "cli_stats_client.h"
#include "cli_policy.h"
#include "engine/storage/io/storage_exl3.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "cli_model_folder.h"
#include "models/model_registry.h"
#include "engine/runtime/scheduler/serving_cursor.h"
#include "cli_axes.h"
#include "engine/runtime/step/step.h"
#include "engine/runtime/step/step_images.h"
#include "engine/input/tokenizer/tokenizer.h"
#include "engine/runtime/speculation/draft_lookup.h"
#include "engine/formats/pack/tokenizer_tables_pack.h"
#include "common/json.h"
#include "engine/engram/engram_step.h"
#include "engine/engram/engram_hot.h"
#include "cli.h"
#include "cli_golden_capture.h"

#include "cli_state.h"

#define PIPE_ENDS 2 /* of a pipe: read, write */
#define STOP_SIGNALS 3 /* of serve: SIGINT, SIGTERM, SIGHUP */
#define DUMP_SIGNAL \
	SIGUSR1 /* serve with DIAG_MOE_STATS: the sums and rows so far written, the serve going on */
#define DUMP_PATH_BYTES 4096u
#define DUMP_IDLE_WAIT_NANOSECONDS \
	600000000000ull /* ten minutes: the engine's idle point for a dump, at most */
static int stop_pipe[PIPE_ENDS] = {
	-1, -1
}; /* serve's: a signal writes, the server polls, serve closes */
static int dump_pipe[PIPE_ENDS] = {
	-1, -1
}; /* DUMP_SIGNAL writes, the dump thread reads */
static const char *dump_path; /* DIAG_MOE_STATS's, while the dump thread runs */

/* serve's signals: one byte into the pipe the server polls (DUMP_SIGNAL's into the dump thread's). */
static void stop_requested(int signal_number)
{
	const int saved_errno = errno;
	const unsigned char byte = (unsigned char)signal_number;
	/* a stop: what follows gives memory back and saves sessions, in its own time; a call that hangs already would
	 * hold it for ever */
	if (signal_number == SIGINT || signal_number == SIGTERM)
		backend_cuda_value.calls_watch_last();
	const ssize_t written = write(
		signal_number == DUMP_SIGNAL ? dump_pipe[1] : stop_pipe[1],
		&byte, sizeof(byte)); /* a full pipe already says it */
	(void)written;
	errno = saved_errno;
}

MUST_CHECK static result_status dump_at_idle(void *path)
{
	return moe_stats_written(path);
}

/* The dump thread (serve with DIAG_MOE_STATS): each DUMP_SIGNAL, at the engine's next idle point, the sums and rows so
 * far to path.dump<n> and path.dump<n>.layer<l> (n from 1), zeroed, then the empty marker path.dump<n>.done once they
 * are whole; a line on stderr either way. Ends at the pipe's end. */
static void *dumps_written(void *argument)
{
	(void)argument;
	unsigned char byte = 0;
	for (uint32_t sequence = 1; sequence < UINT32_MAX; sequence++) {
		ssize_t count = 0;
		do
			count = read(dump_pipe[0], &byte, sizeof(byte));
		while (count < 0 && errno == EINTR);
		if (count != 1)
			break;
		char name[DUMP_PATH_BYTES], marker[DUMP_PATH_BYTES];
		const int length = snprintf(name, sizeof(name),
					    "%s.dump%" PRIu32, dump_path,
					    sequence),
			  marker_length = snprintf(marker, sizeof(marker),
						   "%s.done", name);
		result_status status =
			length > 0 && (size_t)length < sizeof(name) &&
					marker_length > 0 &&
					(size_t)marker_length < sizeof(marker) ?
				engine_idle_call(engine, dump_at_idle, name,
						 DUMP_IDLE_WAIT_NANOSECONDS) :
				STATUS_INVALID_ARGUMENT;
		FILE *const done = status == STATUS_OK ? fopen(marker, "wb") :
							 NULL;
		status = status == STATUS_OK &&
					 (done == NULL || fclose(done) != 0) ?
				 STATUS_INPUT_OUTPUT_ERROR :
				 status;
		(void)fprintf(stderr, "moe dump %" PRIu32 ": %s\n", sequence,
			      status == STATUS_OK ? marker :
						    status_text(status));
	}
	return NULL;
}

/* dumps_started's undone: DUMP_SIGNAL's handler given back (before; NULL: not taken), the pipe's write end closed (a
 * late DUMP_SIGNAL writes nowhere), the thread joined at the pipe's end, the read end closed; false if the handler
 * could not be given back */
static bool dumps_ended(pthread_t *thread, const struct sigaction *before)
{
	const bool is_restored = before == NULL ||
				 sigaction(DUMP_SIGNAL, before, NULL) == 0;
	const int write_end = dump_pipe[1];
	dump_pipe[1] = -1;
	(void)close(write_end);
	(void)pthread_join(*thread, NULL);
	(void)close(dump_pipe[0]);
	dump_pipe[0] = -1;
	return is_restored;
}

/* DIAG_MOE_STATS: the dump pipe, its thread and DUMP_SIGNAL's handler (action); false, nothing left, if one could not
 * be had. Without it: true, none. */
static bool dumps_started(const struct sigaction *action,
			  struct sigaction *before, pthread_t *thread)
{
	dump_path = getenv("DIAG_MOE_STATS");
	if (dump_path == NULL)
		return true;
	if (pipe2(dump_pipe, O_CLOEXEC) != 0)
		return false;
	bool is_started = fcntl(dump_pipe[1], F_SETFL, O_NONBLOCK) == 0 &&
			  pthread_create(thread, NULL, dumps_written, NULL) ==
				  0;
	if (is_started && sigaction(DUMP_SIGNAL, action, before) != 0) {
		(void)dumps_ended(thread, NULL);
		return false;
	}
	for (uint32_t end = 0; !is_started && end < PIPE_ENDS; end++) {
		(void)close(dump_pipe[end]);
		dump_pipe[end] = -1;
	}
	return is_started;
}

/* serve: the stop pipe and its signals, the line that says the server is up, the requests until a signal; then the
 * signals' handlers as they were, and the pipe closed (left open if a handler could not be given back: it writes). */
MUST_CHECK bool requests_failed(const struct text_tokenizer *tokenizer)
{
	static const int stop_signals[STOP_SIGNALS] = { SIGINT, SIGTERM,
							SIGHUP };
	struct sigaction action = { .sa_handler = stop_requested },
			 before[STOP_SIGNALS];
	uint32_t taken = 0;
	bool is_ready = sigemptyset(&action.sa_mask) == 0 &&
			pipe2(stop_pipe, O_CLOEXEC | O_NONBLOCK) == 0;
	for (; is_ready && taken < STOP_SIGNALS; taken += is_ready ? 1u : 0u) {
		is_ready = sigaction(stop_signals[taken], &action,
				     &before[taken]) == 0;
	}
	struct sigaction dump_before;
	pthread_t dump_thread;
	is_ready = is_ready &&
		   dumps_started(&action, &dump_before, &dump_thread);
	/* the dump thread runs (dump_thread holds it) only where dumps_started took DIAG_MOE_STATS's path */
	const bool has_dumps = is_ready && dump_path != NULL;
	if (is_ready) {
		(void)printf("serving %s on %s port %" PRIu32 "\n",
			     pack_header_of(pack)->model_name, bind_address,
			     port);
	}
	result_status info_status = is_ready ? storage_metrics_prepare() :
					       STATUS_INPUT_OUTPUT_ERROR;
	if (info_status == STATUS_OK)
		info_status = server_storage_info(server, storage_replica_info,
						  storage_replica_info_bytes);
	/* from here on it ends the process; before, it only spoke: a start has calls that rightly take minutes */
	if (info_status == STATUS_OK && driver_call_limit_seconds != 0)
		info_status = backend_cuda_value.calls_watch(
			driver_call_limit_seconds, PROGRAM_CARD_HUNG);
	const result_status status =
		info_status == STATUS_OK ?
			server_run(server, engine, tokenizer, stop_pipe[0]) :
			info_status;
	/* the call that made the engine fail still counts: a step pipeline's thread is in it, this one goes on */
	backend_cuda_value.calls_watch_last();
	/* a card that hangs may hold what follows for ever (where a call of the driver does not return), and what
	 * restarts a server waits for its process: SIGALRM, which ends it, is a failure too */
	if (status == STATUS_DEVICE_ERROR || status == STATUS_TIMED_OUT) {
		call_watch_alarm(DRIVER_CALL_SECONDS);
		(void)fprintf(
			stderr,
			"serve: the engine failed: the cards are given back; past %u s the process ends without it\n",
			DRIVER_CALL_SECONDS);
	}
	bool is_restored = !has_dumps || !is_ready ||
			   dumps_ended(&dump_thread, &dump_before);
	for (uint32_t index = 0; index < taken; index++) {
		is_restored = sigaction(stop_signals[index], &before[index],
					NULL) == 0 &&
			      is_restored;
	}
	for (uint32_t end = 0; is_restored && end < PIPE_ENDS; end++) {
		if (stop_pipe[end] >= 0) {
			(void)close(stop_pipe[end]);
		}
	}
	if (!is_restored) {
		LOG_ERROR(
			"SIGINT or SIGTERM could not be given its handler back: the stop pipe stays open");
	}
	return step_failed("serve", status == STATUS_OK && !is_restored ?
					    STATUS_INPUT_OUTPUT_ERROR :
					    status);
}

/* Literals of their own keep the complete scheduling examples below C11's 4,095-byte translation limit. */
void scheduling_usage(FILE *output)
{
	(void)fprintf(
		output,
		"Scheduling: anemone serve --help-scheduling\n"
		"A ready decoder runs its ordinary decode program between exact whole-granule prompt chunks.\n"
		"--prefill_decode_rows=0|%u..%u caps chunks only while another stream decodes; 0 keeps old"
		" behavior.\n"
		"--prefill_decode_rounds=1..64 sets ordinary decode rounds at each interval (old value 1).\n"
		"--prefill_decode_share=0..100 adds rounds until decoding takes this percent of the time beside a\n"
		"  prompt; 0 keeps the count alone.\n"
		"--prefill_decode_waiters=1 uses original chunks and one round while multiple prompts wait;\n"
		"  the configured cap and burst apply to the final pending prompt. 0 keeps a fixed policy.\n"
		"--prefill_decode_every=0 uses one chunk per interval with the cap; N>0 permits N chunks.\n"
		"--prefill_chunk_rows=0|%u..%u caps chunks even without a decoder (default 0).\n"
		"Use whole %u-row granules up to --wide_rows, --chunks_in_flight=1 and the exact plan.\n"
		"The original final tail stays. --prefill_order=0 uses turns; 1 oldest; 2 shortest with bounded oldest"
		" wait.\n"
		"Orders 3 and 4 share short tails on the qualified BATCH serve recipe for TP4 maps.\n"
		"--prefill_prompt_chunks=1 keeps prompt chunks out of other sessions' decode steps.\n"
		"  Default 1 on TP THIN, also in the PP5, PP5_A4NX and PP5_FITQ2 serve bases except exact.\n"
		"  Else 0. TP THIN mixing can change answers. One slot keeps the same folder as several.\n"
		"  On BATCH the measured cost of keeping prompts separate on code C8 was 1.12%% per stream,\n"
		"  3.00%% in all.\n"
		"BATCH with 1024 or 2048 wide rows, full steps, exact one-flight plan, --prefill_first=1,\n"
		"TC MoE, trunk MMA, BF16 column-owner sums and thin bits takes a 1024-row decode cap,\n"
		"1 round, waiters 0 and share 20 (30 on tp4_fitq2, 22 there with --focus=prefill or ttft).\n"
		"The BATCH serve axes select order 3.\n"
		"Without an order word the same cap, rounds and waiters give order 2, otherwise 0.\n"
		"TP4 map THIN with several sessions, full steps and exact one-flight plan takes --wide_rows\n"
		"and share 20 with whole granules and no stable prefix, exact reuse or fork.\n"
		"Explicit options win. With --prefill_decode_rows=0 the raw share and order are 0,\n"
		"but an order supplied by an axis or the command still applies.\n",
		STEP_FULL_GRANULE_ROWS, STEP_WIDE_MOST_ROWS,
		STEP_FULL_GRANULE_ROWS, STEP_WIDE_MOST_ROWS,
		STEP_FULL_GRANULE_ROWS);
	(void)fputs(
		"Examples: $BATCH stands for your normal BATCH recipe options; TABLES and MAP are model paths.\n"
		"Place these scheduling options before the model paths; do not repeat options already in $BATCH.\n"
		"  anemone serve $BATCH TABLES MAP                         # serve axes 1024/1, waiters0, order3\n"
		"  anemone serve $BATCH --prefill_decode_rows=1024 --prefill_decode_rounds=1"
		" --prefill_decode_waiters=0 --prefill_order=2 TABLES MAP    # full chunks, "
		"one decode round (see table)\n"
		"  anemone serve $BATCH --prefill_decode_rows=1024 --prefill_decode_rounds=4"
		" --prefill_decode_waiters=0 --prefill_order=2 TABLES MAP    # faster reply completion\n"
		"  anemone serve $BATCH --prefill_decode_rows=256 --prefill_decode_rounds=8"
		" --prefill_decode_waiters=0 --prefill_order=2 TABLES MAP    # shortest measured pauses\n"
		"  anemone serve $BATCH --prefill_chunk_rows=0 --prefill_decode_rows=0 --prefill_decode_rounds=1"
		" --prefill_decode_waiters=0 --prefill_decode_every=0 --prefill_order=0 TABLES MAP # old defaults\n"
		"\nMeasured 4-CMP BATCH order2, prefix reuse off: 30K prompt + four short streams, T=0, max64 tokens\n"
		"(one short ends at EOS50). Seconds; short TTFT/completion are medians, pause is largest SSE content"
		" gap.\n"
		"Completion is time after the first token. Fraser replies are 2,048 tokens; aggregate includes"
		" first-token wait.\n"
		"Policy       ShortTTFT Complete Pause LongTTFT Fraser C4/C8 median TTFT  C4/C8 aggregate tok/s\n"
		"old/order2      3.75    11.53  5.45   14.29       3.94/7.13                 321/384\n"
		"512/1           4.10     5.70  0.29   16.16       4.40/8.38                 312/358\n"
		"1024/4          4.36     2.82  0.46   15.99       4.61/9.25                 316/356\n"
		"256/8           5.08     1.27  0.21   17.34       7.93/18.77                266/274\n"
		"waiter512/4     3.92     3.84  0.47   15.32       4.08/7.61                 316/368\n"
		"Waiter row: one pilot Fraser batch; mixed table uses the together arrival.\n"
		"1024/1          3.92     7.77  0.48   15.38       4.10/7.64                 322/373\n"
		"1024/1 row: one final pilot batch per Fraser concurrency.\n"
		"Old and 512/1 have three Fraser batches; 1024/4 and 256/8 are one-batch pilots. Mixed texts equal"
		" solo.\n"
		"Shorter caps and larger bursts reduce pauses/completion time but add first-token work and can lower\n"
		"aggregate throughput. These are workload measurements, not latency bounds.\n"
		"Measured on 5 Nov 2026 (R&D log).\n",
		output);
}
