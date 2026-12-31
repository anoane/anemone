/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * server_test: server.c against server.h. A table of request heads, whole, cut short and malformed, each with
 * the refusal, route, body length and credential it must give; Expect: 100-continue from HTTP/1.1 and from HTTP/1.0
 * (ignored); the key compared; the refusals of open (an address that is not numeric, a port of 0, key files of every
 * kind the contract refuses). Then a server on the loopback over serving_fixture.h's engine, through real sockets:
 * the routes, an answer whole and streamed, reasoning apart, a stop string, the limit, Expect: 100-continue (no 100
 * to HTTP/1.0), refusals over the wire, the queue full (503 to a head alone, whose body never comes, and to the body
 * of a head taken while the queue had room), a client that leaves mid-stream (its generation stops, the next request
 * is served), the prefix a request keeps 3,968 tokens behind what its slot ran and none 3,969 behind, nor 3,969
 * behind the slot's reach after a shorter request (serving_cursor.h), a server with a key, and a 5,000-token thinking
 * turn whose prompt checkpoint serves a retry and a next user turn that omits its reasoning. All on the tests'
 * synthetic format (test_prompt_format.h): its prompts, its calls streamed (test_synthetic_calls); a model's own
 * cases (its dialect, literal markers, developer role, tool refusal, calls and their block's counters) are its
 * prompt tests'.
 */
#include <arpa/inet.h>
#include <ftw.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "common/hooks.h"
#include "support/test_geometry.h"
#include "engine/input/image/request_images.h"
#include "engine/server/server.h"
#include "engine/cli/cli_stats_client.h"
#include "engine/input/tokenizer/tokenizer.h"
#include "engine/runtime/scheduler/scheduler_internal.h"
#include "common/json.h"
#include "support/serving_fixture.h"
#include "support/test_pretokenizer.h"
#include "support/test_prompt_format.h"
#include "engine/server/server_internal.h"
#include "support/host_memory_backend.h"
#include "support/engine_model_numbers.h"
#include "support/held_files.h"

#define END TEST_SERVING_END_TOKEN
#define THINK_END TEST_SERVING_REASONING_END_TOKEN
#define CONTEXT 4096u
#define RESPONSE_CAPACITY 262144u
#define RESPONSES_BODY_CAPACITY 2048u
#define REQUEST_CAPACITY 4096u
#define HEAD_CAPACITY (SERVER_MOST_HEAD_BYTES + 1u)
#define CHUNK_TEST_CAP 10u /* test_chunked's most body bytes */
#define CHUNK_TEST_WAYS 2u /* whole, then a byte at a time */
#define CHUNK_FIRST_BYTES \
	16u /* test_exchanges' chunked body: its first chunk */
#define FIRST_PORT 20000u
#define PORT_SPREAD 20000u
#define PORT_ATTEMPTS 64u
#define RECEIVE_SECONDS 10
#define HEAD_MARGIN_SECONDS 10.0 /* a loaded machine's */
#define DESCRIPTORS_HELD 256u /* the process' limit in test_no_descriptor */
#define NO_DESCRIPTOR_TURNS 20u
#define CONNECTION_ENDS 2u /* descriptors of a connection to this process */
#define NO_DESCRIPTOR_MILLISECONDS 500
#define NO_DESCRIPTOR_SHARE \
	0.25 /* of that time, at most what the server's thread runs */
#define KEY "abcdefghijklmnop0123456789-._~+/="
#define KEY_FILE_PATTERN "/tmp/anemone_server_test_XXXXXX"
#define OWNER_ONLY 0600
#define OTHERS_READ 0644
#define QUEUED_CLIENTS (SERVER_MOST_WAITING + TEST_SERVING_SLOT_ROOM)
#define WIDE_QUEUE_DEPTH \
	4u /* beside TEST_SERVING_SLOT_ROOM slots: the queue past the slots */
#define QUEUE_RESPONSE_CAPACITY 1048576u
/* A wide server's statistics: the sessions and their windows grow with the slots (64 slots pass 256 KiB) */
#define STATS_RESPONSE_CAPACITY 8388608u
#define LIVE_TABLE_HEADINGS 3u
#define LIVE_SCHEMA_VERSION 2u
#define METRICS_SAMPLE_WAIT_NS 2200000000ull
#define TEST_NANOSECONDS_PER_SECOND 1000000000ull
#define MILLISECONDS_PER_SECOND 1000.0
#define METRICS_MIN_SAMPLES 2u
#define METRICS_BUSY_PERCENT_MAX 100.0
#define QUEUE_TABLE_WIDE_COLUMNS 160u
#define SLOW_STEP_NANOSECONDS 20000000ull
#define LEAVING_STEP_NANOSECONDS 2000000ull
#define RENDER_TURNS 5000u /* of LEAVING_STEP_NANOSECONDS */
#define HALF_HEAD_BYTES 10u
#define FLOOD_CLIENTS 512u
#define FLOOD_CONNECT_MICROSECONDS 100000
#define FLOOD_END_SECONDS \
	HEAD_MARGIN_SECONDS /* the commands' cancels and the tables; far less than a linger a client */
#define SETTLE_NANOSECONDS 100000000ull
#define LONG_SCRIPT 2000u
#define FAILURE_POSITION 600u /* of a stream of LONG_SCRIPT tokens */
#define FIELDS_BEYOND (SERVER_MOST_HEAD_FIELDS + 1u)
#define BODY_LENGTH_SAID 5u
#define TOO_MANY_DIGITS "12345678901234567890"
#define STOP_PIPE_ENDS 2
#define EXACT_UNRESERVED_SLOTS 2u
#define SERVER_INVALID_PREFIX_QUALIFICATION 2u
#define SESSION_CHARACTERS \
	1500u /* a session above server_sessions.c's least to save */
#define SESSION_ROUNDS 2u /* a run, and a run after a restart */
#define NAMESPACE_BODY_CAPACITY 2048u
#define SESSION_BUDGET (1ull << 30u)
#define DECIMAL_BASE 10
#define SESSION_DIRECTORY_PATTERN "/tmp/anemone_server_sessions_XXXXXX"
#define WALK_DESCRIPTORS 8 /* nftw's most open directories */
#define DISK_LIMIT_MS 600u
#define DISK_SLOTS 2u
#define DISK_STEP_NANOSECONDS 2000000ull
#define DISK_STREAM_TOKENS 3000u /* longer than a case takes */
#define DISK_LOOK_NANOSECONDS \
	5000000ull /* between two looks at the stream beside a request */
#define DISK_LOOKS_MOST 2000u
#define DISK_QUIET_LOOKS \
	60u /* 300 ms and more without a piece: the steps were held for DISK_LIMIT_MS */
#define DISK_PROBED_NANOSECONDS 1500000000ull /* past the first probe of a folder that did not answer */
#define DISK_COPY_PERIOD 32u
#define DISK_SECONDS_MOST 10.0
#define DISK_LOAD_OPENING 2u /* a load's calls before the engine's: its head and its tokens */
#define END_LIMIT_MS 5000u
#define END_STEP_NANOSECONDS 500000ull
#define END_SESSIONS TEST_SERVING_MOST_SLOTS /* unsaved at the end */
#define END_PAYLOAD_CALLS 2u /* of one session's: its bytes and their digest */
#define END_KEPT_MOVES \
	2u /* that hang at once; the engine refuses the third (step.h's STEP_MOVES_HUNG_MOST) */
#define END_STOPPED_SECONDS \
	8.0 /* three limits and two probes take 4.8 at most, a fourth try 4 more */
#define END_LATE_SESSIONS 2u /* whose files come after the limit */
#define END_LATE_MOST \
	4u /* then the disk is quick, so that a test that fails ends */
#define END_IDLE_SECONDS 1u /* --session_idle_save_seconds */
#define END_IDLE_LOOKS 2000u /* DISK_LOOK_NANOSECONDS each, for the last save */
#define END_AGAIN_NANOSECONDS \
	2500000000ull /* the limit, the first probe and the idle second pass in 1.6 s: another save would be there */
#define STREAM_WAITS 100u /* for a stream's next tokens */
#define STREAM_PIECES 4u /* more than the one before its prompt is read */
#define END_RELEASED_NANOSECONDS 500000000ull /* the server's end under way */
#define END_SHARED_LETTERS \
	1300u /* of two sessions, with a letter of their own behind them */
#define END_LONG_LETTERS 400u
#define END_SHORT_LETTERS \
	40u /* more than DISK_COPY_PERIOD and the template's end */
#define END_OTHER_LETTERS 1700u
#define END_CONTENT_BYTES 2048u
#define KEPT_LAG 3968u /* 4,096 ring slots less the 128-row window */
#define LAG_CASES 2u /* at the lag, and one beyond */
#define AGAIN_CONE 64u /* the cone of the prompts read again */
#define AGAIN_MARGIN 127u /* and its margin: the map's splits' */
#define KEPT_GRANULE 2u /* serving_cursor.h's: a pool entry of ratio 2 */
#define LAG_SHORT_CONTENT 10u /* the letters of the shorter request */
#define LAG_REQUEST_CAPACITY 8192u /* a request's body of a context's letters */
#define LAG_HEAD_BYTES 128u /* and its head */
#define LAG_PROMPT_CAPACITY (CONTEXT * TOKENIZER_MAXIMUM_TOKEN_BYTES)
#define CHECKPOINT_CONTEXT 16384u
#define CHECKPOINT_GENERATED 5000u
#define CHECKPOINT_COPY_PERIOD 127u
#define CHECKPOINT_REASONING_EFFORT 75u /* chat_completions.c's "high" */
#define CHECKPOINT_MESSAGES_CAPACITY \
	(SESSION_CHARACTERS + 512u) /* content and three message records */
#define LOST_SHARED_LETTERS 4200u /* more than KEPT_LAG */
#define LOST_LONG_LETTERS 4100u /* so many tokens behind them, and more */
#define LOST_SHORT_LETTERS 100u
#define LOST_BODY_CAPACITY (2u * LAG_REQUEST_CAPACITY)
#define LIVE_FINISHED_CAPACITY 8u
#define LIVE_RING_REQUESTS (LIVE_FINISHED_CAPACITY + 2u)
#define LIVE_PIPE_BYTES 4096u
#define LIVE_INTERVAL_MS 100u
#define LIVE_WRITER_SETTLE_NANOSECONDS 250000000ull
#define LIVE_BLOCKED_SERVED_REQUESTS 2u
#define LIVE_COMPARISON_MODES 2u
#define LIVE_COMPARISON_SCRIPTS 6u
#define LIVE_NORMALIZED_CAPACITY (RESPONSE_CAPACITY * 2u)
#define LIVE_CLIENT_AUTH_REFUSALS 2u
#define REPLY_TRANSPORTS 2u /* whole and SSE */
#define REASONING_BUDGET_TOKENS 2u
#define REASONING_SCRIPT_TOKENS 3u /* a, b and the closing reasoning token */
#define NAMED_USERS 3u
#define NAMED_GENERATED_LIMIT 128u
#define RELOAD_ATTEMPTS 1000u
#define FAIR_ROUNDS 3u
#define FAIR_BODY_CAPACITY 256u
#define FAIR_USER_COUNT 2u
#define FAIR_QUEUED_TOKEN_LIMIT (LONG_SCRIPT - SERVER_DEFAULT_QUEUE_DEPTH)
#define TURN_SLOTS 4u /* one more than the chats in turns */
#define TURN_COUNT 3u
#define TURN_SHARED_LETTERS 8u
#define TURN_OWN_LETTERS 40u
#define POOL_SLOTS 2u
#define POOL_RESIDENT_LETTERS 16u /* a resident session's two turns */
#define POOL_HELD_LETTERS 300u /* the head the pool holds */
#define POOL_BEHIND_LETTERS 24u /* a new session behind it, which would fit */
#define POOL_WAITING 2u /* the held head and the new session behind it */
#define POOL_CONTEXT \
	512u /* a slot of the fixture's pool range: 64 KiB a token */
#define POOL_GRANULE_BYTES (2ull << 20u) /* 32 tokens of it */
#define POOL_BUDGET_GRANULES 12u /* 384 tokens: one of the sessions below */
#define POOL_AHEAD_TOKENS 32u
#define POOL_SESSION_LETTERS \
	250u /* with the steps ahead, 10 of the granules: one fits, two do not */
#define POOL_BESIDE_LETTERS 70u /* 5 of the granules */
#define POOL_SHORTER_LETTERS \
	130u /* 7 of them: they fit beside those 5, a session of the letters above does not */
#define POOL_SMALLER_GRANULES \
	9u /* a budget such a session's snapshot does not fit */
#define POOL_LONG_LETTERS \
	450u /* a prompt past the budget, inside the context */
#define POOL_SNAPSHOT_TOKENS 64u /* worth a save, and a load */
#define POOL_LATE_TOKENS \
	128u /* the same, where a session of the resident letters is not worth one */
#define LOAD_BESIDE 8u /* short sessions whose answers must precede the load */
#define POOL_LIMIT_MS 1000u /* of a folder that answers late, or not at all */
#define POOL_PAST_LIMIT_NANOSECONDS 1200000000ull
#define SHARING_CONTEXT 8192u
#define SHARING_CONE 2u
#define SHARING_SLOTS 3u
#define SHARING_RESPONSE_CAPACITY 16384u
#define SHARING_PROMPTS 6u /* sent together */
#define SHARING_ALONE      \
	(SHARING_PROMPTS + \
	 2u) /* and one of another beginning, and a later one */
#define SHARING_MOST_WHOLE \
	2u /* the first, which knows of no other, and the one that shares */
#define SHARING_CHARACTERS 1200u /* what they begin with */
#define SHARING_OWN_CHARACTERS \
	4200u /* more than a cone and its margin, whose rows no prompt shares */
#define SHARING_LEAST_TOKENS 512u
#define SHARING_ANSWER_TOKENS 24u
#define SHARING_STEP_NANOSECONDS 200000ull
#define LOG_CAPACITY 4096u /* of what a server writes during one exchange */
#define SHARING_LETTERS 23u /* of the beginning, over and over */
#define SHARING_SECOND_FROM \
	1u /* a second beginning's first letter, after the first's: no token in common at its start */
#define SHARING_BEGINNINGS 2u /* two beginnings, each run once */
#define SHARING_OWNER_PROMPTS 4u /* three of one user, one of another */
enum live_print_mode {
	LIVE_PRINT_OFF,
	LIVE_PRINT_JSON,
	LIVE_PRINT_TEXT,
	LIVE_PRINT_TABLE,
	LIVE_PRINT_MODES
};

/* The scripts' calls: the synthetic format's blocks (test_prompt_format.h) of a call with its arguments after a plan
 * byte and the reasoning end; of two calls; cut before its call ends; and of a call whose arguments are no object,
 * with text after it. */
#define SYNTHETIC_CALL(name, arguments)                                        \
	TEST_SYNTHETIC_CALL_BEGIN name TEST_SYNTHETIC_CALL_ARGUMENTS arguments \
		TEST_SYNTHETIC_CALL_END
#define TOOL_SCRIPT_TEXT                                    \
	"\n\n" TEST_SYNTHETIC_CALLS_BEGIN SYNTHETIC_CALL(   \
		"todo_write", "{\"status\":\"completed\"}") \
		TEST_SYNTHETIC_CALLS_END
#define TOOL_SCRIPT_PREFIX_TOKENS 2u /* plan byte and reasoning end */
#define TOOL_SCRIPT_TOKENS \
	(sizeof(TOOL_SCRIPT_TEXT) + TOOL_SCRIPT_PREFIX_TOKENS)
#define CALL_SCRIPT                                                           \
	"\n\n" TEST_SYNTHETIC_CALLS_BEGIN SYNTHETIC_CALL("list_agents", "{}") \
		SYNTHETIC_CALL("lookup", "{}") TEST_SYNTHETIC_CALLS_END
#define EOF_CALL_SCRIPT                                             \
	"\n\n" TEST_SYNTHETIC_CALLS_BEGIN TEST_SYNTHETIC_CALL_BEGIN \
	"list_agents" TEST_SYNTHETIC_CALL_ARGUMENTS "{}"
#define BAD_CALL_SCRIPT                                                  \
	"\n\n" TEST_SYNTHETIC_CALLS_BEGIN SYNTHETIC_CALL("broken", "[]") \
		TEST_SYNTHETIC_CALLS_END                                 \
		" still generating after a malformed call"
#define CALL_LIMIT (sizeof(CALL_SCRIPT) - sizeof(TEST_SYNTHETIC_CALLS_END) - 1u)
/* The synthetic format's highest effort, also its effort of thinking off (model_prompt.h) */
#define SYNTHETIC_HIGHEST_EFFORT MODEL_PROMPT_MOST_EFFORT

enum script {
	SCRIPT_HI,
	SCRIPT_THINKING,
	SCRIPT_HELLO,
	SCRIPT_LONG,
	SCRIPT_TOOL,
	SCRIPT_CALLS,
	SCRIPT_EOF_CALL,
	SCRIPT_BAD_CALL,
	SCRIPT_JSON,
	SCRIPT_THINKING_JSON,
	SCRIPTS
};

static int failures = 0;
static const char *context_text = "";
static uint32_t port;
static uint32_t long_script[LONG_SCRIPT + 1];
static uint32_t tool_script[TOOL_SCRIPT_TOKENS];
static uint32_t call_script[sizeof(CALL_SCRIPT)];
static uint32_t eof_call_script[sizeof(EOF_CALL_SCRIPT)];
static uint32_t bad_call_script[sizeof(BAD_CALL_SCRIPT)];
static const uint32_t hi_script[] = { 'H', 'i', END };
static const uint32_t thinking_script[] = { 'a', 'b', THINK_END, 'c', 'd', END };
static const uint32_t hello_script[] = { 'H', 'e', 'l', 'l', 'o', END };
static const uint32_t json_script[] = { 'S', 'o', ':', '{', '"', 'a',
					'"', ':', '1', '}', END };
static const uint32_t thinking_json_script[] = { 'a', 'b', THINK_END,
						 '{', '}', END };
static const uint32_t *const scripts[SCRIPTS] = {
	hi_script,   thinking_script,	  hello_script,	   long_script,
	tool_script, call_script,	  eof_call_script, bad_call_script,
	json_script, thinking_json_script
};

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: %s: %s\n", context_text, what);
		failures++;
	}
}

static void pause_for(uint64_t nanoseconds)
{
	const struct timespec pause = {
		(time_t)(nanoseconds / TEST_NANOSECONDS_PER_SECOND),
		(long)(nanoseconds % TEST_NANOSECONDS_PER_SECOND)
	};
	expect(nanosleep(&pause, NULL) == 0, "the test sleeps");
}

static void test_heads(void)
{
	struct head_case {
		const char *text;
		bool is_whole;
		uint32_t refusal, route;
		uint64_t body;
		const char *key;
	};
	static const struct head_case cases[] = {
		{ "GET /health HTTP/1.1\r\nHost: x\r\n\r\n", true, 0,
		  CHAT_ROUTE_HEALTH, 0, NULL },
		{ "GET /v1/models HTTP/1.0\r\n\r\n", true, 0, CHAT_ROUTE_MODELS,
		  0, NULL },
		{ "GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n", true, 0,
		  CHAT_ROUTE_STATS, 0, NULL },
		{ "POST /v1/anemone/stats HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n",
		  true, 405, 0, 0, NULL },
		{ "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length:  5 \r\n\r\n",
		  true, 0, CHAT_ROUTE_COMPLETIONS, BODY_LENGTH_SAID, NULL },
		{ "GET /health HTTP/1.1\r\nHost: x\r\n", false, 0, 0, 0, NULL },
		{ "GET /health HTTP/1.1\r\nHost: x\r\n\r", false, 0, 0, 0,
		  NULL },
		{ "", false, 0, 0, 0, NULL },
		{ "GET /health HTTP/1.1\r\n\r\n", true, 400, 0, 0, NULL },
		{ "GET /health HTTP/1.1\r\nHost: x\r\nHost: y\r\n\r\n", true,
		  400, 0, 0, NULL },
		{ "GET /nothing HTTP/1.1\r\nHost: x\r\n\r\n", true, 404, 0, 0,
		  NULL },
		{ "GET /health?x=1 HTTP/1.1\r\nHost: x\r\n\r\n", true, 404, 0,
		  0, NULL },
		{ "POST /health HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n",
		  true, 405, 0, 0, NULL },
		{ "GET /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n", true,
		  405, 0, 0, NULL },
		{ "PUT /health HTTP/1.1\r\nHost: x\r\n\r\n", true, 405, 0, 0,
		  NULL },
		{ "GET /health HTTP/2.0\r\nHost: x\r\n\r\n", true, 505, 0, 0,
		  NULL },
		{ "GET /health FOO\r\nHost: x\r\n\r\n", true, 400, 0, 0, NULL },
		{ "GET  /health HTTP/1.1\r\nHost: x\r\n\r\n", true, 400, 0, 0,
		  NULL },
		{ "GET /health HTTP/1.1 \r\nHost: x\r\n\r\n", true, 400, 0, 0,
		  NULL },
		{ "GET\r\nHost: x\r\n\r\n", true, 400, 0, 0, NULL },
		{ "GET /hea\nlth HTTP/1.1\r\nHost: x\r\n\r\n", true, 400, 0, 0,
		  NULL },
		{ "GET /health HTTP/1.1\r\nHost: x\nOther: y\r\n\r\n", true,
		  400, 0, 0, NULL },
		{ "GET /health HTTP/1.1\r\nHost: x\rOther: y\r\n\r\n", true,
		  400, 0, 0, NULL },
		{ "GET /health HTTP/1.1\r\nHost: x\r\n folded\r\n\r\n", true,
		  400, 0, 0, NULL },
		{ "GET /health HTTP/1.1\r\nHost : x\r\n\r\n", true, 400, 0, 0,
		  NULL },
		{ "GET /health HTTP/1.1\r\nHost x\r\n\r\n", true, 400, 0, 0,
		  NULL },
		{ "GET /health HTTP/1.1\r\n: x\r\n\r\n", true, 400, 0, 0,
		  NULL },
		{ "GET /health HTTP/1.1\r\nHost: x\x01y\r\n\r\n", true, 400, 0,
		  0, NULL },
		{ "GET /health HTTP/1.1\r\nHost: \xc3\xa9\r\n\r\n", true, 400,
		  0, 0, NULL },
		{ "GET /health HTTP/1.1\r\nHost: x\x7f\r\n\r\n", true, 400, 0,
		  0, NULL },
		{ "\x16\x03\x01\x02", true, 400, 0, 0, NULL },
		{ "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: abc\r\n\r\n",
		  true, 400, 0, 0, NULL },
		{ "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: +5\r\n\r\n",
		  true, 400, 0, 0, NULL },
		{ "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: " TOO_MANY_DIGITS
		  "\r\n\r\n",
		  true, 400, 0, 0, NULL },
		{ "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\nContent-Length: 5\r\n\r\n",
		  true, 400, 0, 0, NULL },
		{ "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 67092481\r\n\r\n",
		  true, 413, 0, 0, NULL },
		{ "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 67092480\r\n\r\n",
		  true, 0, CHAT_ROUTE_COMPLETIONS, CHAT_MOST_BODY_BYTES, NULL },
		{ "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n", true,
		  411, 0, 0, NULL },
		{ "GET /health HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n\r\n",
		  true, 400, 0, 0, NULL },
		{ "GET /health HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n",
		  true, 0, CHAT_ROUTE_HEALTH, 0, NULL },
		{ "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n",
		  true, 0, CHAT_ROUTE_COMPLETIONS, 0, NULL },
		{ "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\ntransfer-encoding: Chunked\r\n\r\n",
		  true, 0, CHAT_ROUTE_COMPLETIONS, 0, NULL },
		{ "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: gzip, chunked\r\n\r\n",
		  true, 501, 0, 0, NULL },
		{ "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n"
		  "Transfer-Encoding: chunked\r\n\r\n",
		  true, 400, 0, 0, NULL },
		{ "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n"
		  "Content-Length: 5\r\n\r\n",
		  true, 400, 0, 0, NULL },
		{ "POST /v1/chat/completions HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n",
		  true, 400, 0, 0, NULL },
		{ "GET /health HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n",
		  true, 400, 0, 0, NULL },
		{ "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\nContent-Length: 5\r\n\r\n",
		  true, 0, CHAT_ROUTE_COMPLETIONS, BODY_LENGTH_SAID, NULL },
		{ "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nExpect: later\r\nContent-Length: 5\r\n\r\n",
		  true, 417, 0, 0, NULL },
		{ "GET /health HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer abc\r\n\r\n",
		  true, 0, CHAT_ROUTE_HEALTH, 0, "abc" },
		{ "GET /health HTTP/1.1\r\nHost: x\r\nauthorization: bEaReR   abc  \r\n\r\n",
		  true, 0, CHAT_ROUTE_HEALTH, 0, "abc" },
		{ "GET /health HTTP/1.1\r\nHost: x\r\nAuthorization: Basic abc\r\n\r\n",
		  true, 0, CHAT_ROUTE_HEALTH, 0, "" },
		{ "GET /health HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer a b\r\n\r\n",
		  true, 0, CHAT_ROUTE_HEALTH, 0, "" },
		{ "GET /health HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer a\tb\r\n\r\n",
		  true, 0, CHAT_ROUTE_HEALTH, 0, "" },
		{ "GET /health HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer\r\n\r\n",
		  true, 0, CHAT_ROUTE_HEALTH, 0, "" },
		{ "GET /health HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer a\r\nAuthorization: Bearer a\r\n\r\n",
		  true, 400, 0, 0, NULL }
	};
	for (uint32_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		const struct head_case *const test_case = &cases[index];
		struct server_head head = { 0 };
		context_text = test_case->text;
		const bool is_whole = server_head_read(
			test_case->text, strlen(test_case->text), &head);
		expect(is_whole == test_case->is_whole, "whole or not");
		expect(!is_whole || head.refusal == test_case->refusal,
		       "the refusal");
		expect(!is_whole || head.refusal != 0 ||
			       (head.route == test_case->route &&
				head.body_byte_count == test_case->body),
		       "the route and the body");
		expect(!is_whole || head.refusal != 0 ||
			       test_case->key == NULL ||
			       (head.key_end - head.key_begin ==
					strlen(test_case->key) &&
				memcmp(test_case->text + head.key_begin,
				       test_case->key,
				       strlen(test_case->key)) == 0),
		       "the credential");
	}
	context_text = "a head of the most fields, and one more";
	static char text[HEAD_CAPACITY];
	size_t length = (size_t)snprintf(text, sizeof(text),
					 "GET /health HTTP/1.1\r\n");
	for (uint32_t field = 0; field < FIELDS_BEYOND; field++) {
		length += (size_t)snprintf(text + length, sizeof(text) - length,
					   "Host%u: x\r\n", field);
	}
	struct server_head head = { 0 };
	(void)snprintf(text + length, sizeof(text) - length, "\r\n");
	expect(server_head_read(text, strlen(text), &head) &&
		       head.refusal == HTTP_FIELDS_TOO_LARGE,
	       "431");
	context_text = "a head that never ends";
	static const char method[] = { 'G', 'E', 'T', ' ' };
	memset(text, 'a', sizeof(text));
	memcpy(text, method, sizeof(method));
	expect(!server_head_read(text, SERVER_MOST_HEAD_BYTES - 1u, &head),
	       "short of the limit: more");
	expect(server_head_read(text, SERVER_MOST_HEAD_BYTES, &head) &&
		       head.refusal == HTTP_FIELDS_TOO_LARGE,
	       "at the limit: 431");
	context_text = "Expect: 100-continue from HTTP/1.1, and from HTTP/1.0";
	static const char continue_1_1[] =
		"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\n"
		"Content-Length: 5\r\n\r\n";
	static const char continue_1_0[] =
		"POST /v1/chat/completions HTTP/1.0\r\nExpect: 100-continue\r\n"
		"Content-Length: 5\r\n\r\n";
	expect(server_head_read(continue_1_1, strlen(continue_1_1), &head) &&
		       head.refusal == 0 && head.expects_continue,
	       "HTTP/1.1: a 100 is asked for");
	expect(server_head_read(continue_1_0, strlen(continue_1_0), &head) &&
		       head.refusal == 0 && !head.expects_continue,
	       "HTTP/1.0: ignored, and no 417");
	expect(!server_head_read(NULL, 1, &head), "no bytes: nothing yet");
}

/* server_chunked_read, whole and a byte at a time in place as the server reads: extensions and trailers ignored,
 * bad framing 400, a body above the cap 413 (the cap itself taken), bytes after the end ignored */
static void test_chunked(void)
{
	static const struct {
		const char *wire, *body;
		uint32_t refusal;
		bool whole;
	} cases[] = {
		{ "5\r\nhello\r\n0\r\n\r\n", "hello", 0, true },
		{ "2;name=value\r\nhe\r\n3 ; x=\"y\"\r\nllo\r\n0\r\nTrailer: t\r\nOther: u\r\n\r\n",
		  "hello", 0, true },
		{ "A\r\n0123456789\r\n00\r\n\r\nafter", "0123456789", 0, true },
		{ "8\r\n12345678\r\n2\r\n90\r\n0\r\n\r\n", "1234567890", 0,
		  true },
		{ "5\r\nhel", "hel", 0, false },
		{ "5\r\nhello\r\n0\r\n", "hello", 0, false },
		{ "\r\n", "", HTTP_BAD_REQUEST, false },
		{ ";x\r\n", "", HTTP_BAD_REQUEST, false },
		{ "5\nhello\r\n0\r\n\r\n", "", HTTP_BAD_REQUEST, false },
		{ "5\r\nhelloX\r\n", "hello", HTTP_BAD_REQUEST, false },
		{ "g\r\n", "", HTTP_BAD_REQUEST, false },
		{ "5\r\nhello\r\n0\r\nbad\nfield\r\n\r\n", "hello",
		  HTTP_BAD_REQUEST, false },
		{ "5;\x01\r\nhello\r\n0\r\n\r\n", "", HTTP_BAD_REQUEST, false },
		{ "B\r\n", "", HTTP_CONTENT_TOO_LARGE, false },
		{ "8\r\n12345678\r\n3\r\n", "12345678", HTTP_CONTENT_TOO_LARGE,
		  false },
		{ "000000000000000000000000000000000000000b\r\n", "",
		  HTTP_CONTENT_TOO_LARGE, false },
		{ "ffffffffffffffffffffffff\r\n", "", HTTP_CONTENT_TOO_LARGE,
		  false }
	};
	static char buffer[HEAD_CAPACITY + CHUNK_TEST_CAP];
	for (uint32_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		const size_t length = strlen(cases[index].wire);
		for (uint32_t bytewise = 0; bytewise < CHUNK_TEST_WAYS;
		     bytewise++) {
			struct server_head head = { .is_chunked = true };
			uint32_t refusal = 0;
			context_text = cases[index].wire;
			if (bytewise == 0) {
				memcpy(buffer, cases[index].wire, length);
				refusal = server_chunked_read(&head, buffer,
							      buffer, length,
							      CHUNK_TEST_CAP);
			}
			for (size_t at = 0;
			     bytewise != 0 && at < length && refusal == 0;
			     at++) {
				buffer[head.body_byte_count] =
					cases[index].wire[at];
				refusal = server_chunked_read(
					&head, buffer,
					buffer + head.body_byte_count, 1,
					CHUNK_TEST_CAP);
			}
			expect(refusal == cases[index].refusal,
			       "the chunked refusal");
			expect(refusal != 0 || server_body_whole(&head, 0) ==
						       cases[index].whole,
			       "whole only after the last chunk and the trailer section");
			expect(refusal != 0 ||
				       (head.body_byte_count ==
						strlen(cases[index].body) &&
					memcmp(buffer, cases[index].body,
					       head.body_byte_count) == 0),
			       "the decoded data");
		}
	}
	context_text = "a size line above the head's most bytes";
	struct server_head head = { .is_chunked = true };
	memset(buffer, '0', HEAD_CAPACITY);
	expect(server_chunked_read(&head, buffer, buffer, HEAD_CAPACITY,
				   CHUNK_TEST_CAP) == HTTP_BAD_REQUEST,
	       "a bounded size line");
	context_text = "framing read from elsewhere once the buffer is full";
	head = (struct server_head){ .is_chunked = true };
	static const char data[] = "a\r\n0123456789", end[] = "\r\n0\r\n\r\n";
	expect(server_chunked_read(&head, buffer, data, strlen(data),
				   CHUNK_TEST_CAP) == 0 &&
		       server_chunked_read(&head, buffer, end, strlen(end),
					   CHUNK_TEST_CAP) == 0 &&
		       server_body_whole(&head, 0) &&
		       head.body_byte_count == CHUNK_TEST_CAP &&
		       memcmp(buffer, "0123456789", CHUNK_TEST_CAP) == 0,
	       "a body at the cap ends from a separate piece");
}

static void test_keys(void)
{
	context_text = "the key compared";
	struct server_keys_record keys = { .count = 1 };
	keys.entries[0].length = strlen(KEY);
	memcpy(keys.entries[0].key, KEY, strlen(KEY));
	expect(server_keys_match(&keys, KEY, strlen(KEY)) == 0, "the key");
	expect(server_keys_match(&keys, KEY, strlen(KEY) - 1u) == keys.count,
	       "a key cut short");
	expect(server_keys_match(&keys, KEY, strlen(KEY) + 1u) == keys.count,
	       "a key too long");
	expect(server_keys_match(&keys, "abcdefghijklmnop0123456789-._~+/!",
				 strlen(KEY)) == keys.count,
	       "a key one byte off");
	expect(server_keys_match(&keys, "", 0) == keys.count,
	       "no key matches nothing");
}

static void test_identity_metadata(void)
{
	static const char body[] =
		"{\"model\":\"stats-alias\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
		"\"tools\":[{\"type\":\"function\"}],\"tool_choice\":\"none\",\"seed\":0}";
	const struct chat_request defaults = {
		.format = &test_synthetic_prompt_format,
		.max_tokens = UINT32_MAX,
		.top_p = 1.0f
	};
	struct chat_request request = { 0 };
	struct chat_refusal refusal = { 0 };
	context_text =
		"identity metadata is retained by the existing request parser";
	expect(chat_request_read(body, strlen(body), TEST_SERVING_MODEL,
				 "stats-alias", &defaults, &request,
				 &refusal) == 0 &&
		       request.model_name_number == 1u &&
		       request.tools_declared &&
		       request.tools_begin == request.tools_end,
	       "the requested alias and declared tools survive even when tool_choice disables tools");
}

/* A key file of these bytes and mode; its path in path. */
static void key_file_write(char *path, const char *bytes, mode_t mode)
{
	memcpy(path, KEY_FILE_PATTERN, sizeof(KEY_FILE_PATTERN));
	const int descriptor = mkstemp(path);
	const size_t length = strlen(bytes);
	expect(descriptor >= 0 &&
		       write(descriptor, bytes, length) == (ssize_t)length &&
		       fchmod(descriptor, mode) == 0 && close(descriptor) == 0,
	       "the key file is written");
}

/* The port of a server opened with these options, trying ports from one this process takes; 0 when none opened. */
static uint32_t server_opened(struct server_options *options,
			      struct http_server **server)
{
	result_status status = STATUS_INPUT_OUTPUT_ERROR;
	for (uint32_t attempt = 0;
	     attempt < PORT_ATTEMPTS && status == STATUS_INPUT_OUTPUT_ERROR;
	     attempt++) {
		options->port = FIRST_PORT +
				((uint32_t)getpid() + attempt) % PORT_SPREAD;
		status = server_open(options, server);
	}
	return status == STATUS_OK ? options->port : 0;
}

static void test_open_refusals(void)
{
	static const char *const refused_keys[] = { "short\n", KEY "\n\n",
						    KEY " ", "", KEY "!" };
	char path[sizeof(KEY_FILE_PATTERN)];
	struct http_server *server = NULL;
	struct server_options options = {
		.bind_address = "localhost",
		.port = FIRST_PORT,
		.defaults = { .format = &test_synthetic_prompt_format }
	};
	context_text = "open refusals";
	expect(server_open(&options, &server) == STATUS_INVALID_ARGUMENT,
	       "a name, not an address");
	options.bind_address = "256.0.0.1";
	expect(server_open(&options, &server) == STATUS_INVALID_ARGUMENT,
	       "no address");
	options.bind_address = SERVER_DEFAULT_ADDRESS;
	options.port = 0;
	expect(server_open(&options, &server) == STATUS_INVALID_ARGUMENT,
	       "port 0");
	options.port = SERVER_MOST_PORT + 1u;
	expect(server_open(&options, &server) == STATUS_INVALID_ARGUMENT,
	       "a port too high");
	options.port = FIRST_PORT;
	options.queue_depth = SERVER_MOST_WAITING + 1u;
	expect(server_open(&options, &server) == STATUS_INVALID_ARGUMENT,
	       "queue depth too high");
	options.queue_depth = 0;
	options.user_queue_depth = SERVER_DEFAULT_QUEUE_DEPTH + 1u;
	expect(server_open(&options, &server) == STATUS_INVALID_ARGUMENT,
	       "user queue above default total");
	options.queue_depth = 1;
	options.user_queue_depth = SERVER_USER_QUEUE_FRACTION;
	expect(server_open(&options, &server) == STATUS_INVALID_ARGUMENT,
	       "user queue above explicit total");
	options.queue_depth = options.user_queue_depth = 0;
	options.disable_prefix_reuse = true;
	options.session_directory = "/unused/anemone_disabled_prefix";
	expect(server_open(&options, &server) == STATUS_INVALID_ARGUMENT &&
		       server == NULL,
	       "disabled GPU prefix reuse refuses alternate snapshot reuse before opening a server");
	options.session_directory = NULL;
	expect(server_opened(&options, &server) != 0 && server != NULL &&
		       server->disable_prefix_reuse,
	       "a server admits and retains an explicit cold-prefix option without snapshots");
	server_close(server);
	server = NULL;
	options.disable_prefix_reuse = false;
	options.exact_prefix_reuse = SERVER_PREFIX_COLD_PLAN + 1u;
	expect(server_open(&options, &server) == STATUS_INVALID_ARGUMENT &&
		       server == NULL,
	       "an unknown exact prefix mode is refused before opening a server");
	options.exact_prefix_reuse = true;
	options.session_directory = "/unused/anemone_exact_prefix";
	expect(server_open(&options, &server) == STATUS_INVALID_ARGUMENT &&
		       server == NULL,
	       "exact prefix policy refuses snapshots with no cold-plan provenance");
	options.session_directory = NULL;
	expect(server_opened(&options, &server) != 0 && server != NULL &&
		       server->exact_prefix_reuse,
	       "a server retains the exact prefix policy without snapshots");
	server_close(server);
	server = NULL;
	options.exact_prefix_reuse = false;
	options.key_file = "/nonexistent/key";
	expect(server_open(&options, &server) == STATUS_INVALID_ARGUMENT,
	       "a key file that is not there");
	key_file_write(path, KEY "\n", OTHERS_READ);
	options.key_file = path;
	expect(server_open(&options, &server) == STATUS_INVALID_ARGUMENT,
	       "a key others may read");
	expect(unlink(path) == 0, "removed");
	for (uint32_t index = 0;
	     index < sizeof(refused_keys) / sizeof(refused_keys[0]); index++) {
		key_file_write(path, refused_keys[index], OWNER_ONLY);
		expect(server_open(&options, &server) ==
			       STATUS_INVALID_ARGUMENT,
		       refused_keys[index]);
		expect(unlink(path) == 0, "removed");
	}
	key_file_write(path, KEY "\r\n", OWNER_ONLY);
	struct http_server *taken = NULL;
	expect(server_opened(&options, &taken) != 0,
	       "a key and its line end, owner only");
	struct server_options same = options;
	expect(server_open(&same, &server) == STATUS_INPUT_OUTPUT_ERROR,
	       "a port taken");
	server_close(taken);
	expect(unlink(path) == 0, "removed");
	options.key_file = NULL;
	options.stats_users = "ops";
	expect(server_open(&options, &server) == STATUS_INVALID_ARGUMENT,
	       "stats_users requires authentication");
	key_file_write(path, KEY "\n", OWNER_ONLY);
	options.key_file = path;
	static const char *const invalid_users[] = {
		"",	    ",",	"ops,",
		"ops,,bob", "bad user", "12345678901234567890123456789012345"
	};
	for (size_t index = 0;
	     index < sizeof(invalid_users) / sizeof(invalid_users[0]);
	     index++) {
		options.stats_users = invalid_users[index];
		expect(server_open(&options, &server) ==
			       STATUS_INVALID_ARGUMENT,
		       "invalid stats_users list refused");
	}
	expect(unlink(path) == 0, "removed");
}

/* ---- through sockets ------------------------------------------------------------------------------------------ */

struct running_server {
	struct http_server *server;
	struct inference_engine *engine;
	const struct text_tokenizer *tokenizer;
	int stop[STOP_PIPE_ENDS];
	result_status status;
	pthread_t thread;
};

static void *server_main(void *argument)
{
	struct running_server *const running = argument;
	running->status = server_run(running->server, running->engine,
				     running->tokenizer, running->stop[0]);
	return NULL;
}

static int connected(void)
{
	const struct timeval limit = { RECEIVE_SECONDS, 0 };
	struct sockaddr_in address = { .sin_family = AF_INET,
				       .sin_port = htons((uint16_t)port) };
	const int descriptor = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
	const bool is_connected =
		descriptor >= 0 &&
		inet_pton(AF_INET, SERVER_DEFAULT_ADDRESS, &address.sin_addr) ==
			1 &&
		setsockopt(descriptor, SOL_SOCKET, SO_RCVTIMEO, &limit,
			   sizeof(limit)) == 0 &&
		connect(descriptor, (const struct sockaddr *)&address,
			sizeof(address)) == 0;
	expect(is_connected, "connected");
	return is_connected ? descriptor : -1;
}

static void sent_bytes(int descriptor, const char *bytes, size_t length)
{
	expect(descriptor >= 0 && send(descriptor, bytes, length,
				       MSG_NOSIGNAL) == (ssize_t)length,
	       "sent whole");
}

static void sent(int descriptor, const char *bytes)
{
	sent_bytes(descriptor, bytes, strlen(bytes));
}

/* Whether nothing waits to be received: the server has sent nothing yet. */
static bool nothing_received(int descriptor)
{
	char byte = 0;
	return descriptor >= 0 &&
	       recv(descriptor, &byte, sizeof(byte), MSG_DONTWAIT) < 0 &&
	       (errno == EAGAIN || errno == EWOULDBLOCK);
}

/* What the server sends until it closes, NUL-terminated; its length. */
static size_t received(int descriptor, char *response, size_t capacity)
{
	size_t length = 0;
	for (ssize_t count = 1;
	     descriptor >= 0 && count > 0 && length + 1u < capacity;) {
		count = recv(descriptor, response + length,
			     capacity - 1u - length, 0);
		expect(count >= 0, "received before the limit");
		length += count > 0 ? (size_t)count : 0;
	}
	response[length < capacity ? length : capacity - 1u] = '\0';
	return length;
}

static size_t exchange_capacity(const char *request, char *response,
				size_t capacity)
{
	const int descriptor = connected();
	sent(descriptor, request);
	const size_t length = received(descriptor, response, capacity);
	expect(descriptor < 0 || close(descriptor) == 0, "closed");
	return length;
}

static size_t exchange(const char *request, char *response)
{
	return exchange_capacity(request, response, RESPONSE_CAPACITY);
}

/* Whether a response of length bytes holds its whole body: as many bytes after the head as its Content-Length. */
static bool response_whole(const char *response, size_t length)
{
	static const char field[] = "\r\nContent-Length: ";
	const char *const head_end = strstr(response, "\r\n\r\n");
	const char *const declared = strstr(response, field);
	if (head_end == NULL || declared == NULL || declared > head_end)
		return false;
	const size_t head_bytes =
		(size_t)(head_end - response) + strlen("\r\n\r\n");
	return strtoull(declared + strlen(field), NULL, DECIMAL_BASE) +
		       head_bytes ==
	       length;
}

/* A chat request of this body, in request. */
static const char *chat(char *request, const char *body)
{
	(void)snprintf(
		request, REQUEST_CAPACITY,
		"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %zu"
		"\r\n\r\n%s",
		strlen(body), body);
	return request;
}

static struct json_value live_member(struct json_value object, const char *name)
{
	char bytes[REQUEST_CAPACITY];
	struct json_scratch scratch = { bytes, sizeof(bytes), 0, false };
	struct json_value key = { 0 }, value = { 0 };
	if (object.text != NULL) {
		for (size_t cursor = object.begin;
		     json_next(object, &cursor, &key, &value);) {
			if (json_string_is(&scratch, key, name)) {
				return value;
			}
		}
	}
	return (struct json_value){ 0 };
}

static uint64_t live_integer(struct json_value object, const char *name)
{
	const struct json_value value = live_member(object, name);
	expect(value.text != NULL, name);
	return value.text != NULL ?
		       strtoull(value.text + value.begin, NULL, DECIMAL_BASE) :
		       0;
}

static double live_real(struct json_value object, const char *name)
{
	const struct json_value value = live_member(object, name);
	expect(value.text != NULL, name);
	return value.text != NULL ? strtod(value.text + value.begin, NULL) : 0;
}

static bool live_string(struct json_value object, const char *name,
			const char *expected)
{
	char bytes[REQUEST_CAPACITY];
	struct json_scratch scratch = { bytes, sizeof(bytes), 0, false };
	return json_string_is(&scratch, live_member(object, name), expected);
}

static struct json_value live_document(char *response)
{
	const char *const body = strstr(response, "\r\n\r\n");
	struct json_value document = { 0 };
	expect(strncmp(response, "HTTP/1.1 200 OK\r\n",
		       strlen("HTTP/1.1 200 OK\r\n")) == 0 &&
		       body != NULL,
	       "statistics endpoint succeeds");
	expect(body != NULL &&
		       json_read_document(body + strlen("\r\n\r\n"),
					  strlen(body + strlen("\r\n\r\n")),
					  &document) == JSON_DOCUMENT_VALID,
	       "statistics is whole JSON");
	return document;
}

static void live_fields_present(struct json_value object,
				const char *const *names, size_t count)
{
	for (size_t index = 0; index < count; index++) {
		expect(live_member(object, names[index]).text != NULL,
		       names[index]);
	}
}

static void live_request_checked(struct json_value request, bool is_finished)
{
	static const char *const timeline_fields[] = {
		"phase", "phase_elapsed_ms", "elapsed_ms", "queue_wait_ms"
	};
	static const char *const prompt_fields[] = {
		"rendered_tokens",
		"reused_tokens",
		"reused_slot_prefix_tokens",
		"reused_snapshot_tokens",
		"reused_prompt_checkpoint_tokens",
		"processed_tokens",
		"remaining_tokens",
		"progress_percent",
		"prefill_elapsed_ms",
		"prefill_tokens_per_second",
		"prefill_ms_per_token",
		"time_to_first_token_ms",
		"steps_by_kind"
	};
	static const char *const decode_fields[] = {
		"generated_tokens",
		"reasoning_tokens",
		"content_tokens",
		"tool_call_tokens",
		"elapsed_ms",
		"tokens_per_second_since_first",
		"ms_per_token_since_first",
		"tokens_per_second_interval",
		"ms_per_token_interval",
		"inter_token_latency"
	};
	static const char *const speculation_fields[] = {
		"mode",
		"drawing_rounds",
		"chosen_depth_histogram",
		"rounds",
		"proposals",
		"reached",
		"accepted",
		"acceptance_percent",
		"mean_accepted_per_round",
		"tokens_per_round",
		"probes",
		"dspark_tails_run",
		"lookup",
		"dspark",
		"confidence_outcomes"
	};
	static const char *const state_fields[] = {
		"position", "context_capacity", "context_used_percent",
		"reach",    "decoder_from",	"checkpoint_G",
		"kept_lag"
	};
	static const char *const current_fields[] = { "chosen_depth", "source",
						      "has_confidence",
						      "last_confidence_bins" };
	static const char *const identity_fields[] = {
		"slot",		  "request_tag",
		"request_id",	  "client",
		"model",	  "stream",
		"tools_declared", "reasoning_effort",
		"temperature",	  "top_p",
		"seed",		  "max_tokens",
		"stop_sequences"
	};
	const struct json_value identity = live_member(request, "identity");
	const struct json_value prompt = live_member(request, "prompt");
	const struct json_value decode = live_member(request, "decode");
	const struct json_value speculation =
		live_member(request, "speculation");
	live_fields_present(identity, identity_fields,
			    sizeof(identity_fields) /
				    sizeof(identity_fields[0]));
	live_fields_present(live_member(request, "timeline"), timeline_fields,
			    sizeof(timeline_fields) /
				    sizeof(timeline_fields[0]));
	live_fields_present(prompt, prompt_fields,
			    sizeof(prompt_fields) / sizeof(prompt_fields[0]));
	live_fields_present(decode, decode_fields,
			    sizeof(decode_fields) / sizeof(decode_fields[0]));
	live_fields_present(speculation, speculation_fields,
			    sizeof(speculation_fields) /
				    sizeof(speculation_fields[0]));
	live_fields_present(live_member(request, "state"), state_fields,
			    sizeof(state_fields) / sizeof(state_fields[0]));
	live_fields_present(live_member(request, "current_speculation"),
			    current_fields,
			    sizeof(current_fields) / sizeof(current_fields[0]));
	expect(live_string(identity, "model", TEST_SERVING_MODEL),
	       "the actual request model");
	expect(live_string(identity, "user", "-"),
	       "no key file identifies the request as dash");
	expect(live_integer(live_member(request, "state"),
			    "context_capacity") == CONTEXT,
	       "the actual context");
	expect(live_integer(prompt, "processed_tokens") +
			       live_integer(prompt, "remaining_tokens") ==
		       live_integer(prompt, "rendered_tokens"),
	       "prompt progress accounts for all rendered tokens");
	expect(live_integer(prompt, "reused_slot_prefix_tokens") +
			       live_integer(prompt, "reused_snapshot_tokens") +
			       live_integer(prompt,
					    "reused_prompt_checkpoint_tokens") ==
		       live_integer(prompt, "reused_tokens"),
	       "all reused tokens have one source");
	expect(live_string(speculation, "mode", "off") &&
		       live_integer(speculation, "rounds") == 0 &&
		       live_integer(speculation, "proposals") == 0 &&
		       live_integer(speculation, "reached") == 0 &&
		       live_integer(speculation, "accepted") == 0 &&
		       live_integer(speculation, "probes") == 0 &&
		       live_integer(speculation, "dspark_tails_run") == 0,
	       "non-speculative request counters");
	if (is_finished) {
		expect(live_integer(identity, "seed") == 0 &&
			       live_integer(identity, "max_tokens") ==
				       UINT32_MAX &&
			       live_integer(identity, "reasoning_effort") == 0,
		       "the completed request's sampler settings");
		expect(live_integer(decode, "generated_tokens") ==
				       sizeof(hi_script) /
					       sizeof(hi_script[0]) &&
			       live_integer(decode, "content_tokens") ==
				       sizeof(hi_script) /
					       sizeof(hi_script[0]) &&
			       live_integer(decode, "reasoning_tokens") == 0 &&
			       live_integer(decode, "tool_call_tokens") == 0,
		       "generated EOS and content accounting agree with the scripted token events");
		expect(live_integer(prompt, "remaining_tokens") == 0 &&
			       live_integer(live_member(decode,
							"inter_token_latency"),
					    "samples") ==
				       sizeof(hi_script) /
						       sizeof(hi_script[0]) -
					       1u,
		       "finished prompt and token-time ring");
		expect(live_integer(live_member(request, "output"),
				    "bytes_sent") != 0 &&
			       live_integer(live_member(request, "output"),
					    "events_sent") == 1 &&
			       live_string(live_member(request, "output"),
					   "finish_reason", "stop") &&
			       live_string(live_member(request, "output"),
					   "last_error", ""),
		       "the final output counters");
	} else {
		expect(live_integer(identity, "seed") == SCRIPT_LONG,
		       "the concurrent request's seed");
	}
}

static void test_finished_statistics(void)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY];
	context_text =
		"the live endpoint retains the newest eight short requests";
	for (uint32_t index = 0; index < LIVE_RING_REQUESTS; index++) {
		(void)exchange(
			chat(request,
			     "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"seed\":0}"),
			response);
		expect(strstr(response, "\"content\":\"Hi\"") != NULL,
		       "the short request completes");
	}
	(void)exchange("GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n",
		       response);
	const struct json_value document = live_document(response);
	const struct json_value finished = live_member(document, "finished");
	struct json_value request_value = { 0 };
	uint32_t count = 0;
	uint64_t previous_tag = UINT64_MAX;
	for (size_t cursor = finished.begin;
	     json_next(finished, &cursor, NULL, &request_value);) {
		const uint64_t tag = live_integer(
			live_member(request_value, "identity"), "request_tag");
		expect(tag < previous_tag,
		       "the finished ring is ordered newest first without stale entries");
		previous_tag = tag;
		live_request_checked(request_value, true);
		count++;
	}
	expect(count == LIVE_FINISHED_CAPACITY,
	       "the fixed finished ring wraps at eight");
}

/* The synthetic format's prompt of these messages and tools, as the server renders it (its spans let go). */
MUST_CHECK static result_status
synthetic_render(const char *messages, size_t messages_bytes, const char *tools,
		 size_t tools_bytes, const struct model_prompt_options *options,
		 char *prompt, size_t capacity, size_t *prompt_bytes)
{
	struct model_prompt_spans spans = { 0 };
	const result_status status = test_synthetic_prompt_format.render_spans(
		messages, messages_bytes, tools, tools_bytes, options, prompt,
		capacity, prompt_bytes, &spans);
	free(spans.spans);
	return status;
}

static void test_exchanges(const struct text_tokenizer *tokenizer)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		prompt[REQUEST_CAPACITY];
	static uint32_t ids[REQUEST_CAPACITY];
	static const char messages[] =
		"[{\"role\":\"user\",\"content\":\"hi\"}]";
	const struct model_prompt_options options = {
		.reasoning_effort = SYNTHETIC_HIGHEST_EFFORT,
		.drops_thinking = true
	};
	size_t prompt_bytes = 0;
	uint32_t prompt_tokens = 0;
	expect(synthetic_render(messages, strlen(messages), NULL, 0, &options,
				prompt, sizeof(prompt),
				&prompt_bytes) == STATUS_OK &&
		       tokenizer_encode(tokenizer, prompt, prompt_bytes, ids,
					REQUEST_CAPACITY,
					&prompt_tokens) == STATUS_OK,
	       "the prompt the server makes, made here");
	char usage[REQUEST_CAPACITY];
	(void)snprintf(
		usage, sizeof(usage),
		"\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":3,",
		prompt_tokens);
	context_text = "GET /health and /v1/models";
	(void)exchange("GET /health HTTP/1.1\r\nHost: x\r\n\r\n", response);
	expect(strncmp(response, "HTTP/1.1 200 OK\r\n",
		       strlen("HTTP/1.1 200 OK\r\n")) == 0 &&
		       strstr(response, "Connection: close\r\n") != NULL &&
		       strstr(response, "{\"status\":\"ok\"}") != NULL,
	       "ok");
	(void)exchange("GET /v1/models HTTP/1.0\r\n\r\n", response);
	expect(strstr(response, "\"id\":\"" TEST_SERVING_MODEL "\"") != NULL &&
		       strstr(response, "\"context_length\":4096") != NULL,
	       "the model and its context");
	context_text = "a whole answer";
	(void)exchange(
		chat(request,
		     "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"seed\":0}"),
		response);
	expect(strstr(response,
		      "\"content\":\"Hi\"},\"finish_reason\":\"stop\"") !=
			       NULL &&
		       strstr(response, usage) != NULL,
	       "the script's text, its usage");
	context_text = "an image where the engine has no encoder";
	(void)exchange(
		chat(request,
		     "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\","
		     "\"image_url\":\"https://image.example/a\"}]}]}"),
		response);
	expect(strncmp(response, "HTTP/1.1 400 ", strlen("HTTP/1.1 400 ")) ==
			       0 &&
		       strstr(response, "\"code\":\"" CHAT_IMAGES_UNSUPPORTED
					"\"") != NULL,
	       "refused by name, before its download");
	context_text = "a chunked body answers as its whole one";
	static const char whole[] =
		"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"seed\":0}";
	(void)snprintf(
		request, sizeof(request),
		"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n"
		"%x;piece=1\r\n%.*s\r\n%zx\r\n%s\r\n0\r\nTrailer-Field: t\r\n\r\n",
		CHUNK_FIRST_BYTES, (int)CHUNK_FIRST_BYTES, whole,
		strlen(whole) - CHUNK_FIRST_BYTES, whole + CHUNK_FIRST_BYTES);
	(void)exchange(request, response);
	expect(strstr(response,
		      "\"content\":\"Hi\"},\"finish_reason\":\"stop\"") !=
			       NULL &&
		       strstr(response, usage) != NULL,
	       "the same text and usage");
	(void)exchange(
		"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n"
		"ffffffff\r\n",
		response);
	expect(strncmp(response, "HTTP/1.1 413 ", strlen("HTTP/1.1 413 ")) == 0,
	       "a chunk above the body cap is 413 at its size line");
	(void)exchange(
		"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n"
		"2\r\n{}X",
		response);
	expect(strncmp(response, "HTTP/1.1 400 ", strlen("HTTP/1.1 400 ")) == 0,
	       "broken framing is 400");
	context_text = "a streamed answer";
	(void)exchange(
		chat(request,
		     "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,"
		     "\"stream_options\":{\"include_usage\":true}}"),
		response);
	expect(strstr(response, "text/event-stream") != NULL &&
		       strstr(response, "\"delta\":{\"content\":\"H\"}") !=
			       NULL &&
		       strstr(response, "\"delta\":{\"content\":\"i\"}") !=
			       NULL &&
		       strstr(response, usage) != NULL &&
		       strlen(response) > strlen("data: [DONE]\n\n") &&
		       strcmp(response + strlen(response) -
				      strlen("data: [DONE]\n\n"),
			      "data: [DONE]\n\n") == 0,
	       "a chunk a token, the usage, [DONE] last");
	context_text = "reasoning apart";
	(void)exchange(
		chat(request,
		     "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"seed\":1,"
		     "\"reasoning_effort\":\"high\"}"),
		response);
	expect(strstr(response,
		      "\"content\":\"cd\",\"reasoning_content\":\"ab\"}") !=
		       NULL,
	       "split at </think>");
	context_text = "a stop string, and the limit";
	(void)exchange(
		chat(request,
		     "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"seed\":2,\"stop\":\"l\"}"),
		response);
	expect(strstr(response,
		      "\"content\":\"He\"},\"finish_reason\":\"stop\"") !=
			       NULL &&
		       strstr(response, "\"completion_tokens\":3,") != NULL,
	       "before the stop string, its token counted");
	(void)exchange(
		chat(request,
		     "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"seed\":2,"
		     "\"max_tokens\":2}"),
		response);
	expect(strstr(response,
		      "\"content\":\"He\"},\"finish_reason\":\"length\"") !=
		       NULL,
	       "two tokens, length");
	context_text = "Expect: 100-continue";
	const int descriptor = connected();
	static const char body[] =
		"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
	(void)snprintf(
		request, sizeof(request),
		"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue"
		"\r\nContent-Length: %zu\r\n\r\n",
		strlen(body));
	sent(descriptor, request);
	const ssize_t continued =
		descriptor >= 0 ? recv(descriptor, response,
				       strlen("HTTP/1.1 100 Continue\r\n\r\n"),
				       MSG_WAITALL) :
				  -1;
	expect(continued > 0 &&
		       strncmp(response, "HTTP/1.1 100 Continue\r\n\r\n",
			       (size_t)continued) == 0,
	       "100 first");
	sent(descriptor, body);
	(void)received(descriptor, response, RESPONSE_CAPACITY);
	expect(strstr(response, "\"content\":\"Hi\"") != NULL,
	       "then the answer");
	expect(descriptor < 0 || close(descriptor) == 0, "closed");
	context_text = "Expect: 100-continue from HTTP/1.0";
	const int old_client = connected();
	(void)snprintf(
		request, sizeof(request),
		"POST /v1/chat/completions HTTP/1.0\r\nExpect: 100-continue\r\n"
		"Content-Length: %zu\r\n\r\n",
		strlen(body));
	sent(old_client, request);
	pause_for(SETTLE_NANOSECONDS);
	expect(nothing_received(old_client),
	       "no 100 while the body is awaited");
	sent(old_client, body);
	(void)received(old_client, response, RESPONSE_CAPACITY);
	expect(strncmp(response, "HTTP/1.1 200 OK\r\n",
		       strlen("HTTP/1.1 200 OK\r\n")) == 0 &&
		       strstr(response, "\"content\":\"Hi\"") != NULL,
	       "the answer, and nothing before it");
	expect(old_client < 0 || close(old_client) == 0, "closed");
	context_text = "refusals over the wire";
	(void)exchange(
		chat(request,
		     "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"functions\":[{}]}"),
		response);
	expect(strncmp(response, "HTTP/1.1 400 ", strlen("HTTP/1.1 400 ")) ==
			       0 &&
		       strstr(response, "\"param\":\"functions\"") != NULL,
	       "legacy functions: 400, named");
	(void)exchange(
		chat(request,
		     "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}"),
		response);
	expect(strncmp(response, "HTTP/1.1 400 ", strlen("HTTP/1.1 400 ")) == 0,
	       "no JSON: 400");
	(void)exchange(
		"POST /health HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n",
		response);
	expect(strncmp(response, "HTTP/1.1 405 ", strlen("HTTP/1.1 405 ")) ==
			       0 &&
		       strstr(response, "Allow: GET\r\n") != NULL,
	       "405 with Allow");
	(void)exchange("\x16\x03\x01\x02\n", response);
	expect(strncmp(response, "HTTP/1.1 400 ", strlen("HTTP/1.1 400 ")) == 0,
	       "no HTTP: 400");
}

static struct json_value reply_usage(char *response)
{
	if (strstr(response, "text/event-stream") == NULL) {
		return live_member(live_document(response), "usage");
	}
	static const char prefix[] = "data: ";
	for (const char *line = strstr(response, prefix); line != NULL;
	     line = strstr(line + 1, prefix)) {
		const char *const begin = line + strlen(prefix);
		const char *const end = strchr(begin, '\n');
		struct json_value document = { 0 };
		if (end != NULL && *begin == '{') {
			expect(json_read_document(begin, (size_t)(end - begin),
						  &document) ==
				       JSON_DOCUMENT_VALID,
			       "each usage stream event is well-formed JSON");
			const struct json_value usage =
				live_member(document, "usage");
			if (usage.text != NULL) {
				return usage;
			}
		}
	}
	expect(false, "the stream contains its requested usage event");
	return (struct json_value){ 0 };
}

static void test_reasoning_usage(void)
{
	static const struct {
		const char *effort;
		uint32_t script, limit, reasoning;
		bool tools;
	} cases[] = { { "none", SCRIPT_HI, UINT32_MAX, 0, false },
		      { "off", SCRIPT_HI, UINT32_MAX, 0, false },
		      { "high", SCRIPT_THINKING, UINT32_MAX,
			REASONING_SCRIPT_TOKENS, false },
		      { "high", SCRIPT_THINKING, REASONING_BUDGET_TOKENS,
			REASONING_BUDGET_TOKENS, false },
		      { "high", SCRIPT_TOOL, UINT32_MAX,
			TOOL_SCRIPT_PREFIX_TOKENS, true } };
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		body[REQUEST_CAPACITY];
	context_text =
		"public reasoning usage counts engine token phases in whole and streamed answers";
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		uint64_t whole_generated = 0;
		for (uint32_t transport = 0; transport < REPLY_TRANSPORTS;
		     transport++) {
			(void)snprintf(
				body, sizeof(body),
				"{\"messages\":[{\"role\":\"user\",\"content\":\"usage\"}],\"seed\":%u,"
				"\"max_tokens\":%u,\"reasoning_effort\":\"%s\",\"stream\":%s,"
				"\"stream_options\":{\"include_usage\":true}%s}",
				cases[index].script, cases[index].limit,
				cases[index].effort,
				transport == 0 ? "false" : "true",
				cases[index].tools ?
					",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"todo_write\","
					"\"parameters\":{}}}]" :
					"");
			(void)exchange(chat(request, body), response);
			const struct json_value usage = reply_usage(response);
			const uint64_t generated =
				live_integer(usage, "completion_tokens");
			expect(live_integer(
				       live_member(usage,
						   "completion_tokens_details"),
				       "reasoning_tokens") ==
				       cases[index].reasoning,
			       "reasoning usage counts token events, including its closing delimiter");
			if (transport == 0) {
				whole_generated = generated;
			} else {
				expect(generated == whole_generated,
				       "whole and SSE preserve the same completion token count");
			}
			if (cases[index].limit == REASONING_BUDGET_TOKENS) {
				expect(generated == REASONING_BUDGET_TOKENS &&
					       strstr(response,
						      "\"finish_reason\":\"length\"") !=
						       NULL,
				       "a budget spent entirely in reasoning is counted and reported as length");
			}
		}
	}
}

/* exchange, with what the server writes to stderr meanwhile looked through for line: the server is a thread of this
 * process, and writes a failed request's cause before it answers. */
static bool exchange_logs(const char *request, char *response, const char *line)
{
	char log[LOG_CAPACITY] = "";
	FILE *const file = tmpfile();
	const int saved_stderr = dup(STDERR_FILENO);
	const bool redirected = file != NULL && saved_stderr >= 0 &&
				dup2(fileno(file), STDERR_FILENO) >= 0;
	(void)exchange(request, response);
	expect(redirected && dup2(saved_stderr, STDERR_FILENO) >= 0 &&
		       close(saved_stderr) == 0,
	       "stderr restored");
	if (file != NULL) {
		const bool is_rewound = fseek(file, 0, SEEK_SET) == 0;
		log[is_rewound ? fread(log, 1, sizeof(log) - 1u, file) : 0] =
			'\0';
		const int closed = fclose(file);
		expect(is_rewound && closed == 0,
		       "the log is read and closes");
	}
	return strstr(log, line) != NULL;
}

/* Answers held to a response_format, whole and streamed, over Chat and Responses: what a script says before its object
 * comes as white space, reasoning is not held to it, a script that is no JSON ends with an error of its own, and the
 * server goes on. */
static void test_json_answers(void)
{
	static const struct {
		const char *format, *effort, *text;
		uint32_t script;
	} cases[] = {
		{ "{\"type\":\"json_object\"}", "none",
		  "\\t\\t\\t{\\\"a\\\":1}\"", SCRIPT_JSON },
		{ "{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"n\",\"strict\":true,"
		  "\"schema\":{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},"
		  "\"required\":[\"a\"],\"additionalProperties\":false}}}",
		  "none", "\\t\\t\\t{\\\"a\\\":1}\"", SCRIPT_JSON },
		{ "{\"type\":\"json_object\"}", "high", "{}",
		  SCRIPT_THINKING_JSON },
		{ "{\"type\":\"json_object\"}", "none", CHAT_FORMAT_UNMET_CODE,
		  SCRIPT_LONG },
		{ "{\"type\":\"text\"}", "none", "Hi", SCRIPT_HI }
	};
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		body[RESPONSES_BODY_CAPACITY];
	context_text = "answers held to a response_format";
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		(void)snprintf(
			body, sizeof(body),
			"{\"messages\":[{\"role\":\"user\",\"content\":\"give\"}],\"seed\":%u,"
			"\"reasoning_effort\":\"%s\",\"response_format\":%s}",
			cases[index].script, cases[index].effort,
			cases[index].format);
		(void)exchange(chat(request, body), response);
		expect(strstr(response, cases[index].text) != NULL &&
			       (strncmp(response, "HTTP/1.1 200 ",
					strlen("HTTP/1.1 200 ")) == 0) ==
				       (cases[index].script != SCRIPT_LONG),
		       cases[index].text);
	}
	(void)snprintf(
		body, sizeof(body),
		"{\"messages\":[{\"role\":\"user\",\"content\":\"give\"}],\"seed\":%u,\"stream\":true,"
		"\"response_format\":{\"type\":\"json_object\"}}",
		(uint32_t)SCRIPT_LONG);
	const bool is_logged = exchange_logs(chat(request, body), response,
					     ": a request failed: ");
	expect(strstr(response, "\"code\":\"" CHAT_FORMAT_UNMET_CODE "\"") !=
		       NULL,
	       "a stream that is no JSON ends with the error's event");
	expect(is_logged,
	       "the server's log has a failed request in every build");
	static const char *const formats[] = {
		"{\"type\":\"json_object\"}",
		"{\"type\":\"json_schema\",\"name\":\"n\",\"schema\":{\"type\":\"object\"}}"
	};
	for (size_t index = 0; index < sizeof(formats) / sizeof(formats[0]);
	     index++) {
		(void)snprintf(
			body, sizeof(body),
			"{\"input\":\"give\",\"seed\":%u,\"text\":{\"format\":%s}}",
			(uint32_t)SCRIPT_JSON, formats[index]);
		(void)snprintf(
			request, sizeof(request),
			"POST /v1/responses HTTP/1.1\r\nHost: x\r\nContent-Length: %zu\r\n\r\n%s",
			strlen(body), body);
		(void)exchange(request, response);
		expect(strstr(response, "\\t\\t\\t{\\\"a\\\":1}") != NULL,
		       "Responses holds text.format too");
	}
	(void)exchange("GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n",
		       response);
	const struct json_value global =
		live_member(live_document(response), "global");
	expect(live_integer(global, "constraint_redraws") != 0 &&
		       live_integer(global, "constraint_reruns") == 0,
	       "the statistics count the tokens drawn again");
}

/* The synthetic format's two calls streamed: the engine given its prompt of the messages and the tools, each call
 * once, in order, with its arguments; the tool_calls finish, the exact usage, then DONE. */
static void test_synthetic_calls(const struct text_tokenizer *tokenizer)
{
	static const char messages[] =
		"[{\"role\":\"user\",\"content\":\"hi\"}]";
	static const char tools[] =
		"[{\"type\":\"function\",\"function\":{\"name\":\"list_agents\",\"parameters\":{}}},"
		"{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{}}}]";
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		body[REQUEST_CAPACITY];
	static char prompt[REQUEST_CAPACITY];
	static uint32_t ids[REQUEST_CAPACITY];
	const struct model_prompt_options options = {
		.reasoning_effort = SYNTHETIC_HIGHEST_EFFORT,
		.drops_thinking = true
	};
	size_t prompt_bytes = 0;
	uint32_t prompt_tokens = 0;
	context_text = "the synthetic format's calls streamed";
	expect(synthetic_render(messages, strlen(messages), tools,
				strlen(tools), &options, prompt, sizeof(prompt),
				&prompt_bytes) == STATUS_OK &&
		       tokenizer_encode(tokenizer, prompt, prompt_bytes, ids,
					REQUEST_CAPACITY,
					&prompt_tokens) == STATUS_OK,
	       "the tool prompt's token count");
	(void)snprintf(
		body, sizeof(body),
		"{\"messages\":%s,\"tools\":%s,\"seed\":%u,\"stream\":true,"
		"\"stream_options\":{\"include_usage\":true}}",
		messages, tools, (unsigned)SCRIPT_CALLS);
	(void)exchange(chat(request, body), response);
	bool prompt_matches = prompt_tokens > 0;
	for (uint32_t index = 0; index < prompt_tokens; index++) {
		prompt_matches = prompt_matches &&
				 test_serving_state()[index] ==
					 (unsigned char)ids[index];
	}
	expect(prompt_matches,
	       "the engine is given the synthetic format's prompt of the messages and the tools");
	const char *const first =
		strstr(response, "\"delta\":{\"tool_calls\":[{\"index\":0,");
	const char *const second =
		strstr(response, "\"delta\":{\"tool_calls\":[{\"index\":1,");
	const char *const finish =
		strstr(response, "\"finish_reason\":\"tool_calls\"");
	char usage[REQUEST_CAPACITY];
	(void)snprintf(
		usage, sizeof(usage),
		"\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%zu,\"total_tokens\":%zu,",
		prompt_tokens, strlen(CALL_SCRIPT),
		prompt_tokens + strlen(CALL_SCRIPT));
	const char *const counted = strstr(response, usage);
	const char *const done = strstr(response, "data: [DONE]\n\n");
	expect(strstr(response, "text/event-stream") != NULL && first != NULL &&
		       second != NULL && first < second &&
		       strstr(first + 1,
			      "\"delta\":{\"tool_calls\":[{\"index\":0,") ==
			       NULL &&
		       strstr(second + 1,
			      "\"delta\":{\"tool_calls\":[{\"index\":1,") ==
			       NULL &&
		       strstr(response,
			      "\"name\":\"list_agents\",\"arguments\":\"{}\"") !=
			       NULL &&
		       strstr(response,
			      "\"name\":\"lookup\",\"arguments\":\"{}\"") !=
			       NULL &&
		       strstr(response, TEST_SYNTHETIC_CALL_BEGIN) == NULL,
	       "two calls once, in order, with empty arguments");
	expect(second != NULL && finish != NULL && counted != NULL &&
		       done != NULL && second < finish && finish < counted &&
		       counted < done &&
		       done[strlen("data: [DONE]\n\n")] == '\0',
	       "tool_calls finish, exact usage, then DONE");
}

/* Both API routes submit exactly the same prompt and native output script to the host engine. */
static void test_responses(const struct text_tokenizer *tokenizer)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		body[RESPONSES_BODY_CAPACITY];
	static char prompt[REQUEST_CAPACITY];
	static uint32_t ids[REQUEST_CAPACITY];
	static const char messages[] =
		"[{\"role\":\"system\",\"content\":\"Be concise\"},"
		"{\"role\":\"user\",\"content\":\"hi\"}]";
	const struct model_prompt_options options = {
		.reasoning_effort = SYNTHETIC_HIGHEST_EFFORT,
		.drops_thinking = true
	};
	size_t bytes = 0;
	uint32_t count = 0;
	expect(synthetic_render(messages, strlen(messages), NULL, 0, &options,
				prompt, sizeof(prompt), &bytes) == STATUS_OK &&
		       tokenizer_encode(tokenizer, prompt, bytes, ids,
					REQUEST_CAPACITY, &count) == STATUS_OK,
	       "Responses equivalent Chat tokens");
	context_text = "stateless Responses shares the Chat generation path";
	static const char basic[] =
		"{\"instructions\":\"Be concise\",\"input\":\"hi\",\"store\":false,\"seed\":0,"
		"\"prompt_cache_key\":\"responses-session\",\"safety_identifier\":\"safety\"}";
	(void)snprintf(
		request, sizeof(request),
		"POST /v1/responses HTTP/1.1\r\nHost: x\r\nx-session-id: header-s"
		"ession\r\n"
		"Content-Length: %zu\r\n\r\n%s",
		strlen(basic), basic);
	(void)exchange(request, response);
	const struct json_value first = live_document(response);
	expect(live_string(first, "object", "response") &&
		       live_string(first, "status", "completed") &&
		       strstr(response, "\"text\":\"Hi\"") != NULL,
	       "native Responses whole object");
	expect(live_string(first, "instructions", "Be concise") &&
		       live_string(first, "tool_choice", "auto") &&
		       live_member(first, "tools").text != NULL &&
		       live_member(first, "metadata").text != NULL &&
		       live_member(first, "temperature").text != NULL &&
		       live_member(first, "top_p").text != NULL,
	       "required response envelope fields present");
	const struct json_value usage = live_member(first, "usage");
	expect(live_integer(usage, "input_tokens") == count &&
		       live_integer(usage, "output_tokens") ==
			       strlen("Hi") + 1u,
	       "native input/output token usage");
	bool equal = true;
	for (uint32_t index = 0; index < count; index++) {
		equal = equal && test_serving_state()[index] ==
					 (unsigned char)ids[index];
	}
	expect(equal, "engine consumed equivalent Chat token vector");
	(void)snprintf(
		body, sizeof(body),
		"{\"messages\":%s,\"seed\":0,\"prompt_cache_key\":\"responses-session\","
		"\"safety_identifier\":\"safety\"}",
		messages);
	(void)snprintf(
		request, sizeof(request),
		"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nx-session-id: h"
		"eader-session\r\n"
		"Content-Length: %zu\r\n\r\n%s",
		strlen(body), body);
	(void)exchange(request, response);
	expect(live_integer(live_member(live_member(live_document(response),
						    "usage"),
					"prompt_tokens_details"),
			    "cached_tokens") != 0 &&
		       strstr(response, "\"content\":\"Hi\"") != NULL,
	       "same namespace and content continues across Chat and Responses");
	static const char streamed[] =
		"{\"input\":\"hi\",\"seed\":0,\"stream\":true,\"store\":false,"
		"\"prompt_cache_key\":\"another\",\"stream_options\":{\"include_obfuscation\":false}}";
	(void)snprintf(
		request, sizeof(request),
		"POST /v1/responses HTTP/1.1\r\nHost: x\r\nContent-Length: %zu\r\n\r\n%s",
		strlen(streamed), streamed);
	(void)exchange(request, response);
	expect(strstr(response, "event: response.created\n") != NULL &&
		       strstr(response,
			      "event: response.output_text.delta\n") != NULL &&
		       strstr(response, "event: response.completed\n") !=
			       NULL &&
		       strstr(response, "[DONE]") == NULL &&
		       strstr(response, "\"cached_tokens\":0") != NULL,
	       "native SSE and isolated new namespace");
	(void)snprintf(
		body, sizeof(body),
		"{\"input\":[{\"role\":\"user\",\"content\":\"call tools\"}],\"stream\":true,"
		"\"seed\":%u,\"tools\":[{\"type\":\"function\",\"name\":\"list_agents\",\"parameters\":{},"
		"\"strict\":false}],"
		"\"store\":false}",
		(unsigned)SCRIPT_CALLS);
	(void)snprintf(
		request, sizeof(request),
		"POST /v1/responses HTTP/1.1\r\nHost: x\r\nContent-Length: %zu\r\n\r\n%s",
		strlen(body), body);
	(void)exchange(request, response);
	expect(strstr(response,
		      "event: response.function_call_arguments.delta\n") !=
			       NULL &&
		       strstr(response, "\"name\":\"list_agents\"") != NULL &&
		       strstr(response, "\"type\":\"function_call\"") != NULL &&
		       strstr(response, "event: response.completed\n") !=
			       NULL &&
		       strstr(response, TEST_SYNTHETIC_CALL_BEGIN) == NULL,
	       "native Responses function call events from real decoder");
	static const char durable[] =
		"{\"input\":\"hi\",\"previous_response_id\":\"resp_old\"}";
	(void)snprintf(
		request, sizeof(request),
		"POST /v1/responses HTTP/1.1\r\nHost: x\r\nContent-Length: %zu\r\n\r\n%s",
		strlen(durable), durable);
	(void)exchange(request, response);
	expect(strncmp(response, "HTTP/1.1 400 ", strlen("HTTP/1.1 400 ")) ==
			       0 &&
		       strstr(response, "\"param\":\"previous_response_id\"") !=
			       NULL,
	       "durable chain clearly refused over HTTP");
	(void)exchange("GET /v1/responses HTTP/1.1\r\nHost: x\r\n\r\n",
		       response);
	expect(strncmp(response, "HTTP/1.1 405 ", strlen("HTTP/1.1 405 ")) ==
			       0 &&
		       strstr(response, "Allow: POST\r\n") != NULL,
	       "Responses route method");
	(void)exchange("POST /v1/responses HTTP/1.1\r\nHost: x\r\n\r\n",
		       response);
	expect(strncmp(response, "HTTP/1.1 411 ", strlen("HTTP/1.1 411 ")) == 0,
	       "Responses requires bounded body length");
}

/* Each 100 Continue proves accept(), rather than just a place in the kernel's listening backlog. */
static void test_connection_limit(uint32_t queue_depth, uint32_t active_slots)
{
	static const char head[] =
		"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
		"Expect: 100-continue\r\nContent-Length: 1\r\n\r\n";
	static const char continuation[] = "HTTP/1.1 100 Continue\r\n\r\n";
	char response[sizeof(continuation)];
	/* the most this test asks for: the fixture's room of slots and the deepest queue */
	int clients[SERVER_CONNECTION_FACTOR *
			    (TEST_SERVING_SLOT_ROOM + SERVER_MOST_WAITING) +
		    SERVER_CONNECTION_HEADROOM];
	const uint32_t limit =
		SERVER_CONNECTION_FACTOR * (active_slots + queue_depth) +
		SERVER_CONNECTION_HEADROOM;
	uint32_t count = 0;
	bool all_continued = true;
	context_text =
		"connections fill the configured poller limit, including beyond the old sixteen";
	for (uint32_t index = 0; index < limit && all_continued; index++) {
		const int descriptor = connected();
		clients[count++] = descriptor;
		sent(descriptor, head);
		const ssize_t bytes = descriptor >= 0 ?
					      recv(descriptor, response,
						   sizeof(continuation) - 1u,
						   MSG_WAITALL) :
					      -1;
		all_continued = bytes == (ssize_t)(sizeof(continuation) - 1u) &&
				memcmp(response, continuation,
				       sizeof(continuation) - 1u) == 0;
		expect(all_continued,
		       "every connection through the configured limit receives 100 Continue");
	}
	if (all_continued && count == limit) {
		const int extra = connected();
		sent(extra, head);
		pause_for(SETTLE_NANOSECONDS);
		expect(nothing_received(extra),
		       "one beyond the limit waits in the listener backlog");
		expect(close(clients[0]) == 0, "one poller place freed");
		clients[0] = -1;
		const ssize_t bytes = extra >= 0 ?
					      recv(extra, response,
						   sizeof(continuation) - 1u,
						   MSG_WAITALL) :
					      -1;
		expect(bytes == (ssize_t)(sizeof(continuation) - 1u) &&
			       memcmp(response, continuation,
				      sizeof(continuation) - 1u) == 0,
		       "the pending connection enters when one place is freed");
		expect(extra < 0 || close(extra) == 0,
		       "extra connection closed");
	}
	for (uint32_t index = 0; index < count; index++) {
		expect(clients[index] < 0 || close(clients[index]) == 0,
		       "poller test connection closed");
	}
	pause_for(SETTLE_NANOSECONDS);
	(void)printf(
		"poller connection test: slots=%u queue_depth=%u limit=%u\n",
		active_slots, queue_depth, limit);
}

static void test_queue_and_leaving(uint32_t queue_depth, uint32_t active_slots)
{
	static char response[QUEUE_RESPONSE_CAPACITY],
		request[REQUEST_CAPACITY];
	int clients[QUEUED_CLIENTS];
	const uint32_t client_count = queue_depth + active_slots;
	context_text = "the queue full";
	test_serving_set_step_delay(SLOW_STEP_NANOSECONDS);
	(void)chat(
		request,
		"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"seed\":3,\"stream\":true}");
	const char *const head_end = strstr(request, "\r\n\r\n");
	const size_t head_bytes =
		head_end != NULL ?
			(size_t)(head_end - request) + strlen("\r\n\r\n") :
			0;
	for (uint32_t client = 0; client + 1u < client_count; client++) {
		clients[client] = connected();
		sent(clients[client], request);
	}
	pause_for(SETTLE_NANOSECONDS);
	const int late =
		connected(); /* a head taken while the queue has a place */
	sent_bytes(late, request, head_bytes);
	pause_for(SETTLE_NANOSECONDS);
	expect(head_end != NULL && nothing_received(late),
	       "a head while the queue has a place: no answer yet");
	clients[client_count - 1u] = connected(); /* the queue's last place */
	sent(clients[client_count - 1u], request);
	pause_for(SETTLE_NANOSECONDS);
	(void)exchange_capacity(
		"GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n", response,
		sizeof(response));
	const struct json_value statistics = live_document(response);
	const struct json_value global = live_member(statistics, "global");
	expect(live_integer(global, "concurrent_requests") == client_count &&
		       live_integer(global, "queued_requests") == queue_depth &&
		       live_integer(global, "queue_depth") == queue_depth &&
		       live_integer(global, "slots_busy") == active_slots,
	       "configured queue fills exactly and counts active slots separately");
	const struct json_value concurrent =
		live_member(statistics, "requests");
	struct json_value live_request = { 0 };
	uint32_t concurrent_count = 0;
	for (size_t cursor = concurrent.begin;
	     json_next(concurrent, &cursor, NULL, &live_request);) {
		live_request_checked(live_request, false);
		concurrent_count++;
	}
	expect(concurrent_count == client_count,
	       "one complete metric record per concurrent request, including beyond 24");
	struct byte_buffer table = { 0 };
	static const uint32_t widths[] = { LIVE_STATS_DEFAULT_COLUMNS,
					   QUEUE_TABLE_WIDE_COLUMNS };
	for (size_t width = 0; width < sizeof(widths) / sizeof(widths[0]);
	     width++) {
		expect(live_stats_table_entry(
			       statistics.text + statistics.begin,
			       statistics.end - statistics.begin, widths[width],
			       false, &table) == STATUS_OK,
		       "full configured queue renders as a table");
		uint32_t lines = 0;
		for (size_t byte = 0; byte < table.count; byte++) {
			lines += table.bytes[byte] == '\n' ? 1u : 0u;
		}
		expect(lines == client_count + LIVE_TABLE_HEADINGS,
		       "table retains every active and waiting row");
		char expected[REQUEST_CAPACITY];
		(void)snprintf(expected, sizeof(expected), "%s%u/%u",
			       width == 0 ? "q=" : "queued=", queue_depth,
			       queue_depth);
		expect(memmem(table.bytes, table.count, expected,
			      strlen(expected)) != NULL,
		       "table shows full configured depth at both widths");
	}
	byte_buffer_free(&table);
	(void)exchange("GET /health HTTP/1.1\r\nHost: x\r\n\r\n", response);
	expect(strncmp(response, "HTTP/1.1 200 ", strlen("HTTP/1.1 200 ")) == 0,
	       "health fits beside a full queue");
	(void)exchange("GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n", response);
	expect(strncmp(response, "HTTP/1.1 200 ", strlen("HTTP/1.1 200 ")) == 0,
	       "models fits beside a full queue");
	const int early = connected();
	sent_bytes(early, request,
		   head_bytes); /* a head alone: its body never comes */
	(void)received(early, response, RESPONSE_CAPACITY);
	expect(strncmp(response, "HTTP/1.1 503 ", strlen("HTTP/1.1 503 ")) ==
			       0 &&
		       strstr(response, "Retry-After: ") != NULL,
	       "a head while the queue is full: 503 before any body");
	sent(late, request + head_bytes);
	(void)received(late, response, RESPONSE_CAPACITY);
	expect(strncmp(response, "HTTP/1.1 503 ", strlen("HTTP/1.1 503 ")) ==
			       0 &&
		       strstr(response, "Retry-After: ") != NULL,
	       "the body of the head taken before: 503 once it is read");
	for (uint32_t client = 0; client < client_count; client++) {
		expect(clients[client] < 0 || close(clients[client]) == 0,
		       "closed");
	}
	expect(late < 0 || close(late) == 0, "closed");
	expect(early < 0 || close(early) == 0, "closed");
	context_text = "a client that leaves mid-stream";
	test_serving_set_step_delay(LEAVING_STEP_NANOSECONDS);
	const int leaving = connected();
	sent(leaving, request);
	expect(leaving >= 0 &&
		       recv(leaving, response, RESPONSE_CAPACITY - 1u, 0) > 0,
	       "the stream begins");
	expect(leaving < 0 || close(leaving) == 0, "closed");
	pause_for(SETTLE_NANOSECONDS);
	const uint64_t steps = test_serving_step_count();
	pause_for(SETTLE_NANOSECONDS);
	expect(test_serving_step_count() == steps, "its generation stopped");
	test_serving_set_step_delay(0);
	if (active_slots == 1) {
		(void)exchange(
			chat(request,
			     "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"seed\":0}"),
			response);
		expect(strstr(response, "\"content\":\"Hi\"") != NULL,
		       "the next request is served");
	} else {
		/* The scripted fixture chooses one block-wide script from slot 0; another slot cannot promise Hi. */
		const uint64_t before = test_serving_step_count();
		(void)exchange(
			chat(request,
			     "{\"messages\":[{\"role\":\"user\",\"content\":\"queue recovery\"}],"
			     "\"seed\":0,\"max_tokens\":1}"),
			response);
		const struct json_value reply = live_document(response);
		expect(live_integer(live_member(reply, "usage"),
				    "completion_tokens") == 1 &&
			       (strstr(response,
				       "\"finish_reason\":\"length\"") !=
					NULL ||
				strstr(response,
				       "\"finish_reason\":\"stop\"") != NULL) &&
			       test_serving_step_count() > before,
		       "a bounded next request executes and completes with exact usage after cancellation");
		static char stats[STATS_RESPONSE_CAPACITY];
		const size_t stats_bytes = exchange_capacity(
			"GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n",
			stats, sizeof(stats));
		expect(response_whole(stats, stats_bytes),
		       "the statistics response read whole");
		(void)printf(
			"statistics document: %u slots, %zu bytes (head included)\n",
			active_slots, stats_bytes);
		const struct json_value settled =
			live_member(live_document(stats), "global");
		expect(live_integer(settled, "queued_requests") == 0 &&
			       live_integer(settled, "slots_busy") == 0,
		       "all queued and active work is retired after recovery");
	}
}

/* A server of these options on the engine of the fixture, in a thread of its own. */
static bool server_started(struct running_server *running,
			   struct server_options *options)
{
	port = server_opened(options, &running->server);
	expect(port != 0 && pipe(running->stop) == 0,
	       "a server and its stop pipe");
	return port != 0 && pthread_create(&running->thread, NULL, server_main,
					   running) == 0;
}

static void server_stopped(struct running_server *running)
{
	expect(write(running->stop[1], "", 1) == 1 &&
		       pthread_join(running->thread, NULL) == 0 &&
		       running->status == STATUS_OK,
	       "the server stops on its pipe");
	expect(close(running->stop[0]) == 0 && close(running->stop[1]) == 0,
	       "the pipe closed");
	server_close(running->server);
}

/* Both API routes accept default stochastic settings and ordinary overrides. */
static void test_sampling_requests(const struct text_tokenizer *tokenizer)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		body[RESPONSES_BODY_CAPACITY];
	static const char *const routes[] = { "/v1/chat/completions",
					      "/v1/responses" };
	static const char *const inputs[] = {
		"\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]",
		"\"input\":\"hi\""
	};
	static const char *const settings[] = {
		"", ",\"temperature\":0,\"top_p\":1,\"seed\":0",
		",\"temperature\":1,\"top_p\":0.7,\"seed\":4294967295"
	};
	context_text = "HTTP sampling defaults and overrides";
	struct inference_engine *engine = NULL;
	expect(test_serving_open(CONTEXT, scripts, SCRIPTS, &engine) ==
		       STATUS_OK,
	       "the sampling engine opens");
	if (engine == NULL) {
		test_serving_close();
		return;
	}
	struct running_server running = { .engine = engine,
					  .tokenizer = tokenizer };
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = 1,
			      .temperature = 1.0f,
			      .top_p = 1.0f,
			      .is_seeded = true }
	};
	if (server_started(&running, &options)) {
		for (size_t route = 0;
		     route < sizeof(routes) / sizeof(routes[0]); route++) {
			for (size_t setting = 0;
			     setting < sizeof(settings) / sizeof(settings[0]);
			     setting++) {
				(void)snprintf(body, sizeof(body), "{%s%s}",
					       inputs[route],
					       settings[setting]);
				(void)snprintf(
					request, sizeof(request),
					"POST %s HTTP/1.1\r\nHost: x\r\nContent-Length: %zu\r\n\r\n%s",
					routes[route], strlen(body), body);
				const uint64_t steps_before =
					test_serving_step_count();
				(void)exchange(request, response);
				expect(strncmp(response, "HTTP/1.1 200 ",
					       strlen("HTTP/1.1 200 ")) == 0 &&
					       test_serving_step_count() >
						       steps_before,
				       "default, greedy and stochastic requests complete model work");
			}
		}
		server_stopped(&running);
	}
	test_serving_close();
}

/* The poller's timer must run with no printer and no observing connection, including while every slot is idle. */
static void test_metrics_without_printer(const struct text_tokenizer *tokenizer)
{
	struct inference_engine *engine = NULL;
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY];
	context_text = "windowed session metrics without a printer";
	expect(test_serving_open(CONTEXT, scripts, SCRIPTS, &engine) ==
		       STATUS_OK,
	       "metrics fixture opens");
	if (engine == NULL) {
		return;
	}
	struct engine_card_stats card = { 0 };
	expect(test_host_memory_backend.card_describe(0, &card.description) ==
			       STATUS_OK &&
		       engine_stats_cards(engine, &card, 1) == STATUS_OK,
	       "one host-fixture card is observable");
	struct running_server running = { .engine = engine,
					  .tokenizer = tokenizer };
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = UINT32_MAX,
			      .top_p = 1.0f,
			      .is_seeded = true }
	};
	if (server_started(&running, &options)) {
		test_serving_set_step_delay(SLOW_STEP_NANOSECONDS);
		(void)exchange(
			chat(request,
			     "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"seed\":2,\"stop\":\"l\"}"),
			response);
		const int client = connected();
		sent(client,
		     chat(request,
			  "{\"messages\":[{\"role\":\"user\",\"content\":\"metrics\"}],"
			  "\"seed\":3,\"stream\":true}"));
		pause_for(METRICS_SAMPLE_WAIT_NS);
		for (uint32_t observer = 0; observer < METRICS_MIN_SAMPLES;
		     observer++) {
			(void)exchange(
				"GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n",
				response);
			const struct json_value document =
				live_document(response);
			const struct json_value global =
				live_member(document, "global");
			expect(live_integer(document, "version") ==
					       LIVE_SCHEMA_VERSION &&
				       live_real(
					       global,
					       "decode_tokens_per_second_10s") >
					       0 &&
				       live_real(
					       global,
					       "prefill_tokens_per_second_10s") >
					       0 &&
				       live_real(
					       global,
					       "decode_tokens_per_second_interval") ==
					       live_real(
						       global,
						       "decode_tokens_per_second_10s"),
			       "independent reads retain nonzero window rates with printing disabled");
			const struct json_value cards =
				live_member(document, "cards");
			const struct json_value sessions =
				live_member(document, "sessions");
			struct json_value card_value = { 0 }, session = { 0 };
			size_t card_cursor = cards.begin,
			       session_cursor = sessions.begin;
			expect(json_next(cards, &card_cursor, NULL,
					 &card_value) &&
				       live_real(card_value,
						 "busy_percent_10s") > 0 &&
				       live_real(card_value,
						 "busy_percent_10s") <=
					       METRICS_BUSY_PERCENT_MAX,
			       "card busy window advances from owned work rather than printer refreshes");
			expect(json_next(sessions, &session_cursor, NULL,
					 &session) &&
				       live_string(session, "state",
						   "decode") &&
				       live_integer(session,
						    "context_capacity") ==
					       CONTEXT &&
				       live_integer(session, "position") > 0 &&
				       live_string(session, "user", "-"),
			       "busy session exposes its phase, owner and held context");
			const struct json_value current =
				live_member(session, "current_request");
			expect(live_real(live_member(current, "prompt"),
					 "prefill_tokens_per_second") > 0 &&
				       live_real(live_member(current, "decode"),
						 "tokens_per_second_10s") > 0 &&
				       live_real(
					       live_member(current, "decode"),
					       "tokens_per_second_since_first") >
					       0,
			       "current session includes prefill average and live/average decode");
		}
		expect(client < 0 || close(client) == 0,
		       "metrics stream disconnects");
		pause_for(METRICS_SAMPLE_WAIT_NS);
		(void)exchange(
			"GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n",
			response);
		const struct json_value document = live_document(response);
		const struct json_value sessions =
			live_member(document, "sessions");
		struct json_value session = { 0 };
		size_t cursor = sessions.begin;
		expect(json_next(sessions, &cursor, NULL, &session) &&
			       live_string(session, "state", "idle") &&
			       live_real(session, "idle_seconds") > 0 &&
			       live_string(session, "user", "-"),
		       "idle slot remains visible with its last owner and idle duration");
		const struct json_value last =
			live_member(session, "last_request");
		expect(live_integer(live_member(last, "prompt"),
				    "rendered_tokens") > 0 &&
			       live_real(live_member(last, "prompt"),
					 "time_to_first_token_ms") > 0 &&
			       live_integer(live_member(last, "decode"),
					    "generated_tokens") > 0 &&
			       live_string(live_member(last, "output"),
					   "finish_reason", "cancelled"),
		       "idle slot retains its own complete last-request summary");
		const struct json_value ended = live_member(document, "global");
		expect(live_integer(ended, "served_requests") == 1 &&
			       live_integer(ended, "cancelled_requests") == 1,
		       "of an answer its stop string ended and a client that left, one is served, one cancelled");
		expect(write(running.stop[1], "", 1) == 1 &&
			       pthread_join(running.thread, NULL) == 0 &&
			       running.status == STATUS_OK,
		       "unprinted sampler fixture joins");
		expect(running.server->live_sampler.count >=
				       METRICS_MIN_SAMPLES &&
			       running.server->live_sampler.next_sample_ns %
					       LIVE_SAMPLE_PERIOD_NS ==
				       0,
		       "poll deadline sampled while unobserved and idle, without another thread");
		expect(close(running.stop[0]) == 0 &&
			       close(running.stop[1]) == 0,
		       "sampler stop pipe closes");
		server_close(running.server);
	}
	test_serving_set_step_delay(0);
	test_serving_close();
}

static void test_configured_queues(const struct text_tokenizer *tokenizer)
{
	static const uint32_t depths[] = { 1, 0, SERVER_MOST_WAITING };
	struct inference_engine *engine = NULL;
	test_serving_set_engine(TEST_SERVING_MOST_SLOTS, 1, TEST_SERVING_ROWS,
				0);
	if (test_serving_open(CONTEXT, scripts, SCRIPTS, &engine) !=
	    STATUS_OK) {
		expect(false, "four-slot queue engine opens");
		test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
		return;
	}
	for (size_t index = 0; index < sizeof(depths) / sizeof(depths[0]);
	     index++) {
		struct running_server running = { .engine = engine,
						  .tokenizer = tokenizer };
		struct server_options options = {
			.bind_address = SERVER_DEFAULT_ADDRESS,
			.queue_depth = depths[index],
			.defaults = { .format = &test_synthetic_prompt_format,
				      .max_tokens = UINT32_MAX,
				      .top_p = 1.0f,
				      .is_seeded = true }
		};
		const uint32_t depth = depths[index] != 0 ?
					       depths[index] :
					       SERVER_DEFAULT_QUEUE_DEPTH;
		if (server_started(&running, &options)) {
			test_connection_limit(depth, TEST_SERVING_MOST_SLOTS);
			test_queue_and_leaving(depth, TEST_SERVING_MOST_SLOTS);
			server_stopped(&running);
		}
	}
	test_serving_close();
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
}

/* Nobody waits at a server whose run is over, however long its owner takes to give the cards back. */
static bool connection_refused(void)
{
	struct sockaddr_in address = { .sin_family = AF_INET,
				       .sin_port = htons((uint16_t)port) };
	const int descriptor = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
	const bool is_refused =
		descriptor >= 0 &&
		inet_pton(AF_INET, SERVER_DEFAULT_ADDRESS, &address.sin_addr) ==
			1 &&
		connect(descriptor, (const struct sockaddr *)&address,
			sizeof(address)) != 0 &&
		errno == ECONNREFUSED;
	expect(descriptor < 0 || close(descriptor) == 0, "closed");
	return is_refused;
}

/* The server's own end, waited for so long; false: it still runs, and its stop pipe ends it. */
static bool server_left(struct running_server *running, time_t seconds)
{
	struct timespec until = { 0 };
	bool left = clock_gettime(CLOCK_REALTIME, &until) == 0;
	until.tv_sec += seconds;
	left = left && pthread_timedjoin_np(running->thread, NULL, &until) == 0;
	expect(left || (write(running->stop[1], "", 1) == 1 &&
			pthread_join(running->thread, NULL) == 0),
	       "the server ends");
	expect(connection_refused(), "no connection behind the run's end");
	expect(close(running->stop[0]) == 0 && close(running->stop[1]) == 0,
	       "the pipe closed");
	server_close(running->server);
	return left;
}

enum open_client {
	CLIENT_STREAM,
	CLIENT_WHOLE,
	CLIENT_WAITING, /* the two before it hold the slots */
	CLIENT_UPLOADING,
	CLIENT_SILENT, /* connected, no byte sent */
	OPEN_CLIENTS
};
/* test_stop_told's besides */
enum late_client {
	CLIENT_HALF_HEAD = OPEN_CLIENTS,
	CLIENT_RENDERED,
	CLIENT_UNREAD,
	CLIENT_NOT_TAKEN,
	STOP_CLIENTS
};
static const char whole_body[] =
	"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"seed\":3}";
static const char stream_body[] =
	"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"seed\":3,\"stream\":true}";

/* A request in each state an open one can be in: a stream and a whole answer that generate, one that waits, one whose
 * body is short of a byte, and a connection that sent nothing. */
static void open_requests_sent(int *clients, const char *stream)
{
	static char request[REQUEST_CAPACITY];
	for (uint32_t client = 0; client < OPEN_CLIENTS; client++) {
		clients[client] = connected();
		if (client == CLIENT_STREAM)
			(void)snprintf(request, sizeof(request), "%s", stream);
		else
			(void)chat(request, whole_body);
		sent_bytes(clients[client], request,
			   client == CLIENT_SILENT    ? 0 :
			   client == CLIENT_UPLOADING ? strlen(request) - 1u :
							strlen(request));
		pause_for(SETTLE_NANOSECONDS);
	}
}

/* A step that fails (a card, a driver, a disk) fails the engine for good: each open answer ends with its error, a
 * request that waits or is still being read gets a 500, and the server then ends by itself with the failure, for what
 * restarts it. It used to stay up and refuse every request until a person came. With is_stopped the server answers on
 * behind them (failed_linger_seconds), so that what is asked then may take its time, and the stop that ends it does not
 * hide the failure. */
static void engine_failure_run(const struct text_tokenizer *tokenizer,
			       bool is_stopped)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY];
	context_text = is_stopped ? "a step that fails, then a stop" :
				    "a step that fails";
	struct inference_engine *engine = NULL;
	test_serving_set_engine(CLIENT_WAITING, 1, TEST_SERVING_ROWS, 0);
	const bool is_open = test_serving_open(CONTEXT, scripts, SCRIPTS,
					       &engine) == STATUS_OK;
	expect(is_open, "the engine opens");
	struct running_server running = { .engine = engine,
					  .tokenizer = tokenizer };
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = UINT32_MAX,
			      .top_p = 1.0f,
			      .is_seeded = true },
		.failed_linger_seconds = is_stopped ? SERVER_WRITE_SECONDS : 0.0
	};
	if (is_open && server_started(&running, &options)) {
		int clients[OPEN_CLIENTS];
		test_serving_set_step_delay(LEAVING_STEP_NANOSECONDS);
		test_serving_set_fault_position(FAILURE_POSITION);
		open_requests_sent(clients, chat(request, stream_body));
		for (uint32_t client = 0; client < CLIENT_SILENT; client++) {
			(void)received(clients[client], response,
				       sizeof(response));
			expect(strncmp(response,
				       client == CLIENT_STREAM ?
					       "HTTP/1.1 200 " :
					       "HTTP/1.1 500 ",
				       strlen("HTTP/1.1 200 ")) == 0 &&
				       strstr(response, CHAT_ENGINE_FAILED) !=
					       NULL,
			       "every request is answered with the engine's failure");
		}
		if (is_stopped) {
			(void)exchange(
				"GET /health HTTP/1.1\r\nHost: x\r\n\r\n",
				response);
			expect(strncmp(response, "HTTP/1.1 503 ",
				       strlen("HTTP/1.1 503 ")) == 0,
			       "/health of a failed engine");
			(void)chat(request, whole_body);
			const int late = connected();
			sent_bytes(late, request,
				   strlen(request) - strlen(whole_body));
			(void)received(late, response, sizeof(response));
			expect(strncmp(response, "HTTP/1.1 500 ",
				       strlen("HTTP/1.1 500 ")) == 0 &&
				       strstr(response, CHAT_ENGINE_FAILED) !=
					       NULL,
			       "a request after the failure: refused before its body");
			expect(late < 0 || close(late) == 0, "closed");
			expect(write(running.stop[1], "", 1) == 1,
			       "the stop is asked");
		}
		expect(server_left(&running, RECEIVE_SECONDS) &&
			       running.status == STATUS_DEVICE_ERROR,
		       "the server ends, with the failure");
		for (uint32_t client = 0; client < OPEN_CLIENTS; client++)
			expect(clients[client] < 0 ||
				       close(clients[client]) == 0,
			       "closed");
		test_serving_set_step_delay(0);
	}
	test_serving_close();
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
}

static void test_engine_failure(const struct text_tokenizer *tokenizer)
{
	engine_failure_run(tokenizer, false);
	engine_failure_run(tokenizer, true);
}

static atomic_bool is_render_held, is_rendering;

/* The synthetic format's prompt, the server's thread held in it while the test says so. */
MUST_CHECK static result_status
held_render(const char *messages_json, size_t messages_byte_count,
	    const char *tools_json, size_t tools_byte_count,
	    const struct model_prompt_options *options, char *prompt_out,
	    size_t prompt_capacity, size_t *prompt_byte_count_out,
	    struct model_prompt_spans *spans_out)
{
	atomic_store(&is_rendering, true);
	while (atomic_load(&is_render_held))
		pause_for(LEAVING_STEP_NANOSECONDS);
	return test_synthetic_prompt_format.render_spans(
		messages_json, messages_byte_count, tools_json,
		tools_byte_count, options, prompt_out, prompt_capacity,
		prompt_byte_count_out, spans_out);
}

/* Beside open_requests_sent's: a head short of its end, and, as the stop comes, a prompt that is rendered with two
 * requests behind it that nobody has read, one of a connection taken before and one not taken yet. */
static void late_requests_sent(int clients[STOP_CLIENTS], int stop)
{
	static char request[REQUEST_CAPACITY];
	(void)chat(request, whole_body);
	clients[CLIENT_HALF_HEAD] = connected();
	sent_bytes(clients[CLIENT_HALF_HEAD], request, HALF_HEAD_BYTES);
	clients[CLIENT_UNREAD] = connected();
	clients[CLIENT_RENDERED] = connected();
	pause_for(SETTLE_NANOSECONDS);
	atomic_store(&is_rendering, false);
	atomic_store(&is_render_held, true);
	sent(clients[CLIENT_RENDERED], request);
	for (uint32_t turn = 0;
	     turn < RENDER_TURNS && !atomic_load(&is_rendering); turn++)
		pause_for(LEAVING_STEP_NANOSECONDS);
	expect(atomic_load(&is_rendering), "the server's thread is held");
	sent(clients[CLIENT_UNREAD], request);
	clients[CLIENT_NOT_TAKEN] = connected();
	sent(clients[CLIENT_NOT_TAKEN], request);
	expect(write(stop, "", 1) == 1, "the stop is asked");
	atomic_store(&is_render_held, false);
}

/* A stop of the server amid open requests, the stream one of each interface: it ends in an error where it is not
 * whole, the others are 503, before their connections close; the one that sent nothing just closes. */
static void test_stop_told(const struct text_tokenizer *tokenizer)
{
	static const struct stopped_stream {
		const char *name, *head, *body, *told, *whole;
	} streams[] = {
		{ "a stop amid open requests, Chat",
		  "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n",
		  stream_body, "data: {\"error\"", "[DONE]" },
		{ "a stop amid open requests, Messages",
		  "POST /v1/messages HTTP/1.1\r\nHost: x\r\n"
		  "anthropic-version: 2023-06-01\r\n",
		  "{\"model\":\"anemone\",\"max_tokens\":4000,\"stream\":true,"
		  "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
		  "\"type\":\"overloaded_error\"", "message_stop" },
		{ "a stop amid open requests, Responses",
		  "POST /v1/responses HTTP/1.1\r\nHost: x\r\n",
		  "{\"input\":\"hi\",\"stream\":true}", "response.failed",
		  "response.completed" }
	};
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY];
	struct model_prompt_format format = test_synthetic_prompt_format;
	format.render_spans = held_render;
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.anthropic_messages = true,
		.defaults = { .format = &format,
			      .max_tokens = UINT32_MAX,
			      .seed = SCRIPT_LONG,
			      .top_p = 1.0f,
			      .is_seeded = true }
	};
	for (size_t run = 0; run < sizeof(streams) / sizeof(streams[0]);
	     run++) {
		const struct stopped_stream *const stream = &streams[run];
		int clients[STOP_CLIENTS];
		struct inference_engine *engine = NULL;
		context_text = stream->name;
		test_serving_set_engine(CLIENT_WAITING, 1, TEST_SERVING_ROWS,
					0);
		const bool is_open =
			test_serving_open(CONTEXT, scripts, SCRIPTS, &engine) ==
			STATUS_OK;
		expect(is_open, "the engine opens");
		struct running_server running = { .engine = engine,
						  .tokenizer = tokenizer };
		if (!is_open || !server_started(&running, &options)) {
			test_serving_close();
			continue;
		}
		test_serving_set_step_delay(LEAVING_STEP_NANOSECONDS);
		(void)snprintf(request, sizeof(request),
			       "%sContent-Length: %zu\r\n\r\n%s", stream->head,
			       strlen(stream->body), stream->body);
		open_requests_sent(clients, request);
		late_requests_sent(clients, running.stop[1]);
		for (uint32_t client = 0; client < STOP_CLIENTS; client++) {
			const bool is_stream = client == CLIENT_STREAM;
			const size_t length = received(
				clients[client], response, sizeof(response));
			(void)printf("server_test: %s: client %u: %.12s\n",
				     context_text, client, response);
			if (client == CLIENT_SILENT) {
				expect(length == 0, "nothing was asked");
				continue;
			}
			expect(strncmp(response,
				       is_stream ? "HTTP/1.1 200 " :
						   "HTTP/1.1 503 ",
				       strlen("HTTP/1.1 200 ")) == 0 &&
				       strstr(response, CHAT_SERVER_STOPPING) !=
					       NULL,
			       "every request is told that the server stops");
			expect(is_stream ?
				       strstr(response, stream->told) != NULL &&
					       strstr(response,
						      stream->whole) == NULL :
				       strstr(response, "Retry-After: ") !=
					       NULL,
			       "a stream ends in its error, the others may come again");
		}
		for (uint32_t client = 0; client < STOP_CLIENTS; client++)
			expect(clients[client] < 0 ||
				       close(clients[client]) == 0,
			       "closed");
		expect(server_left(&running, RECEIVE_SECONDS) &&
			       running.status == STATUS_OK,
		       "the server ends");
		test_serving_set_step_delay(0);
		test_serving_close();
	}
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
}

/* Clients that come one after another, each with a request it never reads the answer of, until none gets through. */
struct flood {
	int clients[FLOOD_CLIENTS];
	uint32_t count;
	atomic_uint sent;
	atomic_bool is_over;
};

static void *flood_main(void *argument)
{
	static char request[REQUEST_CAPACITY];
	struct flood *const flood = argument;
	const struct timeval limit = { 0, FLOOD_CONNECT_MICROSECONDS };
	const struct sockaddr_in address = { .sin_family = AF_INET,
					     .sin_port = htons((uint16_t)port),
					     .sin_addr = {
						     htonl(INADDR_LOOPBACK) } };
	(void)chat(request, whole_body);
	while (!atomic_load(&flood->is_over) && flood->count < FLOOD_CLIENTS) {
		const int client =
			socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
		if (client < 0)
			break;
		flood->clients[flood->count++] = client;
		/* a full listening queue holds a connect for that long */
		if (setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &limit,
			       sizeof(limit)) != 0)
			break;
		if (connect(client, (const struct sockaddr *)&address,
			    sizeof(address)) != 0) {
			if (errno == ECONNREFUSED)
				atomic_store(&flood->is_over, true);
			continue;
		}
		if (send(client, request, strlen(request), MSG_NOSIGNAL) > 0)
			(void)atomic_fetch_add(&flood->sent, 1u);
	}
	return NULL;
}

/* Requests that keep coming as the server stops: what it tells them all takes SERVER_LINGER_SECONDS at most. */
static void test_stop_in_flood(const struct text_tokenizer *tokenizer)
{
	static struct flood flood;
	struct inference_engine *engine = NULL;
	context_text = "a stop amid a flood of requests";
	test_serving_set_engine(CLIENT_WAITING, 1, TEST_SERVING_ROWS, 0);
	const bool is_open = test_serving_open(CONTEXT, scripts, SCRIPTS,
					       &engine) == STATUS_OK;
	expect(is_open, "the engine opens");
	struct running_server running = { .engine = engine,
					  .tokenizer = tokenizer };
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = UINT32_MAX,
			      .top_p = 1.0f,
			      .is_seeded = true }
	};
	pthread_t thread;
	if (is_open && server_started(&running, &options)) {
		test_serving_set_step_delay(LEAVING_STEP_NANOSECONDS);
		const bool is_flooded =
			pthread_create(&thread, NULL, flood_main, &flood) == 0;
		expect(is_flooded, "a thread of clients");
		for (uint32_t turn = 0;
		     turn < RENDER_TURNS && atomic_load(&flood.sent) == 0;
		     turn++)
			pause_for(LEAVING_STEP_NANOSECONDS);
		const uint32_t before = atomic_load(&flood.sent);
		struct timespec began = { 0 }, ended = { 0 };
		expect(clock_gettime(CLOCK_MONOTONIC, &began) == 0 &&
			       write(running.stop[1], "", 1) == 1,
		       "the stop is asked");
		expect(server_left(&running, RECEIVE_SECONDS) &&
			       running.status == STATUS_OK &&
			       clock_gettime(CLOCK_MONOTONIC, &ended) == 0,
		       "the server ends");
		const double seconds =
			(double)(ended.tv_sec - began.tv_sec) +
			(double)(ended.tv_nsec - began.tv_nsec) /
				(double)TEST_NANOSECONDS_PER_SECOND;
		atomic_store(&flood.is_over, true);
		expect(!is_flooded || pthread_join(thread, NULL) == 0,
		       "the clients end");
		(void)printf(
			"server_test: %s: %u requests before the stop, %u in all, the end %.2f s behind it\n",
			context_text, before, atomic_load(&flood.sent),
			seconds);
		expect(before != 0, "requests come as it stops");
		expect(seconds < SERVER_LINGER_SECONDS + FLOOD_END_SECONDS,
		       "one bound for all of them");
		for (uint32_t client = 0; client < flood.count; client++)
			expect(close(flood.clients[client]) == 0, "closed");
		test_serving_set_step_delay(0);
	}
	test_serving_close();
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
}

/* More session slots than a word's bits (unbounded sessions): the room's slots (72) admit as many streams at once
 * beside a waiting queue, the statistics show every slot and request, and the connection limit follows the slots. */
static void test_wide_slots(const struct text_tokenizer *tokenizer)
{
	struct inference_engine *engine = NULL;
	test_serving_set_engine(TEST_SERVING_SLOT_ROOM, 1, TEST_SERVING_ROWS,
				0);
	if (test_serving_open(CONTEXT, scripts, SCRIPTS, &engine) !=
	    STATUS_OK) {
		expect(false, "an engine of the room's slots opens");
		test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
		return;
	}
	struct running_server running = { .engine = engine,
					  .tokenizer = tokenizer };
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.queue_depth = WIDE_QUEUE_DEPTH,
		.user_queue_depth = WIDE_QUEUE_DEPTH,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = UINT32_MAX,
			      .top_p = 1.0f,
			      .is_seeded = true }
	};
	if (server_started(&running, &options)) {
		test_connection_limit(WIDE_QUEUE_DEPTH, TEST_SERVING_SLOT_ROOM);
		test_queue_and_leaving(WIDE_QUEUE_DEPTH,
				       TEST_SERVING_SLOT_ROOM);
		server_stopped(&running);
	}
	test_serving_close();
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
}

/* Tool ids contain the response's process/time id plus their stable call index. Normalize that prefix only;
 * preserve the id member, its index suffix, every other nested field and the original event boundaries. */
static void normalized_value(struct json_writer *writer,
			     struct json_scratch *scratch,
			     struct json_value value,
			     struct json_value identifier)
{
	char canonical[RESPONSE_CAPACITY], pattern[CHAT_IDENTIFIER_CAPACITY];
	struct json_writer temporary = { canonical, sizeof(canonical), 0 };
	json_write_canonical(&temporary, scratch, value);
	if (identifier.text == NULL ||
	    identifier.end - identifier.begin < strlen("\"\"") ||
	    temporary.length > temporary.capacity) {
		expect(false, "canonical event and its response identity fit");
		return;
	}
	const int count = snprintf(
		pattern, sizeof(pattern), "\"id\": \"%.*s-",
		(int)(identifier.end - identifier.begin - strlen("\"\"")),
		identifier.text + identifier.begin + 1u);
	if (count <= 0 || (size_t)count >= sizeof(pattern)) {
		expect(false, "the response-derived tool id prefix fits");
		return;
	}
	size_t cursor = 0;
	const char *found = NULL;
	while ((found = memmem(canonical + cursor, temporary.length - cursor,
			       pattern, (size_t)count)) != NULL) {
		const size_t offset = (size_t)(found - canonical);
		json_write_bytes(writer, canonical + cursor, offset - cursor);
		json_write_bytes(writer, "\"id\": \"request-",
				 strlen("\"id\": \"request-"));
		cursor = offset + (size_t)count;
	}
	json_write_bytes(writer, canonical + cursor, temporary.length - cursor);
}

/* Remove process/time envelope fields and their derived tool-id prefix. Keep complete remaining payloads. */
static size_t normalized_stream(const char *response, char *normalized,
				size_t capacity)
{
	struct json_writer writer = { normalized, capacity, 0 };
	char scratch_bytes[REQUEST_CAPACITY];
	struct json_scratch scratch = { scratch_bytes, sizeof(scratch_bytes), 0,
					false };
	const char *cursor = strstr(response, "\r\n\r\n");
	bool saw_done = false;
	if (cursor == NULL) {
		expect(false, "the SSE response has an HTTP head");
		return 0;
	}
	cursor += strlen("\r\n\r\n");
	while (*cursor != '\0') {
		const char *const end = strstr(cursor, "\n\n");
		if (end == NULL ||
		    strncmp(cursor, "data: ", strlen("data: ")) != 0) {
			expect(false, "each complete stream event is retained");
			return 0;
		}
		const char *const payload = cursor + strlen("data: ");
		const size_t payload_bytes = (size_t)(end - payload);
		if (payload_bytes == strlen("[DONE]") &&
		    memcmp(payload, "[DONE]", payload_bytes) == 0) {
			json_write_bytes(&writer, payload, payload_bytes);
			saw_done = true;
		} else {
			struct json_value document = { 0 }, key = { 0 },
					  value = { 0 };
			if (json_read_document(payload, payload_bytes,
					       &document) !=
				    JSON_DOCUMENT_VALID ||
			    payload[document.begin] != '{') {
				expect(false,
				       "each data event is a complete JSON object");
				return 0;
			}
			bool first = true;
			json_write_bytes(&writer, "{", 1);
			for (size_t member = document.begin;
			     json_next(document, &member, &key, &value);) {
				scratch.used = 0;
				if (json_string_is(&scratch, key, "id") ||
				    json_string_is(&scratch, key, "created")) {
					continue;
				}
				json_write_bytes(&writer, first ? "" : ",",
						 first ? 0 : 1);
				first = false;
				json_write_canonical(&writer, &scratch, key);
				json_write_bytes(&writer, ":", 1);
				normalized_value(&writer, &scratch, value,
						 live_member(document, "id"));
			}
			json_write_bytes(&writer, "}", 1);
		}
		json_write_bytes(&writer, "\n\n", strlen("\n\n"));
		cursor = end + strlen("\n\n");
	}
	expect(saw_done && !scratch.is_short &&
		       writer.length <= writer.capacity,
	       "normalization retains DONE and every byte fits");
	return saw_done && !scratch.is_short &&
			       writer.length <= writer.capacity ?
		       writer.length :
		       0;
}

static void
test_statistics_stream_equivalence(const struct text_tokenizer *tokenizer,
				   struct inference_engine *engine)
{
	static const struct {
		enum script script;
		bool thinking, tools;
		uint32_t limit;
	} cases[LIVE_COMPARISON_SCRIPTS] = {
		{ SCRIPT_HI, false, false, UINT32_MAX },
		{ SCRIPT_THINKING, true, false, UINT32_MAX },
		{ SCRIPT_CALLS, false, true, UINT32_MAX },
		{ SCRIPT_EOF_CALL, false, true, UINT32_MAX },
		{ SCRIPT_BAD_CALL, false, true, UINT32_MAX },
		{ SCRIPT_CALLS, false, true, CALL_LIMIT }
	};
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		body[REQUEST_CAPACITY];
	static char baseline[LIVE_COMPARISON_SCRIPTS][LIVE_NORMALIZED_CAPACITY];
	static char current[LIVE_NORMALIZED_CAPACITY];
	size_t baseline_bytes[LIVE_COMPARISON_SCRIPTS] = { 0 };
	context_text =
		"every seeded content/reasoning SSE event is identical with statistics off and on";
	const int saved_stderr = dup(STDERR_FILENO);
	const int null_output = open("/dev/null", O_WRONLY | O_CLOEXEC);
	const bool redirected = saved_stderr >= 0 && null_output >= 0 &&
				dup2(null_output, STDERR_FILENO) >= 0;
	expect(redirected,
	       "live output goes to the null device during paired token-event capture");
	if (redirected) {
		for (uint32_t mode = 0; mode < LIVE_PRINT_MODES; mode++) {
			struct running_server running = {
				.engine = engine, .tokenizer = tokenizer
			};
			struct server_options options = {
				.bind_address = SERVER_DEFAULT_ADDRESS,
				.defaults = { .format =
						      &test_synthetic_prompt_format,
					      .max_tokens = UINT32_MAX,
					      .top_p = 1.0f,
					      .is_seeded = true },
				.live_stats_interval_ms =
					mode == LIVE_PRINT_OFF ?
						0 :
						LIVE_INTERVAL_MS,
				.live_stats_json = mode == LIVE_PRINT_JSON,
				.live_stats_table = mode == LIVE_PRINT_TABLE
			};
			if (server_started(&running, &options)) {
				for (uint32_t script = 0;
				     script < LIVE_COMPARISON_SCRIPTS;
				     script++) {
					(void)snprintf(
						body, sizeof(body),
						"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"seed\":%u,"
						"\"stream\":true,\"reasoning_effort\":\"%s\",\"max_tokens\":%u,"
						"\"stream_options\":{\"include_usage\":true}%s}",
						(unsigned)cases[script].script,
						cases[script].thinking ?
							"high" :
							"none",
						cases[script].limit,
						cases[script].tools ?
							",\"tools\":[{\"type\":\"function\","
							"\"function\":{\"name\":\"lookup\",\"parameters\":{}}}]" :
							"");
					(void)exchange(chat(request, body),
						       response);
					const size_t bytes = normalized_stream(
						response, current,
						sizeof(current));
					if (mode == 0) {
						baseline_bytes[script] = bytes;
						memcpy(baseline[script],
						       current, bytes);
					} else {
						expect(bytes != 0 &&
							       bytes ==
								       baseline_bytes
									       [script] &&
							       memcmp(current,
								      baseline[script],
								      bytes) ==
								       0,
						       "all data events and the finish/DONE sequence match byte for "
						       "byte after envelope removal");
					}
					pause_for(
						LIVE_WRITER_SETTLE_NANOSECONDS);
				}
				server_stopped(&running);
			}
		}
	}
	if (saved_stderr >= 0) {
		expect(dup2(saved_stderr, STDERR_FILENO) >= 0 &&
			       close(saved_stderr) == 0,
		       "stderr restored");
	}
	if (null_output >= 0) {
		expect(close(null_output) == 0, "the null output closes");
	}
}

static void test_authenticated_statistics_client(const char *key_path)
{
	struct stats_client_options options = {
		.host = SERVER_DEFAULT_ADDRESS,
		.port = port,
		.interval_ms = LIVE_STATS_DEFAULT_INTERVAL_MS,
		.is_json = true,
		.once = true
	};
	struct byte_buffer output = { 0 };
	context_text =
		"the stats client polls the actual authenticated fixture server";
	expect(stats_client_fetch(&options, &output) ==
		       STATUS_INPUT_OUTPUT_ERROR,
	       "the client without a key is refused by the real endpoint");
	options.key_file = key_path;
	const result_status status = stats_client_fetch(&options, &output);
	struct json_value document = { 0 };
	expect(status == STATUS_OK &&
		       json_read_document(output.bytes, output.count,
					  &document) == JSON_DOCUMENT_VALID &&
		       live_integer(document, "version") ==
			       LIVE_SCHEMA_VERSION &&
		       live_integer(live_member(document, "global"),
				    "refused_auth") ==
			       LIVE_CLIENT_AUTH_REFUSALS,
	       "the client reads the private key file and receives the real versioned statistics snapshot");
	expect(output.bytes != NULL && memmem(output.bytes, output.count, KEY,
					      strlen(KEY)) == NULL,
	       "the client snapshot never contains the credential");
	byte_buffer_free(&output);
}

static void
test_blocked_statistics_output(const struct text_tokenizer *tokenizer,
			       struct inference_engine *engine)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY];
	struct running_server running = { .engine = engine,
					  .tokenizer = tokenizer };
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = UINT32_MAX,
			      .top_p = 1.0f,
			      .is_seeded = true },
		.live_stats_interval_ms = LIVE_INTERVAL_MS,
		.live_stats_json = true
	};
	int blocked[STOP_PIPE_ENDS] = { -1, -1 };
	const int saved_stderr = dup(STDERR_FILENO);
	context_text = "statistics printing cannot block serving or shutdown";
	const bool output_redirected =
		saved_stderr >= 0 && pipe(blocked) == 0 &&
		fcntl(blocked[1], F_SETPIPE_SZ, LIVE_PIPE_BYTES) >= 0 &&
		dup2(blocked[1], STDERR_FILENO) >= 0;
	expect(output_redirected,
	       "a small unread pipe receives statistics output");
	if (output_redirected) {
		expect(close(blocked[1]) == 0,
		       "only stderr retains the pipe writer");
		blocked[1] = -1;
		if (server_started(&running, &options)) {
			(void)exchange(
				chat(request,
				     "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"seed\":0}"),
				response);
			expect(strstr(response, "\"content\":\"Hi\"") != NULL,
			       "stats on produces the exact scripted answer");
			pause_for(LIVE_WRITER_SETTLE_NANOSECONDS);
			int unread = 0;
			expect(ioctl(blocked[0], FIONREAD, &unread) == 0 &&
				       unread > 0,
			       "the writer reached the unread output pipe");
			(void)exchange(
				chat(request,
				     "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"seed\":0}"),
				response);
			expect(strstr(response, "\"content\":\"Hi\"") != NULL,
			       "serving progresses while stderr is blocked");
			(void)exchange(
				"GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n",
				response);
			const struct json_value document =
				live_document(response);
			expect(live_integer(live_member(document, "global"),
					    "served_requests") ==
				       LIVE_BLOCKED_SERVED_REQUESTS,
			       "the endpoint still refreshes while stderr is blocked");
			server_stopped(&running);
		}
	}
	if (saved_stderr >= 0) {
		expect(dup2(saved_stderr, STDERR_FILENO) >= 0 &&
			       close(saved_stderr) == 0,
		       "stderr restored");
	}
	if (blocked[0] >= 0) {
		expect(close(blocked[0]) == 0,
		       "the blocked writer receives EPIPE with SIGPIPE blocked in its thread");
	}
	if (blocked[1] >= 0) {
		expect(close(blocked[1]) == 0, "the unused writer closes");
	}
}

/* A request body of one user message: SESSION_CHARACTERS of one letter. */
static const char *session_body(char *body, char letter)
{
	char content[SESSION_CHARACTERS + 1];
	memset(content, letter, SESSION_CHARACTERS);
	content[SESSION_CHARACTERS] = '\0';
	(void)snprintf(
		body, REQUEST_CAPACITY,
		"{\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}]}",
		content);
	return body;
}

/* The cached tokens an answer reports, 0 if none. */
static uint32_t cached_tokens(const char *response)
{
	const char *const field = strstr(response, "\"cached_tokens\":");
	return field != NULL ?
		       (uint32_t)strtoul(field + strlen("\"cached_tokens\":"),
					 NULL, DECIMAL_BASE) :
		       0u;
}

/* nftw's callback: every entry goes, a directory after what it holds */
static uint32_t snapshots_removed;
static int entry_removed(const char *path, const struct stat *status, int kind,
			 struct FTW *place)
{
	(void)status;
	(void)kind;
	(void)place;
	snapshots_removed += strstr(path, ".snapshot") != NULL ? 1u : 0u;
	return remove(path);
}

static void session_directory_removed(const char *directory)
{
	snapshots_removed = 0;
	expect(nftw(directory, entry_removed, WALK_DESCRIPTORS,
		    FTW_DEPTH | FTW_PHYS) == 0 &&
		       snapshots_removed != 0,
	       "the directory holds the snapshots, removed with it");
}

/* A session directory others can write is refused where the server opens, before an engine reads its weights */
static void test_open_shared_directory(void)
{
	char directory[] = SESSION_DIRECTORY_PATTERN;
	struct http_server *server = NULL;
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.defaults = { .format = &test_synthetic_prompt_format },
		.session_directory = directory,
		.session_directory_bytes = SESSION_BUDGET
	};
	context_text = "a session directory others can write";
	expect(mkdtemp(directory) != NULL &&
		       chmod(directory, S_IRWXU | S_IRWXG) == 0,
	       "a directory its group can write");
	expect(server_opened(&options, &server) == 0 && server == NULL,
	       "the server does not open");
	expect(rmdir(directory) == 0, "and leaves nothing in it");
	expect(server_opened(&options, &server) != 0 && server != NULL,
	       "it opens with a directory it makes itself");
	server_close(server);
	expect(nftw(directory, entry_removed, WALK_DESCRIPTORS,
		    FTW_DEPTH | FTW_PHYS) == 0,
	       "removed");
}

/* A session directory: the first session saved before another takes the one slot and loaded back when a request
 * continues it, as its cached tokens say; then the same after a restart of the engine and the server. */
static void test_session_directory(const struct text_tokenizer *tokenizer)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		first[REQUEST_CAPACITY], other[REQUEST_CAPACITY];
	char directory[] = SESSION_DIRECTORY_PATTERN;
	struct inference_engine *engine = NULL;
	context_text = "a session directory";
	expect(mkdtemp(directory) != NULL, "a directory for the snapshots");
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = UINT32_MAX,
			      .top_p = 1.0f,
			      .is_seeded = true },
		.session_directory = directory,
		.session_directory_bytes = SESSION_BUDGET
	};
	(void)session_body(first, 'a');
	(void)session_body(other, 'b');
	for (uint32_t round = 0; round < SESSION_ROUNDS; round++) {
		struct running_server running = { .tokenizer = tokenizer };
		expect(test_serving_open(CONTEXT, scripts, SCRIPTS, &engine) ==
			       STATUS_OK,
		       "the engine opens");
		running.engine = engine;
		if (server_started(&running, &options)) {
			if (round == 0) {
				(void)exchange(chat(request, first), response);
				expect(cached_tokens(response) == 0,
				       "the first session keeps nothing");
				(void)exchange(chat(request, other), response);
				expect(cached_tokens(response) <
					       SESSION_CHARACTERS,
				       "another session takes the slot: the template's head");
			}
			(void)exchange(chat(request, first), response);
			expect(cached_tokens(response) >= SESSION_CHARACTERS,
			       round == 0 ?
				       "the first session comes back from its snapshot" :
				       "it comes back after a restart");
			(void)exchange(
				"GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n",
				response);
			const struct json_value global =
				live_member(live_document(response), "global");
			const struct json_value users =
				live_member(global, "users");
			struct json_value user = { 0 };
			size_t cursor = users.begin;
			expect(json_next(users, &cursor, NULL, &user) &&
				       live_integer(user, "queued_requests") ==
					       0 &&
				       live_integer(global,
						    "queued_requests") == 0 &&
				       live_integer(global,
						    "snapshots_loaded") != 0,
			       "successful snapshot loads retire global and per-user waiting counts");
			server_stopped(&running);
		}
		test_serving_close();
	}
	session_directory_removed(directory);
}

/* The pieces a stream has sent since the last look, 0 of none */
static uint32_t stream_pieces(int descriptor)
{
	static char bytes[RESPONSE_CAPACITY];
	uint32_t pieces = 0;
	for (ssize_t count = descriptor < 0 ? 0 : 1; count > 0;) {
		count = recv(descriptor, bytes, sizeof(bytes) - 1u,
			     MSG_DONTWAIT);
		bytes[count > 0 ? count : 0] = '\0';
		for (const char *at = bytes;
		     (at = strstr(at, "data:")) != NULL; at++)
			pieces++;
	}
	return pieces;
}

/* Waits until a stream has sent some tokens more: false where none come, as from one that is over */
static bool stream_goes_on(int descriptor)
{
	uint32_t pieces = 0;
	for (uint32_t waits = 0; waits < STREAM_WAITS && pieces < STREAM_PIECES;
	     waits++) {
		pause_for(SETTLE_NANOSECONDS);
		pieces += stream_pieces(descriptor);
	}
	return pieces >= STREAM_PIECES;
}

/* Looks at the stream until the request asked for beside it has its answer: the most looks in a row that found nothing
 * new, and all pieces found. Looks, not seconds: a machine that stops the test as well as the server counts as one. */
static uint32_t stream_quiet(int stream, int asked, uint32_t *pieces_out)
{
	uint32_t quiet = 0, most = 0;
	ssize_t answer = -1;
	*pieces_out = 0;
	for (uint32_t looks = 0; looks < DISK_LOOKS_MOST && answer < 0;
	     looks++) {
		char byte = 0;
		pause_for(DISK_LOOK_NANOSECONDS);
		answer = asked < 0 ? 0 :
				     recv(asked, &byte, sizeof(byte),
					  MSG_DONTWAIT | MSG_PEEK);
		const uint32_t pieces = stream_pieces(stream);
		*pieces_out += pieces;
		quiet = pieces != 0 ? 0 : quiet + 1u;
		most = quiet > most ? quiet : most;
	}
	return most;
}

static double test_seconds(void)
{
	struct timespec now = { 0 };
	(void)clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec +
	       (double)now.tv_nsec / (double)TEST_NANOSECONDS_PER_SECOND;
}

/* A connection that sends nothing, or only a part of its head, gets 408 and gives its place back after
 * SERVER_HEAD_SECONDS; one whose head came has longer for its body. */
static void test_head_deadline(void)
{
	static const char part[] =
		"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n";
	static const char body[] =
		"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"seed\":3}";
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY];
	context_text = "a connection without a whole head";
	const int silent = connected(), partial = connected(),
		  uploading = connected();
	sent(partial, part);
	(void)chat(request, body);
	sent_bytes(uploading, request, strlen(request) - 1u);
	const double begun = test_seconds();
	for (uint32_t client = 0; client <= 1u; client++) {
		struct pollfd refused = { client == 0 ? silent : partial,
					  POLLIN, 0 };
		(void)poll(&refused, 1,
			   (int)((SERVER_HEAD_SECONDS + HEAD_MARGIN_SECONDS) *
				 MILLISECONDS_PER_SECOND));
		const double waited = test_seconds() - begun;
		(void)received(refused.fd, response, sizeof(response));
		expect(strncmp(response, "HTTP/1.1 408 ",
			       strlen("HTTP/1.1 408 ")) == 0 &&
			       waited < SERVER_HEAD_SECONDS +
						HEAD_MARGIN_SECONDS,
		       "it is answered 408 after the head's time");
	}
	expect(nothing_received(uploading), "an upload goes on");
	sent(uploading, request + strlen(request) - 1u);
	(void)received(uploading, response, sizeof(response));
	expect(strncmp(response, "HTTP/1.1 200 ", strlen("HTTP/1.1 200 ")) == 0,
	       "and is answered");
	expect((silent < 0 || close(silent) == 0) &&
		       (partial < 0 || close(partial) == 0) &&
		       (uploading < 0 || close(uploading) == 0),
	       "closed");
}

/* Takes every descriptor the process has left; count of them in held after it. */
static uint32_t descriptors_held(int *held, uint32_t count)
{
	while (count < DESCRIPTORS_HELD &&
	       (held[count] = fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, 0)) >= 0)
		count++;
	expect(count != 0 && count < DESCRIPTORS_HELD && errno == EMFILE,
	       "no descriptor is left");
	return count;
}

/* A connection that the process has no descriptor for waits in the listening queue, and the server's thread rests
 * meanwhile; it is taken once a descriptor is free. An earlier connection that the server closes only now gives its
 * descriptor to the one that waits: the next one is tried then. */
static void test_no_descriptor(pthread_t server_thread)
{
	static char response[RESPONSE_CAPACITY];
	static int held[DESCRIPTORS_HELD];
	struct rlimit limit = { 0 };
	struct timespec before = { 0 }, after = { 0 };
	clockid_t clock = CLOCK_MONOTONIC;
	uint32_t count = 0;
	double began = 0;
	int client = -1;
	context_text = "a connection without a descriptor";
	const bool is_limited = getrlimit(RLIMIT_NOFILE, &limit) == 0 &&
				limit.rlim_cur >= DESCRIPTORS_HELD;
	const struct rlimit few = { DESCRIPTORS_HELD, limit.rlim_max };
	expect(is_limited && setrlimit(RLIMIT_NOFILE, &few) == 0,
	       "the process has few descriptors");
	expect(pthread_getcpuclockid(server_thread, &clock) == 0,
	       "the server's thread has a clock");
	bool is_taken = true;
	for (uint32_t turn = 0; turn < NO_DESCRIPTOR_TURNS && is_taken;
	     turn++) {
		/* the server closes its end of the last one behind the client's: both are
		 * free before the next one asks */
		const uint32_t free_again =
			client < 0 ? count : count + CONNECTION_ENDS;
		expect(client < 0 || close(client) == 0, "closed");
		began = test_seconds();
		do
			count = descriptors_held(held, count);
		while (count < free_again &&
		       test_seconds() - began < RECEIVE_SECONDS);
		count--;
		expect(close(held[count]) == 0, "one is left, the client's");
		client = connected();
		count = descriptors_held(held, count);
		sent(client, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n");
		struct pollfd answered = { client, POLLIN, 0 };
		began = test_seconds();
		expect(clock_gettime(clock, &before) == 0, "its time");
		is_taken = poll(&answered, 1, NO_DESCRIPTOR_MILLISECONDS) != 0;
		expect(clock_gettime(clock, &after) == 0, "its time");
	}
	const double ran = (double)(after.tv_sec - before.tv_sec) +
			   (double)(after.tv_nsec - before.tv_nsec) /
				   (double)TEST_NANOSECONDS_PER_SECOND;
	expect(!is_taken, "the connection waits");
	expect(ran < (test_seconds() - began) * NO_DESCRIPTOR_SHARE,
	       "the server's thread rests");
	for (uint32_t index = 0; index < count; index++)
		expect(close(held[index]) == 0, "closed");
	expect(setrlimit(RLIMIT_NOFILE, &limit) == 0, "the limit is back");
	(void)received(client, response, sizeof(response));
	expect(strncmp(response, "HTTP/1.1 200 ", strlen("HTTP/1.1 200 ")) == 0,
	       "the connection is taken once a descriptor is free");
	expect(client < 0 || close(client) == 0, "closed");
}

/* The letter's session asked for beside another user's stream, which has begun: its cached tokens. While the disk
 * hangs, the stream goes on until the request has its answer, and behind it. */
static uint32_t disk_answered(char letter, const char *what)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		body[REQUEST_CAPACITY];
	(void)snprintf(
		body, sizeof(body),
		"{\"messages\":[{\"role\":\"user\",\"content\":\"a long answer\"}],"
		"\"stream\":true,\"max_tokens\":%u}",
		DISK_STREAM_TOKENS);
	const int stream = connected();
	sent(stream, chat(request, body));
	expect(stream_goes_on(stream), "a stream begins");
	const double began = test_seconds();
	const int asked = connected();
	uint32_t pieces = 0;
	sent(asked, chat(request, session_body(body, letter)));
	const uint32_t quiet = stream_quiet(stream, asked, &pieces);
	(void)received(asked, response, sizeof(response));
	const double took = test_seconds() - began;
	expect(asked < 0 || close(asked) == 0, "closed");
	(void)printf(
		"%s: answered in %.2f s, %u pieces of a stream beside it, none for %u looks at most\n",
		what, took, pieces, quiet);
	expect(strstr(response, " 200 ") != NULL && took < DISK_SECONDS_MOST,
	       what);
	expect(quiet < DISK_QUIET_LOOKS && stream_goes_on(stream),
	       "the stream beside it goes on");
	expect(close(stream) == 0, "closed");
	pause_for(SETTLE_NANOSECONDS);
	return cached_tokens(response);
}

static void disk_answers_again(void)
{
	held_set(0, DISK_ANSWERS);
	pause_for(DISK_PROBED_NANOSECONDS);
}

/* The stages at which a session's file can hang: the request falls back behind the limit, nothing is saved or loaded
 * until the folder answers a probe, then it serves as before. The slot beside the stream's holds session a. */
static void disk_stages(void)
{
	held_set(0, DISK_HANGS);
	expect(disk_answered('b', "a file is never opened") <
			       SESSION_CHARACTERS &&
		       held_calls(0) == 1u,
	       "the prompt is computed, one call waiting for the disk");
	expect(disk_answered('c', "the folder is left alone") <
			       SESSION_CHARACTERS &&
		       held_calls(0) == 1u,
	       "nothing is saved or loaded meanwhile");
	disk_answers_again();
	expect(disk_answered('a', "the folder answers again") >=
		       SESSION_CHARACTERS,
	       "a session comes back from its snapshot");
	held_set_from(0, DISK_HANGS, HELD_ANY_PLACE, DISK_LOAD_OPENING);
	expect(disk_answered('b', "a load hangs on its way") <
			       SESSION_CHARACTERS &&
		       held_calls(0) != 0,
	       "a load without an answer is a miss");
	disk_answers_again();
	expect(disk_answered('a', "the load's threads are back") >=
		       SESSION_CHARACTERS,
	       "the next one loads");
	expect(disk_answered('b', "the file of the hung load is good") >=
		       SESSION_CHARACTERS,
	       "it was not set aside");
	/* a new session d, whose save's last call, its whole head, hangs when a takes the slot */
	expect(disk_answered('d', "a new session") < SESSION_CHARACTERS,
	       "d is computed");
	held_set_from(0, DISK_HANGS, 0, 1);
	expect(disk_answered('a', "a save hangs at its end") <
			       SESSION_CHARACTERS &&
		       held_calls(0) == 1u,
	       "the request does not wait for it");
	disk_answers_again();
	expect(disk_answered('d', "the save that ended late") >=
		       SESSION_CHARACTERS,
	       "its file came whole and serves");
}

/* A session folder whose disk does not answer beside a stream, clients that leave meanwhile, and the server's end. */
static void test_session_disk(const struct text_tokenizer *tokenizer)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		body[REQUEST_CAPACITY];
	char directory[] = SESSION_DIRECTORY_PATTERN;
	struct inference_engine *engine = NULL;
	struct running_server running = { .tokenizer = tokenizer };
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = 1,
			      .top_p = 1.0f,
			      .is_seeded = true },
		.session_directory = directory,
		.session_directory_bytes = SESSION_BUDGET
	};
	context_text = "a session folder that does not answer";
	expect(mkdtemp(directory) != NULL, "a directory for the snapshots");
	test_serving_set_engine(DISK_SLOTS, 1, TEST_SERVING_ROWS, 0);
	test_serving_set_function_model(true, DISK_COPY_PERIOD);
	test_serving_set_file_limit(DISK_LIMIT_MS);
	expect(test_serving_open(CONTEXT, scripts, SCRIPTS, &engine) ==
		       STATUS_OK,
	       "a two-slot engine opens");
	running.engine = engine;
	if (engine == NULL || !server_started(&running, &options))
		return;
	/* steps slow enough that no stream is over before its case */
	test_serving_set_step_delay(DISK_STEP_NANOSECONDS);
	for (const char *letter = "abc"; *letter != '\0'; letter++)
		(void)disk_answered(*letter, "a session");
	expect(disk_answered('a', "saved and loaded") >= SESSION_CHARACTERS,
	       "the sessions are saved");
	disk_stages();
	/* clients that leave while their session's load hangs */
	held_set_from(0, DISK_HANGS, HELD_ANY_PLACE, DISK_LOAD_OPENING);
	const int leaving = connected();
	sent(leaving, chat(request, session_body(body, 'b')));
	pause_for(SETTLE_NANOSECONDS);
	expect(held_calls(0) != 0 && close(leaving) == 0,
	       "a client leaves while its session's file hangs");
	expect(disk_answered('c', "a client left beside it") <
		       SESSION_CHARACTERS,
	       "the next request takes a slot");
	(void)exchange("GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n",
		       response);
	const struct json_value global =
		live_member(live_document(response), "global");
	expect(live_integer(global, "queued_requests") == 0 &&
		       live_integer(global, "slots_busy") == 0,
	       "no request and no slot is left behind");
	disk_answers_again();
	expect(disk_answered('a', "after the client left") >=
		       SESSION_CHARACTERS,
	       "the folder serves on");
	/* the server ends beside a disk that never answers: it says so and goes */
	expect(disk_answered('e', "a session for the end") <
		       SESSION_CHARACTERS,
	       "e is computed");
	held_set(0, DISK_HANGS);
	const double began = test_seconds();
	server_stopped(&running);
	test_serving_close();
	const double took = test_seconds() - began;
	(void)printf("the server's end beside a hung disk: %.2f s\n", took);
	expect(took < DISK_SECONDS_MOST, "the server's end waits for no disk");
	held_set(0, DISK_ANSWERS);
	pause_for(SETTLE_NANOSECONDS);
	test_serving_set_file_limit(0);
	test_serving_set_function_model(false, 0);
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
	session_directory_removed(directory);
}

/* The tokens the server makes of a request of one user message of length letters (the template's head and tail around
 * them), into ids; their count. */
static uint32_t letters_encoded(const struct text_tokenizer *tokenizer,
				uint32_t length, uint32_t *ids)
{
	static char messages[LAG_REQUEST_CAPACITY], prompt[LAG_PROMPT_CAPACITY];
	const struct model_prompt_options options = {
		.reasoning_effort = SYNTHETIC_HIGHEST_EFFORT,
		.drops_thinking = true
	};
	const int head = snprintf(messages, sizeof(messages),
				  "[{\"role\":\"user\",\"content\":\"");
	size_t prompt_bytes = 0;
	uint32_t count = 0;
	memset(messages + head, 'a', length);
	(void)snprintf(messages + head + length,
		       sizeof(messages) - (size_t)head - length, "\"}]");
	expect(synthetic_render(messages, strlen(messages), NULL, 0, &options,
				prompt, sizeof(prompt),
				&prompt_bytes) == STATUS_OK &&
		       tokenizer_encode(tokenizer, prompt, prompt_bytes, ids,
					CONTEXT, &count) == STATUS_OK,
	       "the prompt the server makes, made here");
	return count;
}

/* A request of shared letters s and own ones of another letter, limit tokens to draw */
static const char *end_request(char *request, uint32_t shared, char letter,
			       uint32_t own, uint32_t limit)
{
	char content[END_CONTENT_BYTES] = { 0 }, body[REQUEST_CAPACITY];
	memset(content, 's', shared);
	memset(content + shared, letter, own);
	(void)snprintf(body, sizeof(body),
		       "{\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}],"
		       "\"stream\":%s,\"max_tokens\":%u}",
		       content, limit > 1u ? "true" : "false", limit);
	return chat(request, body);
}

static void *end_released(void *unused)
{
	(void)unused;
	pause_for(END_RELEASED_NANOSECONDS);
	held_set(0, DISK_ANSWERS);
	return NULL;
}

/* The server's end while the disk holds a file for a while: the end sees the file through. */
static void stopped_beside_file(struct running_server *running)
{
	pthread_t thread;
	expect(held_calls(0) != 0,
	       "the engine moves a file at the server's end");
	const bool is_made =
		pthread_create(&thread, NULL, end_released, NULL) == 0;
	server_stopped(running);
	expect(is_made && pthread_join(thread, NULL) == 0, "released");
}

/* A server that ends while a session's file moves in the engine: a save is whole behind it, and a slot whose session
 * is another's by then is not saved as the one before. */
static void test_end_beside_file(const struct text_tokenizer *tokenizer)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		body[REQUEST_CAPACITY];
	char directory[] = SESSION_DIRECTORY_PATTERN;
	struct inference_engine *engine = NULL;
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = 1,
			      .top_p = 1.0f,
			      .is_seeded = true },
		.session_directory = directory,
		.session_directory_bytes = SESSION_BUDGET
	};
	context_text = "the server's end beside a session's file";
	expect(mkdtemp(directory) != NULL, "a directory for the snapshots");
	test_serving_set_engine(DISK_SLOTS, 1, TEST_SERVING_ROWS, 0);
	test_serving_set_function_model(true, DISK_COPY_PERIOD);
	test_serving_set_file_limit(END_LIMIT_MS);
	expect(test_serving_open(CONTEXT, scripts, SCRIPTS, &engine) ==
		       STATUS_OK,
	       "a two-slot engine opens");
	struct running_server running = { .engine = engine,
					  .tokenizer = tokenizer };
	if (engine != NULL && server_started(&running, &options)) {
		(void)exchange(chat(request, session_body(body, 'a')),
			       response);
		(void)exchange(chat(request, session_body(body, 'b')),
			       response);
		held_set_from(0, DISK_HANGS, HELD_ANY_PLACE, DISK_LOAD_OPENING);
		const int saving = connected();
		sent(saving, chat(request, session_body(body, 'c')));
		pause_for(SETTLE_NANOSECONDS);
		stopped_beside_file(&running);
		expect(close(saving) == 0, "closed");
	}
	if (engine != NULL && server_started(&running, &options)) {
		(void)exchange(chat(request, session_body(body, 'a')),
			       response);
		expect(cached_tokens(response) >= SESSION_CHARACTERS,
		       "the save that ran at the end is whole");
		/* a long session streams while a shorter one with its beginning runs in the other slot, in no snapshot;
		 * another session then takes the long one's slot, which is saved */
		test_serving_set_step_delay(END_STEP_NANOSECONDS);
		const int stream = connected();
		sent(stream, end_request(request, END_SHARED_LETTERS, 'l',
					 END_LONG_LETTERS, DISK_STREAM_TOKENS));
		expect(stream_goes_on(stream), "the long session streams");
		(void)exchange(end_request(request, END_SHARED_LETTERS, 'm',
					   END_SHORT_LETTERS, 1),
			       response);
		expect(cached_tokens(response) < END_SHARED_LETTERS,
		       "the shorter session runs in a slot of its own");
		expect(close(stream) == 0, "the stream ends");
		pause_for(SETTLE_NANOSECONDS);
		test_serving_set_step_delay(0);
		(void)exchange(end_request(request, 0, 'o', END_OTHER_LETTERS,
					   1),
			       response);
		held_set_from(0, DISK_HANGS, HELD_ANY_PLACE, DISK_LOAD_OPENING);
		const int loading = connected();
		sent(loading, end_request(request, END_SHARED_LETTERS, 'l',
					  END_LONG_LETTERS + 1u, 1));
		pause_for(SETTLE_NANOSECONDS);
		stopped_beside_file(&running);
		expect(close(loading) == 0, "closed");
	}
	if (engine != NULL && server_started(&running, &options)) {
		(void)exchange(end_request(request, END_SHARED_LETTERS, 'm',
					   END_SHORT_LETTERS, 1),
			       response);
		(void)printf(
			"the shorter session after the end: %u tokens kept, %s\n",
			cached_tokens(response),
			strstr(response, "\"content\":\"m\"") != NULL ?
				"its own answer" :
				"another answer");
		expect(strstr(response, "\"content\":\"m\"") != NULL,
		       "no snapshot holds one session's tokens with another's state");
		server_stopped(&running);
	}
	test_serving_close();
	test_serving_set_file_limit(0);
	test_serving_set_function_model(false, 0);
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
	session_directory_removed(directory);
}

/* Every idle save of count sessions, and time for one more */
static void idle_saves_passed(uint32_t count)
{
	for (uint32_t look = 0; look < END_IDLE_LOOKS && held_calls(0) < count;
	     look++)
		pause_for(DISK_LOOK_NANOSECONDS);
	pause_for(END_AGAIN_NANOSECONDS);
}

/* The server's end beside a folder that answers its probe but not every save: a file that hangs keeps no session from
 * its save, its own included, and the third save in a row without an answer is the last. A file that is whole only
 * after the limit saves its session: each is written once, at the end and by an idle server, also where the folder's
 * bound has room for one alone. */
static void test_end_unanswered(const struct text_tokenizer *tokenizer)
{
	static const struct {
		uint32_t sessions;
		enum disk_state disk;
		uint32_t through, most; /* held_set_payload's */
		uint64_t budget; /* of 1: the newest file alone */
		uint32_t idle_seconds; /* 0: the end saves them */
		uint32_t held, saved;
	} ends[] = {
		{ END_SESSIONS, DISK_HANGS, 0, 1u, SESSION_BUDGET, 0, 1u,
		  END_SESSIONS },
		{ END_SESSIONS, DISK_HANGS, END_PAYLOAD_CALLS, 0,
		  SESSION_BUDGET, 0, END_KEPT_MOVES, 1u },
		{ END_LATE_SESSIONS, DISK_RENAMES_LATE, 0, END_LATE_MOST, 1u, 0,
		  END_LATE_SESSIONS, 1u },
		{ END_LATE_SESSIONS, DISK_RENAMES_LATE, 0, END_LATE_MOST, 1u,
		  END_IDLE_SECONDS, END_LATE_SESSIONS, 1u },
	};
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		body[REQUEST_CAPACITY];
	test_serving_set_engine(END_SESSIONS, 1, TEST_SERVING_ROWS, 0);
	test_serving_set_function_model(true, DISK_COPY_PERIOD);
	test_serving_set_file_limit(DISK_LIMIT_MS);
	for (uint32_t at = 0; at < sizeof(ends) / sizeof(*ends); at++) {
		char directory[] = SESSION_DIRECTORY_PATTERN;
		struct inference_engine *engine = NULL;
		struct server_options options = {
			.bind_address = SERVER_DEFAULT_ADDRESS,
			.defaults = { .format = &test_synthetic_prompt_format,
				      .max_tokens = 1,
				      .top_p = 1.0f,
				      .is_seeded = true },
			.session_directory = directory,
			.session_directory_bytes = ends[at].budget,
			.session_idle_save_seconds = ends[at].idle_seconds
		};
		context_text = "saves without an answer at the server's end";
		expect(mkdtemp(directory) != NULL &&
			       test_serving_open(CONTEXT, scripts, SCRIPTS,
						 &engine) == STATUS_OK,
		       "a directory and an engine");
		struct running_server running = { .engine = engine,
						  .tokenizer = tokenizer };
		if (engine == NULL || !server_started(&running, &options))
			return;
		/* each of a name of its own, so that it takes a slot of its own */
		for (uint32_t session = 0; session < ends[at].sessions;
		     session++) {
			const char letter = (char)('a' + session);
			const size_t length =
				strlen(session_body(body, letter));
			(void)snprintf(body + length - 1u,
				       sizeof(body) - length,
				       ",\"prompt_cache_key\":\"%c\"}", letter);
			(void)exchange(chat(request, body), response);
		}
		held_set_payload(0, ends[at].disk, ends[at].through,
				 ends[at].most);
		if (ends[at].idle_seconds != 0)
			idle_saves_passed(ends[at].sessions);
		const double began = test_seconds();
		server_stopped(&running);
		const double took = test_seconds() - began;
		const uint32_t held = held_calls(0);
		held_set(0, DISK_ANSWERS);
		pause_for(SETTLE_NANOSECONDS);
		test_serving_close();
		session_directory_removed(directory);
		(void)printf(
			"the server's end, %u saves without an answer in time: %u files of %u sessions in %.2f s\n",
			held, snapshots_removed, ends[at].sessions, took);
		expect(held == ends[at].held && took < END_STOPPED_SECONDS,
		       "a session without an answer is saved again, one written late is not");
		expect(snapshots_removed == ends[at].saved,
		       "every session that can be saved is");
	}
	test_serving_set_file_limit(0);
	test_serving_set_function_model(false, 0);
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
}

/* A request of length letters and one token to draw, in request (LAG_REQUEST_CAPACITY + LAG_HEAD_BYTES). */
static void letters_request(char *request, uint32_t length)
{
	static char body[LAG_REQUEST_CAPACITY];
	const int head =
		snprintf(body, sizeof(body),
			 "{\"messages\":[{\"role\":\"user\",\"content\":\"");
	memset(body + head, 'a', length);
	(void)snprintf(body + head + length,
		       sizeof(body) - (size_t)head - length,
		       "\"}],\"max_tokens\":1}");
	(void)snprintf(
		request, LAG_REQUEST_CAPACITY + LAG_HEAD_BYTES,
		"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %zu"
		"\r\n\r\n%s",
		strlen(body), body);
}

/* A request of length letters and one token to draw; the tokens of the prompt it kept (its cached tokens). */
static uint32_t letters_requested(uint32_t length)
{
	static char request[LAG_REQUEST_CAPACITY + LAG_HEAD_BYTES],
		response[RESPONSE_CAPACITY];
	letters_request(request, length);
	(void)exchange(request, response);
	expect(strstr(response, "\"finish_reason\":\"length\"") != NULL,
	       "one token drawn");
	return cached_tokens(response);
}

static void test_exact_prefix_server(const struct text_tokenizer *tokenizer)
{
	static uint32_t ids[CONTEXT];
	struct inference_engine *engine = NULL;
	struct running_server running = { .tokenizer = tokenizer };
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.exact_prefix_reuse = true,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = 1,
			      .top_p = 1.0f,
			      .is_seeded = true }
	};
	context_text =
		"cold-plan prefix provenance across actual HTTP requests";
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
	test_serving_set_function_model(true, 1);
	uint32_t length = LAG_SHORT_CONTENT;
	uint32_t count = letters_encoded(tokenizer, length, ids);
	if (count % KEPT_GRANULE == 0) {
		length++;
		count = letters_encoded(tokenizer, length, ids);
	}
	expect(count % KEPT_GRANULE == 1u,
	       "the odd prompt has a closed group before its final row");
	expect(test_serving_open(CONTEXT, scripts, SCRIPTS, &engine) ==
		       STATUS_OK,
	       "exact policy engine opens");
	running.engine = engine;
	if (engine != NULL && server_started(&running, &options)) {
		expect(letters_requested(length) == 0,
		       "an unknown prefix starts cold");
		expect(letters_requested(length) == count - 1u,
		       "a repeat inherits cold provenance and actually reuses");
		expect(letters_requested(length) == count - 1u,
		       "verified reuse preserves provenance for another repeat");
		expect(letters_requested(length + 1u) == 0,
		       "a changed prompt length starts cold");
		expect(letters_requested(length + 1u) == 0,
		       "the even prompt repeats cold at its unsupported pair boundary");
		expect(letters_requested(length) == 0,
		       "old tokens alone do not retain another length's provenance");
		expect(letters_requested(length) == count - 1u,
		       "a fresh cold execution restores reusable provenance");
		server_stopped(&running);
	}
	test_serving_close();
	test_serving_set_function_model(false, 0);
}

/* Closed stop pipes test server admission without running model work. The owned idle
 * fixture supplies valid fork capability and stable-prefix descriptors to isolate
 * the consumer gate, independently of producer qualification. */
static void test_exact_prefix_schedule(const struct text_tokenizer *tokenizer)
{
	struct inference_engine *engine = NULL;
	const uint32_t orders[] = { 0, 1, PREFILL_ORDER_SHORTEST,
				    PREFILL_ORDER_SHORT_ROWS };
	const struct {
		uint32_t exact, fork, stable;
	} policies[] = { { SERVER_PREFIX_REPEAT, 0, 0 },
			 { SERVER_PREFIX_COLD_PLAN, 0, 0 },
			 { SERVER_PREFIX_LEGACY, 1, 0 },
			 { SERVER_PREFIX_LEGACY, 0, 1 } };
	context_text =
		"nonlegacy prefix policies require qualified reserved prompt rows";
	for (uint32_t order = 0; order < sizeof(orders) / sizeof(orders[0]);
	     order++) {
		test_serving_set_engine(EXACT_UNRESERVED_SLOTS, 1,
					TEST_SERVING_ROWS, 0);
		test_serving_set_prefill(orders[order] != 0 ? 1u : 0u,
					 orders[order], 0);
		expect(test_serving_open(CONTEXT, scripts, SCRIPTS, &engine) ==
			       STATUS_OK,
		       "a multi-slot engine opens for the prefix admission controls");
		for (uint32_t index = 0;
		     engine != NULL &&
		     index < sizeof(policies) / sizeof(policies[0]);
		     index++) {
			(void)pthread_mutex_lock(&engine->lock);
			engine->description.chunks_in_flight = 1;
			engine->description.prefix_cold_plan_qualified = 1;
			engine->description.prefill_prefix_stable =
				policies[index].stable;
			(void)pthread_mutex_unlock(&engine->lock);
			struct http_server *server = NULL;
			struct server_options options = {
				.bind_address = SERVER_DEFAULT_ADDRESS,
				.exact_prefix_reuse = policies[index].exact,
				.session_fork = policies[index].fork,
				.defaults = { .format =
						      &test_synthetic_prompt_format,
					      .max_tokens = 1,
					      .top_p = 1.0f }
			};
			int stop[STOP_PIPE_ENDS] = { -1, -1 };
			const bool ready = pipe(stop) == 0;
			expect(ready,
			       "the closed stop pipe bounds the admission test");
			if (ready) {
				expect(close(stop[1]) == 0,
				       "the stop writer closes");
				expect(server_opened(&options, &server) != 0 &&
					       server != NULL,
				       "the policy socket opens");
				const result_status expected =
					orders[order] == 0 ||
							orders[order] ==
								PREFILL_ORDER_SHORT_ROWS ?
						STATUS_INVALID_ARGUMENT :
						STATUS_OK;
				if (server != NULL)
					expect(server_run(server, engine,
							  tokenizer,
							  stop[0]) == expected,
					       "exact1/2, fork1/global0 and stable1/global0 refuse orders0/3; "
					       "qualified1/2 remain admitted");
				expect(close(stop[0]) == 0,
				       "the stop reader closes");
			}
			server_close(server);
		}
		test_serving_close();
	}
	test_serving_set_prefill(0, 0, 0);
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
}

/* The library entry must enforce the recipe capability independently of main's parser. A closed stop pipe makes
 * a missing refusal return normally rather than hang. Capability2 is injected only into this owned idle fixture
 * to test the consumer's defensive validation; engine_create separately refuses constructing that descriptor. */
static void
test_fork_prefix_qualification(const struct text_tokenizer *tokenizer)
{
	struct inference_engine *engine = NULL;
	const uint32_t modes[] = { SERVER_PREFIX_LEGACY, SERVER_PREFIX_REPEAT,
				   SERVER_PREFIX_COLD_PLAN };
	const uint32_t capabilities[] = { 0, 1,
					  SERVER_INVALID_PREFIX_QUALIFICATION };
	context_text =
		"fork recipe capability is required independently of the global prefix policy";
	test_serving_set_engine(EXACT_UNRESERVED_SLOTS, 1, TEST_SERVING_ROWS,
				0);
	test_serving_set_prefill(1, 0, 0);
	expect(test_serving_open(CONTEXT, scripts, SCRIPTS, &engine) ==
		       STATUS_OK,
	       "the owned engine opens with the description's default-false capability");
	if (engine == NULL)
		return;
	expect(engine->description.prefix_cold_plan_qualified == 0,
	       "a producer that omits qualification creates a default-false capability");
	for (uint32_t mode = 0; mode < sizeof(modes) / sizeof(modes[0]);
	     mode++) {
		for (uint32_t index = 0;
		     index < sizeof(capabilities) / sizeof(capabilities[0]);
		     index++) {
			for (uint32_t enabled = 0; enabled <= 1u; enabled++) {
				if (enabled == 0 && capabilities[index] != 0)
					continue;
				(void)pthread_mutex_lock(&engine->lock);
				engine->description.chunks_in_flight = 1;
				engine->description.prefix_cold_plan_qualified =
					capabilities[index];
				(void)pthread_mutex_unlock(&engine->lock);
				struct http_server *server = NULL;
				struct server_options options = {
					.bind_address = SERVER_DEFAULT_ADDRESS,
					.exact_prefix_reuse = modes[mode],
					.session_fork = enabled,
					.defaults = { .format =
							      &test_synthetic_prompt_format,
						      .max_tokens = 1,
						      .top_p = 1.0f }
				};
				int stop[STOP_PIPE_ENDS] = { -1, -1 };
				const bool ready = pipe(stop) == 0;
				expect(ready,
				       "the guard test creates a bounded closed stop pipe");
				if (ready) {
					expect(close(stop[1]) == 0,
					       "the guard test closes its stop writer");
					expect(server_opened(&options,
							     &server) != 0 &&
						       server != NULL,
					       "the guard test socket opens");
					const result_status expected =
						enabled != 0 && capabilities[index] !=
									1u ?
							STATUS_INVALID_ARGUMENT :
							STATUS_OK;
					if (server != NULL)
						expect(server_run(server,
								  engine,
								  tokenizer,
								  stop[0]) ==
							       expected,
						       "fork1 requires capability1 under modes0/1/2; "
						       "fork0 preserves unknown capability behavior");
					expect(close(stop[0]) == 0,
					       "the guard test closes its stop reader");
				}
				server_close(server);
			}
		}
	}
	test_serving_close();
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
	test_serving_set_prefill(0, 0, 0);
}

/* The prefix a request keeps of what its slot ran (serving_cursor.h): a request that ran a long prompt, then one that
 * shares its first tokens; they are kept 3,968 tokens behind what the slot ran, and none 3,969 behind. Then the same
 * prefix behind a request that kept all but the tail of one 3,969 tokens past it and ran a token less: none, for the
 * lag counts from the slot's reach, the longer request's count, not from what the slot ran last. */
static void test_kept_lag(const struct text_tokenizer *tokenizer)
{
	static uint32_t short_ids[CONTEXT], longer_ids[CONTEXT];
	context_text = "the kept lag";
	const uint32_t short_count =
		letters_encoded(tokenizer, LAG_SHORT_CONTENT, short_ids);
	const uint32_t longer_count =
		letters_encoded(tokenizer, LAG_SHORT_CONTENT + 1u, longer_ids);
	uint32_t common = 0;
	while (common < short_count && common < longer_count &&
	       short_ids[common] == longer_ids[common]) {
		common++;
	}
	common = common < short_count ? common : short_count - 1u;
	const uint32_t kept = common - common % KEPT_GRANULE;
	for (uint32_t beyond = 0; beyond < LAG_CASES; beyond++) {
		/* the long request runs kept + lag tokens: its prompt alone, the token drawn is not run */
		const uint32_t long_length = LAG_SHORT_CONTENT + kept +
					     KEPT_LAG + beyond - short_count;
		expect(kept != 0 && kept + KEPT_LAG + beyond < CONTEXT,
		       "room in the context for the long request");
		(void)letters_requested(long_length);
		expect(letters_requested(LAG_SHORT_CONTENT) ==
			       (beyond == 0 ? kept : 0u),
		       beyond == 0 ? "a prefix 3,968 tokens behind is kept" :
				     "a prefix 3,969 tokens behind is not");
	}
	const uint32_t longest =
		LAG_SHORT_CONTENT + kept + KEPT_LAG + 1u - short_count;
	(void)letters_requested(longest);
	expect(letters_requested(longest - 1u) > kept,
	       "a request a letter shorter keeps all but the longer one's tail");
	expect(letters_requested(LAG_SHORT_CONTENT) == 0u,
	       "behind it, a prefix 3,968 tokens behind what the slot ran last but 3,969 behind its reach is not kept");
}

/* A prompt that keeps a prefix before the slot's decoder state and brings too few tokens for a cone of its own reads
 * some of the kept ones again, or all: usage's cached tokens are those it does not read, so that they and the rows it
 * ran are the prompt. Behind a long request, a short one that begins a cone before its end, then one whose cone would
 * begin further back than the windows reach. The same with /metrics, whose counter takes the first one's, and
 * without. */
static void
test_cached_tokens_read_again(const struct text_tokenizer *tokenizer,
			      bool metrics)
{
	static char response[RESPONSE_CAPACITY];
	static uint32_t ids[CONTEXT];
	struct inference_engine *engine = NULL;
	struct running_server running = { .tokenizer = tokenizer };
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = 1,
			      .top_p = 1.0f,
			      .is_seeded = true },
		.metrics = metrics
	};
	context_text =
		metrics ?
			"the cached tokens of a prompt read again, with metrics" :
			"the cached tokens of a prompt read again";
	const uint32_t around =
		letters_encoded(tokenizer, LAG_SHORT_CONTENT, ids) -
		LAG_SHORT_CONTENT;
	const uint32_t long_count = CONTEXT - KEPT_GRANULE,
		       oldest = long_count - KEPT_LAG;
	const uint32_t counts[] = { oldest + AGAIN_CONE + KEPT_GRANULE,
				    oldest + AGAIN_CONE - KEPT_GRANULE };
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
	test_serving_set_cone(AGAIN_CONE);
	test_serving_set_cone_margin(AGAIN_MARGIN);
	expect(test_serving_open(CONTEXT, scripts, SCRIPTS, &engine) ==
		       STATUS_OK,
	       "an engine whose prompts' decoder state begins late opens");
	running.engine = engine;
	if (engine != NULL && server_started(&running, &options)) {
		expect(letters_requested(long_count - around) == 0,
		       "the long request starts cold");
		for (size_t index = 0;
		     index < sizeof(counts) / sizeof(counts[0]); index++) {
			const uint32_t count = counts[index],
				       begin = index == 0 ? count - AGAIN_CONE :
							    0u;
			const uint64_t before = test_serving_rows_seen();
			expect(letters_requested(count - around) == begin &&
				       test_serving_rows_seen() - before ==
					       count - begin,
			       index == 0 ?
				       "the cached tokens end where its rows begin" :
				       "a prompt read from its start has none");
		}
		(void)exchange("GET /metrics HTTP/1.1\r\nHost: x\r\n\r\n",
			       response);
		const char *const counter =
			strstr(response, "\nvllm:prompt_tokens_cached_total{");
		const char *const value =
			counter != NULL ? strstr(counter, "} ") : NULL;
		expect(metrics ?
			       value != NULL && strtoul(value + strlen("} "),
							NULL, DECIMAL_BASE) ==
							counts[0] - AGAIN_CONE :
			       strncmp(response, "HTTP/1.1 404 ",
				       strlen("HTTP/1.1 404 ")) == 0,
		       "the counter of cached prompt tokens, where it is served");
		server_stopped(&running);
	}
	test_serving_close();
	test_serving_set_cone(0);
	test_serving_set_cone_margin(0);
}

/* The thinking prompts for the checkpoint case, made through the same template and tokenizer as the server. */
static uint32_t checkpoint_encoded(const struct text_tokenizer *tokenizer,
				   const char *messages, uint32_t *ids)
{
	static char prompt[LAG_PROMPT_CAPACITY];
	const struct model_prompt_options options = {
		.is_thinking = true,
		.drops_thinking = true,
		.reasoning_effort = CHECKPOINT_REASONING_EFFORT
	};
	size_t prompt_bytes = 0;
	uint32_t count = 0;
	expect(synthetic_render(messages, strlen(messages), NULL, 0, &options,
				prompt, sizeof(prompt),
				&prompt_bytes) == STATUS_OK &&
		       tokenizer_encode(tokenizer, prompt, prompt_bytes, ids,
					CHECKPOINT_CONTEXT,
					&count) == STATUS_OK,
	       "the thinking prompt rendered and encoded");
	return count;
}

/* A long thinking turn fills and wraps the real-size ring. Its prompt alone is retried, then a second user turn
 * omits the earlier assistant's reasoning. Both keep G and run only the new prompt rows, though the old reach stays
 * more than the kept lag beyond them. Byte tokens from a 127-row copy period never draw either end marker. */
static void test_prompt_checkpoint(const struct text_tokenizer *tokenizer)
{
	static char first[CHECKPOINT_MESSAGES_CAPACITY],
		second[CHECKPOINT_MESSAGES_CAPACITY], body[REQUEST_CAPACITY],
		request[REQUEST_CAPACITY], response[RESPONSE_CAPACITY];
	static uint32_t first_ids[CHECKPOINT_CONTEXT],
		second_ids[CHECKPOINT_CONTEXT];
	char content[SESSION_CHARACTERS + 1u];
	struct inference_engine *engine = NULL;
	struct running_server running = { .tokenizer = tokenizer };
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = UINT32_MAX,
			      .top_p = 1.0f,
			      .is_seeded = true }
	};
	context_text = "a prompt checkpoint after a long thinking turn";
	memset(content, 'a', SESSION_CHARACTERS);
	content[SESSION_CHARACTERS] = '\0';
	(void)snprintf(first, sizeof(first),
		       "[{\"role\":\"user\",\"content\":\"%s\"}]", content);
	(void)snprintf(
		second, sizeof(second),
		"[{\"role\":\"user\",\"content\":\"%s\"},"
		"{\"role\":\"assistant\",\"content\":\"ok\"},{\"role\":\"user\",\"content\":\"next\"}]",
		content);
	const uint32_t first_count =
		checkpoint_encoded(tokenizer, first, first_ids);
	const uint32_t second_count =
		checkpoint_encoded(tokenizer, second, second_ids);
	const uint32_t boundary =
		(first_count - 1u) / KEPT_GRANULE * KEPT_GRANULE;
	uint32_t common = 0;
	while (common < first_count && common < second_count &&
	       first_ids[common] == second_ids[common]) {
		common++;
	}
	expect(boundary != 0 && common >= boundary && common < first_count,
	       "dropping thinking changes the prompt after the checkpoint boundary");
	test_serving_set_ring(TEST_MODEL_RING_SLOTS, TEST_MODEL_WINDOW);
	test_serving_set_function_model(true, CHECKPOINT_COPY_PERIOD);
	test_serving_set_engine(1, 1, TEST_SERVING_MOST_ROWS, 0);
	expect(test_serving_open(CHECKPOINT_CONTEXT, scripts, SCRIPTS,
				 &engine) == STATUS_OK,
	       "the engine with a 4,096-slot ring opens");
	running.engine = engine;
	if (engine != NULL && server_started(&running, &options)) {
		(void)snprintf(
			body, sizeof(body),
			"{\"messages\":%s,\"max_tokens\":%u,\"reasoning_effort\":\"high\"}",
			first, CHECKPOINT_GENERATED);
		(void)exchange(chat(request, body), response);
		expect(cached_tokens(response) == 0 &&
			       strstr(response,
				      "\"completion_tokens\":5000,") != NULL,
		       "the first turn generates all 5,000 tokens");
		uint64_t before = test_serving_rows_seen();
		(void)snprintf(
			body, sizeof(body),
			"{\"messages\":%s,\"max_tokens\":1,\"reasoning_effort\":\"high\"}",
			first);
		(void)exchange(chat(request, body), response);
		expect(cached_tokens(response) == boundary &&
			       test_serving_rows_seen() - before ==
				       first_count - boundary,
		       "a retry drops the generated tokens and runs only the rows after G");
		before = test_serving_rows_seen();
		(void)snprintf(
			body, sizeof(body),
			"{\"messages\":%s,\"max_tokens\":1,\"reasoning_effort\":\"high\"}",
			second);
		(void)exchange(chat(request, body), response);
		expect(cached_tokens(response) == boundary &&
			       test_serving_rows_seen() - before ==
				       second_count - boundary,
		       "the next user turn omits earlier reasoning and runs only the rows after G");
		server_stopped(&running);
	}
	test_serving_close();
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
	test_serving_set_ring(TEST_SERVING_STATE_POSITIONS,
			      TEST_SERVING_WINDOW);
	test_serving_set_function_model(false, 0);
}

static void test_draft_usage(const struct text_tokenizer *tokenizer)
{
	static const char *const modes[] = { "compact", "none", "full" };
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		body[REQUEST_CAPACITY];
	struct inference_engine *engine = NULL;
	context_text =
		"release draft usage over HTTP and SSE, including stop strings";
	test_serving_set_engine(1, 1, LINEAR_MAXIMUM_ROWS,
				TEST_MODEL_DRAFT_BLOCK);
	expect(test_serving_open(CONTEXT, scripts, SCRIPTS, &engine) ==
		       STATUS_OK,
	       "usage engine opens");
	struct running_server running = { .engine = engine,
					  .tokenizer = tokenizer };
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = UINT32_MAX,
			      .top_p = 1.0f,
			      .is_seeded = true }
	};
	if (engine != NULL && server_started(&running, &options)) {
		(void)exchange(
			chat(request,
			     "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
			     "\"seed\":0,\"stop\":\"i\"}"),
			response);
		expect(strstr(response, "\"content\":\"H\"") != NULL &&
			       strstr(response, "\"finish_reason\":\"stop\"") !=
				       NULL &&
			       strstr(response,
				      "\"anemone_draft\":{\"version\":1,\"command\":{\"drawing_rounds\":") !=
				       NULL &&
			       strstr(response,
				      "\"total\":{\"drawing_rounds\":") ==
				       NULL &&
			       strstr(response, "\"confidence\":") == NULL,
		       "the zero-initialized server default is compact");
		for (size_t mode = 0; mode < sizeof(modes) / sizeof(modes[0]);
		     mode++) {
			uint64_t whole_generated = 0;
			for (uint32_t transport = 0;
			     transport < REPLY_TRANSPORTS; transport++) {
				(void)snprintf(
					body, sizeof(body),
					"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"seed\":2,"
					"\"stop\":\"l\",\"stream\":%s,\"stream_options\":{\"include_usage\":true},"
					"\"anemone_draft_usage\":\"%s\"}",
					transport == 0 ? "false" : "true",
					modes[mode]);
				(void)exchange(chat(request, body), response);
				const struct json_value usage =
					reply_usage(response);
				const struct json_value draft =
					live_member(usage, "anemone_draft");
				const struct json_value command =
					live_member(draft, "command");
				const uint64_t generated = live_integer(
					usage, "completion_tokens");
				expect(strstr(response,
					      "\"finish_reason\":\"stop\"") !=
						       NULL &&
					       live_integer(
						       live_member(
							       usage,
							       "completion_tokens_details"),
						       "reasoning_tokens") == 0,
				       "draft telemetry mode preserves stopped output and zero reasoning usage");
				if (transport == 0) {
					whole_generated = generated;
				} else {
					expect(generated == whole_generated &&
						       strstr(response,
							      "data: [DONE]") !=
							       NULL,
					       "whole and streamed stopped answers retain identical completion usage");
				}
				if (strcmp(modes[mode], "none") == 0) {
					expect(draft.text == NULL,
					       "none omits the draft extension entirely");
				} else {
					expect(live_integer(draft, "version") ==
							       1 &&
						       live_integer(
							       command,
							       "drawing_rounds") >
							       0 &&
						       live_member(command,
								   "sources")
								       .text !=
							       NULL,
					       "command counters remain available");
					const bool full = strcmp(modes[mode],
								 "full") == 0;
					expect((live_member(draft, "total")
							.text != NULL) ==
							       full &&
						       (live_member(command,
								    "confidence")
								.text !=
							NULL) == full,
					       "only explicit full usage exposes global totals and confidence arrays");
				}
			}
		}
		server_stopped(&running);
	}
	test_serving_close();
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
}

static volatile sig_atomic_t reload_writer = -1;

static void reload_signal(int signal_number)
{
	const int saved_errno = errno;
	const unsigned char notification = (unsigned char)signal_number;
	const ssize_t written =
		write((int)reload_writer, &notification, sizeof(notification));
	(void)written;
	errno = saved_errno;
}

static void named_get(char *request, const char *route, const char *key,
		      char *response)
{
	(void)snprintf(request, REQUEST_CAPACITY,
		       "GET %s HTTP/1.1\r\nHost: x\r\n"
		       "Authorization: Bearer %s\r\n\r\n",
		       route, key);
	(void)exchange(request, response);
}

static void named_file_replace(const char *path,
			       char keys[NAMED_USERS][SERVER_NAMED_KEY_BYTES])
{
	const int descriptor = open(path, O_WRONLY | O_TRUNC);
	expect(descriptor >= 0, "open fixture replacement");
	for (uint32_t index = 0; index < NAMED_USERS; index++) {
		expect(descriptor >= 0 &&
			       write(descriptor, keys[index],
				     strlen(keys[index])) ==
				       (ssize_t)strlen(keys[index]) &&
			       write(descriptor, "\n", 1) == 1,
		       "write generated user key");
	}
	expect(descriptor >= 0 && close(descriptor) == 0, "replacement closed");
}

static size_t named_post(char *request, const char *key, uint32_t limit)
{
	char body[FAIR_BODY_CAPACITY];
	(void)snprintf(
		body, sizeof(body),
		"{\"messages\":[{\"role\":\"user\",\"content\":\"fairness\"}],"
		"\"seed\":3,\"max_tokens\":%u,\"stream\":true}",
		limit);
	(void)snprintf(
		request, REQUEST_CAPACITY,
		"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
		"Authorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
		key, strlen(body), body);
	const char *const end = strstr(request, "\r\n\r\n");
	return end != NULL ? (size_t)(end - request) + strlen("\r\n\r\n") : 0;
}

static struct json_value named_user(struct json_value document,
				    const char *name)
{
	const struct json_value users =
		live_member(live_member(document, "global"), "users");
	struct json_value user = { 0 };
	for (size_t cursor = users.begin;
	     json_next(users, &cursor, NULL, &user);) {
		if (live_string(user, "user", name)) {
			return user;
		}
	}
	return (struct json_value){ 0 };
}

static bool named_active(struct json_value document, const char *name,
			 uint32_t limit)
{
	const struct json_value requests = live_member(document, "requests");
	struct json_value request = { 0 };
	for (size_t cursor = requests.begin;
	     json_next(requests, &cursor, NULL, &request);) {
		const struct json_value identity =
			live_member(request, "identity");
		if (live_string(identity, "user", name) &&
		    live_integer(identity, "max_tokens") == limit &&
		    !live_string(live_member(request, "timeline"), "phase",
				 "queued")) {
			return true;
		}
	}
	return false;
}

/* The dispatcher's exact pending-tag rules, without clock or worker scheduling assumptions. Actual successful
 * save/load transfers and their zero waiting counts are checked by test_session_directory. */
static void test_snapshot_fifo_selection(void)
{
	enum { ALICE_FIRST, ALICE_NEXT, BOB_FIRST, WAITING_CASES };
	enum { OTHER_TAG = WAITING_CASES };
	struct http_server *const server = calloc(1, sizeof(*server));
	context_text = "per-user FIFO selection during snapshot prerequisites";
	expect(server != NULL, "snapshot queue records allocate");
	if (server == NULL) {
		return;
	}
	uint32_t token = 0, user = UINT32_MAX;
	server->description.session_slot_count = TEST_SERVING_MOST_SLOTS;
	server->model = test_engine_model_numbers;
	expect(server_tables(server) == STATUS_OK, "the run's tables");
	server->live.user_count = FAIR_USER_COUNT;
	(void)snprintf(server->live.users[0].user, SERVER_USER_BYTES, "%s",
		       "alice");
	(void)snprintf(server->live.users[1].user, SERVER_USER_BYTES, "%s",
		       "bob");
	server->waiting_count = WAITING_CASES;
	for (uint32_t index = 0; index < WAITING_CASES; index++) {
		server->waiting[index] = index;
		server->connections[index].waiting_snapshot_slot =
			NO_WAITING_SNAPSHOT;
		(void)snprintf(server->connections[index].live.user,
			       SERVER_USER_BYTES, "%s",
			       index == BOB_FIRST ? "bob" : "alice");
	}
	server->last_waiting_user = 0;
	expect(server_next_waiting(server, NO_CONNECTION, &user) == BOB_FIRST &&
		       user == 1,
	       "the next user overtakes the previous user's older FIFO head");
	server->last_waiting_user = 1;
	server->connections[ALICE_FIRST].waiting_snapshot_slot = 0;
	server->connections[ALICE_FIRST].waiting_snapshot_tag = 1;
	server->active[0] = (struct active_command){
		.token_ids = &token, .request_tag = 1, .operation = SESSION_SAVE
	};
	expect(server_next_waiting(server, NO_CONNECTION, &user) == BOB_FIRST &&
		       user == 1,
	       "pending save blocks its user's head and later requests, while another user stays eligible");
	/* A load alone may be passed, by a different explicit session. */
	struct cache_namespace *const one =
		&server->connections[ALICE_FIRST].cache_namespace;
	struct cache_namespace *const two =
		&server->connections[ALICE_NEXT].cache_namespace;
	one->has_session = one->byte_count = 1;
	*two = *one;
	two->bytes[0] = 1;
	server->active[0].operation = SESSION_LOAD;
	expect(server_next_waiting(server, NO_CONNECTION, &user) == BOB_FIRST,
	       "a load keeps its place by default");
	server->queue_pass_loads = SERVER_PASS_LOADS;
	expect(server_next_waiting(server, NO_CONNECTION, &user) == ALICE_NEXT,
	       "another session can pass a load");
	*two = *one;
	expect(server_next_waiting(server, NO_CONNECTION, &user) == BOB_FIRST,
	       "the same session cannot pass its earlier turn");
	two->bytes[0] = 1;
	server->active[1] = (struct active_command){
		.token_ids = &token, .cache_namespace = *two
	};
	/* past a load with a slot free: the served case (turns_in_order) has two slots, and a load holds one */
	expect(server_next_waiting(server, NO_CONNECTION, &user) == BOB_FIRST,
	       "the same session cannot overlap its active turn");
	server->active[1] = (struct active_command){ 0 };
	*two = (struct cache_namespace){ 0 };
	expect(server_next_waiting(server, NO_CONNECTION, &user) == BOB_FIRST,
	       "a request without a session cannot pass");
	*two = *one;
	two->bytes[0] = 1;
	server->active[0].operation = SESSION_SAVE;
	expect(server_next_waiting(server, NO_CONNECTION, &user) == BOB_FIRST,
	       "a save keeps its place");
	server->queue_pass_loads = 0;
	*one = *two = (struct cache_namespace){ 0 };
	server->connections[BOB_FIRST].waiting_snapshot_slot = 1;
	server->connections[BOB_FIRST].waiting_snapshot_tag = 0;
	server->active[1] = (struct active_command){
		.token_ids = &token, .request_tag = 0, .operation = SESSION_LOAD
	};
	user = UINT32_MAX;
	expect(server_next_waiting(server, NO_CONNECTION, &user) ==
			       WAITING_CASES &&
		       user == UINT32_MAX,
	       "all blocked FIFO heads stop dispatch without publishing a user or spinning");
	server->waiting[0] = ALICE_NEXT;
	server->waiting[1] = BOB_FIRST;
	server->waiting_count = FAIR_USER_COUNT;
	expect(server_next_waiting(server, NO_CONNECTION, &user) == 0 &&
		       user == 0,
	       "cancelling a snapshot waiter releases its user's next head while the orphaned transfer finishes");
	server->waiting[0] = ALICE_FIRST;
	server->active[0] =
		(struct active_command){ .connection = NO_CONNECTION };
	server->connections[BOB_FIRST].waiting_snapshot_slot =
		NO_WAITING_SNAPSHOT;
	server->active[1] =
		(struct active_command){ .connection = NO_CONNECTION };
	server->last_waiting_user = 0;
	server->connections[ALICE_FIRST].waiting_snapshot_slot =
		WAITING_SNAPSHOT_READY;
	expect(server_next_waiting(server, NO_CONNECTION, &user) == 0 &&
		       user == 0,
	       "successful SAVE resumes the same granted turn through any following LOAD to generation");
	server->connections[ALICE_FIRST].waiting_snapshot_slot =
		NO_WAITING_SNAPSHOT;
	expect(server_next_waiting(server, NO_CONNECTION, &user) == 1 &&
		       user == 1,
	       "a failed SAVE clears its prerequisite without granting continuation priority");
	server->connections[ALICE_FIRST].waiting_snapshot_slot =
		WAITING_SNAPSHOT_READY;
	expect(server_next_waiting(server, NO_CONNECTION, &user) == 0 &&
		       user == 0 && server->last_waiting_user == 0,
	       "successful LOAD resumes its granted turn before B can overwrite the ready prefix");
	server->last_waiting_user = 1;
	server->slot_read_leased[0] = true;
	expect(server_next_waiting(server, NO_CONNECTION, &user) == 1 &&
		       user == 1,
	       "a granted slot that is read for another keeps its turn, and the user's queue waits for it");
	server->slot_read_leased[0] = false;
	server->active[0] = (struct active_command){ .token_ids = &token,
						     .request_tag = OTHER_TAG };
	expect(server_next_waiting(server, NO_CONNECTION, &user) == 0 &&
		       user == 0,
	       "a granted slot that another request took is no grant: its request is tried again");
	server->waiting[1] = ALICE_NEXT;
	expect(server_next_waiting(server, ALICE_FIRST, &user) == 1 &&
		       user == 0,
	       "nor does it hold the user's later request back while the first waits for the pool's room");
	server->active[0].token_ids = NULL;
	expect(server_next_waiting(server, ALICE_FIRST, &user) ==
		       FAIR_USER_COUNT,
	       "a grant whose slot is free holds it back");
	server->waiting[1] = BOB_FIRST;
	server->active[0] =
		(struct active_command){ .connection = NO_CONNECTION };
	server->last_waiting_user = 0;
	server->connections[ALICE_FIRST].waiting_snapshot_slot =
		NO_WAITING_SNAPSHOT;
	expect(server_next_waiting(server, NO_CONNECTION, &user) == 1 &&
		       user == 1,
	       "a failed LOAD clears its prerequisite without granting continuation priority");
	server->connections[ALICE_FIRST].waiting_snapshot_slot =
		WAITING_SNAPSHOT_READY;
	server->waiting[0] = BOB_FIRST;
	server->waiting_count = 1;
	expect(server_next_waiting(server, NO_CONNECTION, &user) == 0 &&
		       user == 1,
	       "cancelling a ready LOAD continuation releases its prepared slot and queue place");
	expect(server_next_waiting(NULL, NO_CONNECTION, &user) ==
			       SERVER_MOST_WAITING &&
		       server_next_waiting(server, NO_CONNECTION, NULL) ==
			       SERVER_MOST_WAITING,
	       "the internal dispatch probe refuses missing pointers");
	server_tables_free(server);
	free(server);
}

#define QUEUE_MOST_TOKENS 4400u
/* --queue_overtakes: where a request joins its user's waiting ones, by the tokens it has to read. */
static void test_queue_overtakes(void)
{
	/* Long, Middle, Short, Tiny, Held by the slot; Bob's, the others are alice's */
	static const char names[] = "LMSTHB";
	enum { HELD = 4, JOINED = sizeof(names) - 1 };
	static const uint32_t lengths[JOINED] = {
		4000, 1900, 1000, 400, QUEUE_MOST_TOKENS, 10
	};
	static uint32_t tokens[JOINED][QUEUE_MOST_TOKENS],
		held[QUEUE_MOST_TOKENS];
	struct http_server *const server = calloc(1, sizeof(*server));
	context_text = "the queue: shorter requests pass longer ones";
	expect(server != NULL, "queue records allocate");
	if (server == NULL)
		return;
	server->description.session_slot_count = 1;
	server->description.context_token_limit = QUEUE_MOST_TOKENS;
	server->model = test_engine_model_numbers;
	expect(server_tables(server) == STATUS_OK, "the run's tables");
	for (uint32_t index = 0; index < JOINED; index++) {
		struct connection *const own = &server->connections[index];
		for (uint32_t token = 0; token < lengths[index]; token++)
			tokens[index][token] = index + 1u;
		own->token_ids = tokens[index];
		own->token_count = lengths[index];
		(void)snprintf(own->live.user, SERVER_USER_BYTES, "%s",
			       names[index] == 'B' ? "bob" : "alice");
	}
	static const struct {
		const char *what, *joins, *order;
		uint32_t overtakes;
		bool is_moving; /* the first one's snapshot is on its way */
	} cases[] = {
		{ "off, the order they came in", "LST", "LST", 0, false },
		{ "shortest first", "LSMT", "TSML", SERVER_MOST_WAITING,
		  false },
		{ "passed as often as allowed, then no more", "LST", "SLT", 1,
		  false },
		{ "another user's place does not matter", "BLBS", "BSLB", 1,
		  false },
		{ "none passes one whose session is on its way",
		  "LS", "LS", SERVER_MOST_WAITING, true },
		{ "what a slot holds is not to be read", "SH", "HS", 1, false },
	};
	memcpy(held, tokens[HELD], sizeof(held));
	server->histories = held; /* the run's own, not of server_tables */
	server->slot_histories[0] = (struct slot_history){
		.token_count = QUEUE_MOST_TOKENS,
		.processed_count = QUEUE_MOST_TOKENS,
		.reach_count = QUEUE_MOST_TOKENS,
	};
	for (uint32_t row = 0; row < sizeof(cases) / sizeof(cases[0]); row++) {
		const size_t count = strlen(cases[row].joins);
		char order[JOINED] = { 0 };
		server->waiting_count = 0;
		server->queue_overtakes = cases[row].overtakes;
		for (size_t entry = 0; entry < count; entry++) {
			const uint32_t index =
				(uint32_t)(strchr(names,
						  cases[row].joins[entry]) -
					   names);
			server->connections[index].waiting_snapshot_slot =
				entry == 0 && cases[row].is_moving ?
					0 :
					NO_WAITING_SNAPSHOT;
			server_waiting_joined(server, index);
		}
		for (uint32_t entry = 0; entry < server->waiting_count; entry++)
			order[entry] = names[server->waiting[entry]];
		expect(strcmp(order, cases[row].order) == 0, cases[row].what);
	}
	server_tables_free(server);
	free(server);
}

/* Shorter requests keep coming faster than the one slot takes them: the long one is passed as often as allowed and then
 * comes next of its user's, and the other user's requests neither pass it nor lose a turn. */
static void test_queue_overtakes_most(void)
{
	enum { ROUNDS = 8, LONG = 0, USERS = 2, MOST = 2 };
	static uint32_t tokens[QUEUE_MOST_TOKENS];
	static const char *const users[USERS] = { "alice", "bob" };
	uint32_t turns[MOST + 1][ROUNDS];
	context_text = "the queue: how often a long request is passed";
	for (uint32_t overtakes = 0; overtakes <= MOST; overtakes++) {
		struct http_server *const server = calloc(1, sizeof(*server));
		expect(server != NULL, "queue records allocate");
		if (server == NULL)
			return;
		server->description.session_slot_count = 1;
		server->description.context_token_limit = QUEUE_MOST_TOKENS;
		server->model = test_engine_model_numbers;
		server->queue_depth = SERVER_MOST_WAITING;
		server->queue_overtakes = overtakes;
		expect(server_tables(server) == STATUS_OK, "the run's tables");
		server->live.user_count = USERS;
		for (uint32_t user = 0; user < USERS; user++)
			(void)snprintf(server->live.users[user].user,
				       SERVER_USER_BYTES, "%s", users[user]);
		server->last_waiting_user = USERS - 1u; /* alice's turn */
		uint32_t passed = 0, others = 0, long_turn = ROUNDS;
		for (uint32_t round = 0; round < ROUNDS; round++) {
			for (uint32_t joins = round == 0 ? 0 : 1;
			     joins <= USERS; joins++) {
				/* the long one, then a short one of each user a round */
				const uint32_t index =
					joins == 0 ? LONG :
						     round * USERS + joins;
				struct connection *const own =
					&server->connections[index];
				own->token_ids = tokens;
				own->token_count =
					joins == 0 ? QUEUE_MOST_TOKENS : 1u;
				own->waiting_snapshot_slot =
					NO_WAITING_SNAPSHOT;
				(void)snprintf(own->live.user,
					       SERVER_USER_BYTES, "%s",
					       users[joins == USERS ? 1 : 0]);
				server_waiting_joined(server, index);
			}
			uint32_t user = 0;
			const uint32_t place = server_next_waiting(
				server, NO_CONNECTION, &user);
			expect(place < server->waiting_count,
			       "a request is next");
			if (place >= server->waiting_count)
				break;
			turns[overtakes][round] = user;
			server->last_waiting_user = user;
			if (server->waiting[place] == LONG)
				long_turn = round;
			passed += long_turn == ROUNDS && user == 0 ? 1u : 0u;
			others += long_turn == ROUNDS && user == 1 ? 1u : 0u;
			memmove(server->waiting + place,
				server->waiting + place + 1u,
				(--server->waiting_count - place) *
					sizeof(server->waiting[0]));
		}
		expect(long_turn < ROUNDS && passed == overtakes &&
			       others == overtakes,
		       "passed as often as allowed, then next of its user's");
		expect(memcmp(turns[overtakes], turns[0], sizeof(turns[0])) ==
			       0,
		       "the users' turns are the same with any allowance");
		server_tables_free(server);
		free(server);
	}
}

/* One username may use every engine slot, while its waiting cap leaves room for a periodic second user.
 * Cancelling one original command must dispatch B before A's older queued head; cancelling B then dispatches
 * A's head, proving FIFO within A and alternating turns without any active-slot quota. */
static void test_user_fairness(const struct text_tokenizer *tokenizer)
{
	static const char *const names[NAMED_USERS] = { "alice", "bob", "ops" };
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		late_request[REQUEST_CAPACITY];
	char keys[NAMED_USERS][SERVER_NAMED_KEY_BYTES] = { { 0 } };
	char original[SERVER_NAMED_KEY_BYTES], path[sizeof(KEY_FILE_PATTERN)];
	int clients[QUEUED_CLIENTS];
	uint32_t client_count = 0;
	struct inference_engine *engine = NULL;
	context_text =
		"per-user admission caps, FIFO and periodic-user round-robin";
	key_file_write(path, "", OWNER_ONLY);
	for (uint32_t index = 0; index < NAMED_USERS; index++) {
		expect(server_key_generate(names[index], keys[index]) ==
			       STATUS_OK,
		       "fairness fixture key");
	}
	named_file_replace(path, keys);
	test_serving_set_engine(TEST_SERVING_MOST_SLOTS, 1, TEST_SERVING_ROWS,
				0);
	expect(test_serving_open(CONTEXT, scripts, SCRIPTS, &engine) ==
		       STATUS_OK,
	       "fairness host engine opens");
	struct running_server running = { .engine = engine,
					  .tokenizer = tokenizer };
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.key_file = path,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = UINT32_MAX,
			      .top_p = 1.0f,
			      .is_seeded = true }
	};
	const uint32_t cap =
		SERVER_DEFAULT_QUEUE_DEPTH / SERVER_USER_QUEUE_FRACTION;
	if (engine != NULL && server_started(&running, &options)) {
		test_serving_set_step_delay(SLOW_STEP_NANOSECONDS);
		(void)named_post(request, keys[0], LONG_SCRIPT);
		for (uint32_t slot = 0; slot < TEST_SERVING_MOST_SLOTS;
		     slot++) {
			clients[client_count] = connected();
			sent(clients[client_count++], request);
		}
		pause_for(SETTLE_NANOSECONDS);
		named_get(request, "/v1/anemone/stats", keys[NAMED_USERS - 1u],
			  response);
		expect(live_integer(live_member(live_document(response),
						"global"),
				    "slots_busy") == TEST_SERVING_MOST_SLOTS,
		       "one user holds all slots with no active cap");
		for (uint32_t queued = 0; queued + 1u < cap; queued++) {
			(void)named_post(request, keys[0],
					 FAIR_QUEUED_TOKEN_LIMIT + queued);
			clients[client_count] = connected();
			sent(clients[client_count++], request);
		}
		const size_t late_head = named_post(late_request, keys[0],
						    FAIR_QUEUED_TOKEN_LIMIT);
		const int late = connected();
		sent_bytes(late, late_request, late_head);
		pause_for(SETTLE_NANOSECONDS);
		expect(late_head != 0 && nothing_received(late),
		       "partial body accepted below the per-user cap");
		(void)named_post(request, keys[0],
				 FAIR_QUEUED_TOKEN_LIMIT + cap - 1u);
		clients[client_count] = connected();
		sent(clients[client_count++], request);
		pause_for(SETTLE_NANOSECONDS);
		sent(late, late_request + late_head);
		(void)received(late, response, sizeof(response));
		expect(strncmp(response, "HTTP/1.1 503 ",
			       strlen("HTTP/1.1 503 ")) == 0 &&
			       strstr(response, "Retry-After: ") != NULL,
		       "late body is refused at the exact per-user cap");
		expect(late < 0 || close(late) == 0,
		       "late fairness connection closed");
		const size_t early_head =
			named_post(request, keys[0], FAIR_QUEUED_TOKEN_LIMIT);
		const int early = connected();
		sent_bytes(early, request, early_head);
		(void)received(early, response, sizeof(response));
		expect(strncmp(response, "HTTP/1.1 503 ",
			       strlen("HTTP/1.1 503 ")) == 0 &&
			       strstr(response, "Retry-After: ") != NULL,
		       "per-user cap refuses a head before its body");
		expect(early < 0 || close(early) == 0,
		       "early fairness connection closed");
		for (uint32_t round = 0; round < FAIR_ROUNDS; round++) {
			(void)named_post(request, keys[1], LONG_SCRIPT);
			const int bob = connected();
			sent(bob, request);
			pause_for(SETTLE_NANOSECONDS);
			named_get(request, "/v1/anemone/stats",
				  keys[NAMED_USERS - 1u], response);
			struct json_value document = live_document(response);
			expect(live_integer(live_member(document, "global"),
					    "user_queue_depth") == cap &&
				       live_integer(named_user(document,
							       names[0]),
						    "queued_requests") == cap &&
				       live_integer(named_user(document,
							       names[1]),
						    "queued_requests") == 1,
			       "B is admitted beside A's full per-user queue and per-user waiting counts are exact");
			expect(close(clients[round]) == 0,
			       "one original A command disconnects");
			clients[round] = -1;
			pause_for(SETTLE_NANOSECONDS);
			named_get(request, "/v1/anemone/stats",
				  keys[NAMED_USERS - 1u], response);
			document = live_document(response);
			expect(named_active(document, names[1], LONG_SCRIPT) &&
				       live_integer(named_user(document,
							       names[0]),
						    "queued_requests") == cap &&
				       live_integer(named_user(document,
							       names[1]),
						    "queued_requests") == 0,
			       "B dispatches next, ahead of A's older queued head");
			expect(bob < 0 || close(bob) == 0,
			       "B command disconnects");
			pause_for(SETTLE_NANOSECONDS);
			named_get(request, "/v1/anemone/stats",
				  keys[NAMED_USERS - 1u], response);
			document = live_document(response);
			expect(named_active(document, names[0],
					    FAIR_QUEUED_TOKEN_LIMIT + round) &&
				       live_integer(
					       named_user(document, names[0]),
					       "queued_requests") == cap - 1u,
			       "A dispatches its own FIFO head after B's final event");
			(void)named_post(request, keys[0],
					 FAIR_QUEUED_TOKEN_LIMIT + cap + round);
			clients[client_count] = connected();
			sent(clients[client_count++], request);
			pause_for(SETTLE_NANOSECONDS);
		}
		memcpy(original, keys[0], sizeof(original));
		expect(server_key_generate("carol", keys[0]) == STATUS_OK,
		       "new username for reload");
		named_file_replace(path, keys);
		const unsigned char reload = SIGHUP;
		expect(write(running.stop[1], &reload, sizeof(reload)) ==
			       (ssize_t)sizeof(reload),
		       "reload queued identities");
		pause_for(SETTLE_NANOSECONDS);
		named_get(request, "/v1/models", original, response);
		expect(strncmp(response, "HTTP/1.1 401 ",
			       strlen("HTTP/1.1 401 ")) == 0,
		       "old key revoked while A waits");
		named_get(request, "/v1/anemone/stats", keys[NAMED_USERS - 1u],
			  response);
		expect(live_integer(named_user(live_document(response),
					       names[0]),
				    "queued_requests") == cap,
		       "removed user's queued requests retain their original identity and quota");
		for (uint32_t index = 0; index < client_count; index++) {
			expect(clients[index] < 0 || close(clients[index]) == 0,
			       "fairness fixture client closes");
		}
		pause_for(SETTLE_NANOSECONDS);
		named_get(request, "/v1/anemone/stats", keys[NAMED_USERS - 1u],
			  response);
		const struct json_value document = live_document(response);
		expect(live_integer(live_member(document, "global"),
				    "queued_requests") == 0 &&
			       live_integer(named_user(document, names[0]),
					    "queued_requests") == 0 &&
			       live_integer(named_user(document, names[1]),
					    "queued_requests") == 0,
		       "queued disconnects and active final events leave no waiting quota debt after reload");
		server_stopped(&running);
	}
	test_serving_set_step_delay(0);
	test_serving_close();
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
	expect(unlink(path) == 0, "fairness fixture key file removed");
}

static void test_named_users(const struct text_tokenizer *tokenizer)
{
	static const char *const names[NAMED_USERS] = { "alice_dev", "bob",
							"ops" };
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY];
	char keys[NAMED_USERS][SERVER_NAMED_KEY_BYTES] = { { 0 } };
	char original[SERVER_NAMED_KEY_BYTES];
	char path[sizeof(KEY_FILE_PATTERN)];
	struct inference_engine *engine = NULL;
	context_text =
		"three concurrent named users, stats ACL and SIGHUP reload";
	key_file_write(path, "", OWNER_ONLY);
	for (uint32_t index = 0; index < NAMED_USERS; index++) {
		expect(server_key_generate(names[index], keys[index]) ==
			       STATUS_OK,
		       "generate fixture key");
	}
	memcpy(original, keys[0], sizeof(original));
	named_file_replace(path, keys);
	test_serving_set_engine(TEST_SERVING_MOST_SLOTS, 1, TEST_SERVING_ROWS,
				0);
	expect(test_serving_open(CONTEXT, scripts, SCRIPTS, &engine) ==
		       STATUS_OK,
	       "four-slot host engine opens");
	test_serving_set_step_delay(SLOW_STEP_NANOSECONDS);
	struct running_server running = { .engine = engine,
					  .tokenizer = tokenizer };
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.key_file = path,
		.stats_users = "ops,bob",
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = UINT32_MAX,
			      .top_p = 1.0f,
			      .is_seeded = true }
	};
	if (engine != NULL && server_started(&running, &options)) {
		struct sigaction before,
			action = { .sa_handler = reload_signal };
		reload_writer = running.stop[1];
		expect(sigemptyset(&action.sa_mask) == 0 &&
			       sigaction(SIGHUP, &action, &before) == 0,
		       "SIGHUP sends a notification through the production pipe protocol");
		int clients[NAMED_USERS];
		static const char body[] =
			"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
			"\"seed\":3,\"max_tokens\":128}";
		for (uint32_t index = 0; index < NAMED_USERS; index++) {
			clients[index] = connected();
			(void)snprintf(
				request, sizeof(request),
				"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
				"Authorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
				keys[index], strlen(body), body);
			sent(clients[index], request);
		}
		bool concurrent = false;
		for (uint32_t attempt = 0;
		     !concurrent && attempt < RELOAD_ATTEMPTS; attempt++) {
			named_get(request, "/v1/anemone/stats",
				  keys[NAMED_USERS - 1u], response);
			const struct json_value document =
				live_document(response);
			concurrent =
				live_integer(live_member(document, "global"),
					     "slots_busy") == NAMED_USERS;
			if (!concurrent) {
				pause_for(LEAVING_STEP_NANOSECONDS);
			}
		}
		expect(concurrent,
		       "all three users occupy engine slots at once");
		struct json_value document = live_document(response);
		struct json_value array = live_member(document, "requests"),
				  item;
		uint32_t count = 0;
		for (size_t cursor = array.begin;
		     json_next(array, &cursor, NULL, &item);) {
			bool known = false;
			for (uint32_t index = 0; index < NAMED_USERS; index++) {
				known = known ||
					live_string(live_member(item,
								"identity"),
						    "user", names[index]);
			}
			expect(known,
			       "concurrent request has its authenticated username");
			count++;
		}
		expect(count == NAMED_USERS,
		       "three request identities in JSON");
		array = live_member(live_member(document, "global"), "users");
		for (size_t cursor = array.begin;
		     json_next(array, &cursor, NULL, &item);) {
			expect(live_integer(item, "concurrent_requests") == 1,
			       "each user owns one concurrent request");
		}
		named_get(request, "/v1/anemone/stats", keys[1], response);
		expect(strncmp(response, "HTTP/1.1 200 ",
			       strlen("HTTP/1.1 200 ")) == 0,
		       "second username in comma-separated ACL is admitted");
		named_get(request, "/v1/anemone/stats", keys[0], response);
		expect(strncmp(response, "HTTP/1.1 403 ",
			       strlen("HTTP/1.1 403 ")) == 0,
		       "valid unlisted user gets 403");
		named_get(request, "/v1/models", keys[0], response);
		expect(strncmp(response, "HTTP/1.1 200 ",
			       strlen("HTTP/1.1 200 ")) == 0,
		       "ACL affects only stats");
		expect(server_key_generate("carol", keys[0]) == STATUS_OK,
		       "generate replacement user");
		named_file_replace(path, keys);
		expect(raise(SIGHUP) == 0, "deliver SIGHUP");
		bool replaced = false;
		for (uint32_t attempt = 0;
		     !replaced && attempt < RELOAD_ATTEMPTS; attempt++) {
			named_get(request, "/v1/models", keys[0], response);
			replaced = strncmp(response, "HTTP/1.1 200 ",
					   strlen("HTTP/1.1 200 ")) == 0;
			if (!replaced) {
				pause_for(LEAVING_STEP_NANOSECONDS);
			}
		}
		expect(replaced, "replacement user admitted after reload");
		named_get(request, "/v1/models", original, response);
		expect(strncmp(response, "HTTP/1.1 401 ",
			       strlen("HTTP/1.1 401 ")) == 0,
		       "removed key is revoked");
		const int bad_file = open(path, O_WRONLY | O_TRUNC);
		expect(bad_file >= 0 &&
			       write(bad_file, "bad\ninvalid\n",
				     sizeof("bad\ninvalid\n") - 1u) ==
				       (ssize_t)(sizeof("bad\ninvalid\n") -
						 1u) &&
			       close(bad_file) == 0,
		       "write invalid replacement");
		expect(raise(SIGHUP) == 0, "deliver failing reload");
		pause_for(SETTLE_NANOSECONDS);
		named_get(request, "/v1/models", keys[0], response);
		expect(strncmp(response, "HTTP/1.1 200 ",
			       strlen("HTTP/1.1 200 ")) == 0,
		       "failed reload keeps old set");
		for (uint32_t index = 0; index < NAMED_USERS; index++) {
			(void)received(clients[index], response,
				       sizeof(response));
			expect(strstr(response, "\"completion_tokens\":128,") !=
					       NULL &&
				       close(clients[index]) == 0,
			       "in-flight request completes across both reloads");
		}
		named_get(request, "/v1/anemone/stats", keys[NAMED_USERS - 1u],
			  response);
		document = live_document(response);
		array = live_member(live_member(document, "global"), "users");
		uint32_t served = 0;
		uint64_t prompt_total = 0, cached_total = 0,
			 generated_total = 0;
		for (size_t cursor = array.begin;
		     json_next(array, &cursor, NULL, &item);) {
			served +=
				(uint32_t)live_integer(item, "served_requests");
			prompt_total += live_integer(item, "prompt_tokens");
			cached_total += live_integer(item, "cached_tokens");
			generated_total +=
				live_integer(item, "generated_tokens");
			expect(live_integer(item, "concurrent_requests") == 0,
			       "no concurrency remains after completion");
			if (live_string(item, "user", names[0])) {
				expect(live_integer(item, "served_requests") ==
						       1 &&
					       live_integer(item, "refused") ==
						       1 &&
					       live_integer(
						       item,
						       "generated_tokens") ==
						       NAMED_GENERATED_LIMIT &&
					       live_integer(item,
							    "prompt_tokens") >
						       0,
				       "retired user's lifetime totals persist");
			}
		}
		expect(served == NAMED_USERS, "per-user served totals agree");
		const struct json_value global =
			live_member(document, "global");
		expect(prompt_total == live_integer(global, "prompt_tokens") &&
			       cached_total ==
				       live_integer(global, "cached_tokens") &&
			       generated_total ==
				       live_integer(global, "generated_tokens"),
		       "user token totals equal engine totals");
		array = live_member(document, "finished");
		count = 0;
		for (size_t cursor = array.begin;
		     json_next(array, &cursor, NULL, &item);) {
			const struct json_value identity =
				live_member(item, "identity");
			bool known = false;
			for (uint32_t index = 0; index < NAMED_USERS; index++) {
				known = known || live_string(identity, "user",
							     names[index]);
			}
			expect(known,
			       "finished ring retains the original authenticated username");
			count++;
		}
		expect(count == NAMED_USERS,
		       "all three identities retained in finished ring");
		for (uint32_t index = 0; index < NAMED_USERS; index++) {
			expect(strstr(response, keys[index]) == NULL,
			       "no key in snapshot");
		}
		expect(strstr(response, original) == NULL,
		       "no old key in snapshot");
		expect(sigaction(SIGHUP, &before, NULL) == 0,
		       "restore SIGHUP handler");
		reload_writer = -1;
		server_stopped(&running);
	}
	expect(unlink(path) == 0, "remove named fixture");
	test_serving_set_step_delay(0);
	test_serving_close();
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
}

/* Identical histories from two users and two sessions must cold-start independently, survive eviction, and
 * return from their own snapshot after a restart. The short case is below both legacy snapshot thresholds. */
static void test_namespace_continuation(const struct text_tokenizer *tokenizer)
{
	static const uint32_t users[] = { 0, 0, 1, 1, 0, 0, 0, 1 };
	static const char *const sessions[] = { "a", "a", "a", "a",
						"b", "b", "a", "a" };
	static const bool first_use[] = { true, false, true,  false,
					  true, false, false, false };
	static const uint32_t lengths[] = { LAG_SHORT_CONTENT,
					    SESSION_CHARACTERS };
	static const char *const names[NAMED_USERS] = { "alice", "bob", "ops" };
	static char request[REQUEST_CAPACITY], body[NAMESPACE_BODY_CAPACITY],
		response[RESPONSE_CAPACITY];
	char keys[NAMED_USERS][SERVER_NAMED_KEY_BYTES] = { { 0 } },
	     key_path[sizeof(KEY_FILE_PATTERN)];
	context_text =
		"user/session namespaces through live HTTP, eviction and snapshot restart";
	key_file_write(key_path, "", OWNER_ONLY);
	for (uint32_t index = 0; index < NAMED_USERS; index++) {
		expect(server_key_generate(names[index], keys[index]) ==
			       STATUS_OK,
		       "namespace fixture key");
	}
	named_file_replace(key_path, keys);
	for (size_t size = 0; size < sizeof(lengths) / sizeof(lengths[0]);
	     size++) {
		char directory[] = SESSION_DIRECTORY_PATTERN;
		expect(mkdtemp(directory) != NULL,
		       "namespace snapshot directory");
		for (uint32_t round = 0; round < SESSION_ROUNDS; round++) {
			struct inference_engine *engine = NULL;
			test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
			expect(test_serving_open(CONTEXT, scripts, SCRIPTS,
						 &engine) == STATUS_OK,
			       "namespace engine");
			struct running_server running = {
				.tokenizer = tokenizer, .engine = engine
			};
			struct server_options options = {
				.bind_address = SERVER_DEFAULT_ADDRESS,
				.key_file = key_path,
				.session_directory = directory,
				.session_directory_bytes = SESSION_BUDGET,
				.session_save_tokens = 1,
				.session_load_tokens = 1,
				.defaults = { .format =
						      &test_synthetic_prompt_format,
					      .max_tokens = 1,
					      .top_p = 1.0f,
					      .is_seeded = true }
			};
			if (server_started(&running, &options)) {
				for (size_t index = 0;
				     index < sizeof(users) / sizeof(users[0]);
				     index++) {
					char content[SESSION_CHARACTERS + 1];
					memset(content, 'a', lengths[size]);
					content[lengths[size]] = '\0';
					(void)snprintf(
						body, sizeof(body),
						"{\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}],"
						"\"prompt_cache_key\":\"shared\","
						"\"metadata\":{\"session_id\":\"%s\"}}",
						content, sessions[index]);
					(void)snprintf(
						request, sizeof(request),
						"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: "
						"Bearer %s\r\n"
						"Content-Length: %zu\r\n\r\n%s",
						keys[users[index]],
						strlen(body), body);
					(void)exchange(request, response);
					expect(strncmp(response,
						       "HTTP/1.1 200 ",
						       strlen("HTTP/1.1 200 ")) ==
						       0,
					       "namespaced request succeeds");
					expect((cached_tokens(response) == 0) ==
						       (round == 0 &&
							first_use[index]),
					       "only the first request of this user/session is cold; other namespaces "
					       "contribute zero");
				}
				server_stopped(&running);
			}
			test_serving_close();
		}
		session_directory_removed(directory);
	}
	expect(unlink(key_path) == 0, "namespace fixture credentials removed");
	explicit_bzero(keys, sizeof(keys));
}

/* Chats that begin alike, one request after another on an engine with empty slots: each next turn keeps its own chat's
 * tokens (server_chosen_session_slot), through the whole server. */
static void test_chats_in_turns(const struct text_tokenizer *tokenizer)
{
	static char request[REQUEST_CAPACITY + LAG_HEAD_BYTES],
		response[RESPONSE_CAPACITY];
	static const char letters[] = { 'a', 'b', 'c' };
	struct inference_engine *engine = NULL;
	context_text = "chats in turns on empty slots";
	test_serving_set_engine(TURN_SLOTS, 1, TEST_SERVING_ROWS, 0);
	expect(test_serving_open(CONTEXT, scripts, SCRIPTS, &engine) ==
		       STATUS_OK,
	       "an engine of several slots opens");
	struct running_server running = { .engine = engine,
					  .tokenizer = tokenizer };
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = UINT32_MAX,
			      .top_p = 1.0f,
			      .is_seeded = true }
	};
	if (engine != NULL && server_started(&running, &options)) {
		bool kept = true;
		for (uint32_t turn = 0; turn < TURN_COUNT; turn++) {
			for (size_t chat = 0; chat < sizeof(letters); chat++) {
				(void)exchange(end_request(request,
							   TURN_SHARED_LETTERS,
							   letters[chat],
							   TURN_OWN_LETTERS +
								   turn,
							   1u),
					       response);
				kept = kept &&
				       (turn == 0 || cached_tokens(response) >=
							     TURN_OWN_LETTERS);
			}
		}
		expect(kept, "each chat's next turn finds its own slot");
		server_stopped(&running);
	}
	test_serving_close();
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
}

#if CHECKING_HOOKS_ENABLED
/* The elastic pool's hold (server.c's next_started) through server_pool_calls: a head held on WAIT holds the requests
 * behind it that need new granules (FIFO among them), but not a resident session's next turn its slot's reserve
 * covers, even the same user's; the held head goes first once the pool has room, and the statistics count its wait.
 * The fakes: a command reaching pool_held_least tokens or more waits (0: none waits); one reaching exactly
 * pool_covered_tokens is covered. */
static _Atomic uint32_t pool_held_least, pool_covered_tokens;

static enum engine_room pool_room_held(struct inference_engine *engine,
				       uint32_t session_slot,
				       uint32_t token_count)
{
	(void)engine;
	(void)session_slot;
	const uint32_t least = atomic_load(&pool_held_least);
	return least != 0 && token_count >= least ? ENGINE_ROOM_WAIT :
						    ENGINE_ROOM_FITS;
}

static bool pool_covered_by_slot(struct inference_engine *engine,
				 uint32_t session_slot, uint32_t token_count)
{
	(void)engine;
	(void)session_slot;
	return token_count == atomic_load(&pool_covered_tokens);
}

static void test_pool_hold(const struct text_tokenizer *tokenizer)
{
	static uint32_t ids[CONTEXT];
	static char request[LAG_REQUEST_CAPACITY + LAG_HEAD_BYTES],
		response[RESPONSE_CAPACITY];
	struct inference_engine *engine = NULL;
	context_text = "the elastic pool's hold";
	test_serving_set_engine(POOL_SLOTS, 1, TEST_SERVING_ROWS, 0);
	expect(test_serving_open(CONTEXT, scripts, SCRIPTS, &engine) ==
		       STATUS_OK,
	       "a two-slot engine opens");
	struct running_server running = { .engine = engine,
					  .tokenizer = tokenizer };
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = UINT32_MAX,
			      .top_p = 1.0f,
			      .is_seeded = true }
	};
	const uint32_t resident =
		letters_encoded(tokenizer, POOL_RESIDENT_LETTERS, ids) + 1u;
	const uint32_t held =
		letters_encoded(tokenizer, POOL_HELD_LETTERS, ids) + 1u;
	expect(letters_encoded(tokenizer, POOL_BEHIND_LETTERS, ids) + 1u <
			       held &&
		       resident < held,
	       "only the held head reaches the hold's tokens");
	const struct server_pool_calls engine_calls = server_pool_calls;
	if (engine != NULL && server_started(&running, &options)) {
		(void)letters_requested(POOL_RESIDENT_LETTERS);
		server_pool_calls =
			(struct server_pool_calls){ pool_room_held,
						    pool_covered_by_slot };
		atomic_store(&pool_covered_tokens, resident);
		atomic_store(&pool_held_least, held);
		letters_request(request, POOL_HELD_LETTERS);
		const int head = connected();
		sent(head, request);
		pause_for(SETTLE_NANOSECONDS);
		letters_request(request, POOL_BEHIND_LETTERS);
		const int behind = connected();
		sent(behind, request);
		pause_for(SETTLE_NANOSECONDS);
		expect(nothing_received(head) && nothing_received(behind),
		       "the held head and a new session behind it wait");
		expect(letters_requested(POOL_RESIDENT_LETTERS) != 0,
		       "the resident session's next turn goes on beside the held head, its prefix kept");
		pause_for(SETTLE_NANOSECONDS);
		expect(nothing_received(head) && nothing_received(behind),
		       "the head stays held, the new session behind it (FIFO among those that need granules)");
		(void)exchange(
			"GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n",
			response);
		struct json_value global =
			live_member(live_document(response), "global");
		expect(live_integer(global, "queued_requests") ==
				       POOL_WAITING &&
			       live_integer(global, "pool_held_requests") == 0,
		       "two requests wait, none admitted from the hold yet");
		atomic_store(&pool_held_least, 0);
		(void)exchange("GET /health HTTP/1.1\r\nHost: x\r\n\r\n",
			       response); /* a poll round: the dispatch again */
		(void)received(head, response, RESPONSE_CAPACITY);
		expect(strstr(response, "\"finish_reason\":\"length\"") != NULL,
		       "the held head is answered once the pool has room");
		(void)received(behind, response, RESPONSE_CAPACITY);
		expect(strstr(response, "\"finish_reason\":\"length\"") != NULL,
		       "the session behind it is answered after it");
		expect(head < 0 || close(head) == 0, "closed");
		expect(behind < 0 || close(behind) == 0, "closed");
		(void)exchange(
			"GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n",
			response);
		global = live_member(live_document(response), "global");
		expect(live_integer(global, "pool_held_requests") == 1u &&
			       live_real(global, "pool_held_ms") > 0 &&
			       live_integer(global, "queued_requests") == 0,
		       "the statistics count the held head's wait");
		const double longest =
			live_real(global, "request_prepare_longest_ms");
		expect(longest > 0 && live_real(global, "request_prepare_ms") >
					      longest,
		       "and the time that reading several requests took");
		server_pool_calls = engine_calls;
		server_stopped(&running);
	}
	server_pool_calls = engine_calls;
	test_serving_close();
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
}
#endif

/* A request of length letters and limit tokens to draw, its user named by the letter (the template's head, which every
 * prompt shares, must not send one user's prompt into another's slot); its answer into response. */
static void pool_requested(char letter, uint32_t length, uint32_t limit,
			   char *response)
{
	static char body[LAG_REQUEST_CAPACITY],
		request[LAG_REQUEST_CAPACITY + LAG_HEAD_BYTES];
	const int head =
		snprintf(body, sizeof(body),
			 "{\"user\":\"%c\",\"messages\":[{\"role\":\"user\","
			 "\"content\":\"",
			 letter);
	memset(body + head, letter, length);
	(void)snprintf(body + head + length,
		       sizeof(body) - (size_t)head - length,
		       "\"}],\"max_tokens\":%u}", limit);
	(void)exchange(chat(request, body), response);
}

/* The elastic pool itself under the server: a request it cannot hold even alone is refused with what to change (its
 * max_tokens, or its prompt where no max_tokens would fit); of two sessions that do not fit together, the idle one
 * is saved and taken back, and its next turn loads it, counted once (pool_spill_loads). */
static void test_pool_itself(const struct text_tokenizer *tokenizer)
{
	static char response[RESPONSE_CAPACITY];
	char directory[] = SESSION_DIRECTORY_PATTERN;
	struct inference_engine *engine = NULL;
	context_text = "the elastic pool itself";
	expect(mkdtemp(directory) != NULL, "a directory for the snapshots");
	test_serving_set_engine(POOL_SLOTS, 1, TEST_SERVING_ROWS, 0);
	test_serving_set_pool(POOL_GRANULE_BYTES,
			      POOL_BUDGET_GRANULES * POOL_GRANULE_BYTES,
			      POOL_AHEAD_TOKENS);
	expect(test_serving_open(POOL_CONTEXT, scripts, SCRIPTS, &engine) ==
		       STATUS_OK,
	       "a two-slot engine opens over the pool");
	struct running_server running = { .engine = engine,
					  .tokenizer = tokenizer };
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = UINT32_MAX,
			      .top_p = 1.0f,
			      .is_seeded = true },
		.session_directory = directory,
		.session_directory_bytes = SESSION_BUDGET,
		.session_save_tokens = POOL_SNAPSHOT_TOKENS,
		.session_load_tokens = POOL_SNAPSHOT_TOKENS
	};
	if (engine != NULL && server_started(&running, &options)) {
		pool_requested('a', POOL_RESIDENT_LETTERS, POOL_CONTEXT,
			       response);
		expect(strstr(response, " 503 ") != NULL &&
			       strstr(response, CHAT_POOL_FULL) != NULL,
		       "a limit past the pool: fewer max_tokens");
		pool_requested('a', POOL_LONG_LETTERS, 1, response);
		expect(strstr(response, " 503 ") != NULL &&
			       strstr(response, CHAT_POOL_PROMPT_FULL) != NULL,
		       "a prompt past the pool: a shorter prompt");
		pool_requested('a', POOL_SESSION_LETTERS, 1, response);
		pool_requested('b', POOL_SESSION_LETTERS, 1, response);
		pool_requested('a', POOL_SESSION_LETTERS, 1, response);
		expect(cached_tokens(response) >= POOL_SESSION_LETTERS,
		       "the session taken back comes from its snapshot");
		(void)exchange(
			"GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n",
			response);
		const struct json_value global =
			live_member(live_document(response), "global");
		expect(live_integer(global, "pool_sessions_spilled") != 0 &&
			       live_integer(global, "snapshots_loaded") == 1u &&
			       live_integer(global, "pool_spill_loads") == 1u,
		       "its load is the spill's, counted once");
		server_stopped(&running);
	}
	test_serving_close();
	/* the next start has a smaller pool: a snapshot that does not fit it even alone is not loaded, and its prompt,
	 * which fits, is not refused */
	test_serving_set_pool(POOL_GRANULE_BYTES,
			      POOL_SMALLER_GRANULES * POOL_GRANULE_BYTES,
			      POOL_AHEAD_TOKENS);
	expect(test_serving_open(POOL_CONTEXT, scripts, SCRIPTS, &engine) ==
		       STATUS_OK,
	       "an engine over a smaller pool");
	running.engine = engine;
	if (engine != NULL && server_started(&running, &options)) {
		pool_requested('a', POOL_SHORTER_LETTERS, 1, response);
		expect(strstr(response, " 200 ") != NULL &&
			       cached_tokens(response) == 0,
		       "a prompt whose snapshot the pool cannot hold is computed");
		server_stopped(&running);
	}
	test_serving_close();
	test_serving_set_pool(0, 0, 0);
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
	session_directory_removed(directory);
}

/* pool_requested's session of the named user's, sent on a connection of its own, and time for the server to take it */
static int turn_sent(const char *key, char letter, uint32_t length, bool named)
{
	static char body[LAG_REQUEST_CAPACITY],
		request[LAG_REQUEST_CAPACITY + LAG_HEAD_BYTES];
	char content[POOL_CONTEXT] = { 0 };
	char identity[] = "\"session_id\":\"a\",";
	if (named)
		*strchr(identity, 'a') = letter;
	else
		identity[0] = 0;
	memset(content, letter, length);
	(void)snprintf(
		body, sizeof(body),
		"{%s\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}],"
		"\"max_tokens\":1}",
		identity, content);
	(void)snprintf(
		request, sizeof(request),
		"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
		"Authorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
		key, strlen(body), body);
	const int descriptor = connected();
	sent(descriptor, request);
	if (!named)
		pause_for(SETTLE_NANOSECONDS);
	return descriptor;
}

static int pool_sent(const char *key, char letter, uint32_t length)
{
	return turn_sent(key, letter, length, false);
}

/* Its answer: the tokens it kept */
static uint32_t pool_answered(int descriptor)
{
	static char response[RESPONSE_CAPACITY];
	(void)received(descriptor, response, RESPONSE_CAPACITY);
	expect(strstr(response, " 200 ") != NULL && close(descriptor) == 0,
	       "a session's request is answered");
	return cached_tokens(response);
}

/* A slot whose reserve covers a session's prompt */
static bool pool_is_reserved(struct inference_engine *engine)
{
	bool is_reserved = false;
	for (uint32_t slot = 0; slot < POOL_SLOTS; slot++)
		is_reserved = is_reserved ||
			      engine_session_covered(engine, slot,
						     POOL_SESSION_LETTERS);
	return is_reserved;
}

/* One user's session, taken back, loads from a folder that answers late, beside another user's prompt; the pool holds
 * one of the two. The load has its room from its admission on, so the prompt waits for it, and one that ends without
 * an answer gives its room back. */
static void pool_loads_late(struct inference_engine *engine,
			    char keys[NAMED_USERS][SERVER_NAMED_KEY_BYTES])
{
	(void)pool_answered(pool_sent(keys[0], 'a', POOL_SESSION_LETTERS));
	(void)pool_answered(pool_sent(keys[1], 'b', POOL_RESIDENT_LETTERS));
	expect(!pool_is_reserved(engine), "the session is taken back");
	held_set(0, DISK_HANGS);
	const int loading = pool_sent(keys[0], 'a', POOL_SESSION_LETTERS),
		  behind = pool_sent(keys[1], 'c', POOL_SESSION_LETTERS);
	expect(held_calls(0) != 0 && nothing_received(loading) &&
		       nothing_received(behind),
	       "a prompt waits for the room of a load whose file is not open yet");
	held_set(0, DISK_ANSWERS);
	expect(pool_answered(loading) >= POOL_SESSION_LETTERS,
	       "the session's load has its room");
	(void)pool_answered(behind);
	(void)pool_answered(pool_sent(keys[1], 'b', POOL_RESIDENT_LETTERS));
	held_set(0, DISK_HANGS);
	const int leaving = pool_sent(keys[0], 'a', POOL_SESSION_LETTERS);
	expect(held_calls(0) != 0 && pool_is_reserved(engine),
	       "the load's room is its slot's reserve");
	expect(close(leaving) == 0, "its client leaves");
	pause_for(POOL_PAST_LIMIT_NANOSECONDS);
	expect(!pool_is_reserved(engine),
	       "a folder that does not answer keeps no room");
	disk_answers_again();
	expect(pool_answered(pool_sent(keys[0], 'a', POOL_SESSION_LETTERS)) >=
		       POOL_SESSION_LETTERS,
	       "the session loads once the folder answers");
}

/* A session taken back is asked for again with less text behind its beginning: its snapshot holds more tokens than the
 * prompt and its limit. Beside the other user's session there is room for these, not for all of the snapshot, so the
 * load takes that session's room too (the fixture's card holds no more than the budget). */
static void pool_loads_longer(struct inference_engine *engine,
			      char keys[NAMED_USERS][SERVER_NAMED_KEY_BYTES])
{
	(void)pool_answered(pool_sent(keys[0], 'a', POOL_SESSION_LETTERS));
	(void)pool_answered(pool_sent(keys[1], 'b', POOL_BESIDE_LETTERS));
	expect(!pool_is_reserved(engine), "the session is taken back");
	expect(pool_answered(pool_sent(keys[0], 'a', POOL_SHORTER_LETTERS)) >=
		       POOL_SHORTER_LETTERS,
	       "a snapshot longer than its prompt has room for all of it");
}

/* Two users' sessions in no snapshot, both slots asked for at once: one save runs at a time, so the second request
 * waits for its turn, and neither session is lost. */
static void saves_in_turn(char keys[NAMED_USERS][SERVER_NAMED_KEY_BYTES])
{
	(void)pool_answered(pool_sent(keys[0], 'a', POOL_SESSION_LETTERS));
	(void)pool_answered(pool_sent(keys[1], 'b', POOL_SESSION_LETTERS));
	held_set(0, DISK_IS_SLOW);
	const int first = pool_sent(keys[0], 'c', POOL_SESSION_LETTERS),
		  second = pool_sent(keys[1], 'd', POOL_SESSION_LETTERS);
	expect(held_calls(0) != 0 && nothing_received(first) &&
		       nothing_received(second),
	       "a request waits for another slot's save before its own");
	(void)pool_answered(first);
	(void)pool_answered(second);
	held_set(0, DISK_ANSWERS);
	for (uint32_t user = 0; user < POOL_SLOTS; user++)
		expect(pool_answered(pool_sent(
			       keys[user], user == 0 ? 'a' : 'b',
			       POOL_SESSION_LETTERS)) >= POOL_SESSION_LETTERS,
		       "each user's session was saved before its slot went");
}

/* Two slots. Evict one long turn, then hold its load. The second turn of that session stays behind it.
 * The other slot answers eight distinct short requests, each for one token, before we release the file. */
static void turns_beside_load(const char *key)
{
	(void)pool_answered(turn_sent(key, 'a', POOL_SESSION_LETTERS, true));
	(void)pool_answered(turn_sent(key, 'b', POOL_BESIDE_LETTERS, true));
	(void)pool_answered(turn_sent(key, 'c', POOL_BESIDE_LETTERS, true));
	held_set(0, DISK_HANGS);
	const int loading = turn_sent(key, 'a', POOL_SESSION_LETTERS, true);
	for (uint32_t n = 0; n < DISK_QUIET_LOOKS && held_calls(0) == 0; n++)
		pause_for(DISK_LOOK_NANOSECONDS);
	expect(held_calls(0) != 0, "the load reached the held file");
	const int same = turn_sent(key, 'a', POOL_SESSION_LETTERS, true);
	int short_request[LOAD_BESIDE];
	for (uint32_t i = 0; i < LOAD_BESIDE; i++)
		short_request[i] = turn_sent(key, (char)('d' + i),
					     POOL_BESIDE_LETTERS, true);
	uint32_t done = 0;
	for (; done < LOAD_BESIDE; done++) {
		struct pollfd answered = { .fd = short_request[done],
					   .events = POLLIN };
		if (poll(&answered, 1, POOL_LIMIT_MS) <= 0)
			break;
		(void)pool_answered(short_request[done]);
	}
	expect(done == LOAD_BESIDE && nothing_received(loading) &&
		       nothing_received(same),
	       "eight other sessions answer while both turns of the loading session wait");
	held_set(0, DISK_ANSWERS);
	expect(pool_answered(loading) >= POOL_SESSION_LETTERS,
	       "the first turn used its snapshot");
	(void)pool_answered(same);
	while (done < LOAD_BESIDE)
		(void)pool_answered(short_request[done++]);
}

/* Two slots and two turns of one session at once: the second waits for the first one's answer beside a free slot, and
 * keeps its whole prompt. */
static void turns_in_order(const char *key)
{
	test_serving_set_step_delay(SLOW_STEP_NANOSECONDS);
	const int first = turn_sent(key, 'p', POOL_SESSION_LETTERS, true),
		  second = turn_sent(key, 'p', POOL_SESSION_LETTERS, true);
	(void)pool_answered(first);
	expect(pool_answered(second) >= POOL_SESSION_LETTERS,
	       "a session's second turn goes on from its first one");
	test_serving_set_step_delay(0);
}

/* Two users of two keys on two slots, with the elastic pool and without */
static void test_two_users(const struct text_tokenizer *tokenizer,
			   bool has_pool, bool pass_loads)
{
	static const char *const names[NAMED_USERS] = { "alice", "bob", "ops" };
	char keys[NAMED_USERS][SERVER_NAMED_KEY_BYTES] = { { 0 } },
	     path[sizeof(KEY_FILE_PATTERN)],
	     directory[] = SESSION_DIRECTORY_PATTERN;
	struct inference_engine *engine = NULL;
	context_text = has_pool ? "the elastic pool's loads" :
				  "two users' saves";
	key_file_write(path, "", OWNER_ONLY);
	for (uint32_t index = 0; index < NAMED_USERS; index++)
		expect(server_key_generate(names[index], keys[index]) ==
			       STATUS_OK,
		       "a user's key");
	named_file_replace(path, keys);
	expect(mkdtemp(directory) != NULL, "a directory for the snapshots");
	test_serving_set_engine(POOL_SLOTS, 1, TEST_SERVING_ROWS, 0);
	if (has_pool)
		test_serving_set_pool(POOL_GRANULE_BYTES,
				      POOL_BUDGET_GRANULES * POOL_GRANULE_BYTES,
				      POOL_AHEAD_TOKENS);
	test_serving_set_file_limit(pass_loads ? END_LIMIT_MS : POOL_LIMIT_MS);
	expect(test_serving_open(POOL_CONTEXT, scripts, SCRIPTS, &engine) ==
		       STATUS_OK,
	       "a two-slot engine opens");
	struct running_server running = { .engine = engine,
					  .tokenizer = tokenizer };
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.key_file = path,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = UINT32_MAX,
			      .top_p = 1.0f,
			      .is_seeded = true },
		.session_directory = directory,
		.session_directory_bytes = SESSION_BUDGET,
		.session_save_tokens = POOL_LATE_TOKENS,
		.session_load_tokens = POOL_LATE_TOKENS,
		.queue_pass_loads = pass_loads ? SERVER_PASS_LOADS : 0u
	};
	if (engine != NULL && server_started(&running, &options)) {
		if (pass_loads) {
			context_text = "two turns of a session at once";
			turns_in_order(keys[0]);
			context_text = "other sessions beside a held load";
			turns_beside_load(keys[0]);
		} else if (has_pool) {
			pool_loads_longer(engine, keys);
			pool_loads_late(engine, keys);
		} else
			saves_in_turn(keys);
		server_stopped(&running);
	}
	test_serving_close();
	test_serving_set_file_limit(0);
	test_serving_set_pool(0, 0, 0);
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
	session_directory_removed(directory);
	expect(unlink(path) == 0, "the key file is removed");
	explicit_bzero(keys, sizeof(keys));
}

/* A request of shared letters and own ones of another letter, one token to draw */
static void lost_requested(uint32_t shared, char letter, uint32_t own,
			   char *response)
{
	static char body[LOST_BODY_CAPACITY],
		content[LOST_SHARED_LETTERS + LOST_LONG_LETTERS + 1u],
		request[LOST_BODY_CAPACITY + LAG_HEAD_BYTES];
	memset(content, 'a', shared);
	memset(content + shared, letter, own);
	content[shared + own] = '\0';
	(void)snprintf(
		body, sizeof(body),
		"{\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}],\"max_tokens\":1}",
		content);
	(void)snprintf(
		request, sizeof(request),
		"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %zu"
		"\r\n\r\n%s",
		strlen(body), body);
	(void)exchange(request, response);
	expect(strstr(response, "\"finish_reason\":\"length\"") != NULL,
	       "one token drawn");
}

/* A prompt that begins cold though the idle slot ran more of its first tokens than the lag is counted with them; one
 * that keeps its beginning, one that shares less than the lag, and one the exact policy reads cold, are not. */
static void test_lost_prefix(const struct text_tokenizer *tokenizer)
{
	static char response[RESPONSE_CAPACITY];
	struct inference_engine *engine = NULL;
	struct running_server running = { .tokenizer = tokenizer };
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = 1,
			      .top_p = 1.0f,
			      .is_seeded = true }
	};
	context_text = "a prefix too far behind its slot's end";
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
	expect(test_serving_open(CHECKPOINT_CONTEXT, scripts, SCRIPTS,
				 &engine) == STATUS_OK,
	       "an engine of the longer context opens");
	running.engine = engine;
	if (engine != NULL && server_started(&running, &options)) {
		lost_requested(LOST_SHARED_LETTERS, 'b', LOST_LONG_LETTERS,
			       response);
		lost_requested(LOST_SHARED_LETTERS, 'c', LOST_SHORT_LETTERS,
			       response);
		expect(cached_tokens(response) == 0,
		       "the slot ran too far behind the shared tokens");
		lost_requested(LOST_SHARED_LETTERS, 'd', LOST_LONG_LETTERS,
			       response);
		expect(cached_tokens(response) >= LOST_SHARED_LETTERS,
		       "the slot's next prompt keeps them");
		lost_requested(LOST_SHORT_LETTERS, 'e', LOST_LONG_LETTERS,
			       response);
		expect(cached_tokens(response) == 0,
		       "a short beginning is as far behind");
		(void)exchange(
			"GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n",
			response);
		const struct json_value global =
			live_member(live_document(response), "global");
		const uint64_t lost =
			live_integer(global, "prefix_lost_tokens");
		expect(live_integer(global, "prefix_lost_requests") == 1u &&
			       lost >= LOST_SHARED_LETTERS &&
			       lost < LOST_SHARED_LETTERS + LOST_SHORT_LETTERS,
		       "one prompt counted, with the tokens the slot had run");
		server_stopped(&running);
	}
	options.exact_prefix_reuse = SERVER_PREFIX_REPEAT;
	if (engine != NULL && server_started(&running, &options)) {
		lost_requested(LOST_SHARED_LETTERS, 'b', LOST_LONG_LETTERS,
			       response);
		lost_requested(LOST_SHARED_LETTERS, 'c', LOST_SHORT_LETTERS,
			       response);
		expect(cached_tokens(response) == 0,
		       "another prompt is read cold by the exact policy");
		(void)exchange(
			"GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n",
			response);
		expect(live_integer(live_member(live_document(response),
						"global"),
				    "prefix_lost_requests") == 0,
		       "a prompt cold by policy lost nothing");
		server_stopped(&running);
	}
	test_serving_close();
}

/* A request of shared characters all such prompts begin with, from the letter from on, and own ones of one letter; key
 * NULL: none. */
static void sharing_request(char *request, const char *key, char letter,
			    uint32_t shared, uint32_t from)
{
	static char body[LAG_REQUEST_CAPACITY];
	static char content[SHARING_CHARACTERS + SHARING_OWN_CHARACTERS + 1u];
	for (uint32_t index = 0; index < shared; index++)
		content[index] = (char)('a' + (from + index) % SHARING_LETTERS);
	memset(content + shared, letter, SHARING_OWN_CHARACTERS);
	content[shared + SHARING_OWN_CHARACTERS] = '\0';
	(void)snprintf(
		body, sizeof(body),
		"{\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}],\"max_tokens\":%u,"
		"\"temperature\":0}",
		content, SHARING_ANSWER_TOKENS);
	(void)snprintf(request, LAG_REQUEST_CAPACITY + HEAD_CAPACITY,
		       "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
		       "%s%s%sContent-Length: %zu\r\n\r\n%s",
		       key != NULL ? "Authorization: Bearer " : "",
		       key != NULL ? key : "", key != NULL ? "\r\n" : "",
		       strlen(body), body);
}

/* The answer's message, up to the usage, whose cached tokens may differ. */
static bool same_answer(const char *response, const char *expected)
{
	const char *const from = strstr(response, "\"message\":");
	const char *const until = from != NULL ? strstr(from, "\"usage\":") :
						 NULL;
	const char *const known = strstr(expected, "\"message\":");
	return until != NULL && known != NULL &&
	       strncmp(from, known, (size_t)(until - from)) == 0;
}

/* A server of SHARING_SLOTS slots over the function model with a cone, its snapshots in a new directory. */
static bool sharing_started(struct running_server *running, char *directory,
			    uint32_t shared_tokens, const char *key_file,
			    uint32_t scope)
{
	struct inference_engine *engine = NULL;
	expect(mkdtemp(directory) != NULL, "a directory for the snapshots");
	test_serving_set_engine(SHARING_SLOTS, 1, TEST_SERVING_ROWS, 0);
	test_serving_set_function_model(true, 0);
	test_serving_set_cone(SHARING_CONE);
	expect(test_serving_open(SHARING_CONTEXT, scripts, SCRIPTS, &engine) ==
		       STATUS_OK,
	       "a three-slot engine opens");
	running->engine = engine;
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.key_file = key_file,
		.stats_users = key_file != NULL ? "ops" : NULL,
		.cache_scope = scope,
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = UINT32_MAX,
			      .top_p = 1.0f,
			      .is_seeded = true },
		.session_directory = directory,
		.session_directory_bytes = SESSION_BUDGET,
		.shared_prefix_tokens = shared_tokens
	};
	return engine != NULL && server_started(running, &options);
}

static void sharing_ended(const char *directory)
{
	test_serving_set_step_delay(0);
	test_serving_close();
	session_directory_removed(directory);
	test_serving_set_cone(0);
	test_serving_set_function_model(false, 0);
	test_serving_set_engine(1, 1, TEST_SERVING_ROWS, 0);
}

/* Prompts that begin with the same characters, sent together: that beginning runs once more beside the first prompt and
 * is saved, the others load it, and each gets the answer it gets alone; a prompt of another beginning is served
 * meanwhile. Once other sessions have taken every slot, a later prompt still loads the beginning, and prompts of a
 * second beginning sent together, each slot saving the session it drops first, still run it once more at most: a turn
 * its slot's save granted waits for a beginning on its way as any other (share2p, 21 Dec 2026: four prompts whose
 * slots saved first ran four). With the knob at 0 nothing is shared before a prompt has ended. */
static void test_shared_beginnings(const struct text_tokenizer *tokenizer)
{
	static char request[LAG_REQUEST_CAPACITY + HEAD_CAPACITY],
		response[RESPONSE_CAPACITY],
		alone[SHARING_ALONE][SHARING_RESPONSE_CAPACITY],
		second[SHARING_PROMPTS][SHARING_RESPONSE_CAPACITY];
	const uint32_t other = SHARING_PROMPTS, later = SHARING_PROMPTS + 1u;
	context_text = "beginnings several prompts share";
	for (uint32_t shared_tokens = 0; shared_tokens <= SHARING_LEAST_TOKENS;
	     shared_tokens += SHARING_LEAST_TOKENS) {
		char directory[] = SESSION_DIRECTORY_PATTERN;
		struct running_server running = { .tokenizer = tokenizer };
		int descriptors[SHARING_PROMPTS + 1u];
		if (!sharing_started(&running, directory, shared_tokens, NULL,
				     SERVER_CACHE_SESSION)) {
			sharing_ended(directory);
			continue;
		}
		if (shared_tokens == 0) {
			for (uint32_t index = 0; index <= later; index++) {
				sharing_request(
					request, NULL, (char)('A' + index),
					index == other ? 0 : SHARING_CHARACTERS,
					0);
				(void)exchange_capacity(request, alone[index],
							sizeof(alone[index]));
			}
			for (uint32_t index = 0; index < SHARING_PROMPTS;
			     index++) {
				sharing_request(request, NULL,
						(char)('A' + index),
						SHARING_CHARACTERS,
						SHARING_SECOND_FROM);
				(void)exchange_capacity(request, second[index],
							sizeof(second[index]));
			}
			server_stopped(&running);
			sharing_ended(directory);
			continue;
		}
		test_serving_set_step_delay(SHARING_STEP_NANOSECONDS);
		for (uint32_t index = 0; index <= other; index++) {
			sharing_request(request, NULL, (char)('A' + index),
					index == other ? 0 : SHARING_CHARACTERS,
					0);
			descriptors[index] = connected();
			sent(descriptors[index], request);
		}
		(void)received(descriptors[other], response, RESPONSE_CAPACITY);
		expect(same_answer(response, alone[other]),
		       "a prompt of another beginning has its answer");
		expect(nothing_received(descriptors[SHARING_PROMPTS - 1u]),
		       "before those that wait for theirs");
		uint32_t whole = 0;
		for (uint32_t index = 0; index < SHARING_PROMPTS; index++) {
			(void)received(descriptors[index], response,
				       RESPONSE_CAPACITY);
			expect(same_answer(response, alone[index]),
			       "a prompt's answer is the one it has alone");
			whole += cached_tokens(response) <
						 SHARING_LEAST_TOKENS ?
					 1u :
					 0u;
		}
		expect(whole <= SHARING_MOST_WHOLE,
		       "two prompts at most compute the beginning");
		for (uint32_t index = 0; index < SHARING_SLOTS; index++) {
			sharing_request(request, NULL, (char)('0' + index), 0,
					0);
			(void)exchange(request, response);
		}
		sharing_request(request, NULL, (char)('A' + later),
				SHARING_CHARACTERS, 0);
		(void)exchange(request, response);
		expect(same_answer(response, alone[later]) &&
			       cached_tokens(response) >= SHARING_LEAST_TOKENS,
		       "a later prompt goes on from the beginning saved");
		(void)exchange(
			"GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n",
			response);
		const struct json_value global =
			live_member(live_document(response), "global");
		expect(live_integer(global, "shared_prefixes") == 1u &&
			       live_integer(global, "shared_prefix_waits") != 0,
		       "the statistics count one beginning and those that waited");
		const uint64_t waits =
			live_integer(global, "shared_prefix_waits");
		for (uint32_t index = 0; index < SHARING_PROMPTS; index++) {
			sharing_request(request, NULL, (char)('A' + index),
					SHARING_CHARACTERS,
					SHARING_SECOND_FROM);
			descriptors[index] = connected();
			sent(descriptors[index], request);
		}
		whole = 0;
		for (uint32_t index = 0; index < SHARING_PROMPTS; index++) {
			(void)received(descriptors[index], response,
				       RESPONSE_CAPACITY);
			expect(same_answer(response, second[index]),
			       "a prompt of the second beginning has its answer alone");
			whole += cached_tokens(response) <
						 SHARING_LEAST_TOKENS ?
					 1u :
					 0u;
		}
		expect(whole <= SHARING_MOST_WHOLE,
		       "two prompts at most compute the second beginning");
		(void)exchange(
			"GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n",
			response);
		const struct json_value again =
			live_member(live_document(response), "global");
		expect(live_integer(again, "shared_prefixes") ==
				       SHARING_BEGINNINGS &&
			       live_integer(again, "shared_prefix_waits") >
				       waits,
		       "with every slot taken, the second beginning runs once and the others wait for it");
		server_stopped(&running);
		sharing_ended(directory);
	}
}

/* Two users whose prompts begin alike, at --cache_scope's default and at its global one. By default the second user's
 * prompt, sent while the first user's beginning is on its way, neither waits for it nor counts a cached token, and no
 * more does one sent once that beginning is saved; the operator's global scope shares it between them. */
static void
test_shared_beginnings_owners(const struct text_tokenizer *tokenizer)
{
	static const char *const names[NAMED_USERS] = { "alice", "bob", "ops" };
	static char request[LAG_REQUEST_CAPACITY + HEAD_CAPACITY],
		response[RESPONSE_CAPACITY];
	const uint32_t stranger = SHARING_OWNER_PROMPTS - 1u;
	context_text = "beginnings of two users";
	for (uint32_t is_global = 0; is_global <= 1u; is_global++) {
		char directory[] = SESSION_DIRECTORY_PATTERN;
		char path[sizeof(KEY_FILE_PATTERN)];
		char keys[NAMED_USERS][SERVER_NAMED_KEY_BYTES] = { { 0 } };
		struct running_server running = { .tokenizer = tokenizer };
		int descriptors[SHARING_OWNER_PROMPTS];
		key_file_write(path, "", OWNER_ONLY);
		for (uint32_t index = 0; index < NAMED_USERS; index++)
			expect(server_key_generate(names[index], keys[index]) ==
				       STATUS_OK,
			       "generate fixture key");
		named_file_replace(path, keys);
		if (!sharing_started(&running, directory, SHARING_LEAST_TOKENS,
				     path,
				     is_global != 0 ? SERVER_CACHE_GLOBAL :
						      SERVER_CACHE_SESSION)) {
			sharing_ended(directory);
			(void)unlink(path);
			continue;
		}
		test_serving_set_step_delay(SHARING_STEP_NANOSECONDS);
		for (uint32_t index = 0; index < SHARING_OWNER_PROMPTS;
		     index++) {
			sharing_request(request,
					keys[index == stranger ? 1u : 0],
					(char)('A' + index), SHARING_CHARACTERS,
					0);
			descriptors[index] = connected();
			sent(descriptors[index], request);
		}
		uint32_t cached[SHARING_OWNER_PROMPTS];
		for (uint32_t index = 0; index < SHARING_OWNER_PROMPTS;
		     index++) {
			(void)received(descriptors[index], response,
				       RESPONSE_CAPACITY);
			cached[index] = cached_tokens(response);
		}
		expect((cached[stranger] != 0) == (is_global != 0),
		       "a beginning on its way serves another user only in the global scope");
		named_get(request, "/v1/anemone/stats", keys[NAMED_USERS - 1u],
			  response);
		const struct json_value global =
			live_member(live_document(response), "global");
		expect(live_integer(global, "shared_prefixes") == 1u &&
			       live_integer(global, "shared_prefix_waits") ==
				       (is_global != 0 ?
						SHARING_OWNER_PROMPTS -
							SHARING_MOST_WHOLE :
						1u),
		       "one beginning, and only its users' prompts wait for it");
		sharing_request(request, keys[NAMED_USERS - 1u],
				(char)('A' + SHARING_OWNER_PROMPTS),
				SHARING_CHARACTERS, 0);
		(void)exchange(request, response);
		expect((cached_tokens(response) >= SHARING_LEAST_TOKENS) ==
				       (is_global != 0) &&
			       (is_global != 0 || cached_tokens(response) == 0),
		       "nor does a beginning already saved");
		server_stopped(&running);
		sharing_ended(directory);
		(void)unlink(path);
	}
}

int main(void)
{
	static char response[RESPONSE_CAPACITY];
	uint64_t table_bytes = 0;
	struct text_tokenizer *tokenizer = NULL;
	struct inference_engine *engine = NULL;
	for (uint32_t index = 0; index < LONG_SCRIPT; index++) {
		long_script[index] = 'x';
	}
	long_script[LONG_SCRIPT] = END;
	tool_script[0] = 'p';
	tool_script[1] = THINK_END;
	for (size_t index = 0; index < strlen(TOOL_SCRIPT_TEXT); index++) {
		tool_script[index + TOOL_SCRIPT_PREFIX_TOKENS] =
			(unsigned char)TOOL_SCRIPT_TEXT[index];
	}
	tool_script[TOOL_SCRIPT_TOKENS - 1u] = END;
	for (size_t index = 0; index < strlen(CALL_SCRIPT); index++) {
		call_script[index] = (unsigned char)CALL_SCRIPT[index];
	}
	call_script[strlen(CALL_SCRIPT)] = END;
	for (size_t index = 0; index < strlen(EOF_CALL_SCRIPT); index++) {
		eof_call_script[index] = (unsigned char)EOF_CALL_SCRIPT[index];
	}
	eof_call_script[strlen(EOF_CALL_SCRIPT)] = END;
	for (size_t index = 0; index < strlen(BAD_CALL_SCRIPT); index++) {
		bad_call_script[index] = (unsigned char)BAD_CALL_SCRIPT[index];
	}
	bad_call_script[strlen(BAD_CALL_SCRIPT)] = END;
	test_heads();
	test_chunked();
	test_keys();
	test_identity_metadata();
	test_open_refusals();
	test_open_shared_directory();
	void *const tables = test_serving_tables(&table_bytes);
	if (tables == NULL ||
	    test_tokenizer_open(tables, table_bytes, &tokenizer) != STATUS_OK ||
	    test_serving_open(CONTEXT, scripts, SCRIPTS, &engine) !=
		    STATUS_OK) {
		(void)printf(
			"FAILED: the tokenizer or the engine of the fixture does not open\n");
		/* what the fixture holds, opened or not (a machine without the kernels' builds) */
		test_serving_close();
		tokenizer_close(tokenizer);
		free(tables);
		return 1;
	}
	struct running_server running = { .engine = engine,
					  .tokenizer = tokenizer };
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS, /* seed 0: script 0 */
		.defaults = { .format = &test_synthetic_prompt_format,
			      .max_tokens = UINT32_MAX,
			      .top_p = 1.0f,
			      .is_seeded = true }
	};
	if (server_started(&running, &options)) {
		test_connection_limit(SERVER_DEFAULT_QUEUE_DEPTH, 1);
		test_exchanges(tokenizer);
		test_reasoning_usage();
		test_json_answers();
		test_synthetic_calls(tokenizer);
		test_responses(tokenizer);
		test_queue_and_leaving(SERVER_DEFAULT_QUEUE_DEPTH, 1);
		test_kept_lag(tokenizer);
		test_finished_statistics();
		test_head_deadline();
		test_no_descriptor(running.thread);
		server_stopped(&running);
	}
	context_text = "a server with a key";
	char path[sizeof(KEY_FILE_PATTERN)];
	key_file_write(path, KEY "\n", OWNER_ONLY);
	options.key_file = path;
	running = (struct running_server){ .engine = engine,
					   .tokenizer = tokenizer };
	if (server_started(&running, &options)) {
		(void)exchange(
			"GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n",
			response);
		expect(strncmp(response, "HTTP/1.1 401 ",
			       strlen("HTTP/1.1 401 ")) == 0,
		       "statistics without the key is refused");
		(void)exchange(
			"GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " KEY
			"\r\n\r\n",
			response);
		const struct json_value authorized = live_document(response);
		expect(live_integer(live_member(authorized, "global"),
				    "refused_auth") == 1,
		       "authenticated statistics exposes the auth refusal without its credential");
		expect(strstr(response, KEY) == NULL,
		       "statistics never contains the key");
		test_authenticated_statistics_client(path);
		(void)exchange("GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n",
			       response);
		expect(strncmp(response, "HTTP/1.1 401 ",
			       strlen("HTTP/1.1 401 ")) == 0 &&
			       strstr(response, "WWW-Authenticate: Bearer") !=
				       NULL,
		       "no key: 401");
		(void)exchange(
			"GET /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer abcdefghijklmnop\r\n\r\n",
			response);
		expect(strncmp(response, "HTTP/1.1 401 ",
			       strlen("HTTP/1.1 401 ")) == 0,
		       "a wrong key: 401");
		(void)exchange(
			"GET /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " KEY
			"\r\n\r\n",
			response);
		expect(strncmp(response, "HTTP/1.1 200 ",
			       strlen("HTTP/1.1 200 ")) == 0,
		       "the key: 200");
		(void)exchange("GET /health HTTP/1.1\r\nHost: x\r\n\r\n",
			       response);
		expect(strncmp(response, "HTTP/1.1 200 ",
			       strlen("HTTP/1.1 200 ")) == 0,
		       "/health needs no key");
		server_stopped(&running);
	}
	expect(unlink(path) == 0, "removed");
	test_statistics_stream_equivalence(tokenizer, engine);
	test_blocked_statistics_output(tokenizer, engine);
	test_serving_close();
	test_configured_queues(tokenizer);
	test_engine_failure(tokenizer);
	test_stop_told(tokenizer);
	test_stop_in_flood(tokenizer);
	test_wide_slots(tokenizer);
	test_sampling_requests(tokenizer);
	test_metrics_without_printer(tokenizer);
	test_session_directory(tokenizer);
	test_session_disk(tokenizer);
	test_end_beside_file(tokenizer);
	test_end_unanswered(tokenizer);
	test_prompt_checkpoint(tokenizer);
	test_lost_prefix(tokenizer);
	test_exact_prefix_server(tokenizer);
	test_cached_tokens_read_again(tokenizer, false);
	test_cached_tokens_read_again(tokenizer, true);
	test_exact_prefix_schedule(tokenizer);
	test_fork_prefix_qualification(tokenizer);
	test_draft_usage(tokenizer);
	test_named_users(tokenizer);
	test_user_fairness(tokenizer);
	test_snapshot_fifo_selection();
	test_queue_overtakes();
	test_queue_overtakes_most();
	test_namespace_continuation(tokenizer);
	test_chats_in_turns(tokenizer);
#if CHECKING_HOOKS_ENABLED
	test_pool_hold(tokenizer);
#endif
	test_shared_beginnings(tokenizer);
	test_shared_beginnings_owners(tokenizer);
	test_pool_itself(tokenizer);
	test_two_users(tokenizer, true, false);
	test_two_users(tokenizer, false, false);
	test_two_users(tokenizer, false, true);
	tokenizer_close(tokenizer);
	free(tables);
	(void)printf(
		"waiting request records: connection=%zu request=%zu live_request=%zu token_id=%zu fifo_index=%zu\n",
		sizeof(struct connection), sizeof(struct chat_request),
		sizeof(struct live_request_record), sizeof(uint32_t),
		sizeof(uint32_t));
	(void)printf("server_test: %d failures\n", failures);
	return failures == 0 ? 0 : 1;
}
