/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * server_render_test: GET /load and POST /v1/chat/completions/render against server.h. The two routes' heads and
 * responses, and the requests in flight counted on a server's records. Then a server on the loopback over
 * serving_fixture.h's engine, through real sockets: the ids /render answers are the prompt the engine reads and the
 * options its template gets when the same body is served, with tools, reasoning, response_format and several turns; a
 * render runs no step; beside a full queue, which refuses a chat, it is answered and the load stays what it was; it
 * claims no tokenizer cache entry and leaves a session's whole; bodies with images, too long or malformed are 400 and
 * in no count of refused requests; both routes ask for the key.
 */
#include <arpa/inet.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "common/json.h"
#include "engine/input/image/request_images.h"
#include "engine/input/tokenizer/tokenizer.h"
#include "engine/server/server.h"
#include "engine/server/server_internal.h"
#include "support/serving_fixture.h"
#include "support/test_pretokenizer.h"
#include "support/test_prompt_format.h"

#define END TEST_SERVING_END_TOKEN
#define CONTEXT 4096u
#define RESPONSE_CAPACITY 262144u
#define REQUEST_CAPACITY 16384u
#define BODY_CAPACITY 8192u
#define LONG_CONTENT_BYTES 5000u /* a token each: more than CONTEXT */
#define FIRST_PORT 40000u
#define PORT_SPREAD 20000u
#define PORT_ATTEMPTS 64u
#define RECEIVE_SECONDS 10
#define STOP_PIPE_ENDS 2
#define DECIMAL_BASE 10
#define LONG_SCRIPT 2000u
#define STEP_NANOSECONDS 5000000ull /* the long script then takes 10 s */
#define LOOK_NANOSECONDS 2000000l
#define LOOKS_MOST 2000u
#define LOAD_FULL 2u /* a request in the one slot, one in the queue of one */
#define CACHE_SLOTS 4u
#define SHARED_CONTENT_BYTES 600u /* past the 256 bytes a cache entry must share */
#define IMAGE_IDENTITY 1u /* any: no image is encoded here */
#define KEY "abcdefghijklmnop0123456789-._~+/="
#define KEY_FILE_PATTERN "/tmp/anemone_render_test_XXXXXX"
#define FLIGHT_SLOTS 2u
#define FLIGHT_WAITING 3u
#define FLIGHT_REQUESTS 5u /* those waiting, one a slot runs, one of images */
#define TOKEN_IDS 3u
#define RENDER_PATH "/v1/chat/completions/render"
#define CHAT_PATH "/v1/chat/completions"
#define USER_HI "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]"
#define TOOLS                                                                  \
	"\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"lookup\"," \
	"\"parameters\":{}}}]"

enum script { SCRIPT_HI, SCRIPT_LONG, SCRIPT_JSON, SCRIPTS };

/* What the prompt template was last given beside the messages */
struct render_seen {
	uint32_t effort;
	uint32_t format_bytes;
	uint32_t tools_bytes;
	uint32_t next_cache; /* the server's next_request_cache then */
	uint32_t prompt_bytes;
	uint32_t cached_bytes; /* the most of the prompt that a request cache then began with */
};

struct running_server {
	struct http_server *server;
	struct inference_engine *engine;
	const struct text_tokenizer *tokenizer;
	int stop[STOP_PIPE_ENDS];
	result_status status;
	pthread_t thread;
};

static int failures = 0;
static const char *context_text = "";
static uint32_t port;
static uint32_t long_script[LONG_SCRIPT + 1];
static const uint32_t hi_script[] = { 'H', 'i', END };
static const uint32_t json_script[] = { '{', '}', END };
static const uint32_t *const scripts[SCRIPTS] = { hi_script, long_script,
						  json_script };
static const struct http_server *seen_server; /* set before its thread begins */
static atomic_uint seen_effort, seen_format_bytes, seen_tools_bytes,
	seen_next_cache, seen_prompt_bytes, seen_cached_bytes;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: %s: %s\n", context_text, what);
		failures++;
	}
}

static void look_pause(void)
{
	const struct timespec pause = { 0, LOOK_NANOSECONDS };
	expect(nanosleep(&pause, NULL) == 0, "the test sleeps");
}

/* ---- the parts ------------------------------------------------------------------------------------------------ */

static void test_heads(void)
{
	static const struct {
		const char *text;
		uint32_t refusal, route;
	} cases[] = {
		{ "GET /load HTTP/1.1\r\nHost: x\r\n\r\n", 0, CHAT_ROUTE_LOAD },
		{ "POST /load HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n",
		  HTTP_METHOD_NOT_ALLOWED, 0 },
		{ "GET /load HTTP/1.1\r\nHost: x\r\nContent-Length: 1\r\n\r\n",
		  HTTP_BAD_REQUEST, 0 },
		{ "GET /loads HTTP/1.1\r\nHost: x\r\n\r\n", HTTP_NOT_FOUND, 0 },
		{ "get /load HTTP/1.1\r\nHost: x\r\n\r\n",
		  HTTP_METHOD_NOT_ALLOWED, 0 },
		{ "Post " RENDER_PATH
		  " HTTP/1.1\r\nHost: x\r\nContent-Length: 1\r\n\r\n",
		  HTTP_METHOD_NOT_ALLOWED, 0 },
		{ "POST " RENDER_PATH
		  " HTTP/1.1\r\nHost: x\r\nContent-Length: 1\r\n\r\n",
		  0, CHAT_ROUTE_RENDER },
		{ "POST " RENDER_PATH
		  " HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n",
		  0, CHAT_ROUTE_RENDER },
		{ "POST " RENDER_PATH " HTTP/1.1\r\nHost: x\r\n\r\n",
		  HTTP_LENGTH_REQUIRED, 0 },
		{ "GET " RENDER_PATH " HTTP/1.1\r\nHost: x\r\n\r\n",
		  HTTP_METHOD_NOT_ALLOWED, 0 },
		{ "POST " CHAT_PATH
		  " HTTP/1.1\r\nHost: x\r\nContent-Length: 1\r\n\r\n",
		  0, CHAT_ROUTE_COMPLETIONS }
	};
	for (uint32_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		struct server_head head = { 0 };
		context_text = cases[index].text;
		expect(server_head_read(cases[index].text,
					strlen(cases[index].text), &head),
		       "a whole head");
		expect(head.refusal == cases[index].refusal, "the refusal");
		expect(head.refusal != 0 || head.route == cases[index].route,
		       "the route");
	}
	static const char render[] =
		"POST " RENDER_PATH
		" HTTP/1.1\r\nHost: x\r\nContent-Length: 1\r\n\r\n";
	struct server_head head = { 0 };
	context_text = "a render without its option";
	expect(server_head_read_options(render, strlen(render), false, false,
					false, &head) &&
		       head.refusal == HTTP_NOT_FOUND,
	       "an unknown path");
}

/* Whether a response's bytes begin with head and end with an empty line and body. */
static bool response_is(const char *response, const char *head,
			const char *body)
{
	const char *const end = strstr(response, "\r\n\r\n");
	return strncmp(response, head, strlen(head)) == 0 && end != NULL &&
	       strcmp(end + strlen("\r\n\r\n"), body) == 0;
}

static void test_responses_written(void)
{
	static const uint32_t token_ids[TOKEN_IDS] = { 0, END, UINT32_MAX };
	struct byte_buffer output = { 0 };
	context_text = "the responses' bytes";
	chat_load_write(&output, LOAD_FULL);
	byte_buffer_write(&output, "", 1);
	expect(!output.is_short &&
		       response_is(output.bytes + output.sent,
				   "HTTP/1.1 200 OK\r\n"
				   "Content-Type: application/json\r\n",
				   "{\"server_load\": 2}"),
	       "the load's");
	chat_render_write(&output, token_ids, TOKEN_IDS);
	byte_buffer_write(&output, "", 1);
	expect(!output.is_short &&
		       response_is(output.bytes + output.sent,
				   "HTTP/1.1 200 OK\r\n"
				   "Content-Type: application/json\r\n",
				   "{\"token_ids\":[0,257,4294967295]}"),
	       "the ids'");
	const struct chat_refusal refusal = { HTTP_METHOD_NOT_ALLOWED, NULL,
					      NULL, 0, 0 };
	chat_refusal_write(&output, &refusal, NULL, CHAT_ROUTE_RENDER);
	byte_buffer_write(&output, "", 1);
	expect(strstr(output.bytes + output.sent, "Allow: POST\r\n") != NULL,
	       "/render allows POST");
	chat_refusal_write(&output, &refusal, NULL, CHAT_ROUTE_LOAD);
	byte_buffer_write(&output, "", 1);
	expect(strstr(output.bytes + output.sent, "Allow: GET\r\n") != NULL,
	       "/load allows GET");
	byte_buffer_free(&output);
}

/* A slot that saves, loads or runs a shared beginning works for a request that is counted as waiting. */
static void test_requests_counted(void)
{
	static uint32_t token_ids[1];
	struct http_server *const server = calloc(1, sizeof(*server));
	context_text = "the requests in flight";
	if (server == NULL) {
		expect(false, "a server's records");
		return;
	}
	server->description.session_slot_count = FLIGHT_SLOTS;
	server->queue_depth = SERVER_DEFAULT_QUEUE_DEPTH;
	if (server_tables(server) != STATUS_OK) {
		expect(false, "the run's tables");
		free(server);
		return;
	}
	expect(server_requests_in_flight(server) == 0, "none");
	server->waiting_count = FLIGHT_WAITING;
	server->active[0].token_ids = token_ids;
	server->active[1].token_ids = token_ids;
	server->active[1].operation = SERVER_SHARED_PREFIX;
	server->connections[0].phase = PHASE_IMAGES;
	server->connections[1].phase = PHASE_READING;
	expect(server_requests_in_flight(server) == FLIGHT_REQUESTS,
	       "waiting, running and with images in preparation, each once");
	server_tables_free(server);
	free(server);
}

/* ---- through sockets ------------------------------------------------------------------------------------------ */

/* The synthetic format's prompt, what it was made of noted on the server's thread. */
MUST_CHECK static result_status
noted_render(const char *messages_json, size_t messages_byte_count,
	     const char *tools_json, size_t tools_byte_count,
	     const struct model_prompt_options *options, char *prompt_out,
	     size_t prompt_capacity, size_t *prompt_byte_count_out,
	     struct model_prompt_spans *spans_out)
{
	atomic_store(&seen_effort,
		     options->is_thinking ? options->reasoning_effort : 0u);
	atomic_store(&seen_format_bytes,
		     (uint32_t)options->response_format_byte_count);
	atomic_store(&seen_tools_bytes, (uint32_t)tools_byte_count);
	atomic_store(&seen_next_cache, seen_server->next_request_cache);
	const result_status status = test_synthetic_prompt_format.render_spans(
		messages_json, messages_byte_count, tools_json,
		tools_byte_count, options, prompt_out, prompt_capacity,
		prompt_byte_count_out, spans_out);
	uint32_t cached = 0;
	for (uint32_t index = 0;
	     status == STATUS_OK &&
	     index < seen_server->description.session_slot_count;
	     index++) {
		const uint32_t common = tokenizer_cache_common_prefix(
			seen_server->request_caches[index], prompt_out,
			*prompt_byte_count_out);
		cached = common > cached ? common : cached;
	}
	atomic_store(&seen_prompt_bytes,
		     status == STATUS_OK ? (uint32_t)*prompt_byte_count_out :
					   0u);
	atomic_store(&seen_cached_bytes, cached);
	return status;
}

static struct render_seen render_seen(void)
{
	return (struct render_seen){ atomic_load(&seen_effort),
				     atomic_load(&seen_format_bytes),
				     atomic_load(&seen_tools_bytes),
				     atomic_load(&seen_next_cache),
				     atomic_load(&seen_prompt_bytes),
				     atomic_load(&seen_cached_bytes) };
}

static void *server_main(void *argument)
{
	struct running_server *const running = argument;
	running->status = server_run(running->server, running->engine,
				     running->tokenizer, running->stop[0]);
	return NULL;
}

/* A server of these options on the fixture's engine, in a thread of its own, on the first free port. */
static bool server_started(struct running_server *running,
			   struct server_options *options)
{
	result_status status = STATUS_INPUT_OUTPUT_ERROR;
	for (uint32_t attempt = 0;
	     attempt < PORT_ATTEMPTS && status == STATUS_INPUT_OUTPUT_ERROR;
	     attempt++) {
		options->port = FIRST_PORT +
				((uint32_t)getpid() + attempt) % PORT_SPREAD;
		status = server_open(options, &running->server);
	}
	port = options->port;
	seen_server = running->server;
	const bool is_started =
		status == STATUS_OK && pipe(running->stop) == 0 &&
		pthread_create(&running->thread, NULL, server_main, running) ==
			0;
	expect(is_started, "a server and its stop pipe");
	return is_started;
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

/* A connection on which request was sent whole; -1 for none. */
static int asked(const char *request)
{
	const struct timeval limit = { RECEIVE_SECONDS, 0 };
	struct sockaddr_in address = { .sin_family = AF_INET,
				       .sin_port = htons((uint16_t)port) };
	const size_t length = strlen(request);
	const int descriptor = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
	expect(descriptor >= 0 &&
		       inet_pton(AF_INET, SERVER_DEFAULT_ADDRESS,
				 &address.sin_addr) == 1 &&
		       setsockopt(descriptor, SOL_SOCKET, SO_RCVTIMEO, &limit,
				  sizeof(limit)) == 0 &&
		       connect(descriptor, (const struct sockaddr *)&address,
			       sizeof(address)) == 0 &&
		       send(descriptor, request, length, MSG_NOSIGNAL) ==
			       (ssize_t)length,
	       "connected, and the request sent whole");
	return descriptor;
}

/* The whole response to request, NUL-terminated, in response[RESPONSE_CAPACITY]. */
static void exchange(const char *request, char *response)
{
	const int descriptor = asked(request);
	size_t length = 0;
	for (ssize_t count = 1; descriptor >= 0 && count > 0 &&
				length + 1u < RESPONSE_CAPACITY;) {
		count = recv(descriptor, response + length,
			     RESPONSE_CAPACITY - 1u - length, 0);
		expect(count >= 0, "received before the limit");
		length += count > 0 ? (size_t)count : 0;
	}
	response[length] = '\0';
	expect(descriptor < 0 || close(descriptor) == 0, "closed");
}

/* A POST of body to path, with these further header lines, in request[REQUEST_CAPACITY]. */
static const char *post(char *request, const char *path, const char *lines,
			const char *body)
{
	const int length = snprintf(
		request, REQUEST_CAPACITY,
		"POST %s HTTP/1.1\r\nHost: x\r\n%sContent-Length: %zu\r\n\r\n%s",
		path, lines, strlen(body), body);
	expect(length > 0 && (size_t)length < REQUEST_CAPACITY,
	       "the request fits");
	return request;
}

static bool status_is(const char *response, const char *status)
{
	static const char version[] = "HTTP/1.1 ";
	return strncmp(response, version, strlen(version)) == 0 &&
	       strncmp(response + strlen(version), status, strlen(status)) == 0;
}

/* A member of an object, its text NULL where there is none. */
static struct json_value member_of(struct json_value object, const char *name)
{
	char bytes[BODY_CAPACITY];
	struct json_scratch scratch = { bytes, sizeof(bytes), 0, false };
	struct json_value key = { 0 }, value = { 0 };
	if (object.text != NULL && object.text[object.begin] == '{') {
		for (size_t cursor = object.begin;
		     json_next(object, &cursor, &key, &value);) {
			if (json_string_is(&scratch, key, name))
				return value;
		}
	}
	return (struct json_value){ 0 };
}

/* The JSON body of a 200. */
static struct json_value answered(const char *response)
{
	const char *const end = strstr(response, "\r\n\r\n");
	struct json_value document = { 0 };
	const bool is_whole =
		status_is(response, "200 ") && end != NULL &&
		json_read_document(end + strlen("\r\n\r\n"),
				   strlen(end + strlen("\r\n\r\n")),
				   &document) == JSON_DOCUMENT_VALID;
	expect(is_whole, "200 with a JSON body");
	return is_whole ? document : (struct json_value){ 0 };
}

static uint64_t integer_of(struct json_value object, const char *name)
{
	const struct json_value value = member_of(object, name);
	expect(value.text != NULL, name);
	return value.text != NULL ?
		       strtoull(value.text + value.begin, NULL, DECIMAL_BASE) :
		       UINT64_MAX;
}

/* The ids of a render's response, at most CONTEXT; their count, 0 where it has none. */
static uint32_t token_ids_of(const char *response, uint32_t *token_ids)
{
	const struct json_value array =
		member_of(answered(response), "token_ids");
	struct json_value value = { 0 };
	uint32_t count = 0;
	if (array.text == NULL || array.text[array.begin] != '[')
		return 0;
	for (size_t cursor = array.begin;
	     count < CONTEXT && json_next(array, &cursor, NULL, &value);)
		token_ids[count++] = (uint32_t)strtoul(
			value.text + value.begin, NULL, DECIMAL_BASE);
	return count;
}

static uint64_t load_now(char *response)
{
	exchange("GET /load HTTP/1.1\r\nHost: x\r\n\r\n", response);
	return integer_of(answered(response), "server_load");
}

/* Whether the load comes to be requests within LOOKS_MOST looks. */
static bool load_becomes(uint64_t requests, char *response)
{
	bool is_reached = false;
	for (uint32_t look = 0; look < LOOKS_MOST && !is_reached; look++) {
		is_reached = load_now(response) == requests;
		if (!is_reached)
			look_pause();
	}
	return is_reached;
}

/* Each body rendered, then served: the ids are those the engine read, and the template was given the same. */
static void test_ids_served(void)
{
	static const struct {
		const char *name, *members;
		uint32_t last_token, script;
		bool has_tools, has_format;
	} cases[] = {
		{ "a plain request, reasoning by the server's default", USER_HI,
		  TEST_SERVING_REASONING_BEGIN_TOKEN, SCRIPT_HI, false, false },
		{ "reasoning off", USER_HI ",\"reasoning_effort\":\"none\"",
		  TEST_SERVING_REASONING_END_TOKEN, SCRIPT_HI, false, false },
		{ "reasoning at its most", USER_HI
		  ",\"reasoning_effort\":\"max\"",
		  TEST_SERVING_REASONING_BEGIN_TOKEN, SCRIPT_HI, false, false },
		{ "tools", USER_HI "," TOOLS ",\"tool_choice\":\"auto\"",
		  TEST_SERVING_REASONING_BEGIN_TOKEN, SCRIPT_HI, true, false },
		{ "tools that tool_choice leaves out",
		  USER_HI "," TOOLS ",\"tool_choice\":\"none\"",
		  TEST_SERVING_REASONING_BEGIN_TOKEN, SCRIPT_HI, false, false },
		{ "a response_format",
		  USER_HI ",\"reasoning_effort\":\"none\","
			  "\"response_format\":{\"type\":\"json_schema\","
			  "\"json_schema\":{\"name\":\"n\",\"schema\":{\"type\":\"object\"}}}",
		  TEST_SERVING_REASONING_END_TOKEN, SCRIPT_JSON, false, true },
		{ "several turns, with a marker's text and an escape",
		  "\"messages\":[{\"role\":\"system\",\"content\":\"be brief\"},"
		  "{\"role\":\"user\",\"content\":\"say <think> \\u00e9\\n\"},"
		  "{\"role\":\"assistant\",\"content\":\"no\"},"
		  "{\"role\":\"user\",\"content\":\"and now?\"}]",
		  TEST_SERVING_REASONING_BEGIN_TOKEN, SCRIPT_HI, false, false }
	};
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		body[BODY_CAPACITY];
	static uint32_t token_ids[CONTEXT];
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		context_text = cases[index].name;
		(void)snprintf(body, sizeof(body), "{%s,\"seed\":%u}",
			       cases[index].members, cases[index].script);
		const uint64_t steps = test_serving_step_count();
		exchange(post(request, RENDER_PATH, "", body), response);
		const uint32_t count = token_ids_of(response, token_ids);
		const struct render_seen rendered = render_seen();
		expect(test_serving_step_count() == steps,
		       "a render runs no step");
		expect(count != 0 &&
			       token_ids[count - 1u] == cases[index].last_token,
		       "the prompt ends as its reasoning effort asks");
		expect((rendered.tools_bytes != 0) == cases[index].has_tools &&
			       (rendered.format_bytes != 0) ==
				       cases[index].has_format,
		       "the template is given the tools and the format");
		exchange(post(request, CHAT_PATH, "", body), response);
		const struct render_seen served = render_seen();
		expect(rendered.effort == served.effort &&
			       rendered.format_bytes == served.format_bytes &&
			       rendered.tools_bytes == served.tools_bytes,
		       "the request served gives the template the same");
		expect(integer_of(member_of(answered(response), "usage"),
				  "prompt_tokens") == count,
		       "as many tokens as the request served");
		bool is_same = count != 0;
		for (uint32_t place = 0; is_same && place < count; place++)
			is_same = test_serving_token_read(place) ==
				  token_ids[place];
		expect(is_same, "the engine read these ids");
	}
	context_text = "the statistics";
	exchange("GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n", response);
	const struct json_value global =
		member_of(answered(response), "global");
	expect(integer_of(global, "render_requests") ==
			       sizeof(cases) / sizeof(cases[0]) &&
		       integer_of(global, "served_requests") ==
			       sizeof(cases) / sizeof(cases[0]) &&
		       member_of(global, "render_ms").text != NULL,
	       "renders are counted apart from the requests served");
}

static void test_refusals(void)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		body[BODY_CAPACITY], content[LONG_CONTENT_BYTES + 1u];
	context_text = "renders refused";
	exchange(post(request, RENDER_PATH, "", "{\"messages\":["), response);
	expect(status_is(response, "400 ") &&
		       strstr(response, "{\"error\":{\"message\":") != NULL,
	       "no JSON: 400 with an error");
	exchange(post(request, RENDER_PATH, "",
		      "{" USER_HI ",\"functions\":[{}]}"),
		 response);
	expect(status_is(response, "400 ") &&
		       strstr(response, "\"param\":\"functions\"") != NULL,
	       "a member no chat takes: 400, named");
	memset(content, 'a', LONG_CONTENT_BYTES);
	content[LONG_CONTENT_BYTES] = '\0';
	(void)snprintf(
		body, sizeof(body),
		"{\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}]}",
		content);
	exchange(post(request, RENDER_PATH, "", body), response);
	expect(status_is(response, "400 ") &&
		       strstr(response,
			      "\"code\":\"context_length_exceeded\"") != NULL,
	       "a prompt past the context: 400, as it is served");
	exchange("GET " RENDER_PATH " HTTP/1.1\r\nHost: x\r\n\r\n", response);
	expect(status_is(response, "405 ") &&
		       strstr(response, "Allow: POST\r\n") != NULL,
	       "a GET: 405");
	exchange("GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n", response);
	const struct json_value global =
		member_of(answered(response), "global");
	const struct json_value users = member_of(global, "users");
	struct json_value user = { 0 };
	size_t cursor = users.begin;
	expect(integer_of(global, "refused_400") == 0,
	       "none is a request refused");
	expect(users.text != NULL && json_next(users, &cursor, NULL, &user) &&
		       integer_of(user, "refused") == 0,
	       "nor one of its user's");
}

static void image_refused(const char *what)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY];
	exchange(
		post(request, RENDER_PATH, "",
		     "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\","
		     "\"image_url\":\"https://image.example/a\"}]}]}"),
		response);
	expect(status_is(response, "400 ") &&
		       strstr(response, "\"code\":\"" CHAT_IMAGES_UNSUPPORTED
					"\"") != NULL,
	       what);
}

/* One request in the slot and one in the queue of one: a chat is 503, a render is not, and changes no load. */
static void test_queue_full(void)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		body[BODY_CAPACITY];
	static uint32_t token_ids[CONTEXT];
	int clients[LOAD_FULL];
	context_text = "beside a full queue";
	expect(load_becomes(0, response) &&
		       response_is(response, "HTTP/1.1 200 OK\r\n",
				   "{\"server_load\": 0}"),
	       "no load before, in the router's form");
	test_serving_set_step_delay(STEP_NANOSECONDS);
	(void)snprintf(body, sizeof(body),
		       "{" USER_HI ",\"seed\":%u,\"stream\":true}",
		       (uint32_t)SCRIPT_LONG);
	(void)post(request, CHAT_PATH, "", body);
	for (uint32_t client = 0; client < LOAD_FULL; client++) {
		clients[client] = asked(request);
		expect(load_becomes(client + 1u, response),
		       "each request is load, running or waiting");
	}
	exchange(request, response);
	expect(status_is(response, "503 "), "a chat more is refused");
	exchange(post(request, RENDER_PATH, "", body), response);
	expect(token_ids_of(response, token_ids) != 0, "a render is answered");
	expect(load_now(response) == LOAD_FULL,
	       "neither stays: the load is as before");
	for (uint32_t client = 0; client < LOAD_FULL; client++)
		expect(clients[client] < 0 || close(clients[client]) == 0,
		       "closed");
	expect(load_becomes(0, response), "clients that leave are no load");
	test_serving_set_step_delay(0);
}

/* A template sees the server's rotation as the requests before it left it. */
static void test_caches_kept(void)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY];
	static uint32_t token_ids[CONTEXT];
	static const char body[] = "{" USER_HI ",\"seed\":0,\"max_tokens\":1}";
	static const char *const sessions[] = { "x-session-id: a\r\n",
						"x-session-id: b\r\n", "" };
	context_text = "renders and the tokenizer's caches";
	for (size_t index = 0; index < sizeof(sessions) / sizeof(sessions[0]);
	     index++) {
		exchange(post(request, RENDER_PATH, sessions[index], body),
			 response);
		expect(token_ids_of(response, token_ids) != 0, "rendered");
	}
	exchange(post(request, CHAT_PATH, sessions[0], body), response);
	expect(status_is(response, "200 "), "served");
	expect(render_seen().next_cache == 0,
	       "the renders before claimed no entry");
	exchange(post(request, RENDER_PATH, sessions[1], body), response);
	expect(render_seen().next_cache == 1, "the request served claimed one");
	exchange(post(request, RENDER_PATH, sessions[1], body), response);
	expect(render_seen().next_cache == 1, "and the render behind it none");
}

/* A session's request, a render of its session that shares most of its text and ends otherwise, and the request again:
 * the entry still holds all of its text, and the request is encoded through it, not through another. */
static void test_cache_intact(void)
{
	static const char session[] = "x-session-id: a\r\n";
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		served[BODY_CAPACITY], diverging[BODY_CAPACITY],
		content[SHARED_CONTENT_BYTES + 1u];
	static uint32_t token_ids[CONTEXT];
	static const char form[] =
		"{\"messages\":[{\"role\":\"user\",\"content\":\"%s%s\"}],"
		"\"seed\":0,\"max_tokens\":1}";
	context_text = "a diverging render and its session's cache";
	memset(content, 'a', SHARED_CONTENT_BYTES);
	content[SHARED_CONTENT_BYTES] = '\0';
	(void)snprintf(served, sizeof(served), form, content, "first");
	(void)snprintf(diverging, sizeof(diverging), form, content, "other");
	exchange(post(request, CHAT_PATH, session, served), response);
	expect(status_is(response, "200 "), "served");
	exchange(post(request, RENDER_PATH, session, diverging), response);
	expect(token_ids_of(response, token_ids) != 0, "rendered");
	const struct render_seen rendered = render_seen();
	expect(rendered.cached_bytes >= SHARED_CONTENT_BYTES &&
		       rendered.cached_bytes < rendered.prompt_bytes,
	       "the render shares the entry's beginning, not its end");
	exchange(post(request, CHAT_PATH, session, served), response);
	expect(status_is(response, "200 "), "served again");
	const struct render_seen again = render_seen();
	expect(again.prompt_bytes != 0 &&
		       again.cached_bytes == again.prompt_bytes,
	       "the entry holds the request's whole text yet");
	exchange(post(request, RENDER_PATH, session, served), response);
	expect(render_seen().next_cache == again.next_cache,
	       "the request reused it: it claimed no other");
}

static void test_key_asked(void)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY];
	static uint32_t token_ids[CONTEXT];
	context_text = "a server with a key";
	exchange("GET /load HTTP/1.1\r\nHost: x\r\n\r\n", response);
	expect(status_is(response, "401 "), "/load without it: 401");
	exchange("GET /load HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " KEY
		 "\r\n\r\n",
		 response);
	expect(integer_of(answered(response), "server_load") == 0,
	       "/load with it");
	exchange(post(request, RENDER_PATH, "", "{" USER_HI "}"), response);
	expect(status_is(response, "401 "), "/render without it: 401");
	exchange(post(request, RENDER_PATH,
		      "Authorization: Bearer " KEY "\r\n", "{" USER_HI "}"),
		 response);
	expect(token_ids_of(response, token_ids) != 0, "/render with it");
}

/* An engine that keeps no row's logits can hold no answer to a format: both routes say so. */
static void test_format_unheld(void)
{
	static const char *const asked[] = {
		"{" USER_HI ",\"response_format\":{\"type\":\"json_object\"}}",
		"{" USER_HI ",\"response_format\":{\"type\":\"json_schema\","
		"\"json_schema\":{\"name\":\"n\",\"schema\":{\"type\":\"object\"}}}}"
	};
	static char rendered[RESPONSE_CAPACITY], served[RESPONSE_CAPACITY],
		request[REQUEST_CAPACITY];
	static uint32_t token_ids[CONTEXT];
	context_text = "an engine without its rows' logits";
	for (size_t index = 0; index < sizeof(asked) / sizeof(asked[0]);
	     index++) {
		exchange(post(request, RENDER_PATH, "", asked[index]),
			 rendered);
		exchange(post(request, CHAT_PATH, "", asked[index]), served);
		expect(status_is(rendered, "400 ") &&
			       strstr(rendered, "keeps each row's logits") !=
				       NULL &&
			       strcmp(rendered, served) == 0,
		       "a render is refused as the request would be");
	}
	exchange(post(request, RENDER_PATH, "", "{" USER_HI "}"), rendered);
	expect(token_ids_of(rendered, token_ids) != 0,
	       "one that asks for neither is rendered");
}

/* HEAD is no route's method; what refuses it ends behind the head. */
static void test_head_bare(void)
{
	static const struct {
		const char *path, *status;
	} cases[] = { { "/load", "405 " },
		      { RENDER_PATH, "405 " },
		      { "/none", "404 " } };
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY];
	context_text = "HEAD";
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		(void)snprintf(request, sizeof(request),
			       "HEAD %s HTTP/1.1\r\nHost: x\r\n\r\n",
			       cases[index].path);
		exchange(request, response);
		const char *const end = strstr(response, "\r\n\r\n");
		expect(strstr(response, "Content-Length") == NULL,
		       "it gives no length, which would not be GET's");
		expect(status_is(response, cases[index].status) &&
			       end != NULL && end[strlen("\r\n\r\n")] == '\0',
		       "its refusal has no body");
	}
}

static void test_render_off(void)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY];
	context_text = "a server without the option";
	exchange(post(request, RENDER_PATH, "", "{" USER_HI "}"), response);
	expect(status_is(response, "404 "), "/render is no path of it");
	exchange("GET /load HTTP/1.1\r\nHost: x\r\n\r\n", response);
	expect(integer_of(answered(response), "server_load") == 0,
	       "/load needs no option");
}

/* No image comes this far: a render is refused before its images are prepared. */
MUST_CHECK static result_status no_plan(uint32_t width, uint32_t height,
					struct image_limits limits,
					struct image_plan *plan_out)
{
	(void)width;
	(void)height;
	(void)limits;
	(void)plan_out;
	return STATUS_UNSUPPORTED;
}

MUST_CHECK static result_status no_patches(const struct image_rgb *image,
					   const struct image_plan *plan,
					   uint16_t *patches_out,
					   size_t patch_capacity)
{
	(void)image;
	(void)plan;
	(void)patches_out;
	(void)patch_capacity;
	return STATUS_UNSUPPORTED;
}

/* The engine of the fixture as it is set now; NULL, and the fixture closed, where it does not open. */
static struct inference_engine *engine_opened(void)
{
	struct inference_engine *engine = NULL;
	const bool is_open = test_serving_open(CONTEXT, scripts, SCRIPTS,
					       &engine) == STATUS_OK;
	expect(is_open, "the fixture's engine opens");
	if (!is_open)
		test_serving_close();
	return is_open ? engine : NULL;
}

static void test_servers(const struct text_tokenizer *tokenizer)
{
	struct model_prompt_format format = test_synthetic_prompt_format;
	format.render_spans = noted_render;
	struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.queue_depth = 1,
		.user_queue_depth = 1,
		.chat_render = true,
		.defaults = { .format = &format,
			      .max_tokens = UINT32_MAX,
			      .top_p = 1.0f,
			      .reasoning_effort = TEST_SYNTHETIC_DEFAULT_EFFORT,
			      .is_seeded = true }
	};
	struct running_server running = { .engine = engine_opened(),
					  .tokenizer = tokenizer };
	if (running.engine != NULL) {
		if (server_started(&running, &options)) {
			test_ids_served();
			test_refusals();
			test_head_bare();
			context_text = "an image, no encoder";
			image_refused("refused by name");
			test_queue_full();
			server_stopped(&running);
		}
		char path[] = KEY_FILE_PATTERN;
		const int descriptor = mkstemp(path); /* its owner's alone */
		expect(descriptor >= 0 &&
			       write(descriptor, KEY "\n", strlen(KEY "\n")) ==
				       (ssize_t)strlen(KEY "\n") &&
			       close(descriptor) == 0,
		       "the key file is written");
		options.key_file = path;
		if (server_started(&running, &options)) {
			test_key_asked();
			server_stopped(&running);
		}
		options.key_file = NULL;
		expect(unlink(path) == 0, "removed");
		options.chat_render = false;
		if (server_started(&running, &options)) {
			test_render_off();
			server_stopped(&running);
		}
		options.chat_render = true;
		test_serving_close();
	}
	test_serving_set_row_logits(false);
	running.engine = engine_opened();
	if (running.engine != NULL) {
		if (server_started(&running, &options)) {
			test_format_unheld();
			server_stopped(&running);
		}
		test_serving_close();
	}
	test_serving_set_row_logits(true);
	const struct image_processor processor = { no_plan, no_patches };
	options.image_processor = &processor;
	test_serving_set_encoder(IMAGE_IDENTITY);
	test_serving_set_engine(CACHE_SLOTS, 1, TEST_SERVING_ROWS, 0);
	running.engine = engine_opened();
	if (running.engine != NULL) {
		if (server_started(&running, &options)) {
			test_caches_kept();
			test_cache_intact();
			context_text = "an image, and an encoder";
			image_refused("refused all the same");
			server_stopped(&running);
		}
		test_serving_close();
	}
}

int main(void)
{
	uint64_t table_bytes = 0;
	struct text_tokenizer *tokenizer = NULL;
	for (uint32_t index = 0; index < LONG_SCRIPT; index++)
		long_script[index] = 'x';
	long_script[LONG_SCRIPT] = END;
	test_heads();
	test_responses_written();
	test_requests_counted();
	void *const tables = test_serving_tables(&table_bytes);
	context_text = "the fixture";
	const bool is_open = tables != NULL &&
			     test_tokenizer_open(tables, table_bytes,
						 &tokenizer) == STATUS_OK;
	expect(is_open, "its tokenizer opens");
	if (is_open)
		test_servers(tokenizer);
	tokenizer_close(tokenizer);
	free(tables);
	(void)printf("server_render_test: %d failures\n", failures);
	return failures == 0 ? 0 : 1;
}
