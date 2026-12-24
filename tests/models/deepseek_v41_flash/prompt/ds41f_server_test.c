/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_server_test: the server over serving_fixture.h's engine on DeepSeek-V4.1-Flash's chat template
 * (prompt/ds41f_chat_template.h) and its DSML calls, through real sockets: its dialect (a streamed tool request
 * with replayed reasoning, thinking disabled over a positive effort, enabled with no positive effort refused), literal
 * marker text that reaches generation as ordinary pieces, the developer role rendered as the system's, a tool it
 * refuses, calls streamed with mixed whitespace and the tools-only prompt's empty system message, answers held to
 * their tools, a DSML block's finish, usage and live counters at EOF, malformed and at a limit, more image requests
 * at once than image workers, an image URL with downloads off, and a client, a server or an engine that leaves its
 * images.
 * The cases moved whole from tests/engine/server/server_test.c, which keeps the format-free ones on the
 * synthetic format.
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
#include "common/status.h"
#include "engine/input/image/request_images.h"
#include "engine/input/tokenizer/tokenizer.h"
#include "engine/server/server.h"
#include "models/deepseek_v41_flash/prompt/ds41f_chat_template.h"
#include "models/deepseek_v41_flash/vision/ds41f_vision_processor.h"
#include "support/serving_fixture.h"
#include "support/test_pretokenizer.h"
#include "support/test_prompt_format.h"

#define END TEST_SERVING_END_TOKEN
#define THINK_END TEST_SERVING_REASONING_END_TOKEN
#define CONTEXT 4096u
#define REST_LOOKS \
	100000u /* constraint_redraws: the statistics read at most so often until no slot is busy */
#define RESPONSE_CAPACITY 262144u
#define REQUEST_CAPACITY 4096u
#define IMAGE_REQUESTS 24u /* more than the server's image workers and jobs */
#define LOOPBACK_IMAGE_BODY                                                                   \
	"{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hi\"}," \
	"{\"type\":\"image_url\",\"image_url\":{\"url\":\"http://127.0.0.1:9/a.png\"}}]}]}"
/* a 1 by 1 BMP */
#define ONE_PIXEL_URL                                                            \
	"data:image/bmp;base64,Qk06AAAAAAAAADYAAAAoAAAAAQAAAAEAAAABABgAAAAAAAQA" \
	"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=="
#define SLOW_IMAGES 20u
#define LEFT_IMAGES \
	5u /* begun at most by a worker that is told to leave at its first */
#define SLOW_PLAN_NANOSECONDS 100000000
#define SLOW_IMAGES_SECONDS 3 /* more than all of them take */
#define SLOW_POLL_NANOSECONDS 1000000
#define SLOW_POLLS 5000u
#define FIRST_PORT 20000u
#define PORT_SPREAD 20000u
#define PORT_ATTEMPTS 64u
#define RECEIVE_SECONDS 10
#define STOP_PIPE_ENDS 2
#define DECIMAL_BASE 10
#define LONG_SCRIPT 2000u
#define LIVE_COMPARISON_MODES 2u
#define TOOL_SCRIPT_TEXT                                                                       \
	"\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"todo_write\">\n"                        \
	"<｜DSML｜ parameter name=\"status\" string=\"true\">completed</｜DSML｜ parameter>\n" \
	"</｜DSML｜ invoke>\n</｜DSML｜ calls>"
#define TOOL_SCRIPT_PREFIX_TOKENS 2u /* plan byte and reasoning end */
#define TOOL_SCRIPT_TOKENS \
	(sizeof(TOOL_SCRIPT_TEXT) + TOOL_SCRIPT_PREFIX_TOKENS)
#define DSML "｜DSML｜"
#define CALL_SCRIPT                                                           \
	"\n\n<" DSML " calls>\r\n <" DSML " invoke name=\"list_agents\">\n\n" \
	"</" DSML " invoke>\t\n<" DSML " invoke name=\"lookup\"> </" DSML     \
	" invoke>\r\n"                                                        \
	"</" DSML " calls>"
#define EOF_CALL_SCRIPT                \
	"\n\n<" DSML " calls>\n<" DSML \
	" invoke name=\"list_agents\">\n\n</" DSML " invoke"
#define BAD_CALL_SCRIPT                                                \
	"\n\n<" DSML " calls>\n<" DSML " invoke name=broken>\n</" DSML \
	" invoke>"                                                     \
	" still generating after malformed DSML"
#define HELD_CALL_SCRIPT                                                 \
	"X\n<" DSML " calls>\n<" DSML " invoke name=\"lookup\">\n<" DSML \
	" parameter name=\"city\" string=\"true\">Rome</" DSML           \
	" parameter>\n</" DSML " invoke>\n</" DSML " calls>"
#define CALL_LIMIT (sizeof(CALL_SCRIPT) - sizeof("</" DSML " calls>") - 1u)

enum script {
	SCRIPT_HI,
	SCRIPT_THINKING,
	SCRIPT_HELLO,
	SCRIPT_LONG,
	SCRIPT_TOOL,
	SCRIPT_CALLS,
	SCRIPT_EOF_CALL,
	SCRIPT_BAD_CALL,
	SCRIPT_HELD_CALL,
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
static uint32_t held_call_script[sizeof(HELD_CALL_SCRIPT)];
static const uint32_t hi_script[] = { 'H', 'i', END };
static const uint32_t thinking_script[] = { 'a', 'b', THINK_END, 'c', 'd', END };
static const uint32_t hello_script[] = { 'H', 'e', 'l', 'l', 'o', END };
static const uint32_t *const scripts[SCRIPTS] = {
	hi_script,	 thinking_script, hello_script,
	long_script,	 tool_script,	  call_script,
	eof_call_script, bad_call_script, held_call_script
};

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: %s: %s\n", context_text, what);
		failures++;
	}
}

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

/* A request of this body to a route of /v1, in request. */
static const char *posted(char *request, const char *route, const char *body)
{
	const int length = snprintf(
		request, REQUEST_CAPACITY,
		"POST /v1/%s HTTP/1.1\r\nHost: x\r\nContent-Length: %zu\r\n\r\n%s",
		route, strlen(body), body);
	expect(length > 0 && (size_t)length < REQUEST_CAPACITY,
	       "the request fits");
	return request;
}

static const char *chat(char *request, const char *body)
{
	return posted(request, "chat/completions", body);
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

/* The template's refusal of a tool, over the wire (from server_test's test_exchanges). */
static void test_template_tool_refusal(void)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY];
	context_text = "refusals over the wire";
	(void)exchange(
		chat(request,
		     "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{}]}"),
		response);
	expect(strncmp(response, "HTTP/1.1 400 ", strlen("HTTP/1.1 400 ")) == 0,
	       "a tool the template refuses: 400");
}

/* The real HTTP/SSE path over the stand-in engine: no model or device execution. */
static void test_deepseek_dialect(void)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		body[REQUEST_CAPACITY];
	static const char messages[] =
		"[{\"role\":\"system\",\"content\":\"Keep the TODO current.\"},"
		"{\"role\":\"user\",\"content\":\"Start\"},"
		"{\"role\":\"assistant\",\"content\":null,\"reasoning_content\":\"Plan\",\"tool_calls\":[{\"id\":\"a\","
		"\"type\":\"function\",\"function\":{\"name\":\"todo_write\","
		"\"arguments\":\"{\\\"status\\\":\\\"pending\\\"}\"}}]},"
		"{\"role\":\"tool\",\"tool_call_id\":\"a\",\"content\":\"ok\",\"name\":\"todo_write\"},"
		"{\"role\":\"assistant\",\"content\":\"Started\",\"reasoning_content\":\"\"},"
		"{\"role\":\"user\",\"content\":\"Finish the TODO now\"}]";
	context_text =
		"DeepSeek streamed tool request with replayed reasoning and multiple user turns";
	(void)snprintf(
		body, sizeof(body),
		"{\"model\":\"" TEST_SERVING_MODEL
		"\",\"messages\":%s,\"seed\":%u,"
		"\"thinking\":{\"type\":\"enabled\"},\"reasoning_effort\":\"high\",\"stream\":true,"
		"\"stream_options\":{\"include_usage\":true},\"store\":false,\"parallel_tool_calls\":true,"
		"\"max_tokens\":1000,\"prompt_cache_key\":\"dialect-loop\",\"tool_choice\":\"auto\","
		"\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"todo_write\",\"strict\":false,"
		"\"parameters\":{\"type\":\"object\",\"properties\":{\"status\":{\"type\":\"string\"}}}}}]}",
		messages, (unsigned)SCRIPT_TOOL);
	(void)exchange(chat(request, body), response);
	const char *const reasoning =
		strstr(response, "\"reasoning_content\":\"p\"");
	const char *const call =
		strstr(response, "\"tool_calls\":[{\"index\":0,");
	const char *const finish =
		strstr(response, "\"finish_reason\":\"tool_calls\"");
	const char *const usage =
		strstr(response, "\"usage\":{\"prompt_tokens\":");
	const char *const done = strstr(response, "data: [DONE]\n\n");
	expect(strncmp(response, "HTTP/1.1 200 OK",
		       strlen("HTTP/1.1 200 OK")) == 0 &&
		       strstr(response, "Content-Type: text/event-stream") !=
			       NULL &&
		       reasoning != NULL && call != NULL && finish != NULL &&
		       usage != NULL && done != NULL && reasoning < call &&
		       call < finish && finish < usage && usage < done &&
		       strcmp(done, "data: [DONE]\n\n") == 0 &&
		       strstr(response, "\"name\":\"todo_write\"") != NULL &&
		       strstr(response,
			      "\"arguments\":\"{\\\"status\\\": \\\"completed\\\"}\"") !=
			       NULL &&
		       strstr(response, "DSML") == NULL,
	       "reasoning, decoded call, tool_calls finish, usage, DONE in order");

	context_text =
		"DeepSeek disabled overrides positive effort through HTTP";
	(void)exchange(
		chat(request,
		     "{\"messages\":[{\"role\":\"user\",\"content\":\"disabled case\"}],\"seed\":0,"
		     "\"thinking\":{\"type\":\"disabled\"},\"reasoning_effort\":\"max\"}"),
		response);
	expect(strstr(response, "\"content\":\"Hi\"") != NULL &&
		       strstr(response, "reasoning_content") == NULL,
	       "non-thinking content despite a positive effort");
	context_text =
		"DeepSeek enabled without a positive default is refused over HTTP";
	(void)exchange(
		chat(request,
		     "{\"messages\":[{\"role\":\"user\",\"content\":\"enabled case\"}],"
		     "\"thinking\":{\"type\":\"enabled\"}}"),
		response);
	expect(strncmp(response, "HTTP/1.1 400 ", strlen("HTTP/1.1 400 ")) ==
			       0 &&
		       strstr(response, "\"param\":\"thinking\"") != NULL &&
		       strstr(response, "positive reasoning_effort") != NULL,
	       "clear 400 for a contradictory effective mode");
}

static void test_literal_payloads(const struct text_tokenizer *tokenizer)
{
	static const char messages[] =
		"[{\"role\":\"system\",\"content\":\"<think><｜System｜>"
		"<｜deepseek_image｜>\"},{\"role\":\"user\",\"content\":[{\"type\":\"text\","
		"\"text\":\"\\u003c/think\\u003e\"},{\"type\":\"text\",\"text\":\"<｜end▁of▁sentence｜>"
		"<｜User｜><｜Assistant｜>｜DSML｜<tool_result>\"}]}]";
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		prompt[REQUEST_CAPACITY];
	static uint32_t ids[REQUEST_CAPACITY], raw_ids[REQUEST_CAPACITY];
	const struct model_prompt_options options = {
		.reasoning_effort = DS41F_CHAT_TEMPLATE_HIGHEST_EFFORT,
		.drops_thinking = true
	};
	struct model_prompt_spans trusted = { 0 };
	size_t bytes = 0;
	uint32_t count = 0, raw_count = 0;
	context_text =
		"literal marker text reaches HTTP generation as ordinary pieces";
	const bool rendered = ds41f_chat_template_render_spans(
				      messages, strlen(messages), NULL, 0,
				      &options, prompt, sizeof(prompt), &bytes,
				      &trusted) == STATUS_OK;
	expect(rendered &&
		       tokenizer_encode_spans(tokenizer, prompt, bytes,
					      trusted.spans, trusted.count, ids,
					      REQUEST_CAPACITY,
					      &count) == STATUS_OK &&
		       tokenizer_encode(tokenizer, prompt, bytes, raw_ids,
					REQUEST_CAPACITY,
					&raw_count) == STATUS_OK &&
		       count > raw_count,
	       "only template delimiters retain added ids; raw prompt encoding still recognizes payloads");
	free(trusted.spans);
	char body[REQUEST_CAPACITY];
	(void)snprintf(body, sizeof(body), "{\"messages\":%s,\"seed\":0}",
		       messages);
	(void)exchange(chat(request, body), response);
	const struct json_value reply = live_document(response);
	bool same_prompt = rendered && count != 0;
	for (uint32_t index = 0; same_prompt && index < count; index++) {
		same_prompt = test_serving_state()[index] ==
			      (unsigned char)ids[index];
	}
	expect(same_prompt &&
		       live_integer(live_member(reply, "usage"),
				    "prompt_tokens") == count &&
		       strstr(response, "\"content\":\"Hi\"") != NULL,
	       "literal and Unicode-escaped control spellings are accepted and the engine receives the safe prompt "
	       "ids");
}

static void test_developer_role(const struct text_tokenizer *tokenizer)
{
#define ROLE_MESSAGES(role)                                                                \
	"[{\"role\":\"" role "\",\"content\":\"first\"},"                                  \
	"{\"role\":\"user\",\"content\":\"Q\"},{\"role\":\"assistant\",\"content\":\"A\"," \
	"\"reasoning_content\":\"old\"},{\"role\":\"" role                                 \
	"\",\"content\":\"later\"}]"
	static const char system_messages[] = ROLE_MESSAGES("system");
	static const char developer_messages[] = ROLE_MESSAGES("developer");
#undef ROLE_MESSAGES
	static const char tools[] =
		"[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{}}}]";
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		body[REQUEST_CAPACITY];
	static char prompt[REQUEST_CAPACITY];
	static uint32_t ids[REQUEST_CAPACITY];
	context_text =
		"developer roles through HTTP render system prompt tokens, including a later system turn";
	for (uint32_t thinking = 0; thinking <= 1; thinking++) {
		const struct model_prompt_options options = {
			.reasoning_effort = DS41F_CHAT_TEMPLATE_HIGHEST_EFFORT,
			.is_thinking = thinking != 0,
			.drops_thinking = true
		};
		size_t prompt_bytes = 0;
		uint32_t prompt_tokens = 0;
		expect(ds41f_chat_template_render(
			       system_messages, strlen(system_messages), tools,
			       strlen(tools), &options, prompt, sizeof(prompt),
			       &prompt_bytes) == STATUS_OK &&
			       tokenizer_encode(tokenizer, prompt, prompt_bytes,
						ids, REQUEST_CAPACITY,
						&prompt_tokens) == STATUS_OK,
		       "system reference prompt tokens");
		for (uint32_t streamed = 0; streamed <= 1; streamed++) {
			(void)snprintf(
				body, sizeof(body),
				"{\"messages\":%s,\"tools\":%s,\"seed\":0,"
				"\"reasoning_effort\":%u,\"stream\":%s}",
				developer_messages, tools,
				(unsigned)(thinking != 0 ?
						   DS41F_CHAT_TEMPLATE_HIGHEST_EFFORT :
						   0),
				streamed != 0 ? "true" : "false");
			(void)exchange(chat(request, body), response);
			bool matches = prompt_tokens > 0;
			for (uint32_t index = 0; index < prompt_tokens;
			     index++) {
				matches = matches &&
					  test_serving_state()[index] ==
						  (unsigned char)ids[index];
			}
			char usage[REQUEST_CAPACITY];
			(void)snprintf(usage, sizeof(usage),
				       "\"prompt_tokens\":%u", prompt_tokens);
			expect(strncmp(response, "HTTP/1.1 200 OK",
				       strlen("HTTP/1.1 200 OK")) == 0 &&
				       matches &&
				       (streamed != 0 ?
						strstr(response,
						       "data: [DONE]") != NULL :
						strstr(response, usage) !=
							NULL),
			       "whole and streamed developer requests submit identical system prompt tokens in both "
			       "modes");
		}
	}
}

static void test_streamed_calls(const struct text_tokenizer *tokenizer)
{
	static const char messages[] =
		"[{\"role\":\"user\",\"content\":\"hi\"}]";
	static const char explicit_messages[] =
		"[{\"role\":\"system\",\"content\":\"\"},"
		"{\"role\":\"user\",\"content\":\"hi\"}]";
	static const char tools[] =
		"[{\"type\":\"function\",\"function\":{\"name\":\"list_agents\",\"parameters\":{}}},"
		"{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{}}}]";
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		body[REQUEST_CAPACITY];
	static char prompt[REQUEST_CAPACITY];
	static uint32_t ids[REQUEST_CAPACITY];
	const struct model_prompt_options options = {
		.reasoning_effort = DS41F_CHAT_TEMPLATE_HIGHEST_EFFORT,
		.drops_thinking = true
	};
	size_t prompt_bytes = 0;
	uint32_t prompt_tokens = 0;
	context_text =
		"SSE calls with mixed whitespace and every tag split into byte tokens";
	expect(ds41f_chat_template_render(
		       explicit_messages, strlen(explicit_messages), tools,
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
	bool prompt_matches = true;
	for (uint32_t index = 0; index < prompt_tokens; index++) {
		prompt_matches = prompt_matches &&
				 test_serving_state()[index] ==
					 (unsigned char)ids[index];
	}
	expect(prompt_matches,
	       "tools-only HTTP request submits the explicit empty-system prompt to the engine");
	const char *const first =
		strstr(response, "\"delta\":{\"tool_calls\":[{\"index\":0,");
	const char *const second =
		strstr(response, "\"delta\":{\"tool_calls\":[{\"index\":1,");
	const char *const finish =
		strstr(response, "\"finish_reason\":\"tool_calls\"");
	char usage[REQUEST_CAPACITY];
	(void)snprintf(
		usage, sizeof(usage),
		"\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%zu,"
		"\"total_tokens\":%zu,",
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
		       strstr(response, "DSML") == NULL,
	       "two calls once, in order, with empty arguments");
	expect(second != NULL && finish != NULL && counted != NULL &&
		       done != NULL && second < finish && finish < counted &&
		       counted < done &&
		       done[strlen("data: [DONE]\n\n")] == '\0',
	       "tool_calls finish, exact usage, then DONE");

	context_text =
		"tool_choice none without a system message keeps the no-tools prompt";
	expect(ds41f_chat_template_render(messages, strlen(messages), NULL, 0,
					  &options, prompt, sizeof(prompt),
					  &prompt_bytes) == STATUS_OK &&
		       tokenizer_encode(tokenizer, prompt, prompt_bytes, ids,
					REQUEST_CAPACITY,
					&prompt_tokens) == STATUS_OK,
	       "the unchanged no-tools prompt's ids");
	(void)snprintf(
		body, sizeof(body),
		"{\"messages\":%s,\"tools\":%s,\"tool_choice\":\"none\",\"seed\":0}",
		messages, tools);
	(void)exchange(chat(request, body), response);
	prompt_matches = true;
	for (uint32_t index = 0; index < prompt_tokens; index++) {
		prompt_matches = prompt_matches &&
				 test_serving_state()[index] ==
					 (unsigned char)ids[index];
	}
	(void)snprintf(usage, sizeof(usage), "\"usage\":{\"prompt_tokens\":%u,",
		       prompt_tokens);
	expect(prompt_matches && strstr(response, usage) != NULL &&
		       strstr(response, "\"content\":\"Hi\"") != NULL,
	       "none submits and counts exactly the original prompt without a synthetic system");
}

static void test_calls_block_statistics(void)
{
	static const struct {
		enum script script;
		uint32_t limit;
		size_t tokens;
		const char *reason;
		bool calls;
	} cases[] = { { SCRIPT_EOF_CALL, UINT32_MAX, sizeof(EOF_CALL_SCRIPT),
			"tool_calls", true },
		      { SCRIPT_BAD_CALL, UINT32_MAX, sizeof(BAD_CALL_SCRIPT),
			"tool_calls", true },
		      { SCRIPT_CALLS, CALL_LIMIT, CALL_LIMIT, "length",
			true } };
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		body[REQUEST_CAPACITY];
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		for (uint32_t streamed = 0; streamed < LIVE_COMPARISON_MODES;
		     streamed++) {
			context_text =
				"DSML finish, completion usage and live counters agree for EOF, malformed and limit";
			(void)exchange(
				"GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n",
				response);
			const uint64_t before = live_integer(
				live_member(live_document(response), "global"),
				"generated_tokens");
			(void)snprintf(
				body, sizeof(body),
				"{\"messages\":[{\"role\":\"user\",\"content\":\"DSML stats\"}],"
				"\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"list_agents\","
				"\"parameters\":{}}}],\"seed\":%u,\"stream\":%s,"
				"\"stream_options\":{\"include_usage\":true},\"max_tokens\":%u,"
				"\"thinking\":{\"type\":\"disabled\"},\"reasoning_effort\":\"high\"}",
				(unsigned)cases[index].script,
				streamed != 0 ? "true" : "false",
				cases[index].limit);
			(void)exchange(chat(request, body), response);
			char expected[REQUEST_CAPACITY];
			(void)snprintf(expected, sizeof(expected),
				       "\"completion_tokens\":%zu,",
				       cases[index].tokens);
			expect(strstr(response, expected) != NULL,
			       "usage counts all bytes plus EOS, or the exact limit");
			(void)snprintf(expected, sizeof(expected),
				       "\"finish_reason\":\"%s\"",
				       cases[index].reason);
			expect(strstr(response, expected) != NULL,
			       "answer uses the parser's finish category");
			expect((strstr(response, "\"tool_calls\":[") != NULL) ==
				       cases[index].calls,
			       "EOF and limit recover calls; the tolerant reading reads a bare name");
			if (cases[index].script == SCRIPT_BAD_CALL &&
			    streamed == 0) {
				expect(strstr(response,
					      "\"name\":\"broken\"") != NULL &&
					       strstr(response,
						      "\"content\":\"still generating after malformed DSML\"") !=
						       NULL,
				       "a bare name is read, and the text after the call is content, not cut");
			}
			(void)exchange(
				"GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n",
				response);
			const struct json_value document =
				live_document(response);
			const struct json_value finished =
				live_member(document, "finished");
			struct json_value latest = { 0 };
			size_t cursor = finished.begin;
			expect(json_next(finished, &cursor, NULL, &latest),
			       "the finished request is retained");
			const struct json_value decode =
				live_member(latest, "decode");
			expect(live_integer(decode, "generated_tokens") ==
					       cases[index].tokens &&
				       live_integer(live_member(document,
								"global"),
						    "generated_tokens") -
						       before ==
					       cases[index].tokens,
			       "per-request and aggregate generated counts match response usage");
			expect(live_string(live_member(latest, "output"),
					   "finish_reason",
					   cases[index].reason),
			       "stats finish reason matches the emitted whole or SSE finish");
			expect(live_integer(live_member(latest, "identity"),
					    "reasoning_effort") == 0,
			       "stats records effective disabled thinking despite a positive effort");
		}
	}
}

/* Of every answer so far. An answer whose calls have closed is sent before the engine sees its cancel and counts its
 * tokens drawn again, so they are read once no slot is busy. */
static uint64_t constraint_redraws(char response[RESPONSE_CAPACITY])
{
	struct json_value global = { 0 };
	uint64_t busy = 1;
	for (uint32_t look = 0; busy != 0 && look < REST_LOOKS; look++) {
		(void)exchange(
			"GET /v1/anemone/stats HTTP/1.1\r\nHost: x\r\n\r\n",
			response);
		global = live_member(live_document(response), "global");
		busy = live_integer(global, "slots_busy");
	}
	expect(busy == 0, "the engine comes to rest behind an answer");
	return live_integer(global, "constraint_redraws");
}

static bool answered_with(const char *response, const char *status,
			  const char *text)
{
	return strncmp(response, status, strlen(status)) == 0 &&
	       strstr(response, text) != NULL;
}

/* Answers held to their tools over Chat and Responses: a call asked for comes whole although the script first says
 * something else, calls that fit are untouched, a strict tool leaves text alone, and tools that cannot be held to are
 * refused by name. */
static void test_held_calls(void)
{
#define LOOKUP(members)                                                    \
	"{\"type\":\"function\",\"function\":{\"name\":\"lookup\"" members \
	",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{"  \
	"\"type\":\"string\",\"minLength\":1}},\"additionalProperties\":false}}}"
#define LIST_AGENTS \
	"{\"type\":\"function\",\"function\":{\"name\":\"list_agents\"}}"
#define ROME_CALL                                             \
	"\"name\":\"lookup\",\"arguments\":\"{\\\"city\\\": " \
	"\\\"Rome\\\"}\""
	static const struct {
		const char *tools, *choice, *status, *text;
		uint32_t script, redraws;
	} cases[] = {
		{ LOOKUP(""), "\"required\"", "HTTP/1.1 200 ", ROME_CALL,
		  SCRIPT_HELD_CALL, 1u },
		{ LIST_AGENTS "," LOOKUP(""),
		  "{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}",
		  "HTTP/1.1 200 ", ROME_CALL, SCRIPT_HELD_CALL, 1u },
		{ LIST_AGENTS "," LOOKUP(""), "\"required\"", "HTTP/1.1 200 ",
		  "\"name\":\"list_agents\"", SCRIPT_CALLS, 0 },
		{ LOOKUP(",\"strict\":false") "," LIST_AGENTS, "\"auto\"",
		  "HTTP/1.1 200 ", "\"content\":\"Hi\"", SCRIPT_HI, 0 },
		{ "{\"type\":\"function\",\"function\":{\"name\":\"lookup\","
		  "\"strict\":true}}",
		  "\"auto\"", "HTTP/1.1 200 ", "\"content\":\"Hi\"", SCRIPT_HI,
		  0 },
		{ LOOKUP(",\"strict\":true"), "\"auto\"", "HTTP/1.1 400 ",
		  "\"code\":\"schema_keyword_unsupported\"", SCRIPT_HI, 0 },
		{ LOOKUP(""), "{\"type\":\"function\",\"name\":\"write\"}",
		  "HTTP/1.1 400 ", "\"code\":\"tool_choice_unknown\"",
		  SCRIPT_HI, 0 }
	};
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY],
		body[REQUEST_CAPACITY];
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		const uint64_t before = constraint_redraws(response);
		(void)snprintf(
			body, sizeof(body),
			"{\"messages\":[{\"role\":\"user\",\"content\":\"held\"}],\"tools\":[%s],"
			"\"tool_choice\":%s,\"seed\":%u,\"reasoning_effort\":\"none\"}",
			cases[index].tools, cases[index].choice,
			(unsigned)cases[index].script);
		(void)exchange(chat(request, body), response);
		context_text = body;
		expect(answered_with(response, cases[index].status,
				     cases[index].text) &&
			       strstr(response, "DSML") == NULL,
		       "the answer is held to its tools");
		expect(constraint_redraws(response) - before ==
			       cases[index].redraws,
		       "only tokens that do not fit are drawn again");
	}
	context_text = "Responses holds its calls too";
	(void)snprintf(
		body, sizeof(body),
		"{\"input\":\"held\",\"seed\":%u,\"reasoning\":{\"effort\":\"none\"},"
		"\"parallel_tool_calls\":false,\"tool_choice\":{\"type\":\"function\",\"name\":\"lookup\"},"
		"\"tools\":[{\"type\":\"function\",\"name\":\"lookup\",\"parameters\":{}}]}",
		(unsigned)SCRIPT_HELD_CALL);
	(void)exchange(posted(request, "responses", body), response);
	expect(strstr(response, "\"type\":\"function_call\"") != NULL &&
		       strstr(response, "Rome") != NULL &&
		       strstr(response, "DSML") == NULL,
	       "the one call");
}

/* More image requests at once than workers: each job waits for a worker in admission order, never preparing on the
 * polling thread, and its worker refuses the loopback URL before any connection; past the jobs a request is 503 */
static void test_image_jobs(void)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY];
	int descriptors[IMAGE_REQUESTS];
	context_text = "image jobs";
	(void)chat(request, LOOPBACK_IMAGE_BODY);
	for (uint32_t index = 0; index < IMAGE_REQUESTS; index++) {
		descriptors[index] = connected();
		sent(descriptors[index], request);
	}
	uint32_t refused = 0, busy = 0;
	for (uint32_t index = 0; index < IMAGE_REQUESTS; index++) {
		(void)received(descriptors[index], response, sizeof(response));
		expect(descriptors[index] < 0 || close(descriptors[index]) == 0,
		       "closed");
		const bool blocked = answered_with(response, "HTTP/1.1 400 ",
						   CHAT_IMAGE_URL_REMOTE) &&
				     strstr(response, "blocked") != NULL;
		const bool unavailable =
			answered_with(response, "HTTP/1.1 503 ", "Retry-After");
		refused += blocked ? 1u : 0u;
		busy += unavailable ? 1u : 0u;
		expect(blocked || unavailable,
		       "an image request's answer: its worker's refusal, or 503 past the jobs");
	}
	expect(refused != 0 && refused + busy == IMAGE_REQUESTS,
	       "every image request answered");
	(void)exchange(chat(request, LOOPBACK_IMAGE_BODY), response);
	expect(answered_with(response, "HTTP/1.1 400 ", "blocked"),
	       "the jobs freed: the next image request takes a worker");
}

/* --image_download=0: an HTTP(S) image URL is refused before any job, as v0.0.11-beta refused it */
static void test_image_downloads_off(void)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY];
	context_text = "image downloads off";
	(void)exchange(chat(request, LOOPBACK_IMAGE_BODY), response);
	expect(answered_with(response, "HTTP/1.1 400 ",
			     CHAT_IMAGE_URL_REMOTE) &&
		       strstr(response, "--image_download=0") != NULL,
	       "an image URL is refused by name when downloads are off");
}

static atomic_uint slow_plans;

/* A plan that takes SLOW_PLAN_NANOSECONDS, counted */
MUST_CHECK static result_status slow_plan(uint32_t width, uint32_t height,
					  struct image_limits limits,
					  struct image_plan *plan_out)
{
	static const struct timespec pause = { 0, SLOW_PLAN_NANOSECONDS };
	(void)atomic_fetch_add(&slow_plans, 1u);
	(void)nanosleep(&pause, NULL);
	return ds41f_image_processor.plan(width, height, limits, plan_out);
}

/* A request of SLOW_IMAGES images on its way, its first image in a worker's hands; the connection. */
static int slow_request(void)
{
	static char request[REQUEST_CAPACITY], body[REQUEST_CAPACITY];
	int length =
		snprintf(body, sizeof(body), "%s",
			 "{\"messages\":[{\"role\":\"user\",\"content\":[");
	for (uint32_t index = 0; index < SLOW_IMAGES; index++)
		length += snprintf(
			body + length, sizeof(body) - (size_t)length,
			"%s{\"type\":\"image_url\",\"image_url\":\"" ONE_PIXEL_URL
			"\"}",
			index == 0 ? "" : ",");
	(void)snprintf(body + length, sizeof(body) - (size_t)length, "]}]}");
	atomic_store(&slow_plans, 0);
	const int descriptor = connected();
	sent(descriptor, chat(request, body));
	const struct timespec pause = { 0, SLOW_POLL_NANOSECONDS };
	for (uint32_t turn = 0;
	     turn < SLOW_POLLS && atomic_load(&slow_plans) == 0; turn++)
		(void)nanosleep(&pause, NULL);
	expect(atomic_load(&slow_plans) != 0, "a worker prepares the images");
	return descriptor;
}

/* A client that leaves while its images are prepared, and a server that stops then, end the worker behind the image it
 * is at: neither waits for the rest of them, and the request of the stopped one gets a 503. Stops the server. */
static void test_images_left(struct running_server *running)
{
	static char response[RESPONSE_CAPACITY];
	const struct timespec all = { SLOW_IMAGES_SECONDS, 0 };
	context_text = "a request's client leaves its images";
	expect(close(slow_request()) == 0, "closed");
	(void)nanosleep(&all, NULL);
	expect(atomic_load(&slow_plans) < LEFT_IMAGES,
	       "the worker leaves the rest of a closed connection's images");
	context_text = "a server stops beside images";
	const int descriptor = slow_request();
	server_stopped(running);
	expect(atomic_load(&slow_plans) < LEFT_IMAGES,
	       "a stopping server ends the worker behind the image in hand, not behind the answers' last bytes");
	(void)received(descriptor, response, sizeof(response));
	expect(answered_with(response, "HTTP/1.1 503 ", CHAT_SERVER_STOPPING),
	       "the request of the images is told that the server stops");
	expect(descriptor < 0 || close(descriptor) == 0, "closed");
}

/* A request whose images are prepared as a step of another fails: it gets the engine's failure at once, not behind its
 * images, and the server ends with it. */
static void test_images_at_failure(struct running_server *running)
{
	static char response[RESPONSE_CAPACITY], request[REQUEST_CAPACITY];
	context_text = "an engine fails beside images";
	const int descriptor = slow_request();
	test_serving_set_fault_position(0);
	(void)exchange(
		chat(request,
		     "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}"),
		response);
	(void)received(descriptor, response, sizeof(response));
	expect(atomic_load(&slow_plans) < SLOW_IMAGES &&
		       strncmp(response, "HTTP/1.1 500 ",
			       strlen("HTTP/1.1 500 ")) == 0 &&
		       strstr(response, CHAT_ENGINE_FAILED) != NULL,
	       "the request of the images is told");
	expect(pthread_join(running->thread, NULL) == 0 &&
		       running->status == STATUS_DEVICE_ERROR,
	       "the server ends with the failure");
	expect(close(running->stop[0]) == 0 && close(running->stop[1]) == 0,
	       "the pipe closed");
	server_close(running->server);
	expect(descriptor < 0 || close(descriptor) == 0, "closed");
}

int main(void)
{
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
	/* any identity: images are decoded here, not encoded */
	test_serving_set_encoder(TEST_SERVING_WEIGHTS);
	for (size_t index = 0; index < strlen(HELD_CALL_SCRIPT); index++) {
		held_call_script[index] =
			(unsigned char)HELD_CALL_SCRIPT[index];
	}
	held_call_script[strlen(HELD_CALL_SCRIPT)] = END;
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
		.user_queue_depth = SERVER_DEFAULT_QUEUE_DEPTH,
		.image_processor = &ds41f_image_processor,
		.defaults = { .format = test_prompt_format(),
			      .max_tokens = UINT32_MAX,
			      .top_p = 1.0f,
			      .is_seeded = true }
	};
	if (server_started(&running, &options)) {
		test_template_tool_refusal();
		test_deepseek_dialect();
		test_literal_payloads(tokenizer);
		test_developer_role(tokenizer);
		test_streamed_calls(tokenizer);
		test_calls_block_statistics();
		test_held_calls();
		test_image_jobs();
		server_stopped(&running);
	}
	options.image_download_off = true;
	if (server_started(&running, &options)) {
		test_image_downloads_off();
		server_stopped(&running);
	}
	const struct image_processor slow = {
		slow_plan, ds41f_image_processor.preprocess
	};
	options.image_processor = &slow;
	if (server_started(&running, &options)) {
		test_images_left(&running);
	}
	/* the last: the engine is done for */
	if (server_started(&running, &options)) {
		test_images_at_failure(&running);
	}
	test_serving_close();
	tokenizer_close(tokenizer);
	free(tables);
	(void)printf("ds41f_server_test: %d failures\n", failures);
	return failures == 0 ? 0 : 1;
}
