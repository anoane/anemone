/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* CPU-only protocol conversion checks and a real native HTTP/engine fixture for clients, on the tests' synthetic
 * format (a model's template and calls are its own tests'). */
#include "engine/server/server.h"
#include "engine/library/sampling/sampler_shard_records.h"
#include "common/hooks.h"
#include "support/serving_fixture.h"
#include "support/test_pretokenizer.h"
#include "support/test_prompt_format.h"
#include "engine/server/api/model_names.h"
#include "engine/server/api/server_messages.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define SERVED_MODEL "served-model"
#define NAME_BODY_BYTES 256u
#define LONG_NAME_BYTES 2048u
#define CONTEXT 16384u
#define OUTPUT_LIMIT 4096u
#define DEFAULT_EFFORT 75u
#define QUEUE_DEPTH 4u
#define USER_QUEUE_DEPTH 2u
#define TOP_TWO 2u
#define LONG_TOKENS 2048u
#define SLOW_STEP_NS 1000000ull
#define PORT_ARGUMENT 2
#define MODE_ARGUMENT 3
#define FIXTURE_ARGUMENTS 4
#define KEY_ARGUMENTS 5
#define DECIMAL_BASE 10
#define RENDER_BYTES 32768u
#define COMPACT_PHASES 2u
#define EMOJI_THIRD_INDEX 2u
#define EMOJI_FOURTH_INDEX 3u
#define UTF8_TEST_EXTRA 2u
#define COMPACT_SESSION_BYTES 20u
#define COMPACT_EXCHANGE_BYTES 2560u
#define REGRESSION_BUDGET 1024u
#define UTF8_TAIL 1022u
#define EMOJI_BYTES 4u
#define EMOJI_LEAD 0xF0u
#define EMOJI_SECOND 0x9Fu
#define EMOJI_THIRD 0x98u
#define EMOJI_LAST 0x80u
#define RESPONSE_PREFIX_BYTES 128u
/* the fixture's tool answer, one call in the synthetic format's block */
#define SYNTHETIC_TOOL                                        \
	TEST_SYNTHETIC_CALLS_BEGIN TEST_SYNTHETIC_CALL_BEGIN  \
		"lookup" TEST_SYNTHETIC_CALL_ARGUMENTS        \
		"{\"city\":\"Rome\"}" TEST_SYNTHETIC_CALL_END \
			TEST_SYNTHETIC_CALLS_END
#define SYNTHETIC_PROMPT "<|user|>hi<|assistant|></think>"
_Alignas(struct json_bytes) static char reader_bytes[RENDER_BYTES];
static struct json_scratch reader_workspace = { .bytes = reader_bytes,
						.capacity =
							sizeof(reader_bytes) };
static int failures;
static struct chat_request defaults = { .max_tokens = OUTPUT_LIMIT,
					.top_p = 1.0f,
					.is_seeded = true,
					.reasoning_effort = DEFAULT_EFFORT };
static void expect(bool condition, const char *label)
{
	if (!condition) {
		(void)printf("FAILED: %s\n", label);
		failures++;
	}
}
/* The names a message may give the model, and the one its answer gives back. */
static void model_name_tests(void)
{
	static const struct {
		const char *asked, *answered; /* NULL: refused */
	} cases[] = { { "anemone", "anemone" },
		      { "served-model", "served-model" },
		      { "first", "first" },
		      { "second", "second" },
		      { "\\u0073econd", "second" },
		      { "third", NULL },
		      { "first,second", NULL },
		      { "", NULL } };
	static const char aliases[] = "first,second";
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		char body[NAME_BODY_BYTES], expected[NAME_BODY_BYTES],
			name[MODEL_NAME_CAPACITY];
		const int length = snprintf(
			body, sizeof(body),
			"{\"model\":\"%s\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
			cases[index].asked);
		struct byte_buffer converted = { 0 };
		struct chat_request request = { 0 };
		struct chat_refusal refusal = { 0 };
		const uint32_t status = server_messages_read(
			body, (size_t)length, SERVED_MODEL, aliases, true,
			&defaults, &request, &converted, &reader_workspace,
			&refusal);
		byte_buffer_free(&converted);
		expect(status == (cases[index].answered != NULL ?
					  0 :
					  HTTP_NOT_FOUND),
		       "a message names the model by any of its names, and by no other");
		if (status != 0)
			continue;
		model_name_write(name, SERVED_MODEL, aliases,
				 request.model_name_number);
		(void)snprintf(expected, sizeof(expected), "\"model\":\"%s\",",
			       cases[index].answered);
		for (uint32_t streamed = 0; streamed <= 1; streamed++) {
			struct chat_answer answer = { 0 };
			request.is_streamed = streamed != 0;
			chat_answer_begin(&answer, &request, name, "identifier",
					  1, 1);
			chat_answer_finish(&answer, "stop");
			byte_buffer_write(&answer.output, "", 1u);
			expect(!answer.output.is_short &&
				       strstr(answer.output.bytes +
						      answer.output.sent,
					      expected) != NULL,
			       "the answer gives the name it was asked by, whole and streamed");
			chat_answer_free(&answer);
		}
	}
	/* more than the server gives: a message and a chat fail, whole and streamed, their finish hides it not, and
	 * nothing behind the name's room is read */
	static char long_name[LONG_NAME_BYTES + 1u];
	memset(long_name, '"', LONG_NAME_BYTES);
	for (uint32_t messages = 0; messages <= 1; messages++) {
		for (uint32_t streamed = 0; streamed <= 1; streamed++) {
			struct chat_request request = {
				.is_messages = messages != 0,
				.is_streamed = streamed != 0,
				.format = &test_synthetic_prompt_format
			};
			struct chat_answer answer = { 0 };
			chat_answer_begin(&answer, &request, long_name,
					  "identifier", 1, 1);
			expect(answer.output.is_short &&
				       answer.prefix_count == 0,
			       "a name too long to answer with fails");
			chat_answer_finish(&answer, "stop");
			expect(answer.output.is_short,
			       "and stays failed at its end");
			chat_answer_free(&answer);
		}
	}
}
/* server_messages_read's normalization: valid requests read with native thinking off (the first renders on the
 * synthetic format as its contract writes it), malformed ones refused */
static void normalization_tests(void)
{
	static const char *const valid[] = {
		"{\"model\":\"anemone\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
		"{\"model\":\"anemone\",\"max_tokens\":8,\"system\":[{\"type\":\"text\",\"text\":\"s\"}],"
		"\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"a\"},{\"type\":\"text\","
		"\"text\":\"b\"}]}]}",
		"{\"model\":\"anemone\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"q\"},"
		"{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"lookup\","
		"\"input\":{\"city\":\"Rome\"}}]},{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\","
		"\"tool_use_id\":\"toolu_1\",\"content\":\"ok\"}]}],\"tools\":[{\"name\":\"lookup\","
		"\"input_schema\":{\"type\":\"object\"}}]}"
	};
	for (size_t index = 0; index < sizeof(valid) / sizeof(valid[0]);
	     index++) {
		struct byte_buffer body = { 0 };
		struct chat_request request = { 0 };
		struct chat_refusal refusal = { 0 };
		expect(server_messages_read(valid[index], strlen(valid[index]),
					    SERVED_MODEL, NULL, true, &defaults,
					    &request, &body, &reader_workspace,
					    &refusal) == 0 &&
			       request.is_messages &&
			       request.reasoning_effort == 0,
		       "valid normalization disables native thinking");
		static char rendered[RENDER_BYTES];
		size_t count = 0;
		struct model_prompt_spans spans = { 0 };
		const struct model_prompt_options options = {
			.reasoning_effort = TEST_SYNTHETIC_DEFAULT_EFFORT,
			.drops_thinking = true
		};
		expect(index != 0 ||
			       (test_synthetic_prompt_format.render_spans(
					body.bytes + request.messages_begin,
					request.messages_end -
						request.messages_begin,
					NULL, 0, &options, rendered,
					sizeof(rendered), &count,
					&spans) == STATUS_OK &&
				count == strlen(SYNTHETIC_PROMPT) &&
				memcmp(rendered, SYNTHETIC_PROMPT, count) == 0),
		       "the normalized history renders the synthetic format's bytes");
		free(spans.spans);
		byte_buffer_free(&body);
	}
	static const char *const invalid[] = {
		"{}",
		"[]",
		"{",
		"{\"messages\":[],\"messages\":[]}",
		"{\"model\":\"anemone\",\"max_tokens\":0,\"messages\":[]}",
		"{\"model\":\"anemone\",\"max_tokens\":8,\"messages\":[{\"role\":\"assistant\",\"content\":\"x\"}]}"
	};
	for (size_t index = 0; index < sizeof(invalid) / sizeof(invalid[0]);
	     index++) {
		struct byte_buffer body = { 0 };
		struct chat_request request = { 0 };
		struct chat_refusal refusal = { 0 };
		expect(server_messages_read(invalid[index],
					    strlen(invalid[index]),
					    SERVED_MODEL, NULL, true, &defaults,
					    &request, &body, &reader_workspace,
					    &refusal) == HTTP_BAD_REQUEST,
		       "malformed request refused");
		byte_buffer_free(&body);
	}
}
/* tool_choice in Chat's words behind the messages; what it cannot say is refused. The synthetic format has no call
 * markup, so the reader behind refuses a call asked for: the text alone is compared. */
static void tool_choice_tests(void)
{
	static const struct {
		const char *choice, *converted; /* NULL: refused */
	} cases[] = {
		{ "{\"type\":\"auto\"}", ",\"tool_choice\":\"auto\"" },
		{ "{\"type\":\"none\",\"disable_parallel_tool_use\":true}",
		  ",\"tool_choice\":\"none\",\"parallel_tool_calls\":false" },
		{ "{\"type\":\"any\",\"disable_parallel_tool_use\":false}",
		  ",\"tool_choice\":\"required\"" },
		{ "{\"type\":\"tool\",\"name\":\"lookup\",\"disable_parallel_tool_use\":true}",
		  ",\"tool_choice\":{\"type\":\"function\",\"name\":\"lookup\"},"
		  "\"parallel_tool_calls\":false" },
		{ "{\"type\":\"tool\"}", NULL },
		{ "{\"type\":\"any\",\"name\":\"lookup\"}", NULL },
		{ "{\"type\":\"required\"}", NULL },
		{ "{\"type\":\"any\",\"disable_parallel_tool_use\":1}", NULL },
		{ "{\"type\":\"any\",\"tools\":[]}", NULL }
	};
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		char body[RENDER_BYTES];
		struct byte_buffer converted = { 0 };
		struct chat_request request = { 0 };
		struct chat_refusal refusal = { 0 };
		(void)snprintf(
			body, sizeof(body),
			"{\"model\":\"anemone\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\","
			"\"content\":\"q\"}],\"tools\":[{\"name\":\"lookup\",\"input_schema\":"
			"{\"type\":\"object\"}}],\"tool_choice\":%s}",
			cases[index].choice);
		const uint32_t status = server_messages_read(
			body, strlen(body), SERVED_MODEL, NULL, true, &defaults,
			&request, &converted, &reader_workspace, &refusal);
		expect(cases[index].converted != NULL ?
			       converted.bytes != NULL &&
				       memmem(converted.bytes, converted.count,
					      cases[index].converted,
					      strlen(cases[index].converted)) !=
					       NULL :
			       status == HTTP_BAD_REQUEST,
		       cases[index].choice);
		byte_buffer_free(&converted);
	}
}
/* System entries among the messages stand where they came, an effort alone leaves none; a field not taken is refused
 * by its name. */
static void later_system_tests(void)
{
	static const char body[] =
		"{\"model\":\"anemone\",\"max_tokens\":4096,\"system\":\"s\","
		"\"thinking\":{\"type\":\"adaptive\"},\"output_config\":{\"effort\":\"max\"},"
		"\"messages\":[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"assistant\",\"content\":\"b\"},"
		"{\"role\":\"system\",\"content\":[{\"type\":\"text\",\"text\":\"c\","
		"\"cache_control\":{\"type\":\"ephemeral\"}}]},{\"role\":\"user\",\"content\":\"d\"},"
		"{\"role\":\"system\",\"content\":[],\"output_config\":{\"effort\":\"low\"}}]}";
	static const char history[] =
		"[{\"role\":\"system\",\"content\":\"s\"},{\"role\":\"user\",\"content\":\"a\"},"
		"{\"role\":\"assistant\",\"content\":\"b\"},{\"role\":\"system\",\"content\":\"c\"},"
		"{\"role\":\"user\",\"content\":\"d\"}]";
	static const char unknown[] =
		"{\"model\":\"anemone\",\"max_tokens\":8,\"safeguards\":{},"
		"\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
	static const char named[] =
		"\"message\":\"safeguards: Extra inputs are not permitted\"}}";
	struct byte_buffer converted = { 0 }, output = { 0 };
	struct chat_request request = { 0 };
	struct chat_refusal refusal = { 0 };
	expect(server_messages_read(body, sizeof(body) - 1u, SERVED_MODEL, NULL,
				    true, &defaults, &request, &converted,
				    &reader_workspace, &refusal) == 0 &&
		       request.messages_end - request.messages_begin ==
			       sizeof(history) - 1u &&
		       memcmp(converted.bytes + request.messages_begin, history,
			      sizeof(history) - 1u) == 0,
	       "a later system message keeps its place");
	expect(request.reasoning_effort ==
		       test_synthetic_prompt_format
			       .effort_of_level[MODEL_PROMPT_EFFORT_LOW],
	       "the last effort named is the answer's");
	byte_buffer_free(&converted);
	expect(server_messages_read(unknown, sizeof(unknown) - 1u, SERVED_MODEL,
				    NULL, true, &defaults, &request, &converted,
				    &reader_workspace,
				    &refusal) == HTTP_BAD_REQUEST,
	       "an unknown field is refused");
	server_messages_refuse(&output, &refusal, unknown);
	expect(memmem(output.bytes + output.sent, output.count - output.sent,
		      named, sizeof(named) - 1u) != NULL,
	       "by its name");
	byte_buffer_free(&converted);
	byte_buffer_free(&output);
}
static void allocation_refusal(void)
{
#if CHECKING_HOOKS_ENABLED
	static const char body[] =
		"{\"model\":\"anemone\",\"max_tokens\":1,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}";
	struct byte_buffer normalized = { 0 };
	struct chat_request request = { 0 };
	struct chat_refusal refusal = { 0 };
	expect(fault_arm("chat_memory", 1), "allocation failure armed");
	const uint32_t status = server_messages_read(
		body, sizeof(body) - 1u, SERVED_MODEL, NULL, true, &defaults,
		&request, &normalized, &reader_workspace, &refusal);
	const uint64_t reached = fault_disarm();
	expect(status == HTTP_SERVER_ERROR && reached != 0,
	       "actual allocation failure remains a server error");
	byte_buffer_free(&normalized);
#endif
}

static void review_regressions(void)
{
	expect(STEP_SESSION_BYTES == COMPACT_SESSION_BYTES,
	       "session settings carry only the required words");
	expect(SAMPLER_SHARD_PHASES == COMPACT_PHASES &&
		       SAMPLER_SHARD_TOTAL_EXCHANGE_BYTES ==
			       COMPACT_EXCHANGE_BYTES,
	       "sharded exchange uses two phases and one bounded entry barrier");
	static const struct {
		uint32_t status;
		const char *reason;
	} reasons[] = { { HTTP_REQUEST_TIMEOUT, "Request Timeout" },
			{ HTTP_LENGTH_REQUIRED, "Length Required" },
			{ HTTP_CONTENT_TOO_LARGE, "Content Too Large" },
			{ HTTP_EXPECTATION_FAILED, "Expectation Failed" },
			{ HTTP_FIELDS_TOO_LARGE,
			  "Request Header Fields Too Large" },
			{ HTTP_NOT_IMPLEMENTED, "Not Implemented" } };
	for (size_t index = 0; index < sizeof(reasons) / sizeof(reasons[0]);
	     index++) {
		struct byte_buffer output = { 0 };
		const struct chat_refusal refusal = {
			.status = reasons[index].status
		};
		server_messages_refuse(&output, &refusal, NULL);
		char expected[RESPONSE_PREFIX_BYTES];
		const int count = snprintf(expected, sizeof(expected),
					   "HTTP/1.1 %u %s\r\n",
					   reasons[index].status,
					   reasons[index].reason);
		expect(count > 0 && (size_t)count < sizeof(expected) &&
			       output.count >= (size_t)count &&
			       memcmp(output.bytes + output.sent, expected,
				      (size_t)count) == 0,
		       "Messages uses the shared HTTP reason phrase");
		byte_buffer_free(&output);
	}
}

/* The CPU serving fixture for clients, messages_contract_test.py's generic binary: MODE text (Hi), slow, sampling,
 * reasoning and its variants, the metrics modes, disabled, and tool and reasoning_call, which answer SYNTHETIC_TOOL
 * (in the content, or in the reasoning), and thought_tool, which thinks first; a model's own call syntax is its own
 * tests' fixture's */
static int fixture(int argc, char **argv)
{
	char *end = NULL;
	const unsigned long port =
		strtoul(argv[PORT_ARGUMENT], &end, DECIMAL_BASE);
	if (*end != '\0' || port == 0 || port > SERVER_MOST_PORT)
		return EXIT_FAILURE;
	const char *const mode = argv[MODE_ARGUMENT];
	static const uint32_t hello[] = { 'H', 'i', TEST_SERVING_END_TOKEN };
	static const char tool[] = SYNTHETIC_TOOL;
	uint32_t script[OUTPUT_LIMIT];
	uint32_t reasoning_script[OUTPUT_LIMIT];
	uint32_t reasoning_count = 0;
	const bool metrics = strcmp(mode, "both") == 0 ||
			     strcmp(mode, "reasoning_metrics") == 0 ||
			     strcmp(mode, "metrics_error") == 0 ||
			     strcmp(mode, "metrics_only") == 0;
	test_serving_set_metrics(metrics);
	const uint32_t *selected = hello;
	if (strcmp(mode, "tool") == 0 || strcmp(mode, "thought_tool") == 0) {
		uint32_t count = 0;
		if (strcmp(mode, "thought_tool") == 0) {
			script[count++] = 'r';
			script[count++] = TEST_SERVING_REASONING_END_TOKEN;
		}
		for (size_t index = 0; index < strlen(tool); index++)
			script[count++] = (unsigned char)tool[index];
		script[count] = TEST_SERVING_END_TOKEN;
		selected = script;
	} else if (strcmp(mode, "slow") == 0) {
		for (uint32_t index = 0; index < LONG_TOKENS; index++)
			script[index] = 'x';
		script[LONG_TOKENS] = TEST_SERVING_END_TOKEN;
		selected = script;
	}
	if (strcmp(mode, "reasoning_literal") == 0 ||
	    strcmp(mode, "reasoning_call") == 0) {
		const char *const prefix = strcmp(mode, "reasoning_call") == 0 ?
						   tool :
						   "ordinary </think> quote ";
		for (size_t index = 0; index < strlen(prefix); index++)
			reasoning_script[reasoning_count++] =
				(unsigned char)prefix[index];
	} else if (strcmp(mode, "reasoning_invalid") == 0) {
		reasoning_script[0] = EMOJI_LEAD;
		reasoning_script[1] = 'r';
		reasoning_count = UTF8_TEST_EXTRA;
	} else if (strcmp(mode, "reasoning_utf8") == 0) {
		for (uint32_t index = 0; index < UTF8_TAIL; index++)
			reasoning_script[index] = 'r';
		reasoning_script[0] = EMOJI_LEAD;
		reasoning_script[1] = EMOJI_SECOND;
		reasoning_script[EMOJI_THIRD_INDEX] = EMOJI_THIRD;
		reasoning_script[EMOJI_FOURTH_INDEX] = EMOJI_LAST;
		reasoning_script[UTF8_TAIL] = EMOJI_LEAD;
		reasoning_script[UTF8_TAIL + 1u] = EMOJI_SECOND;
		reasoning_script[REGRESSION_BUDGET] = EMOJI_THIRD;
		reasoning_script[REGRESSION_BUDGET + 1u] = EMOJI_LAST;
		reasoning_count = REGRESSION_BUDGET + UTF8_TEST_EXTRA;
	}
	test_serving_set_reasoning_script(reasoning_script, reasoning_count);
	const uint32_t *const scripts[] = { selected };
	test_serving_set_sampling_model(strcmp(mode, "sampling") == 0);
	test_serving_set_reasoning_model(
		strncmp(mode, "reasoning", strlen("reasoning")) == 0);
	test_serving_set_engine(
		strcmp(mode, "reasoning_single") == 0 ? 1u :
							TEST_SERVING_MOST_SLOTS,
		1, TEST_SERVING_ROWS,
		strcmp(mode, "reasoning_speculative") == 0 ? TOP_TWO : 0);
	test_serving_set_step_delay(strcmp(mode, "slow") == 0 ? SLOW_STEP_NS :
								0);
	struct inference_engine *engine = NULL;
	struct http_server *server = NULL;
	struct text_tokenizer *tokenizer = NULL;
	uint64_t table_bytes = 0;
	void *const tables = test_serving_tables(&table_bytes);
	const struct server_options options = {
		.bind_address = SERVER_DEFAULT_ADDRESS,
		.port = (uint32_t)port,
		.key_file = argc == KEY_ARGUMENTS ? argv[FIXTURE_ARGUMENTS] :
						    NULL,
		.anthropic_messages = strcmp(mode, "disabled") != 0 &&
				      strcmp(mode, "metrics_only") != 0,
		.metrics = metrics,
		.queue_depth = QUEUE_DEPTH,
		.user_queue_depth = USER_QUEUE_DEPTH,
		/* a failed engine's server answers until it is stopped: what is asked then takes as long as it does */
		.failed_linger_seconds = SERVER_WRITE_SECONDS,
		.disable_prefix_reuse = strcmp(mode, "reasoning") != 0,
		.defaults = defaults
	};
	const bool opened =
		tables != NULL &&
		test_tokenizer_open(tables, table_bytes, &tokenizer) ==
			STATUS_OK &&
		test_serving_open(CONTEXT, scripts, 1, &engine) == STATUS_OK &&
		server_open(&options, &server) == STATUS_OK;
	result_status status = STATUS_INVALID_ARGUMENT;
	if (opened) {
		if (strcmp(mode, "metrics_error") == 0)
			test_serving_set_fault_position(0);
		test_serving_set_step_delay(
			strcmp(mode, "slow") == 0 ? SLOW_STEP_NS : 0);
		(void)puts("READY cpu-only");
		status = server_run(server, engine, tokenizer, STDIN_FILENO);
	}
	server_close(server);
	test_serving_close();
	tokenizer_close(tokenizer);
	free(tables);
	return status == STATUS_OK ? EXIT_SUCCESS : EXIT_FAILURE;
}
int main(int argc, char **argv)
{
	(void)setvbuf(stdout, NULL, _IONBF, 0);
	defaults.format = &test_synthetic_prompt_format;
	if ((argc == FIXTURE_ARGUMENTS || argc == KEY_ARGUMENTS) &&
	    strcmp(argv[1], "--client-fixture") == 0)
		return fixture(argc, argv);
	normalization_tests();
	model_name_tests();
	later_system_tests();
	tool_choice_tests();
	allocation_refusal();
	review_regressions();
	(void)printf("Messages conversion: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
