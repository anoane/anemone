/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Responses conversion must render exactly the corresponding Chat history (on the tests' synthetic format; a model's
 * chat template is its own tests'); refusals name the original parameter; echoed fields are owned; memory failures
 * fail closed. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/server/server.h"

#include "common/hooks.h"
#include "engine/server/api/server_responses.h"
#include "support/test_prompt_format.h"

#define TEXT_BYTES 131072u
#define CREATED 1700000000
#define PROMPT_TOKENS 123u
#define OUTPUT_LIMIT 100u
#define BAD HTTP_BAD_REQUEST
#define MEMORY_FAULT_CASES 20u

static int failures;
static struct chat_request defaults = { .max_tokens = OUTPUT_LIMIT,
					.top_p = 1.0f,
					.is_seeded = true };

static void expect(bool okay, const char *what)
{
	if (!okay) {
		(void)printf("FAILED: %s\n", what);
		failures++;
	}
}

static struct json_value member(struct json_value object, const char *name)
{
	char memory[TEXT_BYTES];
	struct json_scratch scratch = { memory, sizeof(memory), 0, false };
	struct json_value key = { 0 }, value = { 0 };
	for (size_t at = object.begin; json_next(object, &at, &key, &value);) {
		if (json_string_is(&scratch, key, name)) {
			return value;
		}
	}
	return (struct json_value){ 0 };
}

static bool is_string(struct json_value value, const char *word)
{
	char memory[TEXT_BYTES];
	struct json_scratch scratch = { memory, sizeof(memory), 0, false };
	return json_string_is(&scratch, value, word);
}

/* Responses' history renders exactly its Chat history's bytes through the synthetic format, as its contract writes
 * them (test_prompt_format.h) */
static void test_synthetic_conversion(void)
{
	static const struct {
		const char *responses, *chat, *rendered;
	} cases[] = {
		{ "{\"input\":[{\"role\":\"assistant\",\"content\":\"old reply\"},"
		  "{\"role\":\"user\",\"content\":\"continue\"}]}",
		  "{\"messages\":[{\"role\":\"assistant\",\"content\":\"old reply\"},"
		  "{\"role\":\"user\",\"content\":\"continue\"}]}",
		  "<|assistant|>old reply<|user|>continue<|assistant|></think>" },
		{ "{\"instructions\":\"s\",\"input\":\"hello <think>\\n你好\",\"store\":false}",
		  "{\"messages\":[{\"role\":\"system\",\"content\":\"s\"},"
		  "{\"role\":\"user\",\"content\":\"hello <think>\\n你好\"}]}",
		  "<|system|>s<|user|>hello <think>\n你好<|assistant|></think>" }
	};
	static char rendered[TEXT_BYTES], equivalent[TEXT_BYTES];
	const struct model_prompt_format *const format =
		&test_synthetic_prompt_format;
	const struct model_prompt_options options = {
		.reasoning_effort = TEST_SYNTHETIC_DEFAULT_EFFORT,
		.drops_thinking = true
	};
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		struct byte_buffer body = { 0 };
		struct chat_request responses = { 0 }, chat = { 0 };
		struct chat_refusal refusal = { 0 };
		struct model_prompt_spans spans = { 0 }, other = { 0 };
		size_t count = 0, other_count = 0;
		const char *const reference = cases[index].chat;
		expect(server_responses_read(
			       cases[index].responses,
			       strlen(cases[index].responses), "model", NULL,
			       &defaults, &responses, &body, &refusal) == 0 &&
			       responses.is_responses &&
			       chat_request_read(reference, strlen(reference),
						 "model", NULL, &defaults,
						 &chat, &refusal) == 0,
		       "the Responses history and its Chat history read");
		expect(format->render_spans(
			       body.bytes + responses.messages_begin,
			       responses.messages_end -
				       responses.messages_begin,
			       NULL, 0, &options, rendered, sizeof(rendered),
			       &count, &spans) == STATUS_OK &&
			       format->render_spans(
				       reference + chat.messages_begin,
				       chat.messages_end - chat.messages_begin,
				       NULL, 0, &options, equivalent,
				       sizeof(equivalent), &other_count,
				       &other) == STATUS_OK,
		       "both render on the synthetic format");
		expect(count == other_count &&
			       memcmp(rendered, equivalent, count) == 0 &&
			       spans.count == other.count,
		       "rendered prompt bytes and trusted spans identical");
		expect(count == strlen(cases[index].rendered) &&
			       memcmp(rendered, cases[index].rendered, count) ==
				       0,
		       "the synthetic format's own bytes");
		free(spans.spans);
		free(other.spans);
		byte_buffer_free(&body);
	}
}

static void test_refusals(void)
{
	static const struct {
		const char *body, *param;
	} cases[] = {
		{ "{\"input\":\"x\",\"metadata\":{\"value\":[NaN]}}",
		  "metadata" },
		{ "{\"input\":\"x\",\"metadata\":{\"value\":-Infinity}}",
		  "metadata" },
		{ "{\"input\":\"x\",\"tools\":[{\"type\":\"function\",\"name\":\"f\","
		  "\"parameters\":{\"default\":Infinity}}]}",
		  "tools" },

		{ "{\"input\":\"x\",\"text\":{\"verbosity\":\"high\"}}",
		  "text" },
		{ "{\"input\":\"x\",\"reasoning\":{\"summary\":\"concise\"}}",
		  "reasoning" },
		{ "{\"input\":\"x\",\"reasoning\":{\"unknown\":1}}",
		  "reasoning" },
		{ "{\"input\":\"x\",\"text\":{\"unknown\":1}}", "text" },
		{ "{\"input\":\"x\",\"stream_options\":{\"include_obfuscation\":0}}",
		  "stream_options" },
		{ "{\"input\":\"x\",\"stream_options\":{\"include_usage\":\"yes\"}}",
		  "stream_options" },

		{ "{\"input\":\"x\",\"store\":true}", "store" },
		{ "{\"input\":\"x\",\"store\":0}", "store" },
		{ "{\"input\":\"x\",\"previous_response_id\":\"resp_1\"}",
		  "previous_response_id" },
		{ "{\"input\":\"x\",\"previous_response_id\":\"\"}",
		  "previous_response_id" },
		{ "{\"input\":\"x\",\"conversation\":\"c\"}", "conversation" },
		{ "{\"input\":\"x\",\"max_output_tokens\":-1}",
		  "max_output_tokens" },
		{ "{\"input\":\"x\",\"text\":{\"format\":{\"type\":\"json_schema\"}}}",
		  "text" },
		{ "{\"input\":\"x\",\"text\":{\"format\":{\"type\":\"json_schema\",\"name\":\"n\","
		  "\"schema\":{\"type\":\"string\",\"pattern\":\"a\"}}}}",
		  "pattern" },
		{ "{\"input\":\"x\",\"tools\":[{\"type\":\"function\",\"name\":\"a\",\"strict\":true}]}",
		  "tools" },
		{ "{\"input\":\"x\",\"background\":true}", "background" },
		{ "{\"input\":\"x\",\"truncation\":\"auto\"}", "truncation" },
		{ "{\"input\":\"x\",\"stream_options\":{\"include_obfuscation\":true}}",
		  "stream_options" },
		{ "{\"input\":\"x\",\"model\":\"other\"}", "model" },
		{ "{\"input\":[{\"type\":\"item_reference\",\"id\":\"m\"}]}",
		  NULL },
		{ "{\"input\":[{\"type\":\"reasoning\",\"encrypted_content\":\"opaque\"}]}",
		  NULL },
		{ "{\"input\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_image\",\"image_url\":\"x\"}]}]}",
		  NULL },
		{ "{\"input\":\"x\",\"input\":\"y\"}", NULL },
		{ "{\"input\":\"x\",\"metadata\":{\"a\":1,\"a\":2}}", NULL }
	};
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		struct byte_buffer converted = { 0 }, wire = { 0 };
		struct chat_request request = { 0 };
		struct chat_refusal refusal = { 0 };
		const uint32_t status = server_responses_read(
			cases[index].body, strlen(cases[index].body), "model",
			NULL, &defaults, &request, &converted, &refusal);
		expect(status == BAD || status == HTTP_NOT_FOUND,
		       "unsupported/stateful input refused");
		chat_refusal_write(&wire, &refusal, cases[index].body,
				   CHAT_ROUTE_RESPONSES);
		const char *const head = memmem(wire.bytes, wire.count,
						"\r\n\r\n", strlen("\r\n\r\n"));
		struct json_value doc = { 0 };
		expect(head != NULL &&
			       json_read_document(
				       head + strlen("\r\n\r\n"),
				       wire.count -
					       (size_t)(head +
							strlen("\r\n\r\n") -
							wire.bytes),
				       &doc) == JSON_DOCUMENT_VALID,
		       "error JSON uses original-body spans");
		const struct json_value param =
			member(member(doc, "error"), "param");
		expect(cases[index].param == NULL ||
			       is_string(param, cases[index].param),
		       "correct original parameter named");
		byte_buffer_free(&wire);
		byte_buffer_free(&converted);
	}
}

static void test_echo_fields(void)
{
	static const char body[] =
		"{\"input\":\"x\",\"instructions\":\"say \\\"hi\\\"\",\"metadata\":{\"session_id\":\"owned\"},"
		"\"tools\":[{\"type\":\"function\",\"name\":\"f\",\"parameters\":{}}],\"tool_choice\":\"none\","
		"\"temperature\":0.25,\"top_p\":0.5}";
	struct byte_buffer converted = { 0 }, fields = { 0 };
	struct chat_request request = { 0 };
	struct chat_refusal refusal = { 0 };
	expect(server_responses_read_fields(body, strlen(body), "model", NULL,
					    &defaults, &request, &converted,
					    &fields, &refusal) == 0 &&
		       fields.count != 0,
	       "read owned echo fields");
	// Original and converted histories can be erased before generation; required echoes remain independently owned.
	byte_buffer_free(&converted);
	struct chat_answer answer = { 0 };
	answer.pending_responses_fields = &fields;
	chat_answer_begin(&answer, &request, "model", "resp-echo", CREATED,
			  PROMPT_TOKENS);
	expect(answer.pending_responses_fields == NULL,
	       "begin consumes pending echoes");
	(void)chat_answer_token(&answer, "x", 1);
	chat_answer_finish(&answer, "stop");
	const char *head = memmem(answer.output.bytes, answer.output.count,
				  "\r\n\r\n", strlen("\r\n\r\n"));
	struct json_value doc = { 0 };
	expect(head != NULL &&
		       json_read_document(head + strlen("\r\n\r\n"),
					  answer.output.count -
						  (size_t)(head +
							   strlen("\r\n\r\n") -
							   answer.output.bytes),
					  &doc) == JSON_DOCUMENT_VALID,
	       "echo response JSON valid");
	expect(is_string(member(doc, "instructions"), "say \"hi\"") &&
		       is_string(member(doc, "tool_choice"), "none") &&
		       is_string(member(member(doc, "metadata"), "session_id"),
				 "owned"),
	       "instructions/metadata/choice echoed");
	const struct json_value tools = member(doc, "tools");
	size_t cursor = tools.begin;
	struct json_value tool = { 0 };
	expect(json_next(tools, &cursor, NULL, &tool) &&
		       is_string(member(tool, "name"), "f"),
	       "tools echoed");
	expect(member(doc, "temperature").text != NULL &&
		       member(doc, "top_p").text != NULL,
	       "sampling settings present");
	chat_answer_free(&answer);
	byte_buffer_free(&fields);
}

static void test_memory_failures(void)
{
#if CHECKING_HOOKS_ENABLED
	static const char body[] =
		"{\"input\":\"x\",\"tools\":[{\"type\":\"function\",\"name\":\"f\",\"parameters\":{}}]}";
	for (uint32_t fault = 1; fault <= MEMORY_FAULT_CASES; fault++) {
		struct byte_buffer converted = { 0 }, fields = { 0 };
		struct chat_request request = { 0 };
		struct chat_refusal refusal = { 0 };
		expect(fault_arm("chat_memory", fault),
		       "arm conversion memory failure");
		const uint32_t status = server_responses_read_fields(
			body, strlen(body), "model", NULL, &defaults, &request,
			&converted, &fields, &refusal);
		const uint64_t reached = fault_disarm();
		expect(status == (reached >= fault ? HTTP_SERVER_ERROR : 0),
		       "conversion fails closed on memory loss");
		byte_buffer_free(&converted);
		byte_buffer_free(&fields);
		request = defaults;
		request.is_responses = true;
		request.is_streamed = true;
		struct chat_answer answer = { 0 };
		expect(fault_arm("chat_memory", fault),
		       "arm formatter memory failure");
		chat_answer_begin(&answer, &request, "model", "resp-fault",
				  CREATED, PROMPT_TOKENS);
		(void)chat_answer_token(&answer, "x", 1);
		chat_answer_finish(&answer, "stop");
		const uint64_t writes = fault_disarm();
		expect(answer.output.is_short == (writes >= fault),
		       "formatter marks memory failure unsendable");
		chat_answer_free(&answer);
	}
#endif
}

int main(void)
{
	(void)setvbuf(stdout, NULL, _IONBF, 0);
	defaults.format = &test_synthetic_prompt_format;
	test_synthetic_conversion();
	test_refusals();
	test_echo_fields();
	test_memory_failures();
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
