/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_chat_completions_test: Chat Completions on DeepSeek-V4.1-Flash's prompt format (the build's, through
 * support/test_prompt_format.h): its reasoning controls (thinking and reasoning_effort, each harness name's level,
 * independent of member order) and its DSML calls (encoding.py's parse_message_from_completion_text): whole and
 * streamed answers that call, every split of a block, the tolerant forms, malformed blocks and suffixes. The cases
 * moved whole from tests/engine/server/api/chat_completions_test.c (P7c), which keeps the format-free ones on the
 * synthetic format.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/server/api/chat_completions.h"
#include "common/json.h"
#include "support/test_prompt_format.h"

#define MODEL "test-model"
#define CREATED 1700000000
#define IDENTIFIER "chatcmpl-1"
#define PROMPT_TOKENS 3u
#define DEFAULT_SEED 7u
#define DEFAULT_MAX_TOKENS 100u
#define DEFAULT_TEMPERATURE 0.5f
#define DEFAULT_TOP_P 0.875f
#define HIGH_EFFORT 75u
#define LOW_EFFORT 50u
#define MAX_EFFORT 100u
#define FORTY_TWO 42u
#define TEXT_CAPACITY 65536u
#define TWO_STOPS 2u
#define OK_STATUS 0u
#define BAD HTTP_BAD_REQUEST

static int failures = 0;
static const char *context_text = "";
static struct chat_request defaults = { .seed = DEFAULT_SEED,
					.max_tokens = DEFAULT_MAX_TOKENS,
					.temperature = DEFAULT_TEMPERATURE,
					.top_p = DEFAULT_TOP_P,
					.is_seeded = true };

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: %s: %s\n", context_text, what);
		failures++;
	}
}

static uint32_t read_request(const char *body, size_t byte_count,
			     struct chat_request *request,
			     struct chat_refusal *refusal)
{
	*refusal = (struct chat_refusal){ 0 };
	return chat_request_read(body, byte_count, MODEL, NULL, &defaults,
				 request, refusal);
}

/* An answer to tokens (NULL: the end token), finished with reason or failed without; the output, NUL-terminated, in
 * text; the index of the token a stop string ended it at, or token_count. */
static void answer_of(const struct chat_request *request,
		      const char *const *tokens, uint32_t token_count,
		      const char *reason, char *text, uint32_t *stopped_at)
{
	struct chat_answer answer = { 0 };
	chat_answer_begin(&answer, request, MODEL, IDENTIFIER, CREATED,
			  PROMPT_TOKENS);
	*stopped_at = token_count;
	for (uint32_t index = 0; index < token_count; index++) {
		if (!answer.is_finished && !answer.stop_matched &&
		    answer.is_reasoning && !answer.is_calling) {
			answer.reasoning_token_count++;
		}
		const bool is_stopped = chat_answer_token(
			&answer, tokens[index],
			tokens[index] != NULL ?
				(uint32_t)strlen(tokens[index]) :
				0);
		*stopped_at = is_stopped && *stopped_at == token_count ?
				      index :
				      *stopped_at;
	}
	if (reason != NULL) {
		chat_answer_finish(&answer, reason);
	} else {
		chat_answer_fail(&answer);
	}
	const size_t count = answer.output.bytes != NULL ?
				     answer.output.count - answer.output.sent :
				     0;
	expect(!answer.output.is_short && count < TEXT_CAPACITY,
	       "the answer fits");
	memcpy(text,
	       count != 0 && count < TEXT_CAPACITY ?
		       answer.output.bytes + answer.output.sent :
		       "",
	       count < TEXT_CAPACITY ? count : 0);
	text[count < TEXT_CAPACITY ? count : 0] = '\0';
	chat_answer_free(&answer);
}

static void test_deepseek_controls(void)
{
	static const struct {
		const char *members;
		uint32_t default_effort, status, effort;
	} cases[] = {
		{ "", HIGH_EFFORT, OK_STATUS, HIGH_EFFORT },
		{ ",\"reasoning_effort\":null", HIGH_EFFORT, OK_STATUS,
		  HIGH_EFFORT },
		{ ",\"reasoning_effort\":\"off\"", HIGH_EFFORT, OK_STATUS, 0 },
		{ ",\"reasoning_effort\":\"none\"", HIGH_EFFORT, OK_STATUS, 0 },
		{ ",\"reasoning_effort\":0", HIGH_EFFORT, OK_STATUS, 0 },
		{ ",\"thinking\":{\"type\":\"enabled\"}", HIGH_EFFORT,
		  OK_STATUS, HIGH_EFFORT },
		{ ",\"thinking\":{\"type\":\"enabled\"},\"reasoning_effort\":\"low\"",
		  0, OK_STATUS, LOW_EFFORT },
		{ ",\"reasoning_effort\":\"max\",\"thinking\":{\"type\":\"enabled\"}",
		  0, OK_STATUS, MAX_EFFORT },
		{ ",\"thinking\":{\"type\":\"disabled\"},\"reasoning_effort\":\"high\"",
		  HIGH_EFFORT, OK_STATUS, 0 },
		{ ",\"reasoning_effort\":\"high\",\"thinking\":{\"type\":\"disabled\"}",
		  HIGH_EFFORT, OK_STATUS, 0 },
		{ ",\"thinking\":{\"type\":\"disabled\"}", HIGH_EFFORT,
		  OK_STATUS, 0 },
		{ ",\"thinking\":{\"type\":\"enabled\"}", 0, BAD, 0 },
		{ ",\"thinking\":{\"type\":\"enabled\"},\"reasoning_effort\":\"none\"",
		  HIGH_EFFORT, BAD, 0 },
		{ ",\"thinking\":{\"type\":\"enabled\"},\"reasoning_effort\":\"off\"",
		  HIGH_EFFORT, BAD, 0 },
		{ ",\"reasoning_effort\":\"off\",\"thinking\":{\"type\":\"enabled\"}",
		  HIGH_EFFORT, BAD, 0 },
		{ ",\"reasoning_effort\":\"off\",\"thinking\":{\"type\":\"disabled\"}",
		  HIGH_EFFORT, OK_STATUS, 0 },
		{ ",\"thinking\":{\"type\":\"enabled\"},\"reasoning_effort\":0",
		  HIGH_EFFORT, BAD, 0 },
		{ ",\"thinking\":{\"type\":\"enabled\"},\"reasoning_effort\":null",
		  HIGH_EFFORT, OK_STATUS, HIGH_EFFORT },
		{ ",\"thinking\":null", HIGH_EFFORT, BAD, 0 },
		{ ",\"thinking\":true", HIGH_EFFORT, BAD, 0 },
		{ ",\"thinking\":0", HIGH_EFFORT, BAD, 0 },
		{ ",\"thinking\":\"enabled\"", HIGH_EFFORT, BAD, 0 },
		{ ",\"thinking\":[]", HIGH_EFFORT, BAD, 0 },
		{ ",\"thinking\":{}", HIGH_EFFORT, BAD, 0 },
		{ ",\"thinking\":{\"type\":null}", HIGH_EFFORT, BAD, 0 },
		{ ",\"thinking\":{\"type\":false}", HIGH_EFFORT, BAD, 0 },
		{ ",\"thinking\":{\"type\":\"auto\"}", HIGH_EFFORT, BAD, 0 },
		{ ",\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":0}",
		  HIGH_EFFORT, BAD, 0 },
		{ ",\"thinking\":{\"clear_thinking\":false,\"type\":\"enabled\"}",
		  HIGH_EFFORT, BAD, 0 },
	};
	char body[TEXT_CAPACITY];
	for (uint32_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		struct chat_request settings = defaults,
				    request = { .max_tokens = FORTY_TWO };
		struct chat_refusal refusal = { 0 };
		settings.reasoning_effort = cases[index].default_effort;
		(void)snprintf(
			body, sizeof(body),
			"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]%s}",
			cases[index].members);
		context_text = body;
		const uint32_t status =
			chat_request_read(body, strlen(body), MODEL, NULL,
					  &settings, &request, &refusal);
		expect(status == cases[index].status,
		       "mode accepted or refused");
		if (status == 0) {
			expect(request.reasoning_effort == cases[index].effort,
			       "resolved effort independent of member order");
		} else {
			expect(request.max_tokens == FORTY_TWO &&
				       refusal.message != NULL &&
				       refusal.member_end -
						       refusal.member_begin ==
					       strlen("\"thinking\"") &&
				       memcmp(body + refusal.member_begin,
					      "\"thinking\"",
					      strlen("\"thinking\"")) == 0,
			       "named 400 leaves output untouched");
		}
	}
	static const struct {
		const char *name;
		uint32_t effort;
	} levels[] = { { "none", 0 },
		       { "off", 0 },
		       { "minimal", LOW_EFFORT },
		       { "low", LOW_EFFORT },
		       { "medium", HIGH_EFFORT },
		       { "high", HIGH_EFFORT },
		       { "xhigh", HIGH_EFFORT },
		       { "max", MAX_EFFORT } };
	for (uint32_t index = 0; index < sizeof(levels) / sizeof(levels[0]);
	     index++) {
		struct chat_request request = { 0 };
		struct chat_refusal refusal = { 0 };
		(void)snprintf(
			body, sizeof(body),
			"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
			"\"reasoning_effort\":\"%s\"}",
			levels[index].name);
		context_text = levels[index].name;
		expect(read_request(body, strlen(body), &request, &refusal) ==
				       0 &&
			       request.reasoning_effort == levels[index].effort,
		       "all harness API names keep their mapping");
	}
}

/* Calls in DSML, as encoding.py's parse_message_from_completion_text reads them. */
#define DSML "｜DSML｜"
#define CALL_OPEN "\n\n<" DSML " calls>\n<" DSML " invoke name=\"read\">\n"
#define CALL_PATH                                                            \
	"<" DSML " parameter name=\"path\" string=\"true\">a \"b\".c</" DSML \
	" parameter>\n"
#define CALL_LIMIT                                                      \
	"<" DSML " parameter name=\"limit\" string=\"false\">10</" DSML \
	" parameter>\n"
#define CALL_CLOSE "</" DSML " invoke>\n</" DSML " calls>"
#define CALL_END_PIECE \
	5u /* of call in test_calls: the piece that closes the block */
#define CALL_ARGUMENTS \
	"\"arguments\":\"{\\\"path\\\": \\\"a \\\\\\\"b\\\\\\\".c\\\", \\\"limit\\\": 10}\""

static void test_calls(void)
{
	static char text[TEXT_CAPACITY];
	static const char *const call[] = { "Reading.",
					    "\n\n<" DSML " calls",
					    ">\n<" DSML
					    " invoke name=\"read\">\n",
					    CALL_PATH,
					    CALL_LIMIT,
					    "</" DSML " invoke>\n</" DSML
					    " calls>",
					    "late" };
	static const char *const thought_call[] = {
		"plan", "</think>", CALL_OPEN CALL_PATH CALL_CLOSE
	};
	static const char *const malformed[] = {
		"x", CALL_OPEN "<" DSML " parameter name=\"p\">", "y"
	};
	static const char *const unclosed[] = {
		"x",
		CALL_OPEN "<" DSML " parameter name=\"path\" string=\"true\">a"
	};
	struct chat_request request = { .format = test_prompt_format(),
					.max_tokens = DEFAULT_MAX_TOKENS,
					.top_p = 1.0f,
					.tools_end = 1 };
	uint32_t stopped_at = 0;
	context_text = "a whole answer that calls";
	answer_of(&request, call, sizeof(call) / sizeof(call[0]), "length",
		  text, &stopped_at);
	expect(stopped_at == CALL_END_PIECE &&
		       strstr(text,
			      "\"message\":{\"role\":\"assistant\",\"content\":\"Reading.\",\"tool_calls\":[{\"id\":"
			      "\"chatcmpl-1-0\",\"type\":\"function\",\"function\":{\"name\":\"read\"," CALL_ARGUMENTS
			      "}}]},\"finish_reason\":\"tool_calls\"") != NULL,
	       "the content before the block, the call's arguments as the reference decodes them, ended at its end");
	context_text = "a streamed call after reasoning";
	request.is_streamed = true;
	request.reasoning_effort = HIGH_EFFORT;
	answer_of(&request, thought_call,
		  sizeof(thought_call) / sizeof(thought_call[0]), "stop", text,
		  &stopped_at);
	expect(strstr(text, "\"delta\":{\"reasoning_content\":\"plan\"}") !=
			       NULL &&
		       strstr(text,
			      "\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"chatcmpl-1-0\",\"type\":\"function\","
			      "\"function\":{\"name\":\"read\","
			      "\"arguments\":\"{\\\"path\\\": \\\"a \\\\\\\"b\\\\\\\".c\\\"}\""
			      "}}]}") != NULL &&
		       strstr(text, "\"finish_reason\":\"tool_calls\"") !=
			       NULL &&
		       strstr(text, "DSML") == NULL,
	       "one tool_calls delta of index 0, finished tool_calls");
	context_text = "a malformed block, by the reference rule";
	request.is_streamed = false;
	request.reasoning_effort = 0;
	request.is_calls_reference = true;
	answer_of(&request, malformed, sizeof(malformed) / sizeof(malformed[0]),
		  "stop", text, &stopped_at);
	expect(strstr(text,
		      "\"content\":\"x\\n\\n<" DSML " calls>\\n<" DSML
		      " invoke name=\\\"read\\\">\\n<" DSML
		      " parameter name=\\\"p\\\">y\"},\"finish_reason\":\"stop\"") !=
		       NULL,
	       "given out as the content the model wrote");
	context_text = "a block cut by the limit";
	answer_of(&request, unclosed, sizeof(unclosed) / sizeof(unclosed[0]),
		  "length", text, &stopped_at);
	expect(strstr(text, "\"tool_calls\"") == NULL &&
		       strstr(text, "\"finish_reason\":\"length\"") != NULL,
	       "no call whole: no tool_calls");
}

#define EMPTY_CALL_JSON                                                                          \
	"{\"id\":\"chatcmpl-1-0\",\"type\":\"function\",\"function\":{\"name\":\"list_agents\"," \
	"\"arguments\":\"{}\"}}"
#define READ_CALL_JSON                                                                                   \
	"{\"id\":\"chatcmpl-1-0\",\"type\":\"function\",\"function\":{\"name\":\"read\"," CALL_ARGUMENTS \
	"}}"
#define NEXT_CALL_JSON                                                                           \
	"{\"id\":\"chatcmpl-1-1\",\"type\":\"function\",\"function\":{\"name\":\"list_agents\"," \
	"\"arguments\":\"{}\"}}"
#define EMPTY_INVOKE "<" DSML " invoke name=\"list_agents\">"
#define INVOKE_CLOSE "</" DSML " invoke>"
#define CALLS_CLOSE "</" DSML " calls>"

static size_t occurrences(const char *text, const char *word)
{
	size_t count = 0;
	for (const char *at = strstr(text, word); at != NULL;
	     at = strstr(at + strlen(word), word)) {
		count++;
	}
	return count;
}

/* Every two-chunk split, then one byte per token, for both response modes. No prefix may end generation. */
static void test_call_splits(const char *block, const char *calls,
			     uint32_t call_count, bool closes)
{
	const size_t length = strlen(block);
	for (uint32_t streamed = 0; streamed <= 1; streamed++) {
		for (size_t split = 0; split <= length + 1; split++) {
			struct chat_request request = {
				.format = test_prompt_format(),
				.tools_end = 1,
				.is_streamed = streamed != 0,
				.includes_usage = true
			};
			struct chat_answer answer = { 0 };
			chat_answer_begin(&answer, &request, MODEL, IDENTIFIER,
					  CREATED, PROMPT_TOKENS);
			answer.defers_stop_finish = true;
			size_t position = 0;
			uint32_t tokens = 0;
			while (position < length) {
				const size_t piece =
					split > length	 ? 1 :
					position < split ? split - position :
							   length - position;
				position += piece;
				tokens++;
				const bool stopped = chat_answer_token(
					&answer, block + position - piece,
					(uint32_t)piece);
				expect(stopped ==
					       (closes && position == length),
				       "only the whole closing calls tag stops");
			}
			if (!closes) {
				expect(!chat_answer_token(&answer, NULL, 0),
				       "EOS does not turn an open block into a stop");
				tokens++;
			}
			expect(closes || answer.call_count == 0,
			       "truncated reference forms recover only at finalization");
			chat_answer_finish(&answer, "stop");
			chat_answer_finish(&answer, "length");
			expect(answer.call_count == call_count &&
				       answer.completion_token_count == tokens,
			       "each call once, every generated token counted");
			byte_buffer_write(&answer.output, "", 1);
			const char *const output =
				answer.output.bytes != NULL ?
					answer.output.bytes +
						answer.output.sent :
					"";
			expect(!answer.output.is_short &&
				       strstr(output, "DSML") == NULL &&
				       strstr(output,
					      "\"finish_reason\":\"tool_calls\"") !=
					       NULL,
			       "calls instead of raw DSML");
			if (streamed == 0) {
				expect(answer.calls.count == strlen(calls) &&
					       memcmp(answer.calls.bytes, calls,
						      strlen(calls)) == 0,
				       "the reference calls and arguments byte for byte");
			} else {
				expect(occurrences(output,
						   "\"tool_calls\":[") ==
						       call_count &&
					       occurrences(output,
							   "data: [DONE]") ==
						       1 &&
					       strstr(output,
						      "\"id\":\"chatcmpl-1-0\"") !=
						       NULL &&
					       (call_count == 1 ||
						strstr(output,
						       "\"index\":1,\"id\":\"chatcmpl-1-1\"") !=
							NULL),
				       "ordered deltas, stable ids, usage and one DONE");
			}
			chat_answer_free(&answer);
		}
	}
}

static void test_tolerant_calls(void)
{
	static const struct {
		const char *block, *calls;
		uint32_t count;
		bool closes;
	} cases[] = {
		{ "\n\n<" DSML " calls>\n" EMPTY_INVOKE "\n\n</" DSML " invoke",
		  EMPTY_CALL_JSON, 1, false },
		{ "\n\n<" DSML " calls>" EMPTY_INVOKE INVOKE_CLOSE CALLS_CLOSE,
		  EMPTY_CALL_JSON, 1, true },
		{ "\n\n<" DSML " calls>\n" EMPTY_INVOKE "\n" INVOKE_CLOSE
		  "\n" CALLS_CLOSE,
		  EMPTY_CALL_JSON, 1, true },
		{ "\n\n<" DSML " calls>\n\n" EMPTY_INVOKE "\n\n" INVOKE_CLOSE
		  "\n\n" CALLS_CLOSE,
		  EMPTY_CALL_JSON, 1, true },
		{ "\n\n<" DSML " calls>\n\n\n" EMPTY_INVOKE
		  "\n\n\n" INVOKE_CLOSE "\n\n\n" CALLS_CLOSE,
		  EMPTY_CALL_JSON, 1, true },
		{ "\n\n<" DSML " calls>\r\n" EMPTY_INVOKE
		  "\r\n\r\n" INVOKE_CLOSE "\r\n" CALLS_CLOSE,
		  EMPTY_CALL_JSON, 1, true },
		{ "\n\n<" DSML " calls> \t" EMPTY_INVOKE " \t" INVOKE_CLOSE
		  " \t" CALLS_CLOSE,
		  EMPTY_CALL_JSON, 1, true },
		{ CALL_OPEN CALL_PATH CALL_LIMIT INVOKE_CLOSE
		  "\r\n \t" EMPTY_INVOKE "\n\n" INVOKE_CLOSE
		  "\f\v " CALLS_CLOSE,
		  READ_CALL_JSON "," NEXT_CALL_JSON, TWO_STOPS, true },
		{ "\n\n<" DSML " calls>\n" EMPTY_INVOKE "\n", EMPTY_CALL_JSON,
		  1, false },
		{ CALL_OPEN CALL_PATH,
		  "{\"id\":\"chatcmpl-1-0\",\"type\":\"function\",\"function\":{\"name\":\"read\","
		  "\"arguments\":\"{\\\"path\\\": \\\"a \\\\\\\"b\\\\\\\".c\\\"}\"}}",
		  1, false }
	};
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		context_text = cases[index].block;
		test_call_splits(cases[index].block, cases[index].calls,
				 cases[index].count, cases[index].closes);
	}
}

/* The reference rule (--dsml_parsing=reference) gives these out as text; ds41f_chat_tool_calls_test.c reads them. */
static void test_malformed_calls(void)
{
	static const char *const blocks[] = {
		"\n\n<" DSML
		" calls>junk" EMPTY_INVOKE INVOKE_CLOSE CALLS_CLOSE,
		"\n\n<" DSML " calls>\n<" DSML
		" invoke Name=\"bad\">\n" INVOKE_CLOSE CALLS_CLOSE,
		CALL_OPEN "<" DSML
			  " parameter name=\"p\" string=\"TRUE\">v</" DSML
			  " parameter>\n" INVOKE_CLOSE CALLS_CLOSE,
		CALL_OPEN CALL_PATH CALL_PATH INVOKE_CLOSE CALLS_CLOSE,
		CALL_OPEN "<" DSML
			  " parameter name=\"p\" string=\"true\">v</" DSML
			  " parameter>bad<"
	};
	for (size_t index = 0; index < sizeof(blocks) / sizeof(blocks[0]);
	     index++) {
		for (uint32_t streamed = 0; streamed <= 1; streamed++) {
			struct chat_request request = {
				.format = test_prompt_format(),
				.tools_end = 1,
				.is_streamed = streamed != 0,
				.is_calls_reference = true
			};
			struct chat_answer answer = { 0 };
			context_text = blocks[index];
			chat_answer_begin(&answer, &request, MODEL, IDENTIFIER,
					  CREATED, PROMPT_TOKENS);
			for (size_t position = 0;
			     position < strlen(blocks[index]); position++) {
				expect(!chat_answer_token(
					       &answer,
					       blocks[index] + position, 1) &&
					       !answer.is_finished,
				       "malformed bytes do not cancel generation mid-tag");
			}
			static const char tail[] =
				"complete the tag> and reach EOS";
			expect(!chat_answer_token(&answer, tail,
						  sizeof(tail) - 1),
			       "the entire later token is kept");
			expect(!chat_answer_token(&answer, NULL, 0),
			       "EOS is counted");
			chat_answer_finish(&answer, "stop");
			byte_buffer_write(&answer.output, "", 1);
			const char *const output =
				answer.output.bytes != NULL ?
					answer.output.bytes +
						answer.output.sent :
					"";
			expect(!answer.are_calls_closed &&
				       answer.call_count == 0 &&
				       strstr(output, tail) != NULL &&
				       strstr(output, "DSML") != NULL &&
				       strstr(output,
					      "\"finish_reason\":\"stop\"") !=
					       NULL,
			       "the whole malformed block, including the completed tail, is returned as text");
			if (streamed == 0) {
				expect(answer.content.count ==
						       strlen(blocks[index]) +
							       strlen(tail) &&
					       memcmp(answer.content.bytes,
						      blocks[index],
						      strlen(blocks[index])) ==
						       0,
				       "fallback preserves all original bytes");
			}
			chat_answer_free(&answer);
		}
	}
}

static void test_malformed_call_suffix(void)
{
	static const char block[] = CALL_OPEN CALL_PATH INVOKE_CLOSE
		"\n<" DSML " invoke name=bad>\n" INVOKE_CLOSE "\n" CALLS_CLOSE;
	static char text[TEXT_CAPACITY];
	static const char *const tokens[] = { block,
					      "finish the malformed tail>" };
	struct chat_request request = { .format = test_prompt_format(),
					.tools_end = 1,
					.is_calls_reference = true };
	for (uint32_t streamed = 0; streamed <= 1; streamed++) {
		for (uint32_t limited = 0; limited <= 1; limited++) {
			request.is_streamed = streamed != 0;
			uint32_t stopped_at = 0;
			context_text =
				"a malformed suffix after an emitted call, through EOS or the request limit";
			answer_of(&request, tokens,
				  sizeof(tokens) / sizeof(tokens[0]),
				  limited != 0 ? "length" : "stop", text,
				  &stopped_at);
			expect(stopped_at == sizeof(tokens) /
						       sizeof(tokens[0]) &&
				       occurrences(text, "\"name\":\"read\"") ==
					       1 &&
				       strstr(text,
					      "finish the malformed tail>") !=
					       NULL &&
				       strstr(text,
					      limited != 0 ?
						      "\"finish_reason\":\"length\"" :
						      "\"finish_reason\":\"tool_calls\"") !=
					       NULL,
			       "the valid call once, the entire unread tail as text, the final event's finish reason");
		}
	}
}

int main(void)
{
	defaults.format = test_prompt_format();
	test_deepseek_controls();
	test_calls();
	test_tolerant_calls();
	test_malformed_calls();
	test_malformed_call_suffix();
	(void)printf("ds41f_chat_completions_test: %d failures\n", failures);
	return failures == 0 ? 0 : 1;
}
