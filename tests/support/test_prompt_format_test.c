/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * test_prompt_format_test: the synthetic format's tool calls (test_prompt_format.h) as the server's answer layer
 * (chat_completions.c) reads them through the format's calls table. An answer of text and two calls, fed whole, at
 * every split in two, one byte at a time and in pieces of 1 to LARGEST_PIECE bytes, by the tolerant reading and by
 * the reference's, gives the same content, calls and finish every time, and the whole feeding's are those its bytes
 * say. A block that no whole call takes goes out as text (one block-as-text repair), a call a request limit cuts goes
 * out as text after the whole one, and without declared tools the block's opening is content.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/server/api/chat_completions.h"
#include "support/test_prompt_format.h"

#define MODEL "test-model"
#define IDENTIFIER "chatcmpl-1"
#define CREATED 1700000000
#define PROMPT_TOKENS 3u
#define LARGEST_PIECE 6u /* the speculative draft's widest verify burst */
#define TEXT_CAPACITY 4096u
#define READINGS 2u /* the tolerant reading and the reference's */
#define ANSWER_CALLS 2u /* TWO_CALLS' */
#define TOOLS                                                                                            \
	",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}},{\"type\":\"function\"," \
	"\"function\":{\"name\":\"read\"}}]"
#define LEAD "Checking."
#define CALL_LOOKUP                                    \
	TEST_SYNTHETIC_CALL_BEGIN                      \
		"lookup" TEST_SYNTHETIC_CALL_ARGUMENTS \
		"{\"city\":\"Rome\"}" TEST_SYNTHETIC_CALL_END
#define CALL_READ_CUT \
	TEST_SYNTHETIC_CALL_BEGIN "read" TEST_SYNTHETIC_CALL_ARGUMENTS "{"
#define CALL_READ CALL_READ_CUT "}" TEST_SYNTHETIC_CALL_END
#define TWO_CALLS                                             \
	LEAD TEST_SYNTHETIC_CALLS_BEGIN CALL_LOOKUP CALL_READ \
		TEST_SYNTHETIC_CALLS_END
#define NO_WHOLE_CALL \
	"a" TEST_SYNTHETIC_CALLS_BEGIN TEST_SYNTHETIC_CALL_BEGIN "x"
#define CUT_CALL LEAD TEST_SYNTHETIC_CALLS_BEGIN CALL_LOOKUP CALL_READ_CUT

enum feeding { FEED_WHOLE, FEED_SPLIT, FEED_FIXED, FEED_CYCLING };

/* What one feeding gave */
struct observed {
	char content[TEXT_CAPACITY], calls[TEXT_CAPACITY];
	size_t content_count, calls_count;
	const char *finish;
	uint32_t call_count, repairs[MODEL_PROMPT_MOST_REPAIR_KINDS];
};

static int failures;
static uint64_t runs;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: %s\n", what);
		failures++;
	}
}

/* A buffer's bytes kept, at most TEXT_CAPACITY of them */
static size_t kept(char *target, const struct byte_buffer *buffer)
{
	const size_t count = buffer->count < TEXT_CAPACITY ? buffer->count :
							     TEXT_CAPACITY;
	if (count != 0)
		memcpy(target, buffer->bytes, count);
	return count;
}

/* The finish reason a whole Chat answer says */
static const char *finish_of(const struct byte_buffer *output)
{
	static const char *const reasons[] = {
		"\"finish_reason\":\"tool_calls\"",
		"\"finish_reason\":\"stop\"", "\"finish_reason\":\"length\""
	};
	for (size_t index = 0; index < sizeof(reasons) / sizeof(reasons[0]);
	     index++)
		if (output->bytes != NULL &&
		    memmem(output->bytes, output->count, reasons[index],
			   strlen(reasons[index])) != NULL)
			return reasons[index];
	return "";
}

/* A whole Chat answer of stream, fed as feeding says (size: FEED_SPLIT's point, FEED_FIXED's piece), for a request
 * with or without the two tools, by the reference's reading or the tolerant one, ended by the end token or a limit */
static bool answered(const char *stream, bool has_tools, bool is_reference,
		     bool is_limited, enum feeding feeding, size_t size,
		     struct observed *observed)
{
	static char body[TEXT_CAPACITY];
	const int length = snprintf(
		body, sizeof(body),
		"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"reasoning_effort\":\"none\"%s}",
		has_tools ? TOOLS : "");
	const struct chat_request defaults = {
		.format = &test_synthetic_prompt_format,
		.max_tokens = UINT32_MAX,
		.top_p = 1.0f,
		.is_seeded = true,
		.is_calls_reference = is_reference
	};
	struct chat_request *const request = calloc(1, sizeof(*request));
	struct chat_refusal refusal = { 0 };
	struct byte_buffer names = { 0 };
	struct chat_answer answer = { 0 };
	*observed = (struct observed){ .finish = "" };
	if (request == NULL || length <= 0 || (size_t)length >= sizeof(body) ||
	    chat_request_read(body, (size_t)length, MODEL, NULL, &defaults,
			      request, &refusal) != 0) {
		free(request);
		return false;
	}
	chat_tool_names_kept(body + request->tools_begin,
			     request->tools_end - request->tools_begin, &names);
	chat_answer_begin(&answer, request, MODEL, IDENTIFIER, CREATED,
			  PROMPT_TOKENS);
	answer.tool_names = &names;
	const size_t count = strlen(stream);
	for (size_t position = 0, turn = 0; position < count; turn++) {
		const size_t left = count - position;
		const size_t wanted =
			feeding == FEED_WHOLE ?
				left :
			feeding == FEED_SPLIT ?
				(position < size ? size - position : left) :
			feeding == FEED_FIXED ? size :
						1u + turn % LARGEST_PIECE;
		const size_t piece = wanted < left ? wanted : left;
		(void)chat_answer_token(&answer, stream + position,
					(uint32_t)piece);
		position += piece;
	}
	if (!is_limited)
		(void)chat_answer_token(&answer, NULL, 0);
	chat_answer_finish(&answer, is_limited ? "length" : "stop");
	runs++;
	observed->content_count = kept(observed->content, &answer.content);
	observed->calls_count = kept(observed->calls, &answer.calls);
	observed->finish = finish_of(&answer.output);
	observed->call_count = answer.call_count;
	chat_answer_repairs(&answer, is_limited, observed->repairs);
	chat_answer_free(&answer);
	byte_buffer_free(&names);
	free(request);
	return true;
}

static bool observed_equal(const struct observed *first,
			   const struct observed *second)
{
	return first->content_count == second->content_count &&
	       memcmp(first->content, second->content, first->content_count) ==
		       0 &&
	       first->calls_count == second->calls_count &&
	       memcmp(first->calls, second->calls, first->calls_count) == 0 &&
	       first->call_count == second->call_count &&
	       strcmp(first->finish, second->finish) == 0 &&
	       memcmp(first->repairs, second->repairs,
		      sizeof(first->repairs)) == 0;
}

static bool content_is(const struct observed *observed, const char *text)
{
	return observed->content_count == strlen(text) &&
	       memcmp(observed->content, text, observed->content_count) == 0;
}

static bool calls_hold(const struct observed *observed, const char *text)
{
	return memmem(observed->calls, observed->calls_count, text,
		      strlen(text)) != NULL;
}

/* Whether every other feeding of stream gives the whole feeding's answer, by either reading */
static bool every_feeding_alike(const char *stream, bool has_tools,
				bool is_reference, bool is_limited,
				const struct observed *whole)
{
	static struct observed other;
	bool alike = true;
	const size_t count = strlen(stream);
	for (size_t split = 1; split < count; split++)
		alike = answered(stream, has_tools, is_reference, is_limited,
				 FEED_SPLIT, split, &other) &&
			observed_equal(whole, &other) && alike;
	return answered(stream, has_tools, is_reference, is_limited, FEED_FIXED,
			1, &other) &&
	       observed_equal(whole, &other) &&
	       answered(stream, has_tools, is_reference, is_limited,
			FEED_CYCLING, 0, &other) &&
	       observed_equal(whole, &other) && alike;
}

static void calls_read_every_way(void)
{
	static struct observed whole;
	for (uint32_t reference = 0; reference < READINGS; reference++) {
		const bool is_reference = reference != 0;
		expect(answered(TWO_CALLS, true, is_reference, false,
				FEED_WHOLE, 0, &whole) &&
			       content_is(&whole, LEAD) &&
			       whole.call_count == ANSWER_CALLS &&
			       calls_hold(&whole, "\"name\":\"lookup\"") &&
			       calls_hold(
				       &whole,
				       "\"arguments\":\"{\\\"city\\\":\\\"Rome\\\"}\"") &&
			       calls_hold(&whole, "\"name\":\"read\"") &&
			       strstr(whole.finish, "tool_calls") != NULL,
		       is_reference ?
			       "the reference's reading gives the text, both calls and tool_calls" :
			       "the tolerant reading gives the text, both calls and tool_calls");
		expect(every_feeding_alike(TWO_CALLS, true, is_reference, false,
					   &whole),
		       "every feeding gives the whole feeding's answer");
	}
}

static void blocks_as_text(void)
{
	static struct observed whole;
	const uint32_t as_text =
		test_synthetic_prompt_format.calls->repair_as_text;
	for (uint32_t reference = 0; reference < READINGS; reference++) {
		const bool is_reference = reference != 0;
		expect(answered(NO_WHOLE_CALL, true, is_reference, false,
				FEED_WHOLE, 0, &whole) &&
			       content_is(&whole, NO_WHOLE_CALL) &&
			       whole.call_count == 0 &&
			       whole.repairs[as_text] == 1u &&
			       strstr(whole.finish, "stop") != NULL &&
			       every_feeding_alike(NO_WHOLE_CALL, true,
						   is_reference, false, &whole),
		       "a block of no whole call goes out as text, one block-as-text repair");
		expect(answered(CUT_CALL, true, is_reference, true, FEED_WHOLE,
				0, &whole) &&
			       content_is(&whole, LEAD CALL_READ_CUT) &&
			       whole.call_count == 1u &&
			       calls_hold(&whole, "\"name\":\"lookup\"") &&
			       strstr(whole.finish, "length") != NULL &&
			       every_feeding_alike(CUT_CALL, true, is_reference,
						   true, &whole),
		       "a call the limit cuts goes out as text after the whole one");
	}
	expect(answered(TWO_CALLS, false, false, false, FEED_WHOLE, 0,
			&whole) &&
		       content_is(&whole, TWO_CALLS) && whole.call_count == 0 &&
		       every_feeding_alike(TWO_CALLS, false, false, false,
					   &whole),
	       "without declared tools a block's opening is content");
}

int main(void)
{
	calls_read_every_way();
	blocks_as_text();
	(void)printf("test_prompt_format_test: %llu answers, %d failures\n",
		     (unsigned long long)runs, failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
