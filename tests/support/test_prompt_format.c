/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* test_prompt_format.c: the tests' prompt formats. Contract: test_prompt_format.h. */
#include "test_prompt_format.h"

#include <stdlib.h>
#include <string.h>

#include "common/json.h"
#include "models/model_registry.h"

#define REASONING_END "</think>"
#define REASONING_BEGIN "<think>"
#define MARKER_OPEN "<|"
#define MARKER_CLOSE "|>"
#define TOOLS_MARKER "<|tools|>"
#define ANSWER_MARKER "<|assistant|>"
#define LOW_EFFORT 1u
#define QUOTES 2u /* around a JSON string's bytes */
#define ROLES 4u
/* the markers besides the messages': the tools', the answer's and the reasoning's */
#define OTHER_MARKERS 3u
/* the longest head of the calls' markers, the block's closing; the given tail is as long, and never read */
#define CALLS_HEAD_MOST_BYTES (sizeof(TEST_SYNTHETIC_CALLS_END) - 1u)
#define CALL_END_UNREAD '\0' /* a whole call leaves no byte of it unread */

/* The repairs the server counts itself; the synthetic reading repairs nothing */
enum synthetic_repair {
	SYNTHETIC_REPAIR_STRAY,
	SYNTHETIC_REPAIR_AS_TEXT,
	SYNTHETIC_REPAIRS
};
static const char *const repair_names[SYNTHETIC_REPAIRS] = { "marker_stray",
							     "block_as_text" };

static const char *const roles[ROLES] = { "system", "user", "assistant",
					  "tool" };

const struct model_prompt_format *test_prompt_format(void)
{
	return model_registry_format(model_registry_default());
}

/* Whether a value's raw text is the JSON string of word (keys and roles are plain words) */
static bool raw_is(struct json_value value, const char *word)
{
	const size_t length = strlen(word);
	return value.end - value.begin == length + QUOTES &&
	       value.text[value.begin] == '"' &&
	       memcmp(value.text + value.begin + 1u, word, length) == 0;
}

/* A message's role (an index of roles) and its content; false for anything else */
static bool message_read(struct json_value message, uint32_t *role_out,
			 struct json_value *content_out)
{
	struct json_value key, value;
	size_t cursor = message.begin;
	bool has_role = false, has_content = false;
	if (message.text[message.begin] != '{')
		return false;
	while (json_next(message, &cursor, &key, &value)) {
		if (raw_is(key, "role")) {
			for (uint32_t role = 0; role < ROLES && !has_role;
			     role++)
				if (raw_is(value, roles[role])) {
					*role_out = role;
					has_role = true;
				}
		} else if (raw_is(key, "content") &&
			   value.text[value.begin] == '"') {
			*content_out = value;
			has_content = true;
		}
	}
	return has_role && has_content;
}

/* A marker's bytes, and its span when spans is not NULL */
static void marker_write(struct json_writer *writer, const char *first,
			 const char *second, const char *third,
			 struct tokenizer_span *spans, uint32_t *count)
{
	const size_t begin = writer->length;
	json_write_bytes(writer, first, strlen(first));
	json_write_bytes(writer, second, strlen(second));
	json_write_bytes(writer, third, strlen(third));
	spans[*count] = (struct tokenizer_span){ (uint32_t)begin,
						 (uint32_t)writer->length };
	(*count)++;
}

MUST_CHECK static result_status
synthetic_render_spans(const char *messages_json, size_t messages_byte_count,
		       const char *tools_json, size_t tools_byte_count,
		       const struct model_prompt_options *options,
		       char *prompt_out, size_t prompt_capacity,
		       size_t *prompt_byte_count_out,
		       struct model_prompt_spans *spans_out)
{
	struct json_value messages, key, message, content = { 0 };
	if (messages_json == NULL || options == NULL || prompt_out == NULL ||
	    prompt_byte_count_out == NULL || spans_out == NULL ||
	    prompt_capacity > UINT32_MAX ||
	    json_read_document(messages_json, messages_byte_count, &messages) !=
		    JSON_DOCUMENT_VALID ||
	    messages.text[messages.begin] != '[')
		return STATUS_INVALID_ARGUMENT;
	uint32_t message_count = 0, role = 0;
	size_t cursor = messages.begin;
	while (json_next(messages, &cursor, &key, &message)) {
		if (!message_read(message, &role, &content))
			return STATUS_INVALID_ARGUMENT;
		message_count++;
	}
	struct tokenizer_span *const spans =
		malloc(sizeof(*spans) * (message_count + OTHER_MARKERS));
	if (spans == NULL)
		return STATUS_OUT_OF_MEMORY;
	struct json_writer writer = { prompt_out, prompt_capacity, 0 };
	uint32_t count = 0;
	cursor = messages.begin;
	while (json_next(messages, &cursor, &key, &message)) {
		(void)message_read(message, &role, &content);
		marker_write(&writer, MARKER_OPEN, roles[role], MARKER_CLOSE,
			     spans, &count);
		json_write_unescaped(&writer, content);
	}
	if (tools_json != NULL) {
		marker_write(&writer, TOOLS_MARKER, "", "", spans, &count);
		json_write_bytes(&writer, tools_json, tools_byte_count);
	}
	marker_write(&writer, ANSWER_MARKER, "", "", spans, &count);
	marker_write(&writer,
		     options->is_thinking ? REASONING_BEGIN : REASONING_END, "",
		     "", spans, &count);
	if (writer.length > prompt_capacity) {
		free(spans);
		return STATUS_INVALID_ARGUMENT;
	}
	*prompt_byte_count_out = writer.length;
	*spans_out =
		(struct model_prompt_spans){ .spans = spans, .count = count };
	return STATUS_OK;
}

/* Whether count bytes at text are marker; *is_prefix too when they are all of it the end has so far */
static bool marker_at(const char *text, size_t count, const char *marker,
		      bool *is_prefix)
{
	const size_t length = strlen(marker),
		     compared = count < length ? count : length;
	const bool is_same = memcmp(text, marker, compared) == 0;
	*is_prefix = *is_prefix || (is_same && count < length);
	return is_same && count >= length;
}

static bool synthetic_opening_found(const char *text, size_t count,
				    struct model_tool_calls_opening *opening,
				    size_t *tail_out)
{
	const char *const at = memmem(text, count, TEST_SYNTHETIC_CALLS_BEGIN,
				      strlen(TEST_SYNTHETIC_CALLS_BEGIN));
	if (at != NULL) {
		const size_t begin = (size_t)(at - text);
		*opening = (struct model_tool_calls_opening){
			begin, begin,
			begin + strlen(TEST_SYNTHETIC_CALLS_BEGIN), true
		};
		return true;
	}
	size_t tail = count < strlen(TEST_SYNTHETIC_CALLS_BEGIN) ?
			      count :
			      strlen(TEST_SYNTHETIC_CALLS_BEGIN) - 1u;
	while (tail != 0 && memcmp(text + count - tail,
				   TEST_SYNTHETIC_CALLS_BEGIN, tail) != 0)
		tail--;
	*tail_out = tail;
	return false;
}

/* No head outside a block but the opening, which the search above holds back: content goes out to until */
static size_t synthetic_text_end(const char *text, size_t count, size_t until,
				 bool avoids_cut, bool holds_open,
				 size_t most_held, uint32_t *heads_out)
{
	(void)text;
	(void)count;
	(void)avoids_cut;
	(void)holds_open;
	(void)most_held;
	*heads_out = 0;
	return until;
}

static uint32_t synthetic_call_read(const struct byte_buffer *block,
				    size_t *read_at,
				    struct json_bytes *name_out,
				    struct byte_buffer *arguments, bool is_last)
{
	const char *const text = block->bytes + *read_at;
	const size_t count = block->count - *read_at;
	const uint32_t waiting = is_last ? MODEL_TOOL_CALLS_MALFORMED :
					   MODEL_TOOL_CALL_UNFINISHED;
	bool is_prefix = false;
	arguments->count = 0;
	if (count == 0)
		return MODEL_TOOL_CALL_UNFINISHED;
	if (marker_at(text, count, TEST_SYNTHETIC_CALLS_END, &is_prefix)) {
		*read_at += strlen(TEST_SYNTHETIC_CALLS_END);
		return MODEL_TOOL_CALLS_CLOSED;
	}
	if (!marker_at(text, count, TEST_SYNTHETIC_CALL_BEGIN, &is_prefix))
		return is_prefix ? waiting : MODEL_TOOL_CALLS_MALFORMED;
	const size_t name_begin = strlen(TEST_SYNTHETIC_CALL_BEGIN);
	const char *const name_end =
		memchr(text + name_begin, '<', count - name_begin);
	if (name_end == NULL)
		return waiting;
	const size_t name_bytes = (size_t)(name_end - text) - name_begin,
		     separator_bytes = count - (size_t)(name_end - text);
	is_prefix = false;
	if (!marker_at(name_end, separator_bytes, TEST_SYNTHETIC_CALL_ARGUMENTS,
		       &is_prefix) ||
	    name_bytes == 0)
		return is_prefix && name_bytes != 0 ?
			       waiting :
			       MODEL_TOOL_CALLS_MALFORMED;
	const char *const value =
		name_end + strlen(TEST_SYNTHETIC_CALL_ARGUMENTS);
	const char *const end = memmem(value, (size_t)(text + count - value),
				       TEST_SYNTHETIC_CALL_END,
				       strlen(TEST_SYNTHETIC_CALL_END));
	if (end == NULL)
		return waiting;
	struct json_value object;
	if (end == value || *value != '{' ||
	    json_read_document(value, (size_t)(end - value), &object) !=
		    JSON_DOCUMENT_VALID)
		return MODEL_TOOL_CALLS_MALFORMED;
	byte_buffer_write(arguments, value, (size_t)(end - value));
	*name_out = (struct json_bytes){ text + name_begin, name_bytes };
	*read_at += (size_t)(end - text) + strlen(TEST_SYNTHETIC_CALL_END);
	return MODEL_TOOL_CALL_WHOLE;
}

static bool synthetic_block_read(const struct byte_buffer *block,
				 const struct byte_buffer *names,
				 char *held_tail, bool is_last, bool is_limited,
				 struct model_tool_calls_state *state,
				 const struct model_tool_calls_sink *sink)
{
	(void)names;
	(void)held_tail;
	(void)is_limited;
	struct byte_buffer arguments = { 0 };
	struct json_bytes name = { NULL, 0 };
	bool is_short = false;
	uint32_t reading = MODEL_TOOL_CALL_WHOLE;
	while (reading == MODEL_TOOL_CALL_WHOLE && !state->is_closed &&
	       !*sink->is_finished) {
		reading = synthetic_call_read(block, &state->read, &name,
					      &arguments, is_last);
		is_short = is_short || arguments.is_short;
		state->is_closed = reading == MODEL_TOOL_CALLS_CLOSED;
		if (reading == MODEL_TOOL_CALL_WHOLE) {
			state->call_count++;
			sink->call(sink->context, name, &arguments);
		}
	}
	if (is_last && !state->is_closed && state->call_count != 0 &&
	    state->read < block->count && !*sink->is_finished) {
		sink->text(sink->context, block->bytes + state->read,
			   block->count - state->read, 0);
		state->read = block->count;
	}
	byte_buffer_free(&arguments);
	return is_short;
}

static void
synthetic_block_repairs(const struct byte_buffer *block,
			const struct byte_buffer *names, bool is_limited,
			uint32_t repairs[MODEL_PROMPT_MOST_REPAIR_KINDS])
{
	(void)block;
	(void)names;
	(void)is_limited;
	(void)repairs;
}

static const struct model_tool_calls synthetic_tool_calls = {
	.reference_begin = TEST_SYNTHETIC_CALLS_BEGIN,
	.reference_begin_bytes = sizeof(TEST_SYNTHETIC_CALLS_BEGIN) - 1u,
	.held_tail_bytes = CALLS_HEAD_MOST_BYTES,
	.head_most_bytes = CALLS_HEAD_MOST_BYTES,
	.reference_call_end = CALL_END_UNREAD,
	.repair_names = repair_names,
	.repair_count = SYNTHETIC_REPAIRS,
	.repair_stray = SYNTHETIC_REPAIR_STRAY,
	.repair_as_text = SYNTHETIC_REPAIR_AS_TEXT,
	.opening_found = synthetic_opening_found,
	.text_end = synthetic_text_end,
	.call_read = synthetic_call_read,
	.block_read = synthetic_block_read,
	.block_repairs = synthetic_block_repairs,
};

const struct model_prompt_format test_synthetic_prompt_format = {
	.name = TEST_SYNTHETIC_FORMAT_NAME,
	.effort_lowest = LOW_EFFORT,
	.effort_highest = MODEL_PROMPT_MOST_EFFORT,
	.effort_default = TEST_SYNTHETIC_DEFAULT_EFFORT,
	.effort_of_level = { [MODEL_PROMPT_EFFORT_NONE] = 0,
			     [MODEL_PROMPT_EFFORT_OFF] = 0,
			     [MODEL_PROMPT_EFFORT_MINIMAL] = LOW_EFFORT,
			     [MODEL_PROMPT_EFFORT_LOW] = LOW_EFFORT,
			     [MODEL_PROMPT_EFFORT_MEDIUM] =
				     TEST_SYNTHETIC_DEFAULT_EFFORT,
			     [MODEL_PROMPT_EFFORT_HIGH] =
				     TEST_SYNTHETIC_DEFAULT_EFFORT,
			     [MODEL_PROMPT_EFFORT_XHIGH] =
				     TEST_SYNTHETIC_DEFAULT_EFFORT,
			     [MODEL_PROMPT_EFFORT_MAX] =
				     MODEL_PROMPT_MOST_EFFORT },
	.reasoning_end = REASONING_END,
	.reasoning_end_bytes = sizeof(REASONING_END) - 1u,
	.render_spans = synthetic_render_spans,
	.calls = &synthetic_tool_calls,
};
