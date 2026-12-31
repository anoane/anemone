/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Validate the protocol before normalizing into the existing trusted Chat template. */
#include "server_messages.h"
#include "model_names.h"
#include <math.h>
#include <stdio.h>
#include "models/model_prompt.h"
#include "engine/runtime/scheduler/front_end_seam.h"
#include <stdlib.h>
#include <string.h>
#define SCRATCH_FACTOR 4u
#define SCRATCH_SLACK 4096u
#define ESCAPE_FACTOR 6u
#define QUOTE_BYTES 2u
#define NUMBER_BYTES 64u
#define DECIMAL_BASE 10
#define MIN_THINKING_BUDGET 1024u
#define ADAPTIVE_DIVISOR 4u
#define ADAPTIVE_HIGH_SHARE 3u
#define CACHE_CONTROL "cache_control"
struct reader {
	struct json_scratch scratch;
	struct byte_buffer *body;
	struct chat_refusal *refusal;
	struct json_value pending[MESSAGES_MOST_TOOLS];
	uint32_t pending_count;
	bool has_message, has_user;
	uint32_t effort, budget, adaptive_share;
	struct json_value
		later_effort; /* the last one a system message among the messages names */
	const struct model_prompt_format *format;
};
/* output_config.effort's words, the levels of the format's effort_of_level[] they name */
static const char *const effort_words[MODEL_PROMPT_EFFORT_LEVELS] = {
	[MODEL_PROMPT_EFFORT_LOW] = "low",
	[MODEL_PROMPT_EFFORT_MEDIUM] = "medium",
	[MODEL_PROMPT_EFFORT_HIGH] = "high",
	[MODEL_PROMPT_EFFORT_XHIGH] = "xhigh",
	[MODEL_PROMPT_EFFORT_MAX] = "max"
};
static bool kind(struct json_value value, char opening)
{
	return value.text != NULL && value.text[value.begin] == opening;
}
static bool word(struct reader *reader, struct json_value value,
		 const char *text)
{
	const size_t saved = reader->scratch.used;
	const bool equal = json_string_is(&reader->scratch, value, text);
	reader->scratch.used = saved;
	return equal;
}
/* The number of the model's name a body gives (model_names.h), MESSAGES_MODEL among them. */
static uint32_t name_number_of(struct reader *reader, struct json_value model,
			       const char *model_name,
			       const char *model_aliases)
{
	if (!kind(model, '"'))
		return MODEL_NAME_UNKNOWN;
	if (word(reader, model, MESSAGES_MODEL))
		return MODEL_NAME_MESSAGES;
	const size_t saved = reader->scratch.used;
	const uint32_t number =
		model_name_number(model_name, model_aliases,
				  json_unescape(&reader->scratch, model));
	reader->scratch.used = saved;
	return number;
}
static struct json_value member(struct reader *reader, struct json_value object,
				const char *name)
{
	struct json_value key = { 0 }, value = { 0 };
	for (size_t cursor = object.begin;
	     kind(object, '{') && json_next(object, &cursor, &key, &value);) {
		if (word(reader, key, name))
			return value;
	}
	return (struct json_value){ 0 };
}
static void refuse(struct reader *reader, const char *message)
{
	if (reader->refusal->status == 0)
		*reader->refusal =
			(struct chat_refusal){ .status = HTTP_BAD_REQUEST,
					       .message = message };
}
/* A field this server does not take, named, in the words of Anthropic's API: a client that can do without the field
 * reads them and asks again. */
static void refuse_field(struct reader *reader, struct json_value key)
{
	const bool is_first = reader->refusal->status == 0;
	refuse(reader, "Extra inputs are not permitted");
	if (is_first) {
		reader->refusal->member_begin = key.begin;
		reader->refusal->member_end = key.end;
	}
}
/* cache_control is a hint wherever it appears and is ignored: cache lifetime is server managed */
static void fields(struct reader *reader, struct json_value object,
		   const char *allowed)
{
	if (!kind(object, '{')) {
		refuse(reader, "expected an object");
		return;
	}
	struct json_value key = { 0 }, value = { 0 };
	for (size_t cursor = object.begin;
	     json_next(object, &cursor, &key, &value);) {
		const size_t saved = reader->scratch.used;
		const struct json_bytes name =
			json_unescape(&reader->scratch, key);
		bool found = name.count == strlen(CACHE_CONTROL) &&
			     memcmp(name.data, CACHE_CONTROL, name.count) == 0;
		for (const char *begin = allowed; *begin != '\0';) {
			const char *end = strchr(begin, '|');
			end = end != NULL ? end : begin + strlen(begin);
			found = found ||
				(name.count != 0 &&
				 (size_t)(end - begin) == name.count &&
				 memcmp(begin, name.data, name.count) == 0);
			begin = *end != '\0' ? end + 1 : end;
		}
		reader->scratch.used = saved;
		if (!found)
			refuse_field(reader, key);
	}
}

static void text(struct reader *reader, struct byte_buffer *target,
		 const char *value)
{
	const size_t count = strlen(value);
	if (target->count > CHAT_MOST_BODY_BYTES ||
	    count > CHAT_MOST_BODY_BYTES - target->count) {
		reader->refusal->status = HTTP_CONTENT_TOO_LARGE;
		return;
	}
	byte_buffer_write(target, value, count);
}
static void raw(struct reader *reader, struct byte_buffer *target,
		struct json_value value)
{
	if (value.text != NULL) {
		const size_t count = value.end - value.begin;
		if (target->count > CHAT_MOST_BODY_BYTES ||
		    count > CHAT_MOST_BODY_BYTES - target->count) {
			reader->refusal->status = HTTP_CONTENT_TOO_LARGE;
			return;
		}
		byte_buffer_write(target, value.text + value.begin, count);
	}
}
static void string(struct reader *reader, struct byte_buffer *target,
		   const char *bytes, size_t count)
{
	struct json_writer measured = { 0 };
	json_write_string(&measured, (struct json_bytes){ bytes, count });
	const size_t bound = measured.length;
	if (target->count > CHAT_MOST_BODY_BYTES ||
	    bound > CHAT_MOST_BODY_BYTES - target->count) {
		reader->refusal->status = HTTP_CONTENT_TOO_LARGE;
		return;
	}
	char *const room = byte_buffer_room(target, bound);
	if (room == NULL) {
		target->is_short = true;
		return;
	}
	struct json_writer writer = { room, bound, 0 };
	json_write_string(&writer, (struct json_bytes){ bytes, count });
	target->count += writer.length;
}
static bool name_valid(struct reader *reader, struct json_value value,
		       bool tool_name)
{
	if (!kind(value, '"'))
		return false;
	const size_t saved = reader->scratch.used;
	const struct json_bytes bytes = json_unescape(&reader->scratch, value);
	bool valid = bytes.count > 0 &&
		     bytes.count <= (tool_name ? MESSAGES_NAME_BYTES :
						 MESSAGES_ID_BYTES);
	for (size_t index = 0; index < bytes.count; index++) {
		const char byte = bytes.data[index];
		valid = valid && ((byte >= 'a' && byte <= 'z') ||
				  (byte >= 'A' && byte <= 'Z') ||
				  (byte >= '0' && byte <= '9') || byte == '_' ||
				  byte == '-');
	}
	reader->scratch.used = saved;
	return valid;
}
static bool equal(struct reader *reader, struct json_value first,
		  struct json_value second)
{
	const size_t saved = reader->scratch.used;
	const struct json_bytes left = json_unescape(&reader->scratch, first),
				right = json_unescape(&reader->scratch, second);
	const bool matches = left.count != 0 && left.count == right.count &&
			     memcmp(left.data, right.data, left.count) == 0;
	reader->scratch.used = saved;
	return matches;
}
static void append_string(struct reader *reader, struct byte_buffer *target,
			  struct json_value value)
{
	if (!kind(value, '"')) {
		refuse(reader, "text must be a string");
		return;
	}
	const size_t saved = reader->scratch.used;
	const struct json_bytes bytes = json_unescape(&reader->scratch, value);
	if (bytes.count != 0)
		byte_buffer_write(target, bytes.data, bytes.count);
	reader->scratch.used = saved;
}
/* Present, and not null. */
static bool given(struct json_value value)
{
	return value.text != NULL && !kind(value, 'n');
}
static bool empty_array(struct json_value value)
{
	struct json_value element = { 0 };
	size_t cursor = value.begin;
	return kind(value, '[') && !json_next(value, &cursor, NULL, &element);
}

static void plain_content(struct reader *reader, struct byte_buffer *target,
			  struct json_value content)
{
	if (kind(content, '"')) {
		append_string(reader, target, content);
		return;
	}
	if (!kind(content, '[')) {
		refuse(reader,
		       "content must be a string or nonempty text-block array");
		return;
	}
	struct json_value block = { 0 };
	uint32_t count = 0;
	for (size_t cursor = content.begin;
	     json_next(content, &cursor, NULL, &block);) {
		fields(reader, block, "type|text|citations");
		const struct json_value citations =
			member(reader, block, "citations");
		if (citations.text != NULL && !kind(citations, 'n') &&
		    !empty_array(citations))
			refuse(reader, "citations are unsupported");
		count++;
		if (!word(reader, member(reader, block, "type"), "text") ||
		    count > CHAT_MOST_MESSAGES)
			refuse(reader,
			       "only bounded text blocks are supported here");
		append_string(reader, target, member(reader, block, "text"));
	}
	if (count == 0)
		refuse(reader, "content arrays must be nonempty");
}
static void start_message(struct reader *reader)
{
	text(reader, reader->body, reader->has_message ? "," : "");
	reader->has_message = true;
}
/* Keep the text-only normalization byte-for-byte. A mixed turn uses the Chat array, omitting
 * tool results which already have their own messages. Text and image sources retain wire order. */
static bool mixed_content(struct reader *reader, struct json_value content,
			  bool error)
{
	struct json_value block = { 0 };
	bool images = false;
	uint32_t blocks = 0;
	for (size_t cursor = content.begin;
	     kind(content, '[') && json_next(content, &cursor, NULL, &block);) {
		if (++blocks > CHAT_MOST_MESSAGES) {
			refuse(reader, "too many content blocks");
			return true;
		}
		if (word(reader, member(reader, block, "type"), "image"))
			images = true;
	}
	if (!images)
		return false;
	text(reader, reader->body, "[");
	if (error)
		text(reader, reader->body,
		     "{\"type\":\"text\",\"text\":\"Error: \"}");
	bool comma = error;
	for (size_t cursor = content.begin;
	     json_next(content, &cursor, NULL, &block);) {
		const struct json_value type = member(reader, block, "type");
		if (word(reader, type, "tool_result") &&
		    reader->pending_count == 0)
			continue;
		if (word(reader, type, "image"))
			fields(reader, block, "type|source");
		else if (word(reader, type, "text")) {
			fields(reader, block, "type|text|citations");
			const struct json_value citations =
				member(reader, block, "citations");
			if (!kind(member(reader, block, "text"), '"') ||
			    (citations.text != NULL && !kind(citations, 'n') &&
			     !empty_array(citations)))
				refuse(reader,
				       "expected a text block without citations");
		} else {
			refuse(reader, "expected text and image blocks");
			return true;
		}
		if (comma)
			text(reader, reader->body, ",");
		raw(reader, reader->body, block);
		comma = true;
	}
	text(reader, reader->body, "]");
	return true;
}
static void tool_result(struct reader *reader, struct json_value block)
{
	fields(reader, block, "type|tool_use_id|content|is_error");
	const struct json_value id = member(reader, block, "tool_use_id"),
				error = member(reader, block, "is_error");
	uint32_t match = reader->pending_count;
	for (uint32_t index = 0; kind(id, '"') && index < reader->pending_count;
	     index++)
		if (reader->pending[index].text != NULL &&
		    equal(reader, id, reader->pending[index]))
			match = index;
	if (match == reader->pending_count) {
		refuse(reader, "orphan or duplicate tool_result");
		return;
	}
	reader->pending[match].text = NULL;
	if (error.text != NULL && !kind(error, 't') && !kind(error, 'f'))
		refuse(reader, "is_error must be boolean");
	struct byte_buffer result = { 0 };
	if (kind(error, 't'))
		text(reader, &result, "Error: ");
	const struct json_value content = member(reader, block, "content");

	start_message(reader);
	text(reader, reader->body, "{\"role\":\"tool\",\"tool_call_id\":");
	raw(reader, reader->body, id);
	text(reader, reader->body, ",\"content\":");
	if (!mixed_content(reader, content, kind(error, 't'))) {
		if (content.text != NULL)
			plain_content(reader, &result, content);
		string(reader, reader->body, result.bytes, result.count);
	}
	text(reader, reader->body, "}");
	reader->body->is_short = reader->body->is_short || result.is_short;
	byte_buffer_free(&result);
}
static void message(struct reader *reader, struct json_value item,
		    bool *assistant_out)
{
	fields(reader, item, "role|content");
	const struct json_value role = member(reader, item, "role"),
				content = member(reader, item, "content");
	const bool assistant = word(reader, role, "assistant");
	if (!assistant && !word(reader, role, "user"))
		refuse(reader,
		       "message role must be user, assistant or system");
	reader->has_user = reader->has_user || !assistant;
	if (assistant && (!reader->has_user || reader->pending_count != 0))
		refuse(reader,
		       "history must begin with user and resolve pending tools immediately");
	struct byte_buffer flattened = { 0 }, calls = { 0 }, reasoning = { 0 };
	struct json_value signature = { 0 };
	bool has_thinking = false;
	uint32_t blocks = 0, results = 0, call_count = 0;
	bool has_text = false;
	if (kind(content, '"')) {
		append_string(reader, &flattened, content);
		has_text = true;
	} else if (kind(content, '[')) {
		struct json_value block = { 0 };
		for (size_t cursor = content.begin;
		     json_next(content, &cursor, NULL, &block);) {
			blocks++;
			if (blocks > CHAT_MOST_MESSAGES) {
				refuse(reader, "too many content blocks");
				break;
			}
			const struct json_value type =
				member(reader, block, "type");
			if (word(reader, type, "text")) {
				fields(reader, block, "type|text|citations");
				const struct json_value citations =
					member(reader, block, "citations");
				if (citations.text != NULL &&
				    !kind(citations, 'n') &&
				    !empty_array(citations))
					refuse(reader,
					       "citations are unsupported");
				/* every text block, wherever it lies among the calls, joins the turn's
				 * text, ahead of them, as Chat carries the answer */
				append_string(reader, &flattened,
					      member(reader, block, "text"));
				has_text = true;
			} else if (!assistant && word(reader, type, "image")) {
				has_text = true;
			} else if (assistant &&
				   word(reader, type, "thinking")) {
				fields(reader, block,
				       "type|thinking|signature");
				if (has_text || call_count != 0)
					refuse(reader,
					       "thinking must precede text and tool_use");
				append_string(reader, &reasoning,
					      member(reader, block,
						     "thinking"));
				signature = member(reader, block, "signature");
				if (signature.text != NULL &&
				    !kind(signature, '"'))
					refuse(reader,
					       "thinking signature must be a string");
				has_thinking = true;
			} else if (!assistant &&
				   word(reader, type, "tool_result")) {
				if (has_text)
					refuse(reader,
					       "tool_result must precede user text");
				tool_result(reader, block);
				results++;
			} else if (assistant &&
				   word(reader, type, "tool_use")) {
				fields(reader, block,
				       "type|id|name|input|caller|toolset_name");
				const struct json_value caller = member(
								reader, block,
								"caller"),
							toolset = member(
								reader, block,
								"toolset_name");
				if ((caller.text != NULL &&
				     !kind(caller, 'n')) ||
				    (toolset.text != NULL &&
				     !kind(toolset, 'n')))
					refuse(reader,
					       "tool caller and toolset extensions are unsupported");
				const struct json_value
					id = member(reader, block, "id"),
					name = member(reader, block, "name"),
					input = member(reader, block, "input");
				if (!name_valid(reader, id, false) ||
				    !name_valid(reader, name, true) ||
				    !kind(input, '{') ||
				    call_count >= MESSAGES_MOST_TOOLS) {
					refuse(reader,
					       "tool_use requires a supported ID/name and object input");
					continue;
				}
				for (uint32_t index = 0; index < call_count;
				     index++)
					if (equal(reader, id,
						  reader->pending[index]))
						refuse(reader,
						       "duplicate tool_use ID");
				reader->pending[call_count] = id;
				text(reader, &calls,
				     call_count == 0 ? "" : ",");
				call_count++;
				text(reader, &calls, "{\"id\":");
				raw(reader, &calls, id);
				text(reader, &calls,
				     ",\"type\":\"function\",\"function\":{\"name\":");
				raw(reader, &calls, name);
				text(reader, &calls, ",\"arguments\":");
				string(reader, &calls, input.text + input.begin,
				       input.end - input.begin);
				text(reader, &calls, "}}");
			} else
				refuse(reader,
				       "unsupported content block or role");
		}
		if (blocks == 0)
			refuse(reader, "content arrays must be nonempty");
	} else
		refuse(reader, "content is required");
	if (!assistant) {
		for (uint32_t index = 0; index < reader->pending_count; index++)
			if (reader->pending[index].text != NULL)
				refuse(reader, "missing immediate tool_result");
	}
	reader->pending_count = assistant ? call_count : 0;
	if (assistant || has_text || results == 0) {
		start_message(reader);
		text(reader, reader->body,
		     assistant ? "{\"role\":\"assistant\",\"content\":" :
				 "{\"role\":\"user\",\"content\":");
		if (assistant || !mixed_content(reader, content, false))
			string(reader, reader->body, flattened.bytes,
			       flattened.count);
		if (has_thinking) {
			text(reader, reader->body, ",\"reasoning_content\":");
			string(reader, reader->body, reasoning.bytes,
			       reasoning.count);
			if (signature.text != NULL) {
				text(reader, reader->body, ",\"name\":");
				raw(reader, reader->body, signature);
			}
		}
		if (call_count != 0) {
			text(reader, reader->body, ",\"tool_calls\":[");
			byte_buffer_write(reader->body, calls.bytes,
					  calls.count);
			text(reader, reader->body, "]");
		}
		text(reader, reader->body, "}");
	}
	reader->body->is_short = reader->body->is_short || flattened.is_short ||
				 calls.is_short || reasoning.is_short;
	byte_buffer_free(&flattened);
	byte_buffer_free(&calls);
	byte_buffer_free(&reasoning);
	*assistant_out = assistant;
}
/* An instruction among the messages, at its place, which the prompt format has a mark for; an effort it names holds
 * from there on, so the last one is the answer's. Whether it says anything: an entry may name an effort alone. */
static bool system_message(struct reader *reader, struct json_value item)
{
	fields(reader, item, "role|content|output_config");
	const struct json_value content = member(reader, item, "content"),
				settings =
					member(reader, item, "output_config");
	if (reader->pending_count != 0)
		refuse(reader, "tool results precede a system message");
	if (given(settings)) {
		fields(reader, settings, "effort");
		reader->later_effort = member(reader, settings, "effort");
		if (!given(content) || empty_array(content) ||
		    word(reader, content, ""))
			return false;
	}
	struct byte_buffer flattened = { 0 };
	plain_content(reader, &flattened, content);
	start_message(reader);
	text(reader, reader->body, "{\"role\":\"system\",\"content\":");
	string(reader, reader->body, flattened.bytes, flattened.count);
	text(reader, reader->body, "}");
	reader->body->is_short = reader->body->is_short || flattened.is_short;
	byte_buffer_free(&flattened);
	return true;
}
static void tools(struct reader *reader, struct json_value array)
{
	if (!kind(array, '[')) {
		refuse(reader, "tools must be an array");
		return;
	}
	text(reader, reader->body, ",\"tools\":[");
	struct json_value tool = { 0 }, names[MESSAGES_MOST_TOOLS];
	uint32_t count = 0;
	for (size_t cursor = array.begin;
	     json_next(array, &cursor, NULL, &tool);) {
		fields(reader, tool,
		       "name|description|input_schema|strict|type|eager_input_streaming");
		const struct json_value name = member(reader, tool, "name"),
					description = member(reader, tool,
							     "description"),
					schema = member(reader, tool,
							"input_schema"),
					strict = member(reader, tool, "strict"),
					type = member(reader, tool, "type");
		if (given(type) && !word(reader, type, "custom"))
			refuse(reader,
			       "only custom tools are supported, no hosted ones");
		count++;
		if (count > MESSAGES_MOST_TOOLS) {
			refuse(reader, "too many tools");
			break;
		}
		if (!name_valid(reader, name, true) || !kind(schema, '{') ||
		    !word(reader, member(reader, schema, "type"), "object") ||
		    (description.text != NULL && !kind(description, '"')) ||
		    (strict.text != NULL && !kind(strict, 'f') &&
		     !kind(strict, 't')))
			refuse(reader,
			       "tools require supported names and object schemas");
		for (uint32_t index = 0; index + 1 < count; index++)
			if (kind(name, '"') && kind(names[index], '"') &&
			    equal(reader, name, names[index]))
				refuse(reader, "duplicate tool name");
		names[count - 1] = name;
		text(reader, reader->body, count == 1 ? "" : ",");
		text(reader, reader->body,
		     "{\"type\":\"function\",\"function\":{\"name\":");
		raw(reader, reader->body, name);
		text(reader, reader->body, ",\"parameters\":");
		raw(reader, reader->body, schema);
		if (description.text != NULL) {
			text(reader, reader->body, ",\"description\":");
			raw(reader, reader->body, description);
		}
		text(reader, reader->body,
		     kind(strict, 't') ? ",\"strict\":true}}" : "}}");
	}
	text(reader, reader->body, "]");
}
/* auto, none, any, or one tool by its name; with disable_parallel_tool_use, at most one call. */
static void tool_choice(struct reader *reader, struct json_value choice)
{
	struct byte_buffer *const body = reader->body;
	fields(reader, choice, "type|name|disable_parallel_tool_use");
	const struct json_value type = member(reader, choice, "type"),
				name = member(reader, choice, "name"),
				single = member(reader, choice,
						"disable_parallel_tool_use");
	const bool is_tool = word(reader, type, "tool"),
		   is_any = word(reader, type, "any");
	if ((!is_tool && !is_any && !word(reader, type, "auto") &&
	     !word(reader, type, "none")) ||
	    is_tool != kind(name, '"') ||
	    (given(single) && !kind(single, 't') && !kind(single, 'f')))
		refuse(reader,
		       "tool_choice is auto, none, any, or tool with its name");
	text(reader, body, ",\"tool_choice\":");
	if (is_tool) {
		text(reader, body, "{\"type\":\"function\",\"name\":");
		raw(reader, body, name);
		text(reader, body, "}");
	} else if (is_any) {
		text(reader, body, "\"required\"");
	} else {
		raw(reader, body, type);
	}
	if (kind(single, 't'))
		text(reader, body, ",\"parallel_tool_calls\":false");
}
static bool number_in(struct json_value value, double minimum, double maximum,
		      bool integer)
{
	char digits[NUMBER_BYTES] = { 0 };
	const size_t count = value.end - value.begin;
	if (value.text == NULL || count == 0 || count >= sizeof(digits))
		return false;
	memcpy(digits, value.text + value.begin, count);
	char *end = NULL;
	const double number = strtod(digits, &end);
	return end == digits + count && isfinite(number) && number >= minimum &&
	       number <= maximum &&
	       (!integer || strspn(digits, "0123456789") == count);
}
static uint32_t integer_value(struct json_value value)
{
	char digits[NUMBER_BYTES] = { 0 };
	const size_t count = value.end - value.begin;
	if (value.text == NULL || count >= sizeof(digits))
		return 0;
	memcpy(digits, value.text + value.begin, count);
	return (uint32_t)strtoul(digits, NULL, DECIMAL_BASE);
}
static void thinking_settings(struct reader *reader, struct json_value thinking,
			      struct json_value output, uint32_t maximum)
{
	/* None named: the format's default effort */
	uint32_t level = MODEL_PROMPT_EFFORT_LEVELS;
	const struct json_value value =
		given(reader->later_effort) ? reader->later_effort :
		output.text != NULL	    ? member(reader, output, "effort") :
					      (struct json_value){ 0 };
	if (given(value)) {
		for (uint32_t index = MODEL_PROMPT_EFFORT_LOW;
		     level == MODEL_PROMPT_EFFORT_LEVELS &&
		     index < MODEL_PROMPT_EFFORT_LEVELS;
		     index++)
			level = word(reader, value, effort_words[index]) ?
					index :
					level;
		if (level == MODEL_PROMPT_EFFORT_LEVELS)
			refuse(reader, "unsupported output_config.effort");
	}
	const uint32_t effort = level < MODEL_PROMPT_EFFORT_LEVELS ?
					reader->format->effort_of_level[level] :
					reader->format->effort_default;
	/* an effort without thinking has nothing to steer here */
	if (thinking.text == NULL)
		return;
	if (given(member(reader, thinking, "display")) &&
	    !word(reader, member(reader, thinking, "display"), "summarized") &&
	    !word(reader, member(reader, thinking, "display"), "omitted"))
		refuse(reader, "thinking.display is summarized or omitted");
	const struct json_value type = member(reader, thinking, "type");
	if (word(reader, type, "disabled")) {
		fields(reader, thinking, "type|display");
	} else if (word(reader, type, "enabled")) {
		fields(reader, thinking, "type|budget_tokens|display");
		const struct json_value budget =
			member(reader, thinking, "budget_tokens");
		if (!number_in(budget, MIN_THINKING_BUDGET, UINT32_MAX, true) ||
		    integer_value(budget) >= maximum)
			refuse(reader,
			       "enabled thinking budget must be at least 1024 and below max_tokens");
		reader->budget = integer_value(budget);
		reader->effort = effort;
	} else if (word(reader, type, "adaptive")) {
		fields(reader, thinking, "type|display");
		if (maximum < ADAPTIVE_DIVISOR)
			refuse(reader,
			       "adaptive thinking needs at least four output tokens");
		const uint32_t share =
			level == MODEL_PROMPT_EFFORT_LOW ? 1u :
			level == MODEL_PROMPT_EFFORT_MAX ? ADAPTIVE_DIVISOR :
							   ADAPTIVE_HIGH_SHARE;
		reader->adaptive_share = share;
		reader->effort = effort;
	} else
		refuse(reader,
		       "thinking.type must be enabled, adaptive or disabled");
	if (reader->effort != 0) {
		char digits[NUMBER_BYTES];
		const int count = snprintf(digits, sizeof(digits),
					   ",\"reasoning_effort\":%u",
					   reader->effort);
		if (count > 0 && (size_t)count < sizeof(digits))
			byte_buffer_write(reader->body, digits, (size_t)count);
		else
			reader->body->is_short = true;
	}
}

/* output_config: the effort (thinking_settings) and a JSON schema for the answer, Chat's response_format. */
static void output_settings(struct reader *reader, struct json_value output)
{
	if (output.text == NULL)
		return;
	fields(reader, output, "effort|format");
	const struct json_value format = member(reader, output, "format");
	if (!given(format))
		return;
	fields(reader, format, "type|schema");
	const struct json_value schema = member(reader, format, "schema");
	if (!word(reader, member(reader, format, "type"), "json_schema") ||
	    !kind(schema, '{')) {
		refuse(reader,
		       "output_config.format is json_schema with a schema object");
		return;
	}
	text(reader, reader->body,
	     ",\"response_format\":{\"type\":\"json_schema\",\"json_schema\":"
	     "{\"name\":\"answer\",\"schema\":");
	raw(reader, reader->body, schema);
	text(reader, reader->body, "}}");
}

uint32_t server_messages_read(const char *body, size_t count,
			      const char *model_name, const char *model_aliases,
			      bool legacy_sampling,
			      const struct chat_request *defaults,
			      struct chat_request *request,
			      struct byte_buffer *converted,
			      struct json_scratch *workspace,
			      struct chat_refusal *refusal)
{
	if (body == NULL || model_name == NULL || defaults == NULL ||
	    defaults->format == NULL || request == NULL || converted == NULL ||
	    refusal == NULL)
		return HTTP_SERVER_ERROR;
	if (workspace == NULL || workspace->bytes == NULL)
		return HTTP_SERVER_ERROR;
	*refusal = (struct chat_refusal){ 0 };
	if (count > CHAT_MOST_BODY_BYTES) {
		refusal->status = HTTP_CONTENT_TOO_LARGE;
		return refusal->status;
	}
	struct reader reader = { .body = converted,
				 .refusal = refusal,
				 .format = defaults->format };
	reader.scratch =
		(struct json_scratch){ .bytes = workspace->bytes,
				       .capacity = workspace->capacity };
	struct json_value document = { 0 };
	uint32_t name_number = MODEL_NAME_UNKNOWN;
	const enum json_document parsed =
		json_read_document(body, count, &document);
	bool valid = parsed == JSON_DOCUMENT_VALID && kind(document, '{');
	if (valid) {
		const bool repeated =
			json_has_repeated_key(&reader.scratch, document);
		valid = !repeated && !reader.scratch.is_short &&
			!json_has_unquoted(document, "NI");
	}
	if (!valid)
		refuse(&reader,
		       "expected finite UTF-8 JSON without duplicate keys");
	if (refusal->status == 0) {
		fields(&reader, document,
		       "model|max_tokens|messages|system|tools|tool_choice|stream|temperature|top_p|top_k|"
		       "stop_sequences|thinking|output_config|metadata|context_management");
		/* metadata's identity is the cache namespace's (server_cache.c); context_management asks to leave out
		 * older blocks, which the whole context kept here never needs */
		const struct json_value metadata = member(&reader, document,
							  "metadata"),
					edits = member(&reader, document,
						       "context_management");
		if ((given(metadata) && !kind(metadata, '{')) ||
		    (given(edits) && !kind(edits, '{')))
			refuse(&reader,
			       "metadata and context_management are objects");
		const struct json_value model = member(&reader, document,
						       "model"),
					limit = member(&reader, document,
						       "max_tokens"),
					messages = member(&reader, document,
							  "messages");
		name_number = name_number_of(&reader, model, model_name,
					     model_aliases);
		if (!kind(model, '"'))
			refuse(&reader, "model is required");
		else if (name_number == MODEL_NAME_UNKNOWN)
			*refusal = (struct chat_refusal){
				.status = HTTP_NOT_FOUND,
				.message =
					"no such model: /v1/models lists this server's"
			};
		if (!number_in(limit, 1, UINT32_MAX, true) ||
		    !kind(messages, '['))
			refuse(&reader,
			       "positive integer max_tokens and messages array are required");
		text(&reader, converted,
		     "{\"model\":\"anemone\",\"messages\":[");
		const struct json_value system =
			member(&reader, document, "system");
		if (system.text != NULL) {
			struct byte_buffer flattened = { 0 };
			plain_content(&reader, &flattened, system);
			start_message(&reader);
			text(&reader, converted,
			     "{\"role\":\"system\",\"content\":");
			string(&reader, converted, flattened.bytes,
			       flattened.count);
			text(&reader, converted, "}");
			converted->is_short = converted->is_short ||
					      flattened.is_short;
			byte_buffer_free(&flattened);
		}
		struct json_value item = { 0 };
		uint32_t message_count = 0;
		bool assistant = false;
		for (size_t cursor = messages.begin;
		     refusal->status == 0 &&
		     json_next(messages, &cursor, NULL, &item);) {
			if (++message_count > CHAT_MOST_MESSAGES)
				refuse(&reader, "too many messages");
			if (word(&reader, member(&reader, item, "role"),
				 "system"))
				assistant = !system_message(&reader, item) &&
					    assistant;
			else
				message(&reader, item, &assistant);
		}
		if (!reader.has_user || assistant)
			refuse(&reader,
			       "messages must begin with user and end with user or system");
		text(&reader, converted, "]");
		const struct json_value declared = member(&reader, document,
							  "tools"),
					choice = member(&reader, document,
							"tool_choice"),
					thinking = member(&reader, document,
							  "thinking");
		if (declared.text != NULL)
			tools(&reader, declared);
		if (choice.text != NULL)
			tool_choice(&reader, choice);
		const struct json_value output =
			member(&reader, document, "output_config");
		output_settings(&reader, output);
		thinking_settings(&reader, thinking, output,
				  integer_value(limit));

		struct json_value key = { 0 }, value = { 0 };
		for (size_t cursor = document.begin;
		     json_next(document, &cursor, &key, &value);) {
			const bool temperature =
					   word(&reader, key, "temperature"),
				   top_p = word(&reader, key, "top_p"),
				   top_k = word(&reader, key, "top_k");
			if (temperature || top_p || top_k) {
				if (!legacy_sampling ||
				    !(top_k ? number_in(value, 0,
							PROGRAM_MOST_VOCABULARY,
							true) :
					      number_in(value, 0, 1, false)) ||
				    (top_p && number_in(value, 0, 0, false)))
					refuse(&reader,
					       "sampling controls require version 2023-06-01 and supported ranges");
			}
			if (temperature || top_p || top_k ||
			    word(&reader, key, "max_tokens") ||
			    word(&reader, key, "stream") ||
			    word(&reader, key, "stop_sequences")) {
				if ((word(&reader, key, "stream") &&
				     !kind(value, 't') && !kind(value, 'f')) ||
				    (word(&reader, key, "stop_sequences") &&
				     !kind(value, '[')))
					refuse(&reader,
					       "invalid stream or stop_sequences type");
				text(&reader, converted, ",");
				if (word(&reader, key, "stop_sequences"))
					text(&reader, converted, "\"stop\"");
				else
					raw(&reader, converted, key);
				text(&reader, converted, ":");
				raw(&reader, converted, value);
			}
		}
		text(&reader, converted, "}");
	}
	if (refusal->status == 0 && converted->count > CHAT_MOST_BODY_BYTES)
		refusal->status = HTTP_CONTENT_TOO_LARGE;
	if (refusal->status != HTTP_CONTENT_TOO_LARGE && converted->is_short)
		refusal->status = HTTP_SERVER_ERROR;
	if (refusal->status == 0) {
		struct chat_request local = *defaults;
		local.reasoning_effort = 0;
		local.temperature = local.top_p = 1.0f;
		const uint32_t status = chat_request_read(
			converted->bytes, converted->count, MESSAGES_MODEL,
			NULL, &local, request, refusal);
		if (status != 0) {
			refusal->status =
				refusal->status != 0 ? refusal->status : status;
			refusal->member_begin = refusal->member_end = 0;
		} else {
			request->is_messages = true;
			request->model_name_number = (uint8_t)name_number;
			request->thinking_budget = reader.budget;
			request->thinking_adaptive_share =
				reader.adaptive_share;
		}
	}
	if (reader.scratch.is_short && refusal->status != HTTP_SERVER_ERROR) {
		refusal->status = HTTP_BAD_REQUEST;
		refusal->message = "request exceeds normalization workspace";
	}
	const size_t measured = count * SCRATCH_FACTOR + SCRATCH_SLACK;
	explicit_bzero(reader.scratch.bytes,
		       measured < reader.scratch.capacity ?
			       measured :
			       reader.scratch.capacity);
	return refusal->status;
}
