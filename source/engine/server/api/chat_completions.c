/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * chat_completions.c: what a chat request asks for, and the bytes of every response. Contract: chat_completions.h.
 *
 * The body is checked whole first (json.h), then read member by member; strings are unescaped into scratch memory
 * of the body's size four times over and given back. A whole response's body is written behind room for its head,
 * which goes in front of it once its length is known. An answer holds back the bytes that a stop string, the end of
 * reasoning or an unfinished UTF-8 sequence may still change: after each token it looks for the first whole
 * delimiter in what it holds, else keeps the longest tail that begins one, and gives out the rest at once, a chunk
 * of a stream or raw text of a whole answer.
 */
#include "chat_completions.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>

#include "models/model_prompt.h"
#include "engine/input/image/request_images.h"
#include "common/hooks.h"
#include "common/json.h"
#include "model_names.h"
#include "engine/runtime/constraint/json_constraint.h"
#include "server_responses.h"
#include "server_messages.h"
#include "engine/runtime/scheduler/front_end_seam.h"

#define BAD_REQUEST HTTP_BAD_REQUEST
#define DIGITS "0123456789"
#define HEAD_ROOM 256u                              /* before a whole body: its head is put in front of it */
#define NUMBER_TEXT_CAPACITY 32u                    /* the longest number a member of ours can be */
#define DECIMAL_BASE 10
#define MOST_TEMPERATURE 2.0
#define REPLACEMENT "\xEF\xBF\xBD"                  /* U+FFFD */
#define REPLACEMENT_BYTES 3u
#define SCRATCH_BYTES_PER_BODY_BYTE 4u              /* the keys of every open object sorted, and strings unescaped */
#define SCRATCH_SLACK_BYTES 4096u
#define STREAM_HEAD "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n" \
                    "Connection: close\r\n\r\n"
#define NAMESPACE_SEPARATOR "::"
#define DOUBLE_QUOTE '"'
#define NAME_WORD "name"
#define TOOL_NAME_MOST_BYTES \
	1024u /* a declared name unescaped; a longer one is not kept, and unknown names are then not counted */
#define REQUEST_MOST_BYTES \
	1152u /* v0.0.14-beta's 1136 and the answer's schema: every connection and live record holds a request */
#define ANSWER_MOST_BYTES \
	10312u /* v0.0.5-alpha's 10304 and three reasons an answer fails for: every connection holds an answer */
_Static_assert(
	sizeof(struct chat_request) <= REQUEST_MOST_BYTES &&
		sizeof(struct chat_answer) <= ANSWER_MOST_BYTES,
	"a request or answer field grows every connection and live record");

static const struct { uint32_t status; const char *reason, *message;
} statuses[] = {
	{ HTTP_OK, "OK", "" },
	{ HTTP_BAD_REQUEST, "Bad Request",
	  "the request is not one this server reads" },
	{ HTTP_UNAUTHORIZED, "Unauthorized",
	  "a valid key is required: Authorization: Bearer <key>" },
	{ HTTP_FORBIDDEN, "Forbidden", "this user may not read statistics" },
	{ HTTP_NOT_FOUND, "Not Found",
	  "no such path: /health, /v1/models and /v1/chat/completions are served" },
	{ HTTP_METHOD_NOT_ALLOWED, "Method Not Allowed",
	  "the path is not served for this method" },
	{ HTTP_REQUEST_TIMEOUT, "Request Timeout",
	  "the request did not arrive in time" },
	{ HTTP_LENGTH_REQUIRED, "Length Required",
	  "a body is sent with a Content-Length" },
	{ HTTP_CONTENT_TOO_LARGE, "Content Too Large",
	  "the body is larger than this server takes" },
	{ HTTP_EXPECTATION_FAILED, "Expectation Failed",
	  "only Expect: 100-continue is taken" },
	{ HTTP_FIELDS_TOO_LARGE, "Request Header Fields Too Large",
	  "the request's head is larger than taken" },
	{ HTTP_SERVER_ERROR, "Internal Server Error",
	  "the server could not answer" },
	{ HTTP_NOT_IMPLEMENTED, "Not Implemented",
	  "Transfer-Encoding is not taken: send a Content-Length" },
	{ HTTP_UNAVAILABLE, "Service Unavailable",
	  "the queue of requests is full: retry later" },
	{ HTTP_VERSION_NOT_SUPPORTED, "HTTP Version Not Supported",
	  "only HTTP/1.1 and HTTP/1.0 are served" }
};

/* ---- the request ------------------------------------------------------------------------------------------- */

enum member {
	MEMBER_MODEL,
	MEMBER_MESSAGES,
	MEMBER_STREAM,
	MEMBER_STREAM_OPTIONS,
	MEMBER_MAX_TOKENS,
	MEMBER_MAX_COMPLETION_TOKENS,
	MEMBER_TEMPERATURE,
	MEMBER_TOP_P,
	MEMBER_TOP_K,
	MEMBER_SEED,
	MEMBER_STOP,
	MEMBER_N,
	MEMBER_REASONING_EFFORT,
	MEMBER_THINKING,
	MEMBER_TOOLS,
	MEMBER_TOOL_CHOICE,
	MEMBER_RESPONSE_FORMAT,
	MEMBER_STORE,
	MEMBER_PARALLEL_TOOL_CALLS,
	MEMBER_SERVICE_TIER,
	MEMBER_PROMPT_CACHE_RETENTION,
	MEMBER_USER,
	MEMBER_METADATA,
	MEMBER_PROMPT_CACHE_KEY,
	MEMBER_DRAFT_USAGE,
	MEMBER_CACHE_SALT,
	MEMBER_SAFETY_IDENTIFIER,
	MEMBER_SESSION_ID,
	MEMBER_CONVERSATION_ID,
	MEMBER_USER_ID,
	MEMBER_CACHE_CONTROL, /* ignored, as on parts, messages and tools */
	MEMBER_COUNT
};
static const char *const member_names[MEMBER_COUNT] = { "model",
							"messages",
							"stream",
							"stream_options",
							"max_tokens",
							"max_completion_tokens",
							"temperature",
							"top_p",
							"top_k",
							"seed",
							"stop",
							"n",
							"reasoning_effort",
							"thinking",
							"tools",
							"tool_choice",
							"response_format",
							"store",
							"parallel_tool_calls",
							"service_tier",
							"prompt_cache_retention",
							"user",
							"metadata",
							"prompt_cache_key",
							"anemone_draft_usage",
							"cache_salt",
							"safety_identifier",
							"session_id",
							"conversation_id",
							"user_id",
							"cache_control" };
static const char *const legacy_function_names[] = {"functions", "function_call"};
/* The API's level words, in enum model_prompt_effort_level's order: the format gives each its effort. */
static const char *const effort_names[] = {"none", "off", "minimal", "low", "medium", "high", "xhigh", "max"};
_Static_assert(sizeof(effort_names) / sizeof(effort_names[0]) ==
		       MODEL_PROMPT_EFFORT_LEVELS,
	       "a level word for each of the format's levels");
static const char *const draft_usage_names[] = {"compact", "none", "full"};
static const char *const unsupported_control_names[] = {
    "thinking_token_budget", "thinking_budget", "thinking_budget_tokens", "priority"};
enum { FORMAT_TEXT, FORMAT_JSON_OBJECT, FORMAT_JSON_SCHEMA, FORMAT_COUNT };
static const char *const format_names[FORMAT_COUNT] = { "text", "json_object",
							"json_schema" };
#define LEGACY_FUNCTIONS_REFUSED "the legacy functions API is not supported by this server: declare tools"

struct reading {
    struct json_scratch scratch;
    struct chat_request *request;
    struct chat_refusal *refusal;
    const char *model_aliases; /* model_names.h; NULL: none */
    bool declines_tools;                         /* tool_choice "none": the tools are not rendered */
    bool has_strict_tool;
    struct json_value tools_key, choice_key;
    struct json_value thinking_key;              /* mode resolved after effort, independent of JSON member order */
    bool enables_thinking, disables_thinking;
};

/* Refuses the request (the first refusal stays) for the member whose key is key. */
static void refuse(struct reading *reading, uint32_t status, const char *message, struct json_value key)
{
    if (reading->refusal->status == 0) {
	    *reading->refusal = (struct chat_refusal){ status, message, NULL,
						       key.begin, key.end };
    }
}

static uint32_t name_index(struct reading *reading, struct json_value key, const char *const *names, uint32_t count)
{
    uint32_t index = 0;
    while (index < count &&
	   !json_string_is(&reading->scratch, key, names[index])) {
	    index++;
    }
    return index;
}

/* Whether value is a number, an integer of digits alone when integer_out is not NULL; its value then. */
static bool number_of(struct json_value value, double *number_out, uint64_t *integer_out)
{
    char text[NUMBER_TEXT_CAPACITY] = {0};
    char *end = NULL;
    const size_t length = value.end - value.begin;
    if (length == 0 || length >= sizeof(text) || (value.text[value.begin] != '-' && (value.text[value.begin] < '0' ||
                                                                                     value.text[value.begin] > '9'))) {
        return false;
    }
    memcpy(text, value.text + value.begin, length);
    errno = 0;
    if (integer_out != NULL) {
        const unsigned long long integer = strspn(text, DIGITS) == length ? strtoull(text, &end, DECIMAL_BASE) : 0;
        *integer_out = integer;
        return end == text + length && errno == 0;
    }
    *number_out = strtod(text, &end);
    return end == text + length && errno == 0 && isfinite(*number_out);
}

static bool is_null(struct json_value value)
{
    return value.text[value.begin] == 'n';
}

/* Scan source objects without decoding images; all count and byte limits precede any image work. */
static void image_part_read(struct reading *reading, struct json_value key,
			    struct chat_image_source source)
{
	if (source.url_end == 0) {
		refuse(reading, BAD_REQUEST,
		       source.refusal != NULL ?
			       source.refusal :
			       "expected an image URL, or a base64 image source with its data",
		       key);
		if (reading->refusal->code == NULL)
			reading->refusal->code = CHAT_IMAGE_URL_INVALID;
		return;
	}
	const struct json_value url = { key.text, source.url_begin,
					source.url_end };
	if (reading->request->image_count == IMAGE_MAX_IMAGES) {
		refuse(reading, BAD_REQUEST,
		       "the request carries more than 256 images (IMAGE_MAX_IMAGES)",
		       key);
		if (reading->refusal->code == NULL) {
			reading->refusal->code = CHAT_IMAGE_COUNT_LIMIT;
		}
		return;
	}
	const size_t mark = reading->scratch.used;
	const struct json_bytes bytes = json_unescape(&reading->scratch, url);
	size_t decoded_bytes = 0;
	struct image_refusal refusal = { 0 };
	const uint32_t status = chat_image_source_decode(
		bytes.data, bytes.count, source.raw_base64, NULL, 0,
		&decoded_bytes, &refusal);
	reading->scratch.used = mark;
	if (status != 0) {
		refuse(reading,
		       refusal.internal ? HTTP_SERVER_ERROR : HTTP_BAD_REQUEST,
		       refusal.message, key);
		if (reading->refusal->code == NULL) {
			reading->refusal->code = refusal.code;
		}
	} else {
		reading->request->image_count++;
		if (!decoded_bytes)
			reading->request->remote_images = true;
	}
}

static void parts_read(struct reading *reading, struct json_value key, struct json_value parts, bool images_allowed)
{
    struct json_value part = {0}, part_key = {0}, value = {0};
    for (size_t cursor = parts.begin; reading->refusal->status == 0 &&
				      json_next(parts, &cursor, NULL, &part);) {
	    struct json_value type = { 0 };
	    struct chat_image_source source = { 0 };
	    if (part.text[part.begin] != '{') {
		    refuse(reading, BAD_REQUEST, "a content part is an object",
			   key);
		    return;
	    }
	    for (size_t inner = part.begin;
		 json_next(part, &inner, &part_key, &value);) {
		    /* cache_control and other hints are ignored: cache lifetime is server managed */
		    if (json_string_is(&reading->scratch, part_key, "type")) {
			    type = value;
		    }
	    }
	    if (chat_image_part_read(&reading->scratch, part, type, &source)) {
		    if (!images_allowed) {
			    refuse(reading, BAD_REQUEST,
				   "images are allowed only in user messages and tool results",
				   key);
			    if (reading->refusal->code == NULL) {
				    reading->refusal->code =
					    CHAT_IMAGE_ROLE_INVALID;
			    }
		    } else {
			    image_part_read(reading, key, source);
		    }
	    } else if (!json_string_is(&reading->scratch, type, "text") &&
		       !json_string_is(&reading->scratch, type, "input_text")) {
		    refuse(reading, BAD_REQUEST,
			   "expected a text or image content part", key);
	    }
    }
}

static void messages_read(struct reading *reading, struct json_value key, struct json_value messages)
{
    static const char *const known[] = {"role",	  "content",	  "reasoning_content", "name",
					    "tool_calls", "tool_call_id", "cache_control"};
    static const char *const roles[] = {"system", "developer", "user", "assistant", "tool"};
    struct json_value message = {0}, member = {0}, value = {0};
    uint32_t message_count = 0;
    for (size_t cursor = messages.begin;
	 json_next(messages, &cursor, NULL, &message);) {
	    if (++message_count > CHAT_MOST_MESSAGES ||
		message.text[message.begin] != '{') {
		    refuse(reading, BAD_REQUEST,
			   "messages is an array of up to 4,096 objects", key);
		    return;
	    }
	    bool images_allowed = false;
	    for (size_t inner = message.begin;
		 json_next(message, &inner, &member, &value);) {
		    if (json_string_is(&reading->scratch, member, "role")) {
			    images_allowed = json_string_is(&reading->scratch,
							    value, "user") ||
					     json_string_is(&reading->scratch,
							    value, "tool");
		    }
	    }
	    for (size_t inner = message.begin;
		 json_next(message, &inner, &member, &value);) {
		    const uint32_t index =
			    name_index(reading, member, known,
				       sizeof(known) / sizeof(known[0]));
		    if (index == 0 &&
			name_index(reading, value, roles,
				   sizeof(roles) / sizeof(roles[0])) ==
				sizeof(roles) / sizeof(roles[0])) {
			    refuse(reading, BAD_REQUEST,
				   "a message's role is system, developer, user, assistant or tool",
				   member);
		    } else if (index == 1 && value.text[value.begin] == '[') {
			    parts_read(reading, member, value, images_allowed);
		    } else if (index == sizeof(known) / sizeof(known[0]) &&
			       json_is_truthy(&reading->scratch, value)) {
			    refuse(reading, BAD_REQUEST,
				   "this member of a message is not supported by this server",
				   member);
		    }
	    }
    }
    if (message_count == 0) {
        refuse(reading, BAD_REQUEST, "messages holds at least one message", key);
    }
    reading->request->messages_begin = messages.begin;
    reading->request->messages_end = messages.end;
}

static void stop_read(struct reading *reading, struct json_value key, struct json_value stop)
{
	struct chat_request *const request = reading->request;
	const size_t mark = reading->scratch.used;
	const struct json_bytes bytes =
		stop.text[stop.begin] == '"' ?
			json_unescape(&reading->scratch, stop) :
			(struct json_bytes){ NULL, 0 };
	if (bytes.count == 0 || bytes.count > CHAT_MOST_STOP_BYTES ||
	    request->stop_count == CHAT_MOST_STOPS) {
		refuse(reading, BAD_REQUEST,
		       "stop is a string or up to 4 strings, each of 1 to 256 bytes",
		       key);
	} else {
		memcpy(request->stops[request->stop_count], bytes.data,
		       bytes.count);
		request->stop_byte_counts[request->stop_count++] =
			(uint32_t)bytes.count;
	}
    reading->scratch.used = mark;
}

/* Whether every member is the named boolean or word; an empty object keeps the default. */
static bool object_holds_only(struct reading *reading, struct json_value object, const char *name, const char *word,
                              bool *is_true_out)
{
    struct json_value key = {0}, value = {0};
    bool holds_only = object.text[object.begin] == '{';
    for (size_t cursor = object.begin;
	 holds_only && json_next(object, &cursor, &key, &value);) {
	    const bool is_taken =
		    json_string_is(&reading->scratch, key, name) &&
		    (word != NULL ?
			     json_string_is(&reading->scratch, value, word) :
			     value.text[value.begin] == 't' ||
				     value.text[value.begin] == 'f');
	    *is_true_out = is_taken ? value.text[value.begin] == 't' :
				      *is_true_out;
	    holds_only = is_taken;
    }
    return holds_only;
}

/* A schema, and the members beside one that change nothing; false: not known here. */
static bool schema_member_read(struct reading *reading, struct json_value name,
			       struct json_value value,
			       struct json_value *schema_out)
{
	struct json_scratch *const scratch = &reading->scratch;
	const char first = value.text[value.begin];
	if (json_string_is(scratch, name, "schema")) {
		*schema_out = value;
		return true;
	}
	if (json_string_is(scratch, name, "strict"))
		return first == 'n' || first == 't' || first == 'f';
	return (json_string_is(scratch, name, NAME_WORD) ||
		json_string_is(scratch, name, "description")) &&
	       (first == 'n' || first == DOUBLE_QUOTE);
}

/* The members of a response_format, and of the json_schema it may hold (Chat Completions' form; Responses has them in
 * one): false for one this server does not know. */
static bool format_members_read(struct reading *reading,
				struct json_value format, uint32_t *kind_out,
				struct json_value *schema_out)
{
	struct json_scratch *const scratch = &reading->scratch;
	struct json_value name = { 0 }, value = { 0 }, inner = { 0 };
	bool is_known = true;
	for (size_t cursor = format.begin;
	     is_known && json_next(format, &cursor, &name, &value);) {
		if (json_string_is(scratch, name, "type"))
			*kind_out = name_index(reading, value, format_names,
					       FORMAT_COUNT);
		else if (value.text[value.begin] == '{' &&
			 json_string_is(scratch, name, "json_schema"))
			inner = value;
		else
			is_known = schema_member_read(reading, name, value,
						      schema_out);
	}
	for (size_t cursor = inner.begin;
	     is_known && inner.text != NULL &&
	     json_next(inner, &cursor, &name, &value);)
		is_known = schema_member_read(reading, name, value, schema_out);
	return is_known;
}

/* A constraint that cannot be, its text at begin in the body: the word it stumbled on is blamed, else key. */
static void constraint_refused(struct reading *reading, result_status status,
			       const struct json_constraint_refusal *refusal,
			       size_t begin, struct json_value key)
{
	if (refusal->word_end > refusal->word_begin) {
		key.begin = begin + refusal->word_begin;
		key.end = begin + refusal->word_end;
	}
	if (status == STATUS_INVALID_ARGUMENT)
		refuse(reading, BAD_REQUEST, refusal->message, key);
	else
		refuse(reading, HTTP_SERVER_ERROR, NULL, key);
	if (reading->refusal->code == NULL)
		reading->refusal->code = refusal->code;
}

/* json_object, or json_schema with a schema the answer's constraint can hold: it is made once here to refuse the
 * others by name, and again where the command is (json_constraint.h). strict or not, the answer fits. */
static void response_format_read(struct reading *reading, struct json_value key,
				 struct json_value format)
{
	uint32_t kind = FORMAT_COUNT;
	struct json_value schema = { 0 };
	const bool is_known =
		format.text[format.begin] == '{' &&
		format_members_read(reading, format, &kind, &schema);
	if (!is_known || kind == FORMAT_COUNT ||
	    (kind == FORMAT_JSON_SCHEMA) != (schema.text != NULL)) {
		refuse(reading, BAD_REQUEST,
		       "response_format is text, json_object, or json_schema with a schema",
		       key);
		return;
	}
	reading->request->answers_json = kind != FORMAT_TEXT;
	if (kind != FORMAT_JSON_SCHEMA)
		return;
	struct json_constraint *constraint = NULL;
	struct json_constraint_refusal refusal;
	const result_status status = json_constraint_create(
		schema.text + schema.begin, schema.end - schema.begin,
		&constraint, &refusal);
	json_constraint_destroy(constraint);
	if (status == STATUS_OK) {
		reading->request->fit_begin = (uint32_t)schema.begin;
		reading->request->fit_count =
			(uint32_t)(schema.end - schema.begin);
		return;
	}
	constraint_refused(reading, status, &refusal, schema.begin, key);
}

/* The first model's wire mode has a required type and no budget or other controls in the pinned harness dialect. */
static void thinking_read(struct reading *reading, struct json_value key, struct json_value thinking)
{
    struct json_value member = {0}, value = {0};
    bool has_type = false;
    bool valid = thinking.text[thinking.begin] == '{';
    for (size_t cursor = thinking.begin;
	 valid && json_next(thinking, &cursor, &member, &value);) {
	    const bool enabled =
		    json_string_is(&reading->scratch, value, "enabled");
	    const bool disabled =
		    json_string_is(&reading->scratch, value, "disabled");
	    valid = json_string_is(&reading->scratch, member, "type") &&
		    (enabled || disabled);
	    has_type = has_type || valid;
	    reading->enables_thinking = enabled;
	    reading->disables_thinking = disabled;
    }
    reading->thinking_key = key;
    if (!valid || !has_type) {
        refuse(reading, BAD_REQUEST, "thinking must be an object with only type: enabled or disabled", key);
    }
}

/* Function tools alone; a strict one holds the answer's calls (chat_calls_held). */
static void tools_read(struct reading *reading, struct json_value key, struct json_value tools)
{
    struct json_value tool = {0}, member = {0}, value = {0}, field = {0}, setting = {0};
    for (size_t cursor = tools.begin; json_next(tools, &cursor, NULL, &tool);) {
	    for (size_t inner = tool.begin;
		 tool.text[tool.begin] == '{' &&
		 json_next(tool, &inner, &member, &value);) {
		    if (json_string_is(&reading->scratch, member, "type") &&
			!json_string_is(&reading->scratch, value, "function")) {
			    refuse(reading, BAD_REQUEST,
				   "tools supports function tools only", key);
		    } else if (json_string_is(&reading->scratch, member,
					      "function") &&
			       value.text[value.begin] == '{') {
			    for (size_t function_cursor = value.begin;
				 json_next(value, &function_cursor, &field,
					   &setting);) {
				    if (!json_string_is(&reading->scratch,
							field, "strict") ||
					is_null(setting)) {
					    continue;
				    }
				    reading->has_strict_tool =
					    reading->has_strict_tool ||
					    setting.text[setting.begin] == 't';
				    if (setting.text[setting.begin] != 't' &&
					setting.text[setting.begin] != 'f') {
					    refuse(reading, BAD_REQUEST,
						   "tools.function.strict is true or false",
						   key);
				    }
			    }
		    }
	    }
    }
}

/* A word, or the one function to call: {"type": "function", "function": {"name"}}, or the name beside the type. */
static void tool_choice_read(struct reading *reading, struct json_value key,
			     struct json_value choice)
{
	struct json_scratch *const scratch = &reading->scratch;
	struct json_value name = { 0 }, value = { 0 }, inner = { 0 },
			  chosen = { 0 };
	reading->choice_key = key;
	reading->declines_tools = json_string_is(scratch, choice, "none");
	reading->request->requires_call =
		json_string_is(scratch, choice, "required");
	if (reading->declines_tools || reading->request->requires_call ||
	    json_string_is(scratch, choice, "auto"))
		return;
	bool is_known = choice.text[choice.begin] == '{';
	for (size_t cursor = choice.begin;
	     is_known && json_next(choice, &cursor, &name, &value);) {
		if (json_string_is(scratch, name, "function"))
			inner = value;
		else if (json_string_is(scratch, name, NAME_WORD))
			chosen = value;
		else
			is_known = json_string_is(scratch, name, "type") &&
				   json_string_is(scratch, value, "function");
	}
	is_known = is_known &&
		   (inner.text == NULL || inner.text[inner.begin] == '{');
	for (size_t cursor = inner.begin;
	     is_known && inner.text != NULL &&
	     json_next(inner, &cursor, &name, &value);) {
		is_known = json_string_is(scratch, name, NAME_WORD);
		chosen = value;
	}
	if (!is_known || chosen.text == NULL ||
	    chosen.text[chosen.begin] != DOUBLE_QUOTE) {
		refuse(reading, BAD_REQUEST,
		       "tool_choice is auto, none, required, or a function by its name",
		       key);
		return;
	}
	reading->request->requires_call = true;
	reading->request->fit_begin = (uint32_t)chosen.begin;
	reading->request->fit_count = (uint32_t)(chosen.end - chosen.begin);
}

void chat_calls_held(const struct chat_request *request, const char *body,
		     struct json_calls *calls_out)
{
	*calls_out = (struct json_calls){
		.tools = body + request->tools_begin,
		.byte_count = request->tools_end - request->tools_begin,
		.name = request->fit_count == 0 ? NULL :
						  body + request->fit_begin,
		.name_byte_count = request->fit_count,
		.markup = &request->format->calls->markup,
		.is_single = request->is_single_call,
		.is_optional = !request->requires_call,
		.is_reference = request->is_calls_reference
	};
}

/* Whether the answer is held to its tools, and whether it can be: the constraint is made once here to refuse the
 * others by name, and again where the command is, as a schema's. */
static void calls_checked(struct reading *reading, const char *body)
{
	struct chat_request *const request = reading->request;
	const bool has_tools = request->tools_end != request->tools_begin;
	request->holds_calls = has_tools && (request->requires_call ||
					     request->is_single_call ||
					     reading->has_strict_tool);
	if (request->requires_call && !has_tools)
		refuse(reading, BAD_REQUEST,
		       "tool_choice asks for a call, and the request declares no tools",
		       reading->choice_key);
	if (!request->holds_calls || reading->refusal->status != 0)
		return;
	if (request->format->calls == NULL ||
	    request->format->calls->markup.marker == NULL) {
		refuse(reading, BAD_REQUEST,
		       "this model's calls cannot be held to their tools",
		       reading->tools_key);
		return;
	}
	struct json_calls calls;
	struct json_constraint *constraint = NULL;
	struct json_constraint_refusal refusal;
	chat_calls_held(request, body, &calls);
	const result_status status =
		json_constraint_create_calls(&calls, &constraint, &refusal);
	json_constraint_destroy(constraint);
	if (status != STATUS_OK)
		constraint_refused(reading, status, &refusal,
				   request->tools_begin,
				   calls.name == NULL ? reading->tools_key :
							reading->choice_key);
}

/* One member of the request; a null one keeps the default. */
static void member_read(struct reading *reading, struct json_value key, struct json_value value, const char *model_name,
                        uint64_t *most_tokens)
{
	struct chat_request *const request = reading->request;
	struct json_scratch *const scratch = &reading->scratch;
	const char kind = value.text[value.begin];
	const uint32_t member =
		name_index(reading, key, member_names, MEMBER_COUNT);
	const uint32_t effort_count = MODEL_PROMPT_EFFORT_LEVELS;
	const uint32_t effort =
		member == MEMBER_REASONING_EFFORT ?
			name_index(reading, value, effort_names, effort_count) :
			effort_count;
	double number = 0.0;
	uint64_t integer = 0;
	struct json_value element = { 0 };
	size_t tools_cursor = value.begin; /* json_next's cursor for the tools array's first element */
	if (member == MEMBER_THINKING) {
		thinking_read(reading, key, value);
		return;
	}
    if (is_null(value)) {
        return;
    }
    if (member == MEMBER_MODEL) {
	    const size_t mark = scratch->used;
	    const uint32_t place =
		    kind == '"' ?
			    model_name_number(model_name,
					      reading->model_aliases,
					      json_unescape(scratch, value)) :
			    MODEL_NAME_UNKNOWN;
	    scratch->used = mark;
	    if (place == MODEL_NAME_UNKNOWN) {
		    refuse(reading, HTTP_NOT_FOUND,
			   "no such model: /v1/models lists this server's",
			   key);
		    reading->refusal->code = "model_not_found";
	    } else {
		    request->model_name_number = (uint8_t)place;
	    }
    } else if (member == MEMBER_MESSAGES && kind != '[') {
        refuse(reading, BAD_REQUEST, "messages is an array of messages", key);
    } else if (member == MEMBER_MESSAGES) {
        messages_read(reading, key, value);
    } else if (member == MEMBER_STREAM && kind != 't' && kind != 'f') {
        refuse(reading, BAD_REQUEST, "stream is true or false", key);
    } else if (member == MEMBER_STREAM) {
        request->is_streamed = kind == 't';
    } else if (member == MEMBER_STREAM_OPTIONS &&
               !object_holds_only(reading, value, "include_usage", NULL, &request->includes_usage)) {
        refuse(reading, BAD_REQUEST, "stream_options holds include_usage, true or false, alone", key);
    } else if (member == MEMBER_MAX_TOKENS || member == MEMBER_MAX_COMPLETION_TOKENS) {
        if (!number_of(value, NULL, &integer) || integer == 0 || integer > UINT32_MAX) {
            refuse(reading, BAD_REQUEST, "max_tokens is an integer from 1 to 4294967295", key);
        }
        *most_tokens = integer != 0 && integer < *most_tokens ? integer : *most_tokens;
    } else if (member == MEMBER_TEMPERATURE) {
        if (!number_of(value, &number, NULL) || number < 0.0 || number > MOST_TEMPERATURE) {
            refuse(reading, BAD_REQUEST, "temperature is a number from 0 to 2", key);
        }
        request->temperature = (float)number;
    } else if (member == MEMBER_TOP_P) {
        if (!number_of(value, &number, NULL) || !((float)number > 0.0f && number <= 1.0)) {
            refuse(reading, BAD_REQUEST, "top_p is a number above 0 and at most 1", key);
        }
        request->top_p = (float)number;
    } else if (member == MEMBER_TOP_K) {
	    if (json_is_truthy(&reading->scratch, value)) {
		    if (!number_of(value, NULL, &integer) ||
			integer > PROGRAM_MOST_VOCABULARY) {
			    refuse(reading, BAD_REQUEST,
				   "top_k is an integer from 0 to the sampler vocabulary bound",
				   key);
		    } else {
			    request->top_k = (uint32_t)integer;
		    }
	    }
    } else if (member == MEMBER_SEED) {
	    if (!number_of(value, NULL, &integer)) {
		    refuse(reading, BAD_REQUEST,
			   "seed is an integer from 0 to 18446744073709551615",
			   key);
	    }
	    request->seed = integer;
	    request->is_seeded = true;
    } else if (member == MEMBER_STOP && kind == '[') {
	    for (size_t cursor = value.begin;
		 json_next(value, &cursor, NULL, &element);) {
		    stop_read(reading, key, element);
	    }
    } else if (member == MEMBER_STOP) {
	    stop_read(reading, key, value);
    } else if (member == MEMBER_N &&
	       (!number_of(value, NULL, &integer) || integer != 1)) {
	    refuse(reading, BAD_REQUEST,
		   "n above 1 is not supported by this server: it generates one choice",
		   key);
    } else if (member == MEMBER_REASONING_EFFORT) {
	    if (effort == effort_count &&
		(!number_of(value, NULL, &integer) ||
		 integer > MODEL_PROMPT_MOST_EFFORT)) {
		    refuse(reading, BAD_REQUEST,
			   "reasoning_effort is none, off, minimal, low, medium, high, xhigh, max or an "
			   "integer from 0 to 100",
			   key);
	    }
	    request->reasoning_effort =
		    effort < effort_count ?
			    request->format->effort_of_level[effort] :
			    (uint32_t)integer;
    } else if (member == MEMBER_DRAFT_USAGE) {
	    const uint32_t mode_count =
		    sizeof(draft_usage_names) / sizeof(draft_usage_names[0]);
	    const uint32_t mode =
		    name_index(reading, value, draft_usage_names, mode_count);
	    if (mode == mode_count) {
		    refuse(reading, BAD_REQUEST,
			   "anemone_draft_usage is none, compact or full", key);
	    }
	    request->draft_usage = mode;
    } else if (member == MEMBER_TOOLS && kind != '[') {
	    refuse(reading, BAD_REQUEST, "tools is an array of tools", key);
    } else if (member == MEMBER_TOOLS &&
	       json_next(value, &tools_cursor, NULL, &element)) {
	    tools_read(reading, key, value);
	    reading->tools_key = key;
	    request->tools_declared = true;
	    request->tools_begin =
		    value.begin; /* an empty array declares no tool, as in encoding.py */
	    request->tools_end = value.end;
    } else if (member == MEMBER_TOOL_CHOICE) {
	    tool_choice_read(reading, key, value);
    } else if (member == MEMBER_RESPONSE_FORMAT) {
	    response_format_read(reading, key, value);
    } else if (member == MEMBER_STORE && kind != 'f') {
	    refuse(reading, BAD_REQUEST,
		   "store must be false: stored responses are not supported",
		   key);
    } else if (member == MEMBER_PARALLEL_TOOL_CALLS) {
	    request->is_single_call = kind == 'f';
	    if (kind != 't' && kind != 'f') {
		    refuse(reading, BAD_REQUEST,
			   "parallel_tool_calls is true or false", key);
	    }
    } else if (member == MEMBER_SERVICE_TIER &&
	       !json_string_is(scratch, value, "auto") &&
	       !json_string_is(scratch, value, "default")) {
	    refuse(reading, BAD_REQUEST,
		   "service_tier supports auto or default only", key);
    } else if (member == MEMBER_PROMPT_CACHE_RETENTION) {
	    refuse(reading, BAD_REQUEST,
		   "prompt_cache_retention is not supported: cache lifetime is server managed",
		   key);
    } else if (member == MEMBER_COUNT &&
	       (json_is_truthy(scratch, value) ||
		name_index(reading, key, unsupported_control_names,
			   sizeof(unsupported_control_names) /
				   sizeof(unsupported_control_names[0])) <
			sizeof(unsupported_control_names) /
				sizeof(unsupported_control_names[0]))) {
	    const uint32_t legacy_count = sizeof(legacy_function_names) /
					  sizeof(legacy_function_names[0]);
	    refuse(reading, BAD_REQUEST,
		   name_index(reading, key, legacy_function_names,
			      legacy_count) < legacy_count ?
			   LEGACY_FUNCTIONS_REFUSED :
			   "this member is not supported by this server",
		   key);
    }
}

uint32_t chat_request_read(const char *body, size_t byte_count,
			   const char *model_name, const char *model_aliases,
			   const struct chat_request *defaults,
			   struct chat_request *request_out,
			   struct chat_refusal *refusal_out)
{
	struct chat_refusal refusal = { 0 };
	struct chat_request request = { 0 };
	struct json_value document = { 0 }, key = { 0 }, value = { 0 };
	struct reading reading = { .request = &request,
				   .refusal = &refusal,
				   .model_aliases = model_aliases };
	uint64_t most_tokens = UINT64_MAX;
	if (body == NULL || model_name == NULL || defaults == NULL ||
	    defaults->format == NULL || request_out == NULL ||
	    refusal_out == NULL || byte_count > CHAT_MOST_BODY_BYTES ||
	    defaults->draft_usage > CHAT_DRAFT_USAGE_FULL) {
		return HTTP_SERVER_ERROR;
	}
	request = (struct chat_request){
		.seed = defaults->seed,
		.max_tokens = defaults->max_tokens,
		.reasoning_effort = defaults->reasoning_effort,
		.draft_usage = defaults->draft_usage,
		.temperature = defaults->temperature,
		.top_p = defaults->top_p,
		.top_k = defaults->top_k,
		.is_seeded = defaults->is_seeded,
		.is_calls_reference = defaults->is_calls_reference,
		.format = defaults->format
	};
	reading.scratch.capacity =
		SCRATCH_BYTES_PER_BODY_BYTE * byte_count + SCRATCH_SLACK_BYTES;
	reading.scratch.bytes = FAULT_POINT(chat_memory) ?
					NULL :
					malloc(reading.scratch.capacity);
	if (reading.scratch.bytes == NULL) {
		refusal.status = HTTP_SERVER_ERROR;
	} else if (json_read_document(body, byte_count, &document) !=
			   JSON_DOCUMENT_VALID ||
		   body[document.begin] != '{') {
		refuse(&reading, BAD_REQUEST,
		       "the body is a JSON object of UTF-8 text, at most 128 levels deep",
		       key);
	} else if (json_has_repeated_key(&reading.scratch, document)) {
		refuse(&reading, BAD_REQUEST,
		       "an object of the body holds a key twice", key);
	}
	for (size_t cursor = document.begin;
	     refusal.status == 0 && reading.scratch.bytes != NULL &&
	     json_next(document, &cursor, &key, &value);) {
		member_read(&reading, key, value, model_name, &most_tokens);
	}
    if (reading.disables_thinking) {
        request.reasoning_effort = 0;
    } else if (reading.enables_thinking && request.reasoning_effort == 0) {
        refuse(&reading, BAD_REQUEST, "thinking enabled requires a positive reasoning_effort in the request or "
                                    "server default (--reasoning_effort)", reading.thinking_key);
    }
    if (refusal.status == 0 && reading.scratch.is_short) {
	    refusal.status = HTTP_SERVER_ERROR;
    } else if (refusal.status == 0 && request.messages_end == 0) {
        refuse(&reading, BAD_REQUEST, "messages is required", (struct json_value){0});
    } else if (refusal.status == 0 && !request.is_seeded &&
	       (FAULT_POINT(chat_random) ||
		getrandom(&request.seed, sizeof(request.seed), GRND_NONBLOCK) !=
			(ssize_t)sizeof(request.seed))) {
	    LOG_ERROR(
		    "chat: the system's random source gave no seed for a request that names none");
	    refusal.status = HTTP_SERVER_ERROR;
    }
    free(reading.scratch.bytes);
    request.max_tokens = most_tokens != UINT64_MAX ? (uint32_t)most_tokens : request.max_tokens;
    request.tools_end = reading.declines_tools ? request.tools_begin : request.tools_end;
    if (request.answers_json && request.tools_end != request.tools_begin) {
	    refuse(&reading, BAD_REQUEST,
		   "a JSON response_format beside tools is not supported by this server yet: send tool_choice none",
		   (struct json_value){ 0 });
    }
    if (refusal.status == 0)
	    calls_checked(&reading, body);
    if (refusal.status == 0) {
        *request_out = request;
    } else {
        *refusal_out = refusal;
    }
    return refusal.status;
}

void chat_tool_names_kept(const char *tools, size_t count,
			  struct byte_buffer *names)
{
	char unescaped[TOOL_NAME_MOST_BYTES];
	const struct json_scratch empty = { unescaped, sizeof(unescaped), 0,
					    false };
	struct json_scratch scratch = empty;
	const struct json_value document = { tools, 0, count };
	struct json_value tool = { 0 }, member = { 0 }, value = { 0 },
			  field = { 0 }, setting = { 0 };
	for (size_t cursor = 0;
	     count != 0 && json_next(document, &cursor, NULL, &tool);) {
		for (size_t inner = tool.begin;
		     tool.text[tool.begin] == '{' &&
		     json_next(tool, &inner, &member, &value);) {
			scratch = empty;
			if (!json_string_is(&scratch, member, "function") ||
			    value.text[value.begin] != '{') {
				continue;
			}
			for (size_t function_cursor = value.begin;
			     json_next(value, &function_cursor, &field,
				       &setting);) {
				scratch = empty;
				if (!json_string_is(&scratch, field,
						    NAME_WORD) ||
				    setting.text[setting.begin] !=
					    DOUBLE_QUOTE) {
					continue;
				}
				scratch = empty;
				const struct json_bytes name =
					json_unescape(&scratch, setting);
				const uint32_t length =
					scratch.is_short ?
						MODEL_TOOL_NAME_NOT_KEPT :
						(uint32_t)name.count;
				byte_buffer_write(names, &length,
						  sizeof(length));
				byte_buffer_write(
					names, name.data,
					scratch.is_short ? 0 : name.count);
			}
		}
	}
}

/* ---- responses --------------------------------------------------------------------------------------------- */

static uint32_t status_place(uint32_t status)
{
    uint32_t place = 0;
    while (place < sizeof(statuses) / sizeof(statuses[0]) && statuses[place].status != status) {
        place++;
    }
    if (place == sizeof(statuses) / sizeof(statuses[0])) {
	    for (place = 0; place < sizeof(statuses) / sizeof(statuses[0]);
		 place++) {
		    if (statuses[place].status == HTTP_SERVER_ERROR) {
			    break;
		    }
	    }
    }
    return place;
}

/* An empty response whose body begins behind room for its head. */

static void body_begin(struct byte_buffer *output)
{
	*output = (struct byte_buffer){ output->bytes, 0, 0, output->capacity,
					false };
	output->count =
		byte_buffer_room(output, HEAD_ROOM) != NULL ? HEAD_ROOM : 0;
}

void chat_body_drop(struct byte_buffer *output)
{
	static const char length_name[] = "Content-Length: ";
	if (output->is_short || output->count < HEAD_ROOM)
		return;
	output->count = HEAD_ROOM;
	char *const head = output->bytes + output->sent;
	const size_t head_bytes = HEAD_ROOM - output->sent;
	const char *const line =
		memmem(head, head_bytes, length_name, sizeof(length_name) - 1u);
	const char *const line_end =
		line != NULL ?
			memchr(line, '\n', head_bytes - (size_t)(line - head)) :
			NULL;
	if (line_end == NULL)
		return;
	const size_t line_bytes = (size_t)(line_end - line) + 1u;
	memmove(head + line_bytes, head, (size_t)(line - head));
	output->sent += line_bytes;
}

/* The head of the response whose body follows HEAD_ROOM, in front of it. */
static void head_put(struct byte_buffer *output, uint32_t status,
		     const char *extra)
{
    char head[HEAD_ROOM] = {0};
    const uint32_t place = status_place(status);
    const int length = output->is_short ? -1
        : snprintf(head, sizeof(head), "HTTP/1.1 %" PRIu32 " %s\r\nContent-Type: application/json\r\nContent-Length: "
                   "%zu\r\nConnection: close\r\n%s\r\n", statuses[place].status, statuses[place].reason,
                   output->count - HEAD_ROOM, extra);
    output->is_short = length <= 0 || (size_t)length > HEAD_ROOM;
    if (!output->is_short) {
        memcpy(output->bytes + HEAD_ROOM - (size_t)length, head, (size_t)length);
        output->sent = HEAD_ROOM - (size_t)length;
    }
}

void chat_json_body_begin(struct byte_buffer *output)
{
	body_begin(output);
}
void chat_json_body_finish(struct byte_buffer *output, uint32_t status,
			   const char *extra)
{
	head_put(output, status, extra);
}

void chat_refusal_write(struct byte_buffer *output,
			const struct chat_refusal *refusal, const char *body,
			uint32_t route)
{
	if (route == CHAT_ROUTE_MESSAGES) {
		server_messages_refuse(output, refusal, body);
		return;
	}
    const uint32_t status = refusal->status;
    const char *const message = refusal->message != NULL ? refusal->message : statuses[status_place(status)].message;
    body_begin(output);
    byte_buffer_text(output, "{\"error\":{\"message\":");
    byte_buffer_string(output, message, strlen(message));
    byte_buffer_text(output,
		     status == HTTP_UNAUTHORIZED ?
			     ",\"type\":\"authentication_error\",\"param\":" :
		     status < HTTP_SERVER_ERROR ?
			     ",\"type\":\"invalid_request_error\",\"param\":" :
			     ",\"type\":\"server_error\",\"param\":");
    if (body != NULL && refusal->member_end > refusal->member_begin) {
	    byte_buffer_write(output, body + refusal->member_begin,
			      refusal->member_end - refusal->member_begin);
    } else {
	    byte_buffer_text(output, "null");
    }
    byte_buffer_text(output, ",\"code\":");
    if (refusal->code != NULL) {
	    byte_buffer_string(output, refusal->code, strlen(refusal->code));
    } else {
	    byte_buffer_text(output, "null");
    }
    byte_buffer_text(output, "}}\n");
    head_put(output, status,
	     status == HTTP_UNAUTHORIZED ? "WWW-Authenticate: Bearer\r\n" :
	     status == HTTP_UNAVAILABLE	 ? "Retry-After: " CHAT_RETRY_AFTER
					   "\r\n" :
	     status != HTTP_METHOD_NOT_ALLOWED ? "" :
	     (route == CHAT_ROUTE_COMPLETIONS ||
	      route == CHAT_ROUTE_RESPONSES ||
	      route == CHAT_ROUTE_RENDER) ?
						 "Allow: POST\r\n" :
						 "Allow: GET\r\n");
}

/* One model of the listing, as an object of its own behind a comma unless it is the first. */
static void listing_entry_write(struct byte_buffer *output, const char *name, size_t length, bool is_first,
				int64_t created_seconds, uint32_t context_token_limit)
{
	byte_buffer_text(output, is_first ? "{\"id\":" : ",{\"id\":");
	byte_buffer_string(output, name, length);
	byte_buffer_text(output, ",\"object\":\"model\",\"created\":");
	byte_buffer_number(output, created_seconds > 0 ? (uint64_t)created_seconds : 0);
	byte_buffer_text(output, ",\"owned_by\":\"anemone\",\"context_length\":");
	byte_buffer_number(output, context_token_limit);
	byte_buffer_text(output, ",\"input_modalities\":[\"text\",\"image\"]}");
}

void chat_listing_write(struct byte_buffer *output, uint32_t route,
			const char *model_name, const char *model_aliases,
			int64_t created_seconds, uint32_t context_token_limit)
{
    body_begin(output);
    if (route == CHAT_ROUTE_HEALTH) {
	    byte_buffer_text(output, "{\"status\":\"ok\"}\n");
    } else {
	    byte_buffer_text(output, "{\"object\":\"list\",\"data\":[");
	    listing_entry_write(output, model_name, strlen(model_name), true, created_seconds, context_token_limit);
	    for (const char *rest = model_aliases; rest != NULL;) {
		    const struct json_bytes alias = model_alias_next(&rest);
		    if (model_name_number(model_name, NULL, alias) !=
			MODEL_NAME_OWN)
			    listing_entry_write(output, alias.data, alias.count,
						false, created_seconds,
						context_token_limit);
	    }
	    byte_buffer_text(output, "]}\n");
    }
    head_put(output, HTTP_OK, "");
}

void chat_load_write(struct byte_buffer *output, uint32_t requests)
{
	body_begin(output);
	byte_buffer_text(output, "{\"server_load\": ");
	byte_buffer_number(output, requests);
	byte_buffer_text(output, "}");
	head_put(output, HTTP_OK, "");
}

void chat_render_write(struct byte_buffer *output, const uint32_t *token_ids,
		       uint32_t token_count)
{
	body_begin(output);
	byte_buffer_text(output, "{\"token_ids\":[");
	for (uint32_t index = 0; index < token_count; index++) {
		byte_buffer_text(output, index == 0 ? "" : ",");
		byte_buffer_number(output, token_ids[index]);
	}
	byte_buffer_text(output, "]}");
	head_put(output, HTTP_OK, "");
}

/* ---- the answer -------------------------------------------------------------------------------------------- */

/* A chunk of a stream up to its delta, which the caller writes; chunk_end writes the finish. */
static void chunk_begin(struct chat_answer *answer)
{
	byte_buffer_text(&answer->output, "data: ");
	byte_buffer_write(&answer->output, answer->prefix,
			  answer->prefix_count);
	byte_buffer_text(&answer->output, "{\"index\":0,\"delta\":");
}

static void chunk_end(struct chat_answer *answer, const char *finish_reason)
{
	byte_buffer_text(&answer->output,
			 finish_reason == NULL ?
				 ",\"finish_reason\":null}]}\n\n" :
				 ",\"finish_reason\":\"");
	if (finish_reason != NULL) {
		byte_buffer_text(&answer->output, finish_reason);
		byte_buffer_text(&answer->output, "\"}]}\n\n");
	}
}

static void draft_counts_write(struct byte_buffer *output,
			       const uint64_t *counts, uint32_t count)
{
	byte_buffer_text(output, "[");
	for (uint32_t index = 0; index < count; index++) {
		byte_buffer_text(output, index != 0 ? "," : "");
		byte_buffer_number(output, counts[index]);
	}
	byte_buffer_text(output, "]");
}

static void draft_statistics_write(struct byte_buffer *output,
				   const struct draft_statistics *statistics,
				   bool full)
{
	byte_buffer_text(output, "{\"drawing_rounds\":");
	byte_buffer_number(output, statistics->drawing_rounds);
	if (full) {
		byte_buffer_text(output, ",\"depth_rounds\":");
		draft_counts_write(output, statistics->depth_rounds,
				   DRAFT_DEPTH_COUNTS);
	}
	byte_buffer_text(output, ",\"sources\":[");
	for (uint32_t source = 0; source < DRAFT_SOURCES; source++) {
		const struct draft_source_statistics *const value =
			&statistics->source[source];
		byte_buffer_text(output, source != 0 ? "," : "");
		byte_buffer_text(output, "{\"rounds\":");
		byte_buffer_number(output, value->rounds);
		byte_buffer_text(output, ",\"proposed\":");
		draft_counts_write(output, value->proposed,
				   DRAFT_STAT_POSITIONS);
		byte_buffer_text(output, ",\"reached\":");
		draft_counts_write(output, value->reached,
				   DRAFT_STAT_POSITIONS);
		byte_buffer_text(output, ",\"accepted\":");
		draft_counts_write(output, value->accepted,
				   DRAFT_STAT_POSITIONS);
		byte_buffer_text(output, "}");
	}
    if (!full) {
	    byte_buffer_text(output, "]}");
	    return;
    }
    byte_buffer_text(output, "],\"confidence\":[");
    for (uint32_t mode = 0; mode < DRAFT_SAMPLING_MODES; mode++) {
	    byte_buffer_text(output, mode != 0 ? ",[" : "[");
	    for (uint32_t position = 0; position < DRAFT_CALIBRATION_POSITIONS;
		 position++) {
		    byte_buffer_text(output, position != 0 ? ",[" : "[");
		    for (uint32_t bin = 0; bin < DRAFT_CONFIDENCE_BINS; bin++) {
			    const struct draft_outcomes *const value =
				    &statistics->confidence[mode][position][bin];
			    const uint64_t counts[] = { value->produced,
							value->verified,
							value->reached,
							value->matched };
			    byte_buffer_text(output, bin != 0 ? "," : "");
			    draft_counts_write(output, counts,
					       sizeof(counts) /
						       sizeof(counts[0]));
		    }
		    byte_buffer_text(output, "]");
	    }
	    byte_buffer_text(output, "]");
    }
    byte_buffer_text(output, "]}");
}

static void usage_write(struct chat_answer *answer)
{
	byte_buffer_text(&answer->output, "\"usage\":{\"prompt_tokens\":");
	byte_buffer_number(&answer->output, answer->prompt_token_count);
	byte_buffer_text(&answer->output, ",\"completion_tokens\":");
	byte_buffer_number(&answer->output, answer->completion_token_count);
	byte_buffer_text(&answer->output, ",\"total_tokens\":");
	byte_buffer_number(&answer->output,
			   (uint64_t)answer->prompt_token_count +
				   answer->completion_token_count);
	byte_buffer_text(&answer->output,
			 ",\"prompt_tokens_details\":{\"cached_tokens\":");
	byte_buffer_number(&answer->output, answer->cached_token_count);
	byte_buffer_text(
		&answer->output,
		"},\"completion_tokens_details\":{\"reasoning_tokens\":");
	byte_buffer_number(&answer->output, answer->reasoning_token_count);
	byte_buffer_text(&answer->output, "}");
	if (answer->has_draft_statistics &&
	    answer->request->draft_usage != CHAT_DRAFT_USAGE_NONE) {
		const bool full = answer->request->draft_usage ==
				  CHAT_DRAFT_USAGE_FULL;
		byte_buffer_text(
			&answer->output,
			",\"anemone_draft\":{\"version\":1,\"command\":");
		draft_statistics_write(&answer->output, &answer->draft_command,
				       full);
		if (full) {
			byte_buffer_text(&answer->output, ",\"total\":");
			draft_statistics_write(&answer->output,
					       &answer->draft_total, true);
		}
		byte_buffer_text(&answer->output, "}");
	}
	byte_buffer_text(&answer->output, "}");
}

/* Gives out the first count held bytes as text of the answer's present part, U+FFFD for what is no UTF-8, but for an
 * unfinished sequence at their end unless is_last. The bytes given out. */
static uint32_t text_given_out(struct chat_answer *answer, uint32_t count,
			       bool is_last)
{
	char text[CHAT_HELD_CAPACITY * REPLACEMENT_BYTES];
	size_t length = 0;
	uint32_t position = 0;
	while (position < count) {
		bool is_valid = false;
		const uint32_t bytes = tokenizer_utf8_sequence_bytes(
			answer->held, position, count, &is_valid);
		if (bytes == 0 ||
		    (!is_valid && position + bytes == count && !is_last)) {
			break;
		}
		memcpy(text + length,
		       is_valid ? answer->held + position : REPLACEMENT,
		       is_valid ? bytes : REPLACEMENT_BYTES);
		length += is_valid ? bytes : REPLACEMENT_BYTES;
		position += bytes;
	}
	if (length != 0 && answer->request->is_messages) {
		server_messages_text(answer, text, length);
	} else if (length != 0 && answer->request->is_responses) {
		server_responses_text(answer, text, length);
	} else if (length != 0 && answer->request->is_streamed) {
		chunk_begin(answer);
		byte_buffer_text(&answer->output,
				 answer->is_reasoning ?
					 "{\"reasoning_content\":" :
					 "{\"content\":");
		byte_buffer_string(&answer->output, text, length);
		byte_buffer_text(&answer->output, "}");
		chunk_end(answer, NULL);
	} else if (length != 0) {
		byte_buffer_write(answer->is_reasoning ? &answer->reasoning :
							 &answer->content,
				  text, length);
	}
	return position;
}

/* The block that begins at until of the held bytes takes them and every later byte: opening is its head as the
 * tolerant reading found it (NULL: the format's reference_begin), after the spaces it trims. A block whose head is
 * the reference's exact one is read by the reference's rule first. */
static void block_begun(struct chat_answer *answer,
			const struct model_tool_calls_opening *opening,
			size_t until)
{
	const struct model_tool_calls *const calls =
		answer->request->format->calls;
	const size_t tail_bytes = calls->held_tail_bytes;
	const bool is_reference = opening == NULL || opening->is_reference;
	answer->calls_block_read = opening == NULL ?
					   calls->reference_begin_bytes :
				   is_reference ? opening->head_end - until :
						  opening->head_begin - until;
	answer->are_calls_malformed = !is_reference;
	byte_buffer_write(&answer->calls_block, answer->held + until,
			  answer->held_count - until);
	/* The given tail: the content just given out before the block, none when the block begins in reasoning. */
	char *const tail = answer->held + CHAT_HELD_CAPACITY - tail_bytes;
	const size_t kept = answer->is_reasoning ? 0 :
			    until < tail_bytes	 ? until :
						   tail_bytes;
	memmove(tail + tail_bytes - kept, answer->held + until - kept, kept);
	memset(tail, 0, tail_bytes - kept);
	answer->held_count = 0;
	answer->is_reasoning = false;
	answer->is_calling = true;
}

/* Gives out the held bytes nothing can change any more: up to the first whole delimiter (the end of reasoning, or in
 * the content a stop string; with tools in either the beginning of calls), else up to a tail that may still begin
 * one. True when a stop string ends the answer; the beginning of calls moves what follows it into the block. With
 * the tolerant reading the beginning of calls is a head that opens one, from the spaces it trims; text given out
 * cuts no head, and every head in it is counted stray. */
static bool held_released(struct chat_answer *answer, bool is_last)
{
	const struct chat_request *const request = answer->request;
	const struct model_prompt_format *const format = request->format;
	const struct model_tool_calls *const calls = format->calls;
	const bool is_tolerant = !request->is_calls_reference;
	for (;;) {
		const bool controlled = answer->is_reasoning &&
					request->thinking_budget != 0;
		const uint32_t calls_index =
			answer->is_reasoning ?
				(controlled ? 0u : 1u) :
				request->stop_count; /* after the part's own */
		/* held calls are walked from the end of reasoning on: a block in the reasoning is reasoning */
		const uint32_t delimiter_count =
			calls_index +
			(request->tools_end > request->tools_begin &&
					 !(answer->is_reasoning &&
					   request->holds_calls) ?
				 1u :
				 0u);
		const char *found = NULL;
		size_t found_bytes = 0, tail = 0;
		uint32_t found_index = 0;
		struct model_tool_calls_opening opening = { 0 };
		size_t opening_tail_most = 0;
		for (uint32_t index = 0; index < delimiter_count; index++) {
			const bool is_opening = index == calls_index &&
						is_tolerant;
			const char *const delimiter =
				index == calls_index ? calls->reference_begin :
				answer->is_reasoning ? format->reasoning_end :
						       request->stops[index];
			const size_t bytes =
				index == calls_index ?
					calls->reference_begin_bytes :
				answer->is_reasoning ?
					format->reasoning_end_bytes :
					request->stop_byte_counts[index];
			size_t opening_tail = 0;
			const char *const at =
				is_opening ?
					(calls->opening_found(
						 answer->held,
						 answer->held_count, &opening,
						 &opening_tail) ?
						 answer->held + opening.begin :
						 NULL) :
					memmem(answer->held, answer->held_count,
					       delimiter, bytes);
			found_index =
				at != NULL && (found == NULL || at < found) ?
					index :
					found_index;
			found_bytes =
				at != NULL && (found == NULL || at < found) ?
					bytes :
					found_bytes;
			found = at != NULL && (found == NULL || at < found) ?
					at :
					found;
			tail = opening_tail > tail ? opening_tail : tail;
			opening_tail_most = opening_tail > opening_tail_most ?
						    opening_tail :
						    opening_tail_most;
			for (size_t length = bytes - 1 < answer->held_count ?
						     bytes - 1 :
						     answer->held_count;
			     !is_opening && length > tail; length--) {
				tail = memcmp(answer->held +
						      answer->held_count -
						      length,
					      delimiter, length) == 0 ?
					       length :
					       tail;
			}
		}
		const bool counts_heads = is_tolerant &&
					  delimiter_count > calls_index;
		/* A head the end cuts before a whole delimiter may still begin a block there: no verdict yet. */
		found = counts_heads && found != NULL &&
					found_index != calls_index &&
					!is_last &&
					(size_t)(found - answer->held) >
						answer->held_count -
							opening_tail_most ?
				NULL :
				found;
		if (controlled && found != NULL) {
			chat_answer_fail(answer);
			return true;
		}
		const size_t held_until =
			found != NULL ?
				(size_t)(found - answer->held) :
				answer->held_count - (is_last ? 0 : tail);
		uint32_t heads = 0;
		const uint32_t until =
			(uint32_t)(counts_heads ?
					   calls->text_end(
						   answer->held,
						   answer->held_count,
						   held_until, found == NULL,
						   found == NULL && !is_last &&
							   !answer->is_reasoning,
						   CHAT_MOST_STOP_BYTES,
						   &heads) :
					   held_until);
		answer->heads_as_text += heads;
		const uint32_t given =
			text_given_out(answer, until, is_last || found != NULL);
		const uint32_t dropped =
			found != NULL ? until + (uint32_t)found_bytes : given;
		if (found != NULL && !answer->is_reasoning &&
		    found_index < request->stop_count)
			answer->matched_stop = found_index;
		if (found != NULL && found_index == calls_index) {
			block_begun(answer, is_tolerant ? &opening : NULL,
				    until);
			return false;
		}
		memmove(answer->held, answer->held + dropped,
			answer->held_count - dropped);
		answer->held_count -= dropped;
		if (found == NULL || !answer->is_reasoning) {
			return found != NULL;
		}
		answer->is_reasoning = false;
	}
}

/* One call read and given out: a stream's tool_calls delta of its index, or a whole answer's entry. False: not given
 * out, for the request's API takes no such call (server_messages_call). */
static bool call_given_out(struct chat_answer *answer, struct json_bytes name,
			   const struct byte_buffer *arguments)
{
	answer->read_call_count++;
	if (answer->request->is_messages) {
		const bool is_given =
			server_messages_call(answer, name, arguments);
		answer->call_count += is_given ? 1u : 0u;
		return is_given;
	}
	if (answer->request->is_responses) {
		server_responses_call(answer, name, arguments);
		answer->call_count++;
		return true;
	}
	struct byte_buffer *const target =
		answer->request->is_streamed ? &answer->output : &answer->calls;
	char call_identifier[CHAT_IDENTIFIER_CAPACITY + NUMBER_TEXT_CAPACITY] = {
		0
	};
	const int length = snprintf(call_identifier, sizeof(call_identifier),
				    "%s-%" PRIu32, answer->identifier,
				    answer->call_count);
	if (answer->request->is_streamed) {
		chunk_begin(answer);
		byte_buffer_text(target, "{\"tool_calls\":[{\"index\":");
		byte_buffer_number(target, answer->call_count);
		byte_buffer_text(target, ",");
	} else {
		byte_buffer_text(target, answer->call_count == 0 ? "{" : ",{");
	}
	byte_buffer_text(target, "\"id\":");
	byte_buffer_string(target, call_identifier,
			   length > 0 ? (size_t)length : 0);
	byte_buffer_text(target,
			 ",\"type\":\"function\",\"function\":{\"name\":");
	const char *const qualified = memmem(name.data, name.count,
					     NAMESPACE_SEPARATOR,
					     strlen(NAMESPACE_SEPARATOR));
	const size_t namespace_bytes =
		qualified != NULL ? (size_t)(qualified - name.data) : 0;
	const size_t bare_begin =
		qualified != NULL ?
			namespace_bytes + strlen(NAMESPACE_SEPARATOR) :
			0;
	byte_buffer_string(target, name.data + bare_begin,
			   name.count - bare_begin);
	byte_buffer_text(target, ",\"arguments\":");
	byte_buffer_string(target,
			   arguments->bytes != NULL ? arguments->bytes : "",
			   arguments->count);
	byte_buffer_text(target, "}");
	if (qualified != NULL) {
		byte_buffer_text(target, ",\"namespace\":");
		byte_buffer_string(target, name.data, namespace_bytes);
	}
	byte_buffer_text(target, "}");
	if (answer->request->is_streamed) {
		byte_buffer_text(target, "]}");
		chunk_end(answer, NULL);
	}
    answer->call_count++;
    return true;
}


/* Text of the answer that is no call: given out through the held bytes, as a whole. */
static void bytes_given_out_as_text(struct chat_answer *answer,
				    const char *bytes, size_t count)
{
	/* the tolerant reading keeps the given tail at the end of held */
	const size_t capacity =
		sizeof(answer->held) -
		(answer->request->is_calls_reference ?
			 0 :
			 answer->request->format->calls->held_tail_bytes);
	size_t taken = 0;
	answer->held_count = 0;
	for (bool is_last = false; !is_last;) {
		const size_t room = capacity - answer->held_count,
			     left = count - taken;
		const size_t piece = left < room ? left : room;
		memcpy(answer->held + answer->held_count,
		       bytes != NULL ? bytes + taken : "", piece);
		answer->held_count += (uint32_t)piece;
		taken += piece;
		is_last = taken == count;
		const uint32_t given =
			text_given_out(answer, answer->held_count, is_last);
		memmove(answer->held, answer->held + given,
			answer->held_count - given);
		answer->held_count -= given;
	}
	answer->held_count = 0;
}

/* The reading's sink: a call given out, one that the request's API does not take as a line of text, and text that is no
 * call given out through held, with the stray heads it formed with the content given before it. */
static void call_sunk(void *context, struct json_bytes name,
		      const struct byte_buffer *arguments)
{
	struct chat_answer *const answer = context;
	if (call_given_out(answer, name, arguments))
		return;
	if (answer->messages.text_open)
		bytes_given_out_as_text(answer, "\n", 1u);
	bytes_given_out_as_text(answer, name.data, name.count);
	bytes_given_out_as_text(answer, " ", 1u);
	bytes_given_out_as_text(answer, arguments->bytes, arguments->count);
}

static void text_sunk(void *context, const char *bytes, size_t count,
		      uint32_t stray_heads)
{
	struct chat_answer *const answer = context;
	answer->heads_as_text += stray_heads;
	bytes_given_out_as_text(answer, bytes, count);
}

/* The answer's block read on from where it stands, its calls and text given out. */
static void calls_read_tolerantly(struct chat_answer *answer, bool is_last,
				  bool is_limited)
{
	const struct model_tool_calls *const calls =
		answer->request->format->calls;
	const struct model_tool_calls_sink sink = { answer, call_sunk,
						    text_sunk,
						    &answer->is_finished };
	struct model_tool_calls_state state = {
		.read = answer->calls_block_read,
		.call_count = answer->read_call_count,
		.is_tolerant = answer->are_calls_malformed,
		.is_closed = answer->are_calls_closed
	};
	const bool is_short = calls->block_read(
		&answer->calls_block, answer->tool_names,
		answer->held + CHAT_HELD_CAPACITY - calls->held_tail_bytes,
		is_last, is_limited, &state, &sink);
	answer->output.is_short = answer->output.is_short || is_short;
	answer->calls_block_read = state.read;
	answer->are_calls_malformed = state.is_tolerant;
	answer->are_calls_closed = state.is_closed;
}

/* Malformed input is held until finish, never used to stop generation. Whole calls keep their indices and ids. */
static void calls_given_out(struct chat_answer *answer, bool is_last,
			    bool is_limited)
{
	if (!answer->request->is_calls_reference) {
		calls_read_tolerantly(answer, is_last, is_limited);
		return;
	}
	struct byte_buffer arguments = { 0 };
	struct json_bytes name = { NULL, 0 };
	uint32_t reading = MODEL_TOOL_CALL_WHOLE;
	while (!answer->are_calls_closed && !answer->are_calls_malformed &&
	       reading == MODEL_TOOL_CALL_WHOLE) {
		reading = answer->request->format->calls->call_read(
			&answer->calls_block, &answer->calls_block_read, &name,
			&arguments, is_last);
		answer->output.is_short = answer->output.is_short ||
					  arguments.is_short;
		if (reading == MODEL_TOOL_CALL_WHOLE) {
			(void)call_given_out(answer, name, &arguments);
		}
		answer->are_calls_closed = reading == MODEL_TOOL_CALLS_CLOSED;
		answer->are_calls_malformed = reading ==
					      MODEL_TOOL_CALLS_MALFORMED;
	}
	byte_buffer_free(&arguments);
}

/* With no calls, return the original block; otherwise only the unread suffix, never duplicating emitted calls. */
static void block_given_out_as_text(struct chat_answer *answer)
{
	const bool skips_closing =
		answer->read_call_count != 0 &&
		answer->calls_block_read < answer->calls_block.count &&
		answer->calls_block.bytes[answer->calls_block_read] ==
			answer->request->format->calls->reference_call_end;
	const size_t taken =
		answer->read_call_count == 0 ?
			0 :
			answer->calls_block_read +
				(skips_closing ?
					 1u :
					 0u); /* the emitted invoke's closing > */
	bytes_given_out_as_text(answer,
				answer->calls_block.bytes != NULL ?
					answer->calls_block.bytes + taken :
					NULL,
				answer->calls_block.count - taken);
}

void chat_answer_begin(struct chat_answer *answer,
		       const struct chat_request *request,
		       const char *model_name, const char *identifier,
		       int64_t created_seconds, uint32_t prompt_token_count)
{
    struct json_writer prefix = {answer->prefix, sizeof(answer->prefix), 0};
    char created[NUMBER_TEXT_CAPACITY] = {0};
    const int created_length = snprintf(created, sizeof(created), "%" PRId64, created_seconds);
    const char *const object = request->is_streamed ? ",\"object\":\"chat.completion.chunk\",\"created\":"
                                                    : ",\"object\":\"chat.completion\",\"created\":";
    answer->output = (struct byte_buffer){ answer->output.bytes, 0, 0,
					   answer->output.capacity, false };
    answer->reasoning = (struct byte_buffer){ answer->reasoning.bytes, 0, 0,
					      answer->reasoning.capacity,
					      false };
    answer->content = (struct byte_buffer){ answer->content.bytes, 0, 0,
					    answer->content.capacity, false };
    answer->calls_block = (struct byte_buffer){ answer->calls_block.bytes, 0, 0,
						answer->calls_block.capacity,
						false };
    answer->calls = (struct byte_buffer){ answer->calls.bytes, 0, 0,
					  answer->calls.capacity, false };
    answer->tool_names = NULL;
    answer->heads_as_text = 0;
    answer->request = request;
    answer->held_count = answer->completion_token_count = answer->call_count = answer->cached_token_count = 0;
    answer->read_call_count = 0;
    answer->reasoning_token_count = 0;
    answer->matched_stop = request->stop_count;
    answer->calls_block_read = 0;
    answer->prompt_token_count = prompt_token_count;
    answer->is_reasoning = request->reasoning_effort != 0;
    answer->is_calling = answer->are_calls_closed = answer->is_finished = false;
    answer->are_calls_malformed = false;
    answer->defers_stop_finish = answer->stop_matched = answer->has_draft_statistics = false;
    (void)snprintf(answer->identifier, sizeof(answer->identifier), "%s", identifier);
    if (request->is_messages) {
	    /* the name alone, for the message's own head */
	    json_write_string(&prefix,
			      (struct json_bytes){ model_name,
						   strlen(model_name) });
	    const bool fits = prefix.length <= prefix.capacity;
	    answer->prefix_count = fits ? prefix.length : 0;
	    server_messages_begin(answer);
	    answer->output.is_short = answer->output.is_short || !fits;
	    return;
    }
    if (request->is_responses) {
	    server_responses_begin(answer, model_name, created_seconds);
	    return;
    }
    answer->pending_responses_fields = NULL;
    json_write_bytes(&prefix, "{\"id\":", strlen("{\"id\":"));
    json_write_string(&prefix,
		      (struct json_bytes){ identifier, strlen(identifier) });
    json_write_bytes(&prefix, object, strlen(object));
    json_write_bytes(&prefix, created,
		     created_length > 0 ? (size_t)created_length : 0);
    json_write_bytes(&prefix, ",\"model\":", strlen(",\"model\":"));
    json_write_string(&prefix,
		      (struct json_bytes){ model_name, strlen(model_name) });
    json_write_bytes(&prefix, ",\"choices\":[", strlen(",\"choices\":["));
    answer->output.is_short = prefix.length > prefix.capacity;
    answer->prefix_count = answer->output.is_short ? 0 : prefix.length;
    if (request->is_streamed) {
	    byte_buffer_text(&answer->output, STREAM_HEAD);
	    chunk_begin(answer);
	    byte_buffer_text(&answer->output,
			     "{\"role\":\"assistant\",\"content\":\"\"}");
	    chunk_end(answer, NULL);
    }
}

bool chat_answer_token_control(struct chat_answer *answer, const char *bytes,
			       uint32_t byte_count, bool closes_reasoning)
{
    if (answer->is_finished || answer->stop_matched) {
        return false;
    }
    answer->completion_token_count++;
    if (closes_reasoning && answer->request->thinking_budget != 0 &&
	answer->is_reasoning) {
	    (void)text_given_out(answer, answer->held_count, true);
	    answer->held_count = 0;
	    answer->is_reasoning = false;
	    return false;
    }

    if (answer->is_calling) {
	    byte_buffer_write(&answer->calls_block, bytes, byte_count);
    } else if (byte_count >
	       CHAT_HELD_CAPACITY -
		       answer->held_count) { /* a token's bytes and a tail fit */
	    answer->output.is_short = true;
	    return false;
    } else {
	    if (byte_count != 0) {
		    memcpy(answer->held + answer->held_count, bytes,
			   byte_count);
	    }
	    answer->held_count += byte_count;
    }
    bool is_stopped = !answer->is_calling && held_released(answer, false);
    if (answer->is_calling) {
	    calls_given_out(
		    answer, false,
		    false); /* a closed block ends the answer: only the end token may follow */
	    answer->output.is_short = answer->output.is_short ||
				      answer->calls_block.is_short;
	    is_stopped = answer->are_calls_closed;
    }
    if (answer->request->is_messages && answer->is_finished) {
	    return true; /* a protocol output failure also cancels the owned command */
    }
    if (is_stopped) {
        answer->held_count = 0;
        answer->stop_matched = true;
        if (!answer->defers_stop_finish) {
		chat_answer_finish(answer, "stop");
	}
    }
    return is_stopped;
}

bool chat_answer_token(struct chat_answer *answer, const char *bytes,
		       uint32_t byte_count)
{
	return chat_answer_token_control(answer, bytes, byte_count, false);
}

void chat_answer_finish(struct chat_answer *answer, const char *finish_reason)
{
	struct byte_buffer *const output = &answer->output;
	if (answer->is_finished) {
		return;
	}
    if (!answer->is_calling) {
	    /* A stop held back only by a head the end cut (the tolerant reading's wait) still ends the answer. */
	    answer->stop_matched = held_released(answer, true) ||
				   answer->stop_matched;
    }
    if (answer->is_calling && !answer->request->is_calls_reference) {
	    calls_given_out(answer, true,
			    !answer->stop_matched &&
				    strcmp(finish_reason, "length") == 0);
	    if (answer->read_call_count == 0) {
		    bytes_given_out_as_text(answer, answer->calls_block.bytes,
					    answer->are_calls_closed ?
						    answer->calls_block_read :
						    answer->calls_block.count);
	    }
    } else if (answer->is_calling) {
	    answer->are_calls_malformed =
		    false; /* reparse the held suffix at EOS or the token limit */
	    calls_given_out(answer, true, false);
	    if (answer->read_call_count == 0 ||
		(!answer->request->is_messages && !answer->are_calls_closed &&
		 answer->calls_block_read < answer->calls_block.count)) {
		    block_given_out_as_text(answer);
	    }
    }
    const char *const stopped_reason = answer->stop_matched ? "stop" : finish_reason;
    const char *const reason = answer->call_count != 0 && strcmp(stopped_reason, "stop") == 0 ? "tool_calls"
                                                                                           : stopped_reason;
    answer->is_finished = true;
    if (output->is_short)
	    return; /* a new body would hide it: the connection closes */
    if (answer->request->is_messages) {
	    server_messages_finish(answer, reason);
	    return;
    }
    if (answer->request->is_responses) {
	    server_responses_finish(answer, reason);
	    return;
    }
    if (answer->request->is_streamed) {
        chunk_begin(answer);
	byte_buffer_text(output, "{}");
	chunk_end(answer, reason);
	if (answer->request->includes_usage) {
		byte_buffer_text(output, "data: ");
		byte_buffer_write(output, answer->prefix, answer->prefix_count);
		byte_buffer_text(output, "],");
		usage_write(answer);
		byte_buffer_text(output, "}\n\n");
	}
	byte_buffer_text(output, "data: [DONE]\n\n");
	return;
    }
    const bool is_short = output->is_short || answer->reasoning.is_short || answer->content.is_short ||
                          answer->calls_block.is_short || answer->calls.is_short;
    body_begin(output);
    byte_buffer_write(output, answer->prefix, answer->prefix_count);
    byte_buffer_text(
	    output,
	    "{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    byte_buffer_string(
	    output, answer->content.bytes != NULL ? answer->content.bytes : "",
	    answer->content.count);
    if (answer->request->reasoning_effort != 0) {
	    byte_buffer_text(output, ",\"reasoning_content\":");
	    byte_buffer_string(output,
			       answer->reasoning.bytes != NULL ?
				       answer->reasoning.bytes :
				       "",
			       answer->reasoning.count);
    }
    if (answer->call_count != 0) {
	    byte_buffer_text(output, ",\"tool_calls\":[");
	    byte_buffer_write(output, answer->calls.bytes, answer->calls.count);
	    byte_buffer_text(output, "]");
    }
    byte_buffer_text(output, "},\"finish_reason\":\"");
    byte_buffer_text(output, reason);
    byte_buffer_text(output, "\"}],");
    usage_write(answer);
    byte_buffer_text(output, "}\n");
    output->is_short = output->is_short || is_short;
    head_put(output, HTTP_OK, "");
}

const char *chat_answer_failure(const struct chat_answer *answer)
{
	return answer->is_format_unmet	  ? CHAT_FORMAT_UNMET :
	       answer->is_engine_failed	  ? CHAT_ENGINE_FAILED :
	       answer->is_server_stopping ? CHAT_SERVER_STOPPING :
					    CHAT_REQUEST_FAILED;
}

void chat_answer_fail(struct chat_answer *answer)
{
	if (answer->request->is_messages) {
		if (!answer->is_finished)
			server_messages_fail(answer);
		return;
	}
	if (answer->request->is_responses) {
		server_responses_fail(answer);
		return;
	}
	const struct chat_refusal refusal = {
		HTTP_SERVER_ERROR, chat_answer_failure(answer),
		answer->is_format_unmet ? CHAT_FORMAT_UNMET_CODE : NULL, 0, 0
	};
	if (!answer->is_finished && answer->request->is_streamed) {
		byte_buffer_text(&answer->output,
				 "data: {\"error\":{\"message\":\"");
		byte_buffer_text(&answer->output, chat_answer_failure(answer));
		byte_buffer_text(
			&answer->output,
			answer->is_format_unmet ?
				"\",\"type\":\"server_error\",\"param\":null,"
				"\"code\":\"" CHAT_FORMAT_UNMET_CODE
				"\"}}\n\n" :
				"\",\"type\":\"server_error\",\"param\":null,\"code\":null}}\n\n");
	} else if (!answer->is_finished) {
		chat_refusal_write(&answer->output, &refusal, NULL,
				   CHAT_ROUTE_COMPLETIONS);
	}
    answer->is_finished = true;
}

void chat_answer_repairs(const struct chat_answer *answer, bool is_limited,
			 uint32_t repairs[MODEL_PROMPT_MOST_REPAIR_KINDS])
{
	const struct chat_request *const request = answer->request;
	const struct byte_buffer *const block = &answer->calls_block;
	memset(repairs, 0, MODEL_PROMPT_MOST_REPAIR_KINDS * sizeof(*repairs));
	if (request == NULL || !answer->is_finished) {
		return;
	}
	const struct model_tool_calls *const calls = request->format->calls;
	repairs[calls->repair_stray] = answer->heads_as_text;
	if (answer->is_calling &&
	    (request->is_calls_reference || answer->read_call_count == 0)) {
		repairs[calls->repair_as_text] =
			answer->read_call_count == 0 ||
					(!request->is_messages &&
					 !answer->are_calls_closed &&
					 answer->calls_block_read <
						 block->count) ?
				1u :
				0u;
		return;
	}
	if (!answer->is_calling) {
		return;
	}
	calls->block_repairs(block, answer->tool_names,
			     is_limited && !answer->stop_matched, repairs);
}

void chat_answer_free(struct chat_answer *answer)
{
	server_messages_free(answer);
	server_responses_free(answer);
	answer->pending_responses_fields = NULL;
	byte_buffer_free(&answer->output);
	byte_buffer_free(&answer->reasoning);
	byte_buffer_free(&answer->content);
	byte_buffer_free(&answer->calls_block);
	byte_buffer_free(&answer->calls);
}

