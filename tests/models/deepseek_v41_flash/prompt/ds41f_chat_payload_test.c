/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Template provenance and literal payload token ids, on byte-only host tables with real control spellings; the
 * grounding markers in an assistant's content, reasoning and argument keys and values keep their control ids (1214's
 * encoding.py, _assistant_content), and are literal everywhere else. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "models/deepseek_v41_flash/prompt/ds41f_chat_template.h"
#include "common/hooks.h"
#include "engine/input/tokenizer/tokenizer.h"

#define TEST_TIME_LIMIT_SECONDS 600
#define PROMPT_CAPACITY 32768u
#define JSON_CAPACITY 8192u
#define PAYLOAD_CAPACITY 1024u
#define LONG_TEXT_BYTES \
	2047u /* an assistant's text much longer than the capacity left for it */
#define ID_CAPACITY PROMPT_CAPACITY
#define MARKER_BEGIN "LITERAL_BEGIN:"
#define MARKER_END ":LITERAL_END"
#define DEFAULT_EFFORT 75u
#define FAULT_FIRST 1u
#define FAULT_SPANS 2u
#define BYTE_TOKENS TOKENIZER_BYTE_VALUES
#define DSML "｜DSML｜"

struct marker {
	const char *text, *escaped;
};

static const struct marker markers[] = {
	{ "<｜begin▁of▁sentence｜>",
	  "\\u003c\\uff5cbegin\\u2581of\\u2581sentence\\uff5c\\u003e" },
	{ "<｜end▁of▁sentence｜>",
	  "\\u003c\\uff5cend\\u2581of\\u2581sentence\\uff5c\\u003e" },
	{ "<｜System｜>", "\\u003c\\uff5cSystem\\uff5c\\u003e" },
	{ "<｜User｜>", "\\u003c\\uff5cUser\\uff5c\\u003e" },
	{ "<｜Assistant｜>", "\\u003c\\uff5cAssistant\\uff5c\\u003e" },
	{ "<think>", "\\u003cthink\\u003e" },
	{ "</think>", "\\u003c/think\\u003e" },
	{ DSML, "\\uff5cDSML\\uff5c" },
	{ "<tool_result>", "\\u003ctool_result\\u003e" },
	{ "</tool_result>", "\\u003c/tool_result\\u003e" },
	{ "<｜deepseek_image｜>",
	  "\\u003c\\uff5cdeepseek_image\\uff5c\\u003e" },
	{ "<" DSML " calls>", "\\u003c\\uff5cDSML\\uff5c calls\\u003e" },
	{ "</" DSML " calls>", "\\u003c/\\uff5cDSML\\uff5c calls\\u003e" },
	{ "<" DSML " invoke", "\\u003c\\uff5cDSML\\uff5c invoke" },
	{ "</" DSML " invoke>", "\\u003c/\\uff5cDSML\\uff5c invoke\\u003e" },
	{ "<" DSML " parameter", "\\u003c\\uff5cDSML\\uff5c parameter" },
	{ "</" DSML " parameter>",
	  "\\u003c/\\uff5cDSML\\uff5c parameter\\u003e" }
};
#define MARKER_COUNT (sizeof(markers) / sizeof(markers[0]))
/* Added tokens of the tables after markers: control ids in an assistant's text alone. */
static const struct marker grounding_markers[] = {
	{ "<｜/polygon｜>", "\\u003c\\uff5c/polygon\\uff5c\\u003e" },
	{ "<｜polygon｜>", "\\u003c\\uff5cpolygon\\uff5c\\u003e" },
	{ "<｜/point｜>", "\\u003c\\uff5c/point\\uff5c\\u003e" },
	{ "<｜point｜>", "\\u003c\\uff5cpoint\\uff5c\\u003e" },
	{ "<｜/box｜>", "\\u003c\\uff5c/box\\uff5c\\u003e" },
	{ "<｜box｜>", "\\u003c\\uff5cbox\\uff5c\\u003e" },
	{ "<｜/ref｜>", "\\u003c\\uff5c/ref\\uff5c\\u003e" },
	{ "<｜ref｜>", "\\u003c\\uff5cref\\uff5c\\u003e" }
};
#define GROUNDING_COUNT \
	(sizeof(grounding_markers) / sizeof(grounding_markers[0]))
#define ADDED_TOKEN_COUNT (MARKER_COUNT + GROUNDING_COUNT)
#define FIRST_GROUNDING_TOKEN (BYTE_TOKENS + (uint32_t)MARKER_COUNT)

static int failures;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

/* An added token's spelling: markers', then grounding_markers'. */
static const char *added_text(size_t index)
{
	return index < MARKER_COUNT ?
		       markers[index].text :
		       grounding_markers[index - MARKER_COUNT].text;
}

static bool is_grounding_token(uint32_t token)
{
	return token >= FIRST_GROUNDING_TOKEN &&
	       token < FIRST_GROUNDING_TOKEN + (uint32_t)GROUNDING_COUNT;
}

/* No merge can make a control id. Every ordinary piece is exactly its byte ids, independently of the splits. */
static void *open_tables(struct text_tokenizer **tokenizer)
{
	const uint32_t vocabulary = BYTE_TOKENS + (uint32_t)ADDED_TOKEN_COUNT;
	uint32_t token_bytes = BYTE_TOKENS;
	for (size_t index = 0; index < ADDED_TOKEN_COUNT; index++) {
		token_bytes += (uint32_t)strlen(added_text(index));
	}
	struct tokenizer_tables_header header = {
		.format_version = TOKENIZER_TABLES_FORMAT_VERSION,
		.vocabulary_size = vocabulary,
		.added_token_count = (uint32_t)ADDED_TOKEN_COUNT,
		.class_block_count = 1,
		.token_byte_count = token_bytes
	};
	memcpy(header.magic, TOKENIZER_TABLES_MAGIC, sizeof(header.magic));
	const size_t bytes =
		sizeof(header) +
		((size_t)vocabulary + ADDED_TOKEN_COUNT + BYTE_TOKENS) *
			sizeof(uint32_t) +
		TOKENIZER_CLASS_BLOCK_COUNT * sizeof(uint16_t) +
		TOKENIZER_CLASS_BLOCK_CODE_POINTS + token_bytes;
	unsigned char *const tables = calloc(1, bytes);
	if (tables == NULL) {
		expect(false, "literal token tables allocate");
		return NULL;
	}
	memcpy(tables, &header, sizeof(header));
	unsigned char *cursor = tables + sizeof(header);
	uint32_t end = 0;
	for (uint32_t token = 0; token < vocabulary;
	     token++, cursor += sizeof(end)) {
		end += token < BYTE_TOKENS ? 1u :
					     (uint32_t)strlen(added_text(
						     token - BYTE_TOKENS));
		memcpy(cursor, &end, sizeof(end));
	}
	for (uint32_t index = 0; index < ADDED_TOKEN_COUNT;
	     index++, cursor += sizeof(uint32_t)) {
		const uint32_t token = BYTE_TOKENS + index;
		memcpy(cursor, &token, sizeof(token));
	}
	for (uint32_t token = 0; token < BYTE_TOKENS;
	     token++, cursor += sizeof(token)) {
		memcpy(cursor, &token, sizeof(token));
	}
	cursor += TOKENIZER_CLASS_BLOCK_COUNT * sizeof(uint16_t) +
		  TOKENIZER_CLASS_BLOCK_CODE_POINTS;
	for (uint32_t token = 0; token < BYTE_TOKENS; token++) {
		*cursor++ = (unsigned char)token;
	}
	for (size_t index = 0; index < ADDED_TOKEN_COUNT; index++) {
		const size_t length = strlen(added_text(index));
		memcpy(cursor, added_text(index), length);
		cursor += length;
	}
	if (tokenizer_open(tables, bytes, tokenizer) != STATUS_OK) {
		expect(false, "literal token tables open");
		free(tables);
		return NULL;
	}
	return tables;
}

static bool contains(const struct model_prompt_spans *trusted, size_t position)
{
	for (uint32_t index = 0; index < trusted->count; index++) {
		if (trusted->spans[index].begin <= position &&
		    position < trusted->spans[index].end) {
			return true;
		}
	}
	return false;
}

/* Independent oracle: raw encoding is unchanged; added ids located inside the known, anchored payload expand
 * into their exact byte ids, but for the grounding markers' when keeps_grounding (an assistant's text), which keep
 * their ids and alone of the payload's bytes are trusted. This does not infer payload provenance from the
 * renderer's returned spans. */
static void check_prompt_with(const struct text_tokenizer *tokenizer,
			      struct tokenizer_cache *cache,
			      const char *messages, const char *tools,
			      const struct model_prompt_options *options,
			      bool has_payload, bool keeps_grounding)
{
	static char prompt[PROMPT_CAPACITY], reference[PROMPT_CAPACITY];
	static uint32_t raw[ID_CAPACITY], expected[ID_CAPACITY],
		actual[ID_CAPACITY];
	static bool literal[PROMPT_CAPACITY], kept[PROMPT_CAPACITY];
	struct model_prompt_spans trusted = { 0 };
	size_t length = 0, reference_length = 0;
	const size_t tool_bytes = tools == NULL ? 0 : strlen(tools);
	const result_status rendered = ds41f_chat_template_render_spans(
		messages, strlen(messages), tools, tool_bytes, options, prompt,
		sizeof(prompt), &length, &trusted);
	expect(rendered == STATUS_OK,
	       "literal payloads render without refusal");
	if (rendered != STATUS_OK) {
		return;
	}
	const result_status raw_rendered = ds41f_chat_template_render(
		messages, strlen(messages), tools, tool_bytes, options,
		reference, sizeof(reference), &reference_length);
	const bool has_image_text =
		memmem(prompt, length,
		       MARKER_BEGIN "<｜deepseek_image｜>" MARKER_END,
		       strlen(MARKER_BEGIN
			      "<｜deepseek_image｜>" MARKER_END)) != NULL;
	expect((raw_rendered == STATUS_OK && reference_length == length &&
		memcmp(reference, prompt, length) == 0) ||
		       (has_image_text &&
			raw_rendered == STATUS_INVALID_ARGUMENT),
	       "prompt bytes stay exact; old raw rendering alone refuses image-placeholder text");
	memset(literal, 0, length);
	memset(kept, 0, length);
	size_t payloads = 0;
	for (size_t position = 0; position < length;) {
		const char *const begin =
			memmem(prompt + position, length - position,
			       MARKER_BEGIN, strlen(MARKER_BEGIN));
		if (begin == NULL) {
			break;
		}
		const char *const end =
			memmem(begin, length - (size_t)(begin - prompt),
			       MARKER_END, strlen(MARKER_END));
		expect(end != NULL, "every anchored payload is complete");
		if (end == NULL) {
			break;
		}
		const size_t first = (size_t)(begin - prompt),
			     after = (size_t)(end - prompt) +
				     strlen(MARKER_END);
		for (size_t byte = first; byte < after; byte++) {
			literal[byte] = true;
		}
		payloads++;
		position = after;
	}
	expect((payloads != 0) == has_payload && trusted.count > 0,
	       "fixture reaches its payload and retains template delimiters");
	uint32_t raw_count = 0, expected_count = 0, actual_count = 0;
	expect(tokenizer_encode(tokenizer, prompt, length, raw, ID_CAPACITY,
				&raw_count) == STATUS_OK,
	       "raw prompt tokenization keeps added-token behavior");
	size_t position = 0;
	for (uint32_t index = 0; index < raw_count; index++) {
		const char *bytes = NULL;
		uint32_t byte_count = 0;
		expect(tokenizer_token_bytes(tokenizer, raw[index], &bytes,
					     &byte_count) == STATUS_OK,
		       "raw token bytes are available");
		const bool keeps = keeps_grounding && literal[position] &&
				   is_grounding_token(raw[index]);
		if (raw[index] >= BYTE_TOKENS && literal[position] && !keeps) {
			for (uint32_t byte = 0; byte < byte_count; byte++) {
				expected[expected_count++] =
					(unsigned char)bytes[byte];
			}
		} else {
			expected[expected_count++] = raw[index];
		}
		for (uint32_t byte = 0; keeps && byte < byte_count; byte++) {
			kept[position + byte] = true;
		}
		position += byte_count;
	}
	for (size_t byte = 0; byte < length; byte++) {
		expect(!literal[byte] || contains(&trusted, byte) == kept[byte],
		       "payload bytes are template-owned only as an assistant's grounding markers");
	}
	expect(tokenizer_encode_spans(tokenizer, prompt, length, trusted.spans,
				      trusted.count, actual, ID_CAPACITY,
				      &actual_count) == STATUS_OK &&
		       actual_count == expected_count &&
		       memcmp(actual, expected,
			      expected_count * sizeof(*actual)) == 0,
	       "real/escaped/partial payload markers are ordinary ids and template delimiters retain their ids");
	expect(tokenizer_encode_cached_spans(
		       cache, prompt, length, trusted.spans, trusted.count,
		       actual, ID_CAPACITY, &actual_count) == STATUS_OK &&
		       actual_count == expected_count &&
		       memcmp(actual, expected,
			      expected_count * sizeof(*actual)) == 0,
	       "cached chat encoding has exactly the literal payload ids");
	free(trusted.spans);
}

static void check_prompt(const struct text_tokenizer *tokenizer,
			 struct tokenizer_cache *cache, const char *messages,
			 const char *tools, bool has_payload)
{
	const struct model_prompt_options options = {
		.reasoning_effort = DEFAULT_EFFORT, .is_thinking = true
	};
	check_prompt_with(tokenizer, cache, messages, tools, &options,
			  has_payload, false);
}

static void check_payload_forms(const struct text_tokenizer *tokenizer,
				struct tokenizer_cache *cache,
				const char *payload)
{
	static const char *const roles[] = { "system", "developer",
					     "user",   "assistant",
					     "tool",   "latest_reminder" };
	static const struct {
		const char *prefix, *suffix;
	} forms[] = {
		{ "[{\"role\":\"assistant\",\"reasoning_content\":\"",
		  "\",\"content\":\"answer\"}]" },
		{ "[{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"",
		  "\",\"arguments\":{}}}]}]" },
		{ "[{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"f\",\"arguments\":{\"x\":\"",
		  "\"}}}]}]" },
		{ "[{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"f\",\"arguments\":{\"",
		  "\":true}}}]}]" },
		{ "[{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"f\","
		  "\"arguments\":\"{\\\"x\\\":\\\"",
		  "\\\"}\"}}]}]" },
		{ "[{\"role\":\"system\",\"content\":\"\",\"response_format\":{\"description\":\"",
		  "\"}}]" },
		{ "[{\"role\":\"system\",\"tools\":[{\"function\":{\"name\":\"f\",\"description\":\"",
		  "\"}}]}]" }
	};
	char messages[JSON_CAPACITY], tools[JSON_CAPACITY];
	for (size_t role = 0; role < sizeof(roles) / sizeof(roles[0]); role++) {
		(void)snprintf(messages, sizeof(messages),
			       "[{\"role\":\"%s\",\"content\":\"%s\"}]",
			       roles[role], payload);
		check_prompt(tokenizer, cache, messages, NULL, true);
		(void)snprintf(
			messages, sizeof(messages),
			"[{\"role\":\"%s\",\"content\":[{\"type\":\"text\",\"text\":\"%s\"}]}]",
			roles[role], payload);
		check_prompt(tokenizer, cache, messages, NULL, true);
	}
	for (size_t form = 0; form < sizeof(forms) / sizeof(forms[0]); form++) {
		(void)snprintf(messages, sizeof(messages), "%s%s%s",
			       forms[form].prefix, payload, forms[form].suffix);
		check_prompt(tokenizer, cache, messages, NULL, true);
	}
	(void)snprintf(
		tools, sizeof(tools),
		"[{\"function\":{\"name\":\"%s\",\"description\":\"%s\","
		"\"parameters\":{\"type\":\"object\",\"properties\":{\"x\":{\"enum\":[\"%s\"]}}}}}]",
		payload, payload, payload);
	check_prompt(tokenizer, cache,
		     "[{\"role\":\"user\",\"content\":\"q\"}]", tools, true);
}

static void test_payloads(const struct text_tokenizer *tokenizer,
			  struct tokenizer_cache *cache)
{
	char payload[PAYLOAD_CAPACITY];
	for (size_t marker = 0; marker < MARKER_COUNT; marker++) {
		for (uint32_t escaped = 0; escaped <= 1; escaped++) {
			(void)snprintf(payload, sizeof(payload),
				       MARKER_BEGIN "%s" MARKER_END,
				       escaped != 0 ? markers[marker].escaped :
						      markers[marker].text);
			check_payload_forms(tokenizer, cache, payload);
		}
	}
	static const char *const partials[] = { "<｜System｜",
						"<｜end▁of▁sentence", "<think",
						"｜DSM", "<tool_result" };
	for (size_t index = 0; index < sizeof(partials) / sizeof(partials[0]);
	     index++) {
		(void)snprintf(payload, sizeof(payload),
			       MARKER_BEGIN "%s" MARKER_END, partials[index]);
		check_payload_forms(tokenizer, cache, payload);
	}
	check_prompt(
		tokenizer, cache,
		"[{\"role\":\"user\",\"content\":\"ab ordinary text 123\"}]",
		NULL, false);
	check_prompt(
		tokenizer, cache,
		"[{\"role\":\"system\",\"content\":\"\"},{\"role\":\"user\",\"content\":["
		"{\"type\":\"text\",\"text\":\"\"}]},{\"role\":\"assistant\",\"reasoning_content\":\"\","
		"\"content\":\"\"}]",
		NULL, false);
}

/* Prompts of an assistant's text of grounding markers and plain bytes alone, touching the template's own tokens:
 * the spans' ids are raw encoding's (every added spelling a control id, as 1017's encoder). */
static void check_raw_ids(const struct text_tokenizer *tokenizer,
			  struct tokenizer_cache *cache, const char *messages)
{
	static char prompt[PROMPT_CAPACITY];
	static uint32_t raw[ID_CAPACITY], actual[ID_CAPACITY];
	const struct model_prompt_options options = {
		.reasoning_effort = DEFAULT_EFFORT, .is_thinking = true
	};
	struct model_prompt_spans trusted = { 0 };
	size_t length = 0;
	uint32_t raw_count = 0, actual_count = 0;
	expect(ds41f_chat_template_render_spans(
		       messages, strlen(messages), NULL, 0, &options, prompt,
		       sizeof(prompt), &length, &trusted) == STATUS_OK &&
		       tokenizer_encode(tokenizer, prompt, length, raw,
					ID_CAPACITY, &raw_count) == STATUS_OK,
	       "an assistant's grounding markers render and encode");
	expect(tokenizer_encode_spans(tokenizer, prompt, length, trusted.spans,
				      trusted.count, actual, ID_CAPACITY,
				      &actual_count) == STATUS_OK &&
		       actual_count == raw_count &&
		       memcmp(actual, raw, raw_count * sizeof(*raw)) == 0 &&
		       tokenizer_encode_cached_spans(
			       cache, prompt, length, trusted.spans,
			       trusted.count, actual, ID_CAPACITY,
			       &actual_count) == STATUS_OK &&
		       actual_count == raw_count &&
		       memcmp(actual, raw, raw_count * sizeof(*raw)) == 0,
	       "adjacent, nested and cut grounding markers touching template tokens have raw encoding's ids");
	free(trusted.spans);
}

/* Each grounding marker, as it is and JSON-escaped, in every assistant site (kept) and every other site (literal),
 * then their adjacency, merges with the template's spans, and the capacity. */
static void test_grounding(const struct text_tokenizer *tokenizer,
			   struct tokenizer_cache *cache)
{
	static const struct {
		const char *prefix, *suffix;
		bool is_kept, is_continued;
	} forms[] = {
		{ "[{\"role\":\"assistant\",\"content\":\"", "\"}]", true,
		  false },
		{ "[{\"role\":\"assistant\",\"content\":[{\"type\":\"text\",\"text\":\"",
		  "\"}]}]", true, false },
		{ "[{\"role\":\"assistant\",\"reasoning_content\":\"",
		  "\",\"content\":\"answer\"}]", true, false },
		{ "[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":\"",
		  "\"}]", true, true },
		{ "[{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"f\",\"arguments\":{\"",
		  "\":true}}}]}]", true, false },
		{ "[{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"f\",\"arguments\":{\"x\":\"",
		  "\"}}}]}]", true, false },
		{ "[{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"f\",\"arguments\":{\"x\":[\"",
		  "\"]}}}]}]", true, false },
		{ "[{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"f\","
		  "\"arguments\":\"{\\\"x\\\":\\\"",
		  "\\\"}\"}}]}]", true, false },
		{ "[{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"f\",\"arguments\":\"",
		  "\"}}]}]", true, false },
		{ "[{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"",
		  "\",\"arguments\":{}}}]}]", false, false },
		{ "[{\"role\":\"user\",\"content\":\"", "\"}]", false, false },
		{ "[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"",
		  "\"}]}]", false, false },
		{ "[{\"role\":\"system\",\"content\":\"", "\"}]", false,
		  false },
		{ "[{\"role\":\"developer\",\"content\":\"", "\"}]", false,
		  false },
		{ "[{\"role\":\"tool\",\"content\":\"", "\"}]", false, false },
		{ "[{\"role\":\"latest_reminder\",\"content\":\"", "\"}]",
		  false, false },
		{ "[{\"role\":\"system\",\"content\":\"\",\"response_format\":{\"description\":\"",
		  "\"}}]", false, false },
		{ "[{\"role\":\"system\",\"tools\":[{\"function\":{\"name\":\"f\",\"description\":\"",
		  "\"}}]}]", false, false },
		/* after an assistant's text, the user's and the tool's text stay literal */
		{ "[{\"role\":\"assistant\",\"content\":\"a\"},{\"role\":\"user\",\"content\":\"",
		  "\"}]", false, false },
		{ "[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":\"a\",\"tool_calls\":"
		  "[{\"id\":\"c\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]},"
		  "{\"role\":\"tool\",\"tool_call_id\":\"c\",\"content\":\"",
		  "\"}]", false, false }
	};
	char payload[PAYLOAD_CAPACITY], messages[JSON_CAPACITY];
	for (size_t marker = 0; marker < GROUNDING_COUNT; marker++) {
		for (uint32_t escaped = 0; escaped <= 1; escaped++) {
			(void)snprintf(
				payload, sizeof(payload),
				MARKER_BEGIN "%s" MARKER_END,
				escaped != 0 ?
					grounding_markers[marker].escaped :
					grounding_markers[marker].text);
			for (size_t form = 0;
			     form < sizeof(forms) / sizeof(forms[0]); form++) {
				const struct model_prompt_options options = {
					.reasoning_effort = DEFAULT_EFFORT,
					.is_thinking = true,
					.continues_final_message =
						forms[form].is_continued
				};
				(void)snprintf(messages, sizeof(messages),
					       "%s%s%s", forms[form].prefix,
					       payload, forms[form].suffix);
				check_prompt_with(tokenizer, cache, messages,
						  NULL, &options, true,
						  forms[form].is_kept);
			}
		}
		(void)snprintf(
			messages, sizeof(messages),
			"[{\"role\":\"user\",\"content\":\"q\",\"tool_calls\":[{\"function\":{\"name\":\"f\","
			"\"arguments\":{\"x\":\"" MARKER_BEGIN "%s" MARKER_END
			"\"}}}]}]",
			grounding_markers[marker].text);
		check_prompt(tokenizer, cache, messages, NULL, false);
	}
	const struct model_prompt_options thinking = {
		.reasoning_effort = DEFAULT_EFFORT, .is_thinking = true
	};
	check_prompt_with(tokenizer, cache,
			  "[{\"role\":\"assistant\",\"content\":\"" MARKER_BEGIN
			  "<｜box｜><｜User｜><think>" MARKER_END "\"}]",
			  NULL, &thinking, true, true);
	static const char *const adjacent[] = {
		"[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":\"<｜ref｜>x<｜/ref｜>\"}]",
		"[{\"role\":\"assistant\",\"content\":\"<｜box｜><｜/box｜><｜point｜><｜/point｜>\"}]",
		"[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"reasoning_content\":\"<｜polygon｜>\","
		"\"content\":\"<｜/polygon｜>\"}]",
		"[{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"f\",\"arguments\":"
		"{\"<｜box｜>\":\"<｜/box｜>\",\"<｜ref｜>\":[\"<｜/ref｜>\"]}}}]}]",
		"[{\"role\":\"assistant\",\"content\":\"<｜<｜box｜><｜box<｜box｜<｜/box｜>>\"}]"
	};
	for (size_t index = 0; index < sizeof(adjacent) / sizeof(adjacent[0]);
	     index++) {
		check_raw_ids(tokenizer, cache, adjacent[index]);
	}
	/* An assistant's text that crosses the capacity, rendered into a heap buffer of exactly that capacity: its
	 * markers are not searched past the buffer's end (the sanitized builds see any read there). */
	static char long_text[JSON_CAPACITY], prompt[PROMPT_CAPACITY];
	memset(long_text, 'a', LONG_TEXT_BYTES);
	(void)snprintf(
		messages, sizeof(messages),
		"[{\"role\":\"assistant\",\"content\":\"%.*s<｜box｜>\"}]",
		(int)LONG_TEXT_BYTES, long_text);
	struct model_prompt_spans trusted = { 0 };
	size_t length = 0, cut = SIZE_MAX;
	expect(ds41f_chat_template_render_spans(
		       messages, strlen(messages), NULL, 0, &thinking, prompt,
		       sizeof(prompt), &length, &trusted) == STATUS_OK &&
		       length > LONG_TEXT_BYTES,
	       "an assistant's long text renders");
	free(trusted.spans);
	trusted = (struct model_prompt_spans){ 0 };
	const char *const text_begin =
		memmem(prompt, length, long_text, LONG_TEXT_BYTES);
	const size_t capacity =
		text_begin != NULL ? (size_t)(text_begin - prompt) + 1u : 1u;
	char *const exact = malloc(capacity);
	expect(exact != NULL && text_begin != NULL &&
		       ds41f_chat_template_render_spans(
			       messages, strlen(messages), NULL, 0, &thinking,
			       exact, capacity, &cut,
			       &trusted) == STATUS_UNSUPPORTED &&
		       cut == SIZE_MAX && trusted.spans == NULL &&
		       trusted.count == 0,
	       "grounding markers past the capacity are not read, and the outputs stay unchanged");
	free(exact);
}

static void test_span_contract(const struct text_tokenizer *tokenizer,
			       struct tokenizer_cache *cache)
{
	static const char text[] = "<think>";
	enum { SPLIT = 3, SPAN_PAIR = 2 };
	const struct tokenizer_span whole = { 0, sizeof(text) - 1u };
	const struct tokenizer_span split[SPAN_PAIR] = {
		{ 0, SPLIT }, { SPLIT, sizeof(text) - 1u }
	};
	const struct tokenizer_span overlap[SPAN_PAIR] = {
		{ 0, SPLIT }, { SPLIT - 1u, sizeof(text) - 1u }
	};
	const struct tokenizer_span outside = { 0, sizeof(text) };
	uint32_t ids[ID_CAPACITY] = { 0 }, count = 0;
	expect(tokenizer_encode_cached_spans(cache, text, strlen(text), &whole,
					     1, ids, ID_CAPACITY,
					     &count) == STATUS_OK &&
		       count == 1 && ids[0] >= BYTE_TOKENS,
	       "a complete trusted marker emits its control id");
	expect(tokenizer_encode_cached_spans(cache, text, strlen(text), split,
					     SPAN_PAIR, ids, ID_CAPACITY,
					     &count) == STATUS_OK &&
		       count == strlen(text),
	       "a marker crossing two adjacent trusted spans is literal even after a trusted cache hit");
	expect(tokenizer_encode_cached_spans(cache, text, strlen(text), NULL, 0,
					     ids, ID_CAPACITY,
					     &count) == STATUS_OK &&
		       count == strlen(text),
	       "the same cached text with no trusted span becomes literal");
	expect(tokenizer_encode_cached(cache, text, strlen(text), ids,
				       ID_CAPACITY, &count) == STATUS_OK &&
		       count == 1 && ids[0] >= BYTE_TOKENS,
	       "raw cache use restores today's complete marker behavior");
	count = UINT32_MAX;
	expect(tokenizer_encode_spans(tokenizer, text, strlen(text), NULL, 1,
				      ids, ID_CAPACITY,
				      &count) == STATUS_INVALID_ARGUMENT &&
		       tokenizer_encode_spans(tokenizer, text, strlen(text),
					      overlap, SPAN_PAIR, ids,
					      ID_CAPACITY, &count) ==
			       STATUS_INVALID_ARGUMENT &&
		       tokenizer_encode_spans(tokenizer, text, strlen(text),
					      &outside, 1, ids, ID_CAPACITY,
					      &count) ==
			       STATUS_INVALID_ARGUMENT &&
		       count == UINT32_MAX,
	       "bad provenance is refused without publishing an output count");
	expect(tokenizer_encode_cached_spans(cache, "\xff", 1, NULL, 0, ids,
					     ID_CAPACITY, &count) ==
			       STATUS_INVALID_ARGUMENT &&
		       count == UINT32_MAX &&
		       tokenizer_cache_common_prefix(cache, text,
						     strlen(text)) == 0,
	       "chat offsets require valid UTF-8 and failure invalidates cached data");
	char prompt[PROMPT_CAPACITY];
	struct model_prompt_spans trusted = { 0 };
	const struct model_prompt_options options = { .reasoning_effort =
							      DEFAULT_EFFORT };
	const char *const messages = "[{\"role\":\"user\",\"content\":\"q\"}]";
	size_t length = SIZE_MAX;
	expect(ds41f_chat_template_render_spans(
		       messages, strlen(messages), NULL, 0, &options, prompt,
		       sizeof(prompt), &length,
		       NULL) == STATUS_INVALID_ARGUMENT &&
		       ds41f_chat_template_render_spans(
			       messages, strlen(messages), NULL, 0, &options,
			       prompt, 1, &length,
			       &trusted) == STATUS_UNSUPPORTED &&
		       length == SIZE_MAX && trusted.spans == NULL &&
		       trusted.count == 0,
	       "span result and length stay unchanged on template refusal or insufficient output");
#if CHECKING_HOOKS_ENABLED
	for (uint32_t fault = FAULT_FIRST; fault <= FAULT_SPANS; fault++) {
		expect(fault_arm("chat_template_memory", fault),
		       "template allocation failure is armed");
		expect(ds41f_chat_template_render_spans(
			       messages, strlen(messages), NULL, 0, &options,
			       prompt, sizeof(prompt), &length,
			       &trusted) == STATUS_OUT_OF_MEMORY &&
			       fault_disarm() >= fault && length == SIZE_MAX &&
			       trusted.spans == NULL && trusted.count == 0,
		       "scratch and span allocation failures preserve outputs and release their owned memory");
	}
#endif
}

/* The options' response_format against the same schema as the first message's own member, with and without a system
 * message, beside tools and in thinking mode: the same prompt. */
static void test_response_format(void)
{
	static const char schema[] =
		"{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}}}";
	static const char tools[] =
		"[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{}}}]";
	static const struct {
		const char *given, *own;
		bool has_tools, is_thinking;
	} cases[] = {
		{ "[{\"role\":\"system\",\"content\":\"Be\"},",
		  "[{\"role\":\"system\",\"content\":\"Be\",", false, false },
		{ "[", "[{\"role\":\"system\",\"content\":\"\",", false, true },
		{ "[", "[{\"role\":\"system\",\"content\":\"\",", true, false }
	};
	static char own[JSON_CAPACITY], given[JSON_CAPACITY],
		wanted[PROMPT_CAPACITY], prompt[PROMPT_CAPACITY];
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		const char *const offered = cases[index].has_tools ? tools :
								     NULL;
		const size_t offered_bytes = offered != NULL ? strlen(tools) :
							       0;
		struct model_prompt_options options = {
			.reasoning_effort = DEFAULT_EFFORT,
			.is_thinking = cases[index].is_thinking
		};
		size_t wanted_bytes = 0, prompt_bytes = 0;
		(void)snprintf(own, sizeof(own),
			       "%s\"response_format\":%s},{\"role\":\"user\","
			       "\"content\":\"q\"}]",
			       cases[index].own, schema);
		(void)snprintf(given, sizeof(given),
			       "%s{\"role\":\"user\",\"content\":\"q\"}]",
			       cases[index].given);
		const result_status first = ds41f_chat_template_render(
			own, strlen(own), offered, offered_bytes, &options,
			wanted, sizeof(wanted), &wanted_bytes);
		options.response_format = schema;
		options.response_format_byte_count = strlen(schema);
		const result_status second = ds41f_chat_template_render(
			given, strlen(given), offered, offered_bytes, &options,
			prompt, sizeof(prompt), &prompt_bytes);
		expect(first == STATUS_OK && second == STATUS_OK &&
			       wanted_bytes == prompt_bytes &&
			       memcmp(wanted, prompt, prompt_bytes) == 0 &&
			       memmem(prompt, prompt_bytes,
				      "## Response Format:",
				      strlen("## Response Format:")) != NULL,
		       "a request's schema is told as a first message's own");
		options.response_format_byte_count = 0;
		expect(ds41f_chat_template_render(
			       given, strlen(given), offered, offered_bytes,
			       &options, prompt, sizeof(prompt),
			       &prompt_bytes) == STATUS_INVALID_ARGUMENT,
		       "a schema without bytes is refused");
	}
}

int main(void)
{
	(void)alarm(TEST_TIME_LIMIT_SECONDS);
	struct text_tokenizer *tokenizer = NULL;
	void *const tables = open_tables(&tokenizer);
	struct tokenizer_cache *cache = NULL;
	if (tables != NULL &&
	    tokenizer_cache_open(tokenizer, PROMPT_CAPACITY, ID_CAPACITY,
				 &cache) == STATUS_OK) {
		test_payloads(tokenizer, cache);
		test_grounding(tokenizer, cache);
		test_span_contract(tokenizer, cache);
		test_response_format();
	} else {
		expect(false, "payload cache opens");
	}
	tokenizer_cache_close(cache);
	tokenizer_close(tokenizer);
	free(tables);
	if (failures != 0) {
		return EXIT_FAILURE;
	}
	(void)printf(
		"chat_payload_test passed (real/escaped/partial markers, all roles, reasoning, tools and caches; "
		"grounding markers kept in an assistant's text)\n");
	return EXIT_SUCCESS;
}
