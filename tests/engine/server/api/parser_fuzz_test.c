/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* CPU-only external-input harness. PARSER_FUZZ_TARGET selects a parser;
 * PARSER_FUZZING replaces the seed runner with the libFuzzer entry point. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/server/api/chat_completions.h"
#include "engine/server/server.h"
#include "common/json.h"
#include "support/test_prompt_format.h"
#include "parser_fuzz_cases.h"
#include "engine/server/api/server_messages.h"

#define SERVED_MODEL "served-model"

#define FUZZ_INPUT_BYTES 65536u
#define FUZZ_OUTPUT_BYTES 131072u
#define FUZZ_SCRATCH_FACTOR 8u
#define FUZZ_SCRATCH_SLACK 4096u
#define FUZZ_REASONING_EFFORT 50u
#define FUZZ_PATH_BYTES 4096u
#define FUZZ_CHUNK_PIECES 7u /* the most bytes of a piece of a chunked body */
#define FUZZ_CHUNK_MOST_BYTES \
	1024u /* a chunked body's cap: small enough to reach 413 */
#define FUZZ_STABLE_TURNS_BIT 2u /* input bits that pick template options */
#define FUZZ_KEEPS_THINKING_BIT 4u
#ifndef PARSER_FUZZ_TARGET
#define PARSER_FUZZ_TARGET FUZZ_HTTP
#endif

/* A chunked body's decoding, in place: whole, or in pieces of 1 to FUZZ_CHUNK_PIECES bytes each received where the
 * decoded bytes end (as server.c reads them) */
static uint32_t chunked_decoded(struct server_head *head, char *body,
				const char *raw, size_t count, bool pieces)
{
	size_t taken = 0;
	uint32_t status = 0;
	while (status == 0 && taken < count &&
	       !server_body_whole(head, (size_t)head->body_byte_count)) {
		const size_t piece =
			!pieces ? count - taken :
				  1u + (size_t)(unsigned char)raw[taken] %
						  FUZZ_CHUNK_PIECES;
		const size_t length = piece < count - taken ? piece :
							      count - taken;
		/* the piece arrives right after the decoded bytes */
		memmove(body + head->body_byte_count, raw + taken, length);
		status = server_chunked_read(head, body,
					     body + head->body_byte_count,
					     length, FUZZ_CHUNK_MOST_BYTES);
		taken += length;
	}
	return status;
}

static void test_http(const char *bytes, size_t count)
{
	struct server_head head = { 0 };
	/* metrics and Messages on: every route and header branch (x-api-key, anthropic-version) is reachable */
	const bool complete =
		server_head_read_options(bytes, count, true, true, true, &head);
	if (complete && (head.head_byte_count > count ||
			 head.head_byte_count > SERVER_MOST_HEAD_BYTES ||
			 head.key_begin > head.key_end ||
			 head.key_end > head.head_byte_count ||
			 (head.refusal == 0 && head.is_chunked &&
			  head.body_byte_count != 0))) {
		abort();
	}
	if (!complete || head.refusal != 0 || !head.is_chunked)
		return;
	/* a chunked body decodes to the same bytes and verdict whole and in pieces, within its cap */
	const size_t body_count = count - head.head_byte_count;
	char *const whole = malloc(body_count + 1u), *const split = malloc(
							     body_count + 1u);
	struct server_head whole_head = head, split_head = head;
	const uint32_t whole_status =
		whole == NULL ? 0 :
				chunked_decoded(&whole_head, whole,
						bytes + head.head_byte_count,
						body_count, false);
	const uint32_t split_status =
		split == NULL ? 0 :
				chunked_decoded(&split_head, split,
						bytes + head.head_byte_count,
						body_count, true);
	const bool differs =
		whole != NULL && split != NULL &&
		(whole_status != split_status ||
		 (whole_status == 0 &&
		  (whole_head.body_byte_count != split_head.body_byte_count ||
		   whole_head.chunk_phase != split_head.chunk_phase ||
		   memcmp(whole, split, (size_t)whole_head.body_byte_count) !=
			   0)) ||
		 whole_head.body_byte_count > FUZZ_CHUNK_MOST_BYTES ||
		 whole_head.body_byte_count > body_count);
	free(whole);
	free(split);
	if (differs)
		abort();
}

static void test_chat(const char *bytes, size_t count)
{
	const struct chat_request defaults = { .format = test_prompt_format(),
					       .is_seeded = true,
					       .max_tokens = 1,
					       .top_p = 1.0f };
	struct chat_request request = { 0 };
	struct chat_refusal refusal = { 0 };
	const uint32_t status = chat_request_read(
		bytes, count, "anemone", NULL, &defaults, &request, &refusal);
	if (status == 0 && (request.messages_begin > request.messages_end ||
			    request.messages_end > count ||
			    request.tools_begin > request.tools_end ||
			    request.tools_end > count)) {
		abort();
	}
}

/* One format's render of the input: its spans inside what it wrote */
static void template_rendered(const struct model_prompt_format *format,
			      const char *bytes, size_t count)
{
	char output[FUZZ_OUTPUT_BYTES];
	struct model_prompt_spans spans = { 0 };
	const struct model_prompt_options options = {
		.reasoning_effort = FUZZ_REASONING_EFFORT,
		.is_thinking = count != 0 && (count % FUZZ_SCRATCH_FACTOR) != 0,
		.drops_thinking = (count & FUZZ_KEEPS_THINKING_BIT) == 0,
		.stable_turns = (count & FUZZ_STABLE_TURNS_BIT) != 0
	};
	size_t written = 0;
	/* A NUL separates independently mutated messages and tools documents. */
	const char *const separator = memchr(bytes, '\0', count);
	const size_t messages_count =
		separator != NULL ? (size_t)(separator - bytes) : count;
	const char *const tools = separator != NULL ? separator + 1 : NULL;
	const size_t tools_count =
		separator != NULL ? count - messages_count - 1u : 0;
	const result_status status = format->render_spans(
		bytes, messages_count, tools, tools_count, &options, output,
		sizeof(output), &written, &spans);
	if (status == STATUS_OK) {
		if (written > sizeof(output)) {
			abort();
		}
		for (uint32_t index = 0; index < spans.count; index++) {
			if (spans.spans[index].begin > spans.spans[index].end ||
			    spans.spans[index].end > written) {
				abort();
			}
		}
	}
	free(spans.spans);
}

/* The template: the synthetic format's, and the build's default model's when it has one */
static void test_template(const char *bytes, size_t count)
{
	template_rendered(&test_synthetic_prompt_format, bytes, count);
	if (test_prompt_format() != NULL) {
		template_rendered(test_prompt_format(), bytes, count);
	}
}

/* The Messages body parser: its normalized Chat body's ranges stay inside it, and it is always freed. */
static void test_messages(const char *bytes, size_t count)
{
	static char workspace_bytes[FUZZ_SCRATCH_FACTOR * FUZZ_INPUT_BYTES +
				    FUZZ_SCRATCH_SLACK];
	struct json_scratch workspace = { .bytes = workspace_bytes,
					  .capacity = sizeof(workspace_bytes) };
	const struct chat_request defaults = { .format = test_prompt_format(),
					       .is_seeded = true,
					       .max_tokens = 1,
					       .top_p = 1.0f };
	struct chat_request request = { 0 };
	struct byte_buffer converted = { 0 };
	struct chat_refusal refusal = { 0 };
	const uint32_t status = server_messages_read(
		bytes, count, SERVED_MODEL, NULL, (count & 1u) != 0, &defaults,
		&request, &converted, &workspace, &refusal);
	const bool inside = request.messages_begin <= request.messages_end &&
			    request.messages_end <= converted.count &&
			    request.tools_begin <= request.tools_end &&
			    request.tools_end <= converted.count;
	byte_buffer_free(&converted);
	if (status == 0 && !inside) {
		abort();
	}
}

static void test_json(const char *bytes, size_t count)
{
	struct json_value value = { 0 };
	const enum json_document status =
		json_read_document(bytes, count, &value);
	if (status == JSON_DOCUMENT_VALID) {
		char scratch_bytes[FUZZ_SCRATCH_FACTOR * FUZZ_INPUT_BYTES +
				   FUZZ_SCRATCH_SLACK];
		char output[FUZZ_OUTPUT_BYTES];
		struct json_scratch scratch = { .bytes = scratch_bytes,
						.capacity =
							sizeof(scratch_bytes) };
		struct json_writer writer = { .bytes = output,
					      .capacity = sizeof(output) };
		const bool repeated = json_has_repeated_key(&scratch, value);
		if (!repeated && !scratch.is_short) {
			json_write_canonical(&writer, &scratch, value);
		}
	}
}

/* libFuzzer's entry point: the symbol its main calls is LLVMFuzzerTestOneInput */
int parser_fuzz_one_input(const uint8_t *data,
			  size_t size) __asm__("LLVMFuzzerTestOneInput");
int parser_fuzz_one_input(const uint8_t *data, size_t size)
{
	if (size > FUZZ_INPUT_BYTES) {
		return 0;
	}
	/* Exact-size storage catches reads beyond the caller's length. */
	char *const bytes = malloc(size != 0 ? size : 1u);
	if (bytes == NULL) {
		return 0;
	}
	memcpy(bytes, data, size);
	if (PARSER_FUZZ_TARGET == FUZZ_HTTP) {
		test_http(bytes, size);
	} else if (PARSER_FUZZ_TARGET == FUZZ_CHAT) {
		test_chat(bytes, size);
	} else if (PARSER_FUZZ_TARGET == FUZZ_TEMPLATE) {
		test_template(bytes, size);
	} else if (PARSER_FUZZ_TARGET == FUZZ_MESSAGES) {
		test_messages(bytes, size);
	} else {
		test_json(bytes, size);
	}
	free(bytes);
	return 0;
}

#ifndef PARSER_FUZZING

int main(int argument_count, char **arguments)
{
	for (size_t index = 0;
	     index < sizeof(test_parser_seeds) / sizeof(test_parser_seeds[0]);
	     index++) {
		const struct test_parser_seed *const seed =
			&test_parser_seeds[index];
		if (seed->target != PARSER_FUZZ_TARGET) {
			continue;
		}
		if (parser_fuzz_one_input((const uint8_t *)seed->bytes,
					  seed->count) != 0) {
			return 1;
		}
		if (argument_count > 1) {
			char path[FUZZ_PATH_BYTES];
			const int length = snprintf(path, sizeof(path),
						    "%s/seed_%zu", arguments[1],
						    index);
			if (length < 0 || (size_t)length >= sizeof(path)) {
				return 1;
			}
			FILE *const stream = fopen(path, "wb");
			if (stream == NULL) {
				return 1;
			}
			const bool written = fwrite(seed->bytes, 1, seed->count,
						    stream) == seed->count;
			const int closed = fclose(stream);
			if (!written || closed != 0) {
				return 1;
			}
		}
	}
	return 0;
}
#endif
