/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* SOURCE ONLY: bounded Anthropic Messages adapter over the shared Chat decoder. */
#ifndef SERVER_MESSAGES_H
#define SERVER_MESSAGES_H
#include "chat_completions.h"
#include "common/json.h"
#define MESSAGES_ADAPTIVE_DIVISOR 4u
#define MESSAGES_MODEL "anemone"
#define MESSAGES_LEGACY_VERSION "2023-06-01"
#define MESSAGES_CURRENT_VERSION "2026-10-21"
#define MESSAGES_MOST_TOOLS 128u
#define MESSAGES_NAME_BYTES 64u
#define MESSAGES_ID_BYTES 128u
/* The model a body names: MESSAGES_MODEL, the server's own name or one of its aliases (model_names.h). */
MUST_CHECK uint32_t server_messages_read(
	const char *body, size_t count, const char *model_name,
	const char *model_aliases, bool legacy_sampling,
	const struct chat_request *defaults, struct chat_request *request,
	struct byte_buffer *converted, struct json_scratch *workspace,
	struct chat_refusal *refusal);
/* body: the request's, which a refusal of one of its fields names it from; NULL without one */
void server_messages_refuse(struct byte_buffer *output,
			    const struct chat_refusal *refusal,
			    const char *body);
void server_messages_begin(struct chat_answer *answer);
void server_messages_text(struct chat_answer *answer, const char *bytes,
			  size_t count);
/* A call given out as a tool_use block; false, with nothing given out: it is none for a client of this API, and its
 * caller gives it out as text. The API takes names of [A-Za-z0-9_-] and arguments that are one JSON object without NaN,
 * Infinity or a key twice: in a name each other byte becomes _ and what is past MESSAGES_NAME_BYTES goes; other
 * arguments, no name, and a call past MESSAGES_MOST_TOOLS are none. With the reference reading (is_calls_reference) all
 * of these fail the answer, as v0.0.5-alpha did. */
bool server_messages_call(struct chat_answer *answer, struct json_bytes name,
			  const struct byte_buffer *arguments);
void server_messages_finish(struct chat_answer *answer, const char *reason);
void server_messages_fail(struct chat_answer *answer);
void server_messages_free(struct chat_answer *answer);
#endif
