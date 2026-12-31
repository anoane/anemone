/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * chat_completions.h: what a chat request of the OpenAI-compatible API asks for, and the bytes of every response of
 * the server (server.h): refusals, the route listings, and answers whole or streamed.
 *
 * Contract:
 *   - A request is a JSON object as json.h reads it (UTF-8, at most JSON_MAXIMUM_DEPTH deep), no object of it
 *     with a key twice. Read: model (absent, or the engine's model name: else 404), messages (1 to
 *     CHAT_MOST_MESSAGES; roles system, developer, user, assistant and tool; content a string, null,
 *     or text and image parts. User and tool images follow request_images.h.
 *     developer renders exactly as system;
 *     reasoning_content, tool_calls and tool_call_id kept as the template renders them; name ignored), tools (an
 *     array the template renders on the first message; empty: none), tool_choice ("auto", "none": the tools are
 *     not rendered, "required", or a function by its name, in Chat's form or Responses'), stream,
 *     stream_options.include_usage, max_tokens and max_completion_tokens (the smaller),
 *     temperature 0 to 2, top_p in (0, 1], top_k integer 0..PROGRAM_MOST_VOCABULARY (0 off), seed (0 to 2^64 - 1), stop
 * (a string or up to CHAT_MOST_STOPS of     1 to CHAT_MOST_STOP_BYTES bytes), n (1), reasoning_effort ("none" and "off"
 * 0, "minimal" and "low" 50,     "medium", "high" and "xhigh" 75, "max" 100, or 0 to 100; 0, "none" and "off" turn
 * thinking off). Null keeps     the default. The canonical 1017 encoder names low, high and max; minimal, medium and
 * xhigh are API aliases.     The first model's thinking requires an object
 *     holding only type "enabled" or "disabled" (null is malformed). Disabled overrides even a positive effort,
 *     independently of member order; enabled uses the request's effort or server default, refusing zero with 400.
 *     store accepts false only (no stored-response API), parallel_tool_calls true or false,
 *     service_tier auto or default only. prompt_cache_retention, thinking_token_budget, thinking_budget,
 *     thinking_budget_tokens and priority are refused: no lifetime, reasoning-token cap or priority guarantee.
 *     user, user_id, metadata, prompt_cache_key, cache_salt, safety_identifier, session_id and conversation_id
 *     do not change generation settings. The HTTP server validates identity strings and uses them to scope caches.
 *     anemone_draft_usage accepts "none", "compact" or "full", absent/null keeps the server's default (zero-initialized
 *     defaults select compact). stream_options accepts only boolean include_usage. Custom tools are refused. A
 *     member left out or null, except thinking, takes
 *     the server's default; a seed left out, where the server sets none, is drawn for the request from the system's
 *     random source (getrandom, never waiting: 500 when it has none to give; fault point chat_random). The API's
 *     response has no seed member. The legacy functions and function_call, other content parts, and every other
 *     member that is not null, false, 0 or empty are refused with a 400 that names them: nothing is silently ignored.
 *   - response_format is text, json_object (the answer is any JSON object) or json_schema with a schema (Chat
 *     Completions' inner object or Responses' flat form; name, description and strict change nothing). A schema the
 *     server cannot hold an answer to is refused with json_constraint.h's code and the word it stumbled on as param. A
 *     JSON response_format beside tools the request renders is refused.
 *   - A tool_choice that asks for a call, a strict tool and parallel_tool_calls false hold the answer to its tools: a
 *     call it makes is whole, names one of them and fits its parameters (a tool that is not strict: as far as this
 *     server reads its schema), with a call asked for it is calls alone, without parallel ones a single call. Tools it
 *     cannot hold an answer to are refused as a schema is.
 *   - A refusal is {"error": {"message", "type", "param", "code"}}: param the member blamed, as the body spells its
 *     key; 401 says WWW-Authenticate, 405 Allow, 503 Retry-After. Every response says Connection: close.
 *   - An answer: with thinking on, the text before "</think>" is reasoning_content and the text after it content;
 *     neither holds the end token. A stop string, looked for in the content only, ends the answer before it (finish
 *     "stop"); the end token is "stop" too, a limit "length". Text is given out as soon as no stop string, end of
 *     reasoning, beginning of calls or unfinished UTF-8 sequence can change it any more; what is no UTF-8 is U+FFFD.
 *     usage counts the prompt and every token generated up to the end of the answer. completion_tokens_details
 *     holds reasoning_tokens from the caller's token-phase accounting, never character counts; the server counts
 *     each accepted token in the phase before passing its bytes here, including a reasoning-closing delimiter or
 *     EOS reached in reasoning, excluding tokens already in a call block. The caller sets reasoning_token_count
 *     before token() (which may finish) and finish(). Begin resets it; completion_tokens is unchanged.
 *     With draft statistics available, usage.anemone_draft is omitted for none; compact holds version and this
 *     command's drawing_rounds and fixed sources[].{rounds,proposed[],reached[],accepted[]} only, with no confidence
 *     arrays or engine totals; full retains the original command/total structure including confidence and depth.
 *     Streamed: server-sent events, a
 *     chunk with the role, one for each piece of text, one with the finish, with include_usage one with the usage,
 *     then "data: [DONE]"; a failure after the head is an error event and no [DONE].
 *   - Calls, when the request rendered tools: the format's calls block (models/model_prompt.h's struct
 *     model_tool_calls; the first model's in its prompt folder), read by the format's reference rule alone with
 *     is_calls_reference (the parsing knob's reference value), else tolerantly (the default). Names resolve against
 *     tool_names, the declared tools' names the owner gives the answer after begin (chat_tool_names_kept). Text that
 *     is no call goes out as content, through the held bytes; with tolerant reading the content keeps the format's
 *     held tail at the end of held, which text between tags joins. chat_answer_repairs counts a finished answer's
 *     repairs by the format's kinds.
 *     Either way, during generation a whole call is given out once as tool_calls: an id, namespace and bare name
 *     as the reference splits them, and the arguments the format's reading wrote. A stream gives each call as one
 *     delta of its index. A closed calls block stops
 *     generation, malformed bytes never do. With a call given out, the end token or a closed block finishes
 *     "tool_calls"; a request limit stays "length".
 *   - Requests and responses are held in common/byte_buffer.h's buffers, of at most CHAT_MOST_OUTPUT_BYTES.
 */
#ifndef CHAT_COMPLETIONS_H
#define CHAT_COMPLETIONS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "common/byte_buffer.h"
#include "common/status.h"
#include "engine/runtime/speculation/draft_policy.h"
#include "engine/input/tokenizer/tokenizer.h"
#include "models/model_prompt.h"

#define CHAT_MOST_BODY_BYTES \
	67092480u /* 64 MiB less the 16 KiB head sharing its buffer: a million-token \
		     history with screenshots in base64 */
#define CHAT_MOST_OUTPUT_BYTES \
	BYTE_BUFFER_MOST_BYTES /* 64 MiB of one response or request */
#define CHAT_MOST_MESSAGES 4096u
#define CHAT_MOST_STOPS 4u
#define CHAT_MOST_STOP_BYTES 256u
#define CHAT_UTF8_MOST_BYTES 4u
#define CHAT_HELD_CAPACITY                                      \
	(TOKENIZER_MAXIMUM_TOKEN_BYTES + CHAT_MOST_STOP_BYTES + \
	 CHAT_UTF8_MOST_BYTES)
#define CHAT_PREFIX_CAPACITY \
	640u /* a chunk's JSON before its choices, the model escaped */
#define CHAT_IDENTIFIER_CAPACITY \
	48u /* an answer's identifier, its calls' ids made from it */
#define CHAT_RETRY_AFTER "5" /* seconds, as the header writes them */
#define CHAT_ENGINE_FAILED \
	"the engine failed: this server answers no more requests"
#define CHAT_SERVER_STOPPING \
	"the server is stopping: this answer is not whole, send the request again once a server runs"
#define CHAT_REQUEST_FAILED \
	"this request failed: the server's log has the cause, and the server answers further requests"
#define CHAT_FORMAT_UNMET                                                 \
	"the answer left its response_format or its tools too often and " \
	"was ended: say in the prompt what it is to be"
#define CHAT_FORMAT_UNMET_CODE "response_format_unmet"
#define CHAT_POOL_FULL \
	"the elastic session pool cannot hold this prompt and max_tokens even alone: ask fewer max_tokens"
#define CHAT_POOL_PROMPT_FULL \
	"the elastic session pool cannot hold this prompt even alone, whatever max_tokens: send a shorter prompt"

enum chat_route {
	CHAT_ROUTE_HEALTH,
	CHAT_ROUTE_MODELS,
	CHAT_ROUTE_COMPLETIONS,
	CHAT_ROUTE_STATS,
	CHAT_ROUTE_RESPONSES,
	CHAT_ROUTE_METRICS,
	CHAT_ROUTE_MESSAGES,
	CHAT_ROUTE_LOAD,
	CHAT_ROUTE_RENDER
};

enum http_status {
	HTTP_OK = 200,
	HTTP_BAD_REQUEST = 400,
	HTTP_UNAUTHORIZED = 401,
	HTTP_FORBIDDEN = 403,
	HTTP_NOT_FOUND = 404,
	HTTP_METHOD_NOT_ALLOWED = 405,
	HTTP_REQUEST_TIMEOUT = 408,
	HTTP_LENGTH_REQUIRED = 411,
	HTTP_CONTENT_TOO_LARGE = 413,
	HTTP_EXPECTATION_FAILED = 417,
	HTTP_FIELDS_TOO_LARGE = 431,
	HTTP_SERVER_ERROR = 500,
	HTTP_NOT_IMPLEMENTED = 501,
	HTTP_UNAVAILABLE = 503,
	HTTP_VERSION_NOT_SUPPORTED = 505
};

/* Zero-initialized defaults select compact. The source order in compact remains lookup, device draft. */
enum chat_draft_usage {
	CHAT_DRAFT_USAGE_COMPACT,
	CHAT_DRAFT_USAGE_NONE,
	CHAT_DRAFT_USAGE_FULL
};

/* A request as chat_request_read reads it; the server's defaults are one too. */
struct chat_request {
	size_t messages_begin,
		messages_end; /* the messages array, a span of the body */
	size_t tools_begin,
		tools_end; /* the tools array to render, a span of the body (equal: none) */
	/* A span of the body. answers_json: the schema the answer is to fit, 0 for any object; holds_calls: the name
	 * of the one function to call, a JSON string, 0 for any of the tools */
	uint32_t fit_begin, fit_count;
	uint64_t seed;
	uint32_t max_tokens;
	uint32_t top_k, thinking_budget, thinking_adaptive_share;
	uint32_t reasoning_effort; /* 0: thinking off; else 1 to 100 */
	uint32_t draft_usage; /* enum chat_draft_usage */
	float temperature;
	float top_p;
	uint16_t image_count; /* at most IMAGE_MAX_IMAGES */
	bool remote_images;
	uint32_t stop_count;
	uint32_t stop_byte_counts[CHAT_MOST_STOPS];
	char stops[CHAT_MOST_STOPS][CHAT_MOST_STOP_BYTES];
	bool is_streamed;
	bool includes_usage;
	bool is_seeded; /* seed was given: by the request, or as the server's default */
	bool uses_model_alias; /* the body named the alias; absent/null model is canonical */
	bool is_messages; /* native Messages adapter, never an HTTP setting */
	bool is_responses; /* server route, never an HTTP setting */
	bool tools_declared; /* nonempty tools, including when tool_choice is none */
	bool is_calls_reference; /* tool calls by v0.0.5-alpha's reference rule alone, not tolerantly */
	bool answers_json; /* response_format json_object or json_schema */
	bool holds_calls; /* the answer's calls are held to the tools (chat_calls_held) */
	bool requires_call,
		is_single_call; /* tool_choice; not parallel_tool_calls */
	/* What the request is read, rendered and answered by: the defaults' */
	const struct model_prompt_format *format;
};

struct json_calls;
/* What holds_calls holds an answer to, as json_constraint_create_calls takes it: spans of body, the format's markup. */
void chat_calls_held(const struct chat_request *request, const char *body,
		     struct json_calls *calls_out);

/* Why a request is refused: its status, a message for people (NULL: the status's own), the API's code or NULL, and the
 * member blamed as a span of the body, its key's quotes included (begin == end: none). */
struct chat_refusal {
	uint32_t status;
	const char *message;
	const char *code;
	size_t member_begin, member_end;
};

/* Responses formatting is private; the same answer decoder owns its optional per-connection state. */
struct server_responses_output;
struct server_messages_output {
	uint32_t index;
	bool text_open, failed, reasoning, active;
	char *scratch; /* poller-owned existing prompt storage, borrowed synchronously */
	size_t scratch_capacity;
};

/* An answer on its way. */
struct chat_answer {
	struct server_messages_output messages;
	uint32_t matched_stop; /* stop_count sentinel until a content stop matches */
	uint32_t heads_as_text; /* marker heads given out as text: stray ones */
	const struct byte_buffer *
		pending_responses_fields; /* begin consumes it; owner keeps it until finish */
	struct server_responses_output
		*responses; /* private Responses formatter, NULL for Chat */
	struct byte_buffer
		output; /* the response; every response of its connection */
	struct byte_buffer reasoning,
		content; /* a whole answer's text so far */
	struct byte_buffer
		calls_block; /* the calls' block, from the whitespace it trims */
	struct byte_buffer
		calls; /* a whole answer's tool_calls, JSON objects with commas */
	const struct chat_request *request;
	char prefix[CHAT_PREFIX_CAPACITY]; /* the JSON of a chunk, or of the whole, before its choices */
	size_t prefix_count;
	char identifier[CHAT_IDENTIFIER_CAPACITY];
	char held[CHAT_HELD_CAPACITY]; /* generated bytes not given out yet */
	uint32_t held_count;
	uint32_t prompt_token_count, completion_token_count;
	uint64_t reasoning_token_count; /* caller's token-phase count, before token/finish */
	const struct byte_buffer *
		tool_names; /* chat_tool_names_kept's, the owner's: set after begin, kept through repairs; NULL: none */
	size_t calls_block_read; /* bytes of the block whose calls were given out */
	uint32_t cached_token_count; /* of the prompt's, those kept and not read again: usage says them */
	uint32_t call_count; /* the calls given out as calls: their indices, and the finish reason */
	uint32_t read_call_count; /* the calls read of the block, those given out as text with them */
	bool is_reasoning, is_calling, are_calls_closed, is_finished;
	bool are_calls_malformed; /* refused by the reference: held for one final parse, or read tolerantly from
				     calls_block_read; never a stop decision */
	bool defers_stop_finish, stop_matched, has_draft_statistics;
	bool is_format_unmet; /* it fails for its response_format, not for the engine */
	bool is_engine_failed; /* it fails with the engine, not alone */
	bool is_server_stopping; /* the server ends before it */
	struct draft_statistics draft_command,
		draft_total; /* usage.anemone_draft, set before finish */
};

/* 0 and request_out (the defaults with what the body sets), or the status of a refusal and refusal_out; 500 for a
 * missing argument or memory refused. */
MUST_CHECK uint32_t chat_request_read(const char *body, size_t byte_count,
				      const char *model_name,
				      const char *model_alias,
				      const struct chat_request *defaults,
				      struct chat_request *request_out,
				      struct chat_refusal *refusal_out);
/* The names of a tools span (a request's tools_begin to tools_end) in names, each behind its uint32_t length, for an
 * answer's tool_names; is_short when memory is refused. */
void chat_tool_names_kept(const char *tools, size_t count,
			  struct byte_buffer *names);
/* Model aliases: one name or several, separated by commas; statistics and metrics report the first. The length of a
 * list's first name, and whether every name has 1 to name_capacity - 1 bytes and no space at either end. */
size_t chat_alias_first_length(const char *aliases);
MUST_CHECK bool chat_alias_list_valid(const char *aliases,
				      size_t name_capacity);
/* A refusal's response, in output, which it empties first; body is the request's (NULL: no member is named). */
void chat_refusal_write(struct byte_buffer *output,
			const struct chat_refusal *refusal, const char *body,
			uint32_t route);
/* The response of GET /health ({"status": "ok"}) or GET /v1/models, in output, which it empties first; the model
 * aliases (NULL: none; else a list as above) are listed too, and a request may name any of them as the model. */
void chat_listing_write(struct byte_buffer *output, uint32_t route,
			const char *model_name, const char *model_alias,
			int64_t created_seconds, uint32_t context_token_limit);
/* The response of GET /load, {"server_load": requests}, in output, which it empties first. */
void chat_load_write(struct byte_buffer *output, uint32_t requests);
/* The response of POST /v1/chat/completions/render, {"token_ids":[...]}, in output, which it empties first. */
void chat_render_write(struct byte_buffer *output, const uint32_t *token_ids,
		       uint32_t token_count);
/* An answer: begin (a stream's head and first chunk), the bytes of each generated token (none for the end token; true
 * when a stop string ended the answer), finish with "stop" or "length", or fail (alone, or with the engine). */
void chat_answer_begin(struct chat_answer *answer,
		       const struct chat_request *request,
		       const char *model_name, const char *identifier,
		       int64_t created_seconds, uint32_t prompt_token_count);
bool chat_answer_token_control(struct chat_answer *answer, const char *bytes,
			       uint32_t byte_count, bool closes_reasoning);
bool chat_answer_token(struct chat_answer *answer, const char *bytes,
		       uint32_t byte_count);
void chat_answer_finish(struct chat_answer *answer, const char *finish_reason);
void chat_answer_fail(struct chat_answer *answer);
/* What a failed answer's error says: its format was not met, the engine failed, the server stops, or this request
 * failed alone. */
const char *chat_answer_failure(const struct chat_answer *answer);
/* A finished answer's repairs by its format's kinds (struct model_tool_calls' repair_names): the stray heads it gave
 * out as text and its block's; is_limited when it finished "length" at a request limit. */
void chat_answer_repairs(const struct chat_answer *answer, bool is_limited,
			 uint32_t repairs[MODEL_PROMPT_MOST_REPAIR_KINDS]);
void chat_answer_free(
	struct chat_answer *answer); /* its buffers; the record stays */

/* Shared HTTP reason phrase; unknown statuses use the native server-error fallback. */
void chat_json_body_begin(struct byte_buffer *output);
void chat_json_body_finish(struct byte_buffer *output, uint32_t status,
			   const char *extra);

#endif
