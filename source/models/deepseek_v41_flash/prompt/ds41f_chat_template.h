/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_chat_template.h: a conversation laid out as the model reads it, byte for byte what its reference encoder
 * writes.
 *
 * Contract:
 *   - The input is the request's own JSON: the messages array and, when the request has tools, the tools array,
 *     which goes on the first message as the reference's harness puts it (encoding.py, load_cases). When nonempty
 *     request tools are supplied and the first message is not system, prepend an empty system message carrying
 *     those tools, as if {"role":"system","content":""} had been prepended before calling the reference.
 *     The developer role is normalized to system before all checks, merges and rendering, at any position.
 *     Existing system-first conversations, absent/empty tools and message-local tools are unchanged. The options'
 *     response_format goes there the same way, as if that first message had it as its own. The output is
 *     the prompt's text, what encoding.py's encode_messages returns for json.loads of the same JSON with the begin
 *     token first (the same text from 1017's encoder, git blob 3c7c357d, and 1214's, git blob 0aad4176); the
 *     tokenizer then turns it into ids, render_spans' trusted spans standing for 1214's tokenize_prompt: the
 *     template's own tokens, and the eight grounding markers (<｜box｜>, <｜/box｜>, <｜ref｜>, <｜/ref｜>,
 *     <｜point｜>, <｜/point｜>, <｜polygon｜>, <｜/polygon｜>) in an assistant's content, reasoning and calls'
 *     argument keys and values (_assistant_content), where 1017's encoder, which encodes the whole prompt, makes
 *     them control tokens too. The options stand for the encoder's arguments, and continues_final_message for its
 *     wo_eos on the last message, an assistant's, which is then left open.
 *   - Of a message, role, content, reasoning_content, tool_calls, tool_call_id, tools, response_format and task are
 *     read; other members are left alone; a member given twice counts with its last value, as in Python. As the
 *     encoder does it: tool results merge into user messages, in the order of the calls before them; consecutive
 *     user messages merge; with drops_thinking, reasoning before the user's latest turn is dropped, and tool
 *     results alone open no turn. Any nonempty tools declaration disables dropping, as in the encoder. In thinking
 *     mode, retained empty, null or absent reasoning renders the same empty reasoning before </think>; in chat mode
 *     reasoning is omitted. Tools and calls are written in DSML, JSON values as json.dumps(ensure_ascii=False)
 *     spells them (", " and ": ", a float's shortest repr, NaN and Infinity); an image part is its placeholder, the
 *     images in the order of their placeholders in the prompt, tool results' after their sort (the pixels are the
 *     vision piece's).
 *   - Refused with STATUS_INVALID_ARGUMENT, nothing written then to be used:
 *       JSON that json.loads refuses, invalid UTF-8, a surrogate escape without its other half, nesting deeper than
 *       json.h allows (128 arrays and objects), in the request or in a call's arguments string that the
 *       encoder would decode again or write (one that holds an object or a string);
 *       what the encoder refuses: an unknown role or task, the image placeholder in text (render only),
 *       a tool or call without
 *       its function, name or arguments, a name with "::" twice, an image without a source, a reasoning effort
 *       outside 1 to 100, tools on no message, a user content that is null;
 *       what the encoder would write only through Python's str() of a value of another type: a content, text or
 *       reasoning that is no string (or null, or an array for a content);
 *       by this contract, though the encoder takes them, because a request of the OpenAI-compatible API cannot
 *       carry them: a namespace on a tool or a call (a name with one "::" is written as it is), a content part
 *       that is not text or image_url (the encoder's own tool_result and image parts among them), the encoder's
 *       own message members content_blocks and wo_eos (continues_final_message stands for wo_eos), a call's id
 *       that is truthy and no string (the encoder refuses a list or an object), a tool_call_id that is neither a
 *       string nor null;
 *       by this contract, where Python keeps the last value in the place of the first: an object written as JSON (a
 *       tool's function, a response format, a call's arguments, and every object inside them) with a key twice;
 *       more than DS41F_PROMPT_MOST_TOOL_CALLS calls in a message or tool results in a merged one;
 *       continues_final_message when the last message is not an assistant's.
 *     A task or role the encoder would never read is refused all the same.
 *   - A prompt above prompt_capacity, in a request refused for nothing else, is STATUS_UNSUPPORTED. A prompt
 *     has at least its bytes over the longest token's in tokens: with a capacity of the context's tokens times the
 *     longest token's bytes, UNSUPPORTED is a prompt longer than the context, not an invalid request.
 *   - Work and memory are linear in the input: while the call runs, five times its bytes of scratch, 48 bytes for
 *     each message plus one possible synthetic system entry and 56 KiB; render retains nothing after. The
 *     render_spans variant additionally returns the caller-owned origin map described below.
 *     Fault point: chat_template_memory.
 */
#ifndef DS41F_CHAT_TEMPLATE_H
#define DS41F_CHAT_TEMPLATE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "common/status.h"
#include "engine/input/image/image.h"
#include "engine/input/tokenizer/tokenizer.h"
#include "models/model_prompt.h"

#define DS41F_PROMPT_MOST_TOOL_CALLS 1024
#define DS41F_PROMPT_MOST_INPUT_BYTES \
	1073741824ull /* 1 GiB of messages and tools together */
#define DS41F_CHAT_TEMPLATE_LOWEST_EFFORT 1
#define DS41F_CHAT_TEMPLATE_HIGHEST_EFFORT 100
#define DS41F_CHAT_TEMPLATE_DEFAULT_EFFORT 75u
#define DS41F_PROMPT_FORMAT_V41_1017 \
	"ds41f_v41_1017" /* the format's name: checkpoint 1017's (ds41f_prompt_format.c) */

extern const struct model_prompt_format ds41f_prompt_format_v41_1017;
extern const struct pretokenizer
	ds41f_pretokenizer_kind_0; /* ds41f_pretokenizer.c */

/* First users: the server, for every request, and the tests. tools_json is NULL when the request has no tools.
 * On failure prompt_byte_count_out is untouched. */
MUST_CHECK result_status ds41f_chat_template_render(
	const char *messages_json, size_t messages_byte_count,
	const char *tools_json, size_t tools_byte_count,
	const struct model_prompt_options *options, char *prompt_out,
	size_t prompt_capacity, size_t *prompt_byte_count_out);

/* Same prompt bytes as render, plus the coalesced spans of what the template writes itself and of the assistant's
 * grounding markers. It additionally accepts the
 * image-placeholder spelling in text/replayed reasoning as literal payload. Image parts have trusted placeholders
 * and source metadata in prompt order; more than MODEL_PROMPT_MOST_IMAGES is INVALID_ARGUMENT.
 * All other refusals are render's. Message content and text parts of every role, retained reasoning, names,
 * schemas, descriptions, response formats and decoded call arguments are payload, including their canonical JSON
 * serialization, but for the grounding markers of an assistant's content, reasoning and argument keys and values,
 * each a trusted span (the contract above). Feed these spans to tokenizer's
 * encode_spans/encode_cached_spans. Ordinary text is never split merely because its origin changes.
 * trusted_out must be non-NULL; on success it receives a fresh allocation owned by the caller (no previous
 * allocation is freed). On failure both scalar/result outputs are untouched. The template bounds the range
 * offsets to tokenizer's MAXIMUM_TEXT_BYTES; larger output is UNSUPPORTED. Extra span memory is linear in the
 * number of alternating template/payload writes and grounding markers. Fault point: chat_template_memory. */
MUST_CHECK result_status ds41f_chat_template_render_spans(
	const char *messages_json, size_t messages_byte_count,
	const char *tools_json, size_t tools_byte_count,
	const struct model_prompt_options *options, char *prompt_out,
	size_t prompt_capacity, size_t *prompt_byte_count_out,
	struct model_prompt_spans *trusted_out);

#endif
