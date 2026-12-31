<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Anthropic Messages adapter

Opt in with `--anthropic_messages=1` on an otherwise admitted `anemone serve`
command. The default is 0. The native listener serves `POST /v1/messages`
through the same engine, per-user queues, session slots, cache isolation and
cancellation paths as Chat and Responses. Existing OpenAI routes and their
defaults are unchanged. With the option disabled, Messages-specific head parsing is disabled too, including for malformed requests; the path uses the ordinary unknown-route response bytes.

This is a text/client-tool compatibility subset. It does
not provide Claude model identity, model quality, billing or hosted tools.

Supply one `anthropic-version` header: `2023-06-01` or `2026-10-21`.
With server authentication configured, send either `x-api-key` or
`Authorization: Bearer` using an existing native user key. Combined or
repeated credentials are refused. The key selects the same native username
and queue; no additional account system is created.

Require a `model`: a name that `GET /v1/models` lists (the model's own and each of
`--model_alias`), or `anemone`, which this endpoint always takes. The answer gives
the same name back; another name receives 404. Require also a positive integer
`max_tokens` and a nonempty `messages` array beginning with a user turn and ending with a user or system one. Accept string or
text-block content, a top-level string/text-block `system`, assistant
`tool_use` object inputs, and immediately matching user `tool_result` blocks.
Text blocks may lie anywhere among a turn's calls: every text block joins the
turn's text, in its order, ahead of the calls, as Chat does, so a verbatim
replay reads as the same turn with its text first (the Chat form of the
answer). An answer with text between two invokes (`tool_use`, text,
`tool_use`) replays so, and so does a turn cut at `max_tokens`, which gives its
cut call out as text after its calls. Results precede
ordinary user text. Results may contain
strings or text blocks; `is_error:true` adds `Error: ` to the model-facing
result. IDs must be unique within a pending turn and 1–128 ASCII letters,
digits, underscores or hyphens. Names use the same alphabet, at most 64 bytes.
At most 128 tools/calls per turn and 4096 messages/content blocks are admitted,
subject to the shared body, normalized-message and context limits.

Tools accept `name`, optional string `description`, an object `input_schema`
whose type is `object`, and optional `strict`. Tool choice is `auto`, `none`,
`any` or `tool` with a `name`, each with an optional
`disable_parallel_tool_use`. `any`, `tool`, a single call and `strict:true`
hold the answer to the tools as Chat's fields do (see
[Tools and their results](USAGE.md)). Tools are not executed by the server.
Empty/null SDK replay fields `citations`, `caller` and `toolset_name` are allowed only where
they carry no additional semantics; nonempty values are refused.

For version `2023-06-01`, temperature is 0–1 (default 1) and top_p is (0,1]
(default 1). top_k is an integer from0 to2097152 (default0/off), also accepted as an OpenAI
Chat extension. OpenAI falsy values retain the existing unset semantics; Messages requires the documented integer type. It keeps the highest raw logits, breaking ties by lowest token
ID, before the existing temperature/nucleus/keyed-race policy. Temperature0
remains greedy. Zero or a count at least the vocabulary retains the old set.
Positive truncation defines a distinct sampling reference, and does not imply
equality to an untruncated original-reference trajectory.
Version `2026-10-21` refuses all three sampling fields, following the current
[official version history](https://platform.claude.com/docs/en/api/versioning).
`stream` is boolean. Up to four nonempty `stop_sequences`, each at most 256
UTF-8 bytes, use the shared content-only stop matcher.

Thinking supports `disabled`, `enabled` with integer `budget_tokens` (at least
1024 and below `max_tokens`), and `adaptive` with `output_config.effort`.
Each level takes its effort from the model's prompt format: DeepSeek-V4.1-Flash's native
levels, low 50, medium/high/xhigh 75 and max 100. Enabled uses the requested hard cap.
Adaptive reserves an answer token and caps reasoning at one quarter of the
available output at low, three quarters at medium/high/xhigh, and all remaining
output at max. Available output is the smaller of max_tokens and the actual context room after tokenization. An explicit enabled budget that cannot fit is refused; adaptive is clamped to that room. The model may finish reasoning sooner. The cap includes the
closing native token. The engine commits the actual `</think>` token when
needed and continues decoding from it, suppressing speculation in reasoning
so a sampled successor cannot cross that forced boundary. Closing preserves complete UTF-8 characters and may occur up to three tokens early. A token that finishes one character and starts another can be reduced to the reserved continuation byte tokens before closing. A character that the model itself leaves unfinished goes out as U+FFFD, as without a cap. The decoder recognizes the actual closing control token; literal text spelling it does not close reasoning. Tool calls inside budgeted reasoning are malformed output and fail only that request.

The Messages template keeps supplied prior thinking through the encoder's
existing keep-thinking option. Each prior turn retains its own mode/effort;
the next turn's effort instruction is placed after the shared history. Thus
changing the next mode or budget does not rewrite the cached history. Pass
thinking blocks back unchanged, including their opaque local signature
annotation. This annotation records the prior native effort; it is not an
Anthropic cryptographic signature or Claude provenance. Thinking SSE includes
thinking and signature deltas. Usage includes actual reasoning-token counts.

On vision-capable placements, user content and tool results accept image
blocks alongside text. For example, replace the ellipsis in
`{"type":"image","source":{"type":"base64","media_type":"image/webp","data":"…"}}`
with base64 bytes, or give `{"type":"url","url":"https://…"}` as the source. The
bytes decide the format, not `media_type`. See [image formats and limits](USAGE.md).

`cache_control` is accepted and ignored on the request, system and content
blocks and tools: the server manages cache lifetime itself.

## What agent clients send

Clients built on Anthropic's SDK, Claude Code among them, send more than the
text. Accepted:

- The path with a query, `/v1/messages?beta=true`, and any `anthropic-beta`
  header. Neither turns anything on; what a beta asks for in the body is read
  by the rules here.
- `metadata`: its `user_id` joins the cache namespace at `--cache_scope=0`, and
  so does an `x-claude-code-session-id` header. Sessions are then kept apart;
  `--cache_scope=1` lets one user's sessions share a prompt's beginning.
- `context_management`: ignored. It asks to leave out older blocks; the server
  keeps the whole context.
- `thinking.display` (`summarized`, `omitted`): ignored. The answer always
  carries the whole thinking, which the next turn needs to find its history in
  the cache.
- A tool's `type:"custom"` and `eager_input_streaming`, which changes nothing:
  tool input is streamed as it is drawn.
- `output_config.effort` without thinking, which then steers nothing.
- `output_config.format` with a `json_schema`: the answer is held to the
  schema as with Chat's `response_format` (see [JSON answers](USAGE.md)).

- `role:"system"` entries among the messages, at their place in the
  conversation, which the prompt format has a mark for. Their
  `output_config.effort` holds from there on; an entry may name an effort and
  say nothing. They come after a turn's tool results and may be last.

To start Claude Code against this server (`[1m]` is not sent; it tells the
client that the context holds 1M tokens):

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8321 ANTHROPIC_AUTH_TOKEN="$ANEMONE_API_KEY" \
ANTHROPIC_MODEL='anemone[1m]' ANTHROPIC_DEFAULT_HAIKU_MODEL=anemone \
CLAUDE_CODE_ATTRIBUTION_HEADER=0 claude
```

Claude Code puts a short block at the head of the system prompt, with its
version and a fingerprint of the conversation (before 2.1.181, of the request).
It is part of the prompt here. Start Claude Code with
`CLAUDE_CODE_ATTRIBUTION_HEADER=0`, which leaves the block out, or no two
conversations begin alike, and with an older version no turn finds the one
before it in the cache. See Anthropic's
[gateway guide](https://code.claude.com/docs/en/llm-gateway-protocol).

A refused field is named in the API's words, `defer_loading: Extra inputs are
not permitted`. Claude Code 2.1.310 reads that: refused twice for this field of
its tool search, it sends the same request with all its tools and goes on so
for the whole conversation.

Measured with the 1214 weights on PP5 (21 Dec 2026; Claude Code 2.1.310 on
another host through a tunnel, with the tools Read, Write and Edit): three
small coding tasks, one session and then two at once, each finished with the
right answer, in 6, 6 and 8 turns (19.2, 21.5 and 30.8 s). Each session's first
request was refused twice for `defer_loading` and then sent with all 16 tools.
Its first turn read 10,971 tokens, the first token after 3.5 s alone and
6.4 / 7.3 s two at once; every later turn found the one before it in the cache,
the first token after 0.12 to 0.35 s.

Documents, nonempty citations, persistent state, hosted tools, other null
controls, redacted/encrypted thinking and unknown fields remain unsupported,
and so does counting tokens (`/v1/messages/count_tokens`). There is no
`max_tokens:0` prompt-cache warming.

Responses contain Message thinking/text/tool_use blocks and stop reasons `end_turn`,
`max_tokens`, `model_context_window_exceeded`, `tool_use` or `stop_sequence`, with the matched string for the
last case. Usage reports local rendered prompt and actual generated token
counts, including EOS and tool delimiters. It omits Anthropic billing/cache
fields. A generated call that this API cannot carry fails no answer. In a tool name each byte outside ASCII letters, digits, underscores and hyphens becomes an underscore, and what is past 64 bytes is dropped. A call whose arguments are not one JSON object (or hold NaN, Infinity or a repeated key), and one past the 128th go out as a text block, `NAME ARGUMENTS`, and count as no call. An invoke without a name is passed over beside calls; a block in which no call can be read goes out as text, as it is. The block is read by the tolerant grammar (`--dsml_parsing=tolerant`, the default): an invoke still open at the end token closes there and is a call; an invoke cut by `max_tokens` goes out as a text block after the calls, never as a call (a verbatim replay reads it, as above); text between tags goes out as text, before the next call (a verbatim replay reads it too). Under `--dsml_parsing=reference` all such calls produce `api_error`, malformed markup does so if no complete call exists, and a malformed or trailing suffix behind a complete call is discarded, as before. Completed calls remain replayable and the reason is tool_use at EOS or max_tokens at the output limit. Context exhaustion uses model_context_window_exceeded. These reasons are accepted for both supported versions.

SSE uses named message/content-block events, text or JSON deltas, cumulative
output usage in `message_delta` and terminal `message_stop`; there is no
`[DONE]`. Errors after the stream starts emit `event:error` without a success
terminal. Errors use `{type:"error",error:{type,message}}`. Queue saturation
retains native HTTP 503 with `Retry-After` and `overloaded_error`; a server that
stops answers likewise, and a stream it cuts ends in an error event of that type.

The contract was reviewed against the official
[Messages](https://platform.claude.com/docs/en/api/messages/create),
[streaming](https://platform.claude.com/docs/en/build-with-claude/streaming),
[errors](https://platform.claude.com/docs/en/api/errors),
[tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls)
and [thinking](https://platform.claude.com/docs/en/build-with-claude/extended-thinking)
documentation on 2026-11-07.

CPU validation on Linux (the separate sampler_top_k_card_test is a prepared GPU gate and must use normal explicit GPU admission):

```sh
make -j4 build/release/server_messages_test build/release/ds41f_server_messages_test
./build/release/server_messages_test
./build/release/ds41f_server_messages_test
python3 tools/serving/messages_contract_test.py build/release/server_messages_test build/release/ds41f_server_messages_test
```

The first binary is the generic fixture, which answers on the tests' synthetic prompt format; the second is the
model's own, which answers in its own tool-call syntax (the cut call, text between calls and invalid arguments run
there alone; tool turns and budgeted reasoning calls run on both). Without it (a build whose `MODELS` names no model), its tests skip.
`make python_tests` runs the suite over the debug build's two.

The Python suite uses real sockets and the native CPU fixture. If installed
in that Python environment, the official `anthropic` SDK also checks complete
responses, stream accumulation and tool-result replay. CPU evidence does not
qualify native-model correctness, tool quality, full-context operation or
performance. Real-model tests require the operator's normal guarded admission.

Resource layout: the shared sampler settings record is20 bytes (16 before top_k,32 in the earlier adapter). The four-rank exchange retains two physical phases plus one512-byte optional entry barrier (2560 bytes per card in total), rather than100 phases/102400 bytes. The512-byte entry area is appended after every existing stage workspace; the entry-address table uses spare space in the original256-byte peer allocation, preserving all main offsets; extra top-k/nucleus reductions reuse those slots with a separate even tag and clear each consumed optional record before the next publication barrier. The entry barrier and an odd final phase protect rows that skip calls. Optional payload/tag publication uses system release/acquire ordering; the default path keeps its existing tags and exchanges. top_k unset retains the existing reduction sequence and arithmetic. Formatter state is inline and borrows the poll thread's existing prompt scratch. The retained bounded frontend storage deviation is documented in STYLE.md. Input/normalized body limits return413; string/complexity limits return400; actual allocation failures return500.
