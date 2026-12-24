/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * model_prompt.h: what the engine and a model share about prompt formats. A format is a chat
 * template with its effort scale and reasoning markers; formats are shared many to many with architectures, so they
 * are a registry of their own, not fields of a model entry. Each lives in its owning model's prompt/ folder and is
 * listed in that model's module.mk (PROMPT_FORMATS_<m>); the build writes model_prompt_format_list[] into model_list.c,
 * as it writes the model list. A checkpoint names its default format, and another model reaches a format by name at
 * run time, never by include.
 *
 * A format's tool calls (struct model_tool_calls): the grammar of the calls block its model writes and its readers,
 * the reference's and the tolerant one, with the names of the repairs the tolerant reading counts. The server holds
 * the answer's bytes and gives text and calls out: it looks for the block's opening through the table while it
 * holds content back, then hands the block's bytes to the table's readers as they arrive, which write each call's
 * arguments as JSON into the server's buffers (common/byte_buffer.h) and give calls and text that is no call to the
 * server's sink. The server owns every buffer, the block, the declared names and the held tail it lends a reading.
 */
#ifndef MODEL_PROMPT_H
#define MODEL_PROMPT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "common/byte_buffer.h"
#include "common/json.h"
#include "common/status.h"
#include "engine/input/tokenizer/tokenizer.h"

/* Request images a prompt may carry (IMAGE_MAX_IMAGES) */
#define MODEL_PROMPT_MOST_IMAGES 256u
/* The engine's own wire text: a Messages thinking block's signature is it and the turn's effort in decimal digits,
 * which a format's template reads back from a replayed turn */
#define MODEL_PROMPT_SIGNATURE_PREFIX "anemone-v1-effort-"
#define MODEL_PROMPT_MOST_EFFORT \
	100u /* the APIs' integer effort: 0 (thinking off) to it; every format's efforts lie at or below it */
/* The kinds of repair a format's tolerant reading of calls may count: the tool-call repairs counter's label values
 * (the server's counters keep v0.0.6's size, the first model's 12 kinds) */
#define MODEL_PROMPT_MOST_REPAIR_KINDS 12u
/* The declared tool names a reading resolves against: each name behind its uint32_t length, or this length alone for
 * a name too long to keep (the names are then not whole) */
#define MODEL_TOOL_NAME_NOT_KEPT UINT32_MAX

/* The APIs' level words, an index of effort_of_level[]: Chat's reasoning_effort names all eight, Messages'
 * output_config.effort low, medium, high, xhigh and max */
enum model_prompt_effort_level {
	MODEL_PROMPT_EFFORT_NONE,
	MODEL_PROMPT_EFFORT_OFF,
	MODEL_PROMPT_EFFORT_MINIMAL,
	MODEL_PROMPT_EFFORT_LOW,
	MODEL_PROMPT_EFFORT_MEDIUM,
	MODEL_PROMPT_EFFORT_HIGH,
	MODEL_PROMPT_EFFORT_XHIGH,
	MODEL_PROMPT_EFFORT_MAX,
	MODEL_PROMPT_EFFORT_LEVELS
};

struct model_prompt_options {
	uint32_t reasoning_effort; /* the format's effort_lowest to effort_highest */
	bool is_thinking; /* false is the encoder's "chat" mode: thinking off */
	bool drops_thinking; /* the encoder's drop_thinking: earlier reasoning is not kept */
	bool continues_final_message; /* the last message is the start of the answer to continue */
	bool stable_turns; /* opt-in per-turn reasoning, independent of the next turn mode */
	/* the schema an answer is to fit, JSON of its own: told on the first message as the encoder tells a
	 * message's response_format; NULL: none */
	const char *response_format;
	size_t response_format_byte_count;
};

/* Image source offsets refer to the messages_json given to render_spans, including the URL's JSON quotes.
 * prompt_byte_offset identifies the placeholder written by the template, after tool-result sorting. */
struct model_prompt_image {
	size_t url_begin, url_end;
	uint32_t prompt_byte_offset;
	bool raw_base64;
	bool low_detail; /* the part's detail is "low" */
};

/* Owned result of render_spans; free(spans) after encoding. No prompt or JSON bytes are borrowed. */
struct model_prompt_spans {
	struct tokenizer_span *spans;
	uint32_t count;
	struct model_prompt_image images[MODEL_PROMPT_MOST_IMAGES];
	uint32_t image_count;
};

/* A reference reading's step (call_read): the next whole call, the block's closing, or neither yet */
enum model_tool_call_reading {
	MODEL_TOOL_CALL_UNFINISHED,
	MODEL_TOOL_CALL_WHOLE,
	MODEL_TOOL_CALLS_CLOSED,
	MODEL_TOOL_CALLS_MALFORMED
};

/* A block's opening found in held text: its first byte with the spaces it trims, its opening head, and whether the
 * reference's rule reads it first */
struct model_tool_calls_opening {
	size_t begin, head_begin, head_end;
	bool is_reference;
};

/* What a reading gives out as it reads: a whole call (its name resolved against the declared names, its JSON
 * arguments), and text of the block that is no call with the stray heads it forms with the content given out before
 * it; nothing more once *is_finished */
struct model_tool_calls_sink {
	void *context;
	void (*call)(void *context, struct json_bytes name,
		     const struct byte_buffer *arguments);
	void (*text)(void *context, const char *bytes, size_t count,
		     uint32_t stray_heads);
	const bool *is_finished;
};

/* An answer's block as a tolerant reading leaves it between pieces */
struct model_tool_calls_state {
	size_t read; /* the bytes of the block whose calls were given out */
	uint32_t call_count; /* the calls read of it, given out as calls or as text */
	bool is_tolerant; /* the reference's rule refused the block: read tolerantly from read */
	bool is_closed;
};

/* A whole block of calls as the model writes it, piece by piece, for an answer held to one (json_constraint.h): white
 * space may stand between a piece that ends a tag and the next that begins one, nowhere else. */
enum model_call_text {
	MODEL_CALLS_BEGIN, /* from the content's end on */
	MODEL_CALL_BEGIN, /* to the quote before the name */
	MODEL_CALL_OPENED, /* from behind the name's closing quote */
	MODEL_PARAMETER_BEGIN, /* to the quote before its name */
	MODEL_STRING_OPENED, /* from behind that name's closing quote; a string as it is comes next */
	MODEL_VALUE_OPENED, /* the same; a JSON value comes next */
	MODEL_PARAMETER_END,
	MODEL_CALL_END,
	MODEL_CALLS_END,
	MODEL_CALL_TEXTS
};
#define MODEL_MARKER_WHOLE \
	UINT32_MAX /* marker_read: a spelling of the marker is whole */
struct model_call_markup {
	const char *texts[MODEL_CALL_TEXTS];
	const char *
		marker; /* a token's text that stands in such pieces alone, MODEL_PARAMETER_END among them */
	/* The format's tolerant reading of the marker, a byte at a time: the state behind byte, from state (0: none of
	 * it read), MODEL_MARKER_WHOLE once a spelling the format's reader takes is whole; NULL: marker alone */
	uint32_t (*marker_read)(uint32_t state, uint32_t byte);
};

/* A format's tool calls; the table is const and set once per format, the server reads it through its run's format */
struct model_tool_calls {
	/* The reference's beginning of a block, which ends the content: the reference rule looks for it alone */
	const char *reference_begin;
	uint32_t reference_begin_bytes;
	/* The last bytes of the content given out that a tolerant reading joins text between tags to (the server keeps
	 * them at the end of its held bytes), and the longest head: server_open checks both against its held room */
	uint32_t held_tail_bytes, head_most_bytes;
	/* The byte a whole call of the reference's reading leaves unread at its end: the unread text after the
	 * calls skips it */
	char reference_call_end;
	/* The repairs' names by kind, at most MODEL_PROMPT_MOST_REPAIR_KINDS, and the two kinds the server counts
	 * itself: heads it gave out as text, a block given out as text */
	const char *const *repair_names;
	uint32_t repair_count, repair_stray, repair_as_text;
	/* The tolerant search of count held bytes: the first head that opens a block, true; else false and the longest
	 * tail that may still begin one */
	bool (*opening_found)(const char *text, size_t count,
			      struct model_tool_calls_opening *opening,
			      size_t *tail_out);
	/* Where content given out up to until stops: before a whole head it would cut (avoids_cut), and with holds_open
	 * before a head the end cuts while the bytes held back stay within most_held; the whole heads of what goes out,
	 * stray ones, in *heads_out */
	size_t (*text_end)(const char *text, size_t count, size_t until,
			   bool avoids_cut, bool holds_open, size_t most_held,
			   uint32_t *heads_out);
	/* The reference's reading of the block's next whole call from *read_at: its name, its arguments' JSON, *read_at
	 * advanced (is_last: the block's bytes are all there) */
	uint32_t (*call_read)(const struct byte_buffer *block, size_t *read_at,
			      struct json_bytes *name_out,
			      struct byte_buffer *arguments, bool is_last);
	/* The block read on from *state, by the reference's rule first, then tolerantly, its calls and text given out
	 * to sink; held_tail the server's held tail of held_tail_bytes (is_limited: is_last at a request limit). True
	 * when memory ran short. */
	bool (*block_read)(const struct byte_buffer *block,
			   const struct byte_buffer *names, char *held_tail,
			   bool is_last, bool is_limited,
			   struct model_tool_calls_state *state,
			   const struct model_tool_calls_sink *sink);
	/* A finished block read again as one piece: its repairs, added by kind to repairs */
	void (*block_repairs)(const struct byte_buffer *block,
			      const struct byte_buffer *names, bool is_limited,
			      uint32_t repairs[MODEL_PROMPT_MOST_REPAIR_KINDS]);
	struct model_call_markup markup; /* as the reference's reading takes it */
};

struct model_prompt_format {
	const char *name; /* unique in the build */
	uint32_t effort_lowest, effort_highest,
		effort_default; /* the template's scale; effort_highest is also the effort of thinking off */
	/* An API level word's effort; 0: thinking off */
	uint32_t effort_of_level[MODEL_PROMPT_EFFORT_LEVELS];
	/* The end of reasoning: held back while streaming, encoded once at start; its length taken once */
	const char *reasoning_end;
	uint32_t reasoning_end_bytes;
	/* The prompt's bytes of a request's messages and tools (NULL: none) and its trusted spans, to feed
	 * tokenizer_encode_spans; the format's template owns the contract (in its model's prompt folder) */
	MUST_CHECK result_status (*render_spans)(
		const char *messages_json, size_t messages_byte_count,
		const char *tools_json, size_t tools_byte_count,
		const struct model_prompt_options *options, char *prompt_out,
		size_t prompt_capacity, size_t *prompt_byte_count_out,
		struct model_prompt_spans *spans_out);
	/* Its tool calls (NULL: none; a server answering it refuses that) */
	const struct model_tool_calls *calls;
};

/* The build's formats in MODELS' order, each model's in its PROMPT_FORMATS order (model_list.c) */
extern const struct model_prompt_format *const model_prompt_format_list[];
extern const uint32_t model_prompt_format_count;

/* The format of that name, or NULL for a NULL name or one this build does not carry */
const struct model_prompt_format *model_prompt_format_named(const char *name);

#endif
