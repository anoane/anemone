/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_tool_calls.c: DeepSeek-V4.1-Flash's tool calls, contract in ds41f_tool_calls.h: the DSML grammar, its marker
 * heads, the reference's reader and the tolerant one, name resolution and the repair kinds, as the format's calls
 * table.
 *
 * The server holds an answer's bytes back and gives them out (engine/server/api/chat_completions.c): it asks this
 * table where a block opens in what it holds, then hands it the block's bytes as they arrive. A reading writes each
 * call's arguments as JSON into the server's buffer (common/byte_buffer.h) as it reads the call, and gives the call and
 * the text between tags to the server's sink; with no sink it only counts the repairs. The text between tags is
 * joined to the last bytes of the content given out before it (the held tail the server lends), so that a head the
 * client's joined text holds is counted stray.
 */
#include "ds41f_tool_calls.h"

#include <ctype.h>
#include <stdint.h>
#include <string.h>

#include "common/json.h"

/* The DSML of encoding.py's parse_tool_calls, its tokens as it searches them. */
#define DSML "｜DSML｜"
#define REFERENCE_BLOCK_SPACES \
	"\n\n" /* what the reference trims before a block */
#define CALLS_BEGIN            \
	REFERENCE_BLOCK_SPACES \
	"<" DSML " calls" /* tool_calls_start_token: ends the content */
#define CALLS_END "</" DSML " calls>"
#define INVOKE_BEGIN "<" DSML " invoke"
#define INVOKE_END "</" DSML " invoke"
#define PARAMETER_BEGIN "<" DSML " parameter"
#define PARAMETER_END "/" DSML " parameter"
#define NAME_OPENING "name=\""
#define NAME_CLOSING "\">"
#define NAMESPACE_SEPARATOR "::"
#define PARAMETER_NAME_OPENING " name=\""
#define STRING_TRUE "\" string=\"true\">"
#define STRING_FALSE "\" string=\"false\">"
#define PARAMETER_VALUE_END '<'
#define PYTHON_ASCII_SPACES " \t\n\r\f\v\x1c\x1d\x1e\x1f"
/* The tolerant reading (ds41f_tool_calls.h): a head's spaces, bars and words, a tag's marks. */
#define MARKER_SPACES " \t\r\n"
#define ASCII_END 0x80u /* the marker spaces are ASCII bytes */
#define WIDE_BAR "\xEF\xBD\x9C" /* U+FF5C */
#define NARROW_BAR '|'
#define MARKER_WORD "dsml"
#define HEAD_OPENING '<'
#define HEAD_CLOSING_MARK '/'
#define TAG_END '>'
#define ATTRIBUTE_EQUALS '='
#define DOUBLE_QUOTE '"'
#define SINGLE_QUOTE '\''
#define LINE_FEED '\n'
#define LINE_FEEDS_TRIMMED 2u /* before a block: the reference's two, at most */
#define NAME_WORD "name"
#define STRING_WORD "string"
#define EXACT_NAME_OPENING " name=\""
#define EXACT_STRING_OPENING "\" string=\""
#define EXACT_TAG_CLOSING "\">"
#define WORD_TRUE "true" /* the string attribute: a JSON string */
#define DIGIT_TRUE "1"
#define WORD_FALSE "false" /* as written */
#define DIGIT_FALSE "0"
#define FOLDED_SEPARATOR \
	'_' /* '-' reads as '_' when names are compared folded */
#define UNFOLDED_SEPARATOR '-'
#define JSON_FIRST_BYTES \
	"{[-0123456789tfn" /* a number, true, false, null, an object or an array */
#define JSON_UNQUOTED_REFUSED "NI" /* NaN, Infinity */
#define HEAD_SPACE_RUNS \
	5u /* after "<", the closing mark, each bar and the word */
/* A head at its longest: "<", the closing mark, two bars, the word, the longest keyword and its runs of spaces. */
#define MARKER_HEAD_MOST_BYTES                                             \
	(sizeof("</" WIDE_BAR MARKER_WORD WIDE_BAR "function_calls") - 1 + \
	 (size_t)(DS41F_MARKER_SPACE_MAX * HEAD_SPACE_RUNS))
/* While a block is read, the last bytes of the content given out, at the end of held: a head the next text between
 * tags completes begins in them. */
#define JOIN_TAIL_BYTES (DS41F_MARKER_SPACE_MAX + MARKER_HEAD_MOST_BYTES)
/* A marker_read state: its phase (enum marker_phase), and below the bytes read of the phase's bar or word */
#define MARKER_PHASE_SHIFT 4u
#define MARKER_READ_MASK ((1u << MARKER_PHASE_SHIFT) - 1u)
#define WIDE_BAR_BYTES (sizeof(WIDE_BAR) - 1u)
#define MARKER_WORD_BYTES (sizeof(MARKER_WORD) - 1u)

/* ---- DSML heads -------------------------------------------------------------------------------------------- */

enum marker_keyword { KEYWORD_BLOCK, KEYWORD_INVOKE, KEYWORD_PARAMETER };
/* The keywords of a head, then the reference's own of each kind (by enum marker_keyword). */
static const struct {
	const char *word;
	uint32_t keyword;
} marker_keywords[] = { { "calls", KEYWORD_BLOCK },
			{ "function_calls", KEYWORD_BLOCK },
			{ "tool_calls", KEYWORD_BLOCK },
			{ "invoke", KEYWORD_INVOKE },
			{ "parameter", KEYWORD_PARAMETER } };
static const char *const reference_keywords[] = { "calls", "invoke",
						  "parameter" };
enum head_match { HEAD_NONE, HEAD_PARTIAL, HEAD_WHOLE };
enum head_step { STEP_FIRST_BAR, STEP_WORD, STEP_SECOND_BAR, STEP_KEYWORD };

struct marker_head {
	size_t begin, end;
	uint32_t keyword; /* enum marker_keyword */
	bool is_closing, is_exact; /* exact: as the reference spells it */
};

static bool is_marker_space(char byte)
{
	return byte != '\0' && strchr(MARKER_SPACES, byte) != NULL;
}

/* The end of the run of marker spaces at at, SIZE_MAX when the run is longer than a head takes. */
static size_t marker_spaces_skipped(const char *text, size_t at, size_t end)
{
	size_t position = at;
	while (position < end && is_marker_space(text[position])) {
		position++;
	}
	return position - at <= DS41F_MARKER_SPACE_MAX ? position : SIZE_MAX;
}

/* How the bytes at at spell word (in any case when folds): whole, its end in *end_out, or cut by the end. */
static uint32_t word_read(const char *text, size_t at, size_t end,
			  const char *word, bool folds, size_t *end_out)
{
	const size_t length = strlen(word);
	const size_t available = end - at < length ? end - at : length;
	for (size_t index = 0; index < available; index++) {
		const unsigned char byte = (unsigned char)text[at + index];
		if ((folds ? tolower(byte) : byte) !=
		    (unsigned char)word[index]) {
			return HEAD_NONE;
		}
	}
	*end_out = at + length;
	return available == length ? HEAD_WHOLE : HEAD_PARTIAL;
}

enum marker_phase { PHASE_FIRST_BAR, PHASE_WORD, PHASE_SECOND_BAR };

static uint32_t marker_state(uint32_t phase, uint32_t read)
{
	return phase << MARKER_PHASE_SHIFT | read;
}

/* A marker begins with a bar: the narrow one whole, or the first byte of the wide one. */
static uint32_t marker_begun(uint32_t byte)
{
	return byte == (unsigned char)NARROW_BAR ?
		       marker_state(PHASE_WORD, 0) :
	       byte == (unsigned char)WIDE_BAR[0] ?
		       marker_state(PHASE_FIRST_BAR, 1u) :
		       0u;
}

/* The marker as head_read takes it between a head's "<" and its keyword, a byte at a time (model_call_markup's
 * marker_read): a bar, marker spaces, the word in any case, marker spaces, a bar. Runs of spaces of any length are
 * taken, so that a held answer's walk refuses every head this reading would take. */
static uint32_t marker_read(uint32_t state, uint32_t byte)
{
	const uint32_t phase = state >> MARKER_PHASE_SHIFT,
		       read = state & MARKER_READ_MASK;
	if (phase == PHASE_WORD) {
		if (byte < ASCII_END && is_marker_space((char)byte) &&
		    (read == 0 || read == MARKER_WORD_BYTES))
			return state;
		if (read < MARKER_WORD_BYTES &&
		    (uint32_t)tolower((int)byte) ==
			    (unsigned char)MARKER_WORD[read])
			return state + 1u;
		if (read == MARKER_WORD_BYTES &&
		    byte == (unsigned char)NARROW_BAR)
			return MODEL_MARKER_WHOLE;
		if (read == MARKER_WORD_BYTES &&
		    byte == (unsigned char)WIDE_BAR[0])
			return marker_state(PHASE_SECOND_BAR, 1u);
	} else if (read != 0 && byte == (unsigned char)WIDE_BAR[read]) {
		return read + 1u < WIDE_BAR_BYTES ? state + 1u :
		       phase == PHASE_FIRST_BAR ? marker_state(PHASE_WORD, 0) :
						  MODEL_MARKER_WHOLE;
	}
	return marker_begun(byte);
}

/* Whether a head may begin at the byte: its "<", or the "/" of a closing head that leaves its "<" out. */
static bool is_head_start(char byte)
{
	return byte == HEAD_OPENING || byte == HEAD_CLOSING_MARK;
}

/* A head at at: "<" WS ["/" WS] bar WS "DSML" WS bar WS keyword, or a closing head without its "<" (the reference's
 * own PARAMETER_END has none): "/" WS bar WS "DSML" WS bar WS keyword, never spelled exactly. */
static uint32_t head_read(const char *text, size_t at, size_t end,
			  struct marker_head *head)
{
	const bool is_bare = text[at] == HEAD_CLOSING_MARK;
	size_t position = marker_spaces_skipped(text, at + 1, end), after = 0;
	uint32_t keyword = 0;
	const bool is_closing =
		is_bare ||
		(position < end && text[position] == HEAD_CLOSING_MARK);
	position = is_closing && !is_bare ?
			   marker_spaces_skipped(text, position + 1, end) :
			   position;
	for (uint32_t step = STEP_FIRST_BAR; step <= STEP_KEYWORD; step++) {
		if (position == SIZE_MAX) {
			return HEAD_NONE;
		}
		if (position == end) {
			return HEAD_PARTIAL;
		}
		uint32_t match = HEAD_NONE;
		if (step == STEP_WORD) {
			match = word_read(text, position, end, MARKER_WORD,
					  true, &after);
		} else if (step == STEP_KEYWORD) {
			for (keyword = 0;
			     keyword < sizeof(marker_keywords) /
					       sizeof(marker_keywords[0]);
			     keyword++) {
				match = word_read(text, position, end,
						  marker_keywords[keyword].word,
						  true, &after);
				if (match != HEAD_NONE) {
					break;
				}
			}
		} else if (text[position] == NARROW_BAR) {
			match = HEAD_WHOLE;
			after = position + 1;
		} else {
			match = word_read(text, position, end, WIDE_BAR, false,
					  &after);
		}
		if (match != HEAD_WHOLE) {
			return match;
		}
		position = step == STEP_KEYWORD ?
				   after :
				   marker_spaces_skipped(text, after, end);
	}
	const uint32_t kind = marker_keywords[keyword].keyword;
	const char *const reference = reference_keywords[kind];
	const char *const prefix = is_closing ? "</" DSML " " : "<" DSML " ";
	*head = (struct marker_head){
		.begin = at,
		.end = position,
		.keyword = kind,
		.is_closing = is_closing,
		.is_exact = position - at ==
				    strlen(prefix) + strlen(reference) &&
			    memcmp(text + at, prefix, strlen(prefix)) == 0 &&
			    memcmp(text + position - strlen(reference),
				   reference, strlen(reference)) == 0
	};
	return HEAD_WHOLE;
}

/* The first whole head of text from at to end; HEAD_PARTIAL, with head->begin, when none is and the end cuts one
 * that may still be; HEAD_NONE. */
static uint32_t next_head(const char *text, size_t at, size_t end,
			  struct marker_head *head)
{
	for (size_t position = at; position < end; position++) {
		const uint32_t match =
			is_head_start(text[position]) ?
				head_read(text, position, end, head) :
				HEAD_NONE;
		if (match == HEAD_PARTIAL) {
			head->begin = position;
		}
		if (match != HEAD_NONE) {
			return match;
		}
	}
	return HEAD_NONE;
}

static bool head_opens_block(const struct marker_head *head)
{
	return !head->is_closing && head->keyword != KEYWORD_PARAMETER;
}

/* How many marker spaces right before head_begin, none before begin, a block trims: up to its last two line feeds,
 * at most DS41F_MARKER_SPACE_MAX. */
static size_t spaces_trimmed(const char *text, size_t begin, size_t head_begin)
{
	size_t length = 0;
	uint32_t feeds = 0;
	while (head_begin - length > begin && feeds < LINE_FEEDS_TRIMMED &&
	       is_marker_space(text[head_begin - length - 1])) {
		length++;
		feeds += text[head_begin - length] == LINE_FEED ? 1u : 0u;
	}
	return length < DS41F_MARKER_SPACE_MAX ? length :
						 DS41F_MARKER_SPACE_MAX;
}

/* The first head of the count bytes that opens a block, true, with its place and that of the spaces it trims; else
 * false and the longest tail that may still begin one: a head the end cuts and the spaces before it, or the spaces
 * at the end. The heads passed over are stray. */
static bool block_opening_found(const char *text, size_t count,
				struct marker_head *opening, size_t *begin_out,
				size_t *tail_out)
{
	for (size_t position = 0;;) {
		const uint32_t match =
			next_head(text, position, count, opening);
		if (match == HEAD_WHOLE && head_opens_block(opening)) {
			*begin_out = opening->begin -
				     spaces_trimmed(text, 0, opening->begin);
			return true;
		}
		if (match != HEAD_WHOLE) {
			const size_t from =
				match == HEAD_PARTIAL ? opening->begin : count;
			*tail_out =
				count - (from - spaces_trimmed(text, 0, from));
			return false;
		}
		position = opening->end;
	}
}

/* Where text given out up to until stops so that it cuts no whole head: that head's beginning, or until. */
static size_t head_cut_avoided(const char *text, size_t count, size_t until)
{
	struct marker_head head = { 0 };
	for (size_t position = 0;
	     next_head(text, position, count, &head) == HEAD_WHOLE;
	     position = head.end) {
		if (head.end > until) {
			return head.begin < until ? head.begin : until;
		}
	}
	return until;
}

/* The whole heads of the first count bytes: given out as text, each a stray one. */
static uint32_t heads_counted(const char *text, size_t count)
{
	struct marker_head head = { 0 };
	uint32_t heads = 0;
	for (size_t position = 0;
	     next_head(text, position, count, &head) == HEAD_WHOLE;
	     position = head.end) {
		heads++;
	}
	return heads;
}

/* Where content given out up to until stops so that it ends in no head the end cuts: that head's beginning, while
 * the bytes held back stay within a stop string's room, or until. A block's text between tags may complete such a
 * head; held, it is still in held when the block begins (joined_heads). */
static size_t open_head_held(const char *text, size_t count, size_t until,
			     size_t most_held)
{
	struct marker_head head = { 0 };
	for (size_t at = until > MARKER_HEAD_MOST_BYTES ?
				 until - MARKER_HEAD_MOST_BYTES :
				 0;
	     at < until; at++) {
		if (is_head_start(text[at]) &&
		    head_read(text, at, until, &head) == HEAD_PARTIAL) {
			return count - at <= most_held ? at : until;
		}
	}
	return until;
}

/* Where the block's opening head begins: after the spaces it trimmed. */
static size_t block_head(const struct byte_buffer *block)
{
	size_t at = 0;
	while (at < block->count && is_marker_space(block->bytes[at])) {
		at++;
	}
	return at;
}

/* ---- calls ------------------------------------------------------------------------------------------------- */

/* The place of the first of two tokens in the block at or after from, and which is first (0 or 1); the block's count
 * when neither is there yet. */
static size_t first_found(const struct byte_buffer *block, size_t from,
			  const char *first, const char *second,
			  uint32_t *which_out)
{
	const char *const at_first = block->bytes != NULL ?
					     memmem(block->bytes + from,
						    block->count - from, first,
						    strlen(first)) :
					     NULL;
	const char *const at_second = block->bytes != NULL ?
					      memmem(block->bytes + from,
						     block->count - from,
						     second, strlen(second)) :
					      NULL;
	*which_out = at_second != NULL && (at_first == NULL ||
					   at_second < at_first) ?
			     1u :
			     0u;
	return at_first == NULL && at_second == NULL ?
		       block->count :
		       (size_t)((*which_out == 1u ? at_second : at_first) -
				block->bytes);
}

static bool is_python_space(char byte) /* \s of an ASCII text */
{
	return byte != '\0' && strchr(PYTHON_ASCII_SPACES, byte) != NULL;
}

/* The bytes of the Python Unicode \s character at at, as UTF-8 (0: none). */
static size_t space_bytes(const char *text, size_t at, size_t end)
{
	static const char *const unicode_spaces[] = {
		"\xc2\x85",	"\xc2\xa0",	"\xe1\x9a\x80", "\xe2\x80\x80",
		"\xe2\x80\x81", "\xe2\x80\x82", "\xe2\x80\x83", "\xe2\x80\x84",
		"\xe2\x80\x85", "\xe2\x80\x86", "\xe2\x80\x87", "\xe2\x80\x88",
		"\xe2\x80\x89", "\xe2\x80\x8a", "\xe2\x80\xa8", "\xe2\x80\xa9",
		"\xe2\x80\xaf", "\xe2\x81\x9f", "\xe3\x80\x80"
	};
	if (at < end && is_python_space(text[at])) {
		return 1;
	}
	for (size_t index = 0;
	     at < end &&
	     index < sizeof(unicode_spaces) / sizeof(unicode_spaces[0]);
	     index++) {
		const size_t length = strlen(unicode_spaces[index]);
		if (length <= end - at &&
		    memcmp(text + at, unicode_spaces[index], length) == 0) {
			return length;
		}
	}
	return 0;
}

/* Python's Unicode \s, as UTF-8. In particular the reference also allows it before name=. */
static size_t spaces_skipped(const char *text, size_t begin, size_t end)
{
	for (size_t bytes = space_bytes(text, begin, end); bytes != 0;
	     bytes = space_bytes(text, begin, end)) {
		begin += bytes;
	}
	return begin;
}

/* A tag's final > followed by any whitespace, including none. */
static bool is_call_separator(const char *text, size_t begin, size_t end)
{
	return begin < end && text[begin] == '>' &&
	       spaces_skipped(text, begin + 1, end) == end;
}

/* One parameter's content, between its token and "/｜DSML｜ parameter": ' name="K" string="true|false">V<' as the
 * reference's expression reads it, the name up to the first string mark. False when it is not that. */
static bool parameter_read(const char *text, size_t begin, size_t end,
			   struct json_bytes *name_out,
			   struct json_bytes *value_out, bool *is_string_out)
{
	if (end > begin && text[end - 1] == '\n') {
		end--; /* Python's $ also matches before a final LF */
	}
	const size_t name_begin = begin + strlen(PARAMETER_NAME_OPENING);
	if (end - begin < strlen(PARAMETER_NAME_OPENING) + 1 ||
	    text[end - 1] != PARAMETER_VALUE_END ||
	    memcmp(text + begin, PARAMETER_NAME_OPENING,
		   strlen(PARAMETER_NAME_OPENING)) != 0) {
		return false;
	}
	const char *const string_true =
		memmem(text + name_begin, end - 1 - name_begin, STRING_TRUE,
		       strlen(STRING_TRUE));
	const char *const string_false =
		memmem(text + name_begin, end - 1 - name_begin, STRING_FALSE,
		       strlen(STRING_FALSE));
	const bool is_string =
		string_true != NULL &&
		(string_false == NULL || string_true < string_false);
	const char *const mark = is_string ? string_true : string_false;
	if (mark == NULL) {
		return false;
	}
	const size_t value_begin =
		(size_t)(mark - text) +
		(is_string ? strlen(STRING_TRUE) : strlen(STRING_FALSE));
	*name_out = (struct json_bytes){ text + name_begin,
					 (size_t)(mark - text) - name_begin };
	*value_out = (struct json_bytes){ text + value_begin,
					  end - 1 - value_begin };
	*is_string_out = is_string;
	return true;
}

/* Rescan already validated spans instead of imposing a parameter-count limit absent from the reference. */
static bool parameter_name_repeated(const struct byte_buffer *block,
				    size_t first, size_t current,
				    struct json_bytes name)
{
	while (first < current) {
		const char *const end = memmem(block->bytes + first,
					       current - first, PARAMETER_END,
					       strlen(PARAMETER_END));
		struct json_bytes previous_name = { NULL, 0 },
				  previous_value = { NULL, 0 };
		bool is_string = false;
		if (end == NULL ||
		    !parameter_read(
			    block->bytes, first, (size_t)(end - block->bytes),
			    &previous_name, &previous_value, &is_string) ||
		    json_compare_bytes(&previous_name, &name) == 0) {
			return true;
		}
		const size_t after =
			(size_t)(end - block->bytes) + strlen(PARAMETER_END);
		const char *const next =
			memmem(block->bytes + after, current - after,
			       PARAMETER_BEGIN, strlen(PARAMETER_BEGIN));
		if (next == NULL) {
			break;
		}
		first = (size_t)(next - block->bytes) + strlen(PARAMETER_BEGIN);
	}
	return false;
}

/* The JSON of a value as a member's text: written as JSON when a string, as the model wrote it else. */
static void arguments_member_write(struct byte_buffer *arguments,
				   struct json_bytes name,
				   struct json_bytes value, bool is_string,
				   bool is_first)
{
	byte_buffer_write(arguments, ", ", is_first ? 0 : strlen(", "));
	byte_buffer_string(arguments, name.data, name.count);
	byte_buffer_text(arguments, ": ");
	if (is_string) {
		byte_buffer_string(arguments, value.data, value.count);
	} else {
		byte_buffer_write(arguments, value.data, value.count);
	}
}

/* Reference token searches and attributes, with whitespace allowed between tags. No verdict before the next whole
 * delimiter: even its bytes may still be split. Live invokes require >; final parsing also permits reference EOFs. */
static uint32_t call_read(const struct byte_buffer *block, size_t *read_at,
			  struct json_bytes *name_out,
			  struct byte_buffer *arguments, bool is_last)
{
	const char *const text = block->bytes;
	uint32_t which = 0, parameter_count = 0;
	size_t at =
		first_found(block, *read_at, INVOKE_BEGIN, CALLS_END, &which);
	if (at == block->count) {
		return MODEL_TOOL_CALL_UNFINISHED;
	}
	if (!is_call_separator(text, *read_at, at)) {
		return MODEL_TOOL_CALLS_MALFORMED;
	}
	if (which == 1u) {
		*read_at = at + strlen(CALLS_END);
		return MODEL_TOOL_CALLS_CLOSED;
	}
	size_t name_begin = at + strlen(INVOKE_BEGIN);
	at = first_found(block, name_begin, PARAMETER_BEGIN, INVOKE_END,
			 &which);
	if (at == block->count && !is_last) {
		return MODEL_TOOL_CALL_UNFINISHED;
	}
	name_begin = spaces_skipped(text, name_begin, at);
	if (at - name_begin < strlen(NAME_OPENING) + strlen(NAME_CLOSING) ||
	    memcmp(text + name_begin, NAME_OPENING, strlen(NAME_OPENING)) !=
		    0) {
		return MODEL_TOOL_CALLS_MALFORMED;
	}
	name_begin += strlen(NAME_OPENING);
	size_t name_end = name_begin;
	for (;;) {
		const char *const closing = memmem(text + name_end,
						   at - name_end, NAME_CLOSING,
						   strlen(NAME_CLOSING));
		if (closing == NULL) {
			return MODEL_TOOL_CALLS_MALFORMED;
		}
		name_end = (size_t)(closing - text);
		if (spaces_skipped(text, name_end + strlen(NAME_CLOSING), at) ==
		    at) {
			break;
		}
		name_end++;
	}
	*name_out =
		(struct json_bytes){ text + name_begin, name_end - name_begin };
	const char *const qualified = memmem(name_out->data, name_out->count,
					     NAMESPACE_SEPARATOR,
					     strlen(NAMESPACE_SEPARATOR));
	if (qualified != NULL &&
	    memmem(qualified + strlen(NAMESPACE_SEPARATOR),
		   name_out->count - (size_t)(qualified - name_out->data) -
			   strlen(NAMESPACE_SEPARATOR),
		   NAMESPACE_SEPARATOR, strlen(NAMESPACE_SEPARATOR)) != NULL) {
		return MODEL_TOOL_CALLS_MALFORMED;
	}
	arguments->count = 0;
	byte_buffer_text(arguments, "{");
	const size_t first_parameter = at + strlen(PARAMETER_BEGIN);
	which = at == block->count ?
			1u :
			which; /* reference permits EOF after the name */
	while (which == 0u) { /* a parameter's token */
		const size_t content_begin = at + strlen(PARAMETER_BEGIN);
		const char *const content_end = memmem(
			text + content_begin, block->count - content_begin,
			PARAMETER_END, strlen(PARAMETER_END));
		struct json_bytes name = { NULL, 0 }, value = { NULL, 0 };
		bool is_string = false;
		if (content_end == NULL) {
			return MODEL_TOOL_CALL_UNFINISHED;
		}
		if (!parameter_read(text, content_begin,
				    (size_t)(content_end - text), &name, &value,
				    &is_string) ||
		    parameter_name_repeated(block, first_parameter,
					    content_begin, name)) {
			return MODEL_TOOL_CALLS_MALFORMED;
		}
		arguments_member_write(arguments, name, value, is_string,
				       parameter_count++ == 0);
		const size_t after =
			(size_t)(content_end - text) + strlen(PARAMETER_END);
		at = first_found(block, after, PARAMETER_BEGIN, INVOKE_END,
				 &which);
		if (at == block->count && !is_last) {
			return MODEL_TOOL_CALL_UNFINISHED;
		}
		if (!is_call_separator(text, after, at)) {
			return MODEL_TOOL_CALLS_MALFORMED;
		}
		which = at == block->count ?
				1u :
				which; /* and after a parameter's separator */
	}
	const size_t after_invoke =
		at < block->count ? at + strlen(INVOKE_END) : at;
	if (after_invoke == block->count && !is_last) {
		return MODEL_TOOL_CALL_UNFINISHED;
	}
	if (after_invoke < block->count && text[after_invoke] != '>') {
		return MODEL_TOOL_CALLS_MALFORMED;
	}
	byte_buffer_text(arguments, "}");
	*read_at = after_invoke; /* the next separator consumes this > */
	return MODEL_TOOL_CALL_WHOLE;
}

/* ---- the tolerant reading of calls -------------------------------------------------------------------------- */

enum tag_stop { STOP_NONE, STOP_HEAD, STOP_WAIT, STOP_END };
enum string_form { FORM_MISSING, FORM_STRING, FORM_AS_WRITTEN };
enum unit_kind {
	UNIT_UNFINISHED,
	UNIT_CALL,
	UNIT_UNNAMED,
	UNIT_CLOSED,
	UNIT_END,
	UNIT_CUT /* an invoke a request limit cut: text, never a call */
};

struct marker_tag {
	size_t end; /* after its ">", or at the head or the end that ends it */
	struct json_bytes name,
		string; /* the last value of each; data NULL: none */
};

/* One parameter of the invoke being read: its name and value as places of the block. */
struct call_parameter {
	size_t name_begin, name_end, value_begin, value_end;
	uint32_t form; /* enum string_form */
};

/* One reading of the block from where it stands: by the reference's rule until it refuses an invoke, then
 * tolerantly. It gives the calls and the text between tags out to sink, or with sink NULL only counts. */
struct calls_reading {
	const struct model_tool_calls_sink *sink;
	char *tail; /* the server's held tail of JOIN_TAIL_BYTES, which text between tags joins */
	/* The block, and the declared names or NULL. */
	const struct byte_buffer *block, *names;
	/* The block's bytes so far, its opening head and where the reading stands. */
	const char *text;
	size_t end, head, at;
	uint32_t call_count;
	/* is_limited: is_last at a request limit, where an invoke the end cut is no call */
	bool is_last, is_limited, is_tolerant, is_closed;
	/* The invoke's records, and the text between tags since the last call. */
	struct byte_buffer parameters, between;
	/* The repairs of the invokes read since the last one taken, and of those taken. */
	uint32_t repairs[DS41F_CALLS_REPAIR_KINDS],
		counted[DS41F_CALLS_REPAIR_KINDS];
};

/* What ends a part of a tag at at: a whole head, or the end; STOP_WAIT where a later byte may decide (the end
 * before the last, a head it cuts). */
static uint32_t stop_at(const char *text, size_t at, size_t end, bool is_last)
{
	struct marker_head head = { 0 };
	if (at == end) {
		return is_last ? STOP_END : STOP_WAIT;
	}
	const uint32_t match = is_head_start(text[at]) ?
				       head_read(text, at, end, &head) :
				       HEAD_NONE;
	return match == HEAD_WHOLE		 ? STOP_HEAD :
	       match == HEAD_PARTIAL && !is_last ? STOP_WAIT :
						   STOP_NONE;
}

static bool is_quote(char byte)
{
	return byte == DOUBLE_QUOTE || byte == SINGLE_QUOTE;
}

/* Whether bytes are word, in any case. */
static bool is_word(struct json_bytes bytes, const char *word)
{
	bool is_same = bytes.data != NULL && bytes.count == strlen(word);
	for (size_t index = 0; is_same && index < bytes.count; index++) {
		is_same = tolower((unsigned char)bytes.data[index]) ==
			  (unsigned char)word[index];
	}
	return is_same;
}

/* The bytes without the Python whitespace at either end. */
static struct json_bytes bytes_trimmed(struct json_bytes bytes)
{
	const size_t begin = spaces_skipped(bytes.data, 0, bytes.count);
	size_t last = begin;
	for (size_t at = begin; at < bytes.count;) {
		const size_t space = space_bytes(bytes.data, at, bytes.count);
		at += space != 0 ? space : 1u;
		last = space == 0 ? at : last;
	}
	return (struct json_bytes){ bytes.data + begin, last - begin };
}

/* The tag whose attributes begin at at, its head's end: in any order, with spaces around "=", quoted with " or '
 * or bare; a quote that does not close before a head or the end ends at its first ">", which ends the tag. False
 * while bytes still to come may change it. */
static bool tag_read(const char *text, size_t at, size_t end, bool is_last,
		     struct marker_tag *tag)
{
	*tag = (struct marker_tag){ 0 };
	for (size_t position = at;;) {
		position = spaces_skipped(text, position, end);
		uint32_t stop = stop_at(text, position, end, is_last);
		if (stop == STOP_WAIT) {
			return false;
		}
		if (stop != STOP_NONE || text[position] == TAG_END) {
			tag->end = stop != STOP_NONE ? position : position + 1;
			return true;
		}
		size_t name_end = position;
		while ((stop = stop_at(text, name_end, end, is_last)) ==
			       STOP_NONE &&
		       space_bytes(text, name_end, end) == 0 &&
		       text[name_end] != ATTRIBUTE_EQUALS &&
		       text[name_end] != TAG_END && !is_quote(text[name_end])) {
			name_end++;
		}
		if (stop == STOP_WAIT) {
			return false;
		}
		if (name_end == position) {
			position++; /* a stray "=" or quote */
			continue;
		}
		const struct json_bytes name = { text + position,
						 name_end - position };
		position = spaces_skipped(text, name_end, end);
		stop = stop_at(text, position, end, is_last);
		if (stop == STOP_WAIT) {
			return false;
		}
		if (stop != STOP_NONE || text[position] != ATTRIBUTE_EQUALS) {
			continue; /* an attribute with no value */
		}
		position = spaces_skipped(text, position + 1, end);
		stop = stop_at(text, position, end, is_last);
		if (stop == STOP_WAIT) {
			return false;
		}
		const bool is_quoted = stop == STOP_NONE &&
				       is_quote(text[position]);
		const size_t value_begin = position + (is_quoted ? 1u : 0u);
		size_t scan = value_begin, greater = SIZE_MAX;
		while ((stop = stop_at(text, scan, end, is_last)) ==
			       STOP_NONE &&
		       (is_quoted ? text[scan] != text[position] :
				    space_bytes(text, scan, end) == 0 &&
					    text[scan] != TAG_END)) {
			greater = greater == SIZE_MAX && text[scan] == TAG_END ?
					  scan :
					  greater;
			scan++;
		}
		if (stop == STOP_WAIT) {
			return false;
		}
		const bool is_cut = is_quoted && stop != STOP_NONE &&
				    greater != SIZE_MAX;
		const struct json_bytes value = { text + value_begin,
						  (is_cut ? greater : scan) -
							  value_begin };
		tag->name = is_word(name, NAME_WORD) ? value : tag->name;
		tag->string = is_word(name, STRING_WORD) ? value : tag->string;
		if (is_cut) {
			tag->end = greater + 1;
			return true;
		}
		position = is_quoted && stop == STOP_NONE ? scan + 1 : scan;
	}
}

/* Whether a tag (its attributes from at) is the reference's: ">" alone, ' name="N">' after an invoke head, or
 * ' name="N" string="true">' (or "false") after a parameter head. */
static bool is_tag_exact(const char *text, size_t at,
			 const struct marker_head *head,
			 const struct marker_tag *tag)
{
	const size_t length = tag->end - at,
		     name_at = at + strlen(EXACT_NAME_OPENING);
	if (head->is_closing || head->keyword == KEYWORD_BLOCK) {
		return length == 1 && text[at] == TAG_END;
	}
	const bool is_parameter = head->keyword == KEYWORD_PARAMETER;
	const size_t string_at =
		name_at + tag->name.count + strlen(EXACT_STRING_OPENING);
	const size_t expected = strlen(EXACT_NAME_OPENING) + tag->name.count +
				strlen(EXACT_TAG_CLOSING) +
				(is_parameter ? strlen(EXACT_STRING_OPENING) +
							tag->string.count :
						0);
	return tag->name.data == text + name_at && length == expected &&
	       memcmp(text + at, EXACT_NAME_OPENING,
		      strlen(EXACT_NAME_OPENING)) == 0 &&
	       memcmp(text + tag->end - strlen(EXACT_TAG_CLOSING),
		      EXACT_TAG_CLOSING, strlen(EXACT_TAG_CLOSING)) == 0 &&
	       (!is_parameter ||
		(tag->string.data == text + string_at &&
		 memcmp(text + name_at + tag->name.count, EXACT_STRING_OPENING,
			strlen(EXACT_STRING_OPENING)) == 0 &&
		 ((tag->string.count == strlen(WORD_TRUE) &&
		   memcmp(tag->string.data, WORD_TRUE, strlen(WORD_TRUE)) ==
			   0) ||
		  (tag->string.count == strlen(WORD_FALSE) &&
		   memcmp(tag->string.data, WORD_FALSE, strlen(WORD_FALSE)) ==
			   0))));
}

static void tag_counted(struct calls_reading *reading,
			const struct marker_head *head,
			const struct marker_tag *tag)
{
	reading->repairs[DS41F_CALLS_REPAIR_MARKER_SPELLING] +=
		head->is_exact ? 0u : 1u;
	reading->repairs[DS41F_CALLS_REPAIR_ATTRIBUTE] +=
		is_tag_exact(reading->text, head->end, head, tag) ? 0u : 1u;
}

/* Text between tags, without the spaces around it, kept to go out as content. */
static void text_between(struct calls_reading *reading, size_t begin,
			 size_t end)
{
	const struct json_bytes text = bytes_trimmed(
		(struct json_bytes){ reading->text + begin, end - begin });
	if (text.count != 0) {
		byte_buffer_write(&reading->between, text.data, text.count);
		reading->repairs[DS41F_CALLS_REPAIR_TEXT_IN_BLOCK]++;
	}
}

static uint32_t string_form_of(struct json_bytes string)
{
	return is_word(string, WORD_TRUE) || is_word(string, DIGIT_TRUE) ?
		       FORM_STRING :
	       is_word(string, WORD_FALSE) || is_word(string, DIGIT_FALSE) ?
		       FORM_AS_WRITTEN :
		       FORM_MISSING;
}

/* A value a missing string attribute writes as it is: JSON as json.loads reads it, a number, literal, object or
 * array, with no NaN or Infinity. */
static bool is_json_value(struct json_bytes value)
{
	struct json_value document = { 0 };
	return value.count != 0 &&
	       json_read_document(value.data, value.count, &document) ==
		       JSON_DOCUMENT_VALID &&
	       strchr(JSON_FIRST_BYTES, document.text[document.begin]) !=
		       NULL &&
	       !json_has_unquoted(document, JSON_UNQUOTED_REFUSED);
}

/* Whether two names are one ignoring case and '-'/'_'. */
static bool names_fold_equal(struct json_bytes first, struct json_bytes second)
{
	bool is_same = first.count == second.count;
	for (size_t index = 0; is_same && index < first.count; index++) {
		const int one = tolower((unsigned char)first.data[index]),
			  other = tolower((unsigned char)second.data[index]);
		is_same =
			(one == UNFOLDED_SEPARATOR ? FOLDED_SEPARATOR : one) ==
			(other == UNFOLDED_SEPARATOR ? FOLDED_SEPARATOR :
						       other);
	}
	return is_same;
}

/* The declared tool a call's name is: itself, else the first one it is ignoring case and '-'/'_' (counted), never
 * by prefix; with none, the name as written (counted when the names are whole: none too long, no memory refused).
 * One pass over the names for each call given out. */
static struct json_bytes name_resolved(const struct byte_buffer *names,
				       struct json_bytes name,
				       uint32_t *repairs)
{
	const size_t count =
		names != NULL && names->bytes != NULL ? names->count : 0;
	struct json_bytes folded = { NULL, 0 };
	bool is_whole = count != 0 && !names->is_short;
	uint32_t length = 0;
	for (size_t at = 0; at + sizeof(length) <= count;) {
		memcpy(&length, names->bytes + at, sizeof(length));
		at += sizeof(length);
		if (length == MODEL_TOOL_NAME_NOT_KEPT) {
			is_whole = false;
			continue;
		}
		if (length > count - at) {
			is_whole = false;
			break; /* a name memory cut */
		}
		const struct json_bytes tool = { names->bytes + at, length };
		if (tool.count == name.count &&
		    memcmp(tool.data, name.data, name.count) == 0) {
			return name;
		}
		folded = folded.data == NULL && names_fold_equal(tool, name) ?
				 tool :
				 folded;
		at += length;
	}
	repairs[DS41F_CALLS_REPAIR_NAME_FOLDED] += folded.data != NULL ? 1u :
									 0u;
	repairs[DS41F_CALLS_REPAIR_NAME_UNKNOWN] +=
		folded.data == NULL && is_whole ? 1u : 0u;
	return folded.data != NULL ? folded : name;
}

static struct call_parameter parameter_at(const struct byte_buffer *records,
					  size_t index)
{
	struct call_parameter record = { 0 };
	memcpy(&record, records->bytes + index * sizeof(record),
	       sizeof(record));
	return record;
}

static bool parameter_names_equal(const char *text, struct call_parameter first,
				  struct call_parameter second)
{
	return first.name_end - first.name_begin ==
		       second.name_end - second.name_begin &&
	       memcmp(text + first.name_begin, text + second.name_begin,
		      first.name_end - first.name_begin) == 0;
}

/* The arguments of the invoke's parameters: each name once, in the place of its first, with its last value; one
 * with no name is passed over. */
static void arguments_written(struct calls_reading *reading,
			      struct byte_buffer *arguments)
{
	const struct byte_buffer *const records = &reading->parameters;
	const size_t count = records->count / sizeof(struct call_parameter);
	bool is_first = true;
	arguments->count = 0;
	byte_buffer_text(arguments, "{");
	for (size_t index = 0; index < count; index++) {
		const struct call_parameter parameter =
			parameter_at(records, index);
		if (parameter.name_end == parameter.name_begin) {
			continue; /* a parameter with no name is passed over; its tag is counted */
		}
		bool is_repeated = false;
		for (size_t earlier = 0; earlier < index && !is_repeated;
		     earlier++) {
			is_repeated = parameter_names_equal(
				reading->text, parameter_at(records, earlier),
				parameter);
		}
		reading->repairs[DS41F_CALLS_REPAIR_PARAMETER_REPEATED] +=
			is_repeated ? 1u : 0u;
		struct call_parameter last = parameter;
		for (size_t later = index + 1; later < count && !is_repeated;
		     later++) {
			last = parameter_names_equal(reading->text,
						     parameter_at(records,
								  later),
						     parameter) ?
				       parameter_at(records, later) :
				       last;
		}
		const struct json_bytes value = {
			reading->text + last.value_begin,
			last.value_end - last.value_begin
		};
		if (!is_repeated) {
			arguments_member_write(
				arguments,
				(struct json_bytes){
					reading->text + parameter.name_begin,
					parameter.name_end -
						parameter.name_begin },
				value,
				last.form == FORM_STRING ||
					(last.form == FORM_MISSING &&
					 !is_json_value(value)),
				is_first);
			is_first = false;
		}
	}
	byte_buffer_text(arguments, "}");
}

static void parameter_kept(struct calls_reading *reading,
			   struct call_parameter *parameter, size_t value_end)
{
	parameter->value_end = value_end;
	byte_buffer_write(&reading->parameters, parameter, sizeof(*parameter));
}

/* The invoke from opening (an invoke head, or a parameter head, which opens one with no name) to its end: the next
 * invoke head, its closing, the block's closing or the end. */
static uint32_t invoke_read(struct calls_reading *reading,
			    const struct marker_head *opening, size_t *next_out,
			    struct json_bytes *name_out,
			    struct byte_buffer *arguments)
{
	const char *const text = reading->text;
	struct json_bytes name = { NULL, 0 };
	struct call_parameter parameter = { 0 };
	struct marker_tag tag = { 0 };
	bool is_parameter_open = false, is_cut = false;
	size_t position = opening->begin;
	/* what the group had before this invoke: a cut one gives back its repairs and text between tags */
	uint32_t repairs_before[DS41F_CALLS_REPAIR_KINDS];
	const size_t between_before = reading->between.count;
	memcpy(repairs_before, reading->repairs, sizeof(repairs_before));
	reading->parameters.count = 0;
	if (opening->keyword == KEYWORD_INVOKE) {
		if (!tag_read(text, opening->end, reading->end,
			      reading->is_last, &tag)) {
			return UNIT_UNFINISHED;
		}
		tag_counted(reading, opening, &tag);
		name = tag.name.data != NULL ? bytes_trimmed(tag.name) : name;
		position = tag.end;
	}
	for (;;) {
		struct marker_head head = { 0 };
		if (next_head(text, position, reading->end, &head) !=
		    HEAD_WHOLE) {
			if (!reading->is_last) {
				return UNIT_UNFINISHED;
			}
			if (is_parameter_open) {
				parameter_kept(reading, &parameter,
					       reading->end);
				reading->repairs
					[DS41F_CALLS_REPAIR_CLOSING_IMPLIED]++;
			} else {
				text_between(reading, position, reading->end);
			}
			reading->repairs[DS41F_CALLS_REPAIR_CLOSING_IMPLIED]++;
			*next_out = reading->end;
			is_cut = reading->is_limited;
			break;
		}
		if (is_parameter_open) {
			parameter_kept(reading, &parameter, head.begin);
			is_parameter_open = false;
			if (head.is_closing &&
			    head.keyword == KEYWORD_PARAMETER) {
				if (!tag_read(text, head.end, reading->end,
					      reading->is_last, &tag)) {
					return UNIT_UNFINISHED;
				}
				tag_counted(reading, &head, &tag);
				position = tag.end;
				continue;
			}
			reading->repairs[DS41F_CALLS_REPAIR_CLOSING_IMPLIED]++;
		} else {
			text_between(reading, position, head.begin);
		}
		if ((head.keyword == KEYWORD_INVOKE && !head.is_closing) ||
		    (head.keyword == KEYWORD_BLOCK && head.is_closing)) {
			reading->repairs[DS41F_CALLS_REPAIR_CLOSING_IMPLIED]++;
			*next_out = head.begin;
			break;
		}
		if (!tag_read(text, head.end, reading->end, reading->is_last,
			      &tag)) {
			return UNIT_UNFINISHED;
		}
		tag_counted(reading, &head, &tag);
		position = tag.end;
		if (head.keyword == KEYWORD_PARAMETER && !head.is_closing) {
			const struct json_bytes parameter_name =
				tag.name.data != NULL ?
					bytes_trimmed(tag.name) :
					(struct json_bytes){ text + tag.end,
							     0 };
			parameter = (struct call_parameter){
				.name_begin =
					(size_t)(parameter_name.data - text),
				.name_end =
					(size_t)(parameter_name.data - text) +
					parameter_name.count,
				.value_begin = tag.end,
				.form = string_form_of(tag.string)
			};
			is_parameter_open = true;
			continue;
		}
		if (head.keyword == KEYWORD_INVOKE) {
			*next_out = tag.end;
			break;
		}
		reading->repairs
			[DS41F_CALLS_REPAIR_MARKER_STRAY]++; /* an opening block or closing parameter head in it */
	}
	if (name.count == 0) {
		reading->repairs[DS41F_CALLS_REPAIR_INVOKE_UNNAMED]++;
		return UNIT_UNNAMED;
	}
	if (is_cut) { /* closed by nothing but a request limit: no call */
		memcpy(reading->repairs, repairs_before,
		       sizeof(repairs_before));
		reading->between.count = between_before;
		reading->repairs[DS41F_CALLS_REPAIR_CUT_AT_LIMIT]++;
		*next_out = opening->begin;
		return UNIT_CUT;
	}
	*name_out = name_resolved(reading->names, name, reading->repairs);
	arguments_written(reading, arguments);
	return UNIT_CALL;
}

/* The block's next step from *at: an invoke (a call, or one with no name), its closing, or its end; the text
 * between tags it passes goes to between. */
static uint32_t unit_read(struct calls_reading *reading, size_t *at,
			  struct json_bytes *name_out,
			  struct byte_buffer *arguments)
{
	for (size_t position = *at;;) {
		struct marker_head head = { 0 };
		struct marker_tag tag = { 0 };
		if (next_head(reading->text, position, reading->end, &head) !=
		    HEAD_WHOLE) {
			if (!reading->is_last) {
				return UNIT_UNFINISHED;
			}
			struct marker_head opening = { 0 };
			text_between(reading, position, reading->end);
			/* A block its head opened, closed by the end. */
			reading->repairs[DS41F_CALLS_REPAIR_CLOSING_IMPLIED] +=
				reading->head < reading->end &&
						head_read(reading->text,
							  reading->head,
							  reading->end,
							  &opening) ==
							HEAD_WHOLE &&
						opening.keyword ==
							KEYWORD_BLOCK ?
					1u :
					0u;
			*at = reading->end;
			return UNIT_END;
		}
		text_between(reading, position, head.begin);
		if (head.keyword != KEYWORD_BLOCK && !head.is_closing) {
			return invoke_read(reading, &head, at, name_out,
					   arguments);
		}
		if (!tag_read(reading->text, head.end, reading->end,
			      reading->is_last, &tag)) {
			return UNIT_UNFINISHED;
		}
		tag_counted(reading, &head, &tag);
		if (head.keyword == KEYWORD_BLOCK && head.is_closing) {
			/* A closing only the end decides (its tag's quote open past its first ">") stopped nothing:
			 * the bytes after it are text in the block, to the end (G2). */
			if (reading->is_last) {
				text_between(reading, tag.end, reading->end);
			}
			*at = reading->is_last ? reading->end : tag.end;
			return UNIT_CLOSED;
		}
		reading->repairs[DS41F_CALLS_REPAIR_MARKER_STRAY] +=
			head.begin != reading->head ? 1u : 0u;
		position = tag.end;
	}
}

/* The heads that text between tags forms, alone or with the content given before it (the given tail), counted
 * stray as the client's joined text holds them (G1), the count returned; then the text joins the tail. Its own pieces
 * hold no whole head, so every head counted ends in it. */
static uint32_t joined_heads(char *tail, const char *text, size_t count)
{
	char join[JOIN_TAIL_BYTES + MARKER_HEAD_MOST_BYTES];
	uint32_t heads = 0;
	const size_t taken =
		count < MARKER_HEAD_MOST_BYTES ? count : MARKER_HEAD_MOST_BYTES;
	struct marker_head head = { 0 };
	size_t position = 0;
	memcpy(join, tail, JOIN_TAIL_BYTES);
	memcpy(join + JOIN_TAIL_BYTES, text, taken);
	for (size_t at = 0; at < JOIN_TAIL_BYTES; at++) {
		if (is_head_start(join[at]) &&
		    head_read(join, at, JOIN_TAIL_BYTES + taken, &head) ==
			    HEAD_WHOLE &&
		    head.end > JOIN_TAIL_BYTES) {
			heads++;
			position = head.end - JOIN_TAIL_BYTES;
			break;
		}
	}
	heads += heads_counted(text + position, count - position);
	if (count >= JOIN_TAIL_BYTES) {
		memcpy(tail, text + count - JOIN_TAIL_BYTES, JOIN_TAIL_BYTES);
	} else {
		memmove(tail, tail + count, JOIN_TAIL_BYTES - count);
		memcpy(tail + JOIN_TAIL_BYTES - count, text, count);
	}
	return heads;
}

/* Whether a whole closing block head, in any spelling, begins from at to before until: in the bytes the reference's
 * reading takes, or after where it waits, it ends that reading, and the block is read tolerantly, so that the closing
 * stops generation as a tolerant block's does (a reading stuck in an invoke never sees even the exact closing). */
static bool is_closing_found(const struct calls_reading *reading, size_t at,
			     size_t until)
{
	struct marker_head head = { 0 };
	for (size_t position = at;
	     next_head(reading->text, position, reading->end, &head) ==
		     HEAD_WHOLE &&
	     head.begin < until;
	     position = head.end) {
		if (head.is_closing && head.keyword == KEYWORD_BLOCK) {
			return true;
		}
	}
	return false;
}

/* A call the reading takes: given out when it emits. */
static void call_taken(struct calls_reading *reading, struct json_bytes name,
		       const struct byte_buffer *arguments)
{
	if (reading->sink != NULL) {
		reading->sink->call(reading->sink->context, name, arguments);
	}
	reading->call_count++;
}

/* The block's calls as far as its bytes decide them: by the reference's reading while it accepts each invoke, then
 * tolerantly from the first it refuses, or at the end from where it still waits. The text between tags of the
 * invokes up to a call goes out before it, and after the last call at the block's closing or end. True when memory ran
 * short. */
static bool calls_read(struct calls_reading *reading)
{
	struct byte_buffer arguments = { 0 };
	for (bool is_ended = false;
	     !reading->is_closed && !is_ended &&
	     (reading->sink == NULL || !*reading->sink->is_finished);) {
		struct json_bytes name = { NULL, 0 };
		if (!reading->is_tolerant) {
			/* at a request limit the reference's EOF forms give no call: the tolerant reading decides */
			const size_t from = reading->at;
			uint32_t verdict = call_read(
				reading->block, &reading->at, &name, &arguments,
				reading->is_last && !reading->is_limited);
			if (verdict == MODEL_TOOL_CALL_WHOLE &&
			    is_closing_found(reading, from, reading->at)) {
				reading->at = from;
				verdict = MODEL_TOOL_CALLS_MALFORMED;
			}
			if (verdict == MODEL_TOOL_CALL_WHOLE) {
				call_taken(reading,
					   name_resolved(reading->names,
							 bytes_trimmed(name),
							 reading->counted),
					   &arguments);
			}
			reading->is_closed = verdict == MODEL_TOOL_CALLS_CLOSED;
			if (verdict == MODEL_TOOL_CALL_UNFINISHED &&
			    !reading->is_last &&
			    !is_closing_found(reading, reading->at,
					      reading->end)) {
				break;
			}
			if (verdict == MODEL_TOOL_CALLS_MALFORMED ||
			    verdict == MODEL_TOOL_CALL_UNFINISHED) {
				const bool closes =
					reading->call_count != 0 &&
					reading->at < reading->end &&
					reading->text[reading->at] == TAG_END;
				reading->at =
					reading->call_count == 0 ?
						reading->head :
						reading->at +
							(closes ? 1u : 0u);
				reading->is_tolerant = true;
			}
			continue;
		}
		size_t next = reading->at;
		uint32_t unit = UNIT_UNNAMED;
		memset(reading->repairs, 0, sizeof(reading->repairs));
		reading->between.count = 0;
		while (unit == UNIT_UNNAMED) {
			unit = unit_read(reading, &next, &name, &arguments);
		}
		if (unit == UNIT_UNFINISHED) {
			break;
		}
		for (uint32_t kind = 0; kind < DS41F_CALLS_REPAIR_KINDS;
		     kind++) {
			reading->counted[kind] += reading->repairs[kind];
		}
		reading->at = next;
		if (reading->sink != NULL && reading->between.count != 0 &&
		    (unit == UNIT_CALL || reading->call_count != 0)) {
			const uint32_t heads = joined_heads(
				reading->tail, reading->between.bytes,
				reading->between.count);
			reading->sink->text(reading->sink->context,
					    reading->between.bytes,
					    reading->between.count, heads);
		}
		if (reading->sink != NULL && unit == UNIT_CUT &&
		    reading->call_count != 0) {
			reading->sink->text(reading->sink->context,
					    reading->text + next,
					    reading->end - next, 0);
		}
		if (unit == UNIT_CALL) {
			call_taken(reading, name, &arguments);
		}
		reading->is_closed = unit == UNIT_CLOSED;
		is_ended = unit == UNIT_END || unit == UNIT_CUT;
	}
	const bool is_short = arguments.is_short ||
			      reading->parameters.is_short ||
			      reading->between.is_short;
	byte_buffer_free(&arguments);
	byte_buffer_free(&reading->parameters);
	byte_buffer_free(&reading->between);
	return is_short;
}

/* ---- the calls table ----------------------------------------------------------------------------------------- */

static bool opening_found(const char *text, size_t count,
			  struct model_tool_calls_opening *opening,
			  size_t *tail_out)
{
	struct marker_head head = { 0 };
	size_t begin = 0;
	const bool is_found =
		block_opening_found(text, count, &head, &begin, tail_out);
	*opening = (struct model_tool_calls_opening){
		.begin = begin,
		.head_begin = head.begin,
		.head_end = head.end,
		.is_reference = head.is_exact && head.keyword == KEYWORD_BLOCK
	};
	return is_found;
}

static size_t text_end(const char *text, size_t count, size_t until,
		       bool avoids_cut, bool holds_open, size_t most_held,
		       uint32_t *heads_out)
{
	const size_t whole = avoids_cut ? head_cut_avoided(text, count, until) :
					  until;
	const size_t end =
		holds_open ? open_head_held(text, count, whole, most_held) :
			     whole;
	*heads_out = heads_counted(text, end);
	return end;
}

static bool calls_read_on(const struct byte_buffer *block,
			  const struct byte_buffer *names, char *held_tail,
			  bool is_last, bool is_limited,
			  struct model_tool_calls_state *state,
			  const struct model_tool_calls_sink *sink)
{
	struct calls_reading reading = { .sink = sink,
					 .tail = held_tail,
					 .block = block,
					 .names = names,
					 .text = block->bytes,
					 .end = block->count,
					 .head = block_head(block),
					 .at = state->read,
					 .call_count = state->call_count,
					 .is_last = is_last,
					 .is_limited = is_limited,
					 .is_tolerant = state->is_tolerant,
					 .is_closed = state->is_closed };
	const bool is_short = calls_read(&reading);
	state->read = reading.at;
	state->is_tolerant = reading.is_tolerant;
	state->is_closed = reading.is_closed;
	return is_short;
}

/* The block read again, as one piece: what any split of it repaired (G2). It is read as its pieces left it, first with
 * bytes still to come, where a closing stops it, then as the end decides the rest. */
static void block_repairs(const struct byte_buffer *block,
			  const struct byte_buffer *names, bool is_limited,
			  uint32_t repairs[MODEL_PROMPT_MOST_REPAIR_KINDS])
{
	struct marker_head opening = { 0 };
	const size_t head = block_head(block);
	const bool is_reference = head < block->count &&
				  head_read(block->bytes, head, block->count,
					    &opening) == HEAD_WHOLE &&
				  opening.is_exact &&
				  opening.keyword == KEYWORD_BLOCK;
	struct calls_reading reading = { .block = block,
					 .names = names,
					 .text = block->bytes,
					 .end = block->count,
					 .head = head,
					 .at = is_reference ? opening.end :
							      head,
					 .is_limited = is_limited,
					 .is_tolerant = !is_reference };
	(void)calls_read(&reading);
	if (!reading.is_closed) {
		reading.is_last = true;
		(void)calls_read(&reading);
	}
	reading.counted[DS41F_CALLS_REPAIR_BLOCK_START] +=
		is_reference && head == strlen(REFERENCE_BLOCK_SPACES) &&
				memcmp(block->bytes, REFERENCE_BLOCK_SPACES,
				       head) == 0 ?
			0u :
			1u;
	for (uint32_t kind = 0; kind < DS41F_CALLS_REPAIR_KINDS; kind++) {
		repairs[kind] += reading.counted[kind];
	}
}

/* By enum ds41f_calls_repair: the label values of anemone_dsml_repairs_total. */
static const char *const repair_names[DS41F_CALLS_REPAIR_KINDS] = {
	"block_start",	   "marker_spelling", "attribute",
	"closing_implied", "marker_stray",    "parameter_repeated",
	"name_folded",	   "name_unknown",    "invoke_unnamed",
	"text_in_block",   "block_as_text",   "cut_at_limit"
};
_Static_assert(DS41F_CALLS_REPAIR_KINDS <= MODEL_PROMPT_MOST_REPAIR_KINDS,
	       "the server counts every kind of repair");

const struct model_tool_calls ds41f_tool_calls = {
	.reference_begin = CALLS_BEGIN,
	.reference_begin_bytes = sizeof(CALLS_BEGIN) - 1u,
	.held_tail_bytes = JOIN_TAIL_BYTES,
	.head_most_bytes = MARKER_HEAD_MOST_BYTES,
	.reference_call_end = TAG_END,
	.repair_names = repair_names,
	.repair_count = DS41F_CALLS_REPAIR_KINDS,
	.repair_stray = DS41F_CALLS_REPAIR_MARKER_STRAY,
	.repair_as_text = DS41F_CALLS_REPAIR_BLOCK_AS_TEXT,
	.opening_found = opening_found,
	.text_end = text_end,
	.call_read = call_read,
	.block_read = calls_read_on,
	.block_repairs = block_repairs,
	.markup = { .texts = { [MODEL_CALLS_BEGIN] = (CALLS_BEGIN ">"),
			       [MODEL_CALL_BEGIN] =
				       (INVOKE_BEGIN EXACT_NAME_OPENING),
			       [MODEL_CALL_OPENED] = ">",
			       [MODEL_PARAMETER_BEGIN] =
				       (PARAMETER_BEGIN PARAMETER_NAME_OPENING),
			       [MODEL_STRING_OPENED] = " string=\"true\">",
			       [MODEL_VALUE_OPENED] = " string=\"false\">",
			       [MODEL_PARAMETER_END] = ("<" PARAMETER_END ">"),
			       [MODEL_CALL_END] = (INVOKE_END ">"),
			       [MODEL_CALLS_END] = (CALLS_END) },
		    .marker = DSML,
		    .marker_read = marker_read },
};
