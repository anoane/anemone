/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_pretokenizer.c: DeepSeek-V4.1-Flash's pre-tokenizer, of the tables kind 0 (engine/input/tokenizer/tokenizer.h's
 * struct pretokenizer): every pack's tables before kinds are kind 0, this one. A segment is cut by the three splits of
 * tokenizer.json, each applied to every piece of the one before: numbers in groups of up to three; runs of the second
 * split's range (DS41F_CLASS_SECOND_SPLIT, the class bit the converter writes from its pattern); the third split's
 * pattern, run as the reference's regular expression engine runs it, which tries the alternatives in order at a
 * position and takes the first that matches, greedy and with backtracking, on a piece whose end is the end of its
 * text:
 *   A  [ASCII punctuation or symbol][A-Za-z]+
 *   B  [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
 *   C   ?[\p{P}\p{S}]+[\r\n]*
 *   D  \s*[\r\n]+          after backtracking: the run of whitespace up to its last line break
 *   E  \s+(?!\S)           the run of whitespace, less its last character unless the piece ends with it
 *   F  \s+
 * B takes its optional character only when letters or marks follow it, and a mark there is the same as the run of
 * letters and marks from the position; so B is that run when the first character is a letter or a mark, else the
 * optional character and the run after it. A match and the text between two matches are pieces alike, each through
 * tokenizer_piece_encode. Its tables check: no code point is a number and of the second split's range at once.
 */
#include "ds41f_chat_template.h"

#include "engine/input/tokenizer/tokenizer_classes.h"

#define DIGITS_PER_GROUP 3 /* \p{N}{1,3} */
#define DS41F_CLASS_SECOND_SPLIT \
	TOKENIZER_CLASS_KIND_FIRST /* what the second split gathers into runs */

/* Short names for the classes. */
#define LETTER TOKENIZER_CLASS_LETTER
#define LETTER_OR_MARK (TOKENIZER_CLASS_LETTER | TOKENIZER_CLASS_MARK)
#define NUMBER TOKENIZER_CLASS_NUMBER
#define SYMBOL TOKENIZER_CLASS_PUNCTUATION_OR_SYMBOL
#define WHITESPACE TOKENIZER_CLASS_WHITESPACE
#define SECOND_SPLIT DS41F_CLASS_SECOND_SPLIT

static bool is_line_break(unsigned char byte)
{
	return byte == '\r' || byte == '\n';
}

/* Where the third split's match at position ends: position itself when no alternative matches there. */
static size_t match_end(const struct tokenizer_class_view *classes,
			const unsigned char *text, size_t position, size_t end)
{
	const struct tokenizer_character first =
		tokenizer_character_at(classes, text, position, end);
	const size_t second_position = position + first.byte_count;
	const struct tokenizer_character second =
		tokenizer_character_at(classes, text, second_position, end);
	if (text[position] < TOKENIZER_ASCII_END &&
	    (first.classes & SYMBOL) != 0 && (second.classes & LETTER) != 0 &&
	    text[second_position] < TOKENIZER_ASCII_END) {
		return tokenizer_run_end(classes, text, second_position, end,
					 LETTER, true); /* A */
	}
	if ((first.classes & LETTER_OR_MARK) != 0) {
		return tokenizer_run_end(classes, text, position, end,
					 LETTER_OR_MARK, false); /* B */
	}
	if ((first.classes & SYMBOL) == 0 && !is_line_break(text[position]) &&
	    (second.classes & LETTER_OR_MARK) != 0) {
		return tokenizer_run_end(classes, text, second_position, end,
					 LETTER_OR_MARK, false); /* B */
	}
	const size_t symbols_begin =
		text[position] == ' ' && (second.classes & SYMBOL) != 0 ?
			second_position :
			position;
	size_t match = tokenizer_run_end(classes, text, symbols_begin, end,
					 SYMBOL, false); /* C */
	if (match > symbols_begin) {
		while (match < end && is_line_break(text[match])) {
			match++;
		}
		return match;
	}
	size_t space_end = position, last_character = position,
	       last_line_break_end = position;
	for (struct tokenizer_character character = first;
	     (character.classes & WHITESPACE) != 0;
	     character =
		     tokenizer_character_at(classes, text, space_end, end)) {
		last_character = space_end;
		space_end += character.byte_count;
		last_line_break_end = is_line_break(text[last_character]) ?
					      space_end :
					      last_line_break_end;
	}
	return last_line_break_end > position ? last_line_break_end /* D */
	       :
	       space_end == end || last_character == position ?
						space_end :
						last_character; /* E, F */
}

/* The third split of a piece of the second: its matches, and the text between them, each through BPE. */
static MUST_CHECK result_status encode_third_split(
	struct tokenizer_encoder *encoder,
	const struct tokenizer_segment *segment, size_t position, size_t end)
{
	result_status status = STATUS_OK;
	size_t gap_begin = position;
	while (status == STATUS_OK && position < end) {
		const size_t piece_end = match_end(
			segment->classes, segment->text, position, end);
		if (piece_end == position) {
			position += tokenizer_character_at(segment->classes,
							   segment->text,
							   position, end)
					    .byte_count;
			continue;
		}
		status = gap_begin < position ?
				 tokenizer_piece_encode(encoder, gap_begin,
							position) :
				 STATUS_OK;
		status = status == STATUS_OK ?
				 tokenizer_piece_encode(encoder, position,
							piece_end) :
				 status;
		position = gap_begin = piece_end;
	}
	return status == STATUS_OK && gap_begin < end ?
		       tokenizer_piece_encode(encoder, gap_begin, end) :
		       status;
}

/* A segment: the first split's groups of numbers, the second's runs, the third inside both. */
static MUST_CHECK result_status
segment_encode(struct tokenizer_encoder *encoder,
	       const struct tokenizer_segment *segment)
{
	const struct tokenizer_class_view *const classes = segment->classes;
	const unsigned char *const text = segment->text;
	const size_t end = segment->end;
	result_status status = STATUS_OK;
	for (size_t position = segment->position;
	     status == STATUS_OK && position < end;) {
		const struct tokenizer_character first =
			tokenizer_character_at(classes, text, position, end);
		size_t piece_end = position + first.byte_count;
		struct tokenizer_character next =
			tokenizer_character_at(classes, text, piece_end, end);
		if ((first.classes & NUMBER) != 0) {
			for (unsigned digits = 1; digits < DIGITS_PER_GROUP &&
						  (next.classes & NUMBER) != 0;
			     digits++) {
				piece_end += next.byte_count;
				next = tokenizer_character_at(classes, text,
							      piece_end, end);
			}
			status = tokenizer_piece_encode(encoder, position,
							piece_end);
		} else {
			while (next.byte_count > 0 &&
			       (next.classes & NUMBER) == 0 &&
			       (next.classes & SECOND_SPLIT) ==
				       (first.classes & SECOND_SPLIT)) {
				piece_end += next.byte_count;
				next = tokenizer_character_at(classes, text,
							      piece_end, end);
			}
			status = encode_third_split(encoder, segment, position,
						    piece_end);
		}
		position = piece_end;
	}
	return status;
}

/* The tables of this kind: no code point is a number and of the second split's range at once. */
static const char *tables_check(const uint8_t *class_blocks, size_t class_count)
{
	for (size_t index = 0; index < class_count; index++) {
		if ((class_blocks[index] & NUMBER) != 0 &&
		    (class_blocks[index] & SECOND_SPLIT) != 0) {
			return "never a number of the second split's range";
		}
	}
	return NULL;
}

const struct pretokenizer ds41f_pretokenizer_kind_0 = {
	.tables_kind = 0,
	.kind_classes = DS41F_CLASS_SECOND_SPLIT,
	.tables_check = tables_check,
	.segment_encode = segment_encode,
};
