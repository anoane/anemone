/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * json_walk.c: an answer's bytes walked through a schema's parts (json_constraint.h). A place is a pushdown automaton's
 * state: what comes next, and the arrays and objects open around it. One byte takes a place to one other or to none;
 * only the first byte of a value under anyOf leads to several, one an alternative. A number, or a text of enum that is
 * the beginning of another, ends at the byte behind it. Nothing here enters what it cannot end: a comma comes only
 * where another item or key may, and a value only where its least nesting still fits. A block of calls is walked the
 * same way: a call is an object whose braces, colons and commas a model's markup spells.
 */
#include <stdlib.h>
#include <string.h>

#include "common/hooks.h"
#include "common/utf8.h"
#include "engine/runtime/constraint/json_constraint_internal.h"
#include "models/model_prompt.h"

#define FIRST_PRINTED 0x20u /* bytes below stand in no JSON string */
#define LOWER_CASE_BIT 0x20u /* of an ASCII letter */
#define HEX_DIGITS 4u
#define HEX_BITS 4u
#define HEX_LETTERS_FROM 10u
#define HIGH_HALF_FIRST \
	0xD8u /* the first two digits of \u escapes that are half of a pair */
#define LOW_HALF_FIRST 0xDCu
#define LOW_HALF_LAST 0xDFu
#define HEX_DIGITS_OF_HALF 2u /* digits left once those two are read */
#define STRING_ESCAPES "\"\\/bfnrt"
#define HALVES 2u
#define NAMES_A_STEP \
	8u /* names of properties looked at in the time of one step of json_walk_work */

enum place_state {
	PLACE_VALUE, /* a value of part begins here */
	PLACE_FIRST_ITEM, /* behind [ */
	PLACE_FIRST_KEY, /* behind { */
	PLACE_NEXT_KEY, /* behind an object's comma */
	PLACE_KEY, /* in a key: count bytes of it taken, its quote first */
	PLACE_COLON,
	PLACE_STRING,
	PLACE_NUMBER,
	PLACE_TEXT, /* count bytes taken of text_count texts from first_text on */
	PLACE_BEHIND, /* a value ended: the array or object around it goes on, or at depth 0 the answer is whole */
	/* of a block of calls, a call open as an object */
	PLACE_MARK, /* in the markup's text inner, or other while both begin so: count bytes taken */
	PLACE_GAP, /* white space, then inner or other */
	PLACE_NAME, /* a tool's: count bytes taken of text_count texts from first_text on */
	PLACE_PLAIN, /* text as it is: count bytes of what ends it taken, unit of the marker's */
	PLACE_LISTED, /* the same, one of text_count texts, its quote counted */
	PLACE_CALLED /* the calls are whole */
};

enum string_state {
	STRING_PLAIN,
	STRING_SEQUENCE, /* pending bytes left of a UTF-8 sequence, the next from low to high */
	STRING_ESCAPE,
	STRING_HEX, /* pending digits left of unit; is_second: of a pair's second half */
	STRING_PAIR_ESCAPE, /* the second half's \ and u */
	STRING_PAIR_LETTER
};

enum number_state {
	NUMBER_SIGN,
	NUMBER_ZERO,
	NUMBER_WHOLE,
	NUMBER_POINT,
	NUMBER_FRACTION,
	NUMBER_EXPONENT,
	NUMBER_EXPONENT_SIGN,
	NUMBER_EXPONENT_DIGITS
};

struct open_value {
	uint32_t part;
	uint32_t count; /* items begun */
	uint64_t used[PROPERTY_WORDS]; /* properties given */
	bool is_object, is_call;
};

struct place_head {
	uint32_t state, depth;
	uint32_t part; /* of the value that begins, or of the number */
	uint32_t count; /* spaces, digits, or bytes of a text */
	uint32_t first_text, text_count;
	uint32_t inner; /* enum string_state or number_state */
	uint32_t pending, low, high, unit, is_second;
	uint32_t is_other_key; /* the key may still be none of properties' */
	uint32_t other; /* enum model_call_text; MODEL_CALL_TEXTS: none */
	uint32_t has_call; /* outside the calls: one lies before */
	uint32_t marker; /* in text as it is, or a call's JSON string or key: the marker read so far (marker_taken) */
};

struct place {
	struct place_head head; /* uint32_t alone: compared as bytes */
	struct open_value open[JSON_CONSTRAINT_MOST_DEPTH];
};

struct json_walk {
	const struct json_constraint *constraint;
	uint64_t work; /* json_walk_work */
	uint32_t place_count;
	struct place places[JSON_CONSTRAINT_MOST_PLACES + 1u];
};

static bool is_space(uint32_t byte)
{
	return byte == ' ' || byte == '\n' || byte == '\r' || byte == '\t';
}

static bool is_digit(uint32_t byte)
{
	return byte >= '0' && byte <= '9';
}

/* All but the depth is 0 again, so places that come to the same point are equal. */
static void place_set(struct place *place, enum place_state state)
{
	place->head = (struct place_head){ .state = state,
					   .depth = place->head.depth };
}

static bool part_fits(const struct json_constraint *constraint, uint32_t part,
		      uint32_t depth)
{
	return constraint->parts[part].least_depth <=
	       JSON_CONSTRAINT_MOST_DEPTH - depth;
}

/* The first of count texts in order, alike in their first at bytes, whose next byte is not below byte; the text that
 * ends there comes before all. */
static uint32_t text_from(const struct json_constraint *constraint,
			  uint32_t first, uint32_t count, uint32_t at,
			  uint32_t byte)
{
	const unsigned char *const bytes =
		(const unsigned char *)constraint->bytes;
	while (count != 0) {
		const uint32_t half = count / HALVES;
		const struct schema_text *const text =
			&constraint->texts[first + half];
		const bool is_below = text->byte_count <= at ||
				      bytes[text->first_byte + at] < byte;
		first += is_below ? half + 1u : 0;
		count = is_below ? count - half - 1u : half;
	}
	return first;
}

/* The steps of text_from. */
static uint32_t halvings(uint32_t count)
{
	uint32_t steps = 0;
	for (; count != 0; count /= HALVES)
		steps++;
	return steps;
}

/* The texts of the place's range whose next byte this is; the range stays when there are none. */
static bool range_narrowed(const struct json_constraint *constraint,
			   struct place_head *head, uint32_t byte)
{
	const uint32_t end = head->first_text + head->text_count;
	const uint32_t first = text_from(constraint, head->first_text,
					 head->text_count, head->count, byte);
	const uint32_t behind = text_from(constraint, first, end - first,
					  head->count, byte + 1u);
	if (behind == first)
		return false;
	head->first_text = first;
	head->text_count = behind - first;
	head->count++;
	return true;
}

/* A range is in order, so a text whose every byte is taken is its first. */
static bool range_has_whole_text(const struct json_constraint *constraint,
				 const struct place_head *head)
{
	return head->text_count != 0 &&
	       constraint->texts[head->first_text].byte_count == head->count;
}

static bool property_is_free(const struct json_constraint *constraint,
			     const struct place *place, uint32_t text)
{
	const struct open_value *const open =
		&place->open[place->head.depth - 1u];
	const uint32_t index =
		text - constraint->parts[open->part].first_property;
	return (open->used[index / PROPERTY_WORD_BITS] >>
			index % PROPERTY_WORD_BITS &
		1u) == 0 &&
	       part_fits(constraint, constraint->texts[text].part,
			 place->head.depth);
}

static bool has_free_property(const struct json_constraint *constraint,
			      const struct place *place, uint32_t first_text,
			      uint32_t text_count)
{
	for (uint32_t index = 0; index < text_count; index++)
		if (property_is_free(constraint, place, first_text + index))
			return true;
	return false;
}

/* Whether the innermost object may have a key that properties does not name, and whether any key more. */
static bool other_key_fits(const struct json_constraint *constraint,
			   const struct place *place)
{
	const uint32_t additional =
		constraint->parts[place->open[place->head.depth - 1u].part]
			.additional;
	return additional != SCHEMA_NONE &&
	       part_fits(constraint, additional, place->head.depth);
}

static bool key_fits(const struct json_constraint *constraint,
		     const struct place *place)
{
	const struct schema_part *const part =
		&constraint->parts[place->open[place->head.depth - 1u].part];
	return other_key_fits(constraint, place) ||
	       has_free_property(constraint, place, part->first_property,
				 part->property_count);
}

/* The place in a key, its quote taken. */
static bool key_begun(const struct json_constraint *constraint,
		      struct place *place)
{
	const struct schema_part *const part =
		&constraint->parts[place->open[place->head.depth - 1u].part];
	if (!key_fits(constraint, place))
		return false;
	place_set(place, PLACE_KEY);
	place->head.count = 1u;
	place->head.first_text = part->first_property;
	place->head.text_count = part->property_count;
	place->head.is_other_key = other_key_fits(constraint, place);
	return true;
}

static bool object_may_end(const struct json_constraint *constraint,
			   const struct place *place)
{
	const struct open_value *const open =
		&place->open[place->head.depth - 1u];
	const struct schema_part *const part = &constraint->parts[open->part];
	for (uint32_t word = 0; word < PROPERTY_WORDS; word++)
		if ((part->required[word] & ~open->used[word]) != 0)
			return false;
	return true;
}

/* An array or object of the part, where one of them can still end: another of its types may be less nested. */
static bool value_opened(const struct json_constraint *constraint,
			 struct place *place, uint32_t part, bool is_object)
{
	const struct schema_part *const schema = &constraint->parts[part];
	if ((is_object ? schema->object_depth : schema->array_depth) >
	    JSON_CONSTRAINT_MOST_DEPTH - place->head.depth)
		return false;
	place->open[place->head.depth++] =
		(struct open_value){ .part = part, .is_object = is_object };
	place_set(place, is_object ? PLACE_FIRST_KEY : PLACE_FIRST_ITEM);
	return true;
}

static void value_closed(struct place *place)
{
	place->head.depth--;
	place_set(place, PLACE_BEHIND);
}

/* The first byte of a value of a part that is no anyOf. */
static bool value_begun(const struct json_constraint *constraint,
			struct place *place, uint32_t part, uint32_t byte)
{
	const struct schema_part *const schema = &constraint->parts[part];
	const uint32_t types = schema->types;
	if (!part_fits(constraint, part, place->head.depth))
		return false;
	if (schema->has_values || byte == 't' || byte == 'f' || byte == 'n') {
		if (!schema->has_values &&
		    (types & (byte == 'n' ? SCHEMA_NULL : SCHEMA_BOOLEAN)) == 0)
			return false;
		place_set(place, PLACE_TEXT);
		place->head.first_text =
			schema->has_values ? schema->first_value : WORD_FALSE;
		place->head.text_count =
			schema->has_values ? schema->value_count : WORD_COUNT;
		return range_narrowed(constraint, &place->head, byte);
	}
	if (byte == '{')
		return value_opened(constraint, place, part, true);
	if (byte == '[')
		return value_opened(constraint, place, part, false);
	if (byte == '"') {
		place_set(place, PLACE_STRING);
		return (types & SCHEMA_STRING) != 0;
	}
	if ((byte != '-' && !is_digit(byte)) ||
	    (types & (SCHEMA_NUMBER | SCHEMA_INTEGER)) == 0)
		return false;
	place_set(place, PLACE_NUMBER);
	place->head.part = part;
	place->head.inner = byte == '-' ? NUMBER_SIGN :
			    byte == '0' ? NUMBER_ZERO :
					  NUMBER_WHOLE;
	place->head.count = byte == '-' ? 0 : 1u;
	return true;
}

/* A byte of a string outside its escapes: UTF-8 as utf8.h's table has it, of which a token may hold a part. */
static bool plain_byte_taken(struct place_head *head, uint32_t byte)
{
	if (head->inner == STRING_SEQUENCE) {
		if (byte < head->low || byte > head->high)
			return false;
		head->low = TOKENIZER_CONTINUATION_FIRST;
		head->high = TOKENIZER_CONTINUATION_LAST;
		head->pending--;
		if (head->pending == 0)
			head->inner = head->low = head->high = STRING_PLAIN;
		return true;
	}
	if (byte < TOKENIZER_ASCII_END)
		return byte >= FIRST_PRINTED;
	if (byte < TOKENIZER_TWO_BYTE_LEAD_FIRST || byte >= TOKENIZER_LEAD_END)
		return false;
	head->inner = STRING_SEQUENCE;
	head->pending =
		(byte < TOKENIZER_THREE_BYTE_LEAD_FIRST ? TOKENIZER_TWO_BYTES :
		 byte < TOKENIZER_FOUR_BYTE_LEAD_FIRST ? TOKENIZER_THREE_BYTES :
							 TOKENIZER_FOUR_BYTES) -
		1u;
	head->low = byte == TOKENIZER_THREE_BYTE_LEAD_FIRST ?
			    TOKENIZER_THREE_BYTE_SECOND_FIRST :
		    byte == TOKENIZER_FOUR_BYTE_LEAD_FIRST ?
			    TOKENIZER_FOUR_BYTE_SECOND_FIRST :
			    TOKENIZER_CONTINUATION_FIRST;
	head->high = byte == TOKENIZER_SURROGATE_LEAD ?
			     TOKENIZER_SURROGATE_LEAD_SECOND_LAST :
		     byte == TOKENIZER_LAST_LEAD ?
			     TOKENIZER_LAST_LEAD_SECOND_LAST :
			     TOKENIZER_CONTINUATION_LAST;
	return true;
}

/* A digit of \uXXXX. The first two tell half a pair: a first half needs its second behind it, whose first digit is
 * always d, and a second stands alone nowhere. */
static bool hex_digit_taken(struct place_head *head, uint32_t byte)
{
	const uint32_t letter = byte | LOWER_CASE_BIT;
	if (!is_digit(byte) && (letter < 'a' || letter > 'f'))
		return false;
	head->unit =
		head->unit << HEX_BITS |
		(is_digit(byte) ? byte - '0' : letter - 'a' + HEX_LETTERS_FROM);
	head->pending--;
	if (head->is_second != 0 && head->pending == HEX_DIGITS - 1u &&
	    letter != 'd')
		return false;
	if (head->pending == HEX_DIGITS_OF_HALF) {
		const bool is_low = head->unit >= LOW_HALF_FIRST &&
				    head->unit <= LOW_HALF_LAST;
		if (is_low != (head->is_second != 0))
			return false;
		head->low = !is_low && head->unit >= HIGH_HALF_FIRST &&
			    head->unit < LOW_HALF_FIRST;
	}
	if (head->pending == 0) {
		head->inner = head->low != 0 ? STRING_PAIR_ESCAPE :
					       STRING_PLAIN;
		head->low = head->high = head->unit = head->is_second = 0;
	}
	return true;
}

static bool string_byte_taken(struct place *place, uint32_t byte)
{
	struct place_head *const head = &place->head;
	switch (head->inner) {
	case STRING_ESCAPE:
		if (byte == 'u') {
			head->inner = STRING_HEX;
			head->pending = HEX_DIGITS;
			return true;
		}
		head->inner = STRING_PLAIN;
		return byte != 0 && strchr(STRING_ESCAPES, (int)byte) != NULL;
	case STRING_HEX:
		return hex_digit_taken(head, byte);
	case STRING_PAIR_ESCAPE:
		head->inner = STRING_PAIR_LETTER;
		return byte == '\\';
	case STRING_PAIR_LETTER:
		head->inner = STRING_HEX;
		head->pending = HEX_DIGITS;
		head->is_second = 1u;
		return byte == 'u';
	case STRING_PLAIN:
		if (byte == '"') {
			place_set(place, PLACE_BEHIND);
			return true;
		}
		if (byte == '\\') {
			head->inner = STRING_ESCAPE;
			return true;
		}
		return plain_byte_taken(head, byte);
	default:
		return plain_byte_taken(head, byte);
	}
}

/* Whether a markup's text may begin at the place; part: of the value it opens. */
static bool mark_fits(const struct json_constraint *constraint,
		      const struct place *place, uint32_t text, uint32_t part)
{
	const struct schema_part *const value = &constraint->parts[part];
	switch (text) {
	case MODEL_CALL_TEXTS:
		return false;
	case MODEL_CALL_BEGIN:
		return place->head.has_call == 0 || !constraint->is_single;
	case MODEL_CALLS_END:
		return place->head.has_call != 0;
	case MODEL_PARAMETER_BEGIN:
		return key_fits(constraint, place);
	case MODEL_CALL_END:
		return object_may_end(constraint, place);
	case MODEL_STRING_OPENED:
		return value->takes_text || value->lists_names;
	case MODEL_VALUE_OPENED: /* what is no string alone */
		return value->choice_count != 0 ||
		       (value->has_values ? !value->lists_names :
					    value->types != SCHEMA_STRING);
	default:
		return true;
	}
}

/* The place at the first byte of text, or of other: those of the two that may begin here; false: neither. */
static bool mark_begun(const struct json_constraint *constraint,
		       struct place *place, uint32_t text, uint32_t other,
		       uint32_t part)
{
	const bool fits = mark_fits(constraint, place, text, part),
		   other_fits = mark_fits(constraint, place, other, part);
	place_set(place, PLACE_MARK);
	place->head.part = part;
	place->head.inner = fits ? text : other;
	place->head.other = fits && other_fits ? other : MODEL_CALL_TEXTS;
	return fits || other_fits;
}

/* A key is read as a name of properties as long as one begins so, and as another key as long as it has no escape: at
 * its end the name wins, so a name given twice in two spellings is not let through. */
static bool key_byte_taken(const struct json_constraint *constraint,
			   struct place *place, uint32_t byte)
{
	struct place_head *const head = &place->head;
	struct open_value *const open = &place->open[head->depth - 1u];
	const struct schema_part *const part = &constraint->parts[open->part];
	const bool ends_other_key = head->is_other_key != 0 && byte == '"' &&
				    head->inner == STRING_PLAIN;
	const bool is_name = range_narrowed(constraint, head, byte);
	if (!is_name)
		head->text_count = 0;
	uint32_t value = part->additional;
	if (is_name && byte == '"' && range_has_whole_text(constraint, head)) {
		if (!property_is_free(constraint, place, head->first_text))
			return false;
		const uint32_t index = head->first_text - part->first_property;
		open->used[index / PROPERTY_WORD_BITS] |=
			1ull << index % PROPERTY_WORD_BITS;
		value = constraint->texts[head->first_text].part;
	} else if (!ends_other_key) {
		head->is_other_key = head->is_other_key != 0 && byte != '\\' &&
				     byte != '"' &&
				     plain_byte_taken(head, byte);
		return head->is_other_key != 0 ||
		       has_free_property(constraint, place, head->first_text,
					 head->text_count);
	}
	if (open->is_call)
		return mark_begun(constraint, place, MODEL_STRING_OPENED,
				  MODEL_VALUE_OPENED, value);
	place_set(place, PLACE_COLON);
	head->part = value;
	return true;
}

static bool number_is_whole(const struct place_head *head)
{
	return head->inner == NUMBER_ZERO || head->inner == NUMBER_WHOLE ||
	       head->inner == NUMBER_FRACTION ||
	       head->inner == NUMBER_EXPONENT_DIGITS;
}

/* Whether the byte goes on with the number. */
static bool number_byte_taken(const struct json_constraint *constraint,
			      struct place_head *head, uint32_t byte)
{
	const bool has_fraction =
		(constraint->parts[head->part].types & SCHEMA_NUMBER) != 0;
	const uint32_t state = head->inner;
	if (is_digit(byte)) {
		const bool is_exponent = state >= NUMBER_EXPONENT;
		if (state == NUMBER_ZERO ||
		    head->count ==
			    (is_exponent ?
				     JSON_CONSTRAINT_MOST_EXPONENT_DIGITS :
				     JSON_CONSTRAINT_MOST_DIGITS))
			return false;
		head->count++;
		head->inner =
			is_exponent ? NUMBER_EXPONENT_DIGITS :
			state == NUMBER_POINT || state == NUMBER_FRACTION ?
				      NUMBER_FRACTION :
			byte == '0' && state == NUMBER_SIGN ? NUMBER_ZERO :
							      NUMBER_WHOLE;
		return true;
	}
	if (byte == '.' && has_fraction &&
	    head->count < JSON_CONSTRAINT_MOST_DIGITS &&
	    (state == NUMBER_ZERO || state == NUMBER_WHOLE)) {
		head->inner = NUMBER_POINT;
		return true;
	}
	if ((byte == 'e' || byte == 'E') && has_fraction &&
	    (state == NUMBER_ZERO || state == NUMBER_WHOLE ||
	     state == NUMBER_FRACTION)) {
		head->inner = NUMBER_EXPONENT;
		head->count = 0;
		return true;
	}
	if ((byte == '+' || byte == '-') && state == NUMBER_EXPONENT) {
		head->inner = NUMBER_EXPONENT_SIGN;
		return true;
	}
	return false;
}

static void gap_begun(struct place *place, uint32_t text, uint32_t other)
{
	place_set(place, PLACE_GAP);
	place->head.inner = text;
	place->head.other = other;
}

/* What comes behind a whole text of the markup. */
static bool mark_ended(const struct json_constraint *constraint,
		       struct place *place, uint32_t text)
{
	struct place_head *const head = &place->head;
	const uint32_t part = head->part;
	const struct schema_part *const value = &constraint->parts[part];
	switch (text) {
	case MODEL_CALLS_BEGIN:
		gap_begun(place, MODEL_CALL_BEGIN, MODEL_CALL_TEXTS);
		return true;
	case MODEL_CALL_BEGIN:
		place_set(place, PLACE_NAME);
		head->count = 1u; /* its quote */
		head->first_text = constraint->first_call;
		head->text_count = constraint->call_count;
		return true;
	case MODEL_CALL_OPENED:
		if (!value_opened(constraint, place, part, true))
			return false;
		place->open[head->depth - 1u].is_call = true;
		gap_begun(place, MODEL_PARAMETER_BEGIN, MODEL_CALL_END);
		return true;
	case MODEL_PARAMETER_BEGIN:
		return key_begun(constraint, place);
	case MODEL_STRING_OPENED:
		place_set(place,
			  value->takes_text ? PLACE_PLAIN : PLACE_LISTED);
		if (!value->takes_text) {
			head->count = 1u;
			head->first_text = value->first_value;
			head->text_count = value->value_count;
		}
		return true;
	case MODEL_VALUE_OPENED:
		place_set(place, PLACE_VALUE);
		head->part = part;
		return part_fits(constraint, part, head->depth);
	case MODEL_PARAMETER_END:
		gap_begun(place, MODEL_PARAMETER_BEGIN, MODEL_CALL_END);
		return true;
	case MODEL_CALL_END:
		value_closed(place);
		gap_begun(place, MODEL_CALL_BEGIN, MODEL_CALLS_END);
		head->has_call = 1u;
		return true;
	default:
		place_set(place, PLACE_CALLED);
		return true;
	}
}

static bool mark_byte_taken(const struct json_constraint *constraint,
			    struct place *place, uint32_t byte)
{
	struct place_head *const head = &place->head;
	const char *const *const texts = constraint->markup->texts;
	const bool is_other = head->other != MODEL_CALL_TEXTS &&
			      (unsigned char)texts[head->other][head->count] ==
				      byte;
	if ((unsigned char)texts[head->inner][head->count] != byte) {
		if (!is_other)
			return false;
		head->inner = head->other;
	}
	if (!is_other || head->inner == head->other)
		head->other = MODEL_CALL_TEXTS;
	head->count++;
	return texts[head->inner][head->count] != '\0' ||
	       mark_ended(constraint, place, head->inner);
}

/* How much of text its bytes so far, the first count of it, and one more end with. */
static uint32_t text_matched(const char *text, uint32_t count, uint32_t byte)
{
	uint32_t length = count + 1u;
	while (length != 0 &&
	       ((unsigned char)text[length - 1u] != byte ||
		memcmp(text, text + count + 1u - length, length - 1u) != 0))
		length--;
	return length;
}

/* Whether byte ends a spelling of the markup's marker that the format's reader takes (its marker_read), or the marker
 * as it is; state: what of one was read before. */
static bool marker_taken(const struct model_call_markup *markup,
			 uint32_t *state, uint32_t byte)
{
	const size_t marker_bytes = strlen(markup->marker);
	*state = markup->marker_read != NULL ?
			 markup->marker_read(*state, byte) :
			 text_matched(markup->marker, *state, byte);
	const bool is_whole = markup->marker_read != NULL ?
				      *state == MODEL_MARKER_WHOLE :
				      *state == marker_bytes;
	*state = is_whole ? 0 : *state;
	return is_whole;
}

/* A byte of text as it is, UTF-8: a parameter's string, or outside the calls what comes before them. It ends with the
 * first whole MODEL_PARAMETER_END, or MODEL_CALLS_BEGIN with its line feeds (alone when the calls are read as the
 * reference reads them) or without; no spelling of the marker stands in it. */
static bool text_byte_taken(const struct json_constraint *constraint,
			    struct place *place, uint32_t byte)
{
	struct place_head *const head = &place->head;
	const uint32_t text = head->depth == 0 ? MODEL_CALLS_BEGIN :
						 MODEL_PARAMETER_END;
	const char *const whole = constraint->markup->texts[text],
			  *const end = whole + (constraint->is_reference ?
							0 :
							strspn(whole, "\n")),
			  *const marker = constraint->markup->marker;
	const size_t marked =
		(size_t)(strstr(end, marker) - end) + strlen(marker);
	const uint32_t before = head->count;
	head->count = text_matched(end, before, byte);
	if (marker_taken(constraint->markup, &head->marker, byte) &&
	    head->count != marked)
		return false;
	if (before >= marked && head->count != before + 1u)
		return false;
	if (end[head->count] == '\0')
		return mark_ended(constraint, place, text);
	return (head->inner == STRING_PLAIN && is_space(byte)) ||
	       plain_byte_taken(head, byte);
}

static void place_copy(struct place *to, const struct place *from)
{
	to->head = from->head;
	memcpy(to->open, from->open, from->head.depth * sizeof(from->open[0]));
}

/* A value listed ends at the place: the first byte of the parameter's end. */
static bool listed_ended(const struct json_constraint *constraint,
			 struct place *place, uint32_t byte)
{
	return mark_begun(constraint, place, MODEL_PARAMETER_END,
			  MODEL_CALL_TEXTS, SCHEMA_ANY) &&
	       mark_byte_taken(constraint, place, byte);
}

/* A byte of one of the values listed, or the first behind a whole one, at a place of its own: a value may be another
 * and the end's first byte ("List" and "List<int>"), and the next bytes tell which. A whole value is found among the
 * range's texts, in order, by its closing quote. */
static bool listed_byte_taken(struct json_walk *walk, struct place *place,
			      uint32_t byte)
{
	const struct json_constraint *const constraint = walk->constraint;
	struct place_head *const head = &place->head;
	const uint32_t whole = text_from(constraint, head->first_text,
					 head->text_count, head->count, '"'),
		       end = head->first_text + head->text_count;
	const bool is_whole =
		whole < end &&
		constraint->bytes[constraint->texts[whole].first_byte +
				  head->count] == '"';
	const bool has_room = walk->place_count <= JSON_CONSTRAINT_MOST_PLACES;
	if (is_whole && has_room) {
		struct place *const ended = &walk->places[walk->place_count];
		place_copy(ended, place);
		walk->place_count +=
			listed_ended(constraint, ended, byte) ? 1u : 0u;
	}
	if (byte != '"' && range_narrowed(constraint, head, byte))
		return true;
	return is_whole && !has_room && listed_ended(constraint, place, byte);
}

/* One byte at a place of a block of calls that no JSON value holds. */
static bool call_byte_taken(const struct json_constraint *constraint,
			    struct place *place, uint32_t byte)
{
	struct place_head *const head = &place->head;
	switch (head->state) {
	case PLACE_MARK:
		return mark_byte_taken(constraint, place, byte);
	case PLACE_GAP:
		if (is_space(byte))
			return head->count++ < JSON_CONSTRAINT_MOST_SPACES;
		return mark_begun(constraint, place, head->inner, head->other,
				  SCHEMA_ANY) &&
		       mark_byte_taken(constraint, place, byte);
	case PLACE_NAME:
		return range_narrowed(constraint, head, byte) &&
		       (!range_has_whole_text(constraint, head) ||
			mark_begun(constraint, place, MODEL_CALL_OPENED,
				   MODEL_CALL_TEXTS,
				   constraint->texts[head->first_text].part));
	case PLACE_PLAIN:
		return text_byte_taken(constraint, place, byte);
	default: /* PLACE_LISTED: byte_taken's */
		return false;
	}
}

/* The byte behind a value: white space, or what the array or object around it goes on or ends with. */
static bool byte_behind_taken(const struct json_constraint *constraint,
			      struct place *place, uint32_t byte)
{
	if (place->head.depth == 0)
		return false;
	struct open_value *const open = &place->open[place->head.depth - 1u];
	const struct schema_part *const part = &constraint->parts[open->part];
	if (open->is_call)
		return mark_begun(constraint, place, MODEL_PARAMETER_END,
				  MODEL_CALL_TEXTS, SCHEMA_ANY) &&
		       mark_byte_taken(constraint, place, byte);
	if (byte == (open->is_object ? '}' : ']')) {
		const bool may_end = open->is_object ?
					     object_may_end(constraint, place) :
					     open->count >= part->least_items;
		value_closed(place);
		return may_end;
	}
	if (byte != ',')
		return false;
	if (open->is_object) {
		place_set(place, PLACE_NEXT_KEY);
		return key_fits(constraint, place);
	}
	if (open->count == part->most_items ||
	    !part_fits(constraint, part->items, place->head.depth))
		return false;
	open->count++;
	place_set(place, PLACE_VALUE);
	place->head.part = part->items;
	return true;
}

/* One byte at a place where no value begins. */
static bool place_byte_taken(const struct json_constraint *constraint,
			     struct place *place, uint32_t byte)
{
	struct place_head *const head = &place->head;
	uint32_t part = 0;
	if (head->state == PLACE_NUMBER) {
		if (number_byte_taken(constraint, head, byte))
			return true;
		if (!number_is_whole(head))
			return false;
		place_set(place, PLACE_BEHIND);
	} else if (head->state == PLACE_TEXT) {
		if (range_narrowed(constraint, head, byte))
			return true;
		if (!range_has_whole_text(constraint, head))
			return false;
		place_set(place, PLACE_BEHIND);
	}
	if (head->state >= PLACE_MARK)
		return call_byte_taken(constraint, place, byte);
	/* in a call no spelling of the marker stands in a JSON string or a key either: a reader ends the parameter
	 * there */
	if ((head->state == PLACE_STRING || head->state == PLACE_KEY) &&
	    constraint->markup != NULL &&
	    marker_taken(constraint->markup, &head->marker, byte))
		return false;
	if (head->state == PLACE_STRING)
		return string_byte_taken(place, byte);
	if (head->state == PLACE_KEY)
		return key_byte_taken(constraint, place, byte);
	if (is_space(byte))
		return head->count++ < JSON_CONSTRAINT_MOST_SPACES;
	switch (head->state) {
	case PLACE_FIRST_ITEM:
		value_closed(place);
		return byte == ']';
	case PLACE_FIRST_KEY:
		if (byte == '}') {
			const bool may_end = object_may_end(constraint, place);
			value_closed(place);
			return may_end;
		}
		return byte == '"' && key_begun(constraint, place);
	case PLACE_NEXT_KEY:
		return byte == '"' && key_begun(constraint, place);
	case PLACE_COLON:
		part = head->part;
		place_set(place, PLACE_VALUE);
		head->part = part;
		return byte == ':';
	default:
		return byte_behind_taken(constraint, place, byte);
	}
}

/* Alternatives differ in the innermost values first. */
static bool places_are_equal(const struct place *first,
			     const struct place *second, uint64_t *work)
{
	*work += 1u;
	if (memcmp(&first->head, &second->head, sizeof(first->head)) != 0)
		return false;
	for (uint32_t depth = first->head.depth; depth-- > 0;) {
		const struct open_value *const one = &first->open[depth],
					       *const other =
						       &second->open[depth];
		*work += 1u;
		if (one->part != other->part || one->count != other->count ||
		    one->is_object != other->is_object ||
		    memcmp(one->used, other->used, sizeof(one->used)) != 0)
			return false;
	}
	return true;
}

/* The first byte of a value at a place: one place more for each alternative that begins so, behind the walk's places.
 * An alternative may have alternatives of its own: levels is the way down to the one at hand. */
static void alternatives_begun(struct json_walk *walk, const struct place *from,
			       uint32_t part, uint32_t byte)
{
	const struct json_constraint *const constraint = walk->constraint;
	struct {
		uint32_t part, next;
	} levels[JSON_CONSTRAINT_MOST_CHOICE_DEPTH + 1u] = { { part, 0 } };
	uint32_t count = 1u;
	while (count != 0 && walk->place_count <= JSON_CONSTRAINT_MOST_PLACES) {
		walk->work++;
		const struct schema_part *const schema =
			&constraint->parts[levels[count - 1u].part];
		const uint32_t next = levels[count - 1u].next++;
		if (next < schema->choice_count) {
			levels[count].part =
				constraint->choices[schema->first_choice + next];
			levels[count++].next = 0;
			continue;
		}
		count--;
		if (schema->choice_count != 0)
			continue;
		struct place *const added = &walk->places[walk->place_count];
		walk->work += from->head.depth + halvings(schema->value_count);
		place_copy(added, from);
		walk->place_count += value_begun(constraint, added,
						 levels[count].part, byte) ?
					     1u :
					     0u;
	}
}

/* What a byte costs at a place, the value that may begin there aside: a range of texts is halved, an object's names
 * are looked at one by one where a key begins or goes on. */
static uint32_t byte_work(const struct json_constraint *constraint,
			  const struct place *place, uint32_t byte)
{
	const struct place_head *const head = &place->head;
	const uint32_t names =
		head->state == PLACE_KEY ?
			head->text_count :
		head->depth != 0 && (byte == ',' || byte == '"') ?
			constraint->parts[place->open[head->depth - 1u].part]
				.property_count :
			0;
	return 1u + halvings(head->text_count) + names / NAMES_A_STEP;
}

/* One byte at a place, in place; false: the place ends, its alternatives' places, if any, behind the others. */
static bool byte_taken(struct json_walk *walk, struct place *place,
		       uint32_t byte)
{
	const struct json_constraint *const constraint = walk->constraint;
	const uint32_t state = place->head.state;
	uint32_t part = place->head.part;
	walk->work += byte_work(constraint, place, byte);
	if (state == PLACE_FIRST_ITEM && byte != ']' && !is_space(byte)) {
		struct open_value *const open =
			&place->open[place->head.depth - 1u];
		part = constraint->parts[open->part].items;
		if (constraint->parts[open->part].most_items == 0)
			return false;
		open->count = 1u;
	} else if (state == PLACE_LISTED) {
		return listed_byte_taken(walk, place, byte);
	} else if (state != PLACE_VALUE || is_space(byte)) {
		if (state == PLACE_FIRST_ITEM && byte == ']' &&
		    constraint->parts[place->open[place->head.depth - 1u].part]
				    .least_items != 0)
			return false;
		return place_byte_taken(constraint, place, byte);
	}
	walk->work += halvings(constraint->parts[part].value_count);
	if (constraint->parts[part].choice_count == 0)
		return value_begun(constraint, place, part, byte);
	alternatives_begun(walk, place, part, byte);
	return false;
}

bool json_walk_bytes(struct json_walk *walk, const void *bytes, size_t count)
{
	const unsigned char *const taken = bytes;
	for (size_t at = 0; at < count && walk->place_count != 0; at++) {
		bool is_kept[JSON_CONSTRAINT_MOST_PLACES + 1u];
		const uint32_t before = walk->place_count;
		/* two places come to the same point only where one changes its state or depth, or is new */
		bool may_meet = false;
		for (uint32_t index = 0; index < before; index++) {
			const struct place_head *const head =
				&walk->places[index].head;
			const uint32_t state = head->state, depth = head->depth;
			is_kept[index] = byte_taken(walk, &walk->places[index],
						    taken[at]);
			may_meet = may_meet || head->state != state ||
				   head->depth != depth;
		}
		uint32_t kept = 0;
		const uint32_t found = walk->place_count;
		may_meet = may_meet || found != before;
		for (uint32_t index = 0; index < found; index++) {
			bool is_new = index >= before || is_kept[index];
			for (uint32_t other = 0;
			     may_meet && is_new && other < kept; other++)
				is_new = !places_are_equal(&walk->places[other],
							   &walk->places[index],
							   &walk->work);
			if (is_new && kept != index)
				place_copy(&walk->places[kept],
					   &walk->places[index]);
			kept += is_new ? 1u : 0u;
		}
		walk->place_count = kept;
	}
	return walk->place_count != 0;
}

bool json_walk_is_complete(const struct json_walk *walk)
{
	for (uint32_t index = 0; index < walk->place_count; index++) {
		const struct place_head *const head = &walk->places[index].head;
		if (head->depth == 0 &&
		    (head->state == PLACE_BEHIND ||
		     head->state == PLACE_CALLED ||
		     (head->state == PLACE_PLAIN &&
		      head->inner == STRING_PLAIN) ||
		     (head->state == PLACE_NUMBER && number_is_whole(head)) ||
		     (head->state == PLACE_TEXT &&
		      range_has_whole_text(walk->constraint, head))))
			return true;
	}
	return false;
}

void json_walk_restart(struct json_walk *walk)
{
	walk->place_count = 1u;
	walk->places[0].head =
		(struct place_head){ .state = PLACE_VALUE,
				     .part = walk->constraint->root };
	if (walk->constraint->markup != NULL)
		walk->places[0].head = (struct place_head){
			.state = walk->constraint->is_optional ? PLACE_PLAIN :
								 PLACE_MARK,
			.inner = walk->constraint->is_optional ?
					 STRING_PLAIN :
					 MODEL_CALLS_BEGIN,
			.other = MODEL_CALL_TEXTS
		};
}

struct json_walk *json_walk_create(const struct json_constraint *constraint)
{
	struct json_walk *const walk =
		FAULT_POINT(json_walk_memory) ? NULL : malloc(sizeof(*walk));
	if (walk != NULL) {
		walk->constraint = constraint;
		walk->work = 0;
		json_walk_restart(walk);
	}
	return walk;
}

void json_walk_destroy(struct json_walk *walk)
{
	free(walk);
}

void json_walk_copy(struct json_walk *to, const struct json_walk *from)
{
	to->place_count = from->place_count;
	for (uint32_t index = 0; index < from->place_count; index++) {
		to->work += 1u + from->places[index].head.depth;
		place_copy(&to->places[index], &from->places[index]);
	}
}

uint64_t json_walk_work(const struct json_walk *walk)
{
	return walk->work;
}
