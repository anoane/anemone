/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* utf8.h: UTF-8 sequences as Unicode's table 3-7 has them, for the tokenizer, JSON and every reader of request text
 * (common/ holds UTF-8, which the engine and every model read). */
#ifndef UTF8_H
#define UTF8_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* UTF-8 as Unicode's table 3-7 has it: after E0 the second byte is from A0, after F0 from 90 (no longer form of a
 * shorter sequence), after ED up to 9F (no surrogate), after F4 up to 8F (nothing above U+10FFFF). */
enum tokenizer_utf8_byte {
	TOKENIZER_ASCII_END = 0x80,
	TOKENIZER_CONTINUATION_FIRST = 0x80,
	TOKENIZER_CONTINUATION_LAST = 0xBF,
	TOKENIZER_CONTINUATION_PAYLOAD = 0x3F,
	TOKENIZER_CONTINUATION_PAYLOAD_BITS = 6,
	TOKENIZER_TWO_BYTE_LEAD_FIRST = 0xC2,
	TOKENIZER_THREE_BYTE_LEAD_FIRST = 0xE0,
	TOKENIZER_THREE_BYTE_SECOND_FIRST = 0xA0,
	TOKENIZER_SURROGATE_LEAD = 0xED,
	TOKENIZER_SURROGATE_LEAD_SECOND_LAST = 0x9F,
	TOKENIZER_FOUR_BYTE_LEAD_FIRST = 0xF0,
	TOKENIZER_FOUR_BYTE_SECOND_FIRST = 0x90,
	TOKENIZER_LAST_LEAD = 0xF4,
	TOKENIZER_LAST_LEAD_SECOND_LAST = 0x8F,
	TOKENIZER_LEAD_END = 0xF5
};
enum tokenizer_sequence_bytes {
	TOKENIZER_TWO_BYTES = 2,
	TOKENIZER_THREE_BYTES,
	TOKENIZER_FOUR_BYTES
};

/* The bytes of the UTF-8 sequence at position, and whether it is one; an ill-formed one is its maximal subpart. */
static inline size_t tokenizer_sequence_length(const unsigned char *text,
					       size_t position, size_t end,
					       bool *is_valid_out)
{
	const unsigned lead = text[position];
	const size_t length =
		lead < TOKENIZER_TWO_BYTE_LEAD_FIRST ||
				lead >= TOKENIZER_LEAD_END ?
			1 :
		lead < TOKENIZER_THREE_BYTE_LEAD_FIRST ? TOKENIZER_TWO_BYTES :
		lead < TOKENIZER_FOUR_BYTE_LEAD_FIRST  ? TOKENIZER_THREE_BYTES :
							 TOKENIZER_FOUR_BYTES;
	unsigned low = lead == TOKENIZER_THREE_BYTE_LEAD_FIRST ?
			       TOKENIZER_THREE_BYTE_SECOND_FIRST :
		       lead == TOKENIZER_FOUR_BYTE_LEAD_FIRST ?
			       TOKENIZER_FOUR_BYTE_SECOND_FIRST :
			       TOKENIZER_CONTINUATION_FIRST;
	unsigned high = lead == TOKENIZER_SURROGATE_LEAD ?
				TOKENIZER_SURROGATE_LEAD_SECOND_LAST :
			lead == TOKENIZER_LAST_LEAD ?
				TOKENIZER_LAST_LEAD_SECOND_LAST :
				TOKENIZER_CONTINUATION_LAST;
	*is_valid_out = lead < TOKENIZER_ASCII_END || length > 1;
	for (size_t index = 1; index < length; index++) {
		if (position + index >= end || text[position + index] < low ||
		    text[position + index] > high) {
			*is_valid_out = false;
			return index;
		}
		low = TOKENIZER_CONTINUATION_FIRST;
		high = TOKENIZER_CONTINUATION_LAST;
	}
	return length;
}

/* The bytes of the UTF-8 sequence at text[position], and whether it is one; when it is not, the bytes of its maximal
 * subpart, which one U+FFFD stands for. 0, not one, for a position at or past end or a NULL argument. First users:
 * encode, and the chat template's check of the strings of its JSON. */
uint32_t tokenizer_utf8_sequence_bytes(const char *text, size_t position,
				       size_t end, bool *is_valid_out);

#endif
