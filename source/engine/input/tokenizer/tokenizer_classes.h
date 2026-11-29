/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * tokenizer_classes.h: the per-character helpers over the tables' class view (tokenizer.h's struct
 * tokenizer_class_view), inline so that they compile into each pre-tokenizer's unit as the code they are in
 * tokenizer.c: a character with its classes (its UTF-8 sequence's bytes: common/utf8.h), and where a run of classes
 * ends. First users: tokenizer.c and the models' pre-tokenizers.
 */
#ifndef TOKENIZER_CLASSES_H
#define TOKENIZER_CLASSES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "common/utf8.h"
#include "tokenizer.h"

#define TOKENIZER_CODE_POINT_BLOCK_SHIFT 8
#define TOKENIZER_CODE_POINT_IN_BLOCK_MASK 0xFFu

static const unsigned char tokenizer_lead_payload_mask[] = {
	0, 0x7F, 0x1F, 0x0F, 0x07
}; /* by the bytes of a sequence */

struct tokenizer_character {
	uint32_t byte_count; /* 0 at the end of a piece */
	uint32_t classes;
};

/* The character at position of text that is UTF-8, with its classes; nothing at the end. */
static inline struct tokenizer_character
tokenizer_character_at(const struct tokenizer_class_view *classes,
		       const unsigned char *text, size_t position, size_t end)
{
	bool is_valid = false;
	if (position >= end) {
		return (struct tokenizer_character){ 0, 0 };
	}
	if (text[position] < TOKENIZER_ASCII_END) { /* the most of most text */
		return (struct tokenizer_character){
			1, classes->ascii_classes[text[position]]
		};
	}
	const size_t length =
		tokenizer_sequence_length(text, position, end, &is_valid);
	uint32_t code_point = text[position] &
			      tokenizer_lead_payload_mask[length];
	for (size_t index = 1; index < length; index++) {
		code_point = code_point << TOKENIZER_CONTINUATION_PAYLOAD_BITS |
			     (text[position + index] &
			      TOKENIZER_CONTINUATION_PAYLOAD);
	}
	const size_t block =
		classes->class_block_of[code_point >>
					TOKENIZER_CODE_POINT_BLOCK_SHIFT];
	const size_t place = block * TOKENIZER_CLASS_BLOCK_CODE_POINTS +
			     (code_point & TOKENIZER_CODE_POINT_IN_BLOCK_MASK);
	return (struct tokenizer_character){ (uint32_t)length,
					     classes->class_blocks[place] };
}

/* Where the run of characters with any of the classes ends, ASCII ones only if asked. */
static inline size_t tokenizer_run_end(const struct tokenizer_class_view *view,
				       const unsigned char *text,
				       size_t position, size_t end,
				       uint32_t classes, bool is_ascii_only)
{
	for (struct tokenizer_character character =
		     tokenizer_character_at(view, text, position, end);
	     (character.classes & classes) != 0 &&
	     (!is_ascii_only || text[position] < TOKENIZER_ASCII_END);
	     character = tokenizer_character_at(view, text, position, end)) {
		position += character.byte_count;
	}
	return position;
}

#endif
