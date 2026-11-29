/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* utf8.c: the bytes of a UTF-8 sequence, and whether it is one. Contract: utf8.h. */
#include "utf8.h"

uint32_t tokenizer_utf8_sequence_bytes(const char *text, size_t position,
				       size_t end, bool *is_valid_out)
{
	bool is_valid = false;
	const size_t length =
		text == NULL || position >= end ?
			0 :
			tokenizer_sequence_length((const unsigned char *)text,
						  position, end, &is_valid);
	if (is_valid_out != NULL) {
		*is_valid_out = is_valid;
	}
	return is_valid_out != NULL ? (uint32_t)length : 0;
}
