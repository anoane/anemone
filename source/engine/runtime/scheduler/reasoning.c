/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* A hard reasoning cap closes on a complete character. A joined token may finish the current character only. Bytes
 * that are no UTF-8, and an end inside a character, are the model's own: they fail nothing, as in an answer without a
 * cap. */
#include "reasoning.h"
#include "engine/input/tokenizer/tokenizer.h"
#include <string.h>
#define UTF8_ASCII_END 0x80u
#define UTF8_CONTINUATION_LAST 0xBFu
#define UTF8_TWO_FIRST 0xC2u
#define UTF8_THREE_FIRST 0xE0u
#define UTF8_FOUR_FIRST 0xF0u
#define UTF8_FOUR_LAST 0xF4u
#define UTF8_THREE_REMAINING 2u
#define UTF8_SURROGATE_FIRST 0xEDu
#define UTF8_THREE_MINIMUM 0xA0u
#define UTF8_SURROGATE_MAXIMUM 0x9Fu
#define UTF8_FOUR_MINIMUM 0x90u
#define UTF8_FOUR_MAXIMUM 0x8Fu

static bool byte_continues(const struct reasoning_state *state, uint8_t byte)
{
	return state->remaining != 0 && byte >= state->minimum &&
	       byte <= state->maximum;
}

/* The state behind byte. One that does not continue the open character begins anew, as the answer's writer reads it:
 * the character left open and a byte that begins none are U+FFFD there. */
static void byte_taken(struct reasoning_state *state, uint8_t byte)
{
	if (byte_continues(state, byte)) {
		state->remaining--;
		state->minimum = UTF8_ASCII_END;
		state->maximum = UTF8_CONTINUATION_LAST;
		return;
	}
	state->remaining =
		byte < UTF8_TWO_FIRST || byte > UTF8_FOUR_LAST ? 0u :
		byte < UTF8_THREE_FIRST			       ? 1u :
		byte < UTF8_FOUR_FIRST ? UTF8_THREE_REMAINING :
					 REASONING_CONTINUATION_BYTES;
	state->minimum = byte == UTF8_THREE_FIRST ? UTF8_THREE_MINIMUM :
			 byte == UTF8_FOUR_FIRST  ? UTF8_FOUR_MINIMUM :
						    UTF8_ASCII_END;
	state->maximum = byte == UTF8_SURROGATE_FIRST ? UTF8_SURROGATE_MAXIMUM :
			 byte == UTF8_FOUR_LAST	      ? UTF8_FOUR_MAXIMUM :
							UTF8_CONTINUATION_LAST;
}

/* Whether the first of count bytes finish the open character within so many tokens of one byte. */
static bool finishes_open(const struct reasoning_state *state,
			  const char *bytes, uint32_t count, uint32_t tokens)
{
	struct reasoning_state after = *state;
	bool fits = state->remaining != 0 && state->remaining <= count &&
		    state->remaining <= tokens;
	for (uint32_t index = 0; fits && index < state->remaining; index++) {
		fits = byte_continues(&after, (uint8_t)bytes[index]);
		byte_taken(&after, (uint8_t)bytes[index]);
	}
	return fits;
}

MUST_CHECK static result_status
queued_taken(const struct generation_command_record *command,
	     struct reasoning_state *state, uint32_t *token_out)
{
	const uint8_t byte = state->queued[state->queued_at];
	state->queued_at++;
	byte_taken(state, byte);
	return tokenizer_byte_token(command->reasoning_tokenizer, byte,
				    token_out);
}

result_status reasoning_token(const struct generation_command_record *command,
			      uint32_t end_token, uint32_t drawn,
			      struct reasoning_state *state,
			      uint32_t *token_out)
{
	*token_out = drawn;
	if (command->reasoning_budget == 0 || state->closed)
		return STATUS_OK;
	const uint32_t next = state->generated + 1u;
	bool closes = false;
	if (state->queued_at < state->queued_count) {
		const result_status status =
			queued_taken(command, state, token_out);
		if (status != STATUS_OK)
			return status;
	} else if (state->close_next || next >= command->reasoning_budget ||
		   drawn == end_token ||
		   drawn == command->reasoning_end_token) {
		closes = true;
	} else {
		const char *bytes = NULL;
		uint32_t count = 0;
		if (tokenizer_token_bytes(command->reasoning_tokenizer, drawn,
					  &bytes, &count) != STATUS_OK)
			return STATUS_UNSUPPORTED;
		const uint32_t left = command->reasoning_budget - next;
		struct reasoning_state after = *state;
		for (uint32_t index = 0; index < count; index++)
			byte_taken(&after, (uint8_t)bytes[index]);
		if (after.remaining == 0 || left > after.remaining) {
			*state = after;
		} else if (finishes_open(state, bytes, count, left)) {
			/* The tokens before reserved one of a byte for each continuation and the closing one. */
			state->queued_count = state->remaining;
			state->queued_at = 0;
			memcpy(state->queued, bytes, state->queued_count);
			state->close_next = true;
			const result_status status =
				queued_taken(command, state, token_out);
			if (status != STATUS_OK)
				return status;
		} else {
			closes = true;
		}
	}
	if (closes) {
		*token_out = command->reasoning_end_token;
		state->closed = true;
	}
	state->generated = next;
	return STATUS_OK;
}
