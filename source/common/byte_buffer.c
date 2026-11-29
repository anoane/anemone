/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * byte_buffer.c: a bounded buffer of bytes that grows as it is written, contract in byte_buffer.h.
 *
 * A buffer that needs room doubles from BUFFER_FIRST_BYTES until the bytes fit, up to BYTE_BUFFER_MOST_BYTES; a
 * JSON string takes room for its longest escaped form first, then counts what json_write_string wrote.
 */
#include "byte_buffer.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hooks.h"
#include "json.h"

#define BUFFER_FIRST_BYTES 4096u
#define GROWTH 2u /* a buffer that grows doubles */
#define NUMBER_TEXT_CAPACITY \
	32u /* the longest number a member of ours can be */
#define ESCAPED_BYTES_PER_BYTE 6u /* \u00XX */
#define QUOTE_BYTES 2u

char *byte_buffer_room(struct byte_buffer *buffer, size_t more)
{
	if (!buffer->is_short && more > buffer->capacity - buffer->count) {
		const bool fits = more <=
				  BYTE_BUFFER_MOST_BYTES - buffer->count;
		size_t capacity = buffer->capacity < BUFFER_FIRST_BYTES ?
					  BUFFER_FIRST_BYTES :
					  buffer->capacity;
		while (fits && capacity < buffer->count + more) {
			capacity = capacity < BYTE_BUFFER_MOST_BYTES / GROWTH ?
					   capacity * GROWTH :
					   BYTE_BUFFER_MOST_BYTES;
		}
		char *const bytes = !fits || FAULT_POINT(chat_memory) ?
					    NULL :
					    realloc(buffer->bytes, capacity);
		buffer->is_short = bytes == NULL;
		buffer->bytes = bytes != NULL ? bytes : buffer->bytes;
		buffer->capacity = bytes != NULL ? capacity : buffer->capacity;
	}
	return buffer->is_short || buffer->bytes == NULL ?
		       NULL :
		       buffer->bytes + buffer->count;
}

void byte_buffer_write(struct byte_buffer *buffer, const void *bytes,
		       size_t count)
{
	char *const room = byte_buffer_room(buffer, count);
	if (room != NULL && count != 0) {
		memcpy(room, bytes, count);
		buffer->count += count;
	}
}

void byte_buffer_text(struct byte_buffer *buffer, const char *text)
{
	byte_buffer_write(buffer, text, strlen(text));
}

/* The bytes as a JSON string. */
void byte_buffer_string(struct byte_buffer *buffer, const char *bytes,
			size_t count)
{
	if (count >= BYTE_BUFFER_MOST_BYTES) {
		buffer->is_short = true;
		return;
	}
	/* The named output cap proves this product and sum fit size_t. */
	const size_t most = count * ESCAPED_BYTES_PER_BYTE + QUOTE_BYTES;
	char *const room = byte_buffer_room(buffer, most);
	buffer->is_short = buffer->is_short || room == NULL;
	if (room != NULL) {
		struct json_writer writer = { room, most, 0 };
		json_write_string(&writer, (struct json_bytes){ bytes, count });
		buffer->count += writer.length;
	}
}

void byte_buffer_number(struct byte_buffer *buffer, uint64_t number)
{
	char digits[NUMBER_TEXT_CAPACITY] = { 0 };
	const int length = snprintf(digits, sizeof(digits), "%" PRIu64, number);
	byte_buffer_write(buffer, digits, length > 0 ? (size_t)length : 0);
}

void byte_buffer_free(struct byte_buffer *buffer)
{
	free(buffer->bytes);
	*buffer = (struct byte_buffer){ 0 };
}
