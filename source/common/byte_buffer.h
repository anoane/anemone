/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * byte_buffer.h: a bounded buffer of bytes that grows as it is written: the server's requests and responses, and the
 * calls a model's tool-call reader writes into the server's buffers as it reads them (models/model_prompt.h).
 *
 * Contract:
 *   - A zeroed buffer is empty. A buffer grows to at most BYTE_BUFFER_MOST_BYTES; a write beyond, or memory refused
 *     (fault point chat_memory), sets is_short, and what it holds must not be sent.
 *   - Its owner gives its memory back with byte_buffer_free, which leaves it empty.
 */
#ifndef BYTE_BUFFER_H
#define BYTE_BUFFER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define BYTE_BUFFER_MOST_BYTES 67108864u /* 64 MiB of one response or request */

/* Bytes of one request or response: the response is sent from sent to count. */
struct byte_buffer {
	char *bytes;
	size_t count, sent, capacity;
	bool is_short;
};

/* Room for more bytes behind count (NULL and is_short when there is none), a write, and the memory given back. */
char *byte_buffer_room(struct byte_buffer *buffer, size_t more);
void byte_buffer_write(struct byte_buffer *buffer, const void *bytes,
		       size_t count);
/* A text up to its terminating zero; the bytes as a JSON string (json.h's json_write_string); a number in decimal. */
void byte_buffer_text(struct byte_buffer *buffer, const char *text);
void byte_buffer_string(struct byte_buffer *buffer, const char *bytes,
			size_t count);
void byte_buffer_number(struct byte_buffer *buffer, uint64_t number);
void byte_buffer_free(struct byte_buffer *buffer);

#endif
