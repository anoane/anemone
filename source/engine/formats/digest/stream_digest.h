/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * stream_digest.h: the digest of bytes that arrive in pieces, in any order: pack_digest.h's sum, a word's index
 * counted from the stream's start. A piece starts at a whole word of the stream; last bytes that fill no word count as
 * one whose high bytes are 0, so only the stream's last piece may have such. Against damage, not against an attacker
 * (pack_digest.h). First users: a session snapshot's payload (scheduler_sessions.c) and its head (server_sessions.c).
 */
#ifndef STREAM_DIGEST_H
#define STREAM_DIGEST_H

#include <string.h>

#include "pack_digest.h"

/* What the byte_count bytes from byte_offset of the stream on add to its digest. */
static inline uint64_t stream_digest_of_piece(const void *bytes,
					      uint64_t byte_count,
					      uint64_t byte_offset)
{
	const uint64_t first_word = byte_offset / PACK_DIGEST_WORD_BYTES,
		       words = byte_count / PACK_DIGEST_WORD_BYTES,
		       rest = byte_count % PACK_DIGEST_WORD_BYTES;
	uint64_t word = 0;
	if (rest != 0)
		memcpy(&word,
		       (const unsigned char *)bytes +
			       words * PACK_DIGEST_WORD_BYTES,
		       (size_t)rest);
	return pack_digest_of_piece(bytes, byte_count, first_word) +
	       (rest != 0 ? pack_digest_term(word, first_word + words) : 0);
}

#endif
