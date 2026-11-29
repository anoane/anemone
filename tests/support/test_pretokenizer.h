/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * test_pretokenizer.h: the tests' pre-tokenizer (engine/input/tokenizer/tokenizer.h's struct pretokenizer), of the
 * tables kind TEST_PRETOKENIZER_TABLES_KIND, which no model's tables carry. Test support: no part of the engine.
 *
 * Contract:
 *   - A segment's pieces are its runs that a space begins: the bytes before its first space, then each space with
 *     the bytes up to the next space, each through tokenizer_piece_encode in order; an empty segment has none.
 *   - It defines no class bit of its own, and its tables check passes every table.
 */
#ifndef TEST_PRETOKENIZER_H
#define TEST_PRETOKENIZER_H

#include "engine/input/tokenizer/tokenizer.h"

#define TEST_PRETOKENIZER_TABLES_KIND 0x7E57u /* "TEST": no model's kind */

extern const struct pretokenizer test_pretokenizer;

/* Tables of its kind opened as tokenizer_open opens the build's (tokenizer_open_pretokenizers, with it the one kind
 * read): the serving fixture's tables are of its kind in every build, so a generic test reads no model's kind */
MUST_CHECK result_status
test_tokenizer_open(const void *tables, uint64_t table_byte_count,
		    struct text_tokenizer **tokenizer_out);

#endif
