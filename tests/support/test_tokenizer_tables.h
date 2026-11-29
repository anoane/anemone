/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * test_tokenizer_tables.h: tokenizer tables a test builds itself, laid out as tokenizer.h reads them: the 256 byte
 * tokens (the token of byte b is b), the tokens of a recipe's hand merges by rank, then those of merges drawn at
 * random over its letters, its added tokens, and the classes of its code point ranges (any other code point has none).
 * Test support: no part of the engine.
 */
#ifndef TEST_TOKENIZER_TABLES_H
#define TEST_TOKENIZER_TABLES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "engine/input/tokenizer/tokenizer.h"

#define TEST_TOKENIZER_MOST_TOKENS 1024
#define TEST_TOKENIZER_MOST_TOKEN_BYTES 16
#define TEST_TOKENIZER_MOST_MERGES 512
#define TEST_TOKENIZER_MOST_ADDED 8
#define TEST_TOKENIZER_MERGED_MOST_BYTES \
	8 /* a merge whose token would hold more is not made */
#define TEST_TOKENIZER_NO_TOKEN UINT32_MAX
#define TEST_TOKENIZER_PAIR 2 /* the two tokens a merge joins */

struct test_tokenizer_class_range {
	uint32_t first;
	uint32_t last;
	uint8_t classes;
};

struct test_tokenizer_recipe {
	uint32_t pretokenizer_kind; /* the tables' */
	const struct test_tokenizer_class_range *class_ranges;
	size_t class_range_count;
	const char *const (*hand_merges)[TEST_TOKENIZER_PAIR]; /* by rank */
	size_t hand_merge_count;
	const char *drawn_letters; /* "" for no drawn merge */
	uint32_t drawn_merge_attempts; /* two different pairs may make one token */
	uint64_t (*next_random)(void); /* what draws them */
	const char *const *added_texts;
	size_t added_text_count;
};

struct test_tokenizer_vocabulary {
	char tokens[TEST_TOKENIZER_MOST_TOKENS][TEST_TOKENIZER_MOST_TOKEN_BYTES];
	uint32_t lengths[TEST_TOKENIZER_MOST_TOKENS];
	uint32_t count;
	uint32_t merges[TEST_TOKENIZER_MOST_MERGES][TOKENIZER_MERGE_WORDS];
	uint32_t merge_count;
	uint32_t added[TEST_TOKENIZER_MOST_ADDED];
	uint32_t added_count;
};

struct test_tokenizer_tables {
	void *bytes; /* aligned to TOKENIZER_TABLES_ALIGNMENT, for free */
	size_t byte_count;
};

/* The token of these bytes, or TEST_TOKENIZER_NO_TOKEN. */
uint32_t
test_tokenizer_token_of(const struct test_tokenizer_vocabulary *vocabulary,
			const char *bytes, size_t length);
/* The recipe's vocabulary; false when a hand merge repeats a pair or the vocabulary has no room for a token. */
MUST_CHECK bool
test_tokenizer_vocabulary_make(struct test_tokenizer_vocabulary *vocabulary,
			       const struct test_tokenizer_recipe *recipe);
/* The tables of a vocabulary and the recipe's kind and classes; bytes NULL when memory lacks. */
struct test_tokenizer_tables
test_tokenizer_tables_build(const struct test_tokenizer_vocabulary *vocabulary,
			    const struct test_tokenizer_recipe *recipe);

#endif
