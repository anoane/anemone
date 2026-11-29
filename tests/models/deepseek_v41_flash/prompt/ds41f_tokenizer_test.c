/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_tokenizer_test: DeepSeek-V4.1-Flash's pre-tokenizer (ds41f_pretokenizer.c, the tables' kind 0) through
 * tokenizer.c, on tables the test builds itself (test_tokenizer_tables.h): the 256 byte tokens, the tokens of
 * hand_merges, and classes for some blocks of code points (ASCII and Latin-1 about as Unicode has them, the combining
 * marks, a range of the second split). Each alternative of the splits is shown by a merge that would join across the
 * boundary if it were not there, and the tables check refuses a number of the second split's range. The engine's own
 * cases are tokenizer_test's, on the tests' pre-tokenizer.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/status.h"
#include "engine/input/tokenizer/tokenizer.h"
#include "support/test_tokenizer_tables.h"

#define TABLES_KIND 0u /* the model's tables (ds41f_pretokenizer_kind_0) */
#define MOST_CASE_TOKENS 8
#define MOST_TOKEN_BYTES TEST_TOKENIZER_MOST_TOKEN_BYTES
#define WHAT_BYTES 1024
#define PAIR TEST_TOKENIZER_PAIR
#define LETTER TOKENIZER_CLASS_LETTER
#define MARK TOKENIZER_CLASS_MARK
#define NUMBER TOKENIZER_CLASS_NUMBER
#define SYMBOL TOKENIZER_CLASS_PUNCTUATION_OR_SYMBOL
#define SPACE TOKENIZER_CLASS_WHITESPACE
#define SECOND \
	TOKENIZER_CLASS_KIND_FIRST /* kind 0's first bit: the second split's (DS41F_CLASS_SECOND_SPLIT) */

struct encoding_case {
	const char *what;
	const char *text;
	const char *tokens[MOST_CASE_TOKENS]; /* NULL after the last */
};

/* About Unicode's classes, enough for the cases below; any code point outside is of no class. */
static const struct test_tokenizer_class_range class_ranges[] = {
	{ 0x09, 0x0D, SPACE },
	{ 0x20, 0x20, SPACE },
	{ 0x21, 0x2F, SYMBOL },
	{ 0x30, 0x39, NUMBER },
	{ 0x3A, 0x40, SYMBOL },
	{ 0x41, 0x5A, LETTER },
	{ 0x5B, 0x60, SYMBOL },
	{ 0x61, 0x7A, LETTER },
	{ 0x7B, 0x7E, SYMBOL },
	{ 0x85, 0x85, SPACE },
	{ 0xA0, 0xA0, SPACE },
	{ 0xA1, 0xB1, SYMBOL },
	{ 0xB2, 0xB3, NUMBER },
	{ 0xB4, 0xBF, SYMBOL },
	{ 0xC0, 0xD6, LETTER },
	{ 0xD7, 0xD7, SYMBOL },
	{ 0xD8, 0xF6, LETTER },
	{ 0xF7, 0xF7, SYMBOL },
	{ 0xF8, 0xFF, LETTER },
	{ 0x300, 0x36F, MARK },
	{ 0x370, 0x3FF, LETTER },
	{ 0x3000, 0x3000, SPACE },
	{ 0x3041, 0x30FA, LETTER | SECOND },
	{ 0x30FB, 0x30FB, SYMBOL | SECOND },
	{ 0x30FC, 0x30FF, LETTER | SECOND },
	{ 0x4E00, 0x9FA5, LETTER | SECOND },
	{ 0x1F600, 0x1F64F, SYMBOL }
};

/* The hand merges, by rank. Some join what must never stand in one piece: "a " and "s " (a word and a space),
 * "3" "4" (two groups of digits), "\xAC" "a" (the end of a character of the second split and a letter). */
static const char *const hand_merges[][PAIR] = {
	{ "!", "a" },	 { "b", "c" },	     { "a", "b" },
	{ "a", "a" },	 { "aa", "aa" },     { "1", "2" },
	{ "3", "4" },	 { "12", "3" },	     { "4", "5" },
	{ " ", " " },	 { " ", "b" },	     { "a", " " },
	{ "'", "s" },	 { "s", " " },	     { "\n", "\n" },
	{ " ", "\n" },	 { "\xEF", "\xBF" }, { "\xEF\xBF", "\xBD" },
	{ "e", "\xCC" }, { "\xAC", "a" },    { "\x01", "\x02" },
	{ "\xA0", "x" }, { "!", "\r" },	     { "x", "y" }
};
static const struct encoding_case encoding_cases[] = {
	{ "numbers go in groups of up to three",
	  "12345",
	  { "123", "45", NULL } },
	{ "punctuation before ASCII letters is one piece",
	  "!ab",
	  { "!a", "b", NULL } },
	{ "a space goes with the word after it", "a b", { "a", " b", NULL } },
	{ "a run of spaces gives its last one to the word",
	  "a  b",
	  { "a", " ", " b", NULL } },
	{ "a run of spaces at the end stays whole", "a  ", { "a", "  ", NULL } },
	{ "spaces up to the last line break",
	  "s \n\nb",
	  { "s", " ", "\n\n", "b", NULL } },
	{ "the apostrophe's letters", "it's", { "i", "t", "'s", NULL } },
	{ "a mark stays with its letter",
	  "e\xCC\x81",
	  { "e\xCC", "\x81", NULL } },
	{ "line breaks stay with punctuation", "!\r\n", { "!\r", "\n", NULL } },
	{ "a space of another kind goes with the word",
	  "\xC2\xA0x",
	  { "\xC2", "\xA0x", NULL } },
	{ "a character of no class stands alone before another",
	  "\x01\x02\x61",
	  { "\x01", "\x02", "a", NULL } },
	{ "the second split's runs are pieces of their own",
	  "\xE6\x97\xA5\xE6\x9C\xAC\x61",
	  { "\xE6", "\x97", "\xA5", "\xE6", "\x9C", "\xAC", "a", NULL } }
};

static int failures = 0;
static struct test_tokenizer_vocabulary vocabulary;
static const struct test_tokenizer_recipe recipe = {
	.pretokenizer_kind = TABLES_KIND,
	.class_ranges = class_ranges,
	.class_range_count = sizeof(class_ranges) / sizeof(class_ranges[0]),
	.hand_merges = hand_merges,
	.hand_merge_count = sizeof(hand_merges) / sizeof(hand_merges[0]),
	.drawn_letters = ""
};

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

/* The tables check of kind 0: a number of the second split's range is refused, the class put back is not. */
static void test_tables_check(const struct test_tokenizer_tables *tables)
{
	struct text_tokenizer *tokenizer = NULL;
	unsigned char *const first_class =
		(unsigned char *)tables->bytes +
		sizeof(struct tokenizer_tables_header) +
		sizeof(uint32_t) *
			((size_t)vocabulary.count +
			 (size_t)vocabulary.merge_count *
				 TOKENIZER_MERGE_WORDS +
			 vocabulary.added_count + TOKENIZER_BYTE_VALUES) +
		TOKENIZER_CLASS_BLOCK_COUNT * sizeof(uint16_t);
	const unsigned char kept_class = *first_class;
	*first_class = NUMBER | SECOND;
	const result_status status =
		tokenizer_open(tables->bytes, tables->byte_count, &tokenizer);
	expect(status == STATUS_CORRUPT_PACK && tokenizer == NULL,
	       "a number of the second split's range");
	*first_class = kept_class;
}

static void test_split_cases(const struct text_tokenizer *tokenizer)
{
	uint32_t ids[MOST_TOKEN_BYTES * MOST_CASE_TOKENS] = { 0 }, count = 0;
	char what[WHAT_BYTES] = { 0 };
	for (size_t index = 0;
	     index < sizeof(encoding_cases) / sizeof(encoding_cases[0]);
	     index++) {
		const struct encoding_case *const encoding_case =
			&encoding_cases[index];
		const result_status status = tokenizer_encode(
			tokenizer, encoding_case->text,
			strlen(encoding_case->text), ids,
			MOST_TOKEN_BYTES * MOST_CASE_TOKENS, &count);
		uint32_t expected = 0;
		bool is_same = status == STATUS_OK;
		for (; is_same && encoding_case->tokens[expected] != NULL;
		     expected++) {
			is_same =
				expected < count &&
				ids[expected] ==
					test_tokenizer_token_of(
						&vocabulary,
						encoding_case->tokens[expected],
						strlen(encoding_case->tokens
							       [expected]));
		}
		(void)snprintf(what, sizeof(what), "the tokens of a case: %s",
			       encoding_case->what);
		expect(is_same && count == expected, what);
	}
}

int main(void)
{
	struct text_tokenizer *tokenizer = NULL;
	struct test_tokenizer_tables tables = { NULL, 0 };
	const bool is_made =
		test_tokenizer_vocabulary_make(&vocabulary, &recipe);
	expect(is_made,
	       "every hand merge is a pair of its own, and the vocabulary has room for its tokens");
	if (is_made) {
		tables = test_tokenizer_tables_build(&vocabulary, &recipe);
	}
	if (tables.bytes == NULL ||
	    tokenizer_open(tables.bytes, tables.byte_count, &tokenizer) !=
		    STATUS_OK) {
		(void)fputs("FAILED: the test's tables of kind 0 open\n",
			    stderr);
		free(tables.bytes);
		return EXIT_FAILURE;
	}
	test_tables_check(&tables);
	test_split_cases(tokenizer);
	tokenizer_close(tokenizer);
	free(tables.bytes);
	if (failures != 0) {
		return EXIT_FAILURE;
	}
	(void)printf("ds41f_tokenizer_test passed (%u tokens, %u merges)\n",
		     vocabulary.count, vocabulary.merge_count);
	return EXIT_SUCCESS;
}
