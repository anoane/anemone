/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* test_tokenizer_tables.c: test_tokenizer_tables.h's vocabulary and tables. Test support: no part of the engine. */
#include "support/test_tokenizer_tables.h"

#include <stdlib.h>
#include <string.h>

#define BLOCK TOKENIZER_CLASS_BLOCK_CODE_POINTS
#define NO_TOKEN TEST_TOKENIZER_NO_TOKEN

uint32_t
test_tokenizer_token_of(const struct test_tokenizer_vocabulary *vocabulary,
			const char *bytes, size_t length)
{
	for (uint32_t token = 0; token < vocabulary->count; token++) {
		if (vocabulary->lengths[token] == length &&
		    memcmp(vocabulary->tokens[token], bytes, length) == 0) {
			return token;
		}
	}
	return NO_TOKEN;
}

/* The token of these bytes, made when there is none; NO_TOKEN when there is no room for it. */
static uint32_t add_token(struct test_tokenizer_vocabulary *vocabulary,
			  const char *bytes, size_t length)
{
	const uint32_t found =
		test_tokenizer_token_of(vocabulary, bytes, length);
	if (found != NO_TOKEN ||
	    vocabulary->count == TEST_TOKENIZER_MOST_TOKENS || length == 0 ||
	    length > TEST_TOKENIZER_MOST_TOKEN_BYTES) {
		return found;
	}
	memcpy(vocabulary->tokens[vocabulary->count], bytes, length);
	vocabulary->lengths[vocabulary->count] = (uint32_t)length;
	return vocabulary->count++;
}

/* A merge of two tokens, or false when either is none, the pair is merged already or their bytes would be too many. */
static bool add_merge(struct test_tokenizer_vocabulary *vocabulary,
		      uint32_t left, uint32_t right)
{
	if (left == NO_TOKEN || right == NO_TOKEN) {
		return false;
	}
	const size_t length =
		(size_t)vocabulary->lengths[left] + vocabulary->lengths[right];
	for (uint32_t rank = 0; rank < vocabulary->merge_count; rank++) {
		if (vocabulary->merges[rank][TOKENIZER_MERGE_LEFT] == left &&
		    vocabulary->merges[rank][TOKENIZER_MERGE_RIGHT] == right) {
			return false;
		}
	}
	if (length > TEST_TOKENIZER_MERGED_MOST_BYTES ||
	    vocabulary->merge_count == TEST_TOKENIZER_MOST_MERGES) {
		return false;
	}
	char joined[TEST_TOKENIZER_MOST_TOKEN_BYTES] = { 0 };
	memcpy(joined, vocabulary->tokens[left], vocabulary->lengths[left]);
	memcpy(joined + vocabulary->lengths[left], vocabulary->tokens[right],
	       vocabulary->lengths[right]);
	const uint32_t result = add_token(vocabulary, joined, length);
	if (result == NO_TOKEN) {
		return false;
	}
	uint32_t *const merge = vocabulary->merges[vocabulary->merge_count++];
	merge[TOKENIZER_MERGE_LEFT] = left;
	merge[TOKENIZER_MERGE_RIGHT] = right;
	merge[TOKENIZER_MERGE_RESULT] = result;
	return true;
}

bool test_tokenizer_vocabulary_make(struct test_tokenizer_vocabulary *vocabulary,
				    const struct test_tokenizer_recipe *recipe)
{
	memset(vocabulary, 0, sizeof(*vocabulary));
	for (uint32_t byte = 0; byte < TOKENIZER_BYTE_VALUES; byte++) {
		vocabulary->tokens[byte][0] = (char)byte;
		vocabulary->lengths[byte] = 1;
	}
	vocabulary->count = TOKENIZER_BYTE_VALUES;
	bool is_whole = true;
	for (size_t index = 0; index < recipe->hand_merge_count; index++) {
		const char *const *const pair = recipe->hand_merges[index];
		const uint32_t left =
			add_token(vocabulary, pair[0], strlen(pair[0]));
		const uint32_t right =
			add_token(vocabulary, pair[1], strlen(pair[1]));
		is_whole = add_merge(vocabulary, left, right) && is_whole;
	}
	uint32_t drawn[TEST_TOKENIZER_MOST_TOKENS] = { 0 }, drawn_count = 0;
	for (const char *letter = recipe->drawn_letters; *letter != '\0';
	     letter++) {
		drawn[drawn_count++] = (uint32_t)(unsigned char)*letter;
	}
	for (uint32_t attempt = 0;
	     drawn_count != 0 && attempt < recipe->drawn_merge_attempts;
	     attempt++) {
		const uint32_t
			left = drawn[recipe->next_random() % drawn_count],
			right = drawn[recipe->next_random() % drawn_count];
		const uint32_t count_before = vocabulary->count;
		if (add_merge(vocabulary, left, right) &&
		    vocabulary->count > count_before) {
			drawn[drawn_count++] = vocabulary->count - 1;
		}
	}
	for (size_t index = 0; index < recipe->added_text_count; index++) {
		const char *const text = recipe->added_texts[index];
		const uint32_t token =
			add_token(vocabulary, text, strlen(text));
		const bool fits = token != NO_TOKEN &&
				  vocabulary->added_count <
					  TEST_TOKENIZER_MOST_ADDED;
		if (fits) {
			vocabulary->added[vocabulary->added_count++] = token;
		}
		is_whole = fits && is_whole;
	}
	return is_whole;
}

static uint8_t classes_of(const struct test_tokenizer_recipe *recipe,
			  uint32_t code_point)
{
	for (size_t index = 0; index < recipe->class_range_count; index++) {
		if (code_point >= recipe->class_ranges[index].first &&
		    code_point <= recipe->class_ranges[index].last) {
			return recipe->class_ranges[index].classes;
		}
	}
	return 0;
}

struct test_tokenizer_tables
test_tokenizer_tables_build(const struct test_tokenizer_vocabulary *vocabulary,
			    const struct test_tokenizer_recipe *recipe)
{
	uint8_t (*const blocks)[BLOCK] =
		malloc((size_t)TOKENIZER_CLASS_BLOCK_COUNT * BLOCK);
	uint16_t block_of[TOKENIZER_CLASS_BLOCK_COUNT] = { 0 };
	uint32_t block_count = 0, token_byte_count = 0;
	if (blocks == NULL) {
		return (struct test_tokenizer_tables){ NULL, 0 };
	}
	for (uint32_t block = 0; block < TOKENIZER_CLASS_BLOCK_COUNT; block++) {
		uint8_t classes[BLOCK] = { 0 };
		for (uint32_t offset = 0; offset < BLOCK; offset++) {
			classes[offset] =
				classes_of(recipe, block * BLOCK + offset);
		}
		uint32_t same = 0;
		while (same < block_count &&
		       memcmp(blocks[same], classes, BLOCK) != 0) {
			same++;
		}
		memcpy(blocks[same], classes, BLOCK);
		block_count += same == block_count ? 1 : 0;
		block_of[block] = (uint16_t)same;
	}
	for (uint32_t token = 0; token < vocabulary->count; token++) {
		token_byte_count += vocabulary->lengths[token];
	}
	struct tokenizer_tables_header header = {
		.format_version = TOKENIZER_TABLES_FORMAT_VERSION,
		.pretokenizer_kind = recipe->pretokenizer_kind,
		.vocabulary_size = vocabulary->count,
		.merge_count = vocabulary->merge_count,
		.added_token_count = vocabulary->added_count,
		.class_block_count = block_count,
		.token_byte_count = token_byte_count
	};
	memcpy(header.magic, TOKENIZER_TABLES_MAGIC,
	       TOKENIZER_TABLES_MAGIC_BYTES);
	const size_t byte_count =
		sizeof(header) +
		sizeof(uint32_t) *
			((size_t)vocabulary->count + TOKENIZER_BYTE_VALUES +
			 (size_t)vocabulary->merge_count *
				 TOKENIZER_MERGE_WORDS +
			 vocabulary->added_count) +
		sizeof(block_of) + (size_t)block_count * BLOCK +
		token_byte_count;
	unsigned char *const bytes =
		aligned_alloc(TOKENIZER_TABLES_ALIGNMENT,
			      (byte_count / TOKENIZER_TABLES_ALIGNMENT + 1) *
				      TOKENIZER_TABLES_ALIGNMENT);
	if (bytes == NULL) {
		free(blocks);
		return (struct test_tokenizer_tables){ NULL, 0 };
	}
	unsigned char *cursor = bytes;
	memcpy(cursor, &header, sizeof(header));
	cursor += sizeof(header);
	for (uint32_t token = 0, end = 0; token < vocabulary->count;
	     token++, cursor += sizeof(end)) {
		end += vocabulary->lengths[token];
		memcpy(cursor, &end, sizeof(end));
	}
	memcpy(cursor, vocabulary->merges,
	       (size_t)vocabulary->merge_count * sizeof(vocabulary->merges[0]));
	cursor +=
		(size_t)vocabulary->merge_count * sizeof(vocabulary->merges[0]);
	memcpy(cursor, vocabulary->added,
	       vocabulary->added_count * sizeof(uint32_t));
	cursor += vocabulary->added_count * sizeof(uint32_t);
	for (uint32_t byte = 0; byte < TOKENIZER_BYTE_VALUES;
	     byte++, cursor += sizeof(byte)) {
		memcpy(cursor, &byte,
		       sizeof(byte)); /* the token of byte b is the token b */
	}
	memcpy(cursor, block_of, sizeof(block_of));
	cursor += sizeof(block_of);
	memcpy(cursor, blocks, (size_t)block_count * BLOCK);
	cursor += (size_t)block_count * BLOCK;
	for (uint32_t token = 0; token < vocabulary->count; token++) {
		memcpy(cursor, vocabulary->tokens[token],
		       vocabulary->lengths[token]);
		cursor += vocabulary->lengths[token];
	}
	free(blocks);
	return (struct test_tokenizer_tables){ bytes, byte_count };
}
