/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* engram_constants.c: contract in engram_constants.h. The generator is numpy's: its SeedSequence over 32-bit words
 * into a PCG64 (XSL-RR output), and Lemire's bounded draw. */
#include "engram_constants.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include "common/hooks.h"
#include "common/utf8.h"

#include "engine/engram/engram_fold_tables.inc"

#define COUNT_OF(table) (sizeof(table) / sizeof((table)[0]))
#define MULTIPLIER_SEED 10007u
#define SMALLEST_ODD_PRIME 3u
#define TRIAL_STEP 2u

/* ---- the folded text of a token ---- */
#define REPLACEMENT_CHARACTER 0xFFFDu
#define SPACE_SENTINEL \
	0xE000u /* the reference's stand-in for a space, so a token that holds it reads as one */
#define LATIN_1_END 0x100u
#define HANGUL_FIRST 0xAC00u
#define HANGUL_COUNT 11172u
#define HANGUL_LEADING 0x1100u
#define HANGUL_VOWEL 0x1161u
#define HANGUL_TRAILING 0x11A7u
#define HANGUL_TRAILING_COUNT 28u
#define HANGUL_BLOCK 588u /* vowels by trailing consonants */
#define TWO_BYTE_FIRST 0x80u
#define THREE_BYTE_FIRST 0x800u
#define FOUR_BYTE_FIRST 0x10000u
#define PAYLOAD_BITS 6u
#define LEAD_BITS_OF_TWO 0x1Fu
#define LEAD_BITS_OF_THREE 0x0Fu
#define LEAD_BITS_OF_FOUR 0x07u
#define MOST_UTF8_BYTES 4u
#define MOST_FOLDED 18u /* code points of one: U+FDFA's */

/* The shapes of the constants with a row a table */
enum constant_rank { BY_TABLE_AND_COLUMN = 2, BY_TABLE_LENGTH_AND_HEAD = 3 };
/* The columns of the fold tables (engram_fold_tables.inc) */
enum removed_column { REMOVED_FIRST, REMOVED_LAST, REMOVED_COLUMNS };
enum run_column { RUN_FIRST, RUN_LAST, RUN_STEP, RUN_TARGET, RUN_COLUMNS };
enum many_column { MANY_CODE, MANY_TEXT, MANY_COLUMNS };

struct key_text {
	unsigned char *bytes;
	size_t count;
};

static void put_code_point(struct key_text *text, uint32_t code)
{
	unsigned char *const to = text->bytes + text->count;
	/* the lead byte of a sequence, by its continuation bytes */
	static const unsigned char leads[] = { 0, 0xC0u, 0xE0u, 0xF0u };
	const uint32_t continuations = (code >= TWO_BYTE_FIRST ? 1u : 0u) +
				       (code >= THREE_BYTE_FIRST ? 1u : 0u) +
				       (code >= FOUR_BYTE_FIRST ? 1u : 0u);
	const uint32_t lead = leads[continuations];
	uint32_t shift = continuations * PAYLOAD_BITS;
	size_t count = 0;
	to[count++] = (unsigned char)(lead | code >> shift);
	while (shift != 0) {
		shift -= PAYLOAD_BITS;
		to[count++] =
			(unsigned char)((uint32_t)TOKENIZER_CONTINUATION_FIRST |
					(code >> shift &
					 (uint32_t)
						 TOKENIZER_CONTINUATION_PAYLOAD));
	}
	text->count += count;
}

/* The code point of the well-formed sequence of length bytes at text. */
static uint32_t code_point_of(const unsigned char *text, size_t length)
{
	static const uint32_t lead_bits[] = { 0, TOKENIZER_ASCII_END - 1u,
					      LEAD_BITS_OF_TWO,
					      LEAD_BITS_OF_THREE,
					      LEAD_BITS_OF_FOUR };
	uint32_t code = text[0] & lead_bits[length];
	for (size_t byte = 1; byte < length; byte++)
		code = code << PAYLOAD_BITS |
		       (text[byte] & (uint32_t)TOKENIZER_CONTINUATION_PAYLOAD);
	return code;
}

/* The last of count rows (columns wide, sorted by their first column) that begins at or before code, or NULL. */
static const uint32_t *row_at(const uint32_t *rows, size_t count,
			      size_t columns, uint32_t code)
{
	size_t low = 0, high = count;
	while (low < high) {
		const size_t middle = low + ((high - low) >> 1u);
		if (rows[middle * columns] <= code)
			low = middle + 1u;
		else
			high = middle;
	}
	return low == 0 ? NULL : rows + (low - 1u) * columns;
}

/* What a code point folds to: how many, into folded. */
static uint32_t fold(uint32_t code, uint32_t folded[MOST_FOLDED])
{
	if (code - HANGUL_FIRST < HANGUL_COUNT) {
		const uint32_t syllable = code - HANGUL_FIRST;
		const uint32_t trailing = syllable % HANGUL_TRAILING_COUNT;
		uint32_t count = 0;
		folded[count++] = HANGUL_LEADING + syllable / HANGUL_BLOCK;
		folded[count++] = HANGUL_VOWEL + syllable % HANGUL_BLOCK /
							 HANGUL_TRAILING_COUNT;
		if (trailing != 0)
			folded[count++] = HANGUL_TRAILING + trailing;
		return count;
	}
	const uint32_t *const removed =
		row_at(fold_removed, COUNT_OF(fold_removed) / REMOVED_COLUMNS,
		       REMOVED_COLUMNS, code);
	if (removed != NULL && code <= removed[REMOVED_LAST])
		return 0;
	const uint32_t *const run = row_at(fold_runs,
					   COUNT_OF(fold_runs) / RUN_COLUMNS,
					   RUN_COLUMNS, code);
	if (run != NULL && code <= run[RUN_LAST] &&
	    (code - run[RUN_FIRST]) % run[RUN_STEP] == 0) {
		folded[0] = run[RUN_TARGET] + (code - run[RUN_FIRST]);
		return 1u;
	}
	const uint32_t *const many = row_at(fold_many,
					    COUNT_OF(fold_many) / MANY_COLUMNS,
					    MANY_COLUMNS, code);
	if (many != NULL && many[MANY_CODE] == code) {
		const uint32_t first = many[MANY_TEXT];
		const uint32_t count = many[MANY_COLUMNS + MANY_TEXT] - first;
		memcpy(folded, fold_many_text + first, count * sizeof(*folded));
		return count;
	}
	folded[0] = code;
	return 1u;
}

static bool is_folded_space(uint32_t code)
{
	return code == ' ' || code == '\t' || code == '\r' || code == '\n';
}

/* White space as Unicode has it, less the ones the fold has made a space. */
static bool is_white_space(uint32_t code)
{
	static const uint32_t others[] = { 0x0B,   0x0C,   0x85,
					   0x1680, 0x2028, 0x2029 };
	bool is_white = is_folded_space(code);
	for (size_t index = 0; index < COUNT_OF(others); index++)
		is_white = is_white || code == others[index];
	return is_white;
}

/* A byte as the byte-level alphabet writes it: itself where it prints in Latin-1, else the next of the code points
 * from 256 on. */
static uint32_t byte_letter(unsigned char byte)
{
	static const unsigned char printed[][1u + 1u] = { { 0x21, 0x7E },
							  { 0xA1, 0xAC },
							  { 0xAE, 0xFF } };
	uint32_t unprinted = LATIN_1_END + byte;
	for (size_t range = 0; range < COUNT_OF(printed); range++) {
		if (byte >= printed[range][0] && byte <= printed[range][1])
			return byte;
		if (byte > printed[range][1])
			unprinted -= (uint32_t)printed[range][1] -
				     printed[range][0] + 1u;
	}
	return unprinted;
}

/* A token's key, behind what text holds. codes has room for MOST_FOLDED of every byte. */
static void key_make(struct key_text *text, const unsigned char *token,
		     size_t token_bytes, uint32_t *codes)
{
	size_t count = 0;
	bool is_text = true;
	for (size_t at = 0; is_text && at < token_bytes;) {
		bool is_valid = false;
		const size_t length = tokenizer_sequence_length(
			token, at, token_bytes, &is_valid);
		const uint32_t code =
			is_valid ? code_point_of(token + at, length) :
				   REPLACEMENT_CHARACTER;
		is_text = code != REPLACEMENT_CHARACTER;
		if (is_text)
			count += fold(code, codes + count);
		at += length;
	}
	if (!is_text) {
		for (size_t byte = 0; byte < token_bytes; byte++)
			put_code_point(text, byte_letter(token[byte]));
		return;
	}
	size_t kept = 0;
	for (size_t index = 0; index < count; index++)
		if (!is_folded_space(codes[index]))
			codes[kept++] = codes[index];
		else if (kept == 0 || codes[kept - 1u] != ' ')
			codes[kept++] = ' ';
	size_t first = 0, end = kept;
	const bool is_one_space = kept == 1u && codes[0] == ' ';
	while (!is_one_space && first < end && is_white_space(codes[first]))
		first++;
	while (!is_one_space && first < end && is_white_space(codes[end - 1u]))
		end--;
	if (first == end) {
		memcpy(text->bytes + text->count, token, token_bytes);
		text->count += token_bytes;
		return;
	}
	for (size_t index = first; index < end; index++)
		put_code_point(text, codes[index] == SPACE_SENTINEL ?
					     ' ' :
					     codes[index]);
}

/* ---- the map ---- */
#define HASH_OFFSET 0xCBF29CE484222325ull
#define HASH_PRIME 0x100000001B3ull
#define SLOTS_PER_TOKEN 2u

struct key_slot {
	size_t begin, end; /* of the key in the keys' text; end 0: free */
	int32_t id;
};

static uint64_t key_hash(const unsigned char *key, size_t count)
{
	uint64_t hash = HASH_OFFSET;
	for (size_t byte = 0; byte < count; byte++)
		hash = (hash ^ key[byte]) * HASH_PRIME;
	return hash;
}

MUST_CHECK static result_status
token_map_make(const struct engram_vocabulary *vocabulary, int32_t *token_map,
	       uint32_t *compressed_out)
{
	const uint32_t token_count = vocabulary->token_count;
	const size_t token_bytes = vocabulary->byte_ends[token_count - 1u];
	size_t longest = 0, slot_count = 1;
	for (uint32_t token = 0; token < token_count; token++) {
		const uint32_t begin =
			token == 0 ? 0 : vocabulary->byte_ends[token - 1u];
		if (vocabulary->byte_ends[token] < begin)
			return STATUS_CORRUPT_PACK;
		const size_t length = vocabulary->byte_ends[token] - begin;
		longest = length > longest ? length : longest;
	}
	while (slot_count < (size_t)token_count * SLOTS_PER_TOKEN)
		slot_count <<= 1u;
	uint32_t *const codes =
		malloc((longest + 1u) * MOST_FOLDED * sizeof(*codes));
	/* every key behind the ones before it: a repeated one gives its room back */
	struct key_text keys = { .bytes = malloc((token_bytes + longest + 1u) *
						 MOST_FOLDED *
						 MOST_UTF8_BYTES) };
	struct key_slot *const slots = calloc(slot_count, sizeof(*slots));
	int32_t next_id = 0;
	if (FAULT_POINT(engram_constants_memory) || codes == NULL ||
	    keys.bytes == NULL || slots == NULL) {
		free(codes);
		free(keys.bytes);
		free(slots);
		return STATUS_OUT_OF_MEMORY;
	}
	for (uint32_t token = 0; token < token_count; token++) {
		const uint32_t begin =
			token == 0 ? 0 : vocabulary->byte_ends[token - 1u];
		const size_t key_begin = keys.count;
		key_make(&keys, vocabulary->bytes + begin,
			 vocabulary->byte_ends[token] - begin, codes);
		const size_t key_bytes = keys.count - key_begin;
		size_t at =
			(size_t)key_hash(keys.bytes + key_begin, key_bytes) &
			(slot_count - 1u);
		while (slots[at].end != 0 &&
		       (slots[at].end - slots[at].begin != key_bytes ||
			memcmp(keys.bytes + slots[at].begin,
			       keys.bytes + key_begin, key_bytes) != 0))
			at = (at + 1u) & (slot_count - 1u);
		if (slots[at].end == 0)
			slots[at] = (struct key_slot){ .begin = key_begin,
						       .end = keys.count,
						       .id = next_id++ };
		else
			keys.count = key_begin;
		token_map[token] = slots[at].id;
	}
	free(codes);
	free(keys.bytes);
	free(slots);
	*compressed_out = (uint32_t)next_id;
	return STATUS_OK;
}

/* ---- numpy's default generator ---- */
#define SEED_POOL_WORDS 4u
#define SEED_STATE_WORDS 8u
#define WORDS_OF_LONG 2u
#define LONGS_OF_WIDE 2u
#define SEED_VALUES (SEED_STATE_WORDS / WORDS_OF_LONG / LONGS_OF_WIDE)
#define SEED_INIT_A 0x43B0D7E5u
#define SEED_MULTIPLIER_A 0x931E8875u
#define SEED_INIT_B 0x8B51F9DDu
#define SEED_MULTIPLIER_B 0x58F38DEDu
#define SEED_MIX_LEFT 0xCA01F9DDu
#define SEED_MIX_RIGHT 0x4973F715u
#define SEED_SHIFT 16u
#define PCG_MULTIPLIER_HIGH 2549297995355413924ull
#define PCG_MULTIPLIER_LOW 4865540595714422341ull
#define PCG_ROTATION_SHIFT 58u
#define WORD_BITS 32u
#define LONG_BITS 64u

__extension__ typedef unsigned __int128 wide;

struct generator {
	wide state, increment;
};

static uint32_t seed_hash(uint32_t value, uint32_t *constant,
			  uint32_t multiplier)
{
	value ^= *constant;
	*constant *= multiplier;
	value *= *constant;
	return value ^ value >> SEED_SHIFT;
}

static void generator_step(struct generator *generator)
{
	const wide multiplier = (wide)PCG_MULTIPLIER_HIGH << LONG_BITS |
				PCG_MULTIPLIER_LOW;
	generator->state = generator->state * multiplier + generator->increment;
}

static struct generator generator_seed(uint64_t seed)
{
	/* the entropy of an integer: its 32-bit words, the lowest first; the pool reads zero behind them */
	const uint32_t entropy[SEED_POOL_WORDS] = {
		(uint32_t)seed, (uint32_t)(seed >> WORD_BITS)
	};
	uint32_t pool[SEED_POOL_WORDS];
	uint32_t words[SEED_STATE_WORDS];
	uint32_t constant = SEED_INIT_A;
	for (uint32_t word = 0; word < SEED_POOL_WORDS; word++)
		pool[word] =
			seed_hash(entropy[word], &constant, SEED_MULTIPLIER_A);
	for (uint32_t source = 0; source < SEED_POOL_WORDS; source++)
		for (uint32_t to = 0; to < SEED_POOL_WORDS; to++) {
			if (source == to)
				continue;
			const uint32_t hashed = seed_hash(
				pool[source], &constant, SEED_MULTIPLIER_A);
			const uint32_t mixed = SEED_MIX_LEFT * pool[to] -
					       SEED_MIX_RIGHT * hashed;
			pool[to] = mixed ^ mixed >> SEED_SHIFT;
		}
	constant = SEED_INIT_B;
	for (uint32_t word = 0; word < SEED_STATE_WORDS; word++)
		words[word] = seed_hash(pool[word % SEED_POOL_WORDS], &constant,
					SEED_MULTIPLIER_B);
	/* two values of two longs, the high long first, each long's low word first */
	wide values[SEED_VALUES] = { 0 };
	for (uint32_t index = 0; index < SEED_STATE_WORDS / WORDS_OF_LONG;
	     index++)
		values[index / LONGS_OF_WIDE] =
			values[index / LONGS_OF_WIDE] << LONG_BITS |
			(words[(size_t)index * WORDS_OF_LONG] |
			 (uint64_t)words[(size_t)index * WORDS_OF_LONG + 1u]
				 << WORD_BITS);
	const wide first = values[0], sequence = values[1];
	struct generator generator = { .increment = sequence << 1u | 1u };
	generator_step(&generator);
	generator.state += first;
	generator_step(&generator);
	return generator;
}

static uint64_t generator_next(struct generator *generator)
{
	generator_step(generator);
	const uint64_t high = (uint64_t)(generator->state >> LONG_BITS);
	const uint64_t value = high ^ (uint64_t)generator->state;
	const uint32_t rotation = (uint32_t)(high >> PCG_ROTATION_SHIFT);
	return value >> rotation | value << (-rotation & (LONG_BITS - 1u));
}

/* A draw below bound. */
static uint64_t generator_below(struct generator *generator, uint64_t bound)
{
	wide product = (wide)generator_next(generator) * bound;
	if ((uint64_t)product < bound) {
		const uint64_t refused = -bound % bound;
		while ((uint64_t)product < refused)
			product = (wide)generator_next(generator) * bound;
	}
	return (uint64_t)(product >> LONG_BITS);
}

/* ---- the primes ---- */
static bool is_prime(uint64_t number)
{
	if (number < SMALLEST_ODD_PRIME || number % TRIAL_STEP == 0)
		return number == ENGRAM_SMALLEST_PRIME;
	for (uint64_t factor = SMALLEST_ODD_PRIME; factor * factor <= number;
	     factor += TRIAL_STEP)
		if (number % factor == 0)
			return false;
	return true;
}

static void primes_make(const struct engram_settings *settings,
			struct engram_constants *constants)
{
	const uint32_t count = settings->table_count *
			       (settings->lookback - 1u) * settings->head_count;
	uint64_t candidate = 0;
	for (uint32_t index = 0; index < count; index++) {
		if (index % settings->head_count == 0)
			candidate = settings->smallest_range - 1u;
		bool is_taken = true;
		while (is_taken) {
			candidate++;
			is_taken = !is_prime(candidate);
			for (uint32_t given = 0; !is_taken && given < index;
			     given++)
				is_taken = constants->primes[given] ==
					   (int64_t)candidate;
		}
		constants->primes[index] = (int64_t)candidate;
	}
}

result_status engram_constants_make(const struct engram_settings *settings,
				    const struct engram_vocabulary *vocabulary,
				    struct engram_constants *constants_out)
{
	if (settings == NULL || vocabulary == NULL || constants_out == NULL ||
	    settings->table_count == 0 ||
	    settings->table_count > ENGRAM_MAXIMUM_TABLES ||
	    settings->lookback <= 1u ||
	    settings->lookback > ENGRAM_MAXIMUM_LOOKBACK ||
	    settings->head_count == 0 ||
	    settings->head_count >
		    ENGRAM_MAXIMUM_ROWS_PER_TOKEN / (settings->lookback - 1u) ||
	    settings->smallest_range <= ENGRAM_SMALLEST_PRIME ||
	    settings->smallest_range > INT32_MAX ||
	    settings->compressed_size == 0 || vocabulary->token_count == 0 ||
	    vocabulary->token_count > INT32_MAX ||
	    settings->pad_token >= vocabulary->token_count)
		return STATUS_INVALID_ARGUMENT;
	struct engram_constants *const constants = constants_out;
	const uint32_t tables = settings->table_count;
	const uint32_t rows = (settings->lookback - 1u) * settings->head_count;
	uint32_t compressed = 0;
	*constants = (struct engram_constants){
		.token_map = malloc(vocabulary->token_count *
				    sizeof(*constants->token_map))
	};
	result_status status = constants->token_map == NULL ?
				       STATUS_OUT_OF_MEMORY :
				       token_map_make(vocabulary,
						      constants->token_map,
						      &compressed);
	if (status == STATUS_OK && compressed != settings->compressed_size) {
		LOG_ERROR("the vocabulary folds to %u ids, its model has %u",
			  compressed, settings->compressed_size);
		status = STATUS_CORRUPT_PACK;
	}
	if (status != STATUS_OK) {
		engram_constants_free(constants);
		return status;
	}
	constants->pad_id = constants->token_map[settings->pad_token];
	primes_make(settings, constants);
	const uint64_t most = (uint64_t)INT64_MAX / compressed >> 1u;
	for (uint32_t table = 0; table < tables; table++) {
		struct generator generator = generator_seed(
			(uint64_t)MULTIPLIER_SEED * settings->layers[table]);
		for (uint32_t back = 0; back < settings->lookback; back++)
			constants->multipliers[table * settings->lookback +
					       back] =
				(int64_t)(generator_below(&generator, most)
						  << 1u |
					  1u);
		int64_t offset = 0;
		for (uint32_t row = 0; row < rows; row++) {
			constants->offsets[table * rows + row] = offset;
			offset += constants->primes[table * rows + row];
		}
		constants->row_counts[table] =
			(int64_t)settings->row_counts[table];
		if (offset > constants->row_counts[table])
			status = STATUS_CORRUPT_PACK;
	}
	if (status != STATUS_OK) {
		engram_constants_free(constants);
		return status;
	}
	const struct engram_constant tensors[ENGRAM_CONSTANT_TENSORS] = {
		{ .name = "engram.token_map",
		  .values = constants->token_map,
		  .element_type = PACK_ELEMENT_INT32,
		  .dimension_count = 1,
		  .dimensions = { vocabulary->token_count } },
		{ .name = "engram.pad_id",
		  .values = &constants->pad_id,
		  .element_type = PACK_ELEMENT_INT32,
		  .dimension_count = 1,
		  .dimensions = { 1 } },
		{ .name = "engram.multipliers",
		  .values = constants->multipliers,
		  .element_type = PACK_ELEMENT_INT64,
		  .dimension_count = BY_TABLE_AND_COLUMN,
		  .dimensions = { tables, settings->lookback } },
		{ .name = "engram.primes",
		  .values = constants->primes,
		  .element_type = PACK_ELEMENT_INT64,
		  .dimension_count = BY_TABLE_LENGTH_AND_HEAD,
		  .dimensions = { tables, settings->lookback - 1u,
				  settings->head_count } },
		{ .name = "engram.offsets",
		  .values = constants->offsets,
		  .element_type = PACK_ELEMENT_INT64,
		  .dimension_count = BY_TABLE_AND_COLUMN,
		  .dimensions = { tables, rows } },
		{ .name = "engram.row_counts",
		  .values = constants->row_counts,
		  .element_type = PACK_ELEMENT_INT64,
		  .dimension_count = 1,
		  .dimensions = { tables } }
	};
	memcpy(constants->tensors, tensors, sizeof(tensors));
	for (uint32_t index = 0; index < ENGRAM_CONSTANT_TENSORS; index++) {
		struct engram_constant *const tensor =
			&constants->tensors[index];
		tensor->byte_count = tensor->element_type ==
						     PACK_ELEMENT_INT32 ?
					     sizeof(int32_t) :
					     sizeof(int64_t);
		for (uint32_t axis = 0; axis < tensor->dimension_count; axis++)
			tensor->byte_count *= tensor->dimensions[axis];
	}
	return STATUS_OK;
}

void engram_constants_free(struct engram_constants *constants)
{
	if (constants != NULL) {
		free(constants->token_map);
		*constants = (struct engram_constants){ 0 };
	}
}
