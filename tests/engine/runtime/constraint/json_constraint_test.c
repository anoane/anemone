/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * json_constraint_test: a schema's texts walked byte by byte (json_constraint.h). A text of the cases fits whole, or a
 * byte of it is refused, or it is taken and unfinished; cut in two at every place it does the same. A beginning told
 * complete is JSON as json.h reads it. Random walks find no place without a byte that goes on, and what they end with
 * is JSON. Schemas past a limit, and those that ask for what is not read, are refused by their code.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/json.h"
#include "engine/runtime/constraint/json_constraint.h"

#define MOST_TEXTS 16u
#define MOST_TEXT_BYTES 4096u
#define REFERENCES_PAST 1030u /* json_schema.c reads 1,024 */
#define LONG_SCHEMA_BYTES (JSON_CONSTRAINT_MOST_SCHEMA_BYTES + 2u)
#define RANDOM_WALKS 300u
#define RANDOM_BYTES 600u /* then the walk makes for an end */
#define CLOSING_BYTES 3000u
#define RANDOM_MULTIPLIER 6364136223846793005ull /* Knuth's MMIX */
#define RANDOM_INCREMENT 1442695040888963407ull
#define RANDOM_SHIFT 33u
#define BYTE_VALUES 256u
#define ROWS_DEPTH 2u /* the object and the array that rows opens */
#define CLOSING_SHUFFLED \
	9u /* of those draws: the closing bytes from another than the first on */

static int failures;

static void expect(bool condition, const char *schema, const char *text,
		   const char *name)
{
	if (!condition) {
		(void)fprintf(
			stderr,
			"FAILED: json constraint: %s: schema %.200s text %.200s\n",
			name, schema == NULL ? "(any object)" : schema, text);
		failures++;
	}
}

struct schema_case {
	const char *schema; /* NULL: any object */
	const char *taken[MOST_TEXTS];
	const char *refused[MOST_TEXTS];
};

#define TREE                                                                   \
	"{\"$defs\":{\"node\":{\"type\":\"object\",\"properties\":{\"name\":{" \
	"\"type\":\"string\"},\"children\":{\"type\":\"array\",\"items\":{"    \
	"\"$ref\":\"#/$defs/node\"}}},\"required\":[\"name\"],"                \
	"\"additionalProperties\":false}},\"$ref\":\"#/$defs/node\"}"

static const struct schema_case schema_cases[] = {
	{ NULL,
	  { "{}", " {\"a\" : 1 , \"b\":[ ]}\n",
	    "{\"a\":{\"b\":[1,-0.5e+3,\"x\",null,true,false,{}]}}",
	    "{\"caf\xC3\xA9\":\"\xF0\x9F\x98\x80\"}",
	    "{\"a\":\"\\ud83d\\ude00\\n\\u00e9\"}", "{\"a\":1,\"a\":2}" },
	  { "[]", "1", "\"a\"", "{a:1}", "{\"a\"}", "{\"a\":1,}", "{\"a\":01}",
	    "{\"a\":\"\\ud83d\"}", "{\"a\":\"\\ud83d\\u0",
	    "{\"a\":\"\\ud83d\\udb", "{\"a\":\"\\ude00\"}", "{\"a\":\"\xC3(\"}",
	    "{\"a\":\"\xED\xA0\x80\"}", "{\"a\":\"\n\"}", "{} x",
	    "```json\n{}" } },
	{ "true",
	  { "1", "\"a\"", "[[[]]]", "null", "-12.5E-3" },
	  { "nul1", "tru e", "+1", ".5", "1.e", "1e,", "- 1", "NaN", "[1 2]",
	    "[,]", "1e400", "[01", "1 2", "\"a\" \"" } },
	{ "{\"type\":\"object\",\"title\":\"Person\",\"properties\":{\"name\":{\"type\":\"string\","
	  "\"description\":\"x\"},"
	  "\"age\":{\"type\":\"integer\"},\"names\":{\"type\":[\"array\",\"null\"],\"items\":{\"type\":\"string\"}}},"
	  "\"required\":[\"name\",\"age\"],\"additionalProperties\":false}",
	  { "{\"name\":\"a\",\"age\":3}", "{\"age\":-3,\"name\":\"\"}",
	    "{\"name\":\"a\",\"age\":0,\"names\":null}",
	    "{\"names\":[\"b\",\"c\"],\"name\":\"a\",\"age\":10}",
	    "{ \"name\" : \"a\",\n  \"age\" : 3\n}" },
	  { "{}", "{\"name\":\"a\"}", "{\"name\":\"a\",\"age\":3.5}",
	    "{\"name\":\"a\",\"age\":\"3\"}",
	    "{\"name\":\"a\",\"age\":3,\"other\":1}",
	    "{\"name\":\"a\",\"name\":\"b\"}", "{\"nam\":\"a\"}",
	    "{\"name\":null", "{\"names\":[1]",
	    "{\"name\":\"a\",\"age\":1,\"names\":[],", "{\"age\":1e2" } },
	{ "{\"properties\":{\"a\":{\"type\":\"integer\"}},"
	  "\"additionalProperties\":{\"type\":\"string\"},\"required\":[\"b\"]}",
	  { "{\"b\":\"x\"}", "{\"a\":1,\"b\":\"x\",\"ab\":\"y\",\"\":\"z\"}" },
	  { "{\"a\":1}", "{\"b\":1", "{\"a\":\"x\"", "{\"\\u0061\":\"x\"",
	    "{\"b\":\"x\",\"c\":1", "[]" } },
	{ "{\"type\":\"array\",\"items\":{\"type\":\"number\"},\"minItems\":2,\"maxItems\":3}",
	  { "[1,2]", "[1.5,2e1,3]", "[ 1 , 2 ]" },
	  { "[]", "[1]", "[1,2,3,", "[1,\"2\"]", "[1,2,]", "{}" } },
	{ "{\"type\":\"array\",\"maxItems\":0}",
	  { "[]", "[ ]" },
	  { "[1", "[[" } },
	{ "{\"enum\":[\"red\",\"reddish\",1,12,12.5,null,[1,\"a\"],{\"k\":\"v\"},\"caf\xC3\xA9\",\"a\\\"b\"]}",
	  { "\"red\"", "\"reddish\"", "1", "12", "12.5", "null", "[1, \"a\"]",
	    "{\"k\": \"v\"}", "\"caf\xC3\xA9\"", "\"a\\\"b\"", " 12 " },
	  { "\"re\"", "\"redd\"", "2", "125", "12.6", "true", "[1,\"a\"]",
	    "\"a\"" } },
	{ "{\"type\":\"object\",\"properties\":{\"n\":{\"enum\":[1,10]},\"m\":{\"const\":\"x\"}},"
	  "\"additionalProperties\":false}",
	  { "{\"n\":1}", "{\"n\":10,\"m\":\"x\"}", "{\"n\":1 ,\"m\":\"x\"}",
	    "{}" },
	  { "{\"n\":11", "{\"n\":100", "{\"m\":\"y\"", "{\"n\":1,\"n\":1" } },
	{ "{\"type\":[\"integer\",\"string\"],\"enum\":[1,\"1\",1.5,null]}",
	  { "1", "\"1\"" },
	  { "1.5", "null" } },
	{ "{\"anyOf\":[{\"type\":\"object\",\"properties\":{\"kind\":{\"const\":\"a\"},\"x\":{\"type\":\"integer\"}},"
	  "\"required\":[\"kind\",\"x\"],\"additionalProperties\":false},{\"type\":\"object\",\"properties\":{"
	  "\"kind\":{"
	  "\"const\":\"ab\"},\"x\":{\"type\":\"string\"}},\"required\":[\"kind\",\"x\"],"
	  "\"additionalProperties\":false},"
	  "{\"type\":\"null\"},{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"number\"}]}]}",
	  { "{\"kind\":\"a\",\"x\":1}", "{\"kind\":\"ab\",\"x\":\"1\"}",
	    "{\"x\":1,\"kind\":\"a\"}", "null", "12", "1.5" },
	  { "{\"kind\":\"a\",\"x\":\"1\"", "{\"kind\":\"ab\",\"x\":1",
	    "{\"x\":1,\"kind\":\"ab\"", "[]", "true" } },
	{ "{\"type\":\"array\",\"items\":{\"anyOf\":[{\"type\":\"integer\"},"
	  "{\"type\":\"number\"},{\"type\":\"string\"}]}}",
	  { "[1,2.5,\"a\",3]", "[]" },
	  { "[1,null", "[1.5.", "[true" } },
	{ TREE,
	  { "{\"name\":\"a\"}",
	    "{\"name\":\"a\",\"children\":[{\"name\":\"b\",\"children\":[]},{\"name\":\"c\"}]}" },
	  { "{\"children\":[]}", "{\"name\":\"a\",\"children\":[{}",
	    "{\"name\":\"a\",\"children\":{" } },
	{ "{\"properties\":{\"next\":{\"anyOf\":[{\"$ref\":\"#\"},{\"type\":\"null\"}]},"
	  "\"a/b~c\":{\"type\":\"integer\"},"
	  "\"d\":{\"$ref\":\"#/properties/a~1b~0c\"}},\"required\":[\"next\"],\"additionalProperties\":false}",
	  { "{\"next\":null}",
	    "{\"next\":{\"next\":{\"next\":null}},\"d\":1,\"a/b~c\":2}" },
	  { "{\"next\":{}", "{\"next\":1", "{\"d\":\"1\"",
	    "{\"next\":null,\"d\":null" } },
	{ "{\"type\":\"object\",\"properties\":{\"\xC3\xA9\":{\"type\":\"integer\"},\"a\\\"b\":{\"type\":\"null\"}}}",
	  { "{\"\xC3\xA9\":1}", "{\"a\\\"b\":null,\"\xC3\xA8\":\"x\"}" },
	  { "{\"\xC3\xA9\":\"1\"", "{\"a\\\"b\":1", "{\"a\\\"c" } }
};

static const struct {
	const char *schema, *text;
} unfinished_texts[] = { { "true", "" },
			 { "true", " " },
			 { "true", "nul" },
			 { "true", "1." },
			 { "true", "1e" },
			 { "true", "1e-" },
			 { "true", "-" },
			 { "true", "[" },
			 { "true", "[1" },
			 { "true", "\"a" },
			 { "true", "\"\\" },
			 { "true", "\"\\u00" },
			 { "true", "\"\\ud83d" },
			 { "true", "\"\\ud83d\\uDe0" },
			 { "true", "{\"a\"" },
			 { "{\"enum\":[\"red\",12.5,null,[1,\"a\"]]}",
			   "\"red" },
			 { "{\"enum\":[\"red\",12.5,null,[1,\"a\"]]}", "12." },
			 { "{\"enum\":[\"red\",12.5,null,[1,\"a\"]]}", "[1, " },
			 { "{\"enum\":[\"red\",12.5,null,[1,\"a\"]]}", "nu" } };

static const struct {
	const char *schema, *code, *word;
} refused_schemas[] = {
	{ "{", "schema_not_json", "" },
	{ "[]", "schema_not_a_schema", "[]" },
	{ "{\"type\":\"string\",\"pattern\":\"a\"}",
	  "schema_keyword_unsupported", "pattern" },
	{ "{\"type\":\"object\",\"properties\":{\"a\":{\"minimum\":1}}}",
	  "schema_keyword_unsupported", "minimum" },
	{ "{\"type\":\"text\"}", "schema_keyword_value", "text" },
	{ "{\"type\":[]}", "schema_keyword_value", "[]" },
	{ "{\"type\":\"array\",\"minItems\":-1}", "schema_keyword_value",
	  "-1" },
	{ "{\"type\":\"array\",\"minItems\":2,\"maxItems\":1}",
	  "schema_unsatisfiable", "1" },
	{ "{\"type\":\"object\",\"additionalProperties\":false,\"required\":[\"a\"]}",
	  "schema_unsatisfiable", "a" },
	{ "{\"type\":\"string\",\"enum\":[1]}", "schema_unsatisfiable", "[1]" },
	{ "{\"enum\":[NaN]}", "schema_keyword_value", "NaN" },
	{ "{\"enum\":[1,1e400]}", "schema_keyword_value", "1e400" },
	{ "{\"const\":[-1e999]}", "schema_keyword_value", "[-1e999]" },
	{ "{\"$ref\":\"#/$defs/a\"}", "schema_reference_unknown", "#/$defs/a" },
	{ "{\"$ref\":\"http://a/b\"}", "schema_reference_unknown",
	  "http://a/b" },
	{ "{\"$ref\":\"#\"}", "schema_reference_cycle", "#" },
	{ "{\"$defs\":{\"a\":{\"anyOf\":[{\"$ref\":\"#/$defs/a\"},{\"type\":\"null\"}]}},"
	  "\"properties\":{\"b\":{\"$ref\":\"#/$defs/a\"}}}",
	  "schema_reference_cycle", NULL },
	{ "{\"type\":\"object\",\"properties\":{\"a\":{\"$ref\":\"#\"}},\"required\":[\"a\"]}",
	  "schema_unsatisfiable", NULL },
	{ "{\"type\":\"string\",\"anyOf\":[{\"type\":\"string\"}]}",
	  "schema_keywords_together", NULL },
	{ "{\"title\":\"a\",\"title\":\"b\"}", "schema_repeated_key", "" }
};

static struct json_constraint *constraint_of(const char *schema)
{
	struct json_constraint *constraint = NULL;
	struct json_constraint_refusal refusal;
	const result_status status = json_constraint_create(
		schema, schema == NULL ? 0 : strlen(schema), &constraint,
		&refusal);
	expect(status == STATUS_OK && constraint != NULL &&
		       refusal.code == NULL,
	       schema, refusal.code == NULL ? "" : refusal.code,
	       "the schema is read");
	return constraint;
}

static bool is_json(const char *text, size_t length)
{
	struct json_value value;
	return json_read_document(text, length, &value) == JSON_DOCUMENT_VALID;
}

enum text_end { TEXT_REFUSED, TEXT_UNFINISHED, TEXT_FITS };

static enum text_end walk_end(const struct json_walk *walk, bool is_taken)
{
	return !is_taken		   ? TEXT_REFUSED :
	       json_walk_is_complete(walk) ? TEXT_FITS :
					     TEXT_UNFINISHED;
}

/* What the walk makes of the text: byte by byte, and cut in two at every place. */
static enum text_end text_walked(struct json_walk *walk, const char *schema,
				 const char *text)
{
	const size_t length = strlen(text);
	bool is_taken = true;
	json_walk_restart(walk);
	for (size_t at = 0; at < length && is_taken; at++) {
		is_taken = json_walk_bytes(walk, text + at, 1);
		expect(!is_taken || !json_walk_is_complete(walk) ||
			       is_json(text, at + 1u),
		       schema, text, "a beginning told complete is JSON");
	}
	const enum text_end end = walk_end(walk, is_taken);
	for (size_t cut = 0; cut <= length; cut++) {
		json_walk_restart(walk);
		const bool parts_are_taken =
			json_walk_bytes(walk, text, cut) &&
			json_walk_bytes(walk, text + cut, length - cut);
		expect(walk_end(walk, parts_are_taken) == end, schema, text,
		       "a text cut in two ends as the whole does");
	}
	return end;
}

static void texts_walked(struct json_walk *walk, const char *schema,
			 const char *const texts[MOST_TEXTS], enum text_end end,
			 const char *name)
{
	for (size_t text = 0; text < MOST_TEXTS; text++)
		if (texts[text] != NULL)
			expect(text_walked(walk, schema, texts[text]) == end,
			       schema, texts[text], name);
}

/* Bytes drawn among those that go on, the ends of arrays, objects and strings first once the walk has gone far. */
static void random_walks(const struct json_constraint *constraint,
			 const char *schema)
{
	static const char closing[] =
		"\"}]0:ne,b"; /* b: a required key of the cases */
	static char text[RANDOM_BYTES + CLOSING_BYTES + 1u];
	struct json_walk *const walk = json_walk_create(constraint),
				*const next = json_walk_create(constraint);
	uint64_t state = 1u;
	uint32_t whole_count = 0;
	expect(walk != NULL && next != NULL, schema, "", "two walks");
	for (uint32_t run = 0;
	     run < RANDOM_WALKS && walk != NULL && next != NULL; run++) {
		size_t length = 0;
		bool has_byte = true;
		json_walk_restart(walk);
		while (has_byte && length + 1u < sizeof(text) &&
		       !(length >= RANDOM_BYTES &&
			 json_walk_is_complete(walk))) {
			has_byte = false;
			state = state * RANDOM_MULTIPLIER + RANDOM_INCREMENT;
			const uint32_t first =
				(uint32_t)(state >> RANDOM_SHIFT) % BYTE_VALUES;
			for (uint32_t at = first < CLOSING_SHUFFLED ? first : 0;
			     !has_byte && length >= RANDOM_BYTES &&
			     at < sizeof(closing) - 1u;
			     at++) {
				json_walk_copy(next, walk);
				text[length] = closing[at];
				has_byte =
					json_walk_bytes(next, &text[length], 1);
			}
			for (uint32_t at = 0; !has_byte && at < BYTE_VALUES;
			     at++) {
				json_walk_copy(next, walk);
				text[length] =
					(char)((first + at) % BYTE_VALUES);
				has_byte =
					json_walk_bytes(next, &text[length], 1);
			}
			if (has_byte) {
				json_walk_copy(walk, next);
				length++;
			}
		}
		text[length] = '\0';
		expect(has_byte || json_walk_is_complete(walk), schema, text,
		       "every place has a byte that goes on, or is an end");
		const bool is_whole = json_walk_is_complete(walk);
		whole_count += is_whole ? 1u : 0u;
		expect(!is_whole || is_json(text, length), schema, text,
		       "a random walk that ends is JSON");
	}
	/* the others lack a required name, which bytes drawn at random seldom spell, or have too much open */
	expect(whole_count != 0, schema, "", "some of the random walks end");
	json_walk_destroy(walk);
	json_walk_destroy(next);
}

static void refusal_expected(const char *schema, size_t length,
			     const char *code, const char *word)
{
	struct json_constraint *constraint = NULL;
	struct json_constraint_refusal refusal;
	const result_status status =
		json_constraint_create(schema, length, &constraint, &refusal);
	expect(status == STATUS_INVALID_ARGUMENT && constraint == NULL &&
		       refusal.code != NULL &&
		       strcmp(refusal.code, code) == 0 &&
		       (word == NULL || strcmp(refusal.word, word) == 0),
	       schema, refusal.code == NULL ? "(none)" : refusal.code, code);
	json_constraint_destroy(constraint);
}

/* A schema written as head, count times piece with its index in place of %u, then tail. */
static void limit_expected(const char *head, const char *piece, uint32_t count,
			   const char *tail, const char *code)
{
	char *const schema = malloc(LONG_SCHEMA_BYTES);
	size_t length = 0;
	expect(schema != NULL, head, "", "memory for a long schema");
	if (schema == NULL)
		return;
	length = (size_t)snprintf(schema, LONG_SCHEMA_BYTES, "%s", head);
	for (uint32_t index = 0; index < count; index++) {
		const char *const place = strstr(piece, "%u");
		length += (size_t)(place == NULL ?
					   snprintf(schema + length,
						    LONG_SCHEMA_BYTES - length,
						    "%s", piece) :
					   snprintf(schema + length,
						    LONG_SCHEMA_BYTES - length,
						    "%.*s%u%s",
						    (int)(place - piece), piece,
						    index,
						    place + sizeof("%u") - 1u));
	}
	length += (size_t)snprintf(schema + length, LONG_SCHEMA_BYTES - length,
				   "%s", tail);
	expect(length < LONG_SCHEMA_BYTES, head, "", "the schema fits");
	refusal_expected(schema, length, code, NULL);
	free(schema);
}

static void test_limits(void)
{
	char *const spaces = malloc(LONG_SCHEMA_BYTES);
	expect(spaces != NULL, "", "", "memory for a long schema");
	if (spaces != NULL) {
		memset(spaces, ' ', LONG_SCHEMA_BYTES);
		memcpy(spaces, "{}", sizeof("{}") - 1u);
		refusal_expected(spaces, JSON_CONSTRAINT_MOST_SCHEMA_BYTES + 1u,
				 "schema_bytes_limit", "");
		free(spaces);
	}
	limit_expected("", "{\"items\":", JSON_CONSTRAINT_MOST_SCHEMA_DEPTH,
		       "{}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}",
		       "schema_depth_limit");
	limit_expected("{\"properties\":{\"a\":{}", ",\"%u\":true",
		       JSON_CONSTRAINT_MOST_PROPERTIES, "}}",
		       "schema_properties_limit");
	limit_expected("{\"enum\":[0", ",%u", JSON_CONSTRAINT_MOST_PARTS, "]}",
		       "schema_parts_limit");
	limit_expected("{\"anyOf\":[{}", ",{}", JSON_CONSTRAINT_MOST_PARTS,
		       "]}", "schema_parts_limit");
	limit_expected("{\"anyOf\":[{}", ",{}", JSON_CONSTRAINT_MOST_PLACES,
		       "]}", "schema_alternatives_limit");
	limit_expected("{\"$defs\":{\"a\":{}},\"anyOf\":[{}",
		       ",{\"$ref\":\"#/$defs/a\"}", REFERENCES_PAST, "]}",
		       "schema_references_limit");
}

/* An answer as deep as one may be, and as many alternatives as may be open, each needed at the end. */
static void test_depth_and_places(void)
{
	char text[MOST_TEXT_BYTES], schema[MOST_TEXT_BYTES];
	struct json_constraint *constraint = constraint_of("true");
	struct json_walk *walk =
		constraint == NULL ? NULL : json_walk_create(constraint);
	if (walk != NULL) {
		memset(text, '[', JSON_CONSTRAINT_MOST_DEPTH + 1u);
		expect(json_walk_bytes(walk, text, JSON_CONSTRAINT_MOST_DEPTH),
		       "true", "[[...", "the deepest nesting");
		expect(!json_walk_bytes(walk, text, 1), "true", "[[...",
		       "one array more");
		memset(text, ' ', JSON_CONSTRAINT_MOST_SPACES + 1u);
		json_walk_restart(walk);
		expect(json_walk_bytes(walk, text,
				       JSON_CONSTRAINT_MOST_SPACES) &&
			       !json_walk_bytes(walk, text, 1),
		       "true", "spaces", "a run of white space ends");
		memset(text, '1', JSON_CONSTRAINT_MOST_DIGITS + 1u);
		json_walk_restart(walk);
		expect(json_walk_bytes(walk, text,
				       JSON_CONSTRAINT_MOST_DIGITS) &&
			       json_walk_is_complete(walk) &&
			       !json_walk_bytes(walk, text, 1),
		       "true", "111...", "a number's digits end");
	}
	json_walk_destroy(walk);
	json_constraint_destroy(constraint);
	size_t length =
		(size_t)snprintf(schema, sizeof(schema), "{\"anyOf\":[");
	for (uint32_t index = 0; index < JSON_CONSTRAINT_MOST_PLACES; index++)
		length += (size_t)snprintf(
			schema + length, sizeof(schema) - length,
			"%s{\"required\":[\"k\"],\"properties\":{\"k\":{\"const\":%u}}}",
			index == 0 ? "" : ",", index);
	(void)snprintf(schema + length, sizeof(schema) - length, "]}");
	constraint = constraint_of(schema);
	walk = constraint == NULL ? NULL : json_walk_create(constraint);
	for (uint32_t index = 0;
	     walk != NULL && index <= JSON_CONSTRAINT_MOST_PLACES; index++) {
		(void)snprintf(text, sizeof(text), "{\"k\":%u}", index);
		expect(text_walked(walk, schema, text) ==
			       (index < JSON_CONSTRAINT_MOST_PLACES ?
					TEXT_FITS :
					TEXT_REFUSED),
		       schema, text, "each of the most alternatives is kept");
	}
	json_walk_destroy(walk);
	json_constraint_destroy(constraint);
}

/* A part of several types whose array or object nests deeper than the other: near the last depth only the other may
 * begin. Behind opening, levels times, refused is not taken, and leaf and as many of closing end the answer. */
static void test_types_of_unequal_depth(void)
{
	static const struct {
		const char *schema, *opening, *refused, *leaf, *closing;
		uint32_t levels;
	} cases[] = {
		{ "{\"type\":[\"object\",\"null\"],\"properties\":{\"next\":{\"$ref\":\"#\"},"
		  "\"v\":{\"type\":\"array\"}},\"required\":[\"v\"]}",
		  "{\"v\":[],\"next\":", "{", "null", "}",
		  JSON_CONSTRAINT_MOST_DEPTH - 1u },
		{ "{\"properties\":{\"next\":{\"$ref\":\"#\"},\"rows\":{\"type\":[\"array\",\"null\"],\"minItems\":1,"
		  "\"items\":{\"type\":\"array\"}}}}",
		  "{\"next\":", "{\"rows\":[", "{\"rows\":null}", "}",
		  JSON_CONSTRAINT_MOST_DEPTH - ROWS_DEPTH }
	};
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		struct json_constraint *const constraint =
			constraint_of(cases[index].schema);
		struct json_walk *const walk =
			constraint == NULL ? NULL :
					     json_walk_create(constraint);
		struct json_walk *const next =
			constraint == NULL ? NULL :
					     json_walk_create(constraint);
		bool is_taken = walk != NULL && next != NULL;
		for (uint32_t level = 0;
		     is_taken && level < cases[index].levels; level++)
			is_taken =
				json_walk_bytes(walk, cases[index].opening,
						strlen(cases[index].opening));
		expect(is_taken, cases[index].schema, cases[index].opening,
		       "the levels before the last");
		if (is_taken) {
			json_walk_copy(next, walk);
			expect(!json_walk_bytes(next, cases[index].refused,
						strlen(cases[index].refused)),
			       cases[index].schema, cases[index].refused,
			       "a type that cannot end any more");
			is_taken = json_walk_bytes(walk, cases[index].leaf,
						   strlen(cases[index].leaf));
		}
		for (uint32_t level = 0;
		     is_taken && level < cases[index].levels; level++)
			is_taken =
				json_walk_bytes(walk, cases[index].closing, 1u);
		expect(is_taken && json_walk_is_complete(walk),
		       cases[index].schema, cases[index].leaf,
		       "the less nested type ends the answer");
		json_walk_destroy(walk);
		json_walk_destroy(next);
		json_constraint_destroy(constraint);
	}
}

int main(void)
{
	for (size_t index = 0;
	     index < sizeof(schema_cases) / sizeof(schema_cases[0]); index++) {
		const struct schema_case *const one = &schema_cases[index];
		struct json_constraint *const constraint =
			constraint_of(one->schema);
		struct json_walk *const walk =
			constraint == NULL ? NULL :
					     json_walk_create(constraint);
		if (walk != NULL) {
			texts_walked(walk, one->schema, one->taken, TEXT_FITS,
				     "a text that fits");
			texts_walked(walk, one->schema, one->refused,
				     TEXT_REFUSED,
				     "a text with a byte refused");
			random_walks(constraint, one->schema);
		}
		json_walk_destroy(walk);
		json_constraint_destroy(constraint);
	}
	for (size_t index = 0;
	     index < sizeof(unfinished_texts) / sizeof(unfinished_texts[0]);
	     index++) {
		const char *const schema = unfinished_texts[index].schema,
				  *const text = unfinished_texts[index].text;
		struct json_constraint *const constraint =
			constraint_of(schema);
		struct json_walk *const walk =
			constraint == NULL ? NULL :
					     json_walk_create(constraint);
		expect(walk != NULL && text_walked(walk, schema, text) ==
					       TEXT_UNFINISHED,
		       schema, text, "a text unfinished");
		json_walk_destroy(walk);
		json_constraint_destroy(constraint);
	}
	for (size_t index = 0;
	     index < sizeof(refused_schemas) / sizeof(refused_schemas[0]);
	     index++)
		refusal_expected(refused_schemas[index].schema,
				 strlen(refused_schemas[index].schema),
				 refused_schemas[index].code,
				 refused_schemas[index].word);
	test_limits();
	test_depth_and_places();
	test_types_of_unequal_depth();
	if (failures != 0)
		return EXIT_FAILURE;
	printf("json constraint: passed\n");
	return EXIT_SUCCESS;
}
