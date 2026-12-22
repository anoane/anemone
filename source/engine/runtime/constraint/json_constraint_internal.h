/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* json_constraint_internal.h: a schema as json_schema.c reads it and json_walk.c walks it (json_constraint.h). */
#ifndef JSON_CONSTRAINT_INTERNAL_H
#define JSON_CONSTRAINT_INTERNAL_H

#include <stdint.h>

#include "common/json.h"
#include "engine/runtime/constraint/json_constraint.h"

#define SCHEMA_NONE UINT32_MAX
#define SCHEMA_ANY 0u /* the part that allows every value */
#define JSON_CONSTRAINT_MOST_CHOICE_DEPTH 16u /* anyOf inside anyOf */
#define PROPERTY_WORD_BITS 64u
#define PROPERTY_WORDS (JSON_CONSTRAINT_MOST_PROPERTIES / PROPERTY_WORD_BITS)

enum schema_type {
	SCHEMA_OBJECT = 1u,
	SCHEMA_ARRAY = 2u,
	SCHEMA_STRING = 4u,
	SCHEMA_NUMBER = 8u,
	SCHEMA_INTEGER = 16u,
	SCHEMA_BOOLEAN = 32u,
	SCHEMA_NULL = 64u,
	SCHEMA_EVERY_TYPE = 127u
};

/* The words of JSON, first in the texts and in their order. */
enum schema_word { WORD_FALSE, WORD_NULL, WORD_TRUE, WORD_COUNT };

/* Bytes an answer may spell: a word, an enum's value or a property's name with its quotes. Those of one part lie side
 * by side in the order of their bytes, so the texts that begin with given bytes are a range of them. */
struct schema_text {
	uint32_t first_byte, byte_count;
	uint32_t part; /* a property's value; else SCHEMA_NONE */
};

struct schema_part {
	struct json_value source; /* its text in the schema, while that is read */
	uint32_t types; /* enum schema_type bits */
	uint32_t first_property, property_count; /* texts */
	uint32_t first_value,
		value_count; /* texts: enum's and const's, its only values */
	uint32_t first_choice,
		choice_count; /* choices: anyOf's parts, in place of all else */
	uint32_t additional; /* other keys' values; SCHEMA_NONE: no other key */
	uint32_t items, least_items, most_items;
	uint32_t least_depth; /* arrays and objects the least nested value opens */
	uint32_t array_depth,
		object_depth; /* as many of its arrays, and of its objects */
	uint32_t alternatives; /* the parts anyOf leads to, through others' anyOf too; 1 without */
	uint32_t choice_depth; /* anyOf inside anyOf */
	uint64_t required[PROPERTY_WORDS];
	bool has_values;
	bool takes_text; /* any string */
	bool lists_names; /* its values are strings without an escape */
};

struct json_constraint {
	struct schema_part *parts;
	struct schema_text *texts;
	uint32_t *choices;
	char *bytes;
	uint32_t root, part_count, text_count, choice_count;
	const struct model_call_markup *markup; /* NULL: a JSON value */
	uint32_t first_call,
		call_count; /* texts: the tools' names, their parameters' parts */
	bool is_single, is_optional, is_reference;
};

#endif
