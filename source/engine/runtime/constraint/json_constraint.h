/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * json_constraint.h: whether an answer, as far as it goes, can still end as JSON that a schema allows.
 *
 * Contract:
 *   - A constraint is a JSON schema read once (json_constraint_create) and never changed: any thread reads it. The
 *     keywords read: type (one or an array), properties, required, additionalProperties, items, minItems, maxItems,
 *     enum, const, anyOf, and $ref to a place of the same schema (#, #/$defs/...). $defs, definitions, title,
 *     description, default, examples, deprecated, readOnly, writeOnly, $schema, $id and $comment say nothing about a
 *     value. Any other keyword is refused by its name, never ignored. A schema comes from a client: its bytes, its
 *     nesting, its parts, the alternatives open at one place and a $ref that leads back to itself with no value between
 *     have limits, each refused by a code of its own.
 *   - What is stricter than the schema's words, so that every text let through fits them: a schema that names no type
 *     but has an object's (an array's) keywords is an object's (an array's); a value of enum or const is written as
 *     json_write_canonical writes it; a key beside those of properties holds no escape; a declared key comes once; an
 *     answer nests at most JSON_CONSTRAINT_MOST_DEPTH deep outside its values of enum and const, a run of white space
 *     has at most JSON_CONSTRAINT_MOST_SPACES bytes and a number at most JSON_CONSTRAINT_MOST_DIGITS digits before its
 *     exponent, which has at most JSON_CONSTRAINT_MOST_EXPONENT_DIGITS: each number is finite.
 *   - A walk holds where an answer stands: one place, or one for each alternative of anyOf still open. It takes bytes
 *     as tokens bring them, a UTF-8 sequence cut between two as well. json_walk_bytes is true while some text that
 *     begins with the bytes taken fits: no walk enters a value it cannot end. After false the walk is spent
 *     (json_walk_copy of an earlier one goes on). Work is bounded by the limits for each byte, whatever the schema.
 *   - json_constraint_create_calls: an answer that is one block of tool calls (is_optional: or text, with the block at
 *     its end or without), in the markup its model writes (model_prompt.h). Each call has a declared tool's name and
 *     parameters that fit its schema: the required ones, a declared one once, a string as it is, any other value as
 *     JSON. A tool that is not strict is held to the keywords read alone: one this reader does not know, or cannot read
 *     beside others, allows more. A name that JSON writes with an escape is refused.
 *   - More than JSON_CONSTRAINT_MOST_PLACES places at once: those found last are dropped, so a valid text may be
 *     refused there and an invalid one is never let through.
 */
#ifndef JSON_CONSTRAINT_H
#define JSON_CONSTRAINT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "common/status.h"

#define JSON_CONSTRAINT_MOST_SCHEMA_BYTES 65536u
#define JSON_CONSTRAINT_MOST_TOOLS_BYTES 1048576u
#define JSON_CONSTRAINT_MOST_SCHEMA_DEPTH \
	32u /* objects and arrays of the schema's text */
#define JSON_CONSTRAINT_MOST_PARTS \
	4096u /* schemas in the schema; names and enum values together */
#define JSON_CONSTRAINT_MOST_PROPERTIES 256u /* of one object */
#define JSON_CONSTRAINT_MOST_PLACES \
	64u /* alternatives open at one place, and places of a walk */
#define JSON_CONSTRAINT_MOST_DEPTH 64u /* of an answer */
#define JSON_CONSTRAINT_MOST_SPACES 128u /* one after the other */
#define JSON_CONSTRAINT_MOST_DIGITS 64u
#define JSON_CONSTRAINT_MOST_EXPONENT_DIGITS 2u
#define JSON_CONSTRAINT_REFUSED_WORD_BYTES 64u

struct json_constraint;
struct json_walk;
struct model_call_markup;

struct json_calls {
	const char *tools; /* Chat's array, JSON */
	size_t byte_count;
	const char *
		name; /* the one tool to call, its name as a JSON string; NULL: any of them */
	size_t name_byte_count;
	const struct model_call_markup
		*markup; /* read as long as the constraint is */
	bool is_single; /* one call, not one or more */
	bool is_optional; /* text as it is may come before the calls, or alone */
	bool is_reference; /* the calls begin as the reference reads them alone: with their line feeds */
};

struct json_constraint_refusal {
	const char *code; /* schema_..., for the client; NULL: none */
	const char *message; /* what it says, for people */
	size_t word_begin,
		word_end; /* where the schema has the word, quotes included; equal: nowhere */
	char word[JSON_CONSTRAINT_REFUSED_WORD_BYTES]; /* the keyword, name or reference refused, cut to fit; or "" */
};

/* schema: length bytes of JSON; NULL: any object (json_object). STATUS_INVALID_ARGUMENT with refusal_out filled for a
 * schema refused, STATUS_OUT_OF_MEMORY. */
MUST_CHECK result_status
json_constraint_create(const char *schema, size_t length,
		       struct json_constraint **constraint_out,
		       struct json_constraint_refusal *refusal_out);
/* The same for calls; refusal_out's places are the tools' array's. */
MUST_CHECK result_status json_constraint_create_calls(
	const struct json_calls *calls, struct json_constraint **constraint_out,
	struct json_constraint_refusal *refusal_out);
void json_constraint_destroy(struct json_constraint *constraint);

/* A walk at the beginning of an answer; NULL when memory is short. */
struct json_walk *json_walk_create(const struct json_constraint *constraint);
void json_walk_destroy(struct json_walk *walk);
/* Both walks are of the same constraint. */
void json_walk_copy(struct json_walk *to, const struct json_walk *from);
void json_walk_restart(struct json_walk *walk);
MUST_CHECK bool json_walk_bytes(struct json_walk *walk, const void *bytes,
				size_t count);
/* Whether the bytes taken are a whole value: the answer may end here. */
MUST_CHECK bool json_walk_is_complete(const struct json_walk *walk);
/* What this walk's copies and bytes have cost since json_walk_create, a restart or not: the places, the values open
 * around them, and the schema's alternatives and texts that were looked at. */
uint64_t json_walk_work(const struct json_walk *walk);

#endif
