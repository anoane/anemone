/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * json_schema.c: a JSON schema read into the parts json_walk.c walks (json_constraint.h). A part is a schema's place in
 * the text, so a $ref is that place's part and a schema that holds itself ends: parts are read in the order they are
 * found, none inside another's reading. What the parts need of each other (the least nesting, the alternatives) is then
 * worked out over all of them until nothing changes.
 */
#include <stdlib.h>
#include <string.h>

#include "common/hooks.h"
#include "engine/runtime/constraint/json_constraint_internal.h"

#define LEAST_SCHEMA_BYTES 2u /* {}: what a part takes of the text at least */
#define CANONICAL_GROWTH \
	6u /* bytes json_write_canonical makes of one, at most: 1e15 */
#define MOST_REFERENCES 1024u /* each a search of the text */
#define MOST_REFERENCE_HOPS 32u /* a $ref to a $ref */
#define MOST_COUNT_DIGITS \
	9u /* of minItems and maxItems: a uint32_t holds them */
#define DECIMAL 10u
#define NO_DEPTH \
	(JSON_CONSTRAINT_MOST_DEPTH + 1u) /* of a value no answer can hold */

enum keyword {
	KEYWORD_TYPE,
	KEYWORD_PROPERTIES,
	KEYWORD_REQUIRED,
	KEYWORD_ADDITIONAL,
	KEYWORD_ITEMS,
	KEYWORD_LEAST_ITEMS,
	KEYWORD_MOST_ITEMS,
	KEYWORD_ENUM,
	KEYWORD_CONST,
	KEYWORD_ANY_OF,
	KEYWORD_REFERENCE,
	KEYWORDS_READ
};
/* After KEYWORDS_READ: those that say nothing about a value. */
static const char *const keyword_names[] = {
	"type",	       "properties", "required",    "additionalProperties",
	"items",       "minItems",   "maxItems",    "enum",
	"const",       "anyOf",	     "$ref",	    "$defs",
	"definitions", "title",	     "description", "default",
	"examples",    "deprecated", "readOnly",    "writeOnly",
	"$schema",     "$id",	     "$comment"
};
#define KEYWORD_COUNT (sizeof(keyword_names) / sizeof(keyword_names[0]))
#define OBJECT_KEYWORDS                                      \
	(1u << KEYWORD_PROPERTIES | 1u << KEYWORD_REQUIRED | \
	 1u << KEYWORD_ADDITIONAL)
#define ARRAY_KEYWORDS                                     \
	(1u << KEYWORD_ITEMS | 1u << KEYWORD_LEAST_ITEMS | \
	 1u << KEYWORD_MOST_ITEMS)

static const struct {
	const char *name;
	uint32_t types;
} type_names[] = { { "object", SCHEMA_OBJECT },	  { "array", SCHEMA_ARRAY },
		   { "string", SCHEMA_STRING },	  { "number", SCHEMA_NUMBER },
		   { "integer", SCHEMA_INTEGER }, { "boolean", SCHEMA_BOOLEAN },
		   { "null", SCHEMA_NULL } };

struct ordered_text {
	struct json_bytes bytes; /* first, for json_compare_bytes */
	struct schema_text text;
};

struct schema_reader {
	struct json_constraint *constraint;
	struct json_constraint_refusal *refusal;
	struct json_value whole;
	struct json_scratch scratch;
	struct json_writer bytes; /* the constraint's */
	struct ordered_text *ordered; /* text_capacity of them */
	uint32_t part_capacity, text_capacity, choice_capacity;
	uint32_t reference_count;
	uint32_t parts_read;
	bool is_lenient; /* a tool's that is not strict: what is not read is passed over */
};

/* Every refusal's code and what it says to people. */
static const struct {
	const char *code, *message;
} refusals[] = {
	{ "schema_bytes_limit",
	  "the schema has more bytes than this server reads" },
	{ "schema_not_json", "the schema is not JSON" },
	{ "schema_depth_limit",
	  "the schema nests deeper than this server reads" },
	{ "schema_parts_limit",
	  "the schema has more parts than this server reads" },
	{ "schema_properties_limit",
	  "an object of the schema has more properties than this server reads" },
	{ "schema_references_limit",
	  "a $ref of the schema leads through more references than this server follows" },
	{ "schema_alternatives_limit",
	  "the schema leaves more alternatives open at one place than this server follows" },
	{ "schema_reference_cycle",
	  "a $ref of the schema leads back to itself with no value between" },
	{ "schema_reference_unknown",
	  "a $ref of the schema names no place of the schema" },
	{ "schema_keyword_unsupported",
	  "the schema holds a keyword this server does not read" },
	{ "schema_keyword_value",
	  "a keyword of the schema has a value this server does not read" },
	{ "schema_keywords_together",
	  "the schema holds keywords this server does not read together" },
	{ "schema_unsatisfiable", "no value fits a part of the schema" },
	{ "schema_repeated_key", "an object of the schema holds a key twice" },
	{ "schema_not_a_schema",
	  "a part of the schema is neither an object nor true" },
	{ "tool_choice_unknown", "tool_choice names no tool of tools" },
	{ "tool_name_unsupported",
	  "a tool or parameter to be called has a name that needs an escape" },
	{ "tool_parameters_not_an_object",
	  "the parameters of a tool to be called are no object's schema" },
};

/* The first refusal stands; word: what of the schema it names, cut to fit. */
static bool refused(struct schema_reader *reader, const char *code,
		    struct json_value word)
{
	struct json_constraint_refusal *const refusal = reader->refusal;
	if (refusal->code != NULL)
		return false;
	refusal->code = code;
	for (size_t place = 0; place < sizeof(refusals) / sizeof(refusals[0]);
	     place++)
		refusal->message = strcmp(refusals[place].code, code) == 0 ?
					   refusals[place].message :
					   refusal->message;
	size_t first = word.begin, end = word.end;
	if (word.text != NULL && word.text[first] == '"') {
		refusal->word_begin = first;
		refusal->word_end = end;
		first++;
		end--;
	}
	const size_t most = sizeof(refusal->word) - 1u,
		     count = word.text == NULL	? 0 :
			     end - first < most ? end - first :
						  most;
	if (count != 0)
		memcpy(refusal->word, word.text + first, count);
	refusal->word[count] = '\0';
	return false;
}

static bool is_kind(struct json_value value, char first_byte)
{
	return value.text != NULL && value.text[value.begin] == first_byte;
}

static struct json_value member_named(struct schema_reader *reader,
				      struct json_value object,
				      const char *name)
{
	struct json_value key, value;
	for (size_t cursor = object.begin;
	     is_kind(object, '{') && json_next(object, &cursor, &key, &value);)
		if (json_string_is(&reader->scratch, key, name))
			return value;
	return (struct json_value){ 0 };
}

/* The place a reference names: # and a JSON pointer through objects (~0 for ~, ~1 for /). */
static bool reference_followed(struct schema_reader *reader,
			       struct json_value reference,
			       struct json_value *place_out)
{
	if (!is_kind(reference, '"'))
		return refused(reader, "schema_keyword_value", reference);
	if (++reader->reference_count > MOST_REFERENCES)
		return refused(reader, "schema_references_limit", reference);
	const size_t used_before = reader->scratch.used;
	const struct json_bytes pointer =
		json_unescape(&reader->scratch, reference);
	/* the name of one step behind the pointer, which it cannot outgrow */
	char *const name = reader->scratch.bytes + reader->scratch.used;
	bool is_found = !reader->scratch.is_short && pointer.count != 0 &&
			pointer.data[0] == '#' &&
			reader->scratch.capacity - reader->scratch.used >
				pointer.count;
	struct json_value place = reader->whole;
	for (size_t at = 1; is_found && at < pointer.count;) {
		size_t length = 0;
		is_found = pointer.data[at++] == '/' && is_kind(place, '{');
		while (is_found && at < pointer.count &&
		       pointer.data[at] != '/') {
			char byte = pointer.data[at++];
			if (byte == '~') {
				is_found = at < pointer.count &&
					   (pointer.data[at] == '0' ||
					    pointer.data[at] == '1');
				byte = is_found && pointer.data[at++] == '1' ?
					       '/' :
					       '~';
			}
			is_found = is_found && byte != '\0';
			name[length++] = byte;
		}
		name[length] = '\0';
		if (is_found) {
			const size_t used = reader->scratch.used;
			reader->scratch.used += length + 1u;
			place = member_named(reader, place, name);
			reader->scratch.used = used;
			is_found = place.text != NULL;
		}
	}
	reader->scratch.used = used_before;
	*place_out = place;
	return is_found ||
	       refused(reader, "schema_reference_unknown", reference);
}

static bool value_is_word(struct json_value value, const char *word)
{
	const size_t length = strlen(word);
	return value.text != NULL && value.end - value.begin == length &&
	       memcmp(value.text + value.begin, word, length) == 0;
}

/* Which keywords a schema has, with their values; a member that is no keyword is refused by its name, or passed over in
 * a lenient reading. */
static bool keywords_read(struct schema_reader *reader,
			  struct json_value schema,
			  struct json_value values_out[KEYWORDS_READ],
			  uint32_t *present_out)
{
	struct json_value key, value;
	*present_out = 0;
	memset(values_out, 0, KEYWORDS_READ * sizeof(*values_out));
	for (size_t cursor = schema.begin;
	     json_next(schema, &cursor, &key, &value);) {
		size_t keyword = 0;
		while (keyword < KEYWORD_COUNT &&
		       !json_string_is(&reader->scratch, key,
				       keyword_names[keyword]))
			keyword++;
		if (keyword == KEYWORD_COUNT && !reader->is_lenient)
			return refused(reader, "schema_keyword_unsupported",
				       key);
		if (keyword < KEYWORDS_READ) {
			values_out[keyword] = value;
			*present_out |= 1u << keyword;
		}
	}
	return true;
}

/* The part of a schema, behind its references; a new one is read later, in the parts' order. */
static bool part_of(struct schema_reader *reader, struct json_value schema,
		    uint32_t *part_out)
{
	struct json_constraint *const constraint = reader->constraint;
	for (uint32_t hops = 0; is_kind(schema, '{'); hops++) {
		const struct json_value reference =
			member_named(reader, schema, "$ref");
		if (reference.text == NULL)
			break;
		struct json_value values[KEYWORDS_READ];
		uint32_t present = 0;
		if (!keywords_read(reader, schema, values, &present))
			return false;
		if (present != 1u << KEYWORD_REFERENCE && !reader->is_lenient)
			return refused(reader, "schema_keywords_together",
				       reference);
		if (hops == MOST_REFERENCE_HOPS)
			return refused(reader, "schema_reference_cycle",
				       reference);
		if (!reference_followed(reader, reference, &schema))
			return false;
	}
	*part_out = SCHEMA_ANY;
	if (value_is_word(schema, "true"))
		return true;
	if (value_is_word(schema, "false"))
		return refused(reader, "schema_unsatisfiable", schema);
	if (!is_kind(schema, '{'))
		return refused(reader, "schema_not_a_schema", schema);
	for (uint32_t part = SCHEMA_ANY + 1u; part < constraint->part_count;
	     part++)
		if (constraint->parts[part].source.begin == schema.begin) {
			*part_out = part;
			return true;
		}
	if (constraint->part_count == reader->part_capacity)
		return refused(reader, "schema_parts_limit", schema);
	*part_out = constraint->part_count++;
	constraint->parts[*part_out] = (struct schema_part){ .source = schema };
	return true;
}

static struct json_bytes text_bytes(const struct json_constraint *constraint,
				    const struct schema_text *text)
{
	return (struct json_bytes){ constraint->bytes + text->first_byte,
				    text->byte_count };
}

static bool text_added(struct schema_reader *reader, struct json_value value,
		       uint32_t part)
{
	struct json_constraint *const constraint = reader->constraint;
	const size_t first = reader->bytes.length;
	if (constraint->text_count == reader->text_capacity)
		return refused(reader, "schema_parts_limit", value);
	json_write_canonical(&reader->bytes, &reader->scratch, value);
	if (reader->bytes.length > reader->bytes.capacity ||
	    reader->scratch.is_short)
		return refused(reader, "schema_bytes_limit", value);
	constraint->texts[constraint->text_count++] = (struct schema_text){
		.first_byte = (uint32_t)first,
		.byte_count = (uint32_t)(reader->bytes.length - first),
		.part = part
	};
	/* a number past a double's range is written Infinity */
	return !json_has_unquoted((struct json_value){ constraint->bytes, first,
						       reader->bytes.length },
				  "IN") ||
	       refused(reader, "schema_keyword_value", value);
}

/* The last text added, where first on lies one with the same bytes: that one's index, the added one taken back. */
static bool text_taken_back(struct schema_reader *reader, uint32_t first,
			    uint32_t *same_out)
{
	struct json_constraint *const constraint = reader->constraint;
	const uint32_t last = constraint->text_count - 1u;
	const struct json_bytes added =
		text_bytes(constraint, &constraint->texts[last]);
	for (uint32_t text = first; text < last; text++) {
		const struct json_bytes other =
			text_bytes(constraint, &constraint->texts[text]);
		if (json_compare_bytes(&added, &other) == 0) {
			reader->bytes.length =
				constraint->texts[last].first_byte;
			constraint->text_count = last;
			*same_out = text;
			return true;
		}
	}
	return false;
}

static void texts_ordered(struct schema_reader *reader, uint32_t first)
{
	struct json_constraint *const constraint = reader->constraint;
	const uint32_t count = constraint->text_count - first;
	for (uint32_t index = 0; index < count; index++) {
		const struct schema_text text =
			constraint->texts[first + index];
		reader->ordered[index] =
			(struct ordered_text){ text_bytes(constraint, &text),
					       text };
	}
	qsort(reader->ordered, count, sizeof(*reader->ordered),
	      json_compare_bytes);
	for (uint32_t index = 0; index < count; index++)
		constraint->texts[first + index] = reader->ordered[index].text;
}

static bool types_read(struct schema_reader *reader, struct json_value value,
		       uint32_t *types_out)
{
	const size_t count = sizeof(type_names) / sizeof(type_names[0]);
	const bool is_list = is_kind(value, '[');
	struct json_value name = value;
	size_t cursor = value.begin;
	*types_out = 0;
	while (!is_list || json_next(value, &cursor, NULL, &name)) {
		size_t type = 0;
		while (type < count && !(is_kind(name, '"') &&
					 json_string_is(&reader->scratch, name,
							type_names[type].name)))
			type++;
		if (type == count)
			return refused(reader, "schema_keyword_value", name);
		*types_out |= type_names[type].types;
		if (!is_list)
			break;
	}
	return *types_out != 0 ||
	       refused(reader, "schema_keyword_value", value);
}

static uint32_t type_of_value(struct json_value value)
{
	static const char fraction[] = ".eEIN";
	switch (value.text[value.begin]) {
	case '{':
		return SCHEMA_OBJECT;
	case '[':
		return SCHEMA_ARRAY;
	case '"':
		return SCHEMA_STRING;
	case 't':
	case 'f':
		return SCHEMA_BOOLEAN;
	case 'n':
		return SCHEMA_NULL;
	default:
		for (size_t at = value.begin; at < value.end; at++)
			if (strchr(fraction, value.text[at]) != NULL)
				return SCHEMA_NUMBER;
		return SCHEMA_NUMBER | SCHEMA_INTEGER;
	}
}

static bool values_read(struct schema_reader *reader, struct schema_part *part,
			const struct json_value values[KEYWORDS_READ])
{
	struct json_constraint *const constraint = reader->constraint;
	const struct json_value list = values[KEYWORD_ENUM];
	struct json_value value = values[KEYWORD_CONST];
	const bool is_list = list.text != NULL;
	if (is_list && (value.text != NULL || !is_kind(list, '[')))
		return refused(reader, "schema_keyword_value", list);
	part->has_values = true;
	part->first_value = constraint->text_count;
	size_t cursor = list.begin;
	while (!is_list || json_next(list, &cursor, NULL, &value)) {
		if (json_has_unquoted(value, "IN"))
			return refused(reader, "schema_keyword_value", value);
		if ((type_of_value(value) & part->types) != 0 &&
		    !text_added(reader, value, SCHEMA_NONE))
			return false;
		if (!is_list)
			break;
	}
	part->value_count = constraint->text_count - part->first_value;
	texts_ordered(reader, part->first_value);
	part->lists_names = true;
	for (uint32_t index = 0; index < part->value_count; index++) {
		const struct json_bytes text = text_bytes(
			constraint,
			&constraint->texts[part->first_value + index]);
		part->lists_names = part->lists_names && text.data[0] == '"' &&
				    memchr(text.data, '\\', text.count) == NULL;
	}
	return part->value_count != 0 ||
	       refused(reader, "schema_unsatisfiable", list);
}

static bool choices_read(struct schema_reader *reader, struct schema_part *part,
			 struct json_value list)
{
	struct json_constraint *const constraint = reader->constraint;
	struct json_value choice;
	if (!is_kind(list, '['))
		return refused(reader, "schema_keyword_value", list);
	part->first_choice = constraint->choice_count;
	for (size_t cursor = list.begin;
	     json_next(list, &cursor, NULL, &choice);) {
		if (constraint->choice_count == reader->choice_capacity)
			return refused(reader, "schema_parts_limit", choice);
		if (!part_of(reader, choice,
			     &constraint->choices[constraint->choice_count]))
			return false;
		constraint->choice_count++;
	}
	part->choice_count = constraint->choice_count - part->first_choice;
	return part->choice_count != 0 ||
	       refused(reader, "schema_unsatisfiable", list);
}

/* The names of required: those properties does not have first added as keys of any other's kind, then, the names in
 * their order, each one's bit. */
static bool required_read(struct schema_reader *reader,
			  struct schema_part *part, struct json_value names)
{
	struct json_constraint *const constraint = reader->constraint;
	struct json_value name;
	uint32_t same = 0;
	if (names.text != NULL && !is_kind(names, '['))
		return refused(reader, "schema_keyword_value", names);
	for (size_t cursor = names.begin;
	     names.text != NULL && json_next(names, &cursor, NULL, &name);) {
		if (!is_kind(name, '"'))
			return refused(reader, "schema_keyword_value", name);
		if (!text_added(reader, name, part->additional))
			return false;
		if (!text_taken_back(reader, part->first_property, &same) &&
		    part->additional == SCHEMA_NONE)
			return refused(reader, "schema_unsatisfiable", name);
	}
	part->property_count = constraint->text_count - part->first_property;
	if (part->property_count > JSON_CONSTRAINT_MOST_PROPERTIES)
		return refused(reader, "schema_properties_limit", names);
	texts_ordered(reader, part->first_property);
	for (size_t cursor = names.begin;
	     names.text != NULL && json_next(names, &cursor, NULL, &name);) {
		if (!text_added(reader, name, SCHEMA_NONE))
			return false;
		if (!text_taken_back(reader, part->first_property, &same))
			return refused(reader, "schema_unsatisfiable", name);
		same -= part->first_property;
		part->required[same / PROPERTY_WORD_BITS] |=
			1ull << same % PROPERTY_WORD_BITS;
	}
	return true;
}

static bool object_read(struct schema_reader *reader, struct schema_part *part,
			const struct json_value values[KEYWORDS_READ])
{
	const struct json_value properties = values[KEYWORD_PROPERTIES],
				additional = values[KEYWORD_ADDITIONAL];
	struct json_value name, schema;
	part->first_property = reader->constraint->text_count;
	if (properties.text != NULL && !is_kind(properties, '{'))
		return refused(reader, "schema_keyword_value", properties);
	for (size_t cursor = properties.begin;
	     properties.text != NULL &&
	     json_next(properties, &cursor, &name, &schema);) {
		uint32_t child = 0;
		if (!part_of(reader, schema, &child) ||
		    !text_added(reader, name, child))
			return false;
	}
	part->additional = SCHEMA_ANY;
	if (value_is_word(additional, "false"))
		part->additional = SCHEMA_NONE;
	else if (additional.text != NULL &&
		 !part_of(reader, additional, &part->additional))
		return false;
	return required_read(reader, part, values[KEYWORD_REQUIRED]);
}

static bool count_read(struct schema_reader *reader, struct json_value value,
		       uint32_t *count_io)
{
	uint32_t count = 0;
	if (value.text == NULL)
		return true;
	if (value.end - value.begin > MOST_COUNT_DIGITS)
		return refused(reader, "schema_keyword_value", value);
	for (size_t at = value.begin; at < value.end; at++) {
		if (value.text[at] < '0' || value.text[at] > '9')
			return refused(reader, "schema_keyword_value", value);
		count = count * DECIMAL + (uint32_t)(value.text[at] - '0');
	}
	*count_io = count;
	return true;
}

static bool array_read(struct schema_reader *reader, struct schema_part *part,
		       const struct json_value values[KEYWORDS_READ])
{
	const struct json_value items = values[KEYWORD_ITEMS];
	part->items = SCHEMA_ANY;
	part->most_items = UINT32_MAX;
	if (!count_read(reader, values[KEYWORD_LEAST_ITEMS],
			&part->least_items) ||
	    !count_read(reader, values[KEYWORD_MOST_ITEMS], &part->most_items))
		return false;
	if (part->least_items > part->most_items)
		return refused(reader, "schema_unsatisfiable",
			       values[KEYWORD_MOST_ITEMS]);
	return items.text == NULL || part_of(reader, items, &part->items);
}

static bool part_read(struct schema_reader *reader, struct schema_part *part)
{
	struct json_value values[KEYWORDS_READ];
	uint32_t present = 0;
	if (!keywords_read(reader, part->source, values, &present))
		return false;
	const uint32_t type = 1u << KEYWORD_TYPE,
		       listed = 1u << KEYWORD_ENUM | 1u << KEYWORD_CONST,
		       choices = 1u << KEYWORD_ANY_OF;
	if (((present & choices) != 0 && present != choices) ||
	    ((present & listed) != 0 && (present & ~(listed | type)) != 0)) {
		if (!reader->is_lenient)
			return refused(reader, "schema_keywords_together",
				       part->source);
		present &= ~choices;
	}
	if ((present & choices) != 0)
		return choices_read(reader, part, values[KEYWORD_ANY_OF]);
	/* with no type named, an object's keywords make it an object's, an array's an array's */
	part->types = (present & (OBJECT_KEYWORDS | ARRAY_KEYWORDS)) == 0 ?
			      SCHEMA_EVERY_TYPE :
			      ((present & OBJECT_KEYWORDS) != 0 ?
				       SCHEMA_OBJECT :
				       0u) |
				      ((present & ARRAY_KEYWORDS) != 0 ?
					       SCHEMA_ARRAY :
					       0u);
	if ((present & type) != 0 &&
	    !types_read(reader, values[KEYWORD_TYPE], &part->types))
		return false;
	if ((present & listed) != 0)
		return values_read(reader, part, values);
	part->takes_text = (part->types & SCHEMA_STRING) != 0;
	return object_read(reader, part, values) &&
	       array_read(reader, part, values);
}

static uint32_t smaller(uint32_t first, uint32_t second)
{
	return first < second ? first : second;
}

/* The arrays and objects that the part's least nested array opens, itself one of them. */
static uint32_t array_depth_of(const struct json_constraint *constraint,
			       const struct schema_part *part)
{
	if ((part->types & SCHEMA_ARRAY) == 0)
		return NO_DEPTH;
	return part->least_items == 0 ?
		       1u :
		       smaller(constraint->parts[part->items].least_depth + 1u,
			       NO_DEPTH);
}

static uint32_t object_depth_of(const struct json_constraint *constraint,
				const struct schema_part *part)
{
	uint32_t deepest = 0;
	if ((part->types & SCHEMA_OBJECT) == 0)
		return NO_DEPTH;
	for (uint32_t index = 0; index < part->property_count; index++) {
		const uint32_t value =
			constraint->texts[part->first_property + index].part;
		if ((part->required[index / PROPERTY_WORD_BITS] >>
			     index % PROPERTY_WORD_BITS &
		     1u) != 0 &&
		    constraint->parts[value].least_depth > deepest)
			deepest = constraint->parts[value].least_depth;
	}
	return smaller(deepest + 1u, NO_DEPTH);
}

/* From the part's own array_depth and object_depth. */
static uint32_t least_depth_of(const struct json_constraint *constraint,
			       const struct schema_part *part)
{
	uint32_t least = NO_DEPTH;
	if (part->choice_count != 0) {
		for (uint32_t index = 0; index < part->choice_count; index++)
			least = smaller(
				least,
				constraint
					->parts[constraint->choices
							[part->first_choice +
							 index]]
					.least_depth);
		return least;
	}
	if (part->has_values ||
	    (part->types & ~(uint32_t)(SCHEMA_OBJECT | SCHEMA_ARRAY)) != 0)
		return 0;
	return smaller(part->array_depth, part->object_depth);
}

/* anyOf's alternatives once each of its choices' are known; false while one is not, or past the limits. */
static bool alternatives_known(const struct json_constraint *constraint,
			       struct schema_part *part)
{
	uint32_t alternatives = part->choice_count == 0 ? 1u : 0u, depth = 0;
	for (uint32_t index = 0; index < part->choice_count; index++) {
		const struct schema_part *const choice =
			&constraint
				 ->parts[constraint->choices[part->first_choice +
							     index]];
		if (choice->alternatives == 0)
			return false;
		alternatives += choice->alternatives;
		depth = choice->choice_depth + 1u > depth ?
				choice->choice_depth + 1u :
				depth;
		if (alternatives > JSON_CONSTRAINT_MOST_PLACES ||
		    depth > JSON_CONSTRAINT_MOST_CHOICE_DEPTH)
			return false;
	}
	part->alternatives = alternatives;
	part->choice_depth = depth;
	return true;
}

static bool parts_related(struct schema_reader *reader)
{
	struct json_constraint *const constraint = reader->constraint;
	bool is_changed = true;
	for (uint32_t part = 0; part < constraint->part_count; part++)
		constraint->parts[part].least_depth = NO_DEPTH;
	while (is_changed) {
		is_changed = false;
		for (uint32_t index = 0; index < constraint->part_count;
		     index++) {
			struct schema_part *const part =
				&constraint->parts[index];
			part->array_depth = array_depth_of(constraint, part);
			part->object_depth = object_depth_of(constraint, part);
			const uint32_t least = least_depth_of(constraint, part);
			is_changed = is_changed || least != part->least_depth ||
				     (part->alternatives == 0 &&
				      alternatives_known(constraint, part));
			part->least_depth = least;
			for (uint32_t choice = 0; choice < part->choice_count;
			     choice++) {
				const bool takes_text =
					constraint
						->parts[constraint->choices
								[part->first_choice +
								 choice]]
						.takes_text;
				is_changed = is_changed ||
					     (takes_text && !part->takes_text);
				part->takes_text = part->takes_text ||
						   takes_text;
			}
		}
	}
	for (uint32_t index = 0; index < constraint->part_count; index++) {
		const struct schema_part *const part =
			&constraint->parts[index];
		bool is_waiting = false;
		for (uint32_t choice = 0;
		     part->alternatives == 0 && choice < part->choice_count;
		     choice++)
			is_waiting =
				is_waiting ||
				constraint->parts[constraint->choices
							  [part->first_choice +
							   choice]]
						.alternatives == 0;
		/* its choices' numbers known and yet none of its own: past a limit; else it waits for itself */
		if (part->alternatives == 0 && !is_waiting)
			return refused(reader, "schema_alternatives_limit",
				       part->source);
	}
	for (uint32_t index = 0; index < constraint->part_count; index++)
		if (constraint->parts[index].alternatives == 0)
			return refused(reader, "schema_reference_cycle",
				       constraint->parts[index].source);
	return constraint->parts[constraint->root].least_depth != NO_DEPTH ||
	       refused(reader, "schema_unsatisfiable", reader->whole);
}

static bool nests_too_deep(struct json_value value)
{
	uint32_t depth = 0;
	bool is_quoted = false;
	for (size_t at = value.begin; at < value.end; at++) {
		const char byte = value.text[at];
		if (is_quoted && byte == '\\')
			at++;
		else if (byte == '"')
			is_quoted = !is_quoted;
		else if (!is_quoted && (byte == '{' || byte == '['))
			depth++;
		else if (!is_quoted && (byte == '}' || byte == ']'))
			depth--;
		if (depth > JSON_CONSTRAINT_MOST_SCHEMA_DEPTH)
			return true;
	}
	return false;
}

static void words_added(struct json_constraint *constraint,
			struct json_writer *bytes)
{
	static const char *const words[WORD_COUNT] = { "false", "null",
						       "true" };
	for (uint32_t word = 0; word < WORD_COUNT; word++) {
		const size_t length = strlen(words[word]);
		constraint->texts[constraint->text_count++] =
			(struct schema_text){ (uint32_t)bytes->length,
					      (uint32_t)length, SCHEMA_NONE };
		json_write_bytes(bytes, words[word], length);
	}
}

static bool parts_read(struct schema_reader *reader)
{
	struct json_constraint *const constraint = reader->constraint;
	for (; reader->parts_read < constraint->part_count;
	     reader->parts_read++)
		if (!part_read(reader, &constraint->parts[reader->parts_read]))
			return false;
	return true;
}

/* The parts of a tool's parameters, a schema of its own that its references stay in. */
static bool parameters_read(struct schema_reader *reader,
			    struct json_value function, uint32_t *part_out)
{
	struct json_constraint *const constraint = reader->constraint;
	reader->whole = member_named(reader, function, "parameters");
	reader->is_lenient = !value_is_word(
		member_named(reader, function, "strict"), "true");
	*part_out = SCHEMA_ANY;
	if (reader->whole.text != NULL &&
	    (!part_of(reader, reader->whole, part_out) || !parts_read(reader)))
		return false;
	const struct schema_part *const part = &constraint->parts[*part_out];
	if ((part->types & SCHEMA_OBJECT) == 0 || part->has_values)
		return refused(reader, "tool_parameters_not_an_object",
			       reader->whole);
	for (uint32_t index = 0; index < part->property_count; index++) {
		const struct json_bytes name = text_bytes(
			constraint,
			&constraint->texts[part->first_property + index]);
		if (memchr(name.data, '\\', name.count) != NULL)
			return refused(reader, "tool_name_unsupported",
				       reader->whole);
	}
	return true;
}

/* The next function with a name of a tools' array. */
static bool tool_next(struct schema_reader *reader, struct json_value tools,
		      size_t *cursor, struct json_value *function_out,
		      struct json_value *name_out)
{
	struct json_value tool;
	while (is_kind(tools, '[') && json_next(tools, cursor, NULL, &tool)) {
		*function_out = member_named(reader, tool, "function");
		*name_out = member_named(reader, *function_out, "name");
		if (is_kind(*name_out, '"'))
			return true;
	}
	return false;
}

/* The names that may be called, in their order: the chosen one, or every tool's. */
static bool names_read(struct schema_reader *reader, struct json_value tools,
		       struct json_value chosen)
{
	struct json_constraint *const constraint = reader->constraint;
	struct json_value function, name;
	uint32_t same = 0;
	constraint->first_call = constraint->text_count;
	if (chosen.text != NULL && !text_added(reader, chosen, SCHEMA_NONE))
		return false;
	for (size_t cursor = tools.begin;
	     chosen.text == NULL &&
	     tool_next(reader, tools, &cursor, &function, &name);) {
		if (!text_added(reader, name, SCHEMA_NONE))
			return false;
		(void)text_taken_back(reader, constraint->first_call, &same);
	}
	constraint->call_count =
		constraint->text_count - constraint->first_call;
	texts_ordered(reader, constraint->first_call);
	return true;
}

/* The tools that may be called, the first of a name given twice. */
static bool calls_read(struct schema_reader *reader,
		       const struct json_calls *calls)
{
	struct json_constraint *const constraint = reader->constraint;
	const struct json_value tools = reader->whole,
				chosen = { calls->name, 0,
					   calls->name_byte_count };
	struct json_value function, name;
	constraint->markup = calls->markup;
	constraint->is_single = calls->is_single;
	constraint->is_optional = calls->is_optional;
	constraint->is_reference = calls->is_reference;
	if (!names_read(reader, tools, chosen))
		return false;
	for (size_t cursor = tools.begin;
	     tool_next(reader, tools, &cursor, &function, &name);) {
		uint32_t call = 0;
		if (!text_added(reader, name, SCHEMA_NONE))
			return false;
		if (!text_taken_back(reader, constraint->first_call, &call)) {
			reader->bytes.length =
				constraint->texts[--constraint->text_count]
					.first_byte;
			continue; /* not the chosen one */
		}
		struct schema_text *const text = &constraint->texts[call];
		if (call >= constraint->first_call + constraint->call_count ||
		    text->part != SCHEMA_NONE)
			continue; /* another tool's parameter, or a name read before */
		if (memchr(constraint->bytes + text->first_byte, '\\',
			   text->byte_count) != NULL)
			return refused(reader, "tool_name_unsupported", name);
		if (!parameters_read(reader, function, &text->part))
			return false;
	}
	if (constraint->call_count == 0 ||
	    constraint->texts[constraint->first_call].part == SCHEMA_NONE) {
		(void)refused(reader, "tool_choice_unknown", chosen);
		reader->refusal->word_begin = reader->refusal->word_end = 0;
		return false;
	}
	if (!parts_related(reader))
		return false;
	/* a call opens its arguments as an object: their object form has to fit, not another type of theirs */
	for (uint32_t call = 0; call < constraint->call_count; call++)
		if (constraint
			    ->parts[constraint
					    ->texts[constraint->first_call + call]
					    .part]
			    .object_depth > JSON_CONSTRAINT_MOST_DEPTH)
			return refused(reader, "schema_unsatisfiable",
				       (struct json_value){ 0 });
	return true;
}

static bool schema_read(struct schema_reader *reader,
			const struct json_calls *calls)
{
	struct json_constraint *const constraint = reader->constraint;
	const struct json_value none = { 0 };
	words_added(constraint, &reader->bytes);
	constraint->parts[SCHEMA_ANY] =
		(struct schema_part){ .types = SCHEMA_EVERY_TYPE,
				      .most_items = UINT32_MAX,
				      .takes_text = true };
	constraint->part_count = reader->parts_read = SCHEMA_ANY + 1u;
	if (reader->whole.text == NULL) { /* any object */
		constraint->root = constraint->part_count++;
		constraint->parts[constraint->root] =
			(struct schema_part){ .types = SCHEMA_OBJECT };
		return parts_related(reader);
	}
	const bool has_repeated_key =
		json_has_repeated_key(&reader->scratch, reader->whole);
	if (has_repeated_key || reader->scratch.is_short)
		return refused(reader, "schema_repeated_key", none);
	if (calls != NULL)
		return calls_read(reader, calls);
	return part_of(reader, reader->whole, &constraint->root) &&
	       parts_read(reader) && parts_related(reader);
}

void json_constraint_destroy(struct json_constraint *constraint)
{
	if (constraint == NULL)
		return;
	free(constraint->parts);
	free(constraint->texts);
	free(constraint->choices);
	free(constraint->bytes);
	free(constraint);
}

/* calls: the schema is their tools; NULL: an answer's own. */
MUST_CHECK static result_status
constraint_created(const char *schema, size_t length,
		   const struct json_calls *calls,
		   struct json_constraint **constraint_out,
		   struct json_constraint_refusal *refusal_out)
{
	struct schema_reader reader = { .refusal = refusal_out };
	const size_t name_bytes = calls == NULL ? 0 : calls->name_byte_count;
	*constraint_out = NULL;
	*refusal_out = (struct json_constraint_refusal){ 0 };
	length = schema == NULL ? 0 : length;
	if (length + name_bytes > (calls == NULL ?
					   JSON_CONSTRAINT_MOST_SCHEMA_BYTES :
					   JSON_CONSTRAINT_MOST_TOOLS_BYTES)) {
		(void)refused(&reader, "schema_bytes_limit", reader.whole);
		return STATUS_INVALID_ARGUMENT;
	}
	if (schema != NULL &&
	    json_read_document(schema, length, &reader.whole) !=
		    JSON_DOCUMENT_VALID) {
		reader.whole.text = NULL;
		(void)refused(&reader, "schema_not_json", reader.whole);
		return STATUS_INVALID_ARGUMENT;
	}
	if (schema != NULL && nests_too_deep(reader.whole)) {
		(void)refused(&reader, "schema_depth_limit",
			      (struct json_value){ 0 });
		return STATUS_INVALID_ARGUMENT;
	}
	const size_t found = length / LEAST_SCHEMA_BYTES + WORD_COUNT + 1u;
	reader.part_capacity = reader.text_capacity = reader.choice_capacity =
		found < JSON_CONSTRAINT_MOST_PARTS ? (uint32_t)found :
						     JSON_CONSTRAINT_MOST_PARTS;
	reader.bytes.capacity =
		(length + name_bytes + sizeof("falsenulltrue")) *
		CANONICAL_GROWTH;
	/* json_has_repeated_key's sixteen bytes a key, each of which takes four of the text */
	reader.scratch.capacity = reader.bytes.capacity;
	struct json_constraint *const constraint =
		FAULT_POINT(json_constraint_memory) ?
			NULL :
			calloc(1, sizeof(*constraint));
	if (constraint == NULL)
		return STATUS_OUT_OF_MEMORY;
	constraint->parts =
		calloc(reader.part_capacity, sizeof(*constraint->parts));
	constraint->texts =
		calloc(reader.text_capacity, sizeof(*constraint->texts));
	constraint->choices =
		calloc(reader.choice_capacity, sizeof(*constraint->choices));
	constraint->bytes = malloc(reader.bytes.capacity);
	reader.constraint = constraint;
	reader.bytes.bytes = constraint->bytes;
	reader.scratch.bytes = malloc(reader.scratch.capacity);
	reader.ordered = calloc(reader.text_capacity, sizeof(*reader.ordered));
	result_status status = constraint->parts == NULL ||
					       constraint->texts == NULL ||
					       constraint->choices == NULL ||
					       constraint->bytes == NULL ||
					       reader.scratch.bytes == NULL ||
					       reader.ordered == NULL ?
				       STATUS_OUT_OF_MEMORY :
				       STATUS_OK;
	if (status == STATUS_OK && !schema_read(&reader, calls))
		status = STATUS_INVALID_ARGUMENT;
	free(reader.scratch.bytes);
	free(reader.ordered);
	if (status != STATUS_OK) {
		json_constraint_destroy(constraint);
		return status;
	}
	char *const bytes = realloc(constraint->bytes, reader.bytes.length);
	constraint->bytes = bytes != NULL ? bytes : constraint->bytes;
	/* the text the parts were read from is the caller's */
	for (uint32_t part = 0; part < constraint->part_count; part++)
		constraint->parts[part].source = (struct json_value){ 0 };
	*constraint_out = constraint;
	return STATUS_OK;
}

result_status
json_constraint_create(const char *schema, size_t length,
		       struct json_constraint **constraint_out,
		       struct json_constraint_refusal *refusal_out)
{
	return constraint_created(schema, length, NULL, constraint_out,
				  refusal_out);
}

result_status
json_constraint_create_calls(const struct json_calls *calls,
			     struct json_constraint **constraint_out,
			     struct json_constraint_refusal *refusal_out)
{
	return constraint_created(calls->tools, calls->byte_count, calls,
				  constraint_out, refusal_out);
}
