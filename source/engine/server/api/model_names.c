/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* model_names.c: the text of the aliases, checked and read in place (model_names.h). */
#include "model_names.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "common/utf8.h"
#include "server_messages.h"

#define SEPARATOR ","
#define DELETE_BYTE 0x7F
#define CONTROLS_LEAD \
	0xC2 /* U+0080 to U+009F: this byte, then one below 0xA0 */
#define CONTROLS_END 0xA0

_Static_assert(MODEL_ALIASES_MOST < MODEL_NAME_MESSAGES,
	       "an alias's number is no other name's");

struct json_bytes model_alias_next(const char **rest)
{
	const char *const name = *rest;
	if (name == NULL)
		return (struct json_bytes){ NULL, 0 };
	const size_t count = strcspn(name, SEPARATOR);
	*rest = name[count] == '\0' ? NULL : name + count + 1u;
	return (struct json_bytes){ name, count };
}

static bool is_same(struct json_bytes left, struct json_bytes right)
{
	return left.count == right.count &&
	       memcmp(left.data, right.data, left.count) == 0;
}

/* Whether the character at text, a whole one, is a control: U+0000 to U+001F and U+007F to U+009F. */
static bool is_control(const unsigned char *text)
{
	return text[0] < ' ' || text[0] == DELETE_BYTE ||
	       (text[0] == CONTROLS_LEAD && text[1] < CONTROLS_END);
}

/* Whether the bytes are UTF-8 without a control character. */
static bool is_printable(struct json_bytes name)
{
	const char *const text = name.data;
	bool is_valid = true;
	for (size_t position = 0; is_valid && position < name.count;) {
		const uint32_t sequence = tokenizer_utf8_sequence_bytes(
			text, position, name.count, &is_valid);
		is_valid = is_valid &&
			   !is_control((const unsigned char *)text + position);
		position += sequence;
	}
	return is_valid;
}

const char *model_aliases_fault(const char *aliases)
{
	uint32_t number = 0;
	for (const char *rest = aliases; rest != NULL;) {
		const struct json_bytes name = model_alias_next(&rest);
		const char *const text = name.data;
		if (name.count == 0)
			return "holds an empty name: single commas separate the names";
		if (name.count >= MODEL_NAME_CAPACITY)
			return "holds a name of more than 63 bytes";
		if (text[0] == ' ' || text[name.count - 1u] == ' ')
			return "holds a name that begins or ends with a space";
		if (!is_printable(name))
			return "holds a name that is no UTF-8 text or has a control character";
		if (++number > MODEL_ALIASES_MOST)
			return "holds more than 32 names";
		for (const char *before = aliases; before != text;) {
			if (is_same(model_alias_next(&before), name))
				return "holds a name twice";
		}
	}
	return NULL;
}

uint32_t model_name_number(const char *own, const char *aliases,
			   struct json_bytes name)
{
	if (is_same((struct json_bytes){ own, strlen(own) }, name))
		return MODEL_NAME_OWN;
	uint32_t number = 0;
	for (const char *rest = aliases; rest != NULL;) {
		number++;
		if (is_same(model_alias_next(&rest), name))
			return number;
	}
	return MODEL_NAME_UNKNOWN;
}

void model_name_write(char output[static MODEL_NAME_CAPACITY], const char *own,
		      const char *aliases, uint32_t number)
{
	struct json_bytes name = { own, strlen(own) };
	if (number == MODEL_NAME_MESSAGES)
		name = (struct json_bytes){ MESSAGES_MODEL,
					    strlen(MESSAGES_MODEL) };
	uint32_t place = 0;
	for (const char *rest = aliases; rest != NULL;) {
		const struct json_bytes alias = model_alias_next(&rest);
		name = ++place == number ? alias : name;
	}
	(void)snprintf(output, MODEL_NAME_CAPACITY, "%.*s", (int)name.count,
		       (const char *)name.data);
}
