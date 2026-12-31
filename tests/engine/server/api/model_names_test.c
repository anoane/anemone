/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* model_names_test.c: the texts --model_alias takes and refuses, and a name's number and back (model_names.h). */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/server/api/model_names.h"
#include "engine/server/api/server_messages.h"

#define OWN_NAME "own-model"
#define LIST_BYTES 256u
#define SECOND_PLACE 2u
#define FOURTH_PLACE 4u
#define TWENTY_BYTES "aaaaaaaaaabbbbbbbbbb"
#define SIXTY_THREE_BYTES TWENTY_BYTES TWENTY_BYTES TWENTY_BYTES "ccc"

static int failures;

static void expect(bool condition, const char *label, const char *text)
{
	if (!condition) {
		(void)printf("FAILED: %s: '%s'\n", label, text);
		failures++;
	}
}

static uint32_t number_of(const char *aliases, const char *name)
{
	return model_name_number(OWN_NAME, aliases,
				 (struct json_bytes){ name, strlen(name) });
}

/* count names "n0,n1,..." */
static void list_write(char output[static LIST_BYTES], uint32_t count)
{
	size_t used = 0;
	for (uint32_t index = 0; index < count; index++)
		used += (size_t)snprintf(output + used, LIST_BYTES - used,
					 "%sn%u", index == 0 ? "" : ",", index);
}

static void lists(void)
{
	static const char *const taken[] = {
		"a",
		"a,b",
		"model 4,org/model:latest",
		"mod\xC3\xA8le,\xE6\xA8\xA1\xE5\x9E\x8B",
		"no\xC2\xA0"
		"break",
		SIXTY_THREE_BYTES,
		SIXTY_THREE_BYTES ",a",
		"ab,a,abc",
		OWN_NAME,
		"anemone"
	};
	static const struct {
		const char *text, *fault;
	} refused[] = { { "", "empty" },
			{ ",", "empty" },
			{ ",a", "empty" },
			{ "a,", "empty" },
			{ "a,,b", "empty" },
			{ " ", "space" },
			{ "a, b", "space" },
			{ "a ,b", "space" },
			{ SIXTY_THREE_BYTES "d", "63" },
			{ "a," SIXTY_THREE_BYTES "d", "63" },
			{ "a\tb", "control" },
			{ "a\r", "control" },
			{ "a\x7F", "control" },
			{ "a\xC2\x85", "control" },
			{ "\xC2\x80", "control" },
			{ "\xC2\x9F, a", "control" },
			{ "a\xFF", "UTF-8" },
			{ "\xC3", "UTF-8" },
			{ "\xC3,\xA8", "UTF-8" },
			{ "\xED\xA0\x80", "UTF-8" },
			{ "a,b,a", "twice" },
			{ "a,a", "twice" } };
	for (size_t index = 0; index < sizeof(taken) / sizeof(taken[0]);
	     index++)
		expect(model_aliases_fault(taken[index]) == NULL,
		       "a list of names is taken", taken[index]);
	for (size_t index = 0; index < sizeof(refused) / sizeof(refused[0]);
	     index++) {
		const char *const fault =
			model_aliases_fault(refused[index].text);
		expect(fault != NULL &&
			       strstr(fault, refused[index].fault) != NULL,
		       "a list with a fault is refused, and the fault named",
		       refused[index].text);
	}
	expect(model_aliases_fault(NULL) == NULL, "no list has no fault", "");
	char list[LIST_BYTES];
	list_write(list, MODEL_ALIASES_MOST);
	expect(model_aliases_fault(list) == NULL, "the most names", list);
	list_write(list, MODEL_ALIASES_MOST + 1u);
	expect(model_aliases_fault(list) != NULL, "a name too many", list);
}

static void numbers(void)
{
	static const char list[] = "first,second," OWN_NAME ",third";
	static const struct {
		const char *name;
		uint32_t number;
	} cases[] = { { OWN_NAME, MODEL_NAME_OWN },
		      { "first", 1u },
		      { "second", SECOND_PLACE },
		      { "third", FOURTH_PLACE },
		      { "firs", MODEL_NAME_UNKNOWN },
		      { "first,second", MODEL_NAME_UNKNOWN },
		      { "First", MODEL_NAME_UNKNOWN },
		      { "", MODEL_NAME_UNKNOWN },
		      { MESSAGES_MODEL, MODEL_NAME_UNKNOWN } };
	char text[MODEL_NAME_CAPACITY];
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		const uint32_t number = number_of(list, cases[index].name);
		expect(number == cases[index].number, "a name's number",
		       cases[index].name);
		if (number == MODEL_NAME_UNKNOWN)
			continue;
		model_name_write(text, OWN_NAME, list, number);
		expect(strcmp(text, cases[index].name) == 0,
		       "a number gives its name back", text);
	}
	expect(number_of(NULL, OWN_NAME) == MODEL_NAME_OWN &&
		       number_of(NULL, "first") == MODEL_NAME_UNKNOWN,
	       "without a list the model has its own name alone", "");
	model_name_write(text, OWN_NAME, list, MODEL_NAME_MESSAGES);
	expect(strcmp(text, MESSAGES_MODEL) == 0, "the messages' name", text);
	model_name_write(text, OWN_NAME, NULL, 1u);
	expect(strcmp(text, OWN_NAME) == 0,
	       "a number without a name gives the model's own", text);
	model_name_write(text, OWN_NAME, SIXTY_THREE_BYTES, 1u);
	expect(strcmp(text, SIXTY_THREE_BYTES) == 0,
	       "the longest name is whole", text);
}

int main(void)
{
	lists();
	numbers();
	(void)printf("model names: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
