/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * json_calls_test: answers held to tool calls (json_constraint_create_calls), in a markup of the test's own. A text of
 * the cases fits whole, is taken and unfinished, or has a byte refused; cut in two at every place it does the same.
 * Random walks find no place without a byte that goes on. Tools that cannot be called are refused by their code.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/runtime/constraint/json_constraint.h"
#include "models/model_prompt.h"

#define RANDOM_WALKS 200u
#define RANDOM_DRAWS 2000u
#define RANDOM_MULTIPLIER 6364136223846793005ull /* Knuth's MMIX */
#define RANDOM_INCREMENT 1442695040888963407ull
#define RANDOM_SHIFT 33u
#define BYTE_VALUES 256u
#define BYTE_CHANCE 7u /* a piece that does not fit gives way to a byte */

static const struct model_call_markup markup = {
	.texts = { [MODEL_CALLS_BEGIN] = "\n\n<#@calls>",
		   [MODEL_CALL_BEGIN] = "<#@call of=\"",
		   [MODEL_CALL_OPENED] = ">",
		   [MODEL_PARAMETER_BEGIN] = "<#@with name=\"",
		   [MODEL_STRING_OPENED] = " text>",
		   [MODEL_VALUE_OPENED] = " json>",
		   [MODEL_PARAMETER_END] = "</#@with>",
		   [MODEL_CALL_END] = "</#@call>",
		   [MODEL_CALLS_END] = "</#@calls>" },
	.marker = "#@"
};
/* The marker as a tolerant reader of the test's format takes it: "#", spaces, "@". */
#define TOLERANT_FIRST '#'
#define TOLERANT_LAST '@'
#define TOLERANT_BEGUN 1u
static uint32_t tolerant_marker_read(uint32_t state, uint32_t byte)
{
	if (state == TOLERANT_BEGUN && byte == TOLERANT_LAST)
		return MODEL_MARKER_WHOLE;
	if (state == TOLERANT_BEGUN && byte == ' ')
		return TOLERANT_BEGUN;
	return byte == TOLERANT_FIRST ? TOLERANT_BEGUN : 0;
}
static const struct model_call_markup tolerant_markup = {
	.texts = { [MODEL_CALLS_BEGIN] = "\n\n<#@calls>",
		   [MODEL_CALL_BEGIN] = "<#@call of=\"",
		   [MODEL_CALL_OPENED] = ">",
		   [MODEL_PARAMETER_BEGIN] = "<#@with name=\"",
		   [MODEL_STRING_OPENED] = " text>",
		   [MODEL_VALUE_OPENED] = " json>",
		   [MODEL_PARAMETER_END] = "</#@with>",
		   [MODEL_CALL_END] = "</#@call>",
		   [MODEL_CALLS_END] = "</#@calls>" },
	.marker = "#@",
	.marker_read = tolerant_marker_read
};
#define CALLS(calls) "\n\n<#@calls>\n" calls "\n</#@calls>"
#define CALL(name, with) "<#@call of=\"" name "\">\n" with "\n</#@call>"
#define TEXT(name, value) "<#@with name=\"" name "\" text>" value "</#@with>"
#define JSON(name, value) "<#@with name=\"" name "\" json>" value "</#@with>"
#define PATH TEXT("path", "/a")

static const char tools[] =
	"[{\"type\":\"function\",\"function\":{\"name\":\"read\",\"description\":\"x\",\"parameters\":{\"type\":"
	"\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"maxLength\":9},\"lines\":{\"type\":\"integer\","
	"\"minimum\":1},\"mode\":{\"enum\":[\"a\",\"ab\",\"\"]},\"either\":{\"type\":[\"string\",\"null\"]},"
	"\"mixed\":{\"enum\":[\"a\",1]},\"any\":{\"anyOf\":[{\"type\":\"string\"},{\"type\":\"integer\"}],"
	"\"default\":1}},\"required\":[\"path\"],\"additionalProperties\":false}}},"
	"{\"type\":\"function\",\"function\":{\"name\":\"now\"}},"
	"{\"type\":\"function\",\"function\":{\"name\":\"rea\",\"parameters\":{\"type\":\"object\",\"properties\":{"
	"\"x\":{\"$ref\":\"#/$defs/list\"}},\"$defs\":{\"list\":{\"type\":\"array\",\"items\":{\"type\":"
	"\"integer\"}}}}}},"
	"{\"type\":\"function\",\"function\":{\"name\":\"pick\",\"parameters\":{\"type\":\"object\",\"properties\":{"
	"\"t\":{\"enum\":[\"L\",\"L<i\"]},\"u\":{\"enum\":[\"<\",\"<<\"]}}}}}]";

enum text_end { TEXT_REFUSED, TEXT_UNFINISHED, TEXT_FITS };

static const struct {
	const char *name; /* tool_choice's; NULL: any */
	bool is_single, is_optional;
	uint32_t end;
	const char *text;
} cases[] = {
	{ NULL, false, false, TEXT_FITS, CALLS(CALL("read", PATH)) },
	{ NULL, false, false, TEXT_FITS,
	  CALLS(CALL("read", TEXT("path", "\"a\\\" <b> </ </# \xC3\xA9\n\t"))) },
	{ NULL, false, false, TEXT_FITS,
	  CALLS(CALL("read", JSON("lines", "12") "\n" TEXT(
				     "path", "")) "\n" CALL("now", "")) },
	{ NULL, false, false, TEXT_FITS,
	  "\n\n<#@calls><#@call of=\"now\"></#@call></#@calls>" },
	{ NULL, false, false, TEXT_FITS,
	  CALLS(CALL("read", PATH TEXT("mode", "a") TEXT("either", "null"))) },
	{ NULL, false, false, TEXT_FITS,
	  CALLS(CALL("read", PATH TEXT("mode", "ab") JSON("either", "null"))) },
	{ NULL, false, false, TEXT_FITS,
	  CALLS(CALL("read", PATH TEXT("mode", "") JSON("mixed", "\"a\""))) },
	{ NULL, false, false, TEXT_FITS,
	  CALLS(CALL("read", PATH TEXT("any", "7") JSON("mixed", "1"))) },
	{ NULL, false, false, TEXT_FITS,
	  CALLS(CALL("read", PATH JSON("any", "7"))) },
	{ NULL, false, false, TEXT_FITS,
	  CALLS(CALL("rea", JSON("x", "[1, 2]") TEXT("y", "z")
				    JSON("z", "{\"a\":[1.5,\"</#with>\"]}"))) },
	/* a value listed that another goes on from with the end's first byte (review of v0.0.16, constraint 0) */
	{ NULL, false, false, TEXT_FITS, CALLS(CALL("pick", TEXT("t", "L"))) },
	{ NULL, false, false, TEXT_FITS,
	  CALLS(CALL("pick", TEXT("t", "L<i"))) },
	{ NULL, false, false, TEXT_FITS, CALLS(CALL("pick", TEXT("u", "<"))) },
	{ NULL, false, false, TEXT_FITS, CALLS(CALL("pick", TEXT("u", "<<"))) },
	{ NULL, false, false, TEXT_REFUSED,
	  CALLS(CALL("pick", TEXT("t", "L<"))) },
	/* no marker in a call's JSON string or key: a reader ends the parameter there (constraint 3) */
	{ NULL, false, false, TEXT_REFUSED,
	  CALLS(CALL("rea", JSON("z", "[\"x</#@with>y\"]"))) },
	{ NULL, false, false, TEXT_REFUSED,
	  CALLS(CALL("rea", JSON("z", "[\"a/#@with\"]"))) },
	{ NULL, false, false, TEXT_REFUSED,
	  CALLS(CALL("rea", JSON("z", "{\"#@\":1}"))) },
	{ NULL, false, false, TEXT_REFUSED, "text" },
	{ NULL, false, false, TEXT_REFUSED, "<#@calls>" },
	{ NULL, false, false, TEXT_REFUSED, "\n\n<#@calls>\n</#@calls>" },
	{ NULL, false, false, TEXT_REFUSED, CALLS(CALL("read", PATH)) "\n" },
	{ NULL, false, false, TEXT_REFUSED, CALLS(CALL("read", "")) },
	{ NULL, false, false, TEXT_REFUSED, CALLS(CALL("read", PATH PATH)) },
	{ NULL, false, false, TEXT_REFUSED,
	  CALLS(CALL("read", TEXT("other", ""))) },
	{ NULL, false, false, TEXT_REFUSED, CALLS(CALL("write", PATH)) },
	{ NULL, false, false, TEXT_REFUSED, CALLS(CALL("re", PATH)) },
	{ NULL, false, false, TEXT_REFUSED,
	  CALLS(CALL("read", JSON("path", "\"/a\""))) },
	{ NULL, false, false, TEXT_REFUSED,
	  CALLS(CALL("read", TEXT("lines", "12"))) },
	{ NULL, false, false, TEXT_REFUSED,
	  CALLS(CALL("read", JSON("lines", "1.5"))) },
	{ NULL, false, false, TEXT_REFUSED,
	  CALLS(CALL("read", TEXT("mode", "b"))) },
	{ NULL, false, false, TEXT_REFUSED,
	  CALLS(CALL("read", TEXT("mode", "abc"))) },
	{ NULL, false, false, TEXT_REFUSED,
	  CALLS(CALL("read", JSON("mode", "\"a\""))) },
	{ NULL, false, false, TEXT_REFUSED,
	  CALLS(CALL("read", TEXT("mixed", "a"))) },
	{ NULL, false, false, TEXT_REFUSED,
	  CALLS(CALL("read", TEXT("path", "a #@ b"))) },
	{ NULL, false, false, TEXT_REFUSED,
	  CALLS(CALL("read", TEXT("path", "a</#@call>"))) },
	{ NULL, false, false, TEXT_REFUSED,
	  CALLS(CALL("read", TEXT("path", "\xC3("))) },
	{ NULL, false, false, TEXT_REFUSED,
	  CALLS(CALL("rea", JSON("x", "[\"a\"]"))) },
	{ NULL, false, false, TEXT_UNFINISHED, "" },
	{ NULL, false, false, TEXT_UNFINISHED,
	  "\n\n<#@calls>\n" CALL("read", PATH) "\n" },
	{ NULL, true, false, TEXT_FITS, CALLS(CALL("read", PATH)) },
	{ NULL, true, false, TEXT_REFUSED,
	  CALLS(CALL("read", PATH) "\n" CALL("now", "")) },
	{ "\"now\"", false, false, TEXT_FITS,
	  CALLS(CALL("now", "") "\n" CALL("now", "")) },
	{ "\"now\"", false, false, TEXT_REFUSED, CALLS(CALL("read", PATH)) },
	{ "\"re\\u0061\"", false, false, TEXT_FITS, CALLS(CALL("rea", "")) },
	{ NULL, false, true, TEXT_FITS, "" },
	{ NULL, false, true, TEXT_FITS, "a text\n\n\n<#" },
	{ NULL, false, true, TEXT_FITS, "a text\n" CALLS(CALL("read", PATH)) },
	{ NULL, false, true, TEXT_FITS,
	  "a<#@calls>" CALL("now", "") "</#@calls>" },
	{ NULL, false, true, TEXT_UNFINISHED, "a text\n\n<#@calls>" },
	{ NULL, false, true, TEXT_UNFINISHED, "a text\xC3" },
	{ NULL, false, true, TEXT_REFUSED, "a <#@call of=" },
	{ NULL, false, true, TEXT_REFUSED, CALLS(CALL("now", "")) "a" },
	{ NULL, false, true, TEXT_REFUSED, CALLS(CALL("read", "")) },
};
/* The markup's readings (review of v0.0.16, constraint 2): every spelling of the marker a tolerant reader takes is the
 * marker itself, in the text before optional calls and in a call's values; with the reference's rule alone the calls
 * begin with its line feeds. */
static const struct {
	bool is_optional, is_tolerant, is_reference;
	uint32_t end;
	const char *text;
} marker_cases[] = {
	{ true, true, false, TEXT_REFUSED,
	  "Sure.\n\n<# @calls>" CALL("now", "") "</#@calls>" },
	{ true, true, false, TEXT_REFUSED, "a # @ b" },
	{ true, true, false, TEXT_FITS, "a text\n" CALLS(CALL("read", PATH)) },
	{ false, true, false, TEXT_REFUSED,
	  CALLS(CALL("read", TEXT("path", "a # @ b"))) },
	{ false, true, false, TEXT_REFUSED,
	  CALLS(CALL("rea", JSON("z", "[\"# @\"]"))) },
	{ true, false, true, TEXT_REFUSED,
	  "a<#@calls>" CALL("now", "") "</#@calls>" },
	{ true, false, true, TEXT_FITS, "a" CALLS(CALL("now", "")) },
};

#define TOOL(members) "[{\"function\":{" members "}}]"
static const struct {
	const char *tools, *name, *code, *word;
} refused_tools[] = {
	{ "[]", NULL, "tool_choice_unknown", "" },
	{ tools, "\"write\"", "tool_choice_unknown", "write" },
	{ TOOL("\"name\":\"a\\\"b\""), NULL, "tool_name_unsupported",
	  "a\\\"b" },
	{ TOOL("\"name\":\"a\",\"parameters\":{\"properties\":{\"a\\\\b\":{}}}"),
	  NULL, "tool_name_unsupported", NULL },
	{ TOOL("\"name\":\"a\",\"parameters\":{\"type\":\"string\"}"), NULL,
	  "tool_parameters_not_an_object", NULL },
	{ TOOL("\"name\":\"a\",\"strict\":true,\"parameters\":{\"properties\":{\"b\":{\"type\":\"integer\","
	       "\"minimum\":1}}}"),
	  NULL, "schema_keyword_unsupported", "minimum" },
	{ TOOL("\"name\":\"a\",\"parameters\":{\"properties\":{\"b\":{\"$ref\":\"#\"}},\"required\":[\"b\"]}"),
	  NULL, "schema_unsatisfiable", NULL },
	/* the object form cannot fit, another type can: a call opens an object (review of v0.0.16, constraint 5) */
	{ TOOL("\"name\":\"t\",\"parameters\":{\"type\":[\"object\",\"string\"],\"properties\":{\"a\":{\"$ref\":"
	       "\"#/$defs/n\"}},\"required\":[\"a\"],\"$defs\":{\"n\":{\"type\":\"object\",\"properties\":{\"x\":"
	       "{\"$ref\":\"#/$defs/n\"}},\"required\":[\"x\"]}}}"),
	  NULL, "schema_unsatisfiable", NULL },
};

static int failures;

static void expect(bool condition, const char *text, const char *name)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: json calls: %s: %s\n", name,
			      text);
		failures++;
	}
}

static struct json_constraint *
constraint_of(const char *declared, const char *name, bool is_single,
	      bool is_optional, bool is_tolerant, bool is_reference,
	      struct json_constraint_refusal *refusal)
{
	struct json_constraint *constraint = NULL;
	const struct json_calls calls = {
		.tools = declared,
		.byte_count = strlen(declared),
		.name = name,
		.name_byte_count = name == NULL ? 0 : strlen(name),
		.markup = is_tolerant ? &tolerant_markup : &markup,
		.is_single = is_single,
		.is_optional = is_optional,
		.is_reference = is_reference
	};
	const result_status status =
		json_constraint_create_calls(&calls, &constraint, refusal);
	expect((status == STATUS_OK) == (constraint != NULL) &&
		       (status == STATUS_OK) == (refusal->code == NULL),
	       declared, "a constraint or a refusal");
	return constraint;
}

static uint32_t walk_end(const struct json_walk *walk, bool is_taken)
{
	return !is_taken		   ? TEXT_REFUSED :
	       json_walk_is_complete(walk) ? TEXT_FITS :
					     TEXT_UNFINISHED;
}

/* text's end on a constraint of the tools, wherever the text is cut */
static void text_checked(const char *name, bool is_single, bool is_optional,
			 bool is_tolerant, bool is_reference, uint32_t end,
			 const char *text)
{
	const size_t length = strlen(text);
	struct json_constraint_refusal refusal;
	struct json_constraint *const constraint =
		constraint_of(tools, name, is_single, is_optional, is_tolerant,
			      is_reference, &refusal);
	struct json_walk *const walk =
		constraint == NULL ? NULL : json_walk_create(constraint);
	expect(walk != NULL, text, "a walk");
	for (size_t cut = 0; walk != NULL && cut <= length; cut++) {
		json_walk_restart(walk);
		const bool is_taken =
			json_walk_bytes(walk, text, cut) &&
			json_walk_bytes(walk, text + cut, length - cut);
		expect(walk_end(walk, is_taken) == end, text,
		       "the text's end, wherever it is cut");
	}
	json_walk_destroy(walk);
	json_constraint_destroy(constraint);
}

static void test_texts(void)
{
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++)
		text_checked(cases[index].name, cases[index].is_single,
			     cases[index].is_optional, false, false,
			     cases[index].end, cases[index].text);
	for (size_t index = 0;
	     index < sizeof(marker_cases) / sizeof(marker_cases[0]); index++)
		text_checked(NULL, false, marker_cases[index].is_optional,
			     marker_cases[index].is_tolerant,
			     marker_cases[index].is_reference,
			     marker_cases[index].end, marker_cases[index].text);
}

/* One byte drawn that goes on from walk, which takes it; false: none does. */
static bool byte_drawn(struct json_walk *walk, struct json_walk *next,
		       uint32_t first, char *byte_out)
{
	for (uint32_t at = 0; at < BYTE_VALUES; at++) {
		*byte_out = (char)((first + at) % BYTE_VALUES);
		json_walk_copy(next, walk);
		if (json_walk_bytes(next, byte_out, 1)) {
			json_walk_copy(walk, next);
			return true;
		}
	}
	return false;
}

/* Pieces of the markup and of the tools drawn, and a byte where the one drawn does not fit. */
static void test_random(void)
{
	static const char *const pieces[] = { "\n\n<#@calls>",
					      "<#@call of=\"now\"",
					      "<#@call of=\"read\"",
					      ">",
					      "<#@with name=\"path\" text>",
					      "<#@with name=\"lines\" json>1",
					      "</#@with>",
					      "</#@call>",
					      "</#@calls>" };
	struct json_constraint_refusal refusal;
	struct json_constraint *const constraint = constraint_of(
		tools, NULL, false, false, false, false, &refusal);
	struct json_walk *const walk = constraint == NULL ?
					       NULL :
					       json_walk_create(constraint),
				*const next =
					constraint == NULL ?
						NULL :
						json_walk_create(constraint);
	uint64_t state = 1u;
	uint32_t ends = 0;
	expect(walk != NULL && next != NULL, "", "two walks");
	for (uint32_t run = 0;
	     run < RANDOM_WALKS && walk != NULL && next != NULL; run++) {
		bool has_byte = true;
		json_walk_restart(walk);
		for (uint32_t draw = 0; has_byte && draw < RANDOM_DRAWS &&
					!json_walk_is_complete(walk);
		     draw++) {
			state = state * RANDOM_MULTIPLIER + RANDOM_INCREMENT;
			const uint32_t drawn =
				(uint32_t)(state >> RANDOM_SHIFT);
			const char *const piece =
				pieces[drawn %
				       (sizeof(pieces) / sizeof(pieces[0]))];
			char byte = '\0';
			json_walk_copy(next, walk);
			if (json_walk_bytes(next, piece, strlen(piece)))
				json_walk_copy(walk, next);
			else if (drawn % BYTE_CHANCE == 0)
				has_byte = byte_drawn(
					walk, next, drawn % BYTE_VALUES, &byte);
		}
		ends += json_walk_is_complete(walk) ? 1u : 0u;
		expect(has_byte, "", "every place has a byte that goes on");
	}
	expect(ends != 0, "", "some of the random walks end");
	json_walk_destroy(walk);
	json_walk_destroy(next);
	json_constraint_destroy(constraint);
}

int main(void)
{
	test_texts();
	test_random();
	for (size_t index = 0;
	     index < sizeof(refused_tools) / sizeof(refused_tools[0]);
	     index++) {
		const char *const declared = refused_tools[index].tools,
				  *const code = refused_tools[index].code,
				  *const word = refused_tools[index].word;
		struct json_constraint_refusal refusal;
		struct json_constraint *const constraint =
			constraint_of(declared, refused_tools[index].name,
				      false, false, false, false, &refusal);
		expect(constraint == NULL && refusal.code != NULL &&
			       strcmp(refusal.code, code) == 0 &&
			       (word == NULL ||
				strcmp(refusal.word, word) == 0),
		       declared, code);
		expect(refusal.word_end <= strlen(declared) &&
			       (refusal.word_end == refusal.word_begin ||
				memcmp(declared + refusal.word_begin + 1u,
				       refusal.word,
				       strlen(refusal.word)) == 0),
		       declared, "the word refused is where it is said to be");
		json_constraint_destroy(constraint);
	}
	if (failures != 0)
		return EXIT_FAILURE;
	printf("json calls: passed\n");
	return EXIT_SUCCESS;
}
