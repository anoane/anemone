/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * model_names.h: the names by which a request may ask for the server's model: its own, the pack's, and the aliases of
 * --model_alias, one text of names separated by commas.
 *
 * Contract:
 *   - model_aliases_fault checks a text once, before anything is loaded. The others take a text without a fault, or
 *     NULL for no alias, and read it in place: no copy, no memory, no state.
 *   - A name has a number: MODEL_NAME_OWN, an alias's place in the text from 1 on, or MODEL_NAME_MESSAGES, the name
 *     that /v1/messages has taken since before it knew the others. An alias that is the model's own name is that name.
 *   - Names are compared byte by byte, as the request's JSON string reads without its escapes.
 */
#ifndef MODEL_NAMES_H
#define MODEL_NAMES_H

#include <stdint.h>

#include "common/json.h"
#include "common/status.h"

#define MODEL_NAME_CAPACITY 64u /* a name's bytes and its end: the pack's */
#define MODEL_ALIASES_MOST 32u
#define MODEL_NAME_OWN 0u
#define MODEL_NAME_MESSAGES (UINT8_MAX - 1u)
#define MODEL_NAME_UNKNOWN UINT8_MAX

/* NULL for a text whose every name has 1 to 63 bytes of UTF-8 without a control character or a space at an end, no
 * name twice and at most MODEL_ALIASES_MOST names; else what is wrong with it, as "--model_alias: holds ...". */
MUST_CHECK const char *model_aliases_fault(const char *aliases);
/* The next name of *rest, which moves behind it: NULL behind the last. *rest NULL: no name (data NULL). */
struct json_bytes model_alias_next(const char **rest);
/* The number of the name that is these bytes, or MODEL_NAME_UNKNOWN. */
uint32_t model_name_number(const char *own, const char *aliases,
			   struct json_bytes name);
/* The name of a number in output, ended by a zero; a number no name has gives the model's own. */
void model_name_write(char output[static MODEL_NAME_CAPACITY], const char *own,
		      const char *aliases, uint32_t number);

#endif
