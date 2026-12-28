/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* refusal.c: the last refusal's text. Contract: refusal.h. */
#include "common/refusal.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static _Thread_local char kept[REFUSAL_CAPACITY];

void refusal_note(const char *format, ...)
{
	char text[REFUSAL_CAPACITY]; /* a value may be the kept text itself */
	va_list values;
	va_start(values, format);
	(void)vsnprintf(text, sizeof(text), format, values);
	va_end(values);
	memcpy(kept, text, sizeof(kept));
}

void refusal_place(const char *format, ...)
{
	char place[REFUSAL_CAPACITY], reason[REFUSAL_CAPACITY];
	va_list values;
	va_start(values, format);
	(void)vsnprintf(place, sizeof(place), format, values);
	va_end(values);
	memcpy(reason, kept, sizeof(reason));
	const int length = snprintf(kept, sizeof(kept), "%s%s", place,
				    reason[0] != '\0' ? ": " : "");
	if (length >= 0 && (size_t)length < sizeof(kept))
		(void)snprintf(kept + length, sizeof(kept) - (size_t)length,
			       "%s", reason);
}

const char *refusal_text(void)
{
	return kept;
}

void refusal_clear(void)
{
	kept[0] = '\0';
}
