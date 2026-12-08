/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* encoder_fixture.c: the encoders' fixtures (encoder_fixture.h) */
#include "encoder_fixture.h"

#include <stdio.h>
#include <string.h>

#define SPLITMIX_INCREMENT 0x9E3779B97F4A7C15ull
#define SPLITMIX_FIRST_MULTIPLIER 0xBF58476D1CE4E5B9ull
#define SPLITMIX_SECOND_MULTIPLIER 0x94D049BB133111EBull
#define SPLITMIX_FIRST_SHIFT 30u
#define SPLITMIX_SECOND_SHIFT 27u
#define SPLITMIX_THIRD_SHIFT 31u
#define BELL_UNIFORMS 4u
#define BELL_UNIFORM_BITS 16u
#define BELL_UNIFORM_MASK 0xFFFFu
#define BELL_CENTRE \
	(2 * (int32_t)BELL_UNIFORM_MASK) /* four uniforms' mean, times 2 */
#define BELL_SCALE 0x1p-15f
#define HEX_DIGITS "0123456789abcdef"
#define HEX_BASE 16u
#define HEX_CHARACTERS 2u
#define WRITE_FLAG "--write"
#define LINE_BYTES (ENCODER_FIXTURE_NAME_BYTES + SHA256_HEX_BYTES + 2u)
#define COMMENT_MARK '#'
#define FIELD_SEPARATOR '\t'

uint64_t encoder_fixture_next(uint64_t *state)
{
	uint64_t value = (*state += SPLITMIX_INCREMENT);
	value = (value ^ (value >> SPLITMIX_FIRST_SHIFT)) *
		SPLITMIX_FIRST_MULTIPLIER;
	value = (value ^ (value >> SPLITMIX_SECOND_SHIFT)) *
		SPLITMIX_SECOND_MULTIPLIER;
	return value ^ (value >> SPLITMIX_THIRD_SHIFT);
}

float encoder_fixture_bell(uint64_t *state)
{
	const uint64_t bits = encoder_fixture_next(state);
	int32_t sum = 0;
	for (uint32_t uniform = 0; uniform < BELL_UNIFORMS; uniform++)
		sum += (int32_t)((bits >> (BELL_UNIFORM_BITS * uniform)) &
				 BELL_UNIFORM_MASK);
	return (float)(sum - BELL_CENTRE) * BELL_SCALE;
}

void encoder_fixture_bells(uint64_t seed, float scale, float *values,
			   size_t count)
{
	uint64_t state = seed;
	for (size_t index = 0; index < count; index++)
		values[index] = encoder_fixture_bell(&state) * scale;
}

bool encoder_fixture_open(struct encoder_fixture *fixture, const char *path,
			  int argument_count, char **arguments)
{
	memset(fixture, 0, sizeof(*fixture));
	fixture->path = path;
	for (int argument = 1; argument < argument_count; argument++)
		fixture->write = fixture->write ||
				 strcmp(arguments[argument], WRITE_FLAG) == 0;
	if (fixture->write)
		return true;
	FILE *const file = fopen(path, "r");
	if (file == NULL) {
		(void)fprintf(
			stderr,
			"FAILED: cannot read the fixture %s (run from the engine's root)\n",
			path);
		return false;
	}
	char line[LINE_BYTES];
	bool parsed = true;
	while (parsed && fgets(line, (int)sizeof(line), file) != NULL) {
		if (line[0] == COMMENT_MARK || line[0] == '\n')
			continue;
		char *const separator = strchr(line, FIELD_SEPARATOR);
		const size_t length = strcspn(line, "\n");
		parsed = separator != NULL &&
			 fixture->case_count < ENCODER_FIXTURE_MOST_CASES &&
			 (size_t)(separator - line) <
				 ENCODER_FIXTURE_NAME_BYTES &&
			 length - (size_t)(separator - line) ==
				 SHA256_HEX_BYTES;
		if (!parsed)
			break;
		line[length] = '\0';
		*separator = '\0';
		struct encoder_fixture_case *const entry =
			&fixture->cases[fixture->case_count++];
		memcpy(entry->name, line, (size_t)(separator - line) + 1u);
		memcpy(entry->digest, separator + 1, SHA256_HEX_BYTES);
	}
	(void)fclose(file);
	if (!parsed)
		(void)fprintf(
			stderr,
			"FAILED: %s: a line that is not <name><tab><sha-256>\n",
			path);
	return parsed;
}

void encoder_fixture_feed(struct sha256_stream *outputs, const void *bytes,
			  size_t count)
{
	if (sha256_feed(outputs, bytes, count) != STATUS_OK)
		(void)fprintf(stderr, "FAILED: sha256_feed refused %zu bytes\n",
			      count);
}

void encoder_fixture_case(struct encoder_fixture *fixture, const char *name,
			  struct sha256_stream *outputs)
{
	unsigned char digest[SHA256_DIGEST_BYTES];
	char text[SHA256_HEX_BYTES];
	if (sha256_finish(outputs, digest) != STATUS_OK ||
	    strlen(name) >= ENCODER_FIXTURE_NAME_BYTES) {
		(void)fprintf(stderr, "FAILED: %s: no digest\n", name);
		fixture->failures++;
		return;
	}
	for (size_t index = 0; index < SHA256_DIGEST_BYTES; index++) {
		text[index * HEX_CHARACTERS] =
			HEX_DIGITS[digest[index] / HEX_BASE];
		text[index * HEX_CHARACTERS + 1u] =
			HEX_DIGITS[digest[index] % HEX_BASE];
	}
	text[SHA256_HEX_BYTES - 1u] = '\0';
	if (fixture->write) {
		if (fixture->case_count == ENCODER_FIXTURE_MOST_CASES) {
			(void)fprintf(stderr, "FAILED: more than %u cases\n",
				      ENCODER_FIXTURE_MOST_CASES);
			fixture->failures++;
			return;
		}
		struct encoder_fixture_case *const entry =
			&fixture->cases[fixture->case_count++];
		memcpy(entry->name, name, strlen(name) + 1u);
		memcpy(entry->digest, text, SHA256_HEX_BYTES);
		return;
	}
	for (uint32_t index = 0; index < fixture->case_count; index++) {
		struct encoder_fixture_case *const entry =
			&fixture->cases[index];
		if (strcmp(entry->name, name) != 0)
			continue;
		entry->seen = true;
		if (strcmp(entry->digest, text) != 0) {
			(void)fprintf(
				stderr,
				"FAILED: %s: digest %s, the fixture's %s\n",
				name, text, entry->digest);
			fixture->failures++;
		}
		return;
	}
	(void)fprintf(stderr, "FAILED: %s: not in %s (digest %s)\n", name,
		      fixture->path, text);
	fixture->failures++;
}

int encoder_fixture_close(struct encoder_fixture *fixture)
{
	if (fixture->write) {
		FILE *const file = fopen(fixture->path, "w");
		bool written =
			file != NULL &&
			fprintf(file,
				"%c %s: written by its reference test's --write (make encoder_fixtures)\n",
				COMMENT_MARK, fixture->path) > 0;
		for (uint32_t index = 0; written && index < fixture->case_count;
		     index++)
			written = fprintf(file, "%s%c%s\n",
					  fixture->cases[index].name,
					  FIELD_SEPARATOR,
					  fixture->cases[index].digest) > 0;
		written = file != NULL && fclose(file) == 0 && written;
		if (!written)
			(void)fprintf(stderr, "FAILED: cannot write %s\n",
				      fixture->path);
		else
			(void)printf("%s: %u cases written\n", fixture->path,
				     fixture->case_count);
		return written && fixture->failures == 0 ? 0 : 1;
	}
	for (uint32_t index = 0; index < fixture->case_count; index++)
		if (!fixture->cases[index].seen) {
			(void)fprintf(stderr,
				      "FAILED: %s: %s is no case of the test\n",
				      fixture->path,
				      fixture->cases[index].name);
			fixture->failures++;
		}
	(void)printf("%s: %u cases, %u failed\n", fixture->path,
		     fixture->case_count, fixture->failures);
	return fixture->failures == 0 ? 0 : 1;
}
