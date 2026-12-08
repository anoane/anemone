/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * encoder_fixture.h: the encoders' fixtures (tools/convert/fixtures/<encoder>.txt), for the tests of their CPU
 * references (tests/tools/convert/<encoder>_reference_test.c) and of their cards (<encoder>_card_test.c).
 *
 * Inputs: made here, never read: SplitMix64 (Steele, Lea and Flood, 2014) from a case's seed, and from it a bell-shaped
 * value (four 16-bit uniforms summed and centred, times 2^-15: in (-4, 4), exact in float, the same bits under every
 * compiler and flag) and a uniform byte. A fixture holds a line a case: its name (what the case computes, on which
 * inputs) and the SHA-256 of its outputs' bytes (x86-64's little-endian floats and integers, in the order the test
 * feeds them). A reference test run with --write writes its fixture (make encoder_fixtures); without, it computes
 * every case again and fails on a digest that differs, a case missing from the fixture, or a fixture line no case
 * names.
 */
#ifndef ENCODER_FIXTURE_H
#define ENCODER_FIXTURE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "common/sha256.h"

#define ENCODER_FIXTURE_NAME_BYTES 160u
#define ENCODER_FIXTURE_MOST_CASES 256u

struct encoder_fixture_case {
	char name[ENCODER_FIXTURE_NAME_BYTES];
	char digest[SHA256_HEX_BYTES];
	bool seen;
};

struct encoder_fixture {
	const char *path;
	bool write;
	uint32_t case_count;
	uint32_t failures;
	struct encoder_fixture_case cases[ENCODER_FIXTURE_MOST_CASES];
};

/* the next value of a SplitMix64 stream */
uint64_t encoder_fixture_next(uint64_t *state);
/* a bell-shaped float in (-4, 4), a multiple of 2^-15 */
float encoder_fixture_bell(uint64_t *state);
/* count bell-shaped values times scale (a power of two keeps them exact) from seed */
void encoder_fixture_bells(uint64_t seed, float scale, float *values,
			   size_t count);
/* fixture->path's cases (write: none, and --write in argv says so); false when the file cannot be read */
bool encoder_fixture_open(struct encoder_fixture *fixture, const char *path,
			  int argument_count, char **arguments);
/* one case: its outputs' digest (a stream the caller fed), written or compared */
void encoder_fixture_case(struct encoder_fixture *fixture, const char *name,
			  struct sha256_stream *outputs);
/* the bytes into a case's stream */
void encoder_fixture_feed(struct sha256_stream *outputs, const void *bytes,
			  size_t count);
/* write: the fixture written; check: every line named by a case. 0 when all held, else 1 (each failure printed). */
int encoder_fixture_close(struct encoder_fixture *fixture);

#endif
