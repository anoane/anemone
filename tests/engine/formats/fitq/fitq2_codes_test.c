/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_codes_test: fitq2_codes.c, a tile a code. The tiles are our own: a xorshift32 sequence from 0x12345678. What
 * they decode to (the values' sum, their check sum of (p + 1) q mod 2^32 and the FP32 bits of the first four rotated
 * weights at the code's unit and a row scale of 1/3) was reckoned by a second reader of ours, in numpy, which agrees
 * with every one of the format's conformance vectors (26 Dec 2026). Also the names, what a signed byte holds, and an
 * activation block's rules: ties to even, the largest at 127, a block of zeros. A failure is one line on the standard
 * error.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/formats/weights/exl3_storage.h"

#define COUNT_OF(table) (sizeof(table) / sizeof((table)[0]))
#define XORSHIFT_START 0x12345678u
#define XORSHIFT_FIRST 13
#define XORSHIFT_SECOND 17
#define XORSHIFT_THIRD 5
#define FIRST_WEIGHTS 4u
#define ROW_SCALE (1.0f / 3.0f)
#define SIGNED_BYTE_MOST 127u
#define SIGNED_CODES 12u /* fq0p5 to fq4p5 */

struct tile_case {
	enum fitq2_code code;
	uint32_t unit_bits, sum, check;
	uint32_t weights[FIRST_WEIGHTS];
};
static const struct tile_case cases[] = {
	{ FITQ2_FQ0P5,
	  0x3F40BFF2u,
	  360,
	  0x0000B4ADu,
	  { 0xBE007FF7u, 0x3EC0BFF3u, 0x3E007FF7u, 0x3EC0BFF3u } },
	{ FITQ2_FQ0P75,
	  0x3FA43882u,
	  268,
	  0x0000862Du,
	  { 0x3EDAF603u, 0x3EDAF603u, 0x00000000u, 0x00000000u } },
	{ FITQ2_FQ1,
	  0x3E56958Au,
	  1871,
	  0x0003C452u,
	  { 0xBE32D1F3u, 0x3E32D1F3u, 0xBF061D76u, 0xBE32D1F3u } },
	{ FITQ2_FQ1P25,
	  0x3E18AD25u,
	  3997,
	  0x0007DD02u,
	  { 0x3E98AD26u, 0x3E18AD26u, 0x00000000u, 0x3E7E75E8u } },
	{ FITQ2_FQ1P5,
	  0x3E19EED5u,
	  3803,
	  0x00077919u,
	  { 0x3EB396A3u, 0xBE19EED6u, 0xBE19EED6u, 0xBD4D3E72u } },
	{ FITQ2_FQ1P75,
	  0x3E24ED9Bu,
	  3891,
	  0x00079329u,
	  { 0x3E8970ACu, 0x3F0970ACu, 0xBDDBE77Au, 0x3EDBE77Au } },
	{ FITQ2_FQ2,
	  0x3E004030u,
	  5812,
	  0x000B6203u,
	  { 0x3D804030u, 0x3CAB0040u, 0xBDD5C050u, 0x3ECB104Cu } },
	{ FITQ2_FQ2P5,
	  0x3E05617Au,
	  5853,
	  0x000B6044u,
	  { 0x3F0AF035u, 0xBD85617Au, 0xBF376608u, 0x3EBCF4C3u } },
	{ FITQ2_FQ3,
	  0x3E18A01Cu,
	  4949,
	  0x0009DB57u,
	  { 0xBEFE602Fu, 0xBE4B8026u, 0xBE98A01Cu, 0x3E98A01Cu } },
	{ FITQ2_FQ3P5,
	  0x3E14F4B8u,
	  5395,
	  0x000A6906u,
	  { 0xBF3A31E6u, 0xBEADC82Cu, 0x3E14F4B8u, 0x00000000u } },
	{ FITQ2_FQ4,
	  0x3DF62ACFu,
	  7444,
	  0x000E8E63u,
	  { 0x3E0F98F9u, 0x3DCD23ACu, 0xBEAE5E53u, 0x3E99DAC2u } },
	{ FITQ2_FQ4P5,
	  0x3DFCE181u,
	  7437,
	  0x000E4E68u,
	  { 0x3F42EDD4u, 0x3CA89656u, 0xBF6D136Au, 0x3E88FA26u } },
	{ FITQ2_FQ5,
	  0x3D073D59u,
	  29464,
	  0x00395CEAu,
	  { 0xBD4ADC06u, 0x3E5BC3B0u, 0xBD928276u, 0x3F08A5FDu } },
	{ FITQ2_FQ5P5,
	  0x3D1DDC2Bu,
	  25405,
	  0x0030E86Du,
	  { 0xBF2CA8CFu, 0xBEDC58A7u, 0x3DAB03DAu, 0x3EA7B9EEu } },
	{ FITQ2_FQ6,
	  0x3D116618u,
	  31042,
	  0x003C9528u,
	  { 0xBDF254D3u, 0x00000000u, 0xBDDA1924u, 0x3F1D83F0u } },
};
_Static_assert(COUNT_OF(cases) == FITQ2_CODES, "a case a code");

static int failures = 0;

static void expect(bool condition, const char *what, const char *which)
{
	if (!condition) {
		failures++;
		(void)fprintf(stderr, "fitq2_codes_test FAILED: %s: %s\n",
			      which, what);
	}
}

static uint32_t bits_of(float value)
{
	uint32_t bits;
	memcpy(&bits, &value, sizeof(bits));
	return bits;
}

static void check_tile(const struct tile_case *tile)
{
	const struct fitq2_code_shape *const shape =
		fitq2_code_shape(tile->code);
	uint32_t words[FITQ2_MOST_TILE_WORDS] = { 0 }, state = XORSHIFT_START;
	for (uint32_t word = 0; word < shape->tile_words; word++) {
		state ^= state << XORSHIFT_FIRST;
		state ^= state >> XORSHIFT_SECOND;
		state ^= state << XORSHIFT_THIRD;
		words[word] = state;
	}
	uint8_t q[FITQ2_TILE_VALUES];
	fitq2_decode_tile(tile->code, words, q);
	uint32_t sum = 0, check = 0, most = 0;
	for (uint32_t at = 0; at < FITQ2_TILE_VALUES; at++) {
		sum += q[at];
		check += (at + 1u) * q[at];
		most = q[at] > most ? q[at] : most;
	}
	expect(sum == tile->sum && check == tile->check, "the tile's values",
	       shape->name);
	expect(most <= shape->most && (shape->most <= SIGNED_BYTE_MOST) ==
					      (tile->code < SIGNED_CODES),
	       "the largest value", shape->name);
	float unit;
	memcpy(&unit, &tile->unit_bits, sizeof(unit));
	for (uint32_t at = 0; at < FIRST_WEIGHTS; at++)
		expect(bits_of(fitq2_rotated_weight(tile->code, q[at], unit,
						    ROW_SCALE)) ==
			       tile->weights[at],
		       "a rotated weight", shape->name);
	expect(fitq2_code_by_name(shape->name) == tile->code, "its name",
	       shape->name);
}

static void check_names(void)
{
	static const char *const none[] = { "t2",     "t2p5", "t3p5", "t6",
					    "plain8", "fq",   "" };
	for (uint32_t index = 0; index < COUNT_OF(none); index++)
		expect(fitq2_code_by_name(none[index]) == FITQ2_CODES,
		       "no code of version 2", none[index]);
	expect(fitq2_code_by_name(NULL) == FITQ2_CODES, "no name", "none");
}

/* The storage's table of FITQ2's stored widths against the codes: 1 + the code, its name, its tile's words; plain8
 * behind them, its tile the tile's bytes */
static void check_stored_widths(void)
{
	static const struct {
		const char *name;
		uint32_t stored, words;
	} rows[] = {
#define STORED_ROW(width, stored, words, none) { #width, stored, words },
		EXL3_FITQ2_WIDTHS(STORED_ROW, )
	};
	expect(COUNT_OF(rows) == FITQ2_CODES + 1u, "a stored width a code",
	       "the storage's table");
	for (uint32_t code = 0; code < FITQ2_CODES; code++) {
		const struct fitq2_code_shape *const shape =
			fitq2_code_shape(code);
		expect(rows[code].stored == code + 1u &&
			       strcmp(rows[code].name, shape->name) == 0 &&
			       rows[code].words == shape->tile_words,
		       "its stored width and its tile's words", shape->name);
	}
	expect(rows[FITQ2_CODES].stored == EXL3_FITQ2_PLAIN8 &&
		       EXL3_FITQ2_PLAIN8 == FITQ2_CODES + 1u &&
		       rows[FITQ2_CODES].words * EXL3_WORD_BYTES ==
			       FITQ2_TILE_VALUES,
	       "a byte a weight", "plain8");
}

#define TIES_SCALE 2.0f
#define TIES_SUM 6
/* 254 as the peak makes a step of 2: 1, 3 and 5 are ties, to 0, 2 and 2 */
static void check_blocks(void)
{
	static const float ties[] = { 254.0f, 1.0f,  3.0f,    5.0f,
				      -1.0f,  -3.0f, -254.0f, 7.0f };
	static const int8_t wanted[COUNT_OF(ties)] = { 127, 0,	2,    2,
						       0,   -2, -127, 4 };
	int8_t codes[COUNT_OF(ties)];
	struct fitq2_block block = fitq2_quantize(ties, COUNT_OF(ties), codes);
	expect(memcmp(codes, wanted, sizeof(codes)) == 0 &&
		       block.scale == TIES_SCALE && block.sum == TIES_SUM,
	       "ties go to even", "an activation block");
	static const float zeros[COUNT_OF(ties)] = { 0 };
	block = fitq2_quantize(zeros, COUNT_OF(zeros), codes);
	expect(block.sum == 0 && block.scale > 0.0f && codes[0] == 0,
	       "zeros stay zeros at a scale that is none",
	       "an activation block");
}

int main(void)
{
	for (uint32_t index = 0; index < COUNT_OF(cases); index++)
		check_tile(&cases[index]);
	check_names();
	check_stored_widths();
	check_blocks();
	if (failures == 0)
		(void)printf(
			"fitq2_codes_test: %zu codes, names and activation blocks passed\n",
			COUNT_OF(cases));
	return failures == 0 ? 0 : 1;
}
