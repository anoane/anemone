/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_codes_test: fitq_codes.c against FITQ 1.0's conformance vectors (FORMAT.md 6.8 of github.com/Morrowmake/fitq
 * @ ab9047bd). Every vector's expected numbers (the ring's sum, its check sum of (p + 1) q mod 2^32, and for a
 * 256-value tile the FP32 bits of its first 8 rotated weights at the vector's unit and s_row) and the words of the
 * short rings are the specification's, CC-BY-4.0 (REUSE.toml); a tile's words are its xorshift32 sequence from
 * 0x12345678, made here. Also the all-zero invariant of every code type, the pad-bit rule of the short rings (one pad
 * bit set is refused), code types by name, and the FP16 conversion at its edges.
 * A failure is one line on the standard error: the vector and what differs.
 */
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "engine/formats/fitq/fitq_codes.h"

#define COUNT_OF(table) (sizeof(table) / sizeof((table)[0]))
#define XORSHIFT_START 0x12345678u
#define XORSHIFT_FIRST 13
#define XORSHIFT_SECOND 17
#define XORSHIFT_THIRD 5
#define MOST_RING_WORDS 48u
#define FIRST_WEIGHTS 8u
#define VECTOR_ROW_SCALE 0x3555u /* srow of every tile vector */
#define SHORT_RING 32u
#define LONG_RING 160u
#define NO_WORDS 0u
#define WORD_BITS 32u

struct vector {
	enum fitq_code_type code;
	uint32_t values;
	uint32_t unit_bits; /* tiles only */
	uint32_t sum, check;
	uint32_t weights[FIRST_WEIGHTS]; /* tiles only */
	uint32_t word_count; /* short rings: their own words; tiles: NO_WORDS, the xorshift sequence */
	uint32_t words[MOST_RING_WORDS];
};

static const struct vector vectors[] = {
	{ FITQ_T2,
	  FITQ_TILE_VALUES,
	  0x3C99E99Bu,
	  32953,
	  0x0043D88Eu,
	  { 0xBF2DADD8u, 0x3E824B99u, 0xBD6FEDC0u, 0x3E045C8Cu, 0xBF240FD8u,
	    0x3F014321u, 0xBDEB5EDDu, 0xBE87C7B6u },
	  NO_WORDS,
	  { 0 } },
	{ FITQ_T2P5,
	  FITQ_TILE_VALUES,
	  0x3CA84241u,
	  31815,
	  0x003F11F1u,
	  { 0x3E17B545u, 0xBE8D6D5Du, 0xBD9F2EBEu, 0xBE0EAC46u, 0xBE7ED16Fu,
	    0xBE9EF32Bu, 0x3F22568Au, 0x3E876E60u },
	  NO_WORDS,
	  { 0 } },
	{ FITQ_T2P5,
	  LONG_RING,
	  0,
	  20388,
	  0x00199276u,
	  { 0 },
	  13,
	  { 0xF41BFF65u, 0xF514495Eu, 0xFBC95F61u, 0xD487F913u, 0x5F1414E1u,
	    0x6C831E85u, 0xE5249CACu, 0xA095D974u, 0x6CD1C189u, 0xC8F9B4D9u,
	    0x323F96E8u, 0xDCBC25B9u, 0x596E0000u } },
	{ FITQ_T2P5,
	  SHORT_RING,
	  0,
	  3584,
	  0x0000DE96u,
	  { 0 },
	  3,
	  { 0x87985AA5u, 0x155B24A3u, 0x48200000u } },
	{ FITQ_T3,
	  FITQ_TILE_VALUES,
	  0x3CAB35F1u,
	  33981,
	  0x0040FF36u,
	  { 0x3F5553CDu, 0x3EA2C4EEu, 0x3F38CC96u, 0x3E21806Du, 0xBC8664F3u,
	    0x3DC2A06Bu, 0x3E1A5E9Fu, 0xBE1F70A7u },
	  NO_WORDS,
	  { 0 } },
	{ FITQ_T3,
	  LONG_RING,
	  0,
	  20040,
	  0x0018BCCDu,
	  { 0 },
	  15,
	  { 0xECDB3505u, 0xC501D738u, 0x0333B1ABu, 0xD5DB8E28u, 0x27C558C7u,
	    0x17622B89u, 0x10777280u, 0x3AC6BFF3u, 0x4A2D848Fu, 0xAD3F23F1u,
	    0x6165CD71u, 0xC1BBA394u, 0x0CE65770u, 0x070EBAF4u, 0xDA5A095Cu } },
	{ FITQ_T3,
	  SHORT_RING,
	  0,
	  4353,
	  0x00011CC9u,
	  { 0 },
	  3,
	  { 0x87985AA5u, 0x155B24A3u, 0x4820F4C4u } },
	{ FITQ_T3P5,
	  FITQ_TILE_VALUES,
	  0x3E14F4B8u,
	  5395,
	  0x000A6906u,
	  { 0xBF3A2642u, 0xBEADBD4Fu, 0x3E14EB69u, 0x00000000u, 0xBEC68F36u,
	    0xBEC68F36u, 0x3F5F611Du, 0x3EF83304u },
	  NO_WORDS,
	  { 0 } },
	{ FITQ_T3P5,
	  LONG_RING,
	  0,
	  3394,
	  0x00042672u,
	  { 0 },
	  18,
	  { 0x87985AA5u, 0x155B24A3u, 0x4820F4C4u, 0x81B3AC98u, 0x703A0788u,
	    0x29A8E24Du, 0x89CA4F1Du, 0xC5180000u, 0xD37862A7u, 0x3AB14B11u,
	    0x69BF3DF8u, 0x4E0F25F8u, 0xFCBE64A0u, 0x3565EA15u, 0x8CC6CEC6u,
	    0xF6DAAD69u, 0xCD8C4692u, 0xEE9AA39Du } },
	{ FITQ_T3P5,
	  SHORT_RING,
	  0,
	  633,
	  0x00002C29u,
	  { 0 },
	  4,
	  { 0x87985AA5u, 0x155B0000u, 0x4820F4C4u, 0x81B3AC98u } },
	{ FITQ_T4,
	  FITQ_TILE_VALUES,
	  0x3DF62ACFu,
	  7444,
	  0x000E8E63u,
	  { 0x3E0F8FFFu, 0x3DCD16DAu, 0xBEAE536Du, 0x3E99D124u, 0xBF002E49u,
	    0x3DCD16DAu, 0x3F2932DAu, 0x3F14B092u },
	  NO_WORDS,
	  { 0 } },
	{ FITQ_T4, LONG_RING, 0, 4656, 0x0005B47Du, { 0 }, NO_WORDS, { 0 } },
	{ FITQ_T4, SHORT_RING, 0, 879, 0x000039F6u, { 0 }, NO_WORDS, { 0 } },
	{ FITQ_T5,
	  FITQ_TILE_VALUES,
	  0x3D073D59u,
	  29464,
	  0x00395CEAu,
	  { 0xBD4ACF58u, 0x3E5BB5F4u, 0xBD92794Eu, 0x3F089D72u, 0xBECDA073u,
	    0xBD92794Eu, 0x3E8A05FFu, 0x3E39E8BBu },
	  NO_WORDS,
	  { 0 } },
	{ FITQ_T5, LONG_RING, 0, 18894, 0x00173B1Bu, { 0 }, NO_WORDS, { 0 } },
	{ FITQ_T5, SHORT_RING, 0, 3459, 0x0000DCD3u, { 0 }, NO_WORDS, { 0 } },
	{ FITQ_T6,
	  FITQ_TILE_VALUES,
	  0x3D16A4F8u,
	  29236,
	  0x0038D490u,
	  { 0xBE03C81Cu, 0xBCFB0341u, 0x3D2FB57Bu, 0x3F2B009Eu, 0xBE86EB59u,
	    0x3DBC4270u, 0x3F087CF8u, 0x3F1509EFu },
	  NO_WORDS,
	  { 0 } },
	{ FITQ_T6, LONG_RING, 0, 18658, 0x0016F249u, { 0 }, NO_WORDS, { 0 } },
	{ FITQ_T6, SHORT_RING, 0, 3540, 0x0000E2CDu, { 0 }, NO_WORDS, { 0 } },
};

/* FP16 bits and the FP32 bits fitq_half_to_float gives */
struct half_case {
	uint16_t half;
	uint32_t bits;
};

static int failures;

static const char *code_name(enum fitq_code_type code)
{
	const struct fitq_code_shape *const shape = fitq_code_shape(code);
	return shape != NULL ? shape->name : "(no code type)";
}

static void fail(const struct vector *vector, const char *what, uint32_t got,
		 uint32_t expected)
{
	(void)fprintf(stderr,
		      "fitq_codes_test: %s ring %" PRIu32 ": %s %08" PRIX32
		      ", expected %08" PRIX32 "\n",
		      code_name(vector->code), vector->values, what, got,
		      expected);
	failures++;
}

/* A ring's words: its own (the short rings whose pad bits the specification zeroed), else the xorshift32 sequence
 * (whose pad-free rings, every split-trellis ring of t4..t6 and the tiles, take its first words as they are) */
static void ring_words(const struct vector *vector, uint32_t *words)
{
	const uint32_t count = fitq_ring_words(vector->code, vector->values);
	if (vector->word_count != NO_WORDS) {
		memcpy(words, vector->words, count * sizeof(*words));
		return;
	}
	uint32_t state = XORSHIFT_START;
	for (uint32_t word = 0; word < count; word++) {
		state ^= state << XORSHIFT_FIRST;
		state ^= state >> XORSHIFT_SECOND;
		state ^= state << XORSHIFT_THIRD;
		words[word] = state;
	}
}

static void check_vector(const struct vector *vector)
{
	uint32_t words[MOST_RING_WORDS];
	uint8_t q[FITQ_TILE_VALUES];
	if (vector->word_count != NO_WORDS &&
	    vector->word_count != fitq_ring_words(vector->code, vector->values))
		fail(vector, "word count", vector->word_count,
		     fitq_ring_words(vector->code, vector->values));
	ring_words(vector, words);
	if (!fitq_ring_pad_bits_zero(vector->code, words, vector->values))
		fail(vector, "pad bits not zero", 1, 0);
	fitq_decode_ring(vector->code, words, vector->values, q);
	uint32_t sum = 0, check = 0;
	for (uint32_t place = 0; place < vector->values; place++) {
		sum += q[place];
		check += (place + 1) * q[place];
	}
	if (sum != vector->sum)
		fail(vector, "sum", sum, vector->sum);
	if (check != vector->check)
		fail(vector, "check", check, vector->check);
	if (vector->values != FITQ_TILE_VALUES)
		return;
	float unit;
	memcpy(&unit, &vector->unit_bits, sizeof(unit));
	for (uint32_t place = 0; place < FIRST_WEIGHTS; place++) {
		const float weight = fitq_rotated_weight(
			vector->code, q[place], unit, VECTOR_ROW_SCALE);
		uint32_t bits;
		memcpy(&bits, &weight, sizeof(bits));
		if (bits != vector->weights[place])
			fail(vector, "weight", bits, vector->weights[place]);
	}
}

/* An all-zero stream decodes to all-zero values (FORMAT.md 6.2, 6.3) */
static void check_all_zero(void)
{
	static const uint32_t zeros[MOST_RING_WORDS];
	uint8_t q[FITQ_TILE_VALUES];
	for (uint32_t code = 0; code < FITQ_CODE_TYPES; code++) {
		fitq_decode_ring((enum fitq_code_type)code, zeros,
				 FITQ_TILE_VALUES, q);
		for (uint32_t place = 0; place < FITQ_TILE_VALUES; place++)
			if (q[place] != 0) {
				(void)fprintf(
					stderr,
					"fitq_codes_test: %s: all-zero stream gives %u at %" PRIu32
					"\n",
					code_name((enum fitq_code_type)code),
					q[place], place);
				failures++;
				break;
			}
	}
}

/* A short ring with pad bits (t2p5 and t3p5 rings of 32 and 160): one pad bit set is refused */
static void check_pad_refusal(void)
{
	for (uint32_t index = 0; index < COUNT_OF(vectors); index++) {
		const struct vector *vector = &vectors[index];
		if (vector->values == FITQ_TILE_VALUES ||
		    (vector->code != FITQ_T2P5 && vector->code != FITQ_T3P5))
			continue;
		uint32_t words[MOST_RING_WORDS];
		ring_words(vector, words);
		const struct fitq_code_shape *shape =
			fitq_code_shape(vector->code);
		if (shape == NULL)
			continue;
		const uint64_t bits =
			(uint64_t)(vector->values / FITQ_STEP_VALUES) *
			shape->coarse_step_bits;
		const uint32_t last = (uint32_t)((bits - 1) / WORD_BITS);
		words[last] |=
			1u; /* the lowest bit of the stream's last word: a pad bit of these rings */
		if (fitq_ring_pad_bits_zero(vector->code, words,
					    vector->values))
			fail(vector, "a set pad bit passed", 1, 0);
	}
	uint32_t words[MOST_RING_WORDS] = { 0 };
	if (fitq_ring_pad_bits_zero(FITQ_T3, words, SHORT_RING + 1) ||
	    fitq_ring_pad_bits_zero(FITQ_T3, words, 0)) {
		(void)fputs(
			"fitq_codes_test: a ring size that is no multiple of 32 passed\n",
			stderr);
		failures++;
	}
}

static void check_names_and_halves(void)
{
	static const char *const names[FITQ_CODE_TYPES] = {
		"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"
	};
	for (uint32_t code = 0; code < FITQ_CODE_TYPES; code++)
		if (fitq_code_by_name(names[code]) !=
		    (enum fitq_code_type)code) {
			(void)fprintf(
				stderr,
				"fitq_codes_test: %s is not code type %" PRIu32
				"\n",
				names[code], code);
			failures++;
		}
	if (fitq_code_by_name("t7") != FITQ_CODE_TYPES ||
	    fitq_code_by_name("T3") != FITQ_CODE_TYPES ||
	    fitq_code_by_name(NULL) != FITQ_CODE_TYPES) {
		(void)fputs("fitq_codes_test: an unknown code type was taken\n",
			    stderr);
		failures++;
	}
	static const struct half_case halves[] = {
		{ 0x0000u, 0x00000000u }, { 0x8000u, 0x80000000u },
		{ 0x0001u, 0x33800000u }, { 0x03FFu, 0x387FC000u },
		{ 0x0400u, 0x38800000u }, { 0x3C00u, 0x3F800000u },
		{ 0x7BFFu, 0x477FE000u }, { 0x7C00u, 0x7F800000u },
		{ 0xFC00u, 0xFF800000u }, { 0x3555u, 0x3EAAA000u }
	};
	for (uint32_t index = 0; index < COUNT_OF(halves); index++) {
		const float value = fitq_half_to_float(halves[index].half);
		uint32_t bits;
		memcpy(&bits, &value, sizeof(bits));
		if (bits != halves[index].bits) {
			(void)fprintf(
				stderr,
				"fitq_codes_test: half %04X gives %08" PRIX32
				", expected %08" PRIX32 "\n",
				halves[index].half, bits, halves[index].bits);
			failures++;
		}
	}
}

int main(void)
{
	for (uint32_t index = 0; index < COUNT_OF(vectors); index++)
		check_vector(&vectors[index]);
	check_all_zero();
	check_pad_refusal();
	check_names_and_halves();
	if (failures == 0)
		(void)printf(
			"fitq_codes_test: %zu vectors, all-zero, pad bits, names and halves passed\n",
			COUNT_OF(vectors));
	return failures == 0 ? 0 : 1;
}
