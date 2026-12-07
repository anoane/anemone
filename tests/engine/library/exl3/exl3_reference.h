/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Independent double-precision EXL3 oracle: bit-walking ring and forward
 * tensor-core permutation. No device decoder or prepared launch is reused.
 * Widths are stored widths (exl3_records.h): K for a whole K, 16 K for a half K,
 * whose ring steps KA bits at even positions and KA + 1 at odd ones. */
#ifndef TEST_EXL3_REFERENCE_H
#define TEST_EXL3_REFERENCE_H
#include <stdint.h>
uint16_t test_exl3_codebook(uint32_t state);
uint32_t test_exl3_position(uint32_t input, uint32_t output);
/* The 16-bit trellis state of weight (input, output), and its FP16 value; tiles are the stored bytes (little-endian
 * uint32 words) */
uint16_t test_exl3_state(const unsigned char *tiles, uint32_t inputs,
			 uint32_t outputs, uint32_t stored_width,
			 uint32_t input, uint32_t output);
uint16_t test_exl3_reconstruct(const unsigned char *tiles, uint32_t inputs,
			       uint32_t outputs, uint32_t stored_width,
			       uint32_t input, uint32_t output);

/* A4NX (WEIGHT_FORMAT_EXL3_A4NX), from its specification: a tile's ring is the same 256 K bits, MSB-first in
 * little-endian uint32 words, but it holds 64 states of L = 32 - KV bits, KV = 4 K bits a step, state s ending at
 * ring bit (s + 1) KV with zeros before the tile's first bit (no wrap). State s's value c (0..3) is the sum of the two
 * nibbles of byte c of s * 0x83DCD12D (mod 2^32), less 15: an integer -15..15; it is the weight at input
 * 2 t + (c & 1) + 8 (c >> 1), output g + 8 j of the tile, where s = 2 (4 g + t) + j. The weight is that integer over
 * sqrt(42.5) (TEST_EXL3_A4NX_SIGMA). Stored widths 2, 40 (K2.5) and 3. */
#define TEST_EXL3_A4NX_SIGMA 6.519202405202649
#define TEST_EXL3_A4NX_VALUES 4u /* the values of one state */
uint32_t test_exl3_a4nx_state(const unsigned char *tiles, uint32_t inputs,
			      uint32_t outputs, uint32_t stored_width,
			      uint32_t input, uint32_t output);
int32_t test_exl3_a4nx_value(uint32_t state, uint32_t place);
/* The integer of weight (input, output); its 16-bit float (exact) for the products' references */
int32_t test_exl3_a4nx_integer(const unsigned char *tiles, uint32_t inputs,
			       uint32_t outputs, uint32_t stored_width,
			       uint32_t input, uint32_t output);
#endif
