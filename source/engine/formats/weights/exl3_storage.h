/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_storage.h: how an EXL3 matrix's bytes are stored: the widths this build decodes with their bits_x2, the
 * trellis's stored-layout facts, a matrix's slices with their prepare and copy, and a matrix's stored byte count.
 */
#ifndef EXL3_STORAGE_H
#define EXL3_STORAGE_H

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>

#ifndef __CUDACC__
#include "weight_format_seam.h"
#endif

/* EXL3 mul1. Trellis [input/16][output/16][16*K] uint16, then FP16 suh[input], svh[output]. Matrices have whole
 * 128-wide transforms. The ring of a 16x16 tile is 256 K bits, MSB-first in little-endian uint32 words; the 16-bit
 * window of ring position i ends at ring bit S(i) (cyclic). No native matrix uses this layout.
 * Widths: a whole K steps K bits a position, S(i) = (i + 1) K. A half K = KA + 1/2 (exllamav3 1.6's fractional
 * trellis, the only pattern it writes: MASK 0xAAAA) steps KA bits at even positions and KA + 1 at odd ones, so
 * S(i) = floor((i + 1) bits_x2 / 2) for both kinds, bits_x2 = 2 K. A stored width (the pack's bits_per_weight and
 * every record's) is K for a whole K and 16 K for a half K (sixteenths of a bit, the tile's uint16 count), which no
 * whole K reaches. */
#ifdef __CUDACC__
#define EXL3_WIDTH_FUNCTION __host__ __device__ static constexpr inline
#else
#define EXL3_WIDTH_FUNCTION static inline
#endif

#define EXL3_TILE 16u
#define EXL3_TRANSFORM 128u
#define EXL3_WHOLE_WIDTH_MOST 8u /* the widest whole K the format defines */
#define EXL3_HALF_WIDTH_SCALE 16u /* a half K's stored width is 16 K */
#define EXL3_HALF_BITS_PER_BIT 2u /* bits_x2 = 2 K */
#define EXL3_HALF_WIDTH_RESIDUE  \
	(EXL3_HALF_WIDTH_SCALE / \
	 EXL3_HALF_BITS_PER_BIT) /* 16 K mod 16 of a half K */
#define EXL3_BITS_X2_K2 4u /* their bits_x2 */
#define EXL3_BITS_X2_K2_5 5u
#define EXL3_BITS_X2_K3 6u
#define EXL3_BITS_X2_K4 8u
/* The widths this build decodes, a row each, in the order every kernel family instantiates them:
 * ROW(the entries' width part, bits_x2, TC or NO_TC, ...), TC where the tensor-core MoE (kernel_exl3_tc_moe.cuh,
 * kernel_exl3_tcp_moe.cuh: SM_80 only, the TP route) has entries for the width: no K4 checkpoint fits the CMPs, so K4
 * takes the other families. ROW takes the arguments after the table's as its own (at least one, empty allowed):
 * EXL3_EVERY_WIDTH and EXL3_TC_WIDTH call X(width part, bits_x2, ...) for each row or each TC row. A width is one row
 * here and its two named constants; one outside the table is refused at the pack's open (pack.h). */
#define EXL3_WIDTHS(ROW, ...)                         \
	ROW(k2, EXL3_BITS_X2_K2, TC, __VA_ARGS__)     \
	ROW(k2_5, EXL3_BITS_X2_K2_5, TC, __VA_ARGS__) \
	ROW(k3, EXL3_BITS_X2_K3, TC, __VA_ARGS__)     \
	ROW(k4, EXL3_BITS_X2_K4, NO_TC, __VA_ARGS__)
#define EXL3_EVERY_WIDTH(width, bits_x2, tc, X, ...) \
	X(width, bits_x2, __VA_ARGS__)
#define EXL3_WIDTH_BIT(width, bits_x2, ...) | (1u << (bits_x2))
/* The widths this build decodes, a bit per bits_x2 */
#define EXL3_SUPPORTED_BITS_X2 \
	(0u EXL3_WIDTHS(EXL3_EVERY_WIDTH, EXL3_WIDTH_BIT, ))
#define EXL3_BITS_PER_BYTE 8u
#define EXL3_HALF_BYTES 2u
#define EXL3_WORD_BYTES 4u
#define EXL3_TILE_WORDS_A_HALF_BIT 4u /* 256 weights of half a bit */

/* The codebook of an EXL3 matrix: what its trellis states stand for. The bytes, tiles, rings, suh and svh are the
 * same for all; a matrix of WEIGHT_FORMAT_EXL3 is mul1, one of WEIGHT_FORMAT_EXL3_A4NX is A4NX, one of
 * WEIGHT_FORMAT_EXL3_FITQ is FITQ. Kernel records carry it (exl3_records.h) and the kernels' entries are stamped per
 * codebook.
 *   mul1: a 16-bit window of the ring a weight, cyclic (exl3_window_end), one FP16 value of the byte sum of its hash.
 *   A4NX: 64 states of 32 - 2 bits_x2 bits a tile, each the window ending at ring bit (s + 1) 2 bits_x2 with zeros
 *   before the tile (no wrap); state s's value c (0..3) is the sum of the two nibbles of byte c of s * 0x83DCD12D,
 *   less 15: an integer -15..15, the weight at input 2 t + (c & 1) + 8 (c >> 1), output g + 8 j of the tile for
 *   s = 2 (4 g + t) + j (the m16n8k16 A fragment, as mul1's order), and the weight is that integer times
 *   EXL3_A4NX_SCALE = 1 / sqrt(42.5). Stored widths 2, 2.5 and 3 (bits_x2 4, 5, 6).
 *   FITQ (FITQ 1.0's t2, t2p5, t3, FORMAT.md 6.2 of github.com/Morrowmake/fitq @ ab9047bd; the host's decoder is
 *   engine/formats/fitq/fitq_codes.h): a tile is one tail-biting ring of 64 steps of kS = 2 bits_x2 bits, MSB-first
 *   in its little-endian uint32 words; step t's 32-bit window ends just before ring bit (t + 1) kS (cyclic), and its
 *   value word r = (h & 0x87878787) x 0x11 + h, h = window x K[t % 4], holds values 4 t + v (byte v, 0..255) at the
 *   tile's output (4 t + v) / 16, input (4 t + v) % 16. The tile grid is EXL3's ([input/16][output/16], the FITQ
 *   file's row-major grid transposed at the map's making), suh and svh the FITQ sign vectors as FP16 +-1, and after
 *   svh FP32 row scales[output] (the record's unit times its FP16 s_row): weight = (q - 32347 / 256) row scale.
 *   Stored widths 2, 2.5 and 3 (t2, t2p5, t3: bits_x2 4, 5, 6).
 *   FITQ2 (FITQ 2.0; the host's decoder is engine/formats/fitq/fitq2_codes.h): tiles of 16 x 16 weights, each a ring
 *   with its plain bits behind it, value p of a tile at its output p / 16, input p % 16; plain8's tile is its 256
 *   bytes. They lie in the order the kernels read them, [output / 128][input / 128] cells of 8 x 8 tiles
 *   (engine/formats/fitq/fitq2_order.h), and behind them, in a pack as on a card, FP32 row scales[output], svh, suh.
 *   suh and svh as FITQ's; the row scales are unit x s_row / 128, both rotations' factors in them: weight = (value -
 *   the code's centre) row scale between rotations by whole-number H128. Its stored widths are the rows of
 *   EXL3_FITQ2_WIDTHS: a number a code, no count of bits. */
enum exl3_codebook {
	EXL3_CODEBOOK_MUL1 = 0,
	EXL3_CODEBOOK_A4NX = 1,
	EXL3_CODEBOOK_FITQ = 2,
	EXL3_CODEBOOK_FITQ2 = 3,
	EXL3_CODEBOOKS = 4
};
#define EXL3_A4NX_SCALE \
	0x1.3a261cp-3f /* 1 / sqrt(42.5) rounded to FP32 (0x3e1d130e) */
/* The A4NX widths this build decodes, in the order every kernel family instantiates them: ROW as EXL3_WIDTHS's */
#define EXL3_A4NX_WIDTHS(ROW, ...)                    \
	ROW(k2, EXL3_BITS_X2_K2, TC, __VA_ARGS__)     \
	ROW(k2_5, EXL3_BITS_X2_K2_5, TC, __VA_ARGS__) \
	ROW(k3, EXL3_BITS_X2_K3, TC, __VA_ARGS__)
#define EXL3_A4NX_SUPPORTED_BITS_X2 \
	(0u EXL3_A4NX_WIDTHS(EXL3_EVERY_WIDTH, EXL3_WIDTH_BIT, ))
/* FITQ's wide input rotation (its rot_in 1024, gate and up matrices alone): H1024 = H8 x H128 over each 1,024 inputs in
 * place of H128; the stored bytes are the same, the operand rows alone differ (WEIGHT_FORMAT_EXL3_FITQ_H1024) */
#define EXL3_FITQ_WIDE_ROTATION 1024u
/* FITQ's centre (32347 / 256, every SyAv code type's), its numerator, and a row scale's bytes */
#define EXL3_FITQ_CENTRE_NUMERATOR 32347
#define EXL3_FITQ_CENTRE_DENOMINATOR 256
#define EXL3_FITQ_ROW_SCALE_BYTES 4u
/* The FITQ widths this build decodes (t2, t2p5, t3), in the order every kernel family instantiates them */
#define EXL3_FITQ_WIDTHS(ROW, ...)                    \
	ROW(k2, EXL3_BITS_X2_K2, TC, __VA_ARGS__)     \
	ROW(k2_5, EXL3_BITS_X2_K2_5, TC, __VA_ARGS__) \
	ROW(k3, EXL3_BITS_X2_K3, TC, __VA_ARGS__)
#define EXL3_FITQ_SUPPORTED_BITS_X2 \
	(0u EXL3_FITQ_WIDTHS(EXL3_EVERY_WIDTH, EXL3_WIDTH_BIT, ))

/* FITQ2's stored widths, 1 + enum fitq2_code (engine/formats/fitq/fitq2_codes.h) with plain8 behind them, and the
 * uint32 words of a tile of each */
enum exl3_fitq2_width {
	EXL3_FITQ2_FQ0P5 = 1,
	EXL3_FITQ2_FQ0P75,
	EXL3_FITQ2_FQ1,
	EXL3_FITQ2_FQ1P25,
	EXL3_FITQ2_FQ1P5,
	EXL3_FITQ2_FQ1P75,
	EXL3_FITQ2_FQ2,
	EXL3_FITQ2_FQ2P5,
	EXL3_FITQ2_FQ3,
	EXL3_FITQ2_FQ3P5,
	EXL3_FITQ2_FQ4,
	EXL3_FITQ2_FQ4P5,
	EXL3_FITQ2_FQ5,
	EXL3_FITQ2_FQ5P5,
	EXL3_FITQ2_FQ6,
	EXL3_FITQ2_PLAIN8,
};
enum exl3_fitq2_tile_words {
	EXL3_FITQ2_WORDS_FQ0P5 = 4,
	EXL3_FITQ2_WORDS_FQ0P75 = 6,
	EXL3_FITQ2_WORDS_FQ1 = 8,
	EXL3_FITQ2_WORDS_FQ1P25 = 10,
	EXL3_FITQ2_WORDS_FQ1P5 = 12,
	EXL3_FITQ2_WORDS_FQ1P75 = 14,
	EXL3_FITQ2_WORDS_FQ2 = 16,
	EXL3_FITQ2_WORDS_FQ2P5 = 20,
	EXL3_FITQ2_WORDS_FQ3 = 24,
	EXL3_FITQ2_WORDS_FQ3P5 = 28,
	EXL3_FITQ2_WORDS_FQ4 = 32,
	EXL3_FITQ2_WORDS_FQ4P5 = 36,
	EXL3_FITQ2_WORDS_FQ5 = 40,
	EXL3_FITQ2_WORDS_FQ5P5 = 44,
	EXL3_FITQ2_WORDS_FQ6 = 48,
	EXL3_FITQ2_WORDS_PLAIN8 = 64,
};
/* The widths in the order every kernel family instantiates them: ROW(the entries' width part, the stored width, a
 * tile's words, ...). ROW takes the arguments after the table's as its own (at least one, empty allowed). */
#define EXL3_FITQ2_WIDTHS(ROW, ...)                                          \
	ROW(fq0p5, EXL3_FITQ2_FQ0P5, EXL3_FITQ2_WORDS_FQ0P5, __VA_ARGS__)    \
	ROW(fq0p75, EXL3_FITQ2_FQ0P75, EXL3_FITQ2_WORDS_FQ0P75, __VA_ARGS__) \
	ROW(fq1, EXL3_FITQ2_FQ1, EXL3_FITQ2_WORDS_FQ1, __VA_ARGS__)          \
	ROW(fq1p25, EXL3_FITQ2_FQ1P25, EXL3_FITQ2_WORDS_FQ1P25, __VA_ARGS__) \
	ROW(fq1p5, EXL3_FITQ2_FQ1P5, EXL3_FITQ2_WORDS_FQ1P5, __VA_ARGS__)    \
	ROW(fq1p75, EXL3_FITQ2_FQ1P75, EXL3_FITQ2_WORDS_FQ1P75, __VA_ARGS__) \
	ROW(fq2, EXL3_FITQ2_FQ2, EXL3_FITQ2_WORDS_FQ2, __VA_ARGS__)          \
	ROW(fq2p5, EXL3_FITQ2_FQ2P5, EXL3_FITQ2_WORDS_FQ2P5, __VA_ARGS__)    \
	ROW(fq3, EXL3_FITQ2_FQ3, EXL3_FITQ2_WORDS_FQ3, __VA_ARGS__)          \
	ROW(fq3p5, EXL3_FITQ2_FQ3P5, EXL3_FITQ2_WORDS_FQ3P5, __VA_ARGS__)    \
	ROW(fq4, EXL3_FITQ2_FQ4, EXL3_FITQ2_WORDS_FQ4, __VA_ARGS__)          \
	ROW(fq4p5, EXL3_FITQ2_FQ4P5, EXL3_FITQ2_WORDS_FQ4P5, __VA_ARGS__)    \
	ROW(fq5, EXL3_FITQ2_FQ5, EXL3_FITQ2_WORDS_FQ5, __VA_ARGS__)          \
	ROW(fq5p5, EXL3_FITQ2_FQ5P5, EXL3_FITQ2_WORDS_FQ5P5, __VA_ARGS__)    \
	ROW(fq6, EXL3_FITQ2_FQ6, EXL3_FITQ2_WORDS_FQ6, __VA_ARGS__)          \
	ROW(plain8, EXL3_FITQ2_PLAIN8, EXL3_FITQ2_WORDS_PLAIN8, __VA_ARGS__)
#define EXL3_FITQ2_WORDS_OF(width, stored, words, value) \
	(value) == (uint32_t)(stored) ? (uint32_t)(words):

/* bits_x2 of a stored width; 0 for a value that is no width the format defines (whole 1-8, half 1.5-7.5) */
EXL3_WIDTH_FUNCTION uint32_t exl3_bits_x2(uint32_t stored_width)
{
	if (stored_width >= 1u && stored_width <= EXL3_WHOLE_WIDTH_MOST)
		return EXL3_HALF_BITS_PER_BIT * stored_width;
	if (stored_width % EXL3_HALF_WIDTH_SCALE == EXL3_HALF_WIDTH_RESIDUE &&
	    stored_width < EXL3_WHOLE_WIDTH_MOST * EXL3_HALF_WIDTH_SCALE)
		return stored_width / EXL3_HALF_WIDTH_RESIDUE;
	return 0;
}

EXL3_WIDTH_FUNCTION bool exl3_width_supported(uint32_t stored_width)
{
	const uint32_t bits_x2 = exl3_bits_x2(stored_width);
	return bits_x2 != 0 && ((EXL3_SUPPORTED_BITS_X2 >> bits_x2) & 1u) != 0;
}

/* The uint32 words of a 16 x 16 tile of a codebook's stored width: every trellis has a whole number of them, 8 a bit of
 * a weight. 0 for a value that is no width of the codebook's */
EXL3_WIDTH_FUNCTION uint32_t exl3_tile_words(uint32_t codebook,
					     uint32_t stored_width)
{
	return codebook == EXL3_CODEBOOK_FITQ2 ?
		       (EXL3_FITQ2_WIDTHS(EXL3_FITQ2_WORDS_OF,
					  stored_width) 0u) :
		       exl3_bits_x2(stored_width) * EXL3_TILE_WORDS_A_HALF_BIT;
}

/* A stored width the codebook's entries decode: every EXL3 width for mul1, 2, 2.5 and 3 for A4NX and FITQ, every one
 * of FITQ2's */
EXL3_WIDTH_FUNCTION bool exl3_codebook_width_supported(uint32_t codebook,
						       uint32_t stored_width)
{
	const uint32_t bits_x2 = exl3_bits_x2(stored_width);
	return codebook == EXL3_CODEBOOK_MUL1 ?
		       exl3_width_supported(stored_width) :
	       codebook == EXL3_CODEBOOK_A4NX ?
		       bits_x2 != 0 &&
			       ((EXL3_A4NX_SUPPORTED_BITS_X2 >> bits_x2) &
				1u) != 0 :
	       codebook == EXL3_CODEBOOK_FITQ ?
		       bits_x2 != 0 &&
			       ((EXL3_FITQ_SUPPORTED_BITS_X2 >> bits_x2) &
				1u) != 0 :
		       codebook == EXL3_CODEBOOK_FITQ2 &&
			       exl3_tile_words(codebook, stored_width) != 0;
}

/* The bytes after a matrix's suh and svh: FITQ's and FITQ2's FP32 row scales[output], none for mul1 and A4NX */
EXL3_WIDTH_FUNCTION uint64_t exl3_row_scale_bytes(uint32_t codebook,
						  uint64_t outputs)
{
	return codebook == EXL3_CODEBOOK_FITQ ||
			       codebook == EXL3_CODEBOOK_FITQ2 ?
		       outputs * EXL3_FITQ_ROW_SCALE_BYTES :
		       0u;
}

/* The bytes of inputs x outputs weights (inputs, outputs whole tiles): of a trellis of bits_x2, and of tiles of
 * tile_words. The kernels take the first, whose instructions do not change with the second. */
EXL3_WIDTH_FUNCTION uint64_t exl3_code_bytes(uint64_t inputs, uint64_t outputs,
					     uint32_t bits_x2)
{
	return inputs * outputs /
	       ((uint64_t)EXL3_HALF_BITS_PER_BIT * EXL3_BITS_PER_BYTE) *
	       bits_x2;
}
EXL3_WIDTH_FUNCTION uint64_t exl3_tiles_bytes(uint64_t inputs, uint64_t outputs,
					      uint32_t tile_words)
{
	return inputs * outputs / ((uint64_t)EXL3_TILE * EXL3_TILE) *
	       tile_words * EXL3_WORD_BYTES;
}

#define EXL3_MATRIX_SLICE_BYTES 32u

/* Rows are input channels and columns are output channels. Origins and extents
 * preserve whole independent 128-channel transforms. Packed codes remain
 * [input/16][output/16][16*K] uint16, followed by suh[input], svh[output] (FITQ: and its row scales[output]). */
struct exl3_matrix_slice {
	uint32_t input_size;
	uint32_t output_size;
	uint32_t input_begin;
	uint32_t input_count;
	uint32_t output_begin;
	uint32_t output_count;
	uint32_t bits_per_weight;
	uint32_t reserved_zero;
};

struct exl3_slice_sizes {
	uint64_t source_bytes;
	uint64_t packed_bytes;
};

/* Where a copied slice holds its suh. A card's FITQ matrices hold it last, behind their row scales and svh: all that
 * the products read then lies at the same place with it or without. A layer's gate and up matrices may all hold the
 * same one: a card then keeps it once, in one of them, and the others leave it out (the TC MoE's records'
 * gate_up_suh_offset). */
enum exl3_input_scales {
	EXL3_INPUT_SCALES_IN_PLACE =
		0, /* as the source: behind the trellis, FITQ2's last */
	EXL3_INPUT_SCALES_LAST = 1, /* behind the row scales, then svh */
	EXL3_INPUT_SCALES_LEFT_OUT = 2,
	EXL3_INPUT_SCALES_PLACES = 3
};

#ifndef __CUDACC__ /* the host's: a matrix's slices and its stored byte count */
/* Validate before allocation. Refusal leaves sizes_out unchanged. Input shapes
 * must be positive, transform-aligned, a supported width. Both origins/counts must fit their
 * full dimensions; zero counts and nonzero reserved fields are refused. */
MUST_CHECK result_status
exl3_matrix_slice_prepare(const struct exl3_matrix_slice *slice,
			  struct exl3_slice_sizes *sizes_out);

/* Lossless CPU load-time copy, with no decode, floating arithmetic or allocation.
 * Source/destination extents describe valid host objects and must not overlap.
 * Entire sources are required; destination may have extra untouched capacity.
 * This validates the description and bounds before writing. It does not verify
 * model provenance, finite scale domains or source hashes: the loader owns them.
 * Arena placement/padding to the engine's matrix alignment remains caller-owned. */
MUST_CHECK result_status exl3_matrix_slice_copy(
	const struct exl3_matrix_slice *slice, const void *source,
	size_t source_bytes, void *destination, size_t destination_bytes);
/* The two for a codebook's matrix (enum exl3_codebook) at its stored width: FITQ's and FITQ2's row scales sliced with
 * svh; mul1 and A4NX as above */
MUST_CHECK result_status exl3_codebook_slice_prepare(
	const struct exl3_matrix_slice *slice, uint32_t codebook,
	struct exl3_slice_sizes *sizes_out);
MUST_CHECK result_status exl3_codebook_slice_copy(
	const struct exl3_matrix_slice *slice, uint32_t codebook,
	const void *source, size_t source_bytes, void *destination,
	size_t destination_bytes);
/* The two with the slice's suh in place, last or left out (enum exl3_input_scales). Left out, or last with input_scales
 * (else NULL): the slice's suh must be input_scales' bytes (FP16 [input_count]), those the other matrices are read
 * with: STATUS_UNSUPPORTED when they differ, nothing written. */
MUST_CHECK result_status exl3_placed_slice_prepare(
	const struct exl3_matrix_slice *slice, uint32_t codebook,
	enum exl3_input_scales place, struct exl3_slice_sizes *sizes_out);
MUST_CHECK result_status
exl3_placed_slice_copy(const struct exl3_matrix_slice *slice, uint32_t codebook,
		       enum exl3_input_scales place, const void *input_scales,
		       const void *source, size_t source_bytes,
		       void *destination, size_t destination_bytes);

_Static_assert(sizeof(struct exl3_matrix_slice) == EXL3_MATRIX_SLICE_BYTES,
	       "EXL3 matrix slice ABI");
MUST_CHECK result_status exl3_stored_byte_count(
	const struct matrix_shape_record *shape, uint64_t *byte_count_out);
/* The same bytes as exl3_stored_byte_count, for the A4NX widths only: what it refuses is refused alike, and then
 * another EXL3 width is STATUS_UNSUPPORTED */
MUST_CHECK result_status exl3_a4nx_stored_byte_count(
	const struct matrix_shape_record *shape, uint64_t *byte_count_out);
/* mul1's bytes and the FP32 row scales, for the FITQ widths only (as A4NX's: another width is STATUS_UNSUPPORTED) */
MUST_CHECK result_status exl3_fitq_stored_byte_count(
	const struct matrix_shape_record *shape, uint64_t *byte_count_out);
/* The same for FITQ2's stored widths; any other is STATUS_INVALID_ARGUMENT */
MUST_CHECK result_status exl3_fitq2_stored_byte_count(
	const struct matrix_shape_record *shape, uint64_t *byte_count_out);

/* Whether a format is an EXL3 trellis (mul1, A4NX or FITQ), its codebook (EXL3_CODEBOOKS for any other) and its input
 * rotation where it is not the H128 of every trellis (else 0): the format's entry (weight_format_seam.h) */
bool exl3_format_is_trellis(enum weight_format_code format);
uint32_t exl3_codebook_of_format(enum weight_format_code format);
uint32_t exl3_rotation_of_format(enum weight_format_code format);
/* How a layer's EXL3 matrices lie on a card, each field 0 or 1. The plan that places them keeps it, one a layer: the
 * load writes by it and every call's entries (exl3_tc.h) take it from there; no reader works it out of the codebook.
 * Which order a codebook's kernels read is its row's (engine/library/exl3/exl3_codebooks.h; exl3_card_order_of). */
struct exl3_card_order {
	uint32_t suh_last; /* the suh behind the svh (EXL3_INPUT_SCALES_LAST); 0 behind the trellis, as the source */
	uint32_t lane_stream; /* the trellis words repacked at load (exl3_tc_lane_stream_prepare); 0 as the source */
};
/* Where a card's matrix in that order holds its suh: behind its trellis, or behind the row scales and svh too */
uint64_t exl3_card_suh_offset(struct exl3_card_order order, uint32_t codebook,
			      uint64_t inputs, uint64_t outputs,
			      uint32_t stored_width);
/* Where a stored matrix (a pack's) holds its suh: behind its tiles; FITQ2's, whose pack is made at load, where a card's
 * holds it */
uint64_t exl3_stored_suh_offset(uint32_t codebook, uint64_t inputs,
				uint64_t outputs, uint32_t stored_width);
/* The weight format of a codebook at an input rotation (0: the H128 of every trellis), WEIGHT_FORMAT_NONE for none */
enum weight_format_code exl3_format_of_rotation(uint32_t codebook,
						uint32_t input_rotation);
#endif

#endif
