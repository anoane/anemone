/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_exl3_tc.cuh: the device arithmetic of the routed experts of one EXL3 layer (the first model's) on the tensor
 * cores, one TP rank's intermediate slice: a native rewrite of GNmac's MoE (Morrowmake's `moe_out_v2_try`, a0c57b5,
 * served by GNmac's variant dsv41_moe_v2try for every call of 1 to 64 rows; its arithmetic is Curtis's tc-moe
 * `moe_out_v2`, 88eb6e1), bitwise the original's (GNmac port runs tcmoe01/02). Two kernel sets include it: the
 * engine's (kernel_exl3_tc_moe.cuh, from the router's job table, exl3_tc_records.h) and the original-API harness's
 * (GNmac's kernel_exl3_tc_moe.cuh, which also routes).
 *
 * Shapes: hidden 5,120; rank intermediate 640 or 512 (the 640/640/512/512 split of 2,304); K2, K2.5, K3 or K4
 * (bits_x2 4, 5, 6, 8; a half K's ring as exl3_records.h); the mul1 codebook. A matrix is EXL3: tiles
 * [input/16][output/16][8 bits_x2] 16-bit words, FP16 suh[input] and svh[output]; y = svh * H128(W^T H128(suh * x)).
 *
 * Arithmetic (the order is the contract; a row never depends on another row):
 *   1. gate/up operand: x * suh and H128 in FP64, rounded once to FP32; one power of two 2^e per row and scale group
 *      puts the group's peak in [2^14, 2^15); hi = f16(v 2^e), lo = f16(v 2^e - hi), stored in the MMA B lane order.
 *   2. products: m16n8k16 FP16 MMAs, A = decoded weights (exact FP16), B = 4 rows' hi and 4 rows' lo; each k16 MMA
 *      starts from C = 0 and is added in FP32 in increasing k inside a K slice; a slice's (hi + lo) 2^-e is stored.
 *   3. activation (FP64): gate and up slices summed in slice order (slice 0 taken as it is), H128, * svh, the SwiGLU
 *      limit, SiLU(gate) * up, * down suh, H128; the down operand as in 1 with one 2^e per row.
 *   4. down products as 2; combine (FP64): slices summed, H128, * svh, one FMA a route in route order, then FP32.
 * Experimental INT8 forms of A4NX (exl3_tc_records.h enum exl3_tc_form; base forms only): 1 and 3 store signed bytes
 * q = rint(v 127 / peak) of the group's or row's peak (I8X2 a second plane of the remainder times 254), the step in
 * the 2^-e slot; 2 and 4 are m16n8k16 u8 x s8 MMAs of the values plus 15 with s32 sums over the K slice in place, each
 * B column's sum of q (dp4a over its lanes) times 15 taken off, times the step, EXL3_A4NX_SCALE; I8's one plane puts
 * 8 rows in a B tile (one MMA where the hi/lo forms take two); I8_SPLIT's two MMAs take the hashes' bytes (16 hi + lo)
 * and their high nibbles (16 hi) as they are, less decode work, I8's sums exactly: S(16 hi + lo) - 15 S(16 hi) / 16.
 * Schedule (moe_out_v2_try's): 8-tile column groups, each warp's trellis words through its own cp.async shared ring
 * (16-byte aligned trellis), two product blocks a multiprocessor, the activation's partials 8 slices at a time, one
 * operand block per (pair, projection).
 */
#ifndef KERNEL_EXL3_TC_CUH
#define KERNEL_EXL3_TC_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "exl3_tc_records.h" /* enum exl3_tc_form */
#include "kernel_exl3_ring.cuh" /* the A4NX codebook's lane window and fragment */

#define TC_MOE_HIDDEN 5120
#define TC_MOE_TRANSFORM 128                 /* the H128 block */
#define TC_MOE_TILE 16                       /* an EXL3 tile side, the MMA k step */
#define TC_MOE_TILE_ROWS 8                   /* rows of one route tile: two n8 groups of 4 rows (hi and lo) */
#define TC_MOE_MOST_ASSIGNMENTS 1024
#define TC_MOE_MOST_EXPERTS 4096
#define TC_MOE_PROJECTIONS 3                 /* gate, up, down */
#define TC_MOE_ROUTE_THREADS 640             /* 20 warps: two H128 blocks of the hidden row each */
#define TC_MOE_LANE_THREADS 256
#define TC_MOE_COLUMN_TILES 8                /* n16 output tiles of one warp item */
#define TC_MOE_PREFETCH_STEPS 3              /* k steps prefetched to L2 ahead of the decode (register path) */
#define TC_MOE_RING_STAGES 4                 /* k steps of a warp's ring: 3 in flight while one decodes */
#define TC_MOE_RING_LEAST_STEP_BYTES 384     /* a k step of fewer trellis bytes keeps the register path */
#define TC_MOE_RING_MOST_BLOCK_BYTES 65536   /* stages halve while a block's rings exceed this */
#define TC_MOE_ACTIVATION_CHUNK 8            /* gate/up slice partials in flight at once in the activation */
#define TC_MOE_LONG_ASSIGNMENTS 160          /* from here: long gate/up slices and one down slice */
#define TC_MOE_COMBINE_MOST_THREADS 1024
#define TC_MOE_WARP 32
#define TC_MOE_FULL_MASK 0xffffffffu
#define TC_MOE_LANE_MASK (TC_MOE_WARP - 1)
#define TC_MOE_LAST_LANE (TC_MOE_WARP - 1)
#define TC_MOE_WARP_SHIFT 5
#define TC_MOE_HALF_WARP 16                  /* a warp reduction's first butterfly distance */
#define TC_MOE_LANE_VALUES 4                 /* a lane's values of an H128 block: lane + 32 i */
#define TC_MOE_TRANSFORM_SCALE 0.08838834764831844055 /* 1/sqrt(128) rounded to FP64 */
#define TC_MOE_OPERAND_BLOCKS 2              /* H128 blocks a warp of an operand row */
#define TC_MOE_OPERAND_PROJECTIONS 2         /* a pair's operand rows: gate and up */
#define TC_MOE_HI_LO_ROWS 2                  /* an operand row's FP16 hi and lo rows */
#define TC_MOE_FLOAT_BIAS 127
#define TC_MOE_MANTISSA_BITS 23
#define TC_MOE_PEAK_EXPONENT 141             /* 127 + 14: a group peak's biased exponent in [2^14, 2^15) */
#define TC_MOE_MOST_EXPONENT 126             /* 2^e and 2^-e stay normal */
#define TC_MOE_STEP_MASK (TC_MOE_TILE - 1)   /* k within its k step */
#define TC_MOE_HALF_STEP_MASK 7
#define TC_MOE_HALF_STEP_SHIFT 3
#define TC_MOE_LANE_STEP_VALUES 4            /* a lane's k values of a step: 2 t, 2 t + 1, 2 t + 8, 2 t + 9 */
/* the codec: a tile's trellis ring and a lane's 16-bit states (bits_x2: twice a weight's bits) */
#define TC_MOE_BITS_SCALE 2                  /* bits_x2 a weight's bit */
/* a tile's ring (256 weights) a bits_x2: its bits, 32-bit words and halfwords */
#define TC_MOE_RING_BITS_A_BITS_X2 128
#define TC_MOE_RING_WORDS_A_BITS_X2 4
#define TC_MOE_TILE_HALFWORDS_A_BITS_X2 8
#define TC_MOE_LANE_HALF_BITS 4              /* an odd bits_x2's half bits before a lane's window */
#define TC_MOE_STATE_BITS 16                 /* a trellis state */
#define TC_MOE_STATE_MASK 0xffffu
#define TC_MOE_WORD_BITS 32
#define TC_MOE_WORD_BIT_MASK (TC_MOE_WORD_BITS - 1)
#define TC_MOE_WORD_SHIFT 5
#define TC_MOE_STATE_SHIFT (TC_MOE_WORD_BITS - TC_MOE_STATE_BITS) /* a state at a word's top */
#define TC_MOE_MUL1_MULTIPLIER 0x83DCD12Du   /* the mul1 hash */
#define TC_MOE_BYTE_ONES 0x01010101u         /* dp4a's byte sum */
#define TC_MOE_MUL1_ACCUMULATOR 0x6400u      /* FP16 1024 */
#define TC_MOE_LOW_HALVES 0x5410             /* __byte_perm: two words' low halves */
#define TC_MOE_MUL1_SCALE 0x1eee1eeeu        /* FP16 pairs */
#define TC_MOE_MUL1_BIAS 0xc931c931u
/* the m16n8k16 lanes: lane = 4 g + t (g its column, t its quad); d0, d1: output g, d2, d3: output g + 8 */
#define TC_MOE_QUAD_MASK 3
#define TC_MOE_COLUMN_SHIFT 2
#define TC_MOE_MMA_RESULTS 4
#define TC_MOE_LANE_COLUMNS 2                /* columns 2 t and 2 t + 1 of an n8 group */
#define TC_MOE_OUTPUT_HALVES 2               /* outputs g and g + 8 */
#define TC_MOE_HALF_OUTPUTS 8
#define TC_MOE_GROUP_ROWS 4                  /* an n8 group: 4 rows' hi (columns 0 to 3), then lo */
#define TC_MOE_GROUP_ROW_MASK (TC_MOE_GROUP_ROWS - 1)
#define TC_MOE_LO_COLUMN_SHIFT 2             /* column / 4: 0 hi, 1 lo */
#define TC_MOE_ROUTE_GROUPS 2                /* n8 groups of a route tile */
#define TC_MOE_HI_QUADS 2                    /* quads 0 and 1 hold hi sums, quad + 2 their lo */
#define TC_MOE_LO_PARTNER 2                  /* the lane xor of a hi sum's lo */
#define TC_MOE_PAIRED_SLICES 2               /* an item of two slices */
#define TC_MOE_STEP_UINT2 4                  /* uint2 of a hi or lo row's k step */
#define TC_MOE_CHUNK_BYTES 16                /* a cp.async chunk of a ring stage */
#define TC_MOE_WORD_BYTES 4
#define TC_MOE_HALFWORD_BYTES 2
#define TC_MOE_WORD_HALFWORDS 2
#define TC_MOE_HALFWORD_BITS 16
#define TC_MOE_PREFETCH_LINE_BYTES 128       /* a lane's L2 prefetch */
#define TC_MOE_RING_OPEN_STAGES 2            /* the stage read and the stage refilled */
#define TC_MOE_RING_HALVING 2
/* the INT8 forms (enum exl3_tc_form): a byte's largest magnitude, I8X2's second plane over the remainder, the A4NX
 * nibble sums' offset (a value plus 15), a column's lanes (quad 0 to 3), a lane's B words of a row's k step */
#define TC_MOE_INT8_MOST 127
#define TC_MOE_INT8_MOST_FLOAT 127.0f
#define TC_MOE_I8X2_SECOND 254
#define TC_MOE_I8X2_SECOND_FLOAT 254.0f
#define TC_MOE_A4NX_VALUE_OFFSET 15
#define TC_MOE_QUAD_LANES 4
#define TC_MOE_STEP_INT8_WORDS 4
#define TC_MOE_HIGH_NIBBLES \
	0xF0F0F0F0u /* I8_SPLIT: a hash byte's high nibble in place, 16 times it */
#define TC_MOE_HIGH_NIBBLE_SCALE 16
/* the A fragment's registers a0 (output g, inputs 2 t, 2 t + 1), a1 (output g + 8), a2 (inputs + 8), a3 (both), and
 * a lane's eight trellis states by the register pair they make (tc_moe_fragment's value order) */
enum tc_moe_fragment_word { TC_MOE_A0, TC_MOE_A1, TC_MOE_A2, TC_MOE_A3, TC_MOE_FRAGMENT_WORDS };
enum tc_moe_lane_state {
	TC_MOE_A0_FIRST,
	TC_MOE_A0_SECOND,
	TC_MOE_A2_FIRST,
	TC_MOE_A2_SECOND,
	TC_MOE_A1_FIRST,
	TC_MOE_A1_SECOND,
	TC_MOE_A3_FIRST,
	TC_MOE_A3_SECOND,
	TC_MOE_LANE_STATES
};

/* Per local expert and projection: the trellis, suh and svh device addresses (uint64 [experts][3][3]) and the
 * shape words {input, output, bits_x2, codebook} (int64 [experts][3][4]), the original op's packed tables. */
/* ---- the codec: a lane's eight trellis states of one 16x16 tile (its ring window), the mul1 values ---- */

/* A4NX's lane window is 32 bits: two words hold it (codebook EXL3_CODEBOOK_A4NX; exl3_a4nx_lane_begin) */
#define TC_MOE_A4NX_LOAD_WORDS 2
template <int bits_x2, int codebook = EXL3_CODEBOOK_MUL1> struct tc_moe_ring {
	static constexpr int whole = bits_x2 / TC_MOE_BITS_SCALE;
	static constexpr bool odd = (bits_x2 & 1) != 0;
	static constexpr int ring_bits = TC_MOE_RING_BITS_A_BITS_X2 * bits_x2;
	static constexpr int words = TC_MOE_RING_WORDS_A_BITS_X2 * bits_x2;
	static constexpr int tile_halfwords = TC_MOE_TILE_HALFWORDS_A_BITS_X2 * bits_x2;
	__host__ __device__ static constexpr int relative(int state)
	{
		return state * whole + (odd ? (state + 1) / TC_MOE_BITS_SCALE : 0);
	}
	static constexpr int window_bits = relative(TC_MOE_LANE_STATES - 1) + TC_MOE_STATE_BITS;
	static constexpr int window_words = (window_bits + TC_MOE_WORD_BITS - 1) / TC_MOE_WORD_BITS;
	/* the largest in-word start over the 32 lanes' fixed window starts (bits_x2 6: 2 words, not 3) */
	__host__ __device__ static constexpr int most_lane_shift()
	{
		int peak = 0;
		for (int lane = 0; lane < TC_MOE_WARP; lane++) {
			int start = (TC_MOE_LANE_STATES * lane + 1) * whole +
				    (odd ? TC_MOE_LANE_HALF_BITS * lane : 0) - TC_MOE_STATE_BITS;
			if (start < 0)
				start += ring_bits;
			peak = (start & TC_MOE_WORD_BIT_MASK) > peak ? (start & TC_MOE_WORD_BIT_MASK) : peak;
		}
		return peak;
	}
	static constexpr int load_words =
		codebook == EXL3_CODEBOOK_A4NX ?
			TC_MOE_A4NX_LOAD_WORDS :
			(most_lane_shift() + window_bits + TC_MOE_WORD_BITS -
			 1) / TC_MOE_WORD_BITS;
	static_assert(load_words <= words, "the window fits the ring");
};

/* A lane's window words, the members 4823caa8's (any other changes mul1's instructions); A4NX's lane mask is
 * tc_moe_a4nx_mask's */
template <int bits_x2, int codebook = EXL3_CODEBOOK_MUL1> struct tc_moe_window {
	int word[tc_moe_ring<bits_x2, codebook>::load_words];
	int shift;
	__device__ __forceinline__ explicit tc_moe_window(int lane)
	{
		typedef tc_moe_ring<bits_x2, codebook> ring;
		int start = (TC_MOE_LANE_STATES * lane + 1) * ring::whole +
			    (ring::odd ? TC_MOE_LANE_HALF_BITS * lane : 0) - TC_MOE_STATE_BITS;
		if (start < 0)
			start += ring::ring_bits;
		if constexpr (codebook == EXL3_CODEBOOK_A4NX)
			start = (int)exl3_a4nx_lane_begin((uint32_t)lane,
							  (uint32_t)bits_x2);
		shift = start & TC_MOE_WORD_BIT_MASK;
		int index = start >> TC_MOE_WORD_SHIFT;
#pragma unroll
		for (int load = 0; load < ring::load_words; load++) {
			word[load] = index;
			index = index + 1 == ring::words ? 0 : index + 1;
		}
	}
};

template <int offset, int window_words>
__device__ __forceinline__ uint32_t
tc_moe_state(const uint32_t (&window)[window_words])
{
	constexpr int word = offset >> TC_MOE_WORD_SHIFT, bit = offset & TC_MOE_WORD_BIT_MASK;
	if constexpr (bit <= TC_MOE_STATE_SHIFT)
		return (window[word] >> (TC_MOE_STATE_SHIFT - bit)) & TC_MOE_STATE_MASK;
	else
		return __funnelshift_l(window[word + 1], window[word], bit) >> TC_MOE_STATE_SHIFT;
}

/* Two mul1 values as an FP16 pair (low half the first): the byte sum of the hash in the mantissa of 1024 (the dp4a
 * accumulator 0x6400, exact), then one FP16 FMA, round to nearest. */
__device__ __forceinline__ uint32_t tc_moe_mul1_pair(uint32_t first, uint32_t second)
{
	const uint32_t sum_first = __dp4a(first * TC_MOE_MUL1_MULTIPLIER, TC_MOE_BYTE_ONES, TC_MOE_MUL1_ACCUMULATOR);
	const uint32_t sum_second = __dp4a(second * TC_MOE_MUL1_MULTIPLIER, TC_MOE_BYTE_ONES, TC_MOE_MUL1_ACCUMULATOR);
	const uint32_t packed = __byte_perm(sum_first, sum_second, TC_MOE_LOW_HALVES);
	const uint32_t scale = TC_MOE_MUL1_SCALE, bias = TC_MOE_MUL1_BIAS;
	const __half2 value = __hfma2(*(const __half2 *)&packed, *(const __half2 *)&scale, *(const __half2 *)&bias);
	return *(const uint32_t *)&value;
}

/* A lane's eight values as the m16n8k16 A fragment of W^T (fragment row = tile column = output, fragment column =
 * tile row = k): value j sits at tile row 2 (lane % 4) + j % 2 + 8 ((j / 2) % 2), column lane / 4 + 8 (j / 4), so
 * the fragment's register pairs are values (0,1), (4,5), (2,3), (6,7). */
template <int bits_x2>
__device__ __forceinline__ void tc_moe_fragment(const uint32_t (&words)[tc_moe_ring<bits_x2>::load_words], int shift,
						uint32_t (&fragment)[TC_MOE_FRAGMENT_WORDS])
{
	typedef tc_moe_ring<bits_x2> ring;
	uint32_t window[ring::window_words];
#pragma unroll
	for (int index = 0; index < ring::window_words; index++) {
		const uint32_t next = index + 1 < ring::load_words ? words[index + 1] : 0u;
		window[index] = __funnelshift_l(next, words[index], shift);
	}
	uint32_t state[TC_MOE_LANE_STATES];
	state[TC_MOE_A0_FIRST] = tc_moe_state<ring::relative(TC_MOE_A0_FIRST), ring::window_words>(window);
	state[TC_MOE_A0_SECOND] = tc_moe_state<ring::relative(TC_MOE_A0_SECOND), ring::window_words>(window);
	state[TC_MOE_A2_FIRST] = tc_moe_state<ring::relative(TC_MOE_A2_FIRST), ring::window_words>(window);
	state[TC_MOE_A2_SECOND] = tc_moe_state<ring::relative(TC_MOE_A2_SECOND), ring::window_words>(window);
	state[TC_MOE_A1_FIRST] = tc_moe_state<ring::relative(TC_MOE_A1_FIRST), ring::window_words>(window);
	state[TC_MOE_A1_SECOND] = tc_moe_state<ring::relative(TC_MOE_A1_SECOND), ring::window_words>(window);
	state[TC_MOE_A3_FIRST] = tc_moe_state<ring::relative(TC_MOE_A3_FIRST), ring::window_words>(window);
	state[TC_MOE_A3_SECOND] = tc_moe_state<ring::relative(TC_MOE_A3_SECOND), ring::window_words>(window);
	fragment[TC_MOE_A0] = tc_moe_mul1_pair(state[TC_MOE_A0_FIRST], state[TC_MOE_A0_SECOND]);
	fragment[TC_MOE_A1] = tc_moe_mul1_pair(state[TC_MOE_A1_FIRST], state[TC_MOE_A1_SECOND]);
	fragment[TC_MOE_A2] = tc_moe_mul1_pair(state[TC_MOE_A2_FIRST], state[TC_MOE_A2_SECOND]);
	fragment[TC_MOE_A3] = tc_moe_mul1_pair(state[TC_MOE_A3_FIRST], state[TC_MOE_A3_SECOND]);
}

/* A4NX's lane mask: lane 0's bits before the tile zeroed (exl3_a4nx_lane_window) */
template <int bits_x2>
__device__ __forceinline__ uint32_t tc_moe_a4nx_mask(int lane)
{
	return exl3_a4nx_lane_window(TC_MOE_FULL_MASK, (uint32_t)lane,
				     (uint32_t)bits_x2);
}

/* A4NX's four registers from the lane's two words (its window from `shift`, lane 0's masked): kernel_exl3_ring.cuh */
template <int bits_x2>
__device__ __forceinline__ void
tc_moe_a4nx_fragment(const uint32_t (&words)[TC_MOE_A4NX_LOAD_WORDS], int shift,
		     uint32_t mask, uint32_t (&fragment)[TC_MOE_FRAGMENT_WORDS])
{
	exl3_a4nx_fragment(
		__funnelshift_l(words[1], words[0], (uint32_t)shift) & mask,
		(uint32_t)bits_x2, fragment);
}

/* An INT8 form's u8 A fragment: a0 output g's and a1 output g + 8's four values plus 15 (0 to 30), byte c the value
 * of tc_moe_fragment's k order 2 t, 2 t + 1, 2 t + 8, 2 t + 9: the k order of the lane's four B bytes (u8 x s8
 * m16n8k16: row g, then g + 8, k 4 t to 4 t + 3) */
template <int bits_x2>
__device__ __forceinline__ void
tc_moe_a4nx_bytes(const uint32_t (&words)[TC_MOE_A4NX_LOAD_WORDS], int shift,
		  uint32_t mask, uint32_t (&fragment)[TC_MOE_FRAGMENT_WORDS])
{
	const uint32_t window =
		__funnelshift_l(words[1], words[0], (uint32_t)shift) & mask;
	fragment[TC_MOE_A0] = exl3_a4nx_nibble_sums(
		exl3_a4nx_state(window, false, (uint32_t)bits_x2));
	fragment[TC_MOE_A1] = exl3_a4nx_nibble_sums(
		exl3_a4nx_state(window, true, (uint32_t)bits_x2));
}

/* I8_SPLIT's u8 A fragments: a0 and a1 the two states' hashes, whose bytes are 16 hi + lo of each value (the MMA
 * with B: the sums of 16 hi + lo), a2 and a3 their high nibbles in place (16 hi: the sums of 16 hi) */
template <int bits_x2>
__device__ __forceinline__ void
tc_moe_a4nx_hash_bytes(const uint32_t (&words)[TC_MOE_A4NX_LOAD_WORDS],
		       int shift, uint32_t mask,
		       uint32_t (&fragment)[TC_MOE_FRAGMENT_WORDS])
{
	const uint32_t window =
		__funnelshift_l(words[1], words[0], (uint32_t)shift) & mask;
	fragment[TC_MOE_A0] =
		exl3_a4nx_state(window, false, (uint32_t)bits_x2) *
		EXL3_A4NX_MULTIPLIER;
	fragment[TC_MOE_A1] = exl3_a4nx_state(window, true, (uint32_t)bits_x2) *
			      EXL3_A4NX_MULTIPLIER;
	fragment[TC_MOE_A2] = fragment[TC_MOE_A0] & TC_MOE_HIGH_NIBBLES;
	fragment[TC_MOE_A3] = fragment[TC_MOE_A1] & TC_MOE_HIGH_NIBBLES;
}

/* H128 of a warp's 128 values (lane holds lane + 32 i) in FP64: butterflies over the lanes, then over i, then the
 * scale 1/sqrt(128) rounded to FP64. */
__device__ __forceinline__ void tc_moe_hadamard(double (&value)[TC_MOE_LANE_VALUES], int lane)
{
#pragma unroll
	for (int distance = 1; distance < TC_MOE_WARP; distance <<= 1) {
		const bool upper = (lane & distance) != 0;
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			const double other = __shfl_xor_sync(TC_MOE_FULL_MASK, value[index], distance);
			value[index] = upper ? __dsub_rn(other, value[index]) : __dadd_rn(value[index], other);
		}
	}
#pragma unroll
	for (int distance = 1; distance < TC_MOE_LANE_VALUES; distance <<= 1) {
		double next[TC_MOE_LANE_VALUES];
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			const double other = value[index ^ distance];
			next[index] = (index & distance) ?
					      __dsub_rn(other, value[index]) :
					      __dadd_rn(value[index], other);
		}
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
			value[index] = next[index];
	}
#pragma unroll
	for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
		value[index] = __dmul_rn(value[index], TC_MOE_TRANSFORM_SCALE);
}

/* ---- B operands: FP16 hi and lo rows in MMA lane order, one 2^-e per (row, slice) ---- */

/* Lane order of a K-long row: k step k / 16, then lane t's k values 2t, 2t + 1, 2t + 8, 2t + 9. */
__device__ __forceinline__ int64_t tc_moe_lane_position(int64_t k)
{
	const int within = (int)(k & TC_MOE_STEP_MASK);
	return (k & ~(int64_t)TC_MOE_STEP_MASK) + ((within & TC_MOE_HALF_STEP_MASK) >> 1) * TC_MOE_LANE_STEP_VALUES +
	       ((within >> TC_MOE_HALF_STEP_SHIFT) << 1) + (within & 1);
}

template <int count> __device__ __forceinline__ float tc_moe_warp_peak(const float (&value)[count])
{
	float peak = 0.0f;
#pragma unroll
	for (int index = 0; index < count; index++)
		peak = fmaxf(peak, fabsf(value[index]));
#pragma unroll
	for (int distance = TC_MOE_HALF_WARP; distance >= 1; distance >>= 1)
		peak = fmaxf(peak, __shfl_xor_sync(TC_MOE_FULL_MASK, peak, distance));
	return peak;
}

/* The exponent e that puts peak in [2^14, 2^15) (0 for a zero peak, at most 126 so 2^e and 2^-e stay normal). */
__device__ __forceinline__ int tc_moe_exponent(float peak)
{
	const int biased = (int)(__float_as_uint(peak) >> TC_MOE_MANTISSA_BITS);
	return peak == 0.0f ? 0 : min(TC_MOE_PEAK_EXPONENT - biased, TC_MOE_MOST_EXPONENT);
}

template <int count>
__device__ __forceinline__ void tc_moe_store_halves(const float (&value)[count], int lane, int first, int exponent,
						    __half *high, __half *low)
{
	const float scale = __uint_as_float((uint32_t)(TC_MOE_FLOAT_BIAS + exponent) << TC_MOE_MANTISSA_BITS);
#pragma unroll
	for (int index = 0; index < count; index++) {
		const int64_t at = tc_moe_lane_position(first + lane + TC_MOE_WARP * index);
		const float scaled = __fmul_rn(value[index], scale);
		const __half rounded = __float2half_rn(scaled);
		high[at] = rounded;
		low[at] = __float2half_rn(__fsub_rn(scaled, __half2float(rounded)));
	}
}

/* An INT8 form's bytes in the hi and lo rows' places (exl3_tc_records.h enum exl3_tc_form): t = v x inverse (127 over
 * the peak), q = rint(t); I8X2 also rint(254 (t - q)) in the lo row's place; each at most 127 in magnitude. */
__device__ __forceinline__ int tc_moe_int8(float value)
{
	return max(min(__float2int_rn(value), TC_MOE_INT8_MOST),
		   -TC_MOE_INT8_MOST);
}
template <int form, int count>
__device__ __forceinline__ void
tc_moe_store_bytes(const float (&value)[count], int lane, int first,
		   float inverse, __half *high, __half *low)
{
#pragma unroll
	for (int index = 0; index < count; index++) {
		const int64_t at = tc_moe_lane_position(first + lane +
							TC_MOE_WARP * index);
		const float scaled = __fmul_rn(value[index], inverse);
		const int rounded = tc_moe_int8(scaled);
		((int8_t *)high)[at] = (int8_t)rounded;
		if constexpr (form == EXL3_TC_FORM_I8X2)
			((int8_t *)low)[at] = (int8_t)tc_moe_int8(
				__fmul_rn(__fsub_rn(scaled, (float)rounded),
					  TC_MOE_I8X2_SECOND_FLOAT));
	}
}
/* 127 over an INT8 form's peak (0 for a zero peak), and the step its products take in the 2^-e slot */
__device__ __forceinline__ float tc_moe_int8_inverse(float peak)
{
	return peak == 0.0f ? 0.0f : __fdiv_rn(TC_MOE_INT8_MOST_FLOAT, peak);
}
template <int form>
__device__ __forceinline__ float tc_moe_int8_step(float peak)
{
	return __fdiv_rn(peak, form == EXL3_TC_FORM_I8X2 ?
				       TC_MOE_INT8_MOST_FLOAT *
					       TC_MOE_I8X2_SECOND_FLOAT :
				       TC_MOE_INT8_MOST_FLOAT);
}

/* ---- route helpers ---- */

/* Exclusive block scan of two counters, with their totals. */
__device__ __forceinline__ void tc_moe_scan_pair(int first, int second, int &first_before, int &second_before,
						 int &first_total, int &second_total)
{
	__shared__ int warp_first[TC_MOE_WARP], warp_second[TC_MOE_WARP];
	const int lane = threadIdx.x & TC_MOE_LANE_MASK, warp = threadIdx.x >> TC_MOE_WARP_SHIFT,
		  warps = blockDim.x >> TC_MOE_WARP_SHIFT;
	int running_first = first, running_second = second;
#pragma unroll
	for (int distance = 1; distance < TC_MOE_WARP; distance <<= 1) {
		const int up_first = __shfl_up_sync(TC_MOE_FULL_MASK, running_first, distance);
		const int up_second = __shfl_up_sync(TC_MOE_FULL_MASK, running_second, distance);
		if (lane >= distance) {
			running_first += up_first;
			running_second += up_second;
		}
	}
	if (lane == TC_MOE_LAST_LANE) {
		warp_first[warp] = running_first;
		warp_second[warp] = running_second;
	}
	__syncthreads();
	if (warp == 0) {
		int sum_first = lane < warps ? warp_first[lane] : 0, sum_second = lane < warps ? warp_second[lane] : 0;
#pragma unroll
		for (int distance = 1; distance < TC_MOE_WARP; distance <<= 1) {
			const int up_first = __shfl_up_sync(TC_MOE_FULL_MASK, sum_first, distance);
			const int up_second = __shfl_up_sync(TC_MOE_FULL_MASK, sum_second, distance);
			if (lane >= distance) {
				sum_first += up_first;
				sum_second += up_second;
			}
		}
		warp_first[lane] = sum_first;
		warp_second[lane] = sum_second;
	}
	__syncthreads();
	first_before = running_first - first + (warp > 0 ? warp_first[warp - 1] : 0);
	second_before = running_second - second + (warp > 0 ? warp_second[warp - 1] : 0);
	first_total = warp_first[warps - 1];
	second_total = warp_second[warps - 1];
}

/* ---- 1. one (pair, projection) operand row: every thread of a TC_MOE_ROUTE_THREADS block calls it ----
 * Warp w owns H128 blocks 2w and 2w + 1 of the hidden row. scale_k: columns of one 2^e (5,120 short, 1,280 long);
 * split: K slices of one scale group. Operand rows [pair][projection][hi | lo][5,120], 2^-e
 * [pair][projection][slice] (an INT8 form: its bytes and step, tc_moe_store_bytes). */
template <int scale_k, int split, int form = EXL3_TC_FORM_F16>
__device__ __forceinline__ void
tc_moe_operand_row(const __nv_bfloat16 *row, const __half *suh, int64_t pair,
		   int projection, __half *halves, float *unscale)
{
	constexpr int blocks_per_warp = TC_MOE_OPERAND_BLOCKS, group_blocks = scale_k / TC_MOE_TRANSFORM;
	constexpr int warps = TC_MOE_ROUTE_THREADS / TC_MOE_WARP, warps_per_group = group_blocks / blocks_per_warp;
	static_assert(warps * blocks_per_warp * TC_MOE_TRANSFORM == TC_MOE_HIDDEN, "the warps cover the hidden row");
	static_assert(group_blocks % blocks_per_warp == 0 && warps % warps_per_group == 0 && split <= TC_MOE_WARP,
		      "the warps tile whole scale groups");
	__shared__ float block_peaks[warps][blocks_per_warp];
	const int lane = threadIdx.x & TC_MOE_LANE_MASK, warp = threadIdx.x >> TC_MOE_WARP_SHIFT;
	const int group = warp / warps_per_group, member = warp % warps_per_group;
	const int64_t slices = TC_MOE_HIDDEN / scale_k * split;
	float value[blocks_per_warp][TC_MOE_LANE_VALUES];
#pragma unroll
	for (int sub = 0; sub < blocks_per_warp; sub++) {
		const int64_t first = ((int64_t)warp * blocks_per_warp + sub) * TC_MOE_TRANSFORM;
		double block[TC_MOE_LANE_VALUES];
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			const int64_t column = first + lane + TC_MOE_WARP * index;
			block[index] =
				__dmul_rn((double)__bfloat162float(row[column]),
					  (double)__half2float(suh[column]));
		}
		tc_moe_hadamard(block, lane);
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
			value[sub][index] = __double2float_rn(block[index]);
		const float peak = tc_moe_warp_peak(value[sub]);
		if (lane == 0)
			block_peaks[warp][sub] = peak;
	}
	__syncthreads();
	float group_peak = 0.0f;
#pragma unroll
	for (int other = 0; other < warps_per_group; other++)
#pragma unroll
		for (int sub = 0; sub < blocks_per_warp; sub++)
			group_peak = fmaxf(group_peak, block_peaks[group * warps_per_group + other][sub]);
	const int exponent = tc_moe_exponent(group_peak);
	__half *high = halves + (pair * TC_MOE_OPERAND_PROJECTIONS + projection) * TC_MOE_HI_LO_ROWS * TC_MOE_HIDDEN +
		       (int64_t)group * scale_k;
#pragma unroll
	for (int sub = 0; sub < blocks_per_warp; sub++) {
		if constexpr (form == EXL3_TC_FORM_F16)
			tc_moe_store_halves(value[sub], lane,
					    (member * blocks_per_warp + sub) *
						    TC_MOE_TRANSFORM,
					    exponent, high,
					    high + TC_MOE_HIDDEN);
		else /* bytes from the row's start: the group's columns from group x scale_k */
			tc_moe_store_bytes<form>(
				value[sub], lane,
				group * scale_k + (member * blocks_per_warp +
						   sub) * TC_MOE_TRANSFORM,
				tc_moe_int8_inverse(group_peak),
				high - (int64_t)group * scale_k,
				high - (int64_t)group * scale_k +
					TC_MOE_HIDDEN);
	}
	if (member == 0 && lane < split)
		unscale[(pair * TC_MOE_OPERAND_PROJECTIONS + projection) *
				slices +
			group * split + lane] =
			form == EXL3_TC_FORM_F16 ?
				__uint_as_float(
					(uint32_t)(TC_MOE_FLOAT_BIAS - exponent)
					<< TC_MOE_MANTISSA_BITS) :
				tc_moe_int8_step<form>(group_peak);
	__syncthreads();
}

/* ---- 3 and 5: the lane-tile products ---- */

struct tc_moe_products {
	int k_tiles, n_tiles;    /* input / 16, output / 16 */
	int projections;         /* 2: gate (output) and up (second_output); 1: down (output) */
	int first_projection;
	float *output, *second_output; /* [slice][assignment][output] partials */
	int64_t slice_stride;
	const __half *halves;    /* [assignment][projection][hi | lo][input] */
	const float *unscale;    /* [assignment][projection][slice] */
};

/* How a warp gets its trellis words: its shared ring (cp.async) or per-lane 32-bit loads (a k step of fewer than
 * TC_MOE_RING_LEAST_STEP_BYTES); halfword loads are kept for an unaligned caller's variant (not built). */
enum tc_moe_load { TC_MOE_LOAD_HALVES, TC_MOE_LOAD_WORDS, TC_MOE_LOAD_RING };
__host__ __device__ constexpr int tc_moe_step_bytes(int column_tiles, int bits_x2)
{
	return column_tiles * TC_MOE_TILE * bits_x2;
}
__host__ __device__ constexpr bool tc_moe_uses_ring(int column_tiles, int bits_x2)
{
	return tc_moe_step_bytes(column_tiles, bits_x2) >= TC_MOE_RING_LEAST_STEP_BYTES;
}
__host__ __device__ constexpr int tc_moe_ring_stages(int column_tiles, int bits_x2)
{
	int stages = TC_MOE_RING_STAGES;
	while (stages > TC_MOE_RING_OPEN_STAGES &&
	       tc_moe_step_bytes(column_tiles, bits_x2) * stages * (TC_MOE_LANE_THREADS / TC_MOE_WARP) >
		       TC_MOE_RING_MOST_BLOCK_BYTES)
		stages /= TC_MOE_RING_HALVING;
	return stages;
}
__host__ __device__ constexpr int tc_moe_ring_bytes(int column_tiles, int bits_x2)
{
	return tc_moe_uses_ring(column_tiles, bits_x2) ? tc_moe_ring_stages(column_tiles, bits_x2) *
								  tc_moe_step_bytes(column_tiles, bits_x2) *
								  (TC_MOE_LANE_THREADS / TC_MOE_WARP) :
							  0;
}

__device__ __forceinline__ void tc_moe_mma(const uint32_t (&a)[TC_MOE_FRAGMENT_WORDS], uint2 b,
					   float (&d)[TC_MOE_MMA_RESULTS])
{
	asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
	    "{%10, %10, %10, %10};"
	    : "=f"(d[0]), "=f"(d[1]), "=f"(d[TC_MOE_LANE_COLUMNS]), "=f"(d[TC_MOE_LANE_COLUMNS + 1])
	    : "r"(a[TC_MOE_A0]), "r"(a[TC_MOE_A1]), "r"(a[TC_MOE_A2]), "r"(a[TC_MOE_A3]), "r"(b.x), "r"(b.y),
	      "f"(0.0f));
}

/* An INT8 form's m16n8k16 u8 x s8 MMA, its s32 sums in place: A two registers (first: output g, second: g + 8), B a
 * lane's four bytes */
__device__ __forceinline__ void tc_moe_imma(uint32_t first, uint32_t second,
					    uint32_t b,
					    int (&d)[TC_MOE_MMA_RESULTS])
{
	asm("mma.sync.aligned.m16n8k16.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
	    : "+r"(d[0]), "+r"(d[1]), "+r"(d[TC_MOE_LANE_COLUMNS]),
	      "+r"(d[TC_MOE_LANE_COLUMNS + 1])
	    : "r"(first), "r"(second), "r"(b));
}

/* An INT8 form of one plane: 8 rows a B tile (one n8 group, column c row c) */
__host__ __device__ constexpr bool tc_moe_one_plane(int form)
{
	return form == EXL3_TC_FORM_I8 || form == EXL3_TC_FORM_I8_SPLIT;
}
/* The tile row of a lane's sums of n8 group `group`, columns 2 quad + pair: 4 rows' hi, then their lo (quads 0 and 1
 * the hi sums), or one plane's 8 rows */
template <int form>
__device__ __forceinline__ int tc_moe_sum_row(int group, int quad, int pair)
{
	if constexpr (tc_moe_one_plane(form))
		return TC_MOE_LANE_COLUMNS * quad + pair;
	else
		return TC_MOE_GROUP_ROWS * group +
		       TC_MOE_LANE_COLUMNS * (quad & 1) + pair;
}

/* A lane's B word of a row's k step and its MMA sums: FP16 (four halves, FP32 sums), or an INT8 form's (four bytes,
 * s32 sums) */
template <bool integer> struct tc_moe_lane_words {
	typedef uint2 operand;
	typedef float sum;
};
template <> struct tc_moe_lane_words<true> {
	typedef uint32_t operand;
	typedef int sum;
};

/* One warp item: column_tiles n16 output tiles x k_steps k16 steps (one K slice) of one route tile with `groups` n8
 * groups of 4 rows (lane r < rows holds the tile's row r's pair in row_of). The column tiles of a k step lie
 * adjacent in the trellis (16-byte aligned: the route kernel traps on any other). Ring: each k step's trellis bytes
 * go through the warp's shared ring, stages - 1 steps
 * ahead of the decode, the window words of tile j + 1 read while tile j decodes. Otherwise: per-lane loads one step
 * ahead in registers with an L2 prefetch TC_MOE_PREFETCH_STEPS ahead. The next step's B fragments load meanwhile.
 * item_slices 2: slices `slice` and `slice + 1` in one pass of the ring (2 k_steps steps); each slice's sums start
 * at 0 and end at its last step, so each partial is the one-slice item's: at the first slice's end its hi + lo sums
 * go to the warp's shared stash (TC_MOE_STASH_BYTES, the lanes quad < 2), at the item's end out with its 2^-e. */
#define TC_MOE_STASH_LANES 16 /* the lanes that store sums: quad < 2 */
template <int column_tiles> __host__ __device__ constexpr int tc_moe_stash_bytes()
{
	return column_tiles * TC_MOE_ROUTE_GROUPS * TC_MOE_MMA_RESULTS * TC_MOE_STASH_LANES *
	       (int)sizeof(float); /* two n8 groups of 4 values */
}
/* A first slice's end in a paired item: each sum plus its lo partner's (lane + 2) into the stash by the lanes
 * quad < 2 (value v of lane 4 c + quad at v x 16 + 2 c + quad), every sum from 0 again. */
template <int groups, int column_tiles>
__device__ __forceinline__ void tc_moe_stash_sums(float (&sums)[column_tiles][groups][TC_MOE_MMA_RESULTS],
						  float *stash, int quad, int column)
{
	float *const own_stash = stash + TC_MOE_HI_QUADS * column + quad;
#pragma unroll
	for (int j = 0; j < column_tiles; j++)
#pragma unroll
		for (int group = 0; group < groups; group++)
#pragma unroll
			for (int index = 0; index < TC_MOE_MMA_RESULTS; index++) {
				const float low = __shfl_xor_sync(TC_MOE_FULL_MASK, sums[j][group][index],
								  TC_MOE_LO_PARTNER);
				if (quad < TC_MOE_HI_QUADS)
					own_stash[((j * groups + group) * TC_MOE_MMA_RESULTS + index) *
						  TC_MOE_STASH_LANES] = __fadd_rn(sums[j][group][index], low);
				sums[j][group][index] = 0.0f;
			}
}

/* A4NX (codebook): the A fragment of the integer values, and each stored partial times EXL3_A4NX_SCALE (FP32, to
 * nearest) after its 2^-e. An INT8 form (exl3_tc_records.h enum exl3_tc_form; A4NX, one slice an item): u8 x s8 MMAs
 * into s32 sums, each B column's sum of q (dp4a, its four lanes) times 15 off at the end, I8X2's planes as 254 hi +
 * lo (I8: one plane, 8 rows, each quad's sums its own; I8_SPLIT: I8's from two MMAs), then times the step and
 * EXL3_A4NX_SCALE. */
template <int groups, int column_tiles, int k_steps, int bits_x2, int codebook,
	  int load, int item_slices = 1, int form = EXL3_TC_FORM_F16>
__device__ __forceinline__ void
tc_moe_item(const struct tc_moe_products &p, int projection_index, int slice,
	    int row_of, int rows, const uint16_t *trellis, int64_t tiles_n,
	    int first_tile, int lane,
	    const tc_moe_window<bits_x2, codebook> &window, unsigned char *ring,
	    float *output, float *stash = nullptr)
{
	static_assert(item_slices == 1 || item_slices == TC_MOE_PAIRED_SLICES, "one or two slices an item");
	constexpr bool integer = form != EXL3_TC_FORM_F16,
		       one_plane = tc_moe_one_plane(form),
		       split = form == EXL3_TC_FORM_I8_SPLIT;
	static_assert(!one_plane || groups == 1,
		      "one plane: one n8 group of 8 rows");
	static_assert(!integer || (codebook == EXL3_CODEBOOK_A4NX &&
				   item_slices == 1),
		      "an INT8 form: A4NX's, one slice an item");
	typedef typename tc_moe_lane_words<integer>::operand b_word;
	typedef typename tc_moe_lane_words<integer>::sum sum_type;
	constexpr int step_words = integer ? TC_MOE_STEP_INT8_WORDS :
					     TC_MOE_STEP_UINT2;
	constexpr int steps = item_slices * k_steps;
	constexpr float stored_scale =
		codebook == EXL3_CODEBOOK_A4NX ? EXL3_A4NX_SCALE : 1.0f;
	typedef tc_moe_ring<bits_x2, codebook> ring_shape;
	constexpr int tile_words = ring_shape::tile_halfwords / TC_MOE_WORD_HALFWORDS;
	constexpr int step_bytes = tc_moe_step_bytes(column_tiles, bits_x2);
	constexpr int stages = tc_moe_ring_stages(column_tiles, bits_x2);
	const int first_step = slice * k_steps, slices = p.k_tiles / k_steps;
	const int64_t row_halves = TC_MOE_HI_LO_ROWS * (int64_t)p.k_tiles * TC_MOE_TILE;
	const int quad = lane & TC_MOE_QUAD_MASK, column = lane >> TC_MOE_COLUMN_SHIFT;
	/* B: column `column` of group g is the hi (column < 4) or lo row of tile row 4 g + column % 4 (one plane: row
	 * `column`) */
	const b_word *b_source[groups];
	bool b_present[groups];
#pragma unroll
	for (int group = 0; group < groups; group++) {
		const int row =
			one_plane ? column :
				    TC_MOE_GROUP_ROWS * group +
					    (column & TC_MOE_GROUP_ROW_MASK);
		b_present[group] = row < rows;
		const int64_t assignment = __shfl_sync(TC_MOE_FULL_MASK, row_of, b_present[group] ? row : 0);
		if constexpr (integer) { /* the plane's bytes in the hi (one plane: every column's) or lo row's place */
			const __half *const plane =
				p.halves +
				(assignment * p.projections +
				 projection_index) *
					row_halves +
				(one_plane ?
					 0 :
					 (column >> TC_MOE_LO_COLUMN_SHIFT) *
						 (row_halves /
						  TC_MOE_HI_LO_ROWS));
			b_source[group] =
				(const uint32_t *)((const char *)plane +
						   first_step * TC_MOE_TILE) +
				quad;
		} else
			b_source[group] =
				(const uint2 *)(p.halves +
						(assignment * p.projections +
						 projection_index) *
							row_halves +
						(column >>
						 TC_MOE_LO_COLUMN_SHIFT) *
							(row_halves /
							 TC_MOE_HI_LO_ROWS) +
						first_step * TC_MOE_TILE) +
				quad;
	}
	/* 2^-e of the rows this lane stores: 4 g + 2 (quad % 2) + c, one plane 2 quad + c (paired: at the end) */
	float unscale[groups][TC_MOE_LANE_COLUMNS];
	if constexpr (item_slices == 1) {
#pragma unroll
		for (int group = 0; group < groups; group++) {
#pragma unroll
			for (int pair = 0; pair < TC_MOE_LANE_COLUMNS; pair++) {
				const int row =
					tc_moe_sum_row<form>(group, quad, pair);
				const int64_t assignment = __shfl_sync(TC_MOE_FULL_MASK, row_of, row < rows ? row : 0);
				const int64_t own = (assignment * p.projections + projection_index) * slices;
				unscale[group][pair] = __ldg(p.unscale + own + slice);
			}
		}
	}
	const uint16_t *step = trellis + ((int64_t)first_step * tiles_n + first_tile) * ring_shape::tile_halfwords;
	const int64_t stride = tiles_n * ring_shape::tile_halfwords;
	uint32_t words[column_tiles][ring_shape::load_words];
	/* ring: a stage is a step's trellis bytes in 16-byte chunks, lane-strided; fixed per-lane shared read bases */
	const char *fill = (const char *)step + lane * TC_MOE_CHUNK_BYTES;
	const uint32_t ring_base = load == TC_MOE_LOAD_RING ? (uint32_t)__cvta_generic_to_shared(ring) : 0u;
	uint32_t ring_read[ring_shape::load_words];
#pragma unroll
	for (int index = 0; index < ring_shape::load_words; index++)
		ring_read[index] = ring_base + TC_MOE_WORD_BYTES * window.word[index];
	uint32_t slot = 0; /* the current step's stage offset */
	const uint32_t *word_pointer[ring_shape::load_words];
#pragma unroll
	for (int index = 0; index < ring_shape::load_words; index++)
		word_pointer[index] = (const uint32_t *)step + window.word[index];
#define TC_MOE_ISSUE(s)                                                                                              \
	do {                                                                                                         \
		if ((s) < steps) {                                                                                   \
			const uint32_t stage =                                                                       \
				ring_base + lane * TC_MOE_CHUNK_BYTES + ((s) & (stages - 1)) * step_bytes;           \
			_Pragma("unroll") for (int chunk = 0; chunk < step_bytes / TC_MOE_CHUNK_BYTES;               \
					       chunk += TC_MOE_WARP)                                                 \
				if (chunk + lane < step_bytes / TC_MOE_CHUNK_BYTES)                                  \
					asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"                     \
						     ::"r"(stage + chunk * TC_MOE_CHUNK_BYTES),                      \
						     "l"(fill + chunk * TC_MOE_CHUNK_BYTES));                        \
		}                                                                                                    \
		asm volatile("cp.async.commit_group;");                                                              \
		fill += stride * TC_MOE_HALFWORD_BYTES;                                                              \
	} while (0)
#define TC_MOE_RING_WORDS(j)                                                                                         \
	do {                                                                                                         \
		_Pragma("unroll") for (int index = 0; index < ring_shape::load_words; index++) asm volatile(        \
			"ld.shared.u32 %0, [%1];"                                                                    \
			: "=r"(words[j][index])                                                                      \
			: "r"(ring_read[index] + slot + (j) * tile_words * TC_MOE_WORD_BYTES));                      \
	} while (0)
#define TC_MOE_FETCH(j)                                                        \
	do {                                                                   \
		if constexpr (load == TC_MOE_LOAD_WORDS) {                     \
			_Pragma("unroll") for (int index = 0;                  \
					       index < ring_shape::load_words; \
					       index++) words[j][index] =      \
				__ldg(word_pointer[index] + (j) * tile_words); \
		} else {                                                       \
			_Pragma("unroll") for (int index = 0;                  \
					       index < ring_shape::load_words; \
					       index++)                        \
			{                                                      \
				const uint16_t *tile =                         \
					step +                                 \
					(j) * ring_shape::tile_halfwords;      \
				words[j][index] =                              \
					(uint32_t)__ldg(                       \
						tile +                         \
						TC_MOE_WORD_HALFWORDS *        \
							window.word[index]) |  \
					((uint32_t)__ldg(                      \
						 tile +                        \
						 TC_MOE_WORD_HALFWORDS *       \
							 window.word[index] +  \
						 1)                            \
					 << TC_MOE_HALFWORD_BITS);             \
			}                                                      \
		}                                                              \
	} while (0)
	if constexpr (load == TC_MOE_LOAD_RING) {
#pragma unroll
		for (int s = 0; s < stages - 1; s++)
			TC_MOE_ISSUE(s);
	} else {
#pragma unroll
		for (int j = 0; j < column_tiles; j++)
			TC_MOE_FETCH(j);
	}
	b_word b_next[groups];
#pragma unroll
	for (int group = 0; group < groups; group++) {
		if constexpr (integer)
			b_next[group] =
				b_present[group] ? __ldg(b_source[group]) : 0u;
		else
			b_next[group] = b_present[group] ?
						__ldg(b_source[group]) :
						make_uint2(0u, 0u);
	}
	sum_type sums[column_tiles][groups][TC_MOE_MMA_RESULTS];
#pragma unroll
	for (int j = 0; j < column_tiles; j++)
#pragma unroll
		for (int group = 0; group < groups; group++)
#pragma unroll
			for (int index = 0; index < TC_MOE_MMA_RESULTS; index++)
				sums[j][group][index] = (sum_type)0;
	/* an INT8 form: this lane's part of its B column's sum of q; I8_SPLIT: the high nibbles' sums (others:
	 * unused) */
	int column_sums[groups];
	sum_type split_sums[split ? column_tiles : 1][groups]
			   [TC_MOE_MMA_RESULTS];
	(void)column_sums;
	(void)split_sums;
#pragma unroll
	for (int group = 0; group < groups; group++) {
		column_sums[group] = 0;
		if constexpr (split) {
#pragma unroll
			for (int j = 0; j < column_tiles; j++)
#pragma unroll
				for (int index = 0; index < TC_MOE_MMA_RESULTS;
				     index++)
					split_sums[j][group][index] = 0;
		}
	}
	const char *ahead =
		(const char *)(step + TC_MOE_PREFETCH_STEPS * stride) +
		min(lane * TC_MOE_PREFETCH_LINE_BYTES, step_bytes - 1);
#pragma unroll 1
	for (int k_step = 0; k_step < steps; k_step++) {
		const bool more = k_step + 1 < steps;
		b_word b[groups];
#pragma unroll
		for (int group = 0; group < groups; group++) {
			b[group] = b_next[group];
			if (more && b_present[group])
				b_next[group] =
					__ldg(b_source[group] +
					      step_words * (k_step + 1));
			if constexpr (integer)
				column_sums[group] = __dp4a(
					(int)b[group], (int)TC_MOE_BYTE_ONES,
					column_sums[group]);
		}
		if constexpr (load == TC_MOE_LOAD_RING) {
			asm volatile("cp.async.wait_group %0;" ::"n"(stages - TC_MOE_RING_OPEN_STAGES));
			asm volatile("bar.warp.sync -1;" ::: "memory");
			slot = (k_step & (stages - 1)) * step_bytes;
			TC_MOE_RING_WORDS(0);
			TC_MOE_ISSUE(
				k_step + stages -
				1); /* every lane read the step before's stage before the barrier */
		} else {
			if (lane * TC_MOE_PREFETCH_LINE_BYTES < step_bytes + TC_MOE_PREFETCH_LINE_BYTES - 1 &&
			    k_step + TC_MOE_PREFETCH_STEPS < steps)
				asm volatile("prefetch.global.L2 [%0];" ::"l"(ahead));
			ahead += stride * TC_MOE_HALFWORD_BYTES;
			if constexpr (load == TC_MOE_LOAD_WORDS) {
#pragma unroll
				for (int index = 0; index < ring_shape::load_words; index++)
					word_pointer[index] += stride / TC_MOE_WORD_HALFWORDS;
			} else {
				step += stride;
			}
		}
#pragma unroll
		for (int j = 0; j < column_tiles; j++) {
			if constexpr (load == TC_MOE_LOAD_RING) {
				if (j + 1 < column_tiles)
					TC_MOE_RING_WORDS(j + 1);
			}
			uint32_t a[TC_MOE_FRAGMENT_WORDS];
			if constexpr (split)
				tc_moe_a4nx_hash_bytes<bits_x2>(
					words[j], window.shift,
					tc_moe_a4nx_mask<bits_x2>(lane), a);
			else if constexpr (integer)
				tc_moe_a4nx_bytes<bits_x2>(
					words[j], window.shift,
					tc_moe_a4nx_mask<bits_x2>(lane), a);
			else if constexpr (codebook == EXL3_CODEBOOK_A4NX)
				tc_moe_a4nx_fragment<bits_x2>(
					words[j], window.shift,
					tc_moe_a4nx_mask<bits_x2>(lane), a);
			else
				tc_moe_fragment<bits_x2>(words[j], window.shift,
							 a);
			if constexpr (load != TC_MOE_LOAD_RING) {
				if (more)
					TC_MOE_FETCH(j);
			}
#pragma unroll
			for (int group = 0; group < groups; group++) {
				if constexpr (integer) {
					tc_moe_imma(a[TC_MOE_A0], a[TC_MOE_A1],
						    b[group], sums[j][group]);
					if constexpr (split)
						tc_moe_imma(
							a[TC_MOE_A2],
							a[TC_MOE_A3], b[group],
							split_sums[j][group]);
				} else {
					float d[TC_MOE_MMA_RESULTS];
					tc_moe_mma(a, b[group], d);
#pragma unroll
					for (int index = 0;
					     index < TC_MOE_MMA_RESULTS;
					     index++)
						sums[j][group][index] =
							__fadd_rn(sums[j][group]
								      [index],
								  d[index]);
				}
			}
		}
		if constexpr (item_slices == TC_MOE_PAIRED_SLICES) {
			if (k_step == k_steps - 1) /* the first slice's end: hi + lo into the stash, the sums from 0 */
				tc_moe_stash_sums<groups, column_tiles>(sums, stash, quad, column);
		}
	}
#undef TC_MOE_ISSUE
#undef TC_MOE_RING_WORDS
#undef TC_MOE_FETCH
	if constexpr (load == TC_MOE_LOAD_RING) {
		asm volatile("cp.async.wait_all;"); /* the next item refills the ring: every lane is past its reads */
		__syncwarp();
	}
	/* lanes quad < 2 hold the hi sums of rows 4 g + 2 quad + {0, 1}, lane quad + 2 the lo sums of the same */
	const int64_t output_stride = (int64_t)p.n_tiles * TC_MOE_TILE;
	if constexpr (item_slices == TC_MOE_PAIRED_SLICES) { /* the second slice's 2^-e */
#pragma unroll
		for (int group = 0; group < groups; group++) {
#pragma unroll
			for (int pair = 0; pair < TC_MOE_LANE_COLUMNS; pair++) {
				const int row = TC_MOE_GROUP_ROWS * group + TC_MOE_LANE_COLUMNS * (quad & 1) + pair;
				const int64_t assignment = __shfl_sync(TC_MOE_FULL_MASK, row_of, row < rows ? row : 0);
				const int64_t own = (assignment * p.projections + projection_index) * slices;
				unscale[group][pair] = __ldg(p.unscale + own + slice + 1);
			}
		}
	}
	/* an INT8 form: each B column's sum of q from its four lanes, this lane's columns 2 quad and 2 quad + 1 */
	int column_sum[groups][TC_MOE_LANE_COLUMNS];
	(void)column_sum; /* FP16: unused */
	if constexpr (integer) {
#pragma unroll
		for (int group = 0; group < groups; group++) {
			int total = column_sums[group];
#pragma unroll
			for (int distance = 1; distance < TC_MOE_QUAD_LANES;
			     distance <<= 1)
				total += __shfl_xor_sync(TC_MOE_FULL_MASK,
							 total, distance);
#pragma unroll
			for (int pair = 0; pair < TC_MOE_LANE_COLUMNS; pair++)
				column_sum[group][pair] = __shfl_sync(
					TC_MOE_FULL_MASK, total,
					(TC_MOE_LANE_COLUMNS * quad + pair)
						<< TC_MOE_COLUMN_SHIFT);
		}
	}
	float *const last_output = output + (item_slices - 1) * p.slice_stride + first_tile * TC_MOE_TILE + column;
#pragma unroll
	for (int group = 0; group < groups; group++) {
#pragma unroll
		for (int pair = 0; pair < TC_MOE_LANE_COLUMNS; pair++) {
			const int row = tc_moe_sum_row<form>(group, quad, pair);
			const int64_t assignment = __shfl_sync(TC_MOE_FULL_MASK, row_of, row < rows ? row : 0);
			float *const row_output = last_output + assignment * output_stride;
#pragma unroll
			for (int j = 0; j < column_tiles; j++) {
#pragma unroll
				for (int half = 0; half < TC_MOE_OUTPUT_HALVES; half++) {
					const int index = TC_MOE_LANE_COLUMNS * half + pair;
					if constexpr (integer) {
						float *const at =
							row_output +
							j * TC_MOE_TILE +
							TC_MOE_HALF_OUTPUTS *
								half;
						int value =
							sums[j][group][index] -
							TC_MOE_A4NX_VALUE_OFFSET *
								column_sum[group]
									  [pair];
						/* I8_SPLIT: the hashes' bytes less 15 times their high nibbles */
						if constexpr (split)
							value -=
								TC_MOE_A4NX_VALUE_OFFSET *
								(split_sums
									 [j]
									 [group]
									 [index] /
								 TC_MOE_HIGH_NIBBLE_SCALE);
						if constexpr (one_plane) {
							if (row < rows)
								*at = __fmul_rn(
									__fmul_rn(
										__int2float_rn(
											value),
										unscale[group]
										       [pair]),
									stored_scale);
						} else {
							const int low = __shfl_xor_sync(
								TC_MOE_FULL_MASK,
								value,
								TC_MOE_LO_PARTNER);
							if (quad < TC_MOE_HI_QUADS &&
							    row < rows)
								*at = __fmul_rn(
									__fmul_rn(
										__int2float_rn(
											TC_MOE_I8X2_SECOND *
												value +
											low),
										unscale[group]
										       [pair]),
									stored_scale);
						}
					} else {
						const float low = __shfl_xor_sync(
							TC_MOE_FULL_MASK,
							sums[j][group][index],
							TC_MOE_LO_PARTNER);
						if (quad < TC_MOE_HI_QUADS &&
						    row < rows) {
							const float value = __fmul_rn(
								__fadd_rn(
									sums[j]
									    [group]
									    [index],
									low),
								unscale[group]
								       [pair]);
							row_output[j * TC_MOE_TILE +
								   TC_MOE_HALF_OUTPUTS *
									   half] =
								codebook == EXL3_CODEBOOK_A4NX ?
									__fmul_rn(
										value,
										stored_scale) :
									value;
						}
					}
				}
			}
		}
	}
	/* the first slice from the stash, with its own 2^-e (each lane its writes) */
	if constexpr (item_slices == TC_MOE_PAIRED_SLICES) {
		const float *const own_stash = stash + TC_MOE_HI_QUADS * column + quad;
#pragma unroll
		for (int group = 0; group < groups; group++) {
#pragma unroll
			for (int pair = 0; pair < TC_MOE_LANE_COLUMNS; pair++) {
				const int row = TC_MOE_GROUP_ROWS * group + TC_MOE_LANE_COLUMNS * (quad & 1) + pair;
				const int64_t assignment = __shfl_sync(TC_MOE_FULL_MASK, row_of, row < rows ? row : 0);
				const float first_unscale = __ldg(
					p.unscale + (assignment * p.projections + projection_index) * slices + slice);
				float *const row_output =
					output + assignment * output_stride + first_tile * TC_MOE_TILE + column;
#pragma unroll
				for (int j = 0; j < column_tiles; j++) {
#pragma unroll
					for (int half = 0; half < TC_MOE_OUTPUT_HALVES; half++) {
						const int value = (j * groups + group) * TC_MOE_MMA_RESULTS +
								  TC_MOE_LANE_COLUMNS * half + pair;
						if (quad < TC_MOE_HI_QUADS &&
						    row < rows) {
							const float scaled = __fmul_rn(
								own_stash[value *
									  TC_MOE_STASH_LANES],
								first_unscale);
							row_output[j * TC_MOE_TILE +
								   TC_MOE_HALF_OUTPUTS *
									   half] =
								codebook == EXL3_CODEBOOK_A4NX ?
									__fmul_rn(
										scaled,
										stored_scale) :
									scaled;
						}
					}
				}
			}
		}
	}
}

/* ---- 3. activation of one sorted pair: one warp per H128 block of the intermediate, a block per call ----
 * The partials load TC_MOE_ACTIVATION_CHUNK slices at a time (a chunk's loads in flight together, summed after it
 * lands: the same additions in the same order; slice 0 is taken as it is, the later ones added). mixed
 * (--exl3_expert_rotation): the expert is `width` wide (at most intermediate, the row stride); a block past it reads
 * nothing and gives zeros, so the row peak and the values of its own blocks are a call's at its width. An INT8 form:
 * the down operand's bytes and step (tc_moe_store_bytes) of the row's peak. */
__device__ __forceinline__ double tc_moe_silu(double gate)
{
	return gate / __dadd_rn(1.0, exp(-gate));
}

template <int slices, int row_blocks, bool mixed = false,
	  int form = EXL3_TC_FORM_F16>
__device__ __forceinline__ void tc_moe_activate_pair(
	int64_t pair, int64_t intermediate, const float *gate, const float *up,
	int64_t slice_stride, const __half *gate_svh, const __half *up_svh,
	const __half *down_suh, __half *down_halves, float *down_unscale,
	int down_slices, double limit, int64_t width = 0)
{
	constexpr int chunk = slices < TC_MOE_ACTIVATION_CHUNK ? slices : TC_MOE_ACTIVATION_CHUNK;
	static_assert(slices % chunk == 0, "whole chunks of slices");
	__shared__ float warp_peaks[row_blocks];
	const int lane = threadIdx.x & TC_MOE_LANE_MASK, block = threadIdx.x >> TC_MOE_WARP_SHIFT;
	const int64_t base = (int64_t)block * TC_MOE_TRANSFORM + lane;
	double value[TC_MOE_LANE_VALUES];
	if (!mixed || (int64_t)block * TC_MOE_TRANSFORM < width) {
		float gate_scale[TC_MOE_LANE_VALUES], up_scale[TC_MOE_LANE_VALUES], down_scale[TC_MOE_LANE_VALUES];
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			gate_scale[index] = __half2float(gate_svh[base + TC_MOE_WARP * index]);
			up_scale[index] = __half2float(up_svh[base + TC_MOE_WARP * index]);
			down_scale[index] = __half2float(down_suh[base + TC_MOE_WARP * index]);
		}
		double gate_value[TC_MOE_LANE_VALUES], up_value[TC_MOE_LANE_VALUES];
#pragma unroll
		for (int first = 0; first < slices; first += chunk) {
			float gate_part[chunk][TC_MOE_LANE_VALUES], up_part[chunk][TC_MOE_LANE_VALUES];
#pragma unroll
			for (int slice = 0; slice < chunk; slice++) {
#pragma unroll
				for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
					const int64_t at = (first + slice) * slice_stride + pair * intermediate + base +
							   TC_MOE_WARP * index;
					gate_part[slice][index] = __ldg(gate + at);
					up_part[slice][index] = __ldg(up + at);
				}
			}
#pragma unroll
			for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
#pragma unroll
				for (int slice = 0; slice < chunk; slice++) {
					if (first + slice == 0) {
						gate_value[index] = gate_part[0][index];
						up_value[index] = up_part[0][index];
					} else {
						gate_value[index] =
							__dadd_rn(gate_value[index], (double)gate_part[slice][index]);
						up_value[index] =
							__dadd_rn(up_value[index], (double)up_part[slice][index]);
					}
				}
			}
		}
		tc_moe_hadamard(gate_value, lane);
		tc_moe_hadamard(up_value, lane);
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			double gated = __dmul_rn(gate_value[index], (double)gate_scale[index]);
			double upped = __dmul_rn(up_value[index], (double)up_scale[index]);
			value[index] = 0.0;
			if (base + TC_MOE_WARP * index < intermediate) {
				if (limit > 0.0) {
					gated = fmin(gated, limit);
					upped = fmin(fmax(upped, -limit), limit);
				}
				value[index] =
					__dmul_rn(__dmul_rn(tc_moe_silu(gated), upped), (double)down_scale[index]);
			}
		}
		tc_moe_hadamard(value, lane);
	} else {
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
			value[index] = 0.0; /* a narrow expert's last block: H128 of zeros */
	}
	float rounded[TC_MOE_LANE_VALUES];
#pragma unroll
	for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
		rounded[index] = __double2float_rn(value[index]);
	const float peak = tc_moe_warp_peak(rounded);
	if (lane == 0)
		warp_peaks[block] = peak;
	__syncthreads();
	float row_peak = 0.0f;
#pragma unroll
	for (int warp = 0; warp < row_blocks; warp++)
		row_peak = fmaxf(row_peak, warp_peaks[warp]);
	const int exponent = tc_moe_exponent(row_peak);
	__half *high = down_halves + pair * TC_MOE_HI_LO_ROWS * intermediate;
	if constexpr (form == EXL3_TC_FORM_F16)
		tc_moe_store_halves(rounded, lane, block * TC_MOE_TRANSFORM,
				    exponent, high, high + intermediate);
	else
		tc_moe_store_bytes<form>(rounded, lane,
					 block * TC_MOE_TRANSFORM,
					 tc_moe_int8_inverse(row_peak), high,
					 high + intermediate);
	if (block == 0 && lane < down_slices)
		down_unscale[pair * down_slices + lane] =
			form == EXL3_TC_FORM_F16 ?
				__uint_as_float(
					(uint32_t)(TC_MOE_FLOAT_BIAS - exponent)
					<< TC_MOE_MANTISSA_BITS) :
				tc_moe_int8_step<form>(row_peak);
	__syncthreads();
}

/* ---- 4. combine: a route's transformed down output of one H128 output block (one warp) ----
 * The down slice partials summed in slice order (FP64), H128, * svh: the value the route's FMA takes. */
template <int slices>
__device__ __forceinline__ void tc_moe_route_values(const float *down, int64_t slice_stride, int64_t pair,
						    int64_t first_column, const __half *svh, int lane, double *values)
{
	float partial[slices][TC_MOE_LANE_VALUES];
#pragma unroll
	for (int slice = 0; slice < slices; slice++)
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
			partial[slice][index] =
				down[slice * slice_stride + pair * TC_MOE_HIDDEN +
				     first_column + lane + TC_MOE_WARP * index];
	float scale[TC_MOE_LANE_VALUES];
#pragma unroll
	for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
		scale[index] = __half2float(svh[first_column + lane + TC_MOE_WARP * index]);
	double value[TC_MOE_LANE_VALUES];
#pragma unroll
	for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
		value[index] = partial[0][index];
#pragma unroll
		for (int slice = 1; slice < slices; slice++)
			value[index] = __dadd_rn(value[index], (double)partial[slice][index]);
	}
	tc_moe_hadamard(value, lane);
#pragma unroll
	for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
		values[lane + TC_MOE_WARP * index] = __dmul_rn(value[index], (double)scale[index]);
}

static inline size_t tc_moe_combine_shared_bytes(int routes)
{
	return (size_t)routes * (TC_MOE_TRANSFORM * sizeof(double) + sizeof(float) + sizeof(int));
}

#endif
