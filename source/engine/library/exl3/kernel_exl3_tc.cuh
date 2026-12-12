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
/* shared rows: a row's column sums at its up place (unused) */
#define TC_MOE_COLUMN_SUMS_PLACE 1
/* the slices a warp's operand columns reach, at most */
#define TC_MOE_WARP_SLICES 2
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
/* the lane xor of an odd quad (an n8 group's rows 2 and 3) and its even one */
#define TC_MOE_EVEN_NEIGHBOUR 1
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
#define TC_MOE_RING_TURN_STEPS 2         /* pointer steps: a loop turn's steps (tc_moe_item) */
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
/* a 16-byte load's words in a uint4's order */
enum tc_moe_component { TC_MOE_X, TC_MOE_Y, TC_MOE_Z, TC_MOE_W };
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
/* FITQ (codebook EXL3_CODEBOOK_FITQ, exl3_storage.h): lane 4 g + t decodes the tile's steps s0 = 4 g + t / 2, s0 + 2
 * (output g) and s0 + 32, s0 + 34 (output g + 8), bytes 2 (t % 2) and 2 (t % 2) + 1 of each: inputs 2 t, 2 t + 1 and
 * 2 t + 8, 2 t + 9, the A fragment's. Step s's 32-bit window starts at ring bit (s + 1) kS - 32 (kS = 2 bits_x2); s0's
 * and s0 + 2's lie in three words from its start, s0 + 32's and s0 + 34's in the three words half the ring (32 kS
 * bits, W / 2 words) on at the same shift. */
#define TC_MOE_FITQ_RUN_WORDS 3
#define TC_MOE_FITQ_RUNS 2
#define TC_MOE_FITQ_LOAD_WORDS (TC_MOE_FITQ_RUN_WORDS * TC_MOE_FITQ_RUNS)
#define TC_MOE_FITQ_STEP_VALUES 4         /* a step's value word: four bytes */
#define TC_MOE_FITQ_GROUP_STEPS 4         /* a tile row's (output's) steps */
#define TC_MOE_FITQ_PAIR_STEPS 2          /* s0 to s0 + 2: inputs 8 on */
#define TC_MOE_FITQ_STEP_BITS_A_BITS_X2 2 /* kS */
#define TC_MOE_FITQ_SYAV_MASK 0x87878787u
#define TC_MOE_FITQ_SYAV_SPREAD 0x11u
#define TC_MOE_FITQ_PHASE_0 0x229C08B7u /* FORMAT.md 6.2's K[t % 4] */
#define TC_MOE_FITQ_PHASE_1 0x1721C301u
#define TC_MOE_FITQ_PHASE_2 0x1CBE79B1u
#define TC_MOE_FITQ_PHASE_3 0xEF93FDEDu
/* t % 4: which K[t % 4] a step takes */
enum tc_moe_fitq_phase_index { TC_MOE_FITQ_K0, TC_MOE_FITQ_K1, TC_MOE_FITQ_K2, TC_MOE_FITQ_K3 };
#define TC_MOE_FITQ_LOW_PAIR 0x5410  /* __byte_perm: bytes 0, 1 of two words (t even) */
#define TC_MOE_FITQ_HIGH_PAIR 0x7632 /* bytes 2, 3 (t odd) */
#define TC_MOE_FITQ_LOW_HALVES 0x4140  /* bytes 0, 1 into the low bytes of two FP16 1024 + q (0x64 high bytes) */
#define TC_MOE_FITQ_HIGH_HALVES 0x4342 /* bytes 2, 3 */
#define TC_MOE_FITQ_HALF_HIGH_BYTES 0x64646464u
#define TC_MOE_FITQ_HALF_BIAS 0x64806480u /* FP16 1152 = 1024 + 128: 1024 + q less it is q - 128, exact */
#define TC_MOE_FITQ_CENTRE_RESIDUAL 1.64453125f /* 128 - 32347 / 256: (q - centre) = (q - 128) + it */
/* FITQ's natural k order (exl3_tc_records.h enum exl3_tc_k_order): lane 4 g + t decodes steps 4 g + t (output g) and
 * 4 g + t + 32 (output g + 8), all four bytes: inputs 4 t to 4 t + 3. A step's window lies in two words, the second
 * step's half the ring on at the same shift. Its B word: the operand row's bytes 8 (t % 2) to 8 (t % 2) + 7 (inputs
 * 4 t to 4 t + 3 at lane positions tc_moe_lane_position's), bytes 0, 1 of each word (t < 2) or 2, 3. */
#define TC_MOE_FITQ_NATURAL_RUN_WORDS 2
#define TC_MOE_FITQ_NATURAL_LOAD_WORDS \
	(TC_MOE_FITQ_NATURAL_RUN_WORDS * TC_MOE_FITQ_RUNS)
#define TC_MOE_FITQ_NATURAL_B_WORDS \
	2 /* a lane's B words: a uint2 of the k step's 16 bytes */
#define TC_MOE_FITQ_NATURAL_HIGH_QUADS \
	2 /* lanes t >= 2: inputs 8 on, bytes 2 and 3 of each B word */
template <int bits_x2, int codebook = EXL3_CODEBOOK_MUL1, bool natural = false>
struct tc_moe_ring {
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
	static_assert(!natural || codebook == EXL3_CODEBOOK_FITQ,
		      "the natural k order: FITQ's");
	static constexpr int load_words =
		codebook == EXL3_CODEBOOK_A4NX ? TC_MOE_A4NX_LOAD_WORDS :
		natural ? TC_MOE_FITQ_NATURAL_LOAD_WORDS :
		codebook == EXL3_CODEBOOK_FITQ ?
			  TC_MOE_FITQ_LOAD_WORDS :
			  (most_lane_shift() + window_bits + TC_MOE_WORD_BITS -
			   1) / TC_MOE_WORD_BITS;
	static_assert(load_words <= words, "the window fits the ring");
};

/* A lane's window words, the members 4823caa8's (any other changes mul1's instructions); A4NX's lane mask is
 * tc_moe_a4nx_mask's */
template <int bits_x2, int codebook = EXL3_CODEBOOK_MUL1, bool natural = false>
struct tc_moe_window {
	int word[tc_moe_ring<bits_x2, codebook, natural>::load_words];
	int shift;
	__device__ __forceinline__ explicit tc_moe_window(int lane)
	{
		typedef tc_moe_ring<bits_x2, codebook, natural> ring;
		constexpr int run_words =
			natural ? TC_MOE_FITQ_NATURAL_RUN_WORDS :
				  TC_MOE_FITQ_RUN_WORDS;
		int start = (TC_MOE_LANE_STATES * lane + 1) * ring::whole +
			    (ring::odd ? TC_MOE_LANE_HALF_BITS * lane : 0) - TC_MOE_STATE_BITS;
		if (start < 0)
			start += ring::ring_bits;
		if constexpr (codebook == EXL3_CODEBOOK_A4NX)
			start = (int)exl3_a4nx_lane_begin((uint32_t)lane,
							  (uint32_t)bits_x2);
		if constexpr (codebook == EXL3_CODEBOOK_FITQ) {
			const int first_step =
				TC_MOE_FITQ_GROUP_STEPS *
					(lane >> TC_MOE_COLUMN_SHIFT) +
				((lane & TC_MOE_QUAD_MASK) >>
				 (natural ? 0 : 1));
			start = (first_step + 1) *
					TC_MOE_FITQ_STEP_BITS_A_BITS_X2 *
					bits_x2 -
				TC_MOE_WORD_BITS;
			if (start < 0)
				start += ring::ring_bits;
		}
		shift = start & TC_MOE_WORD_BIT_MASK;
		int index = start >> TC_MOE_WORD_SHIFT;
#pragma unroll
		for (int load = 0; load < ring::load_words; load++) {
			/* FITQ: the second run half the ring on */
			const int run_offset =
				codebook == EXL3_CODEBOOK_FITQ ?
					load / run_words *
						(ring::words /
						 TC_MOE_FITQ_RUNS) :
					0;
			const int run_word = codebook == EXL3_CODEBOOK_FITQ ?
						     load % run_words :
						     load;
			word[load] = (index + run_offset + run_word) %
				     ring::words;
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

/* FITQ's value words of a lane's four steps (s0, s0 + 2, s0 + 32, s0 + 34: tc_moe_window) from its two runs of three
 * words: each window times K[step % 4] (s0 % 4 = t / 2), r = (h & 0x87878787) x 0x11 + h (FORMAT.md 6.2) */
template <int bits_x2>
__device__ __forceinline__ void
tc_moe_fitq_steps(const uint32_t (&words)[TC_MOE_FITQ_LOAD_WORDS], int shift,
		  int lane, uint32_t (&steps)[TC_MOE_FITQ_STEP_VALUES])
{
	constexpr int pair_bits = TC_MOE_FITQ_PAIR_STEPS *
				  TC_MOE_FITQ_STEP_BITS_A_BITS_X2 * bits_x2;
	const bool odd_phase = (lane & TC_MOE_LANE_COLUMNS) != 0;
	const uint32_t first = odd_phase ? TC_MOE_FITQ_PHASE_1 :
					   TC_MOE_FITQ_PHASE_0,
		       second = odd_phase ? TC_MOE_FITQ_PHASE_3 :
					    TC_MOE_FITQ_PHASE_2;
	const int later = shift + pair_bits;
	const bool next_word = later >= TC_MOE_WORD_BITS;
#pragma unroll
	for (int run = 0; run < TC_MOE_FITQ_RUNS; run++) {
		const uint32_t *const own = words + run * TC_MOE_FITQ_RUN_WORDS;
		const uint32_t near = __funnelshift_l(own[1], own[0], shift);
		const uint32_t far =
			__funnelshift_l(next_word ? own[TC_MOE_FITQ_RUN_WORDS - 1] : own[1],
					next_word ? own[1] : own[0], later);
		const uint32_t near_hash = near * first, far_hash = far * second;
		steps[TC_MOE_FITQ_PAIR_STEPS * run] =
			(near_hash & TC_MOE_FITQ_SYAV_MASK) *
				TC_MOE_FITQ_SYAV_SPREAD +
			near_hash;
		steps[TC_MOE_FITQ_PAIR_STEPS * run + 1] =
			(far_hash & TC_MOE_FITQ_SYAV_MASK) *
				TC_MOE_FITQ_SYAV_SPREAD +
			far_hash;
	}
}

/* FITQ's u8 A fragment of an INT8 form: a0 output g's values q at inputs 2 t, 2 t + 1, 2 t + 8, 2 t + 9 (the B bytes'
 * k order), a1 output g + 8's */
template <int bits_x2>
__device__ __forceinline__ void
tc_moe_fitq_bytes(const uint32_t (&words)[TC_MOE_FITQ_LOAD_WORDS], int shift,
		  int lane, uint32_t (&fragment)[TC_MOE_FRAGMENT_WORDS])
{
	uint32_t steps[TC_MOE_FITQ_STEP_VALUES];
	tc_moe_fitq_steps<bits_x2>(words, shift, lane, steps);
	const uint32_t pair = (lane & 1) != 0 ? TC_MOE_FITQ_HIGH_PAIR :
						TC_MOE_FITQ_LOW_PAIR;
	fragment[TC_MOE_A0] = __byte_perm(steps[0], steps[1], pair);
	fragment[TC_MOE_A1] = __byte_perm(steps[TC_MOE_FITQ_PAIR_STEPS],
					  steps[TC_MOE_FITQ_PAIR_STEPS + 1], pair);
}

/* FITQ's multiplier K[t] of the natural k order's steps 4 g + t and 4 g + t + 32 (FORMAT.md 6.2's K[step % 4]) */
__device__ __forceinline__ uint32_t tc_moe_fitq_natural_phase(int quad)
{
	return quad == TC_MOE_FITQ_K0 ? TC_MOE_FITQ_PHASE_0 :
	       quad == TC_MOE_FITQ_K1 ? TC_MOE_FITQ_PHASE_1 :
	       quad == TC_MOE_FITQ_K2 ? TC_MOE_FITQ_PHASE_2 :
					TC_MOE_FITQ_PHASE_3;
}

/* FITQ's u8 A fragment in the natural k order: a0 step 4 g + t's value word (output g, inputs 4 t to 4 t + 3), a1
 * step 4 g + t + 32's (output g + 8), each from its run's two words: r = (h & 0x87878787) x 0x11 + h, h = window x
 * K[t] */
template <int bits_x2>
__device__ __forceinline__ void tc_moe_fitq_natural_bytes(
	const uint32_t (&words)[TC_MOE_FITQ_NATURAL_LOAD_WORDS], int shift,
	uint32_t phase, uint32_t (&fragment)[TC_MOE_FRAGMENT_WORDS])
{
#pragma unroll
	for (int run = 0; run < TC_MOE_FITQ_RUNS; run++) {
		const uint32_t *const own =
			words + run * TC_MOE_FITQ_NATURAL_RUN_WORDS;
		const uint32_t hash =
			__funnelshift_l(own[1], own[0], shift) * phase;
		fragment[run == 0 ? TC_MOE_A0 : TC_MOE_A1] =
			(hash & TC_MOE_FITQ_SYAV_MASK) *
				TC_MOE_FITQ_SYAV_SPREAD +
			hash;
	}
}

/* A natural-order lane's B word from its uint2 of the k step's operand bytes (TC_MOE_FITQ_NATURAL_B_WORDS) */
__device__ __forceinline__ uint32_t tc_moe_fitq_natural_b(uint2 both,
							  uint32_t pair)
{
	return __byte_perm(both.x, both.y, pair);
}

/* FITQ's FP16 A fragment: q - 128 of a0 (output g, inputs 2 t, 2 t + 1), a1 (g + 8), a2 (g, inputs + 8), a3, exact
 * (each q in the mantissa of 1024, less 1152); the products take the centre's residual 1.64453125 times the
 * operand's sum after (TC_MOE_FITQ_CENTRE_RESIDUAL) */
template <int bits_x2>
__device__ __forceinline__ void
tc_moe_fitq_fragment(const uint32_t (&words)[TC_MOE_FITQ_LOAD_WORDS], int shift,
		     int lane, uint32_t (&fragment)[TC_MOE_FRAGMENT_WORDS])
{
	uint32_t steps[TC_MOE_FITQ_STEP_VALUES];
	tc_moe_fitq_steps<bits_x2>(words, shift, lane, steps);
	const uint32_t halves = (lane & 1) != 0 ? TC_MOE_FITQ_HIGH_HALVES :
						  TC_MOE_FITQ_LOW_HALVES;
	const uint32_t bias = TC_MOE_FITQ_HALF_BIAS;
	/* steps 0, 1, 2, 3: a0, a2, a1, a3 */
	const int fragment_of[TC_MOE_FITQ_STEP_VALUES] = { TC_MOE_A0, TC_MOE_A2,
							   TC_MOE_A1,
							   TC_MOE_A3 };
#pragma unroll
	for (int step = 0; step < TC_MOE_FITQ_STEP_VALUES; step++) {
		const uint32_t placed = __byte_perm(
			steps[step], TC_MOE_FITQ_HALF_HIGH_BYTES, halves);
		const __half2 value = __hsub2(*(const __half2 *)&placed,
					      *(const __half2 *)&bias);
		fragment[fragment_of[step]] = *(const uint32_t *)&value;
	}
}

/* The sum of a lane's four FP16 B values (an F16 form's k step of its column), in FP32 */
__device__ __forceinline__ float tc_moe_half_sum(uint2 b)
{
	const float2 first = __half22float2(*(const __half2 *)&b.x),
		     second = __half22float2(*(const __half2 *)&b.y);
	return __fadd_rn(__fadd_rn(first.x, first.y),
			 __fadd_rn(second.x, second.y));
}

/* FITQ's row scales: FP32 [outputs] after a matrix's trellis, suh and svh (exl3_storage.h) */
__device__ __forceinline__ const float *
tc_moe_fitq_row_scales(const void *matrix, int64_t inputs, int64_t outputs,
		       int bits_x2)
{
	return (const float *)((const char *)matrix +
			       exl3_code_bytes((uint64_t)inputs,
					       (uint64_t)outputs,
					       (uint32_t)bits_x2) +
			       (inputs + outputs) * TC_MOE_HALFWORD_BYTES);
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
 * the peak), q = rint(t); I8X2 also rint(254 (t - q)) in the lo row's place; each at most 127 in magnitude. order:
 * the products' k order (lane tiles: input k at byte k, the natural order; else tc_moe_lane_position's). combined
 * (I8X2): each value's 254 q + its lo byte, its part of a column sum 254 S(hi) + S(lo). */
__device__ __forceinline__ int tc_moe_int8(float value)
{
	return max(min(__float2int_rn(value), TC_MOE_INT8_MOST),
		   -TC_MOE_INT8_MOST);
}
template <int form, int order = EXL3_TC_FRAGMENT_ORDER, int count>
__device__ __forceinline__ void
tc_moe_store_bytes(const float (&value)[count], int lane, int first,
		   float inverse, __half *high, __half *low,
		   int *combined = nullptr)
{
#pragma unroll
	for (int index = 0; index < count; index++) {
		const int64_t k = first + lane + TC_MOE_WARP * index;
		const int64_t at = order == EXL3_TC_LANE_TILES ?
					   k :
					   tc_moe_lane_position(k);
		const float scaled = __fmul_rn(value[index], inverse);
		const int rounded = tc_moe_int8(scaled);
		((int8_t *)high)[at] = (int8_t)rounded;
		if constexpr (form == EXL3_TC_FORM_I8X2) {
			const int second = tc_moe_int8(
				__fmul_rn(__fsub_rn(scaled, (float)rounded),
					  TC_MOE_I8X2_SECOND_FLOAT));
			((int8_t *)low)[at] = (int8_t)second;
			if (combined != nullptr)
				combined[index] =
					TC_MOE_I8X2_SECOND * rounded + second;
		}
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
 * [pair][projection][slice] (an INT8 form: its bytes and step, tc_moe_store_bytes). down_bits_x2: the calling
 * entry's (exl3_tc.h); unused here, it gives a split entry its own instantiation, so the one-width entries' static
 * block_peaks stay theirs alone and their code as built before the split entries. order: the products' k order
 * (tc_moe_store_bytes). shared_rows: a shared-row entry (tc_operands'), its own instantiation and block_peaks, and
 * I8X2's column sums: each slice's 254 S(hi) + S(lo) of the row's bytes (the integers the products' dp4a parts sum),
 * as int bits at the up place after the row's 2^-e (TC_MOE_COLUMN_SUMS_PLACE). */
template <int scale_k, int split, int form = EXL3_TC_FORM_F16,
	  int down_bits_x2 = 0, int order = EXL3_TC_FRAGMENT_ORDER, bool shared_rows = false>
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
	constexpr int64_t slices = TC_MOE_HIDDEN / scale_k * split;
	/* shared rows' column sums: a warp's columns reach at most two slices, each warp's two sums added at their
	 * slices' totals */
	constexpr bool column_sums = shared_rows && form == EXL3_TC_FORM_I8X2;
	constexpr int slice_columns = scale_k / split,
		      warp_columns = blocks_per_warp * TC_MOE_TRANSFORM;
	static_assert(!column_sums || (slice_columns >= warp_columns &&
				       slices <= TC_MOE_ROUTE_THREADS),
		      "a warp's columns in at most two slices");
	__shared__ int slice_totals[column_sums ? slices : 1];
	const int first_slice = warp * warp_columns / slice_columns;
	int parts[TC_MOE_WARP_SLICES] = { 0, 0 };
	if (column_sums && threadIdx.x < slices)
		slice_totals[threadIdx.x] = 0;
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
		else { /* bytes from the row's start: the group's columns from group x scale_k */
			const int first = group * scale_k +
					  (member * blocks_per_warp + sub) *
						  TC_MOE_TRANSFORM;
			int combined[TC_MOE_LANE_VALUES];
			tc_moe_store_bytes<form, order>(
				value[sub], lane, first,
				tc_moe_int8_inverse(group_peak),
				high - (int64_t)group * scale_k,
				high - (int64_t)group * scale_k + TC_MOE_HIDDEN,
				column_sums ? combined : nullptr);
			if constexpr (column_sums)
#pragma unroll
				for (int index = 0; index < TC_MOE_LANE_VALUES;
				     index++) {
					const bool later =
						(first + lane +
						 TC_MOE_WARP * index) /
							slice_columns !=
						first_slice;
					parts[0] += later ? 0 : combined[index];
					parts[1] += later ? combined[index] : 0;
				}
		}
	}
	if constexpr (column_sums) {
		const int first_total =
				  __reduce_add_sync(TC_MOE_FULL_MASK, parts[0]),
			  second_total =
				  __reduce_add_sync(TC_MOE_FULL_MASK, parts[1]);
		if (lane == 0) {
			atomicAdd(&slice_totals[first_slice], first_total);
			if (((warp + 1) * warp_columns - 1) / slice_columns !=
			    first_slice)
				atomicAdd(&slice_totals[first_slice + 1],
					  second_total);
		}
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
	if constexpr (column_sums) {
		__syncthreads();
		if (threadIdx.x < slices)
			unscale[(pair * TC_MOE_OPERAND_PROJECTIONS +
				 TC_MOE_COLUMN_SUMS_PLACE) *
					slices +
				threadIdx.x] =
				__int_as_float(slice_totals[threadIdx.x]);
	}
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
/* a lane's B load: its operand, or FITQ's natural order's uint2 (tc_moe_fitq_natural_b) */
template <typename operand, bool natural> struct tc_moe_b_load {
	typedef operand type;
};
template <typename operand> struct tc_moe_b_load<operand, true> {
	typedef uint2 type;
};

/* One warp item: column_tiles n16 output tiles x k_steps k16 steps (one K slice) of one route tile with `groups` n8
 * groups of 4 rows (lane r < rows holds the tile's row r's pair in row_of). The column tiles of a k step lie
 * adjacent in the trellis (16-byte aligned: the route kernel traps on any other). Ring: each k step's trellis bytes
 * go through the warp's shared ring, stages - 1 steps
 * ahead of the decode, the window words of tile j + 1 read while tile j decodes. Otherwise: per-lane loads one step
 * ahead in registers with an L2 prefetch TC_MOE_PREFETCH_STEPS ahead. The next step's B fragments load meanwhile.
 * item_slices 2: slices `slice` and `slice + 1` in one pass of the ring (2 k_steps steps); each slice's sums start
 * at 0 and end at its last step, so each partial is the one-slice item's: at the first slice's end its hi + lo sums
 * go to the warp's shared stash (TC_MOE_STASH_BYTES, the lanes quad < 2), at the item's end out with its 2^-e.
 * pointer_steps (A4NX's I8X2 through the ring, exl3_tc_entries.pointer_passes): the steps two a loop turn while every
 * refill and B load lies within the item, B and the refills at running pointers, the turn's stages from its first
 * step (no predicate, no address from the step index), the last steps in the loop of the others; the same MMAs in
 * the same order. */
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
 * EXL3_A4NX_SCALE.
 * FITQ (codebook): the FP16 form's A is q - 128 and each B column's sum of its values (FP32, its four lanes) times
 * 1.64453125 is added to the hi + lo sums; an INT8 form's u8 A is q (I8X2, I8), each sum 256 S - 32347 S(column) in 64
 * bits (I8X2: 254 hi + lo), times the step and the output's row scale / 256; both times the row scale (row_scales,
 * the matrix's [outputs]). One slice an item. natural: FITQ's INT8 forms in the natural k order (exl3_tc_records.h
 * enum exl3_tc_k_order), the same sums. */
template <int groups, int column_tiles, int k_steps, int bits_x2, int codebook,
	  int load, int item_slices = 1, int form = EXL3_TC_FORM_F16,
	  bool natural = false, bool pointer_steps = false>
__device__ __forceinline__ void
tc_moe_item(const struct tc_moe_products &p, int projection_index, int slice,
	    int row_of, int rows, const uint16_t *trellis, int64_t tiles_n,
	    int first_tile, int lane,
	    const tc_moe_window<bits_x2, codebook, natural> &window,
	    unsigned char *ring, float *output, float *stash = nullptr,
	    const float *row_scales = nullptr)
{
	static_assert(item_slices == 1 || item_slices == TC_MOE_PAIRED_SLICES, "one or two slices an item");
	constexpr bool integer = form != EXL3_TC_FORM_F16,
		       one_plane = tc_moe_one_plane(form),
		       split = form == EXL3_TC_FORM_I8_SPLIT;
	static_assert(!one_plane || groups == 1,
		      "one plane: one n8 group of 8 rows");
	constexpr bool fitq = codebook == EXL3_CODEBOOK_FITQ;
	static_assert(!integer || ((codebook == EXL3_CODEBOOK_A4NX ||
				    (fitq && !split)) &&
				   item_slices == 1),
		      "an INT8 form: A4NX's or FITQ's (not I8_SPLIT), one slice an item");
	static_assert(!fitq || item_slices == 1, "FITQ: one slice an item");
	static_assert(!natural || (fitq && integer),
		      "the natural k order: FITQ's INT8 forms");
	static_assert(!pointer_steps || (load == TC_MOE_LOAD_RING && form == EXL3_TC_FORM_I8X2 &&
					 codebook == EXL3_CODEBOOK_A4NX),
		      "pointer steps: A4NX's I8X2 through the ring");
	typedef typename tc_moe_lane_words<integer>::operand b_word;
	typedef typename tc_moe_b_load<b_word, natural>::type b_load;
	typedef typename tc_moe_lane_words<integer>::sum sum_type;
	constexpr int step_words = integer ? TC_MOE_STEP_INT8_WORDS :
					     TC_MOE_STEP_UINT2;
	constexpr int steps = item_slices * k_steps;
	constexpr float stored_scale =
		codebook == EXL3_CODEBOOK_A4NX ? EXL3_A4NX_SCALE : 1.0f;
	typedef tc_moe_ring<bits_x2, codebook, natural> ring_shape;
	constexpr int tile_words = ring_shape::tile_halfwords / TC_MOE_WORD_HALFWORDS;
	constexpr int step_bytes = tc_moe_step_bytes(column_tiles, bits_x2);
	constexpr int stages = tc_moe_ring_stages(column_tiles, bits_x2);
	const int first_step = slice * k_steps, slices = p.k_tiles / k_steps;
	const int64_t row_halves = TC_MOE_HI_LO_ROWS * (int64_t)p.k_tiles * TC_MOE_TILE;
	const int quad = lane & TC_MOE_QUAD_MASK, column = lane >> TC_MOE_COLUMN_SHIFT;
	/* the natural k order: the multiplier K[t] and the B bytes' permutation */
	const uint32_t natural_phase =
			       natural ? tc_moe_fitq_natural_phase(quad) : 0u,
		       natural_pair = quad < TC_MOE_FITQ_NATURAL_HIGH_QUADS ?
					      TC_MOE_FITQ_LOW_PAIR :
					      TC_MOE_FITQ_HIGH_PAIR;
	(void)natural_phase;
	(void)natural_pair;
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
				(natural ? TC_MOE_FITQ_NATURAL_B_WORDS *
						   (quad & 1) :
					   quad);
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
	b_load b_next[groups];
#pragma unroll
	for (int group = 0; group < groups; group++) {
		if constexpr (natural)
			b_next[group] =
				b_present[group] ?
					__ldg((const uint2 *)b_source[group]) :
					make_uint2(0u, 0u);
		else if constexpr (integer)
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
	float half_sums[groups]; /* FITQ's FP16 form: its B column's sum */
	(void)column_sums;
	(void)split_sums;
	(void)half_sums;
#pragma unroll
	for (int group = 0; group < groups; group++) {
		column_sums[group] = 0;
		half_sums[group] = 0.0f;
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
	/* pointer steps: the steps whose refills (stages - 1 on) and B loads (one on) lie in the item, two a turn */
	constexpr int turned =
		pointer_steps ? (steps - stages + 1) / TC_MOE_RING_TURN_STEPS * TC_MOE_RING_TURN_STEPS : 0;
	if constexpr (pointer_steps) {
		const b_word *b_pointer[groups]; /* the next step's B */
#pragma unroll
		for (int group = 0; group < groups; group++)
			b_pointer[group] = b_source[group] + step_words;
		const uint32_t refill_base = ring_base + lane * TC_MOE_CHUNK_BYTES;
		/* step `later` (0 or 1) of a turn at stage `at`: B one step on, the step stages - 1 on into stage
		 * `refill` (the step before's: every lane read it before the barrier); the stage's read bases opaque,
		 * so each tile's reads are a base and a constant offset */
		const auto ring_step = [&](int later, uint32_t at, uint32_t refill) {
			uint32_t read[ring_shape::load_words];
#pragma unroll
			for (int index = 0; index < ring_shape::load_words; index++)
				asm("mov.u32 %0, %1;" : "=r"(read[index]) : "r"(ring_read[index] + at));
			const auto tile_words_of = [&](int j) {
#pragma unroll
				for (int index = 0; index < ring_shape::load_words; index++)
					asm volatile("ld.shared.u32 %0, [%1];"
						     : "=r"(words[j][index])
						     : "r"(read[index] + j * tile_words * TC_MOE_WORD_BYTES));
			};
			b_word b[groups];
#pragma unroll
			for (int group = 0; group < groups; group++) {
				b[group] = b_next[group];
				b_next[group] = __ldg(b_pointer[group] + later * step_words);
				column_sums[group] = __dp4a((int)b[group], (int)TC_MOE_BYTE_ONES, column_sums[group]);
			}
			asm volatile("cp.async.wait_group %0;" ::"n"(stages - TC_MOE_RING_OPEN_STAGES));
			asm volatile("bar.warp.sync -1;" ::: "memory");
			tile_words_of(0);
#pragma unroll
			for (int chunk = 0; chunk < step_bytes / TC_MOE_CHUNK_BYTES; chunk += TC_MOE_WARP)
				if (chunk + lane < step_bytes / TC_MOE_CHUNK_BYTES)
					asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
							     refill_base + refill + chunk * TC_MOE_CHUNK_BYTES),
						     "l"(fill + chunk * TC_MOE_CHUNK_BYTES));
			asm volatile("cp.async.commit_group;");
			fill += stride * TC_MOE_HALFWORD_BYTES;
#pragma unroll
			for (int j = 0; j < column_tiles; j++) {
				if (j + 1 < column_tiles)
					tile_words_of(j + 1);
				uint32_t a[TC_MOE_FRAGMENT_WORDS];
				tc_moe_a4nx_bytes<bits_x2>(words[j], window.shift, tc_moe_a4nx_mask<bits_x2>(lane), a);
#pragma unroll
				for (int group = 0; group < groups; group++)
					tc_moe_imma(a[TC_MOE_A0], a[TC_MOE_A1], b[group], sums[j][group]);
			}
		};
		uint32_t before = (stages - 1) * step_bytes; /* the stage of the step before a turn */
#pragma unroll 1
		for (int k_step = 0; k_step < turned; k_step += TC_MOE_RING_TURN_STEPS) {
			const uint32_t first = (k_step & (stages - 1)) * step_bytes; /* even: the second's no wrap */
			ring_step(0, first, before);
			ring_step(1, first + step_bytes, first);
			before = first + step_bytes;
#pragma unroll
			for (int group = 0; group < groups; group++)
				b_pointer[group] += TC_MOE_RING_TURN_STEPS * step_words;
		}
	}
#pragma unroll 1
	for (int k_step = turned; k_step < steps; k_step++) {
		const bool more = k_step + 1 < steps;
		b_word b[groups];
#pragma unroll
		for (int group = 0; group < groups; group++) {
			if constexpr (natural) {
				b[group] = tc_moe_fitq_natural_b(b_next[group],
								 natural_pair);
				if (more && b_present[group])
					b_next[group] = __ldg((
						const uint2 *)(b_source[group] +
							       step_words *
								       (k_step +
									1)));
			} else {
				b[group] = b_next[group];
				if (more && b_present[group])
					b_next[group] = __ldg(
						b_source[group] +
						step_words * (k_step + 1));
			}
			if constexpr (integer)
				column_sums[group] = __dp4a(
					(int)b[group], (int)TC_MOE_BYTE_ONES,
					column_sums[group]);
			else if constexpr (fitq)
				half_sums[group] =
					__fadd_rn(half_sums[group],
						  tc_moe_half_sum(b[group]));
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
			else if constexpr (natural)
				tc_moe_fitq_natural_bytes<bits_x2>(
					words[j], window.shift, natural_phase,
					a);
			else if constexpr (integer && fitq)
				tc_moe_fitq_bytes<bits_x2>(
					words[j], window.shift, lane, a);
			else if constexpr (fitq)
				tc_moe_fitq_fragment<bits_x2>(
					words[j], window.shift, lane, a);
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
	/* FITQ's FP16 form: each B column's sum from its four lanes; the row scales / 256 of an INT8 form or as they
	 * are of the FP16 form, of this lane's outputs */
	float half_total[groups];
	float own_scales[fitq ? column_tiles : 1][TC_MOE_OUTPUT_HALVES];
	(void)half_total;
	(void)own_scales;
	if constexpr (fitq) {
#pragma unroll
		for (int group = 0; group < groups; group++) {
			float total = half_sums[group];
#pragma unroll
			for (int distance = 1; distance < TC_MOE_QUAD_LANES;
			     distance <<= 1)
				total = __fadd_rn(
					total,
					__shfl_xor_sync(TC_MOE_FULL_MASK, total,
							distance));
			half_total[group] = total;
		}
#pragma unroll
		for (int j = 0; j < column_tiles; j++)
#pragma unroll
			for (int half = 0; half < TC_MOE_OUTPUT_HALVES; half++)
				own_scales[j][half] = __fmul_rn(
					__ldg(row_scales +
					      (first_tile + j) * TC_MOE_TILE +
					      column +
					      TC_MOE_HALF_OUTPUTS * half),
					integer ? 1.0f / EXL3_FITQ_CENTRE_DENOMINATOR :
						  1.0f);
	}
	float *const last_output = output + (item_slices - 1) * p.slice_stride + first_tile * TC_MOE_TILE + column;
#pragma unroll
	for (int group = 0; group < groups; group++) {
#pragma unroll
		for (int pair = 0; pair < TC_MOE_LANE_COLUMNS; pair++) {
			const int row = tc_moe_sum_row<form>(group, quad, pair);
			const int64_t assignment = __shfl_sync(TC_MOE_FULL_MASK, row_of, row < rows ? row : 0);
			float *const row_output = last_output + assignment * output_stride;
			/* FITQ's FP16 form: the centre's residual times the row's hi and lo columns' sums */
			float residual = 0.0f;
			(void)residual;
			if constexpr (fitq && !integer) {
				const int hi_column =
					TC_MOE_LANE_COLUMNS *
						(quad & 1) +
					pair;
				residual = __fmul_rn(
					TC_MOE_FITQ_CENTRE_RESIDUAL,
					__fadd_rn(
						__shfl_sync(
							TC_MOE_FULL_MASK,
							half_total[group],
							hi_column
								<< TC_MOE_COLUMN_SHIFT),
						__shfl_sync(
							TC_MOE_FULL_MASK,
							half_total[group],
							(hi_column +
							 TC_MOE_GROUP_ROWS)
								<< TC_MOE_COLUMN_SHIFT)));
			}
#pragma unroll
			for (int j = 0; j < column_tiles; j++) {
#pragma unroll
				for (int half = 0; half < TC_MOE_OUTPUT_HALVES; half++) {
					const int index = TC_MOE_LANE_COLUMNS * half + pair;
					if constexpr (integer && fitq) {
						float *const at =
							row_output +
							j * TC_MOE_TILE +
							TC_MOE_HALF_OUTPUTS *
								half;
						const long long value =
							(long long)EXL3_FITQ_CENTRE_DENOMINATOR *
								sums[j][group]
								    [index] -
							(long long)EXL3_FITQ_CENTRE_NUMERATOR *
								column_sum[group]
									  [pair];
						long long total = value;
						if constexpr (!one_plane) {
							const long long low = __shfl_xor_sync(
								TC_MOE_FULL_MASK,
								value,
								TC_MOE_LO_PARTNER);
							total = TC_MOE_I8X2_SECOND *
									value +
								low;
						}
						if ((one_plane ||
						     quad < TC_MOE_HI_QUADS) &&
						    row < rows)
							*at = __fmul_rn(
								__fmul_rn(
									__ll2float_rn(
										total),
									unscale[group]
									       [pair]),
								own_scales[j]
									  [half]);
					} else if constexpr (integer) {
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
						if constexpr (fitq) {
							if (quad < TC_MOE_HI_QUADS &&
							    row < rows)
								row_output[j * TC_MOE_TILE +
									   TC_MOE_HALF_OUTPUTS *
										   half] = __fmul_rn(
									__fmul_rn(
										__fadd_rn(
											__fadd_rn(
												sums[j]
												    [group]
												    [index],
												low),
											residual),
										unscale[group]
										       [pair]),
									own_scales[j]
										  [half]);
						} else if (quad < TC_MOE_HI_QUADS &&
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

/* ---- FITQ's I8X2 in lane tiles (exl3_tc_records.h enum exl3_tc_k_order) ----
 * A pass is 4 k steps of the item's 8 output tiles, 32 tiles: lane 4 g + t owns output tile g, k tile t (k step 4 pass
 * + t). It decodes a stretch of its tile's 64 steps once a pass, each window a funnel shift at a fixed offset of the
 * stretch's words in registers, the next pass's words loading in behind (no ring). MMA (j, f) is m16n8k32: rows g and
 * g + 8 the tile's outputs 2 j and 2 j + 1, k 4 t + e and 16 + 4 t + e its inputs 8 f + e and 8 f + 4 + e, so A is the
 * value words of steps 8 j + 2 f (a0), 8 j + 4 + 2 f (a1) and the next steps (a2, a3); B column g's 16 bytes of k tile
 * t, the operand rows in the natural k order (tc_moe_store_bytes): words 2 f and 2 f + 1. A lane's sums are outputs
 * 2 j + {0, 1} of its tile for columns 2 t, 2 t + 1, and an all-ones A's MMAs give its columns' byte sums: the fragment
 * order's integer sums, the same bits. The layout follows Morrowmake TensorFold's FITQ decode kernels (Apache-2.0); the
 * code is this engine's own. */
#define TC_MOE_LANE_PASS_STEPS 4 /* k steps a pass: one k tile a lane */
#define TC_MOE_LANE_OUTPUT_PAIRS \
	8 /* j: MMAs a k half, a tile's outputs 2 j, 2 j + 1 */
#define TC_MOE_LANE_K_HALVES 2 /* f: a tile's inputs 0 to 7, 8 to 15 */
#define TC_MOE_LANE_HALF_STEPS 2 /* f's steps in each four of a pair's: 2 f and 2 f + 1 */
#define TC_MOE_LANE_STEP_WORDS 4 /* a tile row's (output's) steps */
#define TC_MOE_LANE_WINDOW_BITS 32
#define TC_MOE_LANE_BUFFERS 2 /* B: a pass computed while the next one loads */
#define TC_MOE_LANE_PAIR_STEPS \
	8 /* a pair j's steps: 8 j to 8 j + 7, both k halves */
#define TC_MOE_LANE_WIDE_LOAD 4 /* a 16-byte load's words */
#define TC_MOE_LANE_NARROW_LOAD \
	2 /* an 8-byte load's: a stretch's words not 16-byte aligned */
#define TC_MOE_LANE_TURN_PASSES 2 /* pointer passes: a loop turn's passes where they fit, B in each buffer in turn */
/* lean items of shared rows: adjacent slices an item, at most (tc_moe_lane_item's lane_slices) */
#define TC_MOE_LANE_ITEM_SLICES 4
/* the least share of the warps the items fill with that many slices an item (tc_products') */
#define TC_MOE_LANE_FILL_NUMERATOR 4
#define TC_MOE_LANE_FILL_DENOMINATOR 5
#define TC_MOE_LEAN_LANES \
	2 /* lean items: a hi lane and its lo partner, each finishing every second pair */
/* a stretch of `pairs` pairs (steps 8 j to 8 (j + pairs) - 1 of its first j): its windows lie in its tile's words
 * base - 1 to base + span - 1, round the tile (base the stretch's first word; base - 1 a wrapping window's high word),
 * registers 0 to span */
__host__ __device__ constexpr int tc_moe_lane_span(int pairs, int bits_x2)
{
	return pairs * TC_MOE_LANE_PAIR_STEPS *
	       TC_MOE_FITQ_STEP_BITS_A_BITS_X2 * bits_x2 / TC_MOE_WORD_BITS;
}
/* a stretch's step's window, the 32 bits ending at bit (step + 1) x kS of the stretch: its first bit, from register
 * 0's */
__host__ __device__ constexpr int tc_moe_lane_window_start(int step,
							   int bits_x2)
{
	return (step + 1) * TC_MOE_FITQ_STEP_BITS_A_BITS_X2 * bits_x2;
}
/* the register of a window's first bit, its high word */
__host__ __device__ constexpr int tc_moe_lane_window_word(int step, int bits_x2)
{
	return tc_moe_lane_window_start(step, bits_x2) >> TC_MOE_WORD_SHIFT;
}
/* whether a stretch's step reads one of registers first to last */
__host__ __device__ constexpr bool tc_moe_lane_reads(int step, int first,
						     int last, int bits_x2)
{
	const int high = tc_moe_lane_window_word(step, bits_x2);
	const int low = (tc_moe_lane_window_start(step, bits_x2) &
			 TC_MOE_WORD_BIT_MASK) == 0 ?
				high :
				high + 1;
	return first <= low && high <= last;
}
/* the last of a stretch's pairs whose steps read registers first to last, -1 for none: free for the next pass's after
 * it */
__host__ __device__ constexpr int tc_moe_lane_last_pair(int first, int last,
							int bits_x2, int pairs)
{
	int found = -1;
	for (int step = 0; step < TC_MOE_LANE_PAIR_STEPS * pairs; step++)
		if (tc_moe_lane_reads(step, first, last, bits_x2))
			found = step / TC_MOE_LANE_PAIR_STEPS;
	return found;
}
/* a constant as a type: a generic lambda's template argument (the pointer passes' B buffer) */
template <int value> struct tc_moe_constant {
	static constexpr int number = value;
};
/* a stretch's step's value word (step a constant once unrolled: fixed registers and shift) */
template <int bits_x2, int registers>
__device__ __forceinline__ uint32_t
tc_moe_lane_value_at(const uint32_t (&words)[registers], int step)
{
	const int high = tc_moe_lane_window_word(step, bits_x2),
		  shift = tc_moe_lane_window_start(step, bits_x2) &
			  TC_MOE_WORD_BIT_MASK;
	const uint32_t window =
		shift == 0 ?
			words[high] :
			__funnelshift_l(words[high + 1], words[high], shift);
	const uint32_t hash =
		window *
		(step % TC_MOE_LANE_STEP_WORDS == TC_MOE_FITQ_K0 ? TC_MOE_FITQ_PHASE_0 :
		 step % TC_MOE_LANE_STEP_WORDS == TC_MOE_FITQ_K1 ? TC_MOE_FITQ_PHASE_1 :
		 step % TC_MOE_LANE_STEP_WORDS == TC_MOE_FITQ_K2 ? TC_MOE_FITQ_PHASE_2 :
								   TC_MOE_FITQ_PHASE_3);
	return (hash & TC_MOE_FITQ_SYAV_MASK) * TC_MOE_FITQ_SYAV_SPREAD + hash;
}
__device__ __forceinline__ void
tc_moe_imma_k32(const uint32_t (&a)[TC_MOE_FRAGMENT_WORDS], uint32_t b0,
		uint32_t b1, int (&d)[TC_MOE_MMA_RESULTS])
{
	asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
	    "{%0, %1, %2, %3};"
	    : "+r"(d[0]), "+r"(d[1]), "+r"(d[TC_MOE_LANE_COLUMNS]), "+r"(d[TC_MOE_LANE_COLUMNS + 1])
	    : "r"(a[TC_MOE_A0]), "r"(a[TC_MOE_A1]), "r"(a[TC_MOE_A2]),
	      "r"(a[TC_MOE_A3]), "r"(b0), "r"(b1));
}
/* outputs 2 j and 2 j + 1 of each tile for the stretch of `pairs` pairs from first_pair (a multiple of pairs): two n8
 * groups take a tile's outputs in two stretches, a loop's turns (one stretch's code: their sums never live together),
 * one group the whole tile. The pairs run in order, each pass's (a pair's steps read one part of the stretch), and a
 * load's words of the next pass load into the registers of the current one's right after its last pair reads them, a
 * pass ahead with one stretch's words live; the word before the stretch loads apart, after the first pair. stream:
 * the trellis words repacked as the lane stream (exl3_tc_lane_stream_word): registers 0 to span - 1 are the stretch's
 * words from the one before it, each load a chunk of the lane's place in the warp's 512 contiguous bytes; register
 * span the stretch's last word, a whole tile's register 0's word again (copied at each pass), a stretch's loaded
 * apart. rolled (two blocks a multiprocessor at 128 registers): the passes a loop's turns, B a pass ahead in the
 * second register set and moved to the first after each pass, and the item's epilogue state in a per-warp shared
 * slot across the passes (the same arithmetic in the same order). pointer_passes (rolled, the lane stream): the loads
 * at running pointers a pass's stride on (no address from the pass index), every pass in a loop of a constant count
 * (the last pass loads its own words again, unread: no predicate), two passes a turn with B in each buffer in turn
 * where they fit 128 registers with no spill, and the column sums each lane's dp4a part of its B column, summed by
 * the quad at the end (no all-ones MMA): the same MMAs in the same order, the same integers. shared_pairs (a call's
 * shared gate/up operand rows, exl3_tc_entries.shared_gate_up_rows; gate/up only): a pair's B operand and its 2^-e
 * are its row's, at the place of the row's first pair and the gate projection (tc_moe_operand_place). */
struct tc_moe_item_state {
	float *output;
	const float *row_scales;
	int rows, projection_index, slice, first_tile, first_pair;
	int left; /* lane_slices: the item's slices after this one */
};
/* The place of a pair's operand row and 2^-e among [pair][projection]: its own, or (shared_pairs, the pairs of a row)
 * its row's first pair's gate projection's. */
template <int shared_pairs>
__device__ __forceinline__ int64_t
tc_moe_operand_place(int64_t assignment, int projections, int projection_index)
{
	/* a pair index is never negative: its row by a 32-bit unsigned division */
	if constexpr (shared_pairs != 0)
		return (int64_t)((uint32_t)assignment /
				 (uint32_t)shared_pairs) *
		       (shared_pairs * projections);
	return assignment * projections + projection_index;
}
template <int groups, int k_steps, int bits_x2,
	  int pairs = TC_MOE_LANE_OUTPUT_PAIRS, bool stream = false,
	  bool rolled = false, int shared_pairs = 0, bool pointer_passes = false,
	  bool lean_items = false, int lane_slices = 1>
__device__ __forceinline__ void
tc_moe_lane_item(const struct tc_moe_products &p, int projection_index,
		 int slice, int row_of, int rows, const uint16_t *trellis,
		 int64_t tiles_n, int first_tile, int lane, int first_pair,
		 float *output, const float *row_scales, int item_left = 0)
{
	constexpr int slots = rolled ? TC_MOE_LANE_THREADS / TC_MOE_WARP : 1;
	__shared__ struct tc_moe_item_state item_states[slots];
	__shared__ int item_rows[slots][TC_MOE_WARP];
	if constexpr (rolled) {
		const int warp = threadIdx.x >> TC_MOE_WARP_SHIFT;
		__syncwarp();
		if (lane == 0)
			item_states[warp] =
				tc_moe_item_state{ output,     row_scales,
						   rows,       projection_index,
						   slice,      first_tile,
						   first_pair, item_left };
		item_rows[warp][lane] = row_of;
		if constexpr (lane_slices > 1)
			__syncwarp(); /* the state before its readers (slice_follows) */
	}
	static_assert(!pointer_passes || (stream && rolled), "pointer passes: the two-block lane stream");
	static_assert(!lean_items || pointer_passes,
		      "lean items: the pointer passes' lane stream");
	static_assert(lane_slices == 1 || (lean_items && rolled),
		      "slices an item: the lean items' rolled state");
	constexpr int passes = k_steps / TC_MOE_LANE_PASS_STEPS;
	constexpr int tile_words = TC_MOE_RING_WORDS_A_BITS_X2 * bits_x2,
		      span = tc_moe_lane_span(pairs, bits_x2);
	constexpr int load_words = span % TC_MOE_LANE_WIDE_LOAD == 0 ?
					   TC_MOE_LANE_WIDE_LOAD :
					   TC_MOE_LANE_NARROW_LOAD,
		      loads = span / load_words;
	static_assert(k_steps % TC_MOE_LANE_PASS_STEPS == 0, "whole passes");
	static_assert(span % load_words == 0 && tile_words % span == 0,
		      "whole loads, whole stretches");
	const int first_step = slice * k_steps;
	const int64_t row_halves =
		TC_MOE_HI_LO_ROWS * (int64_t)p.k_tiles * TC_MOE_TILE;
	const int quad = lane & TC_MOE_QUAD_MASK,
		  tile = lane >> TC_MOE_COLUMN_SHIFT;
	/* B: column `tile` of group g, the hi (tile < 4) or lo plane of row 4 g + tile % 4 (an absent row: row 0's, its
	 * sums never stored); k tile quad of a pass */
	const uint4 *b_source[groups];
#pragma unroll
	for (int group = 0; group < groups; group++) {
		const int row = TC_MOE_GROUP_ROWS * group +
				(tile & TC_MOE_GROUP_ROW_MASK);
		const int64_t assignment = __shfl_sync(TC_MOE_FULL_MASK, row_of,
						       row < rows ? row : 0);
		const __half *const plane =
			p.halves +
			tc_moe_operand_place<shared_pairs>(
				assignment, p.projections, projection_index) *
				row_halves +
			(tile >> TC_MOE_LO_COLUMN_SHIFT) *
				(row_halves / TC_MOE_HI_LO_ROWS);
		b_source[group] = (const uint4 *)((const char *)plane +
						  first_step * TC_MOE_TILE) +
				  quad;
	}
	/* the lane's tile: k step first_step + 4 pass + quad, output tile first_tile + tile; the stretch's words from
	 * `stretch`, the one before it round the tile at `before` */
	const uint32_t *const tile_source =
		(const uint32_t *)trellis +
		((int64_t)(first_step + quad) * tiles_n + first_tile + tile) *
			tile_words;
	const int base = first_pair / pairs * span;
	const uint32_t *const stretch = tile_source + base,
			      *const before = tile_source + (base + tile_words -
							     1) % tile_words;
	const int64_t pass_words =
		TC_MOE_LANE_PASS_STEPS * tiles_n * tile_words;
	/* the lane stream: the block of the item's column group in the first pass's band, the lane's place in a chunk;
	 * a stretch's place p at chunk p / 4, word p % 4 */
	constexpr bool whole = span == tile_words;
	const uint32_t *const lane_words =
		(const uint32_t *)trellis +
		((int64_t)first_step * tiles_n +
		 (int64_t)first_tile * EXL3_TC_LANE_BAND_K_TILES) *
			tile_words +
		lane * EXL3_TC_LANE_CHUNK_WORDS;
	const auto stream_at = [&](int pass, int place) {
		return lane_words + pass * pass_words +
		       place / EXL3_TC_LANE_CHUNK_WORDS * EXL3_TC_LANE_LANES *
			       EXL3_TC_LANE_CHUNK_WORDS +
		       place % EXL3_TC_LANE_CHUNK_WORDS;
	};
	const int after = (base + span) % tile_words; /* register span's place, a stretch's */
	/* B: one group's a pass ahead too; two groups hold one pass's, the next loading after its last pair (their sums
	 * and column sums take the registers) */
	constexpr int b_buffers = groups == 1 ? TC_MOE_LANE_BUFFERS : 1;
	uint32_t words[span + 1];
	uint4 b_words[b_buffers][groups];
	const auto load = [&](int pass, int index) {
		const uint32_t *const from =
			stream ? stream_at(pass, base + load_words * index) :
				 stretch + pass * pass_words +
					 load_words * index;
		uint32_t *const into =
			words + (stream ? 0 : 1) + load_words * index;
		if constexpr (load_words == TC_MOE_LANE_WIDE_LOAD) {
			const uint4 loaded = __ldg((const uint4 *)from);
			into[TC_MOE_X] = loaded.x;
			into[TC_MOE_Y] = loaded.y;
			into[TC_MOE_Z] = loaded.z;
			into[TC_MOE_W] = loaded.w;
		} else {
			const uint2 loaded = __ldg((const uint2 *)from);
			into[0] = loaded.x;
			into[1] = loaded.y;
		}
	};
	const auto load_before = [&](int pass) {
		if constexpr (!stream)
			words[0] = __ldg(before + pass * pass_words);
		else if constexpr (!whole)
			words[span] = __ldg(stream_at(pass, after));
	};
	const auto load_b = [&](int pass, uint4(&into)[groups]) {
#pragma unroll
		for (int group = 0; group < groups; group++)
			into[group] = __ldg(b_source[group] +
					    pass * TC_MOE_LANE_PASS_STEPS);
	};
	/* the pair after which a load's registers (1 + load_words index on; the stream's from load_words index) and
	 * register 0 (the stream's: span, a stretch's) are free */
	const auto load_last = [](int index) {
		constexpr int first = stream ? 0 : 1;
		return tc_moe_lane_last_pair(first + load_words * index,
					     first + load_words * (index + 1) -
						     1,
					     bits_x2, pairs);
	};
	constexpr int before_last =
		!stream ? tc_moe_lane_last_pair(0, 0, bits_x2, pairs) :
		!whole	? tc_moe_lane_last_pair(span, span, bits_x2, pairs) :
			  -1;
	/* the sums, and each group's column byte sums from an all-ones A (results 0 and 1: columns 2 t, 2 t + 1) */
	int sums[pairs][groups][TC_MOE_MMA_RESULTS];
	int column_sums[groups][TC_MOE_MMA_RESULTS];
	int column_parts[groups]; /* pointer passes: this lane's part of its B column's byte sum (dp4a) */
	(void)column_parts;
	/* lean items of shared rows: the operand rows' column sums (tc_moe_operand_row's), no dp4a parts */
	constexpr bool stored_columns = lean_items && shared_pairs != 0;
	const auto zero_sums = [&]() {
#pragma unroll
		for (int group = 0; group < groups; group++) {
			column_parts[group] = 0;
#pragma unroll
			for (int index = 0; index < TC_MOE_MMA_RESULTS;
			     index++) {
				column_sums[group][index] = 0;
#pragma unroll
				for (int j = 0; j < pairs; j++)
					sums[j][group][index] = 0;
			}
		}
	};
	zero_sums();
	const uint32_t ones[TC_MOE_FRAGMENT_WORDS] = { TC_MOE_BYTE_ONES,
						       TC_MOE_BYTE_ONES,
						       TC_MOE_BYTE_ONES,
						       TC_MOE_BYTE_ONES };
	/* pair j's MMAs of a pass on B buffer `buffer` (both constants once unrolled) */
	const auto pair_products = [&](int j, int buffer) {
#pragma unroll
		for (int f = 0; f < TC_MOE_LANE_K_HALVES; f++) {
			/* B: the k tile's inputs 8 f to 8 f + 3 and 8 f + 4 to 8 f + 7, words 2 f and 2 f + 1 */
			uint32_t b[groups][TC_MOE_LANE_COLUMNS];
#pragma unroll
			for (int group = 0; group < groups; group++) {
				const uint4 &from = b_words[buffer][group];
				b[group][0] = f == 0 ? from.x : from.z;
				b[group][1] = f == 0 ? from.y : from.w;
				if (j == 0 && pointer_passes &&
				    !stored_columns) {
#pragma unroll
					for (int word = 0; word < TC_MOE_LANE_COLUMNS; word++)
						column_parts[group] = __dp4a((int)b[group][word], (int)TC_MOE_BYTE_ONES,
									     column_parts[group]);
				} else if (j == 0 && !pointer_passes) {
					tc_moe_imma_k32(ones, b[group][0], b[group][1], column_sums[group]);
				}
			}
			const int first = TC_MOE_LANE_PAIR_STEPS * j + TC_MOE_LANE_HALF_STEPS * f;
			uint32_t a[TC_MOE_FRAGMENT_WORDS];
			a[TC_MOE_A0] = tc_moe_lane_value_at<bits_x2>(words, first);
			a[TC_MOE_A1] = tc_moe_lane_value_at<bits_x2>(words, first + TC_MOE_LANE_STEP_WORDS);
			a[TC_MOE_A2] = tc_moe_lane_value_at<bits_x2>(words, first + 1);
			a[TC_MOE_A3] = tc_moe_lane_value_at<bits_x2>(words, first + TC_MOE_LANE_STEP_WORDS + 1);
#pragma unroll
			for (int group = 0; group < groups; group++)
				tc_moe_imma_k32(a, b[group][0], b[group][1], sums[j][group]);
		}
	};
	/* one block: every pass unrolled, the loads' offsets constants, no loop control; rolled: a pass a turn */
#pragma unroll
	for (int index = 0; index < loads; index++)
		if (load_last(index) >= 0)
			load(0, index);
	if constexpr (before_last >= 0)
		load_before(0);
	load_b(0, b_words[0]);
	/* pointer passes: the pass's lane words and B at running pointers: a place's word at lane_place(place) on */
	const uint32_t *pass_lane = lane_words;
	const uint4 *pass_b[groups];
#pragma unroll
	for (int group = 0; group < groups; group++)
		pass_b[group] = b_source[group];
	(void)pass_lane;
	(void)pass_b;
	/* lane_slices: whether a slice follows this one (the warp's state, read at its last pass: the slice's
	 * loop holds no register for it) */
	const auto slice_follows = [&]() {
		if constexpr (lane_slices > 1)
			return *(volatile int *)&item_states[threadIdx.x >>
							     TC_MOE_WARP_SHIFT]
					.left != 0;
		return false;
	};
	(void)slice_follows;
	/* lane_slices: a slice a turn, its last pass loading the next slice's first */
	for (;;) {
		if constexpr (pointer_passes) {
			const auto lane_place = [](int place) {
				return place / EXL3_TC_LANE_CHUNK_WORDS *
					       EXL3_TC_LANE_LANES *
					       EXL3_TC_LANE_CHUNK_WORDS +
				       place % EXL3_TC_LANE_CHUNK_WORDS;
			};
			/* a pass on B buffer buffer_tag's, the next pass's words and B loading behind its reads;
			 * the last pass (next false) loads its own again */
			const auto pointer_pass = [&](auto buffer_tag,
						      bool next) {
				constexpr int
					buffer = decltype(buffer_tag)::number %
						 b_buffers,
					ahead = (buffer + 1) % b_buffers;
				const uint32_t *const next_lane =
					pass_lane + (next ? pass_words : 0);
				const int b_step =
					next ? TC_MOE_LANE_PASS_STEPS : 0;
				if constexpr (whole)
					words[span] = words[0];
				if (b_buffers > 1)
#pragma unroll
					for (int group = 0; group < groups;
					     group++)
						b_words[ahead][group] = __ldg(
							pass_b[group] + b_step);
#pragma unroll
				for (int j = 0; j < pairs; j++) {
					pair_products(j, buffer);
					if constexpr (!whole)
						if (j == before_last)
							words[span] = __ldg(
								next_lane +
								lane_place(
									after));
#pragma unroll
					for (int index = 0; index < loads;
					     index++)
						if (load_last(index) == j) {
							const uint32_t *const from =
								next_lane +
								lane_place(
									base +
									load_words *
										index);
							uint32_t *const into =
								words +
								load_words *
									index;
							if constexpr (
								load_words ==
								TC_MOE_LANE_WIDE_LOAD) {
								const uint4 loaded = __ldg(
									(const uint4
										 *)
										from);
								into[TC_MOE_X] =
									loaded.x;
								into[TC_MOE_Y] =
									loaded.y;
								into[TC_MOE_Z] =
									loaded.z;
								into[TC_MOE_W] =
									loaded.w;
							} else {
								const uint2 loaded = __ldg(
									(const uint2
										 *)
										from);
								into[0] =
									loaded.x;
								into[1] =
									loaded.y;
							}
						}
				}
				if (b_buffers == 1)
#pragma unroll
					for (int group = 0; group < groups;
					     group++)
						b_words[0][group] = __ldg(
							pass_b[group] + b_step);
				pass_lane = next_lane;
#pragma unroll
				for (int group = 0; group < groups; group++)
					pass_b[group] += b_step;
			};
			/* two passes a turn where they fit 128 registers with no spill and run faster (ptxas: K2's even
			 * counts and its lean items, K3's two groups and K3's even counts; K2.5 and K3's one group at
			 * an odd count spill the job loop's state; K2 at an odd count without lean items ran slower at
			 * 1-16 rows), an odd count's first pass ahead of the turns; one elsewhere, B moved to the first
			 * buffer after each pass. Every pass in the loop or before it, none beside the epilogue. */
			constexpr bool even =
				passes % TC_MOE_LANE_TURN_PASSES == 0;
			constexpr int turn_passes =
				(bits_x2 == EXL3_BITS_X2_K2 &&
				 (even || lean_items)) ||
						(bits_x2 == EXL3_BITS_X2_K3 &&
						 (groups > 1 || even)) ?
					TC_MOE_LANE_TURN_PASSES :
					1;
			if constexpr (turn_passes == 1) {
#pragma unroll 1
				for (int pass = 0; pass < passes; pass++) {
					pointer_pass(tc_moe_constant<0>(),
						     pass + 1 < passes ||
							     slice_follows());
					if constexpr (b_buffers > 1)
#pragma unroll
						for (int group = 0;
						     group < groups; group++)
							b_words[0][group] =
								b_words[b_buffers -
									1]
								       [group];
				}
			} else {
				constexpr int first_buffer =
						      passes % turn_passes,
					      turns = passes / turn_passes;
				if constexpr (first_buffer != 0)
					pointer_pass(tc_moe_constant<0>(),
						     passes > 1 ||
							     slice_follows());
#pragma unroll 1
				for (int turn = 0; turn < turns; turn++) {
					pointer_pass(
						tc_moe_constant<first_buffer>(),
						true);
					pointer_pass(
						tc_moe_constant<first_buffer +
								1>(),
						turn + 1 < turns ||
							slice_follows());
				}
				/* an odd count: the next slice's first B came in buffer 1, its first pass's is 0 */
				if constexpr (first_buffer != 0 &&
					      b_buffers > 1 && lane_slices > 1)
#pragma unroll
					for (int group = 0; group < groups;
					     group++)
						b_words[0][group] =
							b_words[1][group];
			}
		}
		constexpr int unrolled_passes = rolled ? 1 : passes;
#pragma unroll unrolled_passes
		for (int pass = 0; pass < (pointer_passes ? 0 : passes);
		     pass++) { /* pointer passes: the turns above */
			const int buffer = rolled ? 0 : pass % b_buffers,
				  ahead = rolled ? b_buffers - 1 :
						   (pass + 1) % b_buffers;
			const bool next = pass + 1 < passes;
			if constexpr (stream &&
				      whole) /* the last word's register, read last of the previous pass */
				words[span] = words[0];
			if (next && b_buffers > 1)
				load_b(pass + 1, b_words[ahead]);
#pragma unroll
			for (int j = 0; j < pairs; j++) {
				pair_products(j, buffer);
				if (next) {
					if (j == before_last)
						load_before(pass + 1);
#pragma unroll
					for (int index = 0; index < loads;
					     index++)
						if (load_last(index) == j)
							load(pass + 1, index);
				}
			}
			if (next && b_buffers == 1)
				load_b(pass + 1, b_words[0]);
			else if (rolled && next) {
#pragma unroll
				for (int group = 0; group < groups; group++)
					b_words[0][group] =
						b_words[ahead][group];
			}
		}
		if constexpr (rolled) {
			const int warp = threadIdx.x >> TC_MOE_WARP_SHIFT;
			__syncwarp();
			const struct tc_moe_item_state state =
				item_states[warp];
			output = state.output;
			row_scales = state.row_scales;
			rows = state.rows;
			projection_index = state.projection_index;
			slice = state.slice;
			first_tile = state.first_tile;
			first_pair = state.first_pair;
			row_of = item_rows[warp][lane];
		}
		/* pointer passes: each B column's byte sum from its four lanes' parts, this lane's columns 2 quad and
		 * 2 quad + 1 (the all-ones MMA's results 0 and 1: the same integers) */
		if constexpr (pointer_passes && !stored_columns) {
#pragma unroll
			for (int group = 0; group < groups; group++) {
				int total = column_parts[group];
#pragma unroll
				for (int distance = 1;
				     distance < TC_MOE_QUAD_LANES;
				     distance <<= 1)
					total += __shfl_xor_sync(
						TC_MOE_FULL_MASK, total,
						distance);
#pragma unroll
				for (int pair = 0; pair < TC_MOE_LANE_COLUMNS;
				     pair++) {
					const int source =
						(TC_MOE_LANE_COLUMNS * quad +
						 pair)
						<< TC_MOE_COLUMN_SHIFT;
					column_sums[group][pair] =
						__shfl_sync(TC_MOE_FULL_MASK,
							    total, source);
				}
			}
		}
		/* lean items: a hi quad's lane and its lo partner (lane ^ TC_MOE_LO_PARTNER) each finish half of the
		 * outputs they share, the hi lane pairs 2 m, the lo lane 2 m + 1, both halves: one 32-bit exchange a
		 * sum, 254 hi + lo of the planes' (256 S - 32347 S(column)) as 256 (254 S_hi + S_lo) - 32347 (254 C_hi
		 * + C_lo) (the same integer), and the halves' pair one 8-byte store; the same products in the same
		 * order, the same bits. The lane's quad is read again here (%laneid): lane constants of the epilogue
		 * derived before it would be held across the items' loop, and K3's long forms would spill. */
		if constexpr (lean_items) {
			int lean_lane;
			asm volatile("mov.u32 %0, %%laneid;" : "=r"(lean_lane));
			const int lean_quad = lean_lane & TC_MOE_QUAD_MASK;
			const bool high = lean_quad < TC_MOE_HI_QUADS;
			const int slices = p.k_tiles / k_steps;
			const int64_t output_stride =
				(int64_t)p.n_tiles * TC_MOE_TILE;
			/* the lane's first output of its tile's (its pair first_pair + lean_quad / 2; pair 2 m on: 4 m
			 * outputs on) and its row scale: one address, constant offsets */
			const int lane_first =
				(first_tile + tile) * TC_MOE_TILE +
				TC_MOE_OUTPUT_HALVES *
					(first_pair +
					 lean_quad / TC_MOE_HI_QUADS);
			const float *const lane_scales =
				row_scales + lane_first;
			constexpr int pair_step =
				TC_MOE_OUTPUT_HALVES * TC_MOE_LEAN_LANES;
			constexpr int lean_pairs = pairs / TC_MOE_LEAN_LANES;
			static_assert(pairs % TC_MOE_LEAN_LANES == 0,
				      "lean items: whole pairs of pairs");
#pragma unroll
			for (int group = 0; group < groups; group++)
#pragma unroll
				for (int pair = 0; pair < TC_MOE_LANE_COLUMNS;
				     pair++) {
					/* the job's rows end before the least row the lanes hold here (quad 0's):
					 * nothing to finish (uniform, the job's; 1-row jobs skip half the epilogue).
					 * compact: the odd quads' rows (least + 2) past the job's too: an odd quad's
					 * lane finishes the upper half of its even neighbour's pairs (their sums by one
					 * exchange each), each lane half the outputs */
					const int least =
						tc_moe_sum_row<EXL3_TC_FORM_I8X2>(
							group, 0, pair);
					if (least >= rows)
						continue;
					const bool
						compact =
							least + TC_MOE_LANE_COLUMNS >=
							rows,
						upper = compact &&
							(lean_quad &
							 TC_MOE_EVEN_NEIGHBOUR) !=
								0;
					const int row =
						upper ? least :
							tc_moe_sum_row<
								EXL3_TC_FORM_I8X2>(
								group, quad,
								pair);
					const int64_t assignment = __shfl_sync(
						TC_MOE_FULL_MASK, row_of,
						row < rows ? row : 0);
					const float *const own_unscale =
						p.unscale +
						tc_moe_operand_place<
							shared_pairs>(
							assignment,
							p.projections,
							projection_index) *
							slices +
						slice;
					const float unscale =
						__ldg(own_unscale);
					/* the row's 254 S(hi) + S(lo): stored, or from the lane's and its partner's
					 * sums */
					const auto centre_of =
						[&]() -> long long {
						if constexpr (stored_columns)
							return (long long)
								       EXL3_FITQ_CENTRE_NUMERATOR *
							       __float_as_int(__ldg(
								       own_unscale +
								       TC_MOE_COLUMN_SUMS_PLACE *
									       slices));
						int column =
							column_sums[group][pair];
						if (compact) {
							const int neighbour = __shfl_xor_sync(
								TC_MOE_FULL_MASK,
								column,
								TC_MOE_EVEN_NEIGHBOUR);
							column =
								upper ? neighbour :
									column;
						}
						const int partner_column =
							__shfl_xor_sync(
								TC_MOE_FULL_MASK,
								column,
								TC_MOE_LO_PARTNER);
						return (long long)
							       EXL3_FITQ_CENTRE_NUMERATOR *
						       ((long long)TC_MOE_I8X2_SECOND *
								(high ? column :
									partner_column) +
							(high ? partner_column :
								column));
					};
					const long long centre = centre_of();
					float *const row_output =
						output +
						assignment * output_stride +
						lane_first;
					/* a pair's two outputs from this lane's hi and lo plane sums of them (first:
					 * the hi lane's own pair, second: the lo lane's) */
					const auto finish = [&](const float
									*scales,
								int m,
								int first_sum,
								int second_sum,
								int half) {
						const int received = __shfl_xor_sync(
							TC_MOE_FULL_MASK,
							high ? second_sum :
							       first_sum,
							TC_MOE_LO_PARTNER);
						const long long whole =
							(long long)(high ? first_sum :
									   received) *
								(TC_MOE_I8X2_SECOND *
								 EXL3_FITQ_CENTRE_DENOMINATOR) +
							(long long)(high ? received :
									   second_sum) *
								EXL3_FITQ_CENTRE_DENOMINATOR -
							centre;
						return __fmul_rn(
							__fmul_rn(__ll2float_rn(
									  whole),
								  unscale),
							__fmul_rn(
								__ldg(scales +
								      pair_step *
									      m +
								      half),
								1.0f / EXL3_FITQ_CENTRE_DENOMINATOR));
					};
					const auto store = [&](float *outputs,
							       int m,
							       const float (&finished)
								       [TC_MOE_OUTPUT_HALVES]) {
						if (row < rows)
							*(float2 *)(outputs +
								    pair_step *
									    m) =
								make_float2(
									finished[0],
									finished[1]);
					};
					if (compact) {
						constexpr int near_pairs =
							lean_pairs /
							TC_MOE_LEAN_LANES;
						/* the upper lanes' pairs 2 (m + near_pairs) */
						const int far =
							upper ? pair_step *
									near_pairs :
								0;
						static_assert(
							lean_pairs % TC_MOE_LEAN_LANES ==
								0,
							"compact: whole halves of the pairs");
#pragma unroll
						for (int m = 0; m < near_pairs;
						     m++) {
							float finished
								[TC_MOE_OUTPUT_HALVES];
#pragma unroll
							for (int half = 0;
							     half <
							     TC_MOE_OUTPUT_HALVES;
							     half++) {
								const int result =
									TC_MOE_LANE_COLUMNS *
										half +
									pair;
								const int
									far_first = __shfl_xor_sync(
										TC_MOE_FULL_MASK,
										sums[TC_MOE_LEAN_LANES *
										     (m +
										      near_pairs)]
										    [group]
										    [result],
										TC_MOE_EVEN_NEIGHBOUR),
									far_second = __shfl_xor_sync(
										TC_MOE_FULL_MASK,
										sums[TC_MOE_LEAN_LANES *
											     (m +
											      near_pairs) +
										     1]
										    [group]
										    [result],
										TC_MOE_EVEN_NEIGHBOUR);
								finished[half] = finish(
									lane_scales +
										far,
									m,
									upper ? far_first :
										sums[TC_MOE_LEAN_LANES *
										     m]
										    [group]
										    [result],
									upper ? far_second :
										sums[TC_MOE_LEAN_LANES *
											     m +
										     1]
										    [group]
										    [result],
									half);
							}
							store(row_output + far,
							      m, finished);
						}
						continue;
					}
#pragma unroll
					for (int m = 0; m < lean_pairs; m++) {
						float finished
							[TC_MOE_OUTPUT_HALVES];
#pragma unroll
						for (int half = 0;
						     half <
						     TC_MOE_OUTPUT_HALVES;
						     half++) {
							const int result =
								TC_MOE_LANE_COLUMNS *
									half +
								pair;
							finished[half] = finish(
								lane_scales, m,
								sums[TC_MOE_LEAN_LANES *
								     m][group]
								    [result],
								sums[TC_MOE_LEAN_LANES *
									     m +
								     1][group]
								    [result],
								half);
						}
						store(row_output, m, finished);
					}
				}
			if constexpr (lane_slices > 1) {
				/* the next slice: its partials a slice on, its step and column sums the next slice's */
				const int warp = threadIdx.x >>
						 TC_MOE_WARP_SHIFT;
				if (item_states[warp].left != 0) {
					__syncwarp();
					if (lane == 0) {
						item_states[warp].output +=
							p.slice_stride;
						item_states[warp].slice++;
						item_states[warp].left--;
					}
					__syncwarp();
					zero_sums();
					continue;
				}
			}
			return;
		}
		break;
	}
	/* outputs 2 j + half of tile `tile`: (256 S - 32347 S(column)) of the hi and lo planes as 254 hi + lo, then
	 * times the 2^-e and the row scale / 256 (tc_moe_item's) */
	const int slices = p.k_tiles / k_steps;
	const int64_t output_stride = (int64_t)p.n_tiles * TC_MOE_TILE;
	const int own_first = (first_tile + tile) * TC_MOE_TILE;
#pragma unroll
	for (int group = 0; group < groups; group++)
#pragma unroll
		for (int pair = 0; pair < TC_MOE_LANE_COLUMNS; pair++) {
			const int row = tc_moe_sum_row<EXL3_TC_FORM_I8X2>(
				group, quad, pair);
			const int64_t assignment = __shfl_sync(
				TC_MOE_FULL_MASK, row_of, row < rows ? row : 0);
			const float unscale =
				__ldg(p.unscale +
				      tc_moe_operand_place<shared_pairs>(
					      assignment, p.projections,
					      projection_index) *
					      slices +
				      slice);
			float *const row_output =
				output + assignment * output_stride + own_first;
#pragma unroll
			for (int j = 0; j < pairs; j++)
#pragma unroll
				for (int half = 0; half < TC_MOE_OUTPUT_HALVES;
				     half++) {
					const int at =
						TC_MOE_OUTPUT_HALVES * (first_pair + j) + half;
					const long long value =
						(long long)EXL3_FITQ_CENTRE_DENOMINATOR *
							sums[j][group]
							    [TC_MOE_LANE_COLUMNS *
								     half +
							     pair] -
						(long long)EXL3_FITQ_CENTRE_NUMERATOR *
							column_sums[group][pair];
					const long long low = __shfl_xor_sync(
						TC_MOE_FULL_MASK, value,
						TC_MOE_LO_PARTNER);
					if (quad < TC_MOE_HI_QUADS &&
					    row < rows)
						row_output[at] = __fmul_rn(
							__fmul_rn(
								__ll2float_rn(
									TC_MOE_I8X2_SECOND *
										value +
									low),
								unscale),
							__fmul_rn(
								__ldg(row_scales +
								      own_first +
								      at),
								1.0f / EXL3_FITQ_CENTRE_DENOMINATOR));
				}
		}
}

/* ---- 3. activation of one sorted pair: one warp per H128 block of the intermediate, a block per call ----
 * The partials load TC_MOE_ACTIVATION_CHUNK slices at a time, or with ahead every slice at once (a chunk's loads in
 * flight together, summed after it lands: the same additions in the same order; slice 0 is taken as it is, the later
 * ones added). mixed (--exl3_expert_rotation): the expert is `width` wide (at most intermediate, the row stride); a
 * block past it reads nothing and gives zeros, so the row peak and the values of its own blocks are a call's at its
 * width. An INT8 form: the down operand's bytes and step (tc_moe_store_bytes) of the row's peak. */
__device__ __forceinline__ double tc_moe_silu(double gate)
{
	return gate / __dadd_rn(1.0, exp(-gate));
}

/* down_bits_x2: the calling entry's, unused here (tc_moe_operand_row's: a split entry's own static warp_peaks) */
template <int slices, int row_blocks, bool mixed = false,
	  int form = EXL3_TC_FORM_F16, int down_bits_x2 = 0,
	  int order = EXL3_TC_FRAGMENT_ORDER, bool ahead = false>
__device__ __forceinline__ void tc_moe_activate_pair(
	int64_t pair, int64_t intermediate, const float *gate, const float *up,
	int64_t slice_stride, const __half *gate_svh, const __half *up_svh,
	const __half *down_suh, __half *down_halves, float *down_unscale,
	int down_slices, double limit, int64_t width = 0)
{
	constexpr int chunk = ahead || slices < TC_MOE_ACTIVATION_CHUNK ?
				      slices :
				      TC_MOE_ACTIVATION_CHUNK;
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
		tc_moe_store_bytes<form, order>(rounded, lane,
						block * TC_MOE_TRANSFORM,
						tc_moe_int8_inverse(row_peak),
						high, high + intermediate);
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
