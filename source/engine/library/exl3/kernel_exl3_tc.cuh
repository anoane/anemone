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
/* the gate/up operands' input rotation block: H128, or in a unit defining EXL3_TC_MOE_WIDE_ROTATION_MODULE (the
 * operands entries alone, under their names) FITQ's rot_in 1024: H1024 = H8 over the block's eight H128 blocks, then
 * H128 of each (Sylvester order, FORMAT.md 7.1) */
#ifdef EXL3_TC_MOE_WIDE_ROTATION_MODULE
#define TC_MOE_INPUT_ROTATION ((int)EXL3_FITQ_WIDE_ROTATION)
#define TC_MOE_INPUT_SCALE 0.03125 /* 1/sqrt(1024), exact */
#define TC_MOE_INPUT_SCALE_FLOAT 0.03125f
#else
#define TC_MOE_INPUT_ROTATION TC_MOE_TRANSFORM
#define TC_MOE_INPUT_SCALE TC_MOE_TRANSFORM_SCALE
#define TC_MOE_INPUT_SCALE_FLOAT TC_MOE_TRANSFORM_SCALE_FLOAT
#endif
#define TC_MOE_INPUT_BLOCKS (TC_MOE_INPUT_ROTATION / TC_MOE_TRANSFORM)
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
#define TC_MOE_LONG_SCALE_K 1280 /* a long gate/up scale group's columns */
#define TC_MOE_LONG_SPLIT 2 /* its slices */
#define TC_MOE_COMBINE_MOST_THREADS 1024
#define TC_MOE_WARP 32
#define TC_MOE_FULL_MASK 0xffffffffu
#define TC_MOE_LANE_MASK (TC_MOE_WARP - 1)
#define TC_MOE_LAST_LANE (TC_MOE_WARP - 1)
#define TC_MOE_WARP_SHIFT 5
#define TC_MOE_HALF_WARP 16                  /* a warp reduction's first butterfly distance */
#define TC_MOE_LANE_VALUES 4                 /* a lane's values of an H128 block: lane + 32 i */
#define TC_MOE_TRANSFORM_SCALE 0.08838834764831844055 /* 1/sqrt(128) rounded to FP64 */
#define TC_MOE_TRANSFORM_SCALE_FLOAT \
	0.0883883476f /* 1/sqrt(128) rounded to FP32 */
#define TC_MOE_DOUBLE_SIGN_HIGH 0x80000000u /* FP64 sign, high word */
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

/* Where a routed matrix's suh and svh lie behind its trellis: suh[inputs], svh[outputs]; suh_last (the records', FITQ's
 * on a card, exl3_storage.h): the FP32 row scales[outputs], svh, then its suh, if it holds one */
__device__ __forceinline__ uint64_t tc_moe_suh_place(uint32_t suh_last,
						     uint64_t outputs)
{
	return suh_last != 0u ? outputs * (EXL3_FITQ_ROW_SCALE_BYTES +
					   TC_MOE_HALFWORD_BYTES) :
				0u;
}
__device__ __forceinline__ uint64_t tc_moe_svh_place(uint32_t suh_last,
						     uint64_t inputs,
						     uint64_t outputs)
{
	return suh_last != 0u ? outputs * EXL3_FITQ_ROW_SCALE_BYTES :
				inputs * TC_MOE_HALFWORD_BYTES;
}

/* FITQ's row scales: FP32 [outputs] right behind a matrix's trellis */
__device__ __forceinline__ const float *
tc_moe_fitq_row_scales(const void *matrix, int64_t inputs, int64_t outputs,
		       int bits_x2)
{
	return (const float *)((const char *)matrix +
			       exl3_code_bytes((uint64_t)inputs,
					       (uint64_t)outputs,
					       (uint32_t)bits_x2));
}
/* the same, from a card's matrix's svh (tc_moe_svh_place): right before it */
__device__ __forceinline__ const float *
tc_moe_fitq_row_scales_before(const __half *svh, int64_t outputs)
{
	return (const float *)((const char *)svh -
			       outputs * EXL3_FITQ_ROW_SCALE_BYTES);
}

/* H128 of a warp's 128 values (lane holds lane + 32 i) in FP64: butterflies over the lanes, then over i, then the
 * scale 1/sqrt(128) rounded to FP64. A lane level's upper lane takes other - v as other + (-v) and its lower lane
 * v + other as other + v (IEEE subtraction, commutative addition): one unpredicated DADD with the own value's sign
 * flipped on the upper lanes, the same results bit for bit (signed zeros and NaN included). */
__device__ __forceinline__ void
tc_moe_hadamard(double (&value)[TC_MOE_LANE_VALUES], int lane,
		double scale = TC_MOE_TRANSFORM_SCALE)
{
#pragma unroll
	for (int distance = 1; distance < TC_MOE_WARP; distance <<= 1) {
		const uint32_t sign_high =
			(lane & distance) != 0 ? TC_MOE_DOUBLE_SIGN_HIGH : 0u;
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			const double other = __shfl_xor_sync(TC_MOE_FULL_MASK, value[index], distance);
			const double own = __hiloint2double(
				(int)((uint32_t)__double2hiint(value[index]) ^
				      sign_high),
				__double2loint(value[index]));
			value[index] = __dadd_rn(other, own);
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
		value[index] = __dmul_rn(value[index], scale);
}

/* A column's input of the gate/up operand's H128, FP64: x * suh, or under a wide input rotation the H8 over the same
 * place of its rotation block's H128 blocks b, x suh at b with the sign (-1)^popcount(b & the column's own block),
 * added in pairs b, b + 1, then b, b + 2, then b, b + 4. Products and sums are exact but where the eight BF16 terms'
 * exponents lie more than about 40 apart; the order is the contract then. */
template <typename column_type>
__device__ __forceinline__ double
tc_moe_input(const __nv_bfloat16 *row, const __half *suh, column_type column)
{
	if constexpr (TC_MOE_INPUT_BLOCKS == 1)
		return __dmul_rn((double)__bfloat162float(row[column]),
				 (double)__half2float(suh[column]));
	const int own = (int)(column / TC_MOE_TRANSFORM) % TC_MOE_INPUT_BLOCKS;
	const column_type first = column - own * TC_MOE_TRANSFORM;
	double term[TC_MOE_INPUT_BLOCKS];
#pragma unroll
	for (int block = 0; block < TC_MOE_INPUT_BLOCKS; block++) {
		const column_type at = first + block * TC_MOE_TRANSFORM;
		term[block] = __dmul_rn((double)__bfloat162float(row[at]),
					(double)__half2float(suh[at]));
	}
#pragma unroll
	for (int distance = 1; distance < TC_MOE_INPUT_BLOCKS; distance <<= 1) {
		const uint32_t sign_high =
			(own & distance) != 0 ? TC_MOE_DOUBLE_SIGN_HIGH : 0u;
#pragma unroll
		for (int block = 0; block < TC_MOE_INPUT_BLOCKS;
		     block += distance + distance) {
			const double other = term[block + distance];
			term[block] = __dadd_rn(
				term[block],
				__hiloint2double(
					(int)((uint32_t)__double2hiint(other) ^
					      sign_high),
					__double2loint(other)));
		}
	}
	return term[0];
}

/* research (P8, 14 Dec 2026): tc_moe_hadamard of count transforms over an H128 block's two warps (halves),
 * a lane's values lane + 32 (2 half + i): the lane butterflies and the i butterfly in each warp, then the 2-apart one
 * through the block's exchange (half 0 v + other, half 1 other - v: tc_moe_hadamard's operands), then the scale; the
 * same results bit for bit. One barrier of the block's two warps (TC_MOE_HALVES_BARRIER + block) for the count
 * transforms; exchange: this call's own count x TC_MOE_HALVES_SLOTS doubles (a transform's) of the block's
 * TC_MOE_HALVES_EXCHANGE (gate and up, then the value: another call takes others, so no barrier between them). */
#define TC_MOE_HALF_VALUES 2 /* a lane's values of an H128 block's half */
#define TC_MOE_HALVES_BARRIER 1
#define TC_MOE_GATE_UP 2 /* the activation's first call: gate and up */
#define TC_MOE_HALVES_SLOTS \
	(EXL3_TC_HALVES_WARPS * TC_MOE_HALF_VALUES * TC_MOE_WARP)
#define TC_MOE_HALVES_EXCHANGE ((TC_MOE_GATE_UP + 1) * TC_MOE_HALVES_SLOTS)
template <int count>
__device__ __forceinline__ void
tc_moe_hadamard_halves(double (&value)[count][TC_MOE_HALF_VALUES], int lane,
		       int half, int block, double *exchange)
{
#pragma unroll
	for (int distance = 1; distance < TC_MOE_WARP; distance <<= 1) {
		const uint32_t sign_high =
			(lane & distance) != 0 ? TC_MOE_DOUBLE_SIGN_HIGH : 0u;
#pragma unroll
		for (int transform = 0; transform < count; transform++)
#pragma unroll
			for (int index = 0; index < TC_MOE_HALF_VALUES;
			     index++) {
				const double mine = value[transform][index];
				const double other = __shfl_xor_sync(
					TC_MOE_FULL_MASK, mine, distance);
				const double own = __hiloint2double(
					(int)((uint32_t)__double2hiint(mine) ^
					      sign_high),
					__double2loint(mine));
				value[transform][index] = __dadd_rn(other, own);
			}
	}
#pragma unroll
	for (int transform = 0; transform < count; transform++) {
		const double low = value[transform][0],
			     high = value[transform][1];
		value[transform][0] = __dadd_rn(low, high);
		value[transform][1] = __dsub_rn(low, high);
#pragma unroll
		for (int index = 0; index < TC_MOE_HALF_VALUES; index++)
			exchange[transform * TC_MOE_HALVES_SLOTS +
				 (half * TC_MOE_HALF_VALUES + index) *
					 TC_MOE_WARP +
				 lane] = value[transform][index];
	}
	asm volatile("bar.sync %0, %1;" ::"r"(TC_MOE_HALVES_BARRIER + block),
		     "n"(EXL3_TC_HALVES_WARPS * TC_MOE_WARP)
		     : "memory");
#pragma unroll
	for (int transform = 0; transform < count; transform++)
#pragma unroll
		for (int index = 0; index < TC_MOE_HALF_VALUES; index++) {
			const double other =
				exchange[transform * TC_MOE_HALVES_SLOTS +
					 ((half ^ 1) * TC_MOE_HALF_VALUES +
					  index) *
						 TC_MOE_WARP +
					 lane];
			value[transform][index] = __dmul_rn(
				half == 0 ? __dadd_rn(value[transform][index],
						      other) :
					    __dsub_rn(other,
						      value[transform][index]),
				TC_MOE_TRANSFORM_SCALE);
		}
}

/* block's exchange of tc_moe_hadamard_halves: a CTA's static shared doubles, row_blocks blocks of
 * TC_MOE_HALVES_EXCHANGE (an instantiation of the halves entries alone) */
template <int row_blocks>
__device__ __forceinline__ double *tc_moe_halves_exchange(int block)
{
	__shared__ double exchange[row_blocks * TC_MOE_HALVES_EXCHANGE];
	return exchange + block * TC_MOE_HALVES_EXCHANGE;
}

/* research (P1, the ported glue): tc_moe_hadamard in FP32 (TensorFold's FWHT 128: the lane butterflies, the lane's
 * own, then 1/sqrt(128) rounded to FP32) */
__device__ __forceinline__ void
tc_moe_hadamard_float(float (&value)[TC_MOE_LANE_VALUES], int lane)
{
#pragma unroll
	for (int distance = 1; distance < TC_MOE_WARP; distance <<= 1) {
		const bool upper = (lane & distance) != 0;
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			const float other = __shfl_xor_sync(
				TC_MOE_FULL_MASK, value[index], distance);
			value[index] = upper ? __fsub_rn(other, value[index]) :
					       __fadd_rn(value[index], other);
		}
	}
#pragma unroll
	for (int distance = 1; distance < TC_MOE_LANE_VALUES; distance <<= 1) {
		float next[TC_MOE_LANE_VALUES];
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			const float other = value[index ^ distance];
			next[index] = (index & distance) ?
					      __fsub_rn(other, value[index]) :
					      __fadd_rn(value[index], other);
		}
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
			value[index] = next[index];
	}
#pragma unroll
	for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
		value[index] =
			__fmul_rn(value[index], TC_MOE_TRANSFORM_SCALE_FLOAT);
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
 * as int bits at the up place after the row's 2^-e (TC_MOE_COLUMN_SUMS_PLACE). integer_sums (research P2): unused
 * here, the integer-sum operands' own instantiation (static block_peaks), so the other entries keep their code. */
template <int scale_k, int split, int form = EXL3_TC_FORM_F16,
	  int down_bits_x2 = 0, int order = EXL3_TC_FRAGMENT_ORDER,
	  bool shared_rows = false, bool integer_sums = false>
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
			const int64_t column =
				first + lane + TC_MOE_WARP * index;
			block[index] = tc_moe_input(row, suh, column);
		}
		tc_moe_hadamard(block, lane, TC_MOE_INPUT_SCALE);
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

/* ---- 1b. a shared operand row over TC_MOE_SPREAD_PARTS CTAs (EXL3_TC_SHARED_ROWS_SPREAD) ----
 * TC_MOE_SPREAD_THREADS threads a CTA, a warp an H128 block: 640 columns, two short slices of 320 or one long slice
 * of 640, so each CTA's column sums and steps are its own; the scale group's peak (the row's short, two CTAs' long)
 * across its CTAs by a barrier in module memory. tc_moe_operand_row's bytes, steps and column sums, bit for bit: the
 * same values and block peaks, a peak's maximum in any order. The barrier: each (form, row, group) has an arrival
 * count that only grows (a call adds the group's CTAs, a power of two, so it wraps whole) and two peak words, the
 * call's by its epoch's parity (the count over the group's CTAs before the call); a CTA posts its peak (atomicMax of
 * non-negative float bits, never NaN: fmaxf from 0), fences, arrives, and waits for the epoch's last arrival; the
 * group's first CTA clears the other parity's word for the next call (the call that used it has finished). Zero at
 * module load; one call at a time on a card's module (the workspace's rule). A CTA waits only for its row's CTAs,
 * dispatched in block order around it (the scan look-back's forward-progress assumption). */
#define TC_MOE_SPREAD_PARTS ((int)EXL3_TC_SPREAD_PARTS) /* CTAs a row */
#define TC_MOE_SPREAD_THREADS \
	((int)EXL3_TC_SPREAD_THREADS) /* 5 warps, an H128 block each */
#define TC_MOE_SPREAD_COLUMNS (TC_MOE_HIDDEN / TC_MOE_SPREAD_PARTS)
#define TC_MOE_SPREAD_MOST_ROWS \
	((int)EXL3_TC_SPREAD_MOST_ROWS) /* the barrier's rows (larger calls: the row entries) */
#define TC_MOE_SPREAD_MOST_GROUPS 4 /* a long row's scale groups */
#define TC_MOE_SPREAD_SLOTS \
	(TC_MOE_SPREAD_MOST_ROWS * TC_MOE_SPREAD_MOST_GROUPS)
#define TC_MOE_SPREAD_FORMS \
	2 /* short, long: their own counts (a call adds 8 or 2 a group) */
#define TC_MOE_SPREAD_PARITIES 2
__device__ unsigned int tc_moe_spread_arrivals[TC_MOE_SPREAD_FORMS]
					      [TC_MOE_SPREAD_SLOTS];
__device__ unsigned int tc_moe_spread_peaks[TC_MOE_SPREAD_FORMS]
					   [TC_MOE_SPREAD_PARITIES]
					   [TC_MOE_SPREAD_SLOTS];
__device__ __forceinline__ unsigned int
tc_moe_load_relaxed(const unsigned int *word)
{
	unsigned int value;
	asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
		     : "=r"(value)
		     : "l"(word)
		     : "memory");
	return value;
}
__device__ __forceinline__ unsigned int
tc_moe_load_acquire(const unsigned int *word)
{
	unsigned int value;
	asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
		     : "=r"(value)
		     : "l"(word)
		     : "memory");
	return value;
}
/* A CTA's barrier (sync_threads 0), or the first sync_threads threads' alone on TC_MOE_ROLE_BARRIER (research I3b: a
 * role of a product block's first warps while its others go on) */
#define TC_MOE_ROLE_BARRIER 1
template <int sync_threads> __device__ __forceinline__ void tc_moe_sync()
{
	if constexpr (sync_threads == 0)
		__syncthreads();
	else
		asm volatile("bar.sync %0, %1;" ::"n"(TC_MOE_ROLE_BARRIER),
			     "n"(sync_threads)
			     : "memory");
}
/* The scale group's peak from each CTA's part_peak (thread 0's), for every thread of the CTA (sync_threads: of its
 * first sync_threads, tc_moe_sync's). */
template <int members, bool is_long, int sync_threads = 0>
__device__ __forceinline__ float tc_moe_spread_peak(float part_peak, int slot,
						    int member)
{
	__shared__ float group_peak;
	if (threadIdx.x == 0) {
		unsigned int *const arrivals =
			&tc_moe_spread_arrivals[is_long][slot];
		const unsigned int epoch =
			tc_moe_load_relaxed(arrivals) / members;
		unsigned int *const peak =
			&tc_moe_spread_peaks[is_long][epoch & 1u][slot];
		atomicMax(peak, __float_as_uint(part_peak));
		__threadfence();
		atomicAdd(arrivals, 1u);
		const unsigned int last = (epoch + 1u) * members;
		while ((int)(tc_moe_load_acquire(arrivals) - last) < 0) {
		}
		group_peak = __uint_as_float(tc_moe_load_relaxed(peak));
		if (member == 0)
			tc_moe_spread_peaks[is_long][(epoch + 1u) & 1u][slot] =
				0u;
	}
	tc_moe_sync<sync_threads>();
	return group_peak;
}
template <int scale_k, int split, int form, int order, int sync_threads = 0>
__device__ __forceinline__ void
tc_moe_operand_part(const __nv_bfloat16 *row, const __half *suh, int64_t pair,
		    int row_index, int part, __half *halves, float *unscale)
{
	constexpr int warps = TC_MOE_SPREAD_THREADS / TC_MOE_WARP,
		      members = scale_k / TC_MOE_SPREAD_COLUMNS,
		      groups = TC_MOE_HIDDEN / scale_k,
		      slice_columns = scale_k / split,
		      part_slices = TC_MOE_SPREAD_COLUMNS / slice_columns,
		      slices = groups * split;
	static_assert(
		warps * TC_MOE_TRANSFORM == TC_MOE_SPREAD_COLUMNS &&
			scale_k % TC_MOE_SPREAD_COLUMNS == 0 &&
			TC_MOE_SPREAD_COLUMNS % slice_columns == 0 &&
			slice_columns >= TC_MOE_TRANSFORM &&
			groups <= TC_MOE_SPREAD_MOST_GROUPS &&
			form == EXL3_TC_FORM_I8X2,
		"a CTA: whole slices of one scale group, a warp an H128 block in at most two slices");
	__shared__ float block_peaks[warps];
	__shared__ int slice_totals[part_slices];
	const int lane = threadIdx.x & TC_MOE_LANE_MASK,
		  warp = threadIdx.x >> TC_MOE_WARP_SHIFT;
	const int first =
		part * TC_MOE_SPREAD_COLUMNS + warp * TC_MOE_TRANSFORM;
	const int part_slice = part * part_slices,
		  first_slice = first / slice_columns - part_slice;
	if (threadIdx.x < part_slices)
		slice_totals[threadIdx.x] = 0;
	float value[TC_MOE_LANE_VALUES];
	{
		double block[TC_MOE_LANE_VALUES];
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			const int column = first + lane + TC_MOE_WARP * index;
			block[index] = tc_moe_input(row, suh, column);
		}
		tc_moe_hadamard(block, lane, TC_MOE_INPUT_SCALE);
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
			value[index] = __double2float_rn(block[index]);
	}
	const float peak = tc_moe_warp_peak(value);
	if (lane == 0)
		block_peaks[warp] = peak;
	tc_moe_sync<sync_threads>();
	float part_peak = 0.0f;
#pragma unroll
	for (int other = 0; other < warps; other++)
		part_peak = fmaxf(part_peak, block_peaks[other]);
	const float group_peak =
		tc_moe_spread_peak<members, (groups > 1), sync_threads>(
			part_peak, row_index * groups + part / members,
			part % members);
	__half *const high = halves + pair * TC_MOE_OPERAND_PROJECTIONS *
					      TC_MOE_HI_LO_ROWS * TC_MOE_HIDDEN;
	int combined[TC_MOE_LANE_VALUES];
	tc_moe_store_bytes<form, order>(value, lane, first,
					tc_moe_int8_inverse(group_peak), high,
					high + TC_MOE_HIDDEN, combined);
	int parts[TC_MOE_WARP_SLICES] = { 0, 0 };
#pragma unroll
	for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
		const bool later =
			(first + lane + TC_MOE_WARP * index) / slice_columns -
				part_slice !=
			first_slice;
		parts[0] += later ? 0 : combined[index];
		parts[1] += later ? combined[index] : 0;
	}
	const int first_total = __reduce_add_sync(TC_MOE_FULL_MASK, parts[0]),
		  second_total = __reduce_add_sync(TC_MOE_FULL_MASK, parts[1]);
	if (lane == 0) {
		atomicAdd(&slice_totals[first_slice], first_total);
		if ((first + TC_MOE_TRANSFORM - 1) / slice_columns -
			    part_slice !=
		    first_slice)
			atomicAdd(&slice_totals[first_slice + 1], second_total);
	}
	tc_moe_sync<sync_threads>();
	if (threadIdx.x < part_slices) {
		unscale[pair * TC_MOE_OPERAND_PROJECTIONS * slices +
			part_slice + threadIdx.x] =
			tc_moe_int8_step<form>(group_peak);
		unscale[(pair * TC_MOE_OPERAND_PROJECTIONS +
			 TC_MOE_COLUMN_SUMS_PLACE) *
				slices +
			part_slice + threadIdx.x] =
			__int_as_float(slice_totals[threadIdx.x]);
	}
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
/* integer sums (research P2, tc_moe_lane_item's integer_sums): REDUCED, one int64 an output and scale group by
 * reductions of every slice's; PLAIN (P2-s4), a lean item's TC_MOE_LANE_ITEM_SLICES slices summed in its registers (the
 * int32 sums run on across them: 4 slices of 320 k at most 4 x 320 x 128 x 127 in magnitude) and one int64 an output
 * an item by a plain store at the item's first slice's place (8 bytes over its first two slices' floats); the down's
 * (L5, EXL3_TC_LEAN_INTEGER_DOWN) every slice of the intermediate an item (2 short, 1 long: at most 640 x 127 x 128),
 * one int64 an output over the down partials' two slices */
#define TC_MOE_INTEGER_REDUCED 1
#define TC_MOE_INTEGER_PLAIN 2
/* research (P2 quad, 13 Dec 2026): PLAIN's four items of an output set (its slices 0-3, 4-7, 8-11, 12-15) in the four
 * warps of a block quarter (tc_products' slice digit first), each its int64 sums to shared memory, the quarter's
 * first warp adding the four and storing one at slice 0: the same integer, a quarter of the stores; the activation
 * reads one (plain_items 1) */
#define TC_MOE_INTEGER_QUAD 3
/* research (P2 quad spread, 13 Dec 2026): the quad with each warp of the quarter finishing a quarter of its outputs
 * (slot % TC_MOE_QUAD_WARPS its rank): its own sums of them and their places kept in registers, the other three
 * warps' sums from shared memory (no places: 24 KiB a block, two blocks under the 64 KiB carveout); the same integer,
 * the same stores spread over the quarter */
#define TC_MOE_INTEGER_QUAD_SPREAD 4
/* research (I11, 13 Dec 2026): the quad of one-slice items, under 4 rows (where P2's fill rule would halve its items):
 * a block quarter's four warps each one slice of an output set's quarter (slices 4 q to 4 q + 3), the quarter's first
 * warp adding the four and storing one int64 at slice 4 q: PLAIN's four planes (its activation's), the same integer */
#define TC_MOE_INTEGER_QUAD_ONE 5
#define TC_MOE_QUAD_WARPS 4
/* a lane's finished outputs of a lean item: groups x columns x lean pairs x halves (one n8 group of 8 pairs, two of
 * 4) */
#define TC_MOE_QUAD_SLOTS 16
/* the spread quad's slots a warp (its spread_places' four -1) */
#define TC_MOE_QUAD_WARP_SLOTS 4
__host__ __device__ constexpr bool tc_moe_plain(int integer_sums)
{
	return integer_sums == TC_MOE_INTEGER_PLAIN ||
	       integer_sums == TC_MOE_INTEGER_QUAD ||
	       integer_sums == TC_MOE_INTEGER_QUAD_SPREAD ||
	       integer_sums == TC_MOE_INTEGER_QUAD_ONE;
}
/* the quad's forms: an output set's four items in a block quarter, one int64 an output stored */
__host__ __device__ constexpr bool tc_moe_quad(int integer_sums)
{
	return integer_sums == TC_MOE_INTEGER_QUAD ||
	       integer_sums == TC_MOE_INTEGER_QUAD_SPREAD ||
	       integer_sums == TC_MOE_INTEGER_QUAD_ONE;
}
/* the quad's int64 sums of each warp and the places of each quarter's first warp (-1: none): one copy a block for
 * both of a kernel's lane items (one n8 group, two) */
static __shared__ long long tc_moe_quad_sums[TC_MOE_LANE_THREADS / TC_MOE_WARP]
					    [TC_MOE_QUAD_SLOTS][TC_MOE_WARP];
static __shared__ int tc_moe_quad_places[TC_MOE_LANE_THREADS / TC_MOE_WARP /
					 TC_MOE_QUAD_WARPS][TC_MOE_QUAD_SLOTS]
					[TC_MOE_WARP];
/* the spread quad's int64 sums of each quarter's slots from the three warps not finishing them (in rank order) */
static __shared__ long long
	tc_moe_quad_spread_sums[TC_MOE_LANE_THREADS / TC_MOE_WARP /
				TC_MOE_QUAD_WARPS][TC_MOE_QUAD_SLOTS]
			       [TC_MOE_QUAD_WARPS - 1][TC_MOE_WARP];
/* a block quarter's named barrier (barrier 0 is __syncthreads'): all its warps arrive */
__device__ __forceinline__ void tc_moe_quad_barrier(int quarter)
{
	asm volatile("bar.sync %0, %1;" ::"r"(1 + quarter),
		     "r"(TC_MOE_QUAD_WARPS * TC_MOE_WARP)
		     : "memory");
}
/* research (P4, 13 Dec 2026, the TensorFold port's down store; tc_moe_lane_item's down_store): PLAIN, each lane's
 * float2 of its finished outputs; STAGED (_ds), a lean down item's finished outputs into its warp's
 * tc_moe_down_stash in the stretch's [row][tile][output] order, then stored in whole 16-byte stores (a row's outputs
 * of a tile contiguous): the same values; SUM_FLOAT (_df) and SUM_BF16 (_db), the short down's two slices an item,
 * the first slice's outputs kept in the stash and the second's added to them in FP64 (the combine's order), rounded
 * once to FP32 or bf16 and stored staged at the first slice's place: one value a route output (the one-slice
 * combines _s1 and _s1_b) */
#define TC_DOWN_STORE_PLAIN 0
#define TC_DOWN_STORE_STAGED 1
#define TC_DOWN_STORE_SUM_FLOAT 2
#define TC_DOWN_STORE_SUM_BF16 3
#define TC_MOE_DOWN_STASH_VALUES \
	(TC_MOE_QUAD_SLOTS * TC_MOE_WARP) /* a lane item's finished outputs */
#define TC_MOE_DOWN_STASH_TILES 8 /* a lane item's output tiles (lane / 4) */
#define TC_MOE_DOWN_STORE_VALUES 4 /* the outputs of a 16-byte store (FP32) */
#define TC_MOE_DOWN_STASH_ALIGNMENT 16 /* its 16-byte loads */
#define TC_MOE_BFLOAT16_SHIFT \
	16 /* a bf16's bits: the high half of its FP32's */
#define TC_MOE_BFLOAT16_HIGH 0xffff0000u /* the high half's bits */
static __shared__ __align__(TC_MOE_DOWN_STASH_ALIGNMENT)
float tc_moe_down_stash[TC_MOE_LANE_THREADS / TC_MOE_WARP]
		       [TC_MOE_DOWN_STASH_VALUES];
/* a lane's two finished outputs (offset and offset + 1 of the stretch's row) into its warp's stash: STAGED and a
 * pair's first slice as they are, its second slice added to the first's in FP64 and rounded once (SUM_BF16: the FP32
 * of the bf16 value) */
template <int pairs, int down_store>
__device__ __forceinline__ void
tc_moe_down_stage(float *stash, int row, int offset, bool first_slice,
		  const float (&finished)[TC_MOE_OUTPUT_HALVES])
{
	constexpr int tile_values = TC_MOE_OUTPUT_HALVES * pairs;
	float *const place =
		stash +
		(row * TC_MOE_DOWN_STASH_TILES + offset / TC_MOE_TILE) *
			tile_values +
		offset % TC_MOE_TILE;
#pragma unroll
	for (int half = 0; half < TC_MOE_OUTPUT_HALVES; half++) {
		if (down_store == TC_DOWN_STORE_STAGED || first_slice) {
			place[half] = finished[half];
			continue;
		}
		const double sum =
			__dadd_rn((double)place[half], (double)finished[half]);
		place[half] = down_store == TC_DOWN_STORE_SUM_FLOAT ?
				      __double2float_rn(sum) :
				      __bfloat162float(__double2bfloat16(sum));
	}
}
/* research P7 (KEEP, the down's staged stores and the quad spread's sums): the stores' L2 cache policy */
__device__ __forceinline__ uint64_t tc_moe_evict_last_policy()
{
	uint64_t policy;
	asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;"
	    : "=l"(policy));
	return policy;
}
/* a stretch's staged outputs of its job's rows, four a lane a turn: FP32 by 16-byte stores at the place given (keep:
 * with an L2 evict-last policy, research P7), or (SUM_BF16) bf16 by 8-byte stores there (the one-slice combine
 * _s1_b's) */
template <int pairs, int down_store, bool keep = false>
__device__ __forceinline__ void
tc_moe_down_store(const float *stash, float *output, int row_of, int rows,
		  int64_t output_stride, int stretch_first, int lane)
{
	constexpr int tile_values = TC_MOE_OUTPUT_HALVES * pairs,
		      row_values = TC_MOE_DOWN_STASH_TILES * tile_values;
#pragma unroll
	for (int turn = 0;
	     turn <
	     TC_MOE_DOWN_STASH_VALUES / TC_MOE_DOWN_STORE_VALUES / TC_MOE_WARP;
	     turn++) {
		const int first = (turn * TC_MOE_WARP + lane) *
				  TC_MOE_DOWN_STORE_VALUES,
			  row = first / row_values, within = first % row_values;
		const int64_t assignment =
			__shfl_sync(TC_MOE_FULL_MASK, row_of, row);
		if (row >= rows)
			continue;
		const int64_t place = assignment * output_stride +
				      stretch_first +
				      within / tile_values * TC_MOE_TILE +
				      within % tile_values;
		const float4 values = *(const float4 *)(stash + first);
		if constexpr (down_store == TC_DOWN_STORE_SUM_BF16)
			*(uint2 *)((uint16_t *)output + place) = make_uint2(
				__float_as_uint(values.x) >>
						TC_MOE_BFLOAT16_SHIFT |
					(__float_as_uint(values.y) &
					 TC_MOE_BFLOAT16_HIGH),
				__float_as_uint(values.z) >>
						TC_MOE_BFLOAT16_SHIFT |
					(__float_as_uint(values.w) &
					 TC_MOE_BFLOAT16_HIGH));
		else if constexpr (keep)
			asm volatile(
				"st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" ::
					"l"(output + place),
				"f"(values.x), "f"(values.y), "f"(values.z),
				"f"(values.w), "l"(tc_moe_evict_last_policy())
				: "memory");
		else
			*(float4 *)(output + place) = values;
	}
}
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
/* research (idea 2 loads, 13 Dec 2026), tc_moe_lane_item's load_form: the lane stream's words by __ldg (LDG) or past
 * L1 (ld.global.nc.L1::no_allocate: each weight word read once); PREFETCH also each pass's pass after next to L2 at
 * its start, DOUBLE the whole next pass into a second register set at its start, SLICE_PREFETCH PF2's L2 prefetch of a
 * slice's passes from TC_MOE_LANE_PREFETCH_FIRST at its start (not K3); past L1 too, EVICT_FIRST with an L2 evict-first
 * policy (I2c: the B rows, partials and the next nodes' inputs kept), SECTOR with a 256-byte L2 fetch (I9), and
 * EVICT_SECTOR both; PREFETCH_NEAR and PREFETCH_FAR PREFETCH's L2 prefetch of the next pass and of the pass four on
 * (I12's distances, 13 Dec 2026). The same words, MMAs and sums: the same bits */
#define TC_MOE_LOAD_LDG 0
#define TC_MOE_LOAD_NO_ALLOCATE 1
#define TC_MOE_LOAD_PREFETCH 2
#define TC_MOE_LOAD_DOUBLE 3
#define TC_MOE_LOAD_SLICE_PREFETCH 4
#define TC_MOE_LOAD_EVICT_FIRST 5
#define TC_MOE_LOAD_SECTOR 6
#define TC_MOE_LOAD_EVICT_SECTOR 7
#define TC_MOE_LOAD_PREFETCH_NEAR 8
#define TC_MOE_LOAD_PREFETCH_FAR 9
/* research diagnostic (13 Dec 2026, ncu13: our r64 gate/up writes 3 % of DRAM's peak all the launch long, theirs 0):
 * NO_STORE, the LDG loads and the plain (and the quad spread's) sums' stores only where the int64 is
 * TC_MOE_NO_STORE_KEY (never in practice: the sums stay live, the stores go); wrong outputs, a speed bound of a
 * write-free gate/up, never a form */
#define TC_MOE_LOAD_NO_STORE 10
#define TC_MOE_NO_STORE_KEY (-0x7fffffffffffff0bLL)
/* research (_sg, 13 Dec 2026: our plain sums' stores are generic ST.E.64): GLOBAL_STORE, the LDG loads and
 * the plain sums' stores as explicit global stores past L1 (st.global.cg, STG.E.64: no generic address check), the
 * same values to the same places */
#define TC_MOE_LOAD_GLOBAL_STORE 11
/* research (3a, 13 Dec 2026: the store stream, not its bytes): WIDE_STORE, the LDG loads and each
 * lane's two halves of an output pair (outputs 4 m + 2 q and the next: adjacent int64) as one 16-byte store past L1
 * (st.global.cg v2.u64): half the store instructions, each a whole 32-byte sector with its lo partner's; the same
 * values to the same places */
#define TC_MOE_LOAD_WIDE_STORE 12
/* research (P7, 13 Dec 2026: the exact lever before P6, the gate/up's int64 sums and the down's partials
 * kept in L2 for their readers, the activation and the combine): KEEP, LDG's loads with the quad spread's sums' and
 * the down's staged stores under an L2 evict-last policy; the same values to the same places */
#define TC_MOE_LOAD_KEEP 13
/* the load forms that read the lane stream by __ldg */
__host__ __device__ constexpr bool tc_moe_ldg_form(int load_form)
{
	return load_form == TC_MOE_LOAD_LDG ||
	       load_form == TC_MOE_LOAD_NO_STORE ||
	       load_form == TC_MOE_LOAD_GLOBAL_STORE ||
	       load_form == TC_MOE_LOAD_WIDE_STORE ||
	       load_form == TC_MOE_LOAD_KEEP;
}
#define TC_MOE_LOAD_PREFETCH_AHEAD \
	2 /* PREFETCH: the passes ahead of the one starting */
#define TC_MOE_LOAD_PREFETCH_NEAR_AHEAD 1
#define TC_MOE_LOAD_PREFETCH_FAR_AHEAD 4
/* the L2 prefetch's passes ahead of a load form (0: none) */
__host__ __device__ constexpr int tc_moe_prefetch_ahead(int load_form)
{
	return load_form == TC_MOE_LOAD_PREFETCH ?
		       TC_MOE_LOAD_PREFETCH_AHEAD :
	       load_form == TC_MOE_LOAD_PREFETCH_NEAR ?
		       TC_MOE_LOAD_PREFETCH_NEAR_AHEAD :
	       load_form == TC_MOE_LOAD_PREFETCH_FAR ?
		       TC_MOE_LOAD_PREFETCH_FAR_AHEAD :
		       0;
}
#define TC_MOE_LANE_PREFETCH_FIRST \
	2 /* SLICE_PREFETCH: a slice's first pass its start prefetches to L2 */
/* the EVICT forms' L2 cache policy (the same instruction each load: the compiler keeps one) */
__device__ __forceinline__ uint64_t tc_moe_evict_first_policy()
{
	uint64_t policy;
	asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;"
	    : "=l"(policy));
	return policy;
}
template <int load_form>
__device__ __forceinline__ uint4 tc_moe_stream_load4(const uint32_t *from)
{
	uint4 loaded;
	if constexpr (tc_moe_ldg_form(load_form))
		loaded = __ldg((const uint4 *)from);
	else if constexpr (load_form == TC_MOE_LOAD_EVICT_FIRST)
		asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
		    : "=r"(loaded.x), "=r"(loaded.y), "=r"(loaded.z),
		      "=r"(loaded.w)
		    : "l"(from), "l"(tc_moe_evict_first_policy()));
	else if constexpr (load_form == TC_MOE_LOAD_SECTOR)
		asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
		    : "=r"(loaded.x), "=r"(loaded.y), "=r"(loaded.z),
		      "=r"(loaded.w)
		    : "l"(from));
	else if constexpr (load_form == TC_MOE_LOAD_EVICT_SECTOR)
		asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
		    : "=r"(loaded.x), "=r"(loaded.y), "=r"(loaded.z),
		      "=r"(loaded.w)
		    : "l"(from), "l"(tc_moe_evict_first_policy()));
	else
		asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
		    : "=r"(loaded.x), "=r"(loaded.y), "=r"(loaded.z),
		      "=r"(loaded.w)
		    : "l"(from));
	return loaded;
}
template <int load_form>
__device__ __forceinline__ uint2 tc_moe_stream_load2(const uint32_t *from)
{
	uint2 loaded;
	if constexpr (tc_moe_ldg_form(load_form))
		loaded = __ldg((const uint2 *)from);
	else if constexpr (load_form == TC_MOE_LOAD_EVICT_FIRST)
		asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
		    : "=r"(loaded.x), "=r"(loaded.y)
		    : "l"(from), "l"(tc_moe_evict_first_policy()));
	else if constexpr (load_form == TC_MOE_LOAD_SECTOR)
		asm("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];"
		    : "=r"(loaded.x), "=r"(loaded.y)
		    : "l"(from));
	else if constexpr (load_form == TC_MOE_LOAD_EVICT_SECTOR)
		asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0, %1}, [%2], %3;"
		    : "=r"(loaded.x), "=r"(loaded.y)
		    : "l"(from), "l"(tc_moe_evict_first_policy()));
	else
		asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
		    : "=r"(loaded.x), "=r"(loaded.y)
		    : "l"(from));
	return loaded;
}
template <int load_form>
__device__ __forceinline__ uint32_t tc_moe_stream_load1(const uint32_t *from)
{
	uint32_t loaded;
	if constexpr (tc_moe_ldg_form(load_form))
		loaded = __ldg(from);
	else if constexpr (load_form == TC_MOE_LOAD_EVICT_FIRST)
		asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
		    : "=r"(loaded)
		    : "l"(from), "l"(tc_moe_evict_first_policy()));
	else if constexpr (load_form == TC_MOE_LOAD_SECTOR)
		asm("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
		    : "=r"(loaded)
		    : "l"(from));
	else if constexpr (load_form == TC_MOE_LOAD_EVICT_SECTOR)
		asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 %0, [%1], %2;"
		    : "=r"(loaded)
		    : "l"(from), "l"(tc_moe_evict_first_policy()));
	else
		asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
		    : "=r"(loaded)
		    : "l"(from));
	return loaded;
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
	  bool lean_items = false, int lane_slices = 1, int integer_sums = 0,
	  int load_form = TC_MOE_LOAD_LDG, int down_store = TC_DOWN_STORE_PLAIN>
__device__ __forceinline__ void
tc_moe_lane_item(const struct tc_moe_products &p, int projection_index,
		 int slice, int row_of, int rows, const uint16_t *trellis,
		 int64_t tiles_n, int first_tile, int lane, int first_pair,
		 float *output, const float *row_scales, int item_left = 0)
{
	constexpr int slots = rolled ? TC_MOE_LANE_THREADS / TC_MOE_WARP : 1;
	__shared__ struct tc_moe_item_state item_states[slots];
	__shared__ int item_rows[slots][TC_MOE_WARP];
	constexpr bool quad_items = tc_moe_quad(integer_sums),
		       quad_spread = integer_sums == TC_MOE_INTEGER_QUAD_SPREAD;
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
	static_assert(
		down_store == TC_DOWN_STORE_PLAIN ||
			(lean_items && rolled && integer_sums == 0 &&
			 (down_store == TC_DOWN_STORE_STAGED ||
			  lane_slices == (int)EXL3_TC_DOWN_SLICES)),
		"the down stores (research P4): the lean down items; the sums two slices an item");
	static_assert(
		load_form != TC_MOE_LOAD_KEEP ||
			(lean_items && rolled &&
			 (integer_sums == TC_MOE_INTEGER_QUAD_SPREAD ||
			  (integer_sums == 0 &&
			   down_store == TC_DOWN_STORE_STAGED))),
		"KEEP (research P7): the quad spread's sums, the down's staged stores");
	static_assert(
		!integer_sums || (lean_items && (shared_pairs != 0 ||
						 tc_moe_plain(integer_sums))),
		"integer sums: the shared rows' lean gate/up items, the lean down items' plain");
	static_assert(
		!quad_items ||
			(lane_slices ==
				 (integer_sums == TC_MOE_INTEGER_QUAD_ONE ?
					  1 :
					  TC_MOE_LANE_ITEM_SLICES) &&
			 EXL3_TC_GATE_UP_SLICES / TC_MOE_LANE_ITEM_SLICES ==
				 TC_MOE_QUAD_WARPS &&
			 TC_MOE_LANE_THREADS / TC_MOE_WARP %
					 TC_MOE_QUAD_WARPS ==
				 0),
		"the quad: the short gate/up's four-slice items (one-slice: I11's), an output set's four in a block "
		"quarter");
	static_assert(
		!tc_moe_plain(integer_sums) ||
			lane_slices == TC_MOE_LANE_ITEM_SLICES ||
			(integer_sums == TC_MOE_INTEGER_QUAD_ONE &&
			 lane_slices == 1) ||
			(lane_slices == TC_MOE_LONG_SPLIT &&
			 k_steps * TC_MOE_TILE * TC_MOE_LONG_SPLIT ==
				 TC_MOE_LONG_SCALE_K) ||
			shared_pairs == 0,
		"plain integer sums: the short gate/up's four-slice items, the long's scale groups, the down's slices");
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
			const uint4 loaded =
				tc_moe_stream_load4<load_form>(from);
			into[TC_MOE_X] = loaded.x;
			into[TC_MOE_Y] = loaded.y;
			into[TC_MOE_Z] = loaded.z;
			into[TC_MOE_W] = loaded.w;
		} else {
			const uint2 loaded =
				tc_moe_stream_load2<load_form>(from);
			into[0] = loaded.x;
			into[1] = loaded.y;
		}
	};
	const auto load_before = [&](int pass) {
		if constexpr (!stream)
			words[0] = __ldg(before + pass * pass_words);
		else if constexpr (!whole)
			words[span] = tc_moe_stream_load1<load_form>(
				stream_at(pass, after));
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
		if constexpr (pointer_passes &&
			      load_form == TC_MOE_LOAD_SLICE_PREFETCH &&
			      TC_MOE_LANE_PREFETCH_FIRST < passes &&
			      bits_x2 != EXL3_BITS_X2_K3 &&
			      (shared_pairs != 0 || lane_slices == 1)) {
			/* research PF2 (SLICE_PREFETCH): at a slice's start, its passes from TC_MOE_LANE_PREFETCH_FIRST
			 * on to L2 (the first ones are the register pipeline's), a 128-byte line a lane in turn: a
			 * pass's block of the column group is the warp's 32 tiles' words in a row (tile_words lines);
			 * no register held, the same loads and MMAs. Not K3 (12-72 bytes spilled at 128 registers) */
			constexpr int pass_lines = tile_words,
				      lines = (passes -
					       TC_MOE_LANE_PREFETCH_FIRST) *
					      pass_lines;
			const char *const block =
				(const char *)(pass_lane -
					       lane * EXL3_TC_LANE_CHUNK_WORDS);
#pragma unroll
			for (int round = 0; round < lines; round += TC_MOE_WARP)
				if (round + lane < lines)
					asm volatile("prefetch.global.L2 [%0];" ::"l"(
						block +
						((round + lane) / pass_lines +
						 TC_MOE_LANE_PREFETCH_FIRST) *
							pass_words *
							(int64_t)sizeof(
								uint32_t) +
						(round + lane) % pass_lines *
							TC_MOE_PREFETCH_LINE_BYTES));
		}
		if constexpr (pointer_passes) {
			const auto lane_place = [](int place) {
				return place / EXL3_TC_LANE_CHUNK_WORDS *
					       EXL3_TC_LANE_LANES *
					       EXL3_TC_LANE_CHUNK_WORDS +
				       place % EXL3_TC_LANE_CHUNK_WORDS;
			};
			/* load_form PREFETCH: the slice's pass running (its passes after next prefetched) */
			int pass_index = 0;
			(void)pass_index;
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
				constexpr int prefetch_ahead =
					tc_moe_prefetch_ahead(load_form);
				if constexpr (prefetch_ahead != 0) {
					/* the block of the column group prefetch_ahead passes on (PREFETCH: the pass
					 * after next) to L2, a line a lane: line `lane` at the block's start + lane x
					 * 128 bytes, the block at the lane's words less its chunk */
					static_assert(
						tile_words <= TC_MOE_WARP,
						"a pass's block: a line a lane");
					if (pass_index + prefetch_ahead <
						    passes &&
					    lane < tile_words)
						asm volatile("prefetch.global.L2 [%0];" ::"l"(
							next_lane +
							(prefetch_ahead - 1) *
								pass_words +
							lane * (TC_MOE_PREFETCH_LINE_BYTES /
									(int)sizeof(
										uint32_t) -
								(int)EXL3_TC_LANE_CHUNK_WORDS)));
					pass_index++;
				}
				if constexpr (whole)
					words[span] = words[0];
				if constexpr (load_form == TC_MOE_LOAD_DOUBLE) {
					/* the whole next pass into ahead_words before the pass's MMAs, then
					 * into words */
					uint32_t ahead_words[span + 1];
#pragma unroll
					for (int index = 0; index < loads;
					     index++) {
						const uint32_t *const from =
							next_lane +
							lane_place(
								base +
								load_words *
									index);
						uint32_t *const into =
							ahead_words +
							load_words * index;
						if constexpr (
							load_words ==
							TC_MOE_LANE_WIDE_LOAD) {
							const uint4 loaded =
								tc_moe_stream_load4<
									load_form>(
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
							const uint2 loaded =
								tc_moe_stream_load2<
									load_form>(
									from);
							into[0] = loaded.x;
							into[1] = loaded.y;
						}
					}
					if constexpr (!whole)
						ahead_words[span] =
							tc_moe_stream_load1<
								load_form>(
								next_lane +
								lane_place(
									after));
					if (b_buffers > 1)
#pragma unroll
						for (int group = 0;
						     group < groups; group++)
							b_words[ahead][group] =
								__ldg(pass_b[group] +
								      b_step);
#pragma unroll
					for (int j = 0; j < pairs; j++)
						pair_products(j, buffer);
#pragma unroll
					for (int word = 0;
					     word < (whole ? span : span + 1);
					     word++)
						words[word] = ahead_words[word];
				} else {
					if (b_buffers > 1)
#pragma unroll
						for (int group = 0;
						     group < groups; group++)
							b_words[ahead][group] =
								__ldg(pass_b[group] +
								      b_step);
#pragma unroll
					for (int j = 0; j < pairs; j++) {
						pair_products(j, buffer);
						if constexpr (!whole)
							if (j == before_last)
								words[span] = tc_moe_stream_load1<
									load_form>(
									next_lane +
									lane_place(
										after));
#pragma unroll
						for (int index = 0;
						     index < loads; index++)
							if (load_last(index) ==
							    j) {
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
									const uint4 loaded = tc_moe_stream_load4<
										load_form>(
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
									const uint2 loaded = tc_moe_stream_load2<
										load_form>(
										from);
									into[0] =
										loaded.x;
									into[1] =
										loaded.y;
								}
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
			/* plain integer sums run the item's slices on in the same sums with no epilogue between
			 * them, so one loop of the item's passes: a counter of its passes left in place of the
			 * pass index and the slice_follows read, the item's state moved past its slices once
			 * after (the same loads, the same MMAs in the same order: the same bits; qb3, 14 Dec
			 * 2026) */
			constexpr bool item_passes =
				turn_passes == 1 && lane_slices > 1 &&
				tc_moe_plain(integer_sums) &&
				tc_moe_prefetch_ahead(load_form) == 0 &&
				load_form != TC_MOE_LOAD_SLICE_PREFETCH;
			if constexpr (item_passes) {
				const int warp = threadIdx.x >>
						 TC_MOE_WARP_SHIFT;
#pragma unroll 1
				for (int left = (item_states[warp].left + 1) *
						passes;
				     left > 0; left--) {
					pointer_pass(tc_moe_constant<0>(),
						     left > 1);
					if constexpr (b_buffers > 1)
#pragma unroll
						for (int group = 0;
						     group < groups; group++)
							b_words[0][group] =
								b_words[b_buffers -
									1]
								       [group];
				}
				__syncwarp();
				if (lane == 0) {
					const int after =
						item_states[warp].left;
					item_states[warp].output +=
						after * p.slice_stride;
					item_states[warp].slice += after;
					item_states[warp].left = 0;
				}
				__syncwarp();
			} else if constexpr (turn_passes == 1) {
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
			if constexpr (tc_moe_plain(integer_sums)) {
				/* plain integer sums: the item's next slice runs on in the same sums (no epilogue, no
				 * zeroing); the last one finishes the item's */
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
					continue;
				}
			}
			int lean_lane;
			asm volatile("mov.u32 %0, %%laneid;" : "=r"(lean_lane));
			const int lean_quad = lean_lane & TC_MOE_QUAD_MASK;
			/* the quad: the warp's block quarter, its rank there, and whether it is the quarter's first (it
			 * stores) */
			const int lean_warp = threadIdx.x >> TC_MOE_WARP_SHIFT,
				  lean_quarter = lean_warp / TC_MOE_QUAD_WARPS,
				  lean_rank = lean_warp % TC_MOE_QUAD_WARPS;
			const bool lean_lead = lean_rank == 0;
			/* the spread quad: this warp's own sums and places of the slots it finishes (rank, rank + 4,
			 * ...; -1: none) */
			long long spread_kept[TC_MOE_QUAD_SLOTS /
					      TC_MOE_QUAD_WARPS] = {};
			int spread_places[TC_MOE_QUAD_SLOTS /
					  TC_MOE_QUAD_WARPS] = { -1, -1, -1,
								 -1 };
			static_assert(TC_MOE_QUAD_SLOTS / TC_MOE_QUAD_WARPS ==
					      TC_MOE_QUAD_WARP_SLOTS,
				      "the spread quad: four slots a warp");
			(void)lean_quarter;
			(void)lean_rank;
			(void)lean_lead;
			(void)spread_kept;
			(void)spread_places;
			if constexpr (quad_items && !quad_spread)
				if (lean_lead)
#pragma unroll
					for (int slot = 0;
					     slot < TC_MOE_QUAD_SLOTS; slot++)
						tc_moe_quad_places[lean_quarter]
								  [slot]
								  [lean_lane] =
									  -1;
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
			/* research (P4): the stretch's first output of the item's tiles, the warp's stash, and whether
			 * this slice is a sum's first (its outputs kept for the second) */
			const int stretch_first =
				first_tile * TC_MOE_TILE +
				TC_MOE_OUTPUT_HALVES * first_pair;
			float *down_stash = nullptr;
			bool first_slice = false;
			if constexpr (down_store != TC_DOWN_STORE_PLAIN)
				down_stash = tc_moe_down_stash[lean_warp];
			if constexpr (down_store >= TC_DOWN_STORE_SUM_FLOAT)
				first_slice = item_states[lean_warp].left != 0;
			(void)stretch_first;
			(void)down_stash;
			(void)first_slice;
			static_assert(
				!quad_items ||
					groups * TC_MOE_LANE_COLUMNS *
							lean_pairs *
							TC_MOE_OUTPUT_HALVES <=
						TC_MOE_QUAD_SLOTS,
				"the quad's slots: a lane's finished outputs");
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
						if constexpr (
							tc_moe_plain(
								integer_sums) &&
							stored_columns) {
							/* the item's slices' stored column sums (this one the last);
							 * the down's dp4a parts run on across its slices (no zeroing),
							 * summed below */
							long long columns = 0;
#pragma unroll
							for (int back = 0;
							     back < lane_slices;
							     back++)
								columns += __float_as_int(__ldg(
									own_unscale +
									TC_MOE_COLUMN_SUMS_PLACE *
										slices -
									back));
							return (long long)
								       EXL3_FITQ_CENTRE_NUMERATOR *
							       columns;
						}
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
					/* WIDE_STORE: the first half's int64, stored with the second's */
					unsigned long long wide_first = 0;
					(void)wide_first;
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
						if constexpr (integer_sums) {
							/* int64 sums at the scale group's first slice's place (the
							 * short forms' one group: slice 0's; the long forms' four
							 * groups of TC_MOE_LONG_SPLIT slices); the output's place in
							 * its row, its row scale's (scales - row_scales) */
							constexpr int group_slices =
								tc_moe_plain(
									integer_sums) ?
									lane_slices :
								k_steps * TC_MOE_TILE * TC_MOE_LONG_SPLIT ==
										TC_MOE_LONG_SCALE_K ?
									TC_MOE_LONG_SPLIT :
									(int)EXL3_TC_GATE_UP_SLICES;
							const int within =
								group_slices == (int)EXL3_TC_GATE_UP_SLICES ?
									slice :
									slice % group_slices;
							unsigned long long *const sums =
								(unsigned long long
									 *)(output -
									    within *
										    p.slice_stride);
							const int64_t place =
								assignment *
									output_stride +
								(scales -
								 row_scales) +
								pair_step * m +
								half;
							if constexpr (quad_spread) {
								/* the lane's slot (each warp's the same): its
								 * finishing warp (rank slot % 4) keeps its sums
								 * and place, the others store theirs */
								const int quad_slot =
									((group * TC_MOE_LANE_COLUMNS +
									  pair) *
										 lean_pairs +
									 m) * TC_MOE_OUTPUT_HALVES +
									half;
								const int finisher =
									quad_slot %
									TC_MOE_QUAD_WARPS;
								if (lean_rank ==
								    finisher) {
									spread_kept[quad_slot /
										    TC_MOE_QUAD_WARPS] =
										whole;
									if (row <
									    rows)
										spread_places[quad_slot /
											      TC_MOE_QUAD_WARPS] =
											(int)place;
								} else
									tc_moe_quad_spread_sums
										[lean_quarter]
										[quad_slot]
										[lean_rank -
										 (lean_rank >
										  finisher)]
										[lean_lane] =
											whole;
							} else if constexpr (
								quad_items) {
								/* the lane's slot (each warp's the same);
								 * the first warp's place */
								const int quad_slot =
									((group * TC_MOE_LANE_COLUMNS +
									  pair) *
										 lean_pairs +
									 m) * TC_MOE_OUTPUT_HALVES +
									half;
								tc_moe_quad_sums
									[threadIdx
										 .x >>
									 TC_MOE_WARP_SHIFT]
									[quad_slot]
									[lean_lane] =
										whole;
								if (row < rows &&
								    lean_lead)
									tc_moe_quad_places
										[lean_quarter]
										[quad_slot]
										[lean_lane] =
											(int)place;
							} else if constexpr (
								integer_sums ==
									TC_MOE_INTEGER_PLAIN &&
								load_form ==
									TC_MOE_LOAD_WIDE_STORE) {
								/* the halves in turn (both loops): place - 1
								 * the first's, even (16-byte aligned) */
								if (half == 0)
									wide_first =
										(unsigned long long)
											whole;
								else if (row <
									 rows)
									__stcg((ulonglong2
											*)(sums +
											   place -
											   1),
									       make_ulonglong2(
										       wide_first,
										       (unsigned long long)
											       whole));
							} else if constexpr (
								integer_sums ==
								TC_MOE_INTEGER_PLAIN) {
								if (row < rows &&
								    (load_form !=
									     TC_MOE_LOAD_NO_STORE ||
								     whole ==
									     TC_MOE_NO_STORE_KEY)) {
									if constexpr (
										load_form ==
										TC_MOE_LOAD_GLOBAL_STORE)
										__stcg(sums + place,
										       (unsigned long long)
											       whole);
									else
										sums[place] =
											(unsigned long long)
												whole;
								}
							} else if (row < rows)
								atomicAdd(
									sums + place,
									(unsigned long long)
										whole);
							return 0.0f;
						}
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
						if constexpr (integer_sums)
							return; /* finish's reductions */
						if constexpr (down_store !=
							      TC_DOWN_STORE_PLAIN) {
							/* research (P4): staged, stored whole after the loops */
							if (row < rows)
								tc_moe_down_stage<
									pairs,
									down_store>(
									down_stash,
									row,
									(int)(outputs -
									      row_output) +
										lane_first -
										stretch_first +
										pair_step *
											m,
									first_slice,
									finished);
							return;
						}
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
			if constexpr (down_store != TC_DOWN_STORE_PLAIN) {
				/* research (P4): the stretch's staged outputs stored whole (a sum's at its first
				 * slice's place); a sum's first slice keeps them for the second */
				if (!first_slice) {
					__syncwarp();
					tc_moe_down_store<
						pairs, down_store,
						load_form == TC_MOE_LOAD_KEEP>(
						down_stash,
						down_store == TC_DOWN_STORE_STAGED ?
							output :
							output - p.slice_stride,
						row_of, rows, output_stride,
						stretch_first, lean_lane);
					__syncwarp();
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
			if constexpr (quad_spread) {
				/* the quarter's other three sums of the slots this warp finishes (the same integer),
				 * one store each at slice 0 (the short forms' one scale group); then the buffers are
				 * free again */
				tc_moe_quad_barrier(lean_quarter);
				unsigned long long *const sums =
					(unsigned long long
						 *)(output -
						    slice % (int)EXL3_TC_GATE_UP_SLICES *
							    p.slice_stride);
#pragma unroll
				for (int kept = 0;
				     kept <
				     TC_MOE_QUAD_SLOTS / TC_MOE_QUAD_WARPS;
				     kept++)
					if (spread_places[kept] >= 0) {
						long long total =
							spread_kept[kept];
#pragma unroll
						for (int other = 0;
						     other <
						     TC_MOE_QUAD_WARPS - 1;
						     other++)
							total += tc_moe_quad_spread_sums
								[lean_quarter]
								[kept * TC_MOE_QUAD_WARPS +
								 lean_rank]
								[other]
								[lean_lane];
						if constexpr (load_form ==
							      TC_MOE_LOAD_KEEP)
							asm volatile(
								"st.global.L2::cache_hint.u64 [%0], %1, %2;" ::
									"l"(sums +
									    spread_places
									    [kept]),
								"l"(total),
								"l"(tc_moe_evict_last_policy())
								: "memory");
						else if (load_form !=
								 TC_MOE_LOAD_NO_STORE ||
							 total ==
								 TC_MOE_NO_STORE_KEY)
							sums[spread_places[kept]] =
								(unsigned long long)
									total;
					}
				tc_moe_quad_barrier(lean_quarter);
			} else if constexpr (quad_items) {
				/* the quarter's four items' sums in place: its first warp adds them (the same
				 * integer) and stores one at its own item's first slice (slice 0; I11's one-slice
				 * items: 4 q); then the buffers are free again */
				tc_moe_quad_barrier(lean_quarter);
				if (lean_lead) {
					unsigned long long *const sums =
						(unsigned long long
							 *)(output -
							    slice % lane_slices *
								    p.slice_stride);
#pragma unroll
					for (int slot = 0;
					     slot < TC_MOE_QUAD_SLOTS; slot++) {
						const int place =
							tc_moe_quad_places
								[lean_quarter]
								[slot]
								[lean_lane];
						if (place >= 0) {
							long long total = tc_moe_quad_sums
								[lean_warp][slot]
								[lean_lane];
#pragma unroll
							for (int other = 1;
							     other <
							     TC_MOE_QUAD_WARPS;
							     other++)
								total += tc_moe_quad_sums
									[lean_warp +
									 other]
									[slot]
									[lean_lane];
							sums[place] =
								(unsigned long long)
									total;
						}
					}
				}
				tc_moe_quad_barrier(lean_quarter);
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

/* the activation's end: the row's peak over its warps (the caller's shared warp_peaks: warps of them), the down
 * operand's halves or bytes of the lane's rounded values (value i at column first + lane + 32 i), warp 0 its unscales
 * or steps */
template <int warps, int form, int order, int sync_threads, int count>
__device__ __forceinline__ void
tc_moe_activation_store(const float (&rounded)[count], float *warp_peaks,
			int lane, int warp, int first, int64_t pair,
			int64_t intermediate, __half *down_halves,
			float *down_unscale, int down_slices)
{
	const float peak = tc_moe_warp_peak(rounded);
	if (lane == 0)
		warp_peaks[warp] = peak;
	tc_moe_sync<sync_threads>();
	float row_peak = 0.0f;
#pragma unroll
	for (int other = 0; other < warps; other++)
		row_peak = fmaxf(row_peak, warp_peaks[other]);
	const int exponent = tc_moe_exponent(row_peak);
	__half *high = down_halves + pair * TC_MOE_HI_LO_ROWS * intermediate;
	if constexpr (form == EXL3_TC_FORM_F16)
		tc_moe_store_halves(rounded, lane, first, exponent, high,
				    high + intermediate);
	else
		tc_moe_store_bytes<form, order>(rounded, lane, first,
						tc_moe_int8_inverse(row_peak),
						high, high + intermediate);
	if (warp == 0 && lane < down_slices)
		down_unscale[pair * down_slices + lane] =
			form == EXL3_TC_FORM_F16 ?
				__uint_as_float(
					(uint32_t)(TC_MOE_FLOAT_BIAS - exponent)
					<< TC_MOE_MANTISSA_BITS) :
				tc_moe_int8_step<form>(row_peak);
	tc_moe_sync<sync_threads>();
}

/* down_bits_x2: the calling entry's, unused here (tc_moe_operand_row's: a split entry's own static warp_peaks);
 * sync_threads: tc_moe_sync's (research I3a: the first sync_threads threads of a down _g block). fp32 (research P1,
 * the ported activation, 13 Dec 2026; integer sums, one width): TensorFold's activation arithmetic in
 * FP32, each group's exact sum to FP32 times its step, the groups added, times the row scale / 256, H128 of gate and
 * up, * svh, the limit, SwiGLU g * (1 / (1 + expf(-g))) * u, * the down's suh, H128: not the FP64 path's bits.
 * halves (research P8, 14 Dec 2026; integer sums, one width): two warps an H128 block, each half its
 * TC_MOE_HALF_VALUES values a lane (tc_moe_hadamard_halves), the row's peak over twice the warps: the same bits */
template <int slices, int row_blocks, bool mixed = false,
	  int form = EXL3_TC_FORM_F16, int down_bits_x2 = 0,
	  int order = EXL3_TC_FRAGMENT_ORDER, bool ahead = false,
	  int integer_sums = 0, int sync_threads = 0, bool fp32 = false,
	  bool halves = false>
__device__ __forceinline__ void tc_moe_activate_pair(
	int64_t pair, int64_t intermediate, const float *gate, const float *up,
	int64_t slice_stride, const __half *gate_svh, const __half *up_svh,
	const __half *down_suh, __half *down_halves, float *down_unscale,
	int down_slices, double limit, int64_t width = 0,
	const float *steps = nullptr, const float *gate_rows = nullptr,
	const float *up_rows = nullptr)
{
	constexpr int chunk = ahead || slices < TC_MOE_ACTIVATION_CHUNK ?
				      slices :
				      TC_MOE_ACTIVATION_CHUNK;
	static_assert(slices % chunk == 0, "whole chunks of slices");
	static_assert(
		!halves || (integer_sums != 0 && !mixed && !fp32 &&
			    sync_threads == 0),
		"halves: integer sums, one width, the FP64 path, a CTA's barriers");
	constexpr int warps = halves ? (int)EXL3_TC_HALVES_WARPS * row_blocks :
				       row_blocks,
		      values = halves ? TC_MOE_HALF_VALUES : TC_MOE_LANE_VALUES;
	__shared__ float warp_peaks[warps];
	const int lane = threadIdx.x & TC_MOE_LANE_MASK,
		  warp = threadIdx.x >> TC_MOE_WARP_SHIFT,
		  block = halves ? warp >> 1 : warp,
		  half = halves ? warp & 1 : 0;
	/* base as before the halves (64-bit block x TC_MOE_TRANSFORM): the other entries' SASS unchanged */
	const int first_column = block * TC_MOE_TRANSFORM +
				 half * TC_MOE_HALF_VALUES * TC_MOE_WARP;
	const int64_t base = (int64_t)block * TC_MOE_TRANSFORM +
			     half * TC_MOE_HALF_VALUES * TC_MOE_WARP + lane;
	if constexpr (fp32) {
		static_assert(integer_sums != 0 && !mixed,
			      "the ported activation: integer sums, one width "
			      "(row_blocks H128 blocks: the intermediate)");
		constexpr int groups = slices == (int)EXL3_TC_GATE_UP_SLICES ?
					       1 :
					       TC_MOE_HIDDEN /
						       TC_MOE_LONG_SCALE_K,
			      group_slices = slices / groups,
			      plain_items =
				      integer_sums == TC_MOE_INTEGER_PLAIN ?
					      slices / TC_MOE_LANE_ITEM_SLICES :
					      1;
		const auto group_value = [&](const float *partials, int group,
					     int64_t at) {
			const float *const first =
				partials + group * group_slices * slice_stride;
			long long total = __ldg((const long long *)first + at);
#pragma unroll
			for (int item = 1; item < plain_items; item++)
				total += __ldg(
					(const long long
						 *)(first +
						    item * TC_MOE_LANE_ITEM_SLICES *
							    slice_stride) +
					at);
			return __fmul_rn(__ll2float_rn(total),
					 steps[group * group_slices]);
		};
		float gate_value[TC_MOE_LANE_VALUES],
			up_value[TC_MOE_LANE_VALUES],
			rounded[TC_MOE_LANE_VALUES];
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			const int64_t at = pair * intermediate + base +
					   TC_MOE_WARP * index;
			gate_value[index] = group_value(gate, 0, at);
			up_value[index] = group_value(up, 0, at);
#pragma unroll
			for (int group = 1; group < groups; group++) {
				gate_value[index] =
					__fadd_rn(gate_value[index],
						  group_value(gate, group, at));
				up_value[index] =
					__fadd_rn(up_value[index],
						  group_value(up, group, at));
			}
			const int64_t column = base + TC_MOE_WARP * index;
			gate_value[index] = __fmul_rn(
				gate_value[index],
				__fmul_rn(__ldg(gate_rows + column),
					  1.0f / EXL3_FITQ_CENTRE_DENOMINATOR));
			up_value[index] = __fmul_rn(
				up_value[index],
				__fmul_rn(__ldg(up_rows + column),
					  1.0f / EXL3_FITQ_CENTRE_DENOMINATOR));
		}
		tc_moe_hadamard_float(gate_value, lane);
		tc_moe_hadamard_float(up_value, lane);
		const float bound = (float)limit;
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			const int64_t column = base + TC_MOE_WARP * index;
			float gated = __fmul_rn(gate_value[index],
						__half2float(gate_svh[column]));
			float upped = __fmul_rn(up_value[index],
						__half2float(up_svh[column]));
			if (bound > 0.0f) {
				gated = fminf(gated, bound);
				upped = fminf(fmaxf(upped, -bound), bound);
			}
			const float silu = __fmul_rn(
				gated,
				__frcp_rn(__fadd_rn(1.0f, expf(-gated))));
			rounded[index] =
				__fmul_rn(__fmul_rn(silu, upped),
					  __half2float(down_suh[column]));
		}
		tc_moe_hadamard_float(rounded, lane);
		tc_moe_activation_store<warps, form, order, sync_threads>(
			rounded, warp_peaks, lane, warp, first_column, pair,
			intermediate, down_halves, down_unscale, down_slices);
		return;
	}
	double value[values];
	if (!mixed || (int64_t)block * TC_MOE_TRANSFORM < width) {
		float gate_scale[values], up_scale[values], down_scale[values];
#pragma unroll
		for (int index = 0; index < values; index++) {
			gate_scale[index] = __half2float(gate_svh[base + TC_MOE_WARP * index]);
			up_scale[index] = __half2float(up_svh[base + TC_MOE_WARP * index]);
			down_scale[index] = __half2float(down_suh[base + TC_MOE_WARP * index]);
		}
		double gate_value[values], up_value[values];
		if constexpr (integer_sums) {
			/* the exact integer sums of each scale group's slices (the gate/up items' reductions at the
			 * group's first slice's place, int64: the short forms' one group, the long forms' four), each
			 * times its group's step, summed in group order, times the output's row scale / 256, in FP64.
			 * plain: the short forms' four items' int64 sums (at slices 0, 4, 8 and 12) added first, the
			 * same integer (the quad's: one, at slice 0) */
			constexpr int
				groups = slices == (int)EXL3_TC_GATE_UP_SLICES ?
						 1 :
						 TC_MOE_HIDDEN /
							 TC_MOE_LONG_SCALE_K,
				group_slices = slices / groups;
			static_assert(!tc_moe_plain(integer_sums) ||
					      groups == 1,
				      "plain integer sums: the short forms");
			constexpr int plain_items =
				integer_sums == TC_MOE_INTEGER_PLAIN ?
					slices / TC_MOE_LANE_ITEM_SLICES :
					1;
			const auto group_total = [&](const float *partials,
						     int64_t first,
						     int64_t at) {
				long long total = __ldg(
					(const long long *)(partials + first) +
					at);
#pragma unroll
				for (int item = 1; item < plain_items; item++)
					total += __ldg(
						(const long long
							 *)(partials + first +
							    item * TC_MOE_LANE_ITEM_SLICES *
								    slice_stride) +
						at);
				return total;
			};
			double gate_sum[values], up_sum[values];
#pragma unroll
			for (int group = 0; group < groups; group++) {
				const double step =
					(double)steps[group * group_slices];
				const int64_t first = group * group_slices *
						      slice_stride; /* floats */
#pragma unroll
				for (int index = 0; index < values; index++) {
					const int64_t at = pair * intermediate +
							   base +
							   TC_MOE_WARP * index;
					const double gate_part = __dmul_rn(
						(double)group_total(gate, first,
								    at),
						step);
					const double up_part = __dmul_rn(
						(double)group_total(up, first,
								    at),
						step);
					gate_sum[index] =
						group == 0 ?
							gate_part :
							__dadd_rn(
								gate_sum[index],
								gate_part);
					up_sum[index] =
						group == 0 ?
							up_part :
							__dadd_rn(up_sum[index],
								  up_part);
				}
			}
#pragma unroll
			for (int index = 0; index < values; index++) {
				gate_value[index] = __dmul_rn(
					gate_sum[index],
					(double)__ldg(gate_rows + base +
						      TC_MOE_WARP * index) *
						(1.0 /
						 EXL3_FITQ_CENTRE_DENOMINATOR));
				up_value[index] = __dmul_rn(
					up_sum[index],
					(double)__ldg(up_rows + base +
						      TC_MOE_WARP * index) *
						(1.0 /
						 EXL3_FITQ_CENTRE_DENOMINATOR));
			}
		}
#pragma unroll
		for (int first = 0; first < (integer_sums ? 0 : slices);
		     first += chunk) {
			float gate_part[chunk][values], up_part[chunk][values];
#pragma unroll
			for (int slice = 0; slice < chunk; slice++) {
#pragma unroll
				for (int index = 0; index < values; index++) {
					const int64_t at = (first + slice) * slice_stride + pair * intermediate + base +
							   TC_MOE_WARP * index;
					gate_part[slice][index] = __ldg(gate + at);
					up_part[slice][index] = __ldg(up + at);
				}
			}
#pragma unroll
			for (int index = 0; index < values; index++) {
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
		if constexpr (halves) {
			double both[TC_MOE_GATE_UP][values];
#pragma unroll
			for (int index = 0; index < values; index++) {
				both[0][index] = gate_value[index];
				both[1][index] = up_value[index];
			}
			tc_moe_hadamard_halves(
				both, lane, half, block,
				tc_moe_halves_exchange<row_blocks>(block));
#pragma unroll
			for (int index = 0; index < values; index++) {
				gate_value[index] = both[0][index];
				up_value[index] = both[1][index];
			}
		} else {
			tc_moe_hadamard(gate_value, lane);
			tc_moe_hadamard(up_value, lane);
		}
#pragma unroll
		for (int index = 0; index < values; index++) {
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
		if constexpr (halves) {
			double one[1][values];
#pragma unroll
			for (int index = 0; index < values; index++)
				one[0][index] = value[index];
			tc_moe_hadamard_halves(
				one, lane, half, block,
				tc_moe_halves_exchange<row_blocks>(block) +
					TC_MOE_GATE_UP * TC_MOE_HALVES_SLOTS);
#pragma unroll
			for (int index = 0; index < values; index++)
				value[index] = one[0][index];
		} else
			tc_moe_hadamard(value, lane);
	} else {
#pragma unroll
		for (int index = 0; index < values; index++)
			value[index] = 0.0; /* a narrow expert's last block: H128 of zeros */
	}
	float rounded[values];
#pragma unroll
	for (int index = 0; index < values; index++)
		rounded[index] = __double2float_rn(value[index]);
	tc_moe_activation_store<warps, form, order, sync_threads>(
		rounded, warp_peaks, lane, warp, first_column, pair,
		intermediate, down_halves, down_unscale, down_slices);
}

/* ---- 4. combine: a route's transformed down output of one H128 output block (one warp) ----
 * The down slice partials summed in slice order (FP64), H128, * svh: the value the route's FMA takes. The partials
 * are loaded first (tc_moe_route_partials: in bounds for every pair of the call, a dead route's never used), so their
 * loads fly while the route's by_pair entry is read. */
template <int slices, bool bf16 = false>
__device__ __forceinline__ void
tc_moe_route_partials(const float *down, int64_t slice_stride, int64_t pair,
		      int64_t first_column, int lane,
		      float (&partial)[slices][TC_MOE_LANE_VALUES])
{
#pragma unroll
	for (int slice = 0; slice < slices; slice++)
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			const int64_t place =
				slice * slice_stride + pair * TC_MOE_HIDDEN +
				first_column + lane + TC_MOE_WARP * index;
			/* research (P4, _db's): one bf16 a route output */
			partial[slice][index] =
				bf16 ? __bfloat162float(__ushort_as_bfloat16(((
					       const uint16_t *)down)[place])) :
				       down[place];
		}
}

/* a route's values of the lane's outputs (lane + 32 index) in registers (the fused combine's, research I3c); round_once
 * (the TensorFold port's down arithmetic, P4f, with the slices' own stores: _s2f): the slice sum rounded once to FP32
 * as the down's SUM_FLOAT stage (tc_moe_down_stage) rounds it, the same value */
template <int slices, bool round_once = false>
__device__ __forceinline__ void
tc_moe_route_value(const float (&partial)[slices][TC_MOE_LANE_VALUES],
		   int64_t first_column, const __half *svh, int lane,
		   double (&value)[TC_MOE_LANE_VALUES])
{
	float scale[TC_MOE_LANE_VALUES];
#pragma unroll
	for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
		scale[index] = __half2float(svh[first_column + lane + TC_MOE_WARP * index]);
#pragma unroll
	for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
		value[index] = partial[0][index];
#pragma unroll
		for (int slice = 1; slice < slices; slice++)
			value[index] = __dadd_rn(value[index], (double)partial[slice][index]);
		if constexpr (round_once)
			value[index] = (double)__double2float_rn(value[index]);
	}
	tc_moe_hadamard(value, lane);
#pragma unroll
	for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
		value[index] = __dmul_rn(value[index], (double)scale[index]);
}

template <int slices, bool round_once = false>
__device__ __forceinline__ void
tc_moe_route_values(const float (&partial)[slices][TC_MOE_LANE_VALUES],
		    int64_t first_column, const __half *svh, int lane,
		    double *values)
{
	double value[TC_MOE_LANE_VALUES];
	tc_moe_route_value<slices, round_once>(partial, first_column, svh, lane,
					       value);
#pragma unroll
	for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
		values[lane + TC_MOE_WARP * index] = value[index];
}

/* research (L5, EXL3_TC_LEAN_INTEGER_DOWN): a route's int64 down sums (the whole intermediate's an output,
 * tc_moe_lane_item's plain store), each times the pair's step and the output's FITQ row scale over the centre
 * denominator in FP64 (the step and row scale's product exact: one rounding an output), then H128, * svh as
 * tc_moe_route_values */
__device__ __forceinline__ void
tc_moe_route_integer_values(const long long (&sums)[TC_MOE_LANE_VALUES],
			    float step, const float *row_scales,
			    int64_t first_column, const __half *svh, int lane,
			    double *values)
{
	const double unit =
		__dmul_rn((double)step, 1.0 / EXL3_FITQ_CENTRE_DENOMINATOR);
	double value[TC_MOE_LANE_VALUES];
#pragma unroll
	for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
		value[index] = __dmul_rn(
			(double)sums[index],
			__dmul_rn(unit,
				  (double)__ldg(row_scales + first_column +
						lane + TC_MOE_WARP * index)));
	tc_moe_hadamard(value, lane);
#pragma unroll
	for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
		values[lane + TC_MOE_WARP * index] = __dmul_rn(
			value[index],
			(double)__half2float(
				svh[first_column + lane + TC_MOE_WARP * index]));
}

static inline size_t tc_moe_combine_shared_bytes(int routes)
{
	return (size_t)routes * (TC_MOE_TRANSFORM * sizeof(double) +
				 sizeof(double) + sizeof(int));
}

#endif
