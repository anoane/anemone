/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_index_scan.cu: the index scan and the exact top 512 after it, one row a block: the HALF form (FP16 keys and
 * queries) and the one-block selection of unit 11a's probe (index_scan_kernels.cuh). Device code only,
 * built once per architecture into the module "ds41f_index_scan".
 *
 * Contract: ds41f_index_scan_records.h; ds41f_geometry.h (the lane orders of queries and key tiles);
 * kernel_mma_common.cuh (the instruction, a bfloat16's value, the device checks). Here:
 *   - Scan without candidates: a block is a group of 4 rows (a warp each) and a segment of the tiles of its longest
 *     row; the rows of one session share each tile, copied once into shared memory (two buffers). With candidates:
 *     a block is a row and a segment of tiles, warp w its tiles w, w + 4, ..; the row's queries in shared
 *     memory. Either way a lane holds its operands A in registers for all its tiles (but in the exact profile on
 *     class 120: index_query_operands). A row's ceil(e / 8) tiles spread over all the grid's segments in whole turns
 *     of 4 (11a: a short row's time is its blocks). Lane 4 g + t loads its 64 bytes of key g, then one instruction
 *     per step and head tile (A: 16 heads by 16 dims of the query; B: the 8 keys), and holds heads g and g + 8 of
 *     both tiles for keys 2 t and 2 t + 1. The butterfly over lane groups (xor 4, 8, 16) gives every lane the
 *     records' tree, addition being commutative; lanes 0 .. 3 store. Batch i11a: within 2e-3 of the row's rms of its
 *     host reference, the same bits at every grid, row group and segment, on both architectures.
 *   - Selection: above 512 entries two histograms of 256 bins find the cut, the high byte of the order key where the
 *     need-th from the top falls, then its low byte; ties_needed of the keys equal to that threshold are taken, the
 *     first in position order. Each warp counts the keys above and at it over its run of whole turns of 256 entries,
 *     a prefix over the warps places its outputs, and it writes its chosen positions in order. A histogram joins
 *     the lanes of a warp that hit one bin with the match instruction; the lowest adds their count (no atomics but
 *     in index_kept_selection and the spans' histograms: integer counts in a warp's own bins, any order the same).
 *     The candidates are the same selection over blocks of 8 scores, a block's key the largest of its 8 order keys.
 *   - A prompt chunk's spans (--index_span_kernels, class 80): the same scores, counts and positions by other
 *     ways round; a group reads four tiles at a time, two stages ahead of the one in use, a warp takes two tiles'
 *     instructions in turn, and a thread keeps the scores of its run as two masks (index_span*).
 *   - Every thread of a block reaches each of its barriers: a block leaves early only as a whole.
 */
#include "engine/library/kernel_mma_common.cuh"

#include "ds41f_index_scan_records.h"
#include "ds41f_index_share_records.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_fp4.cuh"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "engine/program/step_records.h"

#define SCAN_WARPS (DS41F_INDEX_SCAN_THREADS / THREADS_PER_WARP)
#define SELECT_WARPS (DS41F_INDEX_SELECT_THREADS_VALUE / THREADS_PER_WARP)
#define LOAD_BYTES 16u
#define QUERY_LOADS (DS41F_INDEX_QUERIES_ROW_BYTES / LOAD_BYTES)
#define HEAD_TILES 2u                           /* of 16 heads */
#define STEPS 8u                                /* of 16 dims */
#define KEY_LOADS 4u                            /* of a lane's 64 bytes of a key: two steps each */
#define GROUP_ROWS \
	DS41F_INDEX_GROUP_ROWS /* a scan block's rows without candidates: a warp each */
#define GROUP_NO_SLOT UINT32_MAX /* of a group member that has no row */
#define KEY_BUFFERS \
	2u /* key tiles in shared memory without candidates: the present one and the next */
#define TILE_LOADS          \
	(DS41F_TILE_BYTES / \
	 LOAD_BYTES) /* a key tile's 16-byte loads: one a thread */
#define TILE_ROW_LOADS \
	8u /* 16-byte loads of a 128-byte row of shared memory: its 32 banks */
#define RUN_BYTES (KEY_LOADS * LOAD_BYTES)
#define HIGH_HEAD (HIGH_OUTPUT_EVEN_COLUMN - LOW_OUTPUT_EVEN_COLUMN)   /* head g + 8 beside head g in a result */
#define KEYS_PER_TILE DS41F_KEYS_PER_TILE
/* the span forms: a stage of shared memory holds whole key tiles; one is in use, the others are filled ahead */
#define SPAN_TILES DS41F_INDEX_SPAN_TILES
#define SPAN_STAGES DS41F_INDEX_SPAN_STAGES
#define SPAN_PENDING \
	(SPAN_STAGES - 2u) /* whose copies a stage's use awaits not */
#define SPAN_PAIR 2u /* tiles whose instructions a warp takes in turn */
#define KEY_LOAD_STEPS (STEPS / KEY_LOADS)
#define SPAN_MOST_LOADS 4u /* of a segment's scores a thread: a mask of 32 */
#define SPAN_TIE_SHIFT \
	BITS_PER_HALF /* the ties' count above the greater ones' */
#define INDEX_SPAN_ARCHITECTURE 800
#define SELECTED DS41F_SELECTED
#define BINS 256u                               /* of a byte of an order key */
#define BINS_PER_LANE (BINS / THREADS_PER_WARP)
#define KEYS_PER_LOAD 8u                        /* FP16 scores in 16 bytes */
#define HALVES_PER_WORD 2u
#define TURN (THREADS_PER_WARP * KEYS_PER_LOAD)
#define ORDER_SIGN_SHIFT 15u
#define ORDER_LOW_BITS 0x00010001u              /* bit 0 of each half */
#define ORDER_FLIP_NEGATIVE 0x7FFFu             /* with the sign set every bit flips, else the sign alone */
#define HALF_MASK 0xFFFFu
#define EVERY_LANE 0xFFFFFFFFu
#define INDEX_PINNED_KEY HALF_MASK                /* the newest block's: above every finite or infinite score's */
#define INDEX_NOTHING_WRITTEN \
	0xFFFFFFFFu /* -1 of a selection, DS41F_NO_CANDIDATE of candidates */
static_assert(
	GROUP_ROWS == SCAN_WARPS && TILE_LOADS == DS41F_INDEX_SCAN_THREADS &&
		KEY_BUFFERS * DS41F_TILE_BYTES <= DS41F_INDEX_QUERIES_ROW_BYTES,
	"a warp a row; a load a thread; both key buffers in the queries' shared memory");
static_assert(INDEX_NOTHING_WRITTEN == DS41F_NO_CANDIDATE &&
		      (int32_t)INDEX_NOTHING_WRITTEN == DS41F_INDEX_NO_POSITION,
	      "one fill for both outputs");

enum index_lane_head { FIRST_TILE_LOW, FIRST_TILE_HIGH, SECOND_TILE_LOW, SECOND_TILE_HIGH, LANE_HEADS };
enum index_cut_field { CUT_DIGIT, CUT_ABOVE, CUT_FIELDS };

/* Row index of the step area, or NULL at or beyond the step's row_count. The checked modules trap on a position
 * step_records.h forbids (below 0, or from limit, the context limit, on), which also holds e to a session's entries. */
__device__ static __forceinline__ const struct step_row_record *
index_step_row_at(const unsigned char *arena, uint64_t step_offset,
		  uint32_t index, uint32_t limit)
{
	const struct step_block *const step =
		(const struct step_block *)(arena + step_offset);
	const struct step_row_record *const own =
		(const struct step_row_record *)(step + 1) + index;
	LINEAR_DEVICE_CHECK(
		index >= step->row_count ||
		(own->position >= 0 && (uint32_t)own->position < limit));
	return index < step->row_count ? own : NULL;
}

/* The block's row in the step area (row_first rows in: the record's), or NULL at or beyond the step's row_count. */
__device__ static __forceinline__ const struct step_row_record *
index_step_row(const unsigned char *arena, uint64_t step_offset,
	       uint32_t row_first, uint32_t limit)
{
	return index_step_row_at(arena, step_offset, row_first + blockIdx.x,
				 limit);
}

/* The entries of a row that the card holds: every one below e, or its key_share's of them. */
__device__ static __forceinline__ uint32_t
index_row_entries(const struct step_row_record *row, uint32_t ratio,
		  uint32_t key_share)
{
	const uint32_t entries = ((uint32_t)row->position + 1u) / ratio;
	return key_share == 0 ?
		       entries :
		       ds41f_key_share_entries(entries, key_share - 1u);
}

/* relu (+0 for a dot not above 0) times the head's weight. */
__device__ static __forceinline__ float index_weighted(float dot, float weight)
{
    return (dot > 0.0f ? dot : 0.0f) * weight;
}

/* The lane's (r w + r w) + (r w + r w) for key 2 t + odd, then the butterfly and the one rounding to FP16. */
__device__ static __forceinline__ uint32_t index_score_bits(const float dots[HEAD_TILES][ELEMENTS_PER_LANE],
                                                            const float weights[LANE_HEADS], uint32_t odd)
{
    const uint32_t low = LOW_OUTPUT_EVEN_COLUMN + odd;
    float sum = (index_weighted(dots[0][low], weights[FIRST_TILE_LOW]) +
                 index_weighted(dots[0][low + HIGH_HEAD], weights[FIRST_TILE_HIGH])) +
                (index_weighted(dots[1][low], weights[SECOND_TILE_LOW]) +
                 index_weighted(dots[1][low + HIGH_HEAD], weights[SECOND_TILE_HIGH]));
#pragma unroll
    for (uint32_t distance = LANES_PER_LANE_GROUP; distance < THREADS_PER_WARP; distance <<= 1u) {
        sum += __shfl_xor_sync(EVERY_LANE, sum, (int)distance);
    }
    return (uint32_t)__half_as_ushort(__float2half_rn(sum));
}

/* The lane's operands A of every step and head tile for all of a row's tiles. Held in registers: read once a tile
 * from shared memory, they were 8,192 bytes a warp a tile, twice the time of its instructions. The exact profile on
 * class 120 (LINEAR_THREAD_SUMS) emulates the instruction in about 200 registers of its own, which leave no room
 * for these 64, and its time is the emulation's: there each instruction reads its operand A from the row's queries
 * again (shared memory with candidates, the step area without), as before. The same values either way. */
struct index_query_operands {
#if LINEAR_THREAD_SUMS
	const uint4 *row_queries;
	uint32_t lane;
#else
	uint4 held[HEAD_TILES][STEPS];
#endif
};

__device__ static __forceinline__ void
index_lane_queries(const uint4 *row_queries, uint32_t lane,
		   struct index_query_operands *operands)
{
#if LINEAR_THREAD_SUMS
	operands->row_queries = row_queries;
	operands->lane = lane;
#else
#pragma unroll
	for (uint32_t head_tile = 0; head_tile < HEAD_TILES; head_tile++) {
#pragma unroll
		for (uint32_t step = 0; step < STEPS; step++) {
			operands->held[head_tile][step] =
				row_queries[(head_tile * STEPS + step) *
						    THREADS_PER_WARP +
					    lane];
		}
	}
#endif
}

__device__ static __forceinline__ uint4
index_lane_query(const struct index_query_operands &operands,
		 uint32_t head_tile, uint32_t step)
{
#if LINEAR_THREAD_SUMS
	return operands
		.row_queries[(head_tile * STEPS + step) * THREADS_PER_WARP +
			     operands.lane];
#else
	return operands.held[head_tile][step];
#endif
}

/* The tile's 16 instructions: the lane's dots of both head tiles with the keys of its key_loads (A: 16 heads by 16
 * dims of the query; B: the 8 keys), steps in ascending order from the +0 the caller set. */
__device__ static __forceinline__ void
index_tile_dots(const uint4 key_loads[KEY_LOADS],
		const struct index_query_operands &lane_queries,
		float dots[HEAD_TILES][ELEMENTS_PER_LANE])
{
#pragma unroll
	for (uint32_t step = 0; step < STEPS; step++) {
		const uint4 pair = key_loads[step * KEY_LOADS / STEPS];
		const bool is_odd = (step & 1u) != 0;
#pragma unroll
		for (uint32_t head_tile = 0; head_tile < HEAD_TILES;
		     head_tile++) {
			const uint4 query =
				index_lane_query(lane_queries, head_tile, step);
			const uint32_t operand[REGISTERS_PER_OPERAND_A] = {
				query.x, query.y, query.z, query.w
			};
			linear_tensor_core<LINEAR_FORM_CODES>(
				dots[head_tile], operand,
				is_odd ? pair.z : pair.x,
				is_odd ? pair.w :
					 pair.y); /* the 16-bit-float form */
		}
	}
}

/* The scores of the lane's keys 2 t and 2 t + 1 of a tile (-inf at or beyond the extent), stored by lane group 0 at
 * place (the entry, without candidates). Every lane of the warp takes part in the butterfly. */
__device__ static __forceinline__ void
index_tile_store(uint32_t *score_pairs,
		 const float dots[HEAD_TILES][ELEMENTS_PER_LANE],
		 const float weights[LANE_HEADS], uint32_t place,
		 uint32_t entry, uint32_t extent, uint32_t lane_group)
{
	const uint32_t even = index_score_bits(dots, weights, 0),
		       odd = index_score_bits(dots, weights, 1);
	if (lane_group == 0) {
		score_pairs[place / HALVES_PER_WORD] =
			(entry < extent ? even :
					  DS41F_INDEX_NEGATIVE_INFINITY_VALUE) |
			(entry + 1u < extent ?
				 odd :
				 DS41F_INDEX_NEGATIVE_INFINITY_VALUE)
				<< BITS_PER_HALF;
	}
}

/* The row's four weights of the lane's heads g, g + 8, 16 + g and 24 + g. */
__device__ static __forceinline__ void
index_lane_weights(const uint16_t *weight_bits, float weights[LANE_HEADS])
{
	weights[FIRST_TILE_LOW] = linear_bfloat16_value(weight_bits[0]);
	weights[FIRST_TILE_HIGH] =
		linear_bfloat16_value(weight_bits[OUTPUTS_PER_HALF_TILE]);
	weights[SECOND_TILE_LOW] =
		linear_bfloat16_value(weight_bits[OUTPUTS_PER_TILE]);
	weights[SECOND_TILE_HIGH] = linear_bfloat16_value(
		weight_bits[OUTPUTS_PER_TILE + OUTPUTS_PER_HALF_TILE]);
}

/* Where a key tile's 16-byte load k lies in shared memory: its 128-byte row, its column XOR the row's low bits. The
 * 8 lanes of a quarter warp that read their keys' runs (load g 16 + t 4 + i of lane 4 g + t) then meet 8 different
 * bank groups, not 2; the bytes, and so the registers, are the same. */
__device__ static __forceinline__ uint32_t index_tile_slot(uint32_t load)
{
	const uint32_t row = load / TILE_ROW_LOADS;
	return row * TILE_ROW_LOADS +
	       ((load % TILE_ROW_LOADS) ^ (row % TILE_ROW_LOADS));
}

/* Thread i's 16 bytes of a 2,048-byte key tile into its slot in shared memory, past L1 (cp.async.cg); then the
 * group's commit and the wait for all but `pending` groups. */
__device__ static __forceinline__ void
index_tile_copy(uint32_t shared_tile, const unsigned char *tile)
{
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(
			     shared_tile +
			     index_tile_slot(threadIdx.x) * LOAD_BYTES),
		     "l"(tile + threadIdx.x * LOAD_BYTES)
		     : "memory");
}

__device__ static __forceinline__ void index_copies_commit(void)
{
	asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int pending>
__device__ static __forceinline__ void index_copies_wait(void)
{
	asm volatile("cp.async.wait_group %0;\n" ::"n"(pending) : "memory");
}

/* 16-byte load `load` of an FP16 key as the key's record holds it: the word of its 8 codes and its scale's byte. */
struct index_key_codes {
	uint32_t codes, scale;
};

__device__ static __forceinline__ struct index_key_codes
index_record_codes(const unsigned char *key, uint32_t load)
{
	return { ((const uint32_t *)key)[load],
		 key[DS41F_KEY_FP4_CODES_BYTES + load % KEY_LOADS] };
}

/* Thread i's load of a tile of records: the FP16 tile's load i. */
__device__ static __forceinline__ struct index_key_codes
index_tile_codes(const unsigned char *keys, uint32_t tile)
{
	return index_record_codes(
		keys + ((size_t)tile * KEYS_PER_TILE +
			threadIdx.x / (LANES_PER_LANE_GROUP * KEY_LOADS)) *
				DS41F_KEY_FP4_BYTES,
		threadIdx.x % (LANES_PER_LANE_GROUP * KEY_LOADS));
}

/* Where a lane's keys lie from a session's tiles on: its run of key lane_group, or that key's record. */
template <bool records>
__device__ static __forceinline__ uint32_t
index_lane_offset(uint32_t lane_group, uint32_t lane_place)
{
	return records ? lane_group * DS41F_KEY_FP4_BYTES :
			 lane_group * DS41F_KEY_BYTES + lane_place * RUN_BYTES;
}

/* The lane's 64 bytes of a tile's key from its record, keys the session's tiles and the lane's offset. */
__device__ static __forceinline__ void
index_lane_records(const unsigned char *keys, uint32_t tile,
		   uint32_t lane_place, uint4 key_loads[KEY_LOADS])
{
	const unsigned char *const key =
		keys + (size_t)tile * KEYS_PER_TILE * DS41F_KEY_FP4_BYTES;
#pragma unroll
	for (uint32_t load = 0; load < KEY_LOADS; load++) {
		const struct index_key_codes own =
			index_record_codes(key, lane_place * KEY_LOADS + load);
		key_loads[load] = fp4_key_halves(own.codes, own.scale);
	}
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == INDEX_SPAN_ARCHITECTURE
/* Copies key tiles first .. first + SPAN_TILES - 1 into a stage, a load a thread and tile. Every thread issues every
 * copy; from tile end on one of no bytes, which fills its slot with zeros (PTX ISA, cp.async). */
__device__ static __forceinline__ void
index_span_copy(uint4 *stage, const uint4 *keys, uint32_t first, uint32_t end)
{
	const uint32_t address = (uint32_t)__cvta_generic_to_shared(stage);
#pragma unroll
	for (uint32_t tile = 0; tile < SPAN_TILES; tile++) {
		const uint32_t load = tile * TILE_LOADS + threadIdx.x;
		const bool is_held = first + tile < end;
		const uint4 *const source =
			keys + (is_held ? first * TILE_LOADS + load : 0u);
		asm volatile(
			"cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(
				address + LOAD_BYTES * index_tile_slot(load)),
			"l"(source), "r"(is_held ? LOAD_BYTES : 0u)
			: "memory");
	}
	index_copies_commit();
}

/* The scores of tiles first and first + 1 of the warp's row: index_tile_dots and index_tile_store of each, their
 * instructions in turn; a tile's own steps keep their order. A tile from `blocks` on stores nothing, but its lanes
 * take part in the shuffles. */
__device__ static __forceinline__ void
index_span_pair(const uint4 *stage, const struct index_query_operands &queries,
		const float weights[LANE_HEADS], uint32_t *scores,
		uint32_t lane, uint32_t first, uint32_t blocks, uint32_t extent)
{
	float dots[SPAN_PAIR][HEAD_TILES][ELEMENTS_PER_LANE] = {};
#pragma unroll
	for (uint32_t load = 0; load < KEY_LOADS; load++) {
		uint4 keys[SPAN_PAIR];
#pragma unroll
		for (uint32_t tile = 0; tile < SPAN_PAIR; tile++)
			keys[tile] =
				stage[tile * TILE_LOADS +
				      index_tile_slot(lane * KEY_LOADS + load)];
#pragma unroll
		for (uint32_t odd = 0; odd < KEY_LOAD_STEPS; odd++) {
#pragma unroll
			for (uint32_t head_tile = 0; head_tile < HEAD_TILES;
			     head_tile++) {
				const uint4 query = index_lane_query(
					queries, head_tile,
					KEY_LOAD_STEPS * load + odd);
				const uint32_t
					operand[REGISTERS_PER_OPERAND_A] = {
						query.x, query.y, query.z,
						query.w
					};
#pragma unroll
				for (uint32_t tile = 0; tile < SPAN_PAIR;
				     tile++) {
					const uint4 pair = keys[tile];
					linear_tensor_core<LINEAR_FORM_CODES>(
						dots[tile][head_tile], operand,
						odd != 0 ? pair.z : pair.x,
						odd != 0 ? pair.w : pair.y);
				}
			}
		}
	}
#pragma unroll
	for (uint32_t tile = 0; tile < SPAN_PAIR; tile++) {
		const uint32_t entry =
			(first + tile) * KEYS_PER_TILE +
			(lane % LANES_PER_LANE_GROUP) * COLUMNS_PER_LANE;
		const uint32_t lane_group =
			first + tile < blocks ? lane / LANES_PER_LANE_GROUP :
						1u; /* no writer */
		index_tile_store(scores, dots[tile], weights, entry, entry,
				 extent, lane_group);
	}
}

/* index_scan_group's work for four rows of one session, all of them live: the segment's tiles, whole stages of them,
 * SPAN_STAGES - 1 stages of copies in flight. A stage is used behind the block's barrier, by which every thread has
 * waited for its own copies into it, and filled again behind the next, by which every warp is done with it. */
__device__ static __forceinline__ void
index_span_group(const struct ds41f_index_scan_arguments_record &arguments,
		 unsigned char *arena, uint4 *stage, uint32_t row,
		 uint32_t slot, uint32_t most, uint32_t extent)
{
	constexpr uint32_t stage_loads = SPAN_TILES * TILE_LOADS;
	static_assert(
		SPAN_TILES % SPAN_PAIR == 0 && SPAN_STAGES > 1u,
		"whole pairs of tiles; a stage to fill beside the one in use");
	const uint32_t lane = threadIdx.x % THREADS_PER_WARP;
	const uint32_t segment = (most + SPAN_TILES * gridDim.y - 1u) /
				 (SPAN_TILES * gridDim.y) * SPAN_TILES;
	const uint32_t first = segment * blockIdx.y,
		       end = min(first + segment, most);
	if (first >= end)
		return; /* the whole block */
	const uint4 *const keys =
		(const uint4 *)(arena + arguments.keys_offset +
				arguments.keys_session_stride * slot);
	uint32_t *const scores =
		(uint32_t *)(arena + arguments.scores_offset) +
		(size_t)row * arguments.entry_capacity / HALVES_PER_WORD;
	struct index_query_operands queries;
	float weights[LANE_HEADS];
	index_lane_queries((const uint4 *)(arena + arguments.queries_offset) +
				   row * QUERY_LOADS,
			   lane, &queries);
	index_lane_weights(
		(const uint16_t *)(arena + arguments.weights_offset) +
			row * DS41F_INDEX_HEADS + lane / LANES_PER_LANE_GROUP,
		weights);
#pragma unroll
	for (uint32_t ahead = 0; ahead < SPAN_STAGES - 1u; ahead++)
		index_span_copy(stage + ahead * stage_loads, keys,
				first + ahead * SPAN_TILES, end);
	const uint32_t blocks = (extent + KEYS_PER_TILE - 1u) / KEYS_PER_TILE;
	uint32_t used = 0;
	for (uint32_t tile = first; tile < end; tile += SPAN_TILES) {
		index_copies_wait<(int)SPAN_PENDING>();
		__syncthreads();
		const uint32_t filled = used != 0 ? used - 1u :
						    SPAN_STAGES - 1u;
		index_span_copy(stage + filled * stage_loads, keys,
				tile + (SPAN_STAGES - 1u) * SPAN_TILES, end);
#pragma unroll
		for (uint32_t pair = 0; pair < SPAN_TILES; pair += SPAN_PAIR)
			index_span_pair(stage + used * stage_loads +
						pair * TILE_LOADS,
					queries, weights, scores, lane,
					tile + pair, blocks, extent);
		used = used + 1u == SPAN_STAGES ? 0u : used + 1u;
	}
	index_copies_wait<0>();
}
#endif

/* Without candidates (ds41f_index_scan_records.h): the block's warps are GROUP_ROWS rows, launch row
 * blockIdx.x GROUP_ROWS + warp, stepping together through one segment of the tiles of the group's longest row. When
 * the group's rows are one session's, each tile goes once into shared memory (two buffers, the next tile's copy in
 * flight while the present one is used) and serves all of them: a block reads a key once for four rows, not once a
 * row, from L2. Else each warp reads its own row's keys. A row's scores are index_scan_entry's a row: the same
 * instructions on the same operands, the same store, no tile from ceil(e / 8) on written.
 * With records each thread turns one 16-byte load of the shared tile into FP16 for all four rows, the next tile's codes
 * loading while the present one is used; the barrier behind that also keeps the last tile's readers, done before it,
 * apart from the next one's writers. With spans four live rows of one session go by index_span_group. */
template <bool records, bool spans = false>
__device__ static __forceinline__ void
index_scan_group(const struct ds41f_index_scan_arguments_record &arguments,
		 unsigned char *arena, uint4 *stage)
{
	__shared__ uint32_t group_tiles[GROUP_ROWS], group_slots[GROUP_ROWS];
	const uint32_t warp = threadIdx.x / THREADS_PER_WARP,
		       lane = threadIdx.x % THREADS_PER_WARP;
	const uint32_t lane_group = lane / LANES_PER_LANE_GROUP,
		       lane_place = lane % LANES_PER_LANE_GROUP;
	const uint32_t launch_row = blockIdx.x * GROUP_ROWS + warp;
	/* the last group's warps from the launch's row_count on hold no row, though the step may hold more rows */
	const struct step_row_record *const row =
		launch_row < arguments.row_count ?
			index_step_row_at(arena, arguments.step_offset,
					  arguments.row_first + launch_row,
					  arguments.context_token_limit) :
			NULL;
	LINEAR_DEVICE_CHECK(blockDim.x == DS41F_INDEX_SCAN_THREADS &&
			    (row == NULL ||
			     row->session_slot < arguments.session_capacity));
	const uint32_t extent =
		row != NULL ? index_row_entries(row, arguments.ratio,
						arguments.key_share) :
			      0u;
	const uint32_t blocks = extent / KEYS_PER_TILE +
				(extent % KEYS_PER_TILE != 0 ? 1u : 0u);
	if (lane == 0) {
		group_tiles[warp] = blocks;
		group_slots[warp] = row != NULL ? row->session_slot :
						  GROUP_NO_SLOT;
	}
	__syncthreads();
	uint32_t most = 0, slot = GROUP_NO_SLOT;
	bool is_shared = true;
#pragma unroll
	for (uint32_t member = 0; member < GROUP_ROWS; member++) {
		most = group_tiles[member] > most ? group_tiles[member] : most;
		const uint32_t member_slot = group_slots[member];
		is_shared = is_shared &&
			    (member_slot == GROUP_NO_SLOT ||
			     slot == GROUP_NO_SLOT || member_slot == slot);
		slot = slot == GROUP_NO_SLOT ? member_slot : slot;
	}
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == INDEX_SPAN_ARCHITECTURE
	if (spans && is_shared &&
	    group_slots[GROUP_ROWS - 1u] != GROUP_NO_SLOT) {
		index_span_group(arguments, arena, stage, launch_row, slot,
				 most, extent);
		return;
	}
#endif
	const uint32_t segment = (most + gridDim.y - 1u) / gridDim.y;
	const uint32_t first_tile = blockIdx.y * segment;
	if (first_tile >= most) {
		return; /* the whole block: most is the block's */
	}
	const uint32_t end_tile =
		most - first_tile < segment ? most : first_tile + segment;
	struct index_query_operands lane_queries = {};
	float weights[LANE_HEADS] = {};
	uint32_t *score_pairs = NULL;
	const unsigned char *own_keys = NULL;
	struct index_key_codes held = {}; /* of the next tile */
	if (row != NULL) {
		index_lane_queries(
			(const uint4 *)(arena + arguments.queries_offset) +
				(size_t)launch_row * QUERY_LOADS,
			lane, &lane_queries);
		index_lane_weights(
			(const uint16_t *)(arena + arguments.weights_offset) +
				(size_t)launch_row * DS41F_INDEX_HEADS +
				lane_group,
			weights);
		own_keys = arena + arguments.keys_offset +
			   (uint64_t)row->session_slot *
				   arguments.keys_session_stride +
			   index_lane_offset<records>(lane_group, lane_place);
		score_pairs = (uint32_t *)(arena + arguments.scores_offset +
					   (size_t)launch_row *
						   arguments.entry_capacity *
						   DS41F_INDEX_SCORE_BYTES);
	}
	const unsigned char *const session_tiles =
		arena + arguments.keys_offset +
		(uint64_t)slot * arguments.keys_session_stride;
	const uint32_t stage_address =
		(uint32_t)__cvta_generic_to_shared(stage);
	if (is_shared && records) {
		held = index_tile_codes(session_tiles, first_tile);
	} else if (is_shared) {
		index_tile_copy(stage_address,
				session_tiles +
					(size_t)first_tile * DS41F_TILE_BYTES);
		index_copies_commit();
	}
	for (uint32_t tile = first_tile; tile < end_tile; tile++) {
		const uint32_t buffer = (tile - first_tile) % KEY_BUFFERS;
		if (is_shared && records) {
			const struct index_key_codes present = held;
			if (tile + 1u < end_tile)
				held = index_tile_codes(session_tiles,
							tile + 1u);
			stage[buffer * TILE_LOADS +
			      index_tile_slot(threadIdx.x)] =
				fp4_key_halves(present.codes, present.scale);
			__syncthreads(); /* the present tile's bytes, all of them */
		} else if (is_shared) {
			if (tile + 1u < end_tile) {
				index_tile_copy(
					stage_address + (buffer ^
							 1u) * DS41F_TILE_BYTES,
					session_tiles +
						(size_t)(tile + 1u) *
							DS41F_TILE_BYTES);
				index_copies_commit();
				index_copies_wait<1>();
			} else {
				index_copies_wait<0>();
			}
			__syncthreads(); /* the present tile's bytes, all of them */
		}
		if (row != NULL && tile < blocks) {
			const uint32_t run_first =
				(lane_group * DS41F_KEY_BYTES +
				 lane_place * RUN_BYTES) /
				LOAD_BYTES;
			const uint4 *const run =
				(const uint4 *)(own_keys +
						(size_t)tile *
							DS41F_TILE_BYTES);
			uint4 key_loads[KEY_LOADS];
			float dots[HEAD_TILES][ELEMENTS_PER_LANE] = { { 0.0f } };
			if (records && !is_shared)
				index_lane_records(own_keys, tile, lane_place,
						   key_loads);
#pragma unroll
			for (uint32_t load = 0;
			     (!records || is_shared) && load < KEY_LOADS;
			     load++) {
				key_loads[load] =
					records || is_shared ?
						stage[buffer * TILE_LOADS +
						      index_tile_slot(run_first +
								      load)] :
						run[load];
			}
			index_tile_dots(key_loads, lane_queries, dots);
			const uint32_t entry = tile * KEYS_PER_TILE +
					       lane_place * COLUMNS_PER_LANE;
			index_tile_store(score_pairs, dots, weights, entry,
					 entry, extent, lane_group);
		}
		if (is_shared && !records) {
			__syncthreads(); /* every warp done with the buffer the next copy overwrites */
		}
	}
}

/* With candidates: grid (rows, segments), a block a row, warp w its tiles w, w + 4, ..; 128 threads, 8,192 bytes of
 * dynamic shared memory: the row's queries. Without: grid (ceil(rows / GROUP_ROWS), segments), index_scan_group, the
 * shared memory two key-tile buffers. */
template <bool records>
__device__ static __forceinline__ void
index_scan_rows(struct ds41f_index_scan_arguments_record arguments,
		unsigned char *arena)
{
	extern __shared__ uint4 queries[];
	/* a single row has no other to share its keys with: its warps share the
	 * queries, as they do with candidates, and take every tile in turn */
#if !defined(__CUDA_ARCH_FEAT_SM120_ALL)
	const bool direct = !records && arguments.row_count == 1u &&
			    arguments.candidates_offset ==
				    DS41F_INDEX_NO_CANDIDATES;
#else
	const bool direct = false;
#endif
	if (!direct &&
	    arguments.candidates_offset == DS41F_INDEX_NO_CANDIDATES) {
		index_scan_group<records>(arguments, arena, queries);
		return;
	}
	const uint32_t warp = threadIdx.x / THREADS_PER_WARP,
		       lane = threadIdx.x % THREADS_PER_WARP;
	const uint32_t lane_group = lane / LANES_PER_LANE_GROUP,
		       lane_place = lane % LANES_PER_LANE_GROUP;
	const struct step_row_record *const row = index_step_row(
		arena, arguments.step_offset, arguments.row_first,
		arguments.context_token_limit);
	LINEAR_DEVICE_CHECK(blockDim.x == DS41F_INDEX_SCAN_THREADS &&
			    (row == NULL ||
			     row->session_slot < arguments.session_capacity));
	if (row == NULL) {
		return;
	}
	const uint32_t extent = index_row_entries(row, arguments.ratio,
						  arguments.key_share);
	const uint32_t blocks = extent / KEYS_PER_TILE +
				(extent % KEYS_PER_TILE != 0 ? 1u : 0u);
	const uint32_t *const kept =
		direct ? NULL :
			 (const uint32_t *)(arena +
					    arguments.candidates_offset) +
				 (size_t)blockIdx.x * DS41F_CANDIDATE_BLOCKS;
	const uint32_t tile_count = !direct && blocks > DS41F_CANDIDATE_BLOCKS ?
					    DS41F_CANDIDATE_BLOCKS :
					    blocks;
	const uint32_t row_warps =
		gridDim.y *
		SCAN_WARPS; /* every segment takes a share of a row, a short one too */
	const uint32_t segment =
		(tile_count + row_warps - 1u) / row_warps * SCAN_WARPS;
	const uint32_t first_tile = blockIdx.y * segment;
	if (first_tile >= tile_count) {
		return;
	}
	const uint32_t end_tile = tile_count - first_tile < segment ?
					  tile_count :
					  first_tile + segment;
	const uint4 *const source =
		(const uint4 *)(arena + arguments.queries_offset) +
		(size_t)blockIdx.x * QUERY_LOADS;
	float weights[LANE_HEADS];
	index_lane_weights(
		(const uint16_t *)(arena + arguments.weights_offset) +
			(size_t)blockIdx.x * DS41F_INDEX_HEADS + lane_group,
		weights);
	const unsigned char *const keys =
		arena + arguments.keys_offset +
		(uint64_t)row->session_slot * arguments.keys_session_stride +
		index_lane_offset<records>(lane_group, lane_place);
	uint32_t *const score_pairs =
		(uint32_t *)(arena + arguments.scores_offset +
			     (size_t)blockIdx.x * arguments.entry_capacity *
				     DS41F_INDEX_SCORE_BYTES);
	for (uint32_t load = threadIdx.x; load < QUERY_LOADS;
	     load += blockDim.x) {
		queries[load] = source[load];
	}
	__syncthreads();
	struct index_query_operands lane_queries;
	index_lane_queries(queries, lane, &lane_queries);
	for (uint32_t tile = first_tile + warp; tile < end_tile;
	     tile += SCAN_WARPS) {
		const uint32_t key_tile =
			direct ? tile : kept[tile]; /* the k-th kept block */
		LINEAR_DEVICE_CHECK(key_tile < blocks);
		const uint4 *const run =
			(const uint4 *)(keys +
					(size_t)key_tile * DS41F_TILE_BYTES);
		uint4 key_loads[KEY_LOADS];
		float dots[HEAD_TILES][ELEMENTS_PER_LANE] = { { 0.0f } };
		if (records)
			index_lane_records(keys, key_tile, lane_place,
					   key_loads);
#pragma unroll
		for (uint32_t load = 0; !records && load < KEY_LOADS; load++) {
			key_loads[load] = run[load];
		}
		index_tile_dots(key_loads, lane_queries, dots);
		index_tile_store(score_pairs, dots, weights,
				 tile * KEYS_PER_TILE +
					 lane_place * COLUMNS_PER_LANE,
				 key_tile * KEYS_PER_TILE +
					 lane_place * COLUMNS_PER_LANE,
				 extent, lane_group);
	}
}

extern "C" __global__ void
index_scan_entry(struct ds41f_index_scan_arguments_record arguments,
		 unsigned char *arena)
{
	index_scan_rows<false>(arguments, arena);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == INDEX_SPAN_ARCHITECTURE
/* index_scan_entry without candidates, its groups by index_span_group: DS41F_INDEX_SPAN_SHARED_BYTES of dynamic shared
 * memory, the stages. */
extern "C" __global__ void
index_span_scan(struct ds41f_index_scan_arguments_record arguments,
		unsigned char *arena)
{
	extern __shared__ uint4 stages[];
	static_assert(DS41F_INDEX_SPAN_SHARED_BYTES ==
				      SPAN_STAGES * SPAN_TILES * TILE_LOADS *
					      LOAD_BYTES &&
			      DS41F_INDEX_SPAN_SHARED_BYTES >=
				      KEY_BUFFERS * DS41F_TILE_BYTES,
		      "the stages, or the two tiles of the other groups");
	LINEAR_DEVICE_CHECK(arguments.candidates_offset ==
			    DS41F_INDEX_NO_CANDIDATES);
	index_scan_group<false, true>(arguments, arena, stages);
}
#endif

/* --index_keys_fp4's: the keys as FP4 records (ds41f_index_scan_records.h). */
extern "C" __global__ void
index_scan_records_entry(struct ds41f_index_scan_arguments_record arguments,
			 unsigned char *arena)
{
	index_scan_rows<true>(arguments, arena);
}

/* ---- the selection ---- */

/* Scores base .. base + 7 of a row (base a multiple of 8) as order keys; bit k of the answer: base + k < count. */
__device__ static __forceinline__ uint32_t index_order_keys(const uint16_t *scores, uint32_t count, uint32_t base,
                                                           uint32_t keys[KEYS_PER_LOAD])
{
    const uint4 load = base < count ? *(const uint4 *)(scores + base) : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t pairs[KEYS_PER_LOAD / HALVES_PER_WORD] = {load.x, load.y, load.z, load.w};
#pragma unroll
    for (uint32_t key = 0; key < KEYS_PER_LOAD; key++) {
        const uint32_t pair = pairs[key / HALVES_PER_WORD];
        const uint32_t ordered = pair ^ (((pair >> ORDER_SIGN_SHIFT) & ORDER_LOW_BITS) * ORDER_FLIP_NEGATIVE |
                                         HALF_SIGN_MASK);
        keys[key] = (ordered >> (key % HALVES_PER_WORD * BITS_PER_HALF)) & HALF_MASK;
    }
    const uint32_t held = base >= count ? 0u : count - base < KEYS_PER_LOAD ? count - base : KEYS_PER_LOAD;
    return (1u << held) - 1u;
}

/* The keys of blocks base .. base + 7 of 8 scores each: a block's the largest of its order keys (an order key keeps
 * the order), the pinned block's above every score's; bit k of the answer: base + k < count. */
__device__ static __forceinline__ uint32_t index_block_keys(const uint16_t *scores, uint32_t count, uint32_t base,
                                                           uint32_t pinned, uint32_t keys[KEYS_PER_LOAD])
{
#pragma unroll
    for (uint32_t key = 0; key < KEYS_PER_LOAD; key++) {
        uint32_t scores_of_block[KEYS_PER_LOAD], largest = 0;
        const uint32_t block = base + key;
        (void)index_order_keys(scores, block < count ? (block + 1u) * KEYS_PER_TILE : 0u, block * KEYS_PER_TILE,
                               scores_of_block);
#pragma unroll
        for (uint32_t entry = 0; entry < KEYS_PER_TILE; entry++) {
            largest = scores_of_block[entry] > largest ? scores_of_block[entry] : largest;
        }
        keys[key] = block == pinned ? INDEX_PINNED_KEY : largest;
    }
    const uint32_t held = base >= count ? 0u : count - base < KEYS_PER_LOAD ? count - base : KEYS_PER_LOAD;
    return (1u << held) - 1u;
}

/* The keys of elements base .. base + 7: blocks with is_block, else scores. */
template <bool is_block>
__device__ static __forceinline__ uint32_t index_element_keys(const uint16_t *scores, uint32_t count, uint32_t base,
                                                             uint32_t pinned, uint32_t keys[KEYS_PER_LOAD])
{
    return is_block ? index_block_keys(scores, count, base, pinned, keys) : index_order_keys(scores, count, base, keys);
}

/* An exclusive prefix over the lanes of a warp, *total of all of them; every lane calls it. */
__device__ static __forceinline__ uint32_t index_lanes_before(uint32_t value, uint32_t lane, uint32_t *total)
{
    uint32_t sum = value;
#pragma unroll
    for (uint32_t distance = 1; distance < THREADS_PER_WARP; distance <<= 1u) {
        const uint32_t below = __shfl_up_sync(EVERY_LANE, sum, distance);
        sum += lane >= distance ? below : 0u;
    }
    *total = __shfl_sync(EVERY_LANE, sum, (int)(THREADS_PER_WARP - 1u));
    return sum - value;
}

/* The shared memory of a selection's block. */
struct index_select_shared {
    uint32_t warp_bins[SELECT_WARPS][BINS], bins[BINS], cut[CUT_FIELDS], warp_greater[SELECT_WARPS];
    uint32_t warp_ties[SELECT_WARPS], outputs_before[SELECT_WARPS], ties_before[SELECT_WARPS];
};

/* bins[d]: the elements whose order key has byte d at shift (8: the high byte; 0: the low byte, of the keys whose
 * high byte is high). Every thread of the block calls it. */
template <bool is_block>
__device__ static __forceinline__ void index_histogram(const uint16_t *scores, uint32_t count, uint32_t pinned,
                                                       uint32_t shift, uint32_t high, struct index_select_shared *own)
{
    const uint32_t lane = threadIdx.x % THREADS_PER_WARP, warp = threadIdx.x / THREADS_PER_WARP;
    for (uint32_t bin = lane; bin < BINS; bin += THREADS_PER_WARP) {
        own->warp_bins[warp][bin] = 0;
    }
    __syncwarp();
    for (uint32_t first = 0; first < count; first += blockDim.x * KEYS_PER_LOAD) {     /* the same turns everywhere */
        uint32_t keys[KEYS_PER_LOAD];
        const uint32_t present =
            index_element_keys<is_block>(scores, count, first + threadIdx.x * KEYS_PER_LOAD, pinned, keys);
#pragma unroll
        for (uint32_t key = 0; key < KEYS_PER_LOAD; key++) {
            const uint32_t digit = (keys[key] >> shift) & BYTE_MASK;
            const bool wanted = ((present >> key) & 1u) != 0 && (shift != 0 || keys[key] >> BITS_PER_BYTE == high);
            const uint32_t peers = __match_any_sync(EVERY_LANE, wanted ? digit : BINS);
            if (wanted && (peers & ((1u << lane) - 1u)) == 0) {
                own->warp_bins[warp][digit] += (uint32_t)__popc(peers);
            }
            __syncwarp();
        }
    }
    __syncthreads();
    for (uint32_t bin = threadIdx.x; bin < BINS; bin += blockDim.x) {
        uint32_t total = 0;
        for (uint32_t other = 0; other < SELECT_WARPS; other++) {
            total += own->warp_bins[other][bin];
        }
        own->bins[bin] = total;
    }
    __syncthreads();
}

/* Warp 0: the bin where `need` elements counted from the top are reached (the bins hold at least need), and the
 * count above it; the lane whose bins reach it writes them. */
__device__ static __forceinline__ void index_cut(const uint32_t *bins, uint32_t need, uint32_t cut[CUT_FIELDS])
{
    const uint32_t lane = threadIdx.x % THREADS_PER_WARP;
    uint32_t lane_sum = 0, total = 0;
    for (uint32_t bin = 0; bin < BINS_PER_LANE; bin++) {
        lane_sum += bins[BINS - 1u - lane * BINS_PER_LANE - bin];
    }
    uint32_t above = index_lanes_before(lane_sum, lane, &total);
    for (uint32_t bin = 0; above < need && need <= above + lane_sum && bin < BINS_PER_LANE; bin++) {
        const uint32_t digit = BINS - 1u - lane * BINS_PER_LANE - bin;
        if (above + bins[digit] >= need) {
            cut[CUT_DIGIT] = digit;
            cut[CUT_ABOVE] = above;
            break;
        }
        above += bins[digit];
    }
}

/* The top `need` of `count` elements by key descending, then number ascending, written ascending as `capacity`
 * words: each element's number, or through kept (with candidates) the entry it stands for; then the fill, all ones
 * (-1, DS41F_NO_CANDIDATE). Above capacity elements two histograms find the cut, else every one is taken.
 * Every thread of the block calls it. */
template <bool is_block>
__device__ static __forceinline__ void index_top_written(const uint16_t *scores, uint32_t count, uint32_t need,
                                                         uint32_t pinned, const uint32_t *kept, uint32_t capacity,
                                                         uint32_t *written, struct index_select_shared *own)
{
    const uint32_t lane = threadIdx.x % THREADS_PER_WARP, warp = threadIdx.x / THREADS_PER_WARP;
    uint32_t threshold = 0, ties_needed = capacity;     /* capacity or fewer elements: every one of them */
    if (count > capacity) {
        index_histogram<is_block>(scores, count, pinned, BITS_PER_BYTE, 0, own);
        if (warp == 0) {
            index_cut(own->bins, need, own->cut);
        }
        __syncthreads();
        const uint32_t high = own->cut[CUT_DIGIT], above_high = own->cut[CUT_ABOVE];
        index_histogram<is_block>(scores, count, pinned, 0, high, own);   /* its barriers pass before cut changes */
        if (warp == 0) {
            index_cut(own->bins, need - above_high, own->cut);
        }
        __syncthreads();
        threshold = high << BITS_PER_BYTE | own->cut[CUT_DIGIT];
        ties_needed = need - above_high - own->cut[CUT_ABOVE];
    }
    const uint32_t run = (count / SELECT_WARPS / TURN + 1u) * TURN, first = warp * run;
    uint32_t greater = 0, ties = 0;
    for (uint32_t base = first + lane * KEYS_PER_LOAD; base < first + run; base += TURN) {
        uint32_t keys[KEYS_PER_LOAD];
        const uint32_t present = index_element_keys<is_block>(scores, count, base, pinned, keys);
#pragma unroll
        for (uint32_t key = 0; key < KEYS_PER_LOAD; key++) {
            greater += ((present >> key) & 1u) != 0 && keys[key] > threshold ? 1u : 0u;
            ties += ((present >> key) & 1u) != 0 && keys[key] == threshold ? 1u : 0u;
        }
    }
    greater = __reduce_add_sync(EVERY_LANE, greater);
    ties = __reduce_add_sync(EVERY_LANE, ties);
    if (lane == 0) {
        own->warp_greater[warp] = greater;
        own->warp_ties[warp] = ties;
    }
    __syncthreads();
    if (warp == 0) {                                    /* a warp takes the first of the ties still needed */
        uint32_t total = 0;
        const uint32_t before = index_lanes_before(own->warp_ties[lane], lane, &total);
        const uint32_t left = ties_needed > before ? ties_needed - before : 0u;
        own->ties_before[lane] = before;
        own->outputs_before[lane] = index_lanes_before(
            own->warp_greater[lane] + (left < own->warp_ties[lane] ? left : own->warp_ties[lane]), lane, &total);
    }
    __syncthreads();
    uint32_t outputs_done = own->outputs_before[warp], ties_done = own->ties_before[warp];
    for (uint32_t base = first + lane * KEYS_PER_LOAD; base < first + run; base += TURN) {
        uint32_t keys[KEYS_PER_LOAD], lane_ties = 0, chosen = 0, total = 0;
        const uint32_t present = index_element_keys<is_block>(scores, count, base, pinned, keys);
#pragma unroll
        for (uint32_t key = 0; key < KEYS_PER_LOAD; key++) {
            lane_ties += ((present >> key) & 1u) != 0 && keys[key] == threshold ? 1u : 0u;
        }
        uint32_t tie_rank = ties_done + index_lanes_before(lane_ties, lane, &total);
        ties_done += total;
#pragma unroll
        for (uint32_t key = 0; key < KEYS_PER_LOAD; key++) {
            const bool there = ((present >> key) & 1u) != 0, tie = there && keys[key] == threshold;
            chosen |= (there && keys[key] > threshold) || (tie && tie_rank < ties_needed) ? 1u << key : 0u;
            tie_rank += tie ? 1u : 0u;
        }
        uint32_t output = outputs_done + index_lanes_before((uint32_t)__popc(chosen), lane, &total);
        outputs_done += total;
        for (uint32_t key = 0; chosen != 0 && key < KEYS_PER_LOAD; key++) {
            if (((chosen >> key) & 1u) != 0) {
                const uint32_t element = base + key;
                written[output++] = kept != NULL ? kept[element / KEYS_PER_TILE] * KEYS_PER_TILE +
                                                       element % KEYS_PER_TILE
                                                 : element;
            }
        }
    }
    for (uint32_t output = need + threadIdx.x; output < capacity; output += blockDim.x) {
        written[output] = INDEX_NOTHING_WRITTEN;
    }
}

/* index_top_written<false>'s picks of a row of more than 512 and at most `most` scores, in a block of `threads`: the
 * first 512 by score, of equal scores the earliest, in their order. A thread holds the order keys of its loads (a
 * candidate reader's 16,384 kept entries: two, 16 entries), so each is read once. Two histograms a warp, of the high
 * and of the low byte, give the cut; sums over lanes and warps give each thread its place in the output. */
template <uint32_t most, uint32_t threads, class select_shared>
__device__ static __forceinline__ void
index_kept_selection(const uint16_t *scores, uint32_t count,
		     const uint32_t *kept, uint32_t *selected,
		     select_shared *own)
{
	constexpr uint32_t packs = most / (threads * KEYS_PER_LOAD);
	constexpr uint32_t span = packs * KEYS_PER_LOAD;
	constexpr uint32_t warps = threads / THREADS_PER_WARP;
	static_assert(span * threads == most && span <= THREADS_PER_WARP &&
			      warps <= THREADS_PER_WARP && threads >= BINS,
		      "all kept scores fit, one mask per thread");
	const uint32_t thread = threadIdx.x, warp = thread / THREADS_PER_WARP,
		       lane = thread % THREADS_PER_WARP;
	const uint32_t first = thread * span;
	uint32_t keys[span];
#pragma unroll
	for (uint32_t pack = 0; pack < packs; pack++)
		index_order_keys(scores, count, first + pack * KEYS_PER_LOAD,
				 keys + pack * KEYS_PER_LOAD);
	/* the keys with the cut's high byte alone enter the second histogram */
	uint32_t high = 0, needed = SELECTED, cut = 0;
#pragma unroll
	for (uint32_t pass = 0; pass < sizeof(uint16_t); pass++) {
#pragma unroll
		for (uint32_t bin = lane; bin < BINS; bin += THREADS_PER_WARP)
			own->warp_bins[warp][bin] = 0;
		__syncwarp();
#pragma unroll
		for (uint32_t key = 0; key < span; key++) {
			const uint32_t digit =
				pass == 0 ? keys[key] >> BITS_PER_BYTE :
					    keys[key] & BYTE_MASK;
			const bool wanted =
				first + key < count &&
				(pass == 0 ||
				 keys[key] >> BITS_PER_BYTE == high);
			if (wanted)
				atomicAdd(&own->warp_bins[warp][digit], 1u);
		}
		__syncthreads();
		if (thread < BINS) {
			uint32_t sum = 0;
#pragma unroll
			for (uint32_t other = 0; other < warps; other++)
				sum += own->warp_bins[other][thread];
			own->bins[thread] = sum;
		}
		__syncthreads();
		if (warp == 0)
			index_cut(own->bins, needed, own->cut);
		__syncthreads();
		needed -= own->cut[CUT_ABOVE];
		if (pass == 0)
			high = own->cut[CUT_DIGIT];
		else
			cut = high << BITS_PER_BYTE | own->cut[CUT_DIGIT];
		__syncthreads();
	}
	/* the sums ahead over lanes, then over warps; of the ties the earliest `needed` */
	uint32_t greater = 0, ties = 0;
#pragma unroll
	for (uint32_t key = 0; key < span; key++) {
		if (first + key < count) {
			greater |= (keys[key] > cut ? 1u : 0u) << key;
			ties |= (keys[key] == cut ? 1u : 0u) << key;
		}
	}
	uint32_t tie_sum = 0, greater_sum = 0;
	const uint32_t before =
		index_lanes_before(__popc(ties), lane, &tie_sum);
	const uint32_t above =
		index_lanes_before(__popc(greater), lane, &greater_sum);
	if (lane == 0) {
		own->warp_greater[warp] = greater_sum;
		own->warp_ties[warp] = tie_sum;
	}
	__syncthreads();
	if (warp == 0) {
		uint32_t total = 0;
		const bool is_warp = lane < warps;
		const uint32_t ties_ahead = index_lanes_before(
			is_warp ? own->warp_ties[lane] : 0u, lane, &total);
		const uint32_t greater_ahead = index_lanes_before(
			is_warp ? own->warp_greater[lane] : 0u, lane, &total);
		if (is_warp) {
			own->ties_before[lane] = ties_ahead;
			own->outputs_before[lane] = greater_ahead;
		}
	}
	__syncthreads();
	const uint32_t earlier = own->ties_before[warp] + before;
	uint32_t output =
		own->outputs_before[warp] + above + min(needed, earlier);
	uint32_t chosen = greater;
	if (earlier < needed) {
		for (uint32_t left = needed - earlier; left != 0 && ties != 0;
		     left--) {
			chosen |= ties & (0u - ties);
			ties &= ties - 1u;
		}
	}
	for (; chosen != 0; chosen &= chosen - 1u) {
		const uint32_t element =
			first + (uint32_t)__ffs((int)chosen) - 1u;
		selected[output++] =
			kept == NULL ?
				element :
				kept[element / KEYS_PER_TILE] * KEYS_PER_TILE +
					element % KEYS_PER_TILE;
	}
}

/* grid (rows, 1), 1,024 threads. The bound (the threads, one block) holds a thread to the 64 registers such a block
 * leaves it: a build that would not fit fails (no spill passes it), where without it every launch would. */
extern "C" __global__ void __launch_bounds__(DS41F_INDEX_SELECT_THREADS_VALUE, 1)
	index_select_entry(struct ds41f_index_select_arguments_record arguments,
			   unsigned char *arena)
{
    __shared__ struct index_select_shared own;
    const struct step_row_record *const row =
	    index_step_row(arena, arguments.step_offset, arguments.row_first,
			   arguments.context_token_limit);
    LINEAR_DEVICE_CHECK(blockDim.x == DS41F_INDEX_SELECT_THREADS_VALUE);
    if (row == NULL) {
        return;
    }
    const bool reads_candidates = arguments.candidates_offset !=
				  DS41F_INDEX_NO_CANDIDATES;
    const uint32_t extent =
	    index_row_entries(row, arguments.ratio, arguments.key_share);
    const uint32_t count =
	    reads_candidates && extent > DS41F_CONTEXT_WITHOUT_CANDIDATES ?
		    DS41F_CONTEXT_WITHOUT_CANDIDATES :
		    extent;
    const uint32_t row_scores =
	    reads_candidates ?
		    DS41F_CONTEXT_WITHOUT_CANDIDATES :
		    ds41f_key_entries_held(arguments.context_token_limit /
						   arguments.ratio,
					   arguments.key_share);
    const uint16_t *const scores =
        (const uint16_t *)(arena + arguments.scores_offset) + (size_t)blockIdx.x * row_scores;
    const uint32_t *const kept =
	    !reads_candidates ?
		    NULL :
		    (const uint32_t *)(arena + arguments.candidates_offset) +
			    (size_t)blockIdx.x * DS41F_CANDIDATE_BLOCKS;
    uint32_t *const selected = (uint32_t *)(arena + arguments.selection_offset) + (size_t)blockIdx.x * SELECTED;
#if !defined(__CUDA_ARCH_FEAT_SM120_ALL)
    if (reads_candidates && gridDim.x <= LINEAR_MAXIMUM_ROWS &&
	count > SELECTED) {
	    index_kept_selection<DS41F_CONTEXT_WITHOUT_CANDIDATES,
				 DS41F_INDEX_SELECT_THREADS_VALUE>(
		    scores, count, kept, selected, &own);
	    return;
    }
#endif
    index_top_written<false>(scores, count, count < SELECTED ? count : SELECTED, UINT32_MAX, kept, SELECTED, selected,
                             &own);
}

/* grid (rows, 1), 1,024 threads: the kept blocks of the candidate source's rows, as index_select_entry. */
extern "C" __global__ void __launch_bounds__(DS41F_INDEX_SELECT_THREADS_VALUE, 1)
	index_candidates(struct ds41f_index_candidates_arguments arguments,
			 unsigned char *arena)
{
    __shared__ struct index_select_shared own;
    const struct step_row_record *const row =
	    index_step_row(arena, arguments.step_offset, arguments.row_first,
			   arguments.context_token_limit);
    LINEAR_DEVICE_CHECK(blockDim.x == DS41F_INDEX_SELECT_THREADS_VALUE &&
			arguments.entry_capacity % KEYS_PER_LOAD == 0);
    if (row == NULL) {
        return;
    }
    const uint32_t extent = (uint32_t)row->position + 1u;          /* the source's ratio is 1 */
    const uint32_t blocks = extent / KEYS_PER_TILE + (extent % KEYS_PER_TILE != 0 ? 1u : 0u);
    const uint16_t *const scores =
        (const uint16_t *)(arena + arguments.scores_offset) + (size_t)blockIdx.x * arguments.entry_capacity;
    uint32_t *const kept = (uint32_t *)(arena + arguments.candidates_offset) +
			   (size_t)blockIdx.x * DS41F_CANDIDATE_BLOCKS;
    index_top_written<true>(
	    scores, blocks,
	    blocks < DS41F_CANDIDATE_BLOCKS ? blocks : DS41F_CANDIDATE_BLOCKS,
	    blocks - 1u, NULL, DS41F_CANDIDATE_BLOCKS, kept, &own);
}

/* ---- selection distributed over contiguous segments ---- */
#define SPLIT_WARPS (DS41F_INDEX_SPLIT_THREADS / THREADS_PER_WARP)
#define SPLIT_TURN (SPLIT_WARPS * TURN)

struct index_split_row_state {
    const uint16_t *scores;
    const uint32_t *kept;
    uint32_t *written;
    struct ds41f_index_split_scratch *scratch;
    uint32_t count, capacity, pinned, run, first, end;
};

__device__ static __forceinline__ bool
index_split_row(struct ds41f_index_split_arguments arguments, unsigned char *arena,
		struct index_split_row_state *state)
{
	const struct step_row_record *const row = index_step_row(
		arena, arguments.step_offset, arguments.row_first,
		arguments.context_token_limit);
	LINEAR_DEVICE_CHECK(blockDim.x == DS41F_INDEX_SPLIT_THREADS &&
			    arguments.segments != 0 &&
			    arguments.segments <= DS41F_INDEX_SPLIT_SEGMENTS &&
			    arguments.is_block <= 1u);
	if (row == NULL) {
		return false;
	}
	const bool reads_candidates = arguments.candidates_offset !=
				      DS41F_INDEX_NO_CANDIDATES;
	const uint32_t extent = index_row_entries(row, arguments.ratio,
						  arguments.key_share);
	const uint32_t row_scores =
		reads_candidates ?
			DS41F_CONTEXT_WITHOUT_CANDIDATES :
			ds41f_key_entries_held(arguments.context_token_limit /
						       arguments.ratio,
					       arguments.key_share);
	state->count =
		arguments.is_block != 0 ?
			(extent + KEYS_PER_TILE - 1u) / KEYS_PER_TILE :
		reads_candidates && extent > DS41F_CONTEXT_WITHOUT_CANDIDATES ?
			DS41F_CONTEXT_WITHOUT_CANDIDATES :
			extent;
	state->capacity = arguments.is_block != 0 ? DS41F_CANDIDATE_BLOCKS :
						    SELECTED;
	state->pinned = arguments.is_block != 0 ? state->count - 1u :
						  UINT32_MAX;
	state->scores = (const uint16_t *)(arena + arguments.scores_offset) +
			(size_t)blockIdx.x * row_scores;
	state->kept =
		reads_candidates ?
			(const uint32_t *)(arena +
					   arguments.candidates_offset) +
				(size_t)blockIdx.x * DS41F_CANDIDATE_BLOCKS :
			NULL;
	state->written = (uint32_t *)(arena + arguments.output_offset) +
			 (size_t)blockIdx.x * state->capacity;
	state->scratch =
		(struct ds41f_index_split_scratch *)(arena +
					       arguments.scratch_offset) +
		blockIdx.x;
	state->run = (state->count + arguments.segments * SPLIT_TURN - 1u) /
		     (arguments.segments * SPLIT_TURN) * SPLIT_TURN;
	state->first = blockIdx.y * state->run;
	state->end = state->first + state->run < state->count ?
			     state->first + state->run :
			     state->count;
	return true;
}

/* Each warp owns its histogram. Matching lanes elect one writer per bin, as in the legacy selector; by_increments every
 * lane adds its own keys (integer counts: any order gives the same). */
template <bool is_low, bool is_block, bool by_increments = false>
__device__ static __forceinline__ void
index_split_histogram(struct index_split_row_state state,
		      uint32_t warp_bins[SPLIT_WARPS][BINS])
{
    const uint32_t lane = threadIdx.x % THREADS_PER_WARP, warp = threadIdx.x / THREADS_PER_WARP;
    const uint32_t shift = is_low ? 0u : BITS_PER_BYTE;
    const uint32_t high = is_low ? state.scratch->threshold >> BITS_PER_BYTE : 0u;
    for (uint32_t bin = lane; bin < BINS; bin += THREADS_PER_WARP) {
        warp_bins[warp][bin] = 0;
    }
    __syncwarp();
    for (uint32_t first = state.first; first < state.end;
	 first += DS41F_INDEX_SPLIT_THREADS * KEYS_PER_LOAD) {
	    uint32_t keys[KEYS_PER_LOAD];
	    const uint32_t present = index_element_keys<is_block>(
		    state.scores, state.end,
		    first + threadIdx.x * KEYS_PER_LOAD, state.pinned, keys);
#pragma unroll
        for (uint32_t key = 0; key < KEYS_PER_LOAD; key++) {
            const uint32_t digit = (keys[key] >> shift) & BYTE_MASK;
            const bool wanted = ((present >> key) & 1u) != 0 && (!is_low || keys[key] >> BITS_PER_BYTE == high);
	    if (by_increments) {
		    if (wanted)
			    atomicAdd(&warp_bins[warp][digit], 1u);
		    continue;
	    }
	    const uint32_t peers =
		    __match_any_sync(EVERY_LANE, wanted ? digit : BINS);
	    if (wanted && (peers & ((1u << lane) - 1u)) == 0) {
		    warp_bins[warp][digit] += (uint32_t)__popc(peers);
	    }
	    __syncwarp();
	}
    }
    __syncthreads();
    uint32_t total = 0;
    for (uint32_t other = 0; other < SPLIT_WARPS; other++) {
        total += warp_bins[other][threadIdx.x];
    }
    state.scratch->segment[blockIdx.y].bins[threadIdx.x] = total;
}

extern "C" __global__ void
index_split_histogram_high(struct ds41f_index_split_arguments arguments,
			   unsigned char *arena)
{
    __shared__ uint32_t warp_bins[SPLIT_WARPS][BINS];
    struct index_split_row_state state;
    if (!index_split_row(arguments, arena, &state) || state.count <= state.capacity) {
        return;
    }
    if (arguments.is_block != 0) {
        index_split_histogram<false, true>(state, warp_bins);
    } else {
        index_split_histogram<false, false>(state, warp_bins);
    }
}

extern "C" __global__ void
index_split_histogram_low(struct ds41f_index_split_arguments arguments,
			  unsigned char *arena)
{
    __shared__ uint32_t warp_bins[SPLIT_WARPS][BINS];
    struct index_split_row_state state;
    if (!index_split_row(arguments, arena, &state) || state.count <= state.capacity) {
        return;
    }
    if (arguments.is_block != 0) {
        index_split_histogram<true, true>(state, warp_bins);
    } else {
        index_split_histogram<true, false>(state, warp_bins);
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == INDEX_SPAN_ARCHITECTURE
/* The two histograms of a layer without candidates, by increments. */
template <bool is_low>
__device__ static __forceinline__ void
index_span_histogram(struct ds41f_index_split_arguments arguments,
		     unsigned char *arena)
{
	__shared__ uint32_t warp_bins[SPLIT_WARPS][BINS];
	struct index_split_row_state state;
	LINEAR_DEVICE_CHECK(arguments.is_block == 0);
	if (index_split_row(arguments, arena, &state) &&
	    state.count > state.capacity)
		index_split_histogram<is_low, false, true>(state, warp_bins);
}

extern "C" __global__ void
index_span_histogram_high(struct ds41f_index_split_arguments arguments,
			  unsigned char *arena)
{
	index_span_histogram<false>(arguments, arena);
}

extern "C" __global__ void
index_span_histogram_low(struct ds41f_index_split_arguments arguments,
			 unsigned char *arena)
{
	index_span_histogram<true>(arguments, arena);
}
#endif

struct index_split_cut_shared {
    uint32_t bins[BINS], cut[CUT_FIELDS];
    uint32_t greater[DS41F_INDEX_SPLIT_SEGMENTS], ties[DS41F_INDEX_SPLIT_SEGMENTS];
};

/* Both reductions sum segments in increasing order. The low reduction also derives each segment's greater/tie
 * counts directly from its histogram: there is no separate global count pass. */
template <bool is_low>
__device__ static __forceinline__ void index_split_cut(struct index_split_row_state state, uint32_t segments,
                                                       struct index_split_cut_shared *own)
{
    uint32_t total = 0;
    for (uint32_t segment = 0; segment < segments; segment++) {
        total += state.scratch->segment[segment].bins[threadIdx.x];
    }
    own->bins[threadIdx.x] = total;
    __syncthreads();
    if (threadIdx.x < THREADS_PER_WARP) {
        index_cut(own->bins, state.capacity - (is_low ? state.scratch->above_high : 0u), own->cut);
    }
    __syncthreads();
    if (threadIdx.x < segments) {
	    struct ds41f_index_split_segment *const partial =
		    &state.scratch->segment[threadIdx.x];
	    uint32_t greater = is_low ? partial->greater_high : 0u;
	    for (uint32_t bin = own->cut[CUT_DIGIT] + 1u; bin < BINS; bin++) {
		    greater += partial->bins[bin];
	    }
        if (is_low) {
            own->greater[threadIdx.x] = greater;
            own->ties[threadIdx.x] = partial->bins[own->cut[CUT_DIGIT]];
        } else {
            partial->greater_high = greater;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (is_low) {
            const uint32_t ties_needed = state.capacity - state.scratch->above_high - own->cut[CUT_ABOVE];
            state.scratch->threshold |= own->cut[CUT_DIGIT];
            state.scratch->ties_needed = ties_needed;
            uint32_t ties_before = 0, outputs_before = 0;
            for (uint32_t segment = 0; segment < segments; segment++) {
                state.scratch->segment[segment].ties_before = ties_before;
                state.scratch->segment[segment].outputs_before = outputs_before;
                const uint32_t left = ties_needed > ties_before ? ties_needed - ties_before : 0u;
                outputs_before += own->greater[segment] + (left < own->ties[segment] ? left : own->ties[segment]);
                ties_before += own->ties[segment];
            }
        } else {
            state.scratch->threshold = own->cut[CUT_DIGIT] << BITS_PER_BYTE;
            state.scratch->above_high = own->cut[CUT_ABOVE];
        }
    }
}

extern "C" __global__ void
index_split_cut_high(struct ds41f_index_split_arguments arguments,
		     unsigned char *arena)
{
    __shared__ struct index_split_cut_shared own;
    struct index_split_row_state state;
    if (index_split_row(arguments, arena, &state) && state.count > state.capacity) {
        index_split_cut<false>(state, arguments.segments, &own);
    }
}

extern "C" __global__ void
index_split_cut_low(struct ds41f_index_split_arguments arguments,
		    unsigned char *arena)
{
    __shared__ struct index_split_cut_shared own;
    struct index_split_row_state state;
    if (index_split_row(arguments, arena, &state) && state.count > state.capacity) {
        index_split_cut<true>(state, arguments.segments, &own);
    }
}

struct index_split_output_shared {
    uint32_t greater[SPLIT_WARPS], ties[SPLIT_WARPS];
    uint32_t outputs_before[SPLIT_WARPS], ties_before[SPLIT_WARPS];
};

template <bool is_block>
__device__ static __forceinline__ void index_split_write(struct index_split_row_state state,
                                                         struct index_split_output_shared *own)
{
    const uint32_t lane = threadIdx.x % THREADS_PER_WARP, warp = threadIdx.x / THREADS_PER_WARP;
    const uint32_t threshold = state.scratch->threshold, ties_needed = state.scratch->ties_needed;
    const uint32_t run = state.run / SPLIT_WARPS, first = state.first + warp * run;
    const struct ds41f_index_split_segment *const partial =
	    &state.scratch->segment[blockIdx.y];
    uint32_t greater = 0, ties = 0;
    for (uint32_t base = first + lane * KEYS_PER_LOAD; base < first + run; base += TURN) {
        uint32_t keys[KEYS_PER_LOAD];
        const uint32_t present = index_element_keys<is_block>(state.scores, state.end, base, state.pinned, keys);
#pragma unroll
        for (uint32_t key = 0; key < KEYS_PER_LOAD; key++) {
            greater += ((present >> key) & 1u) != 0 && keys[key] > threshold ? 1u : 0u;
            ties += ((present >> key) & 1u) != 0 && keys[key] == threshold ? 1u : 0u;
        }
    }
    greater = __reduce_add_sync(EVERY_LANE, greater);
    ties = __reduce_add_sync(EVERY_LANE, ties);
    if (lane == 0) {
        own->greater[warp] = greater;
        own->ties[warp] = ties;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t total = 0;
        const uint32_t lane_ties = lane < SPLIT_WARPS ? own->ties[lane] : 0u;
        const uint32_t before = partial->ties_before + index_lanes_before(lane_ties, lane, &total);
        const uint32_t left = ties_needed > before ? ties_needed - before : 0u;
        const uint32_t chosen = lane < SPLIT_WARPS ? own->greater[lane] + (left < lane_ties ? left : lane_ties) : 0u;
        const uint32_t output = partial->outputs_before + index_lanes_before(chosen, lane, &total);
        if (lane < SPLIT_WARPS) {
            own->ties_before[lane] = before;
            own->outputs_before[lane] = output;
        }
    }
    __syncthreads();
    uint32_t outputs_done = own->outputs_before[warp], ties_done = own->ties_before[warp];
    for (uint32_t base = first + lane * KEYS_PER_LOAD; base < first + run; base += TURN) {
        uint32_t keys[KEYS_PER_LOAD], lane_ties = 0, chosen = 0, total = 0;
        const uint32_t present = index_element_keys<is_block>(state.scores, state.end, base, state.pinned, keys);
#pragma unroll
        for (uint32_t key = 0; key < KEYS_PER_LOAD; key++) {
            lane_ties += ((present >> key) & 1u) != 0 && keys[key] == threshold ? 1u : 0u;
        }
        uint32_t tie_rank = ties_done + index_lanes_before(lane_ties, lane, &total);
        ties_done += total;
#pragma unroll
        for (uint32_t key = 0; key < KEYS_PER_LOAD; key++) {
            const bool there = ((present >> key) & 1u) != 0, tie = there && keys[key] == threshold;
            chosen |= (there && keys[key] > threshold) || (tie && tie_rank < ties_needed) ? 1u << key : 0u;
            tie_rank += tie ? 1u : 0u;
        }
        uint32_t output = outputs_done + index_lanes_before((uint32_t)__popc(chosen), lane, &total);
        outputs_done += total;
        for (uint32_t key = 0; chosen != 0 && key < KEYS_PER_LOAD; key++) {
            if (((chosen >> key) & 1u) != 0) {
                const uint32_t element = base + key;
                state.written[output++] = state.kept != NULL ? state.kept[element / KEYS_PER_TILE] * KEYS_PER_TILE +
                                                                  element % KEYS_PER_TILE : element;
            }
        }
    }
}

/* The span form (state.kept is NULL): index_split_write<false>'s positions of a segment of `loads` loads a thread, each
 * read once. A thread's scores lie one behind another; those above the threshold and those at it are two masks of 32
 * bits, and one sum over the lanes and the warps before holds both counts: a segment has at most 8,192 scores, so the
 * greater ones' never carries into the ties'. totals: a word a warp. Every thread of the block calls it. */
template <uint32_t loads>
__device__ static __forceinline__ void
index_span_write(const struct index_split_row_state &state, uint32_t *totals)
{
	static_assert(loads * KEYS_PER_LOAD <= THREADS_PER_WARP &&
			      loads * SPLIT_TURN < 1u << SPAN_TIE_SHIFT,
		      "a mask a thread; the counts of a segment");
	const uint32_t lane = threadIdx.x % THREADS_PER_WARP,
		       warp = threadIdx.x / THREADS_PER_WARP;
	const uint32_t base =
		state.first + threadIdx.x * (loads * KEYS_PER_LOAD);
	const uint32_t threshold = state.scratch->threshold,
		       ties_needed = state.scratch->ties_needed;
	const struct ds41f_index_split_segment *const partial =
		&state.scratch->segment[blockIdx.y];
	uint32_t chosen = 0, ties = 0;
#pragma unroll
	for (uint32_t load = 0; load < loads; load++) {
		uint32_t keys[KEYS_PER_LOAD];
		const uint32_t present =
			index_order_keys(state.scores, state.end,
					 base + load * KEYS_PER_LOAD, keys);
#pragma unroll
		for (uint32_t key = 0; key < KEYS_PER_LOAD; key++) {
			const uint32_t place = 1u
					       << (load * KEYS_PER_LOAD + key);
			if (((present >> key) & 1u) != 0) {
				chosen |= keys[key] > threshold ? place : 0u;
				ties |= keys[key] == threshold ? place : 0u;
			}
		}
	}
	uint32_t total = 0;
	uint32_t before = index_lanes_before((uint32_t)__popc(chosen) +
						     ((uint32_t)__popc(ties)
						      << SPAN_TIE_SHIFT),
					     lane, &total);
	if (lane == 0)
		totals[warp] = total;
	__syncthreads();
	if ((ties | chosen) == 0)
		return; /* no barrier follows */
#pragma unroll
	for (uint32_t other = 0; other + 1u < SPLIT_WARPS; other++) {
		if (other < warp)
			before += totals[other];
	}
	const uint32_t left = ties_needed > partial->ties_before ?
				      ties_needed - partial->ties_before :
				      0u;
	const uint32_t taken = min(left, before >> SPAN_TIE_SHIFT);
	uint32_t output =
		partial->outputs_before + (before & HALF_MASK) + taken;
	if (left - taken >= (uint32_t)__popc(ties)) {
		chosen |= ties;
	} else {
		for (uint32_t more = left - taken; more != 0; more--) {
			chosen |= ties & (0u - ties);
			ties &= ties - 1u;
		}
	}
	for (; chosen != 0; chosen &= chosen - 1u)
		state.written[output++] =
			base + (uint32_t)__ffs((int)chosen) - 1u;
}

/* index_span_write of the segment's loads a thread, `loads` of them at most. */
template <uint32_t loads>
__device__ static __forceinline__ void
index_span_write_run(const struct index_split_row_state &state,
		     uint32_t *totals)
{
	if (state.run == loads * SPLIT_TURN) {
		index_span_write<loads>(state, totals);
	} else if constexpr (loads > 1u) {
		index_span_write_run<loads - 1u>(state, totals);
	}
}

extern "C" __global__ void
index_split_output(struct ds41f_index_split_arguments arguments, unsigned char *arena)
{
    __shared__ struct index_split_output_shared own;
    struct index_split_row_state state;
    if (!index_split_row(arguments, arena, &state)) {
        return;
    }
    if (state.count <= state.capacity) {
        for (uint32_t element = state.first + threadIdx.x; element < state.end; element += blockDim.x) {
            state.written[element] = state.kept != NULL ? state.kept[element / KEYS_PER_TILE] * KEYS_PER_TILE +
                                                            element % KEYS_PER_TILE : element;
        }
        if (blockIdx.y == 0) {
            for (uint32_t output = state.count + threadIdx.x; output < state.capacity; output += blockDim.x) {
                state.written[output] = INDEX_NOTHING_WRITTEN;
            }
        }
    } else if (arguments.is_block != 0) {
        index_split_write<true>(state, &own);
    } else {
        index_split_write<false>(state, &own);
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == INDEX_SPAN_ARCHITECTURE
/* index_split_output of a layer without candidates: a segment of few loads a thread by index_span_write. */
extern "C" __global__ void
index_span_output(struct ds41f_index_split_arguments arguments,
		  unsigned char *arena)
{
	__shared__ struct index_split_output_shared own;
	struct index_split_row_state state;
	LINEAR_DEVICE_CHECK(arguments.is_block == 0 &&
			    arguments.candidates_offset ==
				    DS41F_INDEX_NO_CANDIDATES);
	if (!index_split_row(arguments, arena, &state))
		return;
	if (state.count <= state.capacity) { /* every entry, then the fill */
		for (uint32_t entry = state.first + threadIdx.x;
		     entry < state.end; entry += blockDim.x)
			state.written[entry] = entry;
		for (uint32_t output = state.count + threadIdx.x;
		     blockIdx.y == 0 && output < state.capacity;
		     output += blockDim.x)
			state.written[output] = INDEX_NOTHING_WRITTEN;
	} else if (state.run <= SPAN_MOST_LOADS * SPLIT_TURN) {
		index_span_write_run<SPAN_MOST_LOADS>(state, own.greater);
	} else {
		index_split_write<false>(state, &own);
	}
}
#endif

#include "ds41f_index_share.cuh"
