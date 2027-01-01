/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_attention_core.cu: the attention core of one layer with FP16 state: each row's window rows and selected
 * pool entries, its sink, and its output turned back. Device code only, built once per architecture into the module
 * "ds41f_attention_core". The FP16 kind of batch i11b's probe (attention_core_kernels.cuh) at 8 heads
 * a block and 2 stages: 0.72 of 16 heads' time on the cards of class 80 and 0.85 on class 120 at 1 and 8 rows, bit
 * for bit the same; the epilogue rounds as REF:780-781 does. The fixed order's kernel, and the reference order's two
 * (its scores, then its softmax and values), whose arithmetic on class 120 in the exact profile is
 * ds41f_attention_exact.cuh's.
 *
 * Contract: ds41f_attention_core_records.h (what is computed, the arrays, the launch). Here:
 *   - A block is one row and 8 heads; warp w takes slice w of the 512 dims. The tensor-core instruction m16n8k16 of
 *     16-bit floats (kernel_mma_common.cuh) has the keys or the dims as its 16 rows and the 8 heads as its
 *     columns: scores^T = K Q^T, then O^T += V^T P^T. Lane 4 g + t holds keys (dims) g and g + 8 of heads 2 t and
 *     2 t + 1. The queries and O stay in registers.
 *   - A group's 16 rows come into a ring of 2 stages of shared memory by 16-byte asynchronous copies, those of the
 *     next group while this one is computed; a chunk c of key k lies at chunk c ^ (k % 8), 8 keys across the banks.
 *     A key of index -1 is zero chunks, so no stale byte or not-a-number reaches P V, where its p of 0 meets it.
 *   - Shared memory: the ring, the slices' partial scores, P [head][key] (heads 4 .. 7 hold their two halves
 *     swapped, apart in the banks), the factors (the denominators at the end), the stages' indices. The epilogue
 *     stages each warp's 8 heads over the ring, which nothing reads by then.
 *   - Every thread of a block reaches every barrier, or none does: a row from row_count on leaves before the first,
 *     and so does a block with no group of keys of its row.
 *   - The reference order's scores: a block is a row, 8 heads and a tile of 4 groups; warp w takes the tile's group
 *     w through a stage of its own and forms its scores of the 4 slices, added as the fixed order adds the partials:
 *     the same bits. Its values: a block is a row, 8 heads and 128 dims; the softmax of the 8 heads from their scores
 *     by all its 8 warps (each block of the heads forms the same), then warp w's 16 dims of every group through a
 *     ring of its own,
 *     CORE_VALUE_STAGES groups on their way: O^T += V^T P^T, one instruction a group, no block barrier.
 *   - The softmax once a row (--core_softmax_once): a block of 16 heads runs the softmax above alone and writes its
 *     weights and denominators over the scores it read; a block of the values takes them from there, 16 or all 64
 *     heads and 128 dims: the row's softmax runs once, not once a tile of dims, and 64 heads read the row's keys once.
 *     Each value is the same chain of instructions with the same weights: the same bits.
 *   - The row form (--core_row_blocks): the scores' block is a row: warp w takes slice w of every group and adds its
 *     chains to the sums that warp w - 1 left a turn before, so the row's queries and keys are read once and the
 *     slices are added in their order; its values' block is a row too, a warp 64 dims. The softmax once a row runs
 *     between them. Each score and value is the same chain: the same bits.
 *   - The values with the scores held (--step_shell_kernels, 16 heads over an FP16 pool): the block's softmax keeps the
 *     scores in registers until the maximum is known and stores the weights and the groups' sums alone, so the block
 *     has no scores in shared memory (two blocks a multiprocessor in place of one): the same sums in the same order.
 *   - The row form with its softmax joined (--core_row_blocks=3): the values' block forms the weights itself, from the
 *     scores into registers and shared memory (core_joined_softmax): one launch and the weights' way through the
 *     card's memory less, the same sums in the same order.
 *   - The row form of a tensor split's rank: the same two blocks of its 16 heads. The scores' has a warp a slice, so
 *     the sums go from warp to warp in the slices' order; the row's groups are shared by two such blocks, a score's
 *     chain in one of them.
 *   - The pool's FP4 records (the records' kernels, the reference order alone): a pool key is its record
 *     (ds41f_attention_state_records.h), turned into the FP16 rows above exactly (fp4_halves): the scores take its
 *     group's records by plain loads into the warp's stage; the values copy each group's codes and scale words of
 *     the warp's 16 dims (one scale group) into a ring of their own beside the stages, and turn them into the group's
 *     stage before its operands are loaded. The window's keys stay FP16. Every kernel of FP16 pools is the same code
 *     without them (a template's false arm).
 */
#include "engine/library/kernel_mma_common.cuh"

#include "ds41f_attention_core_records.h"
#include "ds41f_attention_fp4.cuh"

#define CORE_HEADS DS41F_ATTENTION_CORE_HEADS_PER_BLOCK
#define CORE_THREADS DS41F_ATTENTION_CORE_THREADS
#define CORE_SLICES 4u /* of the dims: a warp each */
#define CORE_SLICE_DIMS 128u
#define CORE_STEP_DIMS 16u /* the inputs of one instruction */
#define CORE_STEPS 8u /* of a slice */
#define CORE_GROUP_KEYS 16u /* a softmax step */
#define CORE_HALF_GROUP 8u
#define CORE_KEY_HALVES 2u /* keys 0 .. 7 and 8 .. 15 of a group */
#define CORE_WINDOW_GROUPS (DS41F_WINDOW / CORE_GROUP_KEYS)
#define CORE_STAGES 2u /* of the fixed order's ring */
#define CORE_WARPS (CORE_THREADS / THREADS_PER_WARP)
#define CORE_INDICES_AHEAD \
	2u /* a key's index is read two groups before its group is computed */
#define CORE_ROW_BYTES DS41F_STATE_ROW_BYTES
#define CORE_CHUNK_BYTES 16u
#define CORE_CHUNK_HALVES 8u
#define CORE_ROW_CHUNKS (CORE_ROW_BYTES / CORE_CHUNK_BYTES)
#define CORE_SLICE_CHUNKS (CORE_SLICE_DIMS / CORE_CHUNK_HALVES)
#define CORE_STAGE_BYTES (CORE_GROUP_KEYS * CORE_ROW_BYTES)
#define CORE_SWIZZLE_MASK 7u
#define CORE_LINE_CHUNKS 8u /* of 128 bytes: the banks once */
#define CORE_LINE_BYTES (CORE_LINE_CHUNKS * CORE_CHUNK_BYTES)
#define CORE_THREADS_PER_KEY (CORE_THREADS / CORE_GROUP_KEYS)
#define CORE_WARP_COPY_KEYS \
	(THREADS_PER_WARP / CORE_THREADS_PER_KEY) /* of a copy instruction */
#define CORE_SOFTMAX_LANES 8u /* of a head: lane j takes keys j and j + 8 */
#define CORE_PARTIAL_PAD \
	4u /* floats behind a key's heads: keys apart in the banks */
#define CORE_PARTIAL_ROW (CORE_HEADS + CORE_PARTIAL_PAD)
#define CORE_STAGED_HALVES \
	136u /* a head's 128 dims and 8 more: heads apart in the banks */
#define CORE_PROBS_SWIZZLE_SHIFT 2u
#define CORE_MATRIX_ROWS 8u /* of an 8 x 8 matrix of ldmatrix */
#define CORE_OPERAND_B_REGISTERS 2u
#define CORE_ROTATED_FIRST_STEP \
	((DS41F_FIRST_ROTATED_DIM % CORE_SLICE_DIMS) / CORE_STEP_DIMS)
#define CORE_RING_MASK (DS41F_RING_SLOTS - 1u)
#define CORE_ROTATION_ROW_FLOATS (DS41F_ROTATION_ROW_BYTES / sizeof(float))
#define CORE_EVERY_LANE 0xFFFFFFFFu
#define CORE_PARTIALS_OFFSET \
	(CORE_STAGES * CORE_STAGE_BYTES) /* shared memory, in bytes */
#define CORE_PROBS_OFFSET       \
	(CORE_PARTIALS_OFFSET + \
	 CORE_SLICES * CORE_GROUP_KEYS * CORE_PARTIAL_ROW * sizeof(float))
#define CORE_FACTORS_OFFSET \
	(CORE_PROBS_OFFSET + CORE_HEADS * CORE_GROUP_KEYS * sizeof(uint16_t))
#define CORE_INDICES_OFFSET (CORE_FACTORS_OFFSET + CORE_HEADS * sizeof(float))
#define CORE_SHARED_END \
	(CORE_INDICES_OFFSET + CORE_STAGES * CORE_GROUP_KEYS * sizeof(int32_t))
#define CORE_KEYS DS41F_ATTENTION_CORE_KEYS
/* the reference order's scores: a stage a warp, the heads' queries, the tile's rows */
#define CORE_TILE_GROUPS (DS41F_ATTENTION_CORE_TILE_KEYS / CORE_GROUP_KEYS)
#define CORE_QUERY_ROW_BYTES (CORE_ROW_BYTES + CORE_CHUNK_BYTES)
#define CORE_TILE_QUERIES_OFFSET (CORE_TILE_GROUPS * CORE_STAGE_BYTES)
#define CORE_SCORES_SHARED_END(tiles)                  \
	(CORE_TILE_QUERIES_OFFSET +                    \
	 (tiles) * CORE_HEADS * CORE_QUERY_ROW_BYTES + \
	 DS41F_ATTENTION_CORE_TILE_KEYS * sizeof(const unsigned char *))
/* its values: the heads' scores [head][key] (then p, then the epilogue's staging), the weights [group][head][key],
 * the row's keys' rows, the denominators, the heads' maxima, the groups' sums [head][group], a ring a warp of
 * CORE_VALUE_STAGES groups' 16 keys by its 16 dims */
#define CORE_VALUE_STAGES 8u
#define CORE_VALUE_THREADS DS41F_ATTENTION_CORE_VALUE_THREADS
#define CORE_VALUE_WARPS (CORE_VALUE_THREADS / THREADS_PER_WARP)
#define CORE_WARP_DIMS (DS41F_ATTENTION_CORE_TILE_DIMS / CORE_VALUE_WARPS)
#define CORE_GROUPS (CORE_KEYS / CORE_GROUP_KEYS)
#define CORE_VALUE_KEY_BYTES \
	(CORE_WARP_DIMS *    \
	 sizeof(uint16_t)) /* a key's dims in a stage: 2 chunks */
#define CORE_VALUE_SWIZZLE_KEYS \
	4u /* keys k and k + 4 of a stage would share their banks */
#define CORE_VALUE_KEY_CHUNKS (CORE_VALUE_KEY_BYTES / CORE_CHUNK_BYTES)
#define CORE_VALUE_AHEAD \
	2u /* groups of P V in registers: the one summed, the next */
#define CORE_TWO_TILES \
	2u /* tiles of 8 heads a score block: 1, these, the most */
#define CORE_FOUR_TILES 4u
#define CORE_CHUNK_FLOATS 4u
#define CORE_SOFTMAX_STRIDE \
	(THREADS_PER_WARP * CORE_CHUNK_FLOATS) /* keys: a warp's four a lane */
#define CORE_VALUE_STAGE_BYTES (CORE_GROUP_KEYS * CORE_VALUE_KEY_BYTES)
#define CORE_VALUE_PROBS_OFFSET \
	(CORE_HEADS * CORE_KEYS * sizeof(float)) /* each times the tiles */
#define CORE_VALUE_ROWS_OFFSET \
	(CORE_VALUE_PROBS_OFFSET + CORE_KEYS * CORE_HEADS * sizeof(uint16_t))
#define CORE_VALUE_ROWS_BYTES (CORE_KEYS * sizeof(const unsigned char *))
#define CORE_VALUE_HEAD_FLOATS \
	(2u +                  \
	 CORE_GROUPS) /* a head's denominator, its maximum, its groups' sums */
#define CORE_VALUES_SHARED_END(tiles)                                      \
	((tiles) * (CORE_VALUE_ROWS_OFFSET +                               \
		    CORE_HEADS * CORE_VALUE_HEAD_FLOATS * sizeof(float)) + \
	 CORE_VALUE_ROWS_BYTES +                                           \
	 CORE_VALUE_WARPS * CORE_VALUE_STAGES * CORE_VALUE_STAGE_BYTES)
/* the softmax once a row: what its block writes over its scores ([head][key] of 16 heads): the weights
 * [group][head][key], behind them the denominators; a value block of those weights: them (then the epilogue's staging),
 * the row's keys' rows, the denominators, the warps' rings */
#define CORE_SOFTMAX_TILES DS41F_ATTENTION_CORE_SOFTMAX_TILES
#define CORE_SOFTMAX_HEADS (CORE_SOFTMAX_TILES * CORE_HEADS)
#define CORE_WEIGHTS_HEAD_BYTES (CORE_KEYS * sizeof(uint16_t))
#define CORE_KEPT_DENOMINATORS (CORE_SOFTMAX_HEADS * CORE_WEIGHTS_HEAD_BYTES)
/* the values with the scores held: a warp's lanes hold a head's scores, four keys a lane and turn, four lanes a
 * group */
#define CORE_HELD_TURNS (CORE_KEYS / CORE_SOFTMAX_STRIDE)
#define CORE_HELD_LANES (CORE_GROUP_KEYS / CORE_CHUNK_FLOATS)
#define CORE_HELD_GROUPS (THREADS_PER_WARP / CORE_HELD_LANES) /* a turn's */
#define CORE_HELD_HALF_LANES (CORE_HALF_GROUP / CORE_CHUNK_FLOATS)
#define CORE_KEPT_GROUP_HALVES \
	(CORE_SOFTMAX_HEADS * CORE_GROUP_KEYS) /* a group's weights */
#define CORE_KEPT_GROUP_CHUNKS (CORE_KEPT_GROUP_HALVES / CORE_CHUNK_HALVES)
#define CORE_WEIGHTED_SHARED_END(tiles)                                     \
	((tiles) * CORE_HEADS * (CORE_WEIGHTS_HEAD_BYTES + sizeof(float)) + \
	 CORE_VALUE_ROWS_BYTES +                                            \
	 CORE_VALUE_WARPS * CORE_VALUE_STAGES * CORE_VALUE_STAGE_BYTES)
/* The row form takes one block per row. The queries pass over the score stages and the slice sums.
 * Each score stage holds a group of keys for one slice. The value stages hold a group's keys for
 * one warp. The weights serve again as output staging once every warp has read them. */
#define CORE_ROW_STAGES 3u
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define CORE_SCORE_THREADS CORE_THREADS
#define CORE_SCORE_STAGES CORE_ROW_STAGES
#else
#define CORE_SCORE_THREADS DS41F_ATTENTION_CORE_ROW_SCORE_THREADS
#define CORE_SCORE_STAGES 3u /* groups of keys in the score pipeline */
#endif
#define CORE_SLICE_THREADS (CORE_SCORE_THREADS / CORE_SLICES)
#define CORE_SLICE_WARPS (CORE_SLICE_THREADS / THREADS_PER_WARP)
#define CORE_WARP_HEADS (DS41F_HEADS_VALUE / CORE_SLICE_WARPS)
#define CORE_SCORE_TILES (CORE_WARP_HEADS / CORE_HEADS)
#define CORE_ROW_TILES (DS41F_HEADS_VALUE / CORE_HEADS)
#define CORE_SLICE_KEY_BYTES (CORE_SLICE_DIMS * sizeof(uint16_t))
#define CORE_SLICE_STAGE_BYTES (CORE_GROUP_KEYS * CORE_SLICE_KEY_BYTES)
#define CORE_SLICE_QUERY_BYTES  \
	(CORE_SLICE_KEY_BYTES + \
	 CORE_CHUNK_BYTES) /* a head's slice: the 8 rows of a matrix apart in the banks */
#define CORE_HOP_PLACES \
	2u /* the turn before is read while this one is written */
#define CORE_HOP_BYTES (CORE_ROW_TILES * THREADS_PER_WARP * CORE_CHUNK_BYTES)
#define CORE_ROW_HOPS_OFFSET \
	(CORE_WARPS * CORE_SCORE_STAGES * CORE_SLICE_STAGE_BYTES)
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define CORE_ROW_KEYS_OFFSET    \
	(CORE_ROW_HOPS_OFFSET + \
	 (CORE_SLICES - 1u) * CORE_HOP_PLACES * CORE_HOP_BYTES)
#else
#define CORE_SCORE_SUM_BYTES (CORE_SLICES * CORE_HOP_BYTES)
#define CORE_SCORE_QUERY_BYTES \
	(CORE_SLICES * DS41F_HEADS_VALUE * CORE_SLICE_QUERY_BYTES)
#define CORE_SCORE_WORK_BYTES (CORE_ROW_HOPS_OFFSET + CORE_SCORE_SUM_BYTES)
#define CORE_ROW_KEYS_OFFSET                              \
	(CORE_SCORE_WORK_BYTES > CORE_SCORE_QUERY_BYTES ? \
		 CORE_SCORE_WORK_BYTES :                  \
		 CORE_SCORE_QUERY_BYTES)
#endif
/* Only the class 80 row launch changes. Keep the unselected native class 120 entry as built. */
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define CORE_ROW_VALUE_THREADS CORE_VALUE_THREADS
#define CORE_ROW_VALUE_STAGES CORE_ROW_STAGES
#else
#define CORE_ROW_VALUE_THREADS DS41F_ATTENTION_CORE_ROW_VALUE_THREADS
#define CORE_ROW_VALUE_STAGES DS41F_ATTENTION_CORE_ROW_VALUE_STAGES
#endif
/* a rank's row form: its score block has a warp a slice, whose sums go from warp to warp; the queries pass over the
 * stages before the keys do */
#define CORE_RANK_SCORE_STAGES 2u
#define CORE_RANK_HOP_BYTES                                      \
	(DS41F_STEP_CORE_HEADS / CORE_HEADS * THREADS_PER_WARP * \
	 CORE_CHUNK_BYTES)
#define CORE_RANK_KEYS_OFFSET                                           \
	(CORE_WARPS * CORE_RANK_SCORE_STAGES * CORE_SLICE_STAGE_BYTES + \
	 (CORE_SLICES - 1u) * CORE_HOP_PLACES * CORE_RANK_HOP_BYTES)
#define CORE_ROW_VALUE_WARPS (CORE_ROW_VALUE_THREADS / THREADS_PER_WARP)
#define CORE_ROW_WARP_DIMS (DS41F_HEAD_DIMS / CORE_ROW_VALUE_WARPS)
#define CORE_ROW_WARP_CHUNKS (CORE_ROW_WARP_DIMS / CORE_CHUNK_HALVES)
#define CORE_ROW_DIM_STEPS (CORE_ROW_WARP_DIMS / CORE_STEP_DIMS)
#define CORE_ROW_VALUE_KEY_BYTES (CORE_ROW_WARP_DIMS * sizeof(uint16_t))
#define CORE_ROW_VALUE_STAGE_BYTES (CORE_GROUP_KEYS * CORE_ROW_VALUE_KEY_BYTES)
/* the pool's FP4 records: a key's record in the scores, thread f of its 8 its scale groups 8 j + f (chunks 16 j + 2 f,
 * + 1); the values' ring of records behind the stages, a stage the group's 16 keys' codes of the warp's dims, then
 * their scale words */
#define CORE_RECORD_GROUPS_A_THREAD \
	(DS41F_HEAD_DIMS / DS41F_POOL_FP4_GROUP_DIMS / CORE_THREADS_PER_KEY)
#define CORE_RECORD_GROUP_CHUNKS (DS41F_POOL_FP4_GROUP_DIMS / CORE_CHUNK_HALVES)
#define CORE_RECORD_GROUP_CODE_BYTES \
	(DS41F_POOL_FP4_GROUP_DIMS / DS41F_POOL_FP4_CODES_A_BYTE)
#define CORE_RECORD_CODE_WORD_BYTES 4u /* of a chunk */
#define CORE_RECORD_SCALE_WORD_BYTES \
	4u /* the copied word that holds a group's scale */
#define CORE_RECORD_STAGE_SCALES \
	(CORE_GROUP_KEYS * CORE_RECORD_GROUP_CODE_BYTES)
#define CORE_RECORD_STAGE_BYTES     \
	(CORE_RECORD_STAGE_SCALES + \
	 CORE_GROUP_KEYS * CORE_RECORD_SCALE_WORD_BYTES)
#define CORE_BITS_PER_BYTE 8u
#define CORE_BYTE_MASK 0xFFu

static_assert(DS41F_ATTENTION_CORE_SCORES_ROW_BYTES ==
		      DS41F_HEADS_VALUE * CORE_KEYS * sizeof(float),
	      "a row's scores: [head][key] in float32");
static_assert(
	CORE_VALUES_SHARED_END(1u) % CORE_CHUNK_BYTES == 0 &&
		CORE_VALUES_SHARED_END(DS41F_ATTENTION_CORE_VALUE_TILES_MOST) %
				CORE_CHUNK_BYTES ==
			0 &&
		CORE_VALUE_WARPS * CORE_VALUE_STAGES *
				CORE_RECORD_STAGE_BYTES ==
			DS41F_ATTENTION_CORE_VALUES_RECORDS_BYTES &&
		CORE_WARP_DIMS == DS41F_POOL_FP4_GROUP_DIMS &&
		CORE_RECORD_GROUP_CHUNKS * CORE_RECORD_CODE_WORD_BYTES ==
			CORE_RECORD_GROUP_CODE_BYTES &&
		CORE_RECORD_GROUPS_A_THREAD * CORE_THREADS_PER_KEY *
				DS41F_POOL_FP4_GROUP_DIMS ==
			DS41F_HEAD_DIMS,
	"the records: the values' record ring behind the stages, a warp's dims one scale group, a key's groups on its "
	"8 threads");
static_assert(CORE_SHARED_END == DS41F_ATTENTION_CORE_SHARED_BYTES_VALUE &&
		      CORE_SCORES_SHARED_END(1u) ==
			      DS41F_ATTENTION_CORE_SCORES_SHARED_BYTES(1u) &&
		      CORE_SCORES_SHARED_END(DS41F_ATTENTION_CORE_SCORE_TILES_MOST) ==
			      DS41F_ATTENTION_CORE_SCORES_SHARED_BYTES(
				      DS41F_ATTENTION_CORE_SCORE_TILES_MOST) &&
		      CORE_VALUES_SHARED_END(1u) ==
			      DS41F_ATTENTION_CORE_VALUES_SHARED_BYTES(1u) &&
		      CORE_VALUES_SHARED_END(DS41F_ATTENTION_CORE_VALUE_TILES_MOST) ==
			      DS41F_ATTENTION_CORE_VALUES_SHARED_BYTES(
				      DS41F_ATTENTION_CORE_VALUE_TILES_MOST),
	      "the layouts are the record header's sizes");
static_assert(
	CORE_SOFTMAX_TILES *(CORE_VALUE_ROWS_OFFSET +
			     CORE_HEADS * CORE_VALUE_HEAD_FLOATS *
				     sizeof(float)) ==
			DS41F_ATTENTION_CORE_SOFTMAX_SHARED_BYTES &&
		CORE_WEIGHTED_SHARED_END(CORE_SOFTMAX_TILES) ==
			DS41F_ATTENTION_CORE_WEIGHTED_SHARED_BYTES(
				CORE_SOFTMAX_TILES) &&
		CORE_WEIGHTED_SHARED_END(
			DS41F_ATTENTION_CORE_WEIGHTED_TILES_MOST) ==
			DS41F_ATTENTION_CORE_WEIGHTED_SHARED_BYTES(
				DS41F_ATTENTION_CORE_WEIGHTED_TILES_MOST) &&
		CORE_KEPT_DENOMINATORS + CORE_SOFTMAX_HEADS * sizeof(float) <=
			CORE_SOFTMAX_HEADS * CORE_KEYS * sizeof(float) &&
		CORE_KEPT_DENOMINATORS % CORE_CHUNK_BYTES == 0 &&
		CORE_HEADS * sizeof(float) % CORE_CHUNK_BYTES == 0 &&
		CORE_VALUE_WARPS * CORE_WARP_DIMS * sizeof(uint16_t) <=
			CORE_WEIGHTS_HEAD_BYTES,
	"the softmax once a row: the record header's sizes; the weights and denominators lie within the scores they "
	"replace; the values' epilogue stages over the weights");
static_assert(
	CORE_VALUES_SHARED_END(DS41F_ATTENTION_CORE_VALUE_TILES_MOST) -
				DS41F_ATTENTION_CORE_VALUE_TILES_MOST *
					CORE_VALUE_PROBS_OFFSET ==
			DS41F_ATTENTION_CORE_HELD_SHARED_BYTES &&
		CORE_HELD_TURNS * CORE_SOFTMAX_STRIDE == CORE_KEYS &&
		CORE_HELD_LANES == CORE_CHUNK_FLOATS,
	"the values with the scores held: the record header's size; whole turns; as many lanes a group as keys a lane");
static_assert(
	CORE_SLICE_WARPS * CORE_SCORE_TILES * CORE_HEADS == DS41F_HEADS_VALUE &&
		CORE_SCORE_STAGES >= CORE_VALUE_AHEAD &&
#if !defined(__CUDA_ARCH_FEAT_SM120_ALL)
		CORE_ROW_KEYS_OFFSET + CORE_VALUE_ROWS_BYTES ==
			DS41F_ATTENTION_CORE_ROW_SCORES_SHARED_BYTES &&
#endif
		CORE_WARPS * DS41F_HEADS_VALUE * CORE_SLICE_QUERY_BYTES <=
			CORE_ROW_KEYS_OFFSET &&
		CORE_WARPS == CORE_SLICES &&
		DS41F_HEADS_VALUE * (CORE_WEIGHTS_HEAD_BYTES + sizeof(float)) +
				CORE_VALUE_ROWS_BYTES +
				(DS41F_ATTENTION_CORE_ROW_VALUE_THREADS /
				 THREADS_PER_WARP) *
					DS41F_ATTENTION_CORE_ROW_VALUE_STAGES *
					(CORE_GROUP_KEYS * DS41F_HEAD_DIMS *
					 sizeof(uint16_t) /
					 (DS41F_ATTENTION_CORE_ROW_VALUE_THREADS /
					  THREADS_PER_WARP)) ==
			DS41F_ATTENTION_CORE_ROW_VALUES_SHARED_BYTES &&
		CORE_ROW_VALUE_WARPS * CORE_ROW_VALUE_KEY_BYTES <=
			CORE_WEIGHTS_HEAD_BYTES &&
		CORE_ROW_STAGES >= CORE_VALUE_AHEAD &&
		CORE_ROW_VALUE_STAGES >= CORE_VALUE_AHEAD &&
		DS41F_ATTENTION_CORE_ROW_JOINED_SHARED_BYTES -
				DS41F_ATTENTION_CORE_ROW_VALUES_SHARED_BYTES ==
			(DS41F_ATTENTION_CORE_ROW_JOINED_STAGES -
			 DS41F_ATTENTION_CORE_ROW_VALUE_STAGES) *
				CORE_GROUP_KEYS * DS41F_HEAD_DIMS *
				sizeof(uint16_t) &&
		DS41F_HEADS_VALUE * (CORE_GROUPS + 1u) * sizeof(float) <=
			DS41F_ATTENTION_CORE_ROW_JOINED_STAGES *
				CORE_GROUP_KEYS * DS41F_HEAD_DIMS *
				sizeof(uint16_t) &&
		CORE_LINE_BYTES % CORE_ROW_VALUE_KEY_BYTES == 0 &&
		DS41F_HEAD_DIMS == CORE_ROW_VALUE_WARPS * CORE_ROW_DIM_STEPS *
					   CORE_STEP_DIMS &&
		CORE_SLICE_KEY_BYTES % CORE_LINE_BYTES == 0,
	"the row form: the record header's sizes; its queries pass below the row's keys' rows; its epilogue stages "
	"over the weights; its keys' chunks whole lines");
#define CORE_PAIR_KEYS_OFFSET    \
	(CORE_RANK_KEYS_OFFSET + \
	 (CORE_SLICES - 1u) * CORE_HOP_PLACES * CORE_RANK_HOP_BYTES)
static_assert(
	CORE_PAIR_KEYS_OFFSET + CORE_VALUE_ROWS_BYTES ==
			DS41F_ATTENTION_PAIR_SCORES_BYTES &&
		CORE_SLICES * DS41F_ATTENTION_PAIR_HEADS *
				CORE_SLICE_QUERY_BYTES <=
			CORE_PAIR_KEYS_OFFSET &&
		DS41F_ATTENTION_PAIR_HEADS * (CORE_WEIGHTS_HEAD_BYTES +
					      sizeof(float)) +
				CORE_VALUE_ROWS_BYTES +
				DS41F_ATTENTION_PAIR_VALUE_STAGES *
					CORE_GROUP_KEYS * DS41F_HEAD_DIMS *
					sizeof(uint16_t) ==
			DS41F_ATTENTION_PAIR_VALUES_BYTES &&
		DS41F_ATTENTION_PAIR_HEADS * (CORE_GROUPS + 1u) *
				sizeof(float) <=
			DS41F_ATTENTION_PAIR_VALUE_STAGES * CORE_GROUP_KEYS *
				DS41F_HEAD_DIMS * sizeof(uint16_t) &&
		DS41F_ATTENTION_PAIR_VALUE_STAGES >= CORE_VALUE_AHEAD,
	"paired heads: queries clear the key pointers, softmax fits over the value rings");
static_assert(
	CORE_RANK_KEYS_OFFSET + CORE_VALUE_ROWS_BYTES ==
			DS41F_ATTENTION_CORE_RANK_SCORES_SHARED_BYTES &&
		CORE_SLICES * DS41F_STEP_CORE_HEADS * CORE_SLICE_QUERY_BYTES <=
			CORE_RANK_KEYS_OFFSET &&
		CORE_RANK_SCORE_STAGES >= CORE_VALUE_AHEAD &&
		DS41F_STEP_CORE_HEADS * (CORE_WEIGHTS_HEAD_BYTES +
					 sizeof(float)) +
				CORE_VALUE_ROWS_BYTES +
				CORE_ROW_VALUE_STAGES * CORE_GROUP_KEYS *
					DS41F_HEAD_DIMS * sizeof(uint16_t) ==
			DS41F_ATTENTION_CORE_RANK_VALUES_SHARED_BYTES &&
		DS41F_STEP_CORE_HEADS * (CORE_GROUPS + 1u) * sizeof(float) <=
			CORE_ROW_VALUE_STAGES * CORE_GROUP_KEYS *
				DS41F_HEAD_DIMS * sizeof(uint16_t),
	"a rank's row form: the record header's sizes; its queries pass below the row's keys' rows; its softmax works "
	"in the rings");
static_assert(CORE_PROBS_OFFSET % CORE_CHUNK_BYTES == 0 &&
		      CORE_FACTORS_OFFSET % CORE_CHUNK_BYTES == 0 &&
		      CORE_INDICES_OFFSET % CORE_CHUNK_BYTES == 0 &&
		      CORE_VALUE_PROBS_OFFSET % CORE_CHUNK_BYTES == 0 &&
		      CORE_VALUE_ROWS_OFFSET % CORE_CHUNK_BYTES == 0 &&
		      CORE_QUERY_ROW_BYTES % CORE_CHUNK_BYTES == 0 &&
		      CORE_HEADS * CORE_VALUE_HEAD_FLOATS * sizeof(float) %
				      CORE_CHUNK_BYTES ==
			      0 &&
		      CORE_TILE_QUERIES_OFFSET % CORE_CHUNK_BYTES == 0,
	      "every part of shared memory begins on 16 bytes");
static_assert(
	CORE_TILE_GROUPS == CORE_WARPS &&
		CORE_KEYS % DS41F_ATTENTION_CORE_TILE_KEYS == 0 &&
		CORE_WARP_DIMS == CORE_STEP_DIMS &&
		DS41F_HEAD_DIMS % DS41F_ATTENTION_CORE_TILE_DIMS == 0 &&
		CORE_GROUP_KEYS * CORE_VALUE_KEY_BYTES / CORE_CHUNK_BYTES ==
			THREADS_PER_WARP,
	"a group of the tile a warp; an instruction's rows a warp; a group's copies of a warp a copy a lane");
static_assert(
	CORE_VALUE_WARPS * CORE_HEADS * CORE_WARP_DIMS * sizeof(uint16_t) <=
			CORE_VALUE_PROBS_OFFSET &&
		CORE_VALUE_WARPS * CORE_KEY_HALVES <= THREADS_PER_WARP &&
		DS41F_FIRST_ROTATED_DIM % CORE_WARP_DIMS == 0 &&
		CORE_VALUE_WARPS == CORE_HEADS,
	"the values' epilogue stages over the scores; a warp's dims are rotated or not; a warp a head's softmax");
static_assert(
	CORE_SWIZZLE_MASK == CORE_LINE_CHUNKS - 1u &&
		CORE_THREADS_PER_KEY == CORE_LINE_CHUNKS &&
		CORE_ROW_CHUNKS % CORE_LINE_CHUNKS == 0 &&
		CORE_GROUP_KEYS % CORE_WARP_COPY_KEYS == 0,
	"a key's chunks swizzled within their lines; a copy instruction whole lines of keys");
static_assert(
	CORE_KEYS % CORE_THREADS == 0 &&
		CORE_HEADS * CORE_GROUP_KEYS == CORE_THREADS,
	"the row's indices: a key of each round a thread; the reference order's softmax: a key a thread");
static_assert(CORE_THREADS / THREADS_PER_WARP * CORE_HEADS *
			      CORE_STAGED_HALVES * sizeof(uint16_t) <=
		      CORE_PARTIALS_OFFSET,
	      "the epilogue's staging lies over the ring alone");
static_assert(CORE_THREADS == CORE_SLICES * THREADS_PER_WARP &&
		      CORE_SLICES * CORE_SLICE_DIMS == DS41F_HEAD_DIMS &&
		      CORE_STEPS * CORE_STEP_DIMS == CORE_SLICE_DIMS,
	      "a warp a slice, an instruction a step");
static_assert(DS41F_FIRST_ROTATED_DIM / CORE_SLICE_DIMS == CORE_SLICES - 1u &&
		      DS41F_FIRST_ROTATED_DIM % CORE_STEP_DIMS == 0,
	      "the rotated dims are whole steps of the last slice");
static_assert(
	CORE_HEADS *CORE_SOFTMAX_LANES % THREADS_PER_WARP == 0 &&
		CORE_STAGES == CORE_KEY_HALVES &&
		DS41F_HEADS_VALUE % CORE_HEADS == 0 &&
		DS41F_SELECTED % CORE_GROUP_KEYS == 0,
	"whole warps run the softmax, the ring's two stages alternate, groups and heads divide evenly");

/* What one row reads: its session's ring and pool, its selection, and how much of the pool it sees. */
struct core_row {
	const unsigned char *ring;
	const unsigned char *pool; /* NULL without a pool */
	const int32_t *selection; /* NULL without a pool */
	int32_t position; /* the block core's: the block's last */
	int32_t block_first; /* the block core's: the block's first position */
	uint32_t visible; /* entries below (p + 1) / pool_ratio */
	uint32_t pool_entries; /* of a session's pool */
};

__device__ static __forceinline__ uint32_t core_shared_address(const void *place)
{
	return (uint32_t)__cvta_generic_to_shared(place);
}

/* 16 bytes into shared memory, past the registers and the L1: source_bytes (16 or 0) from the arena, zeros after. */
__device__ static __forceinline__ void
core_copy_chunk(void *place, const void *source, uint32_t source_bytes)
{
	asm volatile("cp.async.cg.shared.global [%0], [%1], %2, %3;\n" ::"r"(
			     core_shared_address(place)),
		     "l"(source), "n"((int)CORE_CHUNK_BYTES), "r"(source_bytes)
		     : "memory");
}

/* Every asynchronous copy the thread began has arrived. */
__device__ static __forceinline__ void core_wait_copies(void)
{
	asm volatile("cp.async.wait_all;\n" ::: "memory");
}

/* 8 x 8 matrices of 16-bit elements: lanes 8 m .. 8 m + 7 give the rows of matrix m; register m receives row g,
 * elements 2 t and 2 t + 1 (transposed: rows 2 t and 2 t + 1, element g). */
#define CORE_LOAD_MATRICES(function_name, instruction)                  \
	__device__ static __forceinline__ void function_name(           \
		uint32_t registers[REGISTERS_PER_OPERAND_A],            \
		const void *place)                                      \
	{                                                               \
		asm volatile(instruction " {%0, %1, %2, %3}, [%4];\n"   \
			     : "=r"(registers[LOW_OUTPUT_LOW_INPUTS]),  \
			       "=r"(registers[HIGH_OUTPUT_LOW_INPUTS]), \
			       "=r"(registers[LOW_OUTPUT_HIGH_INPUTS]), \
			       "=r"(registers[HIGH_OUTPUT_HIGH_INPUTS]) \
			     : "r"(core_shared_address(place))          \
			     : "memory");                               \
	}
CORE_LOAD_MATRICES(core_load_matrices,
		   "ldmatrix.sync.aligned.m8n8.x4.shared.b16")
CORE_LOAD_MATRICES(core_load_matrices_transposed,
		   "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16")

__device__ static __forceinline__ void
core_load_two_matrices(uint32_t registers[CORE_OPERAND_B_REGISTERS],
		       const void *place)
{
	asm volatile(
		"ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
		: "=r"(registers[0]), "=r"(registers[1])
		: "r"(core_shared_address(place))
		: "memory");
}

/* Where chunk `chunk` of key `key` lies in a stage. */
__device__ static __forceinline__ uint32_t core_place(uint32_t key,
						      uint32_t chunk)
{
	return key * CORE_ROW_BYTES +
	       (chunk ^ (key & CORE_SWIZZLE_MASK)) * CORE_CHUNK_BYTES;
}

/* The index of key `key` of the row: a position for the window, an entry for the pool; -1 for none. The block core's
 * (is_block): key k is position b - 128 + k of the block's first b, none below 0 or past the block's last. */
template <bool is_block = false>
__device__ static __forceinline__ int32_t
core_key_index(const struct core_row *row, uint32_t key)
{
	if (is_block) {
		const int32_t key_position =
			row->block_first - (int32_t)DS41F_WINDOW + (int32_t)key;
		return key_position < 0 || key_position > row->position ?
			       -1 :
			       key_position;
	}
	if (key < DS41F_WINDOW) {
		const int32_t key_position = row->position -
					     (int32_t)(DS41F_WINDOW - 1u) +
					     (int32_t)key;
		return key_position < 0 ? -1 : key_position;
	}
	const int32_t entry = row->selection[key - DS41F_WINDOW];
	LINEAR_DEVICE_CHECK(entry >= -1 && entry < (int32_t)row->visible);
	return entry >= 0 && (uint32_t)entry < row->pool_entries ? entry : -1;
}

/* The row of key `key` of index `index` (not -1), or of a pool of FP4 records its record; of the block core every
 * key's is the ring's. */
template <bool is_block = false, bool records = false>
__device__ static __forceinline__ const unsigned char *
core_key_row(const struct core_row *row, uint32_t key, int32_t index)
{
	return is_block || key < DS41F_WINDOW ?
		       row->ring + (size_t)((uint32_t)index & CORE_RING_MASK) *
					   CORE_ROW_BYTES :
		       row->pool + (size_t)index *
					   (records ?
						    DS41F_POOL_FP4_ENTRY_BYTES :
						    CORE_ROW_BYTES);
}

/* The copies of key `key` from its row key_row into a stage: of each line of 8 chunks (128 bytes, the banks once)
 * those from first_chunk on, chunk_step apart; zeros for a key_row of NULL, which reads nothing (stand_in, an arena
 * address, stands for its source). Unrolled, a copy is one instruction: its places in the lines apart by constants. */
__device__ static __forceinline__ void
core_copy_row(unsigned char *stage, uint32_t key, const unsigned char *key_row,
	      const unsigned char *stand_in, uint32_t first_chunk,
	      uint32_t chunk_step)
{
	const unsigned char *const source = key_row != NULL ? key_row :
							      stand_in;
	const uint32_t source_bytes = key_row != NULL ? CORE_CHUNK_BYTES : 0u;
#pragma unroll
	for (uint32_t taken = 0; taken < CORE_LINE_CHUNKS / chunk_step;
	     taken++) {
		const uint32_t chunk = first_chunk + taken * chunk_step;
		unsigned char *const place = stage + core_place(key, chunk);
#pragma unroll
		for (uint32_t line = 0;
		     line < CORE_ROW_CHUNKS / CORE_LINE_CHUNKS; line++) {
			core_copy_chunk(place + line * CORE_LINE_BYTES,
					source + chunk * CORE_CHUNK_BYTES +
						line * CORE_LINE_BYTES,
					source_bytes);
		}
	}
}

/* The output's head place (in heads from the output's start) of row row_index's head `head`: output_row_heads 0 the
 * full rows', else the rank's own rows' (head - first_head). */
__device__ static __forceinline__ size_t
core_output_head(const struct ds41f_attention_core_arguments_record &arguments,
		 uint32_t row_index, uint32_t head)
{
	return arguments.output_row_heads == 0 ?
		       (size_t)row_index * DS41F_HEADS_VALUE + head :
		       (size_t)row_index * arguments.output_row_heads + head -
			       arguments.first_head;
}

/* core_copy_row of key `key` of group `group`, of index `index` (-1: none); the ring's first row the stand-in. */
template <bool is_block>
__device__ static __forceinline__ void
core_copy_key(const struct core_row *row, unsigned char *stage, uint32_t group,
	      uint32_t key, int32_t index, uint32_t first_chunk,
	      uint32_t chunk_step)
{
	core_copy_row(stage, key,
		      index >= 0 ?
			      core_key_row<is_block>(
				      row, group * CORE_GROUP_KEYS, index) :
			      NULL,
		      row->ring, first_chunk, chunk_step);
}

/* The copies of group `group` into its stage: thread i takes key i / 8, chunks i % 8, i % 8 + 8, ..; the first
 * thread of a key puts its index among the stage's. */
template <bool is_block>
__device__ static __forceinline__ void
core_issue(const struct core_row *row, unsigned char *stage,
	   int32_t *stage_indices, uint32_t group, int32_t index)
{
	const uint32_t key = threadIdx.x / CORE_THREADS_PER_KEY,
		       first_chunk = threadIdx.x % CORE_THREADS_PER_KEY;
	core_copy_key<is_block>(row, stage, group, key, index, first_chunk,
				CORE_THREADS_PER_KEY);
	if (first_chunk == 0) {
		stage_indices[key] = index;
	}
}

/* The warp's scores of one group over its slice, one chain from +0. Operand A, keys by dims, from the stage: the
 * matrices (keys 0 .. 7, 8 .. 15) by (the step's two chunks). */
__device__ static __forceinline__ void
core_scores(const unsigned char *stage, uint32_t slice, uint32_t lane,
	    const uint32_t queries[CORE_STEPS][CORE_OPERAND_B_REGISTERS],
	    float sums[ELEMENTS_PER_LANE])
{
	const uint32_t matrix = lane / CORE_MATRIX_ROWS;
	const uint32_t key = lane % CORE_MATRIX_ROWS +
			     matrix % CORE_KEY_HALVES * CORE_HALF_GROUP;
	uint32_t operands
		[CORE_STEPS]
		[REGISTERS_PER_OPERAND_A]; /* every load first: one wait, not one a step */
#pragma unroll
	for (uint32_t step = 0; step < CORE_STEPS; step++) {
		core_load_matrices(
			operands[step],
			stage + core_place(key,
					   (slice * CORE_SLICE_DIMS +
					    step * CORE_STEP_DIMS) /
							   CORE_CHUNK_HALVES +
						   matrix / CORE_KEY_HALVES));
	}
#pragma unroll
	for (uint32_t step = 0; step < CORE_STEPS; step++) {
		linear_tensor_core<LINEAR_FORM_CODES>(sums, operands[step],
						      queries[step][0],
						      queries[step][1]);
	}
}

/* The warp's scores of a group into the partials: keys g and g + 8 of heads 2 t and 2 t + 1. */
__device__ static __forceinline__ void
core_partials(const unsigned char *stage, uint32_t slice, uint32_t lane,
	      const uint32_t queries[CORE_STEPS][CORE_OPERAND_B_REGISTERS],
	      float *partials)
{
	const uint32_t lane_group = lane / LANES_PER_LANE_GROUP,
		       lane_place = lane % LANES_PER_LANE_GROUP;
	float sums[ELEMENTS_PER_LANE] = { 0.0f, 0.0f, 0.0f, 0.0f };
	core_scores(stage, slice, lane, queries, sums);
	float *slice_partials =
		partials +
		(slice * CORE_GROUP_KEYS + lane_group) * CORE_PARTIAL_ROW +
		lane_place * COLUMNS_PER_LANE;
	*(float2 *)slice_partials = make_float2(sums[LOW_OUTPUT_EVEN_COLUMN],
						sums[LOW_OUTPUT_ODD_COLUMN]);
	*(float2 *)(slice_partials + CORE_HALF_GROUP * CORE_PARTIAL_ROW) =
		make_float2(sums[HIGH_OUTPUT_EVEN_COLUMN],
			    sums[HIGH_OUTPUT_ODD_COLUMN]);
}

/* A head's scores of keys j and j + 8 of a group (lane j of its 8), and the group's largest in all 8 lanes. */
__device__ static __forceinline__ float
core_group_scores(const float *partials, const int32_t *indices, uint32_t head,
		  uint32_t head_lane, float scores[CORE_KEY_HALVES])
{
#pragma unroll
	for (uint32_t half = 0; half < CORE_KEY_HALVES; half++) {
		const uint32_t key = head_lane + half * CORE_HALF_GROUP;
		float sum = 0.0f;
#pragma unroll
		for (uint32_t slice = 0; slice < CORE_SLICES; slice++) {
			sum += partials[(slice * CORE_GROUP_KEYS + key) *
						CORE_PARTIAL_ROW +
					head];
		}
		scores[half] = indices[key] < 0 ? -INFINITY :
						  sum * DS41F_ATTENTION_CORE_SCALE;
	}
	float largest = fmaxf(scores[0], scores[1]);
	for (uint32_t distance = 1u; distance < CORE_SOFTMAX_LANES;
	     distance <<= 1u) {
		largest =
			fmaxf(largest, __shfl_xor_sync(CORE_EVERY_LANE, largest,
						       (int)distance));
	}
	return largest;
}

/* A weight of P V as the order stores it: p in FP16; or p rounded to bfloat16, then times 2^14 in FP16. */
template <bool reference_order>
__device__ static __forceinline__ uint16_t core_weight(float probability)
{
	if (reference_order) {
		return __half_as_ushort(__float2half_rn(
			linear_bfloat16_value(
				linear_bfloat16_bits(probability)) *
			DS41F_ATTENTION_CORE_WEIGHT_SCALE));
	}
	return __half_as_ushort(__float2half_rn(probability));
}

/* The fixed order's softmax of one group for one head by its 8 lanes. True where the head's maximum rose by more
 * than the step: O and the sum are then multiplied by factors[head]. */
__device__ static __forceinline__ bool
core_softmax(const float *partials, const int32_t *indices, uint16_t *probs,
	     float *factors, uint32_t head, uint32_t head_lane, float *maximum,
	     float *total)
{
	float scores[CORE_KEY_HALVES];
	const float largest =
		core_group_scores(partials, indices, head, head_lane, scores);
	const bool rescaled = largest > *maximum + DS41F_ATTENTION_CORE_RESCALE_STEP;
	const float factor = rescaled ? expf(*maximum - largest) : 1.0f;
	*maximum = rescaled ? largest : *maximum;
	float group_sum = 0.0f;
#pragma unroll
	for (uint32_t half = 0; half < CORE_KEY_HALVES; half++) {
		const float probability = expf(scores[half] - *maximum);
		const uint32_t chunk =
			half ^ ((head >> CORE_PROBS_SWIZZLE_SHIFT) & 1u);
		probs[head * CORE_GROUP_KEYS + chunk * CORE_CHUNK_HALVES +
		      head_lane] = core_weight<false>(probability);
		group_sum += probability;
	}
	for (uint32_t distance = 1u; distance < CORE_SOFTMAX_LANES;
	     distance <<= 1u) {
		group_sum += __shfl_xor_sync(CORE_EVERY_LANE, group_sum,
					     (int)distance);
	}
	*total = *total * factor + group_sum;
	if (head_lane == 0) {
		factors[head] = factor;
	}
	return rescaled;
}

/* O^T += V^T P^T over the warp's slice: operand A (dims by keys) from the stage, transposed; operand B (keys by
 * heads) from P. */
__device__ static __forceinline__ void
core_values(const unsigned char *stage, const uint16_t *probs, uint32_t slice,
	    uint32_t lane, float values[CORE_STEPS][ELEMENTS_PER_LANE])
{
	const uint32_t matrix = lane / CORE_MATRIX_ROWS,
		       head = lane % CORE_MATRIX_ROWS;
	const uint32_t key = head + matrix / CORE_KEY_HALVES * CORE_HALF_GROUP;
	const uint32_t chunk = (matrix % CORE_KEY_HALVES) ^
			       ((head >> CORE_PROBS_SWIZZLE_SHIFT) & 1u);
	uint32_t operand_b[CORE_OPERAND_B_REGISTERS];
	core_load_two_matrices(operand_b, probs + head * CORE_GROUP_KEYS +
						  chunk * CORE_CHUNK_HALVES);
	uint32_t operands_a[CORE_STEPS][REGISTERS_PER_OPERAND_A];
#pragma unroll
	for (uint32_t step = 0; step < CORE_STEPS; step++) {
		core_load_matrices_transposed(
			operands_a[step],
			stage + core_place(key,
					   (slice * CORE_SLICE_DIMS +
					    step * CORE_STEP_DIMS) /
							   CORE_CHUNK_HALVES +
						   matrix % CORE_KEY_HALVES));
	}
#pragma unroll
	for (uint32_t step = 0; step < CORE_STEPS; step++) {
		linear_tensor_core<LINEAR_FORM_CODES>(values[step],
						      operands_a[step],
						      operand_b[0],
						      operand_b[1]);
	}
}

/* The bits of a value of O at dim `dim` of its head's 512: over the denominator (the reference order's O first times
 * 2^-14, exact), rounded to bfloat16; a rotated dim (448 .. 511) turned back from its pair's rounded values, the
 * partner partner_lanes lanes away (x1 of an even dim, x0 of an odd one), and rounded again. The lanes of a warp
 * call it together, their dims all rotated or none. */
template <bool reference_order>
__device__ static __forceinline__ uint32_t
core_output_bits(float value, float denominator, const float *rotation,
		 uint32_t dim, uint32_t partner_lanes)
{
	uint32_t bits = linear_bfloat16_bits(
		(reference_order ? value * DS41F_ATTENTION_CORE_WEIGHT_UNSCALE :
				   value) /
		denominator);
	if (dim >= DS41F_FIRST_ROTATED_DIM) {
		const float rounded = linear_bfloat16_value(bits);
		const float partner = __shfl_xor_sync(CORE_EVERY_LANE, rounded,
						      (int)partner_lanes);
		const float *angle =
			rotation + (dim - DS41F_FIRST_ROTATED_DIM) /
					   DS41F_PAIR_VALUES *
					   DS41F_PAIR_VALUES;
		bits = linear_bfloat16_bits(
			dim % DS41F_PAIR_VALUES == 0 ?
				fmaf(rounded, angle[0], partner * angle[1]) :
				fmaf(rounded, angle[0], -(partner * angle[1])));
	}
	return bits;
}

/* The fixed order's epilogue of a warp (core_output_bits; a pair's partner is lane 4 (g ^ 1) + t), through the
 * warp's staging rows, 16-byte stores of its heads' rows. output: the block's first head of its row. */
__device__ static __forceinline__ void
core_finish(const float values[CORE_STEPS][ELEMENTS_PER_LANE],
	    const float *denominators, const float *rotation, uint32_t slice,
	    uint32_t lane, uint16_t *staged, uint16_t *output)
{
	const uint32_t lane_group = lane / LANES_PER_LANE_GROUP,
		       lane_place = lane % LANES_PER_LANE_GROUP;
#pragma unroll
	for (uint32_t step = 0; step < CORE_STEPS; step++) {
#pragma unroll
		for (uint32_t element = 0; element < ELEMENTS_PER_LANE;
		     element++) {
			const uint32_t head = lane_place * COLUMNS_PER_LANE +
					      element % COLUMNS_PER_LANE;
			const uint32_t dim =
				step * CORE_STEP_DIMS + lane_group +
				element / COLUMNS_PER_LANE * CORE_HALF_GROUP;
			staged[head * CORE_STAGED_HALVES + dim] =
				(uint16_t)core_output_bits<false>(
					values[step][element],
					denominators[head], rotation,
					slice * CORE_SLICE_DIMS + dim,
					LANES_PER_LANE_GROUP);
		}
	}
	__syncwarp();
	for (uint32_t chunk = lane; chunk < CORE_HEADS * CORE_SLICE_CHUNKS;
	     chunk += THREADS_PER_WARP) {
		const uint32_t head = chunk / CORE_SLICE_CHUNKS,
			       piece = chunk % CORE_SLICE_CHUNKS;
		*(uint4 *)(output + (size_t)head * DS41F_HEAD_DIMS +
			   slice * CORE_SLICE_DIMS +
			   piece * CORE_CHUNK_HALVES) =
			*(const uint4 *)(staged + head * CORE_STAGED_HALVES +
					 piece * CORE_CHUNK_HALVES);
	}
}

/* The fixed order's pass: the groups through the ring of 2 stages, the next group's copies issued and the index of
 * the one after read while this one is computed; each warp its slice's partial scores, then the softmax in the heads'
 * lanes, O and the sum rescaled where a head's maximum rose by more than the step, then P V. queries: head g's of
 * the row for lane 4 g + t, from dim 2 t. is_block: the block core's keys. */
template <bool is_block>
__device__ static __forceinline__ void
core_fixed_pass(const struct core_row *row, const uint16_t *queries,
		uint32_t first_group, uint32_t end_group, unsigned char *shared,
		float *maximum, float *total,
		float values[CORE_STEPS][ELEMENTS_PER_LANE])
{
	const uint32_t warp = threadIdx.x / THREADS_PER_WARP,
		       lane = threadIdx.x % THREADS_PER_WARP;
	const uint32_t lane_place = lane % LANES_PER_LANE_GROUP;
	const uint32_t softmax_head = threadIdx.x / CORE_SOFTMAX_LANES,
		       head_lane = threadIdx.x % CORE_SOFTMAX_LANES;
	const uint32_t copy_key = threadIdx.x / CORE_THREADS_PER_KEY;
	float *partials = (float *)(shared + CORE_PARTIALS_OFFSET);
	float *factors = (float *)(shared + CORE_FACTORS_OFFSET);
	uint16_t *probs = (uint16_t *)(shared + CORE_PROBS_OFFSET);
	int32_t *indices = (int32_t *)(shared + CORE_INDICES_OFFSET);
	/* operand B of each step: dims 2 t, 2 t + 1 and 2 t + 8, 2 t + 9 of the warp's slice */
	uint32_t slice_queries[CORE_STEPS][CORE_OPERAND_B_REGISTERS];
#pragma unroll
	for (uint32_t step = 0; step < CORE_STEPS; step++) {
		const uint16_t *const dims = queries + warp * CORE_SLICE_DIMS +
					     step * CORE_STEP_DIMS;
		slice_queries[step][0] = *(const uint32_t *)dims;
		slice_queries[step][1] =
			*(const uint32_t *)(dims + CORE_HALF_GROUP);
	}
	int32_t index_ahead = core_key_index<is_block>(
		row, first_group * CORE_GROUP_KEYS + copy_key);
	core_issue<is_block>(row, shared, indices, first_group, index_ahead);
	if (first_group + 1u < end_group) {
		index_ahead = core_key_index<is_block>(
			row, (first_group + 1u) * CORE_GROUP_KEYS + copy_key);
	}
	for (uint32_t group = first_group; group < end_group; group++) {
		const uint32_t stage = (group - first_group) % CORE_STAGES,
			       other_stage = stage ^ 1u;
		const unsigned char *stage_rows =
			shared + stage * CORE_STAGE_BYTES;
		core_wait_copies();
		__syncthreads(); /* this group has arrived; every warp is past the other stage */
		if (group + 1u < end_group) {
			core_issue<is_block>(
				row, shared + other_stage * CORE_STAGE_BYTES,
				indices + other_stage * CORE_GROUP_KEYS,
				group + 1u, index_ahead);
			if (group + CORE_INDICES_AHEAD < end_group) {
				index_ahead = core_key_index<is_block>(
					row, (group + CORE_INDICES_AHEAD) *
							     CORE_GROUP_KEYS +
						     copy_key);
			}
		}
		core_partials(stage_rows, warp, lane, slice_queries, partials);
		__syncthreads();
		bool rescaled = false;
		if (softmax_head < CORE_HEADS) {
			rescaled = core_softmax(
				partials, indices + stage * CORE_GROUP_KEYS,
				probs, factors, softmax_head, head_lane,
				maximum, total);
		}
		if (__syncthreads_or((int)rescaled) != 0) {
#pragma unroll
			for (uint32_t step = 0; step < CORE_STEPS; step++) {
#pragma unroll
				for (uint32_t element = 0;
				     element < ELEMENTS_PER_LANE; element++) {
					values[step][element] *= factors
						[lane_place * COLUMNS_PER_LANE +
						 element % COLUMNS_PER_LANE];
				}
			}
		}
		core_values(stage_rows, probs, warp, lane, values);
	}
}

/* What a block reads of its row (blockIdx.x): false for a row from row_count on, which leaves before any barrier.
 * first_group, end_group: the groups that hold a key, from the first window position not below 0 to the last
 * selected entry; of the block core (is_block: the row's block, its session's consecutive rows from the block's first
 * position b, no pool) those of keys 0 .. 128 + its rows - 1, positions b - 128 to the block's last. */
template <bool is_block = false>
__device__ static __forceinline__ bool
core_row_open(const struct ds41f_attention_core_arguments_record arguments,
	      const unsigned char *arena, struct core_row *row,
	      uint32_t *first_group, uint32_t *end_group)
{
	const uint32_t row_index = blockIdx.x;
	const uint32_t row_count =
		((const struct step_block *)(arena + arguments.step_offset))
			->row_count;
	const uint32_t step_row_index = arguments.step_row_first + row_index;
	/* (a span's launch, step_row_first, is one of several over the step's rows: its grid does not bound them;
	 * a slab's view may hold none) */
	if (step_row_index >= row_count) {
		return false;
	}
	const struct step_row_record *step_row =
		(const struct step_row_record *)(arena + arguments.step_offset +
						 STEP_BLOCK_BYTES_VALUE) +
		step_row_index;
	/* a full step's row whose output at this decoder layer nothing reads (step_records.h's cone) */
	if (arguments.cone_layer != 0 &&
	    STEP_ROW_CONE_SKIPS(step_row->flags,
				arguments.cone_layer -
					DS41F_DECODER_FIRST_LAYER)) {
		return false;
	}
	const uint32_t ratio = arguments.pool_ratio,
		       position = (uint32_t)step_row->position;
	const uint64_t session = step_row->session_slot;
	LINEAR_DEVICE_CHECK(step_row->position >= 0 &&
			    position < arguments.context_token_limit &&
			    session < arguments.session_capacity);
	row->ring = arena + arguments.ring_offset +
		    session * arguments.ring_session_stride;
	row->position = (int32_t)position;
	row->pool_entries = ratio == 0 ? 0u :
					 arguments.context_token_limit / ratio;
	row->pool = ratio == 0 ?
			    NULL :
			    arena + arguments.pool_offset +
				    session * arguments.pool_session_stride;
	row->selection =
		ratio == 0 ?
			NULL :
			(const int32_t *)(arena + arguments.selection_offset) +
				(size_t)row_index * DS41F_SELECTED;
	row->visible = ratio == 0 ? 0u : (position + 1u) / ratio;
	const uint32_t selected =
		row->visible < DS41F_SELECTED ? row->visible : DS41F_SELECTED;
	*first_group = (position + 1u >= DS41F_WINDOW ?
				0u :
				DS41F_WINDOW - 1u - position) /
		       CORE_GROUP_KEYS;
	*end_group = CORE_WINDOW_GROUPS +
		     (selected + CORE_GROUP_KEYS - 1u) / CORE_GROUP_KEYS;
	if (is_block) {
		/* the row's block: the run of the step's rows of its session at consecutive positions around it (a
		 * BATCHED draft's slab holds several verifiers' blocks; a thin draft's rows are all one block) */
		const struct step_row_record *const rows = step_row - row_index;
		uint32_t start = row_index, end = row_index;
		while (start != 0 && rows[start - 1u].session_slot == step_row->session_slot &&
		       rows[start - 1u].position + 1 == rows[start].position)
			start--;
		while (end + 1u < row_count && rows[end + 1u].session_slot == step_row->session_slot &&
		       rows[end + 1u].position == rows[end].position + 1)
			end++;
		const uint32_t first = (uint32_t)rows[start].position, block_rows = end - start + 1u;
		LINEAR_DEVICE_CHECK(ratio == 0 && position == first + (row_index - start));
		row->block_first = (int32_t)first;
		row->position = (int32_t)(first + block_rows - 1u);
		*first_group =
			(first >= DS41F_WINDOW ? 0u : DS41F_WINDOW - first) /
			CORE_GROUP_KEYS;
		*end_group =
			(DS41F_WINDOW + block_rows + CORE_GROUP_KEYS - 1u) /
			CORE_GROUP_KEYS;
	}
	return true;
}

/* The fixed order's core of a block (ds41f_attention_core_records.h), or the block core's (is_block); core_shared: its
 * dynamic shared memory. */
template <bool is_block>
__device__ static __forceinline__ void
core_attention(const struct ds41f_attention_core_arguments_record arguments,
	       unsigned char *arena, unsigned char *core_shared)
{
	struct core_row row;
	uint32_t first_group, end_group;
	if (!core_row_open<is_block>(arguments, arena, &row, &first_group,
				     &end_group)) {
		return;
	}
	LINEAR_DEVICE_CHECK(
		blockDim.x == CORE_THREADS &&
		arguments.first_head + gridDim.y * CORE_HEADS <=
			DS41F_HEADS_VALUE &&
		(arguments.output_row_heads == 0 ||
		 gridDim.y * CORE_HEADS <= arguments.output_row_heads));
	const uint32_t row_index = blockIdx.x;
	const uint32_t warp = threadIdx.x / THREADS_PER_WARP,
		       lane = threadIdx.x % THREADS_PER_WARP;
	const uint32_t lane_group = lane / LANES_PER_LANE_GROUP,
		       lane_place = lane % LANES_PER_LANE_GROUP;
	const uint32_t first_head =
		arguments.first_head + blockIdx.y * CORE_HEADS;
	const uint32_t softmax_head = threadIdx.x / CORE_SOFTMAX_LANES,
		       head_lane = threadIdx.x % CORE_SOFTMAX_LANES;
	const uint16_t *head_queries =
		(const uint16_t *)(arena + arguments.queries_offset) +
		((size_t)row_index * DS41F_HEADS_VALUE + first_head +
		 lane_group) *
			DS41F_HEAD_DIMS +
		lane_place * COLUMNS_PER_LANE;
	float maximum = DS41F_ATTENTION_CORE_SCORE_FLOOR, total = 0.0f;
	float values[CORE_STEPS][ELEMENTS_PER_LANE] = {};
	core_fixed_pass<is_block>(&row, head_queries, first_group, end_group,
				  core_shared, &maximum, &total, values);
	float *const factors = (float *)(core_shared + CORE_FACTORS_OFFSET);
	__syncthreads(); /* every warp is past its last P V */
	if (softmax_head < CORE_HEADS && head_lane == 0) {
		factors[softmax_head] =
			total +
			expf(((const float *)(arena + arguments.sinks_offset))
				     [first_head + softmax_head] -
			     maximum);
	}
	__syncthreads();
	core_finish(values, factors,
		    (const float *)(arena + arguments.rotation_offset) +
			    (size_t)row_index * CORE_ROTATION_ROW_FLOATS,
		    warp, lane,
		    (uint16_t *)core_shared +
			    warp * CORE_HEADS * CORE_STAGED_HALVES,
		    (uint16_t *)(arena + arguments.output_offset) +
			    core_output_head(arguments, row_index, first_head) *
				    DS41F_HEAD_DIMS);
}

#if !LINEAR_THREAD_SUMS /* class 80's arithmetic: ds41f_attention_exact.cuh has class 120's */
/* A batch of the thread's asynchronous copies: those it began since its last batch. */
__device__ static __forceinline__ void core_commit_copies(void)
{
	asm volatile("cp.async.commit_group;\n" ::: "memory");
}

/* Every batch of the thread's but its last `pending` has arrived. */
template <uint32_t pending>
__device__ static __forceinline__ void core_wait_batches(void)
{
	asm volatile("cp.async.wait_group %0;\n" ::"n"((int)pending)
		     : "memory");
}

/* core_copy_row's places of key `key`'s FP4 record (NULL: zeros) as FP16, thread `thread` of the key's 8: its scale
 * groups 8 j + thread, loaded first, then turned and stored. */
__device__ static __forceinline__ void
core_record_row(unsigned char *stage, uint32_t key, const unsigned char *record,
		uint32_t thread)
{
	uint2 codes[CORE_RECORD_GROUPS_A_THREAD];
	uint32_t scales[CORE_RECORD_GROUPS_A_THREAD];
#pragma unroll
	for (uint32_t taken = 0; taken < CORE_RECORD_GROUPS_A_THREAD; taken++) {
		const uint32_t group = taken * CORE_THREADS_PER_KEY + thread;
		codes[taken] =
			record != NULL ?
				*(const uint2
					  *)(record +
					     group * CORE_RECORD_GROUP_CODE_BYTES) :
				make_uint2(0u, 0u);
		scales[taken] =
			record != NULL ?
				record[DS41F_POOL_FP4_CODES_BYTES + group] :
				0u;
	}
#pragma unroll
	for (uint32_t taken = 0; taken < CORE_RECORD_GROUPS_A_THREAD; taken++) {
		const uint32_t chunk = (taken * CORE_THREADS_PER_KEY + thread) *
				       CORE_RECORD_GROUP_CHUNKS;
		*(uint4 *)(stage + core_place(key, chunk)) =
			fp4_halves(codes[taken].x, scales[taken]);
		*(uint4 *)(stage + core_place(key, chunk + 1u)) =
			fp4_halves(codes[taken].y, scales[taken]);
	}
}

/* The rows of keys first_key .. end_key - 1 of the row into key_rows (NULL: no key), CORE_INDEX_ROUNDS of `threads`
 * threads, every read of the selection begun before the first is waited for. */
template <uint32_t threads, bool records = false>
__device__ static __forceinline__ void
core_key_rows(const struct core_row *row, uint32_t first_key, uint32_t end_key,
	      const unsigned char **key_rows)
{
	int32_t indices[(CORE_KEYS + threads - 1u) / threads];
#pragma unroll
	for (uint32_t round = 0; round < (CORE_KEYS + threads - 1u) / threads;
	     round++) {
		const uint32_t key = first_key + round * threads + threadIdx.x;
		indices[round] = key < end_key ? core_key_index(row, key) : -1;
	}
#pragma unroll
	for (uint32_t round = 0; round < (CORE_KEYS + threads - 1u) / threads;
	     round++) {
		const uint32_t key = first_key + round * threads + threadIdx.x;
		if (key < end_key) {
			key_rows[key] =
				indices[round] < 0 ?
					NULL :
					core_key_row<false, records>(
						row, key, indices[round]);
		}
	}
}

/* The chains of slice `slice` of the warp's group for each of `tiles` tiles of 8 heads (core_scores's, each from
 * +0): operand A (keys by dims) from the stage once for every tile; operand B (dims by heads) of each tile and step
 * from the queries in shared memory, two steps a load. */
template <uint32_t tiles>
__device__ static __forceinline__ void
core_slice_scores(const unsigned char *stage, const unsigned char *queries,
		  uint32_t slice, uint32_t lane,
		  float chains[tiles][ELEMENTS_PER_LANE])
{
	const uint32_t matrix = lane / CORE_MATRIX_ROWS,
		       matrix_row = lane % CORE_MATRIX_ROWS;
	const uint32_t key =
		matrix_row + matrix % CORE_KEY_HALVES * CORE_HALF_GROUP;
	uint32_t operands[CORE_STEPS][REGISTERS_PER_OPERAND_A];
#pragma unroll
	for (uint32_t step = 0; step < CORE_STEPS; step++) {
		core_load_matrices(
			operands[step],
			stage + core_place(key,
					   (slice * CORE_SLICE_DIMS +
					    step * CORE_STEP_DIMS) /
							   CORE_CHUNK_HALVES +
						   matrix / CORE_KEY_HALVES));
	}
#pragma unroll
	for (uint32_t tile = 0; tile < tiles; tile++) {
		uint32_t tile_queries[CORE_STEPS][CORE_OPERAND_B_REGISTERS];
#pragma unroll
		for (uint32_t step = 0; step < CORE_STEPS;
		     step += CORE_KEY_HALVES) {
			uint32_t registers[REGISTERS_PER_OPERAND_A];
			core_load_matrices(
				registers,
				queries +
					(tile * CORE_HEADS + matrix_row) *
						CORE_QUERY_ROW_BYTES +
					(slice * CORE_SLICE_DIMS +
					 step * CORE_STEP_DIMS +
					 matrix * CORE_CHUNK_HALVES) *
						sizeof(uint16_t));
			tile_queries[step][0] = registers[0];
			tile_queries[step][1] = registers[1];
			tile_queries[step + 1u][0] =
				registers[CORE_OPERAND_B_REGISTERS];
			tile_queries[step + 1u][1] =
				registers[CORE_OPERAND_B_REGISTERS + 1u];
		}
#pragma unroll
		for (uint32_t step = 0; step < CORE_STEPS; step++) {
			linear_tensor_core<LINEAR_FORM_CODES>(
				chains[tile], operands[step],
				tile_queries[step][0], tile_queries[step][1]);
		}
	}
}

/* The reference order's scores of a block (ds41f_attention_core_records.h): its row, `tiles` tiles of 8 heads and the
 * tile of groups z. The heads' queries come into shared memory (rows CORE_QUERY_ROW_BYTES apart: the 8 rows of a
 * matrix across the banks); warp w takes the tile's group w, if it holds a key, through a stage of its own (a copy
 * instruction the lines of 4 keys), read once for every head: each slice's chain from +0 (core_scores) added from +0
 * in slice order as core_group_scores adds the partials, into scores [row][head][key]. */
template <uint32_t tiles, bool records = false>
__device__ static __forceinline__ void
core_tile_scores(const struct ds41f_attention_core_arguments_record arguments,
		 unsigned char *arena, unsigned char *shared)
{
	struct core_row row;
	uint32_t first_group, end_group;
	const uint32_t tile_group = blockIdx.z * CORE_TILE_GROUPS;
	if (!core_row_open(arguments, arena, &row, &first_group, &end_group) ||
	    tile_group >= end_group ||
	    tile_group + CORE_TILE_GROUPS <= first_group) {
		return; /* every thread: no key of the row in the tile */
	}
	LINEAR_DEVICE_CHECK(blockDim.x == CORE_THREADS &&
			    arguments.first_head +
					    gridDim.y * tiles * CORE_HEADS <=
				    DS41F_HEADS_VALUE &&
			    gridDim.z * DS41F_ATTENTION_CORE_TILE_KEYS == CORE_KEYS);
	const uint32_t warp = threadIdx.x / THREADS_PER_WARP,
		       lane = threadIdx.x % THREADS_PER_WARP;
	const uint32_t lane_group = lane / LANES_PER_LANE_GROUP,
		       lane_place = lane % LANES_PER_LANE_GROUP;
	const uint32_t first_head =
		arguments.first_head + blockIdx.y * tiles * CORE_HEADS;
	unsigned char *const queries = shared + CORE_TILE_QUERIES_OFFSET;
	const unsigned char **const key_rows =
		(const unsigned char **)(shared + CORE_TILE_QUERIES_OFFSET +
					 tiles * CORE_HEADS *
						 CORE_QUERY_ROW_BYTES);
	const unsigned char *const block_queries =
		arena + arguments.queries_offset +
		((size_t)blockIdx.x * DS41F_HEADS_VALUE + first_head) *
			DS41F_HEAD_DIMS * sizeof(uint16_t);
	for (uint32_t chunk = threadIdx.x;
	     chunk < tiles * CORE_HEADS * CORE_ROW_CHUNKS;
	     chunk += CORE_THREADS) {
		const uint32_t head = chunk / CORE_ROW_CHUNKS,
			       piece = chunk % CORE_ROW_CHUNKS;
		core_copy_chunk(queries + head * CORE_QUERY_ROW_BYTES +
					piece * CORE_CHUNK_BYTES,
				block_queries + head * CORE_ROW_BYTES +
					piece * CORE_CHUNK_BYTES,
				CORE_CHUNK_BYTES);
	}
	const uint32_t first_key = tile_group * CORE_GROUP_KEYS;
	if (threadIdx.x < DS41F_ATTENTION_CORE_TILE_KEYS) {
		const uint32_t key = first_key + threadIdx.x;
		const int32_t index =
			key >= first_group * CORE_GROUP_KEYS &&
					key < end_group * CORE_GROUP_KEYS ?
				core_key_index(&row, key) :
				-1;
		key_rows[threadIdx.x] =
			index < 0 ?
				NULL :
				core_key_row<false, records>(&row, key, index);
	}
	__syncthreads(); /* the tile's rows */
	const uint32_t group = tile_group + warp;
	const bool has_keys = group >= first_group && group < end_group;
	unsigned char *const stage = shared + warp * CORE_STAGE_BYTES;
	if (has_keys) {
#pragma unroll
		for (uint32_t quarter = 0;
		     quarter < CORE_GROUP_KEYS / CORE_WARP_COPY_KEYS;
		     quarter++) {
			const uint32_t key = quarter * CORE_WARP_COPY_KEYS +
					     lane / CORE_THREADS_PER_KEY;
			if (records && group >= CORE_WINDOW_GROUPS)
				core_record_row(
					stage, key,
					key_rows[warp * CORE_GROUP_KEYS + key],
					lane % CORE_THREADS_PER_KEY);
			else
				core_copy_row(
					stage, key,
					key_rows[warp * CORE_GROUP_KEYS + key],
					row.ring, lane % CORE_THREADS_PER_KEY,
					CORE_THREADS_PER_KEY);
		}
	}
	core_wait_copies();
	__syncthreads(); /* the queries, and each warp's group */
	if (!has_keys) {
		return; /* no barrier follows */
	}
	float sums[tiles][ELEMENTS_PER_LANE] = {};
#pragma unroll 1
	for (uint32_t slice = 0; slice < CORE_SLICES; slice++) {
		float chains[tiles][ELEMENTS_PER_LANE] = {};
		core_slice_scores<tiles>(stage, queries, slice, lane, chains);
#pragma unroll
		for (uint32_t tile = 0; tile < tiles; tile++) {
#pragma unroll
			for (uint32_t element = 0; element < ELEMENTS_PER_LANE;
			     element++) {
				sums[tile][element] += chains[tile][element];
			}
		}
	}
	float *const scores =
		(float *)(arena + arguments.scores_offset) +
		((size_t)blockIdx.x * DS41F_HEADS_VALUE + first_head) *
			CORE_KEYS +
		group * CORE_GROUP_KEYS;
#pragma unroll
	for (uint32_t tile = 0; tile < tiles; tile++) {
#pragma unroll
		for (uint32_t element = 0; element < ELEMENTS_PER_LANE;
		     element++) {
			const uint32_t head = tile * CORE_HEADS +
					      lane_place * COLUMNS_PER_LANE +
					      element % COLUMNS_PER_LANE;
			const uint32_t key =
				lane_group +
				element / COLUMNS_PER_LANE * CORE_HALF_GROUP;
			scores[head * CORE_KEYS + key] =
				key_rows[warp * CORE_GROUP_KEYS + key] == NULL ?
					-INFINITY :
					sums[tile][element] *
						DS41F_ATTENTION_CORE_SCALE;
		}
	}
}

/* The reference order's softmax of the block's heads (8 * tiles) by every thread of the block, warp w heads w, w + 8,
 * .., from their scores in shared memory ([head][key]): m, a head's largest from the floor up; p = expf(s - m) of
 * each key in place of its score and its weight into all_probs ([group][head][key], each 8 heads as core_softmax
 * lays them); behind a barrier, each group's 16 p added as core_softmax adds them (key j with key j + 8, then the
 * eight sums 1, 2 and 4 apart: here in one thread) into group_sums. The caller adds the sums behind another barrier
 * (core_denominators). */
template <uint32_t tiles>
__device__ static __forceinline__ void
core_block_softmax(float *scores, uint16_t *all_probs, float *maxima,
		   float *group_sums, uint32_t first_group, uint32_t end_group)
{
	const uint32_t warp = threadIdx.x / THREADS_PER_WARP,
		       lane = threadIdx.x % THREADS_PER_WARP;
	const uint32_t first_key = first_group * CORE_GROUP_KEYS,
		       end_key = end_group * CORE_GROUP_KEYS;
#pragma unroll 1
	for (uint32_t tile = 0; tile < tiles; tile++) {
		const uint32_t head = tile * CORE_HEADS + warp;
		float *const head_scores = scores + head * CORE_KEYS;
		float largest = DS41F_ATTENTION_CORE_SCORE_FLOOR;
		for (uint32_t key = first_key + lane * CORE_CHUNK_FLOATS;
		     key < end_key; key += CORE_SOFTMAX_STRIDE) {
			const float4 four =
				*(const float4 *)(head_scores + key);
			largest = fmaxf(fmaxf(largest, fmaxf(four.x, four.y)),
					fmaxf(four.z, four.w));
		}
		for (uint32_t distance = 1u; distance < THREADS_PER_WARP;
		     distance <<= 1u) {
			largest =
				fmaxf(largest,
				      __shfl_xor_sync(CORE_EVERY_LANE, largest,
						      (int)distance));
		}
		if (lane == 0) {
			maxima[head] = largest;
		}
		for (uint32_t key = first_key + lane * CORE_CHUNK_FLOATS;
		     key < end_key; key += CORE_SOFTMAX_STRIDE) {
			const float4 four =
				*(const float4 *)(head_scores + key);
			const float4 probabilities = make_float4(
				expf(four.x - largest), expf(four.y - largest),
				expf(four.z - largest), expf(four.w - largest));
			const uint32_t place =
				key %
				CORE_GROUP_KEYS; /* of the first of the four, all in one chunk */
			*(float4 *)(head_scores + key) = probabilities;
			*(uint2 *)(all_probs +
				   (key / CORE_GROUP_KEYS * tiles + tile) *
					   CORE_HEADS * CORE_GROUP_KEYS +
				   warp * CORE_GROUP_KEYS +
				   ((place / CORE_HALF_GROUP) ^
				    ((warp >> CORE_PROBS_SWIZZLE_SHIFT) & 1u)) *
					   CORE_CHUNK_HALVES +
				   place % CORE_HALF_GROUP) =
				make_uint2(core_weight<true>(probabilities.x) |
						   (uint32_t)core_weight<true>(
							   probabilities.y)
							   << BITS_PER_HALF,
					   core_weight<true>(probabilities.z) |
						   (uint32_t)core_weight<true>(
							   probabilities.w)
							   << BITS_PER_HALF);
		}
	}
	__syncthreads();
	const uint32_t group_count = end_group - first_group;
	for (uint32_t item = threadIdx.x;
	     item < tiles * CORE_HEADS * group_count;
	     item += CORE_VALUE_THREADS) {
		const uint32_t item_head = item / group_count,
			       group = first_group + item % group_count;
		const float *const probabilities = scores +
						   item_head * CORE_KEYS +
						   group * CORE_GROUP_KEYS;
		float lane_sums[CORE_SOFTMAX_LANES];
#pragma unroll
		for (uint32_t head_lane = 0; head_lane < CORE_SOFTMAX_LANES;
		     head_lane++) {
			lane_sums[head_lane] =
				(0.0f + probabilities[head_lane]) +
				probabilities[head_lane + CORE_HALF_GROUP];
		}
#pragma unroll
		for (uint32_t stride = 1; stride < CORE_SOFTMAX_LANES;
		     stride += stride) { /* ((0 + 1) + (2 + 3)) + .. */
#pragma unroll
			for (uint32_t first = 0; first < CORE_SOFTMAX_LANES;
			     first += stride + stride) {
				lane_sums[first] = lane_sums[first] +
						   lane_sums[first + stride];
			}
		}
		group_sums[item_head * CORE_GROUPS + group] = lane_sums[0];
	}
}

/* Head h's denominator by thread h (h below heads): its groups' sums added from +0 in group order, then
 * expf(sink - m). sinks: the block's first head's. */
__device__ static __forceinline__ void
core_denominators(const float *maxima, const float *group_sums,
		  float *denominators, const float *sinks, uint32_t heads,
		  uint32_t first_group, uint32_t end_group)
{
	if (threadIdx.x < heads) {
		float total = 0.0f;
		for (uint32_t group = first_group; group < end_group; group++) {
			total += group_sums[threadIdx.x * CORE_GROUPS + group];
		}
		denominators[threadIdx.x] =
			total + expf(sinks[threadIdx.x] - maxima[threadIdx.x]);
	}
}

/* The copy of group `group`'s keys by the warp's 16 dims from dim `dim` into a stage of its ring: lane l takes key
 * l / 2, chunk l % 2, placed at chunk (l % 2) ^ (key / 4 % 2): the 8 keys of a matrix across the banks; zeros for no
 * key, which reads nothing (stand_in, an arena address, stands for its source). */
__device__ static __forceinline__ void
core_value_copy(const unsigned char *const *key_rows,
		const unsigned char *stand_in, unsigned char *stage,
		uint32_t group, uint32_t dim, uint32_t lane)
{
	const uint32_t key = lane / CORE_KEY_HALVES,
		       chunk = lane % CORE_KEY_HALVES;
	const unsigned char *const key_row =
		key_rows[group * CORE_GROUP_KEYS + key];
	core_copy_chunk(stage + key * CORE_VALUE_KEY_BYTES +
				(chunk ^ (key / CORE_VALUE_SWIZZLE_KEYS %
					  CORE_VALUE_KEY_CHUNKS)) *
					CORE_CHUNK_BYTES,
			key_row != NULL ? key_row + dim * sizeof(uint16_t) +
						  chunk * CORE_CHUNK_BYTES :
					  stand_in,
			key_row != NULL ? CORE_CHUNK_BYTES : 0u);
}

/* The records' core_value_copy of a pool group into the warp's stage of records: lane l the codes of key l / 2's
 * chunk l % 2, an even lane the key's scale word (zeros for no key). */
__device__ static __forceinline__ void
core_record_copy(const unsigned char *const *key_rows,
		 const unsigned char *stand_in, unsigned char *records,
		 uint32_t group, uint32_t dim, uint32_t lane)
{
	const uint32_t key = lane / CORE_KEY_HALVES,
		       chunk = lane % CORE_KEY_HALVES;
	const unsigned char *const record =
		key_rows[group * CORE_GROUP_KEYS + key];
	const uint32_t scale_group = dim / DS41F_POOL_FP4_GROUP_DIMS;
	asm volatile(
		"cp.async.ca.shared.global [%0], [%1], %2, %3;\n" ::"r"(
			core_shared_address(
				records + key * CORE_RECORD_GROUP_CODE_BYTES +
				chunk * CORE_RECORD_CODE_WORD_BYTES)),
		"l"(record != NULL ?
			    record +
				    scale_group * CORE_RECORD_GROUP_CODE_BYTES +
				    chunk * CORE_RECORD_CODE_WORD_BYTES :
			    stand_in),
		"n"((int)CORE_RECORD_CODE_WORD_BYTES),
		"r"(record != NULL ? CORE_RECORD_CODE_WORD_BYTES : 0u)
		: "memory");
	if (chunk == 0) {
		asm volatile(
			"cp.async.ca.shared.global [%0], [%1], %2, %3;\n" ::"r"(
				core_shared_address(
					records + CORE_RECORD_STAGE_SCALES +
					key * CORE_RECORD_SCALE_WORD_BYTES)),
			"l"(record != NULL ?
				    record + DS41F_POOL_FP4_CODES_BYTES +
					    scale_group /
						    CORE_RECORD_SCALE_WORD_BYTES *
						    CORE_RECORD_SCALE_WORD_BYTES :
				    stand_in),
			"n"((int)CORE_RECORD_SCALE_WORD_BYTES),
			"r"(record != NULL ? CORE_RECORD_SCALE_WORD_BYTES : 0u)
			: "memory");
	}
}

/* A stage of records turned into its group's stage, each lane its chunk of core_value_copy's places. */
__device__ static __forceinline__ void
core_record_turn(const unsigned char *records, unsigned char *stage,
		 uint32_t dim, uint32_t lane)
{
	const uint32_t key = lane / CORE_KEY_HALVES,
		       chunk = lane % CORE_KEY_HALVES;
	const uint32_t scale_word =
		*(const uint32_t *)(records + CORE_RECORD_STAGE_SCALES +
				    key * CORE_RECORD_SCALE_WORD_BYTES);
	*(uint4 *)(stage + key * CORE_VALUE_KEY_BYTES +
		   (chunk ^
		    (key / CORE_VALUE_SWIZZLE_KEYS % CORE_VALUE_KEY_CHUNKS)) *
			   CORE_CHUNK_BYTES) =
		fp4_halves(
			*(const uint32_t *)(records +
					    key * CORE_RECORD_GROUP_CODE_BYTES +
					    chunk * CORE_RECORD_CODE_WORD_BYTES),
			scale_word >> (dim / DS41F_POOL_FP4_GROUP_DIMS %
				       CORE_RECORD_SCALE_WORD_BYTES *
				       CORE_BITS_PER_BYTE) &
				CORE_BYTE_MASK);
}

/* Group `group`'s copies into the warp's stage, or with records a pool group's into its stage of records. */
template <bool records>
__device__ static __forceinline__ void
core_group_copy(const unsigned char *const *key_rows,
		const unsigned char *stand_in, unsigned char *stage,
		unsigned char *record_stage, uint32_t group, uint32_t dim,
		uint32_t lane)
{
	if (records && group >= CORE_WINDOW_GROUPS)
		core_record_copy(key_rows, stand_in, record_stage, group, dim,
				 lane);
	else
		core_value_copy(key_rows, stand_in, stage, group, dim, lane);
}

/* With records, a pool group's stage of records turned into its stage, behind every lane's copies of them. */
template <bool records>
__device__ static __forceinline__ void
core_group_turn(const unsigned char *record_stage, unsigned char *stage,
		uint32_t group, uint32_t dim, uint32_t lane)
{
	if (records && group >= CORE_WINDOW_GROUPS) {
		core_record_turn(record_stage, stage, dim, lane);
		__syncwarp();
	}
}

/* The operands of O^T += V^T P^T of one group over the warp's 16 dims for each of `tiles` tiles of 8 heads: A (dims
 * by keys) from the warp's stage, transposed, once; B (keys by heads) of each tile from the group's weights, as
 * core_values loads it. */
template <uint32_t tiles>
__device__ static __forceinline__ void
core_dim_operands(const unsigned char *stage, const uint16_t *probs,
		  uint32_t lane,
		  uint32_t operands[REGISTERS_PER_OPERAND_A +
				    tiles * CORE_OPERAND_B_REGISTERS])
{
	const uint32_t matrix = lane / CORE_MATRIX_ROWS,
		       row_lane = lane % CORE_MATRIX_ROWS;
	const uint32_t key = row_lane +
			     matrix / CORE_KEY_HALVES * CORE_HALF_GROUP,
		       chunk = matrix % CORE_KEY_HALVES;
	core_load_matrices_transposed(
		operands, stage + key * CORE_VALUE_KEY_BYTES +
				  (chunk ^ (key / CORE_VALUE_SWIZZLE_KEYS %
					    CORE_VALUE_KEY_CHUNKS)) *
					  CORE_CHUNK_BYTES);
#pragma unroll
	for (uint32_t tile = 0; tile < tiles; tile++) {
		core_load_two_matrices(
			operands + REGISTERS_PER_OPERAND_A +
				tile * CORE_OPERAND_B_REGISTERS,
			probs +
				(tile * CORE_HEADS + row_lane) *
					CORE_GROUP_KEYS +
				(chunk ^
				 ((row_lane >> CORE_PROBS_SWIZZLE_SHIFT) &
				  1u)) * CORE_CHUNK_HALVES);
	}
}

/* The scores of the block's row from head first_head on. */
__device__ static __forceinline__ float *
core_row_scores(const struct ds41f_attention_core_arguments_record arguments,
		unsigned char *arena, uint32_t first_head)
{
	return (float *)(arena + arguments.scores_offset) +
	       ((size_t)blockIdx.x * DS41F_HEADS_VALUE + first_head) *
		       CORE_KEYS;
}

/* The place of chunk `chunk` of key `key` in a stage of the row form, key_bytes a key: core_place's swizzle. */
template <uint32_t key_bytes>
__device__ static __forceinline__ uint32_t core_stage_place(uint32_t key,
							    uint32_t chunk)
{
	/* keys that share a line of the banks lie in parts of their own: the turn stays inside a part and moves on with
	 * the line */
	constexpr uint32_t per_line =
		key_bytes < CORE_LINE_BYTES ? CORE_LINE_BYTES / key_bytes : 1u;
	constexpr uint32_t mask = CORE_LINE_CHUNKS / per_line - 1u;
	return key * key_bytes +
	       (chunk ^ ((key / per_line) & mask)) * CORE_CHUNK_BYTES;
}

/* A batch of a warp's copies: of each key of group `group` (none from end_group on) the key_bytes from first_byte on
 * into the stage, a key of no row zeros. */
template <uint32_t key_bytes, uint32_t threads = THREADS_PER_WARP>
__device__ static __forceinline__ void
core_stage_copy(const unsigned char *const *key_rows,
		const unsigned char *nothing, unsigned char *stage,
		uint32_t group, uint32_t end_group, uint32_t first_byte,
		uint32_t lane)
{
	constexpr uint32_t key_chunks = key_bytes / CORE_CHUNK_BYTES;
	constexpr uint32_t copy_keys = threads / key_chunks;
	if (group < end_group) {
		const uint32_t chunk = lane % key_chunks;
#pragma unroll
		for (uint32_t first = 0; first < CORE_GROUP_KEYS;
		     first += copy_keys) {
			const uint32_t key = first + lane / key_chunks;
			const unsigned char *const key_row =
				key_rows[group * CORE_GROUP_KEYS + key];
			core_copy_chunk(
				stage + core_stage_place<key_bytes>(key, chunk),
				key_row != NULL ?
					key_row + first_byte +
						chunk * CORE_CHUNK_BYTES :
					nothing,
				key_row != NULL ? CORE_CHUNK_BYTES : 0u);
		}
	}
	core_commit_copies();
}

/* The copies of the row's queries of slice `slice`, the warp's, into its part of shared memory. */
template <uint32_t warp_heads = CORE_WARP_HEADS>
__device__ static __forceinline__ void
core_row_queries_copy(const unsigned char *row_queries, unsigned char *staged,
		      uint32_t slice, uint32_t lane)
{
	for (uint32_t chunk = lane; chunk < warp_heads * CORE_SLICE_CHUNKS;
	     chunk += THREADS_PER_WARP) {
		const uint32_t head = chunk / CORE_SLICE_CHUNKS,
			       piece = chunk % CORE_SLICE_CHUNKS;
		core_copy_chunk(staged + head * CORE_SLICE_QUERY_BYTES +
					piece * CORE_CHUNK_BYTES,
				row_queries + head * CORE_ROW_BYTES +
					slice * CORE_SLICE_KEY_BYTES +
					piece * CORE_CHUNK_BYTES,
				CORE_CHUNK_BYTES);
	}
}

/* Those queries into registers: operand B (dims by heads) of each tile and step, as core_slice_scores loads them. */
template <uint32_t tiles = CORE_SCORE_TILES>
__device__ static __forceinline__ void core_row_queries_load(
	const unsigned char *staged, uint32_t lane,
	uint32_t held[tiles][CORE_STEPS][CORE_OPERAND_B_REGISTERS])
{
	const uint32_t matrix = lane / CORE_MATRIX_ROWS,
		       matrix_row = lane % CORE_MATRIX_ROWS;
#pragma unroll
	for (uint32_t tile = 0; tile < tiles; tile++) {
#pragma unroll
		for (uint32_t step = 0; step < CORE_STEPS;
		     step += CORE_KEY_HALVES) {
			uint32_t registers[REGISTERS_PER_OPERAND_A];
			core_load_matrices(
				registers,
				staged +
					(tile * CORE_HEADS + matrix_row) *
						CORE_SLICE_QUERY_BYTES +
					(step * CORE_STEP_DIMS +
					 matrix * CORE_CHUNK_HALVES) *
						sizeof(uint16_t));
			held[tile][step][0] = registers[0];
			held[tile][step][1] = registers[1];
			held[tile][step + 1u][0] =
				registers[CORE_OPERAND_B_REGISTERS];
			held[tile][step + 1u][1] =
				registers[CORE_OPERAND_B_REGISTERS + 1u];
		}
	}
}

/* The scores of the last slice's lanes for one tile of 8 heads of the row's group `group`: the sums of its 4 slices,
 * scaled, into row_scores ([head][key]), as core_tile_scores stores them. */
__device__ static __forceinline__ void
core_row_scores_store(float4 sum, const unsigned char *const *key_rows,
		      float *row_scores, uint32_t tile, uint32_t group,
		      uint32_t lane)
{
	const float parts[ELEMENTS_PER_LANE] = { sum.x, sum.y, sum.z, sum.w };
#pragma unroll
	for (uint32_t element = 0; element < ELEMENTS_PER_LANE; element++) {
		const uint32_t head =
			tile * CORE_HEADS +
			lane % LANES_PER_LANE_GROUP * COLUMNS_PER_LANE +
			element % COLUMNS_PER_LANE;
		const uint32_t key =
			group * CORE_GROUP_KEYS + lane / LANES_PER_LANE_GROUP +
			element / COLUMNS_PER_LANE * CORE_HALF_GROUP;
		row_scores[head * CORE_KEYS + key] =
			key_rows[key] == NULL ?
				-INFINITY :
				parts[element] * DS41F_ATTENTION_CORE_SCALE;
	}
}

/* For each group, sibling warps cover disjoint heads of the same 128 dimensions. Each slice
 * contributes its float4 per tile and lane. Instead of passing sums through four successive
 * warps, split the stores across the whole block and add the four terms in the same order.
 * The next copy barrier also protects the terms from being overwritten. split: each block of the grid's z takes a part
 * of the row's groups, one behind the other; a score's chain never crosses blocks. is_rank: a rank's heads from
 * first_head on, a warp a slice and the sums from warp to warp. */
template <bool split, bool is_rank = false, bool paired = false>
__device__ static __forceinline__ void core_row_form_scores(
	const struct ds41f_attention_core_arguments_record arguments,
	unsigned char *arena, unsigned char *shared)
{
	constexpr uint32_t
		threads = is_rank ? CORE_THREADS : CORE_SCORE_THREADS,
		heads = paired	? DS41F_ATTENTION_PAIR_HEADS :
			is_rank ? DS41F_STEP_CORE_HEADS :
				  DS41F_HEADS_VALUE,
		stages = is_rank ? CORE_RANK_SCORE_STAGES : CORE_SCORE_STAGES,
		slice_threads = threads / CORE_SLICES,
		siblings = slice_threads / THREADS_PER_WARP,
		warp_heads = heads / siblings, tiles = warp_heads / CORE_HEADS,
		row_tiles = heads / CORE_HEADS,
		hop_bytes = row_tiles * THREADS_PER_WARP * CORE_CHUNK_BYTES,
		hops_at = CORE_WARPS * stages * CORE_SLICE_STAGE_BYTES,
		keys_at = paired  ? CORE_PAIR_KEYS_OFFSET :
			  is_rank ? CORE_RANK_KEYS_OFFSET :
				    CORE_ROW_KEYS_OFFSET;
	const uint32_t first = is_rank ? arguments.first_head : 0u;
	struct core_row row;
	uint32_t first_group, end_group;
	if (!core_row_open(arguments, arena, &row, &first_group, &end_group)) {
		return;
	}
	if (split && gridDim.z > 1u) {
		const uint32_t count = end_group - first_group;
		end_group = first_group + count * (blockIdx.z + 1u) / gridDim.z;
		first_group += count * blockIdx.z / gridDim.z;
		if (first_group == end_group)
			return;
	}
	LINEAR_DEVICE_CHECK(blockDim.x == threads && gridDim.y == 1u &&
			    first + heads <= DS41F_HEADS_VALUE &&
			    arguments.heads_per_block == heads);
	const uint32_t warp = threadIdx.x / THREADS_PER_WARP,
		       slice = warp / siblings, part = warp % siblings,
		       member = part * THREADS_PER_WARP +
				threadIdx.x % THREADS_PER_WARP,
		       lane = threadIdx.x % THREADS_PER_WARP;
	const uint32_t matrix = lane / CORE_MATRIX_ROWS,
		       matrix_row = lane % CORE_MATRIX_ROWS;
	unsigned char *const ring =
		shared + slice * stages * CORE_SLICE_STAGE_BYTES;
	unsigned char *const hops = shared + hops_at;
	const unsigned char **const key_rows =
		(const unsigned char **)(shared + keys_at);
	unsigned char *const staged =
		shared + warp * warp_heads * CORE_SLICE_QUERY_BYTES;
	uint32_t held[tiles][CORE_STEPS][CORE_OPERAND_B_REGISTERS];
	core_row_queries_copy<warp_heads>(
		arena + arguments.queries_offset +
			(size_t)blockIdx.x * DS41F_HEADS_ROW_BYTES +
			(size_t)(first + part * warp_heads) * CORE_ROW_BYTES,
		staged, slice, lane);
	core_key_rows<threads>(&row, first_group * CORE_GROUP_KEYS,
			       end_group * CORE_GROUP_KEYS, key_rows);
	core_wait_copies();
	__syncwarp(); /* every lane's copies of the slice */
	core_row_queries_load<tiles>(staged, lane, held);
	__syncthreads(); /* every warp's queries are in registers, the row's keys known */
#pragma unroll
	for (uint32_t ahead = 0; ahead + 1u < stages; ahead++) {
		core_stage_copy<CORE_SLICE_KEY_BYTES, slice_threads>(
			key_rows, row.ring,
			ring + ahead * CORE_SLICE_STAGE_BYTES,
			first_group + ahead, end_group,
			slice * CORE_SLICE_KEY_BYTES, member);
	}
	float *const row_scores = core_row_scores(arguments, arena, first);
	constexpr bool parallel = siblings > 1u;
	const uint32_t turns =
		end_group - first_group + (parallel ? 0u : CORE_WARPS - 1u);
#pragma unroll 1
	for (uint32_t turn = 0; turn < turns; turn++) {
		const uint32_t group =
			first_group + turn - (parallel ? 0u : slice);
		if constexpr (parallel) {
			core_wait_batches<stages - CORE_VALUE_AHEAD>();
			__syncthreads(); /* all copies of every active slice */
		}
		if (parallel || (turn >= slice && group < end_group)) {
			unsigned char *const stage =
				ring + (group - first_group) % stages *
					       CORE_SLICE_STAGE_BYTES;
			if constexpr (!parallel) {
				core_wait_batches<stages - CORE_VALUE_AHEAD>();
				__syncwarp();
			}
			core_stage_copy<CORE_SLICE_KEY_BYTES, slice_threads>(
				key_rows, row.ring,
				ring + (group - first_group + stages - 1u) %
						stages * CORE_SLICE_STAGE_BYTES,
				group + stages - 1u, end_group,
				slice * CORE_SLICE_KEY_BYTES, member);
			float chains[tiles][ELEMENTS_PER_LANE] = {};
#pragma unroll
			for (uint32_t step = 0; step < CORE_STEPS; step++) {
				uint32_t keys[REGISTERS_PER_OPERAND_A];
				core_load_matrices(
					keys,
					stage + core_stage_place<
							CORE_SLICE_KEY_BYTES>(
							matrix_row +
								matrix %
									CORE_KEY_HALVES *
									CORE_HALF_GROUP,
							step * CORE_KEY_HALVES +
								matrix /
									CORE_KEY_HALVES));
#pragma unroll
				for (uint32_t tile = 0; tile < tiles; tile++) {
					linear_tensor_core<LINEAR_FORM_CODES>(
						chains[tile], keys,
						held[tile][step][0],
						held[tile][step][1]);
				}
			}
			if constexpr (parallel) {
				constexpr uint32_t slice_terms =
					row_tiles * THREADS_PER_WARP;
				static_assert(!parallel ||
						      slice_terms == threads,
					      "one score vector per thread");
				float4 *const terms = (float4 *)hops;
#pragma unroll
				for (uint32_t tile = 0; tile < tiles; tile++) {
					const uint32_t place =
						(part * tiles + tile) *
							THREADS_PER_WARP +
						lane;
					terms[slice * slice_terms + place] = make_float4(
						chains[tile]
						      [LOW_OUTPUT_EVEN_COLUMN],
						chains[tile]
						      [LOW_OUTPUT_ODD_COLUMN],
						chains[tile]
						      [HIGH_OUTPUT_EVEN_COLUMN],
						chains[tile]
						      [HIGH_OUTPUT_ODD_COLUMN]);
				}
				__syncthreads();
				float4 sum =
					make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
				for (uint32_t index = 0; index < CORE_SLICES;
				     index++) {
					const float4 term =
						terms[index * slice_terms +
						      threadIdx.x];
					sum.x += term.x;
					sum.y += term.y;
					sum.z += term.z;
					sum.w += term.w;
				}
				core_row_scores_store(sum, key_rows, row_scores,
						      warp, group, lane);
			} else {
				const float4 *const before =
					(const float4
						 *)(hops +
						    ((slice - 1u) *
							     CORE_HOP_PLACES +
						     (turn - 1u) %
							     CORE_HOP_PLACES) *
							    hop_bytes);
				float4 *const after =
					(float4 *)(hops +
						   (slice * CORE_HOP_PLACES +
						    turn % CORE_HOP_PLACES) *
							   hop_bytes);
#pragma unroll
				for (uint32_t tile = 0; tile < tiles; tile++) {
					const uint32_t place =
						(part * tiles + tile) *
							THREADS_PER_WARP +
						lane;
					float4 sum = slice == 0 ?
							     make_float4(0.0f,
									 0.0f,
									 0.0f,
									 0.0f) :
							     before[place];
#pragma unroll
					for (uint32_t element = 0;
					     element < ELEMENTS_PER_LANE;
					     element++) {
						((float *)&sum)[element] +=
							chains[tile][element];
					}
					if (slice + 1u < CORE_WARPS) {
						after[place] = sum;
					} else {
						core_row_scores_store(
							sum, key_rows,
							row_scores,
							part * tiles + tile,
							group, lane);
					}
				}
			}
		}
		if constexpr (!parallel) {
			__syncthreads(); /* the turn's sums are in their places */
		}
	}
}

/* The copies of the heads' scores of the row's groups into scores ([head][key]), by every thread of the block. */
__device__ static __forceinline__ void
core_scores_copy(const float *row_scores, float *scores, uint32_t heads,
		 uint32_t first_group, uint32_t end_group)
{
	const uint32_t first_key = first_group * CORE_GROUP_KEYS;
	const uint32_t head_chunks =
		(end_group - first_group) * CORE_GROUP_KEYS / CORE_CHUNK_FLOATS;
	for (uint32_t chunk = threadIdx.x; chunk < heads * head_chunks;
	     chunk += CORE_VALUE_THREADS) {
		const uint32_t place = chunk / head_chunks * CORE_KEYS +
				       first_key +
				       chunk % head_chunks * CORE_CHUNK_FLOATS;
		core_copy_chunk(scores + place, row_scores + place,
				CORE_CHUNK_BYTES);
	}
}

/* The softmax once a row: a block of its row and CORE_SOFTMAX_HEADS heads. core_tile_values's softmax, whose weights
 * and denominators go over the scores it read, which nothing reads after it but core_tile_values's weighted form. */
__device__ static __forceinline__ void
core_row_softmax(const struct ds41f_attention_core_arguments_record arguments,
		 unsigned char *arena, unsigned char *shared)
{
	struct core_row row;
	uint32_t first_group, end_group;
	if (!core_row_open(arguments, arena, &row, &first_group, &end_group)) {
		return;
	}
	LINEAR_DEVICE_CHECK(blockDim.x == CORE_VALUE_THREADS &&
			    arguments.first_head +
					    gridDim.y * CORE_SOFTMAX_HEADS <=
				    DS41F_HEADS_VALUE);
	const uint32_t first_head =
		arguments.first_head + blockIdx.y * CORE_SOFTMAX_HEADS;
	float *const scores = (float *)shared;
	uint16_t *const all_probs =
		(uint16_t *)(shared +
			     CORE_SOFTMAX_TILES * CORE_VALUE_PROBS_OFFSET);
	float *const denominators =
		(float *)(shared + CORE_SOFTMAX_TILES * CORE_VALUE_ROWS_OFFSET);
	float *const maxima = denominators + CORE_SOFTMAX_HEADS;
	float *const group_sums = maxima + CORE_SOFTMAX_HEADS;
	float *const row_scores = core_row_scores(arguments, arena, first_head);
	core_scores_copy(row_scores, scores, CORE_SOFTMAX_HEADS, first_group,
			 end_group);
	core_wait_copies();
	__syncthreads(); /* every score is here: theirs may be written */
	core_block_softmax<CORE_SOFTMAX_TILES>(
		scores, all_probs, maxima, group_sums, first_group, end_group);
	__syncthreads();
	core_denominators(maxima, group_sums, denominators,
			  (const float *)(arena + arguments.sinks_offset) +
				  first_head,
			  CORE_SOFTMAX_HEADS, first_group, end_group);
	for (uint32_t chunk =
		     first_group * CORE_KEPT_GROUP_CHUNKS + threadIdx.x;
	     chunk < end_group * CORE_KEPT_GROUP_CHUNKS;
	     chunk += CORE_VALUE_THREADS) {
		((uint4 *)row_scores)[chunk] =
			((const uint4 *)all_probs)[chunk];
	}
	if (threadIdx.x < CORE_SOFTMAX_HEADS) { /* its own, formed above */
		((float *)((unsigned char *)row_scores +
			   CORE_KEPT_DENOMINATORS))[threadIdx.x] =
			denominators[threadIdx.x];
	}
}

/* What core_row_softmax left of `heads` heads: the copies of the row's groups' weights into all_probs
 * ([group][head][key]), and the denominators. */
template <uint32_t threads = CORE_VALUE_THREADS>
__device__ static __forceinline__ void
core_weights_copy(const float *row_scores, uint16_t *all_probs,
		  float *denominators, uint32_t heads, uint32_t first_group,
		  uint32_t end_group)
{
	const uint32_t parts = heads / CORE_SOFTMAX_HEADS;
	const uint32_t chunk_count =
		(end_group - first_group) * parts * CORE_KEPT_GROUP_CHUNKS;
	for (uint32_t item = threadIdx.x; item < chunk_count; item += threads) {
		const uint32_t chunk = item % CORE_KEPT_GROUP_CHUNKS,
			       piece = item / CORE_KEPT_GROUP_CHUNKS;
		const uint32_t part = piece % parts,
			       group = first_group + piece / parts;
		const float *const kept =
			row_scores + part * CORE_SOFTMAX_HEADS * CORE_KEYS;
		core_copy_chunk(all_probs +
					(group * parts + part) *
						CORE_KEPT_GROUP_HALVES +
					chunk * CORE_CHUNK_HALVES,
				(const uint16_t *)kept +
					group * CORE_KEPT_GROUP_HALVES +
					chunk * CORE_CHUNK_HALVES,
				CORE_CHUNK_BYTES);
	}
	if (threadIdx.x < heads) {
		const float *const kept =
			row_scores + threadIdx.x / CORE_SOFTMAX_HEADS *
					     CORE_SOFTMAX_HEADS * CORE_KEYS;
		denominators[threadIdx.x] =
			((const float *)((const unsigned char *)kept +
					 CORE_KEPT_DENOMINATORS))
				[threadIdx.x % CORE_SOFTMAX_HEADS];
	}
}

/* p's sum of key j and key j + 8, in the lanes of the group's first half; the other half's is not read. */
__device__ static __forceinline__ float core_held_half_sum(float p)
{
	return (0.0f + p) +
	       __shfl_xor_sync(CORE_EVERY_LANE, p, CORE_HELD_HALF_LANES);
}

/* core_block_softmax from the scores in the arena, held in registers: warp w heads w, w + 8, ..; the same maximum,
 * weights in the same places, and each group's 16 p added in the same order, by its four lanes: key j with key j + 8,
 * then the eight sums 1, 2 and 4 apart. A key of no group of the row has p 0, which nothing reads. */
template <uint32_t tiles>
__device__ static __forceinline__ void
core_held_softmax(const float *row_scores, uint16_t *all_probs, float *maxima,
		  float *group_sums, uint32_t first_group, uint32_t end_group)
{
	const uint32_t warp = threadIdx.x / THREADS_PER_WARP,
		       lane = threadIdx.x % THREADS_PER_WARP;
	const uint32_t group_lane = lane % CORE_HELD_LANES,
		       turn_group = lane / CORE_HELD_LANES;
#pragma unroll 1
	for (uint32_t tile = 0; tile < tiles; tile++) {
		const uint32_t head = tile * CORE_HEADS + warp;
		const float4 *const head_scores =
			(const float4 *)(row_scores + head * CORE_KEYS);
		float4 held[CORE_HELD_TURNS];
		float largest = DS41F_ATTENTION_CORE_SCORE_FLOOR;
#pragma unroll
		for (uint32_t turn = 0; turn < CORE_HELD_TURNS; turn++) {
			const uint32_t group =
				turn * CORE_HELD_GROUPS + turn_group;
			const float4 four =
				group >= first_group && group < end_group ?
					head_scores[turn * THREADS_PER_WARP +
						    lane] :
					make_float4(-INFINITY, -INFINITY,
						    -INFINITY, -INFINITY);
			held[turn] = four;
			largest = fmaxf(fmaxf(largest, fmaxf(four.x, four.y)),
					fmaxf(four.z, four.w));
		}
#pragma unroll
		for (uint32_t distance = 1u; distance < THREADS_PER_WARP;
		     distance <<= 1u) {
			largest =
				fmaxf(largest,
				      __shfl_xor_sync(CORE_EVERY_LANE, largest,
						      (int)distance));
		}
		if (lane == 0) {
			maxima[head] = largest;
		}
#pragma unroll
		for (uint32_t turn = 0; turn < CORE_HELD_TURNS; turn++) {
			const uint32_t group =
				turn * CORE_HELD_GROUPS + turn_group;
			const float4 four = held[turn];
			const float4 p = make_float4(expf(four.x - largest),
						     expf(four.y - largest),
						     expf(four.z - largest),
						     expf(four.w - largest));
			uint2 *const head_probs =
				(uint2 *)(all_probs +
					  ((group * tiles + tile) * CORE_HEADS +
					   warp) * CORE_GROUP_KEYS);
			head_probs[group_lane ^
				   (((warp >> CORE_PROBS_SWIZZLE_SHIFT) & 1u) *
				    CORE_HELD_HALF_LANES)] =
				make_uint2(
					core_weight<true>(p.x) |
						(uint32_t)core_weight<true>(p.y)
							<< BITS_PER_HALF,
					core_weight<true>(p.z) |
						(uint32_t)core_weight<true>(p.w)
							<< BITS_PER_HALF);
			const float four_sum = (core_held_half_sum(p.x) +
						core_held_half_sum(p.y)) +
					       (core_held_half_sum(p.z) +
						core_held_half_sum(p.w));
			const float group_sum =
				four_sum +
				__shfl_xor_sync(CORE_EVERY_LANE, four_sum, 1);
			if (group_lane == 0) {
				group_sums[head * CORE_GROUPS + group] =
					group_sum;
			}
		}
	}
}

/* The reference order's softmax and values of a block (ds41f_attention_core_records.h): its row, `tiles` tiles of 8
 * heads and the tile of dims z. The heads' scores of the row's groups from scores; the softmax (core_block_softmax);
 * warp w's 16 dims of each group's keys through its ring, the groups in order, one instruction a group and tile; the
 * epilogue (core_output_bits; a pair's partner is lane 4 (g ^ 1) + t) through the warp's staging rows, 16-byte
 * stores. With records, a pool group's records come through the warp's ring of records into its stage. weighted: the
 * weights and denominators are core_row_softmax's, and no softmax runs here. held: the softmax is core_held_softmax,
 * and the weights stand where the scores would. */
template <uint32_t tiles, bool records = false, bool weighted = false,
	  bool held = false>
__device__ static __forceinline__ void
core_tile_values(const struct ds41f_attention_core_arguments_record arguments,
		 unsigned char *arena, unsigned char *shared)
{
	struct core_row row;
	uint32_t first_group, end_group;
	if (!core_row_open(arguments, arena, &row, &first_group, &end_group)) {
		return;
	}
	LINEAR_DEVICE_CHECK(
		blockDim.x == CORE_VALUE_THREADS &&
		arguments.first_head + gridDim.y * tiles * CORE_HEADS <=
			DS41F_HEADS_VALUE &&
		gridDim.z * DS41F_ATTENTION_CORE_TILE_DIMS == DS41F_HEAD_DIMS);
	const uint32_t heads = tiles * CORE_HEADS, row_index = blockIdx.x;
	const uint32_t warp = threadIdx.x / THREADS_PER_WARP,
		       lane = threadIdx.x % THREADS_PER_WARP;
	const uint32_t lane_group = lane / LANES_PER_LANE_GROUP,
		       lane_place = lane % LANES_PER_LANE_GROUP;
	const uint32_t first_head = arguments.first_head + blockIdx.y * heads;
	const uint32_t warp_dim =
		blockIdx.z * DS41F_ATTENTION_CORE_TILE_DIMS + warp * CORE_WARP_DIMS;
	constexpr bool scores_staged = !weighted && !held;
	float *const scores = (float *)
		shared; /* [head][key]: the scores, then p; then the epilogue's staging */
	uint16_t *const all_probs =
		(uint16_t *)(shared + (scores_staged ?
					       tiles * CORE_VALUE_PROBS_OFFSET :
					       0u));
	const unsigned char **const key_rows =
		(const unsigned char *
			 *)(shared + (scores_staged ?
					      tiles * CORE_VALUE_ROWS_OFFSET :
					      heads * CORE_WEIGHTS_HEAD_BYTES));
	float *const denominators =
		(float *)((unsigned char *)key_rows + CORE_VALUE_ROWS_BYTES);
	float *const maxima = denominators + heads;
	float *const group_sums = maxima + heads; /* not weighted */
	unsigned char *const ring =
		(unsigned char *)(weighted ? maxima :
					     group_sums + heads * CORE_GROUPS) +
		warp * CORE_VALUE_STAGES * CORE_VALUE_STAGE_BYTES;
	unsigned char *const record_ring =
		shared + CORE_VALUES_SHARED_END(tiles) +
		warp * CORE_VALUE_STAGES * CORE_RECORD_STAGE_BYTES;
	const float *const row_scores =
		core_row_scores(arguments, arena, first_head);
	if (weighted) {
		core_weights_copy(row_scores, all_probs, denominators, heads,
				  first_group, end_group);
	} else if (!held) {
		core_scores_copy(row_scores, scores, heads, first_group,
				 end_group);
	}
	core_commit_copies();
	core_key_rows<CORE_VALUE_THREADS, records>(
		&row, first_group * CORE_GROUP_KEYS,
		end_group * CORE_GROUP_KEYS, key_rows);
	__syncthreads(); /* the row's keys */
#pragma unroll
	for (uint32_t ahead = 0; ahead < CORE_VALUE_STAGES;
	     ahead++) { /* a batch each, none past the last */
		if (first_group + ahead < end_group) {
			core_group_copy<records>(
				key_rows, row.ring,
				ring + ahead * CORE_VALUE_STAGE_BYTES,
				record_ring + ahead * CORE_RECORD_STAGE_BYTES,
				first_group + ahead, warp_dim, lane);
		}
		core_commit_copies();
	}
	core_wait_batches<
		CORE_VALUE_STAGES>(); /* the scores (the weights); the groups' batches behind them may still fly */
	__syncthreads();
	if (!weighted) {
		if (held) {
			core_held_softmax<tiles>(row_scores, all_probs, maxima,
						 group_sums, first_group,
						 end_group);
		} else {
			core_block_softmax<tiles>(scores, all_probs, maxima,
						  group_sums, first_group,
						  end_group);
		}
		__syncthreads(); /* the weights and the groups' sums; p is read no more */
		core_denominators(
			maxima, group_sums, denominators,
			(const float *)(arena + arguments.sinks_offset) +
				first_head,
			heads, first_group,
			end_group); /* read behind the barrier after P V */
	}
	float values[tiles][ELEMENTS_PER_LANE] = {};
	constexpr uint32_t operand_words =
		REGISTERS_PER_OPERAND_A + tiles * CORE_OPERAND_B_REGISTERS;
	uint32_t operands[operand_words]; /* the group's, loaded a group ahead */
	core_wait_batches<CORE_VALUE_STAGES - 1u>();
	__syncwarp(); /* every lane's copies of the first group */
	core_group_turn<records>(record_ring, ring, first_group, warp_dim,
				 lane);
	core_dim_operands<tiles>(
		ring, all_probs + first_group * heads * CORE_GROUP_KEYS, lane,
		operands);
	for (uint32_t group = first_group; group < end_group; group++) {
		unsigned char *const stage =
			ring + (group - first_group) % CORE_VALUE_STAGES *
				       CORE_VALUE_STAGE_BYTES;
		uint32_t next[operand_words];
		if (group + 1u < end_group) {
			core_wait_batches<CORE_VALUE_STAGES -
					  CORE_VALUE_AHEAD>();
			__syncwarp(); /* every lane's copies of the next group; every lane past this one */
			core_group_turn<records>(
				record_ring + (group + 1u - first_group) %
						      CORE_VALUE_STAGES *
						      CORE_RECORD_STAGE_BYTES,
				ring + (group + 1u - first_group) %
						CORE_VALUE_STAGES *
						CORE_VALUE_STAGE_BYTES,
				group + 1u, warp_dim, lane);
			core_dim_operands<tiles>(
				ring + (group + 1u - first_group) %
						CORE_VALUE_STAGES *
						CORE_VALUE_STAGE_BYTES,
				all_probs +
					(group + 1u) * heads * CORE_GROUP_KEYS,
				lane, next);
		}
#pragma unroll
		for (uint32_t tile = 0; tile < tiles; tile++) {
			linear_tensor_core<LINEAR_FORM_CODES>(
				values[tile], operands,
				operands[REGISTERS_PER_OPERAND_A +
					 tile * CORE_OPERAND_B_REGISTERS],
				operands[REGISTERS_PER_OPERAND_A +
					 tile * CORE_OPERAND_B_REGISTERS + 1u]);
		}
		if (group + CORE_VALUE_STAGES <
		    end_group) { /* the stage's operands are in registers */
			core_group_copy<records>(
				key_rows, row.ring, stage,
				record_ring + (group - first_group) %
						      CORE_VALUE_STAGES *
						      CORE_RECORD_STAGE_BYTES,
				group + CORE_VALUE_STAGES, warp_dim, lane);
		}
		core_commit_copies();
#pragma unroll
		for (uint32_t word = 0; word < operand_words; word++) {
			operands[word] = next[word];
		}
	}
	__syncthreads(); /* the denominators; the weights are read no more */
	const float *const rotation =
		(const float *)(arena + arguments.rotation_offset) +
		(size_t)row_index * CORE_ROTATION_ROW_FLOATS;
	uint16_t *const staged =
		(uint16_t *)shared + warp * heads * CORE_WARP_DIMS;
#pragma unroll
	for (uint32_t tile = 0; tile < tiles; tile++) {
#pragma unroll
		for (uint32_t element = 0; element < ELEMENTS_PER_LANE;
		     element++) {
			const uint32_t head = tile * CORE_HEADS +
					      lane_place * COLUMNS_PER_LANE +
					      element % COLUMNS_PER_LANE;
			const uint32_t dim =
				lane_group +
				element / COLUMNS_PER_LANE * CORE_HALF_GROUP;
			staged[head * CORE_WARP_DIMS + dim] =
				(uint16_t)core_output_bits<true>(
					values[tile][element],
					denominators[head], rotation,
					warp_dim + dim, LANES_PER_LANE_GROUP);
		}
	}
	__syncwarp();
	for (uint32_t piece = lane; piece < heads * CORE_KEY_HALVES;
	     piece += THREADS_PER_WARP) { /* 2 a head */
		const uint32_t head = piece / CORE_KEY_HALVES,
			       half = piece % CORE_KEY_HALVES;
		*(uint4 *)((uint16_t *)(arena + arguments.output_offset) +
			   core_output_head(arguments, row_index,
					    first_head + head) *
				   DS41F_HEAD_DIMS +
			   warp_dim + half * CORE_CHUNK_HALVES) =
			*(const uint4 *)(staged + head * CORE_WARP_DIMS +
					 half * CORE_CHUNK_HALVES);
	}
}

/* The softmax of all of a row's heads by its values' own block (--core_row_blocks=3), warp w heads w, w + 16, ..: what
 * core_block_softmax and core_denominators form, from the scores in the arena. A lane holds four keys of a group a
 * turn, four lanes a group, and the four add its 16 p in the same order: key j with key j + 8 (two lanes on), then the
 * eight sums 1, 2 and 4 apart. A head's weights lie in the place of head ^ (group % CORE_JOINED_SKEW) of their group,
 * so that the groups of one store lie apart in the banks. work: room for the groups' sums ([head][group]) and the
 * maxima behind them, free again behind the last barrier. */
#define CORE_JOINED_SKEW 4u
#define CORE_JOINED_LANES (CORE_GROUP_KEYS / CORE_CHUNK_FLOATS) /* a group's */
#define CORE_JOINED_GROUPS (THREADS_PER_WARP / CORE_JOINED_LANES) /* a turn's */
#define CORE_JOINED_TURNS (CORE_KEYS / CORE_SOFTMAX_STRIDE)
#define CORE_JOINED_GROUP_LANES 0xFu /* a group's lanes in a shuffle's mask */
#define CORE_LANES_HALF_GROUP (CORE_HALF_GROUP / CORE_CHUNK_FLOATS)
/* p of key j and p of key j + 8, a group's lanes `mask`, in a lane of the first half; the other half's is not read */
__device__ static __forceinline__ float core_half_sum(float p, uint32_t mask)
{
	return (0.0f + p) + __shfl_xor_sync(mask, p, CORE_LANES_HALF_GROUP);
}

template <uint32_t heads, uint32_t warps>
__device__ static __forceinline__ void
core_joined_softmax(const float *row_scores, const float *sinks,
		    uint16_t *all_probs, float *denominators, float *work,
		    uint32_t first_group, uint32_t end_group)
{
	static_assert(CORE_JOINED_TURNS * CORE_SOFTMAX_STRIDE == CORE_KEYS &&
			      CORE_JOINED_LANES == CORE_CHUNK_FLOATS,
		      "whole turns; as many lanes a group as keys a lane");
	const uint32_t lane = threadIdx.x % THREADS_PER_WARP,
		       group_lane = lane % CORE_JOINED_LANES,
		       turn_group = lane / CORE_JOINED_LANES;
	const uint32_t group_mask = CORE_JOINED_GROUP_LANES
				    << (lane - group_lane);
	float *const maxima = work + heads * CORE_GROUPS;
#pragma unroll 1
	for (uint32_t head = threadIdx.x / THREADS_PER_WARP; head < heads;
	     head += warps) {
		const float4 *const head_scores =
			(const float4 *)(row_scores + head * CORE_KEYS);
		float4 held[CORE_JOINED_TURNS] = {};
		float largest = DS41F_ATTENTION_CORE_SCORE_FLOOR;
#pragma unroll
		for (uint32_t turn = 0; turn < CORE_JOINED_TURNS; turn++) {
			const uint32_t group =
				turn * CORE_JOINED_GROUPS + turn_group;
			if (group < first_group || group >= end_group) {
				continue;
			}
			const float4 four =
				head_scores[turn * THREADS_PER_WARP + lane];
			held[turn] = four;
			largest = fmaxf(fmaxf(largest, fmaxf(four.x, four.y)),
					fmaxf(four.z, four.w));
		}
#pragma unroll
		for (uint32_t distance = 1u; distance < THREADS_PER_WARP;
		     distance <<= 1u) {
			largest =
				fmaxf(largest,
				      __shfl_xor_sync(CORE_EVERY_LANE, largest,
						      (int)distance));
		}
		if (lane == 0) {
			maxima[head] = largest;
		}
#pragma unroll
		for (uint32_t turn = 0; turn < CORE_JOINED_TURNS; turn++) {
			const uint32_t group =
				turn * CORE_JOINED_GROUPS + turn_group;
			if (group < first_group || group >= end_group) {
				continue; /* all four lanes of the group */
			}
			const float4 four = held[turn];
			const float4 p = make_float4(expf(four.x - largest),
						     expf(four.y - largest),
						     expf(four.z - largest),
						     expf(four.w - largest));
			uint2 *const group_probs =
				(uint2 *)(all_probs +
					  (group * heads +
					   (head ^ (group % CORE_JOINED_SKEW))) *
						  CORE_GROUP_KEYS);
			group_probs[group_lane ^
				    ((head >> CORE_PROBS_SWIZZLE_SHIFT & 1u) *
				     CORE_LANES_HALF_GROUP)] =
				make_uint2(
					core_weight<true>(p.x) |
						(uint32_t)core_weight<true>(p.y)
							<< BITS_PER_HALF,
					core_weight<true>(p.z) |
						(uint32_t)core_weight<true>(p.w)
							<< BITS_PER_HALF);
			const float4 sums =
				make_float4(core_half_sum(p.x, group_mask),
					    core_half_sum(p.y, group_mask),
					    core_half_sum(p.z, group_mask),
					    core_half_sum(p.w, group_mask));
			const float four_sum =
				(sums.x + sums.y) + (sums.z + sums.w);
			const float group_sum =
				four_sum +
				__shfl_xor_sync(group_mask, four_sum, 1);
			if (group_lane == 0) {
				work[head * CORE_GROUPS + group] = group_sum;
			}
		}
	}
	__syncthreads(); /* every sum and maximum */
	core_denominators(maxima, work, denominators, sinks, heads, first_group,
			  end_group);
	__syncthreads(); /* the rings may take work's place */
}

/* The values in one block a row (ds41f_attention_core_records.h: the row form), of core_row_softmax's weights or, with
 * is_joined, of its own: core_tile_values's weighted form of all heads, or, is_rank, of a rank's from first_head on.
 * Keys and weights are read once, each group's weights once a warp for its CORE_ROW_DIM_STEPS steps of 16 dims. */
template <bool is_joined, bool is_rank = false, bool paired = false>
__device__ static __forceinline__ void core_row_form_values(
	const struct ds41f_attention_core_arguments_record arguments,
	unsigned char *arena, unsigned char *shared, uint64_t second_output = 0)
{
	constexpr uint32_t threads =
				   paired ? DS41F_ATTENTION_PAIR_VALUE_THREADS :
					    CORE_ROW_VALUE_THREADS,
			   heads = paired  ? DS41F_ATTENTION_PAIR_HEADS :
				   is_rank ? DS41F_STEP_CORE_HEADS :
					     DS41F_HEADS_VALUE,
			   tiles = heads / CORE_HEADS,
			   warps = threads / THREADS_PER_WARP,
			   warp_dims = DS41F_HEAD_DIMS / warps,
			   dim_steps = warp_dims / CORE_STEP_DIMS,
			   chunks = warp_dims / CORE_CHUNK_HALVES;
	constexpr size_t key_bytes = warp_dims * sizeof(uint16_t),
			 stage_bytes = CORE_GROUP_KEYS * key_bytes;
	const uint32_t first = is_rank ? arguments.first_head : 0u;
	struct core_row row;
	uint32_t first_group, end_group;
	if (!core_row_open(arguments, arena, &row, &first_group, &end_group)) {
		return;
	}
	LINEAR_DEVICE_CHECK(blockDim.x == threads && gridDim.y == 1u &&
			    first + heads <= DS41F_HEADS_VALUE &&
			    arguments.heads_per_block == heads);
	constexpr uint32_t stages =
		paired		      ? DS41F_ATTENTION_PAIR_VALUE_STAGES :
		is_joined && !is_rank ? DS41F_ATTENTION_CORE_ROW_JOINED_STAGES :
					CORE_ROW_VALUE_STAGES;
	const uint32_t warp = threadIdx.x / THREADS_PER_WARP,
		       lane = threadIdx.x % THREADS_PER_WARP;
	const uint32_t lane_group = lane / LANES_PER_LANE_GROUP,
		       lane_place = lane % LANES_PER_LANE_GROUP;
	const uint32_t matrix = lane / CORE_MATRIX_ROWS,
		       matrix_row = lane % CORE_MATRIX_ROWS;
	const uint32_t warp_dim = warp * warp_dims;
	uint16_t *const all_probs = (uint16_t *)shared;
	const unsigned char **const key_rows =
		(const unsigned char **)(shared +
					 heads * CORE_WEIGHTS_HEAD_BYTES);
	float *const denominators =
		(float *)((unsigned char *)key_rows + CORE_VALUE_ROWS_BYTES);
	unsigned char *const ring = (unsigned char *)(denominators + heads) +
				    warp * stages * stage_bytes;
	if (is_joined) {
		core_joined_softmax<heads, warps>(
			core_row_scores(arguments, arena, first),
			(const float *)(arena + arguments.sinks_offset) + first,
			all_probs, denominators, denominators + heads,
			first_group, end_group);
	} else {
		core_weights_copy<threads>(
			core_row_scores(arguments, arena, first), all_probs,
			denominators, heads, first_group, end_group);
		core_commit_copies();
	}
	core_key_rows<threads>(&row, first_group * CORE_GROUP_KEYS,
			       end_group * CORE_GROUP_KEYS, key_rows);
	__syncthreads(); /* the row's keys */
#pragma unroll
	for (uint32_t ahead = 0; ahead + 1u < stages; ahead++) {
		core_stage_copy<key_bytes>(key_rows, row.ring,
					   ring + ahead * stage_bytes,
					   first_group + ahead, end_group,
					   warp_dim * sizeof(uint16_t), lane);
	}
	if (!is_joined) {
		core_wait_batches<stages - 1u>(); /* the weights */
	}
	__syncthreads();
	float values[dim_steps][tiles][ELEMENTS_PER_LANE] = {};
#pragma unroll 1
	for (uint32_t group = first_group; group < end_group; group++) {
		unsigned char *const stage =
			ring + (group - first_group) % stages * stage_bytes;
		core_wait_batches<stages - CORE_VALUE_AHEAD>();
		__syncwarp(); /* every lane's copies of the group; every lane past the one before */
		core_stage_copy<key_bytes>(
			key_rows, row.ring,
			ring + (group - first_group + stages - 1u) % stages *
					stage_bytes,
			group + stages - 1u, end_group,
			warp_dim * sizeof(uint16_t), lane);
		uint32_t dims[dim_steps][REGISTERS_PER_OPERAND_A];
		uint32_t weights[tiles][CORE_OPERAND_B_REGISTERS];
#pragma unroll
		for (uint32_t step = 0; step < dim_steps; step++) {
			core_load_matrices_transposed(
				dims[step],
				stage + core_stage_place<key_bytes>(
						matrix_row +
							matrix /
								CORE_KEY_HALVES *
								CORE_HALF_GROUP,
						step * CORE_KEY_HALVES +
							matrix %
								CORE_KEY_HALVES));
		}
		const uint16_t *const probs =
			all_probs + group * heads * CORE_GROUP_KEYS;
#pragma unroll
		for (uint32_t tile = 0; tile < tiles; tile++) {
			core_load_two_matrices(
				weights[tile],
				probs +
					(tile * CORE_HEADS +
					 (is_joined ?
						  matrix_row ^
							  (group %
							   CORE_JOINED_SKEW) :
						  matrix_row)) *
						CORE_GROUP_KEYS +
					(matrix % CORE_KEY_HALVES ^
					 ((matrix_row >>
					   CORE_PROBS_SWIZZLE_SHIFT) &
					  1u)) * CORE_CHUNK_HALVES);
		}
#pragma unroll
		for (uint32_t tile = 0; tile < tiles; tile++) {
#pragma unroll
			for (uint32_t step = 0; step < dim_steps; step++) {
				linear_tensor_core<LINEAR_FORM_CODES>(
					values[step][tile], dims[step],
					weights[tile][0], weights[tile][1]);
			}
		}
	}
	__syncthreads(); /* the weights are read no more */
	const float *const rotation =
		(const float *)(arena + arguments.rotation_offset) +
		(size_t)blockIdx.x * CORE_ROTATION_ROW_FLOATS;
	uint16_t *const staged = (uint16_t *)shared + warp * heads * warp_dims;
#pragma unroll
	for (uint32_t step = 0; step < dim_steps; step++) {
#pragma unroll
		for (uint32_t tile = 0; tile < tiles; tile++) {
#pragma unroll
			for (uint32_t element = 0; element < ELEMENTS_PER_LANE;
			     element++) {
				const uint32_t head =
					tile * CORE_HEADS +
					lane_place * COLUMNS_PER_LANE +
					element % COLUMNS_PER_LANE;
				const uint32_t dim =
					step * CORE_STEP_DIMS + lane_group +
					element / COLUMNS_PER_LANE *
						CORE_HALF_GROUP;
				staged[head * warp_dims + dim] =
					(uint16_t)core_output_bits<true>(
						values[step][tile][element],
						denominators[head], rotation,
						warp_dim + dim,
						LANES_PER_LANE_GROUP);
			}
		}
	}
	__syncwarp();
	for (uint32_t piece = lane; piece < heads * chunks;
	     piece += THREADS_PER_WARP) {
		const uint32_t head = piece / chunks, chunk = piece % chunks;
		const bool upper = paired && head >= DS41F_STEP_CORE_HEADS;
		const uint64_t base = upper ? second_output :
					      arguments.output_offset;
		const uint32_t local = upper ? head - DS41F_STEP_CORE_HEADS :
					       head;
		*(uint4 *)((uint16_t *)(arena + base) +
			   core_output_head(arguments, blockIdx.x,
					    first + local) *
				   DS41F_HEAD_DIMS +
			   warp_dim + chunk * CORE_CHUNK_HALVES) =
			*(const uint4 *)(staged + head * warp_dims +
					 chunk * CORE_CHUNK_HALVES);
	}
}
#endif

#define KERNEL_ATTENTION_CORE_HELPERS /* the helpers above, which the exact profile on class 120 shares */
#include "ds41f_attention_exact.cuh"

#if !defined(__CUDA_ARCH_FEAT_SM120_ALL)
/* The fixed order of a rank's step behind the reference order's scores (ds41f_attention_core_step_prepare): a block
 * loads one strip of the values while a thread a head and group of 16 keys forms the probabilities. The groups are
 * independent but for two short chains of the head's first thread, the running maximum and the denominator. Then a
 * warp takes 16 dims of eight heads. */
template <uint32_t tiles> struct core_step_store {
	static constexpr uint32_t heads = tiles * CORE_HEADS;
	static constexpr uint32_t warps =
		DS41F_STEP_CORE_STRIP_DIMS / CORE_WARP_DIMS;
	unsigned char keys[warps][CORE_GROUPS][CORE_VALUE_STAGE_BYTES];
	uint16_t probabilities[CORE_GROUPS][heads][CORE_GROUP_KEYS];
	float largest[heads][CORE_GROUPS];
	float maximum[heads][CORE_GROUPS];
	float factor[heads][CORE_GROUPS];
	float total[heads];
};
template <uint32_t tiles>
__device__ static __forceinline__ void
core_step_values(struct ds41f_attention_core_arguments_record arguments,
		 unsigned char *arena, unsigned char *shared)
{
	struct core_row row;
	uint32_t first, end;
	if (!core_row_open(arguments, arena, &row, &first, &end))
		return;
	using storage = core_step_store<tiles>;
	constexpr uint32_t dims = DS41F_STEP_CORE_STRIP_DIMS;
	storage *const held = (storage *)shared;
	constexpr uint32_t heads = storage::heads;
	constexpr uint32_t threads = CORE_GROUPS * heads;
	const uint32_t thread = threadIdx.x, warp = thread / THREADS_PER_WARP,
		       lane = thread % THREADS_PER_WARP;
	const uint32_t head = thread / CORE_GROUPS,
		       group = thread % CORE_GROUPS;
	const uint32_t base = arguments.first_head + blockIdx.y * heads;
	const uint32_t start = blockIdx.z * dims;
	const float *const scores =
		core_row_scores(arguments, arena, base + head) +
		group * CORE_GROUP_KEYS;
	const bool live = group >= first && group < end;
	const bool full = first == 0 && end == CORE_GROUPS;
	float values[CORE_GROUP_KEYS];
#pragma unroll
	for (uint32_t i = 0; i < CORE_GROUP_KEYS; i += CORE_CHUNK_FLOATS) {
		const float4 four = live ? *(const float4 *)(scores + i) :
					   make_float4(-INFINITY, -INFINITY,
						       -INFINITY, -INFINITY);
		values[i] = four.x;
		values[i + 1u] = four.y;
		values[i + CORE_CHUNK_FLOATS / DS41F_PAIR_VALUES] = four.z;
		values[i + CORE_CHUNK_FLOATS - 1u] = four.w;
	}
	const float sink =
		((const float *)(arena + arguments.sinks_offset))[base + head];
	/* at most sixteen 16-byte copies a lane, into the transposed layout that
	 * core_dim_operands reads */
	constexpr uint32_t chunks = dims / CORE_CHUNK_HALVES;
	static_assert(
		CORE_GROUPS == DS41F_STEP_CORE_GROUPS &&
			CORE_KEYS * chunks % threads == 0 &&
			sizeof(storage) ==
				DS41F_STEP_CORE_SHARED_BYTES(tiles) &&
			sizeof(held->maximum) >= storage::warps * heads *
							 CORE_WARP_DIMS *
							 sizeof(uint16_t),
		"whole copies per thread and room for the epilogue over the maxima");
	LINEAR_DEVICE_CHECK(
		arguments.pool_ratio != 0 && blockDim.x == threads &&
		gridDim.z * dims == DS41F_HEAD_DIMS &&
		arguments.heads_per_block == heads &&
		arguments.first_head + gridDim.y * heads <= DS41F_HEADS_VALUE);
#pragma unroll
	for (uint32_t chunk = thread; chunk < CORE_KEYS * chunks;
	     chunk += threads) {
		const uint32_t key = chunk / chunks, dim = chunk % chunks;
		const int32_t index = key >= end * CORE_GROUP_KEYS ?
					      -1 :
					      core_key_index(&row, key);
		const uint32_t local = key % CORE_GROUP_KEYS;
		const uint32_t place = dim % CORE_KEY_HALVES ^
				       (local / CORE_VALUE_SWIZZLE_KEYS %
					CORE_VALUE_KEY_CHUNKS);
		const unsigned char *source =
			index < 0 ? row.ring : core_key_row(&row, key, index);
		core_copy_chunk(held->keys[dim / CORE_KEY_HALVES]
					  [key / CORE_GROUP_KEYS] +
					local * CORE_VALUE_KEY_BYTES +
					place * CORE_CHUNK_BYTES,
				index < 0 ? row.ring :
					    source + start * sizeof(uint16_t) +
						    dim * CORE_CHUNK_BYTES,
				index < 0 ? 0u : CORE_CHUNK_BYTES);
	}
	core_commit_copies();
	/* A group outside the visible range cannot raise the maximum. */
	float high = DS41F_ATTENTION_CORE_SCORE_FLOOR;
#pragma unroll
	for (uint32_t i = 0; i < CORE_GROUP_KEYS; i++)
		high = fmaxf(high, values[i]);
	held->largest[head][group] = high;
	__syncthreads();
	if (thread < heads) {
		float maximum = DS41F_ATTENTION_CORE_SCORE_FLOOR;
#pragma unroll
		for (uint32_t group_index = 0; group_index < CORE_GROUPS;
		     group_index++) {
			const float top = held->largest[thread][group_index];
			maximum =
				top > maximum + DS41F_ATTENTION_CORE_RESCALE_STEP ?
					top :
					maximum;
			held->maximum[thread][group_index] = maximum;
		}
	}
	__syncthreads();
	const float maximum = held->maximum[head][group];
	{
		const float previous =
			group == 0 ? DS41F_ATTENTION_CORE_SCORE_FLOOR :
				     held->maximum[head][group - 1u];
		held->factor[head][group] =
			maximum == previous ? 1.0f : expf(previous - maximum);
	}
	/* core_softmax's order: the halves in pairs, then three steps */
	float probabilities[CORE_GROUP_KEYS];
#pragma unroll
	for (uint32_t i = 0; i < CORE_GROUP_KEYS; i++) {
		probabilities[i] = expf(values[i] - maximum);
		const uint32_t place =
			i ^ (((head >> CORE_PROBS_SWIZZLE_SHIFT) & 1u) *
			     CORE_HALF_GROUP);
		held->probabilities[group][head][place] =
			core_weight<false>(probabilities[i]);
	}
#pragma unroll
	for (uint32_t i = 0; i < CORE_HALF_GROUP; i++)
		probabilities[i] = (0.0f + probabilities[i]) +
				   probabilities[i + CORE_HALF_GROUP];
#pragma unroll
	for (uint32_t step = 1; step < CORE_HALF_GROUP; step += step) {
#pragma unroll
		for (uint32_t i = 0; i < CORE_HALF_GROUP; i += step + step)
			probabilities[i] += probabilities[i + step];
	}
	held->largest[head][group] = probabilities[0];
	__syncthreads();
	if (group == 0) {
		float sum = 0.0f;
#pragma unroll
		for (uint32_t group_index = 0; group_index < CORE_GROUPS;
		     group_index++) {
			sum *= held->factor[head][group_index];
			sum += held->largest[head][group_index];
		}
		held->total[head] =
			sum +
			expf(sink - held->maximum[head][CORE_GROUPS - 1u]);
	}
	core_wait_copies();
	__syncthreads();
	if (warp >= storage::warps * tiles)
		return;
	const uint32_t slice = warp / tiles, tile = warp % tiles;
	const uint32_t warp_head =
		tile * CORE_HEADS +
		lane % LANES_PER_LANE_GROUP * COLUMNS_PER_LANE;
	const uint32_t warp_dim = start + slice * CORE_WARP_DIMS;
	float sums[ELEMENTS_PER_LANE] = {};
#pragma unroll
	for (uint32_t group_index = 0; group_index < CORE_GROUPS;
	     group_index++) {
		if (!full && (group_index < first || group_index >= end))
			continue;
		uint32_t operands[REGISTERS_PER_OPERAND_A +
				  CORE_OPERAND_B_REGISTERS];
		core_dim_operands<1u>(
			held->keys[slice][group_index],
			held->probabilities[group_index][tile * CORE_HEADS],
			lane, operands);
		{
#pragma unroll
			for (uint32_t i = 0; i < ELEMENTS_PER_LANE; i++)
				sums[i] *= held->factor[warp_head +
							i % COLUMNS_PER_LANE]
						       [group_index];
		}
		linear_tensor_core<LINEAR_FORM_CODES>(
			sums, operands, operands[REGISTERS_PER_OPERAND_A],
			operands[REGISTERS_PER_OPERAND_A + 1u]);
	}
	const float *const rotation =
		(const float *)(arena + arguments.rotation_offset) +
		(size_t)blockIdx.x * CORE_ROTATION_ROW_FLOATS;
	/* a warp's outputs over its own part of the maxima, which nothing reads any more */
	uint16_t *const staged =
		(uint16_t *)held->maximum + warp * CORE_HEADS * CORE_WARP_DIMS;
#pragma unroll
	for (uint32_t i = 0; i < ELEMENTS_PER_LANE; i++) {
		const uint32_t dim = lane / LANES_PER_LANE_GROUP +
				     i / COLUMNS_PER_LANE * CORE_HALF_GROUP;
		const uint32_t which = warp_head + i % COLUMNS_PER_LANE;
		staged[which % CORE_HEADS * CORE_WARP_DIMS + dim] =
			(uint16_t)core_output_bits<false>(
				sums[i], held->total[which], rotation,
				warp_dim + dim, LANES_PER_LANE_GROUP);
	}
	__syncwarp();
	if (lane < CORE_HEADS * CORE_KEY_HALVES) {
		*(uint4 *)((uint16_t *)(arena + arguments.output_offset) +
			   core_output_head(arguments, blockIdx.x,
					    base + tile * CORE_HEADS +
						    lane / CORE_KEY_HALVES) *
				   DS41F_HEAD_DIMS +
			   warp_dim +
			   lane % CORE_KEY_HALVES * CORE_CHUNK_HALVES) =
			((const uint4 *)staged)[lane];
	}
}
#endif

/* grid (rows of the program, head_count / 8), block of 128 threads, DS41F_ATTENTION_CORE_SHARED_BYTES_VALUE. */
extern "C" __global__ void
attention_core_entry(struct ds41f_attention_core_arguments_record arguments,
		     unsigned char *arena)
{
	extern __shared__ __align__(
		CORE_CHUNK_BYTES) unsigned char core_shared[];
#if !defined(__CUDA_ARCH_FEAT_SM120_ALL)
	if (gridDim.z > 1u) { /* a step's values behind their scores */
		if (arguments.heads_per_block == DS41F_STEP_CORE_HEADS)
			core_step_values<DS41F_STEP_CORE_WIDE_TILES>(
				arguments, arena, core_shared);
		else
			core_step_values<1u>(arguments, arena, core_shared);
		return;
	}
#endif
	core_attention<false>(arguments, arena, core_shared);
}

/* The draft's block window (ds41f_attention_core_records.h: the block core): the fixed order's launch. */
extern "C" __global__ void
attention_core_block_entry(struct ds41f_attention_core_arguments_record arguments,
			   unsigned char *arena)
{
	extern __shared__ __align__(
		CORE_CHUNK_BYTES) unsigned char core_shared[];
	core_attention<true>(arguments, arena, core_shared);
}

#if !LINEAR_THREAD_SUMS
/* The reference order's scores of a block, its tiles of 8 heads from heads_per_block. */
template <bool records>
__device__ static __forceinline__ void
core_scores_block(const struct ds41f_attention_core_arguments_record arguments,
		  unsigned char *arena, unsigned char *shared)
{
	LINEAR_DEVICE_CHECK(
		arguments.heads_per_block == CORE_HEADS ||
		arguments.heads_per_block == CORE_TWO_TILES * CORE_HEADS ||
		arguments.heads_per_block == CORE_FOUR_TILES * CORE_HEADS ||
		arguments.heads_per_block ==
			DS41F_ATTENTION_CORE_SCORE_TILES_MOST * CORE_HEADS);
	switch (arguments.heads_per_block / CORE_HEADS) {
	case 1u:
		core_tile_scores<1u, records>(arguments, arena, shared);
		break;
	case CORE_TWO_TILES:
		core_tile_scores<CORE_TWO_TILES, records>(arguments, arena,
							  shared);
		break;
	case CORE_FOUR_TILES:
		core_tile_scores<CORE_FOUR_TILES, records>(arguments, arena,
							   shared);
		break;
	default:
		core_tile_scores<DS41F_ATTENTION_CORE_SCORE_TILES_MOST, records>(
			arguments, arena, shared);
		break;
	}
}

/* The reference order's softmax and values of a block, its tiles of 8 heads from heads_per_block. */
template <bool records>
__device__ static __forceinline__ void
core_values_block(const struct ds41f_attention_core_arguments_record arguments,
		  unsigned char *arena, unsigned char *shared)
{
	LINEAR_DEVICE_CHECK(arguments.heads_per_block == CORE_HEADS ||
			    arguments.heads_per_block ==
				    DS41F_ATTENTION_CORE_VALUE_TILES_MOST *
					    CORE_HEADS);
	if (arguments.heads_per_block == CORE_HEADS) {
		core_tile_values<1u, records>(arguments, arena, shared);
	} else {
		core_tile_values<DS41F_ATTENTION_CORE_VALUE_TILES_MOST, records>(
			arguments, arena, shared);
	}
}
#endif

/* The reference order's scores, then its softmax and values (ds41f_attention_core_records.h: the launches); on class
 * 120 in the exact profile ds41f_attention_exact.cuh's. */
extern "C" __global__ void attention_core_scores_entry(
	struct ds41f_attention_core_arguments_record arguments,
	unsigned char *arena)
{
	extern __shared__ __align__(
		CORE_CHUNK_BYTES) unsigned char core_shared[];
#if LINEAR_THREAD_SUMS
	exact_tile_scores(arguments, arena, core_shared);
#else
	core_scores_block<false>(arguments, arena, core_shared);
#endif
}

extern "C" __global__ void
attention_core_values_entry(struct ds41f_attention_core_arguments_record arguments,
			    unsigned char *arena)
{
	extern __shared__ __align__(
		CORE_CHUNK_BYTES) unsigned char core_shared[];
#if LINEAR_THREAD_SUMS
	exact_tile_values(arguments, arena, core_shared);
#else
	core_values_block<false>(arguments, arena, core_shared);
#endif
}

#if !LINEAR_THREAD_SUMS /* class 120's emulation of class 80 has none of these (ds41f_attention_core.c) */
/* The softmax once a row, then the values of its weights, a block's tiles of 8 heads from heads_per_block
 * (ds41f_attention_core_records.h: the launches). */
extern "C" __global__ void attention_core_softmax_entry(
	struct ds41f_attention_core_arguments_record arguments,
	unsigned char *arena)
{
	extern __shared__ __align__(
		CORE_CHUNK_BYTES) unsigned char core_shared[];
	core_row_softmax(arguments, arena, core_shared);
}

extern "C" __global__ void attention_core_weighted_values_entry(
	struct ds41f_attention_core_arguments_record arguments,
	unsigned char *arena)
{
	extern __shared__ __align__(
		CORE_CHUNK_BYTES) unsigned char core_shared[];
	LINEAR_DEVICE_CHECK(arguments.heads_per_block == CORE_SOFTMAX_HEADS ||
			    arguments.heads_per_block ==
				    DS41F_ATTENTION_CORE_WEIGHTED_TILES_MOST *
					    CORE_HEADS);
	if (arguments.heads_per_block == CORE_SOFTMAX_HEADS) {
		core_tile_values<CORE_SOFTMAX_TILES, false, true>(
			arguments, arena, core_shared);
	} else {
		core_tile_values<DS41F_ATTENTION_CORE_WEIGHTED_TILES_MOST,
				 false, true>(arguments, arena, core_shared);
	}
}

#define CORE_CLASS_80_ARCHITECTURE 800
/* The softmax and values of blocks of 16 heads with the scores held (--step_shell_kernels), on class 80 alone. */
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == CORE_CLASS_80_ARCHITECTURE
extern "C" __global__ void attention_core_values_held_entry(
	struct ds41f_attention_core_arguments_record arguments,
	unsigned char *arena)
{
	extern __shared__ __align__(
		CORE_CHUNK_BYTES) unsigned char core_shared[];
	LINEAR_DEVICE_CHECK(arguments.heads_per_block ==
				    DS41F_ATTENTION_CORE_VALUE_TILES_MOST *
					    CORE_HEADS &&
			    arguments.pool_ratio != 0);
	core_tile_values<DS41F_ATTENTION_CORE_VALUE_TILES_MOST, false, false,
			 true>(arguments, arena, core_shared);
}
#endif

/* The row form: a row's scores by one block, its values by one block. */
extern "C" __global__ void attention_core_row_scores_entry(
	struct ds41f_attention_core_arguments_record arguments,
	unsigned char *arena)
{
	extern __shared__ __align__(
		CORE_CHUNK_BYTES) unsigned char core_shared[];
	core_row_form_scores<false>(arguments, arena, core_shared);
}

/* The row form's scores by a block a part of the row's groups of keys (--core_row_blocks=4), on class 80 alone. */
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == CORE_CLASS_80_ARCHITECTURE
extern "C" __global__ void attention_core_span_scores_entry(
	struct ds41f_attention_core_arguments_record arguments,
	unsigned char *arena)
{
	extern __shared__ __align__(
		CORE_CHUNK_BYTES) unsigned char core_shared[];
	core_row_form_scores<true>(arguments, arena, core_shared);
}
#endif

/* The row form of a tensor split's rank (DS41F_ATTENTION_CORE_ROWS_RANK), on class 80 alone. */
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == CORE_CLASS_80_ARCHITECTURE
/* A rank's online softmax, --prefill_fast_math bit 16. A stage holds two groups of 16 keys.
 * On the way in, one warp per group and 128-dim slice. On the way out, a warp owns 64 dims
 * across both groups. The intervening softmax gives a warp two heads and each lane one key.
 * Stagger adjacent head pairs by eight keys so both views of the partials span the banks. */
__device__ static __forceinline__ uint32_t core_pair_place(uint32_t pair,
							   uint32_t key)
{
	return pair * THREADS_PER_WARP +
	       (key ^ (pair % CORE_SLICES * CORE_HALF_GROUP));
}

/* The maximum includes all preceding groups. Round only the new weights. The value accumulators
 * and the denominator stay FP32 on each change of scale. Lane zero adds the two groups in order. */
__device__ static __forceinline__ void
core_online_weight(float score, uint32_t head, uint32_t lane, float *maximum,
		   float *total, float *factors, uint16_t *weights)
{
	float next = fmaxf(*maximum, score);
#pragma unroll
	for (uint32_t i = 1; i < THREADS_PER_WARP; i <<= 1u)
		next = fmaxf(next, __shfl_xor_sync(CORE_EVERY_LANE, next, i));
	const float scale = expf(*maximum - next);
	float p = expf(score - next);
	*maximum = next;
	const uint32_t group = lane / CORE_GROUP_KEYS;
	const uint32_t swizzle =
		(head >> CORE_PROBS_SWIZZLE_SHIFT & 1u) * CORE_HALF_GROUP;
	weights[(group * DS41F_STEP_CORE_HEADS + head) * CORE_GROUP_KEYS +
		(lane % CORE_GROUP_KEYS ^ swizzle)] = core_weight<true>(p);
	p += __shfl_xor_sync(CORE_EVERY_LANE, p, CORE_HALF_GROUP);
#pragma unroll
	for (uint32_t i = 1; i < CORE_HALF_GROUP; i <<= 1u)
		p += __shfl_xor_sync(CORE_EVERY_LANE, p, i);
	*total = *total * scale + p;
	*total += __shfl_xor_sync(CORE_EVERY_LANE, p, CORE_GROUP_KEYS);
	if (lane == 0)
		factors[head] = scale;
}

#define CORE_ONLINE_BLOCKS 2u /* resident per SM */
extern "C" __global__ void
__launch_bounds__(DS41F_ATTENTION_CORE_ONLINE_THREADS, CORE_ONLINE_BLOCKS)
	attention_core_rank_online_entry(
		struct ds41f_attention_core_arguments_record arguments,
		unsigned char *arena)
{
	extern __shared__ __align__(
		CORE_CHUNK_BYTES) unsigned char core_shared[];
	constexpr uint32_t threads = DS41F_ATTENTION_CORE_ONLINE_THREADS,
			   heads = DS41F_STEP_CORE_HEADS,
			   tiles = heads / CORE_HEADS,
			   warps = threads / THREADS_PER_WARP,
			   groups = warps / CORE_SLICES,
			   warp_dims = DS41F_HEAD_DIMS / warps,
			   dim_steps = warp_dims / CORE_STEP_DIMS,
			   stage_bytes = warps * CORE_SLICE_STAGE_BYTES;
	constexpr size_t partials_at = CORE_STAGES * stage_bytes,
			 keys_at = partials_at +
				   CORE_SLICES * threads * sizeof(float2),
			 weights_at = keys_at + CORE_VALUE_ROWS_BYTES,
			 factors_at = weights_at + THREADS_PER_WARP * heads *
							   sizeof(uint16_t);
	static_assert(groups * CORE_GROUP_KEYS == THREADS_PER_WARP &&
			      warps * COLUMNS_PER_LANE == heads &&
			      factors_at + heads * sizeof(float2) ==
				      DS41F_ATTENTION_CORE_ONLINE_SHARED_BYTES,
		      "one key per lane, a head pair per warp");
	struct core_row row;
	uint32_t first_group, end_group;
	if (!core_row_open(arguments, arena, &row, &first_group, &end_group))
		return;
	const uint32_t first = arguments.first_head;
	LINEAR_DEVICE_CHECK(blockDim.x == threads && gridDim.y == 1u &&
			    gridDim.z == 1u &&
			    first + heads <= DS41F_HEADS_VALUE &&
			    arguments.heads_per_block == heads &&
			    arguments.pool_ratio == DS41F_POOLED_RATIO);
	const uint32_t warp = threadIdx.x / THREADS_PER_WARP,
		       lane = threadIdx.x % THREADS_PER_WARP,
		       group = warp / CORE_SLICES, slice = warp % CORE_SLICES,
		       matrix = lane / CORE_MATRIX_ROWS,
		       matrix_row = lane % CORE_MATRIX_ROWS,
		       lane_group = lane / LANES_PER_LANE_GROUP,
		       lane_place = lane % LANES_PER_LANE_GROUP;
	float2 *const partials = (float2 *)(core_shared + partials_at);
	const unsigned char **const keys =
		(const unsigned char **)(core_shared + keys_at);
	uint16_t *const weights = (uint16_t *)(core_shared + weights_at);
	float *const factors = (float *)(core_shared + factors_at);
	float *const denominators = factors + heads;
	unsigned char *const queries =
		core_shared + slice * heads * CORE_SLICE_QUERY_BYTES;
	uint32_t held[tiles][CORE_STEPS][CORE_OPERAND_B_REGISTERS];
	if (group == 0)
		core_row_queries_copy<heads>(
			arena + arguments.queries_offset +
				(size_t)blockIdx.x * DS41F_HEADS_ROW_BYTES +
				(size_t)first * CORE_ROW_BYTES,
			queries, slice, lane);
	core_key_rows<threads>(&row, 0, end_group * CORE_GROUP_KEYS, keys);
	if (end_group % groups != 0 && threadIdx.x < CORE_GROUP_KEYS)
		keys[end_group * CORE_GROUP_KEYS + threadIdx.x] = NULL;
	core_wait_copies();
	__syncthreads();
	core_row_queries_load<tiles>(queries, lane, held);
	__syncthreads(); /* both warps have read their slice, the stages may replace it */
	float maxima[COLUMNS_PER_LANE] = { DS41F_ATTENTION_CORE_SCORE_FLOOR,
					   DS41F_ATTENTION_CORE_SCORE_FLOOR };
	float totals[COLUMNS_PER_LANE] = {};
	float values[dim_steps][tiles][ELEMENTS_PER_LANE] = {};
	const uint32_t offset = warp * CORE_SLICE_STAGE_BYTES;
	core_stage_copy<CORE_SLICE_KEY_BYTES>(
		keys, row.ring, core_shared + offset, group, end_group,
		slice * CORE_SLICE_KEY_BYTES, lane);
#pragma unroll 1
	for (uint32_t start = 0; start < end_group; start += groups) {
		const uint32_t stage = start / groups % CORE_STAGES;
		const unsigned char *const data =
			core_shared + stage * stage_bytes;
		core_wait_batches<0>();
		__syncwarp();
		core_stage_copy<CORE_SLICE_KEY_BYTES>(
			keys, row.ring,
			core_shared + (stage ^ 1u) * stage_bytes + offset,
			start + groups + group, end_group + end_group % groups,
			slice * CORE_SLICE_KEY_BYTES, lane);
		float scores[tiles][ELEMENTS_PER_LANE] = {};
#pragma unroll
		for (uint32_t step = 0; step < CORE_STEPS; step++) {
			uint32_t k[REGISTERS_PER_OPERAND_A];
			core_load_matrices(
				k,
				data + offset +
					core_stage_place<CORE_SLICE_KEY_BYTES>(
						matrix_row +
							matrix %
								CORE_KEY_HALVES *
								CORE_HALF_GROUP,
						step * CORE_KEY_HALVES +
							matrix /
								CORE_KEY_HALVES));
#pragma unroll
			for (uint32_t tile = 0; tile < tiles; tile++)
				linear_tensor_core<LINEAR_FORM_CODES>(
					scores[tile], k, held[tile][step][0],
					held[tile][step][1]);
		}
#pragma unroll
		for (uint32_t tile = 0; tile < tiles; tile++) {
			const uint32_t pair =
				tile * (CORE_HEADS / COLUMNS_PER_LANE) +
				lane_place;
#pragma unroll
			for (uint32_t half = 0; half < CORE_KEY_HALVES;
			     half++) {
				const uint32_t key = group * CORE_GROUP_KEYS +
						     lane_group +
						     half * CORE_HALF_GROUP;
				partials[slice * threads +
					 core_pair_place(pair, key)] =
					make_float2(
						scores[tile]
						      [half * COLUMNS_PER_LANE],
						scores[tile]
						      [half * COLUMNS_PER_LANE +
						       1u]);
			}
		}
		__syncthreads();
		float2 sum = {};
#pragma unroll
		for (uint32_t i = 0; i < CORE_SLICES; i++) {
			const float2 term =
				partials[i * threads +
					 core_pair_place(warp, lane)];
			sum.x += term.x;
			sum.y += term.y;
		}
		const bool valid = keys[start * CORE_GROUP_KEYS + lane] != NULL;
#pragma unroll
		for (uint32_t j = 0; j < COLUMNS_PER_LANE; j++)
			core_online_weight(
				valid ? (j == 0 ? sum.x : sum.y) *
						DS41F_ATTENTION_CORE_SCALE :
					-INFINITY,
				warp * COLUMNS_PER_LANE + j, lane, &maxima[j],
				&totals[j], factors, weights);
		__syncthreads(); /* all weights, factors and both groups of keys */
#pragma unroll
		for (uint32_t tile = 0; tile < tiles; tile++) {
#pragma unroll
			for (uint32_t element = 0; element < ELEMENTS_PER_LANE;
			     element++) {
				const uint32_t head =
					tile * CORE_HEADS +
					lane_place * COLUMNS_PER_LANE +
					element % COLUMNS_PER_LANE;
#pragma unroll
				for (uint32_t step = 0; step < dim_steps;
				     step++)
					values[step][tile][element] *=
						factors[head];
			}
		}
#pragma unroll
		for (uint32_t part = 0; part < groups; part++) {
			uint32_t p[tiles][CORE_OPERAND_B_REGISTERS];
#pragma unroll
			for (uint32_t tile = 0; tile < tiles; tile++)
				core_load_two_matrices(
					p[tile],
					weights +
						(part * heads +
						 tile * CORE_HEADS +
						 matrix_row) *
							CORE_GROUP_KEYS +
						(matrix % CORE_KEY_HALVES ^
						 (matrix_row >>
						  CORE_PROBS_SWIZZLE_SHIFT)) *
							CORE_HALF_GROUP);
			const unsigned char *const strip =
				data + (part * CORE_SLICES + warp / groups) *
					       CORE_SLICE_STAGE_BYTES;
#pragma unroll
			for (uint32_t step = 0; step < dim_steps; step++) {
				uint32_t k[REGISTERS_PER_OPERAND_A];
				core_load_matrices_transposed(
					k,
					strip + core_stage_place<
							CORE_SLICE_KEY_BYTES>(
							matrix_row +
								matrix /
									CORE_KEY_HALVES *
									CORE_HALF_GROUP,
							warp % groups *
									(warp_dims /
									 CORE_CHUNK_HALVES) +
								step * CORE_KEY_HALVES +
								matrix %
									CORE_KEY_HALVES));
#pragma unroll
				for (uint32_t tile = 0; tile < tiles; tile++)
					linear_tensor_core<LINEAR_FORM_CODES>(
						values[step][tile], k,
						p[tile][0], p[tile][1]);
			}
		}
		__syncthreads(); /* no reader of the current stage remains */
	}
	if (lane == 0) {
		const float *const sinks =
			(const float *)(arena + arguments.sinks_offset) + first;
#pragma unroll
		for (uint32_t j = 0; j < COLUMNS_PER_LANE; j++) {
			const uint32_t head = warp * COLUMNS_PER_LANE + j;
			denominators[head] =
				totals[j] + expf(sinks[head] - maxima[j]);
		}
	}
	__syncthreads();
	/* Each warp owns one 64-dim strip of every head. Stage the fragments as
	 * 16-byte chunks for either output stride. */
	const float *const rotation =
		(const float *)(arena + arguments.rotation_offset) +
		(size_t)blockIdx.x * CORE_ROTATION_ROW_FLOATS;
	const uint32_t warp_dim = warp * warp_dims;
	uint16_t (*const strip)[warp_dims] =
		(uint16_t (*)[warp_dims])core_shared + warp * heads;
#pragma unroll
	for (uint32_t step = 0; step < dim_steps; step++) {
#pragma unroll
		for (uint32_t tile = 0; tile < tiles; tile++) {
#pragma unroll
			for (uint32_t element = 0; element < ELEMENTS_PER_LANE;
			     element++) {
				const uint32_t head =
					tile * CORE_HEADS +
					lane_place * COLUMNS_PER_LANE +
					element % COLUMNS_PER_LANE;
				const uint32_t dim =
					step * CORE_STEP_DIMS + lane_group +
					element / COLUMNS_PER_LANE *
						CORE_HALF_GROUP;
				strip[head][dim] =
					(uint16_t)core_output_bits<true>(
						values[step][tile][element],
						denominators[head], rotation,
						warp_dim + dim,
						LANES_PER_LANE_GROUP);
			}
		}
	}
	__syncwarp();
	constexpr uint32_t chunks = warp_dims / CORE_CHUNK_HALVES;
	uint4 *const output = (uint4 *)(arena + arguments.output_offset);
#pragma unroll
	for (uint32_t piece = lane; piece < heads * chunks;
	     piece += THREADS_PER_WARP) {
		const size_t head = core_output_head(arguments, blockIdx.x,
						     first + piece / chunks);
		output[(head * DS41F_HEAD_DIMS + warp_dim) / CORE_CHUNK_HALVES +
		       piece % chunks] = ((const uint4 *)strip)[piece];
	}
}

extern "C" __global__ void attention_core_pair_scores_entry(
	struct ds41f_attention_core_arguments_record arguments, unsigned char *arena)
{
	extern __shared__ __align__(CORE_CHUNK_BYTES) unsigned char core_shared[];
	core_row_form_scores<true, true, true>(arguments, arena, core_shared);
}

extern "C" __global__ void attention_core_pair_values_entry(
	struct ds41f_attention_pair_arguments arguments, unsigned char *arena)
{
	extern __shared__ __align__(
		CORE_CHUNK_BYTES) unsigned char core_shared[];
	core_row_form_values<true, true, true>(arguments.core, arena,
					       core_shared,
					       arguments.second_output_offset);
}

extern "C" __global__ void attention_core_rank_scores_entry(
	struct ds41f_attention_core_arguments_record arguments,
	unsigned char *arena)
{
	extern __shared__ __align__(
		CORE_CHUNK_BYTES) unsigned char core_shared[];
	core_row_form_scores<true, true>(arguments, arena, core_shared);
}

extern "C" __global__ void attention_core_rank_values_entry(
	struct ds41f_attention_core_arguments_record arguments,
	unsigned char *arena)
{
	extern __shared__ __align__(
		CORE_CHUNK_BYTES) unsigned char core_shared[];
	core_row_form_values<true, true>(arguments, arena, core_shared);
}
#endif

extern "C" __global__ void attention_core_row_values_entry(
	struct ds41f_attention_core_arguments_record arguments,
	unsigned char *arena)
{
	extern __shared__ __align__(
		CORE_CHUNK_BYTES) unsigned char core_shared[];
	core_row_form_values<false>(arguments, arena, core_shared);
}

/* The row form's values with the softmax in their block (--core_row_blocks=3). */
extern "C" __global__ void attention_core_row_joined_values_entry(
	struct ds41f_attention_core_arguments_record arguments,
	unsigned char *arena)
{
	extern __shared__ __align__(
		CORE_CHUNK_BYTES) unsigned char core_shared[];
	core_row_form_values<true>(arguments, arena, core_shared);
}

/* The same over a pool of FP4 records (ds41f_attention_core_records.h). */
extern "C" __global__ void attention_core_scores_records_entry(
	struct ds41f_attention_core_arguments_record arguments,
	unsigned char *arena)
{
	extern __shared__ __align__(
		CORE_CHUNK_BYTES) unsigned char core_shared[];
	core_scores_block<true>(arguments, arena, core_shared);
}

extern "C" __global__ void attention_core_values_records_entry(
	struct ds41f_attention_core_arguments_record arguments,
	unsigned char *arena)
{
	extern __shared__ __align__(
		CORE_CHUNK_BYTES) unsigned char core_shared[];
	core_values_block<true>(arguments, arena, core_shared);
}
#endif
