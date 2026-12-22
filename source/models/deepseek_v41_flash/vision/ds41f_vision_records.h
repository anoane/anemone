/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_vision_records.h: the ViT passes, C11 and CUDA. Every value array is row-major bfloat16, every matrix
 * [output][input]; RMS weights are float32 or packed bfloat16 widened to float32. Outputs round to nearest even
 * after every reference operation. QKV is [patch][Q,K,V][head][channel]. RoPE uses height then width frequencies
 * and split halves.
 * Attention visits 128-key tiles from last to first, with online float32 maxima, four denominator partials,
 * base-two exponentials and BF16 unnormalized probabilities for each value product. Accumulators rescale when
 * the maximum changes; four partials reduce only at final normalization and the output rounds to BF16.
 * UNFOLD pads bottom/right with zero and writes [cell][channel][dy][dx], as torch.nn.functional.unfold.
 * ADD, ROPE and GELU allow their documented in-place destination; other write ranges must be disjoint.
 * LINEAR uses native BF16 tensor products and FP32 accumulators. The K-partition field in flags is zero for
 * one complete product, or a multiple of 16 inputs: each partition starts fresh FP32 accumulators, adds the
 * preceding BF16 result, and rounds to BF16. A bias is added only in the first partition unless BIAS_LAST is
 * set: then the final partition adds it to its FP32 accumulator before the carried BF16 value and final rounding.
 * BIAS_LAST has no effect without BIAS. MMA_K8 selects two ascending K8 BF16 products per loaded K16 tile;
 * the default is one native K16 product. Both use FP32 accumulators and the same BF16 partition boundary.
 * A launch uses 256 threads. LINEAR owns 16 by 16 row/output tiles in grid.y/grid.x; element passes flatten grid.x.
 * RMS and ROPE use one block per row; ATTENTION owns 16 queries of one head per block. LINEAR_WIDE (inputs a multiple
 * of 64, outputs of 128) and ATTENTION_WIDE (heads of 64 channels) give the same bits from 128 rows a block, with the
 * tiles in dynamic shared memory. RoPE uses bounded FP64 polynomials and packed FP32 trig corrections. Exact
 * card/library agreement is qualified separately from this layout.
 * MERGE uses grid_height/grid_width of the language grid and writes START, cells/newlines, END, repeating
 * each row copies times (Hyper-Connections). source is the cell grid; weights/bias/auxiliary the delimiters.
 */
#ifndef DS41F_VISION_RECORDS_H
#define DS41F_VISION_RECORDS_H

#include <stdint.h>

#define DS41F_VISION_THREADS 256u
#define DS41F_VISION_LINEAR_TILE 16u
#define DS41F_VISION_ATTENTION_KEY_TILE 128u
#define DS41F_VISION_ATTENTION_QUERY_TILE 16u
#define DS41F_VISION_ATTENTION_SUM_LANES 4u
#define DS41F_VISION_ATTENTION_COLUMNS_PER_LANE 2u
#define DS41F_VISION_ARGUMENT_BYTES 80u
#define DS41F_VISION_MAXIMUM_LAYERS 32u
#define DS41F_VISION_MAXIMUM_WIDTH 1024u
#define DS41F_VISION_MAXIMUM_INTERMEDIATE 2816u
#define DS41F_VISION_MAXIMUM_LANGUAGE_WIDTH 5120u
#define DS41F_VISION_MAXIMUM_PATCHES 9216u
#define DS41F_VISION_MAXIMUM_TOKENS 1024u
#define DS41F_VISION_PATCH_SIZE 14u
#define DS41F_VISION_DOWNSAMPLE_RATIO 3u
#define DS41F_VISION_HEADS 16u
#define DS41F_VISION_ROPE_THETA 10000.0f
#define DS41F_VISION_NORM_EPSILON 1e-6f
#define DS41F_VISION_CHANNELS 3u
#define DS41F_VISION_QKV_COMPONENTS 3u
#define DS41F_VISION_GATE_COMPONENTS 2u
#define DS41F_VISION_HALF_DIVISOR 2u
#define DS41F_VISION_ROPE_AXES 2u
#define DS41F_VISION_ROPE_PARTS 4u
#define DS41F_VISION_ALIGNMENT 256u
#define DS41F_VISION_BFLOAT16_BYTES 2u
#define DS41F_VISION_FLOAT_BYTES 4u
#define DS41F_VISION_LINEAR_BIAS 1u
#define DS41F_VISION_LINEAR_BIAS_LAST 2u
#define DS41F_VISION_LINEAR_MMA_K8 4u
#define DS41F_VISION_LINEAR_K_PARTITION_SHIFT 8u
#define DS41F_VISION_LINEAR_K_PARTITION_MASK 0x3FFF00u
#define DS41F_VISION_NORM_BFLOAT16_WEIGHT 2u
#define DS41F_VISION_MAXIMUM_COPIES 4u
#define DS41F_VISION_SESSION_IMAGES \
	8u /* a session's embedding rows hold this many images of the most tokens */
#define DS41F_VISION_SESSION_ROWS \
	8192u /* DS41F_VISION_SESSION_IMAGES of DS41F_VISION_MAXIMUM_TOKENS; a plan's session_rows are at most these */
#define DS41F_VISION_MAXIMUM_SPANS \
	30u /* resident spans: the 16-byte head and 8-byte spans fill the record */
#define DS41F_VISION_SESSION_METADATA_BYTES 256u
#define DS41F_VISION_SPAN_RESERVED_WORDS 3u
#define DS41F_VISION_WIDE_ROWS \
	128u /* ds41f_vision_wide.cu's block: rows, and columns or keys */
#define DS41F_VISION_WIDE_INPUTS \
	64u /* a stage's of its product; a head's channels */
#define DS41F_VISION_WIDE_TILE_BYTES                       \
	(DS41F_VISION_WIDE_ROWS * DS41F_VISION_WIDE_INPUTS * \
	 DS41F_VISION_BFLOAT16_BYTES)
#define DS41F_VISION_WIDE_STAGE_TILES \
	4u /* a launch's shared memory: two stages of two tiles, */
#define DS41F_VISION_WIDE_ATTENTION_TILES \
	5u /* and an attention's queries */
#define DS41F_MODULE_VISION "ds41f_vision"
#define DS41F_MODULE_VISION_WIDE "ds41f_vision_wide"

enum ds41f_vision_operation {
	DS41F_VISION_LINEAR,
	DS41F_VISION_RMS,
	DS41F_VISION_ROPE,
	DS41F_VISION_ATTENTION,
	DS41F_VISION_ADD,
	DS41F_VISION_SILU,
	DS41F_VISION_UNFOLD,
	DS41F_VISION_GELU,
	DS41F_VISION_MERGE,
	DS41F_VISION_STEP_MERGE,
	DS41F_VISION_LINEAR_WIDE, /* LINEAR and ATTENTION by 128 rows a block */
	DS41F_VISION_ATTENTION_WIDE,
	DS41F_VISION_OPERATIONS
};

/* A resident image: its prompt positions token_begin onward, its embeddings at the session's rows embedding_row onward
 * (both below 2^16: DS41F_VISION_MAXIMUM_TOKENS and DS41F_VISION_SESSION_ROWS) */
struct ds41f_vision_span {
	uint32_t token_begin;
	uint16_t token_count;
	uint16_t embedding_row;
};

/* One entry per engine slot, at SESSION_METADATA_BYTES stride; unused bytes stay zero. The resident images in prompt
 * order, a window over the request's (step_images.c). */
struct ds41f_vision_session {
	uint32_t image_count;
	uint32_t reserved_zero[DS41F_VISION_SPAN_RESERVED_WORDS];
	struct ds41f_vision_span spans[DS41F_VISION_MAXIMUM_SPANS];
};

struct ds41f_vision_arguments {
	uint64_t source_offset;
	uint64_t weights_offset;
	uint64_t bias_offset;
	uint64_t destination_offset;
	uint64_t auxiliary_offset;
	uint32_t rows;
	uint32_t input_width;
	uint32_t output_width;
	uint32_t grid_height; /* STEP_MERGE: a session's embedding rows */
	uint32_t grid_width;
	uint32_t heads;
	uint32_t flags;
	uint32_t copies;
	float theta;
	float epsilon;
};

#ifdef __cplusplus
static_assert(sizeof(struct ds41f_vision_arguments) ==
		      DS41F_VISION_ARGUMENT_BYTES,
	      "vision record");
static_assert(sizeof(struct ds41f_vision_session) ==
			      DS41F_VISION_SESSION_METADATA_BYTES &&
		      DS41F_VISION_SESSION_ROWS ==
			      DS41F_VISION_SESSION_IMAGES *
				      DS41F_VISION_MAXIMUM_TOKENS &&
		      DS41F_VISION_SESSION_ROWS <= UINT16_MAX + 1u &&
		      DS41F_VISION_MAXIMUM_TOKENS <= UINT16_MAX,
	      "a session's record is full and its spans' rows fit 16 bits");
#else
_Static_assert(sizeof(struct ds41f_vision_arguments) ==
		       DS41F_VISION_ARGUMENT_BYTES,
	       "vision record");
_Static_assert(sizeof(struct ds41f_vision_session) ==
			       DS41F_VISION_SESSION_METADATA_BYTES &&
		       DS41F_VISION_SESSION_ROWS ==
			       DS41F_VISION_SESSION_IMAGES *
				       DS41F_VISION_MAXIMUM_TOKENS &&
		       DS41F_VISION_SESSION_ROWS <= UINT16_MAX + 1u &&
		       DS41F_VISION_MAXIMUM_TOKENS <= UINT16_MAX,
	       "a session's record is full and its spans' rows fit 16 bits");
#endif

#endif
