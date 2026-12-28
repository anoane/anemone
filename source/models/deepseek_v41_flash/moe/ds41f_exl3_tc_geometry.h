/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_exl3_tc_geometry.h: the model's instance of the EXL3 tensor-core MoE, host and device: the numbers its decode
 * form (ds41f_exl3_tc.cu) and its prefill form (ds41f_exl3_tcp.cu) are built for, its rotation of the routed experts'
 * chunks over the TP4 ranks (--exl3_expert_rotation) with the widths each record's experts take, and the
 * initialiser of its struct exl3_moe_geometry (exl3_tc.h) for the library's prepares and the descriptor's check. C11.
 */
#ifndef DS41F_EXL3_TC_GEOMETRY_H
#define DS41F_EXL3_TC_GEOMETRY_H

#include <stdbool.h>
#include <stdint.h>

#include "engine/library/exl3/exl3_tc_records.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"

#define DS41F_MODULE_EXL3_TC "ds41f_exl3_tc"
#define DS41F_MODULE_EXL3_TC_KEEP \
	"ds41f_exl3_tc_keep" /* the operands' EXL3_TC_KEEP_PAIRS twins */
#define DS41F_MODULE_EXL3_TCP "ds41f_exl3_tcp"
/* the operands at EXL3_FITQ_WIDE_ROTATION (FITQ's rot_in 1024) of the two forms */
#define DS41F_MODULE_EXL3_TC_WIDE "ds41f_exl3_tc_h1024"
#define DS41F_MODULE_EXL3_TCP_WIDE "ds41f_exl3_tcp_h1024"
#define DS41F_EXL3_TC_HIDDEN DS41F_HIDDEN
#define DS41F_EXL3_TC_PAIRS_PER_ROW DS41F_EXPERTS_PER_ROW
#define DS41F_EXL3_TC_MOST_PAIRS \
	2688u /* routed pairs of one call (a 448-row tail program's) */
#define DS41F_EXL3_TCP_EXPERTS DS41F_EXPERTS
#define DS41F_EXL3_TCP_ROUTE_EXPERTS \
	((uint64_t)2u *              \
	 DS41F_EXL3_TCP_EXPERTS) /* the route's: an expert a half (half_rows) */

/* --exl3_expert_rotation (default 0): the routed experts' 2,304 columns cut in the chunks 512, 640, 512 and 640 (the
 * 128-column split of exl3_format.h, chunk c rank c's without rotation), rotated per expert e of target layer L:
 *   1 (Morrow's rotation, a5693f7): rank r holds chunk (r + L + e) % 4, so every rank holds the 640-column chunk of
 *     half of a layer's experts; every rank's experts grow to 576 columns on average (rank 0, which also holds the
 *     head, the embedding and the draft, then needs ~5 GB more);
 *   2 (three-way): rank 0 keeps chunk 0 (512 columns), rank r of 1-3 holds chunk 1 + (r - 1 + L + e) % 3, so ranks 1-3
 *     hold the 640-column chunk of two thirds of the experts (597 columns on average, against 640 and 512).
 *   3 (three-way by layer): mode 2 without the expert: rank 0 keeps chunk 0, rank r of 1-3 holds chunk
 *     1 + (r - 1 + L) % 3 of every expert of target layer L, whatever the layer's format, so the ranks' weights balance
 *     over the layers as mode 2's do and a layer's experts keep one width on a rank: no mixed records, no width groups.
 * A record's rotation then names its narrow experts (expert e intermediate - 128 wide): 1 or 2 where (e + rotation)
 * is even, 3 to 5 where (e + rotation) % 3 is 0 (ds41f_exl3_tc_rotation_of). Its workspace and operand rows keep the
 * 640 layout; each routed chunk's product is bitwise the base kernels' at its width, the rank's partial groups other
 * chunks (another order of the TP sum). */
/* A pipeline stage's whole experts (PP5_A4NX: no TP slice): the full intermediate, and its down products' K steps a
 * slice of the short forms' two slices and of the long forms' one, literals for the kernels' names
 * (kernel_exl3_tc_moe.cuh, kernel_exl3_tcp_moe.cuh: EXL3_TC_MOE_FULL_SLICE) */
#define DS41F_EXL3_TC_FULL_SLICE 2304
#define DS41F_EXL3_TC_FULL_SHORT_STEPS 72
#define DS41F_EXL3_TC_FULL_LONG_STEPS 144
#define DS41F_EXL3_TC_NARROWER 128u
#define DS41F_EXL3_TC_MIXED_WIDTH 640u
#define DS41F_EXL3_TC_ROTATION_FOUR_WAY 1u
#define DS41F_EXL3_TC_ROTATION_THREE_WAY 2u
#define DS41F_EXL3_TC_ROTATION_LAYERS 3u
#define DS41F_EXL3_TC_ROTATION_LAYERS_FOUR_WAY 4u
#define DS41F_EXL3_TC_THREE_WAY_FIRST \
	3u /* a record's three-way rotation values: 3, 4, 5 */
#define DS41F_EXL3_TC_THREE_WAY_RANKS 3u
#define DS41F_EXL3_TC_FOUR_WAY_RANKS 4u
/* a four-way record's rotation: its odd experts narrow, or its even ones */
#define DS41F_EXL3_TC_FOUR_WAY_ODD_NARROW 1u
#define DS41F_EXL3_TC_FOUR_WAY_EVEN_NARROW 2u
#define DS41F_EXL3_TC_MOST_ROTATION                                      \
	(DS41F_EXL3_TC_THREE_WAY_FIRST + DS41F_EXL3_TC_THREE_WAY_RANKS - \
	 1u) /* a record's: 0 to 5 */
EXL3_TC_LAYOUT static inline uint32_t
ds41f_exl3_tc_width(uint32_t intermediate, uint32_t rotation, uint32_t expert)
{
	const bool narrow =
		rotation == 0u ?
			false :
		rotation < DS41F_EXL3_TC_THREE_WAY_FIRST ?
			((expert + rotation) & 1u) == 0u :
			(expert + rotation) % DS41F_EXL3_TC_THREE_WAY_RANKS ==
				0u;
	return narrow ? intermediate - DS41F_EXL3_TC_NARROWER : intermediate;
}
/* The chunk of expert `expert` rank `rank` holds in target layer `layer` under rotation `mode` (the rank's own
 * without), and the rotation of the rank's records in that layer (0: every expert its chunk's width). */
EXL3_TC_LAYOUT static inline uint32_t ds41f_exl3_tc_chunk_of(uint32_t mode,
							     uint32_t rank,
							     uint32_t layer,
							     uint32_t expert)
{
	return mode == DS41F_EXL3_TC_ROTATION_FOUR_WAY ?
		       (rank + layer + expert) % DS41F_EXL3_TC_FOUR_WAY_RANKS :
	       mode == DS41F_EXL3_TC_ROTATION_THREE_WAY && rank != 0u ?
		       1u + (rank - 1u + layer + expert) %
				       DS41F_EXL3_TC_THREE_WAY_RANKS :
		       rank;
}
EXL3_TC_LAYOUT static inline uint32_t
ds41f_exl3_tc_rotation_of(uint32_t mode, uint32_t rank, uint32_t layer)
{
	/* four-way: narrow (an even chunk) where (rank + layer + expert) is even; three-way, ranks 1-3: narrow (chunk
	 * 2) where (rank - 1 + layer + expert) % 3 is 1, i.e. (expert + rank + layer + 1) % 3 is 0 */
	return mode == DS41F_EXL3_TC_ROTATION_FOUR_WAY ?
		       (((rank + layer) & 1u) != 0u ?
				DS41F_EXL3_TC_FOUR_WAY_ODD_NARROW :
				DS41F_EXL3_TC_FOUR_WAY_EVEN_NARROW) :
	       mode == DS41F_EXL3_TC_ROTATION_THREE_WAY && rank != 0u ?
		       DS41F_EXL3_TC_THREE_WAY_FIRST +
			       (rank + layer + 1u) %
				       DS41F_EXL3_TC_THREE_WAY_RANKS :
		       0u;
}
/* A rotation by layer (3 three-way, 4 four-way): every expert of a layer at one chunk of the rank, no record rotated */
EXL3_TC_LAYOUT static inline bool ds41f_exl3_tc_is_by_layer(uint32_t mode)
{
	return mode == DS41F_EXL3_TC_ROTATION_LAYERS ||
	       mode == DS41F_EXL3_TC_ROTATION_LAYERS_FOUR_WAY;
}
/* The one source of --exl3_expert_rotation's layers (the loader's chunk_rank, the builder's calls, the lane stream's
 * repack, the shared suh rows): a layer it rotates is an EXL3 target layer (bits its EXL3 bits, 0 for an
 * original-format layer; the draft's layers are not targets) on four ranks; the rotation of a rank's records in it
 * (0: a layer it leaves, the three-way rotation's rank 0); a rotated FITQ layer, whose forms the rotated records
 * refuse (exl3_tc.c), takes two width groups */
EXL3_TC_LAYOUT static inline bool
ds41f_exl3_tc_layer_rotated(uint32_t mode, uint32_t rank_count, uint32_t layer,
			    uint32_t bits)
{
	return mode != 0u && !ds41f_exl3_tc_is_by_layer(mode) &&
	       rank_count == DS41F_EXL3_TC_FOUR_WAY_RANKS &&
	       layer < DS41F_LAYERS && bits != 0u;
}
EXL3_TC_LAYOUT static inline uint32_t
ds41f_exl3_tc_layer_rotation(uint32_t mode, uint32_t rank, uint32_t rank_count,
			     uint32_t layer, uint32_t bits)
{
	return ds41f_exl3_tc_layer_rotated(mode, rank_count, layer, bits) ?
		       ds41f_exl3_tc_rotation_of(mode, rank, layer) :
		       0u;
}
/* chunk c's columns: 512 for an even c, 640 for an odd one */
EXL3_TC_LAYOUT static inline uint32_t ds41f_exl3_tc_chunk_width(uint32_t chunk)
{
	return (chunk & 1u) != 0u ?
		       DS41F_EXL3_TC_MIXED_WIDTH :
		       DS41F_EXL3_TC_MIXED_WIDTH - DS41F_EXL3_TC_NARROWER;
}
/* The chunk a routed expert of `layer` takes on rank `rank` of four under rotation `mode` (the loader's chunk_rank in
 * ds41f_tp_stage_plan.c; every width a consumer derives comes from it): a rotated layer's (ds41f_exl3_tc_layer_rotated)
 * ds41f_exl3_tc_chunk_of; under the four-way rotation with the draft's layers on every rank (draft_layers,
 * ds41f_tp_stage.h), an odd layer the rotation leaves (an original-format target layer, a draft layer: 9, 25, 29 and
 * 41 on v3) its rank pair's other chunk (rank ^ 1), so those layers' 640-column chunks alternate between the narrow
 * and the wide rank of a pair (the alternation); under the three-way rotation by layer every target layer's one chunk
 * of the rank; the rank's own otherwise. Without draft_layers rank 0 also holds the
 * whole draft, and the three-way rotation keeps rank 0 at its 512 columns: no alternation. The four-way rotation by
 * layer moves every rank's one chunk with the layer, the draft's layers too where every rank holds them: each rank is
 * narrow in half of the layers, so the ranks' weights are level with draft_layers. */
EXL3_TC_LAYOUT static inline uint32_t
ds41f_exl3_tc_expert_chunk(uint32_t mode, bool draft_layers, uint32_t rank,
			   uint32_t layer, bool rotated_layer, uint32_t expert)
{
	return mode != 0u && rotated_layer ?
		       ds41f_exl3_tc_chunk_of(mode, rank, layer, expert) :
	       mode == DS41F_EXL3_TC_ROTATION_LAYERS && rank != 0u &&
			       layer < DS41F_LAYERS ?
		       ds41f_exl3_tc_chunk_of(DS41F_EXL3_TC_ROTATION_THREE_WAY,
					      rank, layer, 0u) :
	       mode == DS41F_EXL3_TC_ROTATION_LAYERS_FOUR_WAY &&
			       (layer < DS41F_LAYERS || draft_layers) ?
		       ds41f_exl3_tc_chunk_of(DS41F_EXL3_TC_ROTATION_FOUR_WAY,
					      rank, layer, 0u) :
	       mode == DS41F_EXL3_TC_ROTATION_FOUR_WAY && draft_layers &&
			       (layer & 1u) != 0u ?
		       rank ^ 1u :
		       rank;
}
/* A width-grouped layer's two groups (moe_groups_records.h): set bits the narrow experts of records at `rotation`
 * (ds41f_exl3_tc_width), the second group at 512 columns, the clear bits the first at 640; each group a call of its
 * own without rotation */
#define DS41F_EXL3_TC_GROUP_WIDE 0u
#define DS41F_EXL3_TC_GROUP_NARROW 1u
#define DS41F_EXL3_TC_MASK_WORD_BITS 64u /* a group mask's word */
static inline void ds41f_exl3_tc_narrow_mask(uint32_t rotation,
					     uint32_t experts, uint64_t *mask,
					     uint32_t words)
{
	for (uint32_t word = 0; word < words; word++)
		mask[word] = 0;
	for (uint32_t expert = 0;
	     expert < experts && expert / DS41F_EXL3_TC_MASK_WORD_BITS < words;
	     expert++)
		if (ds41f_exl3_tc_width(DS41F_EXL3_TC_MIXED_WIDTH, rotation,
					expert) != DS41F_EXL3_TC_MIXED_WIDTH)
			mask[expert / DS41F_EXL3_TC_MASK_WORD_BITS] |=
				(uint64_t)1u
				<< (expert % DS41F_EXL3_TC_MASK_WORD_BITS);
}
static inline uint32_t ds41f_exl3_tc_group_width(uint32_t group)
{
	return group == DS41F_EXL3_TC_GROUP_WIDE ?
		       DS41F_EXL3_TC_MIXED_WIDTH :
		       DS41F_EXL3_TC_MIXED_WIDTH - DS41F_EXL3_TC_NARROWER;
}

/* the initialiser of the model's struct exl3_moe_geometry (exl3_tc.h): its modules, the numbers above, the
 * mixed forms' widths, and the cone's layers (a row's cone from the first decoder layer) */
#define DS41F_EXL3_MOE_GEOMETRY                                               \
	{ .tc_module = DS41F_MODULE_EXL3_TC,                                  \
	  .tc_keep_module = DS41F_MODULE_EXL3_TC_KEEP,                        \
	  .tcp_module = DS41F_MODULE_EXL3_TCP,                                \
	  .tc_wide_module = DS41F_MODULE_EXL3_TC_WIDE,                        \
	  .tcp_wide_module = DS41F_MODULE_EXL3_TCP_WIDE,                      \
	  .hidden = DS41F_EXL3_TC_HIDDEN,                                     \
	  .routes_per_row = DS41F_EXL3_TC_PAIRS_PER_ROW,                      \
	  .most_pairs = DS41F_EXL3_TC_MOST_PAIRS,                             \
	  .experts = DS41F_EXL3_TCP_EXPERTS,                                  \
	  .route_experts = DS41F_EXL3_TCP_ROUTE_EXPERTS,                      \
	  .wide_slice = DS41F_EXL3_TC_MIXED_WIDTH,                            \
	  .narrow_slice = DS41F_EXL3_TC_MIXED_WIDTH - DS41F_EXL3_TC_NARROWER, \
	  .full_slice = DS41F_EXL3_TC_FULL_SLICE,                             \
	  .most_rotation = DS41F_EXL3_TC_MOST_ROTATION,                       \
	  .cone_first_layer = DS41F_DECODER_FIRST_LAYER,                      \
	  .layers = DS41F_LAYERS }

#endif
