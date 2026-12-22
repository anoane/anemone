/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_tp_layer_scales.h: the one suh of a FITQ layer (--fitq_layer_input_scales=1).
 * Every routed gate and up matrix of the published maps' FITQ layers holds the same suh, 10,240 bytes in each of a
 * layer's 768. A TP4 card then keeps a layer's once, last in its expert 0's gate matrix, and the 767 others leave
 * theirs out (exl3_storage.h, enum exl3_input_scales): 7.5 MiB a layer a card. The plan needs to know which layers do
 * before it sizes a card, so it reads a few of a layer's suh from the pack and compares them; the load compares every
 * matrix's with those bytes and refuses one that differs. The kernels read the same values either way: the same bits.
 */
#ifndef DS41F_TP_LAYER_SCALES_H
#define DS41F_TP_LAYER_SCALES_H

#include <stdint.h>

#include "common/status.h"
#include "engine/formats/pack/pack.h"
#include "engine/storage/storage_seam.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "ds41f_tp_layer.h"
#include "ds41f_tp_plan_internal.h"

struct ds41f_tp_layer_scales {
	uint64_t layers; /* a bit a layer: its suh read here all match, and rows holds them */
	uint16_t rows[DS41F_LAYERS][DS41F_HIDDEN]; /* FP16 */
};

/* The pack's, read once a process (a fit makes many plans) and valid until it ends, each suh from the first weight copy
 * that reads it (a layer with one that no copy reads, or one of zeros, counts as not shared); *scales_out is NULL where
 * storage or reader is NULL: every matrix then keeps its own. */
MUST_CHECK result_status
ds41f_tp_layer_scales_of(const struct pack_record *pack,
			 const struct storage_operations_record *storage,
			 const struct storage_reader *reader,
			 const struct ds41f_tp_layer_scales **scales_out);

/* A routed FITQ matrix's pending shard in a card's order, the row scales and svh ahead of its suh (keeps_scales) or
 * alone; layer_scales: the layer's one gate and up suh, which its own must equal, or NULL */
MUST_CHECK result_status
ds41f_tp_scales_placed(struct ds41f_tp2_pending_tensor *pending,
		       const uint16_t *layer_scales, bool keeps_scales);

#endif
