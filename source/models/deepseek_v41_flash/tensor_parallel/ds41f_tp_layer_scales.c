/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_tp_layer_scales.c: which FITQ layers hold one suh, read at the plan (ds41f_tp_layer_scales.h). */
#include "ds41f_tp_layer_scales.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/hooks.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/exl3/exl3_tc_choices.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"
#include "models/deepseek_v41_flash/tensors/ds41f_tensors.h"

#define SCALES_BYTES ((uint64_t)DS41F_HIDDEN * EXL3_HALF_BYTES)
#define SAMPLED_EXPERTS 4u /* a layer's first and last and two between */

/* The place of a gate or up matrix's suh in the pack's file; false for a layer whose suh does not lie last on a card */
static bool scales_place(const struct pack_record *pack, uint32_t layer,
			 uint32_t expert, uint32_t matrix, uint64_t *place_out)
{
	char prefix[DS41F_LAYER_PREFIX_CAPACITY], name[DS41F_NAME_CAPACITY];
	ds41f_layer_prefix_of(layer, prefix);
	const int length = snprintf(name, sizeof(name), "%sffn.experts.%u.%s",
				    prefix, expert,
				    ds41f_expert_rules[matrix].name);
	const uint32_t found =
		length <= 0 || length >= DS41F_NAME_CAPACITY ?
			PACK_NOT_FOUND :
			pack_find_tensor(pack, name, (uint32_t)length);
	if (found == PACK_NOT_FOUND)
		return false;
	const struct pack_tensor *const tensor = &pack_tensors_of(pack)[found];
	/* only a suh that a card keeps last can be left out of the other matrices */
	const uint32_t codebook = exl3_codebook_of_format(
		(enum weight_format_code)tensor->weight_format);
	if (exl3_card_order_of(codebook, false).suh_last == 0 ||
	    tensor->dimension_count != DS41F_MATRIX_DIMENSIONS ||
	    tensor->dimensions[1] != DS41F_HIDDEN)
		return false;
	const uint64_t scales_at = exl3_stored_suh_offset(
		codebook, DS41F_HIDDEN, tensor->dimensions[0],
		tensor->bits_per_weight);
	if (scales_at > tensor->byte_count ||
	    SCALES_BYTES > tensor->byte_count - scales_at)
		return false;
	*place_out = pack_extents_of(pack)[tensor->extent_index].byte_offset +
		     tensor->byte_offset_in_extent + scales_at;
	return true;
}

/* A range of the weights from the first copy that reads it, as the load reads its extents; false where none does */
static bool range_read(const struct storage_operations_record *storage,
		       const struct storage_reader *reader, uint32_t copies,
		       uint64_t begin, unsigned char *window, uint64_t bytes)
{
	bool is_read = false;
	for (uint32_t copy = 0; copy < copies && !is_read; copy++)
		is_read = storage->reader_read(reader, copy, begin, window,
					       bytes) == STATUS_OK;
	return is_read;
}

/* Whether a layer's sampled suh are one, the first in row. A suh no copy reads decides nothing: the layer keeps every
 * matrix's own, and the load's checks judge the copies. Nor does one of zeros: no matrix has it, a copy with a hole in
 * it does, and the load then takes the layer from a sound copy. */
static bool layer_shared(const struct pack_record *pack,
			 const struct storage_operations_record *storage,
			 const struct storage_reader *reader, uint32_t copies,
			 uint32_t layer, uint64_t block, unsigned char *window,
			 uint16_t *row)
{
	for (uint32_t sample = 0;
	     sample < SAMPLED_EXPERTS * EXL3_TC_PROJECTIONS; sample++) {
		const uint32_t expert = sample / EXL3_TC_PROJECTIONS *
					(DS41F_EXPERTS - 1u) /
					(SAMPLED_EXPERTS - 1u);
		uint64_t place = 0;
		if (!scales_place(pack, layer, expert,
				  sample % EXL3_TC_PROJECTIONS == 0 ?
					  DS41F_TENSOR_GATE :
					  DS41F_TENSOR_UP,
				  &place))
			return false;
		const uint64_t begin = place / block * block,
			       end = (place + SCALES_BYTES + block - 1u) /
				     block * block;
		if (!range_read(storage, reader, copies, begin, window,
				end - begin))
			return false;
		const unsigned char *const read = window + (place - begin);
		if (read[0] == 0 &&
		    memcmp(read, read + 1, SCALES_BYTES - 1u) == 0)
			return false;
		if (sample == 0)
			memcpy(row, read, SCALES_BYTES);
		else if (memcmp(row, read, SCALES_BYTES) != 0)
			return false;
	}
	return true;
}

result_status
ds41f_tp_layer_scales_of(const struct pack_record *pack,
			 const struct storage_operations_record *storage,
			 const struct storage_reader *reader,
			 const struct ds41f_tp_layer_scales **scales_out)
{
	static struct ds41f_tp_layer_scales scales;
	static const struct pack_record *read_of; /* the pack scales is of */
	if (pack == NULL || scales_out == NULL)
		return STATUS_INVALID_ARGUMENT;
	*scales_out = NULL;
	if (storage == NULL || reader == NULL)
		return STATUS_OK;
	if (read_of == pack) {
		*scales_out = &scales;
		return STATUS_OK;
	}
	struct storage_description opened = { 0 };
	const result_status status = storage->reader_describe(reader, &opened);
	if (status != STATUS_OK)
		return status;
	const uint64_t block = opened.block_alignment_bytes > PACK_BLOCK_BYTES ?
				       opened.block_alignment_bytes :
				       PACK_BLOCK_BYTES;
	/* a suh's blocks, and the one more an unaligned suh reaches into */
	unsigned char *const window = aligned_alloc(
		(size_t)block,
		(size_t)((SCALES_BYTES + block - 1u) / block * block + block));
	if (window == NULL)
		return STATUS_OUT_OF_MEMORY;
	scales.layers = 0;
	for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++)
		scales.layers |= layer_shared(pack, storage, reader,
					      opened.copy_count, layer, block,
					      window, scales.rows[layer]) ?
					 DS41F_BIT(layer) :
					 0u;
	free(window);
	read_of = pack;
	*scales_out = &scales;
	return STATUS_OK;
}

result_status ds41f_tp_scales_placed(struct ds41f_tp2_pending_tensor *pending,
				     const uint16_t *layer_scales,
				     bool keeps_scales)
{
	if (pending->job.mode != TP_LOAD_SHARD)
		return STATUS_INVALID_ARGUMENT;
	struct tensor_shard_description placed = pending->job.shard.description;
	placed.input_scales = keeps_scales ? EXL3_INPUT_SCALES_LAST :
					     EXL3_INPUT_SCALES_LEFT_OUT;
	placed.layer_scales = layer_scales;
	const result_status status =
		tensor_shard_prepare(&placed, &pending->job.shard);
	pending->byte_count = pending->job.shard.shard_byte_count;
	return status;
}
