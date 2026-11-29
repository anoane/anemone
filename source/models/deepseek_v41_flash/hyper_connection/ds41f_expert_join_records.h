/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_expert_join_records.h: the expert joins' launch records, names and sizes. C11 and CUDA.
 */
#ifndef DS41F_EXPERT_JOIN_RECORDS_H
#define DS41F_EXPERT_JOIN_RECORDS_H

#include <stdint.h>

#include "common/record_layout.h"
#include "engine/library/product_records.h"
#include "engine/program/step_records.h"

#define DS41F_EXPERT_JOIN_VALUES \
	8u /* values of a row a thread of a join takes: one 16-byte load */
#define DS41F_EXPERT_JOIN_NO_ROW_SUMS \
	UINT64_MAX /* in place of row_sums_offset: the sums are not stored */
#define DS41F_KERNEL_EXPERT_SHARED_JOIN_STEM "expert_shared_join_"
#define DS41F_KERNEL_EXPERT_JOIN "expert_join"
#define DS41F_EXPERT_JOIN_ARGUMENT_BYTES 56u
/* the shared join's module (ds41f_shared_join.cu) and its native form, as the trunk's */
#define DS41F_MODULE_SHARED_JOIN "ds41f_shared_join"
#define DS41F_MODULE_SHARED_JOIN_NATIVE "ds41f_shared_join_native"
#define DS41F_EXPERT_SHARED_JOIN_ARGUMENT_BYTES 96u

struct ds41f_expert_join_arguments {
	uint64_t pair_output_offset;
	uint64_t shared_output_offset;
	uint64_t streams_offset; /* read and written */
	uint64_t post_offset;
	uint64_t comb_offset;
	uint64_t row_sums_offset; /* written, or DS41F_EXPERT_JOIN_NO_ROW_SUMS */
	uint32_t pairs_per_row;
	uint32_t reserved_zero;
};

struct ds41f_expert_shared_join_arguments {
	uint64_t weights_offset; /* the shared expert's down */
	uint64_t codes_offset; /* its quantized input: as trunk_linear_quantized_arguments */
	uint64_t exponents_offset;
	uint64_t operands_offset;
	uint64_t output_offset; /* written: the shared expert's output */
	uint64_t pair_output_offset; /* the join's, as ds41f_expert_join_arguments */
	uint64_t streams_offset;
	uint64_t post_offset;
	uint64_t comb_offset;
	uint64_t row_sums_offset;
	uint32_t input_size;
	uint32_t row_count;
	uint32_t pairs_per_row;
	uint32_t reserved_zero;
};
RECORD_HAS(ds41f_expert_join_arguments, DS41F_EXPERT_JOIN_ARGUMENT_BYTES);
RECORD_HAS(ds41f_expert_shared_join_arguments,
	   DS41F_EXPERT_SHARED_JOIN_ARGUMENT_BYTES);
RECORD_HOLDS(LINEAR_OUTPUTS_PER_TILE % DS41F_EXPERT_JOIN_VALUES == 0 &&
	     LINEAR_OUTPUTS_PER_TILE / DS41F_EXPERT_JOIN_VALUES *
			     LINEAR_MAXIMUM_ROWS <=
		     LINEAR_THREADS_PER_WARP);

#endif
