/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * product_records.h: the tile and operand constants every product kernel and its launch share (kernel_mma_common.cuh
 * reads them).
 */
#ifndef PRODUCT_RECORDS_H
#define PRODUCT_RECORDS_H

#include <stdint.h>

#define LINEAR_OUTPUTS_PER_TILE \
	16u /* the outputs one block of a product owns */
#define LINEAR_VALUES_PER_BLOCK \
	32u /* values of a vector that share one scale exponent */
#define LINEAR_VALUES_PER_LOAD \
	64u /* what a width is a multiple of; the unit of a slice */
#define LINEAR_THREADS_PER_WARP 32u
#define LINEAR_MAXIMUM_SLICES \
	16u /* gate with up is then a block of 1,024 threads */
#define EXPERT_GATE_UP_MATRICES \
	2u /* gate and up share a block: its block[0] is this times 32 S */
#define LINEAR_SHARED_BYTES_PER_THREAD \
	64u /* of a product: its dynamic shared memory is block[0] times it */
#define LINEAR_BFLOAT16_BYTES 2u /* of a value */
#define ACTIVATION_EXPONENT_SMALLEST_VALUE \
	105u /* 2^-22: what the floor of 1e-4 gives */
#define ACTIVATION_CARRIED_EXPONENT_LARGEST \
	146u /* largest magnitude 448 * 2^19: operands of 1.75 * 2^127 */

#endif
