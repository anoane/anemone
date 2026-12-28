/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* kernel_fitq2_dense_fast.cu: the fast products of a dense FITQ 2.0 matrix (kernel_fitq2_dense_fast.cuh), a kernel a
 * code and a run's rows, and a code's gate and up in one (kernel_fitq2_dense_local.cuh); a code below fq2 has no run of
 * 8, none of 64 and no pair. Both classes of card have kernels of their own for whole runs of the others: the PRO these
 * products with fixed numbers, the CMP kernel_fitq2_dense_whole.cuh's. */
#include "engine/library/fitq2/kernel_fitq2_dense_local.cuh"
#include "engine/library/fitq2/kernel_fitq2_dense_whole.cuh"

/* the blocks a multiprocessor's registers are shared among: a run's of one group, of two, of more */
#define SHORT_RESIDENT 4
#define PAIR_RESIDENT 3
#define TALL_RESIDENT 2
#define DENSE_LOW_KERNELS(name, code)                               \
	DENSE_FAST_KERNEL(name, code, rows_16, FITQ2_DENSE_ROWS_16, \
			  PAIR_RESIDENT, false)                     \
	DENSE_FAST_KERNEL(name, code, rows_32, FITQ2_DENSE_ROWS_32, \
			  TALL_RESIDENT, false)
#define DENSE_HIGH_KERNELS(name, code)                              \
	DENSE_FAST_KERNEL(name, code, rows_8, FITQ2_DENSE_ROWS_8,   \
			  SHORT_RESIDENT, false)                    \
	DENSE_LOW_KERNELS(name, code)                               \
	DENSE_FAST_KERNEL(name, code, rows_64, FITQ2_DENSE_ROWS_64, \
			  TALL_RESIDENT, false)
FITQ2_DENSE_LOW_CODES(DENSE_LOW_KERNELS)
FITQ2_DENSE_HIGH_CODES(DENSE_HIGH_KERNELS)
FITQ2_DENSE_HIGH_CODES(DENSE_PAIR_KERNEL)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == FITQ2_PRO_ARCHITECTURE
#define FULL_RESIDENT 3
#define DENSE_FULL_KERNELS(name, code)                                   \
	DENSE_FAST_KERNEL(name, code, full_rows_32, FITQ2_DENSE_ROWS_32, \
			  FULL_RESIDENT, true)                           \
	DENSE_FAST_KERNEL(name, code, full_rows_64, FITQ2_DENSE_ROWS_64, \
			  TALL_RESIDENT, true)
FITQ2_DENSE_HIGH_CODES(DENSE_FULL_KERNELS)
#else
#define DENSE_FULL_KERNEL(name, code) \
	DENSE_WHOLE_KERNEL(name, code, full_rows_64, TALL_RESIDENT, false)
#define DENSE_SORTED_KERNEL(name, code) \
	DENSE_WHOLE_KERNEL(name, code, sorted_rows_64, TALL_RESIDENT, true)
FITQ2_DENSE_HIGH_CODES(DENSE_FULL_KERNEL)
FITQ2_DENSE_WIDE_CODES(DENSE_SORTED_KERNEL)
#endif
