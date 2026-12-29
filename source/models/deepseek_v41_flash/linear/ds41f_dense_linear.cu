/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The model's dense products, module ds41f_dense_linear: kernel_dense_linear.cuh with the model's cone. */
#include "ds41f_linear_records.h"
#define DENSE_LINEAR_CONE_FIRST_LAYER DS41F_CONE_FIRST_LAYER
#include "engine/library/bf16_linear/kernel_dense_linear.cuh"

/* The products of the hidden rows in a decode step of 16 or 24 rows, and of 12 (--step_shell_kernels), on class 80
 * alone. */
#define DS41F_DENSE_HIDDEN_ARCHITECTURE 800
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == DS41F_DENSE_HIDDEN_ARCHITECTURE
#define DS41F_DENSE_HIDDEN_LAST_ROWS 4u /* of 12 */
DENSE_FIXED_FORM(dense_linear_bfloat16_hidden, DS41F_HIDDEN)
DENSE_FIXED_FORM_LAST(dense_linear_bfloat16_hidden_12, DS41F_HIDDEN,
		      DS41F_DENSE_HIDDEN_LAST_ROWS)
/* the router of a chunk's rows, or of a rank's share of them (DS41F_KERNEL_DENSE_ROUTER) */
extern "C" __global__
__launch_bounds__(DENSE_STAGED_THREADS_VALUE, 1) void dense_linear_staged_router(
	struct dense_linear_arguments arguments, unsigned char *arena)
{
	dense_linear_staged<DS41F_DENSE_ROUTER_OUTPUTS, DS41F_HIDDEN,
			    DS41F_EXPERTS>(arguments, arena);
}
#endif
