/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* kernel_expert_relaxed_packed.cu: kernel_expert_relaxed.cu's kernels for experts whose scale codes a card keeps in 4
 * bits (EXPERT_SCALE_NIBBLES, expert_scale_form.h), the same functions in a module of their own. */
#define LINEAR_SCALE_FORM 1
#include "kernel_expert_relaxed.cu"
