# SPDX-License-Identifier: AGPL-3.0-or-later
# source/engine/library/fitq2/: a FITQ 2.0 layer's routed experts and its dense matrices.
# What the layout cannot say: the modules its files may include. The experts' kernels' bodies (kernel_fitq2_moe.cuh, the
# plain launches; kernel_fitq2_rows.cuh and kernel_fitq2_pro.cuh, a step's fast ones; kernel_fitq2_wide_step.cuh, a wide
# step's; kernel_fitq2_chunk.cuh, a chunk's) are built by a model's units.
engine/library/fitq2_REQUIRES := common engine/backend engine/program engine/formats/weights engine/formats/fitq \
    engine/library engine/library/block_scaled_linear engine/library/moe
