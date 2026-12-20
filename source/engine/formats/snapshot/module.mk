# SPDX-License-Identifier: AGPL-3.0-or-later
# source/engine/formats/snapshot/: an unmodified safetensors folder read as the pack it would convert to.
# What the layout cannot say: the modules its files may include, and its kernels' build classes, required traps
# and register-checked instances, which the root Makefile gathers.
engine/formats/snapshot_REQUIRES := common engine/formats/weights engine/formats/digest engine/formats/pack \
    engine/storage engine/program
