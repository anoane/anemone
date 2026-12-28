# SPDX-License-Identifier: AGPL-3.0-or-later
# source/engine/storage/io/: O_DIRECT and io_uring reads, flights, batches, bounds, devices, the EXL3 map reader.
# What the layout cannot say: the modules its files may include, and its kernels' build classes, required traps
# and register-checked instances, which the root Makefile gathers.
engine/storage/io_REQUIRES := common engine/storage engine/formats/weights engine/formats/digest engine/formats/pack \
    engine/formats/snapshot engine/formats/exl3 engine/formats/fitq engine/backend
