# SPDX-License-Identifier: AGPL-3.0-or-later
# source/engine/formats/fitq/: the host's decoders of FITQ 1.0 and FITQ 2.0 (the cards' kernels are tested against
# them) and the reader of a FITQ 2.0 folder.
# What the layout cannot say: the modules its files may include, and its kernels' build classes, required traps
# and register-checked instances, which the root Makefile gathers.
engine/formats/fitq_REQUIRES := common engine/formats/weights engine/formats/pack engine/formats/snapshot
