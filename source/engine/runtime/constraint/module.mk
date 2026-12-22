# SPDX-License-Identifier: AGPL-3.0-or-later
# source/engine/runtime/constraint/: the answers a request constrains (JSON, a JSON schema), checked byte by byte.
# What the layout cannot say: the modules its files may include, and its kernels' build classes, required traps
# and register-checked instances, which the root Makefile gathers.
engine/runtime/constraint_REQUIRES := common engine/formats/digest engine/library/sampling models
