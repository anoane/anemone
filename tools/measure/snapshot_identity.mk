# SPDX-License-Identifier: AGPL-3.0-or-later
# The snapshot identity tool (tools/measure/snapshot_identity.c), built with the release flags:
# make -f tools/measure/snapshot_identity.mk
include Makefile
.DEFAULT_GOAL := snapshot_identity
.PHONY: snapshot_identity
snapshot_identity: build/release/snapshot_identity
build/release/snapshot_identity: build/release/tools/measure/snapshot_identity.o $(ENGINE_OBJECTS_release)
	$(CC) $(COMMON_FLAGS) $(COMPILE_release) $(LINK_release) $^ $(LIBRARIES) -o $@
