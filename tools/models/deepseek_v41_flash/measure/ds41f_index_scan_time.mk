# SPDX-License-Identifier: AGPL-3.0-or-later
# ds41f_index_scan_time.mk: the index scan's kernel-time probe (ds41f_index_scan_time.c), linked with the engine's
# release objects (its kernel modules embedded) and the tests' support objects (the card fixture):
#   make -f tools/models/deepseek_v41_flash/measure/ds41f_index_scan_time.mk
include Makefile
.DEFAULT_GOAL := ds41f_index_scan_time
.PHONY: ds41f_index_scan_time
INDEX_SCAN_TIME_OBJECT := build/release/tools/models/deepseek_v41_flash/measure/ds41f_index_scan_time.o
ds41f_index_scan_time: build/release/ds41f_index_scan_time
$(INDEX_SCAN_TIME_OBJECT): private UNIT_FLAGS += $(TEST_INCLUDE_FLAGS)
build/release/ds41f_index_scan_time: $(INDEX_SCAN_TIME_OBJECT) $(ENGINE_OBJECTS_release) \
    $(TEST_SUPPORT_OBJECTS_release)
	$(CC) $(COMMON_FLAGS) $(COMPILE_release) $(LINK_release) $^ $(LIBRARIES) -o $@
