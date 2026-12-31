# SPDX-License-Identifier: AGPL-3.0-or-later
# Run from engine/: make -j48 -f tools/measure/request_front_end.mk request_front_end > build.log 2>&1
# This inherits the engine's exact release flags, without building or linking any CUDA code.
include Makefile

.DEFAULT_GOAL := request_front_end
.PHONY: request_front_end
REQUEST_FRONT_END_SOURCES := tools/models/deepseek_v41_flash/measure/request_front_end.c source/engine/input/tokenizer/tokenizer.c \
                             source/common/json.c source/models/deepseek_v41_flash/prompt/ds41f_chat_template.c \
                             source/models/deepseek_v41_flash/prompt/ds41f_prompt_format.c \
                             source/models/deepseek_v41_flash/prompt/ds41f_pretokenizer.c \
                             source/models/deepseek_v41_flash/prompt/ds41f_tool_calls.c \
                             source/engine/server/api/chat_completions.c source/engine/server/api/model_names.c \
                             source/engine/input/image/request_images.c \
                             source/engine/input/image/image_fetch.c source/engine/runtime/constraint/json_schema.c \
                             source/engine/runtime/constraint/json_walk.c \
                             source/common/status.c source/common/hooks.c source/common/byte_buffer.c source/common/utf8.c \
                             tools/models/deepseek_v41_flash/measure/request_front_end_model.c
REQUEST_FRONT_END_OBJECTS := $(patsubst %.c,build/release/%.o,$(REQUEST_FRONT_END_SOURCES))
-include $(REQUEST_FRONT_END_OBJECTS:.o=.d)

request_front_end: build/release/request_front_end
build/release/request_front_end: $(REQUEST_FRONT_END_OBJECTS) tools/measure/request_front_end.mk
	$(CC) $(COMMON_FLAGS) $(COMPILE_release) $(LINK_release) $(REQUEST_FRONT_END_OBJECTS) -lm -o $@
