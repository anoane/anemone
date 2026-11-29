/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * request_front_end_model.c: the measured model's part of request_front_end.c beside it, DeepSeek-V4.1-Flash's
 * pre-tokenizer list (a program's model_list.c writes the engine's) and the prompt format its requests are read
 * with, so that the bench's own unit names no model (Main's ruling T8).
 */
#include "engine/input/tokenizer/tokenizer.h"
#include "models/deepseek_v41_flash/prompt/ds41f_chat_template.h"

const struct pretokenizer *const pretokenizer_list[] = {
	&ds41f_pretokenizer_kind_0
};
const uint32_t pretokenizer_count = 1u;
/* the prompt format request_front_end.c's requests are read with */
const struct model_prompt_format *const request_front_end_prompt_format =
	&ds41f_prompt_format_v41_1017;
