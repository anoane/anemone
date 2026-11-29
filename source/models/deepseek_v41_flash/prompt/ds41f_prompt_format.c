/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_prompt_format.c: DeepSeek-V4.1-Flash's prompt format, "ds41f_v41_1017" (models/model_prompt.h): the chat
 * template of checkpoint 1017 (ds41f_chat_template.h), its effort scale, its end of reasoning and its tool calls
 * (ds41f_tool_calls.h).
 */
#include "ds41f_chat_template.h"
#include "ds41f_tool_calls.h"

#define DS41F_REASONING_END "</think>"
#define DS41F_LOW_EFFORT 50u

/* 1017 encoding.py: low 50, high 75, max 100. The other API names are compatibility aliases, not reference names. */
const struct model_prompt_format ds41f_prompt_format_v41_1017 = {
	.name = DS41F_PROMPT_FORMAT_V41_1017,
	.effort_lowest = DS41F_CHAT_TEMPLATE_LOWEST_EFFORT,
	.effort_highest = DS41F_CHAT_TEMPLATE_HIGHEST_EFFORT,
	.effort_default = DS41F_CHAT_TEMPLATE_DEFAULT_EFFORT,
	.effort_of_level = { [MODEL_PROMPT_EFFORT_NONE] = 0,
			     [MODEL_PROMPT_EFFORT_OFF] = 0,
			     [MODEL_PROMPT_EFFORT_MINIMAL] = DS41F_LOW_EFFORT,
			     [MODEL_PROMPT_EFFORT_LOW] = DS41F_LOW_EFFORT,
			     [MODEL_PROMPT_EFFORT_MEDIUM] =
				     DS41F_CHAT_TEMPLATE_DEFAULT_EFFORT,
			     [MODEL_PROMPT_EFFORT_HIGH] =
				     DS41F_CHAT_TEMPLATE_DEFAULT_EFFORT,
			     [MODEL_PROMPT_EFFORT_XHIGH] =
				     DS41F_CHAT_TEMPLATE_DEFAULT_EFFORT,
			     [MODEL_PROMPT_EFFORT_MAX] =
				     DS41F_CHAT_TEMPLATE_HIGHEST_EFFORT },
	.reasoning_end = DS41F_REASONING_END,
	.reasoning_end_bytes = sizeof(DS41F_REASONING_END) - 1u,
	.render_spans = ds41f_chat_template_render_spans,
	.calls = &ds41f_tool_calls,
};
_Static_assert(DS41F_CHAT_TEMPLATE_HIGHEST_EFFORT == MODEL_PROMPT_MOST_EFFORT,
	       "the APIs' integer effort is the template's own");
