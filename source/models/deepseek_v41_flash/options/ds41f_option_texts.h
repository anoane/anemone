/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_option_texts.h: DeepSeek-V4.1-Flash's texts in the cli's help (P5d-lite; DESIGN_v2 section 4.8's
 * knob_help_preface and usage_lines): the cli prints each in its place, byte for byte as before.
 */
#ifndef DS41F_OPTION_TEXTS_H
#define DS41F_OPTION_TEXTS_H

#include "models/model_options.h"

/* help knobs' T, B and F paragraphs, after the engine's G0 lines (cli_knobs.c) */
extern const char ds41f_knob_help_preface[];

/* The usage text's pieces of its knobs, a place each (cli_usage.c prints each among the engine's) */
extern const char *const ds41f_usage_lines[MODEL_USAGE_PLACES];

#endif
