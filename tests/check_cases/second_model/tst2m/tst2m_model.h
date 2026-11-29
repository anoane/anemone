/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * tst2m_model.h: the stub second model of make second_model (DESIGN_v2 section 9): its entry, prompt format and
 * pre-tokenizer, every required part of the contract (descriptor, checkpoint, program and options tables), with no
 * tensor split, head offload, encoder or EXL3 map, no cone and no vision. It describes its packs and plans none (the
 * spine's decision D-ah): make second_model builds it beside the build's first model, resolves it and refuses that
 * model's pack under --model=tst2m, and never loads it.
 */
#ifndef TST2M_MODEL_H
#define TST2M_MODEL_H

#include "engine/input/tokenizer/tokenizer.h"
#include "models/model_entry.h"
#include "models/model_prompt.h"

extern const struct model_entry tst2m_model_entry;
extern const struct model_prompt_format tst2m_prompt_format;
extern const struct pretokenizer tst2m_pretokenizer_kind_1;

#endif
