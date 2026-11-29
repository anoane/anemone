# SPDX-License-Identifier: AGPL-3.0-or-later
# The stub second model of make second_model (DESIGN_v2 section 9): a model folder outside source/models, built only
# when MODELS names tst2m and MODEL_DIRECTORY_tst2m is this folder. What the layout cannot say: the modules its files
# may include, its prefix, words, prompt format and pre-tokenizer.
models/tst2m_REQUIRES := common engine/program engine/input/tokenizer models
MODEL_PREFIX_tst2m := tst2m
PROMPT_FORMATS_tst2m := tst2m_prompt_format
PRETOKENIZERS_tst2m := tst2m_pretokenizer_kind_1
MODEL_WORDS_tst2m := tst2m
