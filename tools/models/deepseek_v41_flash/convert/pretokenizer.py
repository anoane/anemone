# SPDX-License-Identifier: AGPL-3.0-or-later
"""DeepSeek-V4.1-Flash's part of the front-end tables converter, tools/convert/front_end_tables.py: its pre-tokenizer,
the tables' kind 0, which source/models/deepseek_v41_flash/prompt/ds41f_pretokenizer.c rewrites by hand. The one form
of tokenizer.json's pre_tokenizer it converts, compared whole: three splits and the byte-level step; the class bit
the second split's pattern gives; and the kind's check of the classes. front_end_tables.py imports it (model_parts.py:
--model=deepseek_v41_flash, or the one model folder that holds convert/pretokenizer.py). Convert tool: not part of the
engine.
"""
from front_end_tables import CLASS_KIND_FIRST, NUMBER

KIND = 0                                                   # every pack's tables before kinds are of this kind
SECOND_SPLIT = CLASS_KIND_FIRST                            # the kind's one class bit: the second split's range
# The patterns of the first two splits are read from here, the first must group at most three of its matches as
# ds41f_pretokenizer.c does; the third split is rewritten by hand there.
THIRD_SPLIT_PATTERN = ("[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|"
                       "[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+|"
                       " ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+")
FIRST_SPLIT_PATTERN = "\\p{N}{1,3}"
SECOND_SPLIT_INDEX = 1
BYTE_LEVEL_STEP = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}
FORM = "the three splits it compares whole, the second one character class"   # what a refusal says it knows


def split(pattern):
    return {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False}


def kind_classes(pre_tokenizer):
    """The kind's class bits, (bit, pattern) pairs, when pre_tokenizer (tokenizer.json's, {} if it has none) is the
    form of this kind; else None."""
    steps = (pre_tokenizer or {}).get("pretokenizers") or []
    second = steps[SECOND_SPLIT_INDEX]["pattern"].get("Regex", "") if len(steps) > SECOND_SPLIT_INDEX else ""
    expected_steps = [split(FIRST_SPLIT_PATTERN), split(second), split(THIRD_SPLIT_PATTERN), BYTE_LEVEL_STEP]
    if pre_tokenizer.get("type") != "Sequence" or steps != expected_steps or \
            not (second.startswith("[") and second.endswith("]+") and "]" not in second[1:-2]):
        return None
    return ((SECOND_SPLIT, second),)


def classes_refusal(classes):
    """What the kind refuses of the classes of every code point (ds41f_pretokenizer.c's tables check), or None."""
    if any(value & NUMBER and value & SECOND_SPLIT for value in classes):
        return "a code point is a number and of the second split's range: tokenizer.c cannot split it"
    return None
