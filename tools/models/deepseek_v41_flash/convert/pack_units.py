# SPDX-License-Identifier: AGPL-3.0-or-later
"""DeepSeek-V4.1-Flash's part of the pack converter, tools/convert/make_pack.py: the name its packs carry, its model
table and the self-test's model at toy sizes. make_pack.py imports it (model_parts.py: --model=deepseek_v41_flash, or
the one model folder that holds convert/pack_units.py), and so do the model's own tools beside it; each has
tools/convert/ on its path first. Convert tool: not part of the engine.
"""
from make_pack import (BLOCK, EXPERT, NUMBER, PACK_MAXIMUM_DIMENSIONS, PACK_NO_LAYER, UINT32_MAXIMUM, UNIT_ON_DEMAND,
                       UNIT_STAGE, UnitGroup)

# ---- The model table: make_pack.py's rules (plan_units) over this model's tensor names -------------------------------
MODEL_NAME = "DeepSeek-V4.1-Flash"
MODEL_UNIT_GROUPS = (
    UnitGroup("vision", False, r"(?:vision|aligner)\..*|image_start|image_end|image_newline", None, None),
    UnitGroup("embedding", False, r"embed\.weight", None, None),
    UnitGroup("layer", True, rf"layers\.{BLOCK}\.(?!ffn\.experts\.).*",
              rf"layers\.{BLOCK}\.ffn\.experts\.{EXPERT}\..*",
              rf"layers\.{NUMBER}\.engram\.embed\.(?:weight|scale)"),      # the n-gram tables: engram_tables.py
    UnitGroup("head", False, r"norm\.weight|head\..*", None, None),
    UnitGroup("draft block", False, rf"mtp\.{BLOCK}\.(?!ffn\.experts\.).*",
              rf"mtp\.{BLOCK}\.ffn\.experts\.{EXPERT}\..*", None),
)

# ---- The self-test's model: the name shapes of the three source folders at toy sizes; every element type appears ----
# Its quantized weights: the smallest matrix of each weight format, and one of 8 bits with a half last scale block.
SELF_TEST_LAYER_COUNT = 2
SELF_TEST_EXPERTS_PER_LAYER = 11                           # two digits: units run by number, records sort by bytes
SELF_TEST_DRAFT_BLOCK_COUNT = 2
SELF_TEST_EXPERTS_PER_DRAFT_BLOCK = 2
SELF_TEST_VISION = (("vision.patch_embed.proj.weight", "BF16", (2, 12)),
                    ("vision.patch_embed.proj.bias", "BF16", (2,)),
                    ("vision.blocks.0.norm1.weight", "F32", (2,)),
                    ("vision.blocks.0.attn.wqkv.weight", "BF16", (6, 2)),
                    ("vision.blocks.0.attn.wqkv.bias", "BF16", (6,)),
                    ("vision.blocks.0.attn.wo.weight", "BF16", (2, 2)),
                    ("vision.blocks.0.attn.wo.bias", "BF16", (2,)),
                    ("vision.blocks.0.norm2.weight", "F32", (2,)),
                    ("vision.blocks.0.mlp.w1.weight", "BF16", (6, 2)),
                    ("vision.blocks.0.mlp.w2.weight", "BF16", (2, 3)),
                    ("vision.norm.weight", "F32", (2,)),
                    ("aligner.w1.weight", "BF16", (5, 18)), ("aligner.w1.bias", "BF16", (5,)),
                    ("aligner.w2.weight", "BF16", (5, 5)), ("aligner.w2.bias", "BF16", (5,)),
                    ("image_start", "BF16", (5,)), ("image_end", "BF16", (5,)), ("image_newline", "BF16", (5,)))
SELF_TEST_EMBEDDING = (("embed.weight", "BF16", (120000, 5)),)         # an extent longer than a piece of verify
SELF_TEST_LAYER = (("attn_norm.weight", "BF16", (5,)), ("attn.wq_a.weight", "F8_E4M3", (16, 32)),
                   ("attn.wq_a.scale", "F8_E8M0", (1, 1)), ("hc_attn_fn", "F32", (3, 4)),
                   ("ffn.gate.weight", "F16", (SELF_TEST_EXPERTS_PER_LAYER, 5)),
                   ("ffn.gate.bias_vl", "F32", (SELF_TEST_EXPERTS_PER_LAYER,)),
                   ("ffn.shared_experts.w1.weight", "F8_E4M3", (48, 64)),
                   ("ffn.shared_experts.w1.scale", "F8_E8M0", (2, 2)), ("engram.q_weight", "BF16", (4, 5)))
SELF_TEST_EXPERT = (("w1.weight", "I8", (16, 32)), ("w1.scale", "F8_E8M0", (16, 2)), ("w2.trellis", "I16", (2, 3, 4)),
                    ("w2.suh", "F16", (5,)), ("w2.mul1", "I32", ()))
SELF_TEST_HEAD = (("norm.weight", "BF16", (5,)), ("head.trellis", "I16", (2, 3, 4)), ("head.mul1", "I32", ()))
SELF_TEST_DRAFT_BLOCK = (("attn_norm.weight", "BF16", (5,)), ("markov_head.embed.weight", "U8", (3, 7)),
                         ("hc_attn_base", "I64", (3,)), ("tid2eid", "I8", (3, 4)))     # I8 under such a name: plain
SELF_TEST_REPEATED_NAME = "layers.1.engram.q_weight"       # stored twice: the last file's copy is SELF_TEST_LAYER's
SELF_TEST_REPEATED_EARLIER = (SELF_TEST_REPEATED_NAME, "F32", (4, 5))
# One more tensor with which convert must refuse the folder, and what the refusal says: a name under the experts
# with no number, a layer too far, an expert too many, an expert too far, a dimension too many, a dimension too large.
SELF_TEST_REFUSED_TENSORS = (
    (("layers.0.ffn.experts.first.w1.weight", "F16", (1,)), "takes the tensor 'layers.0.ffn.experts.first.w1.weight'"),
    ((f"layers.{SELF_TEST_LAYER_COUNT + 1}.hc_attn_fn", "F16", (1,)), f"layer {SELF_TEST_LAYER_COUNT} is missing"),
    ((f"layers.1.ffn.experts.{SELF_TEST_EXPERTS_PER_LAYER}.w1.weight", "F16", (1,)),
     f"layer 1 holds {SELF_TEST_EXPERTS_PER_LAYER + 1} experts, layer 0 holds {SELF_TEST_EXPERTS_PER_LAYER}"),
    ((f"layers.0.ffn.experts.{SELF_TEST_EXPERTS_PER_LAYER + 1}.w1.weight", "F16", (1,)),
     "layer 0: its expert numbers are not contiguous from 0"),
    (("head.weight", "F16", (1,) * (PACK_MAXIMUM_DIMENSIONS + 1)), f"{PACK_MAXIMUM_DIMENSIONS + 1} dimensions"),
    (("head.weight", "U8", (UINT32_MAXIMUM + 1, 0)), f"a dimension of {UINT32_MAXIMUM + 1} does not fit 32 bits"),
)


def self_test_units():
    """The self-test's model, unit by unit in the order the units run: (unit kind, layer index, tensors), a tensor
    being (name, dtype, shape)."""
    def named(prefix, tensors):
        return tuple((prefix + name, dtype, shape) for name, dtype, shape in tensors)

    units = [(UNIT_STAGE, PACK_NO_LAYER, SELF_TEST_VISION), (UNIT_STAGE, PACK_NO_LAYER, SELF_TEST_EMBEDDING)]
    for layer in range(SELF_TEST_LAYER_COUNT):
        units.append((UNIT_STAGE, layer, named(f"layers.{layer}.", SELF_TEST_LAYER)))
        units += [(UNIT_ON_DEMAND, layer, named(f"layers.{layer}.ffn.experts.{expert}.", SELF_TEST_EXPERT))
                  for expert in range(SELF_TEST_EXPERTS_PER_LAYER)]
    units.append((UNIT_STAGE, PACK_NO_LAYER, SELF_TEST_HEAD))
    for block in range(SELF_TEST_DRAFT_BLOCK_COUNT):
        units.append((UNIT_STAGE, PACK_NO_LAYER, named(f"mtp.{block}.", SELF_TEST_DRAFT_BLOCK)))
        units += [(UNIT_ON_DEMAND, PACK_NO_LAYER, named(f"mtp.{block}.ffn.experts.{expert}.", SELF_TEST_EXPERT))
                  for expert in range(SELF_TEST_EXPERTS_PER_DRAFT_BLOCK)]
    return units

