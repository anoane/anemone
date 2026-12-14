#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A FITQ virtual pack's expert widths checked on the CPU against the TP4 load plan's rules, before any card is
leased: the engine has no host-only plan mode (its plan runs after it describes the cards). CPU only, read only.

    map_plan_check.py <map> --config <quantization_config.json>

<map>: make_virtual_pack.py's output; its .json must carry the map's own sha256 and the whole model's virtual bytes,
and its .descriptor.json's per-layer width histograms must equal the config's (the --exl3-config make_virtual_pack.py
read, fitq_sidecar.py's quantization_config.json), so the config checked is the map's. Then per FITQ layer, as the TP4
stage plan (ds41f_tp_stage_plan.c) takes a layer's experts:
  (1) one codebook and format across every expert matrix (w1, w3, w2);
  (2) each expert's up (w3) width equal to its gate's (w1);
  (3) at most two (gate and up, down) width pairs.
Exit 1 on any refusal; prints the pairs of each layer that has two.
"""
import argparse
import hashlib
import json
import sys

VIRTUAL_BYTES = 434862387200  # DeepSeek-V4.1-Flash's virtual pack, whatever the expert widths
MOST_WIDTH_PAIRS = 2
MATRICES = ("w1", "w2", "w3")
MOST_SHOWN = 40


def widths_of(config):
    """{layer: {expert: {matrix: (format, codebook, bits a weight)}}} of the config's routed experts"""
    with open(config) as stream:
        storage = json.load(stream)["tensor_storage"]
    layers = {}
    for name, entry in storage.items():
        parts = name.split(".")
        if parts[2:4] != ["ffn", "experts"]:
            continue
        layers.setdefault(int(parts[1]), {}).setdefault(int(parts[4]), {})[parts[5]] = (
            entry.get("quant_format"), entry.get("codebook"), entry.get("bits_per_weight"))
    return layers


def refusals(layers):
    bad, pairs_of = [], {}
    for layer, experts in sorted(layers.items()):
        formats = {(matrix[0], matrix[1]) for expert in experts.values() for matrix in expert.values()}
        if len(formats) != 1:
            bad.append(f"L{layer}: formats/codebooks {sorted(map(str, formats))} (rule 1)")
        pairs = set()
        for expert, matrix in sorted(experts.items()):
            if matrix["w3"][2] != matrix["w1"][2]:
                bad.append(f"L{layer} e{expert}: up {matrix['w3'][2]} != gate {matrix['w1'][2]} (rule 2)")
                break
            pairs.add((matrix["w1"][2], matrix["w2"][2]))
        if len(pairs) > MOST_WIDTH_PAIRS:
            bad.append(f"L{layer}: {len(pairs)} width pairs {sorted(pairs)} (rule 3)")
        pairs_of[layer] = sorted(pairs)
    return bad, pairs_of


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("map")
    parser.add_argument("--config", required=True)
    arguments = parser.parse_args()
    with open(arguments.map + ".json") as stream:
        meta = json.load(stream)
    with open(arguments.map, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if meta.get("sha256") != digest or meta.get("virtual_bytes") != VIRTUAL_BYTES:
        sys.exit(f"{arguments.map}: sha256 {digest} against its .json's {meta.get('sha256')}, virtual_bytes "
                 f"{meta.get('virtual_bytes')} (not {VIRTUAL_BYTES}): REFUSED")
    with open(arguments.map + ".descriptor.json") as stream:
        descriptor = json.load(stream)
    layers = widths_of(arguments.config)
    for layer, widths in descriptor["widths"].items():
        for matrix in MATRICES:
            got = {}
            for expert in layers.get(int(layer), {}).values():
                key = "K" + format(expert[matrix][2], "g")
                got[key] = got.get(key, 0) + 1
            if got != widths[matrix]:
                sys.exit(f"{arguments.config}: L{layer} {matrix} {got}, the map's descriptor {widths[matrix]}: not "
                         "this map's config")
    bad, pairs_of = refusals({layer: experts for layer, experts in layers.items()
                              if str(layer) in descriptor["widths"]})
    mixed = {layer: pairs for layer, pairs in pairs_of.items() if len(pairs) > 1}
    print(f"{arguments.map}: {'REFUSED' if bad else 'PASS'}; {len(pairs_of)} FITQ layers, {len(mixed)} with two width "
          f"pairs: {mixed}")
    for line in bad[:MOST_SHOWN]:
        print("  " + line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
