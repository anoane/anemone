#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A FITQ virtual pack's expert widths checked on the CPU against the TP4 load plan's rules, before any card is
leased: the engine has no host-only plan mode (its plan runs after it describes the cards). CPU only, read only.

    map_plan_check.py <map> --config <quantization_config.json>

<map>: make_virtual_pack.py's output; its .json must carry the map's own sha256, and the map must be whole: the
virtual bytes of its header, its .json's and the end of the last extent of its own tables are one number, its segments
lie in order inside them with no hole of a block or more, and the layers its .descriptor.json gives widths or names
original are the model's. The descriptor's per-layer width histograms must equal the config's (the --exl3-config
make_virtual_pack.py read, fitq_sidecar.py's quantization_config.json), so the config checked is the map's. Then per
FITQ layer, as the TP4 stage plan (ds41f_tp_stage_plan.c) takes a layer's experts:
  (1) one codebook and format across every expert matrix (w1, w3, w2);
  (2) each expert's up (w3) width equal to its gate's (w1);
  (3) at most two (gate and up, down) width pairs.
Exit 1 on any refusal; prints the pairs of each layer that has two.
"""
import argparse
import hashlib
import json
import struct
import sys

# the map (make_virtual_pack.py's): its header, a path of PATH_BYTES a source, its segments, the pack's tables
MAP_HEADER, PATH_BYTES, MAP_SEGMENT = struct.Struct("<8sQII40s"), 512, struct.Struct("<QQQII")
BLOCK = 4096
PACK_HEADER, PACK_EXTENT = struct.Struct("<8sII64sQQQIIIIQ"), struct.Struct("<QQQII")  # make_pack.py's
PACK_EXTENT_COUNT = 7  # its place in the pack's header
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


def layout_refusal(data, meta, descriptor):
    """Why the map is not a whole model's, or None; its size and segments follow from its own tables."""
    _, virtual_bytes, path_count, segment_count, _ = MAP_HEADER.unpack_from(data)
    at = MAP_HEADER.size + path_count * PATH_BYTES
    segments = list(MAP_SEGMENT.iter_unpack(data[at:at + segment_count * MAP_SEGMENT.size]))
    tables = at + segment_count * MAP_SEGMENT.size
    extent_count = PACK_HEADER.unpack_from(data, tables)[PACK_EXTENT_COUNT]
    offset, length = PACK_EXTENT.unpack_from(data, tables + BLOCK + (extent_count - 1) * PACK_EXTENT.size)[:2]
    planned = -(-(offset + length) // BLOCK) * BLOCK
    if not virtual_bytes == meta.get("virtual_bytes") == planned or segment_count != meta.get("segments"):
        return (f"{virtual_bytes} virtual bytes in {segment_count} segments, its .json's {meta.get('virtual_bytes')} "
                f"in {meta.get('segments')}, its tables' extents end at {planned}")
    end = 0
    for start, count, *_ in segments + [(virtual_bytes, 0)]:
        if not 0 <= start - end < BLOCK:
            return f"a segment begins at {start}, the one before it ends at {end}"
        end = start + count
    known = sorted([int(layer) for layer in descriptor["widths"]] + (descriptor.get("original_layers") or []))
    if known != list(range(descriptor["experts"]["layers"])):
        return f"its layers {known} are not the model's {descriptor['experts']['layers']}"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("map")
    parser.add_argument("--config", required=True)
    arguments = parser.parse_args()
    with open(arguments.map + ".json") as stream:
        meta = json.load(stream)
    with open(arguments.map, "rb") as stream:
        data = stream.read()
    digest = hashlib.sha256(data).hexdigest()
    if meta.get("sha256") != digest:
        sys.exit(f"{arguments.map}: sha256 {digest} against its .json's {meta.get('sha256')}: REFUSED")
    with open(arguments.map + ".descriptor.json") as stream:
        descriptor = json.load(stream)
    refusal = layout_refusal(data, meta, descriptor)
    if refusal is not None:
        sys.exit(f"{arguments.map}: {refusal}: REFUSED")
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
    print(f"{arguments.map}: {'REFUSED' if bad else 'PASS'}; {meta['virtual_bytes']} virtual bytes in "
          f"{meta['segments']} segments; {len(pairs_of)} FITQ layers, {len(mixed)} with two width "
          f"pairs: {mixed}")
    for line in bad[:MOST_SHOWN]:
        print("  " + line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
