# SPDX-License-Identifier: AGPL-3.0-or-later
# CPU-only adaptation of the reference hybrid-index producer.
# Only paths and output refusal changed; the vLLM-only sidecar link is omitted.
# make_hybrid.py <official dir> <EXL3 pack dir> <out dir>: the DeepSeek-V4.1-Flash-1017 hybrid checkpoint as Curtis's
# recipe takes it, by links only: official 1017 tensors, the pack's routed experts of layers 0-39, his
# quantization_config.json. A pack of no index (the per-layer delta packs, shards/*.safetensors) is indexed from its
# shards' headers, each shard linked by its name; the official routed experts stay for the layers the pack does not
# hold (a hybrid map's original layers, make_virtual_pack.py --original-layers).
import argparse, json, os, re, struct
HEADER_LENGTH_BYTES = 8  # a safetensors file's first bytes: its JSON header's length, little-endian
MOST_HEADER_BYTES = 64 * 1024 * 1024
parser = argparse.ArgumentParser(description='Build the pinned routed-expert index by symlinks, CPU only.')
parser.add_argument('official')
parser.add_argument('exl3')
parser.add_argument('output')
args = parser.parse_args()
OFF, pack, out = map(os.path.abspath, (args.official, args.exl3, args.output))
if os.path.lexists(out):
    parser.error('output exists; preserve previous epochs')
routed = re.compile(r"^layers\.(\d+)\.ffn\.experts\.\d+\.")
def main_routed_layer(k):
    m = routed.match(k)
    return int(m[1]) if m is not None and int(m[1]) < 40 else None
def shards_index(folder):
    """{key: shard name} of every shards/*.safetensors (the names unique), and {shard name: path}"""
    weight_map, paths = {}, {}
    for name in sorted(os.listdir(folder)):
        if not name.endswith('.safetensors'):
            continue
        path = os.path.join(folder, name)
        with open(path, 'rb') as stream:
            count = struct.unpack('<Q', stream.read(HEADER_LENGTH_BYTES))[0]
            if count > MOST_HEADER_BYTES:
                raise ValueError(f'{path}: unbounded safetensors header')
            keys = [k for k in json.loads(stream.read(count)) if k != '__metadata__']
        assert not set(keys) & set(weight_map), f'{name}: tensors another shard holds'
        weight_map.update((k, name) for k in keys)
        paths[name] = path
    return weight_map, paths
off = json.load(open(f"{OFF}/model.safetensors.index.json"))["weight_map"]
if os.path.exists(f"{pack}/model.safetensors.index.json"):
    lib = json.load(open(f"{pack}/model.safetensors.index.json"))["weight_map"]
    sources = {n: os.path.join(pack, n) for n in set(lib.values())}
else:
    lib, sources = shards_index(os.path.join(pack, 'shards'))
add = {k: v for k, v in lib.items() if main_routed_layer(k) is not None}
held = {main_routed_layer(k) for k in add}
merged = {k: v for k, v in off.items() if main_routed_layer(k) not in held}
dropped = len(off) - len(merged)
assert add and not (set(add) & set(merged)) and not (set(off.values()) & set(add.values()))
merged.update(add)
os.makedirs(out, exist_ok = True)
links = [(n, os.path.join(OFF, n)) for n in os.listdir(OFF)
         if n not in ("model.safetensors.index.json", ".cache", "quantization_config.json")]
links += [(n, sources[n]) for n in sorted(set(add.values()))]
for n, source in links:
    dst = os.path.join(out, n)
    if not os.path.lexists(dst):
        os.symlink(source, dst)
json.dump({"metadata": {}, "weight_map": merged}, open(f"{out}/model.safetensors.index.json", "w"), indent = 1)
print(out, "official keys dropped", dropped, "routed expert keys added", len(add), "from", len(set(add.values())),
      "shards, layers", len(held), "total", len(merged))
