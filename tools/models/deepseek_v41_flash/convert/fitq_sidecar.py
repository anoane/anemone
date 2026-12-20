#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The EXL3-layout checkpoint of a FITQ file's routed experts, for make_hybrid.py and make_virtual_pack.py (codebook
fitq, WEIGHT_FORMAT_EXL3_FITQ and _H1024): CPU only, one safetensors shard a layer, its index and quantization_config.json.

    fitq_sidecar.py --fitq <file.fitq> [--fitq <file.fitq> ...] --out <folder> [--layers 0-39]
                    [--base <EXL3 checkpoint>] [--payload] [--selection <fitq_allocate.py output>]
                    [--srow <file> --srow-index <index>]

Every routed matrix of DeepSeek-V4.1-Flash (layers.<l>.ffn.experts.<e>.gate_up [2 I, D] and .down [D, I], FORMAT.md
8.2) must be a packed record of code t2, t2p5 or t3 with rot_out = 128 and rot_in = 128, or rot_in = 1024 on gate_up
alone, one rot_in a layer's gate_up records (the engine's H128, and its H1024 on the wide input side).
Each becomes the engine's matrices w1 and w3 (gate_up's rows 0..I-1 and I..2I-1) or w2, prefix
layers.<l>.ffn.experts.<e>.<w>, of:
  .trellis I16 [inputs/16, outputs/16, 2 W]: the record's tiles, each unchanged (W u32 words), in EXL3's grid (the
           FITQ file's row-major [outputs/16][inputs/16] transposed);
  .suh F16 [inputs]: the input sign vector (sign_in) as +-1; .svh F16 [outputs]: the record's out_signs as +-1;
  .srow F32 [outputs]: fl32(unit x fl32(s_row)), the unit folded into the row scale (FORMAT.md 9.4);
  .fitq I32 []: the codebook's marker (0x83DCD12D, as every codebook's); .fitq_h1024 for a rot_in 1024 record.
Several --fitq files join: each record from the last file that holds it (a partial file's, fitq_encode.py --plan,
over a whole one's), its input signs from that file. --selection overrides that order for every gate_up of its
listed layers by the selected files' FITQ signatures. Include those files and the fixed t3 down records in --fitq.
Each file's header and container are checked first
(fitq_file.read_header); --payload checks every record's sha256.
--layers: only these layers from the file; the others' routed experts from --base, an EXL3 checkpoint (its index's
and quantization_config.json's entries, its shards linked), so a map of some FITQ layers serves before the whole
file is encoded.
--srow: the row scales in place of each record's s_row: float32 values of every record of --srow-index (fitq_index.py's
text, (layer, kind, expert) in turn), in its order (a row refit's output); .srow = fl32(unit x the override), the
product the tool's decode takes, no fp16 rounding: the .fitq stays as it is (FITQ 1.0). Every record of --layers must
be in the index, from the same file (the --fitq file the join takes) and with the same unit; the override's file and
sha256 go into both JSON files.
A shard already in --out is kept only when its header records this run's inputs (INPUTS_KEY: the sha256 of its
records' and input signs' tensor_sha256, and with --srow of its override's row scales), else refused; a shard's
temporary file is removed on a failure and at the start.
The native pack the records were encoded from (each file's meta.model pack_header_digest and pack_bytes,
fitq_encode.py's; a FITQ --base's from its quantization_config.json) goes into both JSON files' fitq entry, for
make_virtual_pack.py's check against its --native: inputs of two packs, or one that records its pack joined with one
written before the record, are refused; inputs of which none records it (and an EXL3 --base) are named and not checked.
"""
import argparse
import hashlib
import itertools
import json
import os
import pathlib
import re
import struct
import sys

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "convert"))
import fitq_file  # noqa: E402

HIDDEN, INTERMEDIATE, EXPERTS, LAYERS = 5120, 2304, 384, 40
ROTATION = 128
CODEBOOKS = {128: "fitq", 1024: "fitq_h1024"}  # a record's codebook word and marker by its rot_in
WIDE_KIND = "gate_up"  # the one kind that may take a rot_in other than ROTATION
CODES = {"t2": 2.0, "t2p5": 2.5, "t3": 3.0}  # the code types the engine decodes, and their bits a weight
MARKER = 0x83DCD12D
RECORD = "layers.{layer}.ffn.experts.{expert}.{kind}"
MATRICES = {"gate_up": (("w1", 0), ("w3", INTERMEDIATE)), "down": (("w2", 0),)}
SHAPES = {"gate_up": [2 * INTERMEDIATE, HIDDEN], "down": [HIDDEN, INTERMEDIATE]}
SHARD = "fitq-layer-{layer:02d}.safetensors"
HALF_SIGNS = numpy.array([1.0, -1.0], dtype=numpy.float16)
TILE = fitq_file.TILE_SIDE
SAFETENSORS_ALIGNMENT = 8
SAFETENSORS_METADATA = "__metadata__"
INPUTS_KEY = "fitq_inputs"  # a shard's __metadata__ entry: layer_inputs' digest of what it was written from
TEMPORARY_SUFFIX = ".tmp"
SELECTION_FORMAT = "fitq-gate-up/1"
PACK_KEYS = ("pack_header_digest", "pack_bytes")  # a FITQ file's meta.model: the native pack its records come from


def signs_as_halves(words, count):
    bits = (words[numpy.arange(count) // 32] >> (numpy.arange(count) % 32).astype(numpy.uint32)) & 1
    return HALF_SIGNS[bits]


def joined(sources):
    """{record name: (source, record)} of the files' packed records, each from the last file that holds it."""
    return {name: (source, record) for source in sources for name, record in source["tensors"].items()
            if record["kind"] == "packed"}


def checked_record(records, layer, expert, kind):
    """name, source and record of a matrix's packed record (joined's), checked against what the engine decodes"""
    name = RECORD.format(layer=layer, expert=expert, kind=kind)
    source, record = records.get(name, (None, None))
    if record is None or record["shape"] != SHAPES[kind]:
        raise fitq_file.FitqError(f"{name}: no packed record of shape {SHAPES[kind]}")
    if record["code"] not in CODES or record["rot_out"] != ROTATION or \
            record["rot_in"] not in (CODEBOOKS if kind == WIDE_KIND else (ROTATION,)):
        raise fitq_file.FitqError(f"{name}: code {record['code']}, rot_in {record['rot_in']}, rot_out "
                                  f"{record['rot_out']}: the engine decodes {', '.join(CODES)} at rotation "
                                  f"{ROTATION} on both sides, {WIDE_KIND}'s rot_in also {max(CODEBOOKS)}")
    first = records.get(RECORD.format(layer=layer, expert=0, kind=kind), (None, record))[1]
    if record["rot_in"] != first["rot_in"]:
        raise fitq_file.FitqError(f"{name}: rot_in {record['rot_in']}, expert 0's {first['rot_in']}: one a layer")
    signs = source["tensors"].get(record["sign_in"])
    if signs is None or signs["kind"] != "signs" or signs["n"] != record["shape"][1]:
        raise fitq_file.FitqError(f"{name}: sign_in {record['sign_in']!r} is no signs record of "
                                  f"{record['shape'][1]}")
    return name, source, record


def select_gate_up(records, sources, layers, selection):
    """Apply a complete allocation to its layers. Recheck the two-group and equal-trellis-byte contracts."""
    by_signature = {source["header"]["meta"]["signature"]: source for source in sources}
    chosen = selection.get("gate_up") if isinstance(selection, dict) else None
    if not isinstance(chosen, dict) or not chosen or selection.get("format") != SELECTION_FORMAT:
        raise fitq_file.FitqError(f"expected a {SELECTION_FORMAT} selection")
    if not set(chosen) <= set(map(str, layers)):
        raise fitq_file.FitqError("selection contains a layer outside --layers")
    updates, extra_words = {}, 0
    for key, signatures in chosen.items():
        if not isinstance(signatures, list) or len(signatures) != EXPERTS:
            raise fitq_file.FitqError(f"layer {key}: expected one signature per expert")
        layer, codes = int(key), set()
        for expert, signature in enumerate(signatures):
            name = RECORD.format(layer=layer, expert=expert, kind="gate_up")
            source = by_signature.get(signature) if isinstance(signature, str) else None
            if source is None or name not in source["tensors"] or source["tensors"][name]["kind"] != "packed":
                raise fitq_file.FitqError(f"{name}: selected FITQ record missing")
            updates[name] = (source, source["tensors"][name])
            _, _, record = checked_record(updates, layer, expert, "gate_up")
            if checked_record(records, layer, expert, "down")[2]["code"] != "t3":
                raise fitq_file.FitqError(f"{name}: allocation requires t3 down")
            codes.add(record["code"])
            extra_words += fitq_file.stream_words(record["code"]) - fitq_file.stream_words("t2p5")
        if len(codes) > 2:
            raise fitq_file.FitqError(f"layer {key}: more than two expert widths")
    if extra_words:
        raise fitq_file.FitqError("selection changes gate_up trellis bytes")
    records.update(updates)


def layer_tensors(records, layer):
    """(key, dtype, shape, byte count) of every tensor of one layer's matrices, the engine's order."""
    for expert in range(EXPERTS):
        for kind in ("gate_up", "down"):
            _, _, record = checked_record(records, layer, expert, kind)
            rows, columns = record["shape"]
            words = fitq_file.stream_words(record["code"])
            for matrix, _ in MATRICES[kind]:
                outputs = rows // len(MATRICES[kind])
                prefix = f"layers.{layer}.ffn.experts.{expert}.{matrix}"
                yield f"{prefix}.trellis", "I16", [columns // TILE, outputs // TILE, 2 * words], \
                    columns * outputs // TILE ** 2 * words * fitq_file.STREAM_WORD_BYTES
                yield f"{prefix}.suh", "F16", [columns], 2 * columns
                yield f"{prefix}.svh", "F16", [outputs], 2 * outputs
                yield f"{prefix}.srow", "F32", [outputs], 4 * outputs
                yield f"{prefix}.{CODEBOOKS[record['rot_in']]}", "I32", [], 4


def srow_override(path, index_path):
    """{record name: (its file's real path, unit, float32 row scales)} of an override: path's float32 values, every
    record of index_path in turn (fitq_index.py's lines: file NUMBER PATH, then record LAYER KIND EXPERT FILE ROWS
    COLUMNS KS ROT_IN ROT_OUT CENTRE UNIT ...)."""
    values = numpy.fromfile(path, dtype=numpy.float32)
    files, out, first = [], {}, 0
    for line in pathlib.Path(index_path).read_text().splitlines():
        fields = line.split()
        if fields[0] == "file":
            files.append(os.path.realpath(fields[2]))
            continue
        layer, kind, expert, file, rows = map(int, fields[1:6])
        out[RECORD.format(layer=layer, expert=expert, kind=tuple(MATRICES)[kind])] = (
            files[file], float(fields[11]), values[first:first + rows])
        first += rows
    if first != len(values):
        raise fitq_file.FitqError(f"{path}: {len(values)} row scales, its index {index_path} {first}")
    if not (numpy.isfinite(values) & (values > 0)).all():
        raise fitq_file.FitqError(f"{path}: a row scale is not finite and positive")
    return out


def override_scales(name, source, record, override):
    """the override's float32 row scales of a record, checked to be this record's: its file, unit and rows"""
    path, unit, scales = override.get(name, (None, None, numpy.empty(0)))
    if path != os.path.realpath(source["path"]) or unit != float(record["unit"]) or len(scales) != record["shape"][0]:
        raise fitq_file.FitqError(f"{name}: the --srow override's record is not this one (its file {path}, unit "
                                  f"{unit}, {len(scales)} rows; the join's {source['path']}, {record['unit']})")
    return scales


def layer_inputs(records, layer, override=None):
    """The sha256 of what a layer's shard is written from: each matrix's record and input signs, by their files'
    tensor_sha256 (read_header checked them), and with an override its row scales' sha256, so a shard is kept only
    for the same records and row scales (without --srow, the digest of the records alone, as before)."""
    digest = hashlib.sha256()
    for expert in range(EXPERTS):
        for kind in ("gate_up", "down"):
            name, source, record = checked_record(records, layer, expert, kind)
            hashes = source["header"]["meta"]["tensor_sha256"]
            digest.update(f"{name} {hashes[name]} {hashes[record['sign_in']]}\n".encode())
            if override is not None:
                scales = override_scales(name, source, record, override)
                digest.update(f"srow {hashlib.sha256(scales.tobytes()).hexdigest()}\n".encode())
    return digest.hexdigest()


def recorded_inputs(path):
    """A shard's recorded inputs (INPUTS_KEY), None when its header has none."""
    with path.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        return json.loads(stream.read(length)).get(SAFETENSORS_METADATA, {}).get(INPUTS_KEY)


def layer_bytes(records, layer, override=None):
    """The bytes of layer_tensors' tensors, in their order, a record at a time (each from its own file)."""
    part = lambda source, record, name, dtype: numpy.frombuffer(  # noqa: E731
        os.pread(source["handle"], record["parts"][name][1], source["payload"] + record["parts"][name][0]),
        dtype=dtype)
    for expert in range(EXPERTS):
        for kind in ("gate_up", "down"):
            name, source, record = checked_record(records, layer, expert, kind)
            rows, columns = record["shape"]
            words = fitq_file.stream_words(record["code"])
            grid = part(source, record, "streams", numpy.uint32).reshape(rows // TILE, columns // TILE, words)
            row_scales = numpy.float32(record["unit"]) * (
                part(source, record, "s_row", numpy.float16).astype(numpy.float32) if override is None else
                override_scales(name, source, record, override))
            out_signs = signs_as_halves(part(source, record, "out_signs", numpy.uint32), rows)
            in_signs = signs_as_halves(part(source, source["tensors"][record["sign_in"]], "bits", numpy.uint32),
                                       columns).tobytes()
            for _, first in MATRICES[kind]:
                outputs = rows // len(MATRICES[kind])
                yield numpy.ascontiguousarray(grid[first // TILE:(first + outputs) // TILE].transpose(1, 0, 2))
                yield in_signs
                yield out_signs[first:first + outputs]
                yield row_scales[first:first + outputs]
                yield struct.pack("<I", MARKER)


def write_shard(path, tensors, pieces, inputs):
    """One safetensors file: its inputs (INPUTS_KEY) and tensors (key, dtype, shape, byte count) in order, the header
    padded to 8 bytes, then the pieces' bytes (each the byte count of its tensor). Its temporary file is removed on
    any failure or interrupt, never left to block a later run."""
    entries, offset = {SAFETENSORS_METADATA: {INPUTS_KEY: inputs}}, 0
    for key, dtype, shape, count in tensors:
        entries[key] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + count]}
        offset += count
    header = json.dumps(entries, separators=(",", ":")).encode()
    header += b" " * (-len(header) % SAFETENSORS_ALIGNMENT)
    temporary = path.with_name(path.name + TEMPORARY_SUFFIX)
    stream = temporary.open("xb")
    try:
        with stream:
            stream.write(struct.pack("<Q", len(header)) + header)
            for (key, _, _, count), piece in zip(tensors, pieces, strict=True):
                data = memoryview(piece).cast("B")
                if len(data) != count:
                    raise fitq_file.FitqError(f"{key}: {len(data)} bytes, its header {count}")
                stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.rename(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def native_pack(models):
    """The native pack every input's records come from ({PACK_KEYS} of each meta.model, or of a FITQ base's fitq
    entry), None when none records it; two packs, or a recorded one with one that records none, are refused."""
    identities = {tuple(model.get(key) for key in PACK_KEYS) for model in models}
    if identities == {(None, None)}:
        print("fitq_sidecar.py: no input records its native pack (written before the record): not checked")
        return None
    if len(identities) != 1:
        raise fitq_file.FitqError(f"inputs of different native packs ({', '.join(PACK_KEYS)}): "
                                  f"{sorted(identities, key=str)}; one checkpoint a sidecar")
    return dict(zip(PACK_KEYS, identities.pop()))


def numbers(text):
    out = []
    for piece in filter(None, text.split(",")):
        first, _, last = piece.partition("-")
        out.extend(range(int(first), int(last or first) + 1))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fitq", required=True, action="append", help="more: each record from the last holding it")
    parser.add_argument("--out", required=True, type=pathlib.Path)
    parser.add_argument("--payload", action="store_true", help="check every record's sha256 first")
    parser.add_argument("--layers", default=f"0-{LAYERS - 1}")
    parser.add_argument("--base", type=pathlib.Path, help="the EXL3 checkpoint of the other layers")
    parser.add_argument("--selection", type=pathlib.Path, help="gate_up choices from fitq_allocate.py")
    parser.add_argument("--srow", type=pathlib.Path, help="float32 row scales of every record of --srow-index")
    parser.add_argument("--srow-index", type=pathlib.Path, help="its records (fitq_index.py)")
    arguments = parser.parse_args()
    if (arguments.srow is None) != (arguments.srow_index is None):
        parser.error("--srow and --srow-index go together")
    layers = numbers(arguments.layers)
    if sorted(set(layers)) != layers or not set(layers) <= set(range(LAYERS)) or (
            len(layers) != LAYERS and arguments.base is None):
        parser.error(f"--layers {arguments.layers}: distinct layers of 0-{LAYERS - 1}; with fewer than all, --base")
    sources = []
    for path in arguments.fitq:
        header, payload, _ = fitq_file.read_header(path)
        if arguments.selection is not None and fitq_file.check_records(header["tensors"]):
            raise fitq_file.FitqError(f"{path}: selection requires packed and signs records only")
        if arguments.payload:
            fitq_file.check_payload(path, header, payload)
        sources.append({"path": path, "header": header, "tensors": header["tensors"], "payload": payload})
    base_quantization = None if arguments.base is None else json.loads(
        (arguments.base / "quantization_config.json").read_text())
    base_fitq = [] if base_quantization is None else [base_quantization.get("fitq")]
    if base_fitq == [None]:
        print(f"--base {arguments.base}: an EXL3 checkpoint, no native pack recorded: not checked")
    pack = native_pack([source["header"]["meta"].get("model", {}) for source in sources] +
                       [entry for entry in base_fitq if entry is not None])
    records = joined(sources)
    if arguments.selection is not None:
        selection = arguments.selection.read_bytes()
        select_gate_up(records, sources, layers, json.loads(selection, object_pairs_hook=fitq_file.unique_object))
    override = None if arguments.srow is None else srow_override(arguments.srow, arguments.srow_index)
    if override is not None:  # every record checked before a shard is written
        for layer, expert, kind in itertools.product(layers, range(EXPERTS), MATRICES):
            override_scales(*checked_record(records, layer, expert, kind), override)
    for source in sources:
        source["handle"] = os.open(source["path"], os.O_RDONLY)
    arguments.out.mkdir(exist_ok=True)
    for layer in range(LAYERS):  # an earlier run's interrupted shard
        (arguments.out / (SHARD.format(layer=layer) + TEMPORARY_SUFFIX)).unlink(missing_ok=True)
    weight_map, storage = {}, {}
    for layer in layers:
        shard = SHARD.format(layer=layer)
        listed = list(layer_tensors(records, layer))
        for key, *_ in listed:
            weight_map[key] = shard
        for expert in range(EXPERTS):
            for kind in ("gate_up", "down"):
                record = records[RECORD.format(layer=layer, expert=expert, kind=kind)][1]
                for matrix, _ in MATRICES[kind]:
                    storage[f"layers.{layer}.ffn.experts.{expert}.{matrix}"] = {
                        "quant_format": "exl3", "bits_per_weight": CODES[record["code"]],
                        "codebook": CODEBOOKS[record["rot_in"]]}
        path, inputs = arguments.out / shard, layer_inputs(records, layer, override)
        if path.is_symlink() or path.exists():
            if path.is_symlink() or recorded_inputs(path) != inputs:
                sys.exit(f"{path}: not this layer's shard of these inputs (another FITQ file's, an older sidecar's or "
                         "a base's link): remove it to write the layer")
        else:
            write_shard(path, listed, layer_bytes(records, layer, override), inputs)
        print(f"layer {layer}: {shard}", flush=True)
    for source in sources:
        os.close(source["handle"])
    if arguments.base is not None:  # the other layers' routed experts, as the base checkpoint holds them
        routed = re.compile(r"layers\.(\d+)\.ffn\.experts\.\d+\.")
        base_map = json.loads((arguments.base / "model.safetensors.index.json").read_text())["weight_map"]
        base_storage = base_quantization["tensor_storage"]
        for key, shard in base_map.items():
            match = routed.match(key)
            if match is None or int(match[1]) >= LAYERS or int(match[1]) in layers:
                continue
            weight_map[key] = shard
            if not (arguments.out / shard).is_symlink():
                (arguments.out / shard).symlink_to((arguments.base / shard).resolve())
        for prefix, entry in base_storage.items():
            match = routed.match(prefix + ".")
            if match is not None and int(match[1]) < LAYERS and int(match[1]) not in layers:
                storage[prefix] = entry
    named = lambda value: value[0] if len(value) == 1 else value  # noqa: E731 (one file: its values as before)
    source = {"fitq": named([pathlib.Path(path).name for path in arguments.fitq]),
              "weights_sha256": named([source["header"]["meta"]["weights_sha256"] for source in sources]),
              "signature": named([source["header"]["meta"]["signature"] for source in sources]), "layers": layers,
              "base": None if arguments.base is None else str(arguments.base.resolve()), **(pack or {})}
    if arguments.selection is not None:
        source["selection_sha256"] = hashlib.sha256(selection).hexdigest()
    if override is not None:
        with arguments.srow.open("rb") as stream:
            source["srow"] = {"file": arguments.srow.name, "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                              "index": arguments.srow_index.name}
    (arguments.out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"fitq": source}, "weight_map": weight_map}, indent=1) + "\n")
    (arguments.out / "quantization_config.json").write_text(
        json.dumps({"fitq": source, "tensor_storage": storage}, indent=1) + "\n")
    print(f"{arguments.out}: {len(weight_map)} tensors, FITQ layers {arguments.layers}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
