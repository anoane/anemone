#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Encode DeepSeek-V4.1-Flash's routed experts from the native pack into a FITQ file (fitq_file.py's container,
FORMAT.md of FITQ 1.0), on the cards (tools/convert/fitq_trellis.cu through ctypes, built beforehand with nvcc).

    fitq_encode.py --pack <native .anemone> --out <file.fitq> [--layers 0-39] [--narrow 18-22] [--middle L] [--keep 16]
                   [--plan PLAN] [--devices 0,1,2,3,4] [--budget-seconds N] [--library <libfitq_trellis_cuda.so>]
                   [--stats <DIAG_MOE_STATS dump>] [--sign-seed N]

Each routed expert e of layer l is two packed records (FORMAT.md 8.2): layers.<l>.ffn.experts.<e>.gate_up [2 I, D]
(w1's rows, then w3's) and .down [D, I]; t3 (3 bits) on every layer, t2 on the --narrow layers (the 2.9 bpw EXL3
map's K2 layers), t2p5 on the --middle layers (none by default); rot_in = rot_out = 128 (the engine's H128 on both sides; FORMAT.md 7.2 allows any power of two
dividing the side). --plan names each (layer, kind)'s code instead, and only those records are encoded (a partial
file, for fitq_sidecar.py to join with others): ';'-separated entries '<layers>:<code>' (both kinds) or
'<layers>:<kind>=<code>[,<kind>=<code>]', say '0-8,10-21:gate_up=t2p5;22,27:t3'; --layers, --narrow and --middle
are then unused. Input signs: one vector a layer for every gate_up (L<l>.in.ffn.experts.gate_up), one a down
(L<l>.in.ffn.experts.<e>.down); output signs a record's own. Signs are drawn from sha256(seed, record name), so a
rerun gives the same bits (--sign-seed: another draw, an equally good encode). Rows: s_row = fp16(RMS of the
rotated row); values: the tail-biting beam search of fitq_trellis.cu (keep windows a step) on w / (unit s_row) +
centre, the code type's default unit. --stats: each value's squared error weighted by its input column's
sensitivity, the engine's own capture of the routed inputs (fitq_moe_stats.py sensitivity_weights: an expert's
route-weighted mean squares in the rotated basis); else plain.

The file is laid out from the records before any search (fitq_file.FitqWriter) and the parts land at their offsets
as experts finish, one process a card pulling (layer, expert) items; each finished record's sha256 goes to
<out>.done (one JSON line a record), so a later run resumes where a lease ended, the same recipe alone (a header
meta of another seed, plan or converter refused). --budget-seconds: no new item after it. When every record is
done, the header gets its hashes. The meta's model names the native pack by its header digest and size
(pack_header_digest, pack_bytes: the checkpoint the records come from), which fitq_sidecar.py carries and
make_virtual_pack.py checks against its --native. Not part of the engine: a converter (numpy).
"""
import argparse
import ctypes
import hashlib
import json
import multiprocessing
import os
import pathlib
import subprocess
import sys
import time

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "convert"))
sys.path.insert(1, str(pathlib.Path(__file__).resolve().parent))  # fitq_moe_stats (--stats), under python -I too
import fitq_file  # noqa: E402
import kernel_layouts  # noqa: E402
import make_pack  # noqa: E402

HIDDEN = 5120
INTERMEDIATE = 2304
EXPERTS = 384
LAYERS = 40
ROUTES_PER_TOKEN = 6
ROTATION = 128
SIGN_SEED = 20261205
EXPERT_WEIGHT = "layers.{layer}.ffn.experts.{expert}.{matrix}.weight"
RECORD = "layers.{layer}.ffn.experts.{expert}.{kind}"
GATE_UP_SIGNS = "L{layer}.in.ffn.experts.gate_up"
DOWN_SIGNS = "L{layer}.in.ffn.experts.{expert}.down"
NAMES = {"layers": "layers.", "experts": "ffn.experts", "embedding": "embed.weight", "head": "head.weight"}
WIDE_CODE, MIDDLE_CODE, NARROW_CODE = "t3", "t2p5", "t2"
KINDS = ("gate_up", "down")  # an expert's two records, in the order a call encodes them
DEFAULT_NARROW = "18-22"
DONE_SUFFIX = ".done"
BYTE_BITS = 8
INTEGRITY_KEYS = ("snapshot", "signature", "weights_sha256", "tensor_sha256")  # the writer's, not the recipe's


def numbers(text):
    """'0-3,7' -> [0, 1, 2, 3, 7]"""
    out = []
    for piece in filter(None, text.split(",")):
        first, _, last = piece.partition("-")
        out.extend(range(int(first), int(last or first) + 1))
    return out


def sign_bits(name, count, seed=None):
    """A record's sign vector: count bits from sha256(seed, name) (seed: SIGN_SEED unless given), FORMAT.md 5.5's
    layout (bit i of word i / 32, 1 = times -1), as little-endian uint32 words."""
    seed = int.from_bytes(hashlib.sha256(f"{SIGN_SEED if seed is None else seed}:{name}".encode()).digest()[:8],
                          "little")
    bits = numpy.random.default_rng(seed).integers(0, 2, count, dtype=numpy.uint8)
    return numpy.packbits(bits, bitorder="little").view(numpy.uint32)


def code_of(layer, narrow, middle):
    return NARROW_CODE if layer in narrow else MIDDLE_CODE if layer in middle else WIDE_CODE


def plan_of(text, layers, narrow, middle):
    """{(layer, kind): code} of the records to encode, by layer then KINDS: --plan's (see the module's text), else
    every kind of the layers at code_of's code. A (layer, kind) given twice, an unknown kind or code is refused."""
    if not text:
        return {(layer, kind): code_of(layer, narrow, middle) for layer in layers for kind in KINDS}
    plan = {}
    for entry in filter(None, text.split(";")):
        chosen, _, codes = entry.partition(":")
        pairs = [part.partition("=") for part in codes.split(",")]
        named = {kind: code for kind, _, code in pairs} if all(equals for _, equals, _ in pairs) else \
            dict.fromkeys(KINDS, codes)
        for layer in numbers(chosen):
            for kind, code in named.items():
                if kind not in KINDS or code not in (WIDE_CODE, MIDDLE_CODE, NARROW_CODE) or (layer, kind) in plan \
                        or not 0 <= layer < LAYERS:
                    raise ValueError(f"--plan {entry!r}: layer {layer} {kind}={code}: a layer of 0-{LAYERS - 1} "
                                     f"once a kind, kinds {', '.join(KINDS)}, codes {NARROW_CODE}, {MIDDLE_CODE}, "
                                     f"{WIDE_CODE}")
                plan[(layer, kind)] = code
    return dict(sorted(plan.items(), key=lambda item: (item[0][0], KINDS.index(item[0][1]))))


def records_of(plan, experts, keep, rot_in=None):
    """rot_in: a kind's input rotation block (default ROTATION)"""
    rot_in = {kind: ROTATION for kind in KINDS} | (rot_in or {})
    records = {}
    for layer in sorted({layer for layer, _ in plan}):
        if (layer, "gate_up") in plan:
            records[GATE_UP_SIGNS.format(layer=layer)] = {"kind": "signs", "layer": layer, "role": "signs",
                                                          "shape": [HIDDEN], "n": HIDDEN, "block": rot_in["gate_up"]}
        for expert in experts:
            if (layer, "down") in plan:
                records[DOWN_SIGNS.format(layer=layer, expert=expert)] = {
                    "kind": "signs", "layer": layer, "role": "signs", "shape": [INTERMEDIATE], "n": INTERMEDIATE,
                    "block": rot_in["down"]}
            for kind, shape, sign_in in (("gate_up", [2 * INTERMEDIATE, HIDDEN], GATE_UP_SIGNS.format(layer=layer)),
                                         ("down", [HIDDEN, INTERMEDIATE],
                                          DOWN_SIGNS.format(layer=layer, expert=expert))):
                if (layer, kind) not in plan:
                    continue
                code = plan[(layer, kind)]
                records[RECORD.format(layer=layer, expert=expert, kind=kind)] = {
                    "kind": "packed", "layer": layer, "role": "experts", "shape": shape, "code": code,
                    "effort": f"beam{keep}", "unit": fitq_file.DEFAULT_UNITS[code],
                    "centre": fitq_file.CODE_TYPES[code]["centre"], "L": fitq_file.CODE_TYPES[code]["L"],
                    "kS": fitq_file.CODE_TYPES[code]["kS"], "V": fitq_file.CODE_TYPES[code]["V"],
                    "rot_in": rot_in[kind], "rot_out": ROTATION, "sign_in": sign_in}
    return records


def codes_of(plan):
    """The recipe's codes: a layer's code, or its kinds' when they differ or one is left out."""
    out = {}
    for (layer, kind), code in plan.items():
        out.setdefault(str(layer), {})[kind] = code
    return {layer: codes["gate_up"] if len(codes) == len(KINDS) and len(set(codes.values())) == 1 else codes
            for layer, codes in out.items()}


PACK_KEYS = ("pack_header_digest", "pack_bytes")  # meta.model's native pack (pack_identity); a file before has neither


def pack_identity(path):
    """The native pack's header digest and size, from its checked header (make_pack.read_pack_tables)."""
    header = make_pack.read_pack_tables(path)[0]
    return dict(zip(PACK_KEYS, (header["header_digest"], header["file_byte_count"])))


def converter_of(source_commit):
    """The converter's commit from its tree's git, or --source-commit for a copy outside one."""
    root = pathlib.Path(__file__).resolve().parents[4]
    git = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "tools/convert",
                            "tools/models/deepseek_v41_flash/convert"], capture_output=True,
                           text=True).stdout if git.returncode == 0 else ""
    commit = source_commit or git.stdout.strip() or "unknown"
    return {"commit": commit, "dirty": bool(dirty.strip())}


def meta_of(arguments, plan):
    """The file's meta."""
    return {"names": NAMES, "activation_route": "a8", "num_experts": EXPERTS, "experts_per_token": ROUTES_PER_TOKEN,
            "partial": {"layers": sorted({layer for layer, _ in plan})}, "seeds": {"rotation": SIGN_SEED},
            "rotation": {"in": ROTATION, "out": ROTATION},
            "converter": converter_of(arguments.source_commit),
            "recipe": {"tool": "anemone tools/models/deepseek_v41_flash/convert/fitq_encode.py",
                       "keep": arguments.keep,
                       "codes": codes_of(plan),
                       "row_scale": "fp16 RMS of the rotated row",
                       "search": "tail-biting beam, " + (f"sensitivity-weighted MSE ({pathlib.Path(arguments.stats).name}, "
                                                         "the engine's DIAG_MOE_STATS capture)" if arguments.stats else
                                                         "plain MSE"),
                       "holds": "routed experts only (the rest of the model from the native pack)"},
            "model": {"model_type": "deepseek_v41", "source": pathlib.Path(arguments.pack).name,
                      **pack_identity(arguments.pack)}}


def stored_meta(path):
    """a FITQ file's meta as its header holds it, the writer's integrity keys left out"""
    with open(path, "rb") as handle:
        length = fitq_file.PREFIX.unpack(handle.read(fitq_file.PREFIX.size))[2]
        meta = json.loads(handle.read(length).rstrip(fitq_file.HEADER_PAD))["meta"]
    return {key: value for key, value in meta.items() if key not in INTEGRITY_KEYS}


def differences(stored, wanted, at=""):
    """two metas' differing keys, dotted, each 'key: stored -> wanted'"""
    if not (isinstance(stored, dict) and isinstance(wanted, dict)):
        return [] if stored == wanted else [f"{at}: {stored} -> {wanted}"]
    return [line for key in sorted(set(stored) | set(wanted))
            for line in differences(stored.get(key), wanted.get(key), f"{at}.{key}" if at else key)]


def created_or_resumed(writer, path):
    """The writer's file created, or resumed when its header's meta is this run's (one recipe a file: another seed,
    code plan or converter would mix its records with this run's) and its size the layout's."""
    if not os.path.exists(path):
        writer.create()
    elif (stored := stored_meta(path)) != (wanted := json.loads(json.dumps(
            {key: value for key, value in writer.meta.items() if key not in INTEGRITY_KEYS}))):
        # before the size: a recipe's change moves the header's length
        sys.exit(f"{path}: another recipe wrote it (one recipe a file): " + "; ".join(differences(stored, wanted)))
    elif os.path.getsize(path) != writer.file_bytes:
        sys.exit(f"{path}: {os.path.getsize(path)} bytes, the layout gives {writer.file_bytes}")


def done_records(path):
    done = {}
    if os.path.exists(path):
        with open(path) as handle:
            for line in handle:
                if line.endswith("\n"):
                    entry = json.loads(line)
                    done[entry["name"]] = entry["sha256"]
    return done


def matrix_bytes(pack, tensors, extents, name):
    tensor = tensors[name]
    if tensor["weight_format"] != kernel_layouts.WEIGHT_FORMAT_E2M1_SCALED:
        raise fitq_file.FitqError(f"{name}: weight format {tensor['weight_format']}, not E2M1_SCALED")
    stored = os.pread(pack, tensor["byte_count"], extents[tensor["extent_index"]]["byte_offset"] +
                      tensor["byte_offset_in_extent"])
    if len(stored) != tensor["byte_count"]:
        raise fitq_file.FitqError(f"{name}: short read")
    return stored


def work(device, arguments, items, counter, lock, writer, deadline):
    lib = ctypes.CDLL(arguments.library)
    lib.fitq_cuda_rows.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_char_p, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.fitq_cuda_matrix.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
                                     ctypes.c_void_p, ctypes.c_void_p]
    lib.fitq_cuda_weights.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    stats = None
    if arguments.stats:
        import fitq_moe_stats  # noqa: E402 (it imports this module)
        stats = fitq_moe_stats.MoeStats(arguments.stats)
    _, extents, _, tensors = make_pack.read_pack_tables(arguments.pack)
    tensors = {tensor["name"].decode(): tensor for tensor in tensors}
    places = {}
    for size in (HIDDEN, INTERMEDIATE):
        code_places, scale_places = kernel_layouts.e2m1_places_of(size)
        places[size] = (numpy.ascontiguousarray(code_places, dtype=numpy.int32),
                        numpy.ascontiguousarray(scale_places, dtype=numpy.int32))
    pack = os.open(arguments.pack, os.O_RDONLY)
    out = os.open(arguments.out, os.O_WRONLY)
    log = open(arguments.out + DONE_SUFFIX, "a")
    while time.time() < deadline:
        with lock:
            index = counter.value
            counter.value += 1
        if index >= len(items):
            break
        layer, expert = items[index]
        started = time.time()
        report = {}
        for kind, matrices, rows, columns in (("gate_up", ("w1", "w3"), 2 * INTERMEDIATE, HIDDEN),
                                              ("down", ("w2",), HIDDEN, INTERMEDIATE)):
            if (layer, kind) not in arguments.plan:
                continue
            name = RECORD.format(layer=layer, expert=expert, kind=kind)
            record = writer.tensors[name]
            sign_in = sign_bits(record["sign_in"], columns)
            code_places, scale_places = places[columns]
            for part, matrix in enumerate(matrices):
                stored = matrix_bytes(pack, tensors, extents,
                                      EXPERT_WEIGHT.format(layer=layer, expert=expert, matrix=matrix))
                status = lib.fitq_cuda_rows(device, rows, columns, part * (rows // len(matrices)),
                                            rows // len(matrices), stored, len(stored), code_places.ctypes.data,
                                            scale_places.ctypes.data, sign_in.ctypes.data)
                if status:
                    raise RuntimeError(f"card {device}: {name}: CUDA error {status}")
            weights = fitq_moe_stats.sensitivity_weights(stats, layer, expert, kind) if stats else None
            status = lib.fitq_cuda_weights(device, columns if stats else 0,
                                           weights.ctypes.data if stats else None)
            if status:
                raise RuntimeError(f"card {device}: {name}: CUDA error {status}")
            sign_out = sign_bits(name + ".out", rows)
            words = numpy.zeros(rows * columns // fitq_file.TILE_SIDE ** 2 * fitq_file.stream_words(record["code"]),
                                dtype=numpy.uint32)
            row_scales = numpy.zeros(rows, dtype=numpy.uint16)
            sse = ctypes.c_double()
            status = lib.fitq_cuda_matrix(device, record["kS"], arguments.keep, rows, columns, sign_out.ctypes.data,
                                          record["unit"], record["centre"], words.ctypes.data,
                                          row_scales.ctypes.data, ctypes.byref(sse))
            if status:
                raise RuntimeError(f"card {device}: {name}: CUDA error {status}")
            digest = writer.write_parts(out, name, {"streams": words.tobytes(), "s_row": row_scales.tobytes(),
                                                    "out_signs": sign_out.tobytes()})
            log.write(json.dumps({"name": name, "sha256": digest, "sse_units": sse.value}) + "\n")
            log.flush()
            report[kind] = sse.value / (rows * columns)
        errors = " ".join(f"{kind} {error:.4f}" for kind, error in report.items())
        print(f"card {device}: layer {layer} expert {expert}: mean squared error (units^2) {errors}, "
              f"{time.time() - started:.2f} s", flush=True)
    os.close(out)
    os.close(pack)
    log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pack", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--layers", default=f"0-{LAYERS - 1}")
    parser.add_argument("--narrow", default=DEFAULT_NARROW)
    parser.add_argument("--middle", default="", help="layers at t2p5")
    parser.add_argument("--plan", default="", help="each (layer, kind)'s code, those records only (the module's text)")
    parser.add_argument("--experts", default=f"0-{EXPERTS - 1}", help="a test's subset (the file is partial)")
    parser.add_argument("--keep", type=int, default=16)
    parser.add_argument("--devices", default="0")
    parser.add_argument("--budget-seconds", type=float, default=float("inf"))
    parser.add_argument("--library", required=True)
    parser.add_argument("--source-commit", help="the converter's commit, for a copy outside its git tree")
    parser.add_argument("--stats", help="a DIAG_MOE_STATS dump: sensitivity-weighted search (fitq_moe_stats.py)")
    parser.add_argument("--sign-seed", type=int, default=SIGN_SEED, help="the signs' seed (the file's seeds.rotation)")
    arguments = parser.parse_args()
    globals()["SIGN_SEED"] = arguments.sign_seed  # sign_bits's, before the workers fork
    layers, experts = numbers(arguments.layers), numbers(arguments.experts)
    narrow, middle = set(numbers(arguments.narrow)), set(numbers(arguments.middle))
    if narrow & middle:
        parser.error(f"--narrow and --middle share layers {sorted(narrow & middle)}")
    try:
        arguments.plan = plan_of(arguments.plan, layers, narrow, middle)
    except ValueError as error:
        parser.error(str(error))
    layers = sorted({layer for layer, _ in arguments.plan})
    writer = fitq_file.FitqWriter(arguments.out, records_of(arguments.plan, experts, arguments.keep),
                                  meta_of(arguments, arguments.plan))
    created_or_resumed(writer, arguments.out)
    done = done_records(arguments.out + DONE_SUFFIX)
    out = os.open(arguments.out, os.O_WRONLY)  # the sign vectors: drawn, not searched
    with open(arguments.out + DONE_SUFFIX, "a") as log:
        for name, record in writer.tensors.items():
            if record["kind"] == "signs" and name not in done:
                digest = writer.write_parts(out, name, {"bits": sign_bits(name, record["n"]).tobytes()})
                log.write(json.dumps({"name": name, "sha256": digest}) + "\n")
    os.close(out)
    done = done_records(arguments.out + DONE_SUFFIX)
    items = [(layer, expert) for layer in layers for expert in experts
             if any(RECORD.format(layer=layer, expert=expert, kind=kind) not in done
                    for kind in KINDS if (layer, kind) in arguments.plan)]
    print(f"{len(items)} experts to encode of {len(layers) * len(experts)}", flush=True)
    deadline = time.time() + arguments.budget_seconds
    context = multiprocessing.get_context("fork")
    counter, lock = context.Value("l", 0, lock=False), context.Lock()
    workers = [context.Process(target=work, args=(int(device), arguments, items, counter, lock, writer, deadline))
               for device in arguments.devices.split(",")]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    failed = [worker.exitcode for worker in workers if worker.exitcode]
    done = done_records(arguments.out + DONE_SUFFIX)
    missing = sorted(set(writer.tensors) - set(done))
    if failed or missing:
        print(f"not finished: {len(missing)} records left" + (f", worker exits {failed}" if failed else ""))
        return 1
    writer.finish(done)
    print(f"{arguments.out}: finished, {len(done)} records, {writer.file_bytes} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
