#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Encode DeepSeek-V4.1-Flash's routed experts of some layers as an EXL3 checkpoint (the mul1 codebook, whole widths K
2 to 4) with block LDLQ, the input Hessians from the engine's own capture of each layer's routed rows
(DIAG_MOE_ROWS, as fitq_ldlq.py reads them).

    exl3_ldlq.py --pack <native .anemone> --out <folder> (--rows <layer>:<dump> | --rows-dir <folder>) [...]
                 --library <libexl3_encode.so> [--layers 0-39] [--widths 0-39:3,18-22:2] [--base <EXL3 checkpoint>]
                 [--devices 0,0,1,1] [--group 16] [--shrink 1] [--damp 0.01] [--prior-rows 256] [--most-rows 131072]
                 [--deadline T] [--source-commit COMMIT] [--experts 0-383]

A matrix W [outputs][inputs] is stored as W = diag(svh) H128 Q H128 diag(suh), Q its codebook values: suh and svh (F16)
hold random signs (sign_bits) times the matrix's column and row RMS, each 128 x 128 block then brought to one RMS
(scales_of), svh over UNITS[K], the RMS the search's targets have. w1 and w3 (gate and up) read the same rows: one
search, one suh. H of an expert's inputs is the exact sum of w^2 x x^T over its routed rows (w its route weight, x the
FFN input; for w2, down, the SwiGLU product of the native w1 and w3), formed on the card (ozaki_cuda_input_gram,
ozaki_cuda_down_gram), gate and up's blended with the layer's mean, n / (n + prior rows) the expert's own; a ridge of
max(damp, a / (1 - a)) times the mean diagonal, a = C K / (K + n), --shrink C, K the inputs, n Kish's effective rows
(gate and up's plus the prior rows). In Q's basis H = M D M^T, M unit upper triangular in 16-input blocks
(ozaki_cuda_factor); exl3_cuda_ldlq searches each block of inputs in turn, its targets the values less the earlier
blocks' errors times M. Then each output row's svh is refitted in closed form against H (fitq_ldlq.refit). An expert
without rows: gate and up on the layer's mean, down with H = I. The same bits on every card.

--out holds layer-<LL>.safetensors a layer (<name>.part until its last matrix, its room reserved when it is begun; its
header's metadata the recipe: the converter, the library, the pack, the rows' files and a hash of their content, every
setting) and a .done log with a line a record (layer, expert, gate_up or down): its sha256, routed rows, ridge, and the
H-weighted error over the values' energy before and after the refit. A rerun with the same recipe encodes the records
the log lacks; another recipe is refused. When the chosen layers are finished the folder becomes an EXL3 checkpoint of
the layers it holds: model.safetensors.index.json and quantization_config.json. --base: the routed experts of the other
layers come from this EXL3 checkpoint (another folder of this tool's too), its shards linked as base-<name>.
make_hybrid.py and make_virtual_pack.py take the folder from there; a later run may add layers to it.

--devices: a worker process a named card; a card named twice prepares one call's Hessians while the other's search
runs. --group: the experts a call searches together. --deadline (unix seconds): a worker starts no call its card's
measured seconds a record project past it. OPENBLAS_NUM_THREADS must be fitq_ldlq.BLAS_THREADS (part of the recipe).
"""
import argparse
import collections
import ctypes
import hashlib
import json
import multiprocessing
import os
import pathlib
import re
import shutil
import struct
import sys
import time

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fitq_encode  # noqa: E402
import fitq_ldlq  # noqa: E402
import fitq_verify  # noqa: E402
import make_pack  # noqa: E402

HIDDEN, INTERMEDIATE, EXPERTS = fitq_encode.HIDDEN, fitq_encode.INTERMEDIATE, fitq_encode.EXPERTS
KINDS = {"gate_up": (("w1", "w3"), HIDDEN), "down": (("w2",), INTERMEDIATE)}  # a record's matrices and inputs
ROTATION, BLOCK = fitq_encode.ROTATION, fitq_ldlq.BLOCK
TILE = BLOCK * BLOCK
STATES = 65536  # exl3_encode_reference.h EXL3_ENCODE_STATES
MUL1 = 2  # exl3_encode_codebook's EXL3_ENCODE_MUL1
MUL1_MULTIPLIER = 0x83DCD12D  # a matrix's mul1 marker
UNITS = {2: 1.00, 3: 0.96, 4: 0.94}  # the targets' RMS of the least error over its square on Gaussian tiles, a K
SCALE_ROUNDS = 12  # scales_of's alternations between a block row's and a block column's factors
LEAST_SHARE = 1e-6  # a row's or column's mean square over the matrix's at least
MATRIX_SIGNS = fitq_encode.RECORD + ".exl3.{side}"  # sign_bits' names
LAYER_FILE = "layer-{layer:02d}.safetensors"
LAYER_FILES = re.compile(r"layer-(\d+)\.safetensors")
PART_SUFFIX = ".part"
NEW_SUFFIX = ".new"  # a .part whose room and header are not complete yet
CONTENT_ROWS = 4096  # rows_content's rows a file
BASE_LINK = "base-{shard}"  # a base's shard in the folder: never a layer file's name, which the base may use too
ROUTED_EXPERT = re.compile(r"(layers\.(\d+)\.ffn\.experts\.\d+\.w[123])\.\w+")
INDEX_FILE, QUANTIZATION_FILE = "model.safetensors.index.json", "quantization_config.json"

Prepared = collections.namedtuple("Prepared", ("blocks", "suh", "svh"))  # a record's, beside its values and factor


def ring_places():
    """[output][input] of a 16 x 16 tile -> its ring position (exl3_ldlq_reference.h)"""
    places = numpy.empty((BLOCK, BLOCK), dtype=numpy.int64)
    for position in range(TILE):
        lane, place = divmod(position, 8)
        places[lane // 4 + 8 * (place >> 2 & 1), lane % 4 * 2 + (place & 1) + 8 * (place >> 1 & 1)] = position
    return places


RING_PLACES = ring_places()


def widths_of(text):
    """'0-39:3,18-22:2' -> {layer: K}, a later entry over an earlier one"""
    widths = {}
    for layers, _, bits in (entry.partition(":") for entry in text.split(",")):
        if bits not in map(str, UNITS):
            raise ValueError(f"--widths {text}: layers:K, K one of {', '.join(map(str, UNITS))}")
        widths.update(dict.fromkeys(fitq_encode.numbers(layers), int(bits)))
    return widths


def turned(values):
    """the last axis's 128-blocks times H128 (its own inverse), in the values' precision"""
    matrix = fitq_ldlq.HADAMARD64 if values.dtype == numpy.float64 else fitq_ldlq.HADAMARD
    return (values.reshape(-1, ROTATION) @ matrix).reshape(values.shape)


def turned_both(values):
    return turned(turned(values).T).T


def scales_of(weights):
    """(suh [inputs], svh [outputs]) of W [outputs][inputs] without signs: the rows' RMS, the columns' of what is left,
    then a factor a block row and a block column that bring the 128 x 128 blocks' mean squares to 1"""
    squares, (outputs, inputs) = weights * weights, weights.shape
    rows = squares.mean(1, dtype=numpy.float64)
    rows = numpy.maximum(rows, max(LEAST_SHARE * rows.mean(), numpy.finfo(numpy.float32).tiny))
    squares /= rows[:, None].astype(numpy.float32)
    columns = squares.mean(0, dtype=numpy.float64)
    columns = numpy.maximum(columns, max(LEAST_SHARE * columns.mean(), numpy.finfo(numpy.float32).tiny))
    squares /= columns.astype(numpy.float32)
    blocks = squares.reshape(outputs // ROTATION, ROTATION, inputs // ROTATION, ROTATION).mean(
        (1, 3), dtype=numpy.float64) + LEAST_SHARE
    block_rows, block_columns = numpy.ones(len(blocks)), numpy.ones(blocks.shape[1])
    for _ in range(SCALE_ROUNDS):
        block_rows *= (blocks / block_rows[:, None] / block_columns).mean(1)
        block_columns *= (blocks / block_rows[:, None] / block_columns).mean(0)
    return (numpy.sqrt(columns * numpy.repeat(block_columns, ROTATION)),
            numpy.sqrt(rows * numpy.repeat(block_rows, ROTATION)))


def prepared(weights, hessian, signs, unit, factored, values, factor):
    """A record's search inputs from W [outputs][inputs] and its inputs' Hessian (float64 in the natural basis; None:
    I in the search's) into values and factor: suh as stored, svh before the refit. factored(H, M): M D M^T = H plus the
    ridge, M into place, D's factors returned."""
    suh, svh = scales_of(weights)
    suh = (suh * signs[0]).astype(numpy.float16)
    svh = (svh * signs[1] / unit).astype(numpy.float32)
    values[:] = turned_both(weights / svh[:, None] / suh.astype(numpy.float32))
    if hessian is None:
        factor[:] = numpy.eye(len(factor), dtype=numpy.float32)
        blocks = numpy.broadcast_to(numpy.eye(BLOCK, dtype=numpy.float32), (len(factor) // BLOCK, BLOCK, BLOCK))
    else:
        scale = suh.astype(numpy.float64)
        blocks = factored(numpy.ascontiguousarray(turned_both(hessian * scale[:, None] * scale)), factor)
    return Prepared(blocks, suh, svh)


def decoded(states, codebook):
    """Q [outputs][inputs] of states [inputs / 16][outputs / 16][256]"""
    blocks, row_tiles, _ = states.shape
    return codebook[states[:, :, RING_PLACES]].transpose(1, 2, 0, 3).reshape(row_tiles * BLOCK, blocks * BLOCK)


def packed(states, bits):
    """the trellis int16 [inputs / 16][outputs / 16][16 K]: each state's low K bits in ring order, the first the
    highest of a 32-bit word"""
    symbols = (states[..., None] >> numpy.arange(bits - 1, -1, -1, dtype=numpy.uint16) & 1).astype(numpy.uint8)
    words = numpy.packbits(symbols.reshape(*states.shape[:2], TILE * bits), axis=-1).view(">u4")
    return numpy.ascontiguousarray(words.astype("<u4")).view("<i2")


def stored(record, values, factor, states, codebook, bits, matrices):
    """({matrix: {part: array}} of a searched record, the proxy error before and after): svh refitted row by row in the
    natural outputs' basis"""
    natural = [turned(numpy.ascontiguousarray(matrix.T)).T for matrix in (values, decoded(states, codebook))]
    ratio, before, after = fitq_ldlq.refit(*map(numpy.ascontiguousarray, natural), 0.0, factor, record.blocks)
    svh, words = (record.svh * ratio).astype(numpy.float16), packed(states, bits)
    side = len(svh) // len(matrices)
    return {matrix: {"trellis": numpy.ascontiguousarray(words[:, part * side // BLOCK:(part + 1) * side // BLOCK]),
                     "suh": record.suh, "svh": svh[part * side:(part + 1) * side],
                     "mul1": numpy.array(MUL1_MULTIPLIER, dtype="<u4").view("<i4")}
            for part, matrix in enumerate(matrices)}, before, after


class LayerFile:
    """A layer's safetensors file (its layout fixed by its layer, K and experts) and its .done log."""

    def __init__(self, folder, layer, bits, experts, recipe):
        self.path = pathlib.Path(folder) / LAYER_FILE.format(layer=layer)
        self.part, self.log = (self.path.with_name(self.path.name + suffix)
                               for suffix in (PART_SUFFIX, fitq_encode.DONE_SUFFIX))
        self.recipe, self.places, offset = json.loads(json.dumps(recipe)), {}, 0
        header = {"__metadata__": {"format": "pt", "recipe": json.dumps(recipe, sort_keys=True)}}
        for expert in experts:
            for matrices, inputs in KINDS.values():
                outputs = HIDDEN + INTERMEDIATE - inputs
                for matrix in matrices:
                    for part, kind, size, shape in (
                            ("trellis", "I16", 2, [inputs // BLOCK, outputs // BLOCK, BLOCK * bits]),
                            ("suh", "F16", 2, [inputs]), ("svh", "F16", 2, [outputs]), ("mul1", "I32", 4, [])):
                        name = fitq_encode.EXPERT_WEIGHT.format(layer=layer, expert=expert, matrix=matrix).replace(
                            "weight", part)
                        end = offset + size * int(numpy.prod(shape, dtype=numpy.int64))
                        header[name] = {"dtype": kind, "shape": shape, "data_offsets": [offset, end]}
                        self.places[name], offset = (offset, end), end
        text = json.dumps(header).encode()
        text += b" " * (-len(text) % 8)
        self.head = struct.pack("<Q", len(text)) + text
        self.bytes = len(self.head) + offset

    def begun(self):
        """the records done so far, {name: sha256}; a new file's room is reserved, another recipe's file refused; a log
        line that a full disk or a power cut left unfinished is taken off"""
        path = self.path if self.path.exists() else self.part
        if not path.exists():
            self.log.unlink(missing_ok=True)
            new = self.part.with_name(self.part.name + NEW_SUFFIX)
            try:
                with open(new, "wb") as handle:
                    os.posix_fallocate(handle.fileno(), 0, self.bytes)
                    handle.write(self.head)
            except OSError as error:
                new.unlink(missing_ok=True)
                sys.exit(f"{self.path}: its {self.bytes} bytes cannot be reserved: {error.strerror}")
            os.replace(new, self.part)
        with open(path, "rb") as handle:
            if handle.read(len(self.head)) != self.head:
                sys.exit(f"{path}: another recipe wrote it (one recipe a layer): " + "; ".join(
                    fitq_encode.differences(header_of(path)["__metadata__"].get("recipe"), self.recipe)))
        if self.log.exists():
            os.truncate(self.log, self.log.read_bytes().rfind(b"\n") + 1)
        return fitq_encode.done_records(self.log)

    def write(self, layer, expert, kind, matrices, line):
        digest = hashlib.sha256()
        with open(self.part, "r+b", buffering=0) as handle:
            for matrix, parts in matrices.items():
                for part, array in parts.items():
                    begin, end = self.places[fitq_encode.EXPERT_WEIGHT.format(
                        layer=layer, expert=expert, matrix=matrix).replace("weight", part)]
                    data = array.tobytes()
                    written = os.pwrite(handle.fileno(), data, len(self.head) + begin)
                    if not len(data) == end - begin == written:
                        raise RuntimeError(f"{self.part}: {matrix} {part}: {written} of {end - begin} bytes written")
                    digest.update(data)
            os.fsync(handle.fileno())  # a logged record is on the disk
        with open(self.log, "a") as log:
            log.write(json.dumps({"name": fitq_encode.RECORD.format(layer=layer, expert=expert, kind=kind),
                                  "sha256": digest.hexdigest(), **line}) + "\n")


def header_of(path):
    """a safetensors file's header, its recipe (a layer file's) as an object"""
    with open(path, "rb") as handle:
        header = json.loads(handle.read(struct.unpack("<Q", handle.read(8))[0]))
    metadata = header.setdefault("__metadata__", {})
    if "recipe" in metadata:
        metadata["recipe"] = json.loads(metadata["recipe"])
    return header


def checkpoint_written(folder, base):
    """The folder's index and quantization config: its finished layers, and base's routed experts for the others.
    Returns (its layers, base's)."""
    folder, index, storage, own = pathlib.Path(folder), {}, {}, set()
    for path in sorted(entry for entry in folder.iterdir() if LAYER_FILES.fullmatch(entry.name)):
        header = header_of(path)
        bits = header.pop("__metadata__")["recipe"]["bits"]
        own.add(int(LAYER_FILES.fullmatch(path.name)[1]))
        for name in header:
            index[name] = path.name
            storage[ROUTED_EXPERT.fullmatch(name)[1]] = {"quant_format": "exl3", "bits_per_weight": bits,
                                                         "mul1_multiplier": MUL1_MULTIPLIER}
    others, linked = set(), set()
    if base:
        base = pathlib.Path(base).resolve()
        base_storage = json.loads((base / QUANTIZATION_FILE).read_text())["tensor_storage"]
        for name, shard in json.loads((base / INDEX_FILE).read_text())["weight_map"].items():
            routed = ROUTED_EXPERT.fullmatch(name)
            if routed and int(routed[2]) < fitq_encode.LAYERS and int(routed[2]) not in own:
                index[name], storage[routed[1]] = BASE_LINK.format(shard=shard), base_storage[routed[1]]
                others.add(int(routed[2]))
                linked.add(shard)
    for shard in sorted(linked):
        link = folder / BASE_LINK.format(shard=shard)
        link.unlink(missing_ok=True)
        os.symlink(base / shard, link)
    for name, content in ((INDEX_FILE, {"metadata": {}, "weight_map": index}), (QUANTIZATION_FILE, {
            "quant_method": "exl3", "codebook": "mul1", "tensor_storage": storage})):
        (folder / (name + PART_SUFFIX)).write_text(json.dumps(content, indent=1) + "\n")
        os.replace(folder / (name + PART_SUFFIX), folder / name)
    return sorted(own), sorted(others)


def rows_content(paths):
    """a hash of what the dumps hold: CONTENT_ROWS rows of each, evenly spaced (a layer's 14 GB would take seconds). A
    full capture arena always gives a file of one size, so name and size do not tell two captures apart."""
    digest = hashlib.sha256()
    for rows in (numpy.memmap(path, dtype=fitq_ldlq.ROW_TYPE, mode="r") for path in paths):
        digest.update(rows[numpy.linspace(0, len(rows) - 1, min(CONTENT_ROWS, len(rows))).astype(numpy.int64)])
    return digest.hexdigest()


def rows_recipe(layer, paths, most_rows):
    return dict(fitq_ldlq.rows_identity({layer: paths}, most_rows), content_sha256=rows_content(paths))


class LayerRows(fitq_ldlq.LayerRows):
    """A layer's captured rows and its experts' Hessians in the natural input basis. cache: the route index of these
    rows alone, in a folder named by their content (an interrupted run's stays for the next one)."""

    def __init__(self, layer, paths, arguments, cache):
        folder = pathlib.Path(cache) / rows_content(paths)
        folder.mkdir(exist_ok=True)
        super().__init__(layer, paths, arguments, folder)

    def mean_inputs(self, sample):
        return self.gathered(sample)

    def natural_hessian(self, expert, kind, gate_up, card):
        """(H float64 or None, e's routed rows, the effective rows of its ridge)"""
        library, device = card
        inputs = KINDS[kind][1]
        prior = self.arguments.prior_rows if kind == "gate_up" else 0.0
        rows, weights = self.routed(expert)
        if not len(rows):
            return numpy.array(self.layer_mean, dtype=numpy.float64) if prior else None, 0, prior
        raw, weights = self.gathered(rows, raw=True), numpy.ascontiguousarray(weights, dtype=numpy.float32)
        gram = numpy.empty((inputs, inputs), dtype=numpy.float64)
        if kind == "gate_up":
            status = library.ozaki_cuda_input_gram(device, len(rows), inputs, raw.ctypes.data, weights.ctypes.data,
                                                   fitq_ldlq.OZAKI_OPERAND_BITS, gram.ctypes.data)
        else:  # the native FP4 values are exact in bfloat16: their float32 bits' high halves
            w13 = (numpy.ascontiguousarray(gate_up).view(numpy.uint32) >> 16).astype(numpy.uint16)
            status = library.ozaki_cuda_down_gram(device, len(rows), HIDDEN, inputs, raw.ctypes.data,
                                                  weights.ctypes.data, w13.ctypes.data, fitq_ldlq.SWIGLU_LIMIT,
                                                  fitq_ldlq.OZAKI_OPERAND_BITS, gram.ctypes.data)
        if status:
            raise RuntimeError(f"card {device}: layer {self.layer} expert {expert} {kind}: the Gram: error {status}")
        share = len(rows) / (len(rows) + prior)
        gram *= share / max(float((weights.astype(numpy.float64) ** 2).sum()), fitq_ldlq.TOTAL_LEAST)
        if prior:
            gram += (1.0 - share) * self.layer_mean
        return gram, len(rows), fitq_ldlq.effective_rows(weights) + prior


def loaded(path):
    library = ctypes.CDLL(path)
    pointer, whole = ctypes.c_void_p, ctypes.c_int
    library.ozaki_cuda_input_gram.argtypes = [whole, ctypes.c_long, whole, pointer, pointer, whole, pointer]
    library.ozaki_cuda_down_gram.argtypes = [whole, ctypes.c_long, whole, whole, pointer, pointer, pointer,
                                             ctypes.c_float, whole, pointer]
    library.ozaki_cuda_factor.argtypes = [whole, whole, pointer, ctypes.c_double, whole, pointer, pointer]
    library.exl3_cuda_ldlq.argtypes = [whole, whole, whole, whole, whole, pointer, pointer, pointer]
    library.exl3_encode_codebook.argtypes = [whole, pointer]
    library.exl3_encode_codebook.restype = None
    return library


def work(device, arguments, calls, counter, lock, files, timing):
    library = loaded(arguments.library)
    codebook = numpy.empty(STATES, dtype=numpy.float32)
    library.exl3_encode_codebook(MUL1, codebook.ctypes.data)
    _, extents, _, tensors = make_pack.read_pack_tables(arguments.pack)
    tensors = {tensor["name"].decode(): tensor for tensor in tensors}
    pack = os.open(arguments.pack, os.O_RDONLY)
    rows, finisher = None, None

    def native(layer, expert, kind):
        return fitq_verify.native_weights(pack, tensors, extents, layer, expert, *KINDS[kind])

    def factored(ridge, hessian, factor):
        blocks = numpy.zeros((len(factor) // BLOCK, BLOCK, BLOCK), dtype=numpy.float32)
        status = library.ozaki_cuda_factor(device, len(factor), hessian.ctypes.data, ridge,
                                           fitq_ldlq.OZAKI_FACTOR_BITS, factor.ctypes.data, blocks.ctypes.data)
        if status:
            raise RuntimeError(f"card {device}: the factor: error {status}")
        return blocks

    def searched(layer, kind, batch):
        """a call's Hessians, factors and search; returns its finish (the refit, the writes and the line)"""
        started, bits = time.time(), arguments.widths[layer]
        matrices, inputs = KINDS[kind]
        outputs = len(matrices) * (HIDDEN + INTERMEDIATE - inputs)
        values = numpy.empty((len(batch), outputs, inputs), dtype=numpy.float32)
        factors = numpy.zeros((len(batch), inputs, inputs), dtype=numpy.float32)
        records, lines = [], []
        for index, expert in enumerate(batch):
            gate_up = native(layer, expert, "gate_up")
            hessian, count, effective = rows.natural_hessian(expert, kind, gate_up, (library, device))
            ridge = fitq_ldlq.ridge_of(arguments, inputs, effective)
            signs = [fitq_verify.signs_of(fitq_encode.sign_bits(MATRIX_SIGNS.format(
                layer=layer, expert=expert, kind=kind, side=side), size), size)
                     for side, size in (("in", inputs), ("out", outputs))]
            records.append(prepared(gate_up if kind == "gate_up" else native(layer, expert, kind), hessian, signs,
                                    UNITS[bits], lambda *matrix, ridge=ridge: factored(ridge, *matrix), values[index],
                                    factors[index]))
            lines.append({"routed_rows": count, "effective_rows": round(effective, 1), "ridge": ridge})
        states = numpy.empty((len(batch), inputs // BLOCK, outputs // BLOCK, TILE), dtype=numpy.uint16)
        search_started = time.time()
        status = library.exl3_cuda_ldlq(device, bits, len(batch), outputs, inputs, values.ctypes.data,
                                        factors.ctypes.data, states.ctypes.data)
        if status:
            raise RuntimeError(f"card {device}: layer {layer} {kind}: the search: error {status}")
        search_ended = time.time()

        def finish():
            finish_started, proxies = time.time(), []
            for index, expert in enumerate(batch):
                parts, before, after = stored(records[index], values[index], factors[index], states[index], codebook,
                                              bits, matrices)
                proxies.append((before, float(after)))
                files[layer].write(layer, expert, kind, parts, dict(lines[index], proxy_before=before,
                                                                    proxy_after=float(after)))
            before, after = numpy.mean(proxies, 0)
            print(f"card {device}: layer {layer} K {bits} {kind} experts {batch[0]}-{batch[-1]}: H proxy {before:.5f} "
                  f"-> {after:.5f}, host {search_started - started:.1f} s, search {search_ended - search_started:.1f} "
                  f"s, refit and writes {time.time() - finish_started:.1f} s", flush=True)
            with lock:
                at = fitq_ldlq.timing_at(device, kind)
                timing[at] += search_ended - started + time.time() - finish_started
                timing[at + 1] += len(batch)
        return finish

    while True:
        with lock:
            index = counter.value
            if index >= len(calls):
                break
            layer, kind, batch = calls[index]
            seconds = fitq_ldlq.projected(timing, device, kind, len(batch))
            if arguments.deadline and time.time() + seconds > arguments.deadline:
                print(f"card {device}: stopped before layer {layer} {kind} experts {batch[0]}-{batch[-1]} (projected "
                      f"{seconds:.0f} s, {arguments.deadline - time.time():.0f} s left)", flush=True)
                break
            counter.value = index + 1
        if rows is None or rows.layer != layer:
            rows = None
            rows = LayerRows(layer, arguments.rows[layer], arguments, arguments.cache)
        finish = searched(layer, kind, batch)
        if finisher:  # one refit at a time, beside the next call's host phase and search
            finisher.settled()
        finisher = fitq_ldlq.Finisher(finish)
    if finisher:
        finisher.settled()
    os.close(pack)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pack", required=True, help="the native pack: the original checkpoint's weights")
    parser.add_argument("--out", required=True, help="the checkpoint's folder (made, or resumed)")
    parser.add_argument("--rows", action="append", default=[], help="<layer>:<DIAG_MOE_ROWS dump> (more: joined)")
    parser.add_argument("--rows-dir", action="append", default=[],
                        help="a folder of L<layer>[.r*] dumps (more: joined)")
    parser.add_argument("--library", required=True, help="libexl3_encode.so (make encoders)")
    parser.add_argument("--layers", help="the layers to encode (default: every layer with rows)")
    parser.add_argument("--widths", default="0-39:3", help="layers:K[,...], K 2, 3 or 4, a later entry over an earlier")
    parser.add_argument("--base", help="an EXL3 checkpoint whose routed experts fill the layers not encoded here")
    parser.add_argument("--devices", default="0,0", help="a worker a named card (twice: two workers share it)")
    parser.add_argument("--group", type=int, default=16, help="the experts a call searches together")
    parser.add_argument("--damp", type=float, default=0.01, help="the least ridge over the Hessian's mean diagonal")
    parser.add_argument("--shrink", type=float, default=1.0, help="C: a ridge a / (1 - a) at least, a = C K / (K + n)")
    parser.add_argument("--prior-rows", type=float, default=256.0, help="the layer's mean Hessian's weight, in rows")
    parser.add_argument("--most-rows", type=int, default=131072, help="an expert's rows at most (0: all)")
    parser.add_argument("--experts", default=f"0-{EXPERTS - 1}", help="a test's subset (no whole checkpoint)")
    parser.add_argument("--deadline", type=float, help="unix time: a worker starts no call projected past it")
    parser.add_argument("--source-commit", help="the converter's commit, for a copy outside its git tree")
    arguments = parser.parse_args()
    arguments.rows, experts = fitq_ldlq.rows_named(arguments), fitq_encode.numbers(arguments.experts)
    layers = fitq_encode.numbers(arguments.layers) if arguments.layers else sorted(arguments.rows)
    try:
        arguments.widths = widths_of(arguments.widths)
    except ValueError as error:
        parser.error(str(error))
    missing = [layer for layer in layers if layer not in arguments.rows or layer not in arguments.widths]
    if missing or not layers:
        parser.error(f"layers {missing}: no rows or no width")
    if os.environ.get("OPENBLAS_NUM_THREADS") != str(fitq_ldlq.BLAS_THREADS):
        parser.error(f"OPENBLAS_NUM_THREADS={fitq_ldlq.BLAS_THREADS}: the recipe pins the host BLAS's threads")
    arguments.cache = str(pathlib.Path(arguments.out) / "layers.cache")
    os.makedirs(arguments.cache, exist_ok=True)
    common = {"tool": "anemone tools/models/deepseek_v41_flash/convert/exl3_ldlq.py",
              "converter": fitq_encode.converter_of(arguments.source_commit),
              "library_sha256": fitq_ldlq.file_sha256(arguments.library),
              "host": {"numpy": numpy.__version__, "blas_threads": fitq_ldlq.BLAS_THREADS},
              "pack": {"source": pathlib.Path(arguments.pack).name, **fitq_encode.pack_identity(arguments.pack)},
              "codebook": "mul1", "damp": arguments.damp, "shrink": arguments.shrink,
              "prior_rows": arguments.prior_rows, "sign_seed": fitq_encode.SIGN_SEED, "experts": arguments.experts}
    files, calls = {}, []
    for layer in layers:
        files[layer] = LayerFile(arguments.out, layer, arguments.widths[layer], experts, dict(
            common, bits=arguments.widths[layer], unit=UNITS[arguments.widths[layer]],
            rows=rows_recipe(layer, arguments.rows[layer], arguments.most_rows)))
        done = {layer: files[layer].begun()}
        left = {kind: fitq_ldlq.pending(done, layer, experts, kind) for kind in KINDS}
        calls += [(layer, kind, left[kind][first:first + arguments.group])
                  for first in range(0, len(experts), arguments.group) for kind in KINDS if left[kind][first:]]
    print(f"{sum(len(batch) for _, _, batch in calls)} records to encode in layers {layers}", flush=True)
    devices = [int(device) for device in arguments.devices.split(",")]
    context = multiprocessing.get_context("fork")
    counter, lock = context.Value("l", 0, lock=False), context.Lock()
    timing = context.Array("d", (max(devices) + 1) * len(KINDS) * 2, lock=False)
    workers = [context.Process(target=work, args=(device, arguments, calls, counter, lock, files, timing))
               for device in devices]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    left = 0
    for layer, file in files.items():
        records = 2 * len(experts) - len(fitq_encode.done_records(file.log))
        left += records
        if not records and file.part.exists():
            os.replace(file.part, file.path)
            print(f"{file.path}: finished, {file.bytes} bytes", flush=True)
    if left or any(worker.exitcode for worker in workers):
        print(f"not finished: {left} records left, worker exits {[worker.exitcode for worker in workers]}")
        return 1
    shutil.rmtree(arguments.cache)
    own, others = checkpoint_written(arguments.out, arguments.base)
    print(f"{arguments.out}: an EXL3 checkpoint of layers {own}" +
          (f", {others} from {arguments.base}" if others else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
