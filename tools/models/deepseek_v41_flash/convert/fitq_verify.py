#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check a FITQ file's routed experts (fitq_encode.py's) against the native pack they were encoded from: each packed
record decoded from FORMAT.md alone (6.2's SyAv codes, 6.7's weight, 7.2's inverse rotation, in numpy), compared
with the native E2M1 weights; prints the relative RMS error and the cosine a record, and with --upstream DIR the
largest difference from the original-basis arrays an independent reader saved there (NAME.orig.npy).

    fitq_verify.py --pack <native .anemone> --fitq <file.fitq> [--names REGEX] [--upstream DIR]

Records whose parts are not yet written (an unfinished file: no line in <file>.done) are skipped.
"""
import argparse
import json
import math
import os
import pathlib
import re
import sys

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(1, str(pathlib.Path(__file__).resolve().parents[3] / "convert"))
import fitq_encode  # noqa: E402
import fitq_file  # noqa: E402
import kernel_layouts  # noqa: E402
import make_pack  # noqa: E402

SYAV_CONSTANTS = numpy.array([0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED], dtype=numpy.uint32)
SYAV_MASK, SYAV_SPREAD = numpy.uint32(0x87878787), numpy.uint32(0x11)
PHASES, STEP_VALUES, VALUE_BITS = 4, 4, 8
E2M1_VALUES = numpy.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=numpy.float64)
E8M0_BIAS = 127


def header_of(path):
    """The header of a FITQ file, finished or not (its hashes are not checked here: fitq_file.py check does)."""
    with open(path, "rb") as handle:
        _, _, length = fitq_file.PREFIX.unpack(handle.read(fitq_file.PREFIX.size))
        return json.loads(handle.read(length).rstrip(fitq_file.HEADER_PAD)), fitq_file.PREFIX.size + length


def part_of(handle, payload, record, part, dtype):
    offset, size = record["parts"][part]
    return numpy.frombuffer(os.pread(handle, size, payload + offset), dtype=dtype)


def decode_tiles(words, kS):
    """FORMAT.md 6.2: q [tiles, 256] of SyAv rings (L 32) of 64 steps, words [tiles, W] little-endian u32."""
    tiles, width = words.shape
    bits = width * fitq_file.WORD_BITS
    steps = numpy.arange(fitq_file.TILE_STEPS)
    begin = ((steps + 1) * kS - 32) % bits
    first, shift = begin // 32, begin % 32
    pair = (words.astype(numpy.uint64)[:, first] << numpy.uint64(32)) | words[:, (first + 1) % width]
    window = ((pair >> (32 - shift).astype(numpy.uint64)) & numpy.uint64(0xFFFFFFFF)).astype(numpy.uint32)
    with numpy.errstate(over="ignore"):
        hashed = window * SYAV_CONSTANTS[steps % PHASES]
        value_words = (hashed & SYAV_MASK) * SYAV_SPREAD + hashed
    shifts = numpy.arange(STEP_VALUES, dtype=numpy.uint32) * VALUE_BITS
    return ((value_words[:, :, None] >> shifts) & numpy.uint32(0xFF)).astype(numpy.uint8).reshape(tiles, -1)


def hadamard_blocks(matrix, block):
    """had_block (FORMAT.md 7.1, Sylvester order, 1 / sqrt(block)) along the last axis, fp64."""
    rows, columns = matrix.shape
    values = matrix.reshape(rows, columns // block, block).copy()
    span = 1
    while span < block:
        values = values.reshape(rows, columns // block, block // (2 * span), 2, span)
        values = numpy.stack((values[:, :, :, 0] + values[:, :, :, 1], values[:, :, :, 0] - values[:, :, :, 1]), 3)
        span *= 2
    return values.reshape(rows, columns) / math.sqrt(block)


def signs_of(words, count):
    bits = (words.view(numpy.uint32)[numpy.arange(count) // 32] >> (numpy.arange(count) % 32).astype(numpy.uint32))
    return numpy.where(bits & 1, -1.0, 1.0)


def original_basis(handle, payload, tensors, name):
    """A packed record's weights in the original basis: diag(s_out) had W~ had diag(s_in) (FORMAT.md 7.2)."""
    record = tensors[name]
    rows, columns = record["shape"]
    code = fitq_file.CODE_TYPES[record["code"]]
    words = part_of(handle, payload, record, "streams", numpy.uint32).reshape(-1, fitq_file.stream_words(record["code"]))
    tiles = decode_tiles(words, code["kS"]).reshape(rows // 16, columns // 16, 16, 16)
    q = tiles.transpose(0, 2, 1, 3).reshape(rows, columns)
    row_scales = part_of(handle, payload, record, "s_row", numpy.float16).astype(numpy.float32)
    rotated = ((q.astype(numpy.float32) - numpy.float32(record["centre"])) * numpy.float32(record["unit"])) * \
        row_scales[:, None]
    values = hadamard_blocks(rotated.astype(numpy.float64), record["rot_in"])
    values *= signs_of(part_of(handle, payload, tensors[record["sign_in"]], "bits", numpy.uint32), columns)[None, :]
    values = hadamard_blocks(numpy.ascontiguousarray(values.T), record["rot_out"]).T
    values *= signs_of(part_of(handle, payload, record, "out_signs", numpy.uint32), rows)[:, None]
    return values.astype(numpy.float32)


def native_weights(pack, tensors, extents, layer, expert, matrices, columns):
    pieces = []
    for matrix in matrices:
        name = fitq_encode.EXPERT_WEIGHT.format(layer=layer, expert=expert, matrix=matrix)
        tensor = tensors[name]
        stored = numpy.frombuffer(fitq_encode.matrix_bytes(pack, tensors, extents, name), dtype=numpy.uint8)
        rows = tensor["byte_count"] * 2 // (columns + columns // 16)  # 4-bit codes and a byte scale per 32
        codes, scales = kernel_layouts.read_matrix(kernel_layouts.WEIGHT_FORMAT_E2M1_SCALED, rows, columns, stored)
        pieces.append(E2M1_VALUES[codes] * numpy.repeat(numpy.ldexp(1.0, scales.astype(numpy.int32) - E8M0_BIAS),
                                                        kernel_layouts.INPUTS_PER_SCALE, axis=1))
    return numpy.concatenate(pieces).astype(numpy.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pack", required=True)
    parser.add_argument("--fitq", required=True)
    parser.add_argument("--names", default=".")
    parser.add_argument("--upstream")
    arguments = parser.parse_args()
    header, payload = header_of(arguments.fitq)
    tensors = header["tensors"]
    done = fitq_encode.done_records(arguments.fitq + fitq_encode.DONE_SUFFIX)
    _, extents, _, pack_tensors = make_pack.read_pack_tables(arguments.pack)
    pack_tensors = {tensor["name"].decode(): tensor for tensor in pack_tensors}
    pack, handle = os.open(arguments.pack, os.O_RDONLY), os.open(arguments.fitq, os.O_RDONLY)
    pattern, worst = re.compile(arguments.names), 0.0
    for name in sorted(tensors):
        record = tensors[name]
        if record["kind"] != "packed" or not pattern.search(name) or name not in done:
            continue
        layer, expert, kind = re.fullmatch(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.(\w+)", name).groups()
        matrices = ("w1", "w3") if kind == "gate_up" else ("w2",)
        decoded = original_basis(handle, payload, tensors, name)
        native = native_weights(pack, pack_tensors, extents, int(layer), int(expert), matrices, record["shape"][1])
        error = decoded.astype(numpy.float64) - native
        relative = math.sqrt((error ** 2).sum() / (native.astype(numpy.float64) ** 2).sum())
        cosine = float((decoded * native).sum() / math.sqrt((decoded.astype(numpy.float64) ** 2).sum() *
                                                            (native.astype(numpy.float64) ** 2).sum()))
        line = f"{name}: {record['code']} rel rms {relative:.4f}, cosine {cosine:.5f}"
        if arguments.upstream:
            upstream = pathlib.Path(arguments.upstream) / f"{name}.orig.npy"
            if upstream.exists():
                difference = float(numpy.abs(numpy.load(upstream) - decoded).max())
                worst = max(worst, difference)
                line += f", upstream reader max |diff| {difference:.3g}"
        print(line, flush=True)
    return 0 if worst < 1e-6 else 1


if __name__ == "__main__":
    sys.exit(main())
