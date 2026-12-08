#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""fitq_file.py's sizes and refusals, and, given FITQ's conformance vectors, its reading of them (FORMAT.md 11.2).

    fitq_file_test.py [<vectors folder>]

The folder: FITQ's vectors/ (github.com/Morrowmake/fitq, CC-BY-4.0, read where it lies, nothing copied): its
EXPECTED.json (fitq-golden/1) and the .fitq files it names. Without it the vector test is skipped. For each file: its
bytes and sha256; the container, header and records checked (read_header, check_records) and every record's sha256
(check_payload); every record of a kind or code type this tool family does not read skipped by name; each signs
record's bits as one byte a sign (1: -1) against its neg_sha256; each packed t2, t2p5 or t3 record's rotated weights
(rotated_weights) bit for bit against its rotated_f32_sha256, and its original-basis weights (FORMAT.md 7.2, in FP64
here, rounded once to FP32) against orig_f32_b64 by the per-row rule of FORMAT.md 7.4.
"""
import base64
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fitq_file  # noqa: E402 (beside this file)

VECTORS = Path(sys.argv.pop(1)) if len(sys.argv) > 1 else None
ROW_RULE = 2.0 ** -22  # FORMAT.md 7.4: a row's largest difference against its largest magnitude


def sign_bits(data, count):
    """FORMAT.md 5.5: sign i is bit i % 32 of word i // 32; 1 means -1"""
    words = [word for (word,) in struct.iter_unpack("<I", data)]
    return [words[index // fitq_file.SIGN_WORD_BITS] >> (index % fitq_file.SIGN_WORD_BITS) & 1
            for index in range(count)]


def hadamard_blocks(vector, block):
    """FORMAT.md 7.1: H_b (Sylvester order, orthonormal) on each block of vector, in place, FP64"""
    scale = 1.0 / math.sqrt(block)
    for start in range(0, len(vector), block):
        span = 1
        while span < block:
            for first in range(start, start + block, span + span):
                for index in range(first, first + span):
                    left, right = vector[index], vector[index + span]
                    vector[index], vector[index + span] = left + right, left - right
            span += span
        for index in range(start, start + block):
            vector[index] *= scale


def original_weights(rotated, rows, columns, in_block, in_signs, out_block, out_signs):
    """FORMAT.md 7.2: W = diag(out signs) had_out W~ had_in diag(in signs), in FP64, then FP32"""
    matrix = [rotated[row * columns:(row + 1) * columns] for row in range(rows)]
    for row in matrix:
        hadamard_blocks(row, in_block)
        for column in range(columns):
            row[column] = -row[column] if in_signs[column] else row[column]
    for column in range(columns):
        values = [matrix[row][column] for row in range(rows)]
        hadamard_blocks(values, out_block)
        for row in range(rows):
            matrix[row][column] = -values[row] if out_signs[row] else values[row]
    return [[fitq_file.fp32(value) for value in row] for row in matrix]


def packed_record(file_bytes, payload_offset, record, part):
    offset, size = record["parts"][part]
    return file_bytes[payload_offset + offset:payload_offset + offset + size]


class SizesTest(unittest.TestCase):
    def test_sign_bytes(self):
        for count, words in ((1, 1), (31, 1), (32, 1), (33, 2), (fitq_file.MOST_DIMENSION, 1 << 35)):
            self.assertEqual(fitq_file.sign_bytes(count), fitq_file.SIGN_WORD_BYTES * words)
        packed = {"kind": "packed", "shape": [48, 32], "code": "t2", "rot_out": 16}
        self.assertEqual(fitq_file.part_sizes(packed), {"streams": 3 * 2 * 16 * 4, "s_row": 96, "out_signs": 8})

    def test_past_most_dimension_refused(self):
        past = fitq_file.MOST_DIMENSION + 1
        for record in ({"kind": "signs", "shape": [past], "n": past},
                       {"kind": "packed", "shape": [16, past], "code": "t2", "rot_out": 1}):
            with self.assertRaises(fitq_file.FitqError):
                fitq_file.part_sizes(record)
        signs = {"kind": "signs", "layer": 0, "parts": {}, "role": "signs", "shape": [past], "n": past, "block": 1}
        with self.assertRaisesRegex(fitq_file.FitqError, "2\\^40"):
            fitq_file.check_records({"in": signs})


@unittest.skipIf(VECTORS is None, "no vectors folder given")
class VectorsTest(unittest.TestCase):
    def test_vectors(self):
        expected = json.loads((VECTORS / "EXPECTED.json").read_text())
        self.assertEqual(expected["format"], "fitq-golden/1")
        decoded = 0
        for entry, golden in sorted(expected["files"].items()):
            path = VECTORS / entry
            file_bytes = path.read_bytes()
            self.assertEqual((len(file_bytes), hashlib.sha256(file_bytes).hexdigest()),
                             (golden["bytes"], golden["file_sha256"]), entry)
            header, payload_offset, _ = fitq_file.read_header(path)
            skipped = {name for name, _ in fitq_file.check_records(header["tensors"])}
            fitq_file.check_payload(path, header, payload_offset)
            tensors = header["tensors"]
            self.assertEqual(set(tensors), set(golden["tensors"]), entry)
            for name, record in sorted(tensors.items()):
                want = golden["tensors"][name]
                read = record["kind"] == "signs" or \
                    record["kind"] == "packed" and record["code"] in fitq_file.CODE_TYPES
                self.assertEqual(name in skipped, not read, name)
                if record["kind"] == "signs":
                    negative = sign_bits(packed_record(file_bytes, payload_offset, record, "bits"), record["n"])
                    self.assertEqual(hashlib.sha256(bytes(negative)).hexdigest(), want["neg_sha256"], name)
                elif read:
                    self.check_packed(file_bytes, payload_offset, tensors, name, want)
                    decoded += 1
        self.assertGreater(decoded, 0)

    def check_packed(self, file_bytes, payload_offset, tensors, name, want):
        record = tensors[name]
        rows, columns = record["shape"]
        rotated = fitq_file.rotated_weights(record, packed_record(file_bytes, payload_offset, record, "streams"),
                                            packed_record(file_bytes, payload_offset, record, "s_row"))
        self.assertEqual(hashlib.sha256(struct.pack(f"<{len(rotated)}f", *rotated)).hexdigest(),
                         want["rotated_f32_sha256"], name)
        in_signs = [0] * columns if record["sign_in"] is None else sign_bits(
            packed_record(file_bytes, payload_offset, tensors[record["sign_in"]], "bits"), columns)
        out_signs = sign_bits(packed_record(file_bytes, payload_offset, record, "out_signs"), rows) \
            if record["rot_out"] > 1 else [0] * rows
        original = original_weights(rotated, rows, columns, record["rot_in"], in_signs, record["rot_out"], out_signs)
        reference = base64.b64decode(want["orig_f32_b64"])
        self.assertEqual(hashlib.sha256(reference).hexdigest(), want["orig_f32_sha256"], name)
        reference = [value for (value,) in struct.iter_unpack("<f", reference)]
        for row in range(rows):
            wanted = reference[row * columns:(row + 1) * columns]
            largest = max(abs(value) for value in wanted)
            worst = max(abs(got - value) for got, value in zip(original[row], wanted))
            self.assertLessEqual(worst, ROW_RULE * largest, f"{name} row {row}")


if __name__ == "__main__":
    unittest.main()
