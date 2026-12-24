#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic checks of exl3_ldlq.py: a record's search inputs and stored parts against the EXL3 convention written out
(W = diag(svh) H128 Q H128 diag(suh), a tile's 256 states in ring order), the widths, a layer file's layout, resume and
refusal, and the checkpoint's index over a base. No model, card or library."""
import errno
import json
import os
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import exl3_ldlq  # noqa: E402

SIDE = 256  # the matrices' outputs and inputs here: two 128-blocks
RING_BITS = {2: 512, 3: 768, 4: 1024}
HADAMARD = numpy.array([[(-1.0) ** bin(row & column).count("1") for column in range(128)] for row in range(128)]
                       ) / numpy.sqrt(128.0)
TURN = numpy.kron(numpy.eye(SIDE // 128), HADAMARD)  # H128 a 128-block
SMALL = {"HIDDEN": SIDE, "INTERMEDIATE": 128, "KINDS": {"gate_up": (("w1", "w3"), SIDE), "down": (("w2",), 128)}}


def ring_states(generator, bits):
    """[inputs / 16][outputs / 16][256] states of random tail-biting trellises, and their bits"""
    ring = generator.integers(0, 2, (SIDE // 16, SIDE // 16, RING_BITS[bits]))
    states = numpy.zeros((SIDE // 16, SIDE // 16, 256), dtype=numpy.uint16)
    for position in range(256):
        for bit in range(16):  # a state's 16 bits end with its own K, the first the highest
            states[:, :, position] = states[:, :, position] << 1 | ring[:, :, (
                (position + 1) * bits - 16 + bit) % RING_BITS[bits]]
    return states, ring


def read_back(parts, codebook, bits):
    """a stored matrix's W, a value at a time from its trellis's 32-bit words"""
    trellis = parts["trellis"]
    blocks, row_tiles, _ = trellis.shape
    q = numpy.empty((row_tiles * 16, blocks * 16))
    for block in range(blocks):
        for row_tile in range(row_tiles):
            ring = "".join(f"{word:032b}" for word in trellis[block, row_tile].view("<u4"))
            for lane in range(32):
                for place in range(8):
                    end = (lane * 8 + place + 1) * bits
                    state = int((ring + ring)[len(ring) + end - 16:len(ring) + end], 2)
                    column = lane % 4 * 2 + place % 2 + (8 if place & 2 else 0)
                    q[row_tile * 16 + lane // 4 + (8 if place & 4 else 0), block * 16 + column] = codebook[state]
    turn = numpy.kron(numpy.eye(q.shape[0] // 128), HADAMARD)
    return parts["svh"].astype(float)[:, None] * (turn @ q @ TURN) * parts["suh"].astype(float)


class RecordTests(unittest.TestCase):
    def test_stored_parts_decode_to_the_matrix(self):
        """States whose decoded matrix is W up to a factor a row: the refit finds the factors, the proxy falls to 0
        and the stored w1 and w3, read back by the convention, are W's halves."""
        generator = numpy.random.default_rng(1)
        for bits in exl3_ldlq.UNITS:
            codebook = generator.normal(size=exl3_ldlq.STATES).astype(numpy.float32)
            states, _ = ring_states(generator, bits)
            suh, svh = (generator.uniform(0.5, 2.0, SIDE) * generator.choice([-1.0, 1.0], SIDE) for _ in range(2))
            suh, gains = suh.astype(numpy.float16), generator.uniform(0.75, 1.5, SIDE)
            q = exl3_ldlq.decoded(states, codebook)
            wanted = (svh * gains)[:, None] * (TURN @ q @ TURN) * suh.astype(float)
            values = (TURN @ (gains[:, None] * (TURN @ q))).astype(numpy.float32)
            factor = numpy.eye(SIDE, dtype=numpy.float32)
            record = exl3_ldlq.Prepared(numpy.broadcast_to(numpy.eye(16, dtype=numpy.float32), (SIDE // 16, 16, 16)),
                                        suh, svh.astype(numpy.float32))
            parts, before, after = exl3_ldlq.stored(record, values, factor, states, codebook, bits, ("w1", "w3"))
            self.assertGreater(before, 1e-3)
            self.assertLess(abs(after), 1e-6)
            for half, matrix in enumerate(("w1", "w3")):
                self.assertEqual(parts[matrix]["trellis"].shape, (SIDE // 16, SIDE // 32, 16 * bits))
                self.assertEqual(int(parts[matrix]["mul1"].view("<u4")), 0x83DCD12D)
                part = wanted[half * SIDE // 2:(half + 1) * SIDE // 2]
                self.assertLess(numpy.abs(read_back(parts[matrix], codebook, bits) - part).max(),
                                2e-3 * numpy.abs(part).max())

    def test_search_inputs_keep_the_weighted_error(self):
        """The search's V and H' give W's own H-weighted energy a row, V's 128-blocks have the unit's RMS, and M D M^T's
        inputs are H' alone; no Hessian: M = I."""
        generator = numpy.random.default_rng(2)
        spread = numpy.exp(generator.normal(size=(2, SIDE)))
        weights = (generator.normal(size=(SIDE, SIDE)) * spread[0][:, None] * spread[1]).astype(numpy.float32) * 1e-2
        rows = generator.normal(size=(2 * SIDE, SIDE)) * numpy.exp(generator.normal(size=SIDE))
        signs, unit = generator.choice([-1.0, 1.0], (2, SIDE)), exl3_ldlq.UNITS[3]
        values, factor, seen = numpy.empty((SIDE, SIDE), numpy.float32), numpy.zeros((SIDE, SIDE), numpy.float32), []

        def factored(hessian, into):
            seen.append((hessian, into))
            return "blocks"
        record = exl3_ldlq.prepared(weights, rows.T @ rows, signs, unit, factored, values, factor)
        self.assertEqual(record.blocks, "blocks")
        self.assertIs(seen[0][1], factor)
        own = (weights / record.svh[:, None].astype(float)) @ rows.T
        moved = TURN @ values.astype(float)
        self.assertTrue(numpy.allclose(numpy.einsum("ij,jk,ik->i", moved, seen[0][0], moved), (own ** 2).sum(1),
                                       rtol=1e-3))
        blocks = (values.reshape(2, 128, 2, 128) ** 2).mean((1, 3))
        self.assertTrue(numpy.allclose(blocks, unit ** 2, rtol=0.05), blocks)
        self.assertTrue((numpy.sign(record.suh) == signs[0]).all() and (numpy.sign(record.svh) == signs[1]).all())
        exl3_ldlq.prepared(weights, None, signs, unit, None, values, factor)
        self.assertTrue((factor == numpy.eye(SIDE)).all())

    def test_empty_rows_and_columns(self):
        weights = numpy.zeros((SIDE, SIDE), numpy.float32)
        weights[3, 5] = 1.0
        self.assertTrue(all(numpy.isfinite(scale).all() and (scale > 0).all()
                            for scale in exl3_ldlq.scales_of(weights)))


class CheckpointTests(unittest.TestCase):
    def test_widths(self):
        widths = exl3_ldlq.widths_of("0-39:3,18-22:2")
        self.assertEqual([widths[layer] for layer in (0, 17, 18, 22, 23, 39)], [3, 3, 2, 2, 3, 3])
        for text in ("0-39", "0:5", "3:2.5"):
            self.assertRaises(ValueError, exl3_ldlq.widths_of, text)

    @unittest.skipUnless(sys.platform == "linux", "posix_fallocate")
    def test_a_disk_without_room_leaves_nothing_behind(self):
        """A layer whose room cannot be reserved ends the run with its name and leaves no file; the same command begins
        it afterwards. A run killed while it reserves leaves only the unfinished name."""
        with tempfile.TemporaryDirectory() as folder, mock.patch.multiple(exl3_ldlq, **SMALL):
            file = exl3_ldlq.LayerFile(folder, 7, 3, [0], {"bits": 3})
            with mock.patch.object(os, "posix_fallocate", side_effect=OSError(errno.ENOSPC, "No space left")):
                with self.assertRaisesRegex(SystemExit, "layer-07.safetensors: .* cannot be reserved: No space left"):
                    file.begun()
            self.assertEqual(os.listdir(folder), [])
            with mock.patch.object(os, "posix_fallocate", side_effect=KeyboardInterrupt):
                self.assertRaises(KeyboardInterrupt, file.begun)
            self.assertEqual(file.begun(), {})
            self.assertEqual(os.listdir(folder), [file.part.name])
            self.assertEqual(file.part.stat().st_size, file.bytes)

    @unittest.skipUnless(sys.platform == "linux", "posix_fallocate")
    def test_a_torn_log_line_is_taken_off(self):
        """A log that ends inside a line: that record is not done, and the next one gets a line of its own."""
        with tempfile.TemporaryDirectory() as folder, mock.patch.multiple(exl3_ldlq, **SMALL):
            file = exl3_ldlq.LayerFile(folder, 7, 3, [0], {"bits": 3})
            file.begun()
            (gate_up, down), matrices = (f"layers.7.ffn.experts.0.{kind}" for kind in exl3_ldlq.KINDS), {}
            for kind, (names, inputs) in exl3_ldlq.KINDS.items():
                outputs = SIDE + 128 - inputs
                matrices[kind] = {matrix: {"trellis": numpy.zeros((inputs // 16, outputs // 16, 48), "<i2"),
                                           "suh": numpy.zeros(inputs, "<f2"), "svh": numpy.zeros(outputs, "<f2"),
                                           "mul1": numpy.array(-1, "<i4")} for matrix in names}
                file.write(7, 0, kind, matrices[kind], {"ridge": 1.0})
            whole = file.log.read_bytes()
            file.log.write_bytes(whole[:-40])
            self.assertEqual(list(file.begun()), [gate_up])
            file.write(7, 0, "down", matrices["down"], {"ridge": 1.0})
            self.assertEqual(list(file.begun()), [gate_up, down])
            self.assertEqual(file.log.read_bytes(), whole)

    def test_another_capture_of_the_same_size(self):
        """Two captures written in turn to one path at one size: the recipe tells them apart, and the second one's route
        index is its own, not the first one's from the cache."""
        generator = numpy.random.default_rng(4)
        with tempfile.TemporaryDirectory() as folder:
            path, cache = pathlib.Path(folder) / "L7", pathlib.Path(folder) / "cache"
            cache.mkdir()
            recipes, arguments = [], types.SimpleNamespace(most_rows=0)
            for _ in range(2):
                rows = numpy.zeros(64, dtype=exl3_ldlq.fitq_ldlq.ROW_TYPE)
                rows["picks"]["expert"] = generator.permuted(numpy.tile(numpy.arange(6), (64, 1)), axis=1)
                rows["picks"]["weight"] = 1.0
                path.write_bytes(rows.tobytes())
                recipes.append(exl3_ldlq.rows_recipe(7, [str(path)], 0))
                read = exl3_ldlq.LayerRows(7, [str(path)], arguments, cache)
                self.assertTrue(numpy.array_equal(read.order, numpy.argsort(rows["picks"]["expert"].ravel(),
                                                                            kind="stable")))
            differing = [key for key in recipes[0] if recipes[0][key] != recipes[1][key]]
            self.assertEqual(differing, ["content_sha256"])

    @unittest.skipUnless(sys.platform == "linux", "posix_fallocate")
    def test_layer_file_resumes_and_joins_a_base(self):
        """A layer written record by record: its log resumes it, another recipe is refused; finished, its tensors read
        back at their places, and the index takes the other layer from the base (linked), never the base's own copy of
        this layer. A base whose shard is called as a layer file leaves that layer to encode; another base's links
        take the first one's place."""
        with tempfile.TemporaryDirectory() as folder, mock.patch.multiple(exl3_ldlq, **SMALL):
            out, base = pathlib.Path(folder) / "out", pathlib.Path(folder) / "base"
            out.mkdir()
            base.mkdir()
            recipe = {"bits": 3, "damp": 0.01}
            file = exl3_ldlq.LayerFile(out, 7, 3, [0], recipe)
            self.assertEqual(file.begun(), {})
            generator, written = numpy.random.default_rng(3), {}
            for kind, (matrices, inputs) in exl3_ldlq.KINDS.items():
                outputs = SIDE + 128 - inputs
                parts = {matrix: {"trellis": generator.integers(-9, 9, (inputs // 16, outputs // 16, 48), "<i2"),
                                  "suh": generator.normal(size=inputs).astype("<f2"),
                                  "svh": generator.normal(size=outputs).astype("<f2"),
                                  "mul1": numpy.array(-1, "<i4")} for matrix in matrices}
                file.write(7, 0, kind, parts, {"ridge": 1.0})
                written.update((f"layers.7.ffn.experts.0.{matrix}.{part}", array.tobytes())
                               for matrix, own in parts.items() for part, array in own.items())
                self.assertEqual(sorted(file.begun()), sorted(f"layers.7.ffn.experts.0.{done}" for done in (
                    ("gate_up",) if kind == "gate_up" else ("gate_up", "down"))))
            with self.assertRaisesRegex(SystemExit, "damp: 0.01 -> 0.02"):
                exl3_ldlq.LayerFile(out, 7, 3, [0], dict(recipe, damp=0.02)).begun()
            file.part.rename(file.path)
            header, raw = exl3_ldlq.header_of(file.path), file.path.read_bytes()
            self.assertEqual(len(raw), file.bytes)
            self.assertEqual(header.pop("__metadata__")["recipe"], recipe)
            begin = len(raw) - max(entry["data_offsets"][1] for entry in header.values())
            self.assertEqual({name: raw[begin + entry["data_offsets"][0]:begin + entry["data_offsets"][1]]
                              for name, entry in header.items()}, written)
            names = [f"layers.{layer}.ffn.experts.0.w1.suh" for layer in (6, 7)] + ["layers.6.attn.wq.weight"]
            (base / "layer-06.safetensors").write_bytes(b"")
            (base / exl3_ldlq.INDEX_FILE).write_text(json.dumps({"weight_map": dict.fromkeys(
                names, "layer-06.safetensors")}))
            (base / exl3_ldlq.QUANTIZATION_FILE).write_text(json.dumps({"tensor_storage": {
                name.rpartition(".")[0]: {"bits_per_weight": 2} for name in names}}))
            self.assertEqual(exl3_ldlq.checkpoint_written(out, base), ([7], [6]))
            index = json.loads((out / exl3_ldlq.INDEX_FILE).read_text())["weight_map"]
            self.assertEqual(index, {**dict.fromkeys(written, file.path.name), names[0]: "base-layer-06.safetensors"})
            self.assertEqual((out / "base-layer-06.safetensors").resolve(), (base / "layer-06.safetensors").resolve())
            self.assertEqual(exl3_ldlq.LayerFile(out, 6, 3, [0], recipe).begun(), {})
            other = base.rename(base.with_name("other"))
            self.assertEqual(exl3_ldlq.checkpoint_written(out, other), ([7], [6]))
            self.assertEqual((out / "base-layer-06.safetensors").resolve(), (other / "layer-06.safetensors").resolve())
            storage = json.loads((out / exl3_ldlq.QUANTIZATION_FILE).read_text())["tensor_storage"]
            self.assertEqual({name: entry["bits_per_weight"] for name, entry in storage.items()},
                             {"layers.6.ffn.experts.0.w1": 2, **{f"layers.7.ffn.experts.0.{matrix}": 3
                                                                 for matrix in ("w1", "w2", "w3")}})


if __name__ == "__main__":
    unittest.main()
