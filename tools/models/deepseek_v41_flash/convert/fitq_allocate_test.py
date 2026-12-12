#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""CPU checks for fitq_allocate.py and its sidecar join. No weights or CUDA needed."""
import itertools
import json
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fitq_allocate as planner  # noqa: E402
import fitq_encode  # noqa: E402
import fitq_sidecar as sidecar  # noqa: E402
from fitq_sidecar import fitq_file  # noqa: E402


def probe(layer, domain, delta):
    return {"layer": layer, "domain": domain, "low_kl": delta + 1, "low_mse": 2, "high_kl": 1, "high_mse": 1}


class SensitivityTest(unittest.TestCase):
    def test_floor_and_domain_scale(self):
        probes = [probe(0, "math", 6), probe(1, "math", 2), probe(0, "code", 10), probe(1, "code", 30)]
        slopes, energy = planner.sensitivity(probes, [0, 1])
        self.assertAlmostEqual(slopes[0], 1.15)
        self.assertAlmostEqual(slopes[1], 1.15)
        self.assertEqual(energy, {})
        for item in probes:
            item["low_kl"] += 8
            item["high_kl"] += 8
        self.assertEqual(planner.sensitivity(probes[::-1], [1, 0])[0], slopes)
        self.assertEqual(planner.sensitivity([probe(0, "code", -1)], [0])[0], {0: 0.0})
        flat = dict(probe(0, "code", 2), low_mse=1)
        self.assertEqual(planner.sensitivity([flat], [0])[0], {0: 0.0})

    def test_invalid_or_incomplete_probes(self):
        valid = probe(0, "code", 1)
        for invalid in [[], [valid, valid], [valid, probe(1, "math", 1)], [dict(valid, low_kl=float("nan"))],
                        [dict(valid, low_mse=-1)], [dict(valid, per_hit=[])], [dict(valid, domain="")],
                        [dict(valid, layer=False)], [valid, dict(probe(0, "math", 1), per_hit=[1] * sidecar.EXPERTS)]]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                planner.sensitivity(invalid, [0])

    def test_global_optimum_with_two_groups(self):
        # The unconstrained per-expert optimum buys and sells within each layer, leaving three widths.
        layers = [[(1, -8), (1, -1), (-1, 1), (-1, 7)], [(1, -7), (1, -1), (-1, 2), (-1, 9)]]
        costs = []
        for mask in itertools.product((0, 1), repeat=8):
            offsets, cost = [], 0
            for index, layer in enumerate(layers):
                used = mask[4 * index:4 * (index + 1)]
                steps = [flag * option[0] for flag, option in zip(used, layer)]
                if len(set(steps)) > 2:
                    break
                offsets.extend(steps)
                cost += sum(flag * option[1] for flag, option in zip(used, layer))
            else:
                if not sum(offsets):
                    costs.append(cost)
        selected = planner.balanced({index: planner.layer_options(layer) for index, layer in enumerate(layers)})
        self.assertEqual(sum(layers[index][expert][1] for index, group in selected.items() for expert in group),
                         min(costs))
        self.assertEqual(planner.balanced({0: planner.layer_options([(1, 0), (-1, 0)])}), {0: set()})


class SidecarTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = pathlib.Path(scratch.name)
        size = sidecar.ROTATION
        self.enterContext(patch.multiple(fitq_encode, HIDDEN=size, INTERMEDIATE=size))
        self.enterContext(patch.multiple(sidecar, EXPERTS=4, LAYERS=2,
                                         SHAPES={"gate_up": [2 * size, size], "down": [size, size]},
                                         MATRICES={"gate_up": (("w1", 0), ("w3", size)), "down": (("w2", 0),)}))
        self.base = self.write("gate_up", "t2p5", range(4), 0.05)
        self.hot = self.write("gate_up", "t3", [0, 1], 0.01)
        self.cold = self.write("gate_up", "t2", [2, 3], 0.10)
        self.down = self.write("down", "t3", range(4), 0.03)
        self.inputs = [self.base, self.cold, self.hot]

    def write(self, kind, code, experts, error):
        path = self.folder / f"{kind}_{code}.fitq"
        tensors = fitq_encode.records_of({(layer, kind): code for layer in range(2)}, experts, keep=64)
        meta = {"names": fitq_encode.NAMES, "model": {}, "seeds": {},
                "recipe": {"hessians": "test", "rows": {"folders": ["example"], "most_rows": 32}}}
        writer = fitq_file.FitqWriter(path, tensors, meta)
        writer.create()
        hashes = {}
        with path.open("r+b") as output, open(str(path) + ".done", "w") as log:
            for name, record in writer.tensors.items():
                parts = {key: (b"\x00\x3c" * (size // 2) if key == "s_row" else bytes(size))
                         for key, (_, size) in record["parts"].items()}
                hashes[name] = writer.write_parts(output.fileno(), name, parts)
                log.write(json.dumps({"name": name, "sha256": hashes[name], "routed_rows": 32,
                                      "proxy_after": error}) + "\n")
        writer.finish(hashes)
        return path

    def test_selection_reaches_sidecar(self):
        probes = [dict(probe(layer, "code", delta), per_hit=[1, 1, 1, 1]) for layer, delta in enumerate([8, 1])]
        grouped = planner.candidates(self.inputs)
        self.assertEqual(planner.allocate(grouped, None)["counts"]["0"]["t2p5"], 4)
        chosen = planner.allocate(grouped, probes)
        self.assertEqual(chosen["counts"]["0"], {"t2": 0, "t2p5": 2, "t3": 2})
        self.assertEqual(chosen["counts"]["1"], {"t2": 2, "t2p5": 2, "t3": 0})
        self.assertLess(chosen["weighted_proxy_after"], chosen["weighted_proxy_before"])
        self.assertEqual(chosen["stream_bytes"], 8 * 2 * sidecar.ROTATION ** 2 * 5 // 16)
        selection = self.folder / "selection.json"
        selection.write_text(json.dumps(chosen))
        output = self.folder / "sidecar"
        args = ["fitq_sidecar.py", "--out", str(output), "--selection", str(selection), "--payload", "--layers", "0-1"]
        for path in [self.down, self.hot, self.cold, self.base]:
            args.extend(["--fitq", str(path)])
        with patch.object(sys, "argv", args):
            self.assertEqual(sidecar.main(), 0)
        storage = json.loads((output / "quantization_config.json").read_text())["tensor_storage"]
        for layer, expected in enumerate([[3, 3, 2.5, 2.5], [2.5, 2.5, 2, 2]]):
            for expert, width in enumerate(expected):
                prefix = f"layers.{layer}.ffn.experts.{expert}"
                for matrix, bits in (("w1", width), ("w2", 3), ("w3", width)):
                    self.assertEqual(storage[f"{prefix}.{matrix}"]["bits_per_weight"], bits)

    def test_invalid_log(self):
        with self.assertRaises(ValueError):
            planner.candidates([self.base, self.hot])
        log = pathlib.Path(str(self.hot) + ".done")
        original = log.read_text()
        for bad in [original + original, original.splitlines()[0], original.replace('"sha256": "', '"sha256": "0'),
                    original.replace('"routed_rows": 32', '"routed_rows": 1'),
                    original.replace('"proxy_after": 0.01', '"proxy_after": NaN')]:
            log.write_text(bad)
            with self.assertRaises(ValueError):
                planner.candidates(self.inputs)

    def test_selection_refused_before_replacing_records(self):
        sources = []
        for path in [self.down, self.hot, self.cold, self.base]:
            header, _, _ = fitq_file.read_header(path)
            sources.append({"header": header, "tensors": header["tensors"]})
        records = sidecar.joined(sources)
        before = records.copy()
        _, wide, narrow, middle = [source["header"]["meta"]["signature"] for source in sources]
        for signatures in [[wide, middle, narrow, middle], [wide, wide, middle, middle], [middle] * 3, ["missing"] * 4]:
            selection = {"format": sidecar.SELECTION_FORMAT, "gate_up": {"0": signatures}}
            with self.assertRaises(fitq_file.FitqError):
                sidecar.select_gate_up(records, sources, [0], selection)
            self.assertEqual(records, before)


if __name__ == "__main__":
    unittest.main()
