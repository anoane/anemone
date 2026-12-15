#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Host-only controls of golden_capture_score.py and golden_cases.py. Run on Linux:
python3 tools/golden/golden_capture_score_test.py. Synthetic captures in the layout `anemone capture` writes; no GPU.
"""
import contextlib
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np


def loaded(name):
    loader = importlib.machinery.SourceFileLoader(name, str(Path(__file__).with_name(name + ".py")))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


RECORD = loaded("golden_capture_score")
CASES = loaded("golden_cases")
VOCABULARY = 6
CHECKPOINT = dict(name="synthetic", revision="r1", pack="pack.anemone", pack_bytes=8192, pack_header_digest=7,
                  pack_header_sha256="c" * 64)
ORIGINAL = dict(placement="pp5", weights="original", map="pack.anemone", pack_header_sha256="c" * 64,
                descriptor_sha256=None)


def canonical(ids):
    return json.dumps(ids, separators=(",", ":"))


def digest(ids):
    return hashlib.sha256(canonical(ids).encode()).hexdigest()


class CaptureScoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="golden_capture_score_")
        self.root = Path(self.temporary.name)
        self.golden, self.capture = self.root / "golden", self.root / "capture"
        self.rng = np.random.default_rng(7)

    def tearDown(self):
        self.temporary.cleanup()

    def case(self, key, positions, shift=0.0, truncated=False, rows=6, checkpoint=CHECKPOINT, run=ORIGINAL,
             logits=None, candidate=None):
        """A golden case (greedy; of checkpoint, None: none recorded; logits: its rows, else random) and its capture
        (teacher-forced: candidate's rows, else the golden's shifted on token 0 by shift; run: its capture's pack and
        map fields)."""
        logits = self.rng.normal(size=(positions, VOCABULARY)).astype("<f4") if logits is None else \
            np.asarray(logits, dtype="<f4")
        tokens, prompt = logits.argmax(axis=1).tolist(), [1, 2]
        conditioning = prompt + tokens[:-1]
        captured = logits + np.float32(shift) * np.eye(1, VOCABULARY, 0, dtype="<f4") if candidate is None else \
            np.asarray(candidate, dtype="<f4")
        for folder, mode, values in ((self.golden, "autoregressive_greedy", logits),
                                     (self.capture, "teacher_forced", captured)):
            directory = folder / "cases" / key
            directory.mkdir(parents=True)
            metadata = dict(schema_version=1, vocabulary_size=VOCABULARY, generated_positions=positions, temperature=0,
                            alignment=dict(mode=mode, prompt_ids_sha256=digest(prompt),
                                           continuation_ids_sha256=digest(tokens),
                                           conditioning_ids_sha256=digest(conditioning)))
            if folder == self.capture:
                metadata["capture"] = dict(executable_sha256="e" * 64, argv_sha256="a" * 64, rows=rows,
                                           truncated=truncated, logits_sha256="f" * 64, context_tokens=512, **run)
            elif checkpoint is not None:
                metadata["checkpoint"] = checkpoint
            (directory / "metadata.json").write_text(json.dumps(metadata))
            for name, ids in (("prompt_ids.json", prompt), ("token_ids.json", tokens),
                              ("conditioning_ids.json", conditioning)):
                (directory / name).write_text(canonical(ids))
            np.ascontiguousarray(values, dtype="<f4").tofile(directory / "logits.f32")
        with (self.capture / "cases.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(case=key, positions=positions)) + "\n")
        (self.golden / "MANIFEST.json").write_text("{}")
        self.planned = getattr(self, "planned", 0) + 1
        self.manifest(self.planned, hashlib.sha256(b"{}").hexdigest())
        return logits, tokens

    def manifest(self, cases, golden_manifest_sha256):
        (self.capture / "CAPTURE_MANIFEST.json").write_text(json.dumps(dict(
            plan_sha256="p" * 64, golden_manifest_sha256=golden_manifest_sha256, cases=cases)))

    def recorded(self, *options):
        output = self.root / ("record%d.json" % len(list(self.root.glob("record*.json"))))
        with contextlib.redirect_stdout(io.StringIO()):
            RECORD.main([str(self.golden), str(self.capture), "--output", str(output), *options])
        return json.loads(output.read_text())

    def test_identity_and_token_weight(self):
        self.case("set/a", 3)
        self.case("set/b", 5)
        record = self.recorded()
        self.assertEqual((record["cases"], record["positions"]), (2, 8))
        self.assertEqual(record["candidate_nll"], record["golden_nll"])
        self.assertEqual((record["delta_nll"], record["max_absolute_logit_delta"], record["rms_logit_delta"]), (0, 0, 0))
        self.assertEqual(record["top1"], dict(positions=8, agreements=8, agreement_percent=100.0))
        self.assertEqual(record["capture"]["rows"], 6)

    def test_weighted_mean(self):
        self.case("set/a", 2, shift=3.0)
        self.case("set/b", 6)
        scores = [RECORD.SCORE.score(self.golden / "cases" / key, self.capture / "cases" / key) for key in ("set/a", "set/b")]
        record = self.recorded()
        expected = math.fsum(score["candidate_nll"] * score["positions"] for score in scores) / 8
        self.assertAlmostEqual(record["candidate_nll"], expected, places=12)
        self.assertNotEqual(record["candidate_nll"], math.fsum(score["candidate_nll"] for score in scores) / 2)
        self.assertGreater(record["max_absolute_logit_delta"], 2.9)

    def test_compact_equals_full_likelihoods(self):
        self.case("set/a", 4, shift=0.5)
        with contextlib.redirect_stdout(io.StringIO()):
            RECORD.SCORE.main([str(self.golden / "cases/set/a"), "--write-compact",
                               str(self.golden / "cases/set/a/topk64.bin")])
        full, compact = self.recorded(), self.recorded("--compact")
        self.assertEqual(compact["reference"], "compact")
        self.assertEqual((compact["candidate_nll"], compact["top1"]), (full["candidate_nll"], full["top1"]))
        self.assertIn("kl_top_k_tail_mean", compact)

    def test_top5_and_kl_distribution(self):
        """Top-5 agreement and the pooled KL distribution, in both modes, beside the old fields: position 0's
        candidate ranks the golden's top-1 last (a miss; the top-5 sets share 4 IDs), position 1's is the golden's own
        row (a hit); a second case scores its golden against itself. Ties across the fifth place and the scorer's own
        top5 summary: golden_score_test.py."""
        golden = [[5, 4, 3, 2, 1, 0], [0, 5, 1, 1, 1, 1]]
        self.case("set/a", 2, logits=golden, candidate=[[0, 1, 2, 3, 4, 5], golden[1]])
        self.case("set/b", 3)
        for key in ("set/a", "set/b"):
            with contextlib.redirect_stdout(io.StringIO()):
                RECORD.SCORE.main([str(self.golden / "cases" / key), "--write-compact",
                                   str(self.golden / "cases" / key / "topk64.bin")])
        full, compact = self.recorded(), self.recorded("--compact")
        old = {"schema_version", "reference", "scorer_sha256", "golden_manifest_sha256", "plan_sha256", "keys_sha256",
               "capture", "golden_checkpoint", "cases", "positions", "weighting", "candidate_nll",
               "candidate_perplexity", "golden_nll", "golden_perplexity", "delta_nll", "top1", "certain", "uncertain",
               "per_case"}
        self.assertEqual(set(full), old | {"top5", "confident_flips", "kl_golden_candidate_distribution",
                                           "kl_golden_candidate_mean", "rms_logit_delta", "max_absolute_logit_delta"})
        self.assertEqual(set(compact), old | {"top5", "confident_flips", "kl_top_k_tail_distribution",
                                              "kl_top_k_tail_mean"})
        expected = dict(top_k=5, positions=5, golden_top1_in_candidate_top5=4,
                        golden_top1_in_candidate_top5_percent=80.0, overlap_mean=(0.8 + 1.0 + 3.0) / 5)
        for record in (full, compact):
            self.assertEqual({name: record["top5"][name] for name in expected if name != "overlap_mean"},
                             {name: value for name, value in expected.items() if name != "overlap_mean"})
            self.assertAlmostEqual(record["top5"]["overlap_mean"], expected["overlap_mean"], places=12)
            self.assertEqual([case["golden_top1_in_candidate_top5"] for case in record["per_case"]], [1, 3])
        rows = np.asarray(golden, dtype=np.float64)
        shifted = rows - rows.max(axis=1, keepdims=True)
        golden_log = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        reversed_rows = np.asarray([[0, 1, 2, 3, 4, 5]], dtype=np.float64)
        candidate_log = reversed_rows - reversed_rows.max() - np.log(np.exp(reversed_rows - reversed_rows.max()).sum())
        miss_kl = float(np.sum(np.exp(golden_log[0]) * (golden_log[0] - candidate_log[0])))
        distribution = full["kl_golden_candidate_distribution"]
        self.assertEqual(distribution["count"], 5)
        self.assertAlmostEqual(distribution["maximum"], miss_kl, places=9)
        self.assertEqual(distribution["minimum"], 0.0)
        self.assertAlmostEqual(distribution["mean"], miss_kl / 5, places=9)
        self.assertAlmostEqual(distribution["percentiles"]["99"], miss_kl * 0.96, places=9)
        # a vocabulary of 6 under top 64: the compact KL has no tail bucket and is the full KL
        self.assertAlmostEqual(compact["kl_top_k_tail_distribution"]["percentiles"]["99"], miss_kl * 0.96, places=9)

    def test_confident_flips_pooled(self):
        """Confident flips pooled over the cases, in both modes, and the threshold passed through: case a's position 0
        is confident (golden top-1 probability e^5 / (e^5 + 5)) and flipped, its position 1 confident and kept; case
        b's one position (e / (e + 5)) is confident only under a threshold of 0.3, and kept. Per position:
        golden_score_test.py."""
        self.case("set/a", 2, logits=[[5, 0, 0, 0, 0, 0]] * 2, candidate=[[0, 5, 0, 0, 0, 0], [5, 0, 0, 0, 0, 0]])
        self.case("set/b", 1, logits=[[1, 0, 0, 0, 0, 0]])
        for key in ("set/a", "set/b"):
            with contextlib.redirect_stdout(io.StringIO()):
                RECORD.SCORE.main([str(self.golden / "cases" / key), "--write-compact",
                                   str(self.golden / "cases" / key / "topk64.bin")])
        for options, threshold, confident in (((), 0.90, 2), (("--confident-probability", "0.3"), 0.3, 3)):
            for record in (self.recorded(*options), self.recorded("--compact", *options)):
                self.assertEqual(record["confident_flips"], dict(
                    threshold_probability=threshold, comparison="golden top-1 probability at least the threshold",
                    positions=3, confident_positions=confident, flips=1, flip_percent=100.0 / confident))
                self.assertEqual([case["confident_flips"] for case in record["per_case"]], [1, 0])

    def test_truncated_refused(self):
        self.case("set/a", 2, truncated=True)
        with self.assertRaisesRegex(ValueError, "truncated"):
            self.recorded()

    def test_mixed_runs_and_output_refused(self):
        self.case("set/a", 2, rows=6)
        self.case("set/b", 2, rows=1)
        with self.assertRaisesRegex(ValueError, "different runs"):
            self.recorded()
        output = self.root / "exists.json"
        output.write_text("{}")
        with self.assertRaisesRegex(ValueError, "exists"):
            RECORD.main([str(self.golden), str(self.capture), "--output", str(output)])

    def test_repeated_unfinished_and_other_golden_refused(self):
        self.case("set/a", 2)
        self.case("set/b", 2)
        lines = (self.capture / "cases.jsonl").read_text()
        (self.capture / "cases.jsonl").write_text(lines + lines.splitlines()[0] + "\n")
        with self.assertRaisesRegex(ValueError, "a case twice"):
            self.recorded()
        (self.capture / "cases.jsonl").write_text(lines)
        self.manifest(3, hashlib.sha256(b"{}").hexdigest())
        with self.assertRaisesRegex(ValueError, "unfinished"):
            self.recorded()
        self.manifest(2, hashlib.sha256(b"{}").hexdigest())
        (self.golden / "MANIFEST.json").write_text('{"other": 1}')
        with self.assertRaisesRegex(ValueError, "not the golden captured"):
            self.recorded()
        (self.golden / "MANIFEST.json").unlink()
        self.manifest(2, None)
        self.assertEqual(self.recorded()["cases"], 2)

    def test_checkpoint_bound(self):
        self.case("set/a", 2)
        self.assertEqual(self.recorded()["golden_checkpoint"], CHECKPOINT)
        metadata = self.capture / "cases/set/a/metadata.json"
        metadata.write_text(metadata.read_text().replace("c" * 64, "d" * 64))
        with self.assertRaisesRegex(ValueError, "another checkpoint's pack"):
            self.recorded()

    def test_unrecorded_checkpoint_is_the_first(self):
        legacy = dict(ORIGINAL, pack_header_sha256=RECORD.UNRECORDED_CHECKPOINT["pack_header_sha256"])
        self.case("set/a", 2, checkpoint=None, run=legacy)
        self.assertEqual(self.recorded()["golden_checkpoint"], RECORD.UNRECORDED_CHECKPOINT)
        metadata = self.capture / "cases/set/a/metadata.json"
        metadata.write_text(metadata.read_text().replace(legacy["pack_header_sha256"], "c" * 64))
        with self.assertRaisesRegex(ValueError, "another checkpoint's pack"):
            self.recorded()

    def test_mixed_checkpoints_refused(self):
        self.case("set/a", 2)
        self.case("set/b", 2, checkpoint=dict(CHECKPOINT, pack_header_digest=8))
        with self.assertRaisesRegex(ValueError, "2 checkpoints"):
            self.recorded()

    def test_map_capture_needs_its_descriptor(self):
        descriptor = self.root / "model.exl3map.descriptor.json"
        descriptor.write_text(json.dumps(dict(map=dict(native_pack_header_digest=7, pack_header_digest=9))))
        digest_of = hashlib.sha256(descriptor.read_bytes()).hexdigest()
        self.case("set/a", 2, run=dict(placement="tp4_fitq", weights="exl3", map="model.exl3map",
                                       pack_header_sha256="9" * 64, descriptor_sha256=digest_of))
        with self.assertRaisesRegex(ValueError, "--descriptor"):
            self.recorded()
        self.assertEqual(self.recorded("--descriptor", str(descriptor))["cases"], 1)
        other = self.root / "other.descriptor.json"
        other.write_text(json.dumps(dict(map=dict(native_pack_header_digest=7))))
        with self.assertRaisesRegex(ValueError, "not the descriptor the capture read"):
            self.recorded("--descriptor", str(other))
        descriptor.write_text(json.dumps(dict(map=dict(native_pack_header_digest=8, pack_header_digest=9))))
        metadata, rebuilt = self.capture / "cases/set/a/metadata.json", hashlib.sha256(descriptor.read_bytes())
        metadata.write_text(metadata.read_text().replace(digest_of, rebuilt.hexdigest()))
        with self.assertRaisesRegex(ValueError, "another checkpoint's pack"):
            self.recorded("--descriptor", str(descriptor))

    def test_established_map_without_descriptor(self):
        """A map capture that read no descriptor (an established pack, all of them checkpoint 1017's) scores against a
        golden of the 1017 pack, without --descriptor; a golden of another pack and any --descriptor are refused."""
        established = dict(placement="tp4_exl3", weights="exl3", map="model.exl3map", pack_header_sha256="9" * 64,
                           descriptor_sha256=None)
        self.case("set/a", 2, checkpoint=None, run=established)
        self.assertEqual(self.recorded()["golden_checkpoint"], RECORD.UNRECORDED_CHECKPOINT)
        descriptor = self.root / "model.exl3map.descriptor.json"
        descriptor.write_text(json.dumps(dict(map=dict(native_pack_header_digest=9828755287288720892))))
        with self.assertRaisesRegex(ValueError, "read no descriptor: --descriptor"):
            self.recorded("--descriptor", str(descriptor))
        golden = self.golden / "cases/set/a/metadata.json"
        golden.write_text(json.dumps(dict(json.loads(golden.read_text()), checkpoint=CHECKPOINT)))
        with self.assertRaisesRegex(ValueError, "established packs are checkpoint 1017's"):
            self.recorded()

    def test_case_keys(self):
        self.case("set/b", 1)
        self.case("other/a", 1)
        self.assertEqual(CASES.golden_keys(self.golden), (["other/a", "set/b"], "no index.json"))
        (self.golden / "index.json").write_text(json.dumps(dict(cases=[dict(set="set", id="b"), "other/a"])))
        self.assertEqual(CASES.golden_keys(self.golden)[1], "index.json lists the same 2 cases")
        (self.golden / "index.json").write_text(json.dumps(["set/b"]))
        with self.assertRaisesRegex(ValueError, "index.json lists 1 cases"):
            CASES.golden_keys(self.golden)
        (self.golden / "index.json").unlink()
        self.case("set-b/c", 1)  # '-' sorts before '/': the index and the folders compared as strings
        (self.golden / "index.json").write_text(json.dumps(dict(cases=["other/a", "set-b/c", "set/b"])))
        self.assertEqual(CASES.golden_keys(self.golden), (["other/a", "set-b/c", "set/b"],
                                                          "index.json lists the same 3 cases"))
        (self.golden / "index.json").unlink()
        (self.golden / "cases/bad set/x").mkdir(parents=True)
        (self.golden / "cases/bad set/x/metadata.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "outside"):
            CASES.golden_keys(self.golden)


if __name__ == "__main__":
    unittest.main()
