#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Host-only controls of make_golden_root.py. Run on Linux: python3 tools/golden/make_golden_root_test.py. A synthetic
pack header and synthetic captures in the layout `anemone capture` writes; no GPU.
"""
import contextlib
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np


def loaded(name):
    loader = importlib.machinery.SourceFileLoader(name, str(Path(__file__).with_name(name + ".py")))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


MAKE = loaded("make_golden_root")
RECORD = loaded("golden_capture_score")
CASES = loaded("golden_cases")
PACK = MAKE.make_pack
SCORE = MAKE.SCORE
VOCABULARY = 7
PROMPT = [1, 2, 3]
KEYS = ("set/b", "set/a", "other/c")  # run order; the roots list them sorted
POSITIONS = {"set/b": 4, "set/a": 1, "other/c": 3}


def canonical(ids):
    return json.dumps(ids, separators=(",", ":"))


class MakeGoldenRootTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="make_golden_root_")
        self.root = Path(self.temporary.name)
        self.pack = self.pack_file("pack.anemone", b"synthetic")
        self.identity = MAKE.pack_identity(self.pack)
        rng = np.random.default_rng(11)
        self.logits = {key: rng.normal(size=(POSITIONS[key], VOCABULARY)).astype("<f4") for key in KEYS}
        self.tokens = {key: self.logits[key].argmax(axis=1).tolist() for key in KEYS}

    def tearDown(self):
        self.temporary.cleanup()

    def pack_file(self, name, model_name):
        """A pack's header block, sealed, and one more block (only the header is read)"""
        size = 2 * PACK.PACK_BLOCK_BYTES
        path = self.root / name
        path.write_bytes(PACK.sealed_header_block(model_name, size, 0, 0, 1, 1, 1, 1).ljust(size, b"\0"))
        return path

    def capture(self, name, tokens, golden_manifest, header=None, weights="original", truncated=False):
        """A finished capture of KEYS: teacher-forced on tokens, the heads self.logits, the free runs the greedy ones"""
        root = self.root / name
        run = dict(executable_sha256="e" * 64, argv_sha256="a" * 64, rows=1, context_tokens=512, version="v",
                   placement="pp5", weights=weights, map=self.pack.name, descriptor_sha256=None,
                   pack_header_sha256=header or self.identity["pack_header_sha256"])
        for key in KEYS:
            folder = root / "cases" / key
            folder.mkdir(parents=True)
            forced, conditioning = tokens[key], PROMPT + tokens[key][:-1]
            hashes = dict(prompt_ids_sha256=SCORE.canonical_ids_digest(PROMPT),
                          continuation_ids_sha256=SCORE.canonical_ids_digest(forced),
                          conditioning_ids_sha256=SCORE.canonical_ids_digest(conditioning))
            (folder / "metadata.json").write_text(json.dumps(dict(
                schema_version=1, vocabulary_size=VOCABULARY, generated_positions=len(forced), temperature=0,
                alignment=dict(mode="teacher_forced", **hashes),
                capture=dict(run, truncated=truncated, logits_sha256="f" * 64, witnessed_positions=len(forced)))))
            for file_name, ids in (("prompt_ids.json", PROMPT), ("token_ids.json", forced),
                                   ("conditioning_ids.json", conditioning), ("native_drawn_ids.json", self.tokens[key]),
                                   ("free_token_ids.json", self.tokens[key])):
                (folder / file_name).write_text(canonical(ids))
            self.logits[key].tofile(folder / "logits.f32")
            bits = ["0x%08x" % value for value in
                    self.logits[key][np.arange(POSITIONS[key]), self.tokens[key]].view("<u4").tolist()]
            (folder / "free_logits.json").write_text(json.dumps(bits))
            (folder / "witness.json").write_text(json.dumps(dict(drawn=self.tokens[key], drawn_logit_bits=bits)))
            with (root / "cases.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(case=key, positions=len(forced))) + "\n")
        (root / "CAPTURE_MANIFEST.json").write_text(json.dumps(dict(
            plan_sha256="p" * 64, golden_manifest_sha256=golden_manifest, cases=len(KEYS), argv=["capture"],
            capture=run)))
        return root

    def quiet(self, *arguments):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            MAKE.main([str(argument) for argument in arguments])
        return json.loads(output.getvalue())

    def seeded(self):
        """pass 1 (forced on other tokens: the first token's alone) and its seed"""
        free = self.capture("free", {key: self.tokens[key][:1] * POSITIONS[key] for key in KEYS}, None)
        self.quiet("seed", free, self.root / "seed", "--pack", self.pack)
        return self.root / "seed"

    def made(self, seed_root, forced, name="golden"):
        return self.quiet("golden", seed_root, forced, self.root / name, "--pack", self.pack, "--dataset", "synthetic",
                          "--checkpoint", "Synthetic-1", "--revision", "abc123")

    def test_seed_and_golden(self):
        seed_root = self.seeded()
        self.assertEqual(CASES.golden_keys(seed_root)[0], sorted(KEYS))
        for key in KEYS:
            self.assertEqual(SCORE.ids_file(seed_root / "cases" / key / "token_ids.json"), self.tokens[key])
        forced = self.capture("forced", self.tokens, SCORE.digest_file(seed_root / "MANIFEST.json"))
        result = self.made(seed_root, forced)
        golden = self.root / "golden"
        self.assertEqual((result["cases"], result["positions"]), (len(KEYS), sum(POSITIONS.values())))
        self.assertEqual(CASES.golden_keys(golden), (sorted(KEYS), "index.json lists the same 3 cases"))
        manifest = SCORE.read_json(golden / "MANIFEST.json")
        self.assertEqual((golden / "MANIFEST.sha256").read_text(), f"{result['manifest_sha256']}  MANIFEST.json\n")
        self.assertEqual(len(manifest["files"]), 1 + len(KEYS) * len(MAKE.CASE_FILES))
        for entry in manifest["files"]:
            self.assertEqual(entry["sha256"], SCORE.digest_file(golden / entry["path"]))
        for key in KEYS:
            case = golden / "cases" / key
            metadata = SCORE.read_json(case / "metadata.json")
            self.assertEqual(metadata["alignment"]["mode"], "autoregressive_greedy")
            self.assertEqual(metadata["checkpoint"], dict(name="Synthetic-1", revision="abc123", **self.identity))
            self.assertEqual(metadata["producer"]["free_run"]["free_run_limit"], POSITIONS[key])
            score = SCORE.score(case, case)
            self.assertEqual((score["top1"]["agreements"], score["max_absolute_logit_delta"]), (POSITIONS[key], 0))
            self.assertEqual(SCORE.score_compact(case, case)["candidate_nll"], score["candidate_nll"])
        # a capture of the golden on the same pack is scored; one on another pack is refused
        scored = self.capture("candidate", self.tokens, result["manifest_sha256"])
        record = RECORD.record_of(golden, scored, False, 1.0, None)
        self.assertEqual(record["golden_checkpoint"]["name"], "Synthetic-1")
        other = self.capture("other_pack", self.tokens, result["manifest_sha256"], header="0" * 64)
        with self.assertRaisesRegex(ValueError, "another checkpoint's pack"):
            RECORD.record_of(golden, other, False, 1.0, None)

    def test_refusals(self):
        seed_root = self.seeded()
        digest = SCORE.digest_file(seed_root / "MANIFEST.json")
        cases = (("unread", dict(golden_manifest="0" * 64), "did not read"),
                 ("other_header", dict(golden_manifest=digest, header="0" * 64), "pack of header"),
                 ("map", dict(golden_manifest=digest, weights="exl3"), "original weights"),
                 ("truncated", dict(golden_manifest=digest, truncated=True), "truncated"))
        for name, options, message in cases:
            forced = self.capture(name, self.tokens, **options)
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                self.made(seed_root, forced)
        forced = self.capture("not_greedy", self.tokens, digest)
        (forced / "cases/set/b/native_drawn_ids.json").write_text(canonical([(self.tokens["set/b"][0] + 1) %
                                                                             VOCABULARY] + self.tokens["set/b"][1:]))
        with self.assertRaisesRegex(ValueError, "position 0: the draw is not the token"):
            self.made(seed_root, forced)
        forced = self.capture("other_bits", self.tokens, digest)
        witness = SCORE.read_json(forced / "cases/set/b/witness.json")
        witness["drawn_logit_bits"][2] = "0x00000000"
        (forced / "cases/set/b/witness.json").write_text(json.dumps(witness))
        with self.assertRaisesRegex(ValueError, "position 2: the draw's logit bits are not the free run's"):
            self.made(seed_root, forced)
        forced = self.capture("not_argmax", self.tokens, digest)
        self.logits["other/c"][1] *= -1
        self.logits["other/c"].tofile(forced / "cases/other/c/logits.f32")
        with self.assertRaisesRegex(ValueError, "lowest-ID argmax"):
            self.made(seed_root, forced)
        self.assertEqual(sorted(path.name for path in self.root.iterdir() if path.name.startswith(".")), [])
        (self.root / "zeros").write_bytes(bytes(2 * PACK.PACK_BLOCK_BYTES))
        with self.assertRaisesRegex(ValueError, "not a pack"):
            MAKE.pack_identity(self.root / "zeros")
        with self.assertRaisesRegex(ValueError, "shorter than"):
            MAKE.pack_identity(seed_root / "MANIFEST.json")
        with self.assertRaisesRegex(ValueError, "exists already"):
            self.quiet("seed", self.root / "free", seed_root, "--pack", self.pack)
        unfinished = self.root / "free/cases.jsonl"
        unfinished.write_text("".join(unfinished.read_text().splitlines(keepends=True)[1:]))
        with self.assertRaisesRegex(ValueError, "unfinished"):
            self.quiet("seed", self.root / "free", self.root / "seed2", "--pack", self.pack)


if __name__ == "__main__":
    unittest.main()
