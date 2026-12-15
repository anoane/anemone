#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Make a golden dataset root (tools/golden_score.md) from two `anemone capture` passes on one pack.

    make_golden_root.py seed FREE_CAPTURE SEED --pack PACK
    make_golden_root.py golden SEED FORCED_CAPTURE ROOT --pack PACK --dataset NAME --checkpoint NAME
                        --revision REVISION

A golden is a T=0 generation with every position's full F32 head, made in two passes of `anemone capture`:
- pass 1, `--capture_free=1` over any root of the cases' prompts (a case's free run is an ordinary T=0 command of its
  prompt, at most as many tokens as the case keeps); `seed` writes SEED, a root of the same prompts whose token_ids.json
  are those free tokens and free_logits.json their logit bits (mode autoregressive_greedy, no heads), with index.json
  and MANIFEST.json;
- pass 2, the capture of SEED itself (`--capture_golden=SEED`, the logits store): every position's head teacher-forced
  on the free tokens; `golden` checks that it is the free run's greedy generation (every native draw its token, the
  draw's logit bits the free run's, and every row's lowest-ID argmax its token, as golden_score.py --write-compact
  requires) and writes ROOT.
Both passes must have read PACK (their pack_header_sha256 the SHA-256 of its header record) on its original weights,
every case finished; pass 2 must have read SEED (its golden_manifest_sha256 that of SEED's MANIFEST.json), none of its
cases truncated, and each case's IDs be SEED's.

ROOT/cases/<set>/<id>/ holds metadata.json (schema 1, temperature 0, alignment autoregressive_greedy with the three
hashes; checkpoint: NAME, REVISION, the pack's file name, bytes, header digest and header SHA-256, which
golden_capture_score.py binds a capture to; producer: pass 2's capture object, argv and plan digest, and pass 1's),
prompt_ids.json, token_ids.json, conditioning_ids.json (pass 2's: the driver's committed history), logits.f32 (pass
2's, hard-linked on one file system, else copied) and topk64.bin (golden_score.py --write-compact). ROOT/index.json
lists the cases (key, set, id, prompt and generated counts, golden NLL and perplexity) and the checkpoint;
ROOT/MANIFEST.json every other file's path, bytes and SHA-256, and MANIFEST.sha256 seals it. SEED and ROOT are written
beside their path and renamed into place: create-only. One JSON line on stdout sums the result.

Measurement tool: not part of the engine. It needs NumPy, as golden_score.py does.
"""
import argparse
import errno
import hashlib
import importlib.machinery
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCORER_PATH = HERE.parent / "golden_score.py"
LOADER = importlib.machinery.SourceFileLoader("golden_score", str(SCORER_PATH))
SCORE = importlib.util.module_from_spec(importlib.util.spec_from_loader(LOADER.name, LOADER))
LOADER.exec_module(SCORE)
sys.path.insert(0, str(HERE.parent / "convert"))
import make_pack  # noqa: E402  the pack header's layout and digest

SCHEMA_VERSION = 1
GOLDEN_MODE = "autoregressive_greedy"
ORIGINAL_WEIGHTS = "original"  # the capture's weights of a run without a map
MANIFEST_NAMES = ("MANIFEST.json", "MANIFEST.sha256")
ID_FILES = ("prompt_ids.json", "token_ids.json", "conditioning_ids.json")
LOGITS_FILE = "logits.f32"
FREE_BITS_FILE = "free_logits.json"  # the free run's tokens' logit bits ("0x%08x" strings)
CASE_FILES = ("metadata.json",) + ID_FILES + (LOGITS_FILE, SCORE.COMPACT_FILE)
OBSERVED_INPUTS = ("anemone capture: conditioning_ids.json is the driver's committed history read at the case's last "
                   "landing; every row's witness checked (its position and input token, the draw the lowest-ID argmax)")


def canonical(ids):
    return json.dumps(ids, separators=(",", ":"), ensure_ascii=True)


def written(path, value):
    """value as JSON (a list of IDs canonical, as the hashes are), create-only"""
    with Path(path).open("x", encoding="ascii") as stream:
        stream.write(canonical(value) if isinstance(value, list) else
                     json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def pack_identity(path):
    """The pack's file name, bytes, header digest and header SHA-256 (of the header record's bytes, as the capture's
    pack_header_sha256), its header checked: magic, format version, block size, its size the file's and its digest."""
    path = Path(path)
    with path.open("rb") as stream:
        block = stream.read(make_pack.PACK_BLOCK_BYTES)
    SCORE.require(len(block) == make_pack.PACK_BLOCK_BYTES, f"{path}: shorter than a pack's header block")
    header = make_pack.HEADER_RECORD.unpack_from(block)
    offset, count = make_pack.HEADER_FIELDS["header_digest"]
    unsealed = block[:offset] + bytes(count) + block[offset + count:]
    SCORE.require(header[:3] == (make_pack.PACK_MAGIC, make_pack.PACK_FORMAT_VERSION, make_pack.PACK_BLOCK_BYTES) and
                  header[4] == path.stat().st_size and make_pack.digest_of(unsealed) == header[11],
                  f"{path}: not a pack whose header holds (magic, format version, block size, bytes, digest)")
    return dict(pack=path.name, pack_bytes=header[4], pack_header_digest=header[11],
                pack_header_sha256=hashlib.sha256(block[:make_pack.HEADER_RECORD.size]).hexdigest())


def finished_capture(root, pack):
    """A capture root's manifest and its cases' keys in run order: every case finished, on the original weights of
    the pack."""
    root = Path(root)
    manifest = SCORE.read_json(root / "CAPTURE_MANIFEST.json")
    keys = [json.loads(line)["case"] for line in (root / "cases.jsonl").read_text().splitlines() if line]
    SCORE.require(keys and len(set(keys)) == len(keys) == manifest["cases"], f"{root}: cases.jsonl lists {len(keys)} "
                  f"cases ({len(set(keys))} distinct), the capture plans {manifest['cases']}: an unfinished capture")
    capture = manifest["capture"]
    SCORE.require(capture.get("weights") == ORIGINAL_WEIGHTS, f"{root}: weights {capture.get('weights')}: a golden "
                  f"is generated on the original weights")
    SCORE.require(capture.get("pack_header_sha256") == pack["pack_header_sha256"], f"{root}: captured on the pack "
                  f"of header SHA-256 {capture.get('pack_header_sha256')}, not {pack['pack']}'s")
    return manifest, keys


def sealed(root, dataset, extra):
    """MANIFEST.json (every file but MANIFEST_NAMES: its path, bytes and SHA-256) and MANIFEST.sha256; its SHA-256"""
    files = sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())
    written(root / "MANIFEST.json", dict(dataset=dataset, schema_version=SCHEMA_VERSION, hash_algorithm="SHA256",
                                         excludes=list(MANIFEST_NAMES), **extra,
                                         files=[dict(path=name, bytes=(root / name).stat().st_size,
                                                     sha256=SCORE.digest_file(root / name)) for name in files]))
    digest = SCORE.digest_file(root / "MANIFEST.json")
    (root / "MANIFEST.sha256").write_text(f"{digest}  MANIFEST.json\n", encoding="ascii")
    return digest


def published(target, build):
    """build(folder) into a new folder beside target, then renamed to target; nothing is left on a failure"""
    target = Path(target)
    SCORE.require(not target.exists(), f"{target} exists already")
    folder = Path(tempfile.mkdtemp(prefix=f".{target.name}.building.", dir=target.parent))
    try:
        result = build(folder)
        SCORE.require(not target.exists(), f"{target} exists already")
        folder.rename(target)
        return result
    finally:
        if folder.exists():
            shutil.rmtree(folder)


def seed(free_root, seed_root, pack_path):
    pack, free_root = pack_identity(pack_path), Path(free_root)
    manifest, keys = finished_capture(free_root, pack)

    def build(folder):
        for key in keys:
            source, target = free_root / "cases" / key, folder / "cases" / key
            metadata = SCORE.read_json(source / "metadata.json")
            vocabulary = metadata["vocabulary_size"]
            prompt = SCORE.ids_file(source / "prompt_ids.json", vocabulary)
            tokens = SCORE.ids_file(source / "free_token_ids.json", vocabulary)
            SCORE.require(prompt and 0 < len(tokens) <= metadata["generated_positions"], f"{key}: no prompt, or a free "
                          f"run of {len(tokens)} tokens, its limit {metadata['generated_positions']}")
            target.mkdir(parents=True)
            bits = SCORE.read_json(source / FREE_BITS_FILE)
            SCORE.require(isinstance(bits, list) and len(bits) == len(tokens), f"{key}: {FREE_BITS_FILE} holds no bits "
                          f"a free token")
            written(target / "prompt_ids.json", prompt)
            written(target / "token_ids.json", tokens)
            written(target / FREE_BITS_FILE, bits)
            written(target / "metadata.json", dict(
                schema_version=SCHEMA_VERSION, vocabulary_size=vocabulary, generated_positions=len(tokens),
                temperature=0, alignment=dict(mode=GOLDEN_MODE, prompt_ids_sha256=SCORE.canonical_ids_digest(prompt),
                                              continuation_ids_sha256=SCORE.canonical_ids_digest(tokens)),
                seed=dict(free_run_limit=metadata["generated_positions"], capture=metadata["capture"],
                          argv=manifest["argv"], plan_sha256=manifest["plan_sha256"])))
        written(folder / "index.json", dict(schema_version=SCHEMA_VERSION, cases=sorted(keys)))
        return dict(seed=str(seed_root), cases=len(keys), manifest_sha256=sealed(folder, Path(seed_root).name, {}))

    return published(seed_root, build)


def linked(source, target):
    """target a hard link of source, or its copy across file systems"""
    try:
        os.link(source, target)
    except OSError as error:
        if error.errno not in (errno.EXDEV, errno.EPERM, errno.EMLINK):
            raise
        shutil.copyfile(source, target)


def golden(seed_root, forced_root, root, pack_path, dataset, checkpoint, revision):
    pack, seed_root, forced_root = pack_identity(pack_path), Path(seed_root), Path(forced_root)
    manifest, keys = finished_capture(forced_root, pack)
    SCORE.require(manifest.get("golden_manifest_sha256") == SCORE.digest_file(seed_root / "MANIFEST.json"),
                  f"{forced_root} did not read {seed_root} (its MANIFEST.json's SHA-256)")
    SCORE.require(sorted(keys) == SCORE.read_json(seed_root / "index.json")["cases"],
                  f"{forced_root}'s cases are not {seed_root}'s")
    identity = dict(name=checkpoint, revision=revision, **pack)

    def build(folder):
        cases = []
        for key in sorted(keys):
            source, target = forced_root / "cases" / key, folder / "cases" / key
            forced = SCORE.load_capture(source, with_logits=False)
            capture, vocabulary = forced["metadata"]["capture"], forced["vocabulary_size"]
            SCORE.require(not capture["truncated"] and capture.get("store") is None, f"{key}: a truncated capture, "
                          f"or one without {LOGITS_FILE}")
            seeded = seed_root / "cases" / key
            SCORE.require(forced["prompt_ids"] == SCORE.ids_file(seeded / "prompt_ids.json") and
                          forced["token_ids"] == SCORE.ids_file(seeded / "token_ids.json"), f"{key}: not SEED's IDs")
            drawn = SCORE.ids_file(source / "native_drawn_ids.json", vocabulary)
            witness = SCORE.read_json(source / "witness.json")
            for name, forced_values, free_values in (
                    ("the draw is not the token", drawn, forced["token_ids"]),
                    ("the draw's logit bits are not the free run's", witness["drawn_logit_bits"],
                     SCORE.read_json(seeded / FREE_BITS_FILE))):
                other = next((index for index, (value, free) in enumerate(zip(forced_values, free_values))
                              if value != free), None if len(forced_values) == len(free_values) else len(free_values))
                SCORE.require(other is None, f"{key}: position {other}: {name}: not the free run's greedy generation")
            target.mkdir(parents=True)
            for name in ID_FILES:
                shutil.copyfile(source / name, target / name)
            linked(source / LOGITS_FILE, target / LOGITS_FILE)
            set_name, case_id = key.split("/")
            alignment = {name: forced["metadata"]["alignment"][name] for name in
                         ("prompt_ids_sha256", "continuation_ids_sha256", "conditioning_ids_sha256")}
            written(target / "metadata.json", dict(
                schema_version=SCHEMA_VERSION, vocabulary_size=vocabulary, generated_positions=forced["positions"],
                temperature=0, key=key, set=set_name, id=case_id, prompt_tokens=len(forced["prompt_ids"]),
                alignment=dict(mode=GOLDEN_MODE, observed_input_provenance=OBSERVED_INPUTS, **alignment),
                checkpoint=identity, producer=dict(capture=capture, argv=manifest["argv"],
                                                   plan_sha256=manifest["plan_sha256"],
                                                   free_run=SCORE.read_json(seeded / "metadata.json")["seed"])))
            compact = SCORE.write_compact(target, target / SCORE.COMPACT_FILE)
            golden_logprob = SCORE.read_compact(target / SCORE.COMPACT_FILE, forced["positions"],
                                                vocabulary)[1]["golden_logprob"]
            nll = -math.fsum(golden_logprob.tolist()) / forced["positions"]
            cases.append(dict(key=key, set=set_name, id=case_id, prompt_tokens=len(forced["prompt_ids"]),
                              generated_positions=forced["positions"], golden_nll=nll,
                              golden_perplexity=SCORE.perplexity(nll), compact_top_k=compact["top_k"],
                              prompt_ids_sha256=alignment["prompt_ids_sha256"]))
        positions = sum(case["generated_positions"] for case in cases)
        nll = math.fsum(case["golden_nll"] * case["generated_positions"] for case in cases) / positions
        by_set = {}
        for case in cases:
            by_set[case["set"]] = by_set.get(case["set"], 0) + 1
        written(folder / "index.json", dict(
            dataset=dataset, schema_version=SCHEMA_VERSION, vocabulary_size=vocabulary, checkpoint=identity,
            mode=GOLDEN_MODE, temperature=0, case_files=list(CASE_FILES),
            counts=dict(cases=len(cases), positions=positions, by_set=by_set), golden_nll=nll,
            golden_perplexity=SCORE.perplexity(nll), cases=cases))
        return dict(root=str(root), checkpoint=checkpoint, cases=len(cases), positions=positions, golden_nll=nll,
                    manifest_sha256=sealed(folder, dataset, dict(checkpoint=identity)))

    return published(root, build)


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    steps = parser.add_subparsers(dest="step", required=True)
    seeding = steps.add_parser("seed", allow_abbrev=False, help="pass 1's free runs into SEED")
    seeding.add_argument("free_capture", type=Path)
    seeding.add_argument("seed", type=Path)
    seeding.add_argument("--pack", type=Path, required=True)
    making = steps.add_parser("golden", allow_abbrev=False, help="pass 2's capture of SEED into ROOT")
    making.add_argument("seed", type=Path)
    making.add_argument("forced_capture", type=Path)
    making.add_argument("root", type=Path)
    making.add_argument("--pack", type=Path, required=True)
    making.add_argument("--dataset", required=True, help="the dataset's name, in MANIFEST.json and index.json")
    making.add_argument("--checkpoint", required=True, help="the checkpoint's name, as its model card gives it")
    making.add_argument("--revision", required=True, help="the checkpoint's source revision (its repository commit)")
    options = parser.parse_args(arguments)
    result = seed(options.free_capture, options.seed, options.pack) if options.step == "seed" else \
        golden(options.seed, options.forced_capture, options.root, options.pack, options.dataset, options.checkpoint,
               options.revision)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, OverflowError, KeyError, TypeError) as error:
        print(f"make_golden_root refused: {error}", file=sys.stderr)
        raise SystemExit(1)
