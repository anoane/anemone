#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score every case of an `anemone capture` root against its golden dataset and aggregate the scores into a quality
record (the quality record an EXL3 map's descriptor cites).

    golden_capture_score.py GOLDEN_ROOT CAPTURE_ROOT --output RECORD_JSON [--compact] [--scores FOLDER]
                            [--certain-margin MARGIN] [--confident-probability P] [--descriptor MAP_DESCRIPTOR]

Each line of CAPTURE_ROOT/cases.jsonl (the capture's finished cases, in run order) is scored with
tools/golden_score.py: GOLDEN_ROOT/cases/<key> against CAPTURE_ROOT/cases/<key>, in full mode (the golden's logits.f32),
or with --compact against the golden's topk64.bin. A case the scorer refuses fails the whole record, as do a case
listed twice, a capture whose lines are not every case CAPTURE_MANIFEST.json plans (an unfinished capture is not
scored) and a GOLDEN_ROOT whose MANIFEST.json is not the one the capture read (its SHA-256, or both none). --scores keeps
each case's complete score JSON (FOLDER/<set>/<id>.json, create-only).

A capture is scored only against its own checkpoint's golden. A golden case's metadata.json names its checkpoint
(make_golden_root.py: checkpoint, with the pack's header SHA-256 and header digest); a golden without it is the
goldens' before that record, all of one pack, UNRECORDED_CHECKPOINT's. The cases must be of one checkpoint. A capture
on the original weights must have read that pack (its pack_header_sha256); a map's capture reads the map's own pack,
and its checkpoint is the native pack its map was built over: --descriptor names the map's descriptor
(<map>.descriptor.json, the one the capture read: its descriptor_sha256), whose map.native_pack_header_digest must be
the golden's header digest. Without --descriptor a map's capture is refused. A map capture that read no descriptor
(descriptor_sha256 null) is of an established pack, which the engine serves without one, and the model's only
established packs are checkpoint 1017's: it is scored against a golden of the 1017 pack alone (no --descriptor).

The record weights every position equally (token weight): NLL is the mean of the positions' NLL, perplexity its exp, and
top-1 agreement and the certain bucket are position counts, as top-5 agreement is (top5: the golden's top-1 among the
candidate's 5 highest logits, and the mean overlap of the two top-5 sets) and confident flips are (confident_flips:
the positions whose golden top-1 probability is at least --confident-probability, default 0.90, and among them those
whose candidate top-1 is another token, with their percent); in full mode the KL, the RMS logit delta
(pooled) and the largest |logit delta| too. The KL's distribution over every position (count, minimum, maximum, mean
and the percentiles 0 to 100, p99 among them) is kl_golden_candidate_distribution in full mode,
kl_top_k_tail_distribution (the compact top-64-and-tail KL) with --compact. Beside them it names the capture: the
golden MANIFEST.json's SHA-256 and the executable's,
the plan and argv digests, placement, weights, map, the EXL3 map's descriptor digest, rows and context (CAPTURE_MANIFEST.json and the cases'
metadata.json), the golden's checkpoint, the cases and positions, and the scorer's own SHA-256. The output is
create-only.

Measurement tool: not part of the engine. It needs NumPy, as golden_score.py does.
"""
import argparse
import hashlib
import importlib.machinery
import importlib.util
import json
import math
import sys
from pathlib import Path

SCORER_PATH = Path(__file__).resolve().parents[1] / "golden_score.py"
LOADER = importlib.machinery.SourceFileLoader("golden_score", str(SCORER_PATH))
SPEC = importlib.util.spec_from_loader(LOADER.name, LOADER)
SCORE = importlib.util.module_from_spec(SPEC)
LOADER.exec_module(SCORE)
RECORD_SCHEMA = 1
PERCENT = 100.0
CAPTURE_FIELDS = ("executable_sha256", "argv_sha256", "pack_header_sha256", "descriptor_sha256", "rows",
                  "context_tokens", "version", "placement", "weights", "map")
ORIGINAL_WEIGHTS = "original"  # the capture's weights of a run without a map
# The checkpoint of a golden whose cases record none: the goldens written before the record (the public 435-case
# dataset of the 1017 checkpoint) were all generated on one pack, of this header SHA-256 and header digest.
UNRECORDED_CHECKPOINT = dict(name="1017", recorded=False,
                             pack_header_sha256="66f95bdaca240dc67eb51626e039111ed6a8be649bc0d3ca3f48e8d594f7fc7f",
                             pack_header_digest=9828755287288720892)
CHECKPOINT_KEYS = ("pack_header_sha256", "pack_header_digest")


def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weighted(scores, name):
    """The position-weighted mean of a per-case mean."""
    total = sum(score["positions"] for score in scores)
    return math.fsum(score[name] * score["positions"] for score in scores) / total


def bucket(scores, name):
    positions = sum(score[name]["positions"] for score in scores)
    agreements = sum(score[name]["agreements"] for score in scores)
    return dict(positions=positions, agreements=agreements,
                agreement_percent=PERCENT * agreements / positions if positions else None)


def pooled_top5(scores):
    """Top-5 agreement over every position of the cases (golden_score.py's top5, pooled)."""
    rows = [row for score in scores for row in score["per_position"]]
    hits = sum(row["golden_top1_in_candidate_top5"] for row in rows)
    return dict(top_k=SCORE.AGREEMENT_TOP_K, positions=len(rows), golden_top1_in_candidate_top5=hits,
                golden_top1_in_candidate_top5_percent=PERCENT * hits / len(rows),
                overlap_mean=math.fsum(row["top5_overlap"] for row in rows) / len(rows))


def pooled_confident_flips(scores, confident_probability):
    """Confident flips over every position of the cases (golden_score.py's confident_flips, pooled)."""
    return SCORE.confident_flips_summary([row for score in scores for row in score["per_position"]],
                                         confident_probability)


def checkpoint_of(golden_case):
    """The checkpoint a golden case's metadata.json names, UNRECORDED_CHECKPOINT when it names none."""
    checkpoint = SCORE.read_json(golden_case / "metadata.json").get("checkpoint", UNRECORDED_CHECKPOINT)
    SCORE.require(isinstance(checkpoint, dict) and isinstance(checkpoint.get("pack_header_sha256"), str) and
                  type(checkpoint.get("pack_header_digest")) is int, "%s: a checkpoint without the pack's header "
                  "SHA-256 and header digest" % golden_case)
    return checkpoint


def checkpoint_check(capture, checkpoint, descriptor):
    """Refuses a capture of another checkpoint than the golden's: its pack on the original weights, else its map's
    native pack, which the map's descriptor names."""
    name = "%s (pack header SHA-256 %s, header digest %d)" % (checkpoint.get("name"), checkpoint["pack_header_sha256"],
                                                             checkpoint["pack_header_digest"])
    if capture.get("weights") == ORIGINAL_WEIGHTS:
        SCORE.require(capture.get("pack_header_sha256") == checkpoint["pack_header_sha256"], "the capture read the "
                      "pack of header SHA-256 %s, the golden is of checkpoint %s: another checkpoint's pack" % (
                          capture.get("pack_header_sha256"), name))
        return
    if capture.get("descriptor_sha256") is None:  # an established pack: the engine serves no other map without one
        SCORE.require(descriptor is None, "a capture of map %s read no descriptor: --descriptor names none of its" %
                      capture.get("map"))
        SCORE.require(checkpoint["pack_header_digest"] == UNRECORDED_CHECKPOINT["pack_header_digest"], "a capture of "
                      "map %s read no descriptor: an established pack, and the established packs are checkpoint "
                      "1017's, the golden is of checkpoint %s: another checkpoint's pack" % (capture.get("map"), name))
        return
    SCORE.require(descriptor is not None, "a capture of map %s: its checkpoint is the native pack its map was built "
                  "over, which only the map's descriptor names: give it (--descriptor)" % capture.get("map"))
    SCORE.require(digest_file(descriptor) == capture.get("descriptor_sha256"), "%s: not the descriptor the capture "
                  "read (its SHA-256 %s)" % (descriptor, capture.get("descriptor_sha256")))
    native = SCORE.read_json(descriptor).get("map", {}).get("native_pack_header_digest")
    SCORE.require(native == checkpoint["pack_header_digest"], "map %s was built over the pack of header digest %s, "
                  "the golden is of checkpoint %s: another checkpoint's pack" % (capture.get("map"), native, name))


def record_of(golden_root, capture_root, compact, certain_margin, scores_folder, descriptor=None,
              confident_probability=SCORE.DEFAULT_CONFIDENT_PROBABILITY):
    golden_root, capture_root = Path(golden_root), Path(capture_root)
    manifest = json.loads((capture_root / "CAPTURE_MANIFEST.json").read_text())
    lines = [json.loads(line) for line in (capture_root / "cases.jsonl").read_text().splitlines() if line]
    SCORE.require(lines, "%s: cases.jsonl lists no finished case" % capture_root)
    keys = [line["case"] for line in lines]
    SCORE.require(len(set(keys)) == len(keys), "cases.jsonl lists a case twice: %s" % sorted(
        key for key in set(keys) if keys.count(key) > 1)[:4])
    SCORE.require(len(keys) == manifest["cases"], "cases.jsonl holds %d cases, the capture plans %d: an unfinished "
                  "capture is not scored" % (len(keys), manifest["cases"]))
    golden_manifest = golden_root / "MANIFEST.json"
    scored = digest_file(golden_manifest) if golden_manifest.exists() else None
    SCORE.require(scored == manifest.get("golden_manifest_sha256"), "the golden scored is not the golden captured: "
                  "MANIFEST.json's SHA-256 %s, the capture's %s" % (scored, manifest.get("golden_manifest_sha256")))
    metadata, captures, checkpoints = {}, set(), set()
    for key in keys:
        metadata[key] = json.loads((capture_root / "cases" / key / "metadata.json").read_text())
        SCORE.require(not metadata[key]["capture"]["truncated"], "%s: a truncated capture (--capture_positions) is not "
                      "scored: its positions are not the golden's" % key)
        captures.add(json.dumps({name: metadata[key]["capture"].get(name) for name in CAPTURE_FIELDS}, sort_keys=True))
        checkpoints.add(json.dumps(checkpoint_of(golden_root / "cases" / key), sort_keys=True))
    SCORE.require(len(captures) == 1, "the cases were captured by different runs: %d capture records" % len(captures))
    SCORE.require(len(checkpoints) == 1, "the golden's cases are of %d checkpoints" % len(checkpoints))
    capture, checkpoint = json.loads(captures.pop()), json.loads(checkpoints.pop())
    checkpoint_check(capture, checkpoint, descriptor)
    scores, cases = [], []
    for key in keys:
        candidate = capture_root / "cases" / key
        score = (SCORE.score_compact if compact else SCORE.score)(golden_root / "cases" / key, candidate, certain_margin,
                                                                  confident_probability=confident_probability)
        if scores_folder is not None:
            path = Path(scores_folder) / (key + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(score, indent=2, sort_keys=True, allow_nan=False) + "\n")
        scores.append(score)
        cases.append(dict(case=key, positions=score["positions"], candidate_nll=score["candidate_nll"],
                          golden_nll=score["golden_nll"], top1=score["top1"],
                          golden_top1_in_candidate_top5=score["top5"]["golden_top1_in_candidate_top5"],
                          confident_flips=score["confident_flips"]["flips"],
                          first_divergence=(score.get("free_running") or {}).get("first_divergence_index"),
                          logits_sha256=metadata[key]["capture"]["logits_sha256"]))
    positions = sum(score["positions"] for score in scores)
    candidate_nll, golden_nll = weighted(scores, "candidate_nll"), weighted(scores, "golden_nll")
    certain = [score["certain"] for score in scores]
    record = dict(schema_version=RECORD_SCHEMA, reference="compact" if compact else "full",
                  scorer_sha256=digest_file(SCORER_PATH), golden_manifest_sha256=manifest.get("golden_manifest_sha256"),
                  plan_sha256=manifest.get("plan_sha256"), keys_sha256=manifest.get("keys_sha256"),
                  capture=capture, golden_checkpoint=checkpoint, cases=len(scores), positions=positions,
                  weighting="every position equally (token weight)", candidate_nll=candidate_nll,
                  candidate_perplexity=SCORE.perplexity(candidate_nll), golden_nll=golden_nll,
                  golden_perplexity=SCORE.perplexity(golden_nll), delta_nll=candidate_nll - golden_nll,
                  top1=bucket(scores, "top1"),
                  certain=dict(threshold_logit_margin=certain_margin,
                               positions=sum(entry["positions"] for entry in certain),
                               agreements=sum(entry["agreements"] for entry in certain)),
                  uncertain=bucket(scores, "uncertain"), per_case=cases, top5=pooled_top5(scores),
                  confident_flips=pooled_confident_flips(scores, confident_probability))
    kl_name = "kl_top_k_tail" if compact else "kl_golden_candidate"
    record[kl_name + "_distribution"] = SCORE.distribution([row[kl_name] for score in scores
                                                            for row in score["per_position"]])
    if not compact:
        squared = math.fsum(score["rms_logit_delta"] ** 2 * score["positions"] for score in scores)
        record.update(kl_golden_candidate_mean=math.fsum(score["kl_golden_candidate"]["mean"] * score["positions"]
                                                         for score in scores) / positions,
                      rms_logit_delta=math.sqrt(squared / positions),
                      max_absolute_logit_delta=max(score["max_absolute_logit_delta"] for score in scores))
    else:
        record.update(kl_top_k_tail_mean=math.fsum(score["kl_top_k_tail"]["mean"] * score["positions"]
                                                   for score in scores) / positions)
    return record


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("golden_root", type=Path)
    parser.add_argument("capture_root", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="the record, written once")
    parser.add_argument("--compact", action="store_true", help="score against each golden case's topk64.bin")
    parser.add_argument("--scores", type=Path, help="keep each case's score JSON here (create-only)")
    parser.add_argument("--certain-margin", type=float, default=SCORE.DEFAULT_CERTAIN_MARGIN)
    parser.add_argument("--confident-probability", type=float, default=SCORE.DEFAULT_CONFIDENT_PROBABILITY,
                        help="a confident position's least golden top-1 probability (inclusive)")
    parser.add_argument("--descriptor", type=Path, help="a map's capture: the map's descriptor, naming its native pack")
    options = parser.parse_args(arguments)
    SCORE.require(not options.output.exists(), "output exists already: %s" % options.output)
    record = record_of(options.golden_root, options.capture_root, options.compact, options.certain_margin,
                       options.scores, options.descriptor, options.confident_probability)
    with options.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({name: record[name] for name in ("reference", "cases", "positions", "candidate_nll",
                                                       "golden_nll", "delta_nll", "top1", "confident_flips")},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, OverflowError, KeyError, TypeError) as error:
        print("golden_capture_score refused: %s" % error, file=sys.stderr)
        raise SystemExit(1)
