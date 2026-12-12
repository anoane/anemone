#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Choose equal-byte gate/up widths from finished fitq_ldlq.py --refit encodes. CPU only.
Design credit: Morrowmake FITQ and TensorFold, Apache-2.0, design only.

    fitq_allocate.py --fitq base.fitq --fitq cold.fitq --fitq hot.fitq --probes probes.jsonl --out choices.json
    fitq_sidecar.py --fitq down.fitq --fitq base.fitq --fitq cold.fitq --fitq hot.fitq --selection choices.json ...

Repeat --fitq for gate_up files covering one or more complete layers. Each expert must have one t2p5 record and one
alternative (t2 or t3) from the same calibration, each with its .done log. The sidecar also needs those layers' t3
down records. Input headers and logged hashes are checked here. Pass --payload to fitq_sidecar.py to read all bytes.

Each --probes JSON line is a matched FP32 gate/up perturbation experiment on calibration rows, one per layer/domain.
For example {"layer":0,"domain":"code","low_kl":0.012,"low_mse":0.035,"high_kl":0.002,"high_mse":0.001}.
Measure forward KL against clean logits over the same target tokens and relative weight MSE at both precisions.
Use low precision (e.g. t2p5 noise) and high precision (e.g. t5 noise) with identical routing and token masks.
Optionally supply "per_hit", the vector of routed output error energy per hit, in expert order, in every probe.
--proxy-only explicitly skips these external probes, using unit layer slopes. Neither mode estimates held-out KL.
"""
import argparse
import json
import math
import pathlib
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fitq_sidecar as sidecar  # noqa: E402
from fitq_sidecar import fitq_file  # noqa: E402

MIDDLE = "t2p5"
STEP = {"t2": -1, "t3": 1}  # half bits per weight relative to MIDDLE
MIN_KL_DELTA, MIN_MSE_DELTA = 1e-15, 1e-12
WORST_DOMAIN_WEIGHT = 0.3


@dataclass(frozen=True)
class Candidate:
    code: str
    signature: str
    routes: int
    error: float


def nonnegative(value, field):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{field}: expected a finite nonnegative number")
    return value


def sensitivity(probes, layers):
    """Cancel each group's shared floor before allocating damage to experts. The same shares serve both probes."""
    domains, energy = defaultdict(dict), defaultdict(list)
    for probe in probes:
        if not isinstance(probe, dict):
            raise ValueError("expected an object per probe")
        layer, domain = probe.get("layer"), probe.get("domain")
        if type(layer) is not int or layer not in layers or not isinstance(domain, str) or not domain.strip():
            raise ValueError(f"invalid probe layer or domain: {layer!r}, {domain!r}")
        if layer in domains[domain]:
            raise ValueError(f"duplicate probe for layer {layer}, domain {domain}")
        loss = nonnegative(probe.get("low_kl"), "low_kl") - nonnegative(probe.get("high_kl"), "high_kl")
        error = nonnegative(probe.get("low_mse"), "low_mse") - nonnegative(probe.get("high_mse"), "high_mse")
        slope = loss / error if loss > MIN_KL_DELTA and error > MIN_MSE_DELTA else 0.0
        domains[domain][layer] = nonnegative(slope, "slope")
        if "per_hit" in probe:
            vector = probe["per_hit"]
            if not isinstance(vector, list) or len(vector) != sidecar.EXPERTS:
                raise ValueError("per_hit needs one value per expert")
            norm = math.hypot(*(nonnegative(value, "per_hit") for value in vector))
            if not norm or not math.isfinite(norm):
                raise ValueError("invalid per_hit norm")
            energy[layer].append([value / norm for value in vector])
    if not domains or any(set(values) != set(layers) for values in domains.values()):
        raise ValueError("each probe domain must cover every selected layer")
    if energy and any(len(energy[layer]) != len(domains) for layer in layers):
        raise ValueError("supply per_hit for every probe or none")
    # All layers share a width ladder. Its common reference error cancels in the median normalization.
    scales = {domain: statistics.median([value for value in values.values() if value > 0] or [1.0])
              for domain, values in domains.items()}
    combined = {}
    for layer in layers:
        relative = [domains[domain][layer] / scales[domain] for domain in sorted(domains)]
        combined[layer] = WORST_DOMAIN_WEIGHT * max(relative) + (1 - WORST_DOMAIN_WEIGHT) * statistics.fmean(relative)
    return combined, {layer: list(map(max, zip(*vectors))) for layer, vectors in energy.items()}


def candidates(paths):
    """Check all gate/up headers and .done logs without paging the weight payloads into RAM."""
    grouped, calibration = defaultdict(dict), {}
    for path in paths:
        header, _, _ = fitq_file.read_header(path)
        tensors, meta = header["tensors"], header["meta"]
        if fitq_file.check_records(tensors):
            raise ValueError(f"{path}: expected packed and signs records only")
        hashes = meta["tensor_sha256"]
        recipe = meta["recipe"]
        rows = recipe["rows"]
        if not isinstance(rows, dict):
            raise ValueError(f"{path}: expected a row capture")
        seen = set()
        with open(str(path) + ".done") as stream:
            for line in stream:
                entry = json.loads(line, object_pairs_hook=fitq_file.unique_object)
                name = entry.get("name") if isinstance(entry, dict) else None
                if (not isinstance(name, str) or name not in hashes or name in seen or
                        entry.get("sha256") != hashes[name]):
                    raise ValueError(f"{path}: unknown, repeated or mismatched .done record {name!r}")
                seen.add(name)
                record = tensors[name]
                if record["kind"] == "signs":
                    continue
                match = re.fullmatch(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.gate_up", name)
                if not match:
                    raise ValueError(f"{name}: supply only gate_up files")
                layer, expert = map(int, match.groups())
                if not 0 <= layer < sidecar.LAYERS or not 0 <= expert < sidecar.EXPERTS or layer != record["layer"]:
                    raise ValueError(f"{name}: invalid layer or expert")
                sidecar.checked_record({name: (header, record)}, layer, expert, "gate_up")
                # A base may cover several layers while each alternate covers one. Their dump manifests then differ.
                capture = (meta["model"], meta["seeds"], recipe["hessians"], rows["folders"], rows["most_rows"],
                           hashes[record["sign_in"]])
                if capture != calibration.setdefault(layer, capture):
                    raise ValueError(f"{name}: different calibration or signs")
                routes = entry.get("routed_rows")
                if type(routes) is not int or routes < 0 or "proxy_after" not in entry:
                    raise ValueError(f"{name}: expected fitq_ldlq.py --refit row count and error")
                error = nonnegative(entry["proxy_after"], name)
                options = grouped[layer].setdefault(expert, {})
                slot = "base" if record["code"] == MIDDLE else "alternate"
                if slot in options or any(other.routes != routes for other in options.values()):
                    raise ValueError(f"{name}: duplicate {slot} or inconsistent route count")
                options[slot] = Candidate(record["code"], meta["signature"], routes, error)
        if seen != set(tensors):
            raise ValueError(f"{path}: incomplete .done log")
    if not grouped:
        raise ValueError("no gate_up records")
    for layer, experts in grouped.items():
        if len(experts) != sidecar.EXPERTS or any(len(options) != 2 for options in experts.values()):
            raise ValueError(f"layer {layer}: expected t2p5 and one alternate for every expert")
    return grouped


def layer_options(deltas):
    """Cheapest legal substitutions per net half-bit step. With t2p5 present, only one direction is allowed.
    Without t2p5 every expert must take its single alternate, the only other possibility."""
    choices = {0: (0.0, ())}
    for direction in STEP.values():
        ranked = sorted((cost, expert) for expert, (step, cost) in enumerate(deltas) if step == direction)
        changed, total = [], 0.0
        for cost, expert in ranked:
            changed.append(expert)
            total += cost
            choices[direction * len(changed)] = (total, tuple(changed))
    balance = sum(step for step, _ in deltas)
    total = math.fsum(cost for _, cost in deltas)
    if balance not in choices or total < choices[balance][0]:
        choices[balance] = (total, tuple(range(len(deltas))))
    return choices


def balanced(options):
    """Dynamic program over layers and total half-bit steps. Break equal-cost ties by changing fewer records."""
    costs, history = {0: (0.0, 0)}, {}
    for layer in sorted(options):
        updated, previous = {}, {}
        for running, (cost, count) in costs.items():
            for step, (price, experts) in options[layer].items():
                balance = running + step
                candidate = (cost + price, count + len(experts))
                if balance not in updated or candidate < updated[balance]:
                    updated[balance] = candidate
                    previous[balance] = step
        history[layer], costs = previous, updated
    selected, balance = {}, 0
    for layer in reversed(history):
        step = history[layer][balance]
        selected[layer] = set(options[layer][step][1])
        balance -= step
    return selected


def allocate(grouped, probes):
    slopes, energy = sensitivity(probes, grouped) if probes is not None else (dict.fromkeys(grouped, 1.0), {})
    options, baseline, stream_bytes = {}, [], 0
    for layer, experts in grouped.items():
        # One pseudo-hit avoids excluding cold experts. Dampen both usage and optional per-hit energy with sqrt.
        weights = [math.sqrt(experts[index]["base"].routes + 1) for index in range(sidecar.EXPERTS)]
        if energy:
            weights = [weight * math.sqrt(value) for weight, value in zip(weights, energy[layer], strict=True)]
        normalizer = math.fsum(weights)
        deltas = []
        for expert, weight in enumerate(weights):
            base, alternate = experts[expert]["base"], experts[expert]["alternate"]
            factor = slopes[layer] * (weight / normalizer)
            baseline.append(factor * base.error)
            deltas.append((STEP[alternate.code], factor * (alternate.error - base.error)))
        options[layer] = layer_options(deltas)
    selected = balanced(options)
    chosen, counts, result = {}, {}, []
    for layer, experts in sorted(grouped.items()):
        records = [experts[index]["alternate" if index in selected[layer] else "base"]
                   for index in range(sidecar.EXPERTS)]
        chosen[str(layer)] = [record.signature for record in records]
        counts[str(layer)] = {code: sum(record.code == code for record in records) for code in sidecar.CODES}
        step = sum(STEP.get(record.code, 0) for record in records)
        result.append(options[layer][step][0])
        stream_bytes += sum(fitq_file.part_sizes({"kind": "packed", "shape": sidecar.SHAPES["gate_up"],
                                                 "rot_out": sidecar.ROTATION, "code": record.code})["streams"]
                            for record in records)
    return {"format": sidecar.SELECTION_FORMAT, "gate_up": chosen, "counts": counts, "stream_bytes": stream_bytes,
            "sensitivity": "two-point" if probes is not None else "proxy-only", "slopes": slopes,
            "weighted_proxy_before": math.fsum(baseline), "weighted_proxy_after": math.fsum(baseline + result)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fitq", type=pathlib.Path, required=True, action="append")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probes", type=pathlib.Path)
    mode.add_argument("--proxy-only", action="store_true")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    arguments = parser.parse_args()
    try:
        probes = None
        if arguments.probes is not None:
            with arguments.probes.open() as stream:
                probes = [json.loads(line, object_pairs_hook=fitq_file.unique_object) for line in stream]
        result = allocate(candidates(arguments.fitq), probes)
        text = json.dumps(result, sort_keys=True, allow_nan=False, indent=1)
        with arguments.out.open("x") as stream:
            stream.write(text + "\n")
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, fitq_file.FitqError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
