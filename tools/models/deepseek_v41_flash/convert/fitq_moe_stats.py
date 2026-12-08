#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The routed experts' input sensitivities of DeepSeek-V4.1-Flash, from the engine's own capture: a DIAG_MOE_STATS=path
run on TP4 (`anemone generate` or `anemone capture` over calibration text) writes, card by card, every layer's sums
(exl3_tc_records.h exl3_tcp_stats_words): per expert the route-weighted mean squares w^2 x^2 of each rotated input
column of its gate/up (the hidden row times the gate's signs, H128: FITQ's rotated basis, the same on every card) and
of its down (each card its 640/640/512/512 slice of the intermediate), its routes and its w^2 sum.

    fitq_moe_stats.py report --stats <dump> [--layers 0-39]
    fitq_moe_stats.py proxy --stats <dump> [--held <dump>] --pack <native .anemone> --fitq <a.fitq> [<b.fitq>...]
                            [--names REGEX]

report: per layer the routes and how far the sensitivities spread: the coefficient of variation (std / mean) of an
expert's column means within each 16-column tile (the trellis tile's columns: what a column weighting can trade), within
each 128-column block and over all columns, route-weighted over the experts; and with --fitq each layer's share of the
calibration's output error energy, sum_k S_k x a record's column error (its .done search error x unit^2 x its mean
s_row^2 spread evenly over its K columns, S_k the w^2 x^2 sums): the error budget.
proxy: each record's error weighted by the sensitivities, (sum_k h_k sum_r dW~_rk^2) / (sum_k h_k sum_r W~_rk^2), dW~
the decoded minus the native weights in the rotated input basis, for each FITQ file (a plain and a weighted encode of
the same records), with the capture's own sensitivities and with --held's (another capture: out of sample).

fitq_encode.py --stats takes the same dump (sensitivity_weights). CPU only (numpy), not part of the engine.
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
import fitq_encode  # noqa: E402

HIDDEN, INTERMEDIATE, EXPERTS, LAYERS = 5120, 2304, 384, 40
CARD_SLICES = (640, 640, 512, 512)  # TP4's rank slices of the intermediate (the engine's EXL3 TC MoE)
DOWN_COLUMNS = 640  # exl3_tc_records.h EXL3_TCP_STATS_DOWN_COLUMNS
ROUTE_WORDS = 2  # routes, sum of w^2
LAYER_WORDS = EXPERTS * (HIDDEN + DOWN_COLUMNS + ROUTE_WORDS)
TILE, BLOCK = 16, 128
BLEND_ROUTES = 32.0  # an expert's own means against its layer's: n / (n + 32) of its own


class MoeStats:
    """A DIAG_MOE_STATS dump: per card [layer][words], float32."""

    def __init__(self, path):
        raw = numpy.memmap(path, dtype=numpy.float32, mode="r")
        if raw.size != len(CARD_SLICES) * LAYERS * LAYER_WORDS:
            raise SystemExit(f"{path}: {raw.size} words, TP4's dump has {len(CARD_SLICES) * LAYERS * LAYER_WORDS}")
        self.raw = raw.reshape(len(CARD_SLICES), LAYERS, LAYER_WORDS)
        self.cached = {}  # (layer, kind) -> (own means, the layer's, routes): an encode's records of a layer

    def layer(self, layer):
        """(gate/up sums [E][HIDDEN], down sums [E][INTERMEDIATE], routes [E], w^2 sums [E]) of a layer"""
        cards = self.raw[:, layer]
        gate_up = cards[0, :EXPERTS * HIDDEN].reshape(EXPERTS, HIDDEN).astype(numpy.float64)
        down = numpy.concatenate([cards[card, EXPERTS * HIDDEN:EXPERTS * (HIDDEN + DOWN_COLUMNS)].reshape(
            EXPERTS, DOWN_COLUMNS)[:, :width] for card, width in enumerate(CARD_SLICES)], axis=1).astype(numpy.float64)
        routes = cards[0, EXPERTS * (HIDDEN + DOWN_COLUMNS):].reshape(EXPERTS, ROUTE_WORDS).astype(numpy.float64)
        return gate_up, down, routes[:, 0], routes[:, 1]

    def cards_agree(self, layer):
        """The largest relative difference of the cards' gate/up sums from card 0's (they see the same operands)"""
        sums = self.raw[:, layer, :EXPERTS * HIDDEN].astype(numpy.float64)
        scale = numpy.abs(sums[0]).max() or 1.0
        return float(numpy.abs(sums[1:] - sums[0]).max() / scale)


def means(sums, weight_sums):
    """Each expert's column means of w^2 x^2 / w^2 (route-weighted mean squares), its layer's for an expert without
    routes"""
    total = sums.sum(0) / max(weight_sums.sum(), 1e-30)
    own = sums / numpy.maximum(weight_sums, 1e-30)[:, None]
    return numpy.where(weight_sums[:, None] > 0, own, total[None, :]), total


def sensitivity_weights(stats, layer, expert, kind, blend=BLEND_ROUTES, power=1.0):
    """An expert record's column weights for fitq_cuda_weights: its mean squares blended with its layer's by its routes
    (n / (n + blend) its own), to the power, normalised to mean 1 (float32)."""
    if (layer, kind) not in stats.cached:
        gate_up, down, routes, weight_sums = stats.layer(layer)
        stats.cached = {(layer, name): means(sums, weight_sums) + (routes,)
                        for name, sums in (("gate_up", gate_up), ("down", down))}
    own, total, routes = stats.cached[(layer, kind)]
    share = routes[expert] / (routes[expert] + blend)
    values = numpy.maximum(share * own[expert] + (1.0 - share) * total, 0.0) ** power
    mean = values.mean()
    return (values / mean if mean > 0 else numpy.ones_like(values)).astype(numpy.float32)


def spread(values, group):
    """Mean over experts and groups of the coefficient of variation within groups of `group` columns"""
    grouped = values.reshape(values.shape[0], -1, group)
    mean = grouped.mean(2)
    return numpy.where(mean > 0, grouped.std(2) / numpy.maximum(mean, 1e-30), 0.0).mean(1)


def done_errors(path):
    """Per record its search error in units^2 (fitq_encode.py's <file>.done)"""
    errors = {}
    if path and os.path.exists(path + fitq_encode.DONE_SUFFIX):
        with open(path + fitq_encode.DONE_SUFFIX) as handle:
            for line in handle:
                entry = json.loads(line)
                if "sse_units" in entry:
                    errors[entry["name"]] = entry["sse_units"]
    return errors


def record_errors(path):
    """Per record its weights' squared error: the search error (units^2, <file>.done) x unit^2 x its mean s_row^2"""
    import fitq_verify  # noqa: E402
    errors = done_errors(path)
    if not errors:
        return errors
    header, payload = fitq_verify.header_of(path)
    handle = os.open(path, os.O_RDONLY)
    for name in errors:
        record = header["tensors"][name]
        scales = fitq_verify.part_of(handle, payload, record, "s_row", numpy.float16).astype(numpy.float64)
        errors[name] *= record["unit"] ** 2 * float((scales ** 2).mean())
    os.close(handle)
    return errors


def report(arguments):
    stats = MoeStats(arguments.stats)
    errors = record_errors(arguments.fitq[0]) if arguments.fitq else {}
    print("layer routes(min/median/max) agree | gate/up CV tile16 block128 all | down CV tile16 block128 all | "
          "budget gate/up down")
    budgets = []
    for layer in fitq_encode.numbers(arguments.layers):
        gate_up, down, routes, weight_sums = stats.layer(layer)
        line = [f"{layer:5d} {routes.min():.0f}/{numpy.median(routes):.0f}/{routes.max():.0f} "
                f"{stats.cards_agree(layer):.1e}"]
        budget = []
        for kind, sums in (("gate_up", gate_up), ("down", down)):
            own, _ = means(sums, weight_sums)
            weight = weight_sums / max(weight_sums.sum(), 1e-30)
            cv = [float((spread(own, group) * weight).sum()) for group in (TILE, BLOCK, own.shape[1])]
            line.append(f"{cv[0]:.3f} {cv[1]:.3f} {cv[2]:.3f}")
            error = numpy.array([errors.get(fitq_encode.RECORD.format(layer=layer, expert=expert, kind=kind), 0.0)
                                 for expert in range(EXPERTS)])
            budget.append(float((sums.mean(1) * error).sum()))
        budgets.append((layer, budget))
        print(" | ".join(line), flush=True)
    if errors:
        total = sum(sum(budget) for _, budget in budgets) or 1.0
        print("error budget (share of the sum; gate/up + down):")
        for layer, budget in sorted(budgets, key=lambda item: -sum(item[1])):
            print(f"  layer {layer}: {100 * sum(budget) / total:.2f} % (gate/up {100 * budget[0] / total:.2f}, "
                  f"down {100 * budget[1] / total:.2f})")
    return 0


def proxy(arguments):
    import fitq_verify  # noqa: E402 (the FITQ decoder from FORMAT.md alone)
    import make_pack  # noqa: E402
    held = [("capture", MoeStats(arguments.stats))] + ([("held", MoeStats(arguments.held))] if arguments.held else [])
    _, extents, _, pack_tensors = make_pack.read_pack_tables(arguments.pack)
    pack_tensors = {tensor["name"].decode(): tensor for tensor in pack_tensors}
    pack = os.open(arguments.pack, os.O_RDONLY)
    files = []
    for path in arguments.fitq:
        header, payload = fitq_verify.header_of(path)
        files.append((path, header["tensors"], payload, os.open(path, os.O_RDONLY),
                      fitq_encode.done_records(path + fitq_encode.DONE_SUFFIX)))
    pattern = re.compile(arguments.names)
    totals = {}
    for name in sorted(files[0][1]):
        record = files[0][1][name]
        if record["kind"] != "packed" or not pattern.search(name) or any(name not in done for *_, done in files):
            continue
        layer, expert, kind = re.fullmatch(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.(\w+)", name).groups()
        layer, expert = int(layer), int(expert)
        columns = record["shape"][1]
        native = fitq_verify.native_weights(pack, pack_tensors, extents, layer, expert,
                                            ("w1", "w3") if kind == "gate_up" else ("w2",), columns).astype(numpy.float64)
        signs = fitq_verify.signs_of(fitq_verify.part_of(files[0][3], files[0][2], files[0][1][record["sign_in"]],
                                                         "bits", numpy.uint32), columns)
        energy = (fitq_verify.hadamard_blocks(native * signs[None, :], record["rot_in"]) ** 2).sum(0)
        line = f"{name}:"
        for path, tensors, payload, handle, _ in files:
            decoded = fitq_verify.original_basis(handle, payload, tensors, name).astype(numpy.float64)
            error = (fitq_verify.hadamard_blocks((decoded - native) * signs[None, :], record["rot_in"]) ** 2).sum(0)
            line += f" {pathlib.Path(path).name}: plain {math.sqrt(error.sum() / energy.sum()):.4f}"
            for label, stats in held:
                weights = sensitivity_weights(stats, layer, expert, kind).astype(numpy.float64)
                value = (weights * error).sum() / (weights * energy).sum()
                totals.setdefault((path, label, kind), []).append(value)
                line += f" {label} {math.sqrt(value):.4f}"
        print(line, flush=True)
    for (path, label, kind), values in sorted(totals.items()):
        print(f"{pathlib.Path(path).name} {label} {kind}: weighted relative RMS {math.sqrt(numpy.mean(values)):.5f} "
              f"over {len(values)} records")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("report")
    one.add_argument("--stats", required=True)
    one.add_argument("--layers", default=f"0-{LAYERS - 1}")
    one.add_argument("--fitq", nargs=1, default=[], help="a FITQ file whose .done gives the error budget")
    two = commands.add_parser("proxy")
    two.add_argument("--stats", required=True)
    two.add_argument("--held")
    two.add_argument("--pack", required=True)
    two.add_argument("--fitq", nargs="+", required=True)
    two.add_argument("--names", default=".")
    arguments = parser.parse_args()
    return report(arguments) if arguments.command == "report" else proxy(arguments)


if __name__ == "__main__":
    sys.exit(main())
