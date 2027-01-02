#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Embed the reviewed catalog; fail when a CLI flag disappears from the catalog."""
import argparse
import ast
import json
import re
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "tools/cli/KNOBS.md"
OUTPUT = ROOT / "generated/engine/cli/cli_knobs.inc"


def first_model():
    """The build's first model (the default one, first by its folder's name): its folder and its prefix (its
    module.mk's MODEL_PREFIX_<model>)."""
    folder = sorted(path.parent.name for path in (ROOT / "source/models").glob("*/module.mk"))[0]
    module = (ROOT / "source/models" / folder / "module.mk").read_text()
    return folder, re.search(rf"^MODEL_PREFIX_{folder}\s*:=\s*(\S+)", module, re.M).group(1)


MODEL, PREFIX = first_model()
MODEL_FACTS = json.loads((ROOT / "tools/models" / MODEL / "cli/generators.json").read_text())  # its names and sources
MODEL_OUTPUT = ROOT / f"generated/models/{MODEL}/options/{PREFIX}_knobs.inc"  # the model's rows
OWNERS = ("engine", MODEL)  # the Owner column's values, the order `help knobs` prints them in
# ISO C's least string literal a compiler must take (bytes, the NUL apart): past it the release build's
# -Werror=overlength-strings refuses the help entry's joined literal.
HELP_ENTRY_MOST_BYTES = 4095


def generate():
    rows = []
    for line in CATALOG.read_text().split("<!-- generated-axis-table -->", 1)[0].splitlines():
        if line.startswith("| ANEMONE_"):
            name, values, scope, evidence = [field.strip() for field in line.strip("|").split("|")]
            rows.append(["engine", name, values, "unset", "Diagnostic environment switch; never enabled by an axis.",
                         "environment, generate", scope, "draft-only" if "draft-only" in scope else "same bits",
                         "diagnostic only; no strict CLI range/duplicate validation", evidence,
                         "Unmeasured overhead; " + evidence])
        if re.match(r"\| --[a-z]", line):
            fields = [field.strip() for field in line.strip("|").split("|")]
            if len(fields) != 11 or fields[1] not in OWNERS:
                raise ValueError(f"catalog row has {len(fields)} columns or owner {fields[1:2]}: {fields[0]}")
            rows.append([fields[1], fields[0], *fields[2:]])
    check_bit_options(rows)
    names = {row[1] for row in rows if "unavailable in S" not in row[5]}
    source = (ROOT / "source/engine/cli/cli_options.c").read_text()
    table = source.split("\tconst struct number_option options[] = {", 1)[1].split("\n\t};", 1)[0]
    # each owner's table against its own inventory: the engine's (cli_options.c), then the model's (its options unit)
    model_source = (ROOT / f"source/models/{MODEL}/options/{PREFIX}_options.c").read_text()
    model_table = model_source.split(f"{PREFIX}_number_options[{PREFIX.upper()}_NUMBER_OPTIONS] = {{", 1)[1].split(
        "\n};", 1)[0]
    inventory = []
    actual_numbers = []
    for owner_table, owner_inventory in ((table, "tools/cli/inventory.json"),
                                         (model_table, f"tools/models/{MODEL}/cli/inventory.json")):
        inventory += json.loads((ROOT / owner_inventory).read_text())
        for entry in re.findall(r"\{([^{}]+)\}", owner_table):
            fields = [field.strip() for field in entry.replace("\n", " ").split(",")]
            actual_numbers.append(dict(zip(("name", "variable", "least", "most", "count", "commands"),
                                           [fields[0].strip('"').strip("-="), *fields[1:]])))
    expected_numbers = [{key: value for key, value in entry.items() if key != "line"} for entry in inventory]
    renamed_identifiers = {'ANEMONE_BACKEND_MAXIMUM_CARDS': 'BACKEND_MAXIMUM_CARDS', 'ANEMONE_DENSE_STAGED_MOST_OUTPUTS': 'DENSE_STAGED_MOST_OUTPUTS', 'ANEMONE_DENSE_STAGED_OUTPUTS': 'DENSE_STAGED_OUTPUTS', 'ANEMONE_DRAFT_DEPTH_ADAPTIVE': 'DRAFT_DEPTH_ADAPTIVE', 'ANEMONE_DRAFT_DEPTH_FIXED': 'DRAFT_DEPTH_FIXED', 'ANEMONE_DRAFT_MOST_COST_US': 'DRAFT_MOST_COST_US', 'ANEMONE_DRAFT_MOST_PROBE_ROUNDS': 'DRAFT_MOST_PROBE_ROUNDS', 'ANEMONE_DRAFT_PROBABILITY_SCALE': 'DRAFT_PROBABILITY_SCALE', 'ANEMONE_LINEAR_MAXIMUM_ROWS': 'LINEAR_MAXIMUM_ROWS', 'ANEMONE_LINEAR_ORDER_REFERENCE': 'LINEAR_ORDER_REFERENCE', 'ANEMONE_LINEAR_PROFILE_SPEED': 'LINEAR_PROFILE_SPEED', 'ANEMONE_LIVE_STATS_MOST_INTERVAL_MS': 'LIVE_STATS_MOST_INTERVAL_MS', 'ANEMONE_LOADER_MAXIMUM_READER_THREADS_PER_COPY': 'LOADER_MAXIMUM_READER_THREADS_PER_COPY', 'ANEMONE_MODEL_WIDE_MOST_ROWS': 'STEP_WIDE_MOST_ROWS', 'ANEMONE_ORDERED_PUSH_BF16': 'ORDERED_PUSH_BF16', 'ANEMONE_ORDERED_PUSH_FP32': 'ORDERED_PUSH_FP32', 'ANEMONE_PREFILL_DECODE_MOST_ROUNDS': 'PREFILL_DECODE_MOST_ROUNDS', 'ANEMONE_PREFILL_ORDER_SHORT_ROWS': 'PREFILL_ORDER_SHORT_ROWS', 'ANEMONE_PROGRAM_BATCH_MOST_ROWS': 'PROGRAM_BATCH_MOST_ROWS', 'ANEMONE_SERVER_CACHE_GLOBAL': 'SERVER_CACHE_GLOBAL', 'ANEMONE_SERVER_CACHE_SESSION': 'SERVER_CACHE_SESSION', 'ANEMONE_SERVER_MOST_GRACE_SECONDS': 'SERVER_MOST_GRACE_SECONDS', 'ANEMONE_SERVER_MOST_IDLE_SAVE_SECONDS': 'SERVER_MOST_IDLE_SAVE_SECONDS', 'ANEMONE_SERVER_MOST_PORT': 'SERVER_MOST_PORT', 'ANEMONE_SERVER_MOST_WAITING': 'SERVER_MOST_WAITING', 'ANEMONE_SERVER_PREFIX_COLD_PLAN': 'SERVER_PREFIX_COLD_PLAN', 'ANEMONE_SERVING_BATCH_COSTS': 'SERVING_BATCH_COSTS', 'ANEMONE_SERVING_CONE_MARGIN': 'SERVING_CONE_MARGIN', 'ANEMONE_SERVING_DRAFT_MOST': 'SERVING_DRAFT_MOST', 'ANEMONE_SERVING_SLOTS_MOST': 'SERVING_SLOTS_MOST', 'ANEMONE_STEP_BATCH_MAXIMUM_SESSIONS': 'STEP_BATCH_MAXIMUM_SESSIONS', 'ANEMONE_STEP_DRAFT_MOST': 'STEP_DRAFT_MOST', 'ANEMONE_STEP_PIPELINE_MOST': 'STEP_PIPELINE_MOST', 'ANEMONE_TIMING_HOOKS_ENABLED': 'TIMING_HOOKS_ENABLED', 'ANEMONE_TP_LOAD_MAXIMUM_WORKERS': 'TP_LOAD_MAXIMUM_WORKERS'}
    renamed_identifiers.update(MODEL_FACTS["renamed_identifiers"])  # the model's, from its side
    for entry in expected_numbers:
        for key, value in entry.items():
            entry[key] = re.sub(r'\b[A-Za-z_][A-Za-z_0-9]*\b', lambda match: renamed_identifiers.get(match.group(), match.group()), value)
    if actual_numbers != expected_numbers:
        raise ValueError("numeric parser changed; review catalog values/gates and refresh tools/cli/inventory.json")
    source += (ROOT / "source/engine/cli/cli_axes.c").read_text()
    source += (ROOT / "generated/engine/cli/cli_axes.inc").read_text()
    for filename in ("cli_stats_metadata.c", "cli_run.c", "cli_model_source.c", "cli_engram.c", "cli_placement.c",
                     "cli_fit.c", "cli_load.c", "cli_engine_start.c", "cli_generate.c", "cli_serve.c",
                     "cli_stats_client.c", "server_keys.c", "replicas.c", "replica_manage.c", "storage_autotune.c",
                     "storage_autotune_load.c", "engram_autotune.c", "cli_golden_capture.c", "cli_usage.c",
                     *MODEL_FACTS["cli_sources"]):
        source += next((ROOT / "source").rglob(filename)).read_text()
    actual = (set(re.findall(r'"(--[a-z][a-z_0-9-]*)=', source)) |
              set(re.findall(r'"(--[a-z][a-z_0-9-]*)"', source)) | {"--once", "--user"})
    missing = actual - names
    if missing:
        raise ValueError(f"uncatalogued CLI flags: {sorted(missing)}")
    renamed_environment = {'ANEMONE_DIAG_DRAFT_PROBE': 'DIAG_DRAFT_PROBE', 'ANEMONE_DIAG_DRAFT_SKIP_FFN': 'DIAG_DRAFT_SKIP_FFN', 'ANEMONE_DIAG_DRAFT_STAGES': 'DIAG_DRAFT_STAGES', 'ANEMONE_DIAG_STATE_DIGESTS': 'DIAG_STATE_DIGESTS', 'ANEMONE_SOCKET_DESCRIPTOR': 'INFERENCE_SOCKET_FD', 'ANEMONE_TRANSPORT_CHECK_ONLY': 'DEVICE_TRANSPORT_CHECK'}
    labels = ("values", "default", "meaning", "commands", "placement/recipe", "exactness", "gates",
              "interactions", "measured effect/source")
    outputs = []
    for owner, guard, table in (("engine", "CLI_KNOBS_INC", "cli_knobs"),
                                (MODEL, f"{PREFIX.upper()}_KNOBS_INC", f"{PREFIX}_knobs")):
        # REUSE-IgnoreStart: the tag below is the generated file's, not this program's
        lines = ["/* SPDX-License-Identifier: AGPL-3.0-or-later */",
                 # REUSE-IgnoreEnd
                 f"/* Generated by tools/cli/generate_help.py from tools/cli/KNOBS.md ({owner}'s rows); do not edit. */",
                 f"#ifndef {guard}", f"#define {guard}", ""]
        lines += ["/* struct knob_help: models/model_options.h */",
                  f"static const struct knob_help {table}[] = {{"]
        for fields in (row[1:] for row in rows if row[0] == owner):
            lines.append("\t{ " + json.dumps(fields[0]) + ",")
            for label, value in zip(labels, fields[1:]):
                text = f"  {label}: {value}\n"
                # Adjacent C literals keep every physical line and literal bounded.
                parts = textwrap.wrap(text[:-1], width=95, break_long_words=True, break_on_hyphens=False,
                                      replace_whitespace=False, drop_whitespace=False)
                for index, part in enumerate(parts):
                    lines.append("\t  " + json.dumps(part + ("\n" if index == len(parts) - 1 else "")))
            lines[-1] += " },"
        lines += ["};", "", "#endif", ""]
        emitted = "\n".join(lines)
        for old, name in renamed_environment.items():
            emitted = re.sub(r'\b' + re.escape(old) + r'\b', name, emitted)
        too_long = overlength_entries(emitted)
        if too_long:
            raise ValueError(f"help entries past {HELP_ENTRY_MOST_BYTES} bytes, ISO C's string literal limit "
                             "(shorten their KNOBS.md rows): " +
                             ", ".join(f"{name} {size} B" for name, size in too_long))
        outputs.append(emitted)
    return outputs, len(rows), len(actual)


def check_bit_options(rows):
    """The rows of the options that are sums of bits against the model's tables of those bits (a header's lines
    BIT(name, where, is_default, words) and its names' values): the range, the default (a split's own may follow behind a comma), each bit's value and words."""
    catalog = {row[1]: row for row in rows}
    for option, header in MODEL_FACTS["bit_options"].items():
        text = (ROOT / "source/models" / MODEL / header).read_text().replace("\\\n", " ")
        value_of = {name: int(value) for name, value in re.findall(r"#define (\w+) (\d+)\n", text)}
        bits = [(value_of[name], int(is_default), words) for name, is_default, words in re.findall(
            r'BIT\((\w+), "[^"]*", ([01]),\s*"([^"]*)"\)', text)]
        values, default, meaning = catalog[option][2:5]
        wanted = (f"0..{sum(value for value, _, _ in bits)}", str(sum(value * used for value, used, _ in bits)))
        lacking = [f"{value} {words}" for value, _, words in bits if f"{value} {words}" not in meaning]
        if not bits or (values, default.split(",")[0]) != wanted or lacking:
            raise ValueError(f"{option}: the catalog's row has {values}, default {default}; {header} has {wanted}; "
                             f"not in its meaning: {lacking}")


def overlength_entries(emitted):
    """Each help entry of a generated file whose joined literal (its UTF-8 bytes, as the compiler counts them)
    passes HELP_ENTRY_MOST_BYTES: its knob's name and its size. The file's literals pair up, name then text."""
    literals = [value for kind, value in c_content(emitted) if kind == "literal"]
    if len(literals) % 2:
        raise ValueError("generated knob help: a help entry without its text")
    sizes = [(name, len(text.encode())) for name, text in zip(literals[::2], literals[1::2])]
    return [(name, size) for name, size in sizes if size > HELP_ENTRY_MOST_BYTES]


def c_content(source):
    """Compare generated C content while accepting clang-format layout and literal splitting."""
    tokens = re.findall(r'"(?:\\.|[^"\\])*"(?:\s*"(?:\\.|[^"\\])*")*|[^\s]', source)
    return [("literal", ast.literal_eval("(" + token + ")")) if token.startswith('"')
            else ("token", token) for token in tokens]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated, count, actual = generate()
    for output, emitted in zip((OUTPUT, MODEL_OUTPUT), generated):
        if args.check:
            if not output.exists() or c_content(output.read_text()) != c_content(emitted):
                raise SystemExit("generated knob help is stale; run tools/cli/generate_help.py")
        elif output.exists() and c_content(output.read_text()) == c_content(emitted):
            output.touch()
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(emitted)
    print(f"knob catalog: {count} rows; {actual} CLI names covered; generated help current")


if __name__ == "__main__":
    main()
