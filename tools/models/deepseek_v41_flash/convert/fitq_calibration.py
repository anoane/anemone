#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline self-calibration candidate for DeepSeek-V4.1-Flash 1017. Standard library only.

plan     Assign off/low reasoning to distinct, overlap-checked seed prompts.
select   Match complete generation attempts to that plan. Backfill inside each domain and effort.
targets  Extract assistant-only next-token targets from trusted engine renderings of the selected conversations.
         Emit one teacher_forced_text case per contiguous span for anemone capture.

See docs/models/deepseek_v41_flash/MODEL_DATA.md. No network, generation or changes to any serving or encoder default.
Credit to Morrowmake FITQ and TensorFold, Apache-2.0, design only (balanced efforts and assistant target masks).
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

OFF, LOW = 0, 50  # ds41f_prompt_format_v41_1017
EFFORTS = (OFF, LOW)
CONTEXT, VOCABULARY = 1_048_576, 129_280
MAX_LINE, MAX_INPUT = 16 << 20, 256 << 20
MAX_RECORDS, MAX_CASE_TOKENS = 32_768, 32 << 20
SALT = "fitq-calibration-v1:"
MARKERS = ("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜System｜>", "<｜User｜>",
           "<｜Assistant｜>", "<think>", "</think>")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def encoded(value):
    # Object order matters for tool schemas. Preserve it in records and in the binding to the rendered IDs.
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def order(item):
    return digest((SALT + item["id"]).encode())


def string(value):
    return isinstance(value, str) and value.strip()


def unique_object(entries):
    value = dict(entries)
    require(len(value) == len(entries), "duplicate JSON field")
    return value


def read_rows(path, inputs):
    checksum, rows, size = hashlib.sha256(), {}, 0
    with path.open("rb") as stream:
        while line := stream.readline(MAX_LINE + 1):
            size += len(line)
            require(len(line) <= MAX_LINE and size <= MAX_INPUT and len(rows) < MAX_RECORDS, "input too large")
            checksum.update(line)
            row = json.loads(line.decode(), object_pairs_hook=unique_object)
            require(isinstance(row, dict) and string(row.get("id")), "record needs a string id")
            require(row["id"] not in rows, "duplicate record id")
            rows[row["id"]] = row
    require(rows, "empty input")
    inputs.append(checksum.hexdigest())
    return rows


def prompt(record):
    messages = record.get("messages")
    require(isinstance(messages, list) and messages and all(isinstance(turn, dict) and turn.get("role") in
            ("system", "developer", "user", "assistant", "tool") for turn in messages), "invalid prompt")
    require(messages[-1]["role"] in ("user", "tool") and any(turn["role"] == "user" for turn in messages),
            "expected a seed ending in a user or tool turn")
    tools = record.get("tools", [])
    require(isinstance(tools, list), "invalid tools")
    return encoded([messages, tools])


def assign(seeds):
    groups, seen = collections.defaultdict(list), set()
    for item in seeds.values():
        require(string(item.get("domain")) and string(item.get("subdomain", item["domain"])), "invalid domain")
        identity = digest(prompt(item))
        require(identity not in seen, "duplicate seed prompt")
        seen.add(identity)
        groups[item["domain"], item.get("subdomain", "")].append(item)
    # Alternate inside every subdivision and carry the odd extra to the next subdivision of the same domain.
    offsets, planned = collections.Counter(), []
    for (domain, _), group in sorted(groups.items()):
        for item in sorted(group, key=order):
            effort = EFFORTS[offsets[domain] % len(EFFORTS)]
            planned.append(dict(item, effort=effort))
            offsets[domain] += 1
    return sorted(planned, key=order)


def accepted(seed, attempt, limit, skipped):
    require(type(attempt.get("effort")) is int and attempt["effort"] == seed["effort"] and
            attempt.get("domain") == seed["domain"] and prompt(attempt) == prompt(seed), "attempt differs from plan")
    require("rejected" in attempt, "missing generation rejection gate")
    if attempt["rejected"] is not None or attempt.get("finish_reason") not in ("stop", "tool_calls"):
        skipped["rejected_or_cut"] += 1
        return None
    usage, reply = attempt.get("usage"), attempt.get("reply")
    require(isinstance(usage, dict) and isinstance(reply, dict), "missing usage or reply")
    counts = [usage.get(name) for name in ("prompt_tokens", "completion_tokens")]
    require(all(type(count) is int and count > 0 for count in counts), "invalid usage counts")
    if sum(counts) > limit:
        skipped["over_limit"] += 1
        return None
    content, reasoning, calls = reply.get("content"), reply.get("reasoning_content", ""), reply.get("tool_calls", [])
    require(isinstance(content, str) and isinstance(reasoning, str) and isinstance(calls, list) and
            all(isinstance(call, dict) and isinstance(call.get("function"), dict) for call in calls), "invalid reply")
    if (not content.strip() and not calls) or (attempt["finish_reason"] == "tool_calls" and not calls) or (
            not reasoning.strip() if seed["effort"] == LOW else bool(reasoning)):
        skipped["incomplete_or_wrong_effort"] += 1
        return None
    final = dict(role="assistant", content=content)
    if reasoning:
        final["reasoning_content"] = reasoning
    if calls:
        final["tool_calls"] = calls
    return dict(seed, category=seed["domain"], messages=seed["messages"] + [final],
                reasoning=bool(reasoning), tokens=sum(counts))


def select(planned, attempts, quotas, limit):
    require(all(planned[row["id"]] == row for row in assign(planned)), "efforts changed since planning")
    require(set(quotas) == {seed["domain"] for seed in planned.values()}, "supply one pair quota per domain")
    require(attempts.keys() <= planned.keys(), "attempt outside plan")
    bins = collections.defaultdict(lambda: collections.defaultdict(list))
    skipped = collections.Counter()
    for identity, seed in planned.items():
        require(type(seed["effort"]) is int and seed["effort"] in EFFORTS, "plan has unknown effort")
        if identity not in attempts:
            skipped["unanswered"] += 1
            continue
        item = accepted(seed, attempts[identity], limit, skipped)
        if item:
            bins[item["domain"], item["effort"]][item.get("subdomain", "")].append(item)
    chosen = []
    for domain, quota in sorted(quotas.items()):
        for effort in EFFORTS:
            # One from each subdomain before its second. A shortage cannot borrow a different domain or effort.
            ranked = [(index, order(item), item) for group in bins[domain, effort].values()
                      for index, item in enumerate(sorted(group, key=order))]
            require(len(ranked) >= quota, f"{domain} effort {effort} needs {quota - len(ranked)} more complete replies")
            chosen.extend(item for _, _, item in sorted(ranked)[:quota])
            skipped["reserve"] += len(ranked) - quota
    return sorted(chosen, key=order), dict(sorted(skipped.items()))


def markers(path, inputs):
    with path.open("rb") as stream:
        raw = stream.read(MAX_LINE + 1)
    require(len(raw) <= MAX_LINE, "tokenizer file too large")
    inputs.append(digest(raw))
    added = json.loads(raw)["added_tokens"]
    ids = {token["content"]: token["id"] for token in added if token["content"] in MARKERS}
    require(len(ids) == len(MARKERS) and all(type(value) is int and 0 <= value < VOCABULARY
            for value in ids.values()) and len(set(ids.values())) == len(ids), "missing or invalid template token")
    return tuple(ids[marker] for marker in MARKERS)


def assistant_spans(ids, special, item):
    """Half-open target token intervals. A target at i uses logits at i-1. Never guess from usage counts."""
    begin, end, system, user, assistant, think, close = special
    require(isinstance(ids, list) and 0 < len(ids) <= CONTEXT and
            all(type(token) is int and 0 <= token < VOCABULARY for token in ids), "invalid token row")
    require(ids[0] == begin and ids.count(begin) == 1 and ids[-1] == end, "expected one complete unpadded chat")
    starts = [index for index, token in enumerate(ids) if token == assistant]
    ends = [index for index, token in enumerate(ids) if token == end]
    turns = [turn for turn in item["messages"] if turn["role"] == "assistant"]
    require(starts and len(starts) == len(ends) == len(turns) and item["messages"][-1] == turns[-1],
            "assistant turns differ from token row")
    spans, previous = [], 0
    for index, (opening, stop) in enumerate(zip(starts, ends)):
        require(previous < opening < stop and any(token in (user, system) for token in ids[previous:opening]),
                "invalid assistant turn order")
        start = opening + 1
        thinking = ids[start] == think
        if index == len(turns) - 1:
            require(item["effort"] in EFFORTS and thinking == (item["effort"] == LOW), "final effort mismatch")
        if thinking:
            start += 1
            try:
                boundary = ids.index(close, start, stop)
            except ValueError as error:
                raise ValueError("unclosed assistant reasoning") from error
            require(index != len(turns) - 1 or boundary > start, "empty final reasoning")
            if start < boundary:
                spans.append((start, boundary, "reasoning"))
            start = boundary
        require(ids[start] == close and start + 1 < stop, "missing assistant header or answer")
        spans.append((start + 1, stop, "answer"))
        previous = stop + 1
    for start, stop, _ in spans:
        require(not any(token in special for token in ids[start:stop]), "control token in assistant payload")
    return spans


def write_case(root, key, prompt_ids, token_ids):
    folder = root / "cases" / key
    folder.mkdir(parents=True)
    alignment = dict(mode="teacher_forced_text", prompt_ids_sha256=digest(encoded(prompt_ids)),
                     continuation_ids_sha256=digest(encoded(token_ids)))
    metadata = dict(schema_version=1, vocabulary_size=VOCABULARY, generated_positions=len(token_ids),
                    temperature=0, alignment=alignment)
    for name, value in (("prompt_ids", prompt_ids), ("token_ids", token_ids), ("metadata", metadata)):
        (folder / (name + ".json")).write_bytes(encoded(value))


def targets(items, rows, special, out):
    require(items.keys() == rows.keys(), "render every selected id exactly once")
    masks, total, positions = [], 0, 0
    for item in sorted(items.values(), key=order):
        row = rows[item["id"]]
        require(row.get("item_sha256") == digest(encoded(item)), "rendered tokens bound to another capture item")
        ids = row["token_ids"]
        spans = assistant_spans(ids, special, item)
        for start, stop, kind in spans:
            total += stop
            require(total <= MAX_CASE_TOKENS, "too many repeated prefix tokens")
            positions += stop - start
            masks.append(dict(id=item["id"], domain=item["domain"], effort=item["effort"], kind=kind,
                              case=f"calibration/span{len(masks)}", logits=[start-1, stop-1]))
    out.mkdir(mode=0o700)
    for mask in masks:
        ids = rows[mask["id"]]["token_ids"]
        start, stop = mask["logits"]
        write_case(out, mask["case"], ids[:start+1], ids[start+1:stop+1])
    keys = "".join(entry["case"] + "\n" for entry in masks).encode()
    (out / "keys.txt").write_bytes(keys)
    return masks, dict(positions=positions, cases=len(masks), keys_sha256=digest(keys))


def run(arguments):
    inputs = []
    rows = read_rows(arguments.input, inputs)
    report = dict(schema_version=1, stage=arguments.stage, inputs_sha256=inputs,
                  script_sha256=digest(Path(__file__).read_bytes()))
    if arguments.stage == "targets":
        items = read_rows(arguments.items, inputs)
        records, statistics = targets(items, rows, markers(arguments.tokenizer, inputs), arguments.out)
        name = "masks.jsonl"
        report.update(statistics)
    else:
        if arguments.stage == "plan":
            records, name = assign(rows), "prompts.jsonl"
        else:
            quotas = {}
            for pair in arguments.pairs:
                domain, count = pair.rsplit("=", 1)
                require(domain not in quotas and string(domain) and 0 < int(count) <= MAX_RECORDS, "invalid quota")
                quotas[domain] = int(count)
            require(0 < arguments.max_tokens <= CONTEXT, "invalid document limit")
            plan = read_rows(arguments.prompts, inputs)
            records, skipped = select(plan, rows, quotas, arguments.max_tokens)
            report.update(skipped=skipped, max_tokens=arguments.max_tokens,
                          tokens=sum(row["tokens"] for row in records))
            name = "capture_items.jsonl"
        counts = collections.Counter((row["domain"], row["effort"]) for row in records)
        report["domains"] = {domain: {str(effort): counts[domain, effort] for effort in EFFORTS}
                             for domain in sorted({row["domain"] for row in records})}
        arguments.out.mkdir(mode=0o700)
    checksum = hashlib.sha256()
    with (arguments.out / name).open("xb") as stream:
        for record in records:
            line = encoded(record) + b"\n"
            checksum.update(line)
            stream.write(line)
    report.update(records=len(records), output=name, output_sha256=checksum.hexdigest())
    (arguments.out / "MANIFEST.json").write_bytes(encoded(report) + b"\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name, source in (("plan", "seeds"), ("select", "attempts"), ("targets", "rendered")):
        stage = stages.add_parser(name)
        stage.add_argument("input", metavar=source.upper() + ".jsonl", type=Path)
        stage.add_argument("--out", type=Path, required=True, help="new directory")
        if name == "select":
            stage.add_argument("--prompts", type=Path, required=True)
            stage.add_argument("--pairs", action="append", required=True, metavar="DOMAIN=COUNT")
            stage.add_argument("--max-tokens", required=True, type=int, help="maximum prompt plus answer per document")
        if name == "targets":
            stage.add_argument("--items", type=Path, required=True)
            stage.add_argument("--tokenizer", type=Path, required=True, help="1017 tokenizer.json")
    try:
        report = run(parser.parse_args())
    except (OSError, ValueError, TypeError, KeyError, IndexError, RecursionError) as error:
        parser.exit(1, f"fitq_calibration: {error}\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
