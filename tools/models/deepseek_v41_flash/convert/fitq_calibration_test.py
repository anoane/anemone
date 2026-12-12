#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic standard-library checks of the offline calibration candidate. No model or corpus is required."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fitq_calibration as calibration  # noqa: E402

SPECIAL = tuple(range(len(calibration.MARKERS)))
BEGIN, END, SYSTEM, USER, ASSISTANT, THINK, CLOSE = SPECIAL
PROMPT, REASONING, ANSWER, TOOL_CALL = 30, 31, 32, 33
LOW, OFF = calibration.LOW, calibration.OFF


def seed(number, domain="chat", subdomain="general"):
    identity = f"{domain}-{number}"
    return dict(id=identity, domain=domain, subdomain=subdomain, messages=[dict(role="user", content=identity)])


def indexed(records):
    return {row["id"]: row for row in records}


def attempt(row):
    reply = dict(content="final", reasoning_content="analysis" if row["effort"] == LOW else "")
    return dict(row, reply=reply, usage=dict(prompt_tokens=5, completion_tokens=3), finish_reason="stop",
                rejected=None)


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


class SelectionTest(unittest.TestCase):
    def test_stratified_plan_and_selection_ignore_input_order(self):
        seeds = [seed(index, domain, "a" if index < 5 else "b")
                 for domain in ("code", "tools") for index in range(10)]
        planned = calibration.assign(indexed(seeds))
        self.assertEqual(planned, calibration.assign(indexed(reversed(seeds))))
        attempts = list(map(attempt, planned))
        quotas = {"tools": 2, "code": 2}
        chosen, skipped = calibration.select(indexed(planned), indexed(attempts), quotas, 8)
        second = calibration.select(indexed(reversed(planned)), indexed(reversed(attempts)), quotas, 8)
        self.assertEqual((chosen, skipped), second)
        self.assertEqual(skipped, {"reserve": 12})
        self.assertEqual(len(chosen), 8)
        expected = {(domain, group, effort) for domain in quotas for group in ("a", "b") for effort in (OFF, LOW)}
        self.assertEqual({(item["domain"], item["subdomain"], item["effort"]) for item in chosen}, expected)

    def test_backfill_complete_replies_without_trimming(self):
        planned = calibration.assign(indexed(seed(index) for index in range(12)))
        attempts = list(map(attempt, planned))
        low = [row for row in attempts if row["effort"] == LOW]
        low[0]["usage"]["completion_tokens"] = 4
        low[1]["reply"]["reasoning_content"] = ""
        low[2]["finish_reason"] = "length"
        low[3]["rejected"] = "loop"
        attempts.remove(low[4])
        chosen, skipped = calibration.select(indexed(planned), indexed(attempts), {"chat": 1}, 8)
        self.assertEqual(skipped, dict(over_limit=1, incomplete_or_wrong_effort=1, rejected_or_cut=2,
                                      unanswered=1, reserve=5))
        answer, = [item for item in chosen if item["effort"] == LOW]
        self.assertEqual(answer["id"], low[5]["id"])
        self.assertEqual(answer["messages"][-1], dict(role="assistant", content="final", reasoning_content="analysis"))
        self.assertEqual(answer["tokens"], 8)

    def test_no_cross_domain_borrowing(self):
        planned = calibration.assign(indexed(seed(index, domain) for domain in ("chat", "code") for index in range(4)))
        attempts = [attempt(row) for row in planned if row["domain"] == "code" or row["effort"] == LOW]
        with self.assertRaisesRegex(ValueError, "chat effort 0 needs 1"):
            calibration.select(indexed(planned), indexed(attempts), {"code": 1, "chat": 1}, 8)

    def test_tool_call_without_text_is_a_complete_answer(self):
        prompts = [dict(seed(index), tools=[dict(type="function", function=dict(name="lookup"))]) for index in range(2)]
        planned = calibration.assign(indexed(prompts))
        attempts = list(map(attempt, planned))
        calls = [dict(type="function", function=dict(name="lookup", arguments="{}"))]
        attempts[0]["reply"].update(content="", tool_calls=calls)
        attempts[0]["finish_reason"] = "tool_calls"
        chosen, _ = calibration.select(indexed(planned), indexed(attempts), {"chat": 1}, 8)
        self.assertEqual(chosen[0]["messages"][-1]["tool_calls"], calls)
        self.assertEqual(chosen[0]["tools"], prompts[0]["tools"])

    def test_reject_duplicate_seeds_and_unbound_attempts(self):
        with self.assertRaisesRegex(ValueError, "duplicate seed"):
            calibration.assign(indexed([seed(1), dict(seed(1), id="copy")]))
        planned = calibration.assign(indexed([seed(1), seed(2)]))
        for change in (dict(effort=True), dict(messages=seed(3)["messages"]), dict(domain="another"),
                       dict(usage={"completion_tokens": False, "prompt_tokens": 1})):
            attempts = list(map(attempt, planned))
            attempts[0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                calibration.select(indexed(planned), indexed(attempts), {"chat": 1}, 8)


class MaskTest(unittest.TestCase):
    def test_multiple_turns_and_target_shift(self):
        item = dict(effort=LOW, messages=[dict(role=role) for role in ("user", "assistant", "tool", "assistant")])
        ids = [BEGIN, SYSTEM, THINK, CLOSE, USER, PROMPT, ASSISTANT, CLOSE, TOOL_CALL, END,
               USER, PROMPT, ASSISTANT, THINK, REASONING, REASONING, CLOSE, ANSWER, END]
        spans = calibration.assistant_spans(ids, SPECIAL, item)
        self.assertEqual(spans, [(8, 9, "answer"), (14, 16, "reasoning"), (17, 18, "answer")])
        self.assertEqual([ids[position-1] for first, last, _ in spans for position in range(first, last)],
                         [CLOSE, THINK, REASONING, CLOSE])

    def test_reject_misaligned_boundary_and_role_markers(self):
        item = dict(effort=LOW, messages=[dict(role="user"), dict(role="assistant")])
        prefix = [BEGIN, USER, PROMPT, ASSISTANT]
        for suffix in ([THINK, REASONING], [THINK, REASONING, END], [CLOSE, ANSWER, END],
                       [THINK, CLOSE, ANSWER, END], [THINK, REASONING, CLOSE, END],
                       [THINK, REASONING, CLOSE, ANSWER, END, 0],
                       [THINK, REASONING, CLOSE, USER, ANSWER, END],
                       [THINK, REASONING, CLOSE, calibration.VOCABULARY, END],
                       [THINK, REASONING, CLOSE, False, END]):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                calibration.assistant_spans(prefix + suffix, SPECIAL, item)


class CommandTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="fitq_calibration.")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write(self, name, records):
        path = self.root / name
        path.write_text("".join(json.dumps(record) + "\n" for record in records))
        return path

    def command(self, *arguments, success=True):
        result = subprocess.run([sys.executable, "-I", "-B", HERE / "fitq_calibration.py", *arguments],
                                cwd=self.root, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0 if success else 1, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        if success:
            return json.loads(result.stdout)

    def test_cli_pipeline_and_capture_alignment(self):
        self.write("seeds", [seed(1), seed(2)])
        self.command("plan", "seeds", "--out", "plan")
        prompts = (self.root / "plan/prompts.jsonl").read_text().splitlines()
        self.write("attempts", [attempt(json.loads(line)) for line in prompts])
        report = self.command("select", "attempts", "--prompts", "plan/prompts.jsonl",
                              "--max-tokens", "8", "--pairs", "chat=1", "--out", "selected")
        self.assertEqual(report["domains"], {"chat": {"0": 1, "50": 1}})
        items = (self.root / "selected/capture_items.jsonl").read_bytes()
        self.assertEqual(report["output_sha256"], hashlib.sha256(items).hexdigest())
        rows = []
        for line in items.splitlines():
            item = json.loads(line)
            opening = [THINK, REASONING, CLOSE] if item["effort"] else [CLOSE]
            rows.append(dict(id=item["id"], item_sha256=hashlib.sha256(line).hexdigest(),
                             token_ids=[BEGIN, USER, PROMPT, ASSISTANT] + opening + [ANSWER, END]))
        self.write("tokenizer", [dict(added_tokens=[dict(content=text, id=index)
                                                    for index, text in enumerate(calibration.MARKERS)])])
        options = ("targets", "ids", "--items", "selected/capture_items.jsonl", "--tokenizer", "tokenizer")
        self.write("ids", rows[:1])
        self.command(*options, "--out", "missing", success=False)
        self.write("ids", [dict(rows[0], item_sha256="0" * 64), rows[1]])
        self.command(*options, "--out", "unbound", success=False)
        self.assertFalse((self.root / "unbound").exists())
        self.write("ids", rows)
        report = self.command(*options, "--out", "output")
        self.assertEqual((report["positions"], report["cases"]), (3, 3))
        output = self.root / "output"
        self.assertEqual(json.loads((output / "MANIFEST.json").read_text()), report)
        masks = [json.loads(line) for line in (output / "masks.jsonl").read_text().splitlines()]
        self.assertEqual((output / "keys.txt").read_text().splitlines(), [mask["case"] for mask in masks])
        for mask in masks:
            folder = output / "cases" / mask["case"]
            prompt = json.loads((folder / "prompt_ids.json").read_text())
            tokens = json.loads((folder / "token_ids.json").read_text())
            metadata = json.loads((folder / "metadata.json").read_text())
            ids = indexed(rows)[mask["id"]]["token_ids"]
            first, last = mask["logits"]
            self.assertEqual(prompt, ids[:first+1])
            self.assertEqual(tokens, ids[first+1:last+1])
            self.assertEqual(tokens, [REASONING if mask["kind"] == "reasoning" else ANSWER])
            self.assertEqual(metadata["generated_positions"], len(tokens))
            self.assertEqual(metadata["alignment"], dict(mode="teacher_forced_text", prompt_ids_sha256=digest(prompt),
                                                        continuation_ids_sha256=digest(tokens)))
        self.command(*options, "--out", "output", success=False)

    def test_duplicate_ids_and_duplicate_fields_refused(self):
        self.write("seeds", [seed(1), seed(1)])
        self.command("plan", "seeds", "--out", "plan", success=False)
        (self.root / "seeds").write_text('{"id":"first","id":"second"}')
        self.command("plan", "seeds", "--out", "plan", success=False)
        self.assertFalse((self.root / "plan").exists())


if __name__ == "__main__":
    unittest.main()
