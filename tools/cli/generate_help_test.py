#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""generate_help.py's help-length guard: the catalog's entries fit, and a planted entry past the limit is named."""
import importlib.util
import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("help_generator", HERE / "generate_help.py")
GENERATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GENERATOR)
LIMIT = GENERATOR.HELP_ENTRY_MOST_BYTES
WIDE_CHARACTER = "µ"  # two bytes of UTF-8: the guard counts bytes, as the compiler does


def planted(name, text):
    """A generated file's shape with one entry, its text split into adjacent literals as generate_help.py does."""
    halves = (text[:len(text) // 2], text[len(text) // 2:])
    return ("static const struct knob_help planted[] = {\n\t{ " + json.dumps(name) + ",\n" +
            "".join("\t  " + json.dumps(half) + "\n" for half in halves) + "\t},\n};\n")


class HelpLengthGuard(unittest.TestCase):
    def test_catalog_entries_fit(self):
        outputs, _, _ = GENERATOR.generate()  # raises on any entry past the limit
        for emitted in outputs:
            self.assertEqual(GENERATOR.overlength_entries(emitted), [])

    def test_entry_at_the_limit_passes(self):
        text = "a" * (LIMIT - len(WIDE_CHARACTER.encode())) + WIDE_CHARACTER
        self.assertEqual(GENERATOR.overlength_entries(planted("--at_limit", text)), [])

    def test_entry_past_the_limit_is_named_with_its_bytes(self):
        text = "a" * (LIMIT - len(WIDE_CHARACTER.encode()) + 1) + WIDE_CHARACTER
        self.assertEqual(GENERATOR.overlength_entries(planted("--past_limit", text)), [("--past_limit", LIMIT + 1)])


if __name__ == "__main__":
    unittest.main()
