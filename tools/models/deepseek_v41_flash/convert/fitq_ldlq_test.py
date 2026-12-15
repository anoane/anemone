#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic checks of fitq_ldlq.py's --same-bits-as header rule (same_bits_resume). No model, card or library."""
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fitq_encode  # noqa: E402
import fitq_ldlq  # noqa: E402

PACK = "original.anemone"
RECORDED = dict(model_type="deepseek_v41", source=PACK, pack_header_digest=7, pack_bytes=9)


def metas():
    """This run's meta and plain meta: the new converter and library, the pack recorded."""
    meta = dict(converter=dict(commit="new", dirty=False), recipe=dict(library=dict(name="lib.so", sha256="n")),
                model=dict(RECORDED))
    return meta, json.loads(json.dumps(meta))


def stored(commit="old", **model):
    return dict(converter=dict(commit=commit, dirty=False), recipe=dict(library=dict(name="lib.so", sha256="o")),
                model=dict(model_type="deepseek_v41", source=PACK, **model))


def resumed(file_meta, commit="old"):
    meta, plain = metas()
    with contextlib.redirect_stdout(io.StringIO()) as out:
        fitq_ldlq.same_bits_resume(meta, plain, file_meta, commit, "x.fitq")
    return meta, plain, out.getvalue()


class SameBitsResumeTests(unittest.TestCase):
    def test_pre_record_header_keeps_its_model(self):
        """A header COMMIT wrote before the pack's record resumes: converter, library and model are the header's, so
        the resume's comparison of those keys finds no difference, and the line says the pack is not checked."""
        file_meta = stored()
        meta, plain, out = resumed(file_meta)
        for wanted in (meta, plain):
            self.assertEqual(fitq_encode.differences(file_meta, wanted), [])
        self.assertIn("records no native pack", out)
        self.assertIn(f"{PACK} is not checked", out)
        meta["model"]["source"] = "changed"  # the two metas hold their own copies
        self.assertEqual(plain["model"]["source"], PACK)

    def test_recorded_or_other_pack_left_to_the_resume(self):
        """A header that records its pack keeps this run's model (the resume compares the two packs); a pre-record
        header naming another pack file keeps this run's model too (the resume refuses it); another commit's header
        changes nothing."""
        meta, _, out = resumed(stored(pack_header_digest=8, pack_bytes=9))
        self.assertEqual(meta["model"], RECORDED)
        self.assertEqual(meta["converter"]["commit"], "old")
        self.assertNotIn("records no native pack", out)
        other = stored()
        other["model"]["source"] = "another.anemone"
        meta, _, out = resumed(other)
        self.assertEqual(meta["model"], RECORDED)
        self.assertNotIn("records no native pack", out)
        meta, plain, out = resumed(stored(), commit="neither")
        self.assertEqual((meta, plain, out), (*metas(), ""))


if __name__ == "__main__":
    unittest.main()
