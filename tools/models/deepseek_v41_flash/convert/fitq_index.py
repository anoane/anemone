#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The text index of the FITQ records of a map's routed experts: the order a row refit's float32 row scales follow
(fitq_sidecar.py --srow-index, srow_transfer.py). CPU only, its inputs read only.

    fitq_index.py --fitq <file.fitq> [--fitq <file.fitq> ...] --layers 0-39 --out <index>

A line a file (file NUMBER PATH, the absolute path), then a line a record of every routed expert of --layers, both
kinds, in (layer, kind, expert) order, each from the last --fitq file holding it finished (fitq_sidecar.py's join):
    record LAYER KIND EXPERT FILE ROWS COLUMNS KS ROT_IN ROT_OUT CENTRE UNIT STREAMS S_ROW OUT_SIGNS SIGN_IN_BITS
KIND 0 gate_up, 1 down; the last four are the offsets in its file of the record's parts and of its sign_in record's
bits. A record of another shape, trellis or rotation is refused. The same text as the yaqa research tools' fitq-index.
"""
import argparse
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "convert"))
sys.path.insert(1, str(pathlib.Path(__file__).resolve().parent))
import fitq_encode  # noqa: E402
import fitq_file  # noqa: E402
import fitq_verify  # noqa: E402

KINDS = ("gate_up", "down")
SHAPES = {"gate_up": [2 * fitq_encode.INTERMEDIATE, fitq_encode.HIDDEN],
          "down": [fitq_encode.HIDDEN, fitq_encode.INTERMEDIATE]}
TRELLIS_L, TRELLIS_V, ROTATION = 32, 4, 128  # the records the engine's FITQ decode takes
TILE_WEIGHTS = 256
WORD_BYTES = 4


def numbers(text):
    out = []
    for piece in filter(None, text.split(",")):
        first, _, last = piece.partition("-")
        out.extend(range(int(first), int(last or first) + 1))
    return out


def index_lines(paths, layers):
    opened = []
    for path in paths:
        header, payload = fitq_verify.header_of(path)
        opened.append((os.path.abspath(path), payload, header["tensors"],
                       fitq_encode.done_records(path + fitq_encode.DONE_SUFFIX)))
    lines = [f"file {number} {path}" for number, (path, _, _, _) in enumerate(opened)]
    for layer in layers:
        for kind_number, kind in enumerate(KINDS):
            for expert in range(fitq_encode.EXPERTS):
                name = f"layers.{layer}.ffn.experts.{expert}.{kind}"
                holders = [n for n, (_, _, tensors, done) in enumerate(opened) if name in tensors and name in done]
                if not holders:
                    sys.exit(f"fitq_index.py: no file holds {name} finished")
                number = holders[-1]
                _, payload, tensors, _ = opened[number]
                record, signs = tensors[name], tensors[tensors[name]["sign_in"]]
                rows, columns = record["shape"]
                stream_bytes = rows * columns // TILE_WEIGHTS * WORD_BYTES * fitq_file.stream_words(record["code"])
                if [rows, columns] != SHAPES[kind] or (record["L"], record["V"]) != (TRELLIS_L, TRELLIS_V) or \
                        (record["rot_in"], record["rot_out"]) != (ROTATION, ROTATION) or \
                        record["kS"] != fitq_file.CODE_TYPES[record["code"]]["kS"] or \
                        record["parts"]["streams"][1] != stream_bytes or signs["n"] != columns:
                    sys.exit(f"fitq_index.py: {name}: not a record of the engine's FITQ decode")
                parts = record["parts"]
                lines.append(" ".join(map(str, (
                    "record", layer, kind_number, expert, number, rows, columns, record["kS"], record["rot_in"],
                    record["rot_out"], repr(float(record["centre"])), repr(float(record["unit"])),
                    payload + parts["streams"][0], payload + parts["s_row"][0], payload + parts["out_signs"][0],
                    payload + signs["parts"]["bits"][0]))))
    return lines, len(opened)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fitq", action="append", required=True)
    parser.add_argument("--layers", required=True)
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args()
    lines, files = index_lines(arguments.fitq, numbers(arguments.layers))
    pathlib.Path(arguments.out).write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(out=arguments.out, files=files, records=len(lines) - files)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
