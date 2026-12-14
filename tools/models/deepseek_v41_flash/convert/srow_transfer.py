#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A row refit's float32 row scales carried onto a map whose records are partly re-encoded, without a new refit
(fitq_sidecar.py --srow of a hybrid of two encodes). CPU only, its inputs read only.

    srow_transfer.py <base index> <base srow> <new index> <out srow> [--own]

The base index and srow: a refit's records (fitq_index.py) and its row scales in that order; the new index: the new
map's records (fitq_index.py, the re-encoding .fitq last). For every record of the new index, in its order:
    out = s_new x ALPHA / s_old   (a row; s the record's fp16 s_row, ALPHA the base srow's row scale)
so an unchanged record (same file, same offset) gets ALPHA exactly and a re-encoded one keeps the refit's per-row
correction on its own scales. --own: a re-encoded record keeps its own row scales (out = s_new). A record whose rows or
unit change is refused; every output must be finite and positive. Prints the spread of ALPHA / s_old over the
re-encoded records.
"""
import argparse
import sys

import numpy

FIELD_LAYER, FIELD_ROWS, FIELD_UNIT, FIELD_S_ROW = 1, 5, 11, 13  # fitq_index.py's record fields
PERCENTILES = (1, 99)


def parse(path):
    files, records = {}, {}
    with open(path) as stream:
        for line in stream:
            fields = line.split()
            if fields[:1] == ["file"]:
                files[int(fields[1])] = fields[2]
            elif fields[:1] == ["record"]:
                layer, kind, expert, number, rows = map(int, fields[FIELD_LAYER:FIELD_ROWS + 1])
                records[(layer, kind, expert)] = dict(file=number, rows=rows, unit=fields[FIELD_UNIT],
                                                      s_row=int(fields[FIELD_S_ROW]))
    return files, records


def scales(files, record):
    return numpy.fromfile(files[record["file"]], dtype=numpy.float16, count=record["rows"],
                          offset=record["s_row"]).astype(numpy.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base_index")
    parser.add_argument("base_srow")
    parser.add_argument("new_index")
    parser.add_argument("out_srow")
    parser.add_argument("--own", action="store_true", help="re-encoded records keep their own row scales")
    arguments = parser.parse_args()
    base_files, base = parse(arguments.base_index)
    new_files, new = parse(arguments.new_index)
    alpha = numpy.fromfile(arguments.base_srow, dtype=numpy.float32)
    offsets, at = {}, 0
    for key, record in base.items():  # the index's order: the base srow's
        offsets[key] = at
        at += record["rows"]
    if at != len(alpha):
        sys.exit(f"{arguments.base_srow}: {len(alpha)} rows, {arguments.base_index} {at}")
    out, ratios = [], []
    for key, record in new.items():
        old = base.get(key)
        if old is None or (old["rows"], old["unit"]) != (record["rows"], record["unit"]):
            sys.exit(f"{key}: not in the base index, or its rows/unit changed")
        scale = alpha[offsets[key]:offsets[key] + old["rows"]]
        if new_files[record["file"]] == base_files[old["file"]] and record["s_row"] == old["s_row"]:
            out.append(scale)
            continue
        s_new = scales(new_files, record)
        ratios.append(scale / scales(base_files, old))
        out.append(s_new if arguments.own else s_new * ratios[-1])
    result = numpy.concatenate(out).astype(numpy.float32)
    if not (numpy.isfinite(result) & (result > 0)).all():
        sys.exit("srow_transfer.py: a row scale is not finite and positive")
    result.tofile(arguments.out_srow)
    spread = numpy.concatenate(ratios) if ratios else numpy.ones(1, numpy.float32)
    low, high = numpy.percentile(spread, PERCENTILES)
    own = ", own scales" if arguments.own else ""
    print(f"{arguments.out_srow}: {len(new)} records ({len(ratios)} re-encoded{own}), {len(result)} rows; "
          f"ALPHA / s_old over the re-encoded: median {numpy.median(spread):.6f}, p1 {low:.6f}, p99 {high:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
