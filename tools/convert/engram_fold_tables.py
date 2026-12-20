# SPDX-License-Identifier: AGPL-3.0-or-later
"""The table behind engram_constants.c: what the n-gram token map makes of every code point.

The model's reference folds a token's text with the tokenizers library: NFKC, NFD, StripAccents, Lowercase. NFD after
NFKC is NFKD, which decomposes each code point by itself (and orders marks, which StripAccents then removes), and
Lowercase works a character at a time: so the folded text is each code point's folded text, one after the other. This
tool asks the library for all 1,112,064 of them and writes the ones that change, without the Hangul syllables, which
decompose by arithmetic. tools/measure/snapshot_identity.c compares what comes of it with a converted pack.

    engram_fold_tables.py <output file>       needs the tokenizers module; `make regenerate_engram` calls it
"""
import sys

CODE_POINTS = 0x110000
SURROGATES = range(0xD800, 0xE000)
HANGUL_SYLLABLES = range(0xAC00, 0xD7A4)
LARGEST_STEP = 2                                           # upper and lower case alternate in many blocks
LINE_LIMIT = 78


def folded_code_points():
    from tokenizers import normalizers                     # the reference's library: imported only here
    normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(),
                                       normalizers.Lowercase()])
    for code_point in range(CODE_POINTS):
        if code_point in SURROGATES or code_point in HANGUL_SYLLABLES:
            continue
        folded = normalizer.normalize_str(chr(code_point))
        if folded != chr(code_point):
            yield code_point, [ord(character) for character in folded]


def rows_text(declaration, rows):
    """A C array, as many rows to a line as fit."""
    lines, line = [f"static const uint32_t {declaration} = {{"], "\t"
    for row in rows:
        text = ", ".join(map(str, row)) + "," if isinstance(row, tuple) else f"{row},"
        if len(line) > 1 and len(line) + len(text) + 1 > LINE_LIMIT:
            lines.append(line.rstrip())
            line = "\t"
        line += text + " "
    return "\n".join(lines + [line.rstrip(), "};", ""])


def main(output_path):
    removed, runs, many, many_text = [], [], [], []
    for code_point, folded in folded_code_points():
        if not folded:
            if removed and removed[-1][1] == code_point - 1:
                removed[-1][1] = code_point
            else:
                removed.append([code_point, code_point])
        elif len(folded) == 1:
            run = runs[-1] if runs else None
            step = code_point - run[1] if run else 0
            if run and 0 < step <= LARGEST_STEP and run[2] in (0, step) \
                    and folded[0] - code_point == run[3] - run[0]:
                run[1], run[2] = code_point, step
            else:
                runs.append([code_point, code_point, 0, folded[0]])
        else:
            many.append((code_point, len(many_text)))
            many_text += folded
    many.append((CODE_POINTS, len(many_text)))
    for run in runs:
        run[2] = max(run[2], 1)
    with open(output_path, "w", encoding = "ascii") as output:
        output.write("/* SPDX-License-Identifier: AGPL-3.0-or-later */\n"
                     "/* Written by tools/convert/engram_fold_tables.py. Code points: the removed ones, first and last of\n"
                     " * a range; runs, first, last, step and what the first becomes, the others as far from theirs; and\n"
                     " * those that become several, with where their text begins (it ends where the next one's does). Flat:\n"
                     " * engram_constants.c has the columns. */\n")
        output.write(rows_text("fold_removed[]", map(tuple, removed)))
        output.write(rows_text("fold_runs[]", map(tuple, runs)))
        output.write(rows_text("fold_many[]", many))
        output.write(rows_text("fold_many_text[]", many_text))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
