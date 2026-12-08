#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare the machine code of two builds kernel by kernel, so that a change meant to leave the kernels alone proves it.

    sass_equal.py A B

A and B: two cubins, objects or shared libraries, or two folders, whose *.cubin and *.cu.o files pair by their path
below the folder. A kernel is its architecture (cuobjdump's "code for sm_NN") and its name; it is the same when its
instructions are (their text and encodings, the address comments dropped). An anonymous namespace's mangled name
(its length, the compiled path and nvcc's hashes) compares as <anonymous>, so that builds in other folders pair.
One line a kernel that is not the same ("differ" with both instruction counts, "only_a", "only_b") and a file only
one side holds, then the counts. Exit 0 when every kernel of both sides is the same, 1 otherwise, 2 when a file
cannot be disassembled.

Check tool: not part of the engine.
"""
from pathlib import Path
import re
import subprocess
import sys

CUOBJDUMP = '/usr/local/cuda/bin/cuobjdump'
MACHINE_CODE = ('*.cubin', '*.cu.o')
FUNCTION = re.compile(r'^\s*Function : (\S+)')
ARCHITECTURE = re.compile(r'^\s*code for (sm_\w+)')
ADDRESS = re.compile(r'/\*[0-9a-f]{4,}\*/')
ANONYMOUS = re.compile(r'\d+_GLOBAL__N__[0-9a-f]+_\d+_\w*?_[0-9a-f]{8}(?=\d)')
VERDICTS = ('same', 'differ', 'only_a', 'only_b')


def kernels_of(sass):
    """cuobjdump -sass's text as {"<architecture> <kernel>": [instruction lines]}"""
    found, name, architecture = {}, None, 'sm_?'
    for line in sass.splitlines():
        target = ARCHITECTURE.match(line)
        if target:
            architecture, name = target.group(1), None
            continue
        function = FUNCTION.match(line)
        if function:
            name = f"{architecture} {ANONYMOUS.sub('<anonymous>', function.group(1))}"
            found[name] = []
        elif name is not None and line.strip():
            found[name].append(' '.join(ADDRESS.sub('', line).split()))
    return found


def compared(first, second):
    """each kernel's verdict line, in name order"""
    lines = []
    for name in sorted(set(first) | set(second)):
        if name not in second:
            lines.append(('only_a', name))
        elif name not in first:
            lines.append(('only_b', name))
        elif first[name] != second[name]:
            lines.append(('differ', f'{name} {len(first[name])} {len(second[name])}'))
        else:
            lines.append(('same', name))
    return lines


def disassembled(path):
    run = subprocess.run([CUOBJDUMP, '-sass', str(path)], capture_output=True, text=True)
    if run.returncode != 0:
        raise ValueError(f'{path}: cuobjdump failed: {run.stderr.strip()}')
    return kernels_of(run.stdout)


def file_pairs(first, second):
    """the files to compare: the two given, or the two folders' machine code by its path below them"""
    if not (first.is_dir() and second.is_dir()):
        return [(first, second)], []
    below = [{path.relative_to(folder) for pattern in MACHINE_CODE for path in folder.rglob(pattern)}
             for folder in (first, second)]
    alone = [f'only_a file {path}' for path in sorted(below[0] - below[1])] + \
            [f'only_b file {path}' for path in sorted(below[1] - below[0])]
    return [(first / path, second / path) for path in sorted(below[0] & below[1])], alone


def main():
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    pairs, alone = file_pairs(Path(sys.argv[1]), Path(sys.argv[2]))
    counts = dict.fromkeys(VERDICTS, 0)
    try:
        for first, second in pairs:
            for verdict, line in compared(disassembled(first), disassembled(second)):
                counts[verdict] += 1
                if verdict != 'same':
                    print(f'{verdict} {first.name}: {line}')
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    for line in alone:
        print(line)
    print(', '.join(f'{count} {verdict}' for verdict, count in counts.items()) +
          f' (of {sum(counts.values())} kernels in {len(pairs)} files)')
    return 0 if counts['same'] == sum(counts.values()) and not alone else 1


if __name__ == '__main__':
    sys.exit(main())
