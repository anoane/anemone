#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""make second_model's runs (DESIGN_v2 section 9): the program built with the stub second model beside the build's
first model, against the program of the first model alone.

    second_model_check.py FIRST_PROGRAM SECOND_PROGRAM --first FOLDER --second FOLDER --knob NAME... [--pack FILE]

  - the resolver dry runs: generate and serve on each GPU split, with no axis flag and with each axis flag, help,
    help knobs and --version, each also under --model=<first>, give the same exit status, standard output and
    standard error on both programs, byte for byte: the first model's texts and defaults do not change;
  - help --model=<second> knobs on SECOND_PROGRAM prints the engine's rows (FIRST_PROGRAM's, after its
    model's preface) and then each --knob NAME's row;
  - FILE, a pack of the first model (by default the toy pack make_pack.py writes from the first model's converter
    part: it needs NumPy, as python_tests do), is refused by SECOND_PROGRAM's load under --model=<second> with the
    registry's one line, which also shows that the registry's check passed at the start.
Every run has an empty HOME, no card (CUDA_VISIBLE_DEVICES empty) and data files that do not exist, so it stops
before any socket, storage or card; the pack's run reads the pack's header and tables only. Each problem is a line on
standard error; the count goes to standard output; the exit status is 1 when there is one.

Check tool: not part of the engine.
"""
import argparse
import concurrent.futures
import contextlib
import io
import os
import subprocess
import sys
import tempfile

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir))
MISSING = "/nonexistent/second_model/"
SPLITS = (None, "pp5", "tp4_pro", "tp4_exl3")
AXIS_FLAGS = ((), ("--category=code",), ("--exactness=exact",), ("--concurrency=single",), ("--focus=decode",))
HELP_CASES = (("--version",), ("help",), ("help", "knobs"))
RUN_SECONDS = 60
PARALLEL_RUNS = 8
REFUSAL_LINE = 'model: the pack holds "'
TOY_SOURCE_FILE = "model-00001-of-00001.safetensors"
CONVERT_JOBS = 1


def run(program, arguments, home):
    environment = {"PATH": "/usr/bin:/bin", "HOME": home, "CUDA_VISIBLE_DEVICES": "", "LANG": "C"}
    done = subprocess.run([program, *arguments], capture_output = True, env = environment, timeout = RUN_SECONDS,
                          check = False)
    return done.returncode, done.stdout, done.stderr


def dry_run_cases(first):
    cases = list(HELP_CASES)
    for command in ("generate", "serve"):
        for split in SPLITS:
            pack = MISSING + ("model.exl3map" if split == "tp4_exl3" else "model.anemone")
            files = ([MISSING + "messages.json"] if command == "generate" else []) + [MISSING + "front_end.tables",
                                                                                      pack]
            for flags in AXIS_FLAGS:
                cases.append((command, *([f"--placement={split}"] if split else []), *flags, *files))
    return cases + [(case[0], f"--model={first}", *case[1:]) for case in cases]


def toy_pack(first, folder):
    """the first model's toy pack, written by make_pack.py from its converter part's self-test units"""
    sys.path.insert(0, os.path.join(ROOT, "tools", "convert"))
    import make_pack  # imported here: it needs NumPy, and only the toy pack needs it
    import model_parts
    model_parts.run_model_folder = first
    model = make_pack.model_part()
    source, pack = os.path.join(folder, "source"), os.path.join(folder, "toy.pack")
    os.mkdir(source)
    tensors = [tensor for _, _, unit_tensors in model.self_test_units() for tensor in unit_tensors]
    make_pack.write_safetensors_file(os.path.join(source, TOY_SOURCE_FILE), tensors)
    with contextlib.redirect_stdout(io.StringIO()):
        make_pack.convert(source, pack, CONVERT_JOBS, False)
    return pack


def knob_problems(first_program, second_program, second, knobs, home):
    """the engine's rows and then the stub's in the stub's help knobs"""
    _, first_text, _ = run(first_program, ["help", "knobs"], home)
    status, second_text, _ = run(second_program, ["help", f"--model={second}", "knobs"], home)
    first_text, second_text = first_text.decode(), second_text.decode()
    head = os.path.commonprefix([first_text, second_text])
    head = head[:head.rfind("\n") + 1]  # the engine's lines before a model's preface
    rest = second_text[len(head):].split("\n")
    engine = 0  # the longest run of whole lines after the head that FIRST_PROGRAM also prints: the engine's rows
    while engine < len(rest) and "\n".join(rest[:engine + 1]) + "\n" in first_text[len(head):]:
        engine += 1
    own = rest[engine:]
    problems = [] if status == 0 else [f"help --model={second} knobs: exit {status}"]
    if engine == 0:
        problems.append(f"help --model={second} knobs: none of the engine's rows follows its first lines")
    problems += [f"help --model={second} knobs: no row {knob} after the engine's" for knob in knobs
                 if not any(line == knob for line in own)]
    return problems, f"help --model={second} knobs: {engine} lines of the engine's rows, then {len(own)} of its own"


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("first_program")
    parser.add_argument("second_program")
    parser.add_argument("--first", required = True)
    parser.add_argument("--second", required = True)
    parser.add_argument("--knob", action = "append", required = True)
    parser.add_argument("--pack")
    arguments = parser.parse_args()
    problems, lines = [], []
    with tempfile.TemporaryDirectory() as folder:
        home = os.path.join(folder, "home")
        os.mkdir(home)
        cases = dry_run_cases(arguments.first)
        with concurrent.futures.ThreadPoolExecutor(PARALLEL_RUNS) as pool:
            pairs = list(pool.map(lambda case: (run(arguments.first_program, case, home),
                                                run(arguments.second_program, case, home)), cases))
        differing = [" ".join(case) for case, (left, right) in zip(cases, pairs) if left != right]
        problems += [f"dry run differs: {case}" for case in differing]
        lines.append(f"dry runs: {len(cases)} cases, {len(cases) - len(differing)} byte-identical on both programs")
        found, line = knob_problems(arguments.first_program, arguments.second_program, arguments.second,
                                    arguments.knob, home)
        problems += found
        lines.append(line)
        pack = arguments.pack or toy_pack(arguments.first, folder)
        status, _, error = run(arguments.second_program, ["load", f"--model={arguments.second}", pack], home)
        refusals = [text for text in error.decode().split("\n") if text.startswith(REFUSAL_LINE)]
        if status == 0 or len(refusals) != 1 or f"({arguments.second})" not in refusals[0]:
            problems.append(f"load --model={arguments.second} of the first model's pack: exit {status}, "
                            f"{len(refusals)} refusal lines: {error.decode()[-300:]!r}")
        lines.append(f"load --model={arguments.second} of {'the given' if arguments.pack else 'the toy'} pack: "
                     f"exit {status}: {refusals[0] if refusals else 'no refusal line'}")
    for problem in problems:
        print(problem, file = sys.stderr)
    print("\n".join(lines + [f"second model: {len(problems)} problems"]))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
