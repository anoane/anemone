#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fails when an include, an object's headers or its symbols cross a line of the source tree's layering (docs/DEVELOPMENT.md).

    layering_lint.py [--model-folder FOLDER]... --includes <the tree's root>
    layering_lint.py [--model-folder FOLDER]... --built <the tree's root> <build folder>...

--includes reads every quoted include of source/, tests/, tools/ and generated/, resolved in the compiler's order (the
includer's folder, then source/, generated/, and tests/ for a file under tests/), and reports:
  - L1: an engine or model file that includes a file of another module that its module's module.mk does not name in
    <module>_REQUIRES (a module: the nearest folder below source/ holding a module.mk; generated/<x> is source/<x>'s),
    and source/main.c, the program's main() in no module, one of a module PROGRAM_REQUIRES does not name;
  - L2: a file outside a model's folders (source/, tests/, tools/ and generated/ models/<model>/) that includes one of
    its files, or a model's file that includes another model's;
  - L4: a <what>_internal.h included from another folder (a test in its subject's mirror folder below tests/ excepted,
    and the named pairs of L4_TEST_READERS, debt D-L4); a listed file that no longer includes its header;
  - L8: a .cu or .cuh of a generic folder that includes a model's .cuh.
--built reads what the compiler really did, in each build folder (build/debug, build/kernels_checked):
  - L2: an object of a generic file whose .d names a model's file, transitively included;
  - L3: an object of a generic file that leaves undefined a symbol a model's object defines (nm; debug objects have no
    LTO, so their symbols are exact), and a model's object below source/models/ that uses a symbol of engine/runtime,
    engine/server or engine/cli (a model's tests, below tests/models/, drive the engine). A name of the C library that
    a test program's own object (tests/, <name>_test) defines over the library's, its own calloc for example, is no
    symbol of a model: that object is linked into that one program, and every other one takes the library's. Any other
    name it defines counts, and so does the library's name in a test's support object, which every test program links.
--model-folder FOLDER (before the mode, repeated as needed): a model folder outside source/models, make
second_model's stub below tests/check_cases/, read as source/models/<its name>/: its files are the tree's under that
name and its module.mk that model's (and in the .d files and the objects, its paths are named so).
tests/check_cases/ is never read otherwise: it holds the lints' own cases. Each problem is a line on standard
error; the count goes to standard output; the exit status is 1 when there is one.

Check tool: not part of the engine.
"""
import ctypes
import os
import re
import subprocess
import sys

ROOTS = ("source", "tests", "tools", "generated")
SKIPPED = "tests/check_cases/"
C_FAMILY = (".c", ".h", ".cu", ".cuh", ".inc")
QUOTED_INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)
RUNTIME_MODULES = ("engine/runtime", "engine/server", "engine/cli")
EXIT_STATUS_USAGE = 2
INCLUDES_ARGUMENTS = 2
LEAST_BUILT_ARGUMENTS = 3
SCHEDULER_INTERNAL = "source/engine/runtime/scheduler/scheduler_internal.h"
SERVER_INTERNAL = "source/engine/server/server_internal.h"
C_LIBRARY = "libc.so.6"  # whose names a test program may define for itself (L3)
PROGRAM_FILE = "source/main.c"  # the program's main(), in no module (layout_lint.py)
PROGRAM_REQUIRES = {"common", "engine/cli"}  # the modules it may include: source/main.c's row of the layering
# Debt D-L4 (v0.0.9: a test-only seam header for the fields of struct inference_engine and of the server that these
# read): each file below reads one other module's internal header, the one named, where no mirror folder holds both.
L4_TEST_READERS = {
    ("tests/engine/cli/cli_golden_capture_test.c", SCHEDULER_INTERNAL),
    ("tests/engine/runtime/scheduler/prefix_boundary_test.c", SERVER_INTERNAL),
    ("tests/engine/runtime/scheduler/prefix_stable_test.c", SERVER_INTERNAL),
    ("tests/engine/server/server_forks_test.c", SCHEDULER_INTERNAL),
    ("tests/engine/server/server_test.c", SCHEDULER_INTERNAL),
    ("tests/support/batch_fixture.c", SCHEDULER_INTERNAL),
}


def read(path):
    with open(path, encoding = "utf8", errors = "surrogateescape") as handle:
        return handle.read()


class Tree:
    """The tree's files, its modules' requirements and its models (each module.mk that names a MODEL_PREFIX_)."""

    def __init__(self, root, model_folders = ()):
        self.root, self.files, self.disk_paths = root, [], {}
        for top in ROOTS:
            for directory, folders, names in os.walk(os.path.join(root, top)):
                folders.sort()
                for name in sorted(names):
                    path = os.path.relpath(os.path.join(directory, name), root)
                    if not path.startswith(SKIPPED):
                        self.files.append(path)
        for folder in model_folders:  # its files under source/models/<its name>/, each remembered by its disk path
            named = os.path.join("source", "models", os.path.basename(os.path.normpath(folder)))
            for directory, folders, names in os.walk(os.path.join(root, folder)):
                folders.sort()
                for name in sorted(names):
                    disk = os.path.relpath(os.path.join(directory, name), root)
                    path = os.path.join(named, os.path.relpath(disk, os.path.normpath(folder)))
                    self.disk_paths[path] = disk
                    self.files.append(path)
        self.tree_paths = {disk: path for path, disk in self.disk_paths.items()}
        self.present = set(self.files)
        self.requires, self.models = {}, []
        for path in self.files:
            if os.path.basename(path) != "module.mk" or not path.startswith("source/"):
                continue
            text = read(self.disk(path)).replace("\\\n", " ")
            module = os.path.dirname(path)[len("source/"):]
            found = re.search(rf"^{re.escape(module)}_REQUIRES\s*:?=(.*)$", text, re.M)
            self.requires[module] = set(found[1].split()) if found else set()
            if re.search(r"^MODEL_PREFIX_\w+\s*:?=", text, re.M) and module.startswith("models/"):
                self.models.append(module[len("models/"):])

    def disk(self, path):
        """a tree path's file on disk"""
        return os.path.join(self.root, self.disk_paths.get(path, path))

    def named(self, path):
        """a path on disk (a .d file's, an object's source) as the tree names it"""
        return self.tree_paths.get(path, path)

    def model_of(self, path):
        return next((model for model in self.models for top in ROOTS if path.startswith(f"{top}/models/{model}/")),
                    None)

    def module_of(self, path):
        if path.startswith("generated/"):
            path = "source/" + path[len("generated/"):]
        if not path.startswith("source/"):
            return None
        folder = os.path.dirname(path)
        while folder.startswith("source/"):
            if os.path.join(folder, "module.mk") in self.present:
                return folder[len("source/"):]
            folder = os.path.dirname(folder)
        return ""

    def resolve(self, includer, spelling):
        for folder in [os.path.dirname(includer), "source", "generated"] + \
                (["tests"] if includer.startswith("tests/") else []):
            candidate = os.path.normpath(os.path.join(folder, spelling))
            if candidate in self.present:
                return candidate
        return None


def include_problems(tree):
    problems, count, readers_seen = [], 0, set()
    for path in tree.files:
        if not path.endswith(C_FAMILY):
            continue
        text = read(tree.disk(path))
        own_model, own_module = tree.model_of(path), tree.module_of(path)
        for match in QUOTED_INCLUDE.finditer(text):
            target = tree.resolve(path, match[1])
            if target is None:
                continue
            count += 1
            where = f"{path}:{text.count(chr(10), 0, match.start()) + 1}"
            target_model = tree.model_of(target)
            if target_model and own_model != target_model:
                problems.append(f"{where}: L2: includes {target}, a file of the model {target_model}")
            if os.path.basename(target).endswith("_internal.h") and os.path.dirname(target) != os.path.dirname(path):
                mirror = path.startswith("tests/") and os.path.dirname(path)[len("tests/"):] == \
                    os.path.dirname(target)[len("source/"):]
                if (path, target) in L4_TEST_READERS:
                    readers_seen.add((path, target))
                elif not mirror:
                    problems.append(f"{where}: L4: includes {target}, private to {os.path.dirname(target)}/")
            if path.endswith((".cu", ".cuh")) and own_model is None and target_model and target.endswith(".cuh"):
                problems.append(f"{where}: L8: a generic module includes the model's {target}")
            if own_module is not None and path.startswith("source/"):
                target_module = tree.module_of(target)
                program = path == PROGRAM_FILE
                required = PROGRAM_REQUIRES if program else tree.requires.get(own_module, set())
                if target_module is not None and target_module != own_module and target_module not in required:
                    problems.append(f"{where}: L1: includes {target}, of {target_module or 'source/'}, which " +
                                    ("PROGRAM_REQUIRES does not name" if program else
                                     f"{own_module}'s module.mk does not require"))
    for path, target in sorted(L4_TEST_READERS - readers_seen):
        if path in tree.present:
            problems.append(f"{path}: L4: listed in L4_TEST_READERS for {target}, which it no longer includes")
    return problems, count


def built_problems(tree, builds):
    problems, objects = [], []
    for build in builds:
        for directory, _, names in os.walk(build):
            for name in sorted(names):
                path = os.path.join(directory, name)
                if name.endswith(".d"):
                    head, _, prerequisites = read(path).replace("\\\n", " ").partition(":")
                    words = prerequisites.split()
                    source = next((tree.named(os.path.normpath(word)) for word in words
                                   if word.endswith((".c", ".cu"))), None)
                    if source is None or source.startswith(SKIPPED) or tree.model_of(source):
                        continue
                    for word in sorted(set(words)):
                        model = tree.model_of(tree.named(os.path.normpath(word)))
                        if model:
                            problems.append(f"{source}: L2: its object reaches {tree.named(os.path.normpath(word))}, "
                                            f"a file of "
                                            f"the model {model} ({path})")
                elif name.endswith(".o"):
                    objects.append((build, path))
    defined, undefined, library = {}, {}, ctypes.CDLL(C_LIBRARY)
    for build, path in objects:
        relative = tree.named(os.path.relpath(path, build)[:-len(".o")] + ".c")[:-len(".c")]
        if not relative.startswith(("source/", "tests/")):
            continue
        own_program = relative.startswith("tests/") and relative.endswith("_test")
        listed = subprocess.run(["nm", "-g", path], capture_output = True, text = True, check = True).stdout
        for line in listed.split("\n"):
            fields = line.split()
            if len(fields) == 3:
                if not (own_program and hasattr(library, fields[2])):
                    defined.setdefault(fields[2], relative)
            elif len(fields) == 2 and fields[0] == "U":
                undefined.setdefault(relative, set()).add(fields[1])
    for relative, names in sorted(undefined.items()):
        own = tree.model_of(relative + ".c") or tree.model_of(relative + ".cu")
        for name in sorted(names):
            where = defined.get(name)
            if where is None:
                continue
            target_model = tree.model_of(where + ".c") or tree.model_of(where + ".cu")
            if own is None and target_model:
                problems.append(f"{relative}: L3: uses {name}, which the model {target_model}'s {where} defines")
            elif own and relative.startswith("source/") and target_model is None and \
                    where.startswith(tuple(f"source/{m}/" for m in RUNTIME_MODULES)):
                problems.append(f"{relative}: L3: the model's object uses {name} of {where}")
    return problems, len(objects)


def main():
    arguments, model_folders = sys.argv[1:], []
    while arguments[:1] == ["--model-folder"] and len(arguments) > 1 and os.path.isdir(arguments[1]):
        model_folders.append(arguments[1])
        arguments = arguments[2:]
    if arguments[:1] == ["--includes"] and len(arguments) == INCLUDES_ARGUMENTS and os.path.isdir(arguments[1]):
        tree = Tree(arguments[1], model_folders)
        problems, count = include_problems(tree)
        summary = f"layering (includes): {len(tree.files)} files, {count} quoted includes"
    elif arguments[:1] == ["--built"] and len(arguments) >= LEAST_BUILT_ARGUMENTS and \
            all(os.path.isdir(folder) for folder in arguments[1:]):
        tree = Tree(arguments[1], model_folders)
        problems, count = built_problems(tree, arguments[2:])
        summary = f"layering (built): {count} objects of {', '.join(arguments[2:])}"
    else:
        print(__doc__, file = sys.stderr)
        return EXIT_STATUS_USAGE
    for problem in problems:
        print(problem, file = sys.stderr)
    print(f"{summary}; {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
