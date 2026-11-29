#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fails when generic code names a model, or a model's header declares a name without the model's prefix.

    model_words_lint.py [--model-folder FOLDER]... <the tree's root>
    model_words_lint.py [--model-folder FOLDER]... --facts <the tree's root>
    model_words_lint.py --residual <the tree's root>

Each model's module.mk (source/models/<model>/module.mk) gives its prefix (MODEL_PREFIX_<model>), its words
(MODEL_WORDS_<model>) and its tensor name patterns (MODEL_TENSOR_PATTERNS_<model>). Over the C, CUDA and Python of
source/, tests/, tools/ and generated/ (comments and literals told apart from identifiers; an include's path is its
layering's, not a word), reported:
  - L5: outside a model's folders (source/, tests/, tools/ and generated/ models/<model>/), an identifier, a string
    literal or a comment holding one of its words, in any case, at the start of a word part, or a string matching one
    of its patterns;
  - L6: in a model's header below source/ or tests/, a macro, enumerator, tag, typedef or declaration that is not
    static whose name does not start with the model's prefix (include guards too: two models link into one program;
    a macro the header #undefs is its own and declares nothing; a continued #define is one line; an enum item that
    expands a list macro declares its last name);
  - D7: anywhere, an identifier with a word part `offload` that does not follow `head` or `expert` (the head
    offload and the expert offload are the two the engine has).
An exception is a line of tools/check/model_words_allowed.txt (the engine's public interfaces) or of
tools/models/<model>/check/model_words_allowed.txt: `<path> <text> <reason>`, the hit's file and a text the hit's token
holds. The ratchet of debt D-l5 (Main P229): tools/check/model_words_baseline.txt holds, one row per token, each
comment and string that held L5 words at the release (`<path>\t<kind>\t<the token, each whitespace run one space>`);
such a token is held, as many times as it has rows; a row with no token left is reported, so the file shrinks with
the debt; an identifier is never held. --residual prints the rows of the tree's L5 comments and strings. --facts
prints the restated facts (L9, a report and never a failure): a #define of source/common/,
source/engine/ or a generic test whose value is one of a model's MODEL_DISTINCT_FACTS_<model>.
--model-folder FOLDER (before the mode, repeated as needed): a model folder outside source/models, make
second_model's stub below tests/check_cases/, read as source/models/<its name>/: its files are the tree's under that
name and its module.mk that model's. tests/check_cases/ is never read otherwise. Each problem is a line on standard
error; the count goes to standard output; the exit status is 1 when there is one.

Check tool: not part of the engine.
"""
import io
import os
import re
import sys
import tokenize

ROOTS = ("source", "tests", "tools", "generated")
SKIPPED = "tests/check_cases/"
C_FAMILY = (".c", ".h", ".cu", ".cuh", ".inc")
C_TOKENS = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|[A-Za-z_][A-Za-z0-9_]*|\S',
                      re.S)
INCLUDE_PATH = re.compile(r'^(\s*#\s*include\s+)"[^"]*"', re.M)
QUALIFIERS = ("head", "expert")
COMMON_ALLOWED = "tools/check/model_words_allowed.txt"
BASELINE = "tools/check/model_words_baseline.txt"  # debt D-l5
HELD_KINDS = ("comment", "string")
EXIT_STATUS_USAGE = 2
CHECK_ARGUMENTS = 1
FACTS_ARGUMENTS = 2
MOST_SHOWN = 120
ARTICLES = {"identifier": "an", "string": "a", "comment": "a"}


# --model-folder: a tree path of a model folder outside source/models -> its file on disk (relative to the root)
DISK_PATHS = {}


def disk(root, path):
    return os.path.join(root, DISK_PATHS.get(path, path))


def read(path):
    with open(path, encoding = "utf8", errors = "surrogateescape") as handle:
        return handle.read()


def tree_files(root, model_folders):
    found = []
    for top in ROOTS:
        for directory, folders, names in os.walk(os.path.join(root, top)):
            folders.sort()
            found += [path for path in (os.path.relpath(os.path.join(directory, name), root) for name in sorted(names))
                      if not path.startswith(SKIPPED)]
    for folder in model_folders:  # its files under source/models/<its name>/
        named = os.path.join("source", "models", os.path.basename(os.path.normpath(folder)))
        for directory, folders, names in os.walk(os.path.join(root, folder)):
            folders.sort()
            for name in sorted(names):
                on_disk = os.path.relpath(os.path.join(directory, name), root)
                path = os.path.join(named, os.path.relpath(on_disk, os.path.normpath(folder)))
                DISK_PATHS[path] = on_disk
                found.append(path)
    return found


def models_of(root):
    """{model: (prefix, words, patterns, facts)} from each source/models/<model>/module.mk that names a prefix"""
    models = {}
    folder = os.path.join(root, "source", "models")
    named = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
    for model in sorted(set(named) | {path.split("/")[2] for path in DISK_PATHS}):
        path = disk(root, os.path.join("source", "models", model, "module.mk"))
        if not os.path.isfile(path):
            continue
        text = read(path).replace("\\\n", " ")
        value = lambda name: (re.search(rf"^{name}_{model}\s*:?=(.*)$", text, re.M) or [None, ""])[1].split()
        if value("MODEL_PREFIX"):
            models[model] = (value("MODEL_PREFIX")[0], value("MODEL_WORDS"),
                             [re.compile(pattern) for pattern in value("MODEL_TENSOR_PATTERNS")],
                             {int(fact) for fact in value("MODEL_DISTINCT_FACTS")})
    return models


def allowed_of(root, models):
    rows = []
    for path in [COMMON_ALLOWED] + [f"tools/models/{model}/check/model_words_allowed.txt" for model in models]:
        if os.path.isfile(os.path.join(root, path)):
            for line in read(os.path.join(root, path)).split("\n"):
                fields = line.split(None, 2)
                if len(fields) == 3 and not line.startswith("#"):
                    rows.append((fields[0], fields[1]))
    return rows


def baseline_of(root):
    """debt D-l5's held tokens: {(path, kind, text): rows}; none for a tree without the file (the lints' cases)"""
    held = {}
    if os.path.isfile(os.path.join(root, BASELINE)):
        for row in read(os.path.join(root, BASELINE)).split("\n"):
            fields = tuple(row.split("\t", 2))
            if len(fields) == 3 and not row.startswith("#"):
                held[fields] = held.get(fields, 0) + 1
    return held


def tokens_of(root, path):
    """(kind, text, line) of a C, CUDA or Python file: identifier, string, comment (other tokens left out)"""
    text = read(disk(root, path))
    if path.endswith(C_FAMILY):
        text, line, position = INCLUDE_PATH.sub(lambda match: match[1] + '""', text), 1, 0
        for match in C_TOKENS.finditer(text):
            line += text.count("\n", position, match.start())
            position, token = match.start(), match[0]
            kind = "comment" if token.startswith(("//", "/*")) else "string" if token[0] in "\"'" else \
                "identifier" if re.match(r"[A-Za-z_]", token) else None
            if kind:
                yield kind, token, line
    elif path.endswith(".py"):
        try:
            for token in tokenize.generate_tokens(io.StringIO(text).readline):
                kind = {tokenize.NAME: "identifier", tokenize.STRING: "string", tokenize.COMMENT: "comment"}.get(
                    token.type)
                if kind:
                    yield kind, token.string, token.start[0]
        except (tokenize.TokenError, IndentationError, SyntaxError):
            yield "string", "", 0


def declared_names(text):
    """(kind, name, line) a header declares at file scope (comments and literals blanked, braces counted)"""
    blanked = C_TOKENS.sub(lambda match: re.sub(r"[^\n]", " ", match[0]) if match[0].startswith(("//", "/*", '"', "'"))
                           else match[0], text)
    line_of = lambda offset: blanked.count("\n", 0, offset) + 1
    undefined = set(re.findall(r"^\s*#\s*undef\s+([A-Za-z_]\w*)", blanked, re.M))  # its own, for its lines alone
    found = [("macro", match[1], line_of(match.start())) for match in
             re.finditer(r"^\s*#\s*define\s+([A-Za-z_]\w*)", blanked, re.M) if match[1] not in undefined]
    for match in re.finditer(r"\benum\b\s*([A-Za-z_]\w*)?\s*\{([^}]*)\}", blanked):
        found += [("tag", match[1], line_of(match.start()))] if match[1] else []
        found += [("enumerator", names[-1], line_of(match.start())) for names in  # a list macro's expansion before it
                  (re.findall(r"[A-Za-z_]\w*", item.split("=")[0]) for item in match[2].split(",")) if names]
    found += [("tag", match[2], line_of(match.start())) for match in
              re.finditer(r"\b(struct|union)\s+([A-Za-z_]\w*)\s*\{", blanked)]
    depth, statement, start = 0, "", 0
    for offset, character in enumerate(blanked):
        depth += character == "{"
        depth -= character == "}"
        if depth or character in "{}":
            continue
        if character != ";":
            if not statement.strip():
                start = offset
            statement = "" if character == "\n" and statement.strip().startswith("#") and not \
                statement.endswith("\\") else statement + character  # a continued #define is one line
            continue
        flat, statement = re.sub(r"\s+", " ", statement).strip(), ""
        if not flat or flat.startswith("#") or "static" in flat.split():
            continue
        typedef = re.match(r"typedef\b.*?\b([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?$", flat)
        call = re.match(r"(?:extern\s+)?[^()=]*?\b([A-Za-z_]\w*)\s*\(", flat)
        variable = re.match(r"extern\s+[^()=]*?\b([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?$", flat)
        if typedef:
            found.append(("typedef", typedef[1], line_of(start)))
        elif call and (call[1].isupper() or call[1] in ("static_assert", "_Static_assert")):
            continue  # a macro invoked at file scope (an assert, RECORD_HOLDS) declares nothing
        elif call and (not flat.startswith(("struct ", "enum ", "union ")) or
                       re.match(r"(?:struct|enum|union)\s+\w+\s+\**\s*\w+\s*\(", flat)):
            found.append(("declaration", call[1], line_of(start)))
        elif variable:
            found.append(("declaration", variable[1], line_of(start)))
    return found


def model_of(path, models):
    return next((model for model in models for top in ROOTS if path.startswith(f"{top}/models/{model}/")), None)


def problems_of(root, files, models, allowed, held):
    """the problems, with held (baseline_of) counted down, and the rows of the L5 comments and strings (--residual)"""
    problems, residual = [], []
    is_allowed = lambda path, token: any(path == where and text in token for where, text in allowed)
    for path in files:
        if not path.endswith(C_FAMILY + (".py",)):
            continue
        own = model_of(path, models)
        for kind, token, line in tokens_of(root, path):
            shown = re.sub(r"\s+", " ", token)[:MOST_SHOWN]
            parts = [part.lower() for part in re.split(r"_+", token) if part] if kind == "identifier" else []
            if any(part == "offload" and (index == 0 or parts[index - 1] not in QUALIFIERS)
                   for index, part in enumerate(parts)) and not is_allowed(path, token):
                problems.append(f"{path}:{line}: D7: the identifier {token}: offload names the head or the expert one")
            hits = []
            for model, (_, words, patterns, _) in models.items():
                if model == own or is_allowed(path, token):
                    continue
                lowered = token.lower()
                for word in words:
                    if re.search(rf"(?<![a-z0-9]){re.escape(word.lower())}", lowered):
                        hits.append(f"{path}:{line}: L5: {model}'s word {word} in {ARTICLES[kind]} {kind}: {shown}")
                if kind == "string" and any(pattern.search(token) for pattern in patterns):
                    hits.append(f"{path}:{line}: L5: {model}'s tensor name pattern in a string: {shown}")
            key = (path, kind, re.sub(r"\s+", " ", token))
            if hits and kind in HELD_KINDS:
                residual.append("\t".join(key))
            if hits and kind in HELD_KINDS and held.get(key, 0) > 0:
                held[key] -= 1
            else:
                problems += hits
    for path in files:
        model = model_of(path, models)
        if model and path.endswith((".h", ".cuh")) and path.startswith(("source/", "tests/")):
            prefix = models[model][0].lower()
            problems += [f"{path}:{line}: L6: the {kind} {name} lacks {model}'s prefix {models[model][0]}"
                         for kind, name, line in declared_names(read(disk(root, path)))
                         if not name.lower().startswith(prefix)]
    problems += [f"{BASELINE}: L5: debt D-l5's row of {path} ({ARTICLES.get(kind, 'a')} {kind}) matches no token now "
                 f"(remove it): {text[:MOST_SHOWN]}"
                 for (path, kind, text), rows in sorted(held.items()) for _ in range(rows)]
    return problems, residual


def facts_of(root, files, models):
    lines = []
    for path in files:
        generic_test = path.startswith("tests/") and model_of(path, models) is None
        if not (path.startswith(("source/common/", "source/engine/")) or generic_test) or not path.endswith(C_FAMILY):
            continue
        text = read(disk(root, path))
        for match in re.finditer(r"^\s*#\s*define\s+(\w+)\s+\(?\s*([0-9][0-9a-fA-FxX]*)[uUlL]*\s*\)?\s*(?:/[*/].*)?$",
                                 text, re.M):
            value = int(match[2], 0)
            lines += [f"{path}:{text.count(chr(10), 0, match.start()) + 1}: L9: {match[1]} is {value}, one of "
                      f"{model}'s facts" for model, (_, _, _, facts) in models.items() if value in facts]
    return lines


def main():
    arguments, model_folders = sys.argv[1:], []
    while arguments[:1] == ["--model-folder"] and len(arguments) > 1:
        model_folders.append(arguments[1])
        arguments = arguments[2:]
    facts, residual = arguments[:1] == ["--facts"], arguments[:1] == ["--residual"]
    root = arguments[1] if (facts or residual) and len(arguments) == FACTS_ARGUMENTS else \
        arguments[0] if len(arguments) == CHECK_ARGUMENTS and not facts and not residual else None
    if root is None or not os.path.isdir(root) or \
            not all(os.path.isdir(os.path.join(root, folder)) for folder in model_folders):
        print(__doc__, file = sys.stderr)
        return EXIT_STATUS_USAGE
    files = tree_files(root, model_folders)
    models = models_of(root)
    if facts:
        lines = facts_of(root, files, models)
        print("\n".join(lines + [f"restated facts (a report): {len(lines)}"]))
        return 0
    held = baseline_of(root)
    rows = sum(held.values())
    problems, rows_found = problems_of(root, files, models, allowed_of(root, models), held)
    if residual:
        print("\n".join(rows_found))
        return 0
    for problem in problems:
        print(problem, file = sys.stderr)
    print(f"model words: {len(files)} files, models {', '.join(models) or 'none'}; {len(problems)} problems; debt "
          f"D-l5 holds {rows - sum(held.values())} of its {rows} rows")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
