<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Development

The engine is C11 host code and C-like CUDA. `source/` holds it in module
folders, each with its headers beside its sources and a `module.mk`: `common/`
(what everything shares), `engine/` (every model-independent component: formats,
backend, program ABI, kernel library, storage, Engram, input, runtime, server,
command line) and `models/` (the model contract, the registry and one folder per
model architecture). `tests/` mirrors it with the native tests (`support/` for
what every test links), and `generated/` holds pinned generated inputs. [STYLE.md](STYLE.md) and the root `.clang-format`
define formatting. Build artifacts are written under `build/`.

## Build and host checks

Use the Linux toolchain in [BUILD.md](../BUILD.md):

```sh
make -j32 release
make host_tests
make -j32 header_check
```

Optional debug, thread-sanitizer and profiling variants use the same sources:

```sh
make -j32 debug thread profile
make host_tests TEST_BUILD=debug
make host_tests TEST_BUILD=thread
make host_tests TEST_BUILD=profile
```

The converters drive the encoders' shared libraries (`tools/convert/*.cu` with their CPU
references) through ctypes. For example, the [EXL3 tile quantizer](models/deepseek_v41_flash/MODEL_DATA.md#encoding-an-exl3-map-of-your-own)
uses `build/encoders/libexl3_encode.so`. The [FITQ 2.0 folders](models/deepseek_v41_flash/MODEL_DATA.md#a-fitq-20-folder)
are served as downloaded.

```sh
make -j3 encoders
```

Their CPU references have host tests in `tests/tools/convert/`, run with the
engine's in the four builds: each compares the outputs of fixed inputs with the
SHA-256 digests of `tools/convert/fixtures/<encoder>.txt`. After a deliberate
change of a reference's outputs, write the fixtures again on x86-64:

```sh
make -j32 encoder_fixtures   # each reference test of the release build with --write
```

Their card tests (`tests/tools/convert/<encoder>_card_test.c`) hold each card
search to its CPU reference bit for bit on every card the process sees, knob
settings and refusals included; `make card_tests` runs them with the others.

`make card_tests` goes on behind a failure and ends with one line: how many runs
passed, how many compared nothing and how many failed, with the names of the last
two. The replays of official captures compare nothing unless they are given a
capture folder; such a run exits with 77.

Before a release, `make card_tests CARD_TEST_BUILD_TYPES=release` runs on the source
that is released, and its last line goes into [VALIDATION.md](VALIDATION.md). `make
check` runs no card test, so nothing else shows one that broke.

These optional commands are separate from a release-only verification. Native
host tests exclude GPU card tests. GPU tests and measurement probes require
explicitly reserved devices and the operator's own execution guard; they do not
run as part of the source build.

`python3 tools/serving/session_isolation_check.py --port N` is a client of a running
keyless server. It checks that sessions stay apart: users behind one shared prompt
head, tails around the sizes prompts are kept by, requests dropped midway, edge
prompts, 16 and 17 images, and a word-for-word copy out of a long document. A wrong
answer ends it with exit 1; `--parts` picks the parts, `--help` describes them.
With `--same_texts` a request must also get the text it got alone, whatever runs
beside it and whatever was kept of it: `--parts=usadlc --same_texts` on PP5 at its
defaults. On a tensor-parallel split a text may follow the steps its prompt was read
in and the draft ([USAGE.md](USAGE.md#knob-prefix_reuse)); without the option the
tool counts such texts.

## Regenerate pinned inputs

Python 3 is needed only for explicit development/data operations:

```sh
make regenerate_axes
make regenerate_help
make regenerate_vision
make check_generated
```

The axis and help generators live in `tools/cli/`. Vision generators, fixture
inputs and their source are included. Release compilation consumes pinned
headers and uses the native C kernel embedder, with no Python prerequisite.
See [the tools index](../tools/README.md) for source and optional dependencies.

Additional checks are available through `make python_tests`, `make release_audit`,
`make lint`, `make analysis`, `make layering`, `make no_models`, `make second_model`
and `make self_test` (the layering rules: [STYLE.md](STYLE.md)). Some require NumPy,
PyTorch, clang-tidy or cppcheck. `make check` aggregates these broader checks and must
pass clean: the lints and both analysers report nothing, with no suppression and
no list of accepted findings but the two named debts of [STYLE.md](STYLE.md) (D-L4, D-l5) ([CONTRIBUTING.md](../CONTRIBUTING.md)). Release
builds and native test results have their own measured scope.

The optional `FITQ_VECTORS` setting of `make python_tests` points `tools/convert/fitq_file_test.py`
at the converter's conformance vectors. It is independent of the FITQ 2.0 serving folders.

`make sass_equal SASS_BASE=<another tree's build folder>` compares the machine
code of every kernel module and encoder object with that build's, kernel by
kernel and architecture by architecture (`tools/check/sass_equal.py`): a change
meant to leave the kernels alone proves it.

`make -j3 analysis` runs its three hook combinations side by side. In each,
cppcheck runs `CPPCHECK_JOBS` processes (by default a third of the processors,
plus one) with its own work folder under `build/`, so that its checks across
files still run, and clang-tidy runs `CLANG_TIDY_JOBS` processes (as many by
default), a file each.

Keep generated binaries, object files, models, credentials and local environments
out of Git. Preserve numerical contracts and qualify changes against the relevant
native, generated-code and workload evidence. A parsed option, slot allocation
or source review does not establish model quality or full-context correctness.
