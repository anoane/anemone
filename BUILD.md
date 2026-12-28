<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Build Anemone from source

Anemone builds on Linux x86-64. The recorded toolchain is CUDA 13.5 V13.5.37, GCC 14.2.0 and GNU Make 4.4.1. Install the CUDA toolkit, CUDA driver development
library (`libcuda`), a C/C++ compiler, binutils and Make through the target
system's normal setup. The reference host is AMD Zen 4; `HOST_ARCHITECTURE` in
[Makefile](Makefile) selects that host target. See [README](README.md#target-hardware)
for the EXL3 and original-weight GPU configurations.

## Clean build

Enter a clean checkout or extracted source tree and run:

```sh
env -i PATH=/usr/local/cuda/bin:/usr/bin:/bin make -j32 release
env -i HOME="$(mktemp -d)" PATH=/usr/local/cuda/bin:/usr/bin:/bin make host_tests
env -i PATH=/usr/local/cuda/bin:/usr/bin:/bin make -j32 header_check
sha256sum build/release/anemone
```

The release executable is `build/release/anemone`. The v0.0.21-beta reference
executable SHA256 (source `88897f013605f14318bef3bfb3e0b3e9d75f720a`) with the
recorded toolchain and flags is:

```text
6f8ff656d5e8d3cb288d657e2f0b6fe52b68e243005da7015aa533d2ba385959
```

Compilation and native host/header checks need no weights or GPU context.
Release compilation uses native C/CUDA helpers and pinned inputs, with no Python,
Git checkout, package download or code-generation overlay prerequisite. It
compiles 153 CUDA modules for the selected class-80/class-120 targets; host tests
run 246 programs excluding `_card_test`, and header checks cover 1,173 compilations.
The command above gives `make host_tests` an empty `HOME`, so that no test reads
or writes the operator's own. The suite also passes without one: `anemone
autotune` names a missing default profile (no `XDG_CONFIG_HOME` or `HOME`) and its
own option refusals first, where v0.0.3-alpha printed the usage alone and a case of
`replica_prepare_test` failed under `env -i`.
The `v0.0.21-beta` tag marks the published source snapshot. Its build inputs are
those of the release source named above, which is not in the
published repository; [VALIDATION.md](docs/VALIDATION.md) gives the scope. Since that source the published
tree changes documentation, two tests and the list of traps that `make release_audit` asks for, and its
`make release` gives the same SHA256.

`CUDA_DIRECTORY` defaults to `/usr/local/cuda`; override it for another installed
toolkit location. The engine links the CUDA driver library and libm. Do not
remove warning/error flags or numerical-order controls to make a build pass.
The current optimized host flags retain `-fno-tree-vectorize` because an earlier
GCC vectorizer changed program-builder behavior; this is a correctness setting.

## Build variants and checks

| Command | Purpose |
| --- | --- |
| `make release` | Optimized executable with optional hooks compiled out. |
| `make debug` | Address/undefined-behavior checking. |
| `make thread` | Thread sanitizer checking. |
| `make profile` | Optimized executable with timing hooks. |
| `make host_tests TEST_BUILD=release` | Native CPU tests for a selected build. |
| `make header_check` | Header-alone checks under the three hook combinations. |
| `make release_audit` | Host/module instrumentation audits; optional Python/binutils checks. |
| `make check_generated` | Explicit CLI/vision regeneration consistency. |
| `make encoders` | The encoders' shared libraries, `build/encoders/lib{fitq_trellis_cuda,exl3_encode,a4nx_encode}.so` (sm_80 and sm_120), for the model converters; optional. |
| `make encoder_fixtures` | Rewrite the encoders' CPU-reference fixtures after a deliberate change of their outputs (x86-64). |
| `make clean` | Remove generated build output. |

The full development sources, generators, numeric fixtures and Python checks are
included in both the public checkout and source archive. They are described in
[DEVELOPMENT.md](docs/DEVELOPMENT.md) and [the tools index](tools/README.md).
Optional checks have their own dependencies. `make check` runs lint, header_check,
analysis, layering, no_models, second_model, guests_empty, the host suites in all
four builds, python_tests, release_audit and
self_test, and must pass clean. For v0.0.21-beta all of it ran on the reference machine at the release source: the
host suites (246 programs in each of the four builds), the python tests, the lints, the header
compilations, cppcheck and clang-tidy (0 findings), the second model and the module audit. A host test, a python test
and the module audit failed there and were mended in the tests and in the audit's list; [VALIDATION.md](docs/VALIDATION.md)
says what they were and what ran again.

`make -j3 encoders` builds the encoders' card searches with their CPU references.
The release build does not need them; the FITQ converters load `build/encoders/libfitq_trellis_cuda.so`
([MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md)). Their host tests
run with the engine's in the four builds, and their card tests with `make card_tests`
([DEVELOPMENT.md](docs/DEVELOPMENT.md)).

Models and tokenizer preparation are separate CPU operations documented in
[MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md). Starting inference, deploying services
and HTTP requests are described in [INSTALL.md](INSTALL.md) and require prepared
model data. They are not part of a source-only build verification.
