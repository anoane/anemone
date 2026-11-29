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

The release executable is `build/release/anemone`. The v0.0.8-alpha reference
executable SHA256 (source `e4cd84e9e543c936a1ca12bd90fd817664d0bdaa`) with the
recorded toolchain and flags is:

```text
b35b97686d5e4ababf54703688332960c011e0ce08b7b2b0719891617bf9337f
```

Compilation and native host/header checks need no weights or GPU context.
Release compilation uses native C/CUDA helpers and pinned inputs, with no Python,
Git checkout, package download or code-generation overlay prerequisite. It
compiles 122 CUDA modules for the selected class-80/class-120 targets; host tests
run 182 programs excluding `_card_test`, and header checks cover 876 compilations.
The command above gives `make host_tests` an empty `HOME`, so that no test reads
or writes the operator's own. The suite also passes without one: `anemone
autotune` names a missing default profile (no `XDG_CONFIG_HOME` or `HOME`) and its
own option refusals first, where v0.0.3-alpha printed the usage alone and a case of
`replica_prepare_test` failed under `env -i`.
The `v0.0.8-alpha` tag marks the published source snapshot. Its build inputs are
those of the development source `e4cd84e` named above, which is not in the
published repository; [VALIDATION.md](docs/VALIDATION.md) gives the scope.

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
| `make clean` | Remove generated build output. |

The full development sources, generators, numeric fixtures and Python checks are
included in both the public checkout and source archive. They are described in
[DEVELOPMENT.md](docs/DEVELOPMENT.md) and [the tools index](tools/README.md).
Optional checks have their own dependencies. `make check` runs lint, header_check,
analysis, layering, no_models, second_model, guests_empty, the host suites in all
four builds, python_tests, release_audit and
self_test, and must pass clean. For v0.0.8-alpha every part but self_test was run
on the reference machine and passed: the lints and `make analysis` report nothing,
and every host suite passes in release, debug, thread and profile.

Models and tokenizer preparation are separate CPU operations documented in
[MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md). Starting inference, deploying services
and HTTP requests are described in [INSTALL.md](INSTALL.md) and require prepared
model data. They are not part of a source-only build verification.
