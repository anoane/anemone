<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Build Anemone from source

Anemone builds on Linux x86-64. The recorded toolchain is CUDA 13.5 V13.5.37, GCC 14.2.0 and GNU Make 4.4.1. Install the CUDA toolkit, CUDA driver development
library (`libcuda`), a C/C++ compiler, binutils and Make through the target
system's normal setup. The reference host is AMD Zen 4; `HOST_ARCHITECTURE` in
[Makefile](Makefile) selects that host target (see [below](#processors-other-than-zen-4)). See [README](README.md#target-hardware)
for the EXL3 and original-weight GPU configurations.

## Clean build

Enter a clean checkout or extracted source tree and run:

```sh
env -i PATH=/usr/local/cuda/bin:/usr/bin:/bin make -j32 release
env -i HOME="$(mktemp -d)" PATH=/usr/local/cuda/bin:/usr/bin:/bin make host_tests
env -i PATH=/usr/local/cuda/bin:/usr/bin:/bin make -j32 header_check
sha256sum build/release/anemone
```

### Processors other than Zen 4

The default build is for AMD Zen 4 (`znver4`) and needs AVX-512. For another processor give `HOST_ARCHITECTURE`, a
name that GCC's `-march=` takes, on make's command line or in the environment:

| Processor | Command |
| --- | --- |
| AMD Zen 4 | `make -j32 release` |
| AMD Zen 5 | `make -j32 HOST_ARCHITECTURE=znver5 release` |
| Without AVX-512 (AVX2, FMA and BMI2 needed) | `make -j32 HOST_ARCHITECTURE=x86-64-v3 release` |
| The machine that builds | `make -j32 HOST_ARCHITECTURE=native release` |

`HOST_ARCHITECTURE=x86-64-v3 make -j32 release` does the same through the environment, and `CC=gcc-14` names a compiler
in either way. `CUDA_DIRECTORY` (default `/usr/local/cuda`) names the CUDA toolkit in the same two ways. An empty value
counts as none.

A build folder remembers its compiler, the processor and every instruction set the compiler takes it to have, and
`TEST_DEFINES`. When one of them changes, `make` compiles the C files of the program and its tests again, so objects of
two processors never meet in one program; no `make clean` is needed. `native` is remembered by what it stands for, so a folder copied to another
machine is built again there. The GPU code is the same for every processor and is kept. For another CUDA toolkit run
`make clean`. A name that the compiler does not know is refused before any C file is compiled.

The program checks the processor before anything else. On one that lacks an instruction set of its build it names the
processor it was built for, each missing set and the command for a build that fits, and ends with status 1.
`anemone --version` prints the processor and the compiler of the build. Only `znver4` was used for the measurements.

The release executable is `build/release/anemone`. The v0.0.24-beta reference
executable SHA256 (source `fe8e9206f5d3b58bda692c53bb77fd1d52c7cb9c`) with the
recorded toolchain and flags is:

```text
be38aacd00067341c73c6b437d3ef022b76929eef7100783f1c76de3572f066a
```

Compilation and native host/header checks need no weights or GPU context.
Release compilation uses native C/CUDA helpers and pinned inputs, with no Python,
Git checkout, package download or code-generation overlay prerequisite. It
compiles 162 CUDA modules for the selected class-80/class-120 targets; host tests
run 255 programs excluding `_card_test`, and header checks cover 1,218 compilations.
The command above gives `make host_tests` an empty `HOME`, so that no test reads
or writes the operator's own. The suite also passes without one: `anemone
autotune` names a missing default profile (no `XDG_CONFIG_HOME` or `HOME`) and its
own option refusals first, where v0.0.3-alpha printed the usage alone and a case of
`replica_prepare_test` failed under `env -i`.
The SHA256 of the `v0.0.28.1-beta` executable is in [VALIDATION.md](docs/VALIDATION.md).
The `v0.0.24-beta` tag marks the published source snapshot. Its build inputs are
those of the release source named above, which is not in the
published repository; [VALIDATION.md](docs/VALIDATION.md) gives the scope. Since that source the published
tree changes nine documents alone (one is the list of the server profiles' commands),
and its `make release` gives the same SHA256.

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
| `make encoders` | The encoders' shared libraries, including `build/encoders/libexl3_encode.so` (sm_80 and sm_120), for the model converters; optional. |
| `make encoder_fixtures` | Rewrite the encoders' CPU-reference fixtures after a deliberate change of their outputs (x86-64). |
| `make clean` | Remove generated build output. |

The full development sources, generators, numeric fixtures and Python checks are
included in both the public checkout and source archive. They are described in
[DEVELOPMENT.md](docs/DEVELOPMENT.md) and [the tools index](tools/README.md).
Optional checks have their own dependencies. `make check` runs lint, header_check,
analysis, layering, no_models, second_model, guests_empty, the host suites in all
four builds, python_tests, release_audit and
self_test, and must pass clean. For v0.0.24-beta all of it ran on the reference machine at the release source: the
host suites (252 programs in each of the four builds), the python tests, the lints, the header
compilations, cppcheck and clang-tidy (0 findings), the second model and the module audit.
All 1,008 runs of the host programs passed the first time.

`make -j3 encoders` builds the encoders' card searches with their CPU references.
The release build and the two [FITQ 2.0 downloads](docs/models/deepseek_v41_flash/MODEL_DATA.md#a-fitq-20-folder)
need no encoder. The [EXL3 encoder](docs/models/deepseek_v41_flash/MODEL_DATA.md#encoding-an-exl3-map-of-your-own)
loads `build/encoders/libexl3_encode.so`. The encoders' host tests
run with the engine's in the four builds, and their card tests with `make card_tests`
([DEVELOPMENT.md](docs/DEVELOPMENT.md)).

Models and tokenizer preparation are separate CPU operations documented in
[MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md). Starting inference, deploying services
and HTTP requests are described in [INSTALL.md](INSTALL.md) and require prepared
model data. They are not part of a source-only build verification.
