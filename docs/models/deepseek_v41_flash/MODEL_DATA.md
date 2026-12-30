<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Model data for Anemone v0.0.24-beta

The release can prepare its model data on a CPU machine from two public,
revision-pinned Hugging Face snapshots. The converters are separate from the
inference binary. No GPU, CUDA toolkit, inference server or Hugging Face token
is needed for this preparation. The EXL3 step uses already quantized public
weights; it does not run a quantizer on the original weights.

[MODEL_FILES.md](MODEL_FILES.md) lists every file, its size and when it is needed, and how to serve the official
snapshot without converting it (`--safetensors_dir`).

After preparing these files, use [SERVER_PROFILES.md](SERVER_PROFILES.md)
for the three complete serving commands and all startup/sampling parameters.

The reference workstation's tokenizer, hybrid index and complete EXL3 map were
reproduced byte for byte on 6 November. The original pack was checked by a
deterministic slice, described below. Full source-file hashes were independently
computed and matched against the public pinned Hugging Face tree metadata.

## Source identities and complete file inventories

| Source | Repository | Revision |
| --- | --- | --- |
| Official FP8/FP4 weights, BF16 embedding/head, vision, DSpark and Engram | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170) | `1bae0e1088993b9b82de08f59de5be5a34e42170` |
| Quantized routed experts | [LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw/tree/0be63c3337efbb2a0061d5b8bb4006fa186d433f) | `0be63c3337efbb2a0061d5b8bb4006fa186d433f` |
| Official weights of checkpoint 1214 (PP5 and TP4_FITQ in v0.0.14-beta) | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe) | `8108c1f477ea07125394e8be834696f6f9b13cfe` |
| Quantized routed experts of checkpoint 1214 (layers 18 to 22 at K2, the others at K3) | [LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw/tree/014871e1a8cb08053af54f803dca48f638f70a8d) | `014871e1a8cb08053af54f803dca48f638f70a8d` |
| FITQ 2.0 folder of checkpoint 1214, 2.60 bpw (PP5_FITQ2 and TP4_FITQ2) | [Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw/tree/7909f6e2e8aa5b920d9f03551bc8bcfdba15b4d1) | `7909f6e2e8aa5b920d9f03551bc8bcfdba15b4d1` |
| FITQ 2.0 folder of checkpoint 1214, 3.25 bpw (PP5_FITQ2 and TP4_FITQ2) | [AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw/tree/41d8f8f3b323a9cb1ddfce66d60d060d0ed57ff9) | `41d8f8f3b323a9cb1ddfce66d60d060d0ed57ff9` |

Checkpoint 1214 has 1017's architecture, file names and tokenizer tables (`tokenizer.bin` a5ce9880…, the same
bytes); its weights and `encoding/encoding.py` (git blob 0aad4176: grounding markers in an assistant's text are
control tokens, which the template follows on both checkpoints) differ. Both revisions ship the encoder's test pairs
`encoding/tests` (10 files, byte-identical), which neither hash list selects: `make_front_end_golden.py` needs them
beside `encoding.py`. On 1214 PP5 and TP4_FITQ are qualified; PP5_FITQ2 and TP4_FITQ2 (R&D) run the FITQ 2.0 folders
named above. TP4_EXL3 runs the EXL3 checkpoint named above (its
map records no quality, so with `--exl3_unrated_map=1`); TP4_PRO would load the 1214 pack (the same two files as PP5) but
has no 1214 gate or measurement; no A4NX checkpoint of 1214 exists. Its checks are [official-1214.sha256](model-data/official-1214.sha256)
(62 files totaling 510,310,748,806 bytes, checked on the reference workstation's download, 14 Dec 2026) and
[outputs-1214.sha256](model-data/outputs-1214.sha256) (`tokenizer.bin`, 1017's bytes, and the 1214 pack: 517,258,440,704
bytes, 1017's count, SHA256 `8271b79e…`; the pack passed `make_pack.py verify`).

The appendix lists every selected source filename, exact byte count and SHA256.
Machine-readable checks are [official.sha256](model-data/official.sha256) and
[exl3.sha256](model-data/exl3.sha256). There are 62 official files totaling
510,310,736,301 bytes and 50 EXL3 files totaling 210,818,726,352 bytes.
The weight shards are `model-00001-of-00048.safetensors` through
`model-00048-of-00048.safetensors`, and `model-00001-of-00043.safetensors`
through `model-00043-of-00043.safetensors`, respectively.

The official tokenizer and `inference/engram.py`, `inference/config.json` and
`tokenizer_config.json` are conversion inputs. Additional inference and encoding
Python sources are pinned for provenance. Anemone does not import the official
GPU inference implementation. The EXL3 metadata, template and non-routed shards
are included in the source inventory even when this map does not consume them.
Do not substitute a different revision or a similarly named 2.9-bpw checkpoint.

The pinned public revisions were checked again anonymously during the current
setup audit: all 62 official and 50 EXL3 selected filenames remain present, and
93 public LFS SHA256 records match the retained source manifests. Bounded HEAD
requests for the official tokenizer, EXL3 index and one weight shard per family
returned HTTP 200. No weight body was downloaded and no token or credential file
was used. The complete source-content hashing evidence below retains its own
recorded reproduction epoch.

## CPU environment and storage budget

The successful reference runs used Linux x86-64; Python 3.12.15 with NumPy
2.5.3, PyTorch 2.14.1, SymPy 1.14.0, tokenizers 0.23.3, transformers 5.19.0
and safetensors 0.8.0. The map producer also ran with Python 3.14.4 and NumPy
2.5.3. Python 3.10 or newer is required by the full original-pack path.
Install a CPU PyTorch wheel; Engram preparation uses CPU operations only.
Pin tokenizers because its Unicode regular-expression tables affect the output.

For example, in a new Python 3.12 virtual environment:

```sh
python3.12 -m venv /mnt/fastdisk/model-data-venv
/mnt/fastdisk/model-data-venv/bin/python -m pip install \
  torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
/mnt/fastdisk/model-data-venv/bin/python -m pip install \
  numpy==2.5.3 sympy==1.14.0 tokenizers==0.23.3 transformers==5.19.0 \
  safetensors==0.8.0 huggingface-hub==2.2.0
```

The measured commands used existing installed environments; this installation
recipe and wheel availability on other operating systems were not tested.
Use a filesystem supporting files larger than 100 GB. Budget at least 1.3 TB
free for the two selected source snapshots plus the 517,258,440,704-byte original
pack, and leave room for the Python environment and download temporary files.
The exact source-plus-output total is about 1.2384 TB (1.1263 TiB).
The map adds only 9,857,696 bytes; it references weight payloads in place.
Checkpoint 1214 needs its snapshot and pack alone: 510,310,748,806 + 517,258,440,704 bytes, about 1.0276 TB
(0.9346 TiB); its pack conversion took 617.7 s on the reference workstation (14 Dec 2026).

Use `JOBS=2` and budget 16 GiB CPU RAM for conversion. This is a conservative
working budget, not a measured minimum or peak. A full conversion's peak depends
on worker count and the largest in-memory extent. The optional copies helper
uses a 24 GiB memory-high / 48 GiB memory-max systemd scope. Runtime Engram RAM
is a separate requirement: about 188.8 GiB before other serving allocations.

## Download and prepare

Run from the repository root. Choose a new directory on a suitably sized data
volume. These commands explicitly use anonymous public downloads and never
print authentication values:

```sh
export MODEL_DATA_ROOT=/mnt/fastdisk/anemone-model-data-v1
export PYTHON=/mnt/fastdisk/model-data-venv/bin/python
test ! -e "$MODEL_DATA_ROOT"
mkdir "$MODEL_DATA_ROOT"
"$PYTHON" - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
root = Path(os.environ['MODEL_DATA_ROOT'])
for family, repository, revision in [
    ('official', 'deepseek-ai/DeepSeek-V4.1-Flash-1017',
     '1bae0e1088993b9b82de08f59de5be5a34e42170'),
    ('exl3', 'LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw',
     '0be63c3337efbb2a0061d5b8bb4006fa186d433f'),
]:
    names = [line.split(None, 1)[1] for line in
             Path(f'docs/models/deepseek_v41_flash/model-data/{family}.sha256').read_text().splitlines()]
    snapshot_download(repository, revision=revision, token=False,
                      local_dir=root / 'sources' / family, allow_patterns=names)
PY
JOBS=2 sh tools/models/deepseek_v41_flash/model_data.sh 1017 \
  "$MODEL_DATA_ROOT/sources/official" "$MODEL_DATA_ROOT/sources/exl3" \
  "$MODEL_DATA_ROOT/data"
```

Checkpoint 1214 (its official snapshot alone, into a folder of its own; the profiles serve it from
`--model_dir=/opt/anemone/data_1214`):

```sh
export MODEL_DATA_ROOT=/mnt/fastdisk/anemone-model-data-1214
export PYTHON=/mnt/fastdisk/model-data-venv/bin/python
test ! -e "$MODEL_DATA_ROOT"
mkdir "$MODEL_DATA_ROOT"
"$PYTHON" - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
names = [line.split(None, 1)[1] for line in
         Path('docs/models/deepseek_v41_flash/model-data/official-1214.sha256').read_text().splitlines()]
snapshot_download('deepseek-ai/DeepSeek-V4.1-Flash-1214', revision='8108c1f477ea07125394e8be834696f6f9b13cfe',
                  token=False, local_dir=Path(os.environ['MODEL_DATA_ROOT']) / 'sources' / 'official',
                  allow_patterns=names)
PY
JOBS=2 sh tools/models/deepseek_v41_flash/model_data.sh 1214 \
  "$MODEL_DATA_ROOT/sources/official" "$MODEL_DATA_ROOT/data"
```

With 1214 it checks `official-1214.sha256`, writes `tokenizer.bin` and `original.anemone`, verifies the pack and
checks `outputs-1214.sha256`; it builds no EXL3 map. A TP4_FITQ map of 1214 is built from a FITQ encode of this pack (see
[FITQ_STATUS.md](results/FITQ_STATUS.md)); `make_virtual_pack.py` refuses a FITQ sidecar whose encode recorded
another pack (the header digest and bytes the encode recorded, in the sidecar's `quantization_config.json`).

`tools/models/deepseek_v41_flash/model_data.sh` (first argument the checkpoint: `1017` or `1214`) checks every
source SHA256, refuses an existing destination,
disables GPU visibility and network use during conversion, and runs the following
existing producer operations. It records final hashes in `data/SHA256SUMS`.
The full wrapper was not executed end to end on the reference workstation:
available NVMe space permitted the original-pack slice instead of a second full pack.

```sh
# All paths below are absolute, stable paths on your data volume.
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PYTHON" tools/convert/front_end_tables.py write "$OFFICIAL/tokenizer.json" "$DATA/tokenizer.bin"
"$PYTHON" tools/convert/make_pack.py convert "$OFFICIAL" "$DATA/original.anemone" --reference "$OFFICIAL" --jobs 2
"$PYTHON" tools/convert/make_pack.py verify "$DATA/original.anemone" --jobs 2
"$PYTHON" tools/models/deepseek_v41_flash/convert/make_hybrid.py "$OFFICIAL" "$EXL3" "$DATA/hybrid"
"$PYTHON" tools/models/deepseek_v41_flash/convert/make_virtual_pack.py --native "$DATA/original.anemone" --hybrid "$DATA/hybrid" --exl3-config "$EXL3/quantization_config.json" --quality-established "LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw @ 0be63c33, TP4_EXL3's default map: qualified by the release gates' TP4_EXL3 identity checks (RELEASE_NOTES.md) and its golden metrics (docs/results/GOLDEN_METRICS.md)" --output "$DATA/model.exl3map"
```

For these individual commands, set `OFFICIAL`, `EXL3` and `DATA` to your selected
source and output directories. `DATA` must exist and its named outputs must not.
`make_pack.py` imports `kernel_layouts.py`, `front_end_tables.py` and
`engram_tables.py` from its own directory. It reads every safetensors file in
sorted filename order, derives tokenizer and Engram constants, lays out native
FP8/FP4 matrices, writes aligned extents and seals the pack index/header.
Do not use `--without-tables` for the release runtime.

`make_pack_copies.sh` is the existing optional alternative for converting and
copying the original pack across data drives. For example:

```sh
PYTHON="$PYTHON" JOBS=2 bash tools/convert/make_pack_copies.sh \
  "$OFFICIAL" original.anemone /mnt/drive-a/anemone /mnt/drive-b/anemone
```

That helper needs Linux systemd/sudo for its memory scope and verifies each
copy with `make_pack.py verify`. It is unnecessary for a single pack; it was
not run for this reproduction. `w4a16_pack_scan.py` is an optional analysis
tool requiring the full development checkout; it and its golden-analysis
dependencies are excluded from the release archive. It is not a producer
required by serve/generate.

## What the EXL3 map represents

The existing producer was found in the reference workstation's
`rnd/exl3_engine_v1/scripts/make_virtual_pack.py`; its index helper was
`rnd/curtis/make_hybrid.py`. The release copies accept explicit paths. The map
producer's tensor selection, layout and digest calculation are unchanged.
The unmodified reference map producer SHA256 is
`a45877f17b3539d322af74843c06c2ff46a98c789e13b863cb9e9c9d63308b41`;
the reference hybrid helper SHA256 is
`436c6e0b24ffc027cf60aee0ab182f73dfa5e06a82024966d7e202d62f06f1e6`.
The helper omits the old vLLM-only quantization-sidecar link; Anemone never
reads that sidecar. The six original `tools/convert/*` files retain the conversion
logic from engine main `a0ac3c64aa981efb3f8c020ec1a27cb1bee9f925`. The current
copies add SPDX declarations; their current file identities are listed below.
The pre-declaration source bytes remain preserved by the `snapshot-2026-11-06-v2` tag.

The hybrid index selects official non-routed tensors and LibertAI routed
experts for layers 0–39, preserving JSON insertion order and formatting.
Its 188,245 entries name 88 shard filenames; the index is 14,048,487 bytes. Its SHA256 is
`fa24746ffa8be36473aca6c99b432f3b0230f17237f0873f2db9be598d324e81`.
This generated index is not either upstream checkpoint index.

The map changes 46,080 routed matrices in 15,360 expert extents. Layers 18–22
use K2; layers 0–17 and 23–39 use K3. It validates the `0x83DCD12D` codebook,
tensor shapes and finite FP16 Hadamard vectors, then recomputes all expert
extent digests. It preserves the original pack's 434 non-routed extents,
including its BF16 head, original draft weights, vision and Engram.
The virtual pack is 424,522,379,264 bytes with 138,675 mapped segments.

A checkpoint is admitted by validation, not by its index's identity. Every routed
expert must match the model's `config.json` (the hybrid's own, or `--config`; its
`text_config` when present):
- each matrix's (outputs, inputs) against `hidden_size` and `moe_intermediate_size`;
- `num_hidden_layers` layers of `n_routed_experts` experts, each with the same three
  matrices, two of them (intermediate, hidden).
Each matrix must also have its dtypes, a trellis width (K2, K2.5, K3 or K4) equal to
`quantization_config.json`'s `bits_per_weight`, and the mul1 codebook.
`--exl3-config` is required. The two hybrid indexes built so far keep their
provenance as data. Another checkpoint's provenance is given with `--exl3-source
"repository @ revision"`.

Beside the map, `model.exl3map.descriptor.json` records:
- the map's sha256, logical size and pack header digests;
- the `config.json`, index and `quantization_config.json` sha256;
- the codebook and the expert geometry;
- the width of every (layer, matrix kind), with a summary by width;
- `front_end.tables`' sha256, when `--front-end-tables` names it;
- the quality status, one of three:
  - `recorded`: `--quality-record` names the NLL/PPL capture that covers the map, and its sha256 is kept;
  - `established`: `--quality-established` names the qualification that established it, by its records;
  - `none`: neither was given. Such a map is for explicit opt-in only.

`tools/models/deepseek_v41_flash/model_data.sh` writes `established`, with the reference the map command above gives: it accepts only the EXL3
shards that `docs/models/deepseek_v41_flash/model-data/exl3.sha256` pins, the LibertAI 2.9 bpw checkpoint of TP4_EXL3's default map, and
the engine lists that map's pack as established (below). A map made by v0.0.3-alpha's `tools/models/deepseek_v41_flash/model_data.sh` has a
`none` descriptor; the [release notes](../../../RELEASE_NOTES.md#upgrade-from-v003-alpha) give the command that
rewrites it.

The descriptor leaves the map's bytes unchanged. The engine reads it once at startup, when the pack holds EXL3
matrices: beside the map's real file (`<real path>.descriptor.json`, the map's links followed), after the pack opens
and before anything loads. It refuses a descriptor that disagrees, with one line naming the field:
- the format version (1) and exactly the members above, those that bind each of its type;
- the open pack's size and header digest;
- `architecture.model_type` (`deepseek_v41`), the mul1 codebook and the expert geometry;
- each (layer, matrix kind)'s width counts, against the pack's own records, and the summary;
- `front_end.tables`' sha256, when the descriptor names it and the command reads the tables.

`none` is served only with `--exl3_unrated_map=1` (no quality claim) and refused otherwise, naming the map;
`established` and `recorded` serve by default, and a recorded capture's sha256 is checked against its file. Startup
prints the descriptor's path and sha256, the quantiser's source, the widths and the quality. With no descriptor beside
the map (or no room for one: a map name over 239 bytes leaves its descriptor's name over the file system's 255), what
the open pack carries decides: a pack whose header digest and size the model lists as established
(`DS41F_1017_ESTABLISHED_EXL3_PACKS` in `source/models/deepseek_v41_flash/checkpoints/ds41f_checkpoint_1017.h`: TP4_EXL3's 2.9 bpw map, digest 17897322250946657769,
424522379264 bytes) is served by default, any other only with `--exl3_unrated_map=1`, and refused otherwise, naming
its digest; startup says which.

An A4NX map (opt-in: GPU split TP4_A4NX, lossy against the 2.9 bpw map). The producer also admits an EXL3 checkpoint whose routed experts use the
A4NX codebook (their marker tensors `<key>.a4nx`, or `<key>.q4nx` before its rename; widths K2, K2.5 and K3), such as
[codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw](https://huggingface.co/codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw/tree/2aaf191ccb6078319ed41c1bc85ed1b2e6f2c093)
(K2.5 on layers 0-6 and 36-39, K2 on 7-35): `make_hybrid.py` takes its routed experts as it takes LibertAI's, and
`make_virtual_pack.py --exl3-source "codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw @ 2aaf191c"` writes them as
matrices of weight format 6 (`WEIGHT_FORMAT_EXL3_A4NX`: EXL3's bytes, four integer weights a trellis state; its
decode in `source/engine/formats/weights/exl3_storage.h`), refusing a Q4N marker (the 16-bit-state variant), an A4NX
matrix at K4 and two codebooks in one layer and kind. Its descriptor is `format_version` 2, which adds `codebooks`: a
codebook word (`mul1` or `a4nx`) for each layer and matrix kind, which the engine holds against the pack's own
records. On TP4_EXL3 a map that holds A4NX matrices serves only with `--exl3_unrated_map=1`, whatever quality its
descriptor names. `--placement=tp4_a4nx` is the map's own opt-in, with no `--exl3_unrated_map`: GPU split TP4_A4NX
serves A4NX maps alone, its golden metrics recorded (the 435-case corpus at 6 rows, FP16 operands: top-1 93.89 %, PPL 1.0996x of
exact; [USAGE.md section 3.4](../../USAGE.md#34-weight-family-and-model-folder)). Maps of mul1 matrices keep
`format_version` 1, read as before.

To make the A4NX map beside the original pack, set `A4NX` to a download of that checkpoint at revision 2aaf191c (its
`quantization_config.json` among its files; this release pins no sha256 list of its shards) and `OFFICIAL`, `DATA`
and `PYTHON` as above. `a4nx.exl3map` is the name `--model_dir` reads for TP4_A4NX:

```sh
"$PYTHON" tools/models/deepseek_v41_flash/convert/make_hybrid.py "$OFFICIAL" "$A4NX" "$DATA/hybrid_a4nx"
"$PYTHON" tools/models/deepseek_v41_flash/convert/make_virtual_pack.py --native "$DATA/original.anemone" --hybrid "$DATA/hybrid_a4nx" --exl3-config "$A4NX/quantization_config.json" --exl3-source "codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw @ 2aaf191c" --output "$DATA/a4nx.exl3map"
```

Its descriptor's quality is `none` (neither `--quality-record` nor `--quality-established`): `--placement=tp4_a4nx`
serves it as the map's opt-in, and TP4_EXL3 only with `--exl3_unrated_map=1`.

### A FITQ 2.0 folder

A FITQ 2.0 folder (R&D, opt-in: GPU splits PP5_FITQ2, PP4_FITQ2 and TP4_FITQ2) needs no conversion and no map: the
engine reads `fitq_manifest.json` and the shards as they were downloaded, and checks each shard it needs against the
manifest's SHA-256 at the first start. The original pack, or the original folder with `--safetensors_dir`, gives
everything else.
Of the 2.60 bpw folder the engine needs neither the draft's shards (45 to 51) nor the packed n-gram tables (53 and 54):
without them it is 181 GB.

```python
from huggingface_hub import snapshot_download
snapshot_download('Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw', revision='7909f6e2e8aa5b920d9f03551bc8bcfdba15b4d1',
                  local_dir='/absolute/data_1214/fitq2', token=False,
                  ignore_patterns=[f'model-{n:05d}-of-00054.safetensors' for n in (45, 46, 47, 48, 49, 50, 51, 53, 54)])
```

Of the 3.25 bpw folder it needs the manifest and shards 4 to 55, 219.2 GB of 648.4; shards 1 to 3 (7.1 GB: embedding,
attention, shared experts, head) are read with `--fitq2_dense` alone. Its n-gram tables hold the original's values, so
there is no reason to fetch them:

```python
from huggingface_hub import snapshot_download
snapshot_download('AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw', revision='41d8f8f3b323a9cb1ddfce66d60d060d0ed57ff9',
                  local_dir='/absolute/data_1214/fitq2_325', token=False,
                  allow_patterns=['fitq_manifest.json', *(f'model-{n:05d}-of-00065.safetensors' for n in range(1, 56))])
```

`fitq2` beside `original.anemone` is the name `--model_dir` reads; any other place goes into `--fitq2_dir`
([USAGE.md](../../USAGE.md)). v0.0.22-beta took the pack on these splits from the last two arguments alone.

### A FITQ 1.0 map

A FITQ map (R&D, opt-in: GPU split TP4_FITQ, never a release default). FITQ 1.0 is read and written in tree from its
specification ([FORMAT.md of github.com/Morrowmake/fitq @ ab9047bd](https://github.com/Morrowmake/fitq/blob/ab9047bd0d7e08dc67aaf22bc1521372d42b0604/FORMAT.md),
CC-BY-4.0; its conformance vectors in `tests/engine/formats/fitq/fitq_codes_test.c`). Anemone's FITQ model of this model is published,
[anoane/DeepSeek-V4.1-Flash-1017-fitq-hybrid-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1017-fitq-hybrid-3.0bpw):
the routed experts of 34 of the 40 MoE layers in FITQ 1.0 codes, in Anemone's EXL3 layout, whose model card gives the commands
that make its map (`make_hybrid.py`, then `make_virtual_pack.py --original-layers 9,24-26,28,29`). To encode a map in tree,
`tools/models/deepseek_v41_flash/convert/fitq_encode.py` encodes the original pack's routed experts on the cards (code type t3, t2 on layers
18-22 as the 2.9 bpw map's K2 layers, a beam of 16 windows a step; resumable after `--budget-seconds`; about 80 minutes
on the reference machine's five cards). `fitq_file.py check --payload` checks the file's hashes, `fitq_sidecar.py`
writes its records as an EXL3-layout checkpoint of the routed experts (tiles in the kernels' order, `suh` and `svh`
from the sign bits, FP32 row scales `unit x s_row` after `svh`), and `make_hybrid.py` and `make_virtual_pack.py` make
the map: matrices of weight format 7 (`WEIGHT_FORMAT_EXL3_FITQ`, `source/engine/formats/weights/exl3_storage.h`;
the host decoder `source/engine/formats/fitq/fitq_codes.h`), codebook word `fitq`. Its descriptor's quality is
`none`: `--placement=tp4_fitq` serves it with the tensor-core MoE (`--exl3_tc_moe=1`, the split's default; the other
expert paths refuse a FITQ layer), I8X2 decode operands and relaxed numerics; TP4_EXL3 only with
`--exl3_unrated_map=1 --exl3_tc_moe=1`, and TP4_A4NX not at all. `fitq.exl3map` is the name `--model_dir` reads for
TP4_FITQ:

```sh
make -j3 encoders
"$PYTHON" tools/models/deepseek_v41_flash/convert/fitq_encode.py --pack "$DATA/original.anemone" --out "$DATA/fitq_t3.fitq" --narrow 18-22 --keep 16 --devices 0,1,2,3,4 --library build/encoders/libfitq_trellis_cuda.so
"$PYTHON" tools/convert/fitq_file.py check --payload "$DATA/fitq_t3.fitq"
"$PYTHON" tools/models/deepseek_v41_flash/convert/fitq_sidecar.py --fitq "$DATA/fitq_t3.fitq" --out "$DATA/sidecar_fitq"
"$PYTHON" tools/models/deepseek_v41_flash/convert/make_hybrid.py "$OFFICIAL" "$DATA/sidecar_fitq" "$DATA/hybrid_fitq"
"$PYTHON" tools/models/deepseek_v41_flash/convert/make_virtual_pack.py --native "$DATA/original.anemone" --hybrid "$DATA/hybrid_fitq" --exl3-config "$DATA/sidecar_fitq/quantization_config.json" --exl3-source "anemone tools/models/deepseek_v41_flash/convert/fitq_encode.py (FITQ 1.0: t3, t2 on layers 18-22, keep 16)" --output "$DATA/fitq.exl3map"
```

A FITQ map of per-(layer, kind) widths. `fitq_encode.py --plan` gives each layer's `gate_up` record (w1 and w3) and
`down` record (w2) a code of their own and encodes those records alone: `layers:gate_up=code,down=code` or
`layers:code` (both kinds), entries joined by `;`, a (layer, kind) at most once; a layer the plan leaves out is not
encoded. `fitq_sidecar.py` joins several `--fitq` files (each record from the last file holding it, so a plan's
partial file overrides a whole encode's records) and, with `--layers` and `--base`, links an earlier sidecar's other
layers. `make_virtual_pack.py --original-layers` over its hybrid index keeps those layers' routed experts original
(the `format_version` 3 descriptor above; TP4_FITQ serves such a map). `--digest-cache <file>` keeps each expert
extent's digest, keyed by its pieces (offsets, lengths and each source file's real path, size and modification time):
a map that changes one layer digests that layer's extents alone, its bytes those of an uncached run. The 3.0 bpw A4NX
map's layout below (its K2.5 w1/w3 with K3 w2 as `gate_up=t2p5,down=t3`, its K3 as `t3`, its seven original layers,
whose entries the sidecar links from the whole encode's and `--original-layers` replaces):

```sh
"$PYTHON" tools/models/deepseek_v41_flash/convert/fitq_encode.py --pack "$DATA/original.anemone" --out "$DATA/fitq_b.fitq" --plan "0-8,10-21,23,30-34:gate_up=t2p5,down=t3;22,27,36-39:t3" --keep 16 --devices 0,1,2,3,4 --library build/encoders/libfitq_trellis_cuda.so
"$PYTHON" tools/models/deepseek_v41_flash/convert/fitq_sidecar.py --fitq "$DATA/fitq_b.fitq" --layers 0-8,10-23,27,30-34,36-39 --base "$DATA/sidecar_fitq" --out "$DATA/sidecar_fitq_b"
"$PYTHON" tools/models/deepseek_v41_flash/convert/make_hybrid.py "$OFFICIAL" "$DATA/sidecar_fitq_b" "$DATA/hybrid_fitq_b"
"$PYTHON" tools/models/deepseek_v41_flash/convert/make_virtual_pack.py --native "$DATA/original.anemone" --hybrid "$DATA/hybrid_fitq_b" --exl3-config "$DATA/sidecar_fitq_b/quantization_config.json" --exl3-source "anemone tools/models/deepseek_v41_flash/convert/fitq_encode.py (FITQ 1.0: the 3.0 bpw A4NX layout, keep 16)" --original-layers 9,24-26,28,29,35 --digest-cache "$DATA/digests.json" --output "$DATA/fitq.exl3map"
```

**Offline FITQ expert allocation (experimental).** `fitq_allocate.py` selects gate/up records for TP4_FITQ
with at most two widths in each layer. Supply completed `fitq_ldlq.py --refit` files and their adjacent `.done`
logs from one calibration. Each expert needs a t2p5 gate/up record and exactly one alternative, either t2 or t3.
Pass the gate/up files to both commands. Pass the fixed t3 down file to the sidecar only. For example, with
these three gate/up files covering layers 0 and 1 and a previously built sidecar for the other layers, run

```sh
convert=tools/models/deepseek_v41_flash/convert
"$PYTHON" "$convert/fitq_allocate.py" --fitq base.fitq --fitq cold.fitq --fitq hot.fitq \
    --probes probes.jsonl --out choices.json
"$PYTHON" "$convert/fitq_sidecar.py" --fitq down.fitq --fitq base.fitq --fitq cold.fitq --fitq hot.fitq \
    --selection choices.json --payload --layers 0-1 --base "$DATA/sidecar_fitq" --out "$DATA/sidecar_mix"
```

The probe file holds one JSON object per gate/up layer and domain. See `fitq_allocate.py --help` for the
fields. Measure both perturbations separately on the same calibration targets with FP32 activations.
The encoder's logs supply the per-expert route counts and Hessian-weighted errors. They cannot supply
the probe KLs. Use `--proxy-only` in place of `--probes` for an initial check with equal layer sensitivity.

The planner subtracts the common KL floor using the two-point slope, normalizes by each domain's median
positive slope and combines 70% domain mean with 30% worst domain. Within a layer it weights each expert
by the square root of its route count plus one, optionally multiplied by the square root of its normalized
per-hit energy. The chosen substitutions minimize the resulting weighted error at the original aggregate
gate/up trellis size. The JSON file pins the selected FITQ headers by signature. The sidecar checks the
width and byte constraints again before writing. Run the existing hybrid and virtual pack steps on that
sidecar and compare logical bytes, model quality and 1M capacity separately. The proxy uses calibration
rows and gives no held-out quality guarantee. These offline controls leave all serving axes unchanged.
Design credit goes to [Morrowmake FITQ](https://github.com/Morrowmake/fitq) and
[TensorFold](https://github.com/ashhart/TensorFold), Apache-2.0, design only.

**A FITQ map with refit row scales.** A row refit replaces each record's FP16 `s_row` with float32 row scales and
leaves the `.fitq` files unchanged (FITQ 1.0). `fitq_index.py` lists the map's records in the order the row scales
follow, each from the last `--fitq` file holding it (the sidecar's join). `fitq_sidecar.py --srow --srow-index`
writes `unit x` those scales as each matrix's `.srow`, with no FP16 rounding. It refuses a record that is not the
index's (file, unit, rows), and the scales' sha256 goes into the shard inputs and both JSON files. When some
records are re-encoded later, `srow_transfer.py` carries the refit onto the new index: an unchanged record keeps its
refit scales exactly. A re-encoded record gets its own scales times the refit's per-row ratio, or with `--own` its
own scales alone. `map_plan_check.py` then checks the map on the CPU against the TP4 stage plan's width rules
before any card is used: one format and codebook a layer, up width equal to gate width, at most two width pairs.
It takes the map's size from the map's own tables, so maps that keep other layers original (or none) check alike.

```sh
"$PYTHON" "$convert/fitq_index.py" --fitq base.fitq --fitq refit.fitq --layers 0-8,10-23,27,30-39 --out refit.fitqindex
"$PYTHON" "$convert/fitq_sidecar.py" --fitq base.fitq --fitq refit.fitq --layers 0-8,10-23,27,30-39 \
    --base "$DATA/sidecar_fitq" --srow refit.srow --srow-index refit.fitqindex --out "$DATA/sidecar_refit"
"$PYTHON" "$convert/fitq_index.py" --fitq base.fitq --fitq refit.fitq --fitq group.fitq --layers 4,12 --out group.fitqindex
"$PYTHON" "$convert/srow_transfer.py" refit.fitqindex refit.srow group.fitqindex group.srow --own
"$PYTHON" "$convert/map_plan_check.py" "$DATA/fitq.exl3map" --config "$DATA/sidecar_refit/quantization_config.json"
```

A hybrid map for GPU split PP5_A4NX (`--placement=pp5_a4nx`). The RTX PRO 6000 has no A4NX kernels, so PP5_A4NX keeps
the PRO's layers in the original format: `make_virtual_pack.py --original-layers 30-39` (or `29-39`, `32-39`, each a
layout's PRO layers) keeps those layers' routed-expert extents as the original pack holds them and maps every other
layer's from the A4NX checkpoint. Its descriptor is `format_version` 3: version 2 with `original_layers`, the kept
layers ascending; `widths` and `codebooks` name the A4NX layers alone. The engine checks each kept layer's matrices are
all original in the pack. Only `--placement=pp5_a4nx` admits such a map (its own choice is the opt-in; `--model_dir`'s
default is the folder's `pp5_a4nx.exl3map`), and it admits no other: a map without `original_layers`, or one without a
descriptor, is refused there. An A4NX layer that a layout puts on the PRO is refused when its program is prepared,
naming the layer. Without `--layout` the serve takes the layout of the map's original tail (the original layers that
run to layer 39): `29-39` PP5's default layout (R5), `30-39` D30, `31-39` B31 and `32-39` P32 ([USAGE.md](../../USAGE.md)
gives each); any other tail is refused, naming `--layout`. From the A4NX map's hybrid index above, the balanced map
(`30-39`, D30: 11 sessions of 1M) as the folder's default, then the capacity map (`32-39`, P32: 22 sessions) and the
quality map (`29-39`, R5: 6 sessions):

```sh
for layers in 30-39 32-39 29-39; do
  name=pp5_a4nx_${layers%%-*}; [ $layers = 30-39 ] && name=pp5_a4nx
  "$PYTHON" tools/models/deepseek_v41_flash/convert/make_virtual_pack.py --native "$DATA/original.anemone" --hybrid "$DATA/hybrid_a4nx" --exl3-config "$A4NX/quantization_config.json" --exl3-source "codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw @ 2aaf191c" --original-layers $layers --output "$DATA/$name.exl3map"
done
anemone serve --placement=pp5_a4nx "$DATA/tokenizer.bin" "$DATA/pp5_a4nx.exl3map"
```

A hybrid A4NX map (GPU split TP4_A4NX). A delta pack holds only some layers' routed experts, such as
[Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB/tree/c58b32dc33dbc7051b3cfd2080f8cc7802c46603)
(MIT; 33 layers in `shards/L<layer>-<rate>.safetensors`: A4NX K3 on layers 22, 27 and 36-39, and on 0-8, 10-21, 23
and 30-34 w1 and w3 at K2.5 with w2 at K3; layers 9, 24-26, 28, 29 and 35 and the MTP layers stay DeepSeek's MXFP4).
`make_hybrid.py` indexes such a pack from its shards' headers and keeps the official routed experts of the layers it
does not hold; `make_virtual_pack.py --original-layers 9,24-26,28,29,35 --exl3-manifest <pack>/manifest.json` keeps
those layers' routed experts as the native pack holds them, checks every other matrix's trellis against the
manifest's widths (its `quantization_config.json` has no `tensor_storage`, and names the original layers
`source_expert_layers`, which `--original-layers` must include; it may keep more, such as PP5_A4NX's PRO layers) and
writes a `format_version` 3 descriptor:
`original_layers`, with `widths` and `codebooks` for the other layers alone. Each matrix keeps its own width, so a
layer of two widths is described a (layer, kind) and counted `mixed`. TP4_A4NX (and PP5_A4NX) serve such a map, and TP4_FITQ
a hybrid FITQ map (`make_virtual_pack.py --original-layers` over a FITQ sidecar's hybrid index); every other split
refuses it. On TP4_A4NX an original layer keeps the BF16 recipe's attention, shared expert and sums, and its
routed experts are the original weights sharded 512/640 as the shared expert's (the reference expert chain, the
ordered wide form from `--expert_tile_rows` rows, 512 on a TP split); a layer of two widths takes the tensor-core MoE's split entries (`exl3_tc.h`:
`down_bits_x2`), its w2 at its own width.

To make and serve that map, set `A4NX30` to a new directory for the delta pack, and `OFFICIAL`, `DATA` and `PYTHON` as
above. The download takes the 36 files that `docs/models/deepseek_v41_flash/model-data/a4nx30.sha256` pins at revision
c58b32dc (about 153 GB: 33 shards, `manifest.json`, `quantization_config.json`, the license) and checks them:

```sh
"$PYTHON" - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
names = [line.split(None, 1)[1] for line in
         Path('docs/models/deepseek_v41_flash/model-data/a4nx30.sha256').read_text().splitlines()]
snapshot_download('Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB',
                  revision='c58b32dc33dbc7051b3cfd2080f8cc7802c46603', token=False,
                  local_dir=os.environ['A4NX30'], allow_patterns=names)
PY
(cd "$A4NX30" && sha256sum -c "$OLDPWD/docs/models/deepseek_v41_flash/model-data/a4nx30.sha256")
"$PYTHON" tools/models/deepseek_v41_flash/convert/make_hybrid.py "$OFFICIAL" "$A4NX30" "$DATA/hybrid_a4nx30"
"$PYTHON" tools/models/deepseek_v41_flash/convert/make_virtual_pack.py --native "$DATA/original.anemone" --hybrid "$DATA/hybrid_a4nx30" --exl3-config "$A4NX30/quantization_config.json" --exl3-manifest "$A4NX30/manifest.json" --exl3-source "Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB @ c58b32dc" --original-layers 9,24-26,28,29,35 --output "$DATA/a4nx30.exl3map"
anemone serve --placement=tp4_a4nx --wide_rows=1024 "$DATA/tokenizer.bin" "$DATA/a4nx30.exl3map"
```

At 1M the 3.0 bpw map fits one session, and only with `--wide_rows=1024` (cards 1 and 3 hold its 640-column chunks:
58.5 GB of weights each); `--context_tokens=65536` without it serves five, with it ten for 11 % of cold prefill
(3,481 tok/s against 3,930; Fraser C4 decode 61.6 tok/s a stream either way) ([USAGE.md](../../USAGE.md)).

The same checkpoint serves on PP5_A4NX from a map that also keeps the PRO's layers original (the PRO has no A4NX
kernels), its layers of two widths on the CMPs' tensor-core MoE at the full intermediate:

```sh
"$PYTHON" tools/models/deepseek_v41_flash/convert/make_virtual_pack.py --native "$DATA/original.anemone" --hybrid "$DATA/hybrid_a4nx30" --exl3-config "$A4NX30/quantization_config.json" --exl3-manifest "$A4NX30/manifest.json" --exl3-source "Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB @ c58b32dc" --original-layers 9,24-26,28,29,31-39 --output "$DATA/pp5_a4nx30.exl3map"
anemone serve --placement=pp5_a4nx "$DATA/tokenizer.bin" "$DATA/pp5_a4nx30.exl3map"
```

Its original tail is `31-39`, so the serve takes the layout B31 (`layers 0..7: card 0; layers 8..15: card 1; layers
16..23: card 2; layers 24..30: card 3; layers 31..39: card 4`). Each card holds only its own layers' KV there, so this
serve fits 14 sessions of 1M (TP4_A4NX: one): 256K prefill 3,409 tok/s, 4 x 128K 3,468 tok/s and 293.6 tok/s decode
in all, 1M prefill 2,982 tok/s and 87.7 tok/s decode after it, Fraser C1 172.5 tok/s, C4 445.3 and all 14 sessions
490.1 tok/s in all; `--context_tokens=65536` fits 162 sessions (Fraser C1 168.1 tok/s). On the 54-case selection its
top-1 agreement is 97.44 %, NLL 0.098696, KL mean 0.0228 (on TP4_A4NX 97.17 %, NLL 0.104631; its layers 31-39 are
original here);
measured on an R&D build on 5 December 2026. With `--original-layers 9,24-26,28-39` (original tail `28-39`, so
`--layout` must be given) and the PRO from layer 30 (`--layout` with `layers 0..6: card 0; layers 7..13: card 1;
layers 14..22: card 2; layers 23..29: card 3; layers 30..39: card 4`, the rest as in B31's) it fits 11 sessions with
faster prefill: 256K 4,238 tok/s, 4 x 128K 4,225 tok/s and 298.5 tok/s decode in all, 1M prefill 3,925 tok/s and
87.0 tok/s decode after it, Fraser C1 173.7 tok/s, C4 434.7 and all 11 sessions 462.6 tok/s in all (115 sessions at
64K, C1 178.1); 97.64 %, NLL 0.097632, KL mean 0.0218 on the 54 cases.

The model is the one the pack's header names, in the engine's registry of the models it carries
(`source/models/model_registry.c`: DeepSeek-V4.1-Flash, whose expert geometry and established packs these checks read); a pack
of EXL3 matrices naming another model is refused at the same step, in one line naming the model.

With `--exl3_tc_moe=1` on TP4_EXL3's BF16 wire, the same step also checks the model against the geometry the
tensor-core MoE's kernels are built for (`source/engine/library/exl3/exl3_tc.h`): hidden 5120, 6 routes a row, 384 experts, 40
layers with the decoder's first at 20, and each rank's chunk of the intermediate 512 or 640 columns (with
`--exl3_expert_rotation`, which moves the chunks between the ranks, chunk c is 512 for an even c and 640 for an odd
one). A model that differs is refused before anything loads, in one line naming the model and the field;
DeepSeek-V4.1-Flash passes, and nothing is printed then.

The only external map sources are the original pack and LibertAI shards
`model-00002-of-00043.safetensors` through `model-00041-of-00043.safetensors`.
Source slot zero refers to the map itself; the other 41 source slots contain
absolute paths. The map contains its own pack header and index, not copies of
the complete weights. Its paths are limited to 511 encoded bytes each.

The loader in `source/engine/storage/io/storage_exl3_linux.c` selects this storage by the suffix
`.exl3map`. Use `model.exl3map`; an old example spelled `exl3.map`, which selects
the ordinary pack reader and fails. Regenerate the map whenever referenced
paths change. A relocated map legitimately has a different SHA256. Rebuilding
with unchanged source paths produces the reference hash below; changing only
the hybrid directory preserved all bytes outside the fixed-width path records.

## Encoding an EXL3 map of your own

`tools/models/deepseek_v41_flash/convert/exl3_ldlq.py` encodes the routed experts of the layers you name from the
native pack, against Hessians of this model's own routed rows, and leaves an EXL3 checkpoint that `make_hybrid.py` and
`make_virtual_pack.py` take like a downloaded one. It needs NVIDIA cards of the classes `make encoders` builds for
(sm_80, which sm_86 and sm_89 run too, or sm_120; about 6 GB free a worker), about 12 GB of host memory a worker, and the
disk below. Nothing is downloaded.

**What it reads**

- The original pack, `original.anemone` (above). The trunk, the head, the draft and Engram are not encoded: a map takes
  them from this pack.
- Calibration rows: for each layer to encode, files of the rows that reach its experts, 10,288 bytes a row (the FFN's
  input and its six routes), as [`DIAG_MOE_ROWS`](../../USAGE.md#knob-diag_moe_rows) writes them on a TP4 split. Send
  complete conversations of the kind you serve (chat, code, tools), one a request, and keep them apart from everything
  you judge the map with. An expert's Hessian has 5,120 inputs, so aim for some 20,000 rows an expert: 1.3 million
  rows a layer, 14 GB. Capture and encode a few layers at a time when the disk is small. Name the files `L<layer>` (more
  of a layer: `L<layer>.r1`, ...) in one folder.

**The commands** (paths as above; `$ROWS` the folder of rows, `$OWN` a new folder of about 5.1 GB a layer at K3 and
3.4 GB at K2)

```sh
make encoders
OPENBLAS_NUM_THREADS=8 "$PYTHON" tools/models/deepseek_v41_flash/convert/exl3_ldlq.py --pack "$DATA/original.anemone" \
    --rows-dir "$ROWS" --out "$OWN" --library build/encoders/libexl3_encode.so --widths 0-39:3,18-22:2 \
    --devices 0,0,1,1,2,2,3,3
"$PYTHON" tools/models/deepseek_v41_flash/convert/make_hybrid.py "$OFFICIAL" "$OWN" "$DATA/hybrid_own"
"$PYTHON" tools/models/deepseek_v41_flash/convert/make_virtual_pack.py --native "$DATA/original.anemone" \
    --hybrid "$DATA/hybrid_own" --exl3-config "$OWN/quantization_config.json" \
    --exl3-source "own encode @ <your name for it>" --output "$DATA/own.exl3map"
```

The map's descriptor says that no quality is recorded, so TP4_EXL3 serves it with `--exl3_unrated_map=1`; score it with
the golden captures ([GOLDEN_METRICS.md](results/GOLDEN_METRICS.md)) before you rely on it.

**Settings**

| Option | Default | Meaning |
| --- | --- | --- |
| `--pack`, `--out`, `--library` | required | the original pack; the checkpoint's folder; `libexl3_encode.so` of `make encoders` |
| `--rows L:FILE`, `--rows-dir DIR` | one required | the layers' calibration rows; both may be repeated, a layer's files are joined |
| `--layers` | every layer with rows | the layers to encode, `0-9,18` |
| `--widths` | `0-39:3` | bits a weight by layer, 2 or 3; a later entry overrides an earlier one. K2 in layers 18 to 22 is the layout of the 2.9 bpw map. 4 is encoded too, but TP4_EXL3's default tensor-core experts refuse a map with a K4 layer: it needs `--exl3_tc_moe=0`, which excludes `--exl3_expert_rotation` |
| `--base` | none | another EXL3 checkpoint, a folder of this tool's too: it fills the layers not encoded here, by links named `base-<file>`. The folder is then a whole checkpoint after any number of layers, and a later run may add more |
| `--devices` | `0,0` | one worker a named card. Name each card twice: one worker prepares while the other searches |
| `--group` | 16 | experts a search call; fewer take less card and host memory, more do not go faster |
| `--shrink` | 1 | how far an expert with few rows is drawn to a plain search: a ridge of a / (1 - a), a = C K / (K + rows) |
| `--damp` | 0.01 | the least ridge, as a share of the Hessian's mean diagonal |
| `--prior-rows` | 256 | the weight of the layer's mean Hessian in each expert's (gate and up), in rows |
| `--most-rows` | 131,072 | the rows an expert reads at most, evenly spaced; 0: all |
| `--deadline` | none | unix time: no call starts that would end past it |
| `--experts`, `--source-commit` | all; from git | a test's subset; the converter's commit for a copy outside its git tree |

**Stopping and resuming.** Each layer is one file, `layer-<LL>.safetensors.part` until its last matrix; its room is
reserved when the run begins, so a full disk shows at the start. Beside it a `.done` log has a line for each finished
record (an expert's gate and up together, or its down): SHA-256, rows, ridge and the weighted error before and after
the last fit. Run the same command again after any stop: it encodes what the log lacks. A file made with other rows,
settings or code is refused by name, since its records would not match; the settings are kept in the file's own header.
Rows count as other rows when their files' names or sizes differ, or a hash over 4,096 evenly spaced rows of each file.
The files are the same bytes on every supported card. The conversion is in `exl3_ldlq.py`'s header text, the search in
`tools/convert/exl3_ldlq_reference.h`.

**Measured on checkpoint 1214** (23 December 2026, v0.0.18-beta, TP4_EXL3 with `--exl3_expert_rotation=3`). The public
2.9 bpw map (LibertAIDAI, revision `014871e1`) against the same map with eight of its layers from this encoder at the
same widths: 10, 14 and 27 at K3, 18 to 22 at K2, from 1.37 million calibration rows a layer. KL to our own references,
lower is better, with 95 % intervals over the prompts:

| Set | All prompts | Without the prompts that share text with the calibration |
| --- | --- | --- |
| golden 54 (7 to 452 tokens) | 0.0228 -> 0.0201, -0.0027 [-0.0041, -0.0012] | 0.0270 -> 0.0237, -0.0033 [-0.0047, -0.0017] |
| long54 (2,049 to 27,901 tokens) | 0.0514 -> 0.0516, +0.0002 [-0.0020, +0.0024] | 0.0473 -> 0.0485, +0.0013 [-0.0012, +0.0038] |
| long54even (the same prompts, one token longer or shorter) | 0.0501 -> 0.0497, -0.0005 [-0.0028, +0.0020] | 0.0475 -> 0.0491, +0.0016 [-0.0013, +0.0046] |

The gain is on short prompts; on long ones none is shown. The last column leaves out each prompt that has a run of 32
tokens or more in common with the calibration. In golden 54 these are two prompts with the model's fixed tool
instruction and five answers that count from 1; in the long sets 20 of 54 prompts, most by a fixed extraction
instruction, one by 1,022 tokens of a news page. Compare your calibration with your test sets by tokens in the same way,
and leave out what they share, before you quote a figure.

## Offline FITQ calibration experiment

`tools/models/deepseek_v41_flash/convert/fitq_calibration.py` prepares an independent experiment. It leaves existing
calibration mixtures, serving defaults, encoder input Hessians and evaluation sets unchanged. Credit to
[Morrowmake FITQ](https://github.com/Morrowmake/fitq/tree/e89c43d91a996bf6ae8dadc754654ce517911b5f/fitq/text)
and [TensorFold](https://github.com/ashhart/TensorFold), Apache-2.0, design only. All data is caller supplied.

The three CPU stages use the Python standard library. Each accepts JSON lines, refuses existing output directories
and writes `MANIFEST.json` last. Only use completed outputs. Keep prompts, replies, token IDs and case folders outside
the source tree. Check both seeds and generated answers against every held-out set before using them. The tool has
no access to the held-out sets. The example uses two domains with small illustrative quotas.

```sh
tool=tools/models/deepseek_v41_flash/convert/fitq_calibration.py
"$PYTHON" -I "$tool" plan seeds.jsonl --out plan
# Generate complete replies separately from plan/prompts.jsonl and apply the overlap check.
"$PYTHON" -I "$tool" select attempts.jsonl --prompts plan/prompts.jsonl \
    --pairs code=4 --pairs tools=3 --max-tokens 8192 --out selected
# Export one complete, trusted, tokenized conversation per selected item.
"$PYTHON" -I "$tool" targets rendered.jsonl --items selected/capture_items.jsonl \
    --tokenizer "$OFFICIAL/tokenizer.json" --out targets
```

1. Each seed has a distinct string `id`, a `domain`, optional `subdomain`, Chat `messages` and optional `tools`.
   Plan extra seeds for backfill. Within each domain the plan alternates effort 0 (thinking off) and 50 (low),
   sorting subdivisions by name and prompts by SHA-256 of `fitq-calibration-v1:` followed by the ID. Reordering
   the input lines gives the same prompts. Preserve the plan through generation.
2. Each attempt repeats the planned ID, domain, effort, messages and tools. Add `reply` with `content`, optional
   `reasoning_content` and optional `tool_calls`, `usage` with `prompt_tokens` and `completion_tokens`, `finish_reason`
   and `rejected` (null if the generation checks, including the loop check, passed). Completed replies with a
   final answer or calls qualify. Low requires reasoning. Off requires none. The per-document limit applies to
   the sum of usage counts. Overlong replies are skipped whole. The selection takes one from each available
   subdivision before taking seconds, separately within each domain and effort. A pair means one document of each
   effort. A shortage fails the selection. Add missing attempts from the same plan. The result is a capture list
   with the final assistant turn appended, the original tool definitions and effort, and `tokens` for reservation.
3. Each rendered row needs the same `id`, `item_sha256` (SHA-256 of its exact capture-list line excluding newline)
   and `token_ids` of the complete conversation including the last end-of-sentence marker. Use the engine's
   `ds41f_chat_template_render_spans` and `tokenizer_encode_spans` with the item's effort and tools. The caller must
   supply this export. Chat usage counts alone cannot determine the positions. Each row is one document without
   stitching or padding. Literal marker text in user content must be encoded as payload. The digest binds the
   declared item and the manifest records the token file's hash. The exporter is trusted for the actual tokenization.

`masks.jsonl` gives half-open logit intervals. An assistant token span `[a,b)` selects logits `[a-1,b-1)`.
Retained reasoning and final answers including serialized tool calls have separate spans. Role headers, reasoning
delimiters, sentence boundaries, tool results and prompts are conditioning context only. Each span is also a
`teacher_forced_text` case with its complete prefix. Use `--capture_golden=targets --capture_cases=targets/keys.txt`
for a separate sensitivity run with `anemone capture`. These masks cannot be applied by row number to unordered
MoE dumps. The tool measures neither model quality nor conversion time.

## Runtime inventory and layout

| Runtime input | Producer / source | Required output identity |
| --- | --- | --- |
| `tokenizer.bin`, also called `front_end.tables` | `front_end_tables.py write` from the official `tokenizer.json` | 2,979,103 bytes; `a5ce9880ee5e314fe5c0892b3ff49fd7c2dbc36e14ce7236b63570eaf79df9c8` |
| `original.anemone` | `make_pack.py convert` from the 48 official shards and official tokenizer/Engram reference | 517,258,440,704 bytes; `b2494e0a1d3618a5a78a61cd0ca38fa7202a75f284c1be9f9b6fe8a262f519a1` |
| `original.anemone` of checkpoint 1214 | the same, from 1214's 48 official shards | 517,258,440,704 bytes; `8271b79e9172902884c02d769ee416b8bb0b47e020527bce5e8f2d04560a2524` |
| `model.exl3map` | `make_virtual_pack.py` from that original pack, the generated hybrid index and 40 EXL3 shards | 9,857,696 bytes; reference-path hash `bcad60a1c78a465ea71227c0afc1855d0421badb33de28636e4e74dcedcaa70b` |
| Engram rows and seven hash constants | `engram_tables.py`, called by `make_pack.py`, using official `inference/engram.py`, config and tokenizer | Embedded in the original pack, retained by the EXL3 map; slice hashes in [slices.json](model-data/slices.json) |
| Vision/aligner weights; `image_start`, `image_end`, `image_newline` | Official shards, packed by `make_pack.py` | Embedded in both weight families through the original pack |
| DSpark / draft / Markov-head weights, `mtp.*` | Official shards, packed by `make_pack.py` | Embedded in both families; no separately downloaded draft model |
| Chat template | `source/models/deepseek_v41_flash/prompt/ds41f_chat_template.c`, compiled into the binary | No runtime Jinja file; upstream encoding/template files are provenance/reference inputs |
| Placement layout | `--layout=` inline placement text, or compiled preset selection | No placement-layout file; e.g. INSTALL's PP5 layout is a command argument |
| Vision GEMM policy and RoPE correction tables | Full development checkout's numeric fixtures and `tools/build/embed_vision_*.py`; release builds use pinned `generated/` headers | Compiled into the executable/modules; hashes below; no extra runtime table file |
| Generate messages, `--prompt_token_ids` and image content | Caller-supplied messages/token JSON; image bytes carried by the request | Workload inputs, not checkpoint products |
| Optional `--draft_calibration=FILE` | User-supplied decimal calibration values | Not used by the release recipes; parser expects 2 × 5 × 8 probabilities per thousand |
| Optional replicas and session snapshots | `anemone replicate` and runtime session persistence | Generated for the installation, not source-model dependencies |

Authentication files are installation configuration, not model data. They were
not inspected or copied. Operating-system device/read-bound metadata and shared
libraries are environment dependencies, not model packs.

Arrange the binary and data as follows, or pass absolute paths:

```text
/mnt/fastdisk/anemone-model-data-v1/
  anemone
  sources/
    official/                 # pinned conversion source
    exl3/                     # pinned expert shards, retained at runtime
  data/
    tokenizer.bin
    original.anemone          # also retained for EXL3 non-expert extents
    hybrid/
      model.safetensors.index.json
      model-*-of-*.safetensors -> absolute source files
    model.exl3map
    model.exl3map.json         # producer receipt, not read by runtime
    SHA256SUMS
```

Run from `data/` with the serving/generation options in INSTALL.md or USAGE.md,
and pass `tokenizer.bin model.exl3map` for EXL3 or
`tokenizer.bin original.anemone` for original PP5 / TP4_PRO / exact profiles.
For generate, the messages filename precedes those two data arguments.
Keep the data and map source paths stable after generation.

## Executed reproduction and full verification

All reproduction writes went to
a separate reference reproduction directory.
Inputs were opened read-only. GPU visibility was disabled. The original engine
trees and the new repository were not edited.

| Operation | Result | Observed wall time |
| --- | --- | --- |
| Tokenizer producer | Identical to both benchmark `front_end.tables` files | 4.98 s |
| Hybrid index helper | Byte-identical index | Under 1 s, not separately timed |
| Complete map producer, unchanged source paths | Byte-identical; all expert digests recomputed | 111.16 s |
| Complete map producer, relocated hybrid paths | All bytes except absolute-path records identical | 100.20 s |
| Original-pack slice | Header, regenerated layout/index and 17 payload slices identical | 10.55 s |
| Two embedded vision generators | Generated headers byte-identical | Under 1 s combined, not separately timed |
| Full source and reference-file SHA256 inventory | 112 source files matched pinned public metadata; full reference pack hashed | 839.10 s (13 min 59 s, two hash workers) |

The slice regenerated all 48,504 tensor layout records and 15,794 extent records,
the 4,096-byte header and 5,394,432-byte index. Unselected extent content digests
were retained from the reference index: the omitted payloads were not converted
again. Thus index layout equality is independently checked, while omitted extent
digest values are not independent source-to-output verification.

The first and last tensor names in index order are `aligner.w1.bias` and
`vision.patch_embed.proj.weight`; both were reconstructed from official source
bytes and compared in full. Additional checks reconstructed first/last quantized
matrices, a draft tensor, the tokenizer, all seven Engram constants, and the
first and last blocks of both Engram row tensors, including padding. The final
physical payload tensor, `engram.token_map`, was also reconstructed in full. Exact
offsets, lengths and SHA256s are in [slices.json](model-data/slices.json).
The slice occupied about 24 MiB; all retained scratch was about 63 MiB before
cleanup. The volume had only 133 GB available at the start, below the 517 GB
needed for a second complete original pack. After collecting receipts, all generated
weight/table binaries, duplicate slices and hybrid symlinks were removed from
scratch; about 407 KB of scripts, copied tools and evidence remained.

For a full rerun, execute the documented `make_pack.py convert` command into a
new directory, then `make_pack.py verify --jobs 2` and check
[outputs.sha256](model-data/outputs.sha256) from that directory. This verifies
every extent against its index digest and then the entire output against the
reference SHA256. Full original conversion time was not measured in this run;
allow tens of minutes plus source/download/hash time, depending on CPU, worker
count and storage bandwidth. Download time depends on the connection.

The format's index stores tensor metadata and **64-bit per-extent digests**;
it does not store per-tensor SHA256 hashes. `make_pack.py verify` recomputes all
extent digests, including Engram. A per-tensor audit can read the indexed extent
offset plus tensor offset and hash each tensor's byte range; the slice receipt
does this for selected tensors. The full-file SHA256 is the cryptographic
identity check for a complete reproduced original pack.

The complete model-data wrapper, full original conversion and optional drive
copies remain unexecuted here. These limits do not affect the byte-identical
tokenizer/map results and are not claims of GPU inference or output qualification.

## Checks after adding license declarations

The current producer files passed 13 bounded CPU command checks. The tokenizer
was reproduced as 2,979,103 bytes with the same output SHA256 above; the hybrid
index was reproduced as 14,048,487 bytes and 188,245 entries with the same index
SHA256. Producer help, existing-output preservation, map-suffix refusal, wrapper
usage checks and the small original-pack self-test passed.

Those checks do not replace the recorded scope of the earlier full-map or
sampled original-pack reproduction. No full original pack or complete EXL3 map
was reconverted during this follow-up. Removing only the added SPDX comment
lines recovers the previous producer and generated-header bytes exactly; no
conversion arithmetic, model data or numeric fixture changed.

## Embedded vision table identities

Both the public checkout and source archive include `tools/development.mk`,
`tools/build/embed_vision_*.py` and the numeric fixtures under `tools/models/deepseek_v41_flash/vision/fixtures/`.
The optional `make regenerate_vision` target uses Python to regenerate the pinned headers.
The normal release build uses the pinned headers in `generated/`, requires no Python
and does not regenerate these tables.

Run `make regenerate_vision` to update the headers, or `make check_generated` to
verify the pinned CLI and vision outputs. The recorded Linux checks reproduced
both vision headers exactly. The earlier CPU reproduction ran the generators
into scratch and compared their outputs with the checked-in headers (the commands
below require an existing `SCRATCH` directory):

```sh
python3 tools/models/deepseek_v41_flash/vision/embed_vision_gemm_policy.py tools/models/deepseek_v41_flash/vision/fixtures/gemm_policy.json "$SCRATCH/vision_gemm_policy.h"
python3 tools/models/deepseek_v41_flash/vision/embed_vision_rope_corrections.py tools/models/deepseek_v41_flash/vision/fixtures/rope_correction.hex "$SCRATCH/vision_rope_corrections.h"
cmp generated/models/deepseek_v41_flash/vision/ds41f_vision_gemm_splits.inc "$SCRATCH/vision_gemm_policy.h"
cmp generated/models/deepseek_v41_flash/vision/ds41f_vision_rope_corrections.inc "$SCRATCH/vision_rope_corrections.h"
```

| File | Bytes | SHA256 |
| --- | ---: | --- |
| `tools/models/deepseek_v41_flash/vision/fixtures/gemm_policy.json` | 4554 | `a88c90cd9b5e4dd593a01b9f8083ce05f486f48c20f1f6d0eb06c8df5099cc4b` |
| `generated/models/deepseek_v41_flash/vision/ds41f_vision_gemm_splits.inc` | 4333 | `2c53078e8782302e07ea78bf25d86c4191fe4de233cfdfe18d5b8382f0b4541f` |
| `tools/models/deepseek_v41_flash/vision/fixtures/rope_correction.hex` | 82701 | `4b582bf26b1ec2c4583ffc33ccedfaf126e1eb1f4419e544e40eb9b5e73dbbed` |
| `generated/models/deepseek_v41_flash/vision/ds41f_vision_rope_corrections.inc` | 121022 | `04f8964129c14738ffd23b9d042e84c3584148074c83e64fe4350a441a75d070` |

## Producer file identities

These byte counts and SHA256s describe the current wrapper, adapters, local
converter imports and SPDX declarations. The optional `w4a16_pack_scan.py` row
records development-only provenance. The eight original converter identities are
also recorded in [converter-sources.json](model-data/converter-sources.json).
The numeric fixtures and runtime model-input/output hashes are unchanged;
source-file hashes differ from the earlier v2 tag because of the added license comments.

| File | Bytes | SHA256 |
| --- | ---: | --- |
| `tools/convert/engram_tables.py` | 53740 | `a0d35d777bd29420751793c7f09aff2a80451d3e45288c9309946233efeeeace` |
| `tools/convert/front_end_tables.py` | 15190 | `8367b136bdc5e6f8afcae1159aaa375968b82dfd9764c59e02fcb4fec2da6dfc` |
| `tools/models/deepseek_v41_flash/convert/pretokenizer.py` | 2779 | `d14babe6137b8d947a43eee4e885177fbe7d1300332de06d0302f5ee7517fd2a` |
| `tools/convert/model_parts.py` | 2469 | `125b185348b203a9c041c42867d6074d3abb7ac4effeed9dfd20fe8fa735b97d` |
| `tools/convert/kernel_layouts.py` | 64450 | `605771c18fcec1b8c02a31ba56643177eaf98b059553462dc7f20283b738cf85` |
| `tools/models/deepseek_v41_flash/convert/make_hybrid.py` | 3628 | `ccae0fedcf5ff16f9fdd3fa5534154ede0e2c6b6baa0ed2c315770a66d094ff6` |
| `tools/convert/make_pack.py` | 59852 | `a9f975da09c157017b791e3ea793851ca0241eace5b3c46c95c1d8a1af6fc696` |
| `tools/models/deepseek_v41_flash/convert/pack_units.py` | 6507 | `000f4c40c1ff35fe4a556ecb7a8823838f944c1c23a03e040ce601174a1dcdfb` |
| `tools/convert/make_pack_copies.sh` | 2616 | `e0c7db7c788a0ee52a0a69d53b5efc7ce3c8202b7cbc633484bbdbfee879f60d` |
| `tools/models/deepseek_v41_flash/convert/make_virtual_pack.py` | 31543 | `33dab04b60cdea7c16eea0d00b4bf30e8924536bcc989a62b372794ec9e67409` |
| `tools/models/deepseek_v41_flash/convert/w4a16_pack_scan.py` | 64091 | `f7ae69b22ca9e6232d00704337628fe82c619c59e3a0fc179c4c74a859723e3e` |
| `tools/models/deepseek_v41_flash/model_data.sh` | 3047 | `679f40e0bac5ded41686e4eefa929e55b7f658e97d827999f7560420f8d81559` |

## Complete source-file appendix

Each row uses the repository and revision in the source-identity table above.
Sizes are exact bytes. SHA256s were computed from the reference workstation's
file contents and checked against pinned public LFS hashes or Git blob identities.

### Official snapshot

| File | Bytes | SHA256 |
| --- | ---: | --- |
| `model-00001-of-00048.safetensors` | 970533624 | `13bd121075f0b68cb7e8e8021a1011d42a81a83f557a2602fd9c07d52fddb0ec` |
| `model-00002-of-00048.safetensors` | 1323858272 | `43616eebd88dd4f1f1b642772356fc160478d1d9d04edd240431e7d065d2eda7` |
| `model-00003-of-00048.safetensors` | 7389759032 | `41611994fc9b27829b757d72257570d65a976fe65b8c6df8641adcd139d65ded` |
| `model-00004-of-00048.safetensors` | 7389759032 | `e8e901b3cb1ab46f32729c7eaab37bd774a09094f0a02c51a60e883f779f2c39` |
| `model-00005-of-00048.safetensors` | 7405953784 | `c5df71c02d6a22bcb20a0dbbcda9c6b65aa104f44415102a9a6a03bee92bb9de` |
| `model-00006-of-00048.safetensors` | 7389759032 | `a5d42afde2aee33619fb7a674b4c737c38d1f1d47a636a26f3edfb3b54164167` |
| `model-00007-of-00048.safetensors` | 7389759032 | `24856942add8f73f5e1fbaea1e9c9b6ff597fd1b4aa4651d789833dd3a5a2ab9` |
| `model-00008-of-00048.safetensors` | 7389759032 | `7bf5f7afb5d2bacad49feffb049989fb365d6dbf96986e76265bd7a7a3469564` |
| `model-00009-of-00048.safetensors` | 7389759032 | `e6ae47e9daca138fda8c04f833c8328eb21671c37d1c8e2c3f7a82aac26649f6` |
| `model-00010-of-00048.safetensors` | 7389759032 | `835e9a8b0a28cc571cb1cf9e6014b3d5eb84ac41990a8aa4519e1ac435d7e23c` |
| `model-00011-of-00048.safetensors` | 7405953784 | `5df968edefe59033e451ff8512bef57da2cf97b57b4e7a1380118489dd02915b` |
| `model-00012-of-00048.safetensors` | 7389759032 | `4f97bf292f58178ecdf593b55252a401d6e9102f18625a4fccc52b8ee57e7be0` |
| `model-00013-of-00048.safetensors` | 7389761368 | `1b8567854887396840eb5392ca763101308064a142cb36156159096e581659eb` |
| `model-00014-of-00048.safetensors` | 7389761368 | `e5ba6d7e4380728ad70b8208676075a898f80a64c3618060f1b81e4218a159d1` |
| `model-00015-of-00048.safetensors` | 7389761368 | `f4b29d936024e68f44fb14d0ffffb15b42b27be04b4a0296acdae695afa94c30` |
| `model-00016-of-00048.safetensors` | 7389761368 | `3aa67228351c80e708dab4ac7f6e56b19000649cce2cd655def3168a3de4115c` |
| `model-00017-of-00048.safetensors` | 7405956128 | `b704eec7b7aa1bad6c9d57fa7f61f2db28862e8e5fc2468fd9d872689c778c7d` |
| `model-00018-of-00048.safetensors` | 7389761368 | `1405cf03376739f46e72e6cdd4d404969f1b94c717bb01782a300e2fbbd17e29` |
| `model-00019-of-00048.safetensors` | 7389761368 | `a84beaded1913e8d6119ac111f25040c8ec42e59f200dbe04c3a991cac512669` |
| `model-00020-of-00048.safetensors` | 7389761368 | `038914f79cf5499da90f0bfb8e1b7761cc37d5f4dd132e2431a6d02c9fb9fdfe` |
| `model-00021-of-00048.safetensors` | 7389761368 | `2ba49f59c8cec144e41370f9f820f268899d0b5cd0501e881908ca65bccd2dc2` |
| `model-00022-of-00048.safetensors` | 7389761368 | `52f12cceca5e2fdd0191dfbd33b808b6c7ce844cf9351c119413c5ba3bcd28c8` |
| `model-00023-of-00048.safetensors` | 7400713088 | `d6e47e8b7147c64eb6619732694dda811e1a9f8af1894977919af9522724ca31` |
| `model-00024-of-00048.safetensors` | 7389761368 | `9d611d65374d37f5e02fdae14e680cb69bf55af8a8478802ac465b97c65be22b` |
| `model-00025-of-00048.safetensors` | 7389761368 | `8db532a7cbb23cd4b5aa775636ca13af95b758501290fb935074348f660a29cd` |
| `model-00026-of-00048.safetensors` | 7389761368 | `2d6d7261937d2a98c7398a55ed48dbf129d9b4f188aa9148e46ea9f720255115` |
| `model-00027-of-00048.safetensors` | 7395337384 | `8e76de6a5cdc7ac0923526d1c1a2e6459c55bbfa692793b29cdfe07b4f9fbc52` |
| `model-00028-of-00048.safetensors` | 7389761368 | `3c0e5ad6a4e8e811c1a55fd8f5b59c9fa329b241c671997c28fc7a01944d5a77` |
| `model-00029-of-00048.safetensors` | 7389761368 | `392a950bcb062b89f683abc52d49a17e92c66f80cd1cb6fb92b71091da75319b` |
| `model-00030-of-00048.safetensors` | 7389761368 | `0b44d1364e578fc26dc0cc86564e49a92871a51063fb7f2f3b51cb020de44ab0` |
| `model-00031-of-00048.safetensors` | 7395337384 | `d3230ffc32e11c5a34505c5acaeaff642aed5c770b297695e1f7a94071d361ac` |
| `model-00032-of-00048.safetensors` | 7389761368 | `96d284016ac885415859346d971c0de43bd9e7947337edfb53c34462866ef1d7` |
| `model-00033-of-00048.safetensors` | 7389761368 | `313953b3b6aaa6d4c60bbcfc177dda5d8d1380c9fe72d82560ba078f55278a8d` |
| `model-00034-of-00048.safetensors` | 7389761368 | `98eb27655774796bb3feadb35ec64a9849104b88c4c6ae7cabf6fc1ee317a056` |
| `model-00035-of-00048.safetensors` | 7395337384 | `4a321a28c048389039e4595641fe0b1f130428c61fc8f655545afe0083d37cd9` |
| `model-00036-of-00048.safetensors` | 7389761368 | `97c7910a8a14002dd941f45f6ddb2bd335eaf6fa05f4a76b2ff9285d6557b65d` |
| `model-00037-of-00048.safetensors` | 7389761368 | `d37ee013b805344619536e299c73adf92df03744aa0a242f2c5465590015e5be` |
| `model-00038-of-00048.safetensors` | 7389761368 | `7713bf7a78319eb1c6214b312e0a2da8cac88d77dce851d50f1113d78f8975a4` |
| `model-00039-of-00048.safetensors` | 7395337384 | `658a77d47d217995b9b78612e69ee0d0e33f6c2240f4ec629fecdca3ecb03f4c` |
| `model-00040-of-00048.safetensors` | 7389761368 | `6a9dbcc8d5894ba614b5e962764f45f6d0df7f14f1287b17f173d1f2cd762186` |
| `model-00041-of-00048.safetensors` | 7389761368 | `458308f08ed29b34850bd6b9d10bf769620729d3725c77f7bc0c1d14e01b47cc` |
| `model-00042-of-00048.safetensors` | 7389761368 | `3d283a4ed6eb2d5013bacc97c3500361926a3261957943434513304df52adfd7` |
| `model-00043-of-00048.safetensors` | 1323837624 | `4ae12b941c3facf8616ce62dd45bc6868076c2aeb82106f98123ea6c5bb64182` |
| `model-00044-of-00048.safetensors` | 2652728736 | `3e8ac315c2bcca3e83c5e6e25c5758a75c03732063a6ff0c1b0e24b9ff49f6e6` |
| `model-00045-of-00048.safetensors` | 2573998176 | `9c73b27c4343236790008979d5e0b565f687aa64440031b9e096fed1ab8039c5` |
| `model-00046-of-00048.safetensors` | 2706402896 | `1dccc19a3741972c661de734572dc7d4b899e6e99bfbdf3ae4e057c707e5b339` |
| `model-00047-of-00048.safetensors` | 101535150936 | `76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5` |
| `model-00048-of-00048.safetensors` | 101537926640 | `9dc51433e195bc78b5ad846b68643cc0351d3b174e5e4309222d3b7402c83afd` |
| `model.safetensors.index.json` | 7470294 | `74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8` |
| `config.json` | 3311 | `8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879` |
| `tokenizer.json` | 6367257 | `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b` |
| `tokenizer_config.json` | 801 | `6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547` |
| `inference/convert.py` | 9458 | `035028340479145594a81d6084a8424e57363adf83c0d5983914783d95614d76` |
| `inference/engram.py` | 8138 | `11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897` |
| `inference/generate.py` | 8722 | `8668d67f7d108e32b90d50cb0d8606889ceb2219bfe95741d84e22f70768e9f0` |
| `inference/image_processor.py` | 7699 | `482759e3bcc4e9bb5ee582b244cc563f5d0e163d8b48dda91ebb7106e62f9272` |
| `inference/kernel.py` | 23790 | `1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455` |
| `inference/model.py` | 61669 | `e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d` |
| `inference/vision.py` | 4457 | `5d49edc196a4ef22384abe76d35a40098cbe1e74b586c8f66a2edff4f076b26c` |
| `inference/config.json` | 1982 | `2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809` |
| `encoding/encoding.py` | 37962 | `13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2` |
| `encoding/test_encoding.py` | 22449 | `288b79c9ea7d018ae03b0dd3e54a8220cc3a2df1ff97f59907e75ed8112765d6` |

### EXL3 snapshot

| File | Bytes | SHA256 |
| --- | ---: | --- |
| `model-00001-of-00043.safetensors` | 1323827293 | `ba5ccb4d39882d08800e856150bce42b23584f3d9943520ae4cff5647d5a3045` |
| `model-00002-of-00043.safetensors` | 5322748742 | `11ed8a0cb267169a5f3ea0ceebb24ab09fb5b84b98e4d4c86dc2f06f1f5e0d40` |
| `model-00003-of-00043.safetensors` | 5223069939 | `1de02ee6b4d909eb5936e08e7c3825cbf2fa65693c5674deade2e70bcb773462` |
| `model-00004-of-00043.safetensors` | 5230054628 | `8e68a9e396d958d6645378b44ef3419a4c0b743da0e92b354d2163a4c8bf85ce` |
| `model-00005-of-00043.safetensors` | 5223069939 | `c14a66ba26f57e9577e1a656764b3e5828e09c7630ad7404b80c6e265d03a37d` |
| `model-00006-of-00043.safetensors` | 5223069939 | `2866602c20b535eec3bb1a737f62d5d6d2dfecbf362977d3a4f5f8e701580b6d` |
| `model-00007-of-00043.safetensors` | 5223069939 | `4d12814cd25cf07fe9c6791f0050a8afbc1038bae02fb201243f9c56de8171cd` |
| `model-00008-of-00043.safetensors` | 5223069939 | `cb88f50d0ddd81b98db00a6475c356511c3c21f843b2ccd9845fb4017c3f5d15` |
| `model-00009-of-00043.safetensors` | 5223069939 | `dbebd82073a27f79dd1353d3c309255f46e577eb1c2f9d8a10a52bc38f6d8bc2` |
| `model-00010-of-00043.safetensors` | 5230054628 | `8cde4e4124614502c2950e9f3a643027eceeeedbdf3c54cf786dbf125d3d536e` |
| `model-00011-of-00043.safetensors` | 5223069939 | `c96372d73271d2c59e5a959bb81551aaacb2abe8445f5b9ea9391e2b4a033601` |
| `model-00012-of-00043.safetensors` | 5223074621 | `337345b1ca174aebcff619bbc2c2a6e33881a42ad8f638956e69b5de4fe21d41` |
| `model-00013-of-00043.safetensors` | 5218650941 | `042b4274c48e55d09bfe51ac099915f8bc3bb0c7be9b0f9d5e75a9f5c2045497` |
| `model-00014-of-00043.safetensors` | 5218650941 | `bc27a27e60bebd88ad36f4896aa027911bc5f7fbb30ad9a25f95a59a6374d957` |
| `model-00015-of-00043.safetensors` | 5297522070 | `74d3f0d12e32a658d8f6c5f9a104826e473c53299267519b46d594619756ae66` |
| `model-00016-of-00043.safetensors` | 5225635649 | `0a1b0b3ecb817f448d9fb34ebf0757d4b00042220515ecb13f1b86908cb092f3` |
| `model-00017-of-00043.safetensors` | 5218650941 | `e4b4278a51ce9daf61290d4caba5b953f5a243832ffb5c8d29a0c259807facea` |
| `model-00018-of-00043.safetensors` | 5218650941 | `07e9d048f9cefb94b9a30f41e39b9390b6bf54a763c0b7e1dcd5d81144fc0849` |
| `model-00019-of-00043.safetensors` | 5218650941 | `2c6116ee6f584af8c4027cee8f5069d0d51a4e9b487dd73027127d29f4caf274` |
| `model-00020-of-00043.safetensors` | 3519956829 | `817d948752825a739073b95bc6171a35e4677c095ac617bd6772560ae0e4b5e4` |
| `model-00021-of-00043.safetensors` | 3519956829 | `4bdda16b5a00ac5ee0e39bc81271af6155caacb7c03928876b07344e20a4ba5f` |
| `model-00022-of-00043.safetensors` | 3525291432 | `00afb7bd831cd50added9b809cc2e9cec57ab44963f152f8bc42cd6d22f0a4e4` |
| `model-00023-of-00043.safetensors` | 3519956829 | `28ba9d401e2cd556d0145b31c03ed341f009e2849162e6d9f68438a067d74a59` |
| `model-00024-of-00043.safetensors` | 3519956829 | `1240d8744902914287da94cd8e2a5d9f17e7c39167bfab20c737a34d7605e50c` |
| `model-00025-of-00043.safetensors` | 5218650941 | `a053c3dc54c4ecfe295cfa4bd7fb44f1054ade1d596e46496f6791c87ffb60df` |
| `model-00026-of-00043.safetensors` | 5222266717 | `028c44abbea066c94da7ed0e64f07f8d36ae925a4ff437ef999f5a2b5ec6c9d4` |
| `model-00027-of-00043.safetensors` | 5218650941 | `69cbb8f2f00ddcb7a83b04d34ca9151c61f3319ec742d0ac5f06abf295a91eef` |
| `model-00028-of-00043.safetensors` | 5218650941 | `451c69700eb30a9e47ec80fe219aa537985c6afa3f7391db5699fba50d93e05b` |
| `model-00029-of-00043.safetensors` | 5218650941 | `906a9525cde8176d18066d27ae9d457ff55ee3134438dadea4ee63af8dce45ad` |
| `model-00030-of-00043.safetensors` | 5222266717 | `420ad929c1efa3f90ba4a39d28159d9a29175089cd9bd4fe32f25c6fb7e473f6` |
| `model-00031-of-00043.safetensors` | 5220125501 | `0312eb9c04dbe5f538efd94a21d1f76266a8cac9ea01250084aa6513657fc5df` |
| `model-00032-of-00043.safetensors` | 5223074621 | `4653d193e28120319fe5b3508ffed537d23f57b8d31b20f3f69371fd569e59b2` |
| `model-00033-of-00043.safetensors` | 5223074621 | `3a6bfc60065324e606082ae8ad68ff403285b24e7a720b3b2274e516a247252a` |
| `model-00034-of-00043.safetensors` | 5226690397 | `b1825ddd7016d3cefea0f13ec78aff33637c68e0eb721cdb12f83104c03b3760` |
| `model-00035-of-00043.safetensors` | 5223074621 | `9b513ca99a0e8403d172df623a4c0fe7ecaaa51e09015d9574efa90bd6414a32` |
| `model-00036-of-00043.safetensors` | 5223074621 | `206ca962082e2c4de968ba4cc82cc1837dccb0b8960f493e04891b281bbfe497` |
| `model-00037-of-00043.safetensors` | 5223074621 | `6ed69fdcd3bd32762ddefae671c7fce7f9b5a212cdbe1aaee64adaa5ef0eef2c` |
| `model-00038-of-00043.safetensors` | 5226690397 | `24a61b540656dc210b3bc3215b1713f0b4bee8b724176a4f5968e24b9540035c` |
| `model-00039-of-00043.safetensors` | 5223074621 | `29e5b40a97edcb91ed6a382b39bbb4d16ce40de2d1ddce2f75a8fd75e0ad609f` |
| `model-00040-of-00043.safetensors` | 5223074621 | `5c850a3950ce68a93a24336ccc417ac660fdbdb84bcc494aa6d57ea5c28246be` |
| `model-00041-of-00043.safetensors` | 5719789284 | `5a6f5791d3f5f9635e58db5a693f68c64c6c9e14357e8386a21e5fd232af032d` |
| `model-00042-of-00043.safetensors` | 4854649316 | `2f80f4a44e4608c6da139eccf2483122ac88a240046872965d546b4fa26ded06` |
| `model-00043-of-00043.safetensors` | 3500776125 | `c5b94d519d323921baacb34b6111e518ce2c36309d06c80fe4e42e3aa9662bc5` |
| `model.safetensors.index.json` | 15504210 | `778baeaf9fbcd351800536dc090ff1edddb72d102472b08de0edd9a52cb96656` |
| `config.json` | 3628 | `eb48f2216645b36f400036fa2d67d8ad6b48233b0f4a1bcb7e99fa6450dad253` |
| `tokenizer.json` | 6367257 | `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b` |
| `tokenizer_config.json` | 801 | `6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547` |
| `quantization_config.json` | 54653012 | `696cdad521cdebea0642a3c22d01c9152dca4e5ccbf209b5e7f2b808f359bd27` |
| `exl3_k_map.json` | 1409 | `4359af687bdce7fccd4fc74a57c2f9154b42053447cdc6e0d1768e68fffbec0f` |
| `chat_template.jinja` | 34813 | `2ed8bc3372c9c68577f232229e78ebfe37a53ae7964694d845533e485ed738e8` |
