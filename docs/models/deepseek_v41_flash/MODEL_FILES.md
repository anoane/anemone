<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Model files: every format, what it is for, when it is needed

Two files are enough to serve the original weights: `tokenizer.bin`, and either `original.anemone` or the unmodified
Hugging Face folder the weights came in. EXL3 adds that checkpoint's expert files and one `.exl3map`. A FITQ
2.0 folder is added as it is.
Sizes are checkpoint 1214's; how each file is made, with its hashes, is in [MODEL_DATA.md](MODEL_DATA.md).

For extra local copies use [Copies of a model](../../user/STORAGE_PROFILE.md#copies-of-a-model).
`anemone replicas create /srv/model.anemone --parts=engrams --plan=1` previews a sparse copy of the n-gram
rows. Use `--parts=weights` for the rest or omit `--parts` for the entire file. A FITQ 2.0 folder
uses its own manifest and shards. An official safetensors folder must first be converted to a pack.

| File | What it holds | Size | Made by | Needed for |
| --- | --- | ---: | --- | --- |
| Official snapshot (`model-000NN-of-00048.safetensors`, `config.json`, `model.safetensors.index.json`, the tokenizer's files) | The published weights, as downloaded | 510,310,748,806 B (62 files) | DeepSeek; `snapshot_download` | Making the two files below, once; or serving directly, with `--safetensors_dir` |
| `tokenizer.bin` | The tokenizer's tables, compiled | 2,979,103 B | `tools/convert/front_end_tables.py`, from `tokenizer.json` | Every command that reads or writes text |
| `original.anemone`, the pack (the default) | The same weights, laid out as the loader reads them, with a digest of every extent | 517,258,440,704 B | `tools/convert/make_pack.py` | PP5 and TP4_PRO; the parts of a quantized split that stay original |
| EXL3 expert files | The routed experts' trellis codes and scales | Depends on the widths | LibertAIDAI or the [EXL3 encoder](MODEL_DATA.md#encoding-an-exl3-map-of-your-own) | TP4_EXL3 |
| FITQ 2.0 folder (`fitq_manifest.json` and its `model-000NN-of-000NN.safetensors`) | The routed experts in FITQ 2.0 codes, one code a matrix, and other matrices the engine reads only with `--fitq2_dense` (its n-gram tables with `--fitq2_tables=1`); no map | 181 GB for 1214's 2.60 bpw folder without its draft and packed n-gram shards; 219.2 GB for the 3.25 bpw one's manifest and shards 4 to 55, 226.3 GB with shards 1 to 3 | The checkpoint's publisher; used as downloaded | PP4_FITQ2, PP5_FITQ2, TP4_FITQ2, beside the original pack or folder |
| `NAME.exl3map` | No weights: a pack's tables, and for every byte range the file that holds it | Depends on the map (9,857,696 B for the 1017 reference map) | `make_virtual_pack.py`, from the pack and the expert files | TP4_EXL3 |
| `NAME.exl3map.descriptor.json` | The map's provenance: widths, codebooks, hashes, measured quality | Depends on the map | Written beside the map by `make_virtual_pack.py` | Read at startup. Without it only a map the release lists is served by default |

`make_pack.py` took 617.7 s to convert checkpoint 1214 and 151.9 s to verify it.\*

\* outdated: conversion on 14 December 2026, converter version and separate verification date not recorded.

Files only the converters use include the hybrid index (`make_hybrid.py`) and `quantization_config.json`.
The engine also writes files of its own, none of them needed to start: load replicas,
storage and Engram profiles, session snapshots ([USAGE.md](../../USAGE.md)).

`TP4_A4NX`, `PP5_A4NX` and `TP4_FITQ` still exist in this release and will be removed. See [HISTORY.md](../../HISTORY.md).

## Serving without a pack

The paths are examples: `/opt/anemone/data_1214` holds `tokenizer.bin`, `/opt/anemone/data_1214/official` is the 1214 snapshot.
For the FITQ 2.0 starts, `/opt/anemone/data_1214/fitq2` is Morrowmake's 2.60 bpw or AdrienBrault's 3.25 bpw folder.

```sh
anemone serve --placement=pp5 --model_dir=/opt/anemone/data_1214 --safetensors_dir=/opt/anemone/data_1214/official
anemone serve --placement=pp5_fitq2 --model_dir=/opt/anemone/data_1214 --safetensors_dir=/opt/anemone/data_1214/official --fitq2_dir=/opt/anemone/data_1214/fitq2
anemone serve --placement=pp4_fitq2 --model_dir=/opt/anemone/data_1214 --safetensors_dir=/opt/anemone/data_1214/official --fitq2_dir=/opt/anemone/data_1214/fitq2
anemone serve --placement=tp4_fitq2 --model_dir=/opt/anemone/data_1214 --safetensors_dir=/opt/anemone/data_1214/official --fitq2_dir=/opt/anemone/data_1214/fitq2
```

The folder is read, never written. At startup the engine reads the 48 files' headers, checks `config.json`, every
tensor's name, type and shape against the model, and works out where each byte of the pack would come from. The
loader then reads those ranges from the safetensors files with direct I/O, many at once, puts each matrix into
the pack's layout in host memory, and computes the Engram hashing constants itself. What reaches the cards is what the
pack gives: `tools/measure/snapshot_identity.c` compares all 15,794 extents with a converted pack's, byte for byte.

Differences from the pack:

- The folder states no digests, so a damaged download is not noticed extent by extent as a damaged pack is. Check the
  download once against `model-data/official-1214.sha256`. When every extent has been read, startup prints the header
  and tables digests of the pack the folder would convert to, and names the checkpoint if the release knows it.
- Load replicas (`--turbo_load`) are copies of the pack and are not searched.
- Engram rows are read from the safetensors files too, into RAM. Without an `.exl3map` the folder's tables cannot stay
  on disk: where they do not fit in free host memory, startup refuses, and the converted pack serves them from disk.
- `--session_directory` needs the weights' digest. A split that reads every extent (PP5) has learned it by the end of
  the load, and it is the converted pack's: sessions saved from the pack load from the folder, and the other way
  round. A split that reads only some of the weights without a map has none, and startup refuses the directory.
- With an `.exl3map`, the map's original parts come from the folder. The map must have been made from the same
  checkpoint: its own digests are checked as always.

Time from the start of `serve` until `/health` answers, 1M context, every file on one NVMe drive, once with the files'
pages dropped from memory and once again right after. Both ways read the drive directly, so the page cache makes no
difference:

| Split | From the pack | From the folder |
| --- | ---: | ---: |
| PP5 | 52.6 s, 52.6 s\* | 54.7 s\* |

\* outdated: measured with Anemone v0.0.15-beta on 20 December 2026 (checkpoint 1214).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W + 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.15-beta on 20 December 2026 (checkpoint 1214).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** PP5 at 1M, `--reader_threads_per_copy=4` for the pack and `16` for the folder, one NVMe drive.

</details>

PP5 reads a folder with 16 readers by default (`--reader_threads_per_copy`; one start in a later run: 56.5 s with 12,
61.4 with 8, 69.0 with 4; the pack's table entry is with 4, its default).
The first token of a 1,143-token prompt took 0.55 s (2,078 tok/s) from either source on PP5.\*

\* outdated: measured with Anemone v0.0.15-beta on 20 December 2026 (checkpoint 1214).
