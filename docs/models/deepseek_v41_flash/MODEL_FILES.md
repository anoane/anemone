<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Model files: every format, what it is for, when it is needed

Two files are enough to serve the original weights: `tokenizer.bin`, and either `original.anemone` or the unmodified
Hugging Face folder the weights came in. A quantized split adds that checkpoint's expert files and one `.exl3map`; a FITQ
2.0 folder is added as it is.
Sizes are checkpoint 1214's; how each file is made, with its hashes, is in [MODEL_DATA.md](MODEL_DATA.md).

| File | What it holds | Size | Made by | Needed for |
| --- | --- | ---: | --- | --- |
| Official snapshot (`model-000NN-of-00048.safetensors`, `config.json`, `model.safetensors.index.json`, the tokenizer's files) | The published weights, as downloaded | 510,310,748,806 B (62 files) | DeepSeek; `snapshot_download` | Making the two files below, once; or serving directly, with `--safetensors_dir` |
| `tokenizer.bin` | The tokenizer's tables, compiled | 2,979,103 B | `tools/convert/front_end_tables.py`, from `tokenizer.json`, in seconds | Every command that reads or writes text |
| `original.anemone`, the pack (the default) | The same weights, laid out as the loader reads them, with a digest of every extent | 517,258,440,704 B | `tools/convert/make_pack.py`: 617.7 s to convert, 151.9 s to verify | PP5, TP4_PRO and TP5; the parts of a quantized split that stay original |
| Quantized expert files (`fitq-layer-NN.safetensors`; an EXL3 or A4NX checkpoint's shards) | The routed experts' trellis codes, with their scales (`.srow`, `.scol`) as tensors beside them | 163,080,883,938 B for 1214's hybrid FITQ map, about 4.56 GB a layer | The checkpoint's publisher, or the encoders (`fitq_encode.py`, `fitq_sidecar.py`) | TP4_FITQ, TP4_EXL3, TP4_A4NX, PP5_A4NX |
| FITQ 2.0 folder (`fitq_manifest.json` and its `model-000NN-of-000NN.safetensors`) | The routed experts in FITQ 2.0 codes, one code a matrix, and other matrices the engine reads only with `--fitq2_dense` (its n-gram tables with `--fitq2_tables=1`); no map | 181 GB for 1214's 2.60 bpw folder without its draft and packed n-gram shards; 219.2 GB for the 3.25 bpw one's manifest and shards 4 to 55, 226.3 GB with shards 1 to 3 | The checkpoint's publisher; used as downloaded | PP5_FITQ2, TP4_FITQ2, beside the original pack or folder |
| `NAME.exl3map` | No weights: a pack's tables, and for every byte range the file that holds it | 10,518,176 B (1214's hybrid `fitq.exl3map`) | `make_virtual_pack.py`, from the pack and the expert files | The same quantized splits: it is the file the command names |
| `NAME.exl3map.descriptor.json` | The map's provenance: widths, codebooks, hashes, measured quality | 7,533 B | Written beside the map by `make_virtual_pack.py` | Read at startup. Without it only a map the release lists is served by default |

Files only the converters use, never the engine: the hybrid index (`make_hybrid.py`), `.fitq` encodes,
`.fitqindex` and `.srow` files of a row refit, and `quantization_config.json`. The refit's row scales reach the
engine inside the expert files. The engine also writes files of its own, none of them needed to start: load replicas,
storage and Engram profiles, session snapshots ([USAGE.md](../../USAGE.md)).

## Serving without a pack

```sh
anemone serve --placement=pp5 --model_dir="$DATA" --safetensors_dir="$OFFICIAL"
anemone serve --placement=tp4_fitq --safetensors_dir="$OFFICIAL" "$DATA/tokenizer.bin" "$DATA/fitq.exl3map"
anemone serve --placement=tp4_fitq2 --model_dir="$DATA" --safetensors_dir="$OFFICIAL" --fitq2_dir="$FITQ2"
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
| PP5 | 52.6 s, 52.6 s | 54.7 s |
| TP4_FITQ (1214's hybrid `.exl3map`, the same one) | 46.7 s, 45.9 s | 49.2 s, 48.6 s |

PP5 reads a folder with 16 readers by default (`--reader_threads_per_copy`; one start in a later run: 56.5 s with 12,
61.4 with 8, 69.0 with 4; the pack's table entry is with 4, its default). TP4_FITQ's four loads ran while the
processors were still busy with other work. The first token of a 1,143-token prompt took the same time from both: 0.55 s on PP5, 1.02 to 1.03 s on TP4_FITQ.
