<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Golden conditional-head scorer

`golden_score.py` compares a candidate's complete conditional F32 heads with a retained T=0 golden generation. It needs Python 3 and NumPy; the qualified workstation versions are Python 3.12.15 and NumPy 2.5.3. Run from the release root with `PYTHON` set to your Python executable containing NumPy. The scorer accepts caller-supplied capture directories; it has no dependency on a machine-specific corpus path.

The golden reference is the Hugging Face dataset
[anoane/anemone-ds41f1017-golden](https://huggingface.co/datasets/anoane/anemone-ds41f1017-golden): 435 cases
and 66,409 positions, each case a golden capture directory in the contract below, with its full F32 heads
(34.3 GB in all) and its compact reference `topk64.bin` (53 MB in all). Raw benchmark data and capture
observer/provenance artifacts are not bundled. These optional Python tools are separate from the Python-free
release build and inference executable.

```sh
"$PYTHON" tools/golden_score.py \
  GOLDEN_CASE CANDIDATE_CASE \
  --certain-margin=1 --free-token-ids=CANDIDATE_FREE_IDS_JSON --output=NEW_SCORE_JSON
```

The output is create-only. Omitting `--free-token-ids` uses `free_token_ids.json` in the candidate directory when present. The JSON includes per-position metrics, aggregate values and percentile distributions. Generation is greedy, but NLL, perplexity and KL use the ordinary unit-temperature distribution of the full logits. NLL is in nats; aggregate perplexity is `exp(mean NLL)`. These are likelihoods of the golden tokens.

Each capture directory contains:

| File | Contract |
|---|---|
| `metadata.json` | Schema version 1, vocabulary size, generated position count, explicit temperature 0 and alignment hashes/mode |
| `prompt_ids.json` | Complete native input ID array |
| `token_ids.json` | Golden continuation IDs, including a generated EOS when present |
| `conditioning_ids.json` | Actual consumed prompt followed by the golden continuation except its last ID |
| `logits.f32` | Little-endian F32, contiguous `[generated_positions, vocabulary_size]` |
| `native_drawn_ids.json` | Optional native candidate argmax IDs; checked against the full heads |
| `free_token_ids.json` | Optional independent free-generation continuation, used only for first-divergence reporting |

`alignment.mode` is `autoregressive_greedy` for a golden and `teacher_forced` for an aligned candidate. Golden self-comparison accepts the same directory. The alignment object binds `prompt_ids_sha256`, `continuation_ids_sha256` and `conditioning_ids_sha256`. Each hash is SHA256 of the compact ASCII JSON ID array (`json.dumps(ids, separators=(',', ':'), ensure_ascii=True)`, without a newline). The scorer checks complete shapes, finite values, ID ranges, exact conditioning, hashes and vocabulary equality. Producer records must establish that the conditioning witness was actually observed. A declaration or hash alone cannot prove execution.


`anemone capture` (docs/USAGE.md section 10.1) writes candidates in this layout from the engine's own production
path: each case one forced continuation of the golden tokens, every landed row's full F32 head as the sampler read it,
`conditioning_ids.json` the driver's committed history read at the case's last landing, and per row a witness (its
position and input token, the draw the lowest-ID argmax, the draw's logit bits). Its metadata adds a `capture` object
(the executable's SHA-256, the step's rows, placement, map) beside the alignment. `tools/golden/golden_capture_score.py`
scores every case of a capture root, in full or `--compact` mode, and aggregates them by position into one record.

**Checkpoints (v0.0.14-beta).** A golden's case metadata names its checkpoint (`checkpoint`: name, revision, the pack's
bytes, header digest and header SHA-256); a golden without that field is checkpoint 1017's (the public dataset above:
pack header SHA-256 `66f95bda…`, header digest 9828755287288720892). The scorer refuses a capture of another
checkpoint's pack, and a golden whose cases name more than one checkpoint: an original-weight capture's
`pack_header_sha256` must be the golden's; an EXL3 or FITQ map capture records its map's header and the descriptor's
SHA-256, so it is scored only with `--descriptor DESCRIPTOR`, the map's descriptor, whose SHA-256 is the capture's
`descriptor_sha256` and whose `map.native_pack_header_digest` is the golden's header digest. The record names the
golden's checkpoint (`golden_checkpoint`).

`tools/golden/make_golden_root.py` makes a golden root from two `anemone capture` passes on one pack (original weights):
`seed FREE_CAPTURE SEED --pack PACK` turns a `--capture_free=1` pass's free T=0 tokens and logit bits into a root of the
same prompts, and `golden SEED FORCED_CAPTURE ROOT --pack PACK --dataset NAME --checkpoint NAME --revision REVISION`
checks that the logits capture of SEED (`--capture_golden=SEED`) is that greedy generation (each native draw its token,
the draw's logit bits the free run's, each row's lowest-ID argmax its token), then writes ROOT in this contract with its
checkpoint, `topk64.bin`, `index.json`, `MANIFEST.json` and `MANIFEST.sha256`, create-only. Checkpoint 1214's release54
golden (54 cases, 7,969 positions) was made with it; golden 435, which holds its cases, is
published as `anoane/anemone-ds41f1214-golden`.

Candidate row `i` predicts golden ID `i` after the complete prompt and golden IDs before `i`. Free-run logits after a divergent token do not have that conditioning. Record them separately. The R demonstration uses independent cold full-prefix commands and one native draw per command, with a resident model. Its producer checks every actual prefix and every rank before forming the scorer's canonical conditioning witness. This evaluates conditional heads; it does not claim a continuous candidate cache trajectory.

Top-1 ties select the lowest ID. The certain bucket uses a strict golden top-1 minus top-2 logit margin greater than `--certain-margin` (default 1). It reports the bucket's share and agreement within both certain and uncertain buckets. This threshold is a specified margin, not a calibration claim. Free divergence is zero-based in generated-token coordinates; a length mismatch is distinguished from equal completed continuations.

Full F32 data preserves tail probabilities for KL and all vocabulary values for RMS/max deltas. Vocabulary 129,280 requires 517,120 bytes per generated position, or 126.25 MiB for 256 positions. No top-k list plus logsumexp recovers the full-vocabulary KL or the RMS/max errors.

## Compact reference

`--write-compact` writes a golden's compact reference once, and `--compact` scores a candidate against it. The
golden directory then needs `topk64.bin` instead of `logits.f32`; the candidate still supplies its full heads.

```sh
"$PYTHON" tools/golden_score.py GOLDEN_CASE --write-compact=GOLDEN_CASE/topk64.bin
"$PYTHON" tools/golden_score.py GOLDEN_CASE CANDIDATE_CASE --compact --certain-margin=1 --output=NEW_SCORE_JSON
```

`topk64.bin` is little-endian: a 64-byte header, then six arrays, each contiguous over the positions.

| Part | Type | Contents |
|---|---|---|
| header | `8s` + 6 × `u32` + 32 zero bytes | magic `ANEMTOPK`, version 1, top_k (64, or the vocabulary when smaller), positions, vocabulary size, header bytes (64), 0 |
| `top_ids` | `int32 [positions, top_k]` | the highest golden logits first, ties by lowest ID, so `top_ids[i][0]` is the greedy token |
| `top_logprobs` | `float64 [positions, top_k]` | their log probabilities, the full mode's own F64 values |
| `logsumexp` | `float64 [positions]` | the row's maximum plus the log of its max-shifted exponential sum |
| `golden_logprob` | `float64 [positions]` | the golden token's log probability |
| `top1_margin` | `float64 [positions]` | the top-1 minus top-2 golden logit, as the full mode computes it |
| `tail_logprob` | `float64 [positions]` | the log of the probability outside `top_ids`, `-inf` when there is none |

The reader checks the header against the metadata, the size, the ID order, finite values and a total mass of 1 within
1e-9. The candidate's NLL and perplexity, top-1 agreement and the certain share and agreements are the full mode's
exact values. The compact mode adds three of its own:
- `top_k_agreement`: the mean overlap of the golden and candidate top-k ID sets, and how often the golden token is in
  the candidate's top k;
- `kl_top_k_tail`: KL(golden || candidate) over the golden's top-k IDs and one bucket for the rest of the vocabulary.
  It is a lower bound of the full-vocabulary KL, and equals it when top_k covers the vocabulary;
- the per-position rows of both.
The max/RMS logit deltas and the full-vocabulary KL need the full golden heads.

Both modes report top-5 agreement (`top5`, v0.0.14-beta): `golden_top1_in_candidate_top5` (and its percent), the positions
whose golden top-1, the golden token, is among the candidate's 5 highest logits, and `overlap_mean`, the mean share of
the golden's top-5 IDs in the candidate's top 5 (both sets highest first, ties by lowest ID; the compact golden's are
its first 5 top IDs, so the two modes give the same values); per position `golden_top1_in_candidate_top5` and
`top5_overlap`. `golden_capture_score.py` pools them over every position of a capture (`top5`, and per case
`golden_top1_in_candidate_top5`) and gives the KL's distribution over every position, p99 among its percentiles:
`kl_golden_candidate_distribution` (full) or `kl_top_k_tail_distribution` (compact). The earlier fields keep their
names and values.

Both modes report confident flips (`confident_flips`, v0.0.14-beta), the FITQ evaluator's high-confidence flip rate and
the "Confident Flips (p ≥ 0.90)" column of the TensorFold model cards: a position is confident when the golden's top-1
probability (unit-temperature softmax over the full vocabulary, F64; the compact golden's stored value, the same
number) is at least `--confident-probability` (default 0.90, inclusive), and a flip is a confident position whose
candidate top-1 (ties by lowest ID, as the greedy sampler) is another token. `confident_flips` gives
`threshold_probability`, `positions`, `confident_positions`, `flips` and `flip_percent` (flips over confident
positions; null when none is confident); per position `golden_top1_probability`, `confident` and `confident_flip`.
`golden_capture_score.py` pools them over every position of a capture (`confident_flips`, and per case the flips),
with the same option.
