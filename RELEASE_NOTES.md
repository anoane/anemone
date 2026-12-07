<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Release notes

## v0.0.10-beta

Anemone v0.0.10-beta adds GPU split TP4_A4NX, an opt-in split that serves the 2.2 bpw A4NX map of
DeepSeek-V4.1-Flash-1017 on the four CMP 170HX with four 1M sessions; TP4_EXL3 batching chosen at startup; concurrent
prefills of one length that share the prefill instead of waiting for each other; and PP5's fast tier, which keeps the
attention pools as the reference's FP4 records and fits twice the 1M sessions. On every split's default the outputs
equal v0.0.9-beta's on fixed T=0 inputs; TP4_A4NX and the fast tier are lossy and say so.

### Changes
- **GPU split TP4_A4NX** (`--placement=tp4_a4nx`, opt-in). TP4_EXL3's engine, recipes and auto-batching on the four
  CMPs over an A4NX map ([codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw](https://huggingface.co/codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw),
  2.2 bits a weight): 4 sessions of 1M fit where TP4_EXL3's 2.9 bpw map fits one. Choosing the split is the map's
  opt-in (no `--exl3_unrated_map`), and a map without A4NX matrices is refused on it. Its defaults are I8X2 decode
  operands (`--exl3_tc_form=1`) and relaxed numerics; it has no exact recipe (exactness=exact is held). It is lossy
  against the 2.9 bpw map: on the 435-case golden corpus at 6 rows, top-1 agreement with the exact reference 93.89 %
  (2.9 bpw: 96.20 %), NLL 0.169101, perplexity 1.184240 (1.0996x of exact; 2.9 bpw 1.0446x). It is a fast split of its
  own, never another split's default. PP5_A4NX is not in this release.
- **A4NX maps.** The engine reads the A4NX codebook (weight format 6: EXL3's bytes, four integer weights a trellis
  state) in every EXL3 kernel family, written from the format's text. `make_virtual_pack.py` writes A4NX maps from an
  A4NX checkpoint, with a version 2 descriptor that names each layer's codebook; mul1 maps keep version 1 and their
  kernels keep their instructions.
- **`--exl3_tc_form`** (experimental, lossy): the decode TC MoE's activations as FP16 (0, the default) or INT8 forms on
  A4NX layers: I8X2 (1, two planes), I8 (2) and I8_SPLIT (3). TP4_A4NX defaults to I8X2, whose golden numbers are within
  noise of FP16 operands' on the 54-case selection (NLL 0.159080 against 0.159054).
- **TP4_EXL3 batches by itself.** A concurrency=balanced serve (the default: no concurrency axis, or
  `--concurrency=balanced`) whose thin fit holds at most 8 sessions asks, before any thread, card or weight is opened,
  how many sessions the concurrency=multiple BATCH set fits (a forked child that runs the fit alone, at 2,048 and at
  1,024 wide rows), and where that is at least the thin count and 2, runs the command again once with that set; a BATCH
  set the command's own knobs refuse holds none (thin steps, no rerun). BATCH serves any count up to 8 (it needed
  exactly 8), and its fit keeps the step graphs out of the budget. `--session_slots=1`, `--concurrency=single`, explicit
  BATCH knobs or a pipeline depth other than 1 keep thin steps. TP4_EXL3's 2.9 bpw map at 1M stays one thin session
  (BATCH fits none); TP4_A4NX at 1M serves 4 on BATCH at 2,048 wide rows. The outputs are the thin steps' (T=0
  identity, Release check).
- **Concurrent prefills share chunks.** Under the shortest-first prompt orders (2 and 3, BATCH's), the prompt with the
  fewest tokens left leads, and the prompts whose tokens left exceed the leader's by at most the smaller of an eighth of
  the leader's whole length and the leader's own tokens left (at least one wide chunk) share chunks round-robin instead
  of finishing one after another, so four 1M prompts sent together get their first tokens together. Every prompt in
  that band has fewer tokens left than every prompt outside it and at most twice the leader's (or one wide chunk more),
  so no prompt takes a chunk ahead of one with fewer left outside its band (`--prefill_order_wait` still gives the
  oldest prompt one step after 16 in a row of others, as before): a prompt with under half as many tokens left still
  goes first, and a later prompt with over twice a nearly finished one's tokens left waits for it. `--prefill_order=4`
  keeps v0.0.9-beta's order 3 with its serial ties. Outputs are unchanged.
- **PP5's fast tier.** `--attention_pool_fp4=1` keeps each attention pool entry as the reference's 288-byte FP4 record
  (E2M1 codes and an E4M3 scale per 16 dims, rounded as the reference rounds them) in place of 1,024 bytes of FP16, so
  about twice the sessions fit: 12 of 1M on PP5's R5 layout where FP16 pools fit 6. It is lossy (the 435-case golden
  corpus at noise, dNLL +0.00029 with a standard error of 0.00050; at 1M context +0.0044 nats a token, about +0.4 %
  perplexity) and off by default; `--exactness=fast` on PP5 turns it on, with the PR layout under `--focus=prefill` (8
  sessions of 1M) and the depth-8 recipe's L4 under `--concurrency=multiple` (12 sessions). With the knob off the
  program is v0.0.9-beta's.

### Measured
Measured on the reference machine (the comparison matrix's V13) against v0.0.9-beta's release executable (SHA-256 prefix
df0a13c1). The rows that run BATCH (TP4_A4NX's, TP4_EXL3's documented command at 65,536 x 8, short prompts arriving into
a long one and prompts arriving into a nearly finished one) ran on the release branch's pre-fix executable (prefix
abdc7836, source 7d46f800, before the two thin TP fixes, the first two under Fixes) on 3 Dec 2026, v0.0.9-beta's beside
them. The PP5 rows and TP4_EXL3's 1M row ran on 2 Dec 2026 on the release branch's earlier executable (prefix cc50b71f,
source dfb94b3a), built before the last fixes: its code differs from the pre-fix executable's in two functions, the
prompt tie band, which their prompt orders (0 and 1) never read, and the fit oracle's answer to a BATCH set the command
refuses, and its help text differs ([VALIDATION.md](docs/VALIDATION.md)). The release executable (prefix 07c85f5e)
is built from the pre-fix executable's source with the two thin TP fixes (source f4d79d13); its own rows are the Release
check's of 7 Dec 2026. PP5 at 1M context with `--session_slots=max`, each profile a plain serve of its own defaults,
v0.0.9-beta's release executable run first (13:14 UTC) and last (16:23 UTC) in the same window. The 256K, 4 x 128K and
1M cells are one run each (the 1M decode over 1,024 tokens, a decode's rate its tokens over its own wall); Fraser cells
are medians of 3 (thinking off, T=0, 2,048 tokens; C4 and above the median of 3 batches' tokens over their wall, the
first token the median over their streams). The CMPs ran at their 150 W limit. Outputs were identical to v0.0.9-beta's
on 3 fixed Fraser T=0 requests on every default row (the Release check).

| PP5, 1M sessions, `--session_slots=max` | v0.0.9-beta, first / last | default (R5) | `--focus=decode` (L4) | `--focus=prefill` (Z8) |
| --- | ---: | ---: | ---: | ---: |
| Sessions of 1M at startup | 6 / 6 | 6 | 6 | 6 |
| 256K prefill, one cold needle (tok/s) | 4840 / 4794 | 4793 | 4364 | 5009 |
| 256K decode after it (tok/s) | 88.5 / 88.9 | 90.9 | 98.2 | 91.1 |
| 4 x 128K prefill at once, all (tok/s) | 4781 / 4770 | 4767 | 4447 | 4873 |
| 4 x 128K decode at once, all (tok/s) | 267.1 / 286.1 | 279.0 | 296.5 | 272.7 |
| 1M prefill, one cold needle (tok/s) | 4377 / 4382 | 4375 | 3691 | 4961 |
| 1M decode after it, 1,024 tokens (tok/s) | 87.2 / 89.7 | 89.4 | 88.8 | 88.4 |
| Fraser C1 (tok/s, median of 3) | 171.5 / 177.5 | 173.8 | 179.9 | 175.4 |
| Fraser C1 first token (ms) | 1516 / 1519 | 1527 | 1355 | 1496 |
| Fraser C4, all (tok/s, median of 3 batches) | 431.5 / 429.5 | 440.6 | 437.4 | 409.6 |
| Fraser C4 first token (ms) | 4568 / 4581 | 4591 | 4173 | 4704 |
| Fraser C6, all (tok/s, median of 3 batches) | 453.0 / 444.9 | 445.1 | 455.1 | 442.7 |
| Fraser C6 first token (ms) | 6130 / 6174 | 6094 | 5762 | 6479 |
| Three short Fraser prompts arriving 5/15/25 s into a 262K prefill, two repetitions: the short prompts' first token, median / worst, then the long prompt's first token | first run: 5.2 and 4.6 / 5.4 and 5.6 s, long 75 and 74 s; last run: 5.2 and 4.5 / 5.5 and 5.5 s, long 75 and 74 s | 5.2 and 4.6 / 5.5 and 5.4 s, long 75 and 74 s | 4.9 and 4.6 / 5.2 and 5.2 s, long 75 and 74 s | 5.6 and 4.7 / 5.9 and 5.6 s, long 84 and 82 s |

PP5's fast tier (`--exactness=fast`, lossy: the FP4 attention pool records), in the same window, against the default.
"Every session at once" is Fraser with as many streams as the serve has sessions (3 batches). On each fast serve, with
every other session streaming Fraser, the last session took a cold 1M needle and found its five keys.

| PP5's fast tier, 1M sessions, `--session_slots=max` | default (R5, FP16 pools) | `--exactness=fast` (R5) | `--exactness=fast --focus=prefill` (PR) | `--exactness=fast --concurrency=multiple` (L4, depth 8) |
| --- | ---: | ---: | ---: | ---: |
| Sessions of 1M at startup | 6 | 12 | 8 | 12 |
| 256K prefill, one cold needle (tok/s) | 4793 | 4459 | 6618 | 4083 |
| 256K decode after it (tok/s) | 90.9 | 94.3 | 85.9 | 89.3 |
| 4 x 128K prefill at once, all (tok/s) | 4767 | 4434 | 6300 | 4163 |
| 4 x 128K decode at once, all (tok/s) | 279.0 | 283.6 | 228.2 | 266.1 |
| 1M prefill, one cold needle (tok/s) | 4375 | 4128 | 6558 | 3485 |
| 1M decode after it, 1,024 tokens (tok/s) | 89.4 | 88.1 | 80.1 | 74.5 |
| Fraser C1 (tok/s, median of 3) | 173.8 | 170.8 | 158.5 | 165.5 |
| Fraser C1 first token (ms) | 1527 | 1607 | 1474 | 1423 |
| Fraser C4, all (tok/s, median of 3 batches) | 440.6 | 411.9 | 361.2 | 440.5 |
| Fraser C4 first token (ms) | 4591 | 4844 | 5029 | 4290 |
| Fraser C6, all (tok/s, median of 3 batches) | 445.1 | 435.5 | 411.7 | 452.4 |
| Fraser C6 first token (ms) | 6094 | 6398 | 6710 | 5694 |
| Fraser C8, all (tok/s, median of 3 batches) | - | - | - | 455.5 |
| Fraser C8 first token (ms) | - | - | - | 7148 |
| Fraser with every session at once, all (tok/s) | - | 456.8 | 415.9 | 465.4 |
| Fraser with every session at once, first token (ms) | - | 10932 | 8978 | 10012 |

`--concurrency=multiple` (pipeline depth 8), PP5 at 1M with `--session_slots=max`, Fraser T=0 streams as above:

| PP5 `--concurrency=multiple`, 1M sessions | v0.0.9-beta (depth 8) | v0.0.10-beta (depth 8) |
| --- | ---: | ---: |
| Sessions of 1M at startup | 6 | 6 |
| Fraser C4, all (tok/s, median of 3 batches) | 436.5 | 445.7 |
| Fraser C4 first token (ms) | 4106 | 4048 |
| Fraser C6, all (tok/s, median of 3 batches) | 452.0 | 454.7 |
| Fraser C6 first token (ms) | 5548 | 5413 |
| Fraser C8, all (tok/s, median of 3 batches) | 398.5 | 390.5 |
| Fraser C8 first token (ms) | 5628 | 5817 |

Four 1M sessions at once (the pre-production check: four cold ~1M-token needles sent together, then 256 tokens each at
once); TP4_A4NX's default runs them on BATCH at 4 sessions, chosen at startup. A prompt's first token is its first
turn's wall from the common send.

| 4 x 1M at once | PP5, v0.0.9-beta | PP5, v0.0.10-beta | TP4_A4NX, v0.0.10-beta |
| --- | ---: | ---: | ---: |
| Sessions of 1M at startup | 6 | 6 | 4 |
| Four 1M prompts at once: prefill, all (tok/s) | 4,408 | 4,395 | 3,808 |
| Each prompt's first token, median / worst (s) | 928 / 928 | 931 / 931 | 1075 / 1075 |
| Decode after it, all (tok/s) | 285.8 | 275.1 | 243.7 |
| Needles found | 4 of 4 | 4 of 4 | 4 of 4 |

PP5's 4 x 1M decode (256 tokens a session, about 3.7 s) differs within run-to-run variation: v0.0.9-beta's release
executable decoded the same test at 266.8 tok/s in all on 1 Dec 2026 (its release notes) and at 285.8 in this window.
The PP5 default runs v0.0.9-beta's kernels (the same SASS) and settings, with the same outputs.

TP4_EXL3's 2.9 bpw map at 1M fits one thin session (BATCH fits none, so the serve keeps thin steps):

| TP4_EXL3, 2.9 bpw map, 1M | v0.0.9-beta | v0.0.10-beta |
| --- | ---: | ---: |
| Sessions of 1M at startup | 1 | 1 |
| 1M prefill, one cold needle (tok/s) | 3717 | 3713 |
| 1M decode after it, 1,024 tokens (tok/s) | 93.6 | 95.4 |
| Fraser C1 (tok/s, median of 3) | 224.7 | 230.3 |
| Fraser C1 first token (ms) | 1471 | 1466 |

Short prompts arriving into a long one (65,536 tokens x 8 sessions, on BATCH: a 52,905-token prompt, then three short
Fraser prompts sent 2, 6 and 10 s into its prefill, two repetitions; the short prompts' first tokens, then the long
one's, v0.0.9-beta's in brackets): TP4_EXL3's documented command (prompt order 0) 3.4, 11.9 and 12.7 s, the long 26.8 s
(3.4, 13.7 and 13.9 s, the long 27.9 s); 3.5, 13.7 and 13.9 s, the long 28.0 s (3.5, 13.7 and 13.9 s, the long 28.0 s);
TP4_EXL3 with its defaults at `--session_slots=8` (auto-batched, order 3) 1.8, 1.9 and 1.8 s, the long 22.2 s; 1.8, 1.9
and 1.8 s, the long 22.3 s; TP4_A4NX's documented command 1.8, 1.8 and 1.7 s, the long 20.0 s; 1.7, 1.8 and 1.6 s, the
long 20.0 s. The later short prompts' texts depend on the rows they share a step with, on both executables.

Prompts arriving into a nearly finished one (BATCH's order 3: a long prompt with few tokens left when a second prompt of
its length and a short one arrive; first tokens from their arrival; in brackets the release branch's earlier executable,
prefix cc50b71f, whose band compared whole lengths): TP4_A4NX at 1M with its defaults, 548,666-token prompts with 59,194
left and a 45,688-token prompt: the nearly finished prompt 28.7 s (46.2), the short one 13.4 s (13.4), the second long
one 167.7 s (167.9); 1,022,968-token prompts with 39,928 left and a 45,687-token prompt: 20.1 s (25.8), 24.8 s (37.9),
293.8 s (293.4). TP4_EXL3 with its defaults at 65,536 x 8, 52,909-token prompts with 5,357 left and a 6,917-token
prompt, two repetitions: 2.5 and 2.5 s (5.4 and 5.5), 5.5 and 5.5 s (8.8 and 8.9), 21.2 and 21.3 s (21.2 and 21.3).
Before the short prompt's first chunk the earlier executable had prefilled 55,296 tokens (TP4_A4NX's 1,022,968-token
pair) and 11,264 (TP4_EXL3) of the second long prompt; the pre-fix executable none.

Fraser T=0 at 512K (`--context_tokens=524288`, 11 sessions), 1 user, 10 repetitions, the earlier executable and
v0.0.9-beta's one after the other: median 178.9 tok/s (best 183.8) against 175.1 (best 184.1).

The documented balanced commands at 65,536 tokens x 8 sessions with the 5-6 Nov protocols (the README's tables; the
matrix's V13 gives every cell):

| Documented balanced command, 65,536 tokens x 8 sessions | TP4_EXL3, v0.0.9-beta | TP4_EXL3 | TP4_A4NX | PP5, v0.0.9-beta | PP5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Donor C1 structured (tok/s) | 315.7 | 315.5 | 375.6 | 247.6 | 247.6 |
| Donor C1 code (tok/s) | 228.0 | 227.5 | 276.3 | 190.7 | 190.6 |
| Donor C1 prose (tok/s) | 159.7 | 160.8 | 196.5 | 129.6 | 129.6 |
| Donor C8 structured, all (tok/s) | 865.8 | 865.9 | 995.0 | 805.9 | 806.2 |
| Donor C8 code, all (tok/s) | 598.3 | 598.1 | 739.0 | 547.4 | 547.4 |
| Donor C8 prose, all (tok/s) | 464.9 | 468.6 | 592.7 | 420.7 | 422.5 |
| Strict cold prefill, nine requests (tok/s) | 3160.0 | 3166.0 | 3713.0 | 4016.0 | 4006.0 |
| Fraser C1 per stream (tok/s) | 233.1 | 228.9 | 267.9 | 180.4 | 175.1 |
| Fraser C1 end to end (tok/s) | 196.0 | 192.8 | 224.6 | 158.7 | 154.5 |
| Fraser C1 first token (ms) | 1622.1 | 1622.2 | 1426.0 | 1509.1 | 1502.8 |
| Fraser C4, all, end to end (tok/s) | 301.5 | 303.4 | 373.1 | 422.6 | 435.4 |
| Fraser C4 first token (ms) | 6366.1 | 6368.8 | 5554.9 | 4530.3 | 4540.6 |
| Fraser C8, all, end to end (tok/s) | 359.0 | 362.5 | 438.1 | 453.4 | 453.7 |
| Fraser C8 first token (ms) | 12663.8 | 12631.7 | 11105.8 | 7501.3 | 7512.1 |
| Start to serving, median of the starts (s) | 31.4 | 31.4 | 46.5 | 19.2 | 19.2 |

TP4_A4NX's start (`--session_slots=8 --concurrency=balanced`) ran again once on BATCH (ready in 46.5 s, both starts);
its A4NX map read from one NVMe copy (no replica), where TP4_EXL3's 2.9 bpw map read from two.

Thin TP serves with several sessions, `--prefill_prompt_chunks=1` (the default) against `--prefill_prompt_chunks=0` (in
brackets), TP4_A4NX's 2.2 bpw map at 65,536 tokens with `--card_memory_kept_free_mib=1024` (40 thin sessions, every step
graph kept; the default resolves 42), Fraser T=0 streams of 2,048 tokens (tokens over the batch's wall from its first
send: the median of 3 batches sent at once, the mean of 2 sent 3 s apart; the 90th-percentile first token over their
streams), measured in R&D on 7 Dec 2026 on an executable of the later development line with the same prompt-chunk
scheduling: eight streams sent at once, 216.5 tok/s in all (216.5), the 90th-percentile first token 10.47 s (10.41 s),
24 of 24 streams giving their single-session text (24 of 24); eight streams sent 3 s apart, 216.2 tok/s in all (178.9),
the 90th-percentile first token 1.70 s (16.23 s), 16 of 16 (2 of 16). On the pre-fix executable (prefix
abdc7836, source 7d46f800, before these two fixes) with both fixes' knobs, the streams of two staggered batches of 8 at
42 sessions each gave their single-session text (16 of 16; 2 of 16 with the launch knob alone); the Release check
of 7 Dec 2026 gives the release executable's own rows.

### Fixes
- **TP splits running eager stopped with a launch failure.** With `--step_graphs=0`, or once a card's step graphs fill
  its memory (the startup says `step graphs: full on card ...`), the step thread enqueued each card's eager launches one
  card after another: a card's launch queue filled, its enqueue blocked, and the next card's part of a collective was
  never enqueued (`CUDA_ERROR_LAUNCH_FAILED` at the exchange's deadline). TP4_A4NX's defaults at 65,536 tokens with
  `--session_slots=max` (42 thin sessions, card 0's graphs full) stopped this way, as did TP4_EXL3 and TP4_A4NX at
  65,536 tokens with `--step_graphs=0`. Startup now starts a launch thread a card (`--tp_parallel_launch=1`'s: the same
  launches on each card in the same order, the same outputs) whenever a TP split runs segments eager; a split whose
  graphs all fit keeps the step thread's launches.
- **A thin TP serve's T=0 outputs depended on when its prompts arrived.** On a TP split running thin steps with more
  than one session, a prompt that arrived while other sessions decoded had its prefill chunks in their decode steps, in
  the thin program's forms, so its T=0 text was not the one it gives alone: of 16 Fraser streams sent 3 s apart to
  TP4_A4NX at 65,536 tokens, 2 gave their single-session text. Such serves now keep prompt chunks out of the decode
  steps (`--prefill_prompt_chunks=1`, PP5's default since v0.0.9-beta), also where `--session_slots=max` resolves to
  several sessions: 16 of 16. A request served alone gives the same text either way; BATCH keeps its own steps.
- **TP4_EXL3 served several sessions one at a time by default.** A serve without axis flags ran its thin recipe whatever
  the session count (v0.0.9-beta's Limits: eight structured donor streams at 65,536 x 8 gave 309.6 tok/s in all, as one
  stream at a time), and `--concurrency=multiple` ran BATCH only at exactly `--session_slots=8`. BATCH now serves any
  count up to 8 (`--session_slots=max` taking the fit's count up to 8, the fit keeping BATCH's step graphs out of the
  session budget), and a concurrency=balanced serve (the default) takes it by itself (Changes).
- **Prompts of one length were prefilled one after another** under BATCH's shortest-first orders: in R&D, four 1M
  prompts sent together on the A4NX map finished at 292, 583, 874 and 1,163 s (order 2; order 3's worst 1,162.7 s);
  they now share chunks and get their first tokens together (the band on tokens left, Changes).
- **The native usage** named `--prefill_order` values 0 to 3 only and order 2 "prompts one at a time"; it names 4 and
  the band of prompts with about as many tokens left, and lists `--attention_pool_fp4`.
- **`make card_tests` as written** stopped at the first card test that needs one visible card (the image-routing,
  index-select-split, vision and vision-merge tests refuse more): those four now run on each CMP 170HX and RTX PRO 6000 alone, as the trunk
  tests do, plainly and under compute-sanitizer.

### Upgrade from v0.0.9-beta
Replace the executable. The model data, the 2.9 bpw EXL3 map and its descriptor and the storage profiles of
v0.0.9-beta are unchanged, and its documented commands parse and give the same outputs on fixed T=0 inputs. Three
defaults change how a serve runs, not what a request sent alone answers, and one axis value changes its answers:
- A TP4_EXL3 serve with concurrency=balanced (the default: no concurrency axis, or `--concurrency=balanced`) whose thin
  fit holds 1 to 8 sessions now runs again once on BATCH where BATCH fits at least the thin count and 2 (a line says so
  at startup). `--concurrency=single`, `--pipeline_steps=2` or `--session_slots=1` keep v0.0.9-beta's thin steps.
- Prompts with about as many tokens left share chunks under prompt orders 2 and 3; `--prefill_order=4` gives
  v0.0.9-beta's order 3 on the BATCH recipe.
- A TP serve on thin steps with more than one session keeps prompt chunks out of the decode steps
  (`--prefill_prompt_chunks=1`), so a prompt arriving while others decode gets the text it gets alone;
  `--prefill_prompt_chunks=0` keeps the former mixed steps. The snapshot identity holds the knob's resolved value, so
  such a serve's saved sessions (`--session_directory`) are removed and recomputed, not reused, when its slot count
  moves between one and several; so are those a v0.0.9-beta serve of several slots saved.
- PP5's `--exactness=fast`, an empty set in v0.0.9-beta (its balanced tuple), now takes the lossy FP4 pool records
  (`--attention_pool_fp4=1`) and, with `--focus=prefill`, the PR layout, whose outputs differ (Limits);
  `--exactness=balanced`, or no exactness axis, gives v0.0.9-beta's outputs.
TP4_A4NX needs an A4NX map, made from the A4NX checkpoint with `make_virtual_pack.py`
([MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md)); PP5's fast tier needs nothing new.

### Limits
- Beta software. The exact profile stays bounded to one session of 512 tokens. Vision is experimental.
- **TP4_A4NX is lossy and opt-in.** Its map holds 2.2 bits a weight: on the 435-case golden corpus at 6 rows its top-1
  agreement with the exact reference is 93.89 % (the 2.9 bpw map's TP4_EXL3: 96.20 %) and its perplexity 1.0996x of
  exact (1.0446x). Its outputs are not TP4_EXL3's. It has no exact recipe, and its rows are TP4_EXL3's recipes measured
  on the A4NX map (1-2 Dec 2026); its golden numbers were captured on an R&D build of the same kernels.
- **PP5's fast tier is lossy.** The FP4 pool records cost +0.0044 nats a token at 1M context (about +0.4 % perplexity),
  at noise on the golden corpus; under `--focus=prefill` the PR layout changes which layers the PRO holds, so its
  outputs differ again (native PRO arithmetic). The fast base's single-session rate is below the default's (Measured).
- **Auto-batching restarts the command once.** A TP4_EXL3 or TP4_A4NX serve that takes BATCH by itself runs its first
  start up to the thin fit, then executes the command again with the BATCH set; the first start's work before the fit
  (about 1 s here) is spent twice, and a start at 2,048 wide rows loads larger programs and graphs. The decision uses
  the same fit as BATCH's own. A BATCH set the command's own knobs refuse (the BATCH row's `--prefill_order=3` with
  `--prefix_reuse_exact`, `--session_fork` or `--prefill_prefix_stable`) holds none: thin steps, no rerun. A late,
  failed or crashed fit oracle leads to the BATCH rerun all the same, which checks its own fit and runs the command a
  third time with thin steps where BATCH is refused or holds fewer than its floor; a line says so at each step.
- `--prefill_order=4` (serial ties) applies only with the TP4_EXL3 and TP4_A4NX BATCH recipe; `--prefill_order=2`
  elsewhere now shares chunks among prompts with about as many tokens left, and no knob gives v0.0.9-beta's serial ties
  for it.
- The README's comparison tables give Anemone's columns as measured on 2-3 Dec 2026 with the documented commands and the
  5-6 Nov protocols, the CMPs at 150 W (the 6 Nov runs set 180 W); the peers keep their dates.
- Carried from v0.0.9-beta: the 2.68 bpw EXL3 map serves only on `--exl3_unrated_map=1` and its default at 1M (2 x 1M)
  is unmeasured; TP4_PRO serves at most 6 sessions and 1.5M session tokens and refuses a start whose card 0 keeps under
  1280 MiB after the arenas (the table in v0.0.9-beta's Limits); the default recipe's Fraser C1 first token is above
  v0.0.8-alpha's; 18 static-analysis findings known since v0.0.8-alpha remain in the quality-check programs under
  `tests/check_cases/quality/`.

### Known debts (for v0.0.11)
- `anemone generate` should exit with a failure status after a device error (it exits 0 today).
- TP4_PRO's fault when card 0 keeps under about 1 GiB after the arenas: under compute-sanitizer a trap in the kernel
  `exact_ring` at its status check after the ring. Its cause is not known yet; TP4_PRO's cap (6 sessions, 1.5M session
  tokens) and its floor (1280 MiB) keep a serve out of it, as in v0.0.9-beta.
- BATCH serves at most 8 sessions (its round table): a TP4_EXL3 or TP4_A4NX serve whose thin fit holds more than 8
  stays on thin steps (TP4_A4NX at 512K and shorter contexts, the 2.9 bpw map at 64K). BATCH should take any count.
- The auto-batching decision runs a forked child for the BATCH fit and then executes the command again; an in-process
  re-resolve of the options would avoid the second start's cost (about 1 s here, 3.5 s more for the 2,048-row load and
  graphs) and the internal environment word.
- A BATCH-only knob (for example `--batch_step_us`) on a TP4_EXL3 or TP4_A4NX serve without `--concurrency=multiple` is
  refused at parse ("BATCH's own: give --batch_rows"), as in v0.0.9-beta, even where the serve would run again on
  BATCH; give `--concurrency=multiple` with it. The auto-batching rerun should take such a knob.
- The draft block is fixed per recipe (5 by default, 7 an option); it should adapt to the session's measured
  acceptance.
- PP5's fast tier is measured on its balanced, focus=prefill and concurrency=multiple rows; its concurrency=single,
  focus=decode and multiple-with-a-focus rows run the same settings unmeasured.
- The PR layout (`--exactness=fast --focus=prefill`) changes which layers the PRO holds, so its outputs differ from the
  FP4 records' golden capture on L4; its own golden capture is to do (R&D: -0.0002 ± 0.0005 nats against FP16 pools).
- PP5_A4NX (the CMP layers in A4NX, the PRO's layers in the original FP4) is not in this release.
- A stale `ANEMONE_CONCURRENCY_AUTO` in the environment (the auto-batching rerun's internal word, which the engine
  unsets before it runs again) makes every command but `help` refuse ("axes refused: ANEMONE_CONCURRENCY_AUTO is
  internal to a concurrency=balanced serve's rerun ...: unset it"); only generate, capture and serve should read it.
- Carried from v0.0.9-beta: the served-count refusal's exit status and second line; the pipeline schedule knobs' silence
  where they are inert; the side-copies mailbox's failure line; a side download's reader registration; the index scan's
  card test of a four-row group of one session; a card worker's drain after a pipeline failure; the two benchmark-harness
  items of v0.0.8-alpha's hot-path proof.

### Release check
The release executable (SHA-256 prefix 07c85f5e, source f4d79d13, the pre-fix executable's source with the two thin
TP fixes) was checked on the reference machine before the tag, on 7 Dec 2026.
- **CPU:** at the release source every part of `make check` passed, 11 of 11 (14 of 14 steps with the prelude,
  the release build and the reproducibility comparison; clang-tidy 0 findings over 2,306 runs on 770 files; cppcheck
  770, 768 and 768 files), with no archived file changed; the server-profile parser
  check passed 8 of 8.
- **Repro:** a fresh build of the release source with the BUILD.md commands gives the SHA-256 above
  (`07c85f5ea2c1b43ca199298c9ea8ee287fc98ce854f44f1314e333159ce99bb2`) in each of two trees.
- **P-asm** against the pre-fix executable: 790 of 827 functions identical, 37 differ, 2 only in the release executable
  (`step_launchers_start` and `server_close`, unchanged in source and inlined in the pre-fix executable);
  `stepping_thread` and the flight functions are identical; `card_worker` and `card_tables` differ in layout alone, and
  `step_submit`, its source unchanged, in register allocation, instruction order and branch layout.
- **Card tests:** the release build's share of `make card_tests`, 63 of 63 programs (the debug, profile and
  compute-sanitizer shares: the pre-fix executable's check below).
- **Golden:** the 54 release prompts on PP5 give the pre-fix executable's tokens, 54 of 54 at L4 and 54 of 54 on the
  fast tier.
- **Identity:** TP4_A4NX at 65,536 x max, 8 of 8 C1 and two staggered batches equal to C1 (8 of 8 each); with
  `--step_graphs=0` it serves the same tokens. TP4_EXL3 2.9 bpw, 8 of 8 C1 equal to the pre-fix executable run with
  `--tp_parallel_launch=1 --prefill_prompt_chunks=1`, its staggered batch equal to C1. Against the pre-fix executable:
  PP5 Fraser at T=0 3 of 3 and the image prompt (also equal to v0.0.9-beta), TP4_PRO 3 of 3, TP4_EXL3 3 of 3, TP4_EXL3
  at 65,536 x 8 7 of 7 (BATCH 8) and TP4_A4NX at 1M 7 of 7 (BATCH 4). The measured TP rows (TP4_A4NX's four 1M prompts
  and its command at 65,536 x 8, TP4_EXL3 at 1M and its command at 65,536 x 8) start with their measured runs' step
  graphs on every card, none full (no launch thread); TP4_EXL3 at 1M and both commands at 65,536 x 8 give their measured
  requests' tokens again, served cold.
- **1M prefill and decode:** PP5 balanced, single runs on 7 Dec 2026 while a build of another branch still ran on the
  CPU: 1M prefill 4,368.9 tok/s and decode 92.6 tok/s (v0.0.9-beta's release executable on 2 Dec 2026, first and last in
  the Measured window: 4,377 and 4,382 tok/s, 87.2 and 89.7 tok/s); four 1M prompts, prefill 4,382.2 tok/s, first turns
  in 933.7 s, decode 260.9 tok/s over a 3.9 s window (v0.0.9-beta's recorded runs 266.8 to 285.8 tok/s), needles 4 of 4.

The pre-fix executable (SHA-256 prefix abdc7836, source 7d46f800) was checked on the reference machine on 2 and 3 Dec
2026; its rows stand as measured.
- **CPU:** every commit since v0.0.9-beta built fresh in release, debug, thread and profile with the kernels (1,245
  programs and kernel modules at its source), with no diagnostic, every goal made and the tree clean. At every
  code commit the host tests of what this release changes pass (38 programs: the axes, session fit, split, split-card,
  program dump, descriptor, A4NX, EXL3, plan, attention, prompt-order, parser and fuzz tests), and so do the python
  tests (the axis registry, golden scoring, map producer, oracle, structural and slot-width tests) at every commit. At
  its source every part of `make check` passed: the lints, the header check (3 x 292), cppcheck and clang-tidy
  in the three hook combinations with nothing found, the layering, the no-model and second-model builds, every host
  suite in the four builds (736 runs), the python tests, the release audit and the self test. The check cases hold
  v0.0.8-alpha's 18 findings and no new one. The executable built fresh at that source (SHA-256 prefix
  abdc7836) is the one the identity rows, the TP4_A4NX rows, the TP4_EXL3 and TP4_A4NX documented commands at 65,536 x 8
  and the prompt-arrival tests ran on (Measured). Every documented serve command passes the parser (8 of 8, the TP4_A4NX
  profile with its map among them).
- **Kernels:** every function of v0.0.9-beta's 122 release kernel modules (869) has the same SASS in the pre-fix
  executable's, instruction for instruction, the mul1 EXL3 entries among them; the 267 new functions are the A4NX
  entries, the INT8 forms and the FP4 pool records' entries. The EXL3 modules are byte-identical to the R&D build's that
  captured the A4NX map's golden numbers, and every kernel function (1,136) is the same as in the executable the PP5
  rows ran on.
- **P-asm** (the hot-path assembly comparison, VALIDATION.md) against v0.0.9-beta's release executable: of the hot set
  and its closure, card_worker and the encoder's two entries are identical; the 37 names that differ (38 functions, two
  of them named `file_read`) are named there: 14 in layout alone, 18 in field offsets alone (each command's record grew
  by 8 bytes for the prompt tie band's turn), one in offsets and registers, two in instruction order with their sources
  unchanged, and three by intended code (the scheduler's `prompt_head` and `flight_taken_off`, the EXL3 descriptor's
  file reader). Against the executable the PP5 rows ran on, two functions differ in code, `prompt_head` (the tie band)
  and `main` (the fit oracle's child); 816 others differ in addresses alone and 21 are identical.
- **Card tests:** `make card_tests` as written, each build's share in its own window: release 63 of 63 plain at its
  source; profile 63 of 63 plain, the one-card trunk tests on each CMP alone and the four one-card vision,
  image-routing and index tests on every card alone, the compute-sanitizer pass over the profile build (63 programs in
  77 runs, each with 0 errors) and the debug share at the branch's earlier commits, whose kernels and card tests are
  its source's (no kernel or card-test source changed since): debug 63 of 63 once the two EXL3 TC forms card tests'
  job tables stop at their capacity (a test-only fix in the release source; before it the debug
  `ds41f_exl3_tc_forms_card_test` stopped on an AddressSanitizer read one record past a full job table, on the slabs of
  this release's A4NX cases; the engine is unaffected), the two fixed programs also passing in release and profile and
  under compute-sanitizer (2 runs, each with 0 errors).
- **Identity:** on the pre-fix executable, three fixed-nonce Fraser T=0 requests at 524,288 tokens a session against
  v0.0.9-beta's release executable: PP5's default (and the image chat golden request's answer), `--focus=decode`,
  `--focus=prefill` and `--concurrency=multiple`, TP4_PRO and TP4_EXL3 (2.9 bpw, thin) 3/3 each. TP4_EXL3 at 65,536 x 8
  with its defaults (the serve printed `concurrency=balanced: BATCH serves 8 sessions` and reran once) gives the same
  whole texts as v0.0.9-beta's serve and as the previous build's: three nonces one after another and four at once, 7 of
  7. TP4_A4NX at 1M with its defaults (BATCH at 4 sessions) gives the previous build's texts, 7 of 7, which equal the
  A4NX R&D build's. The FP4 pool on the 54-case golden selection at R = 6: the default equals v0.0.9-beta case by case
  (54 of 54); `--exactness=fast` equals the storage's R&D capture (54 of 54).
- **Fit oracle:** a TP4_EXL3 serve at 65,536 x 8 whose own knobs refuse the BATCH set (`--prefix_reuse_exact=1` or
  `--session_fork=1`, with `--prefill_first=1` so that its thin steps parse at 8 sessions) printed `BATCH holds 0 (its
  fit oracle, 0 at --wide_rows=2048), under its floor of 8: thin steps, no rerun` and no refusal, and served after one
  start (36.4 s); the release branch's earlier executable (prefix cc50b71f) printed the oracle child's refusal, ran the
  command again with the BATCH set, which refused it, and a third time with thin steps (38.4 s).
- **1M sessions, Fraser, speed:** the Measured tables: the PP5 rows and TP4_EXL3's 1M row on the release branch's
  earlier executable (prefix cc50b71f, 2 Dec 2026), the rows that run BATCH on this one (3 Dec 2026), v0.0.9-beta's
  release executable run first and last in the PP5 window and beside TP4_EXL3's documented command.

## v0.0.9-beta

Anemone v0.0.9-beta is the first beta: a faster PP5 for long prompts and for several users at once, with the same
outputs. The indexer's scan of the compressed keys runs nearly twice as fast, and the per-card pipeline gains a schedule
for layouts that hand rows back to an earlier card, with two new layouts (R5 and Z8) and v0.0.8-alpha's L4 chosen by the
axis flags. Every measured change is the same bits: on fixed T=0 inputs the outputs equal v0.0.8-alpha's.

### Changes
- **PP5's default recipe** (a serve or generate without axis flags) is the R5 layout (layers 8–13 and 21 on card 1,
  14–20 on card 2), v0.0.8-alpha's draft block 5 (`--draft_block=5 --draft_positions=5`) with session acceptance 6
  (`--draft_session_acceptance=6`), and the pipeline's diagonal order with the arrival gate on front steps
  (`--pipeline_order=diagonal --pipeline_arrival=front`).
- **`--focus=decode`** on PP5 keeps v0.0.8-alpha's L4 layout and its draft (cost-priced depth, session acceptance 6,
  block 5) with the new schedule; **`--focus=prefill`** takes the Z8 layout, the arrival gate on every step, side copies
  of large hand-offs and retirement by mark, on the default's draft.
- **Draft block 7 is an option, not the default.** `--draft_block=7 --draft_positions=7` on the default recipe measured
  13-16 % faster on the 5-6 Nov donor decode's code prompts and 3-12 % faster on long outputs at 1M, but 7-9 % slower on
  its structured (counting) prompts, against v0.0.8-alpha's default (the draft A/B under Measured); give the two knobs
  to run it.
- **Four pipeline schedule knobs**, each the same bits, inert on the TP splits: `--pipeline_order=oldest|diagonal`,
  `--pipeline_arrival=queued|front|all`, `--pipeline_retire=drain|mark` and `--side_copies=off|large|all`. Their raw
  defaults are v0.0.8-alpha's schedule; the axis tables give PP5 its measured values, and an explicit knob overrides
  them. Startup prints the schedule (`pipeline: depth N pipeline_order=...`) and, with side copies, the cards that
  opened them.
- **The index scan** holds a row's queries in registers and shares each key tile across four rows: the kernel 1.85x, a
  1M prefill on PP5 1.21x by itself, on every split.
- **PP5 serves keep prompt chunks out of the decode steps** (`--prefill_prompt_chunks=1` in every PP5 serve row but the
  exact reference). A prompt that arrives during a long prefill now gets its chunks between the long one's: in R&D,
  three short Fraser prompts arriving 5, 15 and 25 s into a 262K prefill got their first token in 5.5-5.7 s (median;
  about 55 s with the knob off in the same R&D build), and the long prompt shares the turns (in that build 80-83 s on R5
  and 95-102 s on L4 against 83 s with the knob off). On the release against v0.0.8-alpha (the table under Measured):
  the short prompts' first token 4.6-5.3 s (median; worst 5.2-5.8 s) on every profile against 4.7-55.4 s (worst
  59.3-70.4 s), and the long prompt's 74-75 s by default, 74-75 s with `--focus=decode` and 82-84 s with
  `--focus=prefill`, against 77-143 s. On L4 with draft block 7 and session acceptance 6 it gave Fraser C4 +3.3 % and
  C6 +5.6 %, C1 at noise;
  the outputs stay the same. `--prefill_prompt_chunks=0` restores the mixed rows.
- `ds41f_index_scan_time` (tools/models/deepseek_v41_flash/measure/) times the engine's own scan launch.
- **`--concurrency=multiple` on PP5** keeps its pipeline depth 8, now with the new schedule and prompt chunks: 1.37x
  v0.0.8-alpha's multiple row at C6 with the first token in less than half the time, 1.08x at C8 and 0.98x at C4 (the
  table under Measured). On the pre-release build at the base depth 5 the row gave less at C8 (367.8 against 394.9 tok/s
  at depth 8), so depth 8 stays.
- **`--original_head_offload`** (experimental) plans on the L4 layout alone: with it a run takes L4 in place of the axis
  layout and says so on stderr; a `--layout` given that is another is refused.
- **Failures say why.** A failed CUDA driver call is written with the call, the card and the error name in every build,
  a refused launch with its kernel or graph, and the engine's first failure with its status; before, a release build
  wrote nothing and a request answered only "the engine failed".

### Measured
Measured on the release's executable (SHA-256 prefix df0a13c1) on 1 Dec 2026 on the reference machine (the comparison
matrix's V11): PP5 at the default pipeline depth 5, 1M context, `--session_slots=max` (6 sessions), each profile a plain
serve of its own defaults, v0.0.8-alpha's release executable run first (01:09 UTC) and last (03:30 UTC) in the same
window; a ratio is against the mean of those two runs, above 1 better. `--focus=decode` ran on the build before the base
took session acceptance 6 (prefix acf28054), whose `--focus=decode` row gives the same settings. The 256K, 4 x 128K and
1M cells are one run each (the 1M decode over 1,024 tokens, a decode's rate its tokens over its wall); Fraser cells are
medians of 3. Outputs were identical to v0.0.8-alpha's on 3 fixed Fraser T=0 requests on every row (the Release check).

| PP5, 1M sessions, `--session_slots=max` | v0.0.8-alpha, first / last | default (R5) | `--focus=decode` (L4) | `--focus=prefill` (Z8) |
| --- | ---: | ---: | ---: | ---: |
| Sessions of 1M at startup | 6 / 6 | 6 | 6 | 6 |
| 256K prefill, one cold needle (tok/s) | 4010 / 3979 | 4739 (1.19x) | 4324 (1.08x) | 4940 (1.24x) |
| 256K decode after it (tok/s) | 78.8 / 79.6 | 91.5 (1.15x) | 83.3 (1.05x) | 85.0 (1.07x) |
| 4 x 128K prefill at once, all (tok/s) | 4245 / 4223 | 4747 (1.12x) | 4440 (1.05x) | 4836 (1.14x) |
| 4 x 128K decode at once, all (tok/s) | 253.9 / 252.4 | 270.8 (1.07x) | 291.7 (1.15x) | 276.4 (1.09x) |
| 1M prefill, one cold needle (tok/s) | 3047 / 3042 | 4350 (1.43x) | 3680 (1.21x) | 4929 (1.62x) |
| 1M decode after it, 1,024 tokens (tok/s) | 80.2 / 78.8 | 91.3 (1.15x) | 90.6 (1.14x) | 87.7 (1.10x) |
| Fraser C1 (tok/s, median of 3) | 174.6 / 170.6 | 176.0 (1.02x) | 178.6 (1.03x) | 167.6 (0.97x) |
| Fraser C1 first token (ms) | 1372 / 1375 | 1533 (0.90x) | 1355 (1.01x) | 1502 (0.91x) |
| Fraser C4, all (tok/s, median of 3 batches) | 411.4 / 394.5 | 427.1 (1.06x) | 443.0 (1.10x) | 407.9 (1.01x) |
| Fraser C4 first token (ms) | 4424 / 4444 | 4643 (0.95x) | 4190 (1.06x) | 4713 (0.94x) |
| Fraser C6, all (tok/s, median of 3 batches) | 427.6 / 431.3 | 448.8 (1.04x) | 451.3 (1.05x) | 438.4 (1.02x) |
| Fraser C6 first token (ms) | 6476 / 6360 | 6122 (1.05x) | 5766 (1.11x) | 6482 (0.99x) |
| Three short Fraser prompts arriving 5/15/25 s into a 262K prefill, two repetitions: the short prompts' first token, median / worst, then the long prompt's first token (repetition 1 and repetition 2) | first run: 5.4 and 53.4 / 61.1 and 60.1 s, long 79 and 81 s; last run: 55.4 and 4.7 / 59.3 and 70.4 s, long 77 and 143 s | 5.1 and 4.6 / 5.5 and 5.5 s, long 75 and 74 s | 4.9 and 4.6 / 5.2 and 5.2 s, long 75 and 74 s | 5.3 and 4.9 / 5.8 and 5.5 s, long 84 and 82 s |

`--concurrency=multiple`, on the release candidate's executable (prefix bd0bd87e; the release keeps the row's settings)
and v0.0.8-alpha's on 30 Nov 2026 (21:32 to 21:43 UTC): PP5 at 1M with `--session_slots=max`, Fraser T=0
streams (thinking off, 2,048 tokens), the median over 3 batches of each batch's tokens over its wall, and the median
first token over the batches' streams.

| PP5 `--concurrency=multiple`, 1M sessions | v0.0.8-alpha | v0.0.9-beta (depth 8) |
| --- | ---: | ---: |
| C4 all (tok/s) | 446.0 | 435.2 (0.98x) |
| C4 first token (ms) | 4272 | 4112 (1.04x) |
| C6 all (tok/s) | 333.8 | 456.3 (1.37x) |
| C6 first token (ms) | 12199 | 5517 (2.21x) |
| C8 all (tok/s) | 362.0 | 389.6 (1.08x) |
| C8 first token (ms) | 6324 | 5616 (1.13x) |

The default's draft, from a 2x2 A/B in one window (1 Dec 2026, 01:57 to 02:55 UTC) on the fixed build before the base
took session acceptance 6 (SHA-256 prefix acf28054; the PP5 default recipe with the draft knobs given: block 5 or 7 with
session acceptance 0 or 6, run interleaved with the first repeated last, v0.0.8-alpha's default first and last): the
donor decode (the 5-6 Nov matrix's client, 400 tokens,
T=0) at 65,536 tokens x 8 slots, one pass, C1 the median stream of 5 runs and C8 all streams' tokens over the batch's
wall, the median of 3; then at 1M with `--session_slots=max` Fraser C1 (median of 3) and C4 (all, median of 3 batches),
4 x 128K at once (256 tokens each) and one 1M needle (1,024 tokens). v0.0.8-alpha's 1M cells are the mean of its two
runs (within 2.4 %). The full four-draft table is the matrix's
[V12](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v12-v009-beta-the-5-6-nov-benchmarks-again-every-release-on-the-6-nov-commands-1-dec-2026).

| PP5 default recipe | v0.0.8-alpha | v0.0.9-beta: block 5, session acceptance 6 |
| --- | ---: | ---: |
| Donor structured, C1 / C8 all (tok/s) | 247.9 / 812.3 | 247.4 / 804.9 |
| Donor code, C1 / C8 all (tok/s) | 175.3 / 513.1 | 190.6 / 549.5 |
| Donor prose, C1 / C8 all (tok/s) | 121.0 / 394.1 | 129.5 / 425.1 |
| Fraser C1 at 1M (tok/s) / its first token (ms) | 174.1 / 1372 | 175.1 / 1525 |
| Fraser C4 at 1M, all (tok/s) | 407.0 | 423.1 |
| 4 x 128K decode at once, all (tok/s) | 252.2 | 292.5 |
| 1M decode, 1,024 tokens (tok/s) | 79.3 | 89.4 |

Block 7 with session acceptance 6 (the release candidate's default) gave structured C1 / C8 229.5 / 741.7 tok/s, code
203.8 / 579.1 tok/s and 4 x 128K decode 275.0 tok/s; block 5 with acceptance 0 left 4 x 128K decode at 245.7 tok/s.

v0.0.8-alpha's C8 varies between runs: in an earlier window of the same day it gave 304.4 tok/s, its first token in
14.3 s, against 394.9 tok/s and 5.6 s on a pre-release build of this release.

In R&D on 29 Nov 2026 (without prompt chunks), on the release candidate's draft set: v0.0.8-alpha with
`--draft_session_acceptance=6 --draft_block=7 --draft_positions=7` measured Fraser C1 177.7 tok/s and C4 439.0 tok/s in
one window (the release candidate's default C4 0.96x of that), and C1 183.3, C4 442.8, C6 453.1 tok/s in another
(`--focus=prefill`'s C6 439.2 tok/s 0.97x of that).

### Fixes
- **TP4_EXL3 with several users** (`--concurrency=multiple` at `--session_slots=8`) prefilled prompts that arrive
  together one at a time: since the axis tables of 9 Nov (every release since v0.0.3-alpha) its serve took
  `--prefill_order=2`, shortest remaining prompt first. On the 5-6 Nov donor decode (65,536-token sessions, 8 slots,
  structured prompts, one pass, the CMPs at 150 W) eight streams gave 774-776 tok/s in all against 869-875 tok/s on the
  6 Nov command, on every release executable alike. It now takes `--prefill_order=3`, shortest first with concurrent
  short tails, which keeps both the eight-stream rate and short prompts ahead of a long prefill. On the release
  candidate's executable with the order given (texts identical on every order):

  | `--prefill_order` (TP4_EXL3 `--concurrency=multiple`, 65,536 x 8) | Donor C8 structured, all (tok/s) | Three short Fraser prompts arriving 2, 6 and 10 s into a 52,905-token prefill: first token, median / worst (s) | The long prompt's first token (s) |
  | --- | ---: | ---: | ---: |
  | 0, round-robin chunks (the 6 Nov command's) | 869.4 | 11.55-11.57 / 15.45-15.56 | 20.7-20.8 |
  | 2, shortest remaining prompt (v0.0.3-alpha to the release candidate) | 774.4-776.4 | 1.81-1.86 / 1.93-1.98 | 22.3-22.4 |
  | 3, shortest with concurrent short tails (this release) | 868.4-869.7 | 1.82-1.88 / 1.94-2.00 | 22.1-22.4 |

  C1 stays 319-320 tok/s on every order. On the release's executable its `--concurrency=multiple` row gives C8 866.1
  tok/s (110.0 a stream, C1 318.2) and the short prompts their first token in 1.86-1.89 s (median; worst 1.96-2.08 s).
- **PP5's default draft.** The release candidate's default recipe ran draft block 7 with session acceptance 6: on the
  donor decode's structured prompts (65,536-token sessions, 8 slots) it gave C1 229.9 and C8 744.4 tok/s, against 248.3
  and 811.7 tok/s for v0.0.8-alpha's default in the same window. The default now drafts block 5 with session acceptance
  6, chosen by a draft A/B (Measured): structured C1 247.4 and C8 804.9 tok/s, with code, prose and the long outputs
  faster than v0.0.8-alpha's. The R5 layout, the schedule and the prompt chunks cost nothing on the donor decode.
- **Step graphs out of card memory.** A TP4_PRO or TP4_EXL3 serve with the default `--session_slots=max` no longer exits
  at startup when the step graphs find no card memory: such a card keeps the graphs it captured and runs its later
  segments without them (the same kernels, the same bits), and the serve starts. Startup prints each card's free memory
  before and after the graphs (`step graphs: card free MiB 0: A -> B ...`) and names a card whose graphs filled (`step
  graphs: full on card 0: ...`). The session fit still counts the sessions, not the graphs.
- **TP4_PRO's fit is bounded.** Its memory holds 2 sessions of 1M, but 2 x 1M tokens never served: v0.0.8-alpha exited
  at startup on its step graphs, and with them fixed the first request faults (see the Limits). Its fit now holds at
  most 6 sessions and 1.5M session tokens, the plans that served with every slot busy: `--session_slots=max` gives 1
  session at 1M, 3 at 512K, 6 at 256K and 6 at 128K and says so at startup (the fit line then names the bound in place
  of the advice of a shorter context); a count given above that is refused at startup, and so is a start whose card 0
  keeps under 1280 MiB free after the arenas, before any request.
- **An explicit `--draft_block` below an inserted depth.** Where an axis set inserts `--draft_positions=7`
  (`--category=code`), a `--draft_block` of 5 or 6 given with it was refused ("--draft_positions: above --draft_block"),
  as the parser took the inserted depth for the user's. An inserted depth now yields to the final block (5 or 6), as an
  omitted one does; a depth the user gives above the block is still refused.
- **A build with no model** (`make no_models`) refuses a command line with status 2, as every other command-line
  refusal, prints the refusal once and a usage it can give.
- **Model tables.** A model's refusal group with more rows than the cli's room is caught at compile time and refused at
  run time instead of switching its rules off; the registry check covers every member of the options table the cli
  calls; a serve of a model whose prompt format reads no tool calls is refused at parse; the pack-open refusal names the
  build's default model when no `--model` was given.
- **`make MODELS=...`** in a build folder that held another model list now rewrites the list (the model stamp), so `make
  clean` is no longer needed after a change of `MODELS`.
- **`make card_tests` passes as written.** It runs the trunk tests on each class-80 card alone with that card's PCI
  address (`--bus=`), runs the replay tests that have no fixture under compute-sanitizer too (they compare nothing and
  say so), and under compute-sanitizer the two backend tests no longer compare a closed card's free memory, which the
  tool keeps memory of its own on (its `--leak-check full` finds none of theirs left).

### For developers
- Generic engine code, its comments, strings and tests name no model: the model-words baseline is empty and `make lint`
  refuses any new one. The help and axis generators read the model's names from
  `tools/models/<model>/cli/generators.json`.
- Comments name what they mean in plain words, not internal plan or ruling labels.

### Upgrade from v0.0.8-alpha
Replace the executable. The model data, the EXL3 maps and their descriptors and the storage profiles of v0.0.8-alpha are
unchanged, and its serve commands still parse, but a PP5 command now also takes the axis base's settings it does not
give: the R5 layout, the draft session acceptance, the pipeline schedule and, on serve,
`--prefill_prompt_chunks=1`. v0.0.8-alpha's recipe is its
original balanced command (the v0.0.8-alpha tag's SERVER_PROFILE_COMMANDS.json: L4, `--draft_block=5
--draft_positions=5`) with `--draft_session_acceptance=0 --pipeline_order=oldest --pipeline_arrival=queued
--prefill_prompt_chunks=0`. A TP4_EXL3
`--concurrency=multiple` serve now orders prompts with `--prefill_order=3`; `--prefill_order=2` gives v0.0.8-alpha's.

### Limits
- Beta software. The exact profile stays bounded to one session of 512 tokens. Vision is experimental. The README's
  comparison tables give Anemone's columns as measured on 1 Dec 2026 with the documented balanced commands and the 5-6
  Nov protocols, the CMPs at 150 W (the 6 Nov runs set 180 W): TP4_EXL3 measures 5-7 % under its 6 Nov numbers, and at
  150 W the 6 Nov executable on its own commands gives the same Fraser and cold-nine numbers within 1 % in the same
  window and the same donor decode within 1 % as every later release (the matrix's V12); the peers keep their dates.
  Original exact's C1 decode keeps its 6 Nov measurement.
- PP5's R5 layout prefills the donor's 24-38K-token cold prompts 1-3 % slower than v0.0.8-alpha's L4 (3995-4031 against
  4117 tok/s on the release's executable, 65,536 x 8, 150 W): the trade for its 256K and 1M prefill (1.19x and 1.43x);
  `--focus=decode` keeps L4.
- The 2.68 bpw EXL3 map serves only on `--exl3_unrated_map=1`; its golden numbers are recorded, not a quality claim. Its
  default `--session_slots=max` at 1M (2 x 1M) is unmeasured, has no served bound and runs the same ring kernel as
  TP4_PRO: give `--session_slots=1` at 1M until v0.0.10.
- TP4_PRO serves at most 6 sessions and 1.5M session tokens in all, and refuses a start whose card 0 keeps under 1280
  MiB after the arenas. Its memory fits 2 sessions of 1M, 3 of 512K, 7 of 256K and 13 of 128K; the bound gives 1, 3, 6
  and 6. Card 0's free memory after the arenas, before the step graphs, at `--session_slots=max`:

  | TP4_PRO plan | Card 0 free (MiB) | Served |
  | --- | ---: | --- |
  | 1 x 1M | 3723 | served (Fraser C1, a 256K needle) |
  | 3 x 512K | 1891 | served, every slot busy |
  | 6 x 256K | 1535 | served, every slot busy |
  | 6 x 128K (the cap) | 3937 | served, every slot busy |
  | 12 x 128K (the token bound alone) | 819 | faulted on the first requests |
  | 7 x 256K (memory, unbounded) | 615 | faulted under 7 concurrent requests |
  | 2 x 1M (memory, unbounded) | 403 | faulted on the first request |
  | 6 x 256K beside 600 MiB of another program on every card | 634 | refused at startup (the floor) |

  Served means every slot busy at once (short Fraser streams in the lower slots and a needle of 90 % of the context in
  the highest, then Fraser at C = the slots); a fault is `CUDA_ERROR_LAUNCH_FAILED` on card 0 on the first request, and
  under compute-sanitizer (2 x 1M) a trap in the kernel `exact_ring`
  (`source/engine/library/rings/kernel_exact_ring.cu`) at the status check after the ring, block 0, threads 96 and up.
  The cause is not known yet, a debt for v0.0.10. TP4_EXL3 runs the same ring kernel in its BF16 modes and has neither
  the cap nor the floor: its low-headroom plans are unmeasured (see the 2.68 bpw map above).
- TP4_EXL3's default (a serve without axis flags) runs one session at a time (its THIN recipe): at the default 1M
  context only one session fits. Several sessions at a shorter context need `--concurrency=multiple` with
  `--session_slots=8` (its BATCH set applies at exactly 8 slots): on the 5-6 Nov donor decode at 65,536 x 8, eight
  structured streams gave 309.6 tok/s in all on the default (39.0 a stream, as one stream at a time) against 866.1 tok/s
  with `--concurrency=multiple` on the release's executable; one stream 313-320 tok/s either way. v0.0.8-alpha's default
  is the same (310.2 tok/s).
- First token: the default recipe's Fraser C1 first token is 0.90x of v0.0.8-alpha's (1533 against 1374 ms, the mean of
  its two runs) and its C4 first token 0.95x (4643 against 4434 ms), from the R5 layout and the schedule (every draft
  alike); `--focus=prefill`'s C1 first token is 0.91x, its C4 0.94x and its C6 0.99x; `--focus=decode` keeps L4's (C1
  1355 ms, C4 4190 ms). Retirement by mark is measured only with large side
  copies; `--side_copies=all` is not measured on the cards (its same-bits class is by design).
- Identity was checked on 2,664-token prompts with 2,048 generated tokens; the 256K, 4 x 128K and 1M outputs were
  checked by their needle answers only.
- Known gaps: 18 static-analysis findings, all known since v0.0.8-alpha, remain in 6 quality-check programs under
  `tests/check_cases/quality/`, a folder the analysis does not yet cover. The engine's CUDA-graph backend is card-tested
  only on the model's own kernel. `--original_head_offload` plans on the L4 layout alone.

### Known debts (for v0.0.10)
- TP4_EXL3 serves one session at a time unless `--concurrency=multiple` is given with exactly 8 slots (see the Limits):
  it should choose batching by itself when more than one session is configured.
- The draft block is fixed per recipe (5 by default, 7 an option): block 7 is faster on code and long outputs and
  slower on structured ones, so the block should adapt to the session's measured acceptance.
- TP4_PRO's fault when card 0 keeps under about 1 GiB after the arenas (see the Limits): its cause is not known yet; the
  cap and the floor keep a serve out of it.
- The served-count refusal (`refused: --session_slots: ...`) exits with status 1 and a second `the step "plan TP2 shards
  and state" failed` line; it should be refused at parse (the count and the context are known) with status 2.
- The four pipeline schedule knobs are accepted without a word where they are inert (the TP splits, pipeline depth 1,
  BATCH, `--tp_pipeline_overlap`); a startup line should say so.
- A side-copies mailbox that finds no card memory falls back to the card's stream, as documented, but the failed
  allocation also prints a CUDA failure line; the engine's failure line says "the server answers no more requests" under
  generate too.
- A side download into page-locked staging registers no reader of the block, so a teardown after a card's timeout with
  side copies on could reclaim a block a queued copy still writes.
- The index scan's card test runs no group of four rows of one session (the shared key tile); end-to-end identity covers
  it.
- After a pipeline failure, a card worker drains its card without waiting for a mirror-sync borrower of that card.
- Two benchmark-harness items of v0.0.8-alpha's hot-path proof stay open: a +5 ns reading per call of the answer
  reference in one probe (at most 0.94 parts per million of a token's time), and a probe whose plant does too little
  work to resolve below 0.5 ns per token.

### Release check
The release's executable was checked on the reference machine before the tag, on 30 Nov and 1 Dec 2026.
- **CPU:** every commit since v0.0.8-alpha built fresh in release, debug, thread and profile with the kernels (1,225
  programs and kernel modules each), with no diagnostic and every goal made (30 Nov), and so did the 1 Dec fix of the
  axis tables (1 Dec: 1,225 each, no diagnostic, the tree clean). At the release source, every part of `make check`
  passed: the lints, the header check (3 x 292), cppcheck and clang-tidy in the three hook combinations with nothing
  found, the layering, the no-model and second-model builds, every host suite in the four builds (728 runs; the axes
  test 540 rows and 2,041 cases in each), the python tests, the release audit and the self test. The check cases hold
  v0.0.8-alpha's 18 findings, all known since v0.0.8-alpha, and no new one. The release executable built fresh at the
  release source (SHA-256 prefix df0a13c1) is the one the Measured table and the identity, 1M-session and Fraser rows
  ran on; every other row names the build it ran on (VALIDATION.md compares them). Every documented serve command passes
  the parser (6 of 6).
- **Card tests:** every card test program, each run alone on the cards (the six one-card tests on each card in turn), on
  the release candidate before the fix round's changes (executable SHA-256 prefix ed620c5d): release, profile and debug
  60 of 60 each. Under compute-sanitizer (memcheck) over the profile build, 59 programs (the linear gate's test left
  out, as `make card_tests` leaves it), with 0 sanitizer errors; 7 official replay tests skip without their fixture in
  every mode (they compare nothing and say so), and the 2 backend tests' check that a closed card's memory is free again
  is skipped under compute-sanitizer, whose own memory on the card it would count (its `--leak-check full` finds 0 bytes
  of theirs left). At the release candidate's source, `make card_tests` as written passes for every card test the fix
  round changed: the two backend tests, and the two trunk tests on each class-80 card alone with its PCI address, in
  release, profile and debug; then under compute-sanitizer with the 7 replay tests, 0 sanitizer errors. The 1 Dec fix
  changes the axis tables' data alone, no kernel and no card test.
- **Identity:** three fixed-nonce Fraser T=0 requests at 524,288 tokens a session against v0.0.8-alpha's release
  executable: on the release executable, PP5's default recipe 3/3 (and the image chat golden request answers as
  v0.0.8-alpha did) and `--focus=prefill` 3/3; on the build before the base took session acceptance 6 (prefix acf28054,
  whose rows for these are the release's), `--focus=decode`, TP4_PRO and TP4_EXL3 (the 2.9 bpw map) 3/3 each, and
  TP4_EXL3 `--concurrency=multiple` at 65,536 x 8 (prefill order 3) 3/3 against v0.0.8-alpha's same serve. Identity was
  checked on 2,664-token prompts with 2,048 generated tokens; every donor decode text of the regression hunt and the
  draft A/B was the same as well.
- **TP sessions:** on the release candidate's executable (SHA-256 prefix bd0bd87e, whose TP4_PRO rows are the
  release's), TP4_PRO with `--session_slots=max` served 6 x 256K with every slot busy at once (Fraser T=0 streams of
  2,048 tokens in slots 0 to 4 and a 245,631-token needle in slot 5, its passphrase found; then Fraser at C6, 3
  batches), card 0 keeping 1535 MiB free after the arenas, with no failure line. 3 x 512K and 6 x 128K served the same
  way on the build before its last change (prefix bc765b5e), and beside 600 MiB of another program on every card that
  build refused its start at 6 x 256K before any request (`refused: card 0 keeps 634 MiB free after the arenas, below
  the 1280 MiB ...`). On the release candidate before the fix round (prefix ed620c5d), at 1M TP4_PRO starts 1 session
  and says why (`session slots: max: 2 of 1048576 tokens fit, this GPU split serves 1`), serves a 256K-token prompt (the
  needle found) and Fraser C1 3/3, and `--session_slots=2` at 1M is refused at startup. TP4_EXL3 (2.9 bpw) serves its
  one 1M session: a 256K-token prompt (the needle found, 3932 tok/s, on a pre-release build, prefix 0e5fe7b7) and Fraser
  C1 3/3.
- **1M sessions:** on a PP5 serve of the release executable (SHA-256 prefix df0a13c1) with `--session_slots=max`,
  `--context_tokens=1048576`, `--generated_tokens=1048576`, `--temperature=1` and `--top_p=1` (the requests at T=0), the
  startup fit admitted 6 session slots of 1,048,576 tokens each. Served: one fresh 1M-token session, the needle found,
  prefill 4336 tok/s (1,022,970 prompt tokens), decode 91.5 tok/s over 1,024 tokens; four at once, all 4 needles found,
  prefill 4383 tok/s in all (about 1096 tok/s each; 4,091,856 prompt tokens in 934 s), decode 266.8 tok/s in all.
- **Speed:** the table under Measured, on the release executable (SHA-256 prefix df0a13c1), v0.0.8-alpha's release
  executable (prefix b35b9768) run first and last.
- **Fraser:** the release executable (SHA-256 prefix df0a13c1) with `--context_tokens=524288` and
  `--generated_tokens=524288`, T=0, thinking off, 2,048 tokens, 1 user, 10 repetitions: median 176.8 tok/s, best 181.4
  tok/s; v0.0.8-alpha's release executable (prefix b35b9768) in the same lease: median 175.35 tok/s, best 179.1 tok/s;
  v0.0.9-beta runs at 1.01 times its speed (the release candidate, drafting block 7: 185.65 against 175.0).

## v0.0.8-alpha

Anemone v0.0.8-alpha completes the reorganisation of the code that separates the engine from the model. The engine reaches the model
only through tables: its geometry, checkpoint, plan, options, tensors, encoder and image processor live under
`source/models/deepseek_v41_flash/`, the build lists the models it carries, a run names the model it serves, and the engine
builds and runs its own tests with no model at all. The shipped program's hot paths were compared instruction by
instruction with v0.0.7-alpha's, and every difference is classified in the release's validation record.

### Changes
- **`--model=FOLDER`** chooses the model a run serves, by its folder name (default: the build's first model). A folder
  the build does not carry is refused at parse; a pack of another model the build carries is refused at its open,
  with one line naming both. The usage line and `help knobs` list it.
- **`help knobs`** prints the engine's rows, then the model's. The knob catalogue (`tools/cli/KNOBS.md`) gains an
  Owner column; the axis registry and its document are split the same way (`tools/cli/` for the engine,
  `tools/models/deepseek_v41_flash/cli/` for the model).
- **A build with no model.** `make no_models` builds the engine alone, in its own folder `build/no_models/`, and runs
  its host tests; such a build refuses a command line with "this build carries no model". A plain `make MODELS=` builds
  into `build/` and runs no test, and the build does not track a change of `MODELS` in a folder: run `make clean` after
  one.
- **More than one model.** A build carries the models `MODELS` lists. A model without a tail program plans none, so a
  model shaped differently from DeepSeek-V4.1-Flash gets only the programs it describes.
- The model's part of the user manual is `docs/models/deepseek_v41_flash/SERVING.md`.
- Every other resolver dry run, help, axis and usage text is as before; no exit status changes.

### Fixes
- **Tool calls at a stream's end.** When a tool-call block's closing head is decided only at the end of the stream (its
  tag's quote opened before its first `>` and never closed), the bytes after that `>` now reach the client as content
  after the calls, and the finish reason is unchanged. As in v0.0.7-alpha, the bytes after a malformed closing are
  still dropped when its tag's quote closes later in the stream or a later tag head decides it.
- **Anthropic Messages replay.** Text blocks anywhere among an assistant turn's tool_use blocks join the turn's text,
  in their order, ahead of its calls, as the Chat format carries the same answer.

### For developers
- `make lint` adds the layering and model-word checks: generic engine code names no model. `make check` adds the
  no-model build and a check that no model unit is compiled into a generic one.
- The tests that are the model's own live under `tests/models/deepseek_v41_flash/`; the generic tests run on the tests'
  own prompt format, tokenizer tables and function model. [docs/STYLE.md](docs/STYLE.md) and
  [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) describe the layout.

### Upgrade from v0.0.7-alpha
Replace the executable. The model data, the EXL3 maps and their descriptors, the storage profiles and the serve
commands of v0.0.7-alpha are unchanged; `--model` may be left out.

### Limits
- Alpha software. The exact profile stays bounded to one session of 512 tokens. Vision is experimental. The comparison
  tables in the README keep their 6 November measurements, within the v0.0.2-alpha [measured scope](#measured-scope).
- The 2.68 bpw EXL3 map serves only on `--exl3_unrated_map=1`; its golden numbers are recorded, not a quality claim.
- The tensor-parallel splits (`--placement=tp4_pro` and `--placement=tp4_exl3`) with the default `--session_slots=max`
  count only the session arenas, not the step graphs: on cards with room for a second 1M session (on TP4_EXL3, for
  example with the 2.68 bpw map) the step graphs can run out of memory and serve exits at startup with a device error,
  as in v0.0.7-alpha. Pass `--session_slots=1` until the next release counts them.
- Known gaps: 162 comments and strings in generic files, mostly engine help text, still name the model. They are
  listed, and `make lint` refuses any new one; they move to the model's side in the next release. 18 static-analysis
  findings remain in 6 quality-check programs under `tests/check_cases/quality/`, a folder the analysis does not yet
  cover. The engine's CUDA-graph backend is card-tested only on the model's own kernel.

### Release check
The release executable ([VALIDATION.md](docs/VALIDATION.md)) was checked on the reference machine before the tag, on
29 Nov 2026.
- **CPU:** the full build in release, debug, thread and profile; the lints, cppcheck, clang-tidy and `make analysis`
  clean; every host suite in the four builds, the header check, the python tests and the release audit; the release
  objects equal the previous build's but for the two version texts; every resolver dry run equal but for the version,
  2,048 (1,614 sweep, 90 text, 344 option scan) runs.
- **Card tests:** every card test program of the release tree, the tool-call parsing check and the image chat request
  on each split that serves images, each run alone on the cards: 62 of 62 passed.
- **Identity:** on PP5, TP4_PRO and TP4_EXL3 (the 2.9 bpw map), one user and 15 streams a route, with each serve's
  given copies kept (`--turbo_load=0`), its outputs matched v0.0.7-alpha (source `440bba1`): PP5 15/15,
  TP4_PRO 15/15, TP4_EXL3 15/15.
- **1M sessions:** on a PP5 serve with `--session_slots=max`, `--context_tokens=1048576`, `--generated_tokens=1048576`,
  `--temperature=1` and `--top_p=1` (the requests at T=0), the startup fit admitted 6 session slots of
  1,048,576 tokens each. Served: one fresh 1M-token session, HTTP 200, the needle found, prefill 3083 tok/s (1,022,969 prompt tokens in 331.8 s), decode 12.8 ms/token; four at once,
  HTTP 200 for all 8 requests, all 4 needles found, prefill about 774 tok/s each (1320.0 to 1323.4 s), decode 241.4 tok/s in all (4.14 ms/token).
- **Fraser:** the same serve with `--context_tokens=524288` and `--generated_tokens=524288`, T=0, thinking off, 2,048
  tokens, 1 user, 10 repetitions: median 174.8 tok/s
  (5.72 ms/token), best 185.5 tok/s (5.39 ms/token).
  v0.0.7-alpha in the same window, with the CPU quiet: median 172.0 tok/s
  (5.81 ms/token); v0.0.8-alpha runs at 1.02 times its speed.

## v0.0.7-alpha

Anemone v0.0.7-alpha lets an Anthropic Messages client replay a turn that a token limit cut, and continues the
reorganisation: the largest source files are split into units by whole items, and the model's split policy, its
measured schedules and its help and usage texts move out of the cli. Every reorganisation step builds programs whose
hot paths are instruction-identical to the step before it in a one-partition build; the shipped build differs only
in classified link-time layout.

### Fixes
- **Anthropic Messages replay.** A turn cut at `max_tokens`, whose cut call went out as text after the whole calls,
  now replays verbatim: text blocks that end an assistant turn after its tool_use blocks join the turn's text, before
  its calls, as Chat carries the same answer. Its tool results are required as before; any other block after such
  text is refused as before.

### Reorganisation
- The scheduler (engine.c), the cli (commands.c) and the model's plan and program builder (model_v41.c,
  model_v41_program.c) are split into units by whole items, each with its leading comment, in its order; no logic is
  edited. The scheduler's stepping thread, its per-step functions and the engine's thread start are one unit.
- storage_autotune's stage table is a parameter the cli passes; the load and Engram stages stay apart.
- The model's split policy (which GPU splits it admits, with exact numerics and at which CMP order), its measured
  ladder and BATCH programs, its knob help paragraphs and its usage lines are the model's
  (`source/models/deepseek_v41_flash/options/`); the cli reads them, and every text is byte for byte as before.
- Each step was checked on x86-64 against the step before it: the hot functions instruction-identical (the split
  through a build with one link-time partition; the shipped build with only the classified link-time differences),
  the 238 kernel modules and both kernel tables byte-identical, the program dumps identical, the serve start identical
  (5,351,055 runs), and every resolver dry run, help, knob and usage text byte-identical.
- The remaining splits (P4b) and the move of the model's option state out of the cli (P5d2) follow in v0.0.8.

### Upgrade from v0.0.6-alpha
Replace the executable. The model data, the EXL3 maps and their descriptors, the storage profiles and the serve
commands of v0.0.6-alpha are unchanged.

### Limits
- Alpha software. The exact profile stays bounded to one session of 512 tokens. Vision is experimental. The comparison
  tables in the README keep their 6 November measurements, within the v0.0.2-alpha [measured scope](#measured-scope).
- The 2.68 bpw EXL3 map serves only on `--exl3_unrated_map=1`; its golden numbers are recorded, not a quality claim.

### Release check
The release executable ([VALIDATION.md](docs/VALIDATION.md)) was checked on the reference machine before the tag, on
22 Nov 2026.
- **CPU:** the full build in release, debug, thread and profile; the lints, cppcheck, clang-tidy and `make analysis`
  clean; every host suite in the four builds, the header check, the python tests and the release audit; the release
  objects equal the previous build's but for the two version texts; every resolver dry run equal but for the version
  (1,614 runs). The Messages replay: the adapter's 13 neighbouring suites in the four builds and its contract test in
  release and debug, the cut turn's verbatim replay included; against v0.0.6-alpha's reader, 2,000,000 generated
  requests in each of release and debug, 0 differences: each read alike or, where v0.0.6-alpha refused the text
  after a tool_use, as v0.0.6-alpha reads the same turn with its text first.
- **Identity:** on PP5, TP4_PRO and TP4_EXL3 (the 2.9 bpw map), one user and 15 streams a route, with each serve's
  given copies kept (`--turbo_load=0`), its outputs matched v0.0.6-alpha (source `5047a71`): PP5 15/15,
  TP4_PRO 15/15, TP4_EXL3 15/15.
- **1M sessions:** on a PP5 serve with `--session_slots=max`, `--context_tokens=1048576`, `--generated_tokens=1048576`,
  `--temperature=1` and `--top_p=1` (the requests at T=0), the startup fit admitted 6 session slots of
  1,048,576 tokens each. Served: one fresh 1M-token session, HTTP 200, the needle found, prefill 3074 tok/s (1,022,969 prompt tokens in 332.7 s), decode 12.9 ms/token; four at once,
  HTTP 200 for all 8 requests, all 4 needles found, prefill about 766 tok/s each (1333.3 to 1336.7 s), decode 237.2 tok/s in all (4.22 ms/token).
- **Fraser:** the same serve with `--context_tokens=524288` and `--generated_tokens=524288`, T=0, thinking off, 2,048
  tokens, 1 user, 10 repetitions: median 171.4 tok/s
  (5.83 ms/token), best 181.0 tok/s (5.52 ms/token).
  v0.0.6-alpha in the same window, with the CPU quiet: median 170.8 tok/s
  (5.85 ms/token); v0.0.7-alpha runs at 1.00 times its speed.

## v0.0.6-alpha

Anemone v0.0.6-alpha makes the DSML tool-call parser tolerant, so that a tool call the model writes in any spelling
of DSML reaches the client as a tool call, and reorganises the source into module folders, with the model's code
under its own folder and prefix. Every reorganisation step builds the same programs as the step before it.

### Fixes
- **DSML tool calls (DSML-1).** The parser read only the exact reference bytes, so a call written with other spacing,
  an ASCII `|`, another keyword case or attribute order, or without a closing tag, or not after the blank line the
  reference writes before the block (for example straight after the reasoning), came back to the client as text. It
  now reads one grammar for chat completions, Anthropic messages and Responses: any whitespace inside a marker (at
  most 16 at each place of a head), `｜` or `|`, the keywords in any case, attributes in any order and quoting,
  closings implied by the next marker or the end. A closing tag written without its `<` is read as the closing
  (counted). A block opened by the reference's exact head is read by v0.0.5-alpha's rule first. A tool name is
  matched against the request's declared tools, exactly first, then ignoring case and `-`/`_`, never by its prefix; a
  name with no match goes out as parsed, so the client's unknown-tool error lets the model try again. At a token
  limit, a call that was cut off goes out as text, never as an executable call (counted cut_at_limit). Each repair is
  counted in `anemone_dsml_repairs_total`. Generation, sampling and every token are unchanged.
  `--dsml_parsing=reference` keeps v0.0.5-alpha's parser byte for byte. Speculative decoding was ruled out as a
  cause: with it on and off, production's settings give byte-identical output at T=0 and T=1 (254 turns).

### Reorganisation
- `source/`, `include/anemone/`, `generated/` and `tests/` are in module folders, and the model's tools and docs in
  `tools/models/` and `docs/models/`. Host files, headers and generated tables are named for what they hold; the
  model's kernel modules and test programs take its `ds41f_` prefix (two generic modules are renamed as well:
  `kernel_tp2_join` is `kernel_tp_join`, `kernel_head_offload` is `kernel_peer_row_copy`); the model's macros,
  enumerators, types and functions take its prefix; dead definitions are deleted; the renamed files are formatted
  with the Linux clang-format.
- Each step was checked on x86-64 against the step before it: the release programs, the 238 kernel modules and both
  kernel tables byte-identical (the module renames through a build with the renames put back, the prefix rename after
  the symbols are stripped), and the program dumps identical.
- The serve start prepares its programs, image programs and the head's banks through functions a test can call; the
  behaviour is unchanged (5,351,055 serve-start runs identical). `ds41f_split_program_dump_test` also covers the
  prefill caps (44 cases, 844 programs).

### Upgrade from v0.0.5-alpha
Replace the executable. The model data, the EXL3 maps and their descriptors, the storage profiles and the serve
commands of v0.0.5-alpha are unchanged. Source paths, test program names and the model's kernel module names have
changed: a script that builds or names them must follow the new paths.

### Limits
- Alpha software. The exact profile stays bounded to one session of 512 tokens. Vision is experimental. The comparison
  tables in the README keep their 6 November measurements, within the v0.0.2-alpha [measured scope](#measured-scope).
- The 2.68 bpw EXL3 map serves only on `--exl3_unrated_map=1`; its golden numbers are recorded, not a quality claim.
- Anthropic Messages: replaying a turn whose cut-off call went out as text after a tool_use returns 400 (the
  adapter's existing rule); replay the tool_use blocks only.

### Release check
The release executable ([VALIDATION.md](docs/VALIDATION.md)) was checked on the reference machine before the tag, on
21 Nov 2026.
- **CPU:** the full build in release, debug, thread and profile; the lints, cppcheck, clang-tidy and `make analysis`
  clean; every host suite in the four builds, the header check, the python tests and the release audit; the release
  objects equal the previous build's but for the two version texts; every resolver dry run equal but for the version
  and the help and usage text that names `--dsml_parsing`. DSML-1: the 525 variant cases in every build and 10,000
  fuzz cases in release and debug, 0 failures; `--dsml_parsing=reference` byte-identical to v0.0.5-alpha's parser on
  all of them (1,323,984 runs).
- **Identity:** on PP5, TP4_PRO and TP4_EXL3 (the 2.9 bpw map), one user and 15 streams a route, with each serve's
  given copies kept (`--turbo_load=0`), its outputs matched v0.0.5-alpha (source `d208e01`): PP5 15/15,
  TP4_PRO 15/15, TP4_EXL3 15/15; and v0.0.4-alpha (source `6ecf1bb`): PP5
  15/15, TP4_PRO 15/15, TP4_EXL3 15/15.
- **Tool calls:** on PP5 with production's serve options, 12 tool-loop scenarios, thinking off and on. At T=0 their
  24 first turns were identical with speculative decoding on and off, and under
  `--dsml_parsing=reference` identical to v0.0.5-alpha's; the tolerant parser's turns equalled the reference's on all
  24 it did not repair. At T=1, 72 tool loops in each of the three runs (tolerant
  and reference with speculative decoding, tolerant without) ran to their end with no request refused, and no DSML
  marker reached the text without a counted repair.
- **1M sessions:** on a PP5 serve with `--session_slots=max`, `--context_tokens=1048576`, `--generated_tokens=1048576`,
  `--temperature=1` and `--top_p=1` (the requests at T=0), the startup fit admitted 6 session slots of
  1,048,576 tokens each. Served: one fresh 1M-token session, HTTP 200, the needle found, prefill 3062 tok/s (1,022,969 prompt tokens in 334.1 s), decode 12.9 ms/token; four at once,
  HTTP 200 for all 8 requests, all 4 needles found, prefill about 765 tok/s each (1335.2 to 1338.6 s), decode 239.8 tok/s in all (4.17 ms/token).
- **Fraser:** the same serve with `--context_tokens=524288` and `--generated_tokens=524288`, T=0, thinking off, 2,048
  tokens, 1 user, 10 repetitions: median 172.8 tok/s
  (5.79 ms/token), best 183.0 tok/s (5.46 ms/token).
  v0.0.5-alpha in the same window, with the CPU quiet: median 171.9 tok/s; v0.0.6-alpha runs
  at 1.00 times its speed.

## v0.0.5-alpha

Anemone v0.0.5-alpha corrects v0.0.4-alpha's two out-of-date help texts and one TP4_EXL3 argument refusal, adds a
program dump that later source changes are checked against, and publishes golden scores for all 435 cases.

### Fixes
- **The help texts of v0.0.4-alpha's known issues.** `anemone help axes`, `tools/cli/AXES.md`, `tools/cli/KNOBS.md`
  and `tools/cli/axes.json` give PP5's `--concurrency=multiple` row the 6 sessions at 1M that v0.0.4-alpha measured
  on 17 Nov 2026 (they said v0.0.3-alpha's 5), and USAGE's section 9.3 dates its counts. `anemone help knobs
  points_per_run` and KNOBS.md give `--points_per_run`'s load-stage range as 0..78: its 35 arms twice, then its
  eight-point confirmation (they said 0..39).
- **An explicit `--tp_head_shards=0` on TP4_EXL3 runs.** The base inserts head and draft shards 1, and the parser
  refused the composed arguments (`--tp_draft_shards: needs --tp_head_shards=1`). The axes now bound the draft shards
  by the head shards and the draft layers by the draft shards, so the inserted values follow the explicit one. Only
  argument sets the parser refused before change.
- `model_v41_placement_test`'s verdict names the card over its budget, its weights and the bytes above, in every build
  (the release build compiles the engine's own error line out).
- `exl3_descriptor_test` also covers an established descriptor beside a pack the model lists as established.
- Comments and docs name what review and request labels stood for, or give their dates.

### Reorganisation, first part
- `tools/measure/request_front_end.mk` links again: its source list names `chat_images.c`.
- The serve start chooses its programs and describes its cards through functions a test can call; the behaviour is
  unchanged. Over 12,441,600 option sets the programs chosen are the earlier source's in every one.
- `model_v41_split_program_dump_test` dumps the programs each GPU split prepares (41 cases, 784 programs), so that two
  source versions can be shown to prepare the same programs.

### Quality
- **Golden scores for all 435 cases** (66,409 positions), captured with `anemone capture` on the three GPU splits'
  default routes at R = 6, R = 1 beside it: NLL 0.0867 on PP5, 0.0867 on TP4_PRO and 0.1178 on TP4_EXL3 with the 2.9
  bpw map, against the golden's own 0.0742; top-1 agreement 98.01 %, 98.01 % and 96.20 %
  ([GOLDEN_METRICS.md](docs/models/deepseek_v41_flash/results/GOLDEN_METRICS.md)). The 2.68 bpw map's numbers are recorded only.

### Upgrade from v0.0.4-alpha
Replace the executable. The model data, the EXL3 maps and their descriptors, the storage profiles and the serve
commands of v0.0.4-alpha are unchanged.

### Limits
- Alpha software. The exact profile stays bounded to one session of 512 tokens. Vision is experimental. The comparison
  tables in the README keep their 6 November measurements, within the v0.0.2-alpha [measured scope](#measured-scope).
- The 2.68 bpw EXL3 map serves only on `--exl3_unrated_map=1`; its golden numbers are recorded, not a quality claim.
- At 256K, PP5's 17th session leaves the first card about 7.7 MiB of its budget: a little less free memory there at
  startup gives 16.

### Release check
The release executable ([VALIDATION.md](docs/VALIDATION.md)) was checked on the reference machine before the tag, on
19 Nov 2026.
- **CPU:** the full build in release, debug, thread and profile; the lints, cppcheck, clang-tidy and `make analysis`
  clean; every host suite in the four builds, the header check, the python tests and the release audit; the release
  objects equal the previous build's but for the two version texts; every resolver dry run equal but for the version.
- **Identity:** on PP5, TP4_PRO and TP4_EXL3 (the 2.9 bpw map), one user and 15 streams a route, with each serve's
  given copies kept (`--turbo_load=0`), its outputs matched the previous build (source `73082c9`): PP5
  15/15, TP4_PRO 15/15, TP4_EXL3 15/15; and v0.0.4-alpha (source
  `6ecf1bb`): PP5 15/15, TP4_PRO 15/15, TP4_EXL3 15/15.
- **1M sessions:** on a PP5 serve with `--session_slots=max`, `--context_tokens=1048576`, `--generated_tokens=1048576`,
  `--temperature=1` and `--top_p=1` (the requests at T=0), the startup fit admitted 6 session slots of
  1,048,576 tokens each. Served: one fresh 1M-token session, HTTP 200, the needle found, prefill 3089 tok/s (1,022,969 prompt tokens in 331.1 s), decode 12.7 ms/token; four at once,
  HTTP 200 for all 8 requests, all 4 needles found, prefill about 767 tok/s each (1332.1 to 1335.5 s), decode 241.5 tok/s in all (4.14 ms/token).
- **Fraser:** the same serve with `--context_tokens=524288` and `--generated_tokens=524288`, T=0, thinking off, 2,048
  tokens, 1 user, 10 repetitions: median 171.5 tok/s
  (5.83 ms/token), best 183.7 tok/s (5.44 ms/token).

## v0.0.4-alpha

Anemone v0.0.4-alpha is a C11/CUDA engine for DeepSeek-V4.1-Flash-1017, on four CMP 170HX cards for EXL3, and on four
CMP 170HX plus an RTX PRO 6000 Blackwell for the original weights. It adds an Engram autotune stage, an engine-native
teacher-forced logits capture, EXL3 map descriptors with quality statuses and card numbering by PCI address, and PP5
fits one more 1M session.

### Serving
- **One more 1M session on PP5.** A PP plan sizes its attention-core scratch by a slab and its queries by a span, as
  its programs use them, which leaves 226.25 MiB more for sessions on every PP card; the programs and their outputs
  are unchanged. The release gate's PP5 serve fitted 6 sessions of 1,048,576 tokens (v0.0.3-alpha: 5).
  The engine's placement test at the same free memory gives 6 / 10 / 17 / 24 sessions at 1M / 512K / 256K / 128K
  (v0.0.3-alpha: 5 / 10 / 16 / 22). TP plans are unchanged.
- **Cards numbered by PCI address.** The CUDA backend numbers the visible cards by PCI domain, bus and device, whatever
  `CUDA_DEVICE_ORDER` or the order of a `CUDA_VISIBLE_DEVICES` list says, and prints one line when that differs from
  the driver's order ([INSTALL.md](INSTALL.md#card-placement)). `CUDA_DEVICE_ORDER=PCI_BUS_ID` is no longer needed
  for the PP5 fit.
- **A command-line refusal that was silent names the option and why,** in one `refused: OPTION: WHY` line before the
  usage. The refusals that already gave their reason keep their own wording, and some of them name no option.
- An inserted `--pipeline_steps` yields to an explicit `--batch_rows` (BATCH runs one pipeline step), and the
  `axes from` line says so.

### Loading and storage
- **The Engram autotune stage.** `anemone autotune PACK --stage=engram --tokens=FILE...` tunes serving's Engram step
  I/O (threads per copy, spin and pin: 32 arms) by replaying real token traces at seven levels, with cold reads and a
  byte-identity check of every point against the per-row path, and confirms the best challenger against the default
  with an A D D A. It writes the profile's own `engram` section, which serving applies (knob over profile over default)
  with a tagged `engram step io:` line; its parameters and state are separate from the load stage's. The earlier
  combined tuning is retired: `anemone autotune PACK` without `--stage` runs the copy, load and Engram stages in turn
  ([STORAGE_PROFILE.md](docs/user/STORAGE_PROFILE.md)).
- **Turbo load beside given copies.** Serve runs the replica search beside copies given on the command line too, not
  only beside a lone source. Before, one extra copy path turned the search off: on 15 Nov 2026, with the same binary,
  PP5 given the tables, the pack and one copy read 2 copies in 29.63 s, while the search from the tables and the pack
  alone read 4 in 16.94 s. A load given more than one copy prints one `turbo load: the load reads N copies:` line, and
  `--turbo_load=0` keeps exactly the given copies. A replica on a drive that holds a given copy is refused
  (`duplicate_physical_device`), and a given copy on no described drive (an anonymous `st_dev`, or a medium that names
  no drive: overlay, a loop or virtual block device, FUSE, a network filesystem) ends the search with one
  `unknown_physical_topology` line naming it; a copy on tmpfs or ramfs shares no drive.
- **The load stage in a balanced order.** Its 35 arms run in a fixed balanced order and then reversed, so a linear
  drift cancels in each arm's mean, with a warm-up before the first point, an eight-point A D D A D A A D confirmation
  and, before each point, a wait for every NVMe drive to cool below 60 °C (at most 180 s).
  `tools/measure/load_arena_probe` measures the stage's host read point by point.
- A stale replica receipt that the search passes over is named on a `storage: replica receipt` line.
- `anemone autotune` copes with an unset `HOME`: with neither `XDG_CONFIG_HOME` nor `HOME` it refuses by name for want
  of a default profile.

### EXL3
- **Map descriptors with quality statuses.** At startup the engine reads an EXL3 map's descriptor and checks it against
  the open pack, the model and the tables. The established 2.9 bpw map serves by default: `tools/model_data.sh`
  writes its descriptor with the quality `established`. A map of quality `none`, such as the 2.68 bpw map, serves only
  with `--exl3_unrated_map=1`. The descriptor's SHA-256 goes on the startup line.
- `--exl3_map=NAME` picks `NAME.exl3map` in `--model_dir`'s folder (default `model`).
- One table, `EXL3_WIDTHS`, drives every width set and kernel instantiation; every CUDA module is byte-identical.
- The engine carries a registry of its models (one entry, DeepSeek-V4.1-Flash): an EXL3 pack naming a model the build
  does not carry is refused in one line, and with `--exl3_tc_moe=1` the routed experts are checked against the
  tensor-core MoE's geometry before anything loads.

### Quality and code
- **`anemone capture`,** the engine-native teacher-forced logits capture: each golden case runs generate's whole path
  as a forced continuation, one or several rows a step as decode's verify steps run, and each drawing step's full F32
  head rows are read where the sampler read them, checked against their witness and written in the scorer's layout.
  `tools/golden/golden_capture_score.py` scores a capture against the
  [golden dataset](https://huggingface.co/datasets/anoane/anemone-ds41f1017-golden). The default path is unchanged.
- **REUSE compliance:** `reuse lint` passes on the tree. Every file states its copyright and licence, in its own
  header or through `REUSE.toml`, and every licence text is in `LICENSES/`. The Linux kernel's `.clang-format` keeps
  its header verbatim and is declared GPL-2.0-only.
- The [option catalogue](tools/cli/KNOBS.md) covers the `anemone autotune` and `anemone capture` options.
- `startup_axes_test` keeps its Engram store under `TMPDIR`, so it passes from any working directory, and the host
  tests free what they hold on their no-kernel paths.
- **Proven changes:** every merge had CPU proof on the reference machine: every program built in release, debug,
  thread and profile with GCC 14.2 (native and cross), the host suites under the sanitizers, mutants of the changed
  checks, object identity outside the intended changes and the dry-run sweep identical except its named texts, plus an
  adversarial review of the code. The [release gate](#release-gate)'s identity check compares the release with
  v0.0.3-alpha (source `f57d813`) on the three GPU splits' gated routes (PP5, TP4_PRO and TP4_EXL3; one user, 15
  streams each).

### Upgrade from v0.0.3-alpha
- **An EXL3 map made by v0.0.3-alpha's `tools/model_data.sh`** has a descriptor of quality `none` beside it, which
  v0.0.4-alpha refuses without `--exl3_unrated_map=1`. Rewrite the descriptor with the converter as v0.0.4-alpha's
  `tools/model_data.sh` calls it. The converter never writes over a map or a descriptor, so it writes into a new
  folder; the map it makes there is the same bytes as yours, and its descriptor then goes beside your map. `DATA` is
  the data folder your map is in, by the absolute path it was made with (the `tools/model_data.sh` destination),
  `EXL3` the EXL3 source folder, `NEW` a folder that does not exist yet and `PYTHON` the model-data environment's
  Python ([MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md)). From the v0.0.4-alpha repository root:

  ```sh
  mkdir "$NEW"
  "$PYTHON" tools/convert/make_virtual_pack.py --native "$DATA/original.anemone" --hybrid "$DATA/hybrid" \
    --exl3-config "$EXL3/quantization_config.json" \
    --quality-established "LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw @ 0be63c33, TP4_EXL3's default map: qualified by the release gates' TP4_EXL3 identity checks (RELEASE_NOTES.md) and its golden metrics (docs/results/GOLDEN_METRICS.md)" \
    --output "$NEW/model.exl3map"
  cmp "$NEW/model.exl3map" "$DATA/model.exl3map" &&
    mv "$DATA/model.exl3map.descriptor.json" "$DATA/model.exl3map.descriptor.json.v0.0.3-alpha" &&
    mv "$NEW/model.exl3map.descriptor.json" "$DATA/model.exl3map.descriptor.json"
  ```

  The converter only reads `DATA` and `EXL3` (the routed experts again: about 2 minutes on the reference machine) and
  writes only into `NEW`. If `cmp` reports a difference, the map was not made from these paths: nothing is moved, and
  v0.0.4-alpha's `tools/model_data.sh` makes the map again. The engine reads only `model.exl3map.descriptor.json`, so
  it ignores the kept v0.0.3-alpha descriptor, and startup prints `exl3 descriptor: ... quality established (...)`.
  `NEW` can then be removed.

### Limits
- Alpha software. The exact profile stays bounded to one session of 512 tokens. Vision is experimental. The comparison
  tables in the README keep their 6 November measurements, within the v0.0.2-alpha [measured scope](#measured-scope).
- The 2.68 bpw EXL3 map has no quality claim yet; it serves only on `--exl3_unrated_map=1`.
- At 256K, PP5's 17th session leaves the first card about 7.7 MiB of its budget: a little less free memory there at
  startup gives 16.
- Golden scores for all 435 cases, with `anemone capture`, follow in a later release.

### Known issues
Two help texts built into the executable are out of date; the next release corrects them:
- `anemone help axes` gives PP5's `--concurrency=multiple` row "5 at 1M", v0.0.3-alpha's count, and so do
  `tools/cli/AXES.md`, `tools/cli/KNOBS.md` and `tools/cli/axes.json`. On v0.0.4-alpha PP5 fits
  6 sessions at 1M ([USAGE.md](docs/USAGE.md)).
- `anemone help knobs points_per_run` and `tools/cli/KNOBS.md` give `--points_per_run`'s load-stage range as 0..39
  ("the load stage's grid of 35, then its A D D A's 4"). The load stage takes 0..78: its 35 arms run twice (70
  points), then its eight-point A D D A D A A D confirmation. The Engram stage's 0..72 is right.

### Release gate
The release executable ([VALIDATION.md](docs/VALIDATION.md)) was gated on the reference machine before the tag, on
17 Nov 2026.
- **Cards:** `backend_cuda_card_test` passed in debug and release under `CUDA_DEVICE_ORDER` unset, `FASTEST_FIRST` and
  `PCI_BUS_ID`, and the EXL3 rotation, EXL3 TCP forms and top-k card tests passed. The plain PP5 serve fitted the same
  sessions under the three orders, and the 2.68 bpw map was refused without `--exl3_unrated_map=1` and served with it.
- **Identity:** on PP5, TP4_PRO and TP4_EXL3, one user and 15 streams a route, with each serve's given copies kept
  (`--turbo_load=0`), its outputs matched v0.0.3-alpha (source `f57d813`): PP5 15/15, TP4_PRO
  15/15, TP4_EXL3 15/15; and the earlier production build (source `84858e7`): PP5
  15/15, TP4_PRO 15/15, TP4_EXL3 15/15. On PP5 with the replica search
  beside the same given copies (the default, no `--turbo_load=0`), its outputs matched v0.0.3-alpha's with the copies
  kept: 15/15.
- **1M sessions:** on a PP5 serve with `--session_slots=max`, `--context_tokens=1048576`, `--generated_tokens=1048576`,
  `--temperature=1` and `--top_p=1` (the requests at T=0), the startup fit admitted 6 session slots of
  1,048,576 tokens each. Served: one fresh 1M-token session, HTTP 200, the needle found, prefill 3076 tok/s (1,022,969 prompt tokens in 332.6 s), decode 12.8 ms/token; four at once,
  HTTP 200 for all 8 requests, all 4 needles found, prefill about 766 tok/s each (1333.4 to 1336.8 s), decode 238.8 tok/s in all (4.19 ms/token).
- **Fraser:** the same serve with `--context_tokens=524288` and `--generated_tokens=524288`, T=0, thinking off, 2,048
  tokens, 1 user, 10 repetitions: median 171.1 tok/s
  (5.84 ms/token), best 182.0 tok/s (5.49 ms/token).

## v0.0.3-alpha

Anemone v0.0.3-alpha is a C11/CUDA engine for DeepSeek-V4.1-Flash-1017, on four CMP 170HX cards for EXL3, and on four
CMP 170HX plus an RTX PRO 6000 Blackwell for the original weights. The [README](README.md) has the overview, the
1M-session table and the first-time setup.

### Serving
- **1M tokens for every session.** `--context_tokens` defaults to 1,048,576 and `--session_slots` to `max`: the
  startup fit serves as many full-context sessions as the cards hold, and is never shrunk automatically.
- **GPU split plus four axes.** `--placement` (PP5, TP4_PRO, TP4_EXL3) picks the split. `--category`, `--exactness`,
  `--concurrency` and `--focus` each carry a measured knob set per split. `--weights` and `--model_dir` name the weight
  family and the model folder.
- **Opt-in Anthropic `POST /v1/messages`**, with thinking controls and the same `/metrics` accounting as chat
  completions.
- **Opt-in Prometheus `/metrics`**, matching vLLM V1's metric names.

### Loading and storage
- **Turbo load.** Verified replicas on every local NVMe drive are found by their receipts and read in parallel with
  O_DIRECT and io_uring. The TP host arena steals work between copies. `anemone replicate --adopt` admits an existing
  copy after a full digest check.
- **Turbo Engram.** The Engram tables stay in RAM when they fit. Otherwise `auto` keeps the largest share that does and
  reads the rest from NVMe a step at a time on io_uring threads per copy, every block verified and a stalled read
  retried on another copy. The decision and its budget are printed at startup.
- **`anemone autotune` in stages.** `--stage=copy` prepares and verifies the replicas (24 workers by default);
  `--stage=load` tunes the TP host load into a profile section, enabled by `--qualify`.
- **New load defaults** ([STORAGE_PROFILE.md](docs/user/STORAGE_PROFILE.md)):
  - `anemone autotune --copy_hash_pairs=1` hashes the copy's source two chunks at a time, with the same digests:
    96 GiB to one target copied at 4.93 and 5.02 GB/s against 4.84 and 5.00 with one hash a chunk. `=0` is the
    earlier default.
  - The PP loader reads each copy with 4 readers (`--reader_threads_per_copy=4`, from 2): real PP5 serve loads took
    16.442 and 16.399 s against 16.854 and 17.207 s with 2, +3.58 % beyond a 2.07 % spread
    ([USAGE.md](docs/USAGE.md#knob-reader_threads_per_copy)).
  - `--load_piece_mib` stays 16 MiB on PP and TP: 64 MiB was no faster on PP5 loads, and TP4_PRO's tuned candidate
    loaded 1.54 % slower than the defaults ([KNOBS.md](tools/cli/KNOBS.md)).

### EXL3
- EXL3 widths K2, K2.5, K3 and K4, read per matrix from the pack. The 2.68 bpw map fits 2 sessions of 1M on TP4_EXL3;
  it is opt-in, with no quality claim yet.
- The EXL3 expert kernels are also built for the RTX PRO 6000.
- The converter admits a checkpoint by validation and writes a descriptor beside each map, with its provenance and a
  quality status.

### Quality and code
- **All linters clean, with no exceptions:** on a clean checkout `make analysis` (cppcheck at the exhaustive level,
  clang-tidy with every warning an error) exits 0, and the layout, literal and MUST_CHECK lints report nothing. There
  is no suppression and no list of accepted findings: the last named ones were fixed in code (the libFuzzer entry
  points are asm labels, a test counts allocations with its own allocator).
- **Lint cleanup, behaviour-neutral:** the source is rewrapped to 120 columns, the cppcheck and clang-tidy findings
  are fixed in code and padded structs are reordered. Every cleanup commit kept its objects identical, or its outputs
  identical on the three GPU splits' gated routes (PP5, TP4_PRO and TP4_EXL3; one user, 15 streams each).
- **`source/commands.c`:** the program's code moved out of `source/main.c` into `source/commands.c` and
  `source/commands.h`, a unit linked into the program and every test like any other source file. `main.c` keeps only
  `main()`, and no test includes it. This is the first slice of the source reorganisation.
- **Golden reference:**
  [anoane/anemone-ds41f1017-golden](https://huggingface.co/datasets/anoane/anemone-ds41f1017-golden)
  holds 435 cases and 66,409 positions, with the full F32 heads and a compact top-64 reference.
  `tools/golden_score.py --compact` scores NLL, perplexity, top-1 and top-k agreement and certain-token agreement
  against it.
- **Proven changes:** the lint and cleanup merges kept objects or outputs identical; every merge ran under
  sanitizers with an adversarial review; the default and feature changes are in their own sections above. The
  [release gate](#release-gate-1)'s identity check compares the release with the last GPU-gated build (source
  `288fa1e`) on the three GPU splits' gated routes (PP5, TP4_PRO and TP4_EXL3; one user, 15 streams each).
- [CONTRIBUTING.md](CONTRIBUTING.md) sets the bar for pull requests and issues.

### Limits
- Alpha software. The exact profile stays bounded to one session of 512 tokens. Vision is experimental. The comparison
  tables in the README keep their 6 November measurements, within the v0.0.2-alpha [measured scope](#measured-scope).
- `CUDA_DEVICE_ORDER=PCI_BUS_ID` is required: without it the RTX PRO 6000 can be enumerated first and the PP5 startup
  fit fails with a message that does not name the cause ([INSTALL.md](INSTALL.md#card-placement)). The engine does
  not yet order the cards by itself.
- `make host_tests` needs `HOME` set: under `env -i` without it, a case of `replica_prepare_test` fails, so
  [BUILD.md](BUILD.md)'s command gives it an empty folder.

### Release gate
The release executable ([VALIDATION.md](docs/VALIDATION.md)) was gated on the reference machine before the tag.
- **Identity:** on PP5, TP4_PRO and TP4_EXL3, one user and 15 streams a route, its outputs matched the last gated build
  before the release commit (source `288fa1e`): PP5 15/15, TP4_PRO 15/15, TP4_EXL3 15/15; and the earlier production
  build (source `84858e7`): PP5 15/15, TP4_PRO 15/15, TP4_EXL3 15/15.
- **1M sessions:** on a PP5 serve with `--session_slots=max`, `--context_tokens=1048576`, `--generated_tokens=1048576`,
  `--temperature=1` and `--top_p=1` (the requests at T=0), the startup fit admitted 5 session slots of 1,048,576 tokens
  each. Served: one fresh 1M-token session, HTTP 200, the needle found, prefill 3087 tok/s (1,022,969 prompt tokens in
  331.3 s), decode 12.9 ms/token; four at once, HTTP 200 for all 8 requests, all 4 needles found, prefill about 766
  tok/s each (1333.5 to 1336.9 s), decode 238.1 tok/s in all (4.20 ms/token).
- **Fraser:** the same serve with `--context_tokens=524288` and `--generated_tokens=524288`, T=0, thinking off, 2,048
  tokens, 1 user, 10 repetitions: median 173.2 tok/s (5.78 ms/token), best 179.4 tok/s (5.57 ms/token).

## v0.0.2-alpha

Anemone provides a C11/CUDA DeepSeek-V4.1-Flash-1017 engine targeting four CMP
170HX cards for EXL3, and four CMP 170HX cards plus an RTX PRO 6000 Blackwell
for original weights. See [README](README.md), [BUILD](BUILD.md),
[INSTALL](INSTALL.md), [model preparation](docs/models/deepseek_v41_flash/MODEL_DATA.md) and
[the complete server recipes](docs/models/deepseek_v41_flash/SERVER_PROFILES.md).

This public layout keeps the full comparison matrix, concise benchmark methods,
source-review notes and curated machine-readable results. Internal handoffs,
development diaries, raw workstation receipts and duplicate historical documents
are archived separately. Complete build/generator source is included; executable
Python tools use explicit `.py` filenames, and build outputs are not shipped.
This snapshot contains no Git metadata or history.

Licensing metadata, version/startup attribution and five corrected help entries
preserve the existing inference defaults and CUDA payloads. All serve options
are documented. The Pi template uses the requested model display name and endpoint/
key placeholders, with private user-list creation and Linux getrandom guidance.
Required author attribution and the original license terms remain intact.

### Measured scope

The [full matrix](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md) retains all dated comparisons
and source/binary identities. Current non-golden coverage is 42 attempts from an
86-job catalogue: 40 passes, one TP4 mixed identity failure and one unqualified
capacity cleanup attempt, with 44 jobs unattempted. Both failed/unqualified rates
are withheld. The separate prompt-chunk guard and PP5 mixed tests pass 96/96.

Six Curtis jobs, four functional snapshot jobs, two actual 100K-class pilots and
two Fraser reasoning jobs pass their bounded protocols. The 100K prompts contain
99,972 native input tokens plus one output, with two fresh repetitions per
balanced format. Q timings with CPU overlap are not performance results.
Fraser's short diagnostics and one-token restoration do not establish full
quality or logical-state equivalence. Exact is one session and 512 total tokens;
original balanced output depends on native PRO layer placement.

Current full golden replay remains 0/435 cases per balanced format, and actual
Pi remains unrun. Historical 54-case conditional-head scores keep their date
and denominator. Needles, soak, seeded isolation, other unexecuted protocols,
fixture gates and unsupported capabilities remain explicit. Source reviews are
not GPU tests. No extra HumanEval/GSM8K acquisition or evaluation is included.

The public-package companion manifest records actual source-only build checks,
archive identities and executable hashes; [VALIDATION.md](docs/VALIDATION.md)
explains their scope. No inference optimization or new GPU benchmark is implied
by this repository cleanup.
