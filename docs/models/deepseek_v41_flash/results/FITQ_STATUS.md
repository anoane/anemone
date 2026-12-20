<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# FITQ at v0.0.13-beta: decode kernels and encoder

Anemone serves FITQ 1.0 checkpoints of DeepSeek-V4.1-Flash-1017 on GPU split TP4_FITQ (`--placement=tp4_fitq`, R&D,
opt-in, lossy) and ships an in-tree encoder that writes such checkpoints from the original weights. This page records
where both stand at v0.0.13-beta, measured on 13 and 14 December 2026 (UTC) on CMP 170HX cards capped at 150 W, with
v0.0.12-beta's figures in brackets, and what was left then. v0.0.15-beta has the same decode kernels: the items marked
"v0.0.15" below are not in it and stay planned. The serve rates are in
[RELEASE_NOTES.md](../../../../RELEASE_NOTES.md#measured). No upstream source is included: FITQ
([Morrowmake/fitq](https://github.com/Morrowmake/fitq)) and TensorFold
([ashhart/TensorFold](https://github.com/ashhart/TensorFold)), both Apache-2.0, are credited for their designs.

Checkpoint 1214 (v0.0.14-beta): TP4_FITQ serves a FITQ map encoded from the 1214 pack. The encode records its native pack (header digest and bytes) in the sidecar, and `make_virtual_pack.py` refuses a FITQ sidecar whose encode recorded another pack (a sidecar written before v0.0.14-beta records none and is not checked). The maps, quality figures and serve rates on this page are checkpoint 1017's; the 1214 maps' recipes, bytes and quality are on their model cards and in the README.

## Decode kernels

The FITQ tensor-core MoE decode call of one layer, against TensorFold at
[aef8bcb6b](https://github.com/ashhart/TensorFold/tree/aef8bcb6b414225d9859a079ccb47596ec7c3677), built and run at the
same geometry on the same cards. TensorFold's head on 14 December (0f14daaf1) has the same FITQ kernel files.

- **Builds.** Anemone's v0.0.13 decode kernels (source `9b862940`, the release's kernel files) on the default path
  (`--fitq_decode_integer_sums=0`) and at value 5 (TP4_FITQ's `--exactness=fast` on `--category=code`), against
  TensorFold aef8bcb6b; v0.0.12-beta's board (source `ea49bf6d`) in brackets.
- **Widths.** K2.5, K2 and K3 on the board; the counts add t2p5dt3 (K2.5 gate/up with K3 down), composed run by run.
- **Row counts.** 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48 and 64 decode rows a call; the board shows seven of them.
- **Timing.** Sustained graph replay on card 0 alone, each kind in ABBA order (ours, theirs, theirs, ours), with a
  20 ms power sampler; one lease a path (v0.0.12-beta's board: the median of three leases).
- **Calls.** A cell is a lead or a trail only when the gap is larger than the same-binary spread (the larger side's
  (max - min) / min); otherwise it is a tie.
- **Energy.** Millijoules a call: the median power over each run's sustained plateau times its time a call.
- **Identity.** Each lease ran the FITQ card test beside the timing: 90 identity lines the same, 0 different.

### Board

Microseconds and millijoules a call on card 0, v0.0.12-beta's in brackets. "Call" runs every launch from the operands
through the combine; TensorFold's "step" is its whole MoE step (or, up to 4 rows, its fed call when faster); "gate/up"
is the first matrix kernel alone. "Call at value 5" is the same call with `--fitq_decode_integer_sums=5`.

| Width | Rows | Anemone call, us | Call at value 5, us | TensorFold step, us | Anemone gate/up, us | TensorFold gate/up, us | Anemone call, mJ | TensorFold step, mJ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| K2.5 | 1 | 36.4 (38.6) | 36.3 | 39.2 | 13.1 (13.1) | 21.7 | 5.16 (5.41) | 6.01 |
| K2.5 | 2 | 61.1 (63.2) | 60.3 | 53.9 | 24.2 (24.3) | 28.5 | 9.26 (9.55) | 8.11 |
| K2.5 | 4 | 97.4 (99.7) | 89.4 | 85.6 | 53.7 (53.8) | 48.7 | 14.69 (15.04) | 12.96 |
| K2.5 | 8 | 166.1 (168.6) | 155.2 | 151.9 | 103.7 (104.1) | 95.4 | 25.44 (25.81) | 23.32 |
| K2.5 | 16 | 325.1 (328.4) | 297.4 | 302.3 | 206.9 (207.2) | 192.9 | 50.02 (50.61) | 46.18 |
| K2.5 | 32 | 568.9 (577.5) | 554.8 | 537.4 | 366.0 (367.9) | 345.0 | 86.69 (88.11) | 82.56 |
| K2.5 | 64 | 906.2 (910.4) | 877.9 | 842.3 | 576.2 (573.7) | 537.9 | 139.58 (140.30) | 130.72 |
| K2 | 1 | 36.1 (38.5) | 34.6 | 35.5 | 13.0 (12.9) | 20.5 | 4.79 (5.19) | 5.40 |
| K2 | 2 | 54.7 (56.7) | 54.9 | 52.6 | 22.0 (22.0) | 26.1 | 8.14 (8.58) | 7.98 |
| K2 | 4 | 88.2 (90.9) | 82.5 | 81.5 | 46.6 (46.8) | 43.8 | 13.28 (13.85) | 12.34 |
| K2 | 8 | 148.0 (151.7) | 139.7 | 138.5 | 90.0 (90.0) | 82.5 | 22.28 (23.03) | 21.16 |
| K2 | 16 | 289.5 (293.4) | 268.1 | 270.7 | 180.6 (182.6) | 168.4 | 44.39 (45.03) | 41.20 |
| K2 | 32 | 446.6 (452.2) | 435.3 | 415.3 | 287.3 (287.9) | 264.0 | 68.92 (69.78) | 63.72 |
| K2 | 64 | 795.7 (808.1) | 773.4 | 720.5 | 499.3 (500.8) | 452.2 | 121.52 (124.25) | 110.40 |
| K3 | 1 | 38.5 (40.8) | 38.2 | 36.7 | 13.1 (13.1) | 17.9 | 5.71 (6.19) | 5.52 |
| K3 | 2 | 65.6 (67.9) | 64.9 | 56.4 | 30.2 (30.3) | 30.9 | 9.90 (10.32) | 8.57 |
| K3 | 4 | 104.3 (107.0) | 93.4 | 98.9 | 59.2 (59.6) | 59.3 | 15.89 (16.14) | 15.13 |
| K3 | 8 | 180.2 (183.3) | 167.8 | 165.9 | 114.6 (115.2) | 104.8 | 27.65 (28.11) | 25.56 |
| K3 | 16 | 358.2 (360.0) | 334.8 | 333.6 | 224.0 (225.7) | 214.9 | 55.06 (55.41) | 51.23 |
| K3 | 32 | 619.5 (626.3) | 620.0 | 584.8 | 399.0 (399.3) | 378.4 | 95.57 (95.31) | 89.48 |
| K3 | 64 | 1,076.5 (1,086.8) | 1,037.5 | 991.7 | 689.0 (690.7) | 644.8 | 162.04 (165.59) | 151.88 |

### Leads, ties and trails

Each column has 48 cells: four widths at twelve row counts, t2p5dt3 composed run by run. With one lease a path the
same-binary spread is narrower than over v0.0.12-beta's three leases, so fewer cells are ties.

| Column | Lead | Tie | Trail | Lead / tie / trail at value 5 | Trail on v0.0.12-beta |
| --- | ---: | ---: | ---: | ---: | ---: |
| gate/up alone | 9 | 1 | 38 | 21 / 7 / 20 | 38 |
| down alone | 38 | 4 | 6 | 39 / 4 / 5 | 10 |
| both products | 12 | 1 | 35 | 33 / 4 / 11 | 35 |
| Anemone call against TensorFold's products | 0 | 0 | 48 | 4 / 2 / 42 | 48 |
| Anemone call against TensorFold's step | 2 | 0 | 46 | 9 / 2 / 37 | 46 |
| all 240 cells | 61 | 6 | 173 | 106 / 19 / 115 | 177 |

**Where Anemone leads on the default path.**
- Down alone, 38 cells: every row count at K2, 2 to 64 rows at K2.5 but 24, and 2 to 16 and 48 rows at K3 (and
  t2p5dt3, which takes K3's down); at K2.5 13.0 us against 18.1 at 2 rows, 51.2 against 58.2 at 8.
- Both products at one row at every width (K2.5 22.3 us against 32.3, K2 20.1 against 32.1, K3 24.2 against 28.4,
  t2p5dt3 23.7 against 31.4); also at 2 rows at K2.5, K2 and t2p5dt3, at 4 rows at K2, K3 and t2p5dt3, at 6 rows at K2
  and at 3 rows at t2p5dt3.
- Gate/up at 1 and 2 rows at every width and at 3 rows at K2: at K2.5 13.1 us against 21.7 at one row, 24.2 against
  28.5 at two.
- The whole call leads TensorFold's whole step at one row at K2.5 (36.4 us against 39.2) and t2p5dt3 (36.6 against
  39.0), where v0.0.12-beta tied.

**At value 5** 106 cells lead (61 on the default path). Value 5 runs value 3's gate/up forms (the row table), so the
gate/up leads 21 cells and both products 33, and the whole call leads TensorFold's step at 9 cells: one row at K2.5, K2
and t2p5dt3, 4 rows at K3, 12 rows at K2 and K3, 16 rows at K2.5, K2 and t2p5dt3 (K2.5 at 16 rows 297.4 us against
301.4, K3 at 4 rows 93.4 against 98.9).

**Where Anemone trails.**
- Gate/up from 3 rows up on the default path, 38 cells: at K2.5 103.7 us against 95.4 at 8 rows, 576.2 against 537.9
  at 64. The trellis decode main loop and its surroundings have to get faster (Planned for v0.0.15).
- Down at one row at K2.5 and K3: 10.4 and 10.6 us against 9.9 and 9.8 (K2 leads, 8.5 against 11.5).
- The glue, the call less its products (the operands, the activation and the combine): 14.1 us at K2.5 one row (36.4
  against 22.3; v0.0.12-beta 16.3) and 35.7 us at 64 rows (906.2 against 870.5; v0.0.12-beta 39.4), where TensorFold's
  step adds 6.9 us to its products at one row and nothing measurable at 64. So on the default path the call trails
  TensorFold's step at every row count and width but one row at K2.5 and t2p5dt3.
- Energy follows time: the call's millijoules fell from v0.0.12-beta's in 20 of the board's 21 cells (K3 at 32 rows
  95.57 against 95.31) and stay above TensorFold's step wherever the call trails it but at K2 one row (4.79 against
  5.40, at a call 0.6 us slower).

**Exactness.** The decode glue runs in FP64 in a fixed order (the operands' Hadamard transform and peak, the
activation's sum over slices, the combine), so on the default path a call's outputs are bit-identical from run to run
and at every row count. Values 1 to 4 round each scale group's exact integer gate/up sum once where value 0 rounds each
slice to FP32: higher precision, not value 0's bits (3 and 4 give 1 and 2's bits). Value 5 adds TensorFold's down
arithmetic: its bits differ from value 0's, and a row's bits still do not depend on the call's rows. Each path's
digests were equal on all four CMPs (36 of 36 width, row and arm cells for value 0 and value 5), and four 1..64..1 row
sweeps of value 5 were batch-invariant.

### What changed in v0.0.13

- **Default path, the same bits** (`--fitq_decode_integer_sums=0`): the shared operand rows over eight blocks a row
  (calls of at most 16 rows), the lean products' passes at a constant count, the H128 lane levels as one FP64 add, and
  from 8 rows the combine in lane groups (four (row, H128 block) tasks a block, 8 lanes a route;
  `--exl3_tc_group_combine=0` the fallback).
- **Integer slice sums, opt-in** (`--fitq_decode_integer_sums` 1 to 4): the gate/up sums of each scale group as exact
  64-bit integers, finished once in FP64 (higher precision, not value 0's bits); 3 and 4 pick each call's gate/up form
  by its rows and width (the row table), with two warps an H128 block up to 4 rows, staged 16-byte down stores from 8
  rows, the quad activations at six blocks a multiprocessor, the weight words loaded past L1 and the plain sums as one
  pass loop, each with 1 and 2's bits.
- **TensorFold's down arithmetic** (`--fitq_decode_integer_sums=5`, TP4_FITQ's `--exactness=fast` on
  `--category=code`): the down's two slices summed in FP64 and rounded once to FP32 at every row, so a row's bits do
  not depend on the call's rows. heldout_dev_v1 (707,735 positions) against value 0: KL to the exact reference
  -0.000099 (95 % [-0.000387, +0.000213]), NLL -0.001600, top-1 +0.001 points. End to end (MIA, c1 / c4 / c8) code
  +2.4 / +3.9 / +4.8 %, but prose -10.7 / -7.3 / -7.0 %: its draft acceptance fell from 1.891 to 1.509 tokens a step
  at c1. So the set applies with category=code alone, and the balanced tuple keeps 0.
- **Measured and not taken:** the activation fed into the down launch and the operands into the gate/up launch (I3:
  slower at every cell, the waiting blocks hold multiprocessors), the combine in the down's last arrivals (slower),
  L2 evict-last on the down partials (P7: within noise), the quad spread's block ranges by cost (slower at the power
  cap), the LATE weight loads (more registers held at the cap).

### Planned for v0.0.15

1. **The gate/up loop's surroundings.** At K2.5 the census counts 4.92 million instructions outside the main loop
   against TensorFold's 3.64: the item-state stores, the post-loop move and reload, the load prologue and the epilogue.
2. **The glue at 2 to 8 rows**, where the call trails TensorFold's step by the operands, activation and combine.

## Encoder

### What this release has

- **The FITQ file reader and writer.** `tools/convert/fitq_file.py` implements the FITQ 1.0 container from the format
  specification: the header and its integrity keys, the packed and sign parts and the reader's refusals.
  `fitq_file.py check --payload` verifies every record's SHA-256.
- **The code search.** A CPU reference search (`fitq_trellis.c`) and a card search (`fitq_trellis.cu`,
  `fitq_beam.cu`): the card beam search takes keep 8 to 512, closure lookahead and a wider tail beam, and gives the CPU
  reference's words bit for bit. The row-scale refit sums (`fitq_refit.cu`) match their CPU reference on every card.
  Fixtures and card tests cover all three.
- **Calibration captured from the engine itself.** `DIAG_MOE_STATS` records per-expert input sensitivities and
  `DIAG_MOE_ROWS` each routed FFN input row with its six routes; a capture sends one conversation a request (no
  packing seams), so every captured row is one real token of one conversation.
- **Block LDLQ.** `fitq_ldlq.py` encodes the routed experts with block LDLQ error feedback, its input Hessians built
  from the captured rows with damping and count-aware shrinkage toward the layer mean, a closed-form row-scale refit
  and the beam search; `fitq_encode.py` keeps the plain (Hessian-free) path and `fitq_moe_stats.py` turns captured
  statistics into sensitivities.
- **Independent verification.** `fitq_verify.py` decodes every record from the format specification alone and
  compares it with the original weights (relative RMS and cosine a record).
- **Map building.** `fitq_sidecar.py` writes an EXL3-layout checkpoint of one or more FITQ files, `make_hybrid.py`
  joins it with the original checkpoint and `make_virtual_pack.py` writes the map, each build printing its byte total
  ([MODEL_DATA.md](../MODEL_DATA.md)).
- **Refit row scales in a map (new in v0.0.13).** `fitq_index.py` lists a map's records in the order its row scales
  follow; `fitq_sidecar.py --srow --srow-index` writes float32 refit row scales into the sidecar with no FP16
  rounding; `srow_transfer.py` carries a refit onto partly re-encoded records; `map_plan_check.py` checks a map
  against the TP4 stage plan's width rules on the CPU before any card is used.
- **Width allocation (experimental).** `fitq_allocate.py` chooses, for each expert, between t2p5 and a narrower or wider
  code (t2 or t3) at the selection's original aggregate gate/up trellis size (bytes may move between layers), from
  measured sensitivities and per-expert routed energy; `fitq_sidecar.py --selection` writes the choice, and TP4_FITQ
  serves the resulting mixed-width layers as two expert groups. Its first registered use is v0.0.13 work.
- **Calibration balancing (experimental).** `fitq_calibration.py` selects complete off and low effort pairs within
  each calibration domain and binds assistant logit masks to the rendered conversations for separate sensitivity
  runs.

### Measured quality

**The published FITQ model.** v0.0.13-beta publishes the encoder's best map as
[anoane/DeepSeek-V4.1-Flash-1017-fitq-hybrid-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1017-fitq-hybrid-3.0bpw):
the routed experts of its 34 FITQ layers in Anemone's EXL3 layout (36 files, 163,070,325,018 bytes, each file's
SHA-256 in `SHA256SUMS`), served with the official checkpoint at exactly the byte budget of the public v3 map
(434,862,387,200 bytes, with v3's layer widths; layers 9, 24-26, 28 and 29 keep their original experts). The map
rebuilt from those files alone by `make_hybrid.py` and `make_virtual_pack.py` has the same served bytes, segments,
sources and descriptor, apart from the map's own name and the two JSON files' SHA-256, as the measured one.
Recipe: block LDLQ on a 502-conversation self-calibration capture across
six domains joined with an earlier calibration capture, then an end-to-end row-scale refit. It is v0.0.12-beta's best
map (an R&D map then), so its dev-set numbers below are unchanged; this cycle's re-encodes of six layers did not beat
it (Research below). The v3 map is the hybrid of
[mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb) v3 over the
[Mbelli1 FITQ 3.0 bpw](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw) checkpoints; r1 is
[Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB);
A4NX 3.0 is [Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB)
on TP4_A4NX, at its own byte count.

**Held-out dev set, equal bytes.** 1,385 windows of 511 positions, 707,735 positions in all, scored on TP4_FITQ
against the original model's PP5 output. KL is over the reference's 64 most likely tokens and one pooled tail bin.
Differences are paired, ± one bootstrap standard error over texts (2,000 resamples).

| | Anemone FITQ (published) | v3 | r1 | A4NX 3.0 |
| --- | ---: | ---: | ---: | ---: |
| Bytes | 434,862,387,200 | 434,862,387,200 | 432,989,106,176 | its own |
| KL | 0.057504 (0.057504) | 0.055787 | 0.060120 | 0.06712 |
| NLL | 1.746614 (1.746614) | 1.750802 | 1.752409 | 1.74694 |
| PPL | 5.73515 (5.73515) | 5.75922 | 5.76848 | 5.73702 |
| Top-1 agreement with the original | 92.045 % (92.045 %) | 92.221 % | 91.961 % | 91.43 % |
| KL 95th / 99th percentile | 0.2383 / 0.7334 | 0.2332 / 0.7192 | 0.2534 / 0.7841 | |
| Top-1 changes where the original is at least 90 % sure | 0.2544 % | 0.2225 % | 0.2482 % | |

Values in brackets are v0.0.12-beta's best map's, the same map. The A4NX 3.0 column is the engine's existing score of
that map on the same windows (TP4_A4NX), not an equal-byte comparison; against it the published model's KL is
-0.00961 ± 0.00041 and its NLL -0.00033 ± 0.00084.

The original model scores NLL 1.743992 (PPL 5.72013) on the same positions.

**The encoder does not yet beat v3 on KL or top-1.** At equal bytes the published map has KL 0.057504 against 0.055787
(+0.001717 ± 0.000389), top-1 agreement 92.045 % against 92.221 % (-0.176 ± 0.039 points), and slightly heavier KL
tails and more high-confidence top-1 changes. It is better on NLL, 1.746614 against 1.750802 (-0.004188 ± 0.000790;
PPL 5.735 against 5.759), closer to the original model's. It beats r1 on KL, NLL and top-1.

**A second held-out set, measured differently (labelled; not combined with the dev set).** The encoder's own
forward (`tp4_bf16` recipe, full-vocabulary KL against the original model) on the even half of 92 fresh sequences
(46 sequences, 61,328 positions), which chose the published map among this cycle's candidates:

| fresh92 held-out half | Anemone FITQ (published) | v3 |
| --- | ---: | ---: |
| KL | 0.033447 | 0.044179 |
| Top-1 agreement with the original | 94.914 % | 94.037 % |

On this set the published map leads v3; on the dev set v3 leads. The two differ in texts, positions, KL partition
and forward (the engine's TP4_FITQ against PP5 output, or the measure's BF16 recipe), so neither number stands in for
the other.

**Extended metrics of the published map**, from a re-score with an extended score store (at every position the
candidate's log-probabilities at the reference's 64 tokens, its maximum and its top five). The extended build's
ordinary scores are byte-identical to the scoring build's on a calibration fixture and on all 1,385 dev windows, and
its new values match a full-vocabulary recomputation to 1e-14. Values ± one bootstrap standard error; the v3 and r1
re-scores with this store remain open.

| Metric | Anemone FITQ (published) | Original model |
| --- | ---: | ---: |
| Reverse KL (candidate against original), 64 + tail partition | 0.05653 ± 0.00102 | |
| Jensen-Shannon divergence, same partition | 0.01201 ± 0.00022 | |
| Original's top-1 within the candidate's top five | 99.656 % ± 0.011 | |
| Top-five overlap with the original's top five | 86.83 % ± 0.07 | |
| Same top-five set | 45.22 % ± 0.22 | |
| Text token within the top five | 83.52 % | 83.57 % |
| Mean reciprocal rank of the text token (top five) | 0.72711 | 0.72781 |
| Mean entropy (64 + tail partition) | 0.88039 | 0.88172 |
| Mean absolute entropy change a position | 0.0905 ± 0.0013 | |
| Mean maximum probability | 0.74617 | 0.74720 |
| Calibration error (15 bins, against the text token) | 0.08950 | 0.08969 |
| Probability on the original's top-1 token | 0.73350 | 0.74720 |

Certainty and calibration stay close to the original: entropy 0.0013 nats lower, maximum probability 0.0010 lower,
calibration error unchanged within its standard error (-0.00019 ± 0.00024).

**Public golden corpus.** The [golden dataset](https://huggingface.co/datasets/anoane/anemone-ds41f1017-golden)'s 381
held-out cases (58,531 positions), scored against the exact model over the full vocabulary. Differences are paired, ±
one case-clustered bootstrap standard error (2,000 resamples):

| | Anemone FITQ (published) | v3 | A4NX 3.0 | Published - v3 |
| --- | ---: | ---: | ---: | ---: |
| KL | 0.027879 (0.031635) | 0.029063 | 0.037615 | -0.001184 ± 0.000593 |
| NLL | 0.100696 (0.105754) | 0.100088 | 0.111031 | +0.000608 ± 0.001066 |
| Top-1 agreement with the exact model | 97.041 % (96.778 %) | 97.084 % | 96.504 % | -0.043 ± 0.072 points |

Values in brackets are v0.0.12-beta's golden figures, which were on an earlier block-LDLQ map, not on its best map.
On this set the published map has a lower KL than v3 (the 95 % interval [-0.002275, +0.000037] just reaches zero),
NLL and top-1 agreement at noise: the reverse of the dev set's KL order. Against A4NX 3.0 it is lower on KL
(-0.009736 ± 0.000762) and NLL (-0.010335 ± 0.001181), and higher on top-1 agreement (+0.536 ± 0.078 points). With
`--fitq_decode_integer_sums=5` (TP4_FITQ's `--exactness=fast` set with `--category=code` only, SERVER_PROFILES.md)
the same map scores KL 0.028105,
NLL 0.101011 and top-1 agreement 97.058 %; against the default sums, KL +0.000226 ± 0.000249, NLL +0.000315 ±
0.000421, top-1 agreement +0.017 ± 0.042 points, all at noise.

### Research: v0.0.13 results and v0.0.15

None of it changes a default. Every candidate is chosen at exactly v3's byte budget on a held-out set; the public
golden corpus gives the final verdict.
- **Six layers re-encoded (v0.0.13, not shipped).** Layers 4, 12, 17, 22, 31 and 35 re-encoded with the six-domain
  corpus below and a stronger search (t2p5 gate/up at keep 512 with closure lookahead; t3 at keep 128 with a
  256-wide tail), joined into the published map with either their own row scales (HYB) or the published map's
  end-to-end refit carried onto them (HYBa). Their held-out layer output error fell (-7.2e-4 summed over the six
  layers, [-2.1e-3, +4.2e-4]), but on the fresh92 held-out half the whole model got worse: KL +0.001844
  [+0.000515, +0.003525] (HYB) and +0.001013 [-0.000345, +0.002743] (HYBa) against the published map, NLL and top-1
  flat (95 % paired bootstrap intervals over the 46 sequences). Per-layer gains do not survive without the
  end-to-end row-scale refit, so a re-encoded map must end with its own end-to-end refit pass (v0.0.15).
- **Two-sided LDLQ for the routed down projection (not adopted).** The six layers' down experts encoded again with an
  output-side Hessian as well. On held-out rows of the calibration capture each layer's output error fell 6-15 %
  (the down projection's 29 %), but on a second held-out set (74 windows across six domains, every position) it rose
  on five of the six layers (the down projection's +23 %), so the registered gate keeps the one-sided encode.
- **Per-expert width choice at equal bytes.** The allocator above, from two-point layer sensitivities of the dev-free
  probe conversations and per-expert routed energy (capped at 20 times each layer's median).
- **A six-domain calibration corpus with per-group capture:** 603 conversations, about 1.04 million tokens, with a
  stronger search at t2 and t2p5 and an alternate t3/t2 encode of gate/up. The whole-map encode on it, ending with
  its own end-to-end refit, is v0.0.15 work.
- **FITQ 1.0.4 alignment.** Adopted or confirmed: scored-token-weighted domain sensitivity, routed-energy
  winsorization, single-document capture, and its evaluation metrics (pooled and per-document KL, reverse KL, top-5
  match, high-confidence flips, delta PPL). Its self-calibration balancing (anchor share, water-filling, thinking
  shares) remains.
- **Router flips.** A capture of the routed expert sets first measures how much of the remaining error comes from
  changed routing; healing the router by refitting it changes non-expert tensors and is a separate decision.
- **The encoder plan:** better calibration data (corpus, self-calibration, agent and tool traces, long context),
  better Hessian models (two-sided LDLQ, pooled Fisher factors, count-aware regularization), search effort and
  closure, model-level allocation objectives, and, once ahead, an all-t3 model and careful replacement of the original
  MXFP4 layers where decode is measurably slower.
