<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# FITQ at v0.0.12-beta: decode kernels and encoder

Anemone serves FITQ 1.0 checkpoints of DeepSeek-V4.1-Flash-1017 on GPU split TP4_FITQ (`--placement=tp4_fitq`, R&D,
opt-in, lossy) and ships an in-tree encoder that writes such checkpoints from the original weights. This page records
where both stand at v0.0.12-beta, measured on 12 December 2026 (UTC) on CMP 170HX cards capped at 150 W, and what is
left for v0.0.13. The serve rates against vLLM on the same weights are in
[RELEASE_NOTES.md](../../../../RELEASE_NOTES.md#measured). No upstream source is included: FITQ
([Morrowmake/fitq](https://github.com/Morrowmake/fitq)) and TensorFold
([ashhart/TensorFold](https://github.com/ashhart/TensorFold)), both Apache-2.0, are credited for their designs.

## Decode kernels

The FITQ tensor-core MoE decode call of one layer, against TensorFold at
[aef8bcb6b](https://github.com/ashhart/TensorFold/tree/aef8bcb6b414225d9859a079ccb47596ec7c3677), built and run at the
same geometry on the same cards.

- **Builds.** Anemone's v0.0.12 decode path (source `ea49bf6d`, the decode kernels of this release) against
  TensorFold aef8bcb6b.
- **Widths.** K2, K2.5, K3 and t2p5dt3 (K2.5 gate/up with K3 down).
- **Row counts.** 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48 and 64 decode rows a call.
- **Timing.** Sustained graph replay on one card at a time; each cell is the median of three separate leases, with
  about six runs a side in each.
- **Calls.** A cell is called a lead or a trail only when the gap is larger than the same-binary spread; otherwise it
  is a tie.
- **Identity.** Every lease passed the identity gates: the FITQ card test's 90 identity lines were the same, and all
  604 timed cells exited cleanly.

Each width and row count gives five cells, 240 in all: gate/up alone, down alone, both products, the whole call
against TensorFold's products, and the whole call against TensorFold's step.

### Board

Microseconds a call. "Call" runs every launch from the operands through the combine; TensorFold's "step" is its whole
MoE step; "products" are the two matrix kernels only.

| Width | Rows | Anemone call | TensorFold step | TensorFold products | Anemone products |
| --- | ---: | ---: | ---: | ---: | ---: |
| K2 | 1 | 38.5 | 35.5 | 32.1 | 22.1 |
| K2 | 2 | 56.7 | 52.7 | 45.6 | 40.6 |
| K2 | 4 | 90.9 | 81.6 | 75.0 | 74.0 |
| K2 | 8 | 151.7 | 138.8 | 132.0 | 137.4 |
| K2 | 16 | 293.4 | 272.2 | 269.5 | 276.1 |
| K2 | 32 | 452.2 | 417.2 | 414.8 | 432.0 |
| K2 | 64 | 808.1 | 721.4 | 715.2 | 753.3 |
| K2.5 | 1 | 38.6 | 39.2 | 32.3 | 22.3 |
| K2.5 | 2 | 63.2 | 53.9 | 46.8 | 45.4 |
| K2.5 | 4 | 99.7 | 85.6 | 78.6 | 82.0 |
| K2.5 | 8 | 168.6 | 151.5 | 150.8 | 158.1 |
| K2.5 | 16 | 328.4 | 303.5 | 299.2 | 312.0 |
| K2.5 | 32 | 577.5 | 539.5 | 538.6 | 554.1 |
| K2.5 | 64 | 910.4 | 844.4 | 841.9 | 871.0 |
| K3 | 1 | 40.8 | 36.8 | 28.4 | 24.4 |
| K3 | 2 | 67.9 | 56.4 | 49.3 | 50.2 |
| K3 | 4 | 107.0 | 99.1 | 92.4 | 90.8 |
| K3 | 8 | 183.3 | 166.3 | 166.0 | 174.0 |
| K3 | 16 | 360.0 | 333.9 | 332.3 | 345.4 |
| K3 | 32 | 626.3 | 584.0 | 580.3 | 605.3 |
| K3 | 64 | 1,086.8 | 996.2 | 990.5 | 1,029.8 |
| t2p5dt3 | 1 | 38.6 | 39.1 | 31.6 | 23.7 |
| t2p5dt3 | 2 | 63.8 | 54.3 | 47.1 | 38.9 |
| t2p5dt3 | 4 | 103.4 | 85.5 | 81.5 | 82.1 |
| t2p5dt3 | 8 | 173.5 | 152.6 | 155.0 | 161.0 |
| t2p5dt3 | 16 | 341.1 | 312.8 | 309.5 | 323.9 |
| t2p5dt3 | 32 | 595.7 | 551.5 | 548.0 | 570.2 |
| t2p5dt3 | 64 | 970.0 | 893.9 | 883.8 | 923.8 |

### Leads, ties and trails

Each column has 48 cells: four widths at twelve row counts. The last count on v0.0.11-beta's kernels had 181 to 183
trailing cells.

| Column | Lead | Tie | Trail | Trail on v0.0.11-beta |
| --- | ---: | ---: | ---: | ---: |
| gate/up alone | 8 | 2 | 38 | 38 |
| down alone | 32 | 6 | 10 | 12 |
| both products | 10 | 3 | 35 | 37 |
| Anemone call against TensorFold's products | 0 | 0 | 48 | 48 |
| Anemone call against TensorFold's step | 0 | 2 | 46 | 46 to 48 |
| all 240 cells | 50 | 13 | 177 | 181 to 183 |

**Where Anemone leads.**
- Down alone at 2 to 12 rows at every width (32 cells lead, 6 tie); at K2.5 14.1 us against 18.2 at 2 rows, 51.9
  against 58.3 at 8.
- Both products at one row at every width: K2 22.1 us against 32.1, K2.5 22.3 against 32.3, K3 24.4 against 28.4,
  t2p5dt3 23.7 against 31.6; also at 2 rows at K2, K2.5 and t2p5dt3, at 4 rows at K2 and K3, at 3 rows at t2p5dt3.
- Gate/up at 1 and 2 rows: at K2.5 13.1 us against 21.8 at one row, 24.3 against 28.5 at two.
- The whole call ties TensorFold's whole step at one row at K2.5 (38.6 us against 39.2) and t2p5dt3 (38.6 against 39.1).

**Where Anemone trails.**
- Gate/up from 3 rows up, 38 of the 40 cells from 3 to 64 rows: at K2.5 104.1 us against 95.6 at 8 rows, 573.7
  against 538.4 at 64. With the per-slice finish and stores removed altogether (a knockout measurement) gate/up still
  took 98.1 and 548.5 us there, so exact integer sums alone cannot close the column: the trellis decode main loop
  itself has to get faster.
- Down at one row: 10.6 us at every width, against 9.8 to 9.9 at K2.5, K3 and t2p5dt3 (11.5 at K2, where Anemone
  leads). The one-row floor is not yet explained.
- The glue, the call less its products (the operands, the activation and the combine): 16.3 us at K2.5 one row (38.6
  against 22.3) and 39.4 us at 64 rows (910.4 against 871.0), where TensorFold's step adds 6.9 and 2.5 us to its
  products. The call therefore trails TensorFold's step at every row count and width except one row at K2.5 and
  t2p5dt3, where it ties (one row at K2: 38.5 against 35.5 us; K3: 40.8 against 36.8).

**Exactness.** The decode glue runs in FP64 in a fixed order (the operands' Hadamard transform and peak, the
activation's sum over slices, the combine), so a call's outputs are bit-identical from run to run and at every row
count; each board lease checked it on the FITQ card test. An accumulation that keeps the gate/up sums as exact 64-bit
integers across slices is built on a research branch, not in this release: its atomic short form measured 4 to 17 %
slower than the FP64 path, and a long-form grouping is the remaining candidate. It is planned as an opt-in knob, with
the FP64 path staying the default.

### Planned for v0.0.13

Built or designed; none of it is in v0.0.12-beta.
1. **The glue, bit-identical by design**, each item with no register spill and the same output bits (the H128 lane
   levels and the lean products' constant rewrite existing entries; the others add entries):
   the H128 lane levels as one FP64 add with a reworked combine; pair-indexed activations for calls of 13 to 64 rows;
   quarter-warp activations for calls of at most 12 rows; the shared operand rows over eight blocks a row; the lean
   products' pass as a compile-time constant. Next: card identity runs and timed cells, then the knobs and the default.
2. **Integer slice sums, opt-in:** exact 64-bit integer gate/up sums for the short forms, and by scale group for the
   long forms of 27 to 64 rows. So far the atomic form costs time at short calls; the long forms' groups of two slices
   are the candidate. Next: timing, CMP and PRO determinism records and the quality metrics.
3. **TensorFold's own fastest paths** (its one-row and 16-token paths), measured to set the real target before any
   structural change.
4. **Fewer launches at 1 to 8 rows:** the operands inside the gate/up prologue at 1 and 2 rows, the activation fed
   into the down kernel at up to 4 rows, the combine folded into the down epilogue at up to 8 rows.
5. **The gate/up main loop**, which has to get faster for the gate/up column to lead from 3 rows up.
6. **Product items:** two-slice runs for the short down form, a down K-split at up to 2 rows, L2 cache hints on the
   weight stream (measured from a cold cache).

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
- **Width allocation (experimental).** `fitq_allocate.py` chooses, for each expert, between t2p5 and a narrower or wider
  code (t2 or t3) at the selection's original aggregate gate/up trellis size (bytes may move between layers), from
  measured sensitivities and per-expert routed energy; `fitq_sidecar.py --selection` writes the choice, and TP4_FITQ
  serves the resulting mixed-width layers as two expert groups. Its first registered use is v0.0.13 work.
- **Calibration balancing (experimental).** `fitq_calibration.py` selects complete off and low effort pairs within
  each calibration domain and binds assistant logit masks to the rendered conversations for separate sensitivity
  runs.

### Measured quality

The encoder's best map (an R&D map, not published) is built at exactly the byte budget of the public v3 map
(434,862,387,200 bytes, with v3's layer widths): block LDLQ on a 502-conversation self-calibration capture across six
domains joined with an earlier calibration capture, then an end-to-end row-scale refit. The v3 map is the hybrid of
[mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb) v3 over the
[Mbelli1 FITQ 3.0 bpw](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw) checkpoints; r1 is
[Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB).

**Held-out dev set, equal bytes.** 1,385 windows of 511 positions, 707,735 positions in all, scored on TP4_FITQ
against the original model's PP5 output. KL is over the reference's 64 most likely tokens and one pooled tail bin.
Differences are paired, ± one bootstrap standard error over texts (2,000 resamples).

| | Anemone FITQ (best) | v3 | r1 |
| --- | ---: | ---: | ---: |
| Bytes | 434,862,387,200 | 434,862,387,200 | 432,989,106,176 |
| KL | 0.057504 | 0.055787 | 0.060120 |
| NLL | 1.746614 | 1.750802 | 1.752409 |
| PPL | 5.73515 | 5.75922 | 5.76848 |
| Top-1 agreement with the original | 92.045 % | 92.221 % | 91.961 % |
| KL 95th / 99th percentile | 0.2383 / 0.7334 | 0.2332 / 0.7192 | 0.2534 / 0.7841 |
| Top-1 changes where the original is at least 90 % sure | 0.2544 % | 0.2225 % | 0.2482 % |

The original model scores NLL 1.743992 (PPL 5.72013) on the same positions.

**The encoder does not yet beat v3 on KL or top-1.** At equal bytes its best map has KL 0.057504 against 0.055787
(+0.001717 ± 0.000389), top-1 agreement 92.045 % against 92.221 % (-0.176 ± 0.039 points), and slightly heavier KL
tails and more high-confidence top-1 changes. It is better on NLL, 1.746614 against 1.750802 (-0.004188 ± 0.000790;
PPL 5.735 against 5.759), closer to the original model's. It beats r1 on KL, NLL and top-1.

**Extended metrics of the best map**, from a re-score with an extended score store (at every position the
candidate's log-probabilities at the reference's 64 tokens, its maximum and its top five). The extended build's
ordinary scores are byte-identical to the scoring build's on a calibration fixture and on all 1,385 dev windows, and
its new values match a full-vocabulary recomputation to 1e-14. Values ± one bootstrap standard error; the v3 and r1
re-scores with this store are scheduled for v0.0.13.

| Metric | Anemone FITQ (best) | Original model |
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
held-out cases (58,531 positions), scored against the exact model over the full vocabulary, on an earlier block-LDLQ
map: KL 0.031635 against v3's 0.029063, top-1 96.778 % against 97.084 %, NLL 0.105754 against 0.100088. The golden
set runs only after a dev-set win, so the best map has no golden number yet.

### Research for v0.0.13

None of it is in v0.0.12-beta, and none of it changes a default. Every candidate is chosen on the held-out dev set at
exactly v3's byte budget; the public golden corpus gives the final verdict, run only after a dev-set win.
- **Per-expert width choice at equal bytes.** The allocator above, from two-point layer sensitivities of the dev-free
  probe conversations and per-expert routed energy (capped at 20 times each layer's median).
- **A six-domain calibration corpus with per-group capture:** 603 conversations, about 1.04 million tokens, with a
  stronger search at t2 and t2p5 and an alternate t3/t2 encode of gate/up. Layers 0-23 and 27 are encoded; layers
  30-39 need their capture and encode, then a refit, one equal-byte map and one dev-set look.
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
