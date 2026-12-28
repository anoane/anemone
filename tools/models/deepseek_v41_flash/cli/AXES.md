<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Axis table: DeepSeek-V4.1-Flash

Generated from `tools/cli/axes.json` (the engine's sections) and `tools/models/deepseek_v41_flash/cli/axes.json` (the model's) by `tools/cli/generate_axes.py`.
Registry SHA256: `3624e1074c21606080162228b98ba4f4219ba0ba425bd6a3a90fe7ccb18f425b` (engine), `6a0e7c18ac81555af91b3bbdb2820e42d5e6c68a9d4ae3b23935b099cdc71727` (model).

The four axes and their domains are the engine's: [tools/cli/AXES.md](../../../cli/AXES.md).

| Exactness tier | Error class | Current admission |
| --- | --- | --- |
| exact | Original weights: official-reference arithmetic on the admitted PP THIN serial M1 scope. EXL3: reference arithmetic (EXL3: not official-exact). | GPU split PP5: the original_reference_serial_m1 recipe; GPU split TP4_PRO: holds exact; GPU split TP4_EXL3: the exl3_exact_shaping recipe; GPU split TP4_A4NX: holds exact; GPU split TP4_FITQ: holds exact; GPU split PP5_A4NX: holds exact. |
| balanced | Each GPU split composes its base (its measured route's knobs over the raw engine defaults: draft-only, and on TP4_EXL3 relaxed numerics with the BF16 wire) with the measured knob set of each selected axis value; every set is same-bits or draft-only, so balanced adds no lossy arithmetic. Exact/EXL3 contracts are unchanged. | Current-arithmetic knob sets per GPU split; scope below. |
| fast | A fast tuple is its balanced tuple and its GPU split's fast set. On PP5 the set is the pool's FP4 records (--attention_pool_fp4=1, lossy with a measured loss) and, under focus=prefill, a layout that spends the memory they free; the other GPU splits have none. Other lossy arithmetic is opt-in and needs paired numerical and whole-workload receipts. | Additional lossy routes are held: no admitted empirical error budget or complete paired numerical/whole-workload receipts. This hold does not prohibit identical non-lossy balanced plans. |

Each GPU split has its own table below. Original official-reference arithmetic is scoped to its
admitted serial M1 recipe. EXL3 uses the label **reference arithmetic (EXL3: not official-exact)** when
compatible forms are qualified.

- --placement picks the GPU split; without it the split is PP5, the engine default. An unset axis takes its balanced value, so a generate or serve without axis flags runs the split's all-balanced row: its base. --axes=off runs the raw engine defaults with nothing inserted.
- Original versus EXL3 is a weight-family admission condition, not a fifth preset axis. The runtime uses explicit placement or the existing PP5 default.
- Explicit low-level knobs override inserted settings; ordinary validation still refuses invalid combinations. Overrides change the measured recipe.
- All balanced choices retain current HC/current forms and add no new lossy arithmetic. A separate R component result is not a complete S official-error measurement.
- Context and sessions are the user's: the raw defaults are 1M context per session (--context_tokens=1048576) and, on serve, --session_slots=max (the most sessions of that context that fit the cards, up to the split's served bound: TP4_PRO at most 6 sessions and 1.5M session tokens; refused when none fits, the context never shrunk), and no axis set pins either (9 Nov); only the exact reference recipes keep their own geometry (one session; PP5's at 512 tokens). Startup prints how many sessions fit at the context on every serve. Concurrency=balanced adds nothing. On TP4_EXL3, concurrency=multiple's BATCH set applies on serve up to --session_slots=32 (max: the fit's count up to 32) and above it runs the concurrency=balanced row; a concurrency=balanced serve takes it where BATCH fits at least as many sessions as thin steps and 2, at max also where it fits a full step of 8 (on the elastic pool, and on the static one from 32,768 tokens on), then serves as many as BATCH fits (the command reruns once, before any weight loads). Original single-user decode is fastest on GPU split TP4_PRO at pipeline depth 2: pass --placement=tp4_pro. On PP5, concurrency=single is --rows=6 at the default depth 5 (r7c g3).
- Balanced-code selection must maximize code among feasible choices: non-code margins and no-worse default Fraser median/worst/pause comparisons require same-epoch measurements.
- The table holds one row per GPU split and full tuple. A partial selection fills each unset axis with balanced (concurrency with single under exact).
- Seven-bucket entries are targets for the recorded scope; every unlisted bucket and every missing accuracy/capacity gate remains unqualified.
- PP5 and TP4_PRO recipes yield the draft block, depth, policy and session acceptance (and TP4_PRO's rows) to category=code and focus=decode: the recipe's measured values (fixed policy 0, which is no Original CLI default) run wherever those sets give none. TP4_EXL3 sets take the CLI draft policy (fixed for one session, as a serve at the default 1M runs, where one fits: cli_fit.c single_session_defaults; rate on BATCH and for several sessions) and the BATCH core default (source/engine/cli/ DEFAULT_BATCH_CORE_ONCE, 3), so a change to those defaults changes those rows; explicit user controls still win.
- Legacy original TP4_PRO and PP5 routes existed in main7d86c45. The current table also pins newer O/HC controls to zero and therefore requires the merged main75/S parser. PP5 layouts remain single argv items with embedded spaces; generated settings use newline separators, never shell parsing. S07 cold-prefix measurements are source-scoped separately from inherited O warm results. Generate keeps its one-slot default and pipeline2; serve selects one serial TP slot or eight PP5 slots at measured depth8.
- Exactness=exact selects the split's reference recipe as a second baseline: the other three axes add nothing and concurrency must be single or unset. PP5's is the PP THIN serial M1 recipe and TP4_EXL3's the exact-shaping set (exl3_exact_shaping: exact numerics, the reference order and the FP32 wire; reference arithmetic, EXL3: not official-exact); TP4_PRO holds exact. Explicit vision remains held. Recipe arithmetic/placement overrides must retain the admitted exact values.
- Exactness=fast has an empty set on every split but PP5 (the pool's FP4 records) and TP4_FITQ (--fitq_decode_integer_sums=5, with category=code alone), so elsewhere a fast tuple equals its balanced tuple, with the same argv and exclusions. A lossy knob enters only the fast set, with its measured loss.
- Retained route proposals below are metadata only: no argv is inserted from them. Each proposal names all four axes, constraints, old fallback and missing gates. An explicit low-level knob from an unintegrated branch is not thereby accepted by this binary.
- The banked PP5/session6 route remains raw-only, with its lower TTFT and numerical scope retained. No axis value enables banking.
- Each knob belongs to one axis per split (generate_axes.py refuses a second owner), except a recipe's yielded fallback: a yielded knob is set by its recipe and exactly one other axis, whose value wins where it gives one. Session acceptance and the other measured modifiers enter only after their per-split confirmation: focus=decode carries arm 1 (session acceptance 6) on PP5 (r1m) and TP4_PRO (r5s); every other Original non-exact row takes the CLI value 0. No-axis defaults and exact/EXL3 contracts are unchanged.
- --load_piece_mib (the load's read size: the PP piece and staging slot, the TP host arena's chunk) changes load time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): its measured value comes from the storage profile's load section (anemone autotune --stage=load), and the knob wins over the profile, the profile over the default (0: 16 MiB).
- --engram_io_threads, --engram_spin_us and --engram_io_pin (step I/O's threads a copy, completion spin window and pinning, active only while Engram tables are read from disk) change I/O time and CPU only, with the same bits. They belong to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): serving A/B found the step-I/O variants within noise in tok/s at C1-C8 and in TTFT, so no value has a measured gain to map. Their measured values come from the storage profile's engram section (anemone autotune --stage=engram), and the knob wins over the profile, the profile over the default (2 threads a copy, 200 us, pinned). A per-value split (single from D1, multiple from D2-D8, ttft from P1 and P2) enters only after a serving gain at that value.
- --fitq_shared_operand_rows (FITQ's TC MoE gate/up operands, decode and prefill, once a row on a layer whose routed gate and up suh the load finds all equal, per pair on every other layer) changes time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): only FITQ layers read it, its default 2 is automatic (the load's per-layer check; each shared row over 8 blocks in decode calls of at most 16 rows), 1 takes one block a row and 0 forces per pair.
- --fitq_layer_input_scales (a FITQ layer whose routed gate and up suh all match stores it once a card, not in each of its 768 matrices) changes a card's free memory only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): only FITQ layers read it, and 0, every matrix its own, is the fallback.
- --fitq_decode_pointer_passes (FITQ's lane-stream decode TC MoE products at two blocks: the passes at running pointers, a loop of a constant count, two passes a turn where they fit and the column sums by dp4a) changes decode time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): only FITQ layers at --fitq_decode_k_order=3 and --fitq_decode_two_blocks=1 read it, and 0 is the fallback.
- --fitq_decode_lean_items (the pointer passes' FITQ decode TC MoE products with lean items: a hi lane and its lo partner each finishing half the outputs from one 32-bit exchange a sum) changes decode time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): only FITQ layers at --fitq_decode_k_order=3, --fitq_decode_two_blocks=1 and --fitq_decode_pointer_passes=1 read it, its default 1 holds on every axis value of every split, and 0 is the fallback.
- --fitq_decode_activate_ahead (FITQ's lane-order decode TC MoE activations: the short forms' with each warp its own pair lookup and every slice's partials in flight at once, one block a multiprocessor) changes decode time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): only FITQ layers at --fitq_decode_k_order 2 or 3 read it, calls of more than 74 pairs (12 rows) keep the base activations, its default 1 holds on every axis value of every split, and 0 is the fallback.
- --fitq_prefill_form (FITQ's prefill TC MoE operands and products: 0 FP16 hi/lo planes, 1 two INT8 planes a value as the decode's I8X2, exact s32 sums) changes prefill time and the bits. It belongs to the exactness axis with every value empty: 1 is TP4_FITQ's own default (as --exl3_tc_form's), so balanced and fast run it, and 0 is the fallback; exact is held on TP4_FITQ, and a reference recipe there would keep 0. Only FITQ layers of the lane stream with shared operand rows read it; DIAG_MOE_STATS, whose sums read FP16 rows, takes 0.
- --exl3_prefill_form (a mul1 map's prefill TC MoE operands and products: 0 FP16 hi/lo planes, 1 two INT8 planes a value over weight codes rounded to a byte, exact s32 sums) changes prefill time and the bits. It belongs to the exactness axis with every value empty: 0 is the default everywhere, 1 being other bits; exact keeps 0. Only mul1 layers whose experts are one width a rank read it (--exl3_expert_rotation 0 or 3); DIAG_MOE_STATS, whose sums read FP16 rows, takes 0.
- --fitq2_fast (a FITQ 2.0 layer's experts by their fast launches: 1 a step's, 2 a chunk's, 4 a step's shared expert beside them, 0 the plain ones) changes time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): only FITQ 2.0 layers read it, its default 3 holds on every axis value, and 0 is the reference the fast launches are held to.
- --fitq_decode_integer_sums (FITQ's decode TC MoE gate/up sums of each scale group as exact integers on lean items of shared operand rows, finished once a group in FP64) changes decode time and the bits (precision up: one rounding of an exact sum; values 3 and 4 add the row table's gate/up form of each call with 1's and 2's bits; 5 the TensorFold port's FP32 down sums at every row (7's bits, batch-invariant), precision down; 6 to 8 one port node at every row, research: the FP32 activation, the down's slice sum rounded once to FP32 or to bf16, precision down). It belongs to the exactness axis: TP4_FITQ's fast set gives 5 with category=code alone (lossy, measured on heldout_dev_v1: KL and top-1 at noise against 0, NLL lower; end to end code +2.4 to +4.8 %, prose -7.0 to -10.7 % through draft acceptance; 14 Dec 2026); its default 0 holds on every other axis value of every split, and 0 is the fallback.
- --fitq_decode_down_stash (FITQ's decode TC MoE short lean down on the row table's forms: its partials staged through shared memory and stored in whole 16-byte stores from 8 rows on) changes decode time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): only FITQ layers at --fitq_decode_integer_sums 3 read it, calls under 8 rows keep each lane's own stores, its default 1 holds on every axis value of every split, and 0 is the fallback.
- --fitq_decode_half_activation (FITQ's decode TC MoE short lane activations of plain and quad sums on the row table's forms: two warps an H128 block up to 4 rows) changes decode time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): only FITQ layers of lane tiles or the lane stream at --fitq_decode_integer_sums 3 read it, calls over 4 rows keep one warp a block, its default 1 holds on every axis value of every split, and 0 is the fallback.
- --exl3_tc_group_combine (the decode TC MoE combine in lane groups: four (row, H128 block) tasks a block, 8 lanes a route of a task, from 8 rows) changes decode time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): every TP4_EXL3 and PP5_A4NX decode TC MoE call reads it, calls under 8 rows keep a warp a route, its default 1 holds on every axis value of every split, and 0 is the fallback.
- --a4nx_decode_pointer_steps (A4NX's I8X2 decode TC MoE products: the ring steps two a turn at running pointers while their refills lie within the item) changes decode time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): only A4NX layers at --exl3_tc_form=1 read it, and 0 is the fallback.
- --decode_lane_hold (a prompt's chunk waits before its long launches while a step of the decode lane is on the card) changes when launches run, with the same bits. It belongs to the focus axis: PP5's focus=decode gives a serve 100 (beside a prompt of 53,863 tokens three decoders run at 54.3 -> 76.4 tok/s each while it is read, 67.9 -> 82.8 over their whole answers; the prompt's first token 12.30 -> 13.75 s, beside one decoder 10.57 -> 11.45 s), balanced, ttft and prefill set nothing, and so does every other split. 0 is the raw default and the fallback.
- --prefill_mixed_chunks (a short prompt's chunk takes the next rows of a long prompt beside it) changes which rows share a chunk, with the same bits. It follows --prefill_shared_chunks, so a PP5 serve runs it with balanced, ttft and decode (PP5_FITQ2's serve with every focus: it takes PP5_A4NX's axis rows, and none sets it): a prompt of 869 tokens 3 s behind one of 53,864 has its first token after 1.33 s in place of 2.50 s, and the long prompt read beside others ends 1 to 4 % later. PP5's focus=prefill gives its serve 0, for the long prompt's sake (measured on the base's R5 layout, not on focus=prefill's). A given value wins; the splits other than PP5 and PP5_FITQ2 have no shared chunks and keep their order.
- Checkpoints: every measurement, envelope and evidence string in this registry is checkpoint 1017's (DeepSeek-V4.1-Flash-1017, through v0.0.13-beta). Checkpoint 1214 is served since v0.0.14 on PP5 and TP4_FITQ with the same knob sets, measured on 1214 where an entry names it; TP4_PRO, TP4_EXL3, TP4_A4NX and PP5_A4NX are unqualified on 1214.

## GPU split tables

`--placement` picks the GPU split; without it the split is PP5, the engine default. Each selected axis
value adds its knob set to the split's base. An unset axis takes balanced, so a run without axis flags
runs the split's all-balanced row, its base. No set pins the context or the slots: the raw defaults
serve as many sessions of 1M context as fit. `--axes=off` inserts nothing. Each knob belongs to one axis
per split. Under exact, the split's reference recipe is the whole configuration. Explicit knobs win over
every set. The last three columns derive from each set's own settings (`default`: the set leaves that
knob alone).

### GPU split PP5

Weight family: original. Exact: the reference recipe `original_reference_serial_m1`, with concurrency single or unset. Base (from `original_pp_depth8` and the base's own settings, for each knob no selected set gives): `--card_order=0,1,3,4,2` `--rows=8` `--wide_rows=1024` `--prefill_cone=1` `--step_graphs=1` `--speculative=2` `--draft_positions=7` `--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4` `--draft_block=7` `--draft_sampled_block=5` `--draft_policy=2` `--draft_base_us=14430` `--draft_tail_us=1600` `--draft_row_us=1450` `--draft_round_steps=2` `--pipeline_order=diagonal` `--pipeline_arrival=front` `--prefill_prompt_chunks=1` `--decode_lane=2` `--prefix_reuse_tokens=0`. The knobs PP5's measured routes share (the sweep's no-axis route gq_rows6_on_s6_t85_v1 off_a, original_pp_depth8 and r7c g3), read from original_pp_depth8: pipeline depth, the draft policy, its costs and acceptance belong to the axes; the slots, prefix reuse, prefill order and batch are the measurement protocol's or the concurrency sets' (8 Nov). v0.0.9-beta (29 Nov 2026): the base's own settings are the balanced recipe over that route: the R5 layout (layers 8..13 and 21 on card 1, 14..20 on card 2; the PRO keeps layers 29..39, the head and the draft head, as L4), session acceptance 6 on the route's draft block (5, 5 positions) and the pipeline's diagonal order with the arrival gate on front steps; side copies and retirement by mark stay off (R5 with them: C4 0.90x of v0.0.8-alpha's release executable with the draft set, the same window). The recipe on an R&D build of the release's scheduling and index scan, PP5 at pipeline depth 5 with 6 serving slots at 1M, against v0.0.8-alpha's L4 (its release executable without the draft set): 256K 1.175x, 4x128K 1.110x, Fraser C1 1.053x, C4 1.038x, 1M 1.418x, 1M decode 12.6 ms; against v0.0.8-alpha's release executable with the draft set in the same window: C1 1.046x, C4 0.961x, and over two repeat runs C4 aggregate 0.958x, C6 aggregate 0.965x; outputs identical to v0.0.8-alpha's on 3 fixed Fraser T=0 inputs. A serve keeps runnable prompt chunks out of the decode steps (--prefill_prompt_chunks=1, v0.0.9-beta, 30 Nov 2026): on an R&D build, L4 with the draft set, PP5 at 1M with 6 serving slots, against the same build with the knob off: Fraser C4 aggregate 432.4 -> 446.7 tok/s (+3.3 %), C6 438.9 -> 463.5 (+5.6 %), C1 181.1 -> 174.1 (at noise); 3 short Fraser prompts arriving during a 262K prefill: their TTFT median/worst 55/62 s -> 5.6-6.3/6.5-6.8 s, the long prompt's 83 -> 95-102 s (it shares turns); identity 5/5 and the mixed texts identical; confirmed on R5. The draft: from 1 Dec 2026 block 5 with the cost objective and session acceptance 6 (an A/B of four drafts on the release executable: geometric mean 1.046x of v0.0.8-alpha's default; block 7 with the same policy 1.033x, code 1.163x but structured 0.926x). v0.0.15 (19 Dec 2026), checkpoint 1214: block 7 with the rate objective, costs fitted to the live round times (14.5 / 17.8 / 20.6 / 22.2 / 23.9 / 25.3 / 27.5 / 29.3 ms with 0..7 verified) and 1214's acceptance at every position (the sixth and seventh, past the five the draft was trained on, accept less at one confidence; the earlier structured loss priced them as the fifth): same binary, PP5 at 1M with 6 serving slots, every text identical, decode tok/s of one stream at T=0 155.8 -> 164.3 (chat 112.0 -> 116.8, code 161.5 -> 172.1, math 175.3 -> 185.5, structured 214.6 -> 240.0, tools 199.1 -> 219.8, Fraser structured 250.1 -> 244.6), at T=1 137.9 -> 139.1; six streams while all are active 482 -> 493 at T=0, 447 -> 442 at T=1. Block 5 with the rate objective gains nothing at T=0 (156.0). Requests with a temperature draft block 5 (--draft_sampled_block=5, 20 Dec 2026), with that block's own acceptance and the same costs: 48 prompts of six kinds at R5, two runs an arm, v0.0.14's draft against this, T=1: whole run, one stream 123.3 / 123.1 -> 125.2 / 125.0 tok/s, three 279.3 / 277.6 -> 280.3 / 280.4, six 319.0 / 315.8 -> 319.7 / 319.1; while all streams are active 142.3 / 142.2 -> 144.9 / 144.7, 353.5 / 353.9 -> 361.6 / 356.8, 394.6 / 385.1 -> 388.2 / 388.1; one stream by kind: chat 110.7 -> 115.4, multilingual 111.1 -> 114.9, code 156.0 -> 156.6, math 157.0 -> 156.9, structured 209.3 -> 209.5, tools 195.3 -> 194.0; every text equal. --draft_block=5 --draft_positions=5 --draft_policy=1 --draft_session_acceptance=6 gives the former draft. --draft_round_steps=2 (20 Dec 2026), 48 prompts, one stream: 135.3 -> 141.8 at T=0, 125.2 -> 130.4 at T=1; 2, 6 streams level; texts equal.

| Axis | Value | Knob set | Evidence | GPU split (`--placement`) | Pipeline depth (`--pipeline_steps`) | Serving slots (`--session_slots`) |
| --- | --- | --- | --- | --- | --- | --- |
| category | code | `--draft_block=7` `--draft_positions=7` | Depth 7 on PP5 at pipeline depth 8 with 8 serving slots, a development build of 8 Nov 2026 same-binary ABBA, code, identical outputs in 47 streams: with focus=decode's arm 1 (r4m) C1/C2/C4/C8 171.1/248.0/345.8/391.0 -> 190.9/251.5/366.5/417.9 tok/s (+11.55/+1.43/+5.97/+6.88 %), TTFT p50 flat; alone (r3m) +2.21/-1.74/+0.86/-1.62 %, the C2 and C8 losses inside the arms' spread (10.20/5.14 and 0.02/6.23 %). Code only: no other genre was measured. | PP5 | default | default |
| category | prose | (empty) | - | PP5 | default | default |
| category | structured | (empty) | - | PP5 | default | default |
| category | vision | HELD | Vision-axis selection awaits a vision benchmark and applicable runtime/identity evidence. | PP5 | - | - |
| category | balanced | (empty) | - | PP5 | default | default |
| exactness | exact | `original_reference_serial_m1` (reference recipe) | The reference recipe's evidence: see Knob values. | PP5 | 1 | 1 |
| exactness | balanced | (empty) | - | PP5 | default | default |
| exactness | fast | `--attention_pool_fp4=1`; in place of focus=prefill's `--layout`: `--layout=vision: card 0; embedding: card 0; layers 0, 10..13, 27..28: card 0; layers 14..16, 23..26: card 1; layers 4, 17..22, 29: card 2; layers 1..3, 30..34: card 3; layers 5..9, 35..39: card 4; head: card 4; draft head: card 4` | The pool's FP4 records (--attention_pool_fp4=1) keep a pool entry in 288 bytes, not 1,024, so twice the 1M sessions fit; focus=prefill's PR layout spends it in Z8's place; R5 and L4 stay (a 12-session layout was slower from C4 up, R&D build). PP5 at 1M, 2 Dec 2026, v0.0.9-beta in brackets: fast 12 sessions (6), all at once 456.8 tok/s; focus=prefill 8, 1M prefill 6,558 tok/s (4,377); concurrency=multiple 12 (6), C8 455.5 tok/s (398.5). Cells: the release notes. Measured loss: PP5 with 6 rows, R&D build of the same storage (30 Nov 2026): the 435-case golden corpus (66,409 positions) against FP16 pools dNLL +0.00029 (standard error 0.00050), top-1 595 gained and 581 lost, KL to the exact reference -0.00006 (0.00027): at noise; at 1M context the next 2,048 true tokens of five documents (8,704 positions) +0.0044 nats a token (2.1 to 2.4 standard errors, about +0.4 % perplexity), most on unseen prose and code; a 1M needle set found 5 of 5 in the highest slot. | PP5 | default | default |
| concurrency | single | `--rows=8` | r7c g3: PP5 at the default pipeline depth 5 with 8 serving slots and 6 rows, the fastest C1 decode arm in every genre (+1.5-1.6 % over g1), outputs identical (decision G). The measurement's --session_slots=8 is not inserted (9 Nov: context is the user's choice and sessions are as many as fit): the raw default --session_slots=max keeps the multi-session pipeline depth 5. From v0.0.15 the base drafts with block 7, whose step takes 8 rows: 6 rows held its drafts to block 5 (164.3 against 155.8 tok/s, the base's evidence). | PP5 | default | default |
| concurrency | multiple | `original_pp_depth8` without `--prefix_reuse`, `--session_slots`, `--draft_block`, `--draft_positions`, `--draft_policy`, `--draft_session_acceptance`, `--draft_base_us`, `--draft_tail_us`, `--draft_row_us`; yields `--layout` where another set gives them; with `--expert_scale_bits=4` on serve | PP5 at pipeline depth 8 with 8 serving slots: S10 gxf_s10_original_multiple, C1-C8 in three genres, against depth 5 in S07 (recipe original_pp_depth8). --prefix_reuse=0 pinned the measurement protocol and is dropped (r6a: no cell loses beyond spread). Its draft knobs are dropped for the base's (v0.0.15); focus=decode and focus=prefill give their layouts in place of its own. The recipe's --session_slots=8 is dropped too (9 Nov): the row serves as many sessions as fit at the context (the raw default max: 6 at 1M on v0.0.4-alpha, measured 17 Nov 2026 by a plain default serve), at pipeline depth 8; unmeasured above and below 8 until U6. serve adds --expert_scale_bits=4 (v0.0.18, same bits; this row, lease r18, 8 -> 4 bits): 6 -> 8 sessions of 1M; one stream behind 99K tokens 105.8 -> 105.1 tok/s, six 322.1 -> 324.5, a cold 99K prompt 15.96 -> 16.07 s. | PP5 | 8 (generate 2) | default |
| concurrency | balanced | (empty) | - | PP5 | default | default |
| focus | balanced | (empty) | - | PP5 | default | default |
| focus | ttft | `--prefill_lead_chunks=3` | The focus=ttft set (22 Dec 2026, checkpoint 1214): of prompts read at the same time the one nearest its end takes 3 chunks a turn, every other one, on serve. One executable, PP5's base (R5), 6 serving slots at 1M, cold prompts of 53,865 tokens sent at once, shared chunks on, 1 -> 3 chunks: two prompts, the first one's first token 19.3 -> 13.9 s, the mean 19.4 -> 16.8 s; four prompts 37.1 -> 22.7 s and 37.8 -> 32.9 s. The cost: with two prompts the last one's first token comes at 19.7 s, not 19.5, and both together run at 5,458 tok/s, not 5,535; with four 38.8 s, not 38.1, and 5,553 tok/s, not 5,649. First tokens and the T=0 texts beside them equal in every arm. A prompt read alone is unchanged. Measured on PP5 alone, so no other split sets it. | PP5 | default | default |
| focus | decode | `--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4` `--decode_lane_hold=100` | The focus=decode recipe (v0.0.9-beta, 29 Nov 2026): the L4 layout with the base's draft set and schedule, the draft depth cost-priced as the PP5 default is, on an R&D build of the release's scheduling and index scan, PP5 at pipeline depth 5 with 6 serving slots at 1M, outputs identical to v0.0.8-alpha's on 3 fixed Fraser T=0 inputs: against v0.0.8-alpha's L4 without the draft set 256K 1.076x, 4x128K 1.041x, Fraser C1 1.016x, C4 1.080x, 1M 1.201x, 1M decode 10.8 ms; against v0.0.8-alpha's release executable with the draft set in the same window C1 1.010x, C4 0.999x, and over two repeat runs C4 stream 0.990x / aggregate 1.007x, C6 0.991x / 0.991x. The draft set on v0.0.8-alpha's release executable (5 fixed Fraser T=0 inputs, 5/5 identical): C1 1.047x (5.14 tokens a step), prose +12.4 %, C4 stream +11.5 % / aggregate +10.1 %, C6 +8.5 % / +6.6 %. From 1 Dec 2026 the base's draft is block 5 with session acceptance 6, so focus=decode runs v0.0.8-alpha's focus=decode draft (cost-priced depth, session acceptance 6, block and positions 5) on the L4 layout: on the release executable against v0.0.8-alpha's default at 1M, 4 x 128K decode 1.15x, 1M decode 1.13x, Fraser C1 1.02x, C4 1.08x, C6 1.06x, its first token 1.01x. Serve adds --decode_lane_hold=100 (23 Dec 2026, checkpoint 1214, 6 slots at 1M, T=0, texts equal, 0 -> 100): beside a cold prompt of 53,863 tokens one decoder 56.9 -> 80.3 tok/s while it is read, three 54.3 -> 76.4 each (over their whole answers 78.1 -> 87.5 and 67.9 -> 82.8), the prompt's first token 10.57 -> 11.45 s and 12.30 -> 13.75 s; follow-ups in six conversations, on R5, 0.89 -> 1.14 s. | PP5 | default | default |
| focus | prefill | `--layout=vision: card 0; embedding: card 0; layers 0..3, 25..27: card 0; layers 8..9, 20..24: card 1; layers 14..19, 28: card 2; layers 4..7, 10..13: card 3; layers 29..39: card 4; head: card 4; draft head: card 4` `--pipeline_arrival=all` `--side_copies=large` `--pipeline_retire=mark` `--prefill_mixed_chunks=0` | The focus=prefill recipe (v0.0.9-beta, 29 Nov 2026): the Z8 layout (layers 0..3 and 25..27 on card 0, 8..9 and 20..24 on card 1, 14..19 and 28 on card 2, 4..7 and 10..13 on card 3; the PRO keeps layers 29..39) with the arrival gate on every step, large side copies on a download and an upload stream a card and retirement by mark, over the base's draft set, on the R&D build of the shipped scheduling and index scan, PP5 at pipeline depth 5 with 6 serving slots at 1M: 256K 4,959 tok/s (1.22x v0.0.8-alpha's L4), 4x128K 4,847 (1.13x), Fraser C1 184 (1.04x), C4 395 (0.97x; 0.89x of v0.0.8-alpha's release executable with the draft set in the same window, 443), C6 439 (0.97x of that, 453), 1M 4,941 tok/s (1.60x), 1M decode 11.8 ms; outputs identical to v0.0.8-alpha's (3/3 fixed Fraser T=0 inputs). Prefill only: decode at four and six sessions pays 3-11 %. A measured alternative layout (layers 18..19 on card 1, 20 on card 2): 1M 1.69x but C1 0.95x, C4 0.87x; not taken. Serve adds --prefill_mixed_chunks=0 (22 Dec 2026, checkpoint 1214, measured on the base's R5 layout, not on this one; 6 slots at 1M, T=0, texts equal): with the base's 1 a prompt of 53,863 tokens read beside others gives its first token 1 to 4 % later (beside a conversation 10.89 -> 11.35 s). | PP5 | default | default |

### GPU split TP4_PRO

Weight family: original. Exact: held. Base (from `original_tp_serial2`, for each knob no selected set gives): `--card_order=0,1,3,4,2` `--rows=8` `--wide_rows=1024` `--prefill_cone=1` `--step_graphs=1` `--speculative=2` `--draft_positions=5` `--draft_policy=0` `--pipeline_steps=2` `--original_wide_experts=0`. TP4_PRO's measured single-user recipe (pipeline depth 2, 1 serving slot) without its measurement-protocol pins: concurrency=single is then empty (8 Nov).

| Axis | Value | Knob set | Evidence | GPU split (`--placement`) | Pipeline depth (`--pipeline_steps`) | Serving slots (`--session_slots`) |
| --- | --- | --- | --- | --- | --- | --- |
| category | code | `--draft_block=7` `--draft_positions=7` | Depth 7 on TP4_PRO at pipeline depth 2 with 1 serving slot, a development build of 8 Nov 2026 same-binary ABBA, code C1, identical outputs in 5 streams: alone (r3s) 201.3 -> 210.9 tok/s (+4.80 %, TTFT p50 104.1 -> 104.4 ms); with arm 1 (r4s) 224.9 tok/s (+11.02 %, TTFT flat). With focus=decode's --rows=6 both are clamped to 5 (rows - 1), which is r5s; unclamped (r5c) the stack lost 10.2 % to r5s. Code only: no other genre was measured. | TP4_PRO | default | default |
| category | prose | (empty) | - | TP4_PRO | default | default |
| category | structured | (empty) | - | TP4_PRO | default | default |
| category | vision | HELD | Vision-axis selection awaits a vision benchmark and applicable runtime/identity evidence. | TP4_PRO | - | - |
| category | balanced | (empty) | - | TP4_PRO | default | default |
| exactness | exact | HELD | GPU split TP4_PRO has no reference recipe; the exact serial M1 reference runs on GPU split PP5. | TP4_PRO | - | - |
| exactness | balanced | (empty) | - | TP4_PRO | default | default |
| exactness | fast | (empty) | - | TP4_PRO | default | default |
| concurrency | single | (empty) | - | TP4_PRO | default | default |
| concurrency | multiple | HELD | GPU split TP4_PRO has no multi-session recipe: its measured recipe serves one slot. GPU split PP5 serves C2-C8. | TP4_PRO | - | - |
| concurrency | balanced | (empty) | - | TP4_PRO | default | default |
| focus | balanced | (empty) | - | TP4_PRO | default | default |
| focus | ttft | (empty) | - | TP4_PRO | default | default |
| focus | decode | `--draft_policy=1` `--draft_session_acceptance=6` `--rows=6` | Arm 1 (cost-priced draft depth, session acceptance 6) with 6 rows on TP4_PRO at pipeline depth 2 with 1 serving slot, a development build of 8 Nov 2026 same-binary ABBA r5s, C1, identical outputs in 15 streams: structured 285.1 -> 296.0 (+3.82 %), code 203.2 -> 232.3 (+14.31 %), prose 148.1 -> 153.4 (+3.54 %) tok/s; TTFT p50 +12 to +27 ms, the cost of 6 rows (r2s), so decode only. | TP4_PRO | default | default |
| focus | prefill | (empty) | - | TP4_PRO | default | default |

### GPU split TP4_EXL3

Weight family: exl3. Exact: the reference recipe `exl3_exact_shaping`, with concurrency single or unset. Base (from `thin_fixed`, for each knob no selected set gives): `--numerics=relaxed` `--tp_wire_bf16=1` `--rows=8,6` `--wide_rows=2048` `--prefill_cone=1` `--pipeline_steps=2` `--step_graphs=1` `--speculative=2` `--draft_positions=5` `--exl3_tc_moe=1` `--tp_head_mma=1` `--tp_trunk_mma=1` `--tp_ordered_wide=1` `--tp_head_shards=1` `--tp_head_stream=1` `--tp_draft_shards=1` `--draft_learned_acceptance=0` `--draft_session_acceptance=0` `--draft_base_us=12700` `--draft_tail_us=2200` `--draft_row_us=2700` `--exl3_tc_product_blocks=0` `--tp_decode_round_once=0`. TP4_EXL3's measured THIN recipe (one serving slot, pipeline depth 2, 2048-row prefill) without the knobs category and focus own and the protocol pins: concurrency=single is then empty (8 Nov).

| Axis | Value | Knob set | Evidence | GPU split (`--placement`) | Pipeline depth (`--pipeline_steps`) | Serving slots (`--session_slots`) |
| --- | --- | --- | --- | --- | --- | --- |
| category | code | `--draft_policy=0` | Fixed draft prices on BATCH: S10 batch_fixed against batch_adaptive gives code C1/C2/C4/C8 265.9/296.8/377.4/469.5 against 224.2/278.3/359.3/433.0 tok/s, while prose loses, so code only. On one-slot THIN policy 0 is also the CLI value. The BATCH core is left at its CLI value 3 on every BATCH tuple (isolated core 2/3 text gates: code/prose C8 +0.53/+1.12 %). | TP4_EXL3 | default | default |
| category | prose | `--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000`; only with concurrency=multiple | BATCH step prices (batch_adaptive's menu; generate's one price) with the CLI's rate policy on BATCH, as every prose and structured BATCH tuple ran before the per-split tables. Only with concurrency=multiple: THIN and the raw split have no BATCH programs to price. Per-split x3 (a development build of 8 Nov 2026, code/balanced/multiple/decode, the menu with fixed prices against none): C4 -6.57 %, C8 -6.40 % aggregate decode beyond spread, TTFT flat, outputs identical, so code keeps no menu and category=balanced holds none (where no policy is given, the CLI adds this same menu to a measured BATCH plan by itself, cli_options.c). | TP4_EXL3 | default | default |
| category | structured | `--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000`; only with concurrency=multiple | BATCH step prices (batch_adaptive's menu; generate's one price) with the CLI's rate policy on BATCH, as every prose and structured BATCH tuple ran before the per-split tables. Only with concurrency=multiple: THIN and the raw split have no BATCH programs to price. Per-split x3 (a development build of 8 Nov 2026, code/balanced/multiple/decode, the menu with fixed prices against none): C4 -6.57 %, C8 -6.40 % aggregate decode beyond spread, TTFT flat, outputs identical, so code keeps no menu and category=balanced holds none (where no policy is given, the CLI adds this same menu to a measured BATCH plan by itself, cli_options.c). | TP4_EXL3 | default | default |
| category | vision | HELD | Vision-axis selection awaits a vision benchmark and applicable runtime/identity evidence. | TP4_EXL3 | - | - |
| category | balanced | (empty) | - | TP4_EXL3 | default | default |
| exactness | exact | `exl3_exact_shaping` (reference recipe) | The reference recipe's evidence: see Knob values. | TP4_EXL3 | default | 1 |
| exactness | balanced | (empty) | - | TP4_EXL3 | default | default |
| exactness | fast | (empty) | - | TP4_EXL3 | default | default |
| concurrency | single | (empty) | - | TP4_EXL3 | default | default |
| concurrency | multiple | `batch_adaptive` without `--draft_policy`, `--batch_core_once`, `--tp_draft_layers`, `--prefix_reuse`, `--batch_step_us`, `--session_slots`; on serve up to `--session_slots=32` (max: the fit's count up to it; above it the concurrency=balanced row, which takes this set where the set fits as many sessions as its thin steps, and 2; at max also where the set fills its step, however many thin steps hold, on the elastic pool and, from a split's batch_kept_context on, on the static one: cli_fit.c batch_least_over_thin) | BATCH, eight serving slots, measured row/verifier menu and step prices: S10 gxf_s10_adaptive_multiple (recipe batch_adaptive). Draft policy (CLI 2 on BATCH) and the step prices belong to category (the CLI adds the step menu to a measured serve BATCH plan by itself; generate's BATCH argv takes no price on category=balanced, a known difference from the 19500 of a development build of 8 Nov 2026 accepted at the stage 3 review (D4), with no generate speed claim), layer drafting to focus; the BATCH core keeps its CLI value 3. --prefix_reuse=0 pinned the measurement protocol and is dropped. BATCH steps at most 8 sessions together and holds up to 32, which then take turns (its round table; since v0.0.19, before 8): on serve this set applies up to --session_slots=32, max (the default) taking the fit's count up to 32; above it the row runs its concurrency=balanced row, thin steps for as many sessions as fit. A concurrency=balanced serve takes this set where BATCH holds its floor (cli_fit.c batch_least_over_thin), with as many sessions as BATCH fits; startup prints how many fit. | TP4_EXL3 | 1 | default |
| concurrency | balanced | (empty) | - | TP4_EXL3 | default | default |
| focus | balanced | (empty) | - | TP4_EXL3 | default | default |
| focus | ttft | (empty) | - | TP4_EXL3 | default | default |
| focus | decode | `--tp_draft_layers=1`; needs concurrency=single/multiple/balanced | Layer drafting: S06/d71cd05 true THIN at 65536, only layers 0->1: code +12.0 %, prose +2.9 %, structured +1.6 % C1 decode, Fraser median +5.85 ms, so decode only; S10 thin_full_layers +12.15 % code. It needs the BF16 wire and draft shards of the single or multiple set. | TP4_EXL3 | default | default |
| focus | prefill | (empty) | - | TP4_EXL3 | default | default |

Fit ladders (source/models/deepseek_v41_flash/options/ds41f_splits.c): where a command's settings hold not its sessions of the context, it runs again with the first rung whose keys it does not give and whose trial plan holds them, the rung's words as the user's (cli_fit.c fit_rung_held); at --session_slots=max a concurrency=balanced serve whose thin steps hold no session takes BATCH instead where its fit oracles hold more sessions than the rung, or as many at its prompt step rows, at least 2 (cli_fit.c batch_oracle_over_rung). From the split's rung_over_context on, and with its rung_over_word at every context, thin steps that hold sessions at --session_slots=max run again too where that rung holds more of them than they do (cli_fit.c rung_weighed, fit_rung_over). On the elastic pool a BATCH that fills its step of 8 sessions, which step together, is taken over thin steps and over any rung of fewer than 12, half as many again (cli_fit.c batch_least_over_thin, batch_weighs_more). The fit ladder: `--wide_rows=1024`.

### GPU split TP4_A4NX

Weight family: exl3. Exact: held. Base (from `thin_fixed_a4nx`, for each knob no selected set gives): `--tp_wire_bf16=1` `--rows=8` `--wide_rows=2048` `--prefill_cone=1` `--pipeline_steps=2` `--step_graphs=1` `--speculative=2` `--draft_positions=5` `--exl3_tc_moe=1` `--tp_head_mma=1` `--tp_trunk_mma=1` `--tp_ordered_wide=1` `--tp_head_shards=1` `--tp_head_stream=1` `--tp_draft_shards=1` `--draft_learned_acceptance=0` `--draft_session_acceptance=0` `--draft_base_us=12700` `--draft_tail_us=2200` `--draft_row_us=2700` `--exl3_tc_product_blocks=0` `--tp_decode_round_once=0`. TP4_A4NX's thin route: TP4_EXL3's measured THIN recipe on the A4NX map with I8X2 operands (the split's own defaults), without the knobs category and focus own and the protocol pins (2 Dec 2026).

| Axis | Value | Knob set | Evidence | GPU split (`--placement`) | Pipeline depth (`--pipeline_steps`) | Serving slots (`--session_slots`) |
| --- | --- | --- | --- | --- | --- | --- |
| category | code | `--draft_policy=0` | As on TP4_EXL3 (its evidence there), on the A4NX map: Fixed draft prices on BATCH: S10 batch_fixed against batch_adaptive gives code C1/C2/C4/C8 265.9/296.8/377.4/469.5 against 224.2/278.3/359.3/433.0 tok/s, while prose loses, so code only. On one-slot THIN policy 0 is also the CLI value. The BATCH core is left at its CLI value 3 on every BATCH tuple (isolated core 2/3 text gates: code/prose C8 +0.53/+1.12 %). | TP4_A4NX | default | default |
| category | prose | `--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000`; only with concurrency=multiple | As on TP4_EXL3 (its evidence there), on the A4NX map: BATCH step prices (batch_adaptive's menu; generate's one price) with the CLI's rate policy on BATCH, as every prose and structured BATCH tuple ran before the per-split tables. Only with concurrency=multiple: THIN and the raw split have no BATCH programs to price. Per-split x3 (a development build of 8 Nov 2026, code/balanced/multiple/decode, the menu with fixed prices against none): C4 -6.57 %, C8 -6.40 % aggregate decode beyond spread, TTFT flat, outputs identical, so code keeps no menu and category=balanced holds none (where no policy is given, the CLI adds this same menu to a measured BATCH plan by itself, cli_options.c). | TP4_A4NX | default | default |
| category | structured | `--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000`; only with concurrency=multiple | As on TP4_EXL3 (its evidence there), on the A4NX map: BATCH step prices (batch_adaptive's menu; generate's one price) with the CLI's rate policy on BATCH, as every prose and structured BATCH tuple ran before the per-split tables. Only with concurrency=multiple: THIN and the raw split have no BATCH programs to price. Per-split x3 (a development build of 8 Nov 2026, code/balanced/multiple/decode, the menu with fixed prices against none): C4 -6.57 %, C8 -6.40 % aggregate decode beyond spread, TTFT flat, outputs identical, so code keeps no menu and category=balanced holds none (where no policy is given, the CLI adds this same menu to a measured BATCH plan by itself, cli_options.c). | TP4_A4NX | default | default |
| category | vision | HELD | Vision-axis selection awaits a vision benchmark and applicable runtime/identity evidence. | TP4_A4NX | - | - |
| category | balanced | (empty) | - | TP4_A4NX | default | default |
| exactness | exact | HELD | GPU split TP4_A4NX has no reference recipe: the A4NX map is a lossy, fast map (golden 435 at R=6: top-1 93.89 %, PPL 1.0996x of exact); the exact EXL3 shaping runs on GPU split TP4_EXL3. | TP4_A4NX | - | - |
| exactness | balanced | (empty) | - | TP4_A4NX | default | default |
| exactness | fast | (empty) | - | TP4_A4NX | default | default |
| concurrency | single | (empty) | - | TP4_A4NX | default | default |
| concurrency | multiple | `batch_adaptive_a4nx` without `--draft_policy`, `--batch_core_once`, `--tp_draft_layers`, `--prefix_reuse`, `--batch_step_us`, `--session_slots`; on serve up to `--session_slots=8` (max: the fit's count up to it; above it the concurrency=balanced row, which takes this set where the set fits as many sessions as its thin steps, and 2; at max also where the set fills its step, however many thin steps hold, on the elastic pool and, from a split's batch_kept_context on, on the static one: cli_fit.c batch_least_over_thin); where the set holds fewer, its fit with `--tp_draft_layers=0` (on rows where no other value gives those knobs) | BATCH on the A4NX map (batch_adaptive_a4nx), up to 8 sessions (TP4_EXL3's holds up to 32): the concurrency=balanced default reruns with it where BATCH holds its floor (cli_fit.c batch_least_over_thin; 2 Dec 2026). Measured on the 2.2 bpw map; on the a4nx30 map (7 Dec 2026, 7a5da997) this set holds only 2 sessions at 65536 (at 1M none; one up to 303824 tokens), so its fit is tried again with the fallback knob --tp_draft_layers=0, as TP4_FITQ's: the draft stays sharded and the result card shares the batched draft's final rows. On a4nx30 that holds 8 sessions at 65536 and one at 1M (free MiB 2353/331/11193/331), the only route that serves 8 there (the thin route holds 5); at 8 sessions of 65536 (fixed Fraser T=0 nonces): C1 260.7 tok/s, 16.93 ms/step, 4.42 tokens/step; C4 aggregate 444.2 tok/s, 38.49 ms/step; C8 aggregate 563.2 tok/s, 60.95 ms/step; free MiB 2651/725/11589/725; texts identical to the old fallback form (--tp_draft_shards=0 --tp_draft_layers=0 --batch_draft_wide=1: 248.1 tok/s at 17.80 ms/step, 426.4 at 39.84, 539.7 at 63.13; free MiB 1697/881/11743/881). On the 2.2 bpw map the set alone holds 8, so the fallback is never tried there. | TP4_A4NX | 1 | default |
| concurrency | balanced | (empty) | - | TP4_A4NX | default | default |
| focus | balanced | (empty) | - | TP4_A4NX | default | default |
| focus | ttft | (empty) | - | TP4_A4NX | default | default |
| focus | decode | `--tp_draft_layers=1`; needs concurrency=single/multiple/balanced | As on TP4_EXL3 (its evidence there), on the A4NX map: Layer drafting: S06/d71cd05 true THIN at 65536, only layers 0->1: code +12.0 %, prose +2.9 %, structured +1.6 % C1 decode, Fraser median +5.85 ms, so decode only; S10 thin_full_layers +12.15 % code. It needs the BF16 wire and draft shards of the single or multiple set. | TP4_A4NX | default | default |
| focus | prefill | (empty) | - | TP4_A4NX | default | default |

### GPU split TP4_FITQ

Weight family: exl3. Exact: held. Base (from `thin_fixed_fitq` and the base's own settings, for each knob no selected set gives): `--tp_wire_bf16=1` `--rows=8,6` `--wide_rows=2048` `--prefill_cone=1` `--pipeline_steps=2` `--step_graphs=1` `--speculative=2` `--draft_positions=5` `--exl3_tc_moe=1` `--tp_head_mma=1` `--tp_trunk_mma=1` `--tp_ordered_wide=1` `--tp_head_shards=1` `--tp_head_stream=1` `--tp_draft_shards=1` `--draft_learned_acceptance=0` `--draft_session_acceptance=0` `--draft_base_us=12700` `--draft_tail_us=2200` `--draft_row_us=2700` `--exl3_tc_product_blocks=0` `--tp_decode_round_once=0` `--tp_parallel_launch=2`. TP4_FITQ's thin route (R&D, 5 Dec 2026): TP4_A4NX's thin route on a FITQ map (the FITQ codebook's tensor-core MoE, I8X2 operands by default), measured at 5f18e709: thin_fixed_fitq's evidence. Its own setting --tp_parallel_launch=2 (13 Dec 2026, at every axis value; the split table's default too): a front (prefill) step's groups from a launcher a card, a 50K first token 1.0 % sooner at 256K and 0.4 % at 1M focus=prefill with --tp_parallel_launch=1 (ABBA, texts equal), whose one-stream decode cost (0.25 to 0.4 %) t5n's trace put on four threads' decode graph launches (1.65 ms a call against 0.18 in turn), which 2 leaves in turn.

| Axis | Value | Knob set | Evidence | GPU split (`--placement`) | Pipeline depth (`--pipeline_steps`) | Serving slots (`--session_slots`) |
| --- | --- | --- | --- | --- | --- | --- |
| category | code | `--draft_policy=0` | As on TP4_EXL3 (its evidence there), on the A4NX map: Fixed draft prices on BATCH: S10 batch_fixed against batch_adaptive gives code C1/C2/C4/C8 265.9/296.8/377.4/469.5 against 224.2/278.3/359.3/433.0 tok/s, while prose loses, so code only. On one-slot THIN policy 0 is also the CLI value. The BATCH core is left at its CLI value 3 on every BATCH tuple (isolated core 2/3 text gates: code/prose C8 +0.53/+1.12 %). TP4_FITQ (R&D, 5 Dec 2026): TP4_A4NX's set, unmeasured on a FITQ map. | TP4_FITQ | default | default |
| category | prose | `--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000`; only with concurrency=multiple | As on TP4_EXL3 (its evidence there), on the A4NX map: BATCH step prices (batch_adaptive's menu; generate's one price) with the CLI's rate policy on BATCH, as every prose and structured BATCH tuple ran before the per-split tables. Only with concurrency=multiple: THIN and the raw split have no BATCH programs to price. Per-split x3 (a development build of 8 Nov 2026, code/balanced/multiple/decode, the menu with fixed prices against none): C4 -6.57 %, C8 -6.40 % aggregate decode beyond spread, TTFT flat, outputs identical, so code keeps no menu and category=balanced holds none (where no policy is given, the CLI adds this same menu to a measured BATCH plan by itself, cli_options.c). TP4_FITQ (R&D, 5 Dec 2026): TP4_A4NX's set, unmeasured on a FITQ map. | TP4_FITQ | default | default |
| category | structured | `--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000`; only with concurrency=multiple | As on TP4_EXL3 (its evidence there), on the A4NX map: BATCH step prices (batch_adaptive's menu; generate's one price) with the CLI's rate policy on BATCH, as every prose and structured BATCH tuple ran before the per-split tables. Only with concurrency=multiple: THIN and the raw split have no BATCH programs to price. Per-split x3 (a development build of 8 Nov 2026, code/balanced/multiple/decode, the menu with fixed prices against none): C4 -6.57 %, C8 -6.40 % aggregate decode beyond spread, TTFT flat, outputs identical, so code keeps no menu and category=balanced holds none (where no policy is given, the CLI adds this same menu to a measured BATCH plan by itself, cli_options.c). TP4_FITQ (R&D, 5 Dec 2026): TP4_A4NX's set, unmeasured on a FITQ map. | TP4_FITQ | default | default |
| category | vision | HELD | Vision-axis selection awaits a vision benchmark and applicable runtime/identity evidence. | TP4_FITQ | - | - |
| category | balanced | (empty) | - | TP4_FITQ | default | default |
| exactness | exact | HELD | GPU split TP4_FITQ has no reference recipe: a FITQ map is lossy (R&D; release54 at R=6: top-1 95.13 %, NLL 0.139644 against exact's 0.080001); the exact EXL3 shaping runs on GPU split TP4_EXL3. | TP4_FITQ | - | - |
| exactness | balanced | (empty) | - | TP4_FITQ | default | default |
| exactness | fast | `--fitq_decode_integer_sums=5`; only with category=code | --fitq_decode_integer_sums=5 (P4f, 14 Dec 2026): from 4 rows the TensorFold port's FP32 down sums, a call faster than the row table's down (qs16, CMP 170HX at 150 W, call medians, K2.5 / K3 us, pointer 55 against 33, value 3's form before its staged stores: r4 -1.04 / -1.94, r16 -4.71 / -4.48, r64 -12.85 / -14.50); under 4 rows the slices' stores and one FP32 rounding in the combine. A row's bits the same at every row count (qs18d). Code alone, from the release matrix's arm (L2, MIA end to end, 5 against 0 at c1 / c4 / c8, 14 Dec 2026): code +2.4 / +3.9 / +4.8 %, structured -1.1 / +1.0 / +1.0 %, prose -10.7 / -7.3 / -7.0 % (prose's draft acceptance 1.891 to 1.509 a step at c1, 1.912 to 1.494 at c4; code's and structured's the same); balanced keeps 0. Measured loss: heldout_dev_v1 at 6 rows on fitq_v3 (707,735 positions, 14 Dec 2026), paired against 0: KL to the exact reference -0.000099 (95 % [-0.000387, +0.000213]), NLL -0.001600 ([-0.002138, -0.001041]), top-1 +0.001 points ([-0.038, +0.038]). | TP4_FITQ | default | default |
| concurrency | single | (empty) | - | TP4_FITQ | default | default |
| concurrency | multiple | `batch_adaptive_fitq` without `--draft_policy`, `--batch_core_once`, `--tp_draft_layers`, `--prefix_reuse`, `--batch_step_us`, `--session_slots`; yields `--prefill_decode_rows`, `--prefill_decode_rounds` where another set gives them; on serve up to `--session_slots=32` (max: the fit's count up to it; above it the concurrency=balanced row, which takes this set where the set fits as many sessions as its thin steps, and 2; at max also where the set fills its step, however many thin steps hold, on the elastic pool and, from a split's batch_kept_context on, on the static one: cli_fit.c batch_least_over_thin); where the set holds fewer, its fit with `--tp_draft_layers=0` (on rows where no other value gives those knobs) | BATCH (batch_adaptive_fitq, as measured on the A4NX map), up to 32 sessions open, 8 a step, as on TP4_EXL3: the concurrency=balanced default reruns with it where BATCH holds its floor (cli_fit.c batch_least_over_thin; since v0.0.19, before 8). TP4_FITQ (R&D, 5 Dec 2026): TP4_A4NX's set; on the FITQ map at 65536 it holds 7 sessions, so its fit is tried again with the fallback knob --tp_draft_layers=0 (7 Dec 2026; before, also --tp_draft_shards=0): the draft stays sharded and the result card shares the batched draft's final rows; --tp_draft_shards=0 restores the old fallback: batch_adaptive_fitq's evidence. The recipe yields its decode-round cap and rounds (1024/1) to focus=decode, whose 2048/1 the --wide_rows cap brings back to the recipe's 1,024 wide rows: the row serves BATCH's own 1024/1. | TP4_FITQ | 1 | default |
| concurrency | balanced | (empty) | - | TP4_FITQ | default | default |
| focus | balanced | (empty) | - | TP4_FITQ | default | default |
| focus | ttft | (empty) | - | TP4_FITQ | default | default |
| focus | decode | `--tp_draft_layers=1` `--prefill_decode_rows=2048` `--prefill_decode_rounds=1`; needs concurrency=single/multiple/balanced | As on TP4_EXL3 (its evidence there), on the A4NX map: Layer drafting: S06/d71cd05 true THIN at 65536, only layers 0->1: code +12.0 %, prose +2.9 %, structured +1.6 % C1 decode, Fraser median +5.85 ms, so decode only; S10 thin_full_layers +12.15 % code. It needs the BF16 wire and draft shards of the single or multiple set. TP4_FITQ (R&D, 5 Dec 2026): TP4_A4NX's set, unmeasured on a FITQ map. Its serve settings, the decode-round cap at the wide rows with one decode round between a prompt's chunks (t5a, 14 Dec 2026: thin at 65536 x 3 slots, --wide_rows=2048, control / on / on / control): a cap equal to the wide rows never binds, so the prompts keep their chunks and bits, and a decoding stream gets its rounds between them. Beside two cold 50K prompts the decoding stream ran 2.50-2.77 tok/s against 1.43-1.69, its largest gap 0.88 s against 1.33-1.34 s and 142.6-143.7 tok/s after the reads against 141.0-141.6; every text equal (the 50K probe, the decoding stream, both prompts' answers, solo); the prompts' mean wall 26.01 s against 26.59 s, the later prompt 27.2 s against 26.6 s (wall spread 9.3 % against 0.25 %). t7c (131K, --wide_rows=1024, 13 Dec 2026): the same knobs at 1,024 rows, 5.2-5.4 tok/s against 2.8-3.1, mean wall 29.49 s against 29.50 s. The cap follows the final --wide_rows (a cross-axis bound): BATCH's 1,024 under concurrency=multiple, whose recipe yields its own 1024/1 to this set and so serves them unchanged, an explicit --wide_rows, or the 1M fit ladder's 1,024 rung. | TP4_FITQ | default | default |
| focus | prefill | (empty; its own fit ladder, below) | - | TP4_FITQ | default | default |

Fit ladders (source/models/deepseek_v41_flash/options/ds41f_splits.c): where a command's settings hold not its sessions of the context, it runs again with the first rung whose keys it does not give and whose trial plan holds them, the rung's words as the user's (cli_fit.c fit_rung_held); at --session_slots=max a concurrency=balanced serve whose thin steps hold no session takes BATCH instead where its fit oracles hold more sessions than the rung, or as many at its prompt step rows, at least 2 (cli_fit.c batch_oracle_over_rung). From the split's rung_over_context on, and with its rung_over_word at every context, thin steps that hold sessions at --session_slots=max run again too where that rung holds more of them than they do (cli_fit.c rung_weighed, fit_rung_over). On the elastic pool a BATCH that fills its step of 8 sessions, which step together, is taken over thin steps and over any rung of fewer than 12, half as many again (cli_fit.c batch_least_over_thin, batch_weighs_more). The fit ladder: `--exl3_expert_rotation=3` (another TP sum order: never under exact), then `--exl3_expert_rotation=3 --wide_rows=1024 --tp_router_gather_rows=512` (another TP sum order: never under exact), then `--wide_rows=1024 --tp_router_gather_rows=512`, then `--wide_rows=1024`, then `--wide_rows=512`, then `--wide_rows=1024 --tp_replicated_embedding=0`, then `--wide_rows=512 --tp_replicated_embedding=0`, then `--wide_rows=1024 --tp_draft_layers=0`, then `--wide_rows=1024 --tp_replicated_embedding=0 --tp_draft_layers=0`, then `--wide_rows=512 --tp_draft_layers=0`, then `--wide_rows=512 --tp_replicated_embedding=0 --tp_draft_layers=0`; focus=prefill's: `--exl3_expert_rotation=3` (another TP sum order: never under exact), then `--exl3_expert_rotation=3 --wide_rows=1024 --tp_router_gather_rows=512` (another TP sum order: never under exact), then `--wide_rows=1024 --tp_router_gather_rows=512`, then `--wide_rows=1024`, then `--wide_rows=1024 --tp_replicated_embedding=0`, then `--wide_rows=512`, then `--wide_rows=512 --tp_replicated_embedding=0`, then `--wide_rows=1024 --tp_draft_layers=0`, then `--wide_rows=1024 --tp_replicated_embedding=0 --tp_draft_layers=0`, then `--wide_rows=512 --tp_draft_layers=0`, then `--wide_rows=512 --tp_replicated_embedding=0 --tp_draft_layers=0`; a BATCH serve's: `--tp_draft_layers=0`, then `--tp_draft_layers=0 --tp_replicated_embedding=0`.

### GPU split PP5_A4NX

Weight family: exl3. Exact: held. Base (from `original_pp_depth8_a4nx` and the base's own settings, for each knob no selected set gives): `--card_order=0,1,3,4,2` `--rows=8` `--wide_rows=1024` `--prefill_cone=1` `--step_graphs=1` `--speculative=2` `--draft_positions=5` `--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4` `--draft_session_acceptance=6` `--pipeline_order=diagonal` `--pipeline_arrival=front` `--prefill_prompt_chunks=1` `--prefix_reuse_tokens=0`. PP5_A4NX's base: PP5's (its route, exclusions and the R5 layout with the PRO keeping layers 29..39, the head and the draft head) over the hybrid map whose original_layers are 29..39, with I8X2 operands (the split's own default), 2 Dec 2026. the PP5_A4NX hybrid map (the CMPs' layers' routed experts from codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw @ 2aaf191c, the PRO's layers 29..39 in the original format; its descriptor's quality none) with I8X2 decode operands (--exl3_tc_form=1, the split's default), the PRO, attention and shared experts PP5's own arithmetic; lossy against PP5 on A4NX layers: the A4NX map on TP4 (v010-a4nx P4, golden 435 at R=6, full reference): top-1 93.89 %, PPL 1.0996x of exact; PP5_A4NX's own golden capture is pending (v010-pp5a4nx).

| Axis | Value | Knob set | Evidence | GPU split (`--placement`) | Pipeline depth (`--pipeline_steps`) | Serving slots (`--session_slots`) |
| --- | --- | --- | --- | --- | --- | --- |
| category | code | `--draft_block=7` `--draft_positions=7` | As on PP5 (its evidence there), on the PP5_A4NX hybrid map: Depth 7 on PP5 at pipeline depth 8 with 8 serving slots, a development build of 8 Nov 2026 same-binary ABBA, code, identical outputs in 47 streams: with focus=decode's arm 1 (r4m) C1/C2/C4/C8 171.1/248.0/345.8/391.0 -> 190.9/251.5/366.5/417.9 tok/s (+11.55/+1.43/+5.97/+6.88 %), TTFT p50 flat; alone (r3m) +2.21/-1.74/+0.86/-1.62 %, the C2 and C8 losses inside the arms' spread (10.20/5.14 and 0.02/6.23 %). Code only: no other genre was measured. | PP5_A4NX | default | default |
| category | prose | (empty) | - | PP5_A4NX | default | default |
| category | structured | (empty) | - | PP5_A4NX | default | default |
| category | vision | HELD | Vision-axis selection awaits a vision benchmark and applicable runtime/identity evidence. | PP5_A4NX | - | - |
| category | balanced | (empty) | - | PP5_A4NX | default | default |
| exactness | exact | HELD | GPU split PP5_A4NX has no reference recipe: the A4NX map of its CMP layers is a lossy, fast map (on TP4, golden 435 at R=6: top-1 93.89 %, PPL 1.0996x of exact); the exact reference runs on GPU split PP5. | PP5_A4NX | - | - |
| exactness | balanced | (empty) | - | PP5_A4NX | default | default |
| exactness | fast | (empty) | - | PP5_A4NX | default | default |
| concurrency | single | `--rows=6` | As on PP5 (its evidence there), on the PP5_A4NX hybrid map: r7c g3: PP5 at the default pipeline depth 5 with 8 serving slots and 6 rows, the fastest C1 decode arm in every genre (+1.5-1.6 % over g1), outputs identical (decision G). The measurement's --session_slots=8 is not inserted (9 Nov: context is the user's choice and sessions are as many as fit): the raw default --session_slots=max keeps the multi-session pipeline depth 5. | PP5_A4NX | default | default |
| concurrency | multiple | `original_pp_depth8_a4nx` without `--prefix_reuse`, `--session_slots`; yields `--draft_block`, `--draft_positions`, `--draft_policy`, `--draft_session_acceptance`, `--layout` where another set gives them | As on PP5 (its evidence there), on the PP5_A4NX hybrid map: PP5 at pipeline depth 8 with 8 serving slots: S10 gxf_s10_original_multiple, C1-C8 in three genres, against depth 5 in S07 (recipe original_pp_depth8). --prefix_reuse=0 pinned the measurement protocol and is dropped (r6a: no cell loses beyond spread). The recipe yields its draft block, depth, policy and session acceptance (block 5, depth 5, fixed policy 0, acceptance 0) to category=code and focus=decode: its measured values run wherever those sets give none. The fixed policy is no CLI default (the Original placements default to the cost-priced depth), so a dropped policy would change every other row. The recipe's --session_slots=8 is dropped too (9 Nov): the row serves as many sessions as fit at the context (the raw default max: 6 at 1M on v0.0.4-alpha, measured 17 Nov 2026 by a plain default serve), at pipeline depth 8; unmeasured above and below 8 until U6. | PP5_A4NX | 8 (generate 2) | default |
| concurrency | balanced | (empty) | - | PP5_A4NX | default | default |
| focus | balanced | (empty) | - | PP5_A4NX | default | default |
| focus | ttft | (empty) | - | PP5_A4NX | default | default |
| focus | decode | `--draft_policy=1` `--draft_session_acceptance=6` `--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4` | As on PP5 (its evidence there), on the PP5_A4NX hybrid map: The focus=decode recipe (v0.0.9-beta, 29 Nov 2026): the L4 layout with the base's draft set and schedule, the draft depth cost-priced as the PP5 default is, on an R&D build of the release's scheduling and index scan, PP5 at pipeline depth 5 with 6 serving slots at 1M, outputs identical to v0.0.8-alpha's on 3 fixed Fraser T=0 inputs: against v0.0.8-alpha's L4 without the draft set 256K 1.076x, 4x128K 1.041x, Fraser C1 1.016x, C4 1.080x, 1M 1.201x, 1M decode 10.8 ms; against v0.0.8-alpha's release executable with the draft set in the same window C1 1.010x, C4 0.999x, and over two repeat runs C4 stream 0.990x / aggregate 1.007x, C6 0.991x / 0.991x. The draft set on v0.0.8-alpha's release executable (5 fixed Fraser T=0 inputs, 5/5 identical): C1 1.047x (5.14 tokens a step), prose +12.4 %, C4 stream +11.5 % / aggregate +10.1 %, C6 +8.5 % / +6.6 %. Earlier: Arm 1 (cost-priced draft depth, session acceptance 6) on PP5 at pipeline depth 8 with 8 serving slots, a development build of 8 Nov 2026 same-binary ABBA r1m, identical outputs in 141 streams, TTFT unchanged: code C1/C2/C4/C8 +4.69/+8.87/+1.74/+2.44 %, prose +3.83/+3.32/+1.72/+1.74 %, structured +0.13/-0.58/-0.05/-0.10 % (within spread). Decode only: the same-binary rule takes the faster identical path. From 1 Dec 2026 the base's draft is block 5 with session acceptance 6, so focus=decode runs v0.0.8-alpha's focus=decode draft (cost-priced depth, session acceptance 6, block and positions 5) on the L4 layout: on the release executable against v0.0.8-alpha's default at 1M, 4 x 128K decode 1.15x, 1M decode 1.13x, Fraser C1 1.02x, C4 1.08x, C6 1.06x, its first token 1.01x. | PP5_A4NX | default | default |
| focus | prefill | `--layout=vision: card 0; embedding: card 0; layers 0..3, 25..27: card 0; layers 8..9, 20..24: card 1; layers 14..19, 28: card 2; layers 4..7, 10..13: card 3; layers 29..39: card 4; head: card 4; draft head: card 4` `--pipeline_arrival=all` `--side_copies=large` `--pipeline_retire=mark` | As on PP5 (its evidence there), on the PP5_A4NX hybrid map: The focus=prefill recipe (v0.0.9-beta, 29 Nov 2026): the Z8 layout (layers 0..3 and 25..27 on card 0, 8..9 and 20..24 on card 1, 14..19 and 28 on card 2, 4..7 and 10..13 on card 3; the PRO keeps layers 29..39) with the arrival gate on every step, large side copies on a download and an upload stream a card and retirement by mark, over the base's draft set, on the R&D build of the shipped scheduling and index scan, PP5 at pipeline depth 5 with 6 serving slots at 1M: 256K 4,959 tok/s (1.22x v0.0.8-alpha's L4), 4x128K 4,847 (1.13x), Fraser C1 184 (1.04x), C4 395 (0.97x; 0.89x of v0.0.8-alpha's release executable with the draft set in the same window, 443), C6 439 (0.97x of that, 453), 1M 4,941 tok/s (1.60x), 1M decode 11.8 ms; outputs identical to v0.0.8-alpha's (3/3 fixed Fraser T=0 inputs). Prefill only: decode at four and six sessions pays 3-11 %. A measured alternative layout (layers 18..19 on card 1, 20 on card 2): 1M 1.69x but C1 0.95x, C4 0.87x; not taken. | PP5_A4NX | default | default |


## Retained route proposals

These records are held metadata, never executable resolver settings. Tuple order is
category / exactness / concurrency / focus; listed values are proposals requiring the stated gates.

### pp5_head_lease

Family: original. Proposed: `code,prose,structured / balanced,fast / single / decode`.

Branch control: `original_head_offload=1`. Old fallback: `original_head_offload=0; native PRO head`.

Native PP5, original 8/7/7/7/11 layer map, native PRO norm/sampler/draft; text; measured short-context DSpark recipe.

HOLD: Retained without a new native run: prior C1 benefit is no better than banked, with larger C4/C8 losses. No active mapping.

### pp5_eight_layers

Family: original. Proposed: `code,prose,structured / fast / multiple / decode`.

Branch control: `layout=8/8/8/8/8`. Old fallback: `layout=8/7/7/7/11`.

Native PP5 PRO layers change; C1 regressions exclude single; measured additional certain-token error excludes balanced/exact.

HOLD: Parked after paired C1/C2 regressions and changed outputs. Earlier one-pass C4/C8 gains do not justify the fast-only precision tradeoff; no selectable tuple.

### pp5_head_mask

Family: original. Proposed: `code,prose,structured / balanced,fast / single,multiple / decode`.

Branch control: `original_head_offload=2 original_head_stream_mask=1`. Old fallback: `original_head_stream_mask=0`.

Requires unintegrated banked head; stored-row masks; synthetic/component timing and native short smoke do not establish model-vector or native speed qualification.

HOLD: Forced actual THIN2/THIN8 full vectors, NLL/PPL/top agreement, canonical state and outputs; paired native C1 versus C2-C8 including real overlap.

### pp5_queue_ahead

Family: original. Proposed: `code,prose,structured / balanced,fast / single,multiple / decode`.

Branch control: `pipeline_queue_ahead=1`. Old fallback: `pipeline_queue_ahead=0`.

Native PP5 coordinator; bounded numerical/output evidence; measured speed is flat/noise.

HOLD: Convincing paired gain in a specialized tuple, objective cross-effects and relevant speculative/concurrent state gates.

### pp5_prefill_cadence

Family: original. Proposed: `code,prose,structured / balanced,fast / multiple / ttft,prefill`.

Branch control: `prefill_decode_every>0 with prefill_order=0`. Old fallback: `prefill_decode_every=0`.

Round-robin prompt chunks, independent decoder owners; source/host fixture only.

HOLD: Native overlapping prefills and decoder fairness; full-vector/state/output gates; paired TTFT/decode/prefill and C2-C8 performance.

### tp_round_once

Family: exl3. Proposed: `code,prose,structured / balanced,fast / single,multiple / decode`.

Branch control: `tp_decode_round_once=1`. Old fallback: `tp_decode_round_once=0`.

BF16 partials summed in rank-order FP32 then one rounding; different canonical values; measured serving regressions.

HOLD: No selectable tuple: full-vocabulary quality and a useful specialized speed tradeoff remain unqualified.

### tp_prompt_chunks

Family: exl3. Proposed: `code,prose,structured / balanced,fast / multiple / decode,ttft`.

Branch control: `prefill_prompt_chunks=1 prefill_first=0 prefill_order=0`. Old fallback: `prefill_prompt_chunks=0`.

Explicit raw launch guard; scoped mixed-output evidence only; cold BATCH composition and solo golden are distinct.

HOLD: Independent full-logit/NLL/PPL/state qualification, current-source paired objective effects; no strict-exact claim for EXL3.

### prefix_fork

Family: exl3. Proposed: `code,prose,structured / balanced,fast / multiple / ttft`.

Branch control: `session_fork=1 prefill_prefix_stable=1`. Old fallback: `session_fork=0; cold prefill`.

Same authenticated owner, generation/lease checks and native-qualified stable prefix form; no cross-user reuse.

HOLD: Current-source complete recipe and mixed traffic qualification; no arbitrary extension, legacy-form or original exact admission.


## Route parameters

Each route is described by three separate parameters, derived from its settings: the GPU split
(`--placement`: TP4_PRO is tensor parallel across the four CMP 170HX with the RTX PRO 6000 as a pipeline
stage, PP5 the five GPUs in pipeline, TP4_EXL3 tensor parallel across the four CMP 170HX), the pipeline
depth (`--pipeline_steps`: the steps in flight) and the serving slots (`--session_slots`). A generate value
that differs from the serve value follows in parentheses.

| Route | GPU split (`--placement`) | Pipeline depth (`--pipeline_steps`) | Serving slots (`--session_slots`) |
| --- | --- | --- | --- |
| `batch_fixed` | TP4_EXL3 | 1 | 8 |
| `batch_adaptive` | TP4_EXL3 | 1 | 8 |
| `batch_session` | TP4_EXL3 | 1 | 8 |
| `thin_fixed` | TP4_EXL3 | 2 | 1 |
| `batch_compromise` | TP4_EXL3 | 1 | 8 |
| `original_tp_serial2` | TP4_PRO | 2 | 1 |
| `original_pp_depth8` | PP5 | 8 (generate 2) | 8 |
| `original_pp_depth5` | PP5 | 5 (generate 2) | 8 |
| `thin_full_layers` | TP4_EXL3 | 2 | 1 |
| `original_reference_serial_m1` | PP5 | 1 | 1 |
| `original_pp_banked_single` | PP5 | 5 (generate 1) | 8 |
| `original_pp_session6` | PP5 | 5 (generate 1) | 8 |
| `original_pp_ttft10` | PP5 | 5 (generate 1) | 8 |
| `original_pp_structured0` | PP5 | 5 (generate 1) | 8 |
| `engram_disk_held` | default | default | default |
| `exl3_exact_shaping` | TP4_EXL3 | default | 1 |
| `thin_fixed_a4nx` | TP4_A4NX | 2 | 1 |
| `thin_fixed_fitq` | TP4_FITQ | 2 | 1 |
| `batch_adaptive_a4nx` | TP4_A4NX | 1 | 8 |
| `batch_adaptive_fitq` | TP4_FITQ | 1 | 8 |
| `original_pp_depth8_a4nx` | PP5_A4NX | 8 (generate 2) | 8 |

## Knob values

### batch_fixed

Full-depth code-first BATCH with the merged pool/deferred-slot core3; cold identity and current-source serving qualification are mandatory.

GPU split: TP4_EXL3. Pipeline depth: 1. Serving slots: 8.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8,8,12,12,16,24,32,48
--batch_verifiers=1,2,2,4,4,4,8,8
--batch_wide_head=1
--batch_draft_rows=1
--draft_policy=0
--batch_core_once=3
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Serve additions:

```text
--session_slots=8
--prefill_first=1
--prefix_reuse=0
--prefill_decode_rows=1024
--prefill_decode_rounds=1
--prefill_decode_waiters=0
--prefill_order=3
```

Generate base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8
--batch_verifiers=1
--batch_wide_head=1
--batch_draft_rows=1
--draft_policy=0
--batch_core_once=3
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Measured frozen S10/e4c188e (base5029986), ordinary binary8d9b8b05, context65536/eight slots/four CMPs180W. C1 per stream; C2/C4/C8 aggregate. code C1/C2/C4/C8 265.854/296.834/377.388/469.537 tok/s. prose C1/C2/C4/C8 163.711/217.742/291.146/382.997 tok/s. structured C1/C2/C4/C8 339.241/452.462/613.633/787.722 tok/s. Fraser median/worst ms: C1 1579.20/1585.00; C4 4140.55/6846.50; C8 7763.70/14601.50; ten/three/three batches. Warm-short/all-short max SSE content gaps 0.480538/0.488661s; sampled native decode/prefill progress in both warm repetitions. These are not native token clocks or an isolated GPU pause. Minimum CMP free at readiness 425MiB. Full selected8/256 references and141 MiaAI request/text/native-count/finish signatures pass;35 M identities pass. Observed post-window device/cap restoration and full artifact/source closure pass. Own one-CPU low-priority build10:07:10-10:20:44 overlaps MiaAI and most M; Fraser begins after it. Sequential observations; no isolated causal or global-optimum claim. Cold prefill, full mixed traffic and1M work were not requested. No bounded-balanced admission or current-main default comparison follows from this window. Current S10 full-vocabulary/reference distance and PPL are unmeasured; the S06 cached-eight diagnostic remains separately sourced. Current HC/forms, no added lossy arithmetic; not official-exact. Source: evidence/gxf_s10_fixed_multiple_strict_s10_v1.json. Current raw 39980 control (not a selected axis): code C1/C2/C4/C8 239.200/284.234/388.513/438.798tok/s; prose C1/C2/C4/C8 169.926/258.172/373.774/446.555tok/s; structured C1/C2/C4/C8 340.663/453.337/613.833/791.158tok/s; Fraser C1/C4/C8 median/worst1578.10/1583.40,4110.05/6752.30,7620.10/14295.10ms; warm-short SSE max0.469012s. Code dominates the old adaptive/session control in all four cells; prose/structured stay within90% of observed best. This is not an independently proven zero-regression comparison or all-balanced admission. N build36 overlaps part of this control Fraser; no isolated causal inference. Source:evidence of the control matrix strict xf18 run of 5 Nov 2026. Fresh raw-main mixed comparison xf19: 39980, explicit65K; scenario order C1/C2burst/C2stagger/C4burst/C4stagger/C8burst/C8stagger. BATCH8 whole-window rates 128.661/145.732/133.334/161.279/159.154/181.848/179.383; trueTHIN1 122.756/122.618/119.106/122.719/122.579/122.622/122.647tok/s. These14.3k/0/690 controls use BATCHcore3 or THINwide1024/pipeline1/layers1, not the S10 axis settings. 112cross-family request/text/reason/native-count/finish signatures and96non-solo comparisons per arm pass; each has selected8/256+35M closure. M warm-short SSE gaps BATCH/THIN 0.473759/0.020419s; native overlap both warm True/False. Minimum CMP free 425/3203MiB. SSE gaps are not native token clocks; one-slot serialization is not pause-free overlap. BATCH90%mixed-floor screen=True; same-recipe SSE repeat delta +4.747ms with different preceding traffic. No latency gate waived or tuple admitted. S10freshmixed17 was not run; other concurrencies/full1M remain unmeasured. Source:evidence/xf19_raw_mixed_comparison_v1.json (both independently pinned strict summaries). Serve's prefill order is shortest with concurrent short tails (--prefill_order=3) since 1 Dec 2026: shortest-remaining-prompt order (2) prefilled eight equal donor prompts one at a time and cost C8 aggregate decode 11 % (v0.0.9-beta release executable, 65,536 x 8, 150 W: 774-776 against 868-870 tok/s, C1 equal); round-robin order (0, the 6 Nov BATCH argv's) gave the C8 back but held three short Fraser prompts behind a 52,905-token prefill (first token 11.6 s median, 15.5 s worst, against 1.8 / 1.9 s); order 3 keeps both (C8 868.4-869.7, the short prompts 1.82-1.88 / 1.94-2.00 s), texts identical.

### batch_adaptive

BATCH with the measured row/verifier menu and adaptive draft prices.

GPU split: TP4_EXL3. Pipeline depth: 1. Serving slots: 8.

Numerical class: `same_bits`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8,8,12,12,16,24,32,48
--batch_verifiers=1,2,2,4,4,4,8,8
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000
--draft_policy=2
--batch_core_once=2
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Serve additions:

```text
--session_slots=8
--prefill_first=1
--prefix_reuse=0
--prefill_decode_rows=1024
--prefill_decode_rounds=1
--prefill_decode_waiters=0
--prefill_order=3
```

Generate base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8
--batch_verifiers=1
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500
--draft_policy=2
--batch_core_once=2
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Measured frozen S10/e4c188e (base5029986), ordinary binary8d9b8b05, context65536/eight slots/four CMPs180W. C1 per stream; C2/C4/C8 aggregate. code C1/C2/C4/C8 224.170/278.327/359.324/432.990 tok/s. prose C1/C2/C4/C8 167.648/274.233/361.298/450.231 tok/s. structured C1/C2/C4/C8 338.899/451.601/611.101/787.726 tok/s. Fraser median/worst ms: C1 1580.00/1586.60; C4 4105.00/6731.10; C8 7622.45/14307.60; ten/three/three batches. Warm-short/all-short max SSE content gaps 0.473398/0.483963s; sampled native decode/prefill progress in both warm repetitions. These are not native token clocks or an isolated GPU pause. Minimum CMP free at readiness 423MiB. Full selected8/256 references and141 MiaAI request/text/native-count/finish signatures pass;35 M identities pass. Observed post-window device/cap restoration and full artifact/source closure pass. Own one-CPU startup checks10:28:35-10:28:45 overlap MiaAI; M/Fraser follow later. Sequential observations; no isolated causal or global-optimum claim. Cold prefill, full mixed traffic and1M work were not requested. No bounded-balanced admission or current-main default comparison follows from this window. Current S10 full-vocabulary/reference distance and PPL are unmeasured; the S06 cached-eight diagnostic remains separately sourced. Current HC/forms, no added lossy arithmetic; not official-exact. Source: evidence/gxf_s10_adaptive_multiple_strict_s10_v1.json. Current raw 39980 control (not a selected axis): code C1/C2/C4/C8 239.200/284.234/388.513/438.798tok/s; prose C1/C2/C4/C8 169.926/258.172/373.774/446.555tok/s; structured C1/C2/C4/C8 340.663/453.337/613.833/791.158tok/s; Fraser C1/C4/C8 median/worst1578.10/1583.40,4110.05/6752.30,7620.10/14295.10ms; warm-short SSE max0.469012s. Code dominates the old adaptive/session control in all four cells; prose/structured stay within90% of observed best. This is not an independently proven zero-regression comparison or all-balanced admission. N build36 overlaps part of this control Fraser; no isolated causal inference. Source:evidence of the control matrix strict xf18 run of 5 Nov 2026. Fresh raw-main mixed comparison xf19: 39980, explicit65K; scenario order C1/C2burst/C2stagger/C4burst/C4stagger/C8burst/C8stagger. BATCH8 whole-window rates 128.661/145.732/133.334/161.279/159.154/181.848/179.383; trueTHIN1 122.756/122.618/119.106/122.719/122.579/122.622/122.647tok/s. These14.3k/0/690 controls use BATCHcore3 or THINwide1024/pipeline1/layers1, not the S10 axis settings. 112cross-family request/text/reason/native-count/finish signatures and96non-solo comparisons per arm pass; each has selected8/256+35M closure. M warm-short SSE gaps BATCH/THIN 0.473759/0.020419s; native overlap both warm True/False. Minimum CMP free 425/3203MiB. SSE gaps are not native token clocks; one-slot serialization is not pause-free overlap. BATCH90%mixed-floor screen=True; same-recipe SSE repeat delta +4.747ms with different preceding traffic. No latency gate waived or tuple admitted. S10freshmixed17 was not run; other concurrencies/full1M remain unmeasured. Source:evidence/xf19_raw_mixed_comparison_v1.json (both independently pinned strict summaries). Serve's prefill order is shortest with concurrent short tails (--prefill_order=3) since 1 Dec 2026: shortest-remaining-prompt order (2) prefilled eight equal donor prompts one at a time and cost C8 aggregate decode 11 % (v0.0.9-beta release executable, 65,536 x 8, 150 W: 774-776 against 868-870 tok/s, C1 equal); round-robin order (0, the 6 Nov BATCH argv's) gave the C8 back but held three short Fraser prompts behind a 52,905-token prefill (first token 11.6 s median, 15.5 s worst, against 1.8 / 1.9 s); order 3 keeps both (C8 868.4-869.7, the short prompts 1.82-1.88 / 1.94-2.00 s), texts identical.

### batch_session

BATCH with session acceptance mode 5 and tied plan cuts.

GPU split: TP4_EXL3. Pipeline depth: 1. Serving slots: 8.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8,8,12,12,16,24,32,48
--batch_verifiers=1,2,2,4,4,4,8,8
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000
--draft_policy=2
--draft_session_acceptance=5
--batch_plan_ties=1
--batch_core_once=2
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Serve additions:

```text
--session_slots=8
--prefill_first=1
--prefix_reuse=0
--prefill_decode_rows=1024
--prefill_decode_rounds=1
--prefill_decode_waiters=0
--prefill_order=3
```

Generate base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8
--batch_verifiers=1
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500
--draft_policy=2
--draft_session_acceptance=5
--batch_plan_ties=1
--batch_core_once=2
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Measured frozen S10/e4c188e (base5029986), ordinary binary8d9b8b05, context65536/eight slots/four CMPs180W. C1 per stream; C2/C4/C8 aggregate. code C1/C2/C4/C8 227.868/283.425/369.675/433.150 tok/s. prose C1/C2/C4/C8 168.169/273.004/377.822/489.290 tok/s. structured C1/C2/C4/C8 339.781/451.463/612.148/787.766 tok/s. Fraser median/worst ms: C1 1578.35/1584.90; C4 4116.50/6760.10; C8 7628.85/14294.90; ten/three/three batches. Warm-short/all-short max SSE content gaps 0.473932/0.483005s; sampled native decode/prefill progress in both warm repetitions. These are not native token clocks or an isolated GPU pause. Minimum CMP free at readiness 423MiB. Full selected8/256 references and141 MiaAI request/text/native-count/finish signatures pass;35 M identities pass. Observed post-window device/cap restoration and full artifact/source closure pass. No own C build or host-test overlap. Sequential observations; no isolated causal or global-optimum claim. Cold prefill, full mixed traffic and1M work were not requested. No bounded-balanced admission or current-main default comparison follows from this window. Current S10 full-vocabulary/reference distance and PPL are unmeasured; the S06 cached-eight diagnostic remains separately sourced. Current HC/forms, no added lossy arithmetic; not official-exact. Source: evidence/gxf_s10_session_multiple_strict_s10_v1.json. Current raw 39980 control (not a selected axis): code C1/C2/C4/C8 239.200/284.234/388.513/438.798tok/s; prose C1/C2/C4/C8 169.926/258.172/373.774/446.555tok/s; structured C1/C2/C4/C8 340.663/453.337/613.833/791.158tok/s; Fraser C1/C4/C8 median/worst1578.10/1583.40,4110.05/6752.30,7620.10/14295.10ms; warm-short SSE max0.469012s. Code dominates the old adaptive/session control in all four cells; prose/structured stay within90% of observed best. This is not an independently proven zero-regression comparison or all-balanced admission. N build36 overlaps part of this control Fraser; no isolated causal inference. Source:evidence of the control matrix strict xf18 run of 5 Nov 2026. Fresh raw-main mixed comparison xf19: 39980, explicit65K; scenario order C1/C2burst/C2stagger/C4burst/C4stagger/C8burst/C8stagger. BATCH8 whole-window rates 128.661/145.732/133.334/161.279/159.154/181.848/179.383; trueTHIN1 122.756/122.618/119.106/122.719/122.579/122.622/122.647tok/s. These14.3k/0/690 controls use BATCHcore3 or THINwide1024/pipeline1/layers1, not the S10 axis settings. 112cross-family request/text/reason/native-count/finish signatures and96non-solo comparisons per arm pass; each has selected8/256+35M closure. M warm-short SSE gaps BATCH/THIN 0.473759/0.020419s; native overlap both warm True/False. Minimum CMP free 425/3203MiB. SSE gaps are not native token clocks; one-slot serialization is not pause-free overlap. BATCH90%mixed-floor screen=True; same-recipe SSE repeat delta +4.747ms with different preceding traffic. No latency gate waived or tuple admitted. S10freshmixed17 was not run; other concurrencies/full1M remain unmeasured. Source:evidence/xf19_raw_mixed_comparison_v1.json (both independently pinned strict summaries). Serve's prefill order is shortest with concurrent short tails (--prefill_order=3) since 1 Dec 2026: shortest-remaining-prompt order (2) prefilled eight equal donor prompts one at a time and cost C8 aggregate decode 11 % (v0.0.9-beta release executable, 65,536 x 8, 150 W: 774-776 against 868-870 tok/s, C1 equal); round-robin order (0, the 6 Nov BATCH argv's) gave the C8 back but held three short Fraser prompts behind a 52,905-token prefill (first token 11.6 s median, 15.5 s worst, against 1.8 / 1.9 s); order 3 keeps both (C8 868.4-869.7, the short prompts 1.82-1.88 / 1.94-2.00 s), texts identical.

### thin_fixed

THIN with fixed full draft depth five, one serving slot and 2048-row prefill. Canonical sharded THIN head and draft-head strategy.

GPU split: TP4_EXL3. Pipeline depth: 2. Serving slots: 1.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8,6
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=2
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--card_memory_kept_free_mib=0
--draft_policy=0
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
--batch_core_once=2
```

Serve additions:

```text
--session_slots=1
--prefix_reuse=0
```

Generate base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8,6
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=2
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--card_memory_kept_free_mib=0
--draft_policy=0
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
--batch_core_once=2
```

Measured frozen S10/e4c188e, ordinary binary8d9b8b05, context65536/one true-THIN slot, wide2048/pipeline2/tp_draft_layers0, four CMPs180W. C1 code 230.347tok/s. C1 prose 158.591tok/s. C1 structured 332.793tok/s. Fraser10cold median/worst 1381.35/1390.70ms; cold prefill9 median 3904tok/s, allcached0; minimum CMP free 3181MiB. Full selected8/256 references,15 MiaAI signatures,source/artifact closure and observed cap restoration pass. No own C build/test overlap. C2-C8, mixed, pause and full1M work unmeasured by this window. Separate S10 one1M-slot allocation/short window: C1 code 229.339, prose 157.465, structured 327.399tok/s; 15MiB minimum free, both2048/1024 mc_check2 pairs pass. Allocation/short work only, no full1M/pi proof; context1048576 is a raw override, never inserted by this axis. Source:evidence/gxf_s10_single_1m_strict_s10_v1.json. Current HC/forms, no added lossy arithmetic; not official-exact. Current full-vocabulary reference distance, corpusPPL and all-width bit equality unmeasured. Historical S06 eight-position numerics remain in the source registry. Source:evidence/gxf_s10_single_layers0_strict_xf18_v1.json. Fresh raw-main mixed comparison xf19: 39980, explicit65K; scenario order C1/C2burst/C2stagger/C4burst/C4stagger/C8burst/C8stagger. BATCH8 whole-window rates 128.661/145.732/133.334/161.279/159.154/181.848/179.383; trueTHIN1 122.756/122.618/119.106/122.719/122.579/122.622/122.647tok/s. These14.3k/0/690 controls use BATCHcore3 or THINwide1024/pipeline1/layers1, not the S10 axis settings. 112cross-family request/text/reason/native-count/finish signatures and96non-solo comparisons per arm pass; each has selected8/256+35M closure. M warm-short SSE gaps BATCH/THIN 0.473759/0.020419s; native overlap both warm True/False. Minimum CMP free 425/3203MiB. SSE gaps are not native token clocks; one-slot serialization is not pause-free overlap. BATCH90%mixed-floor screen=True; same-recipe SSE repeat delta +4.747ms with different preceding traffic. No latency gate waived or tuple admitted. S10freshmixed17 was not run; other concurrencies/full1M remain unmeasured. Source:evidence/xf19_raw_mixed_comparison_v1.json (both independently pinned strict summaries).

### batch_compromise

Qualification candidate: BATCH with 2048-row cold prefill and the current 1024-row active-prefill cap.

GPU split: TP4_EXL3. Pipeline depth: 1. Serving slots: 8.

Numerical class: `same_bits`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8,8,12,12,16,24,32,48
--batch_verifiers=1,2,2,4,4,4,8,8
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000
--draft_policy=2
--batch_core_once=2
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Serve additions:

```text
--session_slots=8
--prefill_first=1
--prefix_reuse=0
--prefill_decode_rows=1024
--prefill_decode_rounds=1
--prefill_decode_waiters=0
--prefill_order=3
```

Generate base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8
--batch_verifiers=1
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500
--draft_policy=2
--batch_core_once=2
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Measured S05 gxf_s05_mix2048: both full8/256 generate files equal the frozen BATCH family controls (30K24b0b22314d2, Fraserf49e8badff47). Eight-slot/65536-token serve fails the model memory planner before readiness; no serving rates, TTFT, pauses or memory-ready values are measured. The source candidate is held. This is a resource refusal, not a numerical mismatch. Source: the GNmac port's evidence of the S05 2048-token mix, 5 Nov 2026.

### original_tp_serial2

Original-weight native PRO tail with the existing serial four-CMP prefix, two pipeline steps and one serving slot.

GPU split: TP4_PRO. Pipeline depth: 2. Serving slots: 1.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_pro
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--card_order=0,1,3,4,2
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_policy=0
--card_memory_kept_free_mib=0
--pipeline_steps=2
--official_hc_rows=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
```

Serve additions:

```text
--session_slots=1
--prefix_reuse=0
--prefill_order=0
--original_batch=0
```

Generate base:

```text
--placement=tp4_pro
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--card_order=0,1,3,4,2
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_policy=0
--card_memory_kept_free_mib=0
--pipeline_steps=2
--official_hc_rows=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
```

Measured frozen S10/e4c188e (base5029986), ordinary binary 8d9b8b05. Original pack, native PRO and four CMPs at 180 W, context 65536, 1 slot(s), prefix reuse off. C1 rates are per stream; C2/C4/C8 rates are aggregates. code C1/C2/C4/C8: 207.123/unmeasured/unmeasured/unmeasured tok/s. MiaAI median TTFT: 100.60/unmeasured/unmeasured/unmeasured ms (small decode prompts, not Fraser). prose C1/C2/C4/C8: 150.795/unmeasured/unmeasured/unmeasured tok/s. MiaAI median TTFT: 78.95/unmeasured/unmeasured/unmeasured ms (small decode prompts, not Fraser). structured C1/C2/C4/C8: 288.582/unmeasured/unmeasured/unmeasured tok/s. MiaAI median TTFT: 73.30/unmeasured/unmeasured/unmeasured ms (small decode prompts, not Fraser). Full selected 8/256 records and 15 MiaAI request/text/native-count/finish signatures pass. Minimum CMP free at readiness: 5503 MiB. Startup expansion, artifact/source pins, original-pack stat and device/cap restoration pass. Five C1 batches and three batches at each requested C2/C4/C8 cell. No own C-build/host-test overlap. Sequential observations, no causal or global-optimum claim. Cold prefill, Fraser, mixed traffic, long-prefill pauses, 1M fit and full-context work were not requested. Current HC/current forms; no added lossy arithmetic, not official-exact. Source: evidence/gxf_s10_original_single_strict_s10_v1.json. Historical original numerical diagnostic, O xo03/xo16: eight aligned cached-one teacher inputs, 1,034,240 F32 logits. PP5 and TP4_PRO captures are equal; against R original parent PRO2 with unchanged sparse core CMP0, mean/max KL 0.0407172/0.144973 nats, raw RMS/max 0.568391/4.276049, teacher top1 8/8. Source75 baseline replay preserves those captures. Not untouched all-PRO, corpus PPL, generated agreement or current-S10 full-vocabulary distance. See evidence/xo16_serial_reference_distance_v1.json and R&D logs (5 Nov 2026 09:26). Same-binary C1 route comparison also qualifies balanced-category single/decode: TP4_PRO at pipeline depth 2 with 1 serving slot (session0) beats banked PP5/session6 in all three genres with identical full outputs. TP versus banked structured284.74/250.51, code203.40/193.00, prose148.02/131.28tok/s. Banked has lower TTFT, so this decision is decode-only. Session6 on that TP4_PRO route is flat within repeat spread and is not selected.

### original_pp_depth8

Original-weight PP5 placement at measured depth8 for all supported multiple-user decode categories; eight serving slots.

GPU split: PP5. Pipeline depth: 8 (generate 2). Serving slots: 8.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--card_order=0,1,3,4,2
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_policy=0
--card_memory_kept_free_mib=0
--pipeline_steps=8
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--official_hc_rows=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
```

Serve additions:

```text
--session_slots=8
--prefix_reuse=0
--prefill_order=0
--original_batch=0
```

Generate base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--card_order=0,1,3,4,2
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_policy=0
--card_memory_kept_free_mib=0
--pipeline_steps=2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--official_hc_rows=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
```

Measured frozen S10/e4c188e (base5029986), ordinary binary 8d9b8b05. Original pack, native PRO and four CMPs at 180 W, context 65536, 8 slot(s), prefix reuse off. C1 rates are per stream; C2/C4/C8 rates are aggregates. code C1/C2/C4/C8: 171.738/250.459/347.808/406.960 tok/s. MiaAI median TTFT: 52.09/80.32/141.81/270.50 ms (small decode prompts, not Fraser). prose C1/C2/C4/C8: 125.831/245.219/404.221/408.524 tok/s. MiaAI median TTFT: 43.18/72.21/122.19/223.41 ms (small decode prompts, not Fraser). structured C1/C2/C4/C8: 248.989/472.013/763.691/783.115 tok/s. MiaAI median TTFT: 41.95/64.10/109.81/190.95 ms (small decode prompts, not Fraser). Full selected 8/256 records and 141 MiaAI request/text/native-count/finish signatures pass. Non-speculative 8/256 controls also pass. Minimum CMP free at readiness: 3253 MiB. Startup expansion, artifact/source pins, original-pack stat and device/cap restoration pass. Five C1 batches and three batches at each requested C2/C4/C8 cell. No own C-build/host-test overlap. Sequential observations, no causal or global-optimum claim. Cold prefill, Fraser, mixed traffic, long-prefill pauses, 1M fit and full-context work were not requested. Current HC/current forms; no added lossy arithmetic, not official-exact. Source: evidence/gxf_s10_original_multiple_strict_s10_v1.json. Historical original numerical diagnostic, O xo03/xo16: eight aligned cached-one teacher inputs, 1,034,240 F32 logits. PP5 and TP4_PRO captures are equal; against R original parent PRO2 with unchanged sparse core CMP0, mean/max KL 0.0407172/0.144973 nats, raw RMS/max 0.568391/4.276049, teacher top1 8/8. Source75 baseline replay preserves those captures. Not untouched all-PRO, corpus PPL, generated agreement or current-S10 full-vocabulary distance. See evidence/xo16_serial_reference_distance_v1.json and R&D logs (5 Nov 2026 09:26).

### original_pp_depth5

Original-weight PP5 placement, five pipeline steps and eight serving slots for multiple-user prose/structured decode.

GPU split: PP5. Pipeline depth: 5 (generate 2). Serving slots: 8.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--card_order=0,1,3,4,2
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_policy=0
--card_memory_kept_free_mib=0
--pipeline_steps=5
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--official_hc_rows=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
```

Serve additions:

```text
--session_slots=8
--prefix_reuse=0
--prefill_order=0
--original_batch=0
```

Generate base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--card_order=0,1,3,4,2
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_policy=0
--card_memory_kept_free_mib=0
--pipeline_steps=2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--official_hc_rows=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
```

Measured gxf_s07_original_other_multiple on S07/source7a066f2, original packed weights, native PRO and four CMPs at180W; prefix_reuse0, context65536, 8 slots. C1 is per stream; C2/C4/C8 are aggregate. code C1/C2/C4/C8 171.69/225.38/348.57/388.56tok/s. prose C1/C2/C4/C8 125.79/244.86/403.40/406.76tok/s. structured C1/C2/C4/C8 249.23/471.77/762.82/780.20tok/s. Full selected8/256 control records agree; MiaAI request/text/native-count/finish 141/141 agree. Minimum CMP free memory at readiness 3202MiB. Fraser TTFT, cold prefill, pauses, mixed traffic, 1M work and the balanced envelope were not measured in this window. This is current arithmetic, not official-exact. First window's initial30s overlapped S's CPU build, which finished05:21:59; later windows did not overlap that build. Source: evidence/s07_original_axes_summary_v1.json and evidence/gxf_s07_original_other_multiple.

### thin_full_layers

Single-user code decode: full fixed draft depth five with layer drafting enabled.

GPU split: TP4_EXL3. Pipeline depth: 2. Serving slots: 1.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=2
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--card_memory_kept_free_mib=0
--draft_policy=0
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
--batch_core_once=2
```

Serve additions:

```text
--session_slots=1
--prefix_reuse=0
```

Generate base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=2
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--card_memory_kept_free_mib=0
--draft_policy=0
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
--batch_core_once=2
```

Measured frozen S10/e4c188e, ordinary binary8d9b8b05, context65536/one true-THIN slot, wide2048/pipeline2/tp_draft_layers1, four CMPs180W. C1 code 258.344tok/s. C1 prose 163.744tok/s. C1 structured 338.442tok/s. Fraser10cold median/worst 1384.35/1393.90ms; cold prefill9 median 3901tok/s, allcached0; minimum CMP free 823MiB. Full selected8/256 references,15 MiaAI signatures,source/artifact closure and observed cap restoration pass. No own C build/test overlap. C2-C8, mixed, pause and full1M work unmeasured by this window. Compared with matched layer0: code +12.15%; prose/structured also increase; Fraser median/worst +3.00/+3.20ms. FAIL strict no-worse TTFT for a balanced-focus choice; selected only for explicit code/single/decode. No1M capacity inference: this arm has2358MiB less free memory at65K. Current HC/forms, no added lossy arithmetic; not official-exact. Current full-vocabulary reference distance, corpusPPL and all-width bit equality unmeasured. Historical S06 eight-position numerics remain in the source registry. Source:evidence/gxf_s10_single_layers1_strict_xf18_v1.json. Fresh raw-main mixed comparison xf19: 39980, explicit65K; scenario order C1/C2burst/C2stagger/C4burst/C4stagger/C8burst/C8stagger. BATCH8 whole-window rates 128.661/145.732/133.334/161.279/159.154/181.848/179.383; trueTHIN1 122.756/122.618/119.106/122.719/122.579/122.622/122.647tok/s. These14.3k/0/690 controls use BATCHcore3 or THINwide1024/pipeline1/layers1, not the S10 axis settings. 112cross-family request/text/reason/native-count/finish signatures and96non-solo comparisons per arm pass; each has selected8/256+35M closure. M warm-short SSE gaps BATCH/THIN 0.473759/0.020419s; native overlap both warm True/False. Minimum CMP free 425/3203MiB. SSE gaps are not native token clocks; one-slot serialization is not pause-free overlap. BATCH90%mixed-floor screen=True; same-recipe SSE repeat delta +4.747ms with different preceding traffic. No latency gate waived or tuple admitted. S10freshmixed17 was not run; other concurrencies/full1M remain unmeasured. Source:evidence/xf19_raw_mixed_comparison_v1.json (both independently pinned strict summaries).

### original_reference_serial_m1

Original-weight official-reference arithmetic on the PP THIN serial M1 schedule with capacity512; default off. Standard batched prompts, physical ring wrap, rollback and TP remain open scope.

GPU split: PP5. Pipeline depth: 1. Serving slots: 1.

Numerical class: `reference_arithmetic`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--official_hc_rows=1
--official_reference=1
--card_order=0,1,3,4,2
--rows=1
--context_tokens=512
--wide_rows=0
--full_steps=0
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--speculative=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--card_memory_kept_free_mib=0
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
```

Serve additions:

```text
--session_slots=1
--prefix_reuse=0
--prefix_reuse_exact=0
--session_fork=0
--prefill_order=0
--original_batch=0
```

Generate base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--official_hc_rows=1
--official_reference=1
--card_order=0,1,3,4,2
--rows=1
--context_tokens=512
--wide_rows=0
--full_steps=0
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--speculative=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--card_memory_kept_free_mib=0
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
```

The original-weight reference recipe uses PP THIN serial M1, one session, context capacity 512. XR57 qualifies the production prepared-program prelude over 263 positions: all 34,000,640 full-vocabulary F32 logits and the first-eight-position block/carry endpoints across all 40 layers match the pinned original serial source. Two autonomous 256-draw real CLI arms match every source token ID and selected F32 logit bit; exact and control repeats pass. The fixed horizon includes post-EOS draws with --ignore_eos=1; ordinary EOS stopping remains the default. XR59 preserves canonical mc_check2 hashes 41eeb9c16e10/f49e8badff47 at both 2048/1024 widths. XR50b and XR53 provide the stated release linear/core/router and state/site/Engram/projection component proofs, including BF16 carrier and all-visible-index controls. Earlier XR48/XR49 retain their scoped source/state/cache proofs; those do not become a new production general-cache claim. Final-binary CLI/server/default and quiet-cost receipts, including final C1 cost, are maintained externally in COSTS.md and REPORT_v4.md and must pass before shipping. Prefix reuse/forks, speculative decoding, standard batched-prompt prefill, longer contexts, physical ring wrap, rollback, TP and image execution are outside this initial recipe. No balanced/default arithmetic or profile promotion is selected.

### original_pp_banked_single

Retained raw Original PP5 banked head/session6 route; no default tuple selects it after the same-binary decode win of TP4_PRO at pipeline depth 2 with 1 serving slot.

GPU split: PP5. Pipeline depth: 5 (generate 1). Serving slots: 8.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_order=1
--linear_profile=0
--pro_emulation=0
--card_order=0,1,3,4,2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--wide_rows=1024
--rows=8
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--draft=dspark
--draft_block=5
--draft_positions=5
--card_memory_kept_free_mib=0
--original_head_offload=2
--pipeline_steps=5
--official_hc_rows=0
--official_reference=0
--context_tokens=65536
--draft_policy=1
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--draft_learned_acceptance=0
--draft_session_acceptance=6
--batch_plan_ties=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
```

Serve additions:

```text
--session_slots=8
--prefix_reuse=1
--prefill_order=0
--original_batch=0
```

Generate base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_order=1
--linear_profile=0
--pro_emulation=0
--card_order=0,1,3,4,2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--wide_rows=1024
--rows=8
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--draft=dspark
--draft_block=5
--draft_positions=5
--card_memory_kept_free_mib=0
--original_head_offload=2
--official_hc_rows=0
--official_reference=0
--context_tokens=65536
--pipeline_steps=1
--draft_policy=1
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--draft_learned_acceptance=0
--draft_session_acceptance=6
--batch_plan_ties=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
```

Retained raw PP5 banked head/session6. Historical 575 independent full-F32 head vectors and short logical-state scopes match native-PRO balanced, not strict original exactness. Banked+6 paired C1 versus PP5 session0 preserves all outputs and gains0.10/9.65/7.99percent structured/code/prose; five-bank captures78/42/42/42/42 reuse144 graphs, preparation0.380s versus1.554s in separate leases and factory heap5450664 versus6813888bytes by the old same-shape formula. Later same-binary head-to-head preserves all outputs but TP4_PRO at pipeline depth 2 with 1 serving slot (session0) is faster in every decode genre:284.74/203.40/148.02 versus250.51/193.00/131.28tok/s. Banked retains much lower TTFT but no axis now selects it. Raw recipe uses native PRO PP5 layout,8allocated slots/pipeline5 at65536context, DSpark5/COST1 and one active workload. Generate uses1slot/pipeline1 with no speed claim. C2 regresses; prefill, vision, full-context and strict exactness remain unqualified. Rebased integration requires its native merge gate; defaults stay0.

### original_pp_session6

Original PP5 balanced/code/prose balanced/decode plan with session acceptance6; eight allocated serving slots. Measured PP5 component candidate only; no active tuple is added and no TP4_PRO route or PP5 route at pipeline depth 8 is replaced.

GPU split: PP5. Pipeline depth: 5 (generate 1). Serving slots: 8.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_order=1
--linear_profile=0
--pro_emulation=0
--card_order=0,1,3,4,2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--wide_rows=1024
--rows=8
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--draft=dspark
--draft_block=5
--draft_positions=5
--card_memory_kept_free_mib=0
--original_head_offload=0
--pipeline_steps=5
--official_hc_rows=0
--official_reference=0
--context_tokens=65536
--draft_policy=1
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--draft_learned_acceptance=0
--draft_session_acceptance=6
--batch_plan_ties=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
```

Serve additions:

```text
--session_slots=8
--prefix_reuse=1
--prefill_order=0
--original_batch=0
```

Generate base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_order=1
--linear_profile=0
--pro_emulation=0
--card_order=0,1,3,4,2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--wide_rows=1024
--rows=8
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--draft=dspark
--draft_block=5
--draft_positions=5
--card_memory_kept_free_mib=0
--original_head_offload=0
--official_hc_rows=0
--official_reference=0
--context_tokens=65536
--pipeline_steps=1
--draft_policy=1
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--draft_learned_acceptance=0
--draft_session_acceptance=6
--batch_plan_ties=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
```

Paired Original PP5 confirmation: six arms off/6/10/10/6/off, C1/C4/C8, identical T0 outputs; seeded cold T1 off/6/6/off also identical. Acceptance6 code gains8.79/13.36/6.88%, prose6.94/7.83/7.73%; structured within spread. Acceptance10 code3.48/6.98/3.55%, prose3.73/4.40/4.93%. CodeC4 TTFTp90 off/6/10=139.8/166.8/143.4ms. Select6 for balanced/decode focus and10 for TTFT; this is a scoped tradeoff, not an absolute latency optimum. Measured at65536 context, eight allocated slots, native PRO, canonical PP5 layout, COST1/12700/2200/2700, DSpark5 and head0. Generate uses one slot/pipeline1 without a generate speed claim. T1 identity covers the observed seeds, not distributional or strict original equivalence. Vision and full-context trajectories remain held; no per-value575 recapture is claimed. Later same-binary resolver confirmation at C1/C4 preserves all outputs but excludes session6 from structured balanced/decode after a0.231 percent C1 loss beyond0.0071 percent repeat spread. Code/prose keep6 for decode gains; the balanced category retains6 by the qualified workload decision. ProseC4 TTFTp90 off/6/10=112.5/138.3/112.6ms: about26ms cost for6, so TTFT focus keeps10. Structured TTFT keeps10; its decode changes are within measured spread. These are per-category decisions, not a no-loss claim for every genre on session6. Session policies are route-local modifiers. These PP5 depth5 observations do not qualify them on TP4_PRO (pipeline depth 2, 1 serving slot) or PP5 (pipeline depth 8, 8 serving slots); the older faster measured routes and all prior holds remain. No Original TTFT tuple was selectable in the pre-modifier registry, so session10 remains candidate metadata until a scoped tuple is jointly admitted.

### original_pp_ttft10

Original PP5 TTFT resolver plan with session acceptance10; eight allocated serving slots, one or multiple active workloads. Measured PP5 component candidate only; no active tuple is added and no TP4_PRO route or PP5 route at pipeline depth 8 is replaced.

GPU split: PP5. Pipeline depth: 5 (generate 1). Serving slots: 8.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_order=1
--linear_profile=0
--pro_emulation=0
--card_order=0,1,3,4,2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--wide_rows=1024
--rows=8
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--draft=dspark
--draft_block=5
--draft_positions=5
--card_memory_kept_free_mib=0
--original_head_offload=0
--pipeline_steps=5
--official_hc_rows=0
--official_reference=0
--context_tokens=65536
--draft_policy=1
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--draft_learned_acceptance=0
--draft_session_acceptance=10
--batch_plan_ties=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
```

Serve additions:

```text
--session_slots=8
--prefix_reuse=1
--prefill_order=0
--original_batch=0
```

Generate base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_order=1
--linear_profile=0
--pro_emulation=0
--card_order=0,1,3,4,2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--wide_rows=1024
--rows=8
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--draft=dspark
--draft_block=5
--draft_positions=5
--card_memory_kept_free_mib=0
--original_head_offload=0
--official_hc_rows=0
--official_reference=0
--context_tokens=65536
--pipeline_steps=1
--draft_policy=1
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--draft_learned_acceptance=0
--draft_session_acceptance=10
--batch_plan_ties=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
```

Paired Original PP5 confirmation: six arms off/6/10/10/6/off, C1/C4/C8, identical T0 outputs; seeded cold T1 off/6/6/off also identical. Acceptance6 code gains8.79/13.36/6.88%, prose6.94/7.83/7.73%; structured within spread. Acceptance10 code3.48/6.98/3.55%, prose3.73/4.40/4.93%. CodeC4 TTFTp90 off/6/10=139.8/166.8/143.4ms. Select6 for balanced/decode focus and10 for TTFT; this is a scoped tradeoff, not an absolute latency optimum. Measured at65536 context, eight allocated slots, native PRO, canonical PP5 layout, COST1/12700/2200/2700, DSpark5 and head0. Generate uses one slot/pipeline1 without a generate speed claim. T1 identity covers the observed seeds, not distributional or strict original equivalence. Vision and full-context trajectories remain held; no per-value575 recapture is claimed. Later same-binary resolver confirmation at C1/C4 preserves all outputs but excludes session6 from structured balanced/decode after a0.231 percent C1 loss beyond0.0071 percent repeat spread. Code/prose keep6 for decode gains; the balanced category retains6 by the qualified workload decision. ProseC4 TTFTp90 off/6/10=112.5/138.3/112.6ms: about26ms cost for6, so TTFT focus keeps10. Structured TTFT keeps10; its decode changes are within measured spread. These are per-category decisions, not a no-loss claim for every genre on session6. Session policies are route-local modifiers. These PP5 depth5 observations do not qualify them on TP4_PRO (pipeline depth 2, 1 serving slot) or PP5 (pipeline depth 8, 8 serving slots); the older faster measured routes and all prior holds remain. No Original TTFT tuple was selectable in the pre-modifier registry, so session10 remains candidate metadata until a scoped tuple is jointly admitted.

### original_pp_structured0

Original PP5 structured balanced/decode plan with session acceptance0, the measured head0 control; eight allocated serving slots. Measured PP5 component candidate only; no active tuple is added and no TP4_PRO route or PP5 route at pipeline depth 8 is replaced.

GPU split: PP5. Pipeline depth: 5 (generate 1). Serving slots: 8.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_order=1
--linear_profile=0
--pro_emulation=0
--card_order=0,1,3,4,2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--wide_rows=1024
--rows=8
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--draft=dspark
--draft_block=5
--draft_positions=5
--card_memory_kept_free_mib=0
--original_head_offload=0
--pipeline_steps=5
--official_hc_rows=0
--official_reference=0
--context_tokens=65536
--draft_policy=1
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
```

Serve additions:

```text
--session_slots=8
--prefix_reuse=1
--prefill_order=0
--original_batch=0
```

Generate base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_order=1
--linear_profile=0
--pro_emulation=0
--card_order=0,1,3,4,2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--wide_rows=1024
--rows=8
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--draft=dspark
--draft_block=5
--draft_positions=5
--card_memory_kept_free_mib=0
--original_head_offload=0
--official_hc_rows=0
--official_reference=0
--context_tokens=65536
--pipeline_steps=1
--draft_policy=1
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
```

Same-binary six-arm session0/6/10 confirmation at C1/C4 preserved complete outputs in all arms. Session6 structured C1 loses0.231 percent beyond0.0071 percent repeat spread; structured balanced/decode therefore selects the measured session0 control. Session10 remains the TTFT plan. All other PP5 COST1/DSpark5 settings are unchanged. Generate retains one slot/pipeline1 without a speed claim. No strict exactness, new575-vector, vision or full-context qualification. Session policies are route-local modifiers. These PP5 depth5 observations do not qualify them on TP4_PRO (pipeline depth 2, 1 serving slot) or PP5 (pipeline depth 8, 8 serving slots); the older faster measured routes and all prior holds remain. No Original TTFT tuple was selectable in the pre-modifier registry, so session10 remains candidate metadata until a scoped tuple is jointly admitted.

### engram_disk_held

Experimental immutable Engram placement with resident prefixes, bounded block cache and serial/direct or prepared io_uring reads. No axis enables it before native qualification.

GPU split: default. Pipeline depth: default. Serving slots: default.

Numerical class: `same_bits`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
(none)
```

Serve additions:

```text
(none)
```

Generate base:

```text
(none)
```

CPU byte, corruption, replica-loss and concurrent-reader tests; random I/O microbenchmark only. No native serving gain claimed.

### exl3_exact_shaping

EXL3 exact mode (owner, 6 Nov 2026: "On EXL3, exact takes the same shaping and strictness but is not official-exact"): GPU split TP4_EXL3 on the four CMPs with exact numerics, the reference CMP order and the FP32 wire (fixed rank-order sums, no BF16 ring, no relaxed order), DSpark at eight rows, pipeline depth 1 and one session. The weights are quantized, so it is labelled not official-exact.

GPU split: TP4_EXL3. Pipeline depth: default. Serving slots: 1.

Numerical class: `reference_arithmetic`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_exl3
--numerics=exact
--tp_wire_bf16=0
--speculative=2
--rows=8
```

Serve additions:

```text
--session_slots=1
```

Generate base:

```text
--placement=tp4_exl3
--numerics=exact
--tp_wire_bf16=0
--speculative=2
--rows=8
```

The per-split q4 run of 8 Nov 2026 on arms on_a/on_d: `--placement=tp4_exl3 --speculative=2 --rows=8` at pipeline depth 1 and 1 serving slot, exact numerics and FP32 wire, 158.13/117.18/85.76 tok/s structured/code/prose C1, TTFT p50 26.0/35.9/35.4 ms, the pair self-consistent and outputs recorded. --numerics=exact, --tp_wire_bf16=0 and --session_slots=1 are the split's raw defaults, stated so exact never inherits relaxed arithmetic.

### thin_fixed_a4nx

TP4_A4NX (2 Dec 2026): THIN with fixed full draft depth five, one serving slot and 2048-row prefill. Canonical sharded THIN head and draft-head strategy. On the A4NX map, its own GPU split.

GPU split: TP4_A4NX. Pipeline depth: 2. Serving slots: 1.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_a4nx
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=2
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--card_memory_kept_free_mib=0
--draft_policy=0
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
--batch_core_once=2
```

Serve additions:

```text
--session_slots=1
--prefix_reuse=0
```

Generate base:

```text
--placement=tp4_a4nx
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=2
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--card_memory_kept_free_mib=0
--draft_policy=0
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
--batch_core_once=2
```

TP4_EXL3's thin_fixed on the A4NX map with I8X2 (1-2 Dec 2026): startup fit 4 sessions at 1M (the 2.9 bpw map 1); one 1M needle found, 1M prefill 3,881 tok/s, 1M decode 10.0 ms/token; 4x1M (thin) first turns 1,057 s, decode 100.8 tok/s in all, needles 4/4; Fraser C1 241.7, C4 214.0 tok/s at 1M; T=0 C1/C4 texts equal auto-BATCH's and explicit BATCH's 17/17. the A4NX map (codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw @ 2aaf191c; its descriptor's quality none) with I8X2 decode operands (--exl3_tc_form=1, the split's default), lossy against TP4_EXL3's 2.9 bpw map: golden 435 at R=6 on TP4 (1 Dec 2026, full reference): top-1 62,353/66,409 (93.89 %), NLL 0.169101, PPL 1.184240 (1.0996x of exact 1.076975), KL mean 0.09370, RMS logit delta 1.0268; 2.9 bpw: 96.20 %, PPL 1.0446x of exact; I8X2 against FP16 operands on release54 at R=6: NLL 0.159080 against 0.159054, top-1 94.31 % against 94.35 %.

### thin_fixed_fitq

TP4_FITQ (R&D, 5 Dec 2026): TP4_A4NX's route (THIN with fixed full draft depth five, one serving slot and 2048-row prefill) on a FITQ map, its own GPU split.

GPU split: TP4_FITQ. Pipeline depth: 2. Serving slots: 1.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_fitq
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8,6
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=2
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--card_memory_kept_free_mib=0
--draft_policy=0
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
--batch_core_once=2
```

Serve additions:

```text
--session_slots=1
--prefix_reuse=0
```

Generate base:

```text
--placement=tp4_fitq
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8,6
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=2
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--card_memory_kept_free_mib=0
--draft_policy=0
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
--batch_core_once=2
```

TP4_A4NX's route with --placement=tp4_fitq, measured on the FITQ map (the FITQ codebook's routed experts, weight format 7, from an in-tree FITQ 1.0 encode; its descriptor's quality none) at 5f18e709 (5 Dec 2026): at 65536 x 8 slots on thin steps (10 sessions fit thin; BATCH's set alone holds 7) donor C1 structured/code/prose 333.0/227.4/146.3 tok/s, C8 aggregate 328.8/216.4/147.7; Fraser C1 207.75 tok/s (TTFT 1521 ms), C4/C8 aggregate 180.8/181.2; at 5040026c (FITQ I8X2 decode at two blocks a multiprocessor: one layer's decode call at 8 rows 271/275/256 us at K2/K2.5/K3, was 295/307/282) C1 335.4/231.8/148.8, C8 aggregate 332.0/220.1/150.1, Fraser C1 213.1, C4/C8 aggregate 181.7/183.6; one session at 1M (with --tp_parallel_launch=1: step graphs full on cards 1 3): 1M prefill 3,353 tok/s, decode 10.4 ms/token, needle found, Fraser C1 220.4 tok/s. The same window's TP4_A4NX 2.2 bpw map on the same binary (BATCH 8 at 65536): C1 380.3/259.9/195.8, C8 aggregate 1005.8/679.4/607.5, Fraser C1 275.1 tok/s.

### batch_adaptive_a4nx

TP4_A4NX (2 Dec 2026): BATCH with the measured row/verifier menu and adaptive draft prices. On the A4NX map, its own GPU split.

GPU split: TP4_A4NX. Pipeline depth: 1. Serving slots: 8.

Numerical class: `same_bits`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_a4nx
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8,8,12,12,16,24,32,48
--batch_verifiers=1,2,2,4,4,4,8,8
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000
--draft_policy=2
--batch_core_once=2
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Serve additions:

```text
--session_slots=8
--prefill_first=1
--prefix_reuse=0
--prefill_decode_rows=1024
--prefill_decode_rounds=1
--prefill_decode_waiters=0
--prefill_order=3
```

Generate base:

```text
--placement=tp4_a4nx
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8
--batch_verifiers=1
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500
--draft_policy=2
--batch_core_once=2
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

TP4_EXL3's batch_adaptive on the A4NX map with I8X2 (1-2 Dec 2026): at 64K x 8 C1 code/structured/prose 272.6/372.2/196.3 tok/s, C8 aggregate 741.7/990.5/593.2, cold nine 3,401 tok/s; at 4x1M (the concurrency=balanced default reruns with this set) decode 245.6 tok/s in all against thin's 100.8, Fraser C4 354.7 against 214.0, C1 263.0 against 241.7, needles 4/4, step graphs 240 MiB a card; T=0 texts equal thin's 17/17. the A4NX map (codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw @ 2aaf191c; its descriptor's quality none) with I8X2 decode operands (--exl3_tc_form=1, the split's default), lossy against TP4_EXL3's 2.9 bpw map: golden 435 at R=6 on TP4 (1 Dec 2026, full reference): top-1 62,353/66,409 (93.89 %), NLL 0.169101, PPL 1.184240 (1.0996x of exact 1.076975), KL mean 0.09370, RMS logit delta 1.0268; 2.9 bpw: 96.20 %, PPL 1.0446x of exact; I8X2 against FP16 operands on release54 at R=6: NLL 0.159080 against 0.159054, top-1 94.31 % against 94.35 %.

### batch_adaptive_fitq

TP4_FITQ (R&D, 5 Dec 2026): TP4_A4NX's route (BATCH with the measured row/verifier menu and adaptive draft prices) on a FITQ map, its own GPU split.

GPU split: TP4_FITQ. Pipeline depth: 1. Serving slots: 8.

Numerical class: `same_bits`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_fitq
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--exl3_expert_rotation=3
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8,8,12,12,16,24,32,48
--batch_verifiers=1,2,2,4,4,4,8,8
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000
--draft_policy=2
--batch_core_once=2
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Serve additions:

```text
--session_slots=8
--prefill_first=1
--prefix_reuse=0
--prefill_decode_rows=1024
--prefill_decode_rounds=1
--prefill_decode_waiters=0
--prefill_order=3
```

Generate base:

```text
--placement=tp4_fitq
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--exl3_expert_rotation=3
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8
--batch_verifiers=1
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500
--draft_policy=2
--batch_core_once=2
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

TP4_A4NX's route with --placement=tp4_fitq, measured on the FITQ map (the FITQ codebook's routed experts, weight format 7, from an in-tree FITQ 1.0 encode; its descriptor's quality none) at 5f18e709 (5 Dec 2026): at 65536 it holds 7 sessions (at 8 cards 1 3 are 220 MiB short while cards 0 2 keep about 10 GB: the host fit). 7 slots: donor C1 structured/code/prose 335.9/238.9/165.6 tok/s, C8 (8 streams on 7 slots) aggregate 696.5/476.5/400.0; Fraser C1 233.6 tok/s, C4/C8 aggregate 304.1/320.8. With --tp_draft_shards=0 (the draft whole on card 0, no layer drafting) it holds 8, at 2048 wide rows: C1 325.4/232.9/159.2, C8 aggregate 861.6/552.3/428.1; Fraser C1 222.65, C4/C8 aggregate 287.9/344.0. Those two knobs are the set's fallback knobs since 30706a7e: the concurrency=balanced default at 8 explicit sessions reruns with them (oracle: the set 7, 2 at 2048 wide rows; the fallback 8, 8 at 2048) and serves BATCH 8 at 2048 wide rows: C1 327.0/236.0/160.9, C8 aggregate 848.4/546.6/426.7; Fraser C1 216.9, C4/C8 aggregate 286.1/344.0. The same window's TP4_A4NX 2.2 bpw map (8 sessions): C1 380.3/259.9/195.8, C8 aggregate 1005.8/679.4/607.5, Fraser C1 275.1, C4/C8 368.8/444.1. Since 7 Dec 2026 the fallback knob is --tp_draft_layers=0 alone (cli_run.c batch_auto_after_fit): the draft stays sharded, the result card shares the batched draft's final rows and every rank verifies and cuts them itself. LDLQ-encoded FITQ map, 8 sessions at 65536, 1024 wide rows, Fraser T=0 (7 Dec 2026), against the old fallback: C1 271.2 tok/s at 16.53 ms a step (259.8, 17.25), C4 aggregate 457.2 at 38.32 (443.7, 39.21), C8 aggregate 557.1 at 61.12 ms and 4.458 tokens a step (550.0, 61.80, 4.417); every text_sha256 equal (C1, C4, C8 and mixed-length C8), golden 54 at R=6 bit-equal; free MiB of ranks 0-3 2351/415/11289/415 (1399/569/11443/569); neither holds 8 at 2048 wide rows on that map (3).

### original_pp_depth8_a4nx

PP5_A4NX (owner, 2 Dec 2026): PP5's pipeline at measured depth8 over its hybrid map, the CMPs' layers A4NX on the tensor cores at the full intermediate, the PRO's original. Its own GPU split.

GPU split: PP5_A4NX. Pipeline depth: 8 (generate 2). Serving slots: 8.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=pp5_a4nx
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--card_order=0,1,3,4,2
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_policy=0
--card_memory_kept_free_mib=0
--pipeline_steps=8
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--official_hc_rows=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
```

Serve additions:

```text
--session_slots=8
--prefix_reuse=0
--prefill_order=0
--original_batch=0
```

Generate base:

```text
--placement=pp5_a4nx
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--card_order=0,1,3,4,2
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_policy=0
--card_memory_kept_free_mib=0
--pipeline_steps=2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--official_hc_rows=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
```

PP5's original_pp_depth8 route on the PP5_A4NX hybrid map (v010-pp5a4nx, 2 Dec 2026): not yet measured on this split; PP5's evidence holds for its schedule only. the PP5_A4NX hybrid map (the CMPs' layers' routed experts from codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw @ 2aaf191c, the PRO's layers 29..39 in the original format; its descriptor's quality none) with I8X2 decode operands (--exl3_tc_form=1, the split's default), the PRO, attention and shared experts PP5's own arithmetic; lossy against PP5 on A4NX layers: the A4NX map on TP4 (v010-a4nx P4, golden 435 at R=6, full reference): top-1 93.89 %, PPL 1.0996x of exact; PP5_A4NX's own golden capture is pending (v010-pp5a4nx).

## Cross-axis rules

Five kinds of rule join the sets of one row; each is declared in axes.json and applied by the
generator or, for the slot count, by startup. A cap clamps a knob that one source sets above another
source's bound; a floor raises a knob below what another source's setting needs; a set may apply only
with values of another axis, and is left out elsewhere, never refused; a concurrency set may apply on
serve only at one final `--session_slots` count, and elsewhere the row runs its concurrency=balanced row;
a recipe may yield one of its knobs to the axis that owns it, so the recipe's measured value runs
wherever that axis's set of the row gives none. Startup prints each applied cap or floor after its key
on the `axes from` line. A bound reads its bounding knob after that knob's own bounds, one level (the
generator refuses a longer chain), and a knob several bounds name takes the first, in declared order,
that changes it.

Caps and floors:

- cap: `--rows` bounds `--draft_block`, `--draft_positions`: --rows caps the proposals verified per round at rows - 1 (cli_run.c). A draft block or depth that another source of the row sets above that cap is clamped to it: the extra block positions cost time and verify nothing (r5c on TP4_PRO: depth 7 on rows 6 with arm 1 lost 10.2 % to r5s, rows 6 with arm 1 at depth 5, 232.3 -> 208.5 tok/s code C1). Bounds act on the final values, explicit ones included, and change only inserted knobs: an explicit --rows=6 keeps the clamp, --rows=8 lifts it; an explicit bounded knob is never altered and is validated as usual. A cap never lowers a knob below the least its parser takes (--draft_block 5, --draft_positions 1), also where the final speculation is off and the clamped draft knobs are inert, noted inactive (a raw --rows=1 --speculative=0 parses).
- floor: `--tp_draft_shards`=`1` (under `--batch_draft_rows`) raises `--tp_draft_layers`: Sharded BATCH draft rows keep their draft layers where those are inserted (without layers, since 7 Dec 2026, the result card shares the batched draft's final rows and every rank verifies and cuts them itself: TP4_FITQ's fallback knob --tp_draft_layers=0, a given word). Where the final --tp_draft_shards=1 and --batch_draft_rows are composed or given (TP4_EXL3 concurrency=multiple), an inserted --tp_draft_layers is raised to 1, the value every BATCH tuple ran with before the per-split tables. Bounds act on the final values: an explicit --tp_draft_shards=1 keeps the raise, --tp_draft_shards=0 or --batch_draft_rows=0 removes it; an explicit --tp_draft_layers is never altered and is validated as usual.
- cap: `--tp_head_shards` bounds `--tp_draft_shards`: The draft's shards need the target head's (ds41f_options.c: --tp_draft_shards needs --tp_head_shards=1). TP4_EXL3's base inserts --tp_head_shards=1 and --tp_draft_shards=1, and an explicit knob replaces only its own key, so before this cap an explicit --tp_head_shards=0 left the inserted draft shards at 1 and the parser refused the command: where the final --tp_head_shards is 0, an inserted --tp_draft_shards is lowered to 0, and the explicit knob wins alone. An explicit --tp_draft_shards is never altered and is validated as usual.
- cap: `--tp_draft_shards` bounds `--tp_draft_layers`: This cap mirrors the draft-shards part of the parser's layers rule (ds41f_options.c: --tp_draft_layers needs TP4_EXL3 with the BF16 wire and --tp_draft_shards=1, on BATCH also --batch_draft_rows=1 and --batch_wide_head=1): where the final --tp_draft_shards is 0, given or lowered by the head-shards cap, an inserted --tp_draft_layers (focus=decode's, or the BATCH rows' raised one) is lowered to 0. No bound follows the rule's other parts, so an explicit --tp_wire_bf16=0 or, on BATCH, --batch_draft_rows=0 under focus=decode's layers, or --batch_wide_head=0 under any BATCH row's, is still refused. A bound reads its bounding knob after that knob's own bounds, one level (the generator refuses a longer chain), and a knob several bounds name takes the first, in declared order, that changes it, so the floor above no longer raises the layers once the head-shards cap has lowered the draft shards. An explicit --tp_draft_layers is never altered and is validated as usual.
- cap: `--wide_rows` bounds `--prefill_decode_rows`: --wide_rows caps --prefill_decode_rows (cli_options.c: a capped chunk is whole full-cone granules up to the wide rows). TP4_FITQ's focus=decode inserts --prefill_decode_rows=2048 for its thin route's 2,048 wide rows; where the final --wide_rows is lower (BATCH's 1,024 under concurrency=multiple, an explicit --wide_rows=1024, or the 1M fit ladder's --wide_rows=1024 rung, which reruns the command with it) the inserted cap follows it, still equal to the wide rows, so it never binds and the prompts keep their bits, where the parser would otherwise refuse the command. Bounds act on the final values, explicit ones included, and change only inserted knobs: an explicit --prefill_decode_rows is never altered and is validated as usual. A cap never lowers a knob below the least its parser takes (0: no cap, the old schedule, where --wide_rows is 0).

Sets that apply only with values of another axis:

- TP4_EXL3 category=prose: only with concurrency=multiple
- TP4_EXL3 category=structured: only with concurrency=multiple
- TP4_A4NX category=prose: only with concurrency=multiple
- TP4_A4NX category=structured: only with concurrency=multiple
- TP4_FITQ category=prose: only with concurrency=multiple
- TP4_FITQ category=structured: only with concurrency=multiple
- TP4_FITQ exactness=fast: only with category=code

Sets that apply on serve only up to one serving slot count (`--session_slots=max`, the default, is
the fit's count up to it; above it the row runs its concurrency=balanced row, and startup says how
many sessions fit). A concurrency=balanced serve of that split takes the set where it holds its floor
(cli_fit.c batch_least_over_thin), then serves as many as the set fits (cli_run.c
batch_auto_after_fit):

- TP4_EXL3 concurrency=multiple: up to `--session_slots=32`
- TP4_A4NX concurrency=multiple: up to `--session_slots=8`; where the set holds fewer than its floor, its fit with `--tp_draft_layers=0` (rows where no other value gives those knobs)
- TP4_FITQ concurrency=multiple: up to `--session_slots=32`; where the set holds fewer than its floor, its fit with `--tp_draft_layers=0` (rows where no other value gives those knobs)

Recipe knobs yielded to the axis that owns them:

- PP5 concurrency=multiple (`original_pp_depth8`): `--layout`
- TP4_FITQ concurrency=multiple (`batch_adaptive_fitq`): `--prefill_decode_rows`, `--prefill_decode_rounds`
- PP5_A4NX concurrency=multiple (`original_pp_depth8_a4nx`): `--draft_block`, `--draft_positions`, `--draft_policy`, `--draft_session_acceptance`, `--layout`

Rows with an applied cap or floor: 92.
- TP4_PRO code/balanced/single/decode: --draft_block 7 -> 5 (bounded by --rows=6 from focus=decode); --draft_positions 7 -> 5 (bounded by --rows=6 from focus=decode)
- TP4_PRO code/balanced/balanced/decode: --draft_block 7 -> 5 (bounded by --rows=6 from focus=decode); --draft_positions 7 -> 5 (bounded by --rows=6 from focus=decode)
- TP4_PRO code/fast/single/decode: --draft_block 7 -> 5 (bounded by --rows=6 from focus=decode); --draft_positions 7 -> 5 (bounded by --rows=6 from focus=decode)
- TP4_PRO code/fast/balanced/decode: --draft_block 7 -> 5 (bounded by --rows=6 from focus=decode); --draft_positions 7 -> 5 (bounded by --rows=6 from focus=decode)
- TP4_EXL3 code/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 code/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 code/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 code/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 code/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 code/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 prose/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 prose/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 prose/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 prose/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 prose/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 prose/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 structured/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 structured/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 structured/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 structured/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 structured/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 structured/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 balanced/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 balanced/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 balanced/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 balanced/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 balanced/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 balanced/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX code/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX code/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX code/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX code/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX code/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX code/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX prose/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX prose/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX prose/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX prose/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX prose/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX prose/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX structured/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX structured/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX structured/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX structured/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX structured/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX structured/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX balanced/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX balanced/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX balanced/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX balanced/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX balanced/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX balanced/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ code/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ code/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ code/balanced/multiple/decode: --prefill_decode_rows 2048 -> 1024 (bounded by --wide_rows=1024 from concurrency=multiple)
- TP4_FITQ code/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ code/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ code/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ code/fast/multiple/decode: --prefill_decode_rows 2048 -> 1024 (bounded by --wide_rows=1024 from concurrency=multiple)
- TP4_FITQ code/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ prose/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ prose/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ prose/balanced/multiple/decode: --prefill_decode_rows 2048 -> 1024 (bounded by --wide_rows=1024 from concurrency=multiple)
- TP4_FITQ prose/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ prose/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ prose/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ prose/fast/multiple/decode: --prefill_decode_rows 2048 -> 1024 (bounded by --wide_rows=1024 from concurrency=multiple)
- TP4_FITQ prose/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ structured/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ structured/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ structured/balanced/multiple/decode: --prefill_decode_rows 2048 -> 1024 (bounded by --wide_rows=1024 from concurrency=multiple)
- TP4_FITQ structured/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ structured/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ structured/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ structured/fast/multiple/decode: --prefill_decode_rows 2048 -> 1024 (bounded by --wide_rows=1024 from concurrency=multiple)
- TP4_FITQ structured/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ balanced/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ balanced/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ balanced/balanced/multiple/decode: --prefill_decode_rows 2048 -> 1024 (bounded by --wide_rows=1024 from concurrency=multiple)
- TP4_FITQ balanced/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ balanced/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ balanced/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ balanced/fast/multiple/decode: --prefill_decode_rows 2048 -> 1024 (bounded by --wide_rows=1024 from concurrency=multiple)
- TP4_FITQ balanced/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- PP5_A4NX code/balanced/single/balanced: --draft_block 7 -> 5 (bounded by --rows=6 from concurrency=single); --draft_positions 7 -> 5 (bounded by --rows=6 from concurrency=single)
- PP5_A4NX code/balanced/single/ttft: --draft_block 7 -> 5 (bounded by --rows=6 from concurrency=single); --draft_positions 7 -> 5 (bounded by --rows=6 from concurrency=single)
- PP5_A4NX code/balanced/single/decode: --draft_block 7 -> 5 (bounded by --rows=6 from concurrency=single); --draft_positions 7 -> 5 (bounded by --rows=6 from concurrency=single)
- PP5_A4NX code/balanced/single/prefill: --draft_block 7 -> 5 (bounded by --rows=6 from concurrency=single); --draft_positions 7 -> 5 (bounded by --rows=6 from concurrency=single)
- PP5_A4NX code/fast/single/balanced: --draft_block 7 -> 5 (bounded by --rows=6 from concurrency=single); --draft_positions 7 -> 5 (bounded by --rows=6 from concurrency=single)
- PP5_A4NX code/fast/single/ttft: --draft_block 7 -> 5 (bounded by --rows=6 from concurrency=single); --draft_positions 7 -> 5 (bounded by --rows=6 from concurrency=single)
- PP5_A4NX code/fast/single/decode: --draft_block 7 -> 5 (bounded by --rows=6 from concurrency=single); --draft_positions 7 -> 5 (bounded by --rows=6 from concurrency=single)
- PP5_A4NX code/fast/single/prefill: --draft_block 7 -> 5 (bounded by --rows=6 from concurrency=single); --draft_positions 7 -> 5 (bounded by --rows=6 from concurrency=single)

## Inactive draft knobs

Each axis value's set is inserted on every row of its split. A set of draft knobs acts only with speculation: its `axes from` line carries
`(inactive: no device draft on this route)`, which startup prints only where the final speculation is off (a route without the device draft, or an explicit `--speculative=0`). Every base runs the device draft, so the rows below are those whose composition has none.

Rows with inactive draft knobs: none.

## Quality budget

Proposed conservative incremental screen, not an established quality guarantee or an owner-selected default. No lossy candidate has passed; additional lossy fast routes remain held.

Budget admitted: `false`.
Required strata: code/short, code/long, prose/short, prose/long, structured/short, structured/long.

A lossy strategy needs a paired, held-out receipt per knob and stratum. Every receipt records
source hashes, metric and agreement denominators, raw and centered errors, uncertainty and
a whole-workload rate gain. Synthetic receipts cannot enter generated runtime data.

- Paired token-weighted KL and worst-row KL against current balanced arithmetic.
- Full-logit deviation with input, call shape and rounding scope recorded.
- Held-out teacher-forced PPL/NLL fixture and its token denominator.
- T=0 selected-token and full-output agreement rate, including native counts and finish.
- Reference-tier comparison where an applicable R target exists.
- Whole-workload speed benefit under the same request/capacity/runtime conditions.
- Apply every limit separately to code/prose/structured and context strata; predeclare held-out inputs and unique-request/token denominators.
- Report raw and row-offset-removed logit errors, tail/worst strata and uncertainty; no corpus-PPL claim from an eight-token smoke probe.
- Reject a candidate exceeding any limit from every axis tuple; raw low-level use remains outside the qualified table.

Proposed limits:

```json
{
  "mean_KL_nats_max": 0.001,
  "p99_KL_nats_max": 0.01,
  "PPL_ratio_vs_balanced_max": 1.01,
  "row_offset_removed_logit_RMS_max": 0.02,
  "row_offset_removed_logit_absolute_max": 0.1,
  "teacher_forced_top1_agreement_min": 0.999,
  "complete_T0_response_agreement_min": 0.99,
  "pinned_reference_tool_schema_cases_agreement_min": 1.0
}
```

## Performance envelope

Proposed 10% performance envelope for paired qualification. The all-balanced2048 EXL3 candidate failed server memory admission and is held. A replacement must pass its own paired gates before becoming a recommendation; no CLI axis default is selected.

```json
{
  "mixed_C1_rate_vs_best_THIN_min": 0.9,
  "mixed_C2_C4_C8_rate_vs_best_BATCH_min": 0.9,
  "code_balanced_non_code_rate_vs_own_best_min": 0.9,
  "Fraser_median_TTFT_delta_vs_default_ms_max": 0,
  "Fraser_worst_TTFT_delta_vs_default_ms_max": 0,
  "long_prefill_decode_pause_delta_vs_default_s_max": 0
}
```

Apply the mixed floor separately at C1/C2/C4/C8 and the non-code floor separately to prose and structured at each code-balanced cell. Use paired default/candidate controls with the same binary, client, prompts and capacity; record cold/warm scope, input identities, repetitions and uncertainty. Fraser median/worst TTFT and the long-prefill decode pause must be no worse than the default. A failed envelope restores a nonempty candidate hold without changing the limits.

S04 gxf11 fixed-depth versus gxf12 session-adaptive measurements give prose C4 290.6 versus 377.5 tok/s (23.0% lower) and C8 381.8 versus 488.8 (21.9% lower), rejecting that fixed-depth multiple-user compromise at 10%. C1 prose 163.6 versus 167.8 is 2.5% lower and fits the proposed margin. Those C1 points are BATCH measurements, not proof against best THIN. The new current-math candidate must prove the actual mixed C1/C2-C8 envelope, memory, identity and latency objectives.

A qualification-candidate rule names every axis value explicitly and can bypass only the
concurrency-compromise hold. It cannot bypass tier, original-weight, vision or numerical
gates. A failed envelope returns the rule to a nonempty hold; the margin is not relaxed.

## Complete tuple map

The map contains 1080 rows: 6 GPU splits by 180 full tuples. Each cell names the axis values whose sets it inserts (raw: none). A held row inserts nothing.

| Category | Exactness | Concurrency | Focus | PP5 | TP4_PRO | TP4_EXL3 | TP4_A4NX | TP4_FITQ | PP5_A4NX | Seven-bucket targets |
| --- | --- | --- | --- | --- | --- | --- | --- |
| code | exact | single | balanced | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, decode_accuracy |
| code | exact | single | ttft | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, prefill_accuracy |
| code | exact | single | decode | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, decode_accuracy |
| code | exact | single | prefill | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, prefill_accuracy |
| code | exact | multiple | balanced | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| code | exact | multiple | ttft | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| code | exact | multiple | decode | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| code | exact | multiple | prefill | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| code | exact | balanced | balanced | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| code | exact | balanced | ttft | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| code | exact | balanced | decode | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| code | exact | balanced | prefill | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| code | balanced | single | balanced | category=code+concurrency=single; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+concurrency=single; draft_only | decode_accuracy, decode_fast |
| code | balanced | single | ttft | category=code+concurrency=single+focus=ttft; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+concurrency=single; draft_only | prefill_accuracy, prefill_fast |
| code | balanced | single | decode | category=code+concurrency=single+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+concurrency=single+focus=decode; draft_only | decode_accuracy, decode_fast |
| code | balanced | single | prefill | category=code+concurrency=single+focus=prefill; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+concurrency=single+focus=prefill; draft_only | prefill_accuracy, prefill_fast |
| code | balanced | multiple | balanced | category=code+concurrency=multiple; draft_only | held concurrency=multiple | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | throughput_accuracy, throughput_fast |
| code | balanced | multiple | ttft | category=code+concurrency=multiple+focus=ttft; draft_only | held concurrency=multiple | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| code | balanced | multiple | decode | category=code+concurrency=multiple+focus=decode; draft_only | held concurrency=multiple | category=code+concurrency=multiple+focus=decode; draft_only | category=code+concurrency=multiple+focus=decode; draft_only | category=code+concurrency=multiple+focus=decode; draft_only | category=code+concurrency=multiple+focus=decode; draft_only | throughput_accuracy, throughput_fast |
| code | balanced | multiple | prefill | category=code+concurrency=multiple+focus=prefill; draft_only | held concurrency=multiple | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple+focus=prefill; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| code | balanced | balanced | balanced | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | throughput_accuracy, throughput_fast |
| code | balanced | balanced | ttft | category=code+focus=ttft; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| code | balanced | balanced | decode | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | throughput_accuracy, throughput_fast |
| code | balanced | balanced | prefill | category=code+focus=prefill; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+focus=prefill; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| code | fast | single | balanced | category=code+exactness=fast+concurrency=single; lossy | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+exactness=fast; lossy | category=code+concurrency=single; draft_only | decode_fast |
| code | fast | single | ttft | category=code+exactness=fast+concurrency=single+focus=ttft; lossy | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+exactness=fast; lossy | category=code+concurrency=single; draft_only | prefill_fast |
| code | fast | single | decode | category=code+exactness=fast+concurrency=single+focus=decode; lossy | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+exactness=fast+focus=decode; lossy | category=code+concurrency=single+focus=decode; draft_only | decode_fast |
| code | fast | single | prefill | category=code+exactness=fast+concurrency=single+focus=prefill; lossy | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+exactness=fast; lossy | category=code+concurrency=single+focus=prefill; draft_only | prefill_fast |
| code | fast | multiple | balanced | category=code+exactness=fast+concurrency=multiple; lossy | held concurrency=multiple | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | category=code+exactness=fast+concurrency=multiple; lossy | category=code+concurrency=multiple; draft_only | throughput_fast |
| code | fast | multiple | ttft | category=code+exactness=fast+concurrency=multiple+focus=ttft; lossy | held concurrency=multiple | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | category=code+exactness=fast+concurrency=multiple; lossy | category=code+concurrency=multiple; draft_only | throughput_fast, prefill_fast |
| code | fast | multiple | decode | category=code+exactness=fast+concurrency=multiple+focus=decode; lossy | held concurrency=multiple | category=code+concurrency=multiple+focus=decode; draft_only | category=code+concurrency=multiple+focus=decode; draft_only | category=code+exactness=fast+concurrency=multiple+focus=decode; lossy | category=code+concurrency=multiple+focus=decode; draft_only | throughput_fast |
| code | fast | multiple | prefill | category=code+exactness=fast+concurrency=multiple+focus=prefill; lossy | held concurrency=multiple | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | category=code+exactness=fast+concurrency=multiple; lossy | category=code+concurrency=multiple+focus=prefill; draft_only | throughput_fast, prefill_fast |
| code | fast | balanced | balanced | category=code+exactness=fast; lossy | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+exactness=fast; lossy | category=code; draft_only | throughput_fast |
| code | fast | balanced | ttft | category=code+exactness=fast+focus=ttft; lossy | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+exactness=fast; lossy | category=code; draft_only | throughput_fast, prefill_fast |
| code | fast | balanced | decode | category=code+exactness=fast+focus=decode; lossy | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+exactness=fast+focus=decode; lossy | category=code+focus=decode; draft_only | throughput_fast |
| code | fast | balanced | prefill | category=code+exactness=fast+focus=prefill; lossy | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+exactness=fast; lossy | category=code+focus=prefill; draft_only | throughput_fast, prefill_fast |
| prose | exact | single | balanced | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, decode_accuracy |
| prose | exact | single | ttft | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, prefill_accuracy |
| prose | exact | single | decode | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, decode_accuracy |
| prose | exact | single | prefill | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, prefill_accuracy |
| prose | exact | multiple | balanced | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| prose | exact | multiple | ttft | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| prose | exact | multiple | decode | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| prose | exact | multiple | prefill | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| prose | exact | balanced | balanced | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| prose | exact | balanced | ttft | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| prose | exact | balanced | decode | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| prose | exact | balanced | prefill | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| prose | balanced | single | balanced | concurrency=single; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | decode_accuracy, decode_fast |
| prose | balanced | single | ttft | concurrency=single+focus=ttft; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | prefill_accuracy, prefill_fast |
| prose | balanced | single | decode | concurrency=single+focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | concurrency=single+focus=decode; draft_only | decode_accuracy, decode_fast |
| prose | balanced | single | prefill | concurrency=single+focus=prefill; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single+focus=prefill; draft_only | prefill_accuracy, prefill_fast |
| prose | balanced | multiple | balanced | concurrency=multiple; draft_only | held concurrency=multiple | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_accuracy, throughput_fast |
| prose | balanced | multiple | ttft | concurrency=multiple+focus=ttft; draft_only | held concurrency=multiple | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| prose | balanced | multiple | decode | concurrency=multiple+focus=decode; draft_only | held concurrency=multiple | category=prose+concurrency=multiple+focus=decode; draft_only | category=prose+concurrency=multiple+focus=decode; draft_only | category=prose+concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | throughput_accuracy, throughput_fast |
| prose | balanced | multiple | prefill | concurrency=multiple+focus=prefill; draft_only | held concurrency=multiple | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | concurrency=multiple+focus=prefill; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| prose | balanced | balanced | balanced | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_accuracy, throughput_fast |
| prose | balanced | balanced | ttft | focus=ttft; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| prose | balanced | balanced | decode | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | throughput_accuracy, throughput_fast |
| prose | balanced | balanced | prefill | focus=prefill; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | focus=prefill; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| prose | fast | single | balanced | exactness=fast+concurrency=single; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | decode_fast |
| prose | fast | single | ttft | exactness=fast+concurrency=single+focus=ttft; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | prefill_fast |
| prose | fast | single | decode | exactness=fast+concurrency=single+focus=decode; lossy | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | concurrency=single+focus=decode; draft_only | decode_fast |
| prose | fast | single | prefill | exactness=fast+concurrency=single+focus=prefill; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single+focus=prefill; draft_only | prefill_fast |
| prose | fast | multiple | balanced | exactness=fast+concurrency=multiple; lossy | held concurrency=multiple | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_fast |
| prose | fast | multiple | ttft | exactness=fast+concurrency=multiple+focus=ttft; lossy | held concurrency=multiple | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_fast, prefill_fast |
| prose | fast | multiple | decode | exactness=fast+concurrency=multiple+focus=decode; lossy | held concurrency=multiple | category=prose+concurrency=multiple+focus=decode; draft_only | category=prose+concurrency=multiple+focus=decode; draft_only | category=prose+concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | throughput_fast |
| prose | fast | multiple | prefill | exactness=fast+concurrency=multiple+focus=prefill; lossy | held concurrency=multiple | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | concurrency=multiple+focus=prefill; draft_only | throughput_fast, prefill_fast |
| prose | fast | balanced | balanced | exactness=fast; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_fast |
| prose | fast | balanced | ttft | exactness=fast+focus=ttft; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_fast, prefill_fast |
| prose | fast | balanced | decode | exactness=fast+focus=decode; lossy | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | throughput_fast |
| prose | fast | balanced | prefill | exactness=fast+focus=prefill; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | focus=prefill; draft_only | throughput_fast, prefill_fast |
| structured | exact | single | balanced | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, decode_accuracy |
| structured | exact | single | ttft | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, prefill_accuracy |
| structured | exact | single | decode | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, decode_accuracy |
| structured | exact | single | prefill | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, prefill_accuracy |
| structured | exact | multiple | balanced | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| structured | exact | multiple | ttft | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| structured | exact | multiple | decode | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| structured | exact | multiple | prefill | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| structured | exact | balanced | balanced | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| structured | exact | balanced | ttft | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| structured | exact | balanced | decode | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| structured | exact | balanced | prefill | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| structured | balanced | single | balanced | concurrency=single; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | decode_accuracy, decode_fast |
| structured | balanced | single | ttft | concurrency=single+focus=ttft; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | prefill_accuracy, prefill_fast |
| structured | balanced | single | decode | concurrency=single+focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | concurrency=single+focus=decode; draft_only | decode_accuracy, decode_fast |
| structured | balanced | single | prefill | concurrency=single+focus=prefill; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single+focus=prefill; draft_only | prefill_accuracy, prefill_fast |
| structured | balanced | multiple | balanced | concurrency=multiple; draft_only | held concurrency=multiple | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_accuracy, throughput_fast |
| structured | balanced | multiple | ttft | concurrency=multiple+focus=ttft; draft_only | held concurrency=multiple | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| structured | balanced | multiple | decode | concurrency=multiple+focus=decode; draft_only | held concurrency=multiple | category=structured+concurrency=multiple+focus=decode; draft_only | category=structured+concurrency=multiple+focus=decode; draft_only | category=structured+concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | throughput_accuracy, throughput_fast |
| structured | balanced | multiple | prefill | concurrency=multiple+focus=prefill; draft_only | held concurrency=multiple | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | concurrency=multiple+focus=prefill; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| structured | balanced | balanced | balanced | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_accuracy, throughput_fast |
| structured | balanced | balanced | ttft | focus=ttft; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| structured | balanced | balanced | decode | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | throughput_accuracy, throughput_fast |
| structured | balanced | balanced | prefill | focus=prefill; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | focus=prefill; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| structured | fast | single | balanced | exactness=fast+concurrency=single; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | decode_fast |
| structured | fast | single | ttft | exactness=fast+concurrency=single+focus=ttft; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | prefill_fast |
| structured | fast | single | decode | exactness=fast+concurrency=single+focus=decode; lossy | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | concurrency=single+focus=decode; draft_only | decode_fast |
| structured | fast | single | prefill | exactness=fast+concurrency=single+focus=prefill; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single+focus=prefill; draft_only | prefill_fast |
| structured | fast | multiple | balanced | exactness=fast+concurrency=multiple; lossy | held concurrency=multiple | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_fast |
| structured | fast | multiple | ttft | exactness=fast+concurrency=multiple+focus=ttft; lossy | held concurrency=multiple | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_fast, prefill_fast |
| structured | fast | multiple | decode | exactness=fast+concurrency=multiple+focus=decode; lossy | held concurrency=multiple | category=structured+concurrency=multiple+focus=decode; draft_only | category=structured+concurrency=multiple+focus=decode; draft_only | category=structured+concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | throughput_fast |
| structured | fast | multiple | prefill | exactness=fast+concurrency=multiple+focus=prefill; lossy | held concurrency=multiple | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | concurrency=multiple+focus=prefill; draft_only | throughput_fast, prefill_fast |
| structured | fast | balanced | balanced | exactness=fast; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_fast |
| structured | fast | balanced | ttft | exactness=fast+focus=ttft; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_fast, prefill_fast |
| structured | fast | balanced | decode | exactness=fast+focus=decode; lossy | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | throughput_fast |
| structured | fast | balanced | prefill | exactness=fast+focus=prefill; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | focus=prefill; draft_only | throughput_fast, prefill_fast |
| vision | exact | single | balanced | held vision | held vision | held vision | held vision | held vision | held vision | exact, decode_accuracy |
| vision | exact | single | ttft | held vision | held vision | held vision | held vision | held vision | held vision | exact, prefill_accuracy |
| vision | exact | single | decode | held vision | held vision | held vision | held vision | held vision | held vision | exact, decode_accuracy |
| vision | exact | single | prefill | held vision | held vision | held vision | held vision | held vision | held vision | exact, prefill_accuracy |
| vision | exact | multiple | balanced | held vision | held vision | held vision | held vision | held vision | held vision | exact, throughput_accuracy |
| vision | exact | multiple | ttft | held vision | held vision | held vision | held vision | held vision | held vision | exact, throughput_accuracy, prefill_accuracy |
| vision | exact | multiple | decode | held vision | held vision | held vision | held vision | held vision | held vision | exact, throughput_accuracy |
| vision | exact | multiple | prefill | held vision | held vision | held vision | held vision | held vision | held vision | exact, throughput_accuracy, prefill_accuracy |
| vision | exact | balanced | balanced | held vision | held vision | held vision | held vision | held vision | held vision | exact, throughput_accuracy |
| vision | exact | balanced | ttft | held vision | held vision | held vision | held vision | held vision | held vision | exact, throughput_accuracy, prefill_accuracy |
| vision | exact | balanced | decode | held vision | held vision | held vision | held vision | held vision | held vision | exact, throughput_accuracy |
| vision | exact | balanced | prefill | held vision | held vision | held vision | held vision | held vision | held vision | exact, throughput_accuracy, prefill_accuracy |
| vision | balanced | single | balanced | held vision | held vision | held vision | held vision | held vision | held vision | decode_accuracy, decode_fast |
| vision | balanced | single | ttft | held vision | held vision | held vision | held vision | held vision | held vision | prefill_accuracy, prefill_fast |
| vision | balanced | single | decode | held vision | held vision | held vision | held vision | held vision | held vision | decode_accuracy, decode_fast |
| vision | balanced | single | prefill | held vision | held vision | held vision | held vision | held vision | held vision | prefill_accuracy, prefill_fast |
| vision | balanced | multiple | balanced | held vision | held vision | held vision | held vision | held vision | held vision | throughput_accuracy, throughput_fast |
| vision | balanced | multiple | ttft | held vision | held vision | held vision | held vision | held vision | held vision | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| vision | balanced | multiple | decode | held vision | held vision | held vision | held vision | held vision | held vision | throughput_accuracy, throughput_fast |
| vision | balanced | multiple | prefill | held vision | held vision | held vision | held vision | held vision | held vision | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| vision | balanced | balanced | balanced | held vision | held vision | held vision | held vision | held vision | held vision | throughput_accuracy, throughput_fast |
| vision | balanced | balanced | ttft | held vision | held vision | held vision | held vision | held vision | held vision | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| vision | balanced | balanced | decode | held vision | held vision | held vision | held vision | held vision | held vision | throughput_accuracy, throughput_fast |
| vision | balanced | balanced | prefill | held vision | held vision | held vision | held vision | held vision | held vision | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| vision | fast | single | balanced | held vision | held vision | held vision | held vision | held vision | held vision | decode_fast |
| vision | fast | single | ttft | held vision | held vision | held vision | held vision | held vision | held vision | prefill_fast |
| vision | fast | single | decode | held vision | held vision | held vision | held vision | held vision | held vision | decode_fast |
| vision | fast | single | prefill | held vision | held vision | held vision | held vision | held vision | held vision | prefill_fast |
| vision | fast | multiple | balanced | held vision | held vision | held vision | held vision | held vision | held vision | throughput_fast |
| vision | fast | multiple | ttft | held vision | held vision | held vision | held vision | held vision | held vision | throughput_fast, prefill_fast |
| vision | fast | multiple | decode | held vision | held vision | held vision | held vision | held vision | held vision | throughput_fast |
| vision | fast | multiple | prefill | held vision | held vision | held vision | held vision | held vision | held vision | throughput_fast, prefill_fast |
| vision | fast | balanced | balanced | held vision | held vision | held vision | held vision | held vision | held vision | throughput_fast |
| vision | fast | balanced | ttft | held vision | held vision | held vision | held vision | held vision | held vision | throughput_fast, prefill_fast |
| vision | fast | balanced | decode | held vision | held vision | held vision | held vision | held vision | held vision | throughput_fast |
| vision | fast | balanced | prefill | held vision | held vision | held vision | held vision | held vision | held vision | throughput_fast, prefill_fast |
| balanced | exact | single | balanced | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, decode_accuracy |
| balanced | exact | single | ttft | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, prefill_accuracy |
| balanced | exact | single | decode | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, decode_accuracy |
| balanced | exact | single | prefill | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, prefill_accuracy |
| balanced | exact | multiple | balanced | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| balanced | exact | multiple | ttft | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| balanced | exact | multiple | decode | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| balanced | exact | multiple | prefill | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| balanced | exact | balanced | balanced | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| balanced | exact | balanced | ttft | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| balanced | exact | balanced | decode | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| balanced | exact | balanced | prefill | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| balanced | balanced | single | balanced | concurrency=single; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | decode_accuracy, decode_fast |
| balanced | balanced | single | ttft | concurrency=single+focus=ttft; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | prefill_accuracy, prefill_fast |
| balanced | balanced | single | decode | concurrency=single+focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | concurrency=single+focus=decode; draft_only | decode_accuracy, decode_fast |
| balanced | balanced | single | prefill | concurrency=single+focus=prefill; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single+focus=prefill; draft_only | prefill_accuracy, prefill_fast |
| balanced | balanced | multiple | balanced | concurrency=multiple; draft_only | held concurrency=multiple | concurrency=multiple; same_bits | concurrency=multiple; same_bits | concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_accuracy, throughput_fast |
| balanced | balanced | multiple | ttft | concurrency=multiple+focus=ttft; draft_only | held concurrency=multiple | concurrency=multiple; same_bits | concurrency=multiple; same_bits | concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| balanced | balanced | multiple | decode | concurrency=multiple+focus=decode; draft_only | held concurrency=multiple | concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | throughput_accuracy, throughput_fast |
| balanced | balanced | multiple | prefill | concurrency=multiple+focus=prefill; draft_only | held concurrency=multiple | concurrency=multiple; same_bits | concurrency=multiple; same_bits | concurrency=multiple; draft_only | concurrency=multiple+focus=prefill; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| balanced | balanced | balanced | balanced | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_accuracy, throughput_fast |
| balanced | balanced | balanced | ttft | focus=ttft; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| balanced | balanced | balanced | decode | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | throughput_accuracy, throughput_fast |
| balanced | balanced | balanced | prefill | focus=prefill; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | focus=prefill; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| balanced | fast | single | balanced | exactness=fast+concurrency=single; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | decode_fast |
| balanced | fast | single | ttft | exactness=fast+concurrency=single+focus=ttft; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | prefill_fast |
| balanced | fast | single | decode | exactness=fast+concurrency=single+focus=decode; lossy | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | concurrency=single+focus=decode; draft_only | decode_fast |
| balanced | fast | single | prefill | exactness=fast+concurrency=single+focus=prefill; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single+focus=prefill; draft_only | prefill_fast |
| balanced | fast | multiple | balanced | exactness=fast+concurrency=multiple; lossy | held concurrency=multiple | concurrency=multiple; same_bits | concurrency=multiple; same_bits | concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_fast |
| balanced | fast | multiple | ttft | exactness=fast+concurrency=multiple+focus=ttft; lossy | held concurrency=multiple | concurrency=multiple; same_bits | concurrency=multiple; same_bits | concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_fast, prefill_fast |
| balanced | fast | multiple | decode | exactness=fast+concurrency=multiple+focus=decode; lossy | held concurrency=multiple | concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | throughput_fast |
| balanced | fast | multiple | prefill | exactness=fast+concurrency=multiple+focus=prefill; lossy | held concurrency=multiple | concurrency=multiple; same_bits | concurrency=multiple; same_bits | concurrency=multiple; draft_only | concurrency=multiple+focus=prefill; draft_only | throughput_fast, prefill_fast |
| balanced | fast | balanced | balanced | exactness=fast; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_fast |
| balanced | fast | balanced | ttft | exactness=fast+focus=ttft; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_fast, prefill_fast |
| balanced | fast | balanced | decode | exactness=fast+focus=decode; lossy | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | throughput_fast |
| balanced | fast | balanced | prefill | exactness=fast+focus=prefill; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | focus=prefill; draft_only | throughput_fast, prefill_fast |

Hold conditions:

- fast: Additional lossy routes are held: no admitted empirical error budget or complete paired numerical/whole-workload receipts. This hold does not prohibit identical non-lossy balanced plans.
- vision: Vision-axis selection awaits a vision benchmark and applicable runtime/identity evidence.
