<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# The server commands behind the tables

Every benchmark of v0.0.24-beta, with the full command its server ran with. The commands were written down by the runs themselves, not typed in afterwards.
Only the paths are examples, everything else is as it ran: `/opt/anemone/data_1214` holds `original.anemone`, `tokenizer.bin` and `model.exl3map` (LibertAIDAI's EXL3 map), `exl3_mia29` in it is Mia-AiLab's EXL3 map, `fitq2` in it is the 2.60 map and `fitq2_325` the 3.25 map.
The commands and environment of TensorFold and MoNaiZi-170HX, which ran for comparison, are in the setup blocks of [ENGINES.md](ENGINES.md).
The cards are counted in PCI order (`CUDA_DEVICE_ORDER=PCI_BUS_ID`): 0, 1, 3 and 4 are the CMP 170HX, 2 is the RTX PRO 6000. The port changes from run to run and means nothing.

Program: v0.0.24-beta, SHA-256 `be38aacd00067341c73c6b437d3ef022b76929eef7100783f1c76de3572f066a`.

## v0.0.27-beta

Program: v0.0.27-beta, SHA-256 `fdd7d76cab7ee4c137b211f1e53ac73ed42d3021ecb5a58536d5d3593a9cf424`. The first tokens of TP4_FITQ2, ten prompt lengths, one prompt at a time, nothing reused. Two starts each with the same command.

### v0.0.27-beta, TP4_FITQ2, 2.60-bit map, usual

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### v0.0.27-beta, TP4_FITQ2, 2.60-bit map, usual, `--prefill_row_owners=1`

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --prefill_row_owners=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### v0.0.27-beta, TP4_FITQ2, 2.60-bit map with the PRO 6000 adding up, usual

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --tp_sum_card=2 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### v0.0.27-beta, TP4_FITQ2, 2.60-bit map, fast

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --exactness=fast \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### v0.0.27-beta, TP4_FITQ2, 2.60-bit map with the PRO 6000 adding up, fast

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --tp_sum_card=2 \
    --exactness=fast \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### v0.0.27-beta, TP4_FITQ2, 3.25-bit map, usual

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=multiple \
    --wide_rows=2048 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### v0.0.27-beta, TP4_FITQ2, 3.25-bit map with the PRO 6000 adding up, usual

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --tp_sum_card=2 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### v0.0.27-beta, TP4_FITQ2, 3.25-bit map, fast

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --exactness=fast \
    --prefill_join_tail=0 \
    --prefill_fast_math=17 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### v0.0.27-beta, TP4_FITQ2, 3.25-bit map with the PRO 6000 adding up, fast

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --tp_sum_card=2 \
    --exactness=fast \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

The comparison with v0.0.26-beta, SHA-256 `a98d3d76ad8a6e2f2043e2763607b4ccd617993c6a13f3e7b30e24940651948b`, and the checks of every row of logits. Both programs ran with the same commands; for the rows they were linked with a routine that writes them to files.

### v0.0.27-beta against v0.0.26-beta, TP4_FITQ2, 2.60-bit map

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --session_slots=4 \
    --concurrency=multiple \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --tp_engram_split=1 \
    --step_graphs=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=55091 \
    --prefix_reuse=0 \
    --chat_render=1 \
    --temperature=0 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### v0.0.27-beta against v0.0.26-beta, TP4_FITQ2, 2.60-bit map, `--prefill_row_owners=1`

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --session_slots=4 \
    --concurrency=multiple \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --tp_engram_split=1 \
    --step_graphs=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=43477 \
    --prefix_reuse=0 \
    --chat_render=1 \
    --temperature=0 \
    --top_p=1 \
    --prefill_row_owners=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### v0.0.27-beta against v0.0.26-beta, TP4_FITQ2, 3.25-bit map

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --session_slots=max \
    --concurrency=multiple \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --tp_engram_split=1 \
    --step_graphs=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=50859 \
    --prefix_reuse=0 \
    --chat_render=1 \
    --temperature=0 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### v0.0.27-beta against v0.0.26-beta, TP4_FITQ2, 2.60-bit map, conversations

With and without `--prefill_row_owners=1`.

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --session_slots=4 \
    --concurrency=multiple \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --tp_engram_split=1 \
    --step_graphs=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=50465 \
    --prefix_reuse=1 \
    --chat_render=1 \
    --temperature=0 \
    --top_p=1 \
    --prefill_row_owners=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

## First tokens

Ten prompt lengths, one prompt at a time, nothing reused (`--prefix_reuse=0`).

### PP4_FITQ2, 2.60-bit map, fast

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --prefix_reuse=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 2.60-bit map, long prompts

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --prefix_reuse=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 2.60-bit map, usual

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --prefix_reuse=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 3.25-bit map, fast

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=single \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=single \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --prefix_reuse=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 3.25-bit map, long prompts

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=single \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=single \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --prefix_reuse=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 3.25-bit map, usual

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=single \
    --wide_rows=2048 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=single \
    --wide_rows=2048 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --prefix_reuse=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, fast

```bash
anemone serve \
    --placement=pp5 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --prefix_reuse=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, usual

```bash
anemone serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --prefix_reuse=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 2.60-bit map, fast

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 2.60-bit map, long prompts

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" \
    --fitq2_original_from=40 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 2.60-bit map, usual

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 3.25-bit map, fast

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=balanced \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 3.25-bit map, long prompts

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=balanced \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 3.25-bit map, usual

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=balanced \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_EXL3, Mia-AiLab's map, usual

```bash
anemone serve \
    --placement=tp4_exl3 \
    --exl3_unrated_map=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --prefix_reuse=0 \
    /opt/anemone/data_1214/exl3_mia29/tokenizer.bin \
    /opt/anemone/data_1214/exl3_mia29/model.exl3map
```

### TP4_EXL3, usual

```bash
anemone serve \
    --placement=tp4_exl3 \
    --exl3_unrated_map=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --prefix_reuse=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/model.exl3map
```

### TP4_FITQ2, 2.60-bit map with the PRO 6000 adding up, fast

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --tp_sum_card=2 \
    --exactness=fast \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 2.60-bit map with the PRO 6000 adding up, usual

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --tp_sum_card=2 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 2.60-bit map, fast

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --exactness=fast \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --exactness=fast \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --prefix_reuse=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 2.60-bit map, usual

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --prefix_reuse=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 3.25-bit map with the PRO 6000 adding up, fast

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --tp_sum_card=2 \
    --exactness=fast \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 3.25-bit map with the PRO 6000 adding up, usual

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --tp_sum_card=2 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 3.25-bit map, fast

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --exactness=fast \
    --prefill_join_tail=0 \
    --prefill_fast_math=17 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --exactness=fast \
    --prefill_join_tail=0 \
    --prefill_fast_math=17 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --prefix_reuse=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 3.25-bit map, usual

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=multiple \
    --wide_rows=2048 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --prefix_reuse=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

## Writing speed, prompt speed and several users

The speed client of this repository.

### PP4_FITQ2, 2.60-bit map, fast

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 2.60-bit map, long prompts

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 2.60-bit map, usual

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8437 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 3.25-bit map, fast

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --concurrency=single \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=single \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 3.25-bit map, long prompts

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --concurrency=single \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=single \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 3.25-bit map, usual

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --concurrency=single \
    --wide_rows=2048 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=single \
    --wide_rows=2048 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8437 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=single \
    --wide_rows=2048 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, fast

```bash
anemone serve \
    --placement=pp5 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, usual

```bash
anemone serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8437 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 2.60-bit map, fast

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 2.60-bit map, long prompts

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" \
    --fitq2_original_from=40 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 2.60-bit map, usual

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8437 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 3.25-bit map, fast

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --concurrency=balanced \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 3.25-bit map, long prompts

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --concurrency=balanced \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 3.25-bit map, usual

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --concurrency=balanced \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8437 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_EXL3, Mia-AiLab's map, usual

```bash
anemone serve \
    --placement=tp4_exl3 \
    --exl3_unrated_map=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/exl3_mia29/tokenizer.bin \
    /opt/anemone/data_1214/exl3_mia29/model.exl3map
```

### TP4_EXL3, usual

```bash
anemone serve \
    --placement=tp4_exl3 \
    --exl3_unrated_map=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/model.exl3map
```

### TP4_FITQ2, 2.60-bit map with the PRO 6000 adding up, fast

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --tp_sum_card=2 \
    --exactness=fast \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --tp_sum_card=2 \
    --exactness=fast \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8437 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 2.60-bit map with the PRO 6000 adding up, usual

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --tp_sum_card=2 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --tp_sum_card=2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8437 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 2.60-bit map, fast

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --exactness=fast \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --exactness=fast \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8437 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --exactness=fast \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 2.60-bit map, usual

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8477 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8437 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 3.25-bit map with the PRO 6000 adding up, fast

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --tp_sum_card=2 \
    --exactness=fast \
    --wide_rows=2048 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8437 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 3.25-bit map with the PRO 6000 adding up, usual

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --tp_sum_card=2 \
    --wide_rows=2048 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8437 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 3.25-bit map, fast

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --concurrency=multiple \
    --exactness=fast \
    --wide_rows=2048 \
    --prefill_join_tail=0 \
    --prefill_fast_math=17 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8437 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --exactness=fast \
    --prefill_join_tail=0 \
    --prefill_fast_math=17 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 3.25-bit map, usual

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8437 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

## MIA and Fraser

Both clients against the same server. Its default is DeepSeek's sampling (temperature 1, top_p 1); both clients ask for temperature 0.

### PP4_FITQ2, 2.60-bit map, fast

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 2.60-bit map, long prompts

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 2.60-bit map, usual

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 3.25-bit map, fast

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=single \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=single \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 3.25-bit map, long prompts

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=single \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=single \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 3.25-bit map, usual

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=single \
    --wide_rows=2048 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=single \
    --wide_rows=2048 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, fast

```bash
anemone serve \
    --placement=pp5 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, usual

```bash
anemone serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 2.60-bit map, fast

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 2.60-bit map, long prompts

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" \
    --fitq2_original_from=40 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 2.60-bit map, usual

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 3.25-bit map, fast

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=balanced \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 3.25-bit map, long prompts

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=balanced \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 3.25-bit map, usual

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=balanced \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_EXL3, Mia-AiLab's map, usual

```bash
anemone serve \
    --placement=tp4_exl3 \
    --exl3_unrated_map=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/exl3_mia29/tokenizer.bin \
    /opt/anemone/data_1214/exl3_mia29/model.exl3map
```

### TP4_EXL3, usual

```bash
anemone serve \
    --placement=tp4_exl3 \
    --exl3_unrated_map=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/model.exl3map
```

### TP4_FITQ2, 2.60-bit map with the PRO 6000 adding up, fast

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --tp_sum_card=2 \
    --exactness=fast \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 2.60-bit map with the PRO 6000 adding up, usual

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --tp_sum_card=2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 2.60-bit map, fast

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --exactness=fast \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --exactness=fast \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 2.60-bit map, usual

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 3.25-bit map with the PRO 6000 adding up, fast

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --tp_sum_card=2 \
    --exactness=fast \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 3.25-bit map with the PRO 6000 adding up, usual

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --tp_sum_card=2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 3.25-bit map, fast

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --exactness=fast \
    --prefill_join_tail=0 \
    --prefill_fast_math=17 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --exactness=fast \
    --prefill_join_tail=0 \
    --prefill_fast_math=17 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 3.25-bit map, usual

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8413 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=8479 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    --context_tokens=1048576 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

## Quality

`capture` runs the same model code as `serve` over the reference cases and writes every position's logits. The usual words of a start are given one by one because `capture` has no `--concurrency`. `golden_1214`, `cases.txt` and `capture_out` are the original's logits, the names of the cases and the folder for the result; each of the three sets ran with the same words.

### PP4_FITQ2, 2.60-bit map, fast

```bash
anemone capture \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone capture \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 2.60-bit map, long prompts

```bash
anemone capture \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone capture \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 2.60-bit map, usual

```bash
anemone capture \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 3.25-bit map, fast

```bash
anemone capture \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone capture \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 3.25-bit map, long prompts

```bash
anemone capture \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone capture \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, 3.25-bit map, usual

```bash
anemone capture \
    --wide_rows=2048 \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone capture \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --wide_rows=2048 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, fast

```bash
anemone capture \
    --placement=pp5 \
    --capture_rows=6 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, usual

```bash
anemone capture \
    --placement=pp5 \
    --capture_rows=6 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 2.60-bit map, fast

```bash
anemone capture \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 2.60-bit map, long prompts

```bash
anemone capture \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" \
    --fitq2_original_from=40 \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 2.60-bit map, usual

```bash
anemone capture \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 3.25-bit map, fast

```bash
anemone capture \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 3.25-bit map, long prompts

```bash
anemone capture \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 3.25-bit map, usual

```bash
anemone capture \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_EXL3, Mia-AiLab's map, usual

```bash
anemone capture \
    --placement=tp4_exl3 \
    --exl3_unrated_map=1 \
    --capture_rows=6 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/exl3_mia29/tokenizer.bin \
    /opt/anemone/data_1214/exl3_mia29/model.exl3map
```

### TP4_EXL3, usual

```bash
anemone capture \
    --placement=tp4_exl3 \
    --exl3_unrated_map=1 \
    --capture_rows=6 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/model.exl3map
```

### TP4_FITQ2, 2.60-bit map with the PRO 6000 adding up, fast

```bash
anemone capture \
    --exl3_expert_rotation=4 \
    --tp_split_overlap=5 \
    --routed_first=1 \
    --pipeline_steps=1 \
    --tp_sum_card=2 \
    --exactness=fast \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 2.60-bit map with the PRO 6000 adding up, usual

```bash
anemone capture \
    --exl3_expert_rotation=4 \
    --tp_split_overlap=5 \
    --routed_first=1 \
    --pipeline_steps=1 \
    --tp_sum_card=2 \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 2.60-bit map, fast

```bash
anemone capture \
    --exl3_expert_rotation=4 \
    --tp_split_overlap=5 \
    --routed_first=1 \
    --pipeline_steps=1 \
    --exactness=fast \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone capture \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --exl3_expert_rotation=4 \
    --tp_split_overlap=5 \
    --routed_first=1 \
    --pipeline_steps=1 \
    --exactness=fast \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 2.60-bit map, usual

```bash
anemone capture \
    --exl3_expert_rotation=4 \
    --tp_split_overlap=5 \
    --routed_first=1 \
    --pipeline_steps=1 \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone capture \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2 \
    --exl3_expert_rotation=4 \
    --tp_split_overlap=5 \
    --routed_first=1 \
    --pipeline_steps=1 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 3.25-bit map with the PRO 6000 adding up, fast

```bash
anemone capture \
    --exl3_expert_rotation=4 \
    --tp_split_overlap=5 \
    --routed_first=1 \
    --wide_rows=2048 \
    --pipeline_steps=1 \
    --rows=8 \
    --card_memory_kept_free_mib=0 \
    --tp_draft_layers=1 \
    --tp_sum_card=2 \
    --exactness=fast \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 3.25-bit map with the PRO 6000 adding up, usual

```bash
anemone capture \
    --exl3_expert_rotation=4 \
    --tp_split_overlap=5 \
    --routed_first=1 \
    --wide_rows=2048 \
    --pipeline_steps=1 \
    --rows=8 \
    --card_memory_kept_free_mib=0 \
    --tp_draft_layers=1 \
    --tp_sum_card=2 \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 3.25-bit map, fast

```bash
anemone capture \
    --exl3_expert_rotation=4 \
    --tp_split_overlap=5 \
    --routed_first=1 \
    --wide_rows=2048 \
    --pipeline_steps=1 \
    --rows=8 \
    --card_memory_kept_free_mib=0 \
    --tp_draft_layers=1 \
    --exactness=fast \
    --prefill_join_tail=0 \
    --prefill_fast_math=17 \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone capture \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --exl3_expert_rotation=4 \
    --tp_split_overlap=5 \
    --routed_first=1 \
    --pipeline_steps=1 \
    --wide_rows=2048 \
    --rows=8 \
    --card_memory_kept_free_mib=0 \
    --tp_draft_layers=1 \
    --exactness=fast \
    --prefill_join_tail=0 \
    --prefill_fast_math=17 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 3.25-bit map, usual

```bash
anemone capture \
    --exl3_expert_rotation=4 \
    --tp_split_overlap=5 \
    --routed_first=1 \
    --wide_rows=2048 \
    --pipeline_steps=1 \
    --rows=8 \
    --card_memory_kept_free_mib=0 \
    --tp_draft_layers=1 \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

```bash
anemone capture \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --exl3_expert_rotation=4 \
    --tp_split_overlap=5 \
    --routed_first=1 \
    --pipeline_steps=1 \
    --wide_rows=2048 \
    --rows=8 \
    --card_memory_kept_free_mib=0 \
    --tp_draft_layers=1 \
    --capture_golden=/opt/anemone/golden_1214 \
    --capture_cases=/opt/anemone/cases.txt \
    --capture_out=/opt/anemone/capture_out \
    --context_tokens=32768 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```
