<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# The server commands behind the tables

Every benchmark of v0.0.24-beta, with the full command its server ran with. The commands were written down by the runs themselves, not typed in afterwards.
Only paths are shortened: `$ANEMONE` is the program, `$DATA` the folder of `original.anemone` and `tokenizer.bin`, `$MAP_260` and `$MAP_325` the FITQ 2.0 maps, `$DATA_EXL3` the folder of the EXL3 map, `$KEYS` a file with a test key.
The cards are counted in PCI order (`CUDA_DEVICE_ORDER=PCI_BUS_ID`): 0, 1, 3 and 4 are the CMP 170HX, 2 is the RTX PRO 6000. The port changes from run to run and means nothing.

Program: v0.0.24-beta, SHA-256 `be38aacd00067341c73c6b437d3ef022b76929eef7100783f1c76de3572f066a`.

## First tokens

Ten prompt lengths, one prompt at a time, nothing reused (`--prefix_reuse=0`).

### PP4_FITQ2, 2.60-bit map, fast

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 2.60-bit map, long prompts

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 2.60-bit map, usual

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 3.25-bit map, fast

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=single \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 3.25-bit map, long prompts

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=single \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 3.25-bit map, usual

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=single \
    --wide_rows=2048 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 2.60-bit map, fast

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 2.60-bit map, long prompts

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" \
    --fitq2_original_from=40 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 2.60-bit map, usual

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 3.25-bit map, fast

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=balanced \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 3.25-bit map, long prompts

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=balanced \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 3.25-bit map, usual

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=balanced \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 2.60-bit map with the PRO 6000 adding up, fast

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --tp_sum_card=2 \
    --exactness=fast \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 2.60-bit map with the PRO 6000 adding up, usual

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --tp_sum_card=2 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 2.60-bit map, fast

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --exactness=fast \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 2.60-bit map, usual

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 3.25-bit map with the PRO 6000 adding up, fast

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --tp_sum_card=2 \
    --exactness=fast \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 3.25-bit map with the PRO 6000 adding up, usual

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --tp_sum_card=2 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 3.25-bit map, fast

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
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
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 3.25-bit map, usual

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --context_tokens=1048576 \
    --concurrency=multiple \
    --wide_rows=2048 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

## Writing speed, prompt speed and several users

The speed client of this repository.

### PP4_FITQ2, 2.60-bit map, fast

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 2.60-bit map, long prompts

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 2.60-bit map, usual

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 3.25-bit map, fast

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --concurrency=single \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 3.25-bit map, long prompts

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --concurrency=single \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 3.25-bit map, usual

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --concurrency=single \
    --wide_rows=2048 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --concurrency=single \
    --wide_rows=2048 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5, usual

```bash
$ANEMONE serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 2.60-bit map, fast

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 2.60-bit map, long prompts

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" \
    --fitq2_original_from=40 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 2.60-bit map, usual

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 3.25-bit map, fast

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --concurrency=balanced \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 3.25-bit map, long prompts

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --concurrency=balanced \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 3.25-bit map, usual

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --concurrency=balanced \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_EXL3, usual

```bash
$ANEMONE serve \
    --placement=tp4_exl3 \
    --exl3_unrated_map=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    $DATA_EXL3/tokenizer.bin \
    $DATA_EXL3/model.exl3map
```

### TP4_FITQ2, 2.60-bit map with the PRO 6000 adding up, fast

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --tp_sum_card=2 \
    --exactness=fast \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --tp_sum_card=2 \
    --exactness=fast \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 2.60-bit map with the PRO 6000 adding up, usual

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --tp_sum_card=2 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --tp_sum_card=2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 2.60-bit map, fast

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    --exactness=fast \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --exactness=fast \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 2.60-bit map, usual

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --context_tokens=1048576 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 3.25-bit map with the PRO 6000 adding up, fast

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --tp_sum_card=2 \
    --exactness=fast \
    --wide_rows=2048 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 3.25-bit map with the PRO 6000 adding up, usual

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --tp_sum_card=2 \
    --wide_rows=2048 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 3.25-bit map, fast

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --concurrency=multiple \
    --exactness=fast \
    --wide_rows=2048 \
    --prefill_join_tail=0 \
    --prefill_fast_math=17 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 3.25-bit map, usual

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --fitq2_dir=$MAP_325 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

## MIA and Fraser

Both clients against the same server, with DeepSeek's sampling (temperature 1, top_p 1).

### PP4_FITQ2, 2.60-bit map, fast

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 2.60-bit map, long prompts

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 2.60-bit map, usual

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 3.25-bit map, fast

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --concurrency=single \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 3.25-bit map, long prompts

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --concurrency=single \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 3.25-bit map, usual

```bash
$ANEMONE serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --concurrency=single \
    --wide_rows=2048 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5, usual

```bash
$ANEMONE serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 2.60-bit map, fast

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_260 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 2.60-bit map, long prompts

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_260 \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" \
    --fitq2_original_from=40 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 2.60-bit map, usual

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 3.25-bit map, fast

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_325 \
    --concurrency=balanced \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 3.25-bit map, long prompts

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_325 \
    --concurrency=balanced \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 3.25-bit map, usual

```bash
$ANEMONE serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_325 \
    --concurrency=balanced \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 2.60-bit map with the PRO 6000 adding up, fast

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --tp_sum_card=2 \
    --exactness=fast \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 2.60-bit map with the PRO 6000 adding up, usual

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --tp_sum_card=2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 2.60-bit map, fast

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --exactness=fast \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 2.60-bit map, usual

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 3.25-bit map with the PRO 6000 adding up, fast

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --tp_sum_card=2 \
    --exactness=fast \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 3.25-bit map with the PRO 6000 adding up, usual

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --tp_sum_card=2 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 3.25-bit map, fast

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --exactness=fast \
    --prefill_join_tail=0 \
    --prefill_fast_math=17 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 3.25-bit map, usual

```bash
$ANEMONE serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --metrics=1 \
    --temperature=1 \
    --top_p=1 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

## Quality

`capture` runs the same model code as `serve` over the reference cases and writes every position's logits. The usual words of a start are given one by one because `capture` has no `--concurrency`. `$REFERENCE`, `$CASES` and `$OUT` are the original's logits, the names of the cases and the folder for the result; each of the three sets ran with the same words.

### PP4_FITQ2, 2.60-bit map, fast

```bash
$ANEMONE capture \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 2.60-bit map, long prompts

```bash
$ANEMONE capture \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 2.60-bit map, usual

```bash
$ANEMONE capture \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 3.25-bit map, fast

```bash
$ANEMONE capture \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 3.25-bit map, long prompts

```bash
$ANEMONE capture \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP4_FITQ2, 3.25-bit map, usual

```bash
$ANEMONE capture \
    --wide_rows=2048 \
    --placement=pp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 2.60-bit map, fast

```bash
$ANEMONE capture \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_260 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 2.60-bit map, long prompts

```bash
$ANEMONE capture \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" \
    --fitq2_original_from=40 \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_260 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 2.60-bit map, usual

```bash
$ANEMONE capture \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_260 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 3.25-bit map, fast

```bash
$ANEMONE capture \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_325 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 3.25-bit map, long prompts

```bash
$ANEMONE capture \
    --wide_rows=2048 \
    --prefill_fast_math=1 \
    "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_325 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### PP5_FITQ2, 3.25-bit map, usual

```bash
$ANEMONE capture \
    --placement=pp5_fitq2 \
    --fitq2_dir=$MAP_325 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 2.60-bit map with the PRO 6000 adding up, fast

```bash
$ANEMONE capture \
    --exl3_expert_rotation=4 \
    --tp_split_overlap=5 \
    --routed_first=1 \
    --pipeline_steps=1 \
    --tp_sum_card=2 \
    --exactness=fast \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 2.60-bit map with the PRO 6000 adding up, usual

```bash
$ANEMONE capture \
    --exl3_expert_rotation=4 \
    --tp_split_overlap=5 \
    --routed_first=1 \
    --pipeline_steps=1 \
    --tp_sum_card=2 \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 2.60-bit map, fast

```bash
$ANEMONE capture \
    --exl3_expert_rotation=4 \
    --tp_split_overlap=5 \
    --routed_first=1 \
    --pipeline_steps=1 \
    --exactness=fast \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 2.60-bit map, usual

```bash
$ANEMONE capture \
    --exl3_expert_rotation=4 \
    --tp_split_overlap=5 \
    --routed_first=1 \
    --pipeline_steps=1 \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_260 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 3.25-bit map with the PRO 6000 adding up, fast

```bash
$ANEMONE capture \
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
    --fitq2_dir=$MAP_325 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 3.25-bit map with the PRO 6000 adding up, usual

```bash
$ANEMONE capture \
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
    --fitq2_dir=$MAP_325 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 3.25-bit map, fast

```bash
$ANEMONE capture \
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
    --fitq2_dir=$MAP_325 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```

### TP4_FITQ2, 3.25-bit map, usual

```bash
$ANEMONE capture \
    --exl3_expert_rotation=4 \
    --tp_split_overlap=5 \
    --routed_first=1 \
    --wide_rows=2048 \
    --pipeline_steps=1 \
    --rows=8 \
    --card_memory_kept_free_mib=0 \
    --tp_draft_layers=1 \
    --placement=tp4_fitq2 \
    --fitq2_dir=$MAP_325 \
    --capture_golden=$REFERENCE \
    --capture_cases=$CASES \
    --capture_out=$OUT \
    --context_tokens=32768 \
    $DATA/tokenizer.bin \
    $DATA/original.anemone
```
