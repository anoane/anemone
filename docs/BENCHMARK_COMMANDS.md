<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# The server commands behind the tables

Every benchmark of v0.0.24-beta, with the full command its server ran with. The commands were written down by the runs themselves, not typed in afterwards.
Only the paths are examples, everything else is as it ran: `/opt/anemone/data_1214` holds `original.anemone`, `tokenizer.bin` and `model.exl3map` (LibertAIDAI's EXL3 map), `exl3_mia29` in it is Mia-AiLab's EXL3 map, `fitq2` in it is the 2.60 map and `fitq2_325` the 3.25 map.
The commands and environment of TensorFold and MoNaiZi-170HX, which ran for comparison, are in the setup blocks of [ENGINES.md](ENGINES.md).
The cards are counted in PCI order (`CUDA_DEVICE_ORDER=PCI_BUS_ID`): 0, 1, 3 and 4 are the CMP 170HX, 2 is the RTX PRO 6000. The port changes from run to run and means nothing.

Program: v0.0.24-beta, SHA-256 `be38aacd00067341c73c6b437d3ef022b76929eef7100783f1c76de3572f066a`.

## v0.0.28.1-beta

The program has SHA-256 `a8ae9435788b7437c30a0ccf8109f9a703ee6ad9f4405d48f1b1436f4a654259`. The comparison uses v0.0.28-beta (`7842c432…`).
The 2.60 map is in `fitq2_260`, the 3.25 map in `fitq2_325`.

### Starts with copies made by anemone replicas

The start times in the README, 2 January 2027, v0.0.28.1-beta. The pack, its folders and the 2.60 map lie on one drive. The copies were made with
`anemone replicas create`: the map and the tables alone on a second drive, the whole pack on a third one. All are PCIe 5.0 NVMe drives. `--turbo_load=0` leaves the copies out. Before each start the
files were dropped from the page cache. `CUDA_DEVICE_ORDER=PCI_BUS_ID` was set. The ports changed from start to start.

#### Pack and map on one drive, copies left out

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=52435 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_fitq2 \
    --prefill_row_owners=1 \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

#### The map on a second drive, copies left out

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=40371 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_fitq2 \
    --prefill_row_owners=1 \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    --fitq2_dir=/mnt/second/anemone/replicas/645cd4db412e1c99563c2ccd52e4a6122dc360dc09415c00b74b677f2204bfb7.fitq2 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

#### With the copies that the start finds: the pack, or pack and map

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=60965 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_fitq2 \
    --prefill_row_owners=1 \
    --engram_ram_percent=100 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

#### A copy of the map named by hand

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=38649 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_fitq2 \
    --prefill_row_owners=1 \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260,/mnt/second/anemone/replicas/645cd4db412e1c99563c2ccd52e4a6122dc360dc09415c00b74b677f2204bfb7.fitq2 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

#### The two folders, no pack, copies left out

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=35415 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_fitq2 \
    --prefill_row_owners=1 \
    --safetensors_dir=/opt/anemone/data_1214/official \
    --model_dir=/opt/anemone/data_1214 \
    --turbo_load=0 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260
```

#### The two folders with the copy of the map that the start finds

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=54227 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_fitq2 \
    --prefill_row_owners=1 \
    --safetensors_dir=/opt/anemone/data_1214/official \
    --model_dir=/opt/anemone/data_1214 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260
```

#### PP5, one pack, copies left out

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=38643 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=pp5 \
    --turbo_load=0 \
    --engram_ram_percent=100 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

#### PP5 with the copy of the pack that the start finds

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=37585 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=pp5 \
    --engram_ram_percent=100 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

#### n-gram tables on one drive

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=49259 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_fitq2 \
    --prefill_row_owners=1 \
    --turbo_load=0 \
    --engram_ram_percent=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

#### n-gram tables on two drives, the second with the tables alone

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=53181 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_fitq2 \
    --prefill_row_owners=1 \
    --turbo_load=0 \
    --engram_ram_percent=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone,/mnt/second/anemone/replicas/f81aecee94fad268.anemone \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

#### n-gram tables on every drive with a copy that the start finds

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=55899 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_fitq2 \
    --prefill_row_owners=1 \
    --engram_ram_percent=0 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

#### PP5_FITQ2, answers compared with v0.0.28-beta

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=52165 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --engram_ram_percent=100 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

#### TP4_FITQ2 with the 3.25 map, answers compared with v0.0.28-beta

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=42861 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --engram_ram_percent=100 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

#### TP4_EXL3, answers compared with v0.0.28-beta

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=37943 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_exl3 \
    --exl3_unrated_map=1 \
    /opt/anemone/data_1214/exl3/tokenizer.bin \
    /opt/anemone/data_1214/exl3/model.exl3map
```

## v0.0.28-beta

The program has SHA-256 `7842c432ff3b29b0638603d74ab297eda7b8001c3f5e0596efb51f871d87fe11`. The comparison uses v0.0.27-beta (`fdd7d76c…`).
The 2.60 map is in `fitq2_260`. Each command below keeps its server's port. The client
asks for temperature 0. The copies on the second and third drives have the same table offsets.
The second is a verified replica. The third is a sparse file containing only the header, index
and host tables, for `--engram_sources` alone.

The one-drive profile is `main.json` and the two-drive profile is `two.json`. Each has a qualified
load and Engram section for its copies. The Linux AIO runs used a system call filter on the server
process that returned `EPERM` for `io_uring_setup`. The server chose Linux AIO automatically.

### TP4_FITQ2, row owners, all in RAM, v0.0.27-beta

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=52207 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, all in RAM

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=50475 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, all in RAM, second visit

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=51919 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, all in RAM, v0.0.27-beta, second visit

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=56689 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, 14% in RAM, one drive

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=43869 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=14 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, 14% in RAM, one drive, v0.0.27-beta

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=56381 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=14 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, none in RAM, one drive

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=55429 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=0 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, none in RAM, two drives

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=58103 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone,/srv/nvme2/anemone_engram_rnd/replicas/f81aecee94fad268.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, 14% in RAM, two drives

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=47705 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=14 \
    --engram_sources=/opt/anemone/data_1214/original.anemone,/srv/nvme2/anemone_engram_rnd/replicas/f81aecee94fad268.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, none in RAM, three drives

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=33975 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone,/srv/nvme2/anemone_engram_rnd/replicas/f81aecee94fad268.anemone,/srv/nvme3/tables.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, 50% in RAM, one drive

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=39555 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=50 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, none in RAM, one drive, Linux AIO

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=43931 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=0 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, 14% in RAM, one drive, Linux AIO

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=45635 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=14 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, 14% in RAM, two drives, profile

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=55157 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=/opt/anemone/profiles/two.json \
    --engram_ram_percent=14 \
    --engram_sources=/opt/anemone/data_1214/original.anemone,/srv/nvme2/anemone_engram_rnd/replicas/f81aecee94fad268.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, all in RAM, v0.0.27-beta

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=32789 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, all in RAM

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=51529 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, all in RAM, second visit

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=41419 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, all in RAM, v0.0.27-beta, second visit

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=43783 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 14% in RAM, one drive

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=53969 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=14 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, 14% in RAM, one drive, profile

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=46117 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=/opt/anemone/profiles/main.json \
    --engram_ram_percent=14 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, all in RAM, startup, v0.0.27-beta

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --concurrency=balanced \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=42907 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, all in RAM, v0.0.27-beta

```bash
anemone serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=45023 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, all in RAM

```bash
anemone serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=52967 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, all in RAM, second visit

```bash
anemone serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=33695 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, all in RAM, v0.0.27-beta, second visit

```bash
anemone serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=52191 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, all in RAM, startup, folders

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --concurrency=balanced \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=52975 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    --model_dir=/opt/anemone/data_1214 \
    --safetensors_dir=/opt/anemone/data_1214/official
```

### PP5, none in RAM, one drive

```bash
anemone serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=34419 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=0 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, 14% in RAM, one drive

```bash
anemone serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=37729 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=14 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, none in RAM, two drives

```bash
anemone serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=47293 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone,/srv/nvme2/anemone_engram_rnd/replicas/f81aecee94fad268.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, 14% in RAM, one drive, four writers, v0.0.27-beta

```bash
anemone serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=55605 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=14 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, none in RAM, one drive, four writers, v0.0.27-beta

```bash
anemone serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=36785 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=0 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, all in RAM, startup, 3.25, v0.0.27-beta

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=balanced \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=47623 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, all in RAM, startup, 3.25, folders

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=balanced \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=41441 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    --model_dir=/opt/anemone/data_1214 \
    --safetensors_dir=/opt/anemone/data_1214/official
```

### PP5_FITQ2, all in RAM, v0.0.27-beta

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=56819 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, all in RAM

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=60377 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, all in RAM, second visit

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=57065 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, all in RAM, v0.0.27-beta, second visit

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=42241 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 14% in RAM, one drive

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=33783 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=14 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5_FITQ2, 14% in RAM, one drive, four writers, v0.0.27-beta

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=34755 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=14 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, 14% in RAM, one drive, four writers, v0.0.27-beta, second visit

```bash
anemone serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=44117 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=14 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, all in RAM, four writers, v0.0.27-beta

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=51937 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    --session_pool=elastic \
    --session_slots=5 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, all in RAM, four writers

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=49459 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    --session_pool=elastic \
    --session_slots=5 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, 14% in RAM, one drive, four writers, v0.0.27-beta

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=48509 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=14 \
    --turbo_load=0 \
    --session_pool=elastic \
    --session_slots=5 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, 14% in RAM, one drive, four writers

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=45377 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=14 \
    --turbo_load=0 \
    --session_pool=elastic \
    --session_slots=5 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, all in RAM, four writers, v0.0.27-beta

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=35663 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    --session_pool=elastic \
    --session_slots=5 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, all in RAM, four writers

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=46615 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    --session_pool=elastic \
    --session_slots=5 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 14% in RAM, one drive, four writers, v0.0.27-beta

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=58955 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=14 \
    --turbo_load=0 \
    --session_pool=elastic \
    --session_slots=5 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, 14% in RAM, one drive, four writers

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=34183 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=14 \
    --turbo_load=0 \
    --session_pool=elastic \
    --session_slots=5 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, 14% in RAM, one drive, four writers

```bash
anemone serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=47245 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=14 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, none in RAM, one drive, four writers

```bash
anemone serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=41701 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=0 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, all in RAM, startup, 3.25, v0.0.27-beta

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=single \
    --wide_rows=2048 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=55851 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP4_FITQ2, all in RAM, startup, 3.25, folders

```bash
anemone serve \
    --placement=pp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=single \
    --wide_rows=2048 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=52001 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    --model_dir=/opt/anemone/data_1214 \
    --safetensors_dir=/opt/anemone/data_1214/official
```

### TP4_FITQ2, row owners, all in RAM, startup

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=38941 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, all in RAM, startup, profile

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=52197 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=/opt/anemone/profiles/main.json \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, all in RAM, startup, profile, second visit

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=52713 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=/opt/anemone/profiles/main.json \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, all in RAM, startup, second visit

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=33171 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, all in RAM, startup, folders

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=46217 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    --model_dir=/opt/anemone/data_1214 \
    --safetensors_dir=/opt/anemone/data_1214/official
```

### TP4_FITQ2, row owners, all in RAM, startup, folders, profile

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=44397 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=/opt/anemone/profiles/main.json \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    --model_dir=/opt/anemone/data_1214 \
    --safetensors_dir=/opt/anemone/data_1214/official
```

### TP4_FITQ2, row owners, all in RAM, two drives, startup

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=38983 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, all in RAM, two drives, startup, profile

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=48805 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=/opt/anemone/profiles/two.json \
    --engram_ram_percent=100 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, all in RAM, startup, 3.25, v0.0.27-beta

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=56903 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, all in RAM, startup, 3.25, folders

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_325 \
    --concurrency=multiple \
    --wide_rows=2048 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=58513 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    --model_dir=/opt/anemone/data_1214 \
    --safetensors_dir=/opt/anemone/data_1214/official
```

### PP5_FITQ2, 14% in RAM, one drive, four writers

```bash
anemone serve \
    --placement=pp5_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=40313 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=14 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, all in RAM, four writers, second visit

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=33097 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    --session_pool=elastic \
    --session_slots=5 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, all in RAM, four writers, v0.0.27-beta, second visit

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=50857 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    --session_pool=elastic \
    --session_slots=5 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, 14% in RAM, one drive, writing only

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=44231 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=14 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, 14% in RAM, one drive, writing only, v0.0.27-beta

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=57767 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=14 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### PP5, none in RAM, one drive, four writers, v0.0.27-beta, second visit

```bash
anemone serve \
    --placement=pp5 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=48707 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=0 \
    --turbo_load=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

### TP4_FITQ2, row owners, all in RAM, startup, folders, 32 threads and 8 MiB

```bash
anemone serve \
    --placement=tp4_fitq2 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    --prefill_row_owners=1 \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=58805 \
    --metrics=1 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    --tp_load_host_threads=32 \
    --load_piece_mib=8 \
    --model_dir=/opt/anemone/data_1214 \
    --safetensors_dir=/opt/anemone/data_1214/official
```

### Starts with copies on several drives

The start times in the README, 2 January 2027, v0.0.28-beta (the same program). The pack, its folders and the map lie on one drive, the copy of the map and the file
with the tables alone on a second one, the copy of the pack on a third one, where the search finds it (`<drive>/anemone_engram_rnd/replicas/`). All are PCIe 5.0 NVMe drives. Before each start the
files were dropped from the page cache. `CUDA_DEVICE_ORDER=PCI_BUS_ID` was set. The ports changed from start to start.

#### Pack and map on one drive

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=54543 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_fitq2 \
    --prefill_row_owners=1 \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

#### The map on a second drive

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=37003 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_fitq2 \
    --prefill_row_owners=1 \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    --fitq2_dir=/mnt/second/fitq2 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

#### A copy of the map on a second drive

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=46203 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_fitq2 \
    --prefill_row_owners=1 \
    --engram_ram_percent=100 \
    --turbo_load=0 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260,/mnt/second/fitq2 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

#### A copy of the pack on a second drive

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=48217 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_fitq2 \
    --prefill_row_owners=1 \
    --engram_ram_percent=100 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

#### A copy of the pack and a copy of the map

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=45861 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_fitq2 \
    --prefill_row_owners=1 \
    --engram_ram_percent=100 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260,/mnt/second/fitq2 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

#### The two folders, no pack

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=34637 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_fitq2 \
    --prefill_row_owners=1 \
    --safetensors_dir=/opt/anemone/data_1214/official \
    --model_dir=/opt/anemone/data_1214 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260
```

#### The two folders and a copy of the map

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=41717 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_fitq2 \
    --prefill_row_owners=1 \
    --safetensors_dir=/opt/anemone/data_1214/official \
    --model_dir=/opt/anemone/data_1214 \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260,/mnt/second/fitq2
```

#### PP5, one pack

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=34103 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=pp5 \
    --turbo_load=0 \
    --engram_ram_percent=100 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

#### PP5, a copy of the pack on a second drive

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=49723 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=pp5 \
    --engram_ram_percent=100 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

#### n-gram tables on one drive

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=43725 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_fitq2 \
    --prefill_row_owners=1 \
    --turbo_load=0 \
    --engram_ram_percent=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

#### n-gram tables on two drives, the second with the tables alone

```bash
anemone serve \
    --model_alias=anemone \
    --bind_address=127.0.0.1 \
    --port=36039 \
    --temperature=0 \
    --top_p=1 \
    --prefix_reuse=0 \
    --reasoning_effort=0 \
    --storage_profile=off \
    --placement=tp4_fitq2 \
    --prefill_row_owners=1 \
    --turbo_load=0 \
    --engram_ram_percent=0 \
    --engram_sources=/opt/anemone/data_1214/original.anemone,/mnt/third/tables.anemone \
    --fitq2_dir=/opt/anemone/data_1214/fitq2_260 \
    /opt/anemone/data_1214/tokenizer.bin \
    /opt/anemone/data_1214/original.anemone
```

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
