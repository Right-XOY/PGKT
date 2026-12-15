# Processed data description

This document describes the precomputed `processed` artifacts required by the PGKT code.
The data themselves are **not** included in this package (expected size approximately
2.38 GB, 201 files). Raw datasets are also not included; the ETL that builds these
artifacts from raw logs is in `src/etl/` (run `python -m src.etl all` from the repository
root after placing raw data under `data/raw/`). The expected layout is:

```text
data/processed/
├── events/
│   ├── dataset=junyi/part-*.parquet
│   ├── dataset=assist12/part-*.parquet
│   └── dataset=ednet_kt3/bucket=*/part-*.parquet
├── graph/
│   ├── junyi_nodes.parquet
│   ├── junyi_item_kc.parquet
│   ├── assist12_item_kc.parquet
│   └── ednet_kt3_item_kc.parquet
└── sequences/
    ├── junyi/
    │   ├── index.parquet
    │   ├── offsets.npy
    │   ├── vocab.parquet
    │   ├── item_code.npy
    │   ├── correct.npy
    │   ├── dt_ms.npy
    │   ├── elapsed_ms.npy
    │   ├── mastery_label.npy
    │   ├── problem_number.npy
    │   └── bundle_code.npy
    ├── assist12/   (same file set)
    └── ednet_kt3/  (same file set)
```

The PGKT code path reads `graph/` and `sequences/`. The `events/` tables are listed for
completeness of the processed release; they are not read by the PGKT experiments.

## 1. `sequences/`

`SequenceBank` (in `src/model/core/dataset.py`) opens each platform directory:

| File | Content |
|---|---|
| `index.parquet` | one row per selected user: user id, split, sequence length |
| `offsets.npy` | length `n_users + 1`, start/end offsets into the flat arrays |
| `vocab.parquet` | item vocabulary (`item_id`, `item_code`) |
| `item_code.npy` | item code per event |
| `correct.npy` | 0/1 correctness; `-1` is the missing sentinel |
| `dt_ms.npy` | milliseconds since the previous event of the same student |
| `elapsed_ms.npy` | response time in milliseconds |
| `mastery_label.npy` | optional mastery label; not used by PGKT |
| `problem_number.npy` | occurrence index of the item within the student |
| `bundle_code.npy` | exercise-bundle code (`-1` for missing) |

The panel construction uses `index`, `offsets`, `vocab` and the event arrays listed
above. Extra arrays such as `hint_count.npy`, `n_attempts.npy` and
`bundle_vocab.parquet` may be present; they are ignored by PGKT.

## 2. `graph/`

| File | Used for |
|---|---|
| `junyi_nodes.parquet` | topic → area mapping for course-level shrinkage; topic list |
| `assist12_item_kc.parquet` | item → skill mapping for Assist12 |
| `ednet_kt3_item_kc.parquet` | item → tag mapping for EdNet (`tag:-1` is a placeholder) |

Junyi nodes must contain at least the columns `name`, `parent_id` and `node_type`;
topic rows are selected by `node_type == "topic"` and their area by the `area:` prefix
of `parent_id`. The item–KC tables must contain `item_id` and `node_id`.

## 3. Provenance and usage

The processed files are deterministic outputs of the data-processing pipeline
(events → graph → sequences). Because the raw datasets are large and carry
dataset-specific licences, neither the raw data nor the processed artifacts are included
in this repository. The artifacts used in this study follow this exact layout.

Once a processed copy is placed under `data/processed/`, the repository resolves it
relative to its own root and the panel loader works without any environment variable:

```python
from src.model.core.loaders import load_panel
panel, kc_names = load_panel("junyi", max_users=30000, min_n_prior=0)
```

If a copy of the processed artifacts is stored elsewhere, set `PGKT_PROCESSED_DIR` to
that folder before running the code.

`min_n_prior=0` keeps the first row of every `(user, KC)` pair, which is required for the
cold-start evaluation. The three platform identifiers are `junyi`, `assist12`, `ednet`.
