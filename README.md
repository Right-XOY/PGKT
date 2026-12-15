# PGKT: Identifiable Concave Structural Kernels for Interpretable Practice Allocation

This repository contains the code, configuration, processed-data description, and final
experimental results for the PGKT study.

---

## 1. Contents

| Item | Location |
|---|---|
| PGKT model, baselines, experiments, evaluation | `src/model/PGKT/` |
| Core panel / sequence / BKT / fixed-form utilities | `src/model/core/` |
| ETL: raw logs → processed events / graph / sequences | `src/etl/` |
| Path, configuration, and logging helpers | `src/common.py` |
| Main configuration | `config/model.yaml` |
| Processed-data description | `data/README.md` |
| Final result JSON files | `outputs/` |
| Python dependencies | `requirements.txt` |

**Not included**

- Raw and processed datasets (Junyi, EdNet-KT3, ASSISTments 2012-2013). They are
  third-party data with their own licences and cannot be redistributed here.
- Prediction caches (`outputs/cache/`) and run logs. They are large, disposable, and
  regenerated automatically.
- Figures and plotting scripts.
- Manuscript source and literature notes.

The processed-data description in [`data/README.md`](data/README.md) specifies the exact
layout and file semantics required to run the code. To execute the experiments, place a
processed copy under `data/processed/` or point `PGKT_PROCESSED_DIR` to it
(see Section 4).

---

## 2. Repository structure

```text
supplementary/
├── README.md
├── requirements.txt
├── config/
│   └── model.yaml                # all PGKT settings (including the data section)
├── data/
│   └── README.md                 # processed-data layout and file semantics
├── outputs/                      # final result JSON files (flat)
└── src/
    ├── common.py                 # paths, dataset registry, logging
    ├── etl/                      # raw logs -> processed artifacts
    │   ├── __main__.py           # CLI: python -m src.etl
    │   ├── common.py             # paths, event schema, parquet helpers
    │   ├── junyi.py / assist12.py / ednet.py
    │   └── sequences.py
    └── model/
        ├── PGKT/                 # main method + baselines + exp_p0 / exp_m1 ... exp_m7
        └── core/                 # panel.py, dataset.py, bkt.py, forms.py, loaders.py
```

The codebase is organized as a standalone PGKT project. `src/model/PGKT/` contains the
method, baselines, and experiment drivers; `src/model/core/` contains the data-panel,
sequence-access, BKT, and fixed-form utilities used by those experiments.

---

## 3. Environment

- Python >= 3.10
- Tested with Python 3.13, NumPy 2.3, SciPy 1.16, PyTorch 2.11.
- A CUDA GPU is recommended for the sequence-model training stages (S2 and the
  sequence baselines); the code also runs on CPU, but full three-platform runs are slow.
- Set `PGKT_DEVICE=cpu` (or `cuda`) to override the automatically selected torch device;
  otherwise CUDA is used when available.

Install dependencies from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Linux/macOS use `source .venv/bin/activate` instead.

---

## 4. Data

Processed data and raw data are **not** included in this repository. [`data/README.md`](data/README.md)
documents the expected layout (approximately 2.38 GB, 201 files) and the semantics of
each file. The ETL that generates the processed artifacts is included under `src/etl/`.
The expected layout is:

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
    ├── junyi/       index.parquet, offsets.npy, vocab.parquet, *.npy
    ├── assist12/    index.parquet, offsets.npy, vocab.parquet, *.npy
    └── ednet_kt3/   index.parquet, offsets.npy, vocab.parquet, *.npy
```

See [`data/README.md`](data/README.md) for the full file list and semantics.

If the processed artifacts live outside this repository, set:

```powershell
$env:PGKT_PROCESSED_DIR = "D:\path\to\processed"
```

The configuration and output directories are resolved relative to the repository root, so
no other path configuration is required.

### Building processed data with the ETL

Place raw datasets under `data/raw/` (or set `PGKT_RAW_DIR`):

```text
data/raw/
├── junyi/logs/junyi_ProblemLog_original.csv
├── junyi/exercises/junyi_Exercise_table.csv
├── assist12/logs/assistments_2012_2013.csv
├── ednet/kt3/u*.csv
└── ednet/contents/questions.csv
```

Then run from the repository root:

```powershell
python -m src.etl junyi
python -m src.etl assist12
python -m src.etl ednet
python -m src.etl seq --dataset junyi
python -m src.etl seq --dataset assist12
python -m src.etl seq --dataset ednet_kt3
```

Or run everything with `python -m src.etl all`. Outputs are written to `data/processed/`
(`PGKT_PROCESSED_DIR` overrides the target directory); manifests are stored under
`data/processed/_meta/`.

---

## 5. Reproducing the experiments

Run all commands **from the repository root** (the directory containing `src/` and
`outputs/`). The final JSON files shipped in `outputs/` can be compared with newly
generated ones. Running an experiment overwrites its corresponding JSON; back up the
shipped results first if you want to keep them.

```powershell
python -m src.model.PGKT.exp_p0 --platform junyi
python -m src.model.PGKT.exp_m1 --platform junyi
python -m src.model.PGKT.exp_m2 --platform junyi
python -m src.model.PGKT.exp_m3 --platform junyi
python -m src.model.PGKT.exp_m4 --platform junyi
python -m src.model.PGKT.exp_m5 --platform junyi
python -m src.model.PGKT.exp_m6 --platform junyi
python -m src.model.PGKT.exp_m7 --platform junyi
```

Replace `junyi` with `assist12` or `ednet` for the other two platforms. Use
`--smoke` for a small-scale pipeline check (writes a `*_smoke.json` artifact), and
`--no-cache` to force recomputation.

`exp_m3` also writes two derived deliverables:

- `curves_<platform>.json` — per-KC gain curves;
- `deploy_<platform>.json` — per-KC deployment cards (profile-MLE parameters).

### Result file map

| File | Content | Analysis |
|---|---|---|
| `p0_<platform>.json` | S1 boundary diagnostics, gain-channel validity T1–T4, δ, negative evidence | 4.1–4.2 |
| `negative_<platform>.json` | BKT τ boundary share and HLR half-life | 4.9 |
| `exp_m1_<platform>.json` | Main table: NLL / ECE / Brier / AUC by bucket, paired intervals | 4.3 |
| `exp_m2_<platform>.json` | Ablation A1–A10 | 4.4 |
| `exp_m3_<platform>.json` | Identifiability, monotonicity/concavity, GCE, fixed forms, half-split | 4.5 |
| `exp_m4_<platform>.json` | Reliability, calibration slopes, paired ECE, isotonic re-comparison | 4.6 |
| `exp_m5_<platform>.json` | Decomposition stability, probes, partial correlations, occlusion | 4.6 |
| `exp_m6_<platform>.json` | Differential gain, cold start, coverage bands, α perturbation | 4.7 |
| `exp_m7_<platform>.json` | Budget replay (all KCs / identifiable KCs) and concavity checks | 4.8 |
| `curves_<platform>.json` | Per-KC gain curves and identification status | 4.5 |
| `deploy_<platform>.json` | Per-KC deployment cards (G1, n90, GCE) | 5.3 |
| `profile_surface_junyi.json` | Per-KC profile-likelihood surface (Junyi; auxiliary) | 4.5 |
| `gridcheck_<platform>.json`, `s1grid2x2_<platform>.json` | Auxiliary α-grid robustness checks | — |

Auxiliary files (`profile_surface_junyi.json`, `gridcheck_*`, `s1grid2x2_*`) are shipped
for completeness but are not regenerated by the entry points in this package;
`s1grid2x2` is available for assist12 and ednet only.

### Reproducibility notes

- Random seeds are fixed: `data.seed` is set in `config/model.yaml`; the S1, S2, and
  backbone seeds are defined in the `DEFAULTS` of `src/model/PGKT/config.py`.
- Confidence intervals use user–KC block bootstrap (`eval.n_boot = 2000`).
- The non-inferiority bound δ is computed once from the validation-set N3 rows as
  0.2 × [NLL(BKT-f) − NLL(seq-cov)] and clipped to `eval.delta_bounds`; the resulting
  value is frozen before the main experiments.
- Result caches are keyed by configuration and data fingerprint. They are not shipped;
  the first run will create `outputs/cache/`. Caches may be deleted safely.
- The shipped `p0_*`, `negative_*`, `exp_m1_*` … `exp_m7_*`, `curves_*`, and `deploy_*`
  JSON files are the final readings of the study; rerunning the corresponding entry
  points from the same processed data and configuration reproduces them. The auxiliary
  files listed above are not regenerated by this package.

---

## 6. Data licences and citation

The three datasets are publicly available academic datasets and remain subject to their
original licences. In particular, the Junyi dataset must not be used for commercial
purposes. If you use this code or the datasets, please cite:

- Chang, H.-S., Hsu, H.-J., & Chen, K.-T. (2015). *Modeling Exercise Relationships in
  E-Learning: A Unified Approach.* EDM 2015. (Junyi)
- Choi, Y., et al. (2020). *EdNet: A Large-Scale Hierarchical Dataset in Education.*
  AIED 2020. (EdNet)
- Feng, M., Heffernan, N., & Koedinger, K. (2009). *Addressing the Assessment Challenge
  with an Online System that Tutors as it Assesses.* UMUAI. (ASSISTments)

The code is provided for academic research and reproducibility. Please contact the
authors for reuse beyond this purpose.
