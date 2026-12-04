# TS-Missing-Bench

Time-series forecasting benchmark under **missing historical observations**.

This repository provides a unified protocol, data pipeline, model adapters, and
training/evaluation entry points for comparing forecasting models when the lookback
window contains missing values (synthetic missingness and natural missingness).

The design is inspired by [TFB](https://github.com/decisionintelligence/TFB), adapted
to missing-data forecasting rather than a generic forecasting suite.

> **Scope of this README.** Commands below are taken from files that exist in this
> repository. This project does **not** ship one-click installers for third-party
> official model code, does **not** redistribute those upstream trees in Git, and does
> **not** claim bit-for-bit reproduction of every completed experiment on a fresh clone
> without additional local setup (especially S4M).

---

## Contents

- [Project layout](#project-layout)
- [Environment](#environment)
- [Supported models](#supported-models)
- [Third-party models (`external/`)](#third-party-models-external)
- [Data preparation](#data-preparation)
- [Training and evaluation](#training-and-evaluation)
- [Third-party sources and attribution](#third-party-sources-and-attribution)
- [Reproduction limits](#reproduction-limits)
- [Tests](#tests)

---

## Project layout

| Path | Role |
|------|------|
| [`ts_missing_benchmark/`](ts_missing_benchmark/) | Core package: data loading/splitting, missingness helpers, imputation utilities, forecasting adapters, training helpers, evaluation |
| [`ts_missing_benchmark/baselines/`](ts_missing_benchmark/baselines/) | In-repo forecasting model implementations used by most adapters |
| [`ts_missing_benchmark/forecasting/adapters/`](ts_missing_benchmark/forecasting/adapters/) | Per-model adapters (in-repo baselines and official `external/` imports) |
| [`config/`](config/) | Benchmark YAML: experiment rules, model groups, training hyperparameters, adapter defaults |
| [`scripts/`](scripts/) | CLI entry points; see [`scripts/README.md`](scripts/README.md) |
| [`scripts/benchmark/`](scripts/benchmark/) | Run-list generation, training, evaluation, experiment helpers |
| [`data_provider/`](data_provider/) | Offline preprocess → missing injection → batch imputation |
| [`characteristics_extractor/`](characteristics_extractor/) | Dataset characteristic computation → `dataset/forecasting/METADATA.csv` |
| [`tests/`](tests/) | Unit / adapter tests |
| [`dataset/`](dataset/) | Local raw and derived CSVs (**not tracked** by Git; see `.gitignore`) |
| [`outputs/`](outputs/), [`logs/`](logs/), [`checkpoints/`](checkpoints/) | Generated run artifacts (**not tracked**) |
| [`external/`](external/) | Local clones of official third-party model repos (**not tracked**; required only for five models) |
| [`models/`](models/), [`layers/`](layers/), [`utils/`](utils/) | Placeholder directories only; forecasting code lives under `ts_missing_benchmark/` |

Primary configs (repository root):

- `config/benchmark_missing_forecasting.yaml` — experiment / RQ rules
- `config/model_groups.yaml` — model inventory and group membership
- `config/model_training.yaml` — shared training protocol and per-model settings
- `config/model_adapters.yaml` — adapter hyperparameters / `repo_root` paths
- `config/s4m_training.yaml` — S4M official-script training wrapper settings

---

## Environment

From the repository root:

```bash
pip install -r requirements.txt
```

For CUDA-enabled PyTorch used by GPU imputers (BRITS, SAITS, CSDI, GP-VAE, rGAIN),
follow the comments in `requirements-pytorch-cuda.txt`:

```bash
pip install -r requirements-pytorch-cuda.txt
pip install -r requirements.txt
```

Individual third-party official repositories may require **additional** packages
beyond `requirements.txt`. See [Third-party models (`external/`)](#third-party-models-external).

---

## Supported models

Model IDs and group membership follow `config/model_groups.yaml`.

### Missing-aware forecasting models

These models can consume lookback values with NaNs / observed masks
(`preprocess_missing/.../without_imputation/` or natural-missing CSVs):

| ID | Display name | Implementation |
|----|--------------|----------------|
| `channel_tokenformer` | Channel TokenFormer | `ts_missing_benchmark/baselines/` |
| `astg` | ASTGI | `ts_missing_benchmark/baselines/` |
| `moses` | MOSES | `ts_missing_benchmark/baselines/` |
| `timeperceiver` | TimePerceiver | `ts_missing_benchmark/baselines/` |
| `ode_rnn` | ODE-RNN | `ts_missing_benchmark/baselines/` |
| `s4m` | S4M | Official code under `external/S4M/s4m` |

### Non-missing forecasting models

These models expect imputed numeric inputs from
`preprocess_missing/{method}_imputation/` (or clean `not_missing/` where applicable):

| ID | Display name | Implementation |
|----|--------------|----------------|
| `patchtst` | PatchTST | `ts_missing_benchmark/baselines/` |
| `itransformer` | iTransformer | `ts_missing_benchmark/baselines/` |
| `timesnet` | TimesNet | `ts_missing_benchmark/baselines/` |
| `dlinear` | DLinear | `ts_missing_benchmark/baselines/` |
| `timemixer` | TimeMixer | `ts_missing_benchmark/baselines/` |
| `softs` | SOFTS | `ts_missing_benchmark/baselines/` |
| `mixlinear` | MixLinear | `ts_missing_benchmark/baselines/` |
| `srsnet` | SRSNet | `ts_missing_benchmark/baselines/` |
| `timebridge` | TimeBridge | `ts_missing_benchmark/baselines/` |
| `vpnet` | VPNet | `ts_missing_benchmark/baselines/` |
| `phat` | PHAT | `ts_missing_benchmark/baselines/` |
| `sempo` | SEMPO | Official code under `external/SEMPO` |
| `condygnet` | ConDyGNet | Official code under `external/ConDyGNet` |
| `cgtfra` | CGTFra | Official code under `external/Consistent-CGTFra/CGTFra` |
| `timees` | TimeES | Official code under `external/TimeES` |

Training hyperparameters for the shared protocol are in `config/model_training.yaml`
(chronological **7:1:2** splits, seed **2026**, horizon **96**, validation-MSE early
stopping, plus model-specific overrides). S4M training uses the official script via
`scripts/benchmark/train_s4m.py` and `config/s4m_training.yaml`.

---

## Third-party models (`external/`)

Five models import official upstream code at runtime via `sys.path` (see adapters and
`config/model_adapters.yaml`). Those trees are **not** stored in this GitHub repository.
You must place them under `external/` locally.

| Model ID | Official repository | Local directory expected by this project | Pinned commit (full SHA) |
|----------|---------------------|------------------------------------------|--------------------------|
| `condygnet` | https://github.com/constli67/ConDyGNet | `external/ConDyGNet` | `ceecffbd0b5ebb72efc34217e01bb3b038003c5c` |
| `cgtfra` | https://github.com/05Pikachu24/Consistent-CGTFra | `external/Consistent-CGTFra` (adapter uses `.../CGTFra`) | `7a4a49023cb59013ca9462388c05663cc8abfd17` |
| `s4m` | https://github.com/WINTERWEEL/S4M | `external/S4M` (adapter / trainer use `.../s4m`) | `a718823addd3606e763dfc261174e0135b2535f4` |
| `sempo` | https://github.com/mala-lab/SEMPO | `external/SEMPO` | `59233d113f8e47fc32402ef8f371298a4d71fb21` |
| `timees` | https://github.com/wwy155/TimeES | `external/TimeES` | `cdb476741c3b32f76c9474d7351a524b68bee7bf` |

The SHAs above are the commits used by the completed benchmark runs documented for
this project. Prefer these exact revisions when setting up a **new** machine.

### Important: existing `external/` vs fresh install

**If `external/<name>` already exists** (including the directories used for the finished
experiments on this machine):

- Do **not** delete the directory.
- Do **not** run `git reset --hard`, `git clean`, or forced `git checkout` that would
  discard local work.
- Do **not** re-clone on top of the existing tree.
- Optionally verify the recorded commit (read-only):

```bash
# Linux / macOS / Git Bash / PowerShell (from repository root)
git -C external/ConDyGNet rev-parse HEAD
git -C external/Consistent-CGTFra rev-parse HEAD
git -C external/S4M rev-parse HEAD
git -C external/SEMPO rev-parse HEAD
git -C external/TimeES rev-parse HEAD
```

If `HEAD` already matches the pinned SHA, leave the tree alone—even if
`git status` shows local modifications (required for S4M / TimeES; see below).

**Only if the directory is missing** should you clone and check out the pinned commit.

### Fresh install commands (directory must not already exist)

Commands work the same on Windows (PowerShell or Git Bash) and Linux, as long as
`git` is on `PATH`. Run them from the **repository root**.

#### ConDyGNet → `external/ConDyGNet`

```bash
git clone https://github.com/constli67/ConDyGNet.git external/ConDyGNet
git -C external/ConDyGNet checkout ceecffbd0b5ebb72efc34217e01bb3b038003c5c
```

- Adapter default: `repo_root: external/ConDyGNet`.
- Follow the upstream repository’s own environment notes after clone. This benchmark
  does not ship a separate ConDyGNet requirement pin beyond importing the official
  `models/` / `layers/` tree.

#### Consistent-CGTFra → `external/Consistent-CGTFra`

```bash
git clone https://github.com/05Pikachu24/Consistent-CGTFra.git external/Consistent-CGTFra
git -C external/Consistent-CGTFra checkout 7a4a49023cb59013ca9462388c05663cc8abfd17
```

- Adapter default: `repo_root: external/Consistent-CGTFra/CGTFra` (the **`CGTFra/`**
  subdirectory, not the monorepo root).
- The CGTFra adapter requires **`torch-dct`** (`FrequencyMaskResample`). Upstream
  `CGTFra/requirements.txt` also lists other packages (PyTorch, einops, etc.); install
  what you need without casually replacing a working CUDA PyTorch build.
- Training config for this benchmark uses official-style CAL settings documented in
  `config/model_training.yaml` / `config/model_adapters.yaml` (`Lambda: 1.0`,
  `loss_type: kl`).

#### S4M → `external/S4M`

```bash
git clone https://github.com/WINTERWEEL/S4M.git external/S4M
git -C external/S4M checkout a718823addd3606e763dfc261174e0135b2535f4
```

- Adapter / `config/s4m_training.yaml` expect `external/S4M/s4m`.
- Upstream documents a Conda environment file at `external/S4M/s4m/environment.yaml`.
  The S4M adapter error path also points users at that file.
- **A clean checkout of the pinned commit is not sufficient to reproduce the S4M
  experiments already run for this benchmark.** The working tree used for those runs
  includes **local adaptations** (not redistributed as patches or source dumps here).
  Required behavioural adaptations (by file):

  | File (under `external/S4M/`) | Purpose of the local adaptation |
  |------------------------------|----------------------------------|
  | `s4m/data_provider/data_loader.py` | Allow `Dataset_Custom4` to load benchmark CSVs whose names do not match upstream absolute `/home/project/S4M/...` path tables; align target column handling and keep the “true” twin table column order consistent when no separate clean twin exists. |
  | `s4m/experiments/exp_pretrain1.py` | Warm up the memory bank whenever representations are empty (not only on epoch 0 / first batch), matching upstream memory reset behaviour during training. |
  | `s4m/run.py` | If `d_var` is unset for a custom dataset, set `d_var` from `enc_in` so channel counts from this project’s training wrapper are valid. |

  Reproducing completed S4M results therefore requires either the already-adapted local
  tree from the experiment machine, or carefully re-applying equivalent behaviour
  yourself. This repository intentionally does **not** vendor S4M source or ship a
  patch file.

#### SEMPO → `external/SEMPO`

```bash
git clone https://github.com/mala-lab/SEMPO.git external/SEMPO
git -C external/SEMPO checkout 59233d113f8e47fc32402ef8f371298a4d71fb21
```

- Adapter default: `repo_root: external/SEMPO`.
- Upstream provides `external/SEMPO/requirements.txt` and an `LICENSE` file
  (**Apache License 2.0** in that upstream tree). Install dependencies as needed for
  importing `models` / `layers`. Upstream clones may also contain example datasets or
  checkpoints under the SEMPO tree; they are part of that project, not of this
  benchmark’s Git history.

#### TimeES → `external/TimeES`

```bash
git clone https://github.com/wwy155/TimeES.git external/TimeES
git -C external/TimeES checkout cdb476741c3b32f76c9474d7351a524b68bee7bf
```

- Adapter default: `repo_root: external/TimeES`, with `backbone: linear` in
  `config/model_adapters.yaml` (deterministic forecasting path used here).
- Upstream `external/TimeES/requirements.txt` lists packages such as
  `torch_timeseries`, `gluonts`, and others. Top-level imports in the upstream
  `TimeES` model module pull optional PatchTST / iTransformer backbone modules that
  depend on that stack even when this benchmark selects the **linear** backbone.
- The experiment machine’s local tree adapts `src/models/TimeES.py` so those backbones
  are imported **lazily** (only when a non-linear backbone is selected). That keeps the
  linear configuration usable without loading unused backbone modules.
- **Alternative (not verified in this project):** installing the full upstream
  dependency set (including packages required by those backbone modules) might allow a
  **clean** pinned checkout to import with `backbone: linear` without the local lazy-import
  change. That alternative has **not** been validated here; do not treat it as a
  guaranteed reproduction path.

---

## Data preparation

Offline layout (see also [`data_provider/README.md`](data_provider/README.md)):

```text
dataset/forecasting/original/
        → (preprocess) → not_missing/
        → (missing/)   → preprocess_missing/without_imputation/
        → (imputation/)→ preprocess_missing/{method}_imputation/
```

Benchmark runs use `not_missing/`, `dataset_with_natural_missing/`, and
`preprocess_missing/` as runtime sources. `original/` is retained as an offline
source/archive for preprocessing reproducibility.

Datasets and derived registries live under `dataset/` and are **gitignored**. After
preparing or changing local data, rebuild the registry from the repository root:

```bash
python build_existing_data_registry.py
```

Dataset characteristic metadata:

```bash
python characteristics_extractor/build_metadata.py
```

Example missingness / imputation entry points (from repository root):

```bash
python data_provider/missing/generate_point.py
python data_provider/imputation/Zero_imputation.py
python data_provider/imputation/GP-VAE_imputation.py --device cuda --overwrite
```

Experiments load data through `LocalDataSource` and
`dataset/forecasting/DATA_REGISTRY.csv`.

---

## Training and evaluation

Validate configs and expand the run list (does not train):

```bash
python scripts/benchmark/sanity_check_benchmark_config.py
python scripts/benchmark/generate_run_list.py
```

This writes under `outputs/benchmark_run_lists/` (local, gitignored).

Train checkpoints with the shared trainer (see `config/model_training.yaml` and
CLI help for flags):

```bash
python scripts/benchmark/train_forecasters.py --experiment-ids exp_1 exp_2 --device cuda
```

S4M uses the official training script wrapper:

```bash
python scripts/benchmark/train_s4m.py
```

(See `scripts/benchmark/train_s4m.py --help` and `config/s4m_training.yaml` for
dataset / lookback / device options.)

Evaluation / pipeline utilities (see [`scripts/README.md`](scripts/README.md)):

```bash
python scripts/benchmark/evaluate_model.py
python scripts/benchmark/run_pipeline.py
python scripts/run_benchmark.py --data-set-name rq2 --model-name dlinear mixlinear
```

The shared trainer records checkpoints in `checkpoints/` (gitignored), including
manifest metadata such as `checkpoints/forecasting_manifest.csv` when training has
been run. Formal evaluation expects trained checkpoints; debugging-only flags such as
`--allow-untrained` are documented in the relevant script CLIs.

Additional experiment helpers (`run_exp4.py`, `run_exp6.py`, publication table
builders, progress reports, etc.) live under `scripts/benchmark/` and are intended for
the experiment grids defined in `config/`.

---

## Third-party sources and attribution

### Official trees under `external/` (not vendored in this Git repo)

| Component | Upstream |
|-----------|----------|
| ConDyGNet | https://github.com/constli67/ConDyGNet |
| CGTFra | https://github.com/05Pikachu24/Consistent-CGTFra |
| S4M | https://github.com/WINTERWEEL/S4M |
| SEMPO | https://github.com/mala-lab/SEMPO (upstream tree includes Apache-2.0 `LICENSE`) |
| TimeES | https://github.com/wwy155/TimeES |

Please cite the corresponding papers when using those methods. Upstream GitHub license
metadata is incomplete for several of these repositories (no SPDX license reported for
ConDyGNet, Consistent-CGTFra, S4M, and TimeES at the time of writing). Treat
redistribution and derivative publication carefully and follow each upstream project’s
terms.

### In-repo baselines (`ts_missing_benchmark/baselines/`)

Several adapters use compact implementations under `ts_missing_benchmark/baselines/`.
File headers document intended sources where available, for example:

| Baseline | Stated upstream / reference in code headers |
|----------|-----------------------------------------------|
| TimeBridge | https://github.com/Hank0626/TimeBridge |
| SRSNet | https://github.com/decisionintelligence/SRSNet |
| MixLinear | https://github.com/aitianma/MixLinear |
| VPNet | https://github.com/iuaku/VPNet |
| SOFTS | https://github.com/Secilia-Cxy/SOFTS (noted in `config/model_adapters.yaml`) |
| DLinear / PatchTST / iTransformer / TimesNet / TimeMixer / others | Paper-oriented implementations described in each `model.py` header |

Some upstream projects publish clear OSI licenses (e.g. TimeBridge and SRSNet report
MIT on GitHub); others do not list a license in GitHub metadata. This benchmark
repository does not assert license rights beyond what those upstream projects grant.

---

## Reproduction limits

Please read these limits before expecting a fresh clone to match completed runs:

1. **Data, checkpoints, logs, and result tables are not in Git** (`dataset/`,
   `checkpoints/`, `outputs/`, `logs/`, transfer archives). You need the prepared data
   and trained weights (or must regenerate them).
2. **Five models require local `external/` clones** at the pinned commits above. There
   is no automated setup script in this repository.
3. **S4M:** pinned upstream commit **plus** local adaptations described above are
   required for parity with completed S4M experiments. A clean official clone alone is
   **not** enough.
4. **TimeES:** the experiment setup uses `backbone: linear` with a local lazy-import
   adaptation. Installing extra upstream dependencies instead of that adaptation is an
   **unverified** alternative.
5. **Hardware / PyTorch builds** differ across machines; CUDA index pins in
   `requirements-pytorch-cuda.txt` are environment-specific comments, not a guarantee
   for every GPU.
6. This README does **not** claim complete one-click installation or full reproduction
   of every model and experiment for arbitrary new environments.

---

## Tests

From the repository root:

```bash
python -m pytest tests/ -q
```

Some adapter tests exercise in-repo baselines only; models that import `external/`
require those directories to be present for import-time success.
