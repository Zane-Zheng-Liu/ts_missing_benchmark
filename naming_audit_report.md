# Naming Audit Report — TS-Missing-Bench Forecasting Data

**Date:** 2026-06-19  
**Scope:** `dataset/forecasting/` (read-only audit; no files renamed or moved)  
**Data root:** `dataset/forecasting/`

This report proposes a **normalized naming convention** for the missing-data time-series forecasting benchmark, based on the current on-disk layout (`not_missing/`, `original/`, `preprocess_missing/`).

---

## Executive summary

| Area | Current state | Recommendation |
|------|---------------|----------------|
| Missing types | Mostly `snake_case`; one PascalCase outlier (`Irregular_missing`) | All lowercase `snake_case` |
| Missing ratios | Consistent `ratio_<float>` | Keep; document full set including `0.05`, `0.9` |
| Imputation dirs | Mixed case + hyphen (`GP-VAE_imputation`) | Lowercase `snake_case`, no hyphens |
| Dataset files | Mixed PascalCase / lowercase | Lowercase slugs in paths; keep original stems in metadata |
| Block missing | Extra nesting (`block_missing/row_missing`) | Flatten to `row_missing` / `subsequence_missing` at type level |

**Completeness (verified):** 12 datasets × 18 scenarios × 13 variants (1 without + 12 imputed) = **2,808 CSV files**, all present.

---

## 1. Current folder naming patterns

### 1.1 Top-level under `dataset/forecasting/`

| Path | Role | Pattern |
|------|------|---------|
| `original/` | Raw source CSVs | `{DatasetName}.csv` (16 files) |
| `not_missing/` | Clean baseline for synthetic missing injection | `{DatasetName}.csv` (12 files) |
| `preprocess_missing/` | Missing + imputed artifacts | `{Method}_imputation/` or `without_imputation/` |
| `dataset_with_natural_missing.zip` | Archive of 4 natural-missing datasets | lowercase + underscores |

### 1.2 `preprocess_missing/` layout (mirrored across all 13 top-level dirs)

```text
preprocess_missing/
├── without_imputation/
│   ├── point_missing/ratio_{r}/{Dataset}_{r}.csv
│   ├── block_missing/
│   │   ├── row_missing/ratio_{r}/{Dataset}_{r}.csv
│   │   └── subsequence_missing/ratio_{r}/{Dataset}_{r}.csv
│   └── Irregular_missing/Main_Experimental_73/ratio_{r}/{Dataset}_{r}.csv
├── zero_imputation/          # same relative tree as without_imputation
├── Mean_imputation/
├── Linear_imputation/
├── Ffill_imputation/
├── KNN_imputation/
├── MICE_imputation/
├── MF_imputation/
├── BRITS_imputation/
├── SAITS_imputation/
├── CSDI_imputation/
├── GP-VAE_imputation/
└── rGAIN_imputation/
```

**Pattern rules (current):**

- **Missing type folders:** lowercase `snake_case`, except `Irregular_missing` (PascalCase `I`).
- **Ratio folders:** `ratio_` + numeric tag (`0.05`, `0.1`, `0.3`, …) — no zero-padding.
- **Leaf CSVs:** `{dataset_stem}_{ratio_tag}.csv` (ratio duplicated in path and filename).
- **Imputation roots:** `{Name}_imputation` suffix; case varies by method.
- **Intermediate dirs:** `block_missing` (parent only), `Main_Experimental_73` (irregular scenario label).

### 1.3 Base dataset filenames (stems)

| Location | Count | Examples |
|----------|-------|----------|
| `original/` | 16 | `ETTh1`, `Solar`, `Covid-19`, `electricity`, `PhysioNet2012`, `Air_Quality` |
| `not_missing/` | 12 | Same as pipeline datasets (no PhysioNet / Air_Quality / Human_Activity) |
| Pipeline CSVs | 12 | Covid-19, electricity, ETTh1, ETTh2, ETTm1, ETTm2, exchange_rate, national_illness, NN5, Solar, traffic, weather |

### 1.4 Missing types and ratios (on disk today)

| Current path segment | Scenarios | Ratios |
|----------------------|-----------|--------|
| `point_missing/` | 72 CSVs / method | `ratio_0.05`, `ratio_0.1`, `ratio_0.3`, `ratio_0.5`, `ratio_0.7`, `ratio_0.9` |
| `block_missing/row_missing/` | 48 | `ratio_0.1`, `ratio_0.3`, `ratio_0.5`, `ratio_0.7` |
| `block_missing/subsequence_missing/` | 48 | same |
| `Irregular_missing/Main_Experimental_73/` | 48 | same |

**Total:** 18 scenario leaves × 12 datasets = **216** files per top-level method directory.

### 1.5 Related code / tooling names (not on disk but coupled)

| Artifact | Naming |
|----------|--------|
| Missing generators | `generate_point.py`, `generate_block_row.py`, `generate_block_subsequence.py`, `generate_irregular_73.py` |
| Imputation scripts | `Zero_imputation.py`, `Mean_imputation.py`, …, `GP-VAE_imputation.py`, `Matrix_Factorization_imputation.py` (→ output `MF_imputation/`) |
| Planned package layout | `benchmark_data/{slug}/missing/{type}/ratio_{r}/data.csv` (`organize_benchmark_data.py`) |
| Exp benchmark imputers | `zero`, `mean`, `linear`, `forward_fill` (not `Ffill`) |

---

## 2. Recommended standard names — missing types & ratios

### 2.1 Missing types (canonical)

Use **lowercase `snake_case`**. Flatten block variants; drop redundant parents.

| Current on disk | Recommended standard | Notes |
|-----------------|----------------------|-------|
| `point_missing/` | **`point_missing`** | No change |
| `block_missing/row_missing/` | **`row_missing`** | Drop `block_missing/` parent in normalized tree |
| `block_missing/subsequence_missing/` | **`subsequence_missing`** | Same |
| `Irregular_missing/Main_Experimental_73/` | **`irregular_missing`** | Lowercase; fold `Main_Experimental_73` into metadata (`mix_ratio: "73_27"`) |

Optional alias in metadata for backward compatibility:

```json
"legacy_path": "Irregular_missing/Main_Experimental_73/ratio_0.1/Covid-19_0.1.csv"
```

### 2.2 Missing ratios (canonical)

Keep the prefix **`ratio_`** + **minimal decimal string** (no trailing zeros unless needed for disambiguation).

| Scenario family | Recommended ratio dirs |
|-----------------|------------------------|
| Point missing | `ratio_0.05`, `ratio_0.1`, `ratio_0.3`, `ratio_0.5`, `ratio_0.7`, `ratio_0.9` |
| Row / subsequence / irregular | `ratio_0.1`, `ratio_0.3`, `ratio_0.5`, `ratio_0.7` |

**User-specified core set (subset of point + block families):**

- `ratio_0.1`
- `ratio_0.3`
- `ratio_0.5`
- `ratio_0.7`

**Additional (point only, already on disk):** `ratio_0.05`, `ratio_0.9`.

**Rules:**

- Do **not** use `ratio_01` or `ratio_10pct`.
- Float in metadata: `0.1`, not `"10%"`.
- Filename should not duplicate ratio if leaf dir is canonical → prefer `data.csv` inside `ratio_0.1/` (see §5).

---

## 3. Imputation methods — current vs standardized

All imputation **directory names** should become **lowercase `snake_case`**, no hyphens, single consistent suffix policy.

| Current directory | Recommended standard | Script file (current) | Exp / API alias |
|-------------------|----------------------|------------------------|-----------------|
| `without_imputation` | **`without_imputation`** | (missing generators) | N/A (missing-only) |
| `zero_imputation` | **`zero_imputation`** | `Zero_imputation.py` | `zero` |
| `Mean_imputation` | **`mean_imputation`** | `Mean_imputation.py` | `mean` |
| `Ffill_imputation` | **`ffill_imputation`** | `Ffill_imputation.py` | `forward_fill` |
| `Linear_imputation` | **`linear_imputation`** | `Linear_imputation.py` | `linear` |
| `KNN_imputation` | **`knn_imputation`** | `KNN_imputation.py` | `knn` |
| `MICE_imputation` | **`mice_imputation`** | `MICE_imputation.py` | `mice` |
| `MF_imputation` | **`matrix_factorization_imputation`** | `Matrix_Factorization_imputation.py` | `matrix_factorization` |
| `SAITS_imputation` | **`saits_imputation`** | `SAITS_imputation.py` | `saits` |
| `CSDI_imputation` | **`csdi_imputation`** | `CSDI_imputation.py` | `csdi` |
| `rGAIN_imputation` | **`rgain_imputation`** | `rGAIN_imputation.py` | `rgain` |
| `BRITS_imputation` | **`brits_imputation`** | `BRITS_imputation.py` | `brits` |
| `GP-VAE_imputation` | **`gp_vae_imputation`** | `GP-VAE_imputation.py` | `gp_vae` |

**Short slug (for `benchmark_data/.../imputed/.../{method}/`):**

| Standard directory | Short slug |
|--------------------|------------|
| `without_imputation` | *(not under imputed/)* |
| `zero_imputation` | `zero` |
| `mean_imputation` | `mean` |
| `ffill_imputation` | `ffill` |
| `linear_imputation` | `linear` |
| `knn_imputation` | `knn` |
| `mice_imputation` | `mice` |
| `matrix_factorization_imputation` | `matrix_factorization` |
| `saits_imputation` | `saits` |
| `csdi_imputation` | `csdi` |
| `rgain_imputation` | `rgain` |
| `brits_imputation` | `brits` |
| `gp_vae_imputation` | `gp_vae` |

---

## 4. Names that may cause path or script issues

### 4.1 Case sensitivity

| Issue | Risk | Mitigation |
|-------|------|------------|
| `Irregular_missing` vs `irregular_missing` | Linux/macOS CI breaks if code assumes lowercase | Standardize to lowercase |
| `Mean_imputation` vs `mean_imputation` | Cross-platform glob / string compare | Lowercase all method dirs |
| `Solar.csv` vs `solar.csv` | Case-sensitive FS confusion | Dataset **slug** always lowercase in paths |
| `rGAIN` vs `RGAIN` | Import / CLI typos | Standardize to `rgain` |

### 4.2 Special characters

| Issue | Example | Risk |
|-------|---------|------|
| **Hyphen in dataset** | `Covid-19.csv`, `Covid-19_0.1.csv` | Shell glob, some URL parsers | Use slug `covid_19` in paths; keep display name in metadata |
| **Hyphen in method dir** | `GP-VAE_imputation` | Invalid or awkward as Python identifier | Rename to `gp_vae_imputation` |
| **Underscore + acronym mix** | `MF_imputation` vs full name | Ambiguity vs `Matrix_Factorization_imputation.py` | One canonical long name + short slug |
| **Spaces** | None in current paths | Would break shells / URLs | **Never use spaces** in paths |

### 4.3 Path depth & redundant segments

| Issue | Current | Problem |
|-------|---------|---------|
| Extra parent | `block_missing/row_missing/` | Type name split across two levels |
| Scenario label in path | `Main_Experimental_73` | Long, mixed case; belongs in metadata |
| Ratio in path **and** filename | `ratio_0.1/ETTh1_0.1.csv` | Redundant; error-prone when renaming ratios |

### 4.4 Backslashes vs forward slashes

- Repo uses **forward slashes** in Python (`pathlib`) — portable.
- Windows logs may show `\`; scripts should always use `Path` / `/` internally.
- No literal backslash in folder names (good).

### 4.5 Semantic / cross-module mismatches

| Current | Elsewhere | Issue |
|---------|-----------|-------|
| `not_missing/` | historical `zero_missing/` in old docs | Onboarding confusion |
| `without_imputation/` | historical typo `mithout_imputation/` | Fixed in code; not on disk |
| `Ffill_imputation/` | exp `forward_fill` | Same method, different strings |
| `MF_imputation/` | script `Matrix_Factorization_imputation.py` | Name split |
| `original/` vs `not_missing/` | both “source” depending on stage | Document: `not_missing` = clean for synthetic missing |

### 4.6 Datasets outside the 216-scenario grid

These exist under `original/` only (no `preprocess_missing` tree):

- `Air_Quality.csv`
- `Human_Activity.csv`
- `PhysioNet2012.csv`
- `PhysioNet2019.csv`

Normalize as **`air_quality`**, **`human_activity`**, **`physionet2012`**, **`physionet2019`** if added to the package layout.

---

## 5. Recommended final structure (normalized, not applied)

Two layers: **legacy** (current, unchanged until migration) and **target** (normalized).

### 5.1 Target data root (recommended)

```text
benchmark_data/                          # or dataset/forecasting/v2/
  {dataset_slug}/                        # e.g. etth1, covid_19, solar
    original/
      data.csv                           # from not_missing/ (clean baseline)
    source/
      raw.csv                            # optional: from original/ if different
    missing/
      {missing_type}/                    # point_missing | row_missing | ...
        ratio_{r}/
          data.csv
          mask.csv
          metadata.json
    imputed/
      {missing_type}/
        ratio_{r}/
          {method_slug}/                 # e.g. gp_vae, mean, matrix_factorization
            data.csv
            metadata.json
```

### 5.2 Mapping: current → target (examples)

| Current | Target |
|---------|--------|
| `not_missing/ETTh1.csv` | `benchmark_data/etth1/original/data.csv` |
| `preprocess_missing/without_imputation/point_missing/ratio_0.1/ETTh1_0.1.csv` | `benchmark_data/etth1/missing/point_missing/ratio_0.1/data.csv` |
| `preprocess_missing/GP-VAE_imputation/.../ETTh1_0.1.csv` | `benchmark_data/etth1/imputed/point_missing/ratio_0.1/gp_vae/data.csv` |
| `preprocess_missing/without_imputation/Irregular_missing/Main_Experimental_73/ratio_0.3/Covid-19_0.3.csv` | `benchmark_data/covid_19/missing/irregular_missing/ratio_0.3/data.csv` |

### 5.3 Dataset slug table (recommended)

| Current stem | `{dataset_slug}` |
|--------------|------------------|
| Covid-19 | `covid_19` |
| electricity | `electricity` |
| ETTh1 | `etth1` |
| ETTh2 | `etth2` |
| ETTm1 | `ettm1` |
| ETTm2 | `ettm2` |
| exchange_rate | `exchange_rate` |
| national_illness | `national_illness` |
| NN5 | `nn5` |
| Solar | `solar` |
| traffic | `traffic` |
| weather | `weather` |
| Air_Quality | `air_quality` |
| Human_Activity | `human_activity` |
| PhysioNet2012 | `physionet2012` |
| PhysioNet2019 | `physionet2019` |

### 5.4 Normalized scenario inventory (unchanged semantics)

| `{missing_type}` | `{ratio_*}` folders | # datasets | CSVs / method |
|------------------|---------------------|------------|---------------|
| `point_missing` | 0.05, 0.1, 0.3, 0.5, 0.7, 0.9 | 12 | 72 |
| `row_missing` | 0.1, 0.3, 0.5, 0.7 | 12 | 48 |
| `subsequence_missing` | 0.1, 0.3, 0.5, 0.7 | 12 | 48 |
| `irregular_missing` | 0.1, 0.3, 0.5, 0.7 | 12 | 48 |

**Per dataset:** 18 scenarios × (1 without + 12 imputed) = **234 files** in target layout (18 × 13), matching current **216 + 216×12** file count across dirs.

### 5.5 Naming rules checklist (normative)

1. **Directories:** lowercase ASCII, `snake_case`, no spaces, no hyphens.
2. **Files:** fixed names `data.csv`, `mask.csv`, `metadata.json` inside leaf dirs.
3. **Ratios:** directory `ratio_{float}`; float matches metadata field `ratio`.
4. **Methods:** lowercase slug; long form ends with `_imputation` only at top-level legacy dirs.
5. **Metadata:** preserve legacy paths, original dataset display names, seeds, and scenario labels (`Main_Experimental_73`).
6. **Do not rename** `dataset/forecasting/` in place until migration scripts and downstream loaders are updated.

---

## Appendix A — Current vs recommended (quick reference)

| Category | Current | Recommended |
|----------|---------|-------------|
| Irregular type | `Irregular_missing/Main_Experimental_73` | `irregular_missing` |
| Row block | `block_missing/row_missing` | `row_missing` |
| Subsequence block | `block_missing/subsequence_missing` | `subsequence_missing` |
| GP-VAE | `GP-VAE_imputation` | `gp_vae_imputation` / slug `gp_vae` |
| Mean | `Mean_imputation` | `mean_imputation` |
| MF | `MF_imputation` | `matrix_factorization_imputation` |
| Leaf CSV | `{Dataset}_{ratio}.csv` | `data.csv` |
| Clean baseline dir | `not_missing/` | `original/data.csv` inside package |

---

## Appendix B — Tools already aligned with this convention

| Tool | Alignment |
|------|-----------|
| `organize_benchmark_data.py` | Maps to `benchmark_data/{slug}/missing/{type}/ratio_{r}/` |
| `generate_masks.py` | Expects `.../missing/{type}/ratio_{r}/data.csv` |

Legacy `dataset/forecasting/preprocess_missing/` remains **source of truth** until a formal migration is executed.

---

*End of report. No files were renamed or moved during this audit.*
