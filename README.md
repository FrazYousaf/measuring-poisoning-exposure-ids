# Measuring Poisoning Exposure in Pseudo-Label Adaptive Intrusion Detection

This repository contains the implementation, executed notebook snapshots, and machine-readable artifacts supporting the paper **“Measuring Poisoning Exposure in Pseudo-Label Adaptive Intrusion Detection.”**

The release contains the experiments used by the manuscript:

1. **Five-seed primary benchmark** — static, clean-adaptive, and `rhoB=0.50` poisoned-adaptive evaluation under the frozen family-balanced replay and candidate-promotion configuration.
2. **Three-seed poisoning-budget sweep** — matched clean and `rhoB ∈ {0.10, 0.25, 0.50, 1.00}` branches under the same frozen protocol, including injected-family logging.
3. **Three-seed replay retention audit** — random attack replay versus family-balanced attack replay, used to justify the replay policy retained in the primary benchmark.

Earlier development experiments are intentionally excluded because they are not required to reproduce the manuscript evidence.

## Main results

| Condition | Attack recall | Attack F1 | FPR |
|---|---:|---:|---:|
| Static | 85.53% | 82.51% | 9.79% |
| Clean adaptive | 85.63% | 81.20% | 11.37% |
| Poisoned adaptive (`rhoB=0.50`) | 85.64% | 81.03% | 11.57% |

The non-Scanning sensitivity uses the same frozen predictions. Scanning remains in training, replay, adaptation, and the future stream; only final attack-side metric aggregation changes.

Across the five primary poisoned branches, 304,512 replacements are requested and 26,088 are realizable. Pooled exposure is 2.14% in the untrusted update batches, 0.171% in candidate training, and 0.157% among promoted candidates. Poisoned adaptation promotes 138/140 candidate opportunities.

The supporting three-seed budget sweep gives:

| `rhoB` | Requested | Realized | Request realization | Candidate exposure |
|---:|---:|---:|---:|---:|
| 0.10 | 36,716 | 3,915 | 10.66% | 0.043% |
| 0.25 | 91,581 | 9,437 | 10.30% | 0.103% |
| 0.50 | 183,551 | 16,505 | 8.99% | 0.181% |
| 1.00 | 364,012 | 27,394 | 7.53% | 0.300% |

All realized injected rows in the sweep are from the Scanning family.

## Repository layout

```text
.
├── README.md
├── requirements.txt
├── data/
├── configs/
├── src/
├── notebooks/
│   ├── runnable/
│   └── executed/
├── results/
│   ├── final_five_seed/
│   ├── exposure_harm_sweep/
│   └── replay_ablation/
├── paper_artifacts/
│   ├── tables/
│   ├── figures/
│   ├── PAPER_TO_REPOSITORY_MAP.md
│   └── evidence_manifest.csv
├── scripts/
└── provenance/
```

## Dataset

The dataset is not redistributed.

Required file:

```text
NF-ToN-IoT-v3.csv
```

Expected rows: **27,520,260**.

Dataset record: The University of Queensland, **NF-ToN-IoT-v3**, DOI `10.48610/44d7c5e`.

For local execution:

```bash
export GAIDS_DATA_ROOT=/path/to/datasets
export GAIDS_OUTPUT_ROOT=/path/to/output
```

On Kaggle, attach the dataset under `/kaggle/input`. The notebooks recursively locate `NF-ToN-IoT-v3.csv`.

## Environment

Install dependencies with:

```bash
pip install -r requirements.txt
```

The experiment code uses PyTorch only to detect CUDA availability; model training is performed with XGBoost. If CUDA is unavailable, execution falls back to CPU.

## Notebooks and source

### 1. Primary five-seed benchmark

- Runnable notebook: `notebooks/runnable/01_final_frozen_benchmark.ipynb`
- Executed notebook with saved outputs: `notebooks/executed/01_final_frozen_benchmark_executed.ipynb`
- Plain Python version: `src/01_final_frozen_benchmark.py`
- Results: `results/final_five_seed/`

The benchmark uses seeds `42, 43, 44, 45, 46`, a class-stratified temporal `20/10/10/60` control, exact historical/future model-feature-vector overlap control, 100,000-flow windows, one update opportunity every five complete windows, fixed trusted replay, family-balanced attack replay, matched clean and `rhoB=0.50` branches, and frozen global/family promotion checks.

### 2. Poisoning-budget sweep

- Runnable notebook: `notebooks/runnable/03_exposure_harm_sweep.ipynb`
- Executed notebook with saved outputs: `notebooks/executed/03_exposure_harm_sweep_executed.ipynb`
- Plain Python version: `src/03_exposure_harm_sweep.py`
- Results: `results/exposure_harm_sweep/`

This experiment uses seeds `42, 43, 44` and repeats the frozen protocol for clean operation and poisoning budgets `rhoB ∈ {0.10, 0.25, 0.50, 1.00}`. It also records the true attack family of each realized injected row for offline analysis.

### 3. Replay retention audit

- Runnable notebook: `notebooks/runnable/02_family_balanced_replay_ablation.ipynb`
- Executed notebook with saved outputs: `notebooks/executed/02_family_balanced_replay_ablation_executed.ipynb`
- Plain Python version: `src/02_family_balanced_replay_ablation.py`
- Results: `results/replay_ablation/`

This audit compares random binary attack replay with family-balanced attack replay while holding the remaining update procedure fixed. It is used to justify the family-balanced replay policy retained in the primary benchmark.

## Executed notebook snapshots

The `notebooks/executed/` directory contains saved cell outputs from the completed runs. The corresponding `notebooks/runnable/` versions contain the same experiment logic with outputs cleared for rerunning.

## Paper artifacts

Regenerate manuscript tables and data-driven figures from the committed CSV files:

```bash
python scripts/make_paper_artifacts.py
```

The manuscript-to-evidence mapping is documented in:

```text
paper_artifacts/PAPER_TO_REPOSITORY_MAP.md
```

## Validation

Run:

```bash
python scripts/validate_repository.py
```

The validator checks source/notebook syntax, verifies that executed notebooks contain saved outputs without execution errors, and checks the principal manuscript values against the committed machine-readable artifacts.

## Ground-truth use

Future labels are not used by the adaptive defender for pseudo-label admission, candidate fitting, or promotion. They are used only by the offline evaluator and controlled recorded-flow poisoning simulator to construct the experimental poison and measure outcomes.

## Reproducibility note

The non-Scanning sensitivity artifacts were recomputed from saved per-family counts after correcting label-case normalization in that reporting-only view. Training, model predictions, poisoning, candidate promotion, and the full-evaluation results are unchanged.
