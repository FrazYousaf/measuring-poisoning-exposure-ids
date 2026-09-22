# Dataset setup

The dataset is not redistributed with this repository.

| File | Expected rows | Role |
|---|---:|---|
| `NF-ToN-IoT-v3.csv` | 27,520,260 | Primary benchmark, poisoning-budget sweep, and replay retention audit |

Dataset record: The University of Queensland, **NF-ToN-IoT-v3**, DOI `10.48610/44d7c5e`.

For local execution:

```bash
export GAIDS_DATA_ROOT=/path/to/datasets
export GAIDS_OUTPUT_ROOT=/path/to/output
```

The notebooks and scripts recursively search `GAIDS_DATA_ROOT` for `NF-ToN-IoT-v3.csv`.

On Kaggle, attach the dataset under `/kaggle/input`.
