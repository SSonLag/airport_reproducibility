# Forecast Reconciliation for Daily Airport Movements

This repository accompanies *Forecast Reconciliation for Daily Airport Movements: The Value of Intermediate Aggregation Levels*. It contains the inputs and code to replay the main MinT-S comparison for 71 airports.

## Reproduce the main comparison

Install Python 3.11 or later and Git LFS, then run:

```sh
git lfs install
git clone https://github.com/SSonLag/airport_reproducibility.git
cd airport_reproducibility
git lfs pull
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The default command follows the manuscript's main comparison. It evaluates ETS, SARIMA, Ridge, Lasso, XGBoost, LSTM, Linear, NLinear, DLinear, OLinear, and TimeMixer in manuscript order under Minimal, +State, +Region, and Full.

To replay a single model and composition, run:

```sh
python reproduce.py --model DLinear --composition full
```

Use `--help` to see the available selections. The forecast loader, reconciliation, and evaluation code are in `src/`.

The script verifies input checksums, applies the archived reconciliation matrices to the saved base forecasts, checks coherence, and compares 176 WAPE values with the archived results. It writes `work/mint_s_wape.csv` for 11 models, four hierarchy compositions, and two levels (Airport and Total). The evaluation covers 153 weekly origins in 2023–2025 and 35 in January–September 2026.

`data/` contains forecasts, observations, reconciliation matrices, and geographic mappings. `results/` contains reference results, uncertainty summaries, and CSVs for the manuscript tables. The replay starts from saved predictions and matrices. Model training, uncertainty estimation, and figure generation are outside its scope.

Traffic observations are from [EUROCONTROL Airport Traffic](https://ansperformance.eu/reference/dataset/airport-traffic/).
