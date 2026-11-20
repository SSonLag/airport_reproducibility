#!/usr/bin/env python3
"""Run the locally prespecified controlled daily/monthly economic-information comparison."""
import argparse
import json
import os
from pathlib import Path
import sys
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.module.common import source, write_json
from src.reexperiment import make_context
from src.economic_experiment import INFORMATION, FAMILIES, run_forecasts, evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("all", "forecast", "evaluate"), default="all")
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs/economic_information_2026-11-02")
    args = p.parse_args()
    args.legacy_root = Path("/mnt/c/research/eurocontrol-airport-traffic-analysis")
    args.device, args.workers, args.seeds, args.batch_size, args.epochs, args.patience = "cpu", 8, [2021, 2022, 2023], 32, 100, 10
    ctx = make_context(args)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    protocol = {"economic_data_dir": str(ROOT / "dataset/economic_2026-11-02"),
        "information_sets": list(INFORMATION), "families": list(FAMILIES), "frequencies": ["daily", "monthly"],
        "macro_vintage_buffer_days": 14, "buffer_sensitivity_days": 30, "market_lag_days": 7,
        "national_revised_gdp_assumed_lag_days": 120, "model_selection": "2022 airport Validation WAPE",
        "train": ["2016-01-01", "2021-12-31"], "validation": ["2022-01-01", "2022-12-31"],
        "test": ["2023-01-01", "2026-03-31"], "bootstrap_repetitions": 2000,
        "daily_block_origins": 4, "monthly_block_origins": 6, "primary_tests": "gdp_esi pooled, two families x two frequencies; Holm four tests",
        "source_code": [source(ROOT / f) for f in ("src/economic_data.py", "src/economic_experiment.py")],
        "data": [source(path) for path in sorted((ROOT / "dataset/economic_2026-11-02/raw").glob("*"))]}
    path = output / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise RuntimeError("Protocol changed; preserve this run and use another output directory")
    write_json(path, protocol)
    if args.stage in ("all", "forecast"):
        run_forecasts(ctx, output, protocol)
    if args.stage in ("all", "evaluate"):
        evaluate(ctx, output)
        write_json(output / "completion.json", {"status": "completed", "conditions": 24,
            "interpretation": "retrospective controlled forecast comparison; regional vintages and revised-data sensitivity distinguished"})
    print("Economic-information experiment finished", flush=True)


if __name__ == "__main__":
    main()
