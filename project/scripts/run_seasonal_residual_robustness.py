#!/usr/bin/env python3
"""Post-initial-results robustness using a seasonal-persistence residual target."""
import json
import os
from pathlib import Path
import sys
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import src.economic_experiment as E
from src.module.common import source, write_json, wape
from src.reexperiment import make_context
from scripts.economic_supplement import TimingInputs, reconciliation
from types import SimpleNamespace


def main():
    parent = ROOT / "outputs/economic_information_2026-11-02"
    output = parent / "seasonal_residual"
    output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((parent / "protocol.json").read_text())
    write_json(output / "protocol.json", {"role": "exploratory robustness added after initial Test result inspection",
        "daily_anchor": "last seven observed days repeated", "monthly_anchor": "same month of previous year",
        "target": "original standardized target minus standardized seasonal anchor",
        "information": ["history", "gdp_esi", "timing_only"], "hyperparameter_grid": "identical to initial controlled experiment",
        "sources": [source(Path(__file__))]})
    args = SimpleNamespace(legacy_root=Path("/mnt/c/research/eurocontrol-airport-traffic-analysis"), output_dir=output,
        device="cpu", workers=8, seeds=[2021, 2022, 2023], batch_size=32, epochs=100, patience=10)
    ctx = make_context(args)
    original_panel, original_inverse, original_design, original_sets = E.panel, E.inverse, E.information_design, E.INFORMATION

    def residual_panel(ctx, frequency):
        data = original_panel(ctx, frequency)
        season = 7 if frequency == "daily" else 12
        for s in data["splits"].values():
            horizon = s["actual"].shape[1]
            anchor = s["history"][:, -season + np.arange(horizon) % season, :]
            s["seasonal_anchor_scaled"] = anchor
            s["y"] = s["y"] - anchor.transpose(0, 2, 1).reshape(-1)
        return data

    def residual_inverse(prediction, data, split):
        anchor = split["seasonal_anchor_scaled"].transpose(0, 2, 1).reshape(-1)
        return original_inverse(np.asarray(prediction).reshape(-1) + anchor, data, split)

    def design(base, split, information, inputs, exposure, countries, output, frequency, name):
        if information == "timing_only":
            inputs = TimingInputs(inputs.directory)
            return original_design(base, split, "gdp_esi", inputs, exposure, countries, output / "timing_audit", frequency, name)
        return original_design(base, split, information, inputs, exposure, countries, output, frequency, name)

    try:
        E.panel, E.inverse, E.information_design = residual_panel, residual_inverse, design
        E.INFORMATION = ("history", "gdp_esi", "timing_only")
        E.run_forecasts(ctx, output, protocol)
        E.evaluate(ctx, output)
        reference_rows = []
        for frequency in ("daily", "monthly"):
            data = residual_panel(ctx, frequency)
            s = data["splits"]["test"]
            anchor = s["seasonal_anchor_scaled"] * data["scale"] + data["mean"]
            sl = ctx.hierarchy["level_slices"]["airport"]
            reference_rows.append({"frequency": frequency, "method": "seasonal_persistence",
                                   "wape_pct": wape(s["actual"][:, :, sl], anchor[:, :, sl])})
            np.savez_compressed(output / f"{frequency}_seasonal_reference.npz", prediction=anchor,
                                actual=s["actual"], target_dates=s["target_dates"])
        pd.DataFrame(reference_rows).to_csv(output / "seasonal_reference.csv", index=False)
        # The reconciliation helper appends timing_only to this list.
        E.INFORMATION = ("history", "gdp_esi")
        reconciliation(ctx, output)
    finally:
        E.panel, E.inverse, E.information_design, E.INFORMATION = original_panel, original_inverse, original_design, original_sets
    write_json(output / "completion.json", {"status": "complete", "conditions": 12,
        "interpretation": "exploratory post-initial-results seasonal residual robustness; not preregistered confirmation"})
    print("Seasonal-residual robustness finished", flush=True)


if __name__ == "__main__":
    main()
