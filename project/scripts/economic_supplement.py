#!/usr/bin/env python3
"""Timing-only controls, heterogeneity, and retrospective reconciliation."""
import argparse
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
from src.economic_data import EconomicInputs
from src.module.common import source, write_json, wape
from src.reexperiment import make_context, METHODS, choose


class TimingInputs(EconomicInputs):
    def regional_features(self, origins, buffer_days=14):
        gdp, esi, audit = super().regional_features(origins, buffer_days)
        gdp[:, :2] = 0
        esi[:, :2] = 0
        return gdp, esi, audit


def timing_control(ctx, output, protocol):
    old_sets, old_inputs = E.INFORMATION, E.EconomicInputs
    try:
        E.INFORMATION, E.EconomicInputs = ("timing_only",), TimingInputs
        E.run_forecasts(ctx, output, protocol)
    finally:
        E.INFORMATION, E.EconomicInputs = old_sets, old_inputs


def extras(ctx, output):
    airport = ctx.hierarchy["level_slices"]["airport"]
    s = ctx.hierarchy["summing_matrix"]
    country_positions = np.argmax(s[ctx.hierarchy["level_slices"]["state"]].T, axis=1)
    countries = ctx.hierarchy["level_nodes"]["state"]
    dates = pd.DatetimeIndex(ctx.hierarchy["dates"])
    train = (dates >= "2016-01-01") & (dates <= "2021-12-31")
    sizes = np.asarray(ctx.hierarchy["bottom_values"])[train].mean(0)
    quartiles = pd.qcut(sizes, 4, labels=["Q1_small", "Q2", "Q3", "Q4_large"]).astype(str)
    rows = []
    for frequency in ("daily", "monthly"):
        for family in E.FAMILIES:
            folder = output / "forecasts" / frequency / family
            with np.load(folder / "history/test.npz") as z:
                actual, baseline = z["actual"][:, :, airport], z["prediction"][:, :, airport]
            with np.load(folder / "gdp_esi/test.npz") as z:
                augmented = z["prediction"][:, :, airport]
            with np.load(folder / "timing_only/test.npz") as z:
                timing = z["prediction"][:, :, airport]
            length = 4 if frequency == "daily" else 6
            for control_name, control in (("history", baseline), ("timing_only", timing)):
                rows.append({"frequency": frequency, "family": family, "analysis": "timing_control",
                    "group": control_name, "baseline_wape": wape(actual, control), "augmented_wape": wape(actual, augmented),
                    **E.gain_interval(actual, control, augmented, length)})
            for group in sorted(set(quartiles)):
                selected = quartiles == group
                rows.append({"frequency": frequency, "family": family, "analysis": "training_size_quartile", "group": group,
                    "airports": int(selected.sum()), "baseline_wape": wape(actual[:, :, selected], baseline[:, :, selected]),
                    "augmented_wape": wape(actual[:, :, selected], augmented[:, :, selected]),
                    **E.gain_interval(actual[:, :, selected], baseline[:, :, selected], augmented[:, :, selected], length)})
            for i, country in enumerate(countries):
                selected = country_positions == i
                rows.append({"frequency": frequency, "family": family, "analysis": "country", "group": country,
                    "airports": int(selected.sum()), "baseline_wape": wape(actual[:, :, selected], baseline[:, :, selected]),
                    "augmented_wape": wape(actual[:, :, selected], augmented[:, :, selected]),
                    "improvement_pp": wape(actual[:, :, selected], baseline[:, :, selected]) - wape(actual[:, :, selected], augmented[:, :, selected])})
            audit = json.loads((output / "information_audit" / f"{frequency}_gdp_esi_test.json").read_text())
            retained = np.array([not a["esi"]["prior_snapshot_after_withdrawal"] for a in audit["traces"]])
            rows.append({"frequency": frequency, "family": family, "analysis": "exclude_withdrawal_carry", "group": "noncarry_origins",
                "baseline_wape": wape(actual[retained], baseline[retained]), "augmented_wape": wape(actual[retained], augmented[retained]),
                **E.gain_interval(actual[retained], baseline[retained], augmented[retained], length)})
            for block in ((4, 8, 13) if frequency == "daily" else (6, 9, 12)):
                rows.append({"frequency": frequency, "family": family, "analysis": "block_sensitivity", "group": str(block),
                             **E.gain_interval(actual, baseline, augmented, block)})
            coverage = json.loads((output / "information_audit" / f"{frequency}_country_revised_test_coverage.json").read_text())
            eligible_country = np.asarray(coverage["coverage"]).all(0)
            eligible_airport = eligible_country[country_positions]
            with np.load(folder / "country_revised/test.npz") as z:
                national = z["prediction"][:, :, airport]
            rows.append({"frequency": frequency, "family": family, "analysis": "national_gdp_matched_coverage", "group": "all_test_origins_covered",
                "airports": int(eligible_airport.sum()), "countries": int(eligible_country.sum()),
                "baseline_wape": wape(actual[:, :, eligible_airport], baseline[:, :, eligible_airport]),
                "augmented_wape": wape(actual[:, :, eligible_airport], national[:, :, eligible_airport]),
                **E.gain_interval(actual[:, :, eligible_airport], baseline[:, :, eligible_airport], national[:, :, eligible_airport], length)})
    pd.DataFrame(rows).to_csv(output / "supplementary_analyses.csv", index=False)


def reconciliation(ctx, output):
    from types import SimpleNamespace
    sup, h = ctx.sup, ctx.hierarchy
    original_groups = dict(sup.DESIGN.HORIZON_GROUPS)
    all_rows, choices, level_rows = [], [], []
    for frequency in ("daily", "monthly"):
        horizon = 28 if frequency == "daily" else 6
        groups = {"h1_7": (1, 7), "h8_14": (8, 14), "h15_21": (15, 21), "h22_28": (22, 28)} if frequency == "daily" else {
            "m1_2": (1, 2), "m3_4": (3, 4), "m5_6": (5, 6)}
        sup.DESIGN.HORIZON_GROUPS = groups
        values = pd.DataFrame(h["bottom_values"], index=pd.DatetimeIndex(h["dates"]))
        if frequency == "monthly":
            values = values.resample("MS").sum()
        bottom = values.loc["2023-01-01":"2026-03-31"].to_numpy()
        total = bottom.sum(1)
        tdgsa = (bottom / total[:, None]).mean(0)
        tdgsa /= tdgsa.sum()
        tdgsf = bottom.sum(0) / bottom.sum()
        structural, _ = sup.nseries_projection(h["summing_matrix"])
        fixed = {"Bottom-Up": sup.bottom_up_projection(h["summing_matrix"], h["level_slices"]["airport"]),
            "TDGSA": sup.fixed_projection(h["summing_matrix"], tdgsa, 0),
            "TDGSF": sup.fixed_projection(h["summing_matrix"], tdgsf, 0), "NSeries": structural}
        for family in E.FAMILIES:
            for info in (*E.INFORMATION, "timing_only"):
                folder = output / "forecasts" / frequency / family / info
                with np.load(folder / "test.npz") as z:
                    actual, base, dates = z["actual"], z["prediction"], z["target_dates"]
                nodes = actual.shape[-1]
                index = pd.DataFrame({"origin_date": np.repeat(dates[:, 0], horizon), "target_date": dates.reshape(-1),
                                      "lead": np.tile(np.arange(1, horizon + 1), len(actual))})
                panel = SimpleNamespace(actual=actual.reshape(-1, nodes), base_forecast=base.reshape(-1, nodes),
                    sample_index=index, summing_matrix=h["summing_matrix"], level_slices=h["level_slices"],
                    level_nodes=h["level_nodes"], airport_slice=h["level_slices"]["airport"])
                args = SimpleNamespace(target_condition_number=1e10, benchmark_repeats=1)
                mask = np.ones(len(index), dtype=bool)
                optimal, cov = sup.grouped_optimal_projections(args, panel, mask)
                ix, y, pred, audit = sup.method_forecasts(args, panel, mask, optimal, fixed)
                pred["Base"] = panel.base_forecast
                sl = panel.airport_slice
                fixed_best = choose({m: wape(y[:, sl], pred[m][:, sl]) for m in METHODS})
                assembled = np.empty_like(y)
                for lead in range(1, horizon + 1):
                    sel = ix.lead.eq(lead).to_numpy()
                    chosen = choose({m: wape(y[sel, sl], pred[m][sel, sl]) for m in METHODS})
                    assembled[sel] = pred[chosen][sel]
                    choices.append({"frequency": frequency, "family": family, "information": info, "horizon": lead, "method": chosen})
                pred["Test-best fixed"] = pred[fixed_best]
                pred["Test-best horizon"] = assembled
                for method, p in pred.items():
                    gap = float(np.abs(p - p[:, sl] @ panel.summing_matrix.T).max())
                    if method != "Base" and not np.allclose(p, p[:, sl] @ panel.summing_matrix.T, atol=1e-6, rtol=1e-8):
                        raise RuntimeError("Economic reconciliation is incoherent")
                    all_rows.append({"frequency": frequency, "family": family, "information": info, "method": method,
                        "wape_pct": wape(y[:, sl], p[:, sl]), "max_coherence_gap": gap,
                        "fit_split": "test", "selection_split": "test", "best_fixed_method": fixed_best})
                    for level, level_slice in panel.level_slices.items():
                        level_rows.append({"frequency": frequency, "family": family, "information": info, "method": method,
                                           "level": level, "wape_pct": wape(y[:, level_slice], p[:, level_slice])})
                dest = output / "reconciliation" / frequency / family / info
                dest.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dest / "forecasts.npz", actual=y, **pred)
                cov.to_csv(dest / "test_covariance.csv", index=False)
                write_json(dest / "audit.json", {"fit_split": "test", "selection_split": "test", "groups": groups, **audit})
                print("Reconciled", frequency, family, info, flush=True)
    sup.DESIGN.HORIZON_GROUPS = original_groups
    pd.DataFrame(all_rows).to_csv(output / "reconciliation_accuracy.csv", index=False)
    pd.DataFrame(choices).to_csv(output / "reconciliation_choices.csv", index=False)
    pd.DataFrame(level_rows).to_csv(output / "reconciliation_levels.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs/economic_information_2026-11-02")
    args = p.parse_args()
    args.legacy_root = Path("/mnt/c/research/eurocontrol-airport-traffic-analysis")
    args.device, args.workers, args.seeds, args.batch_size, args.epochs, args.patience = "cpu", 8, [2021, 2022, 2023], 32, 100, 10
    ctx = make_context(args)
    output = args.output_dir.resolve()
    protocol = json.loads((output / "protocol.json").read_text())
    timing_control(ctx, output, protocol)
    extras(ctx, output)
    reconciliation(ctx, output)
    write_json(output / "supplement_complete.json", {"status": "complete", "controlled_conditions": 28,
        "timing_only_control": True, "reconciliation_fit_split": "test", "script": source(Path(__file__))})


if __name__ == "__main__":
    main()
