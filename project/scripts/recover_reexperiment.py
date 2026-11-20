#!/usr/bin/env python3
"""Recover two failed airport Test panels without retraining completed models.

OLinear uses complete original test_predictions.csv files, with overlap checks.
ARIMA preserves the Validation-selected order and retries only numerical
initialization failures with approximate-diffuse state initialization.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import warnings

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.tsa.arima.model import ARIMA

from src.module.common import source, wape, write_json
from src.reexperiment import make_context, load_data, evaluate
from src.module import MODELS


def save_panel(ctx, name, data, ids, prediction, audit):
    folder = ctx.output / "forecasts" / name
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "airport_test.npz"
    actual = data["actual_test"][ids]
    score = wape(actual, prediction)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, actual=actual, prediction=prediction,
                            target_dates=data["test"]["Y_dates"][ids], channels=np.array(data["channels"]))
    temporary.replace(path)
    write_json(folder / "airport_test_audit.json", {"model": name, "level": "airport", "split": "test",
               "wape_pct": score, "origins": len(ids), "data_sources": data["sources"], **audit})
    print(f"Recovered {name}: airport Test WAPE={score:.6f}", flush=True)


def recover_olinear(ctx, data, ids):
    expected_dates = data["test"]["Y_dates"][ids]
    origins = pd.DatetimeIndex(expected_dates[:, 0])
    columns = ["origin_date", "lead", "node_id"]
    wanted = pd.MultiIndex.from_product([origins, range(1, 29), data["channels"]], names=columns)
    predictions, audits = [], []
    for seed in ctx.seeds:
        folder = ctx.root / f"outputs/forecasting/low_rank_mint_extension_training/full/olinear/airport/olinear/seed_{seed}"
        path = folder / "test_predictions.csv"
        full = pd.read_csv(path, parse_dates=["origin_date", "target_date"]).rename(columns={"airport": "node_id"})
        if full.duplicated(columns).any():
            raise ValueError(f"Duplicate full predictions: {path}")
        if set(full.node_id) != set(data["channels"]):
            raise ValueError("Full saved prediction node IDs differ")
        full = full.set_index(columns).reindex(wanted)
        actual = full.actual.to_numpy().reshape(len(ids), 28, len(data["channels"]))
        if not np.allclose(actual, data["actual_test"][ids], atol=.02, rtol=1e-6):
            raise ValueError("Full saved actuals differ")
        if not np.array_equal(full.target_date.to_numpy().reshape(len(ids), 28, -1)[:, :, 0], expected_dates):
            raise ValueError("Full saved target dates differ")
        old_path = ctx.root / f"outputs/forecasting/low_rank_mint_extension/full/olinear/airport/seed_{seed}/oos_predictions.csv"
        old = pd.read_csv(old_path, parse_dates=["origin_date", "target_date"]).set_index(columns)
        overlap = full.reindex(old.index)
        if not np.allclose(overlap.forecast, old.forecast, atol=1e-10, rtol=1e-12):
            raise ValueError("Original training predictions do not match saved Phase B predictions")
        prediction = full.forecast.to_numpy().reshape(actual.shape)
        if not np.isfinite(prediction).all():
            raise ValueError("Missing/non-finite full OLinear predictions")
        predictions.append(prediction)
        audits.append({"seed": seed, "overlap_rows": len(old), "overlap_max_abs_gap": float(np.abs(overlap.forecast - old.forecast).max()),
                       "sources": [source(path), source(old_path), source(folder / "run_config.json")]})
    save_panel(ctx, "olinear", data, ids, np.mean(predictions, axis=0),
               {"action": "reuse_complete_original_training_test_predictions", "seeds": audits,
                "checkpoint_replay_mismatch": "Not bypassed by a relaxed tolerance; full original saved forecasts were recovered instead."})


def fit_one(history, order, i, j):
    failure = None
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            result = ARIMA(history, order=order).fit()
        except np.linalg.LinAlgError as exc:
            failure = str(exc)
            model = ARIMA(history, order=order)
            model.initialize_approximate_diffuse()
            result = model.fit()
        prediction = np.maximum(np.asarray(result.forecast(28)), 0)
    if prediction.shape != (28,) or not np.isfinite(prediction).all():
        raise ValueError(f"Invalid ARIMA prediction at origin={i} node={j}")
    audit = {"origin_index": i, "node_index": j, "approximate_diffuse_retry": failure is not None,
             "initial_error": failure, "converged": bool(result.mle_retvals.get("converged", False)),
             "warnings": sorted(set(type(w.message).__name__ for w in captured))}
    return i, j, prediction, audit


def recover_arima(ctx, data, ids):
    selected_path = ctx.output / "models/arima/airport/selection.json"
    order = tuple(json.loads(selected_path.read_text())["order"])
    xd = data["test"]["X_dates"][ids]
    histories = data["values"].loc[pd.DatetimeIndex(xd.reshape(-1))].to_numpy().reshape(len(ids), 364, len(data["channels"]))
    dates = data["test"]["Y_dates"][ids]
    output = np.full((len(ids), 28, len(data["channels"])), np.nan)
    cache = ctx.output / "recovery/arima_airport_test"
    cache.mkdir(parents=True, exist_ok=True)
    counts = np.zeros(len(ids), dtype=int)
    audits = [[] for _ in ids]
    pending = []
    for i in range(len(ids)):
        path = cache / f"origin_{i:03d}.npz"
        audit_path = path.with_suffix(".json")
        if path.exists() and audit_path.exists():
            with np.load(path) as saved:
                if (not np.array_equal(saved["dates"], dates[i]) or not np.array_equal(saved["order"], order)
                        or not np.array_equal(saved["history"], histories[i])):
                    raise ValueError("ARIMA recovery cache does not match inputs")
                output[i] = saved["prediction"]
            counts[i] = len(data["channels"])
            audits[i] = json.loads(audit_path.read_text())
        else:
            pending.extend((i, j) for j in range(len(data["channels"])))
    print(f"ARIMA: order={order}; {len(pending)} fits pending; workers={ctx.workers}", flush=True)
    results = Parallel(n_jobs=ctx.workers, return_as="generator_unordered")(
        delayed(fit_one)(histories[i, :, j], order, i, j) for i, j in pending)
    for i, j, prediction, audit in results:
        output[i, :, j] = prediction
        counts[i] += 1
        audit["origin_date"] = str(pd.Timestamp(dates[i, 0]).date())
        audit["node_id"] = data["channels"][j]
        audits[i].append(audit)
        if counts[i] == len(data["channels"]):
            path = cache / f"origin_{i:03d}.npz"
            with path.with_suffix(".tmp").open("wb") as stream:
                np.savez_compressed(stream, prediction=output[i], dates=dates[i], order=order, history=histories[i])
            path.with_suffix(".tmp").replace(path)
            write_json(path.with_suffix(".json"), sorted(audits[i], key=lambda row: row["node_index"]))
            done = int(np.sum(counts == len(data["channels"])))
            print(f"ARIMA airport Test: {done}/{len(ids)} origins complete", flush=True)
            write_json(ctx.output / "recovery_status.json", {"status": "running", "model": "arima", "completed_origins": done, "total_origins": len(ids)})
    flat_audits = [a for rows in audits for a in rows]
    write_json(cache / "fit_audit.json", flat_audits)
    save_panel(ctx, "arima", data, ids, output, {"action": "retry_numerical_initialization_failures", "order": list(order),
               "fits": len(flat_audits), "diffuse_retry_count": sum(a["approximate_diffuse_retry"] for a in flat_audits),
               "nonconverged_count": sum(not a["converged"] for a in flat_audits),
               "fit_audit": str(cache / "fit_audit.json"), "sources": [source(selected_path)]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "olinear", "arima", "evaluate"), default="all")
    parser.add_argument("--legacy-root", type=Path, default=Path("/mnt/c/research/eurocontrol-airport-traffic-analysis"))
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/reexperiment_2026-11-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.seeds, args.device, args.batch_size, args.epochs, args.patience = [2021, 2022, 2023], "cpu", 32, 100, 10
    args.models = list(MODELS)
    ctx = make_context(args)
    if args.stage != "evaluate":
        data = load_data(ctx, "airport")
        ids = np.arange(0, len(data["test"]["X"]), 7)
        if args.stage in {"all", "olinear"}:
            recover_olinear(ctx, data, ids)
        if args.stage in {"all", "arima"}:
            recover_arima(ctx, data, ids)
        del data
    manifest = evaluate(ctx, args)
    write_json(ctx.output / "recovery_status.json", {"status": manifest["status"], "completed_models": manifest["completed_models"],
               "incomplete_models": manifest["incomplete_models"], "recovery_script": source(Path(__file__))})
    print(f"Evaluation status: {manifest['status']}; complete models={len(manifest['completed_models'])}", flush=True)
    return 0 if manifest["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
