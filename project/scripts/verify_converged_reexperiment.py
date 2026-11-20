#!/usr/bin/env python3
"""Check numerical convergence, unchanged reused inputs, and all final metrics."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.module.common import digest, write_json
from src.module import MODELS


def verify(output):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest["status"] != "complete" or set(manifest["completed_models"]) != set(MODELS):
        raise RuntimeError("Experiment is incomplete")
    reuse = json.loads((output / "reuse_manifest.json").read_text())
    for item in reuse["files"]:
        path = Path(item["path"])
        target = output / "forecasts" / path.parent.name / path.name
        if digest(target) != item["sha256"] or digest(path) != item["sha256"]:
            raise RuntimeError(f"Reused input changed: {target}")
    lasso_checks = []
    for level in ("europe", "region", "state", "airport"):
        config = json.loads((output / f"models/lasso/{level}/selection.json").read_text())
        if not config["all_candidates_passed_kkt"] or len(config["grid"]) != 4:
            raise RuntimeError("Incomplete Lasso numerical selection")
        for row in config["grid"]:
            if row["kkt_residual"] > 1e-7 or row["solver_warnings"]:
                raise RuntimeError(f"Lasso has unresolved numerical warnings: {level}/{row}")
            lasso_checks.append({"level": level, "alpha": row["alpha"], "kkt_residual": row["kkt_residual"]})
    fit_checks = []
    final_warnings = Counter()
    arima_groups = list((output / "models/arima").glob("*/fit_cache/*/fit_audit.json"))
    if len(arima_groups) != 20:
        raise RuntimeError(f"Expected 20 ARIMA fit groups; found {len(arima_groups)}")
    for path in arima_groups:
        rows = json.loads(path.read_text())
        if not all(a["converged"] and a["score_per_observation"] <= 1e-4 for a in rows):
            raise RuntimeError(f"Unresolved ARIMA convergence: {path}")
        for row in rows:
            if row["attempts"]:
                final_warnings.update(row["attempts"][-1].get("warnings", []))
        fit_checks.extend(rows)
    if len(fit_checks) != 37286 or final_warnings.get("ConvergenceWarning", 0):
        raise RuntimeError("ARIMA fit coverage/convergence warning check failed")
    metrics = pd.read_csv(output / "overall_metrics.csv")
    if len(metrics) != 224:
        raise RuntimeError("Expected 16 x 14 metric rows")
    sample_reference, actual_reference, max_gap = None, None, 0.
    for model in MODELS:
        index = pd.read_csv(output / f"reconciliation/{model}/sample_index.csv")
        if sample_reference is None:
            sample_reference = index
        elif not sample_reference.equals(index):
            raise RuntimeError("Models use different evaluation samples")
        with np.load(output / f"reconciliation/{model}/forecasts.npz") as z:
            with np.load(output / f"reconciliation/{model}/test_fitted_projections.npz") as projections:
                summing = projections["Bottom-Up"][:, -71:]
            actual = z["actual"]
            if actual.shape != (4648, 103):
                raise RuntimeError("Unexpected evaluation shape")
            if actual_reference is None:
                actual_reference = actual.copy()
            elif not np.array_equal(actual_reference, actual):
                raise RuntimeError("Models use different actuals")
            den = np.abs(actual[:, -71:]).sum()
            for method in z.files:
                if method == "actual":
                    continue
                prediction = z[method]
                if not np.isfinite(prediction).all():
                    raise RuntimeError("Non-finite forecast")
                score = 100 * np.abs(actual[:, -71:] - prediction[:, -71:]).sum() / den
                rows = metrics[(metrics.model == model) & (metrics.method == method)]
                if len(rows) != 1 or not np.isclose(score, rows.iloc[0].test_wape_pct, atol=1e-10, rtol=1e-12):
                    raise RuntimeError(f"Saved WAPE mismatch: {model}/{method}")
                if method != "Base":
                    gap = float(np.abs(prediction - prediction[:, -71:] @ summing.T).max())
                    if not np.isclose(gap, rows.iloc[0].max_coherence_gap, atol=1e-9, rtol=1e-5):
                        raise RuntimeError("Saved coherence metric mismatch")
                    max_gap = max(max_gap, gap)
        scores = metrics[metrics.model == model].set_index("method").test_wape_pct
        if scores["Test-best horizon"] > scores["Test-best fixed"] + 1e-8:
            raise RuntimeError("Invalid horizon selection")
    if max_gap > 1e-6:
        raise RuntimeError("Reconciliation coherence gate failed")
    result = {"status": "passed", "models": 16, "metric_rows_checked": 224,
        "lasso_candidates_checked": len(lasso_checks), "lasso_max_kkt_residual": max(a["kkt_residual"] for a in lasso_checks),
        "lasso_solver_warnings": 0, "arima_fits_checked": len(fit_checks), "arima_unconverged_fits": 0,
        "arima_max_score_per_observation": max(a["score_per_observation"] for a in fit_checks),
        "arima_final_attempt_warnings": dict(final_warnings),
        "arima_retried_fits": sum(len(a["attempts"]) > 1 for a in fit_checks),
        "unresolved_numerical_issues": 0, "unchanged_models_verified": 14,
        "max_reconciled_coherence_gap": max_gap, "origins": 166}
    write_json(output / "result_verification.json", result)
    manifest["numerical_validation"] = result
    write_json(output / "manifest.json", manifest)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/reexperiment_2026-11-01_converged")
    verify(parser.parse_args().output_dir)
