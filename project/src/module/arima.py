"""Rolling ARIMA with convergence-gated Validation selection and Test fits."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from .common import wape, write_json, source
from .numerical import PROTOCOL, fit_arima_converged


def one(history, order, i, j):
    try:
        prediction, audit = fit_arima_converged(history, order)
        return i, j, prediction, audit
    except RuntimeError as exc:
        return i, j, None, {"status": "failed", "converged": False, "error": str(exc)}


def rolling(histories, order, workers, cache, dates, channels):
    # Legacy imports prepend their repository to sys.path. Spawned workers
    # must import this package, rather than that repository's src/module.py.
    local_root = str(Path(__file__).resolve().parents[2])
    if local_root in sys.path:
        sys.path.remove(local_root)
    sys.path.insert(0, local_root)
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    n, _, nodes = histories.shape
    output = np.full((n, 28, nodes), np.nan)
    audits = [[] for _ in range(n)]
    counts = np.zeros(n, dtype=int)
    pending, failures = [], []
    for i in range(n):
        path, audit_path = cache / f"origin_{i:03d}.npz", cache / f"origin_{i:03d}.json"
        if path.exists() and audit_path.exists():
            with np.load(path) as z:
                if (str(z["protocol"]) != PROTOCOL or not np.array_equal(z["order"], order)
                        or not np.array_equal(z["history"], histories[i])
                        or not np.array_equal(z["dates"], dates[i]) or not np.array_equal(z["channels"], channels)):
                    raise ValueError(f"ARIMA numerical cache input mismatch: {path}")
                output[i] = z["prediction"]
            audits[i] = json.loads(audit_path.read_text())
            if len(audits[i]) != nodes or not all(a["converged"] for a in audits[i]):
                raise ValueError("ARIMA cache contains unconverged fits")
            counts[i] = nodes
        else:
            pending.extend((i, j) for j in range(nodes))
    print(f"ARIMA {cache.name}: {len(pending)} fits pending, order={order}", flush=True)
    results = Parallel(n_jobs=workers, return_as="generator_unordered")(
        delayed(one)(histories[i, :, j], order, i, j) for i, j in pending)
    for i, j, prediction, audit in results:
        audit.update(origin_index=i, node_index=j, origin_date=str(pd.Timestamp(dates[i, 0]).date()), node_id=channels[j])
        audits[i].append(audit)
        counts[i] += 1
        if prediction is None:
            failures.append(audit)
        else:
            output[i, :, j] = prediction
        if counts[i] == nodes and all(a["converged"] for a in audits[i]):
            path = cache / f"origin_{i:03d}.npz"
            with path.with_suffix(".tmp").open("wb") as stream:
                np.savez_compressed(stream, prediction=output[i], history=histories[i], dates=dates[i],
                                    order=order, channels=channels, protocol=PROTOCOL)
            path.with_suffix(".tmp").replace(path)
            write_json(path.with_suffix(".json"), sorted(audits[i], key=lambda a: a["node_index"]))
            done = int(np.sum(counts == nodes))
            if done % 10 == 0 or done == n:
                print(f"ARIMA {cache.name}: {done}/{n} origins processed", flush=True)
    flat = [a for rows in audits for a in rows]
    write_json(cache / "fit_audit.json", flat)
    if failures:
        write_json(cache / "failed_fits.json", failures)
        raise RuntimeError(f"ARIMA has {len(failures)} unresolved fits; see {cache / 'failed_fits.json'}")
    if not np.isfinite(output).all():
        raise RuntimeError("Incomplete ARIMA output")
    summary = {"numerical_protocol": PROTOCOL, "fits": len(flat), "unconverged_fits": 0,
        "constant_series": sum(a["status"] == "constant_series_exact" for a in flat),
        "max_score_per_observation": max(a["score_per_observation"] for a in flat),
        "retried_fits": sum(len(a["attempts"]) > 1 for a in flat), "fit_audit": str(cache / "fit_audit.json")}
    write_json(cache / "summary.json", summary)
    return output, summary


class Forecaster:
    name = "arima"

    def predict_level(self, ctx, level, data, ids, split="test"):
        folder = ctx.output / "models" / self.name / level
        folder.mkdir(parents=True, exist_ok=True)
        selected = folder / "selection.json"

        def predict(split_name, origin_indices, order):
            xd = data[split_name]["X_dates"][origin_indices]
            h = data["values"].loc[pd.DatetimeIndex(xd.reshape(-1))].to_numpy().reshape(len(origin_indices), 364, len(data["channels"]))
            dates = data[split_name]["Y_dates"][origin_indices]
            cache = folder / "fit_cache" / f"{split_name}_order_{'_'.join(map(str, order))}"
            return rolling(h, order, ctx.workers, cache, dates, data["channels"])

        if selected.exists():
            config = json.loads(selected.read_text())
            if config.get("numerical_protocol") != PROTOCOL:
                raise RuntimeError("Existing ARIMA cache predates convergence checks. Use a fresh output directory.")
            order = tuple(config["order"])
        else:
            vi = np.arange(0, len(data["validation"]["X"]), 7)
            rows = []
            for order in ((1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 1, 2)):
                p, audit = predict("validation", vi, order)
                score = wape(data["actual_validation"][vi], p)
                rows.append({"order": list(order), "validation_wape_pct": score, **audit})
            order = tuple(min(rows, key=lambda row: row["validation_wape_pct"])["order"])
            write_json(selected, {"order": list(order), "grid": rows, "seasonal": False,
                                  "numerical_protocol": PROTOCOL, "all_candidates_converged": True})
        p, audit = predict(split, ids, order)
        return p, {"action": "convergence_checked_rolling_arima", "order": list(order),
                   "sources": [source(selected)], **audit}
