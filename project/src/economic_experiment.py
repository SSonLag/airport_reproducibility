"""Controlled economic-information experiments on unchanged airport actuals."""
from dataclasses import dataclass
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler

from src.economic_data import EconomicInputs
from src.module.common import write_json, wape, source, digest

INFORMATION = ("history", "gdp", "gdp_esi", "macro_market", "country_revised", "gdp_esi_30d")
FAMILIES = ("pooled_ridge", "pooled_lightgbm")


@dataclass
class GramRidge:
    alpha: float
    coef_: np.ndarray
    intercept_: float
    normal_equation_score: float

    def predict(self, x):
        return np.asarray(x @ self.coef_).reshape(-1) + self.intercept_


def ridge_candidates(x, y):
    x = x.astype(float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    mean_x, mean_y = np.asarray(x.mean(axis=0)).ravel(), float(y.mean())
    gram = (x.T @ x).toarray() - n * np.outer(mean_x, mean_x)
    cross = np.asarray(x.T @ y).ravel() - n * mean_x * mean_y
    gram = (gram + gram.T) / 2
    for alpha in (1., 100., 10000.):
        coefficient = np.linalg.solve(gram + alpha * np.eye(gram.shape[0]), cross)
        score = float(np.max(np.abs(gram @ coefficient + alpha * coefficient - cross)) / n)
        if score > 1e-8 or not np.isfinite(coefficient).all():
            raise RuntimeError("Ridge normal-equation verification failed")
        yield {"alpha": alpha}, GramRidge(alpha, coefficient, mean_y - mean_x @ coefficient, score)


def panel(ctx, frequency):
    h = ctx.hierarchy
    frame = pd.DataFrame(h["all_values"], index=pd.DatetimeIndex(h["dates"]))
    if frequency == "monthly":
        frame = frame.resample("MS").sum()
    train = frame.loc["2016-01-01":"2021-12-31"].to_numpy()
    mean, scale = train.mean(0), train.std(0)
    scale[scale < 1e-12] = 1
    standardized = (frame.to_numpy() - mean) / scale
    length, horizon, stride = (364, 28, 7) if frequency == "daily" else (12, 6, 1)
    splits = {}
    for name, start, end in (("train", "2016-01-01", "2021-12-31"), ("validation", "2022-01-01", "2022-12-31"),
                             ("test", "2023-01-01", "2026-03-31")):
        candidates = np.flatnonzero((frame.index >= start) & (frame.index <= end))
        ids = candidates[(candidates >= length) & (candidates + horizon - 1 <= candidates[-1])][::stride]
        histories = np.stack([standardized[i - length:i] for i in ids])
        actual = np.stack([frame.iloc[i:i + horizon].to_numpy() for i in ids])
        dates = np.stack([frame.index[i:i + horizon].to_numpy() for i in ids])
        splits[name] = {"history": histories, "actual": actual, "target_dates": dates,
                        "origins": frame.index[ids], "y": ((actual - mean) / scale).transpose(0, 2, 1).reshape(-1)}
    return {"frequency": frequency, "splits": splits, "mean": mean, "scale": scale,
            "horizon": horizon, "frame": frame}


def baseline_design(split, frequency):
    history = split["history"]
    o, _, nodes = history.shape
    horizon = split["actual"].shape[1]
    lags = (1, 2, 3, 7, 14, 21, 28, 56, 84, 182, 364) if frequency == "daily" else (1, 2, 3, 6, 12)
    widths = (7, 28, 91, 364) if frequency == "daily" else (3, 6, 12)
    features = [history[:, -lag, :] for lag in lags]
    for width in widths:
        features.extend([history[:, -width:].mean(1), history[:, -width:].std(1)])
    width = 28 if frequency == "daily" else 3
    features.append(history[:, -width:].mean(1) - history[:, -2 * width:-width].mean(1))
    past = np.stack(features, axis=-1)
    dates = pd.DatetimeIndex(split["target_dates"].reshape(-1))
    calendar = [np.sin(2 * np.pi * dates.month / 12), np.cos(2 * np.pi * dates.month / 12)]
    if frequency == "daily":
        calendar += [np.sin(2 * np.pi * dates.dayofweek / 7), np.cos(2 * np.pi * dates.dayofweek / 7),
                     np.sin(2 * np.pi * dates.dayofyear / 365.25), np.cos(2 * np.pi * dates.dayofyear / 365.25)]
    calendar += [(dates - pd.Timestamp("2016-01-01")).days / 365.25,
                 np.tile(np.arange(1, horizon + 1) / horizon, o)]
    calendar = np.stack(calendar, axis=-1).reshape(o, horizon, -1)
    numeric = np.concatenate([np.repeat(past[:, :, None, :], horizon, axis=2),
                              np.broadcast_to(calendar[:, None, :, :], (o, nodes, horizon, calendar.shape[-1]))], axis=-1)
    node_codes = np.tile(np.repeat(np.arange(nodes), horizon), o)
    one_hot = sparse.csr_matrix((np.ones(len(node_codes), dtype=np.float32), (np.arange(len(node_codes)), node_codes)), shape=(len(node_codes), nodes))
    design = sparse.hstack([sparse.csr_matrix(numeric.reshape(len(node_codes), -1).astype(np.float32)), one_hot], format="csr")
    return design, node_codes


def country_exposure(ctx):
    h = ctx.hierarchy
    country_slice = h["level_slices"]["state"]
    ownership = h["summing_matrix"][country_slice].T
    train = (pd.DatetimeIndex(h["dates"]) >= "2016-01-01") & (pd.DatetimeIndex(h["dates"]) <= "2021-12-31")
    weight = np.asarray(h["bottom_values"])[train].mean(0)
    exposures = h["summing_matrix"] @ (ownership * weight[:, None])
    exposures /= exposures.sum(1, keepdims=True)
    return exposures.astype(np.float32)


def information_design(base, split, information, inputs, exposure, countries, output, frequency, name):
    if information == "history":
        return base
    o, horizon, nodes = split["actual"].shape
    buffer = 30 if information == "gdp_esi_30d" else 14
    gdp, esi, audit = inputs.regional_features(split["origins"], buffer)
    audit_path = output / "information_audit" / f"{frequency}_{information}_{name}.json"
    write_json(audit_path, {"recorded_vintage_buffer_days": buffer, "traces": audit})
    if information == "country_revised":
        by_country, coverage = [], []
        for origin in split["origins"]:
            data, present = inputs.national_features(origin, countries, 120)
            by_country.append(data); coverage.append(present)
        macro = np.einsum("nc,ock->onk", exposure, np.asarray(by_country))
        write_json(audit_path.with_name(audit_path.stem + "_coverage.json"), {
            "countries": countries, "origins": [str(t.date()) for t in split["origins"]],
            "coverage": coverage, "classification": "latest revised national GDP with assumed 120-day period-end lag; not real-time vintage"})
    else:
        global_macro = gdp if information == "gdp" else np.column_stack([gdp, esi])
        if information == "macro_market":
            global_macro = np.column_stack([global_macro, np.array([inputs.market_features(t) for t in split["origins"]])])
        macro = np.broadcast_to(global_macro[:, None, :], (o, nodes, global_macro.shape[-1]))
    origin_codes = np.repeat(np.arange(o), nodes * horizon)
    node_codes = np.tile(np.repeat(np.arange(nodes), horizon), o)
    flat = macro[origin_codes, node_codes].astype(np.float32)
    weights = sparse.csr_matrix(exposure)[node_codes]
    interactions = [weights.multiply(flat[:, k, None]) for k in range(flat.shape[-1])]
    return sparse.hstack([base, sparse.csr_matrix(flat), *interactions], format="csr", dtype=np.float32)


def inverse(prediction, data, split):
    actual = split["actual"]
    o, horizon, nodes = actual.shape
    prediction = np.asarray(prediction).reshape(o, nodes, horizon).transpose(0, 2, 1)
    return np.maximum(prediction * data["scale"] + data["mean"], 0)


def run_forecasts(ctx, output, protocol):
    inputs = EconomicInputs(protocol["economic_data_dir"])
    countries = ctx.hierarchy["level_nodes"]["state"]
    exposure = country_exposure(ctx)
    for frequency in ("daily", "monthly"):
        data = panel(ctx, frequency)
        base = {name: baseline_design(s, frequency)[0] for name, s in data["splits"].items()}
        write_json(output / f"{frequency}_panel.json", {"horizon": data["horizon"], "history": 364 if frequency == "daily" else 12,
            "origins": {name: len(s["origins"]) for name, s in data["splits"].items()},
            "target_minmax": {name: [str(s["target_dates"].min()), str(s["target_dates"].max())] for name, s in data["splits"].items()}})
        for information in INFORMATION:
            designs = None
            for family in FAMILIES:
                folder = output / "forecasts" / frequency / family / information
                if (folder / "complete.json").exists():
                    print("Reuse", frequency, family, information, flush=True)
                    continue
                if designs is None:
                    raw = {name: information_design(base[name], s, information, inputs, exposure, countries,
                                                   output, frequency, name) for name, s in data["splits"].items()}
                    scaler = StandardScaler(with_mean=False).fit(raw["train"])
                    designs = {name: scaler.transform(x) for name, x in raw.items()}
                    del raw
                folder.mkdir(parents=True, exist_ok=True)
                begin = time.monotonic()
                train, val, test = (data["splits"][name] for name in ("train", "validation", "test"))
                print("Fit", frequency, family, information, "shape", designs["train"].shape, flush=True)
                if family == "pooled_ridge":
                    candidates = ridge_candidates(designs["train"], train["y"])
                else:
                    def trees():
                        for leaves in (15, 31):
                            params = dict(n_estimators=180, num_leaves=leaves, learning_rate=.04, max_bin=63,
                                min_child_samples=50, reg_lambda=1., n_jobs=8, random_state=20261102,
                                deterministic=True, force_col_wise=True, verbosity=-1)
                            model = LGBMRegressor(**params).fit(designs["train"], train["y"])
                            yield {"num_leaves": leaves, "n_estimators": 180}, model
                    candidates = trees()
                records, best = [], None
                airport = ctx.hierarchy["level_slices"]["airport"]
                for params, model in candidates:
                    prediction = inverse(model.predict(designs["validation"]), data, val)
                    score = wape(val["actual"][:, :, airport], prediction[:, :, airport])
                    records.append({"parameters": params, "validation_wape_pct": score})
                    if best is None or score < best[0]:
                        best = (score, model, params, prediction)
                score, model, params, validation_prediction = best
                joblib.dump({"model": model, "scaler": scaler}, folder / "model.joblib")
                for name, s, prediction in (("validation", val, validation_prediction),
                                             ("test", test, inverse(model.predict(designs["test"]), data, test))):
                    if prediction.shape != s["actual"].shape or not np.isfinite(prediction).all():
                        raise RuntimeError("Invalid additional-experiment predictions")
                    np.savez_compressed(folder / f"{name}.npz", prediction=prediction, actual=s["actual"], target_dates=s["target_dates"])
                record = {"frequency": frequency, "family": family, "information": information,
                    "selected_parameters": params, "validation_wape_pct": score, "grid": records,
                    "fit_seconds": time.monotonic() - begin, "training_targets_end": "2021-12-31",
                    "normal_equation_score": getattr(model, "normal_equation_score", None)}
                write_json(folder / "complete.json", record)
                print("Done", frequency, family, information, "validation WAPE", score, flush=True)
            del designs


def block_indices(n, length, repetitions, seed=20261102):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - length + 1, size=(repetitions, int(np.ceil(n / length))))
    return (starts[:, :, None] + np.arange(length)).reshape(repetitions, -1)[:, :n]


def gain_interval(actual, base, augmented, length, repetitions=2000):
    axes = tuple(range(1, actual.ndim))
    denominator = np.abs(actual).sum(axis=axes)
    difference = np.abs(actual - base).sum(axis=axes) - np.abs(actual - augmented).sum(axis=axes)
    point = float(100 * difference.sum() / denominator.sum())
    ids = block_indices(len(actual), length, repetitions)
    samples = 100 * difference[ids].sum(1) / denominator[ids].sum(1)
    centered = difference - point / 100 * denominator
    null = 100 * centered[ids].sum(1) / denominator[ids].sum(1)
    p = float((1 + np.sum(np.abs(null) >= abs(point))) / (1 + repetitions))
    return {"improvement_pp": point, "ci95_low": float(np.quantile(samples, .025)),
            "ci95_high": float(np.quantile(samples, .975)), "bootstrap_p_two_sided": p,
            "origins": len(actual), "block_length": length}


def evaluate(ctx, output):
    from statsmodels.stats.multitest import multipletests
    airport = ctx.hierarchy["level_slices"]["airport"]
    metrics, gains, levels = [], [], []
    for frequency in ("daily", "monthly"):
        for family in FAMILIES:
            root = output / "forecasts" / frequency / family
            with np.load(root / "history/test.npz") as z:
                actual, baseline, reference = z["actual"], z["prediction"], z["target_dates"]
            for information in INFORMATION:
                folder = root / information
                with np.load(folder / "test.npz") as z:
                    prediction = z["prediction"]
                    if not np.array_equal(actual, z["actual"]) or not np.array_equal(reference, z["target_dates"]):
                        raise RuntimeError("Information sets do not share the same evaluation actuals/dates")
                horizons = [None, 1, 7, 14, 28] if frequency == "daily" else [None, 1, 3, 6]
                for horizon in horizons:
                    selected = slice(None) if horizon is None else slice(horizon - 1, horizon)
                    y, b, p = (x[:, selected, airport] for x in (actual, baseline, prediction))
                    row = {"frequency": frequency, "family": family, "information": information,
                        "horizon": "pooled" if horizon is None else str(horizon), "wape_pct": wape(y, p),
                        "mae": float(np.abs(y - p).mean()), "rmse": float(np.sqrt(np.mean((y - p) ** 2)))}
                    metrics.append(row)
                    if information != "history":
                        gain = gain_interval(y, b, p, 4 if frequency == "daily" else 6)
                        gains.append({**{k: row[k] for k in ("frequency", "family", "information", "horizon")}, **gain})
                for name, sl in ctx.hierarchy["level_slices"].items():
                    levels.append({"frequency": frequency, "family": family, "information": information,
                                   "level": name, "wape_pct": wape(actual[:, :, sl], prediction[:, :, sl])})
    pd.DataFrame(metrics).to_csv(output / "accuracy.csv", index=False)
    gain_frame = pd.DataFrame(gains)
    primary = gain_frame.information.eq("gdp_esi") & gain_frame.horizon.eq("pooled")
    gain_frame.loc[primary, "holm_p_primary_family"] = multipletests(gain_frame.loc[primary, "bootstrap_p_two_sided"], method="holm")[1]
    gain_frame.to_csv(output / "economic_gains.csv", index=False)
    pd.DataFrame(levels).to_csv(output / "level_accuracy.csv", index=False)
    return metrics, gains
