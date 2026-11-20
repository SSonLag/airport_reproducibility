"""Aggregation, paired validation, and plots for final LTSF baselines."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.evaluation.metrics import grouped_regression_metrics


METRICS = ("MSE", "MAE", "RMSE", "WAPE", "BIAS")
PREDICTION_KEYS = ("origin_date", "target_date", "lead", "airport")
MODEL_ORDER = (
    "seasonal_naive_7",
    "seasonal_naive_364",
    "naive_repeat",
    "linear",
    "nlinear",
    "dlinear",
    "multiscale_dlinear",
    "cdlinear",
    "transformer",
    "informer",
    "autoformer",
)
MODEL_LABELS = {
    "seasonal_naive_7": "SeasonalNaive-7",
    "seasonal_naive_364": "SeasonalNaive-364",
    "naive_repeat": "NaiveRepeat",
    "linear": "Linear",
    "nlinear": "NLinear",
    "dlinear": "DLinear",
    "multiscale_dlinear": "MultiScale-DLinear",
    "cdlinear": "CDLinear",
    "transformer": "Transformer",
    "informer": "Informer",
    "autoformer": "Autoformer",
}
PAIRED_COMPARISON_MODELS = {
    "seasonal_naive_7",
    "seasonal_naive_364",
    "linear",
    "nlinear",
    "transformer",
    "informer",
    "autoformer",
    "multiscale_dlinear",
    "cdlinear",
}


def sample_std(values: pd.Series, *, deterministic: bool) -> float:
    """Return ddof=1 standard deviation, with zero for deterministic runs."""
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if deterministic:
        return 0.0
    if len(numeric) < 2:
        return float("nan")
    return float(numeric.std(ddof=1))


def aggregate_seed_metrics(
    frame: pd.DataFrame,
    *,
    group_cols: list[str],
    metric_cols: Iterable[str],
    deterministic_models: set[str],
    metric_aliases: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Aggregate per-run metrics using mean, sample std, min, and max."""
    aliases = metric_aliases or {}
    rows: list[dict[str, object]] = []
    grouper: str | list[str] = group_cols[0] if len(group_cols) == 1 else group_cols
    for key, group in frame.groupby(grouper, sort=False, dropna=False):
        keys = key if isinstance(key, tuple) else (key,)
        row: dict[str, object] = dict(zip(group_cols, keys))
        model = str(row.get("model", group["model"].iloc[0]))
        deterministic = model in deterministic_models
        row["seed_count"] = 1 if deterministic else int(group["seed"].nunique())
        for metric in metric_cols:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            output_name = aliases.get(metric, metric)
            row[f"{output_name}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{output_name}_std"] = sample_std(values, deterministic=deterministic)
            row[f"{output_name}_min"] = float(values.min()) if len(values) else np.nan
            row[f"{output_name}_max"] = float(values.max()) if len(values) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def model_summary(all_seed_results: pd.DataFrame, deterministic_models: set[str]) -> pd.DataFrame:
    metrics = [
        "MAE",
        "RMSE",
        "WAPE",
        "BIAS",
        "best_validation_mse_scaled",
        "training_seconds",
        "evaluation_seconds",
        "best_epoch",
        "epochs_ran",
    ]
    result = aggregate_seed_metrics(
        all_seed_results,
        group_cols=["model"],
        metric_cols=metrics,
        deterministic_models=deterministic_models,
        metric_aliases={"best_validation_mse_scaled": "best_validation_mse"},
    )
    parameters = all_seed_results.groupby("model", sort=False)["parameters"].first()
    result["parameters"] = result["model"].map(parameters).astype("int64")
    return result


def horizon_summary(lead_results: pd.DataFrame, deterministic_models: set[str]) -> pd.DataFrame:
    return aggregate_seed_metrics(
        lead_results,
        group_cols=["model", "lead"],
        metric_cols=METRICS,
        deterministic_models=deterministic_models,
    )


def airport_summary(airport_results: pd.DataFrame, deterministic_models: set[str]) -> pd.DataFrame:
    return aggregate_seed_metrics(
        airport_results,
        group_cols=["model", "airport"],
        metric_cols=METRICS,
        deterministic_models=deterministic_models,
    )


def horizon_group_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Pool all values inside 7-day lead groups before computing each metric."""
    frame = predictions.copy()
    maximum_lead = int(frame["lead"].max())
    if maximum_lead <= 0:
        raise ValueError("Prediction leads must be positive integers.")
    upper_bounds = list(range(7, maximum_lead, 7)) + [maximum_lead]
    bins = [0, *upper_bounds]
    lower_bounds = [1, *[value + 1 for value in upper_bounds[:-1]]]
    labels = [
        f"{lower}-{upper}" for lower, upper in zip(lower_bounds, upper_bounds)
    ]
    frame["horizon_group"] = pd.cut(frame["lead"], bins=bins, labels=labels)
    if frame["horizon_group"].isna().any():
        raise ValueError(
            f"Prediction leads must be within 1..{maximum_lead} for horizon groups."
        )
    return grouped_regression_metrics(
        frame,
        group_cols=["model", "seed", "horizon_group"],
        actual_col="actual",
        forecast_col="forecast",
    )


def airport_distribution_summary(airport_seed_summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model, group in airport_seed_summary.groupby("model", sort=False):
        sources = {
            "MAE": group["MAE_mean"],
            "RMSE": group["RMSE_mean"],
            "WAPE": group["WAPE_mean"],
            "absolute_BIAS": group["BIAS_mean"].abs(),
        }
        for metric, source in sources.items():
            values = pd.to_numeric(source, errors="coerce").dropna()
            rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "minimum": float(values.min()),
                    "q25": float(values.quantile(0.25)),
                    "median": float(values.median()),
                    "mean": float(values.mean()),
                    "q75": float(values.quantile(0.75)),
                    "maximum": float(values.max()),
                    "std": float(values.std(ddof=1)),
                }
            )
    return pd.DataFrame(rows)


def airport_rankings(airport_seed_summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ranking = airport_seed_summary[["airport", "model", "WAPE_mean"]].copy()
    ranking["rank"] = ranking.groupby("airport")["WAPE_mean"].rank(
        method="average", ascending=True
    )
    ranking["is_best"] = ranking["rank"].eq(1.0)
    ranking = ranking.sort_values(["airport", "rank", "model"]).reset_index(drop=True)
    airport_count = ranking["airport"].nunique()
    wins = (
        ranking.groupby("model", sort=False)
        .agg(
            airports_ranked_first=("is_best", "sum"),
            median_airport_rank=("rank", "median"),
            mean_airport_rank=("rank", "mean"),
        )
        .reset_index()
    )
    wins["airports_ranked_first"] = wins["airports_ranked_first"].astype(int)
    wins["airport_win_rate"] = wins["airports_ranked_first"] / airport_count
    return ranking, wins


def validate_prediction_alignment(prediction_runs: list[pd.DataFrame]) -> None:
    """Require identical keys and actual values for every model/seed run."""
    if not prediction_runs:
        raise ValueError("Prediction alignment requires at least one prediction frame.")
    reference: pd.DataFrame | None = None
    expected_rows: int | None = None
    for frame in prediction_runs:
        missing = set(PREDICTION_KEYS + ("actual", "forecast", "model", "seed")) - set(
            frame.columns
        )
        if missing:
            raise ValueError(f"Prediction frame is missing columns: {sorted(missing)}")
        if frame.duplicated(list(PREDICTION_KEYS)).any():
            raise ValueError("Duplicate prediction keys found within one model/seed run.")
        current = frame[list(PREDICTION_KEYS) + ["actual"]].sort_values(
            list(PREDICTION_KEYS)
        ).reset_index(drop=True)
        # Pandas may load CSV timestamps as datetime64[us] while freshly
        # generated prediction frames use datetime64[ns].  ``DataFrame.equals``
        # treats those equivalent values as unequal because the dtypes differ,
        # which breaks a mixed resumed/fresh multi-seed run.  Canonicalize the
        # timestamp resolution before comparing the prediction keys.
        for column in ("origin_date", "target_date"):
            current[column] = pd.to_datetime(current[column], errors="raise").astype(
                "datetime64[ns]"
            )
        if reference is None:
            reference = current
            expected_rows = len(current)
            continue
        if len(current) != expected_rows or not current[list(PREDICTION_KEYS)].equals(
            reference[list(PREDICTION_KEYS)]
        ):
            raise ValueError("Prediction key sets differ across model/seed runs.")
        if not np.allclose(current["actual"], reference["actual"], rtol=0, atol=1e-8):
            raise ValueError("Actual values differ across model/seed runs.")


def paired_model_comparison(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compare seed-mean origin×airport MAE against DLinear."""
    per_run_pair = origin_airport_mae(predictions)
    return paired_model_comparison_from_pair_mae(per_run_pair)


def origin_airport_mae(predictions: pd.DataFrame) -> pd.DataFrame:
    """Reduce one or more prediction runs to origin×airport MAE."""
    return (
        predictions.assign(absolute_error=lambda x: (x["forecast"] - x["actual"]).abs())
        .groupby(["model", "seed", "origin_date", "airport"], as_index=False)[
            "absolute_error"
        ]
        .mean()
        .rename(columns={"absolute_error": "MAE"})
    )


def paired_model_comparison_from_pair_mae(per_run_pair: pd.DataFrame) -> pd.DataFrame:
    """Compare already reduced seed/model origin×airport MAE values."""
    per_model_pair = (
        per_run_pair.groupby(["model", "origin_date", "airport"], as_index=False)["MAE"]
        .mean()
    )
    baseline = per_model_pair.loc[per_model_pair["model"].eq("dlinear")].rename(
        columns={"MAE": "dlinear_MAE"}
    )[["origin_date", "airport", "dlinear_MAE"]]
    if baseline.empty:
        return pd.DataFrame(
            columns=[
                "baseline_model",
                "comparison_model",
                "mean_MAE_difference",
                "median_MAE_difference",
                "comparison_win_rate",
                "origin_airport_pairs",
            ]
        )
    rows = []
    comparisons = per_model_pair.loc[
        per_model_pair["model"].isin(PAIRED_COMPARISON_MODELS)
    ]
    for model, group in comparisons.groupby("model", sort=False):
        paired = baseline.merge(group, on=["origin_date", "airport"], validate="one_to_one")
        difference = paired["MAE"] - paired["dlinear_MAE"]
        rows.append(
            {
                "baseline_model": "dlinear",
                "comparison_model": model,
                "mean_MAE_difference": float(difference.mean()),
                "median_MAE_difference": float(difference.median()),
                "comparison_win_rate": float(difference.lt(0).mean()),
                "origin_airport_pairs": len(difference),
            }
        )
    return pd.DataFrame(rows)


def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
    ordered = frame.copy()
    ordered["model"] = pd.Categorical(ordered["model"], MODEL_ORDER, ordered=True)
    return ordered.sort_values("model")


def generate_plots(
    output_dir: Path,
    *,
    model_metrics: pd.DataFrame,
    horizon_metrics: pd.DataFrame,
    airport_metrics: pd.DataFrame,
    airport_ranking: pd.DataFrame,
) -> None:
    """Generate paper-oriented PNG and PDF figures after CSVs are safely written."""
    import matplotlib.pyplot as plt

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    def save(fig: plt.Figure, name: str) -> None:
        fig.tight_layout()
        fig.savefig(figure_dir / f"{name}.png", dpi=200, bbox_inches="tight")
        fig.savefig(figure_dir / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    models = _ordered(model_metrics)
    labels = [MODEL_LABELS.get(str(model), str(model)) for model in models["model"]]
    for metric in ("WAPE", "MAE"):
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(labels, models[f"{metric}_mean"], yerr=models[f"{metric}_std"].fillna(0))
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=35)
        save(fig, f"model_{metric.lower()}_mean_std")

    for x_col, x_label, name in (
        ("parameters", "Trainable parameters", "parameters_vs_wape"),
        ("training_seconds_mean", "Training time (seconds)", "training_time_vs_wape"),
    ):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(models[x_col], models["WAPE_mean"])
        for _, row in models.iterrows():
            ax.annotate(MODEL_LABELS.get(str(row["model"]), str(row["model"])), (row[x_col], row["WAPE_mean"]))
        ax.set_xlabel(x_label)
        ax.set_ylabel("WAPE")
        if x_col == "parameters":
            ax.set_xscale("symlog", linthresh=1)
        save(fig, name)

    horizons = _ordered(horizon_metrics)
    for metric in ("MAE", "WAPE"):
        fig, ax = plt.subplots(figsize=(10, 5))
        for model, group in horizons.groupby("model", observed=True, sort=False):
            x = group["lead"].to_numpy(float)
            mean = group[f"{metric}_mean"].to_numpy(float)
            std = group[f"{metric}_std"].fillna(0).to_numpy(float)
            label = MODEL_LABELS.get(str(model), str(model))
            ax.plot(x, mean, label=label)
            ax.fill_between(x, mean - std, mean + std, alpha=0.15)
        ax.set_xlabel("Forecast lead (days)")
        ax.set_ylabel(metric)
        ax.legend(ncol=3, fontsize=8)
        save(fig, f"horizon_{metric.lower()}_curve")

    airports = _ordered(airport_metrics)
    fig, ax = plt.subplots(figsize=(11, 5))
    box_values = [
        airports.loc[airports["model"].eq(model), "WAPE_mean"].dropna().to_numpy()
        for model in MODEL_ORDER
        if model in airports["model"].astype(str).unique()
    ]
    box_models = [model for model in MODEL_ORDER if model in airports["model"].astype(str).unique()]
    ax.boxplot(box_values, tick_labels=[MODEL_LABELS.get(model, model) for model in box_models])
    ax.tick_params(axis="x", rotation=35)
    ax.set_ylabel("Airport WAPE")
    save(fig, "airport_wape_boxplot")

    pivot = airports.pivot(index="airport", columns="model", values="WAPE_mean")
    if {"dlinear", "nlinear"}.issubset(pivot.columns):
        difference = pivot["nlinear"] - pivot["dlinear"]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(difference.dropna(), bins=20)
        ax.set_xlabel("NLinear WAPE - DLinear WAPE")
        ax.set_ylabel("Airports")
        save(fig, "airport_dlinear_nlinear_wape_difference")

    wins = airport_ranking.loc[airport_ranking["is_best"]].groupby("model").size()
    wins = wins.reindex(MODEL_ORDER, fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([MODEL_LABELS.get(model, model) for model in wins.index], wins.values)
    ax.tick_params(axis="x", rotation=35)
    ax.set_ylabel("Airports ranked first")
    save(fig, "airport_best_model_frequency")
