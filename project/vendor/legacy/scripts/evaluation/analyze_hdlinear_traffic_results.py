#!/usr/bin/env python3
"""Audit and summarize a completed HDLinear Traffic experiment.

The report is deliberately question-driven.  It distinguishes descriptive
evidence from statistical confirmation and refuses to summarize incomplete or
debug-limited runs unless explicitly allowed.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "outputs" / "hdlinear_traffic_pilot"
REQUIRED_MODELS = (
    "dlinear",
    "euclidean_dlinear",
    "cosine_dlinear",
    "hdlinear_fixed",
    "hdlinear_learnable",
)
RELATION_MODELS = REQUIRED_MODELS[1:]
HYPERBOLIC_MODELS = ("hdlinear_fixed", "hdlinear_learnable")
EUCLIDEAN_CONTROLS = ("euclidean_dlinear", "cosine_dlinear")
MODEL_LABELS = {
    "dlinear": "DLinear",
    "euclidean_dlinear": "Euclidean-DLinear",
    "cosine_dlinear": "Cosine-DLinear",
    "hdlinear_fixed": "HDLinear-fixed",
    "hdlinear_learnable": "HDLinear-learnable",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to <input-dir>/analysis.",
    )
    parser.add_argument(
        "--allow-debug",
        action="store_true",
        help="Allow batch-limited runs, marking the report as diagnostic only.",
    )
    parser.add_argument(
        "--allow-partial-models",
        action="store_true",
        help="Allow a subset of the five required models.",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait for the experiment manifest and all requested results.",
    )
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--timeout-hours", type=float, default=24.0)
    args = parser.parse_args(argv)
    if args.poll_seconds <= 0 or args.timeout_hours <= 0:
        parser.error("poll-seconds and timeout-hours must be positive")
    if args.output_dir is None:
        args.output_dir = args.input_dir / "analysis"
    return args


def finite_columns(frame: pd.DataFrame, columns: Iterable[str], source: str) -> None:
    for column in columns:
        if column not in frame:
            raise ValueError(f"{source} is missing required column {column!r}.")
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy()).all():
            raise ValueError(f"{source}.{column} contains missing or non-finite values.")


def experiment_ready(input_dir: Path) -> tuple[bool, str]:
    manifest_path = input_dir / "run_manifest.json"
    results_path = input_dir / "results.csv"
    if not manifest_path.is_file():
        return False, "run_manifest.json not written yet"
    if not results_path.is_file():
        return False, "results.csv not written yet"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as error:
        return False, f"manifest is not readable: {error}"
    models = manifest.get("experiment", {}).get("models", [])
    missing = [name for name in models if not (input_dir / f"{name}_result.json").is_file()]
    if missing:
        return False, f"model results still missing: {missing}"
    return True, "complete"


def wait_until_ready(input_dir: Path, poll_seconds: float, timeout_hours: float) -> None:
    deadline = time.monotonic() + timeout_hours * 3600.0
    last_reason = ""
    while True:
        ready, reason = experiment_ready(input_dir)
        if ready:
            return
        if reason != last_reason:
            print(f"status=waiting reason={reason}", flush=True)
            last_reason = reason
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for {input_dir} after {timeout_hours:g} hours: {reason}"
            )
        time.sleep(min(poll_seconds, 60.0))


def load_completed_experiment(
    input_dir: Path,
    *,
    allow_debug: bool,
    allow_partial_models: bool,
) -> dict[str, Any]:
    ready, reason = experiment_ready(input_dir)
    if not ready:
        raise RuntimeError(
            f"HDLinear experiment is incomplete: {reason}. "
            "Run with --wait to analyze automatically after completion."
        )
    manifest = json.loads((input_dir / "run_manifest.json").read_text(encoding="utf-8"))
    manifest_models = tuple(manifest.get("experiment", {}).get("models", []))
    if not manifest_models:
        raise ValueError("Manifest does not declare experiment models.")
    if not allow_partial_models:
        missing = sorted(set(REQUIRED_MODELS) - set(manifest_models))
        if missing:
            raise ValueError(
                f"Required geometry matrix is incomplete; missing models: {missing}. "
                "Use --allow-partial-models only for a diagnostic report."
            )

    debug_limits = manifest.get("experiment", {}).get("debug_batch_limits", {})
    is_debug = any(value is not None for value in debug_limits.values())
    if is_debug and not allow_debug:
        raise ValueError(
            f"Refusing to summarize a debug-limited run: {debug_limits}. "
            "Use --allow-debug for a diagnostic-only report."
        )

    paths = {
        "results": input_dir / "results.csv",
        "horizon": input_dir / "horizon_metrics.csv",
        "channel": input_dir / "channel_metrics.csv",
        "neighbors": input_dir / "nearest_neighbors.csv",
        "overlap": input_dir / "neighbor_overlap.csv",
    }
    for key in ("results", "horizon", "channel"):
        if not paths[key].is_file():
            raise FileNotFoundError(f"Required {key} artifact not found: {paths[key]}")
    if any(name in manifest_models for name in RELATION_MODELS):
        for key in ("neighbors", "overlap"):
            if not paths[key].is_file():
                raise FileNotFoundError(f"Required relation artifact not found: {paths[key]}")

    results = pd.read_csv(paths["results"])
    horizon = pd.read_csv(paths["horizon"])
    channel = pd.read_csv(paths["channel"])
    neighbors = pd.read_csv(paths["neighbors"]) if paths["neighbors"].is_file() else pd.DataFrame()
    overlap = pd.read_csv(paths["overlap"]) if paths["overlap"].is_file() else pd.DataFrame()

    if results["model"].duplicated().any():
        raise ValueError("results.csv must contain exactly one row per model.")
    if set(results["model"]) != set(manifest_models):
        raise ValueError("results.csv model set does not match the manifest.")
    finite_columns(
        results,
        ("mse", "mae", "parameter_count", "fit_seconds", "inference_seconds"),
        "results.csv",
    )
    finite_columns(horizon, ("lead", "mse", "mae"), "horizon_metrics.csv")
    finite_columns(channel, ("channel_index", "mse", "mae"), "channel_metrics.csv")
    for model in manifest_models:
        expected_horizon = int(manifest["experiment"]["pred_len"])
        model_horizon = horizon.loc[horizon["model"].eq(model)]
        if len(model_horizon) != expected_horizon or model_horizon["lead"].nunique() != expected_horizon:
            raise ValueError(f"Incomplete horizon metrics for {model}.")
        expected_channels = int(manifest["dataset"]["channels"])
        model_channels = channel.loc[channel["model"].eq(model)]
        if len(model_channels) != expected_channels:
            raise ValueError(f"Incomplete channel metrics for {model}.")

    return {
        "manifest": manifest,
        "results": results,
        "horizon": horizon,
        "channel": channel,
        "neighbors": neighbors,
        "overlap": overlap,
        "is_debug": is_debug,
        "is_partial": set(manifest_models) != set(REQUIRED_MODELS),
    }


def build_model_comparison(results: pd.DataFrame) -> pd.DataFrame:
    baseline_rows = results.loc[results["model"].eq("dlinear")]
    if len(baseline_rows) != 1:
        raise ValueError("DLinear is required as the comparison baseline.")
    baseline = baseline_rows.iloc[0]
    out = results.copy()
    out["label"] = out["model"].map(MODEL_LABELS).fillna(out["model"])
    out["mse_gain_vs_dlinear"] = float(baseline["mse"]) - out["mse"]
    out["mae_gain_vs_dlinear"] = float(baseline["mae"]) - out["mae"]
    out["mse_relative_gain_pct"] = 100.0 * out["mse_gain_vs_dlinear"] / float(baseline["mse"])
    out["mae_relative_gain_pct"] = 100.0 * out["mae_gain_vs_dlinear"] / float(baseline["mae"])
    out["fit_time_ratio_vs_dlinear"] = out["fit_seconds"] / float(baseline["fit_seconds"])
    out["parameter_ratio_vs_dlinear"] = out["parameter_count"] / float(baseline["parameter_count"])
    out["mse_rank"] = out["mse"].rank(method="min").astype(int)
    out["mae_rank"] = out["mae"].rank(method="min").astype(int)
    return out.sort_values(["mse_rank", "mae_rank", "model"]).reset_index(drop=True)


def build_geometry_comparison(model_comparison: pd.DataFrame) -> pd.DataFrame:
    indexed = model_comparison.set_index("model")
    rows: list[dict[str, Any]] = []
    for hyperbolic in HYPERBOLIC_MODELS:
        if hyperbolic not in indexed.index:
            continue
        for control in EUCLIDEAN_CONTROLS:
            if control not in indexed.index:
                continue
            hyper = indexed.loc[hyperbolic]
            base = indexed.loc[control]
            rows.append(
                {
                    "hyperbolic_model": hyperbolic,
                    "control_model": control,
                    "mse_advantage_hyperbolic": float(base["mse"] - hyper["mse"]),
                    "mae_advantage_hyperbolic": float(base["mae"] - hyper["mae"]),
                    "fit_seconds_extra_hyperbolic": float(
                        hyper["fit_seconds"] - base["fit_seconds"]
                    ),
                    "parameter_count_extra_hyperbolic": int(
                        hyper["parameter_count"] - base["parameter_count"]
                    ),
                }
            )
    return pd.DataFrame(rows)


def add_baseline_gains(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    baseline = frame.loc[frame["model"].eq("dlinear"), [*keys, "mse", "mae"]].rename(
        columns={"mse": "dlinear_mse", "mae": "dlinear_mae"}
    )
    out = frame.merge(baseline, on=keys, how="left", validate="many_to_one")
    if out[["dlinear_mse", "dlinear_mae"]].isna().any().any():
        raise ValueError("DLinear metrics do not align with relation model metrics.")
    out["mse_gain_vs_dlinear"] = out["dlinear_mse"] - out["mse"]
    out["mae_gain_vs_dlinear"] = out["dlinear_mae"] - out["mae"]
    return out


def build_horizon_analysis(horizon: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_lead = add_baseline_gains(horizon, ["lead"])
    leads = sorted(int(value) for value in horizon["lead"].unique())
    groups = np.array_split(np.asarray(leads, dtype=int), 4)
    lead_to_group: dict[int, str] = {}
    for group in groups:
        if len(group):
            label = f"h={int(group[0])}-{int(group[-1])}"
            lead_to_group.update({int(lead): label for lead in group})
    by_lead["horizon_group"] = by_lead["lead"].astype(int).map(lead_to_group)
    grouped = (
        by_lead.groupby(["model", "horizon_group"], sort=False, as_index=False)
        .agg(
            lead_start=("lead", "min"),
            lead_end=("lead", "max"),
            mse=("mse", "mean"),
            mae=("mae", "mean"),
            dlinear_mse=("dlinear_mse", "mean"),
            dlinear_mae=("dlinear_mae", "mean"),
            mse_gain_vs_dlinear=("mse_gain_vs_dlinear", "mean"),
            mae_gain_vs_dlinear=("mae_gain_vs_dlinear", "mean"),
        )
        .sort_values(["lead_start", "model"])
        .reset_index(drop=True)
    )
    return by_lead, grouped


def build_channel_analysis(
    channel: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    keys = ["channel_index"]
    if "channel" in channel:
        keys.append("channel")
    by_channel = add_baseline_gains(channel, keys)
    relation = by_channel.loc[~by_channel["model"].eq("dlinear")].copy()
    summary = (
        relation.groupby("model", as_index=False)
        .agg(
            channels=("channel_index", "nunique"),
            mean_mse_gain=("mse_gain_vs_dlinear", "mean"),
            median_mse_gain=("mse_gain_vs_dlinear", "median"),
            mean_mae_gain=("mae_gain_vs_dlinear", "mean"),
            median_mae_gain=("mae_gain_vs_dlinear", "median"),
            improved_channel_fraction=("mae_gain_vs_dlinear", lambda x: float((x > 0).mean())),
        )
        .sort_values("mean_mse_gain", ascending=False)
        .reset_index(drop=True)
    )

    baseline_difficulty = (
        by_channel.loc[by_channel["model"].eq("dlinear"), ["channel_index", "dlinear_mse"]]
        .drop_duplicates("channel_index")
        .sort_values(["dlinear_mse", "channel_index"])
    )
    labels = ["Q1 easiest", "Q2", "Q3", "Q4 hardest"]
    baseline_difficulty["difficulty_group"] = pd.qcut(
        baseline_difficulty["dlinear_mse"].rank(method="first"),
        q=4,
        labels=labels,
    ).astype(str)
    difficulty = relation.merge(
        baseline_difficulty[["channel_index", "difficulty_group"]],
        on="channel_index",
        how="left",
        validate="many_to_one",
    )
    difficulty_summary = (
        difficulty.groupby(["model", "difficulty_group"], as_index=False)
        .agg(
            channels=("channel_index", "nunique"),
            mean_mse_gain=("mse_gain_vs_dlinear", "mean"),
            mean_mae_gain=("mae_gain_vs_dlinear", "mean"),
            improved_channel_fraction=("mae_gain_vs_dlinear", lambda x: float((x > 0).mean())),
        )
    )
    difficulty_summary["difficulty_group"] = pd.Categorical(
        difficulty_summary["difficulty_group"], labels, ordered=True
    )
    difficulty_summary = difficulty_summary.sort_values(
        ["difficulty_group", "model"]
    ).reset_index(drop=True)
    return by_channel, summary, difficulty_summary


def build_neighbor_hubs(neighbors: pd.DataFrame) -> pd.DataFrame:
    if neighbors.empty:
        return pd.DataFrame()
    hubs = (
        neighbors.groupby(["model", "neighbor_index", "neighbor"], as_index=False)
        .agg(
            incoming_neighbor_count=("channel_index", "count"),
            incoming_weight_sum=("weight", "sum"),
            incoming_weight_mean=("weight", "mean"),
        )
        .sort_values(["model", "incoming_neighbor_count", "incoming_weight_sum"], ascending=[True, False, False])
    )
    hubs["hub_rank"] = hubs.groupby("model").cumcount() + 1
    return hubs.reset_index(drop=True)


def _best_row(frame: pd.DataFrame, models: Iterable[str]) -> pd.Series | None:
    subset = frame.loc[frame["model"].isin(models)]
    if subset.empty:
        return None
    return subset.sort_values(["mse", "mae", "model"]).iloc[0]


def build_claim_assessment(
    comparison: pd.DataFrame,
    horizon_group: pd.DataFrame,
    channel_summary: pd.DataFrame,
    manifest: dict[str, Any],
    *,
    diagnostic_only: bool,
) -> list[dict[str, str]]:
    baseline = comparison.loc[comparison["model"].eq("dlinear")].iloc[0]
    best_relation = _best_row(comparison, RELATION_MODELS)
    best_hyperbolic = _best_row(comparison, HYPERBOLIC_MODELS)
    best_control = _best_row(comparison, EUCLIDEAN_CONTROLS)
    qualifier = "debug/partial descriptive only" if diagnostic_only else "single-seed descriptive only"
    claims: list[dict[str, str]] = []

    if best_relation is not None:
        both_better = bool(
            best_relation["mse"] < baseline["mse"] and best_relation["mae"] < baseline["mae"]
        )
        claims.append(
            {
                "question": "Is any cross-channel relation useful over DLinear?",
                "status": "descriptively_supported" if both_better else "not_supported_on_both_metrics",
                "evidence": (
                    f"Best relation model={MODEL_LABELS.get(best_relation['model'], best_relation['model'])}; "
                    f"MSE gain={best_relation['mse_gain_vs_dlinear']:.6g}, "
                    f"MAE gain={best_relation['mae_gain_vs_dlinear']:.6g}."
                ),
                "strength": qualifier,
            }
        )

    if best_hyperbolic is not None and best_control is not None:
        hyper_better = bool(
            best_hyperbolic["mse"] < best_control["mse"]
            and best_hyperbolic["mae"] < best_control["mae"]
        )
        claims.append(
            {
                "question": "Is hyperbolic geometry better than comparable Euclidean geometry?",
                "status": "descriptively_supported" if hyper_better else "not_supported_on_both_metrics",
                "evidence": (
                    f"Best hyperbolic={MODEL_LABELS.get(best_hyperbolic['model'], best_hyperbolic['model'])}; "
                    f"best control={MODEL_LABELS.get(best_control['model'], best_control['model'])}; "
                    f"MSE advantage={best_control['mse'] - best_hyperbolic['mse']:.6g}, "
                    f"MAE advantage={best_control['mae'] - best_hyperbolic['mae']:.6g}."
                ),
                "strength": qualifier,
            }
        )

    learnable = comparison.loc[comparison["model"].eq("hdlinear_learnable")]
    if len(learnable):
        curvature = float(learnable.iloc[0]["curvature"])
        initial = float(manifest["experiment"].get("fixed_curvature", 1.0))
        collapse_threshold = max(1e-4, 0.01 * initial)
        collapsed = curvature <= collapse_threshold
        claims.append(
            {
                "question": "Does learned curvature remain non-Euclidean?",
                "status": "near_euclidean_limit" if collapsed else "did_not_numerically_collapse",
                "evidence": (
                    f"Learned curvature={curvature:.6g}; initial={initial:.6g}; "
                    f"descriptive collapse threshold={collapse_threshold:.6g}."
                ),
                "strength": "geometry diagnostic; predictive superiority is assessed separately",
            }
        )

    if best_relation is not None:
        selected_groups = horizon_group.loc[
            horizon_group["model"].eq(best_relation["model"])
        ].sort_values("lead_start")
        if len(selected_groups):
            best_group = selected_groups.loc[selected_groups["mse_gain_vs_dlinear"].idxmax()]
            claims.append(
                {
                    "question": "Does the correction help mainly at long horizons?",
                    "status": "descriptive_pattern_only",
                    "evidence": (
                        f"Largest mean MSE gain occurs at {best_group['horizon_group']} "
                        f"({best_group['mse_gain_vs_dlinear']:.6g}); inspect all four groups."
                    ),
                    "strength": qualifier,
                }
            )

    if best_relation is not None and not channel_summary.empty:
        selected = channel_summary.loc[channel_summary["model"].eq(best_relation["model"])]
        if len(selected):
            claims.append(
                {
                    "question": "Is the channel-relation benefit heterogeneous?",
                    "status": "heterogeneity_observed_descriptively",
                    "evidence": (
                        f"Improved-channel fraction={selected.iloc[0]['improved_channel_fraction']:.3f}; "
                        "see channel_gain_by_difficulty.csv for baseline-error quartiles."
                    ),
                    "strength": "not a causal sensor-characteristic analysis",
                }
            )
    return claims


def _format_value(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.6g}"
    return str(value).replace("|", "\\|")


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    if frame.empty:
        return "_No rows available._"
    header = "| " + " | ".join(columns) + " |"
    separator = "|" + "|".join("---" for _ in columns) + "|"
    rows = [
        "| " + " | ".join(_format_value(row[column]) for column in columns) + " |"
        for _, row in frame[columns].iterrows()
    ]
    return "\n".join([header, separator, *rows])


def generate_figures(
    output_dir: Path,
    comparison: pd.DataFrame,
    horizon_by_lead: pd.DataFrame,
    channel_by_model: pd.DataFrame,
    overlap: pd.DataFrame,
) -> list[str]:
    import matplotlib.pyplot as plt

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(comparison["fit_seconds"], comparison["mse"])
    for _, row in comparison.iterrows():
        ax.annotate(row["label"], (row["fit_seconds"], row["mse"]), fontsize=8)
    ax.set_xlabel("Fit time (seconds)")
    ax.set_ylabel("Standardized test MSE")
    ax.set_title("Accuracy–runtime trade-off")
    fig.tight_layout()
    path = figure_dir / "accuracy_runtime_tradeoff.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    written.append(str(path))

    fig, ax = plt.subplots(figsize=(10, 5))
    for model, group in horizon_by_lead.loc[
        ~horizon_by_lead["model"].eq("dlinear")
    ].groupby("model", sort=False):
        ax.plot(group["lead"], group["mse_gain_vs_dlinear"], label=MODEL_LABELS.get(model, model))
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_xlabel("Forecast lead")
    ax.set_ylabel("DLinear MSE − model MSE")
    ax.set_title("Relation gain by horizon")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = figure_dir / "horizon_mse_gain.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    written.append(str(path))

    relation_channels = channel_by_model.loc[~channel_by_model["model"].eq("dlinear")]
    if not relation_channels.empty:
        models = [name for name in RELATION_MODELS if name in set(relation_channels["model"])]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.boxplot(
            [
                relation_channels.loc[
                    relation_channels["model"].eq(model), "mae_gain_vs_dlinear"
                ].to_numpy()
                for model in models
            ],
            tick_labels=[MODEL_LABELS.get(model, model) for model in models],
            showfliers=False,
        )
        ax.axhline(0.0, color="black", linewidth=1)
        ax.set_ylabel("DLinear MAE − model MAE")
        ax.set_title("Channel-level relation gain distribution")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        path = figure_dir / "channel_mae_gain_distribution.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        written.append(str(path))

    if not overlap.empty:
        models = sorted(set(overlap["model_a"]) | set(overlap["model_b"]))
        matrix = pd.DataFrame(np.eye(len(models)), index=models, columns=models)
        for _, row in overlap.iterrows():
            matrix.loc[row["model_a"], row["model_b"]] = row["mean_neighbor_jaccard"]
            matrix.loc[row["model_b"], row["model_a"]] = row["mean_neighbor_jaccard"]
        fig, ax = plt.subplots(figsize=(7, 6))
        image = ax.imshow(matrix.to_numpy(float), vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(len(models)), [MODEL_LABELS.get(m, m) for m in models], rotation=35, ha="right")
        ax.set_yticks(range(len(models)), [MODEL_LABELS.get(m, m) for m in models])
        fig.colorbar(image, ax=ax, label="Mean top-k Jaccard")
        ax.set_title("Neighbor-set overlap across geometries")
        fig.tight_layout()
        path = figure_dir / "neighbor_overlap_heatmap.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        written.append(str(path))
    return written


def render_report(
    data: dict[str, Any],
    comparison: pd.DataFrame,
    geometry: pd.DataFrame,
    horizon_group: pd.DataFrame,
    channel_summary: pd.DataFrame,
    difficulty: pd.DataFrame,
    hubs: pd.DataFrame,
    claims: list[dict[str, str]],
    figures: list[str],
) -> str:
    manifest = data["manifest"]
    experiment = manifest["experiment"]
    dataset = manifest["dataset"]
    diagnostic_only = data["is_debug"] or data["is_partial"]
    status = "DIAGNOSTIC ONLY" if diagnostic_only else "COMPLETE SINGLE-SEED EXPERIMENT"
    best = comparison.iloc[0]
    claims_frame = pd.DataFrame(claims)
    report = [
        "# HDLinear Traffic 연구 질문 중심 결과 보고서",
        "",
        f"> **Report status: {status}.** "
        "수치는 기술통계이며 multi-seed uncertainty 또는 paired temporal inference가 없으므로 확정적 우월성 주장에 사용하지 않습니다.",
        "",
        "## 1. 실험 계약과 가장 큰 질문",
        "",
        f"- 데이터: {dataset['rows']:,} hourly rows × {dataset['channels']:,} sensors",
        f"- Forecast setting: L={experiment['seq_len']}, H={experiment['pred_len']}, seed={experiment['seed']}",
        "- Protocol: standard Traffic 70/10/20 split, train-only channel standardization, standardized-scale MSE/MAE",
        "- DLinear temporal decomposition은 그대로 두고 static channel relation residual만 비교",
        "- 외부 도로 그래프·센서 좌표·수동 cluster는 사용하지 않음",
        "",
        "> 핵심 질문: **동일한 residual capacity에서 hyperbolic channel geometry가 Euclidean/cosine geometry보다 더 좋은 inductive bias인가?**",
        "",
        "## 2. 전체 정확도와 효율성",
        "",
        markdown_table(
            comparison,
            [
                "label",
                "mse",
                "mae",
                "mse_gain_vs_dlinear",
                "mae_gain_vs_dlinear",
                "parameter_count",
                "fit_seconds",
                "curvature",
                "alpha",
            ],
        ),
        "",
        f"가장 낮은 MSE 모델은 **{best['label']}**입니다. 이 순위는 현재 한 seed의 기술적 결과이며 일반화 결론이 아닙니다.",
        "",
        "## 3. Geometry-specific control",
        "",
        "아래 advantage는 양수일 때 hyperbolic 모델의 오차가 더 작다는 뜻입니다.",
        "",
        markdown_table(
            geometry,
            [
                "hyperbolic_model",
                "control_model",
                "mse_advantage_hyperbolic",
                "mae_advantage_hyperbolic",
                "fit_seconds_extra_hyperbolic",
                "parameter_count_extra_hyperbolic",
            ],
        ),
        "",
        "## 4. 질문별 판정",
        "",
        markdown_table(claims_frame, ["question", "status", "evidence", "strength"]),
        "",
        "## 5. Horizon에 따라 relation gain이 달라지는가?",
        "",
        "Gain은 `DLinear error − relation-model error`로 정의하며 양수가 개선입니다.",
        "",
        markdown_table(
            horizon_group.loc[~horizon_group["model"].eq("dlinear")],
            [
                "model",
                "horizon_group",
                "mse_gain_vs_dlinear",
                "mae_gain_vs_dlinear",
            ],
        ),
        "",
        "장기 horizon에서 gain이 커지는지 여부는 위 네 구간의 방향성과 일관성으로 판단해야 합니다. 단일 구간의 최대값만으로 장기 효과를 주장하지 않습니다.",
        "",
        "## 6. 어떤 sensor에서 도움이 되는가?",
        "",
        markdown_table(
            channel_summary,
            [
                "model",
                "mean_mse_gain",
                "median_mse_gain",
                "mean_mae_gain",
                "improved_channel_fraction",
            ],
        ),
        "",
        "현재 Traffic channel 이름은 숫자형 식별자이며 물리 위치 metadata를 사용하지 않았습니다. 따라서 neighbor를 도로 인접성이나 지역 cluster로 해석할 수 없고, latent dependency 후보로만 보고합니다.",
        "",
        "Baseline DLinear channel MSE 사분위별 이질성:",
        "",
        markdown_table(
            difficulty,
            [
                "model",
                "difficulty_group",
                "mean_mse_gain",
                "mean_mae_gain",
                "improved_channel_fraction",
            ],
        ),
        "",
        "Top latent neighbor hubs는 `neighbor_hubs.csv`에 저장됩니다. Hub 빈도는 관계행렬의 구조적 중심성이지 물리적 교통망 중심성은 아닙니다.",
        "",
        "## 7. Curvature와 correction scale",
        "",
        "Learnable curvature가 0에 가까워지면 Euclidean limit으로의 collapse 자체가 결과입니다. 반대로 양의 curvature가 유지되더라도 hyperbolic predictive advantage가 함께 나타나야 geometry-specific evidence가 됩니다. Alpha와 effective correction scale이 0에 가까우면 모델이 관계 보정을 사용하지 않았다는 뜻입니다.",
        "",
        "## 8. 이 결과로 말할 수 없는 것",
        "",
        "- 이 실험은 표준 도로 Traffic sensor benchmark이며 airport hierarchy reconciliation 실험이 아닙니다.",
        "- MSE/MAE만 계산하므로 airport WAPE 또는 coherence improvement를 대신하지 않습니다.",
        "- Aggregate result만으로 특정 sensor의 물리적 의미나 인과적 관계를 주장하지 않습니다.",
        "- Single-seed 결과로 statistical superiority를 확정하지 않습니다.",
        "",
        "## 9. 공항 reconciliation 연구로 연결할 때",
        "",
        "첨부 예시의 질문인 **‘When does reconciliation actually help airport forecasting?’**에 답하려면 다음 단계에서 airport-level base predictions를 Europe→Region→State→Airport hierarchy에 연결해야 합니다.",
        "",
        "1. 각 base forecaster의 airport prediction을 동일 locked test origin으로 생성",
        "2. OLS/WLS/MinT/Low-rank MinT reconciliation 적용",
        "3. airport 및 horizon별 `Base error − Reconciled error` 계산",
        "4. reconciliation 이전 HER와 이후 gain의 관계 검증",
        "5. base forecaster가 강해질수록 reconciliation marginal gain이 감소하는지 비교",
        "",
        "즉 현재 HDLinear 보고서는 **base forecaster의 latent channel geometry**를 평가하며, 이후 airport 연구에서는 **forecast → HER/error structure → reconciliation → airport/horizon gain**으로 확장됩니다.",
        "",
        "## 10. 생성 산출물",
        "",
        "- `model_comparison.csv`",
        "- `geometry_comparison.csv`",
        "- `horizon_gain_by_lead.csv` 및 `horizon_group_comparison.csv`",
        "- `channel_gain_by_model.csv`, `channel_gain_summary.csv`, `channel_gain_by_difficulty.csv`",
        "- `neighbor_hubs.csv`, `claim_assessment.csv`, `analysis_manifest.json`",
        *[f"- `{Path(path).relative_to(Path(path).parents[1])}`" for path in figures],
    ]
    if not hubs.empty:
        top_hubs = hubs.loc[hubs["hub_rank"].le(5)]
        report.extend(
            [
                "",
                "### Geometry별 top-5 latent neighbor hubs",
                "",
                markdown_table(
                    top_hubs,
                    [
                        "model",
                        "hub_rank",
                        "neighbor",
                        "incoming_neighbor_count",
                        "incoming_weight_sum",
                    ],
                ),
            ]
        )
    return "\n".join(report) + "\n"


def analyze(
    input_dir: Path,
    output_dir: Path,
    *,
    allow_debug: bool = False,
    allow_partial_models: bool = False,
) -> dict[str, Any]:
    data = load_completed_experiment(
        input_dir,
        allow_debug=allow_debug,
        allow_partial_models=allow_partial_models,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison = build_model_comparison(data["results"])
    geometry = build_geometry_comparison(comparison)
    horizon_by_lead, horizon_group = build_horizon_analysis(data["horizon"])
    channel_by_model, channel_summary, difficulty = build_channel_analysis(data["channel"])
    hubs = build_neighbor_hubs(data["neighbors"])
    diagnostic_only = data["is_debug"] or data["is_partial"]
    claims = build_claim_assessment(
        comparison,
        horizon_group,
        channel_summary,
        data["manifest"],
        diagnostic_only=diagnostic_only,
    )

    tables = {
        "model_comparison.csv": comparison,
        "geometry_comparison.csv": geometry,
        "horizon_gain_by_lead.csv": horizon_by_lead,
        "horizon_group_comparison.csv": horizon_group,
        "channel_gain_by_model.csv": channel_by_model,
        "channel_gain_summary.csv": channel_summary,
        "channel_gain_by_difficulty.csv": difficulty,
        "neighbor_hubs.csv": hubs,
        "claim_assessment.csv": pd.DataFrame(claims),
    }
    for filename, frame in tables.items():
        frame.to_csv(output_dir / filename, index=False)

    plot_errors: list[str] = []
    figures: list[str] = []
    try:
        figures = generate_figures(
            output_dir,
            comparison,
            horizon_by_lead,
            channel_by_model,
            data["overlap"],
        )
    except Exception as error:  # Tables and report remain usable without plots.
        plot_errors.append(f"{type(error).__name__}: {error}")

    report = render_report(
        data,
        comparison,
        geometry,
        horizon_group,
        channel_summary,
        difficulty,
        hubs,
        claims,
        figures,
    )
    (output_dir / "research_report.md").write_text(report, encoding="utf-8")
    analysis_manifest = {
        "status": "complete",
        "generated_at": pd.Timestamp.now(tz="Asia/Seoul").isoformat(),
        "source_dir": str(input_dir.resolve()),
        "diagnostic_only": diagnostic_only,
        "debug_run": data["is_debug"],
        "partial_model_matrix": data["is_partial"],
        "models": data["manifest"]["experiment"]["models"],
        "metric_scope": "train-standardized MSE and MAE",
        "statistical_scope": "single-seed descriptive; no uncertainty inference",
        "plot_errors": plot_errors,
        "figures": figures,
        "tables": list(tables),
    }
    (output_dir / "analysis_manifest.json").write_text(
        json.dumps(analysis_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return analysis_manifest


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.wait:
        wait_until_ready(args.input_dir, args.poll_seconds, args.timeout_hours)
    manifest = analyze(
        args.input_dir,
        args.output_dir,
        allow_debug=args.allow_debug,
        allow_partial_models=args.allow_partial_models,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    print(f"report={args.output_dir / 'research_report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
