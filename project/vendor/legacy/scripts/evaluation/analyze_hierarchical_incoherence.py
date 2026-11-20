from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data.io import save_csv


TRAFFIC_DIR = PROJECT_ROOT / "data" / "processed" / "traffic" / "eurocontrol_ecac4"
FORECAST_DIR = PROJECT_ROOT / "outputs" / "forecasting"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "hierarchical_incoherence_analysis"
DATE_COL = "FLT_DATE"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze additive observed and forecast hierarchical incoherence.")
    parser.add_argument("--traffic-dir", default=str(TRAFFIC_DIR), help="Processed ECAC-4 observed traffic directory.")
    parser.add_argument("--forecast-dir", default=str(FORECAST_DIR), help="Forecast output directory.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory.")
    return parser.parse_args()


def gap_metrics(frame: pd.DataFrame, *, denominator_col: str) -> dict[str, float | int | str]:
    gap = pd.to_numeric(frame["signed_gap"], errors="coerce")
    abs_gap = gap.abs()
    denominator = pd.to_numeric(frame[denominator_col], errors="coerce").abs()
    nonzero = denominator.ne(0)
    return {
        "n_rows": int(len(frame)),
        "n_dates": int(frame[DATE_COL].nunique()) if DATE_COL in frame else int(len(frame)),
        "mean_signed_gap": float(gap.mean()),
        "mean_abs_gap": float(abs_gap.mean()),
        "median_abs_gap": float(abs_gap.median()),
        "max_abs_gap": float(abs_gap.max()),
        "rmse_gap": float(math.sqrt((gap.pow(2)).mean())),
        "gap_wape": float(abs_gap.sum() / denominator.sum()) if denominator.sum() else float("nan"),
        "mean_relative_abs_gap": float((abs_gap[nonzero] / denominator[nonzero]).mean()) if nonzero.any() else float("nan"),
        "max_relative_abs_gap": float((abs_gap[nonzero] / denominator[nonzero]).max()) if nonzero.any() else float("nan"),
        "total_parent_or_direct": float(denominator.sum()),
        "total_abs_gap": float(abs_gap.sum()),
    }


def observed_europe_region(traffic_dir: Path) -> pd.DataFrame:
    total = pd.read_csv(traffic_dir / "daily_ecac4_total_traffic.csv", parse_dates=[DATE_COL])
    region_sum = (
        pd.read_csv(traffic_dir / "daily_region_traffic_ecac4.csv", parse_dates=[DATE_COL])
        .groupby(DATE_COL, as_index=False)["FLT_TOT_1"]
        .sum()
        .rename(columns={"FLT_TOT_1": "child_sum_observed"})
    )
    out = total.rename(columns={"FLT_TOT_1": "parent_observed"}).merge(region_sum, on=DATE_COL, how="outer")
    out["level"] = "Europe -> Region"
    out["parent_unit"] = "ECAC-4 Mainland"
    out["signed_gap"] = out["parent_observed"] - out["child_sum_observed"]
    return out


def observed_region_state(traffic_dir: Path) -> pd.DataFrame:
    region = pd.read_csv(traffic_dir / "daily_region_traffic_ecac4.csv", parse_dates=[DATE_COL]).rename(
        columns={"ecac4_region": "parent_unit", "FLT_TOT_1": "parent_observed"}
    )
    country_sum = (
        pd.read_csv(traffic_dir / "daily_country_traffic_ecac4.csv", parse_dates=[DATE_COL])
        .groupby([DATE_COL, "ecac4_region"], as_index=False)["FLT_TOT_1"]
        .sum()
        .rename(columns={"ecac4_region": "parent_unit", "FLT_TOT_1": "child_sum_observed"})
    )
    out = region.merge(country_sum, on=[DATE_COL, "parent_unit"], how="outer")
    out["level"] = "Region -> State"
    out["signed_gap"] = out["parent_observed"] - out["child_sum_observed"]
    return out


def observed_state_airport(traffic_dir: Path) -> pd.DataFrame:
    country = pd.read_csv(traffic_dir / "daily_country_traffic_ecac4.csv", parse_dates=[DATE_COL]).rename(
        columns={"country_standard": "parent_unit", "FLT_TOT_1": "parent_observed"}
    )
    airport_sum = (
        pd.read_csv(traffic_dir / "daily_airport_traffic_ecac4.csv", parse_dates=[DATE_COL])
        .groupby([DATE_COL, "country_standard"], as_index=False)["FLT_TOT_1"]
        .sum()
        .rename(columns={"country_standard": "parent_unit", "FLT_TOT_1": "child_sum_observed"})
    )
    out = country[[DATE_COL, "parent_unit", "parent_observed"]].merge(airport_sum, on=[DATE_COL, "parent_unit"], how="outer")
    out["level"] = "State -> Airport"
    out["signed_gap"] = out["parent_observed"] - out["child_sum_observed"]
    return out


def observed_incoherence_tables(traffic_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_date = pd.concat(
        [
            observed_europe_region(traffic_dir),
            observed_region_state(traffic_dir),
            observed_state_airport(traffic_dir),
        ],
        ignore_index=True,
    )
    by_date["abs_gap"] = by_date["signed_gap"].abs()
    by_date["relative_abs_gap"] = by_date["abs_gap"] / by_date["parent_observed"].abs().where(by_date["parent_observed"].ne(0))
    summary_rows = []
    for (level, parent_unit), group in by_date.groupby(["level", "parent_unit"], dropna=False):
        row = {"analysis_type": "observed_additive", "level": level, "parent_unit": parent_unit}
        row.update(gap_metrics(group, denominator_col="parent_observed"))
        summary_rows.append(row)
    return by_date.sort_values(["level", "parent_unit", DATE_COL]), pd.DataFrame(summary_rows).sort_values(
        ["level", "gap_wape", "max_abs_gap", "parent_unit"], ascending=[True, False, False, True]
    )


def standardize_forecast_gap(
    frame: pd.DataFrame,
    *,
    level: str,
    parent_unit_col: str | None,
    parent_forecast_col: str,
    child_sum_forecast_col: str,
    actual_col: str | None = None,
) -> pd.DataFrame:
    out = frame.copy()
    out[DATE_COL] = pd.to_datetime(out[DATE_COL])
    out["level"] = level
    out["parent_unit"] = out[parent_unit_col] if parent_unit_col else "ECAC-4 Mainland"
    out["parent_direct_forecast"] = pd.to_numeric(out[parent_forecast_col], errors="coerce")
    out["child_sum_forecast"] = pd.to_numeric(out[child_sum_forecast_col], errors="coerce")
    out["signed_gap"] = out["parent_direct_forecast"] - out["child_sum_forecast"]
    out["abs_gap"] = out["signed_gap"].abs()
    out["relative_abs_gap"] = out["abs_gap"] / out["parent_direct_forecast"].abs().where(out["parent_direct_forecast"].ne(0))
    if actual_col and actual_col in out:
        out["actual_parent"] = pd.to_numeric(out[actual_col], errors="coerce")
    else:
        out["actual_parent"] = pd.NA
    keep = [
        DATE_COL,
        "forecast_mode",
        "level",
        "parent_unit",
        "actual_parent",
        "parent_direct_forecast",
        "child_sum_forecast",
        "signed_gap",
        "abs_gap",
        "relative_abs_gap",
    ]
    return out[keep]


def read_optional(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


def forecast_incoherence_tables(forecast_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    europe_base = forecast_dir / "europe_region_lstm_base_forecasts"
    for mode in ["one_step", "recursive"]:
        data = read_optional(europe_base / f"europe_region_lstm_forecasts_{mode}.csv")
        if data is not None:
            frames.append(
                standardize_forecast_gap(
                    data,
                    level="Europe -> Region",
                    parent_unit_col=None,
                    parent_forecast_col="europe_direct",
                    child_sum_forecast_col="bottom_up_region",
                    actual_col="actual_europe",
                )
            )

    region_base = forecast_dir / "region_state_lstm_base_forecasts"
    for mode in ["one_step", "recursive"]:
        data = read_optional(region_base / f"region_state_lstm_forecasts_{mode}.csv")
        if data is not None:
            frames.append(
                standardize_forecast_gap(
                    data,
                    level="Region -> State",
                    parent_unit_col="REGION",
                    parent_forecast_col="region_direct",
                    child_sum_forecast_col="bottom_up_state",
                    actual_col="actual_region",
                )
            )

    state_base = forecast_dir / "state_airport_lstm_base_forecasts"
    for mode in ["one_step", "recursive"]:
        data = read_optional(state_base / f"state_airport_lstm_state_forecasts_{mode}.csv")
        if data is not None:
            frames.append(
                standardize_forecast_gap(
                    data,
                    level="State -> Airport",
                    parent_unit_col="STATE_NAME",
                    parent_forecast_col="state_direct_forecast",
                    child_sum_forecast_col="bottom_up_airport",
                    actual_col="actual_state_total",
                )
            )

    if not frames:
        return pd.DataFrame(), pd.DataFrame()
    by_date = pd.concat(frames, ignore_index=True).sort_values(["level", "forecast_mode", "parent_unit", DATE_COL])
    summary_rows = []
    for (level, parent_unit, mode), group in by_date.groupby(["level", "parent_unit", "forecast_mode"], dropna=False):
        row = {"analysis_type": "forecast_incoherence", "level": level, "parent_unit": parent_unit, "forecast_mode": mode}
        row.update(gap_metrics(group, denominator_col="parent_direct_forecast"))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).sort_values(
        ["level", "forecast_mode", "gap_wape", "max_abs_gap", "parent_unit"],
        ascending=[True, True, False, False, True],
    )
    return by_date, summary


def plot_forecast_summary(summary: pd.DataFrame, out_dir: Path) -> None:
    if summary.empty:
        return
    plt.style.use("seaborn-v0_8-whitegrid")
    for level, group in summary.groupby("level"):
        plot_data = group.sort_values("gap_wape", ascending=False).head(25).copy()
        labels = plot_data["forecast_mode"] + " | " + plot_data["parent_unit"].astype(str)
        fig, ax = plt.subplots(figsize=(11, max(4.5, 0.32 * len(plot_data))))
        ax.barh(labels, plot_data["gap_wape"], color="#4C78A8")
        ax.invert_yaxis()
        ax.set_xlabel("Forecast gap WAPE")
        ax.set_title(f"Highest Hierarchical Forecast Incoherence: {level}")
        fig.tight_layout()
        safe_level = level.lower().replace(" -> ", "_to_").replace(" ", "_")
        fig.savefig(out_dir / f"forecast_gap_wape_top_{safe_level}.png", dpi=160)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    observed_by_date, observed_summary = observed_incoherence_tables(Path(args.traffic_dir))
    forecast_by_date, forecast_summary = forecast_incoherence_tables(Path(args.forecast_dir))

    save_csv(observed_by_date, out_dir / "observed_additive_incoherence_by_date.csv")
    save_csv(observed_summary, out_dir / "observed_additive_incoherence_summary.csv")
    if not forecast_by_date.empty:
        save_csv(forecast_by_date, out_dir / "forecast_hierarchical_incoherence_by_date.csv")
        save_csv(forecast_summary, out_dir / "forecast_hierarchical_incoherence_summary.csv")
        save_csv(
            forecast_summary.sort_values(["gap_wape", "max_abs_gap"], ascending=[False, False]).head(30),
            out_dir / "forecast_hierarchical_incoherence_top30.csv",
        )
        plot_forecast_summary(forecast_summary, out_dir)

    print(f"Saved hierarchical incoherence analysis: {out_dir}")
    print("\nObserved additive summary by level:")
    print(
        observed_summary.groupby("level")
        .agg(max_gap_wape=("gap_wape", "max"), max_abs_gap=("max_abs_gap", "max"), total_abs_gap=("total_abs_gap", "sum"))
        .to_string()
    )
    if not forecast_summary.empty:
        print("\nForecast incoherence summary by level/mode:")
        print(
            forecast_summary.groupby(["level", "forecast_mode"])
            .agg(mean_gap_wape=("gap_wape", "mean"), max_gap_wape=("gap_wape", "max"), total_abs_gap=("total_abs_gap", "sum"))
            .to_string()
        )
        print("\nTop forecast incoherence rows:")
        print(
            forecast_summary.sort_values(["gap_wape", "max_abs_gap"], ascending=[False, False])
            .head(12)[["level", "parent_unit", "forecast_mode", "gap_wape", "mean_abs_gap", "max_abs_gap"]]
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
