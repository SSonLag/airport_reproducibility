from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "interim" / "airport_traffic_APT_traffic.csv"
DEFAULT_APT_MAPPING = PROJECT_ROOT / "data" / "processed" / "mapping" / "APT_traffic_list.csv"
DEFAULT_REGION_MAPPING = PROJECT_ROOT / "data" / "external" / "mappings" / "eurocontrol_ecac4_prefix_mapping.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "APT" / "hierarchy_nm_apt_discrepancy"

DATE_COLUMN = "FLT_DATE"
NM_TRAFFIC_COLUMN = "FLT_TOT_1"
APT_TRAFFIC_COLUMN = "FLT_TOT_IFR_2"
APT_TRAFFIC_COLUMNS = ["FLT_DEP_IFR_2", "FLT_ARR_IFR_2", "FLT_TOT_IFR_2"]
PERIOD_COLUMNS = {
    "PRE_COVID": ("2016-01-01", "2020-02-29"),
    "INTER_COVID": ("2020-03-01", "2023-05-31"),
    "POST_COVID": ("2023-06-01", "2026-03-31"),
}
LEVEL_GROUPS = {
    "airport": ["APT_ICAO", "APT_NAME", "STATE_NAME", "ECAC_REGION"],
    "state": ["STATE_NAME", "ECAC_REGION"],
    "region": ["ECAC_REGION"],
    "europe": [],
}
TIME_SCOPES = ["FULL_TIME", "PERIOD", "YEAR", "MONTH", "WEEK", "DAY"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare NM traffic and APT traffic discrepancies across airport/state/region/Europe levels."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--apt-mapping", type=Path, default=DEFAULT_APT_MAPPING)
    parser.add_argument("--region-mapping", type=Path, default=DEFAULT_REGION_MAPPING)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def load_csv(path: Path, source_name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{source_name} not found: {path}")
    return pd.read_csv(path, low_memory=False)


def validate_columns(df: pd.DataFrame, required_columns: list[str], source_name: str) -> None:
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"{source_name} is missing required columns: {missing}")


def load_traffic(path: Path) -> pd.DataFrame:
    df = load_csv(path, "APT traffic dataset")
    validate_columns(
        df,
        [
            DATE_COLUMN,
            "APT_ICAO",
            "APT_NAME",
            "STATE_NAME",
            NM_TRAFFIC_COLUMN,
            *APT_TRAFFIC_COLUMNS,
        ],
        "APT traffic dataset",
    )
    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    if df[DATE_COLUMN].isna().any():
        raise ValueError(f"Invalid {DATE_COLUMN} values found.")

    for column in [NM_TRAFFIC_COLUMN, *APT_TRAFFIC_COLUMNS]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["MONTH"] = df[DATE_COLUMN].dt.to_period("M").astype(str)
    iso_calendar = df[DATE_COLUMN].dt.isocalendar()
    df["YEAR"] = df[DATE_COLUMN].dt.year.astype(str)
    df["WEEK"] = iso_calendar["year"].astype(str) + "-W" + iso_calendar["week"].astype(str).str.zfill(2)
    df["DAY"] = df[DATE_COLUMN].dt.strftime("%Y-%m-%d")
    df["HAS_APT_TRAFFIC"] = df[APT_TRAFFIC_COLUMNS].notna().any(axis=1)
    return df


def normalize_bool_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for column in columns:
        if out[column].dtype == bool:
            continue
        out[column] = out[column].astype(str).str.strip().str.lower().map({"true": True, "false": False})
        if out[column].isna().any():
            raise ValueError(f"Column has non-boolean values: {column}")
    return out


def load_apt_mapping(path: Path) -> pd.DataFrame:
    mapping = load_csv(path, "APT traffic mapping")
    validate_columns(mapping, ["APT_ICAO", "APT_NAME", "STATE_NAME", *PERIOD_COLUMNS.keys()], "APT traffic mapping")
    return normalize_bool_columns(mapping, list(PERIOD_COLUMNS.keys()))


def load_region_mapping(path: Path) -> pd.DataFrame:
    mapping = load_csv(path, "ECAC region mapping")
    validate_columns(mapping, ["icao_prefix2", "ecac4_region"], "ECAC region mapping")
    return mapping[["icao_prefix2", "ecac4_region"]].drop_duplicates()


def attach_region(df: pd.DataFrame, region_mapping: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["icao_prefix2"] = out["APT_ICAO"].astype(str).str[:2]
    out = out.merge(region_mapping, on="icao_prefix2", how="left")
    out = out.rename(columns={"ecac4_region": "ECAC_REGION"})
    missing = out[out["ECAC_REGION"].isna()][["APT_ICAO", "APT_NAME", "STATE_NAME"]].drop_duplicates()
    if not missing.empty:
        raise ValueError(f"Missing ECAC region mapping for airports:\n{missing.to_string(index=False)}")
    return out.drop(columns="icao_prefix2")


def period_for_date(date: pd.Timestamp) -> str:
    for period_name, (start_date, end_date) in PERIOD_COLUMNS.items():
        if pd.Timestamp(start_date) <= date <= pd.Timestamp(end_date):
            return period_name
    raise ValueError(f"Date outside configured periods: {date.date()}")


def add_period(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["PERIOD"] = out[DATE_COLUMN].map(period_for_date)
    return out


def time_value_column(df: pd.DataFrame, time_scope: str) -> pd.Series:
    if time_scope == "FULL_TIME":
        return pd.Series("ALL", index=df.index)
    if time_scope in {"PERIOD", "YEAR", "MONTH", "WEEK", "DAY"}:
        return df[time_scope]
    raise ValueError(f"Unsupported time scope: {time_scope}")


def pearson_by_group(df: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    x_column = "apt_traffic_daily"
    y_column = "nm_traffic_daily"
    prepared = df[group_columns + [x_column, y_column]].copy()
    prepared["_xy"] = prepared[x_column] * prepared[y_column]
    prepared["_x2"] = prepared[x_column].pow(2)
    prepared["_y2"] = prepared[y_column].pow(2)

    stats = (
        prepared.groupby(group_columns, dropna=False)
        .agg(
            n=(x_column, "size"),
            sum_x=(x_column, "sum"),
            sum_y=(y_column, "sum"),
            sum_xy=("_xy", "sum"),
            sum_x2=("_x2", "sum"),
            sum_y2=("_y2", "sum"),
        )
        .reset_index()
    )
    numerator = stats["n"] * stats["sum_xy"] - stats["sum_x"] * stats["sum_y"]
    x_denominator = stats["n"] * stats["sum_x2"] - stats["sum_x"].pow(2)
    y_denominator = stats["n"] * stats["sum_y2"] - stats["sum_y"].pow(2)
    denominator = (x_denominator * y_denominator).pow(0.5)
    valid = (stats["n"] >= 2) & denominator.gt(0)
    stats["pearson_correlation"] = np.where(valid, numerator / denominator, np.nan)
    return stats[group_columns + ["pearson_correlation"]]


def aggregate_hierarchy(
    df: pd.DataFrame,
    time_scope: str,
    hierarchy_level: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = df.copy()
    out["time_scope"] = time_scope
    out["time_value"] = time_value_column(out, time_scope)
    out["apt_nm_row_difference"] = out[APT_TRAFFIC_COLUMN] - out[NM_TRAFFIC_COLUMN]
    out["apt_nm_row_abs_difference"] = out["apt_nm_row_difference"].abs()
    airport_denominators = (
        out.groupby(["time_scope", "time_value"], dropna=False)["APT_ICAO"]
        .nunique()
        .rename("airport_denominator")
        .reset_index()
    )

    group_columns = ["time_scope", "time_value", *LEVEL_GROUPS[hierarchy_level]]
    coverage = (
        out.groupby(group_columns, dropna=False)
        .agg(
            rows=(DATE_COLUMN, "size"),
            unique_dates=(DATE_COLUMN, "nunique"),
            airports=("APT_ICAO", "nunique"),
            apt_observed_rows=("HAS_APT_TRAFFIC", "sum"),
            traffic_total=(NM_TRAFFIC_COLUMN, "sum"),
        )
        .reset_index()
    )

    common = out[out["HAS_APT_TRAFFIC"]].copy()
    daily_group_columns = [*group_columns, "DAY"]
    daily_points = (
        common.groupby(daily_group_columns, dropna=False)
        .agg(
            daily_rows=(DATE_COLUMN, "size"),
            nm_traffic_daily=(NM_TRAFFIC_COLUMN, "sum"),
            apt_traffic_daily=(APT_TRAFFIC_COLUMN, "sum"),
            row_apt_nm_abs_difference=("apt_nm_row_abs_difference", "sum"),
        )
        .reset_index()
    )
    daily_points["hierarchy_level"] = hierarchy_level
    daily_points["apt_nm_daily_difference"] = (
        daily_points["apt_traffic_daily"] - daily_points["nm_traffic_daily"]
    )
    daily_points["apt_nm_daily_abs_difference"] = daily_points["apt_nm_daily_difference"].abs()
    daily_points["apt_nm_daily_squared_difference"] = daily_points["apt_nm_daily_difference"].pow(2)

    metrics = (
        daily_points.groupby(group_columns, dropna=False)
        .agg(
            daily_points=("DAY", "size"),
            nm_traffic_total=("nm_traffic_daily", "sum"),
            apt_traffic_total=("apt_traffic_daily", "sum"),
            apt_nm_difference=("apt_nm_daily_difference", "sum"),
            apt_nm_abs_difference=("apt_nm_daily_abs_difference", "sum"),
            sum_squared_difference=("apt_nm_daily_squared_difference", "sum"),
            row_apt_nm_abs_difference=("row_apt_nm_abs_difference", "sum"),
        )
        .reset_index()
    )

    pearson = pearson_by_group(daily_points, group_columns)

    aggregated = coverage.merge(metrics, on=group_columns, how="left").merge(
        pearson,
        on=group_columns,
        how="left",
    ).merge(
        airport_denominators,
        on=["time_scope", "time_value"],
        how="left",
    )
    aggregated["hierarchy_level"] = hierarchy_level
    aggregated["apt_missing_rows"] = aggregated["rows"] - aggregated["apt_observed_rows"]
    aggregated["apt_missing_rate"] = aggregated["apt_missing_rows"] / aggregated["rows"].where(aggregated["rows"].ne(0))
    aggregated["apt_observed_rate"] = aggregated["apt_observed_rows"] / aggregated["rows"].where(aggregated["rows"].ne(0))
    aggregated["apt_nm_difference_share"] = aggregated["apt_nm_difference"] / aggregated["apt_traffic_total"].where(
        aggregated["apt_traffic_total"].ne(0)
    )
    aggregated["wape_apt_nm"] = aggregated["apt_nm_abs_difference"] / aggregated["apt_traffic_total"].where(
        aggregated["apt_traffic_total"].ne(0)
    )
    aggregated["mae_apt_nm"] = aggregated["apt_nm_abs_difference"] / aggregated["daily_points"].where(
        aggregated["daily_points"].ne(0)
    )
    aggregated["rmse_apt_nm"] = (
        aggregated["sum_squared_difference"] / aggregated["daily_points"].where(
            aggregated["daily_points"].ne(0)
        )
    ).pow(0.5)
    aggregated["mae_apt_nm_per_apt"] = aggregated["apt_nm_abs_difference"] / aggregated[
        "airport_denominator"
    ].where(aggregated["airport_denominator"].ne(0))
    aggregated["rmse_apt_nm_per_apt"] = (
        aggregated["sum_squared_difference"] / aggregated["airport_denominator"].where(
            aggregated["airport_denominator"].ne(0)
        )
    ).pow(0.5)
    return aggregated, daily_points


def build_hierarchy_detail(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    daily_frames = []
    for time_scope in TIME_SCOPES:
        for hierarchy_level in LEVEL_GROUPS:
            detail, daily_points = aggregate_hierarchy(df, time_scope, hierarchy_level)
            frames.append(detail)
            daily_frames.append(daily_points)

    detail = pd.concat(frames, ignore_index=True)
    daily_detail = pd.concat(daily_frames, ignore_index=True)
    sort_columns = ["time_scope", "time_value", "hierarchy_level", *LEVEL_GROUPS["airport"]]
    existing_sort_columns = [column for column in sort_columns if column in detail.columns]
    daily_sort_columns = ["time_scope", "time_value", "hierarchy_level", *LEVEL_GROUPS["airport"], "DAY"]
    existing_daily_sort_columns = [column for column in daily_sort_columns if column in daily_detail.columns]
    return (
        detail.sort_values(existing_sort_columns).reset_index(drop=True),
        daily_detail.sort_values(existing_daily_sort_columns).reset_index(drop=True),
    )


def summarize_hierarchy_detail(detail: pd.DataFrame, daily_detail: pd.DataFrame) -> pd.DataFrame:
    group_columns = ["time_scope", "time_value", "hierarchy_level"]
    summary = (
        detail.groupby(group_columns, dropna=False)
        .agg(
            groups=("rows", "size"),
            rows=("rows", "sum"),
            unique_dates=("unique_dates", "max"),
            airport_denominator=("airport_denominator", "max"),
            daily_points=("daily_points", "sum"),
            traffic_total=("traffic_total", "sum"),
            nm_traffic_total=("nm_traffic_total", "sum"),
            apt_traffic_total=("apt_traffic_total", "sum"),
            apt_nm_difference=("apt_nm_difference", "sum"),
            sum_hierarchical_difference=("apt_nm_abs_difference", "sum"),
            sum_squared_difference=("sum_squared_difference", "sum"),
            row_apt_nm_abs_difference=("row_apt_nm_abs_difference", "sum"),
        )
        .reset_index()
    )
    apt_missing_rows = detail.groupby(group_columns, dropna=False)["apt_missing_rows"].sum().reset_index(name="apt_missing_rows")
    summary = summary.merge(apt_missing_rows, on=group_columns, how="left")
    summary["apt_missing_rate"] = summary["apt_missing_rows"] / summary["rows"].where(summary["rows"].ne(0))
    summary = summary.drop(columns="apt_missing_rows")
    summary["apt_nm_difference_share"] = summary["apt_nm_difference"] / summary["apt_traffic_total"].where(
        summary["apt_traffic_total"].ne(0)
    )
    summary["wape_apt_nm"] = summary["sum_hierarchical_difference"] / summary["apt_traffic_total"].where(
        summary["apt_traffic_total"].ne(0)
    )
    summary["mae_apt_nm"] = summary["sum_hierarchical_difference"] / summary["daily_points"].where(
        summary["daily_points"].ne(0)
    )
    summary["rmse_apt_nm"] = (
        summary["sum_squared_difference"] / summary["daily_points"].where(
            summary["daily_points"].ne(0)
        )
    ).pow(0.5)
    summary["mae_apt_nm_per_apt"] = summary["sum_hierarchical_difference"] / summary[
        "airport_denominator"
    ].where(summary["airport_denominator"].ne(0))
    summary["rmse_apt_nm_per_apt"] = (
        summary["sum_squared_difference"] / summary["airport_denominator"].where(
            summary["airport_denominator"].ne(0)
        )
    ).pow(0.5)

    correlations = pearson_by_group(daily_detail, group_columns)
    return summary.merge(correlations, on=group_columns, how="left")


def write_output(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def summary_output_columns(summary: pd.DataFrame) -> list[str]:
    preferred = [
        "time_scope",
        "time_value",
        "hierarchy_level",
        "groups",
        "rows",
        "unique_dates",
        "airport_denominator",
        "daily_points",
        "apt_missing_rate",
        "traffic_total",
        "nm_traffic_total",
        "apt_traffic_total",
        "apt_nm_difference",
        "sum_hierarchical_difference",
        "apt_nm_difference_share",
        "wape_apt_nm",
        "mae_apt_nm_per_apt",
        "rmse_apt_nm_per_apt",
        "sum_squared_difference",
        "row_apt_nm_abs_difference",
        "pearson_correlation",
    ]
    return [column for column in preferred if column in summary.columns]


def main() -> int:
    args = parse_args()
    traffic = add_period(attach_region(load_traffic(args.input), load_region_mapping(args.region_mapping)))
    load_apt_mapping(args.apt_mapping)

    detail, daily_detail = build_hierarchy_detail(traffic)
    summary = summarize_hierarchy_detail(detail, daily_detail)
    summary = summary[summary_output_columns(summary)]

    write_output(detail, args.output_dir / "coverage_hierarchy_detail.csv")
    write_output(daily_detail, args.output_dir / "coverage_hierarchy_daily_points.csv")
    write_output(summary, args.output_dir / "coverage_hierarchy_summary.csv")

    print(f"Input: {args.input}")
    print(f"APT mapping: {args.apt_mapping}")
    print(f"Region mapping: {args.region_mapping}")
    print(f"Output dir: {args.output_dir}")
    print()
    print("[Full-time hierarchy coverage and APT-NM difference]")
    full_time = summary[summary["time_scope"] == "FULL_TIME"][
        [
            "time_scope",
            "time_value",
            "hierarchy_level",
            "groups",
            "rows",
            "apt_missing_rate",
            "nm_traffic_total",
            "apt_traffic_total",
            "apt_nm_difference",
            "apt_nm_difference_share",
            "wape_apt_nm",
            "mae_apt_nm_per_apt",
            "rmse_apt_nm_per_apt",
            "pearson_correlation",
        ]
    ]
    print(full_time.sort_values("hierarchy_level").to_string(index=False))
    print()
    print("[Period hierarchy coverage and APT-NM difference]")
    period = summary[summary["time_scope"] == "PERIOD"][
        [
            "time_value",
            "hierarchy_level",
            "groups",
            "rows",
            "apt_missing_rate",
            "nm_traffic_total",
            "apt_traffic_total",
            "apt_nm_difference",
            "apt_nm_difference_share",
            "wape_apt_nm",
            "mae_apt_nm_per_apt",
            "rmse_apt_nm_per_apt",
            "pearson_correlation",
        ]
    ]
    print(period.sort_values(["time_value", "hierarchy_level"]).to_string(index=False))
    print()
    print("[Year hierarchy coverage and APT-NM difference]")
    year = summary[summary["time_scope"] == "YEAR"][
        [
            "time_value",
            "hierarchy_level",
            "groups",
            "rows",
            "apt_missing_rate",
            "apt_nm_difference",
            "apt_nm_difference_share",
            "wape_apt_nm",
            "mae_apt_nm_per_apt",
            "rmse_apt_nm_per_apt",
        ]
    ]
    print(year.sort_values(["time_value", "hierarchy_level"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
