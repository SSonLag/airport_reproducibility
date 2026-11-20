from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "interim" / "airport_traffic_APT_traffic.csv"
DEFAULT_MAPPING_INPUT = PROJECT_ROOT / "data" / "processed" / "mapping" / "APT_traffic_list.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "APT" / "temporal_coverage"

DATE_COLUMN = "FLT_DATE"
APT_TRAFFIC_COLUMNS = ["FLT_DEP_IFR_2", "FLT_ARR_IFR_2", "FLT_TOT_IFR_2"]
PERIODS = [
    ("PRE_COVID", "2016-01-01", "2020-02-29"),
    ("INTER_COVID", "2020-03-01", "2023-05-31"),
    ("POST_COVID", "2023-06-01", "2026-03-31"),
]
TIME_SCOPES = ["FULL_TIME", "PERIOD", "YEAR", "MONTH", "WEEK", "DAY"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize APT traffic airport coverage across full-time, period, "
            "year, month, week, and day scopes."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--mapping-input", type=Path, default=DEFAULT_MAPPING_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(path, low_memory=False)
    required_columns = [
        DATE_COLUMN,
        "APT_ICAO",
        "APT_NAME",
        "STATE_NAME",
        *APT_TRAFFIC_COLUMNS,
    ]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    if df[DATE_COLUMN].isna().any():
        raise ValueError(f"Invalid {DATE_COLUMN} values found.")

    for column in APT_TRAFFIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    return df


def load_airport_universe(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Mapping file not found: {path}")

    mapping = pd.read_csv(path, low_memory=False)
    required_columns = ["APT_ICAO", "APT_NAME", "STATE_NAME"]
    missing = [column for column in required_columns if column not in mapping.columns]
    if missing:
        raise ValueError(f"Mapping file is missing required columns: {missing}")

    return mapping[required_columns].drop_duplicates("APT_ICAO").reset_index(drop=True)


def period_for_date(date: pd.Timestamp) -> str:
    for period_name, start_date, end_date in PERIODS:
        if pd.Timestamp(start_date) <= date <= pd.Timestamp(end_date):
            return period_name
    raise ValueError(f"Date is outside configured periods: {date.date()}")


def add_time_features(df: pd.DataFrame, airport_universe: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["DATE"] = out[DATE_COLUMN].dt.normalize()
    out["FULL_TIME"] = "ALL"
    out["PERIOD"] = out[DATE_COLUMN].map(period_for_date)
    out["YEAR"] = out[DATE_COLUMN].dt.year.astype(str)
    out["MONTH"] = out[DATE_COLUMN].dt.to_period("M").astype(str)
    iso_calendar = out[DATE_COLUMN].dt.isocalendar()
    out["WEEK"] = iso_calendar["year"].astype(str) + "-W" + iso_calendar["week"].astype(str).str.zfill(2)
    out["DAY"] = out[DATE_COLUMN].dt.strftime("%Y-%m-%d")
    out["HAS_APT_TRAFFIC"] = out[APT_TRAFFIC_COLUMNS].notna().any(axis=1)
    out["VALID_APT_ICAO"] = out["APT_ICAO"].where(out["APT_ICAO"].isin(set(airport_universe["APT_ICAO"])))
    return out


def build_time_index(df: pd.DataFrame) -> pd.DataFrame:
    min_date = df["DATE"].min()
    max_date = df["DATE"].max()
    all_dates = pd.date_range(min_date, max_date, freq="D")
    rows = [
        {
            "time_scope": "FULL_TIME",
            "time_value": "ALL",
            "start_date": min_date,
            "end_date": max_date,
            "calendar_days": len(all_dates),
        }
    ]

    for period_name, start_date, end_date in PERIODS:
        start = max(pd.Timestamp(start_date), min_date)
        end = min(pd.Timestamp(end_date), max_date)
        if start <= end:
            rows.append(
                {
                    "time_scope": "PERIOD",
                    "time_value": period_name,
                    "start_date": start,
                    "end_date": end,
                    "calendar_days": (end - start).days + 1,
                }
            )

    calendar = pd.DataFrame({"DATE": all_dates})
    calendar["YEAR"] = calendar["DATE"].dt.year.astype(str)
    calendar["MONTH"] = calendar["DATE"].dt.to_period("M").astype(str)
    iso_calendar = calendar["DATE"].dt.isocalendar()
    calendar["WEEK"] = (
        iso_calendar["year"].astype(str) + "-W" + iso_calendar["week"].astype(str).str.zfill(2)
    )
    calendar["DAY"] = calendar["DATE"].dt.strftime("%Y-%m-%d")

    for scope in ["YEAR", "MONTH", "WEEK", "DAY"]:
        scoped = (
            calendar.groupby(scope, dropna=False)
            .agg(start_date=("DATE", "min"), end_date=("DATE", "max"), calendar_days=("DATE", "size"))
            .reset_index()
            .rename(columns={scope: "time_value"})
        )
        scoped["time_scope"] = scope
        rows.extend(scoped[["time_scope", "time_value", "start_date", "end_date", "calendar_days"]].to_dict("records"))

    return pd.DataFrame(rows)


def summarize_scope(df: pd.DataFrame, time_scope: str) -> pd.DataFrame:
    work = df.copy()
    work["time_scope"] = time_scope
    work["time_value"] = work[time_scope]
    group_columns = ["time_scope", "time_value"]
    summary = (
        work.groupby(group_columns, dropna=False)
        .agg(
            valid_rows=(DATE_COLUMN, "size"),
            apt_rows=("HAS_APT_TRAFFIC", "sum"),
            unique_dates=("DATE", "nunique"),
            valid_airports=("VALID_APT_ICAO", "nunique"),
            valid_states=("STATE_NAME", "nunique"),
            apt_dep_total=("FLT_DEP_IFR_2", "sum"),
            apt_arr_total=("FLT_ARR_IFR_2", "sum"),
            apt_total=("FLT_TOT_IFR_2", "sum"),
        )
        .reset_index()
    )
    return summary


def summarize_all_scopes(df: pd.DataFrame) -> pd.DataFrame:
    time_index = build_time_index(df)
    frames = [summarize_scope(df, scope) for scope in TIME_SCOPES]
    summary = time_index.merge(pd.concat(frames, ignore_index=True), on=["time_scope", "time_value"], how="left")

    count_columns = [
        "valid_rows",
        "apt_rows",
        "unique_dates",
        "valid_airports",
        "valid_states",
        "apt_dep_total",
        "apt_arr_total",
        "apt_total",
    ]
    summary[count_columns] = summary[count_columns].fillna(0)
    for column in count_columns:
        if column not in {"apt_dep_total", "apt_arr_total", "apt_total"}:
            summary[column] = summary[column].astype(int)

    summary["expected_rows"] = summary["valid_airports"] * summary["calendar_days"]
    summary["date_coverage_pct"] = (
        summary["unique_dates"] / summary["calendar_days"].where(summary["calendar_days"].ne(0)) * 100
    )
    summary["row_date_coverage"] = (
        summary["valid_rows"]
        / summary["expected_rows"].where(summary["expected_rows"].ne(0))
        * 100
    )
    summary["apt_coverage"] = (
        summary["apt_rows"] / summary["valid_rows"].where(summary["valid_rows"].ne(0)) * 100
    )
    summary["avg_rows_per_observed_day"] = summary["valid_rows"] / summary["unique_dates"].where(summary["unique_dates"].ne(0))
    summary["avg_apt_traffic_rows_per_observed_day"] = (
        summary["apt_rows"] / summary["unique_dates"].where(summary["unique_dates"].ne(0))
    )

    scope_order = {scope: i for i, scope in enumerate(TIME_SCOPES)}
    summary["time_scope_order"] = summary["time_scope"].map(scope_order)
    output_columns = [
        "time_scope",
        "time_value",
        "start_date",
        "end_date",
        "calendar_days",
        "valid_airports",
        "expected_rows",
        "valid_rows",
        "apt_rows",
        "apt_coverage",
        "unique_dates",
        "date_coverage_pct",
        "row_date_coverage",
        "valid_states",
        "avg_rows_per_observed_day",
        "avg_apt_traffic_rows_per_observed_day",
        "apt_dep_total",
        "apt_arr_total",
        "apt_total",
    ]
    return (
        summary.sort_values(["time_scope_order", "start_date", "time_value"])
        .drop(columns="time_scope_order")
        .reset_index(drop=True)[output_columns]
    )


def write_outputs(summary: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "coverage_temporal_all_scopes.csv", index=False, encoding="utf-8-sig")
    for scope in TIME_SCOPES:
        scope_summary = summary[summary["time_scope"] == scope]
        scope_summary.to_csv(
            output_dir / f"coverage_temporal_{scope.lower()}.csv",
            index=False,
            encoding="utf-8-sig",
        )


def main() -> int:
    args = parse_args()
    airport_universe = load_airport_universe(args.mapping_input)
    df = add_time_features(load_dataset(args.input), airport_universe)
    summary = summarize_all_scopes(df)
    write_outputs(summary, args.output_dir)

    print(f"Input: {args.input}")
    print(f"Mapping input: {args.mapping_input}")
    print(f"Output dir: {args.output_dir}")
    print(f"Date range: {df[DATE_COLUMN].min().date()} to {df[DATE_COLUMN].max().date()}")
    print(
        "valid_airports: valid airports observed within each "
        "time_scope/time_value"
    )
    print()
    print("[Full-time temporal coverage]")
    print(summary[summary["time_scope"] == "FULL_TIME"].to_string(index=False))
    print()
    print("[Period temporal coverage]")
    print(summary[summary["time_scope"] == "PERIOD"].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
