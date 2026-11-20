from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "interim" / "airport_traffic_APT_traffic.csv"
DEFAULT_MAPPING_INPUT = PROJECT_ROOT / "data" / "processed" / "mapping" / "APT_traffic_list.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "APT" / "check_2018_panel"

DATE_COLUMN = "FLT_DATE"
YEAR = 2018
NM_TRAFFIC_COLUMN = "FLT_TOT_1"
APT_TRAFFIC_COLUMN = "FLT_TOT_IFR_2"
APT_TRAFFIC_COLUMNS = ["FLT_DEP_IFR_2", "FLT_ARR_IFR_2", "FLT_TOT_IFR_2"]
PANEL_THRESHOLDS = {
    "full_panel": 1.00,
    "coverage_95_panel": 0.95,
    "coverage_90_panel": 0.90,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check 2018 APT airport-date panel completeness and airport-set stability."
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
        NM_TRAFFIC_COLUMN,
        *APT_TRAFFIC_COLUMNS,
    ]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    if df[DATE_COLUMN].isna().any():
        raise ValueError(f"Invalid {DATE_COLUMN} values found.")

    for column in [NM_TRAFFIC_COLUMN, *APT_TRAFFIC_COLUMNS]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    return df


def load_valid_airports(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Mapping file not found: {path}")

    mapping = pd.read_csv(path, low_memory=False)
    required_columns = ["APT_ICAO", "APT_NAME", "STATE_NAME"]
    missing = [column for column in required_columns if column not in mapping.columns]
    if missing:
        raise ValueError(f"Mapping file is missing required columns: {missing}")

    return mapping[required_columns].drop_duplicates("APT_ICAO").reset_index(drop=True)


def prepare_2018_panel(df: pd.DataFrame, valid_airports: pd.DataFrame) -> pd.DataFrame:
    valid_icao = set(valid_airports["APT_ICAO"])
    out = df[(df[DATE_COLUMN].dt.year == YEAR) & (df["APT_ICAO"].isin(valid_icao))].copy()
    out["DATE"] = out[DATE_COLUMN].dt.normalize()
    out["MONTH"] = out[DATE_COLUMN].dt.to_period("M").astype(str)
    out["HAS_APT_TRAFFIC"] = out[APT_TRAFFIC_COLUMNS].notna().any(axis=1)
    out["APT_NM_DIFFERENCE"] = out[APT_TRAFFIC_COLUMN] - out[NM_TRAFFIC_COLUMN]
    out["APT_NM_ABS_DIFFERENCE"] = out["APT_NM_DIFFERENCE"].abs()
    out["APT_NM_SQUARED_DIFFERENCE"] = out["APT_NM_DIFFERENCE"].pow(2)
    return out


def build_airport_calendar(df: pd.DataFrame) -> pd.DataFrame:
    dates = pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31", freq="D")
    airports = (
        df[["APT_ICAO", "APT_NAME", "STATE_NAME"]]
        .drop_duplicates("APT_ICAO")
        .sort_values("APT_ICAO")
        .reset_index(drop=True)
    )
    calendar = airports.merge(pd.DataFrame({"DATE": dates}), how="cross")

    observed = df[["APT_ICAO", "DATE", "HAS_APT_TRAFFIC"]].copy()
    observed["HAS_VALID_ROW"] = True
    observed = observed.drop_duplicates(["APT_ICAO", "DATE"])

    panel = calendar.merge(observed, on=["APT_ICAO", "DATE"], how="left")
    panel["HAS_VALID_ROW"] = panel["HAS_VALID_ROW"].fillna(False).astype(bool)
    panel["HAS_APT_TRAFFIC"] = panel["HAS_APT_TRAFFIC"].fillna(False).astype(bool)
    panel["MONTH"] = panel["DATE"].dt.to_period("M").astype(str)
    return panel


def airport_level_completeness(panel: pd.DataFrame) -> pd.DataFrame:
    total_days = panel["DATE"].nunique()
    summary = (
        panel.groupby(["APT_ICAO", "APT_NAME", "STATE_NAME"], dropna=False)
        .agg(
            valid_row_days=("HAS_VALID_ROW", "sum"),
            apt_observed_days=("HAS_APT_TRAFFIC", "sum"),
        )
        .reset_index()
    )
    summary["total_days"] = total_days
    summary["apt_missing_days"] = summary["total_days"] - summary["apt_observed_days"]
    summary["valid_row_rate"] = summary["valid_row_days"] / summary["total_days"]
    summary["apt_observed_rate"] = summary["apt_observed_days"] / summary["total_days"]
    return summary[
        [
            "APT_ICAO",
            "APT_NAME",
            "STATE_NAME",
            "total_days",
            "valid_row_days",
            "valid_row_rate",
            "apt_observed_days",
            "apt_missing_days",
            "apt_observed_rate",
        ]
    ].sort_values(["apt_observed_days", "APT_ICAO"], ascending=[True, True])


def threshold_panel_counts(airport_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for panel_name, threshold in PANEL_THRESHOLDS.items():
        included = airport_summary[airport_summary["apt_observed_rate"] >= threshold]
        rows.append(
            {
                "panel": panel_name,
                "threshold": threshold,
                "min_apt_observed_days": int(np.ceil(threshold * 365)),
                "airports": included["APT_ICAO"].nunique(),
                "states": included["STATE_NAME"].nunique(),
            }
        )
    return pd.DataFrame(rows)


def daily_common_airport_set(panel: pd.DataFrame, airport_summary: pd.DataFrame) -> pd.DataFrame:
    s_all = set(airport_summary.loc[airport_summary["apt_observed_days"].gt(0), "APT_ICAO"])
    core_min_days = int(np.ceil(PANEL_THRESHOLDS["coverage_95_panel"] * 365))
    s_core = set(airport_summary.loc[airport_summary["apt_observed_days"].ge(core_min_days), "APT_ICAO"])

    rows = []
    for date, daily in panel.groupby("DATE", dropna=False):
        s_t = set(daily.loc[daily["HAS_APT_TRAFFIC"], "APT_ICAO"])
        rows.append(
            {
                "DATE": date,
                "apt_airports": len(s_t),
                "missing_from_all": len(s_all - s_t),
                "extra_vs_all": len(s_t - s_all),
                "jaccard_vs_all": jaccard(s_t, s_all),
                "core_airports": len(s_core),
                "missing_from_core": len(s_core - s_t),
                "extra_vs_core": len(s_t - s_core),
                "jaccard_vs_core": jaccard(s_t, s_core),
            }
        )
    return pd.DataFrame(rows).sort_values("DATE")


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return np.nan
    return len(left & right) / len(union)


def missing_spells_for_airport(airport_panel: pd.DataFrame) -> tuple[int, pd.Timestamp | pd.NaT, pd.Timestamp | pd.NaT]:
    missing = airport_panel.sort_values("DATE")[["DATE", "HAS_APT_TRAFFIC"]].copy()
    missing["IS_MISSING"] = ~missing["HAS_APT_TRAFFIC"]
    if not missing["IS_MISSING"].any():
        return 0, pd.NaT, pd.NaT

    group_id = missing["IS_MISSING"].ne(missing["IS_MISSING"].shift()).cumsum()
    spells = (
        missing[missing["IS_MISSING"]]
        .groupby(group_id)
        .agg(spell_start=("DATE", "min"), spell_end=("DATE", "max"), length=("DATE", "size"))
    )
    return int(spells["length"].max()), spells["spell_start"].min(), spells["spell_end"].max()


def missing_pattern_by_airport(panel: pd.DataFrame) -> pd.DataFrame:
    airport_summary = airport_level_completeness(panel)
    spell_rows = []
    for airport, airport_panel in panel.groupby("APT_ICAO", dropna=False):
        max_spell, first_missing, last_missing = missing_spells_for_airport(airport_panel)
        spell_rows.append(
            {
                "APT_ICAO": airport,
                "first_missing_date": first_missing,
                "last_missing_date": last_missing,
                "max_consecutive_missing_days": max_spell,
            }
        )
    spells = pd.DataFrame(spell_rows)

    monthly_missing = (
        panel.assign(MISSING_APT_TRAFFIC=~panel["HAS_APT_TRAFFIC"])
        .groupby(["APT_ICAO", "MONTH"], dropna=False)["MISSING_APT_TRAFFIC"]
        .sum()
        .unstack(fill_value=0)
        .add_prefix("missing_days_")
        .reset_index()
    )
    missing_month_counts = monthly_missing.set_index("APT_ICAO").gt(0).sum(axis=1).rename("missing_month_count")

    return (
        airport_summary.merge(spells, on="APT_ICAO", how="left")
        .merge(missing_month_counts.reset_index(), on="APT_ICAO", how="left")
        .merge(monthly_missing, on="APT_ICAO", how="left")
        .sort_values(["apt_missing_days", "max_consecutive_missing_days", "APT_ICAO"], ascending=[False, False, True])
    )


def pearson_correlation(df: pd.DataFrame) -> float:
    valid = df[[NM_TRAFFIC_COLUMN, APT_TRAFFIC_COLUMN]].dropna()
    if len(valid) < 2:
        return np.nan
    if valid[NM_TRAFFIC_COLUMN].nunique() < 2 or valid[APT_TRAFFIC_COLUMN].nunique() < 2:
        return np.nan
    return valid[NM_TRAFFIC_COLUMN].corr(valid[APT_TRAFFIC_COLUMN])


def threshold_discrepancy(df: pd.DataFrame, airport_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for panel_name, threshold in PANEL_THRESHOLDS.items():
        airports = set(airport_summary.loc[airport_summary["apt_observed_rate"] >= threshold, "APT_ICAO"])
        subset = df[df["APT_ICAO"].isin(airports) & df["HAS_APT_TRAFFIC"]].copy()
        apt_total = subset[APT_TRAFFIC_COLUMN].sum()
        abs_difference = subset["APT_NM_ABS_DIFFERENCE"].sum()
        squared_difference = subset["APT_NM_SQUARED_DIFFERENCE"].sum()
        apt_rows = len(subset)
        airports_count = len(airports)
        rows.append(
            {
                "panel": panel_name,
                "threshold": threshold,
                "airports": airports_count,
                "apt_rows": apt_rows,
                "nm_traffic_total": subset[NM_TRAFFIC_COLUMN].sum(),
                "apt_traffic_total": apt_total,
                "apt_nm_difference": subset["APT_NM_DIFFERENCE"].sum(),
                "wape": abs_difference / apt_total if apt_total else np.nan,
                "mae_per_apt": abs_difference / airports_count if airports_count else np.nan,
                "rmse_per_apt": np.sqrt(squared_difference / airports_count) if airports_count else np.nan,
                "pearson": pearson_correlation(subset),
            }
        )
    return pd.DataFrame(rows)


def state_missing_summary(airport_summary: pd.DataFrame) -> pd.DataFrame:
    return (
        airport_summary.groupby("STATE_NAME", dropna=False)
        .agg(
            airports=("APT_ICAO", "nunique"),
            total_missing_days=("apt_missing_days", "sum"),
            avg_apt_observed_rate=("apt_observed_rate", "mean"),
            min_apt_observed_rate=("apt_observed_rate", "min"),
            full_panel_airports=("apt_observed_rate", lambda values: values.ge(1.0).sum()),
            coverage_95_airports=("apt_observed_rate", lambda values: values.ge(0.95).sum()),
            coverage_90_airports=("apt_observed_rate", lambda values: values.ge(0.90).sum()),
        )
        .reset_index()
        .sort_values(["total_missing_days", "STATE_NAME"], ascending=[False, True])
    )


def core_airport_set_summary(daily_sets: pd.DataFrame) -> pd.DataFrame:
    core_airports = int(daily_sets["core_airports"].max()) if not daily_sets.empty else 0
    complete_core_dates = int(daily_sets["missing_from_core"].eq(0).sum())
    total_dates = int(len(daily_sets))
    rows = [
        {
            "metric": "total_dates",
            "value": total_dates,
        },
        {
            "metric": "core_airports",
            "value": core_airports,
        },
        {
            "metric": "complete_core_dates",
            "value": complete_core_dates,
        },
        {
            "metric": "complete_core_date_rate",
            "value": complete_core_dates / total_dates if total_dates else np.nan,
        },
        {
            "metric": "avg_apt_airports_per_day",
            "value": daily_sets["apt_airports"].mean(),
        },
        {
            "metric": "min_apt_airports_per_day",
            "value": daily_sets["apt_airports"].min(),
        },
        {
            "metric": "max_apt_airports_per_day",
            "value": daily_sets["apt_airports"].max(),
        },
        {
            "metric": "avg_missing_from_core",
            "value": daily_sets["missing_from_core"].mean(),
        },
        {
            "metric": "max_missing_from_core",
            "value": daily_sets["missing_from_core"].max(),
        },
        {
            "metric": "avg_jaccard_vs_core",
            "value": daily_sets["jaccard_vs_core"].mean(),
        },
        {
            "metric": "min_jaccard_vs_core",
            "value": daily_sets["jaccard_vs_core"].min(),
        },
        {
            "metric": "avg_missing_from_all",
            "value": daily_sets["missing_from_all"].mean(),
        },
        {
            "metric": "max_missing_from_all",
            "value": daily_sets["missing_from_all"].max(),
        },
        {
            "metric": "avg_jaccard_vs_all",
            "value": daily_sets["jaccard_vs_all"].mean(),
        },
        {
            "metric": "min_jaccard_vs_all",
            "value": daily_sets["jaccard_vs_all"].min(),
        },
    ]
    return pd.DataFrame(rows)


def print_core_airport_set_report(daily_sets: pd.DataFrame, top_n: int = 10) -> None:
    print("[2018 core airport set daily stability]")
    print(core_airport_set_summary(daily_sets).to_string(index=False))
    print()

    print(f"[Worst {top_n} dates by missing core airports]")
    worst_core_dates = daily_sets.sort_values(
        ["missing_from_core", "jaccard_vs_core", "DATE"],
        ascending=[False, True, True],
    ).head(top_n)
    columns = [
        "DATE",
        "apt_airports",
        "core_airports",
        "missing_from_core",
        "extra_vs_core",
        "jaccard_vs_core",
        "missing_from_all",
        "jaccard_vs_all",
    ]
    print(worst_core_dates[columns].to_string(index=False))
    print()


def write_output(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def main() -> int:
    args = parse_args()
    valid_airports = load_valid_airports(args.mapping_input)
    traffic_2018 = prepare_2018_panel(load_dataset(args.input), valid_airports)
    panel = build_airport_calendar(traffic_2018)

    airport_summary = airport_level_completeness(panel)
    threshold_counts = threshold_panel_counts(airport_summary)
    daily_sets = daily_common_airport_set(panel, airport_summary)
    missing_patterns = missing_pattern_by_airport(panel)
    discrepancy = threshold_discrepancy(traffic_2018, airport_summary)
    state_summary = state_missing_summary(airport_summary)

    write_output(airport_summary, args.output_dir / "airport_level_completeness_2018.csv")
    write_output(threshold_counts, args.output_dir / "threshold_panel_counts_2018.csv")
    write_output(daily_sets, args.output_dir / "daily_common_airport_set_2018.csv")
    write_output(missing_patterns, args.output_dir / "missing_pattern_by_airport_2018.csv")
    write_output(discrepancy, args.output_dir / "threshold_nm_apt_discrepancy_2018.csv")
    write_output(state_summary, args.output_dir / "state_missing_summary_2018.csv")

    print(f"Input: {args.input}")
    print(f"Mapping input: {args.mapping_input}")
    print(f"Output dir: {args.output_dir}")
    print()
    print("[2018 threshold panel counts]")
    print(threshold_counts.to_string(index=False))
    print()
    print_core_airport_set_report(daily_sets)
    print("[2018 threshold NM-APT discrepancy]")
    print(discrepancy.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
