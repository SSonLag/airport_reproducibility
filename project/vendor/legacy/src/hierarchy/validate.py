from __future__ import annotations

import pandas as pd


def validate_input_panel(df: pd.DataFrame) -> None:
    duplicate_mask = df.duplicated(["APT_ICAO", "FLT_DATE"], keep=False)
    if duplicate_mask.any():
        sample = df.loc[duplicate_mask, ["APT_ICAO", "FLT_DATE"]].head(10).to_dict("records")
        raise ValueError(f"Input violates APT_ICAO + FLT_DATE uniqueness. Sample duplicates: {sample}")
    if df["FLT_DATE"].isna().any():
        raise ValueError("Input contains missing or unparseable FLT_DATE values.")
    if df["FLT_TOT_1"].isna().any():
        raise ValueError("Input contains missing FLT_TOT_1 values.")
    if (df["FLT_TOT_1"] < 0).any():
        sample = df.loc[df["FLT_TOT_1"] < 0, ["APT_ICAO", "FLT_DATE", "FLT_TOT_1"]].head(10).to_dict("records")
        raise ValueError(f"Input contains negative FLT_TOT_1 values. Sample: {sample}")


def additive_consistency(aggs: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    airport = aggs["daily_airport_traffic_ecac4"].groupby("FLT_DATE", as_index=False)["FLT_TOT_1"].sum().rename(
        columns={"FLT_TOT_1": "airport_sum"}
    )
    country = aggs["daily_country_traffic_ecac4"].groupby("FLT_DATE", as_index=False)["FLT_TOT_1"].sum().rename(
        columns={"FLT_TOT_1": "country_sum"}
    )
    region = aggs["daily_region_traffic_ecac4"].groupby("FLT_DATE", as_index=False)["FLT_TOT_1"].sum().rename(
        columns={"FLT_TOT_1": "region_sum"}
    )
    total = aggs["daily_ecac4_total_traffic"].rename(columns={"FLT_TOT_1": "ecac4_total"})
    out = airport.merge(country, on="FLT_DATE", how="outer").merge(region, on="FLT_DATE", how="outer").merge(total, on="FLT_DATE", how="outer")
    out["diff_airport_country"] = out["airport_sum"] - out["country_sum"]
    out["diff_country_region"] = out["country_sum"] - out["region_sum"]
    out["diff_region_total"] = out["region_sum"] - out["ecac4_total"]
    out["is_consistent"] = (
        out["diff_airport_country"].abs().le(1e-9)
        & out["diff_country_region"].abs().le(1e-9)
        & out["diff_region_total"].abs().le(1e-9)
    )
    summary = pd.DataFrame(
        [
            {
                "total_number_of_dates": len(out),
                "number_of_consistent_dates": int(out["is_consistent"].sum()),
                "number_of_inconsistent_dates": int((~out["is_consistent"]).sum()),
                "max_absolute_diff_airport_country": out["diff_airport_country"].abs().max(),
                "max_absolute_diff_country_region": out["diff_country_region"].abs().max(),
                "max_absolute_diff_region_total": out["diff_region_total"].abs().max(),
                "first_inconsistent_date": out.loc[~out["is_consistent"], "FLT_DATE"].min() if (~out["is_consistent"]).any() else pd.NaT,
            }
        ]
    )
    return out.sort_values("FLT_DATE"), summary


def assert_additive_consistency(aggs: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_date, summary = additive_consistency(aggs)
    if int(summary.loc[0, "number_of_inconsistent_dates"]) != 0:
        raise ValueError(f"Daily aggregates are not additively consistent: {summary.to_dict('records')[0]}")
    return by_date, summary


def validation_tables(mapped_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    raw_total = mapped_df["FLT_TOT_1"].sum()
    included = mapped_df[mapped_df["include_in_ecac4"]]
    excluded = mapped_df[~mapped_df["include_in_ecac4"]]
    manual = mapped_df[mapped_df["mapping_status"].eq("manual_check_required")]
    mapping_summary = pd.DataFrame(
        [
            {
                "raw_total_rows": len(mapped_df),
                "raw_total_airports": mapped_df["APT_ICAO"].nunique(),
                "raw_total_countries": mapped_df["country_standard"].nunique(),
                "raw_total_traffic": raw_total,
                "included_ecac4_rows": len(included),
                "included_ecac4_airports": included["APT_ICAO"].nunique(),
                "included_ecac4_countries": included["country_standard"].nunique(),
                "included_ecac4_traffic": included["FLT_TOT_1"].sum(),
                "included_ecac4_traffic_share_of_raw_total": included["FLT_TOT_1"].sum() / raw_total,
                "excluded_rows": len(excluded),
                "excluded_airports": excluded["APT_ICAO"].nunique(),
                "excluded_countries": excluded["country_standard"].nunique(),
                "excluded_traffic": excluded["FLT_TOT_1"].sum(),
                "excluded_traffic_share_of_raw_total": excluded["FLT_TOT_1"].sum() / raw_total,
                "manual_check_required_rows": len(manual),
                "manual_check_required_airports": manual["APT_ICAO"].nunique(),
                "manual_check_required_countries": manual["country_standard"].nunique(),
                "manual_check_required_traffic": manual["FLT_TOT_1"].sum(),
            }
        ]
    )
    airport_country = (
        mapped_df.groupby("APT_ICAO", as_index=False)
        .agg(
            n_state_names=("STATE_NAME_raw", "nunique"),
            state_names=("STATE_NAME_raw", lambda x: "; ".join(sorted(set(map(str, x))))),
            n_country_standard=("country_standard", "nunique"),
            country_standard=("country_standard", lambda x: "; ".join(sorted(set(map(str, x))))),
            n_prefixes=("icao_prefix2", "nunique"),
            prefixes=("icao_prefix2", lambda x: "; ".join(sorted(set(map(str, x))))),
            n_rows=("FLT_TOT_1", "size"),
            first_date=("FLT_DATE", "min"),
            last_date=("FLT_DATE", "max"),
        )
        .sort_values("APT_ICAO")
    )
    country_region = (
        included.groupby("country_standard", as_index=False)
        .agg(
            n_ecac4_regions=("ecac4_region", "nunique"),
            ecac4_regions=("ecac4_region", lambda x: "; ".join(sorted(set(map(str, x))))),
            n_prefixes=("icao_prefix2", "nunique"),
            prefixes=("icao_prefix2", lambda x: "; ".join(sorted(set(map(str, x))))),
            n_airports=("APT_ICAO", "nunique"),
            n_rows=("FLT_TOT_1", "size"),
            first_date=("FLT_DATE", "min"),
            last_date=("FLT_DATE", "max"),
            total_traffic=("FLT_TOT_1", "sum"),
        )
        .sort_values("country_standard")
    )
    region_structure = (
        included.groupby("ecac4_region", as_index=False)
        .agg(
            n_countries=("country_standard", "nunique"),
            n_airports=("APT_ICAO", "nunique"),
            n_rows=("FLT_TOT_1", "size"),
            first_date=("FLT_DATE", "min"),
            last_date=("FLT_DATE", "max"),
            total_traffic=("FLT_TOT_1", "sum"),
        )
        .sort_values("ecac4_region")
    )
    region_structure["share_of_ecac4_total"] = region_structure["total_traffic"] / included["FLT_TOT_1"].sum()
    region_structure["share_of_raw_total"] = region_structure["total_traffic"] / raw_total
    exclusion_summary = (
        excluded.groupby(["eurocontrol_traffic_region_full", "exclusion_reason"], dropna=False)
        .agg(
            n_countries=("country_standard", "nunique"),
            n_airports=("APT_ICAO", "nunique"),
            n_rows=("FLT_TOT_1", "size"),
            total_traffic=("FLT_TOT_1", "sum"),
        )
        .reset_index()
    )
    exclusion_summary["share_of_raw_total_traffic"] = exclusion_summary["total_traffic"] / raw_total
    return {
        "mapping_status_summary_ecac4": mapping_summary,
        "airport_country_uniqueness_check_ecac4": airport_country,
        "country_region_uniqueness_check_ecac4": country_region,
        "ecac4_region_hierarchy_structure_summary": region_structure,
        "ecac4_exclusion_summary": exclusion_summary,
    }

