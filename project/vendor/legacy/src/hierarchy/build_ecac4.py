from __future__ import annotations

import pandas as pd


def first_nonempty(values: pd.Series) -> object:
    for value in values:
        if pd.notna(value) and str(value) != "":
            return value
    return pd.NA


def latest_airport_names(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.sort_values(["APT_ICAO", "FLT_DATE"])
        .groupby("APT_ICAO", as_index=False)
        .agg(APT_NAME=("APT_NAME", "last"))
    )


def source_state_audit(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("STATE_NAME", dropna=False)
        .agg(
            n_rows=("FLT_TOT_1", "size"),
            n_airports=("APT_ICAO", "nunique"),
            first_date=("FLT_DATE", "min"),
            last_date=("FLT_DATE", "max"),
            total_traffic=("FLT_TOT_1", "sum"),
        )
        .reset_index()
        .sort_values("STATE_NAME")
    )


def airport_hierarchy(df: pd.DataFrame) -> pd.DataFrame:
    latest = latest_airport_names(df)
    hierarchy = (
        df.groupby(["APT_ICAO", "icao_prefix2", "STATE_NAME_raw"], dropna=False)
        .agg(
            country_standard=("country_standard", first_nonempty),
            ecac4_region=("ecac4_region", first_nonempty),
            REGION_CODE=("REGION_CODE", first_nonempty),
            REGION_NAME=("REGION_NAME", first_nonempty),
            eurocontrol_traffic_region_full=("eurocontrol_traffic_region_full", first_nonempty),
            include_in_ecac4=("include_in_ecac4", "max"),
            manual_mapping_flag=("manual_mapping_flag", "max"),
            mapping_status=("mapping_status", first_nonempty),
            exclusion_reason=("exclusion_reason", first_nonempty),
            n_rows=("FLT_TOT_1", "size"),
            first_date=("FLT_DATE", "min"),
            last_date=("FLT_DATE", "max"),
            total_traffic_full_period=("FLT_TOT_1", "sum"),
            mapping_source=("mapping_source", first_nonempty),
            mapping_note=("mapping_note", first_nonempty),
        )
        .reset_index()
        .merge(latest, on="APT_ICAO", how="left")
    )
    columns = [
        "APT_ICAO",
        "APT_NAME",
        "icao_prefix2",
        "STATE_NAME_raw",
        "country_standard",
        "ecac4_region",
        "REGION_CODE",
        "REGION_NAME",
        "eurocontrol_traffic_region_full",
        "include_in_ecac4",
        "manual_mapping_flag",
        "mapping_status",
        "exclusion_reason",
        "n_rows",
        "first_date",
        "last_date",
        "total_traffic_full_period",
        "mapping_source",
        "mapping_note",
    ]
    return hierarchy[columns].sort_values(
        ["include_in_ecac4", "REGION_CODE", "country_standard", "APT_ICAO"],
        ascending=[False, True, True, True],
    )


def spatial_hierarchy_mapping(hierarchy: pd.DataFrame) -> pd.DataFrame:
    out = hierarchy.loc[
        hierarchy["include_in_ecac4"],
        [
            "APT_ICAO",
            "APT_NAME",
            "STATE_NAME_raw",
            "country_standard",
            "REGION_CODE",
            "REGION_NAME",
            "ecac4_region",
            "mapping_source",
            "mapping_note",
            "manual_mapping_flag",
        ],
    ].copy()
    out = out.rename(
        columns={
            "STATE_NAME_raw": "STATE_NAME",
            "country_standard": "STATE_NAME_STANDARD",
            "ecac4_region": "REGION_FULL_NAME",
        }
    )
    return out.sort_values(["REGION_CODE", "STATE_NAME_STANDARD", "APT_ICAO"]).reset_index(drop=True)


def metadata_tables(df: pd.DataFrame, hierarchy: pd.DataFrame) -> dict[str, pd.DataFrame]:
    raw_total = df["FLT_TOT_1"].sum()
    excluded_airports = hierarchy[~hierarchy["include_in_ecac4"]][
        [
            "APT_ICAO",
            "APT_NAME",
            "icao_prefix2",
            "STATE_NAME_raw",
            "country_standard",
            "eurocontrol_traffic_region_full",
            "exclusion_reason",
            "total_traffic_full_period",
            "n_rows",
            "first_date",
            "last_date",
        ]
    ].copy()
    excluded = df[~df["include_in_ecac4"]].copy()
    excluded_countries = (
        excluded.groupby(["country_standard", "eurocontrol_traffic_region_full", "exclusion_reason"], dropna=False)
        .agg(
            n_airports=("APT_ICAO", "nunique"),
            n_rows=("FLT_TOT_1", "size"),
            first_date=("FLT_DATE", "min"),
            last_date=("FLT_DATE", "max"),
            total_traffic=("FLT_TOT_1", "sum"),
        )
        .reset_index()
    )
    excluded_countries["share_of_raw_total_traffic"] = excluded_countries["total_traffic"] / raw_total
    return {
        "airport_country_ecac4_hierarchy": hierarchy,
        "spatial_hierarchy_mapping": spatial_hierarchy_mapping(hierarchy),
        "excluded_airports_ecac4": excluded_airports,
        "excluded_countries_ecac4": excluded_countries,
        "source_state_name_unique_ecac4": source_state_audit(df),
    }
