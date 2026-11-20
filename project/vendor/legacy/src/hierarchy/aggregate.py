from __future__ import annotations

import pandas as pd


def make_daily_aggregates(mapped_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    included = mapped_df[mapped_df["include_in_ecac4"]].copy()
    daily_airport = (
        included.groupby(["FLT_DATE", "APT_ICAO", "APT_NAME", "country_standard", "ecac4_region"], as_index=False)["FLT_TOT_1"]
        .sum()
        .sort_values(["FLT_DATE", "ecac4_region", "country_standard", "APT_ICAO"])
    )
    daily_country = (
        daily_airport.groupby(["FLT_DATE", "country_standard", "ecac4_region"], as_index=False)["FLT_TOT_1"]
        .sum()
        .sort_values(["FLT_DATE", "ecac4_region", "country_standard"])
    )
    daily_region = (
        daily_country.groupby(["FLT_DATE", "ecac4_region"], as_index=False)["FLT_TOT_1"]
        .sum()
        .sort_values(["FLT_DATE", "ecac4_region"])
    )
    daily_total = daily_region.groupby("FLT_DATE", as_index=False)["FLT_TOT_1"].sum().sort_values("FLT_DATE")
    return {
        "daily_airport_traffic_ecac4": daily_airport,
        "daily_country_traffic_ecac4": daily_country,
        "daily_region_traffic_ecac4": daily_region,
        "daily_ecac4_total_traffic": daily_total,
    }

