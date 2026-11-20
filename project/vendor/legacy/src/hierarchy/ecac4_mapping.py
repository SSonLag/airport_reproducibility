from __future__ import annotations

import numpy as np
import pandas as pd


REGION_ORDER = ["ECAC North-West", "ECAC North-East", "ECAC South-West", "ECAC South-East"]
REGION_ATTRIBUTES = {
    "ECAC North-West": ("NW", "North-West"),
    "ECAC North-East": ("NE", "North-East"),
    "ECAC South-West": ("SW", "South-West"),
    "ECAC South-East": ("SE", "South-East"),
}
MAPPING_SOURCE = "EUROCONTROL Seven-Year Forecast 2026-2032 Region Definition, Section 9 Traffic Regions, Figure 4"
MANUAL_MAPPING_SOURCE = "Manual geographic proximity assignment for countries outside the official ECAC-4 mainland mapping"
MAINLAND_NOTE = (
    "Airport-level prefix-based mainland approximation. FIR/oceanic exceptions for EG, EK, EN, and LP "
    "are not split because the airport-level "
    "traffic panel does not identify Oceanic FIR flows; LP is treated as ECAC South-West."
)
COUNTRY_STANDARDIZATION = {
    "Czech Republic": "Czechia",
    "Moldova": "Republic of Moldova",
    "Republic of North Macedonia": "North Macedonia",
    "United Kingdom": "United Kingdom of Great Britain and Northern Ireland",
}


def prefix_mapping() -> pd.DataFrame:
    groups = {
        "ECAC North-West": ["EB", "ED", "ET", "EG", "EH", "EI", "EK", "EL", "LF", "LN", "LO", "LS"],
        "ECAC North-East": ["EE", "EF", "EN", "EP", "ES", "EV", "EY", "LK", "LZ", "UK"],
        "ECAC South-West": ["GC", "GE", "LE", "LP", "LX"],
        "ECAC South-East": [
            "BK",
            "LA",
            "LB",
            "LC",
            "LD",
            "LG",
            "LH",
            "LI",
            "LJ",
            "LM",
            "LQ",
            "LR",
            "LT",
            "LU",
            "LW",
            "LY",
            "UB",
            "UD",
            "UG",
        ],
    }
    rows = []
    for region, prefixes in groups.items():
        for prefix in prefixes:
            note = MAINLAND_NOTE if prefix in {"EG", "EK", "EN", "LP"} else "Mapped to ECAC-4 mainland by ICAO prefix."
            rows.append(
                {
                    "icao_prefix2": prefix,
                    "eurocontrol_traffic_region_full": region,
                    "ecac4_region": region,
                    "include_in_ecac4": True,
                    "exclusion_reason": "",
                    "mapping_source": MAPPING_SOURCE,
                    "mapping_note": note,
                }
            )
    rows.extend(
        [
            {
                "icao_prefix2": "BI",
                "eurocontrol_traffic_region_full": "ECAC Oceanic",
                "ecac4_region": "ECAC North-West",
                "include_in_ecac4": True,
                "exclusion_reason": "",
                "mapping_source": MANUAL_MAPPING_SOURCE,
                "mapping_note": "Iceland/BI manually assigned to North-West by geographic proximity.",
            },
            {
                "icao_prefix2": "LL",
                "eurocontrol_traffic_region_full": "Middle-East",
                "ecac4_region": "ECAC South-East",
                "include_in_ecac4": True,
                "exclusion_reason": "",
                "mapping_source": MANUAL_MAPPING_SOURCE,
                "mapping_note": "Israel/LL manually assigned to South-East by geographic proximity.",
            },
            {
                "icao_prefix2": "GM",
                "eurocontrol_traffic_region_full": "North-Africa",
                "ecac4_region": "ECAC South-West",
                "include_in_ecac4": True,
                "exclusion_reason": "",
                "mapping_source": MANUAL_MAPPING_SOURCE,
                "mapping_note": "Morocco/GM manually assigned to South-West by geographic proximity.",
            },
        ]
    )
    out = pd.DataFrame(rows).sort_values("icao_prefix2").reset_index(drop=True)
    out["manual_mapping_flag"] = out["mapping_source"].eq(MANUAL_MAPPING_SOURCE)
    out["REGION_CODE"] = out["ecac4_region"].map(lambda x: REGION_ATTRIBUTES.get(x, ("", ""))[0])
    out["REGION_NAME"] = out["ecac4_region"].map(lambda x: REGION_ATTRIBUTES.get(x, ("", ""))[1])
    return out


def attach_ecac4_mapping(df: pd.DataFrame, mapping: pd.DataFrame | None = None) -> pd.DataFrame:
    out = df.copy()
    mapping = prefix_mapping() if mapping is None else mapping
    out["STATE_NAME_raw"] = out["STATE_NAME"]
    out["country_standard"] = out["STATE_NAME_raw"].map(COUNTRY_STANDARDIZATION).fillna(out["STATE_NAME_raw"])
    out = out.merge(mapping, on="icao_prefix2", how="left")
    out["mapping_source"] = out["mapping_source"].fillna(MAPPING_SOURCE)
    out["mapping_note"] = out["mapping_note"].fillna("Prefix not listed in ECAC-4 mainland/exclusion mapping; manual check required.")
    out["include_in_ecac4"] = out["include_in_ecac4"].fillna(False).astype(bool)
    out["manual_mapping_flag"] = out["manual_mapping_flag"].fillna(False).astype(bool)
    out["ecac4_region"] = out["ecac4_region"].replace("", pd.NA)
    out["REGION_CODE"] = out["REGION_CODE"].replace("", pd.NA)
    out["REGION_NAME"] = out["REGION_NAME"].replace("", pd.NA)
    out["eurocontrol_traffic_region_full"] = out["eurocontrol_traffic_region_full"].fillna("Unknown / manual check required")
    out["exclusion_reason"] = out["exclusion_reason"].fillna("Prefix not mapped in Figure 4 ECAC-4 mainland rule")
    out["mapping_status"] = np.select(
        [out["include_in_ecac4"], out["eurocontrol_traffic_region_full"].eq("Unknown / manual check required")],
        ["mapped_ecac4_mainland", "manual_check_required"],
        default="excluded_from_ecac4",
    )
    return out
