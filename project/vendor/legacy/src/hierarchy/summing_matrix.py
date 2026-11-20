from __future__ import annotations

import re

import pandas as pd

from hierarchy.ecac4_mapping import REGION_ORDER


def node_id(level: str, value: object) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "_", str(value).strip()).strip("_").upper()
    return {"ecac4_region": "REG", "country": "CTY", "airport": "APT"}[level] + "__" + text


def hierarchy_files(hierarchy: pd.DataFrame) -> dict[str, pd.DataFrame]:
    bottom = hierarchy[hierarchy["include_in_ecac4"]].copy()
    nodes = [
        {
            "node_id": "ECAC4_MAINLAND",
            "node_name": "ECAC-4 Mainland",
            "level": "ecac4_total",
            "parent_node_id": pd.NA,
            "ecac4_region": pd.NA,
            "country_standard": pd.NA,
            "APT_ICAO": pd.NA,
        }
    ]
    for region in REGION_ORDER:
        if region in set(bottom["ecac4_region"]):
            nodes.append(
                {
                    "node_id": node_id("ecac4_region", region),
                    "node_name": region,
                    "level": "ecac4_region",
                    "parent_node_id": "ECAC4_MAINLAND",
                    "ecac4_region": region,
                    "country_standard": pd.NA,
                    "APT_ICAO": pd.NA,
                }
            )
    countries = bottom[["ecac4_region", "country_standard"]].drop_duplicates().sort_values(["ecac4_region", "country_standard"])
    for _, row in countries.iterrows():
        nodes.append(
            {
                "node_id": node_id("country", row["country_standard"]),
                "node_name": row["country_standard"],
                "level": "country",
                "parent_node_id": node_id("ecac4_region", row["ecac4_region"]),
                "ecac4_region": row["ecac4_region"],
                "country_standard": row["country_standard"],
                "APT_ICAO": pd.NA,
            }
        )
    airports = bottom[["ecac4_region", "country_standard", "APT_ICAO", "APT_NAME"]].drop_duplicates().sort_values(
        ["ecac4_region", "country_standard", "APT_ICAO"]
    )
    for _, row in airports.iterrows():
        nodes.append(
            {
                "node_id": node_id("airport", row["APT_ICAO"]),
                "node_name": f"{row['APT_ICAO']} {row['APT_NAME']}",
                "level": "airport",
                "parent_node_id": node_id("country", row["country_standard"]),
                "ecac4_region": row["ecac4_region"],
                "country_standard": row["country_standard"],
                "APT_ICAO": row["APT_ICAO"],
            }
        )
    nodes_df = pd.DataFrame(nodes)
    edges = nodes_df[nodes_df["parent_node_id"].notna()].merge(
        nodes_df[["node_id", "level"]].rename(columns={"node_id": "parent_node_id", "level": "parent_level"}),
        on="parent_node_id",
        how="left",
    )
    edges = edges.rename(columns={"node_id": "child_node_id", "level": "child_level"})[
        ["parent_node_id", "child_node_id", "parent_level", "child_level"]
    ]
    airport_node_ids = [node_id("airport", x) for x in airports["APT_ICAO"]]
    lookup = airports.set_index("APT_ICAO")[["ecac4_region", "country_standard"]].to_dict("index")
    rows = []
    for _, node in nodes_df.iterrows():
        row = {"node_id": node["node_id"]}
        for col in airport_node_ids:
            apt = col.replace("APT__", "", 1)
            info = lookup[apt]
            include = (
                node["level"] == "ecac4_total"
                or (node["level"] == "ecac4_region" and node["ecac4_region"] == info["ecac4_region"])
                or (node["level"] == "country" and node["country_standard"] == info["country_standard"])
                or (node["level"] == "airport" and node["APT_ICAO"] == apt)
            )
            row[col] = 1 if include else 0
        rows.append(row)
    return {
        "hierarchy_nodes_ecac4": nodes_df,
        "hierarchy_edges_ecac4": edges,
        "summing_matrix_S_ecac4": pd.DataFrame(rows),
    }

