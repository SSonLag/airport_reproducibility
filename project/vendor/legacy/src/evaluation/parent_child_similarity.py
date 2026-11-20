from __future__ import annotations

import numpy as np
import pandas as pd


DEFAULT_BASE_YEAR = 2019


def traffic_index(
    values: pd.Series,
    dates: pd.Series,
    *,
    base_year: int = DEFAULT_BASE_YEAR,
    scale: float = 100.0,
) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    parsed_dates = pd.to_datetime(dates)
    base_mean = numeric[parsed_dates.dt.year.eq(base_year)].mean()
    if pd.isna(base_mean) or base_mean == 0:
        return pd.Series(np.nan, index=values.index, dtype=float)
    return numeric / base_mean * scale


def pearson_correlation(parent_values: pd.Series, child_values: pd.Series) -> float:
    aligned = pd.concat([parent_values, child_values], axis=1).dropna()
    if len(aligned) < 2:
        return float("nan")
    if aligned.iloc[:, 0].nunique() <= 1 or aligned.iloc[:, 1].nunique() <= 1:
        return float("nan")
    return float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1], method="pearson"))


def indexed_rmse(
    parent_values: pd.Series,
    child_values: pd.Series,
    dates: pd.Series,
    *,
    base_year: int = DEFAULT_BASE_YEAR,
) -> float:
    parent_index = traffic_index(parent_values, dates, base_year=base_year)
    child_index = traffic_index(child_values, dates, base_year=base_year)
    aligned = pd.concat([parent_index, child_index], axis=1).dropna()
    if aligned.empty:
        return float("nan")
    diff = aligned.iloc[:, 0].to_numpy(dtype=float) - aligned.iloc[:, 1].to_numpy(dtype=float)
    return float(np.sqrt(np.mean(diff**2)))


def align_parent_child_series(
    parent: pd.DataFrame,
    child: pd.DataFrame,
    *,
    date_col: str = "FLT_DATE",
    value_col: str = "FLT_TOT_1",
) -> pd.DataFrame:
    parent_series = parent[[date_col, value_col]].rename(columns={value_col: "parent_traffic"}).copy()
    child_series = child[[date_col, value_col]].rename(columns={value_col: "child_traffic"}).copy()
    parent_series[date_col] = pd.to_datetime(parent_series[date_col])
    child_series[date_col] = pd.to_datetime(child_series[date_col])
    return parent_series.merge(child_series, on=date_col, how="inner").sort_values(date_col)


def parent_child_similarity_row(
    aligned: pd.DataFrame,
    *,
    parent_node_id: str,
    child_node_id: str,
    parent_level: str,
    child_level: str,
    date_col: str = "FLT_DATE",
    base_year: int = DEFAULT_BASE_YEAR,
) -> dict[str, object]:
    return {
        "parent_node_id": parent_node_id,
        "child_node_id": child_node_id,
        "parent_level": parent_level,
        "child_level": child_level,
        "n_dates": len(aligned),
        "first_date": aligned[date_col].min() if len(aligned) else pd.NaT,
        "last_date": aligned[date_col].max() if len(aligned) else pd.NaT,
        "pearson_corr": pearson_correlation(aligned["parent_traffic"], aligned["child_traffic"]),
        "indexed_rmse": indexed_rmse(
            aligned["parent_traffic"],
            aligned["child_traffic"],
            aligned[date_col],
            base_year=base_year,
        ),
    }


def ecac4_series_by_node(
    *,
    airport: pd.DataFrame,
    country: pd.DataFrame,
    region: pd.DataFrame,
    total: pd.DataFrame,
    nodes: pd.DataFrame,
    date_col: str = "FLT_DATE",
    value_col: str = "FLT_TOT_1",
) -> dict[str, pd.DataFrame]:
    series: dict[str, pd.DataFrame] = {"ECAC4_MAINLAND": total[[date_col, value_col]].copy()}
    for node in nodes.itertuples(index=False):
        node_id = getattr(node, "node_id")
        level = getattr(node, "level")
        if level == "ecac4_region":
            data = region[region["ecac4_region"].eq(getattr(node, "ecac4_region"))]
        elif level == "country":
            data = country[country["country_standard"].eq(getattr(node, "country_standard"))]
        elif level == "airport":
            data = airport[airport["APT_ICAO"].eq(getattr(node, "APT_ICAO"))]
        else:
            continue
        series[node_id] = data[[date_col, value_col]].copy()
    return series


def parent_child_similarity_table(
    edges: pd.DataFrame,
    series_by_node: dict[str, pd.DataFrame],
    *,
    date_col: str = "FLT_DATE",
    value_col: str = "FLT_TOT_1",
    base_year: int = DEFAULT_BASE_YEAR,
) -> pd.DataFrame:
    rows = []
    for edge in edges.itertuples(index=False):
        parent_node_id = getattr(edge, "parent_node_id")
        child_node_id = getattr(edge, "child_node_id")
        if parent_node_id not in series_by_node or child_node_id not in series_by_node:
            continue
        aligned = align_parent_child_series(
            series_by_node[parent_node_id],
            series_by_node[child_node_id],
            date_col=date_col,
            value_col=value_col,
        )
        rows.append(
            parent_child_similarity_row(
                aligned,
                parent_node_id=parent_node_id,
                child_node_id=child_node_id,
                parent_level=getattr(edge, "parent_level"),
                child_level=getattr(edge, "child_level"),
                date_col=date_col,
                base_year=base_year,
            )
        )
    return pd.DataFrame(rows)

