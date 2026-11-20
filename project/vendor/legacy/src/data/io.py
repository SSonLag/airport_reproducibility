from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = ["FLT_DATE", "APT_ICAO", "APT_NAME", "STATE_NAME", "FLT_TOT_1"]
CANONICAL_DATE_ALIASES = ["FLT_DATE", "date"]


def ensure_dirs(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)


def load_nm_only_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Canonical NM-only dataset not found: {path}. "
            "Build or place data/processed/airport_traffic_nm_only.csv before running this script."
        )
    df = pd.read_csv(path)
    return normalize_airport_traffic_columns(df, source=str(path))


def load_raw_annual_csvs(input_glob: str, *, allow_raw_input: bool) -> pd.DataFrame:
    if not allow_raw_input:
        raise ValueError("Raw annual CSV input requires --allow-raw-input.")
    pattern = Path(input_glob)
    files = sorted(pattern.parent.glob(pattern.name)) if pattern.is_absolute() else sorted(Path().glob(input_glob))
    if not files:
        raise FileNotFoundError(f"No raw CSV files matched: {input_glob}")
    frames = [pd.read_csv(path) for path in files]
    return normalize_airport_traffic_columns(pd.concat(frames, ignore_index=True), source=input_glob)


def normalize_airport_traffic_columns(df: pd.DataFrame, *, source: str) -> pd.DataFrame:
    out = df.copy()
    if "FLT_DATE" not in out.columns:
        for alias in CANONICAL_DATE_ALIASES:
            if alias in out.columns:
                out = out.rename(columns={alias: "FLT_DATE"})
                break
    missing = [col for col in REQUIRED_COLUMNS if col not in out.columns]
    if missing:
        raise ValueError(f"Missing required columns in {source}: {missing}")
    out = out[REQUIRED_COLUMNS].copy()
    out["FLT_DATE"] = pd.to_datetime(out["FLT_DATE"], errors="coerce")
    out["FLT_TOT_1"] = pd.to_numeric(out["FLT_TOT_1"], errors="coerce")
    for col in ["APT_ICAO", "APT_NAME", "STATE_NAME"]:
        out[col] = out[col].astype(str).str.strip()
    out["icao_prefix2"] = out["APT_ICAO"].str[:2].str.upper()
    return out

