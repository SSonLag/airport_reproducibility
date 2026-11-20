# analyze_state_airport_error_decomposition.py

from pathlib import Path
import numpy as np
import pandas as pd


# =========================================================
# 0. PATH CONFIG
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "airport_traffic_nm_only.csv"
)

OUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "state_airport_error_decomposition"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 1. BASIC CONFIG
# =========================================================

TARGET_COL = "FLT_TOT_1"

TRAIN_START = "2025-01-01"
TRAIN_END = "2025-12-31"

VALID_START = "2026-01-01"
VALID_END = "2026-02-28"

TEST_START = "2026-03-01"
TEST_END = "2026-03-31"


# =========================================================
# 2. LOAD DATA
# =========================================================

def load_data() -> pd.DataFrame:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{INPUT_PATH}\n\n"
            "현재 파일을 반드시 다음 위치에 두고 실행해야 합니다:\n"
            "/mnt/c/Research/eurocontrol-airport-traffic-analysis/"
        )

    df = pd.read_csv(INPUT_PATH)

    if "FLT_DATE" not in df.columns and "date" in df.columns:
        df = df.rename(columns={"date": "FLT_DATE"})

    required_cols = [
        "FLT_DATE",
        "APT_ICAO",
        "APT_NAME",
        "STATE_NAME",
        TARGET_COL,
    ]

    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # 혹시 남아 있을 경우 IFR_2 컬럼 제거
    ifr2_cols = [c for c in df.columns if "IFR_2" in c]
    if ifr2_cols:
        df = df.drop(columns=ifr2_cols)

    df = df[required_cols].copy()

    df["FLT_DATE"] = pd.to_datetime(df["FLT_DATE"], errors="coerce")
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")

    df = df.dropna(
        subset=[
            "FLT_DATE",
            "APT_ICAO",
            "APT_NAME",
            "STATE_NAME",
            TARGET_COL,
        ]
    ).copy()

    df["YEAR"] = df["FLT_DATE"].dt.year
    df["MONTH_NUM"] = df["FLT_DATE"].dt.month
    df["DAY_OF_MONTH"] = df["FLT_DATE"].dt.day
    df["DAY_OF_WEEK"] = df["FLT_DATE"].dt.dayofweek
    df["IS_WEEKEND"] = df["DAY_OF_WEEK"].isin([5, 6]).astype(int)

    df = df.sort_values(["FLT_DATE", "STATE_NAME", "APT_ICAO"]).reset_index(drop=True)

    return df


# =========================================================
# 3. SPLIT
# =========================================================

def split_data(df: pd.DataFrame):
    train = df[
        (df["FLT_DATE"] >= TRAIN_START)
        & (df["FLT_DATE"] <= TRAIN_END)
    ].copy()

    valid = df[
        (df["FLT_DATE"] >= VALID_START)
        & (df["FLT_DATE"] <= VALID_END)
    ].copy()

    test = df[
        (df["FLT_DATE"] >= TEST_START)
        & (df["FLT_DATE"] <= TEST_END)
    ].copy()

    return train, valid, test


# =========================================================
# 4. TRUE STATE TRAFFIC AND TRUE AIRPORT SHARE
# =========================================================

def add_true_state_and_share(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["TRUE_STATE_TRAFFIC"] = (
        df.groupby(["STATE_NAME", "FLT_DATE"])[TARGET_COL]
        .transform("sum")
    )

    df["TRUE_AIRPORT_TRAFFIC"] = df[TARGET_COL]

    df["TRUE_AIRPORT_SHARE"] = np.where(
        df["TRUE_STATE_TRAFFIC"] > 0,
        df["TRUE_AIRPORT_TRAFFIC"] / df["TRUE_STATE_TRAFFIC"],
        np.nan,
    )

    return df


# =========================================================
# 5. HISTORICAL SHARE FROM TRAIN
# =========================================================

def build_historical_share(train: pd.DataFrame) -> pd.DataFrame:
    hist_share = (
        train.groupby(["STATE_NAME", "APT_ICAO"], as_index=False)
        .agg(
            HIST_APT_NAME=("APT_NAME", "first"),
            PRED_AIRPORT_SHARE_RAW=("TRUE_AIRPORT_SHARE", "mean"),
        )
    )

    hist_share["PRED_AIRPORT_SHARE"] = (
        hist_share["PRED_AIRPORT_SHARE_RAW"]
        / hist_share.groupby("STATE_NAME")["PRED_AIRPORT_SHARE_RAW"].transform("sum")
    )

    return hist_share


# =========================================================
# 6. STATE FORECAST BASELINE
# =========================================================

def build_state_forecast_tables(train: pd.DataFrame) -> dict:
    daily = (
        train.groupby(["STATE_NAME", "MONTH_NUM", "DAY_OF_MONTH"], as_index=False)
        ["TRUE_STATE_TRAFFIC"]
        .mean()
        .rename(columns={"TRUE_STATE_TRAFFIC": "PRED_STATE_TRAFFIC_DAILY"})
    )

    monthly = (
        train.groupby(["STATE_NAME", "MONTH_NUM"], as_index=False)
        ["TRUE_STATE_TRAFFIC"]
        .mean()
        .rename(columns={"TRUE_STATE_TRAFFIC": "PRED_STATE_TRAFFIC_MONTHLY"})
    )

    average = (
        train.groupby("STATE_NAME", as_index=False)
        ["TRUE_STATE_TRAFFIC"]
        .mean()
        .rename(columns={"TRUE_STATE_TRAFFIC": "PRED_STATE_TRAFFIC_AVG"})
    )

    return {
        "daily": daily,
        "monthly": monthly,
        "average": average,
    }


def attach_state_forecast(
    df: pd.DataFrame,
    state_forecast_tables: dict,
    mode: str,
) -> pd.DataFrame:
    df = df.copy()

    if mode == "oracle_state":
        df["PRED_STATE_TRAFFIC"] = df["TRUE_STATE_TRAFFIC"]
        df["STATE_FORECAST_MODE"] = "oracle_state"
        return df

    if mode != "seasonal_naive_state":
        raise ValueError("mode must be 'seasonal_naive_state' or 'oracle_state'")

    df = df.merge(
        state_forecast_tables["daily"],
        on=["STATE_NAME", "MONTH_NUM", "DAY_OF_MONTH"],
        how="left",
    )

    df = df.merge(
        state_forecast_tables["monthly"],
        on=["STATE_NAME", "MONTH_NUM"],
        how="left",
    )

    df = df.merge(
        state_forecast_tables["average"],
        on="STATE_NAME",
        how="left",
    )

    df["PRED_STATE_TRAFFIC"] = (
        df["PRED_STATE_TRAFFIC_DAILY"]
        .fillna(df["PRED_STATE_TRAFFIC_MONTHLY"])
        .fillna(df["PRED_STATE_TRAFFIC_AVG"])
    )

    df["STATE_FORECAST_MODE"] = "seasonal_naive_state"

    return df


# =========================================================
# 7. BUILD EVALUATION DATA
# =========================================================

def build_eval_data(
    split_df: pd.DataFrame,
    hist_share: pd.DataFrame,
    state_forecast_tables: dict,
    split_name: str,
    state_forecast_mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    before_rows = len(split_df)
    before_airports = split_df["APT_ICAO"].nunique()

    df = split_df.merge(
        hist_share[
            [
                "STATE_NAME",
                "APT_ICAO",
                "PRED_AIRPORT_SHARE",
            ]
        ],
        on=["STATE_NAME", "APT_ICAO"],
        how="left",
    )

    missing_hist_share_rows = df["PRED_AIRPORT_SHARE"].isna().sum()
    missing_hist_share_airports = df.loc[
        df["PRED_AIRPORT_SHARE"].isna(),
        "APT_ICAO",
    ].nunique()

    eligibility = pd.DataFrame(
        {
            "SPLIT": [split_name],
            "STATE_FORECAST_MODE": [state_forecast_mode],
            "ROWS_BEFORE_HIST_SHARE_FILTER": [before_rows],
            "ROWS_WITH_MISSING_HIST_SHARE": [missing_hist_share_rows],
            "UNIQUE_AIRPORTS_BEFORE": [before_airports],
            "UNIQUE_AIRPORTS_WITH_MISSING_HIST_SHARE": [missing_hist_share_airports],
        }
    )

    df = df.dropna(subset=["PRED_AIRPORT_SHARE"]).copy()

    df = attach_state_forecast(
        df=df,
        state_forecast_tables=state_forecast_tables,
        mode=state_forecast_mode,
    )

    df = df.dropna(subset=["PRED_STATE_TRAFFIC"]).copy()

    # state-date 단위 predicted share 재정규화
    df["PRED_AIRPORT_SHARE_NORM"] = (
        df["PRED_AIRPORT_SHARE"]
        / df.groupby(["STATE_NAME", "FLT_DATE"])["PRED_AIRPORT_SHARE"].transform("sum")
    )

    df["PRED_AIRPORT_TRAFFIC"] = (
        df["PRED_STATE_TRAFFIC"]
        * df["PRED_AIRPORT_SHARE_NORM"]
    )

    df["SPLIT"] = split_name

    return df, eligibility


# =========================================================
# 8. ERROR DECOMPOSITION
# =========================================================

def decompose_error(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    S = df["TRUE_STATE_TRAFFIC"]
    S_hat = df["PRED_STATE_TRAFFIC"]

    p = df["TRUE_AIRPORT_SHARE"]
    p_hat = df["PRED_AIRPORT_SHARE_NORM"]

    A = df["TRUE_AIRPORT_TRAFFIC"]
    A_hat = df["PRED_AIRPORT_TRAFFIC"]

    df["TOTAL_SIGNED_ERROR"] = A_hat - A
    df["TOTAL_ABS_ERROR"] = df["TOTAL_SIGNED_ERROR"].abs()

    # A_hat - A
    # = (S_hat - S)p
    # + S(p_hat - p)
    # + (S_hat - S)(p_hat - p)

    df["STATE_ERROR_COMPONENT"] = (S_hat - S) * p
    df["SHARE_ERROR_COMPONENT"] = S * (p_hat - p)
    df["INTERACTION_COMPONENT"] = (S_hat - S) * (p_hat - p)

    df["RECONSTRUCTED_ERROR"] = (
        df["STATE_ERROR_COMPONENT"]
        + df["SHARE_ERROR_COMPONENT"]
        + df["INTERACTION_COMPONENT"]
    )

    df["CHECK_DIFF"] = (
        df["TOTAL_SIGNED_ERROR"]
        - df["RECONSTRUCTED_ERROR"]
    )

    df["ABS_STATE_COMPONENT"] = df["STATE_ERROR_COMPONENT"].abs()
    df["ABS_SHARE_COMPONENT"] = df["SHARE_ERROR_COMPONENT"].abs()
    df["ABS_INTERACTION_COMPONENT"] = df["INTERACTION_COMPONENT"].abs()

    df["ABS_COMPONENT_SUM"] = (
        df["ABS_STATE_COMPONENT"]
        + df["ABS_SHARE_COMPONENT"]
        + df["ABS_INTERACTION_COMPONENT"]
    )

    df["STATE_ERROR_RATIO"] = np.where(
        df["ABS_COMPONENT_SUM"] > 0,
        df["ABS_STATE_COMPONENT"] / df["ABS_COMPONENT_SUM"],
        np.nan,
    )

    df["SHARE_ERROR_RATIO"] = np.where(
        df["ABS_COMPONENT_SUM"] > 0,
        df["ABS_SHARE_COMPONENT"] / df["ABS_COMPONENT_SUM"],
        np.nan,
    )

    df["INTERACTION_ERROR_RATIO"] = np.where(
        df["ABS_COMPONENT_SUM"] > 0,
        df["ABS_INTERACTION_COMPONENT"] / df["ABS_COMPONENT_SUM"],
        np.nan,
    )

    ratio_cols = [
        "STATE_ERROR_RATIO",
        "SHARE_ERROR_RATIO",
        "INTERACTION_ERROR_RATIO",
    ]

    df["MAIN_ERROR_SOURCE"] = pd.Series(pd.NA, index=df.index, dtype="object")
    valid_ratio_rows = df[ratio_cols].notna().any(axis=1)
    df.loc[valid_ratio_rows, "MAIN_ERROR_SOURCE"] = (
        df.loc[valid_ratio_rows, ratio_cols]
        .idxmax(axis=1)
        .str.replace("_ERROR_RATIO", "", regex=False)
    )

    return df


# =========================================================
# 9. SUMMARY FUNCTIONS
# =========================================================

def safe_wape(abs_error: pd.Series, actual: pd.Series) -> float:
    denom = actual.abs().sum()
    if denom == 0:
        return np.nan
    return abs_error.sum() / denom


def add_aggregate_ratios(summary: pd.DataFrame) -> pd.DataFrame:
    summary = summary.copy()

    component_sum = (
        summary["STATE_COMPONENT_TOTAL_ABS"]
        + summary["SHARE_COMPONENT_TOTAL_ABS"]
        + summary["INTERACTION_COMPONENT_TOTAL_ABS"]
    )

    summary["AGG_STATE_ERROR_RATIO"] = np.where(
        component_sum > 0,
        summary["STATE_COMPONENT_TOTAL_ABS"] / component_sum,
        np.nan,
    )

    summary["AGG_SHARE_ERROR_RATIO"] = np.where(
        component_sum > 0,
        summary["SHARE_COMPONENT_TOTAL_ABS"] / component_sum,
        np.nan,
    )

    summary["AGG_INTERACTION_ERROR_RATIO"] = np.where(
        component_sum > 0,
        summary["INTERACTION_COMPONENT_TOTAL_ABS"] / component_sum,
        np.nan,
    )

    ratio_cols = [
        "AGG_STATE_ERROR_RATIO",
        "AGG_SHARE_ERROR_RATIO",
        "AGG_INTERACTION_ERROR_RATIO",
    ]

    summary["MAIN_ERROR_SOURCE"] = pd.Series(pd.NA, index=summary.index, dtype="object")
    valid_ratio_rows = summary[ratio_cols].notna().any(axis=1)
    summary.loc[valid_ratio_rows, "MAIN_ERROR_SOURCE"] = (
        summary.loc[valid_ratio_rows, ratio_cols]
        .idxmax(axis=1)
        .str.replace("AGG_", "", regex=False)
        .str.replace("_ERROR_RATIO", "", regex=False)
    )

    return summary


def build_overall_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for (split, mode), g in df.groupby(["SPLIT", "STATE_FORECAST_MODE"]):
        row = {
            "SPLIT": split,
            "STATE_FORECAST_MODE": mode,
            "N_OBS": len(g),
            "N_STATE": g["STATE_NAME"].nunique(),
            "N_AIRPORT": g["APT_ICAO"].nunique(),
            "AIRPORT_MAE": g["TOTAL_ABS_ERROR"].mean(),
            "AIRPORT_WAPE": safe_wape(
                g["TOTAL_ABS_ERROR"],
                g["TRUE_AIRPORT_TRAFFIC"],
            ),
            "STATE_COMPONENT_MAE": g["ABS_STATE_COMPONENT"].mean(),
            "SHARE_COMPONENT_MAE": g["ABS_SHARE_COMPONENT"].mean(),
            "INTERACTION_COMPONENT_MAE": g["ABS_INTERACTION_COMPONENT"].mean(),
            "STATE_COMPONENT_TOTAL_ABS": g["ABS_STATE_COMPONENT"].sum(),
            "SHARE_COMPONENT_TOTAL_ABS": g["ABS_SHARE_COMPONENT"].sum(),
            "INTERACTION_COMPONENT_TOTAL_ABS": g["ABS_INTERACTION_COMPONENT"].sum(),
            "AVG_STATE_ERROR_RATIO": g["STATE_ERROR_RATIO"].mean(),
            "AVG_SHARE_ERROR_RATIO": g["SHARE_ERROR_RATIO"].mean(),
            "AVG_INTERACTION_ERROR_RATIO": g["INTERACTION_ERROR_RATIO"].mean(),
            "MAX_ABS_CHECK_DIFF": g["CHECK_DIFF"].abs().max(),
        }

        rows.append(row)

    summary = pd.DataFrame(rows)
    summary = add_aggregate_ratios(summary)

    return summary


def build_state_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["SPLIT", "STATE_FORECAST_MODE", "STATE_NAME"])
        .agg(
            N_OBS=("APT_ICAO", "count"),
            N_AIRPORT=("APT_ICAO", "nunique"),
            TRUE_STATE_TRAFFIC_MEAN=("TRUE_STATE_TRAFFIC", "mean"),
            PRED_STATE_TRAFFIC_MEAN=("PRED_STATE_TRAFFIC", "mean"),
            AIRPORT_MAE=("TOTAL_ABS_ERROR", "mean"),
            AIRPORT_WAPE_NUM=("TOTAL_ABS_ERROR", "sum"),
            AIRPORT_WAPE_DEN=("TRUE_AIRPORT_TRAFFIC", lambda x: x.abs().sum()),
            STATE_COMPONENT_MAE=("ABS_STATE_COMPONENT", "mean"),
            SHARE_COMPONENT_MAE=("ABS_SHARE_COMPONENT", "mean"),
            INTERACTION_COMPONENT_MAE=("ABS_INTERACTION_COMPONENT", "mean"),
            STATE_COMPONENT_TOTAL_ABS=("ABS_STATE_COMPONENT", "sum"),
            SHARE_COMPONENT_TOTAL_ABS=("ABS_SHARE_COMPONENT", "sum"),
            INTERACTION_COMPONENT_TOTAL_ABS=("ABS_INTERACTION_COMPONENT", "sum"),
            AVG_STATE_ERROR_RATIO=("STATE_ERROR_RATIO", "mean"),
            AVG_SHARE_ERROR_RATIO=("SHARE_ERROR_RATIO", "mean"),
            AVG_INTERACTION_ERROR_RATIO=("INTERACTION_ERROR_RATIO", "mean"),
        )
        .reset_index()
    )

    summary["AIRPORT_WAPE"] = np.where(
        summary["AIRPORT_WAPE_DEN"] > 0,
        summary["AIRPORT_WAPE_NUM"] / summary["AIRPORT_WAPE_DEN"],
        np.nan,
    )

    summary = add_aggregate_ratios(summary)

    return summary.sort_values(
        ["SPLIT", "STATE_FORECAST_MODE", "AIRPORT_MAE"],
        ascending=[True, True, False],
    )


def build_airport_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(
            [
                "SPLIT",
                "STATE_FORECAST_MODE",
                "STATE_NAME",
                "APT_ICAO",
                "APT_NAME",
            ]
        )
        .agg(
            N_DAYS=("FLT_DATE", "nunique"),
            TRUE_AIRPORT_TRAFFIC_MEAN=("TRUE_AIRPORT_TRAFFIC", "mean"),
            PRED_AIRPORT_TRAFFIC_MEAN=("PRED_AIRPORT_TRAFFIC", "mean"),
            TRUE_SHARE_MEAN=("TRUE_AIRPORT_SHARE", "mean"),
            PRED_SHARE_MEAN=("PRED_AIRPORT_SHARE_NORM", "mean"),
            AIRPORT_MAE=("TOTAL_ABS_ERROR", "mean"),
            AIRPORT_WAPE_NUM=("TOTAL_ABS_ERROR", "sum"),
            AIRPORT_WAPE_DEN=("TRUE_AIRPORT_TRAFFIC", lambda x: x.abs().sum()),
            STATE_COMPONENT_MAE=("ABS_STATE_COMPONENT", "mean"),
            SHARE_COMPONENT_MAE=("ABS_SHARE_COMPONENT", "mean"),
            INTERACTION_COMPONENT_MAE=("ABS_INTERACTION_COMPONENT", "mean"),
            STATE_COMPONENT_TOTAL_ABS=("ABS_STATE_COMPONENT", "sum"),
            SHARE_COMPONENT_TOTAL_ABS=("ABS_SHARE_COMPONENT", "sum"),
            INTERACTION_COMPONENT_TOTAL_ABS=("ABS_INTERACTION_COMPONENT", "sum"),
            AVG_STATE_ERROR_RATIO=("STATE_ERROR_RATIO", "mean"),
            AVG_SHARE_ERROR_RATIO=("SHARE_ERROR_RATIO", "mean"),
            AVG_INTERACTION_ERROR_RATIO=("INTERACTION_ERROR_RATIO", "mean"),
        )
        .reset_index()
    )

    summary["AIRPORT_WAPE"] = np.where(
        summary["AIRPORT_WAPE_DEN"] > 0,
        summary["AIRPORT_WAPE_NUM"] / summary["AIRPORT_WAPE_DEN"],
        np.nan,
    )

    summary = add_aggregate_ratios(summary)

    return summary.sort_values(
        ["SPLIT", "STATE_FORECAST_MODE", "AIRPORT_MAE"],
        ascending=[True, True, False],
    )


def build_source_count_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["SPLIT", "STATE_FORECAST_MODE", "MAIN_ERROR_SOURCE"])
        .size()
        .reset_index(name="N_OBS")
    )

    summary["RATIO"] = (
        summary["N_OBS"]
        / summary.groupby(["SPLIT", "STATE_FORECAST_MODE"])["N_OBS"].transform("sum")
    )

    return summary.sort_values(
        ["SPLIT", "STATE_FORECAST_MODE", "N_OBS"],
        ascending=[True, True, False],
    )


# =========================================================
# 10. MAIN
# =========================================================

def main():
    print("PROJECT_ROOT:")
    print(PROJECT_ROOT)

    print("\nINPUT_PATH:")
    print(INPUT_PATH)

    print("\nOUT_DIR:")
    print(OUT_DIR)

    df = load_data()

    train, valid, test = split_data(df)

    train = add_true_state_and_share(train)
    valid = add_true_state_and_share(valid)
    test = add_true_state_and_share(test)

    print("\nSplit sizes")
    print(f"train: {len(train):,}")
    print(f"valid: {len(valid):,}")
    print(f"test : {len(test):,}")

    hist_share = build_historical_share(train)
    state_forecast_tables = build_state_forecast_tables(train)

    all_details = []
    all_eligibility = []

    for split_name, split_df in [
        ("valid_202601_202602", valid),
        ("test_202603", test),
    ]:
        for mode in [
            "seasonal_naive_state",
            "oracle_state",
        ]:
            eval_df, eligibility = build_eval_data(
                split_df=split_df,
                hist_share=hist_share,
                state_forecast_tables=state_forecast_tables,
                split_name=split_name,
                state_forecast_mode=mode,
            )

            eval_df = decompose_error(eval_df)

            all_details.append(eval_df)
            all_eligibility.append(eligibility)

    detail = pd.concat(all_details, ignore_index=True)
    eligibility = pd.concat(all_eligibility, ignore_index=True)

    overall = build_overall_summary(detail)
    state_summary = build_state_summary(detail)
    airport_summary = build_airport_summary(detail)
    source_counts = build_source_count_summary(detail)

    detail.to_csv(
        OUT_DIR / "airport_error_decomposition_detail.csv",
        index=False,
    )

    overall.to_csv(
        OUT_DIR / "overall_error_decomposition_summary.csv",
        index=False,
    )

    state_summary.to_csv(
        OUT_DIR / "state_error_decomposition_summary.csv",
        index=False,
    )

    airport_summary.to_csv(
        OUT_DIR / "airport_error_decomposition_summary.csv",
        index=False,
    )

    source_counts.to_csv(
        OUT_DIR / "main_error_source_counts.csv",
        index=False,
    )

    eligibility.to_csv(
        OUT_DIR / "decomposition_eligibility_summary.csv",
        index=False,
    )

    hist_share.to_csv(
        OUT_DIR / "historical_airport_share_train_2025.csv",
        index=False,
    )

    print("\n===== Overall Error Decomposition =====")
    print(
        overall[
            [
                "SPLIT",
                "STATE_FORECAST_MODE",
                "N_OBS",
                "N_STATE",
                "N_AIRPORT",
                "AIRPORT_MAE",
                "AIRPORT_WAPE",
                "AGG_STATE_ERROR_RATIO",
                "AGG_SHARE_ERROR_RATIO",
                "AGG_INTERACTION_ERROR_RATIO",
                "MAX_ABS_CHECK_DIFF",
            ]
        ]
    )

    print("\n===== Main Error Source Counts =====")
    print(source_counts)

    print("\nSaved outputs:")
    print(OUT_DIR / "airport_error_decomposition_detail.csv")
    print(OUT_DIR / "overall_error_decomposition_summary.csv")
    print(OUT_DIR / "state_error_decomposition_summary.csv")
    print(OUT_DIR / "airport_error_decomposition_summary.csv")
    print(OUT_DIR / "main_error_source_counts.csv")
    print(OUT_DIR / "decomposition_eligibility_summary.csv")
    print(OUT_DIR / "historical_airport_share_train_2025.csv")


if __name__ == "__main__":
    main()
