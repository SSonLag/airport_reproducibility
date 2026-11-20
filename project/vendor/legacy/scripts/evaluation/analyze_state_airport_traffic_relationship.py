from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)


# =========================================================
# 0. CONFIG
# =========================================================

DATASET_GROUP = "airport_traffic"
YEARS = [2025, 2026]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "EUROCONTROL" / DATASET_GROUP
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "state_airport_traffic_relationship"

TARGET_COL = "FLT_TOT_1"

LR_PARAMS = {
    "fit_intercept": True,
    "copy_X": True,
    "n_jobs": None,
    "positive": False,
}


def rmse_score(y_true, y_pred):
    return root_mean_squared_error(y_true, y_pred)


# =========================================================
# 1. LOAD DATA
# =========================================================

dfs = []

for year in YEARS:
    path = DATA_DIR / f"{DATASET_GROUP}_{year}.csv"
    tmp = pd.read_csv(path)
    tmp["SOURCE_YEAR"] = year
    dfs.append(tmp)

df = pd.concat(dfs, ignore_index=True)

print("Raw shape:", df.shape)
print("Raw columns:")
print(df.columns.tolist())


# =========================================================
# 2. REMOVE IFR_2 COLUMNS
# =========================================================

ifr2_cols = [c for c in df.columns if "IFR_2" in c]

df = df.drop(columns=ifr2_cols)

print("\nDropped IFR_2 columns:")
print(ifr2_cols)

print("\nShape after IFR_2 removal:", df.shape)


# =========================================================
# 3. BASIC CLEANING
# =========================================================

df["FLT_DATE"] = pd.to_datetime(df["FLT_DATE"], errors="coerce")

required_cols = [
    "FLT_DATE",
    "APT_ICAO",
    "APT_NAME",
    "STATE_NAME",
    TARGET_COL,
]

df = df[required_cols].copy()

df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")

df = df.dropna(
    subset=[
        "FLT_DATE",
        "APT_ICAO",
        "STATE_NAME",
        TARGET_COL,
    ]
)

df = df.sort_values(["FLT_DATE", "STATE_NAME", "APT_ICAO"])

print("\nCleaned shape:", df.shape)
print(df.head())


# =========================================================
# 4. SPLIT
# =========================================================

train = df[
    (df["FLT_DATE"] >= "2025-01-01")
    & (df["FLT_DATE"] <= "2025-12-31")
].copy()

valid = df[
    (df["FLT_DATE"] >= "2026-01-01")
    & (df["FLT_DATE"] <= "2026-02-28")
].copy()

test = df[
    (df["FLT_DATE"] >= "2026-03-01")
    & (df["FLT_DATE"] <= "2026-03-31")
].copy()

print("\nSplit sizes")
print("train:", len(train))
print("valid:", len(valid))
print("test :", len(test))


# =========================================================
# 5. ADD STATE TRAFFIC & AIRPORT SHARE
# =========================================================

def add_state_total_and_share(data):
    data = data.copy()

    data["STATE_TRAFFIC"] = (
        data.groupby(["STATE_NAME", "FLT_DATE"])[TARGET_COL]
        .transform("sum")
    )

    data["AIRPORT_SHARE_IN_STATE"] = (
        data[TARGET_COL] / data["STATE_TRAFFIC"]
    )

    return data


train = add_state_total_and_share(train)
valid = add_state_total_and_share(valid)
test = add_state_total_and_share(test)


# =========================================================
# 6. CORRELATION SUMMARY
# =========================================================

def correlation_summary(data, name):
    tmp = data.dropna(subset=["STATE_TRAFFIC", TARGET_COL]).copy()

    pearson = pearsonr(tmp["STATE_TRAFFIC"], tmp[TARGET_COL])[0]
    spearman = spearmanr(tmp["STATE_TRAFFIC"], tmp[TARGET_COL])[0]

    print(f"\n[{name}] State traffic vs Airport traffic")
    print("Pearson :", round(pearson, 4))
    print("Spearman:", round(spearman, 4))

    return {
        "split": name,
        "pearson": pearson,
        "spearman": spearman,
        "n_obs": len(tmp),
    }


corr_results = [
    correlation_summary(train, "TRAIN 2025.01~2025.12"),
    correlation_summary(valid, "VALID 2026.01~2026.02"),
    correlation_summary(test, "TEST 2026.03"),
]

corr_results = pd.DataFrame(corr_results)


# =========================================================
# 7. LINEAR REGRESSION: STATE_TRAFFIC -> AIRPORT_TRAFFIC
# =========================================================

def linear_regression_eval(data, name):
    tmp = data.dropna(subset=["STATE_TRAFFIC", TARGET_COL]).copy()

    X = tmp[["STATE_TRAFFIC"]]
    y = tmp[TARGET_COL]

    model = LinearRegression(**LR_PARAMS)
    model.fit(X, y)

    pred = model.predict(X)

    r2 = r2_score(y, pred)
    mae = mean_absolute_error(y, pred)
    rmse = rmse_score(y, pred)

    print(f"\n[{name}] Linear Regression: State traffic -> Airport traffic")
    print("fit_intercept:", LR_PARAMS["fit_intercept"])
    print("positive     :", LR_PARAMS["positive"])
    print("coef         :", round(model.coef_[0], 8))
    print("intercept    :", round(model.intercept_, 8))
    print("R2           :", round(r2, 4))
    print("MAE          :", round(mae, 4))
    print("RMSE         :", round(rmse, 4))

    tmp["LR_STATE_PRED"] = pred
    tmp["LR_STATE_ABS_ERR"] = np.abs(tmp[TARGET_COL] - tmp["LR_STATE_PRED"])

    summary = {
        "split": name,
        "coef": model.coef_[0],
        "intercept": model.intercept_,
        "r2": r2,
        "mae": mae,
        "rmse": rmse,
        "n_obs": len(tmp),
    }

    return model, tmp, summary


lr_train_model, train_lr_eval, lr_train_summary = linear_regression_eval(
    train,
    "TRAIN",
)

lr_valid_model, valid_lr_eval, lr_valid_summary = linear_regression_eval(
    valid,
    "VALID",
)

lr_test_model, test_lr_eval, lr_test_summary = linear_regression_eval(
    test,
    "TEST",
)

lr_summary = pd.DataFrame([
    lr_train_summary,
    lr_valid_summary,
    lr_test_summary,
])


# =========================================================
# 8. STATE-BY-STATE CORRELATION + R2
# =========================================================

def state_level_analysis(data, name, min_obs=30):
    rows = []

    for state_name, g in data.groupby("STATE_NAME"):
        g = g.dropna(subset=["STATE_TRAFFIC", TARGET_COL]).copy()

        if len(g) < min_obs:
            continue

        if g["STATE_TRAFFIC"].nunique() <= 1:
            continue

        if g[TARGET_COL].nunique() <= 1:
            continue

        X = g[["STATE_TRAFFIC"]]
        y = g[TARGET_COL]

        model = LinearRegression(**LR_PARAMS)
        model.fit(X, y)
        pred = model.predict(X)

        rows.append({
            "SPLIT": name,
            "STATE_NAME": state_name,
            "N_OBS": len(g),
            "N_AIRPORT": g["APT_ICAO"].nunique(),
            "PEARSON_STATE_AIRPORT": pearsonr(g["STATE_TRAFFIC"], g[TARGET_COL])[0],
            "SPEARMAN_STATE_AIRPORT": spearmanr(g["STATE_TRAFFIC"], g[TARGET_COL])[0],
            "LR_R2": r2_score(y, pred),
            "LR_MAE": mean_absolute_error(y, pred),
            "AVG_AIRPORT_SHARE": g["AIRPORT_SHARE_IN_STATE"].mean(),
            "STD_AIRPORT_SHARE": g["AIRPORT_SHARE_IN_STATE"].std(),
        })

    return pd.DataFrame(rows)


state_train = state_level_analysis(train, "TRAIN", min_obs=30)
state_valid = state_level_analysis(valid, "VALID", min_obs=10)
state_test = state_level_analysis(test, "TEST", min_obs=5)

print("\nLowest State-Airport LR R2 - TRAIN")
print(
    state_train
    .sort_values("LR_R2")
    .head(20)
)

print("\nHighest airport share volatility - TRAIN")
print(
    state_train
    .sort_values("STD_AIRPORT_SHARE", ascending=False)
    .head(20)
)


# =========================================================
# 9. HISTORICAL SHARE BASELINE
# =========================================================
# 2025년 평균 airport share를 사용해서
# 2026.03 State traffic을 Airport traffic으로 배분

hist_share = (
    train.groupby(["STATE_NAME", "APT_ICAO", "APT_NAME"])["AIRPORT_SHARE_IN_STATE"]
    .mean()
    .reset_index()
    .rename(columns={"AIRPORT_SHARE_IN_STATE": "HIST_AVG_SHARE"})
)

test_eval = test.merge(
    hist_share,
    on=["STATE_NAME", "APT_ICAO", "APT_NAME"],
    how="inner",
)

test_eval["SHARE_BASED_PRED"] = (
    test_eval["STATE_TRAFFIC"] * test_eval["HIST_AVG_SHARE"]
)

test_eval["SHARE_BASED_ABS_ERR"] = (
    test_eval[TARGET_COL] - test_eval["SHARE_BASED_PRED"]
).abs()

test_eval["SHARE_BASED_APE"] = (
    test_eval["SHARE_BASED_ABS_ERR"]
    / test_eval[TARGET_COL].replace(0, np.nan)
)

share_r2 = r2_score(
    test_eval[TARGET_COL],
    test_eval["SHARE_BASED_PRED"],
)

share_mae = mean_absolute_error(
    test_eval[TARGET_COL],
    test_eval["SHARE_BASED_PRED"],
)

share_rmse = rmse_score(
    test_eval[TARGET_COL],
    test_eval["SHARE_BASED_PRED"],
)

share_corr = pearsonr(
    test_eval[TARGET_COL],
    test_eval["SHARE_BASED_PRED"],
)[0]

print("\n[TEST 2026.03] Historical Share Baseline")
print("R2      :", round(share_r2, 4))
print("MAE     :", round(share_mae, 4))
print("RMSE    :", round(share_rmse, 4))
print("Pearson :", round(share_corr, 4))


# =========================================================
# 10. COMPARE LR VS HISTORICAL SHARE ON TEST
# =========================================================

test_lr_for_compare = test_lr_eval[
    [
        "FLT_DATE",
        "STATE_NAME",
        "APT_ICAO",
        "APT_NAME",
        TARGET_COL,
        "LR_STATE_PRED",
        "LR_STATE_ABS_ERR",
    ]
].copy()

compare_test = test_eval.merge(
    test_lr_for_compare,
    on=[
        "FLT_DATE",
        "STATE_NAME",
        "APT_ICAO",
        "APT_NAME",
        TARGET_COL,
    ],
    how="inner",
)

compare_test["BETTER_MODEL"] = np.where(
    compare_test["LR_STATE_ABS_ERR"] < compare_test["SHARE_BASED_ABS_ERR"],
    "LR_STATE",
    "HIST_SHARE",
)

print("\n[TEST 2026.03] LR vs Historical Share")
print(compare_test["BETTER_MODEL"].value_counts())

print("\nWorst airports by Historical Share error")
print(
    compare_test[
        [
            "FLT_DATE",
            "STATE_NAME",
            "APT_ICAO",
            "APT_NAME",
            TARGET_COL,
            "STATE_TRAFFIC",
            "AIRPORT_SHARE_IN_STATE",
            "HIST_AVG_SHARE",
            "SHARE_BASED_PRED",
            "SHARE_BASED_ABS_ERR",
            "SHARE_BASED_APE",
            "LR_STATE_PRED",
            "LR_STATE_ABS_ERR",
            "BETTER_MODEL",
        ]
    ]
    .sort_values("SHARE_BASED_ABS_ERR", ascending=False)
    .head(50)
)


# =========================================================
# 11. SAVE RESULTS
# =========================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

corr_results.to_csv(OUTPUT_DIR / "corr_summary.csv", index=False)
lr_summary.to_csv(OUTPUT_DIR / "lr_summary.csv", index=False)

state_train.to_csv(OUTPUT_DIR / "state_level_analysis_train.csv", index=False)
state_valid.to_csv(OUTPUT_DIR / "state_level_analysis_valid.csv", index=False)
state_test.to_csv(OUTPUT_DIR / "state_level_analysis_test.csv", index=False)

hist_share.to_csv(OUTPUT_DIR / "historical_airport_share_2025.csv", index=False)
test_eval.to_csv(OUTPUT_DIR / "test_202603_historical_share_eval.csv", index=False)
compare_test.to_csv(OUTPUT_DIR / "test_202603_lr_vs_hist_share.csv", index=False)

train_lr_eval.to_csv(OUTPUT_DIR / "train_lr_state_airport_eval.csv", index=False)
valid_lr_eval.to_csv(OUTPUT_DIR / "valid_lr_state_airport_eval.csv", index=False)
test_lr_eval.to_csv(OUTPUT_DIR / "test_lr_state_airport_eval.csv", index=False)

print(f"\nSaved all result CSV files to: {OUTPUT_DIR}")
