import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


# =========================================================
# 0. LOAD PREVIOUS OUTPUT
# =========================================================
# 기존 코드에서 저장한 파일 사용

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "state_airport_traffic_relationship"
    / "test_202603_historical_share_eval.csv"
)
OUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "state_airport_failure_logit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_PATH)

df["FLT_DATE"] = pd.to_datetime(df["FLT_DATE"])


# =========================================================
# 1. FAILURE LABEL DEFINITION
# =========================================================
# 방법 A: 절대오차 상위 5%
# 방법 B: APE 상위 5%
# 방법 C: 둘 중 하나라도 해당되면 failure
#
# 우선 C 추천

abs_err_threshold = df["SHARE_BASED_ABS_ERR"].quantile(0.95)
ape_threshold = df["SHARE_BASED_APE"].replace([np.inf, -np.inf], np.nan).quantile(0.95)

df["FAILURE"] = (
    (df["SHARE_BASED_ABS_ERR"] >= abs_err_threshold) |
    (df["SHARE_BASED_APE"] >= ape_threshold)
).astype(int)

print("ABS error threshold:", abs_err_threshold)
print("APE threshold      :", ape_threshold)
print("\nFailure distribution")
print(df["FAILURE"].value_counts())
print(df["FAILURE"].value_counts(normalize=True))


# =========================================================
# 2. FEATURE SET
# =========================================================
# feature engineering은 최소화.
# 이미 존재하거나 baseline 산출 과정에서 생성된 정보만 사용.

df["DAY_OF_WEEK"] = df["FLT_DATE"].dt.dayofweek
df["DAY_OF_MONTH"] = df["FLT_DATE"].dt.day
df["IS_WEEKEND"] = df["DAY_OF_WEEK"].isin([5, 6]).astype(int)

feature_cols_numeric = [
    "STATE_TRAFFIC",
    "HIST_AVG_SHARE",
    "SHARE_BASED_PRED",
    "AIRPORT_SHARE_IN_STATE",
    "DAY_OF_WEEK",
    "DAY_OF_MONTH",
    "IS_WEEKEND",
]

feature_cols_categorical = [
    "STATE_NAME",
    "APT_ICAO",
]

target_col = "FAILURE"

model_df = df[
    feature_cols_numeric +
    feature_cols_categorical +
    [target_col]
].copy()

model_df = model_df.replace([np.inf, -np.inf], np.nan)
model_df = model_df.dropna()


# =========================================================
# 3. TRAIN / TEST SPLIT WITHIN 2026.03
# =========================================================
# 지금은 test month 하나뿐이라 내부 split.
# 나중에는 2026.01~02 train, 2026.03 test로 바꾸는 게 더 엄밀함.

X = model_df[feature_cols_numeric + feature_cols_categorical]
y = model_df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y,
)


# =========================================================
# 4. LOGISTIC REGRESSION PIPELINE
# =========================================================

numeric_transformer = StandardScaler()

categorical_transformer = OneHotEncoder(
    handle_unknown="ignore",
    min_frequency=5,
)

preprocess = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, feature_cols_numeric),
        ("cat", categorical_transformer, feature_cols_categorical),
    ]
)

logit = LogisticRegression(
    penalty="l2",
    C=1.0,
    solver="saga",
    class_weight="balanced",
    max_iter=5000,
    random_state=42,
    n_jobs=-1,
)

clf = Pipeline(
    steps=[
        ("preprocess", preprocess),
        ("model", logit),
    ]
)

clf.fit(X_train, y_train)


# =========================================================
# 5. EVALUATION
# =========================================================

pred = clf.predict(X_test)
proba = clf.predict_proba(X_test)[:, 1]

print("\nClassification Report")
print(classification_report(y_test, pred, digits=4))

print("ROC-AUC:", round(roc_auc_score(y_test, proba), 4))
print("PR-AUC :", round(average_precision_score(y_test, proba), 4))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, pred))


# =========================================================
# 6. COEFFICIENT INTERPRETATION
# =========================================================

preprocessor = clf.named_steps["preprocess"]
model = clf.named_steps["model"]

num_features = feature_cols_numeric

cat_features = (
    preprocessor
    .named_transformers_["cat"]
    .get_feature_names_out(feature_cols_categorical)
    .tolist()
)

all_features = num_features + cat_features

coef_df = pd.DataFrame({
    "feature": all_features,
    "coef": model.coef_[0],
})

coef_df["odds_ratio"] = np.exp(coef_df["coef"])
coef_df["abs_coef"] = coef_df["coef"].abs()

coef_df = coef_df.sort_values("abs_coef", ascending=False)

print("\nTop positive coefficients = failure probability increases")
print(
    coef_df
    .sort_values("coef", ascending=False)
    .head(30)
)

print("\nTop negative coefficients = failure probability decreases")
print(
    coef_df
    .sort_values("coef", ascending=True)
    .head(30)
)


# =========================================================
# 7. SAVE RESULTS
# =========================================================

failure_label_path = OUT_DIR / "full_model_failure_labeled_historical_share_test_202603.csv"
coef_path = OUT_DIR / "full_model_logistic_failure_coefficients.csv"
prediction_path = OUT_DIR / "full_model_logistic_failure_prediction_results.csv"

df.to_csv(failure_label_path, index=False)
coef_df.to_csv(coef_path, index=False)

eval_result = X_test.copy()
eval_result["TRUE_FAILURE"] = y_test.values
eval_result["PRED_FAILURE"] = pred
eval_result["FAILURE_PROBA"] = proba

eval_result.to_csv(prediction_path, index=False)

print("\nSaved:")
print(failure_label_path)
print(coef_path)
print(prediction_path)
