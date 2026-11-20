"""One importable forecaster adapter per model."""
from importlib import import_module

MODELS = (
    "seasonal_naive_7", "seasonal_naive_364", "ets_ana_weekly", "sarima_auto_weekly",
    "ridge", "xgboost", "lightgbm", "linear", "nlinear", "dlinear", "olinear",
    "timemixer", "arima", "lstm", "autoformer", "lasso", "resnet18", "resnet50",
)


def get_forecaster(name):
    if name not in MODELS:
        raise ValueError(name)
    return import_module(f"src.module.{name}").Forecaster()
