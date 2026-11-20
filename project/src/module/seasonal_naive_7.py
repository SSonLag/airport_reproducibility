"""seasonal_naive_7: independent experiment adapter."""
from .statistical import StatisticalForecaster


class Forecaster(StatisticalForecaster):
    name = "seasonal_naive_7"
    season = 7
