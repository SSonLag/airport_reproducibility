"""seasonal_naive_364: independent experiment adapter."""
from .statistical import StatisticalForecaster


class Forecaster(StatisticalForecaster):
    name = "seasonal_naive_364"
    season = 364
