"""sarima_auto_weekly: independent experiment adapter."""
from .statistical import StatisticalForecaster


class Forecaster(StatisticalForecaster):
    name = "sarima_auto_weekly"
    season = None
