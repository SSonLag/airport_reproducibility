"""ets_ana_weekly: independent experiment adapter."""
from .statistical import StatisticalForecaster


class Forecaster(StatisticalForecaster):
    name = "ets_ana_weekly"
    season = None
