"""timemixer: saved forecasts and original-checkpoint inference."""
from .common import SavedForecaster


class Forecaster(SavedForecaster):
    name = "timemixer"
