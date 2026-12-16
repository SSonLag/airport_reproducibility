"""Forecast models in manuscript order and their archived base forecasts."""

MODELS = {
    'ets': 'ETS',
    'sarima': 'SARIMA',
    'ridge': 'Ridge',
    'lasso': 'Lasso',
    'xgboost': 'XGBoost',
    'lstm': 'LSTM',
    'linear': 'Linear',
    'nlinear': 'NLinear',
    'dlinear': 'DLinear',
    'olinear': 'OLinear',
    'timemixer': 'TimeMixer',
}


def base_forecast(data, model):
    """Load a model's saved forecasts and origin identifiers."""
    from numpy import load

    with load(data / 'base' / model / 'forecasts.npz') as archive:
        return archive['prediction'], archive['ids']
