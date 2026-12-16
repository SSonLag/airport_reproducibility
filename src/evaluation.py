"""Evaluation of daily movements at Airport and Total."""

import csv

import numpy as np

from .models import MODELS, base_forecast
from .reconciliation import COMPOSITIONS, mint_s


def score(data, results, models, compositions):
    with np.load(results / 'evaluation_masks.npz') as archive:
        ids = archive['ids']
        masks = {'primary': archive['primary_mask'], 'subsequent': archive['followup_mask']}
    assert len(ids) == 192 and not (masks['primary'] & masks['subsequent']).any()
    assert [int(mask.sum()) for mask in masks.values()] == [153, 35]
    with np.load(data / 'hierarchy.npz') as archive:
        levels = archive['levels']
    with np.load(data / 'actuals.npz') as archive:
        actual = archive['actual']
        np.testing.assert_array_equal(archive['ids'], ids)
    with (results / 'metrics.csv').open() as stream:
        expected = {
            (row['model'], row['structure'], row['level'], row['period']): float(row['wape_pct'])
            for row in csv.DictReader(stream) if row['method'] == 'MinT-S'
        }
    assert len(expected) == 176

    for model in models:
        base, forecast_ids = base_forecast(data, model)
        np.testing.assert_array_equal(forecast_ids, ids)
        for composition in compositions:
            structure, label = COMPOSITIONS[composition]
            forecast, indices = mint_s(data, model, composition, base)
            airport = levels[indices] == 'airport'
            total = levels[indices] == 'europe'
            np.testing.assert_allclose(forecast[:, :, airport].sum(axis=2), forecast[:, :, total][:, :, 0], atol=1e-5)
            for period, mask in masks.items():
                for key, level, select in [('airport', 'Airport', airport), ('europe', 'Total', total)]:
                    observed = actual[mask][:, :, indices[select]]
                    predicted = forecast[mask][:, :, select]
                    wape = 100 * np.abs(predicted - observed).sum() / observed.sum()
                    np.testing.assert_allclose(wape, expected[model, structure, key, period], rtol=0, atol=1e-9)
                    yield dict(model=MODELS[model], composition=label, level=level, period=period, wape_pct=wape)
