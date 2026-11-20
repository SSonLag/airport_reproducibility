import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from src.prospective_experiment import (
    Experiment, HORIZON, arrays, origins, training_ids, scaler,
    shrink_covariance, mint_projection, block_gain, temporal_basis,
)


class FakeVintage:
    def features(self, cutoff, buffer):
        cutoff = pd.Timestamp(cutoff)
        return np.array([np.sin(cutoff.dayofyear/365), cutoff.year-2016., .2]), {
            'origin': str(cutoff.date()), 'prior_snapshot_after_withdrawal': False}


def fixture(output, values=None):
    e = Experiment.__new__(Experiment)
    e.out = Path(output)
    e.a = SimpleNamespace(models=['seasonal_naive_364'], seeds=[2021], refit_months=1,
        train_stride=7, alphas=[1., 100.], strengths=[0., .5, 1.], buffer_days=14,
        test_end='2023-03-31', bootstrap_reps=20, block_origins=4, workers=1,
        epochs=1, patience=1, batch_size=16, inner_days=90,
        legacy_root=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'))
    e.dates = pd.date_range('2016-01-01', '2023-03-31')
    rng = np.random.default_rng(34)
    t = np.arange(len(e.dates))[:, None]
    bottom = 20+np.arange(71)[None, :]+.02*t+3*np.sin(t/13)+rng.normal(0, 1, (len(t), 71))
    aggregate = np.zeros((32, 71))
    aggregate[0] = 1
    for j, group in enumerate(np.array_split(np.arange(71), 3)):
        aggregate[1+j, group] = 1
    for j, group in enumerate(np.array_split(np.arange(71), 28)):
        aggregate[4+j, group] = 1
    e.s = np.vstack([aggregate, np.eye(71)])
    e.bottom = np.arange(32, 103)
    e.values = bottom@e.s.T if values is None else values
    e.nodes = np.array([f'n{j}' for j in range(103)])
    e.levels = np.array(['europe']+['region']*3+['state']*28+['airport']*71)
    e.grids = {'seasonal_naive_364': [{'params': {}, 'learning_rate': 1e-4}]}
    e.factory, e.device = None, 'cpu'
    e.gdp = e.esi = FakeVintage()
    e.macro_cache = {}
    return e


class ProspectiveTests(unittest.TestCase):
    def test_split_boundaries_and_shared_weekly_grid(self):
        dates = pd.date_range('2016-01-01', '2023-12-31')
        for year in (2020, 2021, 2022, 2023):
            ids = origins(dates, f'{year}-01-01', f'{year}-12-31')
            self.assertTrue((dates[ids].year == year).all())
            self.assertTrue((dates[ids+HORIZON-1].year == year).all())
            self.assertTrue(((dates[ids]-pd.Timestamp('2018-01-01')).days % 7 == 0).all())

    def test_training_horizon_is_fully_observed(self):
        dates = pd.date_range('2016-01-01', '2020-12-31')
        end = pd.Timestamp('2018-04-30')
        ids = training_ids(dates, end, 7)
        self.assertLessEqual(dates[ids[-1]+27], end)
        self.assertGreater(dates[ids[-1]+34], end)

    def test_future_targets_cannot_change_encoder_or_decoder(self):
        dates = pd.date_range('2016-01-01', periods=800)
        values = np.arange(1600, dtype=float).reshape(800, 2)
        mean, scale = scaler(values, dates, dates[600])
        first = 650
        before = arrays(values, dates, [first], mean, scale)
        changed = values.copy(); changed[first:] += 1e6
        after = arrays(changed, dates, [first], mean, scale)
        for key in ('X', 'X_dec', 'X_mark', 'Y_mark', 'X_dec_mark'):
            np.testing.assert_array_equal(before[key], after[key])
        self.assertFalse(np.array_equal(before['Y'], after['Y']))
        np.testing.assert_array_equal(before['X_dec'][:, -28:], 0)

    def test_future_values_do_not_change_scaler(self):
        dates = pd.date_range('2016-01-01', periods=900)
        x = np.arange(1800).reshape(900, 2).astype(float)
        first = scaler(x, dates, dates[600])
        x[601:] *= 1e8
        second = scaler(x, dates, dates[600])
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)

    def test_shrinkage_matches_existing_estimator_for_nondegenerate_data(self):
        e = np.random.default_rng(17).normal(size=(48, 10))*np.arange(1, 11)
        w, _, audit = shrink_covariance(e)
        z = e-e.mean(0); n, k = z.shape
        c = z.T@z/n; v = np.diag(c)
        z /= np.sqrt(v)
        corr = c/np.sqrt(np.outer(v, v)); np.fill_diagonal(corr, 1)
        vc = ((z*z).T@(z*z)-(z.T@z)**2/n)/(n*(n-1)); np.fill_diagonal(vc, 0)
        delta = np.clip(vc.sum()/((corr-np.eye(k))**2).sum(), 0, 1)
        expected = delta*np.diag(v)+(1-delta)*c
        np.testing.assert_allclose(w, expected, atol=1e-12)
        self.assertAlmostEqual(audit['shrinkage_intensity'], delta)

    def test_degenerate_error_covariance_is_regularized_and_reported(self):
        errors = np.random.default_rng(2).normal(size=(20, 4)); errors[:, 2] = 0
        w, _, audit = shrink_covariance(errors)
        self.assertGreater(np.linalg.eigvalsh(w).min(), 0)
        self.assertEqual(audit['floored_nodes'], 1)

    def test_projection_preserves_coherence_and_covariance_scale_cancels(self):
        s = np.array([[1., 1.], [1., 0.], [0., 1.]])
        w, _, _ = shrink_covariance(np.random.default_rng(1).normal(size=(30, 3)))
        p = mint_projection(s, w)
        np.testing.assert_allclose(p@s, s, atol=1e-12)
        np.testing.assert_allclose(p, mint_projection(s, 12*w), atol=1e-12)
        raw = np.array([100., 60., 50.]); rec = p@raw
        self.assertAlmostEqual(rec[0], rec[1]+rec[2])

    def test_block_gain_has_expected_sign(self):
        y = np.ones((20, 28, 3))*10
        gain = block_gain(y, y+2, y+1, 200, 4)
        self.assertAlmostEqual(gain['gain_wape_pp'], 10.)
        self.assertGreater(gain['ci_low_pp'], 0)

    def test_temporal_basis_matches_lag_correlation_eigenvectors(self):
        values = np.random.default_rng(2).normal(size=(700, 3))
        q = temporal_basis(values, 28)
        np.testing.assert_allclose(q@q.T, np.eye(28), atol=1e-6)
        c = np.mean([np.corrcoef(np.lib.stride_tricks.sliding_window_view(values[:, j], 28), rowvar=False)
                     for j in range(3)], axis=0)
        rotated = q@c@q.T
        np.testing.assert_allclose(rotated, np.diag(np.diag(rotated)), atol=1e-6)

    def test_pipeline_and_test_mutation_do_not_change_selection_or_P(self):
        with tempfile.TemporaryDirectory() as tmp:
            e = fixture(Path(tmp)/'a'); e.validate_data()
            for step in ('oof', 'select', 'final', 'calibrate'):
                getattr(e, step)()
            e.fit_level = lambda *a, **k: self.fail('Test attempted to fit a model')
            e.evaluate()
            changed = e.values.copy()
            # First forecast is issued on Jan 1; mutate Jan 2 onward only.
            mask = e.dates >= '2023-01-02'
            changed[mask] *= 2
            f = fixture(Path(tmp)/'b', changed)
            for step in ('oof', 'select', 'final', 'calibrate'):
                getattr(f, step)()
            f.fit_level = lambda *a, **k: self.fail('Test attempted to fit a model')
            f.evaluate()
            a = e.out/'selection/seasonal_naive_364/selection.json'
            b = f.out/'selection/seasonal_naive_364/selection.json'
            self.assertEqual(json.loads(a.read_text()), json.loads(b.read_text()))
            with np.load(e.out/'reconciliation/seasonal_naive_364/projections.npz') as a, np.load(f.out/'reconciliation/seasonal_naive_364/projections.npz') as b:
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])
            with np.load(e.out/'test/seasonal_naive_364/forecasts.npz') as a, np.load(f.out/'test/seasonal_naive_364/forecasts.npz') as b:
                for key in a.files:
                    if key not in {'ids', 'actual'}:
                        np.testing.assert_array_equal(a[key][0], b[key][0])
            metrics = pd.read_csv(e.out/'metrics.csv')
            self.assertEqual(set(metrics.method), {'Unreconciled', 'Bottom-Up', 'OLS', 'WLS', 'MinT-S'})
            self.assertTrue(np.isfinite(metrics.wape_pct).all())
            # A resumed OOF stage must reuse predictions rather than refit.
            e.fit_level = lambda *a, **k: self.fail('Resumed fit was invoked')
            e.oof()

    def test_neural_fold_train_predict_and_future_target_invariance(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch is not installed')
        with tempfile.TemporaryDirectory() as tmp:
            e = fixture(tmp)
            e.a.train_stride = 28
            torch.set_num_threads(1)
            # Use local LSTM to test the complete training path without legacy files.
            values = e.values[:, 32:34].copy()
            end = pd.Timestamp('2017-12-31')
            folder = Path(tmp)/'model'; folder.mkdir()
            candidate = {'params': {}, 'learning_rate': 1e-4}
            fit = e.fit_level('lstm', candidate, values, end, folder)
            ids = origins(e.dates, '2018-01-01', '2018-02-01')[:1]
            before = e.predict_level('lstm', candidate, values, ids, folder, fit)
            values[ids[0]:] *= 10
            after = e.predict_level('lstm', candidate, values, ids, folder, fit)
            np.testing.assert_array_equal(before, after)
            self.assertEqual(before.shape, (1, 28, 2))

    def test_statistical_forecast_updates_states_without_refitting(self):
        with tempfile.TemporaryDirectory() as tmp:
            e = fixture(tmp)
            end = pd.Timestamp('2017-12-31')
            t = np.arange(len(e.dates))
            values = (30+2*np.sin(2*np.pi*t/7)+np.random.default_rng(44).normal(0, .3, len(t)))[:, None]
            for name, params in [('arima', {'order': [1, 0, 0]}), ('ets_ana_weekly', {})]:
                folder = Path(tmp)/name
                candidate = {'params': params}
                fit = e.fit_level(name, candidate, values, end, folder)
                ids = origins(e.dates, '2018-01-01', '2018-02-28')[:2]
                before = e.predict_level(name, candidate, values, ids, folder, fit)
                changed = values.copy(); changed[ids[0]:] += 3
                after = e.predict_level(name, candidate, changed, ids, folder, fit)
                np.testing.assert_array_equal(before[0], after[0])
                self.assertTrue(np.isfinite(before).all())
                self.assertFalse(np.allclose(before[1], after[1]))


if __name__ == '__main__':
    unittest.main()
