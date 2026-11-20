import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from src.information_methods import (
    AdditionalExperiment, DirectExperiment, JointCovariateModel, fit_node_head,
)
from src.prospective_experiment import atomic_npz
from test_prospective_experiment import fixture


class InformationMethodsTests(unittest.TestCase):
    def test_lasso_matches_independent_lead_reference(self):
        from sklearn.linear_model import Lasso
        rng = np.random.default_rng(33)
        x = rng.normal(size=(60, 2, 4))
        y = rng.normal(size=(60, 28, 2))
        h = fit_node_head(x, y, 'lasso', {'alpha': .01})
        p = h.predict(x)
        for node in range(2):
            z = (x[:, node]-h.mean[node])/h.scale[node]
            for lead in (0, 10, 27):
                ref = Lasso(alpha=.01, max_iter=100000, tol=1e-10).fit(z, y[:, lead, node])
                np.testing.assert_allclose(p[:, lead, node], ref.predict(z), atol=1e-9)
        self.assertLess(max(r['max_kkt'] for r in h.audit['nodes']), 1e-6)

    def test_tree_is_nonlinear_multioutput_and_roundtrips(self):
        rng = np.random.default_rng(11)
        x = rng.uniform(-1, 1, size=(100, 2, 4))
        y = np.repeat((x[:, :, 0]**2)[:, None, :], 28, axis=1)
        h = fit_node_head(x, y, 'extra_trees', {'n_estimators': 30, 'max_depth': 6, 'min_samples_leaf': 2})
        pred = h.predict(x)
        self.assertEqual(pred.shape, (100, 28, 2))
        self.assertLess(np.mean((pred-y)**2), np.var(y)/3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'head.joblib'; joblib.dump(h, path)
            np.testing.assert_array_equal(pred, joblib.load(path).predict(x))

    def test_direct_joint_input_changes_backbone_and_covariate_weights(self):
        backbone = nn.Linear(3, 28)
        net = JointCovariateModel(backbone, 2)
        rng = torch.Generator().manual_seed(7)
        x = torch.randn(8, 3, generator=rng)
        context = torch.randn(8, 1, 2, generator=rng)
        before = backbone.weight.detach().clone()
        optimizer = torch.optim.Adam(net.parameters(), lr=.01)
        prediction = net.combine(backbone(x)[:, :, None], context)
        loss = nn.functional.mse_loss(prediction, context[:, :, :1].transpose(1, 2).expand(-1, 28, 1))
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        self.assertFalse(torch.equal(before, backbone.weight))
        self.assertTrue(torch.any(net.fusion.weight[:, 28:] != 0))

    def test_residual_pipeline_reuses_source_and_never_fits_at_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = fixture(Path(tmp)/'source')
            for step in ('oof', 'select', 'final', 'calibrate', 'evaluate'):
                getattr(source, step)()
            for family in ('lasso', 'extra_trees'):
                obj = AdditionalExperiment.__new__(AdditionalExperiment)
                obj.__dict__.update(copy.copy(source.__dict__))
                obj.out = Path(tmp)/family
                obj.parent = source.out
                obj.family = family
                obj.configs = [{'alpha': .01}] if family == 'lasso' else [
                    {'n_estimators': 3, 'max_depth': 3, 'min_samples_leaf': 5}]
                obj.oof(); obj.select(); obj.final(); obj.calibrate()
                obj.fit_level = lambda *a, **k: self.fail('Test tried to refit a backbone')
                obj.evaluate()
                metrics = pd.read_csv(obj.out/'metrics.csv')
                self.assertTrue(np.isfinite(metrics.wape_pct).all())
                old = obj.values.copy()
                obj.values[obj.dates >= '2023-01-02'] *= 2
                # Remove only the first Test prediction cache? residual raw has
                # none and reconstructs from frozen source forecasts and heads.
                a = obj.raw('seasonal_naive_364', 'test')['gdp_esi'][0]
                obj.values = old
                b = obj.raw('seasonal_naive_364', 'test')['gdp_esi'][0]
                np.testing.assert_array_equal(a, b)

    def test_direct_fold_fit_predict_and_future_target_invariance(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = fixture(tmp)
            obj = DirectExperiment.__new__(DirectExperiment)
            obj.__dict__.update(base.__dict__)
            obj.family = 'direct'
            obj.configs = [{'learning_rate': 1e-3, 'weight_decay': 0.}]
            obj.grids = {'lstm': [{'params': {}}]}
            obj.a.seeds = [2021]
            obj.a.epochs = 1
            obj.a.train_stride = 90
            torch.set_num_threads(1)
            nodes = np.array([32, 33])
            folder = Path(tmp)/'direct'
            end = pd.Timestamp('2017-12-31')
            fit = obj.fit_direct_level('lstm', 0, 'gdp_esi', 0, nodes, end, folder)
            self.assertTrue(fit['backbone_trainable'])
            self.assertEqual(fit['target'], 'observed traffic')
            ids = np.array([obj.dates.get_loc('2018-01-01')])
            mean, scale = np.array(fit['mean']), np.array(fit['scale'])
            stats = np.array(fit['context_mean']), np.array(fit['context_scale'])
            ar, _ = obj.context_arrays(obj.values[:, nodes], nodes, ids, mean, scale, 'gdp_esi', stats)
            before = {k: v.copy() for k, v in ar.items()}
            obj.values[ids[0]:] *= 2
            after, _ = obj.context_arrays(obj.values[:, nodes], nodes, ids, mean, scale, 'gdp_esi', stats)
            for key in ('X', 'X_dec', 'context', 'Y_mark'):
                np.testing.assert_array_equal(before[key], after[key])
            backbone = obj.builder('lstm', 2, 2021, {})
            net = JointCovariateModel(backbone, ar['context'].shape[-1])
            net.load_state_dict(torch.load(folder/'seed_2021.pt', weights_only=True))
            p = obj.infer_joint(net, ar)
            self.assertEqual(p.shape, (1, 28, 2))
            np.testing.assert_array_equal(p, obj.infer_joint(net, after))

    def test_direct_full_pipeline_never_fits_on_test(self):
        class TinyBackbone(nn.Module):
            forecasting_interface = 'encoder_only'
            def __init__(self):
                super().__init__()
                self.projection = nn.Linear(1, 28)
            def forward(self, x):
                return self.projection(x.mean(1)[:, :, None]).transpose(1, 2)

        with tempfile.TemporaryDirectory() as tmp:
            source = fixture(tmp)
            obj = DirectExperiment.__new__(DirectExperiment)
            obj.__dict__.update(source.__dict__)
            obj.a = copy.deepcopy(source.a)
            obj.a.models = ['lstm']; obj.a.train_stride = 90
            obj.family = 'direct'; obj.configs = [{'learning_rate': .001, 'weight_decay': 0.}]
            obj.grids = {'lstm': [{'params': {}}]}
            obj.source_selection = lambda name: {'candidate_index': 0}
            torch.set_num_threads(1)
            with patch('src.prospective_experiment.Experiment.builder', side_effect=lambda *a, **k: TinyBackbone()):
                obj.select(); obj.final(); obj.calibrate()
                obj.fit_direct = lambda *a, **k: self.fail('Test tried to train the direct model')
                obj.fit_direct_level = lambda *a, **k: self.fail('Test tried to train the direct level')
                obj.evaluate()
                original = obj.raw('lstm', 'test')
                obj.values[obj.dates >= '2023-01-02'] *= 2
                for path in (obj.out/'direct_predictions').rglob('test.npz'):
                    path.unlink()
                changed = obj.raw('lstm', 'test')
                for info in original:
                    np.testing.assert_array_equal(original[info][0], changed[info][0])
                metrics = pd.read_csv(obj.out/'metrics.csv')
                self.assertTrue(np.isfinite(metrics.wape_pct).all())


if __name__ == '__main__':
    unittest.main()
