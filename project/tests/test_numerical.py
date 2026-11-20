"""Optimality and convergence gates for the two repaired forecasters."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from scipy import sparse
from sklearn.linear_model import Lasso
from src.module.numerical import fit_lasso_grid, fit_arima_converged


class NumericalTests(unittest.TestCase):
    def test_gram_lasso_solves_original_unscaled_objective(self):
        rng = np.random.default_rng(25)
        x = rng.normal(size=(500, 6))
        x[:, 0] *= 365
        y = x @ np.array([.02, .3, 0., -.2, 0., .1]) + rng.normal(size=500) * .1
        result = fit_lasso_grid(sparse.csr_matrix(x), y, (.001,))[0]
        reference = Lasso(alpha=.001, tol=1e-11, max_iter=100000).fit(x, y)
        np.testing.assert_allclose(result.predict(x), reference.predict(x), atol=1e-7)
        self.assertLess(result.kkt_residual_, 1e-8)

    def test_arima_scaling_is_reversed_in_forecasts(self):
        rng = np.random.default_rng(7)
        history = 100 + rng.normal(size=364).cumsum()
        prediction, audit = fit_arima_converged(history, (1, 1, 0))
        transformed, other = fit_arima_converged(history * 10 + 500, (1, 1, 0))
        np.testing.assert_allclose(transformed, prediction * 10 + 500, atol=.001)
        self.assertTrue(audit["converged"] and other["converged"])
        self.assertLessEqual(audit["score_per_observation"], 1e-4)

    def test_constant_series_has_exact_limit_prediction(self):
        p, audit = fit_arima_converged(np.full(364, 5.), (2, 1, 2))
        np.testing.assert_array_equal(p, np.full(28, 5.))
        self.assertEqual(audit["status"], "constant_series_exact")

    def test_unconverged_optimizer_is_never_accepted(self):
        class Unconverged:
            def __init__(self, *args, **kwargs):
                pass
            def initialize_approximate_diffuse(self):
                pass
            def fit(self, **kwargs):
                return SimpleNamespace(params=np.zeros(2), mle_retvals={"converged": False})
            def untransform_params(self, params):
                return params
            def score(self, params, **kwargs):
                return np.zeros_like(params)
        with patch("src.module.numerical.ARIMA", Unconverged):
            with self.assertRaisesRegex(RuntimeError, "convergence gates"):
                fit_arima_converged(np.arange(364.), (1, 1, 0))


if __name__ == "__main__":
    unittest.main()
