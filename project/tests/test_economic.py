import tempfile
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from src.economic_data import RecordedVintages
from src.economic_experiment import ridge_candidates, baseline_design, gain_interval


class EconomicTests(unittest.TestCase):
    def test_withdrawn_series_uses_prior_snapshot_not_future_replacement(self):
        rows = []
        for period, value in [("2014-Q1", 100), ("2014-Q4", 110), ("2015-Q1", 120)]:
            rows.append({"TIME_PERIOD": period, "OBS_VALUE": value, "VALID_FROM": "2015-05-15T12:00:00Z", "VALID_TO": "", "ACTION": "Replace"})
            rows.append({"TIME_PERIOD": period, "OBS_VALUE": np.nan, "VALID_FROM": "", "VALID_TO": "2015-06-01T12:00:00Z", "ACTION": "Delete"})
            rows.append({"TIME_PERIOD": period, "OBS_VALUE": 999, "VALID_FROM": "2016-05-15T12:00:00Z", "VALID_TO": "", "ACTION": "Replace"})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rtd.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            features, audit = RecordedVintages(path, "Q").features("2015-07-01")
            self.assertAlmostEqual(features[0], 20.)
            self.assertTrue(audit["prior_snapshot_after_withdrawal"])

    def test_future_revision_does_not_change_past_features(self):
        rows = [{"TIME_PERIOD": p, "OBS_VALUE": v, "VALID_FROM": "2015-05-15T12:00:00Z", "VALID_TO": "", "ACTION": "Replace"}
                for p, v in [("2014-Q1", 100), ("2014-Q4", 110), ("2015-Q1", 120)]]
        rows.append({"TIME_PERIOD": "2015-Q1", "OBS_VALUE": 999, "VALID_FROM": "2016-05-15T12:00:00Z", "VALID_TO": "", "ACTION": "Replace"})
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rtd.csv"
            pd.DataFrame(rows).to_csv(p, index=False)
            features, audit = RecordedVintages(p, "Q").features("2015-06-01")
            self.assertAlmostEqual(features[0], 20.)
            self.assertLessEqual(pd.Timestamp(audit["latest_used_event"]), pd.Timestamp(audit["cutoff"]))

    def test_design_never_uses_target_actual_values(self):
        s = {"history": np.ones((2, 364, 3)), "actual": np.zeros((2, 28, 3)),
             "target_dates": np.stack([pd.date_range("2023-01-01", periods=28).to_numpy(), pd.date_range("2023-01-08", periods=28).to_numpy()])}
        a, _ = baseline_design(s, "daily")
        s["actual"][:] = 999
        b, _ = baseline_design(s, "daily")
        self.assertEqual((a - b).nnz, 0)

    def test_closed_form_ridge_matches_reference(self):
        rng = np.random.default_rng(32)
        x = rng.normal(size=(100, 9)); y = rng.normal(size=100)
        for params, model in ridge_candidates(sparse.csr_matrix(x), y):
            ref = Ridge(alpha=params["alpha"], solver="cholesky").fit(x, y)
            np.testing.assert_allclose(model.predict(x), ref.predict(x), atol=1e-10)
            self.assertLess(model.normal_equation_score, 1e-8)

    def test_identical_predictions_have_zero_gain(self):
        y = np.ones((20, 2, 3)); p = y * 1.1
        result = gain_interval(y, p, p, 4, 100)
        self.assertEqual(result["improvement_pp"], 0.)
        self.assertEqual(result["ci95_low"], 0.)
        self.assertEqual(result["bootstrap_p_two_sided"], 1.)


if __name__ == "__main__":
    unittest.main()
