"""No statistical fits: test numerical failure handling using injected doubles."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings
import numpy as np
import pandas as pd
from src.module.statistical_numerics import fit_weekly_sarima, SarimaConvergenceError


def candidate(aic=1., converged=True, prediction=0.):
    result = SimpleNamespace(aic=aic,params=np.array([1.]),
                             mle_retvals={'converged':converged},
                             forecast=lambda n:np.full(n,prediction))
    return SimpleNamespace(arima_res_=result,order=(1,1,0),seasonal_order=(0,1,1,7))


class SarimaNumericsTests(unittest.TestCase):
    def test_nonconverged_lower_aic_rejected_and_scaled(self):
        history = np.arange(50,dtype=float)*100+10000
        good = candidate(10.)
        def fake(y, **kw):
            self.assertAlmostEqual(y.mean(),0.)
            self.assertAlmostEqual(y.std(),1.)
            self.assertEqual(kw['maxiter'],1000)
            self.assertTrue(kw['return_valid_fits'])
            return [candidate(-100.,False),candidate(-200.,True,np.inf),good,candidate(20.)]
        result, audit = fit_weekly_sarima(history,{},fake)
        self.assertIs(result,good.arima_res_)
        self.assertEqual(audit['transform']['offset'],history.mean())
        self.assertTrue(audit['converged'])

    def test_retry_and_warning_audit(self):
        calls = []
        def fake(y, **kw):
            calls.append(kw['method'])
            if kw['method']=='lbfgs':
                warnings.warn('overflow encountered in exp',RuntimeWarning)
                return [candidate(converged=False)]
            return [candidate()]
        _,audit = fit_weekly_sarima(np.arange(30.),{},fake)
        self.assertEqual(calls,['lbfgs','powell'])
        self.assertIn('overflow',audit['attempts'][0]['warnings'][0])
        json.dumps(audit,allow_nan=False)

    def test_no_silent_fallback_and_json_safe_failure(self):
        with self.assertRaises(SarimaConvergenceError) as caught:
            fit_weekly_sarima(np.arange(30.),{},lambda *a,**k:[candidate(np.inf,False)])
        self.assertEqual(len(caught.exception.diagnostics['attempts']),2)
        json.dumps(caught.exception.diagnostics,allow_nan=False)

    def test_invalid_history_rejected_before_fit(self):
        def forbidden(*args,**kwargs):
            self.fail('Fit must not be called')
        with self.assertRaises(ValueError):
            fit_weekly_sarima(np.full(30,np.nan),{},forbidden)

    def test_prediction_inverse_units_and_only_observed_updates(self):
        from src.prospective_experiment import Experiment
        ex = Experiment.__new__(Experiment)
        ex.dates = pd.date_range('2016-01-01',periods=50)
        values = (100+2*np.arange(50,dtype=float))[:,None]
        appended = []
        class Frozen:
            def append(self, y, refit):
                self.assert_false = refit
                if refit:
                    raise AssertionError('Must not refit')
                appended.append(np.asarray(y).copy())
                return self
            def forecast(self,n):
                return np.ones(n)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/'node_0.json').write_text(json.dumps({'transform':{'offset':100.,'scale':2.}}))
            with patch('src.prospective_experiment.joblib.load',return_value=Frozen()):
                pred = ex.predict_level('sarima_auto_weekly',{},values,np.array([12,14]),folder,
                                        {'fit_end':'2016-01-10'})
        self.assertTrue(np.array_equal(appended[0],[10.,11.]))
        self.assertTrue(np.array_equal(appended[1],[12.,13.]))
        self.assertTrue(np.array_equal(pred,np.full((2,28,1),102.)))


if __name__=='__main__':
    unittest.main()
