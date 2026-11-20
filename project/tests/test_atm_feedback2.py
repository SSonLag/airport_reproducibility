"""Synthetic verification only; no research forecast or fitted model executed."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('feedback2',ROOT/'scripts/run_atm_feedback2.py')
f=importlib.util.module_from_spec(spec); spec.loader.exec_module(f)

class FeedbackTests(unittest.TestCase):
    def test_cancellation_identity(self):
        y=np.array([[[10.,4.,6.]]]); p2=np.array([[[12.,7.,5.]]]); p4=np.array([[[9.,6.,3.]]])
        a2,t2,c2=f.cancellation(y,p2,[1,2],[0]); a4,t4,c4=f.cancellation(y,p4,[1,2],[0])
        self.assertAlmostEqual((t2-t4)-(a2-a4),c4-c2)
        self.assertGreaterEqual(c2,0); self.assertGreaterEqual(c4,0)
    def test_nested_random_group_counts(self):
        # total; two regions; three states; five airports
        s=np.array([[1,1,1,1,1],[1,1,1,0,0],[0,0,0,1,1],
                    [1,1,0,0,0],[0,0,1,0,0],[0,0,0,1,1],*np.eye(5)])
        bottom=np.arange(6,11); r,perm=f.random_summing(s,bottom,42)
        self.assertTrue(np.array_equal(r[bottom],np.eye(5)))
        self.assertTrue(np.array_equal(r[:6].sum(1),s[:6].sum(1)))
        self.assertTrue(np.array_equal(r[1],r[3]+r[4])); self.assertTrue(np.array_equal(r[2],r[5]))
        self.assertTrue(np.array_equal(r,f.random_summing(s,bottom,42)[0]))
    def test_joint_bootstrap_reproducible_and_simultaneous(self):
        rng=np.random.default_rng(9); gains=rng.normal(size=(11,40)); den=np.arange(40)+50.
        p,l,h=f.joint_intervals(gains,den,8,400,1)
        p2,l2,h2=f.joint_intervals(gains,den,8,400,1)
        np.testing.assert_array_equal(l,l2); np.testing.assert_array_equal(h,h2)
        np.testing.assert_allclose(p,100*gains.sum(1)/den.sum())
        np.testing.assert_allclose(p-l,h-p)
        np.testing.assert_allclose(h-p,np.repeat((h-p)[0],11))
    def test_lead_band_matrices_and_all_lead_metrics(self):
        w=f.Followup.__new__(f.Followup)
        w.levels=np.array(['europe','airport','airport'])
        s=np.array([[1.,1.],[1.,0.],[0.,1.]])
        rng=np.random.default_rng(4); cy=np.ones((10,28,3))*10
        cp=cy+rng.normal(size=cy.shape); base=cy.copy(); base[:,:,0]=30
        with tempfile.TemporaryDirectory() as temp:
            rows,audits=w.metrics('linear','weekly-bands',cy,cp,{'actual':cy},base,s,Path(temp))
            self.assertEqual(len(rows),40); self.assertEqual(len(audits),16)
            self.assertEqual(len([r for r in rows if r['lead']=='all']),8)
            self.assertTrue(all(a['error_rows']==70 for a in audits))
            self.assertTrue(all(a['projection_error']<1e-6 for a in audits))
    def test_random_runs_all_five_models_and_prints_progress(self):
        from unittest.mock import Mock
        from contextlib import redirect_stdout
        import io
        runner=f.Followup.__new__(f.Followup)
        runner.levels=np.array(['europe','region','state','airport','airport'])
        runner.nodes=np.array(['total','region','state','a','b'])
        runner.bottom=np.array([3,4]); runner.s=np.array([[1,1],[1,1],[1,1],[1,0],[0,1]],float)
        runner.dates=pd.date_range('2021-01-01',periods=50)
        values=np.tile([10.,10.,10.,4.,6.],(50,1))
        runner.raw=Mock(return_value=values)
        actual=np.tile(values[0],(1,28,1)); ids=np.array([1])
        runner.calibration=Mock(return_value=(ids,actual,actual,0))
        runner.base=Mock(return_value={'ids':ids,'actual':actual,'base__Unreconciled':actual})
        runner.forecast=Mock(side_effect=lambda m,v,ids,*args,**kwargs:np.stack([v[i:i+28] for i in ids]))
        def metrics(m,tag,*args):
            return ([dict(model=m,condition=tag,structure=k,level=level,wape_pct=1.)
                     for k in f.STRUCTURES for level in ['airport','europe']],[])
        runner.metrics=Mock(side_effect=metrics)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/'random'; out.mkdir()
            runner.a=SimpleNamespace(repetitions=1,seed=42,device='cuda',output=root,analysis=root)
            pd.DataFrame([dict(model=m,structure=f.SAVED[k],method='MinT-S',lead='all',level=l,wape_pct=2.)
                          for m in f.RANDOM_MODELS for k in f.STRUCTURES for l in ['airport','europe']]
                        ).to_csv(root/'level_metrics.csv',index=False)
            stdout=io.StringIO()
            with redirect_stdout(stdout): runner.randomized(out)
            self.assertEqual(runner.forecast.call_count,10)
            self.assertEqual(set(pd.read_csv(out/'actual_vs_random.csv').model),set(f.RANDOM_MODELS))
            self.assertEqual(len(pd.read_csv(out/'actual_vs_random.csv')),40)
            self.assertIn('model 5/5: nlinear START',stdout.getvalue())
            self.assertIn('[repeat 1/1] DONE',stdout.getvalue())
            self.assertIn('ETA 00:00:00',stdout.getvalue())
            # A split run must read partial/complete caches in the original root,
            # while writing only its selected model's summary in the new stage.
            runner.a.random_models=['nlinear']
            runner.a.random_cache_from=root/'shared_original'
            runner.forecast.reset_mock()
            with redirect_stdout(io.StringIO()): runner.randomized(out)
            self.assertEqual(runner.forecast.call_count,2)
            for call in runner.forecast.call_args_list:
                self.assertTrue(call.args[3].is_relative_to(root/'shared_original/cache/random'))
            self.assertEqual(set(pd.read_csv(out/'actual_vs_random.csv').model),{'nlinear'})

        self.assertEqual(f.REPRESENTATIVES,['ets_ana_weekly','xgboost','linear'])

    def test_remaining_models_and_explicit_selection(self):
        remaining=f.selected_random_models(['remaining'])
        self.assertEqual(remaining,['sarima_auto_weekly','ridge','lasso','dlinear','olinear','timemixer'])
        self.assertEqual(set(remaining)|set(f.RANDOM_MODELS),set(f.MODELS))
        self.assertFalse(set(remaining)&set(f.RANDOM_MODELS))
        self.assertEqual(f.selected_random_models(['all']),f.MODELS)
        self.assertEqual(f.selected_random_models(['sarima_auto_weekly']),['sarima_auto_weekly'])
        for selection in [['ridge','ridge'],['seasonal_naive_364'],['remaining','ridge']]:
            with self.assertRaises(ValueError): f.selected_random_models(selection)

    def test_sarima_numeric_cache_does_not_require_seed_bundle(self):
        from unittest.mock import Mock
        runner=f.Followup.__new__(f.Followup)
        runner.a=SimpleNamespace(allow_refit=True)
        runner.dates=pd.date_range('2021-01-01',periods=50)
        runner.sources={}
        worker=Mock(); worker.fit_level.return_value={'fit_end':'2021-12-31'}
        prediction=np.ones((1,28,2)); worker.predict_level.return_value=prediction
        runner.worker=Mock(return_value=(worker,{},None,0))
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'state'; (folder/'weights').mkdir(parents=True)
            first=runner.forecast('sarima_auto_weekly',np.ones((50,2)),np.array([1]),folder,node_indices=[0,1])
            np.testing.assert_array_equal(first,prediction)
            self.assertNotIn('seed_cache',worker.predict_level.call_args.kwargs)
            self.assertFalse((folder/'weights').exists())
            runner.worker=Mock(side_effect=AssertionError('Completed statistical cache must not fit or require seeds'))
            second=runner.forecast('sarima_auto_weekly',np.ones((50,2)),np.array([1]),folder,node_indices=[0,1])
            np.testing.assert_array_equal(second,prediction)

    def test_requires_explicit_random_repetitions(self):
        a=f.parser().parse_args(['--stage','random','--dry-run'])
        self.assertIsNone(a.repetitions)

if __name__=='__main__': unittest.main()
