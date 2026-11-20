"""TD tests use synthetic histories/predictions only; no estimator is fitted."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('td',ROOT/'scripts/run_atm_top_down.py')
td=importlib.util.module_from_spec(spec);spec.loader.exec_module(td)


class TopDownTests(unittest.TestCase):
    def test_future_observations_do_not_affect_shares(self):
        dates=pd.date_range('2016-01-01','2023-12-31')
        values=np.tile([3.,7.],(len(dates),1))
        shares,_=td.proportions(values,dates)
        values[dates.year>=2022]=[999999.,0.]
        altered,_=td.proportions(values,dates)
        self.assertTrue(np.allclose(shares,[.3,.7]))
        self.assertTrue(np.array_equal(shares,altered))

    def test_europe_preserved_and_airports_sum(self):
        europe=np.arange(56,dtype=float).reshape(2,28)
        pred=td.top_down(europe,[.2,.3,.5])
        self.assertTrue(np.array_equal(pred[:,:,0],europe))
        self.assertTrue(np.allclose(pred[:,:,1:].sum(-1),europe))
        seed_europe=np.stack([europe-1,europe+1])
        self.assertTrue(np.allclose(td.top_down(seed_europe,[.2,.3,.5]).mean(0),pred))

    def test_invalid_shares_rejected(self):
        for shares in [[.2,.2],[-.1,1.1],[np.nan,1.]]:
            with self.assertRaises(ValueError):td.top_down(np.ones((1,28)),shares)

    def test_saved_forecast_workflow_and_seed_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'source';out=root/'td';src.mkdir()
            dates=pd.date_range('2016-01-01','2023-03-01')
            s=np.array([[1.,1.],[1.,0.],[0.,1.]])
            nodes=np.array(['Europe','A','B']);levels=np.array(['europe','airport','airport'])
            values=np.tile([10.,3.,7.],(len(dates),1))
            panel=root/'raw.npz'
            np.savez(panel,values=values,dates=dates.to_numpy(),summing_matrix=s,nodes=nodes,
                     levels=levels,bottom_indices=[1,2])
            np.savez(src/'hierarchy.npz',dates=dates.to_numpy(),summing_matrix=s,nodes=nodes,
                     levels=levels,bottom_indices=[1,2])
            digest=hashlib.sha256(values.tobytes()+dates.values.tobytes()+s.tobytes()+nodes.tobytes()+levels.tobytes()).hexdigest()
            (src/'protocol.json').write_text(json.dumps({'data_sha256':digest}))
            (src/'completion.json').write_text('{"status":"complete"}')
            for name in ['test/ridge','selection/ridge','base/ridge/candidate_0']:
                (src/name).mkdir(parents=True)
            (src/'selection/ridge/selection.json').write_text('{"candidate_index":0}')
            ids=dates.get_indexer(pd.to_datetime(['2023-01-02','2023-01-09']))
            y=np.stack([values[i:i+28] for i in ids])
            base=np.tile([20.,1.,2.],(2,28,1))
            np.savez(src/'test/ridge/forecasts.npz',ids=ids,actual=y,base__Unreconciled=base)
            seeds=np.stack([base.copy(),base.copy()]);seeds[0,:,:,0]=18;seeds[1,:,:,0]=22
            np.savez(src/'base/ridge/candidate_0/test_by_seed.npz',ids=ids,nodes=nodes,
                     seeds=[2021,2022],prediction_by_seed=seeds)
            before={str(p):td.sha(p) for p in src.rglob('*') if p.is_file()}
            args=td.parse_args(['--source-dir',str(src),'--output-dir',str(out),
                               '--data-panel',str(panel),'--models','ridge'])
            td.execute(args)
            result=pd.read_csv(out/'summary.csv').iloc[0]
            self.assertAlmostEqual(result.airport_td_wape_pct,100.)
            self.assertEqual(result.europe_td_wape_pct,result.europe_base_wape_pct)
            with np.load(out/'ridge/forecasts.npz') as z:
                self.assertTrue(np.allclose(z['TD'][0,0],[20.,6.,14.]))
            seeds=pd.read_csv(out/'seed_test_metrics.csv')
            self.assertEqual(set(seeds.seed),{'2021','2022','ensemble'})
            self.assertTrue((seeds.method=='TD').all())
            self.assertEqual(before,{p:td.sha(Path(p)) for p in before})
            self.assertEqual(json.loads((out/'verification.json').read_text())['status'],'passed')


if __name__=='__main__':unittest.main()
