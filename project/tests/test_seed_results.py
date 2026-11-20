import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.seed_results import save_bundle,validate_bundle,reconciliation_metrics
from src.checkpoint_storage import retire_model_blobs


class SeedResultTests(unittest.TestCase):
    def bundle(self,root):
        y=np.full((1,28,1),2.)
        predictions=np.stack([np.zeros_like(y),np.full_like(y,3.)])
        path=root/'seed.npz'
        save_bundle(path,[400],[2021,2022],predictions,y,['A'],['airport'])
        return path

    def test_individual_wape_mean_differs_from_ensemble_wape(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=self.bundle(Path(tmp))
            validate_bundle(p,[400],[2021,2022])
            summary=pd.read_csv(p.with_suffix('.summary.csv'))
            row=summary[summary.lead=='all'].iloc[0]
            self.assertAlmostEqual(row.seed_wape_mean_pct,75.)
            self.assertAlmostEqual(row.ensemble_wape_pct,25.)
            self.assertAlmostEqual(row.seed_wape_std_pp,np.std([100.,50.],ddof=1))

    def test_seeded_retirement_requires_individual_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp);folder=r/'models';folder.mkdir()
            model=folder/'seed_2021.pt';model.write_bytes(b'model')
            mean=r/'mean.npz';np.savez(mean,ids=[400],prediction=np.full((1,28,1),1.5))
            with self.assertRaises(ValueError):
                retire_model_blobs(folder,mean,[400],expected_seeds=[2021,2022])
            self.assertTrue(model.exists())
            bundle=self.bundle(r)
            self.assertEqual(retire_model_blobs(folder,mean,[400],bundle,[2021,2022])[0],1)
            self.assertTrue(bundle.exists())

    def test_reconciliation_preserves_per_seed_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp);bundle=self.bundle(r)
            ps={f'base__{m}':np.eye(1) for m in ['Bottom-Up','OLS','WLS','MinT-S']}
            reconciliation_metrics(bundle,ps,r)
            rows=pd.read_csv(r/'seed_test_metrics.csv')
            self.assertEqual(set(rows.seed),{'2021','2022','ensemble'})
            self.assertEqual(len(rows),5*5*3)

    def test_predict_level_saves_each_seed_before_returning_mean(self):
        from src.prospective_experiment import Experiment
        ex=Experiment.__new__(Experiment)
        ex.a=SimpleNamespace(seeds=[2021,2022,2023])
        ex.dates=pd.date_range('2016-01-01',periods=500)
        ex.factory=object()
        matrix=SimpleNamespace(build_classical_design=lambda *a,**k:np.zeros((1,1)))
        models=[SimpleNamespace(predict=lambda x,v=v:np.full((1,28),v)) for v in [0.,2.,4.]]
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp);p=r/'seeds.npz'
            with patch('src.prospective_experiment.legacy',return_value=SimpleNamespace(MATRIX=matrix)),patch(
                'src.prospective_experiment.joblib.load',side_effect=models):
                pred=ex.predict_level('ridge',{},np.full((500,1),2.),np.array([400]),r,
                    {'fit_end':'2016-12-31','mean':[0.],'scale':[1.]},
                    seed_cache=p,seed_nodes=np.array(['A']),seed_levels=np.array(['airport']))
            with np.load(p) as z:
                self.assertEqual(z['prediction_by_seed'].shape,(3,1,28,1))
                self.assertTrue(np.array_equal(z['seeds'],ex.a.seeds))
            self.assertTrue(np.array_equal(pred,np.full((1,28,1),2.)))

    def test_missing_historical_coverage_is_explicit(self):
        from src.prospective_experiment import Experiment
        ex=Experiment.__new__(Experiment)
        ex.a=SimpleNamespace(seeds=[2021,2022,2023])
        with tempfile.TemporaryDirectory() as tmp:
            ex.out=Path(tmp)
            parent=ex.out/'base/timemixer/candidate_0';parent.mkdir(parents=True)
            ex.summarize_seed_split('timemixer',0,'oof',np.array([400,407]))
            import json
            coverage=json.loads((parent/'oof_seed_coverage.json').read_text())
            self.assertEqual(coverage['saved_origins'],0)
            self.assertFalse(coverage['complete'])
            with self.assertRaises(RuntimeError):
                ex.summarize_seed_split('timemixer',0,'test',np.array([400,407]))

    def test_base_combines_levels_and_retires_only_after_seed_save(self):
        from src.prospective_experiment import Experiment
        ex=Experiment.__new__(Experiment)
        ex.a=SimpleNamespace(seeds=[2021,2022,2023],refit_months=1)
        ex.dates=pd.date_range('2016-01-01',periods=2400)
        ex.values=np.full((2400,4),2.)
        ex.nodes=np.array(['EU','R','S','A'])
        ex.levels=np.array(['europe','region','state','airport'])
        ex.grids={'ridge':[{'params':{}}]}
        ex.ids=lambda split:np.array([1831,1838])
        def fit(name,candidate,values,end,folder):
            folder.mkdir(parents=True,exist_ok=True)
            for seed in ex.a.seeds:(folder/f'seed_{seed}.joblib').write_bytes(b'fake')
            return {}
        def predict(name,candidate,values,ids,folder,record,seed_cache,seed_nodes,seed_levels):
            y=np.stack([values[i:i+28] for i in ids])
            return save_bundle(seed_cache,ids,ex.a.seeds,np.stack([y-1,y,y+1]),y,seed_nodes,seed_levels)
        ex.fit_level=fit;ex.predict_level=predict
        with tempfile.TemporaryDirectory() as tmp:
            ex.out=Path(tmp)
            first=ex.base('ridge',0,'selection')
            second=ex.base('ridge',0,'selection')
            self.assertTrue(np.array_equal(first,second))
            path=ex.out/'base/ridge/candidate_0/selection_by_seed.npz'
            validate_bundle(path,[1831,1838],ex.a.seeds)
            with np.load(path) as z:self.assertEqual(z['prediction_by_seed'].shape,(3,2,28,4))
            self.assertEqual(len(list((ex.out/'models').rglob('*.joblib'))),0)


if __name__=='__main__':unittest.main()
