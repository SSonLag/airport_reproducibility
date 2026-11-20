"""Reuse/planning checks with fake saved arrays; no real experiment execution."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from src.atm_selected_models import SELECTED_12, REUSED_3, NEW_9

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SelectedModelsTests(unittest.TestCase):
    def test_plan_trains_only_nine_and_analyzes_twelve(self):
        runner = script('run_atm_remaining_models')
        args = runner.parse_args(['--preset','selected12','--dry-run'])
        plan = dict(runner.commands(args))
        self.assertEqual(args.models,list(NEW_9))
        self.assertEqual(len(args.models),9)
        self.assertEqual(set(plan),{'forecast','merge','analysis','verify'})
        trained = plan['forecast'][plan['forecast'].index('--models')+1:plan['forecast'].index('--output-dir')]
        self.assertEqual(trained,list(NEW_9))
        self.assertFalse(set(trained)&set(REUSED_3))
        analyzed = plan['analysis'][plan['analysis'].index('--models')+1:plan['analysis'].index('--source-dir')]
        self.assertEqual(analyzed,list(SELECTED_12))
        old = runner.parse_args(['--dry-run'])
        self.assertEqual(len(old.models),14)
        self.assertNotIn('merge',dict(runner.commands(old)))

    def fixture(self,root):
        reuse,new = root/'old',root/'new'
        for source in [reuse,new]:
            source.mkdir()
            (source/'protocol.json').write_text(json.dumps({'data_sha256':'shared',
                'settings':{'seeds':[2021,2022,2023],'epochs':100}}))
            (source/'completion.json').write_text('{"status":"complete"}')
            np.savez(source/'hierarchy.npz',nodes=np.array(['EU','A','B']))
            rows = []
            for model in SELECTED_12:
                if (model in REUSED_3)!=(source==reuse):
                    continue
                for section in ['base','selection','reconciliation','test']:
                    (source/section/model).mkdir(parents=True)
                (source/'selection'/model/'selection.json').write_text('{"candidate_index":1}')
                fit = source/'base'/model/'candidate_1'
                fit.mkdir()
                np.savez(fit/'calibration.npz',ids=np.array([1,2]))
                (fit/'calibration.json').write_text('{}')
                rec = source/'reconciliation'/model
                (rec/'complete.json').write_text(json.dumps({'fit_targets':['2022-01-01','2022-12-31'],
                    'covariance_lead':1,'common_projection_for_leads':[1,28]}))
                np.savez(rec/'projections.npz',P=np.eye(3))
                y = np.ones((2,28,3))
                preds = {f'base__{m}':y for m in ['Unreconciled','Bottom-Up','OLS','WLS','MinT-S']}
                np.savez(source/'test'/model/'forecasts.npz',ids=np.array([3,4]),actual=y,**preds)
                rows.append({'model':model,'information':'base','wape_pct':0.})
            pd.DataFrame(rows).to_csv(source/'metrics.csv',index=False)
        return reuse,new

    def test_merge_uses_original_paths_and_is_repeatable(self):
        merger = script('merge_atm_selected_forecasts')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reuse,new = self.fixture(root)
            before = {str(p):merger.sha(p) for source in [reuse,new] for p in source.rglob('*') if p.is_file()}
            out = root/'combined'
            merger.merge(reuse,new,out)
            merger.merge(reuse,new,out)
            for model in SELECTED_12:
                source = reuse if model in REUSED_3 else new
                self.assertEqual((out/'test'/model).resolve(),source/'test'/model)
            self.assertEqual(set(pd.read_csv(out/'metrics.csv').model),set(SELECTED_12))
            self.assertEqual(before,{p:merger.sha(Path(p)) for p in before})

    def test_mismatched_data_rejected_without_output(self):
        merger = script('merge_atm_selected_forecasts')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reuse,new = self.fixture(root)
            protocol = json.loads((new/'protocol.json').read_text())
            protocol['data_sha256']='different'
            (new/'protocol.json').write_text(json.dumps(protocol))
            with self.assertRaisesRegex(ValueError,'Raw panels differ'):
                merger.merge(reuse,new,root/'combined')
            self.assertFalse((root/'combined').exists())


if __name__=='__main__':
    unittest.main()
