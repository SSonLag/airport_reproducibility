"""Synthetic checks only; no real forecaster fitted or experiment executed."""
import importlib.util,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,Mock
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('calgen',ROOT/'scripts/run_atm_calibration_generalization.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)

class GeneralizationTests(unittest.TestCase):
 def test_model_sets_and_opt_in(self):
  a=c.parse(['--models','all','--dry-run']);self.assertEqual(len(a.models),11);self.assertFalse(a.reconstruct_missing)
  self.assertEqual(set(c.parse(['--models','available']).models),set(c.CACHED+c.RETAINED))
  self.assertEqual(len(c.MISSING),6);self.assertEqual(len(c.parse(['--models','remaining']).models),8)
 def test_compact_statistical_replays_parameters_and_state(self):
  from statsmodels.tsa.statespace.sarimax import SARIMAX
  from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
  y=np.arange(70.)*.1+np.sin(np.arange(70.)*2*np.pi/7)
  for name,model,params in [('sarima_auto_weekly',SARIMAX(y,order=(1,0,0),trend='n'),np.array([.3,1.])),
                            ('ets_ana_weekly',ExponentialSmoothing(y,seasonal=7,initialization_method='estimated'),None)]:
   result=model.filter(model.start_params if params is None else params)
   with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/'params.json';record=c.compact_statistical(result,path,name,{'offset':0.,'scale':1.})
    replay=c.restore_statistical(json.loads(path.read_text()),y)
    np.testing.assert_allclose(result.forecast(28),replay.forecast(28),atol=1e-9,rtol=1e-9)
    np.testing.assert_allclose(result.append([.1,.2],refit=False).forecast(28),replay.append([.1,.2],refit=False).forecast(28),atol=1e-9,rtol=1e-9)
    self.assertLess(path.stat().st_size,10000)
 def test_no_implicit_reconstruction(self):
  g=c.Generalization.__new__(c.Generalization)
  with tempfile.TemporaryDirectory() as tmp:
   g.a=SimpleNamespace(models=['sarima_auto_weekly'],dry_run=False,reconstruct_missing=False,cache_dir=Path(tmp),output=Path(tmp)/'out')
   g.forecasts=Mock(side_effect=AssertionError('May not reconstruct implicitly'))
   with self.assertRaisesRegex(RuntimeError,'explicit --reconstruct-missing'):g.run()
   g.forecasts.assert_not_called();self.assertFalse(g.a.output.exists())
 def test_predeclared_prediction_gate(self):
  self.assertTrue(c.same_predictions(np.ones(10),np.ones(10))['passed'])
  self.assertFalse(c.same_predictions(np.ones(10)+.1,np.ones(10))['passed'])
 def test_olinear_keeps_original_replay_batch_groups_and_reuses_partitions(self):
  from src.seed_results import save_bundle
  dense=np.arange(364,694);weekly=dense[::7];testids=900+7*np.arange(166)
  values=np.ones((2200,1));nodes=np.array(['total']);levels=np.array(['europe'])
  class Worker:
   a=SimpleNamespace(seeds=[2021,2022,2023])
   def __init__(self):self.groups=[];self.model_names=[]
   def predict_level(self,name,candidate,v,ids,weights,fit,seed_cache,seed_nodes,seed_levels):
    self.groups.append(ids.copy());self.model_names.append(name);yy=c.actuals(v,ids)
    # Model numerical path depends on batch membership, reproducing the regression.
    pp=np.stack([yy+len(ids)*.001+d for d in [-.01,0,.01]])
    return save_bundle(seed_cache,ids,self.a.seeds,pp,yy,seed_nodes,seed_levels)
  w=Worker()
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp)
   pred=c.predict_neural_partitioned(w,{},values,dense,testids,weekly,folder,{},folder,nodes,levels)
   self.assertEqual([len(g) for g in w.groups],[48,282,166])
   np.testing.assert_allclose(pred[weekly-dense[0]],1.048)
   np.testing.assert_allclose(pred[len(dense):],1.166)
   w.groups=[]
   again=c.predict_neural_partitioned(w,{},values,dense,testids,weekly,folder,{},folder,nodes,levels)
   np.testing.assert_array_equal(pred,again);self.assertEqual(w.groups,[])
   other=folder/'timemixer';other.mkdir();wm=Worker()
   c.predict_neural_partitioned(wm,{},values,dense,testids,weekly,folder,{},other,nodes,levels,model='timemixer')
   self.assertEqual(wm.model_names,['timemixer']*3)
 def test_compatible_resume_preserves_cached_weights_and_rejects_setting_changes(self):
  old=dict(code_sha256=c.COMPATIBLE_PREVIOUS_SHA,seeds=[2021,2022,2023],device='cuda')
  new={**old,'code_sha256':'corrected-code'}
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp);c.dump(folder/'protocol.json',old);(folder/'seed_2021.pt').write_bytes(b'keep')
   c.resume_protocol(folder/'protocol.json',new)
   self.assertEqual((folder/'seed_2021.pt').read_bytes(),b'keep')
   self.assertTrue((folder/'protocol_before_batching_fix.json').exists())
   with self.assertRaises(ValueError):c.resume_protocol(folder/'protocol.json',{**new,'device':'cpu'})
 def test_olinear_old_cache_archived_without_deletion(self):
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp)/'olinear/europe';folder.mkdir(parents=True)
   old=dict(code_sha256=c.COMPATIBLE_PREVIOUS_SHA,device='cuda')
   new={**old,'code_sha256':'fixed','inference_partition':c.OLINEAR_PARTITION}
   c.dump(folder/'protocol.json',old);(folder/'forecasts.npz').write_bytes(b'old cached predictions')
   (folder/'final_weights').mkdir();(folder/'final_weights/seed_2021.pt').write_bytes(b'keep trained TimeMixer weights')
   c.resume_protocol(folder/'protocol.json',new,partition=True)
   archive=folder.parent/'legacy_combined_batches/europe'
   self.assertEqual((archive/'forecasts.npz').read_bytes(),b'old cached predictions')
   self.assertFalse((folder/'forecasts.npz').exists());self.assertTrue((folder/'batching_migration.json').exists())
   self.assertEqual((folder/'final_weights/seed_2021.pt').read_bytes(),b'keep trained TimeMixer weights')
 def test_code_only_cache_compatibility_keeps_historical_hashes(self):
  with tempfile.TemporaryDirectory() as tmp:
   path=Path(tmp)/'protocol.json';old=dict(code_sha256=c.PREVIOUS_OLINEAR_FIX_SHA,device='cuda')
   c.dump(path,old);before=path.read_bytes()
   c.resume_protocol(path,{**old,'code_sha256':'fixed'},preserve_compatible=True)
   self.assertEqual(path.read_bytes(),before)
 def test_timemixer_previous_version_migrates_without_invalidating_fixed_olinear(self):
  old=dict(code_sha256=c.PREVIOUS_OLINEAR_FIX_SHA,device='cuda')
  new={**old,'code_sha256':'timemixer-batch-fix','inference_partition':c.OLINEAR_PARTITION}
  self.assertTrue(c.compatible_previous(old,new,partition=True))
  olinear={**old,'inference_partition':c.OLINEAR_PARTITION}
  self.assertTrue(c.compatible_previous(olinear,{**olinear,'code_sha256':'timemixer-batch-fix'},partition=True))
  self.assertFalse(c.compatible_previous(old,{**new,'device':'cpu'},partition=True))
 def test_recorded_epoch_replay_keeps_final_weights(self):
  import torch
  worker=SimpleNamespace(a=SimpleNamespace(train_stride=7,seeds=[2021],batch_size=2),dates=pd.date_range('2016-01-01',periods=5),device='cpu')
  worker.builder=lambda *args:torch.nn.Linear(3,28)
  worker.neural_forward=lambda net,ar,ids:net(torch.as_tensor(ar['X'][ids]))
  ar={'X':np.ones((2,3),dtype='float32'),'Y':np.ones((2,28),dtype='float32')}
  with tempfile.TemporaryDirectory() as tmp:
   original=Path(tmp)/'original';folder=Path(tmp)/'reconstructed';original.mkdir();folder.mkdir()
   c.dump(original/'fit.json',dict(mean=[0.],scale=[1.]))
   c.dump(original/'seed_2021.json',dict(selected_epoch=1))
   with patch.object(c,'scaler',return_value=(np.array([0.]),np.array([1.]))),patch.object(c,'training_ids',return_value=np.array([0,1])),patch.object(c,'arrays',return_value=ar):
    c.train_fixed_epochs(worker,'nlinear',{},np.ones((5,1)),folder,original)
   self.assertTrue((folder/'seed_2021.pt').exists());self.assertEqual(json.loads((folder/'seed_2021.json').read_text())['selected_epoch'],1)

if __name__=='__main__':unittest.main()
