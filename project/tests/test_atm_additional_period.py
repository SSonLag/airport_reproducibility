"""Synthetic tests; do not infer any real new-period forecasts or fit models."""
import importlib.util,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('additional',ROOT/'scripts/run_atm_additional_period.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

class AdditionalTests(unittest.TestCase):
 def panel(self):
  dates=pd.date_range('2016-01-01','2026-03-31');nodes=np.array(['total','region','state','A','B']);levels=np.array(['europe','region','state','airport','airport'])
  s=np.array([[1,1],[1,1],[1,1],[1,0],[0,1]],float);bottom=np.array([3,4]);old=np.tile([10.,10.,10.,4.,6.],(len(dates),1))
  rows=[]
  for date in pd.date_range('2026-01-01','2026-09-30'):
   for node,val in [('A',4.),('B',6.)]:rows.append(dict(FLT_DATE=str(date.date()),APT_ICAO=node,FLT_TOT_1=val,FLT_DEP_1=val/2,FLT_ARR_1=val/2,STATE_NAME='State'))
  return old,dates,nodes,levels,s,bottom,pd.DataFrame(rows)
 def test_grid_and_frozen_history(self):
  old,dates,nodes,levels,s,bottom,d=self.panel()
  full,t,ids,audit=a.merge_panel(old,dates,nodes,levels,s,bottom,d,'2026-04-01','2026-09-30')
  np.testing.assert_array_equal(full[:len(old)],old)
  self.assertEqual(len(ids),22);self.assertEqual(str(t[ids[0]].date()),'2026-04-06')
  self.assertEqual(str(t[ids[-1]+27].date()),'2026-09-27');self.assertEqual(audit['new_raw_days'],183)
 def test_revised_overlap_rejected(self):
  old,dates,nodes,levels,s,bottom,d=self.panel();d.loc[0,['FLT_TOT_1','FLT_DEP_1']]+=1
  with self.assertRaisesRegex(ValueError,'historical overlap'):a.merge_panel(old,dates,nodes,levels,s,bottom,d,'2026-04-01','2026-09-30')
 def test_missing_duplicate_and_negative_rejected(self):
  old,dates,nodes,levels,s,bottom,d=self.panel()
  for bad in [d.iloc[:-1],pd.concat([d,d.iloc[:1]]),d.assign(FLT_TOT_1=-1)]:
   with self.subTest():
    with self.assertRaises(ValueError):a.merge_panel(old,dates,nodes,levels,s,bottom,bad,'2026-04-01','2026-09-30')
 def test_synthetic_workflow_without_fit_or_checkpoint_deletion(self):
  old,dates,nodes,levels,s,bottom,frame=self.panel()
  values,newdates,ids,_=a.merge_panel(old,dates,nodes,levels,s,bottom,frame,'2026-04-01','2026-09-30')
  from src.seed_results import save_bundle
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);source=root/'source';source.mkdir();analysis=root/'analysis';out=root/'result'
   (source/'KEEP.pt').write_bytes(b'original weights must remain')
   oldids=np.array([2000,2007]);oldy=np.stack([old[i:i+28] for i in oldids])
   for m in a.MODELS:
    (source/'test'/m).mkdir(parents=True);np.savez(source/'test'/m/'forecasts.npz',ids=oldids,actual=oldy)
    for k in ['2','4']:
     ix=np.flatnonzero(np.isin(levels,a.STRUCTURES[k]));dest=analysis/m/a.FOLDERS[k];dest.mkdir(parents=True)
     np.savez(dest/'forecasts.npz',ids=oldids,node_indices=ix,**{'MinT-S':oldy[:,:,ix]+1})
   args=SimpleNamespace(output=out,source=source,analysis=analysis,legacy_root=root,device='cpu',dry_run=False,start='2026-04-01',end='2026-09-30')
   ev=a.Evaluation(args)
   def prepare():
    ev.values=values;ev.dates=newdates;ev.ids=ids;ev.nodes=nodes;ev.levels=levels;ev.s=s;ev.bottom=bottom
    ev.protocol={'settings':{'seeds':[2021,2022,2023]},'grid':{m:[{}] for m in a.MODELS}}
    ev.candidates={m:0 for m in a.MODELS};ev.fits={(m,l):{} for m in a.MODELS for l in ['europe','state','region','airport']};ev.matrices={}
    for m in a.MODELS:
     for k,include in a.STRUCTURES.items():
      ix=np.flatnonzero(np.isin(levels,include));ss=s[ix];selector=np.eye(len(ix))[np.flatnonzero(levels[ix]=='airport')]
      ev.matrices[(m,k)]=(ix,ss@selector)
    return {'synthetic':True,'device':'cpu'}
   ev.prepare=prepare
   class FakeWorker:
    def predict_level(self,m,candidate,v,ids,folder,fit,seed_cache,seed_nodes,seed_levels):
     yy=np.stack([v[i:i+28] for i in ids]);pp=np.stack([yy+x for x in [.1,.2,.3]])
     return save_bundle(seed_cache,ids,[2021,2022,2023],pp,yy,seed_nodes,seed_levels)
   with patch.object(a,'Experiment',FakeWorker):ev.run()
   self.assertEqual(json.loads((out/'completion.json').read_text())['status'],'complete')
   self.assertEqual((source/'KEEP.pt').read_bytes(),b'original weights must remain')
   levelsdf=pd.read_csv(out/'level_metrics.csv');self.assertEqual(len(levelsdf),240)
   self.assertEqual(len(pd.read_csv(out/'airport_persistence.csv')),4)
   with patch.object(a,'Experiment',side_effect=AssertionError('completed run must skip')):ev.run()

if __name__=='__main__':unittest.main()
