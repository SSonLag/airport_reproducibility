#!/usr/bin/env python3
"""Negative-output impact diagnostics only; never replace forecasts or refit models."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'outputs/prospective_atm_selected_12_combined'
ANALYSIS=ROOT/'outputs/atm_structure_events_selected_12_v2'
OUT=ROOT/'outputs/atm_negative_impact_20261112'
MODELS=['ets_ana_weekly','sarima_auto_weekly','ridge','lasso','xgboost','lstm','linear','nlinear','dlinear','olinear','timemixer']
STRUCTURES={'2':'2_airport_europe','3-state':'3_airport_state_europe','3-region':'3_airport_region_europe','4':'4_full'}
METHODS=['Unreconciled','Bottom-Up','OLS','WLS','MinT-S']

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''): h.update(b)
 return h.hexdigest()

class Analysis:
 def __init__(self): self.hashes={}; self.checks=[]
 def load(self,path):
  self.hashes[str(path.resolve())]=sha(path)
  with np.load(path) as z:return {k:z[k].copy() for k in z.files}
 def check(self,name,a,b,atol=1e-7):
  if not np.allclose(a,b,atol=atol,rtol=1e-9):raise ValueError(name)
  self.checks.append(name)
 def run(self):
  if OUT.exists():raise FileExistsError(f'Output already exists: {OUT}')
  h=self.load(SOURCE/'hierarchy.npz'); levels=h['levels']; nodes=h['nodes']; s=h['summing_matrix']; rows=[]; node_rows=[]; coherence=[]; impacts=[]
  reference=ROOT/'outputs/atm_feedback2_20261111/postprocess/negative_diagnostics.csv'
  self.hashes[str(reference.resolve())]=sha(reference); previous=pd.read_csv(reference)
  for model in MODELS:
   print('Negative impact:',model,flush=True)
   z=self.load(SOURCE/'test'/model/'forecasts.npz'); y=z['actual']
   for structure,path in STRUCTURES.items():
    f=self.load(ANALYSIS/model/path/'forecasts.npz'); ix=f['node_indices']; self.check('ids:'+model+structure,f['ids'],z['ids'])
    ss=s[ix]; bi=np.flatnonzero(levels[ix]=='airport'); total=np.flatnonzero(levels[ix]=='europe'); yy=y[:,:,ix]
    for method in METHODS:
     p=f[method]; clipped=np.maximum(p,0)
     # Separate diagnostic: constrain airport counts, then rebuild all aggregates.
     rebuilt=clipped[:,:,bi]@ss.T
     tags=dict(model=model,structure=structure,method=method)
     for variant,q in [('original',p),('nodewise_zero',clipped),('bottom_zero_then_sum',rebuilt)]:
      residual=q-q[:,:,bi]@ss.T
      coherence.append(dict(**tags,variant=variant,max_abs_coherence=float(np.abs(residual).max()),
       mean_abs_coherence=float(np.abs(residual).mean()),negative_count=int((q<0).sum())))
     if method!='Unreconciled':self.check('original coherence:'+str(tags),p,p[:,:,bi]@ss.T,atol=1e-5)
     self.check('rebuilt coherence:'+str(tags),rebuilt,rebuilt[:,:,bi]@ss.T,atol=1e-5)
     for level in dict.fromkeys(levels[ix]):
      li=np.flatnonzero(levels[ix]==level); a=yy[:,:,li]; pred=p[:,:,li]; mask=pred<0; den=a.sum(); err=np.abs(pred-a); mass=-pred[mask].sum(); count=int(mask.sum())
      old=previous[(previous.model==model)&(previous.structure==structure)&(previous.method==method)&(previous.level==level)].iloc[0]
      self.check('old negative mass:'+str(tags)+str(level),mass,old.negative_mass)
      original=100*err.sum()/den; clipw=100*np.abs(clipped[:,:,li]-a).sum()/den
      # For nonnegative actuals, clipping gain must equal negative mass / denominator.
      self.check('analytic clipping gain:'+str(tags)+str(level),original-clipw,100*mass/den)
      negatives=-pred[mask]
      rows.append(dict(**tags,level=level,records=pred.size,negative_count=count,negative_pct=100*mask.mean(),
       affected_nodes=int(mask.any((0,1)).sum()),level_nodes=len(li),negative_mass=float(mass),
       minimum=float(pred.min()),negative_abs_magnitude_mean=float(negatives.mean()) if count else 0.,
       negative_abs_magnitude_p95=float(np.quantile(negatives,.95)) if count else 0.,
       negative_actual_mean=float(a[mask].mean()) if count else 0.,
       negative_on_zero_actual=int((mask&(a==0)).sum()),
       negative_record_abs_error=float(err[mask].sum()),total_abs_error=float(err.sum()),
       error_share_on_negative_pct=100*err[mask].sum()/err.sum(),
       removable_error_share_pct=100*mass/err.sum(),wape_original_pct=original,wape_nodewise_zero_pct=clipw,
       nodewise_zero_gain_pp=100*mass/den,
       wape_bottom_zero_then_sum_pct=100*np.abs(rebuilt[:,:,li]-a).sum()/den))
      impacts.append(dict(**tags,level=level,original_wape_pct=original,nodewise_zero_wape_pct=clipw,
       coherent_bottom_zero_wape_pct=100*np.abs(rebuilt[:,:,li]-a).sum()/den))
     for j in np.flatnonzero((p<0).any((0,1))):
      a=yy[:,:,j]; pred=p[:,:,j]; mask=pred<0; mass=-pred[mask].sum(); err=np.abs(pred-a)
      node_rows.append(dict(**tags,node=nodes[ix[j]],level=levels[ix[j]],negative_count=int(mask.sum()),
       negative_pct=100*mask.mean(),minimum=float(pred.min()),negative_mass=float(mass),
       negative_on_zero_actual=int((mask&(a==0)).sum()),negative_record_abs_error=float(err[mask].sum()),
       total_abs_error=float(err.sum()),removable_error_share_pct=100*mass/err.sum() if err.sum() else 0.,
       node_wape_gain_pp=100*mass/a.sum() if a.sum() else None))
  df=pd.DataFrame(rows); nf=pd.DataFrame(node_rows); cf=pd.DataFrame(coherence); im=pd.DataFrame(impacts)
  # Effect on hierarchy gains and A, retaining the same test forecasts.
  gainrows=[]
  for model in MODELS:
   for variant,col in [('original','original_wape_pct'),('nodewise_zero','nodewise_zero_wape_pct'),('bottom_zero_then_sum','coherent_bottom_zero_wape_pct')]:
    d=im[(im.model==model)&(im.method=='MinT-S')]; gains={}
    for level in ['airport','europe']:
     g=d[d.level==level].set_index('structure')[col]; gains[level]=g['2']-g['4']
    gainrows.append(dict(model=model,variant=variant,airport_gain_2_minus_4_pp=gains['airport'],
      total_gain_2_minus_4_pp=gains['europe'],A_pp=gains['europe']-gains['airport']))
  gains=pd.DataFrame(gainrows)
  for path,digest in self.hashes.items():self.checks.append('unchanged:'+path); assert sha(Path(path))==digest
  OUT.mkdir()
  for name,frame in [('level_impact',df),('affected_nodes',nf),('coherence_diagnostics',cf),('hierarchy_gain_sensitivity',gains)]:frame.to_csv(OUT/(name+'.csv'),index=False)
  # Compact readable report; percentages refer to the entire level, not each negative airport.
  lines=['# 음수 예측 영향 진단','',
   '원본 예측·원고 수정과 재학습 없이 수행한 사후 진단이다. 11개 모형 × 4구조 × 5방법을 검사했다.',
   '', '## 해석 기준','',
   '- 음수 발생 표본의 전체 절대오차는 실제값 자체의 크기도 포함한다. 이를 전부 음수로 인한 추가 오차라고 해석하지 않는다.',
   '- 실제값이 비음수일 때 음수를 0으로 바꿔 제거할 수 있는 절대오차는 음수 크기의 합과 같다. 각 수준에서 이를 직접 재계산하고 항등식으로 검산했다.',
   '- nodewise_zero는 모든 노드를 개별 clipping한 진단으로, 보정 후 정합성을 보장하지 않는다.',
   '- bottom_zero_then_sum은 공항 음수만 0으로 만들고 합계를 재구축한 정합 진단이다. 다른 수준의 비음수 예측도 바뀌며 정확도 개선을 보장하지 않는다.',
   '- 두 처리는 새 주 방법의 선택·검증 결과가 아니며 원래 비교 결과를 대체하지 않는다.',
   '', '## 주 분석: MinT-S, 공항 수준','',
   '|모형|구조|음수 수|발생률(%)|최솟값|제거 가능 오차 비중(%)|0 처리 WAPE 개선(pp)|',
   '|---|---|---:|---:|---:|---:|---:|']
  main=df[(df.method=='MinT-S')&(df.level=='airport')]
  for _,r in main.iterrows():lines.append(f'|{r.model}|{r.structure}|{r.negative_count}|{r.negative_pct:.6f}|{r.minimum:.4f}|{r.removable_error_share_pct:.6f}|{r.nodewise_zero_gain_pp:.8f}|')
  lines+=['','## 음수 크기 합이 큰 공항·방법 조합','', '```csv',nf.sort_values('negative_mass',ascending=False).head(15).to_csv(index=False).strip(),'```',
   '', '## 계층 효과와 A의 진단적 변화','', '```csv',gains.to_csv(index=False).strip(),'```',
   '', '비율과 WAPE는 반복 예측 원점·시차 표본에 대한 값이며 고유 운항일 수가 아니다. 통계 구간 재추정이나 운영상 중요도 판정은 수행하지 않았다.']
  (OUT/'negative_impact.md').write_text('\n'.join(lines)+'\n')
  report=dict(status='passed',checks=len(self.checks),source_sha256=self.hashes,training_performed=False,
   source_forecasts_modified=False,manuscript_modified=False,models=MODELS,
   max_negative_pct=float(df.negative_pct.max()),max_nodewise_clipping_gain_pp=float(df.nodewise_zero_gain_pp.max()),
   main_mint_airport_max_gain_pp=float(main.nodewise_zero_gain_pp.max()),
   main_mint_airport_negative_models=main[main.negative_count>0].model.unique().tolist())
  (OUT/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
  print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2))
if __name__=='__main__':Analysis().run()
