#!/usr/bin/env python3
"""Use literal sensitivity coordinates; produce conservative discussion-figure candidates."""
import os,sys
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_discussion_mpl');sys.dont_write_bytecode=True
from pathlib import Path
R=next(p for p in Path(__file__).resolve().parents if (p/'src/prospective_experiment.py').is_file())
import json,hashlib,re,shutil
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
O=R/'outputs/atm_pipeline_artifacts';CAND=R/'outputs/atm_discussion_figure_candidates_20261117';P=R/'docs/paper_ATM_eng';SOURCES={}
MS=['ets_ana_weekly','sarima_auto_weekly','ridge','lasso','xgboost','lstm','linear','nlinear','dlinear','olinear','timemixer'];N=dict(zip(MS,['ETS','SARIMA','Ridge','Lasso','XGBoost','LSTM','Linear','NLinear','DLinear','OLinear','TimeMixer']));LEVELS=['airport','europe'];LC={'airport':'#317d93','europe':'#8a587b'};LN={'airport':'Airport','europe':'Total'}
for sub in ['pdf','png','data','code']:(CAND/sub).mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):SOURCES[str(p.resolve())]=sha(p);return pd.read_csv(p)
def plotpoint(ax,x,y,l,label=None):
 return ax.scatter(x,y,s=40 if l=='airport' else 24,marker='o' if l=='airport' else 'D',facecolors='none' if l=='airport' else LC[l],edgecolors=LC[l],linewidths=1.2 if l=='airport' else .8,label=label,zorder=3 if l=='airport' else 2)
def handles():return [Line2D([0],[0],ls='',marker='o' if l=='airport' else 'D',markerfacecolor='none' if l=='airport' else LC[l],markeredgecolor=LC[l],label=LN[l]) for l in LEVELS]
def savecandidate(name,fig,data,caption):
 for ext in ['pdf','png']:fig.savefig(CAND/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':250} if ext=='png' else {}))
 plt.close(fig);data.to_csv(CAND/'data'/f'{name}.csv',index=False);return dict(id=name,caption=caption)
def main():
 # Current manuscript retains the original 166-origin comparison; do not mix in full192.
 assert '1.897' in (P/'sections/04_results/43_intermediate_hierarchies.tex').read_text()
 source=O/'data/calibration_sensitivity_changes.csv';sens=read(source);before=sha(source);conds=['weekly-h1','daily-h1','weekly-bands','daily-bands'];names=['48 origins / h=1','330 origins / h=1','48 origins / bands','330 origins / bands']
 fig,axs=plt.subplots(1,3,figsize=(10.7,4.2),layout='constrained',sharey=True);export=[];position_checks=[]
 for ax,m in zip(axs,['ets_ana_weekly','xgboost','linear']):
  for l,col in [('airport','airport_change_pp'),('europe','total_change_pp')]:
   z=sens[sens.model==m].set_index('condition').loc[conds];y=np.arange(4);artist=plotpoint(ax,z[col].to_numpy(),y,l);assert np.array_equal(artist.get_offsets()[:,1],y)
   position_checks.append(dict(model=m,level=l,y_coordinates=y.tolist()))
   export.extend(dict(model=m,condition=condition,level=LN[l],error_change_pp=value,setting_position=int(pos)) for condition,value,pos in zip(conds,z[col],y))
  ax.axvline(0,c='.35',lw=.8);ax.set(title=N[m],xlabel='Error change (pp)',yticks=range(4),yticklabels=names,ylim=(3.45,-.45));ax.grid(axis='x',alpha=.15);ax.margins(x=.15)
 axs[0].legend(handles=handles(),loc='lower left');cap='Four-to-two-level WAPE changes under four reconciliation-estimation settings. Airport circles and Total diamonds share each setting position. All settings evaluate 28 horizons; horizontal ranges vary by model.'
 for ext in ['pdf','png']:fig.savefig(O/'figures'/ext/f'F05_calibration_sensitivity.{ext}',bbox_inches='tight',**({'dpi':250} if ext=='png' else {}))
 plt.close(fig);pd.DataFrame(export).to_csv(O/'data/F05_calibration_sensitivity.csv',index=False);assert sha(source)==before
 shutil.copyfile(O/'figures/pdf/F05_calibration_sensitivity.pdf',P/'figures/pipeline/F05_calibration_sensitivity.pdf')
 t=(P/'sections/04_results/45_calibration_sensitivity.tex').read_text()
 def replace(m):
  block=m.group()
  if 'F05_calibration_sensitivity.pdf' in block:block=re.sub(r'\\caption\{.*?\}\s*(?=\\label)',lambda _:r'\caption{'+cap+'}\n',block,flags=re.S)
  return block
 (P/'sections/04_results/45_calibration_sensitivity.tex').write_text(re.sub(r'\\begin\{figure\}.*?\\end\{figure\}',replace,t,flags=re.S))
 q=O/'figures/F05_calibration_sensitivity.tex';q.write_text(re.sub(r'\\caption\{.*?\}\s*(?=\\label)',lambda _:r'\caption{'+cap+'}\n',q.read_text(),flags=re.S))
 # Ensure every future saved-data rendering entry point uses the same literal coordinates.
 lp=R/'scripts/layout_atm_main_figures.py';s=lp.read_text()
 if "  for col,off,c,name in [('airport_change_pp'" in s:
  start=s.index("  for col,off,c,name in [('airport_change_pp'");end=s.index("  a.axvline(0",start)
  s=s[:start]+"""  for col,c,name,marker in [('airport_change_pp','#317d93','Airport','o'),('total_change_pp','#8a587b','Total','D')]:
    z=sens[sens.model==m].set_index('condition').loc[conds];v=z[col].to_numpy();yy=np.arange(4);a.scatter(v,yy,s=40 if marker=='o' else 24,marker=marker,facecolors='none' if marker=='o' else c,edgecolors=c,linewidths=1.2 if marker=='o' else .8,label=name,zorder=3 if marker=='o' else 2)
    rows.extend(dict(model=m,condition=co,level=name,error_change_pp=value,setting_position=int(pos)) for co,value,pos in zip(conds,v,yy))
 """+s[end:]
 s=s.replace('Points summarize the same 28-horizon evaluation; horizontal ranges vary by model. Lines connect settings within each evaluation level.','Airport circles and Total diamonds share each setting position. All settings evaluate 28 horizons; horizontal ranges vary by model.');lp.write_text(s);shutil.copyfile(lp,O/'code/layout_atm_main_figures.py')
 # Candidate1: nominal hierarchy categories on their exact x positions, no connecting line.
 metrics=read(O/'data/source_reconciliation_metrics.csv');origins=166;ks=['2_airport_europe','3_airport_state_europe','3_airport_region_europe','4_full'];labels=['2-level','+State','+Region','+State+Region'];comprows=[]
 for m in ['xgboost','nlinear','dlinear']:
  for l in LEVELS:
   z=metrics[(metrics.model==m)&(metrics.method=='MinT-S')&(metrics.level==l)&(metrics.lead=='all')].set_index('structure');b=float(z.loc[ks[0],'wape_pct'])
   for k,label in zip(ks,labels):comprows.append(dict(model=m,level=l,structure=label,wape_pct=float(z.loc[k,'wape_pct']),error_change_pp=float(z.loc[k,'wape_pct'])-b,origins=origins))
 comp=pd.DataFrame(comprows);fig,axs=plt.subplots(1,3,figsize=(10.5,3.7),layout='constrained',sharex=True)
 for ax,m in zip(axs,['xgboost','nlinear','dlinear']):
  for l in LEVELS:plotpoint(ax,np.arange(4),comp[(comp.model==m)&(comp.level==l)].error_change_pp.to_numpy(),l)
  ax.axhline(0,c='.4',lw=.8);ax.set(title=N[m],xticks=range(4),xticklabels=labels,ylabel='Change from two levels (pp)');ax.tick_params(axis='x',rotation=15);ax.grid(axis='y',alpha=.15)
 axs[0].legend(handles=handles(),loc='best');records=[savecandidate('C01_composition_changes',fig,comp,'Hierarchy-composition changes under the primary setting (166 origins). Points use nominal structure categories; no connecting lines or coordinate offsets are applied.')]
 # Candidate2: a replacement, not an additional duplicate of the current airport distribution figure.
 pair=read(O/'data/airport_paired_changes.csv');gains=read(O/'data/level_error_changes.csv');summary=[]
 for m in MS:
  v=pair[(pair.model==m)&(pair.structure=='4')].error_change_pp;assert len(v)==71;q1,med,q3=v.quantile([.25,.5,.75]);g=gains[gains.model==m].iloc[0]
  summary.append(dict(model=m,q1_pp=q1,median_pp=med,q3_pp=q3,improved=int((v<-1e-8).sum()),improved_pct=100*(v<-1e-8).sum()/71,aggregate_airport_change_pp=g.airport_change_pp,origins=166))
 summary=pd.DataFrame(summary);fig,axs=plt.subplots(1,2,figsize=(10.3,6.5),layout='constrained')
 for i,m in enumerate(MS):
  z=summary[summary.model==m].iloc[0];axs[0].hlines(i,z.q1_pp,z.q3_pp,color='#317d93',lw=2);axs[0].scatter(z.median_pp,i,c='#317d93',s=23);axs[1].scatter(z.aggregate_airport_change_pp,z.improved_pct,c='#317d93',s=32)
  if m in ['xgboost','dlinear']:
   offset=(-52,-12) if m=='xgboost' else (7,7);axs[1].annotate(N[m],(z.aggregate_airport_change_pp,z.improved_pct),xytext=offset,textcoords='offset points',fontsize=8)
 axs[0].axvline(0,c='.4',lw=.8);axs[0].set(title='(a) Airport-specific median and Q1–Q3',yticks=range(11),yticklabels=[N[m] for m in MS],ylim=(10.6,-.6),xlabel='Airport-specific error change (pp)');axs[0].grid(axis='x',alpha=.15)
 axs[1].axvline(0,c='.4',lw=.8);axs[1].axhline(50,c='.4',ls='--',lw=.7);axs[1].set(title='(b) Overall accuracy and improvement coverage',xlabel='Overall Airport WAPE change (pp)',ylabel='Improved airports (%)',ylim=(0,100));axs[1].grid(alpha=.15)
 records.append(savecandidate('C02_airport_distribution_alternative',fig,summary,'Two-to-four-level airport effects (166 origins). Q1–Q3 describes the 71-airport distribution; coverage counts negative airport-specific changes. The right panel relates movement-weighted accuracy to equally weighted airport coverage.'))
 # Candidate3: literal arithmetic waterfall; explicitly not a causal decomposition.
 two=gains[gains.model.isin(['dlinear','nlinear'])].copy();fig,axs=plt.subplots(1,2,figsize=(8.8,3.7),layout='constrained')
 for ax,m in zip(axs,['dlinear','nlinear']):
  z=two[two.model==m].iloc[0];v=[z.airport_change_pp,z.A_change_pp,z.total_change_pp];assert abs(v[0]+v[1]-v[2])<1e-10
  ax.bar(0,v[0],color='#317d93',width=.55);ax.bar(1,v[1],bottom=v[0],color='#c18b33',width=.55);ax.bar(2,v[2],color='#8a587b',width=.55);ax.plot([.275,.725],[v[0]]*2,c='.5',ls=':',lw=.8);ax.plot([1.275,1.725],[v[2]]*2,c='.5',ls=':',lw=.8)
  for j,value in enumerate(v):
   endpoint=v[2] if j in [1,2] else v[0];ax.annotate(f'{value:+.3f}',(j,endpoint),xytext=(0,-12 if value<0 else 5),textcoords='offset points',ha='center',fontsize=8)
  ax.axhline(0,c='.4',lw=.7);ax.set(title=N[m],xticks=[0,1,2],xticklabels=['Airport Δ','A','Total Δ'],ylabel='Error change (pp)');ax.margins(y=.2)
 records.append(savecandidate('C03_error_change_accounting',fig,two,'Accounting identity for two-to-four-level error changes (166 origins): Total change = Airport change + A. Components summarize accuracy changes; the diagram does not identify separate causal mechanisms.'))
 # Candidate catalog and restrained recommendation; no new figure inserted into the manuscript.
 md=['# Discussion 해석 그림 검토','', '작성일: 2026-11-17. 현재 원고의166원점 주 평가와 같은 결과를 사용했다. 별도192원점 실험을 섞지 않았으며, 주 평가를 교체할 때 후보 그림의 수치·사례 해석도 함께 다시 확인한다.','', '## 적용한 수정','', 'F05의 Airport·Total을 네 설정별로 정확히 같은 높이에 표시했다. Airport는 빈 원, Total은 채운 마름모다. 위치 이동과 설정 사이 연결선은 사용하지 않는다. 수치 및 평가 범위는 유지했다.','', '## 제안별 판단','', '| 제안 | 판단 | 이유·배치 |','|---|---|---|','| ① 구성별 점 그림 | 가장 우선 검토 | Table3의 구성 선택과 비단조성을 직접 보여준다. 네 범주는 순서형 경로가 아니므로 선을 잇지 않는다. 4.3에 그림1개만 추가하고5.1에서 참조하는 안이 적절하다. |','| ③ 전체 Airport WAPE–개선 범위 | 기존 그림의 교체 후보 | C02는 기존 F04의 대안이다. 왼쪽은4계층 분포만, 오른쪽은4계층의 전체WAPE와개선율을 연결한다. 세구조의 정확한 분포는 부록Table4에 유지한다. 기존그림과대안을함께본문에넣지 않는다. |','| ② 오차 변화 분해 | 소형 보완 후보 | 항등식을 읽기 쉽게 하지만 원인 분리의 증거를 추가하지 않는다. 현재 F01의11모형·두구간패널에 통합하면 크기가 줄어 읽기 어려우므로 우선C03으로만 비교한다. |','| 5.1 종합 개념도 | 당장 추가하지 않음 | 기존 계층도·구성별 점 그림·수준별 결과와 중복된다. Total의수요규모와Airport의공간분포라는 해석은짧은본문으로연결할수있다. |','| 5.2 조건–평가–선택 도식 | 당장 추가하지 않음 | 조건에 따른 결과 차이는 F05·무작위 그림·C02가 이미 직접 제시한다. 마지막선택단계는 검증된 선택정책과구분해야한다. |','', '## 후보 그림','']
 for r in records:md += [f'### {r["id"]}','',f'[PNG](png/{r["id"]}.png) · [PDF](pdf/{r["id"]}.pdf) · [CSV](data/{r["id"]}.csv)','',r['caption'],'']
 md += ['## 근거와 범위','', '- 현재166원점에서 XGBoost는 State추가가두수준에서가장좋고 Region추가는악화한다. NLinear의전체계층은두수준모두악화한다. DLinear의최선구성은 Airport에서Region, Total에서State다. 이는표의실제수치에서재집계한기술적비교다.','- C02의 기준선0은전체오차감소여부,50%는절반의공항개선여부를구분한다.50%를통계적유의성이나운영적선택기준으로쓰지않는다.','- LSTM은 전체Airport변화량이상대적으로크므로 C02의x축폭에도영향을준다. 축을임의로잘라내거나점을이동하지않았다. 필요하면 전체모형그림은부록으로유지하고대표사례의수치연결을본문에서설명한다.','- 공항사분위와 개선비율에 새로운 신뢰구간을 붙이지 않았다.','- TR:C 공식저자가이드에접근을시도했으나403응답으로확인하지못했다. 이번배치를저널이권장하거나필수로정한형식이라고주장하지않는다. 좌표의의미와현재자료의설명력을기준으로판단했다.','- 새후보세개는원고에삽입하지않았다. 실제반영한것은F05의좌표·마커·캡션수정뿐이다. 원고전체컴파일과새실험은수행하지않았다.','']
 (CAND/'discussion_figure_review.md').write_text('\n'.join(md)+'\n');shutil.copyfile(__file__,CAND/'code/review_atm_discussion_figures.py')
 for r in records:
  with Image.open(CAND/'png'/f'{r["id"]}.png') as z:z.verify()
 (CAND/'manifest.json').write_text(json.dumps(dict(scope='166-origin candidates, not integrated',sources=SOURCES,files=[dict(path=str(p.resolve()),sha256=sha(p)) for p in CAND.rglob('*') if p.is_file() and p.name!='manifest.json']),ensure_ascii=False,indent=2)+'\n')
 # Refresh only current-pack metadata affected by the sensitivity correction.
 ready=json.loads((O/'ARTIFACTS_READY.json').read_text());(O/'ARTIFACTS_READY.json').unlink();v=json.loads((O/'validation.json').read_text());meta=next(x for x in v['figure_metadata'] if x['id']=='F05_calibration_sensitivity');meta['caption']=cap;meta['definition']='Actual setting positions shared by Airport and Total; markers distinguish levels; no offsets or connecting lines.';v['sensitivity_literal_positions']=position_checks
 if 'source_sha256' in v and isinstance(v['source_sha256'],dict):
  for key in v['source_sha256']:
   if Path(key).is_file():v['source_sha256'][key]=sha(key)
 (O/'validation.json').write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');pd.DataFrame(v['figure_metadata']).to_csv(O/'captions.csv',index=False);shutil.copyfile(__file__,O/'code/review_atm_discussion_figures.py')
 fig,axs=plt.subplots(2,2,figsize=(14,12),layout='constrained')
 for ax,name in zip(axs.flat,['F01_level_changes','F05_calibration_sensitivity','F02_random_representative','F04_airport_distribution']):ax.imshow(plt.imread(O/'figures/png'/f'{name}.png'));ax.axis('off');ax.set_title(name)
 fig.savefig(O/'previews/main_results.png',dpi=140,bbox_inches='tight');plt.close(fig)
 note='\n\n## 민감도 좌표와 Discussion 그림 검토\n\nF05는두수준을동일한설정높이에표시하고빈원·마름모로구분한다. 연결선·세로offset은제거했다. 후보그림과채택판단은 outputs/atm_discussion_figure_candidates_20261117/discussion_figure_review.md에있으며 후보는원고에삽입하지않았다.\n'
 h=O/'artifact_handoff.md';h.write_text(h.read_text()+note)
 mf=json.loads((O/'artifact_manifest.json').read_text());entries={x['path']:x for x in mf['artifacts']};files=[]
 for p in sorted(O.rglob('*')):
  if not p.is_file() or p.name in ['artifact_manifest.json','ARTIFACTS_READY.json']:continue
  key=str(p.resolve());e=entries.get(key,dict(path=key,generation_code=str(O/'code/review_atm_discussion_figures.py'),source_results=list(SOURCES),units='Error changes pp; positions categorical',calculation_definition='No display offsets in sensitivity plot.'));e.update(sha256=sha(p),bytes=p.stat().st_size);files.append(e)
 mf['artifacts']=files;(O/'artifact_manifest.json').write_text(json.dumps(mf,ensure_ascii=False,indent=2)+'\n')
 for x in files:assert sha(x['path'])==x['sha256']
 ready['created_kst']=datetime.now(ZoneInfo('Asia/Seoul')).isoformat();ready['artifact_manifest']['sha256']=sha(O/'artifact_manifest.json');ready['artifact_handoff']['sha256']=sha(h);ready['checks']['sensitivity_no_coordinate_offsets']=True;tmp=O/'.ARTIFACTS_READY.json.tmp';tmp.write_text(json.dumps(ready,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,O/'ARTIFACTS_READY.json');print(json.dumps(dict(sensitivity_positions='identical per setting',candidate_figures=3,candidates_integrated=False)))
if __name__=='__main__':main()
