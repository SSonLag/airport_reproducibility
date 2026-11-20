#!/usr/bin/env python3
"""Ten-model random-hierarchy review pack; saved experiment outputs only."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_random10_mpl')
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/paper_ATM/feedback2_figures_10models_20261112'
for s in ['pdf','png','data','previews']:(OUT/s).mkdir(parents=True,exist_ok=True)
SOURCES=[ROOT/'outputs'/d/'random' for d in ['atm_feedback2_random_5models_R30_20261111','atm_feedback2_random_remaining5_R30_20261112']]
MS=['ets_ana_weekly','ridge','lasso','xgboost','lstm','linear','nlinear','dlinear','olinear','timemixer']
N=dict(zip(MS,['ETS','Ridge','Lasso','XGBoost','LSTM','Linear','NLinear','DLinear','OLinear','TimeMixer']))
KS=['3-state','3-region','4'];KN={'3-state':'3-State','3-region':'3-Region','4':'4 levels'};COL=['#4477aa','#cc9933','#8866aa'];LS=['airport','europe'];LN={'airport':'Airport','europe':'Sample total'}
CM=LinearSegmentedColormap.from_list('gain',['#b95057','#f7f5ee','#398367'])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
HASH={};checks={};records=[]
def track(p):HASH[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest();return p
def read(p):return pd.read_csv(track(p),dtype={'structure':str})
for p in SOURCES:assert json.loads(track(p/'completion.json').read_text())['status']=='complete'
for i in range(30):
 a=json.loads(track(SOURCES[0]/f'mapping_{i:03}.json').read_text());b=json.loads(track(SOURCES[1]/f'mapping_{i:03}.json').read_text());assert a==b
checks['identical_mapping_pairs']=30
r=pd.concat([read(p/'random_metrics.csv') for p in SOURCES],ignore_index=True)
a=pd.concat([read(p/'actual_vs_random.csv') for p in SOURCES],ignore_index=True)
keys=['model','condition','structure','level'];assert len(r)==2400 and not r.duplicated(keys).any();assert set(r.model)==set(MS)
assert r.groupby(['model','structure','level']).size().eq(30).all() and r.lead.eq('common-h1').all()
assert np.isfinite(r.wape_pct).all();assert not a.duplicated(['model','structure','level']).any()
can=read(ROOT/'outputs/atm_feedback2_20261111/postprocess/cancellation.csv')
for _,v in a.iterrows():
 ref=can[(can.model==v.model)&(can.structure==v.structure)].iloc[0]
 assert abs(v.actual_wape-ref['airport_wape' if v.level=='airport' else 'total_wape'])<1e-8
for (m,l),z in r[r.structure=='2'].groupby(['model','level']):
 assert np.ptp(z.wape_pct)<1e-8
 assert abs(z.wape_pct.iloc[0]-a[(a.model==m)&(a.level==l)&(a.structure=='2')].actual_wape.iloc[0])<1e-8
# Check every saved projection, including the new five-model run.
matrices=0
for p in SOURCES:
 for m in read(p/'random_metrics.csv').model.unique():
  for i in range(30):
   for k in ['2']+KS:
    f=p/f'{m}_random{i:03}-h1_{k}_common-h1_matrix.npz'
    with np.load(track(f)) as z:
     assert np.isfinite(z['P']).all() and z['P'].shape[0]==len(z['node_indices'])
    matrices+=1
checks.update(models=10,rows=2400,repetitions=30,finite_projection_files=matrices,unique_keys=True,actual_references_match=True,fixed_two_level_invariance=True)
r.to_csv(OUT/'data/random_all10_metrics.csv',index=False);a.to_csv(OUT/'data/actual_vs_random_all10.csv',index=False)
w=r.pivot(index=['model','condition','level'],columns='structure',values='wape_pct').reset_index()
for k in KS:w['gain_'+k]=w['2']-w[k]
rows=[]
for m in MS:
 for l in LS:
  for k in KS:
   z=r[(r.model==m)&(r.level==l)&(r.structure==k)].wape_pct
   av=float(a[(a.model==m)&(a.level==l)&(a.structure==k)].actual_wape.iloc[0]);base=float(a[(a.model==m)&(a.level==l)&(a.structure=='2')].actual_wape.iloc[0]);median=z.median()
   count=int((z<=av).sum());old=a[(a.model==m)&(a.level==l)&(a.structure==k)].iloc[0]
   assert abs(count/30-old.fraction_random_wape_le_actual)<1e-10
   rows.append(dict(model=m,level=l,structure=k,actual_wape=av,two_level_wape=base,random_mean=z.mean(),random_sd=z.std(),random_median=median,random_q1=z.quantile(.25),random_q3=z.quantile(.75),random_iqr=z.quantile(.75)-z.quantile(.25),random_le_actual=count,random_generic_gain=base-median,actual_position=median-av,actual_gain=base-av,random_improved_count=int(((base-z)>1e-8).sum()),random_gain_gt_005_count=int(((base-z)>.05).sum())))
s=pd.DataFrame(rows);assert np.allclose(s.random_generic_gain+s.actual_position,s.actual_gain)
s.to_csv(OUT/'data/random_summary_all10.csv',index=False)
w['region_after_state']=w['3-state']-w['4'];w['state_after_region']=w['3-region']-w['4']
w.to_csv(OUT/'data/conditional_level_gains.csv',index=False)
j=w.pivot(index=['model','condition'],columns='level',values='gain_4').reset_index();j['A']=j.europe-j.airport;j.to_csv(OUT/'data/random_joint_gains.csv',index=False)
def save(code,title,fig,data,desc):
 fig.savefig(OUT/'pdf'/f'{code}.pdf',bbox_inches='tight');fig.savefig(OUT/'png'/f'{code}.png',dpi=220,bbox_inches='tight');plt.close(fig)
 data.to_csv(OUT/'data'/f'{code}.csv',index=False);records.append(dict(id=code,title=title,description=desc));print(code,flush=True)
def heat(code,title,col,desc,counts=False):
 fig,axs=plt.subplots(1,2,figsize=(8.8,6.9),layout='constrained');lim=max(abs(s[col]).max(),1e-6)
 for ax,l in zip(axs,LS):
  v=s[s.level==l].pivot(index='model',columns='structure',values=col).loc[MS,KS].to_numpy()
  im=ax.imshow(v,cmap='YlGnBu' if counts else CM,vmin=0 if counts else -lim,vmax=30 if counts else lim,aspect='auto')
  for i,m in enumerate(MS):
   for j,k in enumerate(KS):
    z=s[(s.model==m)&(s.level==l)&(s.structure==k)].iloc[0];txt=f'{int(v[i,j])}/30' if counts else f'{v[i,j]:+.3f}'+(f'\n{int(z.random_le_actual)}/30' if col=='actual_position' else '')
    ax.text(j,i,txt,ha='center',va='center',fontsize=8,color='white' if (v[i,j]>20 if counts else abs(v[i,j])>.72*lim) else '#222')
  ax.set(xticks=range(3),xticklabels=[KN[k] for k in KS],yticks=range(10),yticklabels=[N[m] for m in MS],title=LN[l]);ax.tick_params(length=0)
 fig.colorbar(im,ax=axs,shrink=.7,label='Number of random mappings' if counts else 'WAPE change (pp)');fig.suptitle(title)
 save(code,title,fig,s,desc)
# Full distributions split into two readable pages, following the agreed model order.
for page,models in enumerate([MS[:5],MS[5:]],1):
 fig,axs=plt.subplots(5,2,figsize=(8.6,11.2),layout='constrained');rng=np.random.default_rng(20261112)
 for i,m in enumerate(models):
  for ax,l in zip(axs[i],LS):
   for pos,k in enumerate(KS):
    z=r[(r.model==m)&(r.level==l)&(r.structure==k)].wape_pct
    ax.boxplot(z,positions=[pos],widths=.45,showfliers=False,manage_ticks=False,patch_artist=True,boxprops={'facecolor':COL[pos],'alpha':.18},medianprops={'color':'black'})
    ax.scatter(pos+rng.uniform(-.15,.15,30),z,s=9,c=COL[pos],alpha=.7)
    av=s[(s.model==m)&(s.level==l)&(s.structure==k)].iloc[0];ax.scatter(pos,av.actual_wape,marker='*',s=65,c='black',zorder=5)
   ax.axhline(av.two_level_wape,c='.45',ls='--',lw=.8);ax.set(title=N[m]+' / '+LN[l],xticks=range(3),xticklabels=[KN[k] for k in KS],ylabel='WAPE (%)');ax.grid(alpha=.15)
 fig.suptitle('Geographic vs. matched random hierarchies — '+str(page)+'/2\nStars: geographic; dots: random; dashed: fixed two-level reference',fontsize=11)
 save(f'G11_{page:02}',f'실제–무작위 계층 분포 {page}/2',fig,r[r.model.isin(models)],'점은 30개 배치, 별은 실제 지리적 구성, 상자는 Q1–Q3와 중앙값, 수염은 1.5 IQR 안의 범위. 공항과 표본 총계를 나란히 비교한다.')
# Joint gains for all ten, one figure per expanded structure.
for k in KS:
 fig,axs=plt.subplots(4,3,figsize=(10,10.4),layout='constrained')
 dat=[]
 for ax,m in zip(axs.flat,MS):
  z=w[w.model==m].pivot(index='condition',columns='level',values='gain_'+k);v=s[(s.model==m)&(s.structure==k)].set_index('level')
  ax.scatter(z.airport,z.europe,s=13,c=COL[KS.index(k)],alpha=.65);ax.scatter(v.loc['airport','actual_gain'],v.loc['europe','actual_gain'],marker='*',s=70,c='black',zorder=5)
  lo=min(z.min().min(),v.actual_gain.min(),0);hi=max(z.max().max(),v.actual_gain.max(),0);pad=max((hi-lo)*.08,.003)
  ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad],'--',c='.6',lw=.7);ax.axhline(0,c='.6',lw=.5);ax.axvline(0,c='.6',lw=.5);ax.set(xlim=(lo-pad,hi+pad),ylim=(lo-pad,hi+pad),title=N[m],xlabel='Airport gain (pp)',ylabel='Sample total gain (pp)')
  q=z.reset_index();q['model']=m;q['actual_airport_gain']=v.loc['airport','actual_gain'];q['actual_total_gain']=v.loc['europe','actual_gain'];dat.append(q)
 for ax in list(axs.flat)[10:]:ax.set_visible(False)
 fig.suptitle('Joint gains: two levels to '+KN[k]);save('G12_'+k,'수준별 공동 개선량: '+KN[k],fig,pd.concat(dat),'원점보다 오른쪽·위쪽은 개선, 별은 실제 구성. 대각선 위는 표본 총계 개선량이 공항 개선량보다 큰 경우다. 패널마다 축 범위가 다르다.')
heat('G13','Geographic grouping relative to 30 matched random mappings','actual_position','초록/양수는 실제 구성이 무작위 중앙값보다 낮은 WAPE. 둘째 줄은 실제보다 같거나 낮은 WAPE를 낸 무작위 배치 수/30이다.')
heat('R01a','Random-reference gain: fixed two-level WAPE minus random median','random_generic_gain','2계층 WAPE−무작위 중앙값. 양수는 무작위 집계에서도 개선이 나타났다는 뜻이다. R01a와 G13을 더하면 실제 2→확장 개선량이 된다.')
heat('R01b','Observed geographic gain relative to the fixed two-level reference','actual_gain','실제 계층의 2→확장 개선량. R01a+G13과 수치적으로 일치한다. 이 분해는 기준값을 이용한 기술적 분해다.')
heat('R04','Random mappings improving on the fixed two-level reference','random_improved_count','2계층보다 WAPE가 1e-8 pp 넘게 낮은 배치 수/30. 배치 집합에서의 개선 빈도다.')
heat('R04b','Random mappings gaining more than 0.05 percentage points','random_gain_gt_005_count','2계층 대비 개선량이 0.05 pp를 초과하는 배치 수/30. 임계값을 적용한 민감도 요약이다.')
# Conditional addition of State and Region.
conditional=[]
fig,axs=plt.subplots(1,2,figsize=(11,7),layout='constrained')
cols=['gain_3-state','gain_3-region','region_after_state','state_after_region'];labels=['State from 2','Region from 2','Region after State','State after Region'];cc=['#4477aa','#cc9933','#66aabb','#aa77aa']
for ax,l in zip(axs,LS):
 for i,m in enumerate(MS):
  z=w[(w.model==m)&(w.level==l)];av=a[(a.model==m)&(a.level==l)].set_index('structure').actual_wape
  actuals=[av['2']-av['3-state'],av['2']-av['3-region'],av['3-state']-av['4'],av['3-region']-av['4']]
  for off,c,color,actual in zip([-.27,-.09,.09,.27],cols,cc,actuals):
   q=z[c].quantile([.25,.5,.75]);ax.plot([q.iloc[0],q.iloc[2]],[i+off]*2,c=color,lw=3);ax.plot(q.iloc[1],i+off,'o',c=color,ms=3);ax.scatter(actual,i+off,marker='*',s=38,c=color,zorder=4)
   conditional.append(dict(model=m,level=l,contrast=c,q1=q.iloc[0],median=q.iloc[1],q3=q.iloc[2],actual_gain=actual))
 ax.axvline(0,c='.4',lw=.7);ax.set(yticks=range(10),yticklabels=[N[m] for m in MS],ylim=(9.6,-.6),title=LN[l],xlabel='Conditional WAPE gain (pp)');ax.grid(alpha=.15)
fig.legend(handles=[Line2D([0],[0],c=c,lw=3,label=t) for c,t in zip(cc,labels)],loc='lower center',bbox_to_anchor=(.5,-.035),ncol=4);fig.suptitle('Conditional value of adding each intermediate level\nIntervals: random Q1–Q3; dots: random medians; stars: geographic')
save('R02','중간계층의 조건부 추가 효과',fig,pd.DataFrame(conditional),'국가만 추가, 지역만 추가, 국가 뒤 지역 추가, 지역 뒤 국가 추가를 분리한다. 같은 배치 내 WAPE 차이를 먼저 구한 후 사분위수를 계산했다.')
# Correlated responses to the same mapping.
corrs=[]
fig,axs=plt.subplots(2,3,figsize=(12,8),layout='constrained')
for i,l in enumerate(LS):
 for ax,k in zip(axs[i],KS):
  v=w[w.level==l].pivot(index='condition',columns='model',values='gain_'+k)[MS].corr(method='spearman');im=ax.imshow(v,cmap='RdBu_r',vmin=-1,vmax=1)
  ax.set(xticks=range(10),xticklabels=[N[m] for m in MS],yticks=range(10),yticklabels=[N[m] for m in MS],title=LN[l]+' / '+KN[k]);plt.setp(ax.get_xticklabels(),rotation=65,ha='right',fontsize=7);ax.tick_params(axis='y',labelsize=7)
  for m in MS:
   for n in MS:corrs.append(dict(level=l,structure=k,model_1=m,model_2=n,spearman=v.loc[m,n]))
fig.colorbar(im,ax=axs,shrink=.7,label='Spearman correlation across 30 shared mappings');save('R03','같은 무작위 배치에 대한 모형별 반응 상관',fig,pd.DataFrame(corrs),'동일한 30개 배치에서 얻은 개선량 순위의 모형 간 상관이다. 같은 그룹 배치가 여러 모형에 공통으로 유리한지 살펴본다.')
# Within-mapping best structure, split credit on ties.
best=[]
for _,row in w.iterrows():
 vals=np.array([row[k] for k in ['2']+KS]);win=np.flatnonzero(abs(vals-vals.min())<=1e-8)
 for t,k in enumerate(['2']+KS):best.append(dict(model=row.model,condition=row.condition,level=row.level,structure=k,credit=(1/len(win) if t in win else 0)))
best=pd.DataFrame(best);bs=best.groupby(['model','level','structure'],as_index=False).credit.sum();fig,axs=plt.subplots(1,2,figsize=(10,6),layout='constrained')
for ax,l in zip(axs,LS):
 left=np.zeros(10)
 for k,c in zip(['2']+KS,['#aaaaaa']+COL):
  v=bs[(bs.level==l)&(bs.structure==k)].set_index('model').loc[MS].credit.to_numpy()/30*100;ax.barh(range(10),v,left=left,color=c,label='2 levels' if k=='2' else KN[k]);left+=v
 assert np.allclose(left,100);ax.set(yticks=range(10),yticklabels=[N[m] for m in MS],ylim=(9.6,-.6),xlim=(0,100),xlabel='Share of mappings (%)',title=LN[l])
axs[1].legend(loc='lower right',fontsize=7);fig.suptitle('Best structure within each random mapping');save('R07','배치 안에서 최저 WAPE를 낸 계층 빈도',fig,bs,'각 배치의 2·3-State·3-Region·4계층 중 최저 WAPE 빈도. 1e-8 pp 이내 동률은 분할 배점한다. 평가 결과의 사후 요약이다.')
# Across-model descriptive consistency per mapping.
cons=[]
for (cond,l,k),z in r[r.structure!='2'].groupby(['condition','level','structure']):
 z=z.merge(a[['model','level','structure','actual_wape']],on=['model','level','structure'],validate='one_to_one');cons.append(dict(condition=cond,level=l,structure=k,models_actual_better=int((z.actual_wape<z.wape_pct-1e-8).sum())))
cons=pd.DataFrame(cons);fig,axs=plt.subplots(1,2,figsize=(9,4.5),layout='constrained')
for ax,l in zip(axs,LS):
 for pos,k,c in zip(range(3),KS,COL):
  v=cons[(cons.level==l)&(cons.structure==k)].models_actual_better;ax.scatter(pos+np.linspace(-.15,.15,30),v,c=c,s=18,alpha=.6);ax.plot([pos-.2,pos+.2],[v.median()]*2,c='black',lw=2)
 ax.set(xticks=range(3),xticklabels=[KN[k] for k in KS],ylim=(-.4,10.4),yticks=range(0,11,2),ylabel='Models with lower geographic WAPE (out of 10)',title=LN[l]);ax.grid(alpha=.15)
fig.suptitle('Agreement across models for each matched random mapping');save('R14','실제 지리적 계층 우위의 모형 간 일관성',fig,cons,'배치마다 실제 지리적 WAPE가 더 낮은 모형 수를 센다. 점 하나가 같은 배치에 대한 10모형의 기술적 집계다.')
# Contact sheets and reproducibility report.
previews=[]
for start in range(0,len(records),4):
 fig,axs=plt.subplots(2,2,figsize=(14,12),layout='constrained')
 for ax in axs.flat:ax.axis('off')
 for ax,rec in zip(axs.flat,records[start:start+4]):
  ax.imshow(plt.imread(OUT/'png'/f"{rec['id']}.png"));ax.set_title(rec['id']+'  '+rec['title'].split(':')[0] if False else rec['id'])
 name=f'contact_{start//4+1:02}.png';fig.savefig(OUT/'previews'/name,dpi=130);plt.close(fig);previews.append(name)
for rec in records:
 with Image.open(OUT/'png'/f"{rec['id']}.png") as img:img.verify()
checks.update(figure_count=len(records),decomposition_identity=True,images_verified=True)
track(Path(__file__))
(OUT/'validation.json').write_text(json.dumps({'status':'passed','scope':'10 forecasters excluding SARIMA; random hierarchy R=30','checks':checks,'source_sha256':HASH,'limits':'Checks cover merged metrics, reference values, mappings and finite saved projections; no new fitting or independent forecast reconstruction.'},indent=2)+'\n')
pd.DataFrame(records).to_csv(OUT/'figure_manifest.csv',index=False)
full=s[(s.structure=='4')&(s.level=='europe')].set_index('model').loc[MS]
guide=ROOT/'docs/paper_ATM/feedback2_figures_10models_guide_20261112.md'
lines=['# 무작위 계층 실험 10모형 산출물','', 'SARIMA를 제외한 ETS, Ridge, Lasso, XGBoost, LSTM, Linear, NLinear, DLinear, OLinear, TimeMixer를 포함한다. 모형별 30개 배치를 동일하게 맞췄다. 기존 5모형 산출물은 보존했다.','',f'그림 {len(records)}종을 PNG와 벡터 PDF로 저장했다. 각 그림의 CSV와 통합 요약 CSV도 data 폴더에 있다.','', '## 먼저 볼 결과','', 'G13에서 실제 지리적 구성의 무작위 분포 내 위치를 확인하고, G11에서 분포와 고정 2계층 기준선을 함께 살펴본다. R02는 중간계층을 어떤 순서로 추가했는지에 따라 결과가 어떻게 달라지는지 보여준다. R01a·G13·R01b는 같은 결과를 기준값으로 분해한 관계다.','', '### 4계층의 표본 총계 결과','', '| 모형 | 실제 2→4 개선량(pp) | 무작위 중앙값−실제(pp) | 실제 이하 WAPE 무작위 배치 |','|---|---:|---:|---:|']
for m,z in full.iterrows():lines.append(f'| {N[m]} | {z.actual_gain:+.4f} | {z.actual_position:+.4f} | {int(z.random_le_actual)}/30 |')
lines+=['','양수 개선량은 WAPE 감소다. 두 번째 수치의 양수는 실제 지리적 구성이 무작위 중앙값보다 우수함을 나타낸다. 30개 무작위 배치는 무작위 계층 구성에 따른 변동을 보여주며, 학습 seed 변동과 구분한다.','', '## 그림별 설명','']
for rec in records:
 code=rec['id'];rel=OUT.name
 lines += [f'### {code} — {rec["title"]}','',f'[PNG]({rel}/png/{code}.png) · [PDF]({rel}/pdf/{code}.pdf) · [CSV]({rel}/data/{code}.csv)','',rec['description'],'']
lines+=['## 논문 연결','', '- 4.3: 실제 2→4 개선량을 중심으로 G12와 R01b를 연결한다. 공항과 표본 총계의 방향을 각각 서술한다.','- 무작위 계층 대조: G13을 본문 요약 후보로 두고 G11 두 장과 R02를 부록 또는 보완 결과로 배치한다.','- Discussion: G13의 실제 위치와 R02의 추가 순서 효과를 이용해 지리적 계층의 이득이 모형·집계 수준에 따라 달라지는 양상을 설명한다.','- R03·R07·R14는 탐색적 부록 후보로 둔다. 30개 배치의 빈도를 p값이나 미래 성능 확률로 표기하지 않는다.','', '## 기존 G08 이후 자료와의 관계','', 'G11–G13은 이번 10모형판으로 갱신했다. G08–G10은 ETS·XGBoost·Linear의 보정 설정 민감도 실험이며 이번 무작위 실험과 범위가 다르다. G14–G18의 사례·편향·오차 진단은 기존 계산 결과를 유지한다. 기존 그림과 상세 설명은 [기존 설명서](feedback2_figures_guide_20261112.md)를 참고한다. SARIMA 완료 후 11모형 무작위 대조본을 별도로 구성한다.','', '## 검증과 재현','', '두 배치의 mapping JSON 30쌍 일치, 통합 지표 2,400행과 중복 키 부재, 모든 모형·구조·수준의 30회 충족, 고정 2계층 불변성, 실제 지리적 WAPE와 기존 결과 일치, 저장 보정행렬 1,200개의 유한값, 분해 항등식, 그림 파일 읽기를 확인했다. 예측 배열을 독립적으로 재구성해 검산하는 작업은 이번 검증 범위에 포함하지 않았다.','',f'[검증 기록]({OUT.name}/validation.json) · [통합 요약]({OUT.name}/data/random_summary_all10.csv) · [그림 목록]({OUT.name}/figure_manifest.csv)','', '재현: `python scripts/build_atm_random_10model_figures.py` (airport 환경의 Python 사용). 원고 편집·LaTeX 컴파일·재학습은 수행하지 않았다.','']
for name in previews:lines.append(f'[미리보기 {name}]({OUT.name}/previews/{name})')
guide.write_text('\n'.join(lines)+'\n')
print(full[['actual_gain','actual_position','random_le_actual']].to_string());print(json.dumps(checks))
