#!/usr/bin/env python3
"""Make scientific figures from completed feedback2 outputs; no model fitting or TeX build."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_figures_mpl')
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
from pathlib import Path
import json,hashlib,textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm,LinearSegmentedColormap
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/paper_ATM/feedback2_figures_20261112'
P=ROOT/'outputs/atm_feedback2_20261111'
D=ROOT/'outputs/atm_feedback2_dense_20261111/sensitivity'
R=ROOT/'outputs/atm_feedback2_random_5models_R30_20261111/random'
BASE=ROOT/'outputs/prospective_atm_selected_12_combined'
MODELS=['ets_ana_weekly','sarima_auto_weekly','ridge','lasso','xgboost','lstm','linear','nlinear','dlinear','olinear','timemixer']
NAMES=dict(zip(MODELS,['ETS','SARIMA','Ridge','Lasso','XGBoost','LSTM','Linear','NLinear','DLinear','OLinear','TimeMixer']))
STRUCT=['3-state','3-region','4'];SN={'2':'2 levels','3-state':'3-State','3-region':'3-Region','4':'4 levels'}
SC={'3-state':'#4477aa','3-region':'#cc9933','4':'#8866aa'}
COND=['weekly-h1','daily-h1','weekly-bands','daily-bands']
CN={'weekly-h1':'48\nh=1','daily-h1':'330\nh=1','weekly-bands':'48\nbands','daily-bands':'330\nbands'}
CC=dict(zip(COND,['#4477aa','#ee9944','#228866','#aa6699']))
LEVEL={'airport':'Airport','europe':'Sample total'}
COL_A='#317d93';COL_T='#8a587b';COL_C='#c18b33'
CMAP=LinearSegmentedColormap.from_list('gain',['#b95057','#f7f5ee','#398367'])
SOURCES={};RECORDS=[];CHECKS={}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})
for sub in ['pdf','png','data','previews']:(OUT/sub).mkdir(parents=True,exist_ok=True)
def track(p):
 p=Path(p);SOURCES[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest();return p

def read(p):return pd.read_csv(track(p))
def npz(p):return np.load(track(p),allow_pickle=False)
def keynum(x):return str(x)
def clean(ax):ax.grid(alpha=.18,lw=.5)
def zero(ax):ax.axhline(0,color='.35',lw=.7,zorder=0)
def panels(n,cols=3,h=2.05):
 fig,axs=plt.subplots(int(np.ceil(n/cols)),cols,figsize=(8.1,h*int(np.ceil(n/cols))+.55),layout='constrained',squeeze=False)
 for ax in axs.flat[n:]:ax.set_visible(False)
 return fig,list(axs.flat[:n])
def save(code,slug,title,fig,data,reading,interpretation,placement,notes):
 stem=code+'_'+slug
 fig.savefig(OUT/'pdf'/f'{stem}.pdf',bbox_inches='tight')
 fig.savefig(OUT/'png'/f'{stem}.png',dpi=250,bbox_inches='tight')
 if data is not None:data.to_csv(OUT/'data'/f'{stem}.csv',index=False)
 plt.close(fig)
 RECORDS.append(dict(id=code,stem=stem,title=title,reading=reading,interpretation=interpretation,placement=placement,notes=notes))
 print(stem,flush=True)

def main():
 global paired,gains,joint,indiv,cal,audit,rnd,actual,quality,case,neg,orig,hist,levels,dates,den
 for f in [P/'postprocess/completion.json',P/'cases/completion.json',P/'inference/completion.json',D/'completion.json',R/'completion.json']:
  assert json.loads(track(f).read_text())['status']=='complete'
 ver=json.loads(track(ROOT/'outputs/atm_feedback2_verification_20261112/verification.json').read_text());assert not ver['failures']
 can=read(P/'postprocess/cancellation.csv');can['structure']=can['structure'].astype(str)
 a=can[can.structure=='2'].set_index('model');b=can[can.structure=='4'].set_index('model')
 gains=pd.DataFrame({'model':MODELS,'airport':[a.loc[m,'airport_wape']-b.loc[m,'airport_wape'] for m in MODELS],'total':[a.loc[m,'total_wape']-b.loc[m,'total_wape'] for m in MODELS],'delta_C':[b.loc[m,'C_pp']-a.loc[m,'C_pp'] for m in MODELS]})
 gains['A']=gains.total-gains.airport;assert np.allclose(gains.A,gains.delta_C,atol=1e-10)
 joint=read(P/'inference/A_simultaneous_intervals.csv');indiv=read(ROOT/'outputs/atm_level_gain_contrast_20261111/level_gain_contrast.csv')
 assert set(joint[(joint.role=='primary')&(joint.simultaneous_low_pp>0)].model)=={'lstm','linear','dlinear','olinear'}
 ap=read(P/'postprocess/airport_bias.csv');ap['structure']=ap.structure.astype(str)
 baseline=ap[ap.structure=='2'][['model','airport','wape_pct','bias_pct','mean_adjustment']].rename(columns={'wape_pct':'base2_wape','bias_pct':'base2_bias','mean_adjustment':'base2_adjustment'})
 paired=ap[ap.structure.isin(STRUCT)].merge(baseline,on=['model','airport'],validate='many_to_one');paired['gain_pp']=paired.base2_wape-paired.wape_pct
 assert len(paired)==11*3*71 and paired.groupby(['model','structure']).size().eq(71).all()
 summary=read(ROOT/'docs/paper_ATM/airport_hierarchy_comparison.csv')
 for (m,k),z in paired.groupby(['model','structure']):
  origk={'3-state':'3_airport_state_europe','3-region':'3_airport_region_europe','4':'4_full'}[k];q=summary[(summary.model==m)&(summary.structure==origk)].iloc[0]
  assert (z.gain_pp>1e-8).sum()==q.improved
  assert abs(z.gain_pp.median()-q.median_pp)<1e-10
  assert abs(z.gain_pp.quantile(.75)-z.gain_pp.quantile(.25)-(q.q3_pp-q.q1_pp))<1e-10
 cal=read(D/'A_sensitivity.csv');audit=read(D/'estimation_audit.csv')
 rnd=read(R/'random_metrics.csv');rnd['structure']=rnd.structure.astype(str)
 actual=read(R/'actual_vs_random.csv');actual['structure']=actual.structure.astype(str)
 assert rnd.groupby(['model','structure','level']).size().eq(30).all()
 quality=read(P/'cases/calibration_error_relations.csv');case=read(P/'cases/test_adjustments.csv');case['structure']=case.structure.astype(str)
 neg=read(P/'postprocess/negative_diagnostics.csv');orig=read(P/'postprocess/origin_cancellation.csv');orig['structure']=orig.structure.astype(str)
 with npz(BASE/'hierarchy.npz') as z:hist={k:z[k].copy() for k in z.files}
 levels=hist['levels'].astype(str);dates=pd.to_datetime(hist['dates']);bottom=hist['bottom_indices']
 with npz(BASE/'test/ets_ana_weekly/forecasts.npz') as z:y=z['actual'];den=float(y[:,:,bottom].sum())
 paired.to_csv(OUT/'data/paired_airport_gains.csv',index=False)
 gains.to_csv(OUT/'data/level_gain_components.csv',index=False)
 CHECKS.update(airport_pairs=len(paired),models=11,airports=71,cancellation_identity=True,airport_counts_medians_iqr_reproduced=True,main_joint_positive_models=4)
 # Export both kinds of intervals in the plotting data, including the combined layout.
 individual_export=indiv[['model','block_origins','ci_low_pp','ci_high_pp']].rename(columns={'ci_low_pp':'individual_low_pp','ci_high_pp':'individual_high_pp'})
 forest_data=joint.merge(individual_export,on=['model','block_origins'],validate='one_to_one')
 main_data=gains.merge(forest_data[forest_data.block_origins==8],on='model',validate='one_to_one')
 # G01 and G02, with an additional combined main-text variant.
 def draw_scatter(ax):
  for _,r in gains.iterrows():
   ax.scatter(r.airport,r.total,s=35,color=COL_A,zorder=3)
   offsets={'ridge':(-29,7),'lasso':(-27,18),'xgboost':(4,-10),'ets_ana_weekly':(5,-16),'sarima_auto_weekly':(-43,-13),'olinear':(5,7),'dlinear':(8,0),'timemixer':(-52,5),'linear':(10,-12),'nlinear':(5,-8),'lstm':(-30,8)}
   ax.annotate(NAMES[r.model],(r.airport,r.total),xytext=offsets[r.model],textcoords='offset points',fontsize=8)
  ax.axhline(0,color='.55',lw=.7);ax.axvline(0,color='.55',lw=.7);lo=-.4;hi=2.05;ax.plot([lo,hi],[lo,hi],'--',color='.5',lw=.8,label='Equal gains')
  ax.set(xlim=(-.4,1.4),ylim=(-.34,2.08),xlabel='Airport gain (pp)',ylabel='Sample total gain (pp)');clean(ax)
 def draw_forest(ax):
  for i,m in enumerate(MODELS):
   a=joint[(joint.model==m)&(joint.block_origins==8)].iloc[0];b=indiv[(indiv.model==m)&(indiv.block_origins==8)].iloc[0]
   ax.hlines(i,b.ci_low_pp,b.ci_high_pp,color='#b6bec7',lw=6,zorder=1)
   ax.hlines(i,a.simultaneous_low_pp,a.simultaneous_high_pp,color=COL_A,lw=2,zorder=2);ax.plot(a.A_pp,i,'o',ms=4,color=COL_A)
  ax.axvline(0,color='.4',lw=.8);ax.set(yticks=range(11),yticklabels=[NAMES[m] for m in MODELS],xlabel='Sample total minus Airport gain A (pp)',ylim=(10.6,-.6));clean(ax)
  ax.legend(handles=[Line2D([0],[0],color='#b6bec7',lw=6,label='Individual 95%'),Line2D([0],[0],color=COL_A,lw=2,label='Approx. simultaneous 95%')],loc='lower right',fontsize=7)
 fig,ax=plt.subplots(figsize=(6.4,5),layout='constrained');draw_scatter(ax);ax.set_title('Level-specific gains from two to four levels');save('G01','level_gain_scatter','두 수준 개선량 산점도',fig,gains,'x=공항 개선량, y=표본 총계 개선량. 점은 모형, 대각선은 같은 개선량.','NLinear는 대각선 위지만 양쪽 모두 악화한다. 총계 이득과 상대적 우위를 구분한다.','4.3 본문','고정된 기존 MinT-S 설정의 2→4 대비. 모형 이름의 위치만 가독성을 위해 조정했다.')
 fig,ax=plt.subplots(figsize=(6.5,5),layout='constrained');draw_forest(ax);ax.set_title('Paired level contrast: individual and simultaneous intervals');save('G02','A_joint_intervals','A의 개별·동시 구간',fig,forest_data,'세로축은 기존 모형 순서. 진한 구간은 블록 8의 11모형 근사 동시구간.','주 설정에서 4개 구간이 0을 제외하며 Linear 하한은 0에 가깝다.','4.3 본문','개별 구간(seed 20261106)과 동시 구간(seed 20261111)은 절차·seed가 다르다. 동시구간은 비학생화 max-absolute bootstrap 방식이다.')
 fig,axs=plt.subplots(1,2,figsize=(10.4,4.8),layout='constrained');draw_scatter(axs[0]);draw_forest(axs[1]);axs[0].set_title('(a) Level-specific gains');axs[1].set_title('(b) Paired gain contrast');save('M01','main_level_gains','수준별 결과의 본문 결합본',fig,main_data,'G01과 G02를 두 패널로 결합한 본문용 버전.','점추정의 양상과 공동 불확실성을 한 그림에서 읽는다.','4.3 본문 우선','독립적인 추가 결과가 아닌 G01·G02의 배치 대안.')
 fig,ax=plt.subplots(figsize=(7.6,5.4),layout='constrained');yy=np.arange(11)
 ax.barh(yy,gains.airport,color=COL_A,label='Airport gain');ax.barh(yy,gains.A,left=np.where(gains.A*gains.airport>=0,gains.airport,0),color=COL_C,label='Change in cancellation gap')
 ax.scatter(gains.total,yy,s=24,color='black',marker='D',label='Sample total gain',zorder=4);ax.axvline(0,color='.4',lw=.7);ax.set(yticks=yy,yticklabels=[NAMES[m] for m in MODELS],ylim=(10.7,-.7),xlabel='WAPE change (pp)',title='Accounting for aggregate gains');ax.legend(loc='lower right');clean(ax)
 save('G03','gain_accounting','공항 오차와 상쇄 변화 분해',fig,gains,'청색=공항 개선, 황색=상쇄 격차 변화, 검은 점=두 성분의 합인 총계 개선.','상쇄 격차 증가와 공항 오차 감소를 구분한다.','4.3 설명 또는 부록','부호가 반대인 성분은 0에서 분리했다. A=ΔC는 항등식이며 별도 인과 증거가 아니다.')
 fig,axs=panels(11)
 for ax,m in zip(axs,MODELS):
  for k in STRUCT:
   v=np.sort(paired[(paired.model==m)&(paired.structure==k)].gain_pp);ax.step(v,np.arange(1,72)/71,where='post',color=SC[k],label=SN[k])
  ax.axvline(0,color='.4',lw=.7);ax.set(title=NAMES[m],xlabel='Airport gain (pp)',ylabel='Cumulative fraction',ylim=(0,1.02));clean(ax)
 axs[0].legend(fontsize=6,loc='lower right');fig.suptitle('Distributions of airport gains relative to two levels',fontsize=12)
 save('G04','airport_gain_ecdf','공항별 개선량 누적분포',fig,paired,'각 선은 같은 71개 공항의 2→확장 구조 개선량 분포.','개선 수·중앙값·IQR 뒤의 분포 전체를 보여준다.','4.4 또는 부록','모형별 x축 범위는 다르다. 한 패널 안의 구조는 같은 축이다.')
 fig,axs=panels(11)
 for ax,m in zip(axs,MODELS):
  z=paired[(paired.model==m)&(paired.structure=='4')];ax.scatter(z.historical_mean,z.gain_pp,c=z.volume_group,cmap='viridis',vmin=0,vmax=2,s=16,alpha=.8,edgecolors='none');zero(ax);ax.set_xscale('log');ax.set(title=NAMES[m],xlabel='Training mean movements (log scale)',ylabel='Airport gain (pp)');clean(ax)
 fig.legend(handles=[Line2D([0],[0],marker='o',color=plt.get_cmap('viridis')(v/2),ls='',label=l) for v,l in enumerate(['Low volume','Medium volume','High volume'])],loc='lower center',bbox_to_anchor=(.5,-.025),ncol=3,title='Training-period volume groups',frameon=False);fig.suptitle('Airport size and gains from two to four levels',fontsize=12)
 save('G05','size_vs_gain','공항 규모와 개선량',fig,paired[paired.structure=='4'],'x=2016–2021 평균 운항량의 로그 축, y=공항별 개선량. 색은 학습기간 규모 3그룹.','운항량 가중 총계 지표와 동일 공항 비중의 개선 수를 연결한다.','4.4 본문 후보','모형별 y축 범위가 다르며 규모의 인과 효과를 검정한 그림은 아니다.')
 tau=read(P/'postprocess/airport_threshold_sensitivity.csv');tau['structure']=tau.structure.astype(str);fig,axs=plt.subplots(1,4,figsize=(10.2,5),layout='constrained',sharey=True)
 for ax,t in zip(axs,[1e-8,.01,.05,.1]):
  z=tau[(tau.structure=='4')&np.isclose(tau.tau_pp,t,atol=1e-12)].set_index('model').loc[MODELS];left=np.zeros(11)
  for col,color,label in [('improved_pct','#398367','Improved'),('near_equal_pct','#d7d7d7','Near equal'),('worsened_pct','#b95057','Worsened')]:
   ax.barh(range(11),z[col],left=left,color=color,label=label);left+=z[col].to_numpy()
  assert np.allclose(left,100);ax.set(xlim=(0,100),title='Numerical tolerance' if t==1e-8 else f'Threshold {t:g} pp',xlabel='Airports (%)',yticks=range(11),yticklabels=[NAMES[m] for m in MODELS]);ax.set_ylim(10.6,-.6);ax.set_xticks([0,50,100])
 fig.legend(*axs[-1].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.035),ncol=3,frameon=False);fig.suptitle('Sensitivity of airport improvement coverage: two to four levels',fontsize=12)
 save('G06','threshold_coverage','τ별 공항 범주 비율',fig,tau,'세 범주의 합은 항상 100%. 4계층 대비를 네 임계값에서 비교한다.','ETS의 미세한 변화와 LSTM 등의 큰 변화를 구분한다.','부록 우선','τ는 민감도 기준이며 운영상 중요도나 통계적 유의성 기준이 아니다.')
 fig,axs=panels(11)
 for ax,m in zip(axs,MODELS):
  z=paired[(paired.model==m)&(paired.structure=='4')];lo=min(z.base2_bias.min(),z.bias_pct.min(),0);hi=max(z.base2_bias.max(),z.bias_pct.max(),0);pad=max((hi-lo)*.07,.01)
  ax.scatter(z.base2_bias,z.bias_pct,c=z.volume_group,cmap='viridis',s=16,vmin=0,vmax=2,alpha=.8);ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad],'--',color='.5',lw=.8);ax.axhline(0,color='.6',lw=.5);ax.axvline(0,color='.6',lw=.5);ax.set(title=NAMES[m],xlabel='Two-level bias (%)',ylabel='Four-level bias (%)',xlim=(lo-pad,hi+pad),ylim=(lo-pad,hi+pad));clean(ax)
 fig.legend(handles=[Line2D([0],[0],marker='o',color=plt.get_cmap('viridis')(v/2),ls='',label=l) for v,l in enumerate(['Low volume','Medium volume','High volume'])],loc='lower center',bbox_to_anchor=(.5,-.025),ncol=3,title='Training-period volume groups',frameon=False);fig.suptitle('Changes in airport-level signed bias',fontsize=12)
 save('G07','airport_bias_plane','공항별 편향 변화',fig,paired[paired.structure=='4'],'예측−실제의 정규화 편향을 2계층과 4계층에서 비교한다.','과대·과소예측의 방향과 크기 변화를 살펴본다.','사례·부록','bias_pct의 부호와 단위는 WAPE 개선량과 다르며 편향 감소가 WAPE 감소와 같지 않다.')
 remaining()

def remaining():
 # G08: common scale across the three explicitly defined changes.
 reps=['ets_ana_weekly','xgboost','linear'];whole=cal[cal.lead.isin(['common-h1','all'])]
 vals=np.array([[[whole[(whole.model==m)&(whole.condition==c)].iloc[0][v] for c in COND] for m in reps] for v in ['airport','europe','A_pp']],float)
 assert vals.shape==(3,3,4);lim=np.max(np.abs(vals));fig,axs=plt.subplots(1,3,figsize=(10.6,3.9),layout='constrained')
 for ax,v,title in zip(axs,vals,['Airport gain','Sample total gain','Difference in gains A']):
  im=ax.imshow(v,cmap=CMAP,norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect='auto')
  for i in range(3):
   for j in range(4):ax.text(j,i,f'{v[i,j]:+.3f}',ha='center',va='center',fontsize=9,color='white' if abs(v[i,j])>.7*lim else '#222222')
  ax.set(xticks=range(4),xticklabels=[CN[c] for c in COND],yticks=range(3),yticklabels=[NAMES[m] for m in reps],title=title,xlabel='Calibration origins / weighting');ax.tick_params(axis='both',length=0)
 fig.colorbar(im,ax=axs,label='WAPE change (pp)',shrink=.7);fig.suptitle('Sensitivity to reconciliation estimation: two to four levels',fontsize=12)
 save('G08','calibration_heatmap','보정 설정의 수준별 효과',fig,whole,'각 셀은 전체 28일 평가의 2→4 개선량. 열은 48/330 원점과 h1/구간별 행렬 조합.','Linear의 부호 전환과 XGBoost의 공항–총계 상충이 나타난다.','4.5 본문','h1은 가중행렬 추정 시차. 행 수 증가를 독립 정보 증가로 해석하지 않는다.')
 # G09: compute all h1 conditions by horizon from fixed matrices; band results are already saved.
 bins=[('1-7',0,7),('8-14',7,14),('15-21',14,21),('22-28',21,28)];hd=[]
 for m in reps:
  for c in ['weekly-bands','daily-bands']:
   for label,lo,hi in bins:
    row=cal[(cal.model==m)&(cal.condition==c)&(cal.lead==label)].iloc[0]
    for l in ['airport','europe']:hd.append(dict(model=m,condition=c,lead=label,level=l,gain_pp=row[l]))
  with npz(BASE/f'test/{m}/forecasts.npz') as z:y=z['actual'].astype(float);base=z['base__Unreconciled'].astype(float)
  for c in ['weekly-h1','daily-h1']:
   metrics={}
   for k in ['2','4']:
    with npz(D/f'{m}_{c}_{k}_common-h1_matrix.npz') as z:ix=z['node_indices'];proj=z['P']
    pred=base[:,:,ix]@proj.T
    for l in ['airport','europe']:
     loc=np.flatnonzero(levels[ix]==l);yy=y[:,:,ix[loc]];pp=pred[:,:,loc];metrics[(k,l,'all')]=100*np.abs(yy-pp).sum()/yy.sum()
     for label,lo,hi in bins:metrics[(k,l,label)]=100*np.abs(yy[:,lo:hi]-pp[:,lo:hi]).sum()/yy[:,lo:hi].sum()
   row=cal[(cal.model==m)&(cal.condition==c)].iloc[0]
   for l in ['airport','europe']:
    assert abs(metrics[('2',l,'all')]-metrics[('4',l,'all')]-row[l])<1e-8
    for label,lo,hi in bins:hd.append(dict(model=m,condition=c,lead=label,level=l,gain_pp=metrics[('2',l,label)]-metrics[('4',l,label)]))
 hd=pd.DataFrame(hd);assert len(hd)==96
 fig,axs=plt.subplots(3,2,figsize=(8.2,7.5),layout='constrained')
 for i,m in enumerate(reps):
  for j,l in enumerate(['airport','europe']):
   ax=axs[i,j]
   for c in COND:
    z=hd[(hd.model==m)&(hd.condition==c)&(hd.level==l)].set_index('lead').loc[[b[0] for b in bins]];ax.plot(range(4),z.gain_pp,marker='o',ms=3,color=CC[c],label=c)
   zero(ax);ax.set(title=NAMES[m]+' / '+LEVEL[l],xticks=range(4),xticklabels=[b[0] for b in bins],xlabel='Forecast horizon (days)',ylabel='Gain (pp)');clean(ax)
 fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.025),ncol=4,frameon=False);fig.suptitle('Horizon profiles of the hierarchy gain',fontsize=12)
 save('G09','horizon_gain_profiles','시차 구간별 보정 효과',fig,hd,'같은 모형·수준에서 네 설정의 2→4 개선량을 네 시차 구간으로 비교한다.','장기 시차에서 설정 차이가 커지거나 부호가 바뀌는지 확인한다.','4.5 보완·부록','h1 조건도 각 시차 구간의 예측으로 새로 집계했다. 오차막대는 추가 추론 없이 붙이지 않았다.')
 CHECKS['horizon_profiles_h1_all_horizon_gains_reproduced']=True
 fig,axs=plt.subplots(3,2,figsize=(8.2,7.4),layout='constrained');ad=[]
 for i,m in enumerate(reps):
  for j,metric in enumerate(['shrinkage_intensity','condition_number']):
   ax=axs[i,j]
   for c in COND:
    zs=[]
    for k in ['2']+STRUCT:
     v=audit[(audit.model==m)&(audit.condition==c)&(audit.structure.astype(str)==k)][metric];assert len(v) in [1,4];zs.append((v.median(),v.min(),v.max()))
     ad.append(dict(model=m,condition=c,structure=k,metric=metric,median=v.median(),minimum=v.min(),maximum=v.max()))
    v=np.array(zs);ax.plot(range(4),v[:,0],'-o',ms=3,color=CC[c],label=c);ax.fill_between(range(4),v[:,1],v[:,2],color=CC[c],alpha=.1)
   ax.set(title=NAMES[m],xticks=range(4),xticklabels=[SN[k] for k in ['2']+STRUCT],ylabel='Shrinkage intensity' if j==0 else 'Condition number');clean(ax)
   if j==1:ax.set_yscale('log')
 axs[0,0].legend(fontsize=6);fig.suptitle('Weight-estimation diagnostics across structures',fontsize=12)
 save('G10','estimation_diagnostics','보정행렬 추정 진단',fig,pd.DataFrame(ad),'선은 같은 설정의 행렬 특성. 구간별 설정의 음영은 네 시차 행렬의 min–max.','구조·추정 설정에 따라 축소 강도와 수치 조건이 변한다.','진단 부록','음영은 신뢰구간이 아니다. 조건수만으로 예측 품질을 판단하지 않는다.')
 # Include actual points and the fixed baseline in the random plotting exports.
 random_plot=rnd.merge(actual[['model','structure','level','actual_wape']],on=['model','structure','level'],validate='many_to_one')
 two_reference=actual[actual.structure=='2'][['model','level','actual_wape']].rename(columns={'actual_wape':'fixed_two_level_wape'})
 random_plot=random_plot.merge(two_reference,on=['model','level'],validate='many_to_one')
 # G11 and publication-size subset variants.
 def random_panels(ms):
  fig,axs=plt.subplots(len(ms),2,figsize=(8.2,2.05*len(ms)+.55),layout='constrained',squeeze=False);rng=np.random.default_rng(20261112)
  for i,m in enumerate(ms):
   for j,l in enumerate(['airport','europe']):
    ax=axs[i,j]
    for pos,k in enumerate(STRUCT):
     z=rnd[(rnd.model==m)&(rnd.structure==k)&(rnd.level==l)].wape_pct.to_numpy();assert len(z)==30
     box=ax.boxplot([z],positions=[pos],widths=.42,patch_artist=True,showfliers=False,manage_ticks=False,medianprops={'color':'#222222','linewidth':1},boxprops={'facecolor':SC[k],'alpha':.17},whiskerprops={'color':SC[k]},capprops={'color':SC[k]})
     ax.scatter(pos+rng.uniform(-.16,.16,len(z)),z,s=10,color=SC[k],alpha=.7,zorder=2)
     a=actual[(actual.model==m)&(actual.structure==k)&(actual.level==l)].actual_wape.iloc[0];ax.scatter(pos,a,color='black',s=58,marker='*',zorder=5)
    fixed=actual[(actual.model==m)&(actual.structure=='2')&(actual.level==l)].actual_wape.iloc[0];ax.axhline(fixed,color='.45',ls='--',lw=.8)
    ax.set(title=NAMES[m]+' / '+LEVEL[l],xticks=range(3),xticklabels=[SN[k] for k in STRUCT],ylabel='WAPE (%)');clean(ax)
  axs[0,0].legend(handles=[Line2D([0],[0],marker='*',color='black',ls='',ms=8,label='Actual grouping'),Line2D([0],[0],marker='o',color='.5',ls='',ms=4,label='Random grouping'),Line2D([0],[0],color='.45',ls='--',label='Fixed 2-level')],fontsize=6)
  fig.suptitle('Geographic versus matched random hierarchies',fontsize=12);return fig
 ms=['ets_ana_weekly','xgboost','lstm','linear','nlinear']
 save('G11','geographic_random_all','실제–무작위 계층 전체 분포',random_panels(ms),random_plot,'구조마다 무작위 30개 점·상자·실제 구성의 별과 고정 2계층 기준선을 표시한다.','실제 지리적 구성이 항상 더 낮은 오차를 주지 않으며 결과 분포도 모형별로 다르다.','전체 검토본·부록','전체 5모형본은 세로로 길다. 본문에는 M02, 나머지 두 모형은 S01을 사용하면 읽기 쉽다. 2계층 반복 순위는 사용하지 않는다.')
 save('M02','geographic_random_cases','지리적 대조의 본문 사례',random_panels(['xgboost','linear','nlinear']),random_plot[random_plot.model.isin(['xgboost','linear','nlinear'])],'G11 중 XGBoost·Linear·NLinear의 여섯 패널.','실제 구조의 이점·혼합 결과·불이익 사례를 함께 보여준다.','4.6 본문','G11의 배치 대안이며 추가 실험이 아니다.')
 save('S01','geographic_random_other_models','지리적 대조의 나머지 모형',random_panels(['ets_ana_weekly','lstm']),random_plot[random_plot.model.isin(['ets_ana_weekly','lstm'])],'G11 중 ETS·LSTM의 네 패널.','본문에 없는 모형 결과도 같은 형식으로 공개한다.','부록','M02와 함께 다섯 모형 전체를 제공할 수 있다.')
 rp=[]
 for (m,cond),z in rnd.groupby(['model','condition']):
  for k in STRUCT:
   d={l:float(z[(z.structure=='2')&(z.level==l)].wape_pct.iloc[0]-z[(z.structure==k)&(z.level==l)].wape_pct.iloc[0]) for l in ['airport','europe']}
   rp.append(dict(model=m,repeat=cond,structure=k,airport=d['airport'],total=d['europe']))
 rp=pd.DataFrame(rp);assert len(rp)==5*30*3
 for level,col in [('airport','actual_airport_gain'),('europe','actual_total_gain')]:
  ref=actual[actual.level==level].copy();fixed=ref[ref.structure=='2'].set_index('model').actual_wape
  ref[col]=ref.model.map(fixed)-ref.actual_wape
  rp=rp.merge(ref[['model','structure',col]],on=['model','structure'],validate='many_to_one')
 fig,axs=plt.subplots(3,3,figsize=(8.6,7.6),layout='constrained')
 for i,m in enumerate(['xgboost','linear','nlinear']):
  for j,k in enumerate(STRUCT):
   ax=axs[i,j];z=rp[(rp.model==m)&(rp.structure==k)];ax.scatter(z.airport,z.total,s=15,color=SC[k],alpha=.7)
   def g(l):
    z=actual[(actual.model==m)&(actual.level==l)].set_index('structure');return z.loc['2','actual_wape']-z.loc[k,'actual_wape']
   ax.scatter(g('airport'),g('europe'),s=65,marker='*',color='black',zorder=5);lo=min(z.airport.min(),z.total.min(),g('airport'),g('europe'),0);hi=max(z.airport.max(),z.total.max(),g('airport'),g('europe'),0);pad=max((hi-lo)*.08,.005);ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad],'--',lw=.6,color='.5');ax.axhline(0,lw=.5,color='.6');ax.axvline(0,lw=.5,color='.6');ax.set(xlim=(lo-pad,hi+pad),ylim=(lo-pad,hi+pad),title=NAMES[m]+' / '+SN[k],xlabel='Airport gain (pp)',ylabel='Sample total gain (pp)');clean(ax)
 fig.legend(handles=[Line2D([0],[0],marker='o',color='.5',ls='',label='Random grouping'),Line2D([0],[0],marker='*',color='black',ls='',ms=8,label='Actual grouping'),Line2D([0],[0],color='.5',ls='--',label='Equal gains')],loc='lower center',bbox_to_anchor=(.5,-.025),ncol=3,frameon=False);fig.suptitle('Joint gains under matched random groupings',fontsize=12)
 save('G12','random_joint_gains','무작위 배치의 수준별 공동 효과',fig,rp,'각 점은 같은 무작위 배치의 Airport·Sample total 개선량, 별은 실제 구성.','배치에 따라 공항–총계 손익 관계도 달라진다.','4.6 보완·부록','패널은 대표 3모형, 데이터 CSV는 다섯 모형을 포함한다. 30배치를 150개 독립 공항 표본으로 해석하지 않는다.')
 summary=[]
 for (m,k,l),z in rnd[rnd.structure!='2'].groupby(['model','structure','level']):
  a=actual[(actual.model==m)&(actual.structure==k)&(actual.level==l)].iloc[0];count=int((z.wape_pct<=a.actual_wape).sum());assert abs(count/30-a.fraction_random_wape_le_actual)<1e-10
  summary.append(dict(model=m,structure=k,level=l,actual_wape=a.actual_wape,random_median=z.wape_pct.median(),actual_advantage_pp=z.wape_pct.median()-a.actual_wape,random_le_actual=count,repetitions=30))
 summ=pd.DataFrame(summary);fig,axs=plt.subplots(1,2,figsize=(8.3,4.5),layout='constrained');limit=max(abs(summ.actual_advantage_pp))
 for ax,l in zip(axs,['airport','europe']):
  arr=summ[summ.level==l].pivot(index='model',columns='structure',values='actual_advantage_pp').loc[ms,STRUCT].to_numpy();im=ax.imshow(arr,cmap=CMAP,norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),aspect='auto')
  for i,m in enumerate(ms):
   for j,k in enumerate(STRUCT):
    z=summ[(summ.model==m)&(summ.structure==k)&(summ.level==l)].iloc[0];ax.text(j,i,f'{z.actual_advantage_pp:+.3f}\n{int(z.random_le_actual)}/30',ha='center',va='center',fontsize=8,color='white' if abs(z.actual_advantage_pp)>.7*limit else '#222222')
  ax.set(xticks=range(3),xticklabels=[SN[k] for k in STRUCT],yticks=range(5),yticklabels=[NAMES[m] for m in ms],title=LEVEL[l]);ax.tick_params(length=0)
 fig.colorbar(im,ax=axs,label='Random median minus actual WAPE (pp)',shrink=.8);fig.suptitle('Actual grouping relative to the random hierarchy distribution',fontsize=12)
 save('G13','geographic_summary','지리적 구성의 상대적 위치 요약',fig,summ,'색·첫 숫자는 무작위 중앙값−실제 WAPE, 둘째 숫자는 실제보다 같거나 좋은 무작위 반복 수/30.','양수(초록)는 실제 구성이 중앙값보다 낮은 오차. 모형·구조별 방향이 다르다.','4.6 전체 요약·부록','색 방향을 다른 개선량 그림과 통일했다. 최초 제안의 actual−median과 부호가 반대임을 명시한다. 반복 비율은 p값이 아니다.')
 # G14: recover matching calibration actuals from saved dense cache, no raw loader or model fitting.
 with npz(BASE/'base/xgboost/candidate_0/calibration.npz') as z:cp=z['prediction'];ids=z['ids']
 cy=np.empty_like(cp,dtype=float)
 for l in ['airport','state','region','europe']:
  with npz(ROOT/f'outputs/atm_feedback2_dense_20261111/cache/dense/xgboost/{l}/by_seed.npz') as z:
   loc=np.flatnonzero(levels==l);assert np.array_equal(z['nodes'].astype(str),hist['nodes'][loc].astype(str));lookup={int(v):i for i,v in enumerate(z['ids'])};take=np.array([lookup[int(v)] for v in ids]);cy[:,:,loc]=z['actual'][take]
 assert np.array_equal(cy[:,:,hist['bottom_indices']].sum(2),cy[:,:,np.flatnonzero(levels=='europe')[0]])
 qq=[]
 for l in ['state','region']:
  for j in np.flatnonzero(levels==l):
   members=hist['bottom_indices'][hist['summing_matrix'][j].astype(bool)]
   for scope,sl in [('h=1',slice(0,1)),('h=1-28',slice(None))]:
    yy=cy[:,sl,j];direct=cp[:,sl,j];bottomsum=cp[:,sl,members].sum(2)
    dw=100*np.abs(direct-yy).sum()/yy.sum();bw=100*np.abs(bottomsum-yy).sum()/yy.sum()
    if scope=='h=1-28':
     old=quality[(quality.model=='xgboost')&(quality.level==l)&(quality.node==str(hist['nodes'][j]))].iloc[0];assert abs(dw-old.direct_wape)<1e-8 and abs(bw-old.bottom_sum_wape)<1e-8
    qq.append(dict(model='xgboost',level=l,node=str(hist['nodes'][j]),scope=scope,direct_wape=dw,bottom_sum_wape=bw,corr_direct_bottom_sum=np.corrcoef((direct-yy).ravel(),(bottomsum-yy).ravel())[0,1]))
 qq=pd.DataFrame(qq);fig,axs=plt.subplots(1,2,figsize=(8.2,4.3),layout='constrained')
 for ax,l in zip(axs,['state','region']):
  q=qq[qq.level==l];lim=max(q.direct_wape.max(),q.bottom_sum_wape.max())*1.08;ax.plot([0,lim],[0,lim],'--',color='.5',lw=.8)
  for scope,c,mark in [('h=1','#cc8844','o'),('h=1-28','#4477aa','x')]:
   z=q[q.scope==scope];ax.scatter(z.bottom_sum_wape,z.direct_wape,s=30,marker=mark,color=c,label=scope,alpha=.85)
   if l=='region' and scope=='h=1-28':
    for _,v in z.iterrows():ax.annotate(v.node.replace('ECAC ',''),(v.bottom_sum_wape,v.direct_wape),xytext=(3,3),textcoords='offset points',fontsize=7)
  ax.set(xlim=(0,lim),ylim=(0,lim),xlabel='Summed airport forecast WAPE (%)',ylabel='Direct intermediate forecast WAPE (%)',title='State (27 nodes)' if l=='state' else 'Region (4 nodes)');ax.legend(fontsize=7);clean(ax)
 fig.suptitle('XGBoost calibration forecast quality: direct versus summed',fontsize=12)
 save('G14','intermediate_forecast_quality','중간 직접 예측과 공항 합산 예측의 품질',fig,qq,'대각선 아래는 직접 중간 예측의 오차가 더 작음. h1과 전체 28시차를 구분.','국가·지역 예측의 품질을 동일한 노드 내에서 비교한다.','XGBoost 본문 설명 후보','h1 자료를 저장된 실제값·원래 calibration 예측에서 새로 후처리했다. 기존 전체 시차 WAPE를 재현했다. 낮은 직접 오차가 결합 이득을 보장하지 않는다.')
 CHECKS['case_calibration_all_horizon_quality_reproduced']=True
 cd=read(P/'postprocess/case_dates.csv');cd['structure']=cd.structure.astype(str);m='xgboost';oid=int(sorted(cd[cd.model==m].origin_id.unique())[1]);z=cd[(cd.model==m)&(cd.origin_id==oid)].copy();sizes=paired[(paired.model==m)&(paired.structure=='4')][['airport','historical_mean']].sort_values(['historical_mean','airport']);order=sizes.airport.tolist()
 fig,axs=plt.subplots(4,1,figsize=(8.5,7.6),layout='constrained',sharex=True,sharey=True)
 bal=read(P/'postprocess/target_error_balance.csv')
 for ax,k in zip(axs,['2']+STRUCT):
  v=z[z.structure==k].set_index('airport').loc[order];err=v.signed_error.to_numpy();ax.bar(range(71),err,color=np.where(err>=0,'#b95057','#4477aa'),width=.8);zero(ax);ae=abs(err).sum();net=abs(err.sum());b=bal[(bal.model==m)&(bal.structure.astype(str)==k)&(bal.origin_id==oid)&(bal.lead==1)].iloc[0];assert abs(ae-b.absolute_error)<1e-8 and abs(net-b.aggregate_abs_error)<1e-8
  ax.set_title(SN[k],loc='left');ax.set_ylabel('Signed error\n(movements)');ax.text(.99,.95,f'Sum |error| = {ae:,.0f}; |sum error| = {net:,.0f}',ha='right',va='top',transform=ax.transAxes,fontsize=8)
 ticks=np.linspace(0,70,8).astype(int);axs[-1].set(xticks=ticks,xticklabels=[order[i] for i in ticks],xlabel='Airports ordered by training-period mean movements')
 fig.legend(handles=[Line2D([0],[0],color='#b95057',lw=4,label='Positive error: overforecast'),Line2D([0],[0],color='#4477aa',lw=4,label='Negative error: underforecast')],loc='lower center',bbox_to_anchor=(.5,-.025),ncol=2,frameon=False);target=str(dates[oid].date());z['target_date']=target;fig.suptitle(f'XGBoost error balance: target {target}, horizon 1',fontsize=12)
 save('G15','case_signed_errors','동일 예측 시점의 공항 오차 상쇄',fig,z,'같은 대상일·h1·공항 순서로 네 구조의 signed error를 비교한다.','공항 오차 절대합과 오차 합의 절댓값 사이의 차이를 실제 예시로 읽는다.','설명 패널·부록','기존 고정 사례 원점 중 시간상 중앙 원점을 사용했다. 한 날짜로 전체 기간 메커니즘을 확정하지 않는다. 순서상 일부 공항 코드만 축에 표시했다.')
 # G16: each issued-origin contribution is normalized by the same full-sample denominator.
 cumulative=[];fig,axs=panels(11)
 for ax,m in zip(axs,MODELS):
  b=orig[(orig.model==m)&(orig.structure=='2')].sort_values('origin_id').set_index('origin_id');k=orig[(orig.model==m)&(orig.structure=='4')].set_index('origin_id').loc[b.index];assert len(b)==166
  da=100*((b.positive_error+b.negative_error)-(k.positive_error+k.negative_error))/den;dc=100*(k.cancelled_absolute_error-b.cancelled_absolute_error)/den
  g=gains.set_index('model').loc[m];assert abs(da.sum()-g.airport)<1e-10 and abs(dc.sum()-g.A)<1e-10
  dt=pd.to_datetime(b.first_target)
  for v,c,label in [(da,COL_A,'Airport'),(dc,COL_C,'Cancellation'),(da+dc,'black','Sample total')]:ax.plot(dt,v.cumsum(),color=c,lw=1,label=label)
  zero(ax);ax.set(title=NAMES[m],ylabel='Cumulative contribution (pp)');ax.tick_params(axis='x',rotation=35);ax.xaxis.set_major_locator(matplotlib.dates.YearLocator());ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%Y'));clean(ax)
  cumulative.extend([dict(model=m,origin_id=int(i),first_target=str(d.date()),airport_contribution=float(a),cancellation_contribution=float(c),airport_cumulative=float(sa),cancellation_cumulative=float(sc),total_cumulative=float(sa+sc)) for i,d,a,c,sa,sc in zip(b.index,dt,da,dc,da.cumsum(),dc.cumsum())])
 axs[0].legend(fontsize=6);fig.suptitle('When the two-to-four-level gains accumulate',fontsize=12)
 save('G16','cumulative_gain_accounting','평가 원점별 누적 개선 분해',fig,pd.DataFrame(cumulative),'각 발행 원점의 28개 시차 기여를 전체 평가 공통 분모로 정규화한 뒤 누적.','이득·손실이 어느 시기에 쌓이는지 설명한다.','시간적 설명 부록','끝점은 전체 평가 Δ·A와 일치한다. 원점 중첩을 독립 날짜 표본이나 단절 검정으로 해석하지 않는다.')
 CHECKS['all_cumulative_endpoints_match_full_evaluation']=True
 # G17: incidence and concentration, not the benefit achievable by clipping.
 neg['error_share_pct']=np.where(neg.total_abs_error>0,100*neg.negative_abs_error/neg.total_abs_error,0)
 fig,axs=plt.subplots(2,2,figsize=(8.1,6),layout='constrained');methodcolors={'Unreconciled':'#777777','Bottom-Up':'#cc9944','OLS':'#b95057','WLS':'#4477aa','MinT-S':'#448866'}
 for ax,l in zip(axs.flat,['airport','state','region','europe']):
  z=neg[(neg.level==l)&(neg.negative_count>0)]
  for method,c in methodcolors.items():
   v=z[z.method==method];ax.scatter(v.negative_pct,v.error_share_pct,s=19,alpha=.65,color=c,label='Base' if method=='Unreconciled' else method)
  for _,v in z.nlargest(2,'negative_pct').iterrows():ax.annotate(NAMES[v.model]+' / '+str(v.structure),(v.negative_pct,v.error_share_pct),xytext=(3,3),textcoords='offset points',fontsize=6)
  
  if z.empty:ax.text(.5,.5,'No negative forecasts',ha='center',va='center',transform=ax.transAxes)
  ax.set(title=LEVEL.get(l,l.title()),xlabel='Negative forecast rate (%)',ylabel='Error at negative forecasts (%)');clean(ax)
 axs[0,0].legend(fontsize=6);fig.suptitle('Negative forecasts: incidence and error concentration',fontsize=12)
 save('G17','negative_forecast_diagnostics','음수 예측 발생과 오차 비중',fig,neg,'x=음수 예측 비율, y=음수 위치의 절대오차 비중. 비영점 사례만 점으로 표시.','방법별 발생 정도와 오차가 집중되는 정도를 함께 점검한다.','진단 부록','원자료 CSV에는 0인 경우도 모두 포함한다. y는 clipping으로 줄일 수 있는 오차 비중이 아니다.')
 # G18: mean signed incremental correction and paired airport gain.
 ca=case[case.level=='airport'].copy();bb=ca[ca.structure=='2'][['model','node','mean_adjustment','error_gain_pp']].rename(columns={'mean_adjustment':'two_mean_adjustment','error_gain_pp':'two_error_gain_pp'})
 zz=ca[ca.structure.isin(STRUCT)].merge(bb,on=['model','node'],validate='many_to_one');zz['mean_incremental_adjustment']=zz.mean_adjustment-zz.two_mean_adjustment;zz['gain_2_to_k_pp']=zz.error_gain_pp-zz.two_error_gain_pp
 zz=zz.merge(paired[['model','structure','airport','volume_group','historical_mean','gain_pp']],left_on=['model','structure','node'],right_on=['model','structure','airport'],validate='one_to_one');assert np.allclose(zz.gain_2_to_k_pp,zz.gain_pp,atol=1e-10)
 fig,axs=plt.subplots(3,3,figsize=(8.6,7.7),layout='constrained')
 for i,m in enumerate(['ets_ana_weekly','xgboost','lstm']):
  for j,k in enumerate(STRUCT):
   ax=axs[i,j];v=zz[(zz.model==m)&(zz.structure==k)];ax.scatter(v.mean_incremental_adjustment,v.gain_2_to_k_pp,c=v.volume_group,cmap='viridis',vmin=0,vmax=2,s=15,alpha=.8);ax.axhline(0,lw=.5,color='.5');ax.axvline(0,lw=.5,color='.5');ax.set(title=NAMES[m]+' / '+SN[k],xlabel='Mean prediction change\n(movements)',ylabel='Airport gain (pp)');clean(ax)
 fig.legend(handles=[Line2D([0],[0],marker='o',color=plt.get_cmap('viridis')(v/2),ls='',label=l) for v,l in enumerate(['Low volume','Medium volume','High volume'])],loc='lower center',bbox_to_anchor=(.5,-.025),ncol=3,title='Training-period volume groups',frameon=False);fig.suptitle('Incremental airport corrections and accuracy changes',fontsize=12)
 save('G18','incremental_corrections','추가 보정량과 공항별 정확도',fig,zz,'2계층에서 확장했을 때의 평균 예측 변화와 공항 WAPE 개선량을 짝지어 표시.','예측 배분 변화와 해당 공항의 손익을 연결한다.','XGBoost 사례·부록','x는 signed mean 변화다. 평균 절대 변화량이 아니다. Base 대비 이득을 그대로 쓰지 않고 2계층 기준으로 변환했다.')
 CHECKS['incremental_case_gains_match_airport_pairs']=True
 CHECKS['plotting_exports_include_interval_types_actual_points_and_baselines']=True
 finish()
def finish():
 # Contact sheets link the complete figure set without modifying any manuscript assets.
 sheets=[]
 for start in range(0,len(RECORDS),6):
  batch=RECORDS[start:start+6];fig,axs=plt.subplots(3,2,figsize=(10,11),layout='constrained')
  for ax in axs.flat:ax.axis('off')
  for ax,r in zip(axs.flat,batch):
   ax.imshow(plt.imread(OUT/'png'/f"{r['stem']}.png"));ax.set_title(r['id']+'  '+r['stem'].split('_',1)[1].replace('_',' '),fontsize=9)
  name=f'contact_{start//6+1:02}.png';fig.savefig(OUT/'previews'/name,dpi=150,bbox_inches='tight');plt.close(fig);sheets.append(name)
 for r in RECORDS:
  for sub,ext in [('pdf','pdf'),('png','png'),('data','csv')]:
   f=OUT/sub/(r['stem']+'.'+ext);assert f.is_file() and f.stat().st_size>0
  from PIL import Image
  with Image.open(OUT/'png'/(r['stem']+'.png')) as img:img.verify()
 assert {r['id'] for r in RECORDS if r['id'].startswith('G')}=={f'G{i:02}' for i in range(1,19)}
 source_map={
  'G01':['outputs/atm_feedback2_20261111/postprocess/cancellation.csv'],
  'G02':['outputs/atm_feedback2_20261111/inference/A_simultaneous_intervals.csv','outputs/atm_level_gain_contrast_20261111/level_gain_contrast.csv'],
  'G03':['outputs/atm_feedback2_20261111/postprocess/cancellation.csv'],
  'G04':['outputs/atm_feedback2_20261111/postprocess/airport_bias.csv'],
  'G05':['outputs/atm_feedback2_20261111/postprocess/airport_bias.csv'],
  'G06':['outputs/atm_feedback2_20261111/postprocess/airport_threshold_sensitivity.csv'],
  'G07':['outputs/atm_feedback2_20261111/postprocess/airport_bias.csv'],
  'G08':['outputs/atm_feedback2_dense_20261111/sensitivity/A_sensitivity.csv'],
  'G09':['outputs/atm_feedback2_dense_20261111/sensitivity/A_sensitivity.csv','outputs/atm_feedback2_dense_20261111/sensitivity'],
  'G10':['outputs/atm_feedback2_dense_20261111/sensitivity/estimation_audit.csv'],
  'G11':['outputs/atm_feedback2_random_5models_R30_20261111/random/random_metrics.csv','outputs/atm_feedback2_random_5models_R30_20261111/random/actual_vs_random.csv'],
  'G12':['outputs/atm_feedback2_random_5models_R30_20261111/random/random_metrics.csv'],
  'G13':['outputs/atm_feedback2_random_5models_R30_20261111/random/random_metrics.csv','outputs/atm_feedback2_random_5models_R30_20261111/random/actual_vs_random.csv'],
  'G14':['outputs/atm_feedback2_20261111/cases/calibration_error_relations.csv','outputs/prospective_atm_selected_12_combined/base/xgboost/candidate_0/calibration.npz','outputs/atm_feedback2_dense_20261111/cache/dense/xgboost'],
  'G15':['outputs/atm_feedback2_20261111/postprocess/case_dates.csv','outputs/atm_feedback2_20261111/postprocess/target_error_balance.csv'],
  'G16':['outputs/atm_feedback2_20261111/postprocess/origin_cancellation.csv','outputs/prospective_atm_selected_12_combined/test/ets_ana_weekly/forecasts.npz'],
  'G17':['outputs/atm_feedback2_20261111/postprocess/negative_diagnostics.csv'],
  'G18':['outputs/atm_feedback2_20261111/cases/test_adjustments.csv','outputs/atm_feedback2_20261111/postprocess/airport_bias.csv']}
 source_map['M01']=source_map['G01']+source_map['G02'];source_map['M02']=source_map['G11'];source_map['S01']=source_map['G11']
 for r in RECORDS:r['sources']=source_map[r['id']]
 report=dict(status='passed',generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),versions=dict(numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__),candidate_figures=18,additional_layout_variants=3,total_figure_versions=len(RECORDS),checks=CHECKS,training_performed=False,projections_reestimated=False,manuscript_modified=False,tex_compiled=False,source_sha256=SOURCES,figures=RECORDS)
 (OUT/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 (OUT/'figure_manifest.csv').write_text(pd.DataFrame([{k:r[k] for k in ['id','stem','title','placement']} for r in RECORDS]).to_csv(index=False))
 lines=['# 피드백2 결과 그림 설명서','','작성일: 2026-11-12. 실제 완료 결과에서 만든 그림 18종과 배치 대안 3종, 총 21버전이다. 각 버전의 벡터 PDF·PNG·plotting CSV를 함께 제공한다.','','## 빠르게 확인하기','']
 for i,name in enumerate(sheets,1):lines.append(f'- [미리보기 {i}](feedback2_figures_20261112/previews/{name})')
 lines += ['','## 본문 우선 사용안','','| 위치 | 권장 파일 | 역할 |','|---|---|---|','| 4.3 | M01 | 두 수준의 개선량과 A의 공동 불확실성 |','| 4.4 | G04 또는 G05 | 개별 공항의 이득 분포·규모 |','| 4.5 | G08 | 보정 설정에 따른 방향 전환 |','| 4.6 | M02, 전체 요약은 G13 | 실제–무작위 대조 |','| XGBoost 설명 | G14, 보완 G18 | 중간 입력 품질과 추가 보정량 |','','G01·G02는 M01의 단독 배치 대안이다. G11 전체본은 검토용으로 길게 구성했고, 논문에서는 M02와 S01로 나누면 읽기 쉽다. G06·G09는 부록 우선순위가 높다.','','## 공통 해석','','- 개선량은 같은 모형의 2계층 WAPE에서 확장 구조의 WAPE를 뺀 값이며 단위는 pp다. 양수는 개선이다.','- A는 총계 개선량−공항 개선량이다. 양수 A와 총계 자체의 개선은 서로 다른 판단이다.','- C는 공항 WAPE−총계 WAPE이며 A=C4−C2다. G03은 산술적 분해 그림이다.','- 동시구간은 블록 8·4,000회·seed 20261111의 비학생화 max-absolute bootstrap 방식이다. G02의 회색 개별 구간은 기존 seed 20261106의 percentile 구간이다.','- 실제–무작위 비교는 동일한 30배치를 다섯 모형에 사용했다. 반복 순위는 p값이 아니다.','- 그래프의 Sample total은 기존 저장 데이터의 europe 노드를 뜻한다. 내부 ID는 재현을 위해 유지했다.','- 모델별 자유 축을 쓴 그림은 해당 항목에 명시한다. 점이나 꼬리를 임의로 잘라내지 않았다.','- 새 학습·보정행렬 추정 없이 저장된 예측·행렬·감사 자료를 후처리했다. 영문 원고와 기존 그림은 수정하지 않았다.','','## 그림별 읽는 법','']
 for r in RECORDS:
  stem=r['stem'];lines += [f"### {r['id']}. {r['title']}",'',f"[PNG 보기](feedback2_figures_20261112/png/{stem}.png) · [벡터 PDF](feedback2_figures_20261112/pdf/{stem}.pdf) · [재현 수치 CSV](feedback2_figures_20261112/data/{stem}.csv)",'',f"- **원자료:** "+' · '.join('['+Path(x).name+'](../../'+x+')' for x in r['sources']),f"- **읽는 법:** {r['reading']}",f"- **전달 메시지:** {r['interpretation']}",f"- **권장 배치:** {r['placement']}",f"- **해석·제작 조건:** {r['notes']}",'']
 lines += ['## 데이터 처리와 검증','','- 공항별 이득은 model·airport로 2계층과 확장 구조를 짝지어 계산했다. 33개 비교의 개선 공항 수·중앙값·IQR을 기존 감사 자료와 대조했다.','- 전체 평가에서 A=ΔC를 검산했다. G16의 누적 끝점도 전체 Δ·A와 대조했다.','- G09의 h1 조건을 시차별로 재집계하고 전체 28일 이득을 저장 결과와 대조했다. bands 결과는 완료된 요약에서 읽었다.','- G14는 저장된 dense cache의 실제값을 원래 48개 calibration 원점과 맞췄다. 기존 XGBoost 전체 28시차 direct·bottom-sum WAPE를 재현하고 h1 진단을 추가했다.','- G15의 대표 시점은 기존 사례 원점 세 개 중 시간상 중앙값이다. signed error 합계를 target_error_balance 자료와 대조했다.','- G18의 Base 대비 값을 2계층 대비로 변환하고 공항별 paired WAPE 이득과 대조했다.','- 모든 저장 데이터의 입력 해시, 생성 결과 목록과 검사 상태는 [validation.json](feedback2_figures_20261112/validation.json)에 기록했다.','- [그림 목록 CSV](feedback2_figures_20261112/figure_manifest.csv)와 [공항별 공통 plotting 자료](feedback2_figures_20261112/data/paired_airport_gains.csv)를 제공한다.','','## 재생성','','`/home/stevenpark00/miniconda3/envs/airport/bin/python scripts/build_atm_feedback2_figures.py`','','원자료·완료 실험 경로가 유지된 상태에서 실행한다. 실행하면 이 그림 폴더의 동일 이름 결과와 설명서를 갱신한다. LaTeX 컴파일은 수행하지 않는다. PDF/PNG는 실제 원고에 선택해 연결한 뒤 Overleaf에서 최종 크기와 위치를 확인한다.']
 lines += ['', '## 주요 그림의 영문 caption 초안', '',
  '**M01.** Gains from expanding the Airport–Sample total hierarchy to four levels. (a) Airport and sample-total WAPE gains, with zero-gain axes and the equal-gain diagonal. (b) Paired differences in gains, with individual percentile intervals and approximate simultaneous intervals for the 11-model family. The simultaneous intervals use eight-origin circular blocks and 4,000 replications.', '',
  '**G05.** Airport-specific gains from two to four levels against mean daily movements in 2016–2021. Each point represents an airport; colors indicate training-period volume groups. The horizontal axis is logarithmic and vertical ranges vary across model panels.', '',
  '**G08.** Sensitivity of two-to-four-level gains to reconciliation estimation. Columns combine 48 or 330 calibration origins with a common matrix estimated from one-day-ahead errors or matrices estimated separately for four horizon bands. All cells summarize the same 28-day evaluation forecasts. Values are percentage-point changes in WAPE.', '',
  '**M02.** Actual geographic groupings and 30 matched random groupings for XGBoost, Linear, and NLinear. Points show individual random results, boxes summarize their distributions, stars identify actual groupings, and dashed lines mark the fixed two-level reference. The random comparisons are descriptive.', '',
  '**G14.** XGBoost calibration forecast accuracy for direct State and Region forecasts versus summed airport forecasts. Circles use one-day-ahead errors and crosses use horizons 1–28 over the original 48 calibration origins. Points below the diagonal indicate lower WAPE for direct intermediate forecasts.', '']
 (ROOT/'docs/paper_ATM/feedback2_figures_guide_20261112.md').write_text('\n'.join(lines)+'\n')
 print(json.dumps({'status':'passed','figures':len(RECORDS),'guide':'docs/paper_ATM/feedback2_figures_guide_20261112.md'},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
