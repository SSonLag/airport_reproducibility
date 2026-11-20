#!/usr/bin/env python3
import os
os.environ['MPLCONFIGDIR']='/tmp/airport-matplotlib'
from pathlib import Path
import re,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path('docs/paper_economic_latex_2026-11-02');P=Path('outputs/statistical_validation_2026-11-02')
r=pd.read_csv(P/'refitted_projection_inference.csv')
cases=json.loads((D/'front_family_coverage.json').read_text())['sources'];front=pd.read_csv(D/'front_three_paths.csv')
colors=['#A6CEE3','#1F5A99','#F4A6A6','#B2182B'];rows=[]
for case,(_,v) in zip(cases,front.iterrows()):
 for contrast,path,control in [('econ_before','Econ','history'),('econ_after','Econ+Recon','history+Recon'),('recon_base','Recon','base')]:
  z=r[(r.model==case['model'])&(r.frequency==case['frequency'])&(r.block_length==(4 if case['frequency']=='daily' else 6))&(r.contrast==contrast)].iloc[0]
  rows.append({'Family':v.Family,'Model':v.Model,'Path':path,'Control':control,'Delta pp':z.delta_wape_pp,'CI low':z.ci95_low,'CI high':z.ci95_high})
intervals=pd.DataFrame(rows);intervals.to_csv(D/'front_intervals.csv',index=False)
def md(df):
 return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(f'{x:.4f}' if isinstance(x,float) else str(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))
for lang in ['ko','en']:
 p=D/f'manuscript_{lang}.md';s=p.read_text();s=re.sub(r'<!-- TABLE_HEAD_INFERENCE_START -->.*?<!-- TABLE_HEAD_INFERENCE_END -->',lambda m:'<!-- TABLE_HEAD_INFERENCE_START -->\n'+md(intervals)+'\n<!-- TABLE_HEAD_INFERENCE_END -->',s,flags=re.S)
 if lang=='ko':
  before='''표 2와 그림 2는 경제정보의 history 대비 추가효과를 보정 전후에 비교하고 Base 자체의 계층 보정 효과도 함께 제시한다. 행렬 재추정과 주 검정군의 Holm 보정을 포함하면 보정 전 Autoformer·ResNet-18의 감소는 각각 −0.7299%p와 −1.8729%p로 유의했다(보정 p=0.0108). 보정 후에는 추가 개선이 유의한 모형이 없었다. Autoformer의 보정 후 차이는 +0.8963%p, 95% 구간은 [−0.7855, 2.1316]이었고 ResNet-18은 +1.5979%p, [−3.5987, 7.5276]이었다. 따라서 두 모형의 개선이 보정 후 유의한 악화로 바뀌었다고 판단하기에는 불확실성이 크다. 구간은 개별 구간이며 전체 18개 모형의 유의성은 4.1의 검정군을 기준으로 판단한다.'''
  cap1='그림 1. 계열 대표 모형의 공항 Test WAPE. Base와 Recon은 연파랑·진파랑, Econ과 Econ+Recon은 연빨강·진빨강이며 값이 작을수록 정확하다. D/M은 일별/월별이다. 같은 모형 안에서 네 경로를 비교하며 월별 과업은 일별 순위와 별도로 해석한다.'
  cap2='그림 2. 왼쪽은 보정 전 경제정보의 history 대비 추가효과, 가운데는 보정 후 동일 비교, 오른쪽은 Base의 계층 보정 효과다. 점은 WAPE 차이(%p), 선은 paired block bootstrap의 개별 95% 구간이며 음수는 개선이다. 보정 비교는 반복마다 Test 공분산·행렬을 재추정했다. 빨강은 경제정보 비교, 파랑은 경제정보 없는 Base 보정 비교다.'
  notes={
   'THREE_PATHS':'표 1은 기존 정보 대조군과의 차이가 아닌 네 처리 경로의 절대 WAPE를 비교한다. 예를 들어 LightGBM은 Econ 8.1314%에서 결합 7.1558%로 감소하지만, ResNet-18은 Base 보정만 적용하면 19.7169%에서 37.5153%로 증가한다. 계층 보정의 효과도 입력 예측에 따라 다르므로 Econ+Recon이 Recon보다 낮은지만으로 경제정보의 추가 가치를 판단하지 않는다.',
   'OVERLAY_ALL':'표 3에서 Bias는 상수 잔차, History는 과거 운항량·예측 시점, Timing은 여기에 지표 관측연령을 추가한 대조군이다. GDP와 GDP+ESI는 해당 경제정보를 추가하고 30d는 가용성 지연을 30일로 늘린다. 이 표는 어떤 정보 단계에서 오차가 달라지는지 보여준다. 예를 들어 LSTM의 원형 대비 개선은 경제정보 없이 History만으로도 얻어지므로 경제정보의 추가 이득과 구별된다.',
   'FAMILY_ABSOLUTE':'표 4는 같은 평가 관측에서 MAE·RMSE·MAPE·MSE·WAPE를 함께 비교한다. MAE는 평균적인 절대 차이, RMSE는 큰 오차에 대한 민감도를 나타낸다. 운항 규모가 다른 공항을 합산한 지표이므로 아래의 노드별 상대지표와 함께 읽는다.',
   'FAMILY_RELATIVE':'표 5는 Base를 기준으로 MinT-S 적용 후의 상대지표만 제시한다. AveRel이 1 미만이면 노드별 오차 비율의 기하평균이 감소하며, MSESS는 양수일 때 개선이다. 정합성 오차는 집계 제약 충족 정도를 나타낸다. 정합성이 높아져도 정확도 개선이 보장되지는 않으므로 두 종류의 열을 구분해 읽는다.'}
 else:
  before='''Table 2 and Figure 2 compare economic increments against history before and after reconciliation, alongside reconciliation of the raw Base. With matrix re-estimation and Holm adjustment in the primary family, the pre-reconciliation reductions for Autoformer and ResNet-18 are significant: −0.7299 and −1.8729 percentage points (adjusted p=0.0108). No model has a significant additional economic gain after reconciliation. The post-reconciliation increment is +0.8963 points for Autoformer, with a 95% interval of [−0.7855, 2.1316], and +1.5979 for ResNet-18, with [−3.5987, 7.5276]. These intervals leave substantial uncertainty about a reversal into deterioration. Intervals are pointwise; significance uses the full 18-model families defined in Section 4.1.'''
  cap1='Figure 1. Airport Test WAPE across model-family representatives. Base/Recon use light/dark blue and Econ/Econ+Recon light/dark red; smaller values indicate greater accuracy. D/M denotes daily/monthly tasks. Compare paths within each model and interpret the monthly task separately from daily rankings.'
  cap2='Figure 2. Economic increments against history before reconciliation (left), after reconciliation (centre), and reconciliation of raw Base (right). Points are WAPE differences in percentage points; bars are pointwise paired-block 95% intervals. Negative values indicate improvement. Reconciliation comparisons re-estimate Test covariances and matrices in each replicate. Economic comparisons use red; Base reconciliation uses blue.'
  notes={
   'THREE_PATHS':'Table 1 reports absolute WAPE for four processing paths rather than increments against existing-information controls. LightGBM falls from 8.1314% with Econ to 7.1558% with the combination, whereas reconciliation alone raises ResNet-18 from 19.7169% to 37.5153%. Reconciliation depends on its input forecasts. A lower Econ+Recon value than Recon alone consequently requires a matched-history comparison before attributing the difference to additional economic information.',
   'OVERLAY_ALL':'In Table 3, Bias uses an intercept-only residual; History uses movement history and calendar features; Timing adds indicator ages. GDP and GDP+ESI add the indicated economic information, while 30d increases the availability buffer to 30 days. These columns locate error changes across information stages. LSTM illustrates why improvement over raw Base differs from an economic increment: History alone already improves the original forecast.',
   'FAMILY_ABSOLUTE':'Table 4 compares MAE, RMSE, MAPE, MSE and WAPE on the same evaluation observations. MAE describes typical absolute discrepancies, while RMSE is more sensitive to large errors. Because pooled errors combine airports of different sizes, they are read alongside the node-first relative metrics below.',
   'FAMILY_RELATIVE':'Table 5 reports only post-MinT-S relative metrics against Base. AveRel below 1 denotes a reduction in the geometric mean of node-level error ratios; positive MSESS denotes improvement. Coherence columns measure compliance with aggregation constraints. Accuracy columns and coherence columns describe different properties, since coherent forecasts can still have larger prediction errors.'}
 if lang=='ko':
  old='DLinear의 WAPE는 history 5.8742%에서 GDP+ESI 6.9785%로, OLinear는 5.1906%에서 6.3513%로 증가했다.'
  new=old+' DLinear의 원형 Base 대비 증가량은 1.1921%p이며, history 대비 증가량과는 구별된다.'
 else:
  old='DLinear WAPE rises from 5.8742% with history to 6.9785% with GDP plus ESI; OLinear rises from 5.1906% to 6.3513%.'
  new=old+' The DLinear increase against raw Base is 1.1921 percentage points, distinct from its increase against history.'
 if new not in s:s=s.replace(old,new)
 s=re.sub(r'(### 5\.2 [^\n]+\n).*?(?=<!-- TABLE_HEAD_INFERENCE_START -->)',lambda m:m.group(1)+'\n'+before+'\n\n',s,flags=re.S)
 s=re.sub(r'!\[[^\n]*\]\(figures/three_path_comparison.png\)',lambda m:'!['+cap1+'](figures/three_path_comparison.png)',s)
 s=re.sub(r'!\[[^\n]*\]\(figures/front_family_changes.png\)',lambda m:'!['+cap2+'](figures/front_family_changes.png)',s)
 for key,note in notes.items():
  marker=f'<!-- EXPLAIN_{key}_START -->';end=f'<!-- EXPLAIN_{key}_END -->'
  s=re.sub(re.escape(marker)+'.*?'+re.escape(end)+r'\s*','',s,flags=re.S)
  table_end=f'<!-- TABLE_{key}_END -->';s=s.replace(table_end,table_end+'\n\n'+marker+'\n'+note+'\n'+end)
 p.write_text(s)
ys=np.arange(len(front));width=.18
fig,ax=plt.subplots(figsize=(8.5,8.2))
for j,label in enumerate(['Base','Recon','Econ','Econ+Recon']):ax.barh(ys+(j-1.5)*width,front[label],height=width,label=label,color=colors[j])
labels=[f'{v.Model} ({"M" if v.Freq=="monthly" else "D"})' for v in front.itertuples()]
ax.set_yticks(ys,labels);ax.invert_yaxis();ax.set_xlabel('Airport Test WAPE (%)');ax.legend(ncol=4,loc='lower right',fontsize=9);ax.spines[['top','right']].set_visible(False);fig.tight_layout()
for ext in ['pdf','png']:fig.savefig(D/f'figures/three_path_comparison.{ext}',dpi=180)
plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(10.4,7.6),sharey=True)
for ax,path,title,color in zip(axes,['Econ','Econ+Recon','Recon'],['Economic increment\nbefore reconciliation','Economic increment\nafter reconciliation','Base reconciliation'],[colors[2],colors[3],colors[1]]):
 for i,v in enumerate(front.itertuples()):
  z=intervals[(intervals.Model==v.Model)&(intervals.Path==path)].iloc[0]
  ax.hlines(i,z['CI low'],z['CI high'],color=color,lw=1.6);ax.plot(z['Delta pp'],i,'o',color=color,ms=4)
 ax.axvline(0,ls='--',color='gray',lw=.8);ax.set_title(title,fontsize=10);ax.set_xlabel('WAPE change (pp)');ax.spines[['top','right']].set_visible(False)
axes[0].set_yticks(ys,labels);axes[0].invert_yaxis();fig.tight_layout()
for ext in ['pdf','png']:fig.savefig(D/f'figures/front_family_changes.{ext}',dpi=180)
plt.close(fig)
(D/'presentation_revision.json').write_text(json.dumps({'palette':dict(zip(['Base','Recon','Econ','Econ+Recon'],colors)),'interval_source':str(P/'refitted_projection_inference.csv'),'table2_rows':len(intervals),'figure2_panels':3,'languages':['ko','en']},indent=2))
print('Presentation revised; figures and Table 2 use current refitted inference')
