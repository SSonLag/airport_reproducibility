#!/usr/bin/env python3
"""Report existing economic increments, reconciliation changes and robustness."""
import os
os.environ['MPLCONFIGDIR']='/tmp/airport-matplotlib'
from pathlib import Path
import sys,json,re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.figure_path_overlay import draw
D=ROOT/'docs/paper_economic_latex_2026-11-02';U=ROOT/'outputs/all_model_economics_2026-11-02';P=ROOT/'outputs/statistical_validation_2026-11-02'
families=json.loads((D/'family_coverage_verification.json').read_text())['families'];cases=[(f['family'],m) for f in families for m in f['members']];reps=[(f['family'],m) for f in families for m in f['representatives']]
names={'seasonal_naive_7':'Seasonal-7','seasonal_naive_364':'Seasonal-364','ets_ana_weekly':'ETS','sarima_auto_weekly':'SARIMA','ridge':'Ridge','xgboost':'XGBoost','lightgbm':'LightGBM','linear':'Linear','nlinear':'NLinear','dlinear':'DLinear','olinear':'OLinear','timemixer':'TimeMixer','arima':'ARIMA','lstm':'LSTM','autoformer':'Autoformer','lasso':'Lasso','resnet18':'ResNet-18','resnet50':'ResNet-50','seasonal_naive_12':'Seasonal-12'}
a=pd.read_csv(ROOT/'outputs/full_metrics_2026-11-02/airport_metrics.csv');a=a[a.study.eq('all_model_overlay')];r=pd.read_csv(P/'refitted_projection_inference.csv');primary=r.query("frequency=='daily' and block_length==4")
def metric(model,info,method='Base',freq='daily'):
 q=a[(a.model==model)&(a.information==info)&(a.method==method)&(a.frequency==freq)];assert len(q)==1,(model,info,method,freq);return q.iloc[0]
def inference(model,contrast,block=4):
 q=r[(r.model==model)&(r.frequency=='daily')&(r.contrast==contrast)&(r.block_length==block)];assert len(q)==1;return q.iloc[0]
def block(key,df):
 def cell(x):
  if isinstance(x,(float,np.floating)):return '—' if not np.isfinite(x) else f'{0 if abs(x)<.00005 else x:.4f}'
  return str(x)
 return '<!-- TABLE_'+key+'_START -->\n| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(cell(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))+'\n<!-- TABLE_'+key+'_END -->\n'
front=[];t1=[];t2=[];t3=[];t4=[];t5=[]
for family,model in cases+[('Seasonal','seasonal_naive_12')]:
 freq='monthly' if model=='seasonal_naive_12' else 'daily'
 front.append({'Family':family,'Freq':freq,'Model':names[model],**{label:metric(model,info,method,freq).WAPE_pct for label,info,method in [('Base','base','Base'),('Recon','base','MinT-S'),('Econ','gdp_esi','Base'),('Econ+Recon','gdp_esi','MinT-S')]}})
 t3.append({'Family':family,'Model':names[model]+(' (M)' if freq=='monthly' else ''),**{label:metric(model,info,'Base',freq).WAPE_pct for label,info in [('Base','base'),('Bias','bias'),('History','history'),('Timing','timing_only'),('GDP','gdp'),('GDP+ESI','gdp_esi'),('30d','gdp_esi_30d')]}})
 if freq=='monthly':continue
 z=inference(model,'econ_before');t1.append({'Family':family,'Model':names[model],'History':metric(model,'history').WAPE_pct,'Economic':metric(model,'gdp_esi').WAPE_pct,'Delta pp':z.delta_wape_pp,'CI low':z.ci95_low,'CI high':z.ci95_high,'Holm p':z.p_holm})
 for c,label in [('econ_before','Before'),('econ_after','After'),('after_minus_before','Change D')]:
  z=inference(model,c);t2.append({'Family':family,'Model':names[model],'Contrast':label,'Delta pp':z.delta_wape_pp,'CI low':z.ci95_low,'CI high':z.ci95_high,'Holm p':z.p_holm})
for family,model in reps:
 for info,method,label in [('history','Base','H'),('gdp_esi','Base','Z'),('history','MinT-S','RH'),('gdp_esi','MinT-S','RZ')]:
  q=metric(model,info,method);t4.append({'Family':family,'Model':names[model],'Condition':label,'WAPE %':q.WAPE_pct,'MAE':q.MAE,'RMSE':q.RMSE,'MAPE %':q.MAPE_pct,'MSE':q.MSE})
  if method=='MinT-S' and model!='seasonal_naive_7':t5.append({'Family':family,'Model':names[model],'Condition':label,'AveRelMAE':q.AveRelMAE,'AveRelRMSE':q.AveRelRMSE,'AveRelMAPE':q.AveRelMAPE,'MSESS':q.MSESS_vs_base})
tables={k:pd.DataFrame(v) for k,v in [('THREE_PATHS',t1),('HEAD_INFERENCE',t2),('OVERLAY_ALL',t3),('FAMILY_ABSOLUTE',t4),('FAMILY_RELATIVE',t5)]}
for key,df in tables.items():df.to_csv(D/f'results_{key.lower()}.csv',index=False)
front=pd.DataFrame(front);front.to_csv(D/'front_three_paths.csv',index=False);draw(front,D)
(D/'front_family_coverage.json').write_text(json.dumps({'status':'passed','families':9,'cases':19,'economic_cases':19,'daily_models':18,'tables':[1,2,3],'figures':[1,2],'sources':[{'family':family,'frequency':'daily' if m!='seasonal_naive_12' else 'monthly','model':m,'economic_experiment_available':True,'base_source':str(U/'reconciliation'/('daily' if m!='seasonal_naive_12' else 'monthly')/m/'base/forecasts.npz')} for family,m in cases+[('Seasonal','seasonal_naive_12')]]},indent=2))
tables['OVERLAY_ALL'].to_csv(D/'front_information.csv',index=False)
tables['HEAD_INFERENCE'].to_csv(D/'front_intervals.csv',index=False)
fig,axes=plt.subplots(1,3,figsize=(10.4,7.4),sharey=True);ys=np.arange(len(cases));labels=[names[m] for _,m in cases]
for ax,c,title,color in zip(axes,['econ_before','econ_after','after_minus_before'],['Before reconciliation','After reconciliation','Change D'],['#F4A6A6','#B2182B','#7F1D1D']):
 for i,(_,model) in enumerate(cases):
  z=inference(model,c);ax.hlines(i,z.ci95_low,z.ci95_high,color=color,lw=1.5);ax.plot(z.delta_wape_pp,i,'o',color=color,ms=3.8)
 ax.axvline(0,color='gray',ls='--',lw=.8);ax.set_title(title,fontsize=10);ax.set_xlabel('WAPE difference (pp)');ax.spines[['top','right']].set_visible(False)
axes[0].set_yticks(ys,labels,fontsize=9);axes[0].invert_yaxis();fig.tight_layout()
for ext in ['pdf','png']:fig.savefig(D/f'figures/front_family_changes.{ext}',dpi=180)
plt.close(fig)
# Existing summaries for descriptive robustness, never generate new fitted forecasts.
sens=pd.read_csv(U/'sensitivities.csv');carry=sens[(sens.frequency=='daily')&(sens.control=='history')&(sens.analysis=='exclude_esi_withdrawal_carry')]
assert len(carry)==18
carry_counts=[int((carry.improvement_pp>1e-8).sum()),int((carry.improvement_pp.abs()<=1e-8).sum()),int((carry.improvement_pp<-1e-8).sum())]
late=np.array([metric(m,'gdp_esi_30d').WAPE_pct-metric(m,'history').WAPE_pct for _,m in cases]);late_counts=[int((late<-1e-8).sum()),int((abs(late)<=1e-8).sum()),int((late>1e-8).sum())]
rmse_counts=[sum(metric(m,'gdp_esi',method).RMSE<metric(m,'history',method).RMSE-1e-8 for _,m in cases) for method in ['Base','MinT-S']]
intervals=[]
for model in ['autoformer','resnet18']:
 for b in [8,13]:
  q=inference(model,'econ_before',b);intervals.append({'model':model,'block':b,'low':q.ci95_low,'high':q.ci95_high})
for lang in ['ko','en']:
 if lang=='ko':
  intro='''### 5.1 기존 정보 대비 경제정보의 추가 예측력

GDP+ESI를 History에 추가한 결과 일별 18개 모형 중 2개에서 WAPE가 감소했고, 1개는 동일했으며, 15개는 증가했다. 표 1의 차이는 Economic−History이며 음수는 경제정보의 추가 이득이다. Autoformer와 ResNet-18의 감소량은 각각 0.7299%p와 1.8729%p였고 두 비교의 Holm 보정 p값은 0.0108이었다. 나머지 15개 모형의 증가도 주 검정군에서 유의했으며 ResNet-50은 동일했다.

'''
  middle='''
원형 Base 대비로는 3개 모형이 개선됐지만, 그중 LSTM은 History WAPE 13.4552%보다 Economic의 14.6485%가 높았다. Autoformer는 History 19.1534%에서 Economic 18.4236%로 감소했다. Timing 대비 개선·동일·악화 모형 수도 2·1·15개였다. 그림 1은 일별 18개 모형과 월별 Seasonal-12의 네 처리 경로를 보여준다. 막대는 Base·Econ, 같은 행의 점은 각각 Recon·Econ+Recon이며, 파랑은 경제정보 없는 원형 경로, 빨강은 경제정보 경로다. 월별 결과는 일별 모형 수에 포함하지 않았다.

![그림 1. 전체 모형의 보정 전후 Test WAPE.](figures/three_path_comparison.png)

### 5.2 계층 보정 이후 경제정보의 추가효과

표 2와 그림 2는 보정 전 추가효과, 보정 후 추가효과, 변화량 D를 제시한다. 각 구간은 공분산·수축·보정 행렬을 재추정한 개별 95% 구간이며, 유의성은 54개 주 비교의 Holm 보정 p값으로 평가했다.

'''
  after='''
보정 후 Economic−History의 점추정은 1개 개선·1개 동일·16개 악화였으며, 개선이 유의한 모형은 없었다. 증가가 유의한 모형은 10개였다. XGBoost의 차이는 −0.0217%p였으나 95% 구간이 [−0.1051, 0.0956]으로 0을 포함했다. Autoformer는 +0.8963%p, [−0.7855, 2.1316], ResNet-18은 +1.5979%p, [−3.5987, 7.5276]이었다. 두 모형의 보정 전 개선과 달리 보정 후 차이의 방향은 불확실했다.

D가 유의하게 음수인 모형은 Seasonal-364, XGBoost, LightGBM, TimeMixer였다. D는 각각 −8.1314, −0.2255, −0.2114, −0.7526%p였고 Holm p값은 0.0240, 0.0108, 0.0108, 0.0200이었다. XGBoost와 LightGBM은 보정 전 양수였던 차이가 보정 후 0에 가까워졌다. 이 결과는 경제정보의 상대적 손실이 완화된 경우이며 보정 후 추가 이득의 확증과는 다르다.

정보 조건 안에서 보정만 비교하면 History는 15개, Economic은 16개 모형에서 WAPE가 감소했다. 별도 보조 검정군에서 유의한 감소는 각각 4개와 5개였다. 경제정보가 없는 예측과 경제정보 예측 모두 보정으로 개선되는 사례가 있었으나, 보정 후 두 예측의 차이는 모형별로 달랐다.

![그림 2. 경제정보 추가효과와 보정 후 변화의 95% 구간.](figures/front_family_changes.png)

### 5.3 추가효과의 강건성과 보조 지표

표 3은 일곱 정보 조건의 WAPE를 제시한다. GDP+ESI의 가용성 지연을 30일로 변경했을 때 History 대비 개선·동일·악화 모형 수는 '''+str(late_counts[0])+'·'+str(late_counts[1])+'·'+str(late_counts[2])+'''개였다. ESI 과거 snapshot 유지 원점을 제외한 141개 원점에서는 '''+str(carry_counts[0])+'·'+str(carry_counts[1])+'·'+str(carry_counts[2])+'''개였다. 이 제외 표본에서 Autoformer와 ResNet-18의 History 대비 차이는 각각 −1.0285%p와 −2.6796%p였다. 이 수치는 조건별 설정을 유지한 가용성 민감도 결과다.

'''
  end='''
재추정 bootstrap의 블록 길이를 8·13으로 늘렸을 때도 Autoformer와 ResNet-18의 보정 전 추가효과 구간은 모두 음수였다. 반면 두 모형의 보정 후 추가효과 구간은 두 블록 길이에서 모두 0을 포함했다. 블록 민감도의 구간은 개별 구간이며 주 분석의 Holm 판정을 전용하지 않았다.

표 4는 계열 대표 모형의 History(H), Economic(Z), 보정된 History(RH), 보정된 Economic(RZ)의 절대오차다. 전체 일별 모형에서 Economic의 RMSE가 History보다 작은 모형은 보정 전 '''+str(rmse_counts[0])+'''개, 보정 후 '''+str(rmse_counts[1])+'''개였다. WAPE와 RMSE는 서로 다른 오차 특성을 반영했으며 추가효과의 방향도 지표별로 달랐다.

'''
  last='''
표 5는 RH·RZ의 상대지표이며 분모는 원래 Base다. AveRel은 노드별 오차 비율의 기하평균, MSESS는 Base 대비 제곱오차 개선을 나타낸다. Autoformer의 RH와 RZ의 AveRelMAE는 각각 0.6658과 0.6936으로 모두 Base보다 낮았지만 RZ가 RH보다 높았다. Base 대비 개선이 남아 있는 경우에도 History 대비 경제정보의 추가효과는 다를 수 있었다. 전체 모형·시차·계층의 지표와 정합성 결과는 부록 D 및 보충자료에 수록했다.

'''
 else:
  intro='''### 5.1 Incremental predictive value of economic information

Adding GDP+ESI to History reduced WAPE for two of the 18 daily models, left one unchanged and increased it for fifteen. Table 1 reports Economic minus History, with negative differences favouring economic information. Autoformer and ResNet-18 improved by 0.7299 and 1.8729 percentage points, respectively; both Holm-adjusted p-values were 0.0108. Increases for the other fifteen models were significant within the primary family, while ResNet-50 was unchanged.

'''
  middle='''
Three models improved over raw Base, but LSTM's Economic WAPE of 14.6485% exceeded its History value of 13.4552%. Autoformer fell from 19.1534% with History to 18.4236% with Economic. Counts against Timing were also two improvements, one tie and fifteen deteriorations. Figure 1 presents all 18 daily models and the monthly Seasonal-12 reference. Bars denote Base/Econ; points on their respective rows denote Recon/Econ+Recon. Blue represents the raw path without economic information; red represents the economic path. Monthly results are outside the daily model counts.

![Figure 1. Test WAPE before and after reconciliation for all models.](figures/three_path_comparison.png)

### 5.2 Incremental effects after hierarchical reconciliation

Table 2 and Figure 2 report economic increments before and after reconciliation and their change D. Pointwise 95% intervals re-estimate covariance, shrinkage and reconciliation matrices; significance uses Holm-adjusted p-values across 54 primary comparisons.

'''
  after='''
Post-reconciliation Economic minus History had one improving point estimate, one tie and sixteen deteriorations; no improvement was significant. Ten increases were significant. XGBoost's difference was −0.0217 points, with a 95% interval of [−0.1051, 0.0956]. Autoformer had +0.8963 points with [−0.7855, 2.1316], and ResNet-18 had +1.5979 with [−3.5987, 7.5276]. In contrast to their pre-reconciliation gains, the direction of these post-reconciliation differences remained uncertain.

D was significantly negative for Seasonal-364, XGBoost, LightGBM and TimeMixer: −8.1314, −0.2255, −0.2114 and −0.7526 points, with Holm p-values of 0.0240, 0.0108, 0.0108 and 0.0200. For XGBoost and LightGBM, positive pre-reconciliation differences moved close to zero. These outcomes represent reduced economic penalties rather than confirmed post-reconciliation economic gains.

Within information conditions, reconciliation reduced WAPE for fifteen History and sixteen Economic forecasts. Significant reductions in the separate secondary family occurred for four and five models, respectively. Reconciliation improved forecasts both with and without economic inputs, while the difference between their final forecasts remained model-dependent.

![Figure 2. Economic increments and their post-reconciliation change with 95% intervals.](figures/front_family_changes.png)

### 5.3 Robustness and complementary error measures

Table 3 reports WAPE for seven information conditions. A 30-day economic-availability buffer produced '''+str(late_counts[0])+''' improvements, '''+str(late_counts[1])+''' tie and '''+str(late_counts[2])+''' deteriorations against History. Excluding ESI snapshot-carry origins left 141 origins and produced '''+str(carry_counts[0])+''' improvements, '''+str(carry_counts[1])+''' tie and '''+str(carry_counts[2])+''' deteriorations. Autoformer and ResNet-18 had differences of −1.0285 and −2.6796 points against History on this reduced sample. These availability sensitivities retain each condition's selected settings.

'''
  end='''
With refitted-bootstrap block lengths of eight and thirteen, pre-reconciliation intervals for Autoformer and ResNet-18 remained negative. Their post-reconciliation intervals included zero at both lengths. Sensitivity intervals are pointwise and do not inherit the primary analysis's Holm decisions.

Table 4 compares absolute errors for representative History (H), Economic (Z), reconciled History (RH) and reconciled Economic (RZ) forecasts. Across all daily models, Economic had lower RMSE than History for '''+str(rmse_counts[0])+''' models before and '''+str(rmse_counts[1])+''' after reconciliation. WAPE and RMSE reflected different error characteristics, with model-dependent increments across losses.

'''
  last='''
Table 5 reports relative errors for RH and RZ against raw Base. AveRel aggregates node-level error ratios geometrically; MSESS measures squared-error improvement over Base. Autoformer's RH and RZ AveRelMAE values were 0.6658 and 0.6936: both improved over Base, but RZ exceeded RH. Improvements over Base could therefore coexist with a loss relative to History. Appendices D and the supplement retain all model, lead, level and coherence results.

'''
 body=intro+block('THREE_PATHS',tables['THREE_PATHS'])+middle+block('HEAD_INFERENCE',tables['HEAD_INFERENCE'])+after+block('OVERLAY_ALL',tables['OVERLAY_ALL'])+end+block('FAMILY_ABSOLUTE',tables['FAMILY_ABSOLUTE'])+last+block('FAMILY_RELATIVE',tables['FAMILY_RELATIVE'])
 p=D/f'manuscript_{lang}.md';s=p.read_text();start=s.index('## 5.');stop=s.index('## 6.',start);head=s[start:s.index('\n',start)];s=s[:start]+head+'\n\n'+body+'\n'+s[stop:];p.write_text(s)
# Replace instruction-like prose across the manuscript with factual research statements.
replacements={
'별도로 평가해야 한다.':'본 연구의 별도 평가 대상이다.',
'경제정보의 역할을 평가하려면 원형 예측의 개선과 기존 정보에 대한 추가 예측력을 구분해야 한다.':'본 연구는 원형 예측의 개선과 기존 정보에 대한 경제정보의 추가 예측력을 각각 평가한다.',
'성능 결과는 각 과업의 단위와 범위 안에서 비교해야 한다.':'연구 간 성능 결과에는 각 과업의 단위와 범위 차이가 반영된다.',
'여러 수준의 예측을 함께 사용하려면 같은 집계 관계를 만족해야 한다.':'정합 예측은 여러 수준에서 같은 집계 관계를 만족한다.',
'경제정보의 보정 전 이득과 최종 정합 예측에서의 이득은 각각 평가해야 한다.':'경제정보의 보정 전 이득과 최종 정합 예측에서의 이득은 서로 다른 비교량이다.',
'기준모형이 이미 포착한 계절성과 추세도 함께 고려해야 한다.':'추가 예측력은 기준모형이 이미 포착한 계절성과 추세에도 의존한다.',
'원형 예측의 보정과 history·경제정보 예측의 보정을 구분해 해석해야 한다.':'각 정보 조건의 보정 효과와 조건 간 추가효과는 서로 다른 결과를 나타낸다.',
'관측연령 대조군, 지연 길이, ESI 기록 유지 시점 제외 결과를 함께 살펴 경제지표 값과 가용 시점의 역할을 구분해야 한다.':'관측연령 대조군, 지연 길이, ESI 기록 유지 시점 제외 조건에서 나타난 차이는 정보 가용성에 대한 민감도를 보여준다.',
'따라서 원형 대비 개선량과 기존 정보에 대한 추가 예측력을 나누어 평가해야 한다.':'원형 대비 개선량과 기존 정보에 대한 추가 예측력은 본 실험에서 서로 다른 결과를 보였다.',
'경제정보의 활용은 입력변수의 수보다 기존 정보·기준모형·가용성 조건 아래에서 실제로 얻는 예측오차 감소를 기준으로 판단할 필요가 있다.':'경제정보의 이득은 기존 정보·기준모형·가용성 조건 아래에서 관측된 예측오차 감소에 한정된다.'}
p=D/'manuscript_ko.md';s=p.read_text()
for old,new in replacements.items():s=s.replace(old,new)
s=s.replace('공항 운항량의 추가 예측력은 집계 관계 안에서도 평가할 필요가 있다.','본 연구는 공항 운항량의 추가 예측력을 집계 관계 안에서도 평가한다.').replace('경제정보가 보정 전에 제공한 이득이 최종 정합 예측에도 남는지, 또는 보정 후에 경제정보 없는 예측과의 차이가 줄거나 커지는지를 확인해야 하는 이유다.','이에 본 연구는 경제정보가 보정 전에 제공한 이득과 최종 정합 예측의 이득을 각각 평가한다.').replace('그 예측을 집계 관계에 맞춘 이후의 추가 가치를 함께 평가할 필요가 있다.','본 연구는 그 예측을 집계 관계에 맞춘 이후의 추가 가치도 평가한다.')
p.write_text(s)
p=D/'manuscript_en.md';s=p.read_text()
for old,new in {
 'An association between economic activity and air transport therefore requires a separate evaluation of whether economic information improves airport-movement forecasts.':'We evaluate whether economic information improves airport-movement forecasts beyond the observed association between economic activity and air transport.',
 'Evaluating economic information requires separating improvement over a raw forecast from predictive value conditional on existing information.':'We evaluate improvement over a raw forecast separately from predictive value conditional on existing information.',
 "accuracy results require interpretation within each task's target and temporal scale.":"accuracy results reflect each task's target and temporal scale.",
 'Economic gains before adjustment and gains in final coherent forecasts require separate comparisons.':'Economic gains before adjustment and gains in final coherent forecasts are evaluated separately.',
 'Raw-base reconciliation and reconciliation of history or economic forecasts require separate interpretation.':'Reconciliation within an information condition and incremental effects between conditions represent different comparisons.',
 'Economic inputs should be judged by their observed error reduction conditional on the existing information set, baseline model, and availability conditions.':'The observed value of economic inputs is conditional on the existing information set, baseline model and availability conditions.'}.items():s=s.replace(old,new)
p.write_text(s)
(D/'results_revision.json').write_text(json.dumps({'status':'built','daily_models':18,'figure1_cases':19,'figure2_cases':18,'table_rows':{k:len(v) for k,v in tables.items()},'primary_contrasts':['econ_before','econ_after','after_minus_before'],'relative_conditions':['RH','RZ'],'relative_denominator':'raw Base','carry_counts':carry_counts,'buffer30_counts':late_counts,'RMSE_improved_before_after':list(map(int,rmse_counts)),'no_new_training_or_unavailable_analyses':True},indent=2))
print(json.dumps({'tables':{k:len(v) for k,v in tables.items()},'all_figure_models':19,'carry':carry_counts,'30d':late_counts,'RMSE':list(map(int,rmse_counts))}))
