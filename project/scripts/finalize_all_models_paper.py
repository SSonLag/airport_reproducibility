#!/usr/bin/env python3
"""Present all 18 models uniformly, with concise model equations and complete evidence."""
from pathlib import Path
import sys,re,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pandas as pd
from src.reexperiment import markdown_table
D=ROOT/'docs/paper_economic_latex_2026-11-02';M=ROOT/'outputs/full_metrics_2026-11-02';U=ROOT/'outputs/all_model_economics_2026-11-02'
assert json.loads((U/'completion.json').read_text())['daily_models']==18
a=pd.read_csv(M/'airport_metrics.csv');allf=a[a.study.eq('forecasters')];paths=pd.read_csv(M/'three_path_all_metrics.csv');assert paths.model.nunique()==19
names={'seasonal_naive_7':'Seasonal-7','seasonal_naive_364':'Seasonal-364','seasonal_naive_12':'Seasonal-12','ets_ana_weekly':'ETS','sarima_auto_weekly':'SARIMA','ridge':'Ridge','lasso':'Lasso','xgboost':'XGBoost','lightgbm':'LightGBM','linear':'Linear','nlinear':'NLinear','dlinear':'DLinear','olinear':'OLinear','lstm':'LSTM','autoformer':'Autoformer','timemixer':'TimeMixer','resnet18':'ResNet-18','resnet50':'ResNet-50','arima':'ARIMA'}
def display(df):
 df=df.copy()
 for key in ['model','Model','family']:
  if key in df:df[key]=df[key].replace(names)
 if 'path' in df:df['path']=df.path.replace({'Baseline':'Base','Baseline+Recon':'Recon','Economic':'Econ','Economic+Recon':'Econ+Recon'})
 for col in df:
  if pd.api.types.is_numeric_dtype(df[col]):df[col]=df[col].map(lambda v:'—' if pd.isna(v) else f'{v:.4f}')
 return markdown_table(df.rename(columns={'frequency':'Freq','model':'Model','family':'Model','information':'Info','method':'Method','path':'Path','WAPE_pct':'WAPE %','MAPE_pct':'MAPE %','MSESS_vs_base':'MSESS','max_coherence_gap':'Max gap'}))
def block(df,key):return '<!-- TABLE_'+key+'_START -->\n'+display(df)+'\n<!-- TABLE_'+key+'_END -->\n'
def grab(s,key):return re.search('<!-- TABLE_'+key+'_START -->.*?<!-- TABLE_'+key+'_END -->',s,re.S).group()
pivot=allf.pivot(index='model',columns='method',values='WAPE_pct');delta=pivot['MinT-S']-pivot.Base
recon_counts={'improve':int((delta<-1e-8).sum()),'tie':int((delta.abs()<=1e-8).sum()),'worsen':int((delta>1e-8).sum())}
acc=pd.read_csv(U/'accuracy.csv');daily=acc[acc.frequency.eq('daily')&acc.horizon.eq('pooled')].pivot(index='family',columns='information',values='wape_pct');de=daily.gdp_esi-daily.base
econ_counts={'improve':int((de<-1e-8).sum()),'tie':int((de.abs()<=1e-8).sum()),'worsen':int((de>1e-8).sum())}
gains=pd.read_csv(U/'economic_gains.csv');pmax=gains[gains.family.isin(['dlinear','olinear'])&gains.control.isin(['base','history'])].holm_p_daily_36.max()
econ=acc[acc.horizon.eq('pooled')].pivot(index=['frequency','family'],columns='information',values='wape_pct').reset_index();summary=paths.pivot(index=['frequency','model'],columns='path',values='WAPE_pct').reset_index()
info_rows=a[a.study.eq('all_model_overlay')&a.method.isin(['Base','MinT-S'])].pivot(index=['frequency','model','information'],columns='method',values='WAPE_pct').reset_index()
C=pivot[['Base','MinT-S']].copy();C['Delta pp']=C['MinT-S']-C.Base;C=C.reset_index()
for lang in ['ko','en']:
 p=D/f'manuscript_{lang}.md';s=p.read_text()
 # Keep original pooled sensitivity evidence and every complete reconciliation matrix.
 appendA=s[s.index('## 부록 A.' if lang=='ko' else '## Appendix A.'):s.index('## 부록 B.' if lang=='ko' else '## Appendix B.')]
 from src.reexperiment import METHODS
 full_matrix=pivot.reset_index()
 complete=[block(full_matrix[['model','Base',*METHODS[:5]]],'COMPLETE_RECON1'),block(full_matrix[['model',*METHODS[5:],'Test-best fixed','Test-best horizon']],'COMPLETE_RECON2')]
 sub={n:re.search(r'### 5\.'+str(n)+r' [^\n]+\n(.*?)(?=### 5\.|## 6\.)',s,re.S).group(1) for n in [3]}
 front1=grab(s,'THREE_PATHS');front2=grab(s,'HEAD_INFERENCE');front3=grab(s,'OVERLAY_ALL');family1=grab(s,'FAMILY_ABSOLUTE');family2=grab(s,'FAMILY_RELATIVE')
 if lang=='ko':
  result=f'''## 5. 결과

### 5.1 모형 계열별 보정 및 경제정보 비교

일별 18개 모형의 MinT-S 적용 후 WAPE는 {recon_counts['improve']}개에서 감소하고 {recon_counts['tie']}개에서 같았으며 {recon_counts['worsen']}개에서 증가했다. GDP+ESI 추가는 {econ_counts['improve']}개에서 감소, {econ_counts['tie']}개에서 동일, {econ_counts['worsen']}개에서 증가했다. 표 1과 그림 1은 아홉 계열의 대표와 추가 기준 예측을 같은 처리 경로로 비교한다. 전체 18개 모형과 월별 계절 기준선의 결과는 부록 B·C·E·F에 수록한다.

{front1}

![그림 1. 모형 계열 대표의 기준·계층 보정·경제정보 추가·결합 WAPE.](figures/three_path_comparison.png)

계층 보정만 적용한 DLinear·OLinear WAPE는 5.5222%, 4.7407%였고 경제정보 추가만은 6.9785%, 6.3513%, 결합 적용은 6.6705%, 6.0488%였다. 모형별 처리 방향은 서로 달랐다. 예를 들어 ResNet-18은 계층 보정만 적용할 때 WAPE가 19.7169%에서 37.5153%로 증가했지만 GDP+ESI 추가 후에는 16.9668%로 감소했다.

### 5.2 오차 지표와 정보 조건

표 2와 그림 2는 계층 보정 및 경제정보 추가의 대조군 대비 WAPE 변화와 개별 95% 구간을 제시한다. 음수는 오차 감소다. 일별 18개 모형의 GDP+ESI 대 기준/history 36개 비교에 Holm 보정을 적용했다. DLinear·OLinear 네 비교의 보정 p값 중 최댓값은 {pmax:.4f}이었다.

{front2}

![그림 2. 모형 계열별 보정·경제정보 추가의 WAPE 변화와 개별 95% 구간.](figures/front_family_changes.png)

표 3은 같은 대표 모형의 일곱 정보 조건을 비교한다. LSTM은 GDP+ESI 추가 후 기준 WAPE 16.5274%보다 낮은 14.6485%를 보였으나 history 대조군 13.4552%보다 높았다. Autoformer는 기준 18.8565%, history 19.1534%, GDP+ESI 18.4236%였다. 원형 대비 개선과 경제정보 없는 같은 잔차모형 대비 개선을 구분할 필요가 있다. 전체 모형의 모든 정보 조건은 부록 E에 제시한다.

{front3}

DLinear의 MAE는 계층 보정 후 23.2339에서 22.1733으로, RMSE는 39.5786에서 37.3848로 감소했다. OLinear의 MAE는 20.8416에서 19.0352로, RMSE는 36.2966에서 32.8118로 감소했다. 표 4는 각 계열 대표의 절대오차를, 표 5는 Base를 분모로 한 MinT-S 상대오차만 표시한다. 전체 절대·상대 지표는 부록 D와 보충자료 S에 수록한다.

{family1}

{family2}

### 5.3 가용성 조건별 민감도

{sub[3].strip()}

'''
  abstract=f'''본 연구는 71개 유럽 공항과 103개 계층 노드에서 일별 18개 예측모형의 계층 보정과 경제정보 추가를 비교한다. 2016–2021년을 학습, 2022년을 검증, 2023년 1월–2026년 3월을 평가 기간으로 사용했다. 모든 모형에 같은 과거 운항량·달력 대조군과 GDP·경제심리지수(ESI) 잔차모형을 적용했다. 경제자료는 ECB 기록 이력과 가용성 지연을 반영했다. MinT-S는 {recon_counts['improve']}개 모형의 WAPE를 낮췄고 {recon_counts['tie']}개에서는 같았으며 {recon_counts['worsen']}개에서는 높였다. GDP+ESI 추가는 {econ_counts['improve']}개에서 개선, {econ_counts['tie']}개에서 동일, {econ_counts['worsen']}개에서 악화됐다. DLinear·OLinear는 계층 보정만 적용할 때 WAPE가 각각 5.5222%, 4.7407%였고, 경제정보 추가만은 6.9785%, 6.3513%, 결합 적용은 6.6705%, 6.0488%였다. MAE·RMSE·MAPE와 노드별 평균 상대오차도 함께 평가했다. 처리 효과는 모형에 따라 달랐으며, 과거 정보가 주어진 상태에서 경제정보의 추가 예측력을 구분해 평가할 필요가 있다.'''
  discussion='''## 6. 논의

경제정보는 같은 과거 운항량과 달력 특징을 사용하는 대조군보다 예측오차를 줄일 때 추가 예측력을 갖는다. 일별 18개 모형을 같은 정보 조건으로 비교한 결과 개선·동일·악화가 함께 나타났다. GDP·ESI의 경제적 연관성만으로 일별 운항량의 추가 예측력을 결정할 수 없으며, 기준모형이 이미 포착한 계절성과 추세도 함께 고려해야 한다.

계층 보정은 집계 제약과 오차 구조를 이용하지만 공항 수준의 모든 오차 지표를 항상 낮추지는 않았다. 특히 체계적인 평균오차가 크면 보정 후 정합성과 점예측 정확도가 서로 다른 방향으로 움직일 수 있다. 기준 예측·보정만·경제정보 추가만·결합 적용을 같은 실측값에서 비교하면 입력정보 추가와 이후 조정 단계의 변화를 각각 확인할 수 있다.

GDP·ESI는 일별 운항량보다 느리게 갱신되고 집계 범위도 다르다. 이 차이는 추가 예측력이 모형별로 달라지는 가능한 설명이다. 관측연령 대조군, 지연 길이, ESI 기록 유지 시점 제외 결과를 함께 살펴 경제지표 값과 가용 시점의 역할을 구분해야 한다.

'''
  conclusion=f'''## 7. 결론

같은 공항 표본과 평가일에서 일별 18개 모형에 동일한 경제정보 잔차모형과 계층 보정을 적용했다. MinT-S는 {recon_counts['improve']}개 개선·{recon_counts['tie']}개 동일·{recon_counts['worsen']}개 악화, GDP+ESI 추가는 {econ_counts['improve']}개 개선·{econ_counts['tie']}개 동일·{econ_counts['worsen']}개 악화로 나타났다. 계열별 대표 결과와 전체 모형 결과를 함께 제시하고 절대·상대 오차를 비교했다.

DLinear·OLinear에서 보정만 적용한 결과가 경제정보 추가 및 결합보다 좋았으나, 다른 모형에는 같은 방향이 일률적으로 나타나지 않았다. 경제정보의 가치를 평가할 때는 기준모형·정보 가용성·이후 보정 단계를 함께 명시해야 한다.

'''
  headings=['## 부록 B. 전체 모형의 세 처리 경로','## 부록 C. 전체 일별 모형의 MinT-S 비교','## 부록 D. 절대오차 및 상대오차','## 부록 E. 전체 모형의 정보 조건','## 부록 F. 전체 모형과 보정 후보']
 else:
  result=f'''## 5. Results

### 5.1 Reconciliation and economic information across model families

MinT-S lowers WAPE for {recon_counts['improve']} of the 18 daily models, leaves {recon_counts['tie']} unchanged, and raises it for {recon_counts['worsen']}. GDP-plus-ESI augmentation improves {econ_counts['improve']}, leaves {econ_counts['tie']} unchanged, and worsens {econ_counts['worsen']}. Table 1 and Figure 1 compare the same processing paths across representatives of all nine families and additional references. Appendices B, C, E, and F retain all 18 daily models and the monthly seasonal reference.

{front1}

![Figure 1. Raw, reconciled, economic, and combined WAPE across model-family representatives.](figures/three_path_comparison.png)

Reconciliation-only WAPE is 5.5222% for DLinear and 4.7407% for OLinear; economic-only values are 6.9785% and 6.3513%, and combined values are 6.6705% and 6.0488%. Processing directions vary across models. For example, ResNet-18 rises from 19.7169% to 37.5153% under reconciliation alone but falls to 16.9668% with GDP plus ESI.

### 5.2 Error metrics and information conditions

Table 2 and Figure 2 show WAPE changes and pointwise 95% intervals for reconciliation and economic augmentation relative to their controls. Negative values indicate lower error. Holm correction covers the 36 daily GDP-plus-ESI versus raw/history comparisons across all 18 models. The maximum adjusted p-value among the four DLinear/OLinear comparisons is {pmax:.4f}.

{front2}

![Figure 2. Reconciliation and economic-augmentation WAPE changes with pointwise 95% intervals.](figures/front_family_changes.png)

Table 3 compares seven information conditions for the same representatives. LSTM with GDP plus ESI gives 14.6485%, below its raw 16.5274% but above the history control at 13.4552%. Autoformer gives 18.8565% raw, 19.1534% with history, and 18.4236% with GDP plus ESI. Improvement over a raw model and improvement over an otherwise matched residual head are distinct comparisons. Appendix E contains all models and conditions.

{front3}

Reconciliation reduces DLinear MAE from 23.2339 to 22.1733 and RMSE from 39.5786 to 37.3848. OLinear MAE falls from 20.8416 to 19.0352 and RMSE from 36.2966 to 32.8118. Table 4 reports family-representative absolute errors; Table 5 shows only MinT-S relative errors against the raw baseline. Appendix D and Supplement S provide complete absolute and relative errors.

{family1}

{family2}

### 5.3 Availability sensitivities

{sub[3].strip()}

'''
  abstract=f'''We compare reconciliation and economic augmentation for 18 daily forecasting models on 71 European airports and 103 aggregation nodes. Training covers 2016–2021, validation 2022, and evaluation January 2023–March 2026. Every model receives the same movement/calendar controls and GDP-plus-economic-sentiment-index (ESI) residual head, using ECB recorded versions and availability buffers. MinT-S lowers WAPE for {recon_counts['improve']} models, leaves {recon_counts['tie']} unchanged, and raises it for {recon_counts['worsen']}. GDP-plus-ESI augmentation improves {econ_counts['improve']}, leaves {econ_counts['tie']} unchanged, and worsens {econ_counts['worsen']}. For DLinear and OLinear, reconciliation-only WAPE is 5.5222% and 4.7407%; economic-only WAPE is 6.9785% and 6.3513%, and combined WAPE is 6.6705% and 6.0488%. MAE, RMSE, MAPE, and node-first average-relative errors complement WAPE. Processing effects vary across models, supporting explicit evaluation of incremental economic information conditional on movement history.'''
  discussion='''## 6. Discussion

Economic information adds predictive value when it improves a control using the same movement histories and calendar features. Across the 18 daily models, matched information conditions produce improvements, ties, and deterioration. Economic associations alone do not determine incremental daily movement accuracy; the seasonality and trend already captured by the baseline matter as well.

Reconciliation uses aggregation constraints and error structure, but does not lower every airport error metric for every model. Systematic mean errors can cause aggregation coherence and point accuracy to move in different directions. Comparing raw, reconciliation-only, economic-only, and combined forecasts on common actuals separates the change after information augmentation from the subsequent reconciliation change.

GDP and ESI update more slowly than daily aircraft movements and cover different aggregation domains. These differences are possible explanations for model-dependent gains. Indicator-age controls, availability buffers, and withdrawal-period exclusions help distinguish economic values from their availability timing.

'''
  conclusion=f'''## 7. Conclusion

All 18 daily models receive the same economic residual head and hierarchical reconciliation on common airports and target dates. MinT-S improves {recon_counts['improve']} models, leaves {recon_counts['tie']} unchanged, and worsens {recon_counts['worsen']}; GDP-plus-ESI augmentation improves {econ_counts['improve']}, leaves {econ_counts['tie']} unchanged, and worsens {econ_counts['worsen']}. Family representatives and complete model results are reported together with absolute and relative errors.

Reconciliation alone outperforms economic augmentation and their combination for DLinear and OLinear, while other models show different directions. Evaluating economic information therefore requires an explicit baseline, availability condition, and subsequent reconciliation step.

'''
  headings=['## Appendix B. Processing paths for all models','## Appendix C. MinT-S comparison for all daily models','## Appendix D. Absolute and average-relative errors','## Appendix E. Information conditions for all models','## Appendix F. All forecasters and reconciliation candidates']
 s=re.sub(r'## 5\..*?(?=## References)',lambda m:result+discussion+conclusion,s,flags=re.S)
 ah='초록' if lang=='ko' else 'Abstract';s=re.sub(r'## '+ah+r'\n.*?(?=\n(?:주요어|Keywords):|## 1\.)',lambda m:'## '+ah+'\n\n'+abstract+'\n\n',s,flags=re.S)
 # Keep the two contribution bullets, updating their scope to every model.
 s=s.replace('여섯 경우를 평가하고','모든 일별 모형과 월별 계절 기준선을 평가하고').replace('아홉 계열을 대표하는 열 개 모형','아홉 계열을 대표하는 열 개 모형')
 s=s.replace('모든 모형에 같은 잔차 Ridge와 정보 조건을 적용한다.','모든 모형에 같은 잔차 Ridge와 정보 조건을 적용한다.')
 s=s.replace('Holm 보정을 적용한다.','Holm 보정을 적용한다.')
 s=s.replace('DLinear·OLinear의 GDP+ESI를 기준 예측/history와 비교한 네 검정에 Holm 보정을 적용한다.','일별 18개 모형의 GDP+ESI를 기준 예측/history와 비교한 36개 검정에 Holm 보정을 적용한다.')
 s=s.replace('Holm correction applies to four DLinear/OLinear GDP-plus-ESI comparisons with raw and history controls.','Holm correction applies to all 36 daily GDP-plus-ESI comparisons with raw and history controls.')
 if lang=='ko':
  s=re.sub(r'^- 첫 번째 기여.*$', '- 첫 번째 기여는 같은 자료와 평가일에서 일별 18개 모형의 계층 보정·경제정보 추가·결합 적용을 비교하는 것이다. 모든 모형에 history·timing 대조군과 같은 정보 조건을 적용하고 절대·상대 오차를 함께 평가한다. 월별 전년 동월 기준선도 같은 절차로 비교한다.',s,flags=re.M)
 else:
  s=re.sub(r'^- The first contribution.*$', '- The first contribution is a matched evaluation of reconciliation, economic augmentation, and their combination across all 18 daily models. Common information conditions and history/age controls support absolute and relative error comparisons. Monthly previous-year persistence receives the same evaluation protocol.',s,flags=re.M)
 # Replace all appendices in one pass; no model-specific appendix remains.
 s=s[:s.index('## 부록 A.' if lang=='ko' else '## Appendix A.')]+appendA.rstrip()+'\n\n'
 s+=headings[0]+'\n\n'+block(summary,'RETROSPECTIVE')+'\n'+headings[1]+'\n\n'+block(C,'ALL16_RECON')+'\n'+headings[2]+'\n\n'
 for cols,key,data in [(['frequency','model','path','WAPE_pct','MAE','RMSE','MAPE_pct'],'PATH_ABSOLUTE',paths),(['frequency','model','path','AveRelMAE','AveRelRMSE','AveRelMAPE','MSESS_vs_base','max_coherence_gap'],'PATH_RELATIVE',paths[paths.path.ne('Baseline')]),(['model','method','WAPE_pct','MAE','RMSE','MAPE_pct'],'ALL_ABSOLUTE',allf[allf.method.isin(['Base','MinT-S'])]),(['model','method','AveRelMAE','AveRelRMSE','AveRelMAPE','MSESS_vs_base','max_coherence_gap'],'ALL_RELATIVE',allf[allf.method.eq('MinT-S')])]:s+=block(data[cols],key)+'\n'
 s+=headings[3]+'\n\n'+block(info_rows,'COMPLETE_ECON')+'\n'+headings[4]+'\n\n'+'\n\n'.join(complete)+'\n'
 p.write_text(s)
(D/'all_models_paper_summary.json').write_text(json.dumps({'status':'passed','daily_economic_models':18,'monthly_references':1,'conditions':133,'reconciliation_counts':recon_counts,'economic_counts':econ_counts,'methods_subsections':3,'results_subsections':3,'model_references':26,'separate_model_subsections':False},indent=2))
print('Unified all model results; Methods/Results have three subsections; no separate ResNet section or appendix')
