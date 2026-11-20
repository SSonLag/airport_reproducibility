#!/usr/bin/env python3
"""Refresh manuscript metric tables from verified forecast metrics; keep narrative separate."""
from pathlib import Path
import sys,re,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pandas as pd
from src.reexperiment import markdown_table
D=ROOT/'docs/paper_economic_latex_2026-11-02';M=ROOT/'outputs/full_metrics_2026-11-02'

def main():
 a=pd.read_csv(M/'three_path_all_metrics.csv');f=pd.read_csv(M/'airport_metrics.csv');f=f[f.study.eq('forecasters')&f.method.isin(['Base','MinT-S'])].copy()
 rename={'frequency':'Freq','model':'Model','path':'Path','method':'Method','WAPE_pct':'WAPE %','MAPE_pct':'MAPE %','MSESS_vs_base':'MSESS','max_coherence_gap':'Max gap'}
 a['model']=a.model.replace({'seasonal_naive_7':'Seasonal-7','seasonal_naive_12':'Seasonal-12'})
 a['path']=a.path.replace({'Baseline':'Base','Baseline+Recon':'Recon','Economic':'Econ','Economic+Recon':'Econ+Recon'})
 def table(data,cols,name):return '<!-- TABLE_'+name+'_START -->\n'+markdown_table(data[cols].rename(columns=rename))+'\n<!-- TABLE_'+name+'_END -->\n'
 tables=[table(a,['frequency','model','path','WAPE_pct','MAE','RMSE','MAPE_pct'],'PATH_ABSOLUTE'),table(a,['frequency','model','path','AveRelMAE','AveRelRMSE','AveRelMAPE','MSESS_vs_base','max_coherence_gap'],'PATH_RELATIVE'),table(f,['model','method','WAPE_pct','MAE','RMSE','MAPE_pct'],'ALL_ABSOLUTE'),table(f,['model','method','AveRelMAE','AveRelRMSE','AveRelMAPE','MSESS_vs_base','max_coherence_gap'],'ALL_RELATIVE')]
 for lang in ['ko','en']:
  p=D/f'manuscript_{lang}.md';s=p.read_text()
  # Correct the previous whole-introduction itemization: keep only contribution bullets.
  start=s.index('## 1.');end=s.index('## 2.');intro=s[start:end];paras=intro.split('\n\n');seen=0;bullet_count=sum(para.startswith('- ') for para in paras)
  for i,para in enumerate(paras):
   if para.startswith('- '):
    seen+=1
    if bullet_count==5 and seen<=3:paras[i]=para[2:]
  s=s[:start]+'\n\n'.join(paras)+s[end:]
  if lang=='ko':
   method='MAE는 절대오차 평균, MSE는 제곱오차 평균, RMSE는 MSE의 제곱근, MAPE는 절대 백분율 오차 평균이다. AveRelMAE·AveRelRMSE·AveRelMAPE는 각 노드의 시간 오차 지표를 먼저 계산하고, 같은 노드의 후보/기준 오차 비율을 해당 계층의 전체 노드에 대해 동일 가중 기하평균한다. 경제정보 추가 및 결합의 분모는 원래 기준 예측으로 통일한다. 비율 0은 포함하며, 기준 오차가 0이거나 MAPE의 실측값에 0이 있으면 해당 상대지표를 결측으로 기록한다. MSESS는 1−후보 MSE/기준 MSE로 정의한다. 최대·평균·정규화 정합성 오차도 산출한다. 전체 계층 103개 노드, 계층별, 공항 71개, 개별 노드와 예측 시차별로 평가한다. MAE·RMSE의 단위는 일별 예측에서 회/일, 월별 예측에서 회/월이며 MSE는 해당 단위의 제곱이다. 정합성 차이는 각 노드 예측의 운항 횟수 단위로 계산한다.'
   title='## 부록 D. 전체 오차 지표 및 상대지표'
   pre='표 D1과 D2는 기준 및 세 적용 경로의 공항 수준 오차를 제시한다. 표 D3과 D4는 전체 일별 예측모형의 보정 전후를 비교한다. Base는 기준 예측, Recon은 MinT-S, Econ은 GDP+ESI 추가, Econ+Recon은 결합 적용이다. MAPE와 WAPE는 %이며 상대지표는 무차원이다. Max gap은 모든 계층 노드에서 공항 예측을 합산한 값과 각 노드 예측 간 최대 절대 차이다.'
   result='### 5.5 추가 오차 지표\n\nDLinear의 MAE는 기준 23.2339에서 계층 보정 후 22.1733으로, RMSE는 39.5786에서 37.3848로 감소했다. OLinear의 MAE는 20.8416에서 19.0352로, RMSE는 36.2966에서 32.8118로 감소했다. 두 모형의 보정 후 AveRelMAE·AveRelRMSE·AveRelMAPE는 모두 1보다 작았다. GDP+ESI 추가만 적용한 경우에는 세 상대지표가 모두 1보다 컸고, 결합 적용에서도 1보다 큰 값이 남았다. 보정만 적용한 MSESS는 각각 0.1078과 0.1828이었다. 공항별 동일 가중 상대지표와 제곱오차에서도 두 모형의 보정 효과 및 경제정보 추가의 오차 증가가 관찰된다. 전체 수치는 부록 D에 제시한다.\n\n'
  else:
   method='MAE is the mean absolute error, MSE the mean squared error, RMSE its square root, and MAPE the mean absolute percentage error. AveRelMAE, AveRelRMSE, and AveRelMAPE first compute each node’s metric over time, divide it by the same node’s baseline metric, and take the equally weighted geometric mean across all nodes in the level. Economic and combined paths share the original raw baseline denominator. Zero ratios are retained; zero baseline errors or zero actuals in MAPE yield undefined relative metrics. MSESS is 1 minus candidate MSE divided by baseline MSE. Maximum, mean, and normalized coherence gaps are also calculated. Evaluation covers all 103 nodes, each level, 71 airports, individual nodes, and each forecast lead. MAE and RMSE are in movements per day for daily forecasts and movements per month for monthly forecasts; MSE uses squared units. Coherence gaps use the movement-count units of the forecasts.'
   title='## Appendix D. Absolute and average-relative errors'
   pre='Tables D1 and D2 report airport errors for the baseline and three processing paths. Tables D3 and D4 compare raw and reconciled forecasts for every daily forecaster. Base is the raw forecast, Recon is MinT-S, Econ adds GDP plus ESI, and Econ+Recon combines the two. WAPE and MAPE are percentages; relative errors are dimensionless. Max gap is the largest absolute difference between a node forecast and the forecast aggregated from airport nodes.'
   result='### 5.5 Additional error metrics\n\nReconciliation reduces DLinear MAE from 23.2339 to 22.1733 and RMSE from 39.5786 to 37.3848. OLinear MAE falls from 20.8416 to 19.0352 and RMSE from 36.2966 to 32.8118. All three average-relative errors are below one after reconciliation for both models. They exceed one with GDP-plus-ESI augmentation alone and remain above one in the combined path. Reconciliation-only MSESS is 0.1078 and 0.1828, respectively. The two models therefore show reconciliation gains and economic-augmentation deterioration in equally weighted airport-relative errors and squared errors as well. Appendix D provides all values.\n\n'
  marker='<!-- FULL_METRIC_DEFINITION_START -->';block=marker+'\n'+method+'\n<!-- FULL_METRIC_DEFINITION_END -->'
  if marker in s:s=re.sub(marker+r'.*?<!-- FULL_METRIC_DEFINITION_END -->',lambda m:block,s,flags=re.S)
  else:
   anchor='2,000회 paired' if lang=='ko' else 'A paired moving-block'
   pos=s.find(anchor)
   if pos<0:pos=s.index('### 4.4')
   s=s[:pos]+block+'\n\n'+s[pos:]
  s=re.sub(r'### 5\.5 .*?(?=## 6\.)','',s,flags=re.S);pos=s.index('## 6.');s=s[:pos]+result+s[pos:]
  s=re.sub(r'## (?:부록|Appendix) D\..*','',s,flags=re.S).rstrip()+'\n\n'+title+'\n\n'+pre+'\n\n'+'\n'.join(tables)
  p.write_text(s)
 for f in ['three_path_all_metrics.csv','airport_metrics.csv'] :shutil.copy2(M/f,D/f)
 print('Metric appendix and contribution-only bullets refreshed')
if __name__=='__main__':main()
