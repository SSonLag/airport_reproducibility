#!/usr/bin/env python3
"""Display every model family in Results without filtering on observed performance."""
from pathlib import Path
import sys,re,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pandas as pd
from src.reexperiment import markdown_table
D=ROOT/'docs/paper_economic_latex_2026-11-02';M=ROOT/'outputs/full_metrics_2026-11-02'
FAMILIES=[
 ('Seasonal','계절 기준선',['seasonal_naive_7','seasonal_naive_364'],['seasonal_naive_7']),
 ('Statistical','전통 통계',['ets_ana_weekly','sarima_auto_weekly','arima'],['arima']),
 ('Regularized','정규화 선형회귀',['ridge','lasso'],['lasso']),
 ('Boosted trees','트리 부스팅',['xgboost','lightgbm'],['lightgbm']),
 ('Linear DL','선형 신경망',['linear','nlinear','dlinear','olinear'],['olinear']),
 ('Recurrent','순환 신경망',['lstm'],['lstm']),
 ('Attention','어텐션',['autoformer'],['autoformer']),
 ('MLP mixer','MLP 혼합',['timemixer'],['timemixer']),
 ('Residual CNN','잔차 합성곱',['resnet18','resnet50'],['resnet18','resnet50'])]
a=pd.read_csv(M/'airport_metrics.csv');a=a[a.study.eq('forecasters')];members=[m for _,_,ms,_ in FAMILIES for m in ms]
assert len(set(members))==len(members)==18 and set(members)==set(a.model)
rows=[]
for family,ko,ms,reps in FAMILIES:
 assert reps and set(reps)<=set(ms)
 for model in reps:
  for method in ['Base','MinT-S']:
   q=a[a.model.eq(model)&a.method.eq(method)];assert len(q)==1
   rows.append({'Family':family,'Model':model,'Method':method,**{k:float(q.iloc[0][k]) for k in ['WAPE_pct','MAE','RMSE','MAPE_pct','AveRelMAE','AveRelRMSE','AveRelMAPE','MSESS_vs_base']}})
f=pd.DataFrame(rows);f.to_csv(D/'family_representative_results.csv',index=False)
cols1=['Family','Model','Method','WAPE_pct','MAE','RMSE','MAPE_pct'];cols2=['Family','Model','Method','AveRelMAE','AveRelRMSE','AveRelMAPE','MSESS_vs_base']
display=f.copy()
display['Model']=display.Model.replace({'seasonal_naive_7':'Seasonal-7','arima':'ARIMA','lasso':'Lasso','lightgbm':'LightGBM','olinear':'OLinear','lstm':'LSTM','autoformer':'Autoformer','timemixer':'TimeMixer','resnet18':'ResNet-18','resnet50':'ResNet-50'})
for metric in ['WAPE_pct','MAE','RMSE','MAPE_pct','AveRelMAE','AveRelRMSE','AveRelMAPE','MSESS_vs_base']:display[metric]=display[metric].map(lambda value:f'{value:.4f}')
def table(cols,name):return '<!-- TABLE_'+name+'_START -->\n'+markdown_table(display.loc[(display.Method.ne('Base') & display.Model.ne('Seasonal-7')) if name=='FAMILY_RELATIVE' else display.index==display.index,cols].rename(columns={'WAPE_pct':'WAPE %','MAPE_pct':'MAPE %','MSESS_vs_base':'MSESS'}))+'\n<!-- TABLE_'+name+'_END -->\n'
for lang in ['ko','en']:
 p=D/f'manuscript_{lang}.md';s=p.read_text()
 if (D/'all_models_paper_summary.json').exists():
  for key,cols in [('FAMILY_ABSOLUTE',cols1),('FAMILY_RELATIVE',cols2)]:s=re.sub(r'<!-- TABLE_'+key+r'_START -->.*?<!-- TABLE_'+key+r'_END -->',lambda m:table(cols,key).strip(),s,flags=re.S)
  p.write_text(s);continue
 # Retain both full reconciliation matrices, moving them as a unit to Appendix G.
 blocks=[]
 for name in ['COMPLETE_RECON1','COMPLETE_RECON2']:
  m=re.search(r'<!-- TABLE_'+name+r'_START -->.*?<!-- TABLE_'+name+r'_END -->',s,re.S);assert m;blocks.append(m.group())
 if lang=='ko':
  method='### 4.6 모형 계열과 대표 모형\n\n예측모형은 학습 구조에 따라 계절 기준선, 전통 통계, 정규화 선형회귀, 트리 부스팅, 선형 신경망, 순환 신경망, 어텐션, MLP 혼합, 잔차 합성곱의 아홉 계열로 구분한다. 각 계열의 대표는 순서대로 Seasonal-7, ARIMA, Lasso, LightGBM, OLinear, LSTM, Autoformer, TimeMixer, ResNet-18·ResNet-50이다. 대표 목록은 모형의 구조와 비교 범위로 정하며, 두 ResNet은 깊이에 따른 차이를 함께 비교한다. 표 4는 같은 실측값과 평가일에서 Base·MinT-S의 절대오차를, 표 5는 MinT-S 보정 결과의 상대오차를 제시한다. 각 계열의 나머지 모형과 모든 보정 후보는 부록 G와 보충자료 S에 수록한다.\n\n'
  result='### 5.7 계열별 대표 모형 비교\n\n표 4와 표 5는 아홉 계열을 대표하는 열 개 모형을 비교한다. 계절 기준선의 WAPE는 보정 전후 같았으며 ARIMA·Lasso·LightGBM·OLinear·LSTM·Autoformer·TimeMixer·ResNet-50에서는 감소했다. ResNet-18에서는 증가했다. 계층 보정의 변화가 전통 통계·회귀·트리·여러 신경망 구조에서 관찰되는 동시에 같은 잔차 합성곱 계열 안에서도 깊이에 따라 다른 결과가 나타났다. 절대오차 표에는 WAPE·MAE·RMSE·MAPE를, 상대오차 표에는 세 AveRel 지표와 MSESS를 함께 제시한다. 경제정보·결합 적용의 여섯 기준 예측은 표 1에, 전체 일곱 정보 조건은 부록 F에 제시한다.\n\n'
  app='## 부록 G. 전체 모형과 보정 후보\n\n18개 모형의 기준 예측, 11개 보정 후보, Test WAPE로 선정한 고정·시차별 조합을 모두 제시한다. 전체 절대·상대 지표는 보충자료 S와 CSV에 수록한다.\n\n'
 else:
  method='### 4.6 Model families and representatives\n\nArchitecture defines nine families: seasonal baselines, classical statistical models, regularized linear regression, boosted trees, linear neural networks, recurrent networks, attention, MLP mixing, and residual convolutional networks. Their representatives are Seasonal-7, ARIMA, Lasso, LightGBM, OLinear, LSTM, Autoformer, TimeMixer, and ResNet-18/ResNet-50, respectively. This structural comparison fixes the representative list and includes both ResNet depths. Table 4 compares Base and MinT-S absolute errors on common actuals and evaluation dates; Table 5 reports relative errors for MinT-S only. Appendix G and Supplement S retain the other members and all reconciliation candidates.\n\n'
  result='### 5.7 Representative comparisons across model families\n\nTables 4 and 5 compare ten representatives spanning all nine families. Seasonal persistence is unchanged under reconciliation. WAPE falls for ARIMA, Lasso, LightGBM, OLinear, LSTM, Autoformer, TimeMixer, and ResNet-50, and rises for ResNet-18. Reconciliation changes therefore occur across statistical, regression, tree, and multiple neural architectures, with different outcomes for the two residual-convolutional depths. The absolute-error table contains WAPE, MAE, RMSE, and MAPE; the relative-error table contains all three AveRel metrics and MSESS. Table 1 reports economic and combined paths for six reference forecasts; Appendix F contains all seven information conditions.\n\n'
  app='## Appendix G. All forecasters and reconciliation candidates\n\nAll 18 forecasters, raw predictions, 11 reconciliation candidates, and Test-WAPE-selected fixed and lead-specific combinations are included. Supplement S and the companion CSV retain every absolute and relative metric.\n\n'
 s=re.sub(r'### 4\.6 .*?(?=## 5\.)','',s,flags=re.S);pos=s.index('## 5.');s=s[:pos]+method+s[pos:]
 s=re.sub(r'### 5\.7 .*?(?=## 6\.)',lambda m:result+table(cols1,'FAMILY_ABSOLUTE')+'\n'+table(cols2,'FAMILY_RELATIVE')+'\n',s,flags=re.S)
 s=re.sub(r'## (?:부록|Appendix) G\..*','',s,flags=re.S).rstrip()+'\n\n'+app+'\n\n'.join(blocks)+'\n';p.write_text(s)
coverage={'status':'passed','classification_basis':'architecture; fixed representative list, no Test-performance ranking','families':[{'family':en,'family_ko':ko,'members':ms,'representatives':reps} for en,ko,ms,reps in FAMILIES],'classified_models':18,'families_count':9,'representative_models':10,'result_rows':len(f),'full_results_preserved':True}
(D/'family_coverage_verification.json').write_text(json.dumps(coverage,ensure_ascii=False,indent=2))
print('Results now cover all nine families with ten representatives; complete matrices retained in Appendix G')
