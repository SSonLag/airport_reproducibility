#!/usr/bin/env python3
"""Frame the manuscript around adding economic information to an existing information set."""
from pathlib import Path
import re,json
D=Path(__file__).resolve().parents[1]/'docs/paper_economic_latex_2026-11-02'
for lang in ['ko','en']:
 p=D/f'manuscript_{lang}.md';s=p.read_text()
 if lang=='ko':
  title='항공기 운항량 예측에서 경제정보의 추가 가치: 과거 운항량·달력정보 대비 검증'
  abstract='''본 연구는 과거 운항량과 달력정보를 이용하는 예측에 GDP·경제심리지수(ESI)를 추가했을 때 얻는 오차 감소와 발생하는 오차 증가를 평가한다. 71개 유럽 공항과 103개 계층 노드에서 일별 18개 모형에 공통 잔차모형·정보 조건을 적용했다. 학습은 2016–2021년, 검증은 2022년, 평가는 2023년 1월–2026년 3월이다. 경제자료는 ECB 기록 이력과 가용성 지연을 반영했다. 경제정보 없는 history 잔차 대조군과 비교하면 GDP+ESI 추가는 2개 모형에서 WAPE를 낮췄고, 1개에서는 같았으며, 15개에서는 높였다. 원형 Base 대비로는 3개 개선·1개 동일·14개 악화였다. LSTM은 Base 대비 개선됐지만 history 대조군보다 나빴으며, Autoformer와 ResNet-18은 history 대비 각각 0.7299%p와 1.8729%p 개선됐다. MAE·RMSE·MAPE와 노드별 평균 상대오차를 함께 비교하고, 이후 계층 보정이 경제정보 적용 결과를 어떻게 바꾸는지도 평가했다. 경제정보의 추가 가치는 기준모형과 기존 정보 집합에 따라 달랐다.'''
  contribution='- 첫 번째 기여는 과거 운항량·달력정보가 주어진 상태에서 경제정보를 추가했을 때의 예측오차 변화를 일별 18개 모형에서 검증하는 것이다. 동일한 잔차모형·선정 절차를 사용하는 history·timing 대조군과 비교해 경제정보 묶음의 추가 예측력을 평가한다. 원형 Base 대비 변화와 기존 정보 대조군 대비 변화를 각각 산출한다.'
  motivation='과거 운항량과 달력정보는 계절성과 최근 추세를 제공한다. GDP·ESI를 더했을 때의 추가 가치는 같은 기존 정보를 사용하는 대조군보다 오차를 줄이는지로 평가한다. 경제정보의 값·변화·관측연령을 포함한 예측을 history 및 timing 대조군과 비교하고, 이후 계층 보정에서 그 차이가 어떻게 달라지는지도 살펴본다.'
  result='''### 5.1 기존 정보 대비 경제정보의 추가 효과

경제정보 없는 history 잔차 대조군 대비 GDP+ESI 추가는 일별 18개 모형 중 2개에서 WAPE를 낮췄고 1개에서는 같았으며 15개에서는 높였다. timing 대조군과 비교해도 개선·동일·악화 모형 수는 2·1·15개였다. 원형 Base 대비 변화는 3개 개선·1개 동일·14개 악화였다. 표 1과 그림 1은 경제정보 적용 전후와 이후 계층 보정의 전체 경로를 보여주며, 기존 정보만 사용하는 잔차 대조군과의 비교는 표 2·3 및 그림 2에 제시한다. 모든 모형과 정보 조건은 부록에 수록한다.

'''
  conclusion='''## 7. 결론

기존 운항량·달력정보에 경제정보를 추가하는 것은 모형에 따라 이득·동일·손실을 가져왔다. 같은 history 잔차 대조군 대비 일별 18개 모형 중 2개에서 개선, 1개에서 동일, 15개에서 악화가 나타났다. Base 대비 개선 모형은 3개였지만, LSTM에서는 history만 사용한 잔차모형이 경제정보 모형보다 좋았다. 따라서 원형 대비 개선량과 기존 정보에 대한 추가 예측력을 나누어 평가해야 한다.

계층 보정은 경제정보 적용 이후의 집계 조정 단계로 비교했다. 경제정보 추가에 따른 변화와 이후 보정에 따른 변화를 각각 산출하면 결합 예측의 최종 성능이 어디에서 얻어졌는지 확인할 수 있다. 경제정보의 활용은 입력변수의 수보다 기존 정보·기준모형·가용성 조건 아래에서 실제로 얻는 예측오차 감소를 기준으로 판단할 필요가 있다.

'''
  ah='초록'
 else:
  title='The Incremental Predictive Value of Economic Information for Airport Aircraft Movements'
  abstract='''We evaluate the error reductions and increases obtained by adding GDP and the economic sentiment index (ESI) to forecasts using movement histories and calendar information. Eighteen daily models share residual-head and information-condition protocols on 71 European airports and 103 aggregation nodes. Training covers 2016–2021, validation 2022, and evaluation January 2023–March 2026. Economic features use ECB recorded versions and availability buffers. Relative to a history-only residual control, GDP plus ESI lowers WAPE for two models, leaves one unchanged, and raises error for fifteen. Relative to raw forecasts, three improve, one is unchanged, and fourteen deteriorate. LSTM improves over its raw base but underperforms its history control; Autoformer and ResNet-18 improve over history by 0.7299 and 1.8729 percentage points. MAE, RMSE, MAPE, and node-first average-relative errors complement WAPE. Subsequent reconciliation shows how aggregation adjustments alter the economic-augmentation outcomes. The incremental value of economic information depends on the baseline model and existing information set.'''
  contribution='- The first contribution is an evaluation of forecast-error changes after adding economic information conditional on movement histories and calendar features across all 18 daily models. History and indicator-age controls use the same residual-head class and selection procedure. Changes against raw forecasts and incremental changes against existing-information controls are evaluated separately.'
  motivation='Movement histories and calendar features already capture seasonality and recent trends. The incremental value of GDP and ESI is evaluated against controls using the same existing information. Forecasts containing economic values, changes, and indicator ages are compared with history and age-only controls; subsequent reconciliation examines how aggregation adjustments alter these differences.'
  result='''### 5.1 Incremental effects of economic information

Against the history-only residual control, GDP plus ESI lowers WAPE for two of the 18 daily models, leaves one unchanged, and raises error for fifteen. The counts against the age-only control are also two improvements, one tie, and fifteen deteriorations. Against raw forecasts, three improve, one is unchanged, and fourteen deteriorate. Table 1 and Figure 1 show the overall paths before and after economic augmentation and subsequent reconciliation. Tables 2–3 and Figure 2 provide comparisons with residual controls using existing information. Appendices retain every model and information condition.

'''
  conclusion='''## 7. Conclusion

Adding economic information to movement histories and calendar features produces model-dependent gains, ties, and losses. Against a matched history-only residual control, two of the 18 daily models improve, one is unchanged, and fifteen deteriorate. Three improve against their raw bases, but LSTM is more accurate with history alone than with economic augmentation. Improvement over an unadjusted base and incremental predictive information are therefore distinct quantities.

Reconciliation is evaluated as a subsequent aggregation adjustment. Measuring economic-augmentation changes and subsequent reconciliation changes separately identifies where the final combined forecast gains or loses accuracy. Economic inputs should be judged by their observed error reduction conditional on the existing information set, baseline model, and availability conditions.

'''
  ah='Abstract'
 s=re.sub(r'^# .*$',lambda m:'# '+title,s,count=1,flags=re.M)
 s=re.sub(r'## '+ah+r'\n.*?(?=\n(?:주요어|Keywords):|## 1\.)',lambda m:'## '+ah+'\n\n'+abstract+'\n\n',s,flags=re.S)
 s=re.sub(r'^- (?:첫 번째 기여|The first contribution).*$',lambda m:contribution,s,flags=re.M)
 if lang=='ko':s=s.replace('계층 보정은 집계 관계와 예측오차 공분산을 이용하고, 경제정보 추가는 각 노드의 예측을 바꾼다. 기준 예측, 계층 보정만, 경제정보 추가만, 결합 적용을 구분하면 두 처리의 개별 결과와 결합 결과를 비교할 수 있다.',motivation)
 else:s=s.replace('Reconciliation uses aggregation constraints and error covariances, while economic augmentation changes node forecasts. Raw, reconciliation-only, economic-only, and combined conditions separate the processing paths.',motivation)
 s=re.sub(r'### 5\.1 [^\n]+\n.*?(?=<!-- TABLE_THREE_PATHS_START -->)',lambda m:result,s,flags=re.S)
 s=re.sub(r'## 7\..*?(?=## References)',lambda m:conclusion,s,flags=re.S)
 if lang=='ko':
  s=re.sub(r'계층 보정만 적용한 DLinear·OLinear WAPE는.*?(?=\n\n### 5\.2)', 'DLinear의 WAPE는 history 5.8742%에서 GDP+ESI 6.9785%로, OLinear는 5.1906%에서 6.3513%로 증가했다. 이후 계층 보정을 적용하면 경제정보 예측의 WAPE는 각각 6.6705%, 6.0488%가 된다. 경제정보 추가 단계의 증가량과 후속 보정 단계의 감소량을 각각 계산해 결합 예측의 최종 오차를 평가한다.',s,flags=re.S)
 else:
  s=re.sub(r'Reconciliation-only WAPE is 5\.5222% for DLinear.*?(?=\n\n### 5\.2)', 'DLinear WAPE rises from 5.8742% with history to 6.9785% with GDP plus ESI; OLinear rises from 5.1906% to 6.3513%. Subsequent reconciliation gives 6.6705% and 6.0488%, respectively. The economic-augmentation increase and subsequent reconciliation reduction are calculated separately to interpret final combined errors.',s,flags=re.S)
 s=s.replace('모형 계열별 보정·경제정보 추가의 WAPE 변화와 개별 95% 구간.','경제정보의 history 대비 추가 오차 변화와 이후 비교 단계의 개별 95% 구간.').replace('Reconciliation and economic-augmentation WAPE changes with pointwise 95% intervals.','Economic-information changes against history and reconciliation changes against raw forecasts, with pointwise 95% intervals.')
 p.write_text(s)
(D/'research_focus.json').write_text(json.dumps({'primary_question':'incremental predictive value of economic information conditional on history/calendar','primary_control':'history-only residual head','secondary_control':'history plus indicator ages','economic_bundle':'GDP/ESI values, changes, and availability ages','primary_counts_vs_history':{'improve':2,'tie':1,'worsen':15},'counts_vs_raw':{'improve':3,'tie':1,'worsen':14},'reconciliation_role':'subsequent aggregation adjustment','ablation_status':'GDP/ESI complete four-cell value-only ablation remains pending; no completion claim'},ensure_ascii=False,indent=2))
print('Economic-information increment is now the primary narrative; matched history controls lead the interpretation')
