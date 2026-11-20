#!/usr/bin/env python3
"""Structure related research around economics, incremental value and reconciliation."""
from pathlib import Path
import json
D=Path('docs/paper_economic_latex_2026-11-02')
KO='''### 2.1 항공기 운항량 예측과 경제정보

최근 직접 운항량 예측 연구는 시간 단위와 예측 대상에 따라 서로 다른 입력을 활용한다. Alharbi[1]는 시간별 공항 교통량 예측에 그래프 표현을 추가했고, Kaş 외[2]는 통과편을 포함한 국가 월별 운항량에서 계절 모형과 rolling 1개월 예측을 평가했다. Masekoameng[3]은 남아공 월별 운항량에 경제·팬데믹 변수를 사용해 표본 내 적합도를 분석했다. Huang 외[4]와 Yan 외[7]는 시간별 도착량 예측에 공항 간 관계와 운항 스케줄을 활용했고, Feng·Zhang[6]은 실현 처리량에서 교통·기상 입력을 연구했다. Lancia·Lulli[8]와 Wiryaningrum 외[5]는 각각 도착 과정과 충격·개입 모형을 다뤘다. 도착량, 처리량, 통과편을 포함한 국가 교통량은 공항 출발·도착 합계와 대상 범위가 다르므로, 성능 결과는 각 과업의 단위와 범위 안에서 비교해야 한다.

경제정보를 활용하는 연구는 운항량을 경제활동과 연결할 근거를 제공한다. Gelhausen 외[9]는 독일 공항의 여객 수와 운항량을 공적분 회귀모형으로 예측했고, Raheja 외[10]는 국가 간 교통을 분석했다. 이러한 연구의 경제적 관계는 GDP·ESI를 예측 입력으로 고려하는 동기가 된다. 다만 장기 수요 설명이나 표본 내 적합도 개선이 과거 운항량을 이용한 일별 예측의 오차 감소로 이어지는지는 별도의 문제다. 본 연구는 28일 운항량 예측에서 기존 이력·예측 시점 정보에 경제정보를 추가하는 비교를 수행한다.

### 2.2 기존 예측에 대한 정보의 추가 가치

추가 정보의 효과는 조정 전 예측을 명시한 비교에서 평가할 수 있다. Davydenko·Fildes[28]는 상품별 월별 수요에서 통계 예측과 전문가 조정 예측의 정확도를 비교하고, 노드별 MAE 비율을 기하평균하여 조정 효과를 평가했다. 이 연구는 추가 판단을 반영한 예측이 기준 예측보다 얼마나 개선되거나 악화되는지를 측정하는 비교 구조를 제공한다. 경제정보 잔차모형과 전문가 조정은 다른 처리지만, 추가 처리의 가치를 기준 예측과 구분해 평가한다는 점은 본 연구의 비교 설계와 연결된다.

경제정보를 추가한 예측을 원형 Base와만 비교하면 잔차모형 자체의 효과와 경제정보의 역할이 함께 포함된다. 과거 운항량만으로도 얻을 수 있는 개선을 구분하기 위해, 본 연구는 공통 잔차모형과 선정 절차를 사용하는 history 대조군을 둔다. 지표 관측연령을 추가한 timing 조건도 비교하여 가용 시점 정보를 포함한 경제정보 묶음의 추가 예측력을 평가한다. 따라서 Base 대비 변화는 전체 조정 효과를, history 대비 변화는 기존 정보에 대한 추가 가치를 나타낸다. 같은 모형 종류와 탐색 절차를 사용하되 조건별 설정은 Validation에서 각각 선택한다.

### 2.3 계층 예측과 reconciliation

계층 자료에서는 상위 총계와 하위 관측의 합이 일치하지만, 독립적으로 생성한 예측에는 같은 관계가 보장되지 않는다. Wickramasuriya 외[15]는 집계 제약을 만족하는 예측을 구성하기 위해 예측오차 공분산을 사용하는 MinT를 제시했다. 이 접근은 공항 예측만 합산하는 Bottom-Up과 달리 상위 수준의 예측도 조정에 활용할 수 있다. 본 연구의 국가·지역·전체 시계열은 선정된 공항 운항량의 합계이므로, 여러 수준의 예측을 함께 사용하려면 같은 집계 관계를 만족해야 한다.

본 연구는 수축 공분산을 사용하는 MinT-S를 공통 적용한다. 이때 정합성은 예측들의 합계 관계가 일치하는지를, WAPE·MAE·RMSE는 실측값에 대한 정확도를 나타낸다. MinT의 최소분산 성질은 불편성 등의 조건 아래 제시되므로[15], 모든 입력 예측에서 공항 WAPE가 감소한다고 전제할 수는 없다. 경제정보를 이용한 노드별 잔차모형도 정합성을 자동으로 보장하지 않으므로, 그 예측을 집계 관계에 맞춘 이후의 추가 가치를 함께 평가할 필요가 있다.

### 2.4 입력 예측과 보정 결과의 관계

최근 연구는 보정 결과가 입력 예측의 품질과 추정 방식에 의존한다는 점을 다룬다. Wang 외[30]는 일부 기준 예측의 품질이 낮을 때 이를 선택적으로 제외하는 reconciliation을 제시하고, 호주 노동력 및 국내 관광 자료에 적용했다. 이 연구는 전체 성능의 개선과 개별 시계열의 개선이 다를 수 있고, 보정에 포함하는 예측의 구성이 결과에 영향을 준다는 점을 보여준다. Møller 외[31]의 프리프린트는 보정 가중치를 일반선형모형의 모수로 추정하여 그 불확실성을 정량화하고, 스웨덴 전력 부하 예측에 적용했다. 이는 보정 행렬을 추정값으로 다룰 근거를 제공한다.

경제정보가 노드 예측을 바꾸면 보정에 사용하는 오차 공분산과 행렬도 달라질 수 있다. 따라서 경제정보의 보정 전 이득과 최종 정합 예측에서의 이득은 각각 평가해야 한다. 본 연구는 기존 MinT-S를 유지하면서 history와 경제정보 조건을 보정 전후에 비교하고, paired block bootstrap에서 공분산과 행렬을 재추정한다. 이 검증은 보정 가중치의 불확실성을 다룬 선행연구와 문제의식을 공유하지만, 추론 절차는 본 연구의 회고적 Test 추정·평가 설계에 따른다. 연구의 위치는 경제정보의 추가 예측력이 기존 정보와 후속 계층 조정에 따라 어떻게 달라지는지를 동일한 비교 구조에서 평가하는 데 있다.

'''
EN='''### 2.1 Aircraft-movement forecasting and economic information

Recent direct movement-forecasting studies use different inputs at different temporal scales. Alharbi[1] adds graph representations to hourly airport-traffic prediction, while Kaş and colleagues[2] evaluate seasonal models and rolling one-month forecasts of national traffic including overflights. Masekoameng[3] analyses in-sample fit of monthly South African movements with economic and pandemic variables. Huang and colleagues[4] and Yan and colleagues[7] use airport relationships and schedules for hourly arrivals; Feng and Zhang[6] investigate traffic and weather inputs for realised throughput. Lancia and Lulli[8] and Wiryaningrum and colleagues[5] examine arrival processes and shock/intervention models, respectively. Arrivals, throughput and national traffic including overflights differ from airport departures plus arrivals, so accuracy results require interpretation within each task's target and temporal scale.

Economic studies motivate relating movement forecasts to economic activity. Gelhausen and colleagues[9] forecast passengers and movements at German airports using cointegrated regression models, while Raheja and colleagues[10] analyse cross-country traffic. These relationships motivate considering GDP and ESI as inputs. However, long-term demand explanation and improved in-sample fit leave a separate question about daily forecast errors conditional on movement histories. We evaluate economic augmentation of existing history and calendar information for a 28-day movement forecast.

### 2.2 Incremental value relative to existing forecasts

Additional information can be evaluated against an explicitly defined forecast before adjustment. Davydenko and Fildes[28] compare statistical and expert-adjusted monthly SKU-demand forecasts, using a geometric aggregation of MAE ratios to assess adjustment effects. Their comparison measures improvement or deterioration relative to a benchmark. Expert adjustments and economic residual models are different treatments, but the benchmark-relative evaluation motivates separating additional processing from the forecasts already available.

Comparing an economic forecast only with raw Base combines the effect of residual modelling with the role of economic information. To distinguish gains obtainable from movement histories alone, we construct a history control with a common residual-head class and selection procedure. An indicator-age condition also evaluates the economic bundle relative to availability-timing information. Changes against Base describe the overall adjustment, whereas changes against history assess the increment conditional on existing information. Model classes and search procedures are shared, while each condition's settings are selected separately on Validation.

### 2.3 Hierarchical forecasting and reconciliation

Aggregated observations equal the sums of their constituent series, but independently generated forecasts need not satisfy these relationships. Wickramasuriya and colleagues[15] introduce MinT, which uses forecast-error covariance to construct forecasts satisfying aggregation constraints. Upper-level predictions can inform the adjustment, unlike a bottom-up approach using only bottom-level forecasts. Our country, regional and sample-total series sum movements at the selected airports, so joint use of forecasts across these levels requires the same aggregation agreement.

We apply the shrinkage-covariance version, MinT-S, across information conditions. Coherence measures agreement with aggregation relationships, while WAPE, MAE and RMSE measure accuracy against observations. MinT's minimum-variance property is derived under conditions including unbiasedness[15]; airport WAPE reductions are consequently evaluated rather than assumed. Node-specific economic residual models also need not produce coherent forecasts, motivating evaluation of their incremental value after aggregation adjustment.

### 2.4 Input forecasts and reconciliation outcomes

Recent work examines the dependence of reconciliation on input quality and estimation. Wang and colleagues[30] propose selecting which base forecasts enter reconciliation and apply the approach to Australian labour-force and domestic-tourism data. The study distinguishes overall gains from performance at individual series and demonstrates the relevance of input composition. The preprint by Møller and colleagues[31] estimates reconciliation weights as general-linear-model parameters to quantify their uncertainty, with an application to Swedish electricity-load forecasting. These studies motivate considering both input forecasts and estimation uncertainty when interpreting reconciliation outcomes.

Economic augmentation can change forecasts and therefore the error covariance and matrices used in reconciliation. Economic gains before adjustment and gains in final coherent forecasts require separate comparisons. Retaining established MinT-S, we compare history and economic conditions before and after reconciliation and re-estimate covariance and matrices within paired block bootstrap. This shares the concern about estimated reconciliation weights with earlier work, while using an inference procedure specific to our retrospective Test fitting/evaluation design. The empirical focus is the economic increment conditional on existing information and subsequent hierarchical adjustment within a common comparison structure.

'''
refs={30:'Wang, X., Hyndman, R. J., & Wickramasuriya, S. L. (2025). Optimal forecast reconciliation with time series selection. *European Journal of Operational Research*, 323(2), 455–470. https://doi.org/10.1016/j.ejor.2024.12.004',31:'Møller, J. K., Nystrup, P., Hjorth, P. G., & Madsen, H. (2024). Optimal Forecast Reconciliation with Uncertainty Quantification. *arXiv preprint*, arXiv:2402.06480. https://doi.org/10.48550/arXiv.2402.06480'}
for lang,body in [('ko',KO),('en',EN)]:
 p=D/f'manuscript_{lang}.md';s=p.read_text();a=s.index('## 2.');b=s.index('## 3.',a);heading=s[a:s.index('\n',a)];s=s[:a]+heading+'\n\n'+body+s[b:]
 for n,ref in refs.items():
  if f'[{n}] ' not in s.split('## References')[1]:
   pos=s.index('## 부록 A.' if lang=='ko' else '## Appendix A.');s=s[:pos].rstrip()+f'\n\n[{n}] {ref}\n\n'+s[pos:]
 p.write_text(s)
(D/'related_research_revision.json').write_text(json.dumps({'subsections':['Aircraft-movement forecasting and economic information','Incremental value relative to existing forecasts','Hierarchical forecasting and reconciliation','Input forecasts and reconciliation outcomes'],'new_references':2,'total_references':31,'new_method_claim':False,'resnet_diagnostics_included':False,'results_changed':False,'sources':{'wang2025':'https://researchmgt.monash.edu/ws/portalfiles/portal/685296897/648332943-oa.pdf','moller2024':'https://arxiv.org/abs/2402.06480'}},indent=2))
print('Related research structured into four bilingual subsections')
