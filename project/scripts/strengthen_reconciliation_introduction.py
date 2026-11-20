#!/usr/bin/env python3
"""Connect incremental economic information to hierarchy-coherent forecasting."""
from pathlib import Path
import re,json
D=Path('docs/paper_economic_latex_2026-11-02')
KO='''공항의 항공기 운항량 예측은 운영 자원 배치와 시설계획을 지원한다. 예측 대상인 출발·도착 횟수는 여객 수와 구별된다. 같은 여객 수요라도 항공사의 운항계획, 기재 구성과 공항 수용능력에 따라 필요한 운항 횟수가 달라질 수 있다. 따라서 경제활동과 항공 수요의 관계가 관찰되더라도, 경제정보가 공항 운항량 예측에 추가적인 정확도를 제공하는지는 별도로 평가해야 한다.

최근 운항량 예측 연구는 공항 간 관계, 운항 스케줄과 기상 입력을 활용하고, 국가 단위 월별 예측에서는 계절성과 구조변화를 다룬다[1,2,4,6,7]. 장기 운항량 수요모형[9]은 경제정보의 활용 근거를 제공하지만, 장기 수요를 설명하는 정보가 28일 운항량 예측에도 같은 이득을 주는 것은 아니다. 과거 운항량과 예측 시점 정보에 이미 추세와 계절성이 반영되어 있다면, 국내총생산(GDP)이나 경제심리지수(ESI)를 더해도 이용 가능한 정보가 중복될 수 있다. 분기·월별로 갱신되는 경제자료의 관측 시점과 공표 지연도 일별 예측에서 확보할 수 있는 추가 정보를 제한한다.

경제정보의 역할을 평가하려면 원형 예측의 개선과 기존 정보에 대한 추가 예측력을 구분해야 한다. 원형 Base에 잔차모형을 추가한 뒤 오차가 줄더라도, 그 개선은 과거 운항량과 예측 시점 특징만으로 얻을 수 있었을 가능성이 있다. 본 연구는 같은 잔차모형과 선정 절차를 사용하는 history 대조군을 구성하고, 경제정보를 추가한 예측이 그 대조군보다 정확한지를 비교한다. 지표의 관측연령을 추가한 timing 대조군도 함께 두어 값·변화·가용 시점을 포함한 경제정보 묶음을 평가한다. 여기서 예측 시점 정보는 월의 주기적 위치와 같은 시간적 특징을 뜻한다.

공항 운항량의 추가 예측력은 집계 관계 안에서도 평가할 필요가 있다. 본 연구의 71개 공항은 국가와 지역으로 묶이고, 상위 운항량은 선정된 공항의 출발·도착 횟수 합계로 정의된다. 따라서 공항·국가·지역·표본 전체의 예측은 같은 운항량을 서로 다른 집계 수준에서 나타낸다. 각 수준을 독립적으로 예측하면 국가 예측과 해당 공항 예측의 합이 서로 달라질 수 있다. 개별 공항의 오차가 작더라도 이러한 불일치가 남으면 공항별 운영 전망과 상위 수준의 교통 전망이 서로 다른 총량을 제시하게 된다. 여러 집계 수준에서 함께 사용할 예측에는 개별 정확도와 더불어 합계의 일관성, 즉 정합성이 필요하다.

계층 보정(reconciliation)은 독립적으로 생성한 예측을 이 집계 관계에 맞추는 역할을 한다. MinT는 예측오차 공분산을 활용해 여러 수준의 예측을 결합한다[15]. 공항 예측을 단순 합산하는 경우와 달리 상위 수준의 예측도 조정에 활용할 수 있다. 본 연구는 수축 공분산을 사용하는 MinT-S를 적용하여 경제정보를 평가하는 과정에 정합성 요구를 포함한다. 정합성의 확보와 공항 WAPE의 감소는 별개의 평가 대상이므로, 보정이 정확도를 항상 개선한다고 전제하지 않고 두 지표를 함께 살펴본다.

경제정보 추가와 계층 보정은 서로 다른 정보를 이용하지만 적용 결과는 연결된다. 경제정보는 각 노드의 예측값을 바꾸고, 계층 보정은 노드 간 집계 관계와 오차 구조를 이용해 그 예측을 다시 조정한다. 같은 GDP·ESI를 입력하더라도 노드별 잔차모형의 반응이 다르면 추가 예측이 집계 관계를 자동으로 만족하지는 않는다. 또한 입력 예측이 바뀌면 보정에 사용하는 오차 공분산도 달라진다. 경제정보가 보정 전에 제공한 이득이 최종 정합 예측에도 남는지, 또는 보정 후에 경제정보 없는 예측과의 차이가 줄거나 커지는지를 확인해야 하는 이유다. 이를 위해 history와 경제정보 예측을 보정 전후에 각각 비교한다. Base·보정만·경제정보 추가만·결합 경로는 전체 처리 결과를 보여주고, history 대비 비교는 그중 기존 정보에 대한 경제정보의 추가 가치를 평가한다.

본 연구는 유럽 공항 71개와 103개 계층 노드에서 일별 18개 모형에 공통 정보 조건을 적용한다. 경제자료의 기록 버전과 가용성 지연을 반영하고, 같은 평가 관측에서 경제정보 추가 전후 및 계층 보정 전후의 WAPE와 절대·상대오차를 비교한다. 보정 통계량을 Test에서 추정하는 실험 절차에 맞춰 paired block bootstrap에서 공분산과 보정 행렬을 재추정한다. 연구의 초점은 경제정보가 기존 정보에 더해 제공하는 예측력이 모형과 후속 집계 조정에 따라 어떻게 달라지는가에 있다.

- 첫 번째 기여는 운항 이력과 예측 시점 정보가 주어진 상태에서 경제정보의 추가 예측력을 구분하는 다중 모형 비교다. 일별 18개 모형에 공통 잔차모형과 선정 절차를 적용하고 history·timing 대조군과 비교하여, 원형 Base 대비 개선과 경제정보 묶음의 추가 이득을 각각 평가한다. 기록 버전·가용성 지연·철회 처리에 따른 민감도도 같은 비교 구조에서 확인한다.

- 두 번째 기여는 경제정보의 추가 가치를 보정 전 예측과 정합성을 갖춘 보정 후 예측에서 연계해 평가하는 것이다. history와 경제정보 조건에 같은 MinT-S 절차를 적용하고, 경제정보의 추가효과와 보정에 따른 그 차이의 변화를 비교한다. 공분산과 보정 행렬의 재추정을 포함한 구간 및 다중비교 보정으로, 경제정보의 이득이 최종 집계 조정 이후에도 확인되는지를 평가한다.

'''
EN='''Airport aircraft-movement forecasts support resource allocation and infrastructure planning. Aircraft movements count departures and arrivals rather than passengers. Fleet composition, operating schedules and capacity constraints can produce different movement counts for the same passenger demand. An association between economic activity and air transport therefore requires a separate evaluation of whether economic information improves airport-movement forecasts.

Recent research exploits airport relationships, schedules and weather, while national monthly studies examine seasonality and structural change[1,2,4,6,7]. Long-term movement-demand models[9] motivate economic inputs, but information explaining long-term demand need not yield the same gains for a 28-day forecast. Movement histories and calendar features may already capture trends and seasonal patterns associated with gross domestic product (GDP) and the economic sentiment index (ESI). Quarterly or monthly updates and publication delays further constrain the additional information available to daily forecasts.

Evaluating economic information requires separating improvement over a raw forecast from predictive value conditional on existing information. Adding a residual model may improve raw Base forecasts even when the same gain is obtainable from movement history and calendar features alone. We therefore construct a history control using the same residual-head class and selection procedure, and compare it with an economically augmented forecast. An indicator-age control additionally supports evaluation of the bundle of economic values, changes and availability timing.

Incremental predictive value also needs to be evaluated within the aggregation structure of aircraft movements. The 71 airports in this study are grouped by country and region, and upper-level totals are defined as sums of departures and arrivals at the selected airports. Airport, country, regional and sample-total forecasts thus describe the same movements at different aggregation levels. Independently generated forecasts need not add up: a country forecast can differ from the sum of its airport forecasts. Accurate individual forecasts can consequently present inconsistent totals when airport operations and aggregate traffic outlooks are considered together. Forecasts intended for joint use across levels require aggregation agreement, or coherence, alongside accuracy.

Reconciliation adjusts independent forecasts to these aggregation constraints. MinT combines forecasts using their error covariance[15], allowing upper-level predictions to inform the adjustment rather than relying only on bottom-up sums. We apply its shrinkage-covariance version, MinT-S, to evaluate economic information under a coherence requirement. Coherence and airport WAPE remain separate outcomes, so accuracy gains from this adjustment are evaluated rather than assumed.

Economic augmentation and reconciliation use different information, but their outcomes are connected. Economic inputs alter node forecasts; reconciliation subsequently adjusts those forecasts using aggregation relationships and error structure. Even common GDP and ESI inputs do not ensure coherent augmented forecasts when node-specific residual models respond differently. Changing the forecasts also changes the errors used to estimate reconciliation covariance. A gain before reconciliation may therefore persist, diminish or increase in the final coherent forecast. We compare history and economically augmented forecasts both before and after reconciliation to evaluate this possibility. Raw, reconciliation-only, economic-only and combined paths describe overall processing outcomes, while comparisons against history assess the economic increment conditional on existing information.

The empirical study applies common information conditions to 18 daily models across 71 European airports and 103 hierarchy nodes. Recorded economic versions and availability buffers define the information set. WAPE and absolute and relative errors compare economic augmentation and subsequent reconciliation on identical evaluation observations. Paired block inference re-estimates covariance and reconciliation matrices to reflect the protocol that fits reconciliation statistics on Test. The central question is how the predictive value added by economic information depends on the model and subsequent aggregation adjustment.

- The first contribution is a multi-model comparison distinguishing economic increments conditional on movement histories and calendar features from improvement over raw Base forecasts. Common residual-head and selection procedures across 18 daily models support comparisons with history and indicator-age controls. Recorded versions, availability buffers and withdrawal handling are evaluated within the same comparison structure.

- The second contribution is a linked evaluation of economic increments before reconciliation and after imposing forecast coherence. The same MinT-S procedure is applied to history and economic conditions to compare incremental effects and their change after reconciliation. Intervals incorporating covariance and matrix re-estimation, together with multiplicity adjustment, assess whether economic gains remain evident in the final aggregation-adjusted forecasts.

'''
for lang,body in [('ko',KO),('en',EN)]:
 p=D/f'manuscript_{lang}.md';s=p.read_text();a=s.index('## 1.');b=s.index('## 2.',a);heading=s[a:s.index('\n',a)];p.write_text(s[:a]+heading+'\n\n'+body+s[b:])
(D/'introduction_revision.json').write_text(json.dumps({'scope':'Introduction only; Related research unchanged','reconciliation_rationale':['joint use of forecasts across aggregation levels','independently forecast totals may disagree','upper-level predictions enter adjustment','economic augmentation changes input forecasts and error covariance','matched history comparison before and after coherence'],'contributions':2,'new_algorithm_claim':False,'resnet_diagnostics_included':False,'result_tables_changed':False},indent=2))
print('Bilingual Introduction rewritten around economic increments and the need for reconciliation')
