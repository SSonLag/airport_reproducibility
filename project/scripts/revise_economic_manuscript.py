#!/usr/bin/env python3
"""Apply the six requested manuscript revisions to the bilingual source."""
from pathlib import Path
import re,json
import pandas as pd
D=Path('docs/paper_economic_latex_2026-11-02')
for lang in ['ko','en']:
 p=D/f'manuscript_{lang}.md';s=p.read_text()
 # Lead chapter 3 with the augmentation equation and its interpretation.
 a=s.index('## 3.');b=s.index('## 4.');ch=s[a:b];paras=ch.split('\n\n')
 if '### 3.1' not in ch:
  eq=next(i for i,x in enumerate(paras) if x.startswith(('증강 예측(o,h,n)','forecast_aug(o,h,n)')))
  lead=paras[eq-1:eq+2];remaining=paras[1:eq-1]+paras[eq+2:]
  s=s[:a]+paras[0]+'\n\n'+'\n\n'.join(lead+remaining).strip()+'\n\n'+s[b:]
 if lang=='ko':
  s=s.replace('달력 월 합계','월별 합계').replace('과거 시차·달력·노드 특징','과거 시차·예측 시점·노드 특징').replace('달력정보','예측 시점 정보').replace('달력 정보','예측 시점 정보').replace('달력 특징','예측 시점 특징').replace('달력','예측 시점')
  intro=r'''공항의 항공기 운항량 예측은 운영 자원 배치와 시설계획을 지원한다. 예측 대상인 출발·도착 횟수는 여객 수와 구별된다. 같은 여객 수요라도 항공사의 운항계획, 기재 구성과 공항 수용능력에 따라 필요한 운항 횟수가 달라질 수 있다. 따라서 경제활동과 항공 수요의 관계를 운항량 예측에 활용하려면 경제정보가 기존 예측에 더해 주는 정보를 직접 평가해야 한다.

최근 운항량 예측 연구는 공항 간 관계, 운항 스케줄과 기상 입력을 활용하고, 국가 단위 월별 예측에서는 계절성과 구조변화를 다룬다[1,2,4,6,7]. 장기 운항량 수요모형[9]은 경제정보의 활용 근거를 제공하지만, 장기 수요의 설명과 28일 운항량의 추가 예측력은 다른 문제다. 과거 운항량과 예측 시점 정보에 이미 반영된 추세·계절성이 있다면 경제지표를 더해도 오차가 줄지 않을 수 있다.

본 연구의 질문은 GDP·경제심리지수(ESI)를 추가했을 때 어떤 모형에서 오차가 줄고, 어떤 모형에서는 오히려 늘어나는가이다. 원형 Base와의 비교만으로는 경제정보의 역할을 구분하기 어렵다. 같은 잔차모형이 과거 운항량만으로 얻는 개선도 포함되기 때문이다. 이에 history와 지표 관측연령을 추가한 timing 대조군을 함께 구성하고, 같은 정보에 대한 경제정보 묶음의 추가 가치를 평가한다. 여기서 예측 시점 정보는 월의 주기적 위치 등 시간적 특징을 뜻한다. 경제정보는 공표 이력과 가용성 지연을 반영하며, 계층 보정 전후에도 같은 비교를 이어간다.

- 첫 번째 기여는 원형 예측의 개선과 기존 정보에 대한 추가 예측력을 구분하는 다중 모형 비교다. 71개 공항의 일별 18개 모형에 공통 잔차모형과 선정 절차를 적용하고, history·timing 대조군과 비교한다. 이를 통해 원형 대비 개선이 경제정보의 추가 이득으로 이어지는지, 이득이 모형 계열 전반에 걸쳐 나타나는지 평가한다.

- 두 번째 기여는 경제정보의 가용성과 계층 보정을 함께 고려한 추가효과 검증이다. 기록 버전·공표 지연·철회 처리에 따른 민감도를 비교하고, 경제정보 추가 전후와 계층 보정 전후의 WAPE 차이를 paired block bootstrap으로 평가한다. Test 공분산과 보정 행렬을 반복마다 재추정하여, 고정 행렬에 조건부인 비교와 불확실성을 반영한 비교를 구별한다.

'''
  related=r'''직접 운항량 예측 연구는 정보의 역할을 예측 시간 단위와 대상에 따라 구분할 필요가 있다. 최근 Alharbi[1]는 시간별 공항 교통량 예측에 그래프 표현을 추가했고, Kaş 외[2]는 통과편을 포함한 국가 월별 운항량에서 계절 모형과 rolling 1개월 예측을 평가했다. Masekoameng[3]은 남아공 월별 운항량에 경제·팬데믹 변수를 사용해 표본 내 적합도를 분석했다. 이 연구들은 외부 정보와 계절성의 활용 가능성을 보여주지만, 시간별 공항 교통량·국가 월별 교통량·일별 공항 출발 및 도착 합계는 동일한 예측 과업이 아니다.

단기 공항 예측에서는 운항에 가까운 정보가 주요 입력이 된다. Huang 외[4]와 Yan 외[7]는 공항 간 동적 관계와 운항 스케줄을 시간별 도착량 예측에 활용했다. Feng·Zhang[6]은 시간별 실현 처리량에서 교통·기상 관련 입력을 연구했다. Lancia·Lulli[8]는 유럽 공항의 도착 과정을, Wiryaningrum 외[5]는 발리 공항의 충격과 개입 모형을 분석했다. 이러한 결과는 운항의 시간적·공간적 구조를 반영할 근거를 제공한다. 다만 거시경제지표의 추가 가치를 평가할 때에는 이미 이용한 운항 이력과 예측 시점 정보를 공통 대조군으로 둘 필요가 있다.

경제적 설명과 예측 평가는 구별된다. 장기 운항량 모형[9]과 국가 간 교통 분석[10]은 경제변수를 고려할 근거를 제공한다. 그러나 경제활동과 교통의 관계가 관찰되거나 표본 내 적합도가 높아졌다는 사실만으로 기존 이력 대비 예측오차 감소를 판단할 수는 없다. 본 연구는 동일한 실측값·평가일·기준 예측을 유지하고 history, timing, GDP, GDP+ESI 조건을 비교한다. 비교 대상은 경제값·변화·관측연령을 포함한 정보 묶음이며, GDP와 ESI 각각의 독립 기여는 이 비교만으로 분리되지 않는다.

계층 보정은 경제정보가 바꾼 노드별 예측을 집계 관계에 맞추는 후속 단계다. MinT-S는 오차 공분산을 이용해 예측을 조정한다[15]. 따라서 경제정보가 개별 예측오차를 줄이는지와, 그 예측을 보정한 뒤에도 추가 이득이 남는지는 별도로 평가해야 한다. 본 연구는 기존 MinT-S를 공통 적용하고 경제정보의 추가효과를 보정 전후에 비교한다. 경제정보의 유용성이 기존 정보 집합과 후속 처리에 따라 어떻게 달라지는지가 분석의 초점이다.

'''
  metric=r'''평가 표본의 예측 기준 시점과 예측 시차 쌍을 $i=1,\ldots,T$, 노드를 $n=1,\ldots,N$으로 둔다. $e_{in}=y_{in}-\widehat y_{in}$일 때 노드별 오차는 다음과 같다[17].

$$
\begin{aligned}
\operatorname{MAE}_n&=T^{-1}\sum_i|e_{in}|,\qquad \operatorname{MSE}_n=T^{-1}\sum_i e_{in}^2,\\
\operatorname{RMSE}_n&=\sqrt{\operatorname{MSE}_n},\qquad
\operatorname{MAPE}_n=100T^{-1}\sum_i\frac{|e_{in}|}{|y_{in}|}.
\end{aligned}
$$

WAPE는 운항량이 큰 공항의 오차에 더 큰 비중을 둔다. 반면 AveRelMAE·AveRelRMSE·AveRelMAPE는 노드별 오차를 먼저 산출한 뒤 각 노드의 후보/기준 오차 비율을 동일 가중 기하평균한다. $L$은 MAE, RMSE 또는 MAPE이며 $c,b$는 후보와 기준 예측이다.

$$
\operatorname{AveRel}L=\left(\prod_{n=1}^{N}\frac{L_n^{c}}{L_n^{b}}\right)^{1/N},\qquad
\operatorname{MSESS}=1-\frac{\sum_{i,n}(e_{in}^{c})^2}{\sum_{i,n}(e_{in}^{b})^2}.
$$

AveRel 값이 1보다 작으면 기준보다 개선, 1이면 동일, 1보다 크면 악화다. 예를 들어 AveRelMAE=0.90은 노드별 MAE 비율의 기하평균이 0.90이라는 뜻이며, 합산 MAE가 반드시 10% 감소했다는 뜻은 아니다. MSESS는 0보다 크면 개선, 0이면 동일, 음수이면 악화이며 완전 예측의 값은 1이다. 상대지표의 기준은 원래 Base로 고정하므로 경제정보 없는 history 대비 추가 가치는 별도의 ΔWAPE로 판단한다.

MAE·RMSE는 일별 회/일, 월별 회/월 단위이고 MSE는 그 제곱이다. MAPE·WAPE는 %, AveRel과 MSESS는 무차원이다. 후보/기준 비율이 0이면 기하평균에 포함한다. 기준 오차가 0인 노드가 있으면 해당 상대지표를 결측으로 기록한다. MAPE는 평가 실측값에 0이 있으면 정의되지 않으며 해당 관측을 임의로 제거하지 않는다. 전체 계층·계층별·공항·개별 노드 및 예측 시차별 결과를 산출한다.

정합성 오차는 노드 예측과 공항 예측의 상향 합산값 간 절대 차이다. 그 최대·평균과 전체 예측 절대합으로 나눈 정규화 값을 제시한다. 값이 0에 가까울수록 계층 합계가 일치하며 예측 정확도와는 구별된다.'''
  stats=r'''paired moving-block bootstrap은 같은 예측 기준 시점 블록에서 모든 공항·예측 시차·비교조건을 함께 추출한다. 일별 주 분석의 블록 길이는 4개 기준 시점, 반복수는 4,999회다. 블록 길이 8·13은 각각 1,999회로 비교한다. 각 반복에서 같은 Test 표본의 오차 공분산·shrinkage 강도·MinT-S 행렬을 재추정하고 평가한다. 학습된 예측모형과 잔차모형 및 Validation 선택은 고정한다. 고정 행렬 조건부 구간은 별도 9,999회 분석으로 산출한다. 월별 참고 분석의 기본 블록은 6개이며 9·12개도 비교한다.

95% 구간은 개별 percentile 구간이다. 주 검정은 경제정보의 history 대비 추가효과를 보정 전·후 및 두 차이의 변화로 정의한 18×3=54개 비교에 Holm 보정을 적용한다. 보정 자체의 효과는 별도 54개 보조 검정군이다. 계층·시차 진단은 비교 종류별 BH-FDR로 보정한다. 표 2와 그림 2의 보정 구간은 행렬 재추정을 포함한다. Test에서 보정 통계량을 추정·평가하는 회고적 분석이며 재학습과 선택의 불확실성은 포함하지 않는다.'''
 else:
  intro=r'''Airport aircraft-movement forecasts support resource allocation and infrastructure planning. Aircraft movements count departures and arrivals rather than passengers. Fleet composition, operating schedules and capacity constraints can produce different movement counts for the same passenger demand. Economic information therefore requires a direct test of what it adds to movement forecasts.

Recent work exploits airport relationships, schedules and weather, while national monthly studies examine seasonality and structural change[1,2,4,6,7]. Long-term movement-demand models[9] motivate economic inputs, but explaining long-term demand and improving a 28-day movement forecast are different tasks. Movement histories and calendar features may already contain trends and seasonal patterns associated with economic conditions.

We ask which forecasting models gain accuracy from GDP and the economic sentiment index (ESI), and which incur additional error. Comparing an augmented forecast only with its raw base also includes gains obtainable from a history-only residual model. We therefore compare history and indicator-age controls under a common residual-head class and selection procedure. Recorded economic versions and availability buffers define the information available at each origin. Reconciliation provides a subsequent setting in which to reassess the same incremental comparison.

- The first contribution is a multi-model evaluation that separates improvement over a raw forecast from incremental predictive value conditional on existing information. Across 18 daily models and 71 airports, common residual-head and selection procedures support comparisons with history and age-only controls. This distinguishes raw-base improvements from economic-information gains and evaluates how broadly such gains occur across model families.

- The second contribution is an evaluation of incremental effects under economic-data availability and hierarchical reconciliation. Recorded versions, release buffers and withdrawal handling support availability sensitivities. Paired block inference compares economic increments before and after reconciliation, re-estimating Test covariances and reconciliation matrices in each replicate to distinguish conditional fixed-matrix comparisons from comparisons reflecting matrix-estimation uncertainty.

'''
  related=r'''Direct aircraft-movement forecasting studies differ in both temporal scale and target. Recent work by Alharbi[1] adds graph representations to hourly airport-traffic prediction. Kaş and colleagues[2] evaluate seasonal models and rolling one-month forecasts for national monthly traffic including overflights. Masekoameng[3] analyses in-sample fit for South African monthly movements with economic and pandemic variables. These settings motivate external information and seasonal modelling, but hourly airport traffic, national traffic and daily airport departures plus arrivals are distinct prediction tasks.

Short-term airport forecasting often uses inputs close to operations. Huang and colleagues[4] and Yan and colleagues[7] exploit dynamic airport relationships and schedules for hourly arrivals. Feng and Zhang[6] investigate traffic and weather inputs for realised hourly throughput. Lancia and Lulli[8] study European airport arrival processes, while Wiryaningrum and colleagues[5] analyse shocks and intervention models in Bali. These studies motivate temporal and spatial structure; a test of macroeconomic increments additionally requires controls retaining the movement history and calendar information already available to the forecaster.

Economic explanation and predictive evaluation address different questions. Long-term movement models[9] and cross-country traffic analysis[10] motivate economic variables. An economic association or improved in-sample fit alone does not determine whether adding those variables reduces forecast error conditional on history. We retain outcomes, evaluation dates and base forecasts across history, age-only, GDP and GDP-plus-ESI conditions. The evaluated bundle includes economic values, changes and indicator ages; these comparisons alone do not isolate the individual contributions of GDP and ESI.

Reconciliation subsequently adjusts node forecasts to aggregation constraints. MinT-S uses forecast-error covariance to make this adjustment[15]. Whether economic information improves node predictions and whether an incremental gain remains after reconciliation are consequently separate comparisons. We use the same established MinT-S procedure across information conditions and focus on how the value of economic information changes with the existing information set and subsequent processing.

'''
  metric=r'''Let $i=1,\ldots,T$ index forecast-origin/lead pairs and $n=1,\ldots,N$ index nodes. With $e_{in}=y_{in}-\widehat y_{in}$, node-level errors are[17]:

$$
\begin{aligned}
\operatorname{MAE}_n&=T^{-1}\sum_i|e_{in}|,\qquad \operatorname{MSE}_n=T^{-1}\sum_i e_{in}^2,\\
\operatorname{RMSE}_n&=\sqrt{\operatorname{MSE}_n},\qquad
\operatorname{MAPE}_n=100T^{-1}\sum_i\frac{|e_{in}|}{|y_{in}|}.
\end{aligned}
$$

WAPE gives greater weight to errors at airports with larger movement volumes. AveRelMAE, AveRelRMSE and AveRelMAPE instead compute each node's error first, then take an equally weighted geometric mean of candidate-to-base ratios. For $L$ equal to MAE, RMSE or MAPE, and candidate/base superscripts $c,b$:

$$
\operatorname{AveRel}L=\left(\prod_{n=1}^{N}\frac{L_n^{c}}{L_n^{b}}\right)^{1/N},\qquad
\operatorname{MSESS}=1-\frac{\sum_{i,n}(e_{in}^{c})^2}{\sum_{i,n}(e_{in}^{b})^2}.
$$

An AveRel value below, equal to or above 1 indicates improvement, equality or deterioration. AveRelMAE=0.90 means that the geometric mean of node-level MAE ratios is 0.90; pooled MAE need not fall by 10%. MSESS is positive for improvement, zero for equality and negative for deterioration; a perfect forecast scores 1. Relative metrics retain the raw Base denominator. Incremental value against history is evaluated separately using delta WAPE.

MAE and RMSE use movements/day for daily forecasts and movements/month for monthly forecasts; MSE uses squared units. MAPE and WAPE are percentages; AveRel metrics and MSESS are dimensionless. Zero candidate ratios are included. A zero base error makes the corresponding relative aggregate undefined. MAPE is undefined when the evaluation actuals contain zero; observations are not selectively dropped. Results cover the full hierarchy, individual levels, airports, nodes and leads.

Coherence error is the absolute difference between each node forecast and its bottom-up sum of airport forecasts. We report its maximum, mean and its sum normalised by the total absolute forecast. Values near zero indicate agreement with aggregation constraints; coherence and forecast accuracy measure different properties.'''
  stats=r'''Paired moving-block bootstrap draws the same origin blocks jointly for all airports, leads and information conditions. The primary daily block length is four origins with 4,999 replicates; lengths eight and thirteen use 1,999 replicates each. Each replicate re-estimates Test error covariances, shrinkage intensities and MinT-S matrices and evaluates the same resampled Test observations. Trained forecasters, residual heads and Validation selections remain fixed. A separate 9,999-replicate analysis conditions on fixed matrices. The monthly reference uses a primary block length of six and sensitivities of nine and twelve origins.

Intervals are pointwise percentile 95% intervals. The primary Holm family contains 18×3=54 comparisons: economic increments against history before and after reconciliation and their difference. Reconciliation effects form a separate secondary family of 54. Level/lead diagnostics use BH-FDR within each contrast. Reconciliation intervals in Table 2 and Figure 2 include matrix re-estimation. The design fits and evaluates reconciliation on Test retrospectively; retraining and selection uncertainty are outside this inference.'''
 s=re.sub(r'(?<=## 1\. )([^\n]+\n).*?(?=## 2\.)',lambda m:m.group(1)+'\n'+intro,s,flags=re.S)
 s=re.sub(r'(?<=## 2\. )([^\n]+\n).*?(?=## 3\.)',lambda m:m.group(1)+'\n'+related,s,flags=re.S)
 s=re.sub(r'<!-- FULL_METRIC_DEFINITION_START -->.*?<!-- FULL_METRIC_DEFINITION_END -->',lambda m:'<!-- FULL_METRIC_DEFINITION_START -->\n'+metric+'\n<!-- FULL_METRIC_DEFINITION_END -->',s,flags=re.S)
 s=re.sub(r'2,000(?:회| paired).*?(?=\n\n)',lambda m:stats,s,count=1,flags=re.S)
 # Numeric architecture lists must not be interpreted as literature citations.
 s=s.replace('BasicBlock [2,2,2,2]','BasicBlock (2/2/2/2)').replace('Bottleneck [3,4,6,3]','Bottleneck (3/4/6/3)')
 p.write_text(s)
print('Reordered augmentation model, strengthened bilingual introduction/related work and expanded metric definitions')
