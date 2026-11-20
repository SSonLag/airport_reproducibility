#!/usr/bin/env python3
"""Align experimental design with recorded model, head and inference protocols."""
from pathlib import Path
import re,json
D=Path('docs/paper_economic_latex_2026-11-02')
DATA_KO='''EUROCONTROL 일별 총운항량 FLT_TOT_1은 출발 FLT_DEP_1과 도착 FLT_ARR_1의 합이며 단위는 회/일이다. 관측이 완비된 71개 공항의 3,743일 자료를 사용한다. 계층은 표본 전체 1개·지역 4개·국가 27개·공항 71개의 103개 노드로 구성하며, 상위 합계는 선정된 공항의 운항 횟수 합계다.

학습 구간(Train)은 2016–2021년, 검증 구간(Validation)은 2022년, 평가 구간(Test)은 2023년 1월–2026년 3월이다. 일별 입력 길이는 364일, 예측 길이는 28일이다. 월별 참고 과업은 같은 실측값을 월별 합계로 변환하여 입력 12개월, 예측 6개월을 사용한다. 전체 예측창이 해당 구간에 포함되는 원점만 평가한다. 마지막 평가 대상은 일별 2026년 3월 28일, 월별 2026년 3월이다.

잔차모형 학습과 공통 평가에는 일별 7일 간격, 월별 1개월 간격의 원점을 사용한다. 이 표본의 Train/Validation/Test 원점 수는 일별 258/49/166개, 월별 55/7/34개다. 이는 모든 forecaster의 학습 표본 수를 뜻하지 않는다. 추가 신경망 학습에는 1일 간격으로 준비된 Train 창 1,801개를 사용하며, Validation의 338개 일별 창 중 7일 간격 원점으로 early stopping을 평가한다. 모든 정보 조건의 최종 일별 Test 비교는 동일한 166개 원점에서 수행한다.

노드별 표준화 통계량은 Train에서 계산한다. 이후 Validation은 설정 선택에, Test는 공통 성능 비교와 계층 보정 통계량 추정에 사용한다. 정보 조건과 처리 경로를 비교할 때에는 같은 실측값·노드 순서·예측 원점·horizon을 유지한다.
'''
DATA_EN='''EUROCONTROL daily total movements are FLT_TOT_1 = FLT_DEP_1 + FLT_ARR_1, measured in movements per day. The selected 71 airports have complete observations over 3,743 days. The hierarchy contains one sample total, four regions, 27 countries and 71 airports, or 103 nodes. Upper series sum movements at the selected airports.

Train covers 2016–2021, Validation 2022, and Test January 2023–March 2026. Daily inputs contain 364 days and predict 28 days. The monthly reference task aggregates the same actuals by month, using 12 input months and six forecast months. Only origins whose complete forecast window lies within its split are evaluated. Final targets are 28 March 2026 for daily forecasts and March 2026 for monthly forecasts.

Residual-head fitting and common evaluation use origins seven days apart for daily forecasts and one month apart for monthly forecasts. The corresponding Train/Validation/Test origin counts are 258/49/166 daily and 55/7/34 monthly. These counts differ from forecaster-training sample sizes. Additional neural models train on 1,801 daily Train windows; early stopping uses seven-day-spaced origins from the 338 daily Validation windows. Final daily comparisons across information conditions share the same 166 Test origins.

Node-level standardisation statistics are fitted on Train. Validation selects settings; Test supports common performance comparisons and reconciliation-statistic estimation. Information conditions and processing paths retain identical actuals, node ordering, forecast origins and horizons.
'''
MODELS_KO='''LSTM·Autoformer·ResNet-18·ResNet-50의 추가 학습은 Adam, 학습률 0.0001, batch 32, 최대 100 epoch, Validation WAPE patience 10을 사용하며 RTX 3070 CUDA로 수행했다. 신경망은 시드 2021·2022·2023의 예측을 평균한 뒤 평가한다. 기존 모형은 보존된 설정·학습 가중치·예측을 재사용하고, 공통 평가 원점에서 필요한 예측을 해당 가중치로 생성한다. 추가 신경망 설정을 기존 모형 전체의 공통 학습 설정으로 적용하지 않는다.

정보 조건은 Base·Bias·History·Timing·GDP·GDP+ESI·30일 지연 GDP+ESI의 일곱 가지다. Base는 원형 예측으로 잔차모형을 추가하지 않는다. Bias는 노드·예측 시차별 상수 잔차만 추가하며 강도를 선택한다. History는 운항 이력·예측 시점 특징을, Timing은 여기에 GDP·ESI 관측연령을 사용한다. GDP와 GDP+ESI는 해당 경제정보를 추가하고, 30일 지연 조건은 GDP+ESI의 가용성 지연을 변경한다. 일별 18개 모형과 월별 Seasonal-12 참고 모형에서 19×7=133개 예측 조건을 비교한다.

특징 기반 잔차 Ridge의 규제 후보는 1/100/10000이며 추가 강도 λ는 0/0.25/0.5/1에서 선택한다. 각 정보 조건에서 Validation 공항 pooled WAPE를 최소화하는 조합 하나를 선택해 모든 노드와 시차에 공통 적용한다. 조건마다 선택된 규제·강도는 다를 수 있다. Bias에는 설명변수 계수가 없으므로 규제값에 따른 특징 계수의 차이는 없고, Base에는 이 선택 절차를 적용하지 않는다.

잔차모형 학습용 예측은 Train에서 학습한 forecaster를 고정해 생성한다. 통계모형의 다단계 잔차용 예측은 Train 추정 모수와 각 원점 이전의 상태를 사용하며, 평가용 기준 예측은 기존 rolling 절차를 유지한다. 잔차모형은 이 Train 예측의 오차로 학습하고 Validation에서 선택한 뒤 고정한다. 경제정보 조건에도 별도의 비음수 clipping을 추가하지 않는다.

본문의 주요 계층 보정 비교에는 모든 모형·정보 조건에 공통 MinT-S를 적용한다. 부록 B와 F의 확장 비교는 11개 보정 후보를 다루며, 공분산·비중 통계량은 Test에서 추정하고 고정 및 시차별 후보는 Test WAPE로 선택한다. 이 후보 선택 결과와 본문의 공통 MinT-S 비교를 구분한다. 계열별 대표 모형은 표 1–5에 제시하고 전체 모형·처리 결과는 부록과 보충자료에 수록한다.
'''
MODELS_EN='''Additional training of LSTM, Autoformer, ResNet-18 and ResNet-50 uses Adam with learning rate 0.0001, batch size 32, at most 100 epochs and Validation-WAPE patience 10 on an RTX 3070 CUDA device. Neural forecasts are averaged over seeds 2021, 2022 and 2023 before evaluation. Existing models reuse preserved settings, weights and predictions, generating any required common-origin forecasts from those weights. The additional-neural-model settings are distinct from the preserved settings of other models.

Seven information conditions are evaluated: Base, Bias, History, Timing, GDP, GDP+ESI and GDP+ESI with a 30-day buffer. Base adds no residual model. Bias adds only node/lead-specific intercept residuals with a selected strength. History uses movement history and calendar features; Timing adds GDP and ESI ages. GDP and GDP+ESI add their respective economic inputs, while the 30-day condition changes GDP+ESI availability. Eighteen daily models and the monthly Seasonal-12 reference yield 19×7=133 forecast conditions.

Feature-based residual Ridge models use penalties 1, 100 and 10,000 and augmentation strengths 0, 0.25, 0.5 and 1. Each condition selects one combination minimising pooled Validation airport WAPE and applies it across all nodes and leads. Selected penalties and strengths can differ across conditions. Bias has no feature coefficients for the penalty to affect, while Base bypasses residual-head selection.

Residual-training predictions are generated with Train-fitted forecasters held fixed. Statistical multi-step residual-training paths use Train-estimated parameters and states preceding each origin; evaluation baselines retain their original rolling procedures. Residual heads train on these Train errors and remain fixed after Validation selection. Economic conditions introduce no additional nonnegative clipping.

Main reconciliation comparisons apply common MinT-S to every model and information condition. Extended comparisons in Appendices B and F consider eleven candidates, fitting covariance and proportions on Test and selecting fixed and lead-specific candidates using Test WAPE. These selected-candidate results are distinguished from the main common-MinT-S comparisons. Tables 1–5 show family representatives; appendices and supplementary material retain all models and processing outcomes.
'''
STATS_KO=r'''주 분석은 일별 18개 모형의 공항 71개·전체 28일 horizon을 합산한 Test WAPE를 대상으로 한다. 3.2의 보정 전 경제정보 추가효과 $\Delta_{\mathrm{before}}$, 보정 후 추가효과 $\Delta_{\mathrm{after}}$와 변화량 $D$를 평가한다. 월별 Seasonal-12는 주 분석의 모형 간 순위나 검정군에 포함하지 않는 참고 과업이다.

paired moving-block bootstrap은 같은 예측 기준 시점 블록에서 모든 공항·시차·비교조건을 함께 추출하고 모형 간에도 공통 재표집을 사용한다. 일별 기본 블록 길이는 4개 원점으로 28일 예측창의 중첩을 고려한다. 반복수는 4,999회이며, 블록 길이 8·13은 각각 1,999회로 비교한다. 매 반복에서 재표집 Test의 오차 공분산·수축 강도·MinT-S 행렬을 다시 추정하고 같은 표본에서 평가한다. forecaster·잔차모형·Validation 선택은 고정한다. 따라서 추론은 학습·설정 선택의 변동을 제외한 회고적 Test 추정·평가 범위에 해당한다.

95% 신뢰구간은 bootstrap 차이의 2.5·97.5 백분위수다. 점추정 차이를 $\widehat\delta$, 반복 $b$의 차이를 $\delta_b^*$, 반복수를 $B$라고 하면 중심화 bootstrap의 양측 p값은 다음과 같다.

$$
p=\frac{1+\sum_{b=1}^{B}\mathbf1\{\lvert\delta_b^*-\widehat\delta\rvert\geq\lvert\widehat\delta\rvert\}}{B+1}.
$$

일별 18개 모형×세 주 비교의 54개 검정에 Holm 보정을 적용하고 보정 p<0.05를 유의성 기준으로 사용한다. Base·History·Economic 각각의 보정 효과는 별도 54개 보조 검정군이다. 구간은 개별 구간이며 동시 신뢰구간이 아니다. 표 2와 그림 2의 보정 비교 구간은 공분산·행렬 재추정을 포함한다.

보정 행렬을 고정한 조건부 분석은 9,999회로 별도 수행한다. 이 분석에서 전체·유럽 총계·지역·국가·공항 수준 및 일별 7일 단위 시차 구간을 진단하고, 일별 기본 블록의 주 분석 외 계층·시차 비교에는 비교 종류별 BH-FDR을 적용한다. 세부 계층·시차 진단의 구간과 공항 pooled 재추정 구간은 구분한다. 월별 기본 블록은 6개 원점, 민감도는 9·12개이며 재추정 반복수는 각각 4,999회와 1,999회다. 블록 민감도와 월별 참고 분석에는 일별 주 분석의 Holm 판정을 그대로 적용하지 않는다.

경제자료 가용성 민감도는 14일·30일 지연과 ESI 과거 snapshot 유지 시점 제외를 비교한다. 부록 A의 Pooled Ridge·LightGBM 분석은 본문 ECB RTD 실험과 분리한다. 이 부록은 개정 Eurostat 국가 GDP에 분기말 후 120일 지연을[12], ECB 환율과 EIA Brent에 7일 지연을 부여한다[13,14]. GDP 커버리지가 확보되는 25국가·61공항 조건은 같은 표본의 History와 비교한다.
'''
STATS_EN=r'''The primary analysis evaluates pooled Test WAPE over 71 airports and all 28 daily leads for 18 models. It assesses the pre-reconciliation economic increment $\Delta_{\mathrm{before}}$, post-reconciliation increment $\Delta_{\mathrm{after}}$ and their change $D$ from Section 3.2. Monthly Seasonal-12 is a reference task outside the daily ranking and primary testing family.

Paired moving-block bootstrap draws origin blocks jointly for all airports, leads and information conditions, with common resamples across models. The primary daily length is four origins, accounting for overlap in 28-day forecast windows, with 4,999 replicates. Lengths eight and thirteen use 1,999 replicates each. Every replicate re-estimates error covariance, shrinkage intensity and MinT-S matrices on the resampled Test observations and evaluates that sample. Forecasters, residual heads and Validation selections remain fixed. Inference therefore covers retrospective Test fitting/evaluation conditional on trained models and selected settings.

Pointwise 95% intervals use the 2.5th and 97.5th percentiles of bootstrap differences. For observed difference $\widehat\delta$, replicate difference $\delta_b^*$ and $B$ replicates, the centred-bootstrap two-sided p-value is:

$$
p=\frac{1+\sum_{b=1}^{B}\mathbf1\{\lvert\delta_b^*-\widehat\delta\rvert\geq\lvert\widehat\delta\rvert\}}{B+1}.
$$

Holm adjustment covers 18 models times three primary contrasts, or 54 tests; adjusted p<0.05 defines significance. Reconciliation effects for Base, History and Economic form a separate secondary family of 54. Intervals are pointwise rather than simultaneous. Reconciliation intervals in Table 2 and Figure 2 incorporate covariance and matrix re-estimation.

A separate 9,999-replicate analysis conditions on fixed matrices. It examines overall, European-total, regional, country and airport levels and seven-day daily lead groups. Non-primary daily level/lead comparisons at the default block length use BH-FDR within each contrast. These detailed diagnostics are distinct from refitted airport-pooled intervals. Monthly block lengths are six origins with sensitivities of nine and twelve, using 4,999 primary and 1,999 sensitivity refits. Daily-primary Holm decisions are not transferred to block sensitivities or monthly references.

Economic-availability sensitivities compare 14- and 30-day buffers and exclusion of ESI snapshot-carry origins. Appendix A's Pooled Ridge/LightGBM analyses are separate from the main ECB RTD study. Revised Eurostat country GDP uses a 120-day buffer after quarter-end[12]; ECB exchange rates and EIA Brent use seven days[13,14]. The 25-country/61-airport GDP-coverage condition is compared with History on the same sample.
'''
for lang in ['ko','en']:
 p=D/f'manuscript_{lang}.md';s=p.read_text();a=s.index('## 4.');b=s.index('## 5.',a);old=s[a:b]
 models=old[old.index('### 4.2'):old.index('### 4.3')];cut=models.index('신경망은' if lang=='ko' else 'Neural forecasts') if ('신경망은' if lang=='ko' else 'Neural forecasts') in models else -1
 # Earlier version starts with "Neural forecasts..."; retain only model introductions.
 model_end=models.index('$$',models.index('ResNet-18'))
 model_end=models.index('$$',model_end+2)+2
 models=models[:model_end].rstrip()
 metrics=old[old.index('### 4.3'):];metrics=metrics.split('### 4.4')[0].strip()
 if lang=='ko':new='## 4. 실험 설계\n\n### 4.1 자료와 시간 분할\n\n'+DATA_KO+'\n'+models+'\n\n'+MODELS_KO+'\n'+metrics+'\n\n### 4.4 통계 검정과 민감도\n\n'+STATS_KO
 else:new='## 4. Experimental design\n\n### 4.1 Data and temporal split\n\n'+DATA_EN+'\n'+models+'\n\n'+MODELS_EN+'\n'+metrics+'\n\n### 4.4 Statistical inference and sensitivity analyses\n\n'+STATS_EN
 s=s[:a]+new.strip()+'\n\n'+s[b:]
 s=s.replace('4.1의 검정군','4.4의 검정군').replace('families defined in Section 4.1','families defined in Section 4.4')
 p.write_text(s)
(D/'experimental_design_revision.json').write_text(json.dumps({'subsections':4,'forecaster_train_windows':1801,'common_daily_head_origins':[258,49,166],'forecast_conditions':133,'primary_inference':'daily 18 x airport pooled x block4','information_exceptions_explicit':True,'main_MinT_S_vs_appendix_selection_distinguished':True,'figure2_interval_method_unchanged':True,'result_values_changed':False},indent=2))
print('Experimental design rewritten into four protocol-aligned subsections')
