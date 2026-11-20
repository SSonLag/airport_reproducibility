#!/usr/bin/env python3
"""List evaluation metrics with equations and verified prior applications."""
from pathlib import Path
import re,json
D=Path('docs/paper_economic_latex_2026-11-02')
KO=r'''평가 표본의 예측 기준 시점·예측 시차 쌍을 $i=1,\ldots,T$, 노드를 $n=1,\ldots,N$으로 두고 오차를 $e_{in}=y_{in}-\widehat y_{in}$으로 정의한다. 위첨자 $c,b$는 후보와 원래 Base 예측이다. 다음 지표를 같은 평가 관측에 적용한다.

1. WAPE (weighted absolute percentage error). Kolassa·Schütz[27]는 수요예측 평가에서 MAPE의 대안으로 MAD/Mean 비율을 제시했다. 운항량처럼 실측값이 비음수인 자료에서 이 비율에 100을 곱하면 다음 WAPE와 같다. 본 연구는 공항 71개와 전체 예측 기준 시점·시차의 절대오차를 합산한다.

WAPE = 100 × Σ|실측−예측| / Σ|실측|.

2. MAE (mean absolute error). Huang 외[4]는 공항 도착량 예측에서 모형별 평균 절대오차를 비교했고, Wu 외[25]도 장기 시계열 예측의 비교 지표로 MAE를 사용했다. 본 연구는 노드별 MAE와 전체 평가 관측의 평균 절대오차를 산출한다.

$$
\operatorname{MAE}_n=\frac{1}{T}\sum_{i=1}^{T}|e_{in}|,\qquad
\operatorname{MAE}=\frac{1}{TN}\sum_{i,n}|e_{in}|.
$$

3. MSE (mean squared error). Wu 외[25]는 Autoformer와 비교모형의 다변량·단변량 장기 예측 성능을 MAE와 MSE로 평가했다. 본 연구도 제곱오차를 산출하여 큰 오차의 영향을 확인한다.

$$
\operatorname{MSE}_n=\frac{1}{T}\sum_{i=1}^{T}e_{in}^{2},\qquad
\operatorname{MSE}=\frac{1}{TN}\sum_{i,n}e_{in}^{2}.
$$

4. RMSE (root mean squared error). Huang 외[4]는 공항 도착량 예측의 RMSE를 모형 간 비교에 사용했다. Wickramasuriya 외[15]는 호주 국내 관광 시계열에서 계층별 보정 예측을 RMSE와 기준 예측 대비 변화율로 평가했다. 본 연구의 합산 RMSE는 노드별 RMSE의 산술평균이 아니라 전체 MSE의 제곱근이다.

$$
\operatorname{RMSE}_n=\sqrt{\operatorname{MSE}_n},\qquad
\operatorname{RMSE}=\sqrt{\operatorname{MSE}}.
$$

5. MAPE (mean absolute percentage error). Huang 외[4]는 공항 도착량 예측에서 MAE·RMSE와 함께 MAPE를 보고하여 실측 규모 대비 오차를 비교했다. 본 연구는 노드별 백분율 오차를 산출한 뒤 동일 가중 평균한다.

$$
\operatorname{MAPE}_n=\frac{100}{T}\sum_{i=1}^{T}\frac{|e_{in}|}{|y_{in}|},\qquad
\operatorname{MAPE}=\frac{1}{N}\sum_n\operatorname{MAPE}_n.
$$

6. AveRelMAE·AveRelRMSE·AveRelMAPE. Davydenko·Fildes[28]는 상품별 월별 수요에서 통계 예측과 전문가 조정 예측의 MAE 비율을 기하평균하는 AvgRelMAE를 사용했다. 본 연구의 AveRelMAE는 그 집계 방식을 공항별 동일 가중치로 적용한다. AveRelRMSE·AveRelMAPE는 같은 방식으로 본 연구에서 계산하는 확장 지표다.

$$
\begin{aligned}
\operatorname{AveRelMAE}&=\left(\prod_{n=1}^{N}\frac{\operatorname{MAE}_n^{c}}{\operatorname{MAE}_n^{b}}\right)^{1/N},\\
\operatorname{AveRelRMSE}&=\left(\prod_{n=1}^{N}\frac{\operatorname{RMSE}_n^{c}}{\operatorname{RMSE}_n^{b}}\right)^{1/N},\\
\operatorname{AveRelMAPE}&=\left(\prod_{n=1}^{N}\frac{\operatorname{MAPE}_n^{c}}{\operatorname{MAPE}_n^{b}}\right)^{1/N}.
\end{aligned}
$$

7. MSESS (mean squared error skill score). Murphy[29]는 강수확률과 최저기온 예측의 평가에서 기후 기준 대비 MSE 기반 skill score를 분석했다. 본 연구는 같은 비율 형식에서 기준 예측을 원래 Base로 두어 처리 후의 제곱오차 개선을 측정한다.

$$
\operatorname{MSESS}=1-\frac{\operatorname{MSE}^{c}}{\operatorname{MSE}^{b}}.
$$

8. 정합성 오차. Wickramasuriya 외[15]의 계층 보정은 하위 예측의 합과 상위 예측이 일치하는 정합성을 요구한다. 본 연구는 그 제약의 충족 정도를 다음 최대·평균·정규화 절대차로 요약한다. 이는 본 연구의 진단 요약값이며 해당 선행연구의 정확도 지표와 구별된다. $S$는 합산 행렬, $\widehat{\mathbf b}_i$는 공항 예측 벡터이고 $d_{in}=|\widehat y_{in}-(S\widehat{\mathbf b}_i)_n|$이다.

$$
\begin{aligned}
C_{\max}&=\max_{i,n}d_{in},\qquad C_{\mathrm{mean}}=\frac{1}{TN}\sum_{i,n}d_{in},\\
C_{\mathrm{norm}}&=\frac{\sum_{i,n}d_{in}}{\sum_{i,n}|\widehat y_{in}|}.
\end{aligned}
$$

WAPE·MAPE는 %, MAE·RMSE와 비정규화 정합성 오차는 일별 회/일 또는 월별 회/월, MSE는 그 제곱이고 나머지 지표는 무차원이다. 절대오차는 작을수록 좋고, AveRel은 1 미만, MSESS는 0 초과가 Base 대비 개선이다. 정합성 오차는 0일 때 집계 관계가 일치한다. 기준 오차가 0이면 해당 상대지표는 결측이며, MAPE는 실측값에 0이 있으면 정의되지 않는다. 후보/기준 비율 0은 기하평균에 포함한다. 정규화 정합성 오차의 예측 절대합 분모는 구현에서 최소 $10^{-12}$로 둔다.

대조군 $q$에 대한 오차 차이는 $\Delta\operatorname{WAPE}=\operatorname{WAPE}(c)-\operatorname{WAPE}(q)$이며 단위는 %p다. 상대 변화율은 $100\Delta\operatorname{WAPE}/\operatorname{WAPE}(q)$로 계산한다. 상대지표의 분모는 Base로 고정하고, 경제정보의 history 대비 추가효과에는 history를 대조군으로 한 ΔWAPE를 사용한다.
'''
EN=r'''Let $i=1,\ldots,T$ index forecast-origin/lead pairs and $n=1,\ldots,N$ index nodes, with $e_{in}=y_{in}-\widehat y_{in}$. Superscripts $c,b$ denote the candidate and raw Base forecasts. All metrics use the same evaluation observations.

1. WAPE (weighted absolute percentage error). Kolassa and Schütz[27] proposed the MAD/Mean ratio as an alternative to MAPE in demand-forecast evaluation. For nonnegative actuals such as movement counts, multiplying that ratio by 100 gives the WAPE below. We pool absolute errors over 71 airports, origins and leads.

WAPE = 100 × Σ|actual−forecast| / Σ|actual|.

2. MAE (mean absolute error). Huang and colleagues[4] compared average absolute errors of airport-arrival forecasts; Wu and colleagues[25] also used MAE for long-term forecasting. We report node-level MAE and the mean over all evaluation observations.

$$
\operatorname{MAE}_n=\frac{1}{T}\sum_{i=1}^{T}|e_{in}|,\qquad
\operatorname{MAE}=\frac{1}{TN}\sum_{i,n}|e_{in}|.
$$

3. MSE (mean squared error). Wu and colleagues[25] evaluated Autoformer and competing models using MAE and MSE in multivariate and univariate long-term forecasting. We likewise report squared errors to reflect the influence of large discrepancies.

$$
\operatorname{MSE}_n=\frac{1}{T}\sum_{i=1}^{T}e_{in}^{2},\qquad
\operatorname{MSE}=\frac{1}{TN}\sum_{i,n}e_{in}^{2}.
$$

4. RMSE (root mean squared error). Huang and colleagues[4] used RMSE to compare airport-arrival forecasts. Wickramasuriya and colleagues[15] evaluated reconciled Australian domestic tourism forecasts using RMSE and changes against base forecasts at hierarchy levels. Our pooled RMSE is the square root of pooled MSE, rather than the arithmetic mean of node-level RMSEs.

$$
\operatorname{RMSE}_n=\sqrt{\operatorname{MSE}_n},\qquad
\operatorname{RMSE}=\sqrt{\operatorname{MSE}}.
$$

5. MAPE (mean absolute percentage error). Huang and colleagues[4] reported MAPE alongside MAE and RMSE for airport-arrival forecasting. We compute node-level percentage errors and average them with equal weights.

$$
\operatorname{MAPE}_n=\frac{100}{T}\sum_{i=1}^{T}\frac{|e_{in}|}{|y_{in}|},\qquad
\operatorname{MAPE}=\frac{1}{N}\sum_n\operatorname{MAPE}_n.
$$

6. AveRelMAE, AveRelRMSE and AveRelMAPE. Davydenko and Fildes[28] used AvgRelMAE, a geometric aggregation of MAE ratios, to evaluate expert adjustments to statistical monthly SKU-demand forecasts. Our AveRelMAE applies this aggregation with equal airport weights. AveRelRMSE and AveRelMAPE are extensions computed here using the same aggregation.

$$
\begin{aligned}
\operatorname{AveRelMAE}&=\left(\prod_{n=1}^{N}\frac{\operatorname{MAE}_n^{c}}{\operatorname{MAE}_n^{b}}\right)^{1/N},\\
\operatorname{AveRelRMSE}&=\left(\prod_{n=1}^{N}\frac{\operatorname{RMSE}_n^{c}}{\operatorname{RMSE}_n^{b}}\right)^{1/N},\\
\operatorname{AveRelMAPE}&=\left(\prod_{n=1}^{N}\frac{\operatorname{MAPE}_n^{c}}{\operatorname{MAPE}_n^{b}}\right)^{1/N}.
\end{aligned}
$$

7. MSESS (mean squared error skill score). Murphy[29] analysed MSE-based skill scores against climatological references using precipitation-probability and minimum-temperature forecasts. We use the same ratio form with raw Base as the reference to measure squared-error improvement after processing.

$$
\operatorname{MSESS}=1-\frac{\operatorname{MSE}^{c}}{\operatorname{MSE}^{b}}.
$$

8. Coherence errors. Reconciliation in Wickramasuriya and colleagues[15] requires agreement between aggregate forecasts and sums of bottom-level forecasts. We summarise compliance with that constraint through maximum, mean and normalised absolute discrepancies. These are diagnostic summaries defined here, distinct from that study's accuracy measures. Let $S$ be the summing matrix, $\widehat{\mathbf b}_i$ the airport forecast vector and $d_{in}=|\widehat y_{in}-(S\widehat{\mathbf b}_i)_n|$.

$$
\begin{aligned}
C_{\max}&=\max_{i,n}d_{in},\qquad C_{\mathrm{mean}}=\frac{1}{TN}\sum_{i,n}d_{in},\\
C_{\mathrm{norm}}&=\frac{\sum_{i,n}d_{in}}{\sum_{i,n}|\widehat y_{in}|}.
\end{aligned}
$$

WAPE and MAPE are percentages. MAE, RMSE and unnormalised coherence errors use movements/day or movements/month; MSE uses squared units. Other metrics are dimensionless. Lower absolute errors are better; AveRel below 1 and MSESS above 0 indicate improvement over Base. Zero coherence error indicates aggregation agreement. Relative metrics are undefined for zero base error; MAPE is undefined when actuals contain zero. Zero candidate ratios enter the geometric mean. The implemented normalised-coherence denominator has a floor of $10^{-12}$.

For control $q$, the error difference is $\Delta\operatorname{WAPE}=\operatorname{WAPE}(c)-\operatorname{WAPE}(q)$ in percentage points. Relative change is $100\Delta\operatorname{WAPE}/\operatorname{WAPE}(q)$. Relative metrics retain Base denominators; economic increments against history use delta WAPE with history as the control.
'''
refs={27:'Kolassa, S., & Schütz, W. (2007). Advantages of the MAD/Mean Ratio over the MAPE. *Foresight*, 6, 40–43. https://research.lancaster-university.uk/en/publications/advantages-of-the-madmean-ratio-over-the-mape/',28:'Davydenko, A., & Fildes, R. (2013). Measuring forecasting accuracy: The case of judgmental adjustments to SKU-level demand forecasts. *International Journal of Forecasting*, 29(3), 510–522. https://doi.org/10.1016/j.ijforecast.2012.09.002',29:'Murphy, A. H. (1988). Skill Scores Based on the Mean Square Error and Their Relationships to the Correlation Coefficient. *Monthly Weather Review*, 116(12), 2417–2424. https://doi.org/10.1175/1520-0493(1988)116<2417:SSBOTM>2.0.CO;2'}
for lang,body in [('ko',KO),('en',EN)]:
 p=D/f'manuscript_{lang}.md';s=p.read_text();a=s.index('### 4.3');b=s.index('## 5.',a);section=s[a:b]
 if '<!-- FULL_METRIC_DEFINITION_END -->' in section:
  design=section.split('<!-- FULL_METRIC_DEFINITION_END -->',1)[1].strip()
  marker='<!-- STATISTICAL_EVALUATION_DESIGN_START -->'
  if marker not in s:s=s.replace('### 4.2',marker+'\n'+design+'\n<!-- STATISTICAL_EVALUATION_DESIGN_END -->\n\n### 4.2',1)
 a=s.index('### 4.3');b=s.index('## 5.',a)
 heading='### 4.3 평가 지표' if lang=='ko' else '### 4.3 Evaluation metrics'
 s=s[:a]+heading+'\n\n'+body.strip()+'\n\n'+s[b:]
 for n,ref in refs.items():
  if f'[{n}] ' not in s.split('## References')[1]:
   pos=s.index('## 부록 A.' if lang=='ko' else '## Appendix A.');s=s[:pos].rstrip()+f'\n\n[{n}] {ref}\n\n'+s[pos:]
 p.write_text(s)
(D/'metric_literature_sources.json').write_text(json.dumps({'WAPE':{'reference':27,'usage':'MAD/Mean alternative in demand forecast evaluation','equivalence':'nonnegative actuals, percent scaling'},'MAE_RMSE_MAPE':{'reference':4,'usage':'airport arrival prediction model comparison'},'MSE_MAE':{'reference':25,'usage':'multivariate/univariate long term forecasting'},'AveRelMAE':{'reference':28,'usage':'statistical versus judgmentally adjusted monthly SKU forecasts'},'AveRelRMSE_AveRelMAPE':{'reference':28,'usage':'aggregation approach extended in current study; not attributed as original empirical metrics'},'MSESS':{'reference':29,'usage':'climatology-referenced precipitation probability/minimum temperature skill; current study substitutes Base'},'coherence':{'reference':15,'usage':'aggregation constraint; max/mean/normalised diagnostics defined in current study'}},ensure_ascii=False,indent=2))
print('Section 4.3 now lists metric equations and prior applications; design moved to 4.1')
