#!/usr/bin/env python3
"""Complete two method subsections with matched augmentation and reconciliation contrasts."""
from pathlib import Path
import re,json
D=Path('docs/paper_economic_latex_2026-11-02')
KO=r'''### 3.1 경제정보 기반 예측 확장

경제정보는 유럽중앙은행(ECB)의 실시간 데이터베이스(RTD)에 기록된 분기 GDP와 월별 ESI를 사용한다[11]. GDP 특징은 전년 동기·전분기 변화와 관측연령이며, ESI 특징은 100 대비 수준, 3개월 변화와 관측연령이다. 관측연령은 이용 가능한 지표 관측이 예측 기준 시점으로부터 얼마나 오래되었는지를 나타낸다. 지표의 값과 변화는 경제적 상태를, 관측연령은 그 정보의 시차를 표현한다.

Replace/Delete 이벤트의 유효시각을 이용해 예측 기준 시점보다 14일 이전에 기록된 자료를 재구성하며, 30일 지연 조건도 비교한다. 각 예측 기준 시점에서 이용 가능한 경제정보를 모든 예측 시차에 제공한다. 2023년 ESI 철회 기간에는 마지막 비어 있지 않은 과거 snapshot을 유지하고 관측연령과 carry flag를 기록한다. 해당 시점을 제외한 민감도도 평가한다.

예측 기준 시점을 $o$, 예측 시차를 $h$, 계층 노드를 $n$으로 둔다. 기존 forecaster의 원형 예측은 $\widehat y^0_{o,h,n}$이고, $\mathbf H_o$는 과거 운항량과 예측 시점 특징, $\mathbf Z_o$는 경제정보 묶음이다. 경제정보를 추가한 예측은 원형 예측에 학습된 잔차를 더해 구성한다.

증강 예측(o,h,n) = 기준 예측(o,h,n) + λ × σ(n) × g(n,h; H(o), Z(o)).

여기서 $\sigma_n$은 학습 기간의 노드별 표준편차, $\lambda$는 잔차 추가 강도이며, $g_{n,h}$는 노드별 multioutput Ridge 모형의 시차 $h$ 출력이다. 모형은 모든 예측 시차의 잔차를 함께 추정한다. 학습 대상은 학습 기간의 실측값에서 원형 예측을 뺀 뒤 $\sigma_n$으로 나눈 값이다. 원형 forecaster의 예측 절차를 유지하고 잔차모형을 별도로 학습한다.

공통 특징 $\mathbf H_o$는 일별 예측에서 직전 운항량, 7/28/91일 평균·표준편차, 7일 평균과 28일 평균의 차이 및 예측 기준 월의 sin/cos로 구성한다. 월별 예측에서는 3/6/12개월 창과 3개월·6개월 평균 차이를 사용한다. GDP·ESI 조건은 이 공통 특징에 해당 경제정보를 추가하므로, 잔차모형을 도입하는 효과와 경제정보를 더하는 효과를 비교할 수 있다.

비교 예측은 다음과 같이 구분한다. $f_0$는 원형 Base다. $f_H$는 $\mathbf H_o$만을 사용하는 History 예측이고, $f_A$는 여기에 GDP·ESI의 관측연령을 추가하는 Timing 예측이다. $f_Z$는 $\mathbf H_o$에 GDP·ESI의 값·변화·관측연령을 추가한 Economic 예측이다. 같은 잔차모형 종류와 설정 탐색 절차를 사용하며, 각 조건의 규제와 추가 강도는 Validation에서 각각 선택한다. $\lambda=0$이면 해당 조건은 원형 Base와 같다.

이 구분에서 $f_Z$와 $f_0$의 차이는 잔차모형과 경제정보를 포함한 전체 변화를 나타낸다. $f_Z$와 $f_H$의 비교는 기존 운항 이력·예측 시점 정보에 대한 경제정보 묶음의 추가 가치를 평가한다. $f_A$와의 비교는 관측연령이 주어진 상태에서 경제값·변화를 더한 결과를 평가한다. GDP와 ESI 각각의 독립 기여는 두 지표를 함께 포함한 비교와 구별한다.

### 3.2 계층 보정과 추가효과 비교

공항·국가·지역·전체 예측의 집계 관계는 합산 행렬 $S$로 표현한다. $\mathbf b_{o,h}$를 71개 공항의 실측 운항량 벡터, $\mathbf y_{o,h}$를 103개 전체 노드의 실측 벡터라고 하면 다음 관계가 성립한다. 상위 노드는 선정된 공항의 합계이며, 국가 또는 유럽 전체 공항을 포괄하는 총량과는 범위가 다르다.

$$
\mathbf y_{o,h}=S\mathbf b_{o,h},\qquad S\in\mathbb R^{103\times71}.
$$

각 수준을 독립적으로 예측하면 같은 합산 관계가 자동으로 성립하지 않는다. 정보 조건 $k\in\{0,H,A,Z\}$의 예측 벡터를 $\widehat{\mathbf y}^{\,k}_{o,h}$로 두고, MinT-S를 적용한 정합 예측을 다음과 같이 구성한다[15].

$$
\begin{aligned}
\widetilde{\mathbf y}^{\,k}_{o,h}&=P_{k,g(h)}\widehat{\mathbf y}^{\,k}_{o,h},\\
P_{k,g}&=S\left(S^\top\widehat W_{k,g}^{-1}S\right)^{-1}S^\top\widehat W_{k,g}^{-1}.
\end{aligned}
$$

여기서 $g(h)$는 시차 $h$가 속한 구간이고, $\widehat W_{k,g}$는 해당 정보 조건과 시차 구간의 오차 공분산 추정값이다. MinT-S는 표본 공분산 $\widehat C_{k,g}$를 대각 표적으로 수축한다.

$$
\widehat W_{k,g}=(1-\rho_{k,g})\widehat C_{k,g}
+\rho_{k,g}\operatorname{diag}(\widehat C_{k,g}),\qquad 0\leq\rho_{k,g}\leq1.
$$

본 실험에서는 각 입력 예측의 Test 오차에서 공분산과 수축 강도를 추정하고 같은 Test에 적용한다. 일별 시차 구간은 1–7일, 8–14일, 15–21일, 22–28일이며 월별은 2개월 단위다. 경제정보 잔차모형과 Validation 선택은 보정 전에 고정한다. 모든 조건에 같은 MinT-S 절차를 적용하지만 입력 오차가 다르므로 공분산과 보정 행렬은 조건별로 추정한다. 따라서 보정 전후의 비교에는 입력 예측의 변화와 이에 따른 보정 행렬의 변화가 함께 포함된다.

주요 처리 경로는 Base $\widehat{\mathbf y}^{\,0}$, Recon $\widetilde{\mathbf y}^{\,0}$, Econ $\widehat{\mathbf y}^{\,Z}$, Econ+Recon $\widetilde{\mathbf y}^{\,Z}$다. 이 네 경로는 전체 처리 결과를 보여준다. 경제정보 자체의 추가 가치를 판단할 때에는 원형 Base 대신 동일 잔차모형의 History를 대조군으로 두고 보정 전후에 각각 비교한다.

$$
\begin{aligned}
\Delta_{\mathrm{before}}&=\operatorname{WAPE}(\widehat{\mathbf y}^{\,Z})-\operatorname{WAPE}(\widehat{\mathbf y}^{\,H}),\\
\Delta_{\mathrm{after}}&=\operatorname{WAPE}(\widetilde{\mathbf y}^{\,Z})-\operatorname{WAPE}(\widetilde{\mathbf y}^{\,H}),\\
D&=\Delta_{\mathrm{after}}-\Delta_{\mathrm{before}}.
\end{aligned}
$$

두 Δ의 단위는 %p이며 음수는 경제정보 예측의 오차가 더 작다는 뜻이다. $D<0$이면 경제정보 예측과 History 사이의 오차 차이가 보정 후 경제정보에 유리한 방향으로 변했다는 뜻이다. 최종 정합 예측에서 실제 추가 이득이 있는지는 $\Delta_{\mathrm{after}}$로 판단한다. 예를 들어 양수인 차이가 보정 후 줄어들어도 여전히 양수라면, 경제정보로 인한 상대적 오차 증가는 완화됐지만 최종 이득은 얻지 못한 것이다.

보정 자체의 효과는 $\operatorname{WAPE}(\widetilde{\mathbf y}^{\,k})-\operatorname{WAPE}(\widehat{\mathbf y}^{\,k})$로 따로 계산한다. 이렇게 경제정보의 추가효과와 각 정보 조건의 보정 효과를 구분하면 결합 예측의 성능 변화가 어느 비교에서 나타나는지 확인할 수 있다. 정확도와 정합성은 별도의 지표로 평가하며, 차이의 불확실성과 다중비교는 4장의 평가 설계에 따른다.

'''
EN=r'''### 3.1 Economic-information forecast augmentation

Economic inputs comprise quarterly GDP and monthly ESI recorded in the European Central Bank (ECB) real-time database (RTD)[11]. GDP features include year-on-year and quarter-on-quarter changes and indicator age; ESI features include its level relative to 100, three-month change and age. Indicator age expresses how old the available observation is at the forecast origin. Values and changes describe economic conditions, while age represents the information lag.

Replace/Delete validity events reconstruct data recorded at least 14 days before each origin; a 30-day buffer provides a sensitivity condition. Origin-available economic inputs are supplied to every forecast lead. During the 2023 ESI withdrawal interval, the last earlier nonempty snapshot is retained with its age and a carry flag. A further sensitivity excludes affected origins.

Let $o$ denote the forecast origin, $h$ the lead and $n$ the hierarchy node. The raw forecaster produces $\widehat y^0_{o,h,n}$; $\mathbf H_o$ contains movement history and calendar features, and $\mathbf Z_o$ contains the economic bundle. Economic augmentation adds a learned residual to the raw prediction:

forecast_aug(o,h,n) = forecast_base(o,h,n) + lambda × sigma_n × g_n,h(H_o, Z_o).

Here $\sigma_n$ is the node's training-period standard deviation, $\lambda$ is the augmentation strength, and $g_{n,h}$ is lead $h$ of a node-specific multioutput Ridge model. The model jointly predicts residuals across leads. Training targets are observed minus raw predicted values, divided by $\sigma_n$. The original forecaster's prediction procedure is retained and the residual model is fitted separately.

For daily predictions, common features $\mathbf H_o$ include the last movement observation, means and standard deviations over 7/28/91 days, the 7-day minus 28-day mean, and origin-month sine/cosine. Monthly predictions use 3/6/12-month windows and a 3-month minus 6-month mean. GDP and ESI conditions add economic inputs to these common features, permitting comparison of residual modelling with additional economic information.

We distinguish four forecasts. $f_0$ is raw Base. History $f_H$ uses $\mathbf H_o$ only; Timing $f_A$ adds GDP and ESI ages. Economic $f_Z$ adds economic values, changes and ages to $\mathbf H_o$. Conditions share the residual-model class and parameter-search procedure, while penalties and augmentation strengths are selected separately on Validation. A strength of $\lambda=0$ returns raw Base.

The comparison of $f_Z$ with $f_0$ describes the overall change from residual modelling and economic inputs. Comparing $f_Z$ with $f_H$ evaluates the economic bundle conditional on movement history and calendar information. Comparing with $f_A$ evaluates values and changes conditional on indicator ages. The separate contributions of GDP and ESI are distinct from this combined-information comparison.

### 3.2 Hierarchical reconciliation and incremental-effect comparisons

A summing matrix $S$ represents the aggregation relationships between airport, country, regional and total forecasts. Let $\mathbf b_{o,h}$ contain actual movements at 71 airports and $\mathbf y_{o,h}$ contain all 103 nodes. Upper nodes sum movements at the selected airports, rather than representing all airports in a country or Europe.

$$
\mathbf y_{o,h}=S\mathbf b_{o,h},\qquad S\in\mathbb R^{103\times71}.
$$

Independently generated forecasts need not satisfy these relationships. For information condition $k\in\{0,H,A,Z\}$, denote the forecast vector by $\widehat{\mathbf y}^{\,k}_{o,h}$. MinT-S constructs coherent forecasts as[15]:

$$
\begin{aligned}
\widetilde{\mathbf y}^{\,k}_{o,h}&=P_{k,g(h)}\widehat{\mathbf y}^{\,k}_{o,h},\\
P_{k,g}&=S\left(S^\top\widehat W_{k,g}^{-1}S\right)^{-1}S^\top\widehat W_{k,g}^{-1}.
\end{aligned}
$$

Here $g(h)$ identifies the lead group and $\widehat W_{k,g}$ is the error covariance estimate for that information condition and group. MinT-S shrinks sample covariance $\widehat C_{k,g}$ towards a diagonal target:

$$
\widehat W_{k,g}=(1-\rho_{k,g})\widehat C_{k,g}
+\rho_{k,g}\operatorname{diag}(\widehat C_{k,g}),\qquad 0\leq\rho_{k,g}\leq1.
$$

The experiment estimates covariance and shrinkage intensity from each input forecast's Test errors and applies the adjustment to the same Test observations. Daily groups cover leads 1–7, 8–14, 15–21 and 22–28; monthly groups span two months. Economic residual models and Validation selections are fixed before reconciliation. Every condition uses the same MinT-S procedure, but different errors yield condition-specific covariances and matrices. Before/after comparisons therefore include changes in the input forecasts and their associated reconciliation matrices.

The main paths are Base $\widehat{\mathbf y}^{\,0}$, Recon $\widetilde{\mathbf y}^{\,0}$, Econ $\widehat{\mathbf y}^{\,Z}$ and Econ+Recon $\widetilde{\mathbf y}^{\,Z}$. These paths describe overall processing outcomes. To assess incremental economic information, we instead use History from the same residual-model class as the control before and after reconciliation:

$$
\begin{aligned}
\Delta_{\mathrm{before}}&=\operatorname{WAPE}(\widehat{\mathbf y}^{\,Z})-\operatorname{WAPE}(\widehat{\mathbf y}^{\,H}),\\
\Delta_{\mathrm{after}}&=\operatorname{WAPE}(\widetilde{\mathbf y}^{\,Z})-\operatorname{WAPE}(\widetilde{\mathbf y}^{\,H}),\\
D&=\Delta_{\mathrm{after}}-\Delta_{\mathrm{before}}.
\end{aligned}
$$

Both deltas use percentage points; negative values favour economic forecasts. A negative $D$ indicates a change in the economic-versus-History error difference towards the economic forecast after reconciliation. Final incremental gains are assessed using $\Delta_{\mathrm{after}}$. For example, a positive difference that becomes smaller but remains positive represents a reduced economic penalty rather than a final gain.

Reconciliation itself is evaluated separately as $\operatorname{WAPE}(\widetilde{\mathbf y}^{\,k})-\operatorname{WAPE}(\widehat{\mathbf y}^{\,k})$. Distinguishing economic increments from reconciliation within each information condition locates the comparisons in which combined forecasts gain or lose accuracy. Accuracy and coherence use separate metrics, with uncertainty and multiplicity assessed under the evaluation design in Section 4.

'''
for lang,body in [('ko',KO),('en',EN)]:
 p=D/f'manuscript_{lang}.md';s=p.read_text();a=s.index('## 3.');b=s.index('## 4.',a);heading=s[a:s.index('\n',a)];s=s[:a]+heading+'\n\n'+body+s[b:]
 marker='<!-- RESIDUAL_HEAD_SELECTION_START -->'
 if marker not in s:
  note=('잔차 Ridge의 규제 후보는 1/100/10000, 추가 강도 λ의 후보는 0/0.25/0.5/1이다. 각 정보 조건에서 Validation 공항 WAPE를 최소화하는 조합 하나를 선택하고 모든 노드와 시차에 공통 적용한다.' if lang=='ko' else 'Residual Ridge penalties are 1, 100 and 10,000; augmentation strengths are 0, 0.25, 0.5 and 1. Each information condition selects one combination minimising Validation airport WAPE and applies it across all nodes and leads.')
  pos=s.index('### 4.3');s=s[:pos]+marker+'\n'+note+'\n<!-- RESIDUAL_HEAD_SELECTION_END -->\n\n'+s[pos:]
 p.write_text(s)
(D/'chapter3_revision.json').write_text(json.dumps({'subsections':['Economic-information forecast augmentation','Hierarchical reconciliation and incremental-effect comparisons'],'controls':['Base','History','Timing','Economic'],'symbols':{'economic':'Z','history':'H','timing':'A','augmentation_strength':'lambda','shrinkage':'rho','projection':'P'},'contrasts':['Delta_before','Delta_after','D','within_condition_reconciliation'],'hyperparameter_grid_location':'4.2','test_fit_apply_explicit':True,'matrices_estimated_separately_by_condition':True,'results_changed':False,'resnet_diagnostics_included':False},indent=2))
print('Chapter 3 completed with two subsections and linked comparison equations')
