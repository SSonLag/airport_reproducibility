#!/usr/bin/env python3
"""Consolidate forecasting models, equations, and references into Methods 4.2."""
from pathlib import Path
import re
D=Path(__file__).resolve().parents[1]/'docs/paper_economic_latex_2026-11-02'
refs='''[17] Hyndman, R.J., Athanasopoulos, G. (2021). Forecasting: Principles and Practice, 3rd ed. OTexts. https://otexts.com/fpp3/

[18] Hoerl, A.E., Kennard, R.W. (1970). Ridge Regression: Biased Estimation for Nonorthogonal Problems. Technometrics 12, 55–67. https://doi.org/10.1080/00401706.1970.10488634

[19] Tibshirani, R. (1996). Regression Shrinkage and Selection via the Lasso. JRSS B 58, 267–288. https://doi.org/10.1111/j.2517-6161.1996.tb02080.x

[20] Chen, T., Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD, 785–794. https://doi.org/10.1145/2939672.2939785

[21] Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS 30, 3146–3154. https://www.microsoft.com/en-us/research/wp-content/uploads/2017/11/lightgbm.pdf

[22] Zeng, A., Chen, M., Zhang, L., Xu, Q. (2023). Are Transformers Effective for Time Series Forecasting? AAAI 37, 11121–11128. https://doi.org/10.1609/aaai.v37i9.26317

[23] Yue, W. et al. (2025). OLinear: A Linear Model for Time Series Forecasting in Orthogonally Transformed Domain. https://arxiv.org/abs/2505.08550

[24] Hochreiter, S., Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation 9, 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735

[25] Wu, H., Xu, J., Wang, J., Long, M. (2021). Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting. NeurIPS 34, 22419–22430. https://arxiv.org/abs/2106.13008

[26] Wang, S. et al. (2024). TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting. ICLR. https://arxiv.org/abs/2405.14616
'''
models=[
(r'Seasonal-7·Seasonal-364는 최근 계절을 반복한다. 일별 주기는 $s=7,364$이며 월별 계절 기준선은 $s=12$다[17].',r'Seasonal-7 and Seasonal-364 repeat the latest seasonal cycle, with daily periods $s=7,364$; monthly persistence uses $s=12$[17].',r'\widehat y_{t+h}=y_{t+h-s\lceil h/s\rceil}.'),
(r'ETS(A,N,A)는 가법 오차·무추세·주간 가법 계절 상태를 갱신한다[17].',r'ETS(A,N,A) updates additive-error, no-trend, weekly additive-seasonal states[17].',r'\begin{aligned}\ell_t&=\alpha(y_t-s_{t-7})+(1-\alpha)\ell_{t-1},\\s_t&=\gamma(y_t-\ell_t)+(1-\gamma)s_{t-7},\\\widehat y_{t+h}&=\ell_t+s_{t+h-7\lceil h/7\rceil}.\end{aligned}'),
(r'ARIMA는 비계절 차분과 AR·MA 다항식을 사용한다. SARIMA는 주기 7의 계절 차분과 계절 다항식을 더하며 차수는 자동 탐색한다[17]. $B$는 시차 연산자다.',r'ARIMA uses nonseasonal differencing and AR/MA polynomials; SARIMA adds weekly seasonal differencing and seasonal polynomials with automatic order search[17]. $B$ denotes the lag operator.',r'\begin{aligned}\phi(B)(1-B)^d y_t&=c+\theta(B)\varepsilon_t,\\\phi(B)\Phi(B^7)(1-B)^d(1-B^7)^D y_t&=c+\theta(B)\Theta(B^7)\varepsilon_t.\end{aligned}'),
(r'Ridge[18]와 Lasso[19]는 과거 시차·달력·노드 특징 $X$의 선형 예측에 각각 제곱 L2와 L1 벌점을 부여한다.',r'Ridge[18] and Lasso[19] use lag, calendar, and node features $X$, penalizing squared L2 and L1 coefficient norms, respectively.',r'\widehat\beta=\arg\min_\beta\{\|Y-X\beta\|_2^2+\lambda P(\beta)\},\quad P_R=\|\beta\|_2^2,\quad P_L=\|\beta\|_1.'),
(r'XGBoost[20]와 LightGBM[21]은 회귀나무 $T_k$의 가법 앙상블이다. 각각 정규화된 부스팅 목적함수와 효율적인 히스토그램·leaf-wise 학습을 사용한다.',r'XGBoost[20] and LightGBM[21] sum regression trees $T_k$, using regularized boosting and efficient histogram/leaf-wise tree learning, respectively.',r'\widehat y(\mathbf x)=\sum_{k=1}^{K}\eta T_k(\mathbf x).'),
(r'Linear·NLinear·DLinear[22]는 각각 과거 창 $\mathbf x$의 직접 선형 사상, 마지막 관측 중심화, 이동평균 $\operatorname{MA}$ 기반 추세·계절 분해를 사용한다.',r'Linear, NLinear, and DLinear[22] use direct temporal projection, last-observation centering, and moving-average trend/seasonal decomposition, respectively.',r'\begin{aligned}\widehat{\mathbf y}_{L}&=W\mathbf x+b,\\\widehat{\mathbf y}_{N}&=W(\mathbf x-x_t\mathbf 1)+b+x_t\mathbf 1,\\\widehat{\mathbf y}_{D}&=W_s(\mathbf x-\operatorname{MA}(\mathbf x))+W_t\operatorname{MA}(\mathbf x)+b.\end{aligned}'),
(r'OLinear[23]는 가역 정규화 $N$과 시간축 직교기저 $Q$를 이용해 변환 공간에서 예측한다. $g_\theta$는 embedding·NormLin·출력 head를 포함한 사상이다.',r'OLinear[23] forecasts in an orthogonally transformed domain with reversible normalization $N$ and temporal bases $Q$; $g_\theta$ includes the embedding, NormLin mapping, and output head.',r'\widehat{\mathbf y}=N^{-1}\!\left[g_\theta(Q_{\rm in}^{\top}N(\mathbf x),Q_{\rm out})\right].'),
(r'LSTM[24]은 입력·망각·출력 게이트 $i_t,f_t,o_t$로 셀 상태를 갱신하고 마지막 은닉 상태에서 28일을 직접 예측한다.',r'LSTM[24] updates its cell through input, forget, and output gates and directly predicts 28 days from the final hidden state.',r'\begin{aligned}c_t&=f_t\odot c_{t-1}+i_t\odot\widetilde c_t,\quad h_t=o_t\odot\tanh(c_t),\\\widehat{\mathbf y}&=Wh_t+b.\end{aligned}'),
(r'Autoformer[25]는 계절·추세 분해와 지연별 Auto-Correlation 집계를 결합한다. 아래 식에서 $a_\tau$는 선택 지연의 정규화 가중치다.',r'Autoformer[25] combines seasonal/trend decomposition with delay-based Auto-Correlation aggregation; $a_\tau$ denotes normalized weights over selected delays.',r'\operatorname{AutoCorr}(Q,K,V)=\sum_{\tau\in\mathcal T}a_\tau\operatorname{Roll}(V,\tau).'),
(r'TimeMixer[26]는 다중 해상도 과거 창을 PDM으로 혼합하고 해상도별 예측 head를 FMM에서 합산한다.',r'TimeMixer[26] mixes multiscale histories through PDM and combines scale-specific forecasting heads through FMM.',r'\widehat{\mathbf y}=\sum_{m=0}^{M}\operatorname{Head}_m\!\left(\operatorname{PDM}_m(\mathbf x^{(0:M)})\right).'),
(r'ResNet-18·ResNet-50[16]은 1차원 잔차 합성곱과 전역 평균 pooling(GAP) 뒤에 직접 예측 head를 둔다. 두 깊이는 BasicBlock [2,2,2,2]와 Bottleneck [3,4,6,3], 단계 폭 64/128/256/512를 사용한다. $P_l$은 필요한 경우 차원을 맞추는 shortcut이다.',r'ResNet-18 and ResNet-50[16] use one-dimensional residual convolutions, global average pooling (GAP), and a direct forecast head. They use BasicBlock [2,2,2,2] and Bottleneck [3,4,6,3] stages with widths 64/128/256/512; $P_l$ projects the shortcut when dimensions change.',r'\begin{aligned}z^{l+1}&=\sigma(P_l z^l+F_l(z^l)),\\\widehat{\mathbf y}&=W\operatorname{GAP}(z^L)+b.\end{aligned}')]
for lang in ['ko','en']:
 p=D/f'manuscript_{lang}.md';s=p.read_text()
 heading='### 4.2 예측모형과 비교 조건' if lang=='ko' else '### 4.2 Forecasting models and comparison conditions'
 text=heading+'\n\n'+('모형 18개를 동일한 일별 예측 과업에 적용한다. $t$는 마지막 관측일, $h$는 예측 시차이며, 아래 식은 각 모형의 핵심 연산이다.\n\n' if lang=='ko' else 'All 18 models address the same daily forecasting task. Here $t$ is the last observation and $h$ the forecast lead; the equations summarize each model’s core operation.\n\n')
 for ko,en,eq in models:text+=(ko if lang=='ko' else en)+'\n\n$$\n'+eq+'\n$$\n\n'
 text+=('신경망은 시드 2021·2022·2023의 예측을 평균한다. 추가 신경망의 학습은 Adam 0.0001, batch 32, 최대 100 epoch, Validation WAPE patience 10을 사용하며 RTX 3070 CUDA로 수행했다. 저장된 학습 가중치·Validation/Test 예측을 재사용한다. 통계모형의 잔차 학습용 다단계 예측은 Train에서 추정한 모수와 각 기점 이전 상태로 생성하며, 평가 기준 예측은 기존 rolling 예측을 유지한다. 모든 모형에 같은 잔차 Ridge와 정보 조건을 적용한다. 정보 조건은 base·bias·history·timing-only·GDP·GDP+ESI·30일 지연 GDP+ESI의 일곱 가지다. 일별 18개와 월별 계절 기준선 1개에서 총 133개 예측 조건을 비교한다. 계열별 대표 목록은 표 4·5와 전체 결과를 연결하기 위해 유지한다.\n\n' if lang=='ko' else 'Neural forecasts average seeds 2021, 2022, and 2023. Newly trained networks use Adam at 0.0001, batches of 32, at most 100 epochs, Validation-WAPE patience 10, and RTX 3070 CUDA. Existing weights and Validation/Test forecasts are reused. Statistical Train residual paths use parameters estimated on Train and states preceding each origin; evaluation retains the original rolling forecasts. Every model receives the same residual Ridge and seven conditions: base, bias, history, timing-only, GDP, GDP plus ESI, and its 30-day-buffer variant. Eighteen daily models and one monthly seasonal reference yield 133 forecast conditions. Family representatives connect Tables 4–5 to the complete results.\n\n')
 s=re.sub(r'### 4\.2 .*?(?=### 4\.3)',lambda m:text,s,flags=re.S)
 for n in [5,6]:s=re.sub(r'### 4\.'+str(n)+r' .*?(?=### 4\.|## 5\.)','',s,flags=re.S)
 s=re.sub(r'^### 4\.4 [^\n]+\n','',s,flags=re.M)
 s=re.sub(r'^### 3\.\d+ [^\n]+\n','',s,flags=re.M)
 # Collapse Discussion to continuous prose, preserving every empirical result.
 s=re.sub(r'^### 6\.\d+ [^\n]+\n','',s,flags=re.M)
 if '[17] Hyndman' not in s:
  pos=s.index('## 부록 A.' if lang=='ko' else '## Appendix A.');s=s[:pos].rstrip()+'\n\n'+refs+'\n'+s[pos:]
 p.write_text(s)
print('Methods consolidated into 4.1-4.3; each of 18 models introduced with equation and primary reference')
