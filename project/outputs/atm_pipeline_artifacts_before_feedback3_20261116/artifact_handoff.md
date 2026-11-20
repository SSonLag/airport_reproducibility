# ATM 논문 산출물 인계

작성일: 2026-11-13 (Asia/Seoul). 입력 EXPERIMENT_READY의 검증된 11모형·30배치 완료 범위를 사용했다.

## 활성 원고 판단

활성 원고는 `docs/paper_ATM_eng/elsarticle-template-harv.tex`다. 인계 문서의 지정, 사용자 영문판 우선 지시, 실제 main의 영문 abstract·Results 입력 연결, 영문판에만 반영된 placeins/flafter 및 최신 표 배치 설정이 일치한다. `paper_ATM`은 한국어 대응 원고와 기존 분석 자료의 보관 경로다. 두 원고 모두 변경하지 않았다.

## 공통 규칙

- 표본 총계는 선택한 71개 공항의 일별 IFR 도착+출발 합이다. 모든 표·그림의 표시명은 Sample total이며 원본 CSV의 europe 내부 ID는 추적을 위해 유지한다.
- WAPE는 %, 차이는 pp. Δ(2−k)=WAPE2−WAPEk, 양수는 개선이다. A=Δ총계−Δ공항, C=공항WAPE−총계WAPE, A=C4−C2다.
- 실제 구성 우위는 인계 정의인 무작위 **평균** WAPE−실제 WAPE다. 이전 10모형 G13은 중앙값 기준이므로 이번 F03과 수치를 혼용하지 않는다.
- 모형 순서는 Seasonal naive, ETS, SARIMA, Ridge, Lasso, XGBoost, LSTM, Linear, NLinear, DLinear, OLinear, TimeMixer다. Seasonal naive는 T01과 중간수준 Base 표에만 포함한다.
- T02는 Airport BU·TD·OLS·WLS·MinT-S, 총계 TD·BU·OLS·WLS·MinT-S 순서다. Gap은 MinT-S와 최선 사이의 비음수 거리다. T03은 모형·수준별 최저 WAPE에 볼드, 절대 개선량 0.01 pp 이상에 연한 색을 적용한다. T04에는 볼드와 Worsened 열이 없다.

## 산출물 및 배치 제안

| ID | 목적 / 권장 배치 | 파일 |
|---|---|---|
| T01_forecasting | 4.1 | [table](tables/T01_forecasting.tex) · [CSV](data/T01_forecasting.csv) |
| S01_base_intermediate | appendix A | [table](tables/S01_base_intermediate.tex) · [CSV](data/S01_base_intermediate.csv) |
| T02_minimal | 4.2 | [table](tables/T02_minimal.tex) · [CSV](data/T02_minimal.csv) |
| T03_expansion | 4.3 | [table](tables/T03_expansion.tex) · [CSV](data/T03_expansion.csv) |
| T04_heterogeneity | 4.4 | [table](tables/T04_heterogeneity.tex) · [CSV](data/T04_heterogeneity.csv) |
| S02_seed_common | appendix C | [table](tables/S02_seed_common.tex) · [CSV](data/S02_seed_common.csv) |
| S03_seed_intermediate | appendix C | [table](tables/S03_seed_intermediate.tex) · [CSV](data/S03_seed_intermediate.csv) |
| S04_A_simultaneous | 4.3 or appendix C | [table](tables/S04_A_simultaneous.tex) · [CSV](data/S04_A_simultaneous.csv) |
| S05_intervals_airport | appendix C | [table](tables/S05_intervals_airport.tex) · [CSV](data/S05_intervals_airport.csv) |
| S05_intervals_europe | appendix C | [table](tables/S05_intervals_europe.tex) · [CSV](data/S05_intervals_europe.csv) |
| S06_random_full | random comparison appendix | [table](tables/S06_random_full.tex) · [CSV](data/S06_random_full.csv) |
| S07_sensitivity | sensitivity appendix | [table](tables/S07_sensitivity.tex) · [CSV](data/S07_sensitivity.csv) |
| S08_negative_mints | appendix diagnostic | [table](tables/S08_negative_mints.tex) · [CSV](data/S08_negative_mints.csv) |
| S09_negative_gain_sensitivity | appendix diagnostic | [table](tables/S09_negative_gain_sensitivity.tex) · [CSV](data/S09_negative_gain_sensitivity.csv) |
| F01_level_gains | 4.3 main | [figure](figures/pdf/F01_level_gains.pdf) · [CSV](data/F01_level_gains.csv) |
| F04_airport_distribution | 4.4 appendix or main alternative | [figure](figures/pdf/F04_airport_distribution.pdf) · [CSV](data/F04_airport_distribution.csv) |
| F05_calibration_sensitivity | sensitivity main | [figure](figures/pdf/F05_calibration_sensitivity.pdf) · [CSV](data/F05_calibration_sensitivity.csv) |
| F06_airport_thresholds | appendix | [figure](figures/pdf/F06_airport_thresholds.pdf) · [CSV](data/F06_airport_thresholds.csv) |
| F02_random_distributions_1 | random comparison appendix | [figure](figures/pdf/F02_random_distributions_1.pdf) · [CSV](data/F02_random_distributions_1.csv) |
| F02_random_distributions_2 | random comparison appendix | [figure](figures/pdf/F02_random_distributions_2.pdf) · [CSV](data/F02_random_distributions_2.csv) |
| F02_random_distributions_3 | random comparison appendix | [figure](figures/pdf/F02_random_distributions_3.pdf) · [CSV](data/F02_random_distributions_3.csv) |
| F03_geographic_advantage | random comparison main | [figure](figures/pdf/F03_geographic_advantage.pdf) · [CSV](data/F03_geographic_advantage.csv) |
| F07_negative_diagnostics | appendix only | [figure](figures/pdf/F07_negative_diagnostics.pdf) · [CSV](data/F07_negative_diagnostics.csv) |

표와 그림의 label은 artifact 접두어로 독립 지정했다. 기존 표를 교체할 때에는 원고의 기존 label을 유지하거나 참조를 함께 맞춘다. 각 그림은 PDF·PNG와 독립 figure TeX를 제공한다. figure TeX의 경로는 산출물 루트를 기준으로 하므로 원고에 옮길 때 경로를 맞춘다. 표는 booktabs·graphicx가 필요하고 T03은 xcolor의 table 옵션을 추가한다. 본문에는 F01·F03·F05를 우선 검토하고 공항 분포 F04는 4.4의 표와 함께 선택한다. F02 세 장은 F03의 전체 분포 근거로 부록에 배치한다. F06과 F07은 부록 우선이다. 상쇄·편향은 기반 CSV를 제공하며 F01과 중복되는 그림은 추가하지 않았다.

## 주요 해석

### 4.3 수준별 개선과 다중비교

F01은 기존 검증 그림 M01을 그대로 재사용했다. 양수 A는 총계의 개선량이 더 크거나 악화량이 더 작다는 뜻이다. NLinear는 두 수준에서 모두 악화하면서 A가 양수다. S04는 11개 A의 근사 동시 구간을 주 블록 8과 민감도 4·13으로 제공한다. 주 설정에서 LSTM·Linear·DLinear·OLinear의 동시 구간 하한이 0보다 크며 Linear 하한은 0에 가깝다.

중심화 비학생화 max-absolute circular block bootstrap, 4,000회, seed20261111을 사용한 저장 결과다. 각 블록 길이 안의 11개 A가 하나의 family이며 세 길이 전체를 공동 보장하는 구간으로 쓰지 않는다. 고정 예측과 보정행렬에 조건부인 근사 평가기간 변동 구간이다. 개별 percentile 구간은 seed20261106의 별도 계산이며, Holm p값·max-t 구간으로 명명하지 않는다.

### 실제 계층과 무작위 대조

F02의 별은 실제 지리적 구성, 점은 배치 30개, 상자는 Q1–Q3와 중앙값, 점선은 고정 2계층이다. 2계층은 모든 배치가 동일하므로 boxplot과 우열 순위를 만들지 않았다. F03의 첫 숫자는 평균−실제(pp), 둘째 숫자는 허용치 1e-8 pp를 적용해 실제보다 낮은 WAPE를 낸 무작위 배치 수/30이다. 빈도는 기술적 비교이며 p값 또는 미래 성능 확률이 아니다.

| 모형 | 4계층 Airport 실제 우위(pp) | 4계층 총계 실제 우위(pp) |
|---|---:|---:|
| ETS | +0.012 | +0.018 |
| SARIMA | +0.019 | +0.028 |
| Ridge | +0.047 | +0.137 |
| Lasso | +0.046 | +0.105 |
| XGBoost | -0.040 | -0.235 |
| LSTM | +0.274 | +0.628 |
| Linear | +0.030 | +0.110 |
| NLinear | -0.223 | -0.254 |
| DLinear | +0.043 | +0.304 |
| OLinear | +0.409 | +0.809 |
| TimeMixer | +0.056 | +0.099 |

실제 4계층은 두 수준 모두 각각 9/11모형에서 무작위 평균보다 낮은 WAPE다. 그러나 2계층 대비 실제 계층의 개선은 공항 5/11, 총계 9/11이다. ETS의 극소 개선은 방향 집계에만 포함하고 실질적 효과로 강조하지 않는다. 무작위 재배치는 집계 패턴과 새 중간 예측을 함께 바꾸므로, 지리적 의미만의 순수 인과효과로 해석하지 않는다.

### 공항 분포와 상쇄·편향

T04와 F04는 동일 공항에 대해 계산한 2계층 대비 개선량 분포다. 전체 Airport WAPE는 운항량을 가중하지만 개선 공항 비율은 공항에 같은 비중을 준다. IQR은 Q3−Q1의 폭이며 Q1–Q3 구간 자체와 구분한다. F06은 τ를 바꾼 개선 범위의 민감도다. cancellation_accounting.csv의 C 변화와 A는 항등식이며 원인 분리의 증거가 아니다. airport_bias_and_volume.csv는 편향 방향과 학습기간 운항량을 제공한다. 규모 그룹은 2016–2021 평균 운항량 순위의 24/24/23 분할이다.

### 보정 민감도

F05·S07은 ETS·XGBoost·Linear 세 모형의 네 조건이다. h1은 보정행렬 추정 시차이며 모든 셀은 28시차 평가다. 주별/일별 원점 수는48/330, 구간별 오차 행은336/2310이다. 의존하는 행 수를 독립 표본 수로 쓰지 않는다. Linear 추가 calibration은 공통 원점에서 원래 예측과 최대0.0012340785 movements 차이가 있어, 모든 차이를 원점 수 증가만의 효과로 쓰지 않는다.

### seed 변동

T01은 평균 예측의 정확도이며 S02·S03은 seed별 지표의 평균±표본 SD다. 두 값은 일반적으로 같지 않다. ETS·SARIMA는 단일 적합이다. DLinear·OLinear의 seed 예측은 기존 복구 bundle이며 원래 ensemble과 최대 절대 차이는 각각0.0022918601·0.1673939366 movements다. 복구 seed의 변동을 원래 ensemble의 완전 일치 재현으로 쓰지 않는다. 무작위 배치 SD와 학습 seed SD는 별개다.

### 음수 진단의 배치

본문에는 필요한 경우 전체 수준 영향과 핵심 방향 유지에 관한 짧은 언급만 권한다. F07·S08·S09와 affected-node CSV는 부록용이다. MinT-S 공항의 nodewise zeroing WAPE 개선 최대는0.00202716 pp이며 OLinear·3-Region·LGSA에는305/4648개 음수(6.562%)와0.587009 pp의 공항별 제거 가능 WAPE가 집중된다. 전체 공항 수준의 작은 영향과 특정 공항의 집중을 나누어 설명한다.

각 노드 0 처리는 정합성을 보장하지 않는다. 공항 0 처리 후 재합산은 정합 진단이며 두 처리는 새 주 방법으로 선택된 결과가 아니다. 비교된 모든 방법의 표본 총계에 음수는 없다. OLS의 영향은 MinT-S보다 클 수 있으므로 MinT-S의 작은 영향을 모든 방법에 일반화하지 않는다. 무작위 전 배치와 민감도 전 조건의 음수 검사는 인계 범위 밖이다.

## 재현·검증

[artifact_manifest.json](artifact_manifest.json)에 모든 산출물·생성 코드의 절대경로·SHA256·출처·계산 정의를 기록했다. [validation.json](validation.json)은 입력 해시·수치 대조·원고 불변 검사를 기록한다. CSV는 반올림 전 수치를 저장하며 표와 그림 표시만 반올림했다. 생성 코드는 [code/build_artifacts.py](code/build_artifacts.py), 실행 설명은 [code/README.md](code/README.md)다. 기존 그림의 원 생성 코드도 참고용으로 포함했다.

검증 범위: 인계 manifest4090개 파일 해시,12모형×4수준 Base 지표144개 배열 재계산,기존 Results4표 수치 일치,seed별 지표 재계산과 기존 CSV 일치,11×30 무작위 전체성·평균·SD·동률 재계산,실제 계층 참조 일치,상쇄 항등식,음수 진단 개선 부호,PDF/PNG 존재와 이미지 읽기,TeX 구조 정적 점검. 별도 검산 코드 verify_artifacts.py가 최종 표·그림 CSV를 원본 결과와 교차 대조하며 상세 기록은 reproducibility/artifact_cross_verification.json에 있다. 전체 원고 및 독립 TeX의 컴파일은 수행하지 않았다.

E8 새 기간·운영 시나리오는 미수행 범위로 유지했다. 통계 구간의 실제 coverage를 새로 입증하지 않았고, 원래 실험 검산 보고서의 보장 범위를 확장하지 않았다. 본문·원자료·예측·원본 통계 파일은 변경하지 않았다. ARTIFACTS_READY는 모든 파일 해시 검증 후 마지막에 원자적으로 생성한다.

## 짧은 영문 캡션

**F01_level_gains.** Gains from two to four levels and paired differences in gains. Intervals are individual 95% percentile and approximate simultaneous 95% intervals for 11 model contrasts, using eight-origin blocks and 4,000 replications.

**F04_airport_distribution.** Airport-specific WAPE gains from two levels to each expanded hierarchy. Horizontal ranges vary across model panels.

**F05_calibration_sensitivity.** Sensitivity of two-to-four-level gains to calibration origins and weighting. All cells evaluate 28 forecast horizons; h=1 refers to matrix estimation.

**F06_airport_thresholds.** Airport improvement coverage under four gain thresholds, from two to four levels. Thresholds are in percentage points.

**F02_random_distributions_1.** Actual geographic and 30 matched random hierarchies. Stars identify actual WAPE; boxes show random quartiles and medians; the dashed line is the fixed two-level reference.

**F02_random_distributions_2.** Actual geographic and 30 matched random hierarchies. Stars identify actual WAPE; boxes show random quartiles and medians; the dashed line is the fixed two-level reference.

**F02_random_distributions_3.** Actual geographic and 30 matched random hierarchies. Stars identify actual WAPE; boxes show random quartiles and medians; the dashed line is the fixed two-level reference.

**F03_geographic_advantage.** Geographic advantage over the random mean (pp). Counts show random mappings with lower WAPE than the actual hierarchy, using a tolerance of 1e-8 pp.

**F07_negative_diagnostics.** Negative airport forecast rates and diagnostic WAPE reductions after nodewise zeroing. Values refer to actual-hierarchy MinT-S forecasts.

