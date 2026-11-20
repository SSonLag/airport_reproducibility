# 현재 영문 원고의 표·그림 배치

2026-11-16. 활성 main의 input을 재귀 추적해 실제 표·그림 번호를 집계했습니다. 컴파일 전 TeX 연결 순서 기준입니다.

Main: `docs/paper_ATM_eng/elsarticle-template-harv.tex`

총 **표 36개·그림 12개**: 본문 표3개·그림7개, 부록 표33개·그림5개입니다. 이전 목록에서 빠진 temporal_design.png의 captionof도 실제 번호에 포함되며, 이번에는 일반 figure로 정리했습니다.

## 본문

| 번호 | 위치 | 내용 | 파일 |
|---|---|---|---|
| Figure 1 | 3.1 Data, Hierarchy, and Forecasting Task | Geographic hierarchy of the sample airports. Europe identifies the Total node. | [airport_hierarchy.png](/home/stevenpark00/research/airport/docs/paper_ATM_eng/figures/airport_hierarchy.png) |
| Figure 2 | 3.2 Temporal Separation and Rolling-origin Evaluation | Rolling input windows and overlapping forecast windows. | [temporal_design.png](/home/stevenpark00/research/airport/docs/paper_ATM_eng/figures/temporal_design.png) |
| Table 1 | 4.1 Forecasting Performance | Base forecasting accuracy | [forecasting.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/forecasting.tex) |
| Table 2 | 4.2 Airport--Total Reconciliation | Two-level reconciliation WAPE (%) and MinT-S gap (pp) | [minimal.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/minimal.tex) |
| Table 3 | 4.3 Intermediate-Level Effects | MinT-S WAPE at common evaluation levels by included hierarchy | [expansion.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/expansion.tex) |
| Figure 3 | 4.3 Intermediate-Level Effects | Four-to-two-level WAPE changes. (a) Individual 95% percentile intervals use eight-origin blocks and 4,000 replications. (b) Approximate simultaneous 95% intervals for 11 paired contrasts use 100,000 replications, RNG seed 20261111, and the indicated block lengths. | [F01_level_changes.pdf](/home/stevenpark00/research/airport/docs/paper_ATM_eng/figures/pipeline/F01_level_changes.pdf) |
| Figure 4 | 4.4 Estimation Sensitivity | Four-to-two-level error changes under four reconciliation-estimation settings. Points summarize the same 28-horizon evaluation; horizontal ranges vary by model. Lines connect settings within each evaluation level. | [F05_calibration_sensitivity.pdf](/home/stevenpark00/research/airport/docs/paper_ATM_eng/figures/pipeline/F05_calibration_sensitivity.pdf) |
| Figure 5 | 4.5 Geographic Composition | Actual geography and 30 matched random hierarchies for XGBoost, NLinear, and DLinear. Stars mark actual WAPE, boxes random quartiles and medians, and dashed lines the fixed two-level reference. Counts indicate random mappings with lower WAPE. | [F02_random_representative.pdf](/home/stevenpark00/research/airport/docs/paper_ATM_eng/figures/pipeline/F02_random_representative.pdf) |
| Figure 6 | 4.5 Geographic Composition | XGBoost calibration WAPE for direct intermediate forecasts and summed airport forecasts, at one day and across 28 horizons. | [G14_intermediate_forecast_quality.pdf](/home/stevenpark00/research/airport/docs/paper_ATM_eng/figures/pipeline/G14_intermediate_forecast_quality.pdf) |
| Figure 7 | 4.6 Airport-Level Distribution | Airport-specific changes relative to two levels. (a) Points are medians and segments span Q1 to Q3. (b) Shares of 71 airports with lower WAPE use a tolerance of 1e-8 pp. Interquartile segments describe airport distributions. | [F04_airport_distribution.pdf](/home/stevenpark00/research/airport/docs/paper_ATM_eng/figures/pipeline/F04_airport_distribution.pdf) |

## 부록

| 번호 | 위치 | 내용 | 파일 |
|---|---|---|---|
| Table A.1 | A.1 Model Settings | Base forecasting models and main settings | [a_model_settings.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_model_settings.tex) |
| Table A.2 | A.2 Intermediate-Level Base Accuracy | Base accuracy at intermediate levels | [a_base_intermediate_levels.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_base_intermediate_levels.tex) |
| Table B.1 | B.1 Reconciliation under Expanded Hierarchies | Reconciliation WAPE (%) in the 3-State hierarchy | [a_reconciliation_state.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_reconciliation_state.tex) |
| Table B.2 | B.1 Reconciliation under Expanded Hierarchies | Reconciliation WAPE (%) in the 3-Region hierarchy | [a_reconciliation_region.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_reconciliation_region.tex) |
| Table B.3 | B.1 Reconciliation under Expanded Hierarchies | Reconciliation WAPE (%) in the four-level hierarchy | [a_reconciliation_full.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_reconciliation_full.tex) |
| Table B.4 | B.2 Airport-Level Changes Relative to the Two-Level Hierarchy | Airport-specific error changes from two levels to 3-State (pp) | [a_airport_hierarchy_state.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_airport_hierarchy_state.tex) |
| Table B.5 | B.2 Airport-Level Changes Relative to the Two-Level Hierarchy | Airport-specific error changes from two levels to 3-Region (pp) | [a_airport_hierarchy_region.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_airport_hierarchy_region.tex) |
| Table B.6 | B.2 Airport-Level Changes Relative to the Two-Level Hierarchy | Airport-specific error changes from two to four levels (pp) | [a_airport_hierarchy_full.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_airport_hierarchy_full.tex) |
| Table B.7 | B.3 Airport-Level Improvements Relative to Base Forecasts | Number and percentage of airports improved relative to Base | [a_base_heterogeneity.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_base_heterogeneity.tex) |
| Table C.1 | C.1 Seed-wise Base Accuracy | Seed-wise base accuracy: Airport and Total | [a_seed_metrics_common.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_seed_metrics_common.tex) |
| Table C.2 | C.1 Seed-wise Base Accuracy | Seed-wise base accuracy: State and Region | [a_seed_metrics_intermediate.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_seed_metrics_intermediate.tex) |
| Table C.3 | C.2 Hierarchy-Contrast Intervals | Airport hierarchy change and individual 95% intervals (pp) | [a_hierarchy_intervals_airport.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_hierarchy_intervals_airport.tex) |
| Table C.4 | C.2 Hierarchy-Contrast Intervals | Total hierarchy change and individual 95% intervals (pp) | [a_hierarchy_intervals_europe.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_hierarchy_intervals_europe.tex) |
| Table C.5 | C.3 Individual Paired Level-Contrast Intervals | Total-minus-Airport hierarchy change and paired 95% intervals (pp) | [a_level_gain_contrast.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_level_gain_contrast.tex) |
| Table C.6 | C.4 Simultaneous Paired Level-Contrast Intervals | Paired error-change contrast and approximate simultaneous 95% intervals (pp) | [a_simultaneous.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_simultaneous.tex) |
| Table C.7 | C.4 Simultaneous Paired Level-Contrast Intervals | Linear level-contrast intervals: Monte Carlo stability | [a_bootstrap_stability.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_bootstrap_stability.tex) |
| Table C.8 | C.5 Checkpoint Re-inference and Fixed-Projection Comparisons | Checkpoint re-inference and original-ensemble differences | [a_seed_recovery_provenance.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_seed_recovery_provenance.tex) |
| Table C.9 | C.5 Checkpoint Re-inference and Fixed-Projection Comparisons | Checkpoint re-inference: hierarchy contrasts with fixed original projections | [a_seed_recovery_contrasts.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_seed_recovery_contrasts.tex) |
| Table C.10 | C.6 Final-Fit Replication with Retained Seed Forecasts | Same-seed final-fit replication: Base accuracy and hierarchy error changes | [a_final_fit_replication.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_final_fit_replication.tex) |
| Table D.1 | D.1 Origin and Horizon-Weighting Comparisons | Reconciliation-estimation sensitivity: two-to-four-level error changes (pp) | [a_sensitivity.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_sensitivity.tex) |
| Table D.2 | D.2 Shared-Origin Calibration Comparison | Linear: changing calibration predictions at the same 48 origins | [a_linear_calibration_reconstruction.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_linear_calibration_reconstruction.tex) |
| Table E.1 | E.1 Summary across Thirty Mappings | Actual and random four-level hierarchies | [a_random_full.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_random_full.tex) |
| Figure E.1 | E.2 Distributions by Model and Evaluation Level | Actual geographic and 30 matched random hierarchies. Stars identify actual WAPE; boxes show random quartiles and medians; the dashed line is the fixed two-level reference. Counts indicate random mappings with lower WAPE. | [F02_random_distributions_1.pdf](/home/stevenpark00/research/airport/docs/paper_ATM_eng/figures/pipeline/F02_random_distributions_1.pdf) |
| Figure E.2 | E.2 Distributions by Model and Evaluation Level | Actual geographic and 30 matched random hierarchies. Stars identify actual WAPE; boxes show random quartiles and medians; the dashed line is the fixed two-level reference. Counts indicate random mappings with lower WAPE. | [F02_random_distributions_2.pdf](/home/stevenpark00/research/airport/docs/paper_ATM_eng/figures/pipeline/F02_random_distributions_2.pdf) |
| Figure E.3 | E.2 Distributions by Model and Evaluation Level | Actual geographic and 30 matched random hierarchies. Stars identify actual WAPE; boxes show random quartiles and medians; the dashed line is the fixed two-level reference. Counts indicate random mappings with lower WAPE. | [F02_random_distributions_3.pdf](/home/stevenpark00/research/airport/docs/paper_ATM_eng/figures/pipeline/F02_random_distributions_3.pdf) |
| Table F.1 | F.1 Paired Airport Changes by Hierarchy | Airport-specific error changes relative to two-level MinT-S | [heterogeneity.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/heterogeneity.tex) |
| Figure F.1 | F.2 Coverage under Change-Magnitude Thresholds | Airport improvement coverage under four change-magnitude thresholds, from two to four levels. Thresholds are in pp. | [F06_airport_thresholds.pdf](/home/stevenpark00/research/airport/docs/paper_ATM_eng/figures/pipeline/F06_airport_thresholds.pdf) |
| Table F.2 | F.3 Negative Forecasts and Aggregate Impact | Negative MinT-S airport forecasts and diagnostic zeroing effects (1/3) | [a_negative_mints.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_negative_mints.tex) |
| Table F.3 | F.3 Negative Forecasts and Aggregate Impact | Negative MinT-S airport forecasts and diagnostic zeroing effects (2/3) | [a_negative_mints.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_negative_mints.tex) |
| Table F.4 | F.3 Negative Forecasts and Aggregate Impact | Negative MinT-S airport forecasts and diagnostic zeroing effects (3/3) | [a_negative_mints.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_negative_mints.tex) |
| Table F.5 | F.4 Sensitivity of Hierarchy Error Changes | Hierarchy error changes before and after coherent diagnostic zeroing (pp) | [a_negative_gain_sensitivity.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_negative_gain_sensitivity.tex) |
| Table G.1 | G.1 Paired Error Changes by Airport Size | Airport-specific error changes by training-period movement-volume group | [a_size_paired_gains.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_size_paired_gains.tex) |
| Table G.2 | G.2 Airport-Specific Bias Changes | Airport-specific normalized bias from two to four levels | [a_bias_changes.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_bias_changes.tex) |
| Table G.3 | G.3 XGBoost Intermediate Forecasts and Adjustments | XGBoost calibration quality of direct intermediate and summed airport forecasts | [a_xgboost_quality.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_xgboost_quality.tex) |
| Table G.4 | G.3 XGBoost Intermediate Forecasts and Adjustments | XGBoost total forecasts and adjustments relative to Base | [a_xgboost_adjustments.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_xgboost_adjustments.tex) |
| Table G.5 | G.4 Representative One-Day Error Balances | XGBoost airport error balance at selected one-day-ahead forecasts | [a_xgboost_case_dates.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_xgboost_case_dates.tex) |
| Figure G.1 | G.4 Representative One-Day Error Balances | XGBoost airport errors (forecast minus observed movements) for 29 July 2024 at horizon one, across four hierarchy compositions. | [G15_case_signed_errors.pdf](/home/stevenpark00/research/airport/docs/paper_ATM_eng/figures/pipeline/G15_case_signed_errors.pdf) |
| Table I.1 | I.1 Forecasts with Fixed Fitting and Reconciliation | Fixed-model subsequent-period accuracy, April--September 2026 | [a_subsequent_period.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_subsequent_period.tex) |

## 배치 원칙

- 본문은 기본예측→최소 보정→중간계층 효과→보정 설정→지리 구성→공항 분포 순서입니다.
- 핵심 산출물마다 본문 소개→산출물→수치 해석→다음 질문 순서를 유지했습니다.
- Figure 1은 지리 계층, Figure 2는 시간 설계, Results 그림은 Figure 3–7입니다. 기존 이미지 12개를 유지했습니다.
- 부록 C의 checkpoint 표는 동시구간과 별도 서브섹션, D의 동일 원점 진단도 별도 서브섹션으로 구분했습니다. 표 번호는 유지했습니다.
- 부록 H는 재현 설명만 포함합니다. 과거 G03·G16·F03·F07은 활성 그림에 포함하지 않았습니다.
- 실제 페이지의 여백·float 위치는 컴파일 후 확인 항목입니다.
