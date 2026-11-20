# 피드백3: 표·그림 수정 인계

2026-11-16. 활성 영문 원고의 표·그림만 수정했다. 기존 분석 문장은 유지했으며 새 그림 블록과 표 input만 추가했다. 기존 원자료·예측·4,000회 통계 결과를 덮어쓰지 않았다. 이전 산출물은 outputs/atm_pipeline_artifacts_before_feedback3_20261116에 보존했다.

## 피드백 항목별 반영

| 항목 | 반영 |
|---|---|
| 2 부호·표 머리글 | 표시되는 차이는 확장−2계층으로 통일. Table3 양쪽에 2-level/+State/+Region/+State+Region. 음수=오차 감소. |
| 3 구간 정밀도·안정성 | 기존4,000회 C.6 유지, Linear 경계 상한6자리. 완료된100,000회×3seed 결과를 새 보완 표로 연결. |
| 4 무작위 평균과 위치 | 그림에 실제보다 낮은 배치 수/30을 추가. CSV에 실제WAPE·평균차·2계층차를 함께 제공. 대표XGBoost의15/30·30/30을 그대로 표시. |
| 5 본문 배치 | F05를4.5, 대표XGBoost·Linear·NLinear 무작위분포를4.6에 삽입. 전체11모형은 부록E에 유지. |
| 5 상쇄 사례·규모 | G15와 규모별표 유지, 날짜 선택규칙을 표 주석에 구체화. F04는 음수 개선 방향으로 재생성. 항등식만을 위한 중복 그림은 추가하지 않음. |
| 6 복원 예측 관계 | checkpoint 재추론 출처·예측최대차·BaseWAPE차 및 원보정행렬고정 시 계층대비 보완표. Linear는 원래48원점·원Test고정으로 calibration자료만 변경한 대비를 새로 검산해 부록표 제공. |
| 7 재현 자료 | 실제 로컬 파일의 절대경로·SHA256을 reproduction_index_hashed.csv에 기록. 외부 접근주소나 새holdout은 만들지 않음. |
| 8 긴 TableF.1 | 음수진단44행을16/16/12행의3표로 분할, 명시적페이지경계. 원고 전체컴파일은 미실시. |

1의 초록·기여·결론 재작성, 7의 새 평가기간 확보, 8의 참고문헌·운영적 본문 수정은 이번 표·그림 범위 밖이다. 별도 재학습이 진행 중인 DLinear·OLinear·Linear 결과를 이번 주 표·그림에 섞지 않았다.

## 부호와 통계 범위

- Δ(k;2)=WAPEk−WAPE2. 음수는 정확도 개선.
- A=Δ총계−Δ공항. 음수는 총계 변화가 더 유리하다는 뜻이며, 두 수준 모두 개선됐다는 뜻과 구분한다. 상쇄격차 C=WAPEA−WAPET에 대해 A=C2−C4다.
- Dgeo=실제−무작위평균. 음수는 실제 구성이 평균보다 낮은 WAPE. 순위는 허용치1e-8pp를 적용한 기술적 빈도이며 p값이 아니다.
- 2계층은30배치 모두 동률인 고정기준선. boxplot·우열빈도를 제시하지 않는다.
- bootstrap RNG seed, 학습 seed, 무작위 매핑 반복은 각각 다른 변동이다. 동시구간은 블록길이별11개 A 가족에 대한 근사 구간이다.
- G15는 예측−실제라는 원시 signed error이며 음수=과소예측이다. 정확도 변화의 음수 개선과 구분한다.

## Linear 경계 결과

기존4,000회 상한의 음수 부호는 표시 정밀도 문제와 별개로 재현됐다. 동일 방법의100,000회 검산에서는8원점 상한이3seed 모두 음수,13원점 상한은3seed 모두 양수다. 따라서 모든 블록 길이에서 안정적으로0을 제외한다는 설명은 사용할 수 없다. 기존 주 결과는 유지하고 안정성표로 경계성을 드러냈다.

| 블록 | RNG seed | 4,000 상한 | 100,000 상한 |
|---|---|---:|---:|
| 4 | 20261111 | -0.033928 | -0.032303 |
| 4 | 20261112 | -0.033928 | -0.032798 |
| 4 | 20261113 | -0.033928 | -0.032901 |
| 8 | 20261111 | -0.000608 | -0.006419 |
| 8 | 20261112 | -0.000608 | -0.007059 |
| 8 | 20261113 | -0.000608 | -0.007087 |
| 13 | 20261111 | -0.000286 | +0.001614 |
| 13 | 20261112 | -0.000286 | +0.000742 |
| 13 | 20261113 | -0.000286 | +0.000419 |

## Linear calibration 재구성의 분리 확인

원래48개 원점·h1추정·원Test예측·동일보정방법을 고정하고 calibration 예측만 교체했다. 저장된 daily cache에서 공통48개 원점을 정렬해 추출했다.

| calibration | Airport Δ(pp) | 총계 Δ(pp) | A(pp) |
|---|---:|---:|---:|
| original_48 | -0.129274063 | -0.372993263 | -0.243719199 |
| reconstructed_common_48 | -0.129274071 | -0.372993289 | -0.243719219 |

DLinear·OLinear의 기존 복원은 저장된seed별checkpoint를CPU에서 다시추론한 결과다. 재학습·ensemble분할이 아니다. 기존ensemble과의차이가 생긴 정확한 원인은 기록으로 확정하지 않았다. 원래 주 결과는 유지했다. seed_recovery_fixed_projection_contrasts.csv와 보완표는 원보정행렬고정 아래 Test재추론평균만 바꾼 계층대비 진단이며, calibration·Test를 함께바꾸는 진행중재학습과 구분했다.

## 대표 날짜 재현

평가원점166개를시간순으로정렬한뒤 np.round((166−1)*[.25,.5,.75]).astype(int)를 사용한다. NumPy의 ties-to-even으로0기반위치41·82·124가선택된다. h=1의첫대상일은2023-10-16·2024-07-29·2025-05-19다. G15는중간위치82를사용한다. 날짜는오차크기를보고선택하지않았다.

## 산출물과 배치

- **F01_level_changes** (4.3 optional): [PDF](figures/pdf/F01_level_changes.pdf) · [PNG](figures/png/F01_level_changes.png) · [CSV](data/F01_level_changes.csv)
  Four-to-two-level WAPE changes and paired level contrasts. Intervals use the baseline 4,000-replication, eight-origin procedure for 11 contrasts.
- **F05_calibration_sensitivity** (4.5 main): [PDF](figures/pdf/F05_calibration_sensitivity.pdf) · [PNG](figures/png/F05_calibration_sensitivity.png) · [CSV](data/F05_calibration_sensitivity.csv)
  Sensitivity of four-to-two-level error changes to calibration origins and weighting. Every cell evaluates all 28 horizons; h=1 denotes matrix estimation.
- **F02_random_representative** (4.6 main): [PDF](figures/pdf/F02_random_representative.pdf) · [PNG](figures/png/F02_random_representative.png) · [CSV](data/F02_random_representative.csv)
  Actual and 30 matched random hierarchies. Stars mark actual WAPE and dashed lines the fixed two-level reference. Counts indicate random mappings with lower WAPE.
- **F02_random_distributions_1** (appendix E): [PDF](figures/pdf/F02_random_distributions_1.pdf) · [PNG](figures/png/F02_random_distributions_1.png) · [CSV](data/F02_random_distributions_1.csv)
  Actual and 30 matched random hierarchies. Stars mark actual WAPE and dashed lines the fixed two-level reference. Counts indicate random mappings with lower WAPE.
- **F02_random_distributions_2** (appendix E): [PDF](figures/pdf/F02_random_distributions_2.pdf) · [PNG](figures/png/F02_random_distributions_2.png) · [CSV](data/F02_random_distributions_2.csv)
  Actual and 30 matched random hierarchies. Stars mark actual WAPE and dashed lines the fixed two-level reference. Counts indicate random mappings with lower WAPE.
- **F02_random_distributions_3** (appendix E): [PDF](figures/pdf/F02_random_distributions_3.pdf) · [PNG](figures/png/F02_random_distributions_3.png) · [CSV](data/F02_random_distributions_3.csv)
  Actual and 30 matched random hierarchies. Stars mark actual WAPE and dashed lines the fixed two-level reference. Counts indicate random mappings with lower WAPE.
- **F03_geographic_comparison** (appendix E): [PDF](figures/pdf/F03_geographic_comparison.pdf) · [PNG](figures/png/F03_geographic_comparison.png) · [CSV](data/F03_geographic_comparison.csv)
  Actual-minus-random-mean WAPE contrasts (pp), with counts of random mappings achieving lower WAPE.
- **F04_airport_distribution** (appendix G): [PDF](figures/pdf/F04_airport_distribution.pdf) · [PNG](figures/png/F04_airport_distribution.png) · [CSV](data/F04_airport_distribution.csv)
  Airport-specific changes relative to two-level MinT-S. Negative changes indicate lower WAPE; horizontal ranges vary by model.
- **F06_airport_thresholds** (appendix F): [PDF](figures/pdf/F06_airport_thresholds.pdf) · [PNG](figures/png/F06_airport_thresholds.png) · [CSV](data/F06_airport_thresholds.csv)
  Airport change categories across four thresholds, using four levels minus two levels.
- **F07_negative_diagnostics** (appendix F): [PDF](figures/pdf/F07_negative_diagnostics.pdf) · [PNG](figures/png/F07_negative_diagnostics.png) · [CSV](data/F07_negative_diagnostics.csv)
  Negative MinT-S airport forecasts under actual hierarchies and diagnostic after-minus-before zeroing changes.
- **G14_intermediate_forecast_quality** (appendix G): [PDF](figures/pdf/G14_intermediate_forecast_quality.pdf) · [PNG](figures/png/G14_intermediate_forecast_quality.png) · [CSV](data/G14_intermediate_forecast_quality.csv)
  XGBoost direct versus summed-airport calibration accuracy.
- **G15_case_signed_errors** (appendix G): [PDF](figures/pdf/G15_case_signed_errors.pdf) · [PNG](figures/png/G15_case_signed_errors.png) · [CSV](data/G15_case_signed_errors.csv)
  XGBoost signed airport errors for 29 July 2024, horizon one; origin position 82 of 166 (zero-based).

모든 활성 TeX표는 tables에 복사했고 표시셀CSV는 data/table_cells_*.csv로 제공한다. 표의 반올림전 원자료는 source_*.csv와 signed 파생CSV에 있다. 표·그림 코드는 code/revise_atm_feedback3_artifacts.py, 파일별해시는 artifact_manifest.json이다. 기존 표·그림의 단위가 서로 다른 경우 축·표주석 정의를 우선한다.

## 남은 본문 연결과 배치 검토

별도 정확성검토의 기존 본문에는 Linear가 모든 블록에서 동시구간0을제외한다는 문장이 남을 수 있다. 이번에는 주장·초록을 바꾸지 않았으므로 새 안정성표의 경계결과에 맞춰 본문 검토가 필요하다. 현재 원고의 그림경로·label·참조와 표행수는 정적으로 확인했다. 실제 페이지번호와겹침여부는사용자가Overleaf에서컴파일한후확인할수있다.

[변경 파일 목록](changed_files.json) · [검증 기록](validation.json) · [재현 경로 CSV](data/reproduction_index_hashed.csv)


## 최신 본문 배치

[본문 배치 검토](main_layout_review.md)에 따른4.3~4.6 그림으로 갱신했다. 이전 F05 heatmap과 F04 ECDF의 설명 대신 최신 captions.csv와 main_layout_review.md를 사용한다. 본문은 표3개·핵심그림4개·설명그림1개이며 Table4는 부록F에 있다.

## 표 소수점

[소수점 표기 검토 및 수정 파일](decimal_precision_review.md)을 적용했다. 이전에 기재한 개별 셀의 자릿수 예외 대신 decimal_precision_policy.json의 열별 기준을 따른다.


## 수준별 변화 그림의 축 범위

Panel (a)의 x축은 −2~0.5 pp다. LSTM을 포함한 모든 점추정은 실제 위치에 표시한다. LSTM의 두 개별 신뢰구간은 왼쪽 범위 밖으로 이어지므로 화살표와 실제 하한값만 각각 표시했다. Panel (b)와 원래55개 통계행의 CSV는 유지했다.
