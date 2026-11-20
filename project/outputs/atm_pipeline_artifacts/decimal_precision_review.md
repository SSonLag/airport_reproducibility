# 표 소수점 표기 전면 점검

활성 표 파일34개(표36개)를 점검했다. 같은 지표·열의 자릿수를 통일하고 원자료에서 다시 반올림했다. 원자료·예측·통계 계산은 변경하지 않았다.

- WAPE·일반 변화량: 세 자리. Table3의 절대 WAPE와 Δ 모두 세 자리.
- MAE·RMSE: 두 자리. 공항 비율: 두 자리, 개수: 정수.
- 개별·동시구간 표: 점추정과 모든 끝점을 여섯 자리. Linear만 자릿수를 늘리는 예외를 없앴다.
- 음수 진단·bootstrap 안정성: 열별로 기존 다섯·여섯 자리 유지.
- 복원 영향 진단: 작은 수치 차이를 확인하는 목적에 맞춰 해당 열 전체에 여섯·아홉 자리 유지.
- 반올림 후 0인 변화량도 원값의 부호를 유지하여 +0.000 또는 −0.000으로 표시한다. 정확히 0인 변화량은 +0.000으로 표시하며, WAPE·비율 등 비음수 지표에는 부호를 추가하지 않는다.
- 학습률·dropout 등 모형 설정값은 결과 지표가 아니므로 변경하지 않았다.

## 수정된 Overleaf 파일

- [sections/appendix/03_seed_variability_and_intervals.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/sections/appendix/03_seed_variability_and_intervals.tex)
- [tables/a_airport_hierarchy_region.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_airport_hierarchy_region.tex)
- [tables/a_base_intermediate_levels.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_base_intermediate_levels.tex)
- [tables/a_hierarchy_intervals_airport.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_hierarchy_intervals_airport.tex)
- [tables/a_hierarchy_intervals_europe.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_hierarchy_intervals_europe.tex)
- [tables/a_level_gain_contrast.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_level_gain_contrast.tex)
- [tables/a_negative_mints.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_negative_mints.tex)
- [tables/a_reconciliation_full.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_reconciliation_full.tex)
- [tables/a_reconciliation_region.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_reconciliation_region.tex)
- [tables/a_reconciliation_state.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_reconciliation_state.tex)
- [tables/a_seed_metrics_common.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_seed_metrics_common.tex)
- [tables/a_seed_metrics_intermediate.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_seed_metrics_intermediate.tex)
- [tables/a_sensitivity.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_sensitivity.tex)
- [tables/a_simultaneous.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_simultaneous.tex)
- [tables/a_size_paired_gains.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/a_size_paired_gains.tex)
- [tables/expansion.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/expansion.tex)
- [tables/forecasting.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/forecasting.tex)
- [tables/minimal.tex](/home/stevenpark00/research/airport/docs/paper_ATM_eng/tables/minimal.tex)

전체 열별 점검: [decimal_precision_audit.csv](data/decimal_precision_audit.csv). 생성 코드: [standardize_atm_table_precision.py](code/standardize_atm_table_precision.py). 전체 컴파일은 수행하지 않았다.

