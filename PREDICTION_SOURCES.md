# 예측 출처와 사용 결과

| 자료 | 패키지 내부 경로 | 용도 |
|---|---|---|
| 원 ensemble 기본예측 | project/outputs/prospective_atm_selected_12_combined/test/ | 주 평가 166원점의 기본예측; model_sources에 모형별 원 출처 기록 |
| 원 계층 보정예측·행렬 | project/outputs/atm_structure_events_selected_12_v2/ | 네 계층의 주 평가 WAPE와 계층 효과 |
| checkpoint 재추론·seed 복원·검산 | project/outputs/atm_feedback3_accuracy_review_20261116/ | seed 변동·복원 차이·정확성 진단. 원 ensemble의 대체로 혼용하지 않음 |
| same-seed CPU 재학습 | 위 폴더의 rerun/ | Linear·DLinear·OLinear 재학습 확인. 원 GPU 실행과 별도 |
| 초기 두 모형 후속 예측 | project/outputs/atm_additional_period_2026AprSep_DO_v1/ | 초기 DLinear·OLinear 후속 평가의 원 출처 |
| 동일 11모형 확장 저장예측 | project/outputs/atm_full_period_all11_2026Sep_v1/ | 현재 후속 평가 22원점; Base·Minimal·+State·+Region·Full. 파일에는 원166+boundary4+후속22가 함께 있어 날짜 마스크 필수 |
| bootstrap·무작위 구성 | project/outputs/atm_pipeline_handoff/ 및 project/outputs/atm_feedback3_accuracy_review_20261116/ | 주 평가의 불확실성·구성 비교. 후속 새 검정 결과와 구분 |

파일별 상세 경로는 RESULT_FILES.csv, 현재 원고 파일은 PAPER_ASSETS.csv. 일부 과거 CSV의 양수=개선 부호와 현재 원고의 음수=오차감소 부호를 해당 정의에 따라 구분한다.
