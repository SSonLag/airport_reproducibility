# 공항 용량 관련 지연일 포착 실험

## 결론

사전에 동일하게 정한 검토 비율에서 공항별 과거 지연 기록만 사용한 기준선이, 운항량 예측 비율만으로 순위를 정한 비교군보다 좋은 결과를 보였다. 계층 추가에 따른 작은 개선은 일부 모델에서 관찰됐지만, 그것만으로 공항 검토 우선순위에서 운영상 우위가 검증되지는 않았다.

|기간|검토 상위 10% 지표|2022 기록일 기준선|운항량 예측 최고값(사후 기술통계)|
|---|---|---:|---:|
|2023-25|지연일|51.86%|14.65% (dlinear +State)|
|2023-25|지연 분량|64.23%|20.08% (sarima_auto_weekly Full)|
|2026 Jan-Sep|지연일|41.76%|15.93% (sarima_auto_weekly +State)|
|2026 Jan-Sep|지연 분량|55.33%|24.52% (sarima_auto_weekly Full)|

위 10%는 비교용 곡선의 한 지점이며 실제 검토 인력 한도가 아니다. 실험에서 방법 최적값을 운용 정책으로 선택하지 않았다.

## 범위 및 주의사항

- 21번 원고와 같은 153개 및 35개 주간 발행 시점, 4개 연말 교차 창 제외. 기존 저장 예측 11개 모델의 Base와 네 MinT-S 계층 구성. 재학습 없음.
- 2023–2026년 9월의 71개 공항 모두 매칭, 해당 평가 기간 C/G 결측·공항-일 중복 없음. 2022년 전체 지연 필드가 비어 있는 행은 미확인으로 보존. 2022 기준선의 점수는 달력 슬롯당 **확인된 양성 기록 빈도**이며, 실제 지연 발생률 추정치가 아니다. 2023년 이후 완전 기록만 60일 시차로 사용한 보조 기준선도 별도 제공.
- FLT_TOT_1(도착+출발) 예측값을 2016–2021년 공항별·요일별 90분위수로 나눈 운항량 순위. 공표 용량·시간대별 도착은 포함하지 않았다. C/G 실제 지연일 선별의 후향 분석이며, 04–22 UTC NOP 용량률·시간대별 혼잡·방지 가능한 지연·인과효과를 검증하지 않는다.
- 28일 전체 곡선에는 발행일별 반복 판단이 들어간다. 7일 시차 밴드 각각은 대상 공항–일을 발행 기회별로 분리한다. 같은 origin을 묶어 8-origin 순환 블록 2,500회 재표집; 구간은 탐색적 pointwise이며 다중비교 보정하지 않았다.
- 과거 지연 위험 동률에서만 예측을 반영한 추가 분석의 최대 개선은 하위 0–20% 평균 포착률 +0.03%p 미만. 별도 결합모형이나 순위를 일부러 뒤바꾸는 정책은 검증하지 않았다.
- 2022년 기록 및 발행시점 자료의 이후 수정 이력은 독립 검증되지 않았다. 원고·기존 산출물은 변경하지 않았다.

## 결과 파일

- benchmark_comparison.pdf/png: 기준선과 대표 모형 비교. capture_*: 두 평가 구간과 네 시차 구간별 그래프.
- capture_curves.csv: 0–100% 전체 곡선, 11개 모형. headline_5_10_20.csv: 비교용 운영점 표.
- partial_area_paired_bootstrap.csv: 하위 0–20% 평균 포착률과 Minimal 대비 쌍체 차이 및 구간.
- documented_history_sensitivity.csv: 결측 없는 이전 지연 기록만 사용한 60일 지연 기준선.
- historical_tiebreak_exploratory.csv: 과거 지연 점수 우선, 동률에서만 예측 점수 사용. 1차 결과 확인 후 추가한 탐색적 분석.
- list_changes_at_5pct.csv: 5% 검토 때 Minimal 대비 목록 교체 건수.
- data_audit.csv, integrity_verification.json, forecast_input_hashes.json, inputs/sources.json: 자료·무결성 검증. 입력 압축은 로컬 inputs에 보관.
- run_capture.py, protocol.json: 기존 프로젝트 경로에 의존하는 재현 코드와 절차.

[EUROCONTROL 변수 문서](https://ansperformance.eu/reference/dataset/airport-arrival-atfm-delay/) · [공개 CSV](https://ansperformance.eu/csv/#legacy-csvs)
