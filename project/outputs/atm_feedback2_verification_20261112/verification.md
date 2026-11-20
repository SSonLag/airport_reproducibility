# 피드백2 실험 독립 검산

상태: passed_with_findings. 검사 16817건, 불일치 0건.

추가 학습·실험 산출물 수정·원고 수정은 수행하지 않았다.
실험 실행 코드를 호출하지 않고 공분산은 모멘트식, 보정행렬은 whitening–QR로 독립 계산했다.
검사: 원자료 해시, 완료 파일 해시, 상쇄 항등식, 편향·규모·τ·음수, 집중 사례, 공동 bootstrap, 일별/주별 보정, 30개 무작위 계층·150개 조합·seed 결과.

## 주의 및 범위

저장된 예측과 보정 계산을 검증했으며, 삭제된 학습 가중치의 재학습 재현이나 추론 절차의 실제 coverage를 증명하지는 않는다.
- inventory: executed script hash differs from current runner; preserved historical snapshot, not evidence of changed numeric inputs.
- postprocess: executed script hash differs from current runner; preserved historical snapshot, not evidence of changed numeric inputs.
- cases: executed script hash differs from current runner; preserved historical snapshot, not evidence of changed numeric inputs.
- inference: executed script hash differs from current runner; preserved historical snapshot, not evidence of changed numeric inputs.
- sensitivity: executed script hash differs from current runner; preserved historical snapshot, not evidence of changed numeric inputs.

## 일별·주별 calibration의 공통 원점 예측 차이

- ets_ana_weekly: 최대 절대차 0 movements
- xgboost: 최대 절대차 0 movements
- linear: 최대 절대차 0.00123407851788 movements

## 확인 사항

- 2계층은 배치가 바뀌어도 동일한 예측이다. `fraction_random_wape_le_actual`의 0/1은 기계 정밀도 동률 비교에 좌우될 수 있어 2계층 행에서는 해석하지 않는다. 3-State·3-Region·4계층의 해당 비율은 독립 검산과 일치했다.
- linear: 추가 일별 calibration을 재구성한 예측과 기존 주별 예측의 공통 원점 최대차는 0.00123407851788 movements. 원점 수만의 효과라고 엄밀히 단정할 때에는 이 차이를 함께 명시한다.
