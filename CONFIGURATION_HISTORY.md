# 후속 평가 설정과 확인 가능한 이력

현재 입력은 동일 11모형의 원 주 평가 166원점과 별도 후속 22원점이다. 연결 구간의 4개 boundary origin은 확장 저장 파일에는 있으나 본문 주/후속 비교에서 제외한다.

1. 원 실험은 2021년 말 적합, 2022년 calibration, 2023–2026년 3월 평가 경계와 모형 설정을 가진다. protocol과 model_sources를 보존했다.
2. DLinear·OLinear의 2026년 4–9월 평가가 먼저 수행됐다.
3. 11모형 후속 평가가 2026-11-17 완료됐다(completion.json의 UTC 기록). 기존 설정을 유지하고 calibration 행렬을 재사용했다. XGBoost·Linear·ETS는 기록된 최종 2021 모형을 재구성한 후 원 예측 replay 검사를 거쳤으며 나머지는 보존 모형·파라미터를 재사용했다. model_preparation.json에 구분한다.
4. verify_followup_11_models.py는 원 166원점 Base 보존, 원 calibration 행렬 일치, projection replay, coherence, 별도 후속 176개 WAPE를 확인한다.

이 기록은 저장된 프로토콜과 검산으로 확인한 실행 이력이다. 연구질문에는 주 평가가 반영되었다. 후속 자료를 누구도 이전에 보지 않았다는 사실이나 결과 확인 전 모든 해석이 사전등록됐다는 사실을 증명하는 기록은 없다. 본문은 subsequent-period evaluation으로 기술한다.

관련 경로: project/outputs/atm_full_period_all11_2026Sep_v1/{protocol.json,model_preparation.json,completion.json}; project/outputs/prospective_atm_selected_12_combined/protocol.json; tools/verify_followup_11_models.py.
