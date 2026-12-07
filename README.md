# Airport hierarchy study — reproducibility package

재현 저장소에는 현재 원고의 보충자료와 이전 평가의 보존 기록이 함께 들어 있습니다.

## 먼저 확인할 문서

- REPRODUCE.md: 설치·검산·통계 재계산·재학습 명령
- PREDICTION_SOURCES.md: 원 ensemble, 재추론, CPU 재학습, 후속 예측 구분
- CONFIGURATION_HISTORY.md: 확인 가능한 설정·평가 이력
- PAPER_ASSETS.md / PAPER_ASSETS.csv: 현재 main의 표·그림 연결
- GITHUB_SYNC.md: 저장소 생성 후 동기화 절차
- MANUAL_ACTIONS.md: 남은 수동 작업
- MANIFEST.json / PACKAGE_VERIFICATION.json: 파일별 SHA256·패키지 검사

## 평가 범위

현재 주 평가는 2023–2025년 153개 원점, 후속 평가는 2026년 1–9월 35개 원점입니다. 28일 대상창이 연말 경계를 넘는 네 원점을 제외합니다. 최신 원고는 `supplementary_results_20261207/manuscript/`에 있습니다.

현재 원고는 project/docs/paper_ATM_eng/에 있습니다. main은 elsarticle-template-harv.tex입니다. 구성 명칭은 Minimal / +State / +Region / Full이며 변화량 음수는 오차 감소입니다.

## 구성

project/src·scripts·vendor: 코드. project/data: 검증 입력 패널. project/outputs: 저장 예측·행렬·통계·검증. environment: 환경. tools: 이식 가능한 검산. work: 재실행 출력(Git 제외). history: 이전 스냅샷의 점검·편집 기록이며 현재 상태와 구분합니다.

검증은 저장 예측과 패키지 무결성을 대상으로 합니다. 이번 정리에서 새 학습·새 통계 추정·원고 컴파일을 수행하지 않습니다. 공개 접근과 데이터 배포 조건은 저장소 생성 전에 저자가 확정합니다.

## Manuscript supplement (2026-11-30)

See [the current manuscript supplement](supplementary_results_20261130/README.md) for the 153/35-origin evaluation records, the 30 random mappings, model configuration sources, and the seed reconstruction audit. These records accompany the revised reporting periods.

## Manuscript and additional analyses (2026-12-07)

See the [current manuscript and additional analyses](supplementary_results_20261207/README.md) for the LSTM diagnostics, weekly volume and airport shares, planning scenarios, and retrospective ATFM/NOP comparisons.
