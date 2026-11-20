# Airport hierarchy study — reproducibility package

2026-11-19 정리한 GitHub 업로드용 독립 스냅샷입니다. 기존 review/는 보존했습니다. 외부 symlink 없이 실제 코드·자료·예측·현재 영문 원고를 포함합니다. GitHub 저장소는 아직 생성하지 않았습니다.

## 먼저 확인할 문서

- REPRODUCE.md: 설치·검산·통계 재계산·재학습 명령
- PREDICTION_SOURCES.md: 원 ensemble, 재추론, CPU 재학습, 후속 예측 구분
- CONFIGURATION_HISTORY.md: 확인 가능한 설정·평가 이력
- PAPER_ASSETS.md / PAPER_ASSETS.csv: 현재 main의 표·그림 연결
- GITHUB_SYNC.md: 저장소 생성 후 동기화 절차
- MANUAL_ACTIONS.md: 남은 수동 작업
- MANIFEST.json / PACKAGE_VERIFICATION.json: 파일별 SHA256·패키지 검사

## 평가 범위

주 평가: 2023–2026년 3월의 166개 원점. 후속 평가: 같은 11모형, 2026년 4–9월의 별도 22개 원점. 364일 입력, 28일 예측, 7일 간격. 기본모형·전처리·2022년 calibration 설정을 유지하고 관측 입력을 갱신합니다. 모든 issued forecast를 평가하며 대상 날짜가 중첩됩니다.

현재 원고는 project/docs/paper_ATM_eng/에 있습니다. main은 elsarticle-template-harv.tex입니다. 구성 명칭은 Minimal / +State / +Region / Full이며 변화량 음수는 오차 감소입니다.

## 구성

project/src·scripts·vendor: 코드. project/data: 검증 입력 패널. project/outputs: 저장 예측·행렬·통계·검증. environment: 환경. tools: 이식 가능한 검산. work: 재실행 출력(Git 제외). history: 이전 스냅샷의 점검·편집 기록이며 현재 상태와 구분합니다.

검증은 저장 예측과 패키지 무결성을 대상으로 합니다. 이번 정리에서 새 학습·새 통계 추정·원고 컴파일을 수행하지 않습니다. 공개 접근과 데이터 배포 조건은 저장소 생성 전에 저자가 확정합니다.
