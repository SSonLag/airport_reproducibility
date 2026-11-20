# 논문 점검 및 편집 최종 확인

2026-11-16. 대상: `project/docs/paper_ATM_eng/elsarticle-template-harv.tex`.

## 현재 판정

원고의 중심 주장·재학습 검증·산출물 배치를 반영했고 정적 점검을 통과했다. 현재 원고는 **표 36개·그림 12개**다. 본문은 표3개·그림7개, 부록은 표33개·그림5개이며 새 Table C.10은 세 모형의 최종 적합 재학습 비교이고 Table I.1은 두 모형의 2026년 4–9월 고정 모델 평가다.

실제 PDF를 컴파일해 확인한 제출 완료 판정은 아니다. 계정·접근 주소·저자 정보·PDF 확인은 MANUAL_ACTIONS.md에 분리했다.

## 1. 주장과 전체 흐름 — 점검 완료

- [x] 3.2에서 긴 일별 시계열과 다년 평가기간의 역할을 설명하고, 3.3에서 모형별 입력 이력 표현으로 연결한다. 364일 입력·28일 예측·여러 해에 걸친 rolling 평가를 구분한다.

- [x] 초록·서론 기여점·Discussion·결론의 중심은 모형·집계 구성·보정 추정·평가 수준에 따른 중간계층 가치다.
- [x] 주 설정의 Total 개선을 그 조건에서의 주요 결과로 제시한다.
- [x] Linear의 설정 반전 및 블록 길이 민감성을 반영한다.
- [x] 실제 지리의 평균 우위와 무작위 분포상 위치를 구분한다.
- [x] Total 수요 규모와 Airport 분포를 함께 평가하는 활용으로 연결한다.
- [x] 지리 집계와 ATFM 네트워크의 차이, 중간 예측과 가중치 효과 미분리를 Limitations에 명시한다.
- [x] 실제 지연·수용량·비용 개선 또는 유럽 전체 운항량을 검증한 것으로 서술하지 않는다.
- [x] 후속 기간 평가는 실제 검증된 두 모형·22원점 범위로 기술한다. 최적 설정 선택·원인 분리·추가 유의성 검정 등 미수행 분석을 완료된 것으로 서술하지 않는다.

## 2. 수치와 재학습 — 점검 완료

- [x] 변화량은 확장 구조 − 기준 구조, 단위 pp, 음수는 오차 감소다.
- [x] WAPE %, 변화량 pp, 예측·오차 movements를 구분한다.
- [x] 수준별 개별 구간과 A의 11모형 동시구간을 구분한다.
- [x] 본문 Figure의 100,000회 동시구간과 부록의 4,000회 기준 결과를 구분한다.
- [x] Linear의 13원점 구간은 증가 반복수·세 RNG seed에서 0을 포함한다.
- [x] XGBoost State 15/30과 Region 30/30의 의미를 평균 차이와 함께 제시한다.
- [x] checkpoint 재추론과 같은 seed로 처음부터 다시 적합한 CPU 실행을 구분한다.
- [x] 새 Table C.10의 Base WAPE·Airport/Total 변화·A는 검증된 CSV에서 생성했다. 별도 생성 결과와 원고 TeX가 일치한다.
- [x] Table I.1은 독립 검산이 통과한 저장 예측을 사용한다. 원 산출물의 2−k 부호를 원고의 k−2 부호로 바꾸고, 두 모형·22원점의 범위를 명시한다.
- [x] 원래 seed 요약과 새 재학습 ensemble 결과를 구분한다. 기존 본문 성능은 원 실험 기준을 유지한다.
- [x] Linear의 원래 48원점 진단과 330원점 민감도 범위를 구분한다. 338개 전체 일별 저장 자료와 혼용하지 않는다.
- [x] 신뢰구간 입력·draw·재표집 인덱스 및 재학습 checkpoint·seed별 calibration/test 예측을 보존한다.

## 3. 산출물·참조·문체 — 점검 완료

- [x] 본문 계층 구성은 Airport–State–Total 등의 수준 이름으로 표기하고 화살표를 제거했다. 수식의 평가 수준 인덱스는 유지한다.

- [x] 모든 활성 표·그림에 앞선 본문 소개가 있다. 연속 표의 범위 참조를 포함한다.
- [x] Methods→Results→Discussion의 산출물 역할과 순서가 연결된다.
- [x] 본문은 기본예측→최소 보정→중간계층→추정 설정→지리 구성→공항 분포 순서다.
- [x] temporal_design.png도 실제 활성 연결에 포함해 그림 번호를 집계했다.
- [x] 부록은 A.1, B.1 등의 표·그림 번호를 사용하고 기존 C.1–C.9를 유지하며 C.10과 I.1을 추가했다.
- [x] label/ref/input/includegraphics 경로·TeX 환경·중괄호·인용 키를 점검했다.
- [x] 다른 작업의 표 자릿수 통일을 보존했다. 변경된 표시값은 이전 값과 반올림 일치성을 대조하고 최신 산출물 manifest를 검증한다.
- [x] 인용은 citep, 기여점은 itemize를 유지한다.
- [x] Seasonal naive, ETS, SARIMA, Ridge, Lasso, XGBoost, LSTM, Linear, NLinear, DLinear, OLinear, TimeMixer 순서를 모형 나열과 표에서 유지한다.
- [x] pooled WAPE·Sample total·citet·이전 부호 설명·중복 문장을 검색했다.
- [x] 재추론 표의 불필요한 방어 문장을 정리했다. 수치 차이의 단일 원인은 임의로 확정하지 않는다.
- [x] EUROCONTROL Network operations planning 원문에 페이지 발행일이 없어 n.d.를 명시했다. 다른 deliverable의 날짜를 해당 페이지 발행일로 가져오지 않았다. [공식 페이지](https://www.eurocontrol.int/network-operations-planning).

## 4. 재현 자료 — 점검 완료

- [x] `review/`에 코드·원자료 패널·모델 의존성·예측·행렬·매핑·bootstrap·checkpoint 실파일을 모았다.
- [x] 원 실험·checkpoint 재추론·CPU 재학습 기록을 구분한다.
- [x] 경로·SHA256 manifest, 환경 명세, 실행 명령과 표/그림 연결 목록을 제공한다.
- [x] 원 작업 폴더 외부를 현재 디렉터리로 두고 자료·모델 로드와 저장 예측 수치 검산을 확인했다.
- [x] Appendix H에 자료 구성·실행 방식·보존 기록을 반영했다.
- [ ] 공개/심사용 접근 URL 또는 DOI를 확정한 뒤 원고에 기입한다. MANUAL_ACTIONS.md 참조.

## 5. PDF에서 확인할 항목 — 컴파일 후 작성

| 확인 | 완료 기준 | 결과/페이지 |
|---|---|---|
| 표·그림 위치 | 첫 소개 가까이에 위치하며 다음 절로 밀리지 않음 | 미확인 |
| Table C.10 및 I.1 | 각 표의 수치·단위·소수점이 읽히고 표가 본문 폭 안에 들어감 | 미확인 |
| Table F.1 및 F.2–F.4 | 표·주석이 페이지 번호와 겹치지 않음 | 미확인 |
| Figure 3 | 수준별 개별 구간과 A 동시구간, 0 기준선과 모델명이 읽힘 | 미확인 |
| Figure 4 | 모형별 축 범위와 네 보정 설정이 읽힘 | 미확인 |
| Figures 5–7 | 무작위 점·실제 별표·기준선, 직접/합산 예측, Q1–Q3와 개선 비율이 읽힘 | 미확인 |
| 시간 설계 | 364일 입력·28일 출력·7일 이동 그림이 잘리거나 순서가 바뀌지 않음 | 미확인 |
| 수식 | (17)을 포함한 긴 식이 여백을 넘지 않고 식 번호와 겹치지 않음 | 미확인 |
| 부록 번호 | Appendix 중복 표기가 없고 C.10까지 순서가 맞음 | 미확인 |
| 인용·참조 | ?? 및 undefined citation/ref가 없고 n.d. 인용이 정상 출력됨 | 미확인 |
| 최종 경고 | 관련 overfull box·누락 파일·float too large 경고를 해결함 | 미확인 |

## 근거 파일

- [최종 정적 검사](project/outputs/atm_feedback3_final_revision_20261116/verification.json)
- [이번 Overleaf 변경 파일](project/outputs/atm_feedback3_final_revision_20261116/changed_files.md)
- [정확성 검증](project/outputs/atm_feedback3_accuracy_review_20261116/accuracy_report.md)
- [산출물 배치·번호](ARTIFACT_PLACEMENT.md)
- [재현 실행](REPRODUCE.md)
