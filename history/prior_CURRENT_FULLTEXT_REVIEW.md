# 전문 점검 — 2026-11-17

## 판단

현재 활성 원고의 초록·서론·문헌·Methods·Results·Discussion·Conclusion·Appendix A–I를 읽고 대조했다. 중심 논리인 ‘기본 설정의 Total 중심 개선, 구성에 따른 비단조적 효과, 모형·추정·지리적 구성·공항별 조건의 차이’는 일치한다. 부록 축약 이후 남은 참조·기호·표현 오류를 수정했다. 전체 컴파일을 하지 않아 실제 PDF 페이지에서의 float 배치·줄넘침은 최종 확인 범위에 포함하지 않는다. 과거 PDF (9)는 현재 수정본을 반영하지 않으므로 최신 레이아웃 검증 근거로 사용하지 않았다.

## Figure 4 연결

현재 Figure 4는 C01 구성별 변화 그림이다. 과거 Figure 4였던 추정 민감도는 Figure 5다.

- 파일: `figures/discussion/C01_composition_changes.pdf`.
- label: `fig:composition-changes`.
- Results 4.3의 Choice of intermediate levels 문단에서 먼저 참조하고 해당 문단 바로 뒤에 선언한다.
- Discussion 5.1에서 동일 label을 참조한다. 하드코딩 번호 없이 자동 참조하므로 번호 이동이 반영된다.
- 현재 PDF는 산출물 채팅에서 연결한 기존 C01과 바이트가 동일하다. 이를 임의로 제거·재생성하지 않았다.
- CSV 24개 점의 WAPE와 166원점 범위를 원 reconciliation 요약과 대조했다. Table 3의 XGBoost·NLinear·DLinear 결과와 방향이 일치한다.
- caption은 모형별 세로축 범위가 다름을 명시하며, 음수=개선·두 평가 수준·최소계층 대비 비교가 일치한다.

### 산출물 채팅에 전달할 그림 내부 보완

1. Figure 4 x축의 `2-level`, `+State`, `+Region`, `+State+Region`을 현재 표와 같은 수준 합 표기로 갱신한다. 각각 l0+lT, l0+l1+lT, l0+l2+lT, l0+l1+l2+lT다.
2. Figure 4의 XGBoost 패널에서 Region–Total 점이 범례 왼쪽 가장자리와 가깝다. 범례를 패널 밖 또는 데이터가 없는 위치로 옮기면 점이 명확해진다.
3. Figure 6 무작위 분포와 Figure 8 공항 분포의 내부 구성명도 동일 정책으로 갱신한다. Figure F.1의 내부 범례도 동일하게 확인한다.

위 항목은 그림 생성 담당 채팅의 수정 대상이다. 이번 작업에서는 그림 PDF·PNG를 편집하지 않았다.

## 본문에서 수정한 항목

- TD 식의 S2가 앞선 계층 문단 축약으로 정의되지 않던 문제: 최소 Airport–Total 합산행렬로 명시했다.
- 3.5의 ‘상세 quartile·Base 대비 coverage가 부록에 있다’는 과거 안내: 현재 F에는 count·median·IQR, 상세 quartile·Base coverage는 archive에 있다는 안내로 수정했다.
- 3.6의 대표 날짜 선택 규칙을 축약된 G에서 찾도록 하던 참조: archive로 수정했다.
- IFR·ANSP·OLS·WLS·MinT 등 주요 약어를 첫 관련 문맥에서 풀어 썼다.
- 일반 문장의 Base forecasts/models를 base로 통일하고 표의 방법명 Base는 유지했다.
- 3.2 calibration 추정 설명의 연속 반복을 축약했다.
- 3.3에서 WAPE를 원 운항량 척도로 복원한 뒤 계산한다는 표현을 명확히 했다.
- 5.2의 ‘블록 길이별 Total 변화’ 설명을 paired Total–Airport contrast의 동시구간 결과로 특정했다. 개별 수준 구간과 혼동하지 않도록 했다.
- 2.2의 graph 설명 반복과 G의 연속된 FloatBarrier를 정리했다.

## 내용 연결 검사

| 범위 | 결과 |
|---|---|
| Abstract–Introduction–Conclusion | 경험적 기여·공통 Base 고정·조건부 효과가 일치한다. Conclusion의 비단조성은 4.3·5.1의 사례로 뒷받침된다. |
| 문헌–설계 | 실제 지리적 합산과 graph 의존관계를 구분하고, 기존 최소계층·무작위 구성 연구와 설계를 연결한다. |
| 3.1–3.3 | 71개 고정 표본, 103개 전체 노드, 364일 입력·28일 예측, 166원점 주 평가와 두 모형 후속 평가가 구분된다. 다년간 평가 목적과 모형별 이력 표현이 연결된다. |
| 보정–지표 | BU/TD 보존 수준, MinT-S 공통 비교, 구조별 행렬 재추정, 음수=개선·pp 단위를 유지한다. |
| 4.3–5.1 | 두 수준 Δ와 A, DLinear 개선 및 NLinear 양 수준 악화, 비단조적 구성 효과가 일치한다. |
| 민감도·무작위 비교 | Linear reversal과 블록 경계, 실제 구조의 무작위 평균 대비 성과와 최소계층 대비 성과를 구분한다. |
| 공항별 분포 | movement-weighted WAPE와 동일 가중 coverage·분위수의 차이를 해석한다. |
| 활용 의미·한계 | 규모와 공간 분포의 공통 전망을 해석하되, 실제 ATFM·용량·경제적 편익은 후속 연결 과제로 유지한다. |
| 부록 | 축약 후 남은 표 14개·그림 1개가 본문 참조와 일치한다. 반복 검증 기록은 archive로 안내한다. |

## 표·그림 위치 검사

전체 활성 표 17개, 그림 10개다. 본문 표 3개·그림 9개, 부록 표 14개·그림 1개다. 정확한 입력 순서·번호·label·파일·배치 옵션은 `float_inventory.csv`에 기록했다.

Figure 1 계층도 → Figure 2 시간 설계 → Figure 3 변화·구간 → Figure 4 구성별 변화 → Figure 5 추정 민감도 → Figure 6 실제/무작위 → Figure 7 중간예측 품질 → Figure 8 공항 분포 → Figure 9 Discussion 오차 분해 순서다.

각 float는 대응하는 설명 가까이에 선언되어 있고, [!htbp] 또는 [htbp] 및 subsection 말미 FloatBarrier로 이탈을 제한한다. Discussion의 해석 그림에도 경계를 유지했다. 번호를 고정한 본문 표현 대신 label/ref를 사용한다.

다만 source 선언 위치와 최종 페이지 위치는 다르다. Overleaf에서 다음을 확인해야 한다.

- Table 3: 긴 수준 합 표기로 resize된 글자의 크기와 가독성.
- Table B.1: 세 panel 통합 표의 전체 높이·페이지 수용 여부.
- Table C.3: 두 수준 개별 구간 통합 표의 글자 크기.
- Figures 3·4가 4.3 설명 사이에 자연스럽게 배치되는지.
- Figure 9가 Discussion 5.1의 분해 설명 가까이 나오는지.
- 한 줄로 정리한 수식 (3)의 첫 식·(8)·(9)의 실제 줄넘침 여부.

## 검증 범위

- 활성 TeX 53개, 표 17개·그림 10개. 파일·그림 경로·label/ref·인용 키 누락 없음.
- 표 데이터 행 205개를 검증된 산출물 cell 기록과 대조했다. 통합 표는 원본 panel 행을 대조했다.
- 최신 100,000회 동시구간 endpoint 33개를 source CSV와 대조했다.
- Figure 4의 구성별 point 24개를 원 reconciliation 결과와 대조했다.
- TeX 괄호·환경·citep 규칙 검사 통과. 숫자·원 실험·통계 추정·그림을 변경하지 않았다.
- 새 학습·bootstrap·그림 생성·전체 컴파일·외부 업로드 미수행. 모든 문헌 원문 재검토와 모든 부록 수치의 원 예측 독립 재계산은 수행하지 않았다.

저자 필드와 공개 repository/release 주소 확정은 투고 전 수동 작업이다. 내용 정합성 점검과 구분한다.
