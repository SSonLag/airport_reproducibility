# Overleaf 반영 파일 및 수정 내역

기준 경로: `docs/paper_ATM_eng/`. Main document 변경 없음. 컴파일하지 않음.

| 변경 파일 | 변경·추가 | 삭제·대체 |
|---|---|---|
| `sections/03_experimental_design/31_hierarchical_forecasts.tex` | 기존 그림 소개에 금요일 고점·토요일 저점, 여름 고점·겨울 저점 설명 추가. 3.2·3.6 설정으로 연결 | 기존 그림과 캡션 유지. 현재 파일의 주석 예시는 이미 실제 문단·그림으로 반영돼 있어 중복 삽입하지 않음 |
| `sections/03_experimental_design/32_temporal_design.tex` | 주간 갱신 주기, 같은 원점 요일, 28일에 각 요일 4회 포함 설명 | 단순히 7일 격자를 사용한다고 적은 문장을 이유를 포함한 설명으로 대체 |
| `sections/03_experimental_design/36_sensitivity_and_random.tex` | 7일 band가 예측 주차에 대응하고 매 요일을 포함한다는 설명. 시차별 개별 추정보다 오차 행 수 확보, 주차 간 공분산 차이 허용 | 수치·실험 설정·결과 삭제 없음 |

## 그림 업로드 확인

`figures/traffic_seasonality.pdf`는 작업 시작 시 이미 연결된 파일로 이번에 변경하지 않았다. Overleaf에 아직 없다면 위 세 TeX와 함께 업로드해야 한다. 그림을 새로 생성하거나 수정하지 않았다.

## 점검

TeX 괄호, 변경 파일의 label/ref 연결, 그림 파일 존재, citep 유지 확인. 7일의 최적성이나 오차 독립성을 주장하지 않음. 실제 페이지의 표·그림 배치는 컴파일을 수행하지 않아 미확인.
