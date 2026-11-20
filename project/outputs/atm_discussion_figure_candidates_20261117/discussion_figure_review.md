# Discussion 해석 그림 검토

작성일: 2026-11-17. 현재 원고의166원점 주 평가와 같은 결과를 사용했다. 별도192원점 실험을 섞지 않았으며, 주 평가를 교체할 때 후보 그림의 수치·사례 해석도 함께 다시 확인한다.

## 적용한 수정

F05의 Airport·Total을 네 설정별로 정확히 같은 높이에 표시했다. Airport는 빈 원, Total은 채운 마름모다. 위치 이동과 설정 사이 연결선은 사용하지 않는다. 수치 및 평가 범위는 유지했다.

## 제안별 판단

| 제안 | 판단 | 이유·배치 |
|---|---|---|
| ① 구성별 점 그림 | 우선 추천 | 구성에 따른 비단조성과 수준별 차이를 직접 보여준다. 4.3에 배치하고 5.1에서 참조할 수 있다. 범주 사이에 연결선을 넣지 않았다. |
| ③ 전체 Airport WAPE–개선 범위 | 기존 공항 분포 그림의 교체 후보 | C02는 4계층의 공항별 분포와 전체 오차·개선 비율을 연결한다. 세 구성의 상세 수치는 부록 Table 4에 유지한다. LSTM으로 인해 다른 모형의 점이 모여 보이므로 현재 그림보다 설명력이 좋은지 신중히 판단해야 한다. |
| ② 오차 변화 분해 | 보조 설명 후보 | 항등식을 직관적으로 보여준다. 현재 F01의 통계 구간 패널에 추가하면 과밀해지므로 별도 후보로 준비했다. 본문 채택 우선순위는 낮다. |
| 5.1 종합 개념도 | 추가 보류 | 계층도·구성별 점 그림·수준별 결과와 겹친다. 수요 규모와 공간 분포의 관계는 Discussion 문장으로 연결하는 편이 간결하다. |
| 5.2 조건–평가–선택 도식 | 추가 보류 | 민감도·무작위 구성·공항 분포 그림이 조건별 차이를 직접 제시한다. 예측 집합을 선택하는 정책의 효과는 별도 검증이 필요하다. |

## 후보 그림

### C01_composition_changes

[PNG](png/C01_composition_changes.png) · [PDF](pdf/C01_composition_changes.pdf) · [CSV](data/C01_composition_changes.csv)

Hierarchy-composition changes under the primary setting (166 origins). Points use nominal structure categories; no connecting lines or coordinate offsets are applied.

### C02_airport_distribution_alternative

[PNG](png/C02_airport_distribution_alternative.png) · [PDF](pdf/C02_airport_distribution_alternative.pdf) · [CSV](data/C02_airport_distribution_alternative.csv)

Two-to-four-level airport effects (166 origins). Q1–Q3 describes the 71-airport distribution; coverage counts negative airport-specific changes. The right panel relates movement-weighted accuracy to equally weighted airport coverage.

### C03_error_change_accounting

[PNG](png/C03_error_change_accounting.png) · [PDF](pdf/C03_error_change_accounting.pdf) · [CSV](data/C03_error_change_accounting.csv)

Accounting identity for two-to-four-level error changes (166 origins): Total change = Airport change + A. Components summarize accuracy changes; the diagram does not identify separate causal mechanisms.

## 근거와 범위

- 세 후보는 현재 원고와 같은 166개 예측 원점 결과를 사용했다. 192개 원점의 새 평가로 교체할 때 수치와 사례 해석도 함께 갱신해야 한다.
- XGBoost는 State 추가가 두 수준에서 가장 좋고, Region 추가는 두 수준에서 악화한다. NLinear의 전체 계층은 두 수준 모두 악화한다. DLinear의 최선 구성은 Airport에서 Region, Total에서 State다.
- 모든 변화량은 확장 계층 WAPE − 2계층 WAPE이며 단위는 %p다. 음수가 개선이다.
- C02의 50% 선은 절반의 공항이라는 기술적 기준이다. 통계적 유의성이나 검증된 운영 선택 기준으로 사용하지 않는다. 공항별 개선은 변화량 < −1e−8 %p로 집계하여 기존 자료의 수치 허용 범위와 맞췄다.
- C03의 A = ΔTotal − ΔAirport다. 그림은 오차 변화의 회계적 관계를 표시하며, 중간계층 효과의 원인 분리 실험은 추가하지 않았다.
- 사분위 범위와 개선 비율에 새로운 신뢰구간을 추가하지 않았다.
- TR:C 공식 저자 가이드는 접근 시 403 응답으로 확인하지 못했다. 이번 표현을 저널이 지정한 형식으로 주장하지 않으며, 좌표의 의미와 자료의 설명력을 기준으로 판단했다.
- 새 후보는 원고에 삽입하지 않았다. 원고에 반영한 내용은 F05의 위치·마커·캡션 수정이다. 전체 논문 컴파일과 새 실험은 수행하지 않았다.
