# 피드백2 후속 실험 실행 안내

> **2026-11-12 상태 갱신:** 저장 결과 분석·동시구간·dense 보정 민감도·5모형×30회 무작위 계층 결과와 독립 검산 기록을 확인했다. 최신 논문 연결 제안은 [완료 결과 통합 제안](feedback2_results_integration_proposal_20261112.md)을 따른다. E8 추가 기간·운영 평가는 조건부로 남아 있다. 아래의 계획·미실행 설명은 문서 최초 작성 시점의 기록이다.


기준: `feedback2_original_work_plan_20261111.md`. 실행 코드 생성일: 2026-11-11.
실제 연구 실험은 실행하지 않았다. 아래 명령은 사용자가 터미널에서 실행한다.
원고·기존 예측·기존 지표를 수정하지 않는다. 결과는 `outputs/atm_feedback2_20261111/`에 저장한다.

## 1. 저장 결과 분석: 먼저 실행

```bash
cd ~/research/airport
bash scripts/run_atm_feedback2_saved.sh
```

순서: 자료 목록 → E1·E6·E7 → E2 → E5 → 결과 목록과 수치 요약.
새 예측모형 학습은 없다. 원자료는 기존 raw loader를 사용하여 읽고 기존 프로토콜의 패널 해시와 대조한다.

| 단계 | 대응 | 주요 산출물 |
|---|---|---|
| inventory | 0단계·E8 자료 조건 확인 | inventory.csv, conditional_E8.json |
| postprocess | E1 상쇄·편향·규모, E6 τ, E7 음수 | cancellation.csv, target_error_balance.csv, airport_bias.csv, volume_groups.csv, airport_threshold_sensitivity.csv, negative_diagnostics.csv, negative_nodes.csv, cancellation.png |
| cases | E2 XGBoost 중심, ETS·LSTM 보조 | calibration_error_relations.csv, test_adjustments.csv |
| inference | E5 11개 A | A_simultaneous_intervals.csv, method.json |
| report | 완료 상태·CSV 수치 취합 | 루트 README.md |

공항 규모는 **2016–2021 일평균 운항량** 순위의 동일 공항 수 3그룹으로 고정한다. 동률은 원래 공항 순서로 구분한다.
대표 사례는 Test 원점 배열의 시간상 25%·50%·75% 위치에서 **h=1**을 사용한다. 좋은 결과의 날짜를 골라 넣지 않는다.
`target_error_balance.csv`는 원점·시차 단위여서 같은 목표일이 여러 번 나온다. 서로 다른 예측 시점의 결과이며 독립 표본 수로 해석하지 않는다.
`origin_cancellation.csv`는 각 원점의 28시차를 합친 상쇄량이다. `C`는 정합 예측의 공항 WAPE−총계 WAPE이며 `A=C4−C2`를 검산한다.
`airport_bias.csv`에 공항별 편향·정확도·평균 보정량을 보존한다. 규모별 표는 설명용이며 규모에 대한 인과효과 검정이 아니다.
음수 진단은 Base·BU·OLS·WLS·MinT-S의 구조별·수준별 비율과 크기·오차 기여를 보고하고, 음수가 발생한 노드도 별도 저장한다. clipping은 수행하지 않는다.

### E5의 고정 통계 절차

11개 모형의 A를 하나의 검정군으로 둔다. 공통 원점에 동일한 circular block bootstrap을 적용한다.
블록 8·반복 4,000회·seed 20261111을 주 설정으로 사용하며 블록 4·13은 별도 민감도다.
중심화한 bootstrap 오차의 **11개 A 중 최대 절댓값**의 95% 분위수로 동시 구간을 구성한다. 비학생화된 근사 bootstrap 구간이다.
세 블록 길이 전체를 포괄하는 동시 보장이나 Holm 보정 p값을 주장하지 않는다. 보정행렬은 재추정하지 않는다.

## 2. E3: 기존 48개 원점의 h=1 대 시차 구간

```bash
bash scripts/run_atm_feedback2.sh --stage sensitivity
```

ETS·XGBoost·Linear × 4구조. 학습 없이 저장 calibration 예측으로 행렬을 재추정한다.
기존 h=1 결과를 저장된 MinT-S 결과와 재현 대조한다.
구간별 행렬은 1–7·8–14·15–21·22–28일 각각의 오차를 **원점×시차 행으로 합쳐** 추정한다.
48개 원점 조건은 구간별 336행이나, 이를 336개 독립 원점이라고 해석하지 않는다.
Test에서는 구간에 해당하는 행렬을 적용하고 전체 28일 결과와 각 구간 결과를 모두 남긴다.

## 3. E3: 일별 calibration 원점을 포함한 2×2 전체 비교

이 명령은 2번 대신 사용할 수 있다. 두 명령의 sensitivity 완료 기록은 설정이 다르므로 **다른 출력 경로**를 쓴다.

```bash
bash scripts/run_atm_feedback2.sh --stage sensitivity --dense --allow-refit --device cuda \
  --output outputs/atm_feedback2_dense_20261111
```

기존 주별 원점과 **최초·최후 원점이 같은** 일별 원점을 사용한다. 전체 28일 목표가 2022년에 있는 범위다.
추가 예측은 기존 2021-12-31 체크포인트가 있으면 재사용한다. 없으면 **대표 3개 모형의 해당 수준만 동일 설정으로 다시 학습**한다.
OOF·2021 선택 탐색·전체 11개 모형 실험을 반복하지 않는다. 선택된 후보와 seed 2021·2022·2023 등 원래 설정을 사용한다.
신규 학습도 2021년 말까지만 사용한다. ETS는 이후 관측으로 상태만 갱신한다.
저장 원점의 기존 예측을 바꾸지 않고 추가 조건을 별도로 평가하므로, 재학습 수치의 미세한 차이도 원점 수 효과에 섞일 가능성은 해석에 남겨야 한다.

산출물: `sensitivity_metrics.csv`, `hierarchy_gains.csv`, `A_sensitivity.csv`, `estimation_audit.csv`, 조건별 P·W NPZ.
감사표에는 원점 수·오차 행 수·시차 수·shrinkage·조건수·분산 하한·정합 보존 오차가 들어간다.

## 4. E4: 무작위 계층 소규모 실행

```bash
bash scripts/run_atm_feedback2.sh --stage random --repetitions 1 --seed 20261111 \
  --allow-refit --device cuda --output outputs/atm_feedback2_random_pilot_20261111
```

ETS·XGBoost·LSTM·Linear·NLinear의 새 State·Region 시계열만 학습한다. Airport·표본 총계의 기본예측은 고정한다.
한 번의 재배치를 다섯 모형과 3-State·3-Region·4구조에서 공통 사용한다.
State의 공항 수·Region의 공항 수·State–Region 중첩 관계를 보존하는 공항 열 순열을 쓴다.
2계층 예측은 변경되지 않으며 MinT-S 계산을 다시 수행하여 기준값을 함께 남긴다.

1회 실행은 비용 확인용이다. 완료 기록의 `elapsed_seconds`를 확인한 뒤 본 실행 횟수를 **실행 전에** 정한다.
예를 들어 10회를 선택하면 아래와 같다. **10회는 문서 요구나 통계적으로 충분한 횟수라는 뜻이 아니다.**

```bash
bash scripts/run_atm_feedback2.sh --stage random --repetitions 10 --seed 20261111 \
  --allow-refit --device cuda --output outputs/atm_feedback2_random_R10_20261111
```

seed는 기본 seed+반복 번호다. 출력 경로와 반복 수가 고정되어 재실행 시 같은 배치의 완료 예측을 재사용한다.
배치별 국가/지역 노드 이름은 원래 이름을 빌린 **그룹 슬롯**이며 실제 지리적 소속을 뜻하지 않는다.
`mapping_*.json`, `group_properties_*.csv`, `random_metrics.csv`, `random_audit.csv`, `actual_hierarchy_reference.csv`, `actual_vs_random.csv`를 남긴다.
무작위 WAPE 분포와 실제 WAPE의 위치·반복 표준편차를 제공한다. `fraction_random_wape_le_actual`은 기술적 비율이며 보정된 유의확률이 아니다.
1회 실행에서는 분산을 추정할 수 없으므로 표의 SD=0을 반복 안정성의 증거로 사용하지 않는다.

## 5. 결과 취합

각 출력 디렉터리마다 실행한다.

```bash
bash scripts/run_atm_feedback2.sh --stage report
bash scripts/run_atm_feedback2.sh --stage report --output outputs/atm_feedback2_dense_20261111
bash scripts/run_atm_feedback2.sh --stage report --output outputs/atm_feedback2_random_R10_20261111
```

README는 수행 상태와 주요 CSV 수치를 취합한다. 논문의 결론을 자동 작성하거나 수치를 TeX에 넣지는 않는다.
무작위 비교의 분포를 안정적으로 해석할 수 있는지와 추가 반복 필요성은 결과 확인 후 판단한다.

## 재실행·저장 정책

- 단계별 `completion.json`이 있으면 설정·스크립트·입력 해시를 확인하고 skip한다.
- 중간 실패 시 같은 명령을 다시 실행한다. 추가 예측 캐시는 재사용하며, 아직 완성되지 않은 분석 표는 다시 계산한다.
- 완료 단계의 설정을 바꾸려면 새 `--output`을 쓴다. 다른 단계는 같은 기본 출력 폴더 안에 함께 저장할 수 있다.
- 일별 추가 예측과 무작위 예측은 `cache/`에 보존한다. XGBoost·Linear의 seed별 예측·지표도 보존한다.
- 큰 `.joblib`·`.pt`는 예측 저장 후 신규 `weights/`에서 정리한다. 기존 체크포인트는 수정하거나 삭제하지 않는다.
- 한 출력 경로의 동시 실행은 잠금으로 막는다. 원본 실험이 완료되어 입력이 변경되지 않는 상태에서 실행한다.
- `--data-panel /경로/panel.npz`로 원자료 패널을 직접 지정할 수 있다. 모델 소스가 필요한 추가 학습에는 기존 legacy repository도 필요하다.
- `--dry-run`은 설정 출력만 수행한다. 입력 전체 검증이나 계산 성공을 보장하는 기능은 아니다.

## E8은 자동 실행하지 않음

추가 기간은 자료 확보·기존 성능 열람 이력의 확인이 선행되어야 하므로, 임의로 2026년 4월 이후 실험을 생성하지 않는다.
운영 시나리오도 피크 정의·비용비율이 확정되지 않아 자동 추가하지 않는다. `inventory/conditional_E8.json`에 조건부 상태를 기록한다.

## 2026-11-11: 무작위 계층 5개 모형·30회 실행

무작위 계층 대상에 LSTM·NLinear를 추가했다. E3 보정 민감도의 대표 3개 모형은 유지한다.
기존 3개 모형의 완료 기록과 구분하기 위해 새 출력 경로를 사용한다.

```bash
bash scripts/run_atm_feedback2.sh --stage random --repetitions 30 --seed 20261111 \
  --allow-refit --device cuda --output outputs/atm_feedback2_random_5models_R30_20261111
```

터미널에는 반복 시작·종료, 모형 번호(1/5–5/5), State/Region 단계,
캐시 재사용 여부, 모형·반복 소요시간, 누적시간과 예상 잔여시간(ETA)을 즉시 출력한다.
신경망 학습 중에는 기존 epoch 출력도 유지한다. ETA는 현재 실행에서 완료된 반복의 평균 시간에 기반한다.
캐시가 재사용된 반복이 섞이면 전체 신규 실행의 시간 예측으로는 부정확할 수 있다.
기존 3개 모형의 1회 173.7초 기록을 5개 모형의 소요시간으로 사용하지 않는다.

```bash
bash scripts/run_atm_feedback2.sh --stage report \
  --output outputs/atm_feedback2_random_5models_R30_20261111
```

## 2026-11-12: 나머지 6개 모형의 무작위 계층 실험

`--random-models remaining`으로 SARIMA·Ridge·Lasso·DLinear·OLinear·TimeMixer만 실행한다.
원래 기본값(ETS·XGBoost·LSTM·Linear·NLinear)은 유지했다.
`--random-models all`은 11개 전체, 명시적 모형 이름 목록은 지정 모형만 실행한다.

```bash
cd ~/research/airport
bash scripts/run_atm_feedback2.sh --stage random --random-models remaining \
  --repetitions 30 --seed 20261111 --allow-refit --device cuda \
  --output outputs/atm_feedback2_random_remaining6_R30_20261112
```

동일 seed와 반복 번호를 사용하므로 앞선 5개 모형과 동일한 30개 공항 재배치를 비교한다.
기존 5개 모형 결과는 별도 폴더에 유지하며 이 명령에서 재학습하지 않는다.
Airport·표본 총계의 기본예측은 그대로 사용하고 State·Region만 새로 생성한다.
SARIMA·Ridge·Lasso는 CPU, DLinear·OLinear·TimeMixer는 CUDA를 사용한다.
SARIMA는 통계모형 단일 예측으로 처리하며 seed별 파일을 요구하지 않는다.
나머지 5개는 기존 seed별 예측·지표 저장 정책을 유지한다.
모형 파일은 추가 예측을 저장한 뒤 정리하며, 반복/모형/수준/경과시간/ETA를 터미널에 표시한다.
기존 5개 모형의 30회 실행시간을 이번 6개 모형의 시간으로 추정하지 않는다. 특히 SARIMA·OLinear·TimeMixer 비용이 다르다.
중단 시 동일 명령으로 완성된 예측 캐시를 재사용한다. 기존 완료 폴더에는 변경된 실행파일을 덮어 실행하지 않는다.

결과 요약:

```bash
bash scripts/run_atm_feedback2.sh --stage report \
  --output outputs/atm_feedback2_random_remaining6_R30_20261112
```

특정 모형만 별도 실행하려면 새 출력 경로와 함께, 예를 들어 `--random-models sarima_auto_weekly`를 지정한다.

## 중단한 6개 모형 실행을 SARIMA와 나머지 5개로 분리 재개

원래 출력 경로를 `--random-cache-from`으로 지정하면 완료 예측 및 미완료 가중치를 원래 캐시에서 그대로 재사용한다.
파일을 복사하지 않는다. 새 예측도 공유 캐시에 저장하며 예측 저장 후 해당 가중치를 정리한다.
새 결과 표·프로토콜은 별도 `--output` 아래 작성한다. 두 경로 모두 잠금으로 보호하므로 원래 명령과 동시에 실행하지 않는다.
반복 번호가 1/30부터 표시되더라도 이미 완료한 수준은 `REUSE CACHE`로 넘어간다.
모형 목록·seed·반복 수·자료 경로의 호환성을 검사한다.

먼저 SARIMA 외 5개:

```bash
bash scripts/run_atm_feedback2.sh --stage random \
  --random-models ridge lasso dlinear olinear timemixer \
  --repetitions 30 --seed 20261111 --allow-refit --device cuda \
  --random-cache-from outputs/atm_feedback2_random_remaining6_R30_20261112 \
  --output outputs/atm_feedback2_random_remaining5_R30_20261112
```

그다음 SARIMA만:

```bash
bash scripts/run_atm_feedback2.sh --stage random \
  --random-models sarima_auto_weekly \
  --repetitions 30 --seed 20261111 --allow-refit --device cuda \
  --random-cache-from outputs/atm_feedback2_random_remaining6_R30_20261112 \
  --output outputs/atm_feedback2_random_sarima_R30_20261112
```

두 번째 명령도 원래 캐시와 장치 설정을 일치시키기 위해 cuda를 유지하되 SARIMA 계산은 CPU다.
기존 미완료 6개 전체 폴더의 completion은 생성하지 않는다. 완료 여부는 새 두 결과 폴더에서 각각 확인한다.
