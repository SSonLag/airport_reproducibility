## 현재 원고 검산

Archived protocol paths are relative to the project root where applicable. The current metrics command resolves input paths from the repository root and also supports an explicit forecast directory through `tools/current_metrics.py --forecast-root`. Historical training metadata describes the original run and may refer to intermediate inputs outside the lightweight supplement.

현재 원고는 주 평가 153개 및 후속 평가 35개 원점을 사용합니다. 심사 접근이 허용된 계정으로 저장소를 복제하고 `git lfs pull`을 실행한 뒤 환경을 설치합니다. 저장소 루트에서 다음을 순서대로 실행합니다.

```bash
python reproduce.py verify
python reproduce.py smoke
python reproduce.py metrics
```

`metrics`는 저장 예측과 투영 행렬로 두 기간의 Airport·Total MinT-S WAPE 176개를 검산합니다. 다음의 이전 평가 절차에서 기존 metrics는 `metrics-legacy`로 실행합니다. `statistics`와 기존 별도 후속 검산은 이전 평가 기록에 해당합니다. `refit`은 세 모형의 고정 설정 재적합 범위입니다. 최신 원고 전체 표·그림을 다시 생성하는 명령은 별도로 검증되지 않았습니다.

## 이전 평가의 재현 절차

# 실행 안내

아래 명령은 이 폴더를 저장소 루트로 가정합니다. `project/`는 보존된 입력이고, 새 검산·재학습 결과는 `work/`에 저장합니다.

## 1. 파일 검증

과학 패키지 설치 없이 실행할 수 있습니다.

```bash
python reproduce.py verify
```

`MANIFEST.json`의 파일별 SHA256과 실파일을 대조합니다. 원 작업자의 `/home/...` 또는 `/mnt/...` 경로가 필요하지 않습니다.

## 2. 실행 환경

`environment/python.json`과 `environment/installed-distributions.json`은 실제 검증 환경 기록입니다. `environment/requirements-core.txt`는 재현 명령에 필요한 주요 패키지의 설치 버전입니다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements-core.txt
python reproduce.py smoke
```

PyTorch 빌드 선택은 실행 장치에 맞춥니다. 정확성 검증의 재학습은 CPU에서 수행했으며 원 실험의 GPU 실행과 구분합니다. `smoke`는 자료 로드와 Linear 모델 생성까지 확인하고 학습은 수행하지 않습니다.

## 3. 저장 예측으로 핵심 수치 검산

```bash
python reproduce.py metrics-legacy
```

주 평가의 11개 모형×4개 계층 WAPE와 실제–무작위 요약을 확인합니다. 이 명령에 남아 있는 두 모형 후속 16개 검사는 초기 평가의 출처 확인용입니다. 이전 22원점 후속 평가의 176개 수치는 아래 3.1 명령으로 확인합니다. 출력은 `work/recomputed_metrics.csv`입니다. 해당 평가의 기본 실험 결과와 새 재학습 결과는 별도로 보존합니다.

## 3.1 동일 11모형 후속 기간 검산

```bash
python tools/verify_followup_11_models.py
```

별도 22원점의 Base·MinT-S 성능 176개를 저장 예측에서 검산합니다. 기존 166원점 Base의 보존, 원 주간 보정행렬 일치, projection replay·coherence도 확인합니다. 새 학습·추론·통계 추정은 하지 않습니다. 기존 metrics 명령의 두 모형 후속 16개 검사는 이전 기록으로 유지하며, 이전 원고의 11모형 후속 범위는 이 명령으로 확인합니다.

## 4. 신뢰구간 재계산

```bash
python reproduce.py statistics
```

기존 4,000회 동시구간을 재현한 뒤, 같은 중심화 비학생화 max-absolute 방식으로 100,000회×RNG seed 3개×블록 길이 3개를 계산합니다. 가족은 각 블록 길이에서 11개 A입니다. 인덱스와 bootstrap draw까지 새 `work/statistics_*/`에 저장합니다.

A는 Total 변화 − Airport 변화입니다. 수준별 개별 구간과 구분합니다. 원점 bootstrap은 고정된 예측과 보정행렬에 조건부인 추론입니다.

## 5. 복원 예측 관련 세 모형 재학습

```bash
python reproduce.py refit
```

DLinear·OLinear·Linear의 선택된 candidate를 고정하고, 원래 최종 적합일·inner validation·seed 2021/2022/2023·학습 설정으로 재학습합니다. candidate 및 OOF 탐색을 새로 수행하는 명령은 아닙니다. 입력 364일·출력 28일의 원 학습 계산을 사용합니다.

새 결과는 `work/refit_*/rerun/`에 생성합니다. checkpoint, seed별 48원점 calibration·338개 전체 일별 calibration·166원점 test 예측을 보존합니다. 원래 민감도 실험의 일별 범위는 주별 원점의 최소~최대 사이 **330개**이므로 해당 비교에는 이 부분집합을 사용합니다.

보존된 재학습 결과와 추가 분석 코드는 `project/outputs/atm_feedback3_accuracy_review_20261116/`에 있습니다. `PORTABILITY_CHANGES.json`에는 경로·출력 위치를 이식한 변경을 기록했습니다. 원 과학 계산 코드는 사본으로 함께 보존합니다.

## 6. 원고·산출물 확인

`PAPER_ASSETS.csv`는 이전 스냅샷의 input 체인을 기록합니다. 현재 원고의 목록은 `CURRENT_PAPER_ASSETS.csv`에 있습니다. `RESULT_FILES.csv`는 파일별 종류와 포함 여부를 보여줍니다. 세부 표의 셀 출처와 그림 원자료는 `project/outputs/atm_pipeline_artifacts/`의 map·data·manifest에 보존합니다.

원 실험의 protocol과 이전 검증 보고서는 당시 기록입니다. 현재 스냅샷의 경로·hash 검증은 최상위 `MANIFEST.json`을 사용합니다. 이전 원고의 후속 평가는 동일 11모형·22원점을 포함합니다. 추가 기간 예측 생성이나 운영 비용·지연 개선 분석은 이번 명령에 포함하지 않습니다. 원고 전체 컴파일과 그림 생성도 자동 실행하지 않습니다.
