# 패키지 실행 확인

2026-11-16, 원 작업 폴더가 아닌 `/tmp`를 현재 디렉터리로 두고 다음을 확인했습니다.

| 검사 | 결과 |
|---|---|
| `python reproduce.py smoke` | 통과: 패키지 안의 원자료 (3743×103) 로드, 패키지 안의 legacy 코드로 Linear 모델 생성, 학습 미실행 |
| `python reproduce.py metrics` | 통과: 계층별 WAPE 88개, 실제–무작위 요약 88개 및 후속 기간 수준별 WAPE 16개 검산 |
| `python -m unittest tests.test_seed_results tests.test_checkpoint_storage` (`project/`에서 실행) | 8개 통과: seed별 지표와 ensemble 구분, 저장·보존 검증 |

과학 계산 입력과 checkpoint는 실파일로 복사했습니다. 패키지 안의 `project/vendor/legacy`와 `project/data`를 사용하는 이식용 경로를 별도로 제공하며, 원 실행 코드·설정은 수정하지 않고 보존했습니다.

패키지를 만들면서 재학습·bootstrap 10만 회·그림 생성을 다시 수행하지 않았습니다. 이 계산들은 포함된 정확성 검증 산출물에 보존되어 있으며, 이식용 실행 도구는 원 코드의 경로와 새 출력 위치를 변경한 것입니다. 재학습과 통계 전체 재계산을 요청할 때 각각 `refit`, `statistics` 명령을 사용합니다.

최상위 SHA256 검사는 `python reproduce.py verify`, 최신 READY·표/그림 경로·대용량 저장 설정 검사는 `PACKAGE_VERIFICATION.json`을 참고하십시오.

## 산출물 배치 갱신 검증

현재 영문 main에서 표 36개·그림 12개를 확인했습니다. 기존 temporal_design.png의 captionof 연결을 일반 figure로 정리했으며 새 그림은 만들지 않았습니다. 활성 TeX 72파일, label 104개, ref/eqref 113개를 검사했고 모든 산출물의 선행 소개를 확인했습니다. 기존 표 수치와 이미지 44파일은 보존했습니다. 재추론 표 2개의 설명 주석을 정리했고, Table C.10과 I.1을 추가했습니다. [최종 정적 검증](project/outputs/atm_feedback3_final_revision_20261116/verification.json)를 참조하십시오.
