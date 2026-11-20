from pathlib import Path
import json,hashlib,re
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[2];O=Path(__file__).parent;D=O/'rerun';S=O/'saved_checks';P=R/'docs/paper_ATM_eng';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert (D/'ANALYSIS_COMPLETE.json').exists()
base=pd.read_csv(D/'base_comparison.csv');effects=pd.read_csv(D/'effect_comparison.csv');cal=pd.read_csv(D/'calibration_impact_contrasts.csv');b=pd.read_csv(S/'bootstrap_stability_signed.csv');random=pd.read_csv(S/'random_comparison.csv');sensitivity=pd.read_csv(D/'linear_sensitivity.csv');previous_cal=pd.read_csv(D/'linear_previous_reconstruction_same48.csv')
def table(frame):
 return '| '+' | '.join(frame.columns)+' |\n|'+'|'.join(['---']*len(frame.columns))+'|\n'+''.join('| '+' | '.join(f'{x:.9f}' if isinstance(x,(float,np.floating)) else str(x) for x in row)+' |\n' for row in frame.itertuples(index=False,name=None))
text='''# 피드백3 정확성 검증 결과

## 수행 범위

복원 예측의 출처 설명만으로 종료하지 않고 DLinear·OLinear·Linear를 선택된 candidate와 seed 2021·2022·2023으로 최종 적합부터 다시 학습했다. 적합 종료일은 2021-12-31이며 원래 inner validation·epoch 선택·재적합 절차를 유지했다. OOF 및 candidate 선택은 기존 선택 결과를 고정했다. 현재 실행 환경에서 CUDA 접근이 차단되어 CPU와 원래 workers=2를 사용했다. 이를 원 GPU 실행의 동일 실행 복구로 취급하지 않는다.

각 모형은 4개 수준×3개 seed의 checkpoint를 보존한다. 2022년 주별 calibration 48원점, 일별 calibration 338원점, test 166원점의 28일 예측을 seed별로 저장했다. 각 bundle에는 실제값·원점·노드·seed·ensemble과 seed별 지표가 들어 있다. 주요 MinT-S 결과에는 오차·공분산·보정행렬·seed 예측도 보존했다. 원 산출물과 원고의 원 실험 수치는 덮어쓰지 않았다.

## 1. 부호와 표시

- 기존 숫자 표의 부호 변환 2,167개 셀을 검산했고, Table 3 110개 수치 셀과 색상 기준을 원값에 대조했다.
- Table 3의 “Positive error changes indicate improvement”를 “Negative error changes indicate improvement”로 수정했다.
- 기존 4,000회 Linear 상한은 8원점 −0.000607527849 pp, 13원점 −0.000285677560 pp다. 기존 표의 +0.000은 표시 오류였다. 해당 상한을 여섯 자리로 표시하고 부록 설명을 맞췄다.
- 현재 원고 표는 기존 4,000회 결과이며, 아래 증가 반복수 결과와 별도로 보존했다. 증가 반복수 결과의 본문 반영은 중심 주장 논의 뒤 필요하다.

## 2. 동시구간 안정성

원래 4,000회 결과 33개를 동일 코드로 재현했다. 중심화 비학생화 max-absolute, 95%, 11개 A의 가족을 블록 길이별로 유지했다. 반복수만 100,000회로 늘리고 사전 지정 RNG seed 세 개에서 확인했다. 원점 공통 재표집이며 모든 재표집 인덱스·draw·분자·분모를 보존했다.

Linear 결과(pp):

'''+table(b[b.model=='linear'][['block','seed','A','low','high']])+'''
8원점에서는 세 상한이 모두 음수이고 13원점에서는 모두 양수다. Linear는 블록 길이에 민감한 결과다. LSTM·DLinear·OLinear는 증가 반복수의 모든 블록·seed 조합에서 상한이 음수다. A 구간은 두 수준의 변화 차이를 평가한다. 수준별 Delta와 구분해 해석한다.

## 3. 재실험과 원 Base 결과의 차이

'''+table(base)+'''
## 4. 계층 확장 효과의 재실험 비교

음수는 확장 구조의 오차 감소다. A=Total 변화−Airport 변화다.

'''+table(effects)+'''
## 5. calibration 자료 영향 분리

아래는 원 test Base 예측을 고정하고 원래 동일한 48원점 h=1 조건에서 calibration 자료만 원 자료와 새 재학습 자료로 바꾼 비교다. 전체 재학습 효과와 구분한다.

'''+table(cal)+'''
기존 추가 calibration 복원 자료도 원래 48개 원점에서 별도로 비교했다. 원 test Base를 고정했을 때 Total 변화량 차이는 약 −2.68e−8 pp, A 차이는 약 −1.96e−8 pp였다.

'''+table(previous_cal)+'''

Linear 민감도 분석은 원래 주별 calibration의 첫·마지막 원점 사이 330개 일별 원점으로 맞췄다. 새로 저장한 338개 전체 일별 예측 중 이 범위만 사용했다. 같은 범위에서 새 실행의 Total 변화는 weekly-h1 −0.372993 pp, daily-h1 −0.111882 pp, weekly-bands +0.074294 pp, daily-bands +0.873392 pp로 원 결과를 재현한다. 처음 확인했던 +0.856375 pp는 338개 전체 원점을 쓴 범위 확장 진단값으로, 동일 설정 재현 결과에서 제외했다.

Linear의 새 학습 결과를 고정한 설정 민감도는 `rerun/linear_sensitivity.csv`에 저장했다. 기존 민감도 결과는 `saved_checks/sensitivity_signed.csv`에 부호만 변환해 보존했다. 원 test 예측과 새 calibration의 조합은 영향 분리를 위한 진단이며 새 본 실험으로 채택하지 않았다. 8개 원 모형과 3개 새 실행을 결합한 동시구간도 `mixed_family_intervals_signed.csv`에 별도 진단으로 저장했다.

## 6. P1 검증

- 실제–무작위 비교 88개 항목을 매핑 30개 원값으로 재계산했다. 실제 결과·무작위 평균·더 좋은 매핑 수·동률·2계층 변화가 일치했다.
- 완료된 세 무작위 실행의 30개 매핑이 일치한다. 그룹 수·규모·State–Region 중첩을 검증했다. 중간 진행 경로 remaining6와 최종 완료 경로 remaining5를 구분했다.
- XGBoost Total의 State는 실제 3.690412%, 무작위 평균 3.800596%, 실제보다 좋은 매핑 15/30이다. Region은 실제 4.484347%, 평균 3.921674%, 30/30이다. 4계층은 25/30이다. 평균 차이와 분포 위치를 함께 제시해야 한다.
- 11개 모형의 원점과 실제값이 완전히 일치하며, 계층 예측의 정합성과 상쇄 항등식을 검산했다.
- 대표 원점은 NumPy `round(linspace(0,165,5)[1:-1])`의 41·82·124번 위치다. 순서상 선택된 사례이며, 0.5는 ties-to-even으로 처리한다. 원점·target date·절대오차·순오차를 `case_balances.csv`에 기록했다.
- 기존 입력 4,237개 파일의 hash가 유지된다. 최종 완료 경로를 기준으로 재현 파일 연결 목록을 만들었다.
- 확인한 로컬 운항량 패널은 2026-03-31까지이며 이후 행은 0개다. 외부의 새 자료 확보 가능 여부와 새 기간 미열람 이력은 미확인이다. 후속 holdout 평가를 수행했다고 기술하지 않는다.

## 7. 남은 원고 반영과 중심 주장 논의

현재 본문의 Linear가 모든 블록에서 음수라는 설명은 증가 반복수 검산에 맞춰 바꿔야 한다. 새 seed 자료를 본문 결과에 채택할지, 원 실험을 유지하고 보충 재현 실행으로 제시할지는 위 차이를 바탕으로 논의한다.

주장의 중심 후보는 “중간 예측의 추가 가치는 모형·그룹 구성·보정 추정·평가 수준의 조합에 따라 달라지므로 계층과 보정 설정을 함께 평가한다”이다. 기본 설정의 Total 개선은 그 조건에서의 중요한 관찰로 둔다. 무작위 평균 우위와 분포상 위치, Total과 Airport 변화, 수준별 Delta와 A를 각각 구분한다. 원고의 중심 주장과 초록·기여점·결론은 이번 검증에서 변경하지 않았다.

그림은 제작·수정하지 않았다. F02 세 그림의 내부 Sample total 표기는 기존 산출물 갱신 항목이다. F06은 개선 공항 비율로서 변화량 축의 부호 전환과 별개다. 검증 대상 PNG와 원본 PDF의 대응·hash를 기록한다. 실제 페이지 겹침은 컴파일 없이 확인 완료로 처리하지 않는다. 전체 컴파일·외부 업로드·공개 저장소 배포는 수행하지 않았다.
'''
(O/'accuracy_report.md').write_text(text)
before=json.load(open(O/'manuscript_before.json'));changed=[str(p.relative_to(P)) for p in P.rglob('*') if p.is_file() and before.get(str(p.relative_to(P)))!=sha(p)];assert len(changed)==3,changed
(O/'changed_files.md').write_text('# Overleaf 변경 파일\n\n기준: `docs/paper_ATM_eng/`. Main document 경로·내용 변경 없음. 이번에는 부호 주석과 반올림 표시만 수정했다. 재실험 결과의 본문 반영은 논의 후 진행한다.\n\n'+''.join('- `'+x+'`\n' for x in sorted(changed)))
p=O/'checklist.md';s=p.read_text().split('\n## 완료 및 남은 범위')[0];
for key in ['모형별로 복원','원 ensemble 및 seed별','복원 방식이','checkpoint 경로','seed별 예측이','원점·공항 순서','seed별 지표의','복원 ensemble','Delta 및 A','그림 내부 축·범례·색상·주석도','원래 48개 원점','원 자료와 복원','동일 MinT-S','원래 조건을','자료 복원에','피드백의 Total']:
 s=s.replace('- [ ] '+key,'- [x] '+key)

s=s.replace('- [x] 그림 내부 축·범례·색상·주석도 확인한다.','- [x] 그림 내부 축·범례·색상·주석도 확인한다.')
s+='\n## 완료 및 남은 범위\n\n정확성 재계산·3개 모형 재학습은 완료했다. 검증 결과는 accuracy_report.md와 verification.json에 기록했다. 외부 자료 확보/미열람 이력, 실제 페이지 배치, 그림 내부 명칭 갱신, 중심 주장 반영은 후속 항목이다. 원 실행과 새 실행의 차이는 rerun/base_comparison.csv 및 effect_comparison.csv를 근거로 논의한다.\n'
# Scope questions retained as verified local inventory, not external verification.
p.write_text(s)

# SHA manifest covers all saved rerun evidence, including checkpoints, not only summaries.
files=[]
for p in sorted(O.rglob('*')):
 if p.is_file() and p.name not in ['result_manifest.json','verification.json','ACCURACY_REVIEW_READY.json'] and 'log' not in p.suffix:files.append(dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=sha(p)))
(O/'result_manifest.json').write_text(json.dumps(files,indent=2))
report=dict(status='completed_with_findings',model_reruns_completed=['dlinear','olinear','linear'],training_performed=True,selected_settings_held_fixed=True,device='cpu',checkpoint_count=len(list(D.glob('*/models/*/seed_*.pt'))),storage_unit_tests_passed=8,bootstrap_replicates=100000,bootstrap_rng_seeds=[20261111,20261112,20261113],blocks=[4,8,13],original_bootstrap_results_reproduced=33,all_bootstrap_draws_indices_saved=True,upstream_files_hash_checked=4237,random_comparisons_verified=88,reproduction_index_entries=len(pd.read_csv(S/'reproduction_index.csv')),findings=['Linear 13-origin upper bounds include zero after increasing bootstrap repetitions.','Table 3 positive-improvement note corrected.','Linear near-zero endpoints displayed at six decimals.'],not_completed=['Full TeX compilation and page-layout inspection','External post-March-2026 data availability and prior-inspection history','Main-claim/abstract/conclusion revisions pending discussion','Figure internal Sample total label refresh'],changed_manuscript_files=sorted(changed),input_ARTIFACTS_READY_sha256=sha(R/'outputs/atm_pipeline_artifacts/ARTIFACTS_READY.json'),manifest_sha256=sha(O/'result_manifest.json'))
(O/'verification.json').write_text(json.dumps(report,indent=2))
ready=dict(status='accuracy_review_complete_with_findings',verification_sha256=sha(O/'verification.json'),report_sha256=sha(O/'accuracy_report.md'),paper_ready=False)
t=O/'ACCURACY_REVIEW_READY.tmp';t.write_text(json.dumps(ready,indent=2));t.replace(O/'ACCURACY_REVIEW_READY.json')
print('report complete',len(files),'files,',report['checkpoint_count'],'checkpoints')
