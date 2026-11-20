from pathlib import Path
import pandas as pd
import json
P=Path('outputs/statistical_validation_2026-11-02')
r=pd.read_csv(P/'refitted_projection_inference.csv'); f=pd.read_csv(P/'fixed_projection_inference.csv')
p=r.query("frequency=='daily' and block_length==4")
names={'econ_before':'경제정보 추가: 보정 전','econ_after':'경제정보 추가: 보정 후','after_minus_before':'보정 후−보정 전 추가효과','recon_history':'History 보정 효과','recon_economic':'경제정보 모형 보정 효과','recon_base':'Base 보정 효과'}
def table(df):
 s='| 모델 | 비교 | ΔWAPE (pp) | 95% CI | Holm p |\n|---|---|---:|---|---:|\n'
 for x in df.itertuples():s+=f'| {x.model} | {names.get(x.contrast,x.contrast)} | {x.delta_wape_pp:+.3f} | [{x.ci95_low:+.3f}, {x.ci95_high:+.3f}] | {x.p_holm:.4f} |\n'
 return s
text='''## 현재 결론

기존 운항 이력·달력 정보에 GDP/ESI 정보를 추가했을 때의 예측력은 모형과 보정 여부에 따라 달랐다. 보정 전에는 Autoformer와 ResNet-18에서 추가적인 WAPE 감소가 확인됐다. 보정 후에는 경제정보의 추가적 개선이 다중비교 보정 후 유의한 모형이 없었다. 다만 이는 경제정보의 효과가 없다는 증거가 아니며, 두 모형의 개선을 reconciliation이 유의하게 뒤집었다고 단정할 수도 없다.

## 비교와 검증 설계

H는 history/calendar 기반 잔차 예측, E는 여기에 GDP/ESI 묶음을 추가한 예측이다. RH와 RE는 각각 MinT-S로 보정한 예측이다. Base는 원래 forecaster 예측으로 H와 구별한다. 모든 차이는 후보−비교대상 WAPE의 percentage point(pp)이며 음수는 오차 감소다. 주요 분석은 18개 일별 모형, 71개 공항의 전체 28일 horizon을 합산한 WAPE다. 월별 Seasonal-12는 별도 참고 분석이다.

주별 예측 원점을 4개씩 묶는 paired moving-block bootstrap을 사용했다. 동일 표본에서 모든 노드·horizon·비교조건을 함께 추출했다. 주 분석은 4,999회, 블록 길이 8·13 민감도는 각 1,999회다. 각 반복에서 Test 오차 공분산, shrinkage 강도와 MinT-S 행렬을 다시 추정했다. 기존 요청대로 동일한 재표집 Test로 보정 통계량 추정과 평가를 수행했다. 고정 행렬에 조건부인 9,999회 bootstrap도 별도로 보관했다.

95% 구간은 percentile 구간이며 p값은 중심화한 bootstrap 분포의 양측 검정이다. 주 비교 세 가지(보정 전 경제정보 추가, 보정 후 추가, 두 추가효과의 차이)×18개 모형의 54개 검정에 Holm 보정을 적용했다. 보정 자체의 효과는 별도 54개 보조 검정군이다. 표의 95% 구간은 개별 구간이며 동시 신뢰구간이 아니다. 유의성 판단에는 Holm p를 사용했다. 블록 길이는 예측 horizon 중첩을 고려한 민감도 분석이며 모든 시계열 의존성을 제거했다고 가정하지 않는다.

## 주요 결과: 공분산 재추정 포함

'''
text+=table(p[p.contrast.isin(list(names)[:3]) & p.model.isin(['autoformer','resnet18','xgboost'])])
text+='\n### 전체 모형 판정\n\n| 비교 | 유의한 오차 감소 | 유의한 오차 증가 | 그 외 |\n|---|---:|---:|---:|\n'
for c in names:
 d=p[p.contrast.eq(c)]; a=((d.p_holm<.05)&(d.delta_wape_pp<0)).sum();b=((d.p_holm<.05)&(d.delta_wape_pp>0)).sum()
 text+=f'| {names[c]} | {a} | {b} | {len(d)-a-b} |\n'
text+='''
Autoformer와 ResNet-18의 보정 전 개선은 블록 8·13에서도 개별 95% 구간이 음수였다. 반면 보정 후 차이의 구간은 두 모형 모두 세 블록 설정에서 0을 포함했다. XGBoost의 보정 후 점추정 개선도 모든 블록 설정에서 구간이 0을 포함했다. 민감도 구간에 주 분석의 Holm 판정을 그대로 적용하지 않았다.

### 경제정보 오차 증가폭을 줄이는 보정

다음 네 모형은 보정 후−보정 전 추가효과가 유의하게 음수였다. 이는 경제정보의 상대적 오차 증가폭이 줄었다는 뜻이며, 보정 후 경제정보가 최종적으로 유의한 이득을 준다는 뜻은 아니다.

'''
d=p[(p.contrast=='after_minus_before')&(p.p_holm<.05)&(p.delta_wape_pp<0)];text+=table(d)
text+='''
## 고정 행렬 분석과 비교

Autoformer의 보정 후 차이는 행렬을 고정하면 악화 방향으로 유의했으나, 행렬을 매번 재추정하면 구간이 0을 포함했다. ResNet-18도 재추정 시 구간이 크게 넓어졌다. 따라서 “reconciliation이 경제정보의 효과를 유의하게 역전시킨다”는 일반적 주장은 현재 근거로 채택하지 않는다. 주 해석은 재추정 결과에 두고 고정 행렬 결과를 조건부 진단으로 제시한다.

'''
d=f.query("frequency=='daily' and level=='airport' and lead_group=='pooled' and block_length==4 and contrast=='econ_after'");text+=table(d[d.model.isin(['autoformer','resnet18','xgboost'])])
text+='''
History에서 추정한 동일 행렬을 H와 E에 적용하는 보조 분석도 수행했다. 이 분석은 행렬 변경과 예측 변경의 산술적 분해이며 인과적 분리가 아니다. 동일 행렬 보조 검정군(36개 Holm)에서 ResNet-18의 경제정보 추가는 오차 증가였지만 Autoformer·XGBoost의 차이는 유의하지 않았다. 이 보조 분석은 행렬 고정 조건부이며 매 반복 행렬 재추정까지 수행한 결과와 구별한다.

## Horizon·계층 진단

고정 행렬 조건부 분석과 보정 전 분석을 5개 집계 수준 및 7일 horizon 구간별로 수행하고 비교 종류별 BH-FDR을 적용했다. Autoformer의 공항 수준 보정 전 개선은 1–7일, 8–14일, 15–21일에서 확인됐으나 22–28일은 불확실했다. ResNet-18은 공항 수준 네 구간 모두 개선 방향이었다. Autoformer의 유럽 총계에서는 오히려 경제정보 추가 오차가 증가해 계층 전반의 일관된 이득으로 해석할 수 없다. 보정 후 세부 계층·horizon의 재추정 구간은 아직 산출하지 않았으므로 해당 세부 결과는 탐색적이다.

## 논문 기여점에 반영할 내용

1. 운항 이력·달력 정보를 통제한 비교에서 경제정보 묶음의 추가 예측력이 일부 모형에 집중됨을 보여준다. 원래 Base 대비 개선과 History 대비 추가 개선을 분리한다.
2. 경제정보의 추가효과를 보정 전후 동일한 비교식으로 평가한다. 보정이 경제정보의 오차 증가폭을 줄이는 모형이 존재하지만, 보정 후 추가 이득은 현재 검증에서 확증되지 않았다.
3. Test에서 보정 통계량을 추정하는 기존 실험 절차에 맞춰 공분산·shrinkage·행렬 재추정 불확실성을 반영한다. 고정 행렬만의 분석보다 해석의 확실성이 낮아지는 사례를 제시한다.

Reconciliation은 추가 경제정보가 작동하는 조건을 분석하는 보조 축으로 활용할 수 있다. 새로운 보정 알고리즘의 제안이나 보편적 효과 역전 주장은 기여점에서 제외한다.

## 범위와 남은 검증 — 원고 외 체크리스트

- 완료: 18개 일별 모형 및 월별 참고 모형의 paired block inference, Test 보정행렬 재추정, 블록 민감도, Holm 보정, 고정 행렬 계층·horizon 진단, 동일 history 행렬 보조 비교.
- GDP/ESI 묶음에는 지표 값·변화뿐 아니라 지표 age가 포함된다. 따라서 순수 경제변수 값만의 효과로 해석하지 않는다.
- 미완료: ESI-only 및 양쪽 age를 공통 통제한 GDP/ESI 4조건 ablation. GDP와 ESI 각각의 독립 기여는 아직 확정할 수 없다.
- 미완료: 동일 alpha·strength를 고정한 matched-control 민감도. 현재는 동일 탐색 절차를 사용하지만 조건별 Validation 선택값이 달라질 수 있다.
- Bootstrap은 학습된 forecaster·잔차 head 및 Validation 선택을 고정한다. 재학습·선택 불확실성은 포함하지 않는다.
- 기존 Test 결과 확인 이후의 후속 검증이며 사전등록 또는 새로운 독립 holdout이 아니다. Test를 보정 추정과 평가에 함께 쓰는 회고적 설계다. 향후 운용 성능이나 인과효과를 검증한 결과로 서술하지 않는다.
- 이번 작업은 통계 검증 및 현황 보고다. 원고 본문·Overleaf 패키지는 이번 수치로 자동 재작성하지 않았다. 위 검토 문구는 별도 체크리스트에만 보관한다.

## 재현 및 검산

실행: `python scripts/run_statistical_validation.py` (airport 환경, CUDA). 검산: `python scripts/verify_statistical_validation.py`. 결과 위치: `outputs/statistical_validation_2026-11-02/`.

검산 통과: 고정 행렬 4,064행, 재추정 342행, 재추정 57건, 원 추정기와 공분산 직접 비교 288건. 최대 공분산 상대차 1.20e-15, 저장 예측 재현 최대 절대차 4.55e-9. 저장 bootstrap 표본으로 구간·p값 재계산 및 모든 Holm 검정군 재현을 확인했다.

아래 CSV에서 전체 모형의 추정치·구간·보정 p값을 확인할 수 있다. `protocol.json`은 비교식·범위·반복수·실행 코드 해시를 기록한다.
'''
(P/'report_ko.md').write_text(text)
p.to_csv(P/'primary_daily_inference.csv',index=False)
f.query("frequency=='daily' and level=='airport' and lead_group=='pooled' and block_length==4").to_csv(P/'fixed_primary_daily_inference.csv',index=False)
check='''\n\n## 통계 검증 후속 점검 (2026-11-02)\n\n- [x] Test 공분산·shrinkage·보정 행렬 재추정을 포함한 paired block bootstrap 및 Holm 검산.\n- [x] 보정 전 경제정보 개선: Autoformer·ResNet-18.\n- [x] 보정 후 경제정보 추가 이득은 확증되지 않음. 유의하지 않음을 효과 없음으로 표현하지 않음.\n- [x] 경제정보 효과의 유의한 역전 주장을 보류. 고정 행렬만의 결과로 단정하지 않음.\n- [ ] 공통 age 통제 GDP/ESI ablation 및 ESI-only.\n- [ ] alpha·strength 고정 matched-control 민감도.\n- [ ] 보정 후 세부 horizon·계층 재추정 구간(해당 주장 시 필요).\n- [x] 후속 검증·회고적 Test 추정/평가 및 학습/선택 불확실성 제외를 원고 외 검토 기록에 명시.\n'''
(P/'checklist_addendum.md').write_text(check)
q=Path('docs/paper_economic_latex_2026-11-02/checklist.md')
if check.strip() not in q.read_text():q.write_text(q.read_text()+check)
print(json.dumps({'report_bytes':len(text.encode()),'primary_rows':len(p),'verification':json.loads((P/'verification.json').read_text())},ensure_ascii=False))
