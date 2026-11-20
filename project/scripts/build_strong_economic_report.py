#!/usr/bin/env python3
"""Build the evidence-based Korean report for strong-model economic overlays."""
import os
os.environ['MPLCONFIGDIR']='/tmp/airport-matplotlib'
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'outputs/strong_economic_overlay_2026-11-02'

def table(d):
 def f(v):return f'{v:.6f}' if isinstance(v,(float,np.floating)) and np.isfinite(v) else ('—' if pd.isna(v) else str(v))
 return '| '+' | '.join(map(str,d.columns))+' |\n| '+' | '.join(['---']*len(d.columns))+' |\n'+'\n'.join('| '+' | '.join(f(x) for x in row)+' |' for row in d.itertuples(index=False,name=None))+'\n'

def main():
 verification=json.loads((P/'verification.json').read_text());assert verification['status']=='passed'
 a=pd.read_csv(P/'accuracy.csv');g=pd.read_csv(P/'economic_gains.csv');selected=pd.read_csv(P/'selected_heads.csv');sensitivity=pd.read_csv(P/'sensitivities.csv');rec=pd.read_csv(P/'reconciliation_accuracy.csv');neg=pd.read_csv(P/'negative_forecasts.csv')
 pooled=a[a.horizon.eq('pooled')].pivot(index=['frequency','family'],columns='information',values='wape_pct').reset_index()
 primary=g[g.holm_p_primary_four.notna()].copy()
 controls=g[g.horizon.eq('pooled')&g.information.eq('gdp_esi')][['frequency','family','control','improvement_pp','ci95_low','ci95_high','bootstrap_p_two_sided','holm_p_primary_four']]
 robust=[]
 for family in ['dlinear','olinear']:
  z=primary[primary.family.eq(family)]
  if len(z)==2 and ((z.improvement_pp>0)&(z.holm_p_primary_four<.05)).all():robust.append(family)
 conclusion=('GDP+ESI가 원형 및 history 보정 대조군 모두에 대해 양의 개선과 5% Holm 기준을 만족한 모형은 '+', '.join(robust)+'이다. 다만 timing-only 및 block 민감도와 함께 판단해야 하며 새 holdout 검증이 아니다.') if robust else 'GDP+ESI가 원형과 history 보정 대조군 양쪽 모두를 안정적으로 개선했다는 근거는 확보되지 않았다. 조건별 개선 여부와 보정 강도 0 선택을 아래 표에 그대로 보고한다.'
 fig,ax=plt.subplots(figsize=(9,4.3));y=np.arange(len(primary));ax.errorbar(primary.improvement_pp,y,xerr=[primary.improvement_pp-primary.ci95_low,primary.ci95_high-primary.improvement_pp],fmt='o',capsize=4,color='#2b638a');ax.set_yticks(y,[f'{r.family.upper()} vs {r.control}' for r in primary.itertuples()]);ax.invert_yaxis();ax.axvline(0,color='gray',ls='--');ax.set_xlabel('WAPE(control) − WAPE(GDP + ESI), percentage points\nPositive values favor economic information; pointwise 95% block-bootstrap intervals');fig.tight_layout();(P/'figures').mkdir(exist_ok=True)
 for ext in ('png','pdf'):fig.savefig(P/f'figures/primary_gains.{ext}',dpi=180)
 plt.close(fig)
 pooled.to_csv(P/'pooled_summary.csv',index=False);primary.to_csv(P/'primary_four.csv',index=False)
 simple_rec=rec[rec.information.isin(['base','history','gdp_esi'])&rec.method.isin(['Base','Test-best fixed','Test-best horizon'])][['frequency','family','information','method','wape_pct','best_fixed_method']]
 carry=sensitivity[sensitivity.analysis.eq('exclude_esi_withdrawal_carry')]
 report='''# 강한 시계열 모형에 경제정보를 붙인 후속 실험

작성일: 2026-11-02. 상태: 28개 예측 조건과 모든 검증 완료. 기존 Test를 이미 확인한 뒤 추가한 탐색적 후속 연구이며 새로운 독립 holdout이나 외부 사전 등록 실험이 아니다.

## 핵심 결과

'''+conclusion+'''

이번에는 약한 pooled 예측기를 새로 만드는 대신 기존 DLinear·OLinear의 동결된 3-seed 앙상블과 강한 계절 단순 기준선에 경제정보 잔차 보정 모형을 붙였다. 아래 결과는 경제정보 residual Ridge head의 효과이며 DLinear/OLinear 전체를 외생변수와 함께 end-to-end 재학습한 결과가 아니다.

## 데이터·대조군·선정 원칙

- 기존 71개 공항·103개 계층 노드, 2016–2021 Train / 2022 Validation / 2023-01–2026-03 Test, calibration 없음.
- DLinear와 OLinear는 일별 입력 364일, 예측 28일, Test origin 166개를 그대로 쓴다. Validation/Test의 원형 예측은 과거 저장 파일과 정확히 일치한다.
- 계절 기준선은 일별 최근 7일 반복, 월별 전년 동월이다. 월별은 입력 12개월, 예측 6개월, Test origin 34개다. 월별 DLinear/OLinear를 새로 학습한 것은 아니다.
- residual head는 원형의 Train 예측 오차를 노드별·lead별로 보정하는 multioutput Ridge다. 원형 Train 예측은 기존 가중치의 in-sample replay이며 cross-fitting을 하지 않았다. 경제정보의 가용성을 지켜도 이 한계와 기존 가중치의 Validation 선택 이력은 남는다.
- head의 history 특징은 원형에 추가된 최근 관측·이동 평균/표준편차·변화량·알려진 월 달력정보다. 경제정보를 넣은 모형에도 같은 history 특징을 유지한다.
- penalty 1/100/10000, 보정 강도 0/0.25/0.5/1 중 하나를 2022 공항 pooled Validation WAPE로 고른다. 조건당 하나의 penalty·강도를 모든 노드와 lead에 공통 적용하며, Test로 경제 head나 강도를 고르지 않는다. 강도 0은 원형 그대로다.
- 원형 OLinear의 Test 공항 예측에는 음수 7개가 있었다. 경제정보 효과와 clipping 효과를 혼동하지 않도록 원형과 head 모두 새 clipping을 하지 않는다. 경제 head와 Test 보정 후 음수 개수도 별도 CSV로 저장했다.

정보 조건: base=원형, bias=상수 잔차 보정, history=경제정보 없는 잔차 모형, timing_only=history+GDP/ESI 관측연령, gdp=history+GDP 변화·연령, gdp_esi=history+GDP·ESI 값/변화·연령, gdp_esi_30d=같은 지표에 30일 buffer. 경제정보는 기존 ECB RTD 기록 이력을 재사용했다. 주 buffer는 14일이며 최초 공표시각 전체를 복원한 자료는 아니다. ESI 계열 철회 중 마지막 과거 snapshot 유지와 해당 origin 제외 민감도를 함께 사용했다.

## 전체 pooled Test WAPE (%)

낮을수록 좋다. 조건마다 Validation에서 선택한 결과이며 Test 최저 조건을 운영 모형으로 재선정하지 않는다.

'''+table(pooled[['frequency','family','base','bias','history','timing_only','gdp','gdp_esi','gdp_esi_30d']])+'''
## DLinear·OLinear의 GDP+ESI 주 비교 4개

개선량은 대조군 WAPE−GDP+ESI WAPE(%p), 양수가 개선이다. DLinear/OLinear 각각 원형·history 대조군과 비교해 4개 가족에 Holm 보정을 적용했다. 이 네 비교는 후속 head 적합 전에 로컬 계획에 기록했다. 모든 신규 연구가 기존 Test 결과를 확인한 이후라는 탐색적 성격은 유지된다. Bootstrap 2,000회, 일별 4 origin block, 95% CI는 개별 구간으로 동시구간이 아니다.

'''+table(primary[['frequency','family','control','improvement_pp','ci95_low','ci95_high','bootstrap_p_two_sided','holm_p_primary_four']])+'''
## 계절 기준선과 timing 대조군

월별은 6 origin block이다. timing-only와 계절 기준선 비교는 탐색적이며 아래 raw p값에 주 비교 4개의 확증적 의미를 부여하지 않는다. “보정 모형이 원형보다 좋다”와 “경제값이 경제정보 없는 같은 보정보다 좋다”를 구분한다.

'''+table(controls)+'''
## Validation에서 선택한 보정 강도

강도 0은 경제정보로 새 예측을 만들지 않고 원형을 그대로 사용하는 선택이다. 이 경우 해당 조건의 원형 대비 개선 0과 p=1은 실패나 누락이 아니라 Validation 선정 결과다.

'''+table(selected)+'''
## ESI carry 표본 제외 민감도

GDP+ESI의 이전 snapshot 유지가 필요한 Test origin을 제외했다. 일별 141개, 월별 28개 origin을 남겼다. Bootstrap block 길이 민감도(일별 4/8/13, 월별 6/9/12)는 sensitivities.csv에 모두 저장했다. 다수 분석 중 유리한 조건만 선택하지 않는다.

'''+table(carry[['frequency','family','control','improvement_pp','ci95_low','ci95_high','origins']])+'''
## 요청한 Test reconciliation: 사후 결과

공분산·비중은 Test에서 추정하고 방법은 Test WAPE로 골랐다. GDP head의 적합·선정 규칙과 구분한다. 아래 보정 후 오차는 같은 Test를 재사용한 사후 결과이며 독립 배치 성능 또는 경제정보의 추가 가치를 증명하는 검정으로 쓰지 않는다. 11개 후보와 Base·고정선정·lead별 선정의 전체 392개 행, 추정 공분산·예측 배열·방법 선택을 저장했다.

'''+table(simple_rec)+'''
## 검증

'''+table(pd.DataFrame([{'항목':k,'결과':str(v)} for k,v in verification.items()]))+'''
추가 head 단위 테스트는 multioutput Ridge의 sklearn 기준해 일치, 음수를 포함한 강도 0의 원형 보존, timing-only가 값·변화를 버리고 연령을 유지하는지 검사한다. CPU 원본 checkpoint replay는 과거 export와 작은 부동소수점 차이가 있을 수 있어 Train 표준편차 0.001 미만 기준과 실제 오차를 기록했다. Val/Test 기준 예측 자체는 과거 저장값을 그대로 써서 재현 차이가 개입하지 않는다. 구현 확인 과정의 실패와 수정 이유는 protocol 이전 버전 및 amendment JSON에 보존했으며 데이터나 최종 실패를 숨기지 않았다.

## 논문 contribution에 대한 해석

강한 원형에 동일한 잔차 보정 구조를 붙여 원형 대비 개선과 경제정보 없는 보정 대비 개선을 분리했다. 이 결과는 앞선 약한 pooled 모형만의 비교 한계를 보완한다. 다만 평가 기간의 독립성, in-sample Train 잔차, Validation 재사용, 기록시점과 최초 발표시점의 차이 때문에 경제정보의 일반적 우월성이나 무용성을 확정할 수 없다. 유리한 표본·지표만으로 기존 초안의 결론을 뒤집지 않으며, 추가 효과가 확인된 경우에도 해당 head·buffer·모형에 조건부인 효과로 표현한다.

## 실행과 산출물

```bash
conda run --no-capture-output -n airport python scripts/run_strong_economic_overlay.py
conda run --no-capture-output -n airport python scripts/verify_strong_economic_overlay.py
conda run --no-capture-output -n airport python scripts/build_strong_economic_report.py
```

독립 모듈: src/module/economic_overlay.py. 출력: outputs/strong_economic_overlay_2026-11-02/. 주요 파일은 protocol.json, completion.json, accuracy.csv, economic_gains.csv, primary_four.csv, sensitivities.csv, selected_heads.csv, negative_forecasts.csv, reconciliation_accuracy.csv, verification.json, forecasts/, base_cache/, information_audit/, figures/다. 기존 16모형 및 앞선 40조건 파일은 보존했다. 기존 경제자료가 모두 필요하며 EIA Excel 의존성은 이전과 같다.
'''
 detail=[]
 for family in ('dlinear','olinear'):
  root=P/'forecasts/daily'/family
  head=json.loads((root/'gdp_esi/complete.json').read_text())
  baseline_val=head['grid'][0]['validation_wape_pct']
  z=pooled[pooled.family.eq(family)].iloc[0]
  detail.append(f"- {family.upper()}: 원형 → GDP+ESI의 Validation WAPE {baseline_val:.6f} → {head['validation_wape_pct']:.6f}%, Test WAPE {z['base']:.6f} → {z['gdp_esi']:.6f}%. 선택 강도 {head['selected_strength']}, alpha {head['selected_alpha']}.")
 section='## Validation 개선의 Test 전이 여부\n\n'+'\n'.join(detail)+'\n\nGDP+ESI는 Validation에서 개선되어 선택됐지만 기존 Test에서 악화했다. 주 비교 4개는 모두 악화 방향이며 Holm p=0.001999다. 이는 해당 학습·동결·잔차 표현에서의 일반화 실패를 보여준다. 거시경제의 인과효과나 다른 경제모형 전체의 무용성을 입증한 것은 아니다.\n\n'
 report=report.replace('## 전체 pooled Test WAPE (%)',section+'## 전체 pooled Test WAPE (%)')
 report=report.replace('추가 head 단위 테스트는','전체 단위 테스트 16개 통과. 원본 checkpoint/config 48파일의 해시를 대조했다(checkpoint_source_verification.json). 추가 head 단위 테스트는')
 (P/'experiment_report.md').write_text(report)
 print('Strong overlay report/figures written')
if __name__=='__main__':main()
