#!/usr/bin/env python3
"""Summarize the completed fixed-base ATM follow-up without updating TeX."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT/'outputs/atm_structure_events_2026-11-06'


def table(frame):
    lines = ['| '+' | '.join(map(str,frame.columns))+' |',
             '| '+' | '.join(['---']*len(frame.columns))+' |']
    for row in frame.itertuples(index=False,name=None):
        lines.append('| '+' | '.join('—' if pd.isna(v) else f'{v:.3f}'
            if isinstance(v,float) else str(v) for v in row)+' |')
    return '\n'.join(lines)


def main():
    verification = json.loads((P/'independent_verification.json').read_text())
    assert verification['status']=='passed'
    l = pd.read_csv(P/'level_metrics.csv')
    e = pd.read_csv(P/'event_metrics.csv')
    b = pd.read_csv(P/'bootstrap_intervals.csv')
    a = pd.read_csv(P/'airport_metrics.csv')
    rows = []
    for (model,level),g in l[(l.method=='MinT-S')&(l.lead=='all')&l.level.isin(['airport','europe'])].groupby(['model','level'],sort=False):
        vals = g.set_index('structure').wape_pct
        rows.append({'모형':model,'수준':level,'2계층':vals['2_airport_europe'],
            '3계층(region)':vals['3_airport_region_europe'],
            '3계층(state)':vals['3_airport_state_europe'],'4계층':vals['4_full'],
            '4−2 (%p)':vals['4_full']-vals['2_airport_europe']})
    high = e[(e.structure=='4_full')&(e.lead=='all')&(e['quantile']==.9)&e.method.isin(['Unreconciled','MinT-S'])].copy()
    for col in ['precision','recall','f1','false_positive_rate']:
        high[col]*=100
    high = high[['model','method','precision','recall','f1','false_positive_rate']].rename(columns={
        'model':'모형','method':'방법','precision':'정밀도 (%)','recall':'재현율 (%)',
        'f1':'F1 (%)','false_positive_rate':'오경보율 (%)'})
    primary = b[(b.block_origins==8)&(b.contrast=='MinT-S_4_minus_2')][
        ['model','level','delta_wape_pp','ci_low_pp','ci_high_pp']]
    sensitivity = e[(e.structure=='4_full')&(e.lead=='all')&e.method.isin(['Unreconciled','MinT-S'])][
        ['model','method','quantile','precision','recall','false_positive_rate']]
    effects = []
    for (model,structure),sub in a[a.method=='MinT-S'].groupby(['model','structure'],sort=False):
        base = a[(a.model==model)&(a.structure==structure)&(a.method=='Unreconciled')].set_index('airport')
        delta = sub.set_index('airport').wape_pct-base.wape_pct
        effects.append({'model':model,'structure':structure,'improved':int((delta < -1e-8).sum()),
            'worsened':int((delta > 1e-8).sum()),'unchanged':int((delta.abs() <= 1e-8).sum())})
    report = '''# ATM 연구 논지에 따른 추가 실험 결과

실행일: 2026-11-06. 설계 문서를 먼저 저장한 뒤 실행했다. 기존 예측모형은 재학습하지 않았으며, 2022년 Validation 오차로 계층구조별 보정 행렬을 추정해 기존 Test에 고정 적용했다.

## 연구 질문에 대한 답

**중간 계층을 추가하면 항상 더 좋아지는 것은 아니다.** MinT-S에서 DLinear와 OLinear는 2계층 대비 4계층의 공항 WAPE 차이가 각각 약 −0.004, +0.002%p로 작았다. Europe WAPE는 각각 약 0.460, 0.529%p 낮아졌다. 반면 ResNet18은 4계층에서 공항과 Europe WAPE가 각각 약 3.130, 3.982%p 높아졌다. 계절 기준선은 모든 구조에서 동일했다.

**높은 운항량일을 덜 놓치는 것과 오경보를 줄이는 것은 다른 목표다.** P90에서 DLinear의 재현율은 58.15%에서 68.04%로 높아졌지만 오경보율도 1.59%에서 4.00%로 높아졌다. OLinear도 재현율은 높아졌지만 정밀도와 F1은 낮아졌다. ResNet18은 보정 후에도 재현율이 약 4.26%로 낮았다. 따라서 평균 WAPE 개선만으로 높은 운항량일 포착 능력을 설명할 수 없다.

이는 저장된 Test에서 얻은 후속 실증 결과다. 실제 수용량 초과, 혼잡, 지연 감소 또는 운영 의사결정 개선을 평가한 결과는 아니다.

## 1. 중간 계층의 추가 가치

모든 구조에서 동일한 71개 공항의 base 예측과 Europe base 예측을 사용했다. 두 종류의 3계층은 각각 region 또는 state만 포함한다. 아래는 MinT-S WAPE(%)이며, 차이의 단위는 %p다.

'''+table(pd.DataFrame(rows))+'''

4계층−2계층 차이의 개별 95% bootstrap 구간은 다음과 같다. 원점 8개 단위 circular block, 4,000회이며, 같은 원점을 두 방법에 공통으로 적용했다. 행렬과 예측모형은 고정했다. 여러 비교에 대한 공동 신뢰구간은 아니다.

'''+table(primary)+'''

블록 4/13개 민감도와 보정 전 대비 MinT-S 차이는 `bootstrap_intervals.csv`에 모두 저장했다. 이 Test에서 좋은 구조를 골라 새로운 미래 예측 성능으로 보고하지 않는다.

## 2. 높은 운항량일의 누락과 오경보

공항별 2018–2019년 P90을 기준으로 한다. 재현율은 실제 높은 날 중 포착한 비율, 정밀도는 높다고 예측한 건 중 실제 높은 비율, 오경보율은 실제 보통 날 중 높다고 잘못 예측한 비율이다. 아래는 4계층의 1–28일 전체 발행 예측 기준이다.

'''+table(high)+'''

지표는 원점–시차–공항별 발행 예측을 대상으로 계산했다. 같은 실제 날짜가 서로 다른 시차의 예측에 반복 포함된다. 독립적인 공항–일 표본 수로 해석하지 않는다. 임계값과의 수치 동률은 1e-8 운항량의 허용오차로 처리했다.

## 3. P80/P90/P95 민감도

아래 비율은 0–1 척도다. 모든 구조·방법·시차별 원표는 `event_metrics.csv`, 공항별 원표는 `airport_event_metrics.csv`에 있다.

'''+table(sensitivity)+'''

## 4. 공항별 이득과 손실

각 계층구조의 MinT-S와 동일한 base 공항 예측을 비교했다. WAPE 차이의 절댓값이 1e-8%p 이하이면 동일로 분류했다.

'''+table(pd.DataFrame(effects))+'''

## 5. 검증과 논문 반영 범위

- 16개 모형×계층구조 조합 모두에서 2022년 48개 h=1 오차로 보정했다. 같은 행렬을 Test의 1–28일에 적용했다.
- 기존 4계층의 보정 행렬·예측·수준별 WAPE를 재현했다. BU의 공항 예측 불변과 모든 구조의 합계 정합성을 확인했다.
- 별도 검증 코드로 사건 혼동행렬 240개, 공통 수준 WAPE, OLS 의사역행렬 표현, 저장 예측의 행렬 재생을 대조했다.
- 입력 해시와 원자료 panel 해시를 확인했다. 최초 계산에서 발견한 사건 경계값의 반올림 문제를 수정하고 전체 재실행했다. 설계 문서에 수정 이유를 남겼다.

설계: `docs/paper_ATM/atm_argument_and_experiment_protocol.md`.
실행: `scripts/run_atm_structure_and_event_experiments.py`.
독립 검증: `scripts/verify_atm_structure_events.py`.
산출: `outputs/atm_structure_events_2026-11-06/`.

이번 결과는 연구 논지를 ‘정합성 확보에 따른 수준별·조건별 정확도 변화 및 중간 계층의 기여’로 구체화한다. 원고 TeX/PDF에는 아직 새 결과를 반영하지 않았다. 기존 원고에 있는 18모형 사후 실험과 이번 보정된 4모형 추가 실험은 구분한다.
'''
    (P/'results.md').write_text(report)
    (ROOT/'docs/paper_ATM/atm_structure_event_results.md').write_text(report)
    print('Wrote results.md and docs/paper_ATM/atm_structure_event_results.md')


if __name__=='__main__':
    main()
