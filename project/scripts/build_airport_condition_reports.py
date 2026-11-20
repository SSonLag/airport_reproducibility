#!/usr/bin/env python3
"""Build two evidence-backed Notion-ready reports from saved analysis CSVs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'outputs/airport_conditions_2026-11-05'


def table(df,cols=None):
    df=df[cols].copy() if cols else df.copy()
    def fmt(x):
        if isinstance(x,(float,np.floating)):
            if pd.isna(x):return '—'
            if abs(x)<.0005:x=0.
            return f'{x:.3f}'
        return str(x).replace('|','\\|')
    return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))+'\n'


def read(name):return pd.read_csv(P/(name+'.csv'))


def main():
    level=read('level_metrics');nodes=read('node_effects');summary=read('airport_effect_summary')
    groups=read('feature_groups');ops=read('operational_conditions');weeks=read('weekly_totals')
    ci=read('bootstrap_intervals');corr=read('feature_correlations')
    primary=level[level.study.eq('corrected_4')&level.level.eq('airport')]
    core=primary.pivot(index='model',columns='method',values='wape_pct').reset_index()
    core=core[['model','Base','Bottom-Up','OLS','WLS','MinT-S']]
    effect=summary[summary.study.eq('corrected_4')&summary.method.eq('MinT-S')]
    size=groups[groups.study.eq('corrected_4')&groups.method.eq('MinT-S')&groups.feature.eq('size')]
    season=groups[groups.study.eq('corrected_4')&groups.method.eq('MinT-S')&groups.feature.eq('annual_seasonality')]
    irregular=groups[groups.study.eq('corrected_4')&groups.method.eq('MinT-S')&groups.feature.eq('irregularity')]
    op=ops[ops.study.eq('corrected_4')&ops.method.eq('MinT-S')&ops.lead.eq('all')]
    paired=ops[ops.study.eq('corrected_4')&ops.lead.eq('all')&ops.condition.eq('historic_high')&ops.method.isin(['Base','MinT-S'])]
    wk=weeks[weeks.study.eq('corrected_4')&weeks.method.eq('MinT-S')]
    sc=ci[ci.block_origins.eq(4)]
    old=level[level.study.eq('retrospective_18')&level.level.eq('airport')&level.method.isin(['Base','MinT-S'])].pivot(index='model',columns='method',values='wape_pct').reset_index()
    old['delta_pp']=old['MinT-S']-old.Base
    olds=summary[summary.study.eq('retrospective_18')&summary.method.eq('MinT-S')]
    old=old.merge(olds[['model','improved_airports','worsened_airports']],on='model')
    body=f'''정리일: <date start="2026-11-05" />. 저장 예측에 대한 새 사후 분석을 실행했다. 예측모형 재학습·추론·보정행렬 재추정은 하지 않았다.

## 1. 범위와 핵심 결과

주 분석은 Test 누출을 수정한 대표 4개 모형의 원형 Base와 고정 보정 결과다. History 잔차나 경제정보를 붙이지 않은 base 정보조건만 사용했다. 기존 18개 모형·11개 보정 결과도 별도로 분석했지만 Test 통계량 적합 기반의 참고 결과로 분리한다. CLES·SAS·Oracle·Test-best 등 선택기법은 제외했다.

- DLinear+MinT-S는 전체 WAPE 7.344→7.101%로 개선됐지만 21/71개 공항에서 악화했다. 평균 개선이 모든 공항의 개선을 뜻하지 않는다.
- DLinear의 고운항량 조건 ΔWAPE는 −1.330%p, 나머지 조건은 −0.098%p다. 전체 개선 −0.243%p보다 고운항량 조건 개선이 크다.
- OLinear+MinT-S는 WAPE 8.482→8.582%로 소폭 악화했지만 과소예측 성분은 줄고 과대예측 성분은 늘었다. 운영상 해석에는 오차 방향이 필요하다.
- ResNet-18은 26.337→22.252%로 개선됐지만 절대 오차 수준과 고운항량일 실패는 여전히 크다. 기존 Test 적합 실험에서의 ResNet-18 악화와 같은 예측을 비교한 결과가 아니다.
- 공항 특성과 보정 효과의 관계는 모형마다 다르다. 보편적인 공항 유형별 적용 규칙으로 해석하지 않는다.

## 2. 분석 자료와 정의

| 항목 | 정의 |
| --- | --- |
| 주 분석 | prospective_2026-11-04의 Seasonal-364·DLinear·OLinear·ResNet-18 |
| 참고 분석 | resnet_extension_cuda_2026-11-02의 전체 18개 모형 |
| 주 분석 방법 | Base·BU·OLS·WLS·MinT-S |
| 참고 분석 방법 | Base와 11개 고정 보정; Test-best 제외 |
| 평가 단위 | 원점 166개 × 28일 × 71개 공항 = 330,008개 발행 예측 |
| 실제 날짜 범위 | 주 분석 2023-01-02–2026-03-29; 참고 분석 2023-01-01–2026-03-28 |
| ΔWAPE | 보정−Base, %p; 음수 개선 |
| 특성 그룹 | 공항별 특성의 3분위, 보통 24/23/24개 |
| 공항 규모 | 2016–2021 평균 운항량; 경계 168.225·401.358회/일 |
| 계절성 | 2018–2019 추세+월+요일 회귀의 월/요일 효과 범위 ÷ 공항 평균 |
| 불규칙성 | 같은 회귀의 잔차 표준편차 ÷ 공항 평균 |
| 국가 동조성 | 자신을 제외한 국가 표본 공항 합계와 계절·추세 제거 잔차 상관 |
| 국가 내 비중 | 2018–2019 소속 국가의 표본 공항 운항량 중 해당 공항 비중 |

특성 산출은 Test 이전 자료만 사용한다. 2018–2019는 코로나 수준 변화가 정규 계절성·불규칙성과 섞이는 것을 줄이기 위한 기술적 기준이다. 이 정의 역시 이미 관찰한 Test에 대해 이번에 정한 것이므로 탐색적 분석이다. 기간 선택의 민감도는 아직 실행하지 않았다. 국가 내 공항이 하나뿐인 경우 동조성은 정의하지 않으며 16개 공항이 해당한다. 동조성 유효 표본은 55개다.

## 3. 전체 정확도와 공항별 효과

단위 WAPE(%). 모든 방법은 사전 추정된 고정 보정이며 이 표에서 최적 방법을 다시 선택하지 않는다.

{table(core)}

MinT-S 대비 공항 수와 개별 공항 ΔWAPE 분포:

{table(effect,['model','improved_airports','worsened_airports','unchanged_airports','median_delta_pp','q25_delta_pp','q75_delta_pp'])}

Base와 BU는 공항 예측이 동일하다. Seasonal-364는 기본 예측이 이미 정합적이므로 투영 보정 뒤 유지된다. 이 경우 수치 오차 10⁻⁸%p 이내는 변화 없음으로 집계했다.

## 4. 공항 특성별 결과

### 4.1 규모

그룹별 pooled ΔWAPE와 악화 공항 수다. pooled 수치는 운항량 비중을 반영하므로 개별 공항 효과의 단순 평균과 다르다.

{table(size,['model','group','airports','delta_wape_pp','airport_delta_median_pp','worsened_airports','traffic_share_pct'])}

DLinear는 세 규모에서 pooled WAPE가 개선됐지만 소형 24개 중 12개는 악화했다. OLinear는 모든 규모 그룹에서 pooled WAPE가 소폭 높아졌다. ResNet-18은 대형 그룹 개선이 가장 컸으나 최종 절대 오차는 여전히 높다.

### 4.2 연간 계절성

{table(season,['model','group','airports','delta_wape_pp','worsened_airports'])}

DLinear는 높은 연간 계절성 그룹에서 개선 폭이 크다. OLinear는 높은 그룹에서 +0.547%p 악화하고 중간 그룹에서 −0.192%p 개선한다. 계절성이 강하면 모든 모형에 보정이 유리하다는 결론은 성립하지 않는다.

### 4.3 불규칙성

{table(irregular,['model','group','airports','delta_wape_pp','worsened_airports'])}

ResNet-18은 불규칙성 낮음 그룹 −5.310%p, 높음 그룹 −1.110%p로 개선 폭이 다르다. 높음 그룹에서는 24개 중 11개 공항이 악화한다. DLinear는 단조로운 관계를 보이지 않는다.

### 4.4 모든 특성과 ΔWAPE의 순위상관

음의 상관은 특성이 클수록 ΔWAPE가 작아지는 방향이다. 기술통계이며 p값이나 인과적 효과로 제시하지 않는다. 특성 간 상관과 국가별 군집은 통제하지 않았다.

{table(corr[corr.study.eq('corrected_4')&corr.method.eq('MinT-S')&corr.model.ne('seasonal_naive_364')],['model','feature','airports','spearman_rho'])}

OLinear는 국가 동조성과 ΔWAPE 사이 −0.381의 관계가 관찰되지만, DLinear는 −0.200, ResNet-18은 +0.173이다. 공통 규칙으로 일반화하지 않는다. 주간 계절성·국가 비중의 그룹별 전체 결과도 feature_groups.csv에 저장했다.

## 5. 운영 관점: 고운항량일과 오차 방향

고운항량일은 공항별 2018–2019 실제 운항량의 P90을 초과하는 실제 대상일이다. 예측 당시 알고 있던 사건이 아니라 사후 평가 조건이다. 주 분석의 고유 공항-날짜 83,993개 중 10,404개(12.387%)가 해당한다. 과거 P90을 적용했으므로 Test의 정확히 상위 10%가 아니다. 발행 예측 기준 비율은 12.504%다.

과소예측 성분=100×Σmax(y−ŷ,0)/Σy, 과대예측 성분=100×Σmax(ŷ−y,0)/Σy이며 합계가 WAPE다. 모두 같은 조건 내 실제 운항량 합계를 분모로 쓴다.

{table(op,['model','condition','wape_pct','delta_wape_pp','base_under_pct','under_pct','over_pct'])}

DLinear 고운항량 조건의 과소예측은 7.401→5.132%, 과대예측은 0.459→1.397%로 변했다. 과소예측 감소와 과대예측 증가가 함께 존재한다. OLinear도 전체 과소예측은 6.463→5.798%로 줄었지만 과대예측이 2.019→2.784%로 늘어 WAPE는 높아졌다.

이 지표는 준비 부족·과잉과 연결할 수 있는 오차 방향을 보여주지만, 실제 인력 부족·수용량 초과나 금전 비용을 직접 측정하지 않는다.

## 6. 큰 오차와 주간 총량

### 6.1 고운항량일의 큰 오차

큰 오차는 절대오차가 해당 공항의 2018–2019 평균 운항량의 20%를 초과하는 경우다. 이 20%는 공통 비교를 위한 기술적 기준이며 실제 운영 허용오차나 수용량 기준이 아니다. 임계값 민감도는 아직 실행하지 않았다.

{table(paired,['model','method','wape_pct','ae_p95','severe_error_pct','negative_pct'])}

DLinear는 큰 오차 빈도 20.292→16.031%, 절대오차 P95 89.246→73.977회로 낮아졌다. 반면 ResNet-18은 큰 오차 빈도가 99.954→95.272%로 줄어도 여전히 높다. 개선 폭만으로 운영에 충분하다고 결론 내릴 수 없다. 절대오차 분위수는 규모에 영향을 받으므로 정규화 P95도 operational_conditions.csv에 저장했다.

### 6.2 7일 총량 예측

각 발행 원점에서 연속 7일 실제값·예측값을 각각 합산한 뒤 WAPE를 다시 계산했다. 일별 WAPE를 평균한 값이 아니다.

{table(wk,['model','lead','wape_pct','delta_wape_pp'])}

DLinear의 22–28일 주간 총량은 MinT-S 6.277%, Base 대비 −1.010%p다. OLinear는 네 주간 구간 모두 소폭 악화한다. 주간 총량 정확도는 주간 자원 계획의 참고 정보이며 시간대별 피크 처리를 검증하지 않는다.

## 7. 불확실성과 한계

고정된 예측 쌍을 원점 단위 circular moving block으로 4,000회 재표집했다. 각 원점의 모든 lead와 공항을 함께 유지하고 보정행렬을 다시 적합하지 않았다. 블록 길이는 4개 원점을 기본으로 8·13개도 확인했다. 아래는 개별 95% 구간이며 동시 신뢰구간이 아니다. p값·Holm 유의성 판단은 이번 분석에서 계산하지 않았다.

{table(sc,['model','condition','delta_wape_pp','ci_low_pp','ci_high_pp'])}

DLinear 전체 개선의 구간은 블록 4개에서 [−0.446,−0.031]%p지만 13개에서는 [−0.469,+0.007]%p로 0을 포함한다. 따라서 모든 의존성 가정에서 확고한 개선이라고 표현하지 않는다. ResNet-18 전체 구간은 세 블록 길이에서 모두 음수지만, 다중비교를 통과한 인과적 개선으로 해석하지 않는다.

공항 특성 하위그룹의 CI와 고운항량/평상 조건 간 효과 차이의 직접 상호작용 CI는 계산하지 않았다. 두 점추정의 차이만으로 통계적 상호작용을 주장하지 않는다. 이번 CI는 모형·특성 정의의 사후 선택 및 학습 불확실성을 포함하지 않는다. Test는 이미 관찰된 기간이다.

## 8. 기존 18개 모형의 참고 결과

아래는 Test에서 보정 통계량을 추정한 원래 실험의 사후 결과다. 주 분석의 누출 수정 결과와 혼합하지 않는다. 전체 특성별·조건별 분석도 CSV에 별도 study로 저장했다.

{table(old)}

ResNet-18은 원래 실험에서 +17.798%p 악화하지만 재실험에서는 −4.085%p 개선한다. 기본모형·학습 절차·원점·공분산 규칙이 함께 바뀌었으므로 이를 누출 수정 하나의 효과로 해석하지 않는다. ResNet-50은 수정된 4개 모형 재실험에 포함되지 않았다.

## 9. 실행·검증·남은 범위

- 18개 원래 모형의 216조건과 수정 4개 모형의 20조건, 총 236조건을 분석했다.
- 실제값과 원자료 날짜·노드 정렬, BU 공항 예측 동일성, 저장 WAPE 재현, WAPE=과소+과대 성분을 확인했다.
- 분석 전후 22개 입력 예측 파일 SHA-256이 동일하다. 기존 예측·모형·보정행렬을 변경하지 않았다.
- 공항별 16,756행, 특성 그룹별 4,484행, 운영 조건별 3,540행, 주간 총량 944행을 저장했다.
- 이번 분석은 지연·수용량 자료를 사용하지 않았다. 고운항량을 실제 혼잡과 동일시하지 않는다.
- 2계층·3계층·4계층 보정 재실험은 하지 않았다. 현재 RQ2는 고정된 4계층에서 보정 효과를 비교하는 범위다.

## 10. 재현 자료

실행 스크립트: scripts/analyze_airport_operational_conditions.py

결과 경로: outputs/airport_conditions_2026-11-05/

- airport_features.csv·feature_definitions.csv: 과거 특성·그룹 경계.
- node_effects.csv·airport_effect_summary.csv: 공항별 성능·개선/악화 분포.
- feature_groups.csv·feature_correlations.csv: 모든 특성과 고정 방법의 분석.
- operational_conditions.csv·weekly_totals.csv: 조건별·시차별·주간 총량.
- bootstrap_intervals.csv: 블록 길이별 개별 CI.
- high_day_prevalence.csv: 날짜 중복 제거 전후 고운항량 비율.
- conditions_overview.png·conditions_overview.pdf: 분석 그림.
- analysis_manifest.json: 파일 해시·범위·검증 기록.
'''
    (P/'airport_conditions_report.md').write_text(body)
    audit=json.loads((P/'reexperiment_audit.json').read_text())
    contrast=read('reexperiment_before_after')
    cv=read('reexperiment_covariance')
    cm=level[level.study.eq('corrected_4')].pivot(index=['model','level'],columns='method',values='wape_pct').reset_index()
    chronology=read('reexperiment_chronology')
    second=f'''정리일: <date start="2026-11-05" />. 기존 실행 산출물과 코드를 읽고 재실험 이력을 정리했다. 이번 작업에서 기본 예측모형을 다시 학습하거나 보정행렬을 재추정하지 않았다.

## 1. 먼저 구분해야 할 두 문제

**문제 A — Test로 보정 통계량을 추정:** 기존 실험은 Test 잔차로 WLS 분산·MinT-S 공분산·저차원 구조를 추정하고 같은 Test에 적용했다. 고정 보정 방법만 비교해도 미래 정답이 보정 파라미터에 들어간 문제가 남는다.

**문제 B — Test WAPE로 방법 선택:** 같은 Test에서 최저 고정 방법 또는 lead별 최저 방법을 골라 같은 Test 성능을 보고했다. 선택기법 성능으로 해석하면 사후 선택 편향이 추가된다.

Base·BU·OLS처럼 Test 오차로 통계량을 적합하지 않는 조건까지 모두 같은 유형의 누출이라고 부르지는 않는다. 모형 설정을 과거 Validation에서 고르는 일반적인 절차와 Test로 방법을 고르는 절차도 구분한다.

이후 prospective 재실험은 A를 2022년 OOS 오차 추정으로 바꾸고, B의 Test-best 비교를 제거했다.

## 2. 실제 실행 이력과 완료 범위

| 실행 묶음 | 완료 범위 | Test 통계량·방법 선택 | 역할 |
| --- | --- | --- | --- |
| reexperiment_2026-11-01_converged | 16개 기본모형, 11개 보정 | Test 적합·Test-best 있음 | 원래 사후 비교, Lasso·ARIMA 수렴 보완 |
| resnet_extension_cuda_2026-11-02 | ResNet-18·50 추가, 총 18개 | 같은 Test 적합 조건 유지 | 모형 확장; 누출 수정 실험 아님 |
| all_model_economics_2026-11-02 | 여러 모형의 경제정보·잔차 확장 | 원래 사후 추정 계열 | 이후 날짜의 실행이라는 이유로 누출 수정으로 분류하지 않음 |
| prospective_2026-11-04 | Seasonal-364·DLinear·OLinear·ResNet-18, 4개 | 2022 W/P, Test-best 없음 | 누출 통제 재분석의 기본 결과 |
| information_methods_2026-11-04 | 잔차 방식은 4개, 직접 입력은 신경망 3개 | 과거 설정·2022 W/P, Test-best 없음 | Lasso·ExtraTrees·직접 입력 등의 별도 확장 |

**전체 18개 모형의 누출 수정 재실험이 완료된 것은 아니다. ResNet-50은 원래 확장에는 포함되지만 수정된 기본 재실험에는 없다.** 이번 문서의 주요 성능표는 경제정보와 잔차를 붙이지 않은 base 정보조건이다.

## 3. 누출 수정 재실험의 시간 설계

| 단계 | 기간 | 역할 |
| --- | --- | --- |
| 초기 학습 | 2016–2017 | expanding 학습의 초기 자료 |
| 과거 OOF | 2018–2020 | 당시 과거로만 학습한 월별 expanding 예측오차 |
| 내부 설정 검증 | 2021 | 기본 후보 및 잔차 확장 설정 검토 |
| 최종 기본학습 | 2021년 말까지 | 2022 추정·이후 평가에 사용할 기본모형 확정 |
| 잔차모형 학습 | 2018–2021 OOF | 잔차 확장에만 해당; 원형 Base에는 추가하지 않음 |
| 계층 보정 추정 | 2022 | 확정 파이프라인의 OOS h=1 오차로 W/P 추정 |
| 최종 평가 | 2023년 이후 | 모형·보정행렬을 고정하고 주간 발행 |

71개 공항·103개 노드, 입력 364일·예측 28일을 유지했다. 모든 28일 정답이 해당 분할 안에 들어오는 원점만 사용한다. 주간 격자를 전 기간에 걸쳐 고정하며 Test 실제 첫 정답은 2023-01-02, 마지막 정답은 2026-03-29다. 고정 모형이라도 당시까지 관측된 이력 입력은 원점마다 갱신한다. 공개시점 경제정보는 확장 실험에서만 추가한다.

설정 검증은 모형별 기본 후보 1개였다. 광범위한 기본모형 하이퍼파라미터 탐색을 완료했다고 주장하지 않는다. 잔차 추가의 α·γ 검증과 기본모형 후보 수를 구분한다.

## 4. 계층 보정에서 바뀐 점

| 항목 | 원래 18개 모형 실험 | 수정된 4개 모형 실험 |
| --- | --- | --- |
| 오차 통계량 자료 | Test 오차 | 2022 OOS 오차 |
| 공분산의 lead 처리 | 1–7·8–14·15–21·22–28일 그룹별 | h=1 공분산, 1–28일 공통 P |
| 오차 표본 수 | Test 구간을 사용 | 103차원 오차 벡터 48개 |
| 보정 방법 | 11개 | BU·OLS·WLS·MinT-S |
| Test-best·Oracle | 사후 선택 행 있음 | 제외 |
| Test 중 재적합 | Test 전체 통계량 사용 | 모형·P 고정; 입력 이력만 갱신 |

수정 실험은 W_h≈k_h W_1 근사에 따라 공통 투영행렬 P를 사용한다. shrinkage는 2022 오차에서 추정한다. 48개 표본으로 103차원 오차를 추정하므로 축소 추정이 수치적 안정성을 돕더라도 미래 성능까지 보장하지 않는다.

base 조건의 저장 진단:

{table(cv)}

조건수는 원 단위 공분산의 수치 진단으로, 값이 크다는 사실 하나만으로 구현 오류를 판단하지 않는다. 평균 편향과 음수 예측도 별도 확인할 필요가 있다.

## 5. 수정된 실험의 원형 Base 결과

공항 수준 WAPE(%). History 잔차 조건과 혼동하지 않는다.

{table(core)}

- DLinear는 MinT-S 이후 약 −0.243%p.
- OLinear는 약 +0.100%p.
- ResNet-18은 약 −4.085%p.
- Seasonal-364는 이미 정합적이므로 변화 없음.

따라서 누출을 수정한 뒤에도 보정 효과는 모형마다 다르다. 원래 18개 실험의 OLinear 4.741%와 수정 실험의 DLinear 7.101%를 같은 조건의 모델 순위처럼 나열하지 않는다.

## 6. State·Region·Europe 포함 수준별 결과

Europe은 분석 대상 71개 공항 전체의 운항량 합계다. State·Region은 해당 수준 pooled WAPE다.

{table(cm,['model','level','Base','Bottom-Up','OLS','WLS','MinT-S'])}

ResNet-18의 공항 정확도 개선이 모든 상위 수준 개선을 의미하는지는 위 표로 따로 판단한다. BU도 공항 정확도를 유지하면서 상위 수준의 WAPE를 바꾼다.

## 7. 원래 결과와 수정 결과: 직접적인 누출 효과 추정은 아님

두 실험의 동일 이름 모형을 나란히 표시한 기술적 비교다.

{table(contrast[contrast.level.eq('airport')],['model','method','old_wape_pct','corrected_wape_pct'])}

변경사항은 보정 통계량의 추정 구간뿐만이 아니다. 기본모형을 다시 학습하고 early stopping/내부 검증 절차가 바뀌었으며 공분산의 lead 규칙과 주간 원점 날짜도 달라졌다. 원래 첫·마지막 정답은 2023-01-01·2026-03-28, 수정 후에는 2023-01-02·2026-03-29다.

**따라서 위 차이를 “누출을 제거해서 WAPE가 얼마만큼 올랐다/내렸다”로 해석할 수 없다.** 이를 분리하려면 기본 예측·원점·보정 규칙을 맞춘 별도 비교가 필요하며 이번에는 실행하지 않았다.

## 8. History 및 경제정보 확장과의 구분

prospective 실험은 원형 Base 외에도 History·Timing·GDP·ESI·GDP+ESI 조건을 저장했다. 예를 들어 ResNet-18의 History WAPE 24.153→21.563%와 이 문서의 원형 Base 26.337→22.252%는 다른 예측 조건이다. OLinear도 History 8.227→8.322%와 원형 Base 8.482→8.582%를 구분한다.

information_methods에서는 Lasso·ExtraTrees 잔차 추가와 직접 입력을 실제로 완료했다. 직접 입력은 DLinear·OLinear·ResNet-18의 3개이고, Seasonal-364의 직접 입력은 없다. 직접 입력 base는 그 방식의 History 별칭이므로 이 문서의 원형 Base로 합치지 않는다.

기존 경제정보 확장의 공동 Holm 검정은 600개 비교에 2,000회 Bootstrap을 사용해 p값 해상도가 부족하다는 문제가 기록돼 있다. “유의한 비교가 없었다”를 효과 부재로 해석하지 않는다. 이번 작업은 경제정보 600개 검정을 다시 실행하지 않았다. 새 공항·운영 분석은 p값 대신 개별 CI와 블록 길이 민감도를 보고하며 기존 공동 유의성 문제를 해결했다고 주장하지 않는다.

## 9. 이번에 직접 확인한 저장 산출물

| 검사 | 결과 |
| --- | --- |
| OOF·설정검증·2022 추정·Test의 메타데이터 원점 | {audit['metadata_origins_checked']}개 검사 |
| 학습 마감일 ≤ 예측 cutoff < 첫 정답 | 검사한 메타데이터 모두 통과 |
| 2022·Test 기본모형 학습 마감 | 2021-12-31 |
| 2022 보정 메타데이터 | h=1, 48개 원점, fit_targets=2022 |
| 고정 P로 원형 Base 재적용 | 4모형×4방법=16개; 저장 예측과 최대 차이 {audit['projection_replay_max_abs']:.1f} |
| 원형 Base 보정 후 최대 합계 차이 | {audit['coherence_max_abs']:.3g} |
| 전체 18개 누출 수정 완료 여부 | 아님 |

검사는 저장 예측·행렬·학습 마감 메타데이터의 일치 확인이다. 모든 최적화 학습자료·scaler·checkpoint를 처음부터 독립 재구성한 전체 감사로 표현하지 않는다. 2023년 이후 Test는 이미 확인한 자료이므로 시간 누출을 수정해도 새로운 미사용 holdout이 되지는 않는다.

## 10. 현재 논문에 적용할 정리

1. 주 결과는 과거 구간에서 보정행렬을 추정한 수정 실험으로 제시한다.
2. 주 분석 완료 범위는 대표 4개 모형이라고 명시한다.
3. 원래 18개 결과는 사후 benchmark·진단 자료로 분리한다.
4. 모든 표에 실험 묶음·정보조건·보정 추정 구간을 함께 표시한다.
5. 선택기법과 Test-best 결과는 현재 연구 정리에서 제외한다.
6. 향후 전체 18개 확대 또는 2계층/4계층 비교는 미완료 작업으로 남긴다.

## 11. 근거와 재현 자료

- docs/feedback_aligned_protocol_2026-11-04.md: 수정 설계.
- docs/prospective_run.md: 실제 실행 절차.
- outputs/prospective_2026-11-04/completion.json·protocol.json·metrics.csv: 완료 범위와 결과.
- outputs/prospective_2026-11-04/base/*/candidate_0/*.json: 원점별 학습 마감.
- outputs/prospective_2026-11-04/reconciliation/*/complete.json·projections.npz: 추정 기간과 고정 행렬.
- outputs/information_methods_2026-11-04/completion.json: 후속 방식 확장의 완료 범위.
- scripts/audit_reexperiment_history.py: 이번 읽기 전용 검사.
- outputs/airport_conditions_2026-11-05/reexperiment_audit.json·reexperiment_chronology.csv·reexperiment_projection_audit.csv·reexperiment_before_after.csv·reexperiment_covariance.csv: 이번 확인 근거.
'''
    (P/'reexperiment_history_report.md').write_text(second)
    # A compact downloadable CSV, preserving the full report's primary evidence.
    primary.to_csv(P/'primary_level_results.csv',index=False)
    groups[groups.study.eq('corrected_4')&groups.method.eq('MinT-S')].to_csv(P/'primary_feature_groups.csv',index=False)
    ops[ops.study.eq('corrected_4')&ops.method.isin(['Base','MinT-S'])].to_csv(P/'primary_operational_results.csv',index=False)
    print(json.dumps({'reports':[len(body),len(second)],'status':'written'}))


if __name__=='__main__':main()
