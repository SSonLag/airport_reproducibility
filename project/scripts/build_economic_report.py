#!/usr/bin/env python3
"""Produce tables, figures and the checked Korean economic-experiment report."""
import os
os.environ['MPLCONFIGDIR']='/tmp/airport-matplotlib'
import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'outputs/economic_information_2026-11-02'
def table(d):
 def fmt(x):return f'{x:.4f}' if isinstance(x,(float,np.floating)) else str(x)
 return '| '+' | '.join(map(str,d.columns))+' |\n| '+' | '.join(['---']*len(d.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in d.itertuples(index=False,name=None))+'\n'
def main():
 assert json.loads((P/'verification.json').read_text())['status']=='passed'
 a=pd.read_csv(P/'accuracy.csv');g=pd.read_csv(P/'economic_gains.csv');s=pd.read_csv(P/'supplementary_analyses.csv');r=pd.read_csv(P/'seasonal_residual/accuracy.csv');rg=pd.read_csv(P/'seasonal_residual/economic_gains.csv')
 primary=g[(g.horizon=='pooled')&(g.information=='gdp_esi')].copy()
 fig,ax=plt.subplots(figsize=(9,4.2));ys=np.arange(4)
 ax.errorbar(primary.improvement_pp,ys,xerr=[primary.improvement_pp-primary.ci95_low,primary.ci95_high-primary.improvement_pp],fmt='o',capsize=4,color='#1f567d')
 ax.set_yticks(ys,[f'{x.frequency.title()} / {x.family.replace("pooled_", "")}' for x in primary.itertuples()]);ax.axvline(0,color='gray',ls='--');ax.invert_yaxis();ax.set_xlabel('WAPE(history) − WAPE(GDP + ESI), percentage points\nPositive values favor economic information; pointwise 95% block-bootstrap intervals');fig.tight_layout()
 (P/'figures').mkdir(exist_ok=True)
 for ext in ['png','pdf']:fig.savefig(P/f'figures/primary_gains.{ext}',dpi=180)
 plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=False)
 for ax,freq in zip(axs,['daily','monthly']):
  z=a[(a.frequency==freq)&(a.horizon=='pooled')].pivot(index='information',columns='family',values='wape_pct').loc[['history','gdp','gdp_esi','macro_market','country_revised','gdp_esi_30d']]
  z.plot.bar(ax=ax,color=['#427cac','#d98645'],rot=35);ax.set_title(freq.title());ax.set_ylabel('Airport WAPE (%)');ax.set_xlabel('');ax.legend(['LightGBM','Ridge'],fontsize=8)
 fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(P/f'figures/information_accuracy.{ext}',dpi=180)
 plt.close(fig)
 base=a[a.horizon=='pooled'].pivot(index=['frequency','family'],columns='information',values='wape_pct').reset_index()
 residual=r[r.horizon=='pooled'].pivot(index=['frequency','family'],columns='information',values='wape_pct').reset_index()
 supplementary=s[s.analysis.isin(['timing_control','exclude_withdrawal_carry','national_gdp_matched_coverage'])][['frequency','family','analysis','group','baseline_wape','augmented_wape','improvement_pp','ci95_low','ci95_high','origins','airports']]
 rec=pd.read_csv(P/'reconciliation_accuracy.csv');rec=rec[(rec.information.isin(['history','gdp_esi']))&(rec.method.isin(['Base','Test-best fixed','Test-best horizon']))][['frequency','family','information','method','wape_pct','best_fixed_method']]
 for name,d in [('main_pooled',base),('primary_inference',primary),('seasonal_residual_pooled',residual),('supplementary_summary',supplementary),('reconciliation_summary',rec)]:d.to_csv(P/f'{name}.csv',index=False)
 text='''# 경제정보 추가 실험 — 최종 결과와 논문 해석

작성일: 2026-11-02. 상태: 전체 40조건 실행 및 검증 완료. 기존 16개 모형 결과는 보존했다.

## 핵심 결론

이번 설계에서는 GDP·경제심리의 일관된 추가 예측력이 확인되지 않았다. 일별 pooled Ridge와 LightGBM은 GDP+ESI를 추가하면 WAPE가 악화했다. 월별 LightGBM의 개선은 0.0254%p에 그쳤고 신뢰구간이 0을 포함했다. 따라서 “경제정보를 넣으면 운항량 예측이 좋아진다”를 주장하는 논문으로 쓰기 어렵다. 발표 이력을 고려한 정보 추가 실험에서 효과가 모형·표현·시간척도에 의존하며 강한 계절 기준선을 이기지 못했다는 검증 결과로 논지를 잡는다.

## 데이터와 평가

71개 공항·27개 국가, Europe 1/지역 4/국가 27/공항 71의 103노드. 기존 FLT_TOT_1 운항 횟수와 계층을 그대로 이용했다. 계층 총합은 이 코호트의 합이며 유럽 전체 운항의 총계가 아니다. Train 2016–2021, Validation 2022, Test 2023-01–2026-03, calibration 없음. 모델은 Train에만 적합하고 Validation 공항 WAPE로 후보를 선택했다. 새로운 pooled 두 모형은 기존 16개 개별 구현과 다르다.

일별 입력 364일/예측 28일/7일 간격, Train/Val/Test origin 258/49/166. 월별은 같은 일별 실측값을 월 합으로 바꾸고 입력 12개월/예측 6개월/1개월 간격, origin 55/7/34. split 안에 전체 target window가 들어가는 공통 표본을 이용한다. 일별 Test의 마지막 평가 target은 2026-03-28, 월별은 2026-03이다. 지표는 공항 71개와 전체 origin·lead를 합친 WAPE(%). 표본 수를 103개의 독립 경제 시계열로 해석하지 않는다.

## 정보 집합과 가용성

- history: 과거 운항량·이동통계·알려진 달력·추세·노드 ID.
- gdp: ECB RTD 유로지역 GDP YoY/QoQ/관측연령, 국가 노출도와의 상호작용.
- gdp_esi: GDP + ECB RTD 경제심리 수준·변화·관측연령.
- macro_market: GDP+ESI+Brent/EURUSD 수준·변화. 시장 자료는 현재 이력에 7일 관측 지연을 주었으며 모든 수정 이력이 있는 실시간 자료는 아니다.
- country_revised: Eurostat 현재 개정 GDP에 분기말 후 120일의 가정 지연. 현재 개정치 민감도이며 실시간 국가 GDP 결과가 아니다. 25국가/61공항에서 Test 전체 커버리지를 확보했고 영국·조지아는 빠졌다.
- gdp_esi_30d: RTD 데이터베이스 기록시점 기준 buffer 14일을 30일로 확대.

RTD의 VALID_FROM/VALID_TO 이벤트를 origin 이전으로 재구성했다. 개별 원 발표시각을 완벽하게 복원한 것은 아니므로 “엄밀한 최초 발표 실시간 자료”라고 부르지 않는다. 2023년 ESI 전체 계열 철회 기간에는 마지막 비어 있지 않은 과거 snapshot을 유지하고 연령·carry flag를 기록했다. Test에서 일별 25/166, 월별 6/34 origin에 해당한다. 해당 origin 제외 민감도도 계산했다. 이 처리 수정은 경제정보 모형 적합 전에 기록했으며 이전 protocol도 보존했다.

## 주 비교 결과

단위 WAPE(%), 낮을수록 좋다.

'''+table(base)+'''
GDP+ESI 주 비교는 2모형×2시간척도 4개이며 2,000회 moving-block bootstrap과 Holm 보정을 적용했다. 개선=history WAPE−증강 WAPE(%p), 양수가 개선. 일별 block 4 origin, 월별 6 origin. 아래 CI는 개별 비교의 95% 구간이고 동시구간이 아니다. 월별 Ridge는 개별 구간이 0 미포함이어도 Holm p=0.050975이므로 5% 다중검정 기준을 통과하지 않는다.

'''+table(primary[['frequency','family','improvement_pp','ci95_low','ci95_high','bootstrap_p_two_sided','holm_p_primary_family']])+'''
## timing 대조군과 민감도

timing_only는 GDP·ESI 값과 변화만 0으로 두고 가용성 연령은 유지한 대조군이다. 국가별 GDP는 공통 커버리지 61개 공항에서 같은 baseline과 짝지었다. 국가별·공항 규모 사분위·block 4/8/13 또는 6/9/12 결과는 supplementary_analyses.csv에 보존했다. 이들 다수의 탐색 비교를 유의한 사례만 추려 확증 주장에 사용하지 않는다.

'''+table(supplementary)+'''
## 계절 잔차 모형: 사후 탐색적 강건성

초기 Test 결과를 본 뒤 추가했다. 주 비교나 사전 등록 실험으로 표현하지 않는다. 마지막 7일 반복(일별), 전년 동월(월별)을 anchor로 두고 같은 모델·grid가 잔차를 예측했다. 12조건 완료. 월별 잔차 LightGBM은 36.4041→35.8732로 개선했지만 timing_only 33.4642보다 나쁘다. 계절 단순 기준선은 일별 6.7267%, 월별 5.8690%로 모든 새 pooled 모형보다 좋다. 월별 Ridge 및 잔차 모형의 매우 큰 오차는 숨기지 않고 고정 적합·코로나 regime·pooling 설계의 실패 사례로 보고한다. 따라서 월별 경제정보의 보편적 우월성도 주장할 수 없다.

'''+table(residual)+'''
## Reconciliation: Test 적합·Test 선정의 사후 비교

요청한 대로 공분산·비중 통계량을 Test에서 추정하고 Test WAPE로 고정/lead별 방법을 골랐다. Test를 보정에 재사용했으므로 아래 수치는 배치 가능한 독립 표본외 성능이나 경제정보의 유효성 검정으로 쓰지 않는다. 40조건×14개 결과=560행. 원래 11개 보정법과 Base/고정선정/lead선정을 모두 보존했다. 일부 보정 결과는 음수가 가능하며, 보정 후 clipping으로 정합성을 훼손하지 않았다.

'''+table(rec)+'''
## 검증과 재현

40조건, Validation/Test 예측 파일 80개, WAPE/MAE/RMSE 162행, 보정 성능 560행을 독립 재계산했다. 모든 정보 조건의 실측값·평가일이 일치한다. Vintage trace 7,966개에서 기록 이벤트/참조 기간이 cutoff 이후가 아님을 확인했다. 선택된 Ridge 정규방정식 잔차 최대 1.252e-15, 보정 정합성 최대 오차 3.796e-8. 경제정보 단위 테스트 5개 통과. protocol·개정 기록·raw hash·예측·모델·전체 CSV·검증 JSON을 저장했다.

실행 순서(airport 환경):

```bash
python scripts/fetch_economic_data.py
python scripts/run_economic_experiments.py --stage all
python scripts/economic_supplement.py
python scripts/run_seasonal_residual_robustness.py
python scripts/verify_economic_experiments.py
python scripts/build_economic_report.py
```

출력: outputs/economic_information_2026-11-02/. 경제정보 코드: src/economic_data.py, src/economic_experiment.py. 공식 데이터 다운로드는 네트워크가 필요하고 EIA Excel 읽기는 xlrd가 필요하다(이번 실행은 /tmp/airport-econ-deps에 설치). 기존 forecaster 모듈과 결과를 덮어쓰지 않는다.

## 논문으로 연결할 논지

직접 운항량 문헌의 최신 연구는 스케줄·기상·네트워크를 활용하고, 경제정보의 장기적 관계는 이미 연구되어 있다. 기여는 GDP의 최초 도입이나 새 최고 성능이 아니라, 같은 데이터·모형에서 경제정보만 바꾸고 가용성·시간척도·강한 기준선·선정 편향을 함께 점검한 재현 가능한 평가에 둔다. 경제변수의 인과효과, 국가별 실시간 GDP 전체 커버리지, operational out-of-sample reconciliation은 이번 결과로 주장하지 않는다.

공식 자료: [ECB RTD](https://data.ecb.europa.eu/data/datasets/RTD/data-information), [Eurostat GDP](https://ec.europa.eu/eurostat/databrowser/product/view/namq_10_gdp), [ECB EXR](https://data.ecb.europa.eu/data/datasets/EXR), [EIA Brent](https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls). 문헌 10편의 검토 범위와 DOI는 문헌 검토 문서에 정리했다.
'''
 (P/'experiment_report.md').write_text(text)
 print('Report and figures written',P)
if __name__=='__main__':main()
