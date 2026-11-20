#!/usr/bin/env python3
"""Combine completed random hierarchy controls, excluding SARIMA. No fitting."""
import os
os.environ['MPLCONFIGDIR']='/tmp/atm-random-summary-mpl'
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/atm_random_10models_analysis_20261112'
RUNS=[ROOT/'outputs/atm_feedback2_random_5models_R30_20261111',ROOT/'outputs/atm_feedback2_random_remaining5_R30_20261112']
ORDER=['ets_ana_weekly','ridge','lasso','xgboost','lstm','linear','nlinear','dlinear','olinear','timemixer']
LABEL=dict(zip(ORDER,['ETS','Ridge','Lasso','XGBoost','LSTM','Linear','NLinear','DLinear','OLinear','TimeMixer']))
SAVED={'2':'2_airport_europe','3-state':'3_airport_state_europe','3-region':'3_airport_region_europe','4':'4_full'}

def main():
 OUT.mkdir(exist_ok=True); tracked={}
 def track(p):
  tracked[str(p.resolve())]=hashlib.sha256(p.read_bytes()).hexdigest();return p
 metrics=[]; summaries=[]; refs=[]
 for run in RUNS:
  complete=json.loads(track(run/'random/completion.json').read_text());assert complete['status']=='complete'
  settings=complete['signature']['settings'];assert settings['repetitions']==30 and settings['seed']==20261111
  metrics.append(pd.read_csv(track(run/'random/random_metrics.csv')))
  summaries.append(pd.read_csv(track(run/'random/actual_vs_random.csv')))
  refs.append(pd.read_csv(track(run/'random/actual_hierarchy_reference.csv')))
 for repeat in range(30):
  a,b=[json.loads(track(run/'random'/f'mapping_{repeat:03}.json').read_text()) for run in RUNS]
  assert a==b,repeat
 df=pd.concat(metrics,ignore_index=True); original=pd.concat(refs,ignore_index=True)
 summary=pd.concat(summaries,ignore_index=True)
 assert set(df.model)==set(ORDER) and len(df)==2400
 assert not df.duplicated(['model','condition','structure','level','lead']).any()
 assert df.groupby(['model','structure','level']).size().eq(30).all()
 rows=[]; gains=[]; paired=[]
 for (m,k,l),g in df.groupby(['model','structure','level']):
  actual=original[(original.model==m)&(original.structure==SAVED[k])&(original.level==l)].wape_pct.iloc[0]
  saved=summary[(summary.model==m)&(summary.structure==k)&(summary.level==l)].iloc[0]
  assert np.allclose([actual,g.wape_pct.mean(),g.wape_pct.std(ddof=1)],
                     [saved.actual_wape,saved.random_mean,saved.random_sd],atol=1e-9)
  # Comparisons within numeric tolerance are explicit ties; they are descriptive counts.
  delta=g.wape_pct.to_numpy()-actual;tol=1e-8
  rows.append(dict(model=m,name=LABEL[m],structure=k,level=l,actual_wape_pct=actual,
   random_mean_wape_pct=g.wape_pct.mean(),random_sd_pp=g.wape_pct.std(ddof=1),
   random_min=g.wape_pct.min(),random_max=g.wape_pct.max(),
   actual_advantage_vs_random_mean_pp=delta.mean(),random_better_count=int((delta< -tol).sum()),
   actual_better_count=int((delta>tol).sum()),tie_count=int((abs(delta)<=tol).sum())))
 for m in ORDER:
  for level in ['airport','europe']:
   d=df[(df.model==m)&(df.level==level)].pivot(index='condition',columns='structure',values='wape_pct')
   a=original[(original.model==m)&(original.level==level)].set_index('structure').wape_pct
   for k in ['3-state','3-region','4']:
    rg=d['2']-d[k]; actual=a[SAVED['2']]-a[SAVED[k]]
    gains.append(dict(model=m,name=LABEL[m],level=level,structure=k,actual_gain_2_minus_k_pp=actual,
     random_mean_gain_2_minus_k_pp=rg.mean(),random_sd_gain_pp=rg.std(ddof=1),
     random_gain_min_pp=rg.min(),random_gain_max_pp=rg.max(),
     random_improved_count=int((rg>1e-8).sum()),random_worsened_count=int((rg< -1e-8).sum())))
  d=df[(df.model==m)&(df.structure=='4')].pivot(index='condition',columns='level',values='wape_pct')
  actual=original[(original.model==m)&(original.structure==SAVED['4'])].set_index('level').wape_pct
  both=(d.airport<actual.airport-1e-8)&(d.europe<actual.europe-1e-8)
  paired.append(dict(model=m,name=LABEL[m],random_better_at_both_count=int(both.sum())))
 combined=pd.DataFrame(rows);gain=pd.DataFrame(gains);pair=pd.DataFrame(paired)
 for name,frame in [('actual_vs_random_10models',combined),('hierarchy_gains_10models',gain),('paired_levels_4level',pair),('random_metrics_combined',df)]:
  frame.to_csv(OUT/(name+'.csv'),index=False)
 four=combined[combined.structure=='4'].set_index(['model','level'])
 lines=['# SARIMA 제외 10개 모형의 무작위 계층 결과','',
  '기존 5개와 추가 5개가 각각 30회를 완료했다. 총 300개 모형·배치 조합이다. 두 실행의 30개 매핑은 완전히 일치한다.',
  'MinT-S를 공통 사용한다. WAPE는 낮을수록 좋으며 총계는 표본 71개 공항의 합계이다.',
  '실제 우위(pp)=무작위 평균 WAPE−실제 WAPE. 양수는 실제 지리적 구성이 무작위 평균보다 좋다는 뜻이다.',
  '', '## 4계층','',
  '|모형|공항 실제|공항 무작위 평균|실제 우위(pp)|총계 실제|총계 무작위 평균|실제 우위(pp)|',
  '|---|---:|---:|---:|---:|---:|---:|']
 for m in ORDER:
  a=four.loc[(m,'airport')]; t=four.loc[(m,'europe')]
  lines.append(f'|{LABEL[m]}|{a.actual_wape_pct:.4f}|{a.random_mean_wape_pct:.4f}|{a.actual_advantage_vs_random_mean_pp:+.4f}|{t.actual_wape_pct:.4f}|{t.random_mean_wape_pct:.4f}|{t.actual_advantage_vs_random_mean_pp:+.4f}|')
 lines+=['','## 실제 4계층보다 좋은 무작위 배치 수','', '|모형|공항|총계|두 수준 모두|','|---|---:|---:|---:|']
 for m in ORDER:
  a=four.loc[(m,'airport')]; t=four.loc[(m,'europe')]; both=pair[pair.model==m].iloc[0].random_better_at_both_count
  lines.append(f'|{LABEL[m]}|{int(a.random_better_count)}/30|{int(t.random_better_count)}/30|{int(both)}/30|')
 lines+=['','## 2→4계층 개선량: 원래 기준보다 좋아졌는가','',
  '|모형|공항 실제 개선(pp)|공항 무작위 평균 개선(pp)|총계 실제 개선(pp)|총계 무작위 평균 개선(pp)|',
  '|---|---:|---:|---:|---:|']
 for m in ORDER:
  a=gain[(gain.model==m)&(gain.level=='airport')&(gain.structure=='4')].iloc[0]
  t=gain[(gain.model==m)&(gain.level=='europe')&(gain.structure=='4')].iloc[0]
  lines.append(f'|{LABEL[m]}|{a.actual_gain_2_minus_k_pp:+.4f}|{a.random_mean_gain_2_minus_k_pp:+.4f}|{t.actual_gain_2_minus_k_pp:+.4f}|{t.random_mean_gain_2_minus_k_pp:+.4f}|')
 lines+=['','## 해석 범위','',
  '- 실제 지리적 구성과 무작위 구성의 상대적 차이는 중간계층 추가 자체의 개선과 구분한다.',
  '- 반복별 공항·총계는 같은 배치로 짝지어 비교했다. 두 수준 모두 좋은 배치 수는 각 수준의 건수를 따로 더한 것이 아니다.',
  '- 무작위 평균 우위는 통계적 유의성이나 모든 배치에 대한 우위를 뜻하지 않는다. 비율은 기술적 비교이며 p값이 아니다.',
  '- 전체 11개 모형 중 SARIMA는 아직 포함하지 않는다. 전체 평균·최종 결론으로 확대하지 않는다.',
  '- 무작위 집계는 집계량·시계열 패턴·새 중간 예측을 함께 바꾼다. 지리의 순수한 인과효과로 해석하지 않는다.',
  '- 2계층은 배치와 무관하므로 순위 비교에서 제외하고 기준 예측으로만 사용했다. 동률 허용치는 1e-8 pp다.']
 lines+=['','## 주요 분석','',
  '1. 4계층에서 실제 지리적 구성이 무작위 평균보다 좋은 모형은 공항·총계 각각 8/10개다. XGBoost·NLinear는 반대다.',
  '2. 실제 4계층과 2계층을 비교하면 공항은 5/10개, 총계는 9/10개가 개선됐다. 무작위보다 낫다는 사실만으로 계층 추가가 공항 정확도를 개선한다고 말할 수 없다.',
  '3. DLinear의 공항 2→4 개선량은 0.0038 pp로 작지만 총계는 0.4604 pp다. 실제 4계층보다 좋은 무작위 배치는 공항 13/30개, 총계 2/30개로 수준별 차이가 있다.',
  '4. OLinear의 실제 4계층은 무작위 평균보다 공항 0.4092 pp, 총계 0.8093 pp 좋다. 그러나 2계층 대비 실제 공항 개선량은 -0.0017 pp다. 실제 구성의 상대적 이점과 절대 개선을 분리해야 한다.',
  '5. OLinear는 실제 3-Region이 무작위 평균보다 두 수준에서 나쁜 반면, 실제 3-State와 4계층은 좋다. 국가와 지역의 기여를 같은 것으로 다루기 어렵다.',
  '6. Ridge·DLinear의 실제 3-Region은 두 수준 모두 무작위 30개 전부보다 좋았다. Lasso는 3-State에서 실제보다 좋은 무작위 배치가 두 수준 각각 1/30개다.',
  '7. NLinear의 4계층은 무작위 30개 모두 실제보다 두 수준에서 좋다. 다만 무작위 평균도 공항 수준에서는 2계층보다 나쁘므로, 무작위 계층을 새로운 우수 방법으로 곧바로 제안할 근거는 아니다.',
  '8. 이러한 비교는 구조의 형태·노드 수를 고정한 재배치 대조다. 지리적 의미의 일관된 우위를 확인하기보다 예측모형·평가 수준·집계 구성과의 상호작용을 보여준다.']
 (OUT/'results_summary.md').write_text('\n'.join(lines)+'\n')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(10,5),sharey=True)
 for ax,level in zip(axes,['airport','europe']):
  q=combined[(combined.structure=='4')&(combined.level==level)].set_index('model').loc[ORDER]
  ax.barh(np.arange(len(ORDER)),q.actual_advantage_vs_random_mean_pp,color=['#287c8e' if v>0 else '#cf694b' for v in q.actual_advantage_vs_random_mean_pp])
  ax.axvline(0,color='black',linewidth=.8);ax.set_yticks(np.arange(10),[LABEL[m] for m in ORDER]);ax.invert_yaxis()
  ax.set_title('Airport' if level=='airport' else 'Sample total');ax.set_xlabel('Random mean WAPE - actual WAPE (pp)')
 fig.tight_layout();fig.savefig(OUT/'four_level_advantage.png',dpi=200);plt.close(fig)
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in tracked.items())
 (OUT/'summary_verification.json').write_text(json.dumps(dict(status='passed',models=ORDER,repetitions=30,
  mapping_matches=30,model_repeat_combinations=300,source_sha256=tracked,training_performed=False,
  manuscript_modified=False),indent=2)+'\n')
 print((OUT/'results_summary.md').read_text())
if __name__=='__main__':main()
