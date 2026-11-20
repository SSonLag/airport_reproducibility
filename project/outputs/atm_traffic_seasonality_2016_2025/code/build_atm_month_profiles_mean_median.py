#!/usr/bin/env python3
"""Month-coloured weekday profiles with equally weighted across-month summaries."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import hashlib,json,shutil
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';source=O/'data/weekday_by_month_period.csv';s=pd.read_csv(source);s=s[s.period=='All years'];pivot=s.pivot(index='weekday',columns='month',values='ratio').reindex(index=range(7),columns=range(1,13));assert pivot.shape==(7,12) and not pivot.isna().any().any()
summary=pd.DataFrame({'weekday':range(7),'months':12,'mean':pivot.mean(axis=1).to_numpy(),'median':pivot.median(axis=1).to_numpy()});summary.to_csv(O/'data/S01a_month_profiles_mean_median.csv',index=False)
# Resample entire years jointly across all month/weekday cells.
yearly=pd.read_csv(O/'data/weekday_by_month_year.csv')
years=sorted(yearly.year.unique());assert len(years)==10
cube=np.stack([yearly[yearly.year==year].pivot(index='weekday',columns='month',values='ratio').reindex(index=range(7),columns=range(1,13)).to_numpy() for year in years])
assert np.isfinite(cube).all();assert np.allclose(cube.mean(axis=0),pivot.to_numpy())
rng=np.random.default_rng(20261118);ids=rng.integers(0,len(years),size=(20000,len(years)));draws=cube.mean(axis=2)[ids].mean(axis=1);low,high=np.quantile(draws,[.025,.975],axis=0)
summary['mean_ci_low']=low;summary['mean_ci_high']=high;summary['bootstrap_replicates']=20000;summary['bootstrap_seed']=20261118;summary.to_csv(O/'data/S01a_month_profiles_mean_median.csv',index=False)
colors=['#4A8FBD','#24689B','#94C78D','#58A65C','#287C3E','#ED8B80','#D9554D','#B52E35','#BE9973','#A47950','#85583E','#8BB9D6'];months=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(10,6.1),layout='constrained')
for month,label,c in zip(range(1,13),months,colors):ax.plot(pivot.index,pivot[month],color=c,lw=.85,marker='o',ms=3,label=label)
ax.fill_between(summary.weekday,low,high,color='#A0A0A0',alpha=.35,lw=0,label='Mean: 95% bootstrap CI',zorder=1)
ax.plot(summary.weekday,summary['mean'],color='black',lw=1.5,marker='o',ms=4,label='Mean',zorder=5)
ax.plot(summary.weekday,summary['median'],color='#555555',lw=1.5,ls='--',marker='s',ms=3.5,label='Median',zorder=6)
ax.axhline(1,color='.4',ls=':',lw=.7);ax.set(title='Day-of-week patterns by calendar month (2016–2025)',xticks=range(7),xticklabels=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],xlim=(-.25,6.25),ylabel='Weekday daily movements / monthly mean');ax.grid(axis='y',alpha=.15);fig.legend(*ax.get_legend_handles_labels(),loc='outside lower center',ncol=5,frameon=False,fontsize=9,handlelength=3)
name='S01a_month_lines_weekday_axis_mean_median'
for ext in ['pdf','png']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
plt.close(fig)
(O/'month_profiles_mean_median_notes.md').write_text('''# 월별 요일 프로필의 Mean·Median

기존 월별 선(0.85pt, 실선, 계절별 색상)을 유지했다. Mean은 검정 실선 1.5pt, Median은 짙은 회색 점선 1.5pt로 구분했다.

각 요일에서 12개 월별 정규화 프로필의 단순평균과 중앙값을 계산했다. 모든 월을 동일 가중치로 반영한다. 월별 프로필은 각 연도·월의 요일별 일평균을 해당 연도·월 일평균으로 정규화한 뒤 2016–2025년을 동일 가중치로 평균한 값이다. 일별 원자료 전체의 평균·중앙값과는 집계 단위가 다르다.

Mean의 옅은 회색 띠는 연도 단위 percentile bootstrap 95% 개별 구간이다. 10개 연도를 복원추출하며 각 연도의 월·요일 배열을 함께 유지했다. 재표집 20,000회, seed=20261118. 요일별 구간이며 7개 요일의 동시구간은 아니다. Median에는 구간을 붙이지 않았다. 이 구간은 연도를 교환 가능한 표본으로 취급한 근사이며, 연속 연도의 추세·자기상관을 보장하는 시계열 구간이나 미래 운항량 예측구간은 아니다.

기반 자료: data/weekday_by_month_period.csv (All years). 요약선 수치: data/S01a_month_profiles_mean_median.csv. 원고는 수정하지 않았다.
''');shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=O/'manifest.json';m=json.loads(p.read_text());m['artifacts']=[dict(path=str(f.resolve()),sha256=sha(f)) for f in sorted(O.rglob('*')) if f.is_file() and f.name!='manifest.json'];p.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');print(name)
