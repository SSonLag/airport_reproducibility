#!/usr/bin/env python3
"""Annual median and Q1–Q3 of 12 monthly daily means, common-period normalization."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import json,hashlib,shutil
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';source=O/'data/monthly_means_all_years_full_period.csv';d=pd.read_csv(source);rows=[]
for year,z in d.groupby('year'):
 assert len(z)==12
 q=z.ratio_to_full_period_mean.quantile([.25,.5,.75]);raw=z.monthly_mean_daily_movements.quantile([.25,.5,.75]);rows.append(dict(year=int(year),months=12,q1=float(q.loc[.25]),median=float(q.loc[.5]),q3=float(q.loc[.75]),iqr=float(q.loc[.75]-q.loc[.25]),q1_daily_movements=float(raw.loc[.25]),median_daily_movements=float(raw.loc[.5]),q3_daily_movements=float(raw.loc[.75])))
s=pd.DataFrame(rows);assert len(s)==10 and (s.q1<=s['median']).all() and (s['median']<=s.q3).all();s.to_csv(O/'data/annual_median_iqr_monthly_profiles.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained');ax.vlines(s.year,s.q1,s.q3,color='#2369A0',lw=5,alpha=.35,label='Q1–Q3');ax.scatter(s.year,s['median'],color='#164B73',s=38,zorder=3,label='Median');ax.axhline(1,c='.45',ls=':',lw=.8);ax.set(xticks=s.year,xlim=(2015.5,2025.5),ylim=(0,max(s.q3)*1.12),xlabel='Year',ylabel='Monthly daily mean / 2016–2025 daily mean');ax.grid(axis='y',alpha=.15);ax.legend(loc='lower left',frameon=False)
name='annual_median_iqr_monthly_profiles_2016_2025'
for ext in ['png','pdf']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
plt.close(fig)
(O/'annual_median_iqr_notes.md').write_text('''# 연도별 중앙값과 IQR

2016–2025년 각 연도의 월별 값 12개를 동일 가중치로 요약했다. 값은 직전 단색 heatmap과 동일한 월별 일평균 운항량÷전체 10년 일평균이다. 점은 중앙값, 굵은 세로 구간은 Q1–Q3다. IQR의 폭은 Q3−Q1이다. pandas 기본 선형 보간 분위수를 사용했다.

이 구간은 연도 안에서 월별 수준이 얼마나 퍼져 있는지 보여주는 기술통계이며 신뢰구간이 아니다. 하루 단위 관측값의 사분위나 공항 간 분포를 나타내는 값과 구분한다. 월의 순서는 요약되므로 여름·겨울 중 언제 높았는지는 기존 월별 그림으로 확인한다. 2020·2021을 포함하고 원고 그림은 수정하지 않았다.

data/annual_median_iqr_monthly_profiles.csv에는 정규화 Q1·중앙값·Q3·IQR과 실제 운항량 단위의 사분위를 함께 저장했다.
''');shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=O/'manifest.json';m=json.loads(p.read_text());m['artifacts']=[dict(path=str(f.resolve()),sha256=sha(f)) for f in sorted(O.rglob('*')) if f.is_file() and f.name!='manifest.json'];p.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');print(name)
