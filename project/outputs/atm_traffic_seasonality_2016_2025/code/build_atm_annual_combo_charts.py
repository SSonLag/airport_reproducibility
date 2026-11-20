#!/usr/bin/env python3
"""Annual seasonal profile and monthly time-path combination charts."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import json,hashlib,shutil
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';m=pd.read_csv(O/'data/monthly_profiles.csv');assert set(m.year)==set(range(2016,2026)) and len(m)==120
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
 for ext in ['png','pdf']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
 plt.close(fig)
s=m.groupby('month').normalized_mean_daily_movements.agg(['mean','median']).reset_index();s.to_csv(O/'data/annual_combo_calendar_summary.csv',index=False)
fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained');ax.bar(s.month,s['mean'],width=.6,color='#8DAADD',label='Mean across years');ax.plot(s.month,s['median'],color='#DB8B00',marker='o',lw=1.8,ms=4,label='Median across years');ax.axhline(1,color='.4',lw=.7,ls=':')
for x,v in zip(s.month,s['mean']):ax.annotate(f'{v:.2f}',(x,v),xytext=(0,5),textcoords='offset points',ha='center',fontsize=8,color='#36557D')
ax.set(xticks=range(1,13),xticklabels=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],ylabel='Daily movements / annual mean',ylim=(0,1.4),xlabel='Month');ax.grid(axis='y',alpha=.12);ax.set_axisbelow(True);ax.legend(frameon=False,loc='upper left');save(fig,'annual_combo_mean_bars_median_line')
z=m.sort_values(['year','month']).copy();z['date']=pd.to_datetime(dict(year=z.year,month=z.month,day=1));z['trailing_12_month_mean']=z.mean_daily_movements.rolling(12,min_periods=12).mean();z.to_csv(O/'data/annual_combo_monthly_time_path.csv',index=False)
fig,ax=plt.subplots(figsize=(13,4.8),layout='constrained');ax.bar(z.date,z.mean_daily_movements,width=23,color='#8DAADD',label='Monthly mean daily movements');ax.plot(z.date,z.trailing_12_month_mean,color='#DB8B00',lw=2,label='Trailing 12-month mean');ax.xaxis.set_major_locator(mdates.YearLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'));ax.set(ylabel='Daily movements',xlabel='Month',ylim=(0,z.mean_daily_movements.max()*1.15));ax.grid(axis='y',alpha=.12);ax.set_axisbelow(True);ax.legend(frameon=False,loc='lower left');save(fig,'annual_combo_monthly_bars_trailing_mean')
(O/'annual_combo_notes.md').write_text('''# 막대·선 조합형 Annual 그림

모두 2016–2025년 전체(2020·2021 포함), 동일한 71개 공항을 사용했다. 단위가 같은 값들을 한 y축에 표시했다.

## 1. 월별 계절성: annual_combo_mean_bars_median_line

x축은 Jan–Dec, 막대는 해당 월의 연도별 정규화값 10개 평균, 선은 중앙값이다. 각 정규화값은 해당 월 일평균÷해당 연도 전체 일평균이며 연도별 가중치는 같다. 계절성의 대표 모양을 간결하게 보여준다. 선은 시간 추세가 아니라 월별 중앙값이다. 연도별 차이는 이 요약 그림에서 축약된다.

## 2. 월별 추이: annual_combo_monthly_bars_trailing_mean

x축은 2016년 1월–2025년 12월이다. 막대는 각 월의 실제 일평균 운항량, 선은 직전 12개 월 일평균의 단순평균이다. 후행 평균은 현재 월을 포함하고 최초 11개월에는 표시하지 않았다. 각 월에 같은 가중치를 주므로 12개월 전체 일별 관측의 일수 가중평균과는 다르다. 팬데믹 감소와 회복을 절대 운항량으로 보여주지만, 월별 계절성만 비교하는 목적에는 첫 버전이 더 직접적이다.

원고는 수정하지 않았다. 생성 코드와 계산 CSV는 code/와 data/에 저장했다.
''');shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=O/'manifest.json';mf=json.loads(p.read_text());mf['artifacts']=[dict(path=str(p.resolve()),sha256=sha(p)) for p in sorted(O.rglob('*')) if p.is_file() and p.name!='manifest.json'];p.write_text(json.dumps(mf,ensure_ascii=False,indent=2)+'\n');print('Created two bar-line combinations, full 2016–2025.')
