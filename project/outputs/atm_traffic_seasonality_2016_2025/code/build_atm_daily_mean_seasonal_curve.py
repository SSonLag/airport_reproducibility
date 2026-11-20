#!/usr/bin/env python3
"""Daily calendar-aligned traffic profiles, month-labelled axis; leap days omitted."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import json,hashlib,shutil
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from matplotlib.lines import Line2D
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';d=pd.read_csv(O/'data/daily_total_2016_2025.csv',parse_dates=['date']);leap=(d.date.dt.month==2)&(d.date.dt.day==29);assert leap.sum()==3;d=d[~leap].copy();d['month_day']=d.date.dt.strftime('%m-%d');calendar=pd.date_range('2023-01-01','2023-12-31');keys=calendar.strftime('%m-%d');p=d.pivot(index='month_day',columns='year',values='total_movements').reindex(index=keys,columns=range(2016,2026));assert p.shape==(365,10) and np.isfinite(p.to_numpy()).all();p.to_csv(O/'data/daily_calendar_aligned_traffic_2016_2025.csv');mean=p.mean(axis=1);pd.DataFrame({'month_day':keys,'mean_daily_movements_equal_years':mean.to_numpy(),'years':10}).to_csv(O/'data/daily_mean_seasonal_curve_2016_2025.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False});fig,ax=plt.subplots(figsize=(12,5),layout='constrained');colors={}
for years,cmap in [(range(2016,2020),'Reds'),(range(2022,2026),'Greens')]:
 for year,c in zip(years,plt.get_cmap(cmap)(np.linspace(.45,.85,len(years)))):colors[year]=c
colors.update({2020:'#AAAAAA',2021:'#888888'});x=np.arange(365);ax.fill_between(x,0,mean.to_numpy(),color='#80A9CE',alpha=.2,lw=0,zorder=1)
for year in p.columns:ax.plot(x,p[year].to_numpy(),color=colors[year],lw=.45,alpha=.45,ls=':' if year in [2020,2021] else '-',zorder=2)
ax.plot(x,mean.to_numpy(),color='#1F5F94',lw=1.8,label='Mean across 2016–2025',zorder=4);ticks=np.flatnonzero(calendar.day==1);ax.set(xticks=ticks,xticklabels=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],xlim=(0,364),ylim=(0,p.to_numpy().max()*1.07),xlabel='Month',ylabel='Daily movements');ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'));ax.grid(axis='y',alpha=.12);ax.set_axisbelow(True);ax.legend(handles=[Line2D([0],[0],color='#1F5F94',lw=1.8,label='Daily mean across 2016–2025'),Line2D([0],[0],color='#BD6357',lw=.65,alpha=.6,label='2016–2019'),Line2D([0],[0],color='#999999',lw=.65,ls=':',label='2020–2021'),Line2D([0],[0],color='#529C65',lw=.65,alpha=.6,label='2022–2025')],frameon=False,loc='lower right',fontsize=9)
name='annual_daily_mean_seasonal_curve_with_year_background_2016_2025'
for ext in ['png','pdf']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
plt.close(fig);(O/'daily_mean_seasonal_curve_notes.md').write_text('''# 일별 교통량 계절 곡선

x축 눈금은 Jan–Dec, 실제 관측점은 365개 달력 날짜다. 얇은 선은 71개 공항의 연도별 실제 일별 운항량 합계이고 굵은 선은 같은 월·일에 대해 2016–2025년 10개 값을 동일 가중치로 평균한 것이다. 아래 영역은 0부터 평균까지 채우며 신뢰구간이 아니다. 2020·2021도 평균에 포함한다.

윤년 2016·2020·2024의 2월 29일만 제외하여 3월 이후 날짜가 어긋나지 않도록 월·일로 정렬했다. 10년×365일이 모두 존재함을 검증했다. 평활화·이동평균은 적용하지 않았다. 달력 날짜 정렬이므로 같은 위치의 관측값이 같은 요일을 뜻하지는 않는다. 일별 요일 변동과 공휴일 변동이 함께 보인다.

기존 월별 그림과 원고는 유지했다. data/daily_calendar_aligned_traffic_2016_2025.csv와 daily_mean_seasonal_curve_2016_2025.csv에 계산값을 저장했다.
''');shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
f=O/'manifest.json';m=json.loads(f.read_text());m['artifacts']=[dict(path=str(q.resolve()),sha256=sha(q)) for q in sorted(O.rglob('*')) if q.is_file() and q.name!='manifest.json'];f.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');print(name)
