#!/usr/bin/env python3
"""Ten aligned weekly area strips, common absolute traffic scale."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import json,hashlib,shutil
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';d=pd.read_csv(O/'data/daily_total_2016_2025.csv',parse_dates=['date']);d['week_bin']=np.minimum((d.date.dt.dayofyear-1)//7+1,52);rows=[]
for (year,week),z in d.groupby(['year','week_bin']):rows.append(dict(year=int(year),week_bin=int(week),start_date=z.date.min().strftime('%Y-%m-%d'),end_date=z.date.max().strftime('%Y-%m-%d'),days=len(z),mean_daily_movements=float(z.total_movements.mean()),total_movements=float(z.total_movements.sum())))
s=pd.DataFrame(rows);assert len(s)==520 and (s.groupby('year').size()==52).all() and s.days.sum()==len(d);s.to_csv(O/'data/weekly_seasonal_strips_2016_2025.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False});fig,axs=plt.subplots(10,1,figsize=(11,7),sharex=True,sharey=True,layout='constrained');top=float(s.mean_daily_movements.max()*1.12)
colors={}
for years,cmap in [(range(2016,2020),'Reds'),(range(2022,2026),'Greens')]:
 for year,c in zip(years,plt.get_cmap(cmap)(np.linspace(.48,.85,len(years)))):colors[year]=c
colors.update({2020:'#ACACAC',2021:'#909090'})
for ax,year in zip(axs,range(2016,2026)):
 z=s[s.year==year];x=z.week_bin.to_numpy();v=z.mean_daily_movements.to_numpy();ax.fill_between(x,0,v,color=colors[year],alpha=.7,lw=0);ax.plot(x,v,c=colors[year],lw=.65);ax.set(ylim=(0,top),xlim=(.5,52.5),yticks=[]);ax.spines['left'].set_visible(False);ax.spines['bottom'].set_color('#BBBBBB');ax.spines['bottom'].set_linewidth(.5);ax.text(-.025,.4,str(year),transform=ax.transAxes,ha='right',va='center');ax.tick_params(axis='x',bottom=False,labelbottom=False)
month_positions=(pd.date_range('2023-01-01','2023-12-01',freq='MS').dayofyear.to_numpy()-1)/7+1
axs[-1].set(xticks=month_positions,xticklabels=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],xlabel='Month');axs[-1].tick_params(axis='x',bottom=True,labelbottom=True)
# Scale marker in top strip; same height scale throughout.
scale=10000.;ax=axs[0];ax.plot([50.5,50.5],[0,scale],color='.25',lw=1);ax.text(49.7,scale,'10,000 movements/day',ha='right',va='bottom',fontsize=8,color='.25');name='annual_weekly_area_strips_2016_2025_common_scale'
for ext in ['png','pdf']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
plt.close(fig)
(O/'weekly_seasonal_strips_notes.md').write_text('''# 연도별 주간 Area 띠

2016–2025년, 동일한 71개 공항의 실제 일별 운항량 합계로 계산했다. 각 띠는 52개 구간의 일평균 운항량이며 모든 연도에 같은 0 기반 절대 높이 척도를 적용했다. 연도별 최대값이나 평균으로 재정규화하지 않았다. 따라서 팬데믹 기간의 낮은 운항량도 보인다. 첫 띠의 표시선은 모든 띠에서 동일한 높이인 10,000회/일이다.

가로축은 Jan–Dec로 표시한다. 눈금 위치는 비윤년 달력 기준 근사이며 구간별 정확한 날짜는 CSV에 기록했다.

## 52개 구간의 정의

연도 간 날짜 범위를 정렬하기 위해 1월 1일부터 7일씩 구간을 만들었다. 1–51번은 각각 7일, 52번은 연말 남은 날짜까지 포함한 8일(윤년 9일)이다. 마지막 구간도 합계가 아니라 일평균을 사용한다. 모든 관측일을 정확히 한 번 사용했다. 이 구간은 월요일 시작 ISO 주차와는 다르다. 각 연도의 1월 1일 요일이 달라 초기 구간에 요일 구성 차이가 생기지 않도록 첫 51개는 7개 요일을 포함한다.

연도는 위에서 아래로 2016–2025. 이전 요청의 색상 유지: 2016–2019 빨강, 2020·2021 회색, 2022–2025 초록. 10개 띠는 서로 겹치지 않는다.

CSV는 data/weekly_seasonal_strips_2016_2025.csv이며 구간 시작·종료일, 일수, 일평균 및 합계를 포함한다. 520개 구간과 날짜 총계 일치를 검증했다. 원고 그림은 변경하지 않았다.
''');shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=O/'manifest.json';m=json.loads(p.read_text());m['artifacts']=[dict(path=str(f.resolve()),sha256=sha(f)) for f in sorted(O.rglob('*')) if f.is_file() and f.name!='manifest.json'];p.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');print(name)
