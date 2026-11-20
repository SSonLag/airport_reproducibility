#!/usr/bin/env python3
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import pandas as pd,numpy as np,json,hashlib,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';d=pd.read_csv(O/'data/daily_total_2016_2025.csv');means=d.groupby(['year','month']).total_movements.mean().rename('month_mean_daily_movements');v=d.groupby(['year','month','weekday']).agg(weekday_mean_daily_movements=('total_movements','mean'),days=('total_movements','size')).join(means).reset_index();v['ratio']=v.weekday_mean_daily_movements/v.month_mean_daily_movements;assert len(v)==10*12*7;v.to_csv(O/'data/weekday_by_month_year.csv',index=False)
groups=[('All years',2016,2025),('Pre-COVID',2016,2019),('COVID',2020,2021),('Post-COVID',2022,2025)];rows=[]
for name,start,end in groups:
 z=v[v.year.between(start,end)].groupby(['month','weekday']).ratio.mean().reset_index();z['period']=name;z['start_year']=start;z['end_year']=end;rows.append(z)
s=pd.concat(rows,ignore_index=True);s.to_csv(O/'data/weekday_by_month_period.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False});names=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'];colors=['#0072B2','#56B4E9','#009E73','#E69F00','#D55E00','#CC79A7','#666666'];months=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];lo=np.floor(s.ratio.min()*100)/100-.01;hi=np.ceil(s.ratio.max()*100)/100+.01
for name,selected,size in [('S01a_weekday_by_month_all',[groups[0]],(9,4.6)),('S01a_weekday_by_month_periods',groups[1:],(13,4.2))]:
 fig,axs=plt.subplots(1,len(selected),figsize=size,layout='constrained',sharey=True,squeeze=False)
 for ax,(period,start,end) in zip(axs.flat,selected):
  for weekday,(label,c) in enumerate(zip(names,colors)):
   z=s[(s.period==period)&(s.weekday==weekday)];ax.plot(z.month,z.ratio,color=c,lw=1.5,marker='o',ms=3,label=label,ls='--' if weekday>=5 else '-')
  ax.axhline(1,c='.4',lw=.8,ls=':');ax.set(title=f'{period} ({start}–{end})',xticks=range(1,13),xticklabels=months,xlim=(.7,12.3),ylim=(lo,hi),xlabel='Month');ax.tick_params(axis='x',rotation=45);ax.grid(axis='y',alpha=.15)
 axs[0,0].set_ylabel('Weekday daily movements / monthly mean');fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=7,frameon=False,fontsize=9)
 for ext in ['pdf','png']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
 plt.close(fig)
(O/'weekday_by_month_notes.md').write_text('''# 月別ではなく曜日パターンを月軸で比較

X축은 Jan–Dec, 7개 선은 Mon–Sun이다. 각 연도·월에서 특정 요일의 일평균을 해당 연도·월 전체 일평균으로 나눈 뒤 연도 동일 가중치로 평균한다. 1은 해당 월의 평균 수준이다. 기존 연평균 정규화와 달리 월별 계절적 규모를 제거하여 월에 따라 상대적 요일 패턴이 어떻게 달라지는지 보여준다.

- S01a_weekday_by_month_all: 2016–2025 전체.
- S01a_weekday_by_month_periods: Pre-COVID / COVID / Post-COVID 비교, 공통 y축.
- 주말은 점선으로 구분했다. 신뢰구간은 추가하지 않았다.
- weekday_by_month_year.csv: 연도×월×요일 평균·관측일 수·월평균·정규화값.
- weekday_by_month_period.csv: 그림의 시기별 수치.
- 원고는 수정하지 않았다.
'''.replace('# 月別ではなく曜日パターンを月軸で比較','# 월을 x축으로 본 요일 패턴'));shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=O/'manifest.json';m=json.loads(p.read_text());m['artifacts']=[dict(path=str(f.resolve()),sha256=sha(f)) for f in sorted(O.rglob('*')) if f.is_file() and f.name!='manifest.json'];p.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');print('Created month-axis weekday profiles: all years and three periods.')
