#!/usr/bin/env python3
"""Equal-year monthly traffic mean with filled area and thin individual-year curves."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import json,hashlib,shutil
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from matplotlib.lines import Line2D
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';m=pd.read_csv(O/'data/monthly_profiles.csv');p=m.pivot(index='month',columns='year',values='mean_daily_movements').reindex(index=range(1,13),columns=range(2016,2026));assert p.shape==(12,10) and np.isfinite(p.to_numpy()).all();mean=p.mean(axis=1);pd.DataFrame({'month':p.index,'mean_daily_movements_equal_years':mean.to_numpy(),'years':10}).to_csv(O/'data/mean_seasonal_curve_2016_2025.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False});fig,ax=plt.subplots(figsize=(10,5),layout='constrained');colors={}
for years,cmap in [(range(2016,2020),'Reds'),(range(2022,2026),'Greens')]:
 for year,c in zip(years,plt.get_cmap(cmap)(np.linspace(.45,.85,len(years)))):colors[year]=c
colors.update({2020:'#AAAAAA',2021:'#888888'})
ax.fill_between(p.index,0,mean,color='#80A9CE',alpha=.2,lw=0,zorder=1)
for year in p.columns:ax.plot(p.index,p[year],color=colors[year],lw=.65,alpha=.5,ls=':' if year in [2020,2021] else '-',zorder=2)
ax.plot(p.index,mean,color='#1F5F94',lw=2.6,label='Mean across 2016–2025',zorder=4);ax.set(xticks=range(1,13),xticklabels=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],xlim=(1,12),ylim=(0,p.to_numpy().max()*1.1),xlabel='Month',ylabel='Mean daily movements');ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'));ax.grid(axis='y',alpha=.12);ax.set_axisbelow(True)
handles=[Line2D([0],[0],color='#1F5F94',lw=2.6,label='Mean across 2016–2025'),Line2D([0],[0],color='#BD6357',lw=.65,alpha=.6,label='2016–2019'),Line2D([0],[0],color='#999999',lw=.65,ls=':',label='2020–2021'),Line2D([0],[0],color='#529C65',lw=.65,alpha=.6,label='2022–2025')];ax.legend(handles=handles,frameon=False,loc='lower right',fontsize=9)
name='annual_mean_seasonal_curve_with_year_background_2016_2025'
for ext in ['png','pdf']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
plt.close(fig);(O/'mean_seasonal_curve_notes.md').write_text('''# 평균 계절 곡선

월별 일평균 운항량에 대해 2016–2025년 10개 연도를 동일 가중치로 평균했다. 굵은 선은 평균, 옅은 영역은 평균 곡선 아래를 0까지 채운 것이다. 얇은 선은 연도별 월별 일평균이며, 2020·2021도 평균에 포함했다. 별도의 평활화는 적용하지 않았다.

음영은 신뢰구간이나 연도별 누적 기여 영역이 아니다. 각 연도의 기여 가중치는 월마다 1/10이다. 전체 날짜를 합쳐 일수로 가중한 평균과 구분하며 사용자 제시 식을 적용했다. 팬데믹 감소가 포함된 10년 평균으로 해석한다.

원본: data/monthly_profiles.csv. 평균 수치: data/mean_seasonal_curve_2016_2025.csv. 원고는 수정하지 않았다.
''');shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
f=O/'manifest.json';mf=json.loads(f.read_text());mf['artifacts']=[dict(path=str(q.resolve()),sha256=sha(q)) for q in sorted(O.rglob('*')) if q.is_file() and q.name!='manifest.json'];f.write_text(json.dumps(mf,ensure_ascii=False,indent=2)+'\n');print(name)
