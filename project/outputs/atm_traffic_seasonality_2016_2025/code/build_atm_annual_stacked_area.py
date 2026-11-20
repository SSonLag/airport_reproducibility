#!/usr/bin/env python3
"""Stack ten year-specific weekly traffic profiles on one y-axis."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import pandas as pd,numpy as np,json,hashlib,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';d=pd.read_csv(O/'data/weekly_seasonal_strips_2016_2025.csv');p=d.pivot(index='week_bin',columns='year',values='mean_daily_movements').reindex(index=range(1,53),columns=range(2016,2026));assert p.shape==(52,10) and np.isfinite(p.to_numpy()).all();p.to_csv(O/'data/annual_stacked_weekly_profiles.csv',index_label='week_bin');colors=[]
for years,cmap in [(range(2016,2020),'Reds'),(range(2020,2022),'Greys'),(range(2022,2026),'Greens')]:colors.extend(plt.get_cmap(cmap)(np.linspace(.35,.5,len(years)) if cmap=='Greys' else np.linspace(.45,.85,len(years))))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False});fig,ax=plt.subplots(figsize=(11,5.5),layout='constrained');ax.stackplot(p.index,p.to_numpy().T,labels=[str(y) for y in p.columns],colors=colors,edgecolor='white',linewidth=.4,alpha=.9);pos=(pd.date_range('2023-01-01','2023-12-01',freq='MS').dayofyear.to_numpy()-1)/7+1;ax.set(xticks=pos,xticklabels=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],xlim=(1,52),ylim=(0,None),xlabel='Month',ylabel='Sum of year-specific mean daily movements');ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'));ax.grid(axis='y',alpha=.12);ax.set_axisbelow(True);fig.legend(*ax.get_legend_handles_labels(),loc='outside lower center',ncol=10,frameon=False,fontsize=9);name='annual_seasonality_stacked_area_2016_2025'
for ext in ['png','pdf']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
plt.close(fig);(O/'annual_stacked_area_notes.md').write_text('''# 연도별 계절 프로필 누적 영역

2016–2025년 각 연도의 52개 주간 구간 일평균을 하나의 y축에 누적했다. 색상 띠의 두 경계 사이 두께가 해당 연도의 값이다. 위 경계는 대응하는 연중 구간의 10개 연도 일평균 합계이며 특정 실제 날짜의 하루 운항량이나 연간 합계가 아니다. 누적 순서는 아래부터 2016–2025다.

첫 51개 구간은 7일, 마지막은 연말까지 포함한 8일 또는 9일이며 일평균을 쓴다. 월 눈금은 비윤년 달력 기준 근사다. 기존 원고는 수정하지 않았다.
''');shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
f=O/'manifest.json';m=json.loads(f.read_text());m['artifacts']=[dict(path=str(q.resolve()),sha256=sha(q)) for q in sorted(O.rglob('*')) if q.is_file() and q.name!='manifest.json'];f.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');print(name)
