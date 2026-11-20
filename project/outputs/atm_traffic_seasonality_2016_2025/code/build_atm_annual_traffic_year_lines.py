#!/usr/bin/env python3
"""Year-specific monthly profiles with dotted pandemic-year lines."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import json,hashlib,shutil
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';d=pd.read_csv(O/'data/monthly_profiles.csv');assert len(d)==120
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False});fig,ax=plt.subplots(figsize=(9.5,5),layout='constrained');colors={}
for years,cmap in [(range(2016,2020),'Reds'),(range(2020,2022),'Greys'),(range(2022,2026),'Greens')]:
 for year,c in zip(years,plt.get_cmap(cmap)(np.linspace(.35,.5,len(years)) if cmap=='Greys' else np.linspace(.48,.9,len(years)))):colors[year]=c
for year in range(2016,2026):
 z=d[d.year==year].sort_values('month');assert len(z)==12;ax.plot(z.month,z.mean_daily_movements,color=colors[year],ls=':' if year in [2020,2021] else '-',lw=1.7,marker='o',ms=3,label=str(year))
ax.set(xticks=range(1,13),xticklabels=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],xlim=(.75,12.25),xlabel='Month',ylabel='Mean daily movements');ax.set_ylim(bottom=0);ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:,.0f}'));ax.grid(axis='y',alpha=.15);fig.legend(*ax.get_legend_handles_labels(),loc='outside lower center',ncol=5,frameon=False,fontsize=9,handlelength=3)
name='annual_seasonal_profiles_traffic_year_lines_2020_2021_dotted'
for ext in ['png','pdf']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
plt.close(fig);shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=O/'manifest.json';m=json.loads(p.read_text());m['artifacts']=[dict(path=str(f.resolve()),sha256=sha(f)) for f in sorted(O.rglob('*')) if f.is_file() and f.name!='manifest.json'];p.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');print(name)
