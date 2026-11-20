#!/usr/bin/env python3
"""Standalone weekday panel: dotted monthly profiles, smaller markers."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import json,hashlib,shutil
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';profiles=pd.read_csv(O/'data/weekday_by_month_period.csv');profiles=profiles[profiles.period=='All years'];summary=pd.read_csv(O/'data/S01a_month_profiles_mean_median.csv').sort_values('weekday');assert np.allclose(profiles.groupby('weekday').ratio.mean().to_numpy(),summary['mean'])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,a=plt.subplots(figsize=(7.2,4.8),layout='constrained');months=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];cmap=matplotlib.colors.LinearSegmentedColormap.from_list('month_blues_purples',['#377EB8','#666DB0','#9654A1']);colors=cmap(np.linspace(0,1,12))
for month,label,c in zip(range(1,13),months,colors):
 z=profiles[profiles.month==month].sort_values('weekday');a.plot(z.weekday,z.ratio,color=c,lw=.85,ls=':',marker='o',ms=1.5,label=label)
a.fill_between(summary.weekday,summary.mean_ci_low,summary.mean_ci_high,color='#CB6868',alpha=.3,lw=0,label='Mean 95% CI',zorder=1)
a.plot(summary.weekday,summary['mean'],color='#A91F2B',lw=1.5,marker='o',ms=3.5,label='Mean',zorder=5)
a.plot(summary.weekday,summary['median'],color='#D85A55',lw=1.5,ls='--',marker='s',ms=3,label='Median',zorder=6)
a.axhline(1,c='.4',lw=.7,ls=':');a.set(title='Day-of-week pattern',xticks=range(7),xticklabels=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],xlim=(-.25,6.25),ylabel='Daily movements / monthly mean');a.grid(axis='y',alpha=.12);a.margins(y=.12);a.legend(loc='lower left',ncol=3,frameon=True,framealpha=.88,edgecolor='none',fontsize=8,handlelength=2.1,columnspacing=.9,labelspacing=.35)
name='weekday_month_dotted_small_markers'
for ext in ['png','pdf']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
plt.close(fig);shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=O/'manifest.json';m=json.loads(p.read_text());m['artifacts']=[dict(path=str(f.resolve()),sha256=sha(f)) for f in sorted(O.rglob('*')) if f.is_file() and f.name!='manifest.json'];p.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');print(name)
