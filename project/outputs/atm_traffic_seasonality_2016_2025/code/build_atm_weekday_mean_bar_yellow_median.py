#!/usr/bin/env python3
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import json,hashlib,shutil
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';s=pd.read_csv(O/'data/S01a_month_profiles_mean_median.csv').sort_values('weekday');x=np.arange(7)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(7.2,4.8),layout='constrained');ax.bar(x,s['mean'],width=.55,color='#2369A0',label='Mean',zorder=3);ax.plot(x,s['median'],color='#D9A300',lw=1.5,ls='-',marker='s',ms=3.5,label='Median',zorder=5);ax.axhline(1,c='.4',lw=.7,ls=':');ax.set(title='Day-of-week pattern',xticks=x,xticklabels=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],xlim=(-.6,6.6),ylim=(.8,1.2),ylabel='Daily movements / monthly mean');ax.grid(axis='y',alpha=.12);ax.set_axisbelow(True);ax.legend(loc='lower left',frameon=True,framealpha=.88,edgecolor='none',fontsize=9)
name='weekday_mean_bar_yellow_median_no_ci'
for ext in ['png','pdf']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
plt.close(fig);shutil.copyfile(__file__,O/'code'/Path(__file__).name)
p=O/'manifest.json';m=json.loads(p.read_text());m['artifacts']=[dict(path=str(f.resolve()),sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in sorted(O.rglob('*')) if f.is_file() and f.name!='manifest.json'];p.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
