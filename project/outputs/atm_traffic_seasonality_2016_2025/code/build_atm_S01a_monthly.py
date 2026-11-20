#!/usr/bin/env python3
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import json,hashlib,shutil
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';d=pd.read_csv(O/'data/monthly_profiles.csv');months=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];p=d.pivot(index='year',columns='month',values='normalized_mean_daily_movements');p.columns=months;p.to_csv(O/'data/S01a_monthly_table.csv',float_format='%.6f')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False});fig,ax=plt.subplots(figsize=(8.5,4.8),layout='constrained')
for years,cmap in [(range(2016,2020),'Blues'),(range(2020,2022),'Reds'),(range(2022,2026),'Greens')]:
 for year,c in zip(years,plt.get_cmap(cmap)(np.linspace(.48,.9,len(years)))):
  ax.plot(range(12),p.loc[year],c=c,ls='--' if year in [2020,2021] else '-',lw=1.5,marker='o',ms=3,label=str(year))
ax.axhline(1,c='.4',lw=.8,ls=':');ax.set(xticks=range(12),xticklabels=months,xlim=(-.25,11.25),ylabel='Daily movements / annual mean',xlabel='Month');ax.grid(axis='y',alpha=.15);fig.legend(*ax.get_legend_handles_labels(),loc='outside lower center',ncol=5,frameon=False,fontsize=9)
for ext in ['pdf','png']:fig.savefig(O/ext/f'S01a_monthly_profiles.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
plt.close(fig)
lines=[r'\begin{table}[htbp]',r'\centering\scriptsize',r'\caption{Monthly mean daily movements divided by the corresponding annual mean, for the 71 sample airports.}',r'\resizebox{\linewidth}{!}{%',r'\begin{tabular}{l'+'r'*12+'}',r'\toprule','Year & '+' & '.join(months)+r' \\',r'\midrule']
for year,row in p.iterrows():lines.append(str(year)+' & '+' & '.join(f'{v:.3f}' for v in row)+r' \\')
lines += [r'\bottomrule',r'\end{tabular}}',r'\end{table}'];(O/'tex/S01a_monthly_table.tex').write_text('\n'.join(lines)+'\n');shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
f=O/'manifest.json';m=json.loads(f.read_text());m['artifacts']=[dict(path=str(p.resolve()),sha256=sha(p)) for p in sorted(O.rglob('*')) if p.is_file() and p.name!='manifest.json'];f.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');print('Created monthly plot, CSV table, and standalone TeX table.')
