#!/usr/bin/env python3
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import pandas as pd,json,hashlib,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';z=pd.read_csv(O/'data/weekday_by_month_period.csv');z=z[z.period=='All years'].pivot(index='month',columns='weekday',values='ratio').reindex(index=range(1,13),columns=range(7));z.index=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];z.columns=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'];z.index.name='Month';z.to_csv(O/'data/monthly_weekday_profiles_table.csv',float_format='%.6f')
fig,ax=plt.subplots(figsize=(9,5.5));ax.axis('off');cells=[[month]+[f'{v:.3f}' for v in row] for month,row in z.iterrows()];t=ax.table(cellText=cells,colLabels=['Month']+list(z.columns),loc='center',cellLoc='center');t.auto_set_font_size(False);t.set_fontsize(11);t.scale(1,1.65)
for (i,j),cell in t.get_celld().items():
 cell.set_edgecolor('#D5D5D5');cell.set_linewidth(.5)
 if i==0:cell.set_facecolor('#EAF0F5');cell.set_text_props(weight='bold')
 elif i%2==0:cell.set_facecolor('#F7F7F7')
fig.text(.5,.04,'Weekday mean daily movements / corresponding monthly mean; 2016–2025, equal year weights.',ha='center',fontsize=9)
for ext in ['png','pdf']:fig.savefig(O/ext/f'monthly_weekday_profiles_table.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
plt.close(fig)
lines=[r'\begin{table}[htbp]',r'\centering\small',r'\caption{Monthly weekday profiles, 2016--2025. Weekday mean daily movements are divided by the corresponding year-specific monthly mean and averaged equally across years.}',r'\label{tab:monthly-weekday-profiles}',r'\begin{tabular}{lrrrrrrr}',r'\toprule','Month & '+' & '.join(z.columns)+r' \\',r'\midrule']
for month,row in z.iterrows():lines.append(month+' & '+' & '.join(f'{v:.3f}' for v in row)+r' \\')
lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}'];(O/'tex/monthly_weekday_profiles_table.tex').write_text('\n'.join(lines)+'\n');shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
f=O/'manifest.json';m=json.loads(f.read_text());m['artifacts']=[dict(path=str(p.resolve()),sha256=sha(p)) for p in sorted(O.rglob('*')) if p.is_file() and p.name!='manifest.json'];f.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');print('Created 12-by-7 monthly weekday table: PDF/PNG/CSV/TeX.')
