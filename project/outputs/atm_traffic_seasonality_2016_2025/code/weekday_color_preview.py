from pathlib import Path
import os
os.environ['MPLCONFIGDIR']='/tmp/atm_seasonality_mpl'
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path('/home/stevenpark00/research/airport/outputs/atm_traffic_seasonality_2016_2025');s=pd.read_csv(O/'data/weekday_period_ranges.csv');w=pd.read_csv(O/'data/weekday_all_years_profile.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(12,4.2),layout='constrained')
for ax,palette,title in zip(axs,[['#0072B2','#D55E00','#8B6BB1'],['#808080','#D55E00','#0072B2']],['A: Blue / orange / purple','B: Grey / orange / blue']):
 for name,c in zip(['Pre-COVID','COVID','Post-COVID'],palette):
  z=s[s.period==name];ax.fill_between(z.weekday,z.minimum,z.maximum,color=c,alpha=.09,lw=0);ax.plot(z.weekday,z['mean'],color=c,alpha=.65,lw=1.4,marker='o',ms=3,label=name)
 ax.plot(w.weekday,w.mean_normalized_daily_movements,color='black',lw=2.2,marker='o',ms=3.5,label='All years (2016–2025)',zorder=5);ax.axhline(1,c='.4',ls=':',lw=.8);ax.set(title=title,xticks=range(7),xticklabels=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],xlim=(-.25,6.25),ylim=(.84,1.15),ylabel='Daily movements / annual mean');ax.legend(frameon=False,fontsize=8,loc='lower left');ax.grid(axis='y',alpha=.12)
for ext in ['png','pdf']:fig.savefig(O/ext/f'weekday_color_options.{ext}',bbox_inches='tight',**({'dpi':200} if ext=='png' else {}))
