#!/usr/bin/env python3
"""Selected descriptive temporal-pattern figure and Section 3.1 integration."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import json,hashlib,shutil
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, SymLogNorm
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';P=R/'docs/paper_ATM_eng';w=pd.read_csv(O/'data/weekday_profiles.csv');m=pd.read_csv(O/'data/monthly_profiles.csv');s=pd.read_csv(O/'data/weekday_period_ranges.csv');all_years=w.groupby('weekday').normalized_mean_daily_movements.mean().reindex(range(7))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained',gridspec_kw={'width_ratios':[1,1.2]});a=axs[0];x=np.arange(7)
profiles=pd.read_csv(O/'data/weekday_by_month_period.csv');profiles=profiles[profiles.period=='All years']
months=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];colors=[matplotlib.colors.to_hex(c) for c in matplotlib.colors.LinearSegmentedColormap.from_list('month_blues_purples',['#377EB8','#666DB0','#9654A1'])(np.linspace(0,1,12))]
summary=pd.read_csv(O/'data/S01a_month_profiles_mean_median.csv').sort_values('weekday')
assert np.allclose(profiles.groupby('weekday').ratio.mean().to_numpy(),summary['mean'])
errors=np.vstack([summary['mean']-summary.mean_ci_low,summary.mean_ci_high-summary['mean']]);assert (errors>=0).all()
a.bar(x,summary['mean'],width=.55,color='#2369A0',label='Mean',zorder=3)
a.plot(x,summary['median'],color='#D9A300',lw=1.5,ls='-',marker='s',ms=3.5,label='Median',zorder=5)
a.axhline(1,c='.4',lw=.7,ls=':');a.set(title='(a) Day-of-week pattern',xticks=x,xticklabels=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],xlim=(-.6,6.6),ylim=(.8,1.2),ylabel='Daily movements / monthly mean');a.grid(axis='y',alpha=.12)
a.set_axisbelow(True);a.legend(loc='lower left',ncol=1,frameon=True,framealpha=.88,edgecolor='none',fontsize=7.5,handlelength=2.1,columnspacing=.9,labelspacing=.35)
z=m.pivot(index='year',columns='month',values='normalized_mean_daily_movements').reindex(index=range(2016,2026),columns=range(1,13));v=z.to_numpy();assert v.shape==(10,12) and np.isfinite(v).all();span=float(np.max(np.abs(v-1)))
im=axs[1].imshow(v-1,aspect='auto',cmap='RdBu_r',interpolation='nearest',norm=SymLogNorm(linthresh=.1,linscale=1,base=10,vmin=-span,vmax=span));axs[1].set(title='(b) Annual seasonal pattern',xticks=range(12),xticklabels=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],yticks=range(10),yticklabels=z.index,ylabel='Year')
axs[1].set_xticks(np.arange(-.5,12,1),minor=True);axs[1].set_yticks(np.arange(-.5,10,1),minor=True);axs[1].grid(which='minor',color='white',lw=.6);axs[1].tick_params(which='minor',length=0)
cb=fig.colorbar(im,ax=axs[1],pad=.025,fraction=.045,extend='neither');ratios=np.array([.2,.5,.8,.9,1,1.1,1.2,1.5,2]);ratios=ratios[(ratios>=1-span)&(ratios<=1+span)];cb.set_ticks(ratios-1);cb.set_ticklabels([f'{q:g}' for q in ratios]);cb.ax.tick_params(labelsize=7);cb.set_label('Daily movements / annual mean')

name='traffic_seasonality'
for ext in ['pdf','png']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
plt.close(fig);target=P/'figures/traffic_seasonality.pdf';shutil.copyfile(O/'pdf'/f'{name}.pdf',target)
caption='Temporal patterns in daily IFR arrivals and departures aggregated across the 71 sample airports. (a) Weekday mean daily movements divided by the corresponding year-specific monthly mean, averaged equally over 2016--2025 for each calendar month. Bars show the mean and the solid line shows the median of the 12 monthly profiles; (b) Monthly mean daily movements divided by the corresponding annual mean for 2016--2025. Colors use a symmetric-log mapping of the ratio minus one, linear within 0.1 of zero; colorbar labels show the original ratios.'
block=r'''Daily airport movements exhibit recurring day-of-week and annual seasonal patterns (Figure~\ref{fig:traffic-seasonality}). Panel (a) summarizes the mean and median of 12 monthly weekday profiles, normalized within each year and month and averaged across 2016--2025. Panel (b) shows year-specific monthly profiles for 2016--2025. The forecasting task uses a 364-day (52-week) input window to provide approximately one year of historical context with weekday alignment, followed by a 28-day (four-week) forecast horizon.

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/traffic_seasonality.pdf}
\caption{'''+caption+r'''}
\label{fig:traffic-seasonality}
\end{figure}
'''
p=P/'sections/03_experimental_design/31_hierarchical_forecasts.tex';t=p.read_text();start=t.index('% Daily airport movements') if '% Daily airport movements' in t else t.index('Daily airport movements exhibit recurring');end=t.index('\nOrigin $o$',start);t=t[:start]+block+'\n'+t[end:];p.write_text(t)
(O/'tex/traffic_seasonality.tex').write_text(block)
notes=O/'figure_notes.md';t=notes.read_text();t+='\n\n## 최종 선택 및 원고 반영\n\ntraffic_seasonality.pdf/png: 월별 요일 선 12개(계절별 색상, 얇은 실선; Mean 막대·노란 Median 선, CI 제외)과 2020·2021 포함 전체 연도 symlog 월별 heatmap을 결합했다. 요일 y축은 Daily movements / monthly mean, 월별 색상 막대는 Daily movements / annual mean, 월별 y축은 Year다. 3.1의 주석 블록을 실제 문단·그림으로 교체했다. 원본 통계 및 관측값은 유지했고 논문 전체 컴파일은 수행하지 않았다.\n';notes.write_text(t);shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
f=O/'manifest.json';mf=json.loads(f.read_text());mf['artifacts']=[dict(path=str(p.resolve()),sha256=sha(p)) for p in sorted(O.rglob('*')) if p.is_file() and p.name!='manifest.json'];mf['manuscript_files']=[dict(path=str(q),sha256=sha(q)) for q in [target,p]];f.write_text(json.dumps(mf,ensure_ascii=False,indent=2)+'\n');assert sha(target)==sha(O/'pdf/traffic_seasonality.pdf');assert p.read_text().count('\\label{fig:traffic-seasonality}')==1;print('Integrated temporal-pattern figure in Section 3.1.')
