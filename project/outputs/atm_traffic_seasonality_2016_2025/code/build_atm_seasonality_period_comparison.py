#!/usr/bin/env python3
"""Equal-year period means of normalized weekday profiles plus monthly heatmap."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import json,hashlib,shutil
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025'
w=pd.read_csv(O/'data/weekday_profiles.csv');m=pd.read_csv(O/'data/monthly_profiles_excluding_2020_2021.csv')
groups=[('Pre-COVID',2016,2019,'#357ba3','-','o'),('COVID',2020,2021,'#ba5147','--','s'),('Post-COVID',2022,2025,'#49885a','-','D')];rows=[]
for name,start,end,*_ in groups:
 z=w[w.year.between(start,end)]
 for weekday,g in z.groupby('weekday'):
  assert len(g)==end-start+1
  rows.append(dict(period=name,start_year=start,end_year=end,weekday=int(weekday),years=len(g),mean_normalized_daily_movements=g.normalized_mean_daily_movements.mean()))
s=pd.DataFrame(rows);s.to_csv(O/'data/weekday_period_profiles.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(11.5,4.3),layout='constrained',gridspec_kw={'width_ratios':[1,1.25]})
a=axs[0]
for name,start,end,c,ls,mk in groups:
 z=s[s.period==name];a.plot(z.weekday,z.mean_normalized_daily_movements,color=c,ls=ls,marker=mk,lw=1.8,ms=4,label=f'{name} ({start}–{end})')
a.axhline(1,c='.45',lw=.7,ls=':');a.set(title='(a) Day-of-week pattern',xticks=range(7),xticklabels=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],ylabel='Mean daily movements / annual mean');a.grid(axis='y',alpha=.15);a.legend(frameon=False,fontsize=8,loc='lower left')
z=m.pivot(index='year',columns='month',values='normalized_mean_daily_movements');v=z.to_numpy();extent=max(abs(v.min()-1),abs(v.max()-1));im=axs[1].imshow(v,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=1-extent,vcenter=1,vmax=1+extent));axs[1].set(title='(b) Annual seasonal pattern',xticks=range(12),xticklabels=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],yticks=range(len(z)),yticklabels=z.index,ylabel='Year');cb=fig.colorbar(im,ax=axs[1],pad=.025,fraction=.045);cb.set_label('Mean daily movements / annual mean')
name='S06_weekday_periods_monthly_heatmap'
for ext in ['pdf','png']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
plt.close(fig)
caption='Temporal patterns in movements at the 71 sample airports. (a) Weekday profiles averaged equally across years within Pre-COVID (2016--2019), COVID (2020--2021), and Post-COVID (2022--2025) periods. Each year-specific profile is normalized by its annual mean daily movements. (b) Monthly mean daily movements normalized by each annual mean, excluding 2020 and 2021.'
(O/'tex'/f'{name}.tex').write_text('\\begin{figure}[htbp]\n\\centering\n\\includegraphics[width=\\linewidth]{figures/'+name+'.pdf}\n\\caption{'+caption+'}\n\\label{fig:traffic-seasonality}\n\\end{figure}\n')
p=O/'figure_notes.md';t=p.read_text();t=t.split('## 시기별 요일 비교와 선택한 월별 heatmap')[0].rstrip()+'''

## 시기별 요일 비교와 선택한 월별 heatmap

**S06_weekday_periods_monthly_heatmap**: 왼쪽은 Pre-COVID(2016–2019), COVID(2020–2021), Post-COVID(2022–2025)의 요일별 평균선이다. 오른쪽은 선택한 2020·2021 제외 월별 heatmap이다.

요일 패턴은 각 연도의 요일별 일평균을 해당 연도 전체 일평균으로 나눈 뒤, 시기 내 연도들을 동일 가중치로 평균했다. 원래 운항량의 차이보다 상대적 요일 패턴을 비교한다. 팬데믹 시기의 두 연도도 각각 동일한 가중치를 갖는다. 통계 구간이나 인과 효과는 추정하지 않았다. Pre/COVID/Post는 이 그림에서 정한 달력 연도 구분이다.

기반 CSV는 data/weekday_period_profiles.csv다. 월별 그림은 기존 monthly_profiles_excluding_2020_2021.csv의 수치를 유지한다. 이 조합은 원고에 아직 삽입하지 않았다.
''';p.write_text(t);shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
f=O/'manifest.json';mf=json.loads(f.read_text());mf['artifacts']=[dict(path=str(p.resolve()),sha256=sha(p)) for p in sorted(O.rglob('*')) if p.is_file() and p.name!='manifest.json'];f.write_text(json.dumps(mf,ensure_ascii=False,indent=2)+'\n');print(name)
