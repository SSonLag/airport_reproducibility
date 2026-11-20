#!/usr/bin/env python3
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import json,hashlib,shutil
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';s=pd.read_csv(O/'data/weekday_by_month_period.csv');months=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];colors=['#4A8FBD','#24689B','#94C78D','#58A65C','#287C3E','#ED8B80','#D9554D','#B52E35','#BE9973','#A47950','#85583E','#8BB9D6']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
lo=np.floor(s.ratio.min()*100)/100-.01;hi=np.ceil(s.ratio.max()*100)/100+.01
for name,groups,size in [('S01a_month_lines_weekday_axis_all',[('All years',2016,2025)],(9,5)),('S01a_month_lines_weekday_axis_periods',[('Pre-COVID',2016,2019),('COVID',2020,2021),('Post-COVID',2022,2025)],(13,4.8))]:
 fig,axs=plt.subplots(1,len(groups),figsize=size,layout='constrained',sharey=True,squeeze=False)
 for ax,(period,start,end) in zip(axs.flat,groups):
  for month,label,c in zip(range(1,13),months,colors):
   z=s[(s.period==period)&(s.month==month)].sort_values('weekday');assert len(z)==7;ax.plot(z.weekday,z.ratio,color=c,lw=.85,marker='o',ms=2.5,label=label,ls='-')
  ax.axhline(1,c='.4',lw=.8,ls=':');ax.set(title=f'{period} ({start}–{end})',xticks=range(7),xticklabels=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],xlim=(-.25,6.25),ylim=(lo,hi),xlabel='Day of week');ax.grid(axis='y',alpha=.15)
 axs[0,0].set_ylabel('Weekday daily movements / monthly mean');fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=6,frameon=False,fontsize=10,title='Calendar month',title_fontsize=10,handlelength=3,columnspacing=1.6)
 for ext in ['pdf','png']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
 plt.close(fig)
notes=O/'weekday_by_month_notes.md';notes.write_text(notes.read_text()+'\n\n## 軸の変更\n\nS01a_month_lines_weekday_axis_all / periods: x축은 Mon–Sun, 12개 선은 Jan–Dec다. 계산은 동일하며, 각 연도·월의 요일별 일평균을 해당 월 전체 일평균으로 나누고 연도 동일 가중치로 평균한다. 전체 기간 및 Pre/COVID/Post 버전을 각각 저장했다.\n'.replace('## 軸の変更','## 요청한 축과 선 구성'))
shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=O/'manifest.json';m=json.loads(p.read_text());m['artifacts']=[dict(path=str(f.resolve()),sha256=sha(f)) for f in sorted(O.rglob('*')) if f.is_file() and f.name!='manifest.json'];p.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');print('Created weekday-axis profiles with twelve month lines.')
