#!/usr/bin/env python3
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
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
tables={k:pd.read_csv(O/'data'/f'{k}_profiles.csv') for k in ['weekday','monthly']};labels={'weekday':['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],'monthly':['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']};keys={'weekday':'weekday','monthly':'month'}
def save(fig,name):
 for ext in ['pdf','png']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
 plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
for ax,k,title in zip(axs,['weekday','monthly'],['(a) Day-of-week pattern','(b) Annual seasonal pattern']):
 t=tables[k][~tables[k].year.isin([2020,2021])];t.to_csv(O/'data'/f'{k}_profiles_excluding_2020_2021.csv',index=False);z=t.pivot(index='year',columns=keys[k],values='normalized_mean_daily_movements');v=z.to_numpy();extent=max(abs(v.min()-1),abs(v.max()-1));im=ax.imshow(v,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=1-extent,vcenter=1,vmax=1+extent));ax.set(title=title,xticks=range(len(labels[k])),xticklabels=labels[k],yticks=range(len(z)),yticklabels=z.index,ylabel='Year');cb=fig.colorbar(im,ax=ax,pad=.025,fraction=.045);cb.set_label('Mean daily movements / annual mean')
save(fig,'S04_heatmaps_excluding_2020_2021')
# Preserve individual years, separate periods rather than average across them.
fig,axs=plt.subplots(2,3,figsize=(12,6.7),layout='constrained',sharex='row')
groups=[(range(2016,2020),'2016–2019','Blues'),(range(2020,2022),'2020–2021','Reds'),(range(2022,2026),'2022–2025','Greens')]
for col,(years,title,cmap) in enumerate(groups):
 for row,k in enumerate(['weekday','monthly']):
  ax=axs[row,col]
  for y,c in zip(years,plt.get_cmap(cmap)(np.linspace(.5,.9,len(years)))):
   t=tables[k][tables[k].year==y];ax.plot(range(len(t)),t.normalized_mean_daily_movements,c=c,lw=1.6,marker='o',ms=2.8,label=str(y),ls='--' if y==2020 else '-')
  ax.axhline(1,c='.45',lw=.7,ls=':');ax.set(xticks=range(len(labels[k])),xticklabels=labels[k]);ax.grid(axis='y',alpha=.15);ax.legend(frameon=False,fontsize=8,ncol=2,loc='best')
  if row==0:ax.set_title(title)
  if col==0:ax.set_ylabel(('Day-of-week' if row==0 else 'Monthly')+' normalized mean')
  # Common limits in pre/post panels; pandemic retains its full observed range.
  if k=='weekday':ax.set_ylim(.84,1.15)
  elif col!=1:ax.set_ylim(.65,1.2)
  if k=='monthly':ax.tick_params(axis='x',rotation=45,labelsize=8)
save(fig,'S05_line_profiles_by_period')
notes=O/'figure_notes.md';s=notes.read_text();marker='## 가시성 대안';s=s.split(marker)[0].rstrip()+'''

## 가시성 대안

- **S04_heatmaps_excluding_2020_2021**: 2020·2021년을 제외한 8개 연도의 요일·월별 heatmap. 기존 연도별 정규화 수치는 그대로 유지했다. 두 패널의 색 범위는 각각의 자료 범위에 맞춰 1 중심으로 설정했다. 기존 10개 연도 heatmap과 색 농도를 직접 비교할 때는 색상 막대 범위를 확인한다.
- **S05_line_profiles_by_period**: 2016–2019 / 2020–2021 / 2022–2025로 나눈 2×3 패널. 연도별 관측값과 선을 모두 유지하면서 중첩을 줄였다. 요일 축 범위는 세 시기 모두 같다. 월별 축 범위는 2016–2019와 2022–2025가 같으며, 2020–2021은 전체 변동을 보여주는 별도 범위다.

Line chart는 시기별 분할을 우선 권장한다. 10개 선을 한 패널에 유지해야 한다면 대표 연도만 강조하고 나머지를 옅게 표시하는 방법이 있으나, 연도별 비교의 균형이 달라진다. 시기별 평균선과 최소–최대 띠는 더 간결하지만 연도별 정보가 축약되므로 이번에는 적용하지 않았다.
''';notes.write_text(s);shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
m=json.loads((O/'manifest.json').read_text());m['artifacts']=[dict(path=str(p.resolve()),sha256=sha(p)) for p in sorted(O.rglob('*')) if p.is_file() and p.name!='manifest.json'];(O/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');print('Generated S04 heatmaps and S05 period-separated line profiles.')
