#!/usr/bin/env python3
"""Within-year monthly profiles alongside annual traffic scale, 2016–2025."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import json,hashlib,shutil
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import StrMethodFormatter
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';m=pd.read_csv(O/'data/monthly_profiles.csv');d=pd.read_csv(O/'data/daily_total_2016_2025.csv');annual=d.groupby('year').total_movements.agg(['mean','size']).reindex(range(2016,2026));assert len(m)==120 and annual['mean'].notna().all();annual.to_csv(O/'data/annual_seasonality_volume_summary.csv',index_label='year');z=m.pivot(index='year',columns='month',values='normalized_mean_daily_movements').reindex(index=range(2016,2026),columns=range(1,13));assert np.allclose(m.groupby('year').annual_mean_daily_movements.first(),annual['mean']);v=z.to_numpy();extent=max(abs(v.min()-1),abs(v.max()-1))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig=plt.figure(figsize=(11.5,5.8),layout='constrained');gs=fig.add_gridspec(1,3,width_ratios=[3.5,.12,1.8],wspace=.1);ax=fig.add_subplot(gs[0]);cax=fig.add_subplot(gs[1]);bar=fig.add_subplot(gs[2],sharey=ax)
im=ax.imshow(v,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=1-extent,vcenter=1,vmax=1+extent));ax.set(title='(a) Within-year monthly pattern',xticks=range(12),xticklabels=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],yticks=range(10),yticklabels=range(2016,2026),ylabel='Year');ax.tick_params(axis='x',rotation=45);cb=fig.colorbar(im,cax=cax);cb.set_label('Monthly daily mean / annual daily mean')
colors=['#B36B59' if y in [2020,2021] else '#638CAE' for y in annual.index];bar.barh(range(10),annual['mean'],height=.7,color=colors);bar.set(title='(b) Annual traffic volume',xlabel='Mean daily movements',xlim=(0,annual['mean'].max()*1.25));bar.tick_params(axis='y',left=False,labelleft=False);bar.set_ylim(9.5,-.5);bar.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'));bar.grid(axis='x',alpha=.15);bar.set_axisbelow(True)
for i,value in enumerate(annual['mean']):bar.annotate(f'{value:,.0f}',(value,i),xytext=(4,0),textcoords='offset points',va='center',fontsize=9)
name='annual_seasonality_heatmap_with_volume_2016_2025'
for ext in ['png','pdf']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
plt.close(fig)
(O/'annual_seasonality_volume_notes.md').write_text('''# 年別季節性と運航規模

2016–2025년 전체 10개 연도, 같은 71개 공항을 사용했다.

(a) 각 월의 일평균을 해당 연도 전체 일평균으로 나눈 heatmap. 1을 중심으로 모든 값을 포함하는 대칭 색 범위를 사용하고, 색상 막대는 사각형이다. 연도별 월간 상대적 패턴을 비교한다.

(b) 연간 실제 일평균 운항량을 같은 연도 행에 맞춘 가로 막대. 연도 내 모든 날짜에 동일 가중치를 주므로 월 일수도 반영된다. 막대는 0부터 시작하며 2020·2021만 갈색으로 표시했다.

두 패널을 함께 읽으면 팬데믹 시기의 연간 규모 감소와 해당 연도 내 월별 변화를 구분할 수 있다. Heatmap 정규화값 1은 연도마다 다른 실제 규모를 나타낸다. 월별 패턴을 인과 효과나 안정적 계절성의 추정치로 해석하지 않는다.

Caption candidate: Monthly traffic profiles and annual traffic volume at the 71 sample airports, 2016--2025. (a) Monthly mean daily movements divided by the corresponding annual mean. (b) Annual mean daily movements, with 2020 and 2021 highlighted. Rows refer to the same years in both panels.

기반 수치: data/monthly_profiles.csv, data/annual_seasonality_volume_summary.csv. 기존 원고 그림은 수정하지 않았다.
'''.replace('# 年別季節性と運航規模','# 연도별 계절성과 운항 규모'));shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=O/'manifest.json';mf=json.loads(p.read_text());mf['artifacts']=[dict(path=str(f.resolve()),sha256=sha(f)) for f in sorted(O.rglob('*')) if f.is_file() and f.name!='manifest.json'];p.write_text(json.dumps(mf,ensure_ascii=False,indent=2)+'\n');print(name)
