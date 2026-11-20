#!/usr/bin/env python3
"""Full 2016–2025 monthly daily-mean heatmaps; no per-year normalization."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import pandas as pd,numpy as np,json,hashlib,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import StrMethodFormatter
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';d=pd.read_csv(O/'data/daily_total_2016_2025.csv');m=d.groupby(['year','month']).agg(monthly_mean_daily_movements=('total_movements','mean'),days=('total_movements','size')).reset_index();assert len(m)==120 and set(m.year)==set(range(2016,2026));baseline=float(d.total_movements.mean());m['full_period_mean_daily_movements']=baseline;m['ratio_to_full_period_mean']=m.monthly_mean_daily_movements/baseline;m.to_csv(O/'data/monthly_means_all_years_full_period.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
for name,col,title,label in [('annual_heatmap_2016_2025_monthly_daily_mean','monthly_mean_daily_movements','Monthly mean daily movements (2016–2025)','Mean daily movements'),('annual_heatmap_2016_2025_full_period_normalized','ratio_to_full_period_mean','Monthly profiles relative to the full-period mean','Monthly daily mean / 2016–2025 daily mean')]:
 z=m.pivot(index='year',columns='month',values=col);fig,ax=plt.subplots(figsize=(8,5.5),layout='constrained')
 if col=='monthly_mean_daily_movements':im=ax.imshow(z,aspect='auto',cmap='YlGnBu',vmin=0,vmax=z.to_numpy().max())
 else:
  extent=max(abs(z.to_numpy().min()-1),abs(z.to_numpy().max()-1));im=ax.imshow(z,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=1-extent,vcenter=1,vmax=1+extent))
 ax.set(title=title,xticks=range(12),xticklabels=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],yticks=range(10),yticklabels=range(2016,2026),ylabel='Year');ax.tick_params(axis='x',rotation=45);cb=fig.colorbar(im,ax=ax,pad=.025,fraction=.045);cb.set_label(label)
 if col=='monthly_mean_daily_movements':cb.ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
 for ext in ['png','pdf']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
 plt.close(fig)
(O/'monthly_heatmap_full_period_notes.md').write_text(f'''# 全期間の月別平均

## 계산

2016–2025년 71개 공항의 일별 합계를 연도·월별로 평균했다. 월 운항량 총합이 아니라 월별 일평균 운항량이다. 2020·2021도 포함한다.

- annual_heatmap_2016_2025_monthly_daily_mean: 연도별 정규화 없이 절대 일평균 운항량을 표시한다.
- annual_heatmap_2016_2025_full_period_normalized: 위 값을 전체 3,653일의 공통 일평균 {baseline:,.6f}으로 나눈다. 이전의 연도별 평균 정규화와 달리 연도 간 규모 차이가 유지된다.

전체 기간 평균은 일수 가중치가 반영된 전체 일별 평균이다. 월별 정규화값을 월의 일수로 가중평균하면 1이다. 원고 그림은 변경하지 않았다. CSV: data/monthly_means_all_years_full_period.csv.
'''.replace('# 全期間の月別平均','# 전체 기간 월별 평균'));assert np.isclose(np.average(m.ratio_to_full_period_mean,weights=m.days),1);shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=O/'manifest.json';mf=json.loads(p.read_text());mf['artifacts']=[dict(path=str(f.resolve()),sha256=sha(f)) for f in sorted(O.rglob('*')) if f.is_file() and f.name!='manifest.json'];p.write_text(json.dumps(mf,ensure_ascii=False,indent=2)+'\n');print('Created full-period monthly mean heatmaps in separate files.')
