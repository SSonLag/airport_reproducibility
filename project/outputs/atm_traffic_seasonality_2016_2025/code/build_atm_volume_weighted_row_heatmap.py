#!/usr/bin/env python3
"""Heatmap row heights proportional to each year's share of total movements."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import pandas as pd,numpy as np,json,hashlib,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';m=pd.read_csv(O/'data/monthly_profiles.csv');d=pd.read_csv(O/'data/daily_total_2016_2025.csv');years=np.arange(2016,2026);vol=d.groupby('year').total_movements.sum().reindex(years);share=vol/vol.sum();edges=np.r_[0,np.cumsum(share.to_numpy())];centers=(edges[:-1]+edges[1:])/2;assert np.isclose(edges[-1],1);z=m.pivot(index='year',columns='month',values='normalized_mean_daily_movements').reindex(index=years,columns=range(1,13));assert np.isfinite(z.to_numpy()).all();extent=max(abs(z.to_numpy().min()-1),abs(z.to_numpy().max()-1));pd.DataFrame({'year':years,'annual_total_movements':vol.to_numpy(),'share':share.to_numpy(),'share_pct':share.to_numpy()*100,'row_start':edges[:-1],'row_end':edges[1:]}).to_csv(O/'data/annual_volume_weighted_heatmap_rows.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42});fig,ax=plt.subplots(figsize=(8.7,6),layout='constrained');im=ax.pcolormesh(np.arange(13),edges,z.to_numpy(),cmap='RdBu_r',norm=TwoSlopeNorm(vmin=1-extent,vcenter=1,vmax=1+extent),shading='flat',edgecolors='none');ax.set(xticks=np.arange(12)+.5,xticklabels=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],yticks=centers,yticklabels=[f'{year} ({value*100:.1f}%)' for year,value in zip(years,share)],ylim=(1,0),xlim=(0,12),ylabel='Year (share of 2016–2025 total movements)');ax.tick_params(axis='x',rotation=45)
for y in edges[1:-1]:ax.axhline(y,color='white',lw=.5,alpha=.7)
cb=fig.colorbar(im,ax=ax,pad=.025,fraction=.045);cb.set_label('Monthly daily mean / annual daily mean');name='annual_seasonality_volume_weighted_row_heatmap_2016_2025'
for ext in ['png','pdf']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
plt.close(fig);(O/'volume_weighted_heatmap_notes.md').write_text('''# 연간 운항량 비율에 따른 행 높이

이전 heatmap+연간 규모 막대 그림의 heatmap을 분리하고 행 높이를 변경했다. 2016–2025년, 71개 공항.

행 높이 = 해당 연도의 전체 일별 운항량 합계 / 10년 전체 운항량 합계. 연간 일평균 비율이 아니라 실제 연간 합계 비율이므로 윤년 일수도 반영된다. 모든 행 높이의 합은 1이다. y축 괄호는 해당 비율이며 연도 라벨은 각 행 중앙에 배치했다.

색은 기존 연도별 정규화 월별 프로필: 해당 월 일평균 / 해당 연도 전체 일평균. 원본 값 전체를 포함하는 1 중심 대칭 범위와 사각형 색상 막대를 유지했다. 열 너비는 동일하며 월 일수로 바꾸지 않았다.

따라서 행 면적은 연간 운항량 비중을 나타내지만 개별 셀 면적은 그 월의 실제 운항량 비중을 나타내지 않는다. 행 높이로 연간 규모, 색으로 연도 내부 월별 패턴을 읽는다. 기존 원고 그림은 수정하지 않았다.

기반 수치: data/monthly_profiles.csv, data/daily_total_2016_2025.csv. 행 높이·정확한 비율: data/annual_volume_weighted_heatmap_rows.csv.
''');shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=O/'manifest.json';mf=json.loads(p.read_text());mf['artifacts']=[dict(path=str(f.resolve()),sha256=sha(f)) for f in sorted(O.rglob('*')) if f.is_file() and f.name!='manifest.json'];p.write_text(json.dumps(mf,ensure_ascii=False,indent=2)+'\n');print(name)
