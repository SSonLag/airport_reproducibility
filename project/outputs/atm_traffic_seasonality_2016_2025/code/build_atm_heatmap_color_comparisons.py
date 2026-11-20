#!/usr/bin/env python3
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
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';m=pd.read_csv(O/'data/monthly_profiles.csv');d=pd.read_csv(O/'data/daily_total_2016_2025.csv');baseline=float(d.total_movements.mean());plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42});definitions=[]
for name,col,fixed,title,label in [('annual_heatmap_mean_daily_movements_red_blue_2016_2025','mean_daily_movements',False,'Monthly mean daily movements (2016–2025)','Mean daily movements'),('annual_heatmap_all_years_fixed_0p5_1p5','normalized_mean_daily_movements',True,'Annual seasonal pattern (2016–2025)','Monthly daily mean / annual daily mean')]:
 z=m.pivot(index='year',columns='month',values=col).reindex(index=range(2016,2026),columns=range(1,13));assert np.isfinite(z.to_numpy()).all();v=z.to_numpy()
 if fixed:lo,center,hi=.5,1.,1.5
 else:
  extent=max(abs(v.min()-baseline),abs(v.max()-baseline));lo,center,hi=baseline-extent,baseline,baseline+extent
 fig,ax=plt.subplots(figsize=(8.2,5.6),layout='constrained');im=ax.imshow(v,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=lo,vcenter=center,vmax=hi));ax.set(title=title,xticks=range(12),xticklabels=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],yticks=range(10),yticklabels=range(2016,2026),ylabel='Year');ax.tick_params(axis='x',rotation=45);cb=fig.colorbar(im,ax=ax,pad=.025,fraction=.045,extend='neither');cb.set_label(label)
 if not fixed:cb.ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
 for ext in ['png','pdf']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
 plt.close(fig);definitions.append(dict(file=name,column=col,color_min=lo,color_center=center,color_max=hi,data_min=float(v.min()),data_max=float(v.max()),below_range=int((v<lo).sum()),above_range=int((v>hi).sum())))
(O/'data/heatmap_color_comparisons_definitions.json').write_text(json.dumps(definitions,ensure_ascii=False,indent=2)+'\n');(O/'heatmap_color_comparisons_notes.md').write_text(f'''# 추가 heatmap 색상 비교

두 그림 모두 2016–2025년 전체 10개 연도를 동일한 높이로 표시한다. 2020·2021 포함, 기존 원고 그림은 유지.

1. annual_heatmap_mean_daily_movements_red_blue_2016_2025: 월별 실제 일평균에 기존 RdBu_r 색상을 적용했다. 색상 중심은 전체 기간 일평균 {baseline:,.6f}회이며 그보다 낮으면 파랑, 높으면 빨강이다. 값 전체를 포함하는 중심 대칭 범위, 정규화하지 않은 실제 단위다.
2. annual_heatmap_all_years_fixed_0p5_1p5: 월별 일평균÷해당 연도 일평균. 색 범위 0.5–1.5, 중심 1, 사각형 색상 막대다. 범위 밖 값은 양 끝 색으로 포화된다. 범위 밖 셀 개수와 실제 최솟값·최댓값은 data/heatmap_color_comparisons_definitions.json에 기록했다.

원본 수치: data/monthly_profiles.csv. CSV 수치 자체는 변경하지 않았다.
''');shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=O/'manifest.json';mf=json.loads(p.read_text());mf['artifacts']=[dict(path=str(f.resolve()),sha256=sha(f)) for f in sorted(O.rglob('*')) if f.is_file() and f.name!='manifest.json'];p.write_text(json.dumps(mf,ensure_ascii=False,indent=2)+'\n');print(json.dumps(definitions,ensure_ascii=False))
