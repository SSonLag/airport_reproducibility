#!/usr/bin/env python3
"""Sequential blue heatmap with a common 2016–2025 daily-mean denominator."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import pandas as pd,numpy as np,json,hashlib,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';p=O/'data/monthly_means_all_years_full_period.csv';d=pd.read_csv(p);z=d.pivot(index='year',columns='month',values='ratio_to_full_period_mean').reindex(index=range(2016,2026),columns=range(1,13));assert z.shape==(10,12) and np.isfinite(z.to_numpy()).all()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42});fig,ax=plt.subplots(figsize=(8,5.5),layout='constrained');im=ax.imshow(z,aspect='auto',cmap='Blues',vmin=0,vmax=z.to_numpy().max());ax.set(title='Monthly profiles relative to the full-period mean',xticks=range(12),xticklabels=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],yticks=range(10),yticklabels=range(2016,2026),ylabel='Year');ax.tick_params(axis='x',rotation=45);cb=fig.colorbar(im,ax=ax,pad=.025,fraction=.045);cb.set_label('Monthly daily mean / 2016–2025 daily mean');name='annual_heatmap_2016_2025_full_period_normalized_blues'
for ext in ['png','pdf']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
plt.close(fig);shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=O/'manifest.json';m=json.loads(p.read_text());m['artifacts']=[dict(path=str(f.resolve()),sha256=sha(f)) for f in sorted(O.rglob('*')) if f.is_file() and f.name!='manifest.json'];p.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');print(name)
