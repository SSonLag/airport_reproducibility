#!/usr/bin/env python3
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import pandas as pd,numpy as np,json,hashlib,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';m=pd.read_csv(O/'data/monthly_profiles.csv');plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
fig,axs=plt.subplots(1,3,figsize=(17,4.8),layout='constrained');ranges=[]
for i,ax in enumerate(axs,1):
 t=m[~m.year.isin([2020,2021])] if i==1 else m;z=t.pivot(index='year',columns='month',values='normalized_mean_daily_movements');v=z.to_numpy();extent=max(abs(v.min()-1),abs(v.max()-1));lo,hi=(.7,1.3) if i==3 else (1-extent,1+extent);im=ax.imshow(v,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=lo,vcenter=1,vmax=hi));ax.set(title=['(1) Excluding 2020–2021; automatic range','(2) All years; automatic range','(3) All years; fixed range 0.7–1.3'][i-1],xticks=range(12),xticklabels=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],yticks=range(len(z)),yticklabels=z.index,ylabel='Year');ax.tick_params(axis='x',labelsize=8,rotation=45);cb=fig.colorbar(im,ax=ax,pad=.025,fraction=.045,extend='both' if i==3 else 'neither');cb.set_label('Daily movements / annual mean');ranges.append(dict(panel=i,color_min=lo,color_max=hi,data_min=float(v.min()),data_max=float(v.max())))
name='annual_heatmap_versions_1_2_3'
for ext in ['png','pdf']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
plt.close(fig);pd.DataFrame(ranges).to_csv(O/'data'/f'{name}_ranges.csv',index=False);shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=O/'manifest.json';mf=json.loads(p.read_text());mf['artifacts']=[dict(path=str(f.resolve()),sha256=sha(f)) for f in sorted(O.rglob('*')) if f.is_file() and f.name!='manifest.json'];p.write_text(json.dumps(mf,ensure_ascii=False,indent=2)+'\n');print(name)
