#!/usr/bin/env python3
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import hashlib,json,shutil
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42})
names=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'];colors=['#0072B2','#56B4E9','#009E73','#E69F00','#D55E00','#CC79A7','#666666']
handles=[Line2D([0],[0],color=c,lw=1.5,marker='o',ms=4,ls='--' if i>=5 else '-',label=n) for i,(n,c) in enumerate(zip(names,colors))]
fig=plt.figure(figsize=(9,.65));fig.legend(handles=handles,loc='center',ncol=7,frameon=False)
for ext in ['png','pdf']:fig.savefig(O/ext/f'S01a_weekday_legend_only.{ext}',bbox_inches='tight',pad_inches=.08,**({'dpi':240} if ext=='png' else {}))
plt.close(fig);shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=O/'manifest.json';m=json.loads(p.read_text());m['artifacts']=[dict(path=str(f.resolve()),sha256=sha(f)) for f in sorted(O.rglob('*')) if f.is_file() and f.name!='manifest.json'];p.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
