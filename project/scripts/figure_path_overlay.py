"""Compact paired bars and reconciled point overlays with fixed colour semantics."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/airport-matplotlib')
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def draw(front,destination):
 d=Path(destination);y=np.arange(len(front));fig,ax=plt.subplots(figsize=(8.5,max(5.0,.32*len(front)+.95)))
 for offset,base,recon,light,dark in [(-.17,'Base','Recon','#A6CEE3','#1F5A99'),(.17,'Econ','Econ+Recon','#F4A6A6','#B2182B')]:
  pos=y+offset;ax.barh(pos,front[base],height=.29,label=base,color=light,zorder=2)
  ax.scatter(front[recon],pos,s=27,color=dark,edgecolors='white',linewidths=.45,label=recon,zorder=4)
 labels=[v.Model if set(front.Freq)=={'daily'} else f'{v.Model} ({"M" if v.Freq=="monthly" else "D"})' for v in front.itertuples()]
 ax.set_yticks(y,labels,fontsize=9);ax.invert_yaxis();ax.set_xlabel('Airport Test WAPE (%)')
 ax.set_axisbelow(True);ax.xaxis.grid(True,color='#e6e6e6',linewidth=.6);ax.spines[['top','right']].set_visible(False)
 handles,labels=ax.get_legend_handles_labels();mapping=dict(zip(labels,handles));order=['Base','Recon','Econ','Econ+Recon']
 ax.legend([mapping[k] for k in order],order,ncol=4,loc='upper center',bbox_to_anchor=(.5,1.11),fontsize=9,frameon=False)
 ax.set_ylim(len(front)-.5,-.6);fig.tight_layout()
 for ext in ['pdf','png']:fig.savefig(d/f'figures/three_path_comparison.{ext}',dpi=180)
 plt.close(fig)
 audit={'bars':['Base','Econ'],'points':['Recon','Econ+Recon'],'pairs':{'Base':'Recon','Econ':'Econ+Recon'},'cases':len(front),'width_inches':8.5,'height_inches':max(5.0,.32*len(front)+.95),'values_source':'front_three_paths.csv','points_are_absolute_WAPE_not_error_bars':True}
 (d/'figure1_overlay_revision.json').write_text(json.dumps(audit,indent=2))
