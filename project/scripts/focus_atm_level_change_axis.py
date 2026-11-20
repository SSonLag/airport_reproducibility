#!/usr/bin/env python3
"""Focus panel(a) on [-1,1]; disclose LSTM estimates and complete intervals separately."""
import os,sys
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_focus_axis_mpl');sys.dont_write_bytecode=True
from pathlib import Path
R=next(p for p in Path(__file__).resolve().parents if (p/'src/prospective_experiment.py').is_file())
import json,hashlib,re,shutil
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from PIL import Image
O=R/'outputs/atm_pipeline_artifacts';P=R/'docs/paper_ATM_eng';NAME='F01_level_changes'
MS=['ets_ana_weekly','sarima_auto_weekly','ridge','lasso','xgboost','lstm','linear','nlinear','dlinear','olinear','timemixer'];N=dict(zip(MS,['ETS','SARIMA','Ridge','Lasso','XGBoost','LSTM','Linear','NLinear','DLinear','OLinear','TimeMixer']))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ready=json.loads((O/'ARTIFACTS_READY.json').read_text());(O/'ARTIFACTS_READY.json').unlink();src=O/'data'/f'{NAME}.csv';original_hash=sha(src);d=pd.read_csv(src);individual=d[d.interval_type.eq('individual percentile')];joint=d[d.level.eq('paired contrast A')]
 assert len(individual)==22 and len(joint)==33
 others=individual[individual.model!='lstm'];assert others.low_pp.ge(-2).all() and others.high_pp.le(.5).all()
 assert individual.estimate_pp.between(-2,.5).all()
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
 fig=plt.figure(figsize=(10.6,7.1),layout='constrained');gs=fig.add_gridspec(2,2,height_ratios=[1,.18]);a=fig.add_subplot(gs[0,0]);b=fig.add_subplot(gs[0,1]);carda=fig.add_subplot(gs[1,0]);cardb=fig.add_subplot(gs[1,1]);carda.axis('off');cardb.axis('off')
 for i,m in enumerate(MS):
  for level,off,color in [('airport',-.13,'#317d93'),('europe',.13,'#8a587b')]:
   z=individual[(individual.model==m)&(individual.level==level)].iloc[0]
   a.hlines(i+off,z.low_pp,z.high_pp,color=color,lw=1.7);a.scatter(z.estimate_pp,i+off,c=color,s=18,zorder=3)
   if z.low_pp < -2:
    a.plot(-1.985,i+off,marker='<',color=color,ms=5,zorder=4)
    labeloff=-.23 if level=='airport' else .23
    a.text(-1.97,i+off+labeloff,f'Lower CI = {z.low_pp:+.6f}',ha='left',va='center',fontsize=7.5,color=color,zorder=5)
  for block,off,color,width in [(4,-.2,'#a5a5a5',1),(8,0,'#317d93',2),(13,.2,'#ce8b36',1.3)]:
   z=joint[(joint.model==m)&(joint.block==block)].iloc[0];b.hlines(i+off,z.low_pp,z.high_pp,color=color,lw=width);b.scatter(z.estimate_pp,i+off,c=color,s=13,zorder=3)
 for ax in [a,b]:ax.axvline(0,c='.35',lw=.8,zorder=0);ax.set(yticks=range(11),yticklabels=[N[m] for m in MS],ylim=(10.6,-.65));ax.grid(axis='x',alpha=.15)
 a.set(xlim=(-2,.5),xticks=[-2,-1.5,-1,-.5,0,.5],title='(a) Individual level-specific changes',xlabel='Four-level minus two-level WAPE (pp)');a.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
 a.legend(handles=[Line2D([0],[0],color=c,marker='o',label=l) for c,l in [('#317d93','Airport'),('#8a587b','Sample total')]],loc='lower left')
 b.set(title='(b) Paired contrast: simultaneous intervals',xlabel='Sample-total minus Airport change A (pp)');cardb.legend(handles=[Line2D([0],[0],color=c,lw=w,label=f'Block {block}') for c,w,block in [('#a5a5a5',1,4),('#317d93',2,8),('#ce8b36',1.3,13)]],loc='lower left',bbox_to_anchor=(0,-.37),ncol=3,frameon=False)
 z=joint[(joint.model=='linear')&(joint.block==13)].iloc[0];cardb.text(0,.94,'Linear — block 13, simultaneous 95% interval',ha='left',va='top',fontsize=8,weight='bold');cardb.text(0,.60,f'[{z.low_pp:+.6f}, {z.high_pp:+.6f}] pp; includes zero',ha='left',va='top',fontsize=8);cardb.text(0,.27,'100,000 replications; RNG seed 20261111',ha='left',va='top',fontsize=8)
 for ext in ['pdf','png']:fig.savefig(O/'figures'/ext/f'{NAME}.{ext}',bbox_inches='tight',**({'dpi':250} if ext=='png' else {}))
 plt.close(fig);dest=P/'figures/pipeline'/f'{NAME}.pdf';shutil.copyfile(O/'figures/pdf'/f'{NAME}.pdf',dest)
 caption='Four-to-two-level WAPE changes. (a) Individual 95% percentile intervals use eight-origin blocks and 4,000 replications. The axis spans -2 to 0.5 pp; left arrowheads mark truncated LSTM intervals, with their actual lower endpoints labelled as Lower CI. (b) Approximate simultaneous 95% intervals for 11 paired contrasts use 100,000 replications, RNG seed 20261111, and the indicated block lengths.'
 # Update only the matching figure caption, preserving all other current manuscript edits.
 source=P/'sections/04_results/43_intermediate_hierarchies.tex';t=source.read_text()
 def replace(m):
  block=m.group()
  if NAME+'.pdf' in block:block=re.sub(r'\\caption\{.*?\}\s*(?=\\label)',lambda _:r'\caption{'+caption.replace('%',r'\%')+'}\n',block,flags=re.S)
  return block
 source.write_text(re.sub(r'\\begin\{figure\}.*?\\end\{figure\}',replace,t,flags=re.S))
 snippet=O/'figures'/f'{NAME}.tex';t=snippet.read_text();snippet.write_text(re.sub(r'\\caption\{.*?\}\s*(?=\\label)',lambda _:r'\caption{'+caption.replace('%',r'\%')+'}\n',t,flags=re.S))
 v=json.loads((O/'validation.json').read_text());record=next(x for x in v['figure_metadata'] if x['id']==NAME);record['caption']=caption;record['display_axis_a']=[-2,.5];record['lstms_full_numeric_intervals_reported']=False;record['lstm_lower_endpoints_labelled']=True
 checks=dict(panel_a_xlim=[-2,.5],all_point_estimates_visible=True,other_models_all_intervals_within_axis=True,lstm_truncated_left_endpoints_labelled=True,panel_b_all_11_models_retained=True,statistical_data_unchanged=sha(src)==original_hash,compiled=False);assert checks['statistical_data_unchanged'];v['level_change_axis_focus']=checks;(O/'validation.json').write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');pd.DataFrame(v['figure_metadata']).to_csv(O/'captions.csv',index=False)
 # Regenerate current main-figure preview, without changing the other three figures.
 fig,axs=plt.subplots(2,2,figsize=(14,12),layout='constrained')
 for ax,name in zip(axs.flat,[NAME,'F05_calibration_sensitivity','F02_random_representative','F04_airport_distribution']):ax.imshow(plt.imread(O/'figures/png'/f'{name}.png'));ax.axis('off');ax.set_title(name)
 fig.savefig(O/'previews/main_results.png',dpi=140,bbox_inches='tight');plt.close(fig)
 with Image.open(O/'figures/png'/f'{NAME}.png') as im:im.verify()
 note='\n\n## 수준별 변화 그림의 축 범위\n\nPanel (a)의 x축은 −2~0.5 pp다. LSTM을 포함한 모든 점추정은 실제 위치에 표시한다. LSTM의 두 개별 신뢰구간은 왼쪽 범위 밖으로 이어지므로 화살표와 실제 하한값만 각각 표시했다. Panel (b)와 원래55개 통계행의 CSV는 유지했다.\n'
 for name in ['main_layout_review.md','artifact_handoff.md']:
  p=O/name;t=p.read_text()
  if '## 수준별 변화 그림의 축 범위' not in t:p.write_text(t+note)
  else:p.write_text(re.sub(r'\n\n## 수준별 변화 그림의 축 범위.*?(?=\n## |\Z)',lambda _:note,t,flags=re.S))
 shutil.copyfile(__file__,O/'code/focus_atm_level_change_axis.py');changes=json.loads((O/'changed_files.json').read_text());(O/'changed_files.json').write_text(json.dumps(sorted(set(changes+[str(source),str(dest)])),ensure_ascii=False,indent=2)+'\n')
 p=O/'code/README.md';t=p.read_text();step='\nFinal level-change plot display: scripts/focus_atm_level_change_axis.py. This regenerates only F01, retaining all stored statistics.\n'
 if 'Final level-change plot display:' not in t:p.write_text(t+step)
 mf=json.loads((O/'artifact_manifest.json').read_text());entries={x['path']:x for x in mf['artifacts']};items=[]
 for p in sorted(O.rglob('*')):
  if not p.is_file() or p.name in ['artifact_manifest.json','ARTIFACTS_READY.json']:continue
  key=str(p.resolve());e=entries.get(key,dict(path=key,generation_code=str(O/'code/focus_atm_level_change_axis.py'),source_results=[str(src)],units='percentage points',calculation_definition='Display-only fixed x-axis and full numerical LSTM interval disclosure.'));e.update(sha256=sha(p),bytes=p.stat().st_size);items.append(e)
 mf['artifacts']=items;mf['level_change_axis_focus']=checks;(O/'artifact_manifest.json').write_text(json.dumps(mf,ensure_ascii=False,indent=2)+'\n')
 for x in items:assert sha(x['path'])==x['sha256']
 ready['created_kst']=datetime.now(ZoneInfo('Asia/Seoul')).isoformat();ready['artifact_manifest']['sha256']=sha(O/'artifact_manifest.json');ready['artifact_handoff']['sha256']=sha(O/'artifact_handoff.md');ready['checks']['level_change_axis_focus']=checks
 tmp=O/'.ARTIFACTS_READY.json.tmp';tmp.write_text(json.dumps(ready,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,O/'ARTIFACTS_READY.json');print(json.dumps(checks))
if __name__=='__main__':main()
