#!/usr/bin/env python3
"""Feedback3 table/figure editing. No fitting, manuscript compilation, or source overwrite."""
import os,sys
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_feedback3_mpl')
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
sys.dont_write_bytecode=True
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'src/prospective_experiment.py').is_file());sys.path.insert(0,str(ROOT))
import json,hashlib,re,shutil
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.lines import Line2D
from PIL import Image
PAPER=ROOT/'docs/paper_ATM_eng';O=ROOT/'outputs/atm_pipeline_artifacts';ARCH=ROOT/'outputs/atm_pipeline_artifacts_before_feedback3_20261116';H=ROOT/'outputs/atm_pipeline_handoff';P=ROOT/'outputs/atm_feedback2_20261111';B=ROOT/'outputs/prospective_atm_selected_12_combined';AN=ROOT/'outputs/atm_structure_events_selected_12_v2';V=ROOT/'outputs/atm_feedback3_accuracy_review_20261116/saved_checks'
MS=['ets_ana_weekly','sarima_auto_weekly','ridge','lasso','xgboost','lstm','linear','nlinear','dlinear','olinear','timemixer'];N=dict(zip(MS,['ETS','SARIMA','Ridge','Lasso','XGBoost','LSTM','Linear','NLinear','DLinear','OLinear','TimeMixer']));KS=['2','3-state','3-region','4'];EX=KS[1:];KN=dict(zip(KS,['2-level','+State','+Region','+State+Region']));LONG=dict(zip(KS,['2_airport_europe','3_airport_state_europe','3_airport_region_europe','4_full']));LS=['airport','europe'];LN={'airport':'Airport','europe':'Sample total'};COL=['#4477aa','#cc9933','#8866aa'];CM=LinearSegmentedColormap.from_list('errorchange',['#398367','#f7f5ee','#b95057'])
SOURCES={};FIGS=[];CHANGED=[];CHECKS={}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def track(p):p=Path(p).resolve();SOURCES[str(p)]=sha(p);return p
def read(p):return pd.read_csv(track(p))
def npz(p):return np.load(track(p),allow_pickle=False)
def writepaper(rel,text):
 p=PAPER/rel
 if p.exists() and p.read_text()==text:return
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text);CHANGED.append(str(p))
def fmt(x,d=3):
 # Retain sign near zero with adaptive precision in signed contrasts.
 if x!=0 and abs(x)<.5*10**(-d):return f'{x:+.6f}'
 return f'{x:+.{d}f}'
def data(name,df):df.to_csv(O/'data'/f'{name}.csv',index=False)
def table(rel,caption,label,heads,rows,ncols,notes=''):
 text='\n'.join([r'\begin{table}[!htbp]',r'\centering\footnotesize',r'\setlength{\tabcolsep}{3.5pt}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\resizebox{\linewidth}{!}{%',r'\begin{tabular}{'+'l'*ncols+'}',r'\toprule',heads+r' \\',r'\midrule']+[' & '.join(row)+r' \\' for row in rows]+[r'\bottomrule',r'\end{tabular}}',r'\par\smallskip\begin{minipage}{\linewidth}\scriptsize '+notes+r'\end{minipage}',r'\end{table}',''])
 writepaper('tables/'+rel,text)
 return text

def savefig(name,fig,df,caption,definition,placement,sources):
 for ext in ['pdf','png']:fig.savefig(O/'figures'/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
 plt.close(fig);data(name,df);FIGS.append(dict(id=name,caption=caption,definition=definition,placement=placement,source_results=[str(Path(p).resolve()) for p in sources]));print(name,flush=True)

def figblock(name,label,caption):
 cap=caption.replace('%',r'\%')
 return '\n'.join([r'\begin{figure}[!htbp]',r'\centering',r'\includegraphics[width=\linewidth,height=0.72\textheight,keepaspectratio]{figures/pipeline/'+name+'.pdf}',r'\caption{'+cap+'}',r'\label{'+label+'}',r'\end{figure}',''])
def insert(rel,block,marker):
 p=PAPER/rel;t=p.read_text()
 if marker in t:return
 where=t.rfind(r'\FloatBarrier');assert where>=0
 writepaper(rel,t[:where]+block+'\n'+t[where:])
def main():
 # Freeze the old delivery rather than editing its statistical inputs or rebuilding it with an old sign convention.
 if not ARCH.exists():shutil.copytree(O,ARCH)
 if (O/'ARTIFACTS_READY.json').exists():(O/'ARTIFACTS_READY.json').unlink()
 for sub in ['tables','figures','data','previews','code','reproducibility']:
  path=O/sub
  if path.exists():shutil.rmtree(path)
 for sub in ['tables','figures/pdf','figures/png','data','previews','code','reproducibility']:(O/sub).mkdir(parents=True,exist_ok=True)
 original_ready=json.loads(track(H/'EXPERIMENT_READY.json').read_text());assert original_ready['status']=='ready'
 for k in ['experiment_handoff','experiment_manifest','integration_verification']:
  x=original_ready[k];assert sha(x['path'])==x['sha256'];track(x['path'])
 manifest=json.loads((H/'experiment_manifest.json').read_text())
 for x in manifest['files']:assert sha(x['path'])==x['sha256'],x['path']
 CHECKS['upstream_hash_files']=len(manifest['files'])
 assert json.loads(track(V/'BOOTSTRAP_COMPLETE.json').read_text())['status']=='complete'
 assert json.loads(track(V/'verification.json').read_text())['status']=='passed'
 # Simple identical inclusion headings in the two evaluation-level blocks.
 p=PAPER/'tables/expansion.tex';t=p.read_text();lines=t.splitlines()
 for i,line in enumerate(lines):
  if line.startswith('Model &'):
   labels=['2-level','+State','+Region','+State+Region',r'$\Delta(4;2)$'];lines[i]='Model & '+' & '.join(labels+labels)+r' \\'
 t='\n'.join(lines)+'\n';t=re.sub(r'Level indices denote Airport.*?\\end\{minipage\}',r'Both column blocks use the same included hierarchy. Changes equal four-level WAPE minus two-level WAPE.\\end{minipage}',t)
 t=t.replace('Positive error changes indicate improvement','Negative error changes indicate improvement')
 writepaper('tables/expansion.tex',t)
 # Split 44 rows into 16/16/12, with explicit page boundaries; retain original label on first part.
 p=PAPER/'tables/a_negative_mints.tex';text=p.read_text()
 if 'negative-mints-part-2' not in text:
  prefix,rest=text.split(r'\midrule',1);body,suffix=rest.split(r'\bottomrule',1);rows=[x for x in body.splitlines() if ' & ' in x];assert len(rows)==44
  blocks=[]
  for j,start in enumerate(range(0,44,16),1):
   top=prefix.replace('Negative MinT-S airport forecasts and diagnostic zeroing effects',f'Negative MinT-S airport forecasts and diagnostic zeroing effects ({j}/3)')
   if j>1:top=top.replace('tab:artifact-S08-negative-mints',f'tab:artifact-S08-negative-mints-part-{j}')
   blocks.append(top+r'\midrule'+'\n'+'\n'.join(rows[start:start+16])+'\n'+r'\bottomrule'+suffix)
  writepaper('tables/a_negative_mints.tex',('\n'+r'\clearpage'+'\n').join(blocks))
 # Existing baseline intervals remain primary. Precision and stability are distinct.
 base=read(V/'baseline_4000_signed.csv');boot=read(V/'bootstrap_stability_signed.csv');assert len(boot)==99 and boot.replicates.eq(100000).all()
 data('bootstrap_baseline_4000',base);data('bootstrap_stability_100000',boot)
 # Independently recompute the simultaneous critical values from all nine stored draw bundles.
 for block in [4,8,13]:
  for seed in [20261111,20261112,20261113]:
   with npz(V/f'bootstrap_block{block}_seed{seed}.npz') as z:
    pt=z['point_original_positive_convention'];dr=z['draws_original_positive_convention'];models=z['models'].astype(str);critical=np.quantile(np.max(abs(dr-pt[:,None]),axis=0),.95)
    assert abs(critical-float(z['critical']))<1e-12
    for m,point in zip(models,pt):
     q=boot[(boot.model==m)&(boot.block==block)&(boot.seed==seed)].iloc[0]
     assert np.allclose([q.A,q.low,q.high],[-point,-point-critical,-point+critical],atol=1e-12)
 CHECKS['bootstrap_intervals_independently_recomputed']=99
 stability=[]
 for b in [4,8,13]:
  old=base[(base.model=='linear')&(base.block==b)].iloc[0]
  for seed in [20261111,20261112,20261113]:
   q=boot[(boot.model=='linear')&(boot.block==b)&(boot.seed==seed)].iloc[0]
   stability.append(dict(block=b,seed=seed,baseline_4000_upper=old.high,replicates=100000,low=q.low,high=q.high,contains_zero=q.low<=0<=q.high))
 stable=pd.DataFrame(stability);data('linear_interval_stability',stable)
 rows=[[str(int(q.block)),str(int(q.seed)),f'{q.baseline_4000_upper:+.6f}',f'[{q.low:+.6f}, {q.high:+.6f}]','Yes' if q.contains_zero else 'No'] for _,q in stable.iterrows()]
 table('a_bootstrap_stability.tex','Linear level-contrast intervals: Monte Carlo stability','tab:feedback3-bootstrap-stability',r'Block & RNG seed & 4,000 upper & 100,000 interval & Contains zero',rows,5,'Values are in pp. The centered non-studentized maximum-absolute procedure and 11-model family are unchanged. Eight origins is primary; 13-origin intervals include zero in all three 100,000-replication runs.')
 insert('sections/appendix/03_seed_variability_and_intervals.tex',r'\input{tables/a_bootstrap_stability}'+'\n',r'\input{tables/a_bootstrap_stability}')
 sim=PAPER/'tables/a_simultaneous.tex';s=sim.read_text();s=s.replace('Eight-origin blocks are primary.',r'Eight-origin blocks are primary. Linear is close to zero; 100,000-replication stability checks are reported in Table~\ref{tab:feedback3-bootstrap-stability}.') if 'Linear is close to zero' not in s else s
 writepaper('tables/a_simultaneous.tex',s)
 for rel in ['tables/a_seed_metrics_common.tex','tables/a_seed_metrics_intermediate.tex']:
  tx=(PAPER/rel).read_text();tx=tx.replace(r'see seed\_replay.json for their ensemble differences',r'see Table~\ref{tab:feedback3-seed-recovery} for recovery provenance and ensemble differences');writepaper(rel,tx)
 # Current original data, converted only in derived views to expanded-minus-reference changes.
 can=read(P/'postprocess/cancellation.csv');can['structure']=can.structure.astype(str);summary=[]
 for m in MS:
  q=can[can.model==m].set_index('structure');a=q.loc['4','airport_wape']-q.loc['2','airport_wape'];z=q.loc['4','total_wape']-q.loc['2','total_wape'];A=z-a
  assert abs(A-(q.loc['2','C_pp']-q.loc['4','C_pp']))<1e-9
  summary.append(dict(model=m,airport_change_pp=a,total_change_pp=z,A_change_pp=A,C2_pp=q.loc['2','C_pp'],C4_pp=q.loc['4','C_pp']))
 changes=pd.DataFrame(summary);data('level_error_changes',changes)
 t=(PAPER/'tables/expansion.tex').read_text();updated=[]
 for line in t.splitlines():
  if line.startswith('ETS &'):
   cells=line.split(' & ');cells[10]=fmt(changes[changes.model=='ets_ana_weekly'].total_change_pp.iloc[0])+r' \\';line=' & '.join(cells)
  updated.append(line)
 writepaper('tables/expansion.tex','\n'.join(updated)+'\n')
 # F01 replaces the obsolete positive-gain figure; baseline 4,000 intervals retained and correctly inverted.
 fig,axs=plt.subplots(1,2,figsize=(10.6,5.2),layout='constrained')
 ax=axs[0]
 for _,r in changes.iterrows():
  ax.scatter(r.airport_change_pp,r.total_change_pp,c='#317d93',s=28)
  off={'ets_ana_weekly':(5,12),'sarima_auto_weekly':(5,-8),'ridge':(6,-13),'lasso':(10,-21),'xgboost':(-45,0),'linear':(-35,6),'nlinear':(5,4),'dlinear':(-42,0),'olinear':(-40,-11),'timemixer':(9,-4),'lstm':(5,5)}[r.model]
  ax.annotate(N[r.model],(r.airport_change_pp,r.total_change_pp),xytext=off,textcoords='offset points',fontsize=7)
 ax.axhline(0,c='.5',lw=.6);ax.axvline(0,c='.5',lw=.6);ax.plot([-2.1,.4],[-2.1,.4],'--',c='.6',lw=.7);ax.set(xlim=(-1.4,.4),ylim=(-2.1,.4),xlabel='Airport error change (pp)',ylabel='Sample-total error change (pp)',title='(a) Four levels minus two levels')
 ax=axs[1]
 for i,m in enumerate(MS):
  q=base[(base.model==m)&(base.block==8)].iloc[0];ax.hlines(i,q.low,q.high,color='#317d93',lw=2);ax.plot(q.A,i,'o',c='#317d93',ms=4)
  if m=='linear':ax.annotate(f'Upper = {q.high:+.6f}',(q.high,i),xytext=(7,6),textcoords='offset points',fontsize=7)
 ax.axvline(0,c='.4',lw=.7);ax.set(yticks=range(11),yticklabels=[N[m] for m in MS],ylim=(10.6,-.6),xlabel='Sample-total minus Airport change A (pp)',title='(b) Approximate simultaneous 95% intervals')
 fdata=changes.merge(base[base.block==8],on='model');savefig('F01_level_changes',fig,fdata,'Four-to-two-level WAPE changes and paired level contrasts. Intervals use the baseline 4,000-replication, eight-origin procedure for 11 contrasts.','negative change=lowerWAPE;A=totalchange−airportchange;intervals4krepsconditional','4.3 optional', [P/'postprocess/cancellation.csv',V/'baseline_4000_signed.csv'])
 # F05 sensitivity is promoted to the main Results.
 sens=read(ROOT/'outputs/atm_feedback2_dense_20261111/sensitivity/A_sensitivity.csv');sens=sens[sens.lead.isin(['common-h1','all'])].copy();sens['airport_change_pp']=-sens.airport;sens['total_change_pp']=-sens.europe;sens['A_change_pp']=-sens.A_pp;data('calibration_sensitivity_changes',sens)
 reps=['ets_ana_weekly','xgboost','linear'];conds=['weekly-h1','daily-h1','weekly-bands','daily-bands'];titles=['Airport error change','Sample-total error change','Paired contrast A'];cols=['airport_change_pp','total_change_pp','A_change_pp'];fig,axs=plt.subplots(1,3,figsize=(10.5,3.7),layout='constrained');lim=abs(sens[cols]).to_numpy().max()
 for ax,col,title in zip(axs,cols,titles):
  v=sens.pivot(index='model',columns='condition',values=col).loc[reps,conds].to_numpy();im=ax.imshow(v,cmap=CM,norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect='auto')
  for i in range(3):
   for j in range(4):ax.text(j,i,fmt(v[i,j]),ha='center',va='center',fontsize=8,color='white' if abs(v[i,j])>.7*lim else '#222')
  ax.set(xticks=range(4),xticklabels=['48\nh=1','330\nh=1','48\nbands','330\nbands'],yticks=range(3),yticklabels=[N[m] for m in reps],title=title,xlabel='Calibration origins / weighting');ax.tick_params(length=0)
 fig.colorbar(im,ax=axs,shrink=.7,label='Error change / contrast (pp)')
 savefig('F05_calibration_sensitivity',fig,sens,'Sensitivity of four-to-two-level error changes to calibration origins and weighting. Every cell evaluates all 28 horizons; h=1 denotes matrix estimation.','Δ=WAPE4−WAPE2;greennegative;redpositive;3models only;48/330origins','4.5 main',[ROOT/'outputs/atm_feedback2_dense_20261111/sensitivity/A_sensitivity.csv'])
 # Random plots retain absolute WAPE, plus tabulated actual-minus-random and actual-minus-two.
 rnd=read(H/'random_metrics_11models.csv');rnd['structure']=rnd.structure.astype(str);act=read(H/'actual_vs_random_11models.csv');act['structure']=act.structure.astype(str);act['actual_minus_random_mean_pp']=-act.actual_advantage_vs_random_mean_pp
 ref=act[act.structure=='2'][['model','level','actual_wape_pct']].rename(columns={'actual_wape_pct':'two_level_wape_pct'});act=act.merge(ref,on=['model','level'],validate='many_to_one');act['actual_minus_two_pp']=act.actual_wape_pct-act.two_level_wape_pct
 rplot=rnd.merge(act[['model','level','structure','actual_wape_pct','two_level_wape_pct','actual_minus_random_mean_pp','actual_minus_two_pp','random_better_count','tie_count']],on=['model','level','structure'],validate='many_to_one');data('random_comparison_all11',act);data('random_mappings_all11',rplot)
 for (m,l),z in act[act.structure=='2'].groupby(['model','level']):assert z.tie_count.iloc[0]==30
 def randomfig(name,models,placement):
  fig,axs=plt.subplots(len(models),2,figsize=(8.5,2.05*len(models)+.65),layout='constrained',squeeze=False);rng=np.random.default_rng(20261116)
  for i,m in enumerate(models):
   for ax,l in zip(axs[i],LS):
    for j,k,c in zip(range(3),EX,COL):
     z=rplot[(rplot.model==m)&(rplot.level==l)&(rplot.structure==k)];ax.boxplot(z.wape_pct,positions=[j],widths=.4,showfliers=False,manage_ticks=False,patch_artist=True,boxprops={'facecolor':c,'alpha':.17},medianprops={'color':'black'});ax.scatter(j+rng.uniform(-.14,.14,30),z.wape_pct,c=c,s=9,alpha=.65);q=z.iloc[0];ax.scatter(j,q.actual_wape_pct,c='black',marker='*',s=65,zorder=4)
     ax.text(j,.98,f'{int(q.random_better_count)}/30',ha='center',va='top',transform=ax.get_xaxis_transform(),fontsize=7)
    ax.axhline(q.two_level_wape_pct,c='.45',ls='--',lw=.8);ax.margins(y=.20);ax.set(xticks=range(3),xticklabels=[KN[k] for k in EX],title=N[m]+' / '+LN[l],ylabel='WAPE (%)');ax.grid(alpha=.15)
  fig.legend(handles=[Line2D([0],[0],marker='*',ls='',c='black',label='Actual geography'),Line2D([0],[0],marker='o',ls='',c='.5',label='Random mapping'),Line2D([0],[0],ls='--',c='.5',label='Fixed two-level')],loc='lower center',bbox_to_anchor=(.5,-.025),ncol=3,frameon=False)
  savefig(name,fig,rplot[rplot.model.isin(models)],'Actual and 30 matched random hierarchies. Stars mark actual WAPE and dashed lines the fixed two-level reference. Counts indicate random mappings with lower WAPE.','absoluteWAPE%;countsstrictbetter1e-8pptolerance;notpvalues;boxQ1Q3','4.6 main' if placement=='main' else 'appendix E',[H/'random_metrics_11models.csv',H/'actual_vs_random_11models.csv'])
 randomfig('F02_random_representative',['xgboost','linear','nlinear'],'main')
 for j,models in enumerate([MS[:4],MS[4:8],MS[8:]],1):randomfig(f'F02_random_distributions_{j}',models,'appendix')
 # F03 combines effect size, rank and expansion information in its CSV; labels use mean, not median.
 fig,axs=plt.subplots(1,2,figsize=(9,7.4),layout='constrained');lim=abs(act[act.structure!='2'].actual_minus_random_mean_pp).max()
 for ax,l in zip(axs,LS):
  v=act[act.level==l].pivot(index='model',columns='structure',values='actual_minus_random_mean_pp').loc[MS,EX].to_numpy();im=ax.imshow(v,cmap=CM,norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect='auto')
  for i,m in enumerate(MS):
   for j,k in enumerate(EX):
    q=act[(act.model==m)&(act.level==l)&(act.structure==k)].iloc[0];ax.text(j,i,fmt(v[i,j])+'\n'+str(int(q.random_better_count))+'/30',ha='center',va='center',fontsize=8,color='white' if abs(v[i,j])>.7*lim else '#222')
  ax.set(xticks=range(3),xticklabels=[KN[k] for k in EX],yticks=range(11),yticklabels=[N[m] for m in MS],title=LN[l]);ax.tick_params(length=0)
 fig.colorbar(im,ax=axs,shrink=.7,label='Actual minus random-mean WAPE (pp)');savefig('F03_geographic_comparison',fig,act[act.structure!='2'],'Actual-minus-random-mean WAPE contrasts (pp), with counts of random mappings achieving lower WAPE.','negativeactualbetter;countsdescriptive;sourceCSVincludesactualminus2','appendix E',[H/'actual_vs_random_11models.csv'])
 # Paired airport changes, volume and bias stay descriptive, all differences expanded-reference.
 bias=read(P/'postprocess/airport_bias.csv');bias['structure']=bias.structure.astype(str);ref=bias[bias.structure=='2'][['model','airport','wape_pct','bias_pct']].rename(columns={'wape_pct':'two_level_wape_pct','bias_pct':'two_level_bias_pct'});pair=bias[bias.structure.isin(EX)].merge(ref,on=['model','airport'],validate='many_to_one');pair['error_change_pp']=pair.wape_pct-pair.two_level_wape_pct;pair['absolute_bias_change_pp']=abs(pair.bias_pct)-abs(pair.two_level_bias_pct);data('airport_paired_changes',pair)
 fig,axs=plt.subplots(4,3,figsize=(9.2,9.4),layout='constrained')
 for ax,m in zip(axs.flat,MS):
  for k,c in zip(EX,COL):
   v=np.sort(pair[(pair.model==m)&(pair.structure==k)].error_change_pp);ax.step(v,np.arange(1,72)/71,where='post',c=c,label=KN[k])
  ax.axvline(0,c='.5',lw=.6);ax.set(title=N[m],xlabel='Airport error change (pp)',ylabel='Cumulative fraction',ylim=(0,1.02))
 axs.flat[-1].axis('off');axs.flat[0].legend(fontsize=6);savefig('F04_airport_distribution',fig,pair,'Airport-specific changes relative to two-level MinT-S. Negative changes indicate lower WAPE; horizontal ranges vary by model.','71pairedairportsΔk−2','appendix G',[P/'postprocess/airport_bias.csv'])
 # Threshold counts are independent of the sign convention; already classified by the original gains.
 tau=read(P/'postprocess/airport_threshold_sensitivity.csv');tau['structure']=tau.structure.astype(str);tau=tau[tau.structure=='4'];fig,axs=plt.subplots(1,4,figsize=(10.2,5.1),layout='constrained',sharey=True)
 for ax,t in zip(axs,[1e-8,.01,.05,.1]):
  z=tau[np.isclose(tau.tau_pp,t,atol=1e-12)].set_index('model').loc[MS];left=np.zeros(11)
  for col,c,label in [('improved_pct','#398367','Improved: change < -threshold'),('near_equal_pct','#d7d7d7','Within threshold'),('worsened_pct','#b95057','Worsened: change > threshold')]:ax.barh(range(11),z[col],left=left,color=c,label=label);left+=z[col].to_numpy()
  assert np.allclose(left,100);ax.set(yticks=range(11),yticklabels=[N[m] for m in MS],ylim=(10.6,-.6),xlim=(0,100),xticks=[0,50,100],title='Tolerance' if t==1e-8 else f'{t:g} pp',xlabel='Airports (%)')
 fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.06),ncol=1,frameon=False);savefig('F06_airport_thresholds',fig,tau,'Airport change categories across four thresholds, using four levels minus two levels.','negativeimproved;unchangedcounts;71airports','appendix F',[P/'postprocess/airport_threshold_sensitivity.csv'])
 # Negative zeroing changes have the same after-before convention.
 neg=read(ROOT/'outputs/atm_negative_impact_20261112/level_impact.csv');neg['structure']=neg.structure.astype(str);neg['zeroing_error_change_pp']=-neg.nodewise_zero_gain_pp;nm=neg[(neg.method=='MinT-S')&(neg.level=='airport')];data('negative_diagnostics_all_methods',neg);fig,axs=plt.subplots(1,2,figsize=(10,7),layout='constrained')
 for ax,col,title,cmap in zip(axs,['negative_pct','zeroing_error_change_pp'],['Negative issued forecasts (%)','Zeroing error change (pp)'],['YlOrRd','Greens_r']):
  v=nm.pivot(index='model',columns='structure',values=col).loc[MS,KS].to_numpy();im=ax.imshow(v,cmap=cmap,aspect='auto')
  for i in range(11):
   for j in range(4):ax.text(j,i,f'{v[i,j]:.4f}' if col=='negative_pct' else f'{v[i,j]:.6f}',ha='center',va='center',fontsize=7,color='white' if (v[i,j]>.7*v.max() if col=='negative_pct' else v[i,j]<.7*v.min()) else '#222')
  ax.set(xticks=range(4),xticklabels=[KN[k] for k in KS],yticks=range(11),yticklabels=[N[m] for m in MS],title=title);fig.colorbar(im,ax=ax,shrink=.7)
 savefig('F07_negative_diagnostics',fig,nm,'Negative MinT-S airport forecasts under actual hierarchies and diagnostic after-minus-before zeroing changes.','rates%;afterzero−originalWAPEpp','appendix F',[ROOT/'outputs/atm_negative_impact_20261112/level_impact.csv'])
 # Signed error cases are not accuracy-change metrics; preserve forecast−actual signs.
 old=ROOT/'docs/paper_ATM/feedback2_figures_20261112';oldmeta=json.loads(track(old/'validation.json').read_text())
 for id,stem in [('G14','G14_intermediate_forecast_quality'),('G15','G15_case_signed_errors')]:
  df=read(old/'data'/f'{stem}.csv');data(stem,df)
  for ext in ['png','pdf']:shutil.copyfile(track(old/ext/f'{stem}.{ext}'),O/'figures'/ext/f'{stem}.{ext}')
  FIGS.append(dict(id=stem,caption='XGBoost direct versus summed-airport calibration accuracy.' if id=='G14' else 'XGBoost signed airport errors for 29 July 2024, horizon one; origin position 82 of 166 (zero-based).',definition='WAPEabsolute%,notchange' if id=='G14' else 'forecast−actual,movementcounts;all71airports',placement='appendix G',source_results=[str(old/'data'/f'{stem}.csv')]))
 case=PAPER/'tables/a_xgboost_case_dates.tex';t=case.read_text()
 note=r'\par\smallskip\begin{minipage}{\linewidth}\scriptsize Cases use zero-based positions $\operatorname{round}\{(166-1)(0.25,0.50,0.75)\}=(41,82,124)$ in chronologically sorted evaluation origins, with NumPy ties-to-even rounding. Horizon is one; target dates index the first forecast target. The figure uses the middle case (position 82).\end{minipage}'
 if 'ties-to-even rounding' not in t:writepaper('tables/a_xgboost_case_dates.tex',t.replace(r'\end{table}',note+'\n'+r'\end{table}'))
 # Provenance table: evidence of checkpoint reinference, no unverified cause assigned.
 rec=ROOT/'outputs/seed_metric_recovery_20261110';rv=json.loads(track(rec/'verification.json').read_text());track(rec/'recover_seed_metrics.py');track(ROOT/'src/prospective_experiment.py');ck=json.loads(track(V/'original_checkpoint_inventory.json').read_text());data('seed_recovery_checkpoint_inventory',pd.DataFrame(ck));rows=[]
 for r in rv['checks']:
  rows.append([N[r['model']],'Saved checkpoint inference',f"{r['max_seed_mean_prediction_difference']:.6f}",f"{r['airport_wape_difference_pp']:+.9f}",f"{r['europe_wape_difference_pp']:+.9f}"])
 table('a_seed_recovery_provenance.tex','Checkpoint re-inference and original-ensemble differences','tab:feedback3-seed-recovery',r'Model & Recovery & Max prediction difference & Airport WAPE difference & Total WAPE difference',rows,5,'Seed checkpoints 2021--2023 were loaded separately; inference was run on CPU without training. Prediction differences are movements; WAPE differences are re-inferred mean minus original ensemble (pp). The numerical cause is not established. Original ensemble and calibration results remain the primary experiment.')
 data('seed_recovery_provenance',pd.DataFrame(rv['checks']));insert('sections/appendix/03_seed_variability_and_intervals.tex',r'\input{tables/a_seed_recovery_provenance}'+'\n',r'\input{tables/a_seed_recovery_provenance}')
 # Recovered test means: fixed original projections isolate the test-reinference effect.
 recovery_rows=[]
 for model in ['dlinear','olinear']:
  with npz(rec/f'{model}_test_by_seed.npz') as z:recovered=z['predictions'].mean(0);ry=z['actual'];rids=z['ids']
  with npz(B/f'test/{model}/forecasts.npz') as z:original=z['base__Unreconciled'];assert np.array_equal(ry,z['actual']) and np.array_equal(rids,z['ids'])
  for variant,testpred in [('original_ensemble',original),('checkpoint_reinference_mean',recovered)]:
   wapes={}
   for k in ['2','4']:
    with npz(AN/f'{model}/{LONG[k]}/projections.npz') as z:ni=z['node_indices'];proj=z['MinT-S']
    pred=testpred[:,:,ni]@proj.T
    with npz(B/'hierarchy.npz') as z:levelnames=z['levels'].astype(str)
    for l in LS:
     ix=levelnames[ni]==l;wapes[(k,l)]=100*abs(pred[:,:,ix]-ry[:,:,ni][:,:,ix]).sum()/ry[:,:,ni][:,:,ix].sum()
   da=wapes[('4','airport')]-wapes[('2','airport')];dt=wapes[('4','europe')]-wapes[('2','europe')]
   recovery_rows.append(dict(model=model,variant=variant,airport_change_pp=da,total_change_pp=dt,A_pp=dt-da))
 recovered_effects=pd.DataFrame(recovery_rows);data('seed_recovery_fixed_projection_contrasts',recovered_effects)
 rows=[[N[r.model],r.variant.replace('_',r'\_'),f'{r.airport_change_pp:+.9f}',f'{r.total_change_pp:+.9f}',f'{r.A_pp:+.9f}'] for _,r in recovered_effects.iterrows()]
 table('a_seed_recovery_contrasts.tex','Checkpoint re-inference: hierarchy contrasts with fixed original projections','tab:feedback3-seed-recovery-contrasts',r'Model & Test forecasts & Airport change & Total change & $A$',rows,5,'All values are pp. The original calibration estimates and two-/four-level MinT-S matrices are held fixed. Only original test forecasts versus the mean of checkpoint re-inference predictions is changed. This is a diagnostic, not a replacement experiment.')
 insert('sections/appendix/03_seed_variability_and_intervals.tex',r'\input{tables/a_seed_recovery_contrasts}'+'\n',r'\input{tables/a_seed_recovery_contrasts}')
 CHECKS['recovered_test_fixed_projection_contrasts']=4
 for x in ck:
  if x.get('exists') and 'sha256' in x:assert sha(ROOT/x['original_checkpoint_path'])==x['sha256']
 CHECKS['seed_checkpoint_hash_inventory_verified']=True
 # Fixed-original48 calibration audit for Linear; no refit and original test forecasts held fixed.
 from src.prospective_experiment import shrink_covariance,mint_projection
 with npz(B/'hierarchy.npz') as z:levels=z['levels'].astype(str);s=z['summing_matrix']
 with npz(B/'base/linear/candidate_0/calibration.npz') as z:ids=z['ids'];cp=z['prediction']
 reconstructed=np.empty_like(cp);actual=np.empty_like(cp)
 for l in ['europe','region','state','airport']:
  with npz(ROOT/f'outputs/atm_feedback2_dense_20261111/cache/dense/linear/{l}/by_seed.npz') as z:
   lookup={int(i):j for j,i in enumerate(z['ids'])};where=[lookup[int(i)] for i in ids];ni=np.flatnonzero(levels==l);reconstructed[:,:,ni]=z['prediction'][where];actual[:,:,ni]=z['actual'][where]
 with npz(B/'test/linear/forecasts.npz') as z:ty=z['actual'];tp=z['base__Unreconciled']
 audit=[]
 for variant,cal in [('original_48',cp),('reconstructed_common_48',reconstructed)]:
  for k in ['2','4']:
   ni=np.flatnonzero(np.isin(levels,['europe','airport'] if k=='2' else ['europe','region','state','airport']));errors=(actual-cal)[:,0,ni];w,_,_=shrink_covariance(errors);proj=mint_projection(s[ni],w);pred=tp[:,:,ni]@proj.T
   np.savez_compressed(O/'reproducibility'/f'linear_{variant}_{k}.npz',calibration_errors=errors,projection=proj,node_indices=ni)
   for l in LS:
    ix=levels[ni]==l;wape=100*abs(pred[:,:,ix]-ty[:,:,ni][:,:,ix]).sum()/ty[:,:,ni][:,:,ix].sum();audit.append(dict(variant=variant,structure=k,level=l,wape_pct=wape))
 audit=pd.DataFrame(audit);data('linear_fixed48_reconstruction_audit',audit);impact=[]
 for v,z in audit.groupby('variant'):
  x=z.pivot(index='structure',columns='level',values='wape_pct');a=x.loc['4','airport']-x.loc['2','airport'];t=x.loc['4','europe']-x.loc['2','europe'];impact.append(dict(variant=v,airport_change_pp=a,total_change_pp=t,A_pp=t-a))
 impact=pd.DataFrame(impact);data('linear_fixed48_contrasts',impact)
 original=impact[impact.variant=='original_48'].iloc[0];g=changes[changes.model=='linear'].iloc[0];assert np.allclose([original.airport_change_pp,original.total_change_pp,original.A_pp],[g.airport_change_pp,g.total_change_pp,g.A_change_pp],atol=1e-8)
 rows=[[r.variant.replace('_',r'\_'),f'{r.airport_change_pp:+.9f}',f'{r.total_change_pp:+.9f}',f'{r.A_pp:+.9f}'] for _,r in impact.iterrows()]
 table('a_linear_calibration_reconstruction.tex','Linear: changing calibration predictions at the same 48 origins','tab:feedback3-linear-calibration',r'Calibration predictions & Airport change & Total change & $A$',rows,4,'All contrasts are in pp, four levels minus two. Original test forecasts, 48 calibration origins, horizon-one estimation and MinT-S procedure are fixed; only calibration predictions change.')
 insert('sections/appendix/04_calibration_sensitivity.tex',r'\input{tables/a_linear_calibration_reconstruction}'+'\n',r'\input{tables/a_linear_calibration_reconstruction}')
 # Main placement: insert figure blocks only, leave all existing analytical prose intact.
 insert('sections/04_results/45_calibration_sensitivity.tex',figblock('F05_calibration_sensitivity','fig:feedback3-calibration-main',next(f['caption'] for f in FIGS if f['id']=='F05_calibration_sensitivity')),'fig:feedback3-calibration-main')
 insert('sections/04_results/46_matched_random_hierarchies.tex',figblock('F02_random_representative','fig:feedback3-random-main',next(f['caption'] for f in FIGS if f['id']=='F02_random_representative')),'fig:feedback3-random-main')
 # Explain newly added rank counts in the appendix captions as well.
 app=PAPER/'sections/appendix/05_random_hierarchies.tex';at=app.read_text();at=at.replace('the dashed line is the fixed two-level reference.}', 'the dashed line is the fixed two-level reference. Counts indicate random mappings with lower WAPE.}');writepaper('sections/appendix/05_random_hierarchies.tex',at)
 # Portable figure snippets and updated paper copies for every used asset.
 for f in FIGS:
  (O/'figures'/f"{f['id']}.tex").write_text(figblock(f['id'],'fig:artifact-'+f['id'].replace('_','-'),f['caption']).replace('figures/pipeline/','figures/pdf/'))
  if f['id'] in ['F05_calibration_sensitivity','F02_random_representative','F02_random_distributions_1','F02_random_distributions_2','F02_random_distributions_3','F06_airport_thresholds','G14_intermediate_forecast_quality','G15_case_signed_errors']:
   dst=PAPER/'figures/pipeline'/f"{f['id']}.pdf";src=O/'figures/pdf'/f"{f['id']}.pdf"
   if not dst.exists() or sha(dst)!=sha(src):shutil.copyfile(src,dst);CHANGED.append(str(dst))
 # Reproduction map gives actual local access, without promising external publication.
 reproduction=read(V/'reproduction_index.csv');index=[]
 for _,r in reproduction.iterrows():
  p=ROOT/r.path
  if p.is_file():index.append(dict(model=r.model,kind=r.kind,path=str(p.resolve()),sha256=sha(p),bytes=p.stat().st_size))
 for p in sorted(V.glob('bootstrap*.npz')):index.append(dict(model='11-model family',kind='bootstrap_inputs_or_draws',path=str(p.resolve()),sha256=sha(p),bytes=p.stat().st_size))
 data('reproduction_index_hashed',pd.DataFrame(index));shutil.copyfile(track(ROOT/'scripts/run_atm_feedback2.py'),O/'code/original_experiment_analysis_reference.py');shutil.copyfile(track(rec/'recover_seed_metrics.py'),O/'code/original_seed_recovery_reference.py');shutil.copyfile(track(V.parent/'verify_saved.py'),O/'code/bootstrap_verification_reference.py')
 # Every active TeX table, including unchanged tables, is delivered with its exact cell CSV.
 tablemap={}
 for p in sorted((PAPER/'tables').glob('*.tex')):
  shutil.copyfile(p,O/'tables'/p.name);rows=[];block=0
  for line in p.read_text().splitlines():
   if line.startswith(r'\begin{table}'):block+=1
   if ' & ' in line and not line.startswith((' & ',chr(92))):
    rows.append(dict(table_part=block,row_index=len(rows),cells_json=json.dumps([re.sub(r'\\\\\s*$','',x).strip() for x in line.split(' & ')],ensure_ascii=False)))
  data('table_cells_'+p.stem,pd.DataFrame(rows));tablemap[p.name]=dict(path=str(p),cells_csv=str(O/'data'/f'table_cells_{p.stem}.csv'))
 # Preserve unrounded backing datasets and an explicit per-table mapping.
 for stem,path in [('base_metrics',B/'metrics.csv'),('reconciliation_metrics',AN/'level_metrics.csv'),('top_down_metrics',ROOT/'outputs/atm_top_down_selected_11_v1/level_metrics.csv'),('airport_metrics',AN/'airport_metrics.csv'),('seed_metrics',ROOT/'docs/paper_ATM/completed_table_seed_metrics.csv'),('individual_contrast_intervals',ROOT/'outputs/atm_level_gain_contrast_20261111/level_gain_contrast.csv'),('individual_level_intervals',AN/'bootstrap_intervals.csv'),('negative_gain_diagnostics',ROOT/'outputs/atm_negative_impact_20261112/hierarchy_gain_sensitivity.csv')]:data('source_'+stem,read(path))
 (O/'table_source_map.json').write_text(json.dumps({'tables':tablemap,'note':'Exact displayed cells are table_cells_*.csv; source_*.csv and signed derived datasets retain unrounded results. Source gain convention is retained only in explicitly named source_* files; displayed changes are expanded minus reference.'},ensure_ascii=False,indent=2)+'\n')
 # Cross-check final Table3/Table4 views against unrounded original results.
 text=(PAPER/'tables/expansion.tex').read_text()
 for m in MS:
  row=next(line for line in text.splitlines() if line.startswith(N[m]+' &'));row=re.sub(r'\\cellcolor\[RGB\]\{[^}]+\}','',row);nums=[float(x) for x in re.findall(r'[+-]?\d+\.\d+',row)]
  q=can[can.model==m].set_index('structure');expected=[q.loc[k,'airport_wape'] for k in KS]+[q.loc['4','airport_wape']-q.loc['2','airport_wape']]+[q.loc[k,'total_wape'] for k in KS]+[q.loc['4','total_wape']-q.loc['2','total_wape']]
  assert len(nums)==10 and np.allclose(nums,expected,atol=.00501)
  for offset in [4,9]:assert abs(nums[offset]-expected[offset])<=.000501
 checks_pair=0
 ht=(PAPER/'tables/heterogeneity.tex').read_text()
 for m in MS:
  line=next(x for x in ht.splitlines() if x.startswith(N[m]+' &'));cells=line.split(' & ')[1:]
  for j,k in enumerate(EX):
   v=pair[(pair.model==m)&(pair.structure==k)].error_change_pp
   count=int(re.search(r'\d+',cells[3*j]).group());assert count==(v<-1e-8).sum()
   med=float(cells[3*j+1]);iqr=float(re.search(r'[+-]?\d+\.\d+',cells[3*j+2]).group());assert abs(med-v.median())<=.000501 and abs(iqr-(v.quantile(.75)-v.quantile(.25)))<=.000501;checks_pair+=1
 CHECKS['final_table3_numeric_cells']=110;CHECKS['final_table4_paired_groups']=checks_pair
 # Static checks; no full compile or claim about final page numbers.
 labels=[];refs=[];figrefs=[]
 for p in PAPER.rglob('*.tex'):
  t=p.read_text();labels+=re.findall(r'\\label\{([^}]+)\}',t);refs+=re.findall(r'\\(?:eqref|ref)\{([^}]+)\}',t);figrefs+=re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',t)
 assert len(labels)==len(set(labels));assert not set(refs)-set(labels),set(refs)-set(labels)
 for p in figrefs:assert (PAPER/p).is_file() or (PAPER/'figures'/p).is_file(),p
 assert r'\textbf' not in (PAPER/'tables/heterogeneity.tex').read_text()
 assert 'Positive error changes indicate improvement' not in '\n'.join(p.read_text() for p in PAPER.rglob('*.tex'))
 for p in (O/'figures/png').glob('*.png'):
  with Image.open(p) as im:im.verify()
 for start in range(0,len(FIGS),4):
  fig,axs=plt.subplots(2,2,figsize=(13,12),layout='constrained')
  for ax in axs.flat:ax.axis('off')
  for ax,f in zip(axs.flat,FIGS[start:start+4]):ax.imshow(plt.imread(O/'figures/png'/f"{f['id']}.png"));ax.set_title(f['id'])
  fig.savefig(O/'previews'/f'contact_{start//4+1:02}.png',dpi=130);plt.close(fig)
 CHECKS.update(negative_table_parts=3,max_rows_per_negative_table=16,baseline4000_kept=True,bootstrap_stability_100000_by_three_seeds=True,linear_block13_includes_zero=bool(stable[stable.block==13].contains_zero.all()),linear_fixed48_audit=True,unique_labels=True,figure_paths_resolved=True,main_figures_inserted=2,table4_no_bold=True,images_readable=True,figures=len(FIGS),tables=len(tablemap),source_data_modified=False,model_training_performed=False,manuscript_compiled=False)
 # Audit all upstream sources again; derived scientific data remain immutable.
 assert all(sha(p)==h for p,h in SOURCES.items())
 (O/'validation.json').write_text(json.dumps({'status':'passed','checks':CHECKS,'source_sha256':SOURCES,'figure_metadata':FIGS,'linear_fixed48_max_prediction_difference':float(abs(cp-reconstructed).max())},ensure_ascii=False,indent=2)+'\n')
 pd.DataFrame(FIGS).to_csv(O/'captions.csv',index=False);(O/'changed_files.json').write_text(json.dumps(sorted(set(CHANGED+[str(PAPER/p) for p in ['tables/expansion.tex','tables/a_negative_mints.tex','tables/a_simultaneous.tex','tables/a_bootstrap_stability.tex','tables/a_seed_recovery_provenance.tex','tables/a_seed_recovery_contrasts.tex','tables/a_linear_calibration_reconstruction.tex','tables/a_xgboost_case_dates.tex','tables/a_seed_metrics_common.tex','tables/a_seed_metrics_intermediate.tex','sections/appendix/05_random_hierarchies.tex','sections/appendix/03_seed_variability_and_intervals.tex','sections/appendix/04_calibration_sensitivity.tex','sections/04_results/45_calibration_sensitivity.tex','sections/04_results/46_matched_random_hierarchies.tex']] )),ensure_ascii=False,indent=2)+'\n')
 writeguide(stable,impact)
 shutil.copyfile(Path(__file__),O/'code/revise_atm_feedback3_artifacts.py');(O/'code/README.md').write_text('Entry point: project scripts/revise_atm_feedback3_artifacts.py. Run with the airport Python environment. This edits only tables, figure blocks and table-input links; it does not fit models or compile TeX. Previous delivery is preserved in outputs/atm_pipeline_artifacts_before_feedback3_20261116. Original inference/recovery reference scripts are archival references, not entry points.\n')
 files=[]
 for p in sorted(O.rglob('*')):
  if p.is_file() and p.name not in ['artifact_manifest.json','ARTIFACTS_READY.json']:
   files.append(dict(path=str(p.resolve()),sha256=sha(p),bytes=p.stat().st_size,generation_code=str(O/'code/revise_atm_feedback3_artifacts.py'),source_results=list(SOURCES),units='WAPE %; error differences pp (expanded−reference); signed errors movements; counts as labelled',calculation_definition='See artifact_handoff.md, figure metadata in validation.json and table_source_map.json. Raw source_* CSVs retain original column definitions.'))
 mf={'status':'verified','revision':'feedback3_20261116','active_manuscript':str(PAPER/'elsarticle-template-harv.tex'),'input_ready_sha256':sha(H/'EXPERIMENT_READY.json'),'archived_previous_delivery':str(ARCH),'artifacts':files,'source_results':[dict(path=p,sha256=h) for p,h in SOURCES.items()]};(O/'artifact_manifest.json').write_text(json.dumps(mf,ensure_ascii=False,indent=2)+'\n')
 for x in files:assert sha(x['path'])==x['sha256']
 ready={'status':'ready','revision':'feedback3_20261116','created_kst':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),'input_EXPERIMENT_READY_sha256':sha(H/'EXPERIMENT_READY.json'),'artifact_handoff':{'path':str(O/'artifact_handoff.md'),'sha256':sha(O/'artifact_handoff.md')},'artifact_manifest':{'path':str(O/'artifact_manifest.json'),'sha256':sha(O/'artifact_manifest.json')},'checks':CHECKS}
 tmp=O/'.ARTIFACTS_READY.json.tmp';tmp.write_text(json.dumps(ready,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,O/'ARTIFACTS_READY.json');print(json.dumps(CHECKS,ensure_ascii=False),flush=True)

def writeguide(stable,impact):
 lines=['# 피드백3: 표·그림 수정 인계','','2026-11-16. 활성 영문 원고의 표·그림만 수정했다. 기존 분석 문장은 유지했으며 새 그림 블록과 표 input만 추가했다. 기존 원자료·예측·4,000회 통계 결과를 덮어쓰지 않았다. 이전 산출물은 outputs/atm_pipeline_artifacts_before_feedback3_20261116에 보존했다.','', '## 피드백 항목별 반영','', '| 항목 | 반영 |','|---|---|','| 2 부호·표 머리글 | 표시되는 차이는 확장−2계층으로 통일. Table3 양쪽에 2-level/+State/+Region/+State+Region. 음수=오차 감소. |','| 3 구간 정밀도·안정성 | 기존4,000회 C.6 유지, Linear 경계 상한6자리. 완료된100,000회×3seed 결과를 새 보완 표로 연결. |','| 4 무작위 평균과 위치 | 그림에 실제보다 낮은 배치 수/30을 추가. CSV에 실제WAPE·평균차·2계층차를 함께 제공. 대표XGBoost의15/30·30/30을 그대로 표시. |','| 5 본문 배치 | F05를4.5, 대표XGBoost·Linear·NLinear 무작위분포를4.6에 삽입. 전체11모형은 부록E에 유지. |','| 5 상쇄 사례·규모 | G15와 규모별표 유지, 날짜 선택규칙을 표 주석에 구체화. F04는 음수 개선 방향으로 재생성. 항등식만을 위한 중복 그림은 추가하지 않음. |','| 6 복원 예측 관계 | checkpoint 재추론 출처·예측최대차·BaseWAPE차 및 원보정행렬고정 시 계층대비 보완표. Linear는 원래48원점·원Test고정으로 calibration자료만 변경한 대비를 새로 검산해 부록표 제공. |','| 7 재현 자료 | 실제 로컬 파일의 절대경로·SHA256을 reproduction_index_hashed.csv에 기록. 외부 접근주소나 새holdout은 만들지 않음. |','| 8 긴 TableF.1 | 음수진단44행을16/16/12행의3표로 분할, 명시적페이지경계. 원고 전체컴파일은 미실시. |','', '1의 초록·기여·결론 재작성, 7의 새 평가기간 확보, 8의 참고문헌·운영적 본문 수정은 이번 표·그림 범위 밖이다. 별도 재학습이 진행 중인 DLinear·OLinear·Linear 결과를 이번 주 표·그림에 섞지 않았다.','', '## 부호와 통계 범위','','- Δ(k;2)=WAPEk−WAPE2. 음수는 정확도 개선.','- A=Δ총계−Δ공항. 음수는 총계 변화가 더 유리하다는 뜻이며, 두 수준 모두 개선됐다는 뜻과 구분한다. 상쇄격차 C=WAPEA−WAPET에 대해 A=C2−C4다.','- Dgeo=실제−무작위평균. 음수는 실제 구성이 평균보다 낮은 WAPE. 순위는 허용치1e-8pp를 적용한 기술적 빈도이며 p값이 아니다.','- 2계층은30배치 모두 동률인 고정기준선. boxplot·우열빈도를 제시하지 않는다.','- bootstrap RNG seed, 학습 seed, 무작위 매핑 반복은 각각 다른 변동이다. 동시구간은 블록길이별11개 A 가족에 대한 근사 구간이다.','- G15는 예측−실제라는 원시 signed error이며 음수=과소예측이다. 정확도 변화의 음수 개선과 구분한다.','', '## Linear 경계 결과','','기존4,000회 상한의 음수 부호는 표시 정밀도 문제와 별개로 재현됐다. 동일 방법의100,000회 검산에서는8원점 상한이3seed 모두 음수,13원점 상한은3seed 모두 양수다. 따라서 모든 블록 길이에서 안정적으로0을 제외한다는 설명은 사용할 수 없다. 기존 주 결과는 유지하고 안정성표로 경계성을 드러냈다.','', '| 블록 | RNG seed | 4,000 상한 | 100,000 상한 |','|---|---|---:|---:|']
 for _,r in stable.iterrows():lines.append(f'| {int(r.block)} | {int(r.seed)} | {r.baseline_4000_upper:+.6f} | {r.high:+.6f} |')
 lines += ['', '## Linear calibration 재구성의 분리 확인','','원래48개 원점·h1추정·원Test예측·동일보정방법을 고정하고 calibration 예측만 교체했다. 저장된 daily cache에서 공통48개 원점을 정렬해 추출했다.','', '| calibration | Airport Δ(pp) | 총계 Δ(pp) | A(pp) |','|---|---:|---:|---:|']
 for _,r in impact.iterrows():lines.append(f'| {r.variant} | {r.airport_change_pp:+.9f} | {r.total_change_pp:+.9f} | {r.A_pp:+.9f} |')
 lines += ['', 'DLinear·OLinear의 기존 복원은 저장된seed별checkpoint를CPU에서 다시추론한 결과다. 재학습·ensemble분할이 아니다. 기존ensemble과의차이가 생긴 정확한 원인은 기록으로 확정하지 않았다. 원래 주 결과는 유지했다. seed_recovery_fixed_projection_contrasts.csv와 보완표는 원보정행렬고정 아래 Test재추론평균만 바꾼 계층대비 진단이며, calibration·Test를 함께바꾸는 진행중재학습과 구분했다.','', '## 대표 날짜 재현','','평가원점166개를시간순으로정렬한뒤 np.round((166−1)*[.25,.5,.75]).astype(int)를 사용한다. NumPy의 ties-to-even으로0기반위치41·82·124가선택된다. h=1의첫대상일은2023-10-16·2024-07-29·2025-05-19다. G15는중간위치82를사용한다. 날짜는오차크기를보고선택하지않았다.','', '## 산출물과 배치','']
 for f in FIGS:lines += [f'- **{f["id"]}** ({f["placement"]}): [PDF](figures/pdf/{f["id"]}.pdf) · [PNG](figures/png/{f["id"]}.png) · [CSV](data/{f["id"]}.csv)','  '+f['caption']]
 lines += ['', '모든 활성 TeX표는 tables에 복사했고 표시셀CSV는 data/table_cells_*.csv로 제공한다. 표의 반올림전 원자료는 source_*.csv와 signed 파생CSV에 있다. 표·그림 코드는 code/revise_atm_feedback3_artifacts.py, 파일별해시는 artifact_manifest.json이다. 기존 표·그림의 단위가 서로 다른 경우 축·표주석 정의를 우선한다.','', '## 남은 본문 연결과 배치 검토','','별도 정확성검토의 기존 본문에는 Linear가 모든 블록에서 동시구간0을제외한다는 문장이 남을 수 있다. 이번에는 주장·초록을 바꾸지 않았으므로 새 안정성표의 경계결과에 맞춰 본문 검토가 필요하다. 현재 원고의 그림경로·label·참조와 표행수는 정적으로 확인했다. 실제 페이지번호와겹침여부는사용자가Overleaf에서컴파일한후확인할수있다.','', '[변경 파일 목록](changed_files.json) · [검증 기록](validation.json) · [재현 경로 CSV](data/reproduction_index_hashed.csv)','']
 (O/'artifact_handoff.md').write_text('\n'.join(lines)+'\n')
 (O/'data_dictionary.json').write_text(json.dumps({'displayed_change':'Expanded-reference, pp; negative improvement','A':'Sample-total error change−Airport error change,pp','Dgeo':'Actual−randommeanWAPE,pp','source_csvs':'Files named source_* retain original numerical definitions; not new displayed contrasts','signed_error':'Forecast−actual,movements'},indent=2)+'\n')

if __name__=='__main__':main()
