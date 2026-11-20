#!/usr/bin/env python3
"""Build four main Results figures and integrate the agreed order; no fitting/TeX build."""
import os,sys
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_main_layout_mpl')
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ.setdefault(k,'1')
sys.dont_write_bytecode=True
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'src/prospective_experiment.py').is_file())
import json,hashlib,re,shutil
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
O=ROOT/'outputs/atm_pipeline_artifacts';PAPER=ROOT/'docs/paper_ATM_eng';V=ROOT/'outputs/atm_feedback3_accuracy_review_20261116/saved_checks';BACK=ROOT/'outputs/atm_main_figure_layout_20261116'
MS=['ets_ana_weekly','sarima_auto_weekly','ridge','lasso','xgboost','lstm','linear','nlinear','dlinear','olinear','timemixer'];N=dict(zip(MS,['ETS','SARIMA','Ridge','Lasso','XGBoost','LSTM','Linear','NLinear','DLinear','OLinear','TimeMixer']));KS=['3-state','3-region','4'];KN=['+State','+Region','+State+Region'];C=['#4477aa','#cc9933','#8866aa'];SOURCES={};CHANGES=[];META={}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):SOURCES[str(Path(p).resolve())]=sha(p);return pd.read_csv(p)
def write(rel,text):
 p=PAPER/rel
 if p.exists() and p.read_text()==text:return
 archive=BACK/'before'/rel
 if p.exists() and not archive.exists():archive.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,archive)
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text);CHANGES.append(str(p))
def save(name,fig,data,caption,definition,placement):
 for ext in ['pdf','png']:fig.savefig(O/'figures'/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':250} if ext=='png' else {}))
 plt.close(fig);data.to_csv(O/'data'/f'{name}.csv',index=False)
 dest=PAPER/'figures/pipeline'/f'{name}.pdf';archive=BACK/'before/figures/pipeline'/dest.name
 if dest.exists() and not archive.exists():archive.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(dest,archive)
 shutil.copyfile(O/'figures/pdf'/f'{name}.pdf',dest);CHANGES.append(str(dest))
 META[name]=dict(id=name,caption=caption,definition=definition,placement=placement,source_results=list(SOURCES))
 print(name,flush=True)
def block(name,label,caption):return '\n'.join([r'\begin{figure}[!htbp]',r'\centering',r'\includegraphics[width=\linewidth,height=0.72\textheight,keepaspectratio]{figures/pipeline/'+name+'.pdf}',r'\caption{'+caption.replace('%',r'\%')+'}',r'\label{'+label+'}',r'\end{figure}',''])
def replacefigure(text,name,label):
 new=block(name,label,META[name]['caption'])
 pattern=r'\\begin\{figure\}.*?\\end\{figure\}'
 for m in re.finditer(pattern,text,flags=re.S):
  if name+'.pdf' in m.group():return text[:m.start()]+new+text[m.end():]
 return text.replace(r'\FloatBarrier',new+'\n'+r'\FloatBarrier',1)
def main():
 BACK.mkdir(exist_ok=True)
 if not (BACK/'artifact_manifest_before.json').exists():shutil.copyfile(O/'artifact_manifest.json',BACK/'artifact_manifest_before.json')
 if (O/'ARTIFACTS_READY.json').exists():(O/'ARTIFACTS_READY.json').unlink()
 # Main representative figure: individual uncertainty by level, simultaneous contrasts separately.
 level=read(O/'data/source_individual_level_intervals.csv');level=level[level.model.isin(MS)&level.contrast.eq('MinT-S_4_minus_2')&level.block_origins.eq(8)].copy()
 assert len(level)==22
 joint=read(O/'data/bootstrap_stability_100000.csv');joint=joint[joint.seed.eq(20261111)].copy();assert len(joint)==33
 points=read(O/'data/level_error_changes.csv').set_index('model');fig,axs=plt.subplots(1,2,figsize=(10.4,6.4),layout='constrained');rows=[]
 for i,m in enumerate(MS):
  for l,off,c in [('airport',-.13,'#317d93'),('europe',.13,'#8a587b')]:
   q=level[(level.model==m)&(level.level==l)].iloc[0];a=axs[0];a.hlines(i+off,q.ci_low_pp,q.ci_high_pp,color=c,lw=1.7);a.scatter(q.delta_wape_pp,i+off,c=c,s=17,zorder=3)
   expected=points.loc[m,'airport_change_pp' if l=='airport' else 'total_change_pp'];assert abs(q.delta_wape_pp-expected)<1e-9
   rows.append(dict(model=m,level=l,estimate_pp=q.delta_wape_pp,low_pp=q.ci_low_pp,high_pp=q.ci_high_pp,interval_type='individual percentile',block=8,replicates=4000,seed=20261106,family_size=1))
  for b,off,c,lw in [(4,-.2,'#a5a5a5',1),(8,0,'#317d93',2),(13,.2,'#ce8b36',1.3)]:
   q=joint[(joint.model==m)&(joint.block==b)].iloc[0];a=axs[1];a.hlines(i+off,q.low,q.high,color=c,lw=lw);a.scatter(q.A,i+off,c=c,s=12,zorder=3)
   rows.append(dict(model=m,level='paired contrast A',estimate_pp=q.A,low_pp=q.low,high_pp=q.high,interval_type='approximate simultaneous max absolute',block=b,replicates=100000,seed=20261111,family_size=11))
 for a in axs:a.axvline(0,c='.4',lw=.8);a.set(yticks=range(11),yticklabels=[N[m] for m in MS],ylim=(10.6,-.7));a.grid(axis='x',alpha=.15)
 axs[0].set(title='(a) Individual level-specific changes',xlabel='Four-level minus two-level WAPE (pp)');axs[0].legend(handles=[Line2D([0],[0],c=c,marker='o',label=l) for c,l in [('#317d93','Airport'),('#8a587b','Sample total')]],loc='lower left')
 axs[1].set(title='(b) Paired contrast: simultaneous intervals',xlabel='Sample-total minus Airport change A (pp)');axs[1].legend(handles=[Line2D([0],[0],c=c,lw=w,label=f'Block {b}') for c,w,b in [('#a5a5a5',1,4),('#317d93',2,8),('#ce8b36',1.3,13)]],loc='lower right')
 linear=joint[(joint.model=='linear')&(joint.block==13)].iloc[0];assert linear.low<0<linear.high
 fig.suptitle(f'Linear, block 13: upper endpoint {linear.high:+.6f} pp (includes zero)',fontsize=10)
 save('F01_level_changes',fig,pd.DataFrame(rows),'Four-to-two-level WAPE changes. (a) Individual 95% percentile intervals use eight-origin blocks and 4,000 replications. (b) Approximate simultaneous 95% intervals for 11 paired contrasts use 100,000 replications, RNG seed 20261111, and the indicated block lengths.','Negative Δ=lowerWAPE;panelAindividuallevelCI;panelBsimultaneous11Aseparatelyperblock;fixedforecasts','4.3 main')
 # Sensitivity: points with a zero reference, no uncertainty fabricated from four settings.
 sens=read(O/'data/calibration_sensitivity_changes.csv');conds=['weekly-h1','daily-h1','weekly-bands','daily-bands'];labels=['48 origins / h=1','330 origins / h=1','48 origins / bands','330 origins / bands'];fig,axs=plt.subplots(1,3,figsize=(10.7,4.2),layout='constrained',sharey=True);rows=[]
 for a,m in zip(axs,['ets_ana_weekly','xgboost','linear']):
  for col,off,c,name in [('airport_change_pp',-.12,'#317d93','Airport'),('total_change_pp',.12,'#8a587b','Sample total')]:
   z=sens[sens.model==m].set_index('condition').loc[conds];v=z[col].to_numpy();yy=np.arange(4)+off;a.plot(v,yy,'-o',c=c,lw=1,ms=5,label=name)
   rows.extend(dict(model=m,condition=co,level=name,error_change_pp=value) for co,value in zip(conds,v))
  a.axvline(0,c='.35',lw=.8);a.set(title=N[m],xlabel='Error change (pp)',yticks=range(4),yticklabels=labels,ylim=(3.45,-.45));a.grid(axis='x',alpha=.15);a.margins(x=.15)
 axs[0].legend(loc='lower left',fontsize=7);fig.suptitle('Four-level minus two-level WAPE; panel-specific horizontal ranges',fontsize=11)
 save('F05_calibration_sensitivity',fig,pd.DataFrame(rows),'Four-to-two-level error changes under four reconciliation-estimation settings. Points summarize the same 28-horizon evaluation; horizontal ranges vary by model. Lines connect settings within each evaluation level.','48/330origins;h1matrixestimationnot1-dayevaluation;noCI;freehorizontalrangeslabelled','4.4 main')
 # Composition: replace Linear with DLinear, retaining the planned contrasting cases.
 rnd=read(O/'data/random_mappings_all11.csv');fig,axs=plt.subplots(3,2,figsize=(8.6,7),layout='constrained');rng=np.random.default_rng(20261116)
 chosen=['xgboost','nlinear','dlinear'] # preserve manuscript model order among the selected cases
 for i,m in enumerate(chosen):
  for a,l in zip(axs[i],['airport','europe']):
   for j,k,c in zip(range(3),KS,C):
    z=rnd[(rnd.model==m)&(rnd.level==l)&(rnd.structure==k)];assert len(z)==30;q=z.iloc[0]
    a.boxplot(z.wape_pct,positions=[j],widths=.4,showfliers=False,manage_ticks=False,patch_artist=True,boxprops={'facecolor':c,'alpha':.17},medianprops={'color':'black'});a.scatter(j+rng.uniform(-.14,.14,30),z.wape_pct,c=c,s=10,alpha=.65);a.scatter(j,q.actual_wape_pct,c='black',marker='*',s=65,zorder=4);a.text(j,.98,f'{int(q.random_better_count)}/30',transform=a.get_xaxis_transform(),ha='center',va='top',fontsize=8)
   a.axhline(q.two_level_wape_pct,c='.4',ls='--',lw=.8);a.margins(y=.2);a.set(xticks=range(3),xticklabels=KN,ylabel='WAPE (%)',title=N[m]+' / '+('Airport' if l=='airport' else 'Sample total'));a.grid(alpha=.15)
 fig.legend(handles=[Line2D([0],[0],marker='*',ls='',c='black',label='Actual geography'),Line2D([0],[0],marker='o',ls='',c='.5',label='Random mapping'),Line2D([0],[0],ls='--',c='.5',label='Fixed two-level')],loc='lower center',bbox_to_anchor=(.5,-.025),ncol=3,frameon=False)
 save('F02_random_representative',fig,rnd[rnd.model.isin(chosen)],'Actual geography and 30 matched random hierarchies for XGBoost, NLinear, and DLinear. Stars mark actual WAPE, boxes random quartiles and medians, and dashed lines the fixed two-level reference. Counts indicate random mappings with lower WAPE.','Caseorderoriginalmodelsequence;XGBmeanvsposition;NLinearunfavorable;DLineargeographicadvantage;30notpvalues','4.5 main')
 # Airport distribution: the Q1/Q3 endpoints and improvement shares have distinct panels.
 pair=read(O/'data/airport_paired_changes.csv');summary=[]
 for m in MS:
  for k in KS:
   v=pair[(pair.model==m)&(pair.structure==k)].error_change_pp;assert len(v)==71;q1,med,q3=v.quantile([.25,.5,.75]);n=int((v<-1e-8).sum());summary.append(dict(model=m,structure=k,q1_pp=q1,median_pp=med,q3_pp=q3,iqr_pp=q3-q1,improved=n,improved_pct=100*n/71,airports=71))
 summary=pd.DataFrame(summary);fig,axs=plt.subplots(1,2,figsize=(10.3,6.9),layout='constrained',sharey=True)
 for i,m in enumerate(MS):
  for k,off,c in zip(KS,[-.22,0,.22],C):
   q=summary[(summary.model==m)&(summary.structure==k)].iloc[0];axs[0].hlines(i+off,q.q1_pp,q.q3_pp,color=c,lw=2.5);axs[0].scatter(q.median_pp,i+off,c=c,s=20,zorder=3);axs[1].scatter(q.improved_pct,i+off,c=c,s=22)
 for a in axs:a.set(yticks=range(11),yticklabels=[N[m] for m in MS],ylim=(10.65,-.65));a.grid(axis='x',alpha=.15)
 axs[0].axvline(0,c='.4',lw=.8);axs[0].set(title='(a) Median and interquartile interval',xlabel='Airport-specific error change (pp)');axs[1].axvline(50,c='.55',ls='--',lw=.7);axs[1].set(xlim=(0,100),title='(b) Airports with lower WAPE',xlabel='Improved airports (%)')
 fig.legend(handles=[Line2D([0],[0],c=c,marker='o',label=k) for c,k in zip(C,KN)],loc='lower center',bbox_to_anchor=(.5,-.025),ncol=3,frameon=False)
 save('F04_airport_distribution',fig,summary,'Airport-specific changes relative to two levels. (a) Points are medians and segments span Q1 to Q3. (b) Shares of 71 airports with lower WAPE use a tolerance of 1e-8 pp. Interquartile segments describe airport distributions.','NoCIforquartiles;medianQ1Q3actualpositions;negativechangesimprove;countimproved/71;all3structures','4.6 main')
 # Move the XGBoost quality explanation and its existing figure as one coherent block.
 rel43='sections/04_results/43_intermediate_hierarchies.tex';t=(PAPER/rel43).read_text();quality=''
 if r'\paragraph{XGBoost: State and Region inputs}' in t:
  start=t.index(r'\paragraph{XGBoost: State and Region inputs}');end=t.index('Airport-specific distributions in Section',start);quality=t[start:end];t=t[:start]+t[end:]
 t=t.replace(r'\subsection{Incremental Accuracy Effects of Intermediate Hierarchies}',r'\subsection{Intermediate-Level Effects}')
 t=t.replace('The same four upper bounds remain negative with four- or 13-origin blocks.', 'The baseline 4,000-replication intervals retain negative upper bounds at all three block lengths. With 100,000 replications, Linear\'s 13-origin interval includes zero across the three checked RNG seeds (Table~\\ref{tab:feedback3-bootstrap-stability}).')
 t=t.replace('Linear\'s primary upper bound is close to zero, at $-0.0006$ pp.', 'Linear therefore remains a boundary-sensitive comparison. The original primary upper bound is $-0.0006$ pp.')
 textfigure=block('F01_level_changes','fig:main-level-changes',META['F01_level_changes']['caption'])
 if 'fig:main-level-changes' not in t:t=t.replace(r'\input{tables/expansion}',r'\input{tables/expansion}'+'\n'+textfigure)
 t=t.replace('Airport-specific distributions in Section~\\ref{subsec:airport-level-heterogeneity} describe how these common-level changes are shared across locations.', 'Sections~\\ref{subsec:calibration-sensitivity} and~\\ref{subsec:matched-random} examine estimation and grouping conditions before Section~\\ref{subsec:airport-level-heterogeneity} describes the airport distributions.')
 write(rel43,t)
 rel='sections/04_results/45_calibration_sensitivity.tex';t=(PAPER/rel).read_text().replace(r'\subsection{Sensitivity to Reconciliation Estimation}',r'\subsection{Estimation Sensitivity}');t=t.replace('Table~\\ref{tab:artifact-S07-sensitivity} compares four calibration settings', 'Figure~\\ref{fig:feedback3-calibration-main} compares four calibration settings');t=t.replace('Grouping provides a second dimension', 'Detailed numerical results are in Table~\\ref{tab:artifact-S07-sensitivity}. Grouping provides a second dimension');t=replacefigure(t,'F05_calibration_sensitivity','fig:feedback3-calibration-main');write(rel,t)
 rel='sections/04_results/46_matched_random_hierarchies.tex';t=(PAPER/rel).read_text().replace(r'\subsection{Actual Geography and Matched Random Hierarchies}',r'\subsection{Geographic Composition}');t=t.replace('Table~\\ref{tab:artifact-S06-random-full} compares actual four-level geography with matched random groupings.', 'Figure~\\ref{fig:feedback3-random-main} compares actual geography with matched random groupings for three contrasting cases. XGBoost illustrates the distinction between mean performance and distributional position, DLinear a relative geographic advantage, and NLinear unfavorable geographic composition and expansion. The panels follow the manuscript model order. Table~\\ref{tab:artifact-S06-random-full} reports all 11 models.');t=replacefigure(t,'F02_random_representative','fig:feedback3-random-main')
 if quality and 'fig:intermediate-quality' not in t:t=t.replace(r'\FloatBarrier',quality+'\n'+r'\FloatBarrier')
 write(rel,t)
 rel='sections/04_results/44_airport_level_heterogeneity.tex';t=(PAPER/rel).read_text().replace(r'\subsection{Airport-Level Heterogeneity}',r'\subsection{Airport-Level Distribution}')
 if 'fig:main-airport-distribution' not in t:
  start=t.index('Table~\\ref{tab:artifact-T04-heterogeneity}');end=t.index('Coverage, median change',start)
  t=t[:start]+'Figure~\\ref{fig:main-airport-distribution} compares airport-specific changes for all three expanded structures. Panel (a) shows the median and the locations of Q1 and Q3; panel (b) shows the percentage of airports with lower WAPE. Table~\\ref{tab:artifact-T04-heterogeneity} in \\ref{app:airport-diagnostics} retains the exact counts and distribution summaries.\n'+block('F04_airport_distribution','fig:main-airport-distribution',META['F04_airport_distribution']['caption'])+'\n'+t[end:]
 t=t.replace('These distributions describe the primary estimation setting. Their dependence on covariance estimation is assessed under the four calibration conditions.', 'These airport distributions describe the primary setting; the preceding estimation and composition comparisons establish the conditions under which its common-level changes arise.')
 write(rel,t)
 rel='sections/appendix/06_airport_diagnostics.tex';t=(PAPER/rel).read_text()
 if r'\input{tables/heterogeneity}' not in t:
  idx=t.index(r'\subsection');t=t[:idx]+r'\subsection{Paired Airport Changes by Hierarchy}'+'\nTable~\\ref{tab:artifact-T04-heterogeneity} reports exact improvement counts, median changes and IQRs for the three expanded hierarchies.\n'+r'\input{tables/heterogeneity}'+'\n'+r'\FloatBarrier'+'\n'+t[idx:]
 write(rel,t)
 rel='sections/04_results/40_results.tex';t=(PAPER/rel).read_text();t=t.replace('The results move from Base forecasting and minimal reconciliation to the accuracy value of intermediate levels. Airport distributions then describe how changes are shared, followed by the estimation and grouping comparisons that establish their conditions.', 'The results move from Base forecasting and minimal reconciliation to intermediate-level effects, followed by estimation sensitivity, geographic composition, and the distribution of changes across airports.')
 lines=t.splitlines();lines=[x for x in lines if not x.startswith(r'\input{sections/04_results/44_')];lines.append(r'\input{sections/04_results/44_airport_level_heterogeneity}');write(rel,'\n'.join(lines)+'\n')
 # Update the handoff, portable snippets, manifest and validation in place, preserving source statistics.
 for name,meta in META.items():(O/'figures'/f'{name}.tex').write_text(block(name,'fig:artifact-'+name.replace('_','-'),meta['caption']).replace('figures/pipeline/','figures/pdf/'))
 validation=json.loads((O/'validation.json').read_text());oldmeta={x['id']:x for x in validation['figure_metadata']};oldmeta.update(META);validation['figure_metadata']=list(oldmeta.values())
 caps=pd.DataFrame(validation['figure_metadata']);caps.to_csv(O/'captions.csv',index=False)
 for p in (PAPER/'tables').glob('*.tex'):shutil.copyfile(p,O/'tables'/p.name)
 refs=[];labels=[]
 for p in PAPER.rglob('*.tex'):
  t=p.read_text();refs+=re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',t);labels+=re.findall(r'\\label\{([^}]+)\}',t)
 assert len(labels)==len(set(labels)) and not set(refs)-set(labels)
 text=(PAPER/'sections/04_results/40_results.tex').read_text();sequence=re.findall(r'\\input\{sections/04_results/([^}]+)\}',text);assert [x[:2] for x in sequence]==['41','42','43','45','46','44']
 maintext='\n'.join((PAPER/'sections/04_results'/f'{x}.tex').read_text() for x in sequence);assert len(re.findall(r'\\input\{tables/',maintext))==3
 assert r'\input{tables/heterogeneity}' not in maintext
 assert maintext.count(r'\begin{figure}')==5 and maintext.count(r'\label{fig:intermediate-quality}')==1
 for name in META:
  with Image.open(O/'figures/png'/f'{name}.png') as im:im.verify()
 for m in MS:
  for k in KS:
   r=summary[(summary.model==m)&(summary.structure==k)].iloc[0];assert abs(r.q3_pp-r.q1_pp-r.iqr_pp)<1e-12
 # Preview only the four main scientific figures.
 fig,axs=plt.subplots(2,2,figsize=(14,12),layout='constrained')
 for ax,name in zip(axs.flat,['F01_level_changes','F05_calibration_sensitivity','F02_random_representative','F04_airport_distribution']):ax.imshow(plt.imread(O/'figures/png'/f'{name}.png'));ax.axis('off');ax.set_title(name)
 fig.savefig(O/'previews/main_results.png',dpi=140,bbox_inches='tight');plt.close(fig)
 checks=dict(results_order=sequence,main_tables=3,main_core_figures=4,main_explanatory_figures=1,individual_intervals=22,simultaneous_intervals=33,linear_block13_includes_zero=True,airport_summary_groups=33,table4_appendix_only=True,labels_and_references=True,compiled=False,training=False)
 validation['main_layout']=checks;validation['source_sha256'].update(SOURCES);(O/'validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2)+'\n')
 (O/'main_layout_review.md').write_text('# 본문 Results 그림 배치 검토\n\n4.1 Base → 4.2 Minimal → 4.3 Intermediate → 4.4 Estimation → 4.5 Composition → 4.6 Airport distribution 순서로 연결했다. 파일명은 기존 참조를 보존하기 위해 유지했으며 실제 번호는 input 순서를 따른다.\n\n- 대표 결과 그림: 수준별 개별 percentile 구간(블록8·4,000회)과 A 동시구간(블록4/8/13·100,000회·seed20261111)을 두 패널로 구분했다. 동시구간은 블록길이별11개 A 가족이며 두 수준 모두 개선을 검증하는 구간이 아니다. Linear13원점은0포함을 표시했다.\n- 민감도: heatmap을0기준 점·연결선으로 대체했다. 연결선은 같은 수준의 네 설정을 잇고, 불확실성 구간을 뜻하지 않는다. 모형마다 x축 범위가 다름을 표시했다.\n- 무작위: XGBoost·NLinear·DLinear를 기존 모형 순서로 제시한다. 선정 이유는 혼합 결과·불리한 사례·지리적 상대 이점이며, 전체11모형 자료는 부록에 유지했다. XGBoost 직접예측 품질 설명과 그림을4.5로 이동했다.\n- 공항 분포: Q1–Q3의 실제 위치와 중앙값, 개선 공항 비율을 두 패널로 표시했다. 사분위 구간은 공항 분포이며 신뢰구간이 아니다. 세 계층구조를 모두 비교하며 정확한 수치는 기존 Table4를 부록F로 옮겨 보존했다.\n\n본문은 표3개·핵심그림4개·XGBoost 설명그림1개다. 원자료·예측·통계 결과는 수정하지 않았다. 전체 TeX 컴파일은 하지 않았으므로 최종 페이지의 위치는 Overleaf에서 확인해야 한다.\n\n[본문 그림 미리보기](previews/main_results.png)\n')
 guide=(O/'artifact_handoff.md').read_text();section='\n## 최신 본문 배치\n\n[본문 배치 검토](main_layout_review.md)에 따른4.3~4.6 그림으로 갱신했다. 이전 F05 heatmap과 F04 ECDF의 설명 대신 최신 captions.csv와 main_layout_review.md를 사용한다. 본문은 표3개·핵심그림4개·설명그림1개이며 Table4는 부록F에 있다.\n'
 if '## 최신 본문 배치' not in guide:guide+=section
 (O/'artifact_handoff.md').write_text(guide)
 prior=json.loads((O/'changed_files.json').read_text());(O/'changed_files.json').write_text(json.dumps(sorted(set(prior+CHANGES)),ensure_ascii=False,indent=2)+'\n');shutil.copyfile(__file__,O/'code/layout_atm_main_figures.py')
 (O/'code/README.md').write_text('Latest entry point: scripts/layout_atm_main_figures.py (also supplied here). Use the airport Python environment. It consumes verified saved statistics, regenerates four main figures and updates Results order and figure/table inputs. It performs no training or TeX compilation. The earlier feedback3 generator is a prior-stage reference; running it alone restores the prior layout.\n')
 mf=json.loads((O/'artifact_manifest.json').read_text());mf['revision']='feedback3_main_layout_20261116';mf['artifacts']=[];mf['source_results'] += [dict(path=p,sha256=h) for p,h in SOURCES.items()]
 for p in sorted(O.rglob('*')):
  if p.is_file() and p.name not in ['artifact_manifest.json','ARTIFACTS_READY.json']:
   mf['artifacts'].append(dict(path=str(p.resolve()),sha256=sha(p),bytes=p.stat().st_size,generation_code=str(O/'code/layout_atm_main_figures.py'),source_results=list(SOURCES),units='WAPE%;changes/intervals pp;improvedshares%;quartilesdistributionnotCI',calculation_definition='See main_layout_review.md, data column names and validation.json figure metadata.'))
 (O/'artifact_manifest.json').write_text(json.dumps(mf,ensure_ascii=False,indent=2)+'\n')
 for x in mf['artifacts']:assert sha(x['path'])==x['sha256']
 ready=dict(status='ready',revision=mf['revision'],created_kst=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),input_EXPERIMENT_READY_sha256=sha(ROOT/'outputs/atm_pipeline_handoff/EXPERIMENT_READY.json'),artifact_handoff=dict(path=str(O/'artifact_handoff.md'),sha256=sha(O/'artifact_handoff.md')),artifact_manifest=dict(path=str(O/'artifact_manifest.json'),sha256=sha(O/'artifact_manifest.json')),checks=checks)
 tmp=O/'.ARTIFACTS_READY.json.tmp';tmp.write_text(json.dumps(ready,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,O/'ARTIFACTS_READY.json');print(json.dumps(checks))
if __name__=='__main__':main()
