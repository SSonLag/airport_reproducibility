from pathlib import Path
import os,shutil,json,hashlib,re
os.environ['MPLCONFIGDIR']='/tmp/atm_plot_revision_mpl'
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R=Path(__file__).resolve().parents[3]; O=R/'outputs/atm_plot_revision_20261118'; P=R/'docs/paper_ATM_eng'; D=R/'outputs/atm_pipeline_artifacts/data'
for x in ['pdf','png','data','before']:(O/x).mkdir(exist_ok=True)
ms=['ets_ana_weekly','sarima_auto_weekly','ridge','lasso','xgboost','lstm','linear','nlinear','dlinear','olinear','timemixer'];names=['ETS','SARIMA','Ridge','Lasso','XGBoost','LSTM','Linear','NLinear','DLinear','OLinear','TimeMixer']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
changed=[]
def backup(rel):
 f=P/rel;b=O/'before'/rel;b.parent.mkdir(parents=True,exist_ok=True)
 if f.exists() and not b.exists():shutil.copy2(f,b)
def save(fig,name,rel):
 for ext in ['pdf','png']:fig.savefig(O/ext/(name+'.'+ext),bbox_inches='tight',**({'dpi':180} if ext=='png' else {}))
 backup(rel);shutil.copy2(O/'pdf'/(name+'.pdf'),P/rel);changed.append(rel);plt.close(fig)
df=pd.read_csv(D/'source_reconciliation_metrics.csv');print('methods',df.method.unique());print('structures',df.structure.unique())
ks=['2_airport_europe','3_airport_state_europe','3_airport_region_europe','4_full'];markers=['o','^','s','D'];kn=['Minimal','+State','+Region','Full'];rows=[]
for m in ms:
 for k in ks:
  q=df[(df.model==m)&(df.structure==k)&(df.method=='MinT-S')&(df.lead=='all')&df.level.isin(['airport','europe'])]
  assert len(q)==2,(m,k,len(q))
  rows.append({'model':m,'structure':k,'airport':q[q.level=='airport'].wape_pct.iloc[0],'total':q[q.level=='europe'].wape_pct.iloc[0]})
v=pd.DataFrame(rows);v.to_csv(O/'data/airport_total_performance.csv',index=False)
colors=plt.cm.tab20(np.linspace(0,1,11));fig,axs=plt.subplots(1,2,figsize=(11,5.6));fig.subplots_adjust(bottom=.29,wspace=.24,top=.84)
for a in axs:
 for i,m in enumerate(ms):
  q=v[v.model==m]
  for j,k in enumerate(ks):
   r=q[q.structure==k].iloc[0];a.scatter(r.airport,r.total,c=[colors[i]],marker=markers[j],s=40,edgecolors='.25',linewidths=.35,zorder=3)
 for i,m in enumerate(ms[:2]):
  q=df[(df.model==m)&(df.structure==ks[0])&(df.method=='Bottom-Up')&(df.lead=='all')&df.level.isin(['airport','europe'])]
  assert len(q)==2
  a.scatter(q[q.level=='airport'].wape_pct.iloc[0],q[q.level=='europe'].wape_pct.iloc[0],c=[colors[i]],marker='*',s=140,edgecolors='black',linewidths=.6,zorder=5)
 a.set(xlabel='Airport WAPE (%)',ylabel='Total WAPE (%)');a.grid(alpha=.17)
axs[0].set_title('(a) All models');axs[1].set(title='(b) Detail',xlim=(6.1,9.4),ylim=(3.45,6.95))
fig.legend(handles=[Line2D([],[],marker=x,ls='',color='.3',label=n) for x,n in zip(markers+['*'],kn+['BU (ETS / SARIMA)'])],loc='upper center',bbox_to_anchor=(.5,.99),ncol=5,frameon=False)
fig.legend(handles=[Line2D([],[],marker='o',ls='',color=colors[i],label=n) for i,n in enumerate(names)],loc='lower center',bbox_to_anchor=(.5,.015),ncol=6,frameon=False)
save(fig,'C04_airport_total_performance','figures/discussion/C04_airport_total_performance.pdf')
t=pd.read_csv(D/'F06_airport_thresholds.csv');taus=sorted(t.tau_pp.unique());assert len(taus)==4
fig,axs=plt.subplots(1,4,figsize=(11,5.1),sharey=True);fig.subplots_adjust(left=.12,right=.99,bottom=.27,top=.88,wspace=.15)
for a,tau in zip(axs,taus):
 q=t[(t.structure.astype(str)=='4')&np.isclose(t.tau_pp,tau,rtol=0,atol=1e-12)].set_index('model').loc[ms];left=np.zeros(11)
 for col,c in [('improved_pct','#44876b'),('near_equal_pct','#d7d7d7'),('worsened_pct','#bd6666')]:
  a.barh(np.arange(11),q[col],left=left,color=c,height=.72);left+=q[col].to_numpy()
 assert np.allclose(left,100)
 a.set(xlim=(0,100),xticks=[0,50,100],xlabel='Airports (%)',title=('Numerical tolerance' if tau<1e-7 else f'{tau:g} pp'));a.set_yticks(range(11),names);a.grid(axis='x',alpha=.15)
axs[0].invert_yaxis()
fig.legend(handles=[Line2D([],[],lw=8,c=c,label=l) for c,l in [('#44876b','Improved: change < -threshold'),('#d7d7d7','Within threshold'),('#bd6666','Worsened: change > threshold')]],loc='lower center',bbox_to_anchor=(.5,.025),ncol=3,frameon=False,fontsize=8)
save(fig,'F06_airport_thresholds','figures/pipeline/F06_airport_thresholds.pdf')
# Replace only the repeated composition headers.
rel='tables/expansion.tex';backup(rel);p=P/rel;s=p.read_text();lines=s.splitlines()
for i,l in enumerate(lines):
 if l.startswith('Model & '):lines[i]='Model & Minimal & +State & +Region & Full & '+r'\shortstack{$\Delta$\\$(4;2)$} & Minimal & +State & +Region & Full & \shortstack{$\Delta$\\$(4;2)$} \\'
s='\n'.join(lines)+'\n';s=s.replace('Both column blocks use the same included hierarchy.','Minimal includes Airport and Total; +State and +Region add the indicated intermediate level; Full includes both. Both column blocks use the same included hierarchy.');p.write_text(s);changed.append(rel)
rel='sections/05_discussion/51_intermediate_forecast_value.tex';backup(rel);p=P/rel;s=p.read_text();s=s.replace('Figure~\\ref{fig:discussion-error-accounting} relates the paired level changes to the aggregate benefit. ','');s=s.replace('The waterfall represents the identity $\\Delta_{\\mathrm{Total}}=\\Delta_{\\mathrm{Airport}}+A_f$, relating the two observed changes through their paired contrast.','The observed changes are related by:\n\\begin{equation}\n\\Delta_{\\mathrm{Total},f}=\\Delta_{\\mathrm{Airport},f}+A_f.\n\\label{eq:discussion-error-accounting}\n\\end{equation}\n\nFigure~\\ref{fig:airport-total-performance} places the four hierarchy compositions on the same absolute-accuracy scale. XGBoost with State has lower Total WAPE than the ETS and SARIMA BU benchmarks, while both benchmarks have lower Airport WAPE. LSTM improves with the full hierarchy but retains larger errors than the other models. These comparisons distinguish improvements within a model from accuracy relative to strong forecasting alternatives.')
a=s.index('\\begin{figure}');b=s.index('\\end{figure}',a)+len('\\end{figure}')
s=s[:a]+r'''\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth,height=0.60\textheight,keepaspectratio]{figures/discussion/C04_airport_total_performance.pdf}
\caption{Airport and Total WAPE under four MinT-S hierarchy compositions in the primary evaluation period. Stars show ETS and SARIMA BU benchmarks. Panel (b) enlarges the central range. Lower values on both axes indicate higher accuracy.}
\label{fig:airport-total-performance}
\end{figure}'''+s[b:];p.write_text(s);changed.append(rel)
(O/'changed_files.md').write_text('# Overleaf 변경 파일\n\n'+''.join('- `'+x+'`\n' for x in changed)+'\nMain document 변경 없음. 산술 분해 그림을 식과 절대 WAPE 산점도로 교체. Table 3 헤더 축약. Fig. F.1 범례 위치 조정. Fig. 3 활성 PDF는 이미 Linear 표기여서 수정 불필요. 컴파일 미실행.\n')
(O/'verification.json').write_text(json.dumps({'scatter_rows':len(v),'threshold_rows':len(t),'changed_files':changed,'compiled':False,'source_sha256':{str(D/n):hashlib.sha256((D/n).read_bytes()).hexdigest() for n in ['source_reconciliation_metrics.csv','F06_airport_thresholds.csv']}},indent=2))
print('DONE',changed)
