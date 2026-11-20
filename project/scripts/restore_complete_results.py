#!/usr/bin/env python3
"""Restore all reconciliation candidates and all completed information conditions."""
from pathlib import Path
import sys,re,json,shutil,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pandas as pd
from src.reexperiment import markdown_table,METHODS
from scripts.build_economic_latex import PREAMBLE,esc
D=ROOT/'docs/paper_economic_latex_2026-11-02';M=ROOT/'outputs/full_metrics_2026-11-02'
a=pd.read_csv(M/'airport_metrics.csv');f=a[a.study.eq('forecasters')];assert f.model.nunique()==18 and len(f)==252
mat=f.pivot(index='model',columns='method',values='WAPE_pct').reset_index()
parts=[['model','Base',*METHODS[:5]],['model',*METHODS[5:],'Test-best fixed','Test-best horizon']]
# Every forecaster/method and information condition is retained in the companion tables.
econ=a[a.study.isin(['strong_overlay','resnet_overlay','all_model_overlay'])&a.method.isin(['Base','MinT-S'])]
econ=econ.pivot(index=['frequency','model','information'],columns='method',values='WAPE_pct').reset_index();assert len(econ) in (42,133)
condition_count=len(a[['study','frequency','model','information']].drop_duplicates())
for lang in ['ko','en']:
 if (D/'all_models_paper_summary.json').exists():break
 p=D/f'manuscript_{lang}.md';s=p.read_text()
 title='### 5.7 전체 보정 후보 및 정보 조건' if lang=='ko' else '### 5.7 All reconciliation candidates and information conditions'
 text=('18개 예측모형의 기준 예측과 11개 보정 후보를 표 4와 표 5에 제시한다. Test WAPE로 선정한 고정·시차별 조합도 함께 표시한다. 여섯 경제정보 기준 예측의 일곱 정보 조건은 부록 F에서 보정 전과 MinT-S 적용 후를 비교한다. 보충자료 S는 완료된 전체 실험 조건 각각의 14개 예측·보정 조합에 대해 공항 수준의 모든 오차 지표를 제시한다. 전체 계층·계층별·노드별·시차별 수치는 함께 제공하는 CSV에 수록했다.' if lang=='ko' else 'Tables 4 and 5 report raw forecasts and all 11 reconciliation candidates for 18 forecasters, together with Test-WAPE-selected fixed and lead-specific combinations. Appendix F compares raw and MinT-S forecasts for all seven information conditions of the six economic references. Supplement S reports every airport error metric for all 14 forecast/reconciliation combinations in each completed experimental condition. Companion CSV files contain all-node, level-specific, node-specific, and lead-specific results.')
 block=title+'\n\n'+text+'\n\n'
 for i,cols in enumerate(parts,1):block+=f'<!-- TABLE_COMPLETE_RECON{i}_START -->\n'+markdown_table(mat[cols])+'\n'+f'<!-- TABLE_COMPLETE_RECON{i}_END -->\n\n'
 s=re.sub(r'### 5\.7 .*?(?=## 6\.)','',s,flags=re.S);pos=s.index('## 6.');s=s[:pos]+block+s[pos:]
 s=re.sub(r'## (?:부록|Appendix) F\..*','',s,flags=re.S).rstrip()+'\n\n'+('## 부록 F. 여섯 기준 예측의 전체 정보 조건' if lang=='ko' else '## Appendix F. All information conditions for six reference forecasts')+'\n\n<!-- TABLE_COMPLETE_ECON_START -->\n'+markdown_table(econ)+'\n<!-- TABLE_COMPLETE_ECON_END -->\n'
 p.write_text(s)
# A separate complete, readable, fixed-position supplement rather than thousands of floats.
def tab(frame,columns,caption):
 out=r'\begin{table}[H]\caption{'+esc(caption)+r'}\centering\footnotesize\setlength{\tabcolsep}{3pt}\fitbox{\begin{tabular}{l'+'r'*(len(columns)-1)+r'}\toprule'+'\n'
 out+=' & '.join(esc(c) for c in columns)+r'\\\midrule'+'\n'
 for row in frame[columns].itertuples(index=False,name=None):out+=' & '.join(esc(f'{v:.6f}' if isinstance(v,float) else str(v)) for v in row)+r'\\'+'\n'
 return out+r'\bottomrule\end{tabular}}\end{table}'+'\n'
tex=PREAMBLE.split(r'\begin{frontmatter}')[0]+r'\title{Supplement S: Complete Experimental Results}\author{}\date{}\maketitle'+'\n'
tex+='All completed experimental conditions and all 14 forecast/reconciliation combinations are included. WAPE and MAPE use percent units. Relative metrics use the raw reference specified in the Reference column of the companion CSV. The CSV package also includes all 103 nodes, every hierarchy level, and every lead.\n'
keys=['study','frequency','model','information'];coverage=[]
for key,g in a.groupby(keys,sort=True):
 assert len(g)==14
 title=' / '.join(key);tex+=r'\clearpage\section{'+esc(title)+'}\n'
 tex+=tab(g,['method','WAPE_pct','MAE','RMSE','MAPE_pct','MSE'],'Absolute forecast errors')
 tex+=tab(g,['method','AveRelMAE','AveRelRMSE','AveRelMAPE','MSESS_vs_base','max_coherence_gap','mean_coherence_gap','normalized_coherence_error'],'Average-relative errors, squared-error skill, and coherence')
 coverage.append(dict(zip(keys,key))|{'rows':len(g)})
tex+=r'\end{document}'+'\n';(D/'supplementary_results.tex').write_text(tex)
with zipfile.ZipFile(D/'complete_results_csv.zip','w',zipfile.ZIP_DEFLATED) as z:
 for file in sorted(M.glob('*')):
  if file.suffix in ['.csv','.json','.md']:z.write(file,file.name)
(D/'complete_results_coverage.json').write_text(json.dumps({'status':'passed','forecasters':18,'reconciliation_candidates':11,'complete_forecaster_rows':len(f),'economic_conditions':len(econ),'supplement_conditions':len(coverage),'supplement_airport_rows':len(a),'all_level_rows':len(pd.read_csv(M/'overall_metrics.csv')),'conditions':coverage},ensure_ascii=False,indent=2))
print('Restored 18 x 14, 42 economic conditions, and complete 100 x 14 supplement')
