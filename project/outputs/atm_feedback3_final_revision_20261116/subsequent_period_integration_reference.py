from pathlib import Path
import json,csv,hashlib
R=Path.cwd();P=R/'docs/paper_ATM_eng';O=R/'outputs/atm_feedback3_final_revision_20261116';A=R/'outputs/atm_additional_period_analysis_20261116';v=json.loads((A/'verification.json').read_text());assert v['status']=='passed' and not v['failures'];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for path,h in v['source_sha256'].items():assert sha(Path(path))==h,path
rows=list(csv.DictReader((A/'independent_metrics.csv').open()));comparison=list(csv.DictReader((A/'period_comparison.csv').open()));out=[r'\begin{table}[!htbp]',r'\centering\footnotesize',r'\setlength{\tabcolsep}{3.5pt}',r'\caption{Fixed-model subsequent-period accuracy, April--September 2026}',r'\label{tab:subsequent-period}',r'\resizebox{\linewidth}{!}{%',r'\begin{tabular}{llrrrr}',r'\toprule',r'Model & Forecast set & Airport WAPE & Total WAPE & $\Delta_{\mathrm{Airport}}$ & $\Delta_{\mathrm{Total}}$ \\',r'\midrule']
for model,name in [('dlinear','DLinear'),('olinear','OLinear')]:
 for k,label in [('base','Base'),('2','2-level'),('3-state','+State'),('3-region','+Region'),('4','+State+Region')]:
  method='Unreconciled' if k=='base' else 'MinT-S';structure='2' if k=='base' else k
  a={r['level']:r for r in rows if r['model']==model and r['structure']==structure and r['method']==method and r['lead']=='all'};vals=[f"{float(a[level]['wape_pct']):.3f}" for level in ['airport','europe']]
  if k=='base':vals+=['--','--']
  else:
   for level in ['airport','europe']:
    row=next(r for r in comparison if r['model']==model and r['period']=='2026_AprSep' and r['structure']==k and r['level']==level);d=-float(row['gain_2_minus_k_pp']);vals.append('0.000' if abs(d)<.0005 else f'{d:+.3f}')
  out.append(name+' & '+label+' & '+' & '.join(vals)+r' \\')
out +=[r'\bottomrule',r'\end{tabular}}',r'\par\smallskip\begin{minipage}{\linewidth}\scriptsize WAPE is in \%; changes are expanded-structure minus two-level WAPE in pp. Original 2021 year-end weights and 2022 reconciliation matrices are fixed. The evaluation covers 22 weekly origins and 28 horizons, with targets from 6 April to 27 September 2026.\end{minipage}',r'\end{table}']
(P/'tables/a_subsequent_period.tex').write_text('\n'.join(out)+'\n')
(P/'sections/appendix/09_subsequent_period.tex').write_text(r'''\section{Fixed-Model Subsequent-Period Evaluation}
\label{app:subsequent-period}
\subsection{Forecasts with Fixed Fitting and Reconciliation}
Table~\ref{tab:subsequent-period} evaluates DLinear and OLinear using 22 weekly origins in April--September 2026. The first target date is 6 April and the final target date is 27 September. The original 2021 year-end weights, preprocessing, three seeds, and 2022 MinT-S matrices are held fixed. Observations available at each origin update the 364-day input window.
\input{tables/a_subsequent_period}

\subsection{Level-Specific and Airport-Specific Changes}
Adding both intermediate levels increases Airport WAPE by $+0.109$ pp for DLinear and $+0.345$ pp for OLinear, while reducing Total WAPE by $-0.543$ and $-0.214$ pp. DLinear's reconciled forecasts have lower WAPE than Base at both levels in all four structures. OLinear's Base forecasts have lower WAPE than its reconciled alternatives at both levels. This distinguishes reconciliation relative to Base from expansion relative to two levels.

DLinear improves at 37 airports and OLinear at 27 when moving from two to four levels. Of the airports improved in the primary period, 30 for DLinear and 25 for OLinear also improve in the subsequent period. These counts describe the persistence and redistribution of local effects. Comparisons over April--September targets in 2023--2025 are retained in the archive. The subsequent-period assessment covers two fixed models and reports descriptive accuracy and airport distributions.
\FloatBarrier
''')
p=P/'sections/appendix/00_appendix.tex';s=p.read_text();s+='\n\\input{sections/appendix/09_subsequent_period}\n';p.write_text(s)
p=P/'sections/03_experimental_design/36_sensitivity_and_random.tex';s=p.read_text();s+=r'''
\paragraph{Subsequent-period evaluation}
DLinear and OLinear are additionally evaluated over April--September 2026 using their original 2021 year-end weights and 2022 reconciliation matrices. The 22 weekly origins retain the 364-day input and 28-day horizon. This fixed-model assessment compares Base accuracy, hierarchy effects, and the distribution of airport changes; results are reported in \ref{app:subsequent-period}.
''';p.write_text(s)
p=P/'sections/03_experimental_design/31_hierarchical_forecasts.tex';s=p.read_text().replace('The study period is 1 January 2016 to 31 March 2026.','The primary study period is 1 January 2016 to 31 March 2026. A subsequent-period assessment for DLinear and OLinear covers April--September 2026 (\\ref{app:subsequent-period}).');p.write_text(s)
p=P/'sections/05_discussion/52_intermediate_hierarchies.tex';s=p.read_text();s+=r'''
The fixed-model subsequent-period assessment in \ref{app:subsequent-period} adds a temporal comparison. Both DLinear and OLinear reduce Total error through four-level expansion while increasing Airport error. Their Base-relative outcomes differ: DLinear benefits from reconciliation at both levels, whereas OLinear has its lowest error with Base forecasts. Target level, comparison reference, and evaluation period therefore remain part of the assessment.
''';p.write_text(s)
p=P/'sections/05_discussion/55_limitations.tex';s=p.read_text().replace('An unused subsequent period would assess their transfer to new observations.','The April--September 2026 assessment extends the comparison to two fixed models. Additional models and further periods would broaden that temporal assessment.');p.write_text(s)
p=P/'sections/06_conclusion.tex';s=p.read_text().replace('Airport-specific distributions describe the breadth and magnitude of the accompanying local changes.','Airport-specific distributions describe the breadth and magnitude of the accompanying local changes. The two-model subsequent-period assessment also combines lower Total error with higher Airport error under four-level expansion.');p.write_text(s)
(O/'subsequent_period_provenance.json').write_text(json.dumps(dict(status='verified_saved_results_incorporated',source_verification=str(A/'verification.json'),source_files_hash_checked=len(v['source_sha256']),new_inference_performed=False,source_sign='2 minus k, positive improvement',manuscript_sign='k minus 2, negative improvement',scope='two models, 22 origins, no new statistical significance claims'),indent=2))
print('incorporated verified subsequent-period assessment')
