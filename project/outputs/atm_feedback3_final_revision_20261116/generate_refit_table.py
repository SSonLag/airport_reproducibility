from pathlib import Path
import csv,argparse
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);p.add_argument('--output',type=Path);args=p.parse_args();R=args.root;target=args.output or R/'reproduced/a_final_fit_replication.tex';target.parent.mkdir(parents=True,exist_ok=True)
D=R/'outputs/atm_feedback3_accuracy_review_20261116/rerun';base=list(csv.DictReader((D/'base_comparison.csv').open()));effect=list(csv.DictReader((D/'effect_comparison.csv').open()))
lines=[r'\begin{table}[!htbp]',r'\centering\footnotesize',r'\setlength{\tabcolsep}{3pt}',r'\caption{Same-seed final-fit replication: Base accuracy and hierarchy error changes}',r'\label{tab:final-fit-replication}',r'\resizebox{\linewidth}{!}{%',r'\begin{tabular}{llrrrrr}',r'\toprule',r'Model & Execution & Base Airport & Base Total & $\Delta_{\mathrm{Airport}}$ & $\Delta_{\mathrm{Total}}$ & $A$ \\',r'\midrule']
for model,name in [('linear','Linear'),('dlinear','DLinear'),('olinear','OLinear')]:
 for execution,label in [('original','Original'),('rerun','CPU refit')]:
  br={x['level']:x for x in base if x['model']==model};er=next(x for x in effect if x['model']==model and x['execution']==execution);field='original_base_wape' if execution=='original' else 'rerun_base_wape'
  vals=[f"{float(br[level][field]):.6f}" for level in ['airport','europe']]+[f"{float(er[k]):+.6f}" for k in ['airport_change','total_change','A']]
  lines.append(name+' & '+label+' & '+' & '.join(vals)+r' \\')
lines +=[r'\bottomrule',r'\end{tabular}}',r'\par\smallskip\begin{minipage}{\linewidth}\scriptsize Base WAPE is in \%; four-level minus two-level changes and $A$ are in pp. Each refit uses the selected candidate and seeds 2021--2023, fitting through 31 December 2021 on CPU. Reconciliation uses the corresponding 48-origin calibration ensemble. Rows evaluate the seed-mean prediction.\end{minipage}',r'\end{table}']
target.write_text('\n'.join(lines)+'\n')
