#!/usr/bin/env python3
"""Recompute all agreed errors from preserved forecasts, never train or select by new metrics."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from types import SimpleNamespace
from src.full_metrics import summarize,ratios,METRICS
from src.module.common import write_json,source
from src.reexperiment import make_context,markdown_table
OUT=ROOT/'outputs/full_metrics_2026-11-02'
EXT=ROOT/'outputs/resnet_extension_cuda_2026-11-02'
OLD=ROOT/'outputs/reexperiment_2026-11-01_converged'


def collections():
    # Prefer newly evaluated files when available; original sixteen remain byte-preserved.
    models={p.parent.name:p for p in (OLD/'reconciliation').glob('*/forecasts.npz')}
    models.update({p.parent.name:p for p in (EXT/'reconciliation').glob('*/forecasts.npz')})
    for model,path in sorted(models.items()):yield 'forecasters','daily',model,'base',path,path
    roots=[('strong_overlay',ROOT/'outputs/strong_economic_overlay_2026-11-02'),('resnet_overlay',EXT/'economic'),('pooled_economics',ROOT/'outputs/economic_information_2026-11-02'),('seasonal_residual',ROOT/'outputs/economic_information_2026-11-02/seasonal_residual')]
    unified=ROOT/'outputs/all_model_economics_2026-11-02'
    if (unified/'completion.json').exists():roots=[('all_model_overlay',unified)]+[r for r in roots if r[0] not in ('strong_overlay','resnet_overlay')]
    for study,root in roots:
        for path in sorted((root/'reconciliation').glob('*/*/*/forecasts.npz')):
            freq,model,info=path.relative_to(root/'reconciliation').parts[:3]
            ref=root/'reconciliation'/freq/model/('base' if study in ('strong_overlay','resnet_overlay','all_model_overlay') else 'history')/'forecasts.npz'
            if not ref.exists():raise FileNotFoundError(ref)
            yield study,freq,model,info,path,ref


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    args=SimpleNamespace(legacy_root=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'),output_dir=OUT,device='cpu',workers=2,seeds=[2021,2022,2023],epochs=100,patience=10,batch_size=32)
    ctx=make_context(args);h=ctx.hierarchy;s=h['summing_matrix'];sl=h['level_slices']['airport'];positions={'overall':slice(None),**h['level_slices']}
    pooled=[];horizons=[];nodes=[];coherence=[];sources=[];files=0
    for study,freq,model,info,path,ref in collections():
        files+=1;sources.append(source(path))
        with np.load(path) as z:
            y=z['actual'];preds={k:z[k] for k in z.files if k!='actual'}
        with np.load(ref) as z:
            assert np.array_equal(y,z['actual']);base=z['Base']
        horizon=28 if freq=='daily' else 6
        assert y.ndim==2 and y.shape[1]==103 and len(y)%horizon==0
        tag={'study':study,'frequency':freq,'model':model,'information':info,'relative_reference':'raw_base' if study in ('forecasters','strong_overlay','resnet_overlay','all_model_overlay') else 'history_raw'}
        for method,p in preds.items():
            t={**tag,'method':method}
            for level,ix in positions.items():
                row,pm,bm=summarize(y,p,base,ix);pooled.append({**t,'level':level,**row})
                if level=='overall':
                    rel={k:ratios(pm[k],bm[k]) for k in METRICS}
                    names=sum([h['level_nodes'][v] for v in ('europe','region','state','airport')],[])
                    for i,name in enumerate(names):nodes.append({**t,'node':name,**{k:float(pm[k][i]) for k in METRICS},**{'Rel'+k:float(rel[k][i]) for k in METRICS}})
            for lead in range(1,horizon+1):
                ix=np.arange(lead-1,len(y),horizon)
                for level,pos in positions.items():
                    row,_,_=summarize(y[ix],p[ix],base[ix],pos);horizons.append({**t,'lead':lead,'level':level,**row})
            gap=np.abs(p-p[:,sl]@s.T)
            coherence.append({**t,'max_coherence_gap':float(gap.max()),'mean_coherence_gap':float(gap.mean()),'normalized_coherence_error':float(gap.sum()/max(np.abs(p).sum(),1e-12))})
        print('Full metrics',study,freq,model,info,flush=True)
    frames={name:pd.DataFrame(rows) for name,rows in [('overall_metrics',pooled),('horizon_metrics',horizons),('node_metrics',nodes),('coherence_metrics',coherence)]}
    for name,frame in frames.items():frame.to_csv(OUT/f'{name}.csv',index=False)
    a=frames['overall_metrics'];co=frames['coherence_metrics'];keys=['study','frequency','model','information','method']
    display=a[a.level.eq('airport')].merge(co,on=keys)
    display.to_csv(OUT/'airport_metrics.csv',index=False)
    # All three paths use the raw reference for relative metrics, permitting direct comparison.
    main=display[display.study.isin(['strong_overlay','resnet_overlay','all_model_overlay'])&display.information.isin(['base','gdp_esi'])&display.method.isin(['Base','MinT-S'])].copy()
    main['path']=main.information.map({'base':'Baseline','gdp_esi':'Economic'})+main.method.map({'Base':'','MinT-S':'+Recon'})
    main.to_csv(OUT/'three_path_all_metrics.csv',index=False)
    cols=['frequency','model','path','WAPE_pct','MAE','RMSE','MAPE_pct','AveRelMAE','AveRelRMSE','AveRelMAPE','MSESS_vs_base','max_coherence_gap']
    recon=display[display.study.eq('forecasters')&display.method.isin(['Base','MinT-S'])]
    lines=['# 전체 지표 재평가','', '동일 저장 예측에서 WAPE·MAE·RMSE·MAPE·AveRelMAE·AveRelRMSE·AveRelMAPE·MSE·MSESS·정합성 오차를 계산했다. 모형 및 보정 방법 선정은 기존 Test WAPE 규칙을 유지한다.','', 'AveRel은 노드별 시간 지표의 후보/기준 비율을 전체 노드에 동일 가중 기하평균한다. 경제정보 추가와 결합은 동일한 원래 기준 예측을 분모로 한다. 0 비율은 포함하고, 기준 오차=0 또는 실제값=0으로 정의되지 않는 비율은 노드를 제거하지 않고 해당 AveRel을 결측으로 전파한다. MAPE는 % 단위다. MSESS=1−후보MSE/기준MSE이며 기준은 0이다.','', '## 기준 및 세 적용 경로: 공항 수준','',markdown_table(main[cols]),'', '## 전체 forecaster: 공항 수준','',markdown_table(recon[[x for x in cols if x!='path'][:2]+['method']+[x for x in cols[3:]]]),'', '전체 계층·수준별·개별 노드·각 lead의 지표는 CSV에 보존했다.']
    (OUT/'report.md').write_text('\n'.join(lines))
    write_json(OUT/'manifest.json',{'status':'complete_for_available_forecasts','reconciliation_forecast_files':files,'forecasters':sorted(recon.model.unique().tolist()),'economic_references':main[['frequency','model']].drop_duplicates().to_dict('records'),'rows':{k:len(v) for k,v in frames.items()},'source_files':sources,'metric_definition':'strict node-first geometric mean; undefined propagates; MAPE percentage; MSESS vs same raw reference'})
    print('Full metric report:',OUT/'report.md',flush=True)
if __name__=='__main__':main()
